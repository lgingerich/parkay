//! Pure Parquet-to-Arrow schema conversion and O(N) Parquet tree indexing.
//!
//! Used both as the fallback when a Parquet file carries no `"ARROW:schema"` key-value
//! metadata and as the structural foundation for reconciling embedded Arrow schemas
//! against the file's actual Parquet columns.

use std::fmt::Write as _;
use std::sync::Arc;

use arrow_schema::{DataType, Field, Fields, IntervalUnit, TimeUnit as ArrowTimeUnit};
use parkay::read::column::BinaryLayout;
use parkay::schema::{Node, Schema as ParquetSchema};
use parkay::types::{
    EdgeInterpolationAlgorithm, LogicalType, PhysicalType, Repetition, TimeUnit as ParquetTimeUnit,
};

use super::{ArrowSchemaOptions, SCHEMA_DEPTH_MAX};
use crate::ArrowError;

/// Arrow field metadata key preserving Parquet's numeric `field_id` (matches `arrow-rs`).
const PARQUET_FIELD_ID_META_KEY: &str = "PARQUET:field_id";

/// Canonical Arrow extension type metadata keys.
const ARROW_EXTENSION_NAME_KEY: &str = "ARROW:extension:name";
const ARROW_EXTENSION_METADATA_KEY: &str = "ARROW:extension:metadata";

/// Pre-indexed view of a [`ParquetSchema`] providing O(1) child lookup and leaf column
/// index resolution without modifying `parkay` core.
#[derive(Debug)]
pub(crate) struct ParquetTree<'a> {
    schema: &'a ParquetSchema,
    children: Vec<Vec<u32>>,
    node_to_leaf: Vec<Option<u32>>,
}

impl<'a> ParquetTree<'a> {
    /// Builds the child adjacency list and leaf-column index map in a single O(N) pass.
    pub(crate) fn new(schema: &'a ParquetSchema) -> Self {
        let count = schema.node_count() as usize;
        let mut children = vec![Vec::new(); count];
        for idx in 1..schema.node_count() {
            if let Some(node) = schema.node(idx)
                && let Some(parent) = node.parent()
            {
                children[parent.index() as usize].push(idx);
            }
        }
        let mut node_to_leaf = vec![None; count];
        for col_idx in 0..schema.column_count() {
            if let Some(leaf) = schema.column(col_idx) {
                node_to_leaf[leaf.index() as usize] = Some(col_idx);
            }
        }
        Self {
            schema,
            children,
            node_to_leaf,
        }
    }

    #[inline]
    pub(crate) fn node(&self, index: u32) -> Node<'a> {
        let Some(node) = self.schema.node(index) else {
            panic!("ParquetTree node index {index} out of bounds");
        };
        node
    }

    #[inline]
    pub(crate) fn children(&self, index: u32) -> &[u32] {
        &self.children[index as usize]
    }

    #[inline]
    pub(crate) fn leaf_column(&self, index: u32) -> Option<u32> {
        self.node_to_leaf[index as usize]
    }

    #[inline]
    pub(crate) fn is_leaf(&self, index: u32) -> bool {
        self.node_to_leaf[index as usize].is_some()
    }
}

/// How a Parquet `LIST` or repeated node maps onto its repeated group and element nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ListLayout {
    /// Standard 3-level list: `outer(LIST) -> repeated_group -> element_node`.
    ThreeLevel {
        /// The `REPEATED` intermediate group (owns list offsets).
        repeated_node: u32,
        /// The child element node (may be leaf or nested group).
        element_node: u32,
    },
    /// Legacy 2-level list of structs: `outer(LIST) -> repeated_group(struct fields...)`.
    TwoLevelStruct {
        /// The `REPEATED` group that acts as both list repetition and element struct.
        repeated_node: u32,
    },
    /// Legacy 1-level list: `outer(LIST) -> repeated_leaf` (or bare `REPEATED` field).
    OneLevel {
        /// The `REPEATED` leaf or group directly carrying elements.
        repeated_node: u32,
    },
}

/// Classifies a Parquet `LogicalType::List` group according to the Parquet `LogicalTypes`
/// backwards-compatibility rules. Returns `None` if the group is malformed as a `LIST`
/// (in which case callers treat it as a regular `Struct`).
pub(crate) fn classify_list_group(tree: &ParquetTree<'_>, outer_idx: u32) -> Option<ListLayout> {
    let outer_children = tree.children(outer_idx);
    if outer_children.len() != 1 {
        return None;
    }
    let repeated_idx = outer_children[0];
    let repeated = tree.node(repeated_idx);
    if repeated.repetition() != Some(Repetition::Repeated) {
        return None;
    }
    if tree.is_leaf(repeated_idx) {
        return Some(ListLayout::OneLevel {
            repeated_node: repeated_idx,
        });
    }
    let rep_children = tree.children(repeated_idx);
    if rep_children.len() != 1 {
        return Some(ListLayout::TwoLevelStruct {
            repeated_node: repeated_idx,
        });
    }
    let outer_name = tree.node(outer_idx).name();
    let rep_name = repeated.name();
    // Parquet LogicalTypes spec backwards-compatibility rules for 2-level lists:
    // if the repeated group is named `"array"` or `"{outer}_tuple"`, it represents a
    // 1-field struct element rather than a 3-level wrapper.
    if rep_name == "array" || is_tuple_name(rep_name, outer_name) {
        return Some(ListLayout::TwoLevelStruct {
            repeated_node: repeated_idx,
        });
    }
    Some(ListLayout::ThreeLevel {
        repeated_node: repeated_idx,
        element_node: rep_children[0],
    })
}

fn is_tuple_name(rep_name: &str, outer_name: &str) -> bool {
    rep_name
        .strip_prefix(outer_name)
        .is_some_and(|suffix| suffix == "_tuple")
}

/// Classifies a Parquet `LogicalType::Map` or `LogicalType::MapKeyValue` group.
/// Returns `Some((entries_node, key_node, value_node))` if valid.
pub(crate) fn classify_map_group(
    tree: &ParquetTree<'_>,
    outer_idx: u32,
) -> Option<(u32, u32, u32)> {
    let outer_children = tree.children(outer_idx);
    if outer_children.len() != 1 {
        return None;
    }
    let entries_idx = outer_children[0];
    let entries = tree.node(entries_idx);
    if entries.repetition() != Some(Repetition::Repeated) || tree.is_leaf(entries_idx) {
        return None;
    }
    let entry_children = tree.children(entries_idx);
    if entry_children.len() != 2 {
        return None;
    }
    Some((entries_idx, entry_children[0], entry_children[1]))
}

/// Converts a Parquet node (top-level or nested) into its default Arrow [`Field`] when no
/// embedded `"ARROW:schema"` is present.
///
/// Bounded by `ParquetSchema`'s validated `Limits::schema_depth_max` (default 128).
pub(crate) fn parquet_node_to_arrow_field(
    tree: &ParquetTree<'_>,
    node_idx: u32,
    options: &ArrowSchemaOptions,
    depth: u16,
) -> Result<Field, ArrowError> {
    let node = tree.node(node_idx);
    let nullable = node.repetition() != Some(Repetition::Required);
    let mut field = if tree.is_leaf(node_idx) {
        let leaf_type = parquet_leaf_to_arrow_type(node, options)?;
        if node.repetition() == Some(Repetition::Repeated) {
            // Bare repeated primitive (1-level legacy list): list itself is non-null,
            // elements are non-null except for Parquet `UNKNOWN` (`DataType::Null`),
            // whose values are always null.
            let item_nullable = matches!(leaf_type, DataType::Null);
            let mut item = Field::new(node.name(), leaf_type, item_nullable);
            attach_extension_metadata(&mut item, node);
            Field::new(node.name(), DataType::List(Arc::new(item)), false)
        } else {
            let mut f = Field::new(node.name(), leaf_type, nullable);
            attach_extension_metadata(&mut f, node);
            f
        }
    } else {
        parquet_group_to_arrow_field(tree, node_idx, options, depth)?
    };
    attach_field_id(&mut field, node.field_id());
    Ok(field)
}

fn parquet_group_to_arrow_field(
    tree: &ParquetTree<'_>,
    node_idx: u32,
    options: &ArrowSchemaOptions,
    depth: u16,
) -> Result<Field, ArrowError> {
    if depth > SCHEMA_DEPTH_MAX {
        return Err(ArrowError::UnsupportedType {
            field: tree.node(node_idx).name().to_owned(),
            reason: "schema nesting depth exceeds maximum".to_owned(),
        });
    }
    let node = tree.node(node_idx);
    let nullable = node.repetition() != Some(Repetition::Required);

    // 1. LogicalType::List
    if node.logical_type() == Some(LogicalType::List)
        && let Some(layout) = classify_list_group(tree, node_idx)
    {
        let item_field = match layout {
            ListLayout::ThreeLevel { element_node, .. } => {
                parquet_node_to_arrow_field(tree, element_node, options, depth + 1)?
            }
            ListLayout::TwoLevelStruct { repeated_node } => {
                let struct_fields = convert_children(tree, repeated_node, options, depth + 1)?;
                let mut f = Field::new(
                    tree.node(repeated_node).name(),
                    DataType::Struct(struct_fields),
                    false,
                );
                attach_field_id(&mut f, tree.node(repeated_node).field_id());
                f
            }
            ListLayout::OneLevel { repeated_node } => {
                let rep_node = tree.node(repeated_node);
                let leaf_type = parquet_leaf_to_arrow_type(rep_node, options)?;
                let item_nullable = matches!(leaf_type, DataType::Null);
                let mut f = Field::new(rep_node.name(), leaf_type, item_nullable);
                attach_extension_metadata(&mut f, rep_node);
                attach_field_id(&mut f, rep_node.field_id());
                f
            }
        };
        return Ok(Field::new(
            node.name(),
            DataType::List(Arc::new(item_field)),
            nullable,
        ));
    }

    // 2. LogicalType::Map / MapKeyValue
    if matches!(
        node.logical_type(),
        Some(LogicalType::Map | LogicalType::MapKeyValue)
    ) && let Some((entries_idx, key_idx, val_idx)) = classify_map_group(tree, node_idx)
    {
        let mut key_field = parquet_node_to_arrow_field(tree, key_idx, options, depth + 1)?;
        // Arrow Map keys are non-nullable by spec.
        if key_field.is_nullable() {
            key_field = key_field.with_nullable(false);
        }
        let val_field = parquet_node_to_arrow_field(tree, val_idx, options, depth + 1)?;
        let entries_node = tree.node(entries_idx);
        let mut entries_field = Field::new(
            entries_node.name(),
            DataType::Struct(Fields::from(vec![key_field, val_field])),
            false,
        );
        attach_field_id(&mut entries_field, entries_node.field_id());
        return Ok(Field::new(
            node.name(),
            DataType::Map(Arc::new(entries_field), false),
            nullable,
        ));
    }

    // 3. Bare REPEATED group (legacy list of structs without LIST wrapper).
    if node.repetition() == Some(Repetition::Repeated) {
        let struct_fields = convert_children(tree, node_idx, options, depth + 1)?;
        let item = Field::new(node.name(), DataType::Struct(struct_fields), false);
        return Ok(Field::new(
            node.name(),
            DataType::List(Arc::new(item)),
            false,
        ));
    }

    // 4. Regular Struct group (or Parquet 2.11 VARIANT group).
    let struct_fields = convert_children(tree, node_idx, options, depth + 1)?;
    let mut field = Field::new(node.name(), DataType::Struct(struct_fields), nullable);
    attach_extension_metadata(&mut field, node);
    Ok(field)
}

fn convert_children(
    tree: &ParquetTree<'_>,
    parent_idx: u32,
    options: &ArrowSchemaOptions,
    depth: u16,
) -> Result<Fields, ArrowError> {
    let child_ids = tree.children(parent_idx);
    let mut fields = Vec::with_capacity(child_ids.len());
    for &child_idx in child_ids {
        fields.push(parquet_node_to_arrow_field(
            tree, child_idx, options, depth,
        )?);
    }
    Ok(Fields::from(fields))
}

/// Maps a single Parquet leaf [`Node`] to its default Arrow [`DataType`].
fn parquet_leaf_to_arrow_type(
    node: Node<'_>,
    options: &ArrowSchemaOptions,
) -> Result<DataType, ArrowError> {
    let Some(physical) = node.physical_type() else {
        return Err(ArrowError::UnsupportedType {
            field: node.name().to_owned(),
            reason: "expected leaf node with physical type".to_owned(),
        });
    };
    if node.logical_type() == Some(LogicalType::Unknown) {
        return Ok(DataType::Null);
    }
    match physical {
        PhysicalType::Boolean => Ok(DataType::Boolean),
        PhysicalType::Int32 => int32_to_arrow(node, options),
        PhysicalType::Int64 => int64_to_arrow(node, options),
        PhysicalType::Int96 => Ok(DataType::Timestamp(
            options.int96_time_unit(),
            options.int96_timezone_arc(),
        )),
        PhysicalType::Float => Ok(DataType::Float32),
        PhysicalType::Double => Ok(DataType::Float64),
        PhysicalType::ByteArray => byte_array_to_arrow(node, options),
        PhysicalType::FixedLenByteArray => flba_to_arrow(node),
    }
}

fn int32_to_arrow(node: Node<'_>, options: &ArrowSchemaOptions) -> Result<DataType, ArrowError> {
    match node.logical_type() {
        Some(LogicalType::Integer {
            bit_width: 8,
            signed: true,
        }) => Ok(DataType::Int8),
        Some(LogicalType::Integer {
            bit_width: 8,
            signed: false,
        }) => Ok(DataType::UInt8),
        Some(LogicalType::Integer {
            bit_width: 16,
            signed: true,
        }) => Ok(DataType::Int16),
        Some(LogicalType::Integer {
            bit_width: 16,
            signed: false,
        }) => Ok(DataType::UInt16),
        None
        | Some(LogicalType::Integer {
            bit_width: 32,
            signed: true,
        }) => Ok(DataType::Int32),
        Some(LogicalType::Integer {
            bit_width: 32,
            signed: false,
        }) => Ok(DataType::UInt32),
        Some(LogicalType::Date) => Ok(DataType::Date32),
        Some(LogicalType::Time {
            unit: ParquetTimeUnit::Milliseconds,
            ..
        }) => Ok(DataType::Time32(ArrowTimeUnit::Millisecond)),
        Some(LogicalType::Decimal { precision, scale }) => {
            let (p, s) = decimal_params(node.name(), precision, scale)?;
            if options.preserve_narrow_decimals() && p <= 9 {
                Ok(DataType::Decimal32(p, s))
            } else {
                Ok(DataType::Decimal128(p, s))
            }
        }
        Some(other) => Err(ArrowError::UnsupportedType {
            field: node.name().to_owned(),
            reason: format!("unsupported INT32 logical type {other:?}"),
        }),
    }
}

fn int64_to_arrow(node: Node<'_>, options: &ArrowSchemaOptions) -> Result<DataType, ArrowError> {
    match node.logical_type() {
        None
        | Some(LogicalType::Integer {
            bit_width: 64,
            signed: true,
        }) => Ok(DataType::Int64),
        Some(LogicalType::Integer {
            bit_width: 64,
            signed: false,
        }) => Ok(DataType::UInt64),
        Some(LogicalType::Time {
            unit: ParquetTimeUnit::Microseconds,
            ..
        }) => Ok(DataType::Time64(ArrowTimeUnit::Microsecond)),
        Some(LogicalType::Time {
            unit: ParquetTimeUnit::Nanoseconds,
            ..
        }) => Ok(DataType::Time64(ArrowTimeUnit::Nanosecond)),
        Some(LogicalType::Timestamp {
            adjusted_to_utc,
            unit,
        }) => {
            let tz = adjusted_to_utc.then(|| Arc::from("UTC"));
            Ok(DataType::Timestamp(parquet_to_arrow_unit(unit), tz))
        }
        Some(LogicalType::Decimal { precision, scale }) => {
            let (p, s) = decimal_params(node.name(), precision, scale)?;
            if options.preserve_narrow_decimals() && p <= 18 {
                Ok(DataType::Decimal64(p, s))
            } else {
                Ok(DataType::Decimal128(p, s))
            }
        }
        Some(other) => Err(ArrowError::UnsupportedType {
            field: node.name().to_owned(),
            reason: format!("unsupported INT64 logical type {other:?}"),
        }),
    }
}

fn utf8_type_for_layout(field_name: &str, layout: BinaryLayout) -> Result<DataType, ArrowError> {
    match layout {
        BinaryLayout::Offsets32 => Ok(DataType::Utf8),
        BinaryLayout::Offsets64 => Ok(DataType::LargeUtf8),
        BinaryLayout::View => Ok(DataType::Utf8View),
        other => Err(ArrowError::UnsupportedType {
            field: field_name.to_owned(),
            reason: format!("unsupported binary layout {other:?}"),
        }),
    }
}

fn binary_type_for_layout(field_name: &str, layout: BinaryLayout) -> Result<DataType, ArrowError> {
    match layout {
        BinaryLayout::Offsets32 => Ok(DataType::Binary),
        BinaryLayout::Offsets64 => Ok(DataType::LargeBinary),
        BinaryLayout::View => Ok(DataType::BinaryView),
        other => Err(ArrowError::UnsupportedType {
            field: field_name.to_owned(),
            reason: format!("unsupported binary layout {other:?}"),
        }),
    }
}

fn byte_array_to_arrow(
    node: Node<'_>,
    options: &ArrowSchemaOptions,
) -> Result<DataType, ArrowError> {
    match node.logical_type() {
        Some(LogicalType::String | LogicalType::Enum | LogicalType::Json) => {
            utf8_type_for_layout(node.name(), options.binary_layout())
        }
        Some(LogicalType::Decimal { precision, scale }) => {
            decimal_type_wide(node.name(), precision, scale)
        }
        None if options.binary_as_string() => {
            utf8_type_for_layout(node.name(), options.binary_layout())
        }
        None
        | Some(
            LogicalType::Bson
            | LogicalType::Geometry
            | LogicalType::Geography { .. }
            | LogicalType::File
            | LogicalType::Unrecognized,
        ) => binary_type_for_layout(node.name(), options.binary_layout()),
        Some(other) => Err(ArrowError::UnsupportedType {
            field: node.name().to_owned(),
            reason: format!("unsupported BYTE_ARRAY logical type {other:?}"),
        }),
    }
}

fn flba_to_arrow(node: Node<'_>) -> Result<DataType, ArrowError> {
    let Some(width) = node.type_length() else {
        return Err(ArrowError::UnsupportedType {
            field: node.name().to_owned(),
            reason: "FIXED_LEN_BYTE_ARRAY missing type_length".to_owned(),
        });
    };
    let Ok(width_i32) = i32::try_from(width) else {
        return Err(ArrowError::UnsupportedType {
            field: node.name().to_owned(),
            reason: format!("FIXED_LEN_BYTE_ARRAY width {width} exceeds i32::MAX"),
        });
    };
    match node.logical_type() {
        Some(LogicalType::Decimal { precision, scale }) => {
            decimal_type_wide(node.name(), precision, scale)
        }
        Some(LogicalType::Float16) if width == 2 => Ok(DataType::Float16),
        Some(LogicalType::Interval) if width == 12 => {
            Ok(DataType::Interval(IntervalUnit::MonthDayNano))
        }
        None | Some(LogicalType::Uuid | LogicalType::Unrecognized) => {
            Ok(DataType::FixedSizeBinary(width_i32))
        }
        Some(other) => Err(ArrowError::UnsupportedType {
            field: node.name().to_owned(),
            reason: format!("unsupported FIXED_LEN_BYTE_ARRAY({width}) logical type {other:?}"),
        }),
    }
}

const fn parquet_to_arrow_unit(unit: ParquetTimeUnit) -> ArrowTimeUnit {
    match unit {
        ParquetTimeUnit::Milliseconds => ArrowTimeUnit::Millisecond,
        ParquetTimeUnit::Microseconds => ArrowTimeUnit::Microsecond,
        ParquetTimeUnit::Nanoseconds => ArrowTimeUnit::Nanosecond,
    }
}

fn decimal_params(field: &str, precision: i32, scale: i32) -> Result<(u8, i8), ArrowError> {
    let Ok(p) = u8::try_from(precision) else {
        return Err(ArrowError::UnsupportedType {
            field: field.to_owned(),
            reason: format!("decimal precision {precision} out of range"),
        });
    };
    let Ok(s) = i8::try_from(scale) else {
        return Err(ArrowError::UnsupportedType {
            field: field.to_owned(),
            reason: format!("decimal scale {scale} out of range"),
        });
    };
    Ok((p, s))
}

fn decimal_type_wide(field: &str, precision: i32, scale: i32) -> Result<DataType, ArrowError> {
    let (p, s) = decimal_params(field, precision, scale)?;
    if p <= 38 {
        Ok(DataType::Decimal128(p, s))
    } else if p <= 76 {
        Ok(DataType::Decimal256(p, s))
    } else {
        Err(ArrowError::UnsupportedType {
            field: field.to_owned(),
            reason: format!("decimal precision {p} exceeds Decimal256 maximum (76)"),
        })
    }
}

fn attach_extension_metadata(field: &mut Field, node: Node<'_>) {
    if field.metadata().contains_key(ARROW_EXTENSION_NAME_KEY) {
        return;
    }
    let (ext_name, ext_meta): (&str, Option<String>) = match node.logical_type() {
        Some(LogicalType::Uuid) if node.type_length() == Some(16) => ("arrow.uuid", None),
        Some(LogicalType::Json) => ("arrow.json", None),
        Some(LogicalType::Geometry) => (
            "geoarrow.wkb",
            Some(format_geoarrow_metadata(node.crs(), None)),
        ),
        Some(LogicalType::Geography { algorithm }) => (
            "geoarrow.wkb",
            Some(format_geoarrow_metadata(node.crs(), Some(algorithm))),
        ),
        Some(LogicalType::Variant { .. }) => ("parquet.variant", Some(String::new())),
        Some(LogicalType::File) => ("parquet.file", None),
        _ => return,
    };
    let mut meta = field.metadata().clone();
    meta.insert(ARROW_EXTENSION_NAME_KEY.to_owned(), ext_name.to_owned());
    if let Some(ext_meta_value) = ext_meta {
        meta.insert(ARROW_EXTENSION_METADATA_KEY.to_owned(), ext_meta_value);
    }
    field.set_metadata(meta);
}

fn format_geoarrow_metadata(
    crs: Option<&str>,
    edges: Option<EdgeInterpolationAlgorithm>,
) -> String {
    let mut out = String::from("{");
    let has_entry = if let Some(crs_str) = crs {
        out.push_str("\"crs\":");
        let trimmed = crs_str.trim();
        if trimmed.starts_with('{') && trimmed.ends_with('}') {
            out.push_str(trimmed);
        } else {
            write_json_string(&mut out, crs_str);
        }
        true
    } else {
        false
    };
    if let Some(algo) = edges
        && let Some(edge_name) = match algo {
            EdgeInterpolationAlgorithm::Spherical => Some("spherical"),
            EdgeInterpolationAlgorithm::Vincenty => Some("vincenty"),
            EdgeInterpolationAlgorithm::Thomas => Some("thomas"),
            EdgeInterpolationAlgorithm::Andoyer => Some("andoyer"),
            EdgeInterpolationAlgorithm::Karney => Some("karney"),
            _ => None,
        }
    {
        if has_entry {
            out.push(',');
        }
        out.push_str("\"edges\":\"");
        out.push_str(edge_name);
        out.push('"');
    }
    out.push('}');
    out
}

fn write_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn attach_field_id(field: &mut Field, field_id: Option<i32>) {
    if let Some(id) = field_id
        && !field.metadata().contains_key(PARQUET_FIELD_ID_META_KEY)
    {
        let mut meta = field.metadata().clone();
        meta.insert(PARQUET_FIELD_ID_META_KEY.to_owned(), id.to_string());
        field.set_metadata(meta);
    }
}

/// Extracts a parsed `"PARQUET:field_id"` integer from an Arrow field's metadata, if any.
pub(crate) fn arrow_field_id(field: &Field) -> Option<i32> {
    field
        .metadata()
        .get(PARQUET_FIELD_ID_META_KEY)
        .and_then(|s| s.parse::<i32>().ok())
}
