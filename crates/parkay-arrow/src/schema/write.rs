//! Arrow 60.2 to Parquet [`Schema`](parkay::schema::Schema) conversion and leaf traversal
//! plan generation for `parkay-arrow::write`.

use arrow_schema::extension::{EXTENSION_TYPE_METADATA_KEY, EXTENSION_TYPE_NAME_KEY};
use arrow_schema::{
    DataType, Field, IntervalUnit, Schema as ArrowSchema, TimeUnit as ArrowTimeUnit,
};
use parkay::Limits;
use parkay::schema::{GroupBuilder, GroupSpec, LeafSpec, Schema as ParquetSchema, SchemaBuilder};
use parkay::types::{EdgeInterpolationAlgorithm, LogicalType, PhysicalType, Repetition, TimeUnit};

use crate::ArrowError;

/// Arrow field metadata key carrying an explicit Parquet `SchemaElement.field_id`.
pub(crate) const PARQUET_FIELD_ID_META_KEY: &str = "PARQUET:field_id";

/// Exact maximum decimal precision `floor(log10(2^(8*n - 1) - 1))` for
/// `FIXED_LEN_BYTE_ARRAY(n)` for `n = 1..=32` (indexed by `n - 1`).
const FLBA_MAX_DECIMAL_PRECISION: [i32; 32] = [
    2, 4, 6, 9, 11, 14, 16, 18, 21, 23, 26, 28, 31, 33, 35, 38, 40, 43, 45, 47, 50, 52, 55, 57, 59,
    62, 64, 67, 69, 71, 74, 76,
];

/// Returns the minimum `FIXED_LEN_BYTE_ARRAY` byte length needed to store a signed decimal
/// with `precision` digits (`1..=76`).
const fn min_fixed_len_for_decimal_precision(precision: i32) -> Option<u32> {
    if precision < 1 {
        return None;
    }
    let mut idx = 0;
    while idx < FLBA_MAX_DECIMAL_PRECISION.len() {
        if precision <= FLBA_MAX_DECIMAL_PRECISION[idx] {
            return Some((idx + 1) as u32);
        }
        idx += 1;
    }
    None
}

/// One container step from a top-level Arrow `RecordBatch` column down to a leaf array.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ContainerStep {
    /// Extract child `field_index` from a `StructArray`.
    Struct {
        field_index: usize,
        is_nullable: bool,
    },
    /// Traverse a 32-bit `ListArray`.
    List { is_nullable: bool },
    /// Traverse a 64-bit `LargeListArray`.
    LargeList { is_nullable: bool },
    /// Traverse a `FixedSizeListArray` with fixed element count `size`.
    FixedSizeList { size: usize, is_nullable: bool },
    /// Traverse a 32-bit `ListViewArray`.
    ListView { is_nullable: bool },
    /// Traverse a 64-bit `LargeListViewArray`.
    LargeListView { is_nullable: bool },
    /// Traverse a `MapArray` and extract either `0` (key) or `1` (value) from its entries struct.
    Map {
        entry_field_index: usize,
        is_nullable: bool,
    },
}

/// How an Arrow leaf array maps into a [`parkay::write::ColumnInput`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LeafValueKind {
    Boolean,
    NarrowInt8,
    NarrowUInt8,
    NarrowInt16,
    NarrowUInt16,
    Fixed(u32),
    Decimal128,
    Decimal256,
    ByteArray32 { is_utf8: bool },
    ByteArray64 { is_utf8: bool },
    ByteView { is_utf8: bool },
    Date64ToDate32,
    Time32SecondToMillis,
    TimestampSecondToMillis,
    Interval(IntervalUnit),
    Null,
}

/// Precomputed extraction plan for one Parquet leaf column from an Arrow `RecordBatch`.
#[derive(Debug, Clone)]
pub(crate) struct LeafWritePlan {
    /// Index into `RecordBatch::columns()`.
    pub(crate) root_column: usize,
    /// Zero-based Parquet leaf column index.
    pub(crate) parquet_column: u32,
    /// Dot-separated field path for diagnostics.
    pub(crate) path: String,
    /// Container steps from the root column down to the leaf array.
    pub(crate) steps: Vec<ContainerStep>,
    /// Maximum Dremel definition level for this leaf.
    pub(crate) def_max: u8,
    /// Maximum Dremel repetition level for this leaf.
    pub(crate) rep_max: u8,
    /// Minimum definition level at which a leaf slot exists (`0` for unrepeated columns;
    /// innermost `Repeated` ancestor's `definition_level_max` for repeated columns).
    pub(crate) leaf_slot_def_min: u8,
    /// Whether the leaf itself is optional (`Repetition::Optional`).
    pub(crate) leaf_is_optional: bool,
    /// Whether the leaf array is an Arrow `DictionaryArray`.
    pub(crate) is_dictionary: bool,
    /// How the leaf (or its dictionary values) maps to Parquet physical values.
    pub(crate) value_kind: LeafValueKind,
}

/// Converts an Arrow [`Schema`](ArrowSchema) into a validated Parquet [`ParquetSchema`] and
/// per-leaf write plans.
pub(crate) fn arrow_to_parquet_schema_plan(
    schema: &ArrowSchema,
    root_name: &str,
    limits: Limits,
) -> Result<(ParquetSchema, Vec<LeafWritePlan>), ArrowError> {
    let mut builder = SchemaBuilder::with_limits(root_name, limits);
    let mut plans = Vec::with_capacity(schema.fields().len());
    let mut ctx = BuildCtx {
        plans: &mut plans,
        depth_limit: u32::from(limits.schema_depth_max()),
    };

    for (root_column, field) in schema.fields().iter().enumerate() {
        let mut steps = Vec::new();
        add_top_level_field(&mut builder, field, root_column, &mut steps, &mut ctx)?;
    }

    let parquet_schema = builder.build()?;
    debug_assert_eq!(parquet_schema.column_count() as usize, plans.len());
    for (idx, plan) in plans.iter_mut().enumerate() {
        let col = u32::try_from(idx).unwrap_or(u32::MAX);
        plan.parquet_column = col;
        if let Some(leaf) = parquet_schema.column(col) {
            plan.def_max = leaf.definition_level_max();
            plan.rep_max = leaf.repetition_level_max();
            plan.leaf_is_optional = leaf.repetition() == Some(Repetition::Optional);
            let mut cur = Some(leaf);
            let mut slot_def_min = 0_u8;
            while let Some(n) = cur {
                if n.parent().is_none() {
                    break;
                }
                if n.repetition() == Some(Repetition::Repeated) {
                    slot_def_min = n.definition_level_max();
                    break;
                }
                cur = n.parent();
            }
            plan.leaf_slot_def_min = slot_def_min;
        }
    }

    Ok((parquet_schema, plans))
}

struct BuildCtx<'a> {
    plans: &'a mut Vec<LeafWritePlan>,
    depth_limit: u32,
}

fn field_repetition(field: &Field) -> Repetition {
    if field.is_nullable() {
        Repetition::Optional
    } else {
        Repetition::Required
    }
}

fn parse_field_id(field: &Field, path: &str) -> Result<Option<i32>, ArrowError> {
    let Some(raw) = field.metadata().get(PARQUET_FIELD_ID_META_KEY) else {
        return Ok(None);
    };
    let parsed = raw
        .parse::<i32>()
        .map_err(|err| ArrowError::IncompatibleSchema {
            field: path.to_owned(),
            arrow_type: field.data_type().clone(),
            reason: format!("invalid {PARQUET_FIELD_ID_META_KEY} value `{raw}`: {err}"),
        })?;
    Ok(Some(parsed))
}

fn extension_name(field: &Field) -> Option<&str> {
    field
        .metadata()
        .get(EXTENSION_TYPE_NAME_KEY)
        .map(String::as_str)
}

fn extension_metadata(field: &Field) -> Option<&str> {
    field
        .metadata()
        .get(EXTENSION_TYPE_METADATA_KEY)
        .map(String::as_str)
}

fn add_top_level_field(
    builder: &mut SchemaBuilder,
    field: &Field,
    root_column: usize,
    steps: &mut Vec<ContainerStep>,
    ctx: &mut BuildCtx<'_>,
) -> Result<(), ArrowError> {
    let path = field.name().clone();
    let field_id = parse_field_id(field, &path)?;
    match field.data_type() {
        DataType::Struct(_)
        | DataType::List(_)
        | DataType::LargeList(_)
        | DataType::FixedSizeList(_, _)
        | DataType::ListView(_)
        | DataType::LargeListView(_)
        | DataType::Map(_, _) => {
            add_group_top(builder, field, field_id, root_column, &path, steps, ctx)
        }
        _ => {
            let (spec, value_kind, is_dictionary) = build_leaf_spec(
                field,
                field.name(),
                field_repetition(field),
                field_id,
                &path,
            )?;
            builder.push_leaf(spec);
            ctx.plans.push(LeafWritePlan {
                root_column,
                parquet_column: 0,
                path,
                steps: steps.clone(),
                def_max: 0,
                rep_max: 0,
                leaf_slot_def_min: 0,
                leaf_is_optional: false,
                is_dictionary,
                value_kind,
            });
            Ok(())
        }
    }
}

fn add_group_top(
    builder: &mut SchemaBuilder,
    field: &Field,
    field_id: Option<i32>,
    root_column: usize,
    path: &str,
    steps: &mut Vec<ContainerStep>,
    ctx: &mut BuildCtx<'_>,
) -> Result<(), ArrowError> {
    let mut inner_err: Option<ArrowError> = None;
    let rep = field_repetition(field);
    match field.data_type() {
        DataType::Struct(children) => {
            let spec = build_struct_group_spec(field, rep, field_id, path, children)?;
            builder.push_group(spec, |grp| {
                if let Err(err) = populate_struct_children(
                    grp,
                    children,
                    field.is_nullable(),
                    root_column,
                    path,
                    1,
                    steps,
                    ctx,
                ) {
                    inner_err = Some(err);
                }
            });
        }
        DataType::List(item)
        | DataType::LargeList(item)
        | DataType::FixedSizeList(item, _)
        | DataType::ListView(item)
        | DataType::LargeListView(item) => {
            let step = list_container_step(field, path)?;
            let mut spec = GroupSpec::new(field.name(), rep).with_logical_type(LogicalType::List);
            if let Some(id) = field_id {
                spec = spec.with_field_id(id);
            }
            builder.push_group(spec, |outer| {
                outer.add_group(GroupSpec::new("list", Repetition::Repeated), |elem_grp| {
                    steps.push(step);
                    if let Err(err) = add_nested_field(
                        elem_grp,
                        item,
                        root_column,
                        &format!("{path}.{}", item.name()),
                        2,
                        steps,
                        ctx,
                    ) {
                        inner_err = Some(err);
                    }
                    steps.pop();
                });
            });
        }
        DataType::Map(entries_field, _) => {
            let (key_field, val_field) = validate_map_entries_field(field, entries_field, path)?;
            let mut spec = GroupSpec::new(field.name(), rep).with_logical_type(LogicalType::Map);
            if let Some(id) = field_id {
                spec = spec.with_field_id(id);
            }
            let entries_id =
                parse_field_id(entries_field, &format!("{path}.{}", entries_field.name()))?;
            let mut kv_spec = GroupSpec::new(entries_field.name(), Repetition::Repeated);
            if let Some(id) = entries_id {
                kv_spec = kv_spec.with_field_id(id);
            }
            builder.push_group(spec, |outer| {
                outer.add_group(kv_spec, |kv_grp| {
                    if let Err(err) = populate_map_kv(
                        kv_grp,
                        key_field,
                        val_field,
                        field.is_nullable(),
                        root_column,
                        path,
                        2,
                        steps,
                        ctx,
                    ) {
                        inner_err = Some(err);
                    }
                });
            });
        }
        _ => unreachable!("non-group passed to add_group_top"),
    }
    if let Some(err) = inner_err {
        return Err(err);
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "bounded recursive schema builder dispatching Struct, List, Map, and Leaf"
)]
fn add_nested_field(
    parent: &mut GroupBuilder<'_>,
    field: &Field,
    root_column: usize,
    path: &str,
    depth: u32,
    steps: &mut Vec<ContainerStep>,
    ctx: &mut BuildCtx<'_>,
) -> Result<(), ArrowError> {
    if depth > ctx.depth_limit {
        return Err(ArrowError::SchemaBuild(
            parkay::errors::SchemaBuildError::DepthExceeded {
                depth,
                limit: ctx.depth_limit,
            },
        ));
    }
    let field_id = parse_field_id(field, path)?;
    let rep = field_repetition(field);
    let mut inner_err: Option<ArrowError> = None;

    match field.data_type() {
        DataType::Struct(children) => {
            let spec = build_struct_group_spec(field, rep, field_id, path, children)?;
            parent.add_group(spec, |grp| {
                if let Err(err) = populate_struct_children(
                    grp,
                    children,
                    field.is_nullable(),
                    root_column,
                    path,
                    depth + 1,
                    steps,
                    ctx,
                ) {
                    inner_err = Some(err);
                }
            });
        }
        DataType::List(item)
        | DataType::LargeList(item)
        | DataType::FixedSizeList(item, _)
        | DataType::ListView(item)
        | DataType::LargeListView(item) => {
            let step = list_container_step(field, path)?;
            let mut spec = GroupSpec::new(field.name(), rep).with_logical_type(LogicalType::List);
            if let Some(id) = field_id {
                spec = spec.with_field_id(id);
            }
            parent.add_group(spec, |outer| {
                outer.add_group(GroupSpec::new("list", Repetition::Repeated), |elem_grp| {
                    steps.push(step);
                    if let Err(err) = add_nested_field(
                        elem_grp,
                        item,
                        root_column,
                        &format!("{path}.{}", item.name()),
                        depth + 2,
                        steps,
                        ctx,
                    ) {
                        inner_err = Some(err);
                    }
                    steps.pop();
                });
            });
        }
        DataType::Map(entries_field, _) => {
            let (key_field, val_field) = validate_map_entries_field(field, entries_field, path)?;
            let mut spec = GroupSpec::new(field.name(), rep).with_logical_type(LogicalType::Map);
            if let Some(id) = field_id {
                spec = spec.with_field_id(id);
            }
            let entries_id =
                parse_field_id(entries_field, &format!("{path}.{}", entries_field.name()))?;
            let mut kv_spec = GroupSpec::new(entries_field.name(), Repetition::Repeated);
            if let Some(id) = entries_id {
                kv_spec = kv_spec.with_field_id(id);
            }
            parent.add_group(spec, |outer| {
                outer.add_group(kv_spec, |kv_grp| {
                    if let Err(err) = populate_map_kv(
                        kv_grp,
                        key_field,
                        val_field,
                        field.is_nullable(),
                        root_column,
                        path,
                        depth + 2,
                        steps,
                        ctx,
                    ) {
                        inner_err = Some(err);
                    }
                });
            });
        }
        _ => {
            let (spec, value_kind, is_dictionary) =
                build_leaf_spec(field, field.name(), rep, field_id, path)?;
            parent.add_leaf(spec);
            ctx.plans.push(LeafWritePlan {
                root_column,
                parquet_column: 0,
                path: path.to_owned(),
                steps: steps.clone(),
                def_max: 0,
                rep_max: 0,
                leaf_slot_def_min: 0,
                leaf_is_optional: false,
                is_dictionary,
                value_kind,
            });
        }
    }

    if let Some(err) = inner_err {
        return Err(err);
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "bounded recursive helper populating struct fields"
)]
fn populate_struct_children(
    grp: &mut GroupBuilder<'_>,
    children: &arrow_schema::Fields,
    struct_nullable: bool,
    root_column: usize,
    path: &str,
    depth: u32,
    steps: &mut Vec<ContainerStep>,
    ctx: &mut BuildCtx<'_>,
) -> Result<(), ArrowError> {
    for (field_index, child) in children.iter().enumerate() {
        steps.push(ContainerStep::Struct {
            field_index,
            is_nullable: struct_nullable,
        });
        let child_path = format!("{path}.{}", child.name());
        let res = add_nested_field(grp, child, root_column, &child_path, depth, steps, ctx);
        steps.pop();
        res?;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "bounded recursive helper populating map key and value columns"
)]
fn populate_map_kv(
    kv_grp: &mut GroupBuilder<'_>,
    key_field: &Field,
    val_field: &Field,
    map_nullable: bool,
    root_column: usize,
    path: &str,
    depth: u32,
    steps: &mut Vec<ContainerStep>,
    ctx: &mut BuildCtx<'_>,
) -> Result<(), ArrowError> {
    steps.push(ContainerStep::Map {
        entry_field_index: 0,
        is_nullable: map_nullable,
    });
    let key_path = format!("{path}.{}", key_field.name());
    let key_res = add_nested_field(kv_grp, key_field, root_column, &key_path, depth, steps, ctx);
    steps.pop();
    key_res?;

    steps.push(ContainerStep::Map {
        entry_field_index: 1,
        is_nullable: map_nullable,
    });
    let val_path = format!("{path}.{}", val_field.name());
    let val_res = add_nested_field(kv_grp, val_field, root_column, &val_path, depth, steps, ctx);
    steps.pop();
    val_res?;
    Ok(())
}

fn build_struct_group_spec(
    field: &Field,
    rep: Repetition,
    field_id: Option<i32>,
    path: &str,
    children: &arrow_schema::Fields,
) -> Result<GroupSpec, ArrowError> {
    if children.is_empty() {
        return Err(ArrowError::UnsupportedType {
            field: path.to_owned(),
            reason: "Parquet does not allow empty Struct groups".to_owned(),
        });
    }
    let mut spec = GroupSpec::new(field.name(), rep);
    if let Some(ext) = extension_name(field) {
        if ext == "parquet.variant" {
            spec = spec.with_logical_type(LogicalType::Variant {
                specification_version: Some(1),
            });
        } else if matches!(ext, "arrow.uuid" | "arrow.json" | "geoarrow.wkb") {
            return Err(ArrowError::IncompatibleSchema {
                field: path.to_owned(),
                arrow_type: field.data_type().clone(),
                reason: format!("extension type `{ext}` is not valid on a Struct field"),
            });
        }
    }
    if let Some(id) = field_id {
        spec = spec.with_field_id(id);
    }
    Ok(spec)
}

fn list_container_step(field: &Field, path: &str) -> Result<ContainerStep, ArrowError> {
    let is_nullable = field.is_nullable();
    match field.data_type() {
        DataType::List(_) => Ok(ContainerStep::List { is_nullable }),
        DataType::LargeList(_) => Ok(ContainerStep::LargeList { is_nullable }),
        DataType::FixedSizeList(_, size) => {
            let Ok(sz) = usize::try_from(*size) else {
                return Err(ArrowError::IncompatibleSchema {
                    field: path.to_owned(),
                    arrow_type: field.data_type().clone(),
                    reason: format!("negative FixedSizeList length {size}"),
                });
            };
            Ok(ContainerStep::FixedSizeList {
                size: sz,
                is_nullable,
            })
        }
        DataType::ListView(_) => Ok(ContainerStep::ListView { is_nullable }),
        DataType::LargeListView(_) => Ok(ContainerStep::LargeListView { is_nullable }),
        _ => unreachable!("non-list passed to list_container_step"),
    }
}

fn validate_map_entries_field<'a>(
    map_field: &Field,
    entries_field: &'a Field,
    path: &str,
) -> Result<(&'a Field, &'a Field), ArrowError> {
    let DataType::Struct(kv_fields) = entries_field.data_type() else {
        return Err(ArrowError::IncompatibleSchema {
            field: path.to_owned(),
            arrow_type: map_field.data_type().clone(),
            reason: "Map entries child must be a 2-field Struct".to_owned(),
        });
    };
    if kv_fields.len() != 2 {
        return Err(ArrowError::IncompatibleSchema {
            field: path.to_owned(),
            arrow_type: map_field.data_type().clone(),
            reason: format!(
                "Map entries Struct must have 2 fields (key, value), found {}",
                kv_fields.len()
            ),
        });
    }
    if kv_fields[0].is_nullable() {
        return Err(ArrowError::IncompatibleSchema {
            field: path.to_owned(),
            arrow_type: map_field.data_type().clone(),
            reason: "Parquet MAP key field must be non-nullable (REQUIRED)".to_owned(),
        });
    }
    Ok((kv_fields[0].as_ref(), kv_fields[1].as_ref()))
}

fn build_leaf_spec(
    field: &Field,
    name: &str,
    rep: Repetition,
    field_id: Option<i32>,
    path: &str,
) -> Result<(LeafSpec, LeafValueKind, bool), ArrowError> {
    let (leaf_dt, is_dictionary) = match field.data_type() {
        DataType::Dictionary(key_dt, val_dt) => {
            validate_dictionary_key_type(key_dt, field, path)?;
            if matches!(
                val_dt.as_ref(),
                DataType::Struct(_)
                    | DataType::List(_)
                    | DataType::LargeList(_)
                    | DataType::FixedSizeList(_, _)
                    | DataType::ListView(_)
                    | DataType::LargeListView(_)
                    | DataType::Map(_, _)
                    | DataType::Dictionary(_, _)
                    | DataType::Union(_, _)
                    | DataType::RunEndEncoded(_, _)
            ) {
                return Err(ArrowError::UnsupportedType {
                    field: path.to_owned(),
                    reason: format!("unsupported Dictionary value type {val_dt}"),
                });
            }
            (val_dt.as_ref(), true)
        }
        other => (other, false),
    };

    let (mut spec, kind) = leaf_spec_for_type(leaf_dt, field, name, rep, path)?;
    if let Some(id) = field_id {
        spec = spec.with_field_id(id);
    }
    Ok((spec, kind, is_dictionary))
}

fn validate_dictionary_key_type(
    key_dt: &DataType,
    field: &Field,
    path: &str,
) -> Result<(), ArrowError> {
    if matches!(
        key_dt,
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
    ) {
        Ok(())
    } else {
        Err(ArrowError::IncompatibleSchema {
            field: path.to_owned(),
            arrow_type: field.data_type().clone(),
            reason: format!("unsupported dictionary key type {key_dt}"),
        })
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "complete exhaustive Arrow 60.2 DataType -> Parquet LeafSpec mapping"
)]
fn leaf_spec_for_type(
    dt: &DataType,
    field: &Field,
    name: &str,
    rep: Repetition,
    path: &str,
) -> Result<(LeafSpec, LeafValueKind), ArrowError> {
    let ext = extension_name(field);
    let make_incompat = |reason: String| ArrowError::IncompatibleSchema {
        field: path.to_owned(),
        arrow_type: field.data_type().clone(),
        reason,
    };

    let (spec, kind) = match dt {
        DataType::Boolean => (
            LeafSpec::new(name, PhysicalType::Boolean, rep),
            LeafValueKind::Boolean,
        ),
        DataType::Int8 => (
            LeafSpec::new(name, PhysicalType::Int32, rep).with_logical_type(LogicalType::Integer {
                bit_width: 8,
                signed: true,
            }),
            LeafValueKind::NarrowInt8,
        ),
        DataType::Int16 => (
            LeafSpec::new(name, PhysicalType::Int32, rep).with_logical_type(LogicalType::Integer {
                bit_width: 16,
                signed: true,
            }),
            LeafValueKind::NarrowInt16,
        ),
        DataType::Int32 => (
            LeafSpec::new(name, PhysicalType::Int32, rep).with_logical_type(LogicalType::Integer {
                bit_width: 32,
                signed: true,
            }),
            LeafValueKind::Fixed(4),
        ),
        DataType::Int64 => (
            LeafSpec::new(name, PhysicalType::Int64, rep).with_logical_type(LogicalType::Integer {
                bit_width: 64,
                signed: true,
            }),
            LeafValueKind::Fixed(8),
        ),
        DataType::UInt8 => (
            LeafSpec::new(name, PhysicalType::Int32, rep).with_logical_type(LogicalType::Integer {
                bit_width: 8,
                signed: false,
            }),
            LeafValueKind::NarrowUInt8,
        ),
        DataType::UInt16 => (
            LeafSpec::new(name, PhysicalType::Int32, rep).with_logical_type(LogicalType::Integer {
                bit_width: 16,
                signed: false,
            }),
            LeafValueKind::NarrowUInt16,
        ),
        DataType::UInt32 => (
            LeafSpec::new(name, PhysicalType::Int32, rep).with_logical_type(LogicalType::Integer {
                bit_width: 32,
                signed: false,
            }),
            LeafValueKind::Fixed(4),
        ),
        DataType::UInt64 => (
            LeafSpec::new(name, PhysicalType::Int64, rep).with_logical_type(LogicalType::Integer {
                bit_width: 64,
                signed: false,
            }),
            LeafValueKind::Fixed(8),
        ),
        DataType::Float16 => (
            LeafSpec::new(name, PhysicalType::FixedLenByteArray, rep)
                .with_type_length(2)
                .with_logical_type(LogicalType::Float16),
            LeafValueKind::Fixed(2),
        ),
        DataType::Float32 => (
            LeafSpec::new(name, PhysicalType::Float, rep),
            LeafValueKind::Fixed(4),
        ),
        DataType::Float64 => (
            LeafSpec::new(name, PhysicalType::Double, rep),
            LeafValueKind::Fixed(8),
        ),
        DataType::Decimal32(p, s) => {
            let precision = i32::from(*p);
            let scale = i32::from(*s);
            validate_decimal_params(precision, scale, 9, &make_incompat)?;
            (
                LeafSpec::new(name, PhysicalType::Int32, rep)
                    .with_logical_type(LogicalType::Decimal { scale, precision }),
                LeafValueKind::Fixed(4),
            )
        }
        DataType::Decimal64(p, s) => {
            let precision = i32::from(*p);
            let scale = i32::from(*s);
            validate_decimal_params(precision, scale, 18, &make_incompat)?;
            (
                LeafSpec::new(name, PhysicalType::Int64, rep)
                    .with_logical_type(LogicalType::Decimal { scale, precision }),
                LeafValueKind::Fixed(8),
            )
        }
        DataType::Decimal128(p, s) => {
            let precision = i32::from(*p);
            let scale = i32::from(*s);
            validate_decimal_params(precision, scale, 38, &make_incompat)?;
            let byte_len = min_fixed_len_for_decimal_precision(precision).ok_or_else(|| {
                make_incompat(format!("invalid Decimal128 precision {precision}"))
            })?;
            (
                LeafSpec::new(name, PhysicalType::FixedLenByteArray, rep)
                    .with_type_length(byte_len)
                    .with_logical_type(LogicalType::Decimal { scale, precision }),
                LeafValueKind::Decimal128,
            )
        }
        DataType::Decimal256(p, s) => {
            let precision = i32::from(*p);
            let scale = i32::from(*s);
            validate_decimal_params(precision, scale, 76, &make_incompat)?;
            let byte_len = min_fixed_len_for_decimal_precision(precision).ok_or_else(|| {
                make_incompat(format!("invalid Decimal256 precision {precision}"))
            })?;
            (
                LeafSpec::new(name, PhysicalType::FixedLenByteArray, rep)
                    .with_type_length(byte_len)
                    .with_logical_type(LogicalType::Decimal { scale, precision }),
                LeafValueKind::Decimal256,
            )
        }
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
            let logical = match ext {
                Some("arrow.json") => LogicalType::Json,
                Some("arrow.uuid" | "geoarrow.wkb" | "parquet.variant") => {
                    return Err(make_incompat(format!(
                        "extension `{}` is not valid on UTF-8 column",
                        ext.unwrap_or_default()
                    )));
                }
                _ => LogicalType::String,
            };
            let kind = match dt {
                DataType::Utf8 => LeafValueKind::ByteArray32 { is_utf8: true },
                DataType::LargeUtf8 => LeafValueKind::ByteArray64 { is_utf8: true },
                DataType::Utf8View => LeafValueKind::ByteView { is_utf8: true },
                _ => unreachable!(),
            };
            (
                LeafSpec::new(name, PhysicalType::ByteArray, rep).with_logical_type(logical),
                kind,
            )
        }
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView => {
            let mut spec = LeafSpec::new(name, PhysicalType::ByteArray, rep);
            match ext {
                Some("geoarrow.wkb") => {
                    let (logical, crs) =
                        parse_geoarrow_wkb_metadata(extension_metadata(field), &make_incompat)?;
                    spec = spec.with_logical_type(logical);
                    if let Some(crs_str) = crs {
                        spec = spec.with_crs(crs_str);
                    }
                }
                Some("arrow.uuid" | "arrow.json" | "parquet.variant") => {
                    return Err(make_incompat(format!(
                        "extension `{}` is not valid on binary column",
                        ext.unwrap_or_default()
                    )));
                }
                _ => {}
            }
            let kind = match dt {
                DataType::Binary => LeafValueKind::ByteArray32 { is_utf8: false },
                DataType::LargeBinary => LeafValueKind::ByteArray64 { is_utf8: false },
                DataType::BinaryView => LeafValueKind::ByteView { is_utf8: false },
                _ => unreachable!(),
            };
            (spec, kind)
        }
        DataType::FixedSizeBinary(len) => {
            if *len <= 0 {
                return Err(ArrowError::UnsupportedType {
                    field: path.to_owned(),
                    reason: format!("FixedSizeBinary length must be > 0, got {len}"),
                });
            }
            let byte_len = u32::try_from(*len).unwrap_or(u32::MAX);
            let mut spec = LeafSpec::new(name, PhysicalType::FixedLenByteArray, rep)
                .with_type_length(byte_len);
            match ext {
                Some("arrow.uuid") => {
                    if byte_len != 16 {
                        return Err(make_incompat(format!(
                            "extension `arrow.uuid` requires FixedSizeBinary(16), got FixedSizeBinary({byte_len})"
                        )));
                    }
                    spec = spec.with_logical_type(LogicalType::Uuid);
                }
                Some("arrow.json" | "geoarrow.wkb" | "parquet.variant") => {
                    return Err(make_incompat(format!(
                        "extension `{}` is not valid on FixedSizeBinary",
                        ext.unwrap_or_default()
                    )));
                }
                _ => {}
            }
            (spec, LeafValueKind::Fixed(byte_len))
        }
        DataType::Date32 => (
            LeafSpec::new(name, PhysicalType::Int32, rep).with_logical_type(LogicalType::Date),
            LeafValueKind::Fixed(4),
        ),
        DataType::Date64 => (
            LeafSpec::new(name, PhysicalType::Int32, rep).with_logical_type(LogicalType::Date),
            LeafValueKind::Date64ToDate32,
        ),
        DataType::Time32(ArrowTimeUnit::Second) => (
            LeafSpec::new(name, PhysicalType::Int32, rep).with_logical_type(LogicalType::Time {
                adjusted_to_utc: false,
                unit: TimeUnit::Milliseconds,
            }),
            LeafValueKind::Time32SecondToMillis,
        ),
        DataType::Time32(ArrowTimeUnit::Millisecond) => (
            LeafSpec::new(name, PhysicalType::Int32, rep).with_logical_type(LogicalType::Time {
                adjusted_to_utc: false,
                unit: TimeUnit::Milliseconds,
            }),
            LeafValueKind::Fixed(4),
        ),
        DataType::Time64(ArrowTimeUnit::Microsecond) => (
            LeafSpec::new(name, PhysicalType::Int64, rep).with_logical_type(LogicalType::Time {
                adjusted_to_utc: false,
                unit: TimeUnit::Microseconds,
            }),
            LeafValueKind::Fixed(8),
        ),
        DataType::Time64(ArrowTimeUnit::Nanosecond) => (
            LeafSpec::new(name, PhysicalType::Int64, rep).with_logical_type(LogicalType::Time {
                adjusted_to_utc: false,
                unit: TimeUnit::Nanoseconds,
            }),
            LeafValueKind::Fixed(8),
        ),
        DataType::Timestamp(unit, tz) => {
            let adjusted_to_utc = tz.is_some();
            match unit {
                ArrowTimeUnit::Second => (
                    LeafSpec::new(name, PhysicalType::Int64, rep).with_logical_type(
                        LogicalType::Timestamp {
                            adjusted_to_utc,
                            unit: TimeUnit::Milliseconds,
                        },
                    ),
                    LeafValueKind::TimestampSecondToMillis,
                ),
                ArrowTimeUnit::Millisecond => (
                    LeafSpec::new(name, PhysicalType::Int64, rep).with_logical_type(
                        LogicalType::Timestamp {
                            adjusted_to_utc,
                            unit: TimeUnit::Milliseconds,
                        },
                    ),
                    LeafValueKind::Fixed(8),
                ),
                ArrowTimeUnit::Microsecond => (
                    LeafSpec::new(name, PhysicalType::Int64, rep).with_logical_type(
                        LogicalType::Timestamp {
                            adjusted_to_utc,
                            unit: TimeUnit::Microseconds,
                        },
                    ),
                    LeafValueKind::Fixed(8),
                ),
                ArrowTimeUnit::Nanosecond => (
                    LeafSpec::new(name, PhysicalType::Int64, rep).with_logical_type(
                        LogicalType::Timestamp {
                            adjusted_to_utc,
                            unit: TimeUnit::Nanoseconds,
                        },
                    ),
                    LeafValueKind::Fixed(8),
                ),
            }
        }
        DataType::Duration(_) => (
            LeafSpec::new(name, PhysicalType::Int64, rep),
            LeafValueKind::Fixed(8),
        ),
        DataType::Interval(unit) => (
            LeafSpec::new(name, PhysicalType::FixedLenByteArray, rep)
                .with_type_length(12)
                .with_logical_type(LogicalType::Interval),
            LeafValueKind::Interval(*unit),
        ),
        DataType::Null => (
            LeafSpec::new(name, PhysicalType::Int32, Repetition::Optional)
                .with_logical_type(LogicalType::Unknown),
            LeafValueKind::Null,
        ),
        DataType::Time32(_) | DataType::Time64(_) => {
            return Err(make_incompat(format!("invalid Time unit in {dt}")));
        }
        DataType::Union(_, _) | DataType::RunEndEncoded(_, _) => {
            return Err(ArrowError::UnsupportedType {
                field: path.to_owned(),
                reason: format!("Arrow type {dt} is not supported by the Parquet writer"),
            });
        }
        other => {
            return Err(ArrowError::UnsupportedType {
                field: path.to_owned(),
                reason: format!("unsupported Arrow leaf type {other}"),
            });
        }
    };

    // Reject known canonical extension types placed on mismatched primitive types.
    if let Some(ext_name) = ext
        && matches!(
            ext_name,
            "arrow.uuid" | "arrow.json" | "geoarrow.wkb" | "parquet.variant"
        )
        && !matches!(
            (ext_name, dt),
            ("arrow.uuid", DataType::FixedSizeBinary(16))
                | (
                    "arrow.json",
                    DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
                )
                | (
                    "geoarrow.wkb",
                    DataType::Binary | DataType::LargeBinary | DataType::BinaryView
                )
        )
    {
        return Err(make_incompat(format!(
            "extension `{ext_name}` is not valid on {dt}"
        )));
    }

    Ok((spec, kind))
}

fn validate_decimal_params(
    precision: i32,
    scale: i32,
    max_precision: i32,
    make_incompat: &impl Fn(String) -> ArrowError,
) -> Result<(), ArrowError> {
    if precision < 1 || precision > max_precision || scale < 0 || scale > precision {
        return Err(make_incompat(format!(
            "invalid Decimal({precision}, {scale}) for Parquet (requires 1 <= precision <= {max_precision}, 0 <= scale <= precision)"
        )));
    }
    Ok(())
}

/// Minimal safe JSON object parser for `GeoArrow` `geoarrow.wkb` extension metadata
/// (`{"crs": ..., "edges": "spherical" | "planar" | ...}`), avoiding any `serde_json`
/// dependency in `parkay-arrow`.
fn parse_geoarrow_wkb_metadata(
    meta: Option<&str>,
    make_incompat: &impl Fn(String) -> ArrowError,
) -> Result<(LogicalType, Option<String>), ArrowError> {
    let Some(raw) = meta.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok((LogicalType::Geometry, None));
    };
    if !raw.starts_with('{') || !raw.ends_with('}') {
        return Err(make_incompat(format!(
            "invalid geoarrow.wkb metadata `{raw}`: expected JSON object"
        )));
    }
    let bytes = raw.as_bytes();
    let mut pos = 1_usize;
    let end = bytes.len() - 1;
    let mut crs: Option<String> = None;
    let mut edges: Option<String> = None;

    skip_ws(bytes, &mut pos, end);
    while pos < end {
        let key = parse_json_string(bytes, &mut pos, end)
            .ok_or_else(|| make_incompat("invalid JSON key in geoarrow.wkb metadata".to_owned()))?;
        skip_ws(bytes, &mut pos, end);
        if pos >= end || bytes[pos] != b':' {
            return Err(make_incompat(
                "missing ':' in geoarrow.wkb metadata".to_owned(),
            ));
        }
        pos += 1;
        skip_ws(bytes, &mut pos, end);
        let val_start = pos;
        let val_str = parse_json_value(bytes, &mut pos, end).ok_or_else(|| {
            make_incompat("invalid JSON value in geoarrow.wkb metadata".to_owned())
        })?;
        match key.as_str() {
            "crs" => {
                if val_str != "null" {
                    if bytes[val_start] == b'"' {
                        let mut p = val_start;
                        crs = parse_json_string(bytes, &mut p, pos);
                    } else {
                        crs = Some(val_str.to_owned());
                    }
                }
            }
            "edges" if val_str != "null" => {
                if bytes[val_start] != b'"' {
                    return Err(make_incompat(
                        "geoarrow.wkb `edges` field must be a string".to_owned(),
                    ));
                }
                let mut p = val_start;
                edges = parse_json_string(bytes, &mut p, pos);
            }
            _ => {}
        }
        skip_ws(bytes, &mut pos, end);
        if pos < end {
            if bytes[pos] == b',' {
                pos += 1;
                skip_ws(bytes, &mut pos, end);
            } else {
                return Err(make_incompat(
                    "expected ',' in geoarrow.wkb metadata".to_owned(),
                ));
            }
        }
    }

    let logical = match edges.as_deref() {
        None | Some("planar") => LogicalType::Geometry,
        Some("spherical") => LogicalType::Geography {
            algorithm: EdgeInterpolationAlgorithm::Spherical,
        },
        Some("vincenty") => LogicalType::Geography {
            algorithm: EdgeInterpolationAlgorithm::Vincenty,
        },
        Some("thomas") => LogicalType::Geography {
            algorithm: EdgeInterpolationAlgorithm::Thomas,
        },
        Some("andoyer") => LogicalType::Geography {
            algorithm: EdgeInterpolationAlgorithm::Andoyer,
        },
        Some("karney") => LogicalType::Geography {
            algorithm: EdgeInterpolationAlgorithm::Karney,
        },
        Some(other) => {
            return Err(make_incompat(format!(
                "unsupported geoarrow.wkb edge interpolation `{other}`"
            )));
        }
    };

    Ok((logical, crs))
}

fn skip_ws(bytes: &[u8], pos: &mut usize, end: usize) {
    while *pos < end && matches!(bytes[*pos], b' ' | b'\t' | b'\r' | b'\n') {
        *pos += 1;
    }
}

fn parse_json_string(bytes: &[u8], pos: &mut usize, end: usize) -> Option<String> {
    if *pos >= end || bytes[*pos] != b'"' {
        return None;
    }
    *pos += 1;
    let mut out = String::new();
    while *pos < end {
        let b = bytes[*pos];
        *pos += 1;
        match b {
            b'"' => return Some(out),
            b'\\' => {
                if *pos >= end {
                    return None;
                }
                let esc = bytes[*pos];
                *pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'u' => {
                        if *pos + 4 > end {
                            return None;
                        }
                        let hex = std::str::from_utf8(&bytes[*pos..*pos + 4]).ok()?;
                        let code = u32::from_str_radix(hex, 16).ok()?;
                        *pos += 4;
                        out.push(char::from_u32(code)?);
                    }
                    _ => return None,
                }
            }
            _ => {
                // Copy UTF-8 scalar cleanly.
                let start = *pos - 1;
                let rest = std::str::from_utf8(&bytes[start..end]).ok()?;
                let ch = rest.chars().next()?;
                out.push(ch);
                *pos = start + ch.len_utf8();
            }
        }
    }
    None
}

fn parse_json_value<'a>(bytes: &'a [u8], pos: &mut usize, end: usize) -> Option<&'a str> {
    if *pos >= end {
        return None;
    }
    let start = *pos;
    match bytes[*pos] {
        b'"' => {
            drop(parse_json_string(bytes, pos, end)?);
        }
        b'{' | b'[' => {
            let mut depth = 0_usize;
            let mut in_str = false;
            let mut escaped = false;
            while *pos < end {
                let b = bytes[*pos];
                *pos += 1;
                if in_str {
                    if escaped {
                        escaped = false;
                    } else if b == b'\\' {
                        escaped = true;
                    } else if b == b'"' {
                        in_str = false;
                    }
                } else {
                    match b {
                        b'"' => in_str = true,
                        b'{' | b'[' => {
                            depth += 1;
                            if depth > 64 {
                                return None;
                            }
                        }
                        b'}' | b']' => {
                            depth = depth.checked_sub(1)?;
                            if depth == 0 {
                                break;
                            }
                        }
                        _ => {}
                    }
                }
            }
            if depth != 0 {
                return None;
            }
        }
        _ => {
            while *pos < end && !matches!(bytes[*pos], b',' | b'}' | b' ' | b'\t' | b'\r' | b'\n') {
                *pos += 1;
            }
        }
    }
    std::str::from_utf8(&bytes[start..*pos]).ok()
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use arrow_schema::Fields;

    use super::*;

    #[test]
    fn converts_all_supported_arrow_types_and_extensions() {
        let mut uuid_meta = HashMap::new();
        uuid_meta.insert(EXTENSION_TYPE_NAME_KEY.to_owned(), "arrow.uuid".to_owned());
        uuid_meta.insert(PARQUET_FIELD_ID_META_KEY.to_owned(), "42".to_owned());

        let mut geo_meta = HashMap::new();
        geo_meta.insert(
            EXTENSION_TYPE_NAME_KEY.to_owned(),
            "geoarrow.wkb".to_owned(),
        );
        geo_meta.insert(
            EXTENSION_TYPE_METADATA_KEY.to_owned(),
            r#"{"crs":"OGC:CRS84","edges":"spherical"}"#.to_owned(),
        );

        let schema = ArrowSchema::new(vec![
            Field::new("b", DataType::Boolean, false),
            Field::new("i8", DataType::Int8, true),
            Field::new("u64", DataType::UInt64, false),
            Field::new("f16", DataType::Float16, true),
            Field::new("d32", DataType::Decimal32(7, 2), false),
            Field::new("d128", DataType::Decimal128(20, 4), true),
            Field::new("d256", DataType::Decimal256(50, 10), true),
            Field::new("s", DataType::Utf8View, true),
            Field::new("u", DataType::FixedSizeBinary(16), false).with_metadata(uuid_meta),
            Field::new("g", DataType::Binary, true).with_metadata(geo_meta),
            Field::new(
                "ts",
                DataType::Timestamp(ArrowTimeUnit::Second, Some(Arc::from("UTC"))),
                true,
            ),
            Field::new("iv", DataType::Interval(IntervalUnit::MonthDayNano), true),
            Field::new("n", DataType::Null, true),
            Field::new(
                "list",
                DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
                true,
            ),
            Field::new(
                "map",
                DataType::Map(
                    Arc::new(Field::new(
                        "entries",
                        DataType::Struct(Fields::from(vec![
                            Field::new("keys", DataType::Utf8, false),
                            Field::new("values", DataType::Int64, true),
                        ])),
                        false,
                    )),
                    false,
                ),
                true,
            ),
        ]);

        let (pq, plans) = arrow_to_parquet_schema_plan(&schema, "root", Limits::new()).unwrap();
        assert_eq!(pq.column_count(), 16);
        assert_eq!(plans.len(), 16);
        assert_eq!(pq.column(8).unwrap().field_id(), Some(42));
        assert_eq!(
            pq.column(8).unwrap().logical_type(),
            Some(LogicalType::Uuid)
        );
        assert_eq!(
            pq.column(9).unwrap().logical_type(),
            Some(LogicalType::Geography {
                algorithm: EdgeInterpolationAlgorithm::Spherical
            })
        );
        assert_eq!(pq.column(9).unwrap().crs(), Some("OGC:CRS84"));
        assert_eq!(pq.column(5).unwrap().type_length(), Some(9));
        assert_eq!(pq.column(6).unwrap().type_length(), Some(21));
    }

    #[test]
    fn rejects_empty_struct_zero_fsb_and_union() {
        let s1 = ArrowSchema::new(vec![Field::new(
            "empty",
            DataType::Struct(Fields::empty()),
            true,
        )]);
        assert!(matches!(
            arrow_to_parquet_schema_plan(&s1, "root", Limits::new()),
            Err(ArrowError::UnsupportedType { .. })
        ));

        let s2 = ArrowSchema::new(vec![Field::new(
            "zero",
            DataType::FixedSizeBinary(0),
            false,
        )]);
        assert!(matches!(
            arrow_to_parquet_schema_plan(&s2, "root", Limits::new()),
            Err(ArrowError::UnsupportedType { .. })
        ));
    }
}
