//! Decoding the schema: the footer's flat list of `SchemaElement`, and placing its
//! elements in a tree.

use super::{NodeData, Schema, footer_u32};
use crate::errors::{FooterError, SchemaProblem, Structure};
use crate::limits::Limits;
use crate::thrift::{
    CompactReader, CompactWriter, ElementType, FieldCursor, FieldType, Seen, StructWriter,
    decode_struct, read_enum as thrift_read_enum, read_non_negative_i32,
};
use crate::types::{EdgeInterpolationAlgorithm, LogicalType, PhysicalType, Repetition, TimeUnit};

#[cold]
const fn duplicate_field(structure: Structure, field: u8, offset: u32) -> FooterError {
    FooterError::DuplicateField {
        structure,
        field,
        offset,
    }
}

#[cold]
const fn missing_field(structure: Structure, field: u8) -> FooterError {
    FooterError::MissingField { structure, field }
}

#[cold]
const fn invalid_value(structure: Structure, field: u8, offset: u32) -> FooterError {
    FooterError::InvalidValue {
        structure,
        field,
        offset,
    }
}

#[cold]
const fn invalid_utf8(structure: Structure, field: u8, offset: u32) -> FooterError {
    FooterError::InvalidUtf8 {
        structure,
        field,
        offset,
    }
}

#[inline]
fn read_u32(
    reader: &mut CompactReader<'_>,
    structure: Structure,
    field: u8,
) -> Result<u32, FooterError> {
    read_non_negative_i32(reader, |off| invalid_value(structure, field, off))
}

fn read_str<'a>(
    reader: &mut CompactReader<'a>,
    structure: Structure,
    field: u8,
) -> Result<&'a str, FooterError> {
    let start = reader.offset();
    let bytes = reader.read_binary()?;
    let Ok(text) = str::from_utf8(bytes) else {
        return Err(invalid_utf8(structure, field, start));
    };
    Ok(text)
}

#[inline]
fn read_enum<T>(
    reader: &mut CompactReader<'_>,
    structure: Structure,
    field: u8,
    from_code: impl FnOnce(i32) -> Option<T>,
) -> Result<T, FooterError> {
    thrift_read_enum(reader, from_code, |off| {
        invalid_value(structure, field, off)
    })
}

/// Decodes the schema field of a footer: a list of `SchemaElement`.
pub(crate) fn schema_decode(
    reader: &mut CompactReader<'_>,
    limits: Limits,
) -> Result<Schema, FooterError> {
    let list_offset = reader.offset();
    let header = reader.read_list_header()?;
    let Some(element_type) = header.element_type() else {
        return Err(FooterError::Schema {
            problem: SchemaProblem::Empty,
            element: 0,
        });
    };
    if element_type != ElementType::Struct {
        return Err(invalid_value(Structure::FileMetaData, 2, list_offset));
    }
    let mut builder = Builder::new(
        limits.schema_depth_max(),
        header.size(),
        reader.remaining_size(),
    );
    for index in 0..header.size() {
        let element = element_decode(reader)?;
        builder.push(index, &element)?;
    }
    builder.finish(header.size())
}

/// Encodes `schema` as a Thrift `list<SchemaElement>` (header + elements) into `writer`.
#[cfg(test)]
pub(crate) fn schema_encode(schema: &Schema, writer: &mut CompactWriter<'_>) {
    writer.write_list_header(ElementType::Struct, schema.nodes.len());
    schema_encode_elements(schema, writer);
}

/// Encodes the `SchemaElement` structs of `schema` (without the outer list header) into
/// `writer`.
pub(crate) fn schema_encode_elements(schema: &Schema, writer: &mut CompactWriter<'_>) {
    for index in 0..schema.node_count() {
        let Some(node) = schema.node(index) else {
            break;
        };
        let is_root = index == 0;
        writer.write_struct(|s| {
            // Field 1: type (leaves only)
            if let Some(physical) = node.physical_type() {
                s.field_i32(1, physical.to_code());
            }
            // Field 2: type_length (FIXED_LEN_BYTE_ARRAY only)
            if let Some(type_length) = node.type_length() {
                s.field_i32(2, type_length.cast_signed());
            }
            // Field 3: repetition_type (all non-root nodes)
            if !is_root && let Some(repetition) = node.repetition() {
                s.field_i32(3, repetition.to_code());
            }
            // Field 4: name (required on every SchemaElement)
            s.field_str(4, node.name());
            // Field 5: num_children (root and inner groups; omitted on leaves)
            if node.physical_type().is_none() {
                s.field_i32(5, node.child_count().cast_signed());
            }
            // Field 6: converted_type (legacy compatibility per Parquet spec)
            if let Some(logical) = node.logical_type() {
                if let Some(converted_code) = converted_type_code(logical) {
                    s.field_i32(6, converted_code);
                }
                // Fields 7 & 8: scale and precision (for DECIMAL)
                if let LogicalType::Decimal { scale, precision } = logical {
                    s.field_i32(7, scale);
                    s.field_i32(8, precision);
                }
            }
            // Field 9: field_id
            if let Some(field_id) = node.field_id() {
                s.field_i32(9, field_id);
            }
            // Field 10: logicalType (omitted for Interval / MapKeyValue / Unrecognized)
            if let Some(logical) = node.logical_type()
                && has_logical_type_union(logical)
            {
                s.field_struct(10, |lt| {
                    logical_type_encode(logical, node.crs(), lt);
                });
            }
        });
    }
}

/// Maps a [`LogicalType`] to its legacy `ConvertedType` code when the Parquet spec defines
/// a backward-compatible equivalent.
const fn converted_type_code(logical: LogicalType) -> Option<i32> {
    Some(match logical {
        LogicalType::String => 0,
        LogicalType::Map => 1,
        LogicalType::MapKeyValue => 2,
        LogicalType::List => 3,
        LogicalType::Enum => 4,
        LogicalType::Decimal { .. } => 5,
        LogicalType::Date => 6,
        LogicalType::Time {
            adjusted_to_utc: true,
            unit: TimeUnit::Milliseconds,
        } => 7,
        LogicalType::Time {
            adjusted_to_utc: true,
            unit: TimeUnit::Microseconds,
        } => 8,
        LogicalType::Timestamp {
            adjusted_to_utc: true,
            unit: TimeUnit::Milliseconds,
        } => 9,
        LogicalType::Timestamp {
            adjusted_to_utc: true,
            unit: TimeUnit::Microseconds,
        } => 10,
        LogicalType::Integer {
            bit_width: 8,
            signed: false,
        } => 11,
        LogicalType::Integer {
            bit_width: 16,
            signed: false,
        } => 12,
        LogicalType::Integer {
            bit_width: 32,
            signed: false,
        } => 13,
        LogicalType::Integer {
            bit_width: 64,
            signed: false,
        } => 14,
        LogicalType::Integer {
            bit_width: 8,
            signed: true,
        } => 15,
        LogicalType::Integer {
            bit_width: 16,
            signed: true,
        } => 16,
        LogicalType::Integer {
            bit_width: 32,
            signed: true,
        } => 17,
        LogicalType::Integer {
            bit_width: 64,
            signed: true,
        } => 18,
        LogicalType::Json => 19,
        LogicalType::Bson => 20,
        LogicalType::Interval => 21,
        LogicalType::Time { .. }
        | LogicalType::Timestamp { .. }
        | LogicalType::Integer { .. }
        | LogicalType::Unknown
        | LogicalType::Uuid
        | LogicalType::Float16
        | LogicalType::Geometry
        | LogicalType::Geography { .. }
        | LogicalType::Variant { .. }
        | LogicalType::File
        | LogicalType::Unrecognized => return None,
    })
}

/// Whether `logical` has a union member in `parquet.thrift`'s `LogicalType`.
const fn has_logical_type_union(logical: LogicalType) -> bool {
    !matches!(
        logical,
        LogicalType::Interval | LogicalType::MapKeyValue | LogicalType::Unrecognized
    )
}

/// Encodes one `LogicalType` union member into `lt`.
fn logical_type_encode(logical: LogicalType, crs: Option<&str>, lt: &mut StructWriter<'_, '_>) {
    match logical {
        LogicalType::String => lt.field_struct(1, |_| {}),
        LogicalType::Map => lt.field_struct(2, |_| {}),
        LogicalType::List => lt.field_struct(3, |_| {}),
        LogicalType::Enum => lt.field_struct(4, |_| {}),
        LogicalType::Decimal { scale, precision } => {
            lt.field_struct(5, |d| {
                d.field_i32(1, scale);
                d.field_i32(2, precision);
            });
        }
        LogicalType::Date => lt.field_struct(6, |_| {}),
        LogicalType::Time {
            adjusted_to_utc,
            unit,
        } => {
            lt.field_struct(7, |t| {
                t.field_bool(1, adjusted_to_utc);
                t.field_struct(2, |u| time_unit_encode(unit, u));
            });
        }
        LogicalType::Timestamp {
            adjusted_to_utc,
            unit,
        } => {
            lt.field_struct(8, |t| {
                t.field_bool(1, adjusted_to_utc);
                t.field_struct(2, |u| time_unit_encode(unit, u));
            });
        }
        LogicalType::Integer { bit_width, signed } => {
            lt.field_struct(10, |i| {
                i.field_i8(1, bit_width.cast_signed());
                i.field_bool(2, signed);
            });
        }
        LogicalType::Unknown => lt.field_struct(11, |_| {}),
        LogicalType::Json => lt.field_struct(12, |_| {}),
        LogicalType::Bson => lt.field_struct(13, |_| {}),
        LogicalType::Uuid => lt.field_struct(14, |_| {}),
        LogicalType::Float16 => lt.field_struct(15, |_| {}),
        LogicalType::Variant {
            specification_version,
        } => {
            lt.field_struct(16, |v| {
                if let Some(ver) = specification_version {
                    v.field_i8(1, ver);
                }
            });
        }
        LogicalType::Geometry => {
            lt.field_struct(17, |g| {
                if let Some(crs) = crs {
                    g.field_str(1, crs);
                }
            });
        }
        LogicalType::Geography { algorithm } => {
            lt.field_struct(18, |g| {
                if let Some(crs) = crs {
                    g.field_str(1, crs);
                }
                if algorithm != EdgeInterpolationAlgorithm::Spherical {
                    g.field_i32(2, algorithm.to_code());
                }
            });
        }
        LogicalType::File => lt.field_struct(19, |_| {}),
        LogicalType::Interval | LogicalType::MapKeyValue | LogicalType::Unrecognized => {
            debug_assert!(false, "guarded by has_logical_type_union");
        }
    }
}

fn time_unit_encode(unit: TimeUnit, u: &mut StructWriter<'_, '_>) {
    match unit {
        TimeUnit::Milliseconds => u.field_struct(1, |_| {}),
        TimeUnit::Microseconds => u.field_struct(2, |_| {}),
        TimeUnit::Nanoseconds => u.field_struct(3, |_| {}),
    }
}

/// One `SchemaElement` as decoded, before it is placed in the tree.
#[derive(Debug, Default)]
struct Element<'a> {
    name: &'a str,
    physical_type: Option<PhysicalType>,
    type_length: Option<u32>,
    repetition: Option<Repetition>,
    child_count: u32,
    /// The equivalent of the element's `ConvertedType`.
    converted_type: Option<LogicalType>,
    scale: Option<i32>,
    precision: Option<i32>,
    field_id: Option<i32>,
    logical_type: Option<LogicalType>,
    crs: Option<&'a str>,
}

impl Element<'_> {
    /// The element's logical type: its `LogicalType` if it has one, and otherwise the
    /// equivalent of its `ConvertedType`. Writers set both for older readers, and the
    /// newer one says more.
    fn logical_type(&self) -> Option<LogicalType> {
        match (self.logical_type, self.converted_type) {
            (Some(logical_type), _) => Some(logical_type),
            (None, Some(LogicalType::Decimal { .. })) => Some(LogicalType::Decimal {
                scale: self.scale.unwrap_or(0),
                precision: self.precision.unwrap_or(0),
            }),
            (None, converted_type) => converted_type,
        }
    }
}

fn element_decode<'a>(reader: &mut CompactReader<'a>) -> Result<Element<'a>, FooterError> {
    const STRUCTURE: Structure = Structure::SchemaElement;
    let mut element = Element::default();
    let mut seen = Seen::new();
    decode_struct!(
        reader,
        seen,
        |field, off| duplicate_field(STRUCTURE, field, off),
        {
            1: FieldType::I32 => {
                element.physical_type = Some(read_enum(reader, STRUCTURE, 1, PhysicalType::from_code)?);
            },
            2: FieldType::I32 => element.type_length = Some(read_u32(reader, STRUCTURE, 2)?),
            3: FieldType::I32 => {
                element.repetition = Some(read_enum(reader, STRUCTURE, 3, Repetition::from_code)?);
            },
            4: FieldType::Binary => element.name = read_str(reader, STRUCTURE, 4)?,
            5: FieldType::I32 => element.child_count = read_u32(reader, STRUCTURE, 5)?,
            6: FieldType::I32 => {
                element.converted_type = Some(read_enum(
                    reader,
                    STRUCTURE,
                    6,
                    LogicalType::from_converted_code,
                )?);
            },
            7: FieldType::I32 => element.scale = Some(reader.read_i32()?),
            8: FieldType::I32 => element.precision = Some(reader.read_i32()?),
            9: FieldType::I32 => element.field_id = Some(reader.read_i32()?),
            10: FieldType::Struct => {
                let (logical_type, crs) = logical_type_decode(reader)?;
                element.logical_type = Some(logical_type);
                element.crs = crs;
            },
        }
    );
    seen.require(&[4], |field| missing_field(STRUCTURE, field))?;
    Ok(element)
}

/// Decodes a `LogicalType`, a union: a struct with exactly one member.
///
/// Also returns the optional CRS string for `GEOMETRY` and `GEOGRAPHY` annotations.
fn logical_type_decode<'a>(
    reader: &mut CompactReader<'a>,
) -> Result<(LogicalType, Option<&'a str>), FooterError> {
    // What is wrong with the union as a whole is reported against the field of the
    // schema element that holds it.
    let union_offset = reader.offset();
    let mut cursor = FieldCursor::default();
    let Some(member) = cursor.next(reader)? else {
        return Err(invalid_value(Structure::SchemaElement, 10, union_offset));
    };
    let (logical_type, crs) = match (member.id(), member.field_type()) {
        (5, FieldType::Struct) => (decimal_decode(reader)?, None),
        (7, FieldType::Struct) => {
            let (adjusted_to_utc, unit) = time_decode(reader)?;
            (
                LogicalType::Time {
                    adjusted_to_utc,
                    unit,
                },
                None,
            )
        }
        (8, FieldType::Struct) => {
            let (adjusted_to_utc, unit) = time_decode(reader)?;
            (
                LogicalType::Timestamp {
                    adjusted_to_utc,
                    unit,
                },
                None,
            )
        }
        (10, FieldType::Struct) => (integer_decode(reader)?, None),
        (16, FieldType::Struct) => (variant_decode(reader)?, None),
        (17, FieldType::Struct) => geometry_decode(reader)?,
        (18, FieldType::Struct) => geography_decode(reader)?,
        (id, FieldType::Struct) => {
            reader.skip(ElementType::Struct)?;
            (LogicalType::from_member_id(id), None)
        }
        (_, field_type) => {
            reader.skip_field(field_type)?;
            (LogicalType::Unrecognized, None)
        }
    };
    if cursor.next(reader)?.is_some() {
        return Err(invalid_value(Structure::SchemaElement, 10, union_offset));
    }
    Ok((logical_type, crs))
}

/// Decodes a `VariantType`.
fn variant_decode(reader: &mut CompactReader<'_>) -> Result<LogicalType, FooterError> {
    const STRUCTURE: Structure = Structure::LogicalType;
    let mut specification_version = None;
    let mut seen = Seen::new();
    decode_struct!(
        reader,
        seen,
        |field, off| duplicate_field(STRUCTURE, field, off),
        {
            1: FieldType::I8 => specification_version = Some(reader.read_i8()?),
        }
    );
    Ok(LogicalType::Variant {
        specification_version,
    })
}

/// Decodes a `GeometryType`.
fn geometry_decode<'a>(
    reader: &mut CompactReader<'a>,
) -> Result<(LogicalType, Option<&'a str>), FooterError> {
    const STRUCTURE: Structure = Structure::LogicalType;
    let mut crs = None;
    let mut seen = Seen::new();
    decode_struct!(
        reader,
        seen,
        |field, off| duplicate_field(STRUCTURE, field, off),
        {
            1: FieldType::Binary => crs = Some(read_str(reader, STRUCTURE, 1)?),
        }
    );
    Ok((LogicalType::Geometry, crs))
}

/// Decodes a `GeographyType`.
fn geography_decode<'a>(
    reader: &mut CompactReader<'a>,
) -> Result<(LogicalType, Option<&'a str>), FooterError> {
    const STRUCTURE: Structure = Structure::LogicalType;
    let mut crs = None;
    let mut algorithm = EdgeInterpolationAlgorithm::Spherical;
    let mut seen = Seen::new();
    decode_struct!(
        reader,
        seen,
        |field, off| duplicate_field(STRUCTURE, field, off),
        {
            1: FieldType::Binary => crs = Some(read_str(reader, STRUCTURE, 1)?),
            2: FieldType::I32 => {
                algorithm = read_enum(
                    reader,
                    STRUCTURE,
                    2,
                    EdgeInterpolationAlgorithm::from_code,
                )?;
            },
        }
    );
    Ok((LogicalType::Geography { algorithm }, crs))
}

/// Decodes a `DecimalType`.
fn decimal_decode(reader: &mut CompactReader<'_>) -> Result<LogicalType, FooterError> {
    const STRUCTURE: Structure = Structure::LogicalType;
    let mut scale = 0;
    let mut precision = 0;
    let mut seen = Seen::new();
    decode_struct!(
        reader,
        seen,
        |field, off| duplicate_field(STRUCTURE, field, off),
        {
            1: FieldType::I32 => scale = reader.read_i32()?,
            2: FieldType::I32 => precision = reader.read_i32()?,
        }
    );
    seen.require(&[1, 2], |field| missing_field(STRUCTURE, field))?;
    Ok(LogicalType::Decimal { scale, precision })
}

/// Decodes a `TimeType` or a `TimestampType`, which have the same fields: whether
/// values are normalized to UTC, and their unit.
fn time_decode(reader: &mut CompactReader<'_>) -> Result<(bool, TimeUnit), FooterError> {
    const STRUCTURE: Structure = Structure::LogicalType;
    let mut adjusted_to_utc = false;
    let mut unit = TimeUnit::Milliseconds;
    let mut seen = Seen::new();
    decode_struct!(
        reader,
        seen,
        |field, off| duplicate_field(STRUCTURE, field, off),
        {
            1: FieldType::Bool(value) => adjusted_to_utc = value,
            2: FieldType::Struct => unit = time_unit_decode(reader)?,
        }
    );
    seen.require(&[1, 2], |field| missing_field(STRUCTURE, field))?;
    Ok((adjusted_to_utc, unit))
}

/// Decodes a `TimeUnit`, a union of three empty structs.
fn time_unit_decode(reader: &mut CompactReader<'_>) -> Result<TimeUnit, FooterError> {
    let unit_offset = reader.offset();
    let mut cursor = FieldCursor::default();
    let Some(member) = cursor.next(reader)? else {
        return Err(invalid_value(Structure::LogicalType, 2, unit_offset));
    };
    let unit = match (member.id(), member.field_type()) {
        (1, FieldType::Struct) => TimeUnit::Milliseconds,
        (2, FieldType::Struct) => TimeUnit::Microseconds,
        (3, FieldType::Struct) => TimeUnit::Nanoseconds,
        _ => return Err(invalid_value(Structure::LogicalType, 2, unit_offset)),
    };
    reader.skip(ElementType::Struct)?;
    if cursor.next(reader)?.is_some() {
        return Err(invalid_value(Structure::LogicalType, 2, unit_offset));
    }
    Ok(unit)
}

/// Decodes an `IntType`.
fn integer_decode(reader: &mut CompactReader<'_>) -> Result<LogicalType, FooterError> {
    const STRUCTURE: Structure = Structure::LogicalType;
    let mut bit_width = 0;
    let mut signed = false;
    let mut seen = Seen::new();
    decode_struct!(
        reader,
        seen,
        |field, off| duplicate_field(STRUCTURE, field, off),
        {
            1: FieldType::I8 => {
                let value_offset = reader.offset();
                let Ok(value) = u8::try_from(reader.read_i8()?) else {
                    return Err(invalid_value(STRUCTURE, 1, value_offset));
                };
                // Per `parquet.thrift`, `IntType.bitWidth` must be 8, 16, 32, or 64.
                if !matches!(value, 8 | 16 | 32 | 64) {
                    return Err(invalid_value(STRUCTURE, 1, value_offset));
                }
                bit_width = value;
            },
            2: FieldType::Bool(value) => signed = value,
        }
    );
    seen.require(&[1, 2], |field| missing_field(STRUCTURE, field))?;
    Ok(LogicalType::Integer { bit_width, signed })
}

/// A group whose children are still being read.
#[derive(Debug, Clone, Copy)]
struct OpenGroup {
    node: u32,
    definition_level: u8,
    repetition_level: u8,
    /// Children not yet read. Never zero while the group is on the stack.
    children_left: u32,
}

/// Places schema elements, arriving in depth-first order, into a tree.
///
/// The tree is built with an explicit stack of the groups still open, so its depth is
/// bounded by the limit and not by the call stack.
#[derive(Debug)]
struct Builder {
    names: String,
    nodes: Vec<NodeData>,
    leaves: Vec<u32>,
    crs_entries: Vec<(u32, Box<str>)>,
    open: Vec<OpenGroup>,
    depth_max: u8,
    depth_reached: u8,
}

impl Builder {
    /// The fewest bytes a schema element takes in a footer: the header of its name,
    /// the name's length, and its stop marker. A list cannot hold more elements than
    /// the input left divided by this, whatever its header claims.
    const ELEMENT_ENCODED_SIZE_MIN: usize = 3;

    /// The room made for names ahead of time, in bytes for each element.
    // Note: measured, not chosen. Over the 70 schemas of parquet-testing a name is 7.5
    // bytes on average, and the average within one schema is at most 13.3 bytes in
    // nine schemas of ten. With this much room nine schemas in ten store their names
    // without the string growing.
    const NAME_SIZE_RESERVED: usize = 14;

    /// Ceiling on upfront element reservations before any `SchemaElement` is decoded.
    /// Keeps upfront allocation under ~1 MiB even on a 1 GiB footer with a bogus schema
    /// list header (avoiding ~20x amplification from `element_count * size_of::<NodeData>()`),
    /// while remaining reallocation-free for schemas up to 16,384 nodes (including wide
    /// 10,000-column tables).
    const INITIAL_CAPACITY_MAX: usize = 16_384;

    /// A builder for a schema whose list says it has `element_count` elements, with
    /// `input_left` bytes of footer still unread.
    fn new(depth_max: u8, element_count: u32, input_left: usize) -> Self {
        let reserved = (element_count as usize)
            .min(input_left / Self::ELEMENT_ENCODED_SIZE_MIN)
            .min(Self::INITIAL_CAPACITY_MAX);
        // Raw name bytes cannot exceed the unread footer bytes.
        let names_reserved = reserved
            .saturating_mul(Self::NAME_SIZE_RESERVED)
            .min(input_left);
        Self {
            names: String::with_capacity(names_reserved),
            nodes: Vec::with_capacity(reserved),
            // Note: one entry too many for each group, since only leaves go here.
            // Giving that back would cost a call to the allocator for a few bytes.
            leaves: Vec::with_capacity(reserved),
            crs_entries: Vec::new(),
            // Note: allocates when the root is pushed, and is freed when the schema is
            // built. An array on the stack would have to hold the limit's 255 levels.
            open: Vec::new(),
            depth_max,
            depth_reached: 0,
        }
    }

    /// Adds the element at `index` under the innermost open group.
    fn push(&mut self, index: u32, element: &Element<'_>) -> Result<(), FooterError> {
        // The file decides the depth; past `depth_max`, a `u8`, it is an error.
        let depth = match u8::try_from(self.open.len()) {
            Ok(depth) if depth <= self.depth_max => depth,
            Ok(_) | Err(_) => {
                return Err(FooterError::SchemaTooDeep {
                    element: index,
                    limit: self.depth_max,
                });
            }
        };
        self.depth_reached = self.depth_reached.max(depth);
        let parent = if let Some(parent) = self.open.last_mut() {
            debug_assert!(parent.children_left > 0);
            parent.children_left -= 1;
            Some(*parent)
        } else if index == 0 {
            None
        } else {
            return Err(FooterError::Schema {
                problem: SchemaProblem::ExtraRoot,
                element: index,
            });
        };
        let node = node_place(index, element, parent)?;
        if node.physical_type.is_some() {
            self.leaves.push(index);
        }
        if let Some(crs) = element.crs {
            self.crs_entries.push((index, Box::from(crs)));
        }
        self.names.push_str(element.name);
        self.nodes.push(NodeData {
            name_end: footer_u32(self.names.len()),
            ..node
        });
        if node.child_count > 0 {
            self.open.push(OpenGroup {
                node: index,
                definition_level: node.definition_level,
                repetition_level: node.repetition_level,
                children_left: node.child_count,
            });
        }
        while self
            .open
            .last()
            .is_some_and(|group| group.children_left == 0)
        {
            self.open.pop();
        }
        Ok(())
    }

    /// Checks that every group got its children, and returns the schema.
    fn finish(self, element_count: u32) -> Result<Schema, FooterError> {
        if !self.open.is_empty() {
            return Err(FooterError::Schema {
                problem: SchemaProblem::ChildrenMissing,
                element: element_count,
            });
        }
        debug_assert_eq!(self.nodes.len(), element_count as usize);
        // Note: the room left over in `names` is kept. Giving it back is a call to the
        // allocator, and opening the 70 small files was about 7% slower with it
        // (`docs/perf/open.md`). It is at most `NAME_SIZE_RESERVED` bytes an element.
        let crs_entries = (!self.crs_entries.is_empty()).then(|| Box::new(self.crs_entries));
        Ok(Schema {
            names: self.names,
            nodes: self.nodes,
            leaves: self.leaves,
            crs_entries,
            footer_prefix_bytes: Box::new([]),
            footer_prefix_version: 0,
            depth_max: self.depth_reached,
        })
    }
}

/// Works out what the element at `index` is in the tree, given its parent: the root, a
/// group, or a leaf column, and its levels. The name is filled in by the caller.
fn node_place(
    index: u32,
    element: &Element<'_>,
    parent: Option<OpenGroup>,
) -> Result<NodeData, FooterError> {
    let problem = |problem| FooterError::Schema {
        problem,
        element: index,
    };
    let Some(parent) = parent else {
        // The root is always a group and has no repetition, whatever the file says:
        // some writers give it one, and some give an empty schema a root with no
        // children.
        return Ok(NodeData {
            name_end: 0,
            parent: 0,
            child_count: element.child_count,
            type_length: None,
            field_id: element.field_id,
            logical_type: element.logical_type(),
            physical_type: None,
            repetition: None,
            definition_level: 0,
            repetition_level: 0,
        });
    };
    let is_group = element.child_count > 0;
    // Some writers set no children, or zero, on a field with no type: an empty group.
    let physical_type = if is_group {
        None
    } else {
        element.physical_type
    };
    let type_length = if is_group { None } else { element.type_length };
    // The format requires a repetition on every field but the root. Requiring it here
    // also means a repetition written with the wrong wire type, which is skipped as
    // unknown, is an error and not a silently different level.
    let Some(repetition) = element.repetition else {
        return Err(problem(SchemaProblem::RepetitionMissing));
    };
    if physical_type == Some(PhysicalType::FixedLenByteArray)
        && matches!(type_length, None | Some(0))
    {
        return Err(problem(SchemaProblem::LengthMissing));
    }
    // The depth limit keeps both levels within a byte.
    let (defined, repeated) = match repetition {
        Repetition::Required => (0, 0),
        Repetition::Optional => (1, 0),
        Repetition::Repeated => (1, 1),
    };
    Ok(NodeData {
        name_end: 0,
        parent: parent.node,
        child_count: element.child_count,
        type_length,
        field_id: element.field_id,
        logical_type: element.logical_type(),
        physical_type,
        repetition: Some(repetition),
        definition_level: parent.definition_level + defined,
        repetition_level: parent.repetition_level + repeated,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_caps_upfront_reservation_on_adversarial_counts() {
        let input_left = 100 * 1024 * 1024;
        let builder = Builder::new(128, 30_000_000, input_left);
        assert_eq!(builder.nodes.capacity(), Builder::INITIAL_CAPACITY_MAX);
        assert_eq!(builder.leaves.capacity(), Builder::INITIAL_CAPACITY_MAX);
        assert_eq!(
            builder.names.capacity(),
            Builder::INITIAL_CAPACITY_MAX * Builder::NAME_SIZE_RESERVED
        );

        // Even for a small buffer, names reservation never exceeds `input_left`.
        let small = Builder::new(128, 100, 90);
        assert_eq!(small.nodes.capacity(), 30);
        assert!(small.names.capacity() <= 90);
    }
}
