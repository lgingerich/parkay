//! Tests of opening a file and extracting column-chunk facts.
//!
//! Footers are built from trees of Thrift values with the shared test encoder, so a
//! test can leave a field out, repeat it, give it the wrong type, or reorder fields.
//! The real files of parquet-testing are compared with arrow-rs.

use std::fs;
use std::path::Path;

use bench_support::corpus;
use parquet::basic::{Encoding as ArrowEncoding, Type as ArrowType};
use parquet::file::metadata::{ColumnChunkMetaData, ParquetMetaData, ParquetMetaDataReader};
use parquet::file::statistics::Statistics as ArrowStatistics;
use proptest::prelude::*;

use super::template::Templates;
use super::{
    BoundingBox, ChunkFacts, ChunkSlot, ColumnOrder, Columns, CompressionCodec,
    EdgeInterpolationAlgorithm, Encoding, ExtractError, FooterError, GeospatialStatistics,
    Location, LogicalType, Metadata, OpenError, Opened, PhysicalType, Repetition, Request,
    SchemaProblem, SizeStatistics, SortingColumn, Statistics, Structure, TimeUnit, Unsupported,
    open,
};
use crate::Limits;
use crate::schema::Schema;
use crate::thrift::test_support::{Value, encoded};
use crate::thrift::{CompactReader, ElementType, FieldCursor, ThriftError};

// ---------------------------------------------------------------------------
// Building footers
// ---------------------------------------------------------------------------

/// The size given for the file a built footer belongs to. Chunk offsets in built
/// footers are far below it.
const FILE_SIZE: u64 = 1 << 30;

fn text(value: &str) -> Value {
    Value::Binary(value.as_bytes().to_vec())
}

fn structs(items: Vec<Value>) -> Value {
    Value::List(ElementType::Struct, items)
}

/// A schema element: its name and whatever other fields the test gives, in id order.
fn element(name: &str, mut fields: Vec<(i16, Value)>) -> Value {
    fields.push((4, text(name)));
    fields.sort_by_key(|(id, _)| *id);
    Value::Struct(fields)
}

/// The root of a schema with `children` children.
fn root(children: i32) -> Value {
    element("schema", vec![(5, Value::I32(children))])
}

/// A leaf column of the given physical type and repetition codes.
fn leaf(name: &str, physical_type: i32, repetition: i32) -> Value {
    element(
        name,
        vec![(1, Value::I32(physical_type)), (3, Value::I32(repetition))],
    )
}

/// A group with `children` children and the given repetition code.
fn group(name: &str, children: i32, repetition: i32) -> Value {
    element(
        name,
        vec![(3, Value::I32(repetition)), (5, Value::I32(children))],
    )
}

/// The required fields of a `ColumnMetaData` for a chunk at `offset`, `size` bytes long.
fn column_metadata(offset: i64, size: i64) -> Vec<(i16, Value)> {
    vec![
        (1, Value::I32(1)),
        (
            2,
            Value::List(ElementType::I32, vec![Value::I32(0), Value::I32(3)]),
        ),
        (3, Value::List(ElementType::Binary, vec![text("a")])),
        (4, Value::I32(6)),
        (5, Value::I64(100)),
        (6, Value::I64(size.saturating_mul(2))),
        (7, Value::I64(size)),
        (9, Value::I64(offset)),
    ]
}

/// A `ColumnChunk` holding the given `ColumnMetaData` fields.
fn chunk(metadata: Vec<(i16, Value)>) -> Value {
    Value::Struct(vec![(2, Value::I64(0)), (3, Value::Struct(metadata))])
}

/// A `RowGroup` of `rows` rows with the given column chunks.
fn row_group(chunks: Vec<Value>, rows: i64) -> Value {
    Value::Struct(vec![
        (1, structs(chunks)),
        (2, Value::I64(1000)),
        (3, Value::I64(rows)),
    ])
}

/// The fields of a footer with two `INT32` columns, the second optional, and two row
/// groups. Tests take this and change one thing.
fn simple_fields() -> Vec<(i16, Value)> {
    let schema = vec![root(2), leaf("a", 1, 0), leaf("b", 1, 1)];
    let row_groups = vec![
        row_group(
            vec![
                chunk(column_metadata(4, 100)),
                chunk(column_metadata(104, 50)),
            ],
            10,
        ),
        row_group(
            vec![
                chunk(column_metadata(154, 100)),
                chunk(column_metadata(254, 60)),
            ],
            7,
        ),
    ];
    vec![
        (1, Value::I32(2)),
        (2, structs(schema)),
        (3, Value::I64(17)),
        (4, structs(row_groups)),
        (6, text("parkay tests")),
    ]
}

fn footer_bytes(fields: Vec<(i16, Value)>) -> Vec<u8> {
    encoded(&Value::Struct(fields))
}

/// The end of a file whose footer is `footer`: the footer, its length, and the magic.
fn tail_of(footer: &[u8]) -> Vec<u8> {
    let mut tail = footer.to_vec();
    tail.extend_from_slice(&u32::try_from(footer.len()).unwrap().to_le_bytes());
    tail.extend_from_slice(b"PAR1");
    tail
}

fn open_footer(footer: &[u8]) -> Result<Opened, OpenError> {
    open(&tail_of(footer), FILE_SIZE, &Limits::new(), None)
}

fn open_fields(fields: Vec<(i16, Value)>) -> Result<Opened, OpenError> {
    open_footer(&footer_bytes(fields))
}

/// Opens a footer that must open, and returns its metadata and schema.
fn opened(fields: Vec<(i16, Value)>) -> (Metadata, Schema) {
    match open_fields(fields).unwrap() {
        Opened::File { metadata, schema } => (metadata, schema.unwrap()),
        Opened::MissingBytes { .. } => panic!("the tail holds the whole footer"),
    }
}

/// The error inside the footer that opening these fields fails with.
fn footer_error(fields: Vec<(i16, Value)>) -> FooterError {
    match open_fields(fields) {
        Err(OpenError::Footer { source, .. }) => source,
        other => panic!("expected a footer error, got {other:?}"),
    }
}

/// Replaces the value of field `id`.
fn with_field(mut fields: Vec<(i16, Value)>, id: i16, value: Value) -> Vec<(i16, Value)> {
    let field = fields.iter_mut().find(|(field, _)| *field == id).unwrap();
    field.1 = value;
    fields
}

fn without_field(mut fields: Vec<(i16, Value)>, id: i16) -> Vec<(i16, Value)> {
    fields.retain(|(field, _)| *field != id);
    fields
}

fn slot(row_group: u32, column: u32) -> ChunkSlot {
    ChunkSlot { row_group, column }
}

fn everything(metadata: &Metadata) -> Request<'static> {
    Request::new(Columns::All, 0..metadata.row_group_count())
        .with_statistics()
        .with_data_page_encodings()
        .with_page_index_locations()
        .with_bloom_filter_locations()
        .with_size_statistics()
}

// ---------------------------------------------------------------------------
// The end of the file
// ---------------------------------------------------------------------------

#[test]
fn tail_that_is_too_short_asks_for_exactly_the_missing_bytes() {
    let tail = tail_of(&footer_bytes(simple_fields()));
    // Without the whole trailer the footer's size is unknown, so only the trailer is
    // asked for. With it, the whole footer is.
    let trailer_start = FILE_SIZE - 8;
    let footer_start = FILE_SIZE - tail.len() as u64;
    let cases = [
        (0, trailer_start),
        (1, trailer_start),
        (7, trailer_start),
        (8, footer_start),
        (9, footer_start),
        (tail.len() - 1, footer_start),
    ];
    for (supplied, expected_start) in cases {
        let short = &tail[tail.len() - supplied..];
        let Opened::MissingBytes { start, end } =
            open(short, FILE_SIZE, &Limits::new(), None).unwrap()
        else {
            panic!("a tail of {supplied} bytes does not hold the footer");
        };
        assert_eq!(start, expected_start, "{supplied} bytes supplied");
        assert_eq!(
            end,
            FILE_SIZE - supplied as u64,
            "{supplied} bytes supplied"
        );
    }
}

#[test]
fn tail_longer_than_the_footer_is_accepted() {
    let mut tail = vec![0xAB; 1000];
    tail.extend_from_slice(&tail_of(&footer_bytes(simple_fields())));
    let Opened::File { metadata, .. } = open(&tail, FILE_SIZE, &Limits::new(), None).unwrap()
    else {
        panic!("the tail holds the whole footer");
    };
    assert_eq!(metadata.row_count(), 17);
}

#[test]
fn tail_and_file_size_that_disagree_are_an_error() {
    let tail = tail_of(&footer_bytes(simple_fields()));
    let tail_size = tail.len() as u64;
    assert_eq!(
        open(&tail, tail_size - 1, &Limits::new(), None).unwrap_err(),
        OpenError::TailLongerThanFile {
            tail_size,
            file_size: tail_size - 1
        }
    );
    assert_eq!(
        open(&[], 7, &Limits::new(), None).unwrap_err(),
        OpenError::FileTooSmall { file_size: 7 }
    );
}

#[test]
fn wrong_magic_is_not_parquet_and_an_encrypted_footer_is_unsupported() {
    let mut tail = tail_of(&footer_bytes(simple_fields()));
    let magic = tail.len() - 4;
    tail[magic..].copy_from_slice(b"PARE");
    assert_eq!(
        open(&tail, FILE_SIZE, &Limits::new(), None).unwrap_err(),
        OpenError::EncryptedFooter
    );
    tail[magic..].copy_from_slice(b"PAR2");
    assert_eq!(
        open(&tail, FILE_SIZE, &Limits::new(), None).unwrap_err(),
        OpenError::NotParquet { found: *b"PAR2" }
    );
}

#[test]
fn footer_size_is_checked_against_the_limit_and_the_file() {
    let tail = tail_of(&footer_bytes(simple_fields()));
    let footer_size = u32::try_from(tail.len() - 8).unwrap();
    let limits = Limits::new().with_footer_size_max(footer_size - 1);
    assert_eq!(
        open(&tail, FILE_SIZE, &limits, None).unwrap_err(),
        OpenError::FooterTooLarge {
            footer_size,
            limit: footer_size - 1
        }
    );
    // A trailer alone, claiming a footer the file has no room for.
    let file_size = u64::from(footer_size) + 7;
    assert_eq!(
        open(&tail[tail.len() - 8..], file_size, &Limits::new(), None).unwrap_err(),
        OpenError::FooterLongerThanFile {
            footer_size,
            file_size
        }
    );
}

#[test]
fn empty_footer_is_a_thrift_error_at_the_footer_offset() {
    let error = open(&tail_of(&[]), FILE_SIZE, &Limits::new(), None).unwrap_err();
    let OpenError::Footer {
        footer_offset,
        source,
    } = error
    else {
        panic!("expected a footer error, got {error:?}");
    };
    assert_eq!(footer_offset, FILE_SIZE - 8);
    assert!(matches!(
        source,
        FooterError::Thrift(ThriftError::UnexpectedEof { offset: 0, .. })
    ));
}

// ---------------------------------------------------------------------------
// The footer as a whole
// ---------------------------------------------------------------------------

#[test]
fn file_level_facts_are_read_and_the_optional_ones_may_be_absent() {
    let mut fields = simple_fields();
    fields.push((
        7,
        structs(vec![
            Value::Struct(vec![(1, Value::Struct(vec![]))]),
            Value::Struct(vec![(2, Value::Struct(vec![]))]),
        ]),
    ));
    let (metadata, schema) = opened(fields);
    assert_eq!(
        (
            metadata.version(),
            metadata.row_count(),
            metadata.file_size()
        ),
        (2, 17, FILE_SIZE)
    );
    assert_eq!(
        (
            metadata.row_group_count(),
            metadata.column_count(),
            schema.column_count()
        ),
        (2, 2, 2)
    );
    let row_counts = [0, 1, 2].map(|row_group| metadata.row_group_row_count(row_group));
    assert_eq!(row_counts, [Some(10), Some(7), None]);
    assert_eq!(metadata.row_group_byte_size(1), Some(1000));
    assert_eq!(metadata.created_by(), Ok(Some("parkay tests")));
    let column_orders: Vec<_> = metadata.column_orders().unwrap().unwrap().collect();
    let expected = [Ok(ColumnOrder::TypeDefined), Ok(ColumnOrder::Ieee754Total)];
    assert_eq!(column_orders, expected);

    // The other order this reader knows, and one it does not.
    let mut other_orders = simple_fields();
    other_orders.push((
        7,
        structs(vec![
            Value::Struct(vec![(9, Value::Struct(vec![]))]),
            Value::Struct(vec![(3, Value::Struct(vec![]))]),
        ]),
    ));
    let (reordered, _) = opened(other_orders);
    let found: Vec<_> = reordered.column_orders().unwrap().unwrap().collect();
    let other_expected = [
        Ok(ColumnOrder::Unrecognized),
        Ok(ColumnOrder::Int96Timestamp),
    ];
    assert_eq!(found, other_expected);

    // A file without the optional facts has none.
    let (bare, _) = opened(without_field(simple_fields(), 6));
    assert_eq!(bare.created_by(), Ok(None));
    assert!(bare.column_orders().unwrap().is_none());
    assert_eq!(bare.key_value_metadata().count(), 0);
}

#[test]
fn each_required_field_is_required() {
    for field in [1, 2, 3, 4] {
        assert_eq!(
            footer_error(without_field(simple_fields(), i16::from(field))),
            FooterError::MissingField {
                structure: Structure::FileMetaData,
                field
            }
        );
    }
}

#[test]
fn a_repeated_field_is_an_error() {
    let mut fields = simple_fields();
    fields.push((3, Value::I64(17)));
    assert!(matches!(
        footer_error(fields),
        FooterError::DuplicateField {
            structure: Structure::FileMetaData,
            field: 3,
            ..
        }
    ));
}

#[test]
fn a_field_with_the_wrong_wire_type_is_skipped_as_unknown() {
    // The row count as an `i32`: skipped, so the required field is then missing.
    let fields = with_field(simple_fields(), 3, Value::I32(17));
    assert_eq!(
        footer_error(fields),
        FooterError::MissingField {
            structure: Structure::FileMetaData,
            field: 3
        }
    );
    // An optional field with the wrong type is simply absent.
    let (metadata, _) = opened(with_field(simple_fields(), 6, Value::I32(1)));
    assert_eq!(metadata.created_by(), Ok(None));
}

#[test]
fn unknown_fields_are_skipped_and_field_order_does_not_matter() {
    let mut fields = simple_fields();
    fields.push((40, Value::Struct(vec![(1, Value::I64(5))])));
    fields.push((300, text("far beyond the short form")));
    // Reversed, every field after the first takes the long form of its id, and the row
    // groups come before the schema.
    fields.reverse();
    let (metadata, schema) = opened(fields);
    assert_eq!(metadata.row_count(), 17);
    assert_eq!(metadata.row_group_count(), 2);
    assert_eq!(schema.column_count(), 2);
    let mut facts = ChunkFacts::new();
    metadata
        .extract(&everything(&metadata), &mut facts)
        .unwrap();
    assert_eq!(facts.location(slot(1, 1)).unwrap().start(), 254);
}

#[test]
fn encryption_is_unsupported() {
    for (id, value) in [(8, Value::Struct(vec![])), (9, text("key"))] {
        let mut fields = simple_fields();
        fields.push((id, value));
        assert!(matches!(
            footer_error(fields),
            FooterError::Unsupported {
                feature: Unsupported::Encryption,
                ..
            }
        ));
    }
}

#[test]
fn bytes_after_the_stop_marker_are_ignored() {
    let mut footer = footer_bytes(simple_fields());
    footer.extend_from_slice(&[0xFF; 28]);
    let Opened::File { metadata, .. } = open_footer(&footer).unwrap() else {
        panic!("the tail holds the whole footer");
    };
    assert_eq!(metadata.row_count(), 17);
}

#[test]
fn a_row_group_must_have_one_chunk_per_column() {
    let mut row_groups = vec![
        row_group(
            vec![chunk(column_metadata(4, 1)), chunk(column_metadata(5, 1))],
            1,
        ),
        row_group(vec![chunk(column_metadata(6, 1))], 1),
    ];
    let fields = with_field(simple_fields(), 4, structs(row_groups.clone()));
    assert_eq!(
        footer_error(fields),
        FooterError::ColumnCount {
            row_group: 1,
            found: 1,
            expected: 2
        }
    );
    // With the row groups before the schema, they are checked against each other and
    // then against the schema.
    row_groups.truncate(1);
    row_groups[0] = row_group(vec![chunk(column_metadata(4, 1))], 1);
    let mut row_groups_first = with_field(simple_fields(), 4, structs(row_groups));
    row_groups_first.swap(1, 3);
    assert_eq!(
        footer_error(row_groups_first),
        FooterError::ColumnCount {
            row_group: 0,
            found: 1,
            expected: 2
        }
    );
}

#[test]
fn column_orders_must_number_the_columns() {
    let mut fields = simple_fields();
    fields.push((7, structs(vec![Value::Struct(vec![])])));
    // Opening does not look at the orders. Asking for them does.
    let (metadata, _) = opened(fields);
    assert_eq!(
        metadata.column_orders().unwrap_err(),
        FooterError::ColumnOrderCount {
            found: 1,
            expected: 2
        }
    );
}

#[test]
fn a_writer_name_that_is_not_utf8_is_reported_when_it_is_read() {
    let fields = with_field(simple_fields(), 6, Value::Binary(vec![0xFF, 0xFE]));
    let (metadata, _) = opened(fields);
    assert!(matches!(
        metadata.created_by(),
        Err(FooterError::InvalidUtf8 {
            structure: Structure::FileMetaData,
            field: 6,
            ..
        })
    ));
}

#[test]
fn negative_counts_are_invalid() {
    assert!(matches!(
        footer_error(with_field(simple_fields(), 3, Value::I64(-1))),
        FooterError::InvalidValue {
            structure: Structure::FileMetaData,
            field: 3,
            ..
        }
    ));
    let chunks = vec![chunk(column_metadata(4, 1)), chunk(column_metadata(5, 1))];
    let row_groups = structs(vec![Value::Struct(vec![
        (1, structs(chunks)),
        (2, Value::I64(1)),
        (3, Value::I64(-5)),
    ])]);
    assert!(matches!(
        footer_error(with_field(simple_fields(), 4, row_groups)),
        FooterError::InvalidValue {
            structure: Structure::RowGroup,
            field: 3,
            ..
        }
    ));
}

#[test]
fn a_row_group_needs_its_required_fields() {
    for field in [1, 2, 3] {
        let mut group_fields = vec![
            (
                1,
                structs(vec![
                    chunk(column_metadata(4, 1)),
                    chunk(column_metadata(5, 1)),
                ]),
            ),
            (2, Value::I64(1)),
            (3, Value::I64(1)),
        ];
        group_fields.retain(|(id, _)| *id != i16::from(field));
        let row_groups = structs(vec![Value::Struct(group_fields)]);
        assert_eq!(
            footer_error(with_field(simple_fields(), 4, row_groups)),
            FooterError::MissingField {
                structure: Structure::RowGroup,
                field
            }
        );
    }
}

#[test]
fn key_value_pairs_are_read_in_order_up_to_a_malformed_one() {
    let mut fields = simple_fields();
    fields.insert(
        4,
        (
            5,
            structs(vec![
                Value::Struct(vec![(1, text("k1")), (2, text("v1"))]),
                Value::Struct(vec![(1, text("k2"))]),
                Value::Struct(vec![(2, text("a value with no key"))]),
                Value::Struct(vec![(1, text("never reached"))]),
            ]),
        ),
    );
    // Opening does not look at the pairs. Reading them does, and stops at the bad one.
    let (metadata, _) = opened(fields);
    let pairs: Vec<_> = metadata
        .key_value_metadata()
        .map(|pair| pair.map(|pair| (pair.key(), pair.value())))
        .collect();
    let expected = [
        Ok(("k1", Some("v1"))),
        Ok(("k2", None)),
        Err(FooterError::MissingField {
            structure: Structure::KeyValue,
            field: 1,
        }),
    ];
    assert_eq!(pairs, expected);
}

// ---------------------------------------------------------------------------
// The schema
// ---------------------------------------------------------------------------

/// Opens a footer with the given schema elements and no row groups.
fn schema_of(elements: Vec<Value>) -> Result<Schema, FooterError> {
    let fields = with_field(simple_fields(), 2, structs(elements));
    let fields = with_field(fields, 4, structs(vec![]));
    match open_fields(fields) {
        Ok(Opened::File { schema, .. }) => Ok(schema.unwrap()),
        Ok(Opened::MissingBytes { .. }) => panic!("the tail holds the whole footer"),
        Err(OpenError::Footer { source, .. }) => Err(source),
        Err(other) => panic!("expected a footer error, got {other:?}"),
    }
}

/// A schema with a required column, a list of optional strings, and a repeated column:
///
/// ```text
/// message schema {
///   required int32 id;
///   optional group tags (LIST) { repeated group list { optional binary element; } }
///   repeated int64 hits;
/// }
/// ```
fn nested_schema() -> Schema {
    schema_of(vec![
        root(3),
        leaf("id", 1, 0),
        group("tags", 1, 1),
        group("list", 1, 2),
        leaf("element", 6, 1),
        leaf("hits", 2, 2),
    ])
    .unwrap()
}

#[test]
fn a_nested_schema_has_a_root_and_leaf_columns_with_levels() {
    let schema = nested_schema();
    assert_eq!((schema.node_count(), schema.column_count()), (6, 3));
    assert!(schema.node(6).is_none());
    assert!(schema.column(3).is_none());
    let root = schema.node(0).unwrap();
    assert_eq!((root.name(), root.child_count()), ("schema", 3));
    assert!(root.parent().is_none());
    assert_eq!(root.path().len(), 0);
    assert_eq!(root.physical_type(), None);
    let columns: Vec<_> = (0..3)
        .map(|column| schema.column(column).unwrap())
        .map(|column| {
            (
                column.index(),
                column.path(),
                column.physical_type().unwrap(),
            )
        })
        .collect();
    let expected = [
        (1, vec!["id"], PhysicalType::Int32),
        (4, vec!["tags", "list", "element"], PhysicalType::ByteArray),
        (5, vec!["hits"], PhysicalType::Int64),
    ];
    assert_eq!(columns, expected);
    assert_eq!(schema.column(1).unwrap().parent().unwrap().name(), "list");

    let levels: Vec<_> = (0..3)
        .map(|column| schema.column(column).unwrap())
        .map(|column| {
            (
                column.repetition().unwrap(),
                column.definition_level_max(),
                column.repetition_level_max(),
            )
        })
        .collect();
    let expected_levels = [
        (Repetition::Required, 0, 0),
        (Repetition::Optional, 3, 1),
        (Repetition::Repeated, 1, 1),
    ];
    assert_eq!(levels, expected_levels);
}

#[test]
fn logical_types_are_decoded() {
    let logical = |member: i16, fields: Vec<(i16, Value)>| {
        Value::Struct(vec![(member, Value::Struct(fields))])
    };
    let unit = |member: i16| Value::Struct(vec![(member, Value::Struct(vec![]))]);
    let cases = vec![
        (logical(1, vec![]), LogicalType::String),
        (logical(6, vec![]), LogicalType::Date),
        (logical(14, vec![]), LogicalType::Uuid),
        (
            logical(16, vec![(1, Value::I8(1))]),
            LogicalType::Variant {
                specification_version: Some(1),
            },
        ),
        (logical(17, vec![]), LogicalType::Geometry),
        (
            logical(17, vec![(1, text("OGC:CRS84"))]),
            LogicalType::Geometry,
        ),
        (
            logical(18, vec![]),
            LogicalType::Geography {
                algorithm: EdgeInterpolationAlgorithm::Spherical,
            },
        ),
        (
            logical(18, vec![(1, text("EPSG:4326")), (2, Value::I32(4))]),
            LogicalType::Geography {
                algorithm: EdgeInterpolationAlgorithm::Karney,
            },
        ),
        (logical(99, vec![]), LogicalType::Unrecognized),
        (
            logical(5, vec![(1, Value::I32(2)), (2, Value::I32(9))]),
            LogicalType::Decimal {
                scale: 2,
                precision: 9,
            },
        ),
        (
            logical(7, vec![(1, Value::Bool(false)), (2, unit(2))]),
            LogicalType::Time {
                adjusted_to_utc: false,
                unit: TimeUnit::Microseconds,
            },
        ),
        (
            logical(8, vec![(1, Value::Bool(true)), (2, unit(3))]),
            LogicalType::Timestamp {
                adjusted_to_utc: true,
                unit: TimeUnit::Nanoseconds,
            },
        ),
        (
            logical(10, vec![(1, Value::I8(16)), (2, Value::Bool(false))]),
            LogicalType::Integer {
                bit_width: 16,
                signed: false,
            },
        ),
    ];
    for (value, expected) in cases {
        let column = element(
            "c",
            vec![(1, Value::I32(2)), (3, Value::I32(0)), (10, value)],
        );
        let schema = schema_of(vec![root(1), column]).unwrap();
        assert_eq!(schema.column(0).unwrap().logical_type(), Some(expected));
    }
}

#[test]
fn an_older_converted_type_becomes_the_equivalent_logical_type() {
    let converted = |code: i32, extra: Vec<(i16, Value)>| {
        let mut fields = vec![
            (1, Value::I32(2)),
            (3, Value::I32(0)),
            (6, Value::I32(code)),
        ];
        fields.extend(extra);
        let schema = schema_of(vec![root(1), element("c", fields)]).unwrap();
        schema.column(0).unwrap().logical_type()
    };
    assert_eq!(converted(0, vec![]), Some(LogicalType::String));
    assert_eq!(converted(21, vec![]), Some(LogicalType::Interval));
    assert_eq!(
        converted(5, vec![(7, Value::I32(3)), (8, Value::I32(12))]),
        Some(LogicalType::Decimal {
            scale: 3,
            precision: 12
        })
    );
    assert_eq!(
        converted(10, vec![]),
        Some(LogicalType::Timestamp {
            adjusted_to_utc: true,
            unit: TimeUnit::Microseconds
        })
    );
    assert_eq!(
        converted(12, vec![]),
        Some(LogicalType::Integer {
            bit_width: 16,
            signed: false
        })
    );
    // The newer annotation wins when a writer sets both.
    let newer = Value::Struct(vec![(12, Value::Struct(vec![]))]);
    assert_eq!(converted(0, vec![(10, newer)]), Some(LogicalType::Json));
}

#[test]
fn field_ids_and_type_lengths_are_kept() {
    let column = element(
        "c",
        vec![
            (1, Value::I32(7)),
            (2, Value::I32(16)),
            (3, Value::I32(0)),
            (9, Value::I32(42)),
        ],
    );
    let group_with_length = element(
        "g",
        vec![(2, Value::I32(8)), (3, Value::I32(1)), (5, Value::I32(1))],
    );
    let schema = schema_of(vec![root(1), group_with_length, column]).unwrap();
    let group = schema.node(1).unwrap();
    assert_eq!(group.type_length(), None);
    let decoded = schema.column(0).unwrap();
    assert_eq!(
        decoded.physical_type(),
        Some(PhysicalType::FixedLenByteArray)
    );
    assert_eq!(decoded.type_length(), Some(16));
    assert_eq!(decoded.field_id(), Some(42));
}

#[test]
fn a_schema_that_is_not_one_tree_is_rejected() {
    let problem = |elements, problem, element| {
        assert_eq!(
            schema_of(elements),
            Err(FooterError::Schema { problem, element })
        );
    };
    problem(vec![], SchemaProblem::Empty, 0);
    problem(
        vec![root(2), leaf("a", 1, 0)],
        SchemaProblem::ChildrenMissing,
        2,
    );
    problem(
        vec![root(1), leaf("a", 1, 0), leaf("b", 1, 0)],
        SchemaProblem::ExtraRoot,
        2,
    );
    problem(vec![root(0), leaf("a", 1, 0)], SchemaProblem::ExtraRoot, 1);
    let no_repetition = element("a", vec![(1, Value::I32(1))]);
    problem(
        vec![root(1), no_repetition],
        SchemaProblem::RepetitionMissing,
        1,
    );
    // A group needs one too, and a repetition with the wrong wire type is skipped as
    // unknown, so it counts as missing instead of changing the levels below it.
    let group_without = element("g", vec![(5, Value::I32(1))]);
    problem(
        vec![root(1), group_without, leaf("a", 1, 0)],
        SchemaProblem::RepetitionMissing,
        1,
    );
    let mistyped = element("g", vec![(3, Value::I64(1)), (5, Value::I32(1))]);
    problem(
        vec![root(1), mistyped, leaf("a", 1, 0)],
        SchemaProblem::RepetitionMissing,
        1,
    );
    problem(
        vec![root(1), leaf("a", 7, 0)],
        SchemaProblem::LengthMissing,
        1,
    );
    let zero_length_flba = element(
        "a",
        vec![(1, Value::I32(7)), (2, Value::I32(0)), (3, Value::I32(0))],
    );
    problem(
        vec![root(1), zero_length_flba],
        SchemaProblem::LengthMissing,
        1,
    );
}

#[test]
fn an_empty_schema_and_an_empty_group_have_no_columns() {
    let schema = schema_of(vec![root(0)]).unwrap();
    assert_eq!(schema.column_count(), 0);
    // A field with neither a type nor children is a group with nothing in it.
    let empty_group = element("g", vec![(3, Value::I32(1))]);
    let with_group = schema_of(vec![root(2), empty_group, leaf("a", 1, 0)]).unwrap();
    assert_eq!(with_group.column_count(), 1);
    assert_eq!(with_group.column(0).unwrap().index(), 2);
}

#[test]
fn invalid_schema_values_are_rejected() {
    let invalid = |fields: Vec<(i16, Value)>, field: u8| {
        assert!(matches!(
            schema_of(vec![root(1), element("c", fields)]),
            Err(FooterError::InvalidValue { structure: Structure::SchemaElement, field: found, .. })
                if found == field
        ));
    };
    invalid(vec![(1, Value::I32(8)), (3, Value::I32(0))], 1);
    invalid(vec![(1, Value::I32(1)), (3, Value::I32(3))], 3);
    invalid(
        vec![(1, Value::I32(1)), (3, Value::I32(0)), (5, Value::I32(-1))],
        5,
    );
    invalid(
        vec![(1, Value::I32(1)), (3, Value::I32(0)), (6, Value::I32(22))],
        6,
    );
    // A logical type with no member, and one with two.
    let none = Value::Struct(vec![]);
    let two = Value::Struct(vec![(1, Value::Struct(vec![])), (6, Value::Struct(vec![]))]);
    for logical_type in [none, two] {
        invalid(
            vec![(1, Value::I32(1)), (3, Value::I32(0)), (10, logical_type)],
            10,
        );
    }
}

#[test]
fn a_name_that_is_not_utf8_is_rejected() {
    let column = Value::Struct(vec![
        (1, Value::I32(1)),
        (3, Value::I32(0)),
        (4, Value::Binary(vec![0xFF, 0xFE])),
    ]);
    assert!(matches!(
        schema_of(vec![root(1), column]),
        Err(FooterError::InvalidUtf8 {
            structure: Structure::SchemaElement,
            field: 4,
            ..
        })
    ));
}

#[test]
fn a_schema_deeper_than_the_limit_is_rejected() {
    // A chain of nested groups ending in one leaf: the leaf is at depth `groups + 1`.
    let chain = |groups: usize| {
        let mut elements = vec![root(1)];
        elements.extend((0..groups).map(|_| group("g", 1, 1)));
        elements.push(leaf("leaf", 1, 1));
        footer_bytes(with_field(
            with_field(simple_fields(), 2, structs(elements)),
            4,
            structs(vec![]),
        ))
    };
    let limits = Limits::new().with_schema_depth_max(4);
    let Opened::File { schema, .. } = open(&tail_of(&chain(3)), FILE_SIZE, &limits, None).unwrap()
    else {
        panic!("the tail holds the whole footer");
    };
    let schema = schema.unwrap();
    let leaf = schema.column(0).unwrap();
    assert_eq!(leaf.definition_level_max(), 4);
    assert_eq!(leaf.path().len(), 4);
    assert_eq!(
        open(&tail_of(&chain(4)), FILE_SIZE, &limits, None).unwrap_err(),
        OpenError::Footer {
            footer_offset: FILE_SIZE - 8 - chain(4).len() as u64,
            source: FooterError::SchemaTooDeep {
                element: 5,
                limit: 4
            }
        }
    );
    // The deepest schema the limits allow at all keeps its levels within a byte.
    let deepest = Limits::new().with_schema_depth_max(u8::MAX);
    let Opened::File {
        schema: deepest_schema,
        ..
    } = open(&tail_of(&chain(254)), FILE_SIZE, &deepest, None).unwrap()
    else {
        panic!("the tail holds the whole footer");
    };
    let deepest_leaf = deepest_schema.unwrap();
    assert_eq!(deepest_leaf.column(0).unwrap().definition_level_max(), 255);
}

#[test]
fn a_shared_schema_is_recognized_by_its_bytes() {
    let (first, schema) = opened(simple_fields());
    // A second file of the same dataset: the same schema, other row groups.
    let other_rows = with_field(simple_fields(), 3, Value::I64(99));
    let other_rows = with_field(other_rows, 4, structs(vec![]));
    let tail = tail_of(&footer_bytes(other_rows));
    let Opened::File {
        metadata,
        schema: decoded,
    } = open(&tail, FILE_SIZE, &Limits::new(), Some(&schema)).unwrap()
    else {
        panic!("the tail holds the whole footer");
    };
    assert!(
        decoded.is_none(),
        "the supplied schema is this file's schema"
    );
    assert_eq!(metadata.version(), first.version());
    assert_eq!(
        (
            metadata.column_count(),
            metadata.row_count(),
            metadata.row_group_count()
        ),
        (2, 99, 0)
    );
}

#[test]
fn a_file_with_another_schema_is_decoded_as_usual() {
    let (_, schema) = opened(simple_fields());
    let renamed = with_field(
        simple_fields(),
        2,
        structs(vec![root(2), leaf("a", 1, 0), leaf("z", 1, 1)]),
    );
    let tail = tail_of(&footer_bytes(renamed));
    let Opened::File {
        schema: decoded, ..
    } = open(&tail, FILE_SIZE, &Limits::new(), Some(&schema)).unwrap()
    else {
        panic!("the tail holds the whole footer");
    };
    assert_eq!(decoded.unwrap().column(1).unwrap().name(), "z");
}

#[test]
fn a_shared_schema_still_checks_the_rest_of_the_footer() {
    let (_, schema) = opened(simple_fields());
    let open_shared = |fields: Vec<(i16, Value)>| {
        let tail = tail_of(&footer_bytes(fields));
        match open(&tail, FILE_SIZE, &Limits::new(), Some(&schema)) {
            Err(OpenError::Footer { source, .. }) => source,
            other => panic!("expected a footer error, got {other:?}"),
        }
    };
    // The same leading bytes, then a second version field.
    let mut repeated = simple_fields();
    repeated.push((1, Value::I32(2)));
    assert!(matches!(
        open_shared(repeated),
        FooterError::DuplicateField {
            structure: Structure::FileMetaData,
            field: 1,
            ..
        }
    ));
    // The same leading bytes, but a row group with a chunk too many.
    let row_groups = structs(vec![row_group(
        vec![
            chunk(column_metadata(4, 1)),
            chunk(column_metadata(5, 1)),
            chunk(column_metadata(6, 1)),
        ],
        1,
    )]);
    assert_eq!(
        open_shared(with_field(simple_fields(), 4, row_groups)),
        FooterError::ColumnCount {
            row_group: 0,
            found: 3,
            expected: 2
        }
    );
}

#[test]
fn a_schema_that_does_not_follow_the_version_is_never_shared() {
    // The schema first and the version second: valid, but the leading bytes are not the
    // version and then the schema, so they are not recorded.
    let mut fields = simple_fields();
    fields.swap(0, 1);
    let (_, schema) = opened(fields.clone());
    let tail = tail_of(&footer_bytes(fields));
    let Opened::File {
        schema: decoded, ..
    } = open(&tail, FILE_SIZE, &Limits::new(), Some(&schema)).unwrap()
    else {
        panic!("the tail holds the whole footer");
    };
    assert_eq!(decoded.unwrap(), schema);
}

// ---------------------------------------------------------------------------
// Extraction
// ---------------------------------------------------------------------------

/// A footer with one column and one row group whose chunk has the given metadata.
fn one_chunk(metadata: Vec<(i16, Value)>) -> Metadata {
    one_chunk_struct(chunk(metadata))
}

fn one_chunk_struct(column_chunk: Value) -> Metadata {
    let fields = with_field(simple_fields(), 2, structs(vec![root(1), leaf("a", 1, 1)]));
    let fields = with_field(fields, 4, structs(vec![row_group(vec![column_chunk], 5)]));
    opened(fields).0
}

/// The error extracting everything from a file with one chunk fails with.
fn chunk_error(metadata: &Metadata, request: &Request<'_>) -> FooterError {
    match metadata.extract(request, &mut ChunkFacts::new()) {
        Err(ExtractError::ColumnChunk {
            row_group: 0,
            column: 0,
            source,
        }) => source,
        other => panic!("expected a column chunk error, got {other:?}"),
    }
}

fn statistics_fields() -> Vec<(i16, Value)> {
    vec![
        (1, Value::Binary(vec![9, 9])),
        (2, Value::Binary(vec![1, 1])),
        (3, Value::I64(4)),
        (4, Value::I64(3)),
        (5, Value::Binary(vec![7, 0, 0, 0])),
        (6, Value::Binary(vec![2, 0, 0, 0])),
        (7, Value::Bool(true)),
        (8, Value::Bool(false)),
        (9, Value::I64(0)),
    ]
}

#[test]
fn locations_are_extracted_for_every_chunk() {
    let (metadata, _) = opened(simple_fields());
    let mut facts = ChunkFacts::new();
    let request = Request::new(Columns::All, 0..2).with_location();
    metadata.extract(&request, &mut facts).unwrap();
    assert_eq!((facts.row_group_count(), facts.column_count()), (2, 2));
    let found: Vec<_> = [slot(0, 0), slot(0, 1), slot(1, 0), slot(1, 1)]
        .map(|slot| *facts.location(slot).unwrap())
        .map(|location| {
            (
                location.start(),
                location.data_page_offset(),
                location.compressed_size(),
                location.uncompressed_size(),
            )
        })
        .into();
    let expected = [
        (4, 4, 100, 200),
        (104, 104, 50, 100),
        (154, 154, 100, 200),
        (254, 254, 60, 120),
    ];
    assert_eq!(found, expected);
    let location = facts.location(slot(1, 1)).unwrap();
    assert_eq!(location.dictionary_page_offset(), None);
    assert_eq!(location.value_count(), 100);
    assert_eq!(location.codec(), CompressionCodec::Zstd);
    let encodings = [Encoding::Plain, Encoding::Rle, Encoding::RleDictionary]
        .map(|encoding| location.encodings().contains(encoding));
    assert_eq!(encodings, [true, true, false]);

    // Facts outside the request are absent.
    assert!(facts.location(slot(2, 0)).is_none());
    assert!(facts.location(slot(0, 2)).is_none());
    assert!(
        facts.statistics(slot(0, 0)).is_none(),
        "statistics were not requested"
    );
}

/// Opens a file with one chunk that has the given `Statistics` fields, and extracts them.
fn statistics_of(statistics_fields: Vec<(i16, Value)>) -> (Metadata, ChunkFacts, Statistics) {
    let mut fields = column_metadata(4, 100);
    fields.push((12, Value::Struct(statistics_fields)));
    let metadata = one_chunk(fields);
    let mut facts = ChunkFacts::new();
    metadata
        .extract(&everything(&metadata), &mut facts)
        .unwrap();
    let statistics = *facts.statistics(slot(0, 0)).unwrap();
    (metadata, facts, statistics)
}

#[test]
fn statistics_are_extracted_with_their_bounds_in_the_footer() {
    let (metadata, facts, statistics) = statistics_of(statistics_fields());
    let counts = (
        statistics.null_count(),
        statistics.distinct_count(),
        statistics.nan_count(),
    );
    assert_eq!(counts, (Some(4), Some(3), Some(0)));
    assert_eq!(statistics.min(&metadata, &facts), Some(&[2, 0, 0, 0][..]));
    assert_eq!(statistics.max(&metadata, &facts), Some(&[7, 0, 0, 0][..]));
    assert_eq!(statistics.min_is_exact(), Some(false));
    assert_eq!(statistics.max_is_exact(), Some(true));
    assert!(!statistics.bounds_are_deprecated());
}

#[test]
fn the_older_bounds_are_used_only_when_there_are_no_newer_ones() {
    let old_only = statistics_fields()
        .into_iter()
        .filter(|(id, _)| matches!(id, 1 | 2))
        .collect();
    let (metadata, facts, statistics) = statistics_of(old_only);
    assert!(statistics.bounds_are_deprecated());
    assert_eq!(statistics.min(&metadata, &facts), Some(&[1, 1][..]));
    assert_eq!(statistics.max(&metadata, &facts), Some(&[9, 9][..]));
    assert_eq!(statistics.null_count(), None);
    assert_eq!(statistics.min_is_exact(), None);

    let one_newer = statistics_fields()
        .into_iter()
        .filter(|(id, _)| matches!(id, 1 | 2 | 5))
        .collect();
    let (newer_metadata, newer_facts, newer) = statistics_of(one_newer);
    assert!(!newer.bounds_are_deprecated());
    assert_eq!(newer.min(&newer_metadata, &newer_facts), None);
    assert_eq!(
        newer.max(&newer_metadata, &newer_facts),
        Some(&[7, 0, 0, 0][..])
    );
}

#[test]
fn a_chunk_without_statistics_has_empty_statistics() {
    let metadata = one_chunk(column_metadata(4, 100));
    let mut facts = ChunkFacts::new();
    metadata
        .extract(&everything(&metadata), &mut facts)
        .unwrap();
    let statistics = facts.statistics(slot(0, 0)).unwrap();
    assert_eq!(statistics.null_count(), None);
    assert_eq!(statistics.min(&metadata, &facts), None);
    assert_eq!(statistics.max(&metadata, &facts), None);
}

#[test]
fn the_chunk_starts_at_its_dictionary_page_when_it_has_one() {
    let start = |data: i64, dictionary: Option<i64>| {
        let mut fields = column_metadata(data, 100);
        if let Some(dictionary) = dictionary {
            fields[1] = (2, Value::List(ElementType::I32, vec![Value::I32(8)]));
            fields.push((11, Value::I64(dictionary)));
        }
        let metadata = one_chunk(fields);
        let mut facts = ChunkFacts::new();
        metadata
            .extract(&everything(&metadata), &mut facts)
            .unwrap();
        let location = *facts.location(slot(0, 0)).unwrap();
        (location.start(), location.dictionary_page_offset())
    };
    assert_eq!(start(500, None), (500, None));
    assert_eq!(start(500, Some(400)), (400, Some(400)));
    // Older writers left a zero, or an offset after the data, on a chunk with no
    // dictionary page.
    assert_eq!(start(500, Some(0)), (500, Some(0)));
    assert_eq!(start(500, Some(600)), (500, Some(600)));
}

#[test]
fn location_only_stops_before_trailing_metadata_fields() {
    // Build a one-chunk file where `ColumnMetaData` is followed by malformed statistics
    // (field 12). Location-only extraction skips inner fields after its wanted fields are
    // collected, so malformed statistics are never decoded.
    let make_file = |metadata_fields: Vec<(i16, Value)>| {
        let column_chunk = Value::Struct(vec![
            (2, Value::I64(0)),
            (3, Value::Struct(metadata_fields)),
        ]);
        let fields = vec![
            (1, Value::I32(1)),
            (2, structs(vec![root(1), leaf("a", 1, 0)])),
            (3, Value::I64(100)),
            (4, structs(vec![row_group(vec![column_chunk], 100)])),
        ];
        opened(fields).0
    };

    // Non-dictionary chunk: `encodings` has only `Plain` and `Rle`, so location-only
    // extraction skips trailing statistics once field 9 (`data_page_offset`) is read.
    let mut non_dict = column_metadata(500, 100);
    non_dict.push((12, Value::Struct(vec![(3, Value::I64(-1))])));
    let non_dict_meta = make_file(non_dict);
    let mut facts = ChunkFacts::new();
    let location_only = Request::new(Columns::All, 0..1).with_location();
    non_dict_meta.extract(&location_only, &mut facts).unwrap();
    let non_dict_location = facts.location(slot(0, 0)).unwrap();
    assert_eq!(non_dict_location.start(), 500);
    assert_eq!(non_dict_location.dictionary_page_offset(), None);
    // Asking for statistics still reads field 12 and surfaces the malformed value.
    assert!(matches!(
        chunk_error(&non_dict_meta, &location_only.with_statistics()),
        FooterError::InvalidValue {
            structure: Structure::Statistics,
            field: 3,
            ..
        }
    ));

    // Dictionary chunks (`PlainDictionary` = 2, `RleDictionary` = 8): location-only
    // extraction still reads field 11 (`dictionary_page_offset`), then skips trailing
    // statistics without decoding them.
    for dict_encoding in [2_i32, 8_i32] {
        let mut dict = column_metadata(500, 200);
        dict[1] = (
            2,
            Value::List(
                ElementType::I32,
                vec![Value::I32(dict_encoding), Value::I32(3)],
            ),
        );
        dict.push((11, Value::I64(400)));
        dict.push((12, Value::Struct(vec![(3, Value::I64(-1))])));
        let dict_meta = make_file(dict);
        dict_meta.extract(&location_only, &mut facts).unwrap();
        let dict_location = facts.location(slot(0, 0)).unwrap();
        assert_eq!(dict_location.start(), 400);
        assert_eq!(dict_location.dictionary_page_offset(), Some(400));
    }

    // Reversed field order on a non-dictionary chunk still decodes and skips cleanly once
    // field 2 clears the optional dictionary offset bit.
    let mut reversed = column_metadata(500, 100);
    reversed.reverse();
    let reversed_meta = one_chunk(reversed);
    reversed_meta.extract(&location_only, &mut facts).unwrap();
    let reversed_location = facts.location(slot(0, 0)).unwrap();
    assert_eq!(reversed_location.start(), 500);
    assert_eq!(reversed_location.dictionary_page_offset(), None);

    // A non-dictionary chunk that still carries a spurious field 11 (`dictionary_page_offset`)
    // must produce the exact same `Location` regardless of whether trailing `statistics`
    // (field 12) is also requested.
    let mut spurious_dict = column_metadata(500, 100);
    spurious_dict.push((11, Value::I64(400)));
    spurious_dict.push((12, Value::Struct(vec![(3, Value::I64(0))])));
    let spurious_meta = make_file(spurious_dict);
    let mut loc_only_facts = ChunkFacts::new();
    spurious_meta
        .extract(&location_only, &mut loc_only_facts)
        .unwrap();
    let mut loc_and_stats_facts = ChunkFacts::new();
    spurious_meta
        .extract(
            &Request::new(Columns::All, 0..1)
                .with_location()
                .with_statistics(),
            &mut loc_and_stats_facts,
        )
        .unwrap();
    assert_eq!(
        loc_only_facts.location(slot(0, 0)),
        loc_and_stats_facts.location(slot(0, 0))
    );
}

#[test]
fn empty_request_short_circuits_without_scanning_column_chunks() {
    // A corrupt chunk (missing `meta_data`, field 3) would fail if scanned, but an empty
    // request asks for neither location nor statistics and returns `Ok(())` after
    // validating bounds.
    let corrupt_chunk = Value::Struct(vec![(2, Value::I64(0))]);
    let metadata = one_chunk_struct(corrupt_chunk);
    let mut facts = ChunkFacts::new();
    metadata
        .extract(&Request::new(Columns::All, 0..1), &mut facts)
        .unwrap();
    assert_eq!((facts.row_group_count(), facts.column_count()), (1, 1));
    assert!(facts.location(slot(0, 0)).is_none());
    assert!(facts.statistics(slot(0, 0)).is_none());

    // Bounds validation still runs on an empty request.
    assert_eq!(
        metadata
            .extract(&Request::new(Columns::All, 0..2), &mut facts)
            .unwrap_err(),
        ExtractError::RowGroups {
            start: 0,
            end: 2,
            count: 1,
        }
    );
}

#[test]
fn only_the_requested_columns_and_row_groups_are_extracted() {
    let (metadata, _) = opened(simple_fields());
    let mut facts = ChunkFacts::new();
    let request = Request::new(Columns::Indices(&[1]), 1..2).with_location();
    metadata.extract(&request, &mut facts).unwrap();
    assert_eq!((facts.row_group_count(), facts.column_count()), (1, 1));
    assert_eq!(facts.location(slot(0, 0)).unwrap().start(), 254);
    assert!(facts.location(slot(0, 1)).is_none());

    // Columns come back in the order the request lists them, repeats included.
    let repeated = Request::new(Columns::Indices(&[1, 0, 1]), 0..2).with_location();
    metadata.extract(&repeated, &mut facts).unwrap();
    assert_eq!((facts.row_group_count(), facts.column_count()), (2, 3));
    let starts: Vec<_> = (0..2)
        .flat_map(|row_group| (0..3).map(move |column| slot(row_group, column)))
        .map(|slot| facts.location(slot).unwrap().start())
        .collect();
    assert_eq!(starts, [104, 4, 104, 254, 154, 254]);

    // A request for no row groups, or for no facts, extracts nothing and succeeds.
    metadata
        .extract(
            &Request::new(Columns::All, 2..2).with_location(),
            &mut facts,
        )
        .unwrap();
    assert_eq!(facts.row_group_count(), 0);
    metadata
        .extract(&Request::new(Columns::All, 0..2), &mut facts)
        .unwrap();
    assert!(facts.location(slot(0, 0)).is_none());
}

#[test]
fn a_request_outside_the_file_is_an_error_and_leaves_no_facts() {
    let (metadata, _) = opened(simple_fields());
    let mut facts = ChunkFacts::new();
    // Each bad request follows a good one, whose facts must not outlive the error.
    let mut rejected = |request: &Request<'_>| {
        let good = Request::new(Columns::All, 0..2).with_location();
        metadata.extract(&good, &mut facts).unwrap();
        assert!(facts.location(slot(0, 0)).is_some());
        let error = metadata.extract(request, &mut facts).unwrap_err();
        assert_eq!((facts.row_group_count(), facts.column_count()), (0, 0));
        assert!(facts.location(slot(0, 0)).is_none());
        error
    };
    assert_eq!(
        rejected(&Request::new(Columns::All, 1..3).with_location()),
        ExtractError::RowGroups {
            start: 1,
            end: 3,
            count: 2
        }
    );
    #[expect(
        clippy::reversed_empty_ranges,
        reason = "the reversed range is the case"
    )]
    let backwards = Request::new(Columns::All, 2..1).with_location();
    assert!(matches!(
        rejected(&backwards),
        ExtractError::RowGroups { .. }
    ));
    assert_eq!(
        rejected(&Request::new(Columns::Indices(&[0, 2]), 0..1).with_location()),
        ExtractError::Column {
            column: 2,
            count: 2
        }
    );
}

#[test]
fn a_malformed_chunk_fails_only_the_requests_that_cover_it() {
    // The second column's chunk in the second row group has a negative value count.
    let bad = with_field(column_metadata(254, 60), 5, Value::I64(-1));
    let row_groups = structs(vec![
        row_group(
            vec![
                chunk(column_metadata(4, 100)),
                chunk(column_metadata(104, 50)),
            ],
            10,
        ),
        row_group(vec![chunk(column_metadata(154, 100)), chunk(bad)], 7),
    ]);
    // Opening does not decode column chunks, so the file opens.
    let (metadata, _) = opened(with_field(simple_fields(), 4, row_groups));
    let mut facts = ChunkFacts::new();
    metadata
        .extract(
            &Request::new(Columns::Indices(&[0]), 0..2).with_location(),
            &mut facts,
        )
        .unwrap();
    metadata
        .extract(
            &Request::new(Columns::All, 0..1).with_location(),
            &mut facts,
        )
        .unwrap();
    assert_eq!(facts.location(slot(0, 1)).unwrap().start(), 104);

    let error = metadata
        .extract(&everything(&metadata), &mut facts)
        .unwrap_err();
    assert!(matches!(
        error,
        ExtractError::ColumnChunk {
            row_group: 1,
            column: 1,
            source: FooterError::InvalidValue {
                structure: Structure::ColumnMetaData,
                field: 5,
                ..
            }
        }
    ));
    // A failed extraction leaves nothing to read, old or new.
    assert_eq!((facts.row_group_count(), facts.column_count()), (0, 0));
    assert!(facts.location(slot(0, 0)).is_none());
}

#[test]
fn only_the_requested_facts_are_decoded() {
    // Statistics with a negative null count, in a chunk whose location is fine.
    let mut fields = column_metadata(4, 100);
    fields.push((12, Value::Struct(vec![(3, Value::I64(-1))])));
    let metadata = one_chunk(fields);
    let mut facts = ChunkFacts::new();
    metadata
        .extract(
            &Request::new(Columns::All, 0..1).with_location(),
            &mut facts,
        )
        .unwrap();
    assert_eq!(facts.location(slot(0, 0)).unwrap().start(), 4);
    let statistics = Request::new(Columns::All, 0..1).with_statistics();
    assert!(matches!(
        chunk_error(&metadata, &statistics),
        FooterError::InvalidValue {
            structure: Structure::Statistics,
            field: 3,
            ..
        }
    ));
}

/// One `PageEncodingStats`: a page type, an encoding, and a count of pages.
fn page_encoding_stats(page_type: i32, encoding: i32, count: i32) -> Value {
    Value::Struct(vec![
        (1, Value::I32(page_type)),
        (2, Value::I32(encoding)),
        (3, Value::I32(count)),
    ])
}

/// A chunk's fields with the given `encoding_stats`.
fn with_encoding_stats(entries: Vec<Value>) -> Vec<(i16, Value)> {
    let mut fields = column_metadata(4, 100);
    fields.push((13, structs(entries)));
    fields
}

/// The data page encodings extracted from a file with one chunk, as whether the set
/// holds `Plain`, `PlainDictionary`, and `RleDictionary`.
fn data_page_encodings_of(metadata: &Metadata) -> Option<[bool; 3]> {
    let mut facts = ChunkFacts::new();
    let request = Request::new(Columns::All, 0..1).with_data_page_encodings();
    metadata.extract(&request, &mut facts).unwrap();
    let location = facts.location(slot(0, 0)).unwrap();
    assert_eq!(location.start(), 4, "the location comes with the encodings");
    let encodings = location.data_page_encodings()?;
    Some(
        [
            Encoding::Plain,
            Encoding::PlainDictionary,
            Encoding::RleDictionary,
        ]
        .map(|encoding| encodings.contains(encoding)),
    )
}

#[test]
fn data_page_encodings_leave_out_other_pages() {
    // A dictionary page in the older dictionary encoding, data pages of both versions,
    // and an index page.
    let mixed = one_chunk(with_encoding_stats(vec![
        page_encoding_stats(2, 2, 1),
        page_encoding_stats(0, 8, 3),
        page_encoding_stats(3, 0, 1),
        page_encoding_stats(1, 2, 1),
    ]));
    assert_eq!(data_page_encodings_of(&mixed), Some([true, false, true]));
    // Only dictionary-encoded data pages.
    let dictionary_only = one_chunk(with_encoding_stats(vec![
        page_encoding_stats(2, 0, 1),
        page_encoding_stats(0, 8, 7),
    ]));
    assert_eq!(
        data_page_encodings_of(&dictionary_only),
        Some([false, false, true])
    );
    // An entry counts even when it gives no pages, as in arrow-rs.
    let no_pages = one_chunk(with_encoding_stats(vec![
        page_encoding_stats(0, 8, 7),
        page_encoding_stats(0, 0, 0),
    ]));
    assert_eq!(data_page_encodings_of(&no_pages), Some([true, false, true]));
    // Page counts of every encoded length, the largest a count can be included.
    for count in [63, 64, 8191, 8192, i32::MAX] {
        let counted = one_chunk(with_encoding_stats(vec![
            page_encoding_stats(2, 0, 1),
            page_encoding_stats(3, 8, count),
        ]));
        assert_eq!(
            data_page_encodings_of(&counted),
            Some([false, false, true]),
            "{count} pages"
        );
    }
    // More entries than a short list holds.
    let mut entries = vec![page_encoding_stats(0, 0, 1)];
    entries.resize(20, page_encoding_stats(2, 2, 1));
    let long = one_chunk(with_encoding_stats(entries));
    assert_eq!(data_page_encodings_of(&long), Some([true, false, false]));
    // An entry with its fields out of order and a field of a later format.
    let entry = Value::Struct(vec![
        (3, Value::I32(1)),
        (2, Value::I32(8)),
        (1, Value::I32(3)),
        (9, text("a field of a later format")),
    ]);
    let reordered = one_chunk(with_encoding_stats(vec![entry]));
    assert_eq!(
        data_page_encodings_of(&reordered),
        Some([false, false, true])
    );
}

#[test]
fn data_page_encodings_are_absent_unless_recorded_and_requested() {
    // A footer that records none.
    let unrecorded = one_chunk(column_metadata(4, 100));
    assert_eq!(data_page_encodings_of(&unrecorded), None);
    // An empty list is recorded: the chunk has no data pages.
    let empty = one_chunk(with_encoding_stats(vec![]));
    assert_eq!(data_page_encodings_of(&empty), Some([false, false, false]));
    // Recorded, but not requested.
    let metadata = one_chunk(with_encoding_stats(vec![page_encoding_stats(0, 8, 1)]));
    let mut facts = ChunkFacts::new();
    let request = Request::new(Columns::All, 0..1)
        .with_location()
        .with_statistics();
    let mut extracted = |asked: &Request<'_>| {
        metadata.extract(asked, &mut facts).unwrap();
        facts.location(slot(0, 0)).unwrap().data_page_encodings()
    };
    assert_eq!(extracted(&request), None);
    // Storage that held encodings does not keep them for the next request.
    assert!(extracted(&everything(&metadata)).is_some());
    assert_eq!(extracted(&request), None);
}

#[test]
fn malformed_encoding_stats_fail_only_the_requests_that_read_them() {
    let invalid = |entry: Value, field: u8| {
        let metadata = one_chunk(with_encoding_stats(vec![
            page_encoding_stats(0, 8, 1),
            entry,
        ]));
        // Locations and statistics do not read the list.
        let request = Request::new(Columns::All, 0..1)
            .with_location()
            .with_statistics();
        metadata.extract(&request, &mut ChunkFacts::new()).unwrap();
        assert!(matches!(
            chunk_error(&metadata, &everything(&metadata)),
            FooterError::InvalidValue { structure: Structure::PageEncodingStats, field: found, .. }
                if found == field
        ));
    };
    // A page type and an encoding the format does not have, and a negative count.
    invalid(page_encoding_stats(4, 0, 1), 1);
    invalid(page_encoding_stats(-1, 0, 1), 1);
    invalid(page_encoding_stats(0, 1, 1), 2);
    invalid(page_encoding_stats(0, 11, 1), 2);
    invalid(page_encoding_stats(0, -1, 1), 2);
    invalid(page_encoding_stats(0, 0, -1), 3);
    // The same holds for an entry that does not describe data pages.
    invalid(page_encoding_stats(2, 1, 1), 2);

    for field in [1_u8, 2, 3] {
        let Value::Struct(mut entry) = page_encoding_stats(0, 8, 1) else {
            unreachable!("an entry is a structure");
        };
        entry.retain(|(id, _)| *id != i16::from(field));
        let metadata = one_chunk(with_encoding_stats(vec![Value::Struct(entry)]));
        assert_eq!(
            chunk_error(&metadata, &everything(&metadata)),
            FooterError::MissingField {
                structure: Structure::PageEncodingStats,
                field
            }
        );
    }

    let repeated = Value::Struct(vec![
        (1, Value::I32(0)),
        (2, Value::I32(8)),
        (3, Value::I32(1)),
        (2, Value::I32(0)),
    ]);
    let metadata = one_chunk(with_encoding_stats(vec![repeated]));
    assert!(matches!(
        chunk_error(&metadata, &everything(&metadata)),
        FooterError::DuplicateField {
            structure: Structure::PageEncodingStats,
            field: 2,
            ..
        }
    ));

    // A list of something other than structures.
    let mut fields = column_metadata(4, 100);
    fields.push((13, Value::List(ElementType::I32, vec![Value::I32(0)])));
    let mistyped = one_chunk(fields);
    assert!(matches!(
        chunk_error(&mistyped, &everything(&mistyped)),
        FooterError::InvalidValue {
            structure: Structure::ColumnMetaData,
            field: 13,
            ..
        }
    ));
}

#[test]
fn each_required_location_field_is_required() {
    for field in [2, 4, 5, 6, 7, 9] {
        let metadata = one_chunk(without_field(column_metadata(4, 100), i16::from(field)));
        assert_eq!(
            chunk_error(&metadata, &everything(&metadata)),
            FooterError::MissingField {
                structure: Structure::ColumnMetaData,
                field
            }
        );
        // Statistics alone do not need it.
        let statistics = Request::new(Columns::All, 0..1).with_statistics();
        metadata
            .extract(&statistics, &mut ChunkFacts::new())
            .unwrap();
    }
    let no_metadata = one_chunk_struct(Value::Struct(vec![(2, Value::I64(0))]));
    assert_eq!(
        chunk_error(&no_metadata, &everything(&no_metadata)),
        FooterError::MissingField {
            structure: Structure::ColumnChunk,
            field: 3
        }
    );
}

#[test]
fn invalid_chunk_values_are_rejected() {
    let invalid = |metadata: Vec<(i16, Value)>, field: u8| {
        let metadata = one_chunk(metadata);
        assert!(matches!(
            chunk_error(&metadata, &everything(&metadata)),
            FooterError::InvalidValue { structure: Structure::ColumnMetaData, field: found, .. }
                if found == field
        ));
    };
    // A codec and an encoding the format does not have.
    invalid(with_field(column_metadata(4, 1), 4, Value::I32(8)), 4);
    let encodings = |codes: Vec<i32>| {
        Value::List(
            ElementType::I32,
            codes.into_iter().map(Value::I32).collect(),
        )
    };
    for bad in [vec![1], vec![11], vec![-1], vec![0, 64]] {
        invalid(with_field(column_metadata(4, 1), 2, encodings(bad)), 2);
    }
    let strings = Value::List(ElementType::Binary, vec![text("PLAIN")]);
    invalid(with_field(column_metadata(4, 1), 2, strings), 2);
    // A chunk that starts or ends outside the file.
    let beyond = i64::try_from(FILE_SIZE).unwrap();
    invalid(column_metadata(beyond + 1, 1), 9);
    invalid(column_metadata(beyond - 10, 11), 7);
    invalid(column_metadata(4, i64::MAX), 7);
    // Dictionary page precedes data page, but `data_page_offset > dict + compressed_size`.
    let mut data_past_end = column_metadata(500, 50);
    data_past_end[1] = (2, Value::List(ElementType::I32, vec![Value::I32(8)]));
    data_past_end.push((11, Value::I64(400)));
    invalid(data_past_end, 9);
    // Dictionary page offset exceeds `file_size` even when `dict >= data`.
    let mut dict_past_file = column_metadata(500, 50);
    dict_past_file[1] = (2, Value::List(ElementType::I32, vec![Value::I32(8)]));
    dict_past_file.push((11, Value::I64(beyond + 1)));
    invalid(dict_past_file, 11);
}

fn chunk_with_outer_fields(outer_fields: Vec<(i16, Value)>) -> Metadata {
    let mut fields = vec![
        (2, Value::I64(0)),
        (3, Value::Struct(column_metadata(4, 100))),
    ];
    fields.extend(outer_fields);
    one_chunk_struct(Value::Struct(fields))
}

#[test]
fn page_index_locations_decode() {
    let page_index_request = Request::new(Columns::All, 0..1).with_page_index_locations();
    let mut facts = ChunkFacts::new();

    // Valid: both offset and column indexes.
    let both = chunk_with_outer_fields(vec![
        (4, Value::I64(200)),
        (5, Value::I32(32)),
        (6, Value::I64(240)),
        (7, Value::I32(48)),
    ]);
    both.extract(&page_index_request, &mut facts).unwrap();
    let both_locations = facts.page_index_locations(slot(0, 0)).unwrap();
    let offset_index = both_locations.offset_index().unwrap();
    assert_eq!(
        (
            offset_index.offset(),
            offset_index.size(),
            offset_index.end()
        ),
        (200, 32, 232)
    );
    let column_index = both_locations.column_index().unwrap();
    assert_eq!(
        (
            column_index.offset(),
            column_index.size(),
            column_index.end()
        ),
        (240, 48, 288)
    );

    // Valid: only offset index, only column index, and neither.
    let offset_only = chunk_with_outer_fields(vec![(4, Value::I64(200)), (5, Value::I32(16))]);
    offset_only
        .extract(&page_index_request, &mut facts)
        .unwrap();
    let offset_only_locations = facts.page_index_locations(slot(0, 0)).unwrap();
    assert!(offset_only_locations.offset_index().is_some());
    assert!(offset_only_locations.column_index().is_none());

    let column_only = chunk_with_outer_fields(vec![(6, Value::I64(200)), (7, Value::I32(16))]);
    column_only
        .extract(&page_index_request, &mut facts)
        .unwrap();
    let column_only_locations = facts.page_index_locations(slot(0, 0)).unwrap();
    assert!(column_only_locations.offset_index().is_none());
    assert!(column_only_locations.column_index().is_some());

    let neither = chunk_with_outer_fields(vec![]);
    neither.extract(&page_index_request, &mut facts).unwrap();
    let neither_locations = facts.page_index_locations(slot(0, 0)).unwrap();
    assert!(neither_locations.offset_index().is_none());
    assert!(neither_locations.column_index().is_none());

    // Early-break: when page index locations are not requested, a location-only request
    // stops inside `ColumnMetaData` and does not decode malformed outer fields 4–7.
    let bad_outer = chunk_with_outer_fields(vec![(4, Value::I64(-1))]);
    let location_only = Request::new(Columns::All, 0..1).with_location();
    bad_outer.extract(&location_only, &mut facts).unwrap();
    assert!(facts.page_index_locations(slot(0, 0)).is_none());
}

#[test]
fn page_index_locations_reject_malformed_fields() {
    let page_index_request = Request::new(Columns::All, 0..1).with_page_index_locations();

    // Invalid values: negative offsets, negative/zero lengths, out-of-bounds ranges.
    let beyond = i64::try_from(FILE_SIZE).unwrap();
    let assert_invalid = |outer: Vec<(i16, Value)>, expected_field: u8| {
        let metadata = chunk_with_outer_fields(outer);
        assert!(matches!(
            chunk_error(&metadata, &page_index_request),
            FooterError::InvalidValue {
                structure: Structure::ColumnChunk,
                field,
                ..
            } if field == expected_field
        ));
    };
    assert_invalid(vec![(4, Value::I64(-1)), (5, Value::I32(10))], 4);
    assert_invalid(vec![(4, Value::I64(10)), (5, Value::I32(-1))], 5);
    assert_invalid(vec![(4, Value::I64(10)), (5, Value::I32(0))], 5);
    assert_invalid(vec![(4, Value::I64(beyond)), (5, Value::I32(1))], 4);
    assert_invalid(vec![(4, Value::I64(beyond - 5)), (5, Value::I32(6))], 5);
    assert_invalid(vec![(4, Value::I64(i64::MAX)), (5, Value::I32(1))], 4);
    assert_invalid(vec![(6, Value::I64(-1)), (7, Value::I32(10))], 6);
    assert_invalid(vec![(6, Value::I64(10)), (7, Value::I32(-1))], 7);
    assert_invalid(vec![(6, Value::I64(10)), (7, Value::I32(0))], 7);
    assert_invalid(vec![(6, Value::I64(beyond)), (7, Value::I32(1))], 6);
    assert_invalid(vec![(6, Value::I64(beyond - 5)), (7, Value::I32(6))], 7);

    // Mismatched pairs: offset without length or length without offset.
    let assert_missing = |outer: Vec<(i16, Value)>, expected_field: u8| {
        let metadata = chunk_with_outer_fields(outer);
        assert_eq!(
            chunk_error(&metadata, &page_index_request),
            FooterError::MissingField {
                structure: Structure::ColumnChunk,
                field: expected_field,
            }
        );
    };
    assert_missing(vec![(4, Value::I64(200))], 5);
    assert_missing(vec![(5, Value::I32(16))], 4);
    assert_missing(vec![(6, Value::I64(200))], 7);
    assert_missing(vec![(7, Value::I32(16))], 6);

    // Duplicate outer page-index fields are rejected.
    for (field, value) in [
        (4, Value::I64(200)),
        (5, Value::I32(16)),
        (6, Value::I64(200)),
        (7, Value::I32(16)),
    ] {
        let metadata = chunk_with_outer_fields(vec![(field, value.clone()), (field, value)]);
        assert!(matches!(
            chunk_error(&metadata, &page_index_request),
            FooterError::DuplicateField {
                structure: Structure::ColumnChunk,
                field: found,
                ..
            } if found == u8::try_from(field).unwrap()
        ));
    }
}

#[test]
fn bloom_filter_location_decode_and_validation() {
    let chunk_with_bloom = |extra_inner: Vec<(i16, Value)>| {
        let mut inner = column_metadata(4, 100);
        inner.extend(extra_inner);
        one_chunk(inner)
    };
    let bloom_request = Request::new(Columns::All, 0..1).with_bloom_filter_locations();
    let mut facts = ChunkFacts::new();

    // Valid: offset + length (Parquet >= 2.10).
    let with_length = chunk_with_bloom(vec![(14, Value::I64(300)), (15, Value::I32(64))]);
    with_length.extract(&bloom_request, &mut facts).unwrap();
    let bloom_with_len = facts.bloom_filter_location(slot(0, 0)).unwrap();
    assert_eq!(bloom_with_len.offset(), 300);
    assert_eq!(bloom_with_len.size(), Some(64));

    // Valid: offset without length (Parquet < 2.10).
    let without_length = chunk_with_bloom(vec![(14, Value::I64(300))]);
    without_length.extract(&bloom_request, &mut facts).unwrap();
    let bloom_without_len = facts.bloom_filter_location(slot(0, 0)).unwrap();
    assert_eq!(bloom_without_len.offset(), 300);
    assert_eq!(bloom_without_len.size(), None);

    // Valid: no Bloom filter.
    let none = chunk_with_bloom(vec![]);
    none.extract(&bloom_request, &mut facts).unwrap();
    assert!(facts.bloom_filter_location(slot(0, 0)).is_none());

    // Invalid values: negative offset, negative/zero length, out-of-bounds.
    let beyond = i64::try_from(FILE_SIZE).unwrap();
    let assert_invalid = |extra: Vec<(i16, Value)>, expected_field: u8| {
        let metadata = chunk_with_bloom(extra);
        assert!(matches!(
            chunk_error(&metadata, &bloom_request),
            FooterError::InvalidValue {
                structure: Structure::ColumnMetaData,
                field,
                ..
            } if field == expected_field
        ));
    };
    assert_invalid(vec![(14, Value::I64(-1))], 14);
    assert_invalid(vec![(14, Value::I64(10)), (15, Value::I32(-1))], 15);
    assert_invalid(vec![(14, Value::I64(10)), (15, Value::I32(0))], 15);
    assert_invalid(vec![(14, Value::I64(beyond))], 14);
    assert_invalid(vec![(14, Value::I64(beyond)), (15, Value::I32(1))], 14);
    assert_invalid(vec![(14, Value::I64(beyond - 5)), (15, Value::I32(6))], 15);

    // Length without offset is rejected as missing field 14.
    let length_only = chunk_with_bloom(vec![(15, Value::I32(64))]);
    assert_eq!(
        chunk_error(&length_only, &bloom_request),
        FooterError::MissingField {
            structure: Structure::ColumnMetaData,
            field: 14,
        }
    );

    // Duplicate Bloom filter fields are rejected.
    for (field, value) in [(14, Value::I64(300)), (15, Value::I32(64))] {
        let metadata = chunk_with_bloom(vec![(field, value.clone()), (field, value)]);
        assert!(matches!(
            chunk_error(&metadata, &bloom_request),
            FooterError::DuplicateField {
                structure: Structure::ColumnMetaData,
                field: found,
                ..
            } if found == u8::try_from(field).unwrap()
        ));
    }

    // Early-break: when Bloom filter is not requested, location-only skips fields 14–15.
    let bad_bloom = chunk_with_bloom(vec![(14, Value::I64(-1))]);
    let location_only = Request::new(Columns::All, 0..1).with_location();
    bad_bloom.extract(&location_only, &mut facts).unwrap();
    assert!(facts.bloom_filter_location(slot(0, 0)).is_none());

    // Early-break: when both 14 and 15 are present and no outer fields are requested,
    // `column_metadata_decode` stops after field 15 (before a trailing duplicate field 5).
    let trailing_duplicate = chunk_with_bloom(vec![
        (14, Value::I64(300)),
        (15, Value::I32(64)),
        (5, Value::I64(1)),
    ]);
    let location_and_bloom = Request::new(Columns::All, 0..1)
        .with_location()
        .with_bloom_filter_locations();
    trailing_duplicate
        .extract(&location_and_bloom, &mut facts)
        .unwrap();
    let early_bloom = facts.bloom_filter_location(slot(0, 0)).unwrap();
    assert_eq!((early_bloom.offset(), early_bloom.size()), (300, Some(64)));
}

#[test]
fn a_repeated_or_mistyped_chunk_field_is_handled_as_in_the_footer() {
    let mut repeated = column_metadata(4, 100);
    repeated.push((11, Value::I64(2)));
    repeated.push((5, Value::I64(1)));
    let metadata = one_chunk(repeated);
    // The repeat comes after every field a location needs, so a location request stops
    // before it; asking for statistics as well reads to the end of the structure, since
    // the chunk has none, and finds it.
    let location = Request::new(Columns::All, 0..1).with_location();
    metadata.extract(&location, &mut ChunkFacts::new()).unwrap();
    assert!(matches!(
        chunk_error(&metadata, &everything(&metadata)),
        FooterError::DuplicateField {
            structure: Structure::ColumnMetaData,
            field: 5,
            ..
        }
    ));
    // A value count that is an `i32` is skipped, so the field is missing.
    let mistyped = one_chunk(with_field(column_metadata(4, 100), 5, Value::I32(100)));
    assert_eq!(
        chunk_error(&mistyped, &everything(&mistyped)),
        FooterError::MissingField {
            structure: Structure::ColumnMetaData,
            field: 5
        }
    );
}

#[test]
fn a_chunk_in_another_file_or_an_encrypted_chunk_is_unsupported() {
    let external = Value::Struct(vec![
        (1, text("other.parquet")),
        (2, Value::I64(0)),
        (3, Value::Struct(column_metadata(4, 100))),
    ]);
    let metadata = one_chunk_struct(external);
    assert!(matches!(
        chunk_error(&metadata, &everything(&metadata)),
        FooterError::Unsupported {
            feature: Unsupported::ExternalFile,
            ..
        }
    ));
    let encrypted = Value::Struct(vec![(2, Value::I64(0)), (9, text("ciphertext"))]);
    let encrypted = one_chunk_struct(encrypted);
    assert!(matches!(
        chunk_error(&encrypted, &everything(&encrypted)),
        FooterError::Unsupported {
            feature: Unsupported::Encryption,
            ..
        }
    ));
    // When extraction reaches the end of `ColumnMetaData` (e.g. optional statistics
    // requested but absent), outer `crypto_metadata` (field 8) is still rejected.
    // (In valid encrypted Parquet files with plaintext footers, `FileMetaData` field 8
    // `encryption_algorithm` is rejected up front at `open` time.)
    let plaintext_plus_crypto = Value::Struct(vec![
        (2, Value::I64(0)),
        (3, Value::Struct(column_metadata(4, 100))),
        (8, Value::Struct(vec![])),
    ]);
    let plaintext_plus_crypto = one_chunk_struct(plaintext_plus_crypto);
    assert!(matches!(
        chunk_error(&plaintext_plus_crypto, &everything(&plaintext_plus_crypto)),
        FooterError::Unsupported {
            feature: Unsupported::Encryption,
            ..
        }
    ));
}

// ---------------------------------------------------------------------------
// Real files, against arrow-rs
// ---------------------------------------------------------------------------

fn arrow_physical_type(physical_type: PhysicalType) -> ArrowType {
    match physical_type {
        PhysicalType::Boolean => ArrowType::BOOLEAN,
        PhysicalType::Int32 => ArrowType::INT32,
        PhysicalType::Int64 => ArrowType::INT64,
        PhysicalType::Int96 => ArrowType::INT96,
        PhysicalType::Float => ArrowType::FLOAT,
        PhysicalType::Double => ArrowType::DOUBLE,
        PhysicalType::ByteArray => ArrowType::BYTE_ARRAY,
        PhysicalType::FixedLenByteArray => ArrowType::FIXED_LEN_BYTE_ARRAY,
    }
}

/// Whether a bound stored in the footer is the one arrow-rs reports. arrow-rs parses a
/// fixed-width bound into a value and reports that value's bytes, so a stored bound with
/// extra bytes, or a boolean stored as something other than 0 or 1, differs in its bytes
/// but not in its value.
fn same_bound(physical_type: PhysicalType, ours: Option<&[u8]>, theirs: Option<&[u8]>) -> bool {
    match (ours, theirs) {
        (None, None) => true,
        (Some(ours), Some(theirs)) => match physical_type {
            PhysicalType::Boolean => (ours[0] != 0) == (theirs[0] != 0),
            _ => ours.starts_with(theirs),
        },
        _ => false,
    }
}

fn assert_schema_matches(name: &str, schema: &Schema, arrow: &ParquetMetaData) {
    let arrow_schema = arrow.file_metadata().schema_descr();
    assert_eq!(
        schema.column_count() as usize,
        arrow_schema.num_columns(),
        "{name}: columns"
    );
    for (index, theirs) in (0..).zip(arrow_schema.columns()) {
        let ours = schema.column(index).unwrap();
        let context = format!("{name}: column {index}");
        assert_eq!(ours.path(), theirs.path().parts(), "{context}: path");
        assert_eq!(
            arrow_physical_type(ours.physical_type().unwrap()),
            theirs.physical_type(),
            "{context}: physical type"
        );
        assert_eq!(
            i16::from(ours.definition_level_max()),
            theirs.max_def_level(),
            "{context}: definition level"
        );
        assert_eq!(
            i16::from(ours.repetition_level_max()),
            theirs.max_rep_level(),
            "{context}: repetition level"
        );
        if ours.physical_type() == Some(PhysicalType::FixedLenByteArray) {
            let length = i32::try_from(ours.type_length().unwrap()).unwrap();
            assert_eq!(length, theirs.type_length(), "{context}: type length");
        }
        assert_eq!(
            ours.logical_type().is_some(),
            theirs.logical_type_ref().is_some()
                || theirs.converted_type() != parquet::basic::ConvertedType::NONE,
            "{context}: has a logical type"
        );
    }
}

fn assert_chunks_match(name: &str, metadata: &Metadata, schema: &Schema, arrow: &ParquetMetaData) {
    let mut facts = ChunkFacts::new();
    metadata
        .extract(&everything(metadata), &mut facts)
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    for (row_group, arrow_row_group) in (0..).zip(arrow.row_groups()) {
        assert_row_group_matches(name, metadata, row_group, arrow_row_group);
        for (column, theirs) in (0..).zip(arrow_row_group.columns()) {
            let context = format!("{name}: row group {row_group}, column {column}");
            let location = facts.location(slot(row_group, column)).unwrap();
            assert_location_matches(&context, location, theirs);
            let physical_type = schema.column(column).unwrap().physical_type().unwrap();
            let statistics = facts.statistics(slot(row_group, column)).unwrap();
            if let Some(theirs) = theirs.statistics() {
                assert_statistics_match(
                    &context,
                    metadata,
                    &facts,
                    physical_type,
                    statistics,
                    theirs,
                );
            }
            let page_indexes = facts.page_index_locations(slot(row_group, column)).unwrap();
            assert_eq!(
                page_indexes.column_index().map(|r| (r.offset(), r.size())),
                theirs
                    .column_index_offset()
                    .zip(theirs.column_index_length())
                    .map(|(offset, length)| (
                        u64::try_from(offset).unwrap(),
                        u32::try_from(length).unwrap(),
                    )),
                "{context}: column index location"
            );
            assert_eq!(
                page_indexes.offset_index().map(|r| (r.offset(), r.size())),
                theirs
                    .offset_index_offset()
                    .zip(theirs.offset_index_length())
                    .map(|(offset, length)| (
                        u64::try_from(offset).unwrap(),
                        u32::try_from(length).unwrap(),
                    )),
                "{context}: offset index location"
            );
            assert_eq!(
                facts
                    .bloom_filter_location(slot(row_group, column))
                    .map(|b| (b.offset(), b.size())),
                theirs.bloom_filter_offset().map(|offset| (
                    u64::try_from(offset).unwrap(),
                    theirs
                        .bloom_filter_length()
                        .map(|length| u32::try_from(length).unwrap()),
                )),
                "{context}: bloom filter location"
            );
            let size_stats = facts.size_statistics(slot(row_group, column)).unwrap();
            assert_eq!(
                size_stats.unencoded_byte_array_data_bytes(),
                theirs
                    .unencoded_byte_array_data_bytes()
                    .map(|bytes| u64::try_from(bytes).unwrap()),
                "{context}: unencoded byte array data bytes"
            );
            assert_eq!(
                size_stats.repetition_level_histogram(&facts),
                theirs
                    .repetition_level_histogram()
                    .map(|histogram| {
                        histogram
                            .values()
                            .iter()
                            .map(|&count| u64::try_from(count).unwrap())
                            .collect::<Vec<_>>()
                    })
                    .as_deref(),
                "{context}: repetition level histogram"
            );
            assert_eq!(
                size_stats.definition_level_histogram(&facts),
                theirs
                    .definition_level_histogram()
                    .map(|histogram| {
                        histogram
                            .values()
                            .iter()
                            .map(|&count| u64::try_from(count).unwrap())
                            .collect::<Vec<_>>()
                    })
                    .as_deref(),
                "{context}: definition level histogram"
            );
        }
    }
}

fn assert_row_group_matches(
    name: &str,
    metadata: &Metadata,
    row_group: u32,
    arrow_row_group: &parquet::file::metadata::RowGroupMetaData,
) {
    assert_eq!(
        metadata.row_group_row_count(row_group),
        u64::try_from(arrow_row_group.num_rows()).ok(),
        "{name}: row group {row_group} rows"
    );
    assert_eq!(
        metadata.row_group_byte_size(row_group),
        u64::try_from(arrow_row_group.total_byte_size()).ok(),
        "{name}: row group {row_group} bytes"
    );
    assert_eq!(
        metadata.row_group_file_offset(row_group),
        arrow_row_group
            .file_offset()
            .and_then(|offset| u64::try_from(offset).ok()),
        "{name}: row group {row_group} file offset"
    );
    // arrow-rs synthesizes `Some(row_group)` when a file omits Thrift field 7 (`ordinal`),
    // while Parkay reports `None` when absent and the stored value when present.
    if let Some(ordinal) = metadata.row_group_ordinal(row_group) {
        assert_eq!(
            Some(i32::from(ordinal)),
            arrow_row_group.ordinal(),
            "{name}: row group {row_group} ordinal"
        );
    }
    let ours_sorting: Option<Vec<(u32, bool, bool)>> = metadata
        .row_group_sorting_columns(row_group)
        .unwrap_or_else(|error| panic!("{name}: row group {row_group} sorting: {error}"))
        .map(|iter| {
            iter.map(|item| {
                let item = item.unwrap_or_else(|error| {
                    panic!("{name}: row group {row_group} sorting item: {error}")
                });
                (item.column_index(), item.descending(), item.nulls_first())
            })
            .collect()
        });
    let theirs_sorting: Option<Vec<(u32, bool, bool)>> =
        arrow_row_group.sorting_columns().map(|cols| {
            cols.iter()
                .map(|col| {
                    (
                        u32::try_from(col.column_idx).unwrap(),
                        col.descending,
                        col.nulls_first,
                    )
                })
                .collect()
        });
    assert_eq!(
        ours_sorting, theirs_sorting,
        "{name}: row group {row_group} sorting columns"
    );
}

fn assert_location_matches(context: &str, ours: &Location, theirs: &ColumnChunkMetaData) {
    let (start, size) = theirs.byte_range();
    let sizes = (
        ours.compressed_size(),
        ours.uncompressed_size(),
        ours.value_count(),
        ours.data_page_offset(),
    );
    let expected = (
        size,
        u64::try_from(theirs.uncompressed_size()).unwrap(),
        u64::try_from(theirs.num_values()).unwrap(),
        u64::try_from(theirs.data_page_offset()).unwrap(),
    );
    assert_eq!(sizes, expected, "{context}: sizes, values, data page");
    // arrow-rs starts a chunk at its dictionary page offset whatever it is; the two
    // agree wherever that offset is before the data.
    if theirs
        .dictionary_page_offset()
        .is_none_or(|dictionary| dictionary > 0 && dictionary < theirs.data_page_offset())
    {
        assert_eq!(ours.start(), start, "{context}: start");
    }
    assert_eq!(
        format!("{:?}", ours.codec()).to_uppercase(),
        format!("{:?}", theirs.compression_codec()).replace('_', ""),
        "{context}: codec"
    );
    // arrow-rs keeps the encoding statistics as the set of data page encodings.
    let ours = ours.data_page_encodings().map(|encodings| {
        [
            Encoding::Plain,
            Encoding::PlainDictionary,
            Encoding::Rle,
            Encoding::DeltaBinaryPacked,
            Encoding::DeltaLengthByteArray,
            Encoding::DeltaByteArray,
            Encoding::RleDictionary,
            Encoding::ByteStreamSplit,
        ]
        .map(|encoding| encodings.contains(encoding))
    });
    let theirs = theirs.page_encoding_stats_mask().map(|mask| {
        [
            ArrowEncoding::PLAIN,
            ArrowEncoding::PLAIN_DICTIONARY,
            ArrowEncoding::RLE,
            ArrowEncoding::DELTA_BINARY_PACKED,
            ArrowEncoding::DELTA_LENGTH_BYTE_ARRAY,
            ArrowEncoding::DELTA_BYTE_ARRAY,
            ArrowEncoding::RLE_DICTIONARY,
            ArrowEncoding::BYTE_STREAM_SPLIT,
        ]
        .map(|encoding| mask.is_set(encoding))
    });
    assert_eq!(ours, theirs, "{context}: data page encodings");
}

fn assert_statistics_match(
    context: &str,
    metadata: &Metadata,
    facts: &ChunkFacts,
    physical_type: PhysicalType,
    ours: &Statistics,
    theirs: &ArrowStatistics,
) {
    assert_eq!(
        (ours.null_count(), ours.distinct_count()),
        (theirs.null_count_opt(), theirs.distinct_count_opt()),
        "{context}: null and distinct counts"
    );
    assert!(
        same_bound(
            physical_type,
            ours.min(metadata, facts),
            theirs.min_bytes_opt()
        ),
        "{context}: minimum"
    );
    assert!(
        same_bound(
            physical_type,
            ours.max(metadata, facts),
            theirs.max_bytes_opt()
        ),
        "{context}: maximum"
    );
    let has_bound = theirs.min_bytes_opt().is_some() || theirs.max_bytes_opt().is_some();
    assert_eq!(
        ours.bounds_are_deprecated(),
        theirs.is_min_max_deprecated() && has_bound,
        "{context}: deprecated bounds"
    );
}

/// The files of parquet-testing, by name, with their bytes.
fn parquet_testing_files() -> Vec<(String, Vec<u8>)> {
    let directory =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/parquet-testing/data");
    let mut paths: Vec<_> = fs::read_dir(&directory)
        .unwrap_or_else(|error| {
            panic!(
                "{}: {error} (run `git submodule update --init`)",
                directory.display()
            )
        })
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension == "parquet")
        })
        .collect();
    paths.sort();
    assert!(paths.len() > 50, "found {} files", paths.len());
    paths
        .into_iter()
        .map(|path| {
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            (name, fs::read(&path).unwrap())
        })
        .collect()
}

/// The footer of a file, by its trailer.
fn footer_of(file: &[u8]) -> Option<&[u8]> {
    let (rest, trailer) = file.split_last_chunk::<8>()?;
    let size = u32::from_le_bytes(trailer[..4].try_into().unwrap());
    rest.get(rest.len().checked_sub(size as usize)?..)
}

/// Opens `file` again with the schema its first opening decoded, and checks that the
/// schema is recognized and everything else comes out the same.
fn assert_opens_the_same_with_its_schema_supplied(
    name: &str,
    file: &[u8],
    metadata: &Metadata,
    schema: &Schema,
) {
    let Opened::File {
        metadata: again,
        schema: decoded,
    } = open(file, file.len() as u64, &Limits::new(), Some(schema)).unwrap()
    else {
        panic!("{name}: the whole file was supplied");
    };
    // Every real writer puts the version and then the schema first, so the schema is
    // always recognized.
    assert!(decoded.is_none(), "{name}: schema decoded again");
    assert_eq!(again.version(), metadata.version(), "{name}");
    assert_eq!(again.row_count(), metadata.row_count(), "{name}");
    assert_eq!(again.column_count(), metadata.column_count(), "{name}");
    assert_eq!(
        again.row_group_count(),
        metadata.row_group_count(),
        "{name}"
    );
    assert_eq!(again.created_by(), metadata.created_by(), "{name}");
    let (mut first, mut second) = (ChunkFacts::new(), ChunkFacts::new());
    let ours = metadata.extract(&everything(metadata), &mut first);
    assert_eq!(
        again.extract(&everything(&again), &mut second),
        ours,
        "{name}"
    );
    for row_group in 0..first.row_group_count() {
        for column in 0..first.column_count() {
            let slot = slot(row_group, column);
            assert_eq!(first.location(slot), second.location(slot), "{name}");
            assert_eq!(first.statistics(slot), second.statistics(slot), "{name}");
        }
    }
}

#[test]
fn every_parquet_testing_file_matches_arrow_rs_with_and_without_its_schema_supplied() {
    let mut compared = 0;
    let mut rejected_by_us = Vec::new();
    for (name, file) in parquet_testing_files() {
        let file_size = file.len() as u64;
        let ours = open(&file, file_size, &Limits::new(), None);
        let theirs = footer_of(&file).map(ParquetMetaDataReader::decode_metadata);
        let Some(Ok(arrow)) = theirs else {
            // A file arrow-rs cannot read: we must only not panic, here or in extraction,
            // and must open it the same both ways.
            if let Ok(Opened::File { metadata, schema }) = ours {
                let schema = schema.unwrap();
                assert_opens_the_same_with_its_schema_supplied(&name, &file, &metadata, &schema);
            }
            continue;
        };
        let (metadata, schema) = match ours {
            Ok(Opened::File { metadata, schema }) => (metadata, schema.unwrap()),
            Ok(Opened::MissingBytes { .. }) => panic!("{name}: the whole file was supplied"),
            Err(error) => {
                rejected_by_us.push(format!("{name}: {error}"));
                continue;
            }
        };
        let file_metadata = arrow.file_metadata();
        assert_eq!(
            metadata.version(),
            file_metadata.version(),
            "{name}: version"
        );
        assert_eq!(
            metadata.row_count(),
            u64::try_from(file_metadata.num_rows()).unwrap(),
            "{name}: rows"
        );
        assert_eq!(
            metadata.created_by(),
            Ok(file_metadata.created_by()),
            "{name}"
        );
        assert_eq!(
            metadata.row_group_count() as usize,
            arrow.num_row_groups(),
            "{name}: row groups"
        );
        assert_eq!(
            metadata.key_value_metadata().count(),
            file_metadata.key_value_metadata().map_or(0, Vec::len),
            "{name}: key-value pairs"
        );
        assert_schema_matches(&name, &schema, &arrow);
        assert_chunks_match(&name, &metadata, &schema, &arrow);
        assert_opens_the_same_with_its_schema_supplied(&name, &file, &metadata, &schema);
        compared += 1;
    }
    // Files arrow-rs reads and we do not: only the ones with encrypted columns, which
    // arrow-rs reads the plaintext footer of when built without encryption.
    for rejection in &rejected_by_us {
        assert!(
            rejection.contains("encryption is not supported"),
            "unexpected rejection: {rejection}"
        );
    }
    assert!(compared > 50, "compared {compared} files");
}

// ---------------------------------------------------------------------------
// Passing over column chunks by comparing them
// ---------------------------------------------------------------------------

/// A column chunk at `offset` whose statistics have `bound` as both bounds.
fn chunk_bounded(offset: i64, bound: &[u8]) -> Value {
    chunk_sized(offset, 50, bound)
}

/// [`chunk_bounded`] for a chunk of `size` bytes.
fn chunk_sized(offset: i64, size: i64, bound: &[u8]) -> Value {
    let mut metadata = column_metadata(offset, size);
    metadata.push((
        12,
        Value::Struct(vec![
            (3, Value::I64(0)),
            (5, Value::Binary(bound.to_vec())),
            (6, Value::Binary(bound.to_vec())),
        ]),
    ));
    chunk(metadata)
}

/// A column chunk at `offset` that has a dictionary page, and so a field that
/// [`chunk_bounded`] has not, and no statistics.
fn chunk_with_dictionary(offset: i64) -> Value {
    let mut metadata = column_metadata(offset, 50);
    metadata.push((11, Value::I64(offset)));
    chunk(metadata)
}

/// Chunks laid end to end, as a row group's list holds them, and where each starts,
/// with the end of the last.
fn laid_out(chunks: &[Value]) -> (Vec<u8>, Vec<usize>) {
    let mut bytes = Vec::new();
    let mut bounds = vec![0];
    for chunk in chunks {
        bytes.extend(encoded(chunk));
        bounds.push(bytes.len());
    }
    (bytes, bounds)
}

/// Where the struct at `start` ends, by parsing it.
fn parsed_end(bytes: &[u8], start: usize) -> Result<usize, FooterError> {
    let mut reader = CompactReader::new(bytes, start);
    reader.skip(ElementType::Struct)?;
    Ok(reader.position())
}

/// Passes over the chunks of one column, one from each of as many row groups, with
/// room to spare, and checks that each is found to end where it does.
fn passed_over(chunks: &[Value]) -> Templates {
    let (bytes, bounds) = laid_out(chunks);
    let mut templates = Templates::new(1 << 20, u32::try_from(chunks.len()).unwrap());
    for bound in bounds.windows(2) {
        templates.row_group_begin();
        assert_eq!(templates.chunk_end(0, &bytes, bound[0]), Ok(bound[1]));
    }
    templates
}

#[test]
fn chunks_that_differ_only_in_values_and_their_lengths_are_passed_over_by_comparing() {
    let same_lengths = [
        chunk_bounded(100, b"aa"),
        chunk_bounded(150, b"zz"),
        chunk_bounded(200, b"mm"),
        chunk_bounded(250, b"qq"),
    ];
    let alike = passed_over(&same_lengths);
    assert_eq!(alike.hit_count(0), 3);
    assert_eq!(alike.miss_count(0), 0);
    assert_eq!(alike.variable_count(0), 0);

    let other_lengths = [
        chunk_bounded(100, b"aa"),
        // A longer offset and longer bounds.
        chunk_bounded(1_000_000, b"a bound much longer than the first"),
        // A shorter offset and empty bounds.
        chunk_bounded(3, b""),
        // The longest offset there is, and bounds whose lengths take two bytes.
        chunk_bounded(i64::MAX, &[0xFF; 300]),
    ];
    let templates = passed_over(&other_lengths);
    assert_eq!(templates.hit_count(0), 3);
    assert_eq!(templates.miss_count(0), 0);
    // The template has learned that the offset and the two bounds vary in length.
    assert_eq!(templates.variable_count(0), 3);
}

#[test]
fn an_integer_that_has_grown_replaces_the_template_when_many_row_groups_follow() {
    // An offset one byte longer than the template's, as a file's offsets get.
    let chunks = [chunk_bounded(100, b"aa"), chunk_bounded(1_000_000, b"bb")];
    let (bytes, bounds) = laid_out(&chunks);
    for (row_groups, replaced) in [(100, true), (10, false)] {
        let mut templates = Templates::new(1 << 20, row_groups);
        for bound in bounds.windows(2) {
            templates.row_group_begin();
            assert_eq!(templates.chunk_end(0, &bytes, bound[0]), Ok(bound[1]));
        }
        assert_eq!(templates.hit_count(0), 1);
        if replaced {
            // With many row groups to come, the second chunk is the template now.
            assert_eq!(templates.template_start(0), Some(bounds[1]));
            assert_eq!(templates.variable_count(0), 0);
        } else {
            // With few, the first stays, and remembers that the offset varies.
            assert_eq!(templates.template_start(0), Some(bounds[0]));
            assert_eq!(templates.variable_count(0), 1);
        }
    }
}

#[test]
fn a_template_with_no_room_for_more_varying_lengths_is_replaced() {
    let chunk_with_fields = |group_a_large: bool, group_b_large: bool| {
        let a_int = if group_a_large { 1_100_000 } else { 50 };
        let a_bound: &[u8] = if group_a_large {
            b"a bound much longer than the first"
        } else {
            b"aa"
        };
        let b_int = if group_b_large { 1_100_000 } else { 50 };
        let mut metadata = column_metadata(a_int, a_int);
        metadata[4] = (5, Value::I64(b_int)); // num_values
        metadata.push((10, Value::I64(b_int))); // index_page_offset
        metadata.push((
            12,
            Value::Struct(vec![
                (3, Value::I64(b_int)),
                (5, Value::Binary(a_bound.to_vec())),
                (6, Value::Binary(a_bound.to_vec())),
            ]),
        ));
        Value::Struct(vec![(2, Value::I64(b_int)), (3, Value::Struct(metadata))])
    };
    // Chunk 1 differs in 5 fields (uncompressed/compressed sizes, data offset, both
    // bounds), which fits in the template. Chunk 2 differs in 4 other fields
    // (file_offset, num_values, index_page_offset, null_count): 9 total, one more than
    // a template remembers, so chunk 2 replaces the template.
    let chunks = [
        chunk_with_fields(false, false),
        chunk_with_fields(true, false),
        chunk_with_fields(false, true),
        chunk_with_fields(false, true),
    ];
    let (bytes, bounds) = laid_out(&chunks);
    let mut templates = Templates::new(1 << 20, 4);
    for (index, bound) in bounds.windows(2).enumerate() {
        templates.row_group_begin();
        assert_eq!(templates.chunk_end(0, &bytes, bound[0]), Ok(bound[1]));
        let (expected_template, expected_variables) = match index {
            0 => (bounds[0], 0),
            1 => (bounds[0], 5),
            _ => (bounds[2], 0),
        };
        assert_eq!(templates.template_start(0), Some(expected_template));
        assert_eq!(templates.variable_count(0), expected_variables);
    }
    assert_eq!(templates.hit_count(0), 3);
    assert_eq!(templates.miss_count(0), 0);
}

/// Passes over two columns' chunks, row group by row group: `chunks` holds the first
/// column's chunk and then the second's for each row group.
fn passed_over_in_pairs(chunks: &[Value]) -> Templates {
    let (bytes, bounds) = laid_out(chunks);
    let row_groups = u32::try_from(chunks.len() / 2).unwrap();
    let mut templates = Templates::new(bytes.len(), row_groups);
    for (index, bound) in bounds.windows(2).enumerate() {
        let column = u32::try_from(index % 2).unwrap();
        if column == 0 {
            templates.row_group_begin();
        }
        assert_eq!(templates.chunk_end(column, &bytes, bound[0]), Ok(bound[1]));
    }
    templates
}

#[test]
fn a_column_that_never_matches_stops_getting_templates_and_is_parsed_from_then_on() {
    // One column alone, cycling through three shapes, so that neither its template nor
    // the alternate one matches. Each of its first three misses builds a template; the
    // third is one too many, and the rest of its chunks are parsed.
    let shapes = [
        chunk_bounded(100, b"aa"),
        chunk_with_dictionary(100),
        chunk(column_metadata(100, 50)),
    ];
    let chunks: Vec<Value> = shapes.iter().cycle().take(8).cloned().collect();
    let (bytes, bounds) = laid_out(&chunks);
    let mut templates = Templates::new(1 << 20, 8);
    // Located a row group at a time, as opening a file does.
    for (row_group, bound) in bounds.windows(2).enumerate() {
        let mut chunk_positions = [u32::MAX];
        let end = templates.chunks_locate(&bytes, bound[0], &mut chunk_positions);
        assert_eq!(end, Ok(bound[1]));
        assert_eq!(chunk_positions, [u32::try_from(bound[0]).unwrap()]);
        assert_eq!(templates.is_idle(), row_group >= 3);
    }
    assert_eq!(templates.hit_count(0), 0);
    assert_eq!(templates.miss_count(0), 3);
    assert!(!templates.has_template(0));
}

#[test]
fn a_column_that_alternates_between_two_shapes_matches_both() {
    // Ten row groups of two columns: the first column's chunks are alike, and the
    // second's alternate between two shapes.
    let shapes = [chunk_bounded(100, b"aa"), chunk_with_dictionary(100)];
    let chunks: Vec<Value> = (0..10)
        .zip(shapes.iter().cycle())
        .flat_map(|(row_group, changing)| [chunk_bounded(100 + row_group, b"aa"), changing.clone()])
        .collect();
    let templates = passed_over_in_pairs(&chunks);
    assert_eq!(templates.hit_count(0), 9);
    // The second shape missed once and was built; from then on each matches.
    assert_eq!(templates.hit_count(1), 8);
    assert_eq!(templates.miss_count(1), 1);
}

#[test]
fn the_last_row_group_gets_no_template() {
    let chunks = [
        chunk_bounded(100, b"aa"),
        chunk_bounded(200, b"bb"),
        chunk_bounded(300, b"cc"),
        chunk_with_dictionary(100),
    ];
    let templates = passed_over(&chunks);
    assert_eq!(templates.hit_count(0), 2);
    assert_eq!(templates.miss_count(0), 1);
    // Nothing comes after the last chunk to be compared with it.
    assert!(!templates.has_template(0));
}

#[test]
fn a_chunk_that_parsing_rejects_is_rejected_the_same() {
    let template = encoded(&chunk_bounded(100, b"aaaa"));
    let size = template.len();
    let bound_length = template
        .windows(5)
        .position(|window| window == [4, b'a', b'a', b'a', b'a'])
        .unwrap();
    // The footer ends inside the chunk.
    let cut = template[..size - 3].to_vec();
    // A bound claims more bytes than the footer has left.
    let mut overlong = template.clone();
    overlong[bound_length] = 0x7F;
    // The first field has a type that does not exist.
    let mut mistyped = template.clone();
    mistyped[0] |= 0x0F;
    // An integer never ends.
    let mut unending = template.clone();
    let last = unending.len() - 1;
    unending[1..=last].fill(0x80);
    for damaged in [cut, overlong, mistyped, unending] {
        let mut bytes = template.clone();
        bytes.extend(damaged);
        let mut templates = Templates::new(1 << 20, 4);
        templates.row_group_begin();
        assert_eq!(templates.chunk_end(0, &bytes, 0), Ok(size));
        templates.row_group_begin();
        let error = parsed_end(&bytes, size).unwrap_err();
        assert_eq!(templates.chunk_end(0, &bytes, size), Err(error));
    }
}

/// How the column chunks of a written file fare when they are passed over as the pass
/// that opens a file passes over them.
#[derive(Debug, PartialEq, Eq)]
struct Passed {
    /// Chunks after the first row group, which are the ones that can match.
    later_chunks: u32,
    /// Chunks that matched a template.
    hits: u32,
    /// Chunks that were compared with a template and did not match.
    misses: u32,
    /// Chunks that matched only by being compared a second time.
    stepped: u32,
}

/// Passes over every column chunk of a file's footer, row group by row group.
fn passed(file: &[u8]) -> Passed {
    let footer = footer_of(file).unwrap();
    let mut reader = CompactReader::new(footer, 0);
    let mut fields = FieldCursor::default();
    while let Some(field) = fields.next(&mut reader).unwrap() {
        if field.id() != 4 {
            reader.skip_field(field.field_type()).unwrap();
            continue;
        }
        let row_groups = reader.read_list_header().unwrap();
        let footer_size_left = footer.len() - reader.position();
        let mut templates = Templates::new(footer_size_left, row_groups.size());
        let mut column_count = 0;
        for _ in 0..row_groups.size() {
            let mut row_group_fields = FieldCursor::default();
            while let Some(row_group_field) = row_group_fields.next(&mut reader).unwrap() {
                if row_group_field.id() != 1 {
                    reader.skip_field(row_group_field.field_type()).unwrap();
                    continue;
                }
                let chunks = reader.read_list_header().unwrap();
                column_count = chunks.size();
                templates.row_group_begin();
                let mut position = reader.position();
                for column in 0..column_count {
                    position = templates.chunk_end(column, footer, position).unwrap();
                }
                reader = CompactReader::new(footer, position);
            }
        }
        return Passed {
            later_chunks: column_count * (row_groups.size() - 1),
            hits: (0..column_count)
                .map(|column| templates.hit_count(column))
                .sum(),
            misses: (0..column_count)
                .map(|column| templates.miss_count(column))
                .sum(),
            stepped: templates.stepped_count(),
        };
    }
    panic!("the footer has no row groups");
}

/// Checks a written file against arrow-rs, and returns how its chunks are passed over.
fn written_file_matches_arrow_rs(name: &str, file: &[u8]) -> Passed {
    let arrow = ParquetMetaDataReader::decode_metadata(footer_of(file).unwrap()).unwrap();
    let Opened::File { metadata, schema } =
        open(file, file.len() as u64, &Limits::new(), None).unwrap()
    else {
        panic!("{name}: the whole file was supplied");
    };
    let schema = schema.unwrap();
    assert_eq!(
        metadata.row_group_count() as usize,
        arrow.num_row_groups(),
        "{name}: row groups"
    );
    assert_schema_matches(name, &schema, &arrow);
    assert_chunks_match(name, &metadata, &schema, &arrow);
    passed(file)
}

#[test]
fn written_files_of_many_row_groups_match_arrow_rs_and_are_passed_over_by_comparing() {
    // The files of parquet-testing have few row groups. These have enough for column
    // chunks to be passed over by comparing them with earlier ones.
    //
    // Row groups that differ only in their file offsets, as arrow-rs writes them. An
    // offset grows by a byte now and then, which the templates learn to step over.
    let alike = written_file_matches_arrow_rs("uniform", &corpus::uniform_file(20, 40));
    assert_eq!(alike.hits, alike.later_chunks);
    assert_eq!(alike.misses, 0);
    assert!(alike.stepped * 10 <= alike.later_chunks);
    // Random values, strings of random lengths, and random nulls change the lengths of
    // integers and of bounds from one row group to the next, and nothing else. The
    // templates learn which, so few chunks need comparing twice.
    let varied = written_file_matches_arrow_rs("varied", &corpus::varied_file(30, 40));
    assert_eq!(varied.hits, varied.later_chunks);
    assert_eq!(varied.misses, 0);
    assert!(varied.stepped * 10 <= varied.later_chunks);
    // Chunks that hold values in even row groups and only nulls in odd ones. Each
    // column misses once, in the second row group, and builds a second template; from
    // then on each chunk matches one of the two.
    let alternating =
        written_file_matches_arrow_rs("alternating", &corpus::alternating_file(10, 100));
    assert_eq!(alternating.misses, 10);
    assert_eq!(
        alternating.hits + alternating.misses,
        alternating.later_chunks
    );
    assert!(alternating.stepped * 10 <= alternating.later_chunks);
}

// ---------------------------------------------------------------------------
// Properties
// ---------------------------------------------------------------------------

/// What a generated footer says about one column chunk.
#[derive(Debug, Clone)]
struct ChunkModel {
    data_page_offset: u32,
    dictionary_gap: Option<u8>,
    compressed_size: u32,
    value_count: u32,
    codec: u8,
    null_count: Option<u32>,
    min: Option<Vec<u8>>,
    max: Option<Vec<u8>>,
}

impl ChunkModel {
    fn start(&self) -> u64 {
        let gap = self
            .dictionary_gap
            .filter(|gap| *gap > 0)
            .map_or(0, u64::from);
        u64::from(self.data_page_offset) - gap
    }

    /// This chunk's values in the fields `shape` has: every optional field is present
    /// exactly when it is in `shape`.
    fn shaped_like(mut self, shape: &Self) -> Self {
        self.dictionary_gap = shape
            .dictionary_gap
            .map(|_| self.dictionary_gap.unwrap_or(1));
        self.compressed_size = self
            .compressed_size
            .max(u32::from(self.dictionary_gap.unwrap_or(0)));
        self.null_count = shape.null_count.map(|_| self.null_count.unwrap_or(0));
        self.min = shape
            .min
            .as_ref()
            .map(|_| self.min.clone().unwrap_or_default());
        self.max = shape
            .max
            .as_ref()
            .map(|_| self.max.clone().unwrap_or_default());
        self
    }

    fn to_value(&self, unknown_field: bool) -> Value {
        let mut statistics = Vec::new();
        if let Some(null_count) = self.null_count {
            statistics.push((3, Value::I64(i64::from(null_count))));
        }
        if let Some(max) = &self.max {
            statistics.push((5, Value::Binary(max.clone())));
        }
        if let Some(min) = &self.min {
            statistics.push((6, Value::Binary(min.clone())));
        }
        let mut metadata = vec![
            (1, Value::I32(1)),
            (2, Value::List(ElementType::I32, vec![Value::I32(8)])),
            (4, Value::I32(i32::from(self.codec))),
            (5, Value::I64(i64::from(self.value_count))),
            (6, Value::I64(i64::from(self.compressed_size) * 3)),
            (7, Value::I64(i64::from(self.compressed_size))),
            (9, Value::I64(i64::from(self.data_page_offset))),
        ];
        if let Some(gap) = self.dictionary_gap {
            let offset = i64::from(self.data_page_offset) - i64::from(gap);
            metadata.push((11, Value::I64(offset)));
        }
        metadata.push((12, Value::Struct(statistics)));
        if unknown_field {
            metadata.push((60, Value::List(ElementType::I64, vec![Value::I64(-7)])));
        }
        chunk(metadata)
    }
}

fn chunk_model() -> impl Strategy<Value = ChunkModel> {
    let bound = || prop::option::of(prop::collection::vec(any::<u8>(), 0..20));
    (
        (1000_u32..1_000_000, prop::option::of(0_u8..200)),
        (0_u32..1_000_000, any::<u32>(), 0_u8..8),
        (prop::option::of(any::<u32>()), bound(), bound()),
    )
        .prop_map(
            |((data_page_offset, dictionary_gap), (compressed_size, value_count, codec), stats)| {
                let compressed_size = compressed_size.max(u32::from(dictionary_gap.unwrap_or(0)));
                ChunkModel {
                    data_page_offset,
                    dictionary_gap,
                    compressed_size,
                    value_count,
                    codec,
                    null_count: stats.0,
                    min: stats.1,
                    max: stats.2,
                }
            },
        )
}

/// Row groups of column chunks: every row group has the same number of columns. In
/// about half of them, as in most real files, a column's chunks have the same fields in
/// every row group.
fn row_groups_model() -> impl Strategy<Value = Vec<Vec<ChunkModel>>> {
    (0_usize..8, 0_usize..5, any::<bool>())
        .prop_flat_map(|(row_groups, columns, alike)| {
            let chunks = prop::collection::vec(chunk_model(), columns);
            (prop::collection::vec(chunks, row_groups), Just(alike))
        })
        .prop_map(|(mut row_groups, alike)| {
            if alike && let Some((first, rest)) = row_groups.split_first_mut() {
                for chunks in rest {
                    for (chunk, shape) in chunks.iter_mut().zip(first.iter()) {
                        *chunk = chunk.clone().shaped_like(shape);
                    }
                }
            }
            row_groups
        })
}

proptest! {
    #[test]
    fn generated_footers_extract_to_what_was_written(
        model in row_groups_model(),
        reversed in any::<bool>(),
        unknown_field in any::<bool>(),
    ) {
        let columns = model.first().map_or(0, Vec::len);
        let mut elements = vec![root(i32::try_from(columns).unwrap())];
        elements.extend((0..columns).map(|column| leaf(&format!("c{column}"), 1, 1)));
        let row_groups = model
            .iter()
            .map(|chunks| {
                let chunks = chunks.iter().map(|chunk| chunk.to_value(unknown_field)).collect();
                row_group(chunks, 3)
            })
            .collect();
        let mut fields = vec![
            (1, Value::I32(1)),
            (2, structs(elements)),
            (3, Value::I64(3 * i64::try_from(model.len()).unwrap())),
            (4, structs(row_groups)),
        ];
        if reversed {
            fields.reverse();
        }
        let (metadata, schema) = opened(fields);
        prop_assert_eq!(metadata.row_group_count() as usize, model.len());
        // With no row groups the schema alone says how many columns there are.
        if !model.is_empty() {
            prop_assert_eq!(schema.column_count() as usize, columns);
        }
        let mut facts = ChunkFacts::new();
        metadata.extract(&everything(&metadata), &mut facts).unwrap();
        for (row_group, chunks) in (0..).zip(&model) {
            for (column, expected) in (0..).zip(chunks) {
                let location = facts.location(slot(row_group, column)).unwrap();
                prop_assert_eq!(location.start(), expected.start());
                prop_assert_eq!(location.compressed_size(), u64::from(expected.compressed_size));
                prop_assert_eq!(location.value_count(), u64::from(expected.value_count));
                prop_assert_eq!(location.dictionary_page_offset().is_some(), expected.dictionary_gap.is_some());
                let statistics = facts.statistics(slot(row_group, column)).unwrap();
                prop_assert_eq!(statistics.null_count(), expected.null_count.map(u64::from));
                prop_assert_eq!(statistics.min(&metadata, &facts), expected.min.as_deref());
                prop_assert_eq!(statistics.max(&metadata, &facts), expected.max.as_deref());
            }
        }
        // One column alone gives the same facts as that column among all of them.
        for column in 0..metadata.column_count() {
            let mut alone = ChunkFacts::new();
            let only = [column];
            let request = Request::new(Columns::Indices(&only), 0..metadata.row_group_count())
                .with_location()
                .with_statistics();
            metadata.extract(&request, &mut alone).unwrap();
            for row_group in 0..metadata.row_group_count() {
                prop_assert_eq!(alone.location(slot(row_group, 0)), facts.location(slot(row_group, column)));
                prop_assert_eq!(alone.statistics(slot(row_group, 0)), facts.statistics(slot(row_group, column)));
            }
        }
    }

    #[test]
    fn chunks_are_found_to_end_where_parsing_ends_them(
        shape in chunk_model(),
        models in prop::collection::vec(
            (chunk_model(), prop::bool::weighted(0.8), any::<bool>()),
            4..10,
        ),
        damage in prop::option::of((any::<prop::sample::Index>(), any::<u8>())),
    ) {
        // One column's chunks, most of them with the same fields, and sometimes one
        // byte among them changed.
        let chunks: Vec<Value> = models
            .into_iter()
            .map(|(model, alike, unknown_field)| {
                let model = if alike { model.shaped_like(&shape) } else { model };
                model.to_value(unknown_field)
            })
            .collect();
        let (mut bytes, _) = laid_out(&chunks);
        if let Some((position, byte)) = damage {
            let damaged = position.index(bytes.len());
            bytes[damaged] = byte;
        }
        let mut templates = Templates::new(bytes.len(), u32::try_from(chunks.len()).unwrap());
        let mut position = 0;
        for _ in 0..chunks.len() {
            templates.row_group_begin();
            let found = templates.chunk_end(0, &bytes, position);
            prop_assert_eq!(found, parsed_end(&bytes, position));
            let Ok(end) = found else {
                break;
            };
            position = end;
        }
    }
}

fn assert_trimmed_error_offsets(metadata: &Metadata, raw_canonical: &[u8]) {
    // 1. created_by: InvalidUtf8 at the binary length prefix (0x02, 0xFF, 0xFE).
    let created_err = metadata.created_by().unwrap_err();
    let FooterError::InvalidUtf8 {
        structure: Structure::FileMetaData,
        field: 6,
        offset: created_offset,
    } = created_err
    else {
        panic!("expected InvalidUtf8 for created_by, got {created_err:?}");
    };
    assert_eq!(
        &raw_canonical[created_offset as usize..created_offset as usize + 3],
        &[0x02, 0xFF, 0xFE]
    );

    // 2. key_value_metadata: InvalidUtf8 at key string length prefix.
    let kv_err = metadata.key_value_metadata().next().unwrap().unwrap_err();
    let FooterError::InvalidUtf8 {
        structure: Structure::KeyValue,
        field: 1,
        offset: kv_offset,
    } = kv_err
    else {
        panic!("expected InvalidUtf8 for key_value_metadata, got {kv_err:?}");
    };
    assert_eq!(
        &raw_canonical[kv_offset as usize..kv_offset as usize + 3],
        &[0x02, 0xFF, 0xFE]
    );

    // 3. column_orders: first element ok, second element InvalidValue at union start.
    let mut orders = metadata.column_orders().unwrap().unwrap();
    assert_eq!(orders.next().unwrap().unwrap(), ColumnOrder::TypeDefined);
    let order_err = orders.next().unwrap().unwrap_err();
    let FooterError::InvalidValue {
        structure: Structure::ColumnOrder,
        field: 1,
        offset: order_offset,
    } = order_err
    else {
        panic!("expected InvalidValue for column_orders, got {order_err:?}");
    };
    // Union starts with field 1 Struct (0x1C), empty stop (0x00), field 2 Struct (0x1C), ...
    assert_eq!(raw_canonical[order_offset as usize], 0x1C);
    assert_eq!(raw_canonical[order_offset as usize + 1], 0x00);
    assert_eq!(raw_canonical[order_offset as usize + 2], 0x1C);

    // 4. extract: ColumnChunk error offset points to codec -1 (zigzag 0x01) in raw footer.
    let mut facts = ChunkFacts::new();
    let extract_err = metadata
        .extract(&everything(metadata), &mut facts)
        .unwrap_err();
    let ExtractError::ColumnChunk {
        row_group: 0,
        column: 0,
        source:
            FooterError::InvalidValue {
                structure: Structure::ColumnMetaData,
                field: 4,
                offset: extract_offset,
            },
    } = extract_err
    else {
        panic!("expected ColumnChunk InvalidValue, got {extract_err:?}");
    };
    // zigzag(-1) == 1
    assert_eq!(raw_canonical[extract_offset as usize], 0x01);
}

#[test]
fn canonical_footer_trims_schema_prefix_and_preserves_error_offsets() {
    let bad_utf8 = Value::Binary(vec![0xFF, 0xFE]);
    let bad_kv = Value::Struct(vec![(1, bad_utf8.clone())]);
    let bad_order = Value::Struct(vec![(1, Value::Struct(vec![])), (2, Value::Struct(vec![]))]);
    let mut bad_chunk_meta = column_metadata(4, 100);
    for (id, value) in &mut bad_chunk_meta {
        if *id == 4 {
            *value = Value::I32(-1);
        }
    }
    let schema = vec![
        root(2),
        leaf("column_alpha", 1, 0),
        leaf("column_beta", 1, 1),
    ];
    let row_groups = vec![row_group(
        vec![chunk(bad_chunk_meta), chunk(column_metadata(104, 50))],
        10,
    )];
    let canonical_fields = vec![
        (1, Value::I32(2)),
        (2, structs(schema.clone())),
        (3, Value::I64(10)),
        (4, structs(row_groups.clone())),
        (5, structs(vec![bad_kv])),
        (6, bad_utf8.clone()),
        (
            7,
            structs(vec![
                Value::Struct(vec![(1, Value::Struct(vec![]))]),
                bad_order,
            ]),
        ),
    ];
    let raw_canonical = footer_bytes(canonical_fields);

    // Open fresh (canonical) -> schema prefix is trimmed.
    let Opened::File {
        metadata: fresh,
        schema: fresh_schema,
    } = open(&tail_of(&raw_canonical), FILE_SIZE, &Limits::new(), None).unwrap()
    else {
        panic!("expected Opened::File");
    };
    let shared_schema = fresh_schema.expect("fresh open decodes schema");
    assert!(fresh.footer.prefix_len() > 0);
    assert_eq!(
        fresh.footer.len() + fresh.footer.prefix_len() as usize,
        raw_canonical.len()
    );

    // Open with shared schema -> schema prefix is also trimmed by the exact same length.
    let Opened::File {
        metadata: shared,
        schema: reused_schema,
    } = open(
        &tail_of(&raw_canonical),
        FILE_SIZE,
        &Limits::new(),
        Some(&shared_schema),
    )
    .unwrap()
    else {
        panic!("expected Opened::File");
    };
    assert!(reused_schema.is_none());
    assert_eq!(shared.footer.prefix_len(), fresh.footer.prefix_len());
    assert_eq!(shared.footer, fresh.footer);

    for metadata in [&fresh, &shared] {
        assert_trimmed_error_offsets(metadata, &raw_canonical);
    }

    // Non-canonical footer (row_groups before schema) keeps prefix_len == 0 and still works.
    let non_canonical_fields = vec![
        (1, Value::I32(2)),
        (4, structs(row_groups)),
        (2, structs(schema)),
        (3, Value::I64(10)),
        (6, bad_utf8),
    ];
    let raw_non_canonical = footer_bytes(non_canonical_fields);
    let Opened::File {
        metadata: non_canonical,
        ..
    } = open(
        &tail_of(&raw_non_canonical),
        FILE_SIZE,
        &Limits::new(),
        None,
    )
    .unwrap()
    else {
        panic!("expected Opened::File");
    };
    assert_eq!(non_canonical.footer.prefix_len(), 0);
    assert_eq!(non_canonical.footer.len(), raw_non_canonical.len());
    let err = non_canonical.created_by().unwrap_err();
    let FooterError::InvalidUtf8 { offset, .. } = err else {
        panic!("expected InvalidUtf8, got {err:?}");
    };
    assert_eq!(
        &raw_non_canonical[offset as usize..offset as usize + 3],
        &[0x02, 0xFF, 0xFE]
    );
}

#[test]
fn column_orders_fast_path_and_fallback_match_skip() {
    // 1. Canonical: 20 TypeDefined ColumnOrder entries ([0x1C, 0x00, 0x00]).
    let mut elements = vec![root(20)];
    elements.extend((0..20).map(|i| leaf(&format!("c{i}"), 1, 0)));
    let chunks = (0..20)
        .map(|i| chunk(column_metadata(4 + i64::from(i) * 10, 10)))
        .collect();
    let canonical_orders = (0..20)
        .map(|_| Value::Struct(vec![(1, Value::Struct(vec![]))]))
        .collect();
    let fields = vec![
        (1, Value::I32(2)),
        (2, structs(elements.clone())),
        (3, Value::I64(5)),
        (4, structs(vec![row_group(chunks, 5)])),
        (7, structs(canonical_orders)),
    ];
    let (metadata, _) = opened(fields);
    let orders: Vec<ColumnOrder> = metadata
        .column_orders()
        .unwrap()
        .unwrap()
        .map(Result::unwrap)
        .collect();
    assert_eq!(orders, vec![ColumnOrder::TypeDefined; 20]);

    // 2. Non-canonical mix: TypeDefined, Ieee754Total, Int96Timestamp, empty union.
    let mixed_schema = vec![
        root(4),
        leaf("a", 1, 0),
        leaf("b", 1, 0),
        leaf("c", 1, 0),
        leaf("d", 1, 0),
    ];
    let mixed_chunks = (0..4)
        .map(|i| chunk(column_metadata(4 + i * 10, 10)))
        .collect();
    let mixed_orders = vec![
        Value::Struct(vec![(1, Value::Struct(vec![]))]),
        Value::Struct(vec![(2, Value::Struct(vec![]))]),
        Value::Struct(vec![(3, Value::Struct(vec![]))]),
        Value::Struct(vec![]),
    ];
    let (mixed_meta, _) = opened(vec![
        (1, Value::I32(2)),
        (2, structs(mixed_schema)),
        (3, Value::I64(5)),
        (4, structs(vec![row_group(mixed_chunks, 5)])),
        (7, structs(mixed_orders)),
    ]);
    let decoded: Vec<ColumnOrder> = mixed_meta
        .column_orders()
        .unwrap()
        .unwrap()
        .map(Result::unwrap)
        .collect();
    assert_eq!(
        decoded,
        vec![
            ColumnOrder::TypeDefined,
            ColumnOrder::Ieee754Total,
            ColumnOrder::Int96Timestamp,
            ColumnOrder::Unrecognized,
        ]
    );

    // 3. Malformed column_orders list (truncated after header) produces identical Thrift error.
    let mut raw = footer_bytes(vec![
        (1, Value::I32(2)),
        (2, structs(vec![root(1), leaf("a", 1, 0)])),
        (3, Value::I64(0)),
        (4, structs(vec![])),
    ]);
    // Replace stop byte with field 7 (delta 3 from field 4, List = 9 -> 0x39),
    // list header claiming 2 Structs (0x2C), then only 1 canonical entry [0x1C, 0x00, 0x00]
    // followed by EOF.
    raw.pop();
    let list_start = raw.len() + 1;
    raw.extend_from_slice(&[0x39, 0x2C, 0x1C, 0x00, 0x00]);
    let mut check = CompactReader::new(&raw, list_start);
    let expected = FooterError::from(check.skip(ElementType::List).unwrap_err());
    let actual = match open_footer(&raw) {
        Err(OpenError::Footer { source, .. }) => source,
        other => panic!("expected footer error, got {other:?}"),
    };
    assert_eq!(actual, expected);
}

fn sorting_col(column_idx: i32, descending: bool, nulls_first: bool) -> Value {
    Value::Struct(vec![
        (1, Value::I32(column_idx)),
        (2, Value::Bool(descending)),
        (3, Value::Bool(nulls_first)),
    ])
}

#[test]
fn row_group_optional_fields_and_sorting_columns_decode() {
    let rg0 = Value::Struct(vec![
        (
            1,
            structs(vec![
                chunk(column_metadata(4, 10)),
                chunk(column_metadata(14, 20)),
            ]),
        ),
        (2, Value::I64(300)),
        (3, Value::I64(10)),
        (
            4,
            structs(vec![
                sorting_col(1, true, false),
                sorting_col(0, false, true),
            ]),
        ),
        (5, Value::I64(4)),
        (6, Value::I64(30)),
        (7, Value::I16(0)),
    ]);
    let rg1 = row_group(
        vec![
            chunk(column_metadata(34, 10)),
            chunk(column_metadata(44, 20)),
        ],
        5,
    );
    let schema = vec![root(2), leaf("a", 1, 0), leaf("b", 6, 1)];
    let (metadata, _) = opened(vec![
        (1, Value::I32(2)),
        (2, structs(schema)),
        (3, Value::I64(15)),
        (4, structs(vec![rg0, rg1])),
    ]);
    // Canonical footer trims the schema prefix; sorting_columns offsets must be rebased.
    assert!(metadata.footer.prefix_len() > 0);

    assert_eq!(metadata.row_group_file_offset(0), Some(4));
    assert_eq!(metadata.row_group_compressed_size(0), Some(30));
    assert_eq!(metadata.row_group_ordinal(0), Some(0));

    assert_eq!(metadata.row_group_file_offset(1), None);
    assert_eq!(metadata.row_group_compressed_size(1), None);
    assert_eq!(metadata.row_group_ordinal(1), None);
    assert!(metadata.row_group_sorting_columns(1).unwrap().is_none());

    // Out-of-range row group returns None / Ok(None).
    assert_eq!(metadata.row_group_file_offset(2), None);
    assert_eq!(metadata.row_group_compressed_size(2), None);
    assert_eq!(metadata.row_group_ordinal(2), None);
    assert!(metadata.row_group_sorting_columns(2).unwrap().is_none());

    let mut sorting = metadata.row_group_sorting_columns(0).unwrap().unwrap();
    assert_eq!(sorting.size_hint(), (0, Some(2)));
    let first: SortingColumn = sorting.next().unwrap().unwrap();
    assert_eq!(
        (
            first.column_index(),
            first.descending(),
            first.nulls_first()
        ),
        (1, true, false)
    );
    assert_eq!(sorting.size_hint(), (0, Some(1)));
    let second: SortingColumn = sorting.next().unwrap().unwrap();
    assert_eq!(
        (
            second.column_index(),
            second.descending(),
            second.nulls_first()
        ),
        (0, false, true)
    );
    assert_eq!(sorting.size_hint(), (0, Some(0)));
    assert!(sorting.next().is_none());
}

#[test]
fn row_group_optional_fields_and_sorting_columns_validate_errors() {
    // Negative file_offset or total_compressed_size is rejected at open time.
    for field_id in [5_i16, 6_i16] {
        let bad_rg = Value::Struct(vec![
            (1, structs(vec![chunk(column_metadata(4, 10))])),
            (2, Value::I64(10)),
            (3, Value::I64(1)),
            (field_id, Value::I64(-1)),
        ]);
        let err = footer_error(vec![
            (1, Value::I32(2)),
            (2, structs(vec![root(1), leaf("a", 1, 0)])),
            (3, Value::I64(1)),
            (4, structs(vec![bad_rg])),
        ]);
        assert!(
            matches!(
                err,
                FooterError::InvalidValue {
                    structure: Structure::RowGroup,
                    field,
                    ..
                } if i16::from(field) == field_id
            ),
            "expected InvalidValue for RowGroup field {field_id}, got {err:?}"
        );
    }

    // Invalid negative column_idx and out-of-range column_idx are rejected lazily.
    let schema = vec![root(2), leaf("a", 1, 0), leaf("b", 6, 1)];
    for bad_idx in [-1_i32, 2_i32] {
        let bad_rg = Value::Struct(vec![
            (
                1,
                structs(vec![
                    chunk(column_metadata(4, 10)),
                    chunk(column_metadata(14, 20)),
                ]),
            ),
            (2, Value::I64(30)),
            (3, Value::I64(2)),
            (
                4,
                structs(vec![
                    sorting_col(bad_idx, false, false),
                    sorting_col(0, false, false),
                ]),
            ),
        ]);
        let raw = footer_bytes(vec![
            (1, Value::I32(2)),
            (2, structs(schema.clone())),
            (3, Value::I64(2)),
            (4, structs(vec![bad_rg])),
        ]);
        let Opened::File { metadata, .. } =
            open(&tail_of(&raw), FILE_SIZE, &Limits::new(), None).unwrap()
        else {
            panic!("expected Opened::File");
        };
        let mut iter = metadata.row_group_sorting_columns(0).unwrap().unwrap();
        assert_eq!(iter.size_hint(), (0, Some(2)));
        let err = iter.next().unwrap().unwrap_err();
        assert!(
            matches!(
                err,
                FooterError::InvalidValue {
                    structure: Structure::SortingColumn,
                    field: 1,
                    offset,
                } if offset >= metadata.footer.prefix_len() && (offset as usize) < raw.len()
            ),
            "expected shifted InvalidValue for column_idx={bad_idx}, got {err:?}"
        );
        assert_eq!(iter.size_hint(), (0, Some(0)));
        assert!(iter.next().is_none());
    }
}

#[test]
fn sorting_column_missing_required_field_is_rejected() {
    let missing_rg = Value::Struct(vec![
        (1, structs(vec![chunk(column_metadata(4, 10))])),
        (2, Value::I64(10)),
        (3, Value::I64(1)),
        (
            4,
            structs(vec![Value::Struct(vec![
                (1, Value::I32(0)),
                (2, Value::Bool(true)),
            ])]),
        ),
    ]);
    let (missing_meta, _) = opened(vec![
        (1, Value::I32(2)),
        (2, structs(vec![root(1), leaf("a", 1, 0)])),
        (3, Value::I64(1)),
        (4, structs(vec![missing_rg])),
    ]);
    let err = missing_meta
        .row_group_sorting_columns(0)
        .unwrap()
        .unwrap()
        .next()
        .unwrap()
        .unwrap_err();
    assert_eq!(
        err,
        FooterError::MissingField {
            structure: Structure::SortingColumn,
            field: 3,
        }
    );
}

#[test]
fn size_statistics_extracts_unencoded_byte_array_data_bytes_and_histograms() {
    let size_stats = Value::Struct(vec![
        (1, Value::I64(1234)),
        (
            2,
            Value::List(ElementType::I64, vec![Value::I64(10), Value::I64(20)]),
        ),
        (
            3,
            Value::List(ElementType::I64, vec![Value::I64(3), Value::I64(27)]),
        ),
    ]);
    let mut with_stats = column_metadata(4, 50);
    with_stats.push((16, size_stats));
    let without_stats = column_metadata(54, 50);
    let (metadata, _) = opened(vec![
        (1, Value::I32(2)),
        (2, structs(vec![root(2), leaf("s", 6, 1), leaf("i", 1, 0)])),
        (3, Value::I64(30)),
        (
            4,
            structs(vec![row_group(
                vec![chunk(with_stats), chunk(without_stats)],
                30,
            )]),
        ),
    ]);

    let mut facts = ChunkFacts::new();
    // Location-only request does not populate size_statistics.
    metadata
        .extract(
            &Request::new(Columns::All, 0..1).with_location(),
            &mut facts,
        )
        .unwrap();
    assert!(facts.size_statistics(slot(0, 0)).is_none());
    assert!(facts.size_statistics(slot(0, 1)).is_none());

    // Request with size_statistics populates both slots (empty when absent).
    metadata
        .extract(
            &Request::new(Columns::All, 0..1).with_size_statistics(),
            &mut facts,
        )
        .unwrap();
    let stats0 = *facts.size_statistics(slot(0, 0)).unwrap();
    assert_eq!(stats0.unencoded_byte_array_data_bytes(), Some(1234));
    assert_eq!(
        stats0.repetition_level_histogram(&facts),
        Some([10, 20].as_slice())
    );
    assert_eq!(
        stats0.definition_level_histogram(&facts),
        Some([3, 27].as_slice())
    );
    let stats1 = *facts.size_statistics(slot(0, 1)).unwrap();
    assert_eq!(stats1, SizeStatistics::default());
    assert_eq!(stats1.unencoded_byte_array_data_bytes(), None);
    assert_eq!(stats1.repetition_level_histogram(&facts), None);
    assert_eq!(stats1.definition_level_histogram(&facts), None);

    // Negative values in fields 1, 2, and 3 are rejected only when size_statistics is
    // requested (confirming location-only early break does not scan field 16).
    let bad_cases = [
        (1_u8, Value::Struct(vec![(1, Value::I64(-5))])),
        (
            2_u8,
            Value::Struct(vec![(
                2,
                Value::List(ElementType::I64, vec![Value::I64(1), Value::I64(-2)]),
            )]),
        ),
        (
            3_u8,
            Value::Struct(vec![(
                3,
                Value::List(ElementType::I64, vec![Value::I64(-1)]),
            )]),
        ),
    ];
    for (expected_field, bad_value) in bad_cases {
        let mut bad_chunk = column_metadata(4, 50);
        bad_chunk.push((16, bad_value));
        let bad_meta = one_chunk(bad_chunk);
        bad_meta
            .extract(
                &Request::new(Columns::All, 0..1).with_location(),
                &mut facts,
            )
            .unwrap();
        let err = chunk_error(
            &bad_meta,
            &Request::new(Columns::All, 0..1).with_size_statistics(),
        );
        assert!(
            matches!(
                err,
                FooterError::InvalidValue {
                    structure: Structure::SizeStatistics,
                    field,
                    ..
                } if field == expected_field
            ),
            "expected InvalidValue for SizeStatistics field {expected_field}, got {err:?}"
        );
    }
}

fn write_sorted_size_stats_fixture() -> Vec<u8> {
    use std::sync::Arc;

    use parquet::data_type::{ByteArray, ByteArrayType, Int32Type};
    use parquet::file::metadata::SortingColumn as ArrowSortingColumn;
    use parquet::file::properties::WriterProperties;
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;

    let schema = Arc::new(
        parse_message_type(
            "message schema {
                REQUIRED INT32 id;
                OPTIONAL BYTE_ARRAY name (UTF8);
                REPEATED INT32 tags;
            }",
        )
        .unwrap(),
    );
    let props = Arc::new(
        WriterProperties::builder()
            .set_sorting_columns(Some(vec![
                ArrowSortingColumn {
                    column_idx: 0,
                    descending: false,
                    nulls_first: false,
                },
                ArrowSortingColumn {
                    column_idx: 1,
                    descending: true,
                    nulls_first: true,
                },
            ]))
            .build(),
    );
    let mut file = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut file, schema, props).unwrap();
    let batches: [(&[i32], &[&str], &[i32], &[i16], &[i16]); 2] = [
        (
            &[1, 2, 3],
            &["alpha", "beta", "gamma"],
            &[10, 20, 30],
            &[1, 1, 0, 1],
            &[0, 1, 0, 0],
        ),
        (
            &[4, 5],
            &["delta", "epsilon"],
            &[40, 50, 60, 70],
            &[1, 1, 1, 1],
            &[0, 1, 1, 0],
        ),
    ];
    for (ids, names, tags, tag_defs, tag_reps) in batches {
        let mut rg = writer.next_row_group().unwrap();
        let mut col0 = rg.next_column().unwrap().unwrap();
        col0.typed::<Int32Type>()
            .write_batch(ids, None, None)
            .unwrap();
        col0.close().unwrap();
        let mut col1 = rg.next_column().unwrap().unwrap();
        let bytes: Vec<ByteArray> = names.iter().map(|s| ByteArray::from(*s)).collect();
        let defs = vec![1_i16; names.len()];
        col1.typed::<ByteArrayType>()
            .write_batch(&bytes, Some(&defs), None)
            .unwrap();
        col1.close().unwrap();
        let mut col2 = rg.next_column().unwrap().unwrap();
        col2.typed::<Int32Type>()
            .write_batch(tags, Some(tag_defs), Some(tag_reps))
            .unwrap();
        col2.close().unwrap();
        rg.close().unwrap();
    }
    writer.close().unwrap();
    file
}

#[test]
fn row_group_fields_sorting_columns_and_size_statistics_round_trip_with_arrow_rs() {
    let file = write_sorted_size_stats_fixture();

    let arrow = ParquetMetaDataReader::decode_metadata(footer_of(&file).unwrap()).unwrap();
    let Opened::File { metadata, .. } =
        open(&file, file.len() as u64, &Limits::new(), None).unwrap()
    else {
        panic!("expected Opened::File");
    };
    let mut facts = ChunkFacts::new();
    metadata
        .extract(
            &Request::new(Columns::All, 0..metadata.row_group_count()).with_size_statistics(),
            &mut facts,
        )
        .unwrap();

    let expected_name_bytes = [14_u64, 12_u64];
    let expected_name_defs: [&[u64]; 2] = [&[0, 3], &[0, 2]];
    let expected_tag_reps: [&[u64]; 2] = [&[3, 1], &[2, 2]];
    let expected_tag_defs: [&[u64]; 2] = [&[1, 3], &[0, 4]];
    for (rg_index, arrow_rg) in (0_u32..).zip(arrow.row_groups()) {
        assert_row_group_matches("sorted_size_stats", &metadata, rg_index, arrow_rg);
        assert!(metadata.row_group_file_offset(rg_index).is_some());
        assert_eq!(
            metadata.row_group_compressed_size(rg_index),
            Some(u64::try_from(arrow_rg.compressed_size()).unwrap())
        );
        assert_eq!(
            metadata.row_group_ordinal(rg_index),
            Some(i16::try_from(rg_index).unwrap())
        );
        let col0 = *facts.size_statistics(slot(rg_index, 0)).unwrap();
        assert_eq!(col0.unencoded_byte_array_data_bytes(), None);
        assert_eq!(col0.repetition_level_histogram(&facts), None);
        assert_eq!(col0.definition_level_histogram(&facts), None);

        let rg = rg_index as usize;
        let col1 = *facts.size_statistics(slot(rg_index, 1)).unwrap();
        assert_eq!(
            col1.unencoded_byte_array_data_bytes(),
            Some(expected_name_bytes[rg])
        );
        assert_eq!(
            arrow_rg.column(1).unencoded_byte_array_data_bytes(),
            Some(i64::try_from(expected_name_bytes[rg]).unwrap())
        );
        assert_eq!(col1.repetition_level_histogram(&facts), None);
        assert_eq!(
            col1.definition_level_histogram(&facts),
            Some(expected_name_defs[rg])
        );
        assert_eq!(
            arrow_rg
                .column(1)
                .definition_level_histogram()
                .map(|h| h
                    .values()
                    .iter()
                    .map(|&v| u64::try_from(v).unwrap())
                    .collect::<Vec<_>>())
                .as_deref(),
            Some(expected_name_defs[rg])
        );

        let col2 = *facts.size_statistics(slot(rg_index, 2)).unwrap();
        assert_eq!(col2.unencoded_byte_array_data_bytes(), None);
        assert_eq!(
            col2.repetition_level_histogram(&facts),
            Some(expected_tag_reps[rg])
        );
        assert_eq!(
            col2.definition_level_histogram(&facts),
            Some(expected_tag_defs[rg])
        );
        assert_eq!(
            arrow_rg
                .column(2)
                .repetition_level_histogram()
                .map(|h| h
                    .values()
                    .iter()
                    .map(|&v| u64::try_from(v).unwrap())
                    .collect::<Vec<_>>())
                .as_deref(),
            Some(expected_tag_reps[rg])
        );
        assert_eq!(
            arrow_rg
                .column(2)
                .definition_level_histogram()
                .map(|h| h
                    .values()
                    .iter()
                    .map(|&v| u64::try_from(v).unwrap())
                    .collect::<Vec<_>>())
                .as_deref(),
            Some(expected_tag_defs[rg])
        );
    }
}

#[test]
fn geospatial_logical_types_crs_and_errors() {
    let logical = |member: i16, fields: Vec<(i16, Value)>| {
        Value::Struct(vec![(member, Value::Struct(fields))])
    };
    let schema = schema_of(vec![
        root(3),
        element(
            "geom_default",
            vec![
                (1, Value::I32(6)),
                (3, Value::I32(1)),
                (10, logical(17, vec![])),
            ],
        ),
        element(
            "geom_custom",
            vec![
                (1, Value::I32(6)),
                (3, Value::I32(1)),
                (10, logical(17, vec![(1, text("srid:3857"))])),
            ],
        ),
        element(
            "geog_vincenty",
            vec![
                (1, Value::I32(6)),
                (3, Value::I32(1)),
                (
                    10,
                    logical(18, vec![(1, text("OGC:CRS84")), (2, Value::I32(1))]),
                ),
            ],
        ),
    ])
    .unwrap();

    let c0 = schema.column(0).unwrap();
    assert_eq!(c0.logical_type(), Some(LogicalType::Geometry));
    assert_eq!(c0.crs(), None);

    let c1 = schema.column(1).unwrap();
    assert_eq!(c1.logical_type(), Some(LogicalType::Geometry));
    assert_eq!(c1.crs(), Some("srid:3857"));

    let c2 = schema.column(2).unwrap();
    assert_eq!(
        c2.logical_type(),
        Some(LogicalType::Geography {
            algorithm: EdgeInterpolationAlgorithm::Vincenty,
        })
    );
    assert_eq!(c2.crs(), Some("OGC:CRS84"));

    // Invalid EdgeInterpolationAlgorithm code must return InvalidValue.
    let bad = schema_of(vec![
        root(1),
        element(
            "bad_geog",
            vec![
                (1, Value::I32(6)),
                (3, Value::I32(1)),
                (10, logical(18, vec![(2, Value::I32(99))])),
            ],
        ),
    ]);
    assert!(matches!(
        bad,
        Err(FooterError::InvalidValue {
            structure: Structure::LogicalType,
            field: 2,
            ..
        })
    ));
}

#[test]
fn geospatial_statistics_decode_and_validate() {
    let double = |v: f64| Value::Double(v.to_bits());
    let bbox = Value::Struct(vec![
        (1, double(-122.5)),
        (2, double(-122.0)),
        (3, double(37.5)),
        (4, double(38.0)),
        (5, double(0.0)),
        (6, double(100.0)),
        (7, double(1.5)),
        (8, double(9.5)),
    ]);
    let geo_stats = Value::Struct(vec![
        (1, bbox),
        (
            2,
            Value::List(ElementType::I32, vec![Value::I32(1), Value::I32(1001)]),
        ),
    ]);

    let mut col0_meta = column_metadata(4, 32);
    col0_meta.push((17, geo_stats));
    let footer = Value::Struct(vec![
        (1, Value::I32(2)),
        (
            2,
            structs(vec![root(2), leaf("g", 6, 1), leaf("plain", 6, 1)]),
        ),
        (3, Value::I64(4)),
        (
            4,
            structs(vec![row_group(
                vec![chunk(col0_meta), chunk(column_metadata(36, 32))],
                4,
            )]),
        ),
    ]);
    let bytes = tail_of(&encoded(&footer));
    let Opened::File { metadata, .. } = open(&bytes, FILE_SIZE, &Limits::default(), None).unwrap()
    else {
        panic!("expected Opened::File");
    };

    let mut facts = ChunkFacts::new();
    let request = Request::new(Columns::All, 0..1)
        .with_location()
        .with_geospatial_statistics();
    metadata.extract(&request, &mut facts).unwrap();

    let g0 = facts
        .geospatial_statistics(ChunkSlot {
            row_group: 0,
            column: 0,
        })
        .unwrap();
    assert!(!g0.is_empty());
    assert_eq!(
        g0.bbox(),
        Some(
            BoundingBox::new(-122.5, -122.0, 37.5, 38.0)
                .with_z(0.0, 100.0)
                .with_m(1.5, 9.5)
        )
    );
    assert_eq!(g0.geospatial_types(&facts), Some(&[1_i32, 1001][..]));

    let g1 = facts
        .geospatial_statistics(ChunkSlot {
            row_group: 0,
            column: 1,
        })
        .unwrap();
    assert!(g1.is_empty());
    assert_eq!(g1.bbox(), None);
    assert_eq!(g1.geospatial_types(&facts), None);
    assert_eq!(*g1, GeospatialStatistics::EMPTY);
}

#[test]
fn geospatial_statistics_rejects_missing_bbox_field() {
    let double = |v: f64| Value::Double(v.to_bits());
    // Missing required `ymax` (field 4) in BoundingBox must fail with MissingField.
    let bad_bbox = Value::Struct(vec![(1, double(0.0)), (2, double(1.0)), (3, double(0.0))]);
    let mut bad_col_meta = column_metadata(4, 32);
    bad_col_meta.push((17, Value::Struct(vec![(1, bad_bbox)])));
    let bad_footer = Value::Struct(vec![
        (1, Value::I32(2)),
        (2, structs(vec![root(1), leaf("g", 6, 1)])),
        (3, Value::I64(1)),
        (4, structs(vec![row_group(vec![chunk(bad_col_meta)], 1)])),
    ]);
    let bad_bytes = tail_of(&encoded(&bad_footer));
    let Opened::File {
        metadata: bad_meta, ..
    } = open(&bad_bytes, FILE_SIZE, &Limits::default(), None).unwrap()
    else {
        panic!("expected Opened::File");
    };
    let mut facts = ChunkFacts::new();
    let err = bad_meta
        .extract(
            &Request::new(Columns::All, 0..1).with_geospatial_statistics(),
            &mut facts,
        )
        .unwrap_err();
    assert!(matches!(
        err,
        ExtractError::ColumnChunk {
            source: FooterError::MissingField {
                structure: Structure::BoundingBox,
                field: 4,
            },
            ..
        }
    ));
}

#[test]
fn column_chunk_non_ascending_fields_are_checked_after_meta_data() {
    let location_only = Request::new(Columns::All, 0..1).with_location();

    // `file_path` (field 1) appearing after `meta_data` (field 3) must still be rejected
    // as `Unsupported::ExternalFile` even when only `location` is requested.
    let trailing_file_path = one_chunk_struct(Value::Struct(vec![
        (2, Value::I64(0)),
        (3, Value::Struct(column_metadata(4, 100))),
        (1, text("other.parquet")),
    ]));
    assert!(matches!(
        chunk_error(&trailing_file_path, &location_only),
        FooterError::Unsupported {
            feature: Unsupported::ExternalFile,
            ..
        }
    ));

    // Unencrypted `PAR1` `ColumnChunk` with `crypto_metadata` (field 8) after `meta_data`
    // (field 3) must still be rejected as `Unsupported::Encryption` under `.with_location()`.
    let trailing_crypto = one_chunk_struct(Value::Struct(vec![
        (2, Value::I64(0)),
        (3, Value::Struct(column_metadata(4, 100))),
        (8, Value::Struct(vec![])),
    ]));
    assert!(matches!(
        chunk_error(&trailing_crypto, &location_only),
        FooterError::Unsupported {
            feature: Unsupported::Encryption,
            ..
        }
    ));

    // Duplicate `meta_data` (field 3) after an early-breaking `ColumnMetaData` is rejected.
    let duplicate_meta = one_chunk_struct(Value::Struct(vec![
        (2, Value::I64(0)),
        (3, Value::Struct(column_metadata(4, 100))),
        (3, Value::Struct(column_metadata(4, 100))),
    ]));
    assert!(matches!(
        chunk_error(&duplicate_meta, &location_only),
        FooterError::DuplicateField {
            structure: Structure::ColumnChunk,
            field: 3,
            ..
        }
    ));
}

#[test]
fn int_logical_type_validates_bit_width_against_parquet_spec() {
    let logical_int = |bit_width: i8, signed: bool| {
        Value::Struct(vec![(
            10,
            Value::Struct(vec![(1, Value::I8(bit_width)), (2, Value::Bool(signed))]),
        )])
    };

    for bit_width in [8_i8, 16, 32, 64] {
        for signed in [false, true] {
            let physical_type = if bit_width == 64 { 2 } else { 1 };
            let col = element(
                "c",
                vec![
                    (1, Value::I32(physical_type)),
                    (3, Value::I32(0)),
                    (10, logical_int(bit_width, signed)),
                ],
            );
            let schema = schema_of(vec![root(1), col]).unwrap();
            assert_eq!(
                schema.column(0).unwrap().logical_type(),
                Some(LogicalType::Integer {
                    bit_width: u8::try_from(bit_width).unwrap(),
                    signed,
                })
            );
        }
    }

    for invalid_width in [-8_i8, -1, 0, 1, 7, 15, 24, 31, 48, 63, 65, 127] {
        let col = element(
            "c",
            vec![
                (1, Value::I32(1)),
                (3, Value::I32(0)),
                (10, logical_int(invalid_width, true)),
            ],
        );
        let err = schema_of(vec![root(1), col]).unwrap_err();
        assert!(
            matches!(
                err,
                FooterError::InvalidValue {
                    structure: Structure::LogicalType,
                    field: 1,
                    ..
                }
            ),
            "expected InvalidValue for IntType.bitWidth={invalid_width}, got {err:?}"
        );
    }
}

#[cfg(feature = "encryption")]
mod encryption_unit_tests {
    use aes_gcm::aead::{AeadInPlace, KeyInit};
    use aes_gcm::{Aes128Gcm, Nonce};

    use super::*;
    use crate::crypto::{AesKey, FileAad, FileDecryptionProperties, ModuleType};
    use crate::errors::CryptoError;
    use crate::read::metadata::open_encrypted;

    fn encrypt_gcm_framed_test(key: &[u8; 16], aad: &[u8], plaintext: &[u8]) -> Vec<u8> {
        let cipher = Aes128Gcm::new_from_slice(key).unwrap();
        let nonce_bytes = [0x42_u8; 12];
        let nonce = Nonce::from_slice(&nonce_bytes);
        let mut buf = plaintext.to_vec();
        let tag = cipher
            .encrypt_in_place_detached(nonce, aad, &mut buf)
            .unwrap();
        let frame_len = u32::try_from(nonce_bytes.len() + buf.len() + tag.len()).unwrap();
        let mut out = Vec::with_capacity(4 + frame_len as usize);
        out.extend_from_slice(&frame_len.to_le_bytes());
        out.extend_from_slice(&nonce_bytes);
        out.extend_from_slice(&buf);
        out.extend_from_slice(&tag);
        out
    }

    fn aes_gcm_algo_value(aad_file_unique: &[u8]) -> Value {
        // EncryptionAlgorithm union: field 1 = AES_GCM_V1 { 2: aad_file_unique }
        Value::Struct(vec![(
            1,
            Value::Struct(vec![(2, Value::Binary(aad_file_unique.to_vec()))]),
        )])
    }

    fn pare_tail(algo: Value, encrypted_fmd: &[u8]) -> Vec<u8> {
        let fcm = encoded(&Value::Struct(vec![(1, algo)]));
        let mut footer = Vec::with_capacity(fcm.len() + encrypted_fmd.len());
        footer.extend_from_slice(&fcm);
        footer.extend_from_slice(encrypted_fmd);
        let mut tail = footer.clone();
        tail.extend_from_slice(&u32::try_from(footer.len()).unwrap().to_le_bytes());
        tail.extend_from_slice(b"PARE");
        tail
    }

    fn encrypted_column_chunk(column_name: &str, encrypted_meta: Vec<u8>) -> Value {
        let crypto_meta = Value::Struct(vec![(
            2,
            Value::Struct(vec![(
                1,
                Value::List(ElementType::Binary, vec![text(column_name)]),
            )]),
        )]);
        Value::Struct(vec![
            (2, Value::I64(0)),
            (8, crypto_meta),
            (9, Value::Binary(encrypted_meta)),
        ])
    }

    #[test]
    fn pare_footer_and_encrypted_column_metadata_reject_trailing_gcm_bytes() {
        let footer_key = *b"0123456789012345";
        let col_key = *b"1234567890123450";
        let aad_unique = b"unique12";
        let file_aad = FileAad::new(None, aad_unique);

        let col_meta_bytes = encoded(&Value::Struct(column_metadata(4, 100)));
        let mut col_aad = Vec::new();
        file_aad.write_column_module_aad(ModuleType::ColumnMetaData, 0, 0, &mut col_aad);
        let enc_col_meta = encrypt_gcm_framed_test(&col_key, &col_aad, &col_meta_bytes);

        let build_fmd = |col_meta_payload: Vec<u8>| {
            encoded(&Value::Struct(vec![
                (1, Value::I32(2)),
                (2, structs(vec![root(1), leaf("a", 1, 0)])),
                (3, Value::I64(10)),
                (
                    4,
                    structs(vec![row_group(
                        vec![encrypted_column_chunk("a", col_meta_payload)],
                        10,
                    )]),
                ),
            ]))
        };

        let mut footer_aad = Vec::new();
        file_aad.write_footer_aad(&mut footer_aad);
        let props = FileDecryptionProperties::new()
            .with_footer_key(AesKey::try_from(&footer_key[..]).unwrap())
            .with_column_key("a", AesKey::try_from(&col_key[..]).unwrap());

        // 1. Valid PARE footer opens and extracts cleanly.
        let valid_fmd = build_fmd(enc_col_meta.clone());
        let enc_fmd = encrypt_gcm_framed_test(&footer_key, &footer_aad, &valid_fmd);
        let valid_tail = pare_tail(aes_gcm_algo_value(aad_unique), &enc_fmd);
        let Opened::File { metadata, .. } =
            open_encrypted(&valid_tail, FILE_SIZE, &Limits::default(), None, &props).unwrap()
        else {
            panic!("expected Opened::File");
        };
        let mut facts = ChunkFacts::new();
        metadata
            .extract(
                &Request::new(Columns::All, 0..1).with_location(),
                &mut facts,
            )
            .unwrap();

        // 2. Appending 1 trailing byte inside the PARE footer payload must fail.
        let mut trailing_fmd = enc_fmd;
        trailing_fmd.push(0xAA);
        let bad_pare_tail = pare_tail(aes_gcm_algo_value(aad_unique), &trailing_fmd);
        let pare_err = open_encrypted(&bad_pare_tail, FILE_SIZE, &Limits::default(), None, &props)
            .unwrap_err();
        assert_eq!(
            pare_err,
            OpenError::Crypto(CryptoError::FrameLengthMismatch)
        );

        // 3. Appending 1 trailing byte inside `encrypted_column_metadata` (field 9) must fail.
        let mut trailing_col_meta = enc_col_meta;
        trailing_col_meta.push(0xBB);
        let fmd_with_trailing_col = build_fmd(trailing_col_meta);
        let enc_fmd2 = encrypt_gcm_framed_test(&footer_key, &footer_aad, &fmd_with_trailing_col);
        let tail_col_err = pare_tail(aes_gcm_algo_value(aad_unique), &enc_fmd2);
        let Opened::File {
            metadata: meta_col_err,
            ..
        } = open_encrypted(&tail_col_err, FILE_SIZE, &Limits::default(), None, &props).unwrap()
        else {
            panic!("expected Opened::File");
        };
        let col_err = meta_col_err
            .extract(
                &Request::new(Columns::All, 0..1).with_location(),
                &mut facts,
            )
            .unwrap_err();
        assert!(matches!(
            col_err,
            ExtractError::ColumnChunk {
                row_group: 0,
                column: 0,
                source: FooterError::Crypto(CryptoError::FrameLengthMismatch),
            }
        ));
    }

    #[test]
    fn encrypted_file_allows_plaintext_columns_past_i16_max_column() {
        let footer_key = *b"0123456789012345";
        let aad_unique = b"widefile";
        let props = FileDecryptionProperties::new()
            .with_footer_key(AesKey::try_from(&footer_key[..]).unwrap())
            .with_plaintext_footer_integrity_check(false);

        // 32,770 columns in one row group:
        // - col 0: encrypted with footer key (inline metadata + crypto_metadata)
        // - col 32,768: plaintext column (index > i16::MAX)
        // - col 32,769: encrypted column (index > i16::MAX)
        let col_count = 32_770_usize;
        let mut schema_elems = Vec::with_capacity(col_count + 1);
        schema_elems.push(root(i32::try_from(col_count).unwrap()));
        let mut chunks = Vec::with_capacity(col_count);
        let footer_key_crypto = Value::Struct(vec![(1, Value::Struct(vec![]))]);
        for i in 0..col_count {
            schema_elems.push(leaf("c", 1, 0));
            if i == 0 || i == 32_769 {
                chunks.push(Value::Struct(vec![
                    (2, Value::I64(0)),
                    (3, Value::Struct(column_metadata(4, 100))),
                    (8, footer_key_crypto.clone()),
                ]));
            } else {
                chunks.push(chunk(column_metadata(4, 100)));
            }
        }
        let fmd_wide_cols = footer_bytes(vec![
            (1, Value::I32(2)),
            (2, structs(schema_elems)),
            (3, Value::I64(10)),
            (4, structs(vec![row_group(chunks, 10)])),
            (8, aes_gcm_algo_value(aad_unique)),
        ]);
        let wide_col_tail = tail_of(&fmd_wide_cols);
        let Opened::File {
            metadata: wide_meta,
            ..
        } = open_encrypted(&wide_col_tail, FILE_SIZE, &Limits::default(), None, &props).unwrap()
        else {
            panic!("expected Opened::File");
        };
        assert!(wide_meta.is_encrypted());

        let mut facts = ChunkFacts::new();
        // Plaintext column at index 32,768 succeeds and has no decryptor.
        wide_meta
            .extract(
                &Request::new(Columns::Indices(&[0, 32_768]), 0..1).with_location(),
                &mut facts,
            )
            .unwrap();
        assert!(wide_meta.column_decryptor(0, 0).unwrap().is_some());
        assert!(wide_meta.column_decryptor(0, 32_768).unwrap().is_none());

        // Encrypted column at index 32,769 still fails with OrdinalOutOfRange.
        let extract_err = wide_meta
            .extract(
                &Request::new(Columns::Indices(&[32_769]), 0..1).with_location(),
                &mut facts,
            )
            .unwrap_err();
        assert!(matches!(
            extract_err,
            ExtractError::ColumnChunk {
                row_group: 0,
                column: 32_769,
                source: FooterError::Crypto(CryptoError::OrdinalOutOfRange),
            }
        ));
        let dec_err = wide_meta.column_decryptor(0, 32_769).unwrap_err();
        assert!(matches!(
            dec_err,
            ExtractError::ColumnChunk {
                row_group: 0,
                column: 32_769,
                source: FooterError::Crypto(CryptoError::OrdinalOutOfRange),
            }
        ));
    }

    #[test]
    fn encrypted_file_allows_plaintext_columns_past_i16_max_row_group() {
        let footer_key = *b"0123456789012345";
        let aad_unique = b"manyrg00";
        let props = FileDecryptionProperties::new()
            .with_footer_key(AesKey::try_from(&footer_key[..]).unwrap())
            .with_plaintext_footer_integrity_check(false);

        // 32,769 row groups without explicit `ordinal`, 2 columns (col 0 plaintext,
        // col 1 encrypted). Row group 32,768 has index > i16::MAX.
        let rg_count = 32_769_usize;
        let footer_key_crypto = Value::Struct(vec![(1, Value::Struct(vec![]))]);
        let plain_chunk = chunk(column_metadata(4, 100));
        let enc_chunk = Value::Struct(vec![
            (2, Value::I64(0)),
            (3, Value::Struct(column_metadata(104, 100))),
            (8, footer_key_crypto),
        ]);
        let mut rgs = Vec::with_capacity(rg_count);
        for _ in 0..rg_count {
            rgs.push(row_group(vec![plain_chunk.clone(), enc_chunk.clone()], 1));
        }
        let fmd_many_rgs = footer_bytes(vec![
            (1, Value::I32(2)),
            (2, structs(vec![root(2), leaf("p", 1, 0), leaf("e", 1, 0)])),
            (3, Value::I64(i64::try_from(rg_count).unwrap())),
            (4, structs(rgs)),
            (8, aes_gcm_algo_value(aad_unique)),
        ]);
        let many_rg_tail = tail_of(&fmd_many_rgs);
        let Opened::File {
            metadata: rg_meta, ..
        } = open_encrypted(&many_rg_tail, FILE_SIZE, &Limits::default(), None, &props).unwrap()
        else {
            panic!("expected Opened::File");
        };

        let mut facts = ChunkFacts::new();
        // Plaintext column in row group 32,768 succeeds and returns Ok(None) decryptor.
        rg_meta
            .extract(
                &Request::new(Columns::Indices(&[0]), 32_768..32_769).with_location(),
                &mut facts,
            )
            .unwrap();
        assert!(rg_meta.column_decryptor(32_768, 0).unwrap().is_none());

        // Encrypted column in row group 32,768 fails with OrdinalOutOfRange.
        let extract_err = rg_meta
            .extract(
                &Request::new(Columns::Indices(&[1]), 32_768..32_769).with_location(),
                &mut facts,
            )
            .unwrap_err();
        assert!(matches!(
            extract_err,
            ExtractError::ColumnChunk {
                row_group: 32_768,
                column: 1,
                source: FooterError::Crypto(CryptoError::OrdinalOutOfRange),
            }
        ));
        let dec_err = rg_meta.column_decryptor(32_768, 1).unwrap_err();
        assert!(matches!(
            dec_err,
            ExtractError::ColumnChunk {
                row_group: 32_768,
                column: 1,
                source: FooterError::Crypto(CryptoError::OrdinalOutOfRange),
            }
        ));
    }
}
