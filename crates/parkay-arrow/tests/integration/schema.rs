//! Schema resolution tests: embedded `"ARROW:schema"` IPC decoding, pure Parquet-to-Arrow
//! fallback, `PARQUET:field_id` matching, legacy list layouts, projection, and error paths.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::{DataType, Field, Fields, IntervalUnit, Schema, TimeUnit};
use parkay::Limits;
use parkay::read::column::BinaryLayout;
use parkay::read::metadata::{Opened, open};
use parkay_arrow::{ArrowError, ArrowSchemaOptions, ArrowSchemaPlan, DictionaryPolicy, Projection};
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;

fn write_empty_arrow_parquet(schema: Arc<Schema>, skip_arrow_metadata: bool) -> Vec<u8> {
    let batch = RecordBatch::new_empty(Arc::clone(&schema));
    let mut buf = Vec::new();
    let props = WriterProperties::builder().build();
    let options = parquet::arrow::arrow_writer::ArrowWriterOptions::new()
        .with_properties(props)
        .with_skip_arrow_metadata(skip_arrow_metadata);
    let mut writer = ArrowWriter::try_new_with_options(&mut buf, schema, options).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    buf
}

fn open_parkay(bytes: &[u8]) -> (parkay::read::metadata::Metadata, parkay::schema::Schema) {
    let Opened::File {
        metadata,
        schema: Some(schema),
    } = open(bytes, bytes.len() as u64, &Limits::new(), None).unwrap()
    else {
        panic!("expected full file");
    };
    (metadata, schema)
}

fn full_arrow_schema() -> Arc<Schema> {
    let mut schema_meta = HashMap::new();
    schema_meta.insert("dataset".to_owned(), "comprehensive".to_owned());

    let mut tagged_field = Field::new("tagged_utf8", DataType::Utf8, true);
    let mut field_meta = HashMap::new();
    field_meta.insert("doc".to_owned(), "custom field metadata".to_owned());
    tagged_field.set_metadata(field_meta);

    let mut fields = primitive_and_binary_fields();
    fields.push(tagged_field);
    fields.extend(nested_fields());
    Arc::new(Schema::new_with_metadata(fields, schema_meta))
}

fn primitive_and_binary_fields() -> Vec<Field> {
    vec![
        Field::new("b", DataType::Boolean, false),
        Field::new("i8", DataType::Int8, true),
        Field::new("u8", DataType::UInt8, false),
        Field::new("i16", DataType::Int16, true),
        Field::new("u16", DataType::UInt16, false),
        Field::new("i32", DataType::Int32, true),
        Field::new("u32", DataType::UInt32, false),
        Field::new("i64", DataType::Int64, true),
        Field::new("u64", DataType::UInt64, false),
        Field::new("f16", DataType::Float16, true),
        Field::new("f32", DataType::Float32, true),
        Field::new("f64", DataType::Float64, false),
        Field::new("d32", DataType::Date32, true),
        Field::new("d64", DataType::Date64, true),
        Field::new("t32_ms", DataType::Time32(TimeUnit::Millisecond), true),
        Field::new("t64_us", DataType::Time64(TimeUnit::Microsecond), true),
        Field::new("t64_ns", DataType::Time64(TimeUnit::Nanosecond), true),
        Field::new(
            "ts_s_utc",
            DataType::Timestamp(TimeUnit::Second, Some(Arc::from("UTC"))),
            true,
        ),
        Field::new(
            "ts_ms_tz",
            DataType::Timestamp(TimeUnit::Millisecond, Some(Arc::from("America/Chicago"))),
            true,
        ),
        Field::new(
            "ts_us_none",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            true,
        ),
        Field::new(
            "ts_ns_utc",
            DataType::Timestamp(TimeUnit::Nanosecond, Some(Arc::from("UTC"))),
            true,
        ),
        Field::new("dec32", DataType::Decimal32(9, 2), true),
        Field::new("dec64", DataType::Decimal64(18, 4), true),
        Field::new("dec128", DataType::Decimal128(38, 6), true),
        Field::new("dec256", DataType::Decimal256(50, 10), true),
        Field::new("utf8", DataType::Utf8, true),
        Field::new("large_utf8", DataType::LargeUtf8, true),
        Field::new("utf8_view", DataType::Utf8View, true),
        Field::new("bin", DataType::Binary, true),
        Field::new("large_bin", DataType::LargeBinary, true),
        Field::new("bin_view", DataType::BinaryView, true),
        Field::new("flba16", DataType::FixedSizeBinary(16), true),
        Field::new("iv_ym", DataType::Interval(IntervalUnit::YearMonth), true),
        Field::new("iv_dt", DataType::Interval(IntervalUnit::DayTime), true),
        Field::new(
            "iv_mdn",
            DataType::Interval(IntervalUnit::MonthDayNano),
            true,
        ),
        Field::new(
            "dict_str",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            true,
        ),
        Field::new("null_col", DataType::Null, true),
    ]
}

fn nested_fields() -> Vec<Field> {
    let struct_fields = Fields::from(vec![
        Field::new("s_i32", DataType::Int32, false),
        Field::new("s_view", DataType::Utf8View, true),
    ]);
    let map_entries = Field::new(
        "entries",
        DataType::Struct(Fields::from(vec![
            Field::new("key", DataType::Utf8, false),
            Field::new("value", DataType::Int64, true),
        ])),
        false,
    );
    vec![
        Field::new("st", DataType::Struct(struct_fields), true),
        Field::new(
            "list_i32",
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
            true,
        ),
        Field::new(
            "large_list_utf8",
            DataType::LargeList(Arc::new(Field::new("item", DataType::Utf8, true))),
            true,
        ),
        Field::new(
            "fsl_f32",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
            true,
        ),
        Field::new("map_col", DataType::Map(Arc::new(map_entries), false), true),
    ]
}

#[test]
fn arrow_schema_embedded_round_trips_every_supported_type() {
    let expected = full_arrow_schema();
    let bytes = write_empty_arrow_parquet(Arc::clone(&expected), false);
    let (metadata, parquet_schema) = open_parkay(&bytes);

    let plan =
        ArrowSchemaPlan::try_new(&metadata, &parquet_schema, ArrowSchemaOptions::new()).unwrap();
    assert_eq!(plan.arrow_schema().as_ref(), expected.as_ref());
    assert_eq!(
        plan.arrow_schema()
            .metadata()
            .get("dataset")
            .map(String::as_str),
        Some("comprehensive")
    );

    // DictionaryPolicy::Materialize strips the Dictionary wrapper cleanly.
    let mat_plan = ArrowSchemaPlan::try_new(
        &metadata,
        &parquet_schema,
        ArrowSchemaOptions::new().with_dictionary_policy(DictionaryPolicy::Materialize),
    )
    .unwrap();
    let dict_field = mat_plan.arrow_schema().field_with_name("dict_str").unwrap();
    assert_eq!(dict_field.data_type(), &DataType::Utf8);
}

#[test]
fn pure_parquet_fallback_matches_arrow_rs_and_respects_binary_layout_option() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("b", DataType::Boolean, false),
        Field::new("i8", DataType::Int8, true),
        Field::new("u16", DataType::UInt16, false),
        Field::new("d32", DataType::Date32, true),
        Field::new(
            "ts_us",
            DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::from("UTC"))),
            true,
        ),
        Field::new("s", DataType::Utf8, true),
        Field::new("bin", DataType::Binary, true),
        Field::new("flba", DataType::FixedSizeBinary(16), true),
        Field::new(
            "nested",
            DataType::Struct(Fields::from(vec![
                Field::new("x", DataType::Int64, false),
                Field::new("y", DataType::Utf8, true),
            ])),
            true,
        ),
        Field::new(
            "items",
            DataType::List(Arc::new(Field::new("element", DataType::Int32, true))),
            true,
        ),
    ]));
    // Write WITHOUT ARROW:schema metadata.
    let bytes = write_empty_arrow_parquet(Arc::clone(&schema), true);
    let (metadata, parquet_schema) = open_parkay(&bytes);

    // Default options -> Utf8 / Binary.
    let plan =
        ArrowSchemaPlan::try_new(&metadata, &parquet_schema, ArrowSchemaOptions::new()).unwrap();
    assert_eq!(
        plan.arrow_schema()
            .field_with_name("s")
            .unwrap()
            .data_type(),
        &DataType::Utf8
    );
    assert_eq!(
        plan.arrow_schema()
            .field_with_name("bin")
            .unwrap()
            .data_type(),
        &DataType::Binary
    );
    assert_eq!(plan.arrow_schema().fields().len(), schema.fields().len());

    // View layout option -> Utf8View / BinaryView everywhere (including nested struct leaves).
    let view_plan = ArrowSchemaPlan::try_new(
        &metadata,
        &parquet_schema,
        ArrowSchemaOptions::new().with_binary_layout(BinaryLayout::View),
    )
    .unwrap();
    assert_eq!(
        view_plan
            .arrow_schema()
            .field_with_name("s")
            .unwrap()
            .data_type(),
        &DataType::Utf8View
    );
    assert_eq!(
        view_plan
            .arrow_schema()
            .field_with_name("bin")
            .unwrap()
            .data_type(),
        &DataType::BinaryView
    );
    let DataType::Struct(nested_fields) = view_plan
        .arrow_schema()
        .field_with_name("nested")
        .unwrap()
        .data_type()
    else {
        panic!("expected Struct");
    };
    assert_eq!(nested_fields[1].data_type(), &DataType::Utf8View);

    // Large layout option -> LargeUtf8 / LargeBinary.
    let large_plan = ArrowSchemaPlan::try_new(
        &metadata,
        &parquet_schema,
        ArrowSchemaOptions::new().with_binary_layout(BinaryLayout::Offsets64),
    )
    .unwrap();
    assert_eq!(
        large_plan
            .arrow_schema()
            .field_with_name("s")
            .unwrap()
            .data_type(),
        &DataType::LargeUtf8
    );
    assert_eq!(
        large_plan
            .arrow_schema()
            .field_with_name("bin")
            .unwrap()
            .data_type(),
        &DataType::LargeBinary
    );
}

#[test]
fn legacy_one_and_two_level_lists_and_int96_convert_cleanly() {
    let parquet_schema = Arc::new(
        parse_message_type(
            "message root {
                OPTIONAL INT96 legacy_ts;
                REPEATED INT32 one_level_bare;
                OPTIONAL group two_level_struct (LIST) {
                    REPEATED group array {
                        REQUIRED INT32 a;
                    }
                }
                OPTIONAL group tuple_list (LIST) {
                    REPEATED group tuple_list_tuple {
                        OPTIONAL BYTE_ARRAY s (UTF8);
                    }
                }
                OPTIONAL group map_legacy (MAP_KEY_VALUE) {
                    REPEATED group kv {
                        REQUIRED BYTE_ARRAY k (UTF8);
                        OPTIONAL INT64 v;
                    }
                }
            }",
        )
        .unwrap(),
    );
    let mut buf = Vec::new();
    let writer = SerializedFileWriter::new(
        &mut buf,
        parquet_schema,
        Arc::new(WriterProperties::builder().build()),
    )
    .unwrap();
    writer.close().unwrap();

    let (metadata, schema) = open_parkay(&buf);
    let plan = ArrowSchemaPlan::try_new(
        &metadata,
        &schema,
        ArrowSchemaOptions::new().with_int96_time_unit(TimeUnit::Microsecond),
    )
    .unwrap();
    let arrow = plan.arrow_schema();
    assert_eq!(
        arrow.field_with_name("legacy_ts").unwrap().data_type(),
        &DataType::Timestamp(TimeUnit::Microsecond, None)
    );
    assert!(matches!(
        arrow.field_with_name("one_level_bare").unwrap().data_type(),
        DataType::List(item) if item.data_type() == &DataType::Int32 && !item.is_nullable()
    ));
    assert!(matches!(
        arrow.field_with_name("two_level_struct").unwrap().data_type(),
        DataType::List(item) if matches!(item.data_type(), DataType::Struct(f) if f.len() == 1)
    ));
    assert!(matches!(
        arrow.field_with_name("tuple_list").unwrap().data_type(),
        DataType::List(item) if matches!(item.data_type(), DataType::Struct(f) if f.len() == 1)
    ));
    assert!(matches!(
        arrow.field_with_name("map_legacy").unwrap().data_type(),
        DataType::Map(_, false)
    ));
}

#[test]
fn projection_by_columns_names_and_nested_leaves() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new(
            "user",
            DataType::Struct(Fields::from(vec![
                Field::new("first", DataType::Utf8, true),
                Field::new("last", DataType::Utf8, true),
            ])),
            true,
        ),
        Field::new("score", DataType::Float64, true),
    ]));
    let batch = RecordBatch::new_empty(Arc::clone(&schema));
    let mut buf = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut buf, Arc::clone(&schema), None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();

    let (metadata, parquet_schema) = open_parkay(&buf);
    let plan =
        ArrowSchemaPlan::try_new(&metadata, &parquet_schema, ArrowSchemaOptions::new()).unwrap();
    assert_eq!(plan.leaf_columns(), &[0, 1, 2, 3]);

    // Project by top-level column indices (reordered).
    let by_cols = plan.project(&Projection::Columns(vec![2, 0])).unwrap();
    assert_eq!(by_cols.arrow_schema().fields().len(), 2);
    assert_eq!(by_cols.arrow_schema().field(0).name(), "score");
    assert_eq!(by_cols.arrow_schema().field(1).name(), "id");
    assert_eq!(by_cols.leaf_columns(), &[0, 3]);

    // Project by names.
    let by_names = plan
        .project(&Projection::Names(vec!["user".to_owned()]))
        .unwrap();
    assert_eq!(by_names.leaf_columns(), &[1, 2]);

    // Project ONLY the second child of optional struct `user` (leaf 2).
    let by_leaf = plan.project(&Projection::Leaves(vec![2])).unwrap();
    assert_eq!(by_leaf.leaf_columns(), &[2]);
    assert_eq!(by_leaf.arrow_schema().fields().len(), 1);
    let DataType::Struct(sub) = by_leaf.arrow_schema().field(0).data_type() else {
        panic!("expected Struct");
    };
    assert_eq!(sub.len(), 1);
    assert_eq!(sub[0].name(), "last");

    // Invalid projections return typed errors.
    assert!(matches!(
        plan.project(&Projection::Columns(vec![0, 0])),
        Err(ArrowError::InvalidProjection { .. })
    ));
    assert!(matches!(
        plan.project(&Projection::Columns(vec![99])),
        Err(ArrowError::InvalidProjection { .. })
    ));
    assert!(matches!(
        plan.project(&Projection::Names(vec!["missing".to_owned()])),
        Err(ArrowError::InvalidProjection { .. })
    ));
    assert!(matches!(
        plan.project(&Projection::Leaves(vec![42])),
        Err(ArrowError::InvalidProjection { .. })
    ));
}

#[test]
fn force_view_types_rewrites_embedded_arrow_schema() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("s", DataType::Utf8, true),
        Field::new("ls", DataType::LargeUtf8, false),
        Field::new("b", DataType::Binary, true),
        Field::new("lb", DataType::LargeBinary, false),
        Field::new(
            "dict_s",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            true,
        ),
        Field::new(
            "nested",
            DataType::Struct(Fields::from(vec![
                Field::new("inner_s", DataType::Utf8, true),
                Field::new(
                    "inner_list",
                    DataType::List(Arc::new(Field::new("item", DataType::Binary, true))),
                    true,
                ),
            ])),
            true,
        ),
        Field::new(
            "lv_utf8",
            DataType::ListView(Arc::new(Field::new("item", DataType::Utf8, true))),
            true,
        ),
        Field::new(
            "llv_bin",
            DataType::LargeListView(Arc::new(Field::new("item", DataType::Binary, true))),
            true,
        ),
    ]));

    // Write WITH embedded ARROW:schema metadata.
    let buf = write_empty_arrow_parquet(Arc::clone(&schema), false);
    let (metadata, parquet_schema) = open_parkay(&buf);

    // Without force_view_types, BinaryLayout::View only affects pure-Parquet fallback,
    // so embedded ARROW:schema keeps Utf8/Binary.
    let default_plan = ArrowSchemaPlan::try_new(
        &metadata,
        &parquet_schema,
        ArrowSchemaOptions::new().with_binary_layout(BinaryLayout::View),
    )
    .unwrap();
    assert_eq!(
        default_plan.arrow_schema().field(0).data_type(),
        &DataType::Utf8
    );
    assert_eq!(
        default_plan.arrow_schema().field(2).data_type(),
        &DataType::Binary
    );

    // With force_view_types(true), embedded Utf8/LargeUtf8/Binary/LargeBinary are rewritten
    // to Utf8View/BinaryView, including inside Dictionary values, Structs, and Lists.
    let forced_plan = ArrowSchemaPlan::try_new(
        &metadata,
        &parquet_schema,
        ArrowSchemaOptions::new().with_force_view_types(true),
    )
    .unwrap();
    let out = forced_plan.arrow_schema();
    assert_eq!(out.field(0).data_type(), &DataType::Utf8View);
    assert_eq!(out.field(1).data_type(), &DataType::Utf8View);
    assert_eq!(out.field(2).data_type(), &DataType::BinaryView);
    assert_eq!(out.field(3).data_type(), &DataType::BinaryView);
    assert_eq!(
        out.field(4).data_type(),
        &DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8View))
    );
    let DataType::Struct(sub) = out.field(5).data_type() else {
        panic!("expected Struct");
    };
    assert_eq!(sub[0].data_type(), &DataType::Utf8View);
    let DataType::List(item) = sub[1].data_type() else {
        panic!("expected List");
    };
    assert_eq!(item.data_type(), &DataType::BinaryView);
    let DataType::ListView(lv_item) = out.field(6).data_type() else {
        panic!("expected ListView");
    };
    assert_eq!(lv_item.data_type(), &DataType::Utf8View);
    let DataType::LargeListView(llv_item) = out.field(7).data_type() else {
        panic!("expected LargeListView");
    };
    assert_eq!(llv_item.data_type(), &DataType::BinaryView);
}

fn write_parquet_with_embedded_schema(
    parquet_schema: Arc<parquet::schema::types::Type>,
    arrow_schema: &Schema,
) -> Vec<u8> {
    let props = Arc::new(
        WriterProperties::builder()
            .set_key_value_metadata(Some(vec![crate::support::encode_arrow_schema_kv(
                arrow_schema,
            )]))
            .build(),
    );
    let mut buf = Vec::new();
    let writer = SerializedFileWriter::new(&mut buf, parquet_schema, props).unwrap();
    writer.close().unwrap();
    buf
}

#[test]
fn repeated_parquet_node_rejected_for_non_list_arrow_types() {
    use parquet::basic::{LogicalType, Repetition, Type as PhysicalType};
    use parquet::schema::types::Type;

    let assert_incompatible = |pq_schema: Arc<Type>, arrow_schema: &Schema| {
        let buf = write_parquet_with_embedded_schema(pq_schema, arrow_schema);
        let (meta, schema) = open_parkay(&buf);
        assert!(matches!(
            ArrowSchemaPlan::try_new(&meta, &schema, ArrowSchemaOptions::new()),
            Err(ArrowError::IncompatibleSchema { .. })
        ));
    };

    // 1. REPEATED INT32 mapped to Arrow Int32 (leaf).
    let pq_leaf = Arc::new(parse_message_type("message root { REPEATED INT32 a; }").unwrap());
    let arrow_leaf = Schema::new(vec![Field::new("a", DataType::Int32, true)]);
    assert_incompatible(Arc::clone(&pq_leaf), &arrow_leaf);

    // Same REPEATED INT32 mapped to Arrow List<Int32> remains valid.
    let arrow_list = Schema::new(vec![Field::new(
        "a",
        DataType::List(Arc::new(Field::new("a", DataType::Int32, false))),
        false,
    )]);
    let ok_buf = write_parquet_with_embedded_schema(pq_leaf, &arrow_list);
    let (ok_meta, ok_schema) = open_parkay(&ok_buf);
    ArrowSchemaPlan::try_new(&ok_meta, &ok_schema, ArrowSchemaOptions::new()).unwrap();

    // 2. REPEATED group mapped to Arrow Struct.
    let pq_struct = Arc::new(
        parse_message_type("message root { REPEATED group s { OPTIONAL INT32 x; } }").unwrap(),
    );
    let arrow_struct = Schema::new(vec![Field::new(
        "s",
        DataType::Struct(Fields::from(vec![Field::new("x", DataType::Int32, true)])),
        true,
    )]);
    assert_incompatible(pq_struct, &arrow_struct);

    // 3. REPEATED MAP group mapped to Arrow Map (outer MAP group must not be REPEATED).
    let pq_map = Arc::new(
        parse_message_type(
            "message root {
                REPEATED group m (MAP) {
                    REPEATED group key_value {
                        REQUIRED BYTE_ARRAY k (UTF8);
                        OPTIONAL INT32 v;
                    }
                }
            }",
        )
        .unwrap(),
    );
    let map_entries = Field::new(
        "key_value",
        DataType::Struct(Fields::from(vec![
            Field::new("k", DataType::Utf8, false),
            Field::new("v", DataType::Int32, true),
        ])),
        false,
    );
    let arrow_map = Schema::new(vec![Field::new(
        "m",
        DataType::Map(Arc::new(map_entries), false),
        true,
    )]);
    assert_incompatible(pq_map, &arrow_map);

    // 4. REPEATED UNKNOWN leaf mapped to Arrow Null.
    let null_leaf = Arc::new(
        Type::primitive_type_builder("n", PhysicalType::INT32)
            .with_repetition(Repetition::REPEATED)
            .with_logical_type(Some(LogicalType::Unknown))
            .build()
            .unwrap(),
    );
    let pq_null = Arc::new(
        Type::group_type_builder("root")
            .with_fields(vec![null_leaf])
            .build()
            .unwrap(),
    );
    let arrow_null = Schema::new(vec![Field::new("n", DataType::Null, true)]);
    assert_incompatible(pq_null, &arrow_null);
}

#[test]
fn decimal_scale_mismatch_and_precision_narrowing_are_rejected() {
    let cases: &[(&str, DataType)] = &[
        // Scale mismatches across INT32, INT64, FLBA(16), FLBA(32).
        (
            "message root { OPTIONAL INT32 d (DECIMAL(9, 2)); }",
            DataType::Decimal32(9, 3),
        ),
        (
            "message root { OPTIONAL INT32 d (DECIMAL(9, 2)); }",
            DataType::Decimal64(9, 3),
        ),
        (
            "message root { OPTIONAL INT32 d (DECIMAL(9, 2)); }",
            DataType::Decimal128(10, 4),
        ),
        (
            "message root { OPTIONAL INT64 d (DECIMAL(18, 4)); }",
            DataType::Decimal64(18, 2),
        ),
        (
            "message root { OPTIONAL INT64 d (DECIMAL(18, 4)); }",
            DataType::Decimal128(18, 2),
        ),
        (
            "message root { OPTIONAL FIXED_LEN_BYTE_ARRAY (16) d (DECIMAL(10, 2)); }",
            DataType::Decimal128(10, 4),
        ),
        (
            "message root { OPTIONAL FIXED_LEN_BYTE_ARRAY (32) d (DECIMAL(50, 10)); }",
            DataType::Decimal256(50, 8),
        ),
        // Precision narrowing that would silently truncate upper bits.
        (
            "message root { OPTIONAL FIXED_LEN_BYTE_ARRAY (16) d (DECIMAL(20, 2)); }",
            DataType::Decimal32(9, 2),
        ),
        (
            "message root { OPTIONAL FIXED_LEN_BYTE_ARRAY (16) d (DECIMAL(20, 2)); }",
            DataType::Decimal64(18, 2),
        ),
        (
            "message root { OPTIONAL FIXED_LEN_BYTE_ARRAY (16) d (DECIMAL(20, 2)); }",
            DataType::Decimal128(15, 2),
        ),
        (
            "message root { OPTIONAL FIXED_LEN_BYTE_ARRAY (32) d (DECIMAL(50, 2)); }",
            DataType::Decimal256(45, 2),
        ),
    ];

    for (ddl, arrow_dt) in cases {
        let pq_schema = Arc::new(parse_message_type(ddl).unwrap());
        let arrow_schema = Schema::new(vec![Field::new("d", arrow_dt.clone(), true)]);
        let buf = write_parquet_with_embedded_schema(pq_schema, &arrow_schema);
        let (meta, schema) = open_parkay(&buf);
        let res = ArrowSchemaPlan::try_new(&meta, &schema, ArrowSchemaOptions::new());
        assert!(
            matches!(res, Err(ArrowError::IncompatibleSchema { .. })),
            "expected IncompatibleSchema for `{ddl}` -> `{arrow_dt:?}`, got {res:?}"
        );
    }

    // Valid lossless mappings (matching scale and Parquet precision <= Arrow precision) succeed.
    let valid_cases: &[(&str, DataType)] = &[
        (
            "message root { OPTIONAL FIXED_LEN_BYTE_ARRAY (16) d (DECIMAL(8, 2)); }",
            DataType::Decimal32(9, 2),
        ),
        (
            "message root { OPTIONAL FIXED_LEN_BYTE_ARRAY (16) d (DECIMAL(15, 2)); }",
            DataType::Decimal64(18, 2),
        ),
        (
            "message root { OPTIONAL INT32 d (DECIMAL(7, 2)); }",
            DataType::Decimal128(10, 2),
        ),
    ];
    for (ddl, arrow_dt) in valid_cases {
        let pq_schema = Arc::new(parse_message_type(ddl).unwrap());
        let arrow_schema = Schema::new(vec![Field::new("d", arrow_dt.clone(), true)]);
        let buf = write_parquet_with_embedded_schema(pq_schema, &arrow_schema);
        let (meta, schema) = open_parkay(&buf);
        let plan = ArrowSchemaPlan::try_new(&meta, &schema, ArrowSchemaOptions::new()).unwrap();
        assert_eq!(plan.arrow_schema().field(0).data_type(), arrow_dt);
    }
}

#[test]
fn legacy_one_level_and_bare_repeated_unknown_lists_compile_and_read() {
    use arrow_array::Array;
    use arrow_array::cast::AsArray;
    use bytes::Bytes;
    use parkay_arrow::ParquetRecordBatchReaderBuilder;
    use parquet::basic::{LogicalType, Repetition, Type as PhysicalType};
    use parquet::data_type::Int32Type;
    use parquet::schema::types::Type;

    let bare_col = Arc::new(
        Type::primitive_type_builder("bare_nulls", PhysicalType::INT32)
            .with_repetition(Repetition::REPEATED)
            .with_logical_type(Some(LogicalType::Unknown))
            .build()
            .unwrap(),
    );
    let one_level_elem = Arc::new(
        Type::primitive_type_builder("elem", PhysicalType::INT32)
            .with_repetition(Repetition::REPEATED)
            .with_logical_type(Some(LogicalType::Unknown))
            .build()
            .unwrap(),
    );
    let one_level_list = Arc::new(
        Type::group_type_builder("one_level_nulls")
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(Some(LogicalType::List))
            .with_fields(vec![one_level_elem])
            .build()
            .unwrap(),
    );
    let root = Arc::new(
        Type::group_type_builder("root")
            .with_fields(vec![bare_col, one_level_list])
            .build()
            .unwrap(),
    );

    let mut buf = Vec::new();
    let mut writer = SerializedFileWriter::new(
        &mut buf,
        root,
        Arc::new(WriterProperties::builder().build()),
    )
    .unwrap();
    {
        let mut rg = writer.next_row_group().unwrap();
        // Row 0: [null, null], Row 1: []
        let mut c0 = rg.next_column().unwrap().unwrap();
        c0.typed::<Int32Type>()
            .write_batch(&[0, 0], Some(&[1, 1, 0]), Some(&[0, 1, 0]))
            .unwrap();
        c0.close().unwrap();

        // Row 0: [null], Row 1: null (outer list null)
        let mut c1 = rg.next_column().unwrap().unwrap();
        c1.typed::<Int32Type>()
            .write_batch(&[0], Some(&[2, 0]), Some(&[0, 0]))
            .unwrap();
        c1.close().unwrap();
        rg.close().unwrap();
    }
    writer.close().unwrap();

    let (metadata, parquet_schema) = open_parkay(&buf);

    for plan in [
        ArrowSchemaPlan::from_parquet_schema(&parquet_schema, ArrowSchemaOptions::new()).unwrap(),
        ArrowSchemaPlan::try_new(&metadata, &parquet_schema, ArrowSchemaOptions::new()).unwrap(),
    ] {
        let arrow = plan.arrow_schema();
        assert!(matches!(
            arrow.field_with_name("bare_nulls").unwrap().data_type(),
            DataType::List(item) if item.data_type() == &DataType::Null && item.is_nullable()
        ));
        assert!(matches!(
            arrow.field_with_name("one_level_nulls").unwrap().data_type(),
            DataType::List(item) if item.data_type() == &DataType::Null && item.is_nullable()
        ));
    }

    let reader = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(buf))
        .unwrap()
        .build()
        .unwrap();
    let batches: Vec<RecordBatch> = reader.collect::<Result<_, _>>().unwrap();
    assert_eq!(batches.len(), 1);
    let batch = &batches[0];
    assert_eq!(batch.num_rows(), 2);

    let bare = batch.column(0).as_list::<i32>();
    assert_eq!(bare.value_length(0), 2);
    assert_eq!(bare.value_length(1), 0);
    assert_eq!(bare.values().data_type(), &DataType::Null);

    let one_level = batch.column(1).as_list::<i32>();
    assert!(!one_level.is_null(0));
    assert_eq!(one_level.value_length(0), 1);
    assert!(one_level.is_null(1));
    assert_eq!(one_level.values().data_type(), &DataType::Null);
}

#[test]
fn with_schema_overrides_embedded_arrow_schema_and_decodes_target_types() {
    use arrow_array::{Array, Int32Array, StringArray, StringViewArray};
    use bytes::Bytes;
    use parkay_arrow::{ArrowReaderOptions, ParquetRecordBatchReaderBuilder};

    let orig_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("name", DataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&orig_schema),
        vec![
            Arc::new(Int32Array::from(vec![10, 20, 30])),
            Arc::new(StringArray::from(vec![Some("a"), None, Some("c")])),
        ],
    )
    .unwrap();
    let mut buf = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut buf, orig_schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let bytes = Bytes::from(buf);

    // Caller supplies a reordered schema converting `name` to `Utf8View` with custom metadata.
    let mut custom_meta = HashMap::new();
    custom_meta.insert("owner".to_owned(), "analytics".to_owned());
    let target_schema = Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("name", DataType::Utf8View, true),
            Field::new("id", DataType::Int32, false),
        ],
        custom_meta.clone(),
    ));

    let opts = ArrowReaderOptions::new().with_schema(Arc::clone(&target_schema));
    assert_eq!(opts.schema(), Some(&target_schema));

    let reader = ParquetRecordBatchReaderBuilder::try_new_with_options(bytes.clone(), opts)
        .unwrap()
        .build()
        .unwrap();
    assert_eq!(reader.arrow_schema(), &target_schema);
    let out: Vec<RecordBatch> = reader.collect::<Result<_, _>>().unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].schema(), target_schema);
    assert_eq!(out[0].schema().metadata(), &custom_meta);
    let names = out[0]
        .column(0)
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    assert_eq!(names.value(0), "a");
    assert!(names.is_null(1));
    assert_eq!(names.value(2), "c");

    // Supplying an unknown field fails with IncompatibleSchema.
    let bad_schema = Arc::new(Schema::new(vec![Field::new(
        "nonexistent",
        DataType::Int32,
        true,
    )]));
    let err = ParquetRecordBatchReaderBuilder::try_new_with_options(
        bytes,
        ArrowReaderOptions::new().with_schema(bad_schema),
    )
    .unwrap_err();
    assert!(matches!(err, ArrowError::IncompatibleSchema { .. }));
}

#[test]
fn int96_timezone_and_binary_as_string_options_apply_cleanly() {
    use std::path::PathBuf;

    use arrow_array::{BinaryArray, StringArray, StringViewArray};
    use bytes::Bytes;
    use parkay_arrow::{ArrowReaderOptions, ParquetRecordBatchReaderBuilder};
    use parquet::arrow::arrow_writer::ArrowWriterOptions;

    // 1. Real INT96 fixture with custom unit + timezone.
    let int96_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/parquet-testing/data/int96_from_spark.parquet");
    let int96_bytes = Bytes::from(std::fs::read(&int96_path).unwrap());
    let tz: Arc<str> = Arc::from("UTC");
    let int96_opts = ArrowReaderOptions::new().with_schema_options(
        ArrowSchemaOptions::new()
            .with_int96_time_unit(TimeUnit::Microsecond)
            .with_int96_timezone(Some(Arc::clone(&tz))),
    );
    assert_eq!(int96_opts.schema_options().int96_timezone(), Some("UTC"));
    let reader = ParquetRecordBatchReaderBuilder::try_new_with_options(int96_bytes, int96_opts)
        .unwrap()
        .build()
        .unwrap();
    assert_eq!(
        reader.arrow_schema().field(0).data_type(),
        &DataType::Timestamp(TimeUnit::Microsecond, Some(tz))
    );
    let batches: Vec<RecordBatch> = reader.collect::<Result<_, _>>().unwrap();
    assert!(batches.iter().map(RecordBatch::num_rows).sum::<usize>() > 0);

    // 2. Unannotated BYTE_ARRAY column (skip ARROW:schema) decoded via `binary_as_string`.
    let raw_schema = Arc::new(Schema::new(vec![Field::new(
        "raw",
        DataType::Binary,
        false,
    )]));
    let batch = RecordBatch::try_new(
        Arc::clone(&raw_schema),
        vec![Arc::new(BinaryArray::from_vec(vec![b"hello", b"world"]))],
    )
    .unwrap();
    let mut buf = Vec::new();
    let writer_opts = ArrowWriterOptions::new().with_skip_arrow_metadata(true);
    let mut writer = ArrowWriter::try_new_with_options(&mut buf, raw_schema, writer_opts).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let bin_bytes = Bytes::from(buf);

    for (layout, expected_dt) in [
        (BinaryLayout::Offsets32, DataType::Utf8),
        (BinaryLayout::Offsets64, DataType::LargeUtf8),
        (BinaryLayout::View, DataType::Utf8View),
    ] {
        let opts = ArrowReaderOptions::new().with_schema_options(
            ArrowSchemaOptions::new()
                .with_binary_as_string(true)
                .with_binary_layout(layout),
        );
        assert!(opts.schema_options().binary_as_string());
        let bin_reader =
            ParquetRecordBatchReaderBuilder::try_new_with_options(bin_bytes.clone(), opts)
                .unwrap()
                .build()
                .unwrap();
        assert_eq!(bin_reader.arrow_schema().field(0).data_type(), &expected_dt);
        let out: Vec<RecordBatch> = bin_reader.collect::<Result<_, _>>().unwrap();
        if expected_dt == DataType::Utf8 {
            let arr = out[0]
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            assert_eq!(arr.value(0), "hello");
            assert_eq!(arr.value(1), "world");
        } else if expected_dt == DataType::Utf8View {
            let arr = out[0]
                .column(0)
                .as_any()
                .downcast_ref::<StringViewArray>()
                .unwrap();
            assert_eq!(arr.value(0), "hello");
            assert_eq!(arr.value(1), "world");
        }
    }
}

#[test]
fn canonical_arrow_extension_metadata_attached_for_uuid_json_and_geoarrow() {
    use std::path::PathBuf;

    use bytes::Bytes;
    use parkay_arrow::ParquetFile;
    use parquet::basic::{
        LogicalType as ParquetLogicalType, Repetition as ParquetRepetition, Type as PhysicalType,
    };
    use parquet::schema::types::Type;

    let data_dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/parquet-testing/data");

    // 1. JSON logical type -> `arrow.json`
    let json_bytes = Bytes::from(std::fs::read(data_dir.join("json.parquet")).unwrap());
    let json_file =
        ParquetFile::open(&json_bytes, &parkay_arrow::ArrowReaderOptions::new()).unwrap();
    let json_field = json_file.arrow_schema().field(0);
    assert_eq!(
        json_field
            .metadata()
            .get("ARROW:extension:name")
            .map(String::as_str),
        Some("arrow.json")
    );

    // 2. GEOMETRY / GEOGRAPHY fixtures -> `geoarrow.wkb` + CRS / edges JSON metadata
    for (fixture, expect_meta_contains) in [
        ("geospatial/geospatial.parquet", "{}"),
        ("geospatial/crs-srid.parquet", "\"crs\":\"srid:5070\""),
        (
            "geospatial/crs-geography.parquet",
            "\"edges\":\"spherical\"",
        ),
    ] {
        let bytes = Bytes::from(std::fs::read(data_dir.join(fixture)).unwrap());
        let file = ParquetFile::open(&bytes, &parkay_arrow::ArrowReaderOptions::new()).unwrap();
        let geo_field = file
            .arrow_schema()
            .fields()
            .iter()
            .find(|f| {
                f.metadata().get("ARROW:extension:name").map(String::as_str) == Some("geoarrow.wkb")
            })
            .unwrap_or_else(|| panic!("expected geoarrow.wkb field in {fixture}"));
        let meta = geo_field
            .metadata()
            .get("ARROW:extension:metadata")
            .expect("geoarrow.wkb should carry ARROW:extension:metadata");
        assert!(
            meta.contains(expect_meta_contains),
            "{fixture}: expected `{expect_meta_contains}` in `{meta}`"
        );
    }

    // 3. UUID logical type (FLBA(16)) -> `arrow.uuid`
    let uuid_col = Arc::new(
        Type::primitive_type_builder("id", PhysicalType::FIXED_LEN_BYTE_ARRAY)
            .with_length(16)
            .with_repetition(ParquetRepetition::REQUIRED)
            .with_logical_type(Some(ParquetLogicalType::Uuid))
            .build()
            .unwrap(),
    );
    let root = Arc::new(
        Type::group_type_builder("root")
            .with_fields(vec![uuid_col])
            .build()
            .unwrap(),
    );
    let mut buf = Vec::new();
    let writer = SerializedFileWriter::new(
        &mut buf,
        root,
        Arc::new(WriterProperties::builder().build()),
    )
    .unwrap();
    writer.close().unwrap();
    let uuid_file =
        ParquetFile::open(&Bytes::from(buf), &parkay_arrow::ArrowReaderOptions::new()).unwrap();
    assert_eq!(
        uuid_file
            .arrow_schema()
            .field(0)
            .metadata()
            .get("ARROW:extension:name")
            .map(String::as_str),
        Some("arrow.uuid")
    );
}
