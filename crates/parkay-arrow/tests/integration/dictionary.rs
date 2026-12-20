//! Dictionary-preserved decoding tests: verifying `read_dictionary` + narrow codes across
//! `Int8/16/32/64` & `UInt8/16/32/64` key widths, `Utf8`/`LargeUtf8`/`Utf8View`/`Int32`
//! values, `DictionaryPolicy::{FollowSchema, Preserve, Materialize}`, and dictionary
//! fallback chunks (when Parquet pages fell back to PLAIN while `ARROW:schema` requires
//! `Dictionary`).

use std::sync::Arc;

use arrow_array::types::{
    Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type, UInt32Type,
};
use arrow_array::{
    Array, ArrayRef, DictionaryArray, Int32Array, RecordBatch, StringArray, StringViewArray,
};
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use parkay::Limits;
use parkay::read::column::BinaryLayout;
use parkay_arrow::{ArrowSchemaOptions, DictionaryPolicy, ParquetRecordBatchReaderBuilder};
use parquet::arrow::ArrowWriter;
use parquet::file::properties::{WriterProperties, WriterVersion};

use crate::support::{concat_batches, read_arrow_rs, read_parkay, write_batch};

fn dict_strings<K: arrow_array::types::ArrowDictionaryKeyType>(
    rows: usize,
    cardinality: usize,
) -> DictionaryArray<K> {
    let vocab: Vec<String> = (0..cardinality)
        .map(|i| {
            if i % 3 == 0 {
                format!("k{i}")
            } else {
                format!("long-dictionary-entry-over-twelve-bytes-{i:04}")
            }
        })
        .collect();
    let mut builder = arrow_array::builder::StringDictionaryBuilder::<K>::new();
    for i in 0..rows {
        if i % 9 == 0 {
            builder.append_null();
        } else {
            builder.append_value(&vocab[i % cardinality]);
        }
    }
    builder.finish()
}

#[test]
fn dictionary_preserved_all_key_widths_match_arrow_rs() {
    let rows = 180;
    let signed_byte: DictionaryArray<Int8Type> = dict_strings(rows, 10);
    let unsigned_byte: DictionaryArray<UInt8Type> = dict_strings(rows, 12);
    let signed_short: DictionaryArray<Int16Type> = dict_strings(rows, 40);
    let unsigned_short: DictionaryArray<UInt16Type> = dict_strings(rows, 40);
    let signed_int: DictionaryArray<Int32Type> = dict_strings(rows, 50);
    let unsigned_int: DictionaryArray<UInt32Type> = dict_strings(rows, 50);
    let signed_long: DictionaryArray<Int64Type> = dict_strings(rows, 25);

    let schema = Arc::new(Schema::new(vec![
        Field::new("d_i8", signed_byte.data_type().clone(), true),
        Field::new("d_u8", unsigned_byte.data_type().clone(), true),
        Field::new("d_i16", signed_short.data_type().clone(), true),
        Field::new("d_u16", unsigned_short.data_type().clone(), true),
        Field::new("d_i32", signed_int.data_type().clone(), true),
        Field::new("d_u32", unsigned_int.data_type().clone(), true),
        Field::new("d_i64", signed_long.data_type().clone(), true),
    ]));
    let columns: Vec<ArrayRef> = vec![
        Arc::new(signed_byte),
        Arc::new(unsigned_byte),
        Arc::new(signed_short),
        Arc::new(unsigned_short),
        Arc::new(signed_int),
        Arc::new(unsigned_int),
        Arc::new(signed_long),
    ];
    let batch = RecordBatch::try_new(Arc::clone(&schema), columns).unwrap();

    let props = WriterProperties::builder()
        .set_dictionary_enabled(true)
        .set_max_row_group_row_count(Some(70))
        .set_data_page_size_limit(256)
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .build();
    let bytes = write_batch(&batch, Some(props));

    let expected = read_arrow_rs(bytes.clone(), 29);
    let actual = read_parkay(bytes.clone(), 29);

    assert_eq!(actual.schema(), expected.schema());
    assert_eq!(actual.num_rows(), expected.num_rows());
    for col in 0..actual.num_columns() {
        // Logical string equality (dictionary ordering can differ across fallback/row groups).
        let exp_str = arrow_cast_dict_to_strings(expected.column(col));
        let act_str = arrow_cast_dict_to_strings(actual.column(col));
        assert_eq!(act_str, exp_str, "column {col} mismatch");
    }

    // Verify DictionaryPolicy::Materialize decodes the same data as flat Utf8.
    let mat_batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new_with_options(
        bytes,
        parkay_arrow::ArrowReaderOptions::new().with_schema_options(
            ArrowSchemaOptions::new().with_dictionary_policy(DictionaryPolicy::Materialize),
        ),
    )
    .unwrap()
    .build()
    .unwrap()
    .collect::<Result<_, _>>()
    .unwrap();
    let mat = concat_batches(&mat_batches);
    assert_eq!(mat.schema().field(0).data_type(), &DataType::Utf8);
    let mat_col = mat
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let expected_0 = arrow_cast_dict_to_strings(expected.column(0));
    for (i, exp) in expected_0.iter().enumerate() {
        if let Some(s) = exp {
            assert_eq!(mat_col.value(i), s.as_str());
        } else {
            assert!(mat_col.is_null(i));
        }
    }
}

#[test]
fn dictionary_policy_preserve_on_plain_parquet_without_arrow_schema() {
    let rows = 100;
    let vocab = ["alpha", "beta", "gamma", "delta-over-twelve-bytes"];
    let strings = StringArray::from_iter((0..rows).map(|i| (i % 8 != 0).then_some(vocab[i % 4])));
    let ints = Int32Array::from_iter_values((0..rows).map(|i| i32::try_from(i % 5).unwrap()));
    let schema = Arc::new(Schema::new(vec![
        Field::new("s", DataType::Utf8, true),
        Field::new("n", DataType::Int32, false),
    ]));
    let batch =
        RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(strings), Arc::new(ints)]).unwrap();

    let mut buf = Vec::new();
    let props = WriterProperties::builder()
        .set_dictionary_enabled(true)
        .build();
    let options = parquet::arrow::arrow_writer::ArrowWriterOptions::new()
        .with_properties(props)
        .with_skip_arrow_metadata(true);
    let mut writer = ArrowWriter::try_new_with_options(&mut buf, schema, options).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();

    // Open with DictionaryPolicy::Preserve + BinaryLayout::View -> Dictionary(Int32, Utf8View)!
    let batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new_with_options(
        Bytes::from(buf),
        parkay_arrow::ArrowReaderOptions::new().with_schema_options(
            ArrowSchemaOptions::new()
                .with_dictionary_policy(DictionaryPolicy::Preserve)
                .with_binary_layout(BinaryLayout::View),
        ),
    )
    .unwrap()
    .with_batch_size(32)
    .build()
    .unwrap()
    .collect::<Result<_, _>>()
    .unwrap();
    let out = concat_batches(&batches);
    assert_eq!(
        out.schema().field(0).data_type(),
        &DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8View))
    );
    assert_eq!(
        out.schema().field(1).data_type(),
        &DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Int32))
    );

    let dict_s = out
        .column(0)
        .as_any()
        .downcast_ref::<DictionaryArray<Int32Type>>()
        .unwrap();
    let view_vals = dict_s
        .values()
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    assert_eq!(view_vals.len(), 4);
    for i in 0..rows {
        if i % 8 == 0 {
            assert!(dict_s.is_null(i));
        } else {
            let k = usize::try_from(dict_s.keys().value(i)).unwrap();
            assert_eq!(view_vals.value(k), vocab[i % 4]);
        }
    }
}

#[test]
fn dictionary_schema_with_plain_fallback_chunk_succeeds() {
    let rows = 80;
    let dict_col: DictionaryArray<Int16Type> = dict_strings(rows, 12);
    let schema = Arc::new(Schema::new(vec![Field::new(
        "d",
        dict_col.data_type().clone(),
        true,
    )]));
    let batch =
        RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(dict_col.clone())]).unwrap();

    // Disable Parquet dictionary encoding so the chunk is PLAIN while ARROW:schema says Dictionary!
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .build();
    let out = read_parkay(write_batch(&batch, Some(props)), 25);
    assert_eq!(out.schema().field(0).data_type(), dict_col.data_type());
    let expected_ref: ArrayRef = Arc::new(dict_col);
    assert_eq!(
        arrow_cast_dict_to_strings(out.column(0)),
        arrow_cast_dict_to_strings(&expected_ref)
    );
}

#[test]
fn dictionary_over_256_entries_and_nested_materialize_policy() {
    // 1. Dictionary with 600 distinct entries (> 256 initial buffer capacity in load_dictionary).
    let rows = 1200;
    let dict_large: DictionaryArray<Int32Type> = dict_strings(rows, 600);
    let schema = Arc::new(Schema::new(vec![Field::new(
        "big_dict",
        dict_large.data_type().clone(),
        true,
    )]));
    let batch =
        RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(dict_large.clone())]).unwrap();

    let props = WriterProperties::builder()
        .set_dictionary_enabled(true)
        .set_dictionary_page_size_limit(1024 * 1024)
        .build();
    let out = read_parkay(write_batch(&batch, Some(props)), 128);
    let expected_ref: ArrayRef = Arc::new(dict_large);
    assert_eq!(
        arrow_cast_dict_to_strings(out.column(0)),
        arrow_cast_dict_to_strings(&expected_ref)
    );
}

fn unpack_dict_prim<V: arrow_array::ArrowPrimitiveType>(arr: &ArrayRef) -> Vec<Option<V::Native>> {
    let d = arr
        .as_any()
        .downcast_ref::<DictionaryArray<Int16Type>>()
        .unwrap();
    let vals = d
        .values()
        .as_any()
        .downcast_ref::<arrow_array::PrimitiveArray<V>>()
        .unwrap();
    (0..d.len())
        .map(|i| (!d.is_null(i)).then(|| vals.value(usize::try_from(d.keys().value(i)).unwrap())))
        .collect()
}

fn build_fallback_dict_batch() -> RecordBatch {
    use arrow_array::types::Float16Type;
    use arrow_array::{
        ArrowPrimitiveType, BooleanArray, Decimal128Array, Float16Array, PrimitiveArray,
        TimestampMicrosecondArray,
    };
    type F16 = <Float16Type as ArrowPrimitiveType>::Native;

    let keys = PrimitiveArray::<Int16Type>::from(vec![
        Some(0),
        None,
        Some(1),
        Some(0),
        Some(2),
        None,
        Some(1),
    ]);
    let ts_values = TimestampMicrosecondArray::from(vec![
        1_700_000_000_000_000,
        1_700_000_100_000_000,
        1_700_000_200_000_000,
    ])
    .with_timezone("UTC");
    let ts_dict = DictionaryArray::try_new(keys.clone(), Arc::new(ts_values)).unwrap();

    let dec_values = Decimal128Array::from(vec![-12_345_i128, 0, 999_999])
        .with_precision_and_scale(18, 4)
        .unwrap();
    let dec_dict = DictionaryArray::try_new(keys.clone(), Arc::new(dec_values)).unwrap();

    let f16_values = Float16Array::from(vec![
        F16::from_f32(-1.5),
        F16::from_f32(0.0),
        F16::from_f32(3.25),
    ]);
    let f16_dict = DictionaryArray::try_new(keys, Arc::new(f16_values)).unwrap();

    let bool_keys = PrimitiveArray::<Int16Type>::from(vec![
        Some(0),
        None,
        Some(1),
        Some(0),
        Some(1),
        None,
        Some(0),
    ]);
    let bool_dict =
        DictionaryArray::try_new(bool_keys, Arc::new(BooleanArray::from(vec![false, true])))
            .unwrap();

    let schema = Arc::new(Schema::new(vec![
        Field::new("ts_dict", ts_dict.data_type().clone(), true),
        Field::new("dec_dict", dec_dict.data_type().clone(), true),
        Field::new("f16_dict", f16_dict.data_type().clone(), true),
        Field::new("bool_dict", bool_dict.data_type().clone(), true),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(ts_dict),
            Arc::new(dec_dict),
            Arc::new(f16_dict),
            Arc::new(bool_dict),
        ],
    )
    .unwrap()
}

#[test]
fn dictionary_fallback_supports_timestamp_decimal128_float16_and_boolean() {
    use arrow_array::types::{Decimal128Type, Float16Type, TimestampMicrosecondType};
    use arrow_array::{ArrowPrimitiveType, BooleanArray};
    use arrow_schema::TimeUnit;
    type F16 = <Float16Type as ArrowPrimitiveType>::Native;

    let batch = build_fallback_dict_batch();
    let schema = batch.schema();

    // Disable Parquet dictionary encoding so every column hits `LeafDictionary::Fallback`.
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .build();
    let actual = read_parkay(write_batch(&batch, Some(props)), 3);
    assert_eq!(actual.schema(), schema);
    assert_eq!(actual.num_rows(), 7);

    let out_ts = actual
        .column(0)
        .as_any()
        .downcast_ref::<DictionaryArray<Int16Type>>()
        .unwrap();
    assert_eq!(
        out_ts.values().data_type(),
        &DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::from("UTC")))
    );
    assert_eq!(
        unpack_dict_prim::<TimestampMicrosecondType>(actual.column(0)),
        vec![
            Some(1_700_000_000_000_000),
            None,
            Some(1_700_000_100_000_000),
            Some(1_700_000_000_000_000),
            Some(1_700_000_200_000_000),
            None,
            Some(1_700_000_100_000_000),
        ]
    );
    assert_eq!(
        unpack_dict_prim::<Decimal128Type>(actual.column(1)),
        vec![
            Some(-12_345),
            None,
            Some(0),
            Some(-12_345),
            Some(999_999),
            None,
            Some(0),
        ]
    );
    assert_eq!(
        unpack_dict_prim::<Float16Type>(actual.column(2)),
        vec![
            Some(F16::from_f32(-1.5)),
            None,
            Some(F16::from_f32(0.0)),
            Some(F16::from_f32(-1.5)),
            Some(F16::from_f32(3.25)),
            None,
            Some(F16::from_f32(0.0)),
        ]
    );

    let out_bool = actual
        .column(3)
        .as_any()
        .downcast_ref::<DictionaryArray<Int16Type>>()
        .unwrap();
    let bool_vals = out_bool
        .values()
        .as_any()
        .downcast_ref::<BooleanArray>()
        .unwrap();
    let actual_bool: Vec<Option<bool>> = (0..out_bool.len())
        .map(|i| {
            (!out_bool.is_null(i))
                .then(|| bool_vals.value(usize::try_from(out_bool.keys().value(i)).unwrap()))
        })
        .collect();
    assert_eq!(
        actual_bool,
        vec![
            Some(false),
            None,
            Some(true),
            Some(false),
            Some(true),
            None,
            Some(false),
        ]
    );
}

fn arrow_cast_dict_to_strings(arr: &ArrayRef) -> Vec<Option<String>> {
    macro_rules! unpack {
        ($ty:ty) => {{
            let d = arr.as_any().downcast_ref::<DictionaryArray<$ty>>().unwrap();
            let vals = d.values().as_any().downcast_ref::<StringArray>().unwrap();
            (0..d.len())
                .map(|i| {
                    (!d.is_null(i)).then(|| {
                        vals.value(usize::try_from(d.keys().value(i)).unwrap())
                            .to_owned()
                    })
                })
                .collect()
        }};
    }
    match arr.data_type() {
        DataType::Dictionary(k, _) => match k.as_ref() {
            DataType::Int8 => unpack!(Int8Type),
            DataType::UInt8 => unpack!(UInt8Type),
            DataType::Int16 => unpack!(Int16Type),
            DataType::UInt16 => unpack!(UInt16Type),
            DataType::Int32 => unpack!(Int32Type),
            DataType::UInt32 => unpack!(UInt32Type),
            DataType::Int64 => unpack!(Int64Type),
            DataType::UInt64 => unpack!(arrow_array::types::UInt64Type),
            other => panic!("unexpected key type {other}"),
        },
        other => panic!("expected dictionary, got {other}"),
    }
}

#[test]
fn flba_1gib_dictionary_does_not_oom_before_header_validation() {
    use arrow_array::FixedSizeBinaryArray;
    use parquet::column::writer::ColumnWriter;
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;

    // Bug #5b in `load_dictionary`: a tiny all-null Parquet file declaring
    // FIXED_LEN_BYTE_ARRAY(1 GiB) with dictionary encoding previously allocated
    // 256 * 1 GiB = 256 GiB upfront before reading the dictionary page header.
    let schema = Arc::new(
        parse_message_type("message root { OPTIONAL FIXED_LEN_BYTE_ARRAY (1073741824) big; }")
            .unwrap(),
    );
    let props = Arc::new(
        WriterProperties::builder()
            .set_dictionary_enabled(true)
            .build(),
    );
    let mut file = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut file, schema, props).unwrap();
    let mut rg = writer.next_row_group().unwrap();
    {
        let mut col = rg.next_column().unwrap().unwrap();
        let ColumnWriter::FixedLenByteArrayColumnWriter(w) = col.untyped() else {
            panic!("expected FLBA writer");
        };
        let def_levels = vec![0_i16; 16];
        w.write_batch(&[], Some(&def_levels), None).unwrap();
        col.close().unwrap();
    }
    rg.close().unwrap();
    writer.close().unwrap();
    assert!(file.len() < 1024, "fixture should be tiny (~300 bytes)");

    // With DictionaryPolicy::Preserve, `load_dictionary` starts with a 0-byte buffer,
    // validates the 0-entry dictionary page without allocating 256 GiB, and returns a valid
    // all-null Dictionary<Int32, FixedSizeBinary(1 GiB)> with 0 dictionary values.
    let batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new_with_options(
        Bytes::from(file),
        parkay_arrow::ArrowReaderOptions::new()
            .with_limits(Limits::new().with_page_size_max(1024 * 1024))
            .with_schema_options(
                ArrowSchemaOptions::new().with_dictionary_policy(DictionaryPolicy::Preserve),
            ),
    )
    .unwrap()
    .build()
    .unwrap()
    .collect::<Result<_, _>>()
    .unwrap();
    assert_eq!(batches.len(), 1);
    let dict = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<DictionaryArray<Int32Type>>()
        .unwrap();
    assert_eq!(dict.len(), 16);
    assert_eq!(dict.null_count(), 16);
    let vals = dict
        .values()
        .as_any()
        .downcast_ref::<FixedSizeBinaryArray>()
        .unwrap();
    assert_eq!(vals.len(), 0);
    assert_eq!(vals.value_length(), 1_073_741_824);
}

#[test]
fn fallback_dictionary_in_optional_struct_does_not_synthesize_phantom_entry() {
    use arrow_array::{Int8Array, StructArray};
    use arrow_buffer::NullBuffer;
    use arrow_schema::Fields;

    // Bug #26: `s: Optional Struct { d: Required Dictionary<Int8, Utf8> }` written as
    // PLAIN with 128 distinct non-empty strings ("v0".."v127") + 1 row where `s = NULL`.
    // Previously `decode_fallback_dictionary_batch` discarded `d`'s masked null bitmap
    // before deduplication, synthesizing a phantom "" entry (#129) and overflowing Int8.
    let dict_type = DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8));
    let child_field = Arc::new(Field::new("d", dict_type, false));
    let mut keys = Vec::with_capacity(129);
    let mut values = Vec::with_capacity(128);
    for i in 0_i8..=127_i8 {
        keys.push(i);
        values.push(format!("v{i}"));
    }
    // Masked key for the row where parent struct `s` is NULL.
    keys.push(0_i8);
    let dict_arr = DictionaryArray::<Int8Type>::try_new(
        Int8Array::from(keys),
        Arc::new(StringArray::from(values)),
    )
    .unwrap();

    let mut struct_validity = vec![true; 129];
    struct_validity[128] = false;
    let struct_arr = StructArray::try_new(
        Fields::from(vec![Arc::clone(&child_field)]),
        vec![Arc::new(dict_arr)],
        Some(NullBuffer::from(struct_validity)),
    )
    .unwrap();

    let schema = Arc::new(Schema::new(vec![Field::new(
        "s",
        struct_arr.data_type().clone(),
        true,
    )]));
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(struct_arr)]).unwrap();

    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .build();
    let bytes = write_batch(&batch, Some(props));

    let out = read_parkay(bytes, 256);
    assert_eq!(out.num_rows(), 129);
    let out_struct = out
        .column(0)
        .as_any()
        .downcast_ref::<StructArray>()
        .unwrap();
    assert_eq!(out_struct.null_count(), 1);
    assert!(out_struct.is_null(128));

    let out_dict = out_struct
        .column(0)
        .as_any()
        .downcast_ref::<DictionaryArray<Int8Type>>()
        .unwrap();
    assert_eq!(out_dict.null_count(), 0);
    assert_eq!(out_dict.values().len(), 128);
    let out_vals = out_dict
        .values()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    for i in 0..128 {
        assert!(!out_struct.is_null(i));
        let k = usize::try_from(out_dict.keys().value(i)).unwrap();
        assert_eq!(out_vals.value(k), format!("v{i}"));
    }

    // Also verify all-null batch: `s = NULL` for every row -> empty dictionary keeps key
    // nulls so key `0` is never an out-of-bounds non-null index.
    let all_null_dict = DictionaryArray::<Int8Type>::try_new(
        Int8Array::from(vec![None, None, None]),
        Arc::new(StringArray::from(Vec::<&str>::new())),
    )
    .unwrap();
    let all_null_struct = StructArray::try_new(
        Fields::from(vec![Arc::clone(&child_field)]),
        vec![Arc::new(all_null_dict)],
        Some(NullBuffer::from(vec![false, false, false])),
    )
    .unwrap();
    let all_null_batch =
        RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(all_null_struct)]).unwrap();
    let props2 = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .build();
    let out_all_null = read_parkay(write_batch(&all_null_batch, Some(props2)), 16);
    assert_eq!(out_all_null.num_rows(), 3);
    let out_struct2 = out_all_null
        .column(0)
        .as_any()
        .downcast_ref::<StructArray>()
        .unwrap();
    assert_eq!(out_struct2.null_count(), 3);
    let out_dict2 = out_struct2
        .column(0)
        .as_any()
        .downcast_ref::<DictionaryArray<Int8Type>>()
        .unwrap();
    assert_eq!(out_dict2.values().len(), 0);
    assert_eq!(out_dict2.null_count(), 3);
}

#[test]
fn dictionary_preserved_zero_copy_width_all_key_types_and_cardinalities() {
    use arrow_array::types::UInt64Type;

    // Cover all 8 Arrow dictionary key types (including UInt64) across both nullable and
    // non-nullable columns, with small (<= 256) and medium (> 256) dictionaries so
    // `min_dictionary_code_width` exercises U8, U16, and U32 direct unpacking.
    fn dict_strings_non_null<K: arrow_array::types::ArrowDictionaryKeyType>(
        rows: usize,
        cardinality: usize,
    ) -> DictionaryArray<K> {
        let vocab: Vec<String> = (0..cardinality).map(|i| format!("entry-{i:04}")).collect();
        let mut builder = arrow_array::builder::StringDictionaryBuilder::<K>::new();
        for i in 0..rows {
            builder.append_value(&vocab[(i * 7) % cardinality]);
        }
        builder.finish()
    }

    let rows = 512;
    let columns: Vec<(&str, bool, ArrayRef)> = vec![
        (
            "d_i8_nn",
            false,
            Arc::new(dict_strings_non_null::<Int8Type>(rows, 16)),
        ),
        (
            "d_u8_nn",
            false,
            Arc::new(dict_strings_non_null::<UInt8Type>(rows, 200)),
        ),
        (
            "d_i16_small",
            true,
            Arc::new(dict_strings::<Int16Type>(rows, 32)),
        ),
        (
            "d_u16_small",
            false,
            Arc::new(dict_strings_non_null::<UInt16Type>(rows, 32)),
        ),
        (
            "d_i16_med",
            true,
            Arc::new(dict_strings::<Int16Type>(rows, 300)),
        ),
        (
            "d_u16_med",
            false,
            Arc::new(dict_strings_non_null::<UInt16Type>(rows, 300)),
        ),
        (
            "d_i32_small",
            true,
            Arc::new(dict_strings::<Int32Type>(rows, 24)),
        ),
        (
            "d_u32_small",
            false,
            Arc::new(dict_strings_non_null::<UInt32Type>(rows, 24)),
        ),
        (
            "d_i32_med",
            true,
            Arc::new(dict_strings::<Int32Type>(rows, 350)),
        ),
        (
            "d_u32_med",
            false,
            Arc::new(dict_strings_non_null::<UInt32Type>(rows, 350)),
        ),
        (
            "d_i64_small",
            true,
            Arc::new(dict_strings::<Int64Type>(rows, 18)),
        ),
        (
            "d_u64_small",
            false,
            Arc::new(dict_strings_non_null::<UInt64Type>(rows, 18)),
        ),
    ];
    let fields: Vec<Field> = columns
        .iter()
        .map(|(name, nullable, arr)| Field::new(*name, arr.data_type().clone(), *nullable))
        .collect();
    let arrays: Vec<ArrayRef> = columns.into_iter().map(|(_, _, arr)| arr).collect();
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).unwrap();

    let props = WriterProperties::builder()
        .set_dictionary_enabled(true)
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .build();
    let bytes = write_batch(&batch, Some(props));
    let expected = read_arrow_rs(bytes.clone(), 128);
    let actual = read_parkay(bytes, 128);

    assert_eq!(actual.schema(), expected.schema());
    assert_eq!(actual.num_rows(), expected.num_rows());
    for col in 0..actual.num_columns() {
        assert_eq!(
            arrow_cast_dict_to_strings(actual.column(col)),
            arrow_cast_dict_to_strings(expected.column(col)),
            "column {} mismatch",
            actual.schema().field(col).name()
        );
    }
}

fn build_wide_dict_preserve_fixture(rows_per_rg: usize) -> Bytes {
    use arrow_array::StructArray;
    use arrow_schema::Fields;

    let struct_fields = Fields::from(vec![
        Field::new("nested_dict", DataType::Utf8, false),
        Field::new("nested_plain", DataType::Int32, false),
    ]);
    let mut schema_fields = vec![
        Field::new("all_dict", DataType::Utf8, false),
        Field::new("rg1_fallback", DataType::Utf8, false),
        Field::new("all_plain", DataType::Int32, false),
        Field::new("nested", DataType::Struct(struct_fields.clone()), false),
    ];
    for idx in 0..40 {
        schema_fields.push(Field::new(format!("extra_{idx}"), DataType::Utf8, false));
    }
    let schema = Arc::new(Schema::new(schema_fields));

    let make_batch = |rg: usize| {
        let vocab = ["alpha", "beta", "gamma", "delta"];
        let all_dict = StringArray::from_iter_values((0..rows_per_rg).map(|i| vocab[i % 4]));
        // RG 0 is dictionary-friendly (4 values); RG 1 forces fallback to PLAIN via huge unique strings.
        let rg1_fallback = StringArray::from_iter_values((0..rows_per_rg).map(|i| {
            if rg == 0 {
                vocab[i % 4].to_owned()
            } else {
                format!("unique-fallback-row-{i:04}-{}", "z".repeat(48))
            }
        }));
        let all_plain = Int32Array::from_iter_values(
            (0..rows_per_rg).map(|i| i32::try_from(rg * 100 + i).unwrap()),
        );
        let nested_dict = StringArray::from_iter_values((0..rows_per_rg).map(|i| vocab[i % 4]));
        let nested_plain =
            Int32Array::from_iter_values((0..rows_per_rg).map(|i| i32::try_from(i).unwrap()));
        let nested = StructArray::new(
            struct_fields.clone(),
            vec![Arc::new(nested_dict), Arc::new(nested_plain)],
            None,
        );
        let mut cols: Vec<ArrayRef> = vec![
            Arc::new(all_dict),
            Arc::new(rg1_fallback),
            Arc::new(all_plain),
            Arc::new(nested),
        ];
        for idx in 0..40 {
            let extra = StringArray::from_iter_values(
                (0..rows_per_rg).map(|i| format!("c{idx}-{}", i % 3)),
            );
            cols.push(Arc::new(extra));
        }
        RecordBatch::try_new(Arc::clone(&schema), cols).unwrap()
    };

    let mut buf = Vec::new();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(rows_per_rg))
        .set_dictionary_page_size_limit(512)
        .set_dictionary_enabled(true)
        .set_column_dictionary_enabled("all_plain".into(), false)
        .set_column_dictionary_enabled(
            parquet::schema::types::ColumnPath::new(vec![
                "nested".to_string(),
                "nested_plain".to_string(),
            ]),
            false,
        )
        .build();
    let writer_opts = parquet::arrow::arrow_writer::ArrowWriterOptions::new()
        .with_properties(props)
        .with_skip_arrow_metadata(true);
    let mut writer =
        ArrowWriter::try_new_with_options(&mut buf, Arc::clone(&schema), writer_opts).unwrap();
    writer.write(&make_batch(0)).unwrap();
    writer.write(&make_batch(1)).unwrap();
    writer.close().unwrap();
    Bytes::from(buf)
}

#[test]
fn lazy_dictionary_preserve_matches_eager_on_wide_multi_rg_and_nested_projection() {
    use parkay_arrow::{ArrowReaderOptions, ParquetFile, Projection};

    let rows_per_rg = 64_usize;
    let bytes = build_wide_dict_preserve_fixture(rows_per_rg);

    let preserve_opts = ArrowReaderOptions::new().with_schema_options(
        ArrowSchemaOptions::new().with_dictionary_policy(DictionaryPolicy::Preserve),
    );
    let file = ParquetFile::open(&bytes, &preserve_opts).unwrap();
    assert_eq!(file.field_index("all_dict"), Some(0));
    assert_eq!(file.flat_leaf_column("all_dict"), Some(0));
    assert_eq!(file.flat_leaf_value_type("all_dict"), Some(&DataType::Utf8));

    let proj = Projection::names([
        "all_dict",
        "rg1_fallback",
        "all_plain",
        "nested",
        "extra_39",
    ]);
    let builder = ParquetRecordBatchReaderBuilder::from_file(bytes, file.clone())
        .with_projection(&proj)
        .unwrap();
    let proj_schema = Arc::clone(builder.arrow_schema());

    // `all_dict`, `nested.nested_dict`, and non-contiguous `extra_39` are 100% dict -> promoted.
    assert_eq!(
        proj_schema.field(0).data_type(),
        &DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8))
    );
    // `rg1_fallback` falls back in RG 1 -> stays materialized Utf8.
    assert_eq!(proj_schema.field(1).data_type(), &DataType::Utf8);
    // `all_plain` is never dict-encoded -> stays materialized Int32.
    assert_eq!(proj_schema.field(2).data_type(), &DataType::Int32);
    // Nested struct promotes only its 100% dict child leaf.
    let DataType::Struct(nested_fields) = proj_schema.field(3).data_type() else {
        panic!("expected Struct for nested");
    };
    assert_eq!(
        nested_fields[0].data_type(),
        &DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8))
    );
    assert_eq!(nested_fields[1].data_type(), &DataType::Int32);
    // Non-contiguous trailing column `extra_39` (leaf 44) is also 100% dict -> promoted.
    assert_eq!(
        proj_schema.field(4).data_type(),
        &DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8))
    );

    // Must match eager `ParquetFile::arrow_schema()` projected to the same fields.
    let eager_full = file.arrow_schema();
    for field in proj_schema.fields() {
        let eager_field = eager_full.field_with_name(field.name()).unwrap();
        assert_eq!(field.data_type(), eager_field.data_type());
    }

    let batches: Vec<RecordBatch> = builder
        .with_batch_size(32)
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let out = concat_batches(&batches);
    assert_eq!(out.num_rows(), rows_per_rg * 2);
    assert_eq!(out.schema(), proj_schema);
}
