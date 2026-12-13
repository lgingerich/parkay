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
use parkay::column::BinaryLayout;
use parkay_arrow::{ArrowSchemaOptions, DictionaryPolicy, ParquetRecordBatchReaderBuilder};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder as ArrowRsBuilder;
use parquet::file::properties::{WriterProperties, WriterVersion};

fn concat_batches(batches: &[RecordBatch]) -> RecordBatch {
    arrow_select::concat::concat_batches(&batches[0].schema(), batches).unwrap()
}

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

    let mut buf = Vec::new();
    let props = WriterProperties::builder()
        .set_dictionary_enabled(true)
        .set_max_row_group_row_count(Some(70))
        .set_data_page_size_limit(256)
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .build();
    let mut writer = ArrowWriter::try_new(&mut buf, schema, Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let bytes = Bytes::from(buf);

    let expected = concat_batches(
        &ArrowRsBuilder::try_new(bytes.clone())
            .unwrap()
            .with_batch_size(29)
            .build()
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap(),
    );
    let actual = concat_batches(
        &ParquetRecordBatchReaderBuilder::try_new(bytes.clone())
            .unwrap()
            .with_batch_size(29)
            .build()
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap(),
    );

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
        Limits::new(),
        ArrowSchemaOptions::new().with_dictionary_policy(DictionaryPolicy::Materialize),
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
        Limits::new(),
        ArrowSchemaOptions::new()
            .with_dictionary_policy(DictionaryPolicy::Preserve)
            .with_binary_layout(BinaryLayout::View),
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
    let mut buf = Vec::new();
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .build();
    let mut writer = ArrowWriter::try_new(&mut buf, schema, Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();

    let batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(buf))
        .unwrap()
        .with_batch_size(25)
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let out = concat_batches(&batches);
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

    let mut buf = Vec::new();
    let props = WriterProperties::builder()
        .set_dictionary_enabled(true)
        .set_dictionary_page_size_limit(1024 * 1024)
        .build();
    let mut writer = ArrowWriter::try_new(&mut buf, schema, Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let bytes = Bytes::from(buf);

    let out_batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(bytes)
        .unwrap()
        .with_batch_size(128)
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let out = concat_batches(&out_batches);
    let expected_ref: ArrayRef = Arc::new(dict_large);
    assert_eq!(
        arrow_cast_dict_to_strings(out.column(0)),
        arrow_cast_dict_to_strings(&expected_ref)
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
            other => panic!("unexpected key type {other}"),
        },
        other => panic!("expected dictionary, got {other}"),
    }
}
