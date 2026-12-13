//! End-to-end flat column tests: comparing `parkay-arrow` `RecordBatch`es against
//! `arrow-rs`'s `ParquetRecordBatchReaderBuilder` across all flat Arrow types, encodings,
//! multi-batch streaming, multi-buffer `Utf8View`, projection, `FileChunkReader`, and
//! sans-I/O `RowGroupDecoder` with `RowSelection`.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, ArrowPrimitiveType, BinaryArray, BinaryViewArray, BooleanArray, Date32Array,
    Date64Array, Decimal32Array, Decimal64Array, Decimal128Array, Decimal256Array,
    DurationMicrosecondArray, FixedSizeBinaryArray, Float16Array, Float32Array, Float64Array,
    Int8Array, Int16Array, Int32Array, Int64Array, IntervalDayTimeArray, IntervalMonthDayNanoArray,
    IntervalYearMonthArray, LargeBinaryArray, LargeStringArray, NullArray, RecordBatch,
    StringArray, StringViewArray, Time32MillisecondArray, Time64MicrosecondArray,
    Time64NanosecondArray, TimestampMicrosecondArray, TimestampMillisecondArray,
    TimestampNanosecondArray, TimestampSecondArray, UInt8Array, UInt16Array, UInt32Array,
    UInt64Array,
};
use arrow_buffer::{IntervalDayTime, IntervalMonthDayNano, i256};
use arrow_schema::{DataType, Field, IntervalUnit, Schema, TimeUnit};
use bytes::Bytes;
use parkay::Limits;
use parkay::column::BinaryLayout;
use parkay::metadata::{Opened, open};
use parkay_arrow::{
    ArrowSchemaOptions, ArrowSchemaPlan, FileChunkReader, ParquetRecordBatchReaderBuilder,
    Projection, RowGroupDecoder,
};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder as ArrowRsBuilder;
use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::file::properties::{WriterProperties, WriterVersion};

fn make_flat_batch(rows: usize) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("b", DataType::Boolean, true),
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
            "ts_s",
            DataType::Timestamp(TimeUnit::Second, Some(Arc::from("UTC"))),
            true,
        ),
        Field::new(
            "ts_ms",
            DataType::Timestamp(TimeUnit::Millisecond, Some(Arc::from("America/Chicago"))),
            true,
        ),
        Field::new(
            "ts_us",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            true,
        ),
        Field::new(
            "ts_ns",
            DataType::Timestamp(TimeUnit::Nanosecond, Some(Arc::from("UTC"))),
            true,
        ),
        Field::new("dur_us", DataType::Duration(TimeUnit::Microsecond), true),
        Field::new("iv_ym", DataType::Interval(IntervalUnit::YearMonth), true),
        Field::new("iv_dt", DataType::Interval(IntervalUnit::DayTime), true),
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
        Field::new("nulls", DataType::Null, true),
    ]));

    let cols = build_flat_columns(rows);
    RecordBatch::try_new(schema, cols).unwrap()
}

fn build_flat_columns(rows: usize) -> Vec<ArrayRef> {
    let rows_u16 = u16::try_from(rows).unwrap();
    let mut cols = numeric_columns(rows_u16);
    cols.extend(temporal_and_decimal_columns(rows_u16));
    cols.extend(binary_and_null_columns(rows_u16));
    assert_eq!(cols.len(), 36);
    cols
}

fn present(i: u16) -> bool {
    !i.is_multiple_of(7)
}

fn numeric_columns(rows: u16) -> Vec<ArrayRef> {
    vec![
        Arc::new(BooleanArray::from_iter(
            (0..rows).map(|i| present(i).then_some(i.is_multiple_of(2))),
        )),
        Arc::new(Int8Array::from_iter(
            (0..rows).map(|i| present(i).then_some((i as i8).wrapping_sub(64))),
        )),
        Arc::new(UInt8Array::from_iter_values((0..rows).map(|i| i as u8))),
        Arc::new(Int16Array::from_iter((0..rows).map(|i| {
            present(i).then_some(i16::try_from(i).unwrap() * 3 - 500)
        }))),
        Arc::new(UInt16Array::from_iter_values((0..rows).map(|i| i * 7))),
        Arc::new(Int32Array::from_iter(
            (0..rows).map(|i| present(i).then_some(i32::from(i) * 100 - 5000)),
        )),
        Arc::new(UInt32Array::from_iter_values(
            (0..rows).map(|i| u32::from(i) * 1000),
        )),
        Arc::new(Int64Array::from_iter(
            (0..rows).map(|i| present(i).then_some(i64::from(i) * 1_000_000 - 123)),
        )),
        Arc::new(UInt64Array::from_iter_values(
            (0..rows).map(|i| u64::from(i) * 1_000_000_007),
        )),
        Arc::new(Float16Array::from_iter((0..rows).map(|i| {
            present(i).then(|| {
                <arrow_array::types::Float16Type as ArrowPrimitiveType>::Native::from_f32(
                    f32::from(i) * 0.25,
                )
            })
        }))),
        Arc::new(Float32Array::from_iter(
            (0..rows).map(|i| present(i).then_some(f32::from(i) * 1.5 - 10.0)),
        )),
        Arc::new(Float64Array::from_iter_values(
            (0..rows).map(|i| f64::from(i) * 0.125),
        )),
    ]
}

fn temporal_and_decimal_columns(rows: u16) -> Vec<ArrayRef> {
    vec![
        Arc::new(Date32Array::from_iter(
            (0..rows).map(|i| present(i).then_some(19_000 + i32::from(i))),
        )),
        Arc::new(Date64Array::from_iter((0..rows).map(|i| {
            present(i).then_some((19_000 + i64::from(i)) * 86_400_000)
        }))),
        Arc::new(Time32MillisecondArray::from_iter(
            (0..rows).map(|i| present(i).then_some(i32::from(i) * 1000)),
        )),
        Arc::new(Time64MicrosecondArray::from_iter(
            (0..rows).map(|i| present(i).then_some(i64::from(i) * 10_000)),
        )),
        Arc::new(Time64NanosecondArray::from_iter(
            (0..rows).map(|i| present(i).then_some(i64::from(i) * 1_000_000)),
        )),
        Arc::new(
            TimestampSecondArray::from_iter(
                (0..rows).map(|i| present(i).then_some(1_700_000_000 + i64::from(i))),
            )
            .with_timezone("UTC"),
        ),
        Arc::new(
            TimestampMillisecondArray::from_iter(
                (0..rows).map(|i| present(i).then_some(1_700_000_000_000 + i64::from(i) * 10)),
            )
            .with_timezone("America/Chicago"),
        ),
        Arc::new(TimestampMicrosecondArray::from_iter((0..rows).map(|i| {
            present(i).then_some(1_700_000_000_000_000 + i64::from(i))
        }))),
        Arc::new(
            TimestampNanosecondArray::from_iter(
                (0..rows).map(|i| present(i).then_some(1_700_000_000_000_000_000 + i64::from(i))),
            )
            .with_timezone("UTC"),
        ),
        Arc::new(DurationMicrosecondArray::from_iter(
            (0..rows).map(|i| present(i).then_some(i64::from(i) * 500 - 1000)),
        )),
        Arc::new(IntervalYearMonthArray::from_iter(
            (0..rows).map(|i| present(i).then_some(i32::from(i))),
        )),
        Arc::new(IntervalDayTimeArray::from_iter((0..rows).map(|i| {
            present(i).then_some(IntervalDayTime::new(i32::from(i), i32::from(i) * 100))
        }))),
        Arc::new(
            Decimal32Array::from_iter(
                (0..rows).map(|i| present(i).then_some(i32::from(i) * 100 - 500)),
            )
            .with_precision_and_scale(9, 2)
            .unwrap(),
        ),
        Arc::new(
            Decimal64Array::from_iter(
                (0..rows).map(|i| present(i).then_some(i64::from(i) * 10_000 - 5000)),
            )
            .with_precision_and_scale(18, 4)
            .unwrap(),
        ),
        Arc::new(
            Decimal128Array::from_iter(
                (0..rows).map(|i| present(i).then_some(i128::from(i) * 1_000_000 - 99)),
            )
            .with_precision_and_scale(38, 6)
            .unwrap(),
        ),
        Arc::new(
            Decimal256Array::from_iter(
                (0..rows).map(|i| present(i).then_some(i256::from_i128(i128::from(i) * 999 - 42))),
            )
            .with_precision_and_scale(50, 10)
            .unwrap(),
        ),
    ]
}

fn binary_and_null_columns(rows: u16) -> Vec<ArrayRef> {
    let strings: Vec<Option<String>> = (0..rows)
        .map(|i| {
            present(i).then(|| match i % 5 {
                0 => String::new(),
                1 => format!("s{i}"),
                2 => format!("exact12_{i:04}"),
                3 => format!("utf8-é-🚀-row-{i}"),
                _ => format!("long-out-of-line-payload-for-view-row-{i:06}"),
            })
        })
        .collect();
    let bins: Vec<Option<Vec<u8>>> = (0..rows)
        .map(|i| present(i).then(|| vec![(i & 0xFF) as u8; usize::from(i % 25) + 1]))
        .collect();

    vec![
        Arc::new(StringArray::from_iter(strings.iter().map(|s| s.as_deref()))),
        Arc::new(LargeStringArray::from_iter(
            strings.iter().map(|s| s.as_deref()),
        )),
        Arc::new(StringViewArray::from_iter(
            strings.iter().map(|s| s.as_deref()),
        )),
        Arc::new(BinaryArray::from_iter(bins.iter().map(|b| b.as_deref()))),
        Arc::new(LargeBinaryArray::from_iter(
            bins.iter().map(|b| b.as_deref()),
        )),
        Arc::new(BinaryViewArray::from_iter(
            bins.iter().map(|b| b.as_deref()),
        )),
        Arc::new(
            FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                (0..rows).map(|i| present(i).then_some([i as u8; 16])),
                16,
            )
            .unwrap(),
        ),
        Arc::new(NullArray::new(usize::from(rows))),
    ]
}

fn write_parquet_multi_rg(batch: &RecordBatch, dict: bool, version: WriterVersion) -> Bytes {
    let mut buf = Vec::new();
    let props = WriterProperties::builder()
        .set_dictionary_enabled(dict)
        .set_max_row_group_row_count(Some(60))
        .set_data_page_size_limit(512)
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .set_writer_version(version)
        .build();
    let mut writer = ArrowWriter::try_new(&mut buf, batch.schema(), Some(props)).unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
    Bytes::from(buf)
}

fn concat_batches(batches: &[RecordBatch]) -> RecordBatch {
    arrow_select::concat::concat_batches(&batches[0].schema(), batches).unwrap()
}

#[test]
fn flat_all_types_match_arrow_rs_across_batches_and_row_groups() {
    let input = make_flat_batch(150);
    for (dict, version) in [
        (false, WriterVersion::PARQUET_1_0),
        (true, WriterVersion::PARQUET_2_0),
    ] {
        let bytes = write_parquet_multi_rg(&input, dict, version);

        // Read with arrow-rs oracle.
        let arrow_batches: Vec<RecordBatch> = ArrowRsBuilder::try_new(bytes.clone())
            .unwrap()
            .with_batch_size(23)
            .build()
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        let expected = concat_batches(&arrow_batches);

        // Read with parkay-arrow using a small odd batch size to exercise cross-page & multi-RG boundaries.
        let parkay_batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(bytes)
            .unwrap()
            .with_batch_size(23)
            .build()
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        let actual = concat_batches(&parkay_batches);

        assert_eq!(actual.schema(), expected.schema());
        assert_eq!(actual.num_rows(), expected.num_rows());
        for col in 0..actual.num_columns() {
            assert_eq!(
                actual.column(col).as_ref(),
                expected.column(col).as_ref(),
                "mismatch on column `{}` (dict={dict}, version={version:?})",
                actual.schema().field(col).name()
            );
        }
    }
}

#[test]
fn flat_projection_row_groups_and_file_chunk_reader() {
    let input = make_flat_batch(130);
    let bytes = write_parquet_multi_rg(&input, true, WriterVersion::PARQUET_2_0);

    // Write to a temp file to exercise `FileChunkReader` positioned reads.
    let tmp = std::env::temp_dir().join(format!(
        "parkay_arrow_flat_test_{}.parquet",
        std::process::id()
    ));
    std::fs::write(&tmp, &bytes).unwrap();
    let file = std::fs::File::open(&tmp).unwrap();
    let reader = FileChunkReader::try_new(file).unwrap();

    let proj = Projection::Names(vec![
        "utf8_view".to_owned(),
        "i16".to_owned(),
        "dec128".to_owned(),
    ]);
    let batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(reader)
        .unwrap()
        .with_projection(&proj)
        .unwrap()
        .with_row_groups(vec![1])
        .with_batch_size(19)
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    drop(std::fs::remove_file(&tmp));

    let actual = concat_batches(&batches);
    // Row group 1 holds rows 60..120 (60 rows).
    assert_eq!(actual.num_rows(), 60);
    assert_eq!(actual.num_columns(), 3);
    assert_eq!(
        actual.column(0).as_ref(),
        input
            .column_by_name("utf8_view")
            .unwrap()
            .slice(60, 60)
            .as_ref()
    );
    assert_eq!(
        actual.column(1).as_ref(),
        input.column_by_name("i16").unwrap().slice(60, 60).as_ref()
    );
    assert_eq!(
        actual.column(2).as_ref(),
        input
            .column_by_name("dec128")
            .unwrap()
            .slice(60, 60)
            .as_ref()
    );
}

#[test]
fn utf8_view_multi_buffer_streaming_over_two_mib() {
    // 300 strings of 10 KiB each (~3 MiB) exceeds the 2 MiB view buffer threshold,
    // exercising zero-copy multi-buffer freezing inside `LeafBuffers::grow`.
    let rows = 300;
    let values: Vec<Option<String>> = (0..rows)
        .map(|i| {
            if i % 10 == 0 {
                None
            } else if i % 3 == 0 {
                Some(format!("tiny{i}"))
            } else {
                Some(format!("{i:06}-{}", "x".repeat(10 * 1024)))
            }
        })
        .collect();
    let schema = Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8View, true)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(StringViewArray::from_iter(
            values.iter().map(|s| s.as_deref()),
        ))],
    )
    .unwrap();

    let mut buf = Vec::new();
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_encoding(Encoding::PLAIN)
        .build();
    let mut writer = ArrowWriter::try_new(&mut buf, schema, Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();

    let out: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(buf))
        .unwrap()
        .with_batch_size(rows)
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(out.len(), 1);
    let view_col = out[0]
        .column(0)
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    assert!(
        view_col.data_buffers().len() >= 2,
        "expected >= 2 frozen data buffers, got {}",
        view_col.data_buffers().len()
    );
    assert_eq!(out[0].column(0).as_ref(), batch.column(0).as_ref());
}

#[test]
fn sans_io_row_group_decoder_with_row_selection() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("label", DataType::Utf8, true),
    ]));
    let rows = 64_usize;
    let ids = Int32Array::from_iter_values(0..i32::try_from(rows).unwrap());
    let labels =
        StringArray::from_iter((0..rows).map(|i| (i % 4 != 0).then(|| format!("row-{i}"))));
    let batch =
        RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ids), Arc::new(labels)]).unwrap();

    let mut file = Vec::new();
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .build();
    let mut writer = ArrowWriter::try_new(&mut file, schema, Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();

    let Opened::File {
        metadata,
        schema: Some(parquet_schema),
    } = open(&file, file.len() as u64, &Limits::new(), None).unwrap()
    else {
        panic!("expected full file");
    };
    let plan = Arc::new(
        ArrowSchemaPlan::try_new(
            &metadata,
            &parquet_schema,
            ArrowSchemaOptions::new().with_binary_layout(BinaryLayout::View),
        )
        .unwrap(),
    );

    // Select only rows where i % 3 == 0 (22 rows).
    let mut mask = vec![0_u8; rows.div_ceil(8)];
    for i in 0..rows {
        if i % 3 == 0 {
            mask[i >> 3] |= 1_u8 << (i & 7);
        }
    }

    let mut decoder =
        RowGroupDecoder::try_new(plan, Arc::new(parquet_schema), &metadata, 0, &Limits::new())
            .unwrap()
            .with_row_selection(mask)
            .unwrap();

    let mut batches = Vec::new();
    let slice: &[u8] = &file;
    while let Some(b) = decoder.next_batch(&slice, 16).unwrap() {
        batches.push(b);
    }
    let out = concat_batches(&batches);
    assert_eq!(out.num_rows(), 22);
    let out_ids = out.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    let out_labels = out
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    for (pos, expected_row) in (0..rows).filter(|i| i % 3 == 0).enumerate() {
        assert_eq!(out_ids.value(pos), i32::try_from(expected_row).unwrap());
        if expected_row % 4 == 0 {
            assert!(out_labels.is_null(pos));
        } else {
            assert_eq!(out_labels.value(pos), format!("row-{expected_row}"));
        }
    }
}

#[test]
fn parquet_interval_flba12_decodes_to_month_day_nano() {
    use parquet::column::writer::ColumnWriter;
    use parquet::data_type::FixedLenByteArray;
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;

    let schema = Arc::new(
        parse_message_type("message root { OPTIONAL FIXED_LEN_BYTE_ARRAY (12) iv (INTERVAL); }")
            .unwrap(),
    );
    let mut raw0 = [0_u8; 12];
    raw0[0..4].copy_from_slice(&3_u32.to_le_bytes()); // months
    raw0[4..8].copy_from_slice(&5_u32.to_le_bytes()); // days
    raw0[8..12].copy_from_slice(&250_u32.to_le_bytes()); // millis -> 250_000_000 nanos
    let mut file = Vec::new();
    let mut writer = SerializedFileWriter::new(
        &mut file,
        schema,
        Arc::new(WriterProperties::builder().build()),
    )
    .unwrap();
    let mut rg = writer.next_row_group().unwrap();
    {
        let mut col = rg.next_column().unwrap().unwrap();
        let ColumnWriter::FixedLenByteArrayColumnWriter(w) = col.untyped() else {
            panic!("expected FLBA writer");
        };
        w.write_batch(
            &[FixedLenByteArray::from(raw0.to_vec())],
            Some(&[1, 0]),
            None,
        )
        .unwrap();
        col.close().unwrap();
    }
    rg.close().unwrap();
    writer.close().unwrap();

    let batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(file))
        .unwrap()
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let col = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<IntervalMonthDayNanoArray>()
        .unwrap();
    assert_eq!(col.len(), 2);
    assert_eq!(col.value(0), IntervalMonthDayNano::new(3, 5, 250_000_000));
    assert!(col.is_null(1));
}
