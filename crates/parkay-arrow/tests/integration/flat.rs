//! End-to-end flat column tests: comparing `parkay-arrow` `RecordBatch`es against
//! `arrow-rs`'s `ParquetRecordBatchReaderBuilder` across all flat Arrow types, encodings,
//! multi-batch streaming, multi-buffer `Utf8View`, projection, `FileChunkReader`, and
//! sans-I/O `RowGroupDecoder` with `RowSelection`.

use std::sync::Arc;

use crate::support::{concat_batches, read_arrow_rs, read_parkay, write_batch};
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
use parkay::read::column::BinaryLayout;
use parkay::read::metadata::{Opened, open};
use parkay_arrow::{
    ArrowSchemaOptions, ArrowSchemaPlan, FileChunkReader, ParquetRecordBatchReaderBuilder,
    Projection, RowGroupDecoder,
};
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
    let props = WriterProperties::builder()
        .set_dictionary_enabled(dict)
        .set_max_row_group_row_count(Some(60))
        .set_data_page_size_limit(512)
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .set_writer_version(version)
        .build();
    write_batch(batch, Some(props))
}

#[test]
fn flat_all_types_match_arrow_rs_across_batches_and_row_groups() {
    let input = make_flat_batch(150);
    for (dict, version) in [
        (false, WriterVersion::PARQUET_1_0),
        (true, WriterVersion::PARQUET_2_0),
    ] {
        let bytes = write_parquet_multi_rg(&input, dict, version);

        // Read with arrow-rs oracle and parkay-arrow using a small odd batch size to
        // exercise cross-page & multi-RG boundaries.
        let expected = read_arrow_rs(bytes.clone(), 23);
        let actual = read_parkay(bytes, 23);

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

    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_encoding(Encoding::PLAIN)
        .build();
    let bytes = write_batch(&batch, Some(props));

    let out: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(bytes)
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

    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .build();
    let file = write_batch(&batch, Some(props));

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
    raw0[0..4].copy_from_slice(&3_i32.to_le_bytes()); // months
    raw0[4..8].copy_from_slice(&5_i32.to_le_bytes()); // days
    raw0[8..12].copy_from_slice(&250_i32.to_le_bytes()); // millis -> 250_000_000 nanos
    let mut raw_neg = [0_u8; 12];
    raw_neg[0..4].copy_from_slice(&(-2_i32).to_le_bytes()); // months
    raw_neg[4..8].copy_from_slice(&(-3_i32).to_le_bytes()); // days
    raw_neg[8..12].copy_from_slice(&(-250_i32).to_le_bytes()); // millis -> -250_000_000 nanos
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
            &[
                FixedLenByteArray::from(raw0.to_vec()),
                FixedLenByteArray::from(raw_neg.to_vec()),
            ],
            Some(&[1, 0, 1]),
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
    assert_eq!(col.len(), 3);
    assert_eq!(col.value(0), IntervalMonthDayNano::new(3, 5, 250_000_000));
    assert!(col.is_null(1));
    assert_eq!(
        col.value(2),
        IntervalMonthDayNano::new(-2, -3, -250_000_000)
    );
}

fn make_zero_copy_view_batch(rows: usize) -> RecordBatch {
    let plain_utf8: Vec<Option<String>> = (0..rows)
        .map(|i| {
            if i % 11 == 0 {
                None
            } else if i % 7 == 0 {
                Some(format!("short-{i}"))
            } else {
                Some(format!(
                    "zero-copy-plain-utf8-payload-row-{i:05}-padding-for-multi-page"
                ))
            }
        })
        .collect();
    let plain_bin: Vec<Option<Vec<u8>>> = (0..rows)
        .map(|i| {
            if i % 13 == 0 {
                None
            } else if i % 5 == 0 {
                Some(vec![(i & 0xFF) as u8; 8])
            } else {
                let mut buf = vec![(i & 0xFF) as u8; 40 + (i % 24)];
                buf[0] = (i & 0xFF) as u8;
                buf[1] = ((i >> 8) & 0xFF) as u8;
                Some(buf)
            }
        })
        .collect();
    // First 80 rows repeat 4 distinct strings (fits in tiny dictionary -> RLE_DICTIONARY pages);
    // remaining rows are unique >12-byte strings (overflows dictionary -> PLAIN fallback pages).
    let dict_fallback: Vec<Option<String>> = (0..rows)
        .map(|i| {
            if i % 17 == 0 {
                None
            } else if i < 80 {
                Some(format!("dict-entry-repeated-value-slot-{}", i % 4))
            } else {
                Some(format!(
                    "plain-fallback-unique-value-row-{i:05}-exceeds-dict-limit"
                ))
            }
        })
        .collect();

    let schema = Arc::new(Schema::new(vec![
        Field::new("plain_utf8", DataType::Utf8View, true),
        Field::new("plain_bin", DataType::BinaryView, true),
        Field::new("dict_fallback", DataType::Utf8View, true),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringViewArray::from_iter(
                plain_utf8.iter().map(|s| s.as_deref()),
            )),
            Arc::new(BinaryViewArray::from_iter(
                plain_bin.iter().map(|b| b.as_deref()),
            )),
            Arc::new(StringViewArray::from_iter(
                dict_fallback.iter().map(|s| s.as_deref()),
            )),
        ],
    )
    .unwrap()
}

#[test]
fn zero_copy_plain_utf8_and_binary_view_multi_page_and_mixed_dict() {
    use parquet::schema::types::ColumnPath;

    let input = make_zero_copy_view_batch(320);

    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        let props = WriterProperties::builder()
            .set_compression(Compression::ZSTD(ZstdLevel::default()))
            .set_writer_version(version)
            .set_write_batch_size(16)
            .set_data_page_size_limit(512)
            .set_dictionary_page_size_limit(256)
            .set_column_dictionary_enabled(ColumnPath::from("plain_utf8"), false)
            .set_column_encoding(ColumnPath::from("plain_utf8"), Encoding::PLAIN)
            .set_column_dictionary_enabled(ColumnPath::from("plain_bin"), false)
            .set_column_encoding(ColumnPath::from("plain_bin"), Encoding::PLAIN)
            .set_column_dictionary_enabled(ColumnPath::from("dict_fallback"), true)
            .build();
        let bytes = write_batch(&input, Some(props));
        let expected = read_arrow_rs(bytes.clone(), 64);

        // Exercise:
        // - batch_size = 11: 1 page spans 2+ batches
        // - batch_size = 128: straddles dict -> PLAIN fallback boundary in one batch
        // - batch_size = 320: multiple pages (and both dict + PLAIN fallback) in one batch
        for batch_size in [11, 128, 320] {
            let options = parkay_arrow::ArrowReaderOptions::new().with_schema_options(
                ArrowSchemaOptions::new()
                    .with_use_arrow_schema(false)
                    .with_binary_layout(BinaryLayout::View),
            );
            let batches: Vec<RecordBatch> =
                ParquetRecordBatchReaderBuilder::try_new_with_options(bytes.clone(), options)
                    .unwrap()
                    .with_batch_size(batch_size)
                    .build()
                    .unwrap()
                    .collect::<Result<_, _>>()
                    .unwrap();

            assert_ne!(batches.len(), 0);
            for batch in &batches {
                for col_idx in 0..batch.num_columns() {
                    batch.column(col_idx).to_data().validate_full().unwrap();
                }
                let s_view = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<StringViewArray>()
                    .unwrap();
                assert!(
                    !s_view.data_buffers().is_empty(),
                    "expected non-empty StringViewArray data_buffers (version={version:?}, batch_size={batch_size})"
                );
                let b_view = batch
                    .column(1)
                    .as_any()
                    .downcast_ref::<BinaryViewArray>()
                    .unwrap();
                assert!(
                    !b_view.data_buffers().is_empty(),
                    "expected non-empty BinaryViewArray data_buffers (version={version:?}, batch_size={batch_size})"
                );
                let d_view = batch
                    .column(2)
                    .as_any()
                    .downcast_ref::<StringViewArray>()
                    .unwrap();
                assert!(
                    !d_view.data_buffers().is_empty(),
                    "expected non-empty dict_fallback StringViewArray data_buffers (version={version:?}, batch_size={batch_size})"
                );
            }

            let actual = concat_batches(&batches);
            assert_eq!(actual.num_rows(), expected.num_rows());
            for col in 0..actual.num_columns() {
                assert_eq!(
                    actual.column(col).as_ref(),
                    expected.column(col).as_ref(),
                    "mismatch on column {} (version={version:?}, batch_size={batch_size})",
                    actual.schema().field(col).name()
                );
            }
        }
    }
}

fn write_mismatched_temporal_fixture() -> (Bytes, Arc<Schema>) {
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;

    let parquet_schema = Arc::new(
        parse_message_type(
            "message root {
                OPTIONAL INT64 ts_ms_to_us (TIMESTAMP(MILLIS, true));
                OPTIONAL INT64 ts_ms_to_ns (TIMESTAMP(MILLIS, true));
                OPTIONAL INT64 ts_us_to_ns (TIMESTAMP(MICROS, true));
                OPTIONAL INT64 ts_us_to_ms (TIMESTAMP(MICROS, true));
                OPTIONAL INT64 ts_ns_to_us (TIMESTAMP(NANOS, true));
                OPTIONAL INT64 ts_ns_to_ms (TIMESTAMP(NANOS, true));
                OPTIONAL INT64 ts_ns_to_s  (TIMESTAMP(NANOS, true));
                OPTIONAL INT64 t64_us_to_ns (TIME(MICROS, false));
                OPTIONAL INT64 t64_ns_to_us (TIME(NANOS, false));
                OPTIONAL INT32 t32_ms_to_s  (TIME(MILLIS, false));
            }",
        )
        .unwrap(),
    );
    let utc = Some(Arc::from("UTC"));
    let ts_field = |name, unit| Field::new(name, DataType::Timestamp(unit, utc.clone()), true);
    let arrow_schema = Arc::new(Schema::new(vec![
        ts_field("ts_ms_to_us", TimeUnit::Microsecond),
        ts_field("ts_ms_to_ns", TimeUnit::Nanosecond),
        ts_field("ts_us_to_ns", TimeUnit::Nanosecond),
        ts_field("ts_us_to_ms", TimeUnit::Millisecond),
        ts_field("ts_ns_to_us", TimeUnit::Microsecond),
        ts_field("ts_ns_to_ms", TimeUnit::Millisecond),
        ts_field("ts_ns_to_s", TimeUnit::Second),
        Field::new("t64_us_to_ns", DataType::Time64(TimeUnit::Nanosecond), true),
        Field::new(
            "t64_ns_to_us",
            DataType::Time64(TimeUnit::Microsecond),
            true,
        ),
        Field::new("t32_ms_to_s", DataType::Time32(TimeUnit::Second), true),
    ]));
    let props = Arc::new(
        WriterProperties::builder()
            .set_key_value_metadata(Some(vec![crate::support::encode_arrow_schema_kv(
                &arrow_schema,
            )]))
            .build(),
    );
    let def_levels = [1_i16, 0, 1];
    let mut file = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut file, parquet_schema, props).unwrap();
    {
        let mut rg = writer.next_row_group().unwrap();
        let i64_cols: [[i64; 2]; 9] = [
            [1_500, -2_500],
            [1_500, -2_500],
            [4_200_000, -7_000],
            [4_200_500, -1],
            [9_000_500, -1],
            [9_000_500_000, -1],
            [9_000_500_000, -1],
            [12_345, 67_890],
            [12_345_678, 98_765_432],
        ];
        for vals in i64_cols {
            let mut col = rg.next_column().unwrap().unwrap();
            col.typed::<parquet::data_type::Int64Type>()
                .write_batch(&vals, Some(&def_levels), None)
                .unwrap();
            col.close().unwrap();
        }
        let mut col = rg.next_column().unwrap().unwrap();
        col.typed::<parquet::data_type::Int32Type>()
            .write_batch(&[45_678, 120_000], Some(&def_levels), None)
            .unwrap();
        col.close().unwrap();
        rg.close().unwrap();
    }
    writer.close().unwrap();
    (Bytes::from(file), arrow_schema)
}

#[test]
fn mismatched_temporal_units_scale_up_and_down_and_filter_safely() {
    use arrow_array::Time32SecondArray;
    use parkay_arrow::{ColumnFilter, FilterPredicate, FilterValue, RowFilter};

    let (bytes, arrow_schema) = write_mismatched_temporal_fixture();
    let actual = read_parkay(bytes.clone(), 2);
    assert_eq!(actual.schema(), arrow_schema);
    assert_eq!(actual.num_rows(), 3);

    macro_rules! check_col {
        ($idx:expr, $arr:ty, $v0:expr, $v2:expr) => {{
            let c = actual.column($idx).as_any().downcast_ref::<$arr>().unwrap();
            assert_eq!(c.value(0), $v0);
            assert!(c.is_null(1));
            assert_eq!(c.value(2), $v2);
        }};
    }
    check_col!(0, TimestampMicrosecondArray, 1_500_000, -2_500_000);
    check_col!(1, TimestampNanosecondArray, 1_500_000_000, -2_500_000_000);
    check_col!(2, TimestampNanosecondArray, 4_200_000_000, -7_000_000);
    check_col!(3, TimestampMillisecondArray, 4_200, -1);
    check_col!(4, TimestampMicrosecondArray, 9_000, -1);
    check_col!(5, TimestampMillisecondArray, 9_000, -1);
    check_col!(6, TimestampSecondArray, 9, -1);
    check_col!(7, Time64NanosecondArray, 12_345_000, 67_890_000);
    check_col!(8, Time64MicrosecondArray, 12_345, 98_765);
    check_col!(9, Time32SecondArray, 45, 120);

    // Filtering on a scaled timestamp column must safely fall back to Parquet-level Stage 4
    // (raw Parquet millis = 1_500, NOT Arrow micros = 1_500_000).
    let filter = RowFilter::new(vec![ColumnFilter::new(
        "ts_ms_to_us",
        FilterPredicate::Eq(FilterValue::Int64(1_500)),
    )]);
    let filtered: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(bytes)
        .unwrap()
        .with_filter(&filter)
        .unwrap()
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let out = concat_batches(&filtered);
    assert_eq!(out.num_rows(), 1);
    let out_c0 = out
        .column(0)
        .as_any()
        .downcast_ref::<TimestampMicrosecondArray>()
        .unwrap();
    assert_eq!(out_c0.value(0), 1_500_000);
}

fn write_narrow_decimal256_fixture(
    parquet_schema: Arc<parquet::schema::types::Type>,
    arrow_schema: &Schema,
) -> Bytes {
    use parquet::data_type::{ByteArray, FixedLenByteArray};
    use parquet::file::writer::SerializedFileWriter;

    let props = Arc::new(
        WriterProperties::builder()
            .set_key_value_metadata(Some(vec![crate::support::encode_arrow_schema_kv(
                arrow_schema,
            )]))
            .build(),
    );
    let defs = [1_i16, 0, 1, 1];
    let mut file = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut file, parquet_schema, props).unwrap();
    {
        let mut rg = writer.next_row_group().unwrap();
        let mut c0 = rg.next_column().unwrap().unwrap();
        c0.typed::<parquet::data_type::Int32Type>()
            .write_batch(&[-12_345, 0, 99_999], Some(&defs), None)
            .unwrap();
        c0.close().unwrap();

        let mut c1 = rg.next_column().unwrap().unwrap();
        c1.typed::<parquet::data_type::Int64Type>()
            .write_batch(&[-9_876_543_210, 0, 1_234_567_890], Some(&defs), None)
            .unwrap();
        c1.close().unwrap();

        let mut c2 = rg.next_column().unwrap().unwrap();
        c2.typed::<parquet::data_type::FixedLenByteArrayType>()
            .write_batch(
                &[
                    FixedLenByteArray::from((-42_000_i64).to_be_bytes().to_vec()),
                    FixedLenByteArray::from(0_i64.to_be_bytes().to_vec()),
                    FixedLenByteArray::from(77_777_i64.to_be_bytes().to_vec()),
                ],
                Some(&defs),
                None,
            )
            .unwrap();
        c2.close().unwrap();

        let mut c3 = rg.next_column().unwrap().unwrap();
        c3.typed::<parquet::data_type::ByteArrayType>()
            .write_batch(
                &[
                    ByteArray::from((-999_999_999_999_i128).to_be_bytes().to_vec()),
                    ByteArray::from(vec![0_u8]),
                    ByteArray::from(123_456_789_012_345_i128.to_be_bytes().to_vec()),
                ],
                Some(&defs),
                None,
            )
            .unwrap();
        c3.close().unwrap();
        rg.close().unwrap();
    }
    writer.close().unwrap();
    Bytes::from(file)
}

#[test]
fn decimal256_narrow_precision_across_int32_int64_flba_and_byte_array() {
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;

    let parquet_schema = Arc::new(
        parse_message_type(
            "message root {
                OPTIONAL INT32 d_i32 (DECIMAL(9, 2));
                OPTIONAL INT64 d_i64 (DECIMAL(18, 4));
                OPTIONAL FIXED_LEN_BYTE_ARRAY (8) d_flba (DECIMAL(18, 3));
                OPTIONAL BYTE_ARRAY d_ba (DECIMAL(20, 5));
            }",
        )
        .unwrap(),
    );
    let arrow_schema = Arc::new(Schema::new(vec![
        Field::new("d_i32", DataType::Decimal256(9, 2), true),
        Field::new("d_i64", DataType::Decimal256(18, 4), true),
        Field::new("d_flba", DataType::Decimal256(18, 3), true),
        Field::new("d_ba", DataType::Decimal256(20, 5), true),
    ]));
    let file = write_narrow_decimal256_fixture(Arc::clone(&parquet_schema), &arrow_schema);
    let actual = read_parkay(file, 2);
    assert_eq!(actual.schema(), arrow_schema);
    assert_eq!(actual.num_rows(), 4);

    let expected_vals: [[i128; 3]; 4] = [
        [-12_345, 0, 99_999],
        [-9_876_543_210, 0, 1_234_567_890],
        [-42_000, 0, 77_777],
        [-999_999_999_999, 0, 123_456_789_012_345],
    ];
    for (col_idx, vals) in expected_vals.iter().enumerate() {
        let arr = actual
            .column(col_idx)
            .as_any()
            .downcast_ref::<Decimal256Array>()
            .unwrap();
        assert_eq!(arr.value(0), i256::from_i128(vals[0]));
        assert!(arr.is_null(1));
        assert_eq!(arr.value(2), i256::from_i128(vals[1]));
        assert_eq!(arr.value(3), i256::from_i128(vals[2]));
    }

    // Scale mismatch must be rejected with IncompatibleSchema.
    let bad_schema = Schema::new(vec![
        Field::new("d_i32", DataType::Decimal256(9, 3), true),
        Field::new("d_i64", DataType::Decimal256(18, 4), true),
        Field::new("d_flba", DataType::Decimal256(18, 3), true),
        Field::new("d_ba", DataType::Decimal256(20, 5), true),
    ]);
    let bad_props = Arc::new(
        WriterProperties::builder()
            .set_key_value_metadata(Some(vec![crate::support::encode_arrow_schema_kv(
                &bad_schema,
            )]))
            .build(),
    );
    let mut bad_file = Vec::new();
    let bad_writer = SerializedFileWriter::new(&mut bad_file, parquet_schema, bad_props).unwrap();
    bad_writer.close().unwrap();
    let err = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(bad_file)).unwrap_err();
    assert!(matches!(
        err,
        parkay_arrow::ArrowError::IncompatibleSchema { .. }
    ));
}

#[test]
fn date64_over_int32_date_matches_arrow_rs() {
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;

    let parquet_schema =
        Arc::new(parse_message_type("message root { OPTIONAL INT32 d (DATE); }").unwrap());
    let arrow_schema = Arc::new(Schema::new(vec![Field::new("d", DataType::Date64, true)]));
    let props = Arc::new(
        WriterProperties::builder()
            .set_key_value_metadata(Some(vec![crate::support::encode_arrow_schema_kv(
                &arrow_schema,
            )]))
            .build(),
    );
    let mut file = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut file, parquet_schema, props).unwrap();
    {
        let mut rg = writer.next_row_group().unwrap();
        let mut col = rg.next_column().unwrap().unwrap();
        col.typed::<parquet::data_type::Int32Type>()
            .write_batch(&[-10, 0, 19_000], Some(&[1, 0, 1, 1]), None)
            .unwrap();
        col.close().unwrap();
        rg.close().unwrap();
    }
    writer.close().unwrap();

    let bytes = Bytes::from(file);
    let expected = read_arrow_rs(bytes.clone(), 2);
    let actual = read_parkay(bytes, 2);
    assert_eq!(actual.schema(), expected.schema());
    assert_eq!(actual.column(0).as_ref(), expected.column(0).as_ref());
    let col = actual
        .column(0)
        .as_any()
        .downcast_ref::<Date64Array>()
        .unwrap();
    assert_eq!(col.value(0), -10 * 86_400_000);
    assert!(col.is_null(1));
    assert_eq!(col.value(2), 0);
    assert_eq!(col.value(3), 19_000 * 86_400_000);
}

#[test]
fn empty_parquet_file_empty_row_group_and_zero_column_projection() {
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;

    // 1. Empty Parquet file (0 row groups).
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Utf8, true),
    ]));
    let empty_batch = RecordBatch::new_empty(Arc::clone(&schema));
    let empty_bytes = write_batch(&empty_batch, None);
    let empty_reader = ParquetRecordBatchReaderBuilder::try_new(empty_bytes)
        .unwrap()
        .build()
        .unwrap();
    assert_eq!(empty_reader.arrow_schema(), &schema);
    let empty_out: Vec<RecordBatch> = empty_reader.collect::<Result<_, _>>().unwrap();
    assert_eq!(empty_out.len(), 0);

    // 2. Parquet file with a 0-row row group followed by a 3-row row group.
    let parquet_schema =
        Arc::new(parse_message_type("message root { REQUIRED INT32 a; }").unwrap());
    let mut file = Vec::new();
    let mut writer = SerializedFileWriter::new(
        &mut file,
        parquet_schema,
        Arc::new(WriterProperties::builder().build()),
    )
    .unwrap();
    {
        let mut rg0 = writer.next_row_group().unwrap();
        let mut col = rg0.next_column().unwrap().unwrap();
        col.typed::<parquet::data_type::Int32Type>()
            .write_batch(&[], None, None)
            .unwrap();
        col.close().unwrap();
        rg0.close().unwrap();
    }
    {
        let mut rg1 = writer.next_row_group().unwrap();
        let mut col = rg1.next_column().unwrap().unwrap();
        col.typed::<parquet::data_type::Int32Type>()
            .write_batch(&[10, 20, 30], None, None)
            .unwrap();
        col.close().unwrap();
        rg1.close().unwrap();
    }
    writer.close().unwrap();

    let rg_bytes = Bytes::from(file);
    let expected = read_arrow_rs(rg_bytes.clone(), 2);
    let actual = read_parkay(rg_bytes, 2);
    assert_eq!(actual.num_rows(), 3);
    assert_eq!(actual.column(0).as_ref(), expected.column(0).as_ref());

    // 3. 0-column projection (`Projection::Columns(vec![])`) preserves row count across batches & RGs.
    let full = make_flat_batch(130);
    let full_bytes = write_parquet_multi_rg(&full, true, WriterVersion::PARQUET_2_0);
    let zero_col_batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(full_bytes)
        .unwrap()
        .with_projection(&Projection::Columns(vec![]))
        .unwrap()
        .with_batch_size(25)
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_ne!(zero_col_batches.len(), 0);
    let total_rows: usize = zero_col_batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(total_rows, 130);
    for b in &zero_col_batches {
        assert_eq!(b.num_columns(), 0);
        assert_eq!(b.schema().fields().len(), 0);
    }
}

#[test]
fn ergonomic_builders_projections_sources_and_validation() {
    use parkay_arrow::{ArrowError, ChunkReader, FileChunkReader};

    let batch = make_flat_batch(50);
    let bytes = write_parquet_multi_rg(&batch, true, WriterVersion::PARQUET_2_0);
    let expected = read_arrow_rs(bytes.clone(), 16);

    // 1. `from_path`, `from_path_with_options`, `FileChunkReader::open`, `TryFrom<File>`.
    let tmp_path = std::env::temp_dir().join(format!(
        "parkay-arrow-from-path-test-{}.parquet",
        std::process::id()
    ));
    std::fs::write(&tmp_path, &bytes).unwrap();

    let from_path_batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::from_path(&tmp_path)
        .unwrap()
        .with_batch_size(16)
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(concat_batches(&from_path_batches), expected);

    let from_path_opts = ParquetRecordBatchReaderBuilder::from_path_with_options(
        &tmp_path,
        parkay_arrow::ArrowReaderOptions::new(),
    )
    .unwrap()
    .with_row_groups([0_u32])
    .build()
    .unwrap();
    let rg0_batches: Vec<RecordBatch> = from_path_opts.collect::<Result<_, _>>().unwrap();
    assert!(rg0_batches.iter().map(RecordBatch::num_rows).sum::<usize>() > 0);

    let fcr_from_file = FileChunkReader::try_from(std::fs::File::open(&tmp_path).unwrap()).unwrap();
    assert_eq!(fcr_from_file.len(), bytes.len() as u64);
    drop(std::fs::remove_file(&tmp_path));

    // 2. `batch_size == 0` returns `ArrowError::InvalidBatchSize`.
    let zero_err = ParquetRecordBatchReaderBuilder::try_new(bytes)
        .unwrap()
        .with_batch_size(0)
        .build()
        .unwrap_err();
    assert!(
        matches!(zero_err, ArrowError::InvalidBatchSize { batch_size: 0 }),
        "expected InvalidBatchSize(0), got {zero_err}"
    );
}

#[test]
fn ergonomic_projections_sources_and_filter_conversions() {
    use parkay::read::pruning::Value;
    use parkay_arrow::{ChunkDataSource, ColumnFilter, FilterValue, RowFilter, RowGroupDecoder};

    let batch = make_flat_batch(50);
    let bytes = write_parquet_multi_rg(&batch, true, WriterVersion::PARQUET_2_0);

    // 1. `Projection::names`, `Projection::columns`, `Projection::leaves`.
    let p_names = Projection::names(["i32", "utf8"]);
    let p_cols = Projection::columns([1, 2]);
    let p_leaves = Projection::leaves([0_u32, 1]);
    assert_eq!(
        p_names,
        Projection::Names(vec!["i32".into(), "utf8".into()])
    );
    assert_eq!(p_cols, Projection::Columns(vec![1, 2]));
    assert_eq!(p_leaves, Projection::Leaves(vec![0, 1]));

    let proj_reader = ParquetRecordBatchReaderBuilder::try_new(bytes.clone())
        .unwrap()
        .with_projection(&p_names)
        .unwrap()
        .build()
        .unwrap();
    assert_eq!(proj_reader.arrow_schema().fields().len(), 2);
    assert_eq!(proj_reader.arrow_schema().field(0).name(), "i32");
    assert_eq!(proj_reader.arrow_schema().field(1).name(), "utf8");

    // 4. `ChunkDataSource` for `Bytes` (with zero-copy `chunk_bytes_owned_at`) and `Arc<[u8]>`.
    let owned_slice = bytes.chunk_bytes_owned_at(0, 0, 4).unwrap();
    assert_eq!(owned_slice.as_ref(), b"PAR1");
    assert!(
        bytes
            .chunk_bytes_owned_at(0, bytes.len() as u64, 1)
            .is_none()
    );

    let builder = ParquetRecordBatchReaderBuilder::try_new(bytes.clone()).unwrap();
    let mut decoder = RowGroupDecoder::try_new(
        Arc::new(builder.plan().clone()),
        Arc::new(builder.parquet_schema().clone()),
        builder.metadata(),
        0,
        &Limits::new(),
    )
    .unwrap();
    let batch_from_bytes = decoder.next_batch(&bytes, 16).unwrap().unwrap();
    assert!(batch_from_bytes.num_rows() > 0);

    let arc_bytes: Arc<[u8]> = Arc::from(bytes.as_ref());
    let mut decoder2 = RowGroupDecoder::try_new(
        Arc::new(builder.plan().clone()),
        Arc::new(builder.parquet_schema().clone()),
        builder.metadata(),
        0,
        &Limits::new(),
    )
    .unwrap();
    let batch_from_arc = decoder2.next_batch(&arc_bytes, 16).unwrap().unwrap();
    assert_eq!(batch_from_bytes, batch_from_arc);

    // 5. Integer `From` impls on `FilterValue` and `parkay::read::pruning::Value`, and `RowFilter` traits.
    assert_eq!(FilterValue::from(-5_i8), FilterValue::Int32(-5));
    assert_eq!(FilterValue::from(-500_i16), FilterValue::Int32(-500));
    assert_eq!(FilterValue::from(200_u8), FilterValue::Int32(200));
    assert_eq!(FilterValue::from(60_000_u16), FilterValue::Int32(60_000));
    assert_eq!(
        FilterValue::from(u32::MAX),
        FilterValue::Int32(u32::MAX.cast_signed())
    );
    assert_eq!(
        FilterValue::from(u64::MAX),
        FilterValue::Int64(u64::MAX.cast_signed())
    );

    assert_eq!(Value::from(-5_i8), Value::Int32(-5));
    assert_eq!(Value::from(-500_i16), Value::Int32(-500));
    assert_eq!(Value::from(200_u8), Value::Int32(200));
    assert_eq!(Value::from(60_000_u16), Value::Int32(60_000));
    assert_eq!(Value::from(u32::MAX), Value::Int32(u32::MAX.cast_signed()));
    assert_eq!(Value::from(u64::MAX), Value::Int64(u64::MAX.cast_signed()));

    let mut rf: RowFilter = ColumnFilter::eq("i32", 1_i8).into();
    rf.extend([ColumnFilter::lt("i32", 10_u8)]);
    assert_eq!(rf.predicates().len(), 2);
    let rf2: RowFilter = [ColumnFilter::gt("i32", 0_u16)].into_iter().collect();
    assert_eq!(rf2.predicates().len(), 1);

    // 6. `Schema::columns()` and `Schema::column_by_path()` on opened metadata.
    let ps = builder.parquet_schema();
    assert_eq!(ps.columns().len(), ps.column_count() as usize);
    assert!(ps.column_by_path(&["i32"]).is_some());
    assert!(ps.column_by_path(&["does_not_exist"]).is_none());
}

#[test]
fn flba_1gib_8192_rows_returns_err_instead_of_oom() {
    use parquet::column::writer::ColumnWriter;
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;

    // Bug #5b: a tiny (~300-byte) all-null Parquet file declaring FIXED_LEN_BYTE_ARRAY(1 GiB)
    // with 8192 rows (or 1 row) previously computed 8 TiB (or 1 GiB) upfront in
    // `LeafBuffers::allocate_with_scratch` and OOM-aborted before reading page 0.
    for row_count in [8192_usize, 1_usize] {
        let schema = Arc::new(
            parse_message_type("message root { OPTIONAL FIXED_LEN_BYTE_ARRAY (1073741824) big; }")
                .unwrap(),
        );
        let props = Arc::new(
            WriterProperties::builder()
                .set_dictionary_enabled(false)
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
            let def_levels = vec![0_i16; row_count];
            w.write_batch(&[], Some(&def_levels), None).unwrap();
            col.close().unwrap();
        }
        rg.close().unwrap();
        writer.close().unwrap();
        assert!(file.len() < 1024, "fixture should be tiny (~300 bytes)");

        let reader = ParquetRecordBatchReaderBuilder::try_new_with_options(
            Bytes::from(file),
            parkay_arrow::ArrowReaderOptions::new()
                .with_limits(Limits::new().with_page_size_max(1024 * 1024)),
        )
        .unwrap()
        .with_batch_size(row_count)
        .build()
        .unwrap();
        let res: Result<Vec<RecordBatch>, _> = reader.collect();
        assert!(
            res.is_err(),
            "expected Err for FLBA(1 GiB) with {row_count} rows, got Ok"
        );
    }
}

#[test]
fn flba_progressive_chunking_decodes_wide_batch_accurately() {
    use parquet::column::writer::ColumnWriter;
    use parquet::data_type::FixedLenByteArray;
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;

    // 150 rows * 128 KiB = 19.2 MiB > 16 MiB FIXED_INIT_BYTES_MAX, exercising progressive
    // fixed-width buffer growth inside `LeafBuffers::read_window`.
    let width = 128 * 1024_usize;
    let rows = 150_usize;
    let schema = Arc::new(
        parse_message_type(&format!(
            "message root {{ OPTIONAL FIXED_LEN_BYTE_ARRAY ({width}) blob; }}"
        ))
        .unwrap(),
    );
    let props = Arc::new(
        WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_compression(Compression::ZSTD(ZstdLevel::default()))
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
        let mut def_levels = Vec::with_capacity(rows);
        let mut values = Vec::new();
        for i in 0..rows {
            if i % 10 == 0 {
                def_levels.push(0_i16);
            } else {
                def_levels.push(1_i16);
                let mut payload = vec![(i & 0xFF) as u8; width];
                payload[0] = i as u8;
                payload[width - 1] = (i as u8).wrapping_mul(7);
                values.push(FixedLenByteArray::from(payload));
            }
        }
        w.write_batch(&values, Some(&def_levels), None).unwrap();
        col.close().unwrap();
    }
    rg.close().unwrap();
    writer.close().unwrap();

    let batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(file))
        .unwrap()
        .with_batch_size(rows)
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(batches.len(), 1);
    let col = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<FixedSizeBinaryArray>()
        .unwrap();
    assert_eq!(col.len(), rows);
    for i in 0..rows {
        if i % 10 == 0 {
            assert!(col.is_null(i));
        } else {
            let v = col.value(i);
            assert_eq!(v.len(), width);
            assert_eq!(v[0], i as u8);
            assert_eq!(v[width / 2], (i & 0xFF) as u8);
            assert_eq!(v[width - 1], (i as u8).wrapping_mul(7));
        }
    }
}

#[test]
fn sync_with_offset_and_limit_unfiltered_and_filtered() {
    use std::sync::atomic::{AtomicU64, Ordering};

    use parkay_arrow::{ChunkReader, ColumnFilter, RowFilter};

    struct CountingBytesReader {
        inner: Bytes,
        reads: Arc<AtomicU64>,
    }

    impl ChunkReader for CountingBytesReader {
        fn len(&self) -> u64 {
            self.inner.len() as u64
        }

        fn get_bytes(
            &self,
            range: std::ops::Range<u64>,
        ) -> Result<Bytes, parkay_arrow::ArrowError> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            self.inner.get_bytes(range)
        }
    }

    // 4 row groups x 50 rows = 200 rows (`id = 0..200`).
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("parity", DataType::Int32, false),
    ]));
    let batches_in: Vec<RecordBatch> = (0..4)
        .map(|rg| {
            let start = rg * 50;
            let ids = Int32Array::from_iter_values(start..start + 50);
            let parity = Int32Array::from_iter_values((start..start + 50).map(|v| v % 2));
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ids), Arc::new(parity)])
                .unwrap()
        })
        .collect();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(50))
        .build();
    let mut buf = Vec::new();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut buf, Arc::clone(&schema), Some(props)).unwrap();
    for b in &batches_in {
        writer.write(b).unwrap();
    }
    writer.close().unwrap();
    let bytes = Bytes::from(buf);

    let read_ids = |offset: usize, limit: Option<usize>, filter: Option<&RowFilter>| -> Vec<i32> {
        let mut builder = ParquetRecordBatchReaderBuilder::try_new(bytes.clone())
            .unwrap()
            .with_batch_size(17)
            .with_offset(offset);
        if let Some(lim) = limit {
            builder = builder.with_limit(lim);
        }
        if let Some(f) = filter {
            builder = builder.with_filter(f).unwrap();
        }
        let mut out = Vec::new();
        for batch in builder.build().unwrap() {
            let batch = batch.unwrap();
            let col = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            out.extend(col.values().iter().copied());
        }
        out
    };

    // Unfiltered: cross-RG offset + limit, offset-only, limit-only, limit=0, offset >= len.
    assert_eq!(read_ids(0, Some(0), None), Vec::<i32>::new());
    assert_eq!(read_ids(0, Some(25), None), (0..25).collect::<Vec<_>>());
    assert_eq!(read_ids(60, Some(75), None), (60..135).collect::<Vec<_>>());
    assert_eq!(read_ids(170, None, None), (170..200).collect::<Vec<_>>());
    assert_eq!(read_ids(200, Some(10), None), Vec::<i32>::new());
    assert_eq!(read_ids(250, None, None), Vec::<i32>::new());

    // Filtered: offset and limit apply post-filter (`parity == 0` -> even ids 0, 2, ..., 198).
    let evens = RowFilter::single(ColumnFilter::eq("parity", 0_i32));
    let expected_evens: Vec<i32> = (0..200).filter(|v| v % 2 == 0).collect();
    assert_eq!(read_ids(0, Some(0), Some(&evens)), Vec::<i32>::new());
    assert_eq!(read_ids(10, Some(30), Some(&evens)), expected_evens[10..40]);
    assert_eq!(read_ids(90, Some(50), Some(&evens)), expected_evens[90..]);
    assert_eq!(read_ids(100, Some(5), Some(&evens)), Vec::<i32>::new());

    // `with_limit(0)` performs zero row-group reads after footer open.
    let reads = Arc::new(AtomicU64::new(0));
    let counting = CountingBytesReader {
        inner: bytes,
        reads: Arc::clone(&reads),
    };
    let builder = ParquetRecordBatchReaderBuilder::try_new(counting)
        .unwrap()
        .with_limit(0);
    reads.store(0, Ordering::Relaxed);
    let empty: Vec<RecordBatch> = builder.build().unwrap().collect::<Result<_, _>>().unwrap();
    assert_eq!(empty.len(), 0);
    assert_eq!(reads.load(Ordering::Relaxed), 0);
}

#[test]
fn delta_utf8_view_all_inline_batch_then_out_of_line_batch() {
    // Regression test for F-01: when Batch 0 of a non-zero-copy `Utf8View` column
    // (`DELTA_BYTE_ARRAY` / `DELTA_LENGTH_BYTE_ARRAY`) contains only inline (`<= 12` B)
    // strings, Batch 1+ must retain a non-zero scratch/data buffer floor instead of
    // passing `&mut []` into `decode_byte_view_slots`, and seamlessly decode subsequent
    // inline and out-of-line batches.
    let batch_size = 512_usize;
    let total_rows = batch_size * 3;
    let values: Vec<Option<String>> = (0..total_rows)
        .map(|i| {
            if i % 17 == 0 {
                return None;
            }
            if i < batch_size {
                // Batch 0: strictly inline (0..=12 UTF-8 bytes), no out-of-line bytes.
                match i % 4 {
                    0 => Some(String::new()),
                    1 => Some(format!("s{i:03}")),
                    2 => Some(format!("héllo-{i:03}")),
                    _ => Some(format!("exact12b_{i:03}")),
                }
            } else if i < batch_size * 2 {
                // Batch 1: still strictly inline, exercising post-inline-batch sizing.
                Some(format!("b1-{i:04}"))
            } else {
                // Batch 2: mixed out-of-line (> 12 B) with shared prefixes and inline strings.
                if i % 5 == 0 {
                    Some(format!("in-{i:04}"))
                } else {
                    Some(format!("prefix/shared/out-of-line-utf8-view-row-{i:06}-é"))
                }
            }
        })
        .collect();

    // Sanity-check test data invariant: Batches 0 & 1 are strictly <= 12 bytes.
    for (idx, val) in values[..batch_size * 2].iter().enumerate() {
        if let Some(s) = val {
            assert!(
                s.len() <= 12,
                "row {idx} unexpectedly exceeds inline limit: {s:?} ({} B)",
                s.len()
            );
        }
    }

    let schema = Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8View, true)]));
    let input = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(StringViewArray::from_iter(
            values.iter().map(|s| s.as_deref()),
        ))],
    )
    .unwrap();

    for encoding in [
        Encoding::DELTA_BYTE_ARRAY,
        Encoding::DELTA_LENGTH_BYTE_ARRAY,
    ] {
        let props = WriterProperties::builder()
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_dictionary_enabled(false)
            .set_encoding(encoding)
            .build();
        let bytes = write_batch(&input, Some(props));
        let expected = read_arrow_rs(bytes.clone(), batch_size);

        let batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(bytes)
            .unwrap()
            .with_batch_size(batch_size)
            .build()
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(
            batches.len(),
            3,
            "expected 3 batches for {encoding:?}, got {}",
            batches.len()
        );
        for (batch_idx, batch) in batches.iter().enumerate() {
            batch.column(0).to_data().validate_full().unwrap();
            let view_col = batch
                .column(0)
                .as_any()
                .downcast_ref::<StringViewArray>()
                .unwrap();
            if batch_idx < 2 {
                assert!(
                    view_col.data_buffers().is_empty(),
                    "batch {batch_idx} ({encoding:?}) should have zero out-of-line data buffers"
                );
            } else {
                assert!(
                    !view_col.data_buffers().is_empty(),
                    "batch {batch_idx} ({encoding:?}) should have out-of-line data buffers"
                );
            }
        }

        let actual = concat_batches(&batches);
        assert_eq!(actual.num_rows(), total_rows);
        assert_eq!(
            actual.column(0).as_ref(),
            input.column(0).as_ref(),
            "round-trip mismatch against input for {encoding:?}"
        );
        assert_eq!(
            actual.column(0).as_ref(),
            expected.column(0).as_ref(),
            "round-trip mismatch against arrow-rs for {encoding:?}"
        );
    }
}
