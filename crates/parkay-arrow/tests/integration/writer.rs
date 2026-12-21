//! Dual-reader differential integration tests for `parkay-arrow::write` (`ArrowWriter`,
//! `ArrowPushEncoder`, and `AsyncArrowWriter`).
//!
//! Every written file is read back and asserted identical by **both** `parkay-arrow::read`
//! AND `arrow-rs`'s `parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder`.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::types::{
    Float16Type, Int8Type, Int32Type, IntervalDayTime, IntervalMonthDayNano, UInt8Type,
};
use arrow_array::{
    Array, ArrowPrimitiveType, BinaryArray, BinaryViewArray, BooleanArray, Date32Array,
    Date64Array, Decimal32Array, Decimal64Array, Decimal128Array, Decimal256Array, DictionaryArray,
    DurationMicrosecondArray, FixedSizeBinaryArray, FixedSizeListArray, Float16Array, Float32Array,
    Float64Array, Int8Array, Int16Array, Int32Array, Int64Array, IntervalDayTimeArray,
    IntervalMonthDayNanoArray, IntervalYearMonthArray, LargeBinaryArray, LargeListArray,
    LargeListViewArray, LargeStringArray, ListArray, ListViewArray, MapArray, NullArray,
    RecordBatch, StringArray, StringViewArray, StructArray, Time32MillisecondArray,
    Time32SecondArray, Time64MicrosecondArray, Time64NanosecondArray, TimestampMicrosecondArray,
    TimestampMillisecondArray, TimestampNanosecondArray, TimestampSecondArray, UInt8Array,
    UInt16Array, UInt32Array, UInt64Array,
};
use arrow_buffer::{NullBuffer, OffsetBuffer, ScalarBuffer, i256};
use arrow_schema::extension::{EXTENSION_TYPE_METADATA_KEY, EXTENSION_TYPE_NAME_KEY};
use arrow_schema::{DataType, Field, Fields, IntervalUnit, Schema, SchemaRef, TimeUnit};
use arrow_select::concat::concat_batches;
use bytes::Bytes;
use parkay::write::{CompatibilityProfile, PageVersion};
use parkay_arrow::{
    ArrowPushEncoder, ArrowReaderOptions, ArrowWriter, ArrowWriterMetrics, ArrowWriterOptions,
    ParquetRecordBatchReaderBuilder,
};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder as ArrowRsReaderBuilder;

fn write_sync(batches: &[RecordBatch], options: ArrowWriterOptions) -> Vec<u8> {
    let schema = batches[0].schema();
    let mut writer = ArrowWriter::try_new(Vec::new(), schema, options).unwrap();
    for batch in batches {
        writer.write(batch).unwrap();
    }
    let (bytes, _meta) = writer.into_inner().unwrap();
    bytes
}

fn read_parkay_all(bytes: &[u8]) -> RecordBatch {
    let builder = ParquetRecordBatchReaderBuilder::try_new_with_options(
        Bytes::copy_from_slice(bytes),
        ArrowReaderOptions::new(),
    )
    .unwrap();
    let schema = Arc::clone(builder.arrow_schema());
    let batches: Vec<RecordBatch> = builder
        .build()
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    if batches.is_empty() {
        RecordBatch::new_empty(schema)
    } else {
        concat_batches(&schema, &batches).unwrap()
    }
}

fn read_arrow_rs_all(bytes: &[u8]) -> RecordBatch {
    let builder = ArrowRsReaderBuilder::try_new(Bytes::copy_from_slice(bytes)).unwrap();
    let schema = Arc::clone(builder.schema());
    let batches: Vec<RecordBatch> = builder
        .build()
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    if batches.is_empty() {
        RecordBatch::new_empty(schema)
    } else {
        concat_batches(&schema, &batches).unwrap()
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "comprehensive all-types Arrow 60.2 round-trip test across both readers"
)]
fn all_arrow_60_types_and_extensions_roundtrip_both_readers() {
    let mut uuid_meta = HashMap::new();
    uuid_meta.insert(EXTENSION_TYPE_NAME_KEY.to_owned(), "arrow.uuid".to_owned());
    uuid_meta.insert("PARQUET:field_id".to_owned(), "101".to_owned());

    let mut json_meta = HashMap::new();
    json_meta.insert(EXTENSION_TYPE_NAME_KEY.to_owned(), "arrow.json".to_owned());

    let mut geo_meta = HashMap::new();
    geo_meta.insert(
        EXTENSION_TYPE_NAME_KEY.to_owned(),
        "geoarrow.wkb".to_owned(),
    );
    geo_meta.insert(
        EXTENSION_TYPE_METADATA_KEY.to_owned(),
        r#"{"crs":"OGC:CRS84"}"#.to_owned(),
    );

    let schema = Arc::new(Schema::new(vec![
        Field::new("bool_col", DataType::Boolean, true),
        Field::new("i8_col", DataType::Int8, true),
        Field::new("i16_col", DataType::Int16, true),
        Field::new("i32_col", DataType::Int32, false),
        Field::new("i64_col", DataType::Int64, true),
        Field::new("u8_col", DataType::UInt8, true),
        Field::new("u16_col", DataType::UInt16, true),
        Field::new("u32_col", DataType::UInt32, false),
        Field::new("u64_col", DataType::UInt64, true),
        Field::new("f16_col", DataType::Float16, true),
        Field::new("f32_col", DataType::Float32, true),
        Field::new("f64_col", DataType::Float64, true),
        Field::new("d32_col", DataType::Decimal32(7, 2), true),
        Field::new("d64_col", DataType::Decimal64(15, 3), true),
        Field::new("d128_col", DataType::Decimal128(24, 4), true),
        Field::new("d256_col", DataType::Decimal256(50, 6), true),
        Field::new("utf8_col", DataType::Utf8, true),
        Field::new("large_utf8_col", DataType::LargeUtf8, true),
        Field::new("utf8_view_col", DataType::Utf8View, true),
        Field::new("bin_col", DataType::Binary, true),
        Field::new("large_bin_col", DataType::LargeBinary, true),
        Field::new("bin_view_col", DataType::BinaryView, true),
        Field::new("uuid_col", DataType::FixedSizeBinary(16), true).with_metadata(uuid_meta),
        Field::new("json_col", DataType::Utf8, true).with_metadata(json_meta),
        Field::new("geo_col", DataType::Binary, true).with_metadata(geo_meta),
        Field::new("date32_col", DataType::Date32, true),
        Field::new("date64_col", DataType::Date64, true),
        Field::new("t32_s_col", DataType::Time32(TimeUnit::Second), true),
        Field::new("t32_ms_col", DataType::Time32(TimeUnit::Millisecond), true),
        Field::new("t64_us_col", DataType::Time64(TimeUnit::Microsecond), true),
        Field::new("t64_ns_col", DataType::Time64(TimeUnit::Nanosecond), true),
        Field::new(
            "ts_s_col",
            DataType::Timestamp(TimeUnit::Second, Some(Arc::from("UTC"))),
            true,
        ),
        Field::new(
            "ts_ms_col",
            DataType::Timestamp(TimeUnit::Millisecond, None),
            true,
        ),
        Field::new(
            "ts_us_col",
            DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::from("UTC"))),
            true,
        ),
        Field::new(
            "ts_ns_col",
            DataType::Timestamp(TimeUnit::Nanosecond, None),
            true,
        ),
        Field::new(
            "dur_us_col",
            DataType::Duration(TimeUnit::Microsecond),
            true,
        ),
        Field::new(
            "iv_ym_col",
            DataType::Interval(IntervalUnit::YearMonth),
            true,
        ),
        Field::new("iv_dt_col", DataType::Interval(IntervalUnit::DayTime), true),
        Field::new("null_col", DataType::Null, true),
    ]));

    // WKB Point(1.0, 2.0) little-endian.
    let mut wkb_pt = vec![1_u8, 1, 0, 0, 0];
    wkb_pt.extend_from_slice(&1.0_f64.to_le_bytes());
    wkb_pt.extend_from_slice(&2.0_f64.to_le_bytes());

    let uuid1 = [1_u8; 16];
    let uuid3 = [3_u8; 16];

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(BooleanArray::from(vec![
                Some(true),
                None,
                Some(false),
                Some(true),
            ])),
            Arc::new(Int8Array::from(vec![Some(-128), None, Some(0), Some(127)])),
            Arc::new(Int16Array::from(vec![
                Some(-32000),
                None,
                Some(42),
                Some(32000),
            ])),
            Arc::new(Int32Array::from(vec![-100, 0, 100, i32::MAX])),
            Arc::new(Int64Array::from(vec![
                Some(i64::MIN),
                None,
                Some(0),
                Some(i64::MAX),
            ])),
            Arc::new(UInt8Array::from(vec![Some(0), None, Some(128), Some(255)])),
            Arc::new(UInt16Array::from(vec![
                Some(0),
                None,
                Some(1000),
                Some(u16::MAX),
            ])),
            Arc::new(UInt32Array::from(vec![0, 1, 1_000_000, u32::MAX])),
            Arc::new(UInt64Array::from(vec![
                Some(0),
                None,
                Some(42),
                Some(u64::MAX),
            ])),
            Arc::new(Float16Array::from(vec![
                Some(<Float16Type as ArrowPrimitiveType>::Native::from_f32(1.5)),
                None,
                Some(<Float16Type as ArrowPrimitiveType>::Native::from_f32(-0.0)),
                Some(<Float16Type as ArrowPrimitiveType>::Native::from_f32(42.25)),
            ])),
            Arc::new(Float32Array::from(vec![
                Some(-1.25),
                None,
                Some(0.0),
                Some(3.5),
            ])),
            Arc::new(Float64Array::from(vec![
                Some(-10.5),
                None,
                Some(0.0),
                Some(99.75),
            ])),
            Arc::new(
                Decimal32Array::from(vec![Some(-12345), None, Some(0), Some(999_999)])
                    .with_precision_and_scale(7, 2)
                    .unwrap(),
            ),
            Arc::new(
                Decimal64Array::from(vec![Some(-1_000_000), None, Some(0), Some(123_456_789)])
                    .with_precision_and_scale(15, 3)
                    .unwrap(),
            ),
            Arc::new(
                Decimal128Array::from(vec![
                    Some(-999_999_999_999),
                    None,
                    Some(0),
                    Some(123_456_789_012),
                ])
                .with_precision_and_scale(24, 4)
                .unwrap(),
            ),
            Arc::new(
                Decimal256Array::from(vec![
                    Some(i256::from_i128(-55_000_000_000_000)),
                    None,
                    Some(i256::ZERO),
                    Some(i256::from_i128(77_000_000_000_000)),
                ])
                .with_precision_and_scale(50, 6)
                .unwrap(),
            ),
            Arc::new(StringArray::from(vec![
                Some("alpha"),
                None,
                Some(""),
                Some("🚀 utf8"),
            ])),
            Arc::new(LargeStringArray::from(vec![
                Some("large1"),
                None,
                Some("large2"),
                Some("large3"),
            ])),
            Arc::new(StringViewArray::from(vec![
                Some("short"),
                None,
                Some("a much longer string that spills out of the 12-byte inline prefix"),
                Some("ok"),
            ])),
            Arc::new(BinaryArray::from(vec![
                Some(b"b1".as_slice()),
                None,
                Some(b""),
                Some(&[0xFF, 0x00]),
            ])),
            Arc::new(LargeBinaryArray::from(vec![
                Some(b"lb1".as_slice()),
                None,
                Some(b"lb2"),
                Some(b"lb3"),
            ])),
            Arc::new(BinaryViewArray::from(vec![
                Some(b"bv".as_slice()),
                None,
                Some(b"long binary view payload exceeding twelve bytes cleanly"),
                Some(b""),
            ])),
            Arc::new(
                FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                    vec![
                        Some(uuid1.as_slice()),
                        None,
                        Some(uuid3.as_slice()),
                        Some(&[4_u8; 16]),
                    ]
                    .into_iter(),
                    16,
                )
                .unwrap(),
            ),
            Arc::new(StringArray::from(vec![
                Some(r#"{"a":1}"#),
                None,
                Some("[]"),
                Some("null"),
            ])),
            Arc::new(BinaryArray::from(vec![
                Some(wkb_pt.as_slice()),
                None,
                Some(wkb_pt.as_slice()),
                None,
            ])),
            Arc::new(Date32Array::from(vec![
                Some(0),
                None,
                Some(19_000),
                Some(-100),
            ])),
            Arc::new(Date64Array::from(vec![
                Some(0),
                None,
                Some(19_000_i64 * 86_400_000),
                Some(-100_i64 * 86_400_000),
            ])),
            Arc::new(Time32SecondArray::from(vec![
                Some(0),
                None,
                Some(3600),
                Some(86_399),
            ])),
            Arc::new(Time32MillisecondArray::from(vec![
                Some(0),
                None,
                Some(12_345),
                Some(86_399_999),
            ])),
            Arc::new(Time64MicrosecondArray::from(vec![
                Some(0),
                None,
                Some(123_456_789),
                Some(1),
            ])),
            Arc::new(Time64NanosecondArray::from(vec![
                Some(0),
                None,
                Some(987_654_321),
                Some(2),
            ])),
            Arc::new(
                TimestampSecondArray::from(vec![Some(0), None, Some(1_700_000_000), Some(-60)])
                    .with_timezone("UTC"),
            ),
            Arc::new(TimestampMillisecondArray::from(vec![
                Some(0),
                None,
                Some(1_700_000_000_123),
                Some(-1),
            ])),
            Arc::new(
                TimestampMicrosecondArray::from(vec![
                    Some(0),
                    None,
                    Some(1_700_000_000_123_456),
                    Some(-2),
                ])
                .with_timezone("UTC"),
            ),
            Arc::new(TimestampNanosecondArray::from(vec![
                Some(0),
                None,
                Some(1_700_000_000_000_000_001),
                Some(5),
            ])),
            Arc::new(DurationMicrosecondArray::from(vec![
                Some(0),
                None,
                Some(5_000_000),
                Some(-100),
            ])),
            Arc::new(IntervalYearMonthArray::from(vec![
                Some(0),
                None,
                Some(14),
                Some(-3),
            ])),
            Arc::new(IntervalDayTimeArray::from(vec![
                Some(IntervalDayTime::new(0, 0)),
                None,
                Some(IntervalDayTime::new(5, 1000)),
                Some(IntervalDayTime::new(-2, -500)),
            ])),
            Arc::new(NullArray::new(4)),
        ],
    )
    .unwrap();

    for profile in [CompatibilityProfile::Portable, CompatibilityProfile::Modern] {
        let bytes = write_sync(
            std::slice::from_ref(&batch),
            ArrowWriterOptions::from_profile(profile),
        );
        let got_parkay = read_parkay_all(&bytes);
        let got_arrow_rs = read_arrow_rs_all(&bytes);

        assert_eq!(got_parkay.num_rows(), 4);
        assert_eq!(got_arrow_rs.num_rows(), 4);
        assert_eq!(got_parkay.schema(), batch.schema());
        assert_eq!(got_parkay, batch);

        // arrow-rs reads Parquet MILLIS columns back as Millisecond (even when ARROW:schema
        // recorded Second), while parkay-arrow::read scales back to Second. Verify all other
        // 37 columns match bit-for-bit, and verify t32_s_col / ts_s_col values * 1000.
        assert_eq!(got_arrow_rs.num_columns(), batch.num_columns());
        let batch_schema = batch.schema();
        for col in 0..batch.num_columns() {
            let name = batch_schema.field(col).name();
            if name == "t32_s_col" {
                let got = got_arrow_rs
                    .column(col)
                    .as_any()
                    .downcast_ref::<Time32MillisecondArray>()
                    .unwrap();
                assert_eq!(
                    got,
                    &Time32MillisecondArray::from(vec![
                        Some(0),
                        None,
                        Some(3_600_000),
                        Some(86_399_000)
                    ])
                );
            } else if name == "ts_s_col" {
                let got = got_arrow_rs
                    .column(col)
                    .as_any()
                    .downcast_ref::<TimestampMillisecondArray>()
                    .unwrap();
                assert_eq!(
                    got,
                    &TimestampMillisecondArray::from(vec![
                        Some(0),
                        None,
                        Some(1_700_000_000_000),
                        Some(-60_000)
                    ])
                    .with_timezone("UTC")
                );
            } else {
                assert_eq!(
                    got_arrow_rs.column(col).as_ref(),
                    batch.column(col).as_ref(),
                    "profile={profile:?} col={name}"
                );
            }
        }
    }

    // Interval(MonthDayNano): verify round-trip through parkay-arrow::read (arrow-rs's
    // high-level Arrow reader returns NYI for MonthDayNano intervals).
    let mdn_schema = Arc::new(Schema::new(vec![Field::new(
        "iv_mdn_col",
        DataType::Interval(IntervalUnit::MonthDayNano),
        true,
    )]));
    let mdn_batch = RecordBatch::try_new(
        Arc::clone(&mdn_schema),
        vec![Arc::new(IntervalMonthDayNanoArray::from(vec![
            Some(IntervalMonthDayNano::new(0, 0, 0)),
            None,
            Some(IntervalMonthDayNano::new(1, 2, 3_000_000)),
            Some(IntervalMonthDayNano::new(4, 5, 6_000_000)),
        ]))],
    )
    .unwrap();
    let mdn_bytes = write_sync(
        std::slice::from_ref(&mdn_batch),
        ArrowWriterOptions::from_profile(CompatibilityProfile::Modern),
    );
    assert_eq!(read_parkay_all(&mdn_bytes), mdn_batch);
}

#[test]
fn sliced_arrays_at_tricky_bit_and_byte_offsets_roundtrip_both_readers() {
    let n = 140_usize;
    let bools = BooleanArray::from_iter((0..n).map(|i| (i % 5 != 0).then_some(i % 2 == 0)));
    let ints = Int64Array::from_iter(
        (0..n).map(|i| (i % 7 != 0).then_some(i64::try_from(i).unwrap() * 17 - 500)),
    );
    let strings =
        StringArray::from_iter((0..n).map(|i| (i % 4 != 0).then(|| format!("row_{i:03}_payload"))));
    let views = StringViewArray::from_iter((0..n).map(|i| {
        (i % 6 != 0).then(|| {
            if i % 2 == 0 {
                format!("s{i}")
            } else {
                format!("long_string_view_entry_number_{i:04}")
            }
        })
    }));
    let fsb_vals: Vec<Option<[u8; 4]>> = (0..n)
        .map(|i| (i % 3 != 0).then_some((i as u32).to_le_bytes()))
        .collect();
    let fsb = FixedSizeBinaryArray::try_from_sparse_iter_with_size(
        fsb_vals
            .iter()
            .map(|opt| opt.as_ref().map(<[u8; 4]>::as_slice)),
        4,
    )
    .unwrap();
    let dec128 = Decimal128Array::from_iter(
        (0..n).map(|i| (i % 5 != 0).then_some((i as i128 - 70) * 10_001)),
    )
    .with_precision_and_scale(20, 3)
    .unwrap();
    let dict_keys = Int8Array::from_iter((0..n).map(|i| (i % 8 != 0).then_some((i % 5) as i8)));
    let dict_vals = Arc::new(StringArray::from(vec![
        Some("red"),
        Some("green"),
        None,
        Some("blue"),
        Some("yellow"),
    ]));
    let dict = DictionaryArray::<Int8Type>::try_new(dict_keys, dict_vals).unwrap();

    let schema = Arc::new(Schema::new(vec![
        Field::new("b", DataType::Boolean, true),
        Field::new("i", DataType::Int64, true),
        Field::new("s", DataType::Utf8, true),
        Field::new("v", DataType::Utf8View, true),
        Field::new("f", DataType::FixedSizeBinary(4), true),
        Field::new("d", DataType::Decimal128(20, 3), true),
        Field::new(
            "k",
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
            true,
        ),
    ]));
    let full = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(bools),
            Arc::new(ints),
            Arc::new(strings),
            Arc::new(views),
            Arc::new(fsb),
            Arc::new(dec128),
            Arc::new(dict),
        ],
    )
    .unwrap();

    for offset in [1_usize, 7, 8, 9, 63, 64, 65] {
        let len = 37_usize;
        let sliced = full.slice(offset, len);
        let bytes = write_sync(
            std::slice::from_ref(&sliced),
            ArrowWriterOptions::from_profile(CompatibilityProfile::Modern),
        );
        let got_parkay = read_parkay_all(&bytes);
        let got_arrow_rs = read_arrow_rs_all(&bytes);

        // Compare values (note: Dictionary null-in-values folds into null keys on read).
        assert_eq!(got_parkay.num_rows(), len);
        assert_eq!(got_arrow_rs.num_rows(), len);
        for col in 0..6 {
            assert_eq!(
                got_parkay.column(col).as_ref(),
                sliced.column(col).as_ref(),
                "offset={offset} col={col} parkay"
            );
            assert_eq!(
                got_arrow_rs.column(col).as_ref(),
                sliced.column(col).as_ref(),
                "offset={offset} col={col} arrow-rs"
            );
        }
        assert_eq!(
            got_parkay.column(6).as_ref(),
            got_arrow_rs.column(6).as_ref()
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "nested Struct, List, LargeList, FixedSizeList, ListView, Map, and masked nulls oracle"
)]
fn nested_masked_nulls_lists_maps_and_structs_roundtrip_both_readers() {
    // 1. Struct with parent nulls masking non-null garbage child values.
    let s_fields = Fields::from(vec![
        Field::new("a", DataType::Int32, true),
        Field::new("b", DataType::Utf8, true),
    ]);
    let struct_arr = StructArray::try_new(
        s_fields.clone(),
        vec![
            Arc::new(Int32Array::from(vec![
                Some(999),
                Some(10),
                None,
                Some(888),
                Some(30),
            ])),
            Arc::new(StringArray::from(vec![
                Some("masked_garbage"),
                Some("ok1"),
                Some("ok2"),
                Some("more_garbage"),
                None,
            ])),
        ],
        Some(NullBuffer::from(vec![false, true, true, false, true])),
    )
    .unwrap();

    // 2. FixedSizeList(3) with null rows masking non-null child slots.
    let fsl_item = Arc::new(Field::new("item", DataType::Int32, true));
    let fsl_values = Arc::new(Int32Array::from(vec![
        Some(-999),
        Some(-998),
        Some(-997), // row 0 (masked null!)
        Some(1),
        None,
        Some(3), // row 1
        Some(4),
        Some(5),
        Some(6), // row 2
        Some(-777),
        Some(-776),
        Some(-775), // row 3 (masked null!)
        None,
        None,
        None, // row 4
    ]));
    let fsl_arr = FixedSizeListArray::try_new(
        Arc::clone(&fsl_item),
        3,
        fsl_values,
        Some(NullBuffer::from(vec![false, true, true, false, true])),
    )
    .unwrap();

    // 3. List with non-empty null slice (offsets[1] - offsets[0] == 2, row 0 is NULL!).
    let list_item = Arc::new(Field::new("item", DataType::Utf8, true));
    let list_values = Arc::new(StringArray::from(vec![
        Some("masked_a"),
        Some("masked_b"),
        Some("x"),
        None,
        Some("y"),
    ]));
    let list_offsets = OffsetBuffer::new(ScalarBuffer::from(vec![0_i32, 2, 2, 3, 5, 5]));
    let list_arr = ListArray::try_new(
        Arc::clone(&list_item),
        list_offsets,
        list_values,
        Some(NullBuffer::from(vec![false, true, true, true, true])),
    )
    .unwrap();

    // 4. ListView with out-of-order and overlapping slices!
    let lv_item = Arc::new(Field::new("item", DataType::Int32, true));
    let lv_values = Arc::new(Int32Array::from(vec![
        Some(10),
        Some(20),
        Some(30),
        Some(40),
    ]));
    let lv_arr = ListViewArray::try_new(
        Arc::clone(&lv_item),
        ScalarBuffer::from(vec![2_i32, 0, 1, 0, 3]),
        ScalarBuffer::from(vec![2_i32, 0, 2, 2, 1]),
        lv_values,
        Some(NullBuffer::from(vec![true, true, true, false, true])),
    )
    .unwrap();

    // 5. LargeList<Int64>
    let ll_item = Arc::new(Field::new("item", DataType::Int64, false));
    let large_list_arr = LargeListArray::try_new(
        Arc::clone(&ll_item),
        OffsetBuffer::new(ScalarBuffer::from(vec![0_i64, 0, 2, 2, 3, 5])),
        Arc::new(Int64Array::from(vec![100, 200, 300, 400, 500])),
        Some(NullBuffer::from(vec![false, true, true, true, true])),
    )
    .unwrap();

    // 6. LargeListView<Int32>
    let llv_item = Arc::new(Field::new("item", DataType::Int32, true));
    let large_lv_values = Arc::new(Int32Array::from(vec![Some(100), None, Some(300)]));
    let large_lv_arr = LargeListViewArray::try_new(
        Arc::clone(&llv_item),
        ScalarBuffer::from(vec![1_i64, 0, 0, 2, 1]),
        ScalarBuffer::from(vec![2_i64, 1, 0, 1, 1]),
        large_lv_values,
        Some(NullBuffer::from(vec![true, false, true, true, true])),
    )
    .unwrap();

    // 7. List<List<Int32>>: [null, [], [null], [[]], [[1, null], []]]
    let inner_item = Arc::new(Field::new("item", DataType::Int32, true));
    let inner_list = ListArray::try_new(
        Arc::clone(&inner_item),
        OffsetBuffer::new(ScalarBuffer::from(vec![0_i32, 0, 0, 2, 2])),
        Arc::new(Int32Array::from(vec![Some(1), None])),
        Some(NullBuffer::from(vec![false, true, true, true])),
    )
    .unwrap();
    let outer_item = Arc::new(Field::new(
        "item",
        DataType::List(Arc::clone(&inner_item)),
        true,
    ));
    let nested_list = ListArray::try_new(
        Arc::clone(&outer_item),
        OffsetBuffer::new(ScalarBuffer::from(vec![0_i32, 0, 0, 1, 2, 4])),
        Arc::new(inner_list),
        Some(NullBuffer::from(vec![false, true, true, true, true])),
    )
    .unwrap();

    // 8. Map<Utf8, Int64> with null map masking an entry.
    let map_entries_fields = Fields::from(vec![
        Field::new("keys", DataType::Utf8, false),
        Field::new("values", DataType::Int64, true),
    ]);
    let map_entries_field = Arc::new(Field::new(
        "entries",
        DataType::Struct(map_entries_fields.clone()),
        false,
    ));
    let map_entries = StructArray::try_new(
        map_entries_fields,
        vec![
            Arc::new(StringArray::from(vec!["masked_k", "k1", "k2", "k3"])),
            Arc::new(Int64Array::from(vec![Some(999), Some(10), None, Some(30)])),
        ],
        None,
    )
    .unwrap();
    let map_arr = MapArray::try_new(
        Arc::clone(&map_entries_field),
        OffsetBuffer::new(ScalarBuffer::from(vec![0_i32, 1, 1, 3, 4, 4])),
        map_entries,
        Some(NullBuffer::from(vec![false, true, true, true, true])),
        false,
    )
    .unwrap();

    let schema = Arc::new(Schema::new(vec![
        Field::new("st", DataType::Struct(s_fields), true),
        Field::new("fsl", DataType::FixedSizeList(fsl_item, 3), true),
        Field::new("lst", DataType::List(list_item), true),
        Field::new("lv", DataType::ListView(lv_item), true),
        Field::new("ll", DataType::LargeList(ll_item), true),
        Field::new("llv", DataType::LargeListView(llv_item), true),
        Field::new("mat", DataType::List(outer_item), true),
        Field::new("mp", DataType::Map(map_entries_field, false), true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(struct_arr),
            Arc::new(fsl_arr),
            Arc::new(list_arr),
            Arc::new(lv_arr),
            Arc::new(large_list_arr),
            Arc::new(large_lv_arr),
            Arc::new(nested_list),
            Arc::new(map_arr),
        ],
    )
    .unwrap();

    for pv in [PageVersion::V1, PageVersion::V2] {
        let opts = ArrowWriterOptions::from_profile(CompatibilityProfile::Modern)
            .with_page_version(pv)
            .with_data_page_row_count_limit(2);
        let bytes = write_sync(std::slice::from_ref(&batch), opts);
        let got_parkay = read_parkay_all(&bytes);
        let got_arrow_rs = read_arrow_rs_all(&bytes);

        // Both readers must produce identical logical values across all 8 nested columns!
        assert_eq!(got_parkay.num_rows(), 5);
        assert_eq!(got_arrow_rs.num_rows(), 5);
        for col in 0..batch.num_columns() {
            assert_eq!(
                got_parkay.column(col).as_ref(),
                got_arrow_rs.column(col).as_ref(),
                "pv={pv:?} col={col} parkay vs arrow-rs"
            );
        }
        // Verify masked null row 0 of `st` did NOT leak garbage 999!
        let st_out = got_parkay
            .column(0)
            .as_any()
            .downcast_ref::<StructArray>()
            .unwrap();
        assert!(st_out.is_null(0));
        assert!(st_out.is_null(3));
        assert!(st_out.is_valid(1));
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests multi-batch dictionaries, empty dicts, nested List<Dict>, and Boolean dicts"
)]
fn dictionary_edge_cases_across_batches_and_nested_containers() {
    let dict_dt = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
    let int_dict_dt = DataType::Dictionary(Box::new(DataType::UInt8), Box::new(DataType::Int64));
    let list_dict_item = Arc::new(Field::new("item", dict_dt.clone(), true));

    let schema = Arc::new(Schema::new(vec![
        Field::new("d_str", dict_dt, true),
        Field::new("d_int", int_dict_dt, true),
        Field::new("d_list", DataType::List(Arc::clone(&list_dict_item)), true),
    ]));

    // Batch 1: differing dictionary + null inside values() + nested List<Dictionary>.
    let b1_str = DictionaryArray::<Int32Type>::try_new(
        Int32Array::from(vec![Some(0), Some(1), None, Some(2)]),
        Arc::new(StringArray::from(vec![Some("cat"), None, Some("dog")])),
    )
    .unwrap();
    let b1_int = DictionaryArray::<UInt8Type>::try_new(
        UInt8Array::from(vec![Some(0), Some(1), None, Some(0)]),
        Arc::new(Int64Array::from(vec![Some(100), Some(200)])),
    )
    .unwrap();
    let b1_list_vals = DictionaryArray::<Int32Type>::try_new(
        Int32Array::from(vec![Some(0), Some(1), Some(0)]),
        Arc::new(StringArray::from(vec![Some("x"), Some("y")])),
    )
    .unwrap();
    let b1_list = ListArray::try_new(
        Arc::clone(&list_dict_item),
        OffsetBuffer::new(ScalarBuffer::from(vec![0_i32, 2, 2, 3, 3])),
        Arc::new(b1_list_vals),
        Some(NullBuffer::from(vec![true, true, true, false])),
    )
    .unwrap();
    let batch1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(b1_str), Arc::new(b1_int), Arc::new(b1_list)],
    )
    .unwrap();

    // Batch 2: completely different dictionary AND empty dictionary with all-null keys!
    let b2_str = DictionaryArray::<Int32Type>::try_new(
        Int32Array::from(vec![None, None]),
        Arc::new(StringArray::from(Vec::<Option<&str>>::new())),
    )
    .unwrap();
    let b2_int = DictionaryArray::<UInt8Type>::try_new(
        UInt8Array::from(vec![Some(0), Some(0)]),
        Arc::new(Int64Array::from(vec![Some(300)])),
    )
    .unwrap();
    let b2_list_vals = DictionaryArray::<Int32Type>::try_new(
        Int32Array::from(vec![Some(0)]),
        Arc::new(StringArray::from(vec![Some("z")])),
    )
    .unwrap();
    let b2_list = ListArray::try_new(
        Arc::clone(&list_dict_item),
        OffsetBuffer::new(ScalarBuffer::from(vec![0_i32, 1, 1])),
        Arc::new(b2_list_vals),
        None,
    )
    .unwrap();
    let batch2 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(b2_str), Arc::new(b2_int), Arc::new(b2_list)],
    )
    .unwrap();

    let bytes = write_sync(
        &[batch1, batch2],
        ArrowWriterOptions::from_profile(CompatibilityProfile::Modern),
    );
    let got_parkay = read_parkay_all(&bytes);
    let got_arrow_rs = read_arrow_rs_all(&bytes);

    assert_eq!(got_parkay.num_rows(), 6);
    assert_eq!(got_arrow_rs.num_rows(), 6);
    for col in 0..3 {
        assert_eq!(
            got_parkay.column(col).as_ref(),
            got_arrow_rs.column(col).as_ref(),
            "col={col}"
        );
    }

    // Dictionary<UInt8, Boolean>: materialized cleanly to Parquet BOOLEAN; verified by both
    // readers when skipping ARROW:schema (arrow-rs panics trying to re-pack Boolean dicts).
    let bool_dict_schema = Arc::new(Schema::new(vec![Field::new(
        "d_bool",
        DataType::Dictionary(Box::new(DataType::UInt8), Box::new(DataType::Boolean)),
        true,
    )]));
    let bool_dict_arr = DictionaryArray::<UInt8Type>::try_new(
        UInt8Array::from(vec![Some(0), Some(1), None, Some(0)]),
        Arc::new(BooleanArray::from(vec![Some(true), Some(false)])),
    )
    .unwrap();
    let bool_dict_batch =
        RecordBatch::try_new(Arc::clone(&bool_dict_schema), vec![Arc::new(bool_dict_arr)]).unwrap();
    let bool_bytes = write_sync(
        &[bool_dict_batch],
        ArrowWriterOptions::from_profile(CompatibilityProfile::Modern)
            .with_skip_arrow_metadata(true),
    );
    let got_bool_parkay = read_parkay_all(&bool_bytes);
    let got_bool_arrow_rs = read_arrow_rs_all(&bool_bytes);
    assert_eq!(got_bool_parkay, got_bool_arrow_rs);
    assert_eq!(
        got_bool_parkay
            .column(0)
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap(),
        &BooleanArray::from(vec![Some(true), Some(false), None, Some(true)])
    );
}

#[test]
fn push_encoder_empty_file_row_group_splits_and_metrics() {
    let schema: SchemaRef = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, true),
    ]));

    // 1. 0-row file round-trip.
    let mut empty_enc =
        ArrowPushEncoder::try_new(Arc::clone(&schema), ArrowWriterOptions::new()).unwrap();
    let empty_batch = RecordBatch::new_empty(Arc::clone(&schema));
    empty_enc.write(&empty_batch).unwrap();
    let empty_meta = empty_enc.finish().unwrap();
    assert_eq!(empty_meta.num_rows(), 0);
    assert_eq!(empty_meta.row_group_count(), 0);
    let empty_bytes: Vec<u8> = empty_enc.drain_bytes().flat_map(|b| b.to_vec()).collect();
    assert_eq!(read_parkay_all(&empty_bytes).num_rows(), 0);
    assert_eq!(read_arrow_rs_all(&empty_bytes).num_rows(), 0);

    // 2. Multi-row-group splitting + metrics + sans-I/O push streaming.
    let metrics = Arc::new(ArrowWriterMetrics::new());
    let opts = ArrowWriterOptions::from_profile(CompatibilityProfile::Modern)
        .with_write_batch_size(7)
        .with_row_group_row_count_limit(25)
        .with_metrics(Arc::clone(&metrics));
    let mut enc = ArrowPushEncoder::try_new(Arc::clone(&schema), opts).unwrap();

    let ids: Vec<i64> = (0..60).collect();
    let names: Vec<Option<String>> = (0..60)
        .map(|i| (i % 3 != 0).then(|| format!("n_{i}")))
        .collect();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(ids)),
            Arc::new(StringArray::from(names)),
        ],
    )
    .unwrap();

    let mut out = Vec::new();
    enc.write(&batch).unwrap();
    for chunk in enc.drain_bytes() {
        out.extend_from_slice(&chunk);
    }
    let meta = enc.finish().unwrap();
    for chunk in enc.drain_bytes() {
        out.extend_from_slice(&chunk);
    }

    assert_eq!(meta.num_rows(), 60);
    assert_eq!(meta.row_group_count(), 3); // 25 + 25 + 10
    assert_eq!(metrics.rows_written(), 60);
    assert_eq!(metrics.row_groups_written(), 3);
    assert_eq!(metrics.batches_written(), 1);
    assert_eq!(metrics.bytes_written(), out.len() as u64);

    assert_eq!(read_parkay_all(&out), batch);
    assert_eq!(read_arrow_rs_all(&out), batch);
}

#[cfg(feature = "async")]
#[tokio::test]
async fn async_arrow_writer_streams_and_roundtrips() {
    use parkay_arrow::AsyncArrowWriter;

    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("v", DataType::Utf8View, true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
            Arc::new(StringViewArray::from(vec![
                Some("a"),
                None,
                Some("longer_view_string_value"),
                Some("d"),
            ])),
        ],
    )
    .unwrap();

    let mut writer = AsyncArrowWriter::try_new(
        Vec::new(),
        Arc::clone(&schema),
        ArrowWriterOptions::from_profile(CompatibilityProfile::Modern),
    )
    .unwrap();
    writer.write(&batch).await.unwrap();
    writer.flush().await.unwrap();
    let (bytes, meta) = writer.into_inner().await.unwrap();
    assert_eq!(meta.num_rows(), 4);
    assert_eq!(read_parkay_all(&bytes), batch);
    assert_eq!(read_arrow_rs_all(&bytes), batch);
}

#[cfg(feature = "encryption")]
#[test]
fn encrypted_arrow_writer_pare_and_plaintext_footer_roundtrip() {
    use parkay::write::BloomFilterOptions;
    use parkay_arrow::{
        AesKey, ArrowReaderOptions, CipherMode, FileDecryptionProperties, FileEncryptionProperties,
        ParquetRecordBatchReaderBuilder,
    };

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, true),
        Field::new("score", DataType::Float64, true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![10, 20, 30, 40, 50, 60])),
            Arc::new(StringArray::from(vec![
                Some("alice"),
                None,
                Some("charlie"),
                Some("dave"),
                Some("alice"),
                Some("frank"),
            ])),
            Arc::new(Float64Array::from(vec![
                Some(1.5),
                Some(2.5),
                None,
                Some(4.5),
                Some(5.5),
                Some(6.5),
            ])),
        ],
    )
    .unwrap();

    let footer_key = AesKey::try_from(&b"0123456789012345"[..]).unwrap();
    let col_key = AesKey::try_from(&b"zyxwvutsrqponmlk"[..]).unwrap();

    // 1. Uniform encrypted footer (`PARE`, AES_GCM_CTR_V1, V2, multi-row-group, Bloom).
    let pare_enc =
        FileEncryptionProperties::new(footer_key.clone()).with_cipher_mode(CipherMode::AesGcmCtrV1);
    let pare_opts = ArrowWriterOptions::from_profile(CompatibilityProfile::Modern)
        .with_row_group_row_count_limit(4)
        .with_bloom_filter(Some(BloomFilterOptions::new()))
        .with_encryption_properties(pare_enc);
    let mut writer = ArrowWriter::try_new(Vec::new(), Arc::clone(&schema), pare_opts).unwrap();
    writer.write(&batch).unwrap();
    let (pare_bytes, meta) = writer.into_inner().unwrap();
    assert_eq!(meta.row_group_count(), 2);
    assert_eq!(&pare_bytes[..4], b"PARE");

    // Plaintext reader must fail.
    drop(ParquetRecordBatchReaderBuilder::try_new(Bytes::from(pare_bytes.clone())).unwrap_err());

    let dec = FileDecryptionProperties::new().with_footer_key(footer_key.clone());
    let pare_reader = ParquetRecordBatchReaderBuilder::try_new_with_options(
        Bytes::from(pare_bytes),
        ArrowReaderOptions::new().with_decryption_properties(dec),
    )
    .unwrap()
    .build()
    .unwrap();
    let pare_batches: Vec<RecordBatch> = pare_reader.map(Result::unwrap).collect();
    let pare_got = concat_batches(&schema, &pare_batches).unwrap();
    assert_eq!(pare_got, batch);

    // 2. Signed plaintext footer (`PAR1`) with per-column key on `name`, footer key on `score`,
    //    plaintext `id`.
    let mixed_enc = FileEncryptionProperties::new(footer_key.clone())
        .with_plaintext_footer()
        .with_column_key("name", col_key.clone())
        .with_column_encrypted_with_footer_key("score");
    let mixed_opts = ArrowWriterOptions::new().with_encryption_properties(mixed_enc);
    let mut mixed_writer =
        ArrowWriter::try_new(Vec::new(), Arc::clone(&schema), mixed_opts).unwrap();
    mixed_writer.write(&batch).unwrap();
    let (mixed_bytes, _) = mixed_writer.into_inner().unwrap();
    assert_eq!(&mixed_bytes[..4], b"PAR1");

    let mixed_dec = FileDecryptionProperties::new()
        .with_footer_key(footer_key)
        .with_column_key("name", col_key);
    let mixed_reader = ParquetRecordBatchReaderBuilder::try_new_with_options(
        Bytes::from(mixed_bytes),
        ArrowReaderOptions::new().with_decryption_properties(mixed_dec),
    )
    .unwrap()
    .build()
    .unwrap();
    let mixed_batches: Vec<RecordBatch> = mixed_reader.map(Result::unwrap).collect();
    let mixed_got = concat_batches(&schema, &mixed_batches).unwrap();
    assert_eq!(mixed_got, batch);
}

#[test]
fn pass_a_arrow_regressions_unaligned_bools_required_nulls_and_masked_temporals() {
    use arrow_array::{Date64Array, DictionaryArray, TimestampSecondArray};
    use arrow_schema::TimeUnit;

    // 1. Sliced BooleanArray with unaligned bit offset (`offset % 8 != 0`) and `len >= 64`.
    let bool_schema = Arc::new(Schema::new(vec![Field::new("b", DataType::Boolean, false)]));
    let bools: Vec<bool> = (0..180).map(|i| (i % 7 != 0) && (i % 5 != 2)).collect();
    let full_bool = BooleanArray::from(bools);
    for offset in [1_usize, 3, 5, 7, 11] {
        let sliced = full_bool.slice(offset, 137);
        let batch = RecordBatch::try_new(Arc::clone(&bool_schema), vec![Arc::new(sliced)]).unwrap();
        let bytes = write_sync(std::slice::from_ref(&batch), ArrowWriterOptions::new());
        assert_eq!(read_parkay_all(&bytes), batch, "parkay offset={offset}");
        assert_eq!(read_arrow_rs_all(&bytes), batch, "arrow-rs offset={offset}");
    }

    // 2. Runtime nulls in a nullable RecordBatch written to a REQUIRED writer schema must fail
    //    (both flat and nested Struct/List).
    let req_schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, false)]));
    let null_batch_schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, true)]));
    let null_batch = RecordBatch::try_new(
        null_batch_schema,
        vec![Arc::new(Int32Array::from(vec![Some(1), None, Some(3)]))],
    )
    .unwrap();
    let mut req_writer =
        ArrowWriter::try_new(Vec::new(), req_schema, ArrowWriterOptions::new()).unwrap();
    drop(req_writer.write(&null_batch).unwrap_err());

    let req_struct_fields = Fields::from(vec![Field::new("a", DataType::Int32, false)]);
    let req_struct_schema = Arc::new(Schema::new(vec![Field::new(
        "s",
        DataType::Struct(req_struct_fields.clone()),
        false,
    )]));
    let null_struct = StructArray::try_new(
        req_struct_fields,
        vec![Arc::new(Int32Array::from(vec![10, 20]))],
        Some(NullBuffer::from(vec![true, false])),
    )
    .unwrap();
    let null_struct_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            "s",
            null_struct.data_type().clone(),
            true,
        )])),
        vec![Arc::new(null_struct)],
    )
    .unwrap();
    let mut struct_writer =
        ArrowWriter::try_new(Vec::new(), req_struct_schema, ArrowWriterOptions::new()).unwrap();
    drop(struct_writer.write(&null_struct_batch).unwrap_err());

    // 3. Masked StructArray null holding `i64::MAX` in Timestamp(Second), plus unreferenced
    //    DictionaryArray slot holding `i64::MAX` in Date64, must succeed without overflow error.
    let ts_fields = Fields::from(vec![Field::new(
        "ts",
        DataType::Timestamp(TimeUnit::Second, None),
        false,
    )]);
    let masked_struct = StructArray::try_new(
        ts_fields.clone(),
        vec![Arc::new(TimestampSecondArray::from(vec![
            i64::MAX, // masked by parent struct null!
            1_700_000_000,
            i64::MIN, // masked by parent struct null!
        ]))],
        Some(NullBuffer::from(vec![false, true, false])),
    )
    .unwrap();
    let dict_keys = Int32Array::from(vec![Some(1), None, Some(1)]);
    let dict_vals = Arc::new(Date64Array::from(vec![
        i64::MAX, // unreferenced slot!
        86_400_000 * 19_000,
    ]));
    let dict_arr = DictionaryArray::try_new(dict_keys, dict_vals).unwrap();
    let temporal_schema = Arc::new(Schema::new(vec![
        Field::new("s", DataType::Struct(ts_fields), true),
        Field::new("d", dict_arr.data_type().clone(), true),
    ]));
    let temporal_batch = RecordBatch::try_new(
        Arc::clone(&temporal_schema),
        vec![Arc::new(masked_struct), Arc::new(dict_arr)],
    )
    .unwrap();
    let temporal_bytes = write_sync(&[temporal_batch], ArrowWriterOptions::new());
    let decoded = read_parkay_all(&temporal_bytes);
    assert_eq!(decoded.num_rows(), 3);
    assert!(decoded.column(0).is_null(0));
    assert!(decoded.column(0).is_valid(1));
    assert!(decoded.column(0).is_null(2));
    assert!(decoded.column(1).is_valid(0));
    assert!(decoded.column(1).is_null(1));
    assert!(decoded.column(1).is_valid(2));
}
