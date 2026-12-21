//! Differential oracle tests for [`ColumnReader::filter`]:
//!
//! Compares `ColumnReader::filter` bit-for-bit against unfiltered `ColumnReader::read` +
//! row-by-row predicate evaluation across all physical/logical types, all 10 `Predicate`
//! variants (including IEEE 754 `±0.0`, `NaN`, `±inf`, empty `In`, inverted `Between`, and
//! nulls), all encodings (`PLAIN`, `RLE_DICTIONARY` with 0/all/partial-match and
//! dictionary-to-PLAIN fallback, `DELTA_BINARY_PACKED`, `BYTE_STREAM_SPLIT`, `RLE`
//! boolean, `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`, `ALP`), nullable flat &
//! optional-struct columns, V1 & V2 pages, multi-column chained filtering (verifying
//! all-zero pages are skipped without body bytes), `MissingBytes` incremental delivery,
//! `PredicateTypeMismatch`, and `Unsupported::RepeatedFilter`.

use std::cmp::Ordering;
use std::sync::Arc;

use parkay::Limits;
use parkay::index::OffsetIndex;
use parkay::read::column::{
    Chunk, ChunkBytes, Codecs, ColumnOutput, ColumnReader, ReadError, ReadOptions, RowSelectionMut,
    Stopped, Unsupported, ValuesLayout,
};
use parkay::read::pruning::{FloatOrder, Predicate, Value};
use parkay::types::PhysicalType;
use parquet::basic::{Compression, Encoding};
use parquet::data_type::{ByteArray, FixedLenByteArray, Int96};
use parquet::file::properties::{WriterProperties, WriterPropertiesBuilder, WriterVersion};
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;

use super::support::{
    bit_at, chunk_at, chunk_of, encode_synthetic_offset_index, extract_offset_index, open_file,
    parquet_testing_file, poison_skipped_pages, properties, sequence, with_nulls, write_file,
};

fn first_chunk(file: &[u8]) -> Chunk {
    chunk_of(&open_file(file), 0).unwrap()
}

fn nullable_rows<T: Clone>(rows: &[T], seed: u64) -> Vec<Option<T>> {
    with_nulls(rows.to_vec(), 25, seed)
}

// ---------------------------------------------------------------------------
// Unfiltered reader + oracle helpers
// ---------------------------------------------------------------------------

struct UnfilteredColumn {
    row_count: u32,
    values: Vec<u8>,
    offsets: Vec<u8>,
    validity: Option<Vec<u8>>,
}

fn read_unfiltered(file: &[u8], chunk: &Chunk) -> UnfilteredColumn {
    let row_count = u32::try_from(chunk.value_count()).unwrap();
    let layout = chunk.values_layout(ReadOptions::new());
    let mut values = match layout {
        ValuesLayout::Fixed { value_size } => vec![0_u8; row_count as usize * value_size as usize],
        ValuesLayout::Bitmap => vec![0_u8; (row_count as usize).div_ceil(8)],
        ValuesLayout::Variable => vec![0_u8; 4 * 1024 * 1024],
        _ => panic!("unknown layout"),
    };
    let mut offsets = if matches!(layout, ValuesLayout::Variable) {
        vec![0_u8; (row_count as usize + 1) * 4]
    } else {
        Vec::new()
    };
    let mut validity = if chunk.definition_level_max() > 0 {
        Some(vec![0_u8; (row_count as usize).div_ceil(8)])
    } else {
        None
    };

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(chunk, &Limits::new(), ReadOptions::new());
    let mut output = ColumnOutput::new(&mut values);
    if !offsets.is_empty() {
        output = output.with_offsets(&mut offsets);
    }
    if let Some(ref mut v) = validity {
        output = output.with_validity(v);
    }
    let progress = reader
        .read(
            ChunkBytes::new(file, 0),
            &mut codecs,
            &mut output,
            row_count,
        )
        .unwrap();
    assert_eq!(progress.row_count(), row_count);
    assert_eq!(progress.stopped(), Stopped::Done);

    UnfilteredColumn {
        row_count,
        values,
        offsets,
        validity,
    }
}

fn is_row_valid(col: &UnfilteredColumn, row: usize) -> bool {
    col.validity
        .as_ref()
        .is_none_or(|bitmap| bit_at(bitmap, row))
}

fn eval_oracle_mask(
    col: &UnfilteredColumn,
    initial_mask: &[u8],
    predicate: &Predicate<'_>,
    eval_value: impl Fn(&UnfilteredColumn, usize, &Predicate<'_>) -> bool,
) -> (Vec<u8>, u32) {
    let mut out = vec![0_u8; (col.row_count as usize).div_ceil(8)];
    let mut matched = 0_u32;
    for row in 0..col.row_count as usize {
        if !bit_at(initial_mask, row) {
            continue;
        }
        let keep = match predicate {
            Predicate::IsNull => !is_row_valid(col, row),
            Predicate::IsNotNull => is_row_valid(col, row),
            _ => is_row_valid(col, row) && eval_value(col, row, predicate),
        };
        if keep {
            out[row >> 3] |= 1_u8 << (row & 7);
            matched += 1;
        }
    }
    (out, matched)
}

fn assert_filter_matches_oracle(
    file: &[u8],
    chunk: &Chunk,
    col: &UnfilteredColumn,
    predicates: &[Predicate<'_>],
    eval_value: impl Fn(&UnfilteredColumn, usize, &Predicate<'_>) -> bool,
) {
    let row_count = col.row_count;
    let byte_len = (row_count as usize).div_ceil(8);

    // Test both all-ones initial selection and a patterned pre-existing selection (simulating
    // a prior column filter, including an all-zero page in the middle!).
    let mut patterned = vec![0_u8; byte_len];
    for r in 0..row_count as usize {
        // Leave rows 300..600 all zero to exercise mid-chunk all-zero page skipping.
        if !(300..600).contains(&r) && (r % 3 != 1) {
            patterned[r >> 3] |= 1_u8 << (r & 7);
        }
    }
    let mut all_ones = vec![0xFF_u8; byte_len];
    let rem = (row_count as usize) & 7;
    if rem != 0
        && let Some(last) = all_ones.last_mut()
    {
        *last = (1_u8 << rem) - 1;
    }

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();

    for predicate in predicates {
        for initial in [&all_ones, &patterned] {
            let (expected_mask, expected_matched) =
                eval_oracle_mask(col, initial, predicate, &eval_value);

            let mut actual_buf = initial.clone();
            // Set high sentinel bits past `row_count` to verify they are preserved.
            if rem != 0
                && let Some(last) = actual_buf.last_mut()
            {
                *last |= !((1_u8 << rem) - 1);
            }
            let expected_sentinel = actual_buf.last().copied().unwrap_or(0) & !((1_u8 << rem) - 1);

            reader.begin(chunk, &Limits::new(), ReadOptions::new());
            let mut selection = RowSelectionMut::new(&mut actual_buf, row_count).unwrap();
            let progress = reader
                .filter(
                    ChunkBytes::new(file, 0),
                    &mut codecs,
                    predicate,
                    &mut selection,
                )
                .unwrap();

            assert_eq!(progress.rows_consumed(), row_count, "{predicate:?}");
            assert_eq!(progress.rows_matched(), expected_matched, "{predicate:?}");
            assert_eq!(progress.stopped(), None, "{predicate:?}");
            assert_eq!(
                selection.selected_count(),
                expected_matched,
                "{predicate:?}"
            );

            if rem != 0 {
                let actual_sentinel =
                    actual_buf.last().copied().unwrap_or(0) & !((1_u8 << rem) - 1);
                assert_eq!(
                    actual_sentinel, expected_sentinel,
                    "bits past row_count were disturbed for {predicate:?}"
                );
            }

            for r in 0..row_count as usize {
                assert_eq!(
                    bit_at(&actual_buf, r),
                    bit_at(&expected_mask, r),
                    "mismatch at row {r} for {predicate:?}"
                );
            }
        }
    }
}

fn eval_ord_predicate<T: Copy + PartialOrd>(
    val: T,
    predicate: &Predicate<'_>,
    extract: impl Fn(Value<'_>) -> T,
) -> bool {
    match *predicate {
        Predicate::Eq(v) => val == extract(v),
        Predicate::NotEq(v) => val != extract(v),
        Predicate::Lt(v) => val < extract(v),
        Predicate::LtEq(v) => val <= extract(v),
        Predicate::Gt(v) => val > extract(v),
        Predicate::GtEq(v) => val >= extract(v),
        Predicate::Between { low, high } => val >= extract(low) && val <= extract(high),
        Predicate::In(vals) => vals.iter().any(|&v| val == extract(v)),
        Predicate::IsNull | Predicate::IsNotNull => unreachable!(),
        _ => panic!("unknown predicate"),
    }
}

fn eval_bytes_predicate(val: &[u8], predicate: &Predicate<'_>) -> bool {
    fn extract(v: Value<'_>) -> &[u8] {
        match v {
            Value::ByteArray(b) | Value::FixedLenByteArray(b) => b,
            _ => unreachable!(),
        }
    }
    match *predicate {
        Predicate::Eq(v) => val == extract(v),
        Predicate::NotEq(v) => val != extract(v),
        Predicate::Lt(v) => val < extract(v),
        Predicate::LtEq(v) => val <= extract(v),
        Predicate::Gt(v) => val > extract(v),
        Predicate::GtEq(v) => val >= extract(v),
        Predicate::Between { low, high } => val >= extract(low) && val <= extract(high),
        Predicate::In(vals) => vals.iter().any(|&v| val == extract(v)),
        Predicate::IsNull | Predicate::IsNotNull => unreachable!(),
        _ => panic!("unknown predicate"),
    }
}

fn f16_is_nan(bits: u16) -> bool {
    (bits & 0x7C00) == 0x7C00 && (bits & 0x03FF) != 0
}

fn f16_is_zero(bits: u16) -> bool {
    bits.trailing_zeros() >= 15
}

fn f16_partial_cmp(a: u16, b: u16) -> Option<Ordering> {
    if f16_is_nan(a) || f16_is_nan(b) {
        return None;
    }
    if f16_is_zero(a) && f16_is_zero(b) {
        return Some(Ordering::Equal);
    }
    let key = |bits: u16| {
        let mut s = bits.cast_signed();
        s ^= ((s >> 15).cast_unsigned() >> 1).cast_signed();
        s
    };
    Some(key(a).cmp(&key(b)))
}

fn eval_f16_predicate(val: u16, predicate: &Predicate<'_>) -> bool {
    let extract = |v: Value<'_>| match v {
        Value::FixedLenByteArray(b) => u16::from_le_bytes([b[0], b[1]]),
        _ => panic!("expected flba(2)"),
    };
    match *predicate {
        Predicate::Eq(v) => f16_partial_cmp(val, extract(v)) == Some(Ordering::Equal),
        Predicate::NotEq(v) => f16_partial_cmp(val, extract(v)) != Some(Ordering::Equal),
        Predicate::Lt(v) => f16_partial_cmp(val, extract(v)) == Some(Ordering::Less),
        Predicate::LtEq(v) => {
            matches!(
                f16_partial_cmp(val, extract(v)),
                Some(Ordering::Less | Ordering::Equal)
            )
        }
        Predicate::Gt(v) => f16_partial_cmp(val, extract(v)) == Some(Ordering::Greater),
        Predicate::GtEq(v) => {
            matches!(
                f16_partial_cmp(val, extract(v)),
                Some(Ordering::Greater | Ordering::Equal)
            )
        }
        Predicate::Between { low, high } => {
            matches!(
                f16_partial_cmp(val, extract(low)),
                Some(Ordering::Greater | Ordering::Equal)
            ) && matches!(
                f16_partial_cmp(val, extract(high)),
                Some(Ordering::Less | Ordering::Equal)
            )
        }
        Predicate::In(vals) => vals
            .iter()
            .any(|&v| f16_partial_cmp(val, extract(v)) == Some(Ordering::Equal)),
        Predicate::IsNull | Predicate::IsNotNull => unreachable!(),
        _ => panic!("unknown predicate"),
    }
}

fn int96_from_nanos(nanos: i64) -> [u8; 12] {
    const JULIAN_EPOCH: i64 = 2_440_588;
    const NS_PER_DAY: i64 = 86_400 * 1_000_000_000;
    let days = nanos.div_euclid(NS_PER_DAY);
    let rem = nanos.rem_euclid(NS_PER_DAY);
    let julian = i32::try_from(days + JULIAN_EPOCH).unwrap();
    let mut raw = [0_u8; 12];
    raw[..8].copy_from_slice(&rem.to_le_bytes());
    raw[8..12].copy_from_slice(&julian.to_le_bytes());
    raw
}

fn int96_to_nanos(raw: [u8; 12]) -> i64 {
    const JULIAN_EPOCH: i64 = 2_440_588;
    const NS_PER_DAY: i64 = 86_400 * 1_000_000_000;
    let ns_of_day = i64::from_le_bytes(raw[..8].try_into().unwrap());
    let julian = i32::from_le_bytes(raw[8..12].try_into().unwrap());
    (i64::from(julian) - JULIAN_EPOCH)
        .wrapping_mul(NS_PER_DAY)
        .wrapping_add(ns_of_day)
}

fn decimal128_from_be(bytes: &[u8]) -> i128 {
    if bytes.is_empty() {
        return 0;
    }
    let fill = if (bytes[0] & 0x80) != 0 { 0xFF } else { 0x00 };
    let mut buf = [fill; 16];
    let start = 16 - bytes.len();
    buf[start..].copy_from_slice(bytes);
    i128::from_be_bytes(buf)
}

fn decimal256_from_be(bytes: &[u8]) -> (i128, u128) {
    if bytes.is_empty() {
        return (0, 0);
    }
    let fill = if (bytes[0] & 0x80) != 0 { 0xFF } else { 0x00 };
    let mut buf = [fill; 32];
    let start = 32 - bytes.len();
    buf[start..].copy_from_slice(bytes);
    let hi = i128::from_be_bytes(buf[..16].try_into().unwrap());
    let lo = u128::from_be_bytes(buf[16..32].try_into().unwrap());
    (hi, lo)
}

fn decimal256_from_le(bytes: &[u8]) -> (i128, u128) {
    let lo = u128::from_le_bytes(bytes[..16].try_into().unwrap());
    let hi = i128::from_le_bytes(bytes[16..32].try_into().unwrap());
    (hi, lo)
}

fn dict_props(compression: Compression, version: WriterVersion) -> WriterPropertiesBuilder {
    WriterProperties::builder()
        .set_writer_version(version)
        .set_compression(compression)
        .set_dictionary_enabled(true)
        .set_write_batch_size(64)
        .set_data_page_row_count_limit(300)
}

// ---------------------------------------------------------------------------
// 1. Signed & Unsigned INT32 / INT64 across PLAIN, DICT, DELTA, BYTE_STREAM_SPLIT
// ---------------------------------------------------------------------------

#[test]
fn filter_int32_and_uint32_across_encodings_and_versions() {
    let rows: Vec<i32> = sequence(1_050, 11)
        .enumerate()
        .map(|(i, w)| match i % 17 {
            0 => i32::MIN,
            1 => -1,
            2 => 0,
            3 => 1,
            4 => i32::MAX,
            _ => (w % 40) as i32 - 20,
        })
        .collect();

    let in_vals = [Value::Int32(-1), Value::Int32(0), Value::Int32(7)];
    let empty_in: [Value<'_>; 0] = [];
    let predicates = [
        Predicate::Eq(Value::Int32(0)),
        Predicate::Eq(Value::Int32(999_999)), // 0-match
        Predicate::NotEq(Value::Int32(0)),
        Predicate::NotEq(Value::Int32(999_999)), // all-match
        Predicate::Lt(Value::Int32(0)),
        Predicate::LtEq(Value::Int32(0)),
        Predicate::Gt(Value::Int32(-1)),
        Predicate::GtEq(Value::Int32(-1)),
        Predicate::Between {
            low: Value::Int32(-5),
            high: Value::Int32(5),
        },
        Predicate::Between {
            low: Value::Int32(10),
            high: Value::Int32(-10), // inverted
        },
        Predicate::In(&in_vals),
        Predicate::In(&empty_in),
        Predicate::IsNull,
        Predicate::IsNotNull,
    ];

    let encoding_configs = [
        properties(Compression::UNCOMPRESSED)
            .set_writer_version(WriterVersion::PARQUET_1_0)
            .set_encoding(Encoding::PLAIN),
        dict_props(Compression::SNAPPY, WriterVersion::PARQUET_2_0),
        properties(Compression::SNAPPY)
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_encoding(Encoding::DELTA_BINARY_PACKED),
        properties(Compression::UNCOMPRESSED)
            .set_writer_version(WriterVersion::PARQUET_1_0)
            .set_encoding(Encoding::BYTE_STREAM_SPLIT),
    ];

    for (nullable, col_decl) in [
        (false, "required int32 a"),
        (true, "optional int32 a"),
        (false, "required int32 a (UINT_32)"),
        (true, "optional int32 a (UINT_32)"),
    ] {
        let is_unsigned = col_decl.contains("UINT_32");
        for props in &encoding_configs {
            let file = if nullable {
                write_file(col_decl, &[nullable_rows(&rows, 23)], props.clone())
            } else {
                write_file(col_decl, std::slice::from_ref(&rows), props.clone())
            };
            let chunk = first_chunk(&file);
            let col = read_unfiltered(&file, &chunk);
            assert_filter_matches_oracle(&file, &chunk, &col, &predicates, |c, r, p| {
                let raw = i32::from_le_bytes(c.values[r * 4..r * 4 + 4].try_into().unwrap());
                if is_unsigned {
                    eval_ord_predicate(raw.cast_unsigned(), p, |v| match v {
                        Value::Int32(n) => n.cast_unsigned(),
                        _ => unreachable!(),
                    })
                } else {
                    eval_ord_predicate(raw, p, |v| match v {
                        Value::Int32(n) => n,
                        _ => unreachable!(),
                    })
                }
            });
        }
    }
}

#[test]
fn filter_int64_and_uint64_across_encodings() {
    let rows: Vec<i64> = sequence(1_020, 31)
        .enumerate()
        .map(|(i, w)| match i % 13 {
            0 => i64::MIN,
            1 => -1,
            2 => 0,
            3 => i64::MAX,
            _ => (w % 30).cast_signed() - 15,
        })
        .collect();

    let in_vals = [Value::Int64(i64::MIN), Value::Int64(0), Value::Int64(5)];
    let predicates = [
        Predicate::Eq(Value::Int64(0)),
        Predicate::NotEq(Value::Int64(-1)),
        Predicate::Lt(Value::Int64(0)),
        Predicate::LtEq(Value::Int64(5)),
        Predicate::Gt(Value::Int64(-1)),
        Predicate::GtEq(Value::Int64(0)),
        Predicate::Between {
            low: Value::Int64(-10),
            high: Value::Int64(10),
        },
        Predicate::In(&in_vals),
        Predicate::IsNull,
        Predicate::IsNotNull,
    ];

    let encoding_configs = [
        properties(Compression::UNCOMPRESSED).set_encoding(Encoding::PLAIN),
        dict_props(Compression::SNAPPY, WriterVersion::PARQUET_1_0),
        properties(Compression::SNAPPY)
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_encoding(Encoding::DELTA_BINARY_PACKED),
        properties(Compression::UNCOMPRESSED).set_encoding(Encoding::BYTE_STREAM_SPLIT),
    ];

    for (nullable, col_decl) in [
        (false, "required int64 a"),
        (true, "optional int64 a (UINT_64)"),
    ] {
        let is_unsigned = col_decl.contains("UINT_64");
        for props in &encoding_configs {
            let file = if nullable {
                write_file(col_decl, &[nullable_rows(&rows, 41)], props.clone())
            } else {
                write_file(col_decl, std::slice::from_ref(&rows), props.clone())
            };
            let chunk = first_chunk(&file);
            let col = read_unfiltered(&file, &chunk);
            assert_filter_matches_oracle(&file, &chunk, &col, &predicates, |c, r, p| {
                let raw = i64::from_le_bytes(c.values[r * 8..r * 8 + 8].try_into().unwrap());
                if is_unsigned {
                    eval_ord_predicate(raw.cast_unsigned(), p, |v| match v {
                        Value::Int64(n) => n.cast_unsigned(),
                        _ => unreachable!(),
                    })
                } else {
                    eval_ord_predicate(raw, p, |v| match v {
                        Value::Int64(n) => n,
                        _ => unreachable!(),
                    })
                }
            });
        }
    }
}

// ---------------------------------------------------------------------------
// 2. FLOAT, DOUBLE, FLOAT16 (including ±0.0, NaN, ±inf, ALP, DICT, BSS, PLAIN)
// ---------------------------------------------------------------------------

#[test]
fn filter_float_and_double_ieee754_including_alp() {
    let floats: Vec<f32> = (0..1_010)
        .map(|i| match i % 11 {
            0 => -0.0_f32,
            1 => 0.0_f32,
            2 => f32::NAN,
            3 => f32::NEG_INFINITY,
            4 => f32::INFINITY,
            5 => -1.5_f32,
            6 => 1.5_f32,
            _ => f32::from(i16::try_from(i % 20).unwrap() - 10) * 0.25,
        })
        .collect();
    let float_in = [
        Value::Float(-0.0),
        Value::Float(f32::NAN),
        Value::Float(1.5),
    ];
    let float_nan_in = [Value::Float(f32::NAN)];
    let float_preds = [
        Predicate::Eq(Value::Float(0.0)),
        Predicate::Eq(Value::Float(-0.0)),
        Predicate::Eq(Value::Float(f32::NAN)),
        Predicate::NotEq(Value::Float(0.0)),
        Predicate::NotEq(Value::Float(f32::NAN)),
        Predicate::Lt(Value::Float(0.0)),
        Predicate::LtEq(Value::Float(0.0)),
        Predicate::Gt(Value::Float(0.0)),
        Predicate::GtEq(Value::Float(-0.0)),
        Predicate::Lt(Value::Float(f32::NAN)),
        Predicate::Between {
            low: Value::Float(-1.5),
            high: Value::Float(1.5),
        },
        Predicate::Between {
            low: Value::Float(f32::NAN),
            high: Value::Float(1.5),
        },
        Predicate::In(&float_in),
        Predicate::In(&float_nan_in),
        Predicate::IsNull,
        Predicate::IsNotNull,
    ];

    for props in [
        properties(Compression::UNCOMPRESSED).set_encoding(Encoding::PLAIN),
        dict_props(Compression::SNAPPY, WriterVersion::PARQUET_2_0),
        properties(Compression::UNCOMPRESSED).set_encoding(Encoding::BYTE_STREAM_SPLIT),
        properties(Compression::SNAPPY)
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_encoding(Encoding::ALP),
    ] {
        let file = write_file("optional float a", &[nullable_rows(&floats, 51)], props);
        let chunk = first_chunk(&file);
        let col = read_unfiltered(&file, &chunk);
        assert_filter_matches_oracle(&file, &chunk, &col, &float_preds, |c, r, p| {
            let val = f32::from_le_bytes(c.values[r * 4..r * 4 + 4].try_into().unwrap());
            eval_ord_predicate(val, p, |v| match v {
                Value::Float(f) => f,
                _ => unreachable!(),
            })
        });
    }

    let doubles: Vec<f64> = floats.iter().map(|&f| f64::from(f)).collect();
    let double_in = [Value::Double(0.0), Value::Double(f64::INFINITY)];
    let double_preds = [
        Predicate::Eq(Value::Double(-0.0)),
        Predicate::Eq(Value::Double(f64::NAN)),
        Predicate::NotEq(Value::Double(f64::NAN)),
        Predicate::LtEq(Value::Double(0.0)),
        Predicate::Gt(Value::Double(-1.5)),
        Predicate::Between {
            low: Value::Double(-1.5),
            high: Value::Double(1.5),
        },
        Predicate::In(&double_in),
        Predicate::IsNull,
        Predicate::IsNotNull,
    ];
    for props in [
        properties(Compression::UNCOMPRESSED).set_encoding(Encoding::PLAIN),
        dict_props(Compression::SNAPPY, WriterVersion::PARQUET_1_0),
        properties(Compression::SNAPPY)
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_encoding(Encoding::ALP),
    ] {
        let file = write_file("optional double a", &[nullable_rows(&doubles, 57)], props);
        let chunk = first_chunk(&file);
        let col = read_unfiltered(&file, &chunk);
        assert_filter_matches_oracle(&file, &chunk, &col, &double_preds, |c, r, p| {
            let val = f64::from_le_bytes(c.values[r * 8..r * 8 + 8].try_into().unwrap());
            eval_ord_predicate(val, p, |v| match v {
                Value::Double(f) => f,
                _ => unreachable!(),
            })
        });
    }
}

#[test]
fn filter_float16_ieee754() {
    const POS_ZERO: [u8; 2] = 0x0000_u16.to_le_bytes();
    const NEG_ZERO: [u8; 2] = 0x8000_u16.to_le_bytes();
    const ONE: [u8; 2] = 0x3C00_u16.to_le_bytes();
    const NEG_ONE: [u8; 2] = 0xBC00_u16.to_le_bytes();
    const TWO: [u8; 2] = 0x4000_u16.to_le_bytes();
    const POS_INF: [u8; 2] = 0x7C00_u16.to_le_bytes();
    const NEG_INF: [u8; 2] = 0xFC00_u16.to_le_bytes();
    const NAN: [u8; 2] = 0x7E00_u16.to_le_bytes();

    let palette = [POS_ZERO, NEG_ZERO, ONE, NEG_ONE, TWO, POS_INF, NEG_INF, NAN];
    let rows: Vec<FixedLenByteArray> = (0..700)
        .map(|i| FixedLenByteArray::from(palette[i % palette.len()].to_vec()))
        .collect();

    let in_vals = [
        Value::FixedLenByteArray(&NEG_ZERO),
        Value::FixedLenByteArray(&TWO),
        Value::FixedLenByteArray(&NAN),
    ];
    let preds = [
        Predicate::Eq(Value::FixedLenByteArray(&POS_ZERO)),
        Predicate::Eq(Value::FixedLenByteArray(&NAN)),
        Predicate::NotEq(Value::FixedLenByteArray(&POS_ZERO)),
        Predicate::NotEq(Value::FixedLenByteArray(&NAN)),
        Predicate::Lt(Value::FixedLenByteArray(&ONE)),
        Predicate::LtEq(Value::FixedLenByteArray(&POS_ZERO)),
        Predicate::Gt(Value::FixedLenByteArray(&NEG_ONE)),
        Predicate::GtEq(Value::FixedLenByteArray(&NEG_ZERO)),
        Predicate::Between {
            low: Value::FixedLenByteArray(&NEG_ONE),
            high: Value::FixedLenByteArray(&ONE),
        },
        Predicate::In(&in_vals),
        Predicate::IsNull,
        Predicate::IsNotNull,
    ];

    for props in [
        properties(Compression::UNCOMPRESSED).set_encoding(Encoding::PLAIN),
        dict_props(Compression::SNAPPY, WriterVersion::PARQUET_2_0),
    ] {
        let file = write_file(
            "optional fixed_len_byte_array(2) a (FLOAT16)",
            &[nullable_rows(&rows, 61)],
            props,
        );
        let chunk = first_chunk(&file);
        let col = read_unfiltered(&file, &chunk);
        assert_filter_matches_oracle(&file, &chunk, &col, &preds, |c, r, p| {
            let bits = u16::from_le_bytes([c.values[r * 2], c.values[r * 2 + 1]]);
            eval_f16_predicate(bits, p)
        });
    }
}

// ---------------------------------------------------------------------------
// 3. BOOLEAN across PLAIN and RLE (including repeated runs & bit-packed runs)
// ---------------------------------------------------------------------------

#[test]
fn filter_boolean_plain_and_rle() {
    // Mix long constant runs (exercising RLE repeated runs) with alternating runs
    // (exercising bit-packed runs).
    let rows: Vec<bool> = (0..1_100)
        .map(|i| {
            if i < 200 {
                true
            } else if i < 450 {
                false
            } else if i < 750 {
                i % 2 == 0
            } else {
                (i / 37) % 2 == 1
            }
        })
        .collect();

    let in_both = [Value::Boolean(false), Value::Boolean(true)];
    let in_true = [Value::Boolean(true)];
    let preds = [
        Predicate::Eq(Value::Boolean(true)),
        Predicate::Eq(Value::Boolean(false)),
        Predicate::NotEq(Value::Boolean(true)),
        Predicate::Lt(Value::Boolean(true)),
        Predicate::Lt(Value::Boolean(false)),  // always false
        Predicate::LtEq(Value::Boolean(true)), // all non-null
        Predicate::Gt(Value::Boolean(false)),
        Predicate::GtEq(Value::Boolean(false)),
        Predicate::Between {
            low: Value::Boolean(false),
            high: Value::Boolean(true),
        },
        Predicate::In(&in_both),
        Predicate::In(&in_true),
        Predicate::IsNull,
        Predicate::IsNotNull,
    ];

    for (nullable, decl) in [(false, "required boolean a"), (true, "optional boolean a")] {
        for props in [
            properties(Compression::UNCOMPRESSED)
                .set_writer_version(WriterVersion::PARQUET_1_0)
                .set_encoding(Encoding::PLAIN),
            properties(Compression::SNAPPY)
                .set_writer_version(WriterVersion::PARQUET_2_0)
                .set_encoding(Encoding::RLE),
        ] {
            let file = if nullable {
                write_file(decl, &[nullable_rows(&rows, 71)], props)
            } else {
                write_file(decl, std::slice::from_ref(&rows), props)
            };
            let chunk = first_chunk(&file);
            let col = read_unfiltered(&file, &chunk);
            assert_filter_matches_oracle(&file, &chunk, &col, &preds, |c, r, p| {
                let b = bit_at(&c.values, r);
                eval_ord_predicate(b, p, |v| match v {
                    Value::Boolean(lit) => lit,
                    _ => unreachable!(),
                })
            });
        }
    }
}

// ---------------------------------------------------------------------------
// 4. BYTE_ARRAY & FIXED_LEN_BYTE_ARRAY across PLAIN, DICT, DELTA_LENGTH, DELTA_BYTE_ARRAY
// ---------------------------------------------------------------------------

#[test]
fn filter_byte_array_across_encodings_and_oversized_string() {
    let vocab = [
        "", "a", "alpha", "beta", "gamma", "delta", "epsilon", "zebra",
    ];
    let mut rows: Vec<ByteArray> = (0..950)
        .map(|i| ByteArray::from(vocab[i % vocab.len()]))
        .collect();
    // Include one > 64 KiB string to exercise staging buffer growth on oversized strings.
    let big = "x".repeat(70_000);
    rows[500] = ByteArray::from(big.as_str());

    let in_vals = [Value::from("alpha"), Value::from("zebra"), Value::from("")];
    let preds = [
        Predicate::Eq(Value::from("beta")),
        Predicate::Eq(Value::from("missing")), // 0-match
        Predicate::Eq(Value::from(big.as_str())),
        Predicate::NotEq(Value::from("alpha")),
        Predicate::NotEq(Value::from("missing")), // all-match
        Predicate::Lt(Value::from("delta")),
        Predicate::LtEq(Value::from("delta")),
        Predicate::Gt(Value::from("gamma")),
        Predicate::GtEq(Value::from("gamma")),
        Predicate::Between {
            low: Value::from("beta"),
            high: Value::from("gamma"),
        },
        Predicate::In(&in_vals),
        Predicate::IsNull,
        Predicate::IsNotNull,
    ];

    for props in [
        properties(Compression::UNCOMPRESSED).set_encoding(Encoding::PLAIN),
        dict_props(Compression::SNAPPY, WriterVersion::PARQUET_2_0),
        properties(Compression::SNAPPY)
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_encoding(Encoding::DELTA_LENGTH_BYTE_ARRAY),
        properties(Compression::UNCOMPRESSED)
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_encoding(Encoding::DELTA_BYTE_ARRAY),
    ] {
        let file = write_file(
            "optional binary a (UTF8)",
            &[nullable_rows(&rows, 83)],
            props,
        );
        let chunk = first_chunk(&file);
        let col = read_unfiltered(&file, &chunk);
        assert_filter_matches_oracle(&file, &chunk, &col, &preds, |c, r, p| {
            let start = i32::from_le_bytes(c.offsets[r * 4..r * 4 + 4].try_into().unwrap())
                .cast_unsigned() as usize;
            let end = i32::from_le_bytes(c.offsets[(r + 1) * 4..(r + 2) * 4].try_into().unwrap())
                .cast_unsigned() as usize;
            eval_bytes_predicate(&c.values[start..end], p)
        });
    }
}

#[test]
fn filter_fixed_len_byte_array_across_encodings() {
    let rows: Vec<FixedLenByteArray> = (0_u32..800)
        .map(|i| {
            let b = [
                (i % 7) as u8,
                ((i / 7) % 13) as u8,
                0xAA,
                0x55,
                (i % 3) as u8,
            ];
            FixedLenByteArray::from(b.to_vec())
        })
        .collect();
    let low = [1_u8, 0, 0, 0, 0];
    let high = [4_u8, 12, 0xFF, 0xFF, 0xFF];
    let exact = [2_u8, 3, 0xAA, 0x55, 1];
    let in_vals = [
        Value::FixedLenByteArray(&exact),
        Value::FixedLenByteArray(&low),
    ];
    let preds = [
        Predicate::Eq(Value::FixedLenByteArray(&exact)),
        Predicate::NotEq(Value::FixedLenByteArray(&exact)),
        Predicate::Lt(Value::FixedLenByteArray(&high)),
        Predicate::GtEq(Value::FixedLenByteArray(&low)),
        Predicate::Between {
            low: Value::FixedLenByteArray(&low),
            high: Value::FixedLenByteArray(&high),
        },
        Predicate::In(&in_vals),
        Predicate::IsNull,
        Predicate::IsNotNull,
    ];

    for props in [
        properties(Compression::UNCOMPRESSED).set_encoding(Encoding::PLAIN),
        dict_props(Compression::SNAPPY, WriterVersion::PARQUET_2_0),
        properties(Compression::UNCOMPRESSED).set_encoding(Encoding::BYTE_STREAM_SPLIT),
        properties(Compression::SNAPPY)
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_encoding(Encoding::DELTA_BYTE_ARRAY),
    ] {
        let file = write_file(
            "optional fixed_len_byte_array(5) a",
            &[nullable_rows(&rows, 89)],
            props,
        );
        let chunk = first_chunk(&file);
        let col = read_unfiltered(&file, &chunk);
        assert_filter_matches_oracle(&file, &chunk, &col, &preds, |c, r, p| {
            let slice = &c.values[r * 5..r * 5 + 5];
            eval_bytes_predicate(slice, p)
        });
    }
}

// ---------------------------------------------------------------------------
// 5. DECIMAL128, DECIMAL256 (FLBA & BYTE_ARRAY), and INT96
// ---------------------------------------------------------------------------

#[test]
fn filter_decimal128_and_decimal256() {
    // Decimal128 in FIXED_LEN_BYTE_ARRAY(10)
    let vals_128: [i128; 8] = [-10_000, -1, 0, 1, 42, 1_000, 999_999, -999_999];
    let flba10_rows: Vec<FixedLenByteArray> = (0..750)
        .map(|i| {
            let be = vals_128[i % vals_128.len()].to_be_bytes();
            FixedLenByteArray::from(be[6..16].to_vec())
        })
        .collect();
    let lit_neg = (-1_i128).to_be_bytes()[6..16].to_vec();
    let lit_zero = 0_i128.to_be_bytes()[6..16].to_vec();
    let lit_42 = 42_i128.to_be_bytes()[6..16].to_vec();
    let in_flba = [
        Value::FixedLenByteArray(&lit_neg),
        Value::FixedLenByteArray(&lit_42),
    ];
    let preds_128_flba = [
        Predicate::Eq(Value::FixedLenByteArray(&lit_zero)),
        Predicate::NotEq(Value::FixedLenByteArray(&lit_neg)),
        Predicate::Lt(Value::FixedLenByteArray(&lit_zero)),
        Predicate::GtEq(Value::FixedLenByteArray(&lit_neg)),
        Predicate::Between {
            low: Value::FixedLenByteArray(&lit_neg),
            high: Value::FixedLenByteArray(&lit_42),
        },
        Predicate::In(&in_flba),
        Predicate::IsNull,
        Predicate::IsNotNull,
    ];
    for props in [
        properties(Compression::UNCOMPRESSED).set_encoding(Encoding::PLAIN),
        dict_props(Compression::SNAPPY, WriterVersion::PARQUET_2_0),
    ] {
        let file = write_file(
            "optional fixed_len_byte_array(10) a (DECIMAL(20, 2))",
            &[nullable_rows(&flba10_rows, 97)],
            props,
        );
        let chunk = first_chunk(&file);
        let col = read_unfiltered(&file, &chunk);
        assert_filter_matches_oracle(&file, &chunk, &col, &preds_128_flba, |c, r, p| {
            let val = i128::from_le_bytes(c.values[r * 16..r * 16 + 16].try_into().unwrap());
            eval_ord_predicate(val, p, |v| match v {
                Value::FixedLenByteArray(b) => decimal128_from_be(b),
                _ => unreachable!(),
            })
        });
    }

    // Decimal256 in BYTE_ARRAY (varying widths including 1-byte and >16-byte values)
    let big_pos: [u8; 20] = {
        let mut b = [0_u8; 20];
        b[0] = 0x01;
        b[19] = 0x05;
        b
    };
    let big_neg: [u8; 20] = {
        let mut b = [0xFF_u8; 20];
        b[0] = 0xFE;
        b[19] = 0x00;
        b
    };
    let samples_256: [&[u8]; 6] = [&big_neg, &[0xFF], &[0x00], &[0x01], &[0x2A], &big_pos];
    let ba256_rows: Vec<ByteArray> = (0..700)
        .map(|i| ByteArray::from(samples_256[i % samples_256.len()].to_vec()))
        .collect();
    let in_256 = [
        Value::ByteArray(&big_neg),
        Value::ByteArray(&[0x00]),
        Value::ByteArray(&big_pos),
    ];
    let preds_256 = [
        Predicate::Eq(Value::ByteArray(&[0x00])),
        Predicate::Eq(Value::ByteArray(&[])), // empty byte array decimal == 0
        Predicate::Lt(Value::ByteArray(&[0x00])),
        Predicate::Gt(Value::ByteArray(&[0x01])),
        Predicate::Between {
            low: Value::ByteArray(&[0xFF]),
            high: Value::ByteArray(&[0x2A]),
        },
        Predicate::In(&in_256),
        Predicate::IsNull,
        Predicate::IsNotNull,
    ];
    for props in [
        properties(Compression::UNCOMPRESSED).set_encoding(Encoding::PLAIN),
        dict_props(Compression::SNAPPY, WriterVersion::PARQUET_2_0),
    ] {
        let file = write_file(
            "optional binary a (DECIMAL(50, 4))",
            &[nullable_rows(&ba256_rows, 101)],
            props,
        );
        let chunk = first_chunk(&file);
        let col = read_unfiltered(&file, &chunk);
        assert_filter_matches_oracle(&file, &chunk, &col, &preds_256, |c, r, p| {
            let val = decimal256_from_le(&c.values[r * 32..r * 32 + 32]);
            eval_ord_predicate(val, p, |v| match v {
                Value::ByteArray(b) => decimal256_from_be(b),
                _ => unreachable!(),
            })
        });
    }
}

#[test]
fn filter_int96_timestamps() {
    let base_ns: [i64; 6] = [
        -86_400 * 1_000_000_000,
        -1,
        0,
        1_000_000_000,
        1_700_000_000_000_000_000,
        1_700_086_400_000_000_000,
    ];
    let rows: Vec<Int96> = (0..720)
        .map(|i| {
            let raw = int96_from_nanos(base_ns[i % base_ns.len()]);
            let mut v = Int96::new();
            v.set_data(
                u32::from_le_bytes(raw[0..4].try_into().unwrap()),
                u32::from_le_bytes(raw[4..8].try_into().unwrap()),
                u32::from_le_bytes(raw[8..12].try_into().unwrap()),
            );
            v
        })
        .collect();

    let lit_zero = int96_from_nanos(0);
    let lit_neg = int96_from_nanos(-1);
    let lit_hi = int96_from_nanos(1_700_000_000_000_000_000);
    let in_vals = [Value::Int96(lit_neg), Value::Int96(lit_hi)];
    let preds = [
        Predicate::Eq(Value::Int96(lit_zero)),
        Predicate::NotEq(Value::Int96(lit_zero)),
        Predicate::Lt(Value::Int96(lit_zero)),
        Predicate::GtEq(Value::Int96(lit_zero)),
        Predicate::Between {
            low: Value::Int96(lit_neg),
            high: Value::Int96(lit_hi),
        },
        Predicate::In(&in_vals),
        Predicate::IsNull,
        Predicate::IsNotNull,
    ];
    for props in [
        properties(Compression::UNCOMPRESSED).set_encoding(Encoding::PLAIN),
        dict_props(Compression::SNAPPY, WriterVersion::PARQUET_2_0),
    ] {
        let file = write_file("optional int96 a", &[nullable_rows(&rows, 107)], props);
        let chunk = first_chunk(&file);
        let col = read_unfiltered(&file, &chunk);
        assert_filter_matches_oracle(&file, &chunk, &col, &preds, |c, r, p| {
            let val = i64::from_le_bytes(c.values[r * 8..r * 8 + 8].try_into().unwrap());
            eval_ord_predicate(val, p, |v| match v {
                Value::Int96(raw) => int96_to_nanos(raw),
                _ => unreachable!(),
            })
        });
    }
}

// ---------------------------------------------------------------------------
// 6. Dictionary-to-PLAIN fallback + Optional Struct nesting
// ---------------------------------------------------------------------------

#[test]
fn filter_dictionary_to_plain_fallback() {
    // Low-cardinality prefix goes into RLE_DICTIONARY; high-cardinality tail forces
    // dictionary-to-PLAIN fallback within the same column chunk.
    let mut rows = Vec::with_capacity(1_500);
    for i in 0..400 {
        rows.push(i % 4);
    }
    for i in 400..1_500 {
        rows.push(10_000 + i);
    }
    let props = WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_compression(Compression::SNAPPY)
        .set_dictionary_enabled(true)
        .set_dictionary_page_size_limit(256)
        .set_write_batch_size(64)
        .set_data_page_row_count_limit(200);
    let file = write_file("optional int32 a", &[nullable_rows(&rows, 113)], props);
    let chunk = first_chunk(&file);
    let col = read_unfiltered(&file, &chunk);
    let preds = [
        Predicate::Eq(Value::Int32(2)),
        Predicate::Eq(Value::Int32(10_800)),
        Predicate::Gt(Value::Int32(10_500)),
        Predicate::Lt(Value::Int32(3)),
        Predicate::IsNull,
        Predicate::IsNotNull,
    ];
    assert_filter_matches_oracle(&file, &chunk, &col, &preds, |c, r, p| {
        let val = i32::from_le_bytes(c.values[r * 4..r * 4 + 4].try_into().unwrap());
        eval_ord_predicate(val, p, |v| match v {
            Value::Int32(n) => n,
            _ => unreachable!(),
        })
    });
}

#[test]
fn filter_optional_struct_column() {
    let schema = Arc::new(
        parse_message_type(
            "message root {
                optional group outer {
                    optional group inner {
                        optional int32 leaf;
                    }
                }
            }",
        )
        .unwrap(),
    );
    let props = Arc::new(
        WriterProperties::builder()
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_compression(Compression::SNAPPY)
            .set_dictionary_enabled(true)
            .set_data_page_row_count_limit(200)
            .build(),
    );
    let mut file = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut file, schema, props).unwrap();
    let mut rg = writer.next_row_group().unwrap();
    let mut col_writer = rg.next_column().unwrap().unwrap();
    let def_levels: Vec<i16> = (0..900).map(|i| (i % 4) as i16).collect();
    let dense: Vec<i32> = def_levels
        .iter()
        .enumerate()
        .filter_map(|(i, &d)| (d == 3).then_some(i32::try_from(i % 20).unwrap() - 10))
        .collect();
    col_writer
        .typed::<parquet::data_type::Int32Type>()
        .write_batch(&dense, Some(&def_levels), None)
        .unwrap();
    col_writer.close().unwrap();
    rg.close().unwrap();
    writer.close().unwrap();

    let chunk = first_chunk(&file);
    assert_eq!(chunk.definition_level_max(), 3);
    let col = read_unfiltered(&file, &chunk);
    let preds = [
        Predicate::Eq(Value::Int32(0)),
        Predicate::Gt(Value::Int32(2)),
        Predicate::IsNull,
        Predicate::IsNotNull,
    ];
    assert_filter_matches_oracle(&file, &chunk, &col, &preds, |c, r, p| {
        let val = i32::from_le_bytes(c.values[r * 4..r * 4 + 4].try_into().unwrap());
        eval_ord_predicate(val, p, |v| match v {
            Value::Int32(n) => n,
            _ => unreachable!(),
        })
    });
}

// ---------------------------------------------------------------------------
// 7. Multi-column chained filtering & all-zero page skipping without body bytes
// ---------------------------------------------------------------------------

#[test]
fn filter_chained_multi_column_skips_all_zero_pages_without_body_bytes() {
    let schema = Arc::new(
        parse_message_type(
            "message root {
                required int32 a;
                required int32 b;
            }",
        )
        .unwrap(),
    );
    let props = Arc::new(
        WriterProperties::builder()
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_compression(Compression::SNAPPY)
            .set_dictionary_enabled(false)
            .set_encoding(Encoding::PLAIN)
            .set_write_batch_size(50)
            .set_data_page_row_count_limit(200)
            .build(),
    );
    // 600 rows across ~3 pages of 200 rows:
    // Page 0 (0..200): a == 1 (matches a == 1)
    // Page 1 (200..400): a == 0 (excluded by a == 1 -> b's page 1 will be all-zero!)
    // Page 2 (400..600): a == 1 (matches a == 1)
    let a_vals: Vec<i32> = (0..600)
        .map(|i| i32::from(!(200..400).contains(&i)))
        .collect();
    let b_vals: Vec<i32> = (0..600_i32).map(|i| i % 10).collect();

    let mut file = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut file, schema, props).unwrap();
    let mut rg = writer.next_row_group().unwrap();
    {
        let mut c0 = rg.next_column().unwrap().unwrap();
        c0.typed::<parquet::data_type::Int32Type>()
            .write_batch(&a_vals, None, None)
            .unwrap();
        c0.close().unwrap();
    }
    {
        let mut c1 = rg.next_column().unwrap().unwrap();
        c1.typed::<parquet::data_type::Int32Type>()
            .write_batch(&b_vals, None, None)
            .unwrap();
        c1.close().unwrap();
    }
    rg.close().unwrap();
    writer.close().unwrap();

    let opened = open_file(&file);
    let chunk_a = chunk_at(&opened, 0, 0).unwrap();
    let chunk_b = chunk_at(&opened, 0, 1).unwrap();

    // Filter col A: a == 1.
    let mut mask_bytes = vec![0_u8; 600_usize.div_ceil(8)];
    let mut sel = RowSelectionMut::new(&mut mask_bytes, 600).unwrap();
    sel.fill(true);

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk_a, &Limits::new(), ReadOptions::new());
    let prog_a = reader
        .filter(
            ChunkBytes::new(&file, 0),
            &mut codecs,
            &Predicate::Eq(Value::Int32(1)),
            &mut sel,
        )
        .unwrap();
    assert_eq!(prog_a.rows_consumed(), 600);
    assert_eq!(prog_a.rows_matched(), 400);
    assert_eq!(prog_a.stopped(), None);

    // Corrupt col B's middle page body (bytes inside page 1) with garbage; because col A's
    // filter cleared all bits in rows 200..400, col B's filter must skip page 1 without
    // touching or decompressing its body!
    let mut corrupted = file.clone();
    // Locate col B's pages by parsing its page headers with a dry skip-or-scan.
    let b_range = chunk_b.byte_range();
    // Corrupting the second half of the middle third of chunk_b hits page 1's body.
    // To be exact, find page 1's body offset using `ColumnReader::read` on a clone or
    // by corrupting the uncompressed/compressed body after reading page 0.
    // Even simpler: verify with `Options::with_verify_checksums` and zero-body check via
    // `MissingBytes`! Wait: let's find exact page 1 body by stepping page 0 first:
    // Actually, we can verify directly by passing `b` through normal `filter` AND also
    // verifying that a 100%-zero selection on `chunk_b` succeeds with ONLY page headers
    // (corrupting every non-header byte would fail if any body was read).
    let b_mid = (b_range.start + (b_range.end - b_range.start) / 2) as usize;
    // Flip a byte deep inside page 1's compressed snappy body: if page 1 were decompressed,
    // snappy decompression would fail with a page error.
    corrupted[b_mid] ^= 0xFF;

    reader.begin(&chunk_b, &Limits::new(), ReadOptions::new());
    let prog_b = reader
        .filter(
            ChunkBytes::new(&corrupted, 0),
            &mut codecs,
            &Predicate::GtEq(Value::Int32(5)),
            &mut sel,
        )
        .unwrap();
    assert_eq!(prog_b.rows_consumed(), 600);
    assert_eq!(prog_b.stopped(), None);

    let mut expected_count = 0_u32;
    for r in 0..600_usize {
        let expected = a_vals[r] == 1 && b_vals[r] >= 5;
        assert_eq!(bit_at(sel.as_ref().bytes(), r), expected, "row {r}");
        expected_count += u32::from(expected);
    }
    assert_eq!(prog_b.rows_matched(), expected_count);
}

// ---------------------------------------------------------------------------
// 8. MissingBytes incremental delivery, PredicateTypeMismatch, RepeatedFilter
// ---------------------------------------------------------------------------

#[test]
fn filter_missing_bytes_incremental_delivery_and_slice_mut_resume() {
    let rows: Vec<i32> = (0..950).map(|i| (i % 30) - 10).collect();
    let file = write_file(
        "optional int32 a",
        &[nullable_rows(&rows, 131)],
        dict_props(Compression::SNAPPY, WriterVersion::PARQUET_2_0),
    );
    let chunk = first_chunk(&file);
    let col = read_unfiltered(&file, &chunk);
    let predicate = Predicate::Between {
        low: Value::Int32(-3),
        high: Value::Int32(7),
    };

    let mut full_ones = vec![0xFF_u8; 950_usize.div_ceil(8)];
    let (expected_mask, expected_matched) =
        eval_oracle_mask(&col, &full_ones, &predicate, |c, r, p| {
            let val = i32::from_le_bytes(c.values[r * 4..r * 4 + 4].try_into().unwrap());
            eval_ord_predicate(val, p, |v| match v {
                Value::Int32(n) => n,
                _ => unreachable!(),
            })
        });

    let range = chunk.byte_range();
    let mut loaded_end = range.start;
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), ReadOptions::new());

    let mut actual_buf = vec![0_u8; 950_usize.div_ceil(8)];
    let mut sel = RowSelectionMut::new(&mut actual_buf, 950).unwrap();
    sel.fill(true);

    let mut total_consumed = 0_u32;
    let mut total_matched = 0_u32;
    let mut missing_stops = 0_u32;
    while total_consumed < 950 {
        let remaining = 950 - total_consumed;
        let mut sub = sel.slice_mut(total_consumed, remaining).unwrap();
        let bytes = ChunkBytes::new(
            &file[range.start as usize..loaded_end as usize],
            range.start,
        );
        let progress = reader
            .filter(bytes, &mut codecs, &predicate, &mut sub)
            .unwrap();
        total_consumed += progress.rows_consumed();
        total_matched += progress.rows_matched();
        match progress.stopped() {
            None => break,
            Some(Stopped::MissingBytes { start, end }) => {
                assert!(start >= range.start && end <= range.end && end > start);
                loaded_end = loaded_end.max(end);
                missing_stops += 1;
            }
            other => panic!("unexpected stop: {other:?}"),
        }
    }

    assert!(missing_stops > 0, "expected incremental MissingBytes stops");
    assert_eq!(total_consumed, 950);
    assert_eq!(total_matched, expected_matched);
    for r in 0..950_usize {
        assert_eq!(bit_at(&actual_buf, r), bit_at(&expected_mask, r), "row {r}");
    }
    // Keep `full_ones` used.
    full_ones[0] = 0;
}

#[test]
fn filter_rejects_type_mismatch_and_repeated_columns() {
    // 1. PredicateTypeMismatch on physical type mismatch.
    let int_file = write_file(
        "required int32 a",
        &[vec![1_i32, 2, 3]],
        properties(Compression::UNCOMPRESSED),
    );
    let int_chunk = first_chunk(&int_file);
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    let mut mask = [0xFF_u8; 1];
    let mut sel = RowSelectionMut::new(&mut mask, 3).unwrap();
    reader.begin(&int_chunk, &Limits::new(), ReadOptions::new());
    assert_eq!(
        reader.filter(
            ChunkBytes::new(&int_file, 0),
            &mut codecs,
            &Predicate::Eq(Value::Int64(1)),
            &mut sel,
        ),
        Err(ReadError::PredicateTypeMismatch {
            expected: PhysicalType::Int32,
            found: PhysicalType::Int64,
        })
    );

    // 2. PredicateTypeMismatch on FIXED_LEN_BYTE_ARRAY wrong byte length.
    let flba_file = write_file(
        "required fixed_len_byte_array(4) a",
        &[vec![FixedLenByteArray::from(vec![1, 2, 3, 4])]],
        properties(Compression::UNCOMPRESSED),
    );
    let flba_chunk = first_chunk(&flba_file);
    let mut flba_mask = [0xFF_u8; 1];
    let mut flba_sel = RowSelectionMut::new(&mut flba_mask, 1).unwrap();
    reader.begin(&flba_chunk, &Limits::new(), ReadOptions::new());
    assert_eq!(
        reader.filter(
            ChunkBytes::new(&flba_file, 0),
            &mut codecs,
            &Predicate::Eq(Value::FixedLenByteArray(&[1, 2, 3])),
            &mut flba_sel,
        ),
        Err(ReadError::PredicateTypeMismatch {
            expected: PhysicalType::FixedLenByteArray,
            found: PhysicalType::FixedLenByteArray,
        })
    );

    // 3. Unsupported::RepeatedFilter on a repeated column.
    let schema = Arc::new(parse_message_type("message root { repeated int32 a; }").unwrap());
    let props = Arc::new(WriterProperties::builder().build());
    let mut rep_file = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut rep_file, schema, props).unwrap();
    let mut rg = writer.next_row_group().unwrap();
    let mut col = rg.next_column().unwrap().unwrap();
    col.typed::<parquet::data_type::Int32Type>()
        .write_batch(&[10, 20], Some(&[1, 1]), Some(&[0, 1]))
        .unwrap();
    col.close().unwrap();
    rg.close().unwrap();
    writer.close().unwrap();

    let rep_chunk = first_chunk(&rep_file);
    assert!(rep_chunk.repetition_level_max() > 0);
    let mut rep_mask = [0xFF_u8; 1];
    let mut rep_sel = RowSelectionMut::new(&mut rep_mask, 1).unwrap();
    reader.begin(&rep_chunk, &Limits::new(), ReadOptions::new());
    assert_eq!(
        reader.filter(
            ChunkBytes::new(&rep_file, 0),
            &mut codecs,
            &Predicate::Eq(Value::Int32(10)),
            &mut rep_sel,
        ),
        Err(ReadError::Unsupported(Unsupported::RepeatedFilter))
    );
}

// ---------------------------------------------------------------------------
// OffsetIndex page-skipping (`filter_indexed`) tests
// ---------------------------------------------------------------------------

/// Builds an incoming selection mask that zeros out every page where `page_idx % 3 != 1`
/// so at least ~2/3 of pages are completely skipped via `OffsetIndex`.
fn incoming_mask_skipping_pages(offset_index: &OffsetIndex, rg_rows: u64) -> Vec<u8> {
    let mut mask = vec![0_u8; (rg_rows as usize).div_ceil(8)];
    for page_idx in 0..offset_index.page_count() {
        if page_idx % 3 != 1 {
            continue;
        }
        let range = offset_index.page_row_range(page_idx, rg_rows).unwrap();
        for (local, row) in (range.start as usize..range.end as usize).enumerate() {
            if local % 3 != 2 {
                mask[row >> 3] |= 1_u8 << (row & 7);
            }
        }
    }
    mask
}

/// Evaluates a predicate on a row of `UnfilteredColumn` for the physical types present in
/// the `parquet-testing` page-index fixtures.
fn eval_fixture_value(
    col: &UnfilteredColumn,
    row: usize,
    phys: PhysicalType,
    predicate: &Predicate<'_>,
) -> bool {
    match phys {
        PhysicalType::Boolean => {
            let v = bit_at(&col.values, row);
            eval_ord_predicate(v, predicate, |val| match val {
                Value::Boolean(b) => b,
                _ => panic!("expected Boolean"),
            })
        }
        PhysicalType::Int32 => {
            let stride = col.values.len() / col.row_count as usize;
            let v = match stride {
                1 => i32::from(col.values[row].cast_signed()),
                2 => i32::from(i16::from_le_bytes(
                    col.values[row * 2..(row + 1) * 2].try_into().unwrap(),
                )),
                4 => i32::from_le_bytes(col.values[row * 4..(row + 1) * 4].try_into().unwrap()),
                other => panic!("unexpected Int32 stride {other}"),
            };
            eval_ord_predicate(v, predicate, |val| match val {
                Value::Int32(x) => x,
                _ => panic!("expected Int32"),
            })
        }
        PhysicalType::Int64 => {
            let v = i64::from_le_bytes(col.values[row * 8..(row + 1) * 8].try_into().unwrap());
            eval_ord_predicate(v, predicate, |val| match val {
                Value::Int64(x) => x,
                _ => panic!("expected Int64"),
            })
        }
        PhysicalType::Float => {
            let v = f32::from_le_bytes(col.values[row * 4..(row + 1) * 4].try_into().unwrap());
            eval_ord_predicate(v, predicate, |val| match val {
                Value::Float(x) => x,
                _ => panic!("expected Float"),
            })
        }
        PhysicalType::Double => {
            let v = f64::from_le_bytes(col.values[row * 8..(row + 1) * 8].try_into().unwrap());
            eval_ord_predicate(v, predicate, |val| match val {
                Value::Double(x) => x,
                _ => panic!("expected Double"),
            })
        }
        PhysicalType::ByteArray => {
            let s = usize::try_from(i32::from_le_bytes(
                col.offsets[row * 4..(row + 1) * 4].try_into().unwrap(),
            ))
            .unwrap();
            let e = usize::try_from(i32::from_le_bytes(
                col.offsets[(row + 1) * 4..(row + 2) * 4]
                    .try_into()
                    .unwrap(),
            ))
            .unwrap();
            eval_bytes_predicate(&col.values[s..e], predicate)
        }
        other => panic!("unexpected physical type {other:?}"),
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "integration test covering four fixtures across physical types and predicates"
)]
fn filter_indexed_parquet_testing_fixtures_with_sparse_buffer_proof() {
    const FIXTURES: &[&str] = &[
        "alltypes_tiny_pages.parquet",
        "alltypes_tiny_pages_plain.parquet",
        "int32_with_null_pages.parquet",
        "data_index_bloom_encoding_with_length.parquet",
    ];
    let mut columns_tested = 0_u32;
    let mut total_pages_poisoned = 0_u32;
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();

    for &fixture in FIXTURES {
        let file = parquet_testing_file(fixture);
        let opened = open_file(&file);
        for rg in 0..opened.metadata.row_group_count() {
            for col in 0..opened.schema.column_count() {
                let Ok(chunk) = chunk_at(&opened, rg, col) else {
                    continue;
                };
                if chunk.repetition_level_max() > 0 {
                    continue;
                }
                let phys = chunk.physical_type();
                if matches!(phys, PhysicalType::Int96 | PhysicalType::FixedLenByteArray) {
                    continue;
                }
                let Some((offset_index, rg_rows)) = extract_offset_index(&file, &opened, rg, col)
                else {
                    continue;
                };
                if offset_index.page_count() < 2 {
                    continue;
                }
                let total_rows = u32::try_from(rg_rows).unwrap();
                let raw = read_unfiltered(&file, &chunk);
                let incoming = incoming_mask_skipping_pages(&offset_index, rg_rows);
                let (poisoned, skipped_pages) =
                    poison_skipped_pages(&file, &offset_index, rg_rows, &incoming);
                assert!(skipped_pages > 0);
                total_pages_poisoned += skipped_pages;

                let predicates: Vec<Predicate<'static>> = match phys {
                    PhysicalType::Boolean => {
                        vec![Predicate::Eq(Value::Boolean(true)), Predicate::IsNull]
                    }
                    PhysicalType::Int32 => vec![
                        Predicate::Gt(Value::Int32(0)),
                        Predicate::IsNull,
                        Predicate::IsNotNull,
                    ],
                    PhysicalType::Int64 => {
                        vec![Predicate::GtEq(Value::Int64(10)), Predicate::IsNull]
                    }
                    PhysicalType::Float => {
                        vec![Predicate::Gt(Value::Float(0.0)), Predicate::IsNotNull]
                    }
                    PhysicalType::Double => {
                        vec![Predicate::Lt(Value::Double(50.0)), Predicate::IsNotNull]
                    }
                    PhysicalType::ByteArray => vec![
                        Predicate::GtEq(Value::ByteArray(b"1")),
                        Predicate::IsNull,
                        Predicate::IsNotNull,
                    ],
                    _ => unreachable!(),
                };

                for pred in &predicates {
                    let (expected_mask, expected_matched) =
                        eval_oracle_mask(&raw, &incoming, pred, |c, r, p| {
                            eval_fixture_value(c, r, phys, p)
                        });
                    let mut mask = incoming.clone();
                    let mut sel = RowSelectionMut::new(&mut mask, total_rows).unwrap();
                    reader.begin(&chunk, &Limits::new(), ReadOptions::new());
                    let progress = reader
                        .filter_indexed(
                            ChunkBytes::new(&poisoned, 0),
                            &mut codecs,
                            &offset_index,
                            rg_rows,
                            pred,
                            &mut sel,
                        )
                        .unwrap();
                    assert_eq!(progress.rows_consumed(), total_rows);
                    assert_eq!(progress.rows_matched(), expected_matched);
                    assert_eq!(progress.stopped(), None);
                    for row in 0..total_rows as usize {
                        assert_eq!(
                            bit_at(&mask, row),
                            bit_at(&expected_mask, row),
                            "{fixture} rg={rg} col={col} pred={pred:?} row={row}"
                        );
                    }
                }
                columns_tested += 1;
            }
        }
    }
    assert!(
        columns_tested >= 10,
        "expected >=10 indexed columns, got {columns_tested}"
    );
    assert!(
        total_pages_poisoned >= 20,
        "expected >=20 poisoned pages, got {total_pages_poisoned}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "integration test covering V1/V2 dictionary and flat sparse-buffer proofs"
)]
fn filter_indexed_dictionary_and_flat_v1_v2_with_sparse_buffer_proof() {
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();

    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        // 1. Dictionary-encoded BYTE_ARRAY with dictionary page before locations[0].
        let vocab = [
            ByteArray::from("alpha"),
            ByteArray::from("beta"),
            ByteArray::from("gamma"),
            ByteArray::from("delta"),
            ByteArray::from("epsilon"),
        ];
        let rows: Vec<Option<ByteArray>> = with_nulls(
            (0..600).map(|i| vocab[i % vocab.len()].clone()).collect(),
            20,
            91,
        );
        let props = WriterProperties::builder()
            .set_writer_version(version)
            .set_compression(Compression::SNAPPY)
            .set_dictionary_enabled(true)
            .set_write_batch_size(50)
            .set_data_page_row_count_limit(100);
        let file = write_file("optional binary s (UTF8)", &[rows], props);
        let opened = open_file(&file);
        let chunk = chunk_at(&opened, 0, 0).unwrap();
        let (oi, rg_rows) = extract_offset_index(&file, &opened, 0, 0).unwrap();
        assert!(oi.page_count() >= 5);
        assert!(
            oi.locations()[0].offset() > chunk.byte_range().start,
            "{version:?}: expected dictionary page before locations[0]"
        );

        let raw = read_unfiltered(&file, &chunk);
        let total_rows = rg_rows as u32;
        let incoming = incoming_mask_skipping_pages(&oi, rg_rows);
        let (poisoned, skipped) = poison_skipped_pages(&file, &oi, rg_rows, &incoming);
        assert!(skipped >= 3);

        for pred in [
            Predicate::Eq(Value::ByteArray(b"gamma")),
            Predicate::In(&[Value::ByteArray(b"alpha"), Value::ByteArray(b"epsilon")]),
            Predicate::Eq(Value::ByteArray(b"not-present")),
            Predicate::IsNull,
            Predicate::IsNotNull,
        ] {
            let (expected_mask, expected_matched) =
                eval_oracle_mask(&raw, &incoming, &pred, |c, r, p| {
                    eval_fixture_value(c, r, PhysicalType::ByteArray, p)
                });
            let mut mask = incoming.clone();
            let mut sel = RowSelectionMut::new(&mut mask, total_rows).unwrap();
            reader.begin(&chunk, &Limits::new(), ReadOptions::new());
            let progress = reader
                .filter_indexed(
                    ChunkBytes::new(&poisoned, 0),
                    &mut codecs,
                    &oi,
                    rg_rows,
                    &pred,
                    &mut sel,
                )
                .unwrap();
            assert_eq!(progress.rows_consumed(), total_rows);
            assert_eq!(progress.rows_matched(), expected_matched);
            assert_eq!(progress.stopped(), None);
            for row in 0..total_rows as usize {
                assert_eq!(bit_at(&mask, row), bit_at(&expected_mask, row));
            }
        }

        // All-zero incoming selection poisons the entire chunk (including dictionary page!).
        let mut all_poisoned = file;
        let range = chunk.byte_range();
        all_poisoned[range.start as usize..range.end as usize].fill(0xFF);
        let mut zero_mask = vec![0_u8; (total_rows as usize).div_ceil(8)];
        let mut zero_sel = RowSelectionMut::new(&mut zero_mask, total_rows).unwrap();
        reader.begin(&chunk, &Limits::new(), ReadOptions::new());
        let zero_progress = reader
            .filter_indexed(
                ChunkBytes::new(&all_poisoned, 0),
                &mut codecs,
                &oi,
                rg_rows,
                &Predicate::Eq(Value::ByteArray(b"alpha")),
                &mut zero_sel,
            )
            .unwrap();
        assert_eq!(zero_progress.rows_consumed(), total_rows);
        assert_eq!(zero_progress.rows_matched(), 0);
        assert_eq!(zero_progress.stopped(), None);

        // 2. Flat PLAIN INT32 (multi-page) with poisoned skipped pages.
        let int_rows = with_nulls(
            sequence(600, 33).map(|i| (i as i32 % 1000) - 300).collect(),
            25,
            34,
        );
        let int_props = WriterProperties::builder()
            .set_writer_version(version)
            .set_compression(Compression::SNAPPY)
            .set_dictionary_enabled(false)
            .set_write_batch_size(50)
            .set_data_page_row_count_limit(100);
        let int_file = write_file("optional int32 x", &[int_rows], int_props);
        let int_opened = open_file(&int_file);
        let int_chunk = chunk_at(&int_opened, 0, 0).unwrap();
        let (int_oi, int_rg_rows) = extract_offset_index(&int_file, &int_opened, 0, 0).unwrap();
        assert!(int_oi.page_count() >= 5);
        let int_raw = read_unfiltered(&int_file, &int_chunk);
        let int_incoming = incoming_mask_skipping_pages(&int_oi, int_rg_rows);
        let (int_poisoned, int_skipped) =
            poison_skipped_pages(&int_file, &int_oi, int_rg_rows, &int_incoming);
        assert!(int_skipped >= 3);

        let pred = Predicate::Between {
            low: Value::Int32(-100),
            high: Value::Int32(100),
        };
        let (expected_mask, expected_matched) =
            eval_oracle_mask(&int_raw, &int_incoming, &pred, |c, r, p| {
                eval_fixture_value(c, r, PhysicalType::Int32, p)
            });
        let mut mask = int_incoming;
        let mut sel = RowSelectionMut::new(&mut mask, int_rg_rows as u32).unwrap();
        reader.begin(&int_chunk, &Limits::new(), ReadOptions::new());
        let int_progress = reader
            .filter_indexed(
                ChunkBytes::new(&int_poisoned, 0),
                &mut codecs,
                &int_oi,
                int_rg_rows,
                &pred,
                &mut sel,
            )
            .unwrap();
        assert_eq!(int_progress.rows_consumed(), int_rg_rows as u32);
        assert_eq!(int_progress.rows_matched(), expected_matched);
        assert_eq!(int_progress.stopped(), None);
        for row in 0..int_rg_rows as usize {
            assert_eq!(bit_at(&mask, row), bit_at(&expected_mask, row));
        }
    }
}

#[test]
fn filter_indexed_rejects_untrusted_offset_index() {
    let rows: Vec<i32> = (0..200).collect();
    let props = WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_compression(Compression::UNCOMPRESSED)
        .set_dictionary_enabled(false)
        .set_write_batch_size(50)
        .set_data_page_row_count_limit(100);
    let file = write_file("required int32 x", &[rows], props);
    let opened = open_file(&file);
    let chunk = chunk_at(&opened, 0, 0).unwrap();
    let (real_oi, rg_rows) = extract_offset_index(&file, &opened, 0, 0).unwrap();
    assert_eq!(real_oi.page_count(), 2);
    let range = chunk.byte_range();
    let loc0 = real_oi.locations()[0];
    let loc1 = real_oi.locations()[1];

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();

    // 1. Out-of-chunk PageLocation -> OffsetIndexOutOfChunk.
    let mut oob_oi = OffsetIndex::new();
    let raw_oob = encode_synthetic_offset_index(&[(range.start - 1, loc0.compressed_size(), 0)]);
    oob_oi.decode(&raw_oob, rg_rows, &Limits::new()).unwrap();
    let mut oob_mask = vec![0xFF_u8; (rg_rows as usize).div_ceil(8)];
    let mut oob_sel = RowSelectionMut::new(&mut oob_mask, rg_rows as u32).unwrap();
    reader.begin(&chunk, &Limits::new(), ReadOptions::new());
    let oob_err = reader
        .filter_indexed(
            ChunkBytes::new(&file, 0),
            &mut codecs,
            &oob_oi,
            rg_rows,
            &Predicate::Gt(Value::Int32(50)),
            &mut oob_sel,
        )
        .unwrap_err();
    assert!(
        matches!(oob_err, ReadError::OffsetIndexOutOfChunk { page: 0, .. }),
        "expected OffsetIndexOutOfChunk, got {oob_err:?}"
    );

    // 2. Lying page_row_range -> OffsetIndexMismatch.
    let mut lying_oi = OffsetIndex::new();
    let raw_lying = encode_synthetic_offset_index(&[
        (loc0.offset(), loc0.compressed_size(), 0),
        (loc1.offset(), loc1.compressed_size(), 85),
    ]);
    lying_oi
        .decode(&raw_lying, rg_rows, &Limits::new())
        .unwrap();
    let mut lying_mask = vec![0xFF_u8; (rg_rows as usize).div_ceil(8)];
    let mut lying_sel = RowSelectionMut::new(&mut lying_mask, rg_rows as u32).unwrap();
    reader.begin(&chunk, &Limits::new(), ReadOptions::new());
    let lying_err = reader
        .filter_indexed(
            ChunkBytes::new(&file, 0),
            &mut codecs,
            &lying_oi,
            rg_rows,
            &Predicate::Gt(Value::Int32(50)),
            &mut lying_sel,
        )
        .unwrap_err();
    assert_eq!(
        lying_err,
        ReadError::OffsetIndexMismatch {
            page: 0,
            expected_rows: 85,
            found_rows: 100,
        }
    );
}

#[test]
fn filter_rejects_dictionary_codes_mode() {
    let rows: Vec<i32> = (0..128).map(|i| i % 8).collect();
    let props = WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_compression(Compression::UNCOMPRESSED)
        .set_dictionary_enabled(true);
    let file = write_file("required int32 x", &[rows], props);
    let opened = open_file(&file);
    let chunk = chunk_at(&opened, 0, 0).unwrap();
    let (oi, rg_rows) = extract_offset_index(&file, &opened, 0, 0).unwrap();
    assert!(chunk.is_dictionary_encoded());

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    let mut mask = vec![0xFF_u8; (rg_rows as usize).div_ceil(8)];
    let mut sel = RowSelectionMut::new(&mut mask, rg_rows as u32).unwrap();

    reader.begin(
        &chunk,
        &Limits::new(),
        ReadOptions::default().with_dictionary_codes(true),
    );
    assert!(reader.is_dictionary_codes());
    assert_eq!(
        reader.filter(
            ChunkBytes::new(&file, 0),
            &mut codecs,
            &Predicate::Eq(Value::Int32(3)),
            &mut sel,
        ),
        Err(ReadError::Unsupported(Unsupported::DictionaryCodesFilter))
    );
    assert_eq!(
        reader.filter_indexed(
            ChunkBytes::new(&file, 0),
            &mut codecs,
            &oi,
            rg_rows,
            &Predicate::Eq(Value::Int32(3)),
            &mut sel,
        ),
        Err(ReadError::Unsupported(Unsupported::DictionaryCodesFilter))
    );
}

#[test]
fn filter_staged_oversized_byte_array_retries_single_row() {
    // One > 64 KiB string followed by 150 more strings in a single page, exercising both
    // PLAIN and DELTA_BYTE_ARRAY staged 1-row retry without allocating for the whole page.
    let huge = vec![b'z'; 80 * 1024];
    let target = b"match-after-huge".to_vec();
    let mut rows: Vec<ByteArray> = Vec::with_capacity(160);
    rows.push(ByteArray::from(b"aaa-before".to_vec()));
    rows.push(ByteArray::from(huge.clone()));
    for i in 0..150_usize {
        if i % 30 == 7 {
            rows.push(ByteArray::from(target.clone()));
        } else {
            rows.push(ByteArray::from(
                format!("prefix-filler-{i:04}-{}", "x".repeat(512)).into_bytes(),
            ));
        }
    }

    for (version, encoding) in [
        (WriterVersion::PARQUET_1_0, Encoding::PLAIN),
        (WriterVersion::PARQUET_2_0, Encoding::DELTA_BYTE_ARRAY),
    ] {
        let props = WriterProperties::builder()
            .set_writer_version(version)
            .set_compression(Compression::UNCOMPRESSED)
            .set_dictionary_enabled(false)
            .set_encoding(encoding)
            .set_data_page_size_limit(2 * 1024 * 1024)
            .set_data_page_row_count_limit(10_000);
        let file = write_file("required binary s", &[rows.clone()], props);
        let chunk = first_chunk(&file);
        let row_count = u32::try_from(rows.len()).unwrap();

        let mut reader = ColumnReader::new();
        let mut codecs = Codecs::new();

        // Predicate matching the oversized string itself.
        let mut mask_huge = vec![0xFF_u8; (row_count as usize).div_ceil(8)];
        let mut sel_huge = RowSelectionMut::new(&mut mask_huge, row_count).unwrap();
        reader.begin(&chunk, &Limits::new(), ReadOptions::new());
        let progress = reader
            .filter(
                ChunkBytes::new(&file, 0),
                &mut codecs,
                &Predicate::Eq(Value::ByteArray(&huge)),
                &mut sel_huge,
            )
            .unwrap();
        assert_eq!(progress.rows_consumed(), row_count, "{encoding:?}");
        assert_eq!(progress.rows_matched(), 1, "{encoding:?}");
        assert_eq!(progress.stopped(), None, "{encoding:?}");
        for r in 0..row_count as usize {
            assert_eq!(bit_at(&mask_huge, r), r == 1, "{encoding:?} row {r}");
        }

        // Predicate matching strings after the oversized string.
        let mut mask_after = vec![0xFF_u8; (row_count as usize).div_ceil(8)];
        let mut sel_after = RowSelectionMut::new(&mut mask_after, row_count).unwrap();
        reader.begin(&chunk, &Limits::new(), ReadOptions::new());
        let progress_after = reader
            .filter(
                ChunkBytes::new(&file, 0),
                &mut codecs,
                &Predicate::Eq(Value::ByteArray(&target)),
                &mut sel_after,
            )
            .unwrap();
        assert_eq!(progress_after.rows_consumed(), row_count, "{encoding:?}");
        assert_eq!(progress_after.rows_matched(), 5, "{encoding:?}");
        assert_eq!(progress_after.stopped(), None, "{encoding:?}");
        for r in 0..row_count as usize {
            let expected = r >= 2 && (r - 2) % 30 == 7;
            assert_eq!(bit_at(&mask_after, r), expected, "{encoding:?} row {r}");
        }
    }
}

fn read_compact_varint(buf: &[u8], pos: &mut usize) -> u64 {
    let mut out = 0_u64;
    let mut shift = 0_u32;
    loop {
        let b = buf[*pos];
        *pos += 1;
        out |= u64::from(b & 0x7F) << shift;
        if b & 0x80 == 0 {
            return out;
        }
        shift += 7;
    }
}

fn read_compact_zigzag(buf: &[u8], pos: &mut usize) -> i64 {
    let u = read_compact_varint(buf, pos);
    (u >> 1).cast_signed() ^ -((u & 1).cast_signed())
}

fn skip_compact_value(buf: &[u8], pos: &mut usize, wire_type: u8) {
    match wire_type {
        1 | 2 => {}
        3 => *pos += 1,
        4..=6 => {
            let _ = read_compact_varint(buf, pos);
        }
        7 => *pos += 8,
        8 => {
            let len = usize::try_from(read_compact_varint(buf, pos)).unwrap();
            *pos += len;
        }
        9 | 10 => {
            let h = buf[*pos];
            *pos += 1;
            let elem = h & 0x0F;
            let count = if (h >> 4) == 0x0F {
                usize::try_from(read_compact_varint(buf, pos)).unwrap()
            } else {
                usize::from(h >> 4)
            };
            for _ in 0..count {
                skip_compact_value(buf, pos, elem);
            }
        }
        12 => loop {
            let b = buf[*pos];
            *pos += 1;
            if b == 0 {
                return;
            }
            let wt = b & 0x0F;
            if (b >> 4) == 0 {
                let _ = read_compact_zigzag(buf, pos);
            }
            skip_compact_value(buf, pos, wt);
        },
        other => panic!("unexpected thrift wire type {other}"),
    }
}

/// Minimal Parquet Thrift Compact `PageHeader` parser returning
/// `(page_type, header_len, compressed_size, v2_levels_len)`.
fn parse_test_page_header(buf: &[u8]) -> (i32, usize, usize, usize) {
    let mut pos = 0_usize;
    let mut field_id = 0_i16;
    let mut page_type = -1_i32;
    let mut compressed_size = 0_usize;
    let mut v2_levels_len = 0_usize;
    loop {
        let b = buf[pos];
        pos += 1;
        if b == 0 {
            return (page_type, pos, compressed_size, v2_levels_len);
        }
        let wire_type = b & 0x0F;
        let delta = i16::from(b >> 4);
        field_id = if delta == 0 {
            i16::try_from(read_compact_zigzag(buf, &mut pos)).unwrap()
        } else {
            field_id + delta
        };
        match (field_id, wire_type) {
            (1, 5) => page_type = i32::try_from(read_compact_zigzag(buf, &mut pos)).unwrap(),
            (3, 5) => {
                compressed_size = usize::try_from(read_compact_zigzag(buf, &mut pos)).unwrap();
            }
            (8, 12) => {
                let mut sub_id = 0_i16;
                loop {
                    let sb = buf[pos];
                    pos += 1;
                    if sb == 0 {
                        break;
                    }
                    let swire = sb & 0x0F;
                    let sdelta = i16::from(sb >> 4);
                    sub_id = if sdelta == 0 {
                        i16::try_from(read_compact_zigzag(buf, &mut pos)).unwrap()
                    } else {
                        sub_id + sdelta
                    };
                    if (sub_id == 5 || sub_id == 6) && swire == 5 {
                        v2_levels_len +=
                            usize::try_from(read_compact_zigzag(buf, &mut pos)).unwrap();
                    } else {
                        skip_compact_value(buf, &mut pos, swire);
                    }
                }
            }
            _ => skip_compact_value(buf, &mut pos, wire_type),
        }
    }
}

#[test]
fn filter_v2_nullness_skips_dictionary_and_value_decompression() {
    let rows: Vec<i32> = (0..1_200).map(|i| (i % 17) * 10 - 80).collect();
    let nullable = nullable_rows(&rows, 409);

    for compression in [
        Compression::LZ4_RAW,
        Compression::ZSTD(parquet::basic::ZstdLevel::default()),
    ] {
        let props = WriterProperties::builder()
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_compression(compression)
            .set_dictionary_enabled(true)
            .set_write_batch_size(128)
            .set_data_page_row_count_limit(256)
            .set_data_page_size_limit(2 * 1024);
        let file = write_file("optional int32 a", std::slice::from_ref(&nullable), props);
        let chunk = first_chunk(&file);
        assert!(chunk.is_dictionary_encoded(), "{compression:?}");
        let oracle = read_unfiltered(&file, &chunk);

        // Overwrite BOTH the dictionary page body AND the compressed value bytes of
        // every V2 data page with `0xFF`, leaving only page headers and uncompressed
        // V2 definition levels intact.
        let mut poisoned = file.clone();
        let range = chunk.byte_range();
        let mut pos = usize::try_from(range.start).unwrap();
        let end = usize::try_from(range.end).unwrap();
        let mut dict_pages_poisoned = 0_u32;
        let mut v2_pages_poisoned = 0_u32;
        while pos < end {
            let (page_type, header_len, compressed_size, levels_len) =
                parse_test_page_header(&file[pos..end]);
            let body_start = pos + header_len;
            let body_end = body_start + compressed_size;
            if page_type == 2 {
                poisoned[body_start..body_end].fill(0xFF);
                dict_pages_poisoned += 1;
            } else if page_type == 3 {
                assert!(body_start + levels_len < body_end, "{compression:?}");
                poisoned[body_start + levels_len..body_end].fill(0xFF);
                v2_pages_poisoned += 1;
            }
            pos = body_end;
        }
        assert_eq!(dict_pages_poisoned, 1, "{compression:?}");
        assert!(v2_pages_poisoned >= 2, "{compression:?}");

        let row_count = oracle.row_count;
        let full_mask = vec![0xFF_u8; (row_count as usize).div_ceil(8)];
        let mut reader = ColumnReader::new();
        let mut codecs = Codecs::new();

        for pred in [Predicate::IsNull, Predicate::IsNotNull] {
            let (expected_mask, expected_matched) =
                eval_oracle_mask(&oracle, &full_mask, &pred, |_, _, _| unreachable!());
            let mut mask = full_mask.clone();
            let mut sel = RowSelectionMut::new(&mut mask, row_count).unwrap();
            reader.begin(&chunk, &Limits::new(), ReadOptions::new());
            let progress = reader
                .filter(ChunkBytes::new(&poisoned, 0), &mut codecs, &pred, &mut sel)
                .unwrap();
            assert_eq!(
                progress.rows_consumed(),
                row_count,
                "{compression:?} {pred:?}"
            );
            assert_eq!(
                progress.rows_matched(),
                expected_matched,
                "{compression:?} {pred:?}"
            );
            assert_eq!(progress.stopped(), None, "{compression:?} {pred:?}");
            for r in 0..row_count as usize {
                assert_eq!(
                    bit_at(&mask, r),
                    bit_at(&expected_mask, r),
                    "{compression:?} {pred:?} row {r}"
                );
            }
        }

        // Confirm the poisoned bytes actually fail a value predicate (dictionary load).
        let mut err_mask = full_mask;
        let mut err_sel = RowSelectionMut::new(&mut err_mask, row_count).unwrap();
        reader.begin(&chunk, &Limits::new(), ReadOptions::new());
        assert!(
            reader
                .filter(
                    ChunkBytes::new(&poisoned, 0),
                    &mut codecs,
                    &Predicate::Eq(Value::Int32(0)),
                    &mut err_sel,
                )
                .is_err(),
            "{compression:?}: value predicate should fail on poisoned dictionary/values"
        );
    }
}

#[test]
fn filter_large_in_sets_numeric_match_oracle() {
    // 1. INT32 with 200-element unsorted IN set (including duplicates).
    let int_rows: Vec<i32> = (0..1_000).map(|i| (i * 13) % 500 - 250).collect();
    let int_in: Vec<Value<'_>> = (0..200_i32)
        .map(|i| Value::Int32(((i * 37) % 150) * 2 - 150))
        .collect();
    for props in [
        properties(Compression::UNCOMPRESSED).set_encoding(Encoding::PLAIN),
        dict_props(Compression::SNAPPY, WriterVersion::PARQUET_2_0),
    ] {
        let file = write_file("optional int32 a", &[nullable_rows(&int_rows, 501)], props);
        let chunk = first_chunk(&file);
        let col = read_unfiltered(&file, &chunk);
        assert_filter_matches_oracle(&file, &chunk, &col, &[Predicate::In(&int_in)], |c, r, p| {
            let val = i32::from_le_bytes(c.values[r * 4..r * 4 + 4].try_into().unwrap());
            eval_ord_predicate(val, p, |v| match v {
                Value::Int32(n) => n,
                _ => unreachable!(),
            })
        });
    }

    // 2. FLOAT with 200-element IN set containing ±0.0, NaN, ±inf, and duplicates.
    let float_rows: Vec<f32> = (0..1_000_i16)
        .map(|i| match i % 10 {
            0 => -0.0_f32,
            1 => 0.0_f32,
            2 => f32::NAN,
            3 => f32::NEG_INFINITY,
            4 => f32::INFINITY,
            _ => f32::from(i % 250 - 125),
        })
        .collect();
    let mut float_in: Vec<Value<'_>> = (0..195_i16)
        .map(|i| Value::Float(f32::from((i * 29) % 180 - 90)))
        .collect();
    float_in.push(Value::Float(-0.0_f32));
    float_in.push(Value::Float(f32::NAN));
    float_in.push(Value::Float(f32::NEG_INFINITY));
    float_in.push(Value::Float(f32::INFINITY));
    float_in.push(Value::Float(f32::NAN));
    assert_eq!(float_in.len(), 200);
    for props in [
        properties(Compression::UNCOMPRESSED).set_encoding(Encoding::PLAIN),
        dict_props(Compression::SNAPPY, WriterVersion::PARQUET_2_0),
    ] {
        let file = write_file(
            "optional float a",
            &[nullable_rows(&float_rows, 503)],
            props,
        );
        let chunk = first_chunk(&file);
        let col = read_unfiltered(&file, &chunk);
        assert_filter_matches_oracle(
            &file,
            &chunk,
            &col,
            &[Predicate::In(&float_in)],
            |c, r, p| {
                let val = f32::from_le_bytes(c.values[r * 4..r * 4 + 4].try_into().unwrap());
                eval_ord_predicate(val, p, |v| match v {
                    Value::Float(f) => f,
                    _ => unreachable!(),
                })
            },
        );
    }
}

#[test]
fn filter_large_in_sets_decimal_and_bytes_match_oracle() {
    // 3. DECIMAL128 (FLBA(10)) with 200-element IN set.
    let dec_rows: Vec<FixedLenByteArray> = (0..900_i128)
        .map(|i| {
            let v = ((i * 19) % 400) - 200;
            FixedLenByteArray::from(v.to_be_bytes()[6..16].to_vec())
        })
        .collect();
    let dec_lits: Vec<[u8; 10]> = (0..200_i128)
        .map(|i| {
            let v = ((i * 31) % 300) - 150;
            v.to_be_bytes()[6..16].try_into().unwrap()
        })
        .collect();
    let dec_in: Vec<Value<'_>> = dec_lits
        .iter()
        .map(|b| Value::FixedLenByteArray(b.as_slice()))
        .collect();
    for props in [
        properties(Compression::UNCOMPRESSED).set_encoding(Encoding::PLAIN),
        dict_props(Compression::SNAPPY, WriterVersion::PARQUET_2_0),
    ] {
        let file = write_file(
            "optional fixed_len_byte_array(10) a (DECIMAL(20, 2))",
            &[nullable_rows(&dec_rows, 509)],
            props,
        );
        let chunk = first_chunk(&file);
        let col = read_unfiltered(&file, &chunk);
        assert_filter_matches_oracle(&file, &chunk, &col, &[Predicate::In(&dec_in)], |c, r, p| {
            let val = i128::from_le_bytes(c.values[r * 16..r * 16 + 16].try_into().unwrap());
            eval_ord_predicate(val, p, |v| match v {
                Value::FixedLenByteArray(b) => decimal128_from_be(b),
                _ => unreachable!(),
            })
        });
    }

    // 4. BYTE_ARRAY with 200-element IN set (including empty string & duplicates).
    let str_rows: Vec<ByteArray> = (0..1_000_usize)
        .map(|i| {
            if i % 50 == 0 {
                ByteArray::from("")
            } else {
                ByteArray::from(format!("key-{:04}", (i * 17) % 350).as_str())
            }
        })
        .collect();
    let str_lits: Vec<String> = (0..200_usize)
        .map(|i| {
            if i == 0 || i == 100 {
                String::new()
            } else {
                format!("key-{:04}", (i * 43) % 300)
            }
        })
        .collect();
    let str_in: Vec<Value<'_>> = str_lits.iter().map(|s| Value::from(s.as_str())).collect();
    for props in [
        properties(Compression::UNCOMPRESSED).set_encoding(Encoding::PLAIN),
        dict_props(Compression::SNAPPY, WriterVersion::PARQUET_2_0),
    ] {
        let file = write_file(
            "optional binary a (UTF8)",
            &[nullable_rows(&str_rows, 521)],
            props,
        );
        let chunk = first_chunk(&file);
        let col = read_unfiltered(&file, &chunk);
        assert_filter_matches_oracle(&file, &chunk, &col, &[Predicate::In(&str_in)], |c, r, p| {
            let start = i32::from_le_bytes(c.offsets[r * 4..r * 4 + 4].try_into().unwrap())
                .cast_unsigned() as usize;
            let end = i32::from_le_bytes(c.offsets[(r + 1) * 4..(r + 2) * 4].try_into().unwrap())
                .cast_unsigned() as usize;
            eval_bytes_predicate(&c.values[start..end], p)
        });
    }
}

fn string_pattern_fixture() -> Vec<Option<ByteArray>> {
    let raw_rows: &[Option<&str>] = &[
        Some("https://shop.example.com/checkout/cart"),
        Some("HTTPS://SHOP.EXAMPLE.COM/CHECKOUT/PAY"),
        Some("https://shop.example.com/products/4410"),
        Some("caf\u{00e9}_100%"),
        Some("caf\u{00e9}_200_ok"),
        None,
        Some(""),
        Some("alpha"),
        Some("ALPHA"),
        Some("beta"),
    ];
    let mut expanded = Vec::with_capacity(raw_rows.len() * 40);
    for _ in 0..40 {
        for &r in raw_rows {
            expanded.push(r.map(ByteArray::from));
        }
    }
    expanded
}

fn check_string_pattern_cases(
    expanded: &[Option<ByteArray>],
    cases: &[(&str, Predicate<'_>, fn(&str) -> bool)],
) {
    let row_count = expanded.len();
    for props in [
        properties(Compression::UNCOMPRESSED).set_encoding(Encoding::PLAIN),
        dict_props(Compression::SNAPPY, WriterVersion::PARQUET_2_0),
    ] {
        let file = write_file("optional binary a (UTF8)", &[expanded.to_vec()], props);
        let chunk = first_chunk(&file);
        let mut reader = ColumnReader::new();
        let mut codecs = Codecs::new();

        for &(label, pred, oracle) in cases {
            let mut mask = vec![0xFF_u8; row_count.div_ceil(8)];
            let mut sel = RowSelectionMut::new(&mut mask, row_count as u32).unwrap();
            reader.begin(&chunk, &Limits::new(), ReadOptions::new());
            let prog = reader
                .filter(ChunkBytes::new(&file, 0), &mut codecs, &pred, &mut sel)
                .unwrap();
            assert_eq!(prog.rows_consumed(), row_count as u32, "{label}");
            assert_eq!(prog.stopped(), None, "{label}");

            let mut expected_matched = 0_u32;
            for (r, opt) in expanded.iter().enumerate() {
                let expected = opt
                    .as_ref()
                    .and_then(|b| std::str::from_utf8(b.data()).ok())
                    .is_some_and(oracle);
                assert_eq!(
                    bit_at(sel.as_ref().bytes(), r),
                    expected,
                    "{label}: row {r}"
                );
                expected_matched += u32::from(expected);
            }
            assert_eq!(prog.rows_matched(), expected_matched, "{label}");
        }
    }
}

#[test]
fn filter_string_patterns_plain_and_dict() {
    let expanded = string_pattern_fixture();
    let cases: &[(&str, Predicate<'_>, fn(&str) -> bool)] = &[
        (
            "starts_with_cs",
            Predicate::StartsWith {
                prefix: b"https://shop.example.com/checkout/",
                ignore_ascii_case: false,
            },
            |s| s.starts_with("https://shop.example.com/checkout/"),
        ),
        (
            "starts_with_ci",
            Predicate::StartsWith {
                prefix: b"https://shop.example.com/checkout/",
                ignore_ascii_case: true,
            },
            |s| {
                s.to_ascii_lowercase()
                    .starts_with("https://shop.example.com/checkout/")
            },
        ),
        (
            "ends_with_cs",
            Predicate::EndsWith {
                suffix: b"/cart",
                ignore_ascii_case: false,
            },
            |s| s.ends_with("/cart"),
        ),
        (
            "ends_with_ci",
            Predicate::EndsWith {
                suffix: b"/pay",
                ignore_ascii_case: true,
            },
            |s| s.to_ascii_lowercase().ends_with("/pay"),
        ),
        (
            "contains_cs",
            Predicate::Contains {
                needle: b"checkout",
                ignore_ascii_case: false,
            },
            |s| s.contains("checkout"),
        ),
        (
            "contains_ci",
            Predicate::Contains {
                needle: b"CHECKOUT",
                ignore_ascii_case: true,
            },
            |s| s.to_ascii_lowercase().contains("checkout"),
        ),
    ];
    check_string_pattern_cases(&expanded, cases);
}

#[test]
fn filter_like_and_ascii_case_insensitive_plain_and_dict() {
    let expanded = string_pattern_fixture();
    let in_ci_set: [&[u8]; 2] = [b"alpha", b"BETA"];
    let cases: &[(&str, Predicate<'_>, fn(&str) -> bool)] = &[
        (
            "like_prefix",
            Predicate::Like {
                pattern: b"https://shop.example.com/products/%",
                ignore_ascii_case: false,
            },
            |s| s.starts_with("https://shop.example.com/products/"),
        ),
        (
            "like_utf8_underscore_and_escape",
            Predicate::Like {
                pattern: b"caf__100\\%",
                ignore_ascii_case: false,
            },
            |s| s == "caf\u{00e9}_100%",
        ),
        (
            "like_multi_wildcard_ci",
            Predicate::Like {
                pattern: b"https://%example%/checkout/%",
                ignore_ascii_case: true,
            },
            |s| {
                let l = s.to_ascii_lowercase();
                l.starts_with("https://") && l.contains("example") && l.contains("/checkout/")
            },
        ),
        (
            "like_all_pct",
            Predicate::Like {
                pattern: b"%%",
                ignore_ascii_case: false,
            },
            |_| true,
        ),
        ("eq_ci", Predicate::EqIgnoreAsciiCase(b"alpha"), |s| {
            s.eq_ignore_ascii_case("alpha")
        }),
        ("ne_ci", Predicate::NotEqIgnoreAsciiCase(b"alpha"), |s| {
            !s.eq_ignore_ascii_case("alpha")
        }),
        ("in_ci", Predicate::InIgnoreAsciiCase(&in_ci_set), |s| {
            s.eq_ignore_ascii_case("alpha") || s.eq_ignore_ascii_case("beta")
        }),
        ("in_ci_empty", Predicate::InIgnoreAsciiCase(&[]), |_| false),
    ];
    check_string_pattern_cases(&expanded, cases);

    // String pattern predicate on INT32 returns PredicateTypeMismatch.
    let int_rows: Vec<Option<i32>> = vec![Some(1), Some(2), None];
    let int_file = write_file(
        "optional int32 a",
        &[int_rows],
        properties(Compression::UNCOMPRESSED).set_encoding(Encoding::PLAIN),
    );
    let int_chunk = first_chunk(&int_file);
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    let mut mask = vec![0xFF_u8; 1];
    let mut sel = RowSelectionMut::new(&mut mask, 3).unwrap();
    reader.begin(&int_chunk, &Limits::new(), ReadOptions::new());
    let err = reader
        .filter(
            ChunkBytes::new(&int_file, 0),
            &mut codecs,
            &Predicate::StartsWith {
                prefix: b"abc",
                ignore_ascii_case: false,
            },
            &mut sel,
        )
        .unwrap_err();
    assert!(matches!(err, ReadError::PredicateTypeMismatch { .. }));
}

#[test]
fn filter_encoded_pushdown_toggle_matches_materialized_across_dict_and_rle_bool() {
    assert!(ReadOptions::new().encoded_pushdown());
    assert!(
        !ReadOptions::new()
            .with_encoded_pushdown(false)
            .encoded_pushdown()
    );

    // Dictionary-encoded nullable INT32 exercising AllFalse, AllTrue, SingleCode, Bitset,
    // and sparse incoming selection with all-zero 256-row gaps.
    let int_rows: Vec<i32> = (0..1_200).map(|i| i % 25).collect();
    let int_file = write_file(
        "optional int32 a",
        &[nullable_rows(&int_rows, 701)],
        dict_props(Compression::SNAPPY, WriterVersion::PARQUET_2_0),
    );
    let int_chunk = first_chunk(&int_file);
    let in_vals = [Value::Int32(3), Value::Int32(11), Value::Int32(24)];
    let int_preds = [
        Predicate::Eq(Value::Int32(999)), // AllFalse
        Predicate::Lt(Value::Int32(100)), // AllTrue
        Predicate::Eq(Value::Int32(7)),   // SingleCode
        Predicate::Between {
            low: Value::Int32(4),
            high: Value::Int32(12),
        }, // Bitset
        Predicate::In(&in_vals),          // Bitset
        Predicate::IsNull,
        Predicate::IsNotNull,
    ];
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    let mut sparse_init = vec![0_u8; 1_200_usize.div_ceil(8)];
    // Leave rows 256..512 completely unselected to exercise all-zero block skipping.
    for r in (0..256).chain(512..900).step_by(3) {
        sparse_init[r / 8] |= 1_u8 << (r % 8);
    }

    for pred in &int_preds {
        let mut mask_on = sparse_init.clone();
        let mut mask_off = sparse_init.clone();
        let mut sel_on = RowSelectionMut::new(&mut mask_on, 1_200).unwrap();
        let mut sel_off = RowSelectionMut::new(&mut mask_off, 1_200).unwrap();

        reader.begin(
            &int_chunk,
            &Limits::new(),
            ReadOptions::new().with_encoded_pushdown(true),
        );
        let prog_on = reader
            .filter(
                ChunkBytes::new(&int_file, 0),
                &mut codecs,
                pred,
                &mut sel_on,
            )
            .unwrap();

        reader.begin(
            &int_chunk,
            &Limits::new(),
            ReadOptions::new().with_encoded_pushdown(false),
        );
        let prog_off = reader
            .filter(
                ChunkBytes::new(&int_file, 0),
                &mut codecs,
                pred,
                &mut sel_off,
            )
            .unwrap();

        assert_eq!(prog_on.rows_consumed(), prog_off.rows_consumed());
        assert_eq!(prog_on.rows_matched(), prog_off.rows_matched());
        assert_eq!(mask_on, mask_off, "mismatch for {pred:?}");
    }
}

#[test]
fn filter_encoded_pushdown_toggle_matches_materialized_rle_bool() {
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    // RLE BOOLEAN (V2) parity between encoded_pushdown(true) and encoded_pushdown(false).
    let bool_rows: Vec<bool> = (0..1_000).map(|i| (i / 37) % 2 == 0).collect();
    let bool_file = write_file(
        "optional boolean a",
        &[nullable_rows(&bool_rows, 709)],
        properties(Compression::UNCOMPRESSED)
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_encoding(Encoding::RLE),
    );
    let bool_chunk = first_chunk(&bool_file);
    for target in [false, true] {
        let pred = Predicate::Eq(Value::Boolean(target));
        let mut mask_on = vec![0xFF_u8; 1_000_usize.div_ceil(8)];
        let mut mask_off = mask_on.clone();
        let mut sel_on = RowSelectionMut::new(&mut mask_on, 1_000).unwrap();
        let mut sel_off = RowSelectionMut::new(&mut mask_off, 1_000).unwrap();

        reader.begin(
            &bool_chunk,
            &Limits::new(),
            ReadOptions::new().with_encoded_pushdown(true),
        );
        let prog_on = reader
            .filter(
                ChunkBytes::new(&bool_file, 0),
                &mut codecs,
                &pred,
                &mut sel_on,
            )
            .unwrap();

        reader.begin(
            &bool_chunk,
            &Limits::new(),
            ReadOptions::new().with_encoded_pushdown(false),
        );
        let prog_off = reader
            .filter(
                ChunkBytes::new(&bool_file, 0),
                &mut codecs,
                &pred,
                &mut sel_off,
            )
            .unwrap();

        assert_eq!(prog_on.rows_matched(), prog_off.rows_matched());
        assert_eq!(
            mask_on, mask_off,
            "RLE boolean mismatch for target={target}"
        );
    }
}

#[test]
fn filter_encoded_pushdown_toggle_matches_materialized_plain_int32() {
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();

    // 1. PLAIN INT32 (nullable + sparse incoming selection).
    let int_rows: Vec<i32> = (0..1_000).map(|i| (i * 17) % 100 - 50).collect();
    let int_file = write_file(
        "optional int32 a",
        &[nullable_rows(&int_rows, 307)],
        properties(Compression::UNCOMPRESSED)
            .set_dictionary_enabled(false)
            .set_encoding(Encoding::PLAIN),
    );
    let int_chunk = first_chunk(&int_file);
    let in_vals = [Value::Int32(-20), Value::Int32(0), Value::Int32(33)];
    let int_preds = [
        Predicate::Eq(Value::Int32(0)),
        Predicate::GtEq(Value::Int32(10)),
        Predicate::Between {
            low: Value::Int32(-10),
            high: Value::Int32(15),
        },
        Predicate::In(&in_vals),
    ];
    let mut sparse_init = vec![0_u8; 1_000_usize.div_ceil(8)];
    for row in (0..1_000).step_by(7) {
        sparse_init[row >> 3] |= 1_u8 << (row & 7);
    }
    for pred in &int_preds {
        let mut mask_on = sparse_init.clone();
        let mut mask_off = sparse_init.clone();
        let mut sel_on = RowSelectionMut::new(&mut mask_on, 1_000).unwrap();
        let mut sel_off = RowSelectionMut::new(&mut mask_off, 1_000).unwrap();
        reader.begin(
            &int_chunk,
            &Limits::new(),
            ReadOptions::new().with_encoded_pushdown(true),
        );
        let prog_on = reader
            .filter(
                ChunkBytes::new(&int_file, 0),
                &mut codecs,
                pred,
                &mut sel_on,
            )
            .unwrap();
        reader.begin(
            &int_chunk,
            &Limits::new(),
            ReadOptions::new().with_encoded_pushdown(false),
        );
        let prog_off = reader
            .filter(
                ChunkBytes::new(&int_file, 0),
                &mut codecs,
                pred,
                &mut sel_off,
            )
            .unwrap();
        assert_eq!(prog_on.rows_matched(), prog_off.rows_matched());
        assert_eq!(mask_on, mask_off, "PLAIN int32 mismatch for {pred:?}");
    }
}

#[test]
fn filter_encoded_pushdown_toggle_matches_materialized_plain_boolean() {
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();

    // PLAIN BOOLEAN (V1, nullable, both true/false, odd bit offset via slice_mut).
    let bool_rows: Vec<bool> = (0..600).map(|i| (i * 13 + 3) % 5 < 2).collect();
    let bool_file = write_file(
        "optional boolean a",
        &[nullable_rows(&bool_rows, 503)],
        properties(Compression::UNCOMPRESSED)
            .set_writer_version(WriterVersion::PARQUET_1_0)
            .set_encoding(Encoding::PLAIN),
    );
    let bool_chunk = first_chunk(&bool_file);
    for target in [false, true] {
        let pred = Predicate::Eq(Value::Boolean(target));
        let mut mask_on = vec![0xFF_u8; 608_usize.div_ceil(8)];
        let mut mask_off = mask_on.clone();
        let mut full_on = RowSelectionMut::new(&mut mask_on, 608).unwrap();
        let mut full_off = RowSelectionMut::new(&mut mask_off, 608).unwrap();
        let mut sel_on = full_on.slice_mut(3, 600).unwrap();
        let mut sel_off = full_off.slice_mut(3, 600).unwrap();
        reader.begin(
            &bool_chunk,
            &Limits::new(),
            ReadOptions::new().with_encoded_pushdown(true),
        );
        let prog_on = reader
            .filter(
                ChunkBytes::new(&bool_file, 0),
                &mut codecs,
                &pred,
                &mut sel_on,
            )
            .unwrap();
        reader.begin(
            &bool_chunk,
            &Limits::new(),
            ReadOptions::new().with_encoded_pushdown(false),
        );
        let prog_off = reader
            .filter(
                ChunkBytes::new(&bool_file, 0),
                &mut codecs,
                &pred,
                &mut sel_off,
            )
            .unwrap();
        assert_eq!(prog_on.rows_matched(), prog_off.rows_matched());
        assert_eq!(
            mask_on, mask_off,
            "PLAIN boolean mismatch for target={target}"
        );
    }
}

#[test]
fn filter_encoded_pushdown_toggle_matches_materialized_plain_byte_array() {
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();

    // PLAIN BYTE_ARRAY (nullable, sparse selection, patterns, >64 KiB string).
    let huge = format!("ALPHA_{}_OMEGA", "x".repeat(70_000));
    let str_rows: Vec<ByteArray> = (0..400)
        .map(|i| {
            if i == 137 {
                ByteArray::from(huge.as_str())
            } else {
                ByteArray::from(format!("row_{i:04}_Tag{}", i % 7).as_str())
            }
        })
        .collect();
    let str_file = write_file(
        "optional binary a (STRING)",
        &[nullable_rows(&str_rows, 809)],
        properties(Compression::UNCOMPRESSED)
            .set_dictionary_enabled(false)
            .set_encoding(Encoding::PLAIN),
    );
    let str_chunk = first_chunk(&str_file);
    let str_in = [
        Value::ByteArray(b"row_0007_Tag0"),
        Value::ByteArray(b"row_0140_Tag0"),
    ];
    let str_preds = [
        Predicate::StartsWith {
            prefix: b"ALPHA_",
            ignore_ascii_case: false,
        },
        Predicate::Contains {
            needle: b"tag3",
            ignore_ascii_case: true,
        },
        Predicate::Like {
            pattern: b"row_01__\\_Tag%",
            ignore_ascii_case: false,
        },
        Predicate::In(&str_in),
        Predicate::EqIgnoreAsciiCase(b"ROW_0014_TAG0"),
    ];
    let mut str_sparse = vec![0_u8; 400_usize.div_ceil(8)];
    for row in (0..400).step_by(3) {
        str_sparse[row >> 3] |= 1_u8 << (row & 7);
    }
    str_sparse[137 / 8] |= 1_u8 << (137 % 8);
    for pred in &str_preds {
        let mut mask_on = str_sparse.clone();
        let mut mask_off = str_sparse.clone();
        let mut sel_on = RowSelectionMut::new(&mut mask_on, 400).unwrap();
        let mut sel_off = RowSelectionMut::new(&mut mask_off, 400).unwrap();
        reader.begin(
            &str_chunk,
            &Limits::new(),
            ReadOptions::new().with_encoded_pushdown(true),
        );
        let prog_on = reader
            .filter(
                ChunkBytes::new(&str_file, 0),
                &mut codecs,
                pred,
                &mut sel_on,
            )
            .unwrap();
        reader.begin(
            &str_chunk,
            &Limits::new(),
            ReadOptions::new().with_encoded_pushdown(false),
        );
        let prog_off = reader
            .filter(
                ChunkBytes::new(&str_file, 0),
                &mut codecs,
                pred,
                &mut sel_off,
            )
            .unwrap();
        assert_eq!(prog_on.rows_matched(), prog_off.rows_matched());
        assert_eq!(mask_on, mask_off, "PLAIN byte_array mismatch for {pred:?}");
    }
}

/// Differential oracle verifying `ReadOptions::with_encoded_pushdown(true)` produces
/// bit-identical selection masks and match counts to `with_encoded_pushdown(false)`.
fn assert_pushdown_matches_materialized(
    reader: &mut ColumnReader,
    codecs: &mut Codecs,
    file: &[u8],
    chunk: &Chunk,
    pred: &Predicate<'_>,
    init_mask: &[u8],
    label: &str,
) {
    let row_count = u32::try_from(chunk.value_count()).unwrap();
    let mut mask_on = init_mask.to_vec();
    let mut mask_off = init_mask.to_vec();
    let mut sel_on = RowSelectionMut::new(&mut mask_on, row_count).unwrap();
    let mut sel_off = RowSelectionMut::new(&mut mask_off, row_count).unwrap();
    reader.begin(
        chunk,
        &Limits::new(),
        ReadOptions::new().with_encoded_pushdown(true),
    );
    let prog_on = reader
        .filter(ChunkBytes::new(file, 0), codecs, pred, &mut sel_on)
        .unwrap();
    reader.begin(
        chunk,
        &Limits::new(),
        ReadOptions::new().with_encoded_pushdown(false),
    );
    let prog_off = reader
        .filter(ChunkBytes::new(file, 0), codecs, pred, &mut sel_off)
        .unwrap();
    assert_eq!(prog_on.rows_matched(), prog_off.rows_matched(), "{label}");
    assert_eq!(mask_on, mask_off, "{label}");
}

#[test]
fn filter_encoded_pushdown_toggle_matches_materialized_delta_binary_packed_int32() {
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();

    // Mix of constant runs (bit_width == 0, min_delta == 0), arithmetic progressions
    // (bit_width == 0, min_delta != 0), narrow/wide random deltas, and wrapping jumps.
    let mut int_rows = Vec::with_capacity(1_200);
    int_rows.extend(std::iter::repeat_n(42, 300));
    for i in 0..300_i32 {
        int_rows.push(1_000 + i * 7);
    }
    for i in 0..300_i32 {
        int_rows.push((i * 131) % 500 - 250);
    }
    for i in 0..300_i32 {
        int_rows.push(if i % 2 == 0 {
            i32::MAX - i
        } else {
            i32::MIN + i
        });
    }

    let int_file = write_file(
        "optional int32 a",
        &[nullable_rows(&int_rows, 401)],
        properties(Compression::UNCOMPRESSED)
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_dictionary_enabled(false)
            .set_encoding(Encoding::DELTA_BINARY_PACKED),
    );
    let int_chunk = first_chunk(&int_file);
    let dense = vec![0xFF_u8; 1_200_usize.div_ceil(8)];
    let mut sparse = vec![0_u8; 1_200_usize.div_ceil(8)];
    for row in (0..1_200).step_by(5) {
        sparse[row / 8] |= 1_u8 << (row % 8);
    }
    for pred in [
        Predicate::Eq(Value::Int32(42)),
        Predicate::NotEq(Value::Int32(42)),
        Predicate::Lt(Value::Int32(1_500)),
        Predicate::LtEq(Value::Int32(0)),
        Predicate::Gt(Value::Int32(2_000)),
        Predicate::GtEq(Value::Int32(1_000)),
        Predicate::Between {
            low: Value::Int32(-50),
            high: Value::Int32(1_500),
        },
    ] {
        for init in [&dense, &sparse] {
            assert_pushdown_matches_materialized(
                &mut reader,
                &mut codecs,
                &int_file,
                &int_chunk,
                &pred,
                init,
                &format!("DELTA int32 {pred:?}"),
            );
        }
    }
}

#[test]
fn filter_encoded_pushdown_toggle_matches_materialized_delta_binary_packed_uint32() {
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();

    // Unsigned UINT_32 (exercises unsigned ordering across 0x7FFF_FFFF / 0x8000_0000).
    let uint_rows: Vec<i32> = (0..512_u32)
        .map(|i| (0x7FFF_FF00_u32.wrapping_add(i * 3)).cast_signed())
        .collect();
    let uint_file = write_file(
        "required int32 a (INTEGER(32, false))",
        &[uint_rows],
        properties(Compression::UNCOMPRESSED)
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_dictionary_enabled(false)
            .set_encoding(Encoding::DELTA_BINARY_PACKED),
    );
    let uint_chunk = first_chunk(&uint_file);
    let pred = Predicate::GtEq(Value::Int32(0x8000_0000_u32.cast_signed()));
    assert_pushdown_matches_materialized(
        &mut reader,
        &mut codecs,
        &uint_file,
        &uint_chunk,
        &pred,
        &vec![0xFF_u8; 512_usize.div_ceil(8)],
        "DELTA uint32",
    );
}

#[test]
fn filter_encoded_pushdown_toggle_matches_materialized_delta_binary_packed_int64_and_uint64() {
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();

    let rows: Vec<i64> = (0..1_000_i64)
        .map(|i| {
            if i < 256 {
                1_700_000_000_000 + i * 1_000
            } else if i < 512 {
                -9_000_000_000_000
            } else {
                (i * 997) % 10_000 - 5_000
            }
        })
        .collect();
    let file = write_file(
        "optional int64 a",
        &[nullable_rows(&rows, 613)],
        properties(Compression::UNCOMPRESSED)
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_dictionary_enabled(false)
            .set_encoding(Encoding::DELTA_BINARY_PACKED),
    );
    let chunk = first_chunk(&file);
    let dense = vec![0xFF_u8; 1_000_usize.div_ceil(8)];
    for pred in [
        Predicate::Eq(Value::Int64(-9_000_000_000_000)),
        Predicate::GtEq(Value::Int64(1_700_000_100_000)),
        Predicate::Between {
            low: Value::Int64(-1_000),
            high: Value::Int64(1_000),
        },
        Predicate::Lt(Value::Int64(0)),
    ] {
        assert_pushdown_matches_materialized(
            &mut reader,
            &mut codecs,
            &file,
            &chunk,
            &pred,
            &dense,
            &format!("DELTA int64 {pred:?}"),
        );
    }
}

#[test]
fn filter_encoded_pushdown_toggle_matches_materialized_byte_stream_split_float() {
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();

    // Optional FLOAT with -0.0, +0.0, NaN, ±Inf, finite negatives/positives, and sparse mask.
    let float_rows: Vec<f32> = (0..1_000_i16)
        .map(|i| match i {
            3 => -0.0,
            7 => 0.0,
            129 => f32::NAN,
            130 => f32::INFINITY,
            131 => f32::NEG_INFINITY,
            _ => (f32::from(i) - 500.0) * 1.25,
        })
        .collect();
    let float_file = write_file(
        "optional float a",
        &[nullable_rows(&float_rows, 701)],
        properties(Compression::UNCOMPRESSED)
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_dictionary_enabled(false)
            .set_encoding(Encoding::BYTE_STREAM_SPLIT)
            .set_data_page_row_count_limit(200),
    );
    let float_chunk = first_chunk(&float_file);
    let dense = vec![0xFF_u8; 1_000_usize.div_ceil(8)];
    let sparse: Vec<u8> = (0..1_000_usize.div_ceil(8))
        .map(|i| if i % 7 == 0 { 0x55 } else { 0x00 })
        .collect();
    for pred in [
        Predicate::Eq(Value::Float(0.0)),
        Predicate::NotEq(Value::Float(0.0)),
        Predicate::Lt(Value::Float(0.0)),
        Predicate::GtEq(Value::Float(0.0)),
        Predicate::Gt(Value::Float(100.0)),
        Predicate::Between {
            low: Value::Float(-50.0),
            high: Value::Float(50.0),
        },
        Predicate::Eq(Value::Float(f32::NAN)),
        Predicate::NotEq(Value::Float(f32::NAN)),
    ] {
        for (sparse_flag, init) in [(false, &dense), (true, &sparse)] {
            assert_pushdown_matches_materialized(
                &mut reader,
                &mut codecs,
                &float_file,
                &float_chunk,
                &pred,
                init,
                &format!("BSS float sparse={sparse_flag} {pred:?}"),
            );
        }
    }
}

#[test]
fn filter_encoded_pushdown_toggle_matches_materialized_byte_stream_split_double_and_uint32() {
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();

    let double_rows: Vec<f64> = (0..600).map(|i| (f64::from(i) - 300.0) * 3.5).collect();
    let double_file = write_file(
        "required double a",
        &[double_rows],
        properties(Compression::UNCOMPRESSED)
            .set_dictionary_enabled(false)
            .set_encoding(Encoding::BYTE_STREAM_SPLIT),
    );
    let double_chunk = first_chunk(&double_file);
    let dense_600 = vec![0xFF_u8; 600_usize.div_ceil(8)];
    for pred in [
        Predicate::GtEq(Value::Double(0.0)),
        Predicate::Lt(Value::Double(-100.0)),
        Predicate::Between {
            low: Value::Double(-25.0),
            high: Value::Double(25.0),
        },
    ] {
        assert_pushdown_matches_materialized(
            &mut reader,
            &mut codecs,
            &double_file,
            &double_chunk,
            &pred,
            &dense_600,
            &format!("BSS double {pred:?}"),
        );
    }

    let uint_rows: Vec<i32> = (0..512_u32)
        .map(|i| (0x7FFF_FF00_u32.wrapping_add(i * 3)).cast_signed())
        .collect();
    let uint_file = write_file(
        "required int32 a (INTEGER(32, false))",
        &[uint_rows],
        properties(Compression::UNCOMPRESSED)
            .set_dictionary_enabled(false)
            .set_encoding(Encoding::BYTE_STREAM_SPLIT),
    );
    let uint_chunk = first_chunk(&uint_file);
    let pred = Predicate::GtEq(Value::Int32(0x8000_0000_u32.cast_signed()));
    assert_pushdown_matches_materialized(
        &mut reader,
        &mut codecs,
        &uint_file,
        &uint_chunk,
        &pred,
        &vec![0xFF_u8; 512_usize.div_ceil(8)],
        "BSS uint32",
    );
}

#[test]
fn filter_encoded_pushdown_toggle_matches_materialized_delta_length_byte_array() {
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();

    let strings: Vec<ByteArray> = (0..1_000_usize)
        .map(|i| match i % 7 {
            0 => ByteArray::from(""),
            1 => ByteArray::from(format!("Alpha-{i:04}-suffix").into_bytes()),
            2 => ByteArray::from(format!("beta-{i:04}-needle-tail").into_bytes()),
            3 => ByteArray::from(format!("GAMMA-{i:04}").into_bytes()),
            _ => ByteArray::from(format!("row-{i:04}-payload").into_bytes()),
        })
        .collect();
    let file = write_file(
        "optional binary a (UTF8)",
        &[nullable_rows(&strings, 811)],
        properties(Compression::UNCOMPRESSED)
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_dictionary_enabled(false)
            .set_encoding(Encoding::DELTA_LENGTH_BYTE_ARRAY)
            .set_data_page_row_count_limit(200),
    );
    let chunk = first_chunk(&file);
    let dense = vec![0xFF_u8; 1_000_usize.div_ceil(8)];
    let sparse: Vec<u8> = (0..1_000_usize.div_ceil(8))
        .map(|i| if i % 9 == 0 { 0xA5 } else { 0x00 })
        .collect();
    let in_vals = [
        Value::ByteArray(b""),
        Value::ByteArray(b"Alpha-0001-suffix"),
        Value::ByteArray(b"GAMMA-0003"),
    ];

    for pred in [
        Predicate::Eq(Value::ByteArray(b"Alpha-0001-suffix")),
        Predicate::NotEq(Value::ByteArray(b"")),
        Predicate::Lt(Value::ByteArray(b"gamma")),
        Predicate::GtEq(Value::ByteArray(b"row-0500")),
        Predicate::Between {
            low: Value::ByteArray(b"Alpha"),
            high: Value::ByteArray(b"beta-9999"),
        },
        Predicate::In(&in_vals),
        Predicate::StartsWith {
            prefix: b"alpha-",
            ignore_ascii_case: true,
        },
        Predicate::EndsWith {
            suffix: b"-suffix",
            ignore_ascii_case: false,
        },
        Predicate::Contains {
            needle: b"needle",
            ignore_ascii_case: false,
        },
        Predicate::Like {
            pattern: b"GAMMA-%",
            ignore_ascii_case: false,
        },
        Predicate::EqIgnoreAsciiCase(b"gamma-0003"),
    ] {
        for (sparse_flag, init) in [(false, &dense), (true, &sparse)] {
            assert_pushdown_matches_materialized(
                &mut reader,
                &mut codecs,
                &file,
                &chunk,
                &pred,
                init,
                &format!("DELTA_LENGTH_BYTE_ARRAY sparse={sparse_flag} {pred:?}"),
            );
        }
    }
}

#[test]
fn filter_encoded_pushdown_toggle_matches_materialized_delta_byte_array() {
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();

    let strings: Vec<ByteArray> = (0..1_000_usize)
        .map(|i| match i % 5 {
            0 => ByteArray::from(format!("https://parkay.dev/api/v1/alpha/{i:04}").into_bytes()),
            1 => ByteArray::from(format!("https://parkay.dev/api/v1/beta/{i:04}").into_bytes()),
            2 => ByteArray::from(format!("https://parkay.dev/api/v2/GAMMA/{i:04}").into_bytes()),
            3 => ByteArray::from(""),
            _ => ByteArray::from(format!("https://parkay.dev/api/v2/delta/{i:04}").into_bytes()),
        })
        .collect();
    let file = write_file(
        "optional binary a (UTF8)",
        &[nullable_rows(&strings, 907)],
        properties(Compression::UNCOMPRESSED)
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_dictionary_enabled(false)
            .set_encoding(Encoding::DELTA_BYTE_ARRAY)
            .set_data_page_row_count_limit(200),
    );
    let chunk = first_chunk(&file);
    let dense = vec![0xFF_u8; 1_000_usize.div_ceil(8)];
    let sparse: Vec<u8> = (0..1_000_usize.div_ceil(8))
        .map(|i| if i % 11 == 0 { 0x3C } else { 0x00 })
        .collect();
    for pred in [
        Predicate::Eq(Value::ByteArray(b"https://parkay.dev/api/v1/alpha/0000")),
        Predicate::NotEq(Value::ByteArray(b"")),
        Predicate::GtEq(Value::ByteArray(b"https://parkay.dev/api/v2/")),
        Predicate::StartsWith {
            prefix: b"https://parkay.dev/api/v2/gamma/",
            ignore_ascii_case: true,
        },
        Predicate::Contains {
            needle: b"/beta/",
            ignore_ascii_case: false,
        },
        Predicate::EndsWith {
            suffix: b"05",
            ignore_ascii_case: false,
        },
    ] {
        for (sparse_flag, init) in [(false, &dense), (true, &sparse)] {
            assert_pushdown_matches_materialized(
                &mut reader,
                &mut codecs,
                &file,
                &chunk,
                &pred,
                init,
                &format!("DELTA_BYTE_ARRAY sparse={sparse_flag} {pred:?}"),
            );
        }
    }
}

#[test]
fn filter_encoded_pushdown_toggle_matches_materialized_delta_byte_array_flba16() {
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();

    let flba_rows: Vec<FixedLenByteArray> = (0..512_u32)
        .map(|i| {
            let mut bytes = [0x10_u8; 16];
            bytes[12..16].copy_from_slice(&i.to_be_bytes());
            FixedLenByteArray::from(bytes.to_vec())
        })
        .collect();
    let flba_file = write_file(
        "optional fixed_len_byte_array(16) a",
        &[nullable_rows(&flba_rows, 919)],
        properties(Compression::UNCOMPRESSED)
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_dictionary_enabled(false)
            .set_encoding(Encoding::DELTA_BYTE_ARRAY),
    );
    let flba_chunk = first_chunk(&flba_file);
    let mut target = [0x10_u8; 16];
    target[12..16].copy_from_slice(&256_u32.to_be_bytes());
    let pred = Predicate::GtEq(Value::FixedLenByteArray(&target));
    assert_pushdown_matches_materialized(
        &mut reader,
        &mut codecs,
        &flba_file,
        &flba_chunk,
        &pred,
        &vec![0xFF_u8; 512_usize.div_ceil(8)],
        "DELTA_BYTE_ARRAY FLBA16",
    );
}

fn eval_total_predicate<T: Copy>(
    val: T,
    predicate: &Predicate<'_>,
    extract: fn(Value<'_>) -> T,
    cmp: fn(T, T) -> Ordering,
) -> bool {
    match *predicate {
        Predicate::Eq(v) => cmp(val, extract(v)) == Ordering::Equal,
        Predicate::NotEq(v) => cmp(val, extract(v)) != Ordering::Equal,
        Predicate::Lt(v) => cmp(val, extract(v)) == Ordering::Less,
        Predicate::LtEq(v) => cmp(val, extract(v)) != Ordering::Greater,
        Predicate::Gt(v) => cmp(val, extract(v)) == Ordering::Greater,
        Predicate::GtEq(v) => cmp(val, extract(v)) != Ordering::Less,
        Predicate::Between { low, high } => {
            cmp(val, extract(low)) != Ordering::Less && cmp(val, extract(high)) != Ordering::Greater
        }
        Predicate::In(vs) => vs.iter().any(|&v| cmp(val, extract(v)) == Ordering::Equal),
        _ => unreachable!(),
    }
}

fn f16_total_cmp_bits(a: u16, b: u16) -> Ordering {
    let key = |raw: u16| {
        let mask = (raw.cast_signed() >> 15).cast_unsigned() | 0x8000;
        raw ^ mask
    };
    key(a).cmp(&key(b))
}

fn assert_total_order_filter_matches_oracle(
    file: &[u8],
    chunk: &Chunk,
    col: &UnfilteredColumn,
    predicates: &[Predicate<'_>],
    eval_value: impl Fn(&UnfilteredColumn, usize, &Predicate<'_>) -> bool,
) {
    let limits = Limits::default();
    let row_count = col.row_count;
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    let range = chunk.byte_range();
    let chunk_bytes = ChunkBytes::new(&file[range.start as usize..range.end as usize], range.start);

    let initial_mask = vec![0xFF_u8; (row_count as usize).div_ceil(8)];
    for (idx, predicate) in predicates.iter().enumerate() {
        let (expected_mask, expected_matched) =
            eval_oracle_mask(col, &initial_mask, predicate, &eval_value);
        for encoded_pushdown in [true, false] {
            let mut sel_buf = initial_mask.clone();
            // Exercise both `ReadOptions::with_float_order` and `ColumnReader::set_float_order`.
            if idx % 2 == 0 {
                let opts = ReadOptions::new()
                    .with_encoded_pushdown(encoded_pushdown)
                    .with_float_order(FloatOrder::Total);
                reader.begin(chunk, &limits, opts);
                assert_eq!(reader.float_order(), FloatOrder::Total);
            } else {
                let opts = ReadOptions::new().with_encoded_pushdown(encoded_pushdown);
                reader.begin(chunk, &limits, opts);
                assert_eq!(reader.float_order(), FloatOrder::Sql);
                reader.set_float_order(FloatOrder::Total);
                assert_eq!(reader.float_order(), FloatOrder::Total);
            }
            let mut sel = RowSelectionMut::new(&mut sel_buf, row_count).unwrap();
            let progress = reader
                .filter(chunk_bytes, &mut codecs, predicate, &mut sel)
                .unwrap();
            assert_eq!(progress.rows_consumed(), row_count);
            assert_eq!(progress.rows_matched(), expected_matched);
            assert_eq!(progress.stopped(), None);
            for row in 0..row_count as usize {
                assert_eq!(
                    bit_at(&sel_buf, row),
                    bit_at(&expected_mask, row),
                    "pushdown={encoded_pushdown} pred={predicate:?} row={row}"
                );
            }
        }
    }
}

#[test]
fn filter_float_total_order_across_encodings() {
    let f32_specials = [
        f32::from_bits(0xFFFF_FFFF),
        -f32::NAN,
        f32::NEG_INFINITY,
        -1.5_f32,
        -0.0_f32,
        0.0_f32,
        1.5_f32,
        f32::INFINITY,
        f32::NAN,
        f32::from_bits(0x7FFF_FFFF),
    ];
    let floats: Vec<f32> = (0..1_030)
        .map(|i| {
            if i % 13 < f32_specials.len() {
                f32_specials[i % 13]
            } else {
                f32::from(i16::try_from(i % 24).unwrap() - 12) * 0.25
            }
        })
        .collect();
    let small_in = [
        Value::Float(-0.0),
        Value::Float(f32::NAN),
        Value::Float(-f32::NAN),
    ];
    let mut large_in: Vec<Value<'_>> = (0..16_u16)
        .map(|i| Value::Float(f32::from(i) * 0.25 - 2.0))
        .collect();
    large_in.extend([
        Value::Float(-0.0),
        Value::Float(f32::NAN),
        Value::Float(f32::from_bits(0xFFFF_FFFF)),
    ]);
    let f32_preds = [
        Predicate::Eq(Value::Float(-0.0)),
        Predicate::Eq(Value::Float(0.0)),
        Predicate::Eq(Value::Float(f32::NAN)),
        Predicate::Eq(Value::Float(-f32::NAN)),
        Predicate::NotEq(Value::Float(-0.0)),
        Predicate::NotEq(Value::Float(f32::NAN)),
        Predicate::Lt(Value::Float(0.0)),
        Predicate::LtEq(Value::Float(-0.0)),
        Predicate::Gt(Value::Float(-0.0)),
        Predicate::GtEq(Value::Float(f32::NAN)),
        Predicate::Between {
            low: Value::Float(-f32::NAN),
            high: Value::Float(-0.0),
        },
        Predicate::Between {
            low: Value::Float(0.0),
            high: Value::Float(-0.0),
        },
        Predicate::In(&small_in),
        Predicate::In(&large_in),
        Predicate::IsNull,
        Predicate::IsNotNull,
    ];

    for props in [
        properties(Compression::UNCOMPRESSED).set_encoding(Encoding::PLAIN),
        dict_props(Compression::SNAPPY, WriterVersion::PARQUET_2_0),
        properties(Compression::UNCOMPRESSED).set_encoding(Encoding::BYTE_STREAM_SPLIT),
        properties(Compression::SNAPPY)
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_encoding(Encoding::ALP),
    ] {
        let file = write_file("optional float a", &[nullable_rows(&floats, 701)], props);
        let chunk = first_chunk(&file);
        let col = read_unfiltered(&file, &chunk);
        assert_total_order_filter_matches_oracle(&file, &chunk, &col, &f32_preds, |c, r, p| {
            let val = f32::from_le_bytes(c.values[r * 4..r * 4 + 4].try_into().unwrap());
            eval_total_predicate(
                val,
                p,
                |v| match v {
                    Value::Float(f) => f,
                    _ => unreachable!(),
                },
                |a, b| a.total_cmp(&b),
            )
        });
    }
}

#[test]
fn filter_double_total_order_across_encodings() {
    let f64_specials = [
        f64::from_bits(0xFFFF_FFFF_FFFF_FFFF),
        -f64::NAN,
        f64::NEG_INFINITY,
        -1.5_f64,
        -0.0_f64,
        0.0_f64,
        1.5_f64,
        f64::INFINITY,
        f64::NAN,
        f64::from_bits(0x7FFF_FFFF_FFFF_FFFF),
    ];
    let doubles: Vec<f64> = (0..1_030)
        .map(|i| {
            if i % 13 < f64_specials.len() {
                f64_specials[i % 13]
            } else {
                f64::from(i16::try_from(i % 24).unwrap() - 12) * 0.25
            }
        })
        .collect();
    let d_in = [Value::Double(-0.0), Value::Double(f64::NAN)];
    let mut large_in: Vec<Value<'_>> = (0..14_u16)
        .map(|i| Value::Double(f64::from(i) * 0.25 - 2.0))
        .collect();
    large_in.extend([Value::Double(-0.0), Value::Double(f64::NAN)]);
    let f64_preds = [
        Predicate::Eq(Value::Double(-0.0)),
        Predicate::Eq(Value::Double(f64::NAN)),
        Predicate::NotEq(Value::Double(-f64::NAN)),
        Predicate::Lt(Value::Double(0.0)),
        Predicate::Gt(Value::Double(-0.0)),
        Predicate::Between {
            low: Value::Double(-0.0),
            high: Value::Double(f64::NAN),
        },
        Predicate::In(&d_in),
        Predicate::In(&large_in),
    ];
    for props in [
        properties(Compression::UNCOMPRESSED).set_encoding(Encoding::PLAIN),
        dict_props(Compression::SNAPPY, WriterVersion::PARQUET_1_0),
        properties(Compression::UNCOMPRESSED).set_encoding(Encoding::BYTE_STREAM_SPLIT),
        properties(Compression::SNAPPY)
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_encoding(Encoding::ALP),
    ] {
        let file = write_file("optional double a", &[nullable_rows(&doubles, 709)], props);
        let chunk = first_chunk(&file);
        let col = read_unfiltered(&file, &chunk);
        assert_total_order_filter_matches_oracle(&file, &chunk, &col, &f64_preds, |c, r, p| {
            let val = f64::from_le_bytes(c.values[r * 8..r * 8 + 8].try_into().unwrap());
            eval_total_predicate(
                val,
                p,
                |v| match v {
                    Value::Double(f) => f,
                    _ => unreachable!(),
                },
                |a, b| a.total_cmp(&b),
            )
        });
    }
}

#[test]
fn filter_float16_total_order_across_encodings() {
    const NEG_NAN: [u8; 2] = 0xFE00_u16.to_le_bytes();
    const NEG_INF: [u8; 2] = 0xFC00_u16.to_le_bytes();
    const NEG_ONE: [u8; 2] = 0xBC00_u16.to_le_bytes();
    const NEG_ZERO: [u8; 2] = 0x8000_u16.to_le_bytes();
    const POS_ZERO: [u8; 2] = 0x0000_u16.to_le_bytes();
    const ONE: [u8; 2] = 0x3C00_u16.to_le_bytes();
    const POS_INF: [u8; 2] = 0x7C00_u16.to_le_bytes();
    const POS_NAN: [u8; 2] = 0x7E00_u16.to_le_bytes();

    let palette = [
        NEG_NAN, NEG_INF, NEG_ONE, NEG_ZERO, POS_ZERO, ONE, POS_INF, POS_NAN,
    ];
    let rows: Vec<FixedLenByteArray> = (0..700)
        .map(|i| FixedLenByteArray::from(palette[i % palette.len()].to_vec()))
        .collect();
    let in_vals = [
        Value::FixedLenByteArray(&NEG_ZERO),
        Value::FixedLenByteArray(&POS_NAN),
    ];
    let preds = [
        Predicate::Eq(Value::FixedLenByteArray(&NEG_ZERO)),
        Predicate::Eq(Value::FixedLenByteArray(&POS_ZERO)),
        Predicate::Eq(Value::FixedLenByteArray(&POS_NAN)),
        Predicate::NotEq(Value::FixedLenByteArray(&NEG_NAN)),
        Predicate::Lt(Value::FixedLenByteArray(&POS_ZERO)),
        Predicate::LtEq(Value::FixedLenByteArray(&NEG_ZERO)),
        Predicate::Gt(Value::FixedLenByteArray(&NEG_ZERO)),
        Predicate::Between {
            low: Value::FixedLenByteArray(&NEG_NAN),
            high: Value::FixedLenByteArray(&NEG_ZERO),
        },
        Predicate::In(&in_vals),
    ];

    for props in [
        properties(Compression::UNCOMPRESSED).set_encoding(Encoding::PLAIN),
        dict_props(Compression::SNAPPY, WriterVersion::PARQUET_2_0),
    ] {
        let file = write_file(
            "optional fixed_len_byte_array(2) a (FLOAT16)",
            &[nullable_rows(&rows, 719)],
            props,
        );
        let chunk = first_chunk(&file);
        let col = read_unfiltered(&file, &chunk);
        assert_total_order_filter_matches_oracle(&file, &chunk, &col, &preds, |c, r, p| {
            let bits = u16::from_le_bytes([c.values[r * 2], c.values[r * 2 + 1]]);
            eval_total_predicate(
                bits,
                p,
                |v| match v {
                    Value::FixedLenByteArray(b) => u16::from_le_bytes(b.try_into().unwrap()),
                    _ => unreachable!(),
                },
                f16_total_cmp_bits,
            )
        });
    }
}
