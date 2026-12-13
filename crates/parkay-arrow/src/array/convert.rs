//! Post-decode conversions applied only when Arrow's physical buffer layout differs from
//! `parkay`'s native wire output (e.g. `Date64` over `INT32 DATE`, Parquet 12-byte
//! `INTERVAL` to Arrow `IntervalUnit`, or `INT32`/`INT64` decimals widened to `Decimal128`).

use arrow_buffer::{Buffer, IntervalMonthDayNano, MutableBuffer};

use crate::schema::LeafConversion;

/// Applies `conversion` to `values_buf` (which holds `slot_count` decoded elements from
/// `parkay`), returning a 64-byte-aligned Arrow [`Buffer`] in the target Arrow physical
/// layout.
///
/// For [`LeafConversion::Identity`], this is a zero-copy `Buffer::from(values_buf)`.
/// All allocating conversions use [`Buffer::from_iter`] over exact-length chunk iterators
/// so `arrow-buffer` writes directly into uninitialized 64-byte-aligned storage without
/// upfront zero-filling.
pub(crate) fn apply_conversion(
    mut values_buf: MutableBuffer,
    slot_count: usize,
    conversion: LeafConversion,
) -> Buffer {
    match conversion {
        LeafConversion::Identity | LeafConversion::NullOnly => Buffer::from(values_buf),
        LeafConversion::ScaleInt64Div(divisor) => {
            scale_i64_in_place(values_buf.as_slice_mut(), slot_count, divisor);
            Buffer::from(values_buf)
        }
        LeafConversion::Int32ToNarrow1 => narrow_i32_to_1(values_buf.as_slice(), slot_count),
        LeafConversion::Int32ToNarrow2 => narrow_i32_to_2(values_buf.as_slice(), slot_count),
        LeafConversion::Int32ToDate64 => widen_i32_to_date64(values_buf.as_slice(), slot_count),
        LeafConversion::Int32ToDecimal64 => {
            sign_extend_i32_to_i64(values_buf.as_slice(), slot_count)
        }
        LeafConversion::Int32ToDecimal128 => {
            sign_extend_i32_to_i128(values_buf.as_slice(), slot_count)
        }
        LeafConversion::Int64ToDecimal128 => {
            sign_extend_i64_to_i128(values_buf.as_slice(), slot_count)
        }
        LeafConversion::Decimal128ToDecimal32 => {
            narrow_i128_to_i32(values_buf.as_slice(), slot_count)
        }
        LeafConversion::Decimal128ToDecimal64 => {
            narrow_i128_to_i64(values_buf.as_slice(), slot_count)
        }
        LeafConversion::IntervalFlba12ToYearMonth => {
            convert_interval_year_month(values_buf.as_slice(), slot_count)
        }
        LeafConversion::IntervalFlba12ToDayTime => {
            convert_interval_day_time(values_buf.as_slice(), slot_count)
        }
        LeafConversion::IntervalFlba12ToMonthDayNano => {
            convert_interval_month_day_nano(values_buf.as_slice(), slot_count)
        }
    }
}

/// Applies an allocating `conversion` directly from a borrowed decoded slice, allowing the
/// caller to reuse its scratch buffer across batches without per-batch allocation or zeroing.
pub(crate) fn apply_borrowed_conversion(
    src: &[u8],
    slot_count: usize,
    conversion: LeafConversion,
) -> Buffer {
    match conversion {
        LeafConversion::Int32ToNarrow1 => narrow_i32_to_1(src, slot_count),
        LeafConversion::Int32ToNarrow2 => narrow_i32_to_2(src, slot_count),
        LeafConversion::Int32ToDate64 => widen_i32_to_date64(src, slot_count),
        LeafConversion::Int32ToDecimal64 => sign_extend_i32_to_i64(src, slot_count),
        LeafConversion::Int32ToDecimal128 => sign_extend_i32_to_i128(src, slot_count),
        LeafConversion::Int64ToDecimal128 => sign_extend_i64_to_i128(src, slot_count),
        LeafConversion::Decimal128ToDecimal32 => narrow_i128_to_i32(src, slot_count),
        LeafConversion::Decimal128ToDecimal64 => narrow_i128_to_i64(src, slot_count),
        LeafConversion::IntervalFlba12ToYearMonth => convert_interval_year_month(src, slot_count),
        LeafConversion::IntervalFlba12ToDayTime => convert_interval_day_time(src, slot_count),
        LeafConversion::IntervalFlba12ToMonthDayNano => {
            convert_interval_month_day_nano(src, slot_count)
        }
        LeafConversion::Identity | LeafConversion::NullOnly | LeafConversion::ScaleInt64Div(_) => {
            unreachable!("in-place conversions must use apply_conversion")
        }
    }
}

fn scale_i64_in_place(bytes: &mut [u8], count: usize, divisor: i64) {
    debug_assert!(divisor > 0);
    let (chunks, _) = bytes[..count * 8].as_chunks_mut::<8>();
    for chunk in chunks {
        let v = i64::from_le_bytes(*chunk);
        *chunk = v.div_euclid(divisor).to_le_bytes();
    }
}

fn narrow_i32_to_1(src: &[u8], count: usize) -> Buffer {
    let (chunks, _) = src[..count * 4].as_chunks::<4>();
    let out: Vec<u8> = chunks.iter().map(|chunk| chunk[0]).collect();
    Buffer::from_vec(out)
}

fn narrow_i32_to_2(src: &[u8], count: usize) -> Buffer {
    let (chunks, _) = src[..count * 4].as_chunks::<4>();
    let out: Vec<i16> = chunks
        .iter()
        .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]))
        .collect();
    Buffer::from_vec(out)
}

fn widen_i32_to_date64(src: &[u8], count: usize) -> Buffer {
    const MS_PER_DAY: i64 = 86_400_000;
    let (chunks, _) = src[..count * 4].as_chunks::<4>();
    let out: Vec<i64> = chunks
        .iter()
        .map(|chunk| i64::from(i32::from_le_bytes(*chunk)).wrapping_mul(MS_PER_DAY))
        .collect();
    Buffer::from_vec(out)
}

fn sign_extend_i32_to_i64(src: &[u8], count: usize) -> Buffer {
    let (chunks, _) = src[..count * 4].as_chunks::<4>();
    let out: Vec<i64> = chunks
        .iter()
        .map(|chunk| i64::from(i32::from_le_bytes(*chunk)))
        .collect();
    Buffer::from_vec(out)
}

fn sign_extend_i32_to_i128(src: &[u8], count: usize) -> Buffer {
    let (chunks, _) = src[..count * 4].as_chunks::<4>();
    let out: Vec<i128> = chunks
        .iter()
        .map(|chunk| i128::from(i32::from_le_bytes(*chunk)))
        .collect();
    Buffer::from_vec(out)
}

fn sign_extend_i64_to_i128(src: &[u8], count: usize) -> Buffer {
    let (chunks, _) = src[..count * 8].as_chunks::<8>();
    let out: Vec<i128> = chunks
        .iter()
        .map(|chunk| i128::from(i64::from_le_bytes(*chunk)))
        .collect();
    Buffer::from_vec(out)
}

fn narrow_i128_to_i32(src: &[u8], count: usize) -> Buffer {
    let (chunks, _) = src[..count * 16].as_chunks::<16>();
    let out: Vec<i32> = chunks
        .iter()
        .map(|chunk| i128::from_le_bytes(*chunk) as i32)
        .collect();
    Buffer::from_vec(out)
}

fn narrow_i128_to_i64(src: &[u8], count: usize) -> Buffer {
    let (chunks, _) = src[..count * 16].as_chunks::<16>();
    let out: Vec<i64> = chunks
        .iter()
        .map(|chunk| i128::from_le_bytes(*chunk) as i64)
        .collect();
    Buffer::from_vec(out)
}

/// Parquet `INTERVAL` (`FLBA(12)`): 3 little-endian `u32` fields `(months, days, millis)`.
fn convert_interval_year_month(src: &[u8], count: usize) -> Buffer {
    let (chunks, _) = src[..count * 12].as_chunks::<12>();
    let out: Vec<i32> = chunks
        .iter()
        .map(|chunk| i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();
    Buffer::from_vec(out)
}

fn convert_interval_day_time(src: &[u8], count: usize) -> Buffer {
    let (chunks, _) = src[..count * 12].as_chunks::<12>();
    let out: Vec<i64> = chunks
        .iter()
        .map(|chunk| {
            i64::from_le_bytes([
                chunk[4], chunk[5], chunk[6], chunk[7], chunk[8], chunk[9], chunk[10], chunk[11],
            ])
        })
        .collect();
    Buffer::from_vec(out)
}

fn convert_interval_month_day_nano(src: &[u8], count: usize) -> Buffer {
    const NANOS_PER_MS: i64 = 1_000_000;
    let (chunks, _) = src[..count * 12].as_chunks::<12>();
    let out: Vec<IntervalMonthDayNano> = chunks
        .iter()
        .map(|chunk| {
            let months = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let days = i32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            let millis = u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
            let nanos = i64::from(millis).wrapping_mul(NANOS_PER_MS);
            IntervalMonthDayNano::new(months, days, nanos)
        })
        .collect();
    Buffer::from_vec(out)
}
