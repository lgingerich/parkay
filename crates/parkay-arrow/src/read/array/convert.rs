//! Post-decode conversions applied only when Arrow's physical buffer layout differs from
//! `parkay`'s native wire output (e.g. `Date64` over `INT32 DATE`, Parquet 12-byte
//! `INTERVAL` to Arrow `IntervalUnit`, or `INT32`/`INT64` decimals widened to `Decimal128`).

use arrow_buffer::{Buffer, IntervalMonthDayNano, MutableBuffer, i256};

use crate::read::schema::LeafConversion;

/// Applies `conversion` to `values_buf` (which holds `slot_count` decoded elements from
/// `parkay`), returning a 64-byte-aligned Arrow [`Buffer`] in the target Arrow physical
/// layout.
///
/// For [`LeafConversion::Identity`], this is a zero-copy `Buffer::from(values_buf)`.
/// All allocating conversions collect directly into a 64-byte-aligned [`MutableBuffer`]
/// via [`MutableBuffer::from_iter`] without upfront zero-filling.
pub(crate) fn apply_conversion(
    mut values_buf: MutableBuffer,
    slot_count: usize,
    conversion: LeafConversion,
) -> Buffer {
    match conversion {
        LeafConversion::Identity | LeafConversion::NullOnly => Buffer::from(values_buf),
        LeafConversion::ScaleInt32Div(divisor) => {
            scale_i32_div_in_place(values_buf.as_slice_mut(), slot_count, divisor);
            Buffer::from(values_buf)
        }
        LeafConversion::ScaleInt64Div(divisor) => {
            scale_i64_div_in_place(values_buf.as_slice_mut(), slot_count, divisor);
            Buffer::from(values_buf)
        }
        LeafConversion::ScaleInt64Mul(factor) => {
            scale_i64_mul_in_place(values_buf.as_slice_mut(), slot_count, factor);
            Buffer::from(values_buf)
        }
        other => apply_borrowed_conversion(values_buf.as_slice(), slot_count, other),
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
        LeafConversion::Int32ToDecimal256 => sign_extend_i32_to_i256(src, slot_count),
        LeafConversion::Int64ToDecimal256 => sign_extend_i64_to_i256(src, slot_count),
        LeafConversion::Decimal128ToDecimal256 => sign_extend_i128_to_i256(src, slot_count),
        LeafConversion::Decimal128ToDecimal32 => narrow_i128_to_i32(src, slot_count),
        LeafConversion::Decimal128ToDecimal64 => narrow_i128_to_i64(src, slot_count),
        LeafConversion::IntervalFlba12ToYearMonth => convert_interval_year_month(src, slot_count),
        LeafConversion::IntervalFlba12ToDayTime => convert_interval_day_time(src, slot_count),
        LeafConversion::IntervalFlba12ToMonthDayNano => {
            convert_interval_month_day_nano(src, slot_count)
        }
        LeafConversion::Identity
        | LeafConversion::NullOnly
        | LeafConversion::ScaleInt32Div(_)
        | LeafConversion::ScaleInt64Div(_)
        | LeafConversion::ScaleInt64Mul(_) => {
            unreachable!("in-place conversions must use apply_conversion")
        }
    }
}

#[inline]
fn scale_i32_div_const<const DIV: i32>(chunks: &mut [[u8; 4]]) {
    for chunk in chunks {
        let v = i32::from_le_bytes(*chunk);
        *chunk = v.div_euclid(DIV).to_le_bytes();
    }
}

fn scale_i32_div_in_place(bytes: &mut [u8], count: usize, divisor: i32) {
    debug_assert!(divisor > 0);
    let (chunks, _) = bytes[..count * 4].as_chunks_mut::<4>();
    match divisor {
        1_000 => scale_i32_div_const::<1_000>(chunks),
        1_000_000 => scale_i32_div_const::<1_000_000>(chunks),
        1_000_000_000 => scale_i32_div_const::<1_000_000_000>(chunks),
        d => {
            for chunk in chunks {
                let v = i32::from_le_bytes(*chunk);
                *chunk = v.div_euclid(d).to_le_bytes();
            }
        }
    }
}

#[inline]
fn scale_i64_div_const<const DIV: i64>(chunks: &mut [[u8; 8]]) {
    for chunk in chunks {
        let v = i64::from_le_bytes(*chunk);
        *chunk = v.div_euclid(DIV).to_le_bytes();
    }
}

fn scale_i64_div_in_place(bytes: &mut [u8], count: usize, divisor: i64) {
    debug_assert!(divisor > 0);
    let (chunks, _) = bytes[..count * 8].as_chunks_mut::<8>();
    match divisor {
        1_000 => scale_i64_div_const::<1_000>(chunks),
        1_000_000 => scale_i64_div_const::<1_000_000>(chunks),
        1_000_000_000 => scale_i64_div_const::<1_000_000_000>(chunks),
        d => {
            for chunk in chunks {
                let v = i64::from_le_bytes(*chunk);
                *chunk = v.div_euclid(d).to_le_bytes();
            }
        }
    }
}

fn scale_i64_mul_in_place(bytes: &mut [u8], count: usize, factor: i64) {
    debug_assert!(factor > 0);
    let (chunks, _) = bytes[..count * 8].as_chunks_mut::<8>();
    for chunk in chunks {
        let v = i64::from_le_bytes(*chunk);
        *chunk = v.wrapping_mul(factor).to_le_bytes();
    }
}

fn narrow_i32_to_1(src: &[u8], count: usize) -> Buffer {
    let (chunks, _) = src[..count * 4].as_chunks::<4>();
    Buffer::from(MutableBuffer::from_iter(
        chunks.iter().map(|chunk| chunk[0]),
    ))
}

fn narrow_i32_to_2(src: &[u8], count: usize) -> Buffer {
    let (chunks, _) = src[..count * 4].as_chunks::<4>();
    Buffer::from(MutableBuffer::from_iter(
        chunks
            .iter()
            .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]])),
    ))
}

fn widen_i32_to_date64(src: &[u8], count: usize) -> Buffer {
    const MS_PER_DAY: i64 = 86_400_000;
    let (chunks, _) = src[..count * 4].as_chunks::<4>();
    Buffer::from(MutableBuffer::from_iter(chunks.iter().map(|chunk| {
        i64::from(i32::from_le_bytes(*chunk)).wrapping_mul(MS_PER_DAY)
    })))
}

fn sign_extend_i32_to_i64(src: &[u8], count: usize) -> Buffer {
    let (chunks, _) = src[..count * 4].as_chunks::<4>();
    Buffer::from(MutableBuffer::from_iter(
        chunks
            .iter()
            .map(|chunk| i64::from(i32::from_le_bytes(*chunk))),
    ))
}

fn sign_extend_i32_to_i128(src: &[u8], count: usize) -> Buffer {
    let (chunks, _) = src[..count * 4].as_chunks::<4>();
    Buffer::from(MutableBuffer::from_iter(
        chunks
            .iter()
            .map(|chunk| i128::from(i32::from_le_bytes(*chunk))),
    ))
}

fn sign_extend_i64_to_i128(src: &[u8], count: usize) -> Buffer {
    let (chunks, _) = src[..count * 8].as_chunks::<8>();
    Buffer::from(MutableBuffer::from_iter(
        chunks
            .iter()
            .map(|chunk| i128::from(i64::from_le_bytes(*chunk))),
    ))
}

fn sign_extend_i32_to_i256(src: &[u8], count: usize) -> Buffer {
    let (chunks, _) = src[..count * 4].as_chunks::<4>();
    Buffer::from(MutableBuffer::from_iter(chunks.iter().map(|chunk| {
        i256::from_i128(i128::from(i32::from_le_bytes(*chunk)))
    })))
}

fn sign_extend_i64_to_i256(src: &[u8], count: usize) -> Buffer {
    let (chunks, _) = src[..count * 8].as_chunks::<8>();
    Buffer::from(MutableBuffer::from_iter(chunks.iter().map(|chunk| {
        i256::from_i128(i128::from(i64::from_le_bytes(*chunk)))
    })))
}

fn sign_extend_i128_to_i256(src: &[u8], count: usize) -> Buffer {
    let (chunks, _) = src[..count * 16].as_chunks::<16>();
    Buffer::from(MutableBuffer::from_iter(
        chunks
            .iter()
            .map(|chunk| i256::from_i128(i128::from_le_bytes(*chunk))),
    ))
}

fn narrow_i128_to_i32(src: &[u8], count: usize) -> Buffer {
    let (chunks, _) = src[..count * 16].as_chunks::<16>();
    Buffer::from(MutableBuffer::from_iter(
        chunks
            .iter()
            .map(|chunk| i128::from_le_bytes(*chunk) as i32),
    ))
}

fn narrow_i128_to_i64(src: &[u8], count: usize) -> Buffer {
    let (chunks, _) = src[..count * 16].as_chunks::<16>();
    Buffer::from(MutableBuffer::from_iter(
        chunks
            .iter()
            .map(|chunk| i128::from_le_bytes(*chunk) as i64),
    ))
}

/// Parquet `INTERVAL` (`FLBA(12)`): 3 little-endian `u32` fields `(months, days, millis)`.
fn convert_interval_year_month(src: &[u8], count: usize) -> Buffer {
    let (chunks, _) = src[..count * 12].as_chunks::<12>();
    Buffer::from(MutableBuffer::from_iter(chunks.iter().map(|chunk| {
        i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
    })))
}

fn convert_interval_day_time(src: &[u8], count: usize) -> Buffer {
    let (chunks, _) = src[..count * 12].as_chunks::<12>();
    Buffer::from(MutableBuffer::from_iter(chunks.iter().map(|chunk| {
        i64::from_le_bytes([
            chunk[4], chunk[5], chunk[6], chunk[7], chunk[8], chunk[9], chunk[10], chunk[11],
        ])
    })))
}

fn convert_interval_month_day_nano(src: &[u8], count: usize) -> Buffer {
    const NANOS_PER_MS: i64 = 1_000_000;
    let (chunks, _) = src[..count * 12].as_chunks::<12>();
    Buffer::from(MutableBuffer::from_iter(chunks.iter().map(|chunk| {
        let months = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let days = i32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let millis = i32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
        let nanos = i64::from(millis).wrapping_mul(NANOS_PER_MS);
        IntervalMonthDayNano::new(months, days, nanos)
    })))
}
