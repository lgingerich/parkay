//! Converting dense values from how a page stores them to the form a read writes:
//! `INT96` timestamps to 8-byte nanoseconds since the Unix epoch, and big-endian
//! two's-complement decimals to little-endian integers of 16 or 32 bytes (Arrow's
//! `Decimal128` and `Decimal256`).
//!
//! Each kernel converts every value of a borrowed slice into an output sized exactly for
//! them, with no branch on a value's bytes. A decimal is read with one fixed-size load
//! from its first byte and sign-extended with one arithmetic shift, whatever its stored
//! width: the bytes the load takes past the value are shifted out. Only the last values
//! of the input, where that load would pass its end, are copied into a stack word first,
//! so no input needs padding.
//!
//! Rows with nulls are converted a block at a time onto the stack and spread
//! ([`decode_dense_blocks`]). The dictionary of such a chunk is a PLAIN page read through
//! here once, so its data pages gather converted entries in [`super::dictionary`] and
//! never come here.

use super::plain::{advance_plain_fixed_values, next_plain_value};
use super::{
    Conversion, DecimalWidth, RowValidity, ValueWidth, WIDTH_TWELVE, truncated_byte_arrays,
};
use crate::errors::{ByteArrayTruncated, DecimalByteArrayError, DecodeError};
use crate::primitives::decode_dense_blocks;

/// Bytes of an `INT96` value: 8 of nanoseconds within the day, then 4 of Julian day.
pub(crate) const INT96_SIZE: usize = 12;

/// The Julian day number of 1970-01-01, the Unix epoch.
const JULIAN_DAY_OF_UNIX_EPOCH: i64 = 2_440_588;

/// Nanoseconds in a day.
const NANOSECONDS_PER_DAY: i64 = 86_400 * 1_000_000_000;

/// Bytes of a decimal converted to Arrow's `Decimal128`.
const DECIMAL128_SIZE: usize = 16;

/// Bytes of a decimal converted to Arrow's `Decimal256`.
const DECIMAL256_SIZE: usize = 32;

/// Decodes one step's PLAIN rows from `values`, the page's dense stored values, into
/// `dst`, which holds exactly the step's rows of `conversion`'s output.
pub(crate) fn decode_plain_converted_rows(
    cursor: &mut u32,
    values: &[u8],
    conversion: Conversion,
    row_validity: RowValidity<'_>,
    dst: &mut [u8],
    page_value_count: u32,
) -> Result<(), DecodeError> {
    decode_converted_rows(conversion.output_width(), row_validity, dst, |dense| {
        convert_plain_values(cursor, values, conversion, dense, page_value_count)
    })
}

/// Decodes one step's rows of a conversion's output, `output_width` bytes each, into
/// `dst`, which holds exactly them, from the dense values `convert_next` converts, as
/// many as the slice it is given holds: straight into the rows when they have no nulls,
/// and through blocks spread over the null rows otherwise.
///
/// Kept out of line: the block it spreads from is on the stack, and inlined into the
/// per-step page read that frame would be carried by every other step too.
#[inline(never)]
pub(crate) fn decode_converted_rows(
    output_width: ValueWidth,
    row_validity: RowValidity<'_>,
    dst: &mut [u8],
    convert_next: impl FnMut(&mut [u8]) -> Result<(), DecodeError>,
) -> Result<(), DecodeError> {
    match row_validity {
        RowValidity::AllValid => {
            let mut convert_next = convert_next;
            convert_next(dst)
        }
        RowValidity::AllNull => Ok(()),
        // One `match` a step on the output width, which the spread needs as a constant.
        // Spreading while converting (`spread_mapped` over `[u8; 12]`) was measured 62%
        // slower for `INT96`: its branch-free table converts every row, nulls too.
        RowValidity::Mixed(window) => match output_width.bytes() {
            8 => decode_dense_blocks::<8, _>(window, dst, convert_next),
            16 => decode_dense_blocks::<16, _>(window, dst, convert_next),
            output_width => {
                // Every width but 8 and 16 is read as 32 here, so a conversion to a new
                // width is caught, not silently read at the wrong one.
                assert_eq!(output_width, 32);
                decode_dense_blocks::<32, _>(window, dst, convert_next)
            }
        },
    }
}

/// Converts the next stored values at `cursor` in `values` into `dst`, as many as it
/// holds of `conversion`'s output, and moves `cursor` past them.
fn convert_plain_values(
    cursor: &mut u32,
    values: &[u8],
    conversion: Conversion,
    dst: &mut [u8],
    page_value_count: u32,
) -> Result<(), DecodeError> {
    let output_width = conversion.output_width();
    // The output widths are 8, 16, and 32 bytes: a shift, not a division.
    let count = dst.len() >> output_width.bytes().trailing_zeros();
    debug_assert_eq!(count * output_width.bytes_usize(), dst.len());
    let count = u32::try_from(count).unwrap_or(u32::MAX);
    match conversion {
        Conversion::Int96ToNanoseconds => {
            let range =
                advance_plain_fixed_values(cursor, values, count, WIDTH_TWELVE, page_value_count)?;
            convert_int96_to_nanoseconds(&values[range], dst);
        }
        Conversion::DecimalFromFixed {
            stored_width,
            output,
        } => {
            let range =
                advance_plain_fixed_values(cursor, values, count, stored_width, page_value_count)?;
            convert_fixed_decimals(&values[range], stored_width, output, dst);
        }
        Conversion::DecimalFromByteArray { output } => {
            let values_size = u32::try_from(values.len()).unwrap_or(u32::MAX);
            let stored = &values[*cursor as usize..];
            let converted = match output {
                DecimalWidth::Sixteen => convert_byte_array_decimals_to_128(stored, dst),
                DecimalWidth::ThirtyTwo => convert_byte_array_decimals_to_256(stored, dst),
            };
            let size_read = converted.map_err(|error| match error {
                DecimalByteArrayError::Truncated => {
                    truncated_byte_arrays(page_value_count, values_size)
                }
                DecimalByteArrayError::TooWide { value_size } => DecodeError::DecimalTooWide {
                    value_size,
                    value_size_max: output.value_width().bytes(),
                },
            })?;
            // At most the bytes left in the page, which fit a `u32`.
            *cursor += u32::try_from(size_read).unwrap_or(values_size - *cursor);
        }
    }
    Ok(())
}

/// Converts `stored`, back-to-back big-endian decimals of `stored_width` bytes, into
/// `dst`, `output` bytes each.
pub(crate) fn convert_fixed_decimals(
    stored: &[u8],
    stored_width: ValueWidth,
    output: DecimalWidth,
    dst: &mut [u8],
) {
    match output {
        DecimalWidth::Sixteen => convert_decimals_to_128(stored, stored_width.bytes_usize(), dst),
        DecimalWidth::ThirtyTwo => {
            convert_decimals_to_256(stored, stored_width.bytes_usize(), dst);
        }
    }
}

/// Converts the `INT96` values of `src` into 8-byte little-endian signed nanoseconds since
/// the Unix epoch in `dst`.
///
/// The arithmetic wraps, as arrow-rs's `Int96::to_nanos` does: a timestamp outside the
/// years 1677 to 2262 does not fit 64 bits of nanoseconds, and reads as another one.
///
/// # Panics
///
/// Panics if `src` is not a whole number of `INT96` values, or `dst` does not hold 8 bytes
/// for each.
pub(crate) fn convert_int96_to_nanoseconds(src: &[u8], dst: &mut [u8]) {
    let (values, src_rest) = src.as_chunks::<INT96_SIZE>();
    let (outputs, dst_rest) = dst.as_chunks_mut::<8>();
    assert_eq!(src_rest.len(), 0);
    assert_eq!(dst_rest.len(), 0);
    assert_eq!(values.len(), outputs.len());
    for (value, output) in values.iter().zip(outputs) {
        *output = int96_nanoseconds(value).to_le_bytes();
    }
}

/// The nanoseconds since the Unix epoch of one `INT96` timestamp, wrapping.
#[inline]
fn int96_nanoseconds(value: &[u8; INT96_SIZE]) -> i64 {
    let (nanoseconds_of_day, julian_day) = value.split_at(8);
    let nanoseconds_of_day: [u8; 8] = std::array::from_fn(|index| nanoseconds_of_day[index]);
    let julian_day: [u8; 4] = std::array::from_fn(|index| julian_day[index]);
    // Both halves are read as signed, as arrow-rs reads them, so a day number past
    // `i32::MAX` is a date before the epoch rather than after it. The subtraction cannot
    // overflow: both operands are within 32 bits.
    let days_since_epoch = i64::from(i32::from_le_bytes(julian_day)) - JULIAN_DAY_OF_UNIX_EPOCH;
    days_since_epoch
        .wrapping_mul(NANOSECONDS_PER_DAY)
        .wrapping_add(i64::from_le_bytes(nanoseconds_of_day))
}

/// Converts the big-endian two's-complement decimals of `src`, `value_size` bytes each
/// (`1..=16`), into 16-byte little-endian integers in `dst` (Arrow's `Decimal128`).
///
/// # Panics
///
/// Panics if `value_size` is not in `1..=16`, or `src` and `dst` do not hold the same
/// number of values.
pub(crate) fn convert_decimals_to_128(src: &[u8], value_size: usize, dst: &mut [u8]) {
    convert_decimals::<DECIMAL128_SIZE>(src, value_size, dst, decimal128_from_word);
}

/// Converts the big-endian two's-complement decimals of `src`, `value_size` bytes each
/// (`1..=32`), into 32-byte little-endian integers in `dst` (Arrow's `Decimal256`).
///
/// # Panics
///
/// Panics if `value_size` is not in `1..=32`, or `src` and `dst` do not hold the same
/// number of values.
pub(crate) fn convert_decimals_to_256(src: &[u8], value_size: usize, dst: &mut [u8]) {
    convert_decimals::<DECIMAL256_SIZE>(src, value_size, dst, decimal256_from_word);
}

/// Converts the next `dst.len() / 16` PLAIN `BYTE_ARRAY` decimals at the front of `src`
/// (each a 4-byte little-endian length and that many big-endian two's-complement bytes)
/// into 16-byte little-endian integers in `dst`, and returns the bytes of `src` they took.
///
/// An empty value is `0`, as arrow-rs reads one.
///
/// # Errors
///
/// Returns an error if `src` ends inside a value, or a value is longer than 16 bytes.
///
/// # Panics
///
/// Panics if `dst` is not a whole number of 16-byte values.
pub(crate) fn convert_byte_array_decimals_to_128(
    src: &[u8],
    dst: &mut [u8],
) -> Result<usize, DecimalByteArrayError> {
    convert_byte_array_decimals::<DECIMAL128_SIZE>(src, dst, decimal128_from_word)
}

/// [`convert_byte_array_decimals_to_128`] into 32-byte integers (Arrow's `Decimal256`),
/// for values of up to 32 bytes.
///
/// # Errors
///
/// Returns an error if `src` ends inside a value, or a value is longer than 32 bytes.
///
/// # Panics
///
/// Panics if `dst` is not a whole number of 32-byte values.
pub(crate) fn convert_byte_array_decimals_to_256(
    src: &[u8],
    dst: &mut [u8],
) -> Result<usize, DecimalByteArrayError> {
    convert_byte_array_decimals::<DECIMAL256_SIZE>(src, dst, decimal256_from_word)
}

/// Converts the big-endian two's-complement decimal at `src[start..start + value_size]`
/// (`value_size <= 16`) into a 16-byte little-endian integer. An empty slice is `0`.
#[inline]
pub(crate) fn convert_decimal_at_128(src: &[u8], start: usize, value_size: usize) -> [u8; 16] {
    convert_decimal_at::<DECIMAL128_SIZE>(src, start, value_size, decimal128_from_word)
}

/// Converts the big-endian two's-complement decimal at `src[start..start + value_size]`
/// (`value_size <= 32`) into a 32-byte little-endian integer. An empty slice is `0`.
#[inline]
pub(crate) fn convert_decimal_at_256(src: &[u8], start: usize, value_size: usize) -> [u8; 32] {
    convert_decimal_at::<DECIMAL256_SIZE>(src, start, value_size, decimal256_from_word)
}

/// Converts one big-endian two's-complement decimal at `src[start..start + value_size]`
/// (`value_size <= SIZE`) into a `SIZE`-byte little-endian integer with `from_word`.
#[inline]
fn convert_decimal_at<const SIZE: usize>(
    src: &[u8],
    start: usize,
    value_size: usize,
    from_word: impl Fn(&[u8; SIZE], usize) -> [u8; SIZE],
) -> [u8; SIZE] {
    debug_assert!(value_size <= SIZE);
    // A shift by the whole word is not defined, so an empty value is the one case set
    // apart.
    if value_size == 0 {
        [0; SIZE]
    } else if let Some(word) = src.get(start..).and_then(<[u8]>::first_chunk::<SIZE>) {
        from_word(word, value_size)
    } else {
        from_word(
            &decimal_tail_word(&src[start..start + value_size]),
            value_size,
        )
    }
}

/// Converts the `value_size`-byte decimals of `src` into `SIZE`-byte integers in `dst`
/// with `from_word`, loading `SIZE` bytes from each value's first.
#[inline]
fn convert_decimals<const SIZE: usize>(
    src: &[u8],
    value_size: usize,
    dst: &mut [u8],
    from_word: impl Fn(&[u8; SIZE], usize) -> [u8; SIZE],
) {
    let (outputs, dst_rest) = dst.as_chunks_mut::<SIZE>();
    assert_ne!(value_size, 0);
    assert!(value_size <= SIZE);
    assert_eq!(dst_rest.len(), 0);
    assert_eq!(src.len(), outputs.len() * value_size);
    let mut start = 0_usize;
    for output in outputs {
        *output = match src.get(start..).and_then(<[u8]>::first_chunk::<SIZE>) {
            Some(word) => from_word(word, value_size),
            None => from_word(
                &decimal_tail_word(&src[start..start + value_size]),
                value_size,
            ),
        };
        start += value_size;
    }
}

/// [`convert_byte_array_decimals_to_128`] for `SIZE`-byte integers, converted with
/// `from_word`.
#[inline]
fn convert_byte_array_decimals<const SIZE: usize>(
    src: &[u8],
    dst: &mut [u8],
    from_word: impl Fn(&[u8; SIZE], usize) -> [u8; SIZE],
) -> Result<usize, DecimalByteArrayError> {
    let (outputs, dst_rest) = dst.as_chunks_mut::<SIZE>();
    assert_eq!(dst_rest.len(), 0);
    let mut position = 0_usize;
    for output in outputs {
        let (value_size, value_start, value_end) = next_plain_value(src, position)
            .map_err(|ByteArrayTruncated| DecimalByteArrayError::Truncated)?;
        position = value_end;
        let size = value_size as usize;
        if size > SIZE {
            return Err(DecimalByteArrayError::TooWide { value_size });
        }
        *output = convert_decimal_at(src, value_start, size, &from_word);
    }
    Ok(position)
}

/// A value too near the end of its input for a whole word to be loaded at it, copied to
/// the front of a word of zeros.
///
/// Kept out of line: it runs for the last few values of an input only, and its copy of a
/// run-time length would otherwise be inlined into every loop.
#[cold]
#[inline(never)]
fn decimal_tail_word<const SIZE: usize>(value: &[u8]) -> [u8; SIZE] {
    let mut word = [0; SIZE];
    word[..value.len()].copy_from_slice(value);
    word
}

/// The 16-byte little-endian integer whose big-endian two's complement is the first
/// `value_size` (`1..=16`) bytes of `word`.
#[inline(always)]
fn decimal128_from_word(word: &[u8; DECIMAL128_SIZE], value_size: usize) -> [u8; 16] {
    debug_assert!((1..=DECIMAL128_SIZE).contains(&value_size));
    // The value is the word's high bytes: shifting the rest out, arithmetically,
    // extends its sign over them.
    let shift = (DECIMAL128_SIZE - value_size) * 8;
    (i128::from_be_bytes(*word) >> shift).to_le_bytes()
}

/// The 32-byte little-endian integer whose big-endian two's complement is the first
/// `value_size` (`1..=32`) bytes of `word`: [`decimal128_from_word`] over two 128-bit
/// halves.
#[inline(always)]
fn decimal256_from_word(word: &[u8; DECIMAL256_SIZE], value_size: usize) -> [u8; 32] {
    debug_assert!((1..=DECIMAL256_SIZE).contains(&value_size));
    let high = i128::from_be_bytes(std::array::from_fn(|index| word[index]));
    let low = u128::from_be_bytes(std::array::from_fn(|index| word[16 + index]));
    let shift = (DECIMAL256_SIZE - value_size) * 8;
    let (high, low) = if shift >= 128 {
        // The value is within the high half; the low half becomes it.
        (high >> 127, (high >> (shift - 128)).cast_unsigned())
    } else {
        // The high half's low bits move into the low half. Shifting by one and then by
        // the rest keeps each shift below 128 bits when `shift` is 0.
        let carried = (high.cast_unsigned() << 1) << (127 - shift);
        (high >> shift, (low >> shift) | carried)
    };
    let (low, high) = (low.to_le_bytes(), high.to_le_bytes());
    std::array::from_fn(|index| {
        if index < 16 {
            low[index]
        } else {
            high[index - 16]
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `value` (big-endian, `1..=N` bytes) sign-extended to `N` bytes, the reference.
    fn sign_extended<const N: usize>(value: &[u8]) -> [u8; N] {
        let fill = if value[0] & 0x80 == 0 { 0 } else { u8::MAX };
        let mut extended = [fill; N];
        extended[N - value.len()..].copy_from_slice(value);
        extended
    }

    /// What arrow-rs converts `value` to as a `Decimal128`, as little-endian bytes.
    fn reference_128(value: &[u8]) -> [u8; 16] {
        if value.is_empty() {
            return [0; 16];
        }
        i128::from_be_bytes(sign_extended::<16>(value)).to_le_bytes()
    }

    /// What arrow-rs converts `value` to as a `Decimal256`, as little-endian bytes.
    fn reference_256(value: &[u8]) -> [u8; 32] {
        if value.is_empty() {
            return [0; 32];
        }
        let mut bytes = sign_extended::<32>(value);
        bytes.reverse();
        bytes
    }

    /// Repeatable bytes that cover every byte value.
    fn bytes(count: usize, seed: u64) -> Vec<u8> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 56).to_le_bytes()[0]
            })
            .collect()
    }

    fn check_fixed(src: &[u8], value_size: usize) {
        let count = src.len() / value_size;
        let mut dst_128 = vec![0xA5_u8; count * 16];
        if value_size <= 16 {
            convert_decimals_to_128(src, value_size, &mut dst_128);
        }
        let mut dst_256 = vec![0xA5_u8; count * 32];
        convert_decimals_to_256(src, value_size, &mut dst_256);
        for (index, value) in src.chunks_exact(value_size).enumerate() {
            if value_size <= 16 {
                assert_eq!(
                    dst_128[index * 16..][..16],
                    reference_128(value),
                    "{value_size} bytes, value {index}"
                );
            }
            assert_eq!(
                dst_256[index * 32..][..32],
                reference_256(value),
                "{value_size} bytes, value {index}"
            );
        }
    }

    #[test]
    fn decimals_of_every_width_match_a_sign_extended_copy() {
        for value_size in 1..=32 {
            for count in [0, 1, 2, 3, 17, 40] {
                check_fixed(&bytes(count * value_size, value_size as u64), value_size);
            }
            // The extremes of each width: zero, minus one, and the least and greatest
            // values.
            let mut extremes = Vec::new();
            for first in [0x00, 0xFF, 0x80, 0x7F] {
                let rest = if first == 0x80 || first == 0x00 {
                    0x00
                } else {
                    0xFF
                };
                extremes.push(first);
                extremes.extend(std::iter::repeat_n(rest, value_size - 1));
            }
            check_fixed(&extremes, value_size);
        }
    }

    /// `values` as PLAIN `BYTE_ARRAY` values.
    fn plain(values: &[&[u8]]) -> Vec<u8> {
        let mut out = Vec::new();
        for value in values {
            out.extend_from_slice(&u32::try_from(value.len()).unwrap().to_le_bytes());
            out.extend_from_slice(value);
        }
        out
    }

    #[test]
    fn byte_array_decimals_of_mixed_lengths_match_a_sign_extended_copy() {
        let source = bytes(40 * 32, 7);
        let values: Vec<&[u8]> = (0..40)
            .map(|index| &source[index * 32..][..index % 33])
            .collect();
        let short: Vec<&[u8]> = values.iter().copied().filter(|v| v.len() <= 16).collect();
        let src = plain(&short);
        let mut dst = vec![0xA5_u8; short.len() * 16];
        assert_eq!(
            convert_byte_array_decimals_to_128(&src, &mut dst),
            Ok(src.len())
        );
        for (index, value) in short.iter().enumerate() {
            assert_eq!(
                dst[index * 16..][..16],
                reference_128(value),
                "value {index}"
            );
        }
        // Read from a longer input, the values stop where asked.
        let src_all = plain(&values);
        let mut more = src_all.clone();
        more.extend_from_slice(&[9, 9, 9]);
        let mut dst_all = vec![0xA5_u8; values.len() * 32];
        assert_eq!(
            convert_byte_array_decimals_to_256(&more, &mut dst_all),
            Ok(src_all.len())
        );
        for (index, value) in values.iter().enumerate() {
            assert_eq!(
                dst_all[index * 32..][..32],
                reference_256(value),
                "value {index}"
            );
        }
    }

    #[test]
    fn byte_array_decimals_that_are_too_wide_or_truncated_are_errors() {
        let wide = plain(&[&[1], &[0x80; 17]]);
        let mut dst = [0_u8; 32];
        assert_eq!(
            convert_byte_array_decimals_to_128(&wide, &mut dst),
            Err(DecimalByteArrayError::TooWide { value_size: 17 })
        );
        let wider = plain(&[&[0x80; 33]]);
        assert_eq!(
            convert_byte_array_decimals_to_256(&wider, &mut dst),
            Err(DecimalByteArrayError::TooWide { value_size: 33 })
        );
        let truncated = plain(&[&[1, 2, 3]]);
        for end in 0..truncated.len() {
            assert_eq!(
                convert_byte_array_decimals_to_128(&truncated[..end], &mut dst[..16]),
                Err(DecimalByteArrayError::Truncated)
            );
        }
        // A length prefix that would overflow the position is truncated, not a panic.
        let huge = u32::MAX.to_le_bytes();
        assert_eq!(
            convert_byte_array_decimals_to_256(&huge, &mut dst),
            Err(DecimalByteArrayError::Truncated)
        );
    }

    /// An `INT96` of `nanoseconds_of_day` and `julian_day`.
    fn int96(nanoseconds_of_day: i64, julian_day: i32) -> [u8; 12] {
        let mut value = [0_u8; 12];
        value[..8].copy_from_slice(&nanoseconds_of_day.to_le_bytes());
        value[8..].copy_from_slice(&julian_day.to_le_bytes());
        value
    }

    #[test]
    fn int96_values_read_as_nanoseconds_and_wrap_out_of_range() {
        let day = NANOSECONDS_PER_DAY;
        let cases = [
            (int96(0, 2_440_588), 0),
            (int96(1, 2_440_588), 1),
            (int96(day - 1, 2_440_587), -1),
            (
                int96(43_200_000_000_000, 2_440_589),
                day + 43_200_000_000_000,
            ),
            // Negative Julian days, and nanoseconds past a day, are taken as they are.
            (int96(0, -1), (-1 - 2_440_588_i64).wrapping_mul(day)),
            (int96(2 * day, 2_440_588), 2 * day),
            (int96(-5, 2_440_588), -5),
            // Out of range: wraps.
            (int96(0, 2_440_588 + 200_000), 200_000_i64.wrapping_mul(day)),
            (int96(i64::MAX, i32::MAX), {
                (i64::from(i32::MAX) - 2_440_588)
                    .wrapping_mul(day)
                    .wrapping_add(i64::MAX)
            }),
            (int96(i64::MIN, i32::MIN), {
                (i64::from(i32::MIN) - 2_440_588)
                    .wrapping_mul(day)
                    .wrapping_add(i64::MIN)
            }),
        ];
        let src: Vec<u8> = cases.iter().flat_map(|(value, _)| *value).collect();
        let mut dst = vec![0_u8; cases.len() * 8];
        convert_int96_to_nanoseconds(&src, &mut dst);
        for (index, (_, expected)) in cases.iter().enumerate() {
            assert_eq!(
                dst[index * 8..][..8],
                expected.to_le_bytes(),
                "case {index}"
            );
        }
    }

    proptest::proptest! {
        #[test]
        fn decimals_match_a_sign_extended_copy_on_random_bytes(
            value_size in 1_usize..=32,
            src in proptest::collection::vec(proptest::prelude::any::<u8>(), 0..400),
        ) {
            let count = src.len() / value_size;
            check_fixed(&src[..count * value_size], value_size);
        }

        #[test]
        fn byte_array_decimals_match_a_sign_extended_copy_on_random_lengths(
            lengths in proptest::collection::vec(0_usize..=16, 0..60),
            seed in proptest::prelude::any::<u64>(),
        ) {
            let source = bytes(lengths.len() * 16, seed);
            let values: Vec<&[u8]> = lengths
                .iter()
                .enumerate()
                .map(|(index, &length)| &source[index * 16..][..length])
                .collect();
            let src = plain(&values);
            let mut dst_128 = vec![0xA5_u8; values.len() * 16];
            let mut dst_256 = vec![0xA5_u8; values.len() * 32];
            proptest::prop_assert_eq!(
                convert_byte_array_decimals_to_128(&src, &mut dst_128),
                Ok(src.len())
            );
            proptest::prop_assert_eq!(
                convert_byte_array_decimals_to_256(&src, &mut dst_256),
                Ok(src.len())
            );
            for (index, value) in values.iter().enumerate() {
                proptest::prop_assert_eq!(&dst_128[index * 16..][..16], &reference_128(value));
                proptest::prop_assert_eq!(&dst_256[index * 32..][..32], &reference_256(value));
            }
        }

        #[test]
        fn int96_values_match_arrow_rs_arithmetic(
            nanoseconds_of_day in proptest::prelude::any::<i64>(),
            julian_day in proptest::prelude::any::<i32>(),
        ) {
            let mut dst = [0_u8; 8];
            convert_int96_to_nanoseconds(&int96(nanoseconds_of_day, julian_day), &mut dst);
            let expected = (i64::from(julian_day) - 2_440_588)
                .wrapping_mul(86_400_000_000_000)
                .wrapping_add(nanoseconds_of_day);
            proptest::prop_assert_eq!(i64::from_le_bytes(dst), expected);
        }
    }
}
