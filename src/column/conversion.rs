//! Decoding values whose output form differs from their stored form: each value is
//! converted as it is decoded and written once to its row. Rows with nulls are converted
//! a block at a time onto the stack and spread (`dense_blocks.rs`).
//!
//! The dictionary of such a chunk is a PLAIN page read through here once, so its data
//! pages gather converted entries in `dictionary.rs` and never come here.

use super::chunk::{Conversion, DecimalWidth, ValueWidth, WIDTH_TWELVE};
use super::dense_blocks::decode_dense_blocks;
use super::errors::PageDecodeError;
use super::page::RowValidity;
use super::plain::{advance_plain_fixed_values, truncated_byte_arrays};
use crate::kernel::{
    DecimalByteArrayError, convert_byte_array_decimals_to_128, convert_byte_array_decimals_to_256,
    convert_decimals_to_128, convert_decimals_to_256, convert_int96_to_nanoseconds,
};

/// Decodes one step's PLAIN rows from `values`, the page's dense stored values, into
/// `dst`, which holds exactly the step's rows of `conversion`'s output.
pub(super) fn decode_plain_converted_rows(
    cursor: &mut u32,
    values: &[u8],
    conversion: Conversion,
    row_validity: RowValidity<'_>,
    dst: &mut [u8],
    page_value_count: u32,
) -> Result<(), PageDecodeError> {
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
pub(super) fn decode_converted_rows(
    output_width: ValueWidth,
    row_validity: RowValidity<'_>,
    dst: &mut [u8],
    convert_next: impl FnMut(&mut [u8]) -> Result<(), PageDecodeError>,
) -> Result<(), PageDecodeError> {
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
) -> Result<(), PageDecodeError> {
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
                DecimalByteArrayError::TooWide { value_size } => PageDecodeError::DecimalTooWide {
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
pub(super) fn convert_fixed_decimals(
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
