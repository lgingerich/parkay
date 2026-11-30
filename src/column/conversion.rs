//! Decoding PLAIN values whose output form differs from their stored form: each value
//! is converted as it is decoded and written once to its row.
//!
//! The dictionary of such a chunk is a PLAIN page read through here once, so its data
//! pages gather converted entries in `dictionary.rs` and never come here.

use super::chunk::{Conversion, DecimalWidth, WIDTH_TWELVE};
use super::errors::PageDecodeError;
use super::page::RowValidity;
use super::plain::{advance_plain_fixed_values, truncated_byte_arrays};
use crate::kernel::{
    DecimalByteArrayError, ValidityWindow, convert_byte_array_decimals_to_128,
    convert_byte_array_decimals_to_256, convert_decimals_to_128, convert_decimals_to_256,
    convert_int96_to_nanoseconds, count_ones_bits, spread_values,
};

/// Bytes of output a step with nulls converts at a time: the dense values of a block of
/// rows are converted onto the stack, then spread over the rows. The block is sized in
/// bytes, so each width's rows amortize the per-block cost alike, and it stays in L1.
const CONVERT_BLOCK_SIZE: usize = 16 << 10;

/// Decodes one step's PLAIN rows from `values`, the page's dense stored values, into
/// `dst`, which holds exactly the step's rows of `conversion`'s output: the
/// values converted straight into their rows when the rows have no nulls, and through a
/// block that is spread over the null rows otherwise.
///
/// Kept out of line: the block it spreads from is on the stack, and inlined into the
/// per-step page read that frame would be carried by every other step too.
#[inline(never)]
pub(super) fn decode_plain_converted_rows(
    cursor: &mut u32,
    values: &[u8],
    conversion: Conversion,
    row_validity: RowValidity<'_>,
    dst: &mut [u8],
    page_value_count: u32,
) -> Result<(), PageDecodeError> {
    match row_validity {
        RowValidity::AllValid => {
            convert_plain_values(cursor, values, conversion, dst, page_value_count)
        }
        RowValidity::AllNull => Ok(()),
        // One `match` a step on the output width, which the spread needs as a constant.
        // Spreading while converting (`spread_mapped` over `[u8; 12]`) was measured 62%
        // slower for `INT96`: its branch-free table converts every row, nulls too.
        RowValidity::Mixed(window) => match conversion.output_width().bytes() {
            8 => spread_converted::<8>(cursor, values, conversion, window, dst, page_value_count),
            16 => spread_converted::<16>(cursor, values, conversion, window, dst, page_value_count),
            _ => spread_converted::<32>(cursor, values, conversion, window, dst, page_value_count),
        },
    }
}

/// Converts the step's valid rows `W` bytes each, a block of rows at a time: a block
/// without nulls straight into its rows, any other through `block` and a spread.
fn spread_converted<const W: usize>(
    cursor: &mut u32,
    values: &[u8],
    conversion: Conversion,
    window: ValidityWindow<'_>,
    dst: &mut [u8],
    page_value_count: u32,
) -> Result<(), PageDecodeError> {
    // The caller's `match` gives every width but 8 and 16 to `W = 32`, so a conversion
    // to a new width is caught here, not silently read at the wrong one.
    assert_eq!(conversion.output_width().bytes_usize(), W);
    let row_count = dst.len() / W;
    let block_row_count = const { CONVERT_BLOCK_SIZE / W };
    // Note: the block is zeroed once a step, 16 KiB whatever the step's rows take: about
    // twice the output of a 1,024-row `INT96` batch. Block size was measured on whole
    // pages only. If small nullable batches of converted values matter, stage in a
    // reader-owned buffer instead, or spread forward in place from the tail of `dst`.
    let mut block = [0_u8; CONVERT_BLOCK_SIZE];
    for block_start in (0..row_count).step_by(block_row_count) {
        let block_rows = (row_count - block_start).min(block_row_count);
        let bit_offset = window.bit_offset + block_start;
        let block_window = ValidityWindow {
            bytes: window.bytes,
            bit_offset,
            valid_count: count_ones_bits(window.bytes, bit_offset, block_rows),
        };
        let valid_count = block_window.valid_count as usize;
        let block_dst = &mut dst[block_start * W..(block_start + block_rows) * W];
        if valid_count == block_rows {
            convert_plain_values(cursor, values, conversion, block_dst, page_value_count)?;
        } else if valid_count > 0 {
            let dense = &mut block[..valid_count * W];
            convert_plain_values(cursor, values, conversion, dense, page_value_count)?;
            spread_values::<W>(dense, block_window, block_dst);
        } else {
            // Every row of the block is null: nothing to convert.
        }
    }
    Ok(())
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
            let stored = &values[range];
            match output {
                DecimalWidth::Sixteen => {
                    convert_decimals_to_128(stored, stored_width.bytes_usize(), dst);
                }
                DecimalWidth::ThirtyTwo => {
                    convert_decimals_to_256(stored, stored_width.bytes_usize(), dst);
                }
            }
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
