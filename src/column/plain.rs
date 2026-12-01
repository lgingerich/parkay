//! Decoding PLAIN values as they are stored: fixed-width values, one-bit values, and
//! byte arrays, from a page's dense values into one step's rows, and moving a page's
//! PLAIN cursor past values a skip passes over.
//!
//! Values converted to another output form as they are decoded are in `conversion.rs`,
//! which shares the cursor helpers and errors here.

use std::ops::Range;

use super::chunk::{StoredForm, ValueWidth};
use super::conversion::decode_plain_converted_rows;
use super::errors::PageDecodeError;
use super::page::{
    ByteArrayOutput, DenseByteArrays, PageRows, RowValidity, Step, Target, ValuesDecode,
    decode_byte_array_rows,
};
use crate::kernel::{
    Bits, BitsMut, ByteArrayTruncated, copy_bits, decode_plain_byte_arrays, spread_bits,
    spread_values, spread_values_width, validate_utf8_byte_arrays,
};
use crate::page::PageError;

/// Decodes one step's PLAIN rows from `values`, the page's values section, into `target`:
/// the one `match` a PLAIN step on what the chunk's values are.
#[inline]
pub(super) fn decode_plain_step(
    cursor: &mut u32,
    values: &[u8],
    decode: ValuesDecode,
    row_validity: RowValidity<'_>,
    target: Target<'_>,
    page: PageRows,
) -> Result<Step, PageDecodeError> {
    let row_count = target.row_count;
    let valid_count = row_validity.valid_count(row_count);
    match decode {
        ValuesDecode::Fixed(value_width) => {
            let dst = target.values;
            let page_value_count = page.count;
            decode_plain_fixed_rows(
                cursor,
                values,
                value_width,
                row_validity,
                dst,
                page_value_count,
                row_count,
            )?;
            Ok(Step::whole(row_count, valid_count, dst.len()))
        }
        ValuesDecode::Converted(conversion) => {
            let dst = target.values;
            decode_plain_converted_rows(cursor, values, conversion, row_validity, dst, page.count)?;
            Ok(Step::whole(row_count, valid_count, dst.len()))
        }
        ValuesDecode::Bits => {
            let dst = BitsMut {
                bytes: target.values,
                bit_offset: target.bit_offset,
            };
            decode_plain_bit_rows(cursor, values, row_validity, dst, page.count, row_count)?;
            // A bitmap is handed whole to every step, so a step moves no values start.
            Ok(Step::whole(row_count, valid_count, 0))
        }
        ValuesDecode::ByteArray { validate_utf8 } => {
            let base_offset = target.base_offset;
            decode_byte_array_rows(
                row_validity,
                target,
                |dst_values, dense_offsets, dense_count| {
                    let dense = ByteArrayOutput {
                        values: dst_values,
                        offsets: dense_offsets,
                        base_offset,
                        validate_utf8,
                    };
                    decode_plain_dense_byte_arrays(
                        cursor,
                        values,
                        dense,
                        row_validity,
                        dense_count,
                        page,
                    )
                },
            )
        }
    }
}

/// Checks, at a page's last row, that its rows read every byte of `values`, the PLAIN
/// values section of a page of `page_value_count` rows whose values are stored as
/// `stored_form`.
pub(super) fn check_plain_page_end(
    cursor: u32,
    stored_form: StoredForm,
    values: &[u8],
    page_value_count: u32,
) -> Result<(), PageDecodeError> {
    let size_read = stored_form.plain_size_read(cursor);
    if size_read != values.len() as u64 {
        return Err(PageDecodeError::Page(values_size_error(
            page_value_count,
            size_read,
            values,
        )));
    }
    Ok(())
}

/// Decodes one step's PLAIN fixed-width rows from `values`, the page's dense values, into
/// `dst`, which holds exactly the step's `row_count` rows as they are stored: a copy when
/// the rows have no nulls, a spread over the null rows otherwise.
///
/// The row count is passed rather than found from `dst`: with a width known only at run
/// time that would be a division every step.
fn decode_plain_fixed_rows(
    cursor: &mut u32,
    values: &[u8],
    value_width: ValueWidth,
    row_validity: RowValidity<'_>,
    dst: &mut [u8],
    page_value_count: u32,
    row_count: u32,
) -> Result<(), PageError> {
    debug_assert_eq!(dst.len(), row_count as usize * value_width.bytes_usize());
    let valid_count = row_validity.valid_count(row_count);
    let dense_range =
        advance_plain_fixed_values(cursor, values, valid_count, value_width, page_value_count)?;
    let dense = &values[dense_range];
    match row_validity {
        RowValidity::AllValid => dst.copy_from_slice(dense),
        RowValidity::AllNull => {}
        // The widths of `INT32`/`FLOAT`, `INT64`/`DOUBLE`, float16, and UUIDs take the
        // branch-free 8-row table; every other width copies runs of valid rows.
        RowValidity::Mixed(window) => match value_width.bytes() {
            2 => spread_values::<2>(dense, window, dst),
            4 => spread_values::<4>(dense, window, dst),
            8 => spread_values::<8>(dense, window, dst),
            16 => spread_values::<16>(dense, window, dst),
            _ => spread_values_width(dense, window, dst, value_width.bytes_usize()),
        },
    }
    Ok(())
}

/// Decodes one step's PLAIN `BOOLEAN` rows from `values`, the page's dense bits, into
/// `dst`, the bitmap from the step's first row: a shifted copy when the rows have no
/// nulls, a bit-level deposit over the null rows otherwise.
///
/// A row that is null is left alone when the whole step is, and gets a `0` bit when the
/// deposit writes it, for free.
fn decode_plain_bit_rows(
    cursor: &mut u32,
    values: &[u8],
    row_validity: RowValidity<'_>,
    dst: BitsMut<'_>,
    page_value_count: u32,
    row_count: u32,
) -> Result<(), PageError> {
    let valid_count = row_validity.valid_count(row_count);
    let dense_bit_offset = advance_plain_bits(cursor, values, valid_count, page_value_count)?;
    let dense = Bits {
        bytes: values,
        bit_offset: dense_bit_offset,
    };
    match row_validity {
        RowValidity::AllValid => copy_bits(dense, dst, row_count as usize),
        RowValidity::AllNull => {}
        RowValidity::Mixed(window) => spread_bits(dense, window, dst, row_count as usize),
    }
    Ok(())
}

/// Decodes up to `valid_count` dense PLAIN byte arrays from `values`, the page's values
/// section, at `cursor`, into `dense` (whose offsets are `valid_count * 4` bytes),
/// stopping at the first value that does not fit in `dense.values`.
fn decode_plain_dense_byte_arrays(
    cursor: &mut u32,
    values: &[u8],
    dense: ByteArrayOutput<'_>,
    row_validity: RowValidity<'_>,
    valid_count: u32,
    page: PageRows,
) -> Result<DenseByteArrays, PageDecodeError> {
    let ByteArrayOutput {
        values: dst_values,
        offsets: dense_offsets,
        base_offset,
        validate_utf8,
    } = dense;
    let values_size = u32::try_from(values.len()).unwrap_or(u32::MAX);
    let decoded = decode_plain_byte_arrays(
        &values[*cursor as usize..],
        dst_values,
        dense_offsets,
        base_offset,
        valid_count,
    )
    .map_err(|ByteArrayTruncated| truncated_byte_arrays(page.count, values_size))?;
    *cursor += u32::try_from(decoded.src_consumed).unwrap_or(values_size - *cursor);
    if validate_utf8
        && !validate_utf8_byte_arrays(
            &dst_values[..decoded.dst_written],
            &dense_offsets[..decoded.rows as usize * 4],
            base_offset,
        )
    {
        return Err(PageDecodeError::InvalidUtf8);
    }
    // The values still to come in the page, as far as this step knows: the hint for a
    // full buffer takes their length prefixes off the bytes left.
    let values_left_min = match row_validity {
        RowValidity::AllValid => page.left,
        RowValidity::AllNull | RowValidity::Mixed(_) => valid_count,
    };
    Ok(DenseByteArrays {
        count: decoded.rows,
        bytes_written: decoded.dst_written,
        output_full_needed: decoded.next_value_size.map(|next_value_size| {
            (values_size - *cursor)
                .saturating_sub((values_left_min - decoded.rows).saturating_mul(4))
                .max(next_value_size)
        }),
    })
}

/// Advances `cursor` past `valid` one-bit values and returns the bit of `values`, the
/// page's dense bits, that the first of them is at.
pub(super) fn advance_plain_bits(
    cursor: &mut u32,
    values: &[u8],
    valid: u32,
    page_value_count: u32,
) -> Result<usize, PageError> {
    // In `u64`, so the end cannot wrap before it is compared with the page's bytes. It
    // is at most the page's value count, a `u32`, since every value read has a row.
    let end = u64::from(*cursor) + u64::from(valid);
    let size = end.div_ceil(8);
    if size > values.len() as u64 {
        return Err(values_size_error(page_value_count, size, values));
    }
    let start = *cursor as usize;
    *cursor += valid;
    Ok(start)
}

/// Advances `cursor` past `valid` fixed-width values and returns the bytes they take in
/// `values`, the page's dense values.
pub(super) fn advance_plain_fixed_values(
    cursor: &mut u32,
    values: &[u8],
    valid: u32,
    value_width: ValueWidth,
    page_value_count: u32,
) -> Result<Range<usize>, PageError> {
    // Checked in `u64`, so that no width times a count of values can wrap before it is
    // compared with the page's bytes. Past the check both ends fit in `values`, so the
    // same products in `usize` do not wrap either.
    let end = (u64::from(*cursor) + u64::from(valid)) * u64::from(value_width.bytes());
    if end > values.len() as u64 {
        return Err(values_size_error(page_value_count, end, values));
    }
    let width = value_width.bytes_usize();
    let start = *cursor as usize * width;
    *cursor += valid;
    Ok(start..*cursor as usize * width)
}

/// The page error for PLAIN `values` that are not the `expected` bytes long.
pub(super) fn values_size_error(page_value_count: u32, expected: u64, values: &[u8]) -> PageError {
    PageError::ValuesSize {
        values: page_value_count,
        expected,
        // A page's bytes fit a `u32`: its header counts them in one.
        found: u32::try_from(values.len()).unwrap_or(u32::MAX),
    }
}

/// The page error for PLAIN byte arrays that end inside a value.
pub(super) const fn truncated_byte_arrays(
    page_value_count: u32,
    values_size: u32,
) -> PageDecodeError {
    PageDecodeError::Page(PageError::ValuesSize {
        values: page_value_count,
        expected: values_size as u64 + 1,
        found: values_size,
    })
}
