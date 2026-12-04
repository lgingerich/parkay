//! PLAIN values: fixed-width values and bits back to back, or length-prefixed byte arrays.

use crate::column::errors::DecodeError;
use crate::column::layout::byte_array::{
    ByteArrayOutput, decode_byte_array_rows, decode_plain_byte_arrays,
};
use crate::column::layout::convert::decode_plain_converted_rows;
use crate::column::layout::{
    DenseByteArrays, PageRows, RowValidity, Step, StoredForm, Target, ValuesDecode,
    advance_plain_bits, advance_plain_fixed_values, check_values_read, truncated_byte_arrays,
};
use crate::encoding::plain::skip_plain_byte_arrays;
use crate::encoding::{ByteArrayTruncated, ValueWidth};
use crate::primitives::{
    Bits, BitsMut, copy_bits, spread_bits, spread_values, spread_values_width,
};

/// Where a PLAIN page's reads are in its values section.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::column::page) struct PlainCursor {
    /// Dense values read or skipped for fixed-width values and bits, bytes for byte
    /// arrays.
    cursor: u32,
}

impl PlainCursor {
    /// A cursor at the first of a page's values.
    pub(super) const fn new() -> Self {
        Self { cursor: 0 }
    }

    /// Decodes one step's rows from `values`, the page's values section, into `target`:
    /// the one `match` a PLAIN step on what the chunk's values are.
    #[inline]
    pub(super) fn decode_step(
        &mut self,
        values: &[u8],
        decode: ValuesDecode,
        row_validity: RowValidity<'_>,
        target: Target<'_, '_>,
        page: PageRows,
    ) -> Result<Step, DecodeError> {
        let cursor = &mut self.cursor;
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
                decode_plain_converted_rows(
                    cursor,
                    values,
                    conversion,
                    row_validity,
                    dst,
                    page.count,
                )?;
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
                decode_byte_array_rows(row_validity, target, validate_utf8, |output| {
                    decode_plain_dense_byte_arrays(cursor, values, output, row_validity, page)
                })
            }
        }
    }

    /// Passes over `valid_count` values, stored as `stored_form`, of `values`, the values
    /// section of a page of `page_value_count` rows.
    pub(super) fn skip(
        &mut self,
        values: &[u8],
        valid_count: u32,
        stored_form: StoredForm,
        page_value_count: u32,
    ) -> Result<(), DecodeError> {
        let cursor = &mut self.cursor;
        match stored_form {
            StoredForm::Fixed(value_width) => {
                advance_plain_fixed_values(
                    cursor,
                    values,
                    valid_count,
                    value_width,
                    page_value_count,
                )?;
            }
            StoredForm::Bits => {
                advance_plain_bits(cursor, values, valid_count, page_value_count)?;
            }
            StoredForm::ByteArray => {
                // A page's bytes fit a `u32`: its header counts them in one.
                let values_size = u32::try_from(values.len()).unwrap_or(u32::MAX);
                let skipped = skip_plain_byte_arrays(&values[*cursor as usize..], valid_count)
                    .map_err(|ByteArrayTruncated| {
                        truncated_byte_arrays(page_value_count, values_size)
                    })?;
                *cursor += u32::try_from(skipped).unwrap_or(values_size - *cursor);
            }
        }
        Ok(())
    }

    /// Checks, at a page's last row, that its rows read every byte of `values`, the PLAIN
    /// values section of a page of `page_value_count` rows whose values are stored as
    /// `stored_form`.
    pub(super) fn check_page_end(
        self,
        stored_form: StoredForm,
        values: &[u8],
        page_value_count: u32,
    ) -> Result<(), DecodeError> {
        check_values_read(
            stored_form.plain_size_read(self.cursor),
            values,
            page_value_count,
        )
    }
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
) -> Result<(), DecodeError> {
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
) -> Result<(), DecodeError> {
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

/// Decodes dense PLAIN byte arrays from `values`, the page's values section, at `cursor`,
/// into `output`, one for each of its offsets, stopping at the first value that does not
/// fit in `output.values`.
fn decode_plain_dense_byte_arrays(
    cursor: &mut u32,
    values: &[u8],
    output: ByteArrayOutput<'_>,
    row_validity: RowValidity<'_>,
    page: PageRows,
) -> Result<DenseByteArrays, DecodeError> {
    let valid_count = u32::try_from(output.offsets.len() / 4).unwrap_or(u32::MAX);
    let values_size = u32::try_from(values.len()).unwrap_or(u32::MAX);
    let decoded = decode_plain_byte_arrays(&values[*cursor as usize..], output)
        .map_err(|ByteArrayTruncated| truncated_byte_arrays(page.count, values_size))?;
    *cursor += decoded.src_consumed;
    // The values still to come in the page, as far as this step knows: the hint for a
    // full buffer takes their length prefixes off the bytes left.
    let values_left_min = match row_validity {
        RowValidity::AllValid => page.left,
        RowValidity::AllNull | RowValidity::Mixed(_) => valid_count,
    };
    DenseByteArrays::new(decoded, || {
        let value_size_left = (values_size - *cursor)
            .saturating_sub((values_left_min - decoded.rows).saturating_mul(4));
        Ok(u64::from(value_size_left))
    })
}
