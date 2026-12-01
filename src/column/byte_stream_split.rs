//! Decoding `BYTE_STREAM_SPLIT` pages: one step's rows from a page's streams, as stored or
//! converted. A page's values take the bytes PLAIN ones of their width do, so it shares
//! the PLAIN cursor (values consumed), its checks, and its skips; only the decode differs.
//!
//! Rows with nulls are decoded a block at a time onto the stack and spread
//! (`dense_blocks.rs`), or, at a width with no constant kernel, each run of valid rows
//! straight from the streams.

use std::convert::Infallible;

use super::chunk::{DecimalWidth, ValueWidth};
use super::conversion::{convert_fixed_decimals, decode_converted_rows};
use super::dense_blocks::decode_dense_blocks;
use super::errors::PageDecodeError;
use super::page::{RowValidity, Step, Target};
use super::plain::{advance_plain_fixed_values, values_size_error};
use crate::kernel::{
    ValidityWindow, decode_byte_stream_split, decode_byte_stream_split_width,
    spread_byte_stream_split_width,
};

/// Stored values a converted step decodes onto the stack at a time before converting
/// them: 4 KiB at the widest stored decimal, 32 bytes.
const CONVERT_BLOCK_VALUE_COUNT: usize = 128;

/// What a read writes for a `BYTE_STREAM_SPLIT` page's values, settled from the chunk's
/// values when the page's header is parsed: only fixed-width values are stored split.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SplitValues {
    /// Values of this width, written as they are stored.
    AsStored(ValueWidth),
    /// Decimals in a `FIXED_LEN_BYTE_ARRAY` of `stored_width` bytes, converted to a
    /// little-endian integer of `output` bytes.
    Decimal {
        stored_width: ValueWidth,
        output: DecimalWidth,
    },
}

impl SplitValues {
    /// The width of each value as stored, which is the count of streams.
    const fn stored_width(self) -> ValueWidth {
        match self {
            Self::AsStored(stored_width) | Self::Decimal { stored_width, .. } => stored_width,
        }
    }
}

/// Where a `BYTE_STREAM_SPLIT` page's reads are in its values: the dense values consumed.
///
/// The values section is one stream per byte of a value, each `values_size /
/// stored_width` bytes, a whole number the page's size checks proved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SplitCursor {
    /// Dense values read or skipped.
    cursor: u32,
    values: SplitValues,
}

impl SplitCursor {
    /// A cursor at the first of a page's `values`.
    pub(super) const fn new(values: SplitValues) -> Self {
        Self { cursor: 0, values }
    }

    /// Passes over `valid_count` values of `streams`, the values section of a page of
    /// `page_value_count` rows: a cursor advance, checked as a PLAIN one is.
    pub(super) fn skip(
        &mut self,
        streams: &[u8],
        valid_count: u32,
        page_value_count: u32,
    ) -> Result<(), PageDecodeError> {
        let stored_width = self.values.stored_width();
        let cursor = &mut self.cursor;
        advance_plain_fixed_values(cursor, streams, valid_count, stored_width, page_value_count)?;
        Ok(())
    }

    /// Checks, at the page's last row, that its rows read every value of `streams`, the
    /// values section of a page of `page_value_count` rows. A mixed page's streams gave
    /// its count of values before its levels were read, so this is where levels that
    /// disagree with them are found.
    // Note: until then such a page's rows are read from streams of the wrong length, each
    // value from the wrong bytes, and the error never comes if the page's last rows are
    // skipped. Only a malformed page does this. Finding it at once would take a count of
    // the page's valid rows when it is prepared, a pass over its levels that every
    // well-formed page would pay for.
    pub(super) fn check_page_end(
        self,
        streams: &[u8],
        page_value_count: u32,
    ) -> Result<(), PageDecodeError> {
        let size_read = u64::from(self.cursor) * u64::from(self.values.stored_width().bytes());
        if size_read != streams.len() as u64 {
            return Err(PageDecodeError::Page(values_size_error(
                page_value_count,
                size_read,
                streams,
            )));
        }
        Ok(())
    }

    /// Decodes one step's rows from `streams`, the values section of a page of
    /// `page_value_count` rows, into `target`, and moves past the step's values.
    pub(super) fn decode_step(
        &mut self,
        streams: &[u8],
        row_validity: RowValidity<'_>,
        target: Target<'_>,
        page_value_count: u32,
    ) -> Result<Step, PageDecodeError> {
        let row_count = target.row_count;
        let valid_count = row_validity.valid_count(row_count);
        let dst = target.values;
        let cursor = &mut self.cursor;
        match self.values {
            SplitValues::AsStored(value_width) => {
                let start = *cursor as usize;
                // Checks that the step's values are in the streams, so the kernels'
                // checks hold.
                advance_plain_fixed_values(
                    cursor,
                    streams,
                    valid_count,
                    value_width,
                    page_value_count,
                )?;
                decode_split_rows(streams, start, value_width, row_validity, dst);
            }
            SplitValues::Decimal {
                stored_width,
                output,
            } => {
                decode_converted_rows(output.value_width(), row_validity, dst, |dense| {
                    // The output widths are 16 and 32 bytes: a shift, not a division.
                    let count = dense.len() >> output.value_width().bytes().trailing_zeros();
                    let start = *cursor as usize;
                    let count = u32::try_from(count).unwrap_or(u32::MAX);
                    advance_plain_fixed_values(
                        cursor,
                        streams,
                        count,
                        stored_width,
                        page_value_count,
                    )?;
                    convert_split_decimals(streams, stored_width, start, output, dense);
                    Ok(())
                })?;
            }
        }
        Ok(Step::whole(row_count, valid_count, dst.len()))
    }
}

/// Decodes one step's rows from value `start` of `streams` into `dst`, which holds exactly
/// the step's rows of `value_width` bytes as they are stored. The caller checked that the
/// step's values are in the streams.
fn decode_split_rows(
    streams: &[u8],
    start: usize,
    value_width: ValueWidth,
    row_validity: RowValidity<'_>,
    dst: &mut [u8],
) {
    let width = value_width.bytes_usize();
    match row_validity {
        RowValidity::AllValid => match width {
            2 => _ = decode_split_values::<2>(streams, start, dst),
            4 => _ = decode_split_values::<4>(streams, start, dst),
            8 => _ = decode_split_values::<8>(streams, start, dst),
            16 => _ = decode_split_values::<16>(streams, start, dst),
            _ => decode_byte_stream_split_width(streams, width, start, dst),
        },
        RowValidity::AllNull => {}
        RowValidity::Mixed(window) => match width {
            2 => decode_split_blocks::<2>(streams, start, window, dst),
            4 => decode_split_blocks::<4>(streams, start, window, dst),
            8 => decode_split_blocks::<8>(streams, start, window, dst),
            16 => decode_split_blocks::<16>(streams, start, window, dst),
            _ => spread_byte_stream_split_width(streams, width, start, window, dst),
        },
    }
}

/// Decodes the valid rows of `window` from value `start` of `streams` into `dst`, `W`
/// bytes a row, a block at a time: onto the stack, then spread over the block's rows.
///
/// Kept out of line: the block is on the stack, and inlined into the per-step page read
/// that frame would be carried by every other step too.
#[inline(never)]
fn decode_split_blocks<const W: usize>(
    streams: &[u8],
    start: usize,
    window: ValidityWindow<'_>,
    dst: &mut [u8],
) {
    let mut next = start;
    let decoded = decode_dense_blocks::<W, Infallible>(window, dst, |dense| {
        next += decode_split_values::<W>(streams, next, dense);
        Ok(())
    });
    match decoded {
        Ok(()) => {}
        Err(never) => match never {},
    }
}

/// Decodes as many values from value `start` of `streams` as `dst` holds, `W` bytes
/// each, and returns how many.
fn decode_split_values<const W: usize>(streams: &[u8], start: usize, dst: &mut [u8]) -> usize {
    let (values, rest) = dst.as_chunks_mut::<W>();
    debug_assert_eq!(rest.len(), 0);
    decode_byte_stream_split::<W>(streams, start, values);
    values.len()
}

/// Decodes the decimals from value `start` of `streams`, `stored_width` bytes each, onto
/// the stack a block at a time, and converts each block into `dst`, `output` bytes a
/// value.
fn convert_split_decimals(
    streams: &[u8],
    stored_width: ValueWidth,
    start: usize,
    output: DecimalWidth,
    dst: &mut [u8],
) {
    let width = stored_width.bytes_usize();
    let output_size = output.value_width().bytes_usize();
    // A stored decimal is no wider than its output (`Chunk::new`), at most 32 bytes.
    let mut block = [0_u8; CONVERT_BLOCK_VALUE_COUNT * 32];
    let mut next = start;
    for outputs in dst.chunks_mut(CONVERT_BLOCK_VALUE_COUNT * output_size) {
        let count = outputs.len() / output_size;
        let stored = &mut block[..count * width];
        decode_byte_stream_split_width(streams, width, next, stored);
        convert_fixed_decimals(stored, stored_width, output, outputs);
        next += count;
    }
}
