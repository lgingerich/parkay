//! `BYTE_STREAM_SPLIT` values: one stream per byte of a stored value.

use std::convert::Infallible;

use crate::encoding::byte_stream_split::{
    decode_byte_stream_split, decode_byte_stream_split_width, eval_byte_stream_split,
    spread_byte_stream_split_width,
};
use crate::encoding::{NumericCompareOp, ValueWidth, WIDTH_FOUR};
use crate::errors::PageReadError;
use crate::read::column::layout::blocks::decode_nullable_fixed_blocks;
use crate::read::column::layout::convert::{
    convert_split_decimals, convert_split_int32_to_narrow, decode_decimal_slots,
    decode_narrow_int_slots,
};
use crate::read::column::layout::{
    DecimalWidth, NarrowIntWidth, SlotValidity, Step, ValuesTarget, advance_plain_fixed_values,
    values_size_error,
};
use crate::read::column::selection::RowSelectionMut;

/// What a read writes for a `BYTE_STREAM_SPLIT` page's values, settled from the chunk's
/// values when the page's header is parsed: only fixed-width values are stored split.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::read::column) enum SplitValues {
    /// Values of this width, written as they are stored.
    AsStored(ValueWidth),
    /// 4-byte `INT32` values narrowed to 1-byte or 2-byte little-endian integers.
    Int32Narrow(NarrowIntWidth),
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
            Self::Int32Narrow(_) => WIDTH_FOUR,
        }
    }
}

/// Where a `BYTE_STREAM_SPLIT` page's reads are in its values: the dense values consumed.
///
/// The values section is one stream per byte of a value, each `values_size /
/// stored_width` bytes, a whole number the page's size checks proved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::read::column::page) struct SplitCursor {
    /// Dense values read or skipped.
    cursor: u32,
    values: SplitValues,
}

impl SplitCursor {
    /// A cursor at the first of a page's `values`.
    pub(super) const fn new(values: SplitValues) -> Self {
        Self { cursor: 0, values }
    }

    /// Passes over `value_count` values of `streams`, the values section of a page of
    /// `page_entry_count` entries: a cursor advance, checked as a PLAIN one is.
    pub(super) fn skip(
        &mut self,
        streams: &[u8],
        value_count: u32,
        page_entry_count: u32,
    ) -> Result<(), PageReadError> {
        let stored_width = self.values.stored_width();
        let cursor = &mut self.cursor;
        advance_plain_fixed_values(cursor, streams, value_count, stored_width, page_entry_count)?;
        Ok(())
    }

    /// Evaluates `op` directly on `BYTE_STREAM_SPLIT` byte streams without interleaving.
    pub(super) fn eval(
        &mut self,
        streams: &[u8],
        page_entry_count: u32,
        op: NumericCompareOp,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(), PageReadError> {
        let count = selection.row_count();
        let start = self.cursor as usize;
        let stored_width = self.values.stored_width();
        advance_plain_fixed_values(
            &mut self.cursor,
            streams,
            count,
            stored_width,
            page_entry_count,
        )?;
        eval_byte_stream_split(streams, start, op, selection.bits_mut(), count);
        Ok(())
    }

    /// Checks, at the page's last entry, that its entries read every value of `streams`,
    /// the values section of a page of `page_entry_count` entries. A mixed page's streams
    /// gave its count of values before its levels were read, so this is where levels that
    /// disagree with them are found.
    // Note: until then such a page's slots are read from streams of the wrong length,
    // each value from the wrong bytes, and the error never comes if the page's last
    // entries are skipped. Only a malformed page does this. Finding it at once would take
    // a count of the page's non-null entries when it is prepared, a pass over its levels
    // that every well-formed page would pay for.
    pub(super) fn check_page_end(
        self,
        streams: &[u8],
        page_entry_count: u32,
    ) -> Result<(), PageReadError> {
        let size_read = u64::from(self.cursor) * u64::from(self.values.stored_width().bytes());
        if size_read != streams.len() as u64 {
            return Err(values_size_error(page_entry_count, size_read, streams));
        }
        Ok(())
    }

    /// Decodes one step's slots from `streams`, the values section of a page of
    /// `page_entry_count` entries, into `target`, and moves past the step's values.
    pub(super) fn decode_step(
        &mut self,
        streams: &[u8],
        slot_validity: SlotValidity<'_>,
        target: ValuesTarget<'_>,
        page_entry_count: u32,
        dense_staging: &mut Vec<u8>,
    ) -> Result<Step, PageReadError> {
        let slot_count = target.slot_count;
        let value_count = slot_validity.value_count(slot_count);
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
                    value_count,
                    value_width,
                    page_entry_count,
                )?;
                decode_split_slots(
                    streams,
                    start,
                    value_width,
                    slot_validity,
                    dst,
                    dense_staging,
                );
            }
            SplitValues::Int32Narrow(output) => {
                decode_narrow_int_slots(output, slot_validity, dst, dense_staging, |dense| {
                    let count = dense.len() >> output.value_width().bytes().trailing_zeros();
                    let start = *cursor as usize;
                    let count = u32::try_from(count).unwrap_or(u32::MAX);
                    advance_plain_fixed_values(
                        cursor,
                        streams,
                        count,
                        WIDTH_FOUR,
                        page_entry_count,
                    )?;
                    convert_split_int32_to_narrow(streams, start, output, dense);
                    Ok::<(), PageReadError>(())
                })?;
            }
            SplitValues::Decimal {
                stored_width,
                output,
            } => {
                decode_decimal_slots(output, slot_validity, dst, dense_staging, |dense| {
                    // The output widths are 16 and 32 bytes: a shift, not a division.
                    let count = dense.len() >> output.value_width().bytes().trailing_zeros();
                    let start = *cursor as usize;
                    let count = u32::try_from(count).unwrap_or(u32::MAX);
                    advance_plain_fixed_values(
                        cursor,
                        streams,
                        count,
                        stored_width,
                        page_entry_count,
                    )?;
                    convert_split_decimals(streams, stored_width, start, output, dense);
                    Ok(())
                })?;
            }
        }
        Ok(Step::whole(slot_count, value_count, dst.len()))
    }
}

/// Decodes one step's rows from value `start` of `streams` into `dst`, which holds exactly
/// the step's rows of `value_width` bytes as they are stored. The caller checked that the
/// step's values are in the streams.
fn decode_split_slots(
    streams: &[u8],
    start: usize,
    value_width: ValueWidth,
    slot_validity: SlotValidity<'_>,
    dst: &mut [u8],
    dense_staging: &mut Vec<u8>,
) {
    let width = value_width.bytes_usize();
    match width {
        2 => decode_split_const_width::<2>(streams, start, slot_validity, dst, dense_staging),
        4 => decode_split_const_width::<4>(streams, start, slot_validity, dst, dense_staging),
        8 => decode_split_const_width::<8>(streams, start, slot_validity, dst, dense_staging),
        16 => decode_split_const_width::<16>(streams, start, slot_validity, dst, dense_staging),
        _ => match slot_validity {
            SlotValidity::AllValid => decode_byte_stream_split_width(streams, width, start, dst),
            SlotValidity::AllNull => {}
            SlotValidity::Mixed(window) => {
                spread_byte_stream_split_width(streams, width, start, window, dst);
            }
        },
    }
}

/// Decodes `W`-byte `BYTE_STREAM_SPLIT` rows via [`decode_nullable_fixed_blocks`].
#[inline]
fn decode_split_const_width<const W: usize>(
    streams: &[u8],
    start: usize,
    slot_validity: SlotValidity<'_>,
    dst: &mut [u8],
    dense_staging: &mut Vec<u8>,
) {
    let mut next = start;
    let decoded =
        decode_nullable_fixed_blocks::<W, Infallible>(slot_validity, dst, dense_staging, |dense| {
            let (values, rest) = dense.as_chunks_mut::<W>();
            debug_assert_eq!(rest.len(), 0);
            decode_byte_stream_split::<W>(streams, next, values);
            next += values.len();
            Ok(())
        });
    match decoded {
        Ok(()) => {}
        Err(never) => match never {},
    }
}
