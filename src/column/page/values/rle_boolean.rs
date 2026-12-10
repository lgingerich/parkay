//! `RLE` `BOOLEAN` values: a 4-byte length, then a hybrid stream of bit width 1.

use crate::column::layout::blocks::decode_nullable_bit_blocks;
use crate::column::layout::{PageValues, SlotValidity, Step, ValuesTarget, values_size_error};
use crate::column::selection::RowSelectionMut;
use crate::encoding::rle::BitRleDecoder;
use crate::errors::PageReadError;
use crate::errors::RleError;
use crate::primitives::BitsMut;

/// Bytes of the length prefix ahead of an `RLE` `BOOLEAN` page's stream.
const RLE_BOOLEAN_LENGTH_PREFIX_SIZE: u32 = 4;

/// Where an `RLE` `BOOLEAN` page's reads are in its stream: the stream's decoder.
///
/// The stream carries no value count, so its end is held to its page at the page's last
/// row: the run holding the last value must end the stream, its own values left over
/// accepted. A bit-packed run is padded to a group of 8 by every writer (arrow-rs and
/// parquet-java), and a repeated run longer than the page needs is accepted alike, as
/// arrow-rs accepts it; any byte after that run is an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::column::page) struct RleBooleanCursor {
    decoder: BitRleDecoder,
}

impl RleBooleanCursor {
    /// A cursor at the first value of the stream in `values`, the raw values section of a
    /// page of `page_entry_count` entries holding `page_values`.
    ///
    /// The 4-byte length prefix ahead of the stream is checked here: it must be the rest
    /// of the section exactly, because a writer gives the stream's length and nothing
    /// follows it. A page of nothing but nulls holds no values, and its writer may store
    /// nothing at all (no prefix) or an empty stream; in nested columns a page with mixed
    /// definition levels all below `definition_level_max` also holds no values.
    pub(super) fn begin(
        values: &[u8],
        page_values: PageValues,
        page_entry_count: u32,
    ) -> Result<Self, PageReadError> {
        let cursor = Self {
            decoder: BitRleDecoder::new(),
        };
        if values.is_empty() && matches!(page_values, PageValues::None | PageValues::SomeOrNone) {
            return Ok(cursor);
        }
        let Some((length, stream)) = values.split_first_chunk::<4>() else {
            let expected = u64::from(RLE_BOOLEAN_LENGTH_PREFIX_SIZE);
            return Err(values_size_error(page_entry_count, expected, values));
        };
        let length = u32::from_le_bytes(*length);
        if u64::from(length) != stream.len() as u64 {
            let expected = u64::from(length) + u64::from(RLE_BOOLEAN_LENGTH_PREFIX_SIZE);
            return Err(values_size_error(page_entry_count, expected, values));
        }
        Ok(cursor)
    }

    /// Slices the RLE stream off the raw `values` section, past its 4-byte length prefix
    /// (or empty for an all-null page that stored no prefix).
    #[inline]
    fn stream(values: &[u8]) -> &[u8] {
        values
            .get(RLE_BOOLEAN_LENGTH_PREFIX_SIZE as usize..)
            .unwrap_or(&[])
    }

    /// Passes over `value_count` values of `values`.
    pub(super) fn skip(&mut self, values: &[u8], value_count: u32) -> Result<(), PageReadError> {
        self.decoder.skip_bits(Self::stream(values), value_count)?;
        Ok(())
    }

    /// Checks, at the page's last entry, that the run holding its last value ends the
    /// stream inside `values`, the values section of a page of `page_entry_count` entries.
    pub(in crate::column::page) fn check_page_end(
        self,
        values: &[u8],
        page_entry_count: u32,
    ) -> Result<(), PageReadError> {
        let stream = Self::stream(values);
        let size_read = self.decoder.size_read();
        if size_read != stream.len() as u64 {
            // The sizes are the section's, prefix included: a stream that was read has
            // one (an empty section with `size_read == 0` matched `stream.len() == 0`).
            let prefix = u64::from(RLE_BOOLEAN_LENGTH_PREFIX_SIZE);
            return Err(PageReadError::ValuesSize {
                values: page_entry_count,
                expected: size_read + prefix,
                found: u32::try_from(values.len()).unwrap_or(u32::MAX),
            });
        }
        Ok(())
    }

    /// Decodes one step's slots from `values` into `target`, whose values are the bitmap
    /// through the step's last slot, and moves past the step's values. A slot that is
    /// null is left alone when the whole step is, and gets a `0` bit otherwise.
    pub(in crate::column::page) fn decode_step(
        &mut self,
        values: &[u8],
        slot_validity: SlotValidity<'_>,
        target: ValuesTarget<'_>,
    ) -> Result<Step, PageReadError> {
        let stream = Self::stream(values);
        let ValuesTarget {
            values: bytes,
            bit_offset,
            slot_count,
            ..
        } = target;
        let dst = BitsMut { bytes, bit_offset };
        decode_nullable_bit_blocks::<RleError>(slot_validity, dst, slot_count, |dense, count| {
            self.decoder
                .decode_bits_uncounted(stream, dense.bytes, dense.bit_offset, count)
        })?;
        // A bitmap is handed whole to every step, so a step moves no values start.
        Ok(Step::whole(
            slot_count,
            slot_validity.value_count(slot_count),
            0,
        ))
    }

    /// Filters `count` dense (non-null) `RLE` `BOOLEAN` values against `target` directly
    /// from the run stream, evaluating repeated runs once per run and combining the
    /// result into `selection` at `sel_offset` with bitwise AND.
    pub(in crate::column::page) fn filter_dense(
        &mut self,
        values: &[u8],
        target: bool,
        selection: &mut RowSelectionMut<'_>,
        sel_offset: u32,
        count: u32,
    ) -> Result<(), PageReadError> {
        let stream = Self::stream(values);
        let mut done = 0_u32;
        while done < count {
            let remaining = count - done;
            if let Some((run_val, run_rem)) = self.decoder.peek_repeated_run(stream)? {
                let take = remaining.min(run_rem);
                self.decoder.consume_repeated(take);
                if run_val != target {
                    selection.fill_range(sel_offset + done, take, false);
                }
                done += take;
            } else {
                let take = remaining.min(64);
                let bits = self.decoder.decode_word(stream, take)?;
                let mask = if target { bits } else { !bits };
                selection.and_range(sel_offset + done, &mask.to_le_bytes(), 0, take);
                done += take;
            }
        }
        Ok(())
    }
}
