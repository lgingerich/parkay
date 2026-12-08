//! A page's definition levels: what its first run tells of the whole page
//! ([`PageLevels`]), and turning levels into the leaf validity bitmap and any optional
//! ancestors' bitmaps, one step of entries at a time.
//!
//! The RLE decoders return the symbols a stream holds; what a level means (its maximum,
//! the threshold each ancestor is valid at) is decided here.

use std::ops::Range;

use super::layout::{PageValues, SlotValidity};
use super::output::AncestorOutput;
use super::repeated::{
    LeafLevels, LeafValidity, LevelBlock, LevelSource, LevelStream, LevelStreams, WalkBudget,
    WalkProgress, walk_levels_with,
};
use crate::encoding::rle::{
    BitPackedMsb, BitRleDecoder, ByteRleDecoder, ByteRun, ByteRunSink, bit_width_for_max,
    compact_plane,
};
use crate::errors::{PageReadError, RleError};
use crate::page::LevelsEncoding;
use crate::primitives::{
    BitCursor, BitMaskSlice, Bits, BitsMut, bytes_ge_mask_64, bytes_ge_mask_tail, copy_bits,
    count_ones_bits, fill_bits, select_bit, write_word_bits,
};

/// The bitmaps the levels of a step write: the leaf validity, when the read writes it,
/// and any optional ancestors'. The step's first slot is at the step's bit offset in
/// each.
pub(super) struct LevelsTarget<'a, 'b> {
    pub(super) leaf: Option<&'a mut [u8]>,
    pub(super) ancestors: &'a mut [AncestorOutput<'b>],
}

impl LevelsTarget<'_, '_> {
    /// A target that writes no bitmap: the levels of a dictionary page, which has none.
    pub(super) const fn empty() -> Self {
        Self {
            leaf: None,
            ancestors: &mut [],
        }
    }
}

/// Classification of a page's definition levels after inspecting the first run, and
/// where their decoding is.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum PageLevels {
    /// Every entry is valid for the leaf and every optional ancestor: a required page, or
    /// a first run of `definition_level_max` covering every entry.
    #[default]
    AllValid,
    /// The first run alone is a repeated run of `level < definition_level_max` covering
    /// every entry: every leaf slot is null, while an ancestor with `threshold <= level`
    /// is valid for every slot.
    AllNull { level: u8 },
    /// Flat nullable page (`definition_level_max == 1`) with bit-packed levels or several
    /// runs: decoded straight into the leaf validity bitmap.
    Flat(BitRleDecoder),
    /// Nested nullable page (`definition_level_max >= 2`) with bit-packed levels or
    /// several runs.
    Nested {
        decoder: ByteRleDecoder,
        max_level: u8,
    },
    /// Nullable page whose levels are deprecated V1 `BIT_PACKED`, decoded where they are
    /// stored, most significant bit first. A flat page's (`max_level == 1`) mix valid and
    /// null entries: it is classified by counting them.
    BitPackedMsb {
        decoder: BitPackedMsb,
        max_level: u8,
    },
}

// `PageLevels` sits in every page's state; keep it as small as one decoder.
const _: () = assert!(size_of::<PageLevels>() == 16);

/// Where a repeated page's repetition-level decoder stands.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum RepetitionLevels {
    /// Non-repeated column: no repetition levels.
    #[default]
    None,
    /// `repetition_level_max == 1`, RLE/bit-packed hybrid.
    OneBit(BitRleDecoder),
    /// `repetition_level_max >= 2`, RLE/bit-packed hybrid.
    MultiBit {
        decoder: ByteRleDecoder,
        max_level: u8,
    },
    /// Deprecated V1 `BIT_PACKED` repetition levels, MSB-first (`1..=8` bits).
    BitPackedMsb {
        decoder: BitPackedMsb,
        max_level: u8,
    },
}

// `RepetitionLevels` sits beside `PageLevels` in `ReadyPage`; keep it 16 bytes.
const _: () = assert!(size_of::<RepetitionLevels>() == 16);

impl RepetitionLevels {
    /// Initializes a repetition-level decoder for a repeated page of `entry_count` (`> 0`)
    /// entries with `repetition_level_max >= 1`.
    pub(super) fn new(
        levels: &[u8],
        encoding: LevelsEncoding,
        repetition_level_max: u8,
        entry_count: u32,
    ) -> Result<Self, PageReadError> {
        debug_assert!(entry_count > 0);
        if repetition_level_max == 0 {
            return Err(PageReadError::LevelsInvalid);
        }
        Ok(match (encoding, repetition_level_max) {
            (LevelsEncoding::Rle, 1) => Self::OneBit(BitRleDecoder::new()),
            (LevelsEncoding::Rle, _) => Self::MultiBit {
                decoder: ByteRleDecoder::new(bit_width_for_max(repetition_level_max)),
                max_level: repetition_level_max,
            },
            (LevelsEncoding::BitPacked, _) => Self::BitPackedMsb {
                decoder: BitPackedMsb::new(
                    levels,
                    entry_count,
                    bit_width_for_max(repetition_level_max),
                )?,
                max_level: repetition_level_max,
            },
        })
    }

    /// Checks whether the next entry's repetition level is `0`, without advancing `self`.
    ///
    /// Used to verify that the chunk's first entry and every V2 page's first entry start
    /// a top-level row.
    pub(super) fn next_level_is_zero(
        self,
        levels: &[u8],
        repetition_level_max: u8,
    ) -> Result<bool, PageReadError> {
        let mut copy = self;
        let mut block = LevelBlock::default();
        copy.fill_block(levels, 1, repetition_level_max, &mut block)?;
        Ok(block.ge_mask(1) == 0)
    }

    /// If the current (or next non-empty) run is a repeated run, returns
    /// `Some((value, remaining))` without consuming any entries.
    #[inline]
    fn peek_repeated_run(&mut self, levels: &[u8]) -> Result<Option<(u8, u32)>, RleError> {
        match self {
            Self::None => Err(RleError::UnexpectedEof),
            Self::OneBit(decoder) => Ok(decoder
                .peek_repeated_run(levels)?
                .map(|(bit, count)| (u8::from(bit), count))),
            Self::MultiBit { decoder, .. } => decoder.peek_repeated_run(levels),
            Self::BitPackedMsb { .. } => Ok(None),
        }
    }

    /// Consumes `count` entries from the current repeated run.
    #[inline]
    fn consume_repeated(&mut self, count: u32) {
        match self {
            Self::OneBit(decoder) => decoder.consume_repeated(count),
            Self::MultiBit { decoder, .. } => decoder.consume_repeated(count),
            Self::None | Self::BitPackedMsb { .. } => {
                debug_assert!(false, "consume_repeated on non-hybrid repetition levels");
            }
        }
    }

    /// Walks repetition levels only (up to `entry_budget` entries and `row_start_budget`
    /// row starts), stopping right before the `(row_start_budget + 1)`-th row start.
    ///
    /// Returns `(entries_consumed, row_starts_consumed, stopped_at_row_budget)`.
    pub(super) fn skip_rows(
        &mut self,
        levels: &[u8],
        repetition_level_max: u8,
        entry_budget: u32,
        row_start_budget: u32,
    ) -> Result<(u32, u32, bool), PageReadError> {
        let mut block = LevelBlock::default();
        let mut entries = 0_u32;
        let mut row_starts = 0_u32;
        // Bounded: each pass skips an entire repeated run or takes `1..=64` entries of
        // `entry_budget`, or stops at the row budget.
        while entries < entry_budget {
            let entries_left = entry_budget - entries;
            if let Some((rep, run_remaining)) = self.peek_repeated_run(levels)? {
                check_level(rep, repetition_level_max)?;
                if rep > 0 {
                    let take = run_remaining.min(entries_left);
                    self.consume_repeated(take);
                    entries += take;
                } else {
                    let room = row_start_budget - row_starts;
                    let take = run_remaining.min(room).min(entries_left);
                    if take > 0 {
                        self.consume_repeated(take);
                        entries += take;
                        row_starts += take;
                    }
                    if take < run_remaining && take < entries_left {
                        return Ok((entries, row_starts, true));
                    }
                }
                continue;
            }
            let align = self.bit_packed_align_hint();
            let block_count = if align > 0 && entries_left > align {
                align
            } else {
                entries_left.min(64)
            };
            let before = *self;
            self.fill_block(levels, block_count, repetition_level_max, &mut block)?;
            let valid_mask = u64::MAX.checked_shr(64 - block_count).unwrap_or(0);
            let starts = !block.ge_mask(1) & valid_mask;
            let room = row_start_budget - row_starts;
            let cut = select_bit(starts, room);
            if cut < block_count {
                *self = before;
                if cut > 0 {
                    self.fill_block(levels, cut, repetition_level_max, &mut block)?;
                }
                entries += cut;
                row_starts += room;
                return Ok((entries, row_starts, true));
            }
            entries += block_count;
            row_starts += starts.count_ones();
        }
        Ok((entries, row_starts, false))
    }

    /// Passes over `entry_count` repetition levels without writing anything.
    #[cfg(test)]
    #[expect(dead_code, reason = "retained for unit testing if needed")]
    pub(super) fn skip(&mut self, levels: &[u8], entry_count: u32) -> Result<(), PageReadError> {
        match self {
            Self::None => Ok(()),
            Self::OneBit(decoder) => {
                decoder.skip_bits(levels, entry_count)?;
                Ok(())
            }
            Self::MultiBit { decoder, max_level } => {
                skip_nested(decoder, *max_level, levels, entry_count)?;
                Ok(())
            }
            Self::BitPackedMsb { decoder, max_level } => {
                skip_nested(decoder, *max_level, levels, entry_count)?;
                Ok(())
            }
        }
    }
}

impl LevelSource for RepetitionLevels {
    #[inline]
    fn fill_block(
        &mut self,
        input: &[u8],
        count: u32,
        level_max: u8,
        block: &mut LevelBlock,
    ) -> Result<(), RleError> {
        match self {
            Self::None => Err(RleError::UnexpectedEof),
            Self::OneBit(decoder) => decoder.fill_block(input, count, level_max, block),
            Self::MultiBit { decoder, .. } => decoder.fill_block(input, count, level_max, block),
            Self::BitPackedMsb { decoder, .. } => {
                decoder.fill_block(input, count, level_max, block)
            }
        }
    }

    #[inline]
    fn bit_packed_align_hint(&self) -> u32 {
        match self {
            Self::MultiBit { decoder, .. } => decoder.bit_packed_align_hint(),
            Self::None | Self::OneBit(_) | Self::BitPackedMsb { .. } => 0,
        }
    }

    #[inline]
    fn peek_repeated_run(
        &mut self,
        input: &[u8],
        level_max: u8,
    ) -> Result<Option<(u8, u32)>, RleError> {
        if let Some((value, remaining)) = Self::peek_repeated_run(self, input)? {
            check_level(value, level_max)?;
            Ok(Some((value, remaining)))
        } else {
            Ok(None)
        }
    }

    #[inline]
    fn consume_repeated(&mut self, count: u32) {
        Self::consume_repeated(self, count);
    }
}

impl LevelSource for PageLevels {
    #[inline]
    fn fill_block(
        &mut self,
        input: &[u8],
        count: u32,
        level_max: u8,
        block: &mut LevelBlock,
    ) -> Result<(), RleError> {
        match self {
            Self::AllValid => {
                block.set_repeated(level_max, count);
                Ok(())
            }
            Self::AllNull { level } => {
                block.set_repeated(*level, count);
                Ok(())
            }
            Self::Flat(decoder) => decoder.fill_block(input, count, level_max, block),
            Self::Nested { decoder, .. } => decoder.fill_block(input, count, level_max, block),
            Self::BitPackedMsb { decoder, .. } => {
                decoder.fill_block(input, count, level_max, block)
            }
        }
    }

    #[inline]
    fn bit_packed_align_hint(&self) -> u32 {
        match self {
            Self::Nested { decoder, .. } => decoder.bit_packed_align_hint(),
            Self::AllValid | Self::AllNull { .. } | Self::Flat(_) | Self::BitPackedMsb { .. } => 0,
        }
    }

    #[inline]
    fn peek_repeated_run(
        &mut self,
        input: &[u8],
        level_max: u8,
    ) -> Result<Option<(u8, u32)>, RleError> {
        match self {
            Self::AllValid => Ok(Some((level_max, u32::MAX))),
            Self::AllNull { level } => {
                debug_assert!(*level <= level_max);
                Ok(Some((*level, u32::MAX)))
            }
            Self::Flat(decoder) => LevelSource::peek_repeated_run(decoder, input, level_max),
            Self::Nested { decoder, .. } => {
                LevelSource::peek_repeated_run(decoder, input, level_max)
            }
            Self::BitPackedMsb { .. } => Ok(None),
        }
    }

    #[inline]
    fn consume_repeated(&mut self, count: u32) {
        match self {
            Self::AllValid | Self::AllNull { .. } => {}
            Self::Flat(decoder) => decoder.consume_repeated(count),
            Self::Nested { decoder, .. } => decoder.consume_repeated(count),
            Self::BitPackedMsb { .. } => {
                debug_assert!(false, "consume_repeated on bit-packed definition levels");
            }
        }
    }
}

impl PageLevels {
    /// Classifies the definition levels `levels` of a nullable page of `entry_count`
    /// (`> 0`) entries.
    ///
    /// A page whose levels begin with one repeated run covering every entry is proven
    /// all-valid or all-null without decoding further; otherwise the decoder comes back
    /// with its first run loaded.
    ///
    /// # Errors
    ///
    /// Returns [`PageReadError::LevelsInvalid`] if `definition_level_max == 0`, and
    /// [`RleError`] if the first run is malformed, truncated, or holds a level above
    /// `definition_level_max`.
    pub(super) fn classify(
        levels: &[u8],
        levels_encoding: LevelsEncoding,
        definition_level_max: u8,
        entry_count: u32,
    ) -> Result<Self, PageReadError> {
        debug_assert!(entry_count > 0);
        if definition_level_max == 0 {
            return Err(PageReadError::LevelsInvalid);
        }
        Ok(match (levels_encoding, definition_level_max) {
            (LevelsEncoding::Rle, 1) => classify_flat(levels, entry_count)?,
            (LevelsEncoding::Rle, _) => classify_nested(levels, entry_count, definition_level_max)?,
            (LevelsEncoding::BitPacked, 1) => classify_bit_packed_flat(levels, entry_count)?,
            (LevelsEncoding::BitPacked, _) => Self::BitPackedMsb {
                decoder: BitPackedMsb::new(
                    levels,
                    entry_count,
                    bit_width_for_max(definition_level_max),
                )?,
                max_level: definition_level_max,
            },
        })
    }

    /// What the levels tell of the page's values before any is decoded.
    pub(super) const fn values(&self) -> PageValues {
        match self {
            Self::AllValid => PageValues::All,
            Self::AllNull { .. } => PageValues::None,
            // Flat levels classified as neither: their values are counted when decoded.
            Self::Flat(_) | Self::BitPackedMsb { max_level: 1, .. } => PageValues::Some,
            Self::Nested { .. } | Self::BitPackedMsb { .. } => PageValues::SomeOrNone,
        }
    }

    /// Fills the leaf validity and every ancestor bitmap of `target` as valid for
    /// `slot_count` slots from bit `bit_offset`. Used by [`Self::AllValid`], a required
    /// column's validity when the caller passes one, and a page decompressed straight
    /// into the caller's values.
    #[inline]
    pub(super) fn fill_all_valid(
        target: &mut LevelsTarget<'_, '_>,
        bit_offset: usize,
        slot_count: u32,
    ) {
        if let Some(validity) = target.leaf.as_deref_mut() {
            fill_bits(validity, bit_offset, slot_count, true);
        }
        for ancestor in &mut *target.ancestors {
            fill_bits(ancestor.buffer, bit_offset, slot_count, true);
        }
    }

    /// Decodes the levels of the next `entry_count` entries into `target`, from bit
    /// `bit_offset` of its bitmaps (leaf validity and any requested ancestor bitmaps in
    /// the same pass), and returns the validity of the slots they fill, one an entry.
    ///
    /// This is the one place levels become validity bits, for every value kind and
    /// encoding.
    pub(super) fn decode<'a>(
        &mut self,
        levels: &[u8],
        target: &'a mut LevelsTarget<'_, '_>,
        bit_offset: usize,
        entry_count: u32,
    ) -> Result<SlotValidity<'a>, RleError> {
        Ok(match self {
            Self::AllValid => {
                Self::fill_all_valid(target, bit_offset, entry_count);
                SlotValidity::AllValid
            }
            Self::AllNull { level } => {
                if let Some(validity) = target.leaf.as_deref_mut() {
                    fill_bits(validity, bit_offset, entry_count, false);
                }
                for ancestor in &mut *target.ancestors {
                    let is_valid = *level >= ancestor.threshold;
                    fill_bits(ancestor.buffer, bit_offset, entry_count, is_valid);
                    if !is_valid {
                        ancestor.null_count += entry_count;
                    }
                }
                SlotValidity::AllNull
            }
            Self::Flat(decoder) => {
                // Only a nullable column's page has levels, and `BatchTarget::reserve`
                // already validated that a nullable column provides a leaf validity bitmap.
                let Some(validity) = target.leaf.as_deref_mut() else {
                    debug_assert!(false, "nullable page requires a leaf validity bitmap");
                    return Err(RleError::UnexpectedEof);
                };
                let value_count = decoder.decode_bits(levels, validity, bit_offset, entry_count)?;
                if !target.ancestors.is_empty() {
                    // `definition_level_max == 1`, so every validated ancestor has
                    // `threshold == 1`, matching the leaf validity bits identically.
                    let null_count = entry_count - value_count;
                    for ancestor in &mut *target.ancestors {
                        copy_bits(
                            Bits {
                                bytes: validity,
                                bit_offset,
                            },
                            BitsMut {
                                bytes: ancestor.buffer,
                                bit_offset,
                            },
                            entry_count as usize,
                        );
                        ancestor.null_count += null_count;
                    }
                }
                if value_count == entry_count {
                    SlotValidity::AllValid
                } else if value_count == 0 {
                    SlotValidity::AllNull
                } else {
                    SlotValidity::Mixed(BitMaskSlice {
                        bytes: validity,
                        bit_offset,
                        ones_count: value_count,
                    })
                }
            }
            Self::Nested { decoder, max_level } => {
                decode_nested(decoder, *max_level, levels, target, bit_offset, entry_count)?
            }
            Self::BitPackedMsb { decoder, max_level } => {
                decode_nested(decoder, *max_level, levels, target, bit_offset, entry_count)?
            }
        })
    }

    /// Takes back the entries `dropped` of the step just decoded from `before`, whose
    /// first entry was at bit `bit_offset` of `target`: when byte arrays fill the values
    /// buffer, the step ends at the entry whose value did not fit, `dropped.start`, and
    /// the next read resumes there.
    ///
    /// The levels are restored and moved past the entries kept, and each ancestor's null
    /// count gives back the nulls among those dropped. Their bits stay written, and are
    /// written again by the next read.
    #[cold]
    #[inline(never)]
    pub(super) fn rewind_step(
        &mut self,
        before: Self,
        levels: &[u8],
        target: &mut LevelsTarget<'_, '_>,
        bit_offset: usize,
        dropped: Range<u32>,
    ) -> Result<(), PageReadError> {
        debug_assert!(dropped.start < dropped.end);
        *self = before;
        self.skip(levels, dropped.start)?;
        let dropped_count = dropped.end - dropped.start;
        for ancestor in &mut *target.ancestors {
            let dropped_valid_count = count_ones_bits(
                ancestor.buffer,
                bit_offset + dropped.start as usize,
                dropped_count as usize,
            );
            ancestor.null_count -= dropped_count - dropped_valid_count;
        }
        Ok(())
    }
}

/// Inputs to one repeated level-walk step.
#[derive(Debug, Clone, Copy)]
pub(super) struct RepeatedLevelsInput<'a> {
    pub(super) rep_bytes: &'a [u8],
    pub(super) def_bytes: &'a [u8],
    pub(super) leaf: LeafLevels,
    pub(super) leaf_nullable: bool,
    pub(super) bit_offset: u32,
    pub(super) budget: WalkBudget,
}

impl PageLevels {
    /// Walks both level streams of a repeated page in blocks of up to 64 entries, filling
    /// the leaf validity bitmap (when `input.leaf_nullable` and provided) and every
    /// attached ancestor buffer in `target`.
    pub(super) fn decode_repeated(
        &mut self,
        repetition: &mut RepetitionLevels,
        input: RepeatedLevelsInput<'_>,
        target: &mut LevelsTarget<'_, '_>,
    ) -> Result<WalkProgress, PageReadError> {
        let leaf_validity = if input.leaf_nullable {
            target.leaf.as_deref_mut().map(|bitmap| LeafValidity {
                bitmap,
                bit_offset: input.bit_offset,
            })
        } else {
            None
        };
        let mut streams = LevelStreams {
            repetition: LevelStream {
                decoder: *repetition,
                input: input.rep_bytes,
            },
            definition: LevelStream {
                decoder: *self,
                input: input.def_bytes,
            },
        };
        let progress = walk_levels_with(
            &mut streams,
            input.leaf,
            input.budget,
            leaf_validity,
            target.ancestors,
        )?;
        *repetition = streams.repetition.decoder;
        *self = streams.definition.decoder;
        Ok(progress)
    }
}

impl PageLevels {
    /// Passes over the levels of the next `entry_count` entries, returning how many are
    /// non-null values.
    pub(super) fn skip(&mut self, levels: &[u8], entry_count: u32) -> Result<u32, PageReadError> {
        match self {
            Self::AllValid => Ok(entry_count),
            Self::AllNull { .. } => Ok(0),
            Self::Flat(decoder) => Ok(decoder.skip_bits(levels, entry_count)?),
            Self::Nested { decoder, max_level } => {
                Ok(skip_nested(decoder, *max_level, levels, entry_count)?)
            }
            Self::BitPackedMsb { decoder, max_level } => {
                Ok(skip_nested(decoder, *max_level, levels, entry_count)?)
            }
        }
    }
}

/// Classifies the RLE/bit-packed hybrid levels of a flat page by their first run.
fn classify_flat(levels: &[u8], entry_count: u32) -> Result<PageLevels, RleError> {
    let mut decoder = BitRleDecoder::new();
    Ok(match decoder.first_repeated_run(levels)? {
        Some((true, count)) if count >= entry_count => PageLevels::AllValid,
        Some((false, count)) if count >= entry_count => PageLevels::AllNull { level: 0 },
        Some(_) | None => PageLevels::Flat(decoder),
    })
}

/// Classifies the deprecated 1-bit `BIT_PACKED` levels of a flat page by counting its valid
/// entries, most significant bit first: a page of one kind is all-valid or all-null, as
/// hybrid levels whose first run covers the page are, and is held to its values as
/// exactly. The bits past the last entry are padding and are not counted.
fn classify_bit_packed_flat(levels: &[u8], entry_count: u32) -> Result<PageLevels, RleError> {
    let decoder = BitPackedMsb::new(levels, entry_count, 1)?;
    // `new` found `levels` to hold `entry_count` bits.
    let whole_byte_count = (entry_count / 8) as usize;
    let tail_bit_count = entry_count % 8;
    let mut value_count = count_ones_bits(levels, 0, whole_byte_count * 8);
    if tail_bit_count > 0 {
        value_count += (levels[whole_byte_count] >> (8 - tail_bit_count)).count_ones();
    }
    Ok(match value_count {
        0 => PageLevels::AllNull { level: 0 },
        count if count == entry_count => PageLevels::AllValid,
        _ => PageLevels::BitPackedMsb {
            decoder,
            max_level: 1,
        },
    })
}

/// Classifies the RLE/bit-packed hybrid levels of a nested page, of levels up to
/// `max_level` (`>= 2`), by their first run.
fn classify_nested(levels: &[u8], entry_count: u32, max_level: u8) -> Result<PageLevels, RleError> {
    let mut decoder = ByteRleDecoder::new(bit_width_for_max(max_level));
    if let Some((level, count)) = decoder.first_repeated_run(levels)? {
        check_level(level, max_level)?;
        if count >= entry_count {
            if level == max_level {
                return Ok(PageLevels::AllValid);
            }
            return Ok(PageLevels::AllNull { level });
        }
    }
    Ok(PageLevels::Nested { decoder, max_level })
}

/// A stream of nested levels walked as [`ByteRun`]s: hybrid, or deprecated MSB-first.
pub(super) trait ByteRunStream: Copy {
    /// Bits per level.
    fn bit_width(&self) -> u8;

    /// Remaining lanes (`1..=7`) to reach a bit-packed group boundary, or `0`.
    #[inline]
    fn bit_packed_align_hint(&self) -> u32 {
        0
    }

    /// If the current (or next non-empty) run is a repeated run, returns
    /// `Some((value, remaining))` without consuming any symbols.
    #[inline]
    fn peek_repeated_run(&mut self, _input: &[u8]) -> Result<Option<(u8, u32)>, RleError> {
        Ok(None)
    }

    /// Consumes `count` symbols from the current repeated run.
    #[inline]
    fn consume_repeated(&mut self, _count: u32) {}

    /// Walks the next `count` levels of `input`, passing each stretch to `sink`.
    fn walk(
        &mut self,
        input: &[u8],
        count: u32,
        sink: &mut impl ByteRunSink,
    ) -> Result<(), RleError>;
}

impl ByteRunStream for ByteRleDecoder {
    fn bit_width(&self) -> u8 {
        Self::bit_width(self)
    }

    #[inline]
    fn bit_packed_align_hint(&self) -> u32 {
        Self::bit_packed_align_hint(self)
    }

    #[inline]
    fn peek_repeated_run(&mut self, input: &[u8]) -> Result<Option<(u8, u32)>, RleError> {
        Self::peek_repeated_run(self, input)
    }

    #[inline]
    fn consume_repeated(&mut self, count: u32) {
        Self::consume_repeated(self, count);
    }

    #[inline(always)]
    fn walk(
        &mut self,
        input: &[u8],
        count: u32,
        sink: &mut impl ByteRunSink,
    ) -> Result<(), RleError> {
        self.walk_runs(input, count, sink)
    }
}

impl ByteRunStream for BitPackedMsb {
    fn bit_width(&self) -> u8 {
        Self::bit_width(self)
    }

    fn walk(
        &mut self,
        input: &[u8],
        count: u32,
        sink: &mut impl ByteRunSink,
    ) -> Result<(), RleError> {
        self.walk_runs(input, count, sink)
    }
}

/// Checks a level is at most `max_level`.
#[inline]
pub(super) fn check_level(level: u8, max_level: u8) -> Result<(), RleError> {
    if level > max_level {
        return Err(RleError::ValueOutOfRange {
            value: u32::from(level),
            max: u32::from(max_level),
        });
    }
    Ok(())
}

/// Checks every level in `levels` is at most `max_level`, folding the maximum so the
/// loop auto-vectorizes and branches once per chunk.
#[inline]
pub(super) fn check_levels(levels: &[u8], max_level: u8) -> Result<(), RleError> {
    check_level(levels.iter().copied().fold(0_u8, u8::max), max_level)
}

/// The leaf validity of one stretch of levels: `level == max_level`.
#[derive(Clone, Copy)]
enum LeafBits {
    /// `count` entries, all valid or all null.
    Repeated { valid: bool, count: u32 },
    /// `count` (`1..=64`) entries, entry `i` valid when bit `i` of `mask` is set (bits at
    /// and above `count` are zero).
    Word { mask: u64, count: u32 },
}

/// Checks one stretch of levels against `max_level` and returns its leaf validity.
///
/// `bounded`: every value of the levels' bit width is at most `max_level`, so unpacked
/// levels need no check.
#[inline(always)]
fn leaf_bits(run: ByteRun<'_>, max_level: u8, bounded: bool) -> Result<LeafBits, RleError> {
    match run {
        ByteRun::Repeated { value, count } => {
            check_level(value, max_level)?;
            Ok(LeafBits::Repeated {
                valid: value == max_level,
                count,
            })
        }
        ByteRun::BitPlanes2 { bit0, bit1, count } => {
            // Two-bit levels have `max_level` 2 or 3; a 3 is out of range only for 2. One
            // plane is compacted either way.
            let threes = [bit0[0] & bit1[0], bit0[1] & bit1[1]];
            let mask = if max_level == 2 {
                if threes[0] | threes[1] != 0 {
                    return Err(RleError::ValueOutOfRange { value: 3, max: 2 });
                }
                compact_plane(bit1)
            } else {
                compact_plane(threes)
            };
            Ok(LeafBits::Word { mask, count })
        }
        ByteRun::Symbols(levels) => {
            if !bounded {
                check_levels(levels, max_level)?;
            }
            // At most 64 levels.
            let count = u32::try_from(levels.len()).unwrap_or(64);
            let mask = match <&[u8; 64]>::try_from(levels) {
                Ok(full) => bytes_ge_mask_64(full, max_level),
                Err(_) => bytes_ge_mask_tail(levels, max_level),
            };
            Ok(LeafBits::Word { mask, count })
        }
    }
}

/// True when every value of `bit_width` bits is at most `max_level`.
pub(super) const fn levels_bounded(bit_width: u8, max_level: u8) -> bool {
    (1_u16 << bit_width) == (max_level as u16) + 1
}

/// Ancestor validity bitmaps kept in inline stack [`BitCursor`]s during a nested or
/// repeated level decode step; schemas nested deeper than 8 optional ancestors fall back
/// to direct bit writes for the remaining ancestors.
pub(super) const INLINE_ANCESTOR_CURSORS: usize = 8;

/// Writes the leaf validity of levels walked as [`ByteRun`]s: `level == max_level`.
struct LeafSink<'a> {
    validity: &'a mut [u8],
    cursor: BitCursor,
    max_level: u8,
    /// Every value of the levels' bit width is at most `max_level`, so unpacked levels
    /// need no check.
    bounded: bool,
    valid_count: u32,
}

impl LeafSink<'_> {
    /// Checks one stretch of levels and writes its leaf validity, returning the
    /// stretch's entry count.
    #[inline(always)]
    fn push(&mut self, run: ByteRun<'_>) -> Result<u32, RleError> {
        Ok(match leaf_bits(run, self.max_level, self.bounded)? {
            // A constant `value` keeps the inlined fill free of a branch on it.
            LeafBits::Repeated { valid: true, count } => {
                self.cursor.push_repeated(self.validity, true, count);
                self.valid_count += count;
                count
            }
            LeafBits::Repeated {
                valid: false,
                count,
            } => {
                self.cursor.push_repeated(self.validity, false, count);
                count
            }
            LeafBits::Word { mask, count } => {
                self.cursor.push_word(self.validity, mask, count);
                self.valid_count += mask.count_ones();
                count
            }
        })
    }
}

impl ByteRunSink for LeafSink<'_> {
    #[inline(always)]
    fn run(&mut self, run: ByteRun<'_>) -> Result<(), RleError> {
        self.push(run)?;
        Ok(())
    }
}

/// Writes the leaf validity of levels walked as [`ByteRun`]s, and each ancestor's
/// (`level >= threshold`).
struct AncestorSink<'a, 'b, 'c> {
    leaf: LeafSink<'a>,
    ancestors: &'b mut [AncestorOutput<'c>],
    /// Cursors of the first `INLINE_ANCESTOR_CURSORS` ancestors.
    cursors: &'b mut [BitCursor],
    /// Bit of the next entry's slot in every bitmap.
    bit_offset: usize,
}

impl ByteRunSink for AncestorSink<'_, '_, '_> {
    #[inline(always)]
    fn run(&mut self, run: ByteRun<'_>) -> Result<(), RleError> {
        let count = self.leaf.push(run)?;
        apply_run_to_ancestors(self.ancestors, self.cursors, self.bit_offset, run);
        self.bit_offset += count as usize;
        Ok(())
    }
}

/// Counts the valid entries of levels walked as [`ByteRun`]s, checking them, without
/// writing.
struct CountSink {
    max_level: u8,
    bounded: bool,
    valid_count: u32,
}

impl ByteRunSink for CountSink {
    #[inline(always)]
    fn run(&mut self, run: ByteRun<'_>) -> Result<(), RleError> {
        self.valid_count += match leaf_bits(run, self.max_level, self.bounded)? {
            LeafBits::Repeated { valid: true, count } => count,
            LeafBits::Repeated { valid: false, .. } => 0,
            LeafBits::Word { mask, .. } => mask.count_ones(),
        };
        Ok(())
    }
}

/// Decodes `entry_count` levels walked as [`ByteRun`]s into `target` from bit
/// `bit_offset`: nested hybrid levels (`max_level >= 2`), and `BIT_PACKED` levels of any
/// maximum, flat ones included.
///
/// Kept out of line so the 64-byte unpack buffer and nested-level loops do not inflate
/// the per-step page read for flat columns.
#[inline(never)]
fn decode_nested<'a>(
    decoder: &mut impl ByteRunStream,
    max_level: u8,
    levels: &[u8],
    target: &'a mut LevelsTarget<'_, '_>,
    bit_offset: usize,
    entry_count: u32,
) -> Result<SlotValidity<'a>, RleError> {
    let Some(validity) = target.leaf.as_deref_mut() else {
        debug_assert!(false, "nullable page requires a leaf validity bitmap");
        return Err(RleError::UnexpectedEof);
    };
    let ancestors = &mut *target.ancestors;
    assert!((bit_offset + entry_count as usize).div_ceil(8) <= validity.len());
    let mut leaf = LeafSink {
        cursor: BitCursor::new(validity, bit_offset),
        validity,
        max_level,
        bounded: levels_bounded(decoder.bit_width(), max_level),
        valid_count: 0,
    };
    if ancestors.is_empty() {
        decoder.walk(levels, entry_count, &mut leaf)?;
    } else {
        let inline_count = ancestors.len().min(INLINE_ANCESTOR_CURSORS);
        let mut cursors = [BitCursor::default(); INLINE_ANCESTOR_CURSORS];
        for (cursor, ancestor) in cursors[..inline_count].iter_mut().zip(ancestors.iter()) {
            *cursor = BitCursor::new(ancestor.buffer, bit_offset);
        }
        let mut sink = AncestorSink {
            leaf,
            ancestors: &mut *ancestors,
            cursors: &mut cursors[..inline_count],
            bit_offset,
        };
        decoder.walk(levels, entry_count, &mut sink)?;
        leaf = sink.leaf;
        for (cursor, ancestor) in cursors[..inline_count].iter().zip(ancestors.iter_mut()) {
            cursor.finish(ancestor.buffer);
        }
    }
    let LeafSink {
        validity: leaf_validity,
        cursor,
        valid_count,
        ..
    } = leaf;
    cursor.finish(leaf_validity);
    if valid_count == entry_count {
        Ok(SlotValidity::AllValid)
    } else if valid_count == 0 {
        Ok(SlotValidity::AllNull)
    } else {
        Ok(SlotValidity::Mixed(BitMaskSlice {
            bytes: leaf_validity,
            bit_offset,
            ones_count: valid_count,
        }))
    }
}

/// Passes over the next `entry_count` nested levels, checking them, and returns how many
/// entries are non-null values.
fn skip_nested(
    decoder: &mut impl ByteRunStream,
    max_level: u8,
    levels: &[u8],
    entry_count: u32,
) -> Result<u32, RleError> {
    let mut sink = CountSink {
        max_level,
        bounded: levels_bounded(decoder.bit_width(), max_level),
        valid_count: 0,
    };
    decoder.walk(levels, entry_count, &mut sink)?;
    Ok(sink.valid_count)
}

/// Applies one checked stretch of levels to `ancestors` from bit `bit_offset`, streaming
/// the first `cursors.len()` ancestors through persistent [`BitCursor`]s and falling back
/// to direct bit writes for any beyond [`INLINE_ANCESTOR_CURSORS`]. Returns the
/// stretch's entry count.
#[inline]
fn apply_run_to_ancestors(
    ancestors: &mut [AncestorOutput<'_>],
    cursors: &mut [BitCursor],
    bit_offset: usize,
    run: ByteRun<'_>,
) -> u32 {
    let (inline, overflow) = ancestors.split_at_mut(cursors.len());
    match run {
        ByteRun::Repeated { value, count } => {
            for (ancestor, cursor) in inline.iter_mut().zip(cursors.iter_mut()) {
                let is_valid = value >= ancestor.threshold;
                cursor.push_repeated(ancestor.buffer, is_valid, count);
                if !is_valid {
                    ancestor.null_count += count;
                }
            }
            for ancestor in overflow {
                let is_valid = value >= ancestor.threshold;
                fill_bits(ancestor.buffer, bit_offset, count, is_valid);
                if !is_valid {
                    ancestor.null_count += count;
                }
            }
            count
        }
        ByteRun::BitPlanes2 { bit0, bit1, count } => {
            // `BatchTarget::reserve` holds `1 <= threshold <= max_level <= 3` for 2-bit
            // levels, and bits at and above `count` in `bit0` and `bit1` are zero.
            let mask_for = |threshold: u8| match threshold {
                1 => compact_plane([bit0[0] | bit1[0], bit0[1] | bit1[1]]),
                2 => compact_plane(bit1),
                3 => compact_plane([bit0[0] & bit1[0], bit0[1] & bit1[1]]),
                _ => 0,
            };
            for (ancestor, cursor) in inline.iter_mut().zip(cursors.iter_mut()) {
                let mask = mask_for(ancestor.threshold);
                cursor.push_word(ancestor.buffer, mask, count);
                ancestor.null_count += count - mask.count_ones();
            }
            for ancestor in overflow {
                let mask = mask_for(ancestor.threshold);
                write_word_bits(ancestor.buffer, bit_offset, mask, count);
                ancestor.null_count += count - mask.count_ones();
            }
            count
        }
        ByteRun::Symbols(levels) => {
            debug_assert!((1..=64).contains(&levels.len()));
            // At most 64 levels.
            let count = u32::try_from(levels.len()).unwrap_or(64);
            let full = <&[u8; 64]>::try_from(levels).ok();
            let mask_for = |threshold: u8| match full {
                Some(full) => bytes_ge_mask_64(full, threshold),
                None => bytes_ge_mask_tail(levels, threshold),
            };
            for (ancestor, cursor) in inline.iter_mut().zip(cursors.iter_mut()) {
                let mask = mask_for(ancestor.threshold);
                cursor.push_word(ancestor.buffer, mask, count);
                ancestor.null_count += count - mask.count_ones();
            }
            for ancestor in overflow {
                let mask = mask_for(ancestor.threshold);
                write_word_bits(ancestor.buffer, bit_offset, mask, count);
                ancestor.null_count += count - mask.count_ones();
            }
            count
        }
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::encoding::rle::tests::{GeneralTestRun, pack_msb_u8, serialize_general_runs};
    use crate::primitives::pack_lsb_u32;

    fn bit_at(bytes: &[u8], index: usize) -> bool {
        (bytes[index >> 3] >> (index & 7)) & 1 != 0
    }

    fn count_eq(levels: &[u8], target: u8) -> u32 {
        levels.iter().map(|&level| u32::from(level == target)).sum()
    }

    fn rle(
        levels: &[u8],
        definition_level_max: u8,
        value_count: u32,
    ) -> Result<PageLevels, PageReadError> {
        PageLevels::classify(
            levels,
            LevelsEncoding::Rle,
            definition_level_max,
            value_count,
        )
    }

    /// Decodes `entry_count` entries of `page` into a fresh leaf bitmap, returning it and
    /// the valid count.
    fn decode_leaf(
        page: &mut PageLevels,
        levels: &[u8],
        entry_count: u32,
    ) -> Result<(Vec<u8>, u32), PageReadError> {
        let mut validity = vec![0_u8; (entry_count as usize).div_ceil(8)];
        let mut target = LevelsTarget {
            leaf: Some(&mut validity),
            ancestors: &mut [],
        };
        let valid = match page.decode(levels, &mut target, 0, entry_count)? {
            SlotValidity::AllValid => entry_count,
            SlotValidity::AllNull => 0,
            SlotValidity::Mixed(mask) => mask.ones_count,
        };
        Ok((validity, valid))
    }

    #[test]
    fn flat_levels_classify_by_their_first_run() {
        let all_valid = [200_u8, 1, 1];
        assert_eq!(rle(&all_valid, 1, 100), Ok(PageLevels::AllValid));
        // An oversized first run still covers the whole page.
        assert_eq!(rle(&all_valid, 1, 50), Ok(PageLevels::AllValid));
        assert_eq!(
            rle(&[200, 1, 0], 1, 100),
            Ok(PageLevels::AllNull { level: 0 })
        );
        // A run shorter than the page, then another, is mixed.
        assert!(matches!(
            rle(&[20, 1, 10, 0], 1, 15),
            Ok(PageLevels::Flat(_))
        ));
        assert_eq!(
            rle(&[0x80], 1, 1),
            Err(PageReadError::Rle(RleError::UnexpectedEof))
        );
        assert_eq!(rle(&[], 0, 1), Err(PageReadError::LevelsInvalid));
    }

    #[test]
    fn nested_levels_classify_by_their_first_run() {
        let repeated = |level, count| {
            serialize_general_runs(
                &[GeneralTestRun::Repeated {
                    value: level,
                    count,
                }],
                2,
            )
            .0
        };
        assert_eq!(rle(&repeated(3, 50), 3, 50), Ok(PageLevels::AllValid));
        assert_eq!(
            rle(&repeated(2, 50), 3, 50),
            Ok(PageLevels::AllNull { level: 2 })
        );
        // A level above the maximum is an error even in a run shorter than the page.
        let out_of_range = Err(PageReadError::Rle(RleError::ValueOutOfRange {
            value: 3,
            max: 2,
        }));
        assert_eq!(rle(&repeated(3, 10), 2, 10), out_of_range);
        assert_eq!(rle(&repeated(3, 5), 2, 10), out_of_range);
        assert!(matches!(
            rle(&repeated(1, 5), 3, 10),
            Ok(PageLevels::Nested { max_level: 3, .. })
        ));
        assert_eq!(
            PageLevels::classify(&[0], LevelsEncoding::BitPacked, 0, 1),
            Err(PageReadError::LevelsInvalid)
        );
    }

    #[test]
    fn nested_levels_out_of_range_are_errors_in_every_form() {
        let out_of_range = Err(PageReadError::Rle(RleError::ValueOutOfRange {
            value: 3,
            max: 2,
        }));
        // A 3 in 2-bit bit-planes when `max_level == 2`, at every lane of a 15-group run.
        for bad_lane in [0_usize, 3, 7, 31, 32, 63, 64, 95, 96, 119] {
            let mut values = vec![1_u32; 120];
            values[bad_lane] = 3;
            let (encoded, _) = serialize_general_runs(&[GeneralTestRun::BitPacked { values }], 2);
            let mut page = rle(&encoded, 2, 120).unwrap();
            assert_eq!(
                decode_leaf(&mut page.clone(), &encoded, 120).map(|_| ()),
                out_of_range,
                "lane {bad_lane}"
            );
            assert_eq!(
                page.skip(&encoded, 120),
                out_of_range.map(|()| 0),
                "lane {bad_lane}"
            );
        }
        // A level of a wider bit width above the maximum.
        let (wide, _) = serialize_general_runs(
            &[GeneralTestRun::BitPacked {
                values: vec![0, 1, 2, 5, 0, 1, 2, 0],
            }],
            3,
        );
        assert_eq!(
            decode_leaf(&mut rle(&wide, 4, 8).unwrap(), &wide, 8).map(|_| ()),
            Err(PageReadError::Rle(RleError::ValueOutOfRange {
                value: 5,
                max: 4
            }))
        );
        // Deprecated MSB-first `BIT_PACKED`.
        let msb = pack_msb_u8(&[0, 1, 2, 3, 2], 2);
        let mut msb_page = PageLevels::classify(&msb, LevelsEncoding::BitPacked, 2, 5).unwrap();
        assert_eq!(
            decode_leaf(&mut msb_page, &msb, 5).map(|_| ()),
            out_of_range
        );
        // Levels before the bad one read fine.
        let (bad_fourth, _) = serialize_general_runs(
            &[GeneralTestRun::BitPacked {
                values: vec![0, 1, 2, 3, 0, 1, 2, 0],
            }],
            2,
        );
        let mut prefix_page = rle(&bad_fourth, 2, 3).unwrap();
        assert_eq!(
            decode_leaf(&mut prefix_page, &bad_fourth, 3).map(|(_, valid)| valid),
            Ok(1)
        );
    }

    #[test]
    fn truncated_final_groups_decode_and_reading_past_them_is_an_error() {
        for max_level in [2_u8, 3, 5, 7, 10, 15, 20, 40, 100, 200, 255] {
            let bit_width = bit_width_for_max(max_level);
            let values: Vec<u32> = (0_u32..20)
                .map(|i| (i * 7 + 1) % (u32::from(max_level) + 1))
                .collect();
            let packed = pack_lsb_u32(&values, bit_width);
            let backed_count = (packed.len() * 8 / usize::from(bit_width)).min(24);
            let mut encoded = vec![(3_u8 << 1) | 1];
            encoded.extend_from_slice(&packed);
            let levels: Vec<u8> = values.iter().map(|&v| u8::try_from(v).unwrap()).collect();

            let mut page = rle(&encoded, max_level, 20).unwrap();
            let mut validity = [0_u8; 4];
            let mut valid = 0;
            for (start, count) in [(0, 17), (17, 3)] {
                let mut target = LevelsTarget {
                    leaf: Some(&mut validity),
                    ancestors: &mut [],
                };
                let slot_validity = page.decode(&encoded, &mut target, start, count).unwrap();
                valid += slot_validity.value_count(count);
            }
            assert_eq!(valid, count_eq(&levels, max_level), "max_level {max_level}");
            for (i, &level) in levels.iter().enumerate() {
                assert_eq!(
                    bit_at(&validity, i),
                    level == max_level,
                    "max_level {max_level}"
                );
            }
            let past_end = u32::try_from(backed_count + 1).unwrap();
            assert_eq!(
                decode_leaf(
                    &mut rle(&encoded, max_level, 20).unwrap(),
                    &encoded,
                    past_end
                )
                .map(|_| ()),
                Err(PageReadError::Rle(RleError::UnexpectedEof)),
                "max_level {max_level}"
            );
        }
    }

    fn arb_level_run(max_level: u8) -> impl Strategy<Value = GeneralTestRun> {
        let max_u32 = u32::from(max_level);
        prop_oneof![
            (0_u32..=max_u32, 1_u32..160)
                .prop_map(|(value, count)| GeneralTestRun::Repeated { value, count }),
            prop::collection::vec(0_u32..=max_u32, 0..160).prop_map(|mut values| {
                values.truncate((values.len() / 8) * 8);
                GeneralTestRun::BitPacked { values }
            }),
        ]
    }

    proptest! {
        #[test]
        fn random_nested_levels_decode_skip_and_threshold(
            (max_level, runs) in (2_u8..=255).prop_flat_map(|max_level| {
                (Just(max_level), prop::collection::vec(arb_level_run(max_level), 1..12))
            }),
            trim in 0_usize..7,
            batch_sizes in prop::collection::vec(1_u32..140, 1..20),
            init_offset in 0_usize..8,
            ancestor_count in 1_usize..=10,
        ) {
            let (encoded, full_values) = serialize_general_runs(&runs, bit_width_for_max(max_level));
            if full_values.is_empty() {
                return Ok(());
            }
            let total = full_values.len().saturating_sub(trim).max(1);
            let levels: Vec<u8> =
                full_values[..total].iter().map(|&v| u8::try_from(v).unwrap()).collect();
            let total_u32 = u32::try_from(total).unwrap();
            // Thresholds spread over `1..=max_level`, more ancestors than inline cursors
            // at the top of the range.
            let thresholds: Vec<u8> = (0..ancestor_count)
                .map(|i| {
                    let step = usize::from(max_level) * (i + 1) / ancestor_count;
                    u8::try_from(step.max(1)).unwrap()
                })
                .collect();
            let bitmap_size = (init_offset + total).div_ceil(8);
            let mut leaf = vec![0x55_u8; bitmap_size];
            let mut ancestor_bitmaps = vec![vec![0xAA_u8; bitmap_size]; ancestor_count];

            let mut page = rle(&encoded, max_level, total_u32).unwrap();
            let mut skipper = page;
            let mut valid = 0_u32;
            let mut nulls = vec![0_u32; ancestor_count];
            let mut done = 0_usize;
            let mut step_index = 0_usize;
            while done < total {
                let take = (total - done).min(batch_sizes[step_index % batch_sizes.len()] as usize);
                step_index += 1;
                let take_u32 = u32::try_from(take).unwrap();
                let want = count_eq(&levels[done..done + take], max_level);
                prop_assert_eq!(skipper.skip(&encoded, take_u32).unwrap(), want);
                let mut ancestors: Vec<AncestorOutput<'_>> = ancestor_bitmaps
                    .iter_mut()
                    .zip(&thresholds)
                    .map(|(bitmap, &threshold)| AncestorOutput::validity_at(threshold, bitmap))
                    .collect();
                let mut target = LevelsTarget {
                    leaf: Some(&mut leaf),
                    ancestors: &mut ancestors,
                };
                valid += match page
                    .decode(&encoded, &mut target, init_offset + done, take_u32)
                    .unwrap()
                {
                    SlotValidity::AllValid => take_u32,
                    SlotValidity::AllNull => 0,
                    SlotValidity::Mixed(mask) => mask.ones_count,
                };
                for (null_count, ancestor) in nulls.iter_mut().zip(&ancestors) {
                    *null_count += ancestor.null_count;
                }
                done += take;
            }
            prop_assert_eq!(valid, count_eq(&levels, max_level));
            for (i, &level) in levels.iter().enumerate() {
                prop_assert_eq!(bit_at(&leaf, init_offset + i), level == max_level);
            }
            for ((bitmap, &threshold), &null_count) in
                ancestor_bitmaps.iter().zip(&thresholds).zip(&nulls)
            {
                let mut expected_nulls = 0;
                for (i, &level) in levels.iter().enumerate() {
                    prop_assert_eq!(bit_at(bitmap, init_offset + i), level >= threshold);
                    expected_nulls += u32::from(level < threshold);
                }
                prop_assert_eq!(null_count, expected_nulls);
            }
        }
    }

    #[test]
    fn rewind_step_restores_levels_and_ancestor_null_counts() {
        // Entries 0, 2, 4, 5 valid; 1, 3, 6, 7 null.
        let levels = [0x03, 0b0011_0101];
        let mut page = rle(&levels, 1, 8).unwrap();
        let before = page;
        let mut validity = [0_u8; 1];
        let mut ancestor_bitmap = [0_u8; 1];
        let mut ancestors = [AncestorOutput::validity_at(1, &mut ancestor_bitmap)];
        let mut target = LevelsTarget {
            leaf: Some(&mut validity),
            ancestors: &mut ancestors,
        };
        page.decode(&levels, &mut target, 0, 8).unwrap();
        assert_eq!(target.ancestors[0].null_count(), 4);
        // Keep only the first 2 slots (1 valid, 1 null).
        assert_eq!(
            page.rewind_step(before, &levels, &mut target, 0, 2..8),
            Ok(())
        );
        assert_eq!(target.ancestors[0].null_count(), 1);
        // Remaining 6 entries decode starting from entry 2 (3 valid: entries 2, 4, 5).
        assert_eq!(page.skip(&levels, 6), Ok(3));
    }

    #[test]
    fn mixed_page_collapses_all_valid_and_all_null_steps() {
        // Flat mixed page: 4 valid, 4 null, then 4 mixed (1, 0, 1, 0).
        // RLE: repeated 1 x 4, repeated 0 x 4, bit-packed 8 bits = 0b0000_0101.
        let flat_levels = [4_u8 << 1, 1, 4_u8 << 1, 0, (1_u8 << 1) | 1, 0b0000_0101];
        let mut flat = rle(&flat_levels, 1, 12).unwrap();
        assert!(matches!(flat, PageLevels::Flat(_)));
        let mut validity = [0_u8; 2];

        let mut leaf_only = LevelsTarget {
            leaf: Some(&mut validity),
            ancestors: &mut [],
        };
        assert!(matches!(
            flat.decode(&flat_levels, &mut leaf_only, 0, 4),
            Ok(SlotValidity::AllValid)
        ));
        assert!(matches!(
            flat.decode(&flat_levels, &mut leaf_only, 4, 4),
            Ok(SlotValidity::AllNull)
        ));
        assert!(matches!(
            flat.decode(&flat_levels, &mut leaf_only, 8, 4),
            Ok(SlotValidity::Mixed(mask)) if mask.ones_count == 2
        ));

        // Nested mixed page (`max_level == 2`): 4 valid (level 2), 4 null (level 1), 4 mixed.
        let (nested_levels, _) = serialize_general_runs(
            &[
                GeneralTestRun::Repeated { value: 2, count: 4 },
                GeneralTestRun::Repeated { value: 1, count: 4 },
                GeneralTestRun::BitPacked {
                    values: vec![2, 0, 2, 1, 0, 0, 0, 0],
                },
            ],
            bit_width_for_max(2),
        );
        let mut nested = rle(&nested_levels, 2, 12).unwrap();
        assert!(matches!(nested, PageLevels::Nested { .. }));
        let mut nested_validity = [0_u8; 2];

        let mut nested_target = LevelsTarget {
            leaf: Some(&mut nested_validity),
            ancestors: &mut [],
        };
        assert!(matches!(
            nested.decode(&nested_levels, &mut nested_target, 0, 4),
            Ok(SlotValidity::AllValid)
        ));
        assert!(matches!(
            nested.decode(&nested_levels, &mut nested_target, 4, 4),
            Ok(SlotValidity::AllNull)
        ));
        assert!(matches!(
            nested.decode(&nested_levels, &mut nested_target, 8, 4),
            Ok(SlotValidity::Mixed(mask)) if mask.ones_count == 2
        ));
    }

    #[test]
    fn repetition_skip_rows_fast_paths_long_repeated_runs_and_checks_bounds() {
        // Long repeated runs of `rep == 0` and `rep > 0` for both 1-bit and multi-bit
        // repetition levels.
        for (max_level, nonzero_rep) in [(1_u8, 1_u32), (2_u8, 2_u32)] {
            let bit_width = bit_width_for_max(max_level);
            // 500 zeros, 1000 nonzeros (continuing the 500th row), then 300 zeros.
            let (encoded, _) = serialize_general_runs(
                &[
                    GeneralTestRun::Repeated {
                        value: 0,
                        count: 500,
                    },
                    GeneralTestRun::Repeated {
                        value: nonzero_rep,
                        count: 1000,
                    },
                    GeneralTestRun::Repeated {
                        value: 0,
                        count: 300,
                    },
                ],
                bit_width,
            );
            let mut rep =
                RepetitionLevels::new(&encoded, LevelsEncoding::Rle, max_level, 1800).unwrap();

            // Stop mid-way through the first `rep == 0` run (row budget 200 < 500).
            assert_eq!(
                rep.skip_rows(&encoded, max_level, 1800, 200),
                Ok((200, 200, true))
            );
            // `row_start_budget == 0` right before a `rep == 0` consumes nothing and stops.
            assert_eq!(
                rep.skip_rows(&encoded, max_level, 1600, 0),
                Ok((0, 0, true))
            );
            // Row budget 300 consumes the remaining 300 zeros AND the 1000 continuations
            // of that 300th row, stopping right before the first zero of the third run.
            assert_eq!(
                rep.skip_rows(&encoded, max_level, 1600, 300),
                Ok((1300, 300, true))
            );
            // Exhausting `entry_budget` before hitting `row_start_budget` returns `false`.
            assert_eq!(
                rep.skip_rows(&encoded, max_level, 300, 500),
                Ok((300, 300, false))
            );
        }

        // `row_start_budget == 0` starting inside a `rep > 0` run skips the continuations
        // and stops right before the next `rep == 0`.
        let (encoded, _) = serialize_general_runs(
            &[
                GeneralTestRun::Repeated {
                    value: 2,
                    count: 400,
                },
                GeneralTestRun::Repeated {
                    value: 0,
                    count: 10,
                },
            ],
            bit_width_for_max(2),
        );
        let mut rep = RepetitionLevels::new(&encoded, LevelsEncoding::Rle, 2, 410).unwrap();
        assert_eq!(rep.skip_rows(&encoded, 2, 410, 0), Ok((400, 0, true)));
        assert_eq!(rep.next_level_is_zero(&encoded, 2), Ok(true));

        // Invalid `rep > max_level` in a repeated run is rejected with `ValueOutOfRange`.
        let (bad_multi, _) = serialize_general_runs(
            &[GeneralTestRun::Repeated {
                value: 3,
                count: 500,
            }],
            bit_width_for_max(2),
        );
        let mut bad_rep = RepetitionLevels::new(&bad_multi, LevelsEncoding::Rle, 2, 500).unwrap();
        assert_eq!(
            bad_rep.skip_rows(&bad_multi, 2, 500, 10),
            Err(PageReadError::Rle(RleError::ValueOutOfRange {
                value: 3,
                max: 2,
            }))
        );
    }
}
