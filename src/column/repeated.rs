//! A repeated column's two level streams turned into offsets and validity, a block of up
//! to 64 entries at a time ("Levels to offsets, in bulk" in
//! `docs/subsystems/columns.md`).
//!
//! One rule gives every array's length: an entry opens a slot at depth `j` when its
//! repetition level is `<= j` and its definition level is `>= D_j` (`D_0 = 0`). Rows are
//! the slots of depth 0, and the leaf's slots are those of depth `R`, the chunk's maximum
//! repetition level. Each block of entries becomes 64-bit masks, one bit an entry, and
//! every buffer is a few word operations on them: no step looks at one entry at a time.
//!
//! The pieces, bottom up: a [`LevelBlock`] answers `ge_mask` for one stream's block,
//! [`LevelSource`] fills one from a decoder, [`LevelBlocks`] derives row starts and slot
//! masks, [`append_validity`] and [`append_offsets`] write one buffer's share of a block,
//! [`Cut`] ends a block early at a budget, and [`walk_levels`] ties them together over a
//! run of entries.
//!
//! Not yet reached from `read`: the next increment maps `AncestorOutput` onto
//! [`SlotBuffer`] and calls [`walk_levels`] from the page's level decoding.

use super::output::{AncestorBuffer, AncestorOutput};
use crate::encoding::rle::{
    BitPackedMsb, BitRleDecoder, ByteRleDecoder, ByteRun, ByteRunSink, compact_plane,
};
use crate::errors::RleError;
use crate::primitives::{bytes_ge_mask_64, compress_bits, select_bit, write_word_bits};

/// Entries in a full block: one bit each in a `u64` mask.
pub(super) const BLOCK_ENTRY_COUNT_MAX: u32 = 64;

/// The largest offset a 32-bit Arrow offsets buffer holds.
pub(super) const OFFSET_MAX: u32 = i32::MAX.cast_unsigned();

/// The low `count` (`0..=64`) bits set: the entries of a block below entry `count`.
#[inline]
fn below(count: u32) -> u64 {
    debug_assert!(count <= BLOCK_ENTRY_COUNT_MAX);
    u64::MAX
        .checked_shr(BLOCK_ENTRY_COUNT_MAX - count)
        .unwrap_or(0)
}

/// How a [`LevelBlock`] holds its levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LevelForm {
    /// Every entry has this level.
    Repeated(u8),
    /// One-bit levels (`0` or `1`): entry `i`'s level is bit `i` of `bits` (bits at and
    /// above `count` are zero).
    Bits1(u64),
    /// Two-bit levels (`0..=3`): entry `i`'s level is bit `i` of `bit0` plus twice bit
    /// `i` of `bit1` (bits at and above `count` are zero).
    BitPlanes2 { bit0: u64, bit1: u64 },
    /// Entry `i`'s level is `bytes[i]`.
    Bytes,
}

/// Up to 64 levels of one stream, in a form that answers [`Self::ge_mask`].
#[derive(Debug, Clone)]
pub(super) struct LevelBlock {
    form: LevelForm,
    /// Entries in the block (`0..=64`).
    count: u32,
    /// The levels in the [`LevelForm::Bytes`] form; bytes at and above `count` are stale.
    /// Kept in every form so a block reused across a walk is not zeroed each time.
    bytes: [u8; 64],
}

impl Default for LevelBlock {
    fn default() -> Self {
        Self {
            form: LevelForm::Repeated(0),
            count: 0,
            bytes: [0; 64],
        }
    }
}

impl LevelBlock {
    /// Entries in the block (`0..=64`).
    pub(super) const fn count(&self) -> u32 {
        self.count
    }

    /// Bit `i` set when entry `i`'s level is `>= threshold`; bits at and above
    /// [`Self::count`] are zero.
    #[inline]
    pub(super) fn ge_mask(&self, threshold: u8) -> u64 {
        if threshold == 0 {
            return below(self.count);
        }
        match self.form {
            LevelForm::Repeated(level) => {
                if level >= threshold {
                    below(self.count)
                } else {
                    0
                }
            }
            LevelForm::Bits1(bits) => {
                if threshold == 1 {
                    bits
                } else {
                    0
                }
            }
            LevelForm::BitPlanes2 { bit0, bit1 } => match threshold {
                1 => bit0 | bit1,
                2 => bit1,
                3 => bit0 & bit1,
                _ => 0,
            },
            // Stale bytes past `count` are masked off, so the fixed 64-byte compare serves
            // a short block too.
            LevelForm::Bytes => bytes_ge_mask_64(&self.bytes, threshold) & below(self.count),
        }
    }

    /// Empties the block for the next fill.
    #[inline]
    fn clear(&mut self) {
        self.form = LevelForm::Repeated(0);
        self.count = 0;
    }

    /// Replaces the block with `count` (`<= 64`) entries all at `level`.
    #[inline]
    pub(super) fn set_repeated(&mut self, level: u8, count: u32) {
        debug_assert!(count <= BLOCK_ENTRY_COUNT_MAX);
        self.form = LevelForm::Repeated(level);
        self.count = count;
    }

    /// Moves a compact block into the byte form, so a stretch of other levels can follow
    /// it.
    fn unpack_to_bytes(&mut self) {
        let count = self.count as usize;
        match self.form {
            LevelForm::Bytes => return,
            LevelForm::Repeated(level) => {
                self.bytes[..count].fill(level);
            }
            LevelForm::Bits1(bits) => {
                for (index, level) in self.bytes[..count].iter_mut().enumerate() {
                    *level = ((bits >> index) & 1) as u8;
                }
            }
            LevelForm::BitPlanes2 { bit0, bit1 } => {
                for (index, level) in self.bytes[..count].iter_mut().enumerate() {
                    *level = (((bit0 >> index) & 1) | (((bit1 >> index) & 1) << 1)) as u8;
                }
            }
        }
        self.form = LevelForm::Bytes;
    }

    /// Appends `count` entries of `level`.
    #[inline]
    fn push_repeated(&mut self, level: u8, count: u32) {
        debug_assert!(self.count + count <= BLOCK_ENTRY_COUNT_MAX);
        // A block that is one repeated run (most of a page of long lists, or of null
        // lists) stays a constant and answers `ge_mask` with a compare.
        if self.count == 0 {
            self.form = LevelForm::Repeated(level);
            self.count = count;
            return;
        }
        if self.form == LevelForm::Repeated(level) {
            self.count += count;
            return;
        }
        if level <= 3 {
            let mask = below(count) << self.count;
            let add0 = if level & 1 != 0 { mask } else { 0 };
            let add1 = if level & 2 != 0 { mask } else { 0 };
            match self.form {
                LevelForm::BitPlanes2 { bit0, bit1 } => {
                    self.form = LevelForm::BitPlanes2 {
                        bit0: bit0 | add0,
                        bit1: bit1 | add1,
                    };
                    self.count += count;
                    return;
                }
                LevelForm::Repeated(prev) if prev <= 3 => {
                    let prev_mask = below(self.count);
                    let cur0 = if prev & 1 != 0 { prev_mask } else { 0 };
                    let cur1 = if prev & 2 != 0 { prev_mask } else { 0 };
                    self.form = LevelForm::BitPlanes2 {
                        bit0: cur0 | add0,
                        bit1: cur1 | add1,
                    };
                    self.count += count;
                    return;
                }
                LevelForm::Bits1(bits) => {
                    self.form = LevelForm::BitPlanes2 {
                        bit0: bits | add0,
                        bit1: add1,
                    };
                    self.count += count;
                    return;
                }
                _ => {}
            }
        }
        self.unpack_to_bytes();
        let start = self.count as usize;
        self.bytes[start..start + count as usize].fill(level);
        self.count += count;
    }

    /// Appends one level a byte.
    #[inline]
    fn push_symbols(&mut self, levels: &[u8]) {
        debug_assert!(self.count as usize + levels.len() <= BLOCK_ENTRY_COUNT_MAX as usize);
        if levels.len() <= 8
            && matches!(
                self.form,
                LevelForm::BitPlanes2 { .. } | LevelForm::Repeated(0..=3) | LevelForm::Bits1(_)
            )
            && levels.iter().all(|&l| l <= 3)
        {
            let mut add0 = 0_u64;
            let mut add1 = 0_u64;
            for (i, &l) in levels.iter().enumerate() {
                add0 |= u64::from(l & 1) << i;
                add1 |= u64::from((l >> 1) & 1) << i;
            }
            self.push_bit_pair(add0, add1, levels.len() as u32);
            return;
        }
        self.unpack_to_bytes();
        let start = self.count as usize;
        self.bytes[start..start + levels.len()].copy_from_slice(levels);
        // At most 64 levels.
        self.count += levels.len() as u32;
    }

    /// Appends `count` two-bit levels given as their two bits' masks: entry `i`'s level
    /// is bit `i` of `bit0` plus twice bit `i` of `bit1`.
    #[inline]
    fn push_bit_pair(&mut self, bit0: u64, bit1: u64, count: u32) {
        debug_assert!(self.count + count <= BLOCK_ENTRY_COUNT_MAX);
        if self.count == 0 {
            self.form = LevelForm::BitPlanes2 { bit0, bit1 };
            self.count = count;
            return;
        }
        if let LevelForm::BitPlanes2 {
            bit0: cur0,
            bit1: cur1,
        } = self.form
        {
            let shift = self.count;
            self.form = LevelForm::BitPlanes2 {
                bit0: cur0 | (bit0 << shift),
                bit1: cur1 | (bit1 << shift),
            };
            self.count += count;
            return;
        }
        if let LevelForm::Repeated(level) = self.form
            && level <= 3
        {
            let mask = below(self.count);
            let cur0 = if level & 1 != 0 { mask } else { 0 };
            let cur1 = if level & 2 != 0 { mask } else { 0 };
            let shift = self.count;
            self.form = LevelForm::BitPlanes2 {
                bit0: cur0 | (bit0 << shift),
                bit1: cur1 | (bit1 << shift),
            };
            self.count += count;
            return;
        }
        self.unpack_to_bytes();
        let start = self.count as usize;
        // Bounded: at most 64 entries.
        for (index, level) in self.bytes[start..start + count as usize]
            .iter_mut()
            .enumerate()
        {
            *level = (((bit0 >> index) & 1) | (((bit1 >> index) & 1) << 1)) as u8;
        }
        self.count += count;
    }

    /// Replaces the block with `count` one-bit levels, entry `i`'s being bit `i` of
    /// `bits`, of which `ones_count` are set.
    #[inline]
    fn set_bits(&mut self, bits: u64, ones_count: u32, count: u32) {
        debug_assert!(count <= BLOCK_ENTRY_COUNT_MAX);
        self.count = count;
        if ones_count == count {
            self.form = LevelForm::Repeated(1);
        } else if ones_count == 0 {
            self.form = LevelForm::Repeated(0);
        } else {
            self.form = LevelForm::Bits1(bits & below(count));
        }
    }
}

/// Returns an error for the first level above `level_max`, or none.
#[inline]
fn check_level(level: u8, level_max: u8) -> Result<(), RleError> {
    if level > level_max {
        return Err(RleError::ValueOutOfRange {
            value: u32::from(level),
            max: u32::from(level_max),
        });
    }
    Ok(())
}

/// Fills a [`LevelBlock`] from the [`ByteRun`]s of a decoder's walk, checking every level.
struct BlockSink<'a> {
    block: &'a mut LevelBlock,
    level_max: u8,
}

impl ByteRunSink for BlockSink<'_> {
    #[inline(always)]
    fn run(&mut self, run: ByteRun<'_>) -> Result<(), RleError> {
        match run {
            ByteRun::Repeated { value, count } => {
                check_level(value, self.level_max)?;
                self.block.push_repeated(value, count);
            }
            ByteRun::BitPlanes2 { bit0, bit1, count } => {
                let bit0 = compact_plane(bit0);
                let bit1 = compact_plane(bit1);
                // The entries above the maximum: a 3 when it is 2, any 2 or 3 when it is
                // 1. Planes' bits at and above `count` are zero.
                let above_max = match self.level_max {
                    0 => bit0 | bit1,
                    1 => bit1,
                    2 => bit0 & bit1,
                    _ => 0,
                };
                if above_max != 0 {
                    let index = above_max.trailing_zeros();
                    let level = ((bit0 >> index) & 1) | (((bit1 >> index) & 1) << 1);
                    check_level(level as u8, self.level_max)?;
                }
                self.block.push_bit_pair(bit0, bit1, count);
            }
            ByteRun::Symbols(levels) => {
                // The maximum folded first, so the loop vectorizes and branches once.
                check_level(levels.iter().copied().fold(0, u8::max), self.level_max)?;
                self.block.push_symbols(levels);
            }
        }
        Ok(())
    }
}

/// A level decoder that hands its next levels a block at a time. `Copy`, so a walk can
/// save one before a block and go back to it when the block is cut short.
pub(super) trait LevelSource: Copy {
    /// Replaces `block` with the next `count` (`<= 64`) levels of `input`, each checked to
    /// be at most `level_max`.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if `input` is malformed or truncated, or
    /// [`RleError::ValueOutOfRange`] for a level above `level_max`.
    fn fill_block(
        &mut self,
        input: &[u8],
        count: u32,
        level_max: u8,
        block: &mut LevelBlock,
    ) -> Result<(), RleError>;
}

impl LevelSource for ByteRleDecoder {
    #[inline]
    fn fill_block(
        &mut self,
        input: &[u8],
        count: u32,
        level_max: u8,
        block: &mut LevelBlock,
    ) -> Result<(), RleError> {
        debug_assert!(count <= BLOCK_ENTRY_COUNT_MAX);
        block.clear();
        self.walk_runs(input, count, &mut BlockSink { block, level_max })
    }
}

impl LevelSource for BitPackedMsb {
    fn fill_block(
        &mut self,
        input: &[u8],
        count: u32,
        level_max: u8,
        block: &mut LevelBlock,
    ) -> Result<(), RleError> {
        debug_assert!(count <= BLOCK_ENTRY_COUNT_MAX);
        block.clear();
        self.walk_runs(input, count, &mut BlockSink { block, level_max })
    }
}

impl LevelSource for BitRleDecoder {
    #[inline]
    fn fill_block(
        &mut self,
        input: &[u8],
        count: u32,
        level_max: u8,
        block: &mut LevelBlock,
    ) -> Result<(), RleError> {
        debug_assert!(count <= BLOCK_ENTRY_COUNT_MAX);
        // One-bit levels are 0 or 1, which the decoder checks of a repeated run; every
        // one-bit stream has a maximum of at least 1.
        debug_assert!(level_max >= 1);
        block.clear();
        if count == 0 {
            return Ok(());
        }
        let mut bits = [0_u8; 8];
        let ones_count = self.decode_bits(input, &mut bits, 0, count)?;
        block.set_bits(u64::from_le_bytes(bits), ones_count, count);
        Ok(())
    }
}

/// The levels that open a slot at one depth: an entry opens one when its repetition level
/// is `<= depth` and its definition level is `>= definition_level` (`D_depth`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SlotLevel {
    /// Repeated nodes on the path down to the slot's node: 0 for rows.
    pub(super) depth: u8,
    /// `D_depth`: the definition level of the depth's repeated node, 0 for rows.
    pub(super) definition_level: u8,
}

/// The repetition and definition levels of the same entries.
#[derive(Debug, Clone, Default)]
pub(super) struct LevelBlocks {
    pub(super) repetition: LevelBlock,
    pub(super) definition: LevelBlock,
}

impl LevelBlocks {
    /// Entries in the blocks.
    pub(super) fn count(&self) -> u32 {
        debug_assert_eq!(self.repetition.count(), self.definition.count());
        self.repetition.count()
    }

    /// The entries that start a new element at `depth` or above: repetition level
    /// `<= depth`. At depth 0 these are the row starts.
    #[inline]
    pub(super) fn starts(&self, depth: u8) -> u64 {
        match depth.checked_add(1) {
            Some(threshold) => !self.repetition.ge_mask(threshold) & below(self.count()),
            // Every level is at most 255: every entry starts one.
            None => below(self.count()),
        }
    }

    /// The entries that open a slot at `slot`'s depth.
    ///
    /// Note: an entry that continues a list (repetition level `r > 0`) while its
    /// definition level says that list is absent is accepted, as arrow-rs accepts it, and
    /// gets no slot at that depth: no writer emits one, and the arrays stay in bounds
    /// with monotonic offsets. Rejecting it would need a bit a depth carried across
    /// blocks, whether the last entry left that depth's list open.
    #[inline]
    pub(super) fn slots(&self, slot: SlotLevel) -> u64 {
        self.starts(slot.depth) & self.definition.ge_mask(slot.definition_level)
    }
}

/// What one buffer has taken so far. A walk takes it in and gives it back, so a caller
/// keeps it across calls.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[expect(
    clippy::struct_field_names,
    reason = "every field counts something, and the qualifier goes last in a name"
)]
pub(super) struct SlotCounts {
    /// Slots written: bits of a validity bitmap, or offsets before the trailing one.
    pub(super) slot_count: u32,
    /// Null slots written to a validity bitmap.
    pub(super) null_count: u32,
    /// Child slots counted by an offsets buffer: its trailing offset.
    pub(super) child_count: u32,
}

/// One block's masks for a validity bitmap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ValidityMasks {
    /// The entries that open a slot at the bitmap's depth.
    pub(super) slots: u64,
    /// The entries valid for the bitmap's node: definition level `>=` its threshold.
    pub(super) valid: u64,
}

/// Appends a bit to `bitmap` for each set bit of `masks.slots`, the bit of `masks.valid`
/// at that entry, from bit `counts.slot_count`; returns the counts with the slots and
/// nulls added.
///
/// `bitmap` must hold `counts.slot_count + masks.slots.count_ones()` bits.
#[inline]
pub(super) fn append_validity(
    bitmap: &mut [u8],
    counts: SlotCounts,
    masks: ValidityMasks,
) -> SlotCounts {
    let slot_count = masks.slots.count_ones();
    if slot_count == 0 {
        return counts;
    }
    // Slots that run from entry 0 with no gap (every block in which every entry opens a
    // slot at this depth, cut short or not) need no packing: the bits go in as they are.
    let bits = if masks.slots & masks.slots.wrapping_add(1) == 0 {
        masks.valid & masks.slots
    } else {
        compress_bits(masks.valid, masks.slots)
    };
    write_word_bits(bitmap, counts.slot_count as usize, bits, slot_count);
    SlotCounts {
        slot_count: counts.slot_count + slot_count,
        null_count: counts.null_count + (slot_count - bits.count_ones()),
        ..counts
    }
}

/// One block's masks for an offsets buffer of a repeated node at depth `k`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct OffsetMasks {
    /// The entries that open a slot at depth `k - 1`: one offset each.
    pub(super) parents: u64,
    /// The entries that open a slot at depth `k`: the elements counted.
    pub(super) children: u64,
}

/// Writes offset `index` of `offsets` as 32-bit little endian.
#[inline]
fn write_offset(offsets: &mut [u8], index: usize, offset: u32) {
    debug_assert!(offset <= OFFSET_MAX);
    offsets[index * 4..index * 4 + 4].copy_from_slice(&offset.to_le_bytes());
}

/// Appends an offset to `offsets` for each set bit `p` of `masks.parents`, the child
/// slots before it (`counts.child_count` plus the children of the block below `p`), from
/// offset `counts.slot_count`; returns the counts with the parents and children added.
///
/// One store a list, nothing a value: a block inside one long list writes nothing. The
/// offset after the last parent is the returned `child_count`, written by
/// [`write_trailing_offset`]. `offsets` must hold `counts.slot_count +
/// masks.parents.count_ones()` offsets, and the children must keep `child_count` at most
/// [`OFFSET_MAX`].
#[inline]
pub(super) fn append_offsets(
    offsets: &mut [u8],
    counts: SlotCounts,
    masks: OffsetMasks,
) -> SlotCounts {
    let parent_count = masks.parents.count_ones();
    let child_count = masks.children.count_ones();
    if parent_count == 0 {
        return SlotCounts {
            child_count: counts.child_count + child_count,
            ..counts
        };
    }
    let start = counts.slot_count as usize;
    if child_count == 0 {
        // Every parent in this block has zero children (null/empty list runs): fill with
        // the constant current `child_count` without per-bit popcounts.
        let bytes = counts.child_count.to_le_bytes();
        let dst = &mut offsets[start * 4..(start + parent_count as usize) * 4];
        for chunk in dst.as_chunks_mut::<4>().0 {
            *chunk = bytes;
        }
        return SlotCounts {
            slot_count: counts.slot_count + parent_count,
            ..counts
        };
    }
    let mut parents_left = masks.parents;
    let mut index = start;
    // Bounded: each pass clears one of at most 64 set bits.
    while parents_left != 0 {
        let low_bit = parents_left & parents_left.wrapping_neg();
        let children_before = (masks.children & (low_bit - 1)).count_ones();
        write_offset(offsets, index, counts.child_count + children_before);
        index += 1;
        parents_left ^= low_bit;
    }
    SlotCounts {
        slot_count: counts.slot_count + parent_count,
        child_count: counts.child_count + child_count,
        ..counts
    }
}

/// Writes the offset after the last parent slot of `counts`: the child slots so far.
/// `offsets` must hold `counts.slot_count + 1` offsets.
#[inline]
pub(super) fn write_trailing_offset(offsets: &mut [u8], counts: SlotCounts) {
    write_offset(offsets, counts.slot_count as usize, counts.child_count);
}

/// Why a [`walk_levels`] stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum WalkStop {
    /// Every entry of the budget was taken.
    EntriesExhausted,
    /// The next entry starts a row past the budget: every row owed is complete.
    RowBudget,
    /// The next entry opens a leaf slot the values have no room for.
    LeafSlotsFull,
    /// The next entry opens a slot buffer `index` has no room for.
    BufferFull { index: u32 },
    /// The next entry opens a child slot that would put offsets buffer `index` past
    /// [`OFFSET_MAX`].
    OffsetsLimit { index: u32 },
}

/// One limit on a block: one item for each set bit of `slots`, and room for `room` more.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CutLimit {
    pub(super) slots: u64,
    pub(super) room: u32,
}

/// Where a block ends: its entries, cut before the first entry that does not fit a limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Cut {
    entry_count: u32,
    stop: Option<WalkStop>,
}

impl Cut {
    /// A block of `entry_count` (`<= 64`) entries, none cut yet.
    pub(super) const fn new(entry_count: u32) -> Self {
        debug_assert!(entry_count <= BLOCK_ENTRY_COUNT_MAX);
        Self {
            entry_count,
            stop: None,
        }
    }

    /// The entries kept: every bit at and above this is masked off.
    pub(super) const fn entry_count(&self) -> u32 {
        self.entry_count
    }

    /// Why the block was cut, if it was.
    pub(super) const fn stop(&self) -> Option<WalkStop> {
        self.stop
    }

    /// Cuts before the entry whose item does not fit `limit`, if that is before the cut
    /// so far. A limit applied earlier wins a tie: it names the stop.
    #[inline]
    pub(super) fn limit(&mut self, limit: CutLimit, stop: WalkStop) {
        let position = select_bit(limit.slots, limit.room);
        if position < self.entry_count {
            self.entry_count = position;
            self.stop = Some(stop);
        }
    }
}

/// What a [`SlotBuffer`] holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SlotBufferKind {
    /// A validity bitmap: a slot is valid when its definition level is `>= threshold`.
    Validity { threshold: u8 },
    /// 32-bit offsets of the repeated node one depth below the slots, whose own slots
    /// open at `child`.
    #[cfg(test)]
    Offsets { child: SlotLevel },
}

/// One slot-indexed buffer a walk writes: a validity bitmap or an offsets buffer, with its
/// slots at one depth.
#[derive(Debug)]
pub(super) struct SlotBuffer<'a> {
    slot: SlotLevel,
    kind: SlotBufferKind,
    bytes: &'a mut [u8],
    counts: SlotCounts,
}

impl<'a> SlotBuffer<'a> {
    /// The validity bitmap of a node whose slots open at `slot` and that is valid at
    /// definition levels `>= threshold`: an optional group, or the leaf at depth `R` with
    /// the chunk's maximum definition level. Bits are written from bit
    /// `counts.slot_count`.
    pub(super) fn validity(
        slot: SlotLevel,
        threshold: u8,
        bitmap: &'a mut [u8],
        counts: SlotCounts,
    ) -> Self {
        Self {
            slot,
            kind: SlotBufferKind::Validity { threshold },
            bytes: bitmap,
            counts,
        }
    }

    /// The offsets of a repeated node whose parent slots open at `parent` and whose own
    /// open at definition level `child_definition_level`, one depth down. Offsets are
    /// written from offset `counts.slot_count`, which `offsets` must hold with the
    /// trailing one after it.
    #[cfg(test)]
    pub(super) fn offsets(
        parent: SlotLevel,
        child_definition_level: u8,
        offsets: &'a mut [u8],
        counts: SlotCounts,
    ) -> Self {
        debug_assert!(parent.depth < u8::MAX);
        debug_assert!(offsets.len() / 4 > counts.slot_count as usize);
        Self {
            slot: parent,
            kind: SlotBufferKind::Offsets {
                child: SlotLevel {
                    depth: parent.depth.saturating_add(1),
                    definition_level: child_definition_level,
                },
            },
            bytes: offsets,
            counts,
        }
    }

    /// What the buffer has taken so far.
    #[cfg(test)]
    pub(super) const fn counts(&self) -> SlotCounts {
        self.counts
    }

    /// Slots the buffer has room for: bits of a bitmap, or offsets before the trailing
    /// one.
    fn slot_room(&self) -> u32 {
        let capacity = match self.kind {
            SlotBufferKind::Validity { .. } => self.bytes.len().saturating_mul(8),
            #[cfg(test)]
            SlotBufferKind::Offsets { .. } => (self.bytes.len() / 4).saturating_sub(1),
        };
        u32::try_from(capacity)
            .unwrap_or(u32::MAX)
            .saturating_sub(self.counts.slot_count)
    }

    /// Cuts `cut` before the first entry of `blocks` this buffer has no room for.
    #[inline]
    fn limit_cut(&self, blocks: &LevelBlocks, cut: &mut Cut, index: u32) {
        cut.limit(
            CutLimit {
                slots: blocks.slots(self.slot),
                room: self.slot_room(),
            },
            WalkStop::BufferFull { index },
        );
        #[cfg(test)]
        if let SlotBufferKind::Offsets { child } = self.kind {
            cut.limit(
                CutLimit {
                    slots: blocks.slots(child),
                    room: OFFSET_MAX - self.counts.child_count,
                },
                WalkStop::OffsetsLimit { index },
            );
        }
    }

    /// Appends the buffer's share of the entries of `blocks` in `keep`.
    #[inline]
    fn append(&mut self, blocks: &LevelBlocks, keep: u64) {
        let slots = blocks.slots(self.slot) & keep;
        self.counts = match self.kind {
            SlotBufferKind::Validity { threshold } => append_validity(
                self.bytes,
                self.counts,
                ValidityMasks {
                    slots,
                    valid: blocks.definition.ge_mask(threshold),
                },
            ),
            #[cfg(test)]
            SlotBufferKind::Offsets { child } => append_offsets(
                self.bytes,
                self.counts,
                OffsetMasks {
                    parents: slots,
                    children: blocks.slots(child) & keep,
                },
            ),
        };
    }
}

/// A level decoder and the levels it reads.
#[derive(Debug, Clone, Copy)]
pub(super) struct LevelStream<'a, S> {
    pub(super) decoder: S,
    pub(super) input: &'a [u8],
}

/// The two level streams of a page's entries.
#[derive(Debug, Clone, Copy)]
pub(super) struct LevelStreams<'a, Repetition, Definition> {
    pub(super) repetition: LevelStream<'a, Repetition>,
    pub(super) definition: LevelStream<'a, Definition>,
}

/// The levels of a leaf that a walk needs whatever buffers it writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct LeafLevels {
    /// Where the leaf's slots open: depth `R`, the chunk's maximum repetition level, and
    /// its `D_R`.
    pub(super) slot: SlotLevel,
    /// The chunk's maximum definition level: a leaf slot holds a value at this level.
    pub(super) definition_level_max: u8,
}

/// The most a walk takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::struct_field_names,
    reason = "every budget is a count, and the qualifier goes last in a name"
)]
pub(super) struct WalkBudget {
    /// Entries left in the streams.
    pub(super) entry_count: u32,
    /// Row starts the walk may take: it stops before the one after them, which ends the
    /// last row owed.
    pub(super) row_start_count: u32,
    /// Leaf slots the values have room for.
    pub(super) leaf_slot_count: u32,
}

/// What a walk took.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct WalkProgress {
    /// Entries taken from both streams.
    pub(super) entry_count: u32,
    /// Row starts among them: entries with repetition level 0.
    pub(super) row_start_count: u32,
    /// Leaf slots among them.
    pub(super) leaf_slot_count: u32,
    /// Leaf slots holding a value: definition level at the maximum.
    pub(super) value_count: u32,
    /// Why the walk ended.
    pub(super) stop: WalkStop,
}

/// A buffer that [`walk_levels_with`] limits, appends to, and finishes with a trailing
/// offset (if it is an offsets buffer).
pub(super) trait WalkBuffer {
    /// Depth of the slots this buffer is indexed by.
    fn slot_depth(&self) -> u8;

    /// Cuts `cut` before the first entry of `blocks` this buffer has no room for.
    fn limit_cut(&self, blocks: &LevelBlocks, cut: &mut Cut, index: u32);

    /// Appends this buffer's share of the entries of `blocks` in `keep`.
    fn append(&mut self, blocks: &LevelBlocks, keep: u64);

    /// Writes the trailing offset if this buffer holds offsets.
    fn finish_offsets(&mut self);
}

impl WalkBuffer for SlotBuffer<'_> {
    fn slot_depth(&self) -> u8 {
        self.slot.depth
    }

    #[inline]
    fn limit_cut(&self, blocks: &LevelBlocks, cut: &mut Cut, index: u32) {
        Self::limit_cut(self, blocks, cut, index);
    }

    #[inline]
    fn append(&mut self, blocks: &LevelBlocks, keep: u64) {
        Self::append(self, blocks, keep);
    }

    fn finish_offsets(&mut self) {
        #[cfg(test)]
        if let SlotBufferKind::Offsets { .. } = self.kind {
            write_trailing_offset(self.bytes, self.counts);
        }
    }
}

impl WalkBuffer for AncestorOutput<'_> {
    fn slot_depth(&self) -> u8 {
        match self.kind {
            AncestorBuffer::Validity => self.depth,
            AncestorBuffer::Offsets => self.depth - 1,
        }
    }

    #[inline]
    fn limit_cut(&self, blocks: &LevelBlocks, cut: &mut Cut, index: u32) {
        let capacity = match self.kind {
            AncestorBuffer::Validity => self.buffer.len().saturating_mul(8),
            AncestorBuffer::Offsets => (self.buffer.len() / 4).saturating_sub(1),
        };
        let room = u32::try_from(capacity)
            .unwrap_or(u32::MAX)
            .saturating_sub(self.slot_count);
        if room < cut.entry_count() {
            let slot = SlotLevel {
                depth: self.slot_depth(),
                definition_level: self.slot_definition_level,
            };
            cut.limit(
                CutLimit {
                    slots: blocks.slots(slot),
                    room,
                },
                WalkStop::BufferFull { index },
            );
        }
        if self.kind == AncestorBuffer::Offsets {
            let child_room = OFFSET_MAX - self.child_count;
            if child_room < cut.entry_count() {
                let child = SlotLevel {
                    depth: self.depth,
                    definition_level: self.threshold,
                };
                cut.limit(
                    CutLimit {
                        slots: blocks.slots(child),
                        room: child_room,
                    },
                    WalkStop::OffsetsLimit { index },
                );
            }
        }
    }

    #[inline]
    fn append(&mut self, blocks: &LevelBlocks, keep: u64) {
        let slot = SlotLevel {
            depth: self.slot_depth(),
            definition_level: self.slot_definition_level,
        };
        let slots = blocks.slots(slot) & keep;
        let counts = SlotCounts {
            slot_count: self.slot_count,
            null_count: self.null_count,
            child_count: self.child_count,
        };
        let updated = match self.kind {
            AncestorBuffer::Validity => append_validity(
                self.buffer,
                counts,
                ValidityMasks {
                    slots,
                    valid: blocks.definition.ge_mask(self.threshold),
                },
            ),
            AncestorBuffer::Offsets => {
                let child = SlotLevel {
                    depth: self.depth,
                    definition_level: self.threshold,
                };
                append_offsets(
                    self.buffer,
                    counts,
                    OffsetMasks {
                        parents: slots,
                        children: blocks.slots(child) & keep,
                    },
                )
            }
        };
        self.slot_count = updated.slot_count;
        self.null_count = updated.null_count;
        self.child_count = updated.child_count;
    }

    fn finish_offsets(&mut self) {
        if self.kind == AncestorBuffer::Offsets && self.buffer.len() / 4 > self.slot_count as usize
        {
            write_trailing_offset(
                self.buffer,
                SlotCounts {
                    slot_count: self.slot_count,
                    null_count: self.null_count,
                    child_count: self.child_count,
                },
            );
        }
    }
}

/// Walks both level streams in blocks of up to 64 entries, writing every buffer of
/// `buffers` for the entries it takes, until the budget's entries are taken or a limit
/// stops it: the row budget, the leaf slots' room, or a buffer's room.
///
/// A block cut short puts both decoders back to the block's start and moves them to the
/// cut, so they stand at the first entry not taken. Each offsets buffer's trailing offset
/// is written at the end. `buffers` keep their counts, which the caller reads back with
/// [`SlotBuffer::counts`] and passes in again to resume.
///
/// # Errors
///
/// Returns [`RleError`] if a stream is malformed or truncated, or holds a level above
/// its maximum (`R` for repetition, `leaf.definition_level_max` for definition). The
/// buffers and decoders are then partway through a block.
#[cfg(test)]
pub(super) fn walk_levels<Repetition: LevelSource, Definition: LevelSource>(
    streams: &mut LevelStreams<'_, Repetition, Definition>,
    leaf: LeafLevels,
    budget: WalkBudget,
    buffers: &mut [SlotBuffer<'_>],
) -> Result<WalkProgress, RleError> {
    walk_levels_with(streams, leaf, budget, None, buffers)
}

/// Core block walk shared by [`walk_levels`] and the column reader's repeated step:
/// writes optional `leaf_validity` (already bounded by `budget.leaf_slot_count`) and
/// every buffer in `buffers`.
pub(super) fn walk_levels_with<Repetition: LevelSource, Definition: LevelSource, B: WalkBuffer>(
    streams: &mut LevelStreams<'_, Repetition, Definition>,
    leaf: LeafLevels,
    budget: WalkBudget,
    mut leaf_validity: Option<SlotBuffer<'_>>,
    buffers: &mut [B],
) -> Result<WalkProgress, RleError> {
    debug_assert!(leaf.slot.definition_level <= leaf.definition_level_max);
    debug_assert!(
        buffers
            .iter()
            .all(|buffer| buffer.slot_depth() <= leaf.slot.depth)
    );
    let repetition_level_max = leaf.slot.depth;
    let row_start = SlotLevel {
        depth: 0,
        definition_level: 0,
    };
    let mut blocks = LevelBlocks::default();
    let mut progress = WalkProgress {
        entry_count: 0,
        row_start_count: 0,
        leaf_slot_count: 0,
        value_count: 0,
        stop: WalkStop::EntriesExhausted,
    };
    // Bounded: each pass takes a block of `1..=64` entries of `budget.entry_count`, or
    // ends the walk.
    while progress.entry_count < budget.entry_count {
        let block_count = (budget.entry_count - progress.entry_count).min(BLOCK_ENTRY_COUNT_MAX);
        let repetition_before = streams.repetition.decoder;
        let definition_before = streams.definition.decoder;
        streams.repetition.decoder.fill_block(
            streams.repetition.input,
            block_count,
            repetition_level_max,
            &mut blocks.repetition,
        )?;
        streams.definition.decoder.fill_block(
            streams.definition.input,
            block_count,
            leaf.definition_level_max,
            &mut blocks.definition,
        )?;

        let row_starts = blocks.slots(row_start);
        let leaf_slots = blocks.slots(leaf.slot);
        let mut cut = Cut::new(block_count);
        let row_room = budget.row_start_count - progress.row_start_count;
        if row_room < cut.entry_count() {
            cut.limit(
                CutLimit {
                    slots: row_starts,
                    room: row_room,
                },
                WalkStop::RowBudget,
            );
        }
        let leaf_room = budget.leaf_slot_count - progress.leaf_slot_count;
        if leaf_room < cut.entry_count() {
            cut.limit(
                CutLimit {
                    slots: leaf_slots,
                    room: leaf_room,
                },
                WalkStop::LeafSlotsFull,
            );
        }
        for (index, buffer) in buffers.iter().enumerate() {
            // A caller attaches a buffer per ancestor of one leaf, a handful, never
            // `u32::MAX`; the index only names a buffer in a stop.
            let index = u32::try_from(index).unwrap_or(u32::MAX);
            buffer.limit_cut(&blocks, &mut cut, index);
        }

        let keep = below(cut.entry_count());
        if let Some(leaf_buf) = &mut leaf_validity {
            leaf_buf.append(&blocks, keep);
        }
        for buffer in &mut *buffers {
            buffer.append(&blocks, keep);
        }
        progress.entry_count += cut.entry_count();
        progress.row_start_count += (row_starts & keep).count_ones();
        progress.leaf_slot_count += (leaf_slots & keep).count_ones();
        progress.value_count +=
            (blocks.definition.ge_mask(leaf.definition_level_max) & keep).count_ones();

        if let Some(stop) = cut.stop() {
            // Back to the block's start, a 12-byte copy each, and on to the cut.
            streams.repetition.decoder = repetition_before;
            streams.definition.decoder = definition_before;
            if cut.entry_count() > 0 {
                streams.repetition.decoder.fill_block(
                    streams.repetition.input,
                    cut.entry_count(),
                    repetition_level_max,
                    &mut blocks.repetition,
                )?;
                streams.definition.decoder.fill_block(
                    streams.definition.input,
                    cut.entry_count(),
                    leaf.definition_level_max,
                    &mut blocks.definition,
                )?;
            }
            progress.stop = stop;
            break;
        }
    }
    for buffer in &mut *buffers {
        buffer.finish_offsets();
    }
    Ok(progress)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::encoding::rle::bit_width_for_max;
    use crate::encoding::rle::tests::{GeneralTestRun, pack_msb_u8, serialize_general_runs};

    /// A leaf's schema as levels: `D_j` for each depth `j` in `0..=R`, and the maximum
    /// definition level.
    #[derive(Debug, Clone)]
    struct Schema {
        slot_definition_levels: Vec<u8>,
        definition_level_max: u8,
    }

    impl Schema {
        /// A leaf under `optional_lists.len()` lists, each optional or not, and itself
        /// optional or not.
        fn new(optional_lists: &[bool], optional_leaf: bool) -> Self {
            let mut slot_definition_levels = vec![0_u8];
            let mut level = 0_u8;
            for &optional in optional_lists {
                // An optional list's group, then the repeated node.
                level += u8::from(optional) + 1;
                slot_definition_levels.push(level);
            }
            Self {
                slot_definition_levels,
                definition_level_max: level + u8::from(optional_leaf),
            }
        }

        fn repetition_level_max(&self) -> u8 {
            u8::try_from(self.slot_definition_levels.len() - 1).unwrap()
        }

        fn slot(&self, depth: u8) -> SlotLevel {
            SlotLevel {
                depth,
                definition_level: self.slot_definition_levels[usize::from(depth)],
            }
        }

        fn leaf(&self) -> LeafLevels {
            LeafLevels {
                slot: self.slot(self.repetition_level_max()),
                definition_level_max: self.definition_level_max,
            }
        }
    }

    /// A buffer as the per-entry reference keeps it.
    #[derive(Debug, Clone)]
    struct ReferenceBuffer {
        slot: SlotLevel,
        kind: SlotBufferKind,
        validity: Vec<bool>,
        offsets: Vec<u32>,
        null_count: u32,
        child_count: u32,
    }

    impl ReferenceBuffer {
        fn new(slot: SlotLevel, kind: SlotBufferKind, child_count: u32) -> Self {
            Self {
                slot,
                kind,
                validity: Vec::new(),
                offsets: Vec::new(),
                null_count: 0,
                child_count,
            }
        }

        fn slot_count(&self) -> usize {
            match self.kind {
                SlotBufferKind::Validity { .. } => self.validity.len(),
                SlotBufferKind::Offsets { .. } => self.offsets.len(),
            }
        }
    }

    /// The slot rule for one entry, with nothing shared with the kernels.
    fn opens(entry: (u8, u8), slot: SlotLevel) -> bool {
        entry.0 <= slot.depth && entry.1 >= slot.definition_level
    }

    /// The oracle: walks `levels` one entry at a time from `start` under `budget`,
    /// appending to `buffers`, whose room in slots is `rooms` (the same limits, checked
    /// in the same order, as the kernel's).
    fn reference_walk(
        levels: &[(u8, u8)],
        start: usize,
        leaf: LeafLevels,
        budget: WalkBudget,
        buffers: &mut [ReferenceBuffer],
        rooms: &[usize],
    ) -> WalkProgress {
        let mut progress = WalkProgress {
            entry_count: 0,
            row_start_count: 0,
            leaf_slot_count: 0,
            value_count: 0,
            stop: WalkStop::EntriesExhausted,
        };
        let entry_count = budget.entry_count as usize;
        for &entry in &levels[start..start + entry_count] {
            let mut stop = None;
            if entry.0 == 0 && progress.row_start_count == budget.row_start_count {
                stop = Some(WalkStop::RowBudget);
            } else if opens(entry, leaf.slot) && progress.leaf_slot_count == budget.leaf_slot_count
            {
                stop = Some(WalkStop::LeafSlotsFull);
            } else {
                for (index, (buffer, &room)) in buffers.iter().zip(rooms).enumerate() {
                    let index = u32::try_from(index).unwrap();
                    if opens(entry, buffer.slot) && buffer.slot_count() == room {
                        stop = Some(WalkStop::BufferFull { index });
                        break;
                    }
                    if let SlotBufferKind::Offsets { child } = buffer.kind
                        && opens(entry, child)
                        && buffer.child_count == OFFSET_MAX
                    {
                        stop = Some(WalkStop::OffsetsLimit { index });
                        break;
                    }
                }
            }
            if let Some(stop) = stop {
                progress.stop = stop;
                return progress;
            }
            progress.entry_count += 1;
            progress.row_start_count += u32::from(entry.0 == 0);
            progress.leaf_slot_count += u32::from(opens(entry, leaf.slot));
            progress.value_count += u32::from(entry.1 == leaf.definition_level_max);
            for buffer in &mut *buffers {
                match buffer.kind {
                    SlotBufferKind::Validity { threshold } => {
                        if opens(entry, buffer.slot) {
                            buffer.validity.push(entry.1 >= threshold);
                            buffer.null_count += u32::from(entry.1 < threshold);
                        }
                    }
                    SlotBufferKind::Offsets { child } => {
                        if opens(entry, buffer.slot) {
                            buffer.offsets.push(buffer.child_count);
                        }
                        if opens(entry, child) {
                            buffer.child_count += 1;
                        }
                    }
                }
            }
        }
        progress
    }

    /// A level decoder as the tests build and move it.
    trait TestSource: LevelSource + PartialEq + std::fmt::Debug {
        fn open(input: &[u8], entry_count: u32, bit_width: u8) -> Self;
        fn skip(&mut self, input: &[u8], count: u32);
    }

    struct IgnoreRuns;

    impl ByteRunSink for IgnoreRuns {
        fn run(&mut self, _run: ByteRun<'_>) -> Result<(), RleError> {
            Ok(())
        }
    }

    impl TestSource for BitRleDecoder {
        fn open(_input: &[u8], _entry_count: u32, bit_width: u8) -> Self {
            assert_eq!(bit_width, 1);
            Self::new()
        }
        fn skip(&mut self, input: &[u8], count: u32) {
            self.skip_bits(input, count).unwrap();
        }
    }

    impl TestSource for ByteRleDecoder {
        fn open(_input: &[u8], _entry_count: u32, bit_width: u8) -> Self {
            Self::new(bit_width)
        }
        fn skip(&mut self, input: &[u8], count: u32) {
            self.walk_runs(input, count, &mut IgnoreRuns).unwrap();
        }
    }

    impl TestSource for BitPackedMsb {
        fn open(input: &[u8], entry_count: u32, bit_width: u8) -> Self {
            Self::new(input, entry_count, bit_width).unwrap()
        }
        fn skip(&mut self, input: &[u8], count: u32) {
            self.walk_runs(input, count, &mut IgnoreRuns).unwrap();
        }
    }

    /// How a level stream is stored.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum StreamForm {
        /// RLE/bit-packed hybrid, read by `BitRleDecoder` at one bit and
        /// `ByteRleDecoder` above.
        Hybrid,
        /// Deprecated MSB-first `BIT_PACKED`.
        BitPacked,
    }

    /// Encodes `levels` as a hybrid stream: runs of 8 or more equal levels as repeated
    /// runs unless `packed_only`, the rest as bit-packed groups, the last padded.
    fn encode_hybrid(levels: &[u8], bit_width: u8, packed_only: bool) -> Vec<u8> {
        let mut runs = Vec::new();
        let mut packed: Vec<u32> = Vec::new();
        let mut index = 0;
        while index < levels.len() {
            let level = levels[index];
            let run_length = levels[index..]
                .iter()
                .take_while(|&&other| other == level)
                .count();
            if run_length >= 8 && !packed_only {
                if !packed.is_empty() {
                    runs.push(GeneralTestRun::BitPacked {
                        values: std::mem::take(&mut packed),
                    });
                }
                runs.push(GeneralTestRun::Repeated {
                    value: u32::from(level),
                    count: u32::try_from(run_length).unwrap(),
                });
                index += run_length;
            } else {
                for offset in 0..8 {
                    packed.push(levels.get(index + offset).copied().map_or(0, u32::from));
                }
                index += 8;
            }
        }
        if !packed.is_empty() {
            runs.push(GeneralTestRun::BitPacked { values: packed });
        }
        serialize_general_runs(&runs, bit_width).0
    }

    fn encode(levels: &[u8], bit_width: u8, form: StreamForm, packed_only: bool) -> Vec<u8> {
        match form {
            StreamForm::Hybrid => encode_hybrid(levels, bit_width, packed_only),
            StreamForm::BitPacked => pack_msb_u8(levels, bit_width),
        }
    }

    /// One attached buffer of a test: the kernel's bytes and counts, and the reference's.
    #[derive(Debug, Clone)]
    struct TestBuffer {
        bytes: Vec<u8>,
        counts: SlotCounts,
        reference: ReferenceBuffer,
    }

    /// One call's budgets: rows, leaf slots, and slots of room past what each buffer
    /// holds.
    #[derive(Debug, Clone)]
    struct CallBudget {
        row_start_count: u32,
        leaf_slot_count: u32,
        extra_slots: u64,
    }

    /// A whole test: the levels, how they are stored, the buffers, and the call budgets.
    #[derive(Debug, Clone)]
    struct WalkCase {
        schema: Schema,
        levels: Vec<(u8, u8)>,
        repetition_form: StreamForm,
        definition_form: StreamForm,
        packed_only: bool,
        buffers: Vec<(SlotLevel, SlotBufferKind, u32)>,
        calls: Vec<CallBudget>,
    }

    /// Bytes a buffer needs to hold `slot_count` slots, and `extra` more.
    fn buffer_size(kind: SlotBufferKind, slot_count: usize, extra: usize) -> usize {
        match kind {
            SlotBufferKind::Validity { .. } => slot_count.div_ceil(8) + extra.div_ceil(8),
            SlotBufferKind::Offsets { .. } => (slot_count + 1 + extra) * 4,
        }
    }

    /// Runs `case` with the decoder types its stream forms and widths call for.
    fn run_case(case: &WalkCase) {
        let repetition_width = bit_width_for_max(case.schema.repetition_level_max());
        match (case.repetition_form, repetition_width) {
            (StreamForm::BitPacked, _) => run_case_definition::<BitPackedMsb>(case),
            (StreamForm::Hybrid, 1) => run_case_definition::<BitRleDecoder>(case),
            (StreamForm::Hybrid, _) => run_case_definition::<ByteRleDecoder>(case),
        }
    }

    fn run_case_definition<Repetition: TestSource>(case: &WalkCase) {
        let definition_width = bit_width_for_max(case.schema.definition_level_max);
        match (case.definition_form, definition_width) {
            (StreamForm::BitPacked, _) => run_case_with::<Repetition, BitPackedMsb>(case),
            (StreamForm::Hybrid, 1) => run_case_with::<Repetition, BitRleDecoder>(case),
            (StreamForm::Hybrid, _) => run_case_with::<Repetition, ByteRleDecoder>(case),
        }
    }

    /// The repetition and definition streams of `case`, encoded as it says.
    fn encode_case(case: &WalkCase) -> [Vec<u8>; 2] {
        let repetition_levels: Vec<u8> = case.levels.iter().map(|entry| entry.0).collect();
        let definition_levels: Vec<u8> = case.levels.iter().map(|entry| entry.1).collect();
        [
            encode(
                &repetition_levels,
                bit_width_for_max(case.schema.repetition_level_max()),
                case.repetition_form,
                case.packed_only,
            ),
            encode(
                &definition_levels,
                bit_width_for_max(case.schema.definition_level_max),
                case.definition_form,
                case.packed_only,
            ),
        ]
    }

    /// Walks `case` in calls under its budgets, checking every call against the reference
    /// on the same entries, and the decoders against a fresh skip of the entries taken.
    fn run_case_with<Repetition: TestSource, Definition: TestSource>(case: &WalkCase) {
        let schema = &case.schema;
        let leaf = schema.leaf();
        let entry_total = case.levels.len();
        let entry_total_u32 = u32::try_from(entry_total).unwrap();
        let repetition_width = bit_width_for_max(schema.repetition_level_max());
        let definition_width = bit_width_for_max(schema.definition_level_max);
        let [repetition_input, definition_input] = encode_case(case);
        let mut streams = LevelStreams {
            repetition: LevelStream {
                decoder: Repetition::open(&repetition_input, entry_total_u32, repetition_width),
                input: &repetition_input[..],
            },
            definition: LevelStream {
                decoder: Definition::open(&definition_input, entry_total_u32, definition_width),
                input: &definition_input[..],
            },
        };
        let mut buffers: Vec<TestBuffer> = case
            .buffers
            .iter()
            .map(|&(slot, kind, child_count)| TestBuffer {
                // Room for every slot written plus the most extra any call asks.
                bytes: vec![0xA5; buffer_size(kind, 2 * entry_total + 64, 64)],
                counts: SlotCounts {
                    child_count,
                    ..SlotCounts::default()
                },
                reference: ReferenceBuffer::new(slot, kind, child_count),
            })
            .collect();

        let mut taken = 0_usize;
        let mut unlimited_next = false;
        let mut call_index = 0_usize;
        // Bounded: a call that takes nothing is followed by one without limits, which
        // takes every entry left.
        while taken < entry_total {
            assert!(call_index <= 2 * entry_total + 2, "the walk stalled");
            let call = &case.calls[call_index % case.calls.len()];
            call_index += 1;
            let budget = WalkBudget {
                entry_count: u32::try_from(entry_total - taken).unwrap(),
                row_start_count: if unlimited_next {
                    u32::MAX
                } else {
                    call.row_start_count
                },
                leaf_slot_count: if unlimited_next {
                    u32::MAX
                } else {
                    call.leaf_slot_count
                },
            };
            let extra_slots = if unlimited_next {
                None
            } else {
                Some(call.extra_slots)
            };
            let sizes = call_sizes(&buffers, extra_slots, entry_total);
            let rooms: Vec<usize> = buffers
                .iter()
                .zip(&sizes)
                .map(|(buffer, &size)| match buffer.reference.kind {
                    SlotBufferKind::Validity { .. } => size * 8,
                    SlotBufferKind::Offsets { .. } => size / 4 - 1,
                })
                .collect();
            let mut slot_buffers = attach_buffers(&mut buffers, &sizes);
            let progress = walk_levels(&mut streams, leaf, budget, &mut slot_buffers).unwrap();
            let counts: Vec<SlotCounts> = slot_buffers.iter().map(SlotBuffer::counts).collect();
            drop(slot_buffers);

            let mut references: Vec<ReferenceBuffer> = buffers
                .iter()
                .map(|buffer| buffer.reference.clone())
                .collect();
            let expected =
                reference_walk(&case.levels, taken, leaf, budget, &mut references, &rooms);
            assert_eq!(progress, expected, "call {call_index}");
            for ((buffer, reference), count) in buffers.iter_mut().zip(references).zip(counts) {
                buffer.counts = count;
                buffer.reference = reference;
                check_buffer(buffer);
            }

            taken += progress.entry_count as usize;
            let mut repetition_skipped =
                Repetition::open(&repetition_input, entry_total_u32, repetition_width);
            repetition_skipped.skip(&repetition_input, u32::try_from(taken).unwrap());
            assert_eq!(streams.repetition.decoder, repetition_skipped);
            let mut definition_skipped =
                Definition::open(&definition_input, entry_total_u32, definition_width);
            definition_skipped.skip(&definition_input, u32::try_from(taken).unwrap());
            assert_eq!(streams.definition.decoder, definition_skipped);
            if let WalkStop::OffsetsLimit { .. } = progress.stop {
                // No budget lifts the 32-bit offset limit: the walk ends here.
                break;
            }
            unlimited_next = progress.entry_count == 0;
        }
    }

    /// Each buffer's size for one call: what it holds plus the call's extra slots for it
    /// (6 bits of `extra_slots` a buffer), or room for every entry when `None`. A buffer
    /// grows from call to call and keeps what it holds.
    fn call_sizes(
        buffers: &[TestBuffer],
        extra_slots: Option<u64>,
        entry_total: usize,
    ) -> Vec<usize> {
        buffers
            .iter()
            .enumerate()
            .map(|(index, buffer)| {
                let extra = extra_slots.map_or(entry_total, |extra_slots| {
                    ((extra_slots >> ((index * 6) % 60)) & 0x3F) as usize
                });
                buffer_size(
                    buffer.reference.kind,
                    buffer.counts.slot_count as usize,
                    extra,
                )
            })
            .collect()
    }

    /// The kernel's view of `buffers`, each cut to its size for the call.
    fn attach_buffers<'a>(buffers: &'a mut [TestBuffer], sizes: &[usize]) -> Vec<SlotBuffer<'a>> {
        buffers
            .iter_mut()
            .zip(sizes)
            .map(|(buffer, &size)| {
                let bytes = &mut buffer.bytes[..size];
                match buffer.reference.kind {
                    SlotBufferKind::Validity { threshold } => {
                        SlotBuffer::validity(buffer.reference.slot, threshold, bytes, buffer.counts)
                    }
                    SlotBufferKind::Offsets { child } => SlotBuffer::offsets(
                        buffer.reference.slot,
                        child.definition_level,
                        bytes,
                        buffer.counts,
                    ),
                }
            })
            .collect()
    }

    /// The 32-bit little-endian offsets of `bytes`.
    fn read_offsets(bytes: &[u8]) -> Vec<u32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|offset| u32::from_le_bytes(*offset))
            .collect()
    }

    /// Checks a buffer's bytes and counts against its reference.
    fn check_buffer(buffer: &TestBuffer) {
        let reference = &buffer.reference;
        let slot_count = buffer.counts.slot_count as usize;
        assert_eq!(slot_count, reference.slot_count());
        match reference.kind {
            SlotBufferKind::Validity { .. } => {
                assert_eq!(buffer.counts.null_count, reference.null_count);
                for (index, &valid) in reference.validity.iter().enumerate() {
                    let bit = (buffer.bytes[index / 8] >> (index % 8)) & 1 == 1;
                    assert_eq!(bit, valid, "validity bit {index}");
                }
            }
            SlotBufferKind::Offsets { .. } => {
                assert_eq!(buffer.counts.child_count, reference.child_count);
                let offsets = read_offsets(&buffer.bytes[..(slot_count + 1) * 4]);
                assert_eq!(offsets[..slot_count], reference.offsets[..]);
                assert_eq!(offsets[slot_count], reference.child_count);
            }
        }
    }

    /// The buffers of a worked example's `R = 1` schema with an optional list: the list's
    /// validity, its offsets, and the leaf's validity.
    fn list_buffers(schema: &Schema) -> Vec<(SlotLevel, SlotBufferKind, u32)> {
        vec![
            (schema.slot(0), SlotBufferKind::Validity { threshold: 1 }, 0),
            (
                schema.slot(0),
                SlotBufferKind::Offsets {
                    child: schema.slot(1),
                },
                0,
            ),
            (
                schema.slot(1),
                SlotBufferKind::Validity {
                    threshold: schema.definition_level_max,
                },
                0,
            ),
        ]
    }

    fn unlimited() -> CallBudget {
        CallBudget {
            row_start_count: u32::MAX,
            leaf_slot_count: u32::MAX,
            extra_slots: u64::MAX,
        }
    }

    const STREAM_FORMS: [StreamForm; 2] = [StreamForm::Hybrid, StreamForm::BitPacked];

    /// The worked example: `optional group a (LIST) { repeated group list { optional
    /// int32 element } }`, rows `[1, null]`, `null`, `[]`, `[2]`.
    const EXAMPLE_LEVELS: [(u8, u8); 5] = [(0, 3), (1, 2), (0, 0), (0, 1), (0, 3)];

    /// Walks the worked example once in every stream form, unlimited, returning what
    /// the walk wrote: progress, list validity, offsets, leaf validity.
    fn walk_example<Repetition: TestSource, Definition: TestSource>(
        repetition_form: StreamForm,
        definition_form: StreamForm,
    ) -> (WalkProgress, u8, [u32; 5], u8, [SlotCounts; 3]) {
        let schema = Schema::new(&[true], true);
        let repetition: Vec<u8> = EXAMPLE_LEVELS.iter().map(|entry| entry.0).collect();
        let definition: Vec<u8> = EXAMPLE_LEVELS.iter().map(|entry| entry.1).collect();
        let repetition_input = encode(&repetition, 1, repetition_form, false);
        let definition_input = encode(&definition, 2, definition_form, false);
        let mut streams = LevelStreams {
            repetition: LevelStream {
                decoder: Repetition::open(&repetition_input, 5, 1),
                input: &repetition_input[..],
            },
            definition: LevelStream {
                decoder: Definition::open(&definition_input, 5, 2),
                input: &definition_input[..],
            },
        };
        let mut list_validity = [0_u8; 1];
        let mut offsets = [0_u8; 20];
        let mut leaf_validity = [0_u8; 1];
        let mut buffers = [
            SlotBuffer::validity(schema.slot(0), 1, &mut list_validity, SlotCounts::default()),
            SlotBuffer::offsets(schema.slot(0), 2, &mut offsets, SlotCounts::default()),
            SlotBuffer::validity(schema.slot(1), 3, &mut leaf_validity, SlotCounts::default()),
        ];
        let budget = WalkBudget {
            entry_count: 5,
            row_start_count: u32::MAX,
            leaf_slot_count: u32::MAX,
        };
        let progress = walk_levels(&mut streams, schema.leaf(), budget, &mut buffers).unwrap();
        let counts = [
            buffers[0].counts(),
            buffers[1].counts(),
            buffers[2].counts(),
        ];
        let offsets: [u32; 5] = std::array::from_fn(|index| {
            u32::from_le_bytes(offsets[index * 4..][..4].try_into().unwrap())
        });
        (
            progress,
            list_validity[0],
            offsets,
            leaf_validity[0],
            counts,
        )
    }

    #[test]
    fn worked_example_gives_offsets_and_validity_in_every_stream_form() {
        use StreamForm::{BitPacked, Hybrid};
        let expected = (
            WalkProgress {
                entry_count: 5,
                row_start_count: 4,
                leaf_slot_count: 3,
                value_count: 2,
                stop: WalkStop::EntriesExhausted,
            },
            // List validity 1, 0, 1, 1; offsets 0, 2, 2, 2 and the trailing 3; leaf
            // validity 1, 0, 1.
            0b1101,
            [0, 2, 2, 2, 3],
            0b101,
            [
                SlotCounts {
                    slot_count: 4,
                    null_count: 1,
                    child_count: 0,
                },
                SlotCounts {
                    slot_count: 4,
                    null_count: 0,
                    child_count: 3,
                },
                SlotCounts {
                    slot_count: 3,
                    null_count: 1,
                    child_count: 0,
                },
            ],
        );
        assert_eq!(
            walk_example::<BitRleDecoder, ByteRleDecoder>(Hybrid, Hybrid),
            expected
        );
        assert_eq!(
            walk_example::<BitPackedMsb, ByteRleDecoder>(BitPacked, Hybrid),
            expected
        );
        assert_eq!(
            walk_example::<BitRleDecoder, BitPackedMsb>(Hybrid, BitPacked),
            expected
        );
        assert_eq!(
            walk_example::<BitPackedMsb, BitPackedMsb>(BitPacked, BitPacked),
            expected
        );
    }

    #[test]
    fn an_empty_walk_takes_nothing_and_writes_the_first_offset() {
        let schema = Schema::new(&[true], true);
        let mut streams = LevelStreams {
            repetition: LevelStream {
                decoder: BitRleDecoder::new(),
                input: &[][..],
            },
            definition: LevelStream {
                decoder: ByteRleDecoder::new(2),
                input: &[][..],
            },
        };
        let mut offsets = [0xFF_u8; 4];
        let mut buffers = [SlotBuffer::offsets(
            schema.slot(0),
            2,
            &mut offsets,
            SlotCounts::default(),
        )];
        let budget = WalkBudget {
            entry_count: 0,
            row_start_count: 0,
            leaf_slot_count: 0,
        };
        let progress = walk_levels(&mut streams, schema.leaf(), budget, &mut buffers).unwrap();
        assert_eq!(
            progress,
            WalkProgress {
                entry_count: 0,
                row_start_count: 0,
                leaf_slot_count: 0,
                value_count: 0,
                stop: WalkStop::EntriesExhausted,
            }
        );
        assert_eq!(buffers[0].counts(), SlotCounts::default());
        assert_eq!(offsets, [0; 4]);
    }

    #[test]
    fn one_long_list_writes_one_offset_and_spans_blocks() {
        // One row of a 200-element list of valid elements: no row start after the first.
        let schema = Schema::new(&[true], true);
        let mut levels = vec![(0_u8, 3_u8)];
        levels.extend(std::iter::repeat_n((1, 3), 199));
        for repetition_form in STREAM_FORMS {
            for definition_form in STREAM_FORMS {
                for packed_only in [false, true] {
                    run_case(&WalkCase {
                        buffers: list_buffers(&schema),
                        schema: schema.clone(),
                        levels: levels.clone(),
                        repetition_form,
                        definition_form,
                        packed_only,
                        calls: vec![unlimited()],
                    });
                }
            }
        }
        // And by hand: offsets 0 and 200, all from the first block's one parent.
        let repetition_input = encode_hybrid(
            &levels.iter().map(|entry| entry.0).collect::<Vec<_>>(),
            1,
            false,
        );
        let definition_input = encode_hybrid(
            &levels.iter().map(|entry| entry.1).collect::<Vec<_>>(),
            2,
            false,
        );
        let mut streams = LevelStreams {
            repetition: LevelStream {
                decoder: BitRleDecoder::new(),
                input: &repetition_input[..],
            },
            definition: LevelStream {
                decoder: ByteRleDecoder::new(2),
                input: &definition_input[..],
            },
        };
        let mut offsets = [0_u8; 8];
        let mut buffers = [SlotBuffer::offsets(
            schema.slot(0),
            2,
            &mut offsets,
            SlotCounts::default(),
        )];
        let budget = WalkBudget {
            entry_count: 200,
            row_start_count: 1,
            leaf_slot_count: u32::MAX,
        };
        let progress = walk_levels(&mut streams, schema.leaf(), budget, &mut buffers).unwrap();
        assert_eq!(progress.row_start_count, 1);
        assert_eq!(progress.leaf_slot_count, 200);
        assert_eq!(progress.stop, WalkStop::EntriesExhausted);
        assert_eq!(offsets, [0, 0, 0, 0, 200, 0, 0, 0]);
    }

    #[test]
    fn cuts_land_at_entry_zero_mid_block_and_at_a_block_end() {
        // Flat-looking rows of one valid element each: 128 entries, all row starts.
        let schema = Schema::new(&[false], false);
        let levels = vec![(0_u8, 1_u8); 128];
        let repetition_input = encode_hybrid(&[0; 128], 1, false);
        let definition_input = encode_hybrid(&[1; 128], 1, false);
        let walk = |row_start_count: u32, leaf_slot_count: u32| {
            let mut streams = LevelStreams {
                repetition: LevelStream {
                    decoder: BitRleDecoder::new(),
                    input: &repetition_input[..],
                },
                definition: LevelStream {
                    decoder: BitRleDecoder::new(),
                    input: &definition_input[..],
                },
            };
            let budget = WalkBudget {
                entry_count: 128,
                row_start_count,
                leaf_slot_count,
            };
            let progress = walk_levels(&mut streams, schema.leaf(), budget, &mut []).unwrap();
            let mut skipped = BitRleDecoder::new();
            skipped
                .skip_bits(&repetition_input, progress.entry_count)
                .unwrap();
            assert_eq!(streams.repetition.decoder, skipped);
            (progress.entry_count, progress.stop)
        };
        assert_eq!(walk(0, u32::MAX), (0, WalkStop::RowBudget));
        assert_eq!(walk(u32::MAX, 0), (0, WalkStop::LeafSlotsFull));
        assert_eq!(walk(37, u32::MAX), (37, WalkStop::RowBudget));
        assert_eq!(walk(u32::MAX, 100), (100, WalkStop::LeafSlotsFull));
        // A budget that ends with the first block: the second is cut at its entry 0.
        assert_eq!(walk(64, u32::MAX), (64, WalkStop::RowBudget));
        // Rows tie with leaf slots: the row budget names the stop.
        assert_eq!(walk(64, 64), (64, WalkStop::RowBudget));
        assert_eq!(walk(u32::MAX, u32::MAX), (128, WalkStop::EntriesExhausted));
        for row_start_count in [0, 1, 37, 63, 64, 65, 127, 128] {
            run_case(&WalkCase {
                schema: schema.clone(),
                levels: levels.clone(),
                repetition_form: StreamForm::Hybrid,
                definition_form: StreamForm::Hybrid,
                packed_only: false,
                buffers: vec![(
                    schema.slot(0),
                    SlotBufferKind::Offsets {
                        child: schema.slot(1),
                    },
                    0,
                )],
                calls: vec![CallBudget {
                    row_start_count,
                    leaf_slot_count: u32::MAX,
                    extra_slots: u64::MAX,
                }],
            });
        }
    }

    #[test]
    fn a_full_buffer_and_the_offset_limit_stop_the_walk() {
        let schema = Schema::new(&[true], true);
        let repetition_input = encode_hybrid(&EXAMPLE_LEVELS.map(|entry| entry.0), 1, false);
        let definition_input = encode_hybrid(&EXAMPLE_LEVELS.map(|entry| entry.1), 2, false);
        let streams = LevelStreams {
            repetition: LevelStream {
                decoder: BitRleDecoder::new(),
                input: &repetition_input[..],
            },
            definition: LevelStream {
                decoder: ByteRleDecoder::new(2),
                input: &definition_input[..],
            },
        };
        let budget = WalkBudget {
            entry_count: 5,
            row_start_count: u32::MAX,
            leaf_slot_count: u32::MAX,
        };
        // Room for 2 offsets: the third row, entry 3, does not fit.
        let mut offsets = [0_u8; 12];
        let mut buffers = [SlotBuffer::offsets(
            schema.slot(0),
            2,
            &mut offsets,
            SlotCounts::default(),
        )];
        let progress =
            walk_levels(&mut streams.clone(), schema.leaf(), budget, &mut buffers).unwrap();
        assert_eq!(progress.entry_count, 3);
        assert_eq!(progress.stop, WalkStop::BufferFull { index: 0 });
        assert_eq!(offsets, [0, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0]);
        // One child short of the limit: the second element does not fit.
        let mut limit_offsets = [0_u8; 24];
        let near_limit = SlotCounts {
            child_count: OFFSET_MAX - 1,
            ..SlotCounts::default()
        };
        let mut limit_buffers = [SlotBuffer::offsets(
            schema.slot(0),
            2,
            &mut limit_offsets,
            near_limit,
        )];
        let limit_progress = walk_levels(
            &mut streams.clone(),
            schema.leaf(),
            budget,
            &mut limit_buffers,
        )
        .unwrap();
        assert_eq!(limit_progress.entry_count, 1);
        assert_eq!(limit_progress.stop, WalkStop::OffsetsLimit { index: 0 });
        assert_eq!(limit_buffers[0].counts().child_count, OFFSET_MAX);
        assert_eq!(
            limit_offsets[..8],
            [0xFE, 0xFF, 0xFF, 0x7F, 0xFF, 0xFF, 0xFF, 0x7F]
        );
    }

    #[test]
    fn levels_above_their_maximum_are_errors() {
        let schema = Schema::new(&[true], true);
        let budget = WalkBudget {
            entry_count: 5,
            row_start_count: u32::MAX,
            leaf_slot_count: u32::MAX,
        };
        let out_of_range = |value| Err(RleError::ValueOutOfRange { value, max: 3 });
        // A definition level of 4 in a 3-bit stream, as a repeated run and bit-packed.
        for packed_only in [false, true] {
            let definition_input = encode_hybrid(&[4; 8], 3, packed_only);
            let mut streams = LevelStreams {
                repetition: LevelStream {
                    decoder: BitRleDecoder::new(),
                    input: &[0x0A, 0x00][..],
                },
                definition: LevelStream {
                    decoder: ByteRleDecoder::new(3),
                    input: &definition_input[..],
                },
            };
            assert_eq!(
                walk_levels(&mut streams, schema.leaf(), budget, &mut []),
                out_of_range(4)
            );
        }
        // A repetition level of 2 or 3 where `R = 1`, in two-bit bit-planes (a whole
        // group of 8 is walked as planes) and repeated.
        let group_budget = WalkBudget {
            entry_count: 8,
            ..budget
        };
        for (levels, packed_only, value) in [
            ([0, 1, 3, 0, 0, 0, 0, 0], true, 3),
            ([0, 2, 0, 0, 0, 0, 0, 0], true, 2),
            ([2; 8], false, 2),
        ] {
            let repetition_input = encode_hybrid(&levels, 2, packed_only);
            let definition_input = encode_hybrid(&[0; 8], 3, false);
            let mut streams = LevelStreams {
                repetition: LevelStream {
                    decoder: ByteRleDecoder::new(2),
                    input: &repetition_input[..],
                },
                definition: LevelStream {
                    decoder: ByteRleDecoder::new(3),
                    input: &definition_input[..],
                },
            };
            assert_eq!(
                walk_levels(&mut streams, schema.leaf(), group_budget, &mut []),
                Err(RleError::ValueOutOfRange { value, max: 1 })
            );
        }
        // Deprecated `BIT_PACKED` definition levels above the maximum.
        let definition_input = pack_msb_u8(&[3, 4, 0, 0, 0], 3);
        let mut streams = LevelStreams {
            repetition: LevelStream {
                decoder: BitRleDecoder::new(),
                input: &[0x0A, 0x00][..],
            },
            definition: LevelStream {
                decoder: BitPackedMsb::new(&definition_input, 5, 3).unwrap(),
                input: &definition_input[..],
            },
        };
        assert_eq!(
            walk_levels(&mut streams, schema.leaf(), budget, &mut []),
            out_of_range(4)
        );
    }

    #[test]
    fn level_blocks_answer_ge_mask_in_every_form() {
        // One repeated level: a compare.
        let mut block = LevelBlock::default();
        block.push_repeated(2, 40);
        assert_eq!(block.form, LevelForm::Repeated(2));
        assert_eq!(block.ge_mask(0), below(40));
        assert_eq!(block.ge_mask(2), below(40));
        assert_eq!(block.ge_mask(3), 0);
        // The same level again stays one repeated level; another moves it to bytes.
        block.push_repeated(2, 4);
        assert_eq!(block.form, LevelForm::Repeated(2));
        block.push_repeated(1, 4);
        assert!(matches!(block.form, LevelForm::BitPlanes2 { .. }));
        assert_eq!(block.ge_mask(2), below(44));
        assert_eq!(block.ge_mask(1), below(48));
        // Symbols and bit pairs after it, up to a full block.
        block.push_symbols(&[0, 3, 1, 2]);
        block.push_bit_pair(0b1010, 0b1100, 12);
        assert_eq!(block.count(), 64);
        let mut expected_ge_2 = below(44);
        expected_ge_2 |= 0b1010 << 48;
        expected_ge_2 |= 0b1100 << 52;
        assert_eq!(block.ge_mask(2), expected_ge_2);
        assert_eq!(block.ge_mask(3), (1 << 49) | (1 << 55));
        // A short block masks the stale bytes past its count.
        block.clear();
        block.push_symbols(&[1, 0, 1]);
        assert_eq!(block.ge_mask(0), 0b111);
        assert_eq!(block.ge_mask(1), 0b101);
        // One-bit levels: all ones and all zeros stay repeated.
        block.set_bits(below(10), 10, 10);
        assert_eq!(block.form, LevelForm::Repeated(1));
        block.set_bits(0, 0, 10);
        assert_eq!(block.form, LevelForm::Repeated(0));
        block.set_bits(0b1001, 2, 5);
        assert_eq!(block.form, LevelForm::Bits1(0b1001));
        assert_eq!(block.ge_mask(1), 0b1001);
        assert_eq!(block.ge_mask(0), below(5));
        // An empty block answers zero.
        block.clear();
        assert_eq!(block.ge_mask(0), 0);
    }

    #[test]
    fn validity_and_offsets_append_at_any_bit_offset() {
        // Slots 0..64 whole: the valid mask goes in as it is, after 3 bits already held.
        let mut bitmap = [0b101_u8; 9];
        let held = SlotCounts {
            slot_count: 3,
            ..SlotCounts::default()
        };
        let valid = 0x0F0F_0F0F_0F0F_0F0F_u64;
        let whole = append_validity(
            &mut bitmap,
            held,
            ValidityMasks {
                slots: u64::MAX,
                valid,
            },
        );
        assert_eq!(whole.slot_count, 67);
        assert_eq!(whole.null_count, 32);
        assert_eq!(bitmap[0], 0b0111_1101);
        // Slots with holes are packed: slots at 1, 2, 5 of valid bits 0b100100.
        let counts = append_validity(
            &mut bitmap,
            SlotCounts::default(),
            ValidityMasks {
                slots: 0b10_0110,
                valid: 0b10_0100,
            },
        );
        assert_eq!(counts.slot_count, 3);
        assert_eq!(counts.null_count, 1);
        assert_eq!(bitmap[0], 0b110);
        // No slots, nothing written.
        assert_eq!(
            append_validity(
                &mut [],
                counts,
                ValidityMasks {
                    slots: 0,
                    valid: u64::MAX
                }
            ),
            counts
        );
        // Offsets: parents at 0, 3, 4 over children at 1, 2, 4, 5, from 2 children held.
        let mut offsets = [0_u8; 20];
        let offset_counts = append_offsets(
            &mut offsets,
            SlotCounts {
                slot_count: 1,
                child_count: 2,
                ..SlotCounts::default()
            },
            OffsetMasks {
                parents: 0b1_1001,
                children: 0b11_0110,
            },
        );
        assert_eq!(offset_counts.slot_count, 4);
        assert_eq!(offset_counts.child_count, 6);
        write_trailing_offset(&mut offsets, offset_counts);
        assert_eq!(read_offsets(&offsets), [0, 2, 4, 4, 6]);
    }

    /// Repetition and definition levels: `consistent` ones as a writer stores nested
    /// lists, else any in range. Each segment repeats one choice, so runs occur.
    fn generate_levels(
        schema: &Schema,
        segments: &[(u8, u8, u32)],
        consistent: bool,
    ) -> Vec<(u8, u8)> {
        let repetition_level_max = schema.repetition_level_max();
        let definition_level_max = schema.definition_level_max;
        let mut levels = Vec::new();
        // The deepest list the last entry left open, non-empty: a next entry may
        // continue any list down to it.
        let mut open_depth = 0_u8;
        for &(repetition_seed, definition_seed, count) in segments {
            for _ in 0..count {
                let entry = if consistent {
                    let repetition = repetition_seed % (open_depth + 1);
                    // A list continued at depth `r` is present and non-empty down to it.
                    let definition_min = schema.slot(repetition).definition_level;
                    let definition = definition_min
                        + definition_seed % (definition_level_max - definition_min + 1);
                    (repetition, definition)
                } else {
                    (
                        repetition_seed % (repetition_level_max + 1),
                        definition_seed % (definition_level_max + 1),
                    )
                };
                open_depth = (0..=repetition_level_max)
                    .rev()
                    .find(|&depth| entry.1 >= schema.slot(depth).definition_level)
                    .unwrap_or(0);
                levels.push(entry);
            }
        }
        levels
    }

    fn arb_schema() -> impl Strategy<Value = Schema> {
        (prop::collection::vec(any::<bool>(), 1..=3), any::<bool>())
            .prop_map(|(optional_lists, optional_leaf)| Schema::new(&optional_lists, optional_leaf))
    }

    fn arb_case() -> impl Strategy<Value = WalkCase> {
        arb_schema().prop_flat_map(|schema| {
            let segments = prop::collection::vec((any::<u8>(), any::<u8>(), 1_u32..48), 0..24);
            let buffer_seed_list = prop::collection::vec(
                (any::<bool>(), any::<u8>(), any::<u8>(), any::<bool>()),
                0..6,
            );
            let calls = prop::collection::vec(
                (0_u32..8, 0_u32..96, any::<u64>()).prop_map(
                    |(row_start_count, leaf_slot_count, extra_slots)| CallBudget {
                        row_start_count,
                        leaf_slot_count,
                        extra_slots,
                    },
                ),
                1..8,
            );
            (
                Just(schema),
                segments,
                any::<bool>(),
                buffer_seed_list,
                calls,
                prop::sample::select(STREAM_FORMS.to_vec()),
                prop::sample::select(STREAM_FORMS.to_vec()),
                any::<bool>(),
            )
                .prop_map(
                    |(
                        schema,
                        segments,
                        consistent,
                        buffer_seeds,
                        calls,
                        repetition_form,
                        definition_form,
                        packed_only,
                    )| {
                        let levels = generate_levels(&schema, &segments, consistent);
                        let repetition_level_max = schema.repetition_level_max();
                        // The leaf's validity always, then random validity at any depth
                        // and threshold, and offsets at any depth, some near the limit.
                        let mut buffers = vec![(
                            schema.leaf().slot,
                            SlotBufferKind::Validity {
                                threshold: schema.definition_level_max,
                            },
                            0,
                        )];
                        for (is_validity, depth_seed, threshold_seed, near_limit) in buffer_seeds {
                            if is_validity {
                                let depth = depth_seed % (repetition_level_max + 1);
                                let threshold = threshold_seed % (schema.definition_level_max + 1);
                                buffers.push((
                                    schema.slot(depth),
                                    SlotBufferKind::Validity { threshold },
                                    0,
                                ));
                            } else {
                                let depth = depth_seed % repetition_level_max;
                                let child_count = if near_limit {
                                    OFFSET_MAX - u32::from(threshold_seed % 64)
                                } else {
                                    0
                                };
                                buffers.push((
                                    schema.slot(depth),
                                    SlotBufferKind::Offsets {
                                        child: schema.slot(depth + 1),
                                    },
                                    child_count,
                                ));
                            }
                        }
                        WalkCase {
                            schema,
                            levels,
                            repetition_form,
                            definition_form,
                            packed_only,
                            buffers,
                            calls,
                        }
                    },
                )
        })
    }

    proptest! {
        #[test]
        fn walks_resumed_across_calls_match_the_per_entry_reference(case in arb_case()) {
            run_case(&case);
        }
    }
}
