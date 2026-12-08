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
//! [`Cut`] ends a block early at a budget, and [`walk_levels_with`] ties them together over a
//! run of entries, called from [`super::levels::PageLevels::decode_repeated`].

use super::levels::{
    ByteRunStream, INLINE_ANCESTOR_CURSORS, check_level, check_levels, levels_bounded,
};
use super::output::{AncestorBuffer, AncestorOutput};
use crate::encoding::rle::{BitRleDecoder, ByteRun, ByteRunSink, compact_plane};
use crate::errors::RleError;
use crate::primitives::{
    BitCursor, bytes_ge_mask_64, compress_bits, fill_bits, select_bit, write_word_bits,
};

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
    #[inline(always)]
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
            LevelForm::Bytes => self.ge_mask_bytes(threshold),
        }
    }

    /// Cold path for 3..=8-bit unpacked byte blocks, kept out of line so [`Self::ge_mask`]
    /// inlines into the repeated walk as a handful of register operations.
    #[cold]
    #[inline(never)]
    fn ge_mask_bytes(&self, threshold: u8) -> u64 {
        bytes_ge_mask_64(&self.bytes, threshold) & below(self.count)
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
    /// `bits` (bits at and above `count` are zero).
    #[inline]
    fn set_bits(&mut self, bits: u64, count: u32) {
        debug_assert!(count <= BLOCK_ENTRY_COUNT_MAX);
        self.count = count;
        let masked = bits & below(count);
        if masked == 0 {
            self.form = LevelForm::Repeated(0);
        } else if masked == below(count) {
            self.form = LevelForm::Repeated(1);
        } else {
            self.form = LevelForm::Bits1(masked);
        }
    }
}

/// Fills a [`LevelBlock`] from the [`ByteRun`]s of a decoder's walk, checking every level.
struct BlockSink<'a> {
    block: &'a mut LevelBlock,
    level_max: u8,
    /// Every value of the stream's bit width is at most `level_max`, so unpacked levels
    /// need no range check.
    bounded: bool,
}

impl ByteRunSink for BlockSink<'_> {
    #[inline(always)]
    fn run(&mut self, run: ByteRun<'_>) -> Result<(), RleError> {
        match run {
            ByteRun::Repeated { value, count } => {
                // Repeated runs are read as full `u8` regardless of `bit_width`, so
                // always check against `level_max`.
                check_level(value, self.level_max)?;
                self.block.push_repeated(value, count);
            }
            ByteRun::BitPlanes2 { bit0, bit1, count } => {
                let bit0 = compact_plane(bit0);
                let bit1 = compact_plane(bit1);
                if !self.bounded {
                    // The entries above the maximum: a 3 when it is 2, any 2 or 3 when it
                    // is 1. Planes' bits at and above `count` are zero.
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
                }
                self.block.push_bit_pair(bit0, bit1, count);
            }
            ByteRun::Symbols(levels) => {
                if !self.bounded {
                    check_levels(levels, self.level_max)?;
                }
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

    /// Remaining lanes (`1..=7`) to finish the current 8-symbol bit-packed group, or `0`
    /// when already group-aligned (or not in a bit-packed run).
    #[inline]
    fn bit_packed_align_hint(&self) -> u32 {
        0
    }

    /// If the current (or next non-empty) run is a repeated run, returns
    /// `Some((value, remaining))` (with `value` validated `<= level_max`) without
    /// consuming any entries. Returns `None` for bit-packed runs or non-RLE streams.
    #[inline]
    fn peek_repeated_run(
        &mut self,
        _input: &[u8],
        _level_max: u8,
    ) -> Result<Option<(u8, u32)>, RleError> {
        Ok(None)
    }

    /// Consumes `count` entries from the repeated run returned by
    /// [`Self::peek_repeated_run`].
    #[inline]
    fn consume_repeated(&mut self, _count: u32) {}
}

impl<T: ByteRunStream> LevelSource for T {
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
        let bounded = levels_bounded(self.bit_width(), level_max);
        self.walk(
            input,
            count,
            &mut BlockSink {
                block,
                level_max,
                bounded,
            },
        )
    }

    #[inline]
    fn bit_packed_align_hint(&self) -> u32 {
        ByteRunStream::bit_packed_align_hint(self)
    }

    #[inline]
    fn peek_repeated_run(
        &mut self,
        input: &[u8],
        level_max: u8,
    ) -> Result<Option<(u8, u32)>, RleError> {
        if let Some((value, remaining)) = ByteRunStream::peek_repeated_run(self, input)? {
            check_level(value, level_max)?;
            Ok(Some((value, remaining)))
        } else {
            Ok(None)
        }
    }

    #[inline]
    fn consume_repeated(&mut self, count: u32) {
        ByteRunStream::consume_repeated(self, count);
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
        let word = self.decode_word(input, count)?;
        block.set_bits(word, count);
        Ok(())
    }

    #[inline]
    fn peek_repeated_run(
        &mut self,
        input: &[u8],
        level_max: u8,
    ) -> Result<Option<(u8, u32)>, RleError> {
        debug_assert!(level_max >= 1);
        Ok(self
            .peek_repeated_run(input)?
            .map(|(bit, remaining)| (u8::from(bit), remaining)))
    }

    #[inline]
    fn consume_repeated(&mut self, count: u32) {
        Self::consume_repeated(self, count);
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

impl SlotLevel {
    /// Whether an entry with `(repetition, definition)` opens a slot at this level.
    #[inline]
    pub(super) const fn opens(self, repetition: u8, definition: u8) -> bool {
        repetition <= self.depth && definition >= self.definition_level
    }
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

/// Packs the validity bits at the set positions of `masks.slots` into the low
/// `masks.slots.count_ones()` bits of a `u64` (higher bits are zero).
#[inline]
fn pack_validity_bits(masks: ValidityMasks) -> u64 {
    // Slots that run from entry 0 with no gap (every block in which every entry opens a
    // slot at this depth, cut short or not) need no packing: the bits go in as they are.
    if masks.slots & masks.slots.wrapping_add(1) == 0 {
        masks.valid & masks.slots
    } else {
        compress_bits(masks.valid, masks.slots)
    }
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
    let bits = pack_validity_bits(masks);
    write_word_bits(bitmap, counts.slot_count as usize, bits, slot_count);
    SlotCounts {
        slot_count: counts.slot_count + slot_count,
        null_count: counts.null_count + (slot_count - bits.count_ones()),
        ..counts
    }
}

/// Like [`append_validity`], streaming into a persistent [`BitCursor`] so multi-block
/// walks accumulate into a 64-bit register instead of flushing bytes every 64 entries.
#[inline]
fn append_validity_cursor(
    cursor: &mut BitCursor,
    bitmap: &mut [u8],
    counts: SlotCounts,
    masks: ValidityMasks,
) -> SlotCounts {
    let slot_count = masks.slots.count_ones();
    if slot_count == 0 {
        return counts;
    }
    let bits = pack_validity_bits(masks);
    cursor.push_word(bitmap, bits, slot_count);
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
    let dst = &mut offsets[start * 4..(start + parent_count as usize) * 4];
    let dst_chunks = dst.as_chunks_mut::<4>().0;
    if child_count == 0 {
        // Every parent in this block has zero children (null/empty list runs): fill with
        // the constant current `child_count` without per-bit popcounts.
        let bytes = counts.child_count.to_le_bytes();
        for chunk in dst_chunks {
            *chunk = bytes;
        }
        return SlotCounts {
            slot_count: counts.slot_count + parent_count,
            ..counts
        };
    }
    if masks.parents == masks.children {
        // Every parent has exactly one child (1-to-1 lists): emit the ramp
        // `base, base + 1, ...` without serial isolate/popcount loops.
        debug_assert!(counts.child_count + parent_count <= OFFSET_MAX);
        for (index, chunk) in dst_chunks.iter_mut().enumerate() {
            *chunk = (counts.child_count + index as u32).to_le_bytes();
        }
        return SlotCounts {
            slot_count: counts.slot_count + parent_count,
            child_count: counts.child_count + child_count,
            ..counts
        };
    }
    let mut parents_left = masks.parents;
    // Bounded: `dst_chunks.len() == parent_count`, each pass clears one of at most 64
    // set bits.
    for chunk in dst_chunks {
        let low_bit = parents_left.isolate_lowest_one();
        let children_before = (masks.children & (low_bit - 1)).count_ones();
        let offset = counts.child_count + children_before;
        debug_assert!(offset <= OFFSET_MAX);
        *chunk = offset.to_le_bytes();
        parents_left ^= low_bit;
    }
    debug_assert_eq!(parents_left, 0);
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

/// Why a [`walk_levels_with`] stopped.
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

/// Leaf validity bitmap written alongside a repeated walk, already bounded by
/// [`WalkBudget::leaf_slot_count`].
pub(super) struct LeafValidity<'a> {
    pub(super) bitmap: &'a mut [u8],
    pub(super) bit_offset: u32,
}

impl LeafValidity<'_> {
    #[inline]
    fn append_with_cursor(&mut self, cursor: &mut BitCursor, slots: u64, valid: u64) {
        let counts = SlotCounts {
            slot_count: self.bit_offset,
            null_count: 0,
            child_count: 0,
        };
        self.bit_offset =
            append_validity_cursor(cursor, self.bitmap, counts, ValidityMasks { slots, valid })
                .slot_count;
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

/// A constant `(repetition, definition)` level pair repeated `count` times.
#[derive(Debug, Clone, Copy)]
struct RepeatedRun {
    repetition: u8,
    definition: u8,
    count: u32,
}

impl AncestorOutput<'_> {
    /// Depth of the slots this buffer is indexed by.
    const fn slot_depth(&self) -> u8 {
        match self.kind {
            AncestorBuffer::Validity => self.depth,
            AncestorBuffer::Offsets => self.depth - 1,
        }
    }

    /// Slot level for entries indexed by this buffer.
    #[inline]
    const fn slot_level(&self) -> SlotLevel {
        SlotLevel {
            depth: self.slot_depth(),
            definition_level: self.slot_definition_level,
        }
    }

    /// Child slot level counted by an offsets buffer.
    #[inline]
    const fn child_level(&self) -> SlotLevel {
        SlotLevel {
            depth: self.depth,
            definition_level: self.threshold,
        }
    }

    /// Remaining slot capacity in this buffer.
    #[inline]
    fn slot_room(&self) -> u32 {
        let capacity = match self.kind {
            AncestorBuffer::Validity => self.buffer.len().saturating_mul(8),
            AncestorBuffer::Offsets => (self.buffer.len() / 4).saturating_sub(1),
        };
        u32::try_from(capacity)
            .unwrap_or(u32::MAX)
            .saturating_sub(self.slot_count)
    }

    /// Cuts `cut` before the first entry of `blocks` this buffer has no room for.
    #[inline]
    fn limit_cut(&self, blocks: &LevelBlocks, cut: &mut Cut, index: u32) {
        let room = self.slot_room();
        if room < cut.entry_count() {
            cut.limit(
                CutLimit {
                    slots: blocks.slots(self.slot_level()),
                    room,
                },
                WalkStop::BufferFull { index },
            );
        }
        if self.kind == AncestorBuffer::Offsets {
            let child_room = OFFSET_MAX - self.child_count;
            if child_room < cut.entry_count() {
                cut.limit(
                    CutLimit {
                        slots: blocks.slots(self.child_level()),
                        room: child_room,
                    },
                    WalkStop::OffsetsLimit { index },
                );
            }
        }
    }

    /// Appends this buffer's share of `run` in bulk, using `cursor` for validity buffers
    /// when provided. Caller guarantees `run.count` fits every room and offset limit.
    #[inline]
    fn append_repeated(&mut self, run: RepeatedRun, cursor: Option<&mut BitCursor>) {
        let produces_slot = self.slot_level().opens(run.repetition, run.definition);
        match self.kind {
            AncestorBuffer::Validity => {
                if !produces_slot {
                    return;
                }
                let valid = run.definition >= self.threshold;
                match cursor {
                    Some(cursor) => cursor.push_repeated(self.buffer, valid, run.count),
                    None => fill_bits(self.buffer, self.slot_count as usize, run.count, valid),
                }
                self.slot_count += run.count;
                if !valid {
                    self.null_count += run.count;
                }
            }
            AncestorBuffer::Offsets => {
                let produces_child = self.child_level().opens(run.repetition, run.definition);
                if produces_slot {
                    let start = self.slot_count as usize;
                    let dst = &mut self.buffer[start * 4..(start + run.count as usize) * 4];
                    let dst_chunks = dst.as_chunks_mut::<4>().0;
                    if produces_child {
                        debug_assert!(self.child_count + run.count <= OFFSET_MAX);
                        for (index, chunk) in dst_chunks.iter_mut().enumerate() {
                            *chunk = (self.child_count + index as u32).to_le_bytes();
                        }
                        self.child_count += run.count;
                    } else {
                        let bytes = self.child_count.to_le_bytes();
                        for chunk in dst_chunks {
                            *chunk = bytes;
                        }
                    }
                    self.slot_count += run.count;
                } else if produces_child {
                    debug_assert!(self.child_count + run.count <= OFFSET_MAX);
                    self.child_count += run.count;
                }
            }
        }
    }

    /// Appends this buffer's share of the entries of `blocks` in `keep`, using `cursor`
    /// for validity buffers when provided.
    #[inline]
    fn append_with_cursor(
        &mut self,
        blocks: &LevelBlocks,
        keep: u64,
        cursor: Option<&mut BitCursor>,
    ) {
        let slots = blocks.slots(self.slot_level()) & keep;
        let counts = SlotCounts {
            slot_count: self.slot_count,
            null_count: self.null_count,
            child_count: self.child_count,
        };
        let updated = match self.kind {
            AncestorBuffer::Validity => {
                let masks = ValidityMasks {
                    slots,
                    valid: blocks.definition.ge_mask(self.threshold),
                };
                match cursor {
                    Some(cursor) => append_validity_cursor(cursor, self.buffer, counts, masks),
                    None => append_validity(self.buffer, counts, masks),
                }
            }
            AncestorBuffer::Offsets => append_offsets(
                self.buffer,
                counts,
                OffsetMasks {
                    parents: slots,
                    children: blocks.slots(self.child_level()) & keep,
                },
            ),
        };
        self.slot_count = updated.slot_count;
        self.null_count = updated.null_count;
        self.child_count = updated.child_count;
    }

    /// Writes the trailing offset if this buffer holds offsets and has room for it.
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
/// is written at the end.
#[cfg(test)]
pub(super) fn walk_levels<Repetition: LevelSource, Definition: LevelSource>(
    streams: &mut LevelStreams<'_, Repetition, Definition>,
    leaf: LeafLevels,
    budget: WalkBudget,
    buffers: &mut [AncestorOutput<'_>],
) -> Result<WalkProgress, RleError> {
    walk_levels_with(streams, leaf, budget, None, buffers)
}

/// Persistent [`BitCursor`]s held across a [`walk_levels_with`] call for the optional leaf
/// validity bitmap and up to [`INLINE_ANCESTOR_CURSORS`] validity ancestor buffers.
struct ValidityCursors {
    leaf: Option<BitCursor>,
    ancestors: [BitCursor; INLINE_ANCESTOR_CURSORS],
    ancestor_count: usize,
}

impl ValidityCursors {
    /// Initializes a cursor for `leaf_validity` (if any) and for the first
    /// [`INLINE_ANCESTOR_CURSORS`] validity entries in `buffers`.
    #[inline]
    fn new(leaf_validity: Option<&LeafValidity<'_>>, buffers: &[AncestorOutput<'_>]) -> Self {
        let leaf = leaf_validity
            .map(|leaf_buf| BitCursor::new(leaf_buf.bitmap, leaf_buf.bit_offset as usize));
        let mut ancestors = [BitCursor::default(); INLINE_ANCESTOR_CURSORS];
        let mut ancestor_count = 0_usize;
        for buffer in buffers {
            if buffer.kind == AncestorBuffer::Validity && ancestor_count < INLINE_ANCESTOR_CURSORS {
                ancestors[ancestor_count] =
                    BitCursor::new(buffer.buffer, buffer.slot_count as usize);
                ancestor_count += 1;
            }
        }
        Self {
            leaf,
            ancestors,
            ancestor_count,
        }
    }

    /// Appends one block's leaf validity and ancestor buffers using the persistent cursors.
    #[inline]
    fn append_block(
        &mut self,
        leaf_validity: &mut Option<LeafValidity<'_>>,
        kept_leaf_slots: u64,
        valid_leaf: u64,
        buffers: &mut [AncestorOutput<'_>],
        blocks: &LevelBlocks,
        keep: u64,
    ) {
        if let (Some(leaf_buf), Some(cursor)) = (leaf_validity.as_mut(), self.leaf.as_mut()) {
            leaf_buf.append_with_cursor(cursor, kept_leaf_slots, valid_leaf);
        }
        let mut cursor_index = 0_usize;
        for buffer in buffers {
            let cursor =
                if buffer.kind == AncestorBuffer::Validity && cursor_index < self.ancestor_count {
                    let slot = &mut self.ancestors[cursor_index];
                    cursor_index += 1;
                    Some(slot)
                } else {
                    None
                };
            buffer.append_with_cursor(blocks, keep, cursor);
        }
    }

    /// Appends a bulk repeated run's leaf validity and ancestor buffers using the
    /// persistent cursors.
    #[inline]
    fn append_repeated(
        &mut self,
        leaf_validity: &mut Option<LeafValidity<'_>>,
        leaf: LeafLevels,
        buffers: &mut [AncestorOutput<'_>],
        run: RepeatedRun,
    ) {
        if leaf.slot.opens(run.repetition, run.definition)
            && let (Some(leaf_buf), Some(cursor)) = (leaf_validity.as_mut(), self.leaf.as_mut())
        {
            cursor.push_repeated(
                leaf_buf.bitmap,
                run.definition == leaf.definition_level_max,
                run.count,
            );
            leaf_buf.bit_offset += run.count;
        }
        let mut cursor_index = 0_usize;
        for buffer in buffers {
            let cursor =
                if buffer.kind == AncestorBuffer::Validity && cursor_index < self.ancestor_count {
                    let slot = &mut self.ancestors[cursor_index];
                    cursor_index += 1;
                    Some(slot)
                } else {
                    None
                };
            buffer.append_repeated(run, cursor);
        }
    }

    /// Flushes every persistent cursor to its bitmap.
    #[inline]
    fn finish(
        self,
        leaf_validity: &mut Option<LeafValidity<'_>>,
        buffers: &mut [AncestorOutput<'_>],
    ) {
        if let (Some(leaf_buf), Some(cursor)) = (leaf_validity.as_mut(), self.leaf) {
            cursor.finish(leaf_buf.bitmap);
        }
        let mut cursor_index = 0_usize;
        for buffer in buffers {
            if buffer.kind == AncestorBuffer::Validity && cursor_index < self.ancestor_count {
                self.ancestors[cursor_index].finish(buffer.buffer);
                cursor_index += 1;
            }
        }
    }
}

/// Core block walk shared by [`walk_levels`] and the column reader's repeated step:
/// writes optional `leaf_validity` (already bounded by `budget.leaf_slot_count`) and
/// every buffer in `buffers`.
pub(super) fn walk_levels_with<Repetition: LevelSource, Definition: LevelSource>(
    streams: &mut LevelStreams<'_, Repetition, Definition>,
    leaf: LeafLevels,
    budget: WalkBudget,
    mut leaf_validity: Option<LeafValidity<'_>>,
    buffers: &mut [AncestorOutput<'_>],
) -> Result<WalkProgress, RleError> {
    debug_assert!(leaf.slot.definition_level <= leaf.definition_level_max);
    debug_assert!(
        buffers
            .iter()
            .all(|buffer| buffer.slot_depth() <= leaf.slot.depth)
    );
    let mut cursors = ValidityCursors::new(leaf_validity.as_ref(), buffers);
    let result = walk_levels_loop(
        streams,
        leaf,
        budget,
        &mut leaf_validity,
        buffers,
        &mut cursors,
    );
    // Always flush every persistent validity cursor before returning, including on early
    // stops and errors, so no accumulated bits remain unflushed.
    cursors.finish(&mut leaf_validity, buffers);
    let progress = result?;
    for buffer in &mut *buffers {
        buffer.finish_offsets();
    }
    Ok(progress)
}

impl<Repetition: LevelSource, Definition: LevelSource> LevelStreams<'_, Repetition, Definition> {
    /// Fills both level blocks with `count` entries from their streams.
    #[inline]
    fn fill_blocks(
        &mut self,
        count: u32,
        repetition_level_max: u8,
        definition_level_max: u8,
        blocks: &mut LevelBlocks,
    ) -> Result<(), RleError> {
        self.repetition.decoder.fill_block(
            self.repetition.input,
            count,
            repetition_level_max,
            &mut blocks.repetition,
        )?;
        self.definition.decoder.fill_block(
            self.definition.input,
            count,
            definition_level_max,
            &mut blocks.definition,
        )
    }

    /// Remaining lanes (`1..=7`) to align a mid-group 2..=8-bit decoder, or `0`.
    #[inline]
    fn bit_packed_align_hint(&self) -> u32 {
        let def_align = self.definition.decoder.bit_packed_align_hint();
        if def_align > 0 {
            def_align
        } else {
            self.repetition.decoder.bit_packed_align_hint()
        }
    }
}

/// Maximum entries of `run` that fit the row budget, leaf-slot budget, every ancestor
/// buffer's remaining room, and `OFFSET_MAX`.
#[inline]
fn repeated_run_entries(
    run: RepeatedRun,
    leaf: LeafLevels,
    budget: WalkBudget,
    progress: WalkProgress,
    buffers: &[AncestorOutput<'_>],
) -> u32 {
    let mut entries = run.count;
    if run.repetition == 0 {
        entries = entries.min(budget.row_start_count - progress.row_start_count);
    }
    if leaf.slot.opens(run.repetition, run.definition) {
        entries = entries.min(budget.leaf_slot_count - progress.leaf_slot_count);
    }
    for buffer in buffers {
        if buffer.slot_level().opens(run.repetition, run.definition) {
            entries = entries.min(buffer.slot_room());
        }
        if buffer.kind == AncestorBuffer::Offsets
            && buffer.child_level().opens(run.repetition, run.definition)
        {
            entries = entries.min(OFFSET_MAX - buffer.child_count);
        }
    }
    entries
}

/// Attempts to advance both streams through a shared repeated run of at least
/// [`BLOCK_ENTRY_COUNT_MAX`] entries in bulk. Returns `Ok(true)` when entries were
/// consumed (caller should continue to the next iteration), or `Ok(false)` to fall
/// through to the 64-entry block path.
#[inline]
fn try_walk_repeated_run<Repetition: LevelSource, Definition: LevelSource>(
    streams: &mut LevelStreams<'_, Repetition, Definition>,
    leaf: LeafLevels,
    budget: WalkBudget,
    progress: &mut WalkProgress,
    leaf_validity: &mut Option<LeafValidity<'_>>,
    buffers: &mut [AncestorOutput<'_>],
    cursors: &mut ValidityCursors,
) -> Result<bool, RleError> {
    let remaining = budget.entry_count - progress.entry_count;
    if remaining < BLOCK_ENTRY_COUNT_MAX {
        return Ok(false);
    }
    let Some((repetition, repetition_remaining)) = streams
        .repetition
        .decoder
        .peek_repeated_run(streams.repetition.input, leaf.slot.depth)?
    else {
        return Ok(false);
    };
    if repetition_remaining < BLOCK_ENTRY_COUNT_MAX {
        return Ok(false);
    }
    let Some((definition, definition_remaining)) = streams
        .definition
        .decoder
        .peek_repeated_run(streams.definition.input, leaf.definition_level_max)?
    else {
        return Ok(false);
    };
    if definition_remaining < BLOCK_ENTRY_COUNT_MAX {
        return Ok(false);
    }
    let available = RepeatedRun {
        repetition,
        definition,
        count: remaining
            .min(repetition_remaining)
            .min(definition_remaining),
    };
    let run_entries = repeated_run_entries(available, leaf, budget, *progress, buffers);
    if run_entries == 0 {
        return Ok(false);
    }
    let run = RepeatedRun {
        count: run_entries,
        ..available
    };
    cursors.append_repeated(leaf_validity, leaf, buffers, run);
    streams.repetition.decoder.consume_repeated(run_entries);
    streams.definition.decoder.consume_repeated(run_entries);
    progress.entry_count += run_entries;
    if repetition == 0 {
        progress.row_start_count += run_entries;
    }
    if leaf.slot.opens(repetition, definition) {
        progress.leaf_slot_count += run_entries;
    }
    if definition == leaf.definition_level_max {
        progress.value_count += run_entries;
    }
    Ok(true)
}

/// Inner block loop of [`walk_levels_with`], separated so cursor flushing always runs on
/// both normal exit and error paths.
#[inline]
fn walk_levels_loop<Repetition: LevelSource, Definition: LevelSource>(
    streams: &mut LevelStreams<'_, Repetition, Definition>,
    leaf: LeafLevels,
    budget: WalkBudget,
    leaf_validity: &mut Option<LeafValidity<'_>>,
    buffers: &mut [AncestorOutput<'_>],
    cursors: &mut ValidityCursors,
) -> Result<WalkProgress, RleError> {
    let repetition_level_max = leaf.slot.depth;
    let row_start = SlotLevel {
        depth: 0,
        definition_level: 0,
    };
    // If a 2..=8-bit decoder resumed mid-group (from an earlier batch cut at `E % 8 != 0`),
    // take one short aligning block up front so every subsequent 64-entry block hits the
    // group-aligned fast path (`walk_full_groups_2bit`).
    let align_hint = streams.bit_packed_align_hint();
    let mut blocks = LevelBlocks::default();
    let mut progress = WalkProgress {
        entry_count: 0,
        row_start_count: 0,
        leaf_slot_count: 0,
        value_count: 0,
        stop: WalkStop::EntriesExhausted,
    };
    // Bounded: each pass takes a repeated run or a block of `1..=64` entries of
    // `budget.entry_count`, or ends the walk.
    while progress.entry_count < budget.entry_count {
        let remaining = budget.entry_count - progress.entry_count;
        let repetition_before = streams.repetition.decoder;
        let definition_before = streams.definition.decoder;
        if try_walk_repeated_run(
            streams,
            leaf,
            budget,
            &mut progress,
            leaf_validity,
            buffers,
            cursors,
        )? {
            continue;
        }
        let block_count = if progress.entry_count == 0 && align_hint > 0 && remaining > align_hint {
            align_hint
        } else {
            remaining.min(BLOCK_ENTRY_COUNT_MAX)
        };
        streams.fill_blocks(
            block_count,
            repetition_level_max,
            leaf.definition_level_max,
            &mut blocks,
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
        let kept_leaf_slots = leaf_slots & keep;
        let valid_leaf = blocks.definition.ge_mask(leaf.definition_level_max);
        cursors.append_block(
            leaf_validity,
            kept_leaf_slots,
            valid_leaf,
            buffers,
            &blocks,
            keep,
        );
        progress.entry_count += cut.entry_count();
        progress.row_start_count += (row_starts & keep).count_ones();
        progress.leaf_slot_count += kept_leaf_slots.count_ones();
        progress.value_count += (valid_leaf & keep).count_ones();

        if let Some(stop) = cut.stop() {
            // Back to the block's start, a 12-byte copy each, and on to the cut.
            streams.repetition.decoder = repetition_before;
            streams.definition.decoder = definition_before;
            if cut.entry_count() > 0 {
                streams.fill_blocks(
                    cut.entry_count(),
                    repetition_level_max,
                    leaf.definition_level_max,
                    &mut blocks,
                )?;
            }
            progress.stop = stop;
            break;
        }
    }
    Ok(progress)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::encoding::rle::tests::{GeneralTestRun, pack_msb_u8, serialize_general_runs};
    use crate::encoding::rle::{BitPackedMsb, ByteRleDecoder, bit_width_for_max};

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

    /// What a test buffer holds.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum TestBufferKind {
        Validity { threshold: u8 },
        Offsets { child: SlotLevel },
    }

    fn test_validity(
        slot: SlotLevel,
        threshold: u8,
        bitmap: &mut [u8],
        counts: SlotCounts,
    ) -> AncestorOutput<'_> {
        AncestorOutput {
            buffer: bitmap,
            threshold,
            kind: AncestorBuffer::Validity,
            depth: slot.depth,
            slot_definition_level: slot.definition_level,
            slot_count: counts.slot_count,
            null_count: counts.null_count,
            child_count: counts.child_count,
        }
    }

    fn test_offsets(
        parent: SlotLevel,
        child_definition_level: u8,
        offsets: &mut [u8],
        counts: SlotCounts,
    ) -> AncestorOutput<'_> {
        debug_assert!(parent.depth < u8::MAX);
        debug_assert!(offsets.len() / 4 > counts.slot_count as usize);
        AncestorOutput {
            buffer: offsets,
            threshold: child_definition_level,
            kind: AncestorBuffer::Offsets,
            depth: parent.depth + 1,
            slot_definition_level: parent.definition_level,
            slot_count: counts.slot_count,
            null_count: counts.null_count,
            child_count: counts.child_count,
        }
    }

    const fn ancestor_counts(output: &AncestorOutput<'_>) -> SlotCounts {
        SlotCounts {
            slot_count: output.slot_count,
            null_count: output.null_count,
            child_count: output.child_count,
        }
    }

    /// A buffer as the per-entry reference keeps it.
    #[derive(Debug, Clone)]
    struct ReferenceBuffer {
        slot: SlotLevel,
        kind: TestBufferKind,
        validity: Vec<bool>,
        offsets: Vec<u32>,
        null_count: u32,
        child_count: u32,
    }

    impl ReferenceBuffer {
        fn new(slot: SlotLevel, kind: TestBufferKind, child_count: u32) -> Self {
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
                TestBufferKind::Validity { .. } => self.validity.len(),
                TestBufferKind::Offsets { .. } => self.offsets.len(),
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
                    if let TestBufferKind::Offsets { child } = buffer.kind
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
                    TestBufferKind::Validity { threshold } => {
                        if opens(entry, buffer.slot) {
                            buffer.validity.push(entry.1 >= threshold);
                            buffer.null_count += u32::from(entry.1 < threshold);
                        }
                    }
                    TestBufferKind::Offsets { child } => {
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
        buffers: Vec<(SlotLevel, TestBufferKind, u32)>,
        calls: Vec<CallBudget>,
    }

    /// Bytes a buffer needs to hold `slot_count` slots, and `extra` more.
    fn buffer_size(kind: TestBufferKind, slot_count: usize, extra: usize) -> usize {
        match kind {
            TestBufferKind::Validity { .. } => slot_count.div_ceil(8) + extra.div_ceil(8),
            TestBufferKind::Offsets { .. } => (slot_count + 1 + extra) * 4,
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
                    TestBufferKind::Validity { .. } => size * 8,
                    TestBufferKind::Offsets { .. } => size / 4 - 1,
                })
                .collect();
            let mut ancestor_buffers = attach_buffers(&mut buffers, &sizes);
            let progress = walk_levels(&mut streams, leaf, budget, &mut ancestor_buffers).unwrap();
            let counts: Vec<SlotCounts> = ancestor_buffers.iter().map(ancestor_counts).collect();
            drop(ancestor_buffers);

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
    fn attach_buffers<'a>(
        buffers: &'a mut [TestBuffer],
        sizes: &[usize],
    ) -> Vec<AncestorOutput<'a>> {
        buffers
            .iter_mut()
            .zip(sizes)
            .map(|(buffer, &size)| {
                let bytes = &mut buffer.bytes[..size];
                match buffer.reference.kind {
                    TestBufferKind::Validity { threshold } => {
                        test_validity(buffer.reference.slot, threshold, bytes, buffer.counts)
                    }
                    TestBufferKind::Offsets { child } => test_offsets(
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
            TestBufferKind::Validity { .. } => {
                assert_eq!(buffer.counts.null_count, reference.null_count);
                for (index, &valid) in reference.validity.iter().enumerate() {
                    let bit = (buffer.bytes[index / 8] >> (index % 8)) & 1 == 1;
                    assert_eq!(bit, valid, "validity bit {index}");
                }
            }
            TestBufferKind::Offsets { .. } => {
                assert_eq!(buffer.counts.child_count, reference.child_count);
                let offsets = read_offsets(&buffer.bytes[..(slot_count + 1) * 4]);
                assert_eq!(offsets[..slot_count], reference.offsets[..]);
                assert_eq!(offsets[slot_count], reference.child_count);
            }
        }
    }

    const STREAM_FORMS: [StreamForm; 2] = [StreamForm::Hybrid, StreamForm::BitPacked];

    /// The worked example: `optional group a (LIST) { repeated group list { optional
    /// int32 element } }`, rows `[1, null]`, `null`, `[]`, `[2]`.
    const EXAMPLE_LEVELS: [(u8, u8); 5] = [(0, 3), (1, 2), (0, 0), (0, 1), (0, 3)];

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
        let mut buffers = [test_offsets(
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
        let mut limit_buffers = [test_offsets(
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
        assert_eq!(ancestor_counts(&limit_buffers[0]).child_count, OFFSET_MAX);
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
        block.set_bits(below(10), 10);
        assert_eq!(block.form, LevelForm::Repeated(1));
        block.set_bits(0, 10);
        assert_eq!(block.form, LevelForm::Repeated(0));
        block.set_bits(0b1001, 5);
        assert_eq!(block.form, LevelForm::Bits1(0b1001));
        assert_eq!(block.ge_mask(1), 0b1001);
        assert_eq!(block.ge_mask(0), below(5));
        // An empty block answers zero.
        block.clear();
        assert_eq!(block.ge_mask(0), 0);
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
                            TestBufferKind::Validity {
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
                                    TestBufferKind::Validity { threshold },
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
                                    TestBufferKind::Offsets {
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

    #[test]
    fn append_offsets_one_to_one_ramp_and_general_path() {
        // 1-to-1 ramp (`parents == children`) with non-zero starting slot and child counts.
        let masks = OffsetMasks {
            parents: 0x00FF_00AA_5555_0F0F,
            children: 0x00FF_00AA_5555_0F0F,
        };
        let parent_count = masks.parents.count_ones();
        let start_slot = 3_u32;
        let base_child = 100_u32;
        let mut offsets = vec![0xCC_u8; (start_slot as usize + parent_count as usize + 1) * 4];
        let updated = append_offsets(
            &mut offsets,
            SlotCounts {
                slot_count: start_slot,
                null_count: 0,
                child_count: base_child,
            },
            masks,
        );
        assert_eq!(updated.slot_count, start_slot + parent_count);
        assert_eq!(updated.child_count, base_child + parent_count);
        let written =
            read_offsets(&offsets[start_slot as usize * 4..updated.slot_count as usize * 4]);
        let expected: Vec<u32> = (0..parent_count).map(|i| base_child + i).collect();
        assert_eq!(written, expected);

        // General path: mixed empty, single, and multi-element lists with non-zero start.
        let general_masks = OffsetMasks {
            parents: 0b1010_0101,
            children: 0b1111_0011,
        };
        let mut general_offsets = vec![0xDD_u8; (2 + 4 + 1) * 4];
        let updated_general = append_offsets(
            &mut general_offsets,
            SlotCounts {
                slot_count: 2,
                null_count: 0,
                child_count: 10,
            },
            general_masks,
        );
        assert_eq!(updated_general.slot_count, 6);
        assert_eq!(updated_general.child_count, 16);
        // Parents at bits 0, 2, 5, 7; children at bits 0, 1, 4, 5, 6, 7 ->
        // children before each parent: 0, 2, 3, 5.
        assert_eq!(read_offsets(&general_offsets[8..24]), vec![10, 12, 13, 15]);
    }

    /// Deterministic synthetic `(rep, def)` levels for a single optional list of optional
    /// elements: mixes row starts, continuations, empty/null lists, and null elements.
    fn synthetic_list_levels(count: usize, list_period: usize) -> Vec<(u8, u8)> {
        (0_usize..count)
            .map(|i| {
                let rep = u8::from(i % list_period != 0);
                let def = if rep == 0 {
                    u8::try_from(i % 4).unwrap()
                } else {
                    2 + u8::try_from(i % 2).unwrap()
                };
                (rep, def)
            })
            .collect()
    }

    fn assert_validity_bitmap_matches(
        bitmap: &[u8],
        bit_offset: usize,
        levels: &[(u8, u8)],
        slot: SlotLevel,
        threshold: u8,
        expected_counts: Option<SlotCounts>,
    ) {
        let mut expected = Vec::new();
        let mut expected_nulls = 0_u32;
        for &entry in levels {
            if opens(entry, slot) {
                let valid = entry.1 >= threshold;
                expected.push(valid);
                expected_nulls += u32::from(!valid);
            }
        }
        if let Some(counts) = expected_counts {
            assert_eq!(counts.slot_count as usize, expected.len());
            assert_eq!(counts.null_count, expected_nulls);
        }
        for (i, &valid) in expected.iter().enumerate() {
            let bit_idx = bit_offset + i;
            let got = (bitmap[bit_idx / 8] >> (bit_idx % 8)) & 1 == 1;
            assert_eq!(got, valid, "bit {i}");
        }
    }

    #[test]
    fn persistent_validity_cursors_flush_across_blocks_stops_and_overflow_ancestors() {
        // 10 validity ancestors (> INLINE_ANCESTOR_CURSORS == 8) interleaved with an offsets
        // buffer, plus a leaf validity bitmap, over > 2 full 64-entry blocks.
        let schema = Schema::new(&[true], true);
        let levels = synthetic_list_levels(170, 3);
        let rep_input = encode_hybrid(&levels.iter().map(|e| e.0).collect::<Vec<_>>(), 1, true);
        let def_input = encode_hybrid(&levels.iter().map(|e| e.1).collect::<Vec<_>>(), 2, true);

        let mut leaf_bitmap = vec![0xAA_u8; 32];
        let mut ancestor_bitmaps = vec![vec![0x55_u8; 32]; 10];
        let mut offsets_bytes = vec![0_u8; 1024];
        let mut streams = LevelStreams {
            repetition: LevelStream {
                decoder: BitRleDecoder::new(),
                input: &rep_input[..],
            },
            definition: LevelStream {
                decoder: ByteRleDecoder::new(2),
                input: &def_input[..],
            },
        };

        let mut leaf_offset = 3_u32;
        let mut ancestor_counts_vec = vec![SlotCounts::default(); 10];
        let mut offsets_counts = SlotCounts::default();
        // Call 1 stops mid-block at RowBudget (25 rows = 75 entries); Call 2 finishes.
        for (budget_rows, remaining, expected_entries, expected_stop) in [
            (25_u32, 170_u32, 75_u32, WalkStop::RowBudget),
            (u32::MAX, 95_u32, 95_u32, WalkStop::EntriesExhausted),
        ] {
            let mut buffers: Vec<AncestorOutput<'_>> = ancestor_bitmaps
                .iter_mut()
                .zip(&ancestor_counts_vec)
                .enumerate()
                .map(|(i, (bitmap, &counts))| {
                    let threshold = u8::try_from((i % 3) + 1).unwrap();
                    let depth = u8::from(i % 2 == 1);
                    test_validity(schema.slot(depth), threshold, bitmap, counts)
                })
                .collect();
            buffers.insert(
                2,
                test_offsets(schema.slot(0), 2, &mut offsets_bytes, offsets_counts),
            );
            let progress = walk_levels_with(
                &mut streams,
                schema.leaf(),
                WalkBudget {
                    entry_count: remaining,
                    row_start_count: budget_rows,
                    leaf_slot_count: u32::MAX,
                },
                Some(LeafValidity {
                    bitmap: &mut leaf_bitmap,
                    bit_offset: leaf_offset,
                }),
                &mut buffers,
            )
            .unwrap();
            assert_eq!(progress.stop, expected_stop);
            assert_eq!(progress.entry_count, expected_entries);
            leaf_offset += progress.leaf_slot_count;
            let mut v_idx = 0;
            for buf in &buffers {
                if buf.kind == AncestorBuffer::Offsets {
                    offsets_counts = ancestor_counts(buf);
                } else {
                    ancestor_counts_vec[v_idx] = ancestor_counts(buf);
                    v_idx += 1;
                }
            }
        }

        assert_validity_bitmap_matches(
            &leaf_bitmap,
            3,
            &levels,
            schema.leaf().slot,
            schema.definition_level_max,
            None,
        );
        for (anc_idx, (bitmap, &counts)) in ancestor_bitmaps
            .iter()
            .zip(&ancestor_counts_vec)
            .enumerate()
        {
            let threshold = u8::try_from((anc_idx % 3) + 1).unwrap();
            let depth = u8::from(anc_idx % 2 == 1);
            assert_validity_bitmap_matches(
                bitmap,
                0,
                &levels,
                schema.slot(depth),
                threshold,
                Some(counts),
            );
        }
    }

    #[test]
    fn persistent_validity_cursors_flush_before_returning_error() {
        let schema = Schema::new(&[true], true);
        let levels = synthetic_list_levels(100, 3);
        let rep_input = encode_hybrid(&levels.iter().map(|e| e.0).collect::<Vec<_>>(), 1, true);
        let short_def = encode_hybrid(
            &levels[..64].iter().map(|e| e.1).collect::<Vec<_>>(),
            2,
            true,
        );
        let mut streams = LevelStreams {
            repetition: LevelStream {
                decoder: BitRleDecoder::new(),
                input: &rep_input[..],
            },
            definition: LevelStream {
                decoder: ByteRleDecoder::new(2),
                input: &short_def[..],
            },
        };
        let mut err_leaf = vec![0_u8; 32];
        let mut err_anc = vec![0_u8; 32];
        let mut err_buffers = [test_validity(
            schema.slot(0),
            1,
            &mut err_anc,
            SlotCounts::default(),
        )];
        let err = walk_levels_with(
            &mut streams,
            schema.leaf(),
            WalkBudget {
                entry_count: 100,
                row_start_count: u32::MAX,
                leaf_slot_count: u32::MAX,
            },
            Some(LeafValidity {
                bitmap: &mut err_leaf,
                bit_offset: 0,
            }),
            &mut err_buffers,
        );
        assert_eq!(err, Err(RleError::UnexpectedEof));
        let err_anc_counts = ancestor_counts(&err_buffers[0]);
        // First 64-entry block's bits were accumulated and must be flushed before returning.
        assert_validity_bitmap_matches(
            &err_anc,
            0,
            &levels[..64],
            schema.slot(0),
            1,
            Some(err_anc_counts),
        );
        assert_validity_bitmap_matches(
            &err_leaf,
            0,
            &levels[..64],
            schema.leaf().slot,
            schema.definition_level_max,
            None,
        );
    }

    /// Wrapper recording every `fill_block` count and whether `ByteRleDecoder` was
    /// aligned (`bit_packed_align_hint() == 0`) at entry.
    #[derive(Clone, Copy)]
    struct RecordingByteSource {
        inner: ByteRleDecoder,
        block_count: usize,
        unaligned_blocks: usize,
        first_block_size: u32,
    }

    impl LevelSource for RecordingByteSource {
        fn fill_block(
            &mut self,
            input: &[u8],
            count: u32,
            level_max: u8,
            block: &mut LevelBlock,
        ) -> Result<(), RleError> {
            if self.block_count == 0 {
                self.first_block_size = count;
            }
            if self.inner.bit_packed_align_hint() != 0 {
                self.unaligned_blocks += 1;
            }
            self.block_count += 1;
            self.inner.fill_block(input, count, level_max, block)
        }

        fn bit_packed_align_hint(&self) -> u32 {
            self.inner.bit_packed_align_hint()
        }
    }

    #[test]
    fn unaligned_two_bit_walk_realigns_to_group_boundary() {
        let schema = Schema::new(&[true], true);
        let levels = synthetic_list_levels(200, 5);
        let rep_input = encode_hybrid(&levels.iter().map(|e| e.0).collect::<Vec<_>>(), 1, true);
        let def_input = encode_hybrid(&levels.iter().map(|e| e.1).collect::<Vec<_>>(), 2, true);
        let mut streams = LevelStreams {
            repetition: LevelStream {
                decoder: BitRleDecoder::new(),
                input: &rep_input[..],
            },
            definition: LevelStream {
                decoder: RecordingByteSource {
                    inner: ByteRleDecoder::new(2),
                    block_count: 0,
                    unaligned_blocks: 0,
                    first_block_size: 0,
                },
                input: &def_input[..],
            },
        };

        // Batch 1: take 13 entries (`13 % 8 == 5`), leaving `offset == 5` (`align_hint == 3`).
        let mut leaf_bitmap = vec![0_u8; 32];
        let mut offsets = vec![0_u8; 1024];
        let mut buffers = [test_offsets(
            schema.slot(0),
            2,
            &mut offsets,
            SlotCounts::default(),
        )];
        let p1 = walk_levels_with(
            &mut streams,
            schema.leaf(),
            WalkBudget {
                entry_count: 13,
                row_start_count: u32::MAX,
                leaf_slot_count: u32::MAX,
            },
            Some(LeafValidity {
                bitmap: &mut leaf_bitmap,
                bit_offset: 0,
            }),
            &mut buffers,
        )
        .unwrap();
        assert_eq!(p1.entry_count, 13);
        assert_eq!(streams.definition.decoder.bit_packed_align_hint(), 3);

        // Batch 2: reset counters and take the remaining 187 entries (`3 + 64 + 64 + 56`).
        streams.definition.decoder.block_count = 0;
        streams.definition.decoder.unaligned_blocks = 0;
        streams.definition.decoder.first_block_size = 0;
        let p2 = walk_levels_with(
            &mut streams,
            schema.leaf(),
            WalkBudget {
                entry_count: 187,
                row_start_count: u32::MAX,
                leaf_slot_count: u32::MAX,
            },
            Some(LeafValidity {
                bitmap: &mut leaf_bitmap,
                bit_offset: p1.leaf_slot_count,
            }),
            &mut buffers,
        )
        .unwrap();
        assert_eq!(p2.entry_count, 187);
        // Only the 3-entry aligning block ran unaligned; all subsequent 64-entry blocks
        // started at `offset == 0`.
        assert_eq!(streams.definition.decoder.first_block_size, 3);
        assert_eq!(streams.definition.decoder.unaligned_blocks, 1);
        assert_eq!(streams.definition.decoder.block_count, 4);
        assert_eq!(streams.definition.decoder.bit_packed_align_hint(), 0);
        assert_validity_bitmap_matches(
            &leaf_bitmap,
            0,
            &levels,
            schema.leaf().slot,
            schema.definition_level_max,
            None,
        );
    }

    #[test]
    fn bulk_repeated_runs_match_reference_oracle() {
        let schema = Schema::new(&[true], true);
        let buffers = vec![
            (
                schema.leaf().slot,
                TestBufferKind::Validity {
                    threshold: schema.definition_level_max,
                },
                0,
            ),
            (schema.slot(0), TestBufferKind::Validity { threshold: 1 }, 0),
            (
                schema.slot(0),
                TestBufferKind::Offsets {
                    child: schema.slot(1),
                },
                0,
            ),
        ];
        let unlimited = vec![CallBudget {
            row_start_count: u32::MAX,
            leaf_slot_count: u32::MAX,
            extra_slots: u64::MAX,
        }];

        // 1. Long single-list repeated run: 1 row start + 10,000 continuations (`rep = 1, def = 3`).
        let mut single_list = Vec::with_capacity(10_001);
        single_list.push((0, 3));
        single_list.resize(10_001, (1, 3));
        run_case(&WalkCase {
            schema: schema.clone(),
            levels: single_list,
            repetition_form: StreamForm::Hybrid,
            definition_form: StreamForm::Hybrid,
            packed_only: false,
            buffers: buffers.clone(),
            calls: unlimited.clone(),
        });

        // 2. Long all-null (`rep = 0, def = 0`) and all-empty (`rep = 0, def = 1`) list runs.
        for def in [0_u8, 1_u8] {
            run_case(&WalkCase {
                schema: schema.clone(),
                levels: vec![(0, def); 10_000],
                repetition_form: StreamForm::Hybrid,
                definition_form: StreamForm::Hybrid,
                packed_only: false,
                buffers: buffers.clone(),
                calls: unlimited.clone(),
            });
        }

        // 3. Long 1-element list run (`rep = 0, def = 3`), including null-element variant (`def = 2`).
        for def in [2_u8, 3_u8] {
            run_case(&WalkCase {
                schema: schema.clone(),
                levels: vec![(0, def); 10_000],
                repetition_form: StreamForm::Hybrid,
                definition_form: StreamForm::Hybrid,
                packed_only: false,
                buffers: buffers.clone(),
                calls: unlimited.clone(),
            });
        }
    }

    fn assert_bulk_matches_packed(
        schema: &Schema,
        levels: &[(u8, u8)],
        budget: WalkBudget,
        val_cap_bytes: usize,
        off_cap_bytes: usize,
        initial_child: u32,
    ) -> WalkProgress {
        let mut results = Vec::new();
        for packed_only in [false, true] {
            let rep_in = encode_hybrid(
                &levels.iter().map(|e| e.0).collect::<Vec<_>>(),
                1,
                packed_only,
            );
            let def_in = encode_hybrid(
                &levels.iter().map(|e| e.1).collect::<Vec<_>>(),
                2,
                packed_only,
            );
            let mut streams = LevelStreams {
                repetition: LevelStream {
                    decoder: BitRleDecoder::new(),
                    input: &rep_in[..],
                },
                definition: LevelStream {
                    decoder: ByteRleDecoder::new(2),
                    input: &def_in[..],
                },
            };
            let mut leaf_bitmap = vec![0xA5_u8; 128];
            let mut anc_bitmap = vec![0x5A_u8; val_cap_bytes];
            let mut anc_offsets = vec![0_u8; off_cap_bytes];
            let mut buffers = [
                test_validity(schema.slot(0), 1, &mut anc_bitmap, SlotCounts::default()),
                test_offsets(
                    schema.slot(0),
                    2,
                    &mut anc_offsets,
                    SlotCounts {
                        child_count: initial_child,
                        ..SlotCounts::default()
                    },
                ),
            ];
            let progress = walk_levels_with(
                &mut streams,
                schema.leaf(),
                budget,
                Some(LeafValidity {
                    bitmap: &mut leaf_bitmap,
                    bit_offset: 3,
                }),
                &mut buffers,
            )
            .unwrap();
            let counts: Vec<SlotCounts> = buffers.iter().map(ancestor_counts).collect();
            results.push((progress, counts, leaf_bitmap, anc_bitmap, anc_offsets));
        }
        assert_eq!(results[0].0, results[1].0);
        assert_eq!(results[0].1, results[1].1);
        assert_eq!(results[0].2, results[1].2);
        assert_eq!(results[0].3, results[1].3);
        assert_eq!(results[0].4, results[1].4);
        results[0].0
    }

    #[test]
    fn bulk_repeated_runs_respect_budgets_and_stop_precedence() {
        let schema = Schema::new(&[true], true);
        let run_len = 500_u32;
        let one_elem = vec![(0_u8, 3_u8); run_len as usize];
        let long_list = vec![(1_u8, 3_u8); run_len as usize];

        let cases = [
            // RowBudget stop mid-run.
            (
                &one_elem[..],
                WalkBudget {
                    entry_count: run_len,
                    row_start_count: 137,
                    leaf_slot_count: u32::MAX,
                },
                128_usize,
                4096_usize,
                0_u32,
                137_u32,
                WalkStop::RowBudget,
            ),
            // LeafSlotsFull stop mid-run.
            (
                &one_elem[..],
                WalkBudget {
                    entry_count: run_len,
                    row_start_count: u32::MAX,
                    leaf_slot_count: 120,
                },
                128,
                4096,
                0,
                120,
                WalkStop::LeafSlotsFull,
            ),
            // Precedence tie: RowBudget == LeafSlotsFull == 100 -> RowBudget wins.
            (
                &one_elem[..],
                WalkBudget {
                    entry_count: run_len,
                    row_start_count: 100,
                    leaf_slot_count: 100,
                },
                128,
                4096,
                0,
                100,
                WalkStop::RowBudget,
            ),
            // Ancestor validity BufferFull (10 bytes = 80 bits).
            (
                &one_elem[..],
                WalkBudget {
                    entry_count: run_len,
                    row_start_count: u32::MAX,
                    leaf_slot_count: u32::MAX,
                },
                10,
                4096,
                0,
                80,
                WalkStop::BufferFull { index: 0 },
            ),
            // Ancestor offsets BufferFull (101 * 4 bytes = 100 slots).
            (
                &one_elem[..],
                WalkBudget {
                    entry_count: run_len,
                    row_start_count: u32::MAX,
                    leaf_slot_count: u32::MAX,
                },
                128,
                101 * 4,
                0,
                100,
                WalkStop::BufferFull { index: 1 },
            ),
            // Ancestor OffsetsLimit on long continuation run (`rep = 1, def = 3`).
            (
                &long_list[..],
                WalkBudget {
                    entry_count: run_len,
                    row_start_count: u32::MAX,
                    leaf_slot_count: u32::MAX,
                },
                128,
                4096,
                OFFSET_MAX - 95,
                95,
                WalkStop::OffsetsLimit { index: 1 },
            ),
        ];

        for (levels, budget, val_cap, off_cap, init_child, expected_entries, expected_stop) in cases
        {
            let progress =
                assert_bulk_matches_packed(&schema, levels, budget, val_cap, off_cap, init_child);
            assert_eq!(progress.entry_count, expected_entries);
            assert_eq!(progress.stop, expected_stop);
        }
    }

    #[test]
    fn bulk_repeated_runs_reject_invalid_levels() {
        let schema = Schema::new(&[true], true);
        let budget = WalkBudget {
            entry_count: 128,
            row_start_count: u32::MAX,
            leaf_slot_count: u32::MAX,
        };

        // Invalid repeated definition level (`4 > 3`) in a long (>= 64) repeated run.
        let valid_rep = encode_hybrid(&[0_u8; 128], 1, false);
        let bad_def = encode_hybrid(&[4_u8; 128], 3, false);
        let mut def_err_streams = LevelStreams {
            repetition: LevelStream {
                decoder: BitRleDecoder::new(),
                input: &valid_rep[..],
            },
            definition: LevelStream {
                decoder: ByteRleDecoder::new(3),
                input: &bad_def[..],
            },
        };
        assert_eq!(
            walk_levels(&mut def_err_streams, schema.leaf(), budget, &mut []),
            Err(RleError::ValueOutOfRange { value: 4, max: 3 })
        );

        // Invalid repeated repetition level (`2 > 1`) in a long (>= 64) repeated run.
        let bad_rep = encode_hybrid(&[2_u8; 128], 2, false);
        let valid_def = encode_hybrid(&[3_u8; 128], 2, false);
        let mut rep_err_streams = LevelStreams {
            repetition: LevelStream {
                decoder: ByteRleDecoder::new(2),
                input: &bad_rep[..],
            },
            definition: LevelStream {
                decoder: ByteRleDecoder::new(2),
                input: &valid_def[..],
            },
        };
        assert_eq!(
            walk_levels(&mut rep_err_streams, schema.leaf(), budget, &mut []),
            Err(RleError::ValueOutOfRange { value: 2, max: 1 })
        );
    }

    #[test]
    fn bulk_repeated_runs_handle_page_levels_constants_and_overflow_ancestors() {
        use super::super::levels::{PageLevels, RepetitionLevels};
        use crate::page::LevelsEncoding;

        let schema = Schema::new(&[true], true);
        let count = 1_000_u32;
        let rep_input = encode_hybrid(&vec![0_u8; count as usize], 1, false);
        let rep = RepetitionLevels::new(&rep_input, LevelsEncoding::Rle, 1, count).unwrap();
        let def = PageLevels::AllValid;

        // 10 validity ancestors (> INLINE_ANCESTOR_CURSORS == 8) to exercise both
        // BitCursor::push_repeated and the fill_bits fallback.
        let mut bitmaps = vec![vec![0_u8; 200]; 10];
        let mut leaf_bitmap = vec![0_u8; 200];
        let mut buffers: Vec<AncestorOutput<'_>> = bitmaps
            .iter_mut()
            .enumerate()
            .map(|(i, bitmap)| {
                let threshold = u8::try_from((i % 3) + 1).unwrap();
                test_validity(schema.slot(0), threshold, bitmap, SlotCounts::default())
            })
            .collect();
        let mut streams = LevelStreams {
            repetition: LevelStream {
                decoder: rep,
                input: &rep_input[..],
            },
            definition: LevelStream {
                decoder: def,
                input: &[][..],
            },
        };
        let progress = walk_levels_with(
            &mut streams,
            schema.leaf(),
            WalkBudget {
                entry_count: count,
                row_start_count: u32::MAX,
                leaf_slot_count: u32::MAX,
            },
            Some(LeafValidity {
                bitmap: &mut leaf_bitmap,
                bit_offset: 5,
            }),
            &mut buffers,
        )
        .unwrap();
        assert_eq!(progress.entry_count, count);
        assert_eq!(progress.row_start_count, count);
        assert_eq!(progress.leaf_slot_count, count);
        assert_eq!(progress.value_count, count);
        assert_eq!(progress.stop, WalkStop::EntriesExhausted);

        let expected_levels = vec![(0_u8, 3_u8); count as usize];
        assert_validity_bitmap_matches(
            &leaf_bitmap,
            5,
            &expected_levels,
            schema.leaf().slot,
            schema.definition_level_max,
            None,
        );
        for (i, buf) in buffers.iter().enumerate() {
            let counts = ancestor_counts(buf);
            assert_eq!(counts.slot_count, count);
            assert_eq!(counts.null_count, 0);
            let threshold = u8::try_from((i % 3) + 1).unwrap();
            assert_validity_bitmap_matches(
                buf.buffer,
                0,
                &expected_levels,
                schema.slot(0),
                threshold,
                Some(counts),
            );
        }
    }
}
