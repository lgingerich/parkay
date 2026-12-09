//! Paired 64-entry level blocks, mask derivation, validity/offset writers, and budget
//! cutting for repeated columns.

use super::super::levels::source::{BLOCK_ENTRY_COUNT_MAX, LevelBlock, below};
use crate::primitives::{BitCursor, compress_bits, select_bit, write_word_bits};

/// The largest offset a 32-bit Arrow offsets buffer holds.
pub(super) const OFFSET_MAX: u32 = i32::MAX.cast_unsigned();

/// The levels that open a slot at one depth: an entry opens one when its repetition level
/// is `<= depth` and its definition level is `>= definition_level` (`D_depth`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in super::super) struct SlotLevel {
    /// Repeated nodes on the path down to the slot's node: 0 for rows.
    pub(in super::super) depth: u8,
    /// `D_depth`: the definition level of the depth's repeated node, 0 for rows.
    pub(in super::super) definition_level: u8,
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
/// at that entry, from bit `counts.slot_count`, streaming through a persistent
/// [`BitCursor`] when provided or writing directly otherwise; returns the counts with the
/// slots and nulls added.
///
/// `bitmap` must hold `counts.slot_count + masks.slots.count_ones()` bits.
#[inline]
pub(super) fn append_validity(
    cursor: Option<&mut BitCursor>,
    bitmap: &mut [u8],
    counts: SlotCounts,
    masks: ValidityMasks,
) -> SlotCounts {
    let slot_count = masks.slots.count_ones();
    if slot_count == 0 {
        return counts;
    }
    let bits = pack_validity_bits(masks);
    match cursor {
        Some(cursor) => cursor.push_word(bitmap, bits, slot_count),
        None => write_word_bits(bitmap, counts.slot_count as usize, bits, slot_count),
    }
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

/// Fills `count` 32-bit little-endian offsets starting at `slot_offset` with the constant
/// `value` (empty or null list runs).
#[inline]
pub(super) fn fill_constant_offsets(offsets: &mut [u8], slot_offset: u32, count: u32, value: u32) {
    debug_assert!(value <= OFFSET_MAX);
    let start = slot_offset as usize;
    let dst = &mut offsets[start * 4..(start + count as usize) * 4];
    let bytes = value.to_le_bytes();
    for chunk in dst.as_chunks_mut::<4>().0 {
        *chunk = bytes;
    }
}

/// Fills `count` 32-bit little-endian offsets starting at `slot_offset` with the 1-to-1
/// ramp `base, base + 1, ..., base + count - 1`.
#[inline]
pub(super) fn fill_ramp_offsets(offsets: &mut [u8], slot_offset: u32, count: u32, base: u32) {
    debug_assert!(base + count <= OFFSET_MAX);
    let start = slot_offset as usize;
    let dst = &mut offsets[start * 4..(start + count as usize) * 4];
    for (index, chunk) in dst.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        *chunk = (base + index as u32).to_le_bytes();
    }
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
    if child_count == 0 {
        // Every parent in this block has zero children (null/empty list runs): fill with
        // the constant current `child_count` without per-bit popcounts.
        fill_constant_offsets(offsets, counts.slot_count, parent_count, counts.child_count);
        return SlotCounts {
            slot_count: counts.slot_count + parent_count,
            ..counts
        };
    }
    if masks.parents == masks.children {
        // Every parent has exactly one child (1-to-1 lists): emit the ramp
        // `base, base + 1, ...` without serial isolate/popcount loops.
        fill_ramp_offsets(offsets, counts.slot_count, parent_count, counts.child_count);
        return SlotCounts {
            slot_count: counts.slot_count + parent_count,
            child_count: counts.child_count + child_count,
            ..counts
        };
    }
    let start = counts.slot_count as usize;
    let dst = &mut offsets[start * 4..(start + parent_count as usize) * 4];
    let dst_chunks = dst.as_chunks_mut::<4>().0;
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

/// Why a repeated level walk stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in super::super) enum WalkStop {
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
/// [`super::WalkBudget::leaf_slot_count`].
pub(super) struct LeafValidity<'a> {
    pub(super) bitmap: &'a mut [u8],
    pub(super) bit_offset: u32,
}

impl LeafValidity<'_> {
    #[inline]
    pub(super) fn append_with_cursor(&mut self, cursor: &mut BitCursor, slots: u64, valid: u64) {
        let counts = SlotCounts {
            slot_count: self.bit_offset,
            null_count: 0,
            child_count: 0,
        };
        self.bit_offset = append_validity(
            Some(cursor),
            self.bitmap,
            counts,
            ValidityMasks { slots, valid },
        )
        .slot_count;
    }
}
