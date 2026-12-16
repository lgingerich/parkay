//! Paired 64-entry level blocks, mask derivation, validity/offset writers, and budget
//! cutting for repeated columns.

use super::super::levels::source::{BLOCK_ENTRY_COUNT_MAX, ByteMaskCache, LevelBlock, below};
use super::super::output::AncestorState;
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

/// The repetition and definition levels of the same entries, with a per-block cache for
/// byte-form definition threshold masks.
#[derive(Debug, Clone, Default)]
pub(super) struct LevelBlocks {
    pub(super) repetition: LevelBlock,
    pub(super) definition: LevelBlock,
    def_cache: ByteMaskCache,
}

impl LevelBlocks {
    /// Resets the definition-level threshold mask cache after refilling `definition`.
    #[inline]
    pub(super) fn reset_cache(&mut self) {
        self.def_cache.reset();
    }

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

    /// The entries with definition level `>= threshold`, caching byte-block masks.
    #[inline(always)]
    pub(super) fn def_ge(&mut self, threshold: u8) -> u64 {
        self.definition
            .ge_mask_cached(threshold, &mut self.def_cache)
    }

    /// The entries that open a slot at `slot`, caching definition byte-block masks.
    #[inline]
    pub(super) fn slots(&mut self, slot: SlotLevel) -> u64 {
        self.starts(slot.depth) & self.def_ge(slot.definition_level)
    }
}

/// One block's masks for a validity bitmap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ValidityMasks {
    /// The entries that open a slot at the bitmap's depth.
    pub(super) slots: u64,
    /// The entries valid for the bitmap's node: definition level `>=` its threshold.
    pub(super) valid: u64,
}

/// Packs the validity bits at the set positions of `slots` into the low `slot_count` bits
/// of a `u64` (higher bits are zero).
#[inline]
fn pack_validity_bits(valid_slots: u64, slots: u64, slot_count: u32) -> u64 {
    debug_assert_ne!(slots, 0);
    debug_assert_eq!(slots.count_ones(), slot_count);
    debug_assert_eq!(valid_slots & !slots, 0);
    // Slots that run from entry 0 with no gap (every block in which every entry opens a
    // slot at this depth, cut short or not) need no packing: the bits go in as they are.
    if slots & slots.wrapping_add(1) == 0 {
        return valid_slots;
    }
    // Sparse gaps below the highest set slot: stripping each gap is cheaper than the
    // full 84-op `compress_bits`.
    let mut gaps = !slots & (!0_u64 >> slots.leading_zeros());
    if gaps.count_ones() <= 6 {
        let mut valid = valid_slots;
        // Bounded: at most 6 set bits in `gaps`.
        while gaps != 0 {
            let gap_bit = gaps.isolate_lowest_one();
            let low_mask = gap_bit - 1;
            valid = (valid & low_mask) | ((valid >> 1) & !low_mask);
            gaps = (gaps ^ gap_bit) >> 1;
        }
        return valid;
    }
    // Sparse nulls: start with all `slot_count` bits set and clear each null's packed
    // position.
    let mut nulls = slots & !valid_slots;
    if nulls.count_ones() <= 3 {
        let mut packed = below(slot_count);
        // Bounded: at most 3 set bits in `nulls`.
        while nulls != 0 {
            let null_bit = nulls.isolate_lowest_one();
            let packed_index = (slots & (null_bit - 1)).count_ones();
            packed &= !(1_u64 << packed_index);
            nulls ^= null_bit;
        }
        return packed;
    }
    compress_bits(valid_slots, slots)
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
    counts: AncestorState,
    masks: ValidityMasks,
) -> AncestorState {
    let slot_count = masks.slots.count_ones();
    if slot_count == 0 {
        return counts;
    }
    let valid_slots = masks.valid & masks.slots;
    let (bits, null_count) = if valid_slots == masks.slots {
        (below(slot_count), 0)
    } else if valid_slots == 0 {
        (0, slot_count)
    } else {
        let packed = pack_validity_bits(valid_slots, masks.slots, slot_count);
        (packed, slot_count - packed.count_ones())
    };
    match cursor {
        Some(cursor) => cursor.push_word(bitmap, bits, slot_count),
        None => write_word_bits(bitmap, counts.slot_count as usize, bits, slot_count),
    }
    AncestorState {
        slot_count: counts.slot_count + slot_count,
        null_count: counts.null_count + null_count,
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

/// Encodes `offset` as a `W`-byte (`4` or `8`) little-endian integer.
#[inline(always)]
fn encode_offset<const W: usize>(offset: u32) -> [u8; W] {
    debug_assert!(offset <= OFFSET_MAX);
    let mut bytes = [0_u8; W];
    if W == 4 {
        bytes.copy_from_slice(&offset.to_le_bytes());
    } else {
        debug_assert_eq!(W, 8);
        bytes.copy_from_slice(&u64::from(offset).to_le_bytes());
    }
    bytes
}

#[inline]
fn write_offset<const W: usize>(offsets: &mut [u8], index: usize, offset: u32) {
    offsets[index * W..index * W + W].copy_from_slice(&encode_offset::<W>(offset));
}

/// Fills `count` `W`-byte (`4` or `8`) little-endian offsets starting at `slot_offset`
/// with the constant `value` (empty or null list runs).
#[inline(never)]
pub(super) fn fill_constant_offsets<const W: usize>(
    offsets: &mut [u8],
    slot_offset: u32,
    count: u32,
    value: u32,
) {
    debug_assert!(value <= OFFSET_MAX);
    let start = slot_offset as usize;
    let dst = &mut offsets[start * W..(start + count as usize) * W];
    let bytes = encode_offset::<W>(value);
    for chunk in dst.as_chunks_mut::<W>().0 {
        *chunk = bytes;
    }
}

/// Fills `count` `W`-byte (`4` or `8`) little-endian offsets starting at `slot_offset`
/// with the 1-to-1 ramp `base, base + 1, ..., base + count - 1`.
#[inline(never)]
pub(super) fn fill_ramp_offsets<const W: usize>(
    offsets: &mut [u8],
    slot_offset: u32,
    count: u32,
    base: u32,
) {
    debug_assert!(base + count <= OFFSET_MAX);
    let start = slot_offset as usize;
    let dst = &mut offsets[start * W..(start + count as usize) * W];
    for (index, chunk) in dst.as_chunks_mut::<W>().0.iter_mut().enumerate() {
        *chunk = encode_offset::<W>(base + index as u32);
    }
}

/// Appends a `W`-byte (`4` or `8`) offset to `offsets` for each set bit `p` of
/// `masks.parents`, the child slots before it (`counts.child_count` plus the children of
/// the block below `p`), from offset `counts.slot_count`; returns the counts with the
/// parents and children added.
///
/// One store a list, nothing a value: a block inside one long list writes nothing. The
/// offset after the last parent is the returned `child_count`, written by
/// [`write_trailing_offset`]. `offsets` must hold `counts.slot_count +
/// masks.parents.count_ones()` offsets, and the children must keep `child_count` at most
/// [`OFFSET_MAX`].
#[inline]
pub(super) fn append_offsets<const W: usize>(
    offsets: &mut [u8],
    counts: AncestorState,
    masks: OffsetMasks,
) -> AncestorState {
    debug_assert!(
        counts.slot_count > 0
            || (masks.children & masks.parents.isolate_lowest_one().wrapping_sub(1)) == 0,
        "orphan child before any parent slot"
    );
    let parent_count = masks.parents.count_ones();
    let child_count = masks.children.count_ones();
    if parent_count == 0 {
        return AncestorState {
            child_count: counts.child_count + child_count,
            ..counts
        };
    }
    if child_count == 0 {
        // Every parent in this block has zero children (null/empty list runs): fill with
        // the constant current `child_count` without per-bit popcounts.
        fill_constant_offsets::<W>(offsets, counts.slot_count, parent_count, counts.child_count);
        return AncestorState {
            slot_count: counts.slot_count + parent_count,
            ..counts
        };
    }
    if masks.parents == masks.children {
        // Every parent has exactly one child (1-to-1 lists): emit the ramp
        // `base, base + 1, ...` without serial isolate/popcount loops.
        fill_ramp_offsets::<W>(offsets, counts.slot_count, parent_count, counts.child_count);
        return AncestorState {
            slot_count: counts.slot_count + parent_count,
            child_count: counts.child_count + child_count,
            ..counts
        };
    }
    let start = counts.slot_count as usize;
    let dst = &mut offsets[start * W..(start + parent_count as usize) * W];
    let dst_chunks = dst.as_chunks_mut::<W>().0;
    let mut parents_left = masks.parents;
    // `parent_count > 0` guarantees `masks.parents != 0`, so `leading_zeros() <= 63`.
    let before_last_parent = (!0_u64 >> masks.parents.leading_zeros()) >> 1;
    let non_children_before = before_last_parent & !masks.children;
    if non_children_before == 0 {
        // Bounded: `dst_chunks.len() == parent_count`, each pass clears one of at most 64
        // set bits.
        for chunk in dst_chunks {
            let offset = counts.child_count + parents_left.trailing_zeros();
            *chunk = encode_offset::<W>(offset);
            parents_left &= parents_left - 1;
        }
    } else if (non_children_before & !masks.parents) == 0 {
        // Every non-child entry below the last parent is itself a parent (always true
        // for `R = 1` lists): track how many visited parents were non-children instead
        // of popcounting `masks.children` per parent.
        let mut non_children_seen = 0_u32;
        // Bounded: `dst_chunks.len() == parent_count`, each pass clears one of at most 64
        // set bits.
        for chunk in dst_chunks {
            let parent_index = parents_left.trailing_zeros();
            let offset = counts.child_count + (parent_index - non_children_seen);
            *chunk = encode_offset::<W>(offset);
            non_children_seen += ((!masks.children >> parent_index) & 1) as u32;
            parents_left &= parents_left - 1;
        }
    } else {
        // Bounded: `dst_chunks.len() == parent_count`, each pass clears one of at most 64
        // set bits.
        for chunk in dst_chunks {
            let low_bit = parents_left.isolate_lowest_one();
            let children_before = (masks.children & (low_bit - 1)).count_ones();
            let offset = counts.child_count + children_before;
            *chunk = encode_offset::<W>(offset);
            parents_left ^= low_bit;
        }
    }
    debug_assert_eq!(parents_left, 0);
    AncestorState {
        slot_count: counts.slot_count + parent_count,
        child_count: counts.child_count + child_count,
        ..counts
    }
}

/// Writes the `W`-byte (`4` or `8`) offset after the last parent slot of `counts`: the
/// child slots so far. `offsets` must hold `counts.slot_count + 1` offsets.
#[inline]
pub(super) fn write_trailing_offset<const W: usize>(offsets: &mut [u8], counts: AncestorState) {
    write_offset::<W>(offsets, counts.slot_count as usize, counts.child_count);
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
        let counts = AncestorState {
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
