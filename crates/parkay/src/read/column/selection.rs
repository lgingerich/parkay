//! Caller-owned row-selection bitmasks and per-page decoding strategy selection.
//!
//! [`RowSelection`] and [`RowSelectionMut`] borrow LSB-first bitmasks (`1` = selected,
//! `0` = skipped) without copying or allocating. Sub-selections created via
//! [`RowSelection::slice`] share the underlying slice with an adjusted bit offset.

use crate::errors::ReadError;
use crate::primitives::{
    Bits, BitsMut, SelectionStats, and_bits_in_place, any_bit_set, clear_first_n_ones,
    count_ones_bits, fill_bits_preserving, keep_first_n_ones, next_bit_run, not_bits_in_place,
    or_bits_in_place, selection_stats,
};

/// Average selected run length (`selected_count / run_count`) below which fragmented
/// selections at moderate density prefer decoding densely and compacting over restarting
/// the decoder for every run.
const COMPACT_AVG_RUN_MAX: u32 = 16;

/// Average selected run length (`selected_count / run_count`) at or below which very
/// fragmented selections at low-to-moderate density (`>= 3.125%`, i.e., `1/32`) still
/// prefer `DecodeThenCompact` over restarting the decoder for every tiny run.
const COMPACT_FRAGMENTED_AVG_RUN_MAX: u32 = 4;

/// Minimum number of runs at high density (`>= 50%` selected) for `DecodeThenCompact` to
/// beat `SkipRuns`. Fewer runs mean long contiguous spans where skipping unselected gaps
/// avoids decoding unused values with negligible transition overhead.
const COMPACT_HIGH_DENSITY_RUNS_MIN: u32 = 8;

/// Borrowed LSB-first row-selection bitmask covering `row_count` rows.
///
/// Bit `i` (at index `bit_offset + i` in `bytes`) is `1` when row `i` is selected and
/// `0` when skipped. Sub-selections created by [`Self::slice`] share the same backing
/// slice with an adjusted bit offset, without copying or allocating.
#[derive(Debug, Clone, Copy)]
pub struct RowSelection<'a> {
    bytes: &'a [u8],
    bit_offset: u32,
    row_count: u32,
}

impl<'a> RowSelection<'a> {
    /// Wraps `bytes` as an LSB-first selection bitmask over `row_count` rows starting at
    /// bit 0.
    ///
    /// # Errors
    ///
    /// Returns [`ReadError::SelectionTooSmall`] if `bytes.len() < row_count.div_ceil(8)`.
    pub fn new(bytes: &'a [u8], row_count: u32) -> Result<Self, ReadError> {
        let needed = u64::from(row_count).div_ceil(8);
        let found = bytes.len() as u64;
        if found < needed {
            return Err(ReadError::SelectionTooSmall { needed, found });
        }
        Ok(Self {
            bytes,
            bit_offset: 0,
            row_count,
        })
    }

    /// Returns a sub-selection covering `row_count` rows starting at `offset` within this
    /// selection, or `None` if `offset + row_count > self.row_count()`.
    #[must_use]
    pub const fn slice(&self, offset: u32, row_count: u32) -> Option<Self> {
        let Some(end) = offset.checked_add(row_count) else {
            return None;
        };
        if end > self.row_count {
            return None;
        }
        let Some(bit_offset) = self.bit_offset.checked_add(offset) else {
            return None;
        };
        Some(Self {
            bytes: self.bytes,
            bit_offset,
            row_count,
        })
    }

    /// Total number of rows covered by this selection (selected and skipped).
    #[must_use]
    pub const fn row_count(&self) -> u32 {
        self.row_count
    }

    /// Starting bit index of row 0 inside [`Self::bytes`].
    #[must_use]
    pub const fn bit_offset(&self) -> u32 {
        self.bit_offset
    }

    /// The underlying LSB-first bitmask bytes.
    #[must_use]
    pub const fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Number of selected (`1`) rows in this selection.
    #[must_use]
    pub fn selected_count(&self) -> u32 {
        count_ones_bits(
            self.bytes,
            self.bit_offset as usize,
            self.row_count as usize,
        )
    }

    /// Whether this selection covers zero rows (`row_count() == 0`).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.row_count == 0
    }

    /// Returns whether at least one row in this selection is selected (`1`).
    ///
    /// Returns `false` when `row_count() == 0`.
    #[must_use]
    pub fn any_selected(&self) -> bool {
        any_bit_set(self.bytes, self.bit_offset, self.row_count)
    }

    /// Returns whether every row in this selection is selected (`1`).
    ///
    /// Returns `true` when `row_count() == 0`.
    #[must_use]
    pub fn all_selected(&self) -> bool {
        self.selected_count() == self.row_count
    }

    /// Returns a read-only Layer 1 [`Bits`] view of this selection.
    #[cfg(feature = "frse")]
    #[inline]
    pub(super) const fn bits(&self) -> Bits<'_> {
        Bits {
            bytes: self.bytes,
            bit_offset: self.bit_offset as usize,
        }
    }

    /// Returns whether at least one row in `offset..offset + count` is selected (`1`).
    #[must_use]
    pub(super) fn any_selected_in(&self, offset: u32, count: u32) -> bool {
        debug_assert!(u64::from(offset) + u64::from(count) <= u64::from(self.row_count));
        any_bit_set(self.bytes, self.bit_offset + offset, count)
    }

    /// Counts selected rows and contiguous selected runs in `offset..offset + count`.
    pub(super) fn stats(&self, offset: u32, count: u32) -> SelectionStats {
        debug_assert!(u64::from(offset) + u64::from(count) <= u64::from(self.row_count));
        selection_stats(self.bytes, self.bit_offset + offset, count)
    }

    /// Returns `(is_selected, run_len)` for the maximal contiguous run starting at
    /// `offset` within `count` rows.
    #[inline]
    pub(super) fn next_run(&self, offset: u32, count: u32) -> (bool, u32) {
        debug_assert!(u64::from(offset) + u64::from(count) <= u64::from(self.row_count));
        next_bit_run(self.bytes, self.bit_offset + offset, count)
    }
}

/// Caller-owned mutable LSB-first row-selection bitmask covering `row_count` rows.
///
/// Used as the output buffer for predicate evaluation and for combining multiple column
/// predicates in place via [`Self::and_in_place`].
#[derive(Debug)]
pub struct RowSelectionMut<'a> {
    bytes: &'a mut [u8],
    bit_offset: u32,
    row_count: u32,
}

impl<'a> RowSelectionMut<'a> {
    /// Wraps `bytes` as a mutable LSB-first selection bitmask over `row_count` rows
    /// starting at bit 0.
    ///
    /// # Errors
    ///
    /// Returns [`ReadError::SelectionTooSmall`] if `bytes.len() < row_count.div_ceil(8)`.
    pub fn new(bytes: &'a mut [u8], row_count: u32) -> Result<Self, ReadError> {
        let needed = u64::from(row_count).div_ceil(8);
        let found = bytes.len() as u64;
        if found < needed {
            return Err(ReadError::SelectionTooSmall { needed, found });
        }
        Ok(Self {
            bytes,
            bit_offset: 0,
            row_count,
        })
    }

    /// Borrows this mutable selection as a read-only [`RowSelection`].
    #[must_use]
    pub const fn as_ref(&self) -> RowSelection<'_> {
        RowSelection {
            bytes: self.bytes,
            bit_offset: self.bit_offset,
            row_count: self.row_count,
        }
    }

    /// Returns a mutable sub-selection covering `row_count` rows starting at `offset`
    /// within this selection, or `None` if `offset + row_count > self.row_count()`.
    #[must_use]
    pub fn slice_mut(&mut self, offset: u32, row_count: u32) -> Option<RowSelectionMut<'_>> {
        let end = offset.checked_add(row_count)?;
        if end > self.row_count {
            return None;
        }
        let bit_offset = self.bit_offset.checked_add(offset)?;
        Some(RowSelectionMut {
            bytes: self.bytes,
            bit_offset,
            row_count,
        })
    }

    /// Total number of rows covered by this selection (selected and skipped).
    #[must_use]
    pub const fn row_count(&self) -> u32 {
        self.row_count
    }

    /// Starting bit index of row 0 inside the underlying byte buffer.
    #[must_use]
    pub const fn bit_offset(&self) -> u32 {
        self.bit_offset
    }

    /// Whether this selection covers zero rows (`row_count() == 0`).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.row_count == 0
    }

    /// Number of selected (`1`) rows in this selection.
    #[must_use]
    pub fn selected_count(&self) -> u32 {
        self.as_ref().selected_count()
    }

    /// Returns whether at least one row in this selection is selected (`1`).
    ///
    /// Returns `false` when `row_count() == 0`.
    #[must_use]
    pub fn any_selected(&self) -> bool {
        self.as_ref().any_selected()
    }

    /// Returns whether every row in this selection is selected (`1`).
    ///
    /// Returns `true` when `row_count() == 0`.
    #[must_use]
    pub fn all_selected(&self) -> bool {
        self.as_ref().all_selected()
    }

    /// Sets all `row_count` bits in this selection to `1` (`selected = true`) or `0`
    /// (`selected = false`), preserving any bits outside
    /// `[bit_offset, bit_offset + row_count)`.
    pub fn fill(&mut self, selected: bool) {
        fill_bits_preserving(
            BitsMut {
                bytes: self.bytes,
                bit_offset: self.bit_offset as usize,
            },
            self.row_count,
            selected,
        );
    }

    /// Combines `other` into `self` with a bitwise AND over all `row_count` rows,
    /// leaving any bits outside `[bit_offset, bit_offset + row_count)` untouched.
    ///
    /// # Errors
    ///
    /// Returns [`ReadError::SelectionLengthMismatch`] if
    /// `self.row_count() != other.row_count()`.
    pub fn and_in_place(&mut self, other: RowSelection<'_>) -> Result<(), ReadError> {
        if self.row_count != other.row_count {
            return Err(ReadError::SelectionLengthMismatch {
                left: self.row_count,
                right: other.row_count,
            });
        }
        and_bits_in_place(
            BitsMut {
                bytes: self.bytes,
                bit_offset: self.bit_offset as usize,
            },
            Bits {
                bytes: other.bytes,
                bit_offset: other.bit_offset as usize,
            },
            self.row_count,
        );
        Ok(())
    }

    /// Combines `other` into `self` with a bitwise OR over all `row_count` rows,
    /// leaving any bits outside `[bit_offset, bit_offset + row_count)` untouched.
    ///
    /// # Errors
    ///
    /// Returns [`ReadError::SelectionLengthMismatch`] if
    /// `self.row_count() != other.row_count()`.
    pub fn or_in_place(&mut self, other: RowSelection<'_>) -> Result<(), ReadError> {
        if self.row_count != other.row_count {
            return Err(ReadError::SelectionLengthMismatch {
                left: self.row_count,
                right: other.row_count,
            });
        }
        or_bits_in_place(
            BitsMut {
                bytes: self.bytes,
                bit_offset: self.bit_offset as usize,
            },
            Bits {
                bytes: other.bytes,
                bit_offset: other.bit_offset as usize,
            },
            self.row_count,
        );
        Ok(())
    }

    /// Bitwise-inverts all `row_count` bits in this selection, leaving any bits outside
    /// `[bit_offset, bit_offset + row_count)` untouched.
    pub fn not_in_place(&mut self) {
        not_bits_in_place(
            BitsMut {
                bytes: self.bytes,
                bit_offset: self.bit_offset as usize,
            },
            self.row_count,
        );
    }

    /// Clears up to the first `skip` selected (`1`) rows in this selection to `0`
    /// (SQL `OFFSET` pushdown), leaving any bits outside
    /// `[bit_offset, bit_offset + row_count)` untouched.
    pub fn skip_selected(&mut self, skip: u32) {
        clear_first_n_ones(
            BitsMut {
                bytes: self.bytes,
                bit_offset: self.bit_offset as usize,
            },
            self.row_count,
            skip,
        );
    }

    /// Keeps at most the first `max_selected` selected (`1`) rows in this selection and
    /// clears all remaining rows to `0` (SQL `LIMIT` pushdown), leaving any bits outside
    /// `[bit_offset, bit_offset + row_count)` untouched.
    pub fn limit_selected(&mut self, max_selected: u32) {
        keep_first_n_ones(
            BitsMut {
                bytes: self.bytes,
                bit_offset: self.bit_offset as usize,
            },
            self.row_count,
            max_selected,
        );
    }

    /// Returns a read-only Layer 1 [`Bits`] view of this selection.
    #[inline]
    pub(super) const fn bits(&self) -> Bits<'_> {
        Bits {
            bytes: self.bytes,
            bit_offset: self.bit_offset as usize,
        }
    }

    /// Returns a mutable Layer 1 [`BitsMut`] view of this selection.
    #[inline]
    pub(super) const fn bits_mut(&mut self) -> BitsMut<'_> {
        BitsMut {
            bytes: self.bytes,
            bit_offset: self.bit_offset as usize,
        }
    }

    /// Returns whether at least one row in `offset..offset + count` is selected (`1`).
    #[must_use]
    pub(super) fn any_selected_in(&self, offset: u32, count: u32) -> bool {
        debug_assert!(u64::from(offset) + u64::from(count) <= u64::from(self.row_count));
        any_bit_set(self.bytes, self.bit_offset + offset, count)
    }

    /// Counts selected (`1`) rows in `offset..offset + count`.
    pub(super) fn count_ones_range(&self, offset: u32, count: u32) -> u32 {
        debug_assert!(u64::from(offset) + u64::from(count) <= u64::from(self.row_count));
        count_ones_bits(
            self.bytes,
            (self.bit_offset + offset) as usize,
            count as usize,
        )
    }

    /// Fills `offset..offset + count` with `selected`, preserving all bits outside that
    /// range.
    pub(super) fn fill_range(&mut self, offset: u32, count: u32, selected: bool) {
        debug_assert!(u64::from(offset) + u64::from(count) <= u64::from(self.row_count));
        fill_bits_preserving(
            BitsMut {
                bytes: self.bytes,
                bit_offset: (self.bit_offset + offset) as usize,
            },
            count,
            selected,
        );
    }

    /// Bitwise-ANDs `rhs[rhs_offset..rhs_offset + count]` into `offset..offset + count`,
    /// preserving all bits outside that range.
    pub(super) fn and_range(&mut self, offset: u32, rhs: &[u8], rhs_offset: u32, count: u32) {
        debug_assert!(u64::from(offset) + u64::from(count) <= u64::from(self.row_count));
        and_bits_in_place(
            BitsMut {
                bytes: self.bytes,
                bit_offset: (self.bit_offset + offset) as usize,
            },
            Bits {
                bytes: rhs,
                bit_offset: rhs_offset as usize,
            },
            count,
        );
    }
}

/// Per-page decoding strategy chosen from a page's [`SelectionStats`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PageStrategy {
    /// No rows in the page are selected; skip the page without decompressing or decoding.
    SkipAll,
    /// Every row in the page is selected; run the existing dense decode path unchanged.
    ReadAll,
    /// Advance through alternating skipped and selected runs directly in the decoder.
    SkipRuns,
    /// Decode the page densely and compact selected rows out afterward.
    DecodeThenCompact,
}

/// Chooses the decoding strategy for a page of `page_row_count` rows from its
/// [`SelectionStats`] and whether the page's column/encoding supports dense decode +
/// compaction.
///
/// - `selected_count == 0` -> [`PageStrategy::SkipAll`].
/// - `selected_count == page_row_count` -> [`PageStrategy::ReadAll`].
/// - `!supports_compact` -> [`PageStrategy::SkipRuns`].
/// - Otherwise:
///   - When fragmented (`selected_count / run_count < 16`) at moderate-or-higher density
///     (`>= 12.5%` selected), [`PageStrategy::DecodeThenCompact`] avoids per-run decoder
///     restarts without wasting work on near-empty pages.
///   - When dense (`>= 50%` selected) with at least 8 runs, [`PageStrategy::DecodeThenCompact`]
///     beats repeated skipping.
///   - Otherwise (sparse pages or long contiguous runs), [`PageStrategy::SkipRuns`]
///     skips unselected runs directly.
#[must_use]
pub(super) fn choose_page_strategy(
    stats: SelectionStats,
    page_row_count: u32,
    supports_compact: bool,
) -> PageStrategy {
    if stats.selected_count == 0 {
        return PageStrategy::SkipAll;
    }
    if stats.selected_count >= page_row_count {
        return PageStrategy::ReadAll;
    }
    if !supports_compact {
        return PageStrategy::SkipRuns;
    }

    let selected = u64::from(stats.selected_count);
    let total = u64::from(page_row_count);
    let high_density = selected * 2 >= total;
    let moderate_density = selected * 8 >= total;
    let avg_run = stats
        .selected_count
        .checked_div(stats.run_count)
        .unwrap_or(u32::MAX);
    let short_runs = avg_run < COMPACT_AVG_RUN_MAX;
    let fragmented_low_density =
        selected * 32 >= total && avg_run <= COMPACT_FRAGMENTED_AVG_RUN_MAX;

    if (moderate_density && short_runs)
        || fragmented_low_density
        || (high_density && stats.run_count >= COMPACT_HIGH_DENSITY_RUNS_MIN)
    {
        PageStrategy::DecodeThenCompact
    } else {
        PageStrategy::SkipRuns
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_selection_validates_length_and_slices_without_copying() {
        assert_eq!(
            RowSelection::new(&[0_u8; 1], 9).unwrap_err(),
            ReadError::SelectionTooSmall {
                needed: 2,
                found: 1,
            }
        );

        let empty = RowSelection::new(&[], 0).unwrap();
        assert!(empty.is_empty());
        assert_eq!(empty.row_count(), 0);
        assert_eq!(empty.selected_count(), 0);
        assert_eq!(empty.slice(0, 0).unwrap().row_count(), 0);
        assert!(empty.slice(0, 1).is_none());

        // Bits: 0b1101_0011, 0b0000_0101 -> selected at 0,1,4,6,7,8,10 (7 bits in 12 rows).
        let bytes = [0b1101_0011_u8, 0b1111_0101_u8];
        let selection = RowSelection::new(&bytes, 12).unwrap();
        assert!(!selection.is_empty());
        assert_eq!(selection.row_count(), 12);
        assert_eq!(selection.bit_offset(), 0);
        assert_eq!(selection.bytes(), &bytes);
        assert_eq!(selection.selected_count(), 7);
        assert_eq!(
            selection.stats(0, 12),
            SelectionStats {
                selected_count: 7,
                run_count: 4,
            }
        );
        assert_eq!(selection.next_run(0, 12), (true, 2));
        assert_eq!(selection.next_run(2, 10), (false, 2));

        // Unaligned sub-slice over rows 5..11 (bits: 0,1,1,1,0,1 -> 4 selected, 2 runs).
        let sub = selection.slice(5, 6).unwrap();
        assert_eq!(sub.bit_offset(), 5);
        assert_eq!(sub.row_count(), 6);
        assert_eq!(sub.selected_count(), 4);
        assert_eq!(
            sub.stats(0, 6),
            SelectionStats {
                selected_count: 4,
                run_count: 2,
            }
        );
        assert_eq!(sub.next_run(0, 6), (false, 1));
        assert_eq!(sub.next_run(1, 5), (true, 3));

        // Out-of-bounds and overflowing slices return None.
        assert!(selection.slice(12, 1).is_none());
        assert!(selection.slice(u32::MAX, 1).is_none());
    }

    #[test]
    fn row_selection_mut_combines_in_place_and_validates_lengths() {
        let mut small = [0_u8; 1];
        assert_eq!(
            RowSelectionMut::new(&mut small, 9).unwrap_err(),
            ReadError::SelectionTooSmall {
                needed: 2,
                found: 1,
            }
        );

        let mut dst_bytes = [0b1111_0011_u8, 0b1010_1101_u8];
        let other_bytes = [0b0101_1110_u8, 0b0000_0111_u8];
        let mut dst = RowSelectionMut::new(&mut dst_bytes, 12).unwrap();
        let wrong_len = RowSelection::new(&other_bytes, 11).unwrap();
        assert_eq!(
            dst.and_in_place(wrong_len),
            Err(ReadError::SelectionLengthMismatch {
                left: 12,
                right: 11,
            })
        );

        let other = RowSelection::new(&other_bytes, 12).unwrap();
        dst.and_in_place(other).unwrap();
        assert_eq!(dst.row_count(), 12);
        assert_eq!(dst.bit_offset(), 0);
        assert!(!dst.is_empty());
        // Low 12 bits are ANDed: byte 0 = 0b0101_0010 (3 ones), low 4 of byte 1 = 0b0101 (2 ones).
        assert_eq!(dst.selected_count(), 5);
        // High 4 bits of byte 1 (outside row_count = 12) remain untouched (0b1010).
        assert_eq!(dst_bytes, [0b0101_0010_u8, 0b1010_0101_u8]);

        // `fill` preserves bits outside `[bit_offset, bit_offset + row_count)`.
        let mut fill_bytes = [0b1010_0101_u8, 0b1100_0011_u8];
        let mut sel = RowSelectionMut::new(&mut fill_bytes, 12).unwrap();
        sel.fill(true);
        assert_eq!(sel.selected_count(), 12);
        assert_eq!(sel.as_ref().bytes(), &[0xFF_u8, 0b1100_1111_u8]);

        // Unaligned `slice_mut` + `fill(false)` preserves bits before and after the slice.
        {
            let mut sub = sel.slice_mut(3, 6).unwrap();
            sub.fill(false);
            assert_eq!(sub.selected_count(), 0);
        }
        // Bits 0..3 stay 1, bits 3..9 become 0, bits 9..12 stay 1, high 4 bits stay 0b1100.
        assert_eq!(fill_bytes, [0b0000_0111_u8, 0b1100_1110_u8]);
    }

    #[test]
    fn choose_page_strategy_covers_all_regimes() {
        let page = 1_000_u32;
        let stats = |selected_count, run_count| SelectionStats {
            selected_count,
            run_count,
        };

        // Empty and full pages always take SkipAll / ReadAll regardless of supports_compact.
        for supports_compact in [false, true] {
            assert_eq!(
                choose_page_strategy(stats(0, 0), page, supports_compact),
                PageStrategy::SkipAll
            );
            assert_eq!(
                choose_page_strategy(stats(page, 1), page, supports_compact),
                PageStrategy::ReadAll
            );
        }

        // Unsupported compaction always uses SkipRuns for partial pages.
        assert_eq!(
            choose_page_strategy(stats(500, 500), page, false),
            PageStrategy::SkipRuns
        );

        // Fragmented at moderate/high density -> DecodeThenCompact.
        assert_eq!(
            choose_page_strategy(stats(200, 200), page, true),
            PageStrategy::DecodeThenCompact
        );

        // High density (>= 50%) with many runs even when avg run >= 16 -> DecodeThenCompact.
        assert_eq!(
            choose_page_strategy(stats(600, 20), page, true),
            PageStrategy::DecodeThenCompact
        );

        // High density in a single contiguous run -> SkipRuns (one skip, no compaction copy).
        assert_eq!(
            choose_page_strategy(stats(600, 1), page, true),
            PageStrategy::SkipRuns
        );

        // Very fragmented at 5% density (avg run ~1) -> DecodeThenCompact.
        assert_eq!(
            choose_page_strategy(stats(50, 48), page, true),
            PageStrategy::DecodeThenCompact
        );

        // Very sparse page even with short runs -> SkipRuns (avoid decoding 99% unused rows).
        assert_eq!(
            choose_page_strategy(stats(10, 10), page, true),
            PageStrategy::SkipRuns
        );

        // Moderate density with long runs -> SkipRuns.
        assert_eq!(
            choose_page_strategy(stats(200, 2), page, true),
            PageStrategy::SkipRuns
        );
    }

    #[test]
    fn row_selection_algebra_queries_and_mutations() {
        // Empty selection: any_selected is false, all_selected is true.
        let empty = RowSelection::new(&[], 0).unwrap();
        assert!(!empty.any_selected());
        assert!(empty.all_selected());

        let mut empty_buf = [];
        let mut empty_mut = RowSelectionMut::new(&mut empty_buf, 0).unwrap();
        assert!(!empty_mut.any_selected());
        assert!(empty_mut.all_selected());
        empty_mut.not_in_place();
        empty_mut.skip_selected(5);
        empty_mut.limit_selected(0);
        empty_mut.or_in_place(empty).unwrap();

        // OR validates length and preserves bits outside [bit_offset, bit_offset + row_count).
        let mut dst_bytes = [0b1010_0011_u8, 0b1010_0100_u8];
        let rhs_bytes = [0b0101_0001_u8, 0b1111_1001_u8];
        let mut dst = RowSelectionMut::new(&mut dst_bytes, 12).unwrap();
        assert!(dst.any_selected());
        assert!(!dst.all_selected());
        assert_eq!(
            dst.or_in_place(RowSelection::new(&rhs_bytes, 11).unwrap()),
            Err(ReadError::SelectionLengthMismatch {
                left: 12,
                right: 11,
            })
        );
        dst.or_in_place(RowSelection::new(&rhs_bytes, 12).unwrap())
            .unwrap();
        // Byte 0: 0b1111_0011 (6 ones); low 4 bits of byte 1: 0b1101 (3 ones); high 4 untouched (0b1010).
        assert_eq!(dst.selected_count(), 9);
        assert_eq!(dst_bytes, [0b1111_0011_u8, 0b1010_1101_u8]);

        // NOT on an unaligned sub-slice preserves surrounding bits.
        let mut not_bytes = [0b1100_1010_u8, 0b1010_0110_u8];
        {
            let mut root = RowSelectionMut::new(&mut not_bytes, 12).unwrap();
            let mut sub = root.slice_mut(3, 6).unwrap();
            assert!(sub.any_selected());
            assert!(!sub.all_selected());
            sub.not_in_place();
            // Original bits 3..9: 1,0,0,1,1,0 -> inverted: 0,1,1,0,0,1 (3 ones).
            assert_eq!(sub.selected_count(), 3);
        }
        // Bits 0..3 stay 0b010, bits 3..8 become 0b00110 (byte 0 = 0b0011_0010),
        // bit 8 becomes 1, bits 9..16 stay 0b1010_011 (byte 1 = 0b1010_0111).
        assert_eq!(not_bytes, [0b0011_0010_u8, 0b1010_0111_u8]);

        // Full selection: all_selected is true; NOT turns it into none selected.
        let mut full_bytes = [0xFF_u8, 0b0101_1111_u8];
        let mut full = RowSelectionMut::new(&mut full_bytes, 12).unwrap();
        assert!(full.any_selected());
        assert!(full.all_selected());
        full.not_in_place();
        assert!(!full.any_selected());
        assert!(!full.all_selected());
        assert_eq!(full_bytes, [0x00_u8, 0b0101_0000_u8]);

        // SQL OFFSET + LIMIT composition on an unaligned sub-slice.
        let mut ol_bytes = [0b1101_0111_u8, 0b1010_1101_u8];
        {
            let mut root = RowSelectionMut::new(&mut ol_bytes, 12).unwrap();
            let mut sub = root.slice_mut(2, 10).unwrap();
            // Sub bits 2..12:
            // bit 2=1, 3=0, 4=1, 5=0, 6=1, 7=1, 8=1, 9=0, 10=1, 11=1 -> 7 selected at offsets 0,2,4,5,6,8,9.
            assert_eq!(sub.selected_count(), 7);
            // Skip first 2 selected (offsets 0, 2 -> bits 2, 4 cleared), leaving 5 selected (offsets 4,5,6,8,9).
            sub.skip_selected(2);
            assert_eq!(sub.selected_count(), 5);
            // Keep first 3 of the remaining (offsets 4,5,6 -> bits 6,7,8 kept; bits 10,11 cleared).
            sub.limit_selected(3);
            assert_eq!(sub.selected_count(), 3);
        }
        // Bits 0..2 stay 0b11, bits 2..6 cleared, bits 6..9 set, bits 9..12 cleared, high 4 bits stay 0b1010.
        assert_eq!(ol_bytes, [0b1100_0011_u8, 0b1010_0001_u8]);
    }

    proptest::proptest! {
        #[test]
        fn row_selection_algebra_matches_bit_by_bit_oracles(
            mut dst_bytes in proptest::collection::vec(proptest::prelude::any::<u8>(), 1..32),
            rhs_bytes in proptest::collection::vec(proptest::prelude::any::<u8>(), 1..32),
            dst_off_seed in 0_u32..24,
            rhs_off_seed in 0_u32..24,
            count_seed in 0_u32..256,
            skip_seed in 0_u32..260,
            limit_seed in 0_u32..260,
        ) {
            let bit_at = |buf: &[u8], idx: usize| (buf[idx >> 3] >> (idx & 7)) & 1 != 0;
            let dst_total = u32::try_from(dst_bytes.len() * 8).unwrap();
            let rhs_total = u32::try_from(rhs_bytes.len() * 8).unwrap();
            let dst_off = dst_off_seed.min(dst_total);
            let rhs_off = rhs_off_seed.min(rhs_total);
            let max_rows = (dst_total - dst_off).min(rhs_total - rhs_off);
            let rows = count_seed % (max_rows + 1);
            let skip = skip_seed % (rows + 3);
            let limit = limit_seed % (rows + 3);

            // Check any_selected / all_selected on immutable sub-selection.
            let rhs_root = RowSelection::new(&rhs_bytes, rhs_total).unwrap();
            let rhs_sub = rhs_root.slice(rhs_off, rows).unwrap();
            let rhs_ones = (0..rows as usize)
                .filter(|&i| bit_at(&rhs_bytes, rhs_off as usize + i))
                .count();
            proptest::prop_assert_eq!(rhs_sub.any_selected(), rhs_ones > 0);
            proptest::prop_assert_eq!(rhs_sub.all_selected(), rhs_ones == rows as usize);

            // Compose OR -> NOT -> skip_selected -> limit_selected on a mutable sub-slice
            // and compare every bit in the buffer against a scalar oracle.
            let before = dst_bytes.clone();
            {
                let mut dst_root = RowSelectionMut::new(&mut dst_bytes, dst_total).unwrap();
                let mut dst_sub = dst_root.slice_mut(dst_off, rows).unwrap();
                dst_sub.or_in_place(rhs_sub).unwrap();
                dst_sub.not_in_place();
                dst_sub.skip_selected(skip);
                dst_sub.limit_selected(limit);
            }

            let start = dst_off as usize;
            let end = start + rows as usize;
            let mut seen_ones = 0_u32;
            let mut kept_ones = 0_u32;
            for i in 0..dst_total as usize {
                let expected = if (start..end).contains(&i) {
                    let b = !(bit_at(&before, i) || bit_at(&rhs_bytes, rhs_off as usize + (i - start)));
                    if b {
                        if seen_ones < skip {
                            seen_ones += 1;
                            false
                        } else if kept_ones < limit {
                            kept_ones += 1;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    bit_at(&before, i)
                };
                proptest::prop_assert_eq!(bit_at(&dst_bytes, i), expected);
            }
        }
    }
}
