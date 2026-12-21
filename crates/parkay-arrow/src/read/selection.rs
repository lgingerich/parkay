//! Pure sans-I/O row-selection morsels, bitmask builders, and sorted byte-slice caches
//! shared across `decoder`, `filter`, `reader`, and `async_reader`.

use std::collections::HashMap;
use std::ops::Range;

use bytes::Bytes;
use parkay::Limits;
use parkay::read::column::{ChunkBytes, RowSelectionMut};
use parkay::read::metadata::Metadata;

use crate::ArrowError;

#[derive(Debug, Clone, PartialEq, Eq)]
enum MorselRows {
    Range(Range<u64>),
    Ranges(Vec<Range<u64>>),
}

/// Row selection within a single Parquet row group: either a single contiguous half-open
/// range (`start..end`) or an arbitrary sorted, non-overlapping list of ranges.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowGroupMorsel {
    row_group: u32,
    rows: MorselRows,
}

impl RowGroupMorsel {
    /// Creates a morsel targeting `rows` (`start..end`) within `row_group`.
    #[must_use]
    pub const fn new(row_group: u32, rows: Range<u64>) -> Self {
        Self {
            row_group,
            rows: MorselRows::Range(rows),
        }
    }

    /// Creates a morsel covering the entire `row_group` (`0..row_group_rows`).
    #[must_use]
    pub const fn whole(row_group: u32, row_group_rows: u64) -> Self {
        Self {
            row_group,
            rows: MorselRows::Range(0..row_group_rows),
        }
    }

    /// Creates a morsel targeting an arbitrary sorted, non-overlapping sequence of half-open
    /// row ranges within `row_group` (for example, from a `ParquetAccessPlan` or deletion
    /// vector).
    #[must_use]
    pub fn from_ranges(row_group: u32, ranges: impl IntoIterator<Item = Range<u64>>) -> Self {
        let mut collected: Vec<Range<u64>> = ranges.into_iter().collect();
        if collected.len() == 1 {
            Self {
                row_group,
                rows: MorselRows::Range(collected.remove(0)),
            }
        } else {
            Self {
                row_group,
                rows: MorselRows::Ranges(collected),
            }
        }
    }

    /// Zero-based index of the target row group.
    #[must_use]
    pub const fn row_group(&self) -> u32 {
        self.row_group
    }

    /// Bounding half-open row range (`start..end`) within [`Self::row_group`].
    ///
    /// For multi-range morsels constructed via [`Self::from_ranges`], returns the span from
    /// the first range's start to the last range's end (or `0..0` when empty). Use
    /// [`Self::row_ranges`] to inspect individual disjoint ranges.
    #[must_use]
    pub fn rows(&self) -> Range<u64> {
        match &self.rows {
            MorselRows::Range(range) => range.clone(),
            MorselRows::Ranges(ranges) => match (ranges.first(), ranges.last()) {
                (Some(first), Some(last)) => first.start..last.end,
                _ => 0..0,
            },
        }
    }

    /// Individual half-open row ranges targeted within [`Self::row_group`].
    #[must_use]
    pub fn row_ranges(&self) -> &[Range<u64>] {
        match &self.rows {
            MorselRows::Range(range) => std::slice::from_ref(range),
            MorselRows::Ranges(ranges) => ranges.as_slice(),
        }
    }

    /// Total number of rows covered by this morsel (`0` if empty or inverted).
    #[must_use]
    pub fn row_count(&self) -> u64 {
        self.row_ranges().iter().fold(0_u64, |acc, r| {
            acc.saturating_add(r.end.saturating_sub(r.start))
        })
    }

    /// Returns `true` if this morsel covers zero rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.row_ranges().iter().all(|r| r.start >= r.end)
    }
}

/// Validates sorted, non-overlapping row ranges against `rg_rows` and narrows non-empty
/// ranges to `Range<u32>`.
pub(crate) fn validate_row_ranges_u32(
    ranges: &[Range<u64>],
    rg_rows: u64,
) -> Result<Vec<Range<u32>>, ArrowError> {
    let mut prev_end = 0_u64;
    let mut out = Vec::with_capacity(ranges.len());
    for range in ranges {
        if range.start > range.end {
            return Err(ArrowError::InvalidRowSelection {
                reason: format!("row range {}..{} is inverted", range.start, range.end),
            });
        }
        if range.end > rg_rows {
            return Err(ArrowError::InvalidRowSelection {
                reason: format!(
                    "row range {}..{} exceeds row group row count {rg_rows}",
                    range.start, range.end
                ),
            });
        }
        if range.start < prev_end {
            return Err(ArrowError::InvalidRowSelection {
                reason: format!(
                    "row range {}..{} overlaps or is out of order after {prev_end}",
                    range.start, range.end
                ),
            });
        }
        prev_end = range.end;
        if range.start == range.end {
            continue;
        }
        let Ok(start_u32) = u32::try_from(range.start) else {
            return Err(ArrowError::InvalidRowSelection {
                reason: format!("row group row count {rg_rows} exceeds u32::MAX"),
            });
        };
        let Ok(end_u32) = u32::try_from(range.end) else {
            return Err(ArrowError::InvalidRowSelection {
                reason: format!("row group row count {rg_rows} exceeds u32::MAX"),
            });
        };
        out.push(start_u32..end_u32);
    }
    Ok(out)
}

/// Validated sub-row-group row selection for a resolved morsel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MorselSelection {
    /// Every row in the row group (`0..rg_rows`).
    All,
    /// Single contiguous sub-range within `0..rg_rows`.
    Range(Range<u32>),
    /// Arbitrary sorted, non-overlapping non-empty ranges within `0..rg_rows`.
    Ranges(Vec<Range<u32>>),
}

impl MorselSelection {
    pub(crate) fn is_empty(&self) -> bool {
        match self {
            Self::All => false,
            Self::Range(range) => range.is_empty(),
            Self::Ranges(ranges) => ranges.iter().all(Range::is_empty),
        }
    }

    pub(crate) fn build_bitmask(
        &self,
        rg_rows_u32: u32,
        max_bytes: usize,
    ) -> Result<Option<Vec<u8>>, ArrowError> {
        match self {
            Self::All => Ok(None),
            Self::Range(range) => {
                build_range_bitmask_capped(rg_rows_u32, range.clone(), max_bytes).map(Some)
            }
            Self::Ranges(ranges) => {
                build_ranges_bitmask_capped(rg_rows_u32, ranges, max_bytes).map(Some)
            }
        }
    }
}

/// Upper bound on a row-selection bitmask allocation (64 MiB = 536,870,912 rows/RG).
///
/// Prevents forged row-group row counts (for example, `num_rows = u32::MAX`) in tiny
/// untrusted files from triggering a 512 MiB bitmask allocation.
const MAX_RANGE_BITMASK_BYTES: usize = 64 * 1024 * 1024;

/// Lower floor for the bitmask size cap when callers configure very small `page_size_max`.
const MIN_RANGE_BITMASK_BYTES: usize = 16 * 1024;

/// Maximum permitted row-selection bitmask allocation in bytes derived from `limits`.
#[inline]
pub(crate) fn row_selection_bitmask_limit(limits: &Limits) -> usize {
    usize::try_from(limits.page_size_max())
        .unwrap_or(usize::MAX)
        .clamp(MIN_RANGE_BITMASK_BYTES, MAX_RANGE_BITMASK_BYTES)
}

fn build_ranges_bitmask_capped(
    rg_rows_u32: u32,
    ranges: &[Range<u32>],
    max_bytes: usize,
) -> Result<Vec<u8>, ArrowError> {
    for range in ranges {
        if range.start > range.end || range.end > rg_rows_u32 {
            return Err(ArrowError::InvalidRowSelection {
                reason: format!(
                    "morsel row range {}..{} out of bounds for row group with {rg_rows_u32} rows",
                    range.start, range.end
                ),
            });
        }
    }
    let byte_len = (rg_rows_u32 as usize).div_ceil(8);
    if byte_len > max_bytes {
        return Err(ArrowError::InvalidRowSelection {
            reason: format!(
                "row selection bitmask of {byte_len} bytes for {rg_rows_u32} rows exceeds \
                 limit of {max_bytes} bytes"
            ),
        });
    }
    let mut bitmask = vec![0_u8; byte_len];
    {
        let mut sel = RowSelectionMut::new(&mut bitmask, rg_rows_u32)?;
        for range in ranges {
            if let Some(mut slice) = sel.slice_mut(range.start, range.end - range.start) {
                slice.fill(true);
            }
        }
    }
    Ok(bitmask)
}

fn build_range_bitmask_capped(
    rg_rows_u32: u32,
    range: Range<u32>,
    max_bytes: usize,
) -> Result<Vec<u8>, ArrowError> {
    build_ranges_bitmask_capped(rg_rows_u32, std::slice::from_ref(&range), max_bytes)
}

/// Builds an LSB-first row-selection bitmask for a row group of `rg_rows_u32` rows with
/// only bits in `range` (`start..end`) set to `1`.
pub(crate) fn build_range_bitmask(
    rg_rows_u32: u32,
    range: Range<u32>,
) -> Result<Vec<u8>, ArrowError> {
    build_range_bitmask_capped(rg_rows_u32, range, MAX_RANGE_BITMASK_BYTES)
}

/// Builds an LSB-first row-selection bitmask for a row group of `rg_rows_u32` rows with
/// only bits in `ranges` set to `1`.
pub(crate) fn build_ranges_bitmask(
    rg_rows_u32: u32,
    ranges: &[Range<u32>],
) -> Result<Vec<u8>, ArrowError> {
    build_ranges_bitmask_capped(rg_rows_u32, ranges, MAX_RANGE_BITMASK_BYTES)
}

/// Builds an optional row-selection bitmask for an unfiltered morsel `sub_selection`,
/// enforcing both `limits.page_size_max()` and the 64 MiB hard ceiling before allocating.
pub(crate) fn selection_for_morsel(
    metadata: &Metadata,
    rg_idx: u32,
    sub_selection: &MorselSelection,
    limits: &Limits,
) -> Result<Option<Vec<u8>>, ArrowError> {
    if matches!(sub_selection, MorselSelection::All) {
        return Ok(None);
    }
    let rg_rows = metadata.row_group_row_count(rg_idx).unwrap_or(0);
    let Ok(rg_rows_u32) = u32::try_from(rg_rows) else {
        return Err(ArrowError::InvalidRowSelection {
            reason: format!("row group {rg_idx} row count {rg_rows} exceeds u32::MAX"),
        });
    };
    let max_bytes = row_selection_bitmask_limit(limits);
    sub_selection.build_bitmask(rg_rows_u32, max_bytes)
}

/// Returns `Some((start, bytes))` from `slices` (compacted in ascending start/end order)
/// if a single cached slice fully covers `range`.
#[inline]
pub(crate) fn find_covering_slice<'a>(
    slices: &'a [(u64, Bytes)],
    range: &Range<u64>,
) -> Option<&'a (u64, Bytes)> {
    let idx = slices.partition_point(|(start, _)| *start <= range.start);
    let entry = slices.get(idx.checked_sub(1)?)?;
    let end = entry.0.saturating_add(entry.1.len() as u64);
    (range.end <= end).then_some(entry)
}

/// Returns `Some((start, bytes))` from `slices` (compacted in ascending start/end order)
/// if a slice covers `offset` (`start <= offset < start + bytes.len()`).
#[inline]
fn find_prefix_slice(slices: &[(u64, Bytes)], offset: u64) -> Option<&(u64, Bytes)> {
    let idx = slices.partition_point(|(start, _)| *start <= offset);
    let entry = slices.get(idx.checked_sub(1)?)?;
    let end = entry.0.saturating_add(entry.1.len() as u64);
    (offset < end).then_some(entry)
}

/// Extracts `start..end` from `entry`, detaching small slices when they would otherwise pin
/// a much larger backing buffer in memory across streaming chunks.
fn take_cached_slice(entry: &(u64, Bytes), start: u64, end: u64) -> Option<Bytes> {
    const DETACH_WASTE_BYTES: usize = 64 * 1024;
    let rel_start = usize::try_from(start.checked_sub(entry.0)?).ok()?;
    let rel_end = usize::try_from(end.checked_sub(entry.0)?).ok()?;
    if rel_end > entry.1.len() || rel_start >= rel_end {
        return None;
    }
    let take_len = rel_end - rel_start;
    if entry.1.len().saturating_sub(take_len) >= DETACH_WASTE_BYTES {
        Some(Bytes::copy_from_slice(&entry.1[rel_start..rel_end]))
    } else {
        Some(entry.1.slice(rel_start..rel_end))
    }
}

/// Sorts `(start, bytes)` slices by ascending `start` (longest first on ties) and drops
/// any slice subsumed by an earlier slice's end offset.
///
/// Maintaining strictly increasing `end` across non-empty slices guarantees that
/// `partition_point(|(start, _)| *start <= offset) - 1` covers any cached offset.
pub(crate) fn compact_sorted_slices(slices: &mut Vec<(u64, Bytes)>) {
    if slices.len() <= 1 {
        return;
    }
    slices.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.len().cmp(&a.1.len())));
    let mut write = 0_usize;
    let mut max_end = 0_u64;
    for read in 0..slices.len() {
        let (start, ref bytes) = slices[read];
        let end = start.saturating_add(bytes.len() as u64);
        let keep = if write == 0 {
            true
        } else if bytes.is_empty() {
            start > max_end
        } else {
            end > max_end
        };
        if keep {
            if write != read {
                slices.swap(write, read);
            }
            max_end = max_end.max(end);
            write += 1;
        }
    }
    slices.truncate(write);
}

/// Inserts `(start, bytes)` slices into `target` while maintaining ascending `start` and
/// non-subsumed `end` order for binary-search lookups.
pub(crate) fn insert_sorted_slices(
    target: &mut Vec<(u64, Bytes)>,
    new_slices: impl IntoIterator<Item = (u64, Bytes)>,
) {
    target.extend(new_slices);
    compact_sorted_slices(target);
}

/// Partitions `ranges` into already-cached column slices (from `prefetched_chunks` and an
/// optional `secondary_cache`) and remaining `(column_index, byte_range)` pairs to fetch.
///
/// Supports prefix reuse along page boundaries so streaming deferred chunks never re-fetch
/// dictionary pages, straddling boundary pages, or full unindexed column chunks.
pub(crate) fn partition_required_ranges_with_cache(
    ranges: Vec<(u32, Range<u64>)>,
    prefetched_chunks: &HashMap<u32, Vec<(u64, Bytes)>>,
    secondary_cache: Option<&HashMap<u32, Vec<(u64, Bytes)>>>,
) -> (HashMap<u32, Vec<(u64, Bytes)>>, Vec<(u32, Range<u64>)>) {
    let mut chunks: HashMap<u32, Vec<(u64, Bytes)>> = HashMap::new();
    let mut to_fetch: Vec<(u32, Range<u64>)> = Vec::new();

    for (col, mut remaining) in ranges {
        if remaining.start == remaining.end {
            chunks
                .entry(col)
                .or_default()
                .push((remaining.start, Bytes::new()));
            continue;
        }
        while remaining.start < remaining.end {
            let cached = prefetched_chunks
                .get(&col)
                .and_then(|slices| find_prefix_slice(slices, remaining.start))
                .or_else(|| {
                    secondary_cache
                        .and_then(|cache| cache.get(&col))
                        .and_then(|slices| find_prefix_slice(slices, remaining.start))
                });
            let Some(entry) = cached else {
                break;
            };
            let entry_end = entry.0.saturating_add(entry.1.len() as u64);
            let take_end = remaining.end.min(entry_end);
            debug_assert!(take_end > remaining.start);
            let Some(bytes) = take_cached_slice(entry, remaining.start, take_end) else {
                break;
            };
            let col_slices = chunks.entry(col).or_default();
            if !col_slices
                .iter()
                .any(|(s, b)| *s == remaining.start && b.len() == bytes.len())
            {
                col_slices.push((remaining.start, bytes));
            }
            remaining.start = take_end;
        }
        if remaining.start < remaining.end {
            to_fetch.push((col, remaining));
        }
    }

    for slices in chunks.values_mut() {
        compact_sorted_slices(slices);
    }

    (chunks, to_fetch)
}

/// Partitions `ranges` into already-prefetched column slices and remaining
/// `(column_index, byte_range)` pairs to fetch from I/O.
pub(crate) fn partition_required_ranges(
    ranges: Vec<(u32, Range<u64>)>,
    prefetched_chunks: &HashMap<u32, Vec<(u64, Bytes)>>,
) -> (HashMap<u32, Vec<(u64, Bytes)>>, Vec<(u32, Range<u64>)>) {
    partition_required_ranges_with_cache(ranges, prefetched_chunks, None)
}

#[inline]
pub(crate) fn slice_first(slices: &[(u64, Bytes)]) -> Option<ChunkBytes<'_>> {
    let (offset, bytes) = slices.first()?;
    Some(ChunkBytes::new(bytes.as_ref(), *offset))
}

#[inline]
pub(crate) fn slice_at(slices: &[(u64, Bytes)], offset: u64) -> Option<ChunkBytes<'_>> {
    let idx = slices.partition_point(|(start, _)| *start <= offset);
    let (start, bytes) = slices.get(idx.checked_sub(1)?)?;
    let end = start.saturating_add(bytes.len() as u64);
    (offset < end).then(|| ChunkBytes::new(bytes.as_ref(), *start))
}

#[inline]
pub(crate) fn slice_owned_at(slices: &[(u64, Bytes)], offset: u64, len: usize) -> Option<Bytes> {
    let idx = slices.partition_point(|(start, _)| *start <= offset);
    let (start, bytes) = slices.get(idx.checked_sub(1)?)?;
    let rel_start = usize::try_from(offset.checked_sub(*start)?).ok()?;
    let rel_end = rel_start.checked_add(len)?;
    (rel_end <= bytes.len()).then(|| bytes.slice(rel_start..rel_end))
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;
    use parkay::Limits;

    use super::{
        MAX_RANGE_BITMASK_BYTES, MIN_RANGE_BITMASK_BYTES, build_range_bitmask,
        build_range_bitmask_capped, find_prefix_slice, insert_sorted_slices,
        row_selection_bitmask_limit, slice_at,
    };
    use crate::ArrowError;

    #[test]
    fn build_range_bitmask_rejects_forged_u32_max_without_allocating() {
        let err = build_range_bitmask(u32::MAX, 0..1).unwrap_err();
        assert!(
            matches!(err, ArrowError::InvalidRowSelection { .. }),
            "expected InvalidRowSelection, got {err:?}"
        );

        let over_cap_rows = u32::try_from(MAX_RANGE_BITMASK_BYTES * 8).unwrap() + 1;
        let over_cap_err = build_range_bitmask(over_cap_rows, 0..1).unwrap_err();
        assert!(matches!(
            over_cap_err,
            ArrowError::InvalidRowSelection { .. }
        ));
    }

    #[test]
    fn build_range_bitmask_respects_tight_limit_cap() {
        let tight = Limits::new().with_page_size_max(16 * 1024);
        let cap = row_selection_bitmask_limit(&tight);
        assert_eq!(cap, MIN_RANGE_BITMASK_BYTES);

        let err = build_range_bitmask_capped(200_000, 0..100, cap).unwrap_err();
        assert!(matches!(err, ArrowError::InvalidRowSelection { .. }));

        let mask = build_range_bitmask_capped(100, 10..20, cap).unwrap();
        assert_eq!(mask.len(), 13);
        for row in 0_usize..100 {
            let bit = (mask[row / 8] >> (row % 8)) & 1;
            let expected = u8::from((10..20).contains(&row));
            assert_eq!(bit, expected, "mismatch at row {row}");
        }
    }

    #[test]
    fn compact_sorted_slices_eliminates_subsumed_intervals_for_binary_search() {
        let mut slices = vec![
            (100, Bytes::from(vec![1_u8; 100])),
            (200, Bytes::from(vec![2_u8; 100])),
        ];
        insert_sorted_slices(&mut slices, [(100, Bytes::from(vec![3_u8; 300]))]);
        assert_eq!(slices.len(), 1);
        assert_eq!(slices[0].0, 100);
        assert_eq!(slices[0].1.len(), 300);
        assert!(slice_at(&slices, 100).is_some());
        assert!(slice_at(&slices, 200).is_some());
        assert!(slice_at(&slices, 300).is_some());
        assert!(find_prefix_slice(&slices, 300).is_some());
        assert!(slice_at(&slices, 400).is_none());

        insert_sorted_slices(&mut slices, [(250, Bytes::from(vec![4_u8; 250]))]);
        assert_eq!(slices.len(), 2);
        assert!(slice_at(&slices, 150).is_some());
        assert!(slice_at(&slices, 350).is_some());
        assert!(slice_at(&slices, 450).is_some());
    }
}
