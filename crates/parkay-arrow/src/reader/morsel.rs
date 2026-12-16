//! Sub-row-group morsel descriptors and page-aligned morsel planning.
//!
//! [`RowGroupMorsel`] identifies a contiguous row range within a single Parquet row group,
//! allowing callers (such as query engines with morsel-driven parallelism) to split large
//! row groups across workers while aligning splits to Parquet page boundaries via
//! [`plan_row_group_morsels`].

use std::collections::HashMap;
use std::io;
use std::ops::Range;

use bytes::Bytes;
use parkay::Limits;
use parkay::metadata::{ChunkFacts, ChunkSlot, Columns, Metadata, PageIndexLocations, Request};
use parkay::pruning::{OffsetIndex, PageLocation};

use super::common::RowGroupSelection;
use crate::ArrowError;

/// Contiguous half-open row range (`start..end`) within a single Parquet row group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowGroupMorsel {
    row_group: u32,
    rows: Range<u64>,
}

impl RowGroupMorsel {
    /// Creates a morsel targeting `rows` (`start..end`) within `row_group`.
    #[must_use]
    pub const fn new(row_group: u32, rows: Range<u64>) -> Self {
        Self { row_group, rows }
    }

    /// Creates a morsel covering the entire `row_group` (`0..row_group_rows`).
    #[must_use]
    pub const fn whole(row_group: u32, row_group_rows: u64) -> Self {
        Self {
            row_group,
            rows: 0..row_group_rows,
        }
    }

    /// Zero-based index of the target row group.
    #[must_use]
    pub const fn row_group(&self) -> u32 {
        self.row_group
    }

    /// Half-open row range (`start..end`) within [`Self::row_group`].
    #[must_use]
    pub const fn rows(&self) -> Range<u64> {
        self.rows.start..self.rows.end
    }

    /// Number of rows covered by this morsel (`0` if empty or inverted).
    #[must_use]
    pub const fn row_count(&self) -> u64 {
        self.rows.end.saturating_sub(self.rows.start)
    }

    /// Returns `true` if this morsel covers zero rows (`start >= end`).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.rows.start >= self.rows.end
    }
}

/// Splits a row group of `row_group_rows` rows into contiguous [`RowGroupMorsel`]s targeting
/// approximately `target_rows` rows each.
///
/// When `offset_index` is provided and starts at row `0`, morsel boundaries are aligned to
/// Parquet data-page boundaries by grouping consecutive pages until the accumulated range
/// reaches at least `target_rows` rows. This ensures each morsel fetches only its own pages
/// without splitting a page across two workers.
///
/// When `offset_index` is absent, empty, or does not start at row `0`, falls back to uniform
/// `target_rows`-sized chunks covering `0..row_group_rows`.
///
/// Edge cases:
/// - Returns an empty `Vec` when `row_group_rows == 0`.
/// - Returns a single [`RowGroupMorsel::whole`] when `target_rows == 0` or
///   `target_rows >= row_group_rows`.
#[must_use]
pub fn plan_row_group_morsels(
    row_group: u32,
    row_group_rows: u64,
    offset_index: Option<&OffsetIndex>,
    target_rows: u64,
) -> Vec<RowGroupMorsel> {
    if row_group_rows == 0 {
        return Vec::new();
    }
    if target_rows == 0 || target_rows >= row_group_rows {
        return vec![RowGroupMorsel::whole(row_group, row_group_rows)];
    }

    if let Some(oi) = offset_index
        && oi
            .locations()
            .first()
            .is_some_and(|first| first.first_row_index() == 0)
    {
        return plan_page_aligned_morsels(row_group, row_group_rows, oi, target_rows);
    }

    plan_uniform_morsels(row_group, row_group_rows, target_rows)
}

fn plan_page_aligned_morsels(
    row_group: u32,
    row_group_rows: u64,
    oi: &OffsetIndex,
    target_rows: u64,
) -> Vec<RowGroupMorsel> {
    let locations = oi.locations();
    let mut morsels = Vec::new();
    let mut morsel_start = 0_u64;

    for (page_idx, loc) in locations.iter().enumerate() {
        if loc.first_row_index() >= row_group_rows {
            break;
        }
        let page_end = locations.get(page_idx + 1).map_or(row_group_rows, |next| {
            next.first_row_index().min(row_group_rows)
        });
        if page_end <= morsel_start {
            continue;
        }
        if page_end - morsel_start >= target_rows || page_end == row_group_rows {
            morsels.push(RowGroupMorsel::new(row_group, morsel_start..page_end));
            morsel_start = page_end;
            if morsel_start == row_group_rows {
                break;
            }
        }
    }

    if morsel_start < row_group_rows {
        morsels.push(RowGroupMorsel::new(row_group, morsel_start..row_group_rows));
    }

    morsels
}

fn plan_uniform_morsels(
    row_group: u32,
    row_group_rows: u64,
    target_rows: u64,
) -> Vec<RowGroupMorsel> {
    debug_assert!(target_rows > 0);
    let cap = usize::try_from(row_group_rows.div_ceil(target_rows)).unwrap_or(0);
    let mut morsels = Vec::with_capacity(cap);
    let mut start = 0_u64;
    while start < row_group_rows {
        let end = start.saturating_add(target_rows).min(row_group_rows);
        morsels.push(RowGroupMorsel::new(row_group, start..end));
        start = end;
    }
    morsels
}

/// Intermediate classification of a row group against a file byte range.
pub(crate) enum PlannedRowGroup {
    Ready(RowGroupMorsel),
    PendingOffsetIndex {
        rg: u32,
        col: u32,
        rg_rows: u64,
        rg_start: u64,
        rg_bytes: u64,
    },
}

/// Classifies row groups in `metadata` against the half-open byte range
/// `[range_start, range_end)`.
///
/// Row groups disjoint from the range or fully contained in it incur zero `OffsetIndex`
/// I/O. Row groups partially overlapping the range collect the driving column's
/// `OffsetIndex` byte range so the caller can fetch all pending indexes in one batch.
pub(crate) fn classify_row_groups_in_range(
    metadata: &Metadata,
    projected_leaf_cols: &[u32],
    range_start: u64,
    range_end: u64,
    file_size: u64,
    limits: &Limits,
) -> Result<(Vec<PlannedRowGroup>, Vec<Range<u64>>), ArrowError> {
    let rg_count = metadata.row_group_count();
    if rg_count == 0 || range_end <= range_start {
        return Ok((Vec::new(), Vec::new()));
    }

    let needs_col0_locations = (0..rg_count).any(|rg| metadata.row_group_file_offset(rg).is_none());
    let col0_facts = if needs_col0_locations && metadata.column_count() > 0 {
        let col0 = [0_u32];
        let request = Request::new(Columns::Indices(&col0), 0..rg_count).with_location();
        let mut facts = ChunkFacts::new();
        metadata.extract(&request, &mut facts)?;
        Some(facts)
    } else {
        None
    };

    let fallback_col = [0_u32];
    let candidate_cols = candidate_columns(projected_leaf_cols, metadata, &fallback_col);

    let mut driving_facts = ChunkFacts::new();
    let mut planned = Vec::new();
    let mut pending_ranges = Vec::new();

    for rg in 0..rg_count {
        let rg_rows = metadata.row_group_row_count(rg).unwrap_or(0);
        if rg_rows == 0 {
            continue;
        }

        let rg_start = metadata
            .row_group_file_offset(rg)
            .or_else(|| {
                col0_facts
                    .as_ref()
                    .and_then(|facts| {
                        facts.location(ChunkSlot {
                            row_group: rg,
                            column: 0,
                        })
                    })
                    .map(parkay::metadata::Location::start)
            })
            .unwrap_or(0);
        let raw_size = metadata
            .row_group_compressed_size(rg)
            .or_else(|| metadata.row_group_byte_size(rg))
            .unwrap_or(0);
        let rg_end = rg_start.saturating_add(raw_size).min(file_size);
        let rg_bytes = rg_end.saturating_sub(rg_start);

        // Case 1: zero-byte span or row count exceeding `u32::MAX` -> midpoint fallback.
        if rg_bytes == 0 || rg_rows > u64::from(u32::MAX) {
            if midpoint_in_range(rg_start, rg_bytes, range_start, range_end) {
                planned.push(PlannedRowGroup::Ready(RowGroupMorsel::whole(rg, rg_rows)));
            }
            continue;
        }

        // Case 2: disjoint -> skip with zero I/O.
        if rg_end <= range_start || rg_start >= range_end {
            continue;
        }

        // Case 3: fully contained -> emit whole row group with zero `OffsetIndex` I/O.
        if rg_start >= range_start && rg_end <= range_end {
            planned.push(PlannedRowGroup::Ready(RowGroupMorsel::whole(rg, rg_rows)));
            continue;
        }

        // Case 4: partial overlap -> pick deterministic driving column's `OffsetIndex`.
        let driving_oi = pick_driving_offset_index(
            metadata,
            rg,
            candidate_cols,
            file_size,
            limits,
            &mut driving_facts,
        )?;

        if let Some((col, oi_range)) = driving_oi {
            pending_ranges.push(oi_range);
            planned.push(PlannedRowGroup::PendingOffsetIndex {
                rg,
                col,
                rg_rows,
                rg_start,
                rg_bytes,
            });
        } else if midpoint_in_range(rg_start, rg_bytes, range_start, range_end) {
            planned.push(PlannedRowGroup::Ready(RowGroupMorsel::whole(rg, rg_rows)));
        }
    }

    Ok((planned, pending_ranges))
}

/// Decodes fetched driving `OffsetIndex` buffers for partially overlapping row groups,
/// returning the claimed [`RowGroupMorsel`]s and a cache of decoded `OffsetIndex`es keyed
/// by `(row_group, column_index)`.
pub(crate) fn finish_byte_range_plan(
    planned: Vec<PlannedRowGroup>,
    fetched: Vec<Bytes>,
    range_start: u64,
    range_end: u64,
    limits: &Limits,
    metadata: &Metadata,
) -> Result<(Vec<RowGroupMorsel>, HashMap<(u32, u32), OffsetIndex>), ArrowError> {
    let mut fetched_iter = fetched.into_iter();
    let mut morsels = Vec::with_capacity(planned.len());
    let mut preloaded = HashMap::new();

    for item in planned {
        match item {
            PlannedRowGroup::Ready(morsel) => morsels.push(morsel),
            PlannedRowGroup::PendingOffsetIndex {
                rg,
                col,
                rg_rows,
                rg_start,
                rg_bytes,
            } => {
                let Some(bytes) = fetched_iter.next() else {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "reader returned fewer byte ranges than requested for OffsetIndex",
                    )
                    .into());
                };
                let mut oi = OffsetIndex::new();
                super::common::decode_offset_index(
                    &mut oi, &bytes, rg_rows, limits, metadata, rg, col,
                )?;
                if let Some(morsel) = claim_morsel_from_offset_index(
                    rg,
                    rg_rows,
                    rg_start,
                    rg_bytes,
                    &oi,
                    range_start,
                    range_end,
                ) {
                    morsels.push(morsel);
                    preloaded.insert((rg, col), oi);
                }
            }
        }
    }

    Ok((morsels, preloaded))
}

/// Intermediate planning entry for `plan_morsels` on sync and async builders.
pub(crate) enum PlannedMorselGroup {
    Whole(RowGroupMorsel),
    Uniform { rg: u32, rg_rows: u64 },
    PendingOffsetIndex { rg: u32, col: u32, rg_rows: u64 },
}

/// Validates the active row-group selection and collects any driving `OffsetIndex` byte
/// ranges required to page-align morsels targeting `target_rows` rows each.
pub(crate) fn prepare_morsel_plan(
    metadata: &Metadata,
    selection: &RowGroupSelection,
    projected_leaf_cols: &[u32],
    target_rows: u64,
    file_size: u64,
    limits: &Limits,
) -> Result<(Vec<PlannedMorselGroup>, Vec<Range<u64>>), ArrowError> {
    let rg_count = metadata.row_group_count();
    let row_groups: Vec<u32> = match selection {
        RowGroupSelection::All => (0..rg_count).collect(),
        RowGroupSelection::RowGroups(rgs) => {
            for &rg in rgs {
                if rg >= rg_count {
                    return Err(ArrowError::InvalidRowGroup {
                        index: rg,
                        row_group_count: rg_count,
                    });
                }
            }
            rgs.clone()
        }
        RowGroupSelection::Morsels { morsels, .. } => {
            let mut rgs = Vec::with_capacity(morsels.len());
            for morsel in morsels {
                let rg = morsel.row_group();
                if rg >= rg_count {
                    return Err(ArrowError::InvalidRowGroup {
                        index: rg,
                        row_group_count: rg_count,
                    });
                }
                if !rgs.contains(&rg) {
                    rgs.push(rg);
                }
            }
            rgs
        }
    };

    let fallback_col = [0_u32];
    let candidate_cols = candidate_columns(projected_leaf_cols, metadata, &fallback_col);

    let mut driving_facts = ChunkFacts::new();
    let mut groups = Vec::with_capacity(row_groups.len());
    let mut pending_ranges = Vec::new();

    for rg in row_groups {
        let rg_rows = metadata.row_group_row_count(rg).unwrap_or(0);
        if rg_rows == 0 {
            continue;
        }
        if target_rows == 0 || target_rows >= rg_rows {
            groups.push(PlannedMorselGroup::Whole(RowGroupMorsel::whole(
                rg, rg_rows,
            )));
            continue;
        }
        if let Some((col, oi_range)) = pick_driving_offset_index(
            metadata,
            rg,
            candidate_cols,
            file_size,
            limits,
            &mut driving_facts,
        )? {
            pending_ranges.push(oi_range);
            groups.push(PlannedMorselGroup::PendingOffsetIndex { rg, col, rg_rows });
        } else {
            groups.push(PlannedMorselGroup::Uniform { rg, rg_rows });
        }
    }

    Ok((groups, pending_ranges))
}

/// Finishes morsel planning after fetching the driving `OffsetIndex` byte ranges returned
/// by [`prepare_morsel_plan`].
pub(crate) fn finish_morsel_plan(
    groups: Vec<PlannedMorselGroup>,
    fetched: Vec<Bytes>,
    target_rows: u64,
    limits: &Limits,
    metadata: &Metadata,
) -> Result<Vec<RowGroupMorsel>, ArrowError> {
    let mut fetched_iter = fetched.into_iter();
    let mut oi = OffsetIndex::new();
    let mut morsels = Vec::new();

    for group in groups {
        match group {
            PlannedMorselGroup::Whole(morsel) => morsels.push(morsel),
            PlannedMorselGroup::Uniform { rg, rg_rows } => {
                morsels.extend(plan_row_group_morsels(rg, rg_rows, None, target_rows));
            }
            PlannedMorselGroup::PendingOffsetIndex { rg, col, rg_rows } => {
                let Some(bytes) = fetched_iter.next() else {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "reader returned fewer byte ranges than requested for OffsetIndex",
                    )
                    .into());
                };
                super::common::decode_offset_index(
                    &mut oi, &bytes, rg_rows, limits, metadata, rg, col,
                )?;
                morsels.extend(plan_row_group_morsels(rg, rg_rows, Some(&oi), target_rows));
            }
        }
    }

    Ok(morsels)
}

fn candidate_columns<'a>(
    projected_leaf_cols: &'a [u32],
    metadata: &Metadata,
    fallback: &'a [u32; 1],
) -> &'a [u32] {
    if !projected_leaf_cols.is_empty() {
        projected_leaf_cols
    } else if metadata.column_count() > 0 {
        fallback
    } else {
        &[]
    }
}

const fn midpoint_in_range(rg_start: u64, rg_bytes: u64, range_start: u64, range_end: u64) -> bool {
    let mid = rg_start.saturating_add(rg_bytes / 2);
    mid >= range_start && mid < range_end
}

/// Picks the driving column's `(column_index, OffsetIndex byte range)` among
/// `candidate_cols` in `rg`: requires a non-empty, in-bounds `OffsetIndex` within
/// `limits.page_index_size_max()`, selecting the column with the largest
/// `compressed_size()` (tie-breaking by smallest Parquet leaf column index).
fn pick_driving_offset_index(
    metadata: &Metadata,
    rg: u32,
    candidate_cols: &[u32],
    file_size: u64,
    limits: &Limits,
    facts: &mut ChunkFacts,
) -> Result<Option<(u32, Range<u64>)>, ArrowError> {
    if candidate_cols.is_empty() {
        return Ok(None);
    }

    let request = Request::new(Columns::Indices(candidate_cols), rg..rg + 1)
        .with_location()
        .with_page_index_locations();
    metadata.extract(&request, facts)?;

    let mut best: Option<(u64, u32, Range<u64>)> = None;
    for (pos, &col_idx) in candidate_cols.iter().enumerate() {
        let Ok(slot_col) = u32::try_from(pos) else {
            break;
        };
        let slot = ChunkSlot {
            row_group: 0,
            column: slot_col,
        };
        let Some(oi_range) = facts
            .page_index_locations(slot)
            .and_then(PageIndexLocations::offset_index)
        else {
            continue;
        };
        let oi_size = oi_range.size();
        if oi_size == 0 || oi_size > limits.page_index_size_max() {
            continue;
        }
        let Some(oi_end) = oi_range.offset().checked_add(u64::from(oi_size)) else {
            continue;
        };
        if oi_end > file_size {
            continue;
        }
        let compressed_size = facts
            .location(slot)
            .map_or(0, parkay::metadata::Location::compressed_size);
        let is_better = match &best {
            None => true,
            Some((best_size, best_col, _)) => {
                compressed_size > *best_size
                    || (compressed_size == *best_size && col_idx < *best_col)
            }
        };
        if is_better {
            best = Some((compressed_size, col_idx, oi_range.offset()..oi_end));
        }
    }

    Ok(best.map(|(_, col, range)| (col, range)))
}

/// Claims the page-aligned row slice of `rg` whose linear byte-position estimate falls
/// inside `[range_start, range_end)`.
///
/// Falls back to whole-row-group midpoint assignment when `oi` has fewer than two pages
/// or does not start at row `0`.
fn claim_morsel_from_offset_index(
    rg: u32,
    rg_rows: u64,
    rg_start: u64,
    rg_bytes: u64,
    oi: &OffsetIndex,
    range_start: u64,
    range_end: u64,
) -> Option<RowGroupMorsel> {
    if rg_rows == 0 || range_end <= range_start {
        return None;
    }

    let locs = oi.locations();
    if locs.len() <= 1 || locs[0].first_row_index() != 0 {
        return if midpoint_in_range(rg_start, rg_bytes, range_start, range_end) {
            Some(RowGroupMorsel::whole(rg, rg_rows))
        } else {
            None
        };
    }

    let approx_byte = |first_row: u64| -> u64 {
        let delta = (u128::from(first_row) * u128::from(rg_bytes)) / u128::from(rg_rows);
        let delta_u64 = u64::try_from(delta).unwrap_or(u64::MAX);
        rg_start.saturating_add(delta_u64)
    };

    let p_first = locs.partition_point(|l| approx_byte(l.first_row_index()) < range_start);
    let p_last = locs.partition_point(|l| approx_byte(l.first_row_index()) < range_end);
    if p_first >= p_last {
        None
    } else {
        let row_start = locs[p_first].first_row_index();
        let row_end = locs
            .get(p_last)
            .map_or(rg_rows, PageLocation::first_row_index);
        Some(RowGroupMorsel::new(rg, row_start..row_end))
    }
}

#[cfg(test)]
mod tests {
    use parkay::Limits;
    use parkay::pruning::OffsetIndex;

    use super::{
        RowGroupMorsel, claim_morsel_from_offset_index, midpoint_in_range, plan_row_group_morsels,
    };

    fn write_varint(out: &mut Vec<u8>, mut value: u64) {
        loop {
            let mut byte = (value & 0x7F) as u8;
            value >>= 7;
            if value != 0 {
                byte |= 0x80;
            }
            out.push(byte);
            if value == 0 {
                break;
            }
        }
    }

    fn write_zigzag_i64(out: &mut Vec<u8>, value: i64) {
        let encoded = ((value << 1) ^ (value >> 63)).cast_unsigned();
        write_varint(out, encoded);
    }

    fn make_offset_index(first_rows: &[u64], row_group_rows: u64) -> OffsetIndex {
        let mut buf = Vec::new();
        // Field 1: List<Struct> (PageLocation)
        buf.push(0x19);
        if first_rows.len() < 15 {
            buf.push(((first_rows.len() as u8) << 4) | 0x0C);
        } else {
            buf.push(0xFC);
            write_varint(&mut buf, first_rows.len() as u64);
        }
        let mut file_offset = 100_i64;
        for &first_row in first_rows {
            // Field 1: offset (i64)
            buf.push(0x16);
            write_zigzag_i64(&mut buf, file_offset);
            // Field 2: compressed_size (i32)
            buf.push(0x15);
            write_zigzag_i64(&mut buf, 64);
            // Field 3: first_row_index (i64)
            buf.push(0x16);
            write_zigzag_i64(&mut buf, i64::try_from(first_row).unwrap());
            // Stop PageLocation struct
            buf.push(0x00);
            file_offset += 64;
        }
        // Stop OffsetIndex struct
        buf.push(0x00);

        let mut oi = OffsetIndex::new();
        oi.decode(&buf, row_group_rows, &Limits::new()).unwrap();
        oi
    }

    #[test]
    fn morsel_accessors() {
        let m = RowGroupMorsel::new(2, 10..35);
        assert_eq!(m.row_group(), 2);
        assert_eq!(m.rows(), 10..35);
        assert_eq!(m.row_count(), 25);
        assert!(!m.is_empty());

        let whole = RowGroupMorsel::whole(1, 50);
        assert_eq!(whole.row_group(), 1);
        assert_eq!(whole.rows(), 0..50);
        assert_eq!(whole.row_count(), 50);
        assert!(!whole.is_empty());

        let empty = RowGroupMorsel::new(0, 10..10);
        assert_eq!(empty.row_count(), 0);
        assert!(empty.is_empty());

        let inverted = RowGroupMorsel::new(0, std::ops::Range { start: 20, end: 10 });
        assert_eq!(inverted.row_count(), 0);
        assert!(inverted.is_empty());
    }

    #[test]
    fn page_aligned_splits() {
        let oi = make_offset_index(&[0, 100, 200, 300, 400], 500);
        let morsels = plan_row_group_morsels(3, 500, Some(&oi), 150);
        assert_eq!(
            morsels,
            vec![
                RowGroupMorsel::new(3, 0..200),
                RowGroupMorsel::new(3, 200..400),
                RowGroupMorsel::new(3, 400..500),
            ]
        );
    }

    #[test]
    fn single_page_row_group() {
        let oi = make_offset_index(&[0], 1000);
        let morsels = plan_row_group_morsels(0, 1000, Some(&oi), 250);
        assert_eq!(morsels, vec![RowGroupMorsel::whole(0, 1000)]);
    }

    #[test]
    fn oversized_page_exceeding_target_rows() {
        let oi = make_offset_index(&[0, 500, 600], 700);
        let morsels = plan_row_group_morsels(1, 700, Some(&oi), 150);
        assert_eq!(
            morsels,
            vec![
                RowGroupMorsel::new(1, 0..500),
                RowGroupMorsel::new(1, 500..700),
            ]
        );
    }

    #[test]
    fn edge_case_zero_and_large_targets() {
        let oi = make_offset_index(&[0, 100, 200], 300);

        assert_eq!(plan_row_group_morsels(0, 0, Some(&oi), 100), Vec::new());
        assert_eq!(plan_row_group_morsels(0, 0, None, 100), Vec::new());

        assert_eq!(
            plan_row_group_morsels(0, 300, Some(&oi), 0),
            vec![RowGroupMorsel::whole(0, 300)]
        );
        assert_eq!(
            plan_row_group_morsels(0, 300, Some(&oi), 300),
            vec![RowGroupMorsel::whole(0, 300)]
        );
        assert_eq!(
            plan_row_group_morsels(0, 300, Some(&oi), 500),
            vec![RowGroupMorsel::whole(0, 300)]
        );
    }

    #[test]
    fn nonzero_first_row_index_falls_back_to_uniform() {
        let oi = make_offset_index(&[50, 150, 250], 350);
        let morsels = plan_row_group_morsels(2, 350, Some(&oi), 100);
        assert_eq!(
            morsels,
            vec![
                RowGroupMorsel::new(2, 0..100),
                RowGroupMorsel::new(2, 100..200),
                RowGroupMorsel::new(2, 200..300),
                RowGroupMorsel::new(2, 300..350),
            ]
        );
    }

    #[test]
    fn none_offset_index_falls_back_to_uniform() {
        let morsels = plan_row_group_morsels(0, 250, None, 100);
        assert_eq!(
            morsels,
            vec![
                RowGroupMorsel::new(0, 0..100),
                RowGroupMorsel::new(0, 100..200),
                RowGroupMorsel::new(0, 200..250),
            ]
        );
    }

    #[test]
    fn claim_morsel_from_offset_index_partitions_cleanly() {
        let cases: &[(u64, u64, u64, u64, &[u64])] = &[
            // Standard multi-page row group with uneven page row counts.
            (
                4,
                10_000,
                10_500,
                5_000,
                &[0, 7, 19, 100, 105, 500, 1_024, 1_025, 3_000, 4_999],
            ),
            // Row group in the middle of a larger file with many uneven pages.
            (
                12_345,
                98_765,
                200_000,
                25_000,
                &[
                    0, 1, 3, 17, 64, 250, 999, 1_000, 2_500, 6_000, 11_111, 15_000, 19_999, 24_000,
                    24_990,
                ],
            ),
            // Tiny byte span causing multiple pages to share the same approx_byte.
            (50, 8, 120, 1_000, &[0, 100, 200, 300, 400, 500, 800, 950]),
            // Single-page OffsetIndex -> midpoint fallback.
            (100, 4_000, 5_000, 500, &[0]),
            // OffsetIndex not starting at row 0 -> midpoint fallback.
            (100, 4_000, 5_000, 500, &[10, 250]),
        ];

        for &(rg_start, rg_bytes, file_size, rg_rows, first_rows) in cases {
            let oi = make_offset_index(first_rows, rg_rows);
            for partitions in 1_u64..=32 {
                let mut claimed = Vec::new();
                for part in 0..partitions {
                    let range_start = (part * file_size) / partitions;
                    let range_end = ((part + 1) * file_size) / partitions;
                    if let Some(morsel) = claim_morsel_from_offset_index(
                        0,
                        rg_rows,
                        rg_start,
                        rg_bytes,
                        &oi,
                        range_start,
                        range_end,
                    ) {
                        assert_eq!(morsel.row_group(), 0);
                        assert!(!morsel.is_empty());
                        claimed.push(morsel.rows());
                    }
                }

                // Verify exact partition of `0..rg_rows`: zero gaps, zero overlaps, ascending order.
                let mut cursor = 0_u64;
                for r in &claimed {
                    assert_eq!(
                        r.start, cursor,
                        "gap or overlap for rg_start={rg_start}, rg_bytes={rg_bytes}, \
                         file_size={file_size}, partitions={partitions}: {claimed:?}"
                    );
                    assert!(r.start < r.end);
                    cursor = r.end;
                }
                assert_eq!(
                    cursor, rg_rows,
                    "incomplete coverage for rg_start={rg_start}, rg_bytes={rg_bytes}, \
                     file_size={file_size}, partitions={partitions}: {claimed:?}"
                );
            }
        }
    }

    #[test]
    fn midpoint_fallback_partitions_cleanly() {
        let rg_start = 128_u64;
        let rg_bytes = 4_096_u64;
        let file_size = 5_000_u64;
        for partitions in 1_u64..=32 {
            let mut hits = 0_u32;
            for part in 0..partitions {
                let range_start = (part * file_size) / partitions;
                let range_end = ((part + 1) * file_size) / partitions;
                if midpoint_in_range(rg_start, rg_bytes, range_start, range_end) {
                    hits += 1;
                }
            }
            assert_eq!(
                hits, 1,
                "expected exactly 1 hit for {partitions} partitions"
            );
        }
    }
}
