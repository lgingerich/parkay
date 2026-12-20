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
use crate::filter::CompiledFilter;
use crate::filter::pipeline::row_group_pruned_by_stats;

/// Maximum uniform morsels emitted for a single row group (~1.5 MiB ceiling).
///
/// Bounds memory and loop iterations when planning uniform splits without an
/// `OffsetIndex` on large or untrusted row counts.
const MAX_UNIFORM_MORSELS_PER_ROW_GROUP: u64 = 65_536;

/// Maximum cumulative uniform morsels planned across all row groups in a single
/// `plan_morsels` call (~24 MiB ceiling).
const MAX_UNIFORM_MORSELS_TOTAL: u64 = 1_048_576;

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
    /// row ranges within `row_group` (e.g. from a `ParquetAccessPlan` or deletion vector).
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
        return plan_page_aligned_morsels_in_range(
            row_group,
            row_group_rows,
            0..row_group_rows,
            oi,
            target_rows,
        );
    }

    plan_uniform_morsels_in_range(row_group, 0..row_group_rows, target_rows)
}

fn plan_page_aligned_morsels_in_range(
    row_group: u32,
    row_group_rows: u64,
    rows: Range<u64>,
    oi: &OffsetIndex,
    target_rows: u64,
) -> Vec<RowGroupMorsel> {
    let locations = oi.locations();
    let mut morsels = Vec::new();
    let mut morsel_start = rows.start;

    for (page_idx, loc) in locations.iter().enumerate() {
        if loc.first_row_index() >= rows.end {
            break;
        }
        let page_end = locations
            .get(page_idx + 1)
            .map_or(row_group_rows, |next| {
                next.first_row_index().min(row_group_rows)
            })
            .min(rows.end);
        if page_end <= morsel_start {
            continue;
        }
        if page_end - morsel_start >= target_rows || page_end == rows.end {
            morsels.push(RowGroupMorsel::new(row_group, morsel_start..page_end));
            morsel_start = page_end;
            if morsel_start == rows.end {
                break;
            }
        }
    }

    if morsel_start < rows.end {
        morsels.push(RowGroupMorsel::new(row_group, morsel_start..rows.end));
    }

    morsels
}

fn plan_uniform_morsels_in_range(
    row_group: u32,
    rows: Range<u64>,
    target_rows: u64,
) -> Vec<RowGroupMorsel> {
    debug_assert!(target_rows > 0);
    let span_rows = rows.end.saturating_sub(rows.start);
    if span_rows == 0 {
        return Vec::new();
    }
    // Widen the chunk step if the requested target would exceed the per-row-group
    // ceiling so direct calls cannot panic with capacity overflow or OOM.
    let step = if span_rows.div_ceil(target_rows) > MAX_UNIFORM_MORSELS_PER_ROW_GROUP {
        span_rows.div_ceil(MAX_UNIFORM_MORSELS_PER_ROW_GROUP)
    } else {
        target_rows
    };
    let cap = usize::try_from(span_rows.div_ceil(step)).unwrap_or(0);
    let mut morsels = Vec::with_capacity(cap);
    let mut start = rows.start;
    while start < rows.end {
        let end = start.saturating_add(step).min(rows.end);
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

/// Sans-I/O classification of row groups intersecting a byte range.
pub(crate) struct ByteRangeClassification {
    pub(crate) planned: Vec<PlannedRowGroup>,
    pub(crate) pending_ranges: Vec<Range<u64>>,
    pub(crate) pruned_row_groups_statistics: u64,
}

/// Classifies row groups in `metadata` against the half-open byte range
/// `[range_start, range_end)`.
///
/// Row groups disjoint from the range, pruned by `filter`'s Stage 1 row-group statistics,
/// or fully contained in the range incur zero `OffsetIndex` I/O. Row groups partially
/// overlapping the range collect the driving column's `OffsetIndex` byte range so the caller
/// can fetch all pending indexes in one batch.
pub(crate) fn classify_row_groups_in_range(
    metadata: &Metadata,
    projected_leaf_cols: &[u32],
    range_start: u64,
    range_end: u64,
    file_size: u64,
    limits: &Limits,
    filter: Option<&CompiledFilter>,
) -> Result<ByteRangeClassification, ArrowError> {
    let rg_count = metadata.row_group_count();
    if rg_count == 0 || range_end <= range_start {
        return Ok(ByteRangeClassification {
            planned: Vec::new(),
            pending_ranges: Vec::new(),
            pruned_row_groups_statistics: 0,
        });
    }

    let needs_fallback_locations =
        (0..rg_count).any(|rg| metadata.row_group_file_offset(rg).is_none());
    let fallback_start_col = if needs_fallback_locations {
        pick_fallback_start_column(metadata, projected_leaf_cols)?
    } else {
        None
    };
    let fallback_start_facts = if let Some(col) = fallback_start_col {
        let cols = [col];
        let request = Request::new(Columns::Indices(&cols), 0..rg_count).with_location();
        let mut facts = ChunkFacts::new();
        metadata.extract(&request, &mut facts)?;
        Some(facts)
    } else {
        None
    };

    let fallback_storage = if projected_leaf_cols.is_empty() {
        first_accessible_column(metadata, 0)?.map(|col| [col])
    } else {
        None
    };
    let candidate_cols: &[u32] = if !projected_leaf_cols.is_empty() {
        projected_leaf_cols
    } else if let Some(ref cols) = fallback_storage {
        cols.as_slice()
    } else {
        &[]
    };

    let mut driving_facts = ChunkFacts::new();
    let mut filter_stats_facts = ChunkFacts::new();
    let mut planned = Vec::new();
    let mut pending_ranges = Vec::new();
    let mut pruned_row_groups_statistics = 0_u64;

    for rg in 0..rg_count {
        let rg_rows = metadata.row_group_row_count(rg).unwrap_or(0);
        if rg_rows == 0 {
            continue;
        }

        let (rg_start, rg_end, rg_bytes) =
            row_group_byte_span(metadata, rg, fallback_start_facts.as_ref(), file_size);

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

        // Skip row groups already proven empty by an attached static filter's Stage 1
        // statistics before issuing any driving `OffsetIndex` I/O. Attribute the pruned
        // row group to the single partition owning its midpoint so tiled scans count it once.
        if let Some(compiled) = filter
            && row_group_pruned_by_stats(compiled, metadata, rg, rg_rows, &mut filter_stats_facts)?
        {
            if midpoint_in_range(rg_start, rg_bytes, range_start, range_end) {
                pruned_row_groups_statistics = pruned_row_groups_statistics.saturating_add(1);
            }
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

    Ok(ByteRangeClassification {
        planned,
        pending_ranges,
        pruned_row_groups_statistics,
    })
}

fn row_group_byte_span(
    metadata: &Metadata,
    rg: u32,
    fallback_start_facts: Option<&ChunkFacts>,
    file_size: u64,
) -> (u64, u64, u64) {
    let rg_start = metadata
        .row_group_file_offset(rg)
        .or_else(|| {
            fallback_start_facts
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
    (rg_start, rg_end, rg_bytes)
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
    Ready(Vec<RowGroupMorsel>),
    Whole(RowGroupMorsel),
    Uniform {
        rg: u32,
        rows: Range<u64>,
    },
    PendingOffsetIndex {
        rg: u32,
        col: u32,
        rg_rows: u64,
        rows: Range<u64>,
    },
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
    let (entries, preloaded) = collect_selection_entries(metadata, selection)?;
    if entries.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }

    let sample_rg = entries[0].0;
    let fallback_storage = if projected_leaf_cols.is_empty() {
        first_accessible_column(metadata, sample_rg)?.map(|col| [col])
    } else {
        None
    };
    let candidate_cols: &[u32] = if !projected_leaf_cols.is_empty() {
        projected_leaf_cols
    } else if let Some(ref cols) = fallback_storage {
        cols.as_slice()
    } else {
        &[]
    };

    let mut driving_facts = ChunkFacts::new();
    let mut groups = Vec::with_capacity(entries.len());
    let mut pending_ranges = Vec::new();
    let mut uniform_morsels_total = 0_u64;

    for (rg, rows) in entries {
        let rg_rows = metadata.row_group_row_count(rg).unwrap_or(0);
        if rg_rows == 0 {
            continue;
        }
        // Row groups exceeding `u32::MAX` rows cannot be represented as sub-row-group
        // bitmasks in `resolve_morsels`. Keep whole row groups intact so `plan_morsels`
        // round-trips into `with_morsels().build()` and never overflows uniform splitting.
        if rg_rows > u64::from(u32::MAX) {
            if rows.start == 0 && rows.end == rg_rows {
                groups.push(PlannedMorselGroup::Whole(RowGroupMorsel::whole(
                    rg, rg_rows,
                )));
                continue;
            }
            return Err(ArrowError::InvalidRowSelection {
                reason: format!("row group {rg} row count {rg_rows} exceeds u32::MAX"),
            });
        }

        let span_rows = rows.end - rows.start;
        if target_rows == 0 || target_rows >= span_rows {
            groups.push(PlannedMorselGroup::Whole(RowGroupMorsel::new(rg, rows)));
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
            if let Some(oi) = preloaded.and_then(|map| map.get(&(rg, col))) {
                let planned = plan_morsels_with_offset_index(
                    rg,
                    rg_rows,
                    rows,
                    oi,
                    target_rows,
                    &mut uniform_morsels_total,
                )?;
                groups.push(PlannedMorselGroup::Ready(planned));
            } else {
                pending_ranges.push(oi_range);
                groups.push(PlannedMorselGroup::PendingOffsetIndex {
                    rg,
                    col,
                    rg_rows,
                    rows,
                });
            }
        } else {
            check_uniform_morsel_budget(rg, span_rows, target_rows, &mut uniform_morsels_total)?;
            groups.push(PlannedMorselGroup::Uniform { rg, rows });
        }
    }

    Ok((groups, pending_ranges))
}

type SelectionEntries<'a> = (
    Vec<(u32, Range<u64>)>,
    Option<&'a HashMap<(u32, u32), OffsetIndex>>,
);

fn collect_selection_entries<'a>(
    metadata: &Metadata,
    selection: &'a RowGroupSelection,
) -> Result<SelectionEntries<'a>, ArrowError> {
    let rg_count = metadata.row_group_count();
    match selection {
        RowGroupSelection::All => Ok((
            (0..rg_count)
                .filter_map(|rg| {
                    let rg_rows = metadata.row_group_row_count(rg).unwrap_or(0);
                    (rg_rows > 0).then_some((rg, 0..rg_rows))
                })
                .collect(),
            None,
        )),
        RowGroupSelection::RowGroups(rgs) => {
            let mut out = Vec::with_capacity(rgs.len());
            for &rg in rgs {
                let Some(rg_rows) = metadata.row_group_row_count(rg) else {
                    return Err(ArrowError::InvalidRowGroup {
                        index: rg,
                        row_group_count: rg_count,
                    });
                };
                if rg_rows > 0 {
                    out.push((rg, 0..rg_rows));
                }
            }
            Ok((out, None))
        }
        RowGroupSelection::Morsels {
            morsels,
            preloaded_offset_indexes,
            ..
        } => {
            let mut out = Vec::with_capacity(morsels.len());
            for morsel in morsels {
                let rg = morsel.row_group();
                let Some(rg_rows) = metadata.row_group_row_count(rg) else {
                    return Err(ArrowError::InvalidRowGroup {
                        index: rg,
                        row_group_count: rg_count,
                    });
                };
                let mut prev_end = 0_u64;
                for range in morsel.row_ranges() {
                    if range.start > range.end {
                        return Err(ArrowError::InvalidRowSelection {
                            reason: format!(
                                "morsel row range {}..{} is inverted for row group {rg}",
                                range.start, range.end
                            ),
                        });
                    }
                    if range.end > rg_rows {
                        return Err(ArrowError::InvalidRowSelection {
                            reason: format!(
                                "morsel row range {}..{} exceeds row group {rg} row count {rg_rows}",
                                range.start, range.end
                            ),
                        });
                    }
                    if range.start < prev_end {
                        return Err(ArrowError::InvalidRowSelection {
                            reason: format!(
                                "morsel row range {}..{} overlaps or is out of order after {prev_end} for row group {rg}",
                                range.start, range.end
                            ),
                        });
                    }
                    prev_end = range.end;
                    if range.start == range.end {
                        continue;
                    }
                    out.push((rg, range.clone()));
                }
            }
            Ok((out, Some(preloaded_offset_indexes)))
        }
    }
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
    let mut uniform_morsels_total = 0_u64;

    for group in groups {
        match group {
            PlannedMorselGroup::Ready(ready) => morsels.extend(ready),
            PlannedMorselGroup::Whole(morsel) => morsels.push(morsel),
            PlannedMorselGroup::Uniform { rg, rows } => {
                let span_rows = rows.end.saturating_sub(rows.start);
                check_uniform_morsel_budget(
                    rg,
                    span_rows,
                    target_rows,
                    &mut uniform_morsels_total,
                )?;
                morsels.extend(plan_uniform_morsels_in_range(rg, rows, target_rows));
            }
            PlannedMorselGroup::PendingOffsetIndex {
                rg,
                col,
                rg_rows,
                rows,
            } => {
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
                let planned = plan_morsels_with_offset_index(
                    rg,
                    rg_rows,
                    rows,
                    &oi,
                    target_rows,
                    &mut uniform_morsels_total,
                )?;
                morsels.extend(planned);
            }
        }
    }

    Ok(morsels)
}

fn plan_morsels_with_offset_index(
    rg: u32,
    rg_rows: u64,
    rows: Range<u64>,
    oi: &OffsetIndex,
    target_rows: u64,
    uniform_morsels_total: &mut u64,
) -> Result<Vec<RowGroupMorsel>, ArrowError> {
    if oi
        .locations()
        .first()
        .is_some_and(|first| first.first_row_index() == 0)
    {
        return Ok(plan_page_aligned_morsels_in_range(
            rg,
            rg_rows,
            rows,
            oi,
            target_rows,
        ));
    }
    let span_rows = rows.end.saturating_sub(rows.start);
    check_uniform_morsel_budget(rg, span_rows, target_rows, uniform_morsels_total)?;
    Ok(plan_uniform_morsels_in_range(rg, rows, target_rows))
}

fn check_uniform_morsel_budget(
    rg: u32,
    span_rows: u64,
    target_rows: u64,
    uniform_morsels_total: &mut u64,
) -> Result<(), ArrowError> {
    debug_assert!(target_rows > 0);
    let count = span_rows.div_ceil(target_rows);
    if count > MAX_UNIFORM_MORSELS_PER_ROW_GROUP {
        return Err(ArrowError::InvalidRowSelection {
            reason: format!(
                "uniform morsel plan for row group {rg} ({span_rows} rows, target \
                 {target_rows}) requires {count} morsels, exceeding per-row-group limit \
                 of {MAX_UNIFORM_MORSELS_PER_ROW_GROUP}"
            ),
        });
    }
    let next_total = uniform_morsels_total.saturating_add(count);
    if next_total > MAX_UNIFORM_MORSELS_TOTAL {
        return Err(ArrowError::InvalidRowSelection {
            reason: format!(
                "uniform morsel plan requires {next_total} total morsels, exceeding \
                 limit of {MAX_UNIFORM_MORSELS_TOTAL}"
            ),
        });
    }
    *uniform_morsels_total = next_total;
    Ok(())
}

#[cfg(feature = "encryption")]
const fn is_inaccessible_column_key(err: &parkay::errors::ExtractError) -> bool {
    matches!(
        err,
        parkay::errors::ExtractError::ColumnChunk {
            source: parkay::errors::FooterError::Crypto(
                parkay::errors::CryptoError::MissingColumnKey
                    | parkay::errors::CryptoError::KeyRetrievalFailed
            ),
            ..
        }
    )
}

/// Picks a deterministic column whose start offset approximates `RowGroup.file_offset`
/// when the footer omits it.
///
/// For encrypted files, avoids unprojected columns so per-column encryption on column 0
/// never fails a query that only projects other columns.
#[cfg_attr(
    not(feature = "encryption"),
    expect(
        clippy::unnecessary_wraps,
        reason = "encryption feature checks column decryptors and propagates ExtractError"
    )
)]
fn pick_fallback_start_column(
    metadata: &Metadata,
    projected_leaf_cols: &[u32],
) -> Result<Option<u32>, ArrowError> {
    if metadata.column_count() == 0 || metadata.row_group_count() == 0 {
        return Ok(None);
    }
    #[cfg(feature = "encryption")]
    if metadata.is_encrypted() {
        if let Some(min_projected) = projected_leaf_cols.iter().copied().min() {
            return Ok(Some(min_projected));
        }
        return first_accessible_column(metadata, 0);
    }
    let _ = projected_leaf_cols;
    Ok(Some(0))
}

/// Returns the first leaf column in `metadata` whose metadata can be accessed in
/// `sample_rg`, skipping encrypted columns whose per-column keys were not granted.
#[cfg_attr(
    not(feature = "encryption"),
    expect(
        clippy::unnecessary_wraps,
        reason = "encryption feature checks column decryptors and propagates ExtractError"
    )
)]
fn first_accessible_column(metadata: &Metadata, sample_rg: u32) -> Result<Option<u32>, ArrowError> {
    let col_count = metadata.column_count();
    if col_count == 0 {
        return Ok(None);
    }
    #[cfg(feature = "encryption")]
    if metadata.is_encrypted() {
        for col in 0..col_count {
            match metadata.column_decryptor(sample_rg, col) {
                Ok(_) => return Ok(Some(col)),
                Err(err) if is_inaccessible_column_key(&err) => {}
                Err(err) => return Err(err.into()),
            }
        }
        return Ok(None);
    }
    let _ = sample_rg;
    Ok(Some(0))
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

    fn write_zigzag_i32(out: &mut Vec<u8>, value: i32) {
        let encoded = ((value << 1) ^ (value >> 31)).cast_unsigned();
        write_varint(out, u64::from(encoded));
    }

    fn write_string(out: &mut Vec<u8>, s: &str) {
        write_varint(out, s.len() as u64);
        out.extend_from_slice(s.as_bytes());
    }

    /// Builds a minimal valid Parquet file declaring a single row group with `num_rows`.
    fn make_forged_row_count_parquet(num_rows: i64) -> bytes::Bytes {
        let mut footer = Vec::new();
        // FileMetaData field 1: version (i32) = 1
        footer.push(0x15);
        write_zigzag_i32(&mut footer, 1);
        // Field 2: schema (list<struct>, len 2)
        footer.push(0x19);
        footer.push(0x2C);
        // SchemaElement 0 (root): field 4 name = "schema", field 5 num_children = 1
        footer.push(0x48);
        write_string(&mut footer, "schema");
        footer.push(0x15);
        write_zigzag_i32(&mut footer, 1);
        footer.push(0x00);
        // SchemaElement 1 (leaf): field 1 type = INT32(1), field 3 repetition = REQUIRED(0), field 4 name = "a"
        footer.push(0x15);
        write_zigzag_i32(&mut footer, 1);
        footer.push(0x25);
        write_zigzag_i32(&mut footer, 0);
        footer.push(0x18);
        write_string(&mut footer, "a");
        footer.push(0x00);
        // Field 3: num_rows (i64)
        footer.push(0x16);
        write_zigzag_i64(&mut footer, num_rows);
        // Field 4: row_groups (list<struct>, len 1)
        footer.push(0x19);
        footer.push(0x1C);
        // RowGroup field 1: columns (list<struct>, len 1)
        footer.push(0x19);
        footer.push(0x1C);
        // ColumnChunk field 2: file_offset (i64) = 4
        footer.push(0x26);
        write_zigzag_i64(&mut footer, 4);
        // ColumnChunk field 3: meta_data (struct)
        footer.push(0x1C);
        // ColumnMetaData field 1: type = INT32(1)
        footer.push(0x15);
        write_zigzag_i32(&mut footer, 1);
        // Field 2: encodings (list<i32>, len 1) = [PLAIN(0)]
        footer.push(0x19);
        footer.push(0x15);
        write_zigzag_i32(&mut footer, 0);
        // Field 3: path_in_schema (list<string>, len 1) = ["a"]
        footer.push(0x19);
        footer.push(0x18);
        write_string(&mut footer, "a");
        // Field 4: codec = UNCOMPRESSED(0)
        footer.push(0x15);
        write_zigzag_i32(&mut footer, 0);
        // Field 5: num_values (i64)
        footer.push(0x16);
        write_zigzag_i64(&mut footer, num_rows);
        // Field 6: total_uncompressed_size (i64) = 0
        footer.push(0x16);
        write_zigzag_i64(&mut footer, 0);
        // Field 7: total_compressed_size (i64) = 0
        footer.push(0x16);
        write_zigzag_i64(&mut footer, 0);
        // Field 9 (delta 2): data_page_offset (i64) = 4
        footer.push(0x26);
        write_zigzag_i64(&mut footer, 4);
        // Stop ColumnMetaData
        footer.push(0x00);
        // Stop ColumnChunk
        footer.push(0x00);
        // RowGroup field 2: total_byte_size (i64) = 0
        footer.push(0x16);
        write_zigzag_i64(&mut footer, 0);
        // RowGroup field 3: num_rows (i64)
        footer.push(0x16);
        write_zigzag_i64(&mut footer, num_rows);
        // Stop RowGroup
        footer.push(0x00);
        // Stop FileMetaData
        footer.push(0x00);

        let mut file = Vec::with_capacity(4 + footer.len() + 8);
        file.extend_from_slice(b"PAR1");
        file.extend_from_slice(&footer);
        file.extend_from_slice(&u32::try_from(footer.len()).unwrap().to_le_bytes());
        file.extend_from_slice(b"PAR1");
        bytes::Bytes::from(file)
    }

    fn make_multi_page_parquet(row_count: usize, page_rows: usize) -> bytes::Bytes {
        use std::sync::Arc;

        use arrow_array::{Int32Array, RecordBatch};
        use arrow_schema::{DataType, Field, Schema};
        use parquet::arrow::ArrowWriter;
        use parquet::file::properties::{EnabledStatistics, WriterProperties};

        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let values: Vec<i32> = (0..i32::try_from(row_count).unwrap()).collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int32Array::from(values))],
        )
        .unwrap();

        let props = WriterProperties::builder()
            .set_data_page_row_count_limit(page_rows)
            .set_write_batch_size(page_rows)
            .set_statistics_enabled(EnabledStatistics::Page)
            .build();
        let mut buf = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut buf, schema, Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        bytes::Bytes::from(buf)
    }

    #[test]
    fn plan_morsels_handles_row_counts_exceeding_u32_max_without_panic() {
        use crate::ParquetRecordBatchReaderBuilder;

        for forged_rows in [i64::MAX, i64::from(u32::MAX) + 100] {
            let bytes = make_forged_row_count_parquet(forged_rows);
            let builder = ParquetRecordBatchReaderBuilder::try_new(bytes).unwrap();
            let morsels = builder.plan_morsels(65_536).unwrap();
            let expected_rows = forged_rows.cast_unsigned();
            assert_eq!(morsels, vec![RowGroupMorsel::whole(0, expected_rows)]);

            // Must round-trip cleanly into `with_morsels().build()`.
            let _reader = builder.with_morsels(morsels).build().unwrap();
        }
    }

    #[test]
    fn plan_row_group_morsels_caps_uniform_morsels_on_huge_row_count() {
        let huge = i64::MAX.cast_unsigned();
        let morsels = plan_row_group_morsels(0, huge, None, 65_536);
        assert_ne!(morsels.len(), 0);
        assert!(u64::try_from(morsels.len()).unwrap() <= super::MAX_UNIFORM_MORSELS_PER_ROW_GROUP);
        assert_eq!(morsels.first().unwrap().rows().start, 0);
        assert_eq!(morsels.last().unwrap().rows().end, huge);
        for pair in morsels.windows(2) {
            assert_eq!(pair[0].rows().end, pair[1].rows().start);
        }
    }

    #[test]
    fn plan_morsels_rejects_excessive_uniform_morsel_count() {
        use crate::{ArrowError, ParquetRecordBatchReaderBuilder};

        let bytes = make_forged_row_count_parquet(i64::from(u32::MAX));
        let builder = ParquetRecordBatchReaderBuilder::try_new(bytes).unwrap();
        let err = builder.plan_morsels(1).unwrap_err();
        assert!(
            matches!(err, ArrowError::InvalidRowSelection { .. }),
            "expected InvalidRowSelection, got {err:?}"
        );
    }

    #[test]
    fn plan_morsels_preserves_sub_row_group_morsels_and_validates_bounds() {
        use crate::{ArrowError, ParquetRecordBatchReaderBuilder};

        let bytes = make_multi_page_parquet(1_000, 100);
        let builder = ParquetRecordBatchReaderBuilder::try_new(bytes.clone()).unwrap();

        // Sub-row-group morsel must be split strictly within its bounds, not expanded to 0..1000.
        let planned = builder
            .with_morsels([RowGroupMorsel::new(0, 200..700)])
            .plan_morsels(150)
            .unwrap();
        assert_ne!(planned.len(), 0);
        assert_eq!(planned.first().unwrap().rows().start, 200);
        assert_eq!(planned.last().unwrap().rows().end, 700);
        for pair in planned.windows(2) {
            assert_eq!(pair[0].rows().end, pair[1].rows().start);
        }

        // Empty morsels are skipped.
        let empty = ParquetRecordBatchReaderBuilder::try_new(bytes.clone())
            .unwrap()
            .with_morsels([RowGroupMorsel::new(0, 100..100)])
            .plan_morsels(50)
            .unwrap();
        assert_eq!(empty, Vec::new());

        // Inverted range is rejected.
        let inverted = ParquetRecordBatchReaderBuilder::try_new(bytes.clone())
            .unwrap()
            .with_morsels([RowGroupMorsel::new(
                0,
                std::ops::Range {
                    start: 300,
                    end: 100,
                },
            )])
            .plan_morsels(50)
            .unwrap_err();
        assert!(matches!(inverted, ArrowError::InvalidRowSelection { .. }));

        // Out-of-bounds range is rejected.
        let oob = ParquetRecordBatchReaderBuilder::try_new(bytes.clone())
            .unwrap()
            .with_morsels([RowGroupMorsel::new(0, 500..1_001)])
            .plan_morsels(50)
            .unwrap_err();
        assert!(matches!(oob, ArrowError::InvalidRowSelection { .. }));

        // Composing `with_byte_range` partitions + `plan_morsels` partitions 0..1000 with
        // zero duplicates and zero gaps.
        let file_size = bytes.len() as u64;
        let half = file_size / 2;
        let left = ParquetRecordBatchReaderBuilder::try_new(bytes.clone())
            .unwrap()
            .with_byte_range(0..half)
            .unwrap()
            .plan_morsels(150)
            .unwrap();
        let right = ParquetRecordBatchReaderBuilder::try_new(bytes)
            .unwrap()
            .with_byte_range(half..file_size)
            .unwrap()
            .plan_morsels(150)
            .unwrap();
        let mut cursor = 0_u64;
        for m in left.into_iter().chain(right) {
            assert_eq!(m.row_group(), 0);
            assert_eq!(m.rows().start, cursor);
            assert!(m.rows().start < m.rows().end);
            cursor = m.rows().end;
        }
        assert_eq!(cursor, 1_000);
    }

    #[cfg(feature = "encryption")]
    #[test]
    fn byte_range_and_plan_morsels_skip_inaccessible_encrypted_column_zero() {
        use std::path::PathBuf;

        use parkay::crypto::{AesKey, FileDecryptionProperties};

        use crate::{ParquetRecordBatchReaderBuilder, Projection};

        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/parquet-testing/data/aes256/encrypt_columns_and_footer.parquet.encrypted");
        let bytes = bytes::Bytes::from(std::fs::read(&path).unwrap());

        // Grant footer key and column 1 (`int32_field`) key, deliberately omitting column 0
        // (`boolean_field`) so accessing column 0 would fail with `MissingColumnKey`.
        let props = FileDecryptionProperties::new()
            .with_footer_key(AesKey::try_from(&b"01234567890123456789012345678901"[..]).unwrap())
            .with_column_key(
                "int32_field",
                AesKey::try_from(&b"12345678901234567890123456789015"[..]).unwrap(),
            );

        let file_size = bytes.len() as u64;
        let half = file_size / 2;
        let col1_projection = Projection::names(["int32_field"]);
        let empty_projection = Projection::columns([]);

        // Projected query on column 1: `with_byte_range` + `plan_morsels` must not touch column 0.
        let mut total_rows = 0_u64;
        for range in [0..half, half..file_size] {
            let builder = ParquetRecordBatchReaderBuilder::try_new_with_options(
                bytes.clone(),
                crate::ArrowReaderOptions::new().with_decryption_properties(props.clone()),
            )
            .unwrap()
            .with_projection(&col1_projection)
            .unwrap()
            .with_byte_range(range)
            .unwrap();
            let morsels = builder.plan_morsels(10).unwrap();
            let part_rows: u64 = morsels.iter().map(RowGroupMorsel::row_count).sum();
            total_rows += part_rows;
            let batches: Vec<_> = builder
                .with_morsels(morsels)
                .build()
                .unwrap()
                .collect::<Result<_, _>>()
                .unwrap();
            let read_rows: usize = batches.iter().map(arrow_array::RecordBatch::num_rows).sum();
            assert_eq!(u64::try_from(read_rows).unwrap(), part_rows);
        }
        assert_eq!(total_rows, 50);

        // Empty projection (`COUNT(*)`): `with_byte_range` + `plan_morsels` must skip
        // inaccessible column 0 and fall back cleanly to an accessible column.
        let mut count_rows = 0_u64;
        for range in [0..half, half..file_size] {
            let builder = ParquetRecordBatchReaderBuilder::try_new_with_options(
                bytes.clone(),
                crate::ArrowReaderOptions::new().with_decryption_properties(props.clone()),
            )
            .unwrap()
            .with_projection(&empty_projection)
            .unwrap()
            .with_byte_range(range)
            .unwrap();
            let morsels = builder.plan_morsels(10).unwrap();
            for m in &morsels {
                count_rows += m.row_count();
            }
        }
        assert_eq!(count_rows, 50);

        // Footer-only key (NO column keys granted at all): empty projection still succeeds.
        let footer_only = FileDecryptionProperties::new()
            .with_footer_key(AesKey::try_from(&b"01234567890123456789012345678901"[..]).unwrap());
        let builder = ParquetRecordBatchReaderBuilder::try_new_with_options(
            bytes,
            crate::ArrowReaderOptions::new().with_decryption_properties(footer_only),
        )
        .unwrap()
        .with_projection(&empty_projection)
        .unwrap()
        .with_byte_range(0..file_size)
        .unwrap();
        let morsels = builder.plan_morsels(10).unwrap();
        let footer_only_rows: u64 = morsels.iter().map(RowGroupMorsel::row_count).sum();
        assert_eq!(footer_only_rows, 50);
    }
}
