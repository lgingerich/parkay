//! Synchronous 4-stage row-group filtering pipeline driven by [`ChunkReader`]:
//!
//! 1. **Row-group statistics pruning** via `ColumnPruner::prune_row_group` (zero I/O).
//! 2. **Bloom filter pruning** via `ColumnPruner::prune_bloom` for `Eq`/`In` predicates.
//! 3. **Page-index pruning** via `ColumnPruner::prune_pages` (`ColumnIndex` + `OffsetIndex`).
//! 4. **Late-materialization row-level filtering** via `ColumnReader::filter` /
//!    `ColumnReader::filter_indexed` on filter columns only.

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use bytes::Bytes;
use parkay::Limits;
use parkay::column::{
    Chunk, ChunkBytes, Codecs, ColumnReader, ReadOptions, RowSelectionMut, Stopped,
};
use parkay::errors::IndexError;
use parkay::metadata::{
    ChunkFacts, ChunkSlot, Columns, Metadata, Request, Schema as ParquetSchema,
};
use parkay::pruning::{
    BloomFilter, BloomFilterHeader, ColumnIndex, OffsetIndex, PageSelection, PruneResult,
};

use super::ChunkReader;
use crate::ArrowError;
use crate::array::eval::supports_arrow_eval;
use crate::filter::{CompiledFilter, FilterPredicate};
use crate::schema::ArrowSchemaPlan;

/// Initial prefix bytes fetched when probing a pre-Parquet-2.10 Bloom filter that omits
/// `bloom_filter_length` in column metadata.
const BLOOM_HEADER_PROBE_BYTES: u64 = 64;

/// Reusable scratch buffers for pruning and filtering row groups without per-RG allocations.
struct FilterScratch {
    facts: ChunkFacts,
    column_index: ColumnIndex,
    page_selection: PageSelection,
    codecs: Codecs,
    reader: ColumnReader,
}

impl FilterScratch {
    pub(super) fn new() -> Self {
        Self {
            facts: ChunkFacts::new(),
            column_index: ColumnIndex::new(),
            page_selection: PageSelection::new(),
            codecs: Codecs::new(),
            reader: ColumnReader::new(),
        }
    }
}

/// Active compiled filter paired with its reusable per-reader scratch buffers.
pub(super) struct ActiveFilter {
    compiled: CompiledFilter,
    /// Per-`CompiledFilter::columns` flag indicating whether Stage 4 evaluation is deferred
    /// to batch-synchronous Stage 4b in `RowGroupDecoder` (projected, supported leaf).
    deferred: Vec<bool>,
    scratch: FilterScratch,
    verify_checksums: bool,
}

impl ActiveFilter {
    pub(super) fn new(
        compiled: CompiledFilter,
        plan: &ArrowSchemaPlan,
        parquet_schema: &ParquetSchema,
        verify_checksums: bool,
    ) -> Self {
        let deferred = compiled
            .columns
            .iter()
            .map(|col| {
                plan.leaves()
                    .iter()
                    .find(|leaf| leaf.column_index == col.column_index)
                    .is_some_and(|leaf| {
                        parquet_schema
                            .column(col.column_index)
                            .is_some_and(|node| supports_arrow_eval(leaf, node))
                    })
            })
            .collect();
        Self {
            compiled,
            deferred,
            scratch: FilterScratch::new(),
            verify_checksums,
        }
    }

    pub(super) fn evaluate<R: ChunkReader>(
        &mut self,
        reader: &R,
        metadata: &Metadata,
        parquet_schema: &ParquetSchema,
        row_group_index: u32,
        limits: &Limits,
    ) -> Result<RowGroupFilterOutcome, ArrowError> {
        evaluate_row_group(
            &self.compiled,
            &self.deferred,
            reader,
            metadata,
            parquet_schema,
            row_group_index,
            limits,
            self.verify_checksums,
            &mut self.scratch,
        )
    }
}

/// Per-row-group filter plan produced by Stages 1–4a for [`RowGroupDecoder`].
#[derive(Default)]
pub(super) struct RowGroupFilterPlan {
    pub(super) selection: Option<Vec<u8>>,
    pub(super) prefetched_chunks: HashMap<u32, (u64, Bytes)>,
    pub(super) offset_indexes: HashMap<u32, OffsetIndex>,
    pub(super) deferred_filters: Vec<(u32, Vec<FilterPredicate>)>,
}

/// Result of running Stages 1–4a filtering on one row group.
pub(super) enum RowGroupFilterOutcome {
    /// Zero rows in this row group can match; skip fetching projected columns entirely.
    Skip,
    /// One or more rows survived Stages 1–4a; decode according to the returned plan.
    Decode(RowGroupFilterPlan),
}

/// Explicit per-predicate evaluation state across Stages 1–4 within one row group.
enum PredicateState {
    /// Already satisfied for every surviving row in the selection (no Stage 4 work needed).
    Resolved,
    /// Must evaluate on all rows currently selected in the row-group selection bitmask.
    EvalAllSelected,
    /// Must evaluate only on `MayMatch` pages recorded in this mask, bypassing `AllMatch`
    /// pages without decompressing them.
    EvalMasked(Vec<u8>),
}

impl PredicateState {
    const fn needs_eval(&self) -> bool {
        !matches!(self, Self::Resolved)
    }
}

/// Evaluates `filter` against row group `row_group_index` using Stages 1–4.
#[expect(
    clippy::too_many_arguments,
    reason = "will be unified into RowGroupFilterCtx in structural pass"
)]
fn evaluate_row_group<R: ChunkReader>(
    filter: &CompiledFilter,
    deferred: &[bool],
    reader: &R,
    metadata: &Metadata,
    parquet_schema: &ParquetSchema,
    row_group_index: u32,
    limits: &Limits,
    verify_checksums: bool,
    scratch: &mut FilterScratch,
) -> Result<RowGroupFilterOutcome, ArrowError> {
    let Some(rg_rows) = metadata.row_group_row_count(row_group_index) else {
        return Err(ArrowError::InvalidRowGroup {
            index: row_group_index,
            row_group_count: metadata.row_group_count(),
        });
    };
    if rg_rows == 0 {
        return Ok(RowGroupFilterOutcome::Skip);
    }
    let Ok(rg_rows_u32) = u32::try_from(rg_rows) else {
        return Err(ArrowError::InvalidRowSelection {
            reason: format!("row group has {rg_rows} rows, exceeding u32::MAX for filtering"),
        });
    };

    let request = Request::new(
        Columns::Indices(&filter.column_indices),
        row_group_index..row_group_index + 1,
    )
    .with_location()
    .with_statistics()
    .with_page_index_locations()
    .with_bloom_filter_locations();
    metadata.extract(&request, &mut scratch.facts)?;

    // Stage 1: Row-group statistics pruning (zero I/O).
    let Some(mut states) = stage_row_group_stats(filter, metadata, rg_rows, &scratch.facts) else {
        return Ok(RowGroupFilterOutcome::Skip);
    };
    if states.iter().all(|s| !s.needs_eval()) {
        return Ok(RowGroupFilterOutcome::Decode(RowGroupFilterPlan::default()));
    }

    // Stage 2: Bloom filter pruning (tiny I/O, only for remaining Eq / In predicates).
    if !stage_bloom_filters(filter, &states, reader, &scratch.facts, limits)? {
        return Ok(RowGroupFilterOutcome::Skip);
    }

    // Initialize the row-group selection bitmask (all 1s).
    let byte_len = (rg_rows_u32 as usize).div_ceil(8);
    let mut selection_bytes = vec![0_u8; byte_len];
    {
        let mut sel = RowSelectionMut::new(&mut selection_bytes, rg_rows_u32)?;
        sel.fill(true);
    }

    // Stage 3: Page-index pruning (`ColumnIndex` + `OffsetIndex`).
    let mut offset_indexes: HashMap<u32, OffsetIndex> = HashMap::new();
    if !stage_page_indexes(
        filter,
        deferred,
        &mut states,
        reader,
        rg_rows,
        rg_rows_u32,
        limits,
        scratch,
        &mut selection_bytes,
        &mut offset_indexes,
    )? {
        return Ok(RowGroupFilterOutcome::Skip);
    }

    // Stage 4a: Late-materialization row-level filtering on non-deferred (non-projected)
    // filter columns only; projected filter columns are deferred to batch-synchronous
    // Stage 4b in `RowGroupDecoder` to avoid double decompression.
    let mut prefetched_chunks: HashMap<u32, (u64, Bytes)> = HashMap::new();
    if !stage_row_level_filter(
        filter,
        deferred,
        &states,
        reader,
        parquet_schema,
        rg_rows,
        rg_rows_u32,
        limits,
        verify_checksums,
        scratch,
        &offset_indexes,
        &mut selection_bytes,
        &mut prefetched_chunks,
    )? {
        return Ok(RowGroupFilterOutcome::Skip);
    }

    let deferred_filters = collect_deferred_filters(filter, deferred, &states);
    let final_sel = RowSelectionMut::new(&mut selection_bytes, rg_rows_u32)?;
    let selection = if final_sel.all_selected() {
        None
    } else {
        Some(selection_bytes)
    };
    Ok(RowGroupFilterOutcome::Decode(RowGroupFilterPlan {
        selection,
        prefetched_chunks,
        offset_indexes,
        deferred_filters,
    }))
}

/// Groups remaining unresolved predicates on deferred columns by leaf column index,
/// preserving predicate order.
fn collect_deferred_filters(
    filter: &CompiledFilter,
    deferred: &[bool],
    states: &[PredicateState],
) -> Vec<(u32, Vec<FilterPredicate>)> {
    let mut grouped: Vec<(u32, Vec<FilterPredicate>)> = Vec::new();
    for (compiled, state) in filter.predicates.iter().zip(states) {
        if !state.needs_eval() || !deferred[compiled.column_pos] {
            continue;
        }
        let col_idx = filter.columns[compiled.column_pos].column_index;
        if let Some((_, preds)) = grouped.iter_mut().find(|(c, _)| *c == col_idx) {
            preds.push(compiled.predicate.clone());
        } else {
            grouped.push((col_idx, vec![compiled.predicate.clone()]));
        }
    }
    grouped
}

/// Stage 1: evaluates every predicate against row-group statistics; returns `None` if any
/// predicate excludes the entire row group.
fn stage_row_group_stats(
    filter: &CompiledFilter,
    metadata: &Metadata,
    rg_rows: u64,
    facts: &ChunkFacts,
) -> Option<Vec<PredicateState>> {
    let mut states: Vec<PredicateState> = Vec::with_capacity(filter.predicates.len());
    for compiled in &filter.predicates {
        let slot = ChunkSlot {
            row_group: 0,
            column: compiled.column_pos as u32,
        };
        let pruner = &filter.columns[compiled.column_pos].pruner;
        let outcome = if let Some(stats) = facts.statistics(slot) {
            compiled
                .predicate
                .with_borrowed(|pred| pruner.prune_row_group(stats, metadata, rg_rows, pred))
        } else {
            PruneResult::MayMatch
        };
        match outcome {
            PruneResult::Exclude => return None,
            PruneResult::AllMatch => states.push(PredicateState::Resolved),
            PruneResult::MayMatch => states.push(PredicateState::EvalAllSelected),
        }
    }
    Some(states)
}

/// Stage 2: evaluates remaining `Eq`/`In` predicates against Bloom filters; returns
/// `Ok(false)` if any Bloom filter proves the row group cannot match.
fn stage_bloom_filters<R: ChunkReader>(
    filter: &CompiledFilter,
    states: &[PredicateState],
    reader: &R,
    facts: &ChunkFacts,
    limits: &Limits,
) -> Result<bool, ArrowError> {
    let mut bloom_cache: HashMap<usize, Option<Bytes>> = HashMap::new();
    for (compiled, state) in filter.predicates.iter().zip(states) {
        if !state.needs_eval() || !compiled.predicate.supports_bloom() {
            continue;
        }
        let col_pos = compiled.column_pos;
        let slot = ChunkSlot {
            row_group: 0,
            column: col_pos as u32,
        };
        let bloom_bytes = if let Some(cached) = bloom_cache.get(&col_pos) {
            cached.as_ref()
        } else {
            let fetched = if let Some(loc) = facts.bloom_filter_location(slot) {
                Some(fetch_bloom_bytes(reader, loc.offset(), loc.size(), limits)?)
            } else {
                None
            };
            bloom_cache.insert(col_pos, fetched);
            bloom_cache.get(&col_pos).and_then(Option::as_ref)
        };
        if let Some(bytes) = bloom_bytes {
            let bloom = BloomFilter::decode(bytes, limits)?;
            let pruner = &filter.columns[col_pos].pruner;
            let outcome = compiled
                .predicate
                .with_borrowed(|pred| pruner.prune_bloom(&bloom, pred));
            if outcome == PruneResult::Exclude {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// Stage 3: evaluates remaining predicates against page indexes (`ColumnIndex` +
/// `OffsetIndex`), clearing excluded page row ranges in `selection_bytes` and recording
/// `MayMatch` masks where `AllMatch` pages can be bypassed. Returns `Ok(false)` if zero
/// rows survive.
#[expect(
    clippy::too_many_arguments,
    reason = "internal pipeline stage threading reusable scratch and selection state"
)]
fn stage_page_indexes<R: ChunkReader>(
    filter: &CompiledFilter,
    deferred: &[bool],
    states: &mut [PredicateState],
    reader: &R,
    rg_rows: u64,
    rg_rows_u32: u32,
    limits: &Limits,
    scratch: &mut FilterScratch,
    selection_bytes: &mut [u8],
    offset_indexes: &mut HashMap<u32, OffsetIndex>,
) -> Result<bool, ArrowError> {
    let byte_len = selection_bytes.len();
    let mut column_index_bytes: HashMap<u32, Bytes> = HashMap::new();
    for (compiled, state) in filter.predicates.iter().zip(states.iter_mut()) {
        if !state.needs_eval() {
            continue;
        }
        let col_pos = compiled.column_pos;
        let col_idx = filter.columns[col_pos].column_index;
        let slot = ChunkSlot {
            row_group: 0,
            column: col_pos as u32,
        };
        let Some(locs) = scratch.facts.page_index_locations(slot) else {
            continue;
        };
        let (Some(ci_range), Some(oi_range)) = (locs.column_index(), locs.offset_index()) else {
            continue;
        };

        if let Entry::Vacant(entry) = offset_indexes.entry(col_idx) {
            let oi = super::fetch_offset_index(reader, oi_range, rg_rows, limits)?;
            entry.insert(oi);
        }
        let ci_raw = if let Some(cached) = column_index_bytes.get(&col_idx) {
            cached
        } else {
            check_page_index_limit(ci_range.size(), limits)?;
            let fetched = reader.get_bytes(ci_range.offset()..ci_range.end())?;
            column_index_bytes.insert(col_idx, fetched);
            &column_index_bytes[&col_idx]
        };
        scratch.column_index.decode(ci_raw, limits)?;

        let oi = &offset_indexes[&col_idx];
        let pruner = &filter.columns[col_pos].pruner;
        compiled.predicate.with_borrowed(|pred| {
            pruner.prune_pages(
                &scratch.column_index,
                oi,
                rg_rows,
                pred,
                &mut scratch.page_selection,
            )
        })?;

        if scratch.page_selection.all_excluded() {
            return Ok(false);
        }
        if scratch.page_selection.all_match() {
            *state = PredicateState::Resolved;
            continue;
        }

        let mut has_may_match = false;
        let mut has_all_match = false;
        {
            let mut sel_mut = RowSelectionMut::new(selection_bytes, rg_rows_u32)?;
            for (page_idx, &result) in scratch.page_selection.results().iter().enumerate() {
                match result {
                    PruneResult::Exclude => {
                        if let Some(range) = oi.page_row_range(page_idx as u32, rg_rows)
                            && let Some(mut slice) = sel_mut
                                .slice_mut(range.start as u32, (range.end - range.start) as u32)
                        {
                            slice.fill(false);
                        }
                    }
                    PruneResult::AllMatch => has_all_match = true,
                    PruneResult::MayMatch => has_may_match = true,
                }
            }
            if !sel_mut.any_selected() {
                return Ok(false);
            }
        }

        if !has_may_match {
            *state = PredicateState::Resolved;
        } else if has_all_match && !deferred[col_pos] {
            let mut may_mask = vec![0_u8; byte_len];
            {
                let mut mask_mut = RowSelectionMut::new(&mut may_mask, rg_rows_u32)?;
                for (page_idx, &result) in scratch.page_selection.results().iter().enumerate() {
                    if result == PruneResult::MayMatch
                        && let Some(range) = oi.page_row_range(page_idx as u32, rg_rows)
                        && let Some(mut slice) =
                            mask_mut.slice_mut(range.start as u32, (range.end - range.start) as u32)
                    {
                        slice.fill(true);
                    }
                }
            }
            *state = PredicateState::EvalMasked(may_mask);
        }
    }
    Ok(true)
}

/// Stage 4: evaluates remaining predicates row-by-row on filter columns only, short-
/// circuiting immediately if zero rows survive.
#[expect(
    clippy::too_many_arguments,
    reason = "internal pipeline stage threading reusable scratch and prefetch map"
)]
fn stage_row_level_filter<R: ChunkReader>(
    filter: &CompiledFilter,
    deferred: &[bool],
    states: &[PredicateState],
    reader: &R,
    parquet_schema: &ParquetSchema,
    rg_rows: u64,
    rg_rows_u32: u32,
    limits: &Limits,
    verify_checksums: bool,
    scratch: &mut FilterScratch,
    offset_indexes: &HashMap<u32, OffsetIndex>,
    selection_bytes: &mut [u8],
    prefetched_chunks: &mut HashMap<u32, (u64, Bytes)>,
) -> Result<bool, ArrowError> {
    for (compiled, state) in filter.predicates.iter().zip(states) {
        if !state.needs_eval() || deferred[compiled.column_pos] {
            continue;
        }
        let col_pos = compiled.column_pos;
        let col_idx = filter.columns[col_pos].column_index;
        let slot = ChunkSlot {
            row_group: 0,
            column: col_pos as u32,
        };
        let Some(location) = scratch.facts.location(slot) else {
            return Err(ArrowError::InvalidFilter {
                reason: format!("missing chunk location for filter column {col_idx}"),
            });
        };
        let Some(col_node) = parquet_schema.column(col_idx) else {
            return Err(ArrowError::InvalidFilter {
                reason: format!("missing schema node for filter column {col_idx}"),
            });
        };
        let chunk = Chunk::new(col_node, location)?;

        let (chunk_offset, chunk_bytes_buf) = if let Some(cached) = prefetched_chunks.get(&col_idx)
        {
            (cached.0, &cached.1)
        } else {
            let range = chunk.byte_range();
            let start = range.start;
            let fetched = reader.get_bytes(range)?;
            prefetched_chunks.insert(col_idx, (start, fetched));
            let entry = &prefetched_chunks[&col_idx];
            (entry.0, &entry.1)
        };
        let chunk_bytes = ChunkBytes::new(chunk_bytes_buf.as_ref(), chunk_offset);

        scratch.reader.begin(
            &chunk,
            limits,
            ReadOptions::new().with_verify_checksums(verify_checksums),
        );
        let oi = offset_indexes.get(&col_idx);

        match state {
            PredicateState::Resolved => {}
            PredicateState::EvalMasked(may_mask) => {
                let mut eval_bytes: Vec<u8> = selection_bytes
                    .iter()
                    .zip(may_mask)
                    .map(|(&s, &m)| s & m)
                    .collect();
                let any_to_eval = {
                    let check = RowSelectionMut::new(&mut eval_bytes, rg_rows_u32)?;
                    check.any_selected()
                };
                if any_to_eval {
                    run_column_filter(
                        &mut scratch.reader,
                        chunk_bytes,
                        &mut scratch.codecs,
                        oi,
                        rg_rows,
                        &compiled.predicate,
                        &mut eval_bytes,
                        rg_rows_u32,
                        col_idx,
                    )?;
                    for ((sel_byte, &may_byte), &eval_byte) in
                        selection_bytes.iter_mut().zip(may_mask).zip(&eval_bytes)
                    {
                        *sel_byte = (*sel_byte & !may_byte) | eval_byte;
                    }
                }
            }
            PredicateState::EvalAllSelected => {
                run_column_filter(
                    &mut scratch.reader,
                    chunk_bytes,
                    &mut scratch.codecs,
                    oi,
                    rg_rows,
                    &compiled.predicate,
                    selection_bytes,
                    rg_rows_u32,
                    col_idx,
                )?;
            }
        }

        let sel_check = RowSelectionMut::new(selection_bytes, rg_rows_u32)?;
        if !sel_check.any_selected() {
            return Ok(false);
        }
    }
    Ok(true)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal single-column filter loop helper with explicit inputs"
)]
fn run_column_filter(
    reader: &mut ColumnReader,
    bytes: ChunkBytes<'_>,
    codecs: &mut Codecs,
    offset_index: Option<&OffsetIndex>,
    rg_rows: u64,
    predicate: &FilterPredicate,
    selection_bytes: &mut [u8],
    rg_rows_u32: u32,
    column_index: u32,
) -> Result<(), ArrowError> {
    let mut sel = RowSelectionMut::new(selection_bytes, rg_rows_u32)?;
    let progress = predicate.with_borrowed(|pred| {
        if let Some(oi) = offset_index {
            reader.filter_indexed(bytes, codecs, oi, rg_rows, pred, &mut sel)
        } else {
            reader.filter(bytes, codecs, pred, &mut sel)
        }
    })?;
    if let Some(Stopped::MissingBytes { start, end }) = progress.stopped() {
        return Err(ArrowError::MissingBytes {
            column: column_index,
            start,
            end,
        });
    }
    if progress.rows_consumed() != rg_rows_u32 {
        return Err(ArrowError::InvalidFilter {
            reason: format!(
                "filter column {column_index} ended early after {} rows (expected {rg_rows_u32})",
                progress.rows_consumed()
            ),
        });
    }
    Ok(())
}

pub(super) fn check_page_index_limit(size: u32, limits: &Limits) -> Result<(), ArrowError> {
    let limit = limits.page_index_size_max();
    if u64::from(size) > u64::from(limit) {
        return Err(IndexError::TooLarge {
            size: u64::from(size),
            limit,
        }
        .into());
    }
    Ok(())
}

fn fetch_bloom_bytes<R: ChunkReader>(
    reader: &R,
    offset: u64,
    size: Option<u32>,
    limits: &Limits,
) -> Result<Bytes, ArrowError> {
    let limit = limits.bloom_filter_size_max();
    if let Some(sz) = size {
        if sz > limit {
            return Err(IndexError::TooLarge {
                size: u64::from(sz),
                limit,
            }
            .into());
        }
        let end = offset.saturating_add(u64::from(sz));
        return reader.get_bytes(offset..end);
    }
    let file_len = reader.len();
    let probe_end = offset
        .saturating_add(BLOOM_HEADER_PROBE_BYTES)
        .min(file_len);
    let probe = reader.get_bytes(offset..probe_end)?;
    let header = BloomFilterHeader::decode(&probe, limits)?;
    let total = header.total_size();
    let full_end = offset.saturating_add(total);
    if full_end <= probe_end {
        Ok(probe)
    } else {
        reader.get_bytes(offset..full_end)
    }
}
