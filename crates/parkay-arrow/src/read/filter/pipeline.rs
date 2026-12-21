//! Sans-I/O 4-stage row-group filtering state machine shared by synchronous and
//! asynchronous Parquet readers:
//!
//! 1. **Row-group statistics pruning** via `ColumnPruner::prune_row_group` (zero I/O).
//! 2. **Bloom filter pruning** via `ColumnPruner::prune_bloom` for `Eq`/`In` predicates.
//! 3. **Page-index pruning** via `ColumnPruner::prune_pages` (`ColumnIndex` + `OffsetIndex`).
//! 4. **Late-materialization row-level filtering** (Stage 4a) via `ColumnReader::filter` /
//!    `ColumnReader::filter_indexed` on non-deferred filter columns only; supported projected
//!    filter columns are handed off to [`RowGroupDecoder`](crate::RowGroupDecoder) for
//!    batch-synchronous Stage 4b filtering without double decompression.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use parkay::Limits;
#[cfg(feature = "encryption")]
use parkay::crypto::{ColumnDecryptor, GCM_FRAME_OVERHEAD};
use parkay::errors::IndexError;
use parkay::index::{BloomFilter, BloomFilterHeader, ColumnIndex, OffsetIndex};
use parkay::read::column::{
    Chunk, Codecs, ColumnReader, ReadOptions, RowSelection, RowSelectionMut, Stopped,
};
use parkay::read::metadata::{ChunkFacts, ChunkSlot, Columns, Location, Metadata, Request};
use parkay::read::pruning::{PageSelection, PruneResult};
use parkay::schema::Schema as ParquetSchema;
use parkay::types::PhysicalType;

use super::{CompiledFilter, DeferredPredicate, DynamicRowFilter, FilterPredicate, RowFilter};
use crate::ArrowError;
use crate::read::array::eval::supports_arrow_eval;
use crate::read::decoder::collect_chunk_page_ranges;
use crate::read::metrics::ArrowReaderMetrics;
use crate::read::reader::options::FilterFlags;
use crate::read::schema::ArrowSchemaPlan;
use crate::read::selection::{
    MorselSelection, find_covering_slice, insert_sorted_slices, row_selection_bitmask_limit,
    slice_at, slice_first,
};

/// Initial prefix bytes fetched when probing a pre-Parquet-2.10 Bloom filter that omits
/// `bloom_filter_length` in column metadata.
const BLOOM_HEADER_PROBE_BYTES: u64 = 64;

/// Reusable scratch buffers for pruning and filtering row groups without per-RG allocations.
///
/// Decompression [`Codecs`] are borrowed from the reader's shared [`DecoderReuse`](crate::read::decoder::DecoderReuse)
/// pool so filtering and row-group decoding share a single set of codec contexts.
struct FilterScratch {
    facts: ChunkFacts,
    column_index: ColumnIndex,
    page_selection: PageSelection,
    reader: ColumnReader,
}

impl FilterScratch {
    fn new() -> Self {
        Self {
            facts: ChunkFacts::new(),
            column_index: ColumnIndex::new(),
            page_selection: PageSelection::new(),
            reader: ColumnReader::new(),
        }
    }
}

/// Per-row-group filter plan produced by Stages 1–4a for [`RowGroupDecoder`](crate::RowGroupDecoder).
#[derive(Default)]
pub(crate) struct RowGroupFilterPlan {
    pub(crate) selection: Option<Vec<u8>>,
    pub(crate) prefetched_chunks: HashMap<u32, Vec<(u64, Bytes)>>,
    pub(crate) offset_indexes: HashMap<u32, OffsetIndex>,
    pub(crate) deferred_filters: Vec<(u32, Vec<DeferredPredicate>)>,
}

/// Owned handle representing an in-flight sans-I/O filter step waiting for byte ranges.
///
/// Pass the fetched byte buffers back together with the active [`RowGroupFilterMachine`]
/// via [`Self::feed`].
pub(crate) struct PendingFilter {
    rg: ActiveRg,
    phase: FilterPhase,
    ranges: Vec<Range<u64>>,
}

impl PendingFilter {
    /// Byte ranges to fetch from the Parquet file before calling [`Self::feed`].
    #[must_use]
    pub(crate) fn ranges(&self) -> &[Range<u64>] {
        &self.ranges
    }

    /// Feeds the bytes fetched for [`Self::ranges`] into `machine` and advances the filter
    /// pipeline to the next I/O request, [`FilterStep::Skip`], or [`FilterStep::Done`].
    pub(crate) fn feed(
        self,
        machine: &mut RowGroupFilterMachine,
        fetched: Vec<Bytes>,
        parquet_schema: &ParquetSchema,
        limits: &Limits,
        codecs: &mut Codecs,
    ) -> Result<FilterStep, ArrowError> {
        let Self {
            mut rg,
            phase,
            ranges: _,
        } = self;
        match phase {
            FilterPhase::Bloom(pending) => {
                machine.finish_bloom_stage(rg, pending, fetched, parquet_schema, limits, codecs)
            }
            FilterPhase::PageIndexes(cols) => {
                machine.finish_page_index_stage(rg, cols, fetched, parquet_schema, limits, codecs)
            }
            FilterPhase::RowLevel {
                order_pos,
                col_idx,
                starts,
            } => {
                if fetched.len() != starts.len() {
                    return Err(ArrowError::InvalidFilter {
                        reason: format!(
                            "row-level filter feed count mismatch for column {col_idx}: expected {}, got {}",
                            starts.len(),
                            fetched.len()
                        ),
                    });
                }
                insert_sorted_slices(
                    rg.prefetched_chunks.entry(col_idx).or_default(),
                    starts.into_iter().zip(fetched),
                );
                machine.advance_row_level(rg, order_pos, parquet_schema, limits, codecs)
            }
        }
    }
}

/// Outcome of one sans-I/O step of [`RowGroupFilterMachine`].
pub(crate) enum FilterStep {
    /// Fetch [`PendingFilter::ranges`] (in any parallel/coalesced order) and pass the
    /// matching `Vec<Bytes>` (same length & order) to [`PendingFilter::feed`].
    NeedBytes(PendingFilter),
    /// Zero rows in this row group can match; skip fetching projected columns entirely.
    Skip,
    /// One or more rows survived Stages 1–4a; decode according to the returned plan.
    Done(RowGroupFilterPlan),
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
    #[inline]
    const fn needs_eval(&self) -> bool {
        !matches!(self, Self::Resolved)
    }
}

enum BloomFetch {
    /// Known-size Bloom filter (header + bitset) fetched in one range.
    Full { col_pos: usize },
    /// Pre-Parquet-2.10 Bloom filter whose header is being probed first.
    Probe { col_pos: usize, offset: u64 },
    /// Pre-Parquet-2.10 Bloom filter bitset fetched after decoding its header.
    Bitset {
        col_pos: usize,
        header: BloomFilterHeader,
    },
}

enum FilterPhase {
    Bloom(Vec<BloomFetch>),
    /// Each entry corresponds to 2 ranges in `NeedBytes`: `[offset_index, column_index]`.
    PageIndexes(Vec<usize>),
    /// Waiting for one or more page-pruned byte ranges of a non-deferred filter column chunk.
    RowLevel {
        order_pos: usize,
        col_idx: u32,
        starts: Vec<u64>,
    },
}

/// Per-row-group state held between [`RowGroupFilterMachine::start`] and [`FilterStep::Done`].
struct ActiveRg {
    rg_rows_u32: u32,
    file_len: u64,
    states: Vec<PredicateState>,
    row_level_order: Vec<usize>,
    selection_bytes: Vec<u8>,
    offset_indexes: HashMap<u32, OffsetIndex>,
    prefetched_chunks: HashMap<u32, Vec<(u64, Bytes)>>,
    bloom_probed: bool,
    stage4a_ran: bool,
    #[cfg(feature = "encryption")]
    decryptors: Vec<Option<ColumnDecryptor>>,
}

/// Execution parameters shared by [`RowGroupFilterController`] and [`RowGroupFilterMachine`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct FilterRunConfig {
    pub(crate) read_options: ReadOptions,
    pub(crate) flags: FilterFlags,
    /// Whether caller-supplied [`BatchPredicate`](crate::BatchPredicate)s will also run in
    /// Stage 4b (so Stage 4a must not double-count `rows_matched_pushdown`).
    pub(crate) has_batch_predicates: bool,
}

/// Sans-I/O 4-stage row-group filter state machine reused across every row group in a file.
pub(crate) struct RowGroupFilterMachine {
    compiled: CompiledFilter,
    /// Per-`CompiledFilter::columns` flag indicating whether Stage 4 evaluation is deferred
    /// to batch-synchronous Stage 4b in `RowGroupDecoder` (projected, supported leaf).
    deferred: Vec<bool>,
    scratch: FilterScratch,
    run_config: FilterRunConfig,
    metrics: Option<Arc<ArrowReaderMetrics>>,
}

fn compute_deferred_flags(
    compiled: &CompiledFilter,
    plan: &ArrowSchemaPlan,
    parquet_schema: &ParquetSchema,
) -> Vec<bool> {
    compiled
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
        .collect()
}

/// Manages an optional static [`RowFilter`] and/or [`DynamicRowFilter`] across row groups,
/// recompiling only when the dynamic filter's generation advances while preserving
/// [`RowGroupFilterMachine`]'s reusable scratch buffers.
pub(crate) enum RowGroupFilterController {
    /// Static-only filter (or no filter at all).
    Static(Option<RowGroupFilterMachine>),
    /// Dynamic filter optionally combined conjunctively with a static filter.
    Dynamic {
        machine: Option<RowGroupFilterMachine>,
        static_filter: Option<RowFilter>,
        dynamic_filter: Arc<dyn DynamicRowFilter>,
        last_generation: Option<u64>,
        run_config: FilterRunConfig,
        metrics: Option<Arc<ArrowReaderMetrics>>,
    },
}

impl RowGroupFilterController {
    pub(crate) fn new(
        static_filter: Option<(RowFilter, CompiledFilter)>,
        dynamic_filter: Option<Arc<dyn DynamicRowFilter>>,
        plan: &ArrowSchemaPlan,
        parquet_schema: &ParquetSchema,
        run_config: FilterRunConfig,
        metrics: Option<Arc<ArrowReaderMetrics>>,
    ) -> Self {
        let (static_rf, machine) = match static_filter {
            Some((rf, compiled)) => (
                Some(rf),
                Some(RowGroupFilterMachine::new(
                    compiled,
                    plan,
                    parquet_schema,
                    run_config,
                    metrics.clone(),
                )),
            ),
            None => (None, None),
        };
        match dynamic_filter {
            None => Self::Static(machine),
            Some(dynamic_filter) => Self::Dynamic {
                machine,
                static_filter: static_rf,
                dynamic_filter,
                last_generation: None,
                run_config,
                metrics,
            },
        }
    }

    /// Refreshes the active [`RowGroupFilterMachine`] if a [`DynamicRowFilter`] is attached
    /// and its snapshot generation has advanced, then returns the machine (if any).
    pub(crate) fn prepare_for_row_group(
        &mut self,
        metadata: &Metadata,
        parquet_schema: &ParquetSchema,
        plan: &ArrowSchemaPlan,
    ) -> Result<Option<&mut RowGroupFilterMachine>, ArrowError> {
        let (machine, static_filter, dynamic_filter, last_generation, run_config, metrics) =
            match self {
                Self::Static(machine) => return Ok(machine.as_mut()),
                Self::Dynamic {
                    machine,
                    static_filter,
                    dynamic_filter,
                    last_generation,
                    run_config,
                    metrics,
                } => (
                    machine,
                    static_filter,
                    dynamic_filter,
                    last_generation,
                    *run_config,
                    metrics,
                ),
            };

        let generation = dynamic_filter.generation();
        if *last_generation == Some(generation) {
            return Ok(machine.as_mut());
        }

        let dyn_filter = dynamic_filter.current_filter()?;
        // Avoid recompiling an already-compiled static filter when the initial dynamic
        // snapshot is empty (e.g. TopK or hash-join before its first threshold update).
        if last_generation.is_none() && dyn_filter.as_ref().is_none_or(RowFilter::is_empty) {
            *last_generation = Some(generation);
            return Ok(machine.as_mut());
        }

        let combined = combine_filters(static_filter.as_ref(), dyn_filter);
        match combined {
            Some(filter) => {
                let compiled = CompiledFilter::try_new(&filter, parquet_schema, metadata)?;
                if let Some(existing) = machine.as_mut() {
                    existing.update_compiled(compiled, plan, parquet_schema);
                } else {
                    *machine = Some(RowGroupFilterMachine::new(
                        compiled,
                        plan,
                        parquet_schema,
                        run_config,
                        metrics.clone(),
                    ));
                }
            }
            None => {
                *machine = None;
            }
        }
        *last_generation = Some(generation);
        Ok(machine.as_mut())
    }

    /// Returns the currently prepared [`RowGroupFilterMachine`], if any.
    pub(crate) fn active_machine_mut(&mut self) -> Option<&mut RowGroupFilterMachine> {
        match self {
            Self::Static(machine) | Self::Dynamic { machine, .. } => machine.as_mut(),
        }
    }
}

fn combine_filters(
    static_filter: Option<&RowFilter>,
    dynamic_filter: Option<RowFilter>,
) -> Option<RowFilter> {
    let mut predicates = Vec::new();
    if let Some(sf) = static_filter {
        predicates.extend(sf.predicates().iter().cloned());
    }
    if let Some(df) = dynamic_filter {
        predicates.extend(df.predicates().iter().cloned());
    }
    if predicates.is_empty() {
        None
    } else {
        Some(RowFilter::new(predicates))
    }
}

impl RowGroupFilterMachine {
    pub(crate) fn new(
        compiled: CompiledFilter,
        plan: &ArrowSchemaPlan,
        parquet_schema: &ParquetSchema,
        run_config: FilterRunConfig,
        metrics: Option<Arc<ArrowReaderMetrics>>,
    ) -> Self {
        let deferred = compute_deferred_flags(&compiled, plan, parquet_schema);
        Self {
            compiled,
            deferred,
            scratch: FilterScratch::new(),
            run_config,
            metrics,
        }
    }

    /// Returns `true` if `col_pos` should defer Stage 4 evaluation to batch-synchronous
    /// Stage 4b (`RowGroupDecoder`) for the active row group.
    ///
    /// When `frse` and `encoded_pushdown` are enabled and the chunk uses `Encoding::Frse`,
    /// keep evaluation in Stage 4a so FRSE compressed-domain predicate pushdown filters
    /// rows before string materialization.
    fn is_deferred_for_rg(&self, col_pos: usize) -> bool {
        #[cfg(feature = "frse")]
        if self.deferred[col_pos] && self.run_config.read_options.encoded_pushdown() {
            let slot = ChunkSlot {
                row_group: 0,
                column: col_pos as u32,
            };
            if self
                .scratch
                .facts
                .location(slot)
                .is_some_and(|loc| loc.encodings().contains(parkay::types::Encoding::Frse))
            {
                return false;
            }
        }
        self.deferred[col_pos]
    }

    /// Replaces the compiled filter in place, preserving reusable scratch buffers.
    pub(crate) fn update_compiled(
        &mut self,
        compiled: CompiledFilter,
        plan: &ArrowSchemaPlan,
        parquet_schema: &ParquetSchema,
    ) {
        self.deferred = compute_deferred_flags(&compiled, plan, parquet_schema);
        self.compiled = compiled;
    }

    /// Starts Stages 1–4a for `row_group_index` (optionally restricted to `row_range`).
    /// Returns [`FilterStep::Skip`] or [`FilterStep::Done`] immediately when Stage 1 resolves
    /// the row group with zero I/O, or [`FilterStep::NeedBytes`] with the first batch of byte
    /// ranges to fetch.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal state-machine entry forwarding metadata, schema, limits, and shared codecs"
    )]
    pub(crate) fn start(
        &mut self,
        metadata: &Metadata,
        parquet_schema: &ParquetSchema,
        row_group_index: u32,
        sub_selection: &MorselSelection,
        file_len: u64,
        limits: &Limits,
        codecs: &mut Codecs,
    ) -> Result<FilterStep, ArrowError> {
        let Some(rg_rows) = metadata.row_group_row_count(row_group_index) else {
            return Err(ArrowError::InvalidRowGroup {
                index: row_group_index,
                row_group_count: metadata.row_group_count(),
            });
        };
        if rg_rows == 0 || sub_selection.is_empty() {
            return Ok(FilterStep::Skip);
        }
        let Ok(rg_rows_u32) = u32::try_from(rg_rows) else {
            return Err(ArrowError::InvalidRowSelection {
                reason: format!("row group {row_group_index} row count {rg_rows} exceeds u32::MAX"),
            });
        };

        let request = Request::new(
            Columns::Indices(&self.compiled.column_indices),
            row_group_index..row_group_index + 1,
        )
        .with_location()
        .with_statistics()
        .with_page_index_locations()
        .with_bloom_filter_locations();
        metadata.extract(&request, &mut self.scratch.facts)?;

        // Stage 1: Row-group statistics pruning (zero I/O).
        let Some(states) =
            stage_row_group_stats(&self.compiled, metadata, rg_rows, &self.scratch.facts)
        else {
            if let Some(ref metrics) = self.metrics {
                metrics.record_row_group_pruned_statistics();
            }
            return Ok(FilterStep::Skip);
        };
        if let Some(ref metrics) = self.metrics {
            metrics.record_row_group_matched_statistics();
        }
        if states.iter().all(|s| !s.needs_eval()) {
            let selection = if matches!(sub_selection, MorselSelection::All) {
                None
            } else {
                let cap = check_filter_bitmask_limit(row_group_index, rg_rows_u32, limits)?;
                sub_selection.build_bitmask(rg_rows_u32, cap)?
            };
            return Ok(FilterStep::Done(RowGroupFilterPlan {
                selection,
                ..RowGroupFilterPlan::default()
            }));
        }

        let byte_len = check_filter_bitmask_limit(row_group_index, rg_rows_u32, limits)?;
        let selection_bytes =
            if let Some(bits) = sub_selection.build_bitmask(rg_rows_u32, byte_len)? {
                bits
            } else {
                let mut bytes = vec![0_u8; byte_len];
                {
                    let mut sel = RowSelectionMut::new(&mut bytes, rg_rows_u32)?;
                    sel.fill(true);
                }
                bytes
            };

        #[cfg(feature = "encryption")]
        let decryptors = self
            .compiled
            .columns
            .iter()
            .map(|col| metadata.column_decryptor(row_group_index, col.column_index))
            .collect::<Result<Vec<_>, _>>()?;

        let rg = ActiveRg {
            rg_rows_u32,
            file_len,
            states,
            row_level_order: Vec::new(),
            selection_bytes,
            offset_indexes: HashMap::new(),
            prefetched_chunks: HashMap::new(),
            bloom_probed: false,
            stage4a_ran: false,
            #[cfg(feature = "encryption")]
            decryptors,
        };
        self.begin_bloom_stage(rg, parquet_schema, limits, codecs)
    }

    fn begin_bloom_stage(
        &mut self,
        rg: ActiveRg,
        parquet_schema: &ParquetSchema,
        limits: &Limits,
        codecs: &mut Codecs,
    ) -> Result<FilterStep, ArrowError> {
        if !self.run_config.flags.bloom_filter_on_read() {
            return self.begin_page_index_stage(rg, parquet_schema, limits, codecs);
        }
        let mut seen_cols: Vec<usize> = Vec::new();
        let mut pending: Vec<BloomFetch> = Vec::new();
        let mut ranges: Vec<Range<u64>> = Vec::new();
        let limit = limits.bloom_filter_size_max();

        for (compiled, state) in self.compiled.predicates.iter().zip(&rg.states) {
            if !state.needs_eval() || !compiled.predicate.supports_bloom() {
                continue;
            }
            let col_pos = compiled.column_pos;
            if seen_cols.contains(&col_pos) {
                continue;
            }
            seen_cols.push(col_pos);
            let slot = ChunkSlot {
                row_group: 0,
                column: col_pos as u32,
            };
            let Some(loc) = self.scratch.facts.bloom_filter_location(slot) else {
                continue;
            };
            let offset = loc.offset();
            if offset >= rg.file_len {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!(
                        "Bloom filter offset {offset} out of bounds for file length {}",
                        rg.file_len
                    ),
                )
                .into());
            }
            if let Some(sz) = loc.size() {
                if sz > limit {
                    return Err(IndexError::TooLarge {
                        size: u64::from(sz),
                        limit,
                    }
                    .into());
                }
                let end = offset
                    .checked_add(u64::from(sz))
                    .filter(|&end| end <= rg.file_len)
                    .ok_or_else(|| {
                        std::io::Error::new(
                            std::io::ErrorKind::UnexpectedEof,
                            format!(
                                "Bloom filter range {offset}..+{sz} exceeds file length {}",
                                rg.file_len
                            ),
                        )
                    })?;
                ranges.push(offset..end);
                pending.push(BloomFetch::Full { col_pos });
            } else {
                #[cfg(feature = "encryption")]
                let probe_size = if rg.decryptors[col_pos].is_some() {
                    BLOOM_HEADER_PROBE_BYTES + GCM_FRAME_OVERHEAD as u64
                } else {
                    BLOOM_HEADER_PROBE_BYTES
                };
                #[cfg(not(feature = "encryption"))]
                let probe_size = BLOOM_HEADER_PROBE_BYTES;
                let probe_end = offset.saturating_add(probe_size).min(rg.file_len);
                ranges.push(offset..probe_end);
                pending.push(BloomFetch::Probe { col_pos, offset });
            }
        }

        if ranges.is_empty() {
            return self.begin_page_index_stage(rg, parquet_schema, limits, codecs);
        }
        Ok(FilterStep::NeedBytes(PendingFilter {
            rg,
            phase: FilterPhase::Bloom(pending),
            ranges,
        }))
    }

    fn finish_bloom_stage(
        &mut self,
        rg: ActiveRg,
        pending: Vec<BloomFetch>,
        fetched: Vec<Bytes>,
        parquet_schema: &ParquetSchema,
        limits: &Limits,
        codecs: &mut Codecs,
    ) -> Result<FilterStep, ArrowError> {
        if pending.len() != fetched.len() {
            return Err(ArrowError::InvalidFilter {
                reason: format!(
                    "Bloom filter feed count mismatch: expected {}, got {}",
                    pending.len(),
                    fetched.len()
                ),
            });
        }
        let mut follow_up: Vec<BloomFetch> = Vec::new();
        let mut follow_up_ranges: Vec<Range<u64>> = Vec::new();
        let mut ready: Vec<(usize, Option<BloomFilterHeader>, Bytes)> = Vec::new();

        for (fetch, bytes) in pending.into_iter().zip(fetched) {
            match fetch {
                BloomFetch::Full { col_pos } => ready.push((col_pos, None, bytes)),
                BloomFetch::Bitset { col_pos, header } => {
                    ready.push((col_pos, Some(header), bytes));
                }
                BloomFetch::Probe { col_pos, offset } => {
                    #[cfg(feature = "encryption")]
                    let (header, header_on_disk, total) =
                        if let Some(dec) = rg.decryptors[col_pos].as_ref() {
                            let (header, consumed) =
                                BloomFilterHeader::decode_encrypted(&bytes, limits, dec)?;
                            let total = header.encrypted_total_size(consumed);
                            (header, consumed as u64, total)
                        } else {
                            let header = BloomFilterHeader::decode(&bytes, limits)?;
                            (header, u64::from(header.header_size()), header.total_size())
                        };
                    #[cfg(not(feature = "encryption"))]
                    let (header, header_on_disk, total) = {
                        let header = BloomFilterHeader::decode(&bytes, limits)?;
                        (header, u64::from(header.header_size()), header.total_size())
                    };

                    if total <= bytes.len() as u64 {
                        let bitset = bytes.slice(header_on_disk as usize..);
                        ready.push((col_pos, Some(header), bitset));
                    } else {
                        let bitset_start = offset + header_on_disk;
                        let end = offset
                            .checked_add(total)
                            .filter(|&end| end <= rg.file_len)
                            .ok_or_else(|| {
                                std::io::Error::new(
                                    std::io::ErrorKind::UnexpectedEof,
                                    format!(
                                        "Bloom filter range {offset}..+{total} exceeds file length {}",
                                        rg.file_len
                                    ),
                                )
                            })?;
                        follow_up_ranges.push(bitset_start..end);
                        follow_up.push(BloomFetch::Bitset { col_pos, header });
                    }
                }
            }
        }

        // Probe every ready Bloom filter immediately so we can short-circuit before follow-ups.
        let mut rg = rg;
        #[cfg(feature = "encryption")]
        let mut decrypted_bitset = Vec::new();
        for (col_pos, header, bytes) in ready {
            let bloom = decode_bloom_filter(
                header,
                &bytes,
                limits,
                #[cfg(feature = "encryption")]
                rg.decryptors[col_pos].as_ref(),
                #[cfg(feature = "encryption")]
                &mut decrypted_bitset,
            )?;
            rg.bloom_probed = true;
            if !probe_bloom_for_column(&self.compiled, &rg.states, col_pos, &bloom) {
                if let Some(ref metrics) = self.metrics {
                    metrics.record_row_group_pruned_bloom_filter();
                }
                return Ok(FilterStep::Skip);
            }
        }

        if !follow_up.is_empty() {
            return Ok(FilterStep::NeedBytes(PendingFilter {
                rg,
                phase: FilterPhase::Bloom(follow_up),
                ranges: follow_up_ranges,
            }));
        }

        if rg.bloom_probed
            && let Some(ref metrics) = self.metrics
        {
            metrics.record_row_group_matched_bloom_filter();
        }
        self.begin_page_index_stage(rg, parquet_schema, limits, codecs)
    }

    fn begin_page_index_stage(
        &mut self,
        rg: ActiveRg,
        parquet_schema: &ParquetSchema,
        limits: &Limits,
        codecs: &mut Codecs,
    ) -> Result<FilterStep, ArrowError> {
        if !self.run_config.flags.page_index_pruning() {
            return self.begin_row_level(rg, parquet_schema, limits, codecs);
        }
        let mut cols: Vec<usize> = Vec::new();
        let mut ranges: Vec<Range<u64>> = Vec::new();

        for (compiled, state) in self.compiled.predicates.iter().zip(&rg.states) {
            if !state.needs_eval() {
                continue;
            }
            let col_pos = compiled.column_pos;
            if cols.contains(&col_pos) {
                continue;
            }
            let slot = ChunkSlot {
                row_group: 0,
                column: col_pos as u32,
            };
            let Some(locs) = self.scratch.facts.page_index_locations(slot) else {
                continue;
            };
            let (Some(ci_range), Some(oi_range)) = (locs.column_index(), locs.offset_index())
            else {
                continue;
            };
            check_page_index_limit(oi_range.size(), limits)?;
            check_page_index_limit(ci_range.size(), limits)?;
            cols.push(col_pos);
            ranges.push(oi_range.offset()..oi_range.end());
            ranges.push(ci_range.offset()..ci_range.end());
        }

        if ranges.is_empty() {
            return self.begin_row_level(rg, parquet_schema, limits, codecs);
        }
        Ok(FilterStep::NeedBytes(PendingFilter {
            rg,
            phase: FilterPhase::PageIndexes(cols),
            ranges,
        }))
    }

    fn finish_page_index_stage(
        &mut self,
        mut rg: ActiveRg,
        cols: Vec<usize>,
        fetched: Vec<Bytes>,
        parquet_schema: &ParquetSchema,
        limits: &Limits,
        codecs: &mut Codecs,
    ) -> Result<FilterStep, ArrowError> {
        if fetched.len() != cols.len() * 2 {
            return Err(ArrowError::InvalidFilter {
                reason: format!(
                    "page index feed count mismatch: expected {}, got {}",
                    cols.len() * 2,
                    fetched.len()
                ),
            });
        }
        let rg_rows = u64::from(rg.rg_rows_u32);
        let byte_len = rg.selection_bytes.len();
        let rows_before_pages = selected_count_for_metrics(
            self.metrics.as_deref(),
            &rg.selection_bytes,
            rg.rg_rows_u32,
        )?;
        let mut iter = fetched.into_iter();
        for col_pos in cols {
            let (Some(oi_raw), Some(ci_raw)) = (iter.next(), iter.next()) else {
                break;
            };
            let col_idx = self.compiled.columns[col_pos].column_index;
            let mut oi = OffsetIndex::new();
            decode_page_indexes(
                &mut oi,
                &mut self.scratch.column_index,
                &oi_raw,
                &ci_raw,
                rg_rows,
                limits,
                #[cfg(feature = "encryption")]
                rg.decryptors[col_pos].as_ref(),
            )?;
            let base_pruner = self.compiled.columns[col_pos].pruner;

            for (compiled, state) in self.compiled.predicates.iter().zip(rg.states.iter_mut()) {
                if compiled.column_pos != col_pos || !state.needs_eval() {
                    continue;
                }
                let pruner = base_pruner.with_float_order(compiled.float_order);
                compiled.predicate.with_borrowed(|pred| {
                    pruner.prune_pages(
                        &self.scratch.column_index,
                        &oi,
                        rg_rows,
                        pred,
                        &mut self.scratch.page_selection,
                    )
                })?;
                record_page_prune_metrics(
                    self.metrics.as_deref(),
                    self.scratch.page_selection.results(),
                );
                if self.scratch.page_selection.all_excluded() {
                    if let Some(ref metrics) = self.metrics {
                        metrics.record_rows_statistics(0, rows_before_pages);
                    }
                    return Ok(FilterStep::Skip);
                }
                if self.scratch.page_selection.all_match() {
                    *state = PredicateState::Resolved;
                    continue;
                }

                let (has_may_match, has_all_match, any_left) = apply_page_exclusions(
                    self.scratch.page_selection.results(),
                    &oi,
                    rg_rows,
                    rg.rg_rows_u32,
                    &mut rg.selection_bytes,
                )?;
                if !any_left {
                    if let Some(ref metrics) = self.metrics {
                        metrics.record_rows_statistics(0, rows_before_pages);
                    }
                    return Ok(FilterStep::Skip);
                }

                if !has_may_match {
                    *state = PredicateState::Resolved;
                } else if has_all_match && !self.is_deferred_for_rg(col_pos) {
                    let may_mask = build_may_match_mask(
                        self.scratch.page_selection.results(),
                        &oi,
                        rg_rows,
                        rg.rg_rows_u32,
                        byte_len,
                    )?;
                    *state = PredicateState::EvalMasked(may_mask);
                }
            }
            rg.offset_indexes.insert(col_idx, oi);
        }

        if let Some(ref metrics) = self.metrics {
            let rows_after_pages =
                selected_count_for_metrics(Some(metrics), &rg.selection_bytes, rg.rg_rows_u32)?;
            metrics.record_rows_statistics(
                rows_after_pages,
                rows_before_pages.saturating_sub(rows_after_pages),
            );
        }

        self.begin_row_level(rg, parquet_schema, limits, codecs)
    }

    fn begin_row_level(
        &mut self,
        mut rg: ActiveRg,
        parquet_schema: &ParquetSchema,
        limits: &Limits,
        codecs: &mut Codecs,
    ) -> Result<FilterStep, ArrowError> {
        if !self.run_config.flags.row_level_filtering() {
            return self.finish_row_level_plan(rg);
        }
        let mut order: Vec<usize> = self
            .compiled
            .predicates
            .iter()
            .enumerate()
            .filter_map(|(pred_idx, compiled)| {
                (rg.states[pred_idx].needs_eval() && !self.is_deferred_for_rg(compiled.column_pos))
                    .then_some(pred_idx)
            })
            .collect();
        if self.run_config.flags.reorder_filters() {
            order.sort_by_key(|&pred_idx| {
                let compiled = &self.compiled.predicates[pred_idx];
                let col_pos = compiled.column_pos;
                let col_idx = self.compiled.columns[col_pos].column_index;
                let is_variable = parquet_schema.column(col_idx).is_some_and(|node| {
                    matches!(node.physical_type(), Some(PhysicalType::ByteArray))
                });
                let slot = ChunkSlot {
                    row_group: 0,
                    column: col_pos as u32,
                };
                let compressed_size = self
                    .scratch
                    .facts
                    .location(slot)
                    .map_or(u64::MAX, Location::compressed_size);
                (
                    compiled.predicate.eval_cost(is_variable),
                    compressed_size,
                    pred_idx,
                )
            });
        }
        rg.row_level_order = order;
        self.advance_row_level(rg, 0, parquet_schema, limits, codecs)
    }

    fn advance_row_level(
        &mut self,
        mut rg: ActiveRg,
        mut order_pos: usize,
        parquet_schema: &ParquetSchema,
        limits: &Limits,
        codecs: &mut Codecs,
    ) -> Result<FilterStep, ArrowError> {
        while order_pos < rg.row_level_order.len() {
            let pred_idx = rg.row_level_order[order_pos];
            let compiled = &self.compiled.predicates[pred_idx];
            if !rg.states[pred_idx].needs_eval() || self.is_deferred_for_rg(compiled.column_pos) {
                order_pos += 1;
                continue;
            }
            let col_pos = compiled.column_pos;
            let col_idx = self.compiled.columns[col_pos].column_index;
            let slot = ChunkSlot {
                row_group: 0,
                column: col_pos as u32,
            };
            let Some(location) = self.scratch.facts.location(slot) else {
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

            // Build the exact mask of rows that still need evaluation for this predicate.
            // If an earlier filter eliminated every `MayMatch` row, skip without any I/O.
            let masked_eval_bytes = match prepare_row_level_mask(&rg, pred_idx)? {
                RowLevelMask::Skip => {
                    order_pos += 1;
                    continue;
                }
                RowLevelMask::AllSelected => None,
                RowLevelMask::Subset(mask) => Some(mask),
            };

            let eval_mask_slice = masked_eval_bytes.as_deref().unwrap_or(&rg.selection_bytes);
            let missing_ranges = plan_row_level_missing_ranges(
                col_idx,
                chunk.byte_range(),
                rg.offset_indexes.get(&col_idx),
                eval_mask_slice,
                rg.rg_rows_u32,
                rg.prefetched_chunks.get(&col_idx).map(Vec::as_slice),
            )?;
            if !missing_ranges.is_empty() {
                let starts: Vec<u64> = missing_ranges.iter().map(|r| r.start).collect();
                return Ok(FilterStep::NeedBytes(PendingFilter {
                    rg,
                    phase: FilterPhase::RowLevel {
                        order_pos,
                        col_idx,
                        starts,
                    },
                    ranges: missing_ranges,
                }));
            }

            let read_options = self
                .run_config
                .read_options
                .with_float_order(compiled.float_order);
            #[cfg(feature = "encryption")]
            self.scratch.reader.begin_encrypted(
                &chunk,
                limits,
                read_options,
                rg.decryptors[compiled.column_pos].clone(),
            );
            #[cfg(not(feature = "encryption"))]
            self.scratch.reader.begin(&chunk, limits, read_options);
            let rows_before_eval = selected_count_for_metrics(
                self.metrics.as_deref(),
                &rg.selection_bytes,
                rg.rg_rows_u32,
            )?;
            rg.stage4a_ran = true;
            eval_one_row_level_predicate(
                &mut self.scratch,
                codecs,
                col_idx,
                &compiled.predicate,
                pred_idx,
                masked_eval_bytes,
                &mut rg,
            )?;

            let sel_check = RowSelectionMut::new(&mut rg.selection_bytes, rg.rg_rows_u32)?;
            if let Some(ref metrics) = self.metrics {
                let remaining_after = u64::from(sel_check.selected_count());
                metrics.record_rows_pushdown(0, rows_before_eval.saturating_sub(remaining_after));
            }
            if !sel_check.any_selected() {
                return Ok(FilterStep::Skip);
            }
            order_pos += 1;
        }

        self.finish_row_level_plan(rg)
    }

    fn finish_row_level_plan(&self, mut rg: ActiveRg) -> Result<FilterStep, ArrowError> {
        let deferred_filters = if self.run_config.flags.row_level_filtering() {
            collect_deferred_filters(
                &self.compiled,
                |col_pos| self.is_deferred_for_rg(col_pos),
                &rg.states,
            )
        } else {
            Vec::new()
        };
        let final_sel = RowSelectionMut::new(&mut rg.selection_bytes, rg.rg_rows_u32)?;
        if rg.stage4a_ran
            && deferred_filters.is_empty()
            && !self.run_config.has_batch_predicates
            && let Some(ref metrics) = self.metrics
        {
            metrics.record_rows_pushdown(u64::from(final_sel.selected_count()), 0);
        }
        let selection = if final_sel.all_selected() {
            None
        } else {
            Some(rg.selection_bytes)
        };
        Ok(FilterStep::Done(RowGroupFilterPlan {
            selection,
            prefetched_chunks: rg.prefetched_chunks,
            offset_indexes: rg.offset_indexes,
            deferred_filters,
        }))
    }
}

fn selected_count_for_metrics(
    metrics: Option<&ArrowReaderMetrics>,
    selection_bytes: &[u8],
    rg_rows_u32: u32,
) -> Result<u64, ArrowError> {
    if metrics.is_none() {
        return Ok(0);
    }
    Ok(u64::from(
        RowSelection::new(selection_bytes, rg_rows_u32)?.selected_count(),
    ))
}

fn record_page_prune_metrics(metrics: Option<&ArrowReaderMetrics>, results: &[PruneResult]) {
    let Some(metrics) = metrics else {
        return;
    };
    let (mut matched_pages, mut pruned_pages) = (0_u64, 0_u64);
    for res in results {
        if *res == PruneResult::Exclude {
            pruned_pages += 1;
        } else {
            matched_pages += 1;
        }
    }
    metrics.record_pages_statistics(matched_pages, pruned_pages);
}

fn decode_page_indexes(
    oi: &mut OffsetIndex,
    ci: &mut ColumnIndex,
    oi_raw: &[u8],
    ci_raw: &[u8],
    rg_rows: u64,
    limits: &Limits,
    #[cfg(feature = "encryption")] decryptor: Option<&ColumnDecryptor>,
) -> Result<(), ArrowError> {
    #[cfg(feature = "encryption")]
    if let Some(dec) = decryptor {
        oi.decode_encrypted(oi_raw, rg_rows, limits, dec)?;
        ci.decode_encrypted(ci_raw, limits, dec)?;
        return Ok(());
    }
    oi.decode(oi_raw, rg_rows, limits)?;
    ci.decode(ci_raw, limits)?;
    Ok(())
}

enum RowLevelMask {
    Skip,
    AllSelected,
    Subset(Vec<u8>),
}

/// Determines which rows need Stage 4a evaluation for `pred_idx` in `rg`.
fn prepare_row_level_mask(rg: &ActiveRg, pred_idx: usize) -> Result<RowLevelMask, ArrowError> {
    match &rg.states[pred_idx] {
        PredicateState::Resolved => Ok(RowLevelMask::Skip),
        PredicateState::EvalAllSelected => Ok(RowLevelMask::AllSelected),
        PredicateState::EvalMasked(may_mask) => {
            let eval_bytes: Vec<u8> = rg
                .selection_bytes
                .iter()
                .zip(may_mask)
                .map(|(&s, &m)| s & m)
                .collect();
            let check = RowSelection::new(&eval_bytes, rg.rg_rows_u32)?;
            if check.any_selected() {
                Ok(RowLevelMask::Subset(eval_bytes))
            } else {
                Ok(RowLevelMask::Skip)
            }
        }
    }
}

/// Computes the page-pruned byte ranges still needed from I/O for Stage 4a evaluation of
/// `col_idx` under `eval_mask_slice`, excluding ranges already present in `existing`.
fn plan_row_level_missing_ranges(
    col_idx: u32,
    chunk_range: Range<u64>,
    offset_index: Option<&OffsetIndex>,
    eval_mask_slice: &[u8],
    rg_rows_u32: u32,
    existing: Option<&[(u64, Bytes)]>,
) -> Result<Vec<Range<u64>>, ArrowError> {
    let eval_sel = RowSelection::new(eval_mask_slice, rg_rows_u32)?;
    let mut required: Vec<(u32, Range<u64>)> = Vec::new();
    collect_chunk_page_ranges(
        col_idx,
        chunk_range,
        offset_index,
        u64::from(rg_rows_u32),
        &mut required,
        |page_rows| {
            let start = page_rows.start as u32;
            let len = (page_rows.end - page_rows.start) as u32;
            Ok(eval_sel.slice(start, len).is_some_and(|s| s.any_selected()))
        },
    )?;
    Ok(required
        .into_iter()
        .filter_map(|(_, range)| {
            let covered =
                existing.is_some_and(|slices| find_covering_slice(slices, &range).is_some());
            (!covered).then_some(range)
        })
        .collect())
}

/// Evaluates Stage 1 row-group statistics pruning (zero I/O) for a single row group,
/// returning `Ok(true)` when `compiled` proves zero rows in `row_group_index` can match.
pub(crate) fn row_group_pruned_by_stats(
    compiled: &CompiledFilter,
    metadata: &Metadata,
    row_group_index: u32,
    row_group_rows: u64,
    facts: &mut ChunkFacts,
) -> Result<bool, ArrowError> {
    if row_group_rows == 0 {
        return Ok(true);
    }
    let request = Request::new(
        Columns::Indices(&compiled.column_indices),
        row_group_index..row_group_index + 1,
    )
    .with_statistics();
    metadata.extract(&request, facts)?;
    Ok(stage_row_group_stats(compiled, metadata, row_group_rows, facts).is_none())
}

fn eval_one_row_level_predicate(
    scratch: &mut FilterScratch,
    codecs: &mut Codecs,
    col_idx: u32,
    predicate: &FilterPredicate,
    pred_idx: usize,
    masked_eval_bytes: Option<Vec<u8>>,
    rg: &mut ActiveRg,
) -> Result<(), ArrowError> {
    let Some(slices) = rg.prefetched_chunks.get(&col_idx) else {
        return Err(ArrowError::InvalidFilter {
            reason: format!("missing prefetched bytes for filter column {col_idx}"),
        });
    };
    let oi = rg.offset_indexes.get(&col_idx);
    match &rg.states[pred_idx] {
        PredicateState::Resolved => Ok(()),
        PredicateState::EvalMasked(may_mask) => {
            let Some(mut eval_bytes) = masked_eval_bytes else {
                return Ok(());
            };
            let mut eval_sel = RowSelectionMut::new(&mut eval_bytes, rg.rg_rows_u32)?;
            run_column_filter(
                &mut scratch.reader,
                codecs,
                slices,
                oi,
                predicate,
                &mut eval_sel,
                col_idx,
            )?;
            for ((sel_byte, &may_byte), &eval_byte) in
                rg.selection_bytes.iter_mut().zip(may_mask).zip(&eval_bytes)
            {
                *sel_byte = (*sel_byte & !may_byte) | eval_byte;
            }
            Ok(())
        }
        PredicateState::EvalAllSelected => {
            let mut sel = RowSelectionMut::new(&mut rg.selection_bytes, rg.rg_rows_u32)?;
            run_column_filter(
                &mut scratch.reader,
                codecs,
                slices,
                oi,
                predicate,
                &mut sel,
                col_idx,
            )
        }
    }
}

/// Groups remaining unresolved predicates on deferred columns by leaf column index,
/// preserving predicate order.
fn collect_deferred_filters(
    filter: &CompiledFilter,
    is_deferred: impl Fn(usize) -> bool,
    states: &[PredicateState],
) -> Vec<(u32, Vec<DeferredPredicate>)> {
    let mut grouped: Vec<(u32, Vec<DeferredPredicate>)> = Vec::new();
    for (compiled, state) in filter.predicates.iter().zip(states) {
        if !state.needs_eval() || !is_deferred(compiled.column_pos) {
            continue;
        }
        let col_idx = filter.columns[compiled.column_pos].column_index;
        let deferred_pred = DeferredPredicate {
            predicate: compiled.predicate.clone(),
            float_order: compiled.float_order,
        };
        if let Some((_, preds)) = grouped.iter_mut().find(|(c, _)| *c == col_idx) {
            preds.push(deferred_pred);
        } else {
            grouped.push((col_idx, vec![deferred_pred]));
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
        let pruner = filter.columns[compiled.column_pos]
            .pruner
            .with_float_order(compiled.float_order);
        let outcome = if let Some(stats) = facts.statistics(slot) {
            compiled
                .predicate
                .with_borrowed(|pred| pruner.prune_row_group(stats, metadata, facts, rg_rows, pred))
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

fn decode_bloom_filter<'a>(
    header: Option<BloomFilterHeader>,
    bytes: &'a [u8],
    limits: &Limits,
    #[cfg(feature = "encryption")] decryptor: Option<&ColumnDecryptor>,
    #[cfg(feature = "encryption")] decrypted_bitset: &'a mut Vec<u8>,
) -> Result<BloomFilter<'a>, ArrowError> {
    #[cfg(feature = "encryption")]
    if let Some(dec) = decryptor {
        return if let Some(hdr) = header {
            Ok(hdr.into_filter_encrypted(bytes, dec, decrypted_bitset)?)
        } else {
            let (hdr, consumed) = BloomFilterHeader::decode_encrypted(bytes, limits, dec)?;
            Ok(hdr.into_filter_encrypted(&bytes[consumed..], dec, decrypted_bitset)?)
        };
    }
    let bloom = match header {
        Some(hdr) => hdr.into_filter(bytes)?,
        None => BloomFilter::decode(bytes, limits)?,
    };
    Ok(bloom)
}

fn probe_bloom_for_column(
    filter: &CompiledFilter,
    states: &[PredicateState],
    col_pos: usize,
    bloom: &BloomFilter<'_>,
) -> bool {
    let base_pruner = filter.columns[col_pos].pruner;
    for (compiled, state) in filter.predicates.iter().zip(states) {
        if compiled.column_pos != col_pos
            || !state.needs_eval()
            || !compiled.predicate.supports_bloom()
        {
            continue;
        }
        let pruner = base_pruner.with_float_order(compiled.float_order);
        let outcome = compiled
            .predicate
            .with_borrowed(|pred| pruner.prune_bloom(bloom, pred));
        if outcome == PruneResult::Exclude {
            return false;
        }
    }
    true
}

fn apply_page_exclusions(
    results: &[PruneResult],
    oi: &OffsetIndex,
    rg_rows: u64,
    rg_rows_u32: u32,
    selection_bytes: &mut [u8],
) -> Result<(bool, bool, bool), ArrowError> {
    let mut has_may_match = false;
    let mut has_all_match = false;
    let mut sel_mut = RowSelectionMut::new(selection_bytes, rg_rows_u32)?;
    for (page_idx, &result) in results.iter().enumerate() {
        let Some(range) = oi.page_row_range(page_idx as u32, rg_rows) else {
            continue;
        };
        let start = range.start as u32;
        let len = (range.end - range.start) as u32;
        match result {
            PruneResult::Exclude => {
                if let Some(mut slice) = sel_mut.slice_mut(start, len) {
                    slice.fill(false);
                }
            }
            PruneResult::AllMatch => {
                if sel_mut
                    .as_ref()
                    .slice(start, len)
                    .is_some_and(|sub| sub.any_selected())
                {
                    has_all_match = true;
                }
            }
            PruneResult::MayMatch => {
                if sel_mut
                    .as_ref()
                    .slice(start, len)
                    .is_some_and(|sub| sub.any_selected())
                {
                    has_may_match = true;
                }
            }
        }
    }
    Ok((has_may_match, has_all_match, sel_mut.any_selected()))
}

fn build_may_match_mask(
    results: &[PruneResult],
    oi: &OffsetIndex,
    rg_rows: u64,
    rg_rows_u32: u32,
    byte_len: usize,
) -> Result<Vec<u8>, ArrowError> {
    let mut may_mask = vec![0_u8; byte_len];
    let mut mask_mut = RowSelectionMut::new(&mut may_mask, rg_rows_u32)?;
    for (page_idx, &result) in results.iter().enumerate() {
        if result == PruneResult::MayMatch
            && let Some(range) = oi.page_row_range(page_idx as u32, rg_rows)
            && let Some(mut slice) =
                mask_mut.slice_mut(range.start as u32, (range.end - range.start) as u32)
        {
            slice.fill(true);
        }
    }
    Ok(may_mask)
}

fn run_column_filter(
    reader: &mut ColumnReader,
    codecs: &mut Codecs,
    slices: &[(u64, Bytes)],
    offset_index: Option<&OffsetIndex>,
    predicate: &FilterPredicate,
    sel: &mut RowSelectionMut<'_>,
    column_index: u32,
) -> Result<(), ArrowError> {
    let total_rows = sel.row_count();
    let Some(mut current_bytes) = slice_first(slices) else {
        return Err(ArrowError::InvalidFilter {
            reason: format!("empty prefetched slice list for filter column {column_index}"),
        });
    };
    let mut consumed = 0_u32;
    let mut last_missing: Option<(u64, u64)> = None;

    // Bounded: every iteration consumes >= 1 row or switches to a strictly distinct slice.
    while consumed < total_rows {
        let Some(mut rem_sel) = sel.slice_mut(consumed, total_rows - consumed) else {
            break;
        };
        let progress = predicate.with_borrowed(|pred| {
            if let Some(oi) = offset_index {
                reader.filter_indexed(
                    current_bytes,
                    codecs,
                    oi,
                    u64::from(total_rows),
                    pred,
                    &mut rem_sel,
                )
            } else {
                reader.filter(current_bytes, codecs, pred, &mut rem_sel)
            }
        })?;
        consumed = consumed.saturating_add(progress.rows_consumed());
        if progress.rows_consumed() > 0 {
            last_missing = None;
        }
        match progress.stopped() {
            None | Some(Stopped::Done | Stopped::ChunkEnd | Stopped::OutputFull { .. }) => break,
            Some(Stopped::MissingBytes { start, end }) => {
                if last_missing == Some((start, end)) {
                    return Err(ArrowError::MissingBytes {
                        column: column_index,
                        start,
                        end,
                    });
                }
                last_missing = Some((start, end));
                current_bytes = slice_at(slices, start).ok_or(ArrowError::MissingBytes {
                    column: column_index,
                    start,
                    end,
                })?;
            }
        }
    }

    if consumed != total_rows {
        return Err(ArrowError::InvalidFilter {
            reason: format!(
                "filter column {column_index} ended early after {consumed} rows (expected {total_rows})"
            ),
        });
    }
    Ok(())
}

pub(crate) fn check_page_index_limit(size: u32, limits: &Limits) -> Result<(), ArrowError> {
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

fn check_filter_bitmask_limit(
    row_group_index: u32,
    rg_rows_u32: u32,
    limits: &Limits,
) -> Result<usize, ArrowError> {
    let byte_len = (rg_rows_u32 as usize).div_ceil(8);
    let limit = row_selection_bitmask_limit(limits);
    if byte_len > limit {
        return Err(ArrowError::InvalidRowSelection {
            reason: format!(
                "row group {row_group_index} filter bitmask ({byte_len} bytes for {rg_rows_u32} rows) exceeds limit of {limit} bytes"
            ),
        });
    }
    Ok(byte_len)
}
