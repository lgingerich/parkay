//! Shared sans-I/O row-group preparation helpers used by both synchronous
//! [`ParquetRecordBatchReader`](super::ParquetRecordBatchReader) and asynchronous
//! `ParquetRecordBatchStream`.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

use arrow_array::RecordBatch;
use arrow_schema::{DataType, SchemaRef};
use bytes::Bytes;
use parkay::Limits;
use parkay::column::{ChunkBytes, ReadOptions, RowSelectionMut};
use parkay::metadata::{
    ChunkFacts, ChunkSlot, Columns, Metadata, PageIndexLocations, Request, Schema as ParquetSchema,
};
use parkay::pruning::OffsetIndex;

use super::metrics::ArrowReaderMetrics;
use super::morsel::RowGroupMorsel;
use super::{DEFAULT_BATCH_SIZE, ParquetFile};
use crate::ArrowError;
use crate::decoder::{
    ChunkDataSource, CompiledBatchPredicate, DecoderReuse, DeferredSpan, RowGroupDecoder,
};
use crate::filter::pipeline::{
    FilterStep, PendingFilter, RowGroupFilterController, RowGroupFilterPlan,
};
use crate::filter::{
    BatchPredicate, CompiledFilter, DeferredPredicate, DynamicRowFilter, RowFilter,
};
use crate::schema::{ArrowSchemaPlan, Projection};

use crate::filter::pipeline::check_page_index_limit;

/// Runtime row-offset and row-limit state applied to emitted [`RecordBatch`]es.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct RowWindow {
    remaining_offset: usize,
    remaining_limit: Option<usize>,
}

impl RowWindow {
    pub(crate) const fn new(offset: usize, limit: Option<usize>) -> Self {
        Self {
            remaining_offset: offset,
            remaining_limit: limit,
        }
    }

    pub(crate) const fn is_exhausted(self) -> bool {
        matches!(self.remaining_limit, Some(0))
    }

    /// Total surviving rows needed from the decoder before this window is satisfied
    /// (`remaining_offset + remaining_limit`), or `None` when unbounded.
    pub(crate) const fn remaining_rows_needed(self) -> Option<usize> {
        match self.remaining_limit {
            Some(limit) => Some(self.remaining_offset.saturating_add(limit)),
            None => None,
        }
    }

    /// Maximum rows to request from the underlying decoder for the next batch.
    pub(crate) fn next_batch_size(self, batch_size: usize) -> usize {
        if self.remaining_offset > 0 {
            return batch_size;
        }
        match self.remaining_limit {
            Some(limit) => batch_size.min(limit).max(1),
            None => batch_size,
        }
    }

    /// Applies `offset` and `limit` to `batch`, returning `None` when the entire batch is
    /// skipped by `remaining_offset` or `remaining_limit` is `0`.
    pub(crate) fn apply(&mut self, batch: RecordBatch) -> Option<RecordBatch> {
        let row_count = batch.num_rows();
        if self.remaining_offset >= row_count {
            self.remaining_offset -= row_count;
            return None;
        }
        let start = self.remaining_offset;
        self.remaining_offset = 0;
        let available = row_count - start;
        let take = match &mut self.remaining_limit {
            Some(limit) => {
                let take = available.min(*limit);
                *limit -= take;
                take
            }
            None => available,
        };
        if take == 0 {
            return None;
        }
        if start == 0 && take == row_count {
            Some(batch)
        } else {
            Some(batch.slice(start, take))
        }
    }
}

/// Shared builder configuration for synchronous [`ParquetRecordBatchReaderBuilder`] and
/// asynchronous `ParquetRecordBatchStreamBuilder`.
pub(crate) struct ReaderBuilderState {
    pub(crate) metadata: Arc<Metadata>,
    pub(crate) parquet_schema: Arc<ParquetSchema>,
    pub(crate) plan: Arc<ArrowSchemaPlan>,
    resolved_plan: OnceLock<Arc<ArrowSchemaPlan>>,
    pub(crate) limits: Limits,
    pub(crate) batch_size: usize,
    pub(crate) offset: usize,
    pub(crate) limit: Option<usize>,
    pub(crate) row_selection: RowGroupSelection,
    pub(crate) filter: Option<(RowFilter, CompiledFilter)>,
    pub(crate) dynamic_filter: Option<Arc<dyn DynamicRowFilter>>,
    pub(crate) batch_predicates: Vec<Arc<dyn BatchPredicate>>,
    pub(crate) read_options: ReadOptions,
    pub(crate) metrics: Option<Arc<ArrowReaderMetrics>>,
}

impl ReaderBuilderState {
    pub(crate) fn from_file(file: ParquetFile) -> Self {
        let (metadata, parquet_schema, plan, limits, read_options) = file.into_parts();
        Self {
            metadata,
            parquet_schema,
            plan,
            resolved_plan: OnceLock::new(),
            limits,
            batch_size: DEFAULT_BATCH_SIZE,
            offset: 0,
            limit: None,
            row_selection: RowGroupSelection::All,
            filter: None,
            dynamic_filter: None,
            batch_predicates: Vec::new(),
            read_options,
            metrics: None,
        }
    }

    pub(crate) fn apply_projection(&mut self, projection: &Projection) -> Result<(), ArrowError> {
        let mut projected = self.plan.project(projection)?;
        projected.resolve_dictionary_preservation(&self.metadata, &self.parquet_schema)?;
        self.plan = Arc::new(projected);
        self.resolved_plan = OnceLock::new();
        Ok(())
    }

    pub(crate) fn apply_row_index_column(
        &mut self,
        name: impl Into<String>,
    ) -> Result<(), ArrowError> {
        let updated = self.plan.with_row_index_column(name)?;
        self.plan = Arc::new(updated);
        self.resolved_plan = OnceLock::new();
        Ok(())
    }

    pub(crate) fn apply_row_group_index_column(
        &mut self,
        name: impl Into<String>,
    ) -> Result<(), ArrowError> {
        let updated = self.plan.with_row_group_index_column(name)?;
        self.plan = Arc::new(updated);
        self.resolved_plan = OnceLock::new();
        Ok(())
    }

    pub(crate) fn set_metrics(&mut self, metrics: Arc<ArrowReaderMetrics>) {
        self.metrics = Some(metrics);
    }

    pub(crate) fn set_row_groups(&mut self, row_groups: impl IntoIterator<Item = u32>) {
        self.row_selection = RowGroupSelection::RowGroups(row_groups.into_iter().collect());
    }

    pub(crate) fn set_morsels(&mut self, morsels: impl IntoIterator<Item = RowGroupMorsel>) {
        self.row_selection = RowGroupSelection::Morsels {
            morsels: morsels.into_iter().collect(),
            preloaded_offset_indexes: HashMap::new(),
            pruned_row_groups_statistics: 0,
            offset_index_bytes: 0,
        };
    }

    pub(crate) fn set_byte_range_morsels(
        &mut self,
        morsels: Vec<RowGroupMorsel>,
        preloaded_offset_indexes: HashMap<(u32, u32), OffsetIndex>,
        pruned_row_groups_statistics: u64,
        offset_index_bytes: u64,
    ) {
        self.row_selection = RowGroupSelection::Morsels {
            morsels,
            preloaded_offset_indexes,
            pruned_row_groups_statistics,
            offset_index_bytes,
        };
    }

    #[cfg(feature = "async")]
    pub(crate) fn reorder_row_groups_by(
        &mut self,
        mut cmp: impl FnMut(u32, u32) -> std::cmp::Ordering,
    ) {
        match &mut self.row_selection {
            RowGroupSelection::All => {
                let mut rgs: Vec<u32> = (0..self.metadata.row_group_count()).collect();
                rgs.sort_by(|&a, &b| cmp(a, b));
                self.row_selection = RowGroupSelection::RowGroups(rgs);
            }
            RowGroupSelection::RowGroups(rgs) => {
                rgs.sort_by(|&a, &b| cmp(a, b));
            }
            RowGroupSelection::Morsels { morsels, .. } => {
                morsels.sort_by(|a, b| cmp(a.row_group(), b.row_group()));
            }
        }
    }

    pub(crate) fn set_filter(&mut self, filter: &RowFilter) -> Result<(), ArrowError> {
        if filter.is_empty() {
            self.filter = None;
        } else {
            let compiled = CompiledFilter::try_new(filter, &self.parquet_schema, &self.metadata)?;
            self.filter = Some((filter.clone(), compiled));
        }
        Ok(())
    }

    pub(crate) fn resolved_plan(&self) -> &ArrowSchemaPlan {
        if !self.plan.has_pending_dictionary_preserve() {
            return &self.plan;
        }
        self.resolved_plan.get_or_init(|| {
            let mut resolved = (*self.plan).clone();
            if resolved
                .resolve_dictionary_preservation(&self.metadata, &self.parquet_schema)
                .is_ok()
            {
                Arc::new(resolved)
            } else {
                Arc::clone(&self.plan)
            }
        })
    }

    pub(crate) fn arrow_schema(&self) -> &SchemaRef {
        self.resolved_plan().arrow_schema()
    }

    pub(crate) fn field_index(&self, arrow_field_name: &str) -> Option<usize> {
        self.plan.field_index(arrow_field_name)
    }

    pub(crate) fn flat_leaf_value_type(&self, arrow_field_name: &str) -> Option<&DataType> {
        self.plan.flat_leaf_value_type(arrow_field_name)
    }

    pub(crate) fn fmt_debug_fields(&self, ds: &mut std::fmt::DebugStruct<'_, '_>) {
        ds.field("batch_size", &self.batch_size)
            .field("offset", &self.offset)
            .field("limit", &self.limit)
            .field("row_selection", &self.row_selection)
            .field("has_filter", &self.filter.is_some())
            .field("has_dynamic_filter", &self.dynamic_filter.is_some())
            .field("batch_predicates_count", &self.batch_predicates.len())
            .field("read_options", &self.read_options);
    }

    pub(crate) fn into_scan_state(mut self) -> Result<RowGroupScanState, ArrowError> {
        if self.batch_size == 0 {
            return Err(ArrowError::InvalidBatchSize {
                batch_size: self.batch_size,
            });
        }
        if self.plan.has_pending_dictionary_preserve() {
            if let Some(resolved) = self.resolved_plan.into_inner() {
                self.plan = resolved;
            } else {
                let mut resolved = (*self.plan).clone();
                resolved.resolve_dictionary_preservation(&self.metadata, &self.parquet_schema)?;
                self.plan = Arc::new(resolved);
            }
        }
        let batch_predicates = self
            .batch_predicates
            .into_iter()
            .map(|predicate| {
                CompiledBatchPredicate::try_new(&self.plan, &self.parquet_schema, predicate)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (mut morsels, preloaded_offset_indexes) =
            resolve_morsels(self.row_selection, &self.metadata, self.metrics.as_deref())?;
        let is_unfiltered =
            self.filter.is_none() && self.dynamic_filter.is_none() && batch_predicates.is_empty();
        let window = if self.limit == Some(0) {
            morsels.clear();
            RowWindow::new(0, Some(0))
        } else if is_unfiltered && (self.offset > 0 || self.limit.is_some()) {
            let remaining_offset =
                trim_unfiltered_morsels(&mut morsels, &self.metadata, self.offset, self.limit);
            RowWindow::new(remaining_offset, self.limit)
        } else {
            RowWindow::new(self.offset, self.limit)
        };
        let filter = RowGroupFilterController::new(
            self.filter,
            self.dynamic_filter,
            &self.plan,
            &self.parquet_schema,
            self.read_options,
            self.metrics.clone(),
            !batch_predicates.is_empty(),
        );
        Ok(RowGroupScanState {
            metadata: self.metadata,
            parquet_schema: self.parquet_schema,
            plan: self.plan,
            limits: self.limits,
            batch_size: self.batch_size,
            read_options: self.read_options,
            window,
            morsels,
            next_morsel_pos: 0,
            preloaded_offset_indexes,
            filter,
            batch_predicates,
            decoder_reuse: None,
            facts: ChunkFacts::new(),
            metrics: self.metrics,
        })
    }
}

/// Shared row-group iteration and filter-planning state for synchronous
/// [`ParquetRecordBatchReader`], asynchronous `RgFetcher`, and sans-I/O `ParquetPushDecoder`.
pub(crate) struct RowGroupScanState {
    pub(crate) metadata: Arc<Metadata>,
    pub(crate) parquet_schema: Arc<ParquetSchema>,
    pub(crate) plan: Arc<ArrowSchemaPlan>,
    pub(crate) limits: Limits,
    pub(crate) batch_size: usize,
    pub(crate) read_options: ReadOptions,
    pub(crate) window: RowWindow,
    pub(crate) morsels: Vec<ResolvedMorsel>,
    pub(crate) next_morsel_pos: usize,
    pub(crate) preloaded_offset_indexes: HashMap<(u32, u32), OffsetIndex>,
    pub(crate) filter: RowGroupFilterController,
    pub(crate) batch_predicates: Vec<CompiledBatchPredicate>,
    pub(crate) decoder_reuse: Option<DecoderReuse>,
    pub(crate) facts: ChunkFacts,
    pub(crate) metrics: Option<Arc<ArrowReaderMetrics>>,
}

impl RowGroupScanState {
    pub(crate) fn record_bytes_scanned(&self, bytes: u64) {
        if let Some(ref metrics) = self.metrics {
            metrics.record_bytes_scanned(bytes);
        }
    }
    pub(crate) fn recycle_decoder(&mut self, decoder: RowGroupDecoder) {
        self.decoder_reuse = Some(decoder.into_reuse());
    }

    #[cfg(feature = "async")]
    pub(crate) fn give_decoder_reuse(&mut self, reuse: DecoderReuse) {
        if self
            .decoder_reuse
            .as_ref()
            .is_none_or(|existing| existing.readers_len() < reuse.readers_len())
        {
            self.decoder_reuse = Some(reuse);
        }
    }

    pub(crate) fn next_morsel(&mut self) -> Option<ResolvedMorsel> {
        let morsel = self.morsels.get(self.next_morsel_pos).cloned()?;
        self.next_morsel_pos += 1;
        Some(morsel)
    }

    pub(crate) fn exhaust(&mut self) {
        self.next_morsel_pos = self.morsels.len();
    }

    pub(crate) fn start_filter(
        &mut self,
        rg_idx: u32,
        sub_selection: &MorselSelection,
        file_len: u64,
    ) -> Result<FilterStep, ArrowError> {
        let Some(filter) =
            self.filter
                .prepare_for_row_group(&self.metadata, &self.parquet_schema, &self.plan)?
        else {
            let selection =
                selection_for_morsel(&self.metadata, rg_idx, sub_selection, &self.limits)?;
            return Ok(FilterStep::Done(RowGroupFilterPlan {
                selection,
                ..RowGroupFilterPlan::default()
            }));
        };
        let codecs = &mut self
            .decoder_reuse
            .get_or_insert_with(DecoderReuse::new)
            .codecs;
        filter.start(
            &self.metadata,
            &self.parquet_schema,
            rg_idx,
            sub_selection,
            file_len,
            &self.limits,
            codecs,
        )
    }

    pub(crate) fn feed_filter(
        &mut self,
        pending: PendingFilter,
        fetched: Vec<Bytes>,
    ) -> Result<FilterStep, ArrowError> {
        let Some(machine) = self.filter.active_machine_mut() else {
            return Err(ArrowError::InvalidFilter {
                reason: "filter machine missing while feeding pending filter step".to_owned(),
            });
        };
        let codecs = &mut self
            .decoder_reuse
            .get_or_insert_with(DecoderReuse::new)
            .codecs;
        pending.feed(machine, fetched, &self.parquet_schema, &self.limits, codecs)
    }

    pub(crate) fn prepare_decoder(
        &mut self,
        rg_idx: u32,
        selection: Option<Vec<u8>>,
        deferred_filters: Vec<(u32, Vec<DeferredPredicate>)>,
        offset_indexes: &mut HashMap<u32, OffsetIndex>,
    ) -> Result<RowGroupDecoder, ArrowError> {
        seed_preloaded_offset_indexes(&mut self.preloaded_offset_indexes, rg_idx, offset_indexes);
        let reuse = self.decoder_reuse.take();
        let mut decoder = prepare_row_group_decoder(
            Arc::clone(&self.plan),
            Arc::clone(&self.parquet_schema),
            &self.metadata,
            rg_idx,
            &self.limits,
            RowGroupDecodeConfig {
                selection,
                deferred_filters,
                batch_predicates: &self.batch_predicates,
                read_options: self.read_options,
            },
            reuse,
            &mut self.facts,
        )?;
        if let Some(ref metrics) = self.metrics {
            decoder = decoder.with_metrics(Arc::clone(metrics));
        }
        Ok(decoder)
    }
}

/// Plans `OffsetIndex` byte-range fetches for `cols` in `rg_idx` that are not already
/// cached in `offset_indexes`, enforcing `limits.page_index_size_max()`.
pub(crate) fn plan_offset_index_fetches(
    metadata: &Metadata,
    cols: &[u32],
    rg_idx: u32,
    limits: &Limits,
    offset_indexes: &HashMap<u32, OffsetIndex>,
) -> Result<Vec<(u32, Range<u64>)>, ArrowError> {
    let missing_cols: Vec<u32> = cols
        .iter()
        .copied()
        .filter(|col| !offset_indexes.contains_key(col))
        .collect();
    if missing_cols.is_empty() {
        return Ok(Vec::new());
    }
    let mut facts = ChunkFacts::new();
    let request = Request::new(Columns::Indices(&missing_cols), rg_idx..rg_idx + 1)
        .with_page_index_locations();
    metadata.extract(&request, &mut facts)?;

    let mut to_fetch: Vec<(u32, Range<u64>)> = Vec::new();
    for (pos, &col_idx) in missing_cols.iter().enumerate() {
        let slot = ChunkSlot {
            row_group: 0,
            column: pos as u32,
        };
        if let Some(oi_range) = facts
            .page_index_locations(slot)
            .and_then(PageIndexLocations::offset_index)
        {
            check_page_index_limit(oi_range.size(), limits)?;
            to_fetch.push((col_idx, oi_range.offset()..oi_range.end()));
        }
    }
    Ok(to_fetch)
}

/// Decodes one `OffsetIndex` (decrypting if the column chunk is encrypted).
pub(crate) fn decode_offset_index(
    oi: &mut OffsetIndex,
    bytes: &[u8],
    rg_rows: u64,
    limits: &Limits,
    metadata: &Metadata,
    rg_idx: u32,
    col_idx: u32,
) -> Result<(), ArrowError> {
    #[cfg(feature = "encryption")]
    if let Some(decryptor) = metadata.column_decryptor(rg_idx, col_idx)? {
        oi.decode_encrypted(bytes, rg_rows, limits, &decryptor)?;
        return Ok(());
    }
    #[cfg(not(feature = "encryption"))]
    let _ = (metadata, rg_idx, col_idx);
    oi.decode(bytes, rg_rows, limits)?;
    Ok(())
}

/// Decodes fetched `OffsetIndex` buffers for `cols` and inserts them into `offset_indexes`.
pub(crate) fn decode_projected_offset_indexes(
    cols: &[u32],
    fetched: Vec<Bytes>,
    rg_idx: u32,
    rg_rows: u64,
    limits: &Limits,
    metadata: &Metadata,
    offset_indexes: &mut HashMap<u32, OffsetIndex>,
) -> Result<(), ArrowError> {
    debug_assert_eq!(cols.len(), fetched.len());
    for (&col_idx, bytes) in cols.iter().zip(fetched) {
        let mut oi = OffsetIndex::new();
        decode_offset_index(&mut oi, &bytes, rg_rows, limits, metadata, rg_idx, col_idx)?;
        offset_indexes.insert(col_idx, oi);
    }
    Ok(())
}

/// Moves any preloaded [`OffsetIndex`] entries for `rg_idx` from `preloaded` into
/// `offset_indexes` without overwriting entries already populated by filter evaluation.
pub(crate) fn seed_preloaded_offset_indexes(
    preloaded: &mut HashMap<(u32, u32), OffsetIndex>,
    rg_idx: u32,
    offset_indexes: &mut HashMap<u32, OffsetIndex>,
) {
    if preloaded.is_empty() {
        return;
    }
    let cols: Vec<u32> = preloaded
        .keys()
        .filter_map(|&(rg, col)| (rg == rg_idx).then_some(col))
        .collect();
    for col in cols {
        if let Some(oi) = preloaded.remove(&(rg_idx, col)) {
            offset_indexes.entry(col).or_insert(oi);
        }
    }
}

/// Caller-configured selection of row groups or sub-row-group morsels.
#[derive(Debug, Default)]
pub(crate) enum RowGroupSelection {
    #[default]
    All,
    RowGroups(Vec<u32>),
    Morsels {
        morsels: Vec<RowGroupMorsel>,
        preloaded_offset_indexes: HashMap<(u32, u32), OffsetIndex>,
        pruned_row_groups_statistics: u64,
        offset_index_bytes: u64,
    },
}

/// Validated sub-row-group row selection for a [`ResolvedMorsel`].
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

/// Validated row-group work unit with an optional sub-row-group row selection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResolvedMorsel {
    pub(crate) row_group: u32,
    pub(crate) sub_selection: MorselSelection,
}

fn trim_ranges_for_window(
    ranges: &[Range<u32>],
    remaining_offset: &mut u64,
    remaining_limit: &mut Option<u64>,
) -> Vec<Range<u32>> {
    let mut kept = Vec::new();
    for range in ranges {
        if *remaining_limit == Some(0) {
            break;
        }
        let len = u64::from(range.end - range.start);
        if *remaining_offset >= len {
            *remaining_offset -= len;
            continue;
        }
        let new_start = range.start + (*remaining_offset as u32);
        *remaining_offset = 0;
        let available = u64::from(range.end - new_start);
        let take = match remaining_limit {
            Some(rem) => {
                let take = available.min(*rem);
                *rem -= take;
                take
            }
            None => available,
        };
        if take > 0 {
            kept.push(new_start..(new_start + take as u32));
        }
    }
    kept
}

/// Trims an unfiltered list of resolved morsels against `offset` and `limit`, skipping
/// whole leading/trailing morsels and narrowing partially overlapping morsels into
/// `sub_selection`s so skipped row groups and pages incur zero I/O.
///
/// Returns any residual offset that could not be represented as a `u32` sub-range (only
/// possible for row groups exceeding `u32::MAX` rows).
fn trim_unfiltered_morsels(
    morsels: &mut Vec<ResolvedMorsel>,
    metadata: &Metadata,
    offset: usize,
    limit: Option<usize>,
) -> usize {
    let mut remaining_offset = offset as u64;
    let mut remaining_limit = limit.map(|l| l as u64);
    let mut trimmed = Vec::with_capacity(morsels.len());
    let mut iter = std::mem::take(morsels).into_iter();

    while let Some(morsel) = iter.next() {
        if remaining_limit == Some(0) {
            break;
        }
        let rg_rows = metadata.row_group_row_count(morsel.row_group).unwrap_or(0);
        match morsel.sub_selection {
            MorselSelection::Ranges(ranges) => {
                let kept =
                    trim_ranges_for_window(&ranges, &mut remaining_offset, &mut remaining_limit);
                if !kept.is_empty() {
                    let sub_selection = if let [single] = kept.as_slice() {
                        MorselSelection::Range(single.clone())
                    } else {
                        MorselSelection::Ranges(kept)
                    };
                    trimmed.push(ResolvedMorsel {
                        row_group: morsel.row_group,
                        sub_selection,
                    });
                }
            }
            sub @ (MorselSelection::All | MorselSelection::Range(_)) => {
                let (base_start, base_end) = match &sub {
                    MorselSelection::Range(range) => (u64::from(range.start), u64::from(range.end)),
                    MorselSelection::All => (0, rg_rows),
                    MorselSelection::Ranges(_) => unreachable!(),
                };
                let morsel_rows = base_end.saturating_sub(base_start);
                if morsel_rows == 0 {
                    continue;
                }
                if remaining_offset >= morsel_rows {
                    remaining_offset -= morsel_rows;
                    continue;
                }
                // Row groups above `u32::MAX` rows fall back to runtime `RowWindow` slicing.
                if base_end > u64::from(u32::MAX) {
                    trimmed.push(ResolvedMorsel {
                        row_group: morsel.row_group,
                        sub_selection: sub,
                    });
                    trimmed.extend(iter);
                    *morsels = trimmed;
                    return usize::try_from(remaining_offset).unwrap_or(usize::MAX);
                }
                let new_start = base_start + remaining_offset;
                remaining_offset = 0;
                let available = base_end - new_start;
                let new_end = match &mut remaining_limit {
                    Some(rem) => {
                        let take = available.min(*rem);
                        *rem -= take;
                        new_start + take
                    }
                    None => base_end,
                };
                if new_start == new_end {
                    continue;
                }
                let sub_selection = if new_start == 0 && new_end == rg_rows {
                    MorselSelection::All
                } else {
                    MorselSelection::Range((new_start as u32)..(new_end as u32))
                };
                trimmed.push(ResolvedMorsel {
                    row_group: morsel.row_group,
                    sub_selection,
                });
            }
        }
    }

    *morsels = trimmed;
    0
}

/// Validates a sorted, non-overlapping slice of row ranges against `rg_rows` and converts
/// non-empty ranges to `u32`.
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

/// Validates and resolves caller-supplied row-group or morsel selection against `metadata`.
pub(crate) fn resolve_morsels(
    selection: RowGroupSelection,
    metadata: &Metadata,
    metrics: Option<&ArrowReaderMetrics>,
) -> Result<(Vec<ResolvedMorsel>, HashMap<(u32, u32), OffsetIndex>), ArrowError> {
    let rg_count = metadata.row_group_count();
    match selection {
        RowGroupSelection::All => Ok((
            (0..rg_count)
                .map(|row_group| ResolvedMorsel {
                    row_group,
                    sub_selection: MorselSelection::All,
                })
                .collect(),
            HashMap::new(),
        )),
        RowGroupSelection::RowGroups(rgs) => {
            let mut out = Vec::with_capacity(rgs.len());
            for idx in rgs {
                if idx >= rg_count {
                    return Err(ArrowError::InvalidRowGroup {
                        index: idx,
                        row_group_count: rg_count,
                    });
                }
                out.push(ResolvedMorsel {
                    row_group: idx,
                    sub_selection: MorselSelection::All,
                });
            }
            Ok((out, HashMap::new()))
        }
        RowGroupSelection::Morsels {
            morsels,
            preloaded_offset_indexes,
            pruned_row_groups_statistics,
            offset_index_bytes,
        } => {
            if let Some(metrics) = metrics {
                metrics.record_row_groups_pruned_statistics(pruned_row_groups_statistics);
                metrics.record_bytes_scanned(offset_index_bytes);
            }
            let mut out = Vec::with_capacity(morsels.len());
            for morsel in morsels {
                let row_group = morsel.row_group();
                let Some(rg_rows) = metadata.row_group_row_count(row_group) else {
                    return Err(ArrowError::InvalidRowGroup {
                        index: row_group,
                        row_group_count: rg_count,
                    });
                };
                let ranges = morsel.row_ranges();
                if let [single] = ranges
                    && single.start == 0
                    && single.end == rg_rows
                {
                    if rg_rows > 0 {
                        out.push(ResolvedMorsel {
                            row_group,
                            sub_selection: MorselSelection::All,
                        });
                    }
                    continue;
                }
                let validated = validate_row_ranges_u32(ranges, rg_rows)?;
                if validated.is_empty() {
                    continue;
                }
                if u32::try_from(rg_rows).is_err() {
                    return Err(ArrowError::InvalidRowSelection {
                        reason: format!(
                            "row group {row_group} row count {rg_rows} exceeds u32::MAX"
                        ),
                    });
                }
                let sub_selection = if let [single] = validated.as_slice() {
                    if single.start == 0 && u64::from(single.end) == rg_rows {
                        MorselSelection::All
                    } else {
                        MorselSelection::Range(single.clone())
                    }
                } else {
                    MorselSelection::Ranges(validated)
                };
                out.push(ResolvedMorsel {
                    row_group,
                    sub_selection,
                });
            }
            Ok((out, preloaded_offset_indexes))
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
    let max_bytes = usize::try_from(limits.page_size_max())
        .unwrap_or(usize::MAX)
        .clamp(MIN_RANGE_BITMASK_BYTES, MAX_RANGE_BITMASK_BYTES);
    sub_selection.build_bitmask(rg_rows_u32, max_bytes)
}

/// Filter and selection configuration attached to a [`RowGroupDecoder`].
pub(crate) struct RowGroupDecodeConfig<'a> {
    pub(crate) selection: Option<Vec<u8>>,
    pub(crate) deferred_filters: Vec<(u32, Vec<DeferredPredicate>)>,
    pub(crate) batch_predicates: &'a [CompiledBatchPredicate],
    pub(crate) read_options: ReadOptions,
}

/// Constructs a [`RowGroupDecoder`] for `rg_idx` and attaches any Stage 4a selection
/// bitmask, Stage 4b deferred filters, and precompiled [`CompiledBatchPredicate`]s.
#[expect(
    clippy::too_many_arguments,
    reason = "internal helper wiring scan state, decode config, reuse pool, and facts buffer"
)]
pub(crate) fn prepare_row_group_decoder(
    plan: Arc<ArrowSchemaPlan>,
    parquet_schema: Arc<ParquetSchema>,
    metadata: &Metadata,
    rg_idx: u32,
    limits: &Limits,
    config: RowGroupDecodeConfig<'_>,
    reuse: Option<DecoderReuse>,
    facts: &mut ChunkFacts,
) -> Result<RowGroupDecoder, ArrowError> {
    let mut decoder = RowGroupDecoder::try_new_with_reuse(
        plan,
        parquet_schema,
        metadata,
        rg_idx,
        limits,
        config.read_options,
        reuse,
        facts,
    )?;
    if let Some(bitmask) = config.selection {
        decoder = decoder.with_row_selection(bitmask)?;
    }
    if !config.deferred_filters.is_empty() {
        decoder = decoder.with_deferred_filters(config.deferred_filters);
    }
    if !config.batch_predicates.is_empty() {
        decoder = decoder.with_compiled_batch_predicates(config.batch_predicates);
    }
    Ok(decoder)
}

/// Returns `Some((start, bytes))` from `slices` (sorted by ascending start offset) if a
/// single slice completely covers `range`.
#[inline]
pub(crate) fn find_covering_slice<'a>(
    slices: &'a [(u64, Bytes)],
    range: &Range<u64>,
) -> Option<&'a (u64, Bytes)> {
    let entry = find_prefix_slice(slices, range.start)?;
    let end = entry.0.saturating_add(entry.1.len() as u64);
    (range.end <= end).then_some(entry)
}

/// Returns `Some((start, bytes))` from `slices` (sorted by ascending start offset) if a
/// slice covers `offset` (`start <= offset < start + bytes.len()`).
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

/// Fetched column chunks (contiguous or sparse page ranges) for a single row group,
/// backed by [`Bytes`] slices sorted by starting file offset per column.
pub(crate) struct FetchedChunks {
    pub(crate) chunks: HashMap<u32, Vec<(u64, Bytes)>>,
}

impl FetchedChunks {
    pub(crate) fn new(chunks: HashMap<u32, Vec<(u64, Bytes)>>) -> Self {
        debug_assert!(
            chunks.values().all(|slices| slices.windows(2).all(|w| {
                let end0 = w[0].0.saturating_add(w[0].1.len() as u64);
                let end1 = w[1].0.saturating_add(w[1].1.len() as u64);
                w[0].0 <= w[1].0 && (w[1].1.is_empty() || end0 < end1)
            })),
            "FetchedChunks column slices must be sorted by ascending start with strictly increasing non-empty ends"
        );
        Self { chunks }
    }
}

impl ChunkDataSource for FetchedChunks {
    #[inline]
    fn chunk_bytes(&self, column: u32) -> Option<ChunkBytes<'_>> {
        slice_first(self.chunks.get(&column)?)
    }

    #[inline]
    fn chunk_bytes_at(&self, column: u32, offset: u64) -> Option<ChunkBytes<'_>> {
        slice_at(self.chunks.get(&column)?, offset)
    }

    #[inline]
    fn chunk_bytes_owned_at(&self, column: u32, offset: u64, len: usize) -> Option<Bytes> {
        slice_owned_at(self.chunks.get(&column)?, offset, len)
    }
}

/// Target number of batches evaluated per streaming chunk in two-phase deferred filtering.
const DEFERRED_CHUNK_BATCHES: usize = 4;

/// Hard upper bound on selected rows buffered per streaming chunk in two-phase deferred
/// filtering.
const DEFERRED_CHUNK_ROWS_MAX: usize = 65_536;

fn deferred_chunk_row_budget(batch_size: usize, row_budget: Option<usize>) -> usize {
    let default_chunk = batch_size
        .max(1)
        .saturating_mul(DEFERRED_CHUNK_BATCHES)
        .min(DEFERRED_CHUNK_ROWS_MAX);
    match row_budget {
        Some(limit) => limit.max(1).min(default_chunk),
        None => default_chunk,
    }
}

/// Bounded chunk of Stage 4b deferred spans evaluated before fetching payload pages.
pub(crate) struct DeferredChunk {
    pub(crate) spans: Vec<DeferredSpan>,
    pub(crate) exhausted: bool,
}

pub(crate) fn collect_deferred_chunk(
    decoder: &mut RowGroupDecoder,
    filter_fetched: &FetchedChunks,
    batch_size: usize,
    row_budget: Option<usize>,
) -> Result<DeferredChunk, ArrowError> {
    let chunk_budget = deferred_chunk_row_budget(batch_size, row_budget);
    let mut spans = Vec::new();
    let mut total_selected = 0_usize;
    let mut exhausted = false;
    while total_selected < chunk_budget {
        let remaining_limit = row_budget.map(|budget| budget.saturating_sub(total_selected));
        if remaining_limit == Some(0) {
            break;
        }
        let Some(span) = decoder.next_deferred_span(filter_fetched, batch_size, remaining_limit)?
        else {
            exhausted = true;
            break;
        };
        total_selected = total_selected.saturating_add(span.selected());
        spans.push(span);
    }
    if decoder.remaining_rows() == 0 {
        exhausted = true;
    }
    Ok(DeferredChunk { spans, exhausted })
}

#[cfg(test)]
mod tests {
    use parkay::Limits;

    use super::{
        MAX_RANGE_BITMASK_BYTES, MIN_RANGE_BITMASK_BYTES, build_range_bitmask,
        build_range_bitmask_capped,
    };
    use crate::ArrowError;

    #[test]
    fn build_range_bitmask_rejects_forged_u32_max_without_allocating() {
        let err = build_range_bitmask(u32::MAX, 0..1).unwrap_err();
        assert!(
            matches!(err, ArrowError::InvalidRowSelection { .. }),
            "expected InvalidRowSelection, got {err:?}"
        );

        // Just above the 64 MiB cap (536,870,913 rows -> 64 MiB + 1 byte) must also fail.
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
        let cap = usize::try_from(tight.page_size_max())
            .unwrap()
            .clamp(MIN_RANGE_BITMASK_BYTES, MAX_RANGE_BITMASK_BYTES);
        assert_eq!(cap, 16 * 1024);

        // 200,000 rows requires 25,000 bytes > 16,384 bytes -> rejected.
        let err = build_range_bitmask_capped(200_000, 0..100, cap).unwrap_err();
        assert!(matches!(err, ArrowError::InvalidRowSelection { .. }));

        // 100 rows sets only bits 10..20.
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
        use bytes::Bytes;

        let mut slices = vec![
            (100, Bytes::from(vec![1_u8; 100])),
            (200, Bytes::from(vec![2_u8; 100])),
        ];
        super::insert_sorted_slices(&mut slices, [(100, Bytes::from(vec![3_u8; 300]))]);
        assert_eq!(slices.len(), 1);
        assert_eq!(slices[0].0, 100);
        assert_eq!(slices[0].1.len(), 300);
        assert!(super::slice_at(&slices, 100).is_some());
        assert!(super::slice_at(&slices, 200).is_some());
        assert!(super::slice_at(&slices, 300).is_some());
        assert!(super::find_prefix_slice(&slices, 300).is_some());
        assert!(super::slice_at(&slices, 400).is_none());

        // Partially overlapping non-subsumed slices keep strictly increasing ends.
        super::insert_sorted_slices(&mut slices, [(250, Bytes::from(vec![4_u8; 250]))]);
        assert_eq!(slices.len(), 2);
        assert!(super::slice_at(&slices, 150).is_some());
        assert!(super::slice_at(&slices, 350).is_some());
        assert!(super::slice_at(&slices, 450).is_some());
    }
}
