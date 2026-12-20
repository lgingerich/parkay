//! Shared sans-I/O row-group preparation helpers used across synchronous
//! [`ParquetRecordBatchReader`](super::ParquetRecordBatchReader), asynchronous
//! `ParquetRecordBatchStream`, and sans-I/O [`ParquetPushDecoder`](super::ParquetPushDecoder).

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::{DataType, SchemaRef};
use bytes::Bytes;
use parkay::Limits;
use parkay::index::OffsetIndex;
use parkay::read::column::{ChunkBytes, ReadOptions};
use parkay::read::metadata::{
    ChunkFacts, ChunkSlot, Columns, Metadata, PageIndexLocations, Request,
};
use parkay::schema::Schema as ParquetSchema;

use super::options::FilterFlags;
use super::{DEFAULT_BATCH_SIZE, ParquetFile};
use crate::ArrowError;
use crate::read::decoder::{
    ChunkDataSource, CompiledBatchPredicate, DecoderReuse, DeferredSpan, RowGroupDecoder,
};
use crate::read::filter::pipeline::{
    FilterRunConfig, FilterStep, PendingFilter, RowGroupFilterController, RowGroupFilterPlan,
    check_page_index_limit,
};
use crate::read::filter::{
    BatchPredicate, CompiledFilter, DeferredPredicate, DynamicRowFilter, RowFilter,
};
use crate::read::metrics::ArrowReaderMetrics;
use crate::read::schema::{ArrowSchemaPlan, LazySchemaPlan, Projection};
pub(crate) use crate::read::selection::{
    MorselSelection, RowGroupMorsel, compact_sorted_slices, partition_required_ranges,
    partition_required_ranges_with_cache, selection_for_morsel, slice_at, slice_first,
    slice_owned_at, validate_row_ranges_u32,
};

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
    pub(crate) plan: LazySchemaPlan,
    pub(crate) limits: Limits,
    pub(crate) batch_size: usize,
    pub(crate) offset: usize,
    pub(crate) limit: Option<usize>,
    pub(crate) row_selection: RowGroupSelection,
    pub(crate) filter: Option<(RowFilter, CompiledFilter)>,
    pub(crate) dynamic_filter: Option<Arc<dyn DynamicRowFilter>>,
    pub(crate) batch_predicates: Vec<Arc<dyn BatchPredicate>>,
    pub(crate) read_options: ReadOptions,
    pub(crate) filter_flags: FilterFlags,
    pub(crate) metrics: Option<Arc<ArrowReaderMetrics>>,
}

impl ReaderBuilderState {
    pub(crate) fn from_file(file: ParquetFile) -> Self {
        let (metadata, parquet_schema, plan, limits, read_options, filter_flags) =
            file.into_parts();
        Self {
            metadata,
            parquet_schema,
            plan,
            limits,
            batch_size: DEFAULT_BATCH_SIZE,
            offset: 0,
            limit: None,
            row_selection: RowGroupSelection::All,
            filter: None,
            dynamic_filter: None,
            batch_predicates: Vec::new(),
            read_options,
            filter_flags,
            metrics: None,
        }
    }

    pub(crate) fn apply_projection(&mut self, projection: &Projection) -> Result<(), ArrowError> {
        self.plan = self
            .plan
            .project(projection, &self.metadata, &self.parquet_schema)?;
        Ok(())
    }

    pub(crate) fn apply_row_index_column(
        &mut self,
        name: impl Into<String>,
    ) -> Result<(), ArrowError> {
        self.plan = self
            .plan
            .map_virtual_column(|plan| plan.with_row_index_column(name))?;
        Ok(())
    }

    pub(crate) fn apply_row_group_index_column(
        &mut self,
        name: impl Into<String>,
    ) -> Result<(), ArrowError> {
        self.plan = self
            .plan
            .map_virtual_column(|plan| plan.with_row_group_index_column(name))?;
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
        self.plan.resolve(&self.metadata, &self.parquet_schema)
    }

    pub(crate) fn arrow_schema(&self) -> &SchemaRef {
        self.resolved_plan().arrow_schema()
    }

    pub(crate) fn field_index(&self, arrow_field_name: &str) -> Option<usize> {
        self.plan.base().field_index(arrow_field_name)
    }

    pub(crate) fn flat_leaf_column(&self, arrow_field_name: &str) -> Option<u32> {
        self.plan.base().flat_leaf_column(arrow_field_name)
    }

    pub(crate) fn flat_leaf_value_type(&self, arrow_field_name: &str) -> Option<&DataType> {
        self.plan.base().flat_leaf_value_type(arrow_field_name)
    }

    pub(crate) fn leaf_columns(&self) -> &[u32] {
        self.plan.base().leaf_columns()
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

    pub(crate) fn into_scan_state(self) -> Result<(RowGroupScanState, RowWindow), ArrowError> {
        if self.batch_size == 0 {
            return Err(ArrowError::InvalidBatchSize {
                batch_size: self.batch_size,
            });
        }
        let plan = self
            .plan
            .into_resolved(&self.metadata, &self.parquet_schema)?;
        let batch_predicates = self
            .batch_predicates
            .into_iter()
            .map(|predicate| {
                CompiledBatchPredicate::try_new(&plan, &self.parquet_schema, predicate)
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
            &plan,
            &self.parquet_schema,
            FilterRunConfig {
                read_options: self.read_options,
                flags: self.filter_flags,
                has_batch_predicates: !batch_predicates.is_empty(),
            },
            self.metrics.clone(),
        );
        Ok((
            RowGroupScanState {
                metadata: self.metadata,
                parquet_schema: self.parquet_schema,
                plan,
                limits: self.limits,
                batch_size: self.batch_size,
                read_options: self.read_options,
                filter_flags: self.filter_flags,
                morsels,
                next_morsel_pos: 0,
                preloaded_offset_indexes,
                filter,
                batch_predicates,
                decoder_reuse: None,
                facts: ChunkFacts::new(),
                metrics: self.metrics,
            },
            window,
        ))
    }
}

/// Emits the shared builder configuration setters and metadata/schema accessors for
/// builders wrapping `state: common::ReaderBuilderState`.
macro_rules! impl_reader_builder_common {
    () => {
        /// Sets the maximum number of rows per emitted [`arrow_array::RecordBatch`]
        /// (default: `8192`).
        ///
        /// Must be at least `1`; [`Self::build`] returns [`crate::ArrowError::InvalidBatchSize`]
        /// if set to `0`.
        #[must_use]
        pub const fn with_batch_size(mut self, batch_size: usize) -> Self {
            self.state.batch_size = batch_size;
            self
        }

        /// Overrides whether Parquet page CRC-32 checksums are verified when present.
        #[must_use]
        pub const fn with_verify_checksums(mut self, verify: bool) -> Self {
            self.state.read_options = self.state.read_options.with_verify_checksums(verify);
            self
        }

        /// Overrides whether encoded pushdown is enabled during filtering and selective reads.
        #[must_use]
        pub const fn with_encoded_pushdown(mut self, encoded_pushdown: bool) -> Self {
            self.state.read_options = self
                .state
                .read_options
                .with_encoded_pushdown(encoded_pushdown);
            self
        }

        /// Skips the first `offset` output rows (after any attached filters).
        ///
        /// For unfiltered scans, leading row groups and pages before `offset` are skipped
        /// without reading or decoding their column chunks.
        #[must_use]
        pub const fn with_offset(mut self, offset: usize) -> Self {
            self.state.offset = offset;
            self
        }

        /// Stops after emitting at most `limit` output rows (after any [`Self::with_offset`]
        /// and attached filters).
        ///
        /// Trailing row groups past `limit` are never fetched or decoded. Passing `0` yields
        /// zero rows without performing any row-group I/O.
        #[must_use]
        pub const fn with_limit(mut self, limit: usize) -> Self {
            self.state.limit = Some(limit);
            self
        }

        /// Applies a column [`crate::Projection`], updating [`Self::arrow_schema`] immediately.
        ///
        /// # Errors
        ///
        /// Returns [`crate::ArrowError::InvalidProjection`] if the projection is invalid.
        pub fn with_projection(
            mut self,
            projection: &crate::read::Projection,
        ) -> Result<Self, crate::ArrowError> {
            self.state.apply_projection(projection)?;
            Ok(self)
        }

        /// Restricts reading to the specified row group indices (in the given order).
        ///
        /// Supersedes any previous row-group, morsel, or byte-range selection.
        #[must_use]
        pub fn with_row_groups(mut self, row_groups: impl IntoIterator<Item = u32>) -> Self {
            self.state.set_row_groups(row_groups);
            self
        }

        /// Restricts reading to the specified sub-row-group [`crate::RowGroupMorsel`]s (in
        /// the given order).
        ///
        /// Supersedes any previous row-group, morsel, or byte-range selection.
        #[must_use]
        pub fn with_morsels(
            mut self,
            morsels: impl IntoIterator<Item = crate::read::RowGroupMorsel>,
        ) -> Self {
            self.state.set_morsels(morsels);
            self
        }

        /// Reorders the currently selected row groups (or sub-row-group morsels) according to
        /// `cmp` (for example, ordering row groups by a sort column's min/max statistics to
        /// accelerate `TopK` dynamic filter convergence).
        #[must_use]
        pub fn reorder_row_groups_by(
            mut self,
            cmp: impl FnMut(u32, u32) -> std::cmp::Ordering,
        ) -> Self {
            self.state.reorder_row_groups_by(cmp);
            self
        }

        /// Attaches a [`crate::RowFilter`] enabling row-group statistics pruning,
        /// Bloom-filter pruning, page-index pruning, and late-materialization row-level
        /// filtering.
        ///
        /// Filter columns do not need to be included in the active [`crate::Projection`].
        ///
        /// # Errors
        ///
        /// Returns [`crate::ArrowError::InvalidFilter`] if any filter references an unknown
        /// or repeated column.
        pub fn with_filter(
            mut self,
            filter: &crate::read::RowFilter,
        ) -> Result<Self, crate::ArrowError> {
            self.state.set_filter(filter)?;
            Ok(self)
        }

        /// Attaches a [`crate::DynamicRowFilter`] queried before each row group to tighten
        /// pruning and late-materialization predicates as execution progresses (for example,
        /// `DataFusion` `TopK` or hash-join dynamic filter pushdown).
        ///
        /// Combined conjunctively (`AND`) with any static [`crate::RowFilter`] attached via
        /// [`Self::with_filter`].
        #[must_use]
        pub fn with_dynamic_filter(
            mut self,
            filter: std::sync::Arc<dyn crate::read::DynamicRowFilter>,
        ) -> Self {
            self.state.dynamic_filter = Some(filter);
            self
        }

        /// Appends an arbitrary [`crate::BatchPredicate`] evaluated during
        /// late-materialization filtering on the active projected [`Self::arrow_schema`].
        ///
        /// Multiple calls accumulate conjunctive (`AND`) predicates in registration order.
        /// Predicates are validated against the final projection when [`Self::build`] is
        /// called, so [`Self::add_batch_predicate`] and [`Self::with_projection`] may be
        /// called in any order.
        #[must_use]
        pub fn add_batch_predicate(
            mut self,
            predicate: std::sync::Arc<dyn crate::read::BatchPredicate>,
        ) -> Self {
            self.state.batch_predicates.push(predicate);
            self
        }

        /// Attaches a shared [`crate::ArrowReaderMetrics`] collector to record
        /// row-group/page pruning, pushdown row counts, and bytes scanned.
        #[must_use]
        pub fn with_metrics(
            mut self,
            metrics: std::sync::Arc<crate::read::ArrowReaderMetrics>,
        ) -> Self {
            self.state.set_metrics(metrics);
            self
        }

        /// Appends a virtual non-null `Int64` column reporting each surviving row's 0-based
        /// file-wide row index (`0..file_rows`).
        ///
        /// # Errors
        ///
        /// Returns [`crate::ArrowError::InvalidProjection`] if `name` collides with an
        /// existing field.
        pub fn with_row_index_column(
            mut self,
            name: impl Into<String>,
        ) -> Result<Self, crate::ArrowError> {
            self.state.apply_row_index_column(name)?;
            Ok(self)
        }

        /// Appends a virtual non-null `Int32` column reporting each surviving row's 0-based
        /// Parquet row group index (`0..row_group_count`).
        ///
        /// # Errors
        ///
        /// Returns [`crate::ArrowError::InvalidProjection`] if `name` collides with an
        /// existing field.
        pub fn with_row_group_index_column(
            mut self,
            name: impl Into<String>,
        ) -> Result<Self, crate::ArrowError> {
            self.state.apply_row_group_index_column(name)?;
            Ok(self)
        }

        /// The resolved Arrow [`arrow_schema::SchemaRef`] (reflecting any projection already
        /// applied).
        #[must_use]
        pub fn arrow_schema(&self) -> &arrow_schema::SchemaRef {
            self.state.arrow_schema()
        }

        /// The opened Parquet [`parkay::read::metadata::Metadata`].
        #[must_use]
        pub fn metadata(&self) -> &parkay::read::metadata::Metadata {
            &self.state.metadata
        }

        /// The opened Parquet [`parkay::schema::Schema`].
        #[must_use]
        pub fn parquet_schema(&self) -> &parkay::schema::Schema {
            &self.state.parquet_schema
        }

        /// Shared [`std::sync::Arc`] handle to the opened Parquet [`parkay::schema::Schema`].
        #[must_use]
        pub const fn parquet_schema_arc(&self) -> &std::sync::Arc<parkay::schema::Schema> {
            &self.state.parquet_schema
        }

        /// The compiled [`crate::ArrowSchemaPlan`].
        #[must_use]
        pub fn plan(&self) -> &crate::read::ArrowSchemaPlan {
            self.state.resolved_plan()
        }

        /// Returns the top-level Arrow field index matching `arrow_field_name`, without
        /// triggering full-schema dictionary inspection.
        #[must_use]
        pub fn field_index(&self, arrow_field_name: &str) -> Option<usize> {
            self.state.field_index(arrow_field_name)
        }

        /// Returns the Parquet leaf column index for a top-level scalar Arrow field named
        /// `arrow_field_name`, without triggering full-schema dictionary inspection.
        #[must_use]
        pub fn flat_leaf_column(&self, arrow_field_name: &str) -> Option<u32> {
            self.state.flat_leaf_column(arrow_field_name)
        }

        /// Returns the underlying value [`arrow_schema::DataType`] (unwrapping any
        /// `Dictionary(_, V)`) for a top-level scalar Arrow field named `arrow_field_name`,
        /// without triggering full-schema dictionary inspection.
        #[must_use]
        pub fn flat_leaf_value_type(
            &self,
            arrow_field_name: &str,
        ) -> Option<&arrow_schema::DataType> {
            self.state.flat_leaf_value_type(arrow_field_name)
        }
    };
}
pub(crate) use impl_reader_builder_common;

/// Shared row-group iteration and filter-planning state for synchronous
/// [`ParquetRecordBatchReader`], asynchronous `RgFetcher`, and sans-I/O `ParquetPushDecoder`.
pub(crate) struct RowGroupScanState {
    pub(crate) metadata: Arc<Metadata>,
    pub(crate) parquet_schema: Arc<ParquetSchema>,
    pub(crate) plan: Arc<ArrowSchemaPlan>,
    pub(crate) limits: Limits,
    pub(crate) batch_size: usize,
    pub(crate) read_options: ReadOptions,
    pub(crate) morsels: Vec<ResolvedMorsel>,
    pub(crate) next_morsel_pos: usize,
    pub(crate) preloaded_offset_indexes: HashMap<(u32, u32), OffsetIndex>,
    pub(crate) filter: RowGroupFilterController,
    pub(crate) batch_predicates: Vec<CompiledBatchPredicate>,
    pub(crate) decoder_reuse: Option<DecoderReuse>,
    pub(crate) facts: ChunkFacts,
    pub(crate) metrics: Option<Arc<ArrowReaderMetrics>>,
    pub(crate) filter_flags: FilterFlags,
}

impl RowGroupScanState {
    pub(crate) fn plan_offset_index_fetches(
        &self,
        columns: &[u32],
        rg_idx: u32,
        existing: &HashMap<u32, OffsetIndex>,
    ) -> Result<Vec<(u32, Range<u64>)>, ArrowError> {
        if !self.filter_flags.page_index_pruning() {
            return Ok(Vec::new());
        }
        plan_offset_index_fetches(&self.metadata, columns, rg_idx, &self.limits, existing)
    }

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
        while let Some(morsel) = self.morsels.get(self.next_morsel_pos).cloned() {
            self.next_morsel_pos += 1;
            if self.metadata.row_group_row_count(morsel.row_group) == Some(0)
                || morsel.sub_selection.is_empty()
            {
                // Empty row groups and empty morsels have zero rows to emit and may carry
                // zero-length column chunks; skip them before running filters or I/O.
                continue;
            }
            return Some(morsel);
        }
        None
    }

    #[cfg(feature = "async")]
    pub(crate) fn has_more_morsels(&self) -> bool {
        self.next_morsel_pos < self.morsels.len()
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
