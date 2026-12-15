//! `DataFusion` [`FileSource`] and [`FileOpener`] implementations backed by
//! [`ParquetRecordBatchStream`](parkay_arrow::ParquetRecordBatchStream).

use std::fmt::{self, Formatter};
use std::ops::Range;
use std::sync::Arc;

use arrow_array::{RecordBatch, RecordBatchOptions};
use arrow_schema::SchemaRef;
use datafusion_common::config::ConfigOptions;
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_common::{DataFusionError, Result as DFResult};
use datafusion_datasource::file::FileSource;
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_datasource::file_stream::{FileOpenFuture, FileOpener};
use datafusion_datasource::projection::{ProjectionOpener, SplitProjection};
use datafusion_datasource::{FileRange, PartitionedFile, TableSchema};
use datafusion_physical_expr::projection::ProjectionExprs;
use datafusion_physical_expr::utils::collect_columns;
use datafusion_physical_expr::{PhysicalExpr, conjunction};
use datafusion_physical_plan::filter_pushdown::{FilterPushdownPropagation, PushedDown};
use datafusion_physical_plan::metrics::ExecutionPlanMetricsSet;
use datafusion_physical_plan::{DisplayFormatType, apply_expression_roots};
use futures_util::{FutureExt, StreamExt};
use object_store::{ObjectMeta, ObjectStore};
use parkay::Limits;
use parkay::metadata::{ChunkFacts, ChunkSlot, Columns, Metadata, PageIndexLocations, Request};
use parkay::pruning::{OffsetIndex, PageLocation};
use parkay_arrow::{
    ArrowError, AsyncFileReader, BatchPredicate, ParquetRecordBatchStreamBuilder, Projection,
    RowFilter, RowGroupMorsel,
};

use crate::filter::{
    DataFusionBatchPredicate, DataFusionDynamicRowFilter, DynamicBatchPredicate,
    can_pushdown_filter, split_static_and_dynamic_filters, translate_phys_expr_to_column_filters,
};
use crate::options::ParkayOptions;
use crate::reader::ObjectStoreReader;

const DEFAULT_BATCH_SIZE: usize = 8192;

/// `DataFusion` [`FileSource`] for scanning Parquet files with Parkay.
///
/// Supports column projection pushdown, static & dynamic (`TopK` / hash-join) filter
/// pushdown, sub-row-group byte-range repartitioning, and two-phase lazy column
/// fetching via [`ParquetRecordBatchStreamBuilder`].
#[derive(Debug, Clone)]
pub struct ParkaySource {
    table_schema: TableSchema,
    options: ParkayOptions,
    batch_size: Option<usize>,
    predicate: Option<Arc<dyn PhysicalExpr>>,
    projection: SplitProjection,
    metrics: ExecutionPlanMetricsSet,
}

impl ParkaySource {
    /// Creates a new [`ParkaySource`] for `table_schema` with default [`ParkayOptions`].
    #[must_use]
    pub fn new(table_schema: TableSchema) -> Self {
        let projection = SplitProjection::unprojected(&table_schema);
        Self {
            table_schema,
            options: ParkayOptions::new(),
            batch_size: None,
            predicate: None,
            projection,
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }

    /// Configures [`ParkayOptions`] for this source.
    #[must_use]
    pub fn with_options(mut self, options: ParkayOptions) -> Self {
        self.options = options;
        self
    }

    /// The configured [`ParkayOptions`].
    #[must_use]
    pub const fn options(&self) -> &ParkayOptions {
        &self.options
    }

    /// Attaches a filter predicate in terms of the unprojected table schema.
    #[must_use]
    pub fn with_predicate(mut self, predicate: Arc<dyn PhysicalExpr>) -> Self {
        self.predicate = Some(predicate);
        self
    }
}

impl FileSource for ParkaySource {
    fn create_file_opener(
        &self,
        object_store: Arc<dyn ObjectStore>,
        _base_config: &FileScanConfig,
        _partition: usize,
    ) -> DFResult<Arc<dyn FileOpener>> {
        let batch_size = self
            .options
            .batch_size()
            .or(self.batch_size)
            .unwrap_or(DEFAULT_BATCH_SIZE);

        let inner: Arc<dyn FileOpener> = Arc::new(ParkayOpener {
            object_store,
            file_schema: Arc::clone(self.table_schema.file_schema()),
            options: self.options.clone(),
            batch_size,
            file_indices: self.projection.file_indices.clone(),
            predicate: self.predicate.clone(),
        });

        ProjectionOpener::try_new(
            self.projection.clone(),
            inner,
            self.table_schema.file_schema(),
        )
    }

    fn table_schema(&self) -> &TableSchema {
        &self.table_schema
    }

    fn with_batch_size(&self, batch_size: usize) -> Arc<dyn FileSource> {
        let mut updated = self.clone();
        updated.batch_size = Some(batch_size);
        Arc::new(updated)
    }

    fn filter(&self) -> Option<Arc<dyn PhysicalExpr>> {
        self.predicate.clone()
    }

    fn exact_filter(&self) -> Option<Arc<dyn PhysicalExpr>> {
        if self.options.pushdown_filters() {
            self.predicate.clone()
        } else {
            None
        }
    }

    fn projection(&self) -> Option<&ProjectionExprs> {
        Some(&self.projection.source)
    }

    fn metrics(&self) -> &ExecutionPlanMetricsSet {
        &self.metrics
    }

    fn file_type(&self) -> &'static str {
        "parquet"
    }

    fn fmt_extra(&self, t: DisplayFormatType, f: &mut Formatter<'_>) -> fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                if let Some(predicate) = &self.predicate {
                    write!(f, ", predicate={predicate}")?;
                }
                Ok(())
            }
            DisplayFormatType::TreeRender => Ok(()),
        }
    }

    fn try_pushdown_projection(
        &self,
        projection: &ProjectionExprs,
    ) -> DFResult<Option<Arc<dyn FileSource>>> {
        let mut updated = self.clone();
        let merged = self.projection.source.try_merge(projection)?;
        updated.projection = SplitProjection::new(self.table_schema.file_schema(), &merged);
        Ok(Some(Arc::new(updated)))
    }

    fn try_pushdown_filters(
        &self,
        filters: Vec<Arc<dyn PhysicalExpr>>,
        _config: &ConfigOptions,
    ) -> DFResult<FilterPushdownPropagation<Arc<dyn FileSource>>> {
        let file_schema = self.table_schema.file_schema();
        let mut pushdown_flags = Vec::with_capacity(filters.len());
        let mut accepted = Vec::new();

        for filter in filters {
            if can_pushdown_filter(&filter, file_schema) {
                accepted.push(filter);
                pushdown_flags.push(PushedDown::Yes);
            } else {
                pushdown_flags.push(PushedDown::No);
            }
        }

        if accepted.is_empty() {
            return Ok(FilterPushdownPropagation::with_parent_pushdown_result(
                pushdown_flags,
            ));
        }

        let mut updated = self.clone();
        let combined = match updated.predicate {
            Some(existing) => conjunction(std::iter::once(existing).chain(accepted)),
            None => conjunction(accepted),
        };
        updated.predicate = Some(combined);
        let updated: Arc<dyn FileSource> = Arc::new(updated);

        if !self.options.pushdown_filters() {
            return Ok(FilterPushdownPropagation::with_parent_pushdown_result(vec![
                PushedDown::No;
                pushdown_flags
                    .len()
            ])
            .with_updated_node(updated));
        }

        Ok(
            FilterPushdownPropagation::with_parent_pushdown_result(pushdown_flags)
                .with_updated_node(updated),
        )
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DFResult<TreeNodeRecursion>,
    ) -> DFResult<TreeNodeRecursion> {
        apply_expression_roots(
            self.predicate
                .iter()
                .chain(self.projection.source.iter().map(|expr| &expr.expr)),
            f,
        )
    }
}

/// Per-file async opener used by [`ParkaySource`].
#[derive(Debug)]
struct ParkayOpener {
    object_store: Arc<dyn ObjectStore>,
    file_schema: SchemaRef,
    options: ParkayOptions,
    batch_size: usize,
    file_indices: Vec<usize>,
    predicate: Option<Arc<dyn PhysicalExpr>>,
}

impl FileOpener for ParkayOpener {
    fn open(&self, partitioned_file: PartitionedFile) -> DFResult<FileOpenFuture> {
        let store = Arc::clone(&self.object_store);
        let file_schema = Arc::clone(&self.file_schema);
        let options = self.options.clone();
        let batch_size = self.batch_size;
        let output_file_indices = self.file_indices.clone();
        let predicate = self.predicate.clone();

        Ok(async move {
            let reader =
                ObjectStoreReader::from_meta(Arc::clone(&store), &partitioned_file.object_meta);
            let builder = ParquetRecordBatchStreamBuilder::try_new_with_options(
                reader,
                options.limits(),
                options.schema_options(),
            )
            .await
            .map_err(parkay_err_to_df)?
            .with_batch_size(batch_size)
            .with_coalesce_config(options.coalesce_config());

            let (mut builder, read_file_indices) = configure_builder_filters(
                builder,
                &output_file_indices,
                predicate.as_ref(),
                &file_schema,
                &options,
            )?;

            if let Some(range) = partitioned_file.range.as_ref() {
                let morsels = plan_morsels_in_range(
                    builder.metadata(),
                    builder.plan().leaf_columns(),
                    range,
                    partitioned_file.object_meta.size,
                    store,
                    &partitioned_file.object_meta,
                    &options.limits(),
                )
                .await?;
                builder = builder.with_morsels(morsels);
            }

            let output_col_count = output_file_indices.len();
            let trimmed_schema = if read_file_indices.len() > output_col_count {
                let fields: Vec<_> = builder
                    .arrow_schema()
                    .fields()
                    .iter()
                    .take(output_col_count)
                    .cloned()
                    .collect();
                Some(Arc::new(arrow_schema::Schema::new_with_metadata(
                    fields,
                    builder.arrow_schema().metadata().clone(),
                )))
            } else {
                None
            };

            let stream = builder.build().map_err(parkay_err_to_df)?;
            let mapped = stream.map(move |item| {
                let batch = item.map_err(DataFusionError::from)?;
                match &trimmed_schema {
                    Some(schema) => trim_batch(&batch, schema, output_col_count),
                    None => Ok(batch),
                }
            });

            Ok(mapped.boxed())
        }
        .boxed())
    }
}

fn configure_builder_filters(
    mut builder: ParquetRecordBatchStreamBuilder<ObjectStoreReader>,
    output_file_indices: &[usize],
    predicate: Option<&Arc<dyn PhysicalExpr>>,
    file_schema: &SchemaRef,
    options: &ParkayOptions,
) -> DFResult<(
    ParquetRecordBatchStreamBuilder<ObjectStoreReader>,
    Vec<usize>,
)> {
    let mut read_file_indices = output_file_indices.to_vec();
    let mut static_row_filters = Vec::new();
    let mut static_batch_exprs = Vec::new();
    let mut dynamic_filters = Vec::new();

    if let Some(pred) = predicate {
        let (static_exprs, dyn_exprs) = split_static_and_dynamic_filters(pred);
        dynamic_filters = dyn_exprs;

        for expr in static_exprs {
            let is_exact = translate_phys_expr_to_column_filters(
                &expr,
                builder.parquet_schema(),
                &mut static_row_filters,
            );
            if !is_exact && options.pushdown_filters() {
                append_missing_columns(&expr, &mut read_file_indices);
                static_batch_exprs.push(expr);
            }
        }

        for dyn_expr in &dynamic_filters {
            let cloned = Arc::clone(dyn_expr);
            let dyn_as_phys: Arc<dyn PhysicalExpr> = cloned;
            append_missing_columns(&dyn_as_phys, &mut read_file_indices);
        }
    }

    // Disable row-group prefetch when dynamic filters are active so per-row-group
    // threshold tightening takes effect immediately.
    let prefetch = options.prefetch_row_groups() && dynamic_filters.is_empty();
    builder = builder.with_prefetch_row_groups(prefetch);

    let file_arrow_schema = builder.arrow_schema();
    let mut per_file_indices = Vec::with_capacity(read_file_indices.len());
    for &idx in &read_file_indices {
        let col_name = file_schema.field(idx).name();
        let file_col_idx = file_arrow_schema.index_of(col_name).map_err(|err| {
            DataFusionError::Plan(format!(
                "column `{col_name}` not found in Parquet file schema: {err}"
            ))
        })?;
        per_file_indices.push(file_col_idx);
    }

    builder = builder
        .with_projection(&Projection::Columns(per_file_indices))
        .map_err(parkay_err_to_df)?;

    if !static_row_filters.is_empty() {
        let row_filter = RowFilter::new(static_row_filters);
        builder = builder.with_filter(&row_filter).map_err(parkay_err_to_df)?;
    }

    if !dynamic_filters.is_empty() {
        let dyn_row_filter = DataFusionDynamicRowFilter::new(
            dynamic_filters.clone(),
            Arc::new(builder.parquet_schema().clone()),
        );
        builder = builder.with_dynamic_filter(Arc::new(dyn_row_filter));

        // Prepend dynamic batch predicates before static ones so tightening thresholds
        // reject rows before evaluating heavier predicates such as `LIKE`.
        for dyn_expr in dynamic_filters {
            if let Some(pred) =
                DynamicBatchPredicate::try_new(dyn_expr, &read_file_indices, file_schema)
            {
                builder = builder
                    .with_batch_predicate(pred)
                    .map_err(parkay_err_to_df)?;
            }
        }
    }

    for expr in &static_batch_exprs {
        let pred: Arc<dyn BatchPredicate> =
            DataFusionBatchPredicate::try_new(expr, &read_file_indices, file_schema).ok_or_else(
                || {
                    DataFusionError::Internal(format!(
                        "failed to compile pushed-down batch predicate: {expr}"
                    ))
                },
            )?;
        builder = builder
            .with_batch_predicate(pred)
            .map_err(parkay_err_to_df)?;
    }

    Ok((builder, read_file_indices))
}

fn append_missing_columns(expr: &Arc<dyn PhysicalExpr>, read_file_indices: &mut Vec<usize>) {
    let mut extra: Vec<usize> = collect_columns(expr)
        .into_iter()
        .map(|col| col.index())
        .filter(|idx| !read_file_indices.contains(idx))
        .collect();
    extra.sort_unstable();
    extra.dedup();
    read_file_indices.extend(extra);
}

fn trim_batch(
    batch: &RecordBatch,
    schema: &SchemaRef,
    output_col_count: usize,
) -> DFResult<RecordBatch> {
    if output_col_count == 0 {
        let options = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
        RecordBatch::try_new_with_options(Arc::clone(schema), Vec::new(), &options)
            .map_err(DataFusionError::from)
    } else {
        let columns = batch.columns()[..output_col_count].to_vec();
        RecordBatch::try_new(Arc::clone(schema), columns).map_err(DataFusionError::from)
    }
}

enum PlannedRowGroup {
    Ready(RowGroupMorsel),
    PendingOffsetIndex {
        rg: u32,
        rg_rows: u64,
        rg_start: u64,
        rg_bytes: u64,
    },
}

/// Plans deterministic, non-overlapping sub-row-group [`RowGroupMorsel`]s for `range`.
///
/// Row groups disjoint from `range` or fully contained in `range` incur zero
/// `OffsetIndex` I/O. Row groups partially overlapping `range` fetch the driving
/// column's `OffsetIndex` in a single batched `get_byte_ranges` call and split
/// deterministically on page boundaries via [`claim_morsel_from_offset_index`],
/// falling back to midpoint assignment when no valid `OffsetIndex` is available.
async fn plan_morsels_in_range(
    metadata: &Metadata,
    projected_leaf_cols: &[u32],
    range: &FileRange,
    file_size: u64,
    store: Arc<dyn ObjectStore>,
    object_meta: &ObjectMeta,
    limits: &Limits,
) -> DFResult<Vec<RowGroupMorsel>> {
    if range.end <= range.start || range.end <= 0 {
        return Ok(Vec::new());
    }
    let range_start = u64::try_from(range.start).unwrap_or(0);
    let range_end = u64::try_from(range.end).unwrap_or(0);

    let (planned, pending_ranges) = classify_row_groups_in_range(
        metadata,
        projected_leaf_cols,
        range_start,
        range_end,
        file_size,
        limits,
    )
    .map_err(parkay_err_to_df)?;

    if pending_ranges.is_empty() {
        let mut morsels = Vec::with_capacity(planned.len());
        for item in planned {
            if let PlannedRowGroup::Ready(morsel) = item {
                morsels.push(morsel);
            }
        }
        return Ok(morsels);
    }

    let mut oi_reader = ObjectStoreReader::from_meta(store, object_meta);
    let fetched = oi_reader
        .get_byte_ranges(pending_ranges)
        .await
        .map_err(parkay_err_to_df)?;
    let mut fetched_iter = fetched.into_iter();
    let mut oi = OffsetIndex::new();
    let mut morsels = Vec::with_capacity(planned.len());

    for item in planned {
        match item {
            PlannedRowGroup::Ready(morsel) => morsels.push(morsel),
            PlannedRowGroup::PendingOffsetIndex {
                rg,
                rg_rows,
                rg_start,
                rg_bytes,
            } => {
                let Some(bytes) = fetched_iter.next() else {
                    return Err(DataFusionError::Internal(
                        "object store returned fewer byte ranges than requested for OffsetIndex"
                            .to_owned(),
                    ));
                };
                oi.decode(&bytes, rg_rows, limits)
                    .map_err(|err| parkay_err_to_df(ArrowError::from(err)))?;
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
                }
            }
        }
    }

    Ok(morsels)
}

fn classify_row_groups_in_range(
    metadata: &Metadata,
    projected_leaf_cols: &[u32],
    range_start: u64,
    range_end: u64,
    file_size: u64,
    limits: &Limits,
) -> Result<(Vec<PlannedRowGroup>, Vec<Range<u64>>), ArrowError> {
    let rg_count = metadata.row_group_count();
    if rg_count == 0 {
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
    let candidate_cols: &[u32] = if !projected_leaf_cols.is_empty() {
        projected_leaf_cols
    } else if metadata.column_count() > 0 {
        &fallback_col
    } else {
        &[]
    };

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

        if let Some(oi_range) = driving_oi {
            pending_ranges.push(oi_range);
            planned.push(PlannedRowGroup::PendingOffsetIndex {
                rg,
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

const fn midpoint_in_range(rg_start: u64, rg_bytes: u64, range_start: u64, range_end: u64) -> bool {
    let mid = rg_start.saturating_add(rg_bytes / 2);
    mid >= range_start && mid < range_end
}

/// Picks the driving column's `OffsetIndex` byte range among `candidate_cols` in `rg`:
/// requires a non-empty, in-bounds `OffsetIndex` within `limits.page_index_size_max()`,
/// selecting the column with the largest `compressed_size()` (tie-breaking by smallest
/// Parquet leaf column index).
fn pick_driving_offset_index(
    metadata: &Metadata,
    rg: u32,
    candidate_cols: &[u32],
    file_size: u64,
    limits: &Limits,
    facts: &mut ChunkFacts,
) -> Result<Option<Range<u64>>, ArrowError> {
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

    Ok(best.map(|(_, _, range)| range))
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

pub(crate) fn parkay_err_to_df(err: ArrowError) -> DataFusionError {
    DataFusionError::External(Box::new(err))
}

#[cfg(test)]
mod tests {
    use parkay::Limits;
    use parkay::pruning::OffsetIndex;

    use super::{claim_morsel_from_offset_index, midpoint_in_range};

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
