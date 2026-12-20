//! `DataFusion` [`FileSource`] and [`FileOpener`] implementations backed by
//! [`ParquetRecordBatchStream`](parkay_arrow::ParquetRecordBatchStream).

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt::{self, Formatter};
use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch, RecordBatchOptions, new_null_array};
use arrow_schema::{DataType, FieldRef, Schema, SchemaRef};
use datafusion_common::arrow::compute::{cast, filter_record_batch};
use datafusion_common::config::ConfigOptions;
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_common::{DataFusionError, Result as DFResult, ScalarValue};
use datafusion_datasource::file::FileSource;
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_datasource::file_stream::{FileOpenFuture, FileOpener};
use datafusion_datasource::projection::{ProjectionOpener, SplitProjection};
use datafusion_datasource::{PartitionedFile, TableSchema};
use datafusion_physical_expr::expressions::{Column, DynamicFilterPhysicalExpr};
use datafusion_physical_expr::projection::ProjectionExprs;
use datafusion_physical_expr::utils::collect_columns;
use datafusion_physical_expr::{
    EquivalenceProperties, LexOrdering, PhysicalExpr, PhysicalSortExpr, conjunction,
};
use datafusion_physical_plan::filter_pushdown::{FilterPushdownPropagation, PushedDown};
use datafusion_physical_plan::metrics::{Count, ExecutionPlanMetricsSet, MetricBuilder};
use datafusion_physical_plan::{
    DisplayFormatType, SortOrderPushdownResult, apply_expression_roots,
};
use futures_util::{FutureExt, StreamExt};
use object_store::ObjectStore;
use parkay_arrow::{
    ArrowError, BatchPredicate, DictionaryPolicy, ParquetRecordBatchStreamBuilder, Projection,
    RowFilter,
};

use crate::filter::{
    DataFusionBatchPredicate, DataFusionDynamicRowFilter, DynamicBatchPredicate, LeafResolver,
    PostFilter, can_pushdown_filter, split_static_and_dynamic_filters,
    translate_phys_expr_to_column_filters,
};
use crate::format::ParquetFileCache;
use crate::options::ParkayOptions;
use crate::reader::ObjectStoreReader;
use crate::stats::row_group_sort_keys;

const DEFAULT_BATCH_SIZE: usize = 8192;
const SCHEMA_DEPTH_MAX: u16 = 256;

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
    sort_order: Option<LexOrdering>,
    file_cache: Arc<ParquetFileCache>,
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
            sort_order: None,
            file_cache: Arc::new(ParquetFileCache::new()),
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }

    /// Configures [`ParkayOptions`] for this source.
    #[must_use]
    pub fn with_options(mut self, options: ParkayOptions) -> Self {
        self.options = options;
        self.file_cache = Arc::new(ParquetFileCache::new());
        self
    }

    pub(crate) fn with_file_cache(mut self, file_cache: Arc<ParquetFileCache>) -> Self {
        self.file_cache = file_cache;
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
        base_config: &FileScanConfig,
        partition: usize,
    ) -> DFResult<Arc<dyn FileOpener>> {
        let batch_size = self
            .options
            .batch_size()
            .or(self.batch_size)
            .unwrap_or(DEFAULT_BATCH_SIZE);

        let metrics = ParkayScanMetrics::new(&self.metrics, partition);
        let inner: Arc<dyn FileOpener> = Arc::new(ParkayOpener {
            object_store,
            file_schema: Arc::clone(self.table_schema.file_schema()),
            options: self.options.clone(),
            batch_size,
            limit: base_config.limit,
            file_indices: self.projection.file_indices.clone(),
            predicate: self.predicate.clone(),
            sort_order: self.sort_order.clone(),
            file_cache: Arc::clone(&self.file_cache),
            metrics,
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
                if let Some(sort_order) = &self.sort_order {
                    write!(f, ", sort_order=[{sort_order}]")?;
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
        if !self.options.pushdown_filters() {
            return Ok(FilterPushdownPropagation::with_parent_pushdown_result(
                vec![PushedDown::No; filters.len()],
            ));
        }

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

        Ok(
            FilterPushdownPropagation::with_parent_pushdown_result(pushdown_flags)
                .with_updated_node(updated),
        )
    }

    fn reorder_files(&self, mut files: Vec<PartitionedFile>) -> Vec<PartitionedFile> {
        let Some(sort_order) = &self.sort_order else {
            return files;
        };
        let first = sort_order.first();
        let Some(col) = first.expr.downcast_ref::<Column>() else {
            return files;
        };
        let Ok(col_idx) = self.table_schema.table_schema().index_of(col.name()) else {
            return files;
        };
        let descending = first.options.descending;
        files.sort_by(|a, b| {
            let key_a = file_sort_key(a, col_idx, descending);
            let key_b = file_sort_key(b, col_idx, descending);
            compare_optional_scalars(key_a, key_b, descending)
        });
        files
    }

    fn try_pushdown_sort(
        &self,
        order: &[PhysicalSortExpr],
        eq_properties: &EquivalenceProperties,
    ) -> DFResult<SortOrderPushdownResult<Arc<dyn FileSource>>> {
        if order.is_empty() {
            return Ok(SortOrderPushdownResult::Unsupported);
        }
        if eq_properties.ordering_satisfy(order.iter().cloned())? {
            let inner: Arc<dyn FileSource> = Arc::new(self.clone());
            return Ok(SortOrderPushdownResult::Exact { inner });
        }
        // Preserve DataFusion's prefix-aware TopK early termination when a proper prefix
        // of the requested ordering is already satisfied.
        for prefix_len in 1..order.len() {
            if eq_properties.ordering_satisfy(order[..prefix_len].iter().cloned())? {
                return Ok(SortOrderPushdownResult::Unsupported);
            }
        }
        let Some(col) = order[0].expr.downcast_ref::<Column>() else {
            return Ok(SortOrderPushdownResult::Unsupported);
        };
        if self
            .table_schema
            .file_schema()
            .index_of(col.name())
            .is_err()
        {
            return Ok(SortOrderPushdownResult::Unsupported);
        }
        let Some(lex) = LexOrdering::new(order.to_vec()) else {
            return Ok(SortOrderPushdownResult::Unsupported);
        };
        let mut updated = self.clone();
        updated.sort_order = Some(lex);
        let inner: Arc<dyn FileSource> = Arc::new(updated);
        Ok(SortOrderPushdownResult::Inexact { inner })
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

#[derive(Debug, Clone)]
struct ParkayScanMetrics {
    files_opened: Count,
    metadata_cache_hits: Count,
    metadata_cache_misses: Count,
    batches_emitted: Count,
    rows_emitted: Count,
}

impl ParkayScanMetrics {
    fn new(metrics: &ExecutionPlanMetricsSet, partition: usize) -> Self {
        Self {
            files_opened: MetricBuilder::new(metrics).counter("files_opened", partition),
            metadata_cache_hits: MetricBuilder::new(metrics)
                .counter("metadata_cache_hits", partition),
            metadata_cache_misses: MetricBuilder::new(metrics)
                .counter("metadata_cache_misses", partition),
            batches_emitted: MetricBuilder::new(metrics).counter("batches_emitted", partition),
            rows_emitted: MetricBuilder::new(metrics).counter("rows_emitted", partition),
        }
    }
}

/// Per-file async opener used by [`ParkaySource`].
#[derive(Debug)]
struct ParkayOpener {
    object_store: Arc<dyn ObjectStore>,
    file_schema: SchemaRef,
    options: ParkayOptions,
    batch_size: usize,
    limit: Option<usize>,
    file_indices: Vec<usize>,
    predicate: Option<Arc<dyn PhysicalExpr>>,
    sort_order: Option<LexOrdering>,
    file_cache: Arc<ParquetFileCache>,
    metrics: ParkayScanMetrics,
}

impl FileOpener for ParkayOpener {
    fn open(&self, partitioned_file: PartitionedFile) -> DFResult<FileOpenFuture> {
        let store = Arc::clone(&self.object_store);
        let file_schema = Arc::clone(&self.file_schema);
        let options = self.options.clone();
        let batch_size = self.batch_size;
        let limit = self.limit;
        let output_file_indices = self.file_indices.clone();
        let predicate = self.predicate.clone();
        let sort_order = self.sort_order.clone();
        let file_cache = Arc::clone(&self.file_cache);
        let metrics = self.metrics.clone();

        Ok(async move {
            metrics.files_opened.add(1);
            let mut reader =
                ObjectStoreReader::from_meta(Arc::clone(&store), &partitioned_file.object_meta);
            let mut reader_options = options.reader_options().clone();
            // When `infer_schema` unified mixed dictionary/plain files into plain value
            // types, materializing directly during Parquet decode avoids per-batch casts.
            let materialize_dict =
                options.preserve_dictionary() && !schema_contains_dictionary(&file_schema);
            if materialize_dict {
                let schema_options = reader_options
                    .schema_options()
                    .with_dictionary_policy(DictionaryPolicy::Materialize);
                reader_options = reader_options.with_schema_options(schema_options);
            }
            let (file, cache_hit) = file_cache
                .get_or_open_with_hit(
                    &mut reader,
                    &partitioned_file.object_meta,
                    &reader_options,
                    materialize_dict,
                )
                .await
                .map_err(parkay_err_to_df)?;
            if cache_hit {
                metrics.metadata_cache_hits.add(1);
            } else {
                metrics.metadata_cache_misses.add(1);
            }
            // Resolve leading sort-column leaf before projection shrinks the builder plan.
            let sort_leaf = sort_order.as_ref().and_then(|lex| {
                let col = lex.first().expr.downcast_ref::<Column>()?;
                let field_idx = file_schema.index_of(col.name()).ok()?;
                let leaf_idx = file.plan().flat_leaf_column(col.name())?;
                Some((leaf_idx, field_idx, lex.first().options.descending))
            });
            let builder = ParquetRecordBatchStreamBuilder::from_file(reader, file)
                .with_batch_size(batch_size)
                .with_coalesce_config(options.coalesce_config());

            let (mut builder, batch_transform) = configure_builder_filters(
                builder,
                &output_file_indices,
                predicate.as_ref(),
                &file_schema,
                &options,
            )?;

            if let Some(limit) = limit {
                if !batch_transform.has_post_filters() {
                    builder = builder.with_limit(limit);
                }
                builder = builder.with_prefetch_row_groups(false);
            }

            if let Some(range) = partitioned_file.range.as_ref() {
                let start = u64::try_from(range.start).unwrap_or(0);
                let end = u64::try_from(range.end).unwrap_or(0);
                builder = builder
                    .with_byte_range(start..end)
                    .await
                    .map_err(parkay_err_to_df)?;
            }

            if let Some((leaf_idx, field_idx, descending)) = sort_leaf {
                let arrow_type = file_schema.field(field_idx).data_type();
                if let Some(keys) = row_group_sort_keys(
                    builder.metadata(),
                    builder.parquet_schema(),
                    leaf_idx,
                    arrow_type,
                    descending,
                ) {
                    builder = builder.reorder_row_groups_by(|rg_a, rg_b| {
                        let ka = keys.get(rg_a as usize).and_then(Option::as_ref);
                        let kb = keys.get(rg_b as usize).and_then(Option::as_ref);
                        compare_optional_scalars(ka, kb, descending)
                    });
                }
            }

            let stream = builder.build().map_err(parkay_err_to_df)?;
            let mapped = stream.map(move |item| {
                let batch = item.map_err(DataFusionError::from)?;
                let out = batch_transform.apply(batch)?;
                metrics.batches_emitted.add(1);
                metrics.rows_emitted.add(out.num_rows());
                Ok(out)
            });

            Ok(mapped.boxed())
        }
        .boxed())
    }
}

enum ColumnSource {
    /// Reuse column `src_idx` from the Parquet stream batch without copying.
    Direct { src_idx: usize },
    /// Cast column `src_idx` from the Parquet stream batch to `target_type`.
    Cast {
        src_idx: usize,
        target_type: DataType,
    },
    /// Column is absent from this Parquet file; synthesize an all-NULL array.
    Null { target_type: DataType },
}

struct BatchAdapter {
    eval_schema: SchemaRef,
    sources: Vec<ColumnSource>,
    post_filters: Vec<PostFilter>,
    trimmed_output_schema: Option<SchemaRef>,
    output_col_count: usize,
}

impl BatchAdapter {
    fn apply(&self, batch: &RecordBatch) -> DFResult<RecordBatch> {
        let row_count = batch.num_rows();
        let mut columns: Vec<ArrayRef> = Vec::with_capacity(self.sources.len());
        for source in &self.sources {
            match source {
                ColumnSource::Direct { src_idx } => {
                    columns.push(Arc::clone(batch.column(*src_idx)));
                }
                ColumnSource::Cast {
                    src_idx,
                    target_type,
                } => {
                    let casted = cast(batch.column(*src_idx), target_type)?;
                    columns.push(casted);
                }
                ColumnSource::Null { target_type } => {
                    columns.push(new_null_array(target_type, row_count));
                }
            }
        }

        let mut adapted = build_record_batch(&self.eval_schema, columns, row_count)?;
        for filter in &self.post_filters {
            if adapted.num_rows() == 0 {
                break;
            }
            let Some(mask) = filter.evaluate(&adapted)? else {
                continue;
            };
            if adapted.num_columns() == 0 {
                adapted = build_record_batch(&self.eval_schema, Vec::new(), mask.true_count())?;
            } else {
                adapted = filter_record_batch(&adapted, &mask)?;
            }
        }

        match &self.trimmed_output_schema {
            Some(schema) => trim_batch(&adapted, schema, self.output_col_count),
            None => Ok(adapted),
        }
    }
}

enum BatchTransform {
    PassThrough,
    Trim {
        schema: SchemaRef,
        output_col_count: usize,
    },
    Adapt(Box<BatchAdapter>),
}

impl BatchTransform {
    fn has_post_filters(&self) -> bool {
        match self {
            Self::PassThrough | Self::Trim { .. } => false,
            Self::Adapt(adapter) => !adapter.post_filters.is_empty(),
        }
    }

    fn apply(&self, batch: RecordBatch) -> DFResult<RecordBatch> {
        match self {
            Self::PassThrough => Ok(batch),
            Self::Trim {
                schema,
                output_col_count,
            } => trim_batch(&batch, schema, *output_col_count),
            Self::Adapt(adapter) => adapter.apply(&batch),
        }
    }
}

struct ClassifiedFilters {
    static_row_filters: Vec<parkay_arrow::ColumnFilter>,
    static_batch_exprs: Vec<Arc<dyn PhysicalExpr>>,
    dynamic_filters: Vec<Arc<DynamicFilterPhysicalExpr>>,
    raw_static_post_filters: Vec<Arc<dyn PhysicalExpr>>,
    raw_dynamic_post_filters: Vec<Arc<DynamicFilterPhysicalExpr>>,
}

fn classify_predicates(
    predicate: &Arc<dyn PhysicalExpr>,
    leaf_resolver: &LeafResolver,
    file_schema: &Schema,
    file_arrow_schema: &Schema,
    needed_table_indices: &mut Vec<usize>,
) -> DFResult<ClassifiedFilters> {
    let mut classified = ClassifiedFilters {
        static_row_filters: Vec::new(),
        static_batch_exprs: Vec::new(),
        dynamic_filters: Vec::new(),
        raw_static_post_filters: Vec::new(),
        raw_dynamic_post_filters: Vec::new(),
    };

    let (static_exprs, dyn_exprs) = split_static_and_dynamic_filters(predicate);

    for expr in static_exprs {
        if !expr_columns_in_schema(&expr, file_schema) {
            return Err(DataFusionError::Plan(format!(
                "predicate references column index out of range for file schema: {expr}"
            )));
        }
        let is_exact = translate_phys_expr_to_column_filters(
            &expr,
            leaf_resolver,
            &mut classified.static_row_filters,
        );
        if !is_exact {
            append_missing_columns(&expr, needed_table_indices);
            if expr_columns_present_and_typed(&expr, file_schema, file_arrow_schema) {
                classified.static_batch_exprs.push(expr);
            } else {
                classified.raw_static_post_filters.push(expr);
            }
        }
    }

    for dyn_expr in dyn_exprs {
        let cloned = Arc::clone(&dyn_expr);
        let dyn_as_phys: Arc<dyn PhysicalExpr> = cloned;
        if !expr_columns_in_schema(&dyn_as_phys, file_schema) {
            return Err(DataFusionError::Plan(format!(
                "dynamic predicate references column index out of range for file schema: {dyn_as_phys}"
            )));
        }
        append_missing_columns(&dyn_as_phys, needed_table_indices);
        if expr_columns_present_and_typed(&dyn_as_phys, file_schema, file_arrow_schema) {
            classified.dynamic_filters.push(dyn_expr);
        } else {
            classified.raw_dynamic_post_filters.push(dyn_expr);
        }
    }

    Ok(classified)
}

struct FileColumnProjection {
    present_table_indices: Vec<usize>,
    per_file_indices: Vec<usize>,
    table_to_stream_pos: HashMap<usize, usize>,
    needs_schema_adapt: bool,
}

fn map_present_file_columns(
    needed_table_indices: &[usize],
    file_schema: &Schema,
    file_arrow_schema: &Schema,
) -> FileColumnProjection {
    let mut present_table_indices = Vec::with_capacity(needed_table_indices.len());
    let mut per_file_indices = Vec::with_capacity(needed_table_indices.len());
    let mut table_to_stream_pos = HashMap::with_capacity(needed_table_indices.len());
    let mut needs_schema_adapt = false;

    for &table_idx in needed_table_indices {
        let table_field = file_schema.field(table_idx);
        if let Ok(file_col_idx) = file_arrow_schema.index_of(table_field.name()) {
            let file_field = file_arrow_schema.field(file_col_idx);
            if file_field.data_type() != table_field.data_type()
                || file_field.is_nullable() != table_field.is_nullable()
            {
                needs_schema_adapt = true;
            }
            let stream_pos = present_table_indices.len();
            present_table_indices.push(table_idx);
            per_file_indices.push(file_col_idx);
            table_to_stream_pos.insert(table_idx, stream_pos);
        } else {
            needs_schema_adapt = true;
        }
    }

    FileColumnProjection {
        present_table_indices,
        per_file_indices,
        table_to_stream_pos,
        needs_schema_adapt,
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
    BatchTransform,
)> {
    let field_count = file_schema.fields().len();
    for &idx in output_file_indices {
        if idx >= field_count {
            return Err(DataFusionError::Plan(format!(
                "projected column index {idx} out of range for file schema with {field_count} fields"
            )));
        }
    }

    let file_arrow_schema = Arc::clone(builder.arrow_schema());
    let leaf_resolver =
        LeafResolver::from_plan(Arc::clone(builder.parquet_schema_arc()), builder.plan());
    let mut needed_table_indices = output_file_indices.to_vec();

    let mut classified = if options.pushdown_filters()
        && let Some(pred) = predicate
    {
        classify_predicates(
            pred,
            &leaf_resolver,
            file_schema,
            &file_arrow_schema,
            &mut needed_table_indices,
        )?
    } else {
        ClassifiedFilters {
            static_row_filters: Vec::new(),
            static_batch_exprs: Vec::new(),
            dynamic_filters: Vec::new(),
            raw_static_post_filters: Vec::new(),
            raw_dynamic_post_filters: Vec::new(),
        }
    };

    // Disable row-group prefetch when dynamic filters are active so per-row-group
    // threshold tightening takes effect immediately.
    let has_dynamic_filters =
        !classified.dynamic_filters.is_empty() || !classified.raw_dynamic_post_filters.is_empty();
    let prefetch = options.prefetch_row_groups() && !has_dynamic_filters;
    builder = builder.with_prefetch_row_groups(prefetch);

    let proj = map_present_file_columns(&needed_table_indices, file_schema, &file_arrow_schema);
    builder = builder
        .with_projection(&Projection::Columns(proj.per_file_indices))
        .map_err(parkay_err_to_df)?;

    if !classified.static_row_filters.is_empty() {
        let row_filter = RowFilter::new(classified.static_row_filters);
        builder = builder.with_filter(&row_filter).map_err(parkay_err_to_df)?;
    }

    if !classified.dynamic_filters.is_empty() {
        let (dyn_row_filter, paired_dynamic) =
            DataFusionDynamicRowFilter::new(classified.dynamic_filters, leaf_resolver);
        builder = builder.with_dynamic_filter(Arc::new(dyn_row_filter));

        // Prepend dynamic batch predicates before static ones so tightening thresholds
        // reject rows before evaluating heavier predicates such as `LIKE`.
        for (dyn_expr, exact_gen) in paired_dynamic {
            if let Some(pred) = DynamicBatchPredicate::try_new(
                Arc::clone(&dyn_expr),
                exact_gen,
                &proj.present_table_indices,
                file_schema,
            ) {
                builder = builder.add_batch_predicate(pred);
            } else {
                classified.raw_dynamic_post_filters.push(dyn_expr);
            }
        }
    }

    for expr in classified.static_batch_exprs {
        if let Some(pred) =
            DataFusionBatchPredicate::try_new(&expr, &proj.present_table_indices, file_schema)
        {
            let pred: Arc<dyn BatchPredicate> = pred;
            builder = builder.add_batch_predicate(pred);
        } else {
            classified.raw_static_post_filters.push(expr);
        }
    }

    let batch_transform = build_batch_transform(
        builder.arrow_schema(),
        file_schema,
        &file_arrow_schema,
        output_file_indices,
        &needed_table_indices,
        &proj.table_to_stream_pos,
        proj.needs_schema_adapt,
        classified.raw_static_post_filters,
        classified.raw_dynamic_post_filters,
    )?;

    Ok((builder, batch_transform))
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper assembling per-file BatchTransform from schema reconciliation state"
)]
fn build_batch_transform(
    projected_stream_schema: &SchemaRef,
    file_schema: &SchemaRef,
    file_arrow_schema: &Schema,
    output_file_indices: &[usize],
    needed_table_indices: &[usize],
    table_to_stream_pos: &HashMap<usize, usize>,
    needs_schema_adapt: bool,
    raw_static_post_filters: Vec<Arc<dyn PhysicalExpr>>,
    raw_dynamic_post_filters: Vec<Arc<DynamicFilterPhysicalExpr>>,
) -> DFResult<BatchTransform> {
    let output_col_count = output_file_indices.len();
    let has_post_filters =
        !raw_static_post_filters.is_empty() || !raw_dynamic_post_filters.is_empty();

    if !needs_schema_adapt && !has_post_filters {
        if projected_stream_schema.fields().len() == output_col_count {
            return Ok(BatchTransform::PassThrough);
        }
        let fields: Vec<FieldRef> = projected_stream_schema
            .fields()
            .iter()
            .take(output_col_count)
            .cloned()
            .collect();
        let schema = Arc::new(Schema::new_with_metadata(
            fields,
            projected_stream_schema.metadata().clone(),
        ));
        return Ok(BatchTransform::Trim {
            schema,
            output_col_count,
        });
    }

    let eval_indices = if has_post_filters {
        needed_table_indices
    } else {
        output_file_indices
    };

    let mut eval_fields: Vec<FieldRef> = Vec::with_capacity(eval_indices.len());
    let mut sources: Vec<ColumnSource> = Vec::with_capacity(eval_indices.len());
    let mut table_to_eval: HashMap<usize, usize> = HashMap::with_capacity(eval_indices.len());

    for (eval_pos, &table_idx) in eval_indices.iter().enumerate() {
        let table_field = Arc::clone(&file_schema.fields()[table_idx]);
        table_to_eval.insert(table_idx, eval_pos);

        if let Some(&src_idx) = table_to_stream_pos.get(&table_idx) {
            let file_col_idx = file_arrow_schema.index_of(table_field.name())?;
            if file_arrow_schema.field(file_col_idx).data_type() == table_field.data_type() {
                sources.push(ColumnSource::Direct { src_idx });
            } else {
                sources.push(ColumnSource::Cast {
                    src_idx,
                    target_type: table_field.data_type().clone(),
                });
            }
        } else {
            sources.push(ColumnSource::Null {
                target_type: table_field.data_type().clone(),
            });
        }
        eval_fields.push(table_field);
    }

    let eval_schema = Arc::new(Schema::new_with_metadata(
        eval_fields,
        file_schema.metadata().clone(),
    ));

    let mut post_filters =
        Vec::with_capacity(raw_dynamic_post_filters.len() + raw_static_post_filters.len());
    for dyn_expr in raw_dynamic_post_filters {
        post_filters.push(PostFilter::new_dynamic(dyn_expr, table_to_eval.clone()));
    }
    for expr in raw_static_post_filters {
        post_filters.push(PostFilter::try_new_static(expr, &table_to_eval)?);
    }

    let trimmed_output_schema = if eval_indices.len() > output_col_count {
        let fields: Vec<FieldRef> = eval_schema
            .fields()
            .iter()
            .take(output_col_count)
            .cloned()
            .collect();
        Some(Arc::new(Schema::new_with_metadata(
            fields,
            eval_schema.metadata().clone(),
        )))
    } else {
        None
    };

    Ok(BatchTransform::Adapt(Box::new(BatchAdapter {
        eval_schema,
        sources,
        post_filters,
        trimmed_output_schema,
        output_col_count,
    })))
}

fn expr_columns_in_schema(expr: &Arc<dyn PhysicalExpr>, file_schema: &Schema) -> bool {
    let field_count = file_schema.fields().len();
    collect_columns(expr)
        .into_iter()
        .all(|col| col.index() < field_count)
}

fn expr_columns_present_and_typed(
    expr: &Arc<dyn PhysicalExpr>,
    file_schema: &Schema,
    file_arrow_schema: &Schema,
) -> bool {
    let cols = collect_columns(expr);
    if cols.is_empty() {
        return false;
    }
    cols.into_iter().all(|col| {
        let Some(table_field) = file_schema.fields().get(col.index()) else {
            return false;
        };
        let Ok(file_col_idx) = file_arrow_schema.index_of(table_field.name()) else {
            return false;
        };
        file_arrow_schema.field(file_col_idx).data_type() == table_field.data_type()
    })
}

fn schema_contains_dictionary(schema: &Schema) -> bool {
    schema
        .fields()
        .iter()
        .any(|field| type_contains_dictionary(field.data_type(), 0))
}

fn type_contains_dictionary(dt: &DataType, depth: u16) -> bool {
    if depth >= SCHEMA_DEPTH_MAX {
        return false;
    }
    match dt {
        DataType::Dictionary(_, _) => true,
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::ListView(field)
        | DataType::LargeListView(field)
        | DataType::FixedSizeList(field, _)
        | DataType::Map(field, _)
        | DataType::RunEndEncoded(_, field) => {
            type_contains_dictionary(field.data_type(), depth + 1)
        }
        DataType::Struct(fields) => fields
            .iter()
            .any(|field| type_contains_dictionary(field.data_type(), depth + 1)),
        DataType::Union(fields, _) => fields
            .iter()
            .any(|(_, field)| type_contains_dictionary(field.data_type(), depth + 1)),
        _ => false,
    }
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

fn build_record_batch(
    schema: &SchemaRef,
    columns: Vec<ArrayRef>,
    row_count: usize,
) -> DFResult<RecordBatch> {
    if columns.is_empty() {
        let options = RecordBatchOptions::new().with_row_count(Some(row_count));
        RecordBatch::try_new_with_options(Arc::clone(schema), columns, &options)
            .map_err(DataFusionError::from)
    } else {
        RecordBatch::try_new(Arc::clone(schema), columns).map_err(DataFusionError::from)
    }
}

fn trim_batch(
    batch: &RecordBatch,
    schema: &SchemaRef,
    output_col_count: usize,
) -> DFResult<RecordBatch> {
    if output_col_count == 0 {
        build_record_batch(schema, Vec::new(), batch.num_rows())
    } else {
        let columns = batch.columns()[..output_col_count].to_vec();
        RecordBatch::try_new(Arc::clone(schema), columns).map_err(DataFusionError::from)
    }
}

fn file_sort_key(file: &PartitionedFile, col_idx: usize, descending: bool) -> Option<&ScalarValue> {
    let col_stats = file.statistics.as_ref()?.column_statistics.get(col_idx)?;
    let precision = if descending {
        &col_stats.max_value
    } else {
        &col_stats.min_value
    };
    precision.get_value().filter(|v| !v.is_null())
}

fn compare_optional_scalars(
    a: Option<&ScalarValue>,
    b: Option<&ScalarValue>,
    descending: bool,
) -> Ordering {
    match (a, b) {
        (Some(va), Some(vb)) => {
            let ord = va.partial_cmp(vb).unwrap_or(Ordering::Equal);
            if descending { ord.reverse() } else { ord }
        }
        // Files/row groups with missing statistics always sort last.
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

pub(crate) fn parkay_err_to_df(err: ArrowError) -> DataFusionError {
    DataFusionError::External(Box::new(err))
}
