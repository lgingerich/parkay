//! `DataFusion` [`FileSource`] and [`FileOpener`] implementations backed by
//! [`ParquetRecordBatchStream`](parkay_arrow::ParquetRecordBatchStream).

use std::fmt::{self, Formatter};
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
use object_store::ObjectStore;
use parkay::metadata::{ChunkFacts, ChunkSlot, Columns, Metadata, Request};
use parkay_arrow::{
    ArrowError, BatchPredicate, ParquetRecordBatchStreamBuilder, Projection, RowFilter,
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
/// pushdown, byte-range repartitioning across row groups, and two-phase lazy column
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
            let reader = ObjectStoreReader::from_meta(store, &partitioned_file.object_meta);
            let mut builder = ParquetRecordBatchStreamBuilder::try_new_with_options(
                reader,
                options.limits(),
                options.schema_options(),
            )
            .await
            .map_err(parkay_err_to_df)?
            .with_batch_size(batch_size)
            .with_coalesce_config(options.coalesce_config());

            if let Some(range) = partitioned_file.range.as_ref() {
                let selected_rgs = select_row_groups_in_range(builder.metadata(), range)
                    .map_err(parkay_err_to_df)?;
                builder = builder.with_row_groups(selected_rgs);
            }

            let (builder, read_file_indices) = configure_builder_filters(
                builder,
                &output_file_indices,
                predicate.as_ref(),
                &file_schema,
                &options,
            )?;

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

/// Selects row groups whose midpoint byte offset falls inside `range`, matching
/// `datafusion-datasource-parquet`'s `RowGroupRangeAssignment::Midpoint` partitioning.
fn select_row_groups_in_range(
    metadata: &Metadata,
    range: &FileRange,
) -> Result<Vec<u32>, ArrowError> {
    let rg_count = metadata.row_group_count();
    if rg_count == 0 {
        return Ok(Vec::new());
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

    let mut selected = Vec::new();
    for rg in 0..rg_count {
        let start = metadata.row_group_file_offset(rg).or_else(|| {
            col0_facts
                .as_ref()
                .and_then(|facts| {
                    facts.location(ChunkSlot {
                        row_group: rg,
                        column: 0,
                    })
                })
                .map(parkay::metadata::Location::start)
        });
        let start_offset = start.unwrap_or(0);
        let compressed_size = metadata
            .row_group_compressed_size(rg)
            .or_else(|| metadata.row_group_byte_size(rg))
            .unwrap_or(0);
        let midpoint = start_offset.saturating_add(compressed_size / 2);
        let midpoint_i64 = i64::try_from(midpoint).unwrap_or(i64::MAX);
        if range.contains(midpoint_i64) {
            selected.push(rg);
        }
    }

    Ok(selected)
}

pub(crate) fn parkay_err_to_df(err: ArrowError) -> DataFusionError {
    DataFusionError::External(Box::new(err))
}
