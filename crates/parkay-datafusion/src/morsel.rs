//! Native `DataFusion` [`Morselizer`], [`MorselPlanner`], and [`Morsel`] implementation
//! backed by Parkay's asynchronous reader, `PhysicalExprAdapter`, decode-time schema
//! coercion, nested leaf projection pruning, virtual columns, and per-file metrics.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use datafusion_common::arrow::compute::filter_record_batch;
use datafusion_common::{DataFusionError, Result as DFResult, ScalarValue};
use datafusion_datasource::morsel::{Morsel, MorselPlan, MorselPlanner, Morselizer};
use datafusion_datasource::{PartitionedFile, TableSchema};
use datafusion_execution::cache::cache_manager::FileMetadataCache;
use datafusion_physical_expr::expressions::{Column, DynamicFilterTracking, Literal};
use datafusion_physical_expr::projection::ProjectionExprs;
use datafusion_physical_expr::simplifier::PhysicalExprSimplifier;
use datafusion_physical_expr::utils::collect_columns;
use datafusion_physical_expr::{LexOrdering, PhysicalExpr, conjunction};
use datafusion_physical_expr_adapter::rewrite::rewrite_input_file_name_in_projection;
use datafusion_physical_expr_adapter::{
    PhysicalExprAdapterFactory, replace_columns_with_literals_keeping_metadata,
};
use datafusion_physical_plan::metrics::{Count, ExecutionPlanMetricsSet};
use datafusion_pruning::FilePruner;
use futures_util::StreamExt;
use futures_util::stream::BoxStream;
use parkay_arrow::{
    ArrowReaderMetrics, AsyncFileReader, BatchPredicate, ColumnFilter, ParquetFile,
    ParquetRecordBatchStreamBuilder, RowFilter,
};

use crate::access_plan::ParkayAccessPlan;
use crate::coercion::apply_file_schema_type_coercions;
use crate::filter::{
    DataFusionBatchPredicate, DataFusionDynamicRowFilter, DynamicBatchPredicate, LeafResolver,
    PostFilter, coalesce_between_filters, split_static_and_dynamic_filters,
    translate_phys_expr_to_column_filters,
};
use crate::format::{open_parquet_file_cached, try_get_cached_parquet_file};
use crate::metrics::{ByteProgress, MetricsReportingStream, ParkayFileMetrics};
use crate::options::ParkayOptions;
use crate::projection::{DecoderProjection, plan_parquet_projection};
use crate::pruning::{
    EarlyStoppingStream, constant_columns_from_stats, prune_row_groups_with_pruning_predicate,
};
#[cfg(feature = "encryption")]
use crate::reader::ParkayEncryptionFactory;
use crate::reader::{ParkayFileReaderFactory, ParkayFileSchemaProvider};
use crate::source::{compare_optional_scalars, parkay_err_to_df};
use crate::stats::row_group_sort_keys;
use crate::virtual_column::{ParkayVirtualColumn, VirtualColumnsState};

/// Stateless `DataFusion` [`Morselizer`] creating per-file [`ParkayMorselPlanner`] state
/// machines.
#[derive(Debug, Clone)]
pub(crate) struct ParkayMorselizer {
    pub(crate) partition_index: usize,
    pub(crate) file_reader_factory: Arc<dyn ParkayFileReaderFactory>,
    pub(crate) schema_provider: Option<Arc<dyn ParkayFileSchemaProvider>>,
    #[cfg(feature = "encryption")]
    pub(crate) encryption_factory: Option<Arc<dyn ParkayEncryptionFactory>>,
    pub(crate) table_schema: TableSchema,
    pub(crate) projection: ProjectionExprs,
    pub(crate) output_schema: SchemaRef,
    pub(crate) options: ParkayOptions,
    pub(crate) batch_size: usize,
    pub(crate) limit: Option<usize>,
    pub(crate) predicate: Option<Arc<dyn PhysicalExpr>>,
    pub(crate) sort_order: Option<LexOrdering>,
    pub(crate) reverse_row_groups: bool,
    pub(crate) file_metadata_cache: Option<Arc<FileMetadataCache>>,
    pub(crate) expr_adapter_factory: Arc<dyn PhysicalExprAdapterFactory>,
    pub(crate) virtual_state: Option<Arc<VirtualColumnsState>>,
    pub(crate) metrics: ExecutionPlanMetricsSet,
}

impl Morselizer for ParkayMorselizer {
    fn plan_file(&self, file: PartitionedFile) -> DFResult<Box<dyn MorselPlanner>> {
        Ok(Box::new(ParkayMorselPlanner {
            ctx: Arc::new(self.clone()),
            state: PlannerState::OpenFooter {
                file: Box::new(file),
            },
        }))
    }
}

struct PlanScanState {
    file: PartitionedFile,
    reader: Box<dyn AsyncFileReader>,
    parquet_file: ParquetFile,
    file_pruner: Option<FilePruner>,
    file_metrics: ParkayFileMetrics,
    byte_progress: ByteProgress,
}

enum PlannerState {
    /// Initial phase: file-level statistics/partition pruning (zero I/O), then check
    /// `FileMetadataCache` (zero I/O) or fetch footer asynchronously.
    OpenFooter { file: Box<PartitionedFile> },
    /// Pure-CPU phase: optional schema provider, decode-time coercion, `PhysicalExprAdapter`,
    /// predicate simplification, nested leaf projection, filter translation, general
    /// `PruningPredicate` RG pruning, access-plan morsels, and stream builder configuration.
    PlanScan(Box<PlanScanState>),
    /// Ready stream (emitted after optional async byte-range `OffsetIndex` resolution).
    ReadyStream {
        stream: BoxStream<'static, DFResult<RecordBatch>>,
    },
}

struct ParkayMorselPlanner {
    ctx: Arc<ParkayMorselizer>,
    state: PlannerState,
}

impl fmt::Debug for ParkayMorselPlanner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let phase = match &self.state {
            PlannerState::OpenFooter { .. } => "OpenFooter",
            PlannerState::PlanScan { .. } => "PlanScan",
            PlannerState::ReadyStream { .. } => "ReadyStream",
        };
        f.debug_struct("ParkayMorselPlanner")
            .field("phase", &phase)
            .finish_non_exhaustive()
    }
}

impl MorselPlanner for ParkayMorselPlanner {
    fn plan(self: Box<Self>) -> DFResult<Option<MorselPlan>> {
        let Self { ctx, state } = *self;
        match state {
            PlannerState::OpenFooter { file } => plan_open_footer(ctx, *file),
            PlannerState::PlanScan(scan) => plan_scan(ctx, *scan),
            PlannerState::ReadyStream { stream } => Ok(Some(
                MorselPlan::new().with_morsels(vec![Box::new(ParkayStreamMorsel { stream })]),
            )),
        }
    }
}

struct ParkayStreamMorsel {
    stream: BoxStream<'static, DFResult<RecordBatch>>,
}

impl fmt::Debug for ParkayStreamMorsel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ParkayStreamMorsel").finish()
    }
}

impl Morsel for ParkayStreamMorsel {
    fn into_stream(self: Box<Self>) -> BoxStream<'static, DFResult<RecordBatch>> {
        self.stream
    }
}

fn build_file_pruner(
    ctx: &ParkayMorselizer,
    file: &PartitionedFile,
    error_counter: &Count,
) -> DFResult<Option<FilePruner>> {
    if !ctx.options.pruning() {
        return Ok(None);
    }
    let Some(pred) = ctx.predicate.as_ref() else {
        return Ok(None);
    };
    let mut literal_cols = build_partition_replacements(&ctx.table_schema, file);
    literal_cols.extend(constant_columns_from_stats(
        file.statistics.as_deref(),
        ctx.table_schema.file_schema(),
    ));
    let folded = if literal_cols.is_empty() {
        Arc::clone(pred)
    } else {
        replace_columns_with_literals_keeping_metadata(
            Arc::clone(pred),
            &literal_cols,
            ctx.table_schema.table_schema(),
        )?
    };
    Ok(FilePruner::try_new(
        folded,
        ctx.table_schema.file_schema(),
        file,
        error_counter.clone(),
    ))
}

fn plan_open_footer(
    ctx: Arc<ParkayMorselizer>,
    file: PartitionedFile,
) -> DFResult<Option<MorselPlan>> {
    let filename = file.object_meta.location.as_ref();
    let file_metrics = ParkayFileMetrics::new(ctx.partition_index, filename, &ctx.metrics);
    let byte_progress = ByteProgress::new(
        file.effective_size(),
        ParkayFileMetrics::bytes_processed_counter(&ctx.metrics, ctx.partition_index, filename),
    );

    // Prune the entire file from `PartitionedFile.statistics` and partition values BEFORE
    // touching `FileMetadataCache` or issuing any footer I/O.
    let mut file_pruner =
        build_file_pruner(&ctx, &file, &file_metrics.num_predicate_creation_errors)?;
    if let Some(pruner) = file_pruner.as_mut() {
        if pruner.should_prune()? {
            file_metrics.files_ranges_pruned_statistics.add_pruned(1);
            return Ok(None);
        }
        file_metrics.files_ranges_pruned_statistics.add_matched(1);
    }

    let hint_usize = ctx.options.metadata_size_hint();
    let mut reader = ctx.file_reader_factory.create_reader(
        ctx.partition_index,
        &file,
        hint_usize,
        &ctx.metrics,
    )?;

    #[cfg(feature = "encryption")]
    let needs_async_decryption = ctx.encryption_factory.is_some();
    #[cfg(not(feature = "encryption"))]
    let needs_async_decryption = false;

    if !needs_async_decryption {
        let timer = file_metrics.metadata_load_time.timer();
        let cached = try_get_cached_parquet_file(
            &file.object_meta,
            ctx.options.reader_options(),
            ctx.file_metadata_cache.as_ref(),
        )
        .map_err(parkay_err_to_df)?;
        timer.done();
        if let Some(parquet_file) = cached {
            file_metrics.metadata_cache_hits.add(1);
            return plan_scan(
                ctx,
                PlanScanState {
                    file,
                    reader,
                    parquet_file,
                    file_pruner,
                    file_metrics,
                    byte_progress,
                },
            );
        }
    }

    let io_future = async move {
        let reader_options = ctx.options.reader_options().clone();
        #[cfg(feature = "encryption")]
        let reader_options = if let Some(factory) = &ctx.encryption_factory
            && let Some(props) = factory
                .get_file_decryption_properties(&file.object_meta.location)
                .await?
        {
            reader_options.with_decryption_properties(props)
        } else {
            reader_options
        };

        let timer = file_metrics.metadata_load_time.timer();
        let (parquet_file, cache_hit) = open_parquet_file_cached(
            &mut reader,
            &file.object_meta,
            &reader_options,
            ctx.file_metadata_cache.as_ref(),
        )
        .await
        .map_err(parkay_err_to_df)?;
        timer.done();

        if cache_hit {
            file_metrics.metadata_cache_hits.add(1);
        } else {
            file_metrics.metadata_cache_misses.add(1);
        }
        let next: Box<dyn MorselPlanner> = Box::new(ParkayMorselPlanner {
            ctx,
            state: PlannerState::PlanScan(Box::new(PlanScanState {
                file,
                reader,
                parquet_file,
                file_pruner,
                file_metrics,
                byte_progress,
            })),
        });
        Ok(next)
    };
    Ok(Some(MorselPlan::new().with_pending_planner(io_future)))
}

fn apply_schema_provider(
    ctx: &ParkayMorselizer,
    parquet_file: ParquetFile,
) -> DFResult<ParquetFile> {
    let Some(provider) = &ctx.schema_provider else {
        return Ok(parquet_file);
    };
    let provided_schema = provider.schema(parquet_file.parquet_schema())?;
    let options = ctx
        .options
        .reader_options()
        .clone()
        .with_schema(provided_schema);
    ParquetFile::from_parts(
        Arc::clone(parquet_file.metadata_arc()),
        Arc::clone(parquet_file.parquet_schema_arc()),
        &options,
    )
    .map_err(parkay_err_to_df)
}

fn apply_decode_time_coercion(
    ctx: &ParkayMorselizer,
    parquet_file: ParquetFile,
) -> DFResult<ParquetFile> {
    let logical_file_schema = ctx.table_schema.file_schema();
    let physical_schema = parquet_file.arrow_schema();
    let Some(coerced) = apply_file_schema_type_coercions(
        logical_file_schema,
        physical_schema,
        ctx.options.preserve_dictionary(),
    ) else {
        return Ok(parquet_file);
    };
    let coerced_options = ctx
        .options
        .reader_options()
        .clone()
        .with_schema(Arc::new(coerced));
    ParquetFile::from_parts(
        Arc::clone(parquet_file.metadata_arc()),
        Arc::clone(parquet_file.parquet_schema_arc()),
        &coerced_options,
    )
    .map_err(parkay_err_to_df)
}

fn build_partition_replacements(
    table_schema: &TableSchema,
    file: &PartitionedFile,
) -> HashMap<String, ScalarValue> {
    table_schema
        .table_partition_cols()
        .iter()
        .zip(&file.partition_values)
        .map(|(field, value)| (field.name().clone(), value.clone()))
        .collect()
}

fn adapt_expr(
    expr: Arc<dyn PhysicalExpr>,
    partition_replacements: &HashMap<String, ScalarValue>,
    table_schema: &TableSchema,
    adapter: &dyn datafusion_physical_expr_adapter::PhysicalExprAdapter,
) -> DFResult<Arc<dyn PhysicalExpr>> {
    let expr = if partition_replacements.is_empty() {
        expr
    } else {
        replace_columns_with_literals_keeping_metadata(
            expr,
            partition_replacements,
            table_schema.table_schema(),
        )?
    };
    adapter.rewrite(expr)
}

enum SimplifiedPredicate {
    /// Predicate proved unsatisfiable for this file (`false` or `null`); skip all data I/O.
    AlwaysFalse,
    /// Predicate simplified to `true` (or no predicate was present).
    AlwaysTrue,
    /// Remaining predicate to evaluate against `physical_file_schema`.
    Expr(Arc<dyn PhysicalExpr>),
}

fn adapt_and_simplify_predicate(
    predicate: Option<&Arc<dyn PhysicalExpr>>,
    partition_replacements: &HashMap<String, ScalarValue>,
    table_schema: &TableSchema,
    adapter: &dyn datafusion_physical_expr_adapter::PhysicalExprAdapter,
    physical_schema_for_rewrite: &SchemaRef,
) -> DFResult<SimplifiedPredicate> {
    let Some(pred) = predicate else {
        return Ok(SimplifiedPredicate::AlwaysTrue);
    };
    let rewritten = adapt_expr(
        Arc::clone(pred),
        partition_replacements,
        table_schema,
        adapter,
    )?;
    let expr = PhysicalExprSimplifier::new(physical_schema_for_rewrite).simplify(rewritten)?;
    if let Some(lit) = expr.downcast_ref::<Literal>() {
        return match lit.value() {
            ScalarValue::Boolean(Some(true)) => Ok(SimplifiedPredicate::AlwaysTrue),
            ScalarValue::Boolean(Some(false) | None) => Ok(SimplifiedPredicate::AlwaysFalse),
            _ => Ok(SimplifiedPredicate::Expr(expr)),
        };
    }
    Ok(SimplifiedPredicate::Expr(expr))
}

fn build_file_literals(
    table_schema: &TableSchema,
    file: &PartitionedFile,
) -> HashMap<String, ScalarValue> {
    let mut literals = build_partition_replacements(table_schema, file);
    literals.extend(constant_columns_from_stats(
        file.statistics.as_deref(),
        table_schema.file_schema(),
    ));
    literals
}

fn is_watching_dynamic(predicate: Option<&Arc<dyn PhysicalExpr>>) -> bool {
    predicate.is_some_and(|pred| {
        matches!(
            DynamicFilterTracking::classify(pred),
            DynamicFilterTracking::Watching(_)
        )
    })
}

fn rewrite_schemas_for_file(
    ctx: &ParkayMorselizer,
    physical_file_schema: &SchemaRef,
) -> (SchemaRef, SchemaRef) {
    match &ctx.virtual_state {
        Some(vstate) => (
            Arc::clone(vstate.logical_schema_with_virtual()),
            vstate.physical_schema_with_virtual(physical_file_schema),
        ),
        None => (
            Arc::clone(ctx.table_schema.file_schema()),
            Arc::clone(physical_file_schema),
        ),
    }
}

fn plan_scan(ctx: Arc<ParkayMorselizer>, scan: PlanScanState) -> DFResult<Option<MorselPlan>> {
    let PlanScanState {
        file,
        reader,
        parquet_file,
        file_pruner,
        file_metrics,
        byte_progress,
    } = scan;

    let parquet_file =
        apply_decode_time_coercion(&ctx, apply_schema_provider(&ctx, parquet_file)?)?;
    let physical_file_schema = Arc::clone(parquet_file.arrow_schema());
    let (logical_for_rewrite, physical_for_rewrite) =
        rewrite_schemas_for_file(&ctx, &physical_file_schema);
    let adapter = ctx
        .expr_adapter_factory
        .create(logical_for_rewrite, Arc::clone(&physical_for_rewrite))?;

    let literal_replacements = build_file_literals(&ctx.table_schema, &file);

    let active_predicate = if ctx.options.pushdown_filters() || ctx.options.pruning() {
        match adapt_and_simplify_predicate(
            ctx.predicate.as_ref(),
            &literal_replacements,
            &ctx.table_schema,
            adapter.as_ref(),
            &physical_for_rewrite,
        )? {
            SimplifiedPredicate::AlwaysFalse => return Ok(None),
            SimplifiedPredicate::AlwaysTrue => None,
            SimplifiedPredicate::Expr(expr) => Some(expr),
        }
    } else {
        None
    };

    let watching_dynamic = is_watching_dynamic(active_predicate.as_ref());
    let active_early_pruner = watching_dynamic.then_some(file_pruner).flatten();

    let projection = rewrite_input_file_name_in_projection(
        ctx.projection.clone(),
        file.object_meta.location.as_ref(),
    )?;
    let adapted_projection = projection.try_map_exprs(|expr| {
        adapt_expr(
            expr,
            &literal_replacements,
            &ctx.table_schema,
            adapter.as_ref(),
        )
    })?;

    let access_plan = file.extension::<ParkayAccessPlan>();
    let sort_leaf = resolve_sort_leaf(&ctx, &parquet_file, &physical_file_schema);
    let arrow_metrics = Arc::new(ArrowReaderMetrics::new());
    let Some((mut builder, post_filters, decoder_projection)) = configure_stream_builder(
        reader,
        parquet_file,
        &physical_file_schema,
        &adapted_projection,
        active_predicate.as_ref(),
        watching_dynamic,
        file.range.is_some(),
        file.statistics.as_deref(),
        access_plan,
        &arrow_metrics,
        &file_metrics,
        &ctx,
    )?
    else {
        return Ok(None);
    };

    if let Some(limit) = ctx.limit {
        if post_filters.is_empty() {
            builder = builder.with_limit(limit);
        }
        builder = builder.with_prefetch_row_groups(false);
    }

    let effective_range = access_plan
        .is_none()
        .then_some(file.range.as_ref())
        .flatten();
    finalize_scan_plan(
        ctx,
        effective_range,
        file.object_meta.size,
        physical_file_schema,
        sort_leaf,
        builder,
        post_filters,
        decoder_projection,
        active_early_pruner,
        arrow_metrics,
        file_metrics,
        byte_progress,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal finalizer forwarding stream builder, filters, and metrics handles"
)]
fn finalize_scan_plan(
    ctx: Arc<ParkayMorselizer>,
    range: Option<&datafusion_datasource::FileRange>,
    file_size_bytes: u64,
    physical_file_schema: SchemaRef,
    sort_leaf: Option<(u32, usize, bool)>,
    builder: ParquetRecordBatchStreamBuilder<Box<dyn AsyncFileReader>>,
    post_filters: Vec<PostFilter>,
    decoder_projection: DecoderProjection,
    active_early_pruner: Option<FilePruner>,
    arrow_metrics: Arc<ArrowReaderMetrics>,
    file_metrics: ParkayFileMetrics,
    byte_progress: ByteProgress,
) -> DFResult<Option<MorselPlan>> {
    if let Some(range) = range {
        let start = u64::try_from(range.start).unwrap_or(0);
        let end = u64::try_from(range.end).unwrap_or(0);
        let io_future = async move {
            let builder = builder
                .with_byte_range(start..end)
                .await
                .map_err(parkay_err_to_df)?;
            // Apply sort / reverse row-group ordering AFTER `with_byte_range` because
            // `with_byte_range` replaces the builder's row-group selection with byte-range
            // morsels in ascending row-group order.
            let builder = apply_sort_or_reverse(
                builder,
                &physical_file_schema,
                sort_leaf,
                ctx.reverse_row_groups,
            );
            let stream = build_output_stream(
                builder,
                post_filters,
                decoder_projection,
                active_early_pruner,
                arrow_metrics,
                file_metrics,
                file_size_bytes,
                byte_progress,
            )?;
            let next: Box<dyn MorselPlanner> = Box::new(ParkayMorselPlanner {
                ctx,
                state: PlannerState::ReadyStream { stream },
            });
            Ok(next)
        };
        return Ok(Some(MorselPlan::new().with_pending_planner(io_future)));
    }

    let builder = apply_sort_or_reverse(
        builder,
        &physical_file_schema,
        sort_leaf,
        ctx.reverse_row_groups,
    );
    let stream = build_output_stream(
        builder,
        post_filters,
        decoder_projection,
        active_early_pruner,
        arrow_metrics,
        file_metrics,
        file_size_bytes,
        byte_progress,
    )?;
    Ok(Some(MorselPlan::new().with_morsels(vec![Box::new(
        ParkayStreamMorsel { stream },
    )])))
}

fn resolve_sort_leaf(
    ctx: &ParkayMorselizer,
    parquet_file: &ParquetFile,
    physical_file_schema: &SchemaRef,
) -> Option<(u32, usize, bool)> {
    let lex = ctx.sort_order.as_ref()?;
    let col = lex.first().expr.downcast_ref::<Column>()?;
    let field_idx = physical_file_schema.index_of(col.name()).ok()?;
    let leaf_idx = parquet_file.flat_leaf_column(col.name())?;
    Some((leaf_idx, field_idx, ctx.reverse_row_groups))
}

fn apply_sort_or_reverse(
    builder: ParquetRecordBatchStreamBuilder<Box<dyn AsyncFileReader>>,
    physical_file_schema: &SchemaRef,
    sort_leaf: Option<(u32, usize, bool)>,
    reverse_row_groups: bool,
) -> ParquetRecordBatchStreamBuilder<Box<dyn AsyncFileReader>> {
    if let Some((leaf_idx, field_idx, descending)) = sort_leaf {
        let arrow_type = physical_file_schema.field(field_idx).data_type();
        if let Some(keys) = row_group_sort_keys(
            builder.metadata(),
            builder.parquet_schema(),
            leaf_idx,
            arrow_type,
            descending,
        ) {
            return builder.reorder_row_groups_by(move |rg_a, rg_b| {
                let ka = keys.get(rg_a as usize).and_then(Option::as_ref);
                let kb = keys.get(rg_b as usize).and_then(Option::as_ref);
                compare_optional_scalars(ka, kb, descending)
            });
        }
    }
    if reverse_row_groups {
        builder.reorder_row_groups_by(|rg_a, rg_b| rg_b.cmp(&rg_a))
    } else {
        builder
    }
}

struct PreparedFilters {
    leaf_resolver: LeafResolver,
    static_row_filters: Vec<ColumnFilter>,
    dynamic_filters: Vec<Arc<datafusion_physical_expr::expressions::DynamicFilterPhysicalExpr>>,
    residual_static: Vec<Arc<dyn PhysicalExpr>>,
    pruned_rgs: Option<Vec<u32>>,
}

fn prepare_file_filters(
    parquet_file: &ParquetFile,
    physical_file_schema: &SchemaRef,
    predicate: Option<&Arc<dyn PhysicalExpr>>,
    file_statistics: Option<&datafusion_common::Statistics>,
    file_metrics: &ParkayFileMetrics,
    ctx: &ParkayMorselizer,
) -> Option<PreparedFilters> {
    let exact_pushdown = ctx.options.pushdown_filters();
    let pred_cols = predicate.map_or_default(collect_columns);
    let mut leaf_resolver = LeafResolver::from_columns(
        Arc::clone(parquet_file.parquet_schema_arc()),
        pred_cols.iter().map(Column::name),
        |name| {
            let leaf_idx = parquet_file.flat_leaf_column(name)?;
            let value_type = parquet_file.flat_leaf_value_type(name)?;
            Some((leaf_idx, value_type.clone()))
        },
    );
    if let Some(stats) = file_statistics {
        let file_schema = ctx.table_schema.file_schema();
        for (field, col_stats) in file_schema.fields().iter().zip(&stats.column_statistics) {
            if matches!(
                col_stats.null_count,
                datafusion_common::stats::Precision::Exact(0)
            ) && let Some(leaf_idx) = parquet_file.flat_leaf_column(field.name())
            {
                leaf_resolver.mark_non_null_leaf(leaf_idx);
            }
        }
    }

    let mut static_row_filters = Vec::new();
    let mut residual_static = Vec::new();
    let mut pruning_fallback_exprs = Vec::new();
    let dynamic_filters = if let Some(pred) = predicate {
        let (static_exprs, dyn_exprs) = split_static_and_dynamic_filters(pred);
        for expr in static_exprs {
            let exact = translate_phys_expr_to_column_filters(
                &expr,
                &leaf_resolver,
                &mut static_row_filters,
            );
            if !exact {
                pruning_fallback_exprs.push(Arc::clone(&expr));
                if exact_pushdown {
                    residual_static.push(expr);
                }
            }
        }
        dyn_exprs
    } else {
        Vec::new()
    };

    coalesce_between_filters(&mut static_row_filters);
    // Any null-rejecting static filter on a leaf guarantees that leaf cannot be NULL in
    // surviving rows, enabling dynamic `col IS NULL OR col > threshold` TopK pushdown.
    for filter in &static_row_filters {
        if !matches!(filter.predicate(), parkay_arrow::FilterPredicate::IsNull)
            && let Some(leaf_idx) = filter.leaf_index()
        {
            leaf_resolver.mark_non_null_leaf(leaf_idx);
        }
    }

    let total_rgs = parquet_file.row_group_count() as usize;
    let pruned_rgs = if ctx.options.pruning() && !pruning_fallback_exprs.is_empty() {
        let combined = conjunction(pruning_fallback_exprs);
        prune_row_groups_with_pruning_predicate(
            &combined,
            physical_file_schema,
            parquet_file,
            &file_metrics.num_predicate_creation_errors,
        )
    } else {
        None
    };
    if let Some(ref surviving) = pruned_rgs {
        let pruned_count = total_rgs.saturating_sub(surviving.len());
        file_metrics
            .row_groups_pruned_statistics
            .add_pruned(pruned_count);
        if surviving.is_empty() {
            return None;
        }
    }

    Some(PreparedFilters {
        leaf_resolver,
        static_row_filters,
        dynamic_filters,
        residual_static,
        pruned_rgs,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal stream-builder configurator combining projection, virtual columns, filters, and metrics"
)]
fn configure_stream_builder(
    reader: Box<dyn AsyncFileReader>,
    parquet_file: ParquetFile,
    physical_file_schema: &SchemaRef,
    adapted_projection: &ProjectionExprs,
    predicate: Option<&Arc<dyn PhysicalExpr>>,
    watching_dynamic: bool,
    has_byte_range: bool,
    file_statistics: Option<&datafusion_common::Statistics>,
    access_plan: Option<&ParkayAccessPlan>,
    arrow_metrics: &Arc<ArrowReaderMetrics>,
    file_metrics: &ParkayFileMetrics,
    ctx: &ParkayMorselizer,
) -> DFResult<
    Option<(
        ParquetRecordBatchStreamBuilder<Box<dyn AsyncFileReader>>,
        Vec<PostFilter>,
        DecoderProjection,
    )>,
> {
    let Some(prepared) = prepare_file_filters(
        &parquet_file,
        physical_file_schema,
        predicate,
        file_statistics,
        file_metrics,
        ctx,
    ) else {
        return Ok(None);
    };

    let access_morsels = match access_plan {
        Some(plan) => {
            let morsels =
                plan.to_morsels(parquet_file.metadata(), prepared.pruned_rgs.as_deref())?;
            if morsels.is_empty() {
                return Ok(None);
            }
            Some(morsels)
        }
        None => None,
    };

    let exact_pushdown = ctx.options.pushdown_filters();
    let mut extra_filter_exprs: Vec<Arc<dyn PhysicalExpr>> = Vec::new();
    if exact_pushdown {
        extra_filter_exprs.extend(prepared.residual_static.iter().cloned());
        for dyn_expr in &prepared.dynamic_filters {
            let cloned = Arc::clone(dyn_expr);
            extra_filter_exprs.push(cloned);
        }
    }

    let proj_plan = plan_parquet_projection(
        &parquet_file,
        physical_file_schema,
        adapted_projection,
        &extra_filter_exprs,
    )?;

    let prefetch = ctx.options.prefetch_row_groups() && !watching_dynamic;
    let mut builder = ParquetRecordBatchStreamBuilder::from_file(reader, parquet_file)
        .with_batch_size(ctx.batch_size)
        .with_coalesce_config(ctx.options.coalesce_config())
        .with_prefetch_row_groups(prefetch)
        .with_metrics(Arc::clone(arrow_metrics))
        .with_projection(&proj_plan.projection)
        .map_err(parkay_err_to_df)?;

    if let Some(vstate) = &ctx.virtual_state {
        for vcol in vstate.columns() {
            builder = match vcol {
                ParkayVirtualColumn::RowNumber(field) => builder
                    .with_row_index_column(field.name().clone())
                    .map_err(parkay_err_to_df)?,
                ParkayVirtualColumn::RowGroupIndex(field) => builder
                    .with_row_group_index_column(field.name().clone())
                    .map_err(parkay_err_to_df)?,
            };
        }
    }

    if let Some(morsels) = access_morsels {
        builder = builder.with_morsels(morsels);
    } else if !has_byte_range && let Some(surviving) = prepared.pruned_rgs {
        builder = builder.with_row_groups(surviving);
    }

    let stream_schema = Arc::clone(builder.arrow_schema());
    let decoder_projection =
        DecoderProjection::try_new(adapted_projection, &stream_schema, &ctx.output_schema)?;

    let (builder, post_filters) = attach_stream_filters(
        builder,
        prepared.static_row_filters,
        prepared.dynamic_filters,
        prepared.residual_static,
        prepared.leaf_resolver,
        &stream_schema,
        exact_pushdown,
    )?;

    Ok(Some((builder, post_filters, decoder_projection)))
}

fn attach_stream_filters(
    mut builder: ParquetRecordBatchStreamBuilder<Box<dyn AsyncFileReader>>,
    static_row_filters: Vec<ColumnFilter>,
    dynamic_filters: Vec<Arc<datafusion_physical_expr::expressions::DynamicFilterPhysicalExpr>>,
    residual_static: Vec<Arc<dyn PhysicalExpr>>,
    leaf_resolver: LeafResolver,
    stream_schema: &SchemaRef,
    exact_pushdown: bool,
) -> DFResult<(
    ParquetRecordBatchStreamBuilder<Box<dyn AsyncFileReader>>,
    Vec<PostFilter>,
)> {
    if !static_row_filters.is_empty() {
        let row_filter = RowFilter::new(static_row_filters);
        builder = builder.with_filter(&row_filter).map_err(parkay_err_to_df)?;
    }

    let mut post_filters = Vec::new();
    if !dynamic_filters.is_empty() {
        let (dyn_row_filter, paired_dynamic) =
            DataFusionDynamicRowFilter::new(dynamic_filters, leaf_resolver);
        builder = builder.with_dynamic_filter(Arc::new(dyn_row_filter));
        if exact_pushdown {
            for (dyn_expr, exact_gen) in paired_dynamic {
                if let Some(pred) =
                    DynamicBatchPredicate::try_new(Arc::clone(&dyn_expr), exact_gen, stream_schema)
                {
                    builder = builder.add_batch_predicate(pred);
                } else {
                    post_filters.push(PostFilter::try_new_dynamic(dyn_expr, stream_schema)?);
                }
            }
        }
    }

    if exact_pushdown {
        for expr in residual_static {
            if let Some(pred) = DataFusionBatchPredicate::try_new(&expr, stream_schema) {
                let pred: Arc<dyn BatchPredicate> = pred;
                builder = builder.add_batch_predicate(pred);
            } else {
                post_filters.push(PostFilter::try_new_static(expr, stream_schema)?);
            }
        }
    }

    Ok((builder, post_filters))
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal stream assembler combining decoder, post-filters, projection, and metrics"
)]
fn build_output_stream(
    builder: ParquetRecordBatchStreamBuilder<Box<dyn AsyncFileReader>>,
    post_filters: Vec<PostFilter>,
    decoder_projection: DecoderProjection,
    early_pruner: Option<FilePruner>,
    arrow_metrics: Arc<ArrowReaderMetrics>,
    file_metrics: ParkayFileMetrics,
    file_size_bytes: u64,
    byte_progress: ByteProgress,
) -> DFResult<BoxStream<'static, DFResult<RecordBatch>>> {
    let stream = builder.build().map_err(parkay_err_to_df)?;
    let mapped = stream.map(move |item| {
        let mut batch = item.map_err(DataFusionError::from)?;
        for filter in &post_filters {
            if batch.num_rows() == 0 {
                break;
            }
            if let Some(mask) = filter.evaluate(&batch)? {
                batch = filter_record_batch(&batch, &mask)?;
            }
        }
        decoder_projection.map(&batch)
    });
    let metered = MetricsReportingStream::new(
        mapped,
        arrow_metrics,
        file_metrics,
        file_size_bytes,
        byte_progress,
    );
    if let Some(pruner) = early_pruner {
        Ok(EarlyStoppingStream::new(metered, pruner).boxed())
    } else {
        Ok(metered.boxed())
    }
}
