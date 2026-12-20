//! Native `DataFusion` [`Morselizer`], [`MorselPlanner`], and [`Morsel`] implementation
//! backed by Parkay's asynchronous reader, `PhysicalExprAdapter`, decode-time schema
//! coercion, and nested leaf projection pruning.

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
use datafusion_physical_plan::metrics::Count;
use datafusion_pruning::FilePruner;
use futures_util::StreamExt;
use futures_util::stream::BoxStream;
use object_store::ObjectStore;
use parkay_arrow::{
    BatchPredicate, ColumnFilter, ParquetFile, ParquetRecordBatchStreamBuilder, RowFilter,
};

use crate::coercion::apply_file_schema_type_coercions;
use crate::filter::{
    DataFusionBatchPredicate, DataFusionDynamicRowFilter, DynamicBatchPredicate, LeafResolver,
    PostFilter, coalesce_between_filters, split_static_and_dynamic_filters,
    translate_phys_expr_to_column_filters,
};
use crate::format::{open_parquet_file_cached, try_get_cached_parquet_file};
use crate::options::ParkayOptions;
use crate::projection::{DecoderProjection, plan_parquet_projection};
use crate::pruning::{
    EarlyStoppingStream, constant_columns_from_stats, prune_row_groups_with_pruning_predicate,
};
use crate::reader::ObjectStoreReader;
use crate::source::{ParkayScanMetrics, compare_optional_scalars, parkay_err_to_df};
use crate::stats::row_group_sort_keys;

/// Stateless `DataFusion` [`Morselizer`] creating per-file [`ParkayMorselPlanner`] state
/// machines.
#[derive(Debug, Clone)]
pub(crate) struct ParkayMorselizer {
    pub(crate) object_store: Arc<dyn ObjectStore>,
    pub(crate) table_schema: TableSchema,
    pub(crate) projection: ProjectionExprs,
    pub(crate) output_schema: SchemaRef,
    pub(crate) options: ParkayOptions,
    pub(crate) batch_size: usize,
    pub(crate) limit: Option<usize>,
    pub(crate) predicate: Option<Arc<dyn PhysicalExpr>>,
    pub(crate) sort_order: Option<LexOrdering>,
    pub(crate) file_metadata_cache: Option<Arc<FileMetadataCache>>,
    pub(crate) expr_adapter_factory: Arc<dyn PhysicalExprAdapterFactory>,
    pub(crate) metrics: ParkayScanMetrics,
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
    reader: ObjectStoreReader,
    parquet_file: ParquetFile,
    file_pruner: Option<FilePruner>,
}

enum PlannerState {
    /// Initial phase: file-level statistics/partition pruning (zero I/O), then check
    /// `FileMetadataCache` (zero I/O) or fetch footer asynchronously.
    OpenFooter { file: Box<PartitionedFile> },
    /// Pure-CPU phase: decode-time coercion, `PhysicalExprAdapter`, predicate simplification,
    /// nested leaf projection, filter translation, general `PruningPredicate` RG pruning,
    /// and stream builder configuration.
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
            PlannerState::PlanScan(scan) => plan_scan(
                ctx,
                &scan.file,
                scan.reader,
                scan.parquet_file,
                scan.file_pruner,
            ),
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
        Count::new(),
    ))
}

fn plan_open_footer(
    ctx: Arc<ParkayMorselizer>,
    file: PartitionedFile,
) -> DFResult<Option<MorselPlan>> {
    // Prune the entire file from `PartitionedFile.statistics` and partition values BEFORE
    // touching `FileMetadataCache` or issuing any footer I/O.
    let mut file_pruner = build_file_pruner(&ctx, &file)?;
    if let Some(pruner) = file_pruner.as_mut()
        && pruner.should_prune()?
    {
        return Ok(None);
    }

    ctx.metrics.files_opened.add(1);
    let reader_options = ctx.options.reader_options();
    if let Some(parquet_file) = try_get_cached_parquet_file(
        &file.object_meta,
        reader_options,
        ctx.file_metadata_cache.as_ref(),
    )
    .map_err(parkay_err_to_df)?
    {
        ctx.metrics.metadata_cache_hits.add(1);
        let reader = ObjectStoreReader::from_meta(Arc::clone(&ctx.object_store), &file.object_meta);
        return plan_scan(ctx, &file, reader, parquet_file, file_pruner);
    }

    let io_future = async move {
        let mut reader =
            ObjectStoreReader::from_meta(Arc::clone(&ctx.object_store), &file.object_meta);
        let (parquet_file, cache_hit) = open_parquet_file_cached(
            &mut reader,
            &file.object_meta,
            ctx.options.reader_options(),
            ctx.file_metadata_cache.as_ref(),
        )
        .await
        .map_err(parkay_err_to_df)?;
        if cache_hit {
            ctx.metrics.metadata_cache_hits.add(1);
        } else {
            ctx.metrics.metadata_cache_misses.add(1);
        }
        let next: Box<dyn MorselPlanner> = Box::new(ParkayMorselPlanner {
            ctx,
            state: PlannerState::PlanScan(Box::new(PlanScanState {
                file,
                reader,
                parquet_file,
                file_pruner,
            })),
        });
        Ok(next)
    };
    Ok(Some(MorselPlan::new().with_pending_planner(io_future)))
}

fn apply_decode_time_coercion(
    ctx: &ParkayMorselizer,
    parquet_file: ParquetFile,
) -> DFResult<ParquetFile> {
    let logical_file_schema = ctx.table_schema.file_schema();
    // Skip full-schema inspection when `DictionaryPolicy::Preserve` is active and the
    // logical schema has no view/string/binary/dictionary differences we need to coerce at
    // open time; otherwise inspect the base schema cleanly.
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
    physical_file_schema: &SchemaRef,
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
    let expr = PhysicalExprSimplifier::new(physical_file_schema).simplify(rewritten)?;
    if let Some(lit) = expr.downcast_ref::<Literal>() {
        return match lit.value() {
            ScalarValue::Boolean(Some(true)) => Ok(SimplifiedPredicate::AlwaysTrue),
            ScalarValue::Boolean(Some(false) | None) => Ok(SimplifiedPredicate::AlwaysFalse),
            _ => Ok(SimplifiedPredicate::Expr(expr)),
        };
    }
    Ok(SimplifiedPredicate::Expr(expr))
}

fn plan_scan(
    ctx: Arc<ParkayMorselizer>,
    file: &PartitionedFile,
    reader: ObjectStoreReader,
    parquet_file: ParquetFile,
    file_pruner: Option<FilePruner>,
) -> DFResult<Option<MorselPlan>> {
    let parquet_file = apply_decode_time_coercion(&ctx, parquet_file)?;
    let physical_file_schema = Arc::clone(parquet_file.arrow_schema());
    let adapter = ctx.expr_adapter_factory.create(
        Arc::clone(ctx.table_schema.file_schema()),
        Arc::clone(&physical_file_schema),
    )?;
    let mut literal_replacements = build_partition_replacements(&ctx.table_schema, file);
    literal_replacements.extend(constant_columns_from_stats(
        file.statistics.as_deref(),
        ctx.table_schema.file_schema(),
    ));

    // 1. Adapt and simplify predicate; short-circuit the entire file on `false`/`null`.
    let active_predicate = if ctx.options.pushdown_filters() || ctx.options.pruning() {
        match adapt_and_simplify_predicate(
            ctx.predicate.as_ref(),
            &literal_replacements,
            &ctx.table_schema,
            adapter.as_ref(),
            &physical_file_schema,
        )? {
            SimplifiedPredicate::AlwaysFalse => return Ok(None),
            SimplifiedPredicate::AlwaysTrue => None,
            SimplifiedPredicate::Expr(expr) => Some(expr),
        }
    } else {
        None
    };

    // Keep `EarlyStoppingStream` and disable prefetch only when at least one dynamic filter
    // is still active (`Watching`); static or `AllComplete` predicates need zero re-checks.
    let watching_dynamic = active_predicate.as_ref().is_some_and(|pred| {
        matches!(
            DynamicFilterTracking::classify(pred),
            DynamicFilterTracking::Watching(_)
        )
    });
    let active_early_pruner = watching_dynamic.then_some(file_pruner).flatten();

    // 2. Rewrite `input_file_name()` and adapt projection expressions onto `physical_file_schema`.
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

    // 3. Configure stream builder with nested leaf projection, filters, and sort reordering.
    let sort_leaf = resolve_sort_leaf(&ctx, &parquet_file, &physical_file_schema);
    let Some((mut builder, post_filters, decoder_projection)) = configure_stream_builder(
        reader,
        parquet_file,
        &physical_file_schema,
        &adapted_projection,
        active_predicate.as_ref(),
        watching_dynamic,
        file.range.is_some(),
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

    if let Some((leaf_idx, field_idx, descending)) = sort_leaf {
        builder = apply_sort_order_reordering(
            builder,
            &physical_file_schema,
            leaf_idx,
            field_idx,
            descending,
        );
    }

    finalize_scan_plan(
        ctx,
        file.range.as_ref(),
        builder,
        post_filters,
        decoder_projection,
        active_early_pruner,
    )
}

fn finalize_scan_plan(
    ctx: Arc<ParkayMorselizer>,
    range: Option<&datafusion_datasource::FileRange>,
    builder: ParquetRecordBatchStreamBuilder<ObjectStoreReader>,
    post_filters: Vec<PostFilter>,
    decoder_projection: DecoderProjection,
    active_early_pruner: Option<FilePruner>,
) -> DFResult<Option<MorselPlan>> {
    if let Some(range) = range {
        let start = u64::try_from(range.start).unwrap_or(0);
        let end = u64::try_from(range.end).unwrap_or(0);
        let metrics = ctx.metrics.clone();
        let io_future = async move {
            let builder = builder
                .with_byte_range(start..end)
                .await
                .map_err(parkay_err_to_df)?;
            let stream = build_output_stream(
                builder,
                post_filters,
                decoder_projection,
                active_early_pruner,
                metrics,
            )?;
            let next: Box<dyn MorselPlanner> = Box::new(ParkayMorselPlanner {
                ctx,
                state: PlannerState::ReadyStream { stream },
            });
            Ok(next)
        };
        return Ok(Some(MorselPlan::new().with_pending_planner(io_future)));
    }

    let stream = build_output_stream(
        builder,
        post_filters,
        decoder_projection,
        active_early_pruner,
        ctx.metrics.clone(),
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
    Some((leaf_idx, field_idx, lex.first().options.descending))
}

fn apply_sort_order_reordering(
    builder: ParquetRecordBatchStreamBuilder<ObjectStoreReader>,
    physical_file_schema: &SchemaRef,
    leaf_idx: u32,
    field_idx: usize,
    descending: bool,
) -> ParquetRecordBatchStreamBuilder<ObjectStoreReader> {
    let arrow_type = physical_file_schema.field(field_idx).data_type();
    if let Some(keys) = row_group_sort_keys(
        builder.metadata(),
        builder.parquet_schema(),
        leaf_idx,
        arrow_type,
        descending,
    ) {
        builder.reorder_row_groups_by(move |rg_a, rg_b| {
            let ka = keys.get(rg_a as usize).and_then(Option::as_ref);
            let kb = keys.get(rg_b as usize).and_then(Option::as_ref);
            compare_optional_scalars(ka, kb, descending)
        })
    } else {
        builder
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal stream-builder configurator combining projection, filters, and pruning state"
)]
fn configure_stream_builder(
    reader: ObjectStoreReader,
    parquet_file: ParquetFile,
    physical_file_schema: &SchemaRef,
    adapted_projection: &ProjectionExprs,
    predicate: Option<&Arc<dyn PhysicalExpr>>,
    watching_dynamic: bool,
    has_byte_range: bool,
    ctx: &ParkayMorselizer,
) -> DFResult<
    Option<(
        ParquetRecordBatchStreamBuilder<ObjectStoreReader>,
        Vec<PostFilter>,
        DecoderProjection,
    )>,
> {
    let exact_pushdown = ctx.options.pushdown_filters();
    let pred_cols = predicate.map_or_default(collect_columns);
    let leaf_resolver = LeafResolver::from_columns(
        Arc::clone(parquet_file.parquet_schema_arc()),
        pred_cols.iter().map(Column::name),
        |name| {
            let leaf_idx = parquet_file.flat_leaf_column(name)?;
            let value_type = parquet_file.flat_leaf_value_type(name)?;
            Some((leaf_idx, value_type.clone()))
        },
    );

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

    // Run DataFusion's general `PruningPredicate` for expressions beyond simple `ColumnFilter`s
    // (for example `a + 1 > 100`, `a = 1 OR b = 2`, `CAST(...)`, `NOT (...)`).
    let pruned_rgs = if ctx.options.pruning() && !pruning_fallback_exprs.is_empty() {
        let combined = conjunction(pruning_fallback_exprs);
        prune_row_groups_with_pruning_predicate(&combined, physical_file_schema, &parquet_file)
    } else {
        None
    };
    if let Some(ref surviving) = pruned_rgs
        && surviving.is_empty()
    {
        return Ok(None);
    }

    let mut extra_filter_exprs: Vec<Arc<dyn PhysicalExpr>> = Vec::new();
    if exact_pushdown {
        extra_filter_exprs.extend(residual_static.iter().cloned());
        for dyn_expr in &dynamic_filters {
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
        .with_projection(&proj_plan.projection)
        .map_err(parkay_err_to_df)?;

    if !has_byte_range && let Some(surviving) = pruned_rgs {
        builder = builder.with_row_groups(surviving);
    }

    let stream_schema = Arc::clone(builder.arrow_schema());
    let decoder_projection =
        DecoderProjection::try_new(adapted_projection, &stream_schema, &ctx.output_schema)?;

    let (builder, post_filters) = attach_stream_filters(
        builder,
        static_row_filters,
        dynamic_filters,
        residual_static,
        leaf_resolver,
        &stream_schema,
        exact_pushdown,
    )?;

    Ok(Some((builder, post_filters, decoder_projection)))
}

fn attach_stream_filters(
    mut builder: ParquetRecordBatchStreamBuilder<ObjectStoreReader>,
    static_row_filters: Vec<ColumnFilter>,
    dynamic_filters: Vec<Arc<datafusion_physical_expr::expressions::DynamicFilterPhysicalExpr>>,
    residual_static: Vec<Arc<dyn PhysicalExpr>>,
    leaf_resolver: LeafResolver,
    stream_schema: &SchemaRef,
    exact_pushdown: bool,
) -> DFResult<(
    ParquetRecordBatchStreamBuilder<ObjectStoreReader>,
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

fn build_output_stream(
    builder: ParquetRecordBatchStreamBuilder<ObjectStoreReader>,
    post_filters: Vec<PostFilter>,
    decoder_projection: DecoderProjection,
    early_pruner: Option<FilePruner>,
    metrics: ParkayScanMetrics,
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
        let out = decoder_projection.map(&batch)?;
        metrics.batches_emitted.add(1);
        metrics.rows_emitted.add(out.num_rows());
        Ok(out)
    });
    if let Some(pruner) = early_pruner {
        Ok(EarlyStoppingStream::new(mapped, pruner).boxed())
    } else {
        Ok(mapped.boxed())
    }
}
