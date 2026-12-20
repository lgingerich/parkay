//! Physical plan (`EXPLAIN`), DF56 execution metrics, virtual `file_row_index()`,
//! reverse sort pushdown, `ParkayAccessPlan`, and extensibility hook contract tests.

use std::fs::File;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_array::{Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use datafusion::datasource::file_format::FileFormat;
use datafusion::datasource::listing::PartitionedFile;
use datafusion::datasource::physical_plan::{FileScanConfigBuilder, FileSource};
use datafusion::datasource::source::DataSourceExec;
use datafusion::datasource::table_schema::TableSchema;
use datafusion::error::{DataFusionError, Result as DFResult};
use datafusion::execution::object_store::ObjectStoreUrl;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{EquivalenceProperties, PhysicalSortExpr};
use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricValue, MetricsSet};
use datafusion::physical_plan::{ExecutionPlan, SortOrderPushdownResult, collect, displayable};
use datafusion::prelude::{SessionConfig, SessionContext};
use object_store::ObjectStore;
use object_store::local::LocalFileSystem;
use parkay::metadata::Schema as ParquetSchema;
use parkay_arrow::AsyncFileReader;
use parkay_datafusion::{
    ObjectStoreReader, ParkayAccessPlan, ParkayFileReaderFactory, ParkayFileSchemaProvider,
    ParkaySource, ParkayTable,
};
use parquet::arrow::ArrowWriter;
use parquet::file::properties::{EnabledStatistics, WriterProperties};
use tempfile::TempDir;

fn write_sample_file(path: &Path, rows: usize, rg_rows: usize) -> DFResult<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("category", DataType::Utf8, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let id = Int64Array::from_iter_values((0..rows).map(|i| i64::try_from(i).unwrap_or(0)));
    let category = StringArray::from_iter_values((0..rows).map(|i| match i % 4 {
        0 => "a",
        1 => "b",
        2 => "c",
        _ => "d",
    }));
    let payload = StringArray::from_iter_values((0..rows).map(|i| format!("payload-{i:06}")));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(id), Arc::new(category), Arc::new(payload)],
    )?;
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(rg_rows))
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let file = File::create(path)?;
    let mut writer = ArrowWriter::try_new(file, schema, Some(props))
        .map_err(|err| DataFusionError::External(Box::new(err)))?;
    writer
        .write(&batch)
        .map_err(|err| DataFusionError::External(Box::new(err)))?;
    writer
        .close()
        .map_err(|err| DataFusionError::External(Box::new(err)))?;
    Ok(())
}

fn collect_data_source_metrics(plan: &Arc<dyn ExecutionPlan>, out: &mut Vec<MetricsSet>) {
    if plan.name() == "DataSourceExec"
        && let Some(metrics) = plan.metrics()
    {
        out.push(metrics);
    }
    for child in plan.children() {
        collect_data_source_metrics(child, out);
    }
}

#[tokio::test]
async fn plan_pushes_down_filters_and_projections() -> DFResult<()> {
    let dir = TempDir::new()?;
    let path = dir.path().join("plan.parquet");
    write_sample_file(&path, 400, 100)?;

    let ctx = SessionContext::new();
    let table = ParkayTable::try_from_path(&ctx.state(), &path).await?;
    ctx.register_table("t", Arc::new(table))?;

    let df = ctx
        .sql("SELECT payload FROM t WHERE id >= 300 AND category = 'a'")
        .await?;
    let plan = df.create_physical_plan().await?;
    let formatted = displayable(plan.as_ref()).indent(true).to_string();

    assert!(
        formatted.contains("DataSourceExec"),
        "expected DataSourceExec in physical plan:\n{formatted}"
    );
    assert!(
        !formatted.contains("FilterExec"),
        "exact pushdown predicates should eliminate FilterExec:\n{formatted}"
    );
    assert!(
        formatted.contains("projection=[payload]"),
        "expected projection=[payload] in physical plan:\n{formatted}"
    );
    assert!(
        formatted.contains("pruning_predicate="),
        "expected DF56 pruning_predicate in fmt_extra:\n{formatted}"
    );

    Ok(())
}

#[tokio::test]
async fn metrics_report_scan_counters_on_selective_scan() -> DFResult<()> {
    let dir = TempDir::new()?;
    let path = dir.path().join("metrics.parquet");
    write_sample_file(&path, 800, 100)?;
    let file_size = usize::try_from(std::fs::metadata(&path)?.len()).unwrap_or(0);

    let ctx = SessionContext::new_with_config(SessionConfig::new().with_target_partitions(1));
    let table = ParkayTable::try_from_path(&ctx.state(), &path).await?;
    ctx.register_table("t", Arc::new(table))?;

    let df = ctx.sql("SELECT id FROM t WHERE id >= 750").await?;
    let plan = df.create_physical_plan().await?;
    let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await?;
    let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(rows, 50);

    let mut sets = Vec::new();
    collect_data_source_metrics(&plan, &mut sets);
    assert!(
        !sets.is_empty(),
        "expected at least one DataSourceExec MetricsSet"
    );

    let output_rows: usize = sets.iter().filter_map(MetricsSet::output_rows).sum();
    assert_eq!(output_rows, 50, "expected 50 output rows");

    let bytes_scanned: usize = sets
        .iter()
        .filter_map(|m| m.sum_by_name("bytes_scanned"))
        .map(|v| v.as_usize())
        .sum();
    assert!(bytes_scanned > 0, "expected bytes_scanned > 0");

    let bytes_processed: usize = sets
        .iter()
        .filter_map(|m| m.sum_by_name("bytes_processed"))
        .map(|v| v.as_usize())
        .sum();
    assert_eq!(
        bytes_processed, file_size,
        "bytes_processed should reach full file size on scan completion"
    );

    let mut rg_pruned = 0_usize;
    let mut rg_matched = 0_usize;
    for m in &sets {
        if let Some(MetricValue::PruningMetrics {
            pruning_metrics, ..
        }) = m.sum_by_name("row_groups_pruned_statistics")
        {
            rg_pruned += pruning_metrics.pruned();
            rg_matched += pruning_metrics.matched();
        }
    }
    assert_eq!(rg_pruned, 7, "expected 7 of 8 row groups pruned by stats");
    assert_eq!(rg_matched, 1, "expected 1 row group matched by stats");

    let pushdown_matched: usize = sets
        .iter()
        .filter_map(|m| m.sum_by_name("pushdown_rows_matched"))
        .map(|v| v.as_usize())
        .sum();
    let pushdown_pruned: usize = sets
        .iter()
        .filter_map(|m| m.sum_by_name("pushdown_rows_pruned"))
        .map(|v| v.as_usize())
        .sum();
    assert_eq!(pushdown_matched, 50, "expected 50 pushdown matched rows");
    assert_eq!(pushdown_pruned, 50, "expected 50 pushdown pruned rows");

    let files_opened: usize = sets
        .iter()
        .filter_map(|m| m.sum_by_name("files_opened"))
        .map(|v| v.as_usize())
        .sum();
    assert_eq!(
        files_opened, 1,
        "DF56 FileStreamMetrics::files_opened must not be double-counted"
    );

    Ok(())
}

#[tokio::test]
async fn plan_uses_statistics_for_count_star() -> DFResult<()> {
    let dir = TempDir::new()?;
    let path = dir.path().join("stats_plan.parquet");
    write_sample_file(&path, 350, 100)?;

    let ctx = SessionContext::new();
    let table = ParkayTable::try_from_path(&ctx.state(), &path).await?;
    ctx.register_table("t", Arc::new(table))?;

    let df = ctx.sql("SELECT COUNT(*) FROM t").await?;
    let plan = df.create_physical_plan().await?;
    let formatted = displayable(plan.as_ref()).indent(true).to_string();
    assert!(
        formatted.contains("PlaceholderRowExec") || !formatted.contains("DataSourceExec"),
        "expected exact table statistics to answer COUNT(*) without scanning:\n{formatted}"
    );

    let batches = collect(plan, ctx.task_ctx()).await?;
    let val = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .ok_or_else(|| DataFusionError::Internal("expected Int64Array".to_owned()))?
        .value(0);
    assert_eq!(val, 350);

    // Ensure `Array` import is exercised via non-null check.
    assert!(!batches[0].column(0).is_null(0));

    Ok(())
}

#[tokio::test]
async fn virtual_file_row_index_reports_exact_positions_with_and_without_filters() -> DFResult<()> {
    let dir = TempDir::new()?;
    let path = dir.path().join("row_index.parquet");
    write_sample_file(&path, 350, 100)?;

    let ctx = SessionContext::new_with_config(SessionConfig::new().with_target_partitions(1));
    let table = ParkayTable::try_from_path(&ctx.state(), &path).await?;
    ctx.register_table("t", Arc::new(table))?;

    // 1. Combined physical column + virtual `file_row_index()` with pushed-down RG/row filter.
    let batches = ctx
        .sql("SELECT id, file_row_index() AS rn FROM t WHERE id >= 245 AND id < 255 ORDER BY id")
        .await?
        .collect()
        .await?;
    let mut pairs = Vec::new();
    for batch in &batches {
        let ids = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| DataFusionError::Internal("expected Int64Array".to_owned()))?;
        let rns = batch
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| DataFusionError::Internal("expected Int64Array".to_owned()))?;
        for row in 0..batch.num_rows() {
            pairs.push((ids.value(row), rns.value(row)));
        }
    }
    let expected: Vec<(i64, i64)> = (245_i64..255).map(|i| (i, i)).collect();
    assert_eq!(pairs, expected);

    // 2. Virtual-only projection (zero physical columns needed).
    let only_idx = ctx
        .sql("SELECT file_row_index() AS rn FROM t WHERE file_row_index() >= 198 AND file_row_index() < 203 ORDER BY rn")
        .await?
        .collect()
        .await?;
    let mut rns = Vec::new();
    for batch in &only_idx {
        let col = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| DataFusionError::Internal("expected Int64Array".to_owned()))?;
        for row in 0..batch.num_rows() {
            rns.push(col.value(row));
        }
    }
    assert_eq!(rns, vec![198, 199, 200, 201, 202]);

    Ok(())
}

#[test]
fn reverse_row_group_sort_pushdown_handles_reversed_equivalence_properties() -> DFResult<()> {
    let file_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("ts", DataType::Int64, false),
    ]));
    let table_schema = TableSchema::from(Arc::clone(&file_schema));
    let source = ParkaySource::new(table_schema);

    let id_col: Arc<dyn datafusion::physical_expr::PhysicalExpr> = Arc::new(Column::new("id", 0));
    let asc = PhysicalSortExpr::new_default(Arc::clone(&id_col));
    let desc = asc.reverse();

    // File is naturally sorted ASC on `id`.
    let mut eq = EquivalenceProperties::new(file_schema);
    eq.add_orderings([[asc.clone()]]);

    // Requesting ASC -> Exact.
    let exact = source.try_pushdown_sort(&[asc], &eq)?;
    assert!(matches!(exact, SortOrderPushdownResult::Exact { .. }));

    // Requesting DESC -> Inexact with `reverse_row_groups == true`.
    let inexact = source.try_pushdown_sort(&[desc], &eq)?;
    let SortOrderPushdownResult::Inexact { inner } = inexact else {
        panic!("expected Inexact sort pushdown for reversed ordering");
    };
    let parkay_source = inner
        .downcast_ref::<ParkaySource>()
        .ok_or_else(|| DataFusionError::Internal("expected ParkaySource".to_owned()))?;
    assert!(
        parkay_source.reverse_row_groups(),
        "expected reverse_row_groups=true"
    );

    Ok(())
}

#[tokio::test]
async fn access_plan_extension_selects_row_groups_and_ranges() -> DFResult<()> {
    let dir = TempDir::new()?;
    let path = dir.path().join("access_plan.parquet");
    // 4 row groups of 100 rows each: [0..100], [100..200], [200..300], [300..400].
    write_sample_file(&path, 400, 100)?;
    let file_size = std::fs::metadata(&path)?.len();

    let mut plan = ParkayAccessPlan::new_all(4);
    plan.skip(0);
    plan.scan_ranges(1, vec![5..10, 95..100]); // ids 105..110 and 195..200
    plan.skip(2);
    plan.scan_ranges(3, std::iter::once(0..3).collect()); // ids 300..303

    let file =
        PartitionedFile::new(path.to_string_lossy().into_owned(), file_size).with_extension(plan);

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("category", DataType::Utf8, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let source = Arc::new(ParkaySource::new(TableSchema::from(schema)));
    let scan_cfg = FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), source)
        .with_file(file)
        .build();
    let exec = DataSourceExec::from_data_source(scan_cfg);

    let ctx = SessionContext::new();
    let batches = collect(exec, ctx.task_ctx()).await?;
    let mut ids = Vec::new();
    for batch in &batches {
        let col = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| DataFusionError::Internal("expected Int64Array".to_owned()))?;
        for row in 0..batch.num_rows() {
            ids.push(col.value(row));
        }
    }
    assert_eq!(
        ids,
        vec![
            105, 106, 107, 108, 109, 195, 196, 197, 198, 199, 300, 301, 302
        ]
    );

    Ok(())
}

#[derive(Debug)]
struct CountingReaderFactory {
    store: Arc<dyn ObjectStore>,
    creations: Arc<AtomicUsize>,
}

impl ParkayFileReaderFactory for CountingReaderFactory {
    fn create_reader(
        &self,
        _partition_index: usize,
        partitioned_file: &PartitionedFile,
        _metadata_size_hint: Option<usize>,
        _metrics: &ExecutionPlanMetricsSet,
    ) -> DFResult<Box<dyn AsyncFileReader>> {
        self.creations.fetch_add(1, Ordering::Relaxed);
        Ok(Box::new(ObjectStoreReader::from_meta(
            Arc::clone(&self.store),
            &partitioned_file.object_meta,
        )))
    }
}

#[derive(Debug)]
struct CustomSchemaProvider {
    schema: SchemaRef,
    calls: Arc<AtomicUsize>,
}

impl ParkayFileSchemaProvider for CustomSchemaProvider {
    fn schema(&self, _parquet_schema: &ParquetSchema) -> DFResult<SchemaRef> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        Ok(Arc::clone(&self.schema))
    }
}

#[tokio::test]
async fn custom_reader_factory_and_schema_provider_hooks_are_invoked() -> DFResult<()> {
    let dir = TempDir::new()?;
    let path = dir.path().join("hooks.parquet");
    write_sample_file(&path, 50, 25)?;
    let file_size = std::fs::metadata(&path)?.len();

    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new());
    let reader_creations = Arc::new(AtomicUsize::new(0));
    let schema_calls = Arc::new(AtomicUsize::new(0));

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("category", DataType::Utf8View, false),
        Field::new("payload", DataType::Utf8View, false),
    ]));
    let source = Arc::new(
        ParkaySource::new(TableSchema::from(Arc::clone(&schema)))
            .with_file_reader_factory(Arc::new(CountingReaderFactory {
                store: Arc::clone(&store),
                creations: Arc::clone(&reader_creations),
            }))
            .with_schema_provider(Arc::new(CustomSchemaProvider {
                schema,
                calls: Arc::clone(&schema_calls),
            })),
    );
    let file = PartitionedFile::new(path.to_string_lossy().into_owned(), file_size);
    let scan_cfg = FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), source)
        .with_file(file)
        .build();
    let exec = DataSourceExec::from_data_source(scan_cfg);

    let ctx = SessionContext::new();
    let batches = collect(exec, ctx.task_ctx()).await?;
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(total_rows, 50);
    assert_eq!(reader_creations.load(Ordering::Relaxed), 1);
    assert_eq!(schema_calls.load(Ordering::Relaxed), 1);

    // Confirm `ParkayFormat::file_source` remains usable via `FileFormat` trait.
    let fmt = parkay_datafusion::ParkayFormat::new();
    assert_eq!(fmt.get_ext(), ".parquet");

    Ok(())
}
