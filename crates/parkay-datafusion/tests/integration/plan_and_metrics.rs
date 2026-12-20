//! Physical plan (`EXPLAIN`) and execution metrics contract tests for `parkay-datafusion`.

use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use arrow_array::{Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use datafusion::error::{DataFusionError, Result as DFResult};
use datafusion::physical_plan::metrics::MetricsSet;
use datafusion::physical_plan::{ExecutionPlan, collect, displayable};
use datafusion::prelude::{SessionConfig, SessionContext};
use parkay_datafusion::ParkayTable;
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

    Ok(())
}

#[tokio::test]
async fn metrics_report_scan_counters_on_selective_scan() -> DFResult<()> {
    let dir = TempDir::new()?;
    let path = dir.path().join("metrics.parquet");
    write_sample_file(&path, 800, 100)?;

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

    // Baseline scan counters (Phase D3 replaces `ParkayScanMetrics` — which currently collides
    // with DF56 `FileStreamMetrics::files_opened` — with standard `ParquetFileMetrics` including
    // `bytes_scanned`, `bytes_processed`, and pruning counters).
    let rows_emitted: usize = sets
        .iter()
        .filter_map(|m| m.sum_by_name("rows_emitted"))
        .map(|v| v.as_usize())
        .sum();
    let batches_emitted: usize = sets
        .iter()
        .filter_map(|m| m.sum_by_name("batches_emitted"))
        .map(|v| v.as_usize())
        .sum();
    let output_rows: usize = sets.iter().filter_map(MetricsSet::output_rows).sum();
    assert_eq!(rows_emitted, 50, "expected 50 emitted rows");
    assert_eq!(output_rows, 50, "expected 50 output rows");
    assert!(batches_emitted >= 1, "expected at least 1 emitted batch");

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
