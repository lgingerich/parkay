//! End-to-end SQL integration tests for `parkay-datafusion`.

use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use arrow_array::{Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use datafusion::error::{DataFusionError, Result as DFResult};
use datafusion::prelude::SessionContext;
use parkay_datafusion::{ParkayOptions, ParkayTable};
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;
use tempfile::TempDir;

fn write_parquet_file(
    path: &Path,
    batches: &[RecordBatch],
    max_row_group_row_count: usize,
) -> DFResult<()> {
    let file = File::create(path)?;
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(max_row_group_row_count))
        .build();
    let mut writer = ArrowWriter::try_new(file, batches[0].schema(), Some(props))
        .map_err(|err| DataFusionError::External(Box::new(err)))?;
    for batch in batches {
        writer
            .write(batch)
            .map_err(|err| DataFusionError::External(Box::new(err)))?;
    }
    writer
        .close()
        .map_err(|err| DataFusionError::External(Box::new(err)))?;
    Ok(())
}

fn make_sample_batch(
    ids: &[i64],
    ts: &[i64],
    categories: &[&str],
    texts: &[Option<&str>],
) -> DFResult<RecordBatch> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("ts", DataType::Int64, false),
        Field::new("category", DataType::Utf8, false),
        Field::new("text", DataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(ids.to_vec())),
            Arc::new(Int64Array::from(ts.to_vec())),
            Arc::new(StringArray::from(categories.to_vec())),
            Arc::new(StringArray::from(texts.to_vec())),
        ],
    )?;
    Ok(batch)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn single_file_scan_projection_where_and_like() -> DFResult<()> {
        let dir = TempDir::new()?;
        let file_path = dir.path().join("events.parquet");

        let input_batch = make_sample_batch(
            &[1, 2, 3, 4, 5, 6],
            &[100, 200, 300, 400, 500, 600],
            &["a", "b", "a", "b", "a", "b"],
            &[
                Some("hello world"),
                Some("find the needle here"),
                Some("another needle match"),
                None,
                Some("no match"),
                Some("needle at start"),
            ],
        )?;
        write_parquet_file(&file_path, &[input_batch], 2)?;

        let ctx = SessionContext::new();
        let path_str = file_path
            .to_str()
            .ok_or_else(|| DataFusionError::Internal("non-utf8 path".to_owned()))?;
        let table = ParkayTable::try_new(&ctx.state(), path_str).await?;
        ctx.register_table("events", Arc::new(table))?;

        // Projection + RowFilter pushdown (`id >= 2 AND category = 'a'`) + BatchPredicate (`LIKE`).
        let df = ctx
            .sql(
                "SELECT id, text FROM events \
                 WHERE id >= 2 AND category = 'a' AND text LIKE '%needle%' \
                 ORDER BY id",
            )
            .await?;
        let batches = df.collect().await?;
        let ids: Vec<i64> = batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .into_iter()
                    .flat_map(|arr| arr.values().iter().copied())
            })
            .collect();
        let texts: Vec<&str> = batches
            .iter()
            .flat_map(|b| {
                b.column(1)
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .into_iter()
                    .flat_map(|arr| (0..arr.len()).map(|i| arr.value(i)))
            })
            .collect();

        assert_eq!(ids, vec![3]);
        assert_eq!(texts, vec!["another needle match"]);

        // Filter column not present in output projection (`text LIKE` without selecting `text`).
        let count_batches = ctx
            .sql("SELECT COUNT(*) FROM events WHERE text LIKE '%needle%'")
            .await?
            .collect()
            .await?;
        let count = count_batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| DataFusionError::Internal("expected Int64Array".to_owned()))?
            .value(0);
        assert_eq!(count, 3);

        Ok(())
    }

    #[tokio::test]
    async fn multi_file_directory_scan_with_group_by() -> DFResult<()> {
        let dir = TempDir::new()?;
        let file_a = dir.path().join("part-0.parquet");
        let file_b = dir.path().join("part-1.parquet");

        let batch_a = make_sample_batch(
            &[10, 20, 30],
            &[1, 2, 3],
            &["alpha", "beta", "alpha"],
            &[Some("x"), Some("y"), Some("z")],
        )?;
        let batch_b = make_sample_batch(
            &[40, 50, 60],
            &[4, 5, 6],
            &["beta", "alpha", "gamma"],
            &[Some("p"), Some("q"), Some("r")],
        )?;
        write_parquet_file(&file_a, &[batch_a], 2)?;
        write_parquet_file(&file_b, &[batch_b], 2)?;

        let ctx = SessionContext::new();
        let dir_path = dir
            .path()
            .to_str()
            .ok_or_else(|| DataFusionError::Internal("non-utf8 path".to_owned()))?;
        let dir_str = format!("{dir_path}/");
        let table = ParkayTable::try_new(&ctx.state(), &dir_str).await?;
        ctx.register_table("multi", Arc::new(table))?;

        let batches = ctx
            .sql(
                "SELECT category, COUNT(*) AS cnt, SUM(id) AS total \
                 FROM multi \
                 GROUP BY category \
                 ORDER BY category",
            )
            .await?
            .collect()
            .await?;

        let mut rows = Vec::new();
        for batch in &batches {
            let categories = batch
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or_else(|| DataFusionError::Internal("expected StringArray".to_owned()))?;
            let counts = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .ok_or_else(|| DataFusionError::Internal("expected Int64Array".to_owned()))?;
            let totals = batch
                .column(2)
                .as_any()
                .downcast_ref::<Int64Array>()
                .ok_or_else(|| DataFusionError::Internal("expected Int64Array".to_owned()))?;
            for i in 0..batch.num_rows() {
                rows.push((
                    categories.value(i).to_owned(),
                    counts.value(i),
                    totals.value(i),
                ));
            }
        }

        assert_eq!(
            rows,
            vec![
                ("alpha".to_owned(), 3, 90),
                ("beta".to_owned(), 2, 60),
                ("gamma".to_owned(), 1, 60),
            ]
        );

        Ok(())
    }

    #[tokio::test]
    async fn topk_dynamic_filter_pushdown() -> DFResult<()> {
        let dir = TempDir::new()?;
        let file_path = dir.path().join("topk.parquet");

        // 10 row groups of 20 rows each = 200 rows; every 5th row contains "needle" with
        // varied timestamps so TopK dynamic filter tightens across row groups.
        let total_rows = 200_i64;
        let mut ids = Vec::with_capacity(200);
        let mut ts = Vec::with_capacity(200);
        let mut categories = Vec::with_capacity(200);
        let mut texts = Vec::with_capacity(200);

        for i in 0..total_rows {
            ids.push(i);
            // Non-monotonic timestamps so TopK sees early low values and prunes later row groups.
            ts.push((i * 37) % 1000 + (i / 20) * 100);
            categories.push(if i % 2 == 0 { "even" } else { "odd" });
            if i % 5 == 0 {
                texts.push(Some("row with needle inside"));
            } else {
                texts.push(Some("ordinary log line"));
            }
        }

        let input_batch = make_sample_batch(&ids, &ts, &categories, &texts)?;
        write_parquet_file(&file_path, &[input_batch], 20)?;

        // Compute exact expected top-5 (ts, id) pairs.
        let mut expected: Vec<(i64, i64)> = (0..total_rows)
            .filter(|i| i % 5 == 0)
            .map(|i| ((i * 37) % 1000 + (i / 20) * 100, i))
            .collect();
        expected.sort_unstable();
        expected.truncate(5);

        let ctx = SessionContext::new();
        let path_str = file_path
            .to_str()
            .ok_or_else(|| DataFusionError::Internal("non-utf8 path".to_owned()))?;
        let table = ParkayTable::try_new(&ctx.state(), path_str).await?;
        ctx.register_table("t", Arc::new(table))?;

        let batches = ctx
            .sql("SELECT * FROM t WHERE text LIKE '%needle%' ORDER BY ts, id LIMIT 5")
            .await?
            .collect()
            .await?;

        let mut actual = Vec::new();
        for out_batch in &batches {
            let id_col = out_batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .ok_or_else(|| DataFusionError::Internal("expected Int64Array".to_owned()))?;
            let ts_col = out_batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .ok_or_else(|| DataFusionError::Internal("expected Int64Array".to_owned()))?;
            for i in 0..out_batch.num_rows() {
                actual.push((ts_col.value(i), id_col.value(i)));
            }
        }

        assert_eq!(actual, expected);

        Ok(())
    }

    #[tokio::test]
    async fn options_preserve_dictionary_and_force_view_types() -> DFResult<()> {
        let dir = TempDir::new()?;
        let file_path = dir.path().join("dict_view.parquet");

        // Repeated low-cardinality strings so Parquet dictionary-encodes the column.
        let ids: Vec<i64> = (0..64).collect();
        let ts: Vec<i64> = (0..64).map(|i| i * 10).collect();
        let cats: Vec<&str> = (0..64)
            .map(|i| match i % 3 {
                0 => "red",
                1 => "green",
                _ => "blue",
            })
            .collect();
        let texts: Vec<Option<&str>> = (0..64).map(|i| Some(cats[i])).collect();

        let input_batch = make_sample_batch(&ids, &ts, &cats, &texts)?;
        write_parquet_file(&file_path, &[input_batch], 64)?;

        let path_str = file_path
            .to_str()
            .ok_or_else(|| DataFusionError::Internal("non-utf8 path".to_owned()))?;

        // 1. `with_preserve_dictionary(true)` produces Dictionary-typed string columns.
        let ctx_dict = SessionContext::new();
        let dict_options = ParkayOptions::new().with_preserve_dictionary(true);
        let dict_table =
            ParkayTable::try_new_with_options(&ctx_dict.state(), path_str, dict_options).await?;
        ctx_dict.register_table("t_dict", Arc::new(dict_table))?;

        let dict_batches = ctx_dict
            .sql("SELECT category FROM t_dict LIMIT 10")
            .await?
            .collect()
            .await?;
        assert_ne!(dict_batches.len(), 0);
        assert!(
            matches!(
                dict_batches[0].schema().field(0).data_type(),
                DataType::Dictionary(_, _)
            ),
            "expected Dictionary type, got {:?}",
            dict_batches[0].schema().field(0).data_type()
        );

        // 2. `with_force_view_types(true)` produces Utf8View string columns.
        let ctx_view = SessionContext::new();
        let view_options = ParkayOptions::new().with_force_view_types(true);
        let view_table =
            ParkayTable::try_new_with_options(&ctx_view.state(), path_str, view_options).await?;
        ctx_view.register_table("t_view", Arc::new(view_table))?;

        let view_batches = ctx_view
            .sql("SELECT category, text FROM t_view LIMIT 10")
            .await?
            .collect()
            .await?;
        assert_ne!(view_batches.len(), 0);
        assert_eq!(
            view_batches[0].schema().field(0).data_type(),
            &DataType::Utf8View
        );
        assert_eq!(
            view_batches[0].schema().field(1).data_type(),
            &DataType::Utf8View
        );

        Ok(())
    }
}
