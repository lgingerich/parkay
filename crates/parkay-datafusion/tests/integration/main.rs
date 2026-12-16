//! End-to-end SQL integration tests for `parkay-datafusion`.

use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use arrow_array::{Array, Float64Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use datafusion::error::{DataFusionError, Result as DFResult};
use datafusion::prelude::{SessionConfig, SessionContext};
use futures_util::TryStreamExt;
use object_store::local::LocalFileSystem;
use object_store::path::Path as ObjectPath;
use parkay_arrow::{ArrowSchemaOptions, DictionaryPolicy};
use parkay_datafusion::{ObjectStoreReader, ParkayOptions, ParkayTable};
use parquet::arrow::ArrowWriter;
use parquet::file::properties::{EnabledStatistics, WriterProperties};
use tempfile::TempDir;

fn write_parquet_file_with_props(
    path: &Path,
    batches: &[RecordBatch],
    props: WriterProperties,
) -> DFResult<()> {
    let file = File::create(path)?;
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

fn write_parquet_file(
    path: &Path,
    batches: &[RecordBatch],
    max_row_group_row_count: usize,
) -> DFResult<()> {
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(max_row_group_row_count))
        .build();
    write_parquet_file_with_props(path, batches, props)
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
        let table = ParkayTable::try_from_path(&ctx.state(), &file_path).await?;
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
        let table = ParkayTable::try_from_path(&ctx.state(), dir.path()).await?;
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
        let table = ParkayTable::try_from_path(&ctx.state(), &file_path).await?;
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

        // 1. `with_preserve_dictionary(true)` produces Dictionary-typed string columns.
        let ctx_dict = SessionContext::new();
        let dict_options = ParkayOptions::new().with_preserve_dictionary(true);
        let dict_table =
            ParkayTable::try_from_path_with_options(&ctx_dict.state(), &file_path, dict_options)
                .await?;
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
            ParkayTable::try_from_path_with_options(&ctx_view.state(), &file_path, view_options)
                .await?;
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

    #[tokio::test]
    async fn float_nan_comparisons_match_native_parquet() -> DFResult<()> {
        let dir = TempDir::new()?;
        let file_path = dir.path().join("floats_nan.parquet");

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("f", DataType::Float64, true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5, 6, 7, 8, 9])),
                Arc::new(Float64Array::from(vec![
                    Some(-2.5),
                    Some(0.0),
                    Some(f64::NAN),
                    Some(1.0),
                    Some(2.5),
                    None,
                    Some(f64::NAN),
                    Some(f64::NEG_INFINITY),
                    Some(f64::INFINITY),
                ])),
            ],
        )?;
        write_parquet_file(&file_path, std::slice::from_ref(&batch), 3)?;

        let ctx = SessionContext::new();
        let table = ParkayTable::try_from_path(&ctx.state(), &file_path).await?;
        ctx.register_table("parkay_floats", Arc::new(table))?;
        ctx.register_batch("native_floats", batch)?;

        let collect_rows = |batches: &[RecordBatch]| -> DFResult<Vec<(i64, Option<u64>)>> {
            let mut out = Vec::new();
            for b in batches {
                let ids = b
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or_else(|| DataFusionError::Internal("expected Int64Array".to_owned()))?;
                let fs = b
                    .column(1)
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| DataFusionError::Internal("expected Float64Array".to_owned()))?;
                for i in 0..b.num_rows() {
                    let val = if fs.is_null(i) {
                        None
                    } else {
                        let v = fs.value(i);
                        Some(if v.is_nan() {
                            f64::NAN.to_bits()
                        } else {
                            v.to_bits()
                        })
                    };
                    out.push((ids.value(i), val));
                }
            }
            Ok(out)
        };

        let predicates = [
            "f > 1.0", "f >= 1.0", "1.0 < f", "f = f", "f != 1.0", "f < 1.0",
        ];

        for pred in predicates {
            let parkay_batches = ctx
                .sql(&format!(
                    "SELECT id, f FROM parkay_floats WHERE {pred} ORDER BY id"
                ))
                .await?
                .collect()
                .await?;
            let native_batches = ctx
                .sql(&format!(
                    "SELECT id, f FROM native_floats WHERE {pred} ORDER BY id"
                ))
                .await?
                .collect()
                .await?;
            let parkay_rows = collect_rows(&parkay_batches)?;
            let native_rows = collect_rows(&native_batches)?;
            assert_eq!(parkay_rows, native_rows, "mismatch for WHERE {pred}");
            if pred == "f > 1.0" {
                let ids: Vec<i64> = parkay_rows.iter().map(|(id, _)| *id).collect();
                assert!(
                    ids.contains(&3) && ids.contains(&7),
                    "expected NaN rows in f > 1.0, got {ids:?}"
                );
            }
        }

        Ok(())
    }

    #[tokio::test]
    async fn multi_file_reordered_columns() -> DFResult<()> {
        let dir = TempDir::new()?;
        let file_a = dir.path().join("part-0.parquet");
        let file_b = dir.path().join("part-1.parquet");

        let schema_ab = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int64, false),
        ]));
        let batch_a = RecordBatch::try_new(
            schema_ab,
            vec![
                Arc::new(Int64Array::from(vec![1, 5, 10])),
                Arc::new(Int64Array::from(vec![100, 500, 1000])),
            ],
        )?;

        let schema_ba = Arc::new(Schema::new(vec![
            Field::new("b", DataType::Int64, false),
            Field::new("a", DataType::Int64, false),
        ]));
        let batch_b = RecordBatch::try_new(
            schema_ba,
            vec![
                Arc::new(Int64Array::from(vec![200, 600, 2000])),
                Arc::new(Int64Array::from(vec![2, 6, 20])),
            ],
        )?;

        write_parquet_file(&file_a, &[batch_a], 2)?;
        write_parquet_file(&file_b, &[batch_b], 2)?;

        let ctx = SessionContext::new();
        let table = ParkayTable::try_from_path(&ctx.state(), dir.path()).await?;
        ctx.register_table("reordered", Arc::new(table))?;

        let collect_pairs = |batches: &[RecordBatch]| -> DFResult<Vec<(i64, i64)>> {
            let mut rows = Vec::new();
            for batch in batches {
                let c0 = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or_else(|| DataFusionError::Internal("expected Int64Array".to_owned()))?;
                let c1 = batch
                    .column(1)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or_else(|| DataFusionError::Internal("expected Int64Array".to_owned()))?;
                for i in 0..batch.num_rows() {
                    rows.push((c0.value(i), c1.value(i)));
                }
            }
            Ok(rows)
        };

        let batches = ctx
            .sql("SELECT a, b FROM reordered WHERE a > 4 ORDER BY a")
            .await?
            .collect()
            .await?;
        assert_eq!(
            collect_pairs(&batches)?,
            vec![(5, 500), (6, 600), (10, 1000), (20, 2000)]
        );

        let batch_pred_batches = ctx
            .sql("SELECT b, a FROM reordered WHERE a + b > 600 ORDER BY a")
            .await?
            .collect()
            .await?;
        assert_eq!(
            collect_pairs(&batch_pred_batches)?,
            vec![(600, 6), (1000, 10), (2000, 20)]
        );

        Ok(())
    }

    fn make_large_single_rg_batch(row_count: usize) -> DFResult<RecordBatch> {
        let mut ids = Vec::with_capacity(row_count);
        let mut ts = Vec::with_capacity(row_count);
        let mut categories = Vec::with_capacity(row_count);
        let mut owned_texts = Vec::with_capacity(row_count);

        for i in 0..row_count {
            let id = i64::try_from(i)
                .map_err(|err| DataFusionError::Internal(format!("row index overflow: {err}")))?;
            ids.push(id);
            ts.push(id * 17 + 42);
            categories.push(if i % 3 == 0 {
                "a"
            } else if i % 3 == 1 {
                "b"
            } else {
                "c"
            });
            if i % 11 == 0 {
                owned_texts.push(Some(format!(
                    "row-{i:06}-needle-payload-padding-0123456789"
                )));
            } else {
                owned_texts.push(Some(format!(
                    "row-{i:06}-regular-payload-padding-0123456789"
                )));
            }
        }
        let text_refs: Vec<Option<&str>> = owned_texts.iter().map(|s| s.as_deref()).collect();
        make_sample_batch(&ids, &ts, &categories, &text_refs)
    }

    fn collect_i64_col(batches: &[RecordBatch], col_idx: usize) -> DFResult<Vec<i64>> {
        let mut out = Vec::new();
        for batch in batches {
            let arr = batch
                .column(col_idx)
                .as_any()
                .downcast_ref::<Int64Array>()
                .ok_or_else(|| DataFusionError::Internal("expected Int64Array".to_owned()))?;
            out.extend(arr.values().iter().copied());
        }
        Ok(out)
    }

    #[tokio::test]
    async fn single_row_group_byte_range_split_with_offset_index() -> DFResult<()> {
        let dir = TempDir::new()?;
        let file_path = dir.path().join("single_rg_with_oi.parquet");
        let row_count = 16_384_usize;
        let batch = make_large_single_rg_batch(row_count)?;

        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(100_000))
            .set_dictionary_enabled(false)
            .set_data_page_size_limit(1024)
            .set_data_page_row_count_limit(512)
            .set_write_batch_size(64)
            .set_statistics_enabled(EnabledStatistics::Page)
            .build();
        write_parquet_file_with_props(&file_path, &[batch], props)?;

        let multi_config = SessionConfig::new()
            .with_target_partitions(4)
            .with_repartition_file_scans(true)
            .with_repartition_file_min_size(0);
        let ctx_multi = SessionContext::new_with_config(multi_config);
        let table_multi = ParkayTable::try_from_path(&ctx_multi.state(), &file_path).await?;
        ctx_multi.register_table("t", Arc::new(table_multi))?;

        let single_config = SessionConfig::new().with_target_partitions(1);
        let ctx_single = SessionContext::new_with_config(single_config);
        let table_single = ParkayTable::try_from_path(&ctx_single.state(), &file_path).await?;
        ctx_single.register_table("t", Arc::new(table_single))?;

        // Verify via execute_stream_partitioned that work is actually split across >= 2 partitions.
        // A volatile `random() >= 0.0` predicate keeps a `FilterExec` above `DataSourceExec` so
        // DataFusion's `EnforceDistribution` rule repartitions the file scan into 4 byte-range
        // `FileRange` partitions. Poll partitions concurrently so DataFusion's work-stealing
        // `FileScanConfig` does not let partition 0 steal all ranges before others are polled.
        let streams = ctx_multi
            .sql("SELECT id, text FROM t WHERE random() >= 0.0")
            .await?
            .execute_stream_partitioned()
            .await?;
        assert_eq!(streams.len(), 4, "expected 4 scan partitions");
        let handles: Vec<_> = streams
            .into_iter()
            .map(|stream| {
                tokio::spawn(async move { stream.try_collect::<Vec<RecordBatch>>().await })
            })
            .collect();
        let mut non_empty_partitions = 0_usize;
        let mut total_rows = 0_usize;
        let mut per_part = Vec::new();
        for handle in handles {
            let part_batches = handle.await.map_err(|err| {
                DataFusionError::Internal(format!("partition task failed: {err}"))
            })??;
            let part_rows: usize = part_batches.iter().map(RecordBatch::num_rows).sum();
            if part_rows > 0 {
                non_empty_partitions += 1;
            }
            per_part.push(part_rows);
            total_rows += part_rows;
        }
        assert!(
            non_empty_partitions >= 2,
            "expected at least 2 non-empty partitions, got {non_empty_partitions} (per_part={per_part:?})"
        );
        assert_eq!(total_rows, row_count);

        // Compare aggregates, filtered queries, LIKE pushdown, and 0-column COUNT(*) against single-partition.
        let queries = [
            "SELECT COUNT(*) FROM t",
            "SELECT SUM(id) FROM t",
            "SELECT id FROM t WHERE id >= 1500 AND id < 6500 AND category = 'a' ORDER BY id",
            "SELECT id FROM t WHERE text LIKE '%needle%' ORDER BY id",
        ];
        for sql in queries {
            let multi_batches = ctx_multi.sql(sql).await?.collect().await?;
            let single_batches = ctx_single.sql(sql).await?.collect().await?;
            let multi_vals = collect_i64_col(&multi_batches, 0)?;
            let single_vals = collect_i64_col(&single_batches, 0)?;
            assert_eq!(multi_vals, single_vals, "mismatch for SQL: {sql}");
        }

        Ok(())
    }

    #[tokio::test]
    async fn single_row_group_byte_range_midpoint_fallback_without_offset_index() -> DFResult<()> {
        let dir = TempDir::new()?;
        let file_path = dir.path().join("single_rg_no_oi.parquet");
        let row_count = 16_384_usize;
        let batch = make_large_single_rg_batch(row_count)?;

        // `EnabledStatistics::Chunk` omits page-level ColumnIndex/OffsetIndex.
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(100_000))
            .set_data_page_size_limit(1024)
            .set_write_batch_size(64)
            .set_statistics_enabled(EnabledStatistics::Chunk)
            .build();
        write_parquet_file_with_props(&file_path, &[batch], props)?;

        let multi_config = SessionConfig::new()
            .with_target_partitions(4)
            .with_repartition_file_scans(true)
            .with_repartition_file_min_size(0);
        let ctx_multi = SessionContext::new_with_config(multi_config);
        let table_multi = ParkayTable::try_from_path(&ctx_multi.state(), &file_path).await?;
        ctx_multi.register_table("t", Arc::new(table_multi))?;

        let single_config = SessionConfig::new().with_target_partitions(1);
        let ctx_single = SessionContext::new_with_config(single_config);
        let table_single = ParkayTable::try_from_path(&ctx_single.state(), &file_path).await?;
        ctx_single.register_table("t", Arc::new(table_single))?;

        let queries = [
            "SELECT COUNT(*) FROM t",
            "SELECT SUM(id) FROM t",
            "SELECT id FROM t WHERE id >= 1000 AND id < 3000 ORDER BY id",
        ];
        for sql in queries {
            let multi_batches = ctx_multi.sql(sql).await?.collect().await?;
            let single_batches = ctx_single.sql(sql).await?.collect().await?;
            let multi_vals = collect_i64_col(&multi_batches, 0)?;
            let single_vals = collect_i64_col(&single_batches, 0)?;
            assert_eq!(multi_vals, single_vals, "mismatch for SQL: {sql}");
        }

        let count_batches = ctx_multi
            .sql("SELECT COUNT(*) FROM t")
            .await?
            .collect()
            .await?;
        let count = collect_i64_col(&count_batches, 0)?;
        assert_eq!(count, vec![i64::try_from(row_count).unwrap_or(0)]);

        Ok(())
    }

    #[tokio::test]
    async fn options_schema_batch_size_and_object_store_reader_accessors() -> DFResult<()> {
        let schema_opts = ArrowSchemaOptions::new()
            .with_force_view_types(true)
            .with_dictionary_policy(DictionaryPolicy::Preserve)
            .with_verify_checksums(false)
            .with_encoded_pushdown(false);
        let opts = ParkayOptions::new()
            .with_schema_options(schema_opts)
            .with_batch_size(4096);
        assert_eq!(opts.schema_options(), schema_opts);
        assert!(opts.force_view_types());
        assert!(opts.preserve_dictionary());
        assert!(!opts.verify_checksums());
        assert!(!opts.encoded_pushdown());
        assert!(opts.clone().with_encoded_pushdown(true).encoded_pushdown());
        assert_eq!(opts.batch_size(), Some(4096));

        let opts_cleared = opts.with_batch_size(None);
        assert_eq!(opts_cleared.batch_size(), None);

        let store: Arc<dyn object_store::ObjectStore> = Arc::new(LocalFileSystem::new());
        let location = ObjectPath::from("example/part-0.parquet");
        let reader = ObjectStoreReader::new(Arc::clone(&store), location.clone(), 128);
        assert!(Arc::ptr_eq(reader.store(), &store));
        assert_eq!(reader.location(), &location);
        assert_eq!(reader.size(), 128);
        assert_eq!(reader.len(), 128);
        assert!(!reader.is_empty());

        let empty_reader = ObjectStoreReader::new(Arc::clone(&store), location, 0);
        assert_eq!(empty_reader.len(), 0);
        assert!(empty_reader.is_empty());

        // End-to-end: `with_schema_options` takes effect and `with_batch_size(0)` fails cleanly.
        let dir = TempDir::new()?;
        let file_path = dir.path().join("opts.parquet");
        let batch = make_sample_batch(&[1, 2], &[10, 20], &["a", "b"], &[Some("x"), Some("y")])?;
        write_parquet_file(&file_path, &[batch], 2)?;

        let ctx = SessionContext::new();
        let view_opts = ParkayOptions::new()
            .with_schema_options(ArrowSchemaOptions::new().with_force_view_types(true))
            .with_batch_size(1);
        let table =
            ParkayTable::try_from_path_with_options(&ctx.state(), &file_path, view_opts).await?;
        ctx.register_table("opts_t", Arc::new(table))?;
        let out_batches = ctx
            .sql("SELECT category FROM opts_t")
            .await?
            .collect()
            .await?;
        assert_ne!(out_batches.len(), 0);
        assert_eq!(
            out_batches[0].schema().field(0).data_type(),
            &DataType::Utf8View
        );

        let zero_ctx = SessionContext::new();
        let zero_opts = ParkayOptions::new().with_batch_size(0);
        let zero_table =
            ParkayTable::try_from_path_with_options(&zero_ctx.state(), &file_path, zero_opts)
                .await?;
        zero_ctx.register_table("zero_t", Arc::new(zero_table))?;
        let zero_result = zero_ctx.sql("SELECT id FROM zero_t").await?.collect().await;
        assert!(
            zero_result.is_err(),
            "expected batch_size = 0 to fail when opening file"
        );

        Ok(())
    }

    #[tokio::test]
    async fn sql_like_pushdown_and_ilike_fallback() -> DFResult<()> {
        let dir = TempDir::new()?;
        let file_path = dir.path().join("like_pushdown.parquet");
        let batch = make_sample_batch(
            &[1, 2, 3, 4, 5],
            &[10, 20, 30, 40, 50],
            &["foo_1", "foo_2", "FOO_3", "bar_end", "mid_ok"],
            &[
                Some("https://a.test/cart"),
                Some("https://a.test/pay"),
                Some("HTTPS://A.TEST/PAY"),
                Some("other"),
                None,
            ],
        )?;
        write_parquet_file(&file_path, &[batch], 5)?;

        let ctx = SessionContext::new();
        let table = ParkayTable::try_from_path(&ctx.state(), &file_path).await?;
        ctx.register_table("like_t", Arc::new(table))?;

        let prefix_ids = collect_i64_col(
            &ctx.sql("SELECT id FROM like_t WHERE category LIKE 'foo_%' ORDER BY id")
                .await?
                .collect()
                .await?,
            0,
        )?;
        assert_eq!(prefix_ids, vec![1, 2]);

        let suffix_ids = collect_i64_col(
            &ctx.sql("SELECT id FROM like_t WHERE text LIKE '%/pay' ORDER BY id")
                .await?
                .collect()
                .await?,
            0,
        )?;
        assert_eq!(suffix_ids, vec![2]);

        let underscore_ids = collect_i64_col(
            &ctx.sql("SELECT id FROM like_t WHERE category LIKE 'mid___' ORDER BY id")
                .await?
                .collect()
                .await?,
            0,
        )?;
        assert_eq!(underscore_ids, vec![5]);

        // ILIKE falls back cleanly to DataFusion's Unicode-exact BatchPredicate.
        let ilike_ids = collect_i64_col(
            &ctx.sql("SELECT id FROM like_t WHERE category ILIKE 'foo_%' ORDER BY id")
                .await?
                .collect()
                .await?,
            0,
        )?;
        assert_eq!(ilike_ids, vec![1, 2, 3]);

        Ok(())
    }

    #[cfg(feature = "encryption")]
    #[tokio::test]
    async fn sql_queries_encrypted_parquet_files_with_pushdown() -> DFResult<()> {
        use parkay_datafusion::{AesKey, FileDecryptionProperties};

        let props = FileDecryptionProperties::new()
            .with_footer_key(AesKey::try_from(&b"0123456789012345"[..]).unwrap())
            .with_column_key(
                "double_field",
                AesKey::try_from(&b"1234567890123450"[..]).unwrap(),
            )
            .with_column_key(
                "float_field",
                AesKey::try_from(&b"1234567890123451"[..]).unwrap(),
            );
        let options = ParkayOptions::new().with_decryption_properties(props);

        let ctx = SessionContext::new();
        let dir = TempDir::new()?;
        let data_dir =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/parquet-testing/data");

        for (table_name, file_name, expected_rows) in [
            (
                "enc_gcm",
                "encrypt_columns_and_footer.parquet.encrypted",
                50_i64,
            ),
            (
                "enc_ctr",
                "encrypt_columns_and_footer_ctr.parquet.encrypted",
                50_i64,
            ),
            (
                "enc_bloom",
                "encrypt_columns_and_footer_bloom_filter.parquet.encrypted",
                2000_i64,
            ),
        ] {
            let dst = dir.path().join(format!("{table_name}.parquet"));
            std::fs::copy(data_dir.join(file_name), &dst)?;
            let url = format!("file://{}", dst.display());
            let table =
                ParkayTable::try_new_with_options(&ctx.state(), &url, options.clone()).await?;
            ctx.register_table(table_name, Arc::new(table))?;

            let count_batches = ctx
                .sql(&format!("SELECT COUNT(*) FROM {table_name}"))
                .await?
                .collect()
                .await?;
            let count = count_batches[0]
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .value(0);
            assert_eq!(count, expected_rows, "{table_name}: row count");
        }

        // Verify pushed-down filter over encrypted float_field + Bloom-filtered double_field.
        let filtered = ctx
            .sql("SELECT COUNT(*) FROM enc_gcm WHERE float_field > 10.0")
            .await?
            .collect()
            .await?;
        let filtered_count = filtered[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0);
        assert!(filtered_count > 0 && filtered_count < 50);

        let pruned = ctx
            .sql("SELECT COUNT(*) FROM enc_bloom WHERE double_field = -999999.5")
            .await?
            .collect()
            .await?;
        let pruned_count = pruned[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0);
        assert_eq!(pruned_count, 0);

        Ok(())
    }
}
