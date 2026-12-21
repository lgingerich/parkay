//! End-to-end SQL integration tests for `parkay-datafusion`.

#[cfg(test)]
mod differential;
#[cfg(test)]
mod frse;
#[cfg(test)]
mod io_contracts;
#[cfg(test)]
mod plan_and_metrics;
#[cfg(test)]
mod writer;

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use arrow_array::{
    Array, Float32Array, Float64Array, Int64Array, NullArray, RecordBatch, StringArray,
    StringViewArray,
};
use arrow_schema::{DataType, Field, Schema};
use datafusion::error::{DataFusionError, Result as DFResult};
use datafusion::prelude::{SessionConfig, SessionContext};
use futures_util::TryStreamExt;
use object_store::local::LocalFileSystem;
use object_store::path::Path as ObjectPath;
use parkay_arrow::{ArrowSchemaOptions, DictionaryPolicy};
use parkay_datafusion::{
    ObjectStoreReader, ParkayFormatFactory, ParkayOptions, ParkaySource, ParkayTable,
};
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
                    .downcast_ref::<StringViewArray>()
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
                .downcast_ref::<StringViewArray>()
                .ok_or_else(|| DataFusionError::Internal("expected StringViewArray".to_owned()))?;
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
            .with_dictionary_policy(DictionaryPolicy::Preserve);
        let opts = ParkayOptions::new()
            .with_schema_options(schema_opts.clone())
            .with_verify_checksums(false)
            .with_encoded_pushdown(false)
            .with_batch_size(4096);
        assert_eq!(opts.schema_options(), &schema_opts);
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

    fn collect_f64_bits(batches: &[RecordBatch]) -> DFResult<Vec<(i64, Option<u64>)>> {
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
                let bits = (!fs.is_null(i)).then(|| fs.value(i).to_bits());
                out.push((ids.value(i), bits));
            }
        }
        Ok(out)
    }

    fn collect_f32_bits(batches: &[RecordBatch]) -> DFResult<Vec<(i64, Option<u32>)>> {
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
                .downcast_ref::<Float32Array>()
                .ok_or_else(|| DataFusionError::Internal("expected Float32Array".to_owned()))?;
            for i in 0..b.num_rows() {
                let bits = (!fs.is_null(i)).then(|| fs.value(i).to_bits());
                out.push((ids.value(i), bits));
            }
        }
        Ok(out)
    }

    fn make_total_order_float_batch() -> DFResult<RecordBatch> {
        // Place `-NaN` in a later row group so TopK `ORDER BY ... ASC LIMIT 3` tightens its
        // dynamic filter on earlier row groups before scanning the `-NaN` row group.
        let neg_nan_64 = f64::from_bits(f64::NAN.to_bits() | (1_u64 << 63));
        let pos_nan_64 = f64::from_bits(f64::NAN.to_bits() & !(1_u64 << 63));
        let neg_nan_32 = f32::from_bits(f32::NAN.to_bits() | (1_u32 << 31));
        let pos_nan_32 = f32::from_bits(f32::NAN.to_bits() & !(1_u32 << 31));
        assert!(neg_nan_64.is_nan() && neg_nan_64.is_sign_negative());
        assert!(pos_nan_64.is_nan() && pos_nan_64.is_sign_positive());
        assert!(neg_nan_32.is_nan() && neg_nan_32.is_sign_negative());
        assert!(pos_nan_32.is_nan() && pos_nan_32.is_sign_positive());

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("f", DataType::Float64, true),
            Field::new("f32", DataType::Float32, true),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5, 6, 7, 8, 9])),
                Arc::new(Float64Array::from(vec![
                    Some(1.0_f64),
                    Some(0.0_f64),
                    Some(-0.0_f64),
                    Some(-1.0_f64),
                    None,
                    Some(pos_nan_64),
                    Some(2.0_f64),
                    Some(neg_nan_64),
                    Some(f64::NEG_INFINITY),
                ])),
                Arc::new(Float32Array::from(vec![
                    Some(1.0_f32),
                    Some(0.0_f32),
                    Some(-0.0_f32),
                    Some(-1.0_f32),
                    None,
                    Some(pos_nan_32),
                    Some(2.0_f32),
                    Some(neg_nan_32),
                    Some(f32::NEG_INFINITY),
                ])),
            ],
        )
        .map_err(DataFusionError::from)
    }

    #[tokio::test]
    async fn float_total_order_comparisons_and_topk_match_native_parquet() -> DFResult<()> {
        let dir = TempDir::new()?;
        let file_path = dir.path().join("floats_total_order.parquet");
        let batch = make_total_order_float_batch()?;
        write_parquet_file(&file_path, std::slice::from_ref(&batch), 2)?;

        let ctx = SessionContext::new();
        let table = ParkayTable::try_from_path(&ctx.state(), &file_path).await?;
        ctx.register_table("parkay_f", Arc::new(table))?;
        ctx.register_batch("native_f", batch)?;

        let f64_queries = [
            "SELECT id, f FROM {t} WHERE f < 1.0 ORDER BY id",
            "SELECT id, f FROM {t} WHERE f <= 1.0 ORDER BY id",
            "SELECT id, f FROM {t} WHERE f > -1.0 ORDER BY id",
            "SELECT id, f FROM {t} WHERE f >= -1.0 ORDER BY id",
            "SELECT id, f FROM {t} WHERE f = 0.0 ORDER BY id",
            "SELECT id, f FROM {t} WHERE f != 0.0 ORDER BY id",
            "SELECT id, f FROM {t} WHERE f < 0.0 ORDER BY id",
            "SELECT id, f FROM {t} WHERE f <= -0.0 ORDER BY id",
            "SELECT id, f FROM {t} WHERE f IN (0.0, 1.0) ORDER BY id",
            "SELECT id, f FROM {t} WHERE f IS NULL ORDER BY id",
            "SELECT id, f FROM {t} WHERE f IS NOT NULL ORDER BY id",
            "SELECT id, f FROM {t} ORDER BY f ASC LIMIT 3",
            "SELECT id, f FROM {t} ORDER BY f DESC LIMIT 3",
        ];

        for tmpl in f64_queries {
            let parkay_rows = collect_f64_bits(
                &ctx.sql(&tmpl.replace("{t}", "parkay_f"))
                    .await?
                    .collect()
                    .await?,
            )?;
            let native_rows = collect_f64_bits(
                &ctx.sql(&tmpl.replace("{t}", "native_f"))
                    .await?
                    .collect()
                    .await?,
            )?;
            assert_eq!(parkay_rows, native_rows, "f64 mismatch for query: {tmpl}");
            if tmpl.contains("ORDER BY f ASC LIMIT 3") {
                assert_eq!(
                    parkay_rows[0].0, 8,
                    "expected -NaN row (id=8) first in ORDER BY f ASC LIMIT 3, got {parkay_rows:?}"
                );
            }
        }

        let f32_queries = [
            "SELECT id, f32 FROM {t} WHERE f32 < CAST(1.0 AS FLOAT) ORDER BY id",
            "SELECT id, f32 FROM {t} WHERE f32 <= CAST(1.0 AS FLOAT) ORDER BY id",
            "SELECT id, f32 FROM {t} WHERE f32 > CAST(-1.0 AS FLOAT) ORDER BY id",
            "SELECT id, f32 FROM {t} WHERE f32 >= CAST(-1.0 AS FLOAT) ORDER BY id",
            "SELECT id, f32 FROM {t} WHERE f32 = CAST(0.0 AS FLOAT) ORDER BY id",
            "SELECT id, f32 FROM {t} WHERE f32 != CAST(0.0 AS FLOAT) ORDER BY id",
            "SELECT id, f32 FROM {t} WHERE f32 < CAST(0.0 AS FLOAT) ORDER BY id",
            "SELECT id, f32 FROM {t} WHERE f32 <= CAST(-0.0 AS FLOAT) ORDER BY id",
            "SELECT id, f32 FROM {t} WHERE f32 IN (CAST(0.0 AS FLOAT), CAST(1.0 AS FLOAT)) ORDER BY id",
            "SELECT id, f32 FROM {t} ORDER BY f32 ASC LIMIT 3",
        ];

        for tmpl in f32_queries {
            let parkay_rows = collect_f32_bits(
                &ctx.sql(&tmpl.replace("{t}", "parkay_f"))
                    .await?
                    .collect()
                    .await?,
            )?;
            let native_rows = collect_f32_bits(
                &ctx.sql(&tmpl.replace("{t}", "native_f"))
                    .await?
                    .collect()
                    .await?,
            )?;
            assert_eq!(parkay_rows, native_rows, "f32 mismatch for query: {tmpl}");
            if tmpl.contains("ORDER BY f32 ASC LIMIT 3") {
                assert_eq!(
                    parkay_rows[0].0, 8,
                    "expected -NaN f32 row (id=8) first in ORDER BY f32 ASC LIMIT 3, got {parkay_rows:?}"
                );
            }
        }

        Ok(())
    }

    fn write_field_id_swapped_parquet(path: &Path) -> DFResult<()> {
        use parquet::column::writer::ColumnWriter;
        use parquet::file::reader::{FileReader, SerializedFileReader};
        use parquet::file::writer::SerializedFileWriter;
        use parquet::schema::parser::parse_message_type;

        let arrow_schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, true).with_metadata(HashMap::from([(
                "PARQUET:field_id".to_owned(),
                "1".to_owned(),
            )])),
            Field::new("b", DataType::Int64, true).with_metadata(HashMap::from([(
                "PARQUET:field_id".to_owned(),
                "2".to_owned(),
            )])),
        ]));
        let mut dummy_buf = Vec::new();
        {
            let w = ArrowWriter::try_new(&mut dummy_buf, Arc::clone(&arrow_schema), None)
                .map_err(|err| DataFusionError::External(Box::new(err)))?;
            w.close()
                .map_err(|err| DataFusionError::External(Box::new(err)))?;
        }
        let dummy_reader = SerializedFileReader::new(bytes::Bytes::from(dummy_buf))
            .map_err(|err| DataFusionError::External(Box::new(err)))?;
        let arrow_schema_kv = dummy_reader
            .metadata()
            .file_metadata()
            .key_value_metadata()
            .and_then(|kvs| kvs.iter().find(|kv| kv.key == "ARROW:schema").cloned())
            .ok_or_else(|| DataFusionError::Internal("missing ARROW:schema metadata".to_owned()))?;

        // Leaf 0 is `old_a = 1` (Arrow `"a"`), leaf 1 is `a = 2` (Arrow `"b"`).
        let parquet_schema = Arc::new(
            parse_message_type(
                "message schema {
                    OPTIONAL INT64 old_a = 1;
                    OPTIONAL INT64 a = 2;
                }",
            )
            .map_err(|err| DataFusionError::External(Box::new(err)))?,
        );
        let props = Arc::new(
            WriterProperties::builder()
                .set_key_value_metadata(Some(vec![arrow_schema_kv]))
                .build(),
        );
        let file = File::create(path)?;
        let mut writer = SerializedFileWriter::new(file, parquet_schema, props)
            .map_err(|err| DataFusionError::External(Box::new(err)))?;

        // RG 0: old_a (Arrow `a`) = [42, 100], a (Arrow `b`) = [999, 42]
        // RG 1: old_a (Arrow `a`) = [7, NULL], a (Arrow `b`) = [1, 50]
        let row_groups: &[(&[Option<i64>], &[Option<i64>])] = &[
            (&[Some(42), Some(100)], &[Some(999), Some(42)]),
            (&[Some(7), None], &[Some(1), Some(50)]),
        ];
        for &(col0, col1) in row_groups {
            let mut rg = writer
                .next_row_group()
                .map_err(|err| DataFusionError::External(Box::new(err)))?;
            for col_vals in [col0, col1] {
                let mut col_writer = rg
                    .next_column()
                    .map_err(|err| DataFusionError::External(Box::new(err)))?
                    .ok_or_else(|| {
                        DataFusionError::Internal("expected next column writer".to_owned())
                    })?;
                let def_levels: Vec<i16> =
                    col_vals.iter().map(|v| i16::from(v.is_some())).collect();
                let values: Vec<i64> = col_vals.iter().filter_map(|&v| v).collect();
                if let ColumnWriter::Int64ColumnWriter(typed) = col_writer.untyped() {
                    typed
                        .write_batch(&values, Some(&def_levels), None)
                        .map_err(|err| DataFusionError::External(Box::new(err)))?;
                } else {
                    return Err(DataFusionError::Internal(
                        "expected Int64ColumnWriter".to_owned(),
                    ));
                }
                col_writer
                    .close()
                    .map_err(|err| DataFusionError::External(Box::new(err)))?;
            }
            rg.close()
                .map_err(|err| DataFusionError::External(Box::new(err)))?;
        }
        writer
            .close()
            .map_err(|err| DataFusionError::External(Box::new(err)))?;
        Ok(())
    }

    #[tokio::test]
    async fn filter_resolves_columns_by_parquet_field_id_not_raw_name() -> DFResult<()> {
        let dir = TempDir::new()?;
        let file_path = dir.path().join("field_id_swap.parquet");
        write_field_id_swapped_parquet(&file_path)?;

        let ctx = SessionContext::new();
        let table = ParkayTable::try_from_path(&ctx.state(), &file_path).await?;
        ctx.register_table("t", Arc::new(table))?;

        let collect_opt_pairs =
            |batches: &[RecordBatch]| -> DFResult<Vec<(Option<i64>, Option<i64>)>> {
                let mut rows = Vec::new();
                for b in batches {
                    let a = b
                        .column(0)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .ok_or_else(|| {
                            DataFusionError::Internal("expected Int64Array".to_owned())
                        })?;
                    let b_col = b
                        .column(1)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .ok_or_else(|| {
                            DataFusionError::Internal("expected Int64Array".to_owned())
                        })?;
                    for i in 0..b.num_rows() {
                        rows.push((
                            (!a.is_null(i)).then(|| a.value(i)),
                            (!b_col.is_null(i)).then(|| b_col.value(i)),
                        ));
                    }
                }
                Ok(rows)
            };

        // `WHERE a = 42` must filter on leaf 0 (`old_a`, field_id=1), NOT leaf 1 (`a`, field_id=2).
        let eq_rows = collect_opt_pairs(
            &ctx.sql("SELECT a, b FROM t WHERE a = 42")
                .await?
                .collect()
                .await?,
        )?;
        assert_eq!(eq_rows, vec![(Some(42), Some(999))]);

        // `WHERE a IS NULL` must find the NULL in leaf 0 (`old_a`), NOT leaf 1 (no nulls).
        let null_rows = collect_opt_pairs(
            &ctx.sql("SELECT a, b FROM t WHERE a IS NULL")
                .await?
                .collect()
                .await?,
        )?;
        assert_eq!(null_rows, vec![(None, Some(50))]);

        // `ORDER BY a ASC LIMIT 1` exercises TopK `DataFusionDynamicRowFilter` across row groups.
        let topk_rows = collect_opt_pairs(
            &ctx.sql("SELECT a, b FROM t ORDER BY a ASC LIMIT 1")
                .await?
                .collect()
                .await?,
        )?;
        assert_eq!(topk_rows, vec![(Some(7), Some(1))]);

        Ok(())
    }

    #[tokio::test]
    async fn null_typed_column_filter_falls_back_to_datafusion() -> DFResult<()> {
        let dir = TempDir::new()?;
        let file_path = dir.path().join("null_col.parquet");

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("n", DataType::Null, true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
                Arc::new(NullArray::new(4)),
            ],
        )?;
        write_parquet_file(&file_path, std::slice::from_ref(&batch), 2)?;

        let ctx = SessionContext::new();
        let table = ParkayTable::try_from_path(&ctx.state(), &file_path).await?;
        ctx.register_table("parkay_null", Arc::new(table))?;
        ctx.register_batch("native_null", batch)?;

        let queries = [
            "SELECT id FROM {t} WHERE n IS NULL OR id = 1 ORDER BY id",
            "SELECT id FROM {t} WHERE NOT (n IS NULL) ORDER BY id",
            "SELECT id FROM {t} WHERE id = 2 AND n IS NULL ORDER BY id",
        ];

        for tmpl in queries {
            let parkay_ids = collect_i64_col(
                &ctx.sql(&tmpl.replace("{t}", "parkay_null"))
                    .await?
                    .collect()
                    .await?,
                0,
            )?;
            let native_ids = collect_i64_col(
                &ctx.sql(&tmpl.replace("{t}", "native_null"))
                    .await?
                    .collect()
                    .await?,
                0,
            )?;
            assert_eq!(parkay_ids, native_ids, "mismatch for query: {tmpl}");
        }

        Ok(())
    }

    #[tokio::test]
    async fn zero_column_conjuncts_in_pushdown_and_with_predicate() -> DFResult<()> {
        use datafusion::common::ScalarValue;
        use datafusion::common::config::ConfigOptions;
        use datafusion::datasource::file_format::file_compression_type::FileCompressionType;
        use datafusion::datasource::listing::PartitionedFile;
        use datafusion::datasource::object_store::ObjectStoreUrl;
        use datafusion::datasource::physical_plan::{FileScanConfigBuilder, FileSource};
        use datafusion::datasource::source::DataSourceExec;
        use datafusion::datasource::table_schema::TableSchema;
        use datafusion::logical_expr::Operator;
        use datafusion::physical_expr::expressions::{BinaryExpr, Column, Literal};
        use datafusion::physical_expr::{PhysicalExpr, conjunction};
        use datafusion::physical_plan::collect;
        use datafusion::physical_plan::filter_pushdown::PushedDown;

        let dir = TempDir::new()?;
        let file_path = dir.path().join("zero_col_conjunct.parquet");
        let batch = make_sample_batch(
            &[1, 2, 3],
            &[10, 20, 30],
            &["a", "b", "c"],
            &[None, None, None],
        )?;
        let file_schema = batch.schema();
        write_parquet_file(&file_path, &[batch], 2)?;

        let table_schema = TableSchema::from(Arc::clone(&file_schema));
        let source = ParkaySource::new(table_schema.clone());

        let id_gt_1: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("id", 0)),
            Operator::Gt,
            Arc::new(Literal::new(ScalarValue::Int64(Some(1)))),
        ));
        let lit_false: Arc<dyn PhysicalExpr> =
            Arc::new(Literal::new(ScalarValue::Boolean(Some(false))));
        let lit_true: Arc<dyn PhysicalExpr> =
            Arc::new(Literal::new(ScalarValue::Boolean(Some(true))));
        let unsplit_false = conjunction([Arc::clone(&id_gt_1), lit_false]);

        // Unsplit conjunction containing a 0-column conjunct must NOT be marked PushedDown::Yes.
        let propagation = source
            .try_pushdown_filters(vec![Arc::clone(&unsplit_false)], &ConfigOptions::default())?;
        assert!(
            matches!(propagation.filters.as_slice(), [PushedDown::No]),
            "expected [PushedDown::No], got {:?}",
            propagation.filters
        );

        // Directly attaching an unsplit conjunction with `lit(false)` via `with_predicate` must
        // execute cleanly and return 0 rows instead of an internal compilation error.
        let ctx = SessionContext::new();
        let file_size = std::fs::metadata(&file_path)?.len();
        let file_str = file_path
            .to_str()
            .ok_or_else(|| DataFusionError::Internal("non-UTF-8 temp path".to_owned()))?;
        let partitioned = PartitionedFile::new(file_str, file_size);

        let config_false = FileScanConfigBuilder::new(
            ObjectStoreUrl::local_filesystem(),
            Arc::new(ParkaySource::new(table_schema.clone()).with_predicate(unsplit_false)),
        )
        .with_file(partitioned.clone())
        .with_file_compression_type(FileCompressionType::UNCOMPRESSED)
        .build();
        let exec_false = DataSourceExec::from_data_source(config_false);
        let batches_false = collect(exec_false, ctx.task_ctx()).await?;
        let total_rows_false: usize = batches_false.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows_false, 0);

        // And `id > 1 AND true` must return `[2, 3]`.
        let unsplit_true = conjunction([id_gt_1, lit_true]);
        let config_true = FileScanConfigBuilder::new(
            ObjectStoreUrl::local_filesystem(),
            Arc::new(ParkaySource::new(table_schema).with_predicate(unsplit_true)),
        )
        .with_file(partitioned)
        .with_file_compression_type(FileCompressionType::UNCOMPRESSED)
        .build();
        let exec_true = DataSourceExec::from_data_source(config_true);
        let batches_true = collect(exec_true, ctx.task_ctx()).await?;
        assert_eq!(collect_i64_col(&batches_true, 0)?, vec![2, 3]);

        Ok(())
    }

    async fn explain_text(ctx: &SessionContext, sql: &str) -> DFResult<String> {
        let batches = ctx.sql(sql).await?.collect().await?;
        let mut text = String::new();
        for b in &batches {
            let col = b
                .column(1)
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or_else(|| DataFusionError::Internal("expected StringArray".to_owned()))?;
            for i in 0..b.num_rows() {
                text.push_str(col.value(i));
                text.push('\n');
            }
        }
        Ok(text)
    }

    #[tokio::test]
    async fn pushdown_filters_false_keeps_filter_exec_and_bypasses_parkay_filters() -> DFResult<()>
    {
        let dir = TempDir::new()?;
        let file_path = dir.path().join("no_pushdown.parquet");
        let batch = make_sample_batch(
            &[1, 2, 3, 4],
            &[40, 30, 20, 10],
            &["a", "b", "a", "b"],
            &[
                Some("alpha"),
                Some("needle one"),
                Some("needle two"),
                Some("omega"),
            ],
        )?;
        write_parquet_file(&file_path, &[batch], 2)?;

        let ctx = SessionContext::new();
        let options_no_pushdown = ParkayOptions::new().with_pushdown_filters(false);
        let options_neither = ParkayOptions::new()
            .with_pushdown_filters(false)
            .with_pruning(false);
        let table =
            ParkayTable::try_from_path_with_options(&ctx.state(), &file_path, options_no_pushdown)
                .await?;
        ctx.register_table("t", Arc::new(table))?;
        let table_no_prune =
            ParkayTable::try_from_path_with_options(&ctx.state(), &file_path, options_neither)
                .await?;
        ctx.register_table("t_no_prune", Arc::new(table_no_prune))?;

        let plan_text = explain_text(
            &ctx,
            "EXPLAIN SELECT id FROM t WHERE id > 1 AND text LIKE '%needle%'",
        )
        .await?;
        assert!(
            plan_text.contains("FilterExec"),
            "expected FilterExec in plan when pushdown_filters=false, got:\n{plan_text}"
        );

        let no_prune_text = explain_text(
            &ctx,
            "EXPLAIN SELECT id FROM t_no_prune WHERE id > 1 AND text LIKE '%needle%'",
        )
        .await?;
        assert!(
            no_prune_text.contains("FilterExec"),
            "expected FilterExec in plan when pushdown_filters=false & pruning=false, got:\n{no_prune_text}"
        );
        assert!(
            !no_prune_text.contains("predicate="),
            "expected no pushed-down predicate on DataSourceExec when pushdown_filters=false & pruning=false, got:\n{no_prune_text}"
        );

        let ids = collect_i64_col(
            &ctx.sql("SELECT id FROM t WHERE id > 1 AND text LIKE '%needle%' ORDER BY id")
                .await?
                .collect()
                .await?,
            0,
        )?;
        assert_eq!(ids, vec![2, 3]);
        Ok(())
    }

    #[tokio::test]
    async fn pushdown_filters_false_with_pruning_prunes_rg_without_row_eval() -> DFResult<()> {
        use datafusion::common::ScalarValue;
        use datafusion::datasource::file_format::file_compression_type::FileCompressionType;
        use datafusion::datasource::listing::PartitionedFile;
        use datafusion::datasource::object_store::ObjectStoreUrl;
        use datafusion::datasource::physical_plan::{FileScanConfigBuilder, FileSource};
        use datafusion::datasource::source::DataSourceExec;
        use datafusion::datasource::table_schema::TableSchema;
        use datafusion::logical_expr::Operator;
        use datafusion::physical_expr::PhysicalExpr;
        use datafusion::physical_expr::expressions::{BinaryExpr, Column, Literal};
        use datafusion::physical_plan::collect;

        let dir = TempDir::new()?;
        let file_path = dir.path().join("prune_only.parquet");
        let batch = make_sample_batch(
            &[1, 2, 3, 4],
            &[40, 30, 20, 10],
            &["a", "b", "a", "b"],
            &[Some("a"), Some("b"), Some("c"), Some("d")],
        )?;
        let file_schema = batch.schema();
        write_parquet_file(&file_path, &[batch], 2)?;
        let ctx = SessionContext::new();
        let file_size = std::fs::metadata(&file_path)?.len();
        let file_str = file_path
            .to_str()
            .ok_or_else(|| DataFusionError::Internal("non-UTF-8 temp path".to_owned()))?;

        // `pushdown_filters=false, pruning=true` + `id = 2`: prunes RG 1 [3..4] without running
        // Stage 4 row-level evaluation inside RG 0 [1..2], emitting `[1, 2]`.
        let pred_rg0: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("id", 0)),
            Operator::Eq,
            Arc::new(Literal::new(ScalarValue::Int64(Some(2)))),
        ));
        let source_prune_only = ParkaySource::new(TableSchema::from(Arc::clone(&file_schema)))
            .with_options(ParkayOptions::new().with_pushdown_filters(false))
            .with_predicate(pred_rg0);
        assert!(source_prune_only.exact_filter().is_none());
        let config_prune_only = FileScanConfigBuilder::new(
            ObjectStoreUrl::local_filesystem(),
            Arc::new(source_prune_only),
        )
        .with_file(PartitionedFile::new(file_str, file_size))
        .with_file_compression_type(FileCompressionType::UNCOMPRESSED)
        .build();
        let prune_only_batches = collect(
            DataSourceExec::from_data_source(config_prune_only),
            ctx.task_ctx(),
        )
        .await?;
        assert_eq!(collect_i64_col(&prune_only_batches, 0)?, vec![1, 2]);

        // `pushdown_filters=false, pruning=false` + `id = 999`: bypasses both pruning and
        // row-level evaluation, emitting all 4 rows.
        let pred_miss: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("id", 0)),
            Operator::Eq,
            Arc::new(Literal::new(ScalarValue::Int64(Some(999)))),
        ));
        let source = ParkaySource::new(TableSchema::from(file_schema))
            .with_options(
                ParkayOptions::new()
                    .with_pushdown_filters(false)
                    .with_pruning(false),
            )
            .with_predicate(pred_miss);
        assert!(source.exact_filter().is_none());
        let config =
            FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), Arc::new(source))
                .with_file(PartitionedFile::new(file_str, file_size))
                .with_file_compression_type(FileCompressionType::UNCOMPRESSED)
                .build();
        let direct_batches =
            collect(DataSourceExec::from_data_source(config), ctx.task_ctx()).await?;
        assert_eq!(collect_i64_col(&direct_batches, 0)?, vec![1, 2, 3, 4]);
        Ok(())
    }

    #[tokio::test]
    async fn multi_file_schema_evolution_missing_columns() -> DFResult<()> {
        let dir = TempDir::new()?;
        let file_0 = dir.path().join("part-0.parquet");
        let file_1 = dir.path().join("part-1.parquet");

        let schema_0 = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
        let batch_0 = RecordBatch::try_new(schema_0, vec![Arc::new(Int64Array::from(vec![1, 3]))])?;

        let schema_1 = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int64, false),
        ]));
        let batch_1 = RecordBatch::try_new(
            schema_1,
            vec![
                Arc::new(Int64Array::from(vec![2, 4])),
                Arc::new(Int64Array::from(vec![20, 40])),
            ],
        )?;

        write_parquet_file(&file_0, &[batch_0], 2)?;
        write_parquet_file(&file_1, &[batch_1], 2)?;

        let ctx = SessionContext::new();
        let table = ParkayTable::try_from_path(&ctx.state(), dir.path()).await?;
        ctx.register_table("evolved", Arc::new(table))?;

        let all_batches = ctx
            .sql("SELECT a, b FROM evolved ORDER BY a")
            .await?
            .collect()
            .await?;
        let mut all_rows = Vec::new();
        for batch in &all_batches {
            let a = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .ok_or_else(|| DataFusionError::Internal("expected Int64Array".to_owned()))?;
            let b = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .ok_or_else(|| DataFusionError::Internal("expected Int64Array".to_owned()))?;
            for i in 0..batch.num_rows() {
                all_rows.push((a.value(i), (!b.is_null(i)).then(|| b.value(i))));
            }
        }
        assert_eq!(
            all_rows,
            vec![(1, None), (2, Some(20)), (3, None), (4, Some(40))]
        );

        let null_b_ids = collect_i64_col(
            &ctx.sql("SELECT a FROM evolved WHERE b IS NULL ORDER BY a")
                .await?
                .collect()
                .await?,
            0,
        )?;
        assert_eq!(null_b_ids, vec![1, 3]);

        let eq_b_ids = collect_i64_col(
            &ctx.sql("SELECT a FROM evolved WHERE b = 20 ORDER BY a")
                .await?
                .collect()
                .await?,
            0,
        )?;
        assert_eq!(eq_b_ids, vec![2]);

        // Selecting ONLY the missing column from part-0 exercises 0-column Parquet projection
        // plus synthesized NULL output.
        let only_b_batches = ctx
            .sql("SELECT b FROM evolved WHERE b IS NULL")
            .await?
            .collect()
            .await?;
        let null_b_count: usize = only_b_batches
            .iter()
            .map(|batch| {
                assert_eq!(batch.column(0).null_count(), batch.num_rows());
                batch.num_rows()
            })
            .sum();
        assert_eq!(null_b_count, 2);

        // TopK dynamic filter over the evolved column `b`.
        let topk_b = collect_i64_col(
            &ctx.sql("SELECT a FROM evolved ORDER BY b ASC NULLS LAST LIMIT 1")
                .await?
                .collect()
                .await?,
            0,
        )?;
        assert_eq!(topk_b, vec![2]);

        Ok(())
    }

    fn make_dict_mixed_batches() -> DFResult<(RecordBatch, RecordBatch)> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("c1", DataType::Utf8, false),
            Field::new("c2", DataType::Utf8, false),
        ]));
        let batch_0 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
                Arc::new(StringArray::from(vec!["red", "red", "blue", "blue"])),
                Arc::new(StringArray::from(vec!["val_a", "val_a", "val_b", "val_b"])),
            ],
        )?;
        let batch_1 = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![5, 6])),
                Arc::new(StringArray::from(vec!["green", "red"])),
                Arc::new(StringArray::from(vec!["val_c", "other"])),
            ],
        )?;
        Ok((batch_0, batch_1))
    }

    #[tokio::test]
    async fn multi_file_preserve_dictionary_mixed_dict_and_plain() -> DFResult<()> {
        use parquet::schema::types::ColumnPath;

        // Case 1: part-0 all dictionary-encoded, part-1 all PLAIN-encoded.
        let dir_all = TempDir::new()?;
        let (batch_0, batch_1) = make_dict_mixed_batches()?;

        let dict_props = WriterProperties::builder()
            .set_dictionary_enabled(true)
            .build();
        let plain_props = WriterProperties::builder()
            .set_dictionary_enabled(false)
            .build();
        write_parquet_file_with_props(
            &dir_all.path().join("part-0.parquet"),
            std::slice::from_ref(&batch_0),
            dict_props,
        )?;
        write_parquet_file_with_props(
            &dir_all.path().join("part-1.parquet"),
            std::slice::from_ref(&batch_1),
            plain_props,
        )?;

        let ctx_all = SessionContext::new();
        let opts = ParkayOptions::new().with_preserve_dictionary(true);
        let table_all =
            ParkayTable::try_from_path_with_options(&ctx_all.state(), dir_all.path(), opts.clone())
                .await?;
        ctx_all.register_table("mixed_all", Arc::new(table_all))?;

        let all_batches = ctx_all
            .sql("SELECT id, c1, c2 FROM mixed_all ORDER BY id")
            .await?
            .collect()
            .await?;
        assert_eq!(collect_i64_col(&all_batches, 0)?, vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(
            all_batches[0].schema().field(1).data_type(),
            &DataType::Utf8View
        );
        assert_eq!(
            all_batches[0].schema().field(2).data_type(),
            &DataType::Utf8View
        );

        // Case 2: c1 is dictionary-encoded in BOTH files, while c2 is dictionary in part-0
        // and PLAIN in part-1. c1 stays Dictionary and c2 unifies to Utf8 with per-column cast.
        let dir_mixed = TempDir::new()?;
        let part0_mixed_props = WriterProperties::builder()
            .set_dictionary_enabled(true)
            .set_column_dictionary_enabled(ColumnPath::from("id"), false)
            .build();
        let partial_plain_props = WriterProperties::builder()
            .set_dictionary_enabled(true)
            .set_column_dictionary_enabled(ColumnPath::from("id"), false)
            .set_column_dictionary_enabled(ColumnPath::from("c2"), false)
            .build();
        write_parquet_file_with_props(
            &dir_mixed.path().join("part-0.parquet"),
            &[batch_0],
            part0_mixed_props,
        )?;
        write_parquet_file_with_props(
            &dir_mixed.path().join("part-1.parquet"),
            &[batch_1],
            partial_plain_props,
        )?;

        let ctx_mixed = SessionContext::new();
        let table_mixed =
            ParkayTable::try_from_path_with_options(&ctx_mixed.state(), dir_mixed.path(), opts)
                .await?;
        ctx_mixed.register_table("mixed_col", Arc::new(table_mixed))?;

        let filtered_batches = ctx_mixed
            .sql("SELECT id, c1, c2 FROM mixed_col WHERE c2 ILIKE 'VAL_%' ORDER BY id")
            .await?
            .collect()
            .await?;
        assert_eq!(collect_i64_col(&filtered_batches, 0)?, vec![1, 2, 3, 4, 5]);
        assert!(
            matches!(
                filtered_batches[0].schema().field(1).data_type(),
                DataType::Dictionary(_, _)
            ),
            "expected c1 to remain Dictionary, got {:?}",
            filtered_batches[0].schema().field(1).data_type()
        );
        assert_eq!(
            filtered_batches[0].schema().field(2).data_type(),
            &DataType::Utf8View
        );

        Ok(())
    }

    fn make_comprehensive_float_batch() -> DFResult<RecordBatch> {
        use arrow_array::Float16Array;
        use arrow_array::types::{ArrowPrimitiveType, Float16Type};

        type F16 = <Float16Type as ArrowPrimitiveType>::Native;

        let neg_nan_64 = f64::from_bits(f64::NAN.to_bits() | (1_u64 << 63));
        let pos_nan_64 = f64::from_bits(f64::NAN.to_bits() & !(1_u64 << 63));
        let payload_nan_64 = f64::from_bits(0x7ff8_0000_0000_0001);
        let neg_nan_32 = f32::from_bits(f32::NAN.to_bits() | (1_u32 << 31));
        let pos_nan_32 = f32::from_bits(f32::NAN.to_bits() & !(1_u32 << 31));
        let payload_nan_32 = f32::from_bits(0x7fc0_0001);

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("f64", DataType::Float64, true),
            Field::new("f32", DataType::Float32, true),
            Field::new("f16", DataType::Float16, true),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![
                    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
                ])),
                Arc::new(Float64Array::from(vec![
                    Some(-2.0),
                    Some(-0.0),
                    Some(pos_nan_64),
                    Some(0.0),
                    Some(1.0),
                    Some(2.5),
                    Some(neg_nan_64),
                    Some(f64::NEG_INFINITY),
                    Some(f64::INFINITY),
                    Some(payload_nan_64),
                    None,
                    Some(-0.5),
                ])),
                Arc::new(Float32Array::from(vec![
                    Some(-2.0),
                    Some(-0.0),
                    Some(pos_nan_32),
                    Some(0.0),
                    Some(1.0),
                    Some(2.5),
                    Some(neg_nan_32),
                    Some(f32::NEG_INFINITY),
                    Some(f32::INFINITY),
                    Some(payload_nan_32),
                    None,
                    Some(-0.5),
                ])),
                Arc::new(Float16Array::from(vec![
                    Some(F16::from_f32(-2.0)),
                    Some(F16::from_bits(0x8000)),
                    Some(F16::from_bits(0x7E00)),
                    Some(F16::from_bits(0x0000)),
                    Some(F16::from_f32(1.0)),
                    Some(F16::from_f32(2.5)),
                    Some(F16::from_bits(0xFE00)),
                    Some(F16::from_bits(0xFC00)),
                    Some(F16::from_bits(0x7C00)),
                    Some(F16::from_bits(0x7E01)),
                    None,
                    Some(F16::from_f32(-0.5)),
                ])),
            ],
        )
        .map_err(DataFusionError::from)
    }

    fn collect_f16_bits(batches: &[RecordBatch]) -> DFResult<Vec<(i64, Option<u16>)>> {
        use arrow_array::Float16Array;

        let mut out = Vec::new();
        for batch in batches {
            let ids = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .ok_or_else(|| DataFusionError::Internal("expected Int64Array".to_owned()))?;
            let fs = batch
                .column(1)
                .as_any()
                .downcast_ref::<Float16Array>()
                .ok_or_else(|| DataFusionError::Internal("expected Float16Array".to_owned()))?;
            for row in 0..batch.num_rows() {
                let bits = (!fs.is_null(row)).then(|| fs.value(row).to_bits());
                out.push((ids.value(row), bits));
            }
        }
        Ok(out)
    }

    async fn assert_float_queries_match_native(
        ctx: &SessionContext,
        file_name: &str,
    ) -> DFResult<()> {
        let f64_queries = [
            "SELECT id, f64 FROM {t} WHERE f64 = 0.0 ORDER BY id",
            "SELECT id, f64 FROM {t} WHERE f64 = -0.0 ORDER BY id",
            "SELECT id, f64 FROM {t} WHERE f64 != 0.0 ORDER BY id",
            "SELECT id, f64 FROM {t} WHERE f64 < 0.0 ORDER BY id",
            "SELECT id, f64 FROM {t} WHERE f64 <= -0.0 ORDER BY id",
            "SELECT id, f64 FROM {t} WHERE f64 > -0.0 ORDER BY id",
            "SELECT id, f64 FROM {t} WHERE f64 >= 0.0 ORDER BY id",
            "SELECT id, f64 FROM {t} WHERE f64 = CAST('NaN' AS DOUBLE) ORDER BY id",
            "SELECT id, f64 FROM {t} WHERE f64 != CAST('NaN' AS DOUBLE) ORDER BY id",
            "SELECT id, f64 FROM {t} WHERE f64 < CAST('NaN' AS DOUBLE) ORDER BY id",
            "SELECT id, f64 FROM {t} WHERE f64 > 1.0 ORDER BY id",
            "SELECT id, f64 FROM {t} WHERE f64 BETWEEN -0.0 AND 1.0 ORDER BY id",
            "SELECT id, f64 FROM {t} WHERE f64 IN (-0.0, 1.0) ORDER BY id",
            "SELECT id, f64 FROM {t} WHERE f64 IN (0.0, CAST('NaN' AS DOUBLE)) ORDER BY id",
        ];
        for tmpl in f64_queries {
            let p = collect_f64_bits(
                &ctx.sql(&tmpl.replace("{t}", "parkay_t"))
                    .await?
                    .collect()
                    .await?,
            )?;
            let n = collect_f64_bits(
                &ctx.sql(&tmpl.replace("{t}", "native_t"))
                    .await?
                    .collect()
                    .await?,
            )?;
            assert_eq!(p, n, "{file_name} f64 mismatch for: {tmpl}");

            let eager_tmpl = tmpl.replace("SELECT id, f64", "SELECT id");
            let pe = collect_i64_col(
                &ctx.sql(&eager_tmpl.replace("{t}", "parkay_t"))
                    .await?
                    .collect()
                    .await?,
                0,
            )?;
            let ne = collect_i64_col(
                &ctx.sql(&eager_tmpl.replace("{t}", "native_t"))
                    .await?
                    .collect()
                    .await?,
                0,
            )?;
            assert_eq!(pe, ne, "{file_name} eager f64 mismatch for: {eager_tmpl}");
        }

        let f32_queries = [
            "SELECT id, f32 FROM {t} WHERE f32 = CAST(0.0 AS FLOAT) ORDER BY id",
            "SELECT id, f32 FROM {t} WHERE f32 != CAST(-0.0 AS FLOAT) ORDER BY id",
            "SELECT id, f32 FROM {t} WHERE f32 = CAST('NaN' AS FLOAT) ORDER BY id",
            "SELECT id, f32 FROM {t} WHERE f32 > CAST(1.0 AS FLOAT) ORDER BY id",
            "SELECT id, f32 FROM {t} WHERE f32 BETWEEN CAST(-0.0 AS FLOAT) AND CAST(1.0 AS FLOAT) ORDER BY id",
            "SELECT id, f32 FROM {t} WHERE f32 IN (CAST(-0.0 AS FLOAT), CAST(1.0 AS FLOAT)) ORDER BY id",
        ];
        for tmpl in f32_queries {
            let p = collect_f32_bits(
                &ctx.sql(&tmpl.replace("{t}", "parkay_t"))
                    .await?
                    .collect()
                    .await?,
            )?;
            let n = collect_f32_bits(
                &ctx.sql(&tmpl.replace("{t}", "native_t"))
                    .await?
                    .collect()
                    .await?,
            )?;
            assert_eq!(p, n, "{file_name} f32 mismatch for: {tmpl}");
        }

        let f16_queries = [
            "SELECT id, f16 FROM {t} WHERE f16 = arrow_cast(0.0, 'Float16') ORDER BY id",
            "SELECT id, f16 FROM {t} WHERE f16 = arrow_cast(-0.0, 'Float16') ORDER BY id",
            "SELECT id, f16 FROM {t} WHERE f16 != arrow_cast(0.0, 'Float16') ORDER BY id",
            "SELECT id, f16 FROM {t} WHERE f16 < arrow_cast(0.0, 'Float16') ORDER BY id",
            "SELECT id, f16 FROM {t} WHERE f16 <= arrow_cast(-0.0, 'Float16') ORDER BY id",
            "SELECT id, f16 FROM {t} WHERE f16 > arrow_cast(1.0, 'Float16') ORDER BY id",
            "SELECT id, f16 FROM {t} WHERE f16 = arrow_cast(CAST('NaN' AS FLOAT), 'Float16') ORDER BY id",
            "SELECT id, f16 FROM {t} WHERE f16 BETWEEN arrow_cast(-0.0, 'Float16') AND arrow_cast(1.0, 'Float16') ORDER BY id",
            "SELECT id, f16 FROM {t} WHERE f16 IN (arrow_cast(-0.0, 'Float16'), arrow_cast(1.0, 'Float16')) ORDER BY id",
        ];
        for tmpl in f16_queries {
            let p = collect_f16_bits(
                &ctx.sql(&tmpl.replace("{t}", "parkay_t"))
                    .await?
                    .collect()
                    .await?,
            )?;
            let n = collect_f16_bits(
                &ctx.sql(&tmpl.replace("{t}", "native_t"))
                    .await?
                    .collect()
                    .await?,
            )?;
            assert_eq!(p, n, "{file_name} f16 mismatch for: {tmpl}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn float_exact_pushdown_encodings_f64_f32_f16_match_native() -> DFResult<()> {
        use parquet::basic::Encoding;
        use parquet::schema::types::ColumnPath;

        let dir = TempDir::new()?;
        let batch = make_comprehensive_float_batch()?;
        let configs = [
            (
                "plain.parquet",
                WriterProperties::builder()
                    .set_max_row_group_row_count(Some(3))
                    .set_dictionary_enabled(false)
                    .set_encoding(Encoding::PLAIN)
                    .set_statistics_enabled(EnabledStatistics::Page)
                    .build(),
            ),
            (
                "bss.parquet",
                WriterProperties::builder()
                    .set_max_row_group_row_count(Some(3))
                    .set_dictionary_enabled(false)
                    .set_column_encoding(ColumnPath::from("f64"), Encoding::BYTE_STREAM_SPLIT)
                    .set_column_encoding(ColumnPath::from("f32"), Encoding::BYTE_STREAM_SPLIT)
                    .set_statistics_enabled(EnabledStatistics::Page)
                    .build(),
            ),
            (
                "dict.parquet",
                WriterProperties::builder()
                    .set_max_row_group_row_count(Some(3))
                    .set_dictionary_enabled(true)
                    .set_statistics_enabled(EnabledStatistics::Page)
                    .build(),
            ),
        ];

        for (file_name, props) in configs {
            let path = dir.path().join(file_name);
            write_parquet_file_with_props(&path, std::slice::from_ref(&batch), props)?;

            let ctx = SessionContext::new();
            let table = ParkayTable::try_from_path(&ctx.state(), &path).await?;
            ctx.register_table("parkay_t", Arc::new(table))?;
            ctx.register_batch("native_t", batch.clone())?;
            assert_float_queries_match_native(&ctx, file_name).await?;
        }

        Ok(())
    }

    struct CountingBytes {
        inner: bytes::Bytes,
        read: Arc<std::sync::atomic::AtomicU64>,
    }

    impl parkay_arrow::ChunkReader for CountingBytes {
        fn len(&self) -> u64 {
            self.inner.len() as u64
        }

        fn get_bytes(
            &self,
            range: std::ops::Range<u64>,
        ) -> Result<bytes::Bytes, parkay_arrow::ArrowError> {
            self.read.fetch_add(
                range.end - range.start,
                std::sync::atomic::Ordering::Relaxed,
            );
            self.inner.get_bytes(range)
        }
    }

    #[tokio::test]
    async fn float_pushdown_eliminates_filter_exec_and_prunes_row_groups() -> DFResult<()> {
        let dir = TempDir::new()?;
        let path = dir.path().join("float_rg_prune.parquet");

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("f", DataType::Float64, false),
            Field::new("payload", DataType::Utf8, false),
        ]));
        let mut batches = Vec::new();
        for rg in 0..4_i32 {
            let ids_i32: Vec<i32> = (rg * 100..(rg + 1) * 100).collect();
            let ids: Vec<i64> = ids_i32.iter().map(|&i| i64::from(i)).collect();
            let fs: Vec<f64> = ids_i32.iter().map(|&i| f64::from(i)).collect();
            let payloads: Vec<String> = ids
                .iter()
                .map(|i| format!("payload-record-{i:06}-padding-xxxxxxxxxxxx"))
                .collect();
            batches.push(RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ids)),
                    Arc::new(Float64Array::from(fs)),
                    Arc::new(StringArray::from(payloads)),
                ],
            )?);
        }
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(100))
            .set_statistics_enabled(EnabledStatistics::Page)
            .build();
        write_parquet_file_with_props(&path, &batches, props)?;

        let ctx = SessionContext::new();
        let table = ParkayTable::try_from_path(&ctx.state(), &path).await?;
        ctx.register_table("parkay_rg", Arc::new(table))?;

        // Verify EXPLAIN eliminates FilterExec (exact pushdown into ParkaySource).
        for sql in [
            "EXPLAIN SELECT id FROM parkay_rg WHERE f >= 250.0 AND f < 260.0",
            "EXPLAIN SELECT id FROM parkay_rg WHERE f = 0.0",
            "EXPLAIN SELECT id FROM parkay_rg WHERE f IN (-0.0, 250.0)",
        ] {
            let plan_batches = ctx.sql(sql).await?.collect().await?;
            let plan_text: String = plan_batches
                .iter()
                .flat_map(|b| {
                    let col = b.column(1).as_any().downcast_ref::<StringArray>().unwrap();
                    (0..col.len())
                        .map(|i| col.value(i).to_owned())
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
                .join("\n");
            assert!(
                !plan_text.contains("FilterExec"),
                "expected exact pushdown without FilterExec for `{sql}`, got:\n{plan_text}"
            );
        }

        let rows = collect_i64_col(
            &ctx.sql("SELECT id FROM parkay_rg WHERE f >= 250.0 AND f < 260.0 ORDER BY id")
                .await?
                .collect()
                .await?,
            0,
        )?;
        assert_eq!(rows, (250..260).collect::<Vec<i64>>());

        // Verify NaN-free float row-group pruning skips 3 of 4 row groups with minimal I/O.
        let raw = bytes::Bytes::from(std::fs::read(&path)?);
        let total_len = raw.len() as u64;
        let bytes_read = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let filter = parkay_arrow::RowFilter::single(
            parkay_arrow::ColumnFilter::gt_eq("f", 250.0_f64)
                .with_float_order(parkay_arrow::FloatOrder::Total),
        )
        .and(
            parkay_arrow::ColumnFilter::lt("f", 260.0_f64)
                .with_float_order(parkay_arrow::FloatOrder::Total),
        );
        let reader = parkay_arrow::ParquetRecordBatchReaderBuilder::try_new(CountingBytes {
            inner: raw,
            read: Arc::clone(&bytes_read),
        })
        .unwrap()
        .with_filter(&filter)
        .unwrap();
        let after_open = bytes_read.load(std::sync::atomic::Ordering::Relaxed);
        let out: Vec<RecordBatch> = reader.build().unwrap().collect::<Result<_, _>>().unwrap();
        let data_bytes = bytes_read.load(std::sync::atomic::Ordering::Relaxed) - after_open;
        assert_eq!(collect_i64_col(&out, 0)?, (250..260).collect::<Vec<i64>>());
        assert!(
            data_bytes < total_len / 2,
            "expected <50% of file read due to FloatOrder::Total RG pruning, got {data_bytes} / {total_len}"
        );

        Ok(())
    }

    fn write_stats_fixture(
        path: &Path,
        long_a: &str,
        long_z: &str,
    ) -> Result<(), Box<dyn std::error::Error>> {
        use arrow_array::Int32Array;
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("opt_val", DataType::Int32, true),
            Field::new("long_str", DataType::Utf8, true),
        ]));
        let batch1 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![10, 20, 30])),
                Arc::new(Int32Array::from(vec![Some(100), None, Some(300)])),
                Arc::new(StringArray::from(vec![Some(long_a), None, Some("mid")])),
            ],
        )?;
        let batch2 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![5, 40, 25])),
                Arc::new(Int32Array::from(vec![None, None, None])),
                Arc::new(StringArray::from(vec![
                    Some("beta"),
                    Some(long_z),
                    Some("gamma"),
                ])),
            ],
        )?;
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(3))
            .build();
        let mut writer = ArrowWriter::try_new(File::create(path)?, schema, Some(props))?;
        writer.write(&batch1)?;
        writer.write(&batch2)?;
        writer.close()?;
        Ok(())
    }

    #[tokio::test]
    async fn column_statistics_enable_aggregate_statistics_and_handle_truncation()
    -> Result<(), Box<dyn std::error::Error>> {
        use arrow_array::Int32Array;
        let dir = TempDir::new()?;
        let path = dir.path().join("stats.parquet");
        let long_a = format!("aaa_{}_end_1", "x".repeat(80));
        let long_z = format!("zzz_{}_end_2", "y".repeat(80));
        write_stats_fixture(&path, &long_a, &long_z)?;

        let ctx = SessionContext::new();
        ctx.register_table(
            "stats_tbl",
            Arc::new(ParkayTable::try_from_path(&ctx.state(), &path).await?),
        )?;

        let agg_sql = "SELECT MIN(id), MAX(id), MIN(opt_val), MAX(opt_val), COUNT(opt_val), COUNT(*) FROM stats_tbl";
        let plan_batches = ctx
            .sql(&format!("EXPLAIN {agg_sql}"))
            .await?
            .collect()
            .await?;
        let has_scan = plan_batches.iter().any(|b| {
            let col = b.column(1).as_any().downcast_ref::<StringArray>().unwrap();
            (0..col.len()).any(|i| col.value(i).contains("DataSourceExec"))
        });
        assert!(
            !has_scan,
            "expected AggregateStatistics to eliminate DataSourceExec"
        );

        let rows = ctx.sql(agg_sql).await?.collect().await?;
        let b = &rows[0];
        let i64_at = |c: usize| {
            b.column(c)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .value(0)
        };
        let i32_at = |c: usize| {
            b.column(c)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .value(0)
        };
        assert_eq!(
            (
                i64_at(0),
                i64_at(1),
                i32_at(2),
                i32_at(3),
                i64_at(4),
                i64_at(5)
            ),
            (5, 40, 100, 300, 2, 6)
        );

        // Truncated string bounds must NOT be treated as Exact, so MIN/MAX return full strings.
        let str_rows = ctx
            .sql("SELECT MIN(long_str), MAX(long_str) FROM stats_tbl")
            .await?
            .collect()
            .await?;
        let sb = &str_rows[0];
        let str_at = |c: usize| {
            sb.column(c)
                .as_any()
                .downcast_ref::<StringViewArray>()
                .unwrap()
                .value(0)
        };
        assert_eq!((str_at(0), str_at(1)), (long_a.as_str(), long_z.as_str()));

        Ok(())
    }

    #[tokio::test]
    async fn limit_pushdown_sort_pushdown_and_large_in_list()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let path = dir.path().join("ordered.parquet");

        let schema = Arc::new(Schema::new(vec![
            Field::new("ts", DataType::Int64, false),
            Field::new("body", DataType::Utf8, false),
            Field::new("payload", DataType::Int64, false),
        ]));

        // 8 row groups of 1,000 rows each, ascending in `ts`.
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(1_000))
            .build();
        let file = File::create(&path)?;
        let mut writer = ArrowWriter::try_new(file, Arc::clone(&schema), Some(props))?;
        for rg in 0..8_i64 {
            let base = rg * 1_000;
            let ts: Vec<i64> = (base..base + 1_000).collect();
            let body: Vec<String> = (base..base + 1_000)
                .map(|i| {
                    if i % 5 == 0 {
                        format!("row-{i}-https://example.com/google/hit")
                    } else {
                        format!("row-{i}-plain-text")
                    }
                })
                .collect();
            let payload: Vec<i64> = ts.iter().map(|&v| v * 10).collect();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ts)),
                    Arc::new(StringArray::from(body)),
                    Arc::new(Int64Array::from(payload)),
                ],
            )?;
            writer.write(&batch)?;
        }
        writer.close()?;

        let ctx = SessionContext::new();
        let table = ParkayTable::try_from_path(&ctx.state(), &path).await?;
        ctx.register_table("ordered", Arc::new(table))?;

        // 1. Selective LIKE + LIMIT returns exact count.
        let limited = ctx
            .sql("SELECT ts, body, payload FROM ordered WHERE body LIKE '%google%' LIMIT 25")
            .await?
            .collect()
            .await?;
        let limited_rows: usize = limited.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(limited_rows, 25);

        // 2. ORDER BY ts DESC LIMIT 10 with LIKE filter exercises sort pushdown + TopK.
        let topk_desc = ctx
            .sql("SELECT ts FROM ordered WHERE body LIKE '%google%' ORDER BY ts DESC LIMIT 10")
            .await?
            .collect()
            .await?;
        let topk_vals = collect_i64_col(&topk_desc, 0)?;
        let expected_desc: Vec<i64> = (0..10).map(|k| 7_995 - k * 5).collect();
        assert_eq!(topk_vals, expected_desc);

        // 3. Large IN list (>8 elements) exercises range + blocked bloom filter path.
        let targets: Vec<i64> = (0..40).map(|k| k * 197).collect();
        let in_clause = targets
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let in_batches = ctx
            .sql(&format!(
                "SELECT ts FROM ordered WHERE ts IN ({in_clause}) ORDER BY ts"
            ))
            .await?
            .collect()
            .await?;
        assert_eq!(collect_i64_col(&in_batches, 0)?, targets);

        Ok(())
    }

    #[tokio::test]
    async fn dictionary_stats_flba_decimal_and_string_udf_pushdown()
    -> Result<(), Box<dyn std::error::Error>> {
        use arrow_array::Decimal128Array;

        let dir = TempDir::new()?;
        let path = dir.path().join("dict_dec.parquet");
        let schema = Arc::new(Schema::new(vec![
            Field::new("tag", DataType::Utf8, false),
            Field::new("price", DataType::Decimal128(15, 2), false),
            Field::new("url", DataType::Utf8, false),
        ]));

        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringArray::from(vec!["alpha", "beta", "alpha", "gamma"])),
                Arc::new(
                    Decimal128Array::from(vec![100_i128, 1550, 2500, 500])
                        .with_precision_and_scale(15, 2)?,
                ),
                Arc::new(StringArray::from(vec![
                    "https://example.com/a",
                    "http://test.org/google/b",
                    "https://example.com/google/c.parquet",
                    "ftp://other.net/d",
                ])),
            ],
        )?;
        let mut writer = ArrowWriter::try_new(File::create(&path)?, schema, None)?;
        writer.write(&batch)?;
        writer.close()?;

        let ctx = SessionContext::new();
        let options = ParkayOptions::new().with_preserve_dictionary(true);
        let table = ParkayTable::try_from_path_with_options(&ctx.state(), &path, options).await?;
        ctx.register_table("dict_dec", Arc::new(table))?;

        // Dictionary-typed column stats must match Dictionary schema without ArrowError.
        let dict_agg = ctx
            .sql("SELECT MIN(tag), MAX(tag) FROM dict_dec")
            .await?
            .collect()
            .await?;
        assert_eq!(dict_agg[0].num_rows(), 1);

        // FLBA Decimal128 + string UDF pushdown (`starts_with`, `contains`, `ends_with`).
        let dec_rows = ctx
            .sql("SELECT url FROM dict_dec WHERE price >= 15.50 AND starts_with(url, 'https://') AND contains(url, 'google') AND ends_with(url, '.parquet')")
            .await?
            .collect()
            .await?;
        let total: usize = dec_rows.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total, 1);

        // Empty build-side join exercises `lit(false)` dynamic filter short-circuit.
        let empty_join = ctx
            .sql("SELECT a.url FROM dict_dec a JOIN dict_dec b ON a.tag = b.tag WHERE b.price > 9999.00")
            .await?
            .collect()
            .await?;
        let empty_total: usize = empty_join.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(empty_total, 0);

        Ok(())
    }

    #[tokio::test]
    async fn parkay_format_factory_create_external_table_with_options() -> DFResult<()> {
        use datafusion::datasource::provider::DefaultTableFactory;
        use datafusion::execution::session_state::SessionStateBuilder;

        let dir = TempDir::new()?;
        let file_path = dir.path().join("factory.parquet");
        let batch = make_sample_batch(
            &[10, 20, 30],
            &[1, 2, 3],
            &["east", "west", "east"],
            &[Some("alpha"), Some("beta"), Some("gamma")],
        )?;
        write_parquet_file(&file_path, &[batch], 2)?;

        let mut state = SessionStateBuilder::new().with_default_features().build();
        state.register_file_format(Arc::new(ParkayFormatFactory::new()), true)?;
        state
            .table_factories_mut()
            .insert("PARQUET".to_owned(), Arc::new(DefaultTableFactory::new()));
        let ctx = SessionContext::new_with_state(state);

        let loc = file_path
            .to_str()
            .ok_or_else(|| DataFusionError::Internal("non-UTF-8 path".to_owned()))?;

        // Default factory inherits `schema_force_view_types = true` (Utf8View).
        ctx.sql(&format!(
            "CREATE EXTERNAL TABLE ext_default STORED AS PARQUET LOCATION '{loc}'"
        ))
        .await?;
        let default_batches = ctx
            .sql("SELECT id, category FROM ext_default WHERE category = 'east' ORDER BY id")
            .await?
            .collect()
            .await?;
        assert_eq!(
            default_batches[0].schema().field(1).data_type(),
            &DataType::Utf8View
        );
        assert_eq!(collect_i64_col(&default_batches, 0)?, vec![10, 30]);

        // Override `schema_force_view_types = false` via SQL OPTIONS.
        ctx.sql(&format!(
            "CREATE EXTERNAL TABLE ext_utf8 STORED AS PARQUET LOCATION '{loc}' \
             OPTIONS ('format.schema_force_view_types' 'false', 'format.pushdown_filters' 'true')"
        ))
        .await?;
        let utf8_batches = ctx
            .sql("SELECT id, category FROM ext_utf8 ORDER BY id")
            .await?
            .collect()
            .await?;
        assert_eq!(
            utf8_batches[0].schema().field(1).data_type(),
            &DataType::Utf8
        );
        assert_eq!(collect_i64_col(&utf8_batches, 0)?, vec![10, 20, 30]);

        Ok(())
    }

    #[tokio::test]
    async fn skip_metadata_resolves_conflicts_and_preserves_extensions() -> DFResult<()> {
        use arrow_array::FixedSizeBinaryArray;
        use arrow_schema::extension::EXTENSION_TYPE_NAME_KEY;
        use datafusion::datasource::TableProvider;

        let dir = TempDir::new()?;
        let file_a = dir.path().join("meta-a.parquet");
        let file_b = dir.path().join("meta-b.parquet");

        let make_batch = |tag: &str, id: i64| -> DFResult<RecordBatch> {
            let mut field_meta = HashMap::new();
            field_meta.insert("custom_key".to_owned(), tag.to_owned());
            field_meta.insert(EXTENSION_TYPE_NAME_KEY.to_owned(), "arrow.uuid".to_owned());
            let mut schema_meta = HashMap::new();
            schema_meta.insert("writer_tag".to_owned(), tag.to_owned());

            let schema = Arc::new(Schema::new_with_metadata(
                vec![
                    Field::new("id", DataType::Int64, false),
                    Field::new("uid", DataType::FixedSizeBinary(16), false)
                        .with_metadata(field_meta),
                ],
                schema_meta,
            ));
            let uid = FixedSizeBinaryArray::try_from_iter(std::iter::once([1_u8; 16]))?;
            Ok(RecordBatch::try_new(
                schema,
                vec![Arc::new(Int64Array::from(vec![id])), Arc::new(uid)],
            )?)
        };

        write_parquet_file(&file_a, &[make_batch("v1", 1)?], 2)?;
        write_parquet_file(&file_b, &[make_batch("v2", 2)?], 2)?;

        let ctx = SessionContext::new();
        // Default `skip_metadata = true` strips conflicting custom metadata while keeping
        // `ARROW:extension:name` intact.
        let table = ParkayTable::try_from_path(&ctx.state(), dir.path()).await?;
        let table_schema = table.schema();
        let uid_field = table_schema.field_with_name("uid")?;
        assert_eq!(
            uid_field.metadata().get(EXTENSION_TYPE_NAME_KEY),
            Some(&"arrow.uuid".to_owned())
        );
        assert!(!uid_field.metadata().contains_key("custom_key"));
        assert!(!table_schema.metadata().contains_key("writer_tag"));

        ctx.register_table("ext_meta", Arc::new(table))?;
        let batches = ctx
            .sql("SELECT id FROM ext_meta ORDER BY id")
            .await?
            .collect()
            .await?;
        assert_eq!(collect_i64_col(&batches, 0)?, vec![1, 2]);

        // With `skip_metadata = false`, conflicting schema metadata fails merge cleanly.
        let strict_opts = ParkayOptions::new().with_skip_metadata(false);
        let strict_res =
            ParkayTable::try_from_path_with_options(&ctx.state(), dir.path(), strict_opts).await;
        assert!(
            strict_res.is_err(),
            "expected conflicting metadata error when skip_metadata=false"
        );

        Ok(())
    }

    #[tokio::test]
    async fn multi_file_nested_struct_schema_evolution_marks_missing_subfields_nullable()
    -> DFResult<()> {
        use arrow_array::StructArray;
        use arrow_schema::Fields;
        use datafusion::datasource::TableProvider;

        let dir = TempDir::new()?;
        let file_a = dir.path().join("a.parquet");
        let file_b = dir.path().join("b.parquet");

        let fields_a = Fields::from(vec![
            Field::new("x", DataType::Int64, false),
            Field::new("only_a", DataType::Int64, false),
        ]);
        let schema_a = Arc::new(Schema::new(vec![Field::new(
            "s",
            DataType::Struct(fields_a.clone()),
            false,
        )]));
        let struct_a = StructArray::try_new(
            fields_a,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(Int64Array::from(vec![10, 20])),
            ],
            None,
        )?;
        let batch_a = RecordBatch::try_new(schema_a, vec![Arc::new(struct_a)])?;

        let fields_b = Fields::from(vec![
            Field::new("x", DataType::Int64, false),
            Field::new("only_b", DataType::Int64, false),
        ]);
        let schema_b = Arc::new(Schema::new(vec![Field::new(
            "s",
            DataType::Struct(fields_b.clone()),
            false,
        )]));
        let struct_b = StructArray::try_new(
            fields_b,
            vec![
                Arc::new(Int64Array::from(vec![3, 4])),
                Arc::new(Int64Array::from(vec![30, 40])),
            ],
            None,
        )?;
        let batch_b = RecordBatch::try_new(schema_b, vec![Arc::new(struct_b)])?;

        write_parquet_file(&file_a, &[batch_a], 2)?;
        write_parquet_file(&file_b, &[batch_b], 2)?;

        let ctx = SessionContext::new();
        let table = ParkayTable::try_from_path(&ctx.state(), dir.path()).await?;
        let table_schema = table.schema();
        let DataType::Struct(merged_fields) = table_schema.field_with_name("s")?.data_type() else {
            return Err(DataFusionError::Internal(
                "expected struct field s".to_owned(),
            ));
        };
        assert!(!merged_fields.find("x").unwrap().1.is_nullable());
        assert!(merged_fields.find("only_a").unwrap().1.is_nullable());
        assert!(merged_fields.find("only_b").unwrap().1.is_nullable());

        // End-to-end scan across both evolved struct files must synthesize NULL for each
        // file's absent subfield via DefaultPhysicalExprAdapter + nested struct casting.
        ctx.register_table("nested_evolved", Arc::new(table))?;
        let batches = ctx
            .sql(
                "SELECT s['x'] AS x, s['only_a'] AS a, s['only_b'] AS b \
                 FROM nested_evolved ORDER BY s['x']",
            )
            .await?
            .collect()
            .await?;
        let mut rows = Vec::new();
        for b in &batches {
            let xs = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
            let as_ = b.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
            let bs = b.column(2).as_any().downcast_ref::<Int64Array>().unwrap();
            for i in 0..b.num_rows() {
                rows.push((
                    xs.value(i),
                    as_.is_valid(i).then(|| as_.value(i)),
                    bs.is_valid(i).then(|| bs.value(i)),
                ));
            }
        }
        assert_eq!(
            rows,
            vec![
                (1, Some(10), None),
                (2, Some(20), None),
                (3, None, Some(30)),
                (4, None, Some(40)),
            ]
        );

        Ok(())
    }

    #[tokio::test]
    async fn morselizer_handles_hive_partitions_and_input_file_name() -> DFResult<()> {
        use datafusion::datasource::listing::{
            ListingOptions, ListingTable, ListingTableConfig, ListingTableUrl,
        };
        use parkay_datafusion::ParkayFormat;

        let dir = TempDir::new()?;
        let us_dir = dir.path().join("region=us");
        let eu_dir = dir.path().join("region=eu");
        std::fs::create_dir_all(&us_dir)?;
        std::fs::create_dir_all(&eu_dir)?;

        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let b_us = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(vec![1, 2]))],
        )?;
        let b_eu = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(vec![3, 4]))],
        )?;
        write_parquet_file(&us_dir.join("part-0.parquet"), &[b_us], 2)?;
        write_parquet_file(&eu_dir.join("part-1.parquet"), &[b_eu], 2)?;

        let ctx = SessionContext::new();
        let table_url = ListingTableUrl::parse(
            dir.path()
                .to_str()
                .ok_or_else(|| DataFusionError::Internal("non-UTF-8 path".to_owned()))?,
        )?;
        let listing_options = ListingOptions::new(Arc::new(ParkayFormat::new()))
            .with_file_extension(".parquet")
            .with_table_partition_cols(vec![("region".to_owned(), DataType::Utf8)]);
        let config = ListingTableConfig::new(table_url)
            .with_listing_options(listing_options)
            .infer_schema(&ctx.state())
            .await?;
        let table = ListingTable::try_new(config)?;
        ctx.register_table("partitioned", Arc::new(table))?;

        let batches = ctx
            .sql("SELECT id, region FROM partitioned WHERE region = 'us' ORDER BY id")
            .await?
            .collect()
            .await?;
        assert_eq!(collect_i64_col(&batches, 0)?, vec![1, 2]);
        let regions: Vec<&str> = batches
            .iter()
            .flat_map(|b| {
                let arr = b.column(1).as_any().downcast_ref::<StringArray>().unwrap();
                (0..arr.len()).map(|i| arr.value(i))
            })
            .collect();
        assert_eq!(regions, vec!["us", "us"]);

        Ok(())
    }

    #[tokio::test]
    async fn between_and_nested_struct_filter_pushdown_eliminate_filter_exec() -> DFResult<()> {
        use arrow_array::StructArray;
        use arrow_schema::Fields;

        let dir = TempDir::new()?;
        let path = dir.path().join("struct_filter.parquet");
        let s_fields = Fields::from(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("label", DataType::Utf8, false),
        ]);
        let s_arr = StructArray::try_new(
            s_fields.clone(),
            vec![
                Arc::new(Int64Array::from(vec![10, 20, 30, 40])),
                Arc::new(StringArray::from(vec!["a", "b", "c", "d"])),
            ],
            None,
        )?;
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("s", DataType::Struct(s_fields), false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
                Arc::new(s_arr),
            ],
        )?;
        write_parquet_file(&path, &[batch], 2)?;

        let ctx = SessionContext::new();
        let table = ParkayTable::try_from_path(&ctx.state(), &path).await?;
        ctx.register_table("sf", Arc::new(table))?;

        let explain = explain_text(
            &ctx,
            "EXPLAIN SELECT id FROM sf WHERE id BETWEEN 2 AND 3 AND s['k'] >= 20",
        )
        .await?;
        assert!(
            !explain.contains("FilterExec"),
            "expected BETWEEN + nested struct filter to eliminate FilterExec, got:\n{explain}"
        );

        let rows = ctx
            .sql("SELECT id FROM sf WHERE id BETWEEN 2 AND 3 AND s['k'] >= 20 ORDER BY id")
            .await?
            .collect()
            .await?;
        assert_eq!(collect_i64_col(&rows, 0)?, vec![2, 3]);
        Ok(())
    }
}
