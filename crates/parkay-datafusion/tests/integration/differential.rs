//! Differential SQL oracle comparing `ParkayTable` against `DataFusion`'s native
//! `ParquetFormat` (`arrow-rs`) across a matrix of reader options, partition counts,
//! batch sizes, schemas, and query shapes.
//!
//! Every future parity increment extends this suite *before* changing implementation
//! so regressions in schema coercion, pruning, filtering, or execution are caught
//! immediately against the reference reader.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::builder::{
    Int32Builder, Int64Builder, ListBuilder, MapBuilder, StringBuilder, StructBuilder,
};
use arrow_array::{
    ArrayRef, Float32Array, Float64Array, Int64Array, RecordBatch, StringArray, StructArray,
    new_null_array,
};
use arrow_schema::{DataType, Field, Fields, Schema, SchemaRef};
use datafusion::arrow::util::display::{ArrayFormatter, FormatOptions};
use datafusion::catalog::TableProvider;
use datafusion::datasource::MemTable;
use datafusion::error::{DataFusionError, Result as DFResult};
use datafusion::prelude::{SessionConfig, SessionContext};
use parkay_datafusion::{ParkayOptions, ParkayTable};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder as ArrowRsBuilder;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};
use tempfile::TempDir;

/// One configuration point in the differential test matrix.
#[derive(Clone, Debug)]
struct MatrixCase {
    label: &'static str,
    target_partitions: usize,
    batch_size: usize,
    force_view_types: bool,
    preserve_dictionary: bool,
    encoded_pushdown: bool,
}

fn default_matrix() -> [MatrixCase; 4] {
    [
        MatrixCase {
            label: "default_single_part",
            target_partitions: 1,
            batch_size: 8192,
            force_view_types: false,
            preserve_dictionary: false,
            encoded_pushdown: true,
        },
        MatrixCase {
            label: "view_multi_part_small_batch",
            target_partitions: 4,
            batch_size: 7,
            force_view_types: true,
            preserve_dictionary: false,
            encoded_pushdown: true,
        },
        MatrixCase {
            label: "dict_preserve_two_part",
            target_partitions: 2,
            batch_size: 17,
            force_view_types: false,
            preserve_dictionary: true,
            encoded_pushdown: true,
        },
        MatrixCase {
            label: "no_encoded_pushdown",
            target_partitions: 1,
            batch_size: 13,
            force_view_types: false,
            preserve_dictionary: false,
            encoded_pushdown: false,
        },
    ]
}

fn write_parquet(path: &Path, batches: &[RecordBatch], props: WriterProperties) -> DFResult<()> {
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

/// Formats every row of `batches` into canonical string tuples for exact comparison
/// independent of batch boundaries or string/dictionary representation (`Utf8` vs `Utf8View`
/// vs `Dictionary(_, Utf8)`).
fn canonical_rows(batches: &[RecordBatch]) -> DFResult<Vec<Vec<String>>> {
    let format_options = FormatOptions::default().with_null("NULL");
    let mut rows = Vec::new();
    for batch in batches {
        let formatters: Vec<ArrayFormatter<'_>> = (0..batch.num_columns())
            .map(|c| ArrayFormatter::try_new(batch.column(c).as_ref(), &format_options))
            .collect::<Result<_, _>>()?;
        for row_idx in 0..batch.num_rows() {
            let mut row = Vec::with_capacity(batch.num_columns());
            for formatter in &formatters {
                let mut cell = formatter.value(row_idx).to_string();
                // Normalize negative zero for cross-engine float display parity.
                if cell == "-0.0" {
                    "0.0".clone_into(&mut cell);
                }
                row.push(cell);
            }
            rows.push(row);
        }
    }
    Ok(rows)
}

fn collect_parquet_files(path: &Path) -> DFResult<Vec<PathBuf>> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    let mut files = Vec::new();
    for entry in std::fs::read_dir(path)? {
        let entry_path = entry?.path();
        if entry_path.is_file() && entry_path.extension().is_some_and(|e| e == "parquet") {
            files.push(entry_path);
        }
    }
    files.sort();
    Ok(files)
}

/// Decodes all Parquet files under `path` using `arrow-rs`'s `parquet::arrow` reader and
/// aligns every batch to a merged schema (filling missing columns with nulls and preserving
/// column order) so `DataFusion` can evaluate the reference SQL query against `MemTable`.
fn load_arrow_rs_reference_table(path: &Path) -> DFResult<Arc<dyn TableProvider>> {
    let files = collect_parquet_files(path)?;
    let mut per_file_batches: Vec<Vec<RecordBatch>> = Vec::with_capacity(files.len());
    let mut schemas: Vec<Schema> = Vec::with_capacity(files.len());

    for file_path in &files {
        let file = File::open(file_path)?;
        let builder = ArrowRsBuilder::try_new(file)
            .map_err(|err| DataFusionError::External(Box::new(err)))?;
        schemas.push(builder.schema().as_ref().clone());
        let reader = builder
            .build()
            .map_err(|err| DataFusionError::External(Box::new(err)))?;
        let mut batches = Vec::new();
        for batch in reader {
            batches.push(batch?);
        }
        per_file_batches.push(batches);
    }

    // Merge schemas (matching multi-file nullable widening for missing columns).
    let mut merged_fields: Vec<Field> = Vec::new();
    for schema in &schemas {
        for field in schema.fields() {
            if let Some(existing) = merged_fields.iter_mut().find(|f| f.name() == field.name()) {
                if field.is_nullable() && !existing.is_nullable() {
                    *existing = existing.clone().with_nullable(true);
                }
            } else {
                merged_fields.push(field.as_ref().clone());
            }
        }
    }
    for field in &mut merged_fields {
        let missing_somewhere = schemas.iter().any(|s| s.index_of(field.name()).is_err());
        if missing_somewhere && !field.is_nullable() {
            *field = field.clone().with_nullable(true);
        }
    }
    let merged_schema: SchemaRef = Arc::new(Schema::new(merged_fields));

    let mut aligned = Vec::new();
    for batches in per_file_batches {
        for batch in batches {
            let num_rows = batch.num_rows();
            let cols: Vec<ArrayRef> = merged_schema
                .fields()
                .iter()
                .map(|field| {
                    if let Ok(idx) = batch.schema().index_of(field.name()) {
                        Arc::clone(batch.column(idx))
                    } else {
                        new_null_array(field.data_type(), num_rows)
                    }
                })
                .collect();
            aligned.push(RecordBatch::try_new(Arc::clone(&merged_schema), cols)?);
        }
    }

    let table = MemTable::try_new(merged_schema, vec![aligned])?;
    Ok(Arc::new(table))
}

/// Registers `path` under both `parkay_t` (`ParkayTable`) and `native_t` (`arrow-rs`
/// `parquet::arrow` decoded batches in `DataFusion`'s `MemTable`), then executes every SQL
/// query in `queries` (which reference `TABLE`) and asserts identical row results.
async fn assert_queries_match_native(
    path: &Path,
    queries: &[&str],
    cases: &[MatrixCase],
    ordered: bool,
) -> DFResult<()> {
    let reference_table = load_arrow_rs_reference_table(path)?;

    for case in cases {
        let cfg = SessionConfig::new()
            .with_target_partitions(case.target_partitions)
            .with_batch_size(case.batch_size)
            .with_repartition_file_scans(case.target_partitions > 1)
            .with_repartition_file_min_size(0);

        let ctx = SessionContext::new_with_config(cfg);
        ctx.register_table("native_t", Arc::clone(&reference_table))?;

        let parkay_opts = ParkayOptions::new()
            .with_force_view_types(case.force_view_types)
            .with_preserve_dictionary(case.preserve_dictionary)
            .with_encoded_pushdown(case.encoded_pushdown)
            .with_batch_size(case.batch_size);
        let parkay_table =
            ParkayTable::try_from_path_with_options(&ctx.state(), path, parkay_opts).await?;
        ctx.register_table("parkay_t", Arc::new(parkay_table))?;

        for &template in queries {
            let parkay_sql = template.replace("TABLE", "parkay_t");
            let native_sql = template.replace("TABLE", "native_t");

            let parkay_batches = ctx.sql(&parkay_sql).await?.collect().await?;
            let native_batches = ctx.sql(&native_sql).await?.collect().await?;

            let mut parkay_rows = canonical_rows(&parkay_batches)?;
            let mut native_rows = canonical_rows(&native_batches)?;
            if !ordered {
                parkay_rows.sort();
                native_rows.sort();
            }

            assert_eq!(
                parkay_rows, native_rows,
                "differential mismatch for case `{}` on query:\n  {template}",
                case.label
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn differential_flat_numeric_strings_nulls_and_filters() -> DFResult<()> {
    let dir = TempDir::new()?;
    let path = dir.path().join("flat.parquet");

    let n = 400_usize;
    let categories = ["alpha", "beta", "gamma", "delta", "epsilon"];
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("score", DataType::Float64, true),
        Field::new("category", DataType::Utf8, true),
        Field::new("text", DataType::Utf8, true),
    ]));
    let id = Int64Array::from_iter_values((0..n).map(|i| i64::try_from(i).unwrap_or(0)));
    let score = Float64Array::from_iter((0..n).map(|i| {
        if i % 9 == 0 {
            None
        } else {
            Some(f64::from(u32::try_from(i).unwrap_or(0)) * 0.5 - 50.0)
        }
    }));
    let category = StringArray::from_iter((0..n).map(|i| {
        if i % 13 == 0 {
            None
        } else {
            Some(categories[i % categories.len()])
        }
    }));
    let text = StringArray::from_iter((0..n).map(|i| {
        if i % 11 == 0 {
            None
        } else if i % 7 == 0 {
            Some(format!("https://example.org/needle/{i:04}.parquet"))
        } else {
            Some(format!("http://other.net/item/{i:04}.txt"))
        }
    }));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(id),
            Arc::new(score),
            Arc::new(category),
            Arc::new(text),
        ],
    )?;
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(64))
        .set_data_page_size_limit(512)
        .set_data_page_row_count_limit(32)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .build();
    write_parquet(&path, &[batch], props)?;

    let queries = [
        "SELECT id, score, category, text FROM TABLE ORDER BY id",
        "SELECT COUNT(*), COUNT(score), MIN(id), MAX(id), SUM(id) FROM TABLE",
        "SELECT id, category FROM TABLE WHERE id BETWEEN 50 AND 199 AND category IN ('alpha', 'gamma') ORDER BY id",
        "SELECT id FROM TABLE WHERE category IS NULL OR score IS NULL ORDER BY id",
        "SELECT id FROM TABLE WHERE category IS NOT NULL AND score >= 10.0 AND score < 80.0 ORDER BY id",
        "SELECT id, text FROM TABLE WHERE text LIKE '%needle%' AND starts_with(text, 'https://') ORDER BY id",
        "SELECT id FROM TABLE WHERE text ILIKE '%NEEDLE%' AND ends_with(text, '.parquet') ORDER BY id",
        "SELECT id FROM TABLE WHERE NOT (category = 'alpha') AND id % 5 = 0 ORDER BY id",
        "SELECT category, COUNT(*) AS cnt, MIN(score), MAX(score) FROM TABLE GROUP BY category ORDER BY category",
        "SELECT id, score FROM TABLE WHERE score IS NOT NULL ORDER BY score DESC, id ASC LIMIT 12",
        "SELECT id FROM TABLE WHERE id > 10000 ORDER BY id",
    ];

    assert_queries_match_native(&path, &queries, &default_matrix(), true).await
}

#[tokio::test]
async fn differential_floats_nan_and_signed_zero() -> DFResult<()> {
    let dir = TempDir::new()?;
    let path = dir.path().join("floats.parquet");

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("f32_col", DataType::Float32, true),
        Field::new("f64_col", DataType::Float64, true),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10])),
            Arc::new(Float32Array::from(vec![
                Some(-2.5),
                Some(-0.0),
                Some(0.0),
                Some(f32::NAN),
                Some(1.0),
                None,
                Some(f32::INFINITY),
                Some(f32::NEG_INFINITY),
                Some(f32::NAN),
                Some(2.5),
            ])),
            Arc::new(Float64Array::from(vec![
                Some(-2.5),
                Some(-0.0),
                Some(0.0),
                Some(f64::NAN),
                Some(1.0),
                None,
                Some(f64::INFINITY),
                Some(f64::NEG_INFINITY),
                Some(f64::NAN),
                Some(2.5),
            ])),
        ],
    )?;
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(3))
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    write_parquet(&path, &[batch], props)?;

    let queries = [
        "SELECT id, f64_col FROM TABLE WHERE f64_col = 0.0 ORDER BY id",
        "SELECT id, f64_col FROM TABLE WHERE f64_col > 1.0 ORDER BY id",
        "SELECT id, f64_col FROM TABLE WHERE f64_col < 1.0 ORDER BY id",
        "SELECT id, f64_col FROM TABLE WHERE f64_col != 1.0 ORDER BY id",
        "SELECT id, f32_col FROM TABLE WHERE f32_col >= 0.0 ORDER BY id",
        "SELECT id, f32_col FROM TABLE WHERE f32_col IS NULL ORDER BY id",
    ];

    assert_queries_match_native(&path, &queries, &default_matrix(), true).await
}

#[tokio::test]
async fn differential_dictionary_and_mixed_row_groups() -> DFResult<()> {
    let dir = TempDir::new()?;
    let path = dir.path().join("dict_mixed.parquet");

    // RG 0: low-cardinality dictionary; RG 1: high-cardinality fallback to PLAIN.
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("tag", DataType::Utf8, true),
    ]));
    let rg0 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(0..120)),
            Arc::new(StringArray::from_iter((0..120).map(|i| {
                if i % 10 == 0 {
                    None
                } else {
                    Some(match i % 4 {
                        0 => "red",
                        1 => "green",
                        2 => "blue",
                        _ => "yellow",
                    })
                }
            }))),
        ],
    )?;
    let rg1 = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from_iter_values(120..240)),
            Arc::new(StringArray::from_iter((120..240).map(|i| {
                if i % 15 == 0 {
                    None
                } else if i % 20 == 1 {
                    Some("red".to_owned())
                } else {
                    Some(format!(
                        "unique-payload-value-{i:06}-padding-to-exceed-dict"
                    ))
                }
            }))),
        ],
    )?;

    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(120))
        .set_dictionary_page_size_limit(512)
        .set_dictionary_enabled(true)
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    write_parquet(&path, &[rg0, rg1], props)?;

    let queries = [
        "SELECT id, tag FROM TABLE ORDER BY id",
        "SELECT id, tag FROM TABLE WHERE tag IN ('red', 'blue') ORDER BY id",
        "SELECT id FROM TABLE WHERE tag IS NULL ORDER BY id",
        "SELECT tag, COUNT(*) FROM TABLE GROUP BY tag ORDER BY tag",
    ];

    assert_queries_match_native(&path, &queries, &default_matrix(), true).await
}

#[tokio::test]
async fn differential_nested_struct_list_and_map() -> DFResult<()> {
    let dir = TempDir::new()?;
    let path = dir.path().join("nested.parquet");

    let n = 80_usize;
    let id: ArrayRef = Arc::new(Int64Array::from_iter_values(
        (0..n).map(|i| i64::try_from(i).unwrap_or(0)),
    ));

    // Struct { a: Int64, b: Utf8 }
    let struct_fields = Fields::from(vec![
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Utf8, true),
    ]);
    let s_a: ArrayRef = Arc::new(Int64Array::from_iter_values(
        (0..n).map(|i| i64::try_from(i * 10).unwrap_or(0)),
    ));
    let s_b: ArrayRef = Arc::new(StringArray::from_iter((0..n).map(|i| {
        if i % 5 == 0 {
            None
        } else {
            Some(format!("val-{i}"))
        }
    })));
    let s_col: ArrayRef = Arc::new(StructArray::try_new(
        struct_fields.clone(),
        vec![s_a, s_b],
        None,
    )?);

    // List<Struct { k: Int32, v: Utf8 }>
    let item_fields = Fields::from(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("v", DataType::Utf8, true),
    ]);
    let sb = StructBuilder::new(
        item_fields,
        vec![
            Box::new(Int32Builder::new()),
            Box::new(StringBuilder::new()),
        ],
    );
    let mut lb = ListBuilder::new(sb);
    for i in 0..n {
        if i % 6 == 0 {
            lb.append_null();
        } else {
            for j in 0..=(i % 3) {
                let inner = lb.values();
                inner
                    .field_builder::<Int32Builder>(0)
                    .ok_or_else(|| DataFusionError::Internal("expected Int32Builder".to_owned()))?
                    .append_value(i32::try_from(i * 3 + j).unwrap_or(0));
                if j == 1 {
                    inner
                        .field_builder::<StringBuilder>(1)
                        .ok_or_else(|| {
                            DataFusionError::Internal("expected StringBuilder".to_owned())
                        })?
                        .append_null();
                } else {
                    inner
                        .field_builder::<StringBuilder>(1)
                        .ok_or_else(|| {
                            DataFusionError::Internal("expected StringBuilder".to_owned())
                        })?
                        .append_value(format!("el-{i}-{j}"));
                }
                inner.append(true);
            }
            lb.append(true);
        }
    }
    let list_col: ArrayRef = Arc::new(lb.finish());

    // Map<Utf8, Int64>
    let mut mb = MapBuilder::new(None, StringBuilder::new(), Int64Builder::new());
    for i in 0..n {
        if i % 7 == 0 {
            mb.append(false)?;
        } else {
            mb.keys().append_value(format!("k{}", i % 3));
            mb.values().append_value(i64::try_from(i).unwrap_or(0));
            mb.append(true)?;
        }
    }
    let map_col: ArrayRef = Arc::new(mb.finish());

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("s", DataType::Struct(struct_fields), false),
        Field::new("items", list_col.data_type().clone(), true),
        Field::new("props", map_col.data_type().clone(), true),
    ]));
    let batch = RecordBatch::try_new(schema, vec![id, s_col, list_col, map_col])?;
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(25))
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .build();
    write_parquet(&path, &[batch], props)?;

    let queries = [
        "SELECT id, s, items, props FROM TABLE ORDER BY id",
        "SELECT id, s['a'] FROM TABLE WHERE id >= 20 AND id < 60 ORDER BY id",
        "SELECT id, s['b'] FROM TABLE WHERE s['a'] >= 300 ORDER BY id",
        "SELECT id, items FROM TABLE WHERE id % 4 = 0 ORDER BY id",
        "SELECT id, props FROM TABLE WHERE id < 30 ORDER BY id",
    ];

    assert_queries_match_native(&path, &queries, &default_matrix(), true).await
}

#[tokio::test]
async fn differential_multi_file_reordered_and_missing_columns() -> DFResult<()> {
    let dir = TempDir::new()?;
    let file_a = dir.path().join("part-0.parquet");
    let file_b = dir.path().join("part-1.parquet");

    let batch_a = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("label", DataType::Utf8, true),
            Field::new("extra", DataType::Int64, true),
        ])),
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
            Arc::new(StringArray::from(vec![
                Some("a"),
                None,
                Some("b"),
                Some("c"),
            ])),
            Arc::new(Int64Array::from(vec![Some(10), Some(20), None, Some(40)])),
        ],
    )?;
    // Reordered columns and `extra` omitted in part-1.
    let batch_b = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("label", DataType::Utf8, true),
            Field::new("id", DataType::Int64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec![
                Some("d"),
                Some("a"),
                None,
                Some("e"),
            ])),
            Arc::new(Int64Array::from(vec![5, 6, 7, 8])),
        ],
    )?;

    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(2))
        .build();
    write_parquet(&file_a, &[batch_a], props.clone())?;
    write_parquet(&file_b, &[batch_b], props)?;

    let queries = [
        "SELECT id, label, extra FROM TABLE ORDER BY id",
        "SELECT id, label FROM TABLE WHERE label = 'a' ORDER BY id",
        "SELECT id, extra FROM TABLE WHERE extra IS NULL ORDER BY id",
        "SELECT id, extra FROM TABLE WHERE extra >= 20 ORDER BY id",
        "SELECT COUNT(*), COUNT(extra), SUM(id) FROM TABLE",
    ];

    assert_queries_match_native(dir.path(), &queries, &default_matrix(), true).await
}

#[tokio::test]
async fn differential_joins_and_dynamic_filters() -> DFResult<()> {
    let dir = TempDir::new()?;
    let path = dir.path().join("events.parquet");

    let n = 300_usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("ts", DataType::Int64, false),
        Field::new("grp", DataType::Utf8, false),
    ]));
    let id = Int64Array::from_iter_values((0..n).map(|i| i64::try_from(i).unwrap_or(0)));
    let ts = Int64Array::from_iter_values((0..n).map(|i| {
        let idx = i64::try_from(i).unwrap_or(0);
        (idx * 37) % 1000 + (idx / 30) * 100
    }));
    let grp = StringArray::from_iter_values((0..n).map(|i| match i % 5 {
        0 => "g0",
        1 => "g1",
        2 => "g2",
        3 => "g3",
        _ => "g4",
    }));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(id), Arc::new(ts), Arc::new(grp)])?;
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(30))
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    write_parquet(&path, &[batch], props)?;

    let queries = [
        "SELECT id, ts, grp FROM TABLE WHERE grp = 'g2' ORDER BY ts ASC, id ASC LIMIT 7",
        "SELECT id, ts, grp FROM TABLE WHERE grp = 'g2' ORDER BY ts DESC, id DESC LIMIT 7",
        "SELECT a.id, b.ts FROM TABLE a JOIN TABLE b ON a.id = b.id WHERE b.grp = 'g1' AND b.ts < 500 ORDER BY a.id",
        "SELECT a.id FROM TABLE a JOIN TABLE b ON a.id = b.id WHERE b.ts > 999999 ORDER BY a.id",
    ];

    assert_queries_match_native(&path, &queries, &default_matrix(), true).await
}
