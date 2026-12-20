//! End-to-end Arrow read benchmarks comparing `parkay-arrow` against `arrow-rs`'s
//! `parquet` reader across 11 representative workloads:
//!
//! 1. `arrow_flat_numeric_zstd` — 100k rows of `(Int64, Float64, Int32)` (Zstd).
//! 2. `arrow_nullable_utf8_and_view` — 100k rows of nullable `Utf8` + `Utf8View`.
//! 3. `arrow_dictionary_preserved` — 100k rows of `Dictionary(Int32, Utf8)` (preserved).
//! 4. `arrow_nested_list_struct` — 25k rows of `List<Struct { id: Int32, tag: Utf8View }>`.
//! 5. `arrow_wide_100_project_3` — 50k rows x 100 columns projecting 3 columns.
//! 6. `arrow_selective_filter_1pct` — 100k rows (4 RGs, page indexes) with 1% predicate
//!    pushdown and late materialization.
//! 7. `arrow_multi_rg_zstd_32rg` — 131k rows across 32 Zstd row groups (codec & reader reuse).
//! 8. `arrow_dict_filter_in_list` — 100k rows of dictionary `Utf8` with a 16-value `IN`
//!    predicate across multiple batches (dictionary eval & bloom reuse).
//! 9. `arrow_stage4a_page_pruned` — 100k rows (4 RGs, small pages + page indexes) with
//!    non-projected filter columns (Stage 4a page-pruned fetching & filter reordering).
//! 10. `arrow_wide_200_dict_preserve` — 10k rows x 200 dictionary columns projecting 3 with
//!     `DictionaryPolicy::Preserve` (lazy per-projected dictionary detection).
//! 11. `arrow_nested_struct_subfield` — 50k rows of 5-field `Struct` projecting 1 leaf.
//!
//! Run with `cargo xtask bench --bench arrow` or `cargo bench -p parkay-arrow --bench arrow_read`.

#![expect(
    clippy::unwrap_used,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    reason = "benchmarks construct synthetic fixtures and unwrap invariant-checked builders"
)]

use std::collections::HashSet;
use std::hint::black_box;
use std::sync::Arc;

use arrow_array::builder::{
    Int32Builder, ListBuilder, StringDictionaryBuilder, StringViewBuilder, StructBuilder,
};
use arrow_array::types::Int32Type;
use arrow_array::{
    Array, ArrayRef, BooleanArray, DictionaryArray, Float64Array, Int32Array, Int64Array,
    RecordBatch, StringArray, StringViewArray, StructArray,
};
use arrow_schema::{DataType, Field, Fields, Schema};
use bytes::Bytes;
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use parkay_arrow::{
    ArrowReaderOptions, ArrowSchemaOptions, ColumnFilter, DictionaryPolicy,
    ParquetRecordBatchReaderBuilder as ParkayBuilder, Projection, RowFilter,
};
use parquet::arrow::ArrowWriter;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{
    ArrowPredicateFn, ParquetRecordBatchReaderBuilder as ArrowRsBuilder,
    RowFilter as ArrowRsRowFilter,
};
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};

const BATCH_SIZE: usize = 8192;

/// One compute-bound pass over `bytes` (counting bytes with the high bit set), used as
/// the `scan` drift-control workload by `cargo xtask bench`.
fn scan_bytes(bytes: &[u8]) -> usize {
    bytes.iter().filter(|&&byte| byte & 0x80 != 0).count()
}

fn write_parquet(batch: &RecordBatch, props: WriterProperties) -> Bytes {
    let mut buf = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut buf, batch.schema(), Some(props)).unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
    Bytes::from(buf)
}

fn read_all_parkay(
    bytes: Bytes,
    options: ArrowReaderOptions,
    projection: Option<&Projection>,
    filter: Option<&RowFilter>,
) -> usize {
    let mut builder = ParkayBuilder::try_new_with_options(bytes, options)
        .unwrap()
        .with_batch_size(BATCH_SIZE);
    if let Some(proj) = projection {
        builder = builder.with_projection(proj).unwrap();
    }
    if let Some(f) = filter {
        builder = builder.with_filter(f).unwrap();
    }
    let mut rows = 0_usize;
    for batch in builder.build().unwrap() {
        let batch = batch.unwrap();
        rows += batch.num_rows();
        black_box(&batch);
    }
    rows
}

fn read_all_arrow_rs(bytes: Bytes, leaf_projection: Option<&[usize]>) -> usize {
    let mut builder = ArrowRsBuilder::try_new(bytes)
        .unwrap()
        .with_batch_size(BATCH_SIZE);
    if let Some(leaves) = leaf_projection {
        let mask = ProjectionMask::leaves(builder.parquet_schema(), leaves.iter().copied());
        builder = builder.with_projection(mask);
    }
    let mut rows = 0_usize;
    for batch in builder.build().unwrap() {
        let batch = batch.unwrap();
        rows += batch.num_rows();
        black_box(&batch);
    }
    rows
}

fn fixture_flat_numeric(rows: usize, max_row_group_rows: Option<usize>) -> Bytes {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Float64, true),
        Field::new("c", DataType::Int32, false),
    ]));
    let a = Int64Array::from_iter_values((0..rows).map(|i| (i as i64).wrapping_mul(17)));
    let b = Float64Array::from_iter((0..rows).map(|i| (i % 11 != 0).then_some(i as f64 * 0.25)));
    let c = Int32Array::from_iter_values((0..rows).map(|i| (i % 256) as i32));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(a), Arc::new(b), Arc::new(c)]).unwrap();
    let mut props =
        WriterProperties::builder().set_compression(Compression::ZSTD(ZstdLevel::default()));
    if let Some(rg_rows) = max_row_group_rows {
        props = props.set_max_row_group_row_count(Some(rg_rows));
    }
    write_parquet(&batch, props.build())
}

fn fixture_utf8_and_view(rows: usize) -> Bytes {
    let schema = Arc::new(Schema::new(vec![
        Field::new("s_utf8", DataType::Utf8, true),
        Field::new("s_view", DataType::Utf8View, true),
    ]));
    let utf8 = StringArray::from_iter((0..rows).map(|i| {
        if i % 10 == 0 {
            None
        } else if i % 3 == 0 {
            Some(format!("short-{i}"))
        } else {
            Some(format!("longer-utf8-payload-value-for-row-{i:08}"))
        }
    }));
    let view = StringViewArray::from_iter((0..rows).map(|i| {
        if i % 10 == 0 {
            None
        } else if i % 3 == 0 {
            Some(format!("s{i}"))
        } else {
            Some(format!("longer-view-payload-value-for-row-{i:08}"))
        }
    }));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(utf8), Arc::new(view)]).unwrap();
    let props = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .set_dictionary_enabled(false)
        .build();
    write_parquet(&batch, props)
}

fn fixture_dictionary(rows: usize) -> Bytes {
    let palette: Vec<String> = (0..128).map(|k| format!("category-name-{k:03}")).collect();
    let mut builder = StringDictionaryBuilder::<Int32Type>::new();
    for i in 0..rows {
        if i % 13 == 0 {
            builder.append_null();
        } else {
            builder.append_value(&palette[i % palette.len()]);
        }
    }
    let col: ArrayRef = Arc::new(builder.finish());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "cat",
        col.data_type().clone(),
        true,
    )]));
    let batch = RecordBatch::try_new(schema, vec![col]).unwrap();
    let props = WriterProperties::builder()
        .set_dictionary_enabled(true)
        .set_compression(Compression::SNAPPY)
        .build();
    write_parquet(&batch, props)
}

fn fixture_dict_filter_in_list(rows: usize) -> Bytes {
    let palette: Vec<String> = (0..512).map(|k| format!("tenant-segment-{k:04}")).collect();
    let mut builder = StringDictionaryBuilder::<Int32Type>::new();
    for i in 0..rows {
        if i % 31 == 0 {
            builder.append_null();
        } else {
            builder.append_value(&palette[(i * 7) % palette.len()]);
        }
    }
    let cat: ArrayRef = Arc::new(builder.finish());
    let metric = Int64Array::from_iter_values((0..rows).map(|i| (i as i64) * 3));
    let schema = Arc::new(Schema::new(vec![
        Field::new("cat", cat.data_type().clone(), true),
        Field::new("metric", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(schema, vec![cat, Arc::new(metric)]).unwrap();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(rows / 2))
        .set_dictionary_enabled(true)
        .set_compression(Compression::SNAPPY)
        .build();
    write_parquet(&batch, props)
}

fn fixture_nested_list_struct(rows: usize) -> Bytes {
    let struct_fields = Fields::from(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("tag", DataType::Utf8View, true),
    ]);
    let sb = StructBuilder::new(
        struct_fields,
        vec![
            Box::new(Int32Builder::new()),
            Box::new(StringViewBuilder::new()),
        ],
    );
    let mut lb = ListBuilder::new(sb);
    for i in 0..rows {
        if i % 8 == 0 {
            lb.append_null();
        } else {
            for k in 0..=(i % 4) {
                let inner = lb.values();
                inner
                    .field_builder::<Int32Builder>(0)
                    .unwrap()
                    .append_value((i * 4 + k) as i32);
                if k == 2 {
                    inner
                        .field_builder::<StringViewBuilder>(1)
                        .unwrap()
                        .append_null();
                } else {
                    inner
                        .field_builder::<StringViewBuilder>(1)
                        .unwrap()
                        .append_value(format!("tag-entry-{i}-{k}"));
                }
                inner.append(true);
            }
            lb.append(true);
        }
    }
    let col: ArrayRef = Arc::new(lb.finish());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "items",
        col.data_type().clone(),
        true,
    )]));
    let batch = RecordBatch::try_new(schema, vec![col]).unwrap();
    let props = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .build();
    write_parquet(&batch, props)
}

fn fixture_nested_struct_subfield(rows: usize) -> Bytes {
    let fields = Fields::from(vec![
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Utf8, false),
        Field::new("c", DataType::Float64, false),
        Field::new("d", DataType::Int64, false),
        Field::new("e", DataType::Utf8, false),
    ]);
    let col_a: ArrayRef = Arc::new(Int64Array::from_iter_values(0..rows as i64));
    let col_b: ArrayRef = Arc::new(StringArray::from_iter_values(
        (0..rows).map(|i| format!("nested-field-b-value-{i:08}")),
    ));
    let col_c: ArrayRef = Arc::new(Float64Array::from_iter_values(
        (0..rows).map(|i| i as f64 * 0.5),
    ));
    let col_d: ArrayRef = Arc::new(Int64Array::from_iter_values(
        (0..rows).map(|i| (i as i64).wrapping_mul(13)),
    ));
    let col_e: ArrayRef = Arc::new(StringArray::from_iter_values(
        (0..rows).map(|i| format!("nested-field-e-payload-{i:08}-padding")),
    ));
    let struct_arr = StructArray::try_new(
        fields.clone(),
        vec![col_a, col_b, col_c, col_d, col_e],
        None,
    )
    .unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new(
        "s",
        DataType::Struct(fields),
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(struct_arr)]).unwrap();
    let props = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .build();
    write_parquet(&batch, props)
}

fn fixture_wide_100(rows: usize) -> Bytes {
    let mut fields = Vec::with_capacity(100);
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(100);
    for c in 0..100 {
        fields.push(Field::new(format!("col_{c:03}"), DataType::Int64, false));
        let arr = Int64Array::from_iter_values((0..rows).map(|r| (r * 100 + c) as i64));
        columns.push(Arc::new(arr));
    }
    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new(schema, columns).unwrap();
    let props = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .build();
    write_parquet(&batch, props)
}

fn fixture_wide_200_dict(rows: usize) -> Bytes {
    let palette: Vec<String> = (0..32).map(|k| format!("val-{k:02}")).collect();
    let mut fields = Vec::with_capacity(200);
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(200);
    for c in 0..200 {
        let mut builder = StringDictionaryBuilder::<Int32Type>::new();
        for r in 0..rows {
            builder.append_value(&palette[(r + c) % palette.len()]);
        }
        let col: ArrayRef = Arc::new(builder.finish());
        fields.push(Field::new(
            format!("col_{c:03}"),
            col.data_type().clone(),
            false,
        ));
        columns.push(col);
    }
    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new(schema, columns).unwrap();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(rows / 2))
        .set_dictionary_enabled(true)
        .set_compression(Compression::SNAPPY)
        .build();
    write_parquet(&batch, props)
}

fn fixture_selective_filter(rows: usize) -> Bytes {
    let schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Int64, false),
        Field::new("status", DataType::Utf8, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let statuses = ["cold", "warm", "hot", "archive"];
    let key = Int64Array::from_iter_values(0..rows as i64);
    let status = StringArray::from_iter_values((0..rows).map(|i| statuses[i % statuses.len()]));
    let payload = StringArray::from_iter_values(
        (0..rows).map(|i| format!("payload-document-body-number-{i:08}-extra-data")),
    );
    let batch = RecordBatch::try_new(
        schema,
        vec![Arc::new(key), Arc::new(status), Arc::new(payload)],
    )
    .unwrap();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(rows / 4))
        .set_data_page_size_limit(8 * 1024)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_compression(Compression::SNAPPY)
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .build();
    write_parquet(&batch, props)
}

fn bench_pair(
    c: &mut Criterion,
    group_name: &str,
    rows: usize,
    data: &Bytes,
    options: &ArrowReaderOptions,
    proj: Option<&Projection>,
    leaves: Option<&[usize]>,
) {
    let mut group = c.benchmark_group(group_name);
    group.throughput(Throughput::Elements(rows as u64));
    group.bench_function("read", |b| {
        b.iter(|| read_all_parkay(data.clone(), options.clone(), proj, None));
    });
    group.bench_function("arrow_read", |b| {
        b.iter(|| read_all_arrow_rs(data.clone(), leaves));
    });
    group.bench_function("scan", |b| {
        b.iter(|| black_box(scan_bytes(black_box(data))));
    });
    group.finish();
}

fn bench_selective_filter(c: &mut Criterion, group_name: &str, filter_status_first: bool) {
    let rows = 100_000_usize;
    let data = fixture_selective_filter(rows);
    let threshold = (rows as i64) - 4_000; // 4% range * 25% ("hot") = 1% selectivity
    let parkay_proj = Projection::Names(vec!["payload".into()]);
    let parkay_filter = if filter_status_first {
        // Put the larger/slower non-pruning string filter first to exercise filter reordering
        // and Stage 4a page-pruned fetching on the surviving pages.
        RowFilter::single(ColumnFilter::eq("status", "hot"))
            .and(ColumnFilter::gt_eq("key", threshold))
    } else {
        RowFilter::single(ColumnFilter::gt_eq("key", threshold))
            .and(ColumnFilter::eq("status", "hot"))
    };

    let mut group = c.benchmark_group(group_name);
    group.throughput(Throughput::Elements(rows as u64));
    group.bench_function("read", |b| {
        b.iter(|| {
            read_all_parkay(
                data.clone(),
                ArrowReaderOptions::new(),
                Some(&parkay_proj),
                Some(&parkay_filter),
            )
        });
    });
    group.bench_function("arrow_read", |b| {
        b.iter(|| {
            let builder = ArrowRsBuilder::try_new(data.clone())
                .unwrap()
                .with_batch_size(BATCH_SIZE);
            let parquet_schema = builder.parquet_schema().clone();
            let key_mask = ProjectionMask::leaves(&parquet_schema, [0]);
            let status_mask = ProjectionMask::leaves(&parquet_schema, [1]);
            let payload_mask = ProjectionMask::leaves(&parquet_schema, [2]);
            let pred_key = ArrowPredicateFn::new(key_mask, move |batch| {
                let col = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                Ok(BooleanArray::from_iter(
                    col.values().iter().map(|&v| Some(v >= threshold)),
                ))
            });
            let pred_status = ArrowPredicateFn::new(status_mask, |batch| {
                let col = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap();
                Ok(BooleanArray::from_iter(
                    (0..col.len()).map(|i| Some(col.value(i) == "hot")),
                ))
            });
            let preds: Vec<Box<dyn parquet::arrow::arrow_reader::ArrowPredicate>> =
                if filter_status_first {
                    vec![Box::new(pred_status), Box::new(pred_key)]
                } else {
                    vec![Box::new(pred_key), Box::new(pred_status)]
                };
            let row_filter = ArrowRsRowFilter::new(preds);
            let reader = builder
                .with_projection(payload_mask)
                .with_row_filter(row_filter)
                .build()
                .unwrap();
            let mut total = 0_usize;
            for batch in reader {
                let batch = batch.unwrap();
                total += batch.num_rows();
                black_box(&batch);
            }
            total
        });
    });
    group.bench_function("scan", |b| {
        b.iter(|| black_box(scan_bytes(black_box(&data))));
    });
    group.finish();
}

fn bench_dict_filter_in_list(c: &mut Criterion) {
    let rows = 100_000_usize;
    let data = fixture_dict_filter_in_list(rows);
    let targets: Vec<String> = (0..16)
        .map(|k| format!("tenant-segment-{:04}", k * 19))
        .collect();
    let target_set: Arc<HashSet<String>> = Arc::new(targets.iter().cloned().collect());
    let parkay_proj = Projection::Names(vec!["cat".into(), "metric".into()]);
    let parkay_filter = RowFilter::single(ColumnFilter::is_in(
        "cat",
        targets.iter().map(String::as_str),
    ));
    let preserve_opts = ArrowReaderOptions::new().with_schema_options(
        ArrowSchemaOptions::new().with_dictionary_policy(DictionaryPolicy::Preserve),
    );

    let mut group = c.benchmark_group("arrow_dict_filter_in_list");
    group.throughput(Throughput::Elements(rows as u64));
    group.bench_function("read", |b| {
        b.iter(|| {
            read_all_parkay(
                data.clone(),
                preserve_opts.clone(),
                Some(&parkay_proj),
                Some(&parkay_filter),
            )
        });
    });
    group.bench_function("arrow_read", |b| {
        b.iter(|| {
            let builder = ArrowRsBuilder::try_new(data.clone())
                .unwrap()
                .with_batch_size(BATCH_SIZE);
            let parquet_schema = builder.parquet_schema().clone();
            let cat_mask = ProjectionMask::leaves(&parquet_schema, [0]);
            let out_mask = ProjectionMask::leaves(&parquet_schema, [0, 1]);
            let target_lookup = Arc::clone(&target_set);
            let pred_cat = ArrowPredicateFn::new(cat_mask, move |batch| {
                let col = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<DictionaryArray<Int32Type>>()
                    .unwrap();
                let values = col.values().as_any().downcast_ref::<StringArray>().unwrap();
                Ok(BooleanArray::from_iter((0..col.len()).map(|i| {
                    if col.is_null(i) {
                        None
                    } else {
                        let key = usize::try_from(col.keys().value(i)).unwrap();
                        Some(target_lookup.contains(values.value(key)))
                    }
                })))
            });
            let row_filter = ArrowRsRowFilter::new(vec![Box::new(pred_cat)]);
            let reader = builder
                .with_projection(out_mask)
                .with_row_filter(row_filter)
                .build()
                .unwrap();
            let mut total = 0_usize;
            for batch in reader {
                let batch = batch.unwrap();
                total += batch.num_rows();
                black_box(&batch);
            }
            total
        });
    });
    group.bench_function("scan", |b| {
        b.iter(|| black_box(scan_bytes(black_box(&data))));
    });
    group.finish();
}

fn bench_arrow_read(c: &mut Criterion) {
    let default_opts = ArrowReaderOptions::new();
    let preserve_dict_opts = ArrowReaderOptions::new().with_schema_options(
        ArrowSchemaOptions::new().with_dictionary_policy(DictionaryPolicy::Preserve),
    );

    bench_pair(
        c,
        "arrow_flat_numeric_zstd",
        100_000,
        &fixture_flat_numeric(100_000, None),
        &default_opts,
        None,
        None,
    );
    bench_pair(
        c,
        "arrow_nullable_utf8_and_view",
        100_000,
        &fixture_utf8_and_view(100_000),
        &default_opts,
        None,
        None,
    );
    bench_pair(
        c,
        "arrow_dictionary_preserved",
        100_000,
        &fixture_dictionary(100_000),
        &preserve_dict_opts,
        None,
        None,
    );
    bench_pair(
        c,
        "arrow_nested_list_struct",
        25_000,
        &fixture_nested_list_struct(25_000),
        &default_opts,
        None,
        None,
    );
    let proj_100 = Projection::Columns(vec![0, 50, 99]);
    let leaves_100 = [0_usize, 50, 99];
    bench_pair(
        c,
        "arrow_wide_100_project_3",
        50_000,
        &fixture_wide_100(50_000),
        &default_opts,
        Some(&proj_100),
        Some(&leaves_100),
    );
    bench_selective_filter(c, "arrow_selective_filter_1pct", false);

    // Cliff workloads covering Phase A–D targets.
    bench_pair(
        c,
        "arrow_multi_rg_zstd_32rg",
        131_072,
        &fixture_flat_numeric(131_072, Some(4_096)),
        &default_opts,
        None,
        None,
    );
    bench_dict_filter_in_list(c);
    bench_selective_filter(c, "arrow_stage4a_page_pruned", true);

    let proj_200 = Projection::Columns(vec![0, 100, 199]);
    let leaves_200 = [0_usize, 100, 199];
    bench_pair(
        c,
        "arrow_wide_200_dict_preserve",
        10_000,
        &fixture_wide_200_dict(10_000),
        &preserve_dict_opts,
        Some(&proj_200),
        Some(&leaves_200),
    );

    let proj_struct_leaf = Projection::Leaves(vec![0]);
    let leaves_struct = [0_usize];
    bench_pair(
        c,
        "arrow_nested_struct_subfield",
        50_000,
        &fixture_nested_struct_subfield(50_000),
        &default_opts,
        Some(&proj_struct_leaf),
        Some(&leaves_struct),
    );
}

criterion_group!(benches, bench_arrow_read);
criterion_main!(benches);
