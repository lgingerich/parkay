//! End-to-end Arrow read benchmarks comparing `parkay-arrow` against `arrow-rs`'s
//! `parquet` reader across 6 representative workloads:
//!
//! 1. `flat_numeric_zstd` — 100k rows of `(Int64, Float64, Int32)` (Zstd).
//! 2. `nullable_utf8_and_view` — 100k rows of nullable `Utf8` + `Utf8View`.
//! 3. `dictionary_preserved` — 100k rows of `Dictionary(Int32, Utf8)`.
//! 4. `nested_list_struct` — 25k rows of `List<Struct { id: Int32, tag: Utf8View }>`.
//! 5. `wide_100_project_3` — 50k rows x 100 columns projecting 3 columns.
//! 6. `selective_filter_1pct` — 100k rows (4 RGs, page indexes) with 1% predicate
//!    pushdown and late materialization.

#![expect(
    clippy::unwrap_used,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    reason = "benchmarks construct synthetic fixtures and unwrap invariant-checked builders"
)]

use std::hint::black_box;
use std::sync::Arc;

use arrow_array::builder::{
    Int32Builder, ListBuilder, StringDictionaryBuilder, StringViewBuilder, StructBuilder,
};
use arrow_array::types::Int32Type;
use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray,
    StringViewArray,
};
use arrow_schema::{DataType, Field, Fields, Schema};
use bytes::Bytes;
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use parkay_arrow::{
    ColumnFilter, ParquetRecordBatchReaderBuilder as ParkayBuilder, Projection, RowFilter,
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

fn write_parquet(batch: &RecordBatch, props: WriterProperties) -> Bytes {
    let mut buf = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut buf, batch.schema(), Some(props)).unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
    Bytes::from(buf)
}

fn read_all_parkay(
    bytes: Bytes,
    projection: Option<&Projection>,
    filter: Option<&RowFilter>,
) -> usize {
    let mut builder = ParkayBuilder::try_new(bytes)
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

fn fixture_flat_numeric(rows: usize) -> Bytes {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Float64, true),
        Field::new("c", DataType::Int32, false),
    ]));
    let a = Int64Array::from_iter_values((0..rows).map(|i| (i as i64).wrapping_mul(17)));
    let b = Float64Array::from_iter((0..rows).map(|i| (i % 11 != 0).then_some(i as f64 * 0.25)));
    let c = Int32Array::from_iter_values((0..rows).map(|i| (i % 256) as i32));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(a), Arc::new(b), Arc::new(c)]).unwrap();
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .build();
    write_parquet(&batch, props)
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
    name: &str,
    rows: usize,
    data: &Bytes,
    proj: Option<&Projection>,
    leaves: Option<&[usize]>,
) {
    let mut group = c.benchmark_group(name);
    group.throughput(Throughput::Elements(rows as u64));
    group.bench_function(BenchmarkId::new("parkay-arrow", rows), |b| {
        b.iter(|| read_all_parkay(data.clone(), proj, None));
    });
    group.bench_function(BenchmarkId::new("arrow-rs", rows), |b| {
        b.iter(|| read_all_arrow_rs(data.clone(), leaves));
    });
    group.finish();
}

fn bench_selective_filter(c: &mut Criterion) {
    let rows = 100_000_usize;
    let data = fixture_selective_filter(rows);
    let threshold = (rows as i64) - 4_000; // 4% range * 25% ("hot") = 1% selectivity
    let parkay_proj = Projection::Names(vec!["payload".into()]);
    let parkay_filter = RowFilter::single(ColumnFilter::gt_eq("key", threshold))
        .and(ColumnFilter::eq("status", "hot"));

    let mut group = c.benchmark_group("arrow/selective_filter_1pct");
    group.throughput(Throughput::Elements(rows as u64));
    group.bench_function(BenchmarkId::new("parkay-arrow", rows), |b| {
        b.iter(|| read_all_parkay(data.clone(), Some(&parkay_proj), Some(&parkay_filter)));
    });
    group.bench_function(BenchmarkId::new("arrow-rs", rows), |b| {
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
            let row_filter = ArrowRsRowFilter::new(vec![Box::new(pred_key), Box::new(pred_status)]);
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
    group.finish();
}

fn bench_arrow_read(c: &mut Criterion) {
    bench_pair(
        c,
        "arrow/flat_numeric_zstd",
        100_000,
        &fixture_flat_numeric(100_000),
        None,
        None,
    );
    bench_pair(
        c,
        "arrow/nullable_utf8_and_view",
        100_000,
        &fixture_utf8_and_view(100_000),
        None,
        None,
    );
    bench_pair(
        c,
        "arrow/dictionary_preserved",
        100_000,
        &fixture_dictionary(100_000),
        None,
        None,
    );
    bench_pair(
        c,
        "arrow/nested_list_struct",
        25_000,
        &fixture_nested_list_struct(25_000),
        None,
        None,
    );
    let proj = Projection::Columns(vec![0, 50, 99]);
    let leaves = [0_usize, 50, 99];
    bench_pair(
        c,
        "arrow/wide_100_project_3",
        50_000,
        &fixture_wide_100(50_000),
        Some(&proj),
        Some(&leaves),
    );
    bench_selective_filter(c);
}

criterion_group!(benches, bench_arrow_read);
criterion_main!(benches);
