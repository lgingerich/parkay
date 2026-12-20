//! End-to-end Arrow write benchmarks comparing `parkay-arrow::ArrowWriter` against
//! `arrow-rs`'s `parquet::arrow::ArrowWriter` with matched compression levels.
//!
//! Run with `cargo bench -p parkay-arrow --bench arrow_write`.

#![expect(
    clippy::unwrap_used,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    reason = "benchmarks construct synthetic fixtures and unwrap invariant-checked builders"
)]

use std::hint::black_box;
use std::sync::Arc;

use arrow_array::builder::{Int32Builder, ListBuilder, StringViewBuilder, StructBuilder};
use arrow_array::{
    Array, ArrayRef, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray,
    StringViewArray,
};
use arrow_schema::{DataType, Field, Fields, Schema};
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use parkay::write::{CompatibilityProfile, Compression, PageVersion, ZstdLevel};
use parkay_arrow::{ArrowWriter as ParkayArrowWriter, ArrowWriterOptions};
use parquet::arrow::ArrowWriter as ArrowRsWriter;
use parquet::basic::{Compression as ArrowRsCompression, ZstdLevel as ArrowRsZstdLevel};
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};

fn make_numeric_batch(rows: usize) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("metric", DataType::Float64, false),
        Field::new("group_id", DataType::Int32, true),
    ]));
    let ids = Int64Array::from_iter_values((0..rows).map(|i| (i as i64) * 13 + 7));
    let metrics = Float64Array::from_iter_values((0..rows).map(|i| ((i % 10_000) as f64) * 0.01));
    let groups =
        Int32Array::from_iter((0..rows).map(|i| (i % 17 != 0).then_some((i % 256) as i32)));
    RecordBatch::try_new(
        schema,
        vec![Arc::new(ids), Arc::new(metrics), Arc::new(groups)],
    )
    .unwrap()
}

fn make_string_view_batch(rows: usize) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("dict_str", DataType::Utf8View, true),
        Field::new("plain_str", DataType::Utf8, false),
    ]));
    let dict_vals: Vec<String> = (0..128)
        .map(|i| format!("category_label_value_{i:03}"))
        .collect();
    let dict_col = StringViewArray::from_iter(
        (0..rows).map(|i| (i % 11 != 0).then(|| dict_vals[i % dict_vals.len()].as_str())),
    );
    let plain_col = StringArray::from_iter_values((0..rows).map(|i| format!("evt_{i:07}_payload")));
    RecordBatch::try_new(schema, vec![Arc::new(dict_col), Arc::new(plain_col)]).unwrap()
}

fn make_nested_list_struct_batch(rows: usize) -> RecordBatch {
    let struct_fields = Fields::from(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("tag", DataType::Utf8View, true),
    ]);
    let struct_builder = StructBuilder::new(
        struct_fields,
        vec![
            Box::new(Int32Builder::new()),
            Box::new(StringViewBuilder::new()),
        ],
    );
    let mut list_builder = ListBuilder::new(struct_builder);
    for r in 0..rows {
        if r % 9 == 0 {
            list_builder.append_null();
            continue;
        }
        let len = r % 5;
        let sb = list_builder.values();
        for j in 0..len {
            sb.field_builder::<Int32Builder>(0)
                .unwrap()
                .append_value((r * 7 + j) as i32);
            let tb = sb.field_builder::<StringViewBuilder>(1).unwrap();
            if j % 3 == 0 {
                tb.append_null();
            } else {
                tb.append_value(format!("tag_{}", (r + j) % 64));
            }
            sb.append(true);
        }
        list_builder.append(true);
    }
    let arr: ArrayRef = Arc::new(list_builder.finish());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "items",
        arr.data_type().clone(),
        true,
    )]));
    RecordBatch::try_new(schema, vec![arr]).unwrap()
}

fn bench_batch_zstd3(c: &mut Criterion, name: &str, batch: &RecordBatch) {
    let input_bytes: u64 = batch
        .columns()
        .iter()
        .map(|col| col.get_array_memory_size() as u64)
        .sum();
    let mut group = c.benchmark_group(name);
    group.throughput(Throughput::Bytes(input_bytes));
    group.bench_function("parkay_modern_zstd3", |b| {
        let mut out = Vec::with_capacity(2 * 1024 * 1024);
        b.iter(|| {
            out.clear();
            let opts = ArrowWriterOptions::from_profile(CompatibilityProfile::Modern)
                .with_page_version(PageVersion::V2)
                .with_compression(Compression::Zstd(ZstdLevel::DEFAULT));
            let mut w = ParkayArrowWriter::try_new(&mut out, batch.schema(), opts).unwrap();
            w.write(batch).unwrap();
            let meta = w.close().unwrap();
            black_box(meta.file_size());
        });
    });
    group.bench_function("arrow_rs_v2_zstd3", |b| {
        let mut out = Vec::with_capacity(2 * 1024 * 1024);
        let props = WriterProperties::builder()
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_compression(ArrowRsCompression::ZSTD(
                ArrowRsZstdLevel::try_new(3).unwrap(),
            ))
            .set_statistics_enabled(EnabledStatistics::Page)
            .build();
        b.iter(|| {
            out.clear();
            let mut w =
                ArrowRsWriter::try_new(&mut out, batch.schema(), Some(props.clone())).unwrap();
            w.write(batch).unwrap();
            let meta = w.close().unwrap();
            black_box(meta.file_metadata().num_rows());
        });
    });
    group.finish();
}

fn bench_arrow_write(c: &mut Criterion) {
    bench_batch_zstd3(c, "arrow_write_numeric_zstd3", &make_numeric_batch(100_000));
    bench_batch_zstd3(
        c,
        "arrow_write_string_view_zstd3",
        &make_string_view_batch(100_000),
    );
    bench_batch_zstd3(
        c,
        "arrow_write_nested_list_struct_zstd3",
        &make_nested_list_struct_batch(25_000),
    );
}

criterion_group!(benches, bench_arrow_write);
criterion_main!(benches);
