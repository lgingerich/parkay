//! Core Parquet writer benchmarks (`parkay::write` vs `arrow-rs` `parquet`).

#![expect(
    clippy::unwrap_used,
    reason = "benchmark setup should panic on missing or bad fixtures"
)]

use std::sync::Arc;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use parkay::schema::{LeafSpec, SchemaBuilder};
use parkay::types::{LogicalType, PhysicalType, Repetition};
use parkay::write::{
    ChunkBuffer, ColumnInput, ColumnWriter, CompatibilityProfile, Compression, Compressors,
    FileWriter, ValidityInput, ValuesInput, WriterOptions, ZstdLevel,
};
use parquet::basic::Compression as ArrowCompression;
use parquet::column::writer::ColumnWriter as ArrowColWriter;
use parquet::data_type::ByteArray;
use parquet::file::properties::{WriterProperties, WriterVersion};
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;

const ROWS: usize = 100_000;

fn bench_i64_plain_uncompressed(c: &mut Criterion) {
    let values: Vec<i64> = (0..ROWS)
        .map(|i| (i as u64).cast_signed().wrapping_mul(1_000_003))
        .collect();
    let raw_bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut group = c.benchmark_group("write_i64_plain_uncompressed");
    group.throughput(Throughput::Bytes(raw_bytes.len() as u64));

    let pk_schema = SchemaBuilder::new("root")
        .add_leaf(LeafSpec::new(
            "x",
            PhysicalType::Int64,
            Repetition::Required,
        ))
        .build()
        .unwrap();
    let pk_opts = WriterOptions::from_profile(CompatibilityProfile::Portable)
        .with_dictionary_enabled(false)
        .with_compression(Compression::Uncompressed);
    let mut compressors = Compressors::new();
    let mut col_writer = ColumnWriter::new(&pk_schema, 0, &pk_opts).unwrap();
    let mut chunk_buf = ChunkBuffer::new();
    let mut out = Vec::with_capacity(raw_bytes.len() + 4096);
    let mut bloom = Vec::new();

    group.bench_function("parkay", |b| {
        b.iter(|| {
            out.clear();
            let mut fw = FileWriter::new(pk_schema.clone(), pk_opts.clone()).unwrap();
            out.extend_from_slice(fw.magic_bytes());
            col_writer
                .begin_chunk(std::mem::take(&mut chunk_buf))
                .unwrap();
            let input = ColumnInput::required(
                ValuesInput::Fixed {
                    values: &raw_bytes,
                    value_size: 8,
                },
                ROWS as u32,
            );
            col_writer.write_batch(input, &mut compressors).unwrap();
            let finished = col_writer.finish_chunk(&mut compressors).unwrap();
            if let Some(d) = finished.dictionary_page_bytes() {
                out.extend_from_slice(d);
            }
            out.extend_from_slice(finished.data_page_bytes());
            let (meta, buf) = finished.into_parts();
            chunk_buf = buf;
            let mut rg = fw.begin_row_group(ROWS as u64).unwrap();
            rg.add_column_chunk(meta).unwrap();
            bloom.clear();
            rg.finish(&mut bloom).unwrap();
            let tail = fw.finish().unwrap();
            out.extend_from_slice(&tail);
            out.len()
        });
    });

    let arrow_schema = Arc::new(parse_message_type("message root { REQUIRED INT64 x; }").unwrap());
    let arrow_props = Arc::new(
        WriterProperties::builder()
            .set_writer_version(WriterVersion::PARQUET_1_0)
            .set_dictionary_enabled(false)
            .set_compression(ArrowCompression::UNCOMPRESSED)
            .build(),
    );
    group.bench_function("arrow_rs", |b| {
        b.iter(|| {
            let mut sink = Vec::with_capacity(raw_bytes.len() + 4096);
            let mut writer = SerializedFileWriter::new(
                &mut sink,
                Arc::clone(&arrow_schema),
                Arc::clone(&arrow_props),
            )
            .unwrap();
            let mut rg = writer.next_row_group().unwrap();
            if let Some(mut col) = rg.next_column().unwrap() {
                if let ArrowColWriter::Int64ColumnWriter(w) = col.untyped() {
                    w.write_batch(&values, None, None).unwrap();
                }
                col.close().unwrap();
            }
            rg.close().unwrap();
            writer.close().unwrap();
            sink.len()
        });
    });
    group.finish();
}

fn bench_string_dict_zstd(c: &mut Criterion) {
    let mut raw_values = Vec::new();
    let mut raw_offsets = Vec::with_capacity((ROWS + 1) * 4);
    raw_offsets.extend_from_slice(&0_i32.to_le_bytes());
    let mut arrow_vals = Vec::with_capacity(ROWS);
    for i in 0..ROWS {
        let s = format!("category-region-{:04}", i % 512);
        raw_values.extend_from_slice(s.as_bytes());
        raw_offsets.extend_from_slice(&(raw_values.len() as u32).cast_signed().to_le_bytes());
        arrow_vals.push(ByteArray::from(s.as_str()));
    }

    let mut group = c.benchmark_group("write_string_dict_zstd");
    group.throughput(Throughput::Bytes(raw_values.len() as u64));

    let pk_schema = SchemaBuilder::new("root")
        .add_leaf(
            LeafSpec::new("cat", PhysicalType::ByteArray, Repetition::Optional)
                .with_logical_type(LogicalType::String),
        )
        .build()
        .unwrap();
    let pk_opts = WriterOptions::from_profile(CompatibilityProfile::Modern)
        .with_compression(Compression::Zstd(ZstdLevel::DEFAULT))
        .with_validate_utf8(false);
    let mut compressors = Compressors::new();
    let mut col_writer = ColumnWriter::new(&pk_schema, 0, &pk_opts).unwrap();
    let mut chunk_buf = ChunkBuffer::new();
    let mut out = Vec::with_capacity(256 * 1024);
    let mut bloom = Vec::new();

    group.bench_function("parkay", |b| {
        b.iter(|| {
            out.clear();
            let mut fw = FileWriter::new(pk_schema.clone(), pk_opts.clone()).unwrap();
            out.extend_from_slice(fw.magic_bytes());
            col_writer
                .begin_chunk(std::mem::take(&mut chunk_buf))
                .unwrap();
            let input = ColumnInput::nullable(
                ValuesInput::ByteArray32 {
                    values: &raw_values,
                    offsets: &raw_offsets,
                },
                ValidityInput::AllValid,
                ROWS as u32,
            );
            col_writer.write_batch(input, &mut compressors).unwrap();
            let finished = col_writer.finish_chunk(&mut compressors).unwrap();
            if let Some(d) = finished.dictionary_page_bytes() {
                out.extend_from_slice(d);
            }
            out.extend_from_slice(finished.data_page_bytes());
            let (meta, buf) = finished.into_parts();
            chunk_buf = buf;
            let mut rg = fw.begin_row_group(ROWS as u64).unwrap();
            rg.add_column_chunk(meta).unwrap();
            bloom.clear();
            rg.finish(&mut bloom).unwrap();
            let tail = fw.finish().unwrap();
            out.extend_from_slice(&tail);
            out.len()
        });
    });

    let arrow_schema =
        Arc::new(parse_message_type("message root { OPTIONAL BYTE_ARRAY cat (UTF8); }").unwrap());
    let arrow_props = Arc::new(
        WriterProperties::builder()
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_compression(ArrowCompression::ZSTD(parquet::basic::ZstdLevel::default()))
            .build(),
    );
    let def_levels = vec![1_i16; ROWS];
    group.bench_function("arrow_rs", |b| {
        b.iter(|| {
            let mut sink = Vec::with_capacity(256 * 1024);
            let mut writer = SerializedFileWriter::new(
                &mut sink,
                Arc::clone(&arrow_schema),
                Arc::clone(&arrow_props),
            )
            .unwrap();
            let mut rg = writer.next_row_group().unwrap();
            if let Some(mut col) = rg.next_column().unwrap() {
                if let ArrowColWriter::ByteArrayColumnWriter(w) = col.untyped() {
                    w.write_batch(&arrow_vals, Some(&def_levels), None).unwrap();
                }
                col.close().unwrap();
            }
            rg.close().unwrap();
            writer.close().unwrap();
            sink.len()
        });
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_i64_plain_uncompressed,
    bench_string_dict_zstd
);
criterion_main!(benches);
