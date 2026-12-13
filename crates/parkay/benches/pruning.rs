//! Benchmarks for Step 5a (page index & Bloom filter decoding/probing/pruning),
//! Step 5b (`ColumnReader::read_selected`, `ColumnReader::filter`, and `*_indexed`),
//! and an end-to-end 5-column filtered scan comparing Parkay against `arrow-rs`.
//!
//! Run with `cargo xtask bench --bench pruning` or `cargo bench --bench pruning`.

#![expect(
    clippy::unwrap_used,
    reason = "benchmark setup should panic on missing or bad fixtures"
)]
#![expect(
    clippy::too_many_lines,
    reason = "benchmark setup and criterion group registration"
)]

use std::hint::black_box;
use std::sync::Arc;

use bytes::Bytes;
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use parkay::Limits;
use parkay::column::{
    AncestorOutput, Chunk, ChunkBytes, Codecs, ColumnOutput, ColumnReader, ReadOptions,
    RowSelection, RowSelectionMut, ValuesLayout,
};
use parkay::metadata::{ChunkFacts, ChunkSlot, Columns, Opened, Request, Schema, open};
use parkay::pruning::{
    BloomFilter, ColumnIndex, ColumnPruner, OffsetIndex, PageSelection, Predicate, PruneResult,
    Value,
};
use parquet::basic::{Compression, Encoding, Type as ArrowType};
use parquet::bloom_filter::Sbbf;
use parquet::column::reader::get_typed_column_reader;
use parquet::data_type::{BoolType, ByteArray, ByteArrayType, DoubleType, Int64Type};
use parquet::file::metadata::{PageIndexPolicy, ParquetMetaDataReader};
use parquet::file::page_index::column_index::ColumnIndexMetaData;
use parquet::file::page_index::index_reader::{decode_column_index, decode_offset_index};
use parquet::file::properties::{WriterProperties, WriterVersion};
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;
use parquet::schema::types::ColumnPath;

// ---------------------------------------------------------------------------
// Deterministic PRNG (splitmix64) & mask generators
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    const fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    const fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
}

/// Builds a selection bitmask with `rows` bits where `predicate(row_index)` sets bit `1`.
fn build_mask(rows: u32, mut predicate: impl FnMut(usize) -> bool) -> Vec<u8> {
    let mut bytes = vec![0_u8; (rows as usize).div_ceil(8)];
    for r in 0..rows as usize {
        if predicate(r) {
            bytes[r >> 3] |= 1_u8 << (r & 7);
        }
    }
    bytes
}

// ---------------------------------------------------------------------------
// Parquet file fixture builders
// ---------------------------------------------------------------------------

struct OpenedChunk {
    bytes: Vec<u8>,
    schema: Schema,
    chunk: Chunk,
    row_count: u32,
}

fn open_single_column(bytes: Vec<u8>) -> OpenedChunk {
    let limits = Limits::default();
    let Opened::File {
        schema: Some(schema),
        metadata,
    } = open(&bytes, bytes.len() as u64, &limits, None).unwrap()
    else {
        panic!("expected complete file");
    };
    let request = Request::new(Columns::All, 0..1).with_location();
    let mut facts = ChunkFacts::new();
    metadata.extract(&request, &mut facts).unwrap();
    let slot = ChunkSlot {
        row_group: 0,
        column: 0,
    };
    let chunk = Chunk::new(schema.column(0).unwrap(), facts.location(slot).unwrap()).unwrap();
    let row_count = u32::try_from(metadata.row_group_row_count(0).unwrap()).unwrap();
    OpenedChunk {
        bytes,
        schema,
        chunk,
        row_count,
    }
}

/// Writes a 2-column file (`c_i64: INT64`, `c_bytes: BYTE_ARRAY`) with ~1,000 pages each,
/// returning the raw `OffsetIndex` bytes, `ColumnIndex` bytes (`INT64` & `BYTE_ARRAY`), row
/// group row count, schema, and `created_by`.
struct IndexFixture {
    offset_index_bytes: Vec<u8>,
    column_index_i64_bytes: Vec<u8>,
    column_index_bytes_bytes: Vec<u8>,
    row_group_row_count: u64,
    schema: Schema,
    created_by: Option<String>,
}

fn build_index_fixture() -> IndexFixture {
    let schema_str = "
        message schema {
            REQUIRED INT64 c_i64;
            REQUIRED BYTE_ARRAY c_bytes;
        }
    ";
    let schema = Arc::new(parse_message_type(schema_str).unwrap());
    // 1,000 pages * 100 rows/page = 100,000 rows; small data_page_size_limit forces ~1,000 pages.
    let props = Arc::new(
        WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_data_page_size_limit(800)
            .set_write_batch_size(100)
            .build(),
    );

    let mut buf = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut buf, schema, props).unwrap();
    let mut rg = writer.next_row_group().unwrap();

    let total_rows = 100_000_u32;
    let i64_vals: Vec<i64> = (0..i64::from(total_rows)).map(|i| i * 10).collect();
    {
        let mut col = rg.next_column().unwrap().unwrap();
        let parquet::column::writer::ColumnWriter::Int64ColumnWriter(w) = col.untyped() else {
            panic!("expected Int64ColumnWriter");
        };
        w.write_batch(&i64_vals, None, None).unwrap();
        col.close().unwrap();
    }

    let str_vals: Vec<ByteArray> = (0..total_rows as usize)
        .map(|i| ByteArray::from(format!("key-{i:08}").into_bytes()))
        .collect();
    {
        let mut col = rg.next_column().unwrap().unwrap();
        let parquet::column::writer::ColumnWriter::ByteArrayColumnWriter(w) = col.untyped() else {
            panic!("expected ByteArrayColumnWriter");
        };
        w.write_batch(&str_vals, None, None).unwrap();
        col.close().unwrap();
    }

    rg.close().unwrap();
    writer.close().unwrap();

    let limits = Limits::default();
    let Opened::File {
        schema: Some(parkay_schema),
        metadata,
    } = open(&buf, buf.len() as u64, &limits, None).unwrap()
    else {
        panic!("expected complete file");
    };
    let request = Request::new(Columns::All, 0..1).with_page_index_locations();
    let mut facts = ChunkFacts::new();
    metadata.extract(&request, &mut facts).unwrap();

    let loc_i64 = facts
        .page_index_locations(ChunkSlot {
            row_group: 0,
            column: 0,
        })
        .unwrap();
    let oi_range = loc_i64.offset_index().unwrap();
    let ci_i64_range = loc_i64.column_index().unwrap();

    let loc_bytes = facts
        .page_index_locations(ChunkSlot {
            row_group: 0,
            column: 1,
        })
        .unwrap();
    let ci_bytes_range = loc_bytes.column_index().unwrap();

    IndexFixture {
        offset_index_bytes: buf[oi_range.offset() as usize..oi_range.end() as usize].to_vec(),
        column_index_i64_bytes: buf[ci_i64_range.offset() as usize..ci_i64_range.end() as usize]
            .to_vec(),
        column_index_bytes_bytes: buf
            [ci_bytes_range.offset() as usize..ci_bytes_range.end() as usize]
            .to_vec(),
        row_group_row_count: metadata.row_group_row_count(0).unwrap(),
        schema: parkay_schema,
        created_by: metadata.created_by().unwrap().map(str::to_owned),
    }
}

/// Builds a 64 KiB SBBF Bloom filter (header + bitset) via `SerializedFileWriter`,
/// returning both the raw header+bitset slice and the bitset-only slice (for `arrow-rs` `Sbbf`).
struct BloomFixture {
    full_bytes: Vec<u8>,
    bitset_bytes: Vec<u8>,
    i64_probes: Vec<i64>,
    byte_probes: Vec<Vec<u8>>,
}

fn build_bloom_fixture() -> BloomFixture {
    let schema_str = "
        message schema {
            REQUIRED INT64 k;
        }
    ";
    let schema = Arc::new(parse_message_type(schema_str).unwrap());
    // Target ~64 KiB SBBF: 65,536 bytes => ~524k bits => NDV ~50,000 at fpp 0.01.
    let props = Arc::new(
        WriterProperties::builder()
            .set_bloom_filter_enabled(true)
            .set_bloom_filter_max_ndv(50_000)
            .set_bloom_filter_fpp(0.01)
            .build(),
    );

    let mut buf = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut buf, schema, props).unwrap();
    let mut rg = writer.next_row_group().unwrap();
    let vals: Vec<i64> = (0..50_000_i64).collect();
    {
        let mut col = rg.next_column().unwrap().unwrap();
        let parquet::column::writer::ColumnWriter::Int64ColumnWriter(w) = col.untyped() else {
            panic!("expected Int64ColumnWriter");
        };
        w.write_batch(&vals, None, None).unwrap();
        col.close().unwrap();
    }
    rg.close().unwrap();
    writer.close().unwrap();

    let limits = Limits::default();
    let Opened::File { metadata, .. } = open(&buf, buf.len() as u64, &limits, None).unwrap() else {
        panic!("expected complete file");
    };
    let request = Request::new(Columns::All, 0..1).with_bloom_filter_locations();
    let mut facts = ChunkFacts::new();
    metadata.extract(&request, &mut facts).unwrap();
    let loc = facts
        .bloom_filter_location(ChunkSlot {
            row_group: 0,
            column: 0,
        })
        .unwrap();
    let start = loc.offset() as usize;
    let end = start + loc.size().unwrap() as usize;
    let full_bytes = buf[start..end].to_vec();
    let header = parkay::pruning::BloomFilterHeader::decode(&full_bytes, &limits).unwrap();
    let bitset_bytes = full_bytes[header.header_size() as usize..].to_vec();

    let mut rng = Rng::new(0xB100_1234);
    let i64_probes: Vec<i64> = (0..10_000)
        .map(|i| {
            if i % 2 == 0 {
                (rng.next_u64() % 50_000).cast_signed()
            } else {
                (1_000_000 + rng.next_u64() % 1_000_000).cast_signed()
            }
        })
        .collect();
    let byte_probes: Vec<Vec<u8>> = (0..10_000)
        .map(|i| format!("probe-value-{i:06}-payload").into_bytes())
        .collect();

    BloomFixture {
        full_bytes,
        bitset_bytes,
        i64_probes,
        byte_probes,
    }
}

fn build_int32_file(
    rows: usize,
    page_size_limit: usize,
    dict: bool,
    encoding: Encoding,
    v2: bool,
    compression: Compression,
    nullable: bool,
) -> OpenedChunk {
    let schema_str = if nullable {
        "message schema { OPTIONAL INT32 x; }"
    } else {
        "message schema { REQUIRED INT32 x; }"
    };
    let schema = Arc::new(parse_message_type(schema_str).unwrap());
    let mut builder = WriterProperties::builder()
        .set_dictionary_enabled(dict)
        .set_data_page_size_limit(page_size_limit)
        .set_write_batch_size(1024)
        .set_compression(compression);
    if !dict {
        builder = builder.set_encoding(encoding);
    }
    if v2 {
        builder = builder.set_writer_version(WriterVersion::PARQUET_2_0);
    }
    let props = Arc::new(builder.build());

    let mut rng = Rng::new(0x1320_ABCD);
    let mut vals = Vec::with_capacity(rows);
    let mut defs = if nullable {
        Vec::with_capacity(rows)
    } else {
        Vec::new()
    };

    for i in 0..rows {
        if nullable {
            if i % 4 == 0 {
                defs.push(0_i16);
                continue;
            }
            defs.push(1_i16);
        }
        let v = if dict {
            (rng.next_u32() % 64).cast_signed()
        } else if encoding == Encoding::DELTA_BINARY_PACKED {
            (i as u32)
                .cast_signed()
                .wrapping_mul(3)
                .wrapping_add((rng.next_u32() % 7).cast_signed())
        } else {
            (rng.next_u32() % 100_000).cast_signed()
        };
        vals.push(v);
    }

    let mut buf = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut buf, schema, props).unwrap();
    let mut rg = writer.next_row_group().unwrap();
    {
        let mut col = rg.next_column().unwrap().unwrap();
        let parquet::column::writer::ColumnWriter::Int32ColumnWriter(w) = col.untyped() else {
            panic!("expected Int32ColumnWriter");
        };
        let def_slice = if nullable {
            Some(defs.as_slice())
        } else {
            None
        };
        w.write_batch(&vals, def_slice, None).unwrap();
        col.close().unwrap();
    }
    rg.close().unwrap();
    writer.close().unwrap();

    open_single_column(buf)
}

fn build_int64_plain_file(rows: usize, page_size_limit: usize) -> OpenedChunk {
    let schema = Arc::new(parse_message_type("message schema { REQUIRED INT64 x; }").unwrap());
    let props = Arc::new(
        WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_encoding(Encoding::PLAIN)
            .set_data_page_size_limit(page_size_limit)
            .set_write_batch_size(1024)
            .set_compression(Compression::UNCOMPRESSED)
            .build(),
    );

    let mut rng = Rng::new(0x1640_ABCD);
    let mut vals = Vec::with_capacity(rows);
    for _ in 0..rows {
        vals.push(i64::from((rng.next_u32() % 100_000).cast_signed()));
    }

    let mut buf = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut buf, schema, props).unwrap();
    let mut rg = writer.next_row_group().unwrap();
    {
        let mut col = rg.next_column().unwrap().unwrap();
        let parquet::column::writer::ColumnWriter::Int64ColumnWriter(w) = col.untyped() else {
            panic!("expected Int64ColumnWriter");
        };
        w.write_batch(&vals, None, None).unwrap();
        col.close().unwrap();
    }
    rg.close().unwrap();
    writer.close().unwrap();

    open_single_column(buf)
}

fn build_byte_array_file(rows: usize, dict: bool, page_size_limit: usize) -> OpenedChunk {
    let schema_str = "message schema { REQUIRED BYTE_ARRAY s (UTF8); }";
    let schema = Arc::new(parse_message_type(schema_str).unwrap());
    let props = Arc::new(
        WriterProperties::builder()
            .set_dictionary_enabled(dict)
            .set_data_page_size_limit(page_size_limit)
            .set_write_batch_size(1024)
            .build(),
    );

    let mut rng = Rng::new(0xBA7E_5678);
    let vocab: Vec<ByteArray> = (0..64)
        .map(|i| ByteArray::from(format!("category-{i:03}-item").into_bytes()))
        .collect();
    let vals: Vec<ByteArray> = if dict {
        (0..rows)
            .map(|_| vocab[(rng.next_u32() as usize) % vocab.len()].clone())
            .collect()
    } else {
        (0..rows)
            .map(|i| {
                ByteArray::from(format!("val-{:06}-{}", i, rng.next_u32() % 1000).into_bytes())
            })
            .collect()
    };

    let mut buf = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut buf, schema, props).unwrap();
    let mut rg = writer.next_row_group().unwrap();
    {
        let mut col = rg.next_column().unwrap().unwrap();
        let parquet::column::writer::ColumnWriter::ByteArrayColumnWriter(w) = col.untyped() else {
            panic!("expected ByteArrayColumnWriter");
        };
        w.write_batch(&vals, None, None).unwrap();
        col.close().unwrap();
    }
    rg.close().unwrap();
    writer.close().unwrap();

    open_single_column(buf)
}

fn build_list_int32_file(rows: usize) -> OpenedChunk {
    let schema_str = "
        message schema {
            REQUIRED group items (LIST) {
                REPEATED group list {
                    REQUIRED INT32 element;
                }
            }
        }
    ";
    let schema = Arc::new(parse_message_type(schema_str).unwrap());
    let props = Arc::new(
        WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_data_page_size_limit(32 * 1024)
            .set_write_batch_size(1024)
            .build(),
    );

    let mut rng = Rng::new(0x1157_9ABC);
    let mut vals = Vec::with_capacity(rows * 3);
    let mut defs = Vec::with_capacity(rows * 3);
    let mut reps = Vec::with_capacity(rows * 3);

    for _ in 0..rows {
        let len = (rng.next_u32() % 5) as usize; // 0..=4 elements per list
        if len == 0 {
            defs.push(0_i16);
            reps.push(0_i16);
        } else {
            for j in 0..len {
                vals.push(rng.next_u32().cast_signed());
                defs.push(1_i16);
                reps.push(i16::from(j != 0));
            }
        }
    }

    let mut buf = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut buf, schema, props).unwrap();
    let mut rg = writer.next_row_group().unwrap();
    {
        let mut col = rg.next_column().unwrap().unwrap();
        let parquet::column::writer::ColumnWriter::Int32ColumnWriter(w) = col.untyped() else {
            panic!("expected Int32ColumnWriter");
        };
        w.write_batch(&vals, Some(&defs), Some(&reps)).unwrap();
        col.close().unwrap();
    }
    rg.close().unwrap();
    writer.close().unwrap();

    open_single_column(buf)
}

/// Realistic 5-column Parquet file (500k rows, `LZ4_RAW`, with `OffsetIndex`, `ColumnIndex`,
/// and `BloomFilter`) for the end-to-end filtered scan benchmark.
struct E2eFixture {
    bytes: Vec<u8>,
    row_count: u32,
    target_category: &'static str,
    min_price: f64,
    expected_selected: u32,
}

fn build_e2e_fixture() -> E2eFixture {
    let schema_str = "
        message schema {
            REQUIRED INT64 id;
            REQUIRED BYTE_ARRAY category (UTF8);
            REQUIRED DOUBLE price;
            REQUIRED BOOLEAN flag;
            OPTIONAL BYTE_ARRAY payload (UTF8);
        }
    ";
    let schema = Arc::new(parse_message_type(schema_str).unwrap());
    let props = Arc::new(
        WriterProperties::builder()
            .set_compression(Compression::LZ4_RAW)
            .set_data_page_size_limit(32 * 1024)
            .set_write_batch_size(1024)
            .set_column_dictionary_enabled(ColumnPath::from("id"), false)
            .set_column_encoding(ColumnPath::from("id"), Encoding::DELTA_BINARY_PACKED)
            .set_column_dictionary_enabled(ColumnPath::from("category"), true)
            .set_column_bloom_filter_enabled(ColumnPath::from("category"), true)
            .set_column_dictionary_enabled(ColumnPath::from("price"), false)
            .set_column_encoding(ColumnPath::from("price"), Encoding::PLAIN)
            .set_column_dictionary_enabled(ColumnPath::from("flag"), false)
            .set_column_encoding(ColumnPath::from("flag"), Encoding::RLE)
            .set_column_dictionary_enabled(ColumnPath::from("payload"), false)
            .set_column_encoding(ColumnPath::from("payload"), Encoding::PLAIN)
            .build(),
    );

    let rows = 500_000_u32;
    let target_category = "electronics";
    let min_price = 500.0_f64;

    let categories: [&str; 10] = [
        "books",
        "clothing",
        "electronics",
        "furniture",
        "garden",
        "grocery",
        "health",
        "sports",
        "tools",
        "toys",
    ];
    let cat_ba: Vec<ByteArray> = categories
        .iter()
        .map(|s| ByteArray::from(s.as_bytes().to_vec()))
        .collect();

    let mut rng = Rng::new(0xE2E0_2026);
    let rows_usize = rows as usize;
    let mut ids = Vec::with_capacity(rows_usize);
    let mut cats = Vec::with_capacity(rows_usize);
    let mut prices = Vec::with_capacity(rows_usize);
    let mut flags = Vec::with_capacity(rows_usize);
    let mut payloads = Vec::with_capacity(rows_usize);
    let mut payload_defs = Vec::with_capacity(rows_usize);

    let mut expected_selected = 0_u32;

    for i in 0..rows {
        ids.push(1_000_000_i64 + i64::from(i));

        let cat_idx = (rng.next_u32() as usize) % categories.len(); // 10% match "electronics"
        cats.push(cat_ba[cat_idx].clone());

        // Price trends linearly with row index + small jitter so the first half of pages
        // have max < 500.0 and are completely pruned by ColumnIndex, while the second half
        // has prices > 500.0 => ~10% * ~50% = ~5% overall selectivity!
        let base_price = f64::from(i) * (1000.0 / f64::from(rows));
        let jitter = f64::from(rng.next_u32() % 20) - 10.0;
        let price = (base_price + jitter).max(0.0);
        prices.push(price);

        flags.push((rng.next_u32() & 1) == 1);

        if rng.next_u32().is_multiple_of(5) {
            payload_defs.push(0_i16);
        } else {
            payload_defs.push(1_i16);
            payloads.push(ByteArray::from(
                format!("item-{i:06}-desc-{}", rng.next_u32() % 1000).into_bytes(),
            ));
        }

        if cat_idx == 2 && price > min_price {
            expected_selected += 1;
        }
    }

    let mut buf = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut buf, schema, props).unwrap();
    let mut rg = writer.next_row_group().unwrap();

    // 0: id
    {
        let mut col = rg.next_column().unwrap().unwrap();
        let parquet::column::writer::ColumnWriter::Int64ColumnWriter(w) = col.untyped() else {
            panic!("expected Int64ColumnWriter");
        };
        w.write_batch(&ids, None, None).unwrap();
        col.close().unwrap();
    }
    // 1: category
    {
        let mut col = rg.next_column().unwrap().unwrap();
        let parquet::column::writer::ColumnWriter::ByteArrayColumnWriter(w) = col.untyped() else {
            panic!("expected ByteArrayColumnWriter");
        };
        w.write_batch(&cats, None, None).unwrap();
        col.close().unwrap();
    }
    // 2: price
    {
        let mut col = rg.next_column().unwrap().unwrap();
        let parquet::column::writer::ColumnWriter::DoubleColumnWriter(w) = col.untyped() else {
            panic!("expected DoubleColumnWriter");
        };
        w.write_batch(&prices, None, None).unwrap();
        col.close().unwrap();
    }
    // 3: flag
    {
        let mut col = rg.next_column().unwrap().unwrap();
        let parquet::column::writer::ColumnWriter::BoolColumnWriter(w) = col.untyped() else {
            panic!("expected BoolColumnWriter");
        };
        w.write_batch(&flags, None, None).unwrap();
        col.close().unwrap();
    }
    // 4: payload
    {
        let mut col = rg.next_column().unwrap().unwrap();
        let parquet::column::writer::ColumnWriter::ByteArrayColumnWriter(w) = col.untyped() else {
            panic!("expected ByteArrayColumnWriter");
        };
        w.write_batch(&payloads, Some(&payload_defs), None).unwrap();
        col.close().unwrap();
    }

    rg.close().unwrap();
    writer.close().unwrap();

    E2eFixture {
        bytes: buf,
        row_count: rows,
        target_category,
        min_price,
        expected_selected,
    }
}

// ---------------------------------------------------------------------------
// Step 5a Benchmarks: Index decoding, Bloom probing, Page pruning
// ---------------------------------------------------------------------------

fn bench_step5a(c: &mut Criterion) {
    let idx_fix = build_index_fixture();
    let limits = Limits::default();

    // 1. OffsetIndex decode (1,000 pages)
    {
        let mut group = c.benchmark_group("pruning_offset_index");
        group.throughput(Throughput::Bytes(idx_fix.offset_index_bytes.len() as u64));

        let mut offset_index = OffsetIndex::new();
        group.bench_function("decode", |b| {
            b.iter(|| {
                offset_index
                    .decode(
                        black_box(&idx_fix.offset_index_bytes),
                        idx_fix.row_group_row_count,
                        &limits,
                    )
                    .unwrap();
                black_box(offset_index.page_count())
            });
        });

        group.bench_function("arrow_decode", |b| {
            b.iter(|| {
                let decoded = decode_offset_index(black_box(&idx_fix.offset_index_bytes)).unwrap();
                black_box(decoded.page_locations().len())
            });
        });
        group.finish();
    }

    // 2. ColumnIndex decode (1,000 pages, INT64 and BYTE_ARRAY)
    {
        let mut group = c.benchmark_group("pruning_column_index");
        let mut column_index = ColumnIndex::new();

        group.throughput(Throughput::Bytes(
            idx_fix.column_index_i64_bytes.len() as u64
        ));
        group.bench_function("decode_int64", |b| {
            b.iter(|| {
                column_index
                    .decode(black_box(&idx_fix.column_index_i64_bytes), &limits)
                    .unwrap();
                black_box(column_index.page_count())
            });
        });
        group.bench_function("arrow_decode_int64", |b| {
            b.iter(|| {
                let decoded = decode_column_index(
                    black_box(&idx_fix.column_index_i64_bytes),
                    ArrowType::INT64,
                )
                .unwrap();
                let ColumnIndexMetaData::INT64(idx) = decoded else {
                    panic!("expected INT64 column index");
                };
                black_box(idx.num_pages())
            });
        });

        group.throughput(Throughput::Bytes(
            idx_fix.column_index_bytes_bytes.len() as u64
        ));
        group.bench_function("decode_byte_array", |b| {
            b.iter(|| {
                column_index
                    .decode(black_box(&idx_fix.column_index_bytes_bytes), &limits)
                    .unwrap();
                black_box(column_index.page_count())
            });
        });
        group.bench_function("arrow_decode_byte_array", |b| {
            b.iter(|| {
                let decoded = decode_column_index(
                    black_box(&idx_fix.column_index_bytes_bytes),
                    ArrowType::BYTE_ARRAY,
                )
                .unwrap();
                let ColumnIndexMetaData::BYTE_ARRAY(idx) = decoded else {
                    panic!("expected BYTE_ARRAY column index");
                };
                black_box(idx.num_pages())
            });
        });
        group.finish();
    }

    // 3. Bloom filter probing (10,000 probes on 64 KiB SBBF)
    {
        let bloom_fix = build_bloom_fixture();
        let parkay_bloom = BloomFilter::decode(&bloom_fix.full_bytes, &limits).unwrap();
        let arrow_sbbf = Sbbf::new(&bloom_fix.bitset_bytes);

        let mut group = c.benchmark_group("pruning_bloom");
        group.throughput(Throughput::Elements(bloom_fix.i64_probes.len() as u64));

        group.bench_function("probe_i64", |b| {
            b.iter(|| {
                let mut hits = 0_u32;
                for &v in black_box(&bloom_fix.i64_probes) {
                    if parkay_bloom.might_contain_i64(v) {
                        hits += 1;
                    }
                }
                black_box(hits)
            });
        });
        group.bench_function("arrow_probe_i64", |b| {
            b.iter(|| {
                let mut hits = 0_u32;
                for &v in black_box(&bloom_fix.i64_probes) {
                    if arrow_sbbf.check(&v) {
                        hits += 1;
                    }
                }
                black_box(hits)
            });
        });

        group.throughput(Throughput::Elements(bloom_fix.byte_probes.len() as u64));
        group.bench_function("probe_bytes", |b| {
            b.iter(|| {
                let mut hits = 0_u32;
                for v in black_box(&bloom_fix.byte_probes) {
                    if parkay_bloom.might_contain_bytes(v) {
                        hits += 1;
                    }
                }
                black_box(hits)
            });
        });
        group.bench_function("arrow_probe_bytes", |b| {
            b.iter(|| {
                let mut hits = 0_u32;
                for v in black_box(&bloom_fix.byte_probes) {
                    if arrow_sbbf.check(v.as_slice()) {
                        hits += 1;
                    }
                }
                black_box(hits)
            });
        });
        group.finish();
    }

    // 4. ColumnPruner::prune_pages over 1,000 pages (Between and In(100))
    {
        let mut oi = OffsetIndex::new();
        oi.decode(
            &idx_fix.offset_index_bytes,
            idx_fix.row_group_row_count,
            &limits,
        )
        .unwrap();
        let mut ci = ColumnIndex::new();
        ci.decode(&idx_fix.column_index_i64_bytes, &limits).unwrap();

        let node = idx_fix.schema.column(0).unwrap();
        let pruner = ColumnPruner::new(node, None, idx_fix.created_by.as_deref());
        let mut page_sel = PageSelection::new();

        let between_pred = Predicate::Between {
            low: Value::Int64(250_000),
            high: Value::Int64(350_000),
        };
        let in_values: Vec<Value<'_>> = (0..100_i64).map(|i| Value::Int64(i * 9_731)).collect();
        let in_pred = Predicate::In(&in_values);

        let mut group = c.benchmark_group("pruning_pages");
        group.throughput(Throughput::Elements(u64::from(ci.page_count())));

        group.bench_function("between_1000", |b| {
            b.iter(|| {
                pruner
                    .prune_pages(
                        &ci,
                        &oi,
                        idx_fix.row_group_row_count,
                        black_box(&between_pred),
                        &mut page_sel,
                    )
                    .unwrap();
                black_box(page_sel.results().len())
            });
        });

        group.bench_function("in_100_1000", |b| {
            b.iter(|| {
                pruner
                    .prune_pages(
                        &ci,
                        &oi,
                        idx_fix.row_group_row_count,
                        black_box(&in_pred),
                        &mut page_sel,
                    )
                    .unwrap();
                black_box(page_sel.results().len())
            });
        });
        group.finish();
    }
}

// ---------------------------------------------------------------------------
// Step 5b Benchmarks: read_selected & filter
// ---------------------------------------------------------------------------

fn run_read_selected_fixed(
    opened: &OpenedChunk,
    mask: &[u8],
    reader: &mut ColumnReader,
    codecs: &mut Codecs,
    values: &mut [u8],
) -> u32 {
    let limits = Limits::default();
    reader.begin(&opened.chunk, &limits, ReadOptions::new());
    let selection = RowSelection::new(mask, opened.row_count).unwrap();
    let mut output = ColumnOutput::new(values);
    let progress = reader
        .read_selected(
            ChunkBytes::new(&opened.bytes, 0),
            codecs,
            selection,
            &mut output,
        )
        .unwrap();
    debug_assert_eq!(progress.rows_consumed(), opened.row_count);
    progress.rows_written()
}

fn run_read_selected_variable(
    opened: &OpenedChunk,
    mask: &[u8],
    reader: &mut ColumnReader,
    codecs: &mut Codecs,
    values: &mut [u8],
    offsets: &mut [u8],
) -> u32 {
    let limits = Limits::default();
    reader.begin(&opened.chunk, &limits, ReadOptions::new());
    let selection = RowSelection::new(mask, opened.row_count).unwrap();
    let mut output = ColumnOutput::new(values).with_offsets(offsets);
    let progress = reader
        .read_selected(
            ChunkBytes::new(&opened.bytes, 0),
            codecs,
            selection,
            &mut output,
        )
        .unwrap();
    debug_assert_eq!(progress.rows_consumed(), opened.row_count);
    progress.rows_written()
}

fn run_read_selected_list(
    opened: &OpenedChunk,
    mask: &[u8],
    reader: &mut ColumnReader,
    codecs: &mut Codecs,
    values: &mut [u8],
    list_offsets: &mut [u8],
) -> u32 {
    let limits = Limits::default();
    reader.begin(&opened.chunk, &limits, ReadOptions::new());
    let list_node = opened.schema.column(0).unwrap().parent().unwrap();
    let mut ancestors = [AncestorOutput::offsets(list_node, list_offsets)];
    let selection = RowSelection::new(mask, opened.row_count).unwrap();
    let mut output = ColumnOutput::new(values).with_ancestors(&mut ancestors);
    let progress = reader
        .read_selected(
            ChunkBytes::new(&opened.bytes, 0),
            codecs,
            selection,
            &mut output,
        )
        .unwrap();
    debug_assert_eq!(progress.rows_consumed(), opened.row_count);
    progress.rows_written()
}

fn bench_step5b_select(c: &mut Criterion) {
    // 1. select_int32_plain: 1M rows, ~200 pages (5,000 rows/page = 20 KB/page)
    {
        let opened = build_int32_file(
            1_000_000,
            20_000,
            false,
            Encoding::PLAIN,
            false,
            Compression::UNCOMPRESSED,
            false,
        );
        let masks = [
            (
                "1pct_sparse",
                build_mask(opened.row_count, |r| r.is_multiple_of(100)),
            ),
            (
                "10pct_sparse",
                build_mask(opened.row_count, |r| (r % 100) < 10),
            ),
            (
                "50pct_fragmented",
                build_mask(opened.row_count, |r| (r & 1) == 0),
            ),
            (
                "90pct_dense",
                build_mask(opened.row_count, |r| !r.is_multiple_of(10)),
            ),
        ];

        let mut reader = ColumnReader::new();
        let mut codecs = Codecs::new();
        let mut values = vec![0_u8; opened.row_count as usize * 4];

        let mut group = c.benchmark_group("pruning_select_int32_plain");
        group.throughput(Throughput::Elements(u64::from(opened.row_count)));
        for (name, mask) in &masks {
            group.bench_function(*name, |b| {
                b.iter(|| {
                    black_box(run_read_selected_fixed(
                        &opened,
                        black_box(mask),
                        &mut reader,
                        &mut codecs,
                        &mut values,
                    ))
                });
            });
        }
        group.finish();
    }

    // 1b. select_int64_plain: 1M rows, 40 KB pages (5000 rows/page)
    {
        let opened = build_int64_plain_file(1_000_000, 40_000);
        let masks = [
            (
                "50pct_fragmented",
                build_mask(opened.row_count, |r| (r & 1) == 0),
            ),
            (
                "90pct_dense",
                build_mask(opened.row_count, |r| !r.is_multiple_of(10)),
            ),
        ];

        let mut reader = ColumnReader::new();
        let mut codecs = Codecs::new();
        let mut values = vec![0_u8; opened.row_count as usize * 8];

        let mut group = c.benchmark_group("pruning_select_int64_plain");
        group.throughput(Throughput::Elements(u64::from(opened.row_count)));
        for (name, mask) in &masks {
            group.bench_function(*name, |b| {
                b.iter(|| {
                    black_box(run_read_selected_fixed(
                        &opened,
                        black_box(mask),
                        &mut reader,
                        &mut codecs,
                        &mut values,
                    ))
                });
            });
        }
        group.finish();
    }

    // 2. select_byte_array_plain: 500k rows, short strings
    {
        let opened = build_byte_array_file(500_000, false, 32 * 1024);
        let masks = [
            (
                "10pct_sparse",
                build_mask(opened.row_count, |r| (r % 100) < 10),
            ),
            (
                "50pct_fragmented",
                build_mask(opened.row_count, |r| (r & 1) == 0),
            ),
        ];

        let mut reader = ColumnReader::new();
        let mut codecs = Codecs::new();
        let mut values = vec![0_u8; opened.row_count as usize * 24];
        let mut offsets = vec![0_u8; (opened.row_count as usize + 1) * 4];

        let mut group = c.benchmark_group("pruning_select_byte_array_plain");
        group.throughput(Throughput::Elements(u64::from(opened.row_count)));
        for (name, mask) in &masks {
            group.bench_function(*name, |b| {
                b.iter(|| {
                    black_box(run_read_selected_variable(
                        &opened,
                        black_box(mask),
                        &mut reader,
                        &mut codecs,
                        &mut values,
                        &mut offsets,
                    ))
                });
            });
        }
        group.finish();
    }

    // 3. select_list_int32_short: 200k rows
    {
        let opened = build_list_int32_file(200_000);
        let masks = [
            (
                "10pct_sparse",
                build_mask(opened.row_count, |r| (r % 100) < 10),
            ),
            (
                "50pct_alternating",
                build_mask(opened.row_count, |r| (r & 1) == 0),
            ),
        ];

        let mut reader = ColumnReader::new();
        let mut codecs = Codecs::new();
        // Up to 4 i32s per list * 200k rows = 800k i32s = 3.2 MiB.
        let mut values = vec![0_u8; opened.row_count as usize * 4 * 4];
        let mut list_offsets = vec![0_u8; (opened.row_count as usize + 1) * 4];

        let mut group = c.benchmark_group("pruning_select_list_int32_short");
        group.throughput(Throughput::Elements(u64::from(opened.row_count)));
        for (name, mask) in &masks {
            group.bench_function(*name, |b| {
                b.iter(|| {
                    black_box(run_read_selected_list(
                        &opened,
                        black_box(mask),
                        &mut reader,
                        &mut codecs,
                        &mut values,
                        &mut list_offsets,
                    ))
                });
            });
        }
        group.finish();
    }
}

fn run_filter(
    opened: &OpenedChunk,
    predicate: &Predicate<'_>,
    reader: &mut ColumnReader,
    codecs: &mut Codecs,
    mask_buf: &mut [u8],
) -> u32 {
    let limits = Limits::default();
    reader.begin(&opened.chunk, &limits, ReadOptions::new());
    let mut selection = RowSelectionMut::new(mask_buf, opened.row_count).unwrap();
    selection.fill(true);
    let progress = reader
        .filter(
            ChunkBytes::new(&opened.bytes, 0),
            codecs,
            predicate,
            &mut selection,
        )
        .unwrap();
    debug_assert_eq!(progress.rows_consumed(), opened.row_count);
    selection.selected_count()
}

fn bench_step5b_filter(c: &mut Criterion) {
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();

    // 1. filter_int32_plain: 1M rows (lt, between, in_100)
    {
        let opened = build_int32_file(
            1_000_000,
            64 * 1024,
            false,
            Encoding::PLAIN,
            false,
            Compression::UNCOMPRESSED,
            false,
        );
        let mut mask_buf = vec![0_u8; (opened.row_count as usize).div_ceil(8)];
        let pred_lt = Predicate::Lt(Value::Int32(10_000));
        let pred_between = Predicate::Between {
            low: Value::Int32(20_000),
            high: Value::Int32(30_000),
        };
        let in_vals: Vec<Value<'_>> = (0..100_i32).map(|i| Value::Int32(i * 997)).collect();
        let pred_in = Predicate::In(&in_vals);

        let mut group = c.benchmark_group("pruning_filter_int32_plain");
        group.throughput(Throughput::Elements(u64::from(opened.row_count)));
        group.bench_function("lt", |b| {
            b.iter(|| {
                black_box(run_filter(
                    &opened,
                    black_box(&pred_lt),
                    &mut reader,
                    &mut codecs,
                    &mut mask_buf,
                ))
            });
        });
        group.bench_function("between", |b| {
            b.iter(|| {
                black_box(run_filter(
                    &opened,
                    black_box(&pred_between),
                    &mut reader,
                    &mut codecs,
                    &mut mask_buf,
                ))
            });
        });
        group.bench_function("in_100", |b| {
            b.iter(|| {
                black_box(run_filter(
                    &opened,
                    black_box(&pred_in),
                    &mut reader,
                    &mut codecs,
                    &mut mask_buf,
                ))
            });
        });
        group.finish();
    }

    // 2. filter_int32_dict: 1M rows (eq, in_100)
    {
        let opened = build_int32_file(
            1_000_000,
            64 * 1024,
            true,
            Encoding::PLAIN,
            false,
            Compression::UNCOMPRESSED,
            false,
        );
        let mut mask_buf = vec![0_u8; (opened.row_count as usize).div_ceil(8)];
        let pred_eq = Predicate::Eq(Value::Int32(7));
        let in_vals: Vec<Value<'_>> = (0..100_i32).map(|i| Value::Int32(i * 3)).collect();
        let pred_in = Predicate::In(&in_vals);

        let mut group = c.benchmark_group("pruning_filter_int32_dict");
        group.throughput(Throughput::Elements(u64::from(opened.row_count)));
        group.bench_function("eq", |b| {
            b.iter(|| {
                black_box(run_filter(
                    &opened,
                    black_box(&pred_eq),
                    &mut reader,
                    &mut codecs,
                    &mut mask_buf,
                ))
            });
        });
        group.bench_function("in_100", |b| {
            b.iter(|| {
                black_box(run_filter(
                    &opened,
                    black_box(&pred_in),
                    &mut reader,
                    &mut codecs,
                    &mut mask_buf,
                ))
            });
        });
        group.finish();
    }

    // 3. filter_byte_array_dict: 500k rows (eq)
    {
        let opened = build_byte_array_file(500_000, true, 64 * 1024);
        let mut mask_buf = vec![0_u8; (opened.row_count as usize).div_ceil(8)];
        let pred_eq = Predicate::Eq(Value::ByteArray(b"category-007-item"));

        let mut group = c.benchmark_group("pruning_filter_byte_array_dict");
        group.throughput(Throughput::Elements(u64::from(opened.row_count)));
        group.bench_function("eq", |b| {
            b.iter(|| {
                black_box(run_filter(
                    &opened,
                    black_box(&pred_eq),
                    &mut reader,
                    &mut codecs,
                    &mut mask_buf,
                ))
            });
        });
        group.finish();
    }

    // 4. filter_int32_delta: 1M rows (lt)
    {
        let opened = build_int32_file(
            1_000_000,
            64 * 1024,
            false,
            Encoding::DELTA_BINARY_PACKED,
            false,
            Compression::UNCOMPRESSED,
            false,
        );
        let mut mask_buf = vec![0_u8; (opened.row_count as usize).div_ceil(8)];
        let pred_lt = Predicate::Lt(Value::Int32(300_000));

        let mut group = c.benchmark_group("pruning_filter_int32_delta");
        group.throughput(Throughput::Elements(u64::from(opened.row_count)));
        group.bench_function("lt", |b| {
            b.iter(|| {
                black_box(run_filter(
                    &opened,
                    black_box(&pred_lt),
                    &mut reader,
                    &mut codecs,
                    &mut mask_buf,
                ))
            });
        });
        group.finish();
    }

    // 5. filter_v2_nullness_lz4: 1M rows, V2 LZ4_RAW nullable dict (is_not_null)
    {
        let opened = build_int32_file(
            1_000_000,
            64 * 1024,
            true,
            Encoding::PLAIN,
            true,
            Compression::LZ4_RAW,
            true,
        );
        let mut mask_buf = vec![0_u8; (opened.row_count as usize).div_ceil(8)];
        let pred = Predicate::IsNotNull;

        let mut group = c.benchmark_group("pruning_filter_v2_nullness_lz4");
        group.throughput(Throughput::Elements(u64::from(opened.row_count)));
        group.bench_function("is_not_null", |b| {
            b.iter(|| {
                black_box(run_filter(
                    &opened,
                    black_box(&pred),
                    &mut reader,
                    &mut codecs,
                    &mut mask_buf,
                ))
            });
        });
        group.finish();
    }
}

// ---------------------------------------------------------------------------
// End-to-End 5-Column Filtered Scan: Parkay vs arrow-rs
// ---------------------------------------------------------------------------

/// Reusable buffers for the Parkay end-to-end filtered scan.
struct E2eParkayScratch {
    facts: ChunkFacts,
    offset_indexes: [OffsetIndex; 5],
    column_index: ColumnIndex,
    page_selection: PageSelection,
    reader: ColumnReader,
    codecs: Codecs,
    selection_mask: Vec<u8>,
    id_values: Vec<u8>,
    flag_values: Vec<u8>,
    payload_values: Vec<u8>,
    payload_offsets: Vec<u8>,
    payload_validity: Vec<u8>,
}

impl E2eParkayScratch {
    fn new(row_count: u32) -> Self {
        let rows = row_count as usize;
        Self {
            facts: ChunkFacts::new(),
            offset_indexes: std::array::from_fn(|_| OffsetIndex::new()),
            column_index: ColumnIndex::new(),
            page_selection: PageSelection::new(),
            reader: ColumnReader::new(),
            codecs: Codecs::new(),
            selection_mask: vec![0_u8; rows.div_ceil(8)],
            id_values: vec![0_u8; rows * 8],
            flag_values: vec![0_u8; rows.div_ceil(8)],
            payload_values: vec![0_u8; rows * 32],
            payload_offsets: vec![0_u8; (rows + 1) * 4],
            payload_validity: vec![0_u8; rows.div_ceil(8)],
        }
    }
}

fn run_e2e_parkay(fix: &E2eFixture, scratch: &mut E2eParkayScratch) -> u32 {
    let limits = Limits::default();
    let file = fix.bytes.as_slice();
    let Opened::File {
        schema: Some(schema),
        metadata,
    } = open(file, file.len() as u64, &limits, None).unwrap()
    else {
        panic!("expected complete file");
    };

    let request = Request::new(Columns::All, 0..1)
        .with_location()
        .with_page_index_locations()
        .with_bloom_filter_locations();
    metadata.extract(&request, &mut scratch.facts).unwrap();

    let rg_rows = metadata.row_group_row_count(0).unwrap();
    let row_count = u32::try_from(rg_rows).unwrap();

    // Decode OffsetIndex for all 5 columns.
    for col in 0..5_u32 {
        let slot = ChunkSlot {
            row_group: 0,
            column: col,
        };
        let range = scratch
            .facts
            .page_index_locations(slot)
            .unwrap()
            .offset_index()
            .unwrap();
        scratch.offset_indexes[col as usize]
            .decode(
                &file[range.offset() as usize..range.end() as usize],
                rg_rows,
                &limits,
            )
            .unwrap();
    }

    // Prune `price` (column 2) pages using ColumnIndex.
    let price_slot = ChunkSlot {
        row_group: 0,
        column: 2,
    };
    let price_ci_range = scratch
        .facts
        .page_index_locations(price_slot)
        .unwrap()
        .column_index()
        .unwrap();
    scratch
        .column_index
        .decode(
            &file[price_ci_range.offset() as usize..price_ci_range.end() as usize],
            &limits,
        )
        .unwrap();
    let price_pred = Predicate::Gt(Value::Double(fix.min_price));
    let price_pruner = ColumnPruner::new(
        schema.column(2).unwrap(),
        None,
        metadata.created_by().unwrap(),
    );
    price_pruner
        .prune_pages(
            &scratch.column_index,
            &scratch.offset_indexes[2],
            rg_rows,
            &price_pred,
            &mut scratch.page_selection,
        )
        .unwrap();

    // Seed selection bitmask from surviving `price` pages (excluded pages stay 0!).
    scratch.selection_mask.fill(0);
    for (page_idx, &result) in scratch.page_selection.results().iter().enumerate() {
        if result == PruneResult::Exclude {
            continue;
        }
        let range = scratch.offset_indexes[2]
            .page_row_range(page_idx as u32, rg_rows)
            .unwrap();
        let start = range.start as usize;
        let end = range.end as usize;
        let first_byte = start >> 3;
        let last_byte = (end - 1) >> 3;
        if first_byte == last_byte {
            let lo = start & 7;
            let hi = ((end - 1) & 7) + 1;
            let bits = ((1_u16 << (hi - lo)) - 1) << lo;
            scratch.selection_mask[first_byte] |= bits as u8;
        } else {
            scratch.selection_mask[first_byte] |= !((1_u8 << (start & 7)) - 1);
            if first_byte + 1 < last_byte {
                scratch.selection_mask[first_byte + 1..last_byte].fill(0xFF);
            }
            let hi = ((end - 1) & 7) + 1;
            scratch.selection_mask[last_byte] |= ((1_u16 << hi) - 1) as u8;
        }
    }

    let chunk_bytes = ChunkBytes::new(file, 0);
    let mut selection = RowSelectionMut::new(&mut scratch.selection_mask, row_count).unwrap();

    // Filter column 1: category == target_category (indexed).
    let cat_slot = ChunkSlot {
        row_group: 0,
        column: 1,
    };
    let cat_chunk = Chunk::new(
        schema.column(1).unwrap(),
        scratch.facts.location(cat_slot).unwrap(),
    )
    .unwrap();
    let cat_pred = Predicate::Eq(Value::ByteArray(fix.target_category.as_bytes()));
    scratch
        .reader
        .begin(&cat_chunk, &limits, ReadOptions::new());
    scratch
        .reader
        .filter_indexed(
            chunk_bytes,
            &mut scratch.codecs,
            &scratch.offset_indexes[1],
            rg_rows,
            &cat_pred,
            &mut selection,
        )
        .unwrap();

    // Filter column 2: price > min_price (indexed).
    let price_chunk = Chunk::new(
        schema.column(2).unwrap(),
        scratch.facts.location(price_slot).unwrap(),
    )
    .unwrap();
    scratch
        .reader
        .begin(&price_chunk, &limits, ReadOptions::new());
    scratch
        .reader
        .filter_indexed(
            chunk_bytes,
            &mut scratch.codecs,
            &scratch.offset_indexes[2],
            rg_rows,
            &price_pred,
            &mut selection,
        )
        .unwrap();

    let selected_count = selection.selected_count();
    let sel_ro = RowSelection::new(&scratch.selection_mask, row_count).unwrap();

    // Materialize column 0: id (INT64 DELTA_BINARY_PACKED, indexed).
    let id_slot = ChunkSlot {
        row_group: 0,
        column: 0,
    };
    let id_chunk = Chunk::new(
        schema.column(0).unwrap(),
        scratch.facts.location(id_slot).unwrap(),
    )
    .unwrap();
    debug_assert_eq!(
        id_chunk.values_layout(),
        ValuesLayout::Fixed { value_size: 8 }
    );
    scratch.reader.begin(&id_chunk, &limits, ReadOptions::new());
    let mut id_out = ColumnOutput::new(&mut scratch.id_values);
    let id_prog = scratch
        .reader
        .read_selected_indexed(
            chunk_bytes,
            &mut scratch.codecs,
            &scratch.offset_indexes[0],
            rg_rows,
            sel_ro,
            &mut id_out,
        )
        .unwrap();
    debug_assert_eq!(id_prog.rows_written(), selected_count);

    // Materialize column 3: flag (BOOLEAN RLE, indexed).
    let flag_slot = ChunkSlot {
        row_group: 0,
        column: 3,
    };
    let flag_chunk = Chunk::new(
        schema.column(3).unwrap(),
        scratch.facts.location(flag_slot).unwrap(),
    )
    .unwrap();
    scratch
        .reader
        .begin(&flag_chunk, &limits, ReadOptions::new());
    let mut flag_out = ColumnOutput::new(&mut scratch.flag_values);
    let flag_prog = scratch
        .reader
        .read_selected_indexed(
            chunk_bytes,
            &mut scratch.codecs,
            &scratch.offset_indexes[3],
            rg_rows,
            sel_ro,
            &mut flag_out,
        )
        .unwrap();
    debug_assert_eq!(flag_prog.rows_written(), selected_count);

    // Materialize column 4: payload (BYTE_ARRAY PLAIN nullable, indexed).
    let payload_slot = ChunkSlot {
        row_group: 0,
        column: 4,
    };
    let payload_chunk = Chunk::new(
        schema.column(4).unwrap(),
        scratch.facts.location(payload_slot).unwrap(),
    )
    .unwrap();
    scratch
        .reader
        .begin(&payload_chunk, &limits, ReadOptions::new());
    let mut payload_out = ColumnOutput::new(&mut scratch.payload_values)
        .with_offsets(&mut scratch.payload_offsets)
        .with_validity(&mut scratch.payload_validity);
    let payload_prog = scratch
        .reader
        .read_selected_indexed(
            chunk_bytes,
            &mut scratch.codecs,
            &scratch.offset_indexes[4],
            rg_rows,
            sel_ro,
            &mut payload_out,
        )
        .unwrap();
    debug_assert_eq!(payload_prog.rows_written(), selected_count);

    selected_count
}

/// Low-level `arrow-rs` (`parquet` crate without the optional `arrow` feature) baseline for
/// the same 5-column filtered scan: parses footer + page indexes via `ParquetMetaDataReader`,
/// prunes `price` pages via `ColumnIndex`, evaluates `category == X && price > Y` using
/// `get_typed_column_reader`, and reads matching rows of `id`, `flag`, and `payload` via
/// `skip_records` + `read_records`.
fn run_e2e_arrow_rs(fix: &E2eFixture, shared_bytes: &Bytes) -> u32 {
    let mut meta_reader =
        ParquetMetaDataReader::new().with_page_index_policy(PageIndexPolicy::Required);
    meta_reader.try_parse(shared_bytes).unwrap();
    let meta = meta_reader.finish().unwrap();

    let rg_rows = usize::try_from(meta.row_group(0).num_rows()).unwrap();

    // Prune `price` (column 2) pages using arrow-rs ColumnIndex + OffsetIndex.
    let page_index = meta.page_index_for_row_group(0);
    let price_col_idx = page_index.column_index(2).unwrap();
    let price_off_idx = page_index.offset_index(2).unwrap();
    let ColumnIndexMetaData::DOUBLE(price_idx) = price_col_idx else {
        panic!("expected DOUBLE column index");
    };
    let mut first_live_row = rg_rows;
    for (page, loc) in price_off_idx.page_locations().iter().enumerate() {
        if let Some(max_val) = price_idx.max_value(page)
            && *max_val > fix.min_price
        {
            first_live_row = usize::try_from(loc.first_row_index).unwrap();
            break;
        }
    }

    let file_reader = SerializedFileReader::new(shared_bytes.clone()).unwrap();
    let rg_reader = file_reader.get_row_group(0).unwrap();

    // Filter columns 1 (category) and 2 (price) starting from `first_live_row`.
    let live_rows = rg_rows - first_live_row;
    let target_bytes = fix.target_category.as_bytes();

    let mut cat_vals = Vec::with_capacity(live_rows);
    {
        let mut r =
            get_typed_column_reader::<ByteArrayType>(rg_reader.get_column_reader(1).unwrap());
        if first_live_row > 0 {
            r.skip_records(first_live_row).unwrap();
        }
        r.read_records(live_rows, None, None, &mut cat_vals)
            .unwrap();
    }

    let mut price_vals = Vec::with_capacity(live_rows);
    {
        let mut r = get_typed_column_reader::<DoubleType>(rg_reader.get_column_reader(2).unwrap());
        if first_live_row > 0 {
            r.skip_records(first_live_row).unwrap();
        }
        r.read_records(live_rows, None, None, &mut price_vals)
            .unwrap();
    }

    // Build run-length selection of matching rows (skip_len, take_len).
    let mut selected_indices = Vec::with_capacity(live_rows / 10);
    for i in 0..live_rows {
        if price_vals[i] > fix.min_price && cat_vals[i].data() == target_bytes {
            selected_indices.push(first_live_row + i);
        }
    }

    // Materialize `id` (column 0), `flag` (column 3), and `payload` (column 4) using
    // `skip_records` + `read_records` over the selected row runs.
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut cursor = 0_usize;
    let mut idx = 0_usize;
    while idx < selected_indices.len() {
        let start = selected_indices[idx];
        let mut end = start + 1;
        idx += 1;
        while idx < selected_indices.len() && selected_indices[idx] == end {
            end += 1;
            idx += 1;
        }
        runs.push((start - cursor, end - start));
        cursor = end;
    }

    let mut id_out = Vec::with_capacity(selected_indices.len());
    {
        let mut r = get_typed_column_reader::<Int64Type>(rg_reader.get_column_reader(0).unwrap());
        for &(skip, take) in &runs {
            if skip > 0 {
                r.skip_records(skip).unwrap();
            }
            r.read_records(take, None, None, &mut id_out).unwrap();
        }
    }

    let mut flag_out = Vec::with_capacity(selected_indices.len());
    {
        let mut r = get_typed_column_reader::<BoolType>(rg_reader.get_column_reader(3).unwrap());
        for &(skip, take) in &runs {
            if skip > 0 {
                r.skip_records(skip).unwrap();
            }
            r.read_records(take, None, None, &mut flag_out).unwrap();
        }
    }

    let mut payload_out = Vec::with_capacity(selected_indices.len());
    let mut payload_defs = Vec::with_capacity(selected_indices.len());
    {
        let mut r =
            get_typed_column_reader::<ByteArrayType>(rg_reader.get_column_reader(4).unwrap());
        for &(skip, take) in &runs {
            if skip > 0 {
                r.skip_records(skip).unwrap();
            }
            r.read_records(take, Some(&mut payload_defs), None, &mut payload_out)
                .unwrap();
        }
    }

    black_box((id_out.len(), flag_out.len(), payload_out.len()));
    u32::try_from(selected_indices.len()).unwrap()
}

fn bench_e2e(c: &mut Criterion) {
    let fix = build_e2e_fixture();
    let shared_bytes = Bytes::from(fix.bytes.clone());
    let mut scratch = E2eParkayScratch::new(fix.row_count);

    // Sanity check both paths select the exact same row count.
    let parkay_count = run_e2e_parkay(&fix, &mut scratch);
    let arrow_count = run_e2e_arrow_rs(&fix, &shared_bytes);
    assert_eq!(parkay_count, fix.expected_selected);
    assert_eq!(arrow_count, fix.expected_selected);

    let mut group = c.benchmark_group("pruning_e2e_filtered_scan");
    group.throughput(Throughput::Elements(u64::from(fix.row_count)));

    group.bench_function("parkay", |b| {
        b.iter(|| black_box(run_e2e_parkay(&fix, &mut scratch)));
    });
    group.bench_function("arrow_rs", |b| {
        b.iter(|| black_box(run_e2e_arrow_rs(&fix, &shared_bytes)));
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_step5a,
    bench_step5b_select,
    bench_step5b_filter,
    bench_e2e
);
criterion_main!(benches);
