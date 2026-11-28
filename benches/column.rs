//! Reading column chunks: from the bytes of each chunk of a column to values (and, for
//! nullable columns, an Arrow validity bitmap and null count) in buffers the caller owns,
//! beside arrow-rs doing the same and beside a plain copy.
//!
//! Run with `cargo xtask bench --bench column`. The corpus is described in
//! `bench-support/src/columns.rs`; groups are named `column_ENTRY`. Throughput is in
//! decoded bytes, the bytes of values a read produces, because that is what the copy
//! floor applies to.
//!
//! Every workload starts from an opened file and its chunks' locations, which are found
//! once outside the timed region, and reads every chunk of the column in batches of
//! [`BATCH_ROW_COUNT`] rows into one reused buffer, as a scan does.
//!
//! Workloads, per corpus entry:
//! - `read`: `ColumnReader::read`, chunk after chunk (default options: CRCs verified
//!   when present).
//! - `read_wide`: the same in batches of [`BATCH_ROW_COUNT_WIDE`] rows, which hold
//!   several pages of the default size. A compressed page is then decompressed straight
//!   into the batch; in `read` it goes through the reader's scratch first.
//! - `read_no_crc`, `read_wide_no_crc`, on CRC-stamped entries: the same with
//!   `ReadOptions::new().with_verify_checksums(false)`.
//! - `skip`: `ColumnReader::skip` over every row. Only page headers are read, so this
//!   is what finding the pages costs.
//! - `arrow_read`, `arrow_read_wide`, `arrow_skip`: arrow-rs's column reader doing the
//!   same, with its file reader built outside the timed region. For nullable columns,
//!   arrow-rs's low-level `read_records` decodes dense values and `Vec<i16>` definition
//!   levels without spreading into Arrow slots or packing a validity bitmap. The
//!   reference; `cargo xtask bench` runs them only with `--reference`.
//! - `memcpy`: copy the decoded bytes, batch by batch, into the same reused buffer. The
//!   floor: no reader can produce its output faster than it can be written. Saved with
//!   `--reference`.
//! - `decompress`, on compressed entries: decompress the stored per-page payloads,
//!   compressed in blocks matching each actual Parquet page, into one reused buffer. The
//!   codec's own speed, which is the floor for a compressed column. Saved with
//!   `--reference`.
//! - `scan`: one compute-bound pass over the file. The run's control for CPU clock
//!   drift.
// Note: `--files DIR` adds nothing here yet. Reading arbitrary files needs the
// encodings this reader does not have yet.

#![expect(
    clippy::unwrap_used,
    reason = "benchmark setup should panic on missing or bad fixtures"
)]

use std::hint::black_box;
use std::sync::OnceLock;

use bench_support::columns::{ColumnFixture, FixtureCodec, column_fixtures};
use bench_support::{CONTROL_WORKLOAD, run_control};
use bytes::Bytes;
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use parkay::Limits;
use parkay::column::{Chunk, ChunkBytes, Codecs, ColumnOutput, ColumnReader, ReadOptions, Stopped};
use parkay::metadata::{ChunkFacts, ChunkSlot, Columns, Opened, Request, open};
use parquet::column::page::Page;
use parquet::column::reader::{ColumnReader as ArrowColumnReader, get_typed_column_reader};
use parquet::data_type::{DataType, Int32Type, Int64Type};
use parquet::file::reader::{FileReader, SerializedFileReader};

/// Rows per batch: the default of `DataFusion`, and small enough that the batch's buffer stays
/// in a core's own cache.
const BATCH_ROW_COUNT: u32 = 8192;

/// Rows per batch of the `_wide` workloads: more than three pages of the default size.
const BATCH_ROW_COUNT_WIDE: u32 = 65_536;

/// Non-uncompressed codec for the `decompress` floor benchmark.
#[derive(Clone, Copy)]
enum CompressedCodec {
    Snappy,
    Zstd,
    Lz4Raw,
}

/// One corpus entry, prepared for every workload.
struct Case<'a> {
    /// The whole file.
    file: &'a [u8],
    /// The one column's chunk in every row group.
    chunks: Vec<Chunk>,
    /// Bytes one value takes.
    value_size: usize,
    /// Whether the column is nullable (`definition_level_max == 1`).
    is_nullable: bool,
    /// The decoded bytes of every chunk, back to back: what `memcpy` copies.
    values: Vec<u8>,
    arrow: SerializedFileReader<Bytes>,
}

impl<'a> Case<'a> {
    fn new(file: &'a [u8], decoded_size: usize) -> Self {
        let Opened::File { metadata, schema } =
            open(file, file.len() as u64, &Limits::new(), None).unwrap()
        else {
            panic!("the whole file was given");
        };
        let schema = schema.unwrap();
        let mut facts = ChunkFacts::new();
        let request = Request::new(Columns::All, 0..metadata.row_group_count()).with_location();
        metadata.extract(&request, &mut facts).unwrap();
        let chunks: Vec<Chunk> = (0..metadata.row_group_count())
            .map(|row_group| {
                let slot = ChunkSlot {
                    row_group,
                    column: 0,
                };
                Chunk::new(schema.column(0).unwrap(), facts.location(slot).unwrap()).unwrap()
            })
            .collect();
        let value_size = chunks[0].value_size() as usize;
        let is_nullable = chunks[0].definition_level_max() > 0;
        let mut case = Self {
            file,
            chunks,
            value_size,
            is_nullable,
            values: Vec::new(),
            arrow: SerializedFileReader::new(Bytes::copy_from_slice(file)).unwrap(),
        };
        let mut reader = ColumnReader::new();
        let mut codecs = Codecs::new();
        let mut batch = case.batch(BATCH_ROW_COUNT);
        let mut validity = case.validity(BATCH_ROW_COUNT);
        let mut decoded_bytes = Vec::with_capacity(decoded_size);
        case.read(
            &mut reader,
            &mut codecs,
            &mut batch,
            &mut validity,
            ReadOptions::new(),
            |decoded, _, _| decoded_bytes.extend_from_slice(decoded),
        );
        assert_eq!(decoded_bytes.len(), decoded_size);
        case.values = decoded_bytes;
        case
    }

    /// A value buffer for one batch of `row_count` rows.
    fn batch(&self, row_count: u32) -> Vec<u8> {
        vec![0; row_count as usize * self.value_size]
    }

    /// A validity bitmap buffer for one batch of `row_count` rows (empty for required
    /// columns).
    fn validity(&self, row_count: u32) -> Vec<u8> {
        if self.is_nullable {
            vec![0; (row_count as usize).div_ceil(8)]
        } else {
            Vec::new()
        }
    }

    /// Uncompressed payload of every data page across all row groups: the exact per-page
    /// byte slices that the codec compresses in the file (dense values for V1 required
    /// and V2 data pages; levels + dense values for V1 nullable data pages).
    fn page_payloads(&self) -> Vec<Vec<u8>> {
        let mut payloads = Vec::new();
        for row_group in 0..self.chunks.len() {
            let mut pages = self
                .arrow
                .get_row_group(row_group)
                .unwrap()
                .get_column_page_reader(0)
                .unwrap();
            while let Some(page) = pages.get_next_page().unwrap() {
                let payload = match page {
                    Page::DataPage {
                        buf, num_values, ..
                    } => {
                        if !self.is_nullable {
                            assert_eq!(buf.len(), num_values as usize * self.value_size);
                        }
                        buf.as_ref().to_vec()
                    }
                    Page::DataPageV2 {
                        buf,
                        num_values,
                        num_nulls,
                        rep_levels_byte_len,
                        def_levels_byte_len,
                        ..
                    } => {
                        let start = (rep_levels_byte_len + def_levels_byte_len) as usize;
                        let dense = &buf.as_ref()[start..];
                        assert_eq!(
                            dense.len(),
                            (num_values - num_nulls) as usize * self.value_size
                        );
                        dense.to_vec()
                    }
                    Page::DictionaryPage { .. } => panic!("unexpected dictionary page"),
                };
                payloads.push(payload);
            }
        }
        assert_ne!(payloads.len(), 0);
        payloads
    }

    /// Reads every chunk in batches that fill `batch` (and `validity` when nullable),
    /// handing each batch's values, validity slice, and null count to `seen`.
    fn read(
        &self,
        reader: &mut ColumnReader,
        codecs: &mut Codecs,
        batch: &mut [u8],
        validity: &mut [u8],
        options: ReadOptions,
        mut seen: impl FnMut(&[u8], &[u8], u32),
    ) {
        let bytes = ChunkBytes::new(self.file, 0);
        let batch_row_count = u32::try_from(batch.len() / self.value_size).unwrap();
        for chunk in &self.chunks {
            reader.begin(chunk, &Limits::new(), options);
            loop {
                let mut output = if self.is_nullable {
                    ColumnOutput::new(batch).with_validity(validity)
                } else {
                    ColumnOutput::new(batch)
                };
                let progress = reader
                    .read(bytes, codecs, &mut output, batch_row_count)
                    .unwrap();
                let rows = progress.row_count() as usize;
                let valid_len = if self.is_nullable {
                    rows.div_ceil(8)
                } else {
                    0
                };
                seen(
                    &batch[..rows * self.value_size],
                    &validity[..valid_len],
                    progress.null_count(),
                );
                match progress.stopped() {
                    Stopped::Done => {}
                    Stopped::ChunkEnd => break,
                    Stopped::MissingBytes { .. } => panic!("the whole file was given"),
                }
            }
        }
    }

    /// Skips every row of every chunk, and returns how many rows that was.
    fn skip(&self, reader: &mut ColumnReader, codecs: &mut Codecs) -> u64 {
        let bytes = ChunkBytes::new(self.file, 0);
        let mut row_count = 0;
        for chunk in &self.chunks {
            reader.begin(chunk, &Limits::new(), ReadOptions::new());
            loop {
                let progress = reader.skip(bytes, codecs, u32::MAX).unwrap();
                row_count += u64::from(progress.row_count());
                if progress.stopped() == Stopped::ChunkEnd {
                    break;
                }
            }
        }
        row_count
    }

    /// arrow-rs's reader for the column of row group `row_group`.
    fn arrow_column(&self, row_group: usize) -> ArrowColumnReader {
        self.arrow
            .get_row_group(row_group)
            .unwrap()
            .get_column_reader(0)
            .unwrap()
    }

    /// Reads every chunk with arrow-rs in batches of `batch_row_count` rows into
    /// `values` (and `def_levels` when nullable), which are emptied for each batch and
    /// so allocate only for the first.
    fn arrow_read<T: DataType>(
        &self,
        values: &mut Vec<T::T>,
        def_levels: &mut Vec<i16>,
        batch_row_count: u32,
    ) {
        for row_group in 0..self.chunks.len() {
            let mut column = get_typed_column_reader::<T>(self.arrow_column(row_group));
            loop {
                values.clear();
                if self.is_nullable {
                    def_levels.clear();
                    let (records, _, _) = column
                        .read_records(batch_row_count as usize, Some(def_levels), None, values)
                        .unwrap();
                    black_box((&*values, &*def_levels));
                    if records == 0 {
                        break;
                    }
                } else {
                    let (records, _, _) = column
                        .read_records(batch_row_count as usize, None, None, values)
                        .unwrap();
                    black_box(&*values);
                    if records == 0 {
                        break;
                    }
                }
            }
        }
    }

    /// Skips every row of every chunk with arrow-rs.
    fn arrow_skip<T: DataType>(&self) -> usize {
        let mut row_count = 0;
        for row_group in 0..self.chunks.len() {
            let mut column = get_typed_column_reader::<T>(self.arrow_column(row_group));
            row_count += column.skip_records(usize::MAX).unwrap();
        }
        row_count
    }
}

fn compress_blocks(
    payloads: &[Vec<u8>],
    mut compress: impl FnMut(&[u8]) -> Vec<u8>,
) -> Vec<(Vec<u8>, usize)> {
    payloads
        .iter()
        .map(|page| (compress(page), page.len()))
        .collect()
}

fn bench_decompress_loop(
    b: &mut criterion::Bencher<'_>,
    blocks: &[(Vec<u8>, usize)],
    page: &mut [u8],
    mut decompress: impl FnMut(&[u8], &mut [u8]),
) {
    b.iter(|| {
        for (block, size) in black_box(blocks) {
            decompress(block, &mut page[..*size]);
            black_box(&page[..*size]);
        }
    });
}

fn bench_decompress<'a>(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    case: impl Fn() -> &'a Case<'a>,
    codec: FixtureCodec,
) {
    let codec = match codec {
        FixtureCodec::Uncompressed => return,
        FixtureCodec::Snappy => CompressedCodec::Snappy,
        FixtureCodec::Zstd => CompressedCodec::Zstd,
        FixtureCodec::Lz4Raw => CompressedCodec::Lz4Raw,
    };
    group.bench_function("decompress", |b| {
        let payloads = case().page_payloads();
        let max_page_size = payloads.iter().map(Vec::len).max().unwrap_or(0);
        let mut page = vec![0_u8; max_page_size];
        match codec {
            CompressedCodec::Snappy => {
                let mut encoder = snap::raw::Encoder::new();
                let blocks = compress_blocks(&payloads, |p| encoder.compress_vec(p).unwrap());
                let mut decoder = snap::raw::Decoder::new();
                bench_decompress_loop(b, &blocks, &mut page, |block, out| {
                    decoder.decompress(block, out).unwrap();
                });
            }
            CompressedCodec::Zstd => {
                let blocks = compress_blocks(&payloads, |p| zstd::bulk::compress(p, 1).unwrap());
                let mut decoder = zstd::zstd_safe::DCtx::create();
                bench_decompress_loop(b, &blocks, &mut page, |block, out| {
                    decoder.decompress(out, block).unwrap();
                });
            }
            CompressedCodec::Lz4Raw => {
                let blocks = compress_blocks(&payloads, |p| {
                    let mut buf = vec![0; lzzzz::lz4::max_compressed_size(p.len())];
                    let written =
                        lzzzz::lz4::compress(p, &mut buf, lzzzz::lz4::ACC_LEVEL_DEFAULT).unwrap();
                    buf.truncate(written);
                    buf
                });
                bench_decompress_loop(b, &blocks, &mut page, |block, out| {
                    lzzzz::lz4::decompress(block, out).unwrap();
                });
            }
        }
    });
}

fn bench_entry(c: &mut Criterion, fixture: &ColumnFixture) {
    // Written and prepared on the first benchmark that runs, so `--list` and filtered
    // runs build only the entries they touch.
    let written: OnceLock<Vec<u8>> = OnceLock::new();
    let prepared: OnceLock<Case<'_>> = OnceLock::new();
    let file = || written.get_or_init(|| fixture.file()).as_slice();
    let case = || prepared.get_or_init(|| Case::new(file(), fixture.values_size));
    let mut group = c.benchmark_group(format!("column_{}", fixture.name));
    group.throughput(Throughput::Bytes(fixture.values_size as u64));
    for (workload, batch_row_count) in [
        ("read", BATCH_ROW_COUNT),
        ("read_wide", BATCH_ROW_COUNT_WIDE),
    ] {
        group.bench_function(workload, |b| {
            let case = case();
            let mut reader = ColumnReader::new();
            let mut codecs = Codecs::new();
            let mut batch = case.batch(batch_row_count);
            let mut validity = case.validity(batch_row_count);
            b.iter(|| {
                case.read(
                    &mut reader,
                    &mut codecs,
                    &mut batch,
                    &mut validity,
                    ReadOptions::new(),
                    |decoded, valid_bits, null_count| {
                        black_box((decoded, valid_bits, null_count));
                    },
                );
            });
        });
        if fixture.has_crc {
            let no_crc = ReadOptions::new().with_verify_checksums(false);
            group.bench_function(format!("{workload}_no_crc"), |b| {
                let case = case();
                let mut reader = ColumnReader::new();
                let mut codecs = Codecs::new();
                let mut batch = case.batch(batch_row_count);
                let mut validity = case.validity(batch_row_count);
                b.iter(|| {
                    case.read(
                        &mut reader,
                        &mut codecs,
                        &mut batch,
                        &mut validity,
                        no_crc,
                        |decoded, valid_bits, null_count| {
                            black_box((decoded, valid_bits, null_count));
                        },
                    );
                });
            });
        }
        group.bench_function(format!("arrow_{workload}"), |b| {
            let case = case();
            let mut def_levels = Vec::new();
            if case.value_size == 4 {
                let mut values = Vec::new();
                b.iter(|| {
                    case.arrow_read::<Int32Type>(&mut values, &mut def_levels, batch_row_count);
                });
            } else {
                let mut values = Vec::new();
                b.iter(|| {
                    case.arrow_read::<Int64Type>(&mut values, &mut def_levels, batch_row_count);
                });
            }
        });
    }
    group.bench_function("skip", |b| {
        let case = case();
        let mut reader = ColumnReader::new();
        let mut codecs = Codecs::new();
        b.iter(|| black_box(case.skip(&mut reader, &mut codecs)));
    });
    group.bench_function("arrow_skip", |b| {
        let case = case();
        if case.value_size == 4 {
            b.iter(|| black_box(case.arrow_skip::<Int32Type>()));
        } else {
            b.iter(|| black_box(case.arrow_skip::<Int64Type>()));
        }
    });
    bench_decompress(&mut group, case, fixture.codec);
    group.bench_function("memcpy", |b| {
        let case = case();
        let mut batch = case.batch(BATCH_ROW_COUNT);
        b.iter(|| {
            for decoded in black_box(case.values.as_slice()).chunks(batch.len()) {
                batch[..decoded.len()].copy_from_slice(decoded);
                black_box(&batch[..decoded.len()]);
            }
        });
    });
    group.bench_function(CONTROL_WORKLOAD, |b| {
        let whole = written.get_or_init(|| fixture.file());
        b.iter(|| run_control(std::slice::from_ref(whole)));
    });
    group.finish();
}

fn benches(c: &mut Criterion) {
    for fixture in &column_fixtures() {
        bench_entry(c, fixture);
    }
}

criterion_group!(column, benches);
criterion_main!(column);
