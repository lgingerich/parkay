//! Reading column chunks: from the bytes of each chunk of a column to values in a
//! buffer the caller owns, beside arrow-rs doing the same and beside a plain copy.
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
//! - `read`: `ColumnReader::read`, chunk after chunk.
//! - `skip`: `ColumnReader::skip` over every row. Only page headers are read, so this
//!   is what finding the pages costs.
//! - `arrow_read`, `arrow_skip`: arrow-rs's column reader doing the same, with its file
//!   reader built outside the timed region. The reference; `cargo xtask bench` runs
//!   them only with `--reference`.
//! - `memcpy`: copy the decoded bytes, batch by batch, into the same reused buffer. The
//!   floor: no reader can produce its output faster than it can be written. Saved with
//!   `--reference`.
//! - `scan`: one compute-bound pass over the file. The run's control for CPU clock
//!   drift.
// Note: `--files DIR` adds nothing here yet. Reading arbitrary files needs the codecs,
// nulls, and encodings this reader does not have.

#![expect(
    clippy::unwrap_used,
    reason = "benchmark setup should panic on missing or bad fixtures"
)]

use std::hint::black_box;
use std::sync::OnceLock;

use bench_support::columns::{ColumnFixture, column_fixtures};
use bench_support::{CONTROL_WORKLOAD, run_control};
use bytes::Bytes;
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use parkay::Limits;
use parkay::column::{Chunk, ChunkBytes, ColumnOutput, ColumnReader, Stopped};
use parkay::metadata::{ChunkFacts, ChunkSlot, Columns, Opened, Request, open};
use parquet::column::reader::{ColumnReader as ArrowColumnReader, get_typed_column_reader};
use parquet::data_type::{DataType, Int32Type, Int64Type};
use parquet::file::reader::{FileReader, SerializedFileReader};

/// Rows per batch: the default of `DataFusion`, and small enough that the batch's buffer stays
/// in a core's own cache.
const BATCH_ROW_COUNT: u32 = 8192;

/// One corpus entry, prepared for every workload.
struct Case<'a> {
    /// The whole file.
    file: &'a [u8],
    /// The one column's chunk in every row group.
    chunks: Vec<Chunk>,
    /// Bytes one value takes.
    value_size: usize,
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
        let mut case = Self {
            file,
            chunks,
            value_size,
            values: Vec::new(),
            arrow: SerializedFileReader::new(Bytes::copy_from_slice(file)).unwrap(),
        };
        let mut batch = case.batch();
        let mut decoded_bytes = Vec::with_capacity(decoded_size);
        case.read(&mut batch, |decoded| {
            decoded_bytes.extend_from_slice(decoded);
        });
        assert_eq!(decoded_bytes.len(), decoded_size);
        case.values = decoded_bytes;
        case
    }

    /// A buffer for one batch.
    fn batch(&self) -> Vec<u8> {
        vec![0; BATCH_ROW_COUNT as usize * self.value_size]
    }

    /// Reads every chunk in batches into `batch`, handing each batch's bytes to `seen`.
    fn read(&self, batch: &mut [u8], mut seen: impl FnMut(&[u8])) {
        let bytes = ChunkBytes::new(self.file, 0);
        let mut reader = ColumnReader::new();
        for chunk in &self.chunks {
            reader.begin(chunk, &Limits::new());
            loop {
                let mut output = ColumnOutput::new(batch);
                let progress = reader.read(bytes, &mut output, BATCH_ROW_COUNT).unwrap();
                seen(&batch[..progress.row_count() as usize * self.value_size]);
                match progress.stopped() {
                    Stopped::Done => {}
                    Stopped::ChunkEnd => break,
                    Stopped::MissingBytes { .. } => panic!("the whole file was given"),
                }
            }
        }
    }

    /// Skips every row of every chunk, and returns how many rows that was.
    fn skip(&self) -> u64 {
        let bytes = ChunkBytes::new(self.file, 0);
        let mut reader = ColumnReader::new();
        let mut row_count = 0;
        for chunk in &self.chunks {
            reader.begin(chunk, &Limits::new());
            loop {
                let progress = reader.skip(bytes, u32::MAX).unwrap();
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

    /// Reads every chunk with arrow-rs in batches into `values`, which is emptied for
    /// each batch and so allocates only for the first.
    fn arrow_read<T: DataType>(&self, values: &mut Vec<T::T>) {
        for row_group in 0..self.chunks.len() {
            let mut column = get_typed_column_reader::<T>(self.arrow_column(row_group));
            loop {
                values.clear();
                let (records, _, _) = column
                    .read_records(BATCH_ROW_COUNT as usize, None, None, values)
                    .unwrap();
                black_box(&*values);
                if records == 0 {
                    break;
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

fn bench_entry(c: &mut Criterion, fixture: &ColumnFixture) {
    // Written and prepared on the first benchmark that runs, so `--list` and filtered
    // runs build only the entries they touch.
    let written: OnceLock<Vec<u8>> = OnceLock::new();
    let prepared: OnceLock<Case<'_>> = OnceLock::new();
    let file = || written.get_or_init(|| fixture.file()).as_slice();
    let case = || prepared.get_or_init(|| Case::new(file(), fixture.values_size));
    let mut group = c.benchmark_group(format!("column_{}", fixture.name));
    group.throughput(Throughput::Bytes(fixture.values_size as u64));
    group.bench_function("read", |b| {
        let case = case();
        let mut batch = case.batch();
        b.iter(|| {
            case.read(&mut batch, |decoded| {
                black_box(decoded);
            });
        });
    });
    group.bench_function("skip", |b| {
        let case = case();
        b.iter(|| black_box(case.skip()));
    });
    group.bench_function("arrow_read", |b| {
        let case = case();
        if case.value_size == 4 {
            let mut values = Vec::new();
            b.iter(|| case.arrow_read::<Int32Type>(&mut values));
        } else {
            let mut values = Vec::new();
            b.iter(|| case.arrow_read::<Int64Type>(&mut values));
        }
    });
    group.bench_function("arrow_skip", |b| {
        let case = case();
        if case.value_size == 4 {
            b.iter(|| black_box(case.arrow_skip::<Int32Type>()));
        } else {
            b.iter(|| black_box(case.arrow_skip::<Int64Type>()));
        }
    });
    group.bench_function("memcpy", |b| {
        let case = case();
        let mut batch = case.batch();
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
