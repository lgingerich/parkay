//! End-to-end column reads through Parkay's public API against arrow-rs:
//! - Never panics on arbitrary bytes.
//! - Verifies internal consistency between materialized `read` without and with
//!   `ColumnOutput::with_ancestors` (for nullable flat and optional-struct columns),
//!   `skip`, a `skip` into the chunk followed by a `read` with ancestors of the rest
//!   (which moves a page's cursors past values without writing them), and
//!   `read_dictionary` + dictionary-codes `read`.
//! - When both Parkay and arrow-rs decode a supported non-repeated column chunk (`PLAIN`,
//!   dictionary-encoded, `BYTE_STREAM_SPLIT`, `DELTA_BINARY_PACKED`,
//!   `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`, `ALP`, and `RLE` boolean pages; not a
//!   nullable chunk with `BIT_PACKED` levels, which the two read in opposite bit orders),
//!   verifies exact row-by-row leaf validity, every requested ancestor validity bitmap,
//!   and raw-byte value equality, with arrow-rs's values converted as its array readers
//!   convert them for `INT96` (nanoseconds) and byte-array decimals (16- or 32-byte
//!   integers).

#![no_main]

mod common;

use bytes::Bytes;
use libfuzzer_sys::fuzz_target;
use parkay::Limits;
use parkay::page::{PageKind, page_header_decode};
use parkay::read::column::{
    AncestorOutput, AncestorState, Chunk, ChunkBytes, Codecs, ColumnOutput, ColumnReader,
    OutputBuffer, OutputState, ReadError, ReadOptions, Stopped, ValuesLayout,
};
use parkay::read::metadata::{
    ChunkFacts, ChunkSlot, Columns, Encoding, LogicalType, Opened, PhysicalType, Repetition,
    Request, open,
};
use parkay::schema::Node;
use parkay::thrift::{CompactReader, ElementType};
use parquet::column::reader::{ColumnReader as ArrowColumnReader, get_typed_column_reader};
use parquet::data_type::{
    AsBytes, BoolType, ByteArrayType, DataType, DoubleType, FixedLenByteArrayType, FloatType,
    Int32Type, Int64Type, Int96, Int96Type,
};
use parquet::file::reader::{FileReader, SerializedFileReader};

/// Maximum input file size fuzzed.
const MAX_INPUT_BYTES: usize = 256 * 1024;
/// Maximum row groups inspected per fuzzed file.
const MAX_ROW_GROUPS: u32 = 8;
/// Maximum leaf columns inspected per fuzzed file.
const MAX_COLUMNS: u32 = 8;
/// Maximum rows decoded in full per chunk (larger chunks still get a bounded smoke read).
const MAX_ROWS_COMPARE: u64 = 65_536;
/// Maximum materialized byte buffer size per chunk (prevents OOM on crafted dictionaries).
const MAX_BYTES_OUT: usize = 4 * 1024 * 1024;
/// Batch size chosen to cross page boundaries and exercise multi-batch accumulation.
const BATCH_ROWS: u32 = 257;

#[derive(Debug)]
struct DecodedColumn {
    row_count: usize,
    null_count: usize,
    validity: Vec<bool>,
    values: DecodedValues,
}

#[derive(Debug)]
enum DecodedValues {
    Fixed {
        width: usize,
        bytes: Vec<u8>,
    },
    /// One value per row, `false` for a null row.
    Bits {
        bits: Vec<bool>,
    },
    ByteArray {
        values: Vec<u8>,
        offsets: Vec<i32>,
    },
}

enum ReadOutcome {
    Ok(DecodedColumn, Vec<Vec<bool>>),
    SkippedBudget,
    Err,
}

/// Representative ancestor thresholds to extract in one pass for a chunk with `def_max`.
fn ancestor_thresholds(def_max: u8) -> Vec<u8> {
    match def_max {
        0 => Vec::new(),
        1..=4 => (1..=def_max).collect(),
        _ => vec![1, def_max / 2, def_max - 1, def_max],
    }
}

/// The bytes one row of `chunk` takes, or `None` for variable-width values.
fn value_size(chunk: &Chunk) -> Option<usize> {
    match chunk.values_layout(ReadOptions::new()) {
        ValuesLayout::Fixed { value_size } => usize::try_from(value_size).ok(),
        _ => None,
    }
}

fn read_bit(bitmap: &[u8], index: usize) -> bool {
    (bitmap[index / 8] >> (index % 8)) & 1 != 0
}

fn append_validity(dst: &mut Vec<bool>, bitmap: &[u8], rows: usize, expected_nulls: usize) {
    let mut nulls = 0usize;
    for i in 0..rows {
        let valid = read_bit(bitmap, i);
        dst.push(valid);
        nulls += usize::from(!valid);
    }
    assert_eq!(nulls, expected_nulls, "validity bitmap null_count mismatch");
}

struct ValidityAccum {
    nullable: bool,
    validity_buf: Vec<u8>,
    anc_bufs: Vec<Vec<u8>>,
    out_validity: Vec<bool>,
    out_ancestors: Vec<Vec<bool>>,
    out_nulls: usize,
}

impl ValidityAccum {
    fn new(nullable: bool, bitmap_len: usize, total_rows: usize, ancestors: &[Node<'_>]) -> Self {
        Self {
            nullable,
            validity_buf: vec![0xAA_u8; if nullable { bitmap_len } else { 0 }],
            anc_bufs: ancestors
                .iter()
                .map(|_| vec![0xAA_u8; bitmap_len])
                .collect(),
            out_validity: Vec::with_capacity(total_rows),
            out_ancestors: ancestors
                .iter()
                .map(|_| Vec::with_capacity(total_rows))
                .collect(),
            out_nulls: 0,
        }
    }

    fn append(&mut self, rows: usize, nulls: usize, anc_nulls: &[usize]) {
        if self.nullable {
            append_validity(&mut self.out_validity, &self.validity_buf, rows, nulls);
        } else {
            assert_eq!(nulls, 0);
            self.out_validity
                .resize(self.out_validity.len() + rows, true);
        }
        for ((dst, buf), &expected_anc_nulls) in self
            .out_ancestors
            .iter_mut()
            .zip(self.anc_bufs.iter())
            .zip(anc_nulls.iter())
        {
            append_validity(dst, buf, rows, expected_anc_nulls);
        }
        self.out_nulls += nulls;
    }
}

fn make_ancestors<'a>(nodes: &[Node<'_>], anc_bufs: &'a mut [Vec<u8>]) -> Vec<AncestorOutput<'a>> {
    nodes
        .iter()
        .zip(anc_bufs.iter_mut())
        .map(|(&node, buf)| AncestorOutput::validity(node, buf))
        .collect()
}

/// The nearest node on the path from `leaf` to the root whose definition level is
/// `threshold`; every level up to the leaf's maximum belongs to one.
fn ancestor_at(leaf: Node<'_>, threshold: u8) -> Node<'_> {
    let mut node = leaf;
    while node.definition_level_max() != threshold {
        node = node.parent().expect("a node on the path has the threshold");
    }
    node
}

fn append_byte_array_offsets(
    out_offsets: &mut Vec<i32>,
    offsets_buf: &[u8],
    rows: usize,
    base: i32,
    written_bytes: usize,
) {
    let mut prev = 0_i32;
    for r in 0..rows {
        let start = i32::from_le_bytes(offsets_buf[r * 4..(r + 1) * 4].try_into().unwrap());
        let end = i32::from_le_bytes(offsets_buf[(r + 1) * 4..(r + 2) * 4].try_into().unwrap());
        assert!(start == prev && end >= start);
        prev = end;
        out_offsets.push(base + end);
    }
    assert_eq!(usize::try_from(prev).unwrap(), written_bytes);
}

/// Begins `chunk` and skips its first `skip_count` rows, a call at a time; whether all
/// were skipped.
fn begin_after_skip(
    bytes: ChunkBytes<'_>,
    chunk: &Chunk,
    limits: &Limits,
    reader: &mut ColumnReader,
    codecs: &mut Codecs,
    skip_count: u32,
) -> bool {
    reader.begin(chunk, limits, ReadOptions::new());
    let mut count_left = skip_count;
    // Bounded: every call skips a row or stops.
    while count_left > 0 {
        let Ok(progress) = reader.skip(bytes, codecs, count_left) else {
            return false;
        };
        count_left -= progress.row_count();
        if progress.stopped() != Stopped::Done || progress.row_count() == 0 {
            break;
        }
    }
    count_left == 0
}

/// The rows of `chunk` from row `skip_count` on, as `usize`.
fn rows_after_skip(chunk: &Chunk, skip_count: u32) -> usize {
    usize::try_from(chunk.value_count().saturating_sub(u64::from(skip_count))).unwrap_or(usize::MAX)
}

fn parkay_read_fixed(
    bytes: ChunkBytes<'_>,
    chunk: &Chunk,
    limits: &Limits,
    reader: &mut ColumnReader,
    codecs: &mut Codecs,
    skip_count: u32,
    ancestor_nodes: &[Node<'_>],
) -> ReadOutcome {
    let width = value_size(chunk).expect("fixed chunk has a value size");
    let nullable = chunk.definition_level_max() > 0;
    let total_rows = rows_after_skip(chunk, skip_count);
    // A `FIXED_LEN_BYTE_ARRAY` schema may claim very wide values, so the batch buffer is
    // bounded as well as the whole output.
    if total_rows.saturating_mul(width) > MAX_BYTES_OUT
        || (BATCH_ROWS as usize).saturating_mul(width) > MAX_BYTES_OUT
    {
        return ReadOutcome::SkippedBudget;
    }

    if !begin_after_skip(bytes, chunk, limits, reader, codecs, skip_count) {
        return ReadOutcome::Err;
    }
    let bitmap_len = (BATCH_ROWS as usize).div_ceil(8);
    let mut batch = vec![0xDE_u8; BATCH_ROWS as usize * width];
    let mut accum = ValidityAccum::new(nullable, bitmap_len, total_rows, ancestor_nodes);
    let mut out_bytes = Vec::with_capacity(total_rows * width);

    loop {
        let (progress, out_row_count, out_null_count, anc_nulls) = {
            let mut ancestors = make_ancestors(ancestor_nodes, &mut accum.anc_bufs);
            let mut output = ColumnOutput::new(&mut batch);
            if nullable {
                output = output.with_validity(&mut accum.validity_buf);
            }
            let mut output = output.with_ancestors(&mut ancestors);
            let Ok(progress) = reader.read(bytes, codecs, &mut output, BATCH_ROWS) else {
                return ReadOutcome::Err;
            };
            let anc_nulls: Vec<usize> = output
                .ancestors()
                .iter()
                .map(|anc| anc.null_count() as usize)
                .collect();
            (progress, output.row_count(), output.null_count(), anc_nulls)
        };
        let rows = progress.row_count() as usize;
        let nulls = progress.null_count() as usize;
        assert_eq!(out_row_count, progress.row_count());
        assert_eq!(out_null_count, progress.null_count());
        out_bytes.extend_from_slice(&batch[..rows * width]);
        accum.append(rows, nulls, &anc_nulls);
        match progress.stopped() {
            Stopped::Done => {}
            Stopped::ChunkEnd => {
                assert_eq!(accum.out_validity.len(), total_rows);
                return ReadOutcome::Ok(
                    DecodedColumn {
                        row_count: accum.out_validity.len(),
                        null_count: accum.out_nulls,
                        validity: accum.out_validity,
                        values: DecodedValues::Fixed {
                            width,
                            bytes: out_bytes,
                        },
                    },
                    accum.out_ancestors,
                );
            }
            Stopped::MissingBytes { .. } | Stopped::OutputFull { .. } => {
                return ReadOutcome::Err;
            }
        }
    }
}

fn parkay_read_byte_array(
    bytes: ChunkBytes<'_>,
    chunk: &Chunk,
    limits: &Limits,
    reader: &mut ColumnReader,
    codecs: &mut Codecs,
    skip_count: u32,
    ancestor_nodes: &[Node<'_>],
) -> ReadOutcome {
    let nullable = chunk.definition_level_max() > 0;
    let total_rows = rows_after_skip(chunk, skip_count);
    if !begin_after_skip(bytes, chunk, limits, reader, codecs, skip_count) {
        return ReadOutcome::Err;
    }

    let bitmap_len = (BATCH_ROWS as usize).div_ceil(8);
    let mut values_buf = vec![0xDE_u8; 1024];
    let mut offsets_buf = vec![0xAA_u8; (BATCH_ROWS as usize + 1) * 4];
    let mut accum = ValidityAccum::new(nullable, bitmap_len, total_rows, ancestor_nodes);
    let mut out_values = Vec::new();
    let mut out_offsets = Vec::with_capacity(total_rows + 1);
    out_offsets.push(0_i32);

    loop {
        let (progress, out_row_count, out_null_count, values_size, anc_nulls) = {
            let mut ancestors = make_ancestors(ancestor_nodes, &mut accum.anc_bufs);
            let mut output = ColumnOutput::new(&mut values_buf).with_offsets(&mut offsets_buf);
            if nullable {
                output = output.with_validity(&mut accum.validity_buf);
            }
            let mut output = output.with_ancestors(&mut ancestors);
            let Ok(progress) = reader.read(bytes, codecs, &mut output, BATCH_ROWS) else {
                return ReadOutcome::Err;
            };
            let anc_nulls: Vec<usize> = output
                .ancestors()
                .iter()
                .map(|anc| anc.null_count() as usize)
                .collect();
            (
                progress,
                output.row_count(),
                output.null_count(),
                output.values_size(),
                anc_nulls,
            )
        };
        let rows = progress.row_count() as usize;
        let nulls = progress.null_count() as usize;
        let Ok(written_bytes) = usize::try_from(values_size) else {
            return ReadOutcome::SkippedBudget;
        };
        assert_eq!(out_row_count, progress.row_count());
        assert_eq!(out_null_count, progress.null_count());

        if rows > 0 {
            let Some(base) = i32::try_from(out_values.len()).ok() else {
                return ReadOutcome::SkippedBudget;
            };
            if out_values.len().saturating_add(written_bytes) > MAX_BYTES_OUT {
                return ReadOutcome::SkippedBudget;
            }
            out_values.extend_from_slice(&values_buf[..written_bytes]);
            append_byte_array_offsets(&mut out_offsets, &offsets_buf, rows, base, written_bytes);
            accum.append(rows, nulls, &anc_nulls);
        } else {
            for expected_anc_nulls in anc_nulls {
                assert_eq!(expected_anc_nulls, 0);
            }
        }

        match progress.stopped() {
            Stopped::Done => {}
            Stopped::ChunkEnd => {
                assert_eq!(accum.out_validity.len(), total_rows);
                return ReadOutcome::Ok(
                    DecodedColumn {
                        row_count: accum.out_validity.len(),
                        null_count: accum.out_nulls,
                        validity: accum.out_validity,
                        values: DecodedValues::ByteArray {
                            values: out_values,
                            offsets: out_offsets,
                        },
                    },
                    accum.out_ancestors,
                );
            }
            Stopped::OutputFull { needed, .. } => {
                if rows == 0 {
                    let next_len = (needed as usize).max(values_buf.len().saturating_mul(2));
                    if next_len > MAX_BYTES_OUT {
                        return ReadOutcome::SkippedBudget;
                    }
                    values_buf.resize(next_len, 0);
                }
            }
            Stopped::MissingBytes { .. } => return ReadOutcome::Err,
        }
    }
}

/// Reads a `BOOLEAN` chunk: alternately into a fresh output per batch, and appending
/// batches of other sizes into one output at whatever bit they end, so both the page's
/// and the output's bit offsets vary.
fn parkay_read_bitmap(
    bytes: ChunkBytes<'_>,
    chunk: &Chunk,
    limits: &Limits,
    reader: &mut ColumnReader,
    codecs: &mut Codecs,
    skip_count: u32,
    ancestor_nodes: &[Node<'_>],
) -> ReadOutcome {
    const APPENDED_ROWS: [u32; 4] = [1, 7, 65, 13];
    let nullable = chunk.definition_level_max() > 0;
    let total_rows = rows_after_skip(chunk, skip_count);
    if !begin_after_skip(bytes, chunk, limits, reader, codecs, skip_count) {
        return ReadOutcome::Err;
    }
    // One batch of `BATCH_ROWS`, then appended rows, then the next batch.
    let capacity = BATCH_ROWS as usize + APPENDED_ROWS.iter().sum::<u32>() as usize;
    let bitmap_len = capacity.div_ceil(8);
    let mut values_buf = vec![0xDE_u8; bitmap_len];
    let mut accum = ValidityAccum::new(nullable, bitmap_len, total_rows, ancestor_nodes);
    let mut out_bits = Vec::with_capacity(total_rows);

    loop {
        let (stopped, rows, nulls, values_size, anc_nulls) = {
            let mut ancestors = make_ancestors(ancestor_nodes, &mut accum.anc_bufs);
            let mut output = ColumnOutput::new(&mut values_buf);
            if nullable {
                output = output.with_validity(&mut accum.validity_buf);
            }
            let mut output = output.with_ancestors(&mut ancestors);
            let mut stopped = Stopped::Done;
            for row_count in std::iter::once(BATCH_ROWS).chain(APPENDED_ROWS) {
                let Ok(progress) = reader.read(bytes, codecs, &mut output, row_count) else {
                    return ReadOutcome::Err;
                };
                stopped = progress.stopped();
                if stopped != Stopped::Done {
                    break;
                }
            }
            let anc_nulls: Vec<usize> = output
                .ancestors()
                .iter()
                .map(|anc| anc.null_count() as usize)
                .collect();
            (
                stopped,
                output.row_count() as usize,
                output.null_count() as usize,
                output.values_size(),
                anc_nulls,
            )
        };
        assert_eq!(values_size, rows.div_ceil(8) as u64);
        accum.append(rows, nulls, &anc_nulls);
        let row_start = out_bits.len();
        for row in 0..rows {
            out_bits.push(accum.out_validity[row_start + row] && read_bit(&values_buf, row));
        }
        match stopped {
            Stopped::Done => {}
            Stopped::ChunkEnd => {
                assert_eq!(accum.out_validity.len(), total_rows);
                return ReadOutcome::Ok(
                    DecodedColumn {
                        row_count: accum.out_validity.len(),
                        null_count: accum.out_nulls,
                        validity: accum.out_validity,
                        values: DecodedValues::Bits { bits: out_bits },
                    },
                    accum.out_ancestors,
                );
            }
            Stopped::MissingBytes { .. } | Stopped::OutputFull { .. } => {
                return ReadOutcome::Err;
            }
        }
    }
}

/// Reads the rows of `chunk` from row `skip_count` on, the rows before it skipped.
fn parkay_read_materialized(
    bytes: ChunkBytes<'_>,
    chunk: &Chunk,
    limits: &Limits,
    reader: &mut ColumnReader,
    codecs: &mut Codecs,
    skip_count: u32,
    ancestor_nodes: &[Node<'_>],
) -> ReadOutcome {
    match chunk.values_layout(ReadOptions::new()) {
        ValuesLayout::Fixed { .. } => parkay_read_fixed(
            bytes,
            chunk,
            limits,
            reader,
            codecs,
            skip_count,
            ancestor_nodes,
        ),
        ValuesLayout::Bitmap => parkay_read_bitmap(
            bytes,
            chunk,
            limits,
            reader,
            codecs,
            skip_count,
            ancestor_nodes,
        ),
        _ => parkay_read_byte_array(
            bytes,
            chunk,
            limits,
            reader,
            codecs,
            skip_count,
            ancestor_nodes,
        ),
    }
}

/// The rows of `decoded` from `first_row` on, as a read that skipped the rows before them
/// decodes them.
fn rows_from(decoded: &DecodedColumn, first_row: usize) -> DecodedColumn {
    let validity = decoded.validity[first_row..].to_vec();
    let null_count = validity.iter().filter(|&&valid| !valid).count();
    let values = match &decoded.values {
        DecodedValues::Fixed { width, bytes } => DecodedValues::Fixed {
            width: *width,
            bytes: bytes[first_row * width..].to_vec(),
        },
        DecodedValues::Bits { bits } => DecodedValues::Bits {
            bits: bits[first_row..].to_vec(),
        },
        DecodedValues::ByteArray { values, offsets } => {
            let start = offsets[first_row];
            DecodedValues::ByteArray {
                values: values[usize::try_from(start).unwrap()..].to_vec(),
                offsets: offsets[first_row..]
                    .iter()
                    .map(|offset| offset - start)
                    .collect(),
            }
        }
    };
    DecodedColumn {
        row_count: decoded.row_count - first_row,
        null_count,
        validity,
        values,
    }
}

fn parkay_skip_all(
    bytes: ChunkBytes<'_>,
    chunk: &Chunk,
    limits: &Limits,
    reader: &mut ColumnReader,
    codecs: &mut Codecs,
) -> Option<u64> {
    reader.begin(chunk, limits, ReadOptions::new());
    let mut skipped = 0_u64;
    loop {
        let progress = reader.skip(bytes, codecs, BATCH_ROWS).ok()?;
        skipped += u64::from(progress.row_count());
        match progress.stopped() {
            Stopped::Done => {}
            Stopped::ChunkEnd => return Some(skipped),
            Stopped::MissingBytes { .. } | Stopped::OutputFull { .. } => return None,
        }
    }
}

fn decode_code(buf: &[u8], row: usize, code_size: usize) -> usize {
    match code_size {
        1 => usize::from(buf[row]),
        2 => usize::from(u16::from_le_bytes(
            buf[row * 2..(row + 1) * 2].try_into().unwrap(),
        )),
        4 => usize::try_from(u32::from_le_bytes(
            buf[row * 4..(row + 1) * 4].try_into().unwrap(),
        ))
        .unwrap(),
        _ => unreachable!(),
    }
}

fn read_dictionary_buffer(
    bytes: ChunkBytes<'_>,
    chunk: &Chunk,
    reader: &mut ColumnReader,
    codecs: &mut Codecs,
) -> Option<(Vec<u8>, Vec<i32>, usize)> {
    let mut dict_values = vec![0_u8; 4096];
    let mut dict_offsets = Vec::new();
    let dict_count = loop {
        let mut dict_out = if value_size(chunk).is_some() {
            ColumnOutput::new(&mut dict_values)
        } else {
            if dict_offsets.is_empty() {
                dict_offsets.resize(4096 * 4, 0);
            }
            ColumnOutput::new(&mut dict_values).with_offsets(&mut dict_offsets)
        };
        let progress = match reader.read_dictionary(bytes, codecs, &mut dict_out) {
            Ok(p) => p,
            Err(ReadError::OutputTooSmall { needed, .. }) => {
                let needed = usize::try_from(needed).ok()?;
                if needed > MAX_BYTES_OUT {
                    return None;
                }
                dict_values.resize(needed, 0);
                continue;
            }
            Err(ReadError::OffsetsTooSmall { needed, .. }) => {
                let needed = usize::try_from(needed).ok()?;
                if needed > MAX_BYTES_OUT {
                    return None;
                }
                dict_offsets.resize(needed, 0);
                continue;
            }
            Err(_) => return None,
        };
        match progress.stopped() {
            Stopped::Done | Stopped::ChunkEnd => {
                let used_bytes = usize::try_from(dict_out.values_size()).ok()?;
                dict_values.truncate(used_bytes);
                break progress.row_count() as usize;
            }
            Stopped::OutputFull { needed, .. } => {
                let next_len = (needed as usize).max(dict_values.len().saturating_mul(2));
                if next_len > MAX_BYTES_OUT {
                    return None;
                }
                dict_values.resize(next_len, 0);
            }
            Stopped::MissingBytes { .. } => return None,
        }
    };
    let parsed_offsets = if value_size(chunk).is_none() {
        (0..=dict_count)
            .map(|i| i32::from_le_bytes(dict_offsets[i * 4..(i + 1) * 4].try_into().unwrap()))
            .collect()
    } else {
        Vec::new()
    };
    Some((dict_values, parsed_offsets, dict_count))
}

fn parkay_read_dictionary_codes(
    bytes: ChunkBytes<'_>,
    chunk: &Chunk,
    limits: &Limits,
    reader: &mut ColumnReader,
    codecs: &mut Codecs,
) -> Option<DecodedColumn> {
    reader.begin(
        chunk,
        limits,
        ReadOptions::new().with_dictionary_codes(true),
    );
    if !reader.is_dictionary_codes() {
        return None;
    }
    let (dict_values, dict_offsets, dict_count) =
        read_dictionary_buffer(bytes, chunk, reader, codecs)?;
    let code_size = reader.dictionary_code_width()?.bytes() as usize;
    let nullable = chunk.definition_level_max() > 0;

    let mut codes_buf = vec![0_u8; BATCH_ROWS as usize * code_size];
    let mut validity_buf = vec![
        0_u8;
        if nullable {
            (BATCH_ROWS as usize).div_ceil(8)
        } else {
            0
        }
    ];
    let mut out_validity = Vec::new();
    let mut out_nulls = 0usize;
    let mut out_fixed = Vec::new();
    let mut out_ba_values = Vec::new();
    let mut out_ba_offsets = vec![0_i32];

    loop {
        let mut output = if nullable {
            ColumnOutput::new(&mut codes_buf).with_validity(&mut validity_buf)
        } else {
            ColumnOutput::new(&mut codes_buf)
        };
        let progress = reader.read(bytes, codecs, &mut output, BATCH_ROWS).ok()?;
        let rows = progress.row_count() as usize;
        let nulls = progress.null_count() as usize;
        let row_start = out_validity.len();
        if nullable {
            append_validity(&mut out_validity, &validity_buf, rows, nulls);
        } else {
            out_validity.resize(row_start + rows, true);
        }
        out_nulls += nulls;

        for r in 0..rows {
            let valid = out_validity[row_start + r];
            if let Some(w) = value_size(chunk) {
                if valid {
                    let idx = decode_code(&codes_buf, r, code_size);
                    assert!(idx < dict_count);
                    out_fixed.extend_from_slice(&dict_values[idx * w..(idx + 1) * w]);
                } else {
                    out_fixed.resize(out_fixed.len() + w, 0);
                }
            } else {
                if valid {
                    let idx = decode_code(&codes_buf, r, code_size);
                    assert!(idx < dict_count);
                    let s = usize::try_from(dict_offsets[idx]).ok()?;
                    let e = usize::try_from(dict_offsets[idx + 1]).ok()?;
                    if out_ba_values.len().saturating_add(e - s) > MAX_BYTES_OUT {
                        return None;
                    }
                    out_ba_values.extend_from_slice(&dict_values[s..e]);
                }
                let next_off = i32::try_from(out_ba_values.len()).ok()?;
                out_ba_offsets.push(next_off);
            }
        }

        match progress.stopped() {
            Stopped::Done => {}
            Stopped::ChunkEnd => {
                let values = if let Some(width) = value_size(chunk) {
                    DecodedValues::Fixed {
                        width,
                        bytes: out_fixed,
                    }
                } else {
                    DecodedValues::ByteArray {
                        values: out_ba_values,
                        offsets: out_ba_offsets,
                    }
                };
                return Some(DecodedColumn {
                    row_count: out_validity.len(),
                    null_count: out_nulls,
                    validity: out_validity,
                    values,
                });
            }
            Stopped::MissingBytes { .. } | Stopped::OutputFull { .. } => return None,
        }
    }
}

fn arrow_read_fixed<T: DataType>(
    reader: ArrowColumnReader,
    def_max: u8,
    width: usize,
    expected_rows: usize,
) -> Option<(DecodedColumn, Vec<i16>)> {
    let nullable = def_max > 0;
    let present_level = i16::from(def_max);
    let mut typed = get_typed_column_reader::<T>(reader);
    let mut vals = Vec::new();
    let mut def_levels = Vec::new();
    let mut out_bytes = Vec::with_capacity(expected_rows * width);
    let mut out_validity = Vec::with_capacity(expected_rows);
    let mut out_def_levels = Vec::with_capacity(if nullable { expected_rows } else { 0 });
    let mut out_nulls = 0usize;
    let mut empty_pages = 0usize;

    while out_validity.len() < expected_rows {
        vals.clear();
        def_levels.clear();
        let remaining = expected_rows - out_validity.len();
        let batch = remaining.min(256);
        let (records, values_read, levels_read) = if nullable {
            typed
                .read_records(batch, Some(&mut def_levels), None, &mut vals)
                .ok()?
        } else {
            typed.read_records(batch, None, None, &mut vals).ok()?
        };
        if records == 0 && levels_read == 0 {
            // arrow-rs's `has_next()` returns `false` after reading a 0-value data page;
            // retry a bounded number of times so it advances to subsequent non-empty pages.
            empty_pages += 1;
            if empty_pages > 64 {
                break;
            }
            continue;
        }
        empty_pages = 0;
        if nullable {
            out_def_levels.extend_from_slice(&def_levels[..levels_read]);
            let mut v_idx = 0usize;
            for &dl in &def_levels[..levels_read] {
                if dl == present_level {
                    let raw = vals.get(v_idx)?.as_bytes();
                    out_bytes.extend_from_slice(raw);
                    out_validity.push(true);
                    v_idx += 1;
                } else {
                    out_bytes.resize(out_bytes.len() + width, 0);
                    out_validity.push(false);
                    out_nulls += 1;
                }
            }
            if v_idx != values_read {
                return None;
            }
        } else {
            for val in &vals[..values_read] {
                out_bytes.extend_from_slice(val.as_bytes());
                out_validity.push(true);
            }
        }
    }

    Some((
        DecodedColumn {
            row_count: out_validity.len(),
            null_count: out_nulls,
            validity: out_validity,
            values: DecodedValues::Fixed {
                width,
                bytes: out_bytes,
            },
        },
        out_def_levels,
    ))
}

fn arrow_read_byte_array(
    reader: ArrowColumnReader,
    def_max: u8,
    expected_rows: usize,
) -> Option<(DecodedColumn, Vec<i16>)> {
    let nullable = def_max > 0;
    let present_level = i16::from(def_max);
    let mut typed = get_typed_column_reader::<ByteArrayType>(reader);
    let mut vals = Vec::new();
    let mut def_levels = Vec::new();
    let mut out_values = Vec::new();
    let mut out_offsets = Vec::with_capacity(expected_rows + 1);
    out_offsets.push(0_i32);
    let mut out_validity = Vec::with_capacity(expected_rows);
    let mut out_def_levels = Vec::with_capacity(if nullable { expected_rows } else { 0 });
    let mut out_nulls = 0usize;
    let mut empty_pages = 0usize;

    while out_validity.len() < expected_rows {
        vals.clear();
        def_levels.clear();
        let remaining = expected_rows - out_validity.len();
        let batch = remaining.min(256);
        let (records, values_read, levels_read) = if nullable {
            typed
                .read_records(batch, Some(&mut def_levels), None, &mut vals)
                .ok()?
        } else {
            typed.read_records(batch, None, None, &mut vals).ok()?
        };
        if records == 0 && levels_read == 0 {
            // arrow-rs's `has_next()` returns `false` after reading a 0-value data page;
            // retry a bounded number of times so it advances to subsequent non-empty pages.
            empty_pages += 1;
            if empty_pages > 64 {
                break;
            }
            continue;
        }
        empty_pages = 0;
        if nullable {
            out_def_levels.extend_from_slice(&def_levels[..levels_read]);
            let mut v_idx = 0usize;
            for &dl in &def_levels[..levels_read] {
                if dl == present_level {
                    let s = vals.get(v_idx)?.data();
                    if out_values.len().saturating_add(s.len()) > MAX_BYTES_OUT {
                        return None;
                    }
                    out_values.extend_from_slice(s);
                    out_validity.push(true);
                    v_idx += 1;
                } else {
                    out_validity.push(false);
                    out_nulls += 1;
                }
                out_offsets.push(i32::try_from(out_values.len()).ok()?);
            }
            if v_idx != values_read {
                return None;
            }
        } else {
            for val in &vals[..values_read] {
                let s = val.data();
                if out_values.len().saturating_add(s.len()) > MAX_BYTES_OUT {
                    return None;
                }
                out_values.extend_from_slice(s);
                out_offsets.push(i32::try_from(out_values.len()).ok()?);
                out_validity.push(true);
            }
        }
    }

    Some((
        DecodedColumn {
            row_count: out_validity.len(),
            null_count: out_nulls,
            validity: out_validity,
            values: DecodedValues::ByteArray {
                values: out_values,
                offsets: out_offsets,
            },
        },
        out_def_levels,
    ))
}

fn arrow_read_bits(
    reader: ArrowColumnReader,
    def_max: u8,
    expected_rows: usize,
) -> Option<(DecodedColumn, Vec<i16>)> {
    let nullable = def_max > 0;
    let present_level = i16::from(def_max);
    let mut typed = get_typed_column_reader::<BoolType>(reader);
    let mut vals = Vec::new();
    let mut def_levels = Vec::new();
    let mut out_bits = Vec::with_capacity(expected_rows);
    let mut out_validity = Vec::with_capacity(expected_rows);
    let mut out_def_levels = Vec::with_capacity(if nullable { expected_rows } else { 0 });
    let mut out_nulls = 0usize;
    let mut empty_pages = 0usize;

    while out_validity.len() < expected_rows {
        vals.clear();
        def_levels.clear();
        let batch = (expected_rows - out_validity.len()).min(256);
        let (records, values_read, levels_read) = if nullable {
            typed
                .read_records(batch, Some(&mut def_levels), None, &mut vals)
                .ok()?
        } else {
            typed.read_records(batch, None, None, &mut vals).ok()?
        };
        if records == 0 && levels_read == 0 {
            // As in `arrow_read_fixed`: step past 0-value data pages a bounded number of
            // times.
            empty_pages += 1;
            if empty_pages > 64 {
                break;
            }
            continue;
        }
        empty_pages = 0;
        if nullable {
            out_def_levels.extend_from_slice(&def_levels[..levels_read]);
            let mut v_idx = 0usize;
            for &dl in &def_levels[..levels_read] {
                if dl == present_level {
                    out_bits.push(*vals.get(v_idx)?);
                    out_validity.push(true);
                    v_idx += 1;
                } else {
                    out_bits.push(false);
                    out_validity.push(false);
                    out_nulls += 1;
                }
            }
            if v_idx != values_read {
                return None;
            }
        } else {
            out_bits.extend_from_slice(&vals[..values_read]);
            out_validity.resize(out_validity.len() + values_read, true);
        }
    }

    Some((
        DecodedColumn {
            row_count: out_validity.len(),
            null_count: out_nulls,
            validity: out_validity,
            values: DecodedValues::Bits { bits: out_bits },
        },
        out_def_levels,
    ))
}

fn arrow_read_column(
    arrow: &SerializedFileReader<Bytes>,
    rg: usize,
    col: usize,
    chunk: &Chunk,
    column: &ColumnFacts,
) -> Option<(DecodedColumn, Vec<i16>)> {
    let rg_reader = arrow.get_row_group(rg).ok()?;
    let col_reader = rg_reader.get_column_reader(col).ok()?;
    let def_max = chunk.definition_level_max();
    let rows = usize::try_from(chunk.value_count()).ok()?;
    let output_size = value_size(chunk);
    match (chunk.physical_type(), column.is_decimal) {
        (PhysicalType::Boolean, _) => arrow_read_bits(col_reader, def_max, rows),
        (PhysicalType::Int32, _) => {
            let (stored, defs) = arrow_read_fixed::<Int32Type>(col_reader, def_max, 4, rows)?;
            let width = output_size?;
            if width == 4 {
                Some((stored, defs))
            } else {
                let converted = convert_rows(stored, width, |value| Some(value[..width].to_vec()))?;
                Some((converted, defs))
            }
        }
        (PhysicalType::Int64, _) => arrow_read_fixed::<Int64Type>(col_reader, def_max, 8, rows),
        (PhysicalType::Float, _) => arrow_read_fixed::<FloatType>(col_reader, def_max, 4, rows),
        (PhysicalType::Double, _) => arrow_read_fixed::<DoubleType>(col_reader, def_max, 8, rows),
        (PhysicalType::ByteArray, false) => arrow_read_byte_array(col_reader, def_max, rows),
        (PhysicalType::ByteArray, true) => {
            let (stored, defs) = arrow_read_byte_array(col_reader, def_max, rows)?;
            let converted = convert_rows(stored, output_size?, |value| {
                arrow_decimal(value, output_size?)
            })?;
            Some((converted, defs))
        }
        (PhysicalType::FixedLenByteArray, false) => {
            let width = output_size?;
            arrow_read_fixed::<FixedLenByteArrayType>(col_reader, def_max, width, rows)
        }
        (PhysicalType::FixedLenByteArray, true) => {
            let width = usize::try_from(column.type_length?).ok()?;
            let (stored, defs) =
                arrow_read_fixed::<FixedLenByteArrayType>(col_reader, def_max, width, rows)?;
            let converted = convert_rows(stored, output_size?, |value| {
                arrow_decimal(value, output_size?)
            })?;
            Some((converted, defs))
        }
        (PhysicalType::Int96, _) => {
            let (stored, defs) = arrow_read_fixed::<Int96Type>(col_reader, def_max, 12, rows)?;
            let converted = convert_rows(stored, 8, |value| {
                let words: Vec<u32> = value
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| u32::from_le_bytes(*word))
                    .collect();
                let mut int96 = Int96::new();
                int96.set_data(words[0], words[1], words[2]);
                Some(int96.to_nanos().to_le_bytes().to_vec())
            })?;
            Some((converted, defs))
        }
    }
}

/// What Parkay needs to know of a column beyond its chunk to compare it with arrow-rs.
struct ColumnFacts {
    /// Whether the column is a decimal, which reads converted from a byte array.
    is_decimal: bool,
    /// The column's `type_length`, for a `FIXED_LEN_BYTE_ARRAY`.
    type_length: Option<u32>,
}

/// arrow-rs's stored values of `column` turned into fixed-width rows of `output_size`
/// bytes by `convert`, as its array readers convert them; `None` when a value does not
/// convert (arrow-rs panics on a decimal longer than its integer, and Parkay errors).
fn convert_rows(
    column: DecodedColumn,
    output_size: usize,
    convert: impl Fn(&[u8]) -> Option<Vec<u8>>,
) -> Option<DecodedColumn> {
    let mut bytes = Vec::with_capacity(column.row_count * output_size);
    for row in 0..column.row_count {
        if !column.validity[row] {
            bytes.resize(bytes.len() + output_size, 0);
            continue;
        }
        let value = match &column.values {
            DecodedValues::Fixed { width, bytes } => &bytes[row * width..(row + 1) * width],
            DecodedValues::ByteArray { values, offsets } => {
                let start = usize::try_from(offsets[row]).ok()?;
                let end = usize::try_from(offsets[row + 1]).ok()?;
                &values[start..end]
            }
            DecodedValues::Bits { .. } => return None,
        };
        bytes.extend(convert(value)?);
    }
    Some(DecodedColumn {
        values: DecodedValues::Fixed {
            width: output_size,
            bytes,
        },
        ..column
    })
}

/// The `output_size`-byte little-endian integer arrow-rs reads the big-endian
/// two's-complement decimal `value` as (`0` when empty), or `None` when it is longer.
fn arrow_decimal(value: &[u8], output_size: usize) -> Option<Vec<u8>> {
    let Some(&first) = value.first() else {
        return Some(vec![0; output_size]);
    };
    if value.len() > output_size {
        return None;
    }
    let mut extended = vec![if first & 0x80 == 0 { 0 } else { u8::MAX }; output_size];
    extended[output_size - value.len()..].copy_from_slice(value);
    extended.reverse();
    Some(extended)
}

fn assert_columns_equal(lhs: &DecodedColumn, rhs: &DecodedColumn, label: &str) {
    assert_eq!(lhs.row_count, rhs.row_count, "{label}: row_count");
    assert_eq!(lhs.null_count, rhs.null_count, "{label}: null_count");
    assert_eq!(lhs.validity, rhs.validity, "{label}: validity");
    match (&lhs.values, &rhs.values) {
        (
            DecodedValues::Fixed {
                width: lw,
                bytes: lb,
            },
            DecodedValues::Fixed {
                width: rw,
                bytes: rb,
            },
        ) => {
            assert_eq!(lw, rw, "{label}: width");
            let w = *lw;
            for (row, &valid) in lhs.validity.iter().enumerate() {
                if valid {
                    assert_eq!(
                        &lb[row * w..(row + 1) * w],
                        &rb[row * w..(row + 1) * w],
                        "{label}: fixed value at row {row}"
                    );
                }
            }
        }
        (DecodedValues::Bits { bits: lb }, DecodedValues::Bits { bits: rb }) => {
            // Both sides hold `false` for a null row, so every row compares.
            assert_eq!(lb, rb, "{label}: bits");
        }
        (
            DecodedValues::ByteArray {
                values: lv,
                offsets: lo,
            },
            DecodedValues::ByteArray {
                values: rv,
                offsets: ro,
            },
        ) => {
            assert_eq!(lo.len(), lhs.row_count + 1);
            assert_eq!(ro.len(), rhs.row_count + 1);
            for (row, &valid) in lhs.validity.iter().enumerate() {
                let ls = usize::try_from(lo[row]).unwrap();
                let le = usize::try_from(lo[row + 1]).unwrap();
                let rs = usize::try_from(ro[row]).unwrap();
                let re = usize::try_from(ro[row + 1]).unwrap();
                if valid {
                    assert_eq!(&lv[ls..le], &rv[rs..re], "{label}: byte_array at row {row}");
                } else {
                    assert_eq!(ls, le, "{label}: lhs null offset not repeated at row {row}");
                    assert_eq!(rs, re, "{label}: rhs null offset not repeated at row {row}");
                }
            }
        }
        _ => panic!("{label}: value kind mismatch"),
    }
}

fn smoke_huge_chunk(
    bytes: ChunkBytes<'_>,
    chunk: &Chunk,
    limits: &Limits,
    reader: &mut ColumnReader,
    codecs: &mut Codecs,
) {
    reader.begin(chunk, limits, ReadOptions::new());
    let _ = reader.skip(bytes, codecs, 64);
}

/// Whether every page header in `fetched` satisfies the Thrift rules arrow-rs assumes
/// (ascending field ids, schema wire types, no bool lists/maps). arrow-rs ignores wire
/// types on known fields and can lose sync on mutated headers where Parkay skips them.
///
/// A nullable chunk's V1 page with deprecated `BIT_PACKED` definition levels is not
/// comparable either: Parkay reads each level byte from its most significant bit down,
/// as the format and parquet-java's packer have it, and arrow-rs from its least (its
/// `BitReader`), and slices the levels without checking the page holds them.
///
/// Nor is a dictionary-encoded data page that holds no values, one of no rows or of
/// nothing but nulls by `validity`, what Parkay read of the chunk's rows: Parkay reads no
/// index of such a page, whatever bytes its values section holds, and arrow-rs reads the
/// first run header of every page's indices when it starts the page, and panics in
/// `BitReader::get_vlq_int` (parquet 60.2) on one longer than 9 bytes.
fn chunk_pages_arrow_comparable(fetched: &[u8], nullable: bool, validity: &[bool]) -> bool {
    let mut pos = 0usize;
    let mut row = 0usize;
    while pos < fetched.len() {
        let slice = &fetched[pos..];
        let Ok((header, header_size)) = page_header_decode(slice) else {
            break;
        };
        if !common::arrow_comparable(slice, ElementType::Struct)
            || !common::fields_ascend(slice, ElementType::Struct)
            || !common::shapes::fields_typed(slice, common::shapes::PAGE_HEADER)
            || common::walk(&mut CompactReader::new(slice, 0), ElementType::Struct, 0).is_none()
        {
            return false;
        }
        if let PageKind::Data(page) = &header.kind
            && nullable
            && page.definition_level_encoding == Encoding::BitPacked
        {
            return false;
        }
        let data_page = match &header.kind {
            PageKind::Data(page) => Some((page.value_count, page.encoding)),
            PageKind::DataV2(page) => Some((page.value_count, page.encoding)),
            PageKind::Dictionary(_) | PageKind::Index => None,
        };
        if let Some((value_count, encoding)) = data_page {
            let row_end = row.saturating_add(value_count as usize);
            let page_rows = validity.get(row..row_end).unwrap_or(&[]);
            let is_dictionary_encoded = matches!(
                encoding,
                Encoding::RleDictionary | Encoding::PlainDictionary
            );
            if is_dictionary_encoded && !page_rows.contains(&true) {
                return false;
            }
            row = row_end;
        }
        let step = (header_size as usize).saturating_add(header.compressed_size as usize);
        if step == 0 || pos.saturating_add(step) > fetched.len() {
            break;
        }
        pos += step;
    }
    true
}

type DecodedEntry = (
    usize,
    usize,
    Chunk,
    ColumnFacts,
    DecodedColumn,
    Vec<u8>,
    Vec<Vec<bool>>,
);

fn collect_repeated_ancestors(leaf: Node<'_>) -> Vec<(Node<'_>, bool)> {
    let mut anc_nodes = Vec::new();
    let mut cur = Some(leaf);
    while let Some(node) = cur {
        if node.parent().is_some() {
            match node.repetition() {
                Some(Repetition::Repeated) => anc_nodes.push((node, true)),
                Some(Repetition::Optional) if node.physical_type().is_none() => {
                    anc_nodes.push((node, false));
                }
                _ => {}
            }
        }
        cur = node.parent();
    }
    anc_nodes.reverse();
    anc_nodes
}

/// Fuzzes a repeated column chunk: reads all rows with every optional/repeated ancestor
/// attached (growing slot-indexed buffers on `Stopped::OutputFull`), verifies full `skip`
/// agrees on total row count, and verifies `skip` partway + `read` never fails when the
/// whole read succeeded.
fn fuzz_repeated_chunk(
    bytes: ChunkBytes<'_>,
    chunk: &Chunk,
    leaf: Node<'_>,
    limits: &Limits,
    reader: &mut ColumnReader,
    codecs: &mut Codecs,
) {
    let anc_nodes = collect_repeated_ancestors(leaf);
    let layout = chunk.values_layout(ReadOptions::new());
    reader.begin(chunk, limits, ReadOptions::new());
    let (mut values, mut offsets, mut validity) = (vec![0_u8; 64], vec![0_u8; 64], vec![0_u8; 16]);
    let mut anc_bufs: Vec<Vec<u8>> = anc_nodes
        .iter()
        .map(
            |&(node, is_offsets)| match (is_offsets, node.repetition_level_max()) {
                (true, 1) => vec![0_u8; (BATCH_ROWS as usize + 1) * 4],
                (false, 0) => vec![0_u8; (BATCH_ROWS as usize).div_ceil(8)],
                _ => vec![0_u8; 16],
            },
        )
        .collect();
    let mut anc_states = vec![AncestorState::default(); anc_nodes.len()];
    let mut total_rows = 0_u64;
    loop {
        let mut state = OutputState::default();
        anc_states.fill(AncestorState::default());
        let chunk_ended = loop {
            let remaining = BATCH_ROWS - state.row_count();
            if remaining == 0 {
                break false;
            }
            let step = {
                let mut anc_outs: Vec<AncestorOutput<'_>> = anc_nodes
                    .iter()
                    .zip(anc_bufs.iter_mut())
                    .zip(anc_states.iter())
                    .map(|((&(node, is_offsets), buf), &ast)| {
                        let out = if is_offsets {
                            AncestorOutput::offsets(node, buf).unwrap()
                        } else {
                            AncestorOutput::validity(node, buf)
                        };
                        out.with_state(ast)
                    })
                    .collect();
                let mut out = ColumnOutput::new(&mut values).with_validity(&mut validity);
                if matches!(layout, ValuesLayout::Variable) {
                    out = out.with_offsets(&mut offsets);
                }
                let mut out = out.with_ancestors(&mut anc_outs).with_state(state);
                let res = reader.read(bytes, codecs, &mut out, remaining);
                state = out.state();
                for (dst, src) in anc_states.iter_mut().zip(out.ancestors()) {
                    *dst = src.state();
                }
                res
            };
            let Ok(progress) = step else {
                return;
            };
            match progress.stopped() {
                Stopped::Done => break false,
                Stopped::ChunkEnd => break true,
                Stopped::OutputFull { buffer, needed } => {
                    let grow = (needed as usize).max(1);
                    let target = match buffer {
                        OutputBuffer::Values => &mut values,
                        OutputBuffer::Offsets => &mut offsets,
                        OutputBuffer::Validity => &mut validity,
                        OutputBuffer::Ancestor { index } => &mut anc_bufs[index as usize],
                    };
                    if target.len().saturating_add(grow) > MAX_BYTES_OUT {
                        return;
                    }
                    target.resize(target.len() + grow, 0);
                }
                Stopped::MissingBytes { .. } => return,
            }
        };
        total_rows += u64::from(state.row_count());
        if chunk_ended {
            break;
        }
    }

    // Full skip must agree on total row count whenever full read succeeded.
    reader.begin(chunk, limits, ReadOptions::new());
    let mut skipped_total = 0_u64;
    loop {
        let Ok(p) = reader.skip(bytes, codecs, u32::MAX) else {
            panic!("repeated skip failed where full read succeeded");
        };
        skipped_total += u64::from(p.row_count());
        match p.stopped() {
            Stopped::ChunkEnd => break,
            Stopped::Done => {}
            other => panic!("unexpected stop in repeated full skip: {other:?}"),
        }
    }
    assert_eq!(
        skipped_total, total_rows,
        "repeated full skip row count must equal full read row count"
    );
}

fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_INPUT_BYTES {
        return;
    }
    let limits = Limits::new()
        .with_footer_size_max(64 * 1024)
        .with_page_size_max(1024 * 1024);

    let Ok(Opened::File {
        metadata,
        schema: Some(schema),
    }) = open(data, data.len() as u64, &limits, None)
    else {
        return;
    };
    let rg_count = metadata.row_group_count().min(MAX_ROW_GROUPS);
    let col_count = metadata.column_count().min(MAX_COLUMNS);
    if rg_count == 0 || col_count == 0 {
        return;
    }

    let col_indices: Vec<u32> = (0..col_count).collect();
    let mut facts = ChunkFacts::new();
    let request = Request::new(Columns::Indices(&col_indices), 0..rg_count)
        .with_location()
        .with_data_page_encodings();
    if metadata.extract(&request, &mut facts).is_err() {
        return;
    }

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    let mut decoded_chunks: Vec<DecodedEntry> = Vec::new();

    for rg in 0..rg_count {
        for col in 0..col_count {
            let Some(node) = schema.column(col) else {
                continue;
            };
            let Some(loc) = facts.location(ChunkSlot {
                row_group: rg,
                column: col,
            }) else {
                continue;
            };
            let Ok(chunk) = Chunk::new(node, loc) else {
                continue;
            };
            let range = chunk.byte_range();
            let (Ok(start), Ok(end)) = (usize::try_from(range.start), usize::try_from(range.end))
            else {
                continue;
            };
            let Some(fetched) = data.get(start..end) else {
                continue;
            };
            let bytes = ChunkBytes::new(fetched, range.start);

            if chunk.repetition_level_max() > 0 {
                if chunk.value_count() <= MAX_ROWS_COMPARE {
                    fuzz_repeated_chunk(bytes, &chunk, node, &limits, &mut reader, &mut codecs);
                }
                continue;
            }
            if chunk.value_count() > MAX_ROWS_COMPARE {
                smoke_huge_chunk(bytes, &chunk, &limits, &mut reader, &mut codecs);
                continue;
            }

            let mat =
                parkay_read_materialized(bytes, &chunk, &limits, &mut reader, &mut codecs, 0, &[]);
            let skip_res = parkay_skip_all(bytes, &chunk, &limits, &mut reader, &mut codecs);

            if let ReadOutcome::Ok(decoded, _) = mat {
                assert_eq!(
                    skip_res,
                    Some(chunk.value_count()),
                    "skip must succeed with full value_count whenever read succeeded"
                );
                let thresholds = ancestor_thresholds(chunk.definition_level_max());
                let ancestor_nodes: Vec<Node<'_>> = thresholds
                    .iter()
                    .map(|&threshold| ancestor_at(node, threshold))
                    .collect();
                let parkay_ancestors = if thresholds.is_empty() {
                    Vec::new()
                } else {
                    match parkay_read_materialized(
                        bytes,
                        &chunk,
                        &limits,
                        &mut reader,
                        &mut codecs,
                        0,
                        &ancestor_nodes,
                    ) {
                        ReadOutcome::Ok(with_anc, anc_bits) => {
                            assert_columns_equal(
                                &decoded,
                                &with_anc,
                                "read vs read with ancestors",
                            );
                            anc_bits
                        }
                        ReadOutcome::SkippedBudget => Vec::new(),
                        ReadOutcome::Err => {
                            panic!("read with ancestors failed where read succeeded")
                        }
                    }
                };
                // A skip into the chunk, mostly inside a page, then a read of the rest: the
                // rows (and ancestor bitmaps) the whole read got from there on.
                if decoded.row_count > 1 {
                    let skip_count = data.len() % decoded.row_count;
                    let skip_count_u32 = u32::try_from(skip_count).unwrap();
                    let rest = parkay_read_materialized(
                        bytes,
                        &chunk,
                        &limits,
                        &mut reader,
                        &mut codecs,
                        skip_count_u32,
                        if parkay_ancestors.is_empty() {
                            &[]
                        } else {
                            &ancestor_nodes
                        },
                    );
                    match rest {
                        ReadOutcome::Ok(rest, rest_anc) => {
                            assert_columns_equal(
                                &rows_from(&decoded, skip_count),
                                &rest,
                                "read vs skip then read",
                            );
                            for (full, partial) in parkay_ancestors.iter().zip(rest_anc.iter()) {
                                assert_eq!(
                                    &full[skip_count..],
                                    partial.as_slice(),
                                    "read with ancestors vs skip then read with ancestors"
                                );
                            }
                        }
                        ReadOutcome::SkippedBudget => {}
                        ReadOutcome::Err => {
                            panic!("a skip then read failed where a whole read succeeded")
                        }
                    }
                }
                if chunk.is_dictionary_encoded()
                    && let Some(from_codes) = parkay_read_dictionary_codes(
                        bytes,
                        &chunk,
                        &limits,
                        &mut reader,
                        &mut codecs,
                    )
                {
                    assert_columns_equal(&decoded, &from_codes, "materialized vs dictionary_codes");
                }
                let facts = ColumnFacts {
                    is_decimal: matches!(node.logical_type(), Some(LogicalType::Decimal { .. })),
                    type_length: node.type_length(),
                };
                decoded_chunks.push((
                    rg as usize,
                    col as usize,
                    chunk,
                    facts,
                    decoded,
                    thresholds,
                    parkay_ancestors,
                ));
            }
        }
    }

    if decoded_chunks.is_empty() {
        return;
    }
    let footer_start = usize::try_from(metadata.footer_offset()).unwrap_or(data.len());
    let Some(footer_bytes) = data.get(footer_start..data.len().saturating_sub(8)) else {
        return;
    };
    if !common::arrow_comparable(footer_bytes, ElementType::Struct)
        || !common::fields_ascend(footer_bytes, ElementType::Struct)
        || !common::shapes::fields_typed(footer_bytes, common::shapes::FILE_META_DATA)
    {
        return;
    }
    let Ok(arrow) = SerializedFileReader::new(Bytes::copy_from_slice(data)) else {
        return;
    };
    for (rg, col, chunk, facts, parkay_col, thresholds, parkay_ancestors) in &decoded_chunks {
        let range = chunk.byte_range();
        let (Ok(start), Ok(end)) = (usize::try_from(range.start), usize::try_from(range.end))
        else {
            continue;
        };
        let Some(fetched) = data.get(start..end) else {
            continue;
        };
        let nullable = chunk.definition_level_max() > 0;
        if !chunk_pages_arrow_comparable(fetched, nullable, &parkay_col.validity) {
            continue;
        }
        let Some(arrow_chunk) = arrow
            .metadata()
            .row_groups()
            .get(*rg)
            .and_then(|row_group| row_group.columns().get(*col))
        else {
            continue;
        };
        // Some writers recorded a dictionary page offset of zero, or one at or after the
        // data pages, for a chunk with no dictionary page. Parkay ignores such an offset
        // (`Location::start`), as parquet-java and Arrow C++ do; arrow-rs starts reading
        // there anyway, so for exactly these chunks the two read different bytes and are
        // not compared. For every other chunk the two must start at the same byte.
        let data_page_offset = arrow_chunk.data_page_offset();
        let arrow_start = match arrow_chunk.dictionary_page_offset() {
            Some(dictionary) if dictionary <= 0 || dictionary >= data_page_offset => continue,
            Some(dictionary) => dictionary,
            None => data_page_offset,
        };
        assert_eq!(
            u64::try_from(arrow_start).ok(),
            Some(range.start),
            "parkay and arrow-rs start the chunk at different bytes"
        );
        if let Some((arrow_col, arrow_defs)) = arrow_read_column(&arrow, *rg, *col, chunk, facts) {
            assert_columns_equal(parkay_col, &arrow_col, "parkay vs arrow-rs");
            if !parkay_ancestors.is_empty() && arrow_defs.len() == parkay_col.row_count {
                for (&threshold, got) in thresholds.iter().zip(parkay_ancestors.iter()) {
                    let want: Vec<bool> = arrow_defs
                        .iter()
                        .map(|&dl| dl >= i16::from(threshold))
                        .collect();
                    assert_eq!(
                        got, &want,
                        "parkay vs arrow-rs ancestor validity (threshold {threshold})"
                    );
                }
            }
        }
    }
});
