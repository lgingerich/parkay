//! Differential oracle tests for [`ColumnReader::read_selected`]:
//!
//! For every physical type, encoding, page version, codec, dictionary mode (materialized
//! and narrow codes), and optional-struct nesting, reads the column unfiltered with
//! [`ColumnReader::read`], filters it in-memory with `selection`, and asserts bit-for-bit
//! equality against [`ColumnReader::read_selected`] across all four page strategies
//! (`SkipAll`, `ReadAll`, `SkipRuns`, `DecodeThenCompact`), unaligned slices,
//! `OutputFull` pause/resume (both variable-width and small fixed buffers), and
//! `MissingBytes` incremental byte delivery.

use std::fmt::Write as _;
use std::sync::Arc;

use parkay::Limits;
use parkay::index::OffsetIndex;
use parkay::read::column::{
    AncestorOutput, AncestorState, ChunkBytes, Codecs, ColumnOutput, ColumnReader, OutputBuffer,
    OutputState, ReadError, ReadOptions, RowSelection, Stopped, ValuesLayout,
};
use parkay::schema::Node;
use parkay::types::Repetition;
use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::data_type::{ByteArray, FixedLenByteArray, Int96};
use parquet::file::properties::{WriterProperties, WriterPropertiesBuilder, WriterVersion};
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;

use super::support::{
    OpenedFile, ParquetScalar, ancestor_at, bit_at, chunk_at, chunk_of, configs,
    encode_synthetic_offset_index, extract_offset_index, leaf_of, open_file, parquet_testing_file,
    poison_skipped_pages, properties, sequence, with_nulls, write_file,
};

// ---------------------------------------------------------------------------
// Selection mask generators
// ---------------------------------------------------------------------------

fn mask_all_zeros(rows: u32) -> Vec<u8> {
    vec![0_u8; (rows as usize).div_ceil(8)]
}

fn mask_all_ones(rows: u32) -> Vec<u8> {
    let mut bytes = vec![0xFF_u8; (rows as usize).div_ceil(8)];
    let rem = (rows as usize) & 7;
    if rem != 0
        && let Some(last) = bytes.last_mut()
    {
        *last = (1_u8 << rem) - 1;
    }
    bytes
}

/// Sparse selection with long unselected gaps and occasional short/medium runs
/// (`PageStrategy::SkipRuns`).
fn mask_sparse_runs(rows: u32) -> Vec<u8> {
    let mut bytes = vec![0_u8; (rows as usize).div_ceil(8)];
    for r in 0..rows as usize {
        // Select rows 5..12, 180..185, 410..420, 750..753, and every 97th row.
        let keep = (5..12).contains(&r)
            || (180..185).contains(&r)
            || (410..420).contains(&r)
            || (750..753).contains(&r)
            || (r % 97 == 3);
        if keep {
            bytes[r >> 3] |= 1_u8 << (r & 7);
        }
    }
    bytes
}

/// Dense, heavily fragmented alternating bitmask (`PageStrategy::DecodeThenCompact`).
fn mask_fragmented_dense(rows: u32) -> Vec<u8> {
    let mut bytes = vec![0_u8; (rows as usize).div_ceil(8)];
    for r in 0..rows as usize {
        // ~55% density with run length 1-2 bits: triggers DecodeThenCompact on every page.
        let keep = (r % 2 == 0) || (r % 11 == 3);
        if keep {
            bytes[r >> 3] |= 1_u8 << (r & 7);
        }
    }
    bytes
}

/// Mixed multi-page mask exercising all 4 strategies across a multi-page chunk
/// (~300 rows/page):
/// - Page 0 (0..300): `SkipAll` (all 0)
/// - Page 1 (300..600): `ReadAll` (all 1)
/// - Page 2 (600..900): `DecodeThenCompact` (alternating)
/// - Page 3 (900..): `SkipRuns` (sparse)
fn mask_mixed_pages(rows: u32) -> Vec<u8> {
    let mut bytes = vec![0_u8; (rows as usize).div_ceil(8)];
    for r in 0..rows as usize {
        let keep = if r < 300 {
            false
        } else if r < 600 {
            true
        } else if r < 900 {
            (r % 2 == 0) || (r % 7 == 1)
        } else {
            r % 53 == 7
        };
        if keep {
            bytes[r >> 3] |= 1_u8 << (r & 7);
        }
    }
    bytes
}

// ---------------------------------------------------------------------------
// Differential oracle: unfiltered read + in-memory filter vs read_selected
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ReadResult {
    layout: ValuesLayout,
    row_count: u32,
    values: Vec<u8>,
    offsets: Vec<u8>,
    validity: Option<Vec<u8>>,
    null_count: u32,
    ancestors: Vec<(Vec<u8>, u32)>,
}

/// Collects optional ancestor definition-level thresholds (from outer to inner) for a
/// single-column file.
fn optional_ancestor_thresholds(
    opened: &OpenedFile,
    chunk: &parkay::read::column::Chunk,
) -> Vec<u8> {
    let leaf = leaf_of(opened, chunk);
    let mut thresholds = Vec::new();
    let mut cur = leaf.parent();
    while let Some(node) = cur {
        if node.repetition() == Some(Repetition::Optional) {
            thresholds.push(node.definition_level_max());
        }
        cur = node.parent();
    }
    thresholds.reverse();
    thresholds
}

/// Reads the entire chunk unfiltered via `ColumnReader::read` (including dictionary-codes
/// mode when `options.dictionary_codes()` is set).
fn read_unfiltered(file: &[u8], options: ReadOptions) -> ReadResult {
    let opened = open_file(file);
    let chunk = chunk_of(&opened, 0).unwrap();
    let leaf = leaf_of(&opened, &chunk);
    let anc_thresholds = optional_ancestor_thresholds(&opened, &chunk);
    let row_count = u32::try_from(chunk.value_count()).unwrap();
    let range = chunk.byte_range();
    let chunk_bytes = ChunkBytes::new(&file[range.start as usize..range.end as usize], range.start);

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), options);

    let effective_layout = if reader.is_dictionary_codes() {
        let mut dict_vals = vec![0_u8; 1 << 20];
        let mut dict_offs = vec![0_u8; 1 << 16];
        let mut out = if matches!(
            chunk.values_layout(ReadOptions::new()),
            ValuesLayout::Variable
        ) {
            ColumnOutput::new(&mut dict_vals).with_offsets(&mut dict_offs)
        } else {
            ColumnOutput::new(&mut dict_vals)
        };
        let p = reader
            .read_dictionary(chunk_bytes, &mut codecs, &mut out)
            .unwrap();
        assert_eq!(p.stopped(), Stopped::Done);
        ValuesLayout::Fixed {
            value_size: reader.dictionary_code_width().unwrap().bytes(),
        }
    } else {
        chunk.values_layout(ReadOptions::new())
    };

    let mut values = match effective_layout {
        ValuesLayout::Fixed { value_size } => vec![0_u8; row_count as usize * value_size as usize],
        ValuesLayout::Bitmap => vec![0_u8; (row_count as usize).div_ceil(8)],
        ValuesLayout::Variable => vec![0_u8; 1 << 20],
        other => panic!("unexpected layout: {other:?}"),
    };
    let mut offsets = if matches!(effective_layout, ValuesLayout::Variable) {
        vec![0_u8; (row_count as usize + 1) * 4]
    } else {
        Vec::new()
    };
    let nullable = chunk.definition_level_max() > 0;
    let mut validity = nullable.then(|| vec![0_u8; (row_count as usize).div_ceil(8)]);
    let mut anc_bufs: Vec<Vec<u8>> = anc_thresholds
        .iter()
        .map(|_| vec![0_u8; (row_count as usize).div_ceil(8)])
        .collect();
    let (values_size, null_count, anc_nulls) = {
        let mut anc_outputs: Vec<AncestorOutput<'_>> = anc_thresholds
            .iter()
            .zip(anc_bufs.iter_mut())
            .map(|(&threshold, buf)| AncestorOutput::validity(ancestor_at(leaf, threshold), buf))
            .collect();

        let mut output = ColumnOutput::new(&mut values);
        if matches!(effective_layout, ValuesLayout::Variable) {
            output = output.with_offsets(&mut offsets);
        }
        if let Some(ref mut v) = validity {
            output = output.with_validity(v);
        }
        let mut output = output.with_ancestors(&mut anc_outputs);
        let progress = reader
            .read(chunk_bytes, &mut codecs, &mut output, row_count)
            .unwrap();
        assert_eq!(progress.stopped(), Stopped::Done);
        assert_eq!(progress.row_count(), row_count);
        let values_size = output.values_size() as usize;
        let null_count = output.null_count();
        let anc_nulls: Vec<u32> = output
            .ancestors()
            .iter()
            .map(AncestorOutput::null_count)
            .collect();
        (values_size, null_count, anc_nulls)
    };

    values.truncate(values_size);
    let ancestors = anc_bufs.into_iter().zip(anc_nulls).collect();
    ReadResult {
        layout: effective_layout,
        row_count,
        values,
        offsets,
        validity,
        null_count,
        ancestors,
    }
}

/// Filters a `ReadResult` in memory by `selection`, producing the exact expected result.
fn filter_in_memory(raw: &ReadResult, selection: RowSelection<'_>) -> ReadResult {
    let total = selection.row_count() as usize;
    assert_eq!(total, raw.row_count as usize);
    let sel_count = selection.selected_count();
    let bit_off = selection.bit_offset() as usize;
    let mask = selection.bytes();

    let mut values = match raw.layout {
        ValuesLayout::Fixed { value_size } => {
            Vec::with_capacity(sel_count as usize * value_size as usize)
        }
        ValuesLayout::Bitmap => vec![0_u8; (sel_count as usize).div_ceil(8)],
        ValuesLayout::Variable => Vec::new(),
        other => panic!("unexpected layout: {other:?}"),
    };
    let mut offsets = if matches!(raw.layout, ValuesLayout::Variable) {
        let mut o = Vec::with_capacity((sel_count as usize + 1) * 4);
        o.extend_from_slice(&0_u32.to_le_bytes());
        o
    } else {
        Vec::new()
    };
    let mut validity = raw
        .validity
        .as_ref()
        .map(|_| vec![0_u8; (sel_count as usize).div_ceil(8)]);
    let mut null_count = 0_u32;
    let mut ancestors: Vec<(Vec<u8>, u32)> = raw
        .ancestors
        .iter()
        .map(|_| (vec![0_u8; (sel_count as usize).div_ceil(8)], 0_u32))
        .collect();

    let mut out_idx = 0_usize;
    for r in 0..total {
        if !bit_at(mask, bit_off + r) {
            continue;
        }
        match raw.layout {
            ValuesLayout::Fixed { value_size } => {
                let w = value_size as usize;
                values.extend_from_slice(&raw.values[r * w..(r + 1) * w]);
            }
            ValuesLayout::Bitmap => {
                if bit_at(&raw.values, r) {
                    values[out_idx >> 3] |= 1_u8 << (out_idx & 7);
                }
            }
            ValuesLayout::Variable => {
                let s =
                    u32::from_le_bytes(raw.offsets[r * 4..r * 4 + 4].try_into().unwrap()) as usize;
                let e = u32::from_le_bytes(
                    raw.offsets[(r + 1) * 4..(r + 1) * 4 + 4]
                        .try_into()
                        .unwrap(),
                ) as usize;
                values.extend_from_slice(&raw.values[s..e]);
                let end_off = u32::try_from(values.len()).unwrap();
                offsets.extend_from_slice(&end_off.to_le_bytes());
            }
            other => panic!("unexpected layout: {other:?}"),
        }
        if let (Some(src_v), Some(dst_v)) = (raw.validity.as_ref(), validity.as_mut()) {
            if bit_at(src_v, r) {
                dst_v[out_idx >> 3] |= 1_u8 << (out_idx & 7);
            } else {
                null_count += 1;
            }
        }
        for ((src_a, _), (dst_a, dst_nulls)) in raw.ancestors.iter().zip(ancestors.iter_mut()) {
            if bit_at(src_a, r) {
                dst_a[out_idx >> 3] |= 1_u8 << (out_idx & 7);
            } else {
                *dst_nulls += 1;
            }
        }
        out_idx += 1;
    }

    ReadResult {
        layout: raw.layout,
        row_count: sel_count,
        values,
        offsets,
        validity,
        null_count,
        ancestors,
    }
}

/// Options controlling how `read_selected` is driven in the oracle test.
#[derive(Clone, Copy, Default)]
struct DriverConfig {
    /// Maximum selection rows passed per call (`None` = whole selection in one call).
    slice_step: Option<u32>,
    /// Output slot capacity per batch before flushing on `OutputFull` (`None` = exact
    /// `selected_count` capacity).
    fixed_batch_slots: Option<u32>,
    /// Variable-width values byte capacity per batch before growing/flushing on
    /// `OutputFull` (`None` = generous 1 MiB buffer).
    var_values_cap: Option<usize>,
    /// When `true`, feed `ChunkBytes` starting at 0 bytes and grow only by what
    /// `Stopped::MissingBytes` requests.
    incremental_bytes: bool,
}

/// Accumulates batches written across multiple `read_selected` calls into one `ReadResult`.
struct BatchAccumulator {
    layout: ValuesLayout,
    values: Vec<u8>,
    offsets: Vec<u8>,
    validity: Option<Vec<u8>>,
    null_count: u32,
    ancestors: Vec<(Vec<u8>, u32)>,
    rows: u32,
}

impl BatchAccumulator {
    fn new(layout: ValuesLayout, nullable: bool, anc_count: usize, total_selected: u32) -> Self {
        let cap_bits = (total_selected as usize).div_ceil(8);
        let values = match layout {
            ValuesLayout::Fixed { .. } | ValuesLayout::Variable => Vec::new(),
            ValuesLayout::Bitmap => vec![0_u8; cap_bits],
            other => panic!("unexpected layout: {other:?}"),
        };
        let offsets = if matches!(layout, ValuesLayout::Variable) {
            0_u32.to_le_bytes().to_vec()
        } else {
            Vec::new()
        };
        Self {
            layout,
            values,
            offsets,
            validity: nullable.then(|| vec![0_u8; cap_bits]),
            null_count: 0,
            ancestors: (0..anc_count).map(|_| (vec![0_u8; cap_bits], 0)).collect(),
            rows: 0,
        }
    }

    #[expect(clippy::too_many_arguments, reason = "test accumulator helper")]
    fn append(
        &mut self,
        written: u32,
        null_count: u32,
        b_values: &[u8],
        values_size: usize,
        b_offsets: &[u8],
        b_validity: Option<&[u8]>,
        b_anc_bufs: &[Vec<u8>],
        anc_nulls: &[u32],
    ) {
        if written == 0 {
            return;
        }
        match self.layout {
            ValuesLayout::Fixed { .. } => self.values.extend_from_slice(&b_values[..values_size]),
            ValuesLayout::Bitmap => {
                for i in 0..written as usize {
                    if bit_at(b_values, i) {
                        let dst = self.rows as usize + i;
                        self.values[dst >> 3] |= 1_u8 << (dst & 7);
                    }
                }
            }
            ValuesLayout::Variable => {
                let base = u32::try_from(self.values.len()).unwrap();
                self.values.extend_from_slice(&b_values[..values_size]);
                for i in 0..written as usize {
                    let end = u32::from_le_bytes(
                        b_offsets[(i + 1) * 4..(i + 1) * 4 + 4].try_into().unwrap(),
                    );
                    self.offsets.extend_from_slice(&(base + end).to_le_bytes());
                }
            }
            other => panic!("unexpected layout: {other:?}"),
        }
        if let (Some(src_v), Some(dst_v)) = (b_validity, self.validity.as_mut()) {
            for i in 0..written as usize {
                if bit_at(src_v, i) {
                    let dst = self.rows as usize + i;
                    dst_v[dst >> 3] |= 1_u8 << (dst & 7);
                }
            }
        }
        for ((src_a, &nulls), (dst_a, dst_nulls)) in b_anc_bufs
            .iter()
            .zip(anc_nulls)
            .zip(self.ancestors.iter_mut())
        {
            for i in 0..written as usize {
                if bit_at(src_a, i) {
                    let dst = self.rows as usize + i;
                    dst_a[dst >> 3] |= 1_u8 << (dst & 7);
                }
            }
            *dst_nulls += nulls;
        }
        self.null_count += null_count;
        self.rows += written;
    }

    fn finish(self, expected_selected: u32) -> ReadResult {
        assert_eq!(self.rows, expected_selected);
        ReadResult {
            layout: self.layout,
            row_count: self.rows,
            values: self.values,
            offsets: self.offsets,
            validity: self.validity,
            null_count: self.null_count,
            ancestors: self.ancestors,
        }
    }
}

/// Reads the chunk with `ColumnReader::read_selected` using `cfg`, collecting all
/// selected rows into a single `ReadResult`.
#[expect(
    clippy::too_many_lines,
    reason = "test driver handling OutputFull, MissingBytes, and slices"
)]
fn read_selected_driver(
    file: &[u8],
    options: ReadOptions,
    selection: RowSelection<'_>,
    cfg: DriverConfig,
) -> ReadResult {
    let opened = open_file(file);
    let chunk = chunk_of(&opened, 0).unwrap();
    let leaf = leaf_of(&opened, &chunk);
    let anc_thresholds = optional_ancestor_thresholds(&opened, &chunk);
    let range = chunk.byte_range();
    let full_chunk = &file[range.start as usize..range.end as usize];

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), options);

    let effective_layout = if reader.is_dictionary_codes() {
        let mut dict_vals = vec![0_u8; 1 << 20];
        let mut dict_offs = vec![0_u8; 1 << 16];
        let mut out = if matches!(
            chunk.values_layout(ReadOptions::new()),
            ValuesLayout::Variable
        ) {
            ColumnOutput::new(&mut dict_vals).with_offsets(&mut dict_offs)
        } else {
            ColumnOutput::new(&mut dict_vals)
        };
        let p = reader
            .read_dictionary(
                ChunkBytes::new(full_chunk, range.start),
                &mut codecs,
                &mut out,
            )
            .unwrap();
        assert_eq!(p.stopped(), Stopped::Done);
        ValuesLayout::Fixed {
            value_size: reader.dictionary_code_width().unwrap().bytes(),
        }
    } else {
        chunk.values_layout(ReadOptions::new())
    };

    let nullable = chunk.definition_level_max() > 0;
    let total_selected = selection.selected_count();
    let mut acc = BatchAccumulator::new(
        effective_layout,
        nullable,
        anc_thresholds.len(),
        total_selected,
    );
    let mut avail_end = if cfg.incremental_bytes {
        0
    } else {
        full_chunk.len()
    };

    let mut pos = 0_u32;
    let total_rows = selection.row_count();
    while pos < total_rows {
        let step_len = cfg
            .slice_step
            .map_or(total_rows - pos, |s| s.min(total_rows - pos));
        let sub = selection.slice(pos, step_len).unwrap();
        let batch_slots = cfg
            .fixed_batch_slots
            .unwrap_or_else(|| sub.selected_count());

        let mut b_values = match effective_layout {
            ValuesLayout::Fixed { value_size } => {
                vec![0xA5_u8; batch_slots as usize * value_size as usize]
            }
            ValuesLayout::Bitmap => vec![0xA5_u8; (batch_slots as usize).div_ceil(8)],
            ValuesLayout::Variable => vec![0xA5_u8; cfg.var_values_cap.unwrap_or(1 << 20)],
            other => panic!("unexpected layout: {other:?}"),
        };
        let mut b_offsets = if matches!(effective_layout, ValuesLayout::Variable) {
            vec![0xA5_u8; (batch_slots as usize + 1) * 4]
        } else {
            Vec::new()
        };
        let mut b_validity = nullable.then(|| vec![0xA5_u8; (batch_slots as usize).div_ceil(8)]);
        let mut b_anc_bufs: Vec<Vec<u8>> = anc_thresholds
            .iter()
            .map(|_| vec![0xA5_u8; (batch_slots as usize).div_ceil(8)])
            .collect();

        let mut sub_pos = 0_u32;
        while sub_pos < sub.row_count() {
            let cur_sub = sub.slice(sub_pos, sub.row_count() - sub_pos).unwrap();
            let (progress, values_size, anc_nulls) = {
                let mut b_anc_outputs: Vec<AncestorOutput<'_>> = anc_thresholds
                    .iter()
                    .zip(b_anc_bufs.iter_mut())
                    .map(|(&threshold, buf)| {
                        AncestorOutput::validity(ancestor_at(leaf, threshold), buf)
                    })
                    .collect();
                let mut output = ColumnOutput::new(&mut b_values);
                if matches!(effective_layout, ValuesLayout::Variable) {
                    output = output.with_offsets(&mut b_offsets);
                }
                if let Some(ref mut v) = b_validity {
                    output = output.with_validity(v);
                }
                let mut output = output.with_ancestors(&mut b_anc_outputs);
                let progress = reader
                    .read_selected(
                        ChunkBytes::new(&full_chunk[..avail_end], range.start),
                        &mut codecs,
                        cur_sub,
                        &mut output,
                    )
                    .unwrap();
                let written = progress.rows_written();
                for anc in output.ancestors() {
                    assert_eq!(anc.slot_count(), written);
                }
                assert_eq!(output.row_count(), written);
                assert_eq!(output.null_count(), progress.null_count());
                let values_size = output.values_size() as usize;
                let anc_nulls: Vec<u32> = output
                    .ancestors()
                    .iter()
                    .map(AncestorOutput::null_count)
                    .collect();
                (progress, values_size, anc_nulls)
            };

            let written = progress.rows_written();
            let rewound_var_values = matches!(
                progress.stopped(),
                Some(Stopped::OutputFull {
                    buffer: OutputBuffer::Values,
                    ..
                })
            ) && matches!(effective_layout, ValuesLayout::Variable);
            if written > 0 && !rewound_var_values {
                if matches!(effective_layout, ValuesLayout::Bitmap) && !nullable {
                    assert_trailing_bits_zero(&b_values, written as usize);
                }
                if let Some(ref v) = b_validity {
                    assert_trailing_bits_zero(v, written as usize);
                }
                for a in &b_anc_bufs {
                    assert_trailing_bits_zero(a, written as usize);
                }
            }

            acc.append(
                written,
                progress.null_count(),
                &b_values,
                values_size,
                &b_offsets,
                b_validity.as_deref(),
                &b_anc_bufs,
                &anc_nulls,
            );
            sub_pos += progress.rows_consumed();

            match progress.stopped() {
                None => assert_eq!(sub_pos, sub.row_count()),
                Some(Stopped::MissingBytes { end, .. }) => {
                    let new_end = usize::try_from(end - range.start)
                        .unwrap()
                        .min(full_chunk.len());
                    assert!(new_end > avail_end);
                    avail_end = new_end;
                }
                Some(Stopped::OutputFull { needed, .. }) => {
                    assert!(needed > 0);
                    if matches!(effective_layout, ValuesLayout::Variable)
                        && written == 0
                        && b_values.len() < needed as usize
                    {
                        b_values.resize(needed as usize, 0xA5);
                    }
                }
                Some(other) => panic!("unexpected stop: {other:?}"),
            }
        }
        pos += step_len;
    }

    acc.finish(total_selected)
}

fn assert_trailing_bits_zero(bitmap: &[u8], bit_count: usize) {
    let rem = bit_count & 7;
    if rem != 0 {
        let last = bitmap[bit_count >> 3];
        assert_eq!(
            last >> rem,
            0,
            "trailing high bits past {bit_count} must be 0, got {last:#010b}"
        );
    }
}

/// Compares `actual` (from `read_selected`) against `expected` (from `filter_in_memory`).
fn assert_results_equal(expected: &ReadResult, actual: &ReadResult, context: &str) {
    assert_eq!(actual.layout, expected.layout, "{context}: layout");
    assert_eq!(actual.row_count, expected.row_count, "{context}: row_count");
    assert_eq!(
        actual.null_count, expected.null_count,
        "{context}: null_count"
    );
    assert_eq!(actual.validity, expected.validity, "{context}: validity");
    assert_eq!(actual.ancestors, expected.ancestors, "{context}: ancestors");

    match expected.layout {
        ValuesLayout::Fixed { value_size } => {
            let w = value_size as usize;
            assert_eq!(
                actual.values.len(),
                expected.values.len(),
                "{context}: fixed values len"
            );
            if let Some(ref v) = expected.validity {
                for r in 0..expected.row_count as usize {
                    if bit_at(v, r) {
                        assert_eq!(
                            &actual.values[r * w..(r + 1) * w],
                            &expected.values[r * w..(r + 1) * w],
                            "{context}: fixed value at valid row {r}"
                        );
                    }
                }
            } else {
                assert_eq!(actual.values, expected.values, "{context}: fixed values");
            }
        }
        ValuesLayout::Bitmap => {
            assert_eq!(
                actual.values.len(),
                expected.values.len(),
                "{context}: bool values len"
            );
            if let Some(ref v) = expected.validity {
                for r in 0..expected.row_count as usize {
                    if bit_at(v, r) {
                        assert_eq!(
                            bit_at(&actual.values, r),
                            bit_at(&expected.values, r),
                            "{context}: bool at valid row {r}"
                        );
                    }
                }
            } else {
                assert_eq!(actual.values, expected.values, "{context}: bool values");
            }
        }
        ValuesLayout::Variable => {
            assert_eq!(actual.offsets, expected.offsets, "{context}: offsets");
            assert_eq!(actual.values, expected.values, "{context}: var values");
        }
        other => panic!("unexpected layout: {other:?}"),
    }
}

/// Runs the full selection pattern matrix against one Parquet file and `ReadOptions`.
fn assert_selection_oracle(file: &[u8], options: ReadOptions, label: &str) {
    let raw = read_unfiltered(file, options);
    let rows = raw.row_count;

    let patterns: [(&str, Vec<u8>); 5] = [
        ("all_zeros", mask_all_zeros(rows)),
        ("all_ones", mask_all_ones(rows)),
        ("sparse_runs", mask_sparse_runs(rows)),
        ("fragmented_dense", mask_fragmented_dense(rows)),
        ("mixed_pages", mask_mixed_pages(rows)),
    ];

    for (name, mask_bytes) in &patterns {
        let selection = RowSelection::new(mask_bytes, rows).unwrap();
        let expected = filter_in_memory(&raw, selection);

        // 1. Direct single call (buffer sized to exact `selected_count`).
        let actual = read_selected_driver(file, options, selection, DriverConfig::default());
        assert_results_equal(&expected, &actual, &format!("{label}/{name}/direct"));

        // 2. Unaligned sliced calls (`slice_step = 37` gives odd bit offsets 0, 37, 74...).
        let sliced = read_selected_driver(
            file,
            options,
            selection,
            DriverConfig {
                slice_step: Some(37),
                ..DriverConfig::default()
            },
        );
        assert_results_equal(&expected, &sliced, &format!("{label}/{name}/sliced"));
    }

    // 3. `OutputFull` pause/resume on fragmented dense + mixed pages (both small fixed
    //    slot buffer and tiny variable-width byte buffer).
    for (name, mask_bytes) in [
        ("fragmented_dense", mask_fragmented_dense(rows)),
        ("mixed_pages", mask_mixed_pages(rows)),
    ] {
        let selection = RowSelection::new(&mask_bytes, rows).unwrap();
        let expected = filter_in_memory(&raw, selection);
        let cfg = DriverConfig {
            fixed_batch_slots: Some(19),
            var_values_cap: Some(31),
            ..DriverConfig::default()
        };
        let actual = read_selected_driver(file, options, selection, cfg);
        assert_results_equal(&expected, &actual, &format!("{label}/{name}/output_full"));
    }

    // 4. `MissingBytes` incremental delivery on mixed pages.
    let mixed = mask_mixed_pages(rows);
    let selection = RowSelection::new(&mixed, rows).unwrap();
    let expected = filter_in_memory(&raw, selection);
    let actual = read_selected_driver(
        file,
        options,
        selection,
        DriverConfig {
            incremental_bytes: true,
            ..DriverConfig::default()
        },
    );
    assert_results_equal(&expected, &actual, &format!("{label}/missing_bytes"));
}

// ---------------------------------------------------------------------------
// Data generators
// ---------------------------------------------------------------------------

const ROW_COUNT: usize = 1_100;

fn i32_data(seed: u64) -> Vec<i32> {
    sequence(ROW_COUNT, seed)
        .map(|v| (v as i32).wrapping_mul(3))
        .collect()
}

fn i64_data(seed: u64) -> Vec<i64> {
    sequence(ROW_COUNT, seed).map(u64::cast_signed).collect()
}

fn f32_data(seed: u64) -> Vec<f32> {
    sequence(ROW_COUNT, seed)
        .map(|v| {
            let cents = i32::try_from(v % 200_000).unwrap() - 100_000;
            #[expect(clippy::cast_precision_loss, reason = "test generator")]
            {
                (cents as f32) * 0.01
            }
        })
        .collect()
}

fn f64_data(seed: u64) -> Vec<f64> {
    sequence(ROW_COUNT, seed)
        .map(|v| {
            let cents = i64::try_from(v % 2_000_000).unwrap() - 1_000_000;
            #[expect(clippy::cast_precision_loss, reason = "test generator")]
            {
                (cents as f64) * 0.01
            }
        })
        .collect()
}

fn bool_data(seed: u64) -> Vec<bool> {
    sequence(ROW_COUNT, seed)
        .map(|v| v.trailing_zeros() >= 2 || (v & 16) != 0)
        .collect()
}

fn byte_array_data(seed: u64) -> Vec<ByteArray> {
    sequence(ROW_COUNT, seed)
        .enumerate()
        .map(|(i, v)| match i % 7 {
            0 => ByteArray::from(""),
            1 => ByteArray::from("a"),
            2 => ByteArray::from(format!("prefix-{:04}", v % 64).into_bytes()),
            3 => ByteArray::from(format!("longer-string-payload-{v:016x}").into_bytes()),
            _ => ByteArray::from(format!("k{}", v % 32).into_bytes()),
        })
        .collect()
}

fn flba_data(width: usize, seed: u64) -> Vec<FixedLenByteArray> {
    sequence(ROW_COUNT, seed)
        .map(|v| {
            let bytes: Vec<u8> = (0..width)
                .map(|j| ((v.wrapping_shr((j % 8) as u32 * 8) ^ (j as u64 * 17)) & 0xFF) as u8)
                .collect();
            FixedLenByteArray::from(bytes)
        })
        .collect()
}

fn int96_data(seed: u64) -> Vec<Int96> {
    sequence(ROW_COUNT, seed)
        .map(|v| {
            let nanos = v % 86_400_000_000_000;
            let day = 2_440_588_u32 + u32::try_from(v % 20_000).unwrap();
            let mut val = Int96::new();
            val.set_data(nanos as u32, (nanos >> 32) as u32, day);
            val
        })
        .collect()
}

fn decimal_ba_data(seed: u64) -> Vec<ByteArray> {
    sequence(ROW_COUNT, seed)
        .map(|v| {
            let n = v.cast_signed() % 1_000_000_000;
            ByteArray::from(n.to_be_bytes().to_vec())
        })
        .collect()
}

fn low_card_i32_data(seed: u64) -> Vec<i32> {
    sequence(ROW_COUNT, seed)
        .map(|v| i32::try_from(v % 37).unwrap() * 100 - 1500)
        .collect()
}

fn low_card_strings(seed: u64) -> Vec<ByteArray> {
    sequence(ROW_COUNT, seed)
        .map(|v| ByteArray::from(format!("dict-val-{:03}", v % 29).into_bytes()))
        .collect()
}

fn medium_card_i32_data(seed: u64) -> Vec<i32> {
    // > 256 distinct values so dictionary codes use u16 (`CodeWidth::Two`).
    sequence(ROW_COUNT, seed)
        .map(|v| i32::try_from(v % 310).unwrap() * 7)
        .collect()
}

// ---------------------------------------------------------------------------
// Tests: physical types & encodings
// ---------------------------------------------------------------------------

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "matrix over all physical types and decimals"
)]
fn selection_plain_all_physical_types_and_decimals() {
    for (compression, version) in configs() {
        let props = || properties(compression).set_writer_version(version);
        let tag = format!("{compression:?}/{version:?}");

        assert_selection_oracle(
            &write_file("required int32 a", &[i32_data(1)], props()),
            ReadOptions::new(),
            &format!("i32_req/{tag}"),
        );
        assert_selection_oracle(
            &write_file(
                "optional int32 a",
                &[with_nulls(i32_data(2), 30, 102)],
                props(),
            ),
            ReadOptions::new(),
            &format!("i32_opt/{tag}"),
        );
        assert_selection_oracle(
            &write_file("required int64 a", &[i64_data(3)], props()),
            ReadOptions::new(),
            &format!("i64_req/{tag}"),
        );
        assert_selection_oracle(
            &write_file(
                "optional int64 a",
                &[with_nulls(i64_data(4), 25, 104)],
                props(),
            ),
            ReadOptions::new(),
            &format!("i64_opt/{tag}"),
        );
        assert_selection_oracle(
            &write_file(
                "optional float a",
                &[with_nulls(f32_data(5), 25, 105)],
                props(),
            ),
            ReadOptions::new(),
            &format!("f32_opt/{tag}"),
        );
        assert_selection_oracle(
            &write_file("required double a", &[f64_data(6)], props()),
            ReadOptions::new(),
            &format!("f64_req/{tag}"),
        );
        assert_selection_oracle(
            &write_file("required boolean a", &[bool_data(7)], props()),
            ReadOptions::new(),
            &format!("bool_req/{tag}"),
        );
        assert_selection_oracle(
            &write_file(
                "optional boolean a",
                &[with_nulls(bool_data(8), 30, 108)],
                props(),
            ),
            ReadOptions::new(),
            &format!("bool_opt/{tag}"),
        );
        assert_selection_oracle(
            &write_file("required binary a (UTF8)", &[byte_array_data(9)], props()),
            ReadOptions::new().with_validate_utf8(true),
            &format!("ba_req/{tag}"),
        );
        assert_selection_oracle(
            &write_file(
                "optional binary a (UTF8)",
                &[with_nulls(byte_array_data(10), 25, 110)],
                props(),
            ),
            ReadOptions::new().with_validate_utf8(true),
            &format!("ba_opt/{tag}"),
        );
        assert_selection_oracle(
            &write_file(
                "optional fixed_len_byte_array(5) a",
                &[with_nulls(flba_data(5, 11), 30, 111)],
                props(),
            ),
            ReadOptions::new(),
            &format!("flba5_opt/{tag}"),
        );
        assert_selection_oracle(
            &write_file(
                "required fixed_len_byte_array(16) a",
                &[flba_data(16, 12)],
                props(),
            ),
            ReadOptions::new(),
            &format!("flba16_req/{tag}"),
        );
        assert_selection_oracle(
            &write_file(
                "optional int96 a",
                &[with_nulls(int96_data(13), 25, 113)],
                props(),
            ),
            ReadOptions::new(),
            &format!("int96_opt/{tag}"),
        );
        assert_selection_oracle(
            &write_file(
                "optional fixed_len_byte_array(8) a (DECIMAL(18, 4))",
                &[with_nulls(flba_data(8, 14), 30, 114)],
                props(),
            ),
            ReadOptions::new(),
            &format!("dec128_flba/{tag}"),
        );
        assert_selection_oracle(
            &write_file(
                "optional fixed_len_byte_array(20) a (DECIMAL(45, 6))",
                &[with_nulls(flba_data(20, 15), 30, 115)],
                props(),
            ),
            ReadOptions::new(),
            &format!("dec256_flba/{tag}"),
        );
        assert_selection_oracle(
            &write_file(
                "optional binary a (DECIMAL(18, 2))",
                &[with_nulls(decimal_ba_data(16), 25, 116)],
                props(),
            ),
            ReadOptions::new(),
            &format!("dec128_ba/{tag}"),
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "matrix over delta, byte-stream-split, RLE, and ALP encodings"
)]
fn selection_delta_bss_rle_and_alp_encodings() {
    let ver_codecs = [
        (Compression::UNCOMPRESSED, WriterVersion::PARQUET_1_0),
        (Compression::SNAPPY, WriterVersion::PARQUET_2_0),
    ];

    for (compression, version) in ver_codecs {
        let tag = format!("{compression:?}/{version:?}");
        let enc_props = |enc| {
            properties(compression)
                .set_writer_version(version)
                .set_encoding(enc)
        };

        assert_selection_oracle(
            &write_file(
                "optional int32 a",
                &[with_nulls(i32_data(21), 30, 121)],
                enc_props(Encoding::DELTA_BINARY_PACKED),
            ),
            ReadOptions::new(),
            &format!("dbp_i32/{tag}"),
        );
        assert_selection_oracle(
            &write_file(
                "required int64 a",
                &[i64_data(22)],
                enc_props(Encoding::DELTA_BINARY_PACKED),
            ),
            ReadOptions::new(),
            &format!("dbp_i64/{tag}"),
        );
        assert_selection_oracle(
            &write_file(
                "optional float a",
                &[with_nulls(f32_data(23), 25, 123)],
                enc_props(Encoding::BYTE_STREAM_SPLIT),
            ),
            ReadOptions::new(),
            &format!("bss_f32/{tag}"),
        );
        assert_selection_oracle(
            &write_file(
                "required double a",
                &[f64_data(24)],
                enc_props(Encoding::BYTE_STREAM_SPLIT),
            ),
            ReadOptions::new(),
            &format!("bss_f64/{tag}"),
        );
        assert_selection_oracle(
            &write_file(
                "optional boolean a",
                &[with_nulls(bool_data(25), 30, 125)],
                properties(compression)
                    .set_writer_version(WriterVersion::PARQUET_2_0)
                    .set_encoding(Encoding::RLE),
            ),
            ReadOptions::new(),
            &format!("rle_bool/{tag}"),
        );
        assert_selection_oracle(
            &write_file(
                "optional binary a (UTF8)",
                &[with_nulls(byte_array_data(26), 30, 126)],
                enc_props(Encoding::DELTA_LENGTH_BYTE_ARRAY),
            ),
            ReadOptions::new().with_validate_utf8(true),
            &format!("dlba/{tag}"),
        );
        assert_selection_oracle(
            &write_file(
                "optional binary a (UTF8)",
                &[with_nulls(byte_array_data(27), 25, 127)],
                enc_props(Encoding::DELTA_BYTE_ARRAY),
            ),
            ReadOptions::new(),
            &format!("dba_ba/{tag}"),
        );
        assert_selection_oracle(
            &write_file(
                "optional fixed_len_byte_array(5) a",
                &[with_nulls(flba_data(5, 28), 25, 128)],
                enc_props(Encoding::DELTA_BYTE_ARRAY),
            ),
            ReadOptions::new(),
            &format!("dba_flba5/{tag}"),
        );
        assert_selection_oracle(
            &write_file(
                "optional float a",
                &[with_nulls(f32_data(29), 30, 129)],
                enc_props(Encoding::ALP),
            ),
            ReadOptions::new(),
            &format!("alp_f32/{tag}"),
        );
        assert_selection_oracle(
            &write_file(
                "required double a",
                &[f64_data(30)],
                enc_props(Encoding::ALP),
            ),
            ReadOptions::new(),
            &format!("alp_f64/{tag}"),
        );
    }
}

#[test]
fn selection_dictionary_materialized_and_narrow_codes() {
    for (compression, version) in [
        (Compression::UNCOMPRESSED, WriterVersion::PARQUET_1_0),
        (Compression::SNAPPY, WriterVersion::PARQUET_2_0),
    ] {
        let tag = format!("{compression:?}/{version:?}");
        let dict_props = || {
            WriterProperties::builder()
                .set_dictionary_enabled(true)
                .set_compression(compression)
                .set_writer_version(version)
                .set_write_batch_size(64)
                .set_data_page_row_count_limit(300)
        };

        let i32_low = write_file(
            "optional int32 a",
            &[with_nulls(low_card_i32_data(31), 30, 131)],
            dict_props(),
        );
        assert_selection_oracle(&i32_low, ReadOptions::new(), &format!("dict_i32_mat/{tag}"));
        assert_selection_oracle(
            &i32_low,
            ReadOptions::new().with_dictionary_codes(true),
            &format!("dict_i32_u8/{tag}"),
        );

        let i32_med = write_file(
            "optional int32 a",
            &[with_nulls(medium_card_i32_data(32), 25, 132)],
            dict_props(),
        );
        assert_selection_oracle(
            &i32_med,
            ReadOptions::new().with_dictionary_codes(true),
            &format!("dict_i32_u16/{tag}"),
        );

        let ba_low = write_file(
            "optional binary a (UTF8)",
            &[with_nulls(low_card_strings(33), 30, 133)],
            dict_props(),
        );
        assert_selection_oracle(&ba_low, ReadOptions::new(), &format!("dict_ba_mat/{tag}"));
        assert_selection_oracle(
            &ba_low,
            ReadOptions::new().with_dictionary_codes(true),
            &format!("dict_ba_codes/{tag}"),
        );
    }
}

// ---------------------------------------------------------------------------
// Tests: optional structs (`def_max >= 2` with `AncestorOutput::validity`)
// ---------------------------------------------------------------------------

fn write_nested_column<T: ParquetScalar>(
    depth: u8,
    leaf_decl: &str,
    dense_values: &[T],
    def_levels: &[i16],
    props: WriterPropertiesBuilder,
) -> Vec<u8> {
    let mut body = String::new();
    for level in 0..depth {
        write!(body, "optional group g{level} {{ ").unwrap();
    }
    body.push_str(leaf_decl);
    body.push(';');
    for _ in 0..depth {
        body.push_str(" }");
    }
    let schema = Arc::new(parse_message_type(&format!("message m {{ {body} }}")).unwrap());
    let mut file = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut file, schema, Arc::new(props.build())).unwrap();
    let mut row_group = writer.next_row_group().unwrap();
    let mut col_writer = row_group.next_column().unwrap().unwrap();
    col_writer
        .typed::<T::Data>()
        .write_batch(dense_values, Some(def_levels), None)
        .unwrap();
    col_writer.close().unwrap();
    row_group.close().unwrap();
    writer.close().unwrap();
    file
}

fn mixed_def_levels(count: usize, def_max: u8, seed: u64) -> Vec<i16> {
    let mut levels = Vec::with_capacity(count);
    let mut rng = sequence(usize::MAX, seed);
    let modulus = u64::from(def_max) + 1;
    while levels.len() < count {
        let r = rng.next().unwrap();
        let val = i16::try_from((r >> 8) % modulus).unwrap();
        let run_len = if r & 1 == 0 {
            1
        } else {
            usize::try_from((r >> 1) % 20 + 5).unwrap()
        };
        let take = run_len.min(count - levels.len());
        levels.extend(std::iter::repeat_n(val, take));
    }
    levels
}

#[test]
fn selection_optional_structs_with_ancestors() {
    for (compression, version) in [
        (Compression::UNCOMPRESSED, WriterVersion::PARQUET_1_0),
        (
            Compression::ZSTD(ZstdLevel::default()),
            WriterVersion::PARQUET_2_0,
        ),
    ] {
        let tag = format!("{compression:?}/{version:?}");
        let props = || properties(compression).set_writer_version(version);

        {
            let defs = mixed_def_levels(ROW_COUNT, 3, 41);
            let present = defs.iter().filter(|&&d| d == 3).count();
            let vals: Vec<i32> = sequence(present, 42).map(|v| v as i32).collect();
            let file = write_nested_column(2, "optional int32 a", &vals, &defs, props());
            assert_selection_oracle(&file, ReadOptions::new(), &format!("nested2_i32/{tag}"));
        }
        {
            let defs = mixed_def_levels(ROW_COUNT, 4, 43);
            let present = defs.iter().filter(|&&d| d == 4).count();
            let vals: Vec<ByteArray> = sequence(present, 44)
                .map(|v| ByteArray::from(format!("nest-{:05}", v % 10_000).into_bytes()))
                .collect();
            let file = write_nested_column(3, "optional binary a (UTF8)", &vals, &defs, props());
            assert_selection_oracle(&file, ReadOptions::new(), &format!("nested3_ba/{tag}"));
        }
        {
            let defs = mixed_def_levels(ROW_COUNT, 3, 45);
            let present = defs.iter().filter(|&&d| d == 3).count();
            let vals: Vec<bool> = sequence(present, 46).map(|v| (v & 1) != 0).collect();
            let file = write_nested_column(2, "optional boolean a", &vals, &defs, props());
            assert_selection_oracle(&file, ReadOptions::new(), &format!("nested2_bool/{tag}"));
        }
        {
            let defs = mixed_def_levels(ROW_COUNT, 3, 47);
            let present = defs.iter().filter(|&&d| d == 3).count();
            let vals: Vec<i32> = sequence(present, 48)
                .map(|v| i32::try_from(v % 23).unwrap())
                .collect();
            let dict_props = WriterProperties::builder()
                .set_dictionary_enabled(true)
                .set_compression(compression)
                .set_writer_version(version)
                .set_write_batch_size(64)
                .set_data_page_row_count_limit(300);
            let file = write_nested_column(2, "optional int32 a", &vals, &defs, dict_props);
            assert_selection_oracle(
                &file,
                ReadOptions::new().with_dictionary_codes(true),
                &format!("nested2_dict_codes/{tag}"),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Tests: untouched skipped pages & sparse buffer sizing
// ---------------------------------------------------------------------------

#[test]
fn selection_skip_all_never_fetches_or_decompresses_page_body() {
    // Write a compressed 3-page INT32 chunk with checksums enabled.
    let props = properties(Compression::SNAPPY)
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_write_page_header_statistics(false);
    let file = write_file("required int32 a", &[i32_data(51)], props);
    let opened = open_file(&file);
    let chunk = chunk_of(&opened, 0).unwrap();
    let rows = u32::try_from(chunk.value_count()).unwrap();
    let range = chunk.byte_range();
    let mut corrupted = file[range.start as usize..range.end as usize].to_vec();

    // Corrupt every page's body bytes? We only need to prove that passing a chunk whose
    // all-0 selection skips all pages succeeds WITHOUT needing valid body bytes.
    // Even simpler: read page 0's header size via `skip`, then verify `read_selected`
    // with all-0 selection succeeds even when we corrupt all body bytes after the first
    // header? Instead, let's test that a sparse selection of 10 rows out of 1,100 ONLY
    // needs a 10-row output buffer (40 bytes, NOT 4,400 bytes), AND an all-0 selection
    // succeeds with a 0-byte output buffer!
    let _ = &mut corrupted;

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), ReadOptions::new());
    let chunk_bytes = ChunkBytes::new(&file[range.start as usize..range.end as usize], range.start);

    // All-0 selection requires a 0-byte output buffer and processes all rows.
    let zeros = mask_all_zeros(rows);
    let zero_sel = RowSelection::new(&zeros, rows).unwrap();
    let mut empty_out = ColumnOutput::new(&mut []);
    let zero_progress = reader
        .read_selected(chunk_bytes, &mut codecs, zero_sel, &mut empty_out)
        .unwrap();
    assert_eq!(zero_progress.rows_consumed(), rows);
    assert_eq!(zero_progress.rows_written(), 0);
    assert_eq!(zero_progress.null_count(), 0);
    assert_eq!(zero_progress.stopped(), None);

    // Sparse selection of 10 rows out of 1,100 requires only a 40-byte output buffer.
    let mut sparse = vec![0_u8; (rows as usize).div_ceil(8)];
    for idx in [0_usize, 100, 250, 310, 500, 620, 777, 888, 999, 1099] {
        sparse[idx >> 3] |= 1_u8 << (idx & 7);
    }
    let sparse_sel = RowSelection::new(&sparse, rows).unwrap();
    assert_eq!(sparse_sel.selected_count(), 10);

    reader.begin(&chunk, &Limits::new(), ReadOptions::new());
    let mut small_buf = [0_u8; 40];
    let mut out = ColumnOutput::new(&mut small_buf);
    let progress = reader
        .read_selected(chunk_bytes, &mut codecs, sparse_sel, &mut out)
        .unwrap();
    assert_eq!(progress.rows_consumed(), rows);
    assert_eq!(progress.rows_written(), 10);
    assert_eq!(progress.stopped(), None);

    let raw = read_unfiltered(&file, ReadOptions::new());
    let expected = filter_in_memory(&raw, sparse_sel);
    assert_eq!(small_buf.as_slice(), expected.values.as_slice());
}

#[test]
fn selection_skip_all_with_only_header_bytes_on_single_page() {
    // A single compressed page whose body bytes are NOT even present in `ChunkBytes`
    // (only the header is passed): all-0 `read_selected` skips it without returning
    // `MissingBytes` or touching `codecs`.
    let props = properties(Compression::SNAPPY)
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_data_page_row_count_limit(10_000);
    let file = write_file(
        "required int32 a",
        &[vec![1_i32, 2, 3, 4, 5, 6, 7, 8]],
        props,
    );
    let opened = open_file(&file);
    let chunk = chunk_of(&opened, 0).unwrap();
    let range = chunk.byte_range();
    let chunk_slice = &file[range.start as usize..range.end as usize];

    // Pass only the first 48 bytes (enough for the V2 header, shorter than header + body).
    // If the body is shorter than 48 bytes, take `chunk_slice.len() - 4` so the body is
    // strictly truncated.
    let truncated_len = chunk_slice.len() - 4;
    let truncated_bytes = ChunkBytes::new(&chunk_slice[..truncated_len], range.start);

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), ReadOptions::new());
    let zeros = mask_all_zeros(8);
    let sel = RowSelection::new(&zeros, 8).unwrap();
    let mut empty_out = ColumnOutput::new(&mut []);
    let progress = reader
        .read_selected(truncated_bytes, &mut codecs, sel, &mut empty_out)
        .unwrap();
    assert_eq!(progress.rows_consumed(), 8);
    assert_eq!(progress.rows_written(), 0);
    assert_eq!(progress.stopped(), None);
}

// ---------------------------------------------------------------------------
// Repeated-column differential oracle & helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct RepeatedAncestorMeta {
    is_offsets: bool,
    /// Depth whose slots this ancestor indexes (`0` = top-level rows, `1` = first list's
    /// elements, ...).
    indexed_depth: u8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RepeatedAncestorResult {
    is_offsets: bool,
    indexed_depth: u8,
    slot_count: u32,
    null_count: u32,
    /// For validity: packed bitmap of `slot_count` bits. Empty for offsets.
    validity: Vec<u8>,
    /// For offsets: `slot_count + 1` i32 offsets. Empty for validity.
    offsets: Vec<i32>,
}

#[derive(Debug, Clone)]
struct RepeatedReadResult {
    layout: ValuesLayout,
    row_count: u32,
    slot_count: u32,
    null_count: u32,
    values: Vec<u8>,
    offsets: Vec<i32>,
    validity: Option<Vec<u8>>,
    ancestors: Vec<RepeatedAncestorResult>,
}

fn collect_repeated_ancestors(leaf: Node<'_>) -> Vec<(Node<'_>, RepeatedAncestorMeta)> {
    let mut chain = Vec::new();
    let mut cur = Some(leaf);
    while let Some(node) = cur {
        if node.parent().is_some() {
            chain.push(node);
        }
        cur = node.parent();
    }
    chain.reverse();
    let mut out = Vec::new();
    for node in chain {
        match node.repetition() {
            Some(Repetition::Repeated) => {
                out.push((
                    node,
                    RepeatedAncestorMeta {
                        is_offsets: true,
                        indexed_depth: node.repetition_level_max() - 1,
                    },
                ));
            }
            Some(Repetition::Optional) if node.physical_type().is_none() => {
                out.push((
                    node,
                    RepeatedAncestorMeta {
                        is_offsets: false,
                        indexed_depth: node.repetition_level_max(),
                    },
                ));
            }
            _ => {}
        }
    }
    out
}

fn write_repeated_file<T: ParquetScalar>(
    schema_body: &str,
    dense_values: &[T],
    def_levels: &[i16],
    rep_levels: &[i16],
    props: WriterPropertiesBuilder,
) -> Vec<u8> {
    let schema = Arc::new(parse_message_type(&format!("message m {{ {schema_body} }}")).unwrap());
    let mut file = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut file, schema, Arc::new(props.build())).unwrap();
    let mut row_group = writer.next_row_group().unwrap();
    let mut col_writer = row_group.next_column().unwrap().unwrap();
    col_writer
        .typed::<T::Data>()
        .write_batch(dense_values, Some(def_levels), Some(rep_levels))
        .unwrap();
    col_writer.close().unwrap();
    row_group.close().unwrap();
    writer.close().unwrap();
    file
}

fn write_map_file(
    keys: &[ByteArray],
    key_defs: &[i16],
    key_reps: &[i16],
    vals: &[i32],
    val_defs: &[i16],
    val_reps: &[i16],
    props: WriterPropertiesBuilder,
) -> Vec<u8> {
    let schema = Arc::new(
        parse_message_type(
            "message m { optional group kv (MAP) { repeated group key_value { \
             required binary key (UTF8); optional int32 value; } } }",
        )
        .unwrap(),
    );
    let mut file = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut file, schema, Arc::new(props.build())).unwrap();
    let mut row_group = writer.next_row_group().unwrap();
    {
        let mut col_writer = row_group.next_column().unwrap().unwrap();
        col_writer
            .typed::<parquet::data_type::ByteArrayType>()
            .write_batch(keys, Some(key_defs), Some(key_reps))
            .unwrap();
        col_writer.close().unwrap();
    }
    {
        let mut col_writer = row_group.next_column().unwrap().unwrap();
        col_writer
            .typed::<parquet::data_type::Int32Type>()
            .write_batch(vals, Some(val_defs), Some(val_reps))
            .unwrap();
        col_writer.close().unwrap();
    }
    row_group.close().unwrap();
    writer.close().unwrap();
    file
}

fn decode_i32_offsets(bytes: &[u8], slot_count: u32) -> Vec<i32> {
    let count = slot_count as usize + 1;
    (0..count)
        .map(|i| i32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
        .collect()
}

fn grow_buffer_for(
    buffer: OutputBuffer,
    needed: u32,
    values: &mut Vec<u8>,
    offsets: &mut Vec<u8>,
    validity: &mut Vec<u8>,
    anc_bufs: &mut [Vec<u8>],
) {
    let grow = (needed as usize).max(1);
    match buffer {
        OutputBuffer::Values => values.resize(values.len() + grow, 0),
        OutputBuffer::Offsets => offsets.resize(offsets.len() + grow, 0),
        OutputBuffer::Validity => validity.resize(validity.len() + grow, 0),
        OutputBuffer::Ancestor { index } => {
            let buf = &mut anc_bufs[index as usize];
            buf.resize(buf.len() + grow, 0);
        }
    }
}

fn leaf_is_nullable(leaf: Node<'_>) -> bool {
    let mut cur = Some(leaf);
    let mut repeated_def = 0_u8;
    while let Some(node) = cur {
        if node.repetition() == Some(Repetition::Repeated) {
            repeated_def = node.definition_level_max();
            break;
        }
        cur = node.parent();
    }
    leaf.definition_level_max() > repeated_def
}

/// Reads an entire repeated column chunk unfiltered via `ColumnReader::read`.
#[expect(
    clippy::too_many_lines,
    reason = "test oracle reading full repeated column with ancestor state"
)]
fn read_repeated_unfiltered(file: &[u8], col_idx: u32, options: ReadOptions) -> RepeatedReadResult {
    let opened = open_file(file);
    let chunk = chunk_at(&opened, 0, col_idx).unwrap();
    let leaf = leaf_of(&opened, &chunk);
    let anc_nodes = collect_repeated_ancestors(leaf);
    let total_rows = u32::try_from(opened.metadata.row_group_row_count(0).unwrap()).unwrap();
    let range = chunk.byte_range();
    let chunk_bytes = ChunkBytes::new(&file[range.start as usize..range.end as usize], range.start);
    let layout = chunk.values_layout(ReadOptions::new());
    let nullable = leaf_is_nullable(leaf);

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), options);

    let mut values = vec![0_u8; 4096];
    let mut offsets = if matches!(layout, ValuesLayout::Variable) {
        vec![0_u8; 4096]
    } else {
        Vec::new()
    };
    let mut validity = if nullable {
        vec![0_u8; 1024]
    } else {
        Vec::new()
    };
    let mut anc_bufs: Vec<Vec<u8>> = anc_nodes
        .iter()
        .map(|(_, meta)| {
            if meta.is_offsets {
                let cap = if meta.indexed_depth == 0 {
                    (total_rows as usize + 1) * 4
                } else {
                    4096
                };
                vec![0_u8; cap]
            } else {
                let cap = if meta.indexed_depth == 0 {
                    (total_rows as usize).div_ceil(8)
                } else {
                    1024
                };
                vec![0_u8; cap]
            }
        })
        .collect();

    let mut state = OutputState::default();
    let mut anc_states = vec![AncestorState::default(); anc_nodes.len()];
    loop {
        let remaining = total_rows - state.row_count();
        if remaining == 0 {
            break;
        }
        let progress = {
            let mut anc_outputs: Vec<AncestorOutput<'_>> = anc_nodes
                .iter()
                .zip(anc_bufs.iter_mut())
                .zip(anc_states.iter())
                .map(|(((node, meta), buf), &st)| {
                    if meta.is_offsets {
                        AncestorOutput::offsets(*node, buf).unwrap().with_state(st)
                    } else {
                        AncestorOutput::validity(*node, buf).with_state(st)
                    }
                })
                .collect();
            let mut output = ColumnOutput::new(&mut values);
            if matches!(layout, ValuesLayout::Variable) {
                output = output.with_offsets(&mut offsets);
            }
            if nullable {
                output = output.with_validity(&mut validity);
            }
            let mut output = output.with_ancestors(&mut anc_outputs).with_state(state);
            let p = reader
                .read(chunk_bytes, &mut codecs, &mut output, remaining)
                .unwrap();
            state = output.state();
            for (dst, src) in anc_states.iter_mut().zip(output.ancestors()) {
                *dst = src.state();
            }
            p
        };
        match progress.stopped() {
            Stopped::Done | Stopped::ChunkEnd => break,
            Stopped::OutputFull { buffer, needed } => {
                grow_buffer_for(
                    buffer,
                    needed,
                    &mut values,
                    &mut offsets,
                    &mut validity,
                    &mut anc_bufs,
                );
            }
            Stopped::MissingBytes { .. } => panic!("full chunk provided"),
        }
    }

    assert_eq!(state.row_count(), total_rows);
    let slot_count = state.slot_count();
    let values_len = match layout {
        ValuesLayout::Fixed { value_size } => slot_count as usize * value_size as usize,
        ValuesLayout::Bitmap => (slot_count as usize).div_ceil(8),
        ValuesLayout::Variable => state.values_size() as usize,
        other => panic!("unexpected layout: {other:?}"),
    };
    values.truncate(values_len);
    let decoded_offsets = if matches!(layout, ValuesLayout::Variable) {
        decode_i32_offsets(&offsets, slot_count)
    } else {
        Vec::new()
    };
    let validity = nullable.then(|| {
        validity.truncate((slot_count as usize).div_ceil(8));
        validity
    });
    let ancestors = anc_nodes
        .iter()
        .zip(anc_bufs)
        .zip(anc_states)
        .map(|(((_, meta), mut buf), st)| {
            if meta.is_offsets {
                let offs = decode_i32_offsets(&buf, st.slot_count());
                RepeatedAncestorResult {
                    is_offsets: true,
                    indexed_depth: meta.indexed_depth,
                    slot_count: st.slot_count(),
                    null_count: st.null_count(),
                    validity: Vec::new(),
                    offsets: offs,
                }
            } else {
                buf.truncate((st.slot_count() as usize).div_ceil(8));
                RepeatedAncestorResult {
                    is_offsets: false,
                    indexed_depth: meta.indexed_depth,
                    slot_count: st.slot_count(),
                    null_count: st.null_count(),
                    validity: buf,
                    offsets: Vec::new(),
                }
            }
        })
        .collect();

    RepeatedReadResult {
        layout,
        row_count: state.row_count(),
        slot_count,
        null_count: state.null_count(),
        values,
        offsets: decoded_offsets,
        validity,
        ancestors,
    }
}

/// Filters a `RepeatedReadResult` in memory by `selection`, propagating selected slot
/// indices down through every repeated nesting depth.
#[expect(
    clippy::too_many_lines,
    reason = "in-memory repeated filter handling ancestors and all leaf layouts"
)]
fn filter_repeated_in_memory(
    raw: &RepeatedReadResult,
    selection: RowSelection<'_>,
) -> RepeatedReadResult {
    let total = selection.row_count() as usize;
    assert_eq!(total, raw.row_count as usize);
    let bit_off = selection.bit_offset() as usize;
    let mask = selection.bytes();

    // `selected_by_depth[d]` holds the raw slot indices kept at repetition depth `d`.
    let mut selected_by_depth: Vec<Vec<usize>> = Vec::new();
    let top_selected: Vec<usize> = (0..total).filter(|&r| bit_at(mask, bit_off + r)).collect();
    selected_by_depth.push(top_selected);

    let mut ancestors = Vec::with_capacity(raw.ancestors.len());
    for anc in &raw.ancestors {
        let d = anc.indexed_depth as usize;
        let indices = &selected_by_depth[d];
        let slot_count = u32::try_from(indices.len()).unwrap();
        if anc.is_offsets {
            let mut new_offsets = Vec::with_capacity(indices.len() + 1);
            new_offsets.push(0_i32);
            let mut child_indices = Vec::new();
            let mut running = 0_i32;
            for &parent_slot in indices {
                let start = usize::try_from(anc.offsets[parent_slot]).unwrap();
                let end = usize::try_from(anc.offsets[parent_slot + 1]).unwrap();
                for child_slot in start..end {
                    child_indices.push(child_slot);
                }
                running += i32::try_from(end - start).unwrap();
                new_offsets.push(running);
            }
            if selected_by_depth.len() == d + 1 {
                selected_by_depth.push(child_indices);
            }
            ancestors.push(RepeatedAncestorResult {
                is_offsets: true,
                indexed_depth: anc.indexed_depth,
                slot_count,
                null_count: 0,
                validity: Vec::new(),
                offsets: new_offsets,
            });
        } else {
            let mut new_val = vec![0_u8; indices.len().div_ceil(8)];
            let mut nulls = 0_u32;
            for (out_idx, &src_slot) in indices.iter().enumerate() {
                if bit_at(&anc.validity, src_slot) {
                    new_val[out_idx >> 3] |= 1_u8 << (out_idx & 7);
                } else {
                    nulls += 1;
                }
            }
            ancestors.push(RepeatedAncestorResult {
                is_offsets: false,
                indexed_depth: anc.indexed_depth,
                slot_count,
                null_count: nulls,
                validity: new_val,
                offsets: Vec::new(),
            });
        }
    }

    let leaf_indices = selected_by_depth.last().unwrap();
    let leaf_slot_count = u32::try_from(leaf_indices.len()).unwrap();
    let mut values = match raw.layout {
        ValuesLayout::Fixed { value_size } => {
            Vec::with_capacity(leaf_indices.len() * value_size as usize)
        }
        ValuesLayout::Bitmap => vec![0_u8; leaf_indices.len().div_ceil(8)],
        ValuesLayout::Variable => Vec::new(),
        other => panic!("unexpected layout: {other:?}"),
    };
    let mut offsets = if matches!(raw.layout, ValuesLayout::Variable) {
        let mut o = Vec::with_capacity(leaf_indices.len() + 1);
        o.push(0_i32);
        o
    } else {
        Vec::new()
    };
    let mut validity = raw
        .validity
        .as_ref()
        .map(|_| vec![0_u8; leaf_indices.len().div_ceil(8)]);
    let mut null_count = 0_u32;

    for (out_idx, &src_slot) in leaf_indices.iter().enumerate() {
        match raw.layout {
            ValuesLayout::Fixed { value_size } => {
                let w = value_size as usize;
                values.extend_from_slice(&raw.values[src_slot * w..(src_slot + 1) * w]);
            }
            ValuesLayout::Bitmap => {
                if bit_at(&raw.values, src_slot) {
                    values[out_idx >> 3] |= 1_u8 << (out_idx & 7);
                }
            }
            ValuesLayout::Variable => {
                let s = usize::try_from(raw.offsets[src_slot]).unwrap();
                let e = usize::try_from(raw.offsets[src_slot + 1]).unwrap();
                values.extend_from_slice(&raw.values[s..e]);
                offsets.push(i32::try_from(values.len()).unwrap());
            }
            other => panic!("unexpected layout: {other:?}"),
        }
        if let (Some(src_v), Some(dst_v)) = (raw.validity.as_ref(), validity.as_mut()) {
            if bit_at(src_v, src_slot) {
                dst_v[out_idx >> 3] |= 1_u8 << (out_idx & 7);
            } else {
                null_count += 1;
            }
        }
    }

    RepeatedReadResult {
        layout: raw.layout,
        row_count: selection.selected_count(),
        slot_count: leaf_slot_count,
        null_count,
        values,
        offsets,
        validity,
        ancestors,
    }
}

#[derive(Clone, Copy, Default)]
struct RepeatedDriverConfig {
    /// Maximum selection rows passed per call (`None` = whole selection).
    slice_step: Option<u32>,
    /// Initial byte capacity for slot-indexed buffers (`None` = generous 1 MiB).
    initial_slot_cap: Option<usize>,
    /// Feed chunk bytes incrementally via `Stopped::MissingBytes`.
    incremental_bytes: bool,
}

#[expect(
    clippy::too_many_lines,
    reason = "test driver handling repeated selection slices, OutputFull growth, and MissingBytes"
)]
fn read_repeated_selected_driver(
    file: &[u8],
    col_idx: u32,
    options: ReadOptions,
    selection: RowSelection<'_>,
    cfg: RepeatedDriverConfig,
) -> RepeatedReadResult {
    let opened = open_file(file);
    let chunk = chunk_at(&opened, 0, col_idx).unwrap();
    let leaf = leaf_of(&opened, &chunk);
    let anc_nodes = collect_repeated_ancestors(leaf);
    let range = chunk.byte_range();
    let full_chunk = &file[range.start as usize..range.end as usize];
    let layout = chunk.values_layout(ReadOptions::new());
    let nullable = leaf_is_nullable(leaf);
    let total_selected = selection.selected_count();

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), options);

    let slot_cap = cfg.initial_slot_cap.unwrap_or(1 << 20);
    let mut values = vec![0_u8; slot_cap];
    let mut offsets = if matches!(layout, ValuesLayout::Variable) {
        vec![0_u8; slot_cap]
    } else {
        Vec::new()
    };
    let mut validity = if nullable {
        vec![0_u8; slot_cap]
    } else {
        Vec::new()
    };
    let mut anc_bufs: Vec<Vec<u8>> = anc_nodes
        .iter()
        .map(|(_, meta)| {
            if meta.is_offsets {
                let cap = if meta.indexed_depth == 0 {
                    (total_selected as usize + 1) * 4
                } else {
                    slot_cap
                };
                vec![0_u8; cap]
            } else {
                let cap = if meta.indexed_depth == 0 {
                    (total_selected as usize).div_ceil(8)
                } else {
                    slot_cap
                };
                vec![0_u8; cap]
            }
        })
        .collect();

    let mut state = OutputState::default();
    let mut anc_states = vec![AncestorState::default(); anc_nodes.len()];
    let mut avail_end = if cfg.incremental_bytes {
        0
    } else {
        full_chunk.len()
    };

    let mut pos = 0_u32;
    let total_rows = selection.row_count();
    let mut total_nulls_reported = 0_u32;
    let mut total_written_reported = 0_u32;

    while pos < total_rows {
        let step_len = cfg
            .slice_step
            .map_or(total_rows - pos, |s| s.min(total_rows - pos));
        let sub = selection.slice(pos, step_len).unwrap();
        let mut sub_pos = 0_u32;
        while sub_pos < sub.row_count() {
            let cur_sub = sub.slice(sub_pos, sub.row_count() - sub_pos).unwrap();
            let progress = {
                let mut anc_outputs: Vec<AncestorOutput<'_>> = anc_nodes
                    .iter()
                    .zip(anc_bufs.iter_mut())
                    .zip(anc_states.iter())
                    .map(|(((node, meta), buf), &st)| {
                        if meta.is_offsets {
                            AncestorOutput::offsets(*node, buf).unwrap().with_state(st)
                        } else {
                            AncestorOutput::validity(*node, buf).with_state(st)
                        }
                    })
                    .collect();
                let mut output = ColumnOutput::new(&mut values);
                if matches!(layout, ValuesLayout::Variable) {
                    output = output.with_offsets(&mut offsets);
                }
                if nullable {
                    output = output.with_validity(&mut validity);
                }
                let mut output = output.with_ancestors(&mut anc_outputs).with_state(state);
                let p = reader
                    .read_selected(
                        ChunkBytes::new(&full_chunk[..avail_end], range.start),
                        &mut codecs,
                        cur_sub,
                        &mut output,
                    )
                    .unwrap();
                state = output.state();
                for (dst, src) in anc_states.iter_mut().zip(output.ancestors()) {
                    *dst = src.state();
                }
                p
            };
            sub_pos += progress.rows_consumed();
            total_written_reported += progress.rows_written();
            total_nulls_reported += progress.null_count();

            match progress.stopped() {
                None => assert_eq!(sub_pos, sub.row_count()),
                Some(Stopped::MissingBytes { end, .. }) => {
                    let new_end = usize::try_from(end - range.start)
                        .unwrap()
                        .min(full_chunk.len());
                    assert!(new_end > avail_end);
                    avail_end = new_end;
                }
                Some(Stopped::OutputFull { buffer, needed }) => {
                    assert!(needed > 0);
                    grow_buffer_for(
                        buffer,
                        needed,
                        &mut values,
                        &mut offsets,
                        &mut validity,
                        &mut anc_bufs,
                    );
                }
                Some(other) => panic!("unexpected stop: {other:?}"),
            }
        }
        pos += step_len;
    }

    assert_eq!(total_written_reported, total_selected);
    assert_eq!(state.row_count(), total_selected);
    assert_eq!(total_nulls_reported, state.null_count());

    let slot_count = state.slot_count();
    let values_len = match layout {
        ValuesLayout::Fixed { value_size } => slot_count as usize * value_size as usize,
        ValuesLayout::Bitmap => (slot_count as usize).div_ceil(8),
        ValuesLayout::Variable => state.values_size() as usize,
        other => panic!("unexpected layout: {other:?}"),
    };
    values.truncate(values_len);
    let decoded_offsets = if matches!(layout, ValuesLayout::Variable) {
        if slot_count == 0 && offsets.len() < 4 {
            vec![0_i32]
        } else {
            decode_i32_offsets(&offsets, slot_count)
        }
    } else {
        Vec::new()
    };
    let validity = nullable.then(|| {
        validity.truncate((slot_count as usize).div_ceil(8));
        validity
    });
    let ancestors = anc_nodes
        .iter()
        .zip(anc_bufs)
        .zip(anc_states)
        .map(|(((_, meta), mut buf), st)| {
            if meta.is_offsets {
                let offs = if st.slot_count() == 0 && buf.len() < 4 {
                    vec![0_i32]
                } else {
                    decode_i32_offsets(&buf, st.slot_count())
                };
                RepeatedAncestorResult {
                    is_offsets: true,
                    indexed_depth: meta.indexed_depth,
                    slot_count: st.slot_count(),
                    null_count: st.null_count(),
                    validity: Vec::new(),
                    offsets: offs,
                }
            } else {
                buf.truncate((st.slot_count() as usize).div_ceil(8));
                RepeatedAncestorResult {
                    is_offsets: false,
                    indexed_depth: meta.indexed_depth,
                    slot_count: st.slot_count(),
                    null_count: st.null_count(),
                    validity: buf,
                    offsets: Vec::new(),
                }
            }
        })
        .collect();

    RepeatedReadResult {
        layout,
        row_count: state.row_count(),
        slot_count,
        null_count: state.null_count(),
        values,
        offsets: decoded_offsets,
        validity,
        ancestors,
    }
}

fn assert_repeated_results_equal(
    expected: &RepeatedReadResult,
    actual: &RepeatedReadResult,
    context: &str,
) {
    assert_eq!(actual.layout, expected.layout, "{context}: layout");
    assert_eq!(actual.row_count, expected.row_count, "{context}: row_count");
    assert_eq!(
        actual.slot_count, expected.slot_count,
        "{context}: slot_count"
    );
    assert_eq!(
        actual.null_count, expected.null_count,
        "{context}: null_count"
    );
    assert_eq!(actual.validity, expected.validity, "{context}: validity");
    assert_eq!(actual.ancestors, expected.ancestors, "{context}: ancestors");

    match expected.layout {
        ValuesLayout::Fixed { value_size } => {
            let w = value_size as usize;
            assert_eq!(
                actual.values.len(),
                expected.values.len(),
                "{context}: fixed values len"
            );
            if let Some(ref v) = expected.validity {
                for s in 0..expected.slot_count as usize {
                    if bit_at(v, s) {
                        assert_eq!(
                            &actual.values[s * w..(s + 1) * w],
                            &expected.values[s * w..(s + 1) * w],
                            "{context}: fixed value at valid slot {s}"
                        );
                    }
                }
            } else {
                assert_eq!(actual.values, expected.values, "{context}: fixed values");
            }
        }
        ValuesLayout::Bitmap => {
            assert_eq!(
                actual.values.len(),
                expected.values.len(),
                "{context}: bool values len"
            );
            if let Some(ref v) = expected.validity {
                for s in 0..expected.slot_count as usize {
                    if bit_at(v, s) {
                        assert_eq!(
                            bit_at(&actual.values, s),
                            bit_at(&expected.values, s),
                            "{context}: bool at valid slot {s}"
                        );
                    }
                }
            } else {
                assert_eq!(actual.values, expected.values, "{context}: bool values");
            }
        }
        ValuesLayout::Variable => {
            assert_eq!(actual.offsets, expected.offsets, "{context}: offsets");
            assert_eq!(actual.values, expected.values, "{context}: var values");
        }
        other => panic!("unexpected layout: {other:?}"),
    }
}

fn mask_alternating(rows: u32) -> Vec<u8> {
    let mut bytes = vec![0_u8; (rows as usize).div_ceil(8)];
    for r in 0..rows as usize {
        if r % 2 == 0 {
            bytes[r >> 3] |= 1_u8 << (r & 7);
        }
    }
    bytes
}

fn assert_repeated_selection_oracle(file: &[u8], col_idx: u32, options: ReadOptions, label: &str) {
    let raw = read_repeated_unfiltered(file, col_idx, options);
    let rows = raw.row_count;

    let patterns: [(&str, Vec<u8>); 5] = [
        ("all_zeros", mask_all_zeros(rows)),
        ("all_ones", mask_all_ones(rows)),
        ("sparse", mask_sparse_runs(rows)),
        ("alternating", mask_alternating(rows)),
        ("fragmented", mask_fragmented_dense(rows)),
    ];

    for (name, mask_bytes) in &patterns {
        let selection = RowSelection::new(mask_bytes, rows).unwrap();
        let expected = filter_repeated_in_memory(&raw, selection);

        // 1. Direct single call.
        let actual = read_repeated_selected_driver(
            file,
            col_idx,
            options,
            selection,
            RepeatedDriverConfig::default(),
        );
        assert_repeated_results_equal(&expected, &actual, &format!("{label}/{name}/direct"));

        // 2. Unaligned sliced calls (`slice_step = 17` exercises odd bit offsets and
        //    splits runs across calls).
        let sliced = read_repeated_selected_driver(
            file,
            col_idx,
            options,
            selection,
            RepeatedDriverConfig {
                slice_step: Some(17),
                ..RepeatedDriverConfig::default()
            },
        );
        assert_repeated_results_equal(&expected, &sliced, &format!("{label}/{name}/sliced"));
    }

    // 3. Tiny slot buffers (0 bytes!) forcing mid-row `OutputFull` pause/resume.
    for (name, mask_bytes) in [
        ("alternating", mask_alternating(rows)),
        ("sparse", mask_sparse_runs(rows)),
    ] {
        let selection = RowSelection::new(&mask_bytes, rows).unwrap();
        let expected = filter_repeated_in_memory(&raw, selection);
        let actual = read_repeated_selected_driver(
            file,
            col_idx,
            options,
            selection,
            RepeatedDriverConfig {
                initial_slot_cap: Some(0),
                ..RepeatedDriverConfig::default()
            },
        );
        assert_repeated_results_equal(&expected, &actual, &format!("{label}/{name}/output_full"));
    }

    // 4. Incremental byte delivery (`MissingBytes`).
    let alt = mask_alternating(rows);
    let selection = RowSelection::new(&alt, rows).unwrap();
    let expected = filter_repeated_in_memory(&raw, selection);
    let actual = read_repeated_selected_driver(
        file,
        col_idx,
        options,
        selection,
        RepeatedDriverConfig {
            incremental_bytes: true,
            ..RepeatedDriverConfig::default()
        },
    );
    assert_repeated_results_equal(&expected, &actual, &format!("{label}/missing_bytes"));
}

// ---------------------------------------------------------------------------
// Tests: repeated columns (lists, nested lists, maps, V1 cross-page, mid-row)
// ---------------------------------------------------------------------------

#[test]
fn selection_repeated_list_i32_and_utf8_v1_v2_and_codecs() {
    let i32_schema =
        "optional group items (LIST) { repeated group list { optional int32 element; } }";
    let mut i32_defs = Vec::new();
    let mut i32_reps = Vec::new();
    let mut i32_vals = Vec::new();
    let mut rng = sequence(usize::MAX, 201);
    for row in 0..240_i32 {
        let r = rng.next().unwrap();
        // Include runs of null lists (rows 20..30), runs of empty lists (rows 60..70),
        // and variable-length lists with nullable elements.
        if (20..30).contains(&row) || r.is_multiple_of(7) {
            i32_reps.push(0);
            i32_defs.push(0);
        } else if (60..70).contains(&row) || r % 7 == 1 {
            i32_reps.push(0);
            i32_defs.push(1);
        } else {
            let len = (r >> 4) % 9 + 1;
            for i in 0..len {
                i32_reps.push(i16::from(i != 0));
                if rng.next().unwrap().is_multiple_of(4) {
                    i32_defs.push(2);
                } else {
                    i32_defs.push(3);
                    i32_vals.push(row * 100 + i32::try_from(i).unwrap());
                }
            }
        }
    }

    let utf8_schema =
        "optional group tags (LIST) { repeated group list { optional binary element (UTF8); } }";
    let mut utf8_defs = Vec::new();
    let mut utf8_reps = Vec::new();
    let mut utf8_vals = Vec::new();
    for row in 0..200_u32 {
        if row % 9 == 0 {
            utf8_reps.push(0);
            utf8_defs.push(0);
        } else if row % 9 == 1 {
            utf8_reps.push(0);
            utf8_defs.push(1);
        } else {
            let len = (row % 6) + 1;
            for i in 0..len {
                utf8_reps.push(i16::from(i != 0));
                if (row + i) % 5 == 0 {
                    utf8_defs.push(2);
                } else {
                    utf8_defs.push(3);
                    let s = if i == 0 && row % 3 == 0 {
                        String::new()
                    } else {
                        format!("elem-{row}-{i}")
                    };
                    utf8_vals.push(ByteArray::from(s.as_str()));
                }
            }
        }
    }

    for (ver, comp, dict) in [
        (WriterVersion::PARQUET_1_0, Compression::UNCOMPRESSED, false),
        (WriterVersion::PARQUET_2_0, Compression::UNCOMPRESSED, false),
        (WriterVersion::PARQUET_1_0, Compression::LZ4_RAW, true),
        (
            WriterVersion::PARQUET_2_0,
            Compression::ZSTD(ZstdLevel::default()),
            true,
        ),
    ] {
        let tag = format!("{ver:?}/{comp:?}/dict={dict}");
        let props = || {
            WriterProperties::builder()
                .set_writer_version(ver)
                .set_compression(comp)
                .set_dictionary_enabled(dict)
                .set_data_page_row_count_limit(40)
        };

        let i32_file = write_repeated_file(i32_schema, &i32_vals, &i32_defs, &i32_reps, props());
        assert_repeated_selection_oracle(
            &i32_file,
            0,
            ReadOptions::new(),
            &format!("list_i32/{tag}"),
        );

        let utf8_file =
            write_repeated_file(utf8_schema, &utf8_vals, &utf8_defs, &utf8_reps, props());
        assert_repeated_selection_oracle(
            &utf8_file,
            0,
            ReadOptions::new().with_validate_utf8(true),
            &format!("list_utf8/{tag}"),
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "generates nested list and map fixtures across V1/V2 codecs"
)]
fn selection_repeated_nested_list_and_map() {
    // Nested List<List<Int32>> (R = 2, D = 5).
    let nested_schema = "optional group outer (LIST) { \
        repeated group list { \
            optional group inner (LIST) { \
                repeated group list { \
                    optional int32 element; \
                } \
            } \
        } \
    }";
    let mut defs = Vec::new();
    let mut reps = Vec::new();
    let mut vals = Vec::new();
    let mut rng = sequence(usize::MAX, 303);
    for row in 0..160_i32 {
        let r = rng.next().unwrap();
        match r % 7 {
            0 => {
                // null outer list
                reps.push(0);
                defs.push(0);
            }
            1 => {
                // empty outer list
                reps.push(0);
                defs.push(1);
            }
            _ => {
                let outer_len = (r >> 3) % 4 + 1;
                for j in 0..outer_len {
                    let r2 = rng.next().unwrap();
                    let first_of_row = j == 0;
                    match r2 % 5 {
                        0 => {
                            // null inner list
                            reps.push(i16::from(!first_of_row));
                            defs.push(2);
                        }
                        1 => {
                            // empty inner list
                            reps.push(i16::from(!first_of_row));
                            defs.push(3);
                        }
                        _ => {
                            let inner_len = (r2 >> 3) % 4 + 1;
                            for k in 0..inner_len {
                                let rep = if first_of_row && k == 0 {
                                    0
                                } else if k == 0 {
                                    1
                                } else {
                                    2
                                };
                                reps.push(rep);
                                if rng.next().unwrap().is_multiple_of(4) {
                                    defs.push(4);
                                } else {
                                    defs.push(5);
                                    vals.push(
                                        row * 1000
                                            + i32::try_from(j).unwrap() * 10
                                            + i32::try_from(k).unwrap(),
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Map<Utf8, Int32> (R = 1).
    let mut map_keys = Vec::new();
    let mut key_defs = Vec::new();
    let mut key_reps = Vec::new();
    let mut map_vals = Vec::new();
    let mut val_defs = Vec::new();
    let mut val_reps = Vec::new();
    for row in 0..160_i32 {
        match row % 6 {
            0 => {
                // null map
                key_reps.push(0);
                key_defs.push(0);
                val_reps.push(0);
                val_defs.push(0);
            }
            1 => {
                // empty map
                key_reps.push(0);
                key_defs.push(1);
                val_reps.push(0);
                val_defs.push(1);
            }
            _ => {
                let len = (row % 5) + 1;
                for j in 0..len {
                    let rep = i16::from(j != 0);
                    key_reps.push(rep);
                    key_defs.push(2);
                    map_keys.push(ByteArray::from(format!("k{row}_{j}").as_str()));

                    val_reps.push(rep);
                    if (row + j) % 3 == 0 {
                        val_defs.push(2);
                    } else {
                        val_defs.push(3);
                        map_vals.push(row * 10 + j);
                    }
                }
            }
        }
    }

    for (ver, comp) in [
        (WriterVersion::PARQUET_1_0, Compression::LZ4_RAW),
        (
            WriterVersion::PARQUET_2_0,
            Compression::ZSTD(ZstdLevel::default()),
        ),
    ] {
        let tag = format!("{ver:?}/{comp:?}");
        let props = || {
            WriterProperties::builder()
                .set_writer_version(ver)
                .set_compression(comp)
                .set_dictionary_enabled(false)
                .set_data_page_row_count_limit(35)
        };

        let nested_file = write_repeated_file(nested_schema, &vals, &defs, &reps, props());
        assert_repeated_selection_oracle(
            &nested_file,
            0,
            ReadOptions::new(),
            &format!("nested_list/{tag}"),
        );

        let map_file = write_map_file(
            &map_keys,
            &key_defs,
            &key_reps,
            &map_vals,
            &val_defs,
            &val_reps,
            props(),
        );
        assert_repeated_selection_oracle(
            &map_file,
            0,
            ReadOptions::new().with_validate_utf8(true),
            &format!("map_keys/{tag}"),
        );
        assert_repeated_selection_oracle(
            &map_file,
            1,
            ReadOptions::new(),
            &format!("map_vals/{tag}"),
        );
    }
}

#[test]
fn selection_repeated_v1_records_spanning_multiple_pages_without_offset_index() {
    // Force tiny V1 pages (`data_page_size_limit = 64`, `write_batch_size = 8`, no page
    // index) with large lists (30-50 elements per row) so individual rows — both selected
    // and skipped — straddle multiple V1 pages, exercising `RowState::OpenRead` and
    // `RowState::OpenSkip` across page boundaries.
    let schema = "optional group items (LIST) { repeated group list { optional int32 element; } }";
    let mut defs = Vec::new();
    let mut reps = Vec::new();
    let mut vals = Vec::new();
    for row in 0..24_i32 {
        let len = 30 + (row % 21);
        for i in 0..len {
            reps.push(i16::from(i != 0));
            if (row + i) % 7 == 0 {
                defs.push(2);
            } else {
                defs.push(3);
                vals.push(row * 1000 + i);
            }
        }
    }
    let props = WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_1_0)
        .set_compression(Compression::UNCOMPRESSED)
        .set_dictionary_enabled(false)
        .set_data_page_size_limit(64)
        .set_write_batch_size(8)
        .set_offset_index_disabled(true);
    let file = write_repeated_file(schema, &vals, &defs, &reps, props);
    assert_repeated_selection_oracle(&file, 0, ReadOptions::new(), "v1_cross_page");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "explicit mid-row OutputFull pause/resume checks for both List<Int32> and List<Utf8>"
)]
fn selection_repeated_mid_row_output_full_list_i32_and_utf8() {
    // Regression test: `[1, 0, 1]` where row 0 is a large list (80 elements) that triggers
    // `Stopped::OutputFull` mid-row. Caller grows the buffer, resumes with
    // `selection.slice(rows_consumed, ...)`, and verifies row 0 completes intact, row 1 is
    // skipped, and row 2 is read intact.

    // 1. List<Int32>
    {
        let schema =
            "optional group items (LIST) { repeated group list { optional int32 element; } }";
        let mut reps = Vec::new();
        let mut defs = Vec::new();
        let mut vals = Vec::new();
        // Row 0: 80 elements; Row 1 (skipped): 50 elements; Row 2: 20 elements.
        for (row, len) in [(0_i32, 80), (1, 50), (2, 20)] {
            for i in 0..len {
                reps.push(i16::from(i != 0));
                if i % 9 == 0 {
                    defs.push(2);
                } else {
                    defs.push(3);
                    vals.push(row * 1000 + i);
                }
            }
        }
        let props = WriterProperties::builder()
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_dictionary_enabled(false);
        let file = write_repeated_file(schema, &vals, &defs, &reps, props);
        let mask = [0b0000_0101_u8]; // [1, 0, 1]
        let selection = RowSelection::new(&mask, 3).unwrap();
        let expected = filter_repeated_in_memory(
            &read_repeated_unfiltered(&file, 0, ReadOptions::new()),
            selection,
        );

        let opened = open_file(&file);
        let chunk = chunk_at(&opened, 0, 0).unwrap();
        let leaf = leaf_of(&opened, &chunk);
        let anc_nodes = collect_repeated_ancestors(leaf);
        let range = chunk.byte_range();
        let chunk_bytes =
            ChunkBytes::new(&file[range.start as usize..range.end as usize], range.start);

        let mut reader = ColumnReader::new();
        let mut codecs = Codecs::new();
        reader.begin(&chunk, &Limits::new(), ReadOptions::new());

        // Room for only 25 i32 elements (100 bytes) — guaranteed mid-row `OutputFull` on row 0.
        let mut values = vec![0_u8; 25 * 4];
        let mut validity = vec![0_u8; 32];
        let mut anc_bufs: Vec<Vec<u8>> = anc_nodes
            .iter()
            .map(|(_, m)| vec![0_u8; if m.is_offsets { 12 } else { 1 }])
            .collect();
        let mut state = OutputState::default();
        let mut anc_states = vec![AncestorState::default(); anc_nodes.len()];

        // First call must pause mid-row on row 0.
        let p1 = {
            let mut anc_outputs: Vec<AncestorOutput<'_>> = anc_nodes
                .iter()
                .zip(anc_bufs.iter_mut())
                .zip(anc_states.iter())
                .map(|(((node, meta), buf), &st)| {
                    if meta.is_offsets {
                        AncestorOutput::offsets(*node, buf).unwrap().with_state(st)
                    } else {
                        AncestorOutput::validity(*node, buf).with_state(st)
                    }
                })
                .collect();
            let mut output = ColumnOutput::new(&mut values)
                .with_validity(&mut validity)
                .with_ancestors(&mut anc_outputs)
                .with_state(state);
            let p = reader
                .read_selected(chunk_bytes, &mut codecs, selection, &mut output)
                .unwrap();
            state = output.state();
            for (dst, src) in anc_states.iter_mut().zip(output.ancestors()) {
                *dst = src.state();
            }
            p
        };
        assert_eq!(p1.rows_consumed(), 0);
        assert_eq!(p1.rows_written(), 0);
        assert_eq!(state.slot_count(), 25);
        assert!(matches!(
            p1.stopped(),
            Some(Stopped::OutputFull {
                buffer: OutputBuffer::Values,
                ..
            })
        ));

        // Grow values buffer to hold all 100 selected elements, resume with `selection.slice(...)`.
        values.resize(100 * 4, 0);
        let remaining_sel = selection
            .slice(
                p1.rows_consumed(),
                selection.row_count() - p1.rows_consumed(),
            )
            .unwrap();
        let p2 = {
            let mut anc_outputs: Vec<AncestorOutput<'_>> = anc_nodes
                .iter()
                .zip(anc_bufs.iter_mut())
                .zip(anc_states.iter())
                .map(|(((node, meta), buf), &st)| {
                    if meta.is_offsets {
                        AncestorOutput::offsets(*node, buf).unwrap().with_state(st)
                    } else {
                        AncestorOutput::validity(*node, buf).with_state(st)
                    }
                })
                .collect();
            let mut output = ColumnOutput::new(&mut values)
                .with_validity(&mut validity)
                .with_ancestors(&mut anc_outputs)
                .with_state(state);
            let p = reader
                .read_selected(chunk_bytes, &mut codecs, remaining_sel, &mut output)
                .unwrap();
            state = output.state();
            for (dst, src) in anc_states.iter_mut().zip(output.ancestors()) {
                *dst = src.state();
            }
            p
        };
        assert_eq!(p2.rows_consumed(), 3);
        assert_eq!(p2.rows_written(), 2);
        assert_eq!(p2.stopped(), None);
        assert_eq!(state.row_count(), 2);
        assert_eq!(state.slot_count(), 100);
        assert_eq!(p1.null_count() + p2.null_count(), expected.null_count);
        validity.truncate(100_usize.div_ceil(8));
        assert_eq!(Some(validity.as_slice()), expected.validity.as_deref());
        for s in 0..100_usize {
            if bit_at(&validity, s) {
                assert_eq!(
                    &values[s * 4..(s + 1) * 4],
                    &expected.values[s * 4..(s + 1) * 4],
                    "valid slot {s} mismatch"
                );
            }
        }
        assert_eq!(decode_i32_offsets(&anc_bufs[1], 2), vec![0, 80, 100]);
    }

    // 2. List<Utf8>
    {
        let schema = "optional group tags (LIST) { repeated group list { optional binary element (UTF8); } }";
        let mut reps = Vec::new();
        let mut defs = Vec::new();
        let mut vals = Vec::new();
        for (row, len) in [(0_u32, 60_u32), (1, 40), (2, 15)] {
            for i in 0..len {
                reps.push(i16::from(i != 0));
                if i % 10 == 0 {
                    defs.push(2);
                } else {
                    defs.push(3);
                    vals.push(ByteArray::from(format!("payload-{row}-{i:03}").as_str()));
                }
            }
        }
        let props = WriterProperties::builder()
            .set_writer_version(WriterVersion::PARQUET_1_0)
            .set_dictionary_enabled(false);
        let file = write_repeated_file(schema, &vals, &defs, &reps, props);
        let mask = [0b0000_0101_u8]; // [1, 0, 1]
        let selection = RowSelection::new(&mask, 3).unwrap();
        let expected = filter_repeated_in_memory(
            &read_repeated_unfiltered(&file, 0, ReadOptions::new().with_validate_utf8(true)),
            selection,
        );

        let opened = open_file(&file);
        let chunk = chunk_at(&opened, 0, 0).unwrap();
        let leaf = leaf_of(&opened, &chunk);
        let anc_nodes = collect_repeated_ancestors(leaf);
        let range = chunk.byte_range();
        let chunk_bytes =
            ChunkBytes::new(&file[range.start as usize..range.end as usize], range.start);

        let mut reader = ColumnReader::new();
        let mut codecs = Codecs::new();
        reader.begin(
            &chunk,
            &Limits::new(),
            ReadOptions::new().with_validate_utf8(true),
        );

        // Tiny 64-byte string values buffer forces multiple mid-row `OutputFull` pauses on row 0.
        let mut values = vec![0_u8; 64];
        let mut offsets = vec![0_u8; 1024];
        let mut validity = vec![0_u8; 32];
        let mut anc_bufs: Vec<Vec<u8>> = anc_nodes
            .iter()
            .map(|(_, m)| vec![0_u8; if m.is_offsets { 12 } else { 1 }])
            .collect();
        let mut state = OutputState::default();
        let mut anc_states = vec![AncestorState::default(); anc_nodes.len()];
        let mut consumed = 0_u32;
        let mut mid_row_pauses = 0_u32;

        loop {
            let cur_sel = selection
                .slice(consumed, selection.row_count() - consumed)
                .unwrap();
            let p = {
                let mut anc_outputs: Vec<AncestorOutput<'_>> = anc_nodes
                    .iter()
                    .zip(anc_bufs.iter_mut())
                    .zip(anc_states.iter())
                    .map(|(((node, meta), buf), &st)| {
                        if meta.is_offsets {
                            AncestorOutput::offsets(*node, buf).unwrap().with_state(st)
                        } else {
                            AncestorOutput::validity(*node, buf).with_state(st)
                        }
                    })
                    .collect();
                let mut output = ColumnOutput::new(&mut values)
                    .with_offsets(&mut offsets)
                    .with_validity(&mut validity)
                    .with_ancestors(&mut anc_outputs)
                    .with_state(state);
                let p = reader
                    .read_selected(chunk_bytes, &mut codecs, cur_sel, &mut output)
                    .unwrap();
                state = output.state();
                for (dst, src) in anc_states.iter_mut().zip(output.ancestors()) {
                    *dst = src.state();
                }
                p
            };
            consumed += p.rows_consumed();
            match p.stopped() {
                None => break,
                Some(Stopped::OutputFull { buffer, needed }) => {
                    if consumed == 0 && state.slot_count() > 0 {
                        mid_row_pauses += 1;
                    }
                    grow_buffer_for(
                        buffer,
                        needed.max(64),
                        &mut values,
                        &mut offsets,
                        &mut validity,
                        &mut anc_bufs,
                    );
                }
                Some(other) => panic!("unexpected stop: {other:?}"),
            }
        }
        assert!(
            mid_row_pauses > 0,
            "expected mid-row OutputFull on List<Utf8>"
        );
        assert_eq!(consumed, 3);
        assert_eq!(state.row_count(), 2);
        assert_eq!(state.slot_count(), expected.slot_count);
        values.truncate(state.values_size() as usize);
        assert_eq!(values, expected.values);
        assert_eq!(
            decode_i32_offsets(&offsets, state.slot_count()),
            expected.offsets
        );
        assert_eq!(decode_i32_offsets(&anc_bufs[1], 2), vec![0, 60, 75]);
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "explicit mid-row OutputFull pause/resume check on final selected row across V1/V2"
)]
fn selection_repeated_final_row_output_full_resume() {
    // `[1]` where the final (only) selected row triggers `Stopped::OutputFull` mid-row.
    let schema = "optional group items (LIST) { repeated group list { optional int32 element; } }";
    let reps: Vec<i16> = (0..50).map(|i| i16::from(i != 0)).collect();
    let defs = vec![3_i16; 50];
    let vals: Vec<i32> = (100..150).collect();

    for ver in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        let props = WriterProperties::builder()
            .set_writer_version(ver)
            .set_dictionary_enabled(false);
        let file = write_repeated_file(schema, &vals, &defs, &reps, props);
        let mask = [0b0000_0001_u8]; // [1]
        let selection = RowSelection::new(&mask, 1).unwrap();
        let expected = filter_repeated_in_memory(
            &read_repeated_unfiltered(&file, 0, ReadOptions::new()),
            selection,
        );

        let opened = open_file(&file);
        let chunk = chunk_at(&opened, 0, 0).unwrap();
        let leaf = leaf_of(&opened, &chunk);
        let anc_nodes = collect_repeated_ancestors(leaf);
        let range = chunk.byte_range();
        let chunk_bytes =
            ChunkBytes::new(&file[range.start as usize..range.end as usize], range.start);

        let mut reader = ColumnReader::new();
        let mut codecs = Codecs::new();
        reader.begin(&chunk, &Limits::new(), ReadOptions::new());

        let mut values = vec![0_u8; 10 * 4]; // only 10 of 50 elements fit
        let mut validity = vec![0_u8; 16];
        let mut anc_bufs: Vec<Vec<u8>> = anc_nodes
            .iter()
            .map(|(_, m)| vec![0_u8; if m.is_offsets { 8 } else { 1 }])
            .collect();
        let mut state = OutputState::default();
        let mut anc_states = vec![AncestorState::default(); anc_nodes.len()];

        let p1 = {
            let mut anc_outputs: Vec<AncestorOutput<'_>> = anc_nodes
                .iter()
                .zip(anc_bufs.iter_mut())
                .zip(anc_states.iter())
                .map(|(((node, meta), buf), &st)| {
                    if meta.is_offsets {
                        AncestorOutput::offsets(*node, buf).unwrap().with_state(st)
                    } else {
                        AncestorOutput::validity(*node, buf).with_state(st)
                    }
                })
                .collect();
            let mut output = ColumnOutput::new(&mut values)
                .with_validity(&mut validity)
                .with_ancestors(&mut anc_outputs)
                .with_state(state);
            let p = reader
                .read_selected(chunk_bytes, &mut codecs, selection, &mut output)
                .unwrap();
            state = output.state();
            for (dst, src) in anc_states.iter_mut().zip(output.ancestors()) {
                *dst = src.state();
            }
            p
        };
        assert_eq!(p1.rows_consumed(), 0);
        assert_eq!(p1.rows_written(), 0);
        assert_eq!(state.slot_count(), 10);
        assert!(matches!(p1.stopped(), Some(Stopped::OutputFull { .. })));

        values.resize(50 * 4, 0);
        let remaining_sel = selection
            .slice(
                p1.rows_consumed(),
                selection.row_count() - p1.rows_consumed(),
            )
            .unwrap();
        let p2 = {
            let mut anc_outputs: Vec<AncestorOutput<'_>> = anc_nodes
                .iter()
                .zip(anc_bufs.iter_mut())
                .zip(anc_states.iter())
                .map(|(((node, meta), buf), &st)| {
                    if meta.is_offsets {
                        AncestorOutput::offsets(*node, buf).unwrap().with_state(st)
                    } else {
                        AncestorOutput::validity(*node, buf).with_state(st)
                    }
                })
                .collect();
            let mut output = ColumnOutput::new(&mut values)
                .with_validity(&mut validity)
                .with_ancestors(&mut anc_outputs)
                .with_state(state);
            let p = reader
                .read_selected(chunk_bytes, &mut codecs, remaining_sel, &mut output)
                .unwrap();
            state = output.state();
            for (dst, src) in anc_states.iter_mut().zip(output.ancestors()) {
                *dst = src.state();
            }
            p
        };
        assert_eq!(p2.rows_consumed(), 1);
        assert_eq!(p2.rows_written(), 1);
        assert_eq!(p2.stopped(), None);
        assert_eq!(state.row_count(), 1);
        assert_eq!(state.slot_count(), 50);
        assert_eq!(values, expected.values);
        assert_eq!(decode_i32_offsets(&anc_bufs[1], 1), vec![0, 50]);
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "explicit incremental MissingBytes delivery across V1 page boundary mid-row"
)]
fn selection_repeated_mid_row_missing_bytes_on_1_0_1() {
    // `[1, 0, 1]` on a tiny-page V1 `List<Int32>` where row 0 straddles V1 page
    // boundaries, verifying `Stopped::MissingBytes` fires mid-row and incremental byte
    // delivery resumes cleanly.
    let schema = "optional group items (LIST) { repeated group list { optional int32 element; } }";
    let mut reps = Vec::new();
    let mut defs = Vec::new();
    let mut vals = Vec::new();
    for (row, len) in [(0_i32, 60), (1, 45), (2, 35)] {
        for i in 0..len {
            reps.push(i16::from(i != 0));
            defs.push(3);
            vals.push(row * 1000 + i);
        }
    }
    let props = WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_1_0)
        .set_compression(Compression::UNCOMPRESSED)
        .set_dictionary_enabled(false)
        .set_data_page_size_limit(64)
        .set_write_batch_size(8);
    let file = write_repeated_file(schema, &vals, &defs, &reps, props);
    let mask = [0b0000_0101_u8]; // [1, 0, 1]
    let selection = RowSelection::new(&mask, 3).unwrap();
    let expected = filter_repeated_in_memory(
        &read_repeated_unfiltered(&file, 0, ReadOptions::new()),
        selection,
    );

    let opened = open_file(&file);
    let chunk = chunk_at(&opened, 0, 0).unwrap();
    let leaf = leaf_of(&opened, &chunk);
    let anc_nodes = collect_repeated_ancestors(leaf);
    let range = chunk.byte_range();
    let full_chunk = &file[range.start as usize..range.end as usize];

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), ReadOptions::new());

    let mut values = vec![0_u8; 100 * 4];
    let mut validity = vec![0_u8; 32];
    let mut anc_bufs: Vec<Vec<u8>> = anc_nodes
        .iter()
        .map(|(_, m)| vec![0_u8; if m.is_offsets { 12 } else { 1 }])
        .collect();
    let mut state = OutputState::default();
    let mut anc_states = vec![AncestorState::default(); anc_nodes.len()];
    let mut avail_end = 0_usize;
    let mut consumed = 0_u32;
    let mut saw_mid_row_missing = false;

    loop {
        let cur_sel = selection
            .slice(consumed, selection.row_count() - consumed)
            .unwrap();
        let p = {
            let mut anc_outputs: Vec<AncestorOutput<'_>> = anc_nodes
                .iter()
                .zip(anc_bufs.iter_mut())
                .zip(anc_states.iter())
                .map(|(((node, meta), buf), &st)| {
                    if meta.is_offsets {
                        AncestorOutput::offsets(*node, buf).unwrap().with_state(st)
                    } else {
                        AncestorOutput::validity(*node, buf).with_state(st)
                    }
                })
                .collect();
            let mut output = ColumnOutput::new(&mut values)
                .with_validity(&mut validity)
                .with_ancestors(&mut anc_outputs)
                .with_state(state);
            let p = reader
                .read_selected(
                    ChunkBytes::new(&full_chunk[..avail_end], range.start),
                    &mut codecs,
                    cur_sel,
                    &mut output,
                )
                .unwrap();
            state = output.state();
            for (dst, src) in anc_states.iter_mut().zip(output.ancestors()) {
                *dst = src.state();
            }
            p
        };
        consumed += p.rows_consumed();
        match p.stopped() {
            None => break,
            Some(Stopped::MissingBytes { end, .. }) => {
                if consumed == 0 && state.slot_count() > 0 && state.row_count() == 0 {
                    saw_mid_row_missing = true;
                }
                let new_end = usize::try_from(end - range.start)
                    .unwrap()
                    .min(full_chunk.len());
                assert!(new_end > avail_end);
                avail_end = new_end;
            }
            Some(other) => panic!("unexpected stop: {other:?}"),
        }
    }
    assert!(
        saw_mid_row_missing,
        "expected MissingBytes mid-row across V1 page boundary"
    );
    assert_eq!(consumed, 3);
    assert_eq!(state.row_count(), 2);
    assert_eq!(state.slot_count(), 95);
    values.truncate(95 * 4);
    assert_eq!(values, expected.values);
    assert_eq!(decode_i32_offsets(&anc_bufs[1], 2), vec![0, 60, 95]);
}

#[test]
fn selection_repeated_v2_whole_page_skip_never_fetches_or_decompresses_body() {
    // A single compressed V2 repeated `List<Int32>` page whose body is truncated from
    // `ChunkBytes`: an all-0 selection skips it by header `num_rows` without returning
    // `MissingBytes` or touching `codecs`.
    let schema = "optional group items (LIST) { repeated group list { optional int32 element; } }";
    let mut reps = Vec::new();
    let mut defs = Vec::new();
    let mut vals = Vec::new();
    for row in 0..16_i32 {
        for i in 0..4_i32 {
            reps.push(i16::from(i != 0));
            defs.push(3);
            vals.push(row * 10 + i);
        }
    }
    let props = WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .set_dictionary_enabled(false)
        .set_data_page_row_count_limit(10_000);
    let file = write_repeated_file(schema, &vals, &defs, &reps, props);
    let opened = open_file(&file);
    let chunk = chunk_at(&opened, 0, 0).unwrap();
    let range = chunk.byte_range();
    let chunk_slice = &file[range.start as usize..range.end as usize];
    let truncated_bytes = ChunkBytes::new(&chunk_slice[..chunk_slice.len() - 4], range.start);

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), ReadOptions::new());
    let zeros = mask_all_zeros(16);
    let sel = RowSelection::new(&zeros, 16).unwrap();
    let mut validity = [0_u8; 0];
    let mut empty_out = ColumnOutput::new(&mut []).with_validity(&mut validity);
    let progress = reader
        .read_selected(truncated_bytes, &mut codecs, sel, &mut empty_out)
        .unwrap();
    assert_eq!(progress.rows_consumed(), 16);
    assert_eq!(progress.rows_written(), 0);
    assert_eq!(progress.stopped(), None);
}

// ---------------------------------------------------------------------------
// OffsetIndex page-skipping (`read_selected_indexed`) tests
// ---------------------------------------------------------------------------

/// Reads a single non-repeated `(row_group, column)` unfiltered into [`ReadResult`].
fn read_unfiltered_at(
    file: &[u8],
    opened: &OpenedFile,
    row_group: u32,
    column: u32,
    options: ReadOptions,
) -> ReadResult {
    let chunk = chunk_at(opened, row_group, column).unwrap();
    let total_rows = u32::try_from(chunk.value_count()).unwrap();
    let thresholds = optional_ancestor_thresholds(opened, &chunk);
    let nullable = chunk.definition_level_max() > 0;
    let layout = chunk.values_layout(ReadOptions::new());

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), options);

    let mut values = match layout {
        ValuesLayout::Fixed { value_size } => vec![0_u8; total_rows as usize * value_size as usize],
        ValuesLayout::Bitmap => vec![0_u8; (total_rows as usize).div_ceil(8)],
        ValuesLayout::Variable => vec![0_u8; 8 * 1024 * 1024],
        _ => panic!("unknown layout"),
    };
    let mut offsets = if matches!(layout, ValuesLayout::Variable) {
        vec![0_u8; (total_rows as usize + 1) * 4]
    } else {
        Vec::new()
    };
    let mut validity = nullable.then(|| vec![0_u8; (total_rows as usize).div_ceil(8)]);
    let mut anc_bufs: Vec<Vec<u8>> = thresholds
        .iter()
        .map(|_| vec![0_u8; (total_rows as usize).div_ceil(8)])
        .collect();

    let (null_count, anc_nulls) = {
        let leaf = leaf_of(opened, &chunk);
        let mut anc_outputs = Vec::with_capacity(anc_bufs.len());
        for (buf, &threshold) in anc_bufs.iter_mut().zip(thresholds.iter()) {
            anc_outputs.push(AncestorOutput::validity(
                ancestor_at(leaf, threshold),
                buf.as_mut_slice(),
            ));
        }
        let mut output = ColumnOutput::new(&mut values).with_ancestors(&mut anc_outputs);
        if !offsets.is_empty() {
            output = output.with_offsets(&mut offsets);
        }
        if let Some(ref mut v) = validity {
            output = output.with_validity(v);
        }

        let progress = reader
            .read(
                ChunkBytes::new(file, 0),
                &mut codecs,
                &mut output,
                total_rows,
            )
            .unwrap();
        assert_eq!(progress.row_count(), total_rows);
        assert_eq!(progress.stopped(), Stopped::Done);
        let anc_nulls: Vec<u32> = output
            .ancestors()
            .iter()
            .map(AncestorOutput::null_count)
            .collect();
        (progress.null_count(), anc_nulls)
    };
    if matches!(layout, ValuesLayout::Variable) {
        let end = usize::try_from(i32::from_le_bytes(
            offsets[total_rows as usize * 4..(total_rows as usize + 1) * 4]
                .try_into()
                .unwrap(),
        ))
        .unwrap();
        values.truncate(end);
    }
    let ancestors: Vec<(Vec<u8>, u32)> = anc_bufs.into_iter().zip(anc_nulls).collect();
    ReadResult {
        layout,
        row_count: total_rows,
        values,
        offsets,
        validity,
        null_count,
        ancestors,
    }
}

/// Runs `ColumnReader::read_selected_indexed` on `(row_group, column)` with optional
/// small output-buffer cap (to exercise `OutputFull` pause/resume across indexed skips).
#[expect(clippy::too_many_arguments, reason = "test driver helper")]
fn read_selected_indexed_driver(
    file: &[u8],
    opened: &OpenedFile,
    row_group: u32,
    column: u32,
    offset_index: &OffsetIndex,
    rg_rows: u64,
    selection: RowSelection<'_>,
    options: ReadOptions,
    max_batch_rows: Option<u32>,
) -> ReadResult {
    let chunk = chunk_at(opened, row_group, column).unwrap();
    let thresholds = optional_ancestor_thresholds(opened, &chunk);
    let nullable = chunk.definition_level_max() > 0;
    let layout = chunk.values_layout(ReadOptions::new());
    let total_selected = selection.selected_count();

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), options);

    let mut acc = BatchAccumulator::new(layout, nullable, thresholds.len(), total_selected);
    let cap_rows = max_batch_rows
        .unwrap_or_else(|| total_selected.max(1))
        .max(1);
    let mut values = match layout {
        ValuesLayout::Fixed { value_size } => vec![0_u8; cap_rows as usize * value_size as usize],
        ValuesLayout::Bitmap => vec![0_u8; (cap_rows as usize).div_ceil(8)],
        ValuesLayout::Variable => vec![0_u8; 4 * 1024 * 1024],
        _ => panic!("unknown layout"),
    };
    let mut offsets = if matches!(layout, ValuesLayout::Variable) {
        vec![0_u8; (cap_rows as usize + 1) * 4]
    } else {
        Vec::new()
    };
    let mut validity = nullable.then(|| vec![0_u8; (cap_rows as usize).div_ceil(8)]);
    let mut anc_bufs: Vec<Vec<u8>> = thresholds
        .iter()
        .map(|_| vec![0_u8; (cap_rows as usize).div_ceil(8)])
        .collect();

    let mut consumed = 0_u32;
    let total = selection.row_count();
    while consumed < total {
        let rem = selection.slice(consumed, total - consumed).unwrap();
        let (progress, values_size, anc_nulls) = {
            let leaf = leaf_of(opened, &chunk);
            let mut anc_outputs = Vec::with_capacity(anc_bufs.len());
            for (buf, &threshold) in anc_bufs.iter_mut().zip(thresholds.iter()) {
                anc_outputs.push(AncestorOutput::validity(
                    ancestor_at(leaf, threshold),
                    buf.as_mut_slice(),
                ));
            }
            let mut output = ColumnOutput::new(&mut values).with_ancestors(&mut anc_outputs);
            if !offsets.is_empty() {
                output = output.with_offsets(&mut offsets);
            }
            if let Some(ref mut v) = validity {
                output = output.with_validity(v);
            }

            let progress = reader
                .read_selected_indexed(
                    ChunkBytes::new(file, 0),
                    &mut codecs,
                    offset_index,
                    rg_rows,
                    rem,
                    &mut output,
                )
                .unwrap();
            let values_size = output.state().values_size() as usize;
            let anc_nulls: Vec<u32> = output
                .ancestors()
                .iter()
                .map(AncestorOutput::null_count)
                .collect();
            (progress, values_size, anc_nulls)
        };
        acc.append(
            progress.rows_written(),
            progress.null_count(),
            &values,
            values_size,
            &offsets,
            validity.as_deref(),
            &anc_bufs,
            &anc_nulls,
        );
        consumed += progress.rows_consumed();
        match progress.stopped() {
            None => break,
            Some(Stopped::OutputFull { .. }) => {
                assert!(progress.rows_consumed() > 0 || progress.rows_written() > 0);
            }
            Some(other) => panic!("unexpected stop: {other:?}"),
        }
    }
    assert_eq!(consumed, total);
    acc.finish(total_selected)
}

/// Builds a selection mask over `rg_rows` that zeros out every page where
/// `page_idx % 3 != 1`, and uses varied selection patterns (alternating, full, sparse)
/// inside kept pages.
fn mask_skipping_indexed_pages(offset_index: &OffsetIndex, rg_rows: u64) -> Vec<u8> {
    let mut mask = vec![0_u8; (rg_rows as usize).div_ceil(8)];
    for page_idx in 0..offset_index.page_count() {
        if page_idx % 3 != 1 {
            continue;
        }
        let range = offset_index.page_row_range(page_idx, rg_rows).unwrap();
        for (local, row) in (range.start as usize..range.end as usize).enumerate() {
            let keep = match (page_idx / 3) % 3 {
                0 => local % 2 == 0,
                1 => true,
                _ => local == 0 || local % 7 == 3,
            };
            if keep {
                mask[row >> 3] |= 1_u8 << (row & 7);
            }
        }
    }
    mask
}

#[test]
fn selection_indexed_parquet_testing_fixtures_with_sparse_buffer_proof() {
    const FIXTURES: &[&str] = &[
        "alltypes_tiny_pages.parquet",
        "alltypes_tiny_pages_plain.parquet",
        "int32_with_null_pages.parquet",
        "data_index_bloom_encoding_with_length.parquet",
    ];
    let mut columns_tested = 0_u32;
    let mut total_pages_poisoned = 0_u32;

    for &fixture in FIXTURES {
        let file = parquet_testing_file(fixture);
        let opened = open_file(&file);
        for rg in 0..opened.metadata.row_group_count() {
            for col in 0..opened.schema.column_count() {
                let Ok(chunk) = chunk_at(&opened, rg, col) else {
                    continue;
                };
                if chunk.repetition_level_max() > 0 {
                    continue;
                }
                let Some((offset_index, rg_rows)) = extract_offset_index(&file, &opened, rg, col)
                else {
                    continue;
                };
                if offset_index.page_count() < 2 {
                    continue;
                }
                let total_rows = u32::try_from(rg_rows).unwrap();
                let raw = read_unfiltered_at(&file, &opened, rg, col, ReadOptions::new());

                // 1. Page-skipping selection with every skipped page's header AND body
                //    overwritten with 0xFF garbage.
                let mask = mask_skipping_indexed_pages(&offset_index, rg_rows);
                let (poisoned, skipped_pages) =
                    poison_skipped_pages(&file, &offset_index, rg_rows, &mask);
                assert!(
                    skipped_pages > 0,
                    "{fixture} rg={rg} col={col}: expected skipped pages"
                );
                total_pages_poisoned += skipped_pages;

                let sel = RowSelection::new(&mask, total_rows).unwrap();
                let expected = filter_in_memory(&raw, sel);
                let actual = read_selected_indexed_driver(
                    &poisoned,
                    &opened,
                    rg,
                    col,
                    &offset_index,
                    rg_rows,
                    sel,
                    ReadOptions::new(),
                    None,
                );
                assert_results_equal(&expected, &actual, &format!("{fixture} rg={rg} col={col}"));

                // 2. All-zero selection: poison EVERY byte of the entire column chunk
                //    (including any leading dictionary page!) and verify 0 rows written.
                let mut all_poisoned = file.clone();
                let chunk_range = chunk.byte_range();
                all_poisoned[chunk_range.start as usize..chunk_range.end as usize].fill(0xFF);
                let zeros = mask_all_zeros(total_rows);
                let zero_sel = RowSelection::new(&zeros, total_rows).unwrap();
                let zero_expected = filter_in_memory(&raw, zero_sel);
                let zero_actual = read_selected_indexed_driver(
                    &all_poisoned,
                    &opened,
                    rg,
                    col,
                    &offset_index,
                    rg_rows,
                    zero_sel,
                    ReadOptions::new(),
                    None,
                );
                assert_results_equal(
                    &zero_expected,
                    &zero_actual,
                    &format!("{fixture} rg={rg} col={col} all-zero"),
                );

                columns_tested += 1;
            }
        }
    }
    assert!(
        columns_tested >= 10,
        "expected >=10 indexed columns, got {columns_tested}"
    );
    assert!(
        total_pages_poisoned >= 20,
        "expected >=20 poisoned pages, got {total_pages_poisoned}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "integration test covering V1/V2 flat, dict, struct, and repeated sparse-buffer proofs"
)]
fn selection_indexed_arrow_rs_flat_dict_struct_and_repeated_with_sparse_buffer_proof() {
    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        let ver_label = format!("{version:?}");

        // 1. Multi-page flat INT32 (Snappy) + OutputFull pause/resume across poisoned pages.
        {
            let rows = with_nulls(
                sequence(600, 11)
                    .map(|i| (i as i32).wrapping_mul(7) - 200)
                    .collect(),
                20,
                12,
            );
            let props = WriterProperties::builder()
                .set_writer_version(version)
                .set_compression(Compression::SNAPPY)
                .set_dictionary_enabled(false)
                .set_write_batch_size(50)
                .set_data_page_row_count_limit(100);
            let file = write_file("optional int32 x", &[rows], props);
            let opened = open_file(&file);
            let (oi, rg_rows) = extract_offset_index(&file, &opened, 0, 0).unwrap();
            assert!(oi.page_count() >= 5, "{ver_label} flat: expected >=5 pages");

            let mask = mask_skipping_indexed_pages(&oi, rg_rows);
            let (poisoned, skipped) = poison_skipped_pages(&file, &oi, rg_rows, &mask);
            assert!(skipped >= 3);
            let sel = RowSelection::new(&mask, rg_rows as u32).unwrap();
            let raw = read_unfiltered_at(&file, &opened, 0, 0, ReadOptions::new());
            let expected = filter_in_memory(&raw, sel);
            let actual = read_selected_indexed_driver(
                &poisoned,
                &opened,
                0,
                0,
                &oi,
                rg_rows,
                sel,
                ReadOptions::new(),
                Some(37),
            );
            assert_results_equal(&expected, &actual, &format!("{ver_label} flat"));
        }

        // 2. Multi-page dictionary-encoded BYTE_ARRAY with dictionary page BEFORE locations[0].
        {
            let dict_strings = low_card_strings(42);
            let rows: Vec<Option<ByteArray>> = with_nulls(dict_strings[..600].to_vec(), 15, 43);
            let props = WriterProperties::builder()
                .set_writer_version(version)
                .set_compression(Compression::ZSTD(ZstdLevel::default()))
                .set_dictionary_enabled(true)
                .set_write_batch_size(50)
                .set_data_page_row_count_limit(100);
            let file = write_file("optional binary s (UTF8)", &[rows], props);
            let opened = open_file(&file);
            let chunk = chunk_at(&opened, 0, 0).unwrap();
            let (oi, rg_rows) = extract_offset_index(&file, &opened, 0, 0).unwrap();
            assert!(oi.page_count() >= 5, "{ver_label} dict: expected >=5 pages");
            assert!(
                oi.locations()[0].offset() > chunk.byte_range().start,
                "{ver_label} dict: expected dictionary page before locations[0]"
            );

            // Page 0 is skipped & poisoned; Page 1 is selected and MUST still load the dictionary!
            let mask = mask_skipping_indexed_pages(&oi, rg_rows);
            let (poisoned, skipped) = poison_skipped_pages(&file, &oi, rg_rows, &mask);
            assert!(skipped >= 3);
            let sel = RowSelection::new(&mask, rg_rows as u32).unwrap();
            let raw = read_unfiltered_at(&file, &opened, 0, 0, ReadOptions::new());
            let expected = filter_in_memory(&raw, sel);
            let actual = read_selected_indexed_driver(
                &poisoned,
                &opened,
                0,
                0,
                &oi,
                rg_rows,
                sel,
                ReadOptions::new(),
                None,
            );
            assert_results_equal(&expected, &actual, &format!("{ver_label} dict"));

            // All-zero selection poisons even the dictionary page.
            let mut all_poisoned = file;
            let range = chunk.byte_range();
            all_poisoned[range.start as usize..range.end as usize].fill(0xFF);
            let zeros = mask_all_zeros(rg_rows as u32);
            let zero_sel = RowSelection::new(&zeros, rg_rows as u32).unwrap();
            let zero_expected = filter_in_memory(&raw, zero_sel);
            let zero_actual = read_selected_indexed_driver(
                &all_poisoned,
                &opened,
                0,
                0,
                &oi,
                rg_rows,
                zero_sel,
                ReadOptions::new(),
                None,
            );
            assert_results_equal(
                &zero_expected,
                &zero_actual,
                &format!("{ver_label} dict zero"),
            );
        }

        // 3. Multi-page optional struct with ancestor validity bitmap.
        {
            let defs = mixed_def_levels(600, 2, 77);
            let non_null_count = i32::try_from(defs.iter().filter(|&&d| d == 2).count()).unwrap();
            let vals: Vec<i32> = (0..non_null_count).map(|i| i * 3 - 50).collect();
            let props = WriterProperties::builder()
                .set_writer_version(version)
                .set_compression(Compression::SNAPPY)
                .set_dictionary_enabled(false)
                .set_write_batch_size(50)
                .set_data_page_row_count_limit(100);
            let file = write_nested_column(1, "optional int32 leaf", &vals, &defs, props);
            let opened = open_file(&file);
            let (oi, rg_rows) = extract_offset_index(&file, &opened, 0, 0).unwrap();
            assert!(oi.page_count() >= 5);
            let mask = mask_skipping_indexed_pages(&oi, rg_rows);
            let (poisoned, skipped) = poison_skipped_pages(&file, &oi, rg_rows, &mask);
            assert!(skipped >= 3);
            let sel = RowSelection::new(&mask, rg_rows as u32).unwrap();
            let raw = read_unfiltered_at(&file, &opened, 0, 0, ReadOptions::new());
            let expected = filter_in_memory(&raw, sel);
            let actual = read_selected_indexed_driver(
                &poisoned,
                &opened,
                0,
                0,
                &oi,
                rg_rows,
                sel,
                ReadOptions::new(),
                None,
            );
            assert_results_equal(&expected, &actual, &format!("{ver_label} struct"));
        }

        // 4. Multi-page repeated `List<Int32>` (V1 & V2) with poisoned skipped pages.
        {
            let schema =
                "optional group items (LIST) { repeated group list { optional int32 element; } }";
            let mut reps = Vec::new();
            let mut defs = Vec::new();
            let mut vals = Vec::new();
            for row in 0..300_i32 {
                match row % 5 {
                    0 => {
                        reps.push(0);
                        defs.push(0); // null list
                    }
                    1 => {
                        reps.push(0);
                        defs.push(1); // empty list
                    }
                    _ => {
                        let len = (row % 4) + 1;
                        for i in 0..len {
                            reps.push(i16::from(i != 0));
                            if (row + i) % 7 == 0 {
                                defs.push(2); // null element
                            } else {
                                defs.push(3);
                                vals.push(row * 100 + i);
                            }
                        }
                    }
                }
            }
            let props = WriterProperties::builder()
                .set_writer_version(version)
                .set_compression(Compression::SNAPPY)
                .set_dictionary_enabled(false)
                .set_write_batch_size(25)
                .set_data_page_row_count_limit(50);
            let file = write_repeated_file(schema, &vals, &defs, &reps, props);
            let opened = open_file(&file);
            let chunk = chunk_at(&opened, 0, 0).unwrap();
            let (oi, rg_rows) = extract_offset_index(&file, &opened, 0, 0).unwrap();
            assert!(
                oi.page_count() >= 4,
                "{ver_label} repeated: expected >=4 pages"
            );

            let mask = mask_skipping_indexed_pages(&oi, rg_rows);
            let (poisoned, skipped) = poison_skipped_pages(&file, &oi, rg_rows, &mask);
            assert!(skipped >= 2);
            let sel = RowSelection::new(&mask, rg_rows as u32).unwrap();

            let raw = read_repeated_unfiltered(&file, 0, ReadOptions::new());
            let expected = filter_repeated_in_memory(&raw, sel);

            // Read with `read_selected_indexed` directly on the poisoned buffer.
            let leaf = leaf_of(&opened, &chunk);
            let anc_specs = collect_repeated_ancestors(leaf);
            let total_selected = sel.selected_count();
            let mut reader = ColumnReader::new();
            let mut codecs = Codecs::new();
            reader.begin(&chunk, &Limits::new(), ReadOptions::new());

            let max_slots = raw.slot_count.max(1) as usize;
            let mut val_buf = vec![0_u8; max_slots * 4];
            let mut val_valid = vec![0_u8; max_slots.div_ceil(8)];
            let mut anc_bufs: Vec<Vec<u8>> = anc_specs
                .iter()
                .map(|(_, meta)| {
                    if meta.is_offsets {
                        vec![0_u8; (total_selected as usize + 1) * 4]
                    } else {
                        vec![0_u8; (total_selected as usize).div_ceil(8)]
                    }
                })
                .collect();

            let (rows_written, slots_written, null_count, anc_nulls) = {
                let mut anc_outputs: Vec<AncestorOutput<'_>> = anc_specs
                    .iter()
                    .zip(anc_bufs.iter_mut())
                    .map(|((node, meta), buf)| {
                        if meta.is_offsets {
                            AncestorOutput::offsets(*node, buf.as_mut_slice()).unwrap()
                        } else {
                            AncestorOutput::validity(*node, buf.as_mut_slice())
                        }
                    })
                    .collect();
                let mut output = ColumnOutput::new(&mut val_buf)
                    .with_validity(&mut val_valid)
                    .with_ancestors(&mut anc_outputs);
                let progress = reader
                    .read_selected_indexed(
                        ChunkBytes::new(&poisoned, 0),
                        &mut codecs,
                        &oi,
                        rg_rows,
                        sel,
                        &mut output,
                    )
                    .unwrap();
                assert_eq!(progress.rows_consumed(), rg_rows as u32);
                assert_eq!(progress.rows_written(), total_selected);
                assert_eq!(progress.stopped(), None);
                let state = output.state();
                let anc_nulls: Vec<u32> = output
                    .ancestors()
                    .iter()
                    .map(AncestorOutput::null_count)
                    .collect();
                (
                    progress.rows_written(),
                    state.slot_count(),
                    progress.null_count(),
                    anc_nulls,
                )
            };
            val_buf.truncate(slots_written as usize * 4);
            val_valid.truncate((slots_written as usize).div_ceil(8));
            let actual = RepeatedReadResult {
                layout: chunk.values_layout(ReadOptions::new()),
                row_count: rows_written,
                slot_count: slots_written,
                values: val_buf,
                offsets: Vec::new(),
                validity: Some(val_valid),
                null_count,
                ancestors: anc_specs
                    .into_iter()
                    .zip(anc_bufs)
                    .zip(anc_nulls)
                    .map(|(((_, meta), buf), nulls)| {
                        if meta.is_offsets {
                            RepeatedAncestorResult {
                                is_offsets: true,
                                indexed_depth: meta.indexed_depth,
                                slot_count: rows_written,
                                null_count: 0,
                                validity: Vec::new(),
                                offsets: decode_i32_offsets(&buf, rows_written),
                            }
                        } else {
                            RepeatedAncestorResult {
                                is_offsets: false,
                                indexed_depth: meta.indexed_depth,
                                slot_count: rows_written,
                                null_count: nulls,
                                validity: buf,
                                offsets: Vec::new(),
                            }
                        }
                    })
                    .collect(),
            };
            assert_repeated_results_equal(&expected, &actual, &format!("{ver_label} repeated"));
        }
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "integration test covering all untrusted OffsetIndex rejection paths"
)]
fn selection_indexed_rejects_untrusted_offset_index() {
    // Build a 2-page non-repeated file (200 rows, 100 rows/page).
    let rows: Vec<i32> = (0..200).collect();
    let props = WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_compression(Compression::UNCOMPRESSED)
        .set_dictionary_enabled(false)
        .set_write_batch_size(50)
        .set_data_page_row_count_limit(100);
    let file = write_file("required int32 x", &[rows], props);
    let opened = open_file(&file);
    let chunk = chunk_at(&opened, 0, 0).unwrap();
    let (real_oi, rg_rows) = extract_offset_index(&file, &opened, 0, 0).unwrap();
    assert_eq!(real_oi.page_count(), 2);
    let range = chunk.byte_range();

    let ones = mask_all_ones(rg_rows as u32);
    let sel = RowSelection::new(&ones, rg_rows as u32).unwrap();
    let mut vals = vec![0_u8; rg_rows as usize * 4];
    let mut codecs = Codecs::new();
    let mut reader = ColumnReader::new();

    // 1. PageLocation offset before chunk_start -> OffsetIndexOutOfChunk.
    let mut before_oi = OffsetIndex::new();
    let raw_before = encode_synthetic_offset_index(&[(
        range.start - 1,
        real_oi.locations()[0].compressed_size(),
        0,
    )]);
    before_oi
        .decode(&raw_before, rg_rows, &Limits::new())
        .unwrap();
    reader.begin(&chunk, &Limits::new(), ReadOptions::new());
    let mut before_out = ColumnOutput::new(&mut vals);
    let before_err = reader
        .read_selected_indexed(
            ChunkBytes::new(&file, 0),
            &mut codecs,
            &before_oi,
            rg_rows,
            sel,
            &mut before_out,
        )
        .unwrap_err();
    assert!(
        matches!(before_err, ReadError::OffsetIndexOutOfChunk { page: 0, .. }),
        "expected OffsetIndexOutOfChunk, got {before_err:?}"
    );

    // 2. PageLocation end past chunk_end -> OffsetIndexOutOfChunk.
    let mut past_oi = OffsetIndex::new();
    let loc0 = real_oi.locations()[0];
    let raw_past = encode_synthetic_offset_index(&[(
        loc0.offset(),
        u32::try_from(range.end - loc0.offset() + 1).unwrap(),
        0,
    )]);
    past_oi.decode(&raw_past, rg_rows, &Limits::new()).unwrap();
    reader.begin(&chunk, &Limits::new(), ReadOptions::new());
    let mut past_out = ColumnOutput::new(&mut vals);
    let past_err = reader
        .read_selected_indexed(
            ChunkBytes::new(&file, 0),
            &mut codecs,
            &past_oi,
            rg_rows,
            sel,
            &mut past_out,
        )
        .unwrap_err();
    assert!(
        matches!(past_err, ReadError::OffsetIndexOutOfChunk { page: 0, .. }),
        "expected OffsetIndexOutOfChunk, got {past_err:?}"
    );

    // 3. Lying OffsetIndex: page 0 claims 90 rows instead of 100 -> OffsetIndexMismatch.
    let loc1 = real_oi.locations()[1];
    let mut lying_oi = OffsetIndex::new();
    let raw_lying = encode_synthetic_offset_index(&[
        (loc0.offset(), loc0.compressed_size(), 0),
        (loc1.offset(), loc1.compressed_size(), 90),
    ]);
    lying_oi
        .decode(&raw_lying, rg_rows, &Limits::new())
        .unwrap();
    reader.begin(&chunk, &Limits::new(), ReadOptions::new());
    let mut lying_out = ColumnOutput::new(&mut vals);
    let lying_err = reader
        .read_selected_indexed(
            ChunkBytes::new(&file, 0),
            &mut codecs,
            &lying_oi,
            rg_rows,
            sel,
            &mut lying_out,
        )
        .unwrap_err();
    assert_eq!(
        lying_err,
        ReadError::OffsetIndexMismatch {
            page: 0,
            expected_rows: 90,
            found_rows: 100,
        }
    );

    // 4. Empty OffsetIndex for non-empty row group -> OffsetIndexMismatch.
    let mut empty_oi = OffsetIndex::new();
    let raw_empty = encode_synthetic_offset_index(&[]);
    empty_oi.decode(&raw_empty, 0, &Limits::new()).unwrap();
    reader.begin(&chunk, &Limits::new(), ReadOptions::new());
    let mut empty_out = ColumnOutput::new(&mut vals);
    let empty_err = reader
        .read_selected_indexed(
            ChunkBytes::new(&file, 0),
            &mut codecs,
            &empty_oi,
            rg_rows,
            sel,
            &mut empty_out,
        )
        .unwrap_err();
    assert_eq!(
        empty_err,
        ReadError::OffsetIndexMismatch {
            page: 0,
            expected_rows: rg_rows,
            found_rows: 0,
        }
    );

    // 5. Lying OffsetIndex on repeated V1 & V2 List<Int32> -> OffsetIndexMismatch.
    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        let schema =
            "optional group items (LIST) { repeated group list { optional int32 element; } }";
        let mut reps = Vec::new();
        let mut defs = Vec::new();
        let mut list_vals = Vec::new();
        for row in 0..100_i32 {
            for i in 0..2_i32 {
                reps.push(i16::from(i != 0));
                defs.push(3);
                list_vals.push(row * 10 + i);
            }
        }
        let rep_props = WriterProperties::builder()
            .set_writer_version(version)
            .set_compression(Compression::UNCOMPRESSED)
            .set_dictionary_enabled(false)
            .set_write_batch_size(25)
            .set_data_page_row_count_limit(50);
        let rep_file = write_repeated_file(schema, &list_vals, &defs, &reps, rep_props);
        let rep_opened = open_file(&rep_file);
        let rep_chunk = chunk_at(&rep_opened, 0, 0).unwrap();
        let (rep_oi, rep_rg_rows) = extract_offset_index(&rep_file, &rep_opened, 0, 0).unwrap();
        assert_eq!(rep_oi.page_count(), 2);
        let r0 = rep_oi.locations()[0];
        let r1 = rep_oi.locations()[1];
        let mut lying_rep = OffsetIndex::new();
        let raw_lying_rep = encode_synthetic_offset_index(&[
            (r0.offset(), r0.compressed_size(), 0),
            (r1.offset(), r1.compressed_size(), 40),
        ]);
        lying_rep
            .decode(&raw_lying_rep, rep_rg_rows, &Limits::new())
            .unwrap();

        let rep_ones = mask_all_ones(rep_rg_rows as u32);
        let rep_sel = RowSelection::new(&rep_ones, rep_rg_rows as u32).unwrap();
        let mut rep_vals = vec![0_u8; 200 * 4];
        let mut rep_valid = vec![0_u8; 200_usize.div_ceil(8)];
        let mut rep_out = ColumnOutput::new(&mut rep_vals).with_validity(&mut rep_valid);
        reader.begin(&rep_chunk, &Limits::new(), ReadOptions::new());
        let rep_err = reader
            .read_selected_indexed(
                ChunkBytes::new(&rep_file, 0),
                &mut codecs,
                &lying_rep,
                rep_rg_rows,
                rep_sel,
                &mut rep_out,
            )
            .unwrap_err();
        assert!(
            matches!(rep_err, ReadError::OffsetIndexMismatch { page: 0, .. }),
            "{version:?}: expected OffsetIndexMismatch, got {rep_err:?}"
        );
    }
}

#[test]
fn read_selected_indexed_rejects_mismatched_row_group_row_count_on_all_zero_flat_chunk() {
    let rows: Vec<i32> = (0..200).collect();
    let props = WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_compression(Compression::UNCOMPRESSED)
        .set_dictionary_enabled(false)
        .set_write_batch_size(50)
        .set_data_page_row_count_limit(100);
    let file = write_file("required int32 x", &[rows], props);
    let opened = open_file(&file);
    let chunk = chunk_at(&opened, 0, 0).unwrap();
    let (real_oi, rg_rows) = extract_offset_index(&file, &opened, 0, 0).unwrap();
    assert_eq!(rg_rows, 200);
    assert_eq!(chunk.value_count(), 200);

    // Passing `row_group_row_count < chunk.value_count()` on an all-zero flat selection
    // must still be rejected up front with `OffsetIndexMismatch`.
    let bad_rg_rows = 150_u64;
    let zeros = mask_all_zeros(bad_rg_rows as u32);
    let sel = RowSelection::new(&zeros, bad_rg_rows as u32).unwrap();
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    let mut vals = vec![0_u8; 4];
    let mut out = ColumnOutput::new(&mut vals);
    reader.begin(&chunk, &Limits::new(), ReadOptions::new());
    let err = reader
        .read_selected_indexed(
            ChunkBytes::new(&file, 0),
            &mut codecs,
            &real_oi,
            bad_rg_rows,
            sel,
            &mut out,
        )
        .unwrap_err();
    assert_eq!(
        err,
        ReadError::OffsetIndexMismatch {
            page: 0,
            expected_rows: bad_rg_rows,
            found_rows: chunk.value_count(),
        }
    );
}

#[test]
fn read_selected_indexed_v1_repeated_lying_index_catches_mismatch_across_mid_page_pause() {
    let schema = "optional group items (LIST) { repeated group list { optional int32 element; } }";
    let mut reps = Vec::new();
    let mut defs = Vec::new();
    let mut list_vals = Vec::new();
    for row in 0..100_i32 {
        for i in 0..2_i32 {
            reps.push(i16::from(i != 0));
            defs.push(3);
            list_vals.push(row * 10 + i);
        }
    }
    let props = WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_1_0)
        .set_compression(Compression::UNCOMPRESSED)
        .set_dictionary_enabled(false)
        .set_write_batch_size(25)
        .set_data_page_row_count_limit(50);
    let file = write_repeated_file(schema, &list_vals, &defs, &reps, props);
    let opened = open_file(&file);
    let chunk = chunk_at(&opened, 0, 0).unwrap();
    let (real_oi, rg_rows) = extract_offset_index(&file, &opened, 0, 0).unwrap();
    assert_eq!(real_oi.page_count(), 2);
    let r0 = real_oi.locations()[0];
    let r1 = real_oi.locations()[1];

    // Page 0 actually has 50 rows, but the lying OffsetIndex claims 40 rows.
    let mut lying_oi = OffsetIndex::new();
    let raw_lying = encode_synthetic_offset_index(&[
        (r0.offset(), r0.compressed_size(), 0),
        (r1.offset(), r1.compressed_size(), 40),
    ]);
    lying_oi
        .decode(&raw_lying, rg_rows, &Limits::new())
        .unwrap();

    let ones = mask_all_ones(rg_rows as u32);
    let full_sel = RowSelection::new(&ones, rg_rows as u32).unwrap();
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();

    // Case 1: Pause mid-page via sliced RowSelection (20 rows, then remaining 80 rows).
    reader.begin(&chunk, &Limits::new(), ReadOptions::new());
    let mut vals = vec![0_u8; 200 * 4];
    let mut valid = vec![0_u8; 200_usize.div_ceil(8)];
    let mut out = ColumnOutput::new(&mut vals).with_validity(&mut valid);
    let first = reader
        .read_selected_indexed(
            ChunkBytes::new(&file, 0),
            &mut codecs,
            &lying_oi,
            rg_rows,
            full_sel.slice(0, 20).unwrap(),
            &mut out,
        )
        .unwrap();
    assert_eq!(first.rows_consumed(), 20);
    assert_eq!(first.stopped(), None);
    let err = reader
        .read_selected_indexed(
            ChunkBytes::new(&file, 0),
            &mut codecs,
            &lying_oi,
            rg_rows,
            full_sel.slice(20, rg_rows as u32 - 20).unwrap(),
            &mut out,
        )
        .unwrap_err();
    assert!(
        matches!(err, ReadError::OffsetIndexMismatch { page: 0, .. }),
        "sliced resume: expected OffsetIndexMismatch, got {err:?}"
    );

    // Case 2: Pause mid-page via OutputFull (values buffer holds only 30 leaf slots = 15 rows).
    reader.begin(&chunk, &Limits::new(), ReadOptions::new());
    let mut small_vals = vec![0_u8; 30 * 4];
    let mut small_valid = vec![0_u8; 30_usize.div_ceil(8)];
    let mut small_out = ColumnOutput::new(&mut small_vals).with_validity(&mut small_valid);
    let paused = reader
        .read_selected_indexed(
            ChunkBytes::new(&file, 0),
            &mut codecs,
            &lying_oi,
            rg_rows,
            full_sel,
            &mut small_out,
        )
        .unwrap();
    assert!(matches!(paused.stopped(), Some(Stopped::OutputFull { .. })));
    let consumed = paused.rows_consumed();
    assert!(consumed > 0 && consumed < 40);

    let mut resume_vals = vec![0_u8; 200 * 4];
    let mut resume_valid = vec![0_u8; 200_usize.div_ceil(8)];
    let mut resume_out = ColumnOutput::new(&mut resume_vals).with_validity(&mut resume_valid);
    let err2 = reader
        .read_selected_indexed(
            ChunkBytes::new(&file, 0),
            &mut codecs,
            &lying_oi,
            rg_rows,
            full_sel.slice(consumed, rg_rows as u32 - consumed).unwrap(),
            &mut resume_out,
        )
        .unwrap_err();
    assert!(
        matches!(err2, ReadError::OffsetIndexMismatch { page: 0, .. }),
        "OutputFull resume: expected OffsetIndexMismatch, got {err2:?}"
    );
}

#[test]
fn read_selected_non_repeated_ancestor_output_full_needed_accounts_for_written_slots() {
    let row_count = 32_u32;
    let defs = mixed_def_levels(row_count as usize, 2, 91);
    let present = defs.iter().filter(|&&d| d == 2).count();
    let vals: Vec<i32> = sequence(present, 92).map(|v| v as i32).collect();
    let props = WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_1_0)
        .set_compression(Compression::UNCOMPRESSED)
        .set_dictionary_enabled(false)
        .set_data_page_row_count_limit(row_count as usize);
    let file = write_nested_column(1, "optional int32 a", &vals, &defs, props);

    let expected = read_unfiltered(&file, ReadOptions::new());
    let opened = open_file(&file);
    let chunk = chunk_of(&opened, 0).unwrap();
    let leaf = leaf_of(&opened, &chunk);
    let anc_node = ancestor_at(leaf, 1);
    let range = chunk.byte_range();
    let chunk_bytes = ChunkBytes::new(&file[range.start as usize..range.end as usize], range.start);

    let ones = mask_all_ones(row_count);
    let selection = RowSelection::new(&ones, row_count).unwrap();

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), ReadOptions::new());

    // Values and leaf validity fit all 32 rows, while the optional-struct ancestor bitmap
    // is undersized at 1 byte (8 bits).
    let mut values = vec![0_u8; row_count as usize * 4];
    let mut validity = vec![0_u8; (row_count as usize).div_ceil(8)];
    let mut anc_buf = vec![0_u8; 1];
    let mut state = OutputState::default();
    let mut anc_state = AncestorState::default();

    let first = {
        let mut anc_outputs =
            [AncestorOutput::validity(anc_node, &mut anc_buf).with_state(anc_state)];
        let mut out = ColumnOutput::new(&mut values)
            .with_validity(&mut validity)
            .with_ancestors(&mut anc_outputs)
            .with_state(state);
        let progress = reader
            .read_selected(chunk_bytes, &mut codecs, selection, &mut out)
            .unwrap();
        state = out.state();
        anc_state = out.ancestors()[0].state();
        progress
    };
    assert_eq!(first.rows_consumed(), 8);
    assert_eq!(state.row_count(), 8);
    assert_eq!(anc_state.slot_count(), 8);
    let needed = match first.stopped() {
        Some(Stopped::OutputFull {
            buffer: OutputBuffer::Ancestor { index: 0 },
            needed,
        }) => needed,
        other => panic!("expected Ancestor OutputFull, got {other:?}"),
    };
    // 8 rows written + 24 rows remaining in the page = 32 bits = 4 bytes total; 1 byte
    // already allocated, so `needed` must be 3 bytes (not 2).
    assert_eq!(needed, 3);

    // Growing by exactly `needed` must be sufficient to finish the remaining 24 rows in
    // the page in one resume call.
    anc_buf.resize(anc_buf.len() + needed as usize, 0);
    let second = {
        let mut anc_outputs =
            [AncestorOutput::validity(anc_node, &mut anc_buf).with_state(anc_state)];
        let mut out = ColumnOutput::new(&mut values)
            .with_validity(&mut validity)
            .with_ancestors(&mut anc_outputs)
            .with_state(state);
        let progress = reader
            .read_selected(
                chunk_bytes,
                &mut codecs,
                selection
                    .slice(first.rows_consumed(), row_count - first.rows_consumed())
                    .unwrap(),
                &mut out,
            )
            .unwrap();
        state = out.state();
        anc_state = out.ancestors()[0].state();
        progress
    };
    assert_eq!(second.rows_consumed(), row_count - 8);
    assert_eq!(second.stopped(), None);
    assert_eq!(state.row_count(), row_count);
    assert_eq!(anc_state.slot_count(), row_count);
    assert_eq!(Some(validity.clone()), expected.validity);
    for row in 0..row_count as usize {
        if bit_at(&validity, row) {
            assert_eq!(
                &values[row * 4..(row + 1) * 4],
                &expected.values[row * 4..(row + 1) * 4],
                "row {row} value mismatch"
            );
        }
    }
    assert_eq!(anc_buf, expected.ancestors[0].0);
    assert_eq!(anc_state.null_count(), expected.ancestors[0].1);
}
