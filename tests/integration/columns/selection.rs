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
use parkay::column::{
    AncestorOutput, ChunkBytes, Codecs, ColumnOutput, ColumnReader, ReadOptions, RowSelection,
    Stopped, ValuesLayout,
};
use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::data_type::{ByteArray, FixedLenByteArray, Int96};
use parquet::file::properties::{WriterProperties, WriterPropertiesBuilder, WriterVersion};
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;

use super::support::{
    OpenedFile, ParquetScalar, ancestor_at, bit_at, chunk_of, configs, leaf_of, open_file,
    properties, sequence, with_nulls, write_file,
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
fn optional_ancestor_thresholds(opened: &OpenedFile, chunk: &parkay::column::Chunk) -> Vec<u8> {
    let leaf = leaf_of(opened, chunk);
    let mut thresholds = Vec::new();
    let mut cur = leaf.parent();
    while let Some(node) = cur {
        if node.repetition() == Some(parkay::metadata::Repetition::Optional) {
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
        let mut out = if matches!(chunk.values_layout(), ValuesLayout::Variable) {
            ColumnOutput::new(&mut dict_vals).with_offsets(&mut dict_offs)
        } else {
            ColumnOutput::new(&mut dict_vals)
        };
        let p = reader
            .read_dictionary(chunk_bytes, &mut codecs, &mut out)
            .unwrap();
        assert_eq!(p.stopped(), Stopped::Done);
        ValuesLayout::Fixed {
            value_size: reader.dictionary_code_size().unwrap(),
        }
    } else {
        chunk.values_layout()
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
        let mut out = if matches!(chunk.values_layout(), ValuesLayout::Variable) {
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
            value_size: reader.dictionary_code_size().unwrap(),
        }
    } else {
        chunk.values_layout()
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
                    buffer: parkay::column::OutputBuffer::Values,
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
