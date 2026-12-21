//! Reading column chunks: from the bytes of each chunk of a column to values (an Arrow
//! bitmap for `BOOLEAN`; and, for variable-width columns, 32-bit Arrow offsets; for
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
//!   when present, UTF-8 validation off, dictionaries materialized).
//! - `read_wide`: the same in batches of [`BATCH_ROW_COUNT_WIDE`] rows, which hold
//!   several pages of the default size. A compressed page is then decompressed straight
//!   into the batch; in `read` it goes through the reader's scratch first.
//! - `read_1anc`, `read_2anc`, on nested optional-struct entries: `read` extracting 1 or
//!   2 ancestor validity bitmaps alongside the leaf via `ColumnOutput::with_ancestors`.
//! - `read_no_crc`, `read_wide_no_crc`, on CRC-stamped entries: the same with
//!   `ReadOptions::new().with_verify_checksums(false)`.
//! - `read_utf8`, `read_wide_utf8`, on UTF-8 `BYTE_ARRAY` entries: the same with
//!   `ReadOptions::new().with_validate_utf8(true)`.
//! - `read_codes`, `read_wide_codes`, on dictionary entries: `read_dictionary` once per
//!   chunk + `read` with `ReadOptions::new().with_dictionary_codes(true)`.
//! - `skip`: `ColumnReader::skip` over every row. Only page headers are read, so this
//!   is what finding the pages costs. Run on the entries of [`SKIP_ENTRIES`] only.
//! - `read_sparse`: a row selection, [`SPARSE_READ_ROW_COUNT`] rows read of every
//!   [`SPARSE_STRIDE_ROW_COUNT`] and the rest skipped, so most skips land inside a page
//!   already prepared and move its cursors past values without writing them. Run on
//!   the entries of [`SPARSE_ENTRIES`] only. Its throughput counts the whole entry's
//!   bytes, so compare its times, not its rates.
//! - `arrow_read`, `arrow_read_wide`, `arrow_skip`: arrow-rs's column reader doing the
//!   same, with its file reader built outside the timed region. For nullable columns,
//!   arrow-rs's low-level `read_records` decodes dense values and `Vec<i16>` definition
//!   levels without spreading into Arrow slots or packing a validity bitmap. For
//!   `BYTE_ARRAY`, it fills `Vec<ByteArray>` without packing contiguous values + offsets.
//!   For `INT96` and decimals, each batch's dense values are then converted as arrow-rs's
//!   array readers convert them (`Int96::to_nanos`; big-endian sign extension into
//!   `i128`). The reference; `cargo xtask bench` runs them only with `--reference`.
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
use parkay::read::column::{
    AncestorOutput, AncestorState, Chunk, ChunkBytes, Codecs, ColumnOutput, ColumnReader,
    OutputBuffer, OutputState, ReadError, ReadOptions, RowSelectionMut, Stopped, ValuesLayout,
};
use parkay::read::metadata::{
    ChunkFacts, ChunkSlot, Columns, LogicalType, Opened, PhysicalType, Repetition, Request, open,
};
use parkay::read::pruning::{Predicate, Value};
use parkay::schema::{Node, Schema};
use parquet::column::page::Page;
use parquet::column::reader::{ColumnReader as ArrowColumnReader, get_typed_column_reader};
use parquet::data_type::{
    BoolType, ByteArrayType, DataType, DoubleType, FixedLenByteArrayType, FloatType, Int32Type,
    Int64Type, Int96, Int96Type,
};
use parquet::file::reader::{FileReader, SerializedFileReader};

/// Rows per batch: the default of `DataFusion`, and small enough that the batch's buffer stays
/// in a core's own cache.
const BATCH_ROW_COUNT: u32 = 8192;

/// Rows per batch of the `_wide` workloads: more than three pages of the default size.
const BATCH_ROW_COUNT_WIDE: u32 = 65_536;

/// The entries `skip` and `arrow_skip` run on. A skip reads page headers and nothing
/// else, so what it costs depends on how many pages there are and which kind of header
/// they carry, not on the values. One entry stands for each kind: pages of the default
/// size, small pages, compressed pages (which a skip must not decompress), V1 and V2
/// pages with levels, variable-width values, and a chunk that starts with a dictionary.
const SKIP_ENTRIES: [&str; 9] = [
    "int32",
    "int32_small_pages",
    "int32_lz4_raw",
    "int32_nullable_half",
    "int32_nullable_v2_lz4_raw",
    "byte_array_short",
    "byte_array_dict_short",
    "list_int32_short",
    "list_int32_short_v2_lz4_raw",
];

/// Rows `read_sparse` reads at the start of each stride.
const SPARSE_READ_ROW_COUNT: u32 = 64;

/// Rows in each stride of `read_sparse`: a read of [`SPARSE_READ_ROW_COUNT`] rows, then
/// a skip of the rest. Well under a page of the default size, so a page is read in about
/// twenty pieces with skips inside it between them.
const SPARSE_STRIDE_ROW_COUNT: u32 = 1024;

/// The entries `read_sparse` runs on: the encodings whose skip inside a page reads the
/// values it passes over, and PLAIN byte arrays beside them.
const SPARSE_ENTRIES: [&str; 10] = [
    "byte_array_short",
    "byte_array_delta_length_short",
    "byte_array_delta_prefix_short",
    "byte_array_delta_prefix_long",
    "flba16_delta_prefix",
    "flba16_delta_prefix_nullable_half",
    "float_alp",
    "float_alp_exceptions",
    "double_alp",
    "double_alp_exceptions",
];

/// Nested optional-struct entries and the ancestor-validity workloads to run beyond
/// `read` (0 ancestors).
const NESTED_ANCESTOR_WORKLOADS: [(&str, &[(&str, &[u8])]); 4] = [
    ("int32_struct_d2_mixed", &[("read_1anc", &[1])]),
    ("int32_struct_d2_mostly_valid", &[("read_1anc", &[1])]),
    (
        "int32_struct_d3_mixed",
        &[("read_1anc", &[1]), ("read_2anc", &[1, 2])],
    ),
    (
        "int32_struct_d3_mostly_valid",
        &[("read_1anc", &[1]), ("read_2anc", &[1, 2])],
    ),
];

/// Non-uncompressed codec for the `decompress` floor benchmark.
#[derive(Clone, Copy)]
enum CompressedCodec {
    Snappy,
    Gzip,
    Zstd,
    Lz4Raw,
}

/// Reusable caller buffers for one batch of `batch_row_count` rows.
struct BatchBuffers {
    row_count: u32,
    values: Vec<u8>,
    offsets: Vec<u8>,
    validity: Vec<u8>,
    ancestors: Vec<Vec<u8>>,
}

/// Reusable caller buffers for dictionary-codes mode (dictionary values/offsets + code batch).
struct DictCodeBuffers {
    row_count: u32,
    dict_values: Vec<u8>,
    dict_offsets: Vec<u8>,
    codes: Vec<u8>,
    validity: Vec<u8>,
}

/// One corpus entry, prepared for every workload.
struct Case<'a> {
    /// The whole file.
    file: &'a [u8],
    /// The file's schema, whose nodes ancestor buffers are attached for.
    schema: Schema,
    /// The one column's chunk in every row group.
    chunks: Vec<Chunk>,
    /// Physical type of the column.
    physical_type: PhysicalType,
    /// Whether the column is a decimal, which arrow-rs converts to `i128` after reading.
    is_decimal: bool,
    /// How the rows are laid out in the values buffer.
    layout: ValuesLayout,
    /// Generous bytes-per-row budget for `BYTE_ARRAY` value buffers so normal batches do
    /// not churn `OutputFull`.
    byte_array_bytes_per_row: usize,
    /// Whether the column is nullable (`definition_level_max >= 1`).
    is_nullable: bool,
    /// Whether the column is repeated (`repetition_level_max >= 1`).
    is_repeated: bool,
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
        let request = Request::new(Columns::All, 0..metadata.row_group_count())
            .with_location()
            .with_data_page_encodings();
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
        let physical_type = chunks[0].physical_type();
        let is_decimal = matches!(
            schema.column(0).unwrap().logical_type(),
            Some(LogicalType::Decimal { .. })
        );
        let layout = chunks[0].values_layout(ReadOptions::new());
        let is_nullable = chunks[0].definition_level_max() > 0;
        let is_repeated = chunks[0].repetition_level_max() > 0;
        let total_rows: u64 = chunks.iter().map(Chunk::value_count).sum();
        let avg_bytes_per_row =
            usize::try_from((decoded_size as u64).div_ceil(total_rows.max(1))).unwrap();
        let byte_array_bytes_per_row = (avg_bytes_per_row + 8).saturating_mul(3);
        let mut case = Self {
            file,
            schema,
            chunks,
            physical_type,
            is_decimal,
            layout,
            byte_array_bytes_per_row,
            is_nullable,
            is_repeated,
            values: Vec::new(),
            arrow: SerializedFileReader::new(Bytes::copy_from_slice(file)).unwrap(),
        };
        let mut reader = ColumnReader::new();
        let mut codecs = Codecs::new();
        let mut buffers = case.buffers(BATCH_ROW_COUNT);
        let mut decoded_bytes = Vec::with_capacity(decoded_size);
        case.read(
            &mut reader,
            &mut codecs,
            &mut buffers,
            ReadOptions::new(),
            &[],
            |decoded, _, _, _| decoded_bytes.extend_from_slice(decoded),
        );
        if case.is_repeated {
            assert_ne!(decoded_bytes.len(), 0);
        } else {
            assert_eq!(decoded_bytes.len(), decoded_size);
        }
        case.values = decoded_bytes;
        case
    }

    /// Reusable buffers for one batch of `row_count` rows.
    fn buffers(&self, row_count: u32) -> BatchBuffers {
        self.buffers_with_ancestors(row_count, 0)
    }

    /// Reusable buffers for one batch of `row_count` rows and `ancestor_count` ancestor
    /// validity/offsets buffers.
    fn buffers_with_ancestors(&self, row_count: u32, ancestor_count: usize) -> BatchBuffers {
        let rows = row_count as usize;
        let slot_est = if self.is_repeated { rows * 4 } else { rows };
        let values_len = match self.layout {
            ValuesLayout::Fixed { value_size } => slot_est * value_size as usize,
            ValuesLayout::Bitmap => slot_est.div_ceil(8),
            ValuesLayout::Variable => (slot_est * self.byte_array_bytes_per_row).max(256 << 10),
            other => panic!("unexpected benchmark values layout {other:?}"),
        };
        let offsets_len = if self.is_variable() {
            (slot_est + 1) * 4
        } else {
            0
        };
        let validity_len = if self.is_nullable {
            slot_est.div_ceil(8)
        } else {
            0
        };
        let ancestors = if self.is_repeated {
            self.repeated_ancestors()
                .iter()
                .map(|(_, is_offsets)| {
                    if *is_offsets {
                        vec![0_u8; (slot_est + 1) * 4]
                    } else {
                        vec![0_u8; slot_est.div_ceil(8)]
                    }
                })
                .collect()
        } else {
            (0..ancestor_count)
                .map(|_| vec![0_u8; rows.div_ceil(8)])
                .collect()
        };
        BatchBuffers {
            row_count,
            values: vec![0; values_len],
            offsets: vec![0; offsets_len],
            validity: vec![0; validity_len],
            ancestors,
        }
    }

    /// Every optional group and repeated node on column 0's path (excluding root), with
    /// `true` for offsets and `false` for validity.
    fn repeated_ancestors(&self) -> Vec<(Node<'_>, bool)> {
        let mut chain = Vec::new();
        let mut cur = Some(self.schema.column(0).unwrap());
        while let Some(node) = cur {
            if node.parent().is_some() {
                chain.push(node);
            }
            cur = node.parent();
        }
        chain.reverse();
        chain
            .into_iter()
            .filter_map(|node| match node.repetition() {
                Some(Repetition::Repeated) => Some((node, true)),
                Some(Repetition::Optional) if node.physical_type().is_none() => Some((node, false)),
                _ => None,
            })
            .collect()
    }

    /// Whether the column's rows are variable-width, with offsets.
    fn is_variable(&self) -> bool {
        self.layout == ValuesLayout::Variable
    }

    /// Pre-sized reusable buffers for dictionary-codes mode.
    fn dict_code_buffers(&self, row_count: u32) -> DictCodeBuffers {
        let rows = row_count as usize;
        let validity_len = if self.is_nullable {
            rows.div_ceil(8)
        } else {
            0
        };
        DictCodeBuffers {
            row_count,
            dict_values: vec![0; 512 << 10],
            dict_offsets: if self.is_variable() {
                vec![0; (65_536 + 1) * 4]
            } else {
                Vec::new()
            },
            codes: vec![0; rows * 4],
            validity: vec![0; validity_len],
        }
    }

    /// Uncompressed payload of every page across all row groups: the exact per-page
    /// byte slices that the codec compresses in the file.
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
                    Page::DataPage { buf, .. } | Page::DictionaryPage { buf, .. } => {
                        buf.as_ref().to_vec()
                    }
                    Page::DataPageV2 {
                        buf,
                        rep_levels_byte_len,
                        def_levels_byte_len,
                        ..
                    } => {
                        let start = (rep_levels_byte_len + def_levels_byte_len) as usize;
                        buf.as_ref()[start..].to_vec()
                    }
                };
                payloads.push(payload);
            }
        }
        assert_ne!(payloads.len(), 0);
        payloads
    }

    /// Finds the optional groups on column 0's path whose definition levels match
    /// `ancestor_thresholds`.
    fn ancestor_nodes(&self, ancestor_thresholds: &[u8]) -> Vec<Node<'_>> {
        let leaf = self.schema.column(0).unwrap();
        ancestor_thresholds
            .iter()
            .map(|&threshold| {
                let mut node = leaf;
                while node.definition_level_max() != threshold {
                    node = node.parent().unwrap();
                }
                node
            })
            .collect()
    }

    /// Reads every chunk in batches into `buffers`, handing each batch's values, offsets
    /// (for `BYTE_ARRAY`), validity slice, and null count to `seen`. When
    /// `ancestor_thresholds` is non-empty, extracts those ancestor validity bitmaps in
    /// the same pass with zero per-batch heap allocations.
    fn read(
        &self,
        reader: &mut ColumnReader,
        codecs: &mut Codecs,
        buffers: &mut BatchBuffers,
        options: ReadOptions,
        ancestor_thresholds: &[u8],
        mut seen: impl FnMut(&[u8], &[u8], &[u8], u32),
    ) {
        if self.is_repeated {
            self.read_repeated(reader, codecs, buffers, options, &mut seen);
            return;
        }
        let bytes = ChunkBytes::new(self.file, 0);
        let batch_row_count = buffers.row_count;
        let ancestor_nodes = self.ancestor_nodes(ancestor_thresholds);
        for chunk in &self.chunks {
            reader.begin(chunk, &Limits::new(), options);
            loop {
                let mut output = ColumnOutput::new(&mut buffers.values);
                if self.is_variable() {
                    output = output.with_offsets(&mut buffers.offsets);
                }
                if self.is_nullable {
                    output = output.with_validity(&mut buffers.validity);
                }
                let (progress, values_size) = match *ancestor_nodes.as_slice() {
                    [] => {
                        let progress = reader
                            .read(bytes, codecs, &mut output, batch_row_count)
                            .unwrap();
                        (progress, output.values_size())
                    }
                    [node0] => {
                        let mut ancestors =
                            [AncestorOutput::validity(node0, &mut buffers.ancestors[0])];
                        let mut output = output.with_ancestors(&mut ancestors);
                        let progress = reader
                            .read(bytes, codecs, &mut output, batch_row_count)
                            .unwrap();
                        let anc_nulls = output.ancestors()[0].null_count();
                        let values_size = output.values_size();
                        let valid_len = (progress.row_count() as usize).div_ceil(8);
                        black_box((&buffers.ancestors[0][..valid_len], anc_nulls));
                        (progress, values_size)
                    }
                    [node0, node1] => {
                        let [buf0, buf1] = buffers.ancestors.as_mut_slice() else {
                            panic!("expected 2 ancestor buffers");
                        };
                        let mut ancestors = [
                            AncestorOutput::validity(node0, buf0),
                            AncestorOutput::validity(node1, buf1),
                        ];
                        let mut output = output.with_ancestors(&mut ancestors);
                        let progress = reader
                            .read(bytes, codecs, &mut output, batch_row_count)
                            .unwrap();
                        let anc_nulls0 = output.ancestors()[0].null_count();
                        let anc_nulls1 = output.ancestors()[1].null_count();
                        let values_size = output.values_size();
                        let valid_len = (progress.row_count() as usize).div_ceil(8);
                        black_box((
                            &buffers.ancestors[0][..valid_len],
                            &buffers.ancestors[1][..valid_len],
                            anc_nulls0,
                            anc_nulls1,
                        ));
                        (progress, values_size)
                    }
                    ref other => panic!("unsupported benchmark ancestor count {}", other.len()),
                };
                let rows = progress.row_count() as usize;
                let values_len = usize::try_from(values_size).unwrap();
                let offsets_len = if self.is_variable() && rows > 0 {
                    (rows + 1) * 4
                } else {
                    0
                };
                let valid_len = if self.is_nullable {
                    rows.div_ceil(8)
                } else {
                    0
                };
                seen(
                    &buffers.values[..values_len],
                    &buffers.offsets[..offsets_len],
                    &buffers.validity[..valid_len],
                    progress.null_count(),
                );
                match progress.stopped() {
                    Stopped::Done => {}
                    Stopped::OutputFull { needed, .. } => {
                        let needed = needed as usize;
                        if buffers.values.len() < needed {
                            buffers.values.resize(needed, 0);
                        }
                    }
                    Stopped::ChunkEnd => break,
                    Stopped::MissingBytes { .. } => panic!("the whole file was given"),
                }
            }
        }
    }

    /// Reads every chunk of a repeated column in batches of `buffers.row_count` whole
    /// rows, building all ancestor offsets and validity buffers in the same pass and
    /// growing slot-indexed buffers once to high-water mark on `OutputFull`.
    fn read_repeated(
        &self,
        reader: &mut ColumnReader,
        codecs: &mut Codecs,
        buffers: &mut BatchBuffers,
        options: ReadOptions,
        seen: &mut impl FnMut(&[u8], &[u8], &[u8], u32),
    ) {
        let bytes = ChunkBytes::new(self.file, 0);
        let batch_row_count = buffers.row_count;
        let anc_specs = self.repeated_ancestors();
        let mut anc_states = vec![AncestorState::default(); anc_specs.len()];
        for chunk in &self.chunks {
            reader.begin(chunk, &Limits::new(), options);
            loop {
                let mut state = OutputState::default();
                anc_states.fill(AncestorState::default());
                let chunk_ended = loop {
                    let remaining = batch_row_count - state.row_count();
                    if remaining == 0 {
                        break false;
                    }
                    let progress = {
                        let mut anc_outs: Vec<AncestorOutput<'_>> = anc_specs
                            .iter()
                            .zip(buffers.ancestors.iter_mut())
                            .zip(anc_states.iter())
                            .map(|(((node, is_offsets), buf), &ast)| {
                                if *is_offsets {
                                    AncestorOutput::offsets(*node, buf).unwrap().with_state(ast)
                                } else {
                                    AncestorOutput::validity(*node, buf).with_state(ast)
                                }
                            })
                            .collect();
                        let mut out = ColumnOutput::new(&mut buffers.values);
                        if self.is_variable() {
                            out = out.with_offsets(&mut buffers.offsets);
                        }
                        if self.is_nullable {
                            out = out.with_validity(&mut buffers.validity);
                        }
                        let mut out = out.with_ancestors(&mut anc_outs).with_state(state);
                        let p = reader.read(bytes, codecs, &mut out, remaining).unwrap();
                        state = out.state();
                        for (dst, src) in anc_states.iter_mut().zip(out.ancestors()) {
                            *dst = src.state();
                        }
                        p
                    };
                    match progress.stopped() {
                        Stopped::Done => break false,
                        Stopped::ChunkEnd => break true,
                        Stopped::OutputFull { buffer, needed } => {
                            let grow = (needed as usize).max(1);
                            match buffer {
                                OutputBuffer::Values => {
                                    buffers.values.resize(buffers.values.len() + grow, 0);
                                }
                                OutputBuffer::Offsets => {
                                    buffers.offsets.resize(buffers.offsets.len() + grow, 0);
                                }
                                OutputBuffer::Validity => {
                                    buffers.validity.resize(buffers.validity.len() + grow, 0);
                                }
                                OutputBuffer::Ancestor { index } => {
                                    let buf = &mut buffers.ancestors[index as usize];
                                    buf.resize(buf.len() + grow, 0);
                                }
                            }
                        }
                        Stopped::MissingBytes { .. } => panic!("the whole file was given"),
                    }
                };
                let slots = state.slot_count() as usize;
                let values_len = usize::try_from(state.values_size()).unwrap();
                let offsets_len = if self.is_variable() && slots > 0 {
                    (slots + 1) * 4
                } else {
                    0
                };
                let valid_len = if self.is_nullable {
                    slots.div_ceil(8)
                } else {
                    0
                };
                for (buf, &ast) in buffers.ancestors.iter().zip(&anc_states) {
                    black_box((buf.as_slice(), ast.slot_count(), ast.null_count()));
                }
                seen(
                    &buffers.values[..values_len],
                    &buffers.offsets[..offsets_len],
                    &buffers.validity[..valid_len],
                    state.null_count(),
                );
                if chunk_ended {
                    break;
                }
            }
        }
    }

    /// Reads every dictionary chunk in dictionary-codes mode: decodes the dictionary page
    /// once per chunk, then reads narrow integer codes in batches.
    fn read_codes(
        &self,
        reader: &mut ColumnReader,
        codecs: &mut Codecs,
        buffers: &mut DictCodeBuffers,
        options: ReadOptions,
    ) {
        let bytes = ChunkBytes::new(self.file, 0);
        let batch_row_count = buffers.row_count;
        let opts = options.with_dictionary_codes(true);
        for chunk in &self.chunks {
            assert!(chunk.is_dictionary_encoded());
            reader.begin(chunk, &Limits::new(), opts);
            loop {
                let mut dict_out = ColumnOutput::new(&mut buffers.dict_values);
                if self.is_variable() {
                    dict_out = dict_out.with_offsets(&mut buffers.dict_offsets);
                }
                match reader.read_dictionary(bytes, codecs, &mut dict_out) {
                    Ok(progress) => {
                        let vals_len = usize::try_from(dict_out.values_size()).unwrap();
                        black_box((&buffers.dict_values[..vals_len], progress.row_count()));
                        match progress.stopped() {
                            Stopped::Done => break,
                            Stopped::OutputFull { needed, .. } => {
                                let needed = needed as usize;
                                if buffers.dict_values.len() < needed {
                                    buffers.dict_values.resize(needed, 0);
                                }
                            }
                            other => panic!("unexpected dictionary stop: {other:?}"),
                        }
                    }
                    Err(ReadError::OutputTooSmall { needed, .. }) => {
                        buffers
                            .dict_values
                            .resize(usize::try_from(needed).unwrap(), 0);
                    }
                    Err(ReadError::OffsetsTooSmall { needed, .. }) => {
                        buffers
                            .dict_offsets
                            .resize(usize::try_from(needed).unwrap(), 0);
                    }
                    Err(err) => panic!("read_dictionary failed: {err:?}"),
                }
            }
            loop {
                let mut out = ColumnOutput::new(&mut buffers.codes);
                if self.is_nullable {
                    out = out.with_validity(&mut buffers.validity);
                }
                let progress = reader
                    .read(bytes, codecs, &mut out, batch_row_count)
                    .unwrap();
                let codes_len = usize::try_from(out.values_size()).unwrap();
                let valid_len = if self.is_nullable {
                    (progress.row_count() as usize).div_ceil(8)
                } else {
                    0
                };
                black_box((
                    &buffers.codes[..codes_len],
                    &buffers.validity[..valid_len],
                    progress.null_count(),
                ));
                match progress.stopped() {
                    Stopped::Done => {}
                    Stopped::ChunkEnd => break,
                    other => panic!("unexpected read_codes stop: {other:?}"),
                }
            }
        }
    }

    /// Evaluates `predicate` across every chunk using `options` and returns the total
    /// matched row count. `initial_mask` holds the incoming selection bits for the largest
    /// chunk (`None` means all-selected `0xFF`).
    fn filter(
        &self,
        reader: &mut ColumnReader,
        codecs: &mut Codecs,
        options: ReadOptions,
        predicate: &Predicate<'_>,
        initial_mask: Option<&[u8]>,
        selection_buf: &mut Vec<u8>,
    ) -> u64 {
        let bytes = ChunkBytes::new(self.file, 0);
        let mut total_matched = 0_u64;
        for chunk in &self.chunks {
            let rows = u32::try_from(chunk.value_count()).unwrap();
            let byte_len = (rows as usize).div_ceil(8);
            selection_buf.resize(byte_len, 0xFF);
            match initial_mask {
                Some(mask) => selection_buf[..byte_len].copy_from_slice(&mask[..byte_len]),
                None => selection_buf[..byte_len].fill(0xFF),
            }
            reader.begin(chunk, &Limits::new(), options);
            let mut selection = RowSelectionMut::new(&mut selection_buf[..byte_len], rows).unwrap();
            let progress = reader
                .filter(bytes, codecs, predicate, &mut selection)
                .unwrap();
            assert_eq!(progress.rows_consumed(), rows);
            assert!(progress.stopped().is_none());
            total_matched += u64::from(progress.rows_matched());
        }
        total_matched
    }

    /// Reads [`SPARSE_READ_ROW_COUNT`] rows of every [`SPARSE_STRIDE_ROW_COUNT`] of every
    /// chunk into `buffers`, skipping the rest, and returns how many rows were read.
    fn read_sparse(
        &self,
        reader: &mut ColumnReader,
        codecs: &mut Codecs,
        buffers: &mut BatchBuffers,
    ) -> u64 {
        let bytes = ChunkBytes::new(self.file, 0);
        let mut row_count = 0;
        for chunk in &self.chunks {
            reader.begin(chunk, &Limits::new(), ReadOptions::new());
            loop {
                let mut output = ColumnOutput::new(&mut buffers.values);
                if self.is_variable() {
                    output = output.with_offsets(&mut buffers.offsets);
                }
                if self.is_nullable {
                    output = output.with_validity(&mut buffers.validity);
                }
                let progress = reader
                    .read(bytes, codecs, &mut output, SPARSE_READ_ROW_COUNT)
                    .unwrap();
                row_count += u64::from(progress.row_count());
                black_box(&buffers.values);
                match progress.stopped() {
                    Stopped::Done => {}
                    Stopped::ChunkEnd => break,
                    other => panic!("a batch of {SPARSE_READ_ROW_COUNT} rows stopped: {other:?}"),
                }
                let skipped = reader
                    .skip(
                        bytes,
                        codecs,
                        SPARSE_STRIDE_ROW_COUNT - SPARSE_READ_ROW_COUNT,
                    )
                    .unwrap();
                if skipped.stopped() == Stopped::ChunkEnd {
                    break;
                }
            }
        }
        row_count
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
        let mut rep_levels = Vec::new();
        for row_group in 0..self.chunks.len() {
            let mut column = get_typed_column_reader::<T>(self.arrow_column(row_group));
            loop {
                values.clear();
                let defs = self.is_nullable.then(|| {
                    def_levels.clear();
                    &mut *def_levels
                });
                let reps = self.is_repeated.then(|| {
                    rep_levels.clear();
                    &mut rep_levels
                });
                let (records, _, _) = column
                    .read_records(batch_row_count as usize, defs, reps, values)
                    .unwrap();
                black_box((&*values, &*def_levels, &rep_levels));
                if records == 0 {
                    break;
                }
            }
        }
    }

    /// [`Self::arrow_read`], then converting each batch's values with `convert` into
    /// `converted`, as arrow-rs's array readers convert `INT96` and decimals after
    /// reading them.
    fn arrow_read_converted<T: DataType, O>(
        &self,
        values: &mut Vec<T::T>,
        def_levels: &mut Vec<i16>,
        converted: &mut Vec<O>,
        batch_row_count: u32,
        convert: impl Fn(&T::T) -> O,
    ) {
        for row_group in 0..self.chunks.len() {
            let mut column = get_typed_column_reader::<T>(self.arrow_column(row_group));
            loop {
                values.clear();
                let defs = self.is_nullable.then(|| {
                    def_levels.clear();
                    &mut *def_levels
                });
                let (records, _, _) = column
                    .read_records(batch_row_count as usize, defs, None, values)
                    .unwrap();
                converted.clear();
                converted.extend(values.iter().map(&convert));
                black_box((&*converted, &*def_levels));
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
        // Note: Brotli has no floor: compressing the pages for one takes a Brotli
        // compressor, which Parkay does not depend on.
        FixtureCodec::Uncompressed | FixtureCodec::Brotli => return,
        FixtureCodec::Snappy => CompressedCodec::Snappy,
        FixtureCodec::Gzip => CompressedCodec::Gzip,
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
            CompressedCodec::Gzip => {
                let mut compressor =
                    libdeflater::Compressor::new(libdeflater::CompressionLvl::default());
                let blocks = compress_blocks(&payloads, |p| {
                    let mut buf = vec![0; compressor.gzip_compress_bound(p.len())];
                    let written = compressor.gzip_compress(p, &mut buf).unwrap();
                    buf.truncate(written);
                    buf
                });
                let mut decoder = libdeflater::Decompressor::new();
                bench_decompress_loop(b, &blocks, &mut page, |block, out| {
                    decoder.gzip_decompress(block, out).unwrap();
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

fn bench_read_variant<'a>(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    name: impl Into<String>,
    case: impl Fn() -> &'a Case<'a>,
    batch_row_count: u32,
    options: ReadOptions,
    ancestor_thresholds: &'static [u8],
) {
    group.bench_function(name, |b| {
        let case = case();
        let mut reader = ColumnReader::new();
        let mut codecs = Codecs::new();
        let mut buffers = case.buffers_with_ancestors(batch_row_count, ancestor_thresholds.len());
        b.iter(|| {
            case.read(
                &mut reader,
                &mut codecs,
                &mut buffers,
                options,
                ancestor_thresholds,
                |decoded, offsets, valid_bits, null_count| {
                    black_box((decoded, offsets, valid_bits, null_count));
                },
            );
        });
    });
}

fn bench_codes_variant<'a>(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    name: impl Into<String>,
    case: impl Fn() -> &'a Case<'a>,
    batch_row_count: u32,
    options: ReadOptions,
) {
    group.bench_function(name, |b| {
        let case = case();
        let mut reader = ColumnReader::new();
        let mut codecs = Codecs::new();
        let mut buffers = case.dict_code_buffers(batch_row_count);
        b.iter(|| {
            case.read_codes(&mut reader, &mut codecs, &mut buffers, options);
        });
    });
}

fn bench_arrow_read<T: DataType>(
    b: &mut criterion::Bencher<'_>,
    case: &Case<'_>,
    batch_row_count: u32,
) {
    let mut values = Vec::new();
    let mut def_levels = Vec::new();
    b.iter(|| case.arrow_read::<T>(&mut values, &mut def_levels, batch_row_count));
}

fn bench_arrow_read_converted<T: DataType, O>(
    b: &mut criterion::Bencher<'_>,
    case: &Case<'_>,
    batch_row_count: u32,
    convert: impl Fn(&T::T) -> O,
) {
    let mut values = Vec::new();
    let mut def_levels = Vec::new();
    let mut converted = Vec::new();
    b.iter(|| {
        case.arrow_read_converted::<T, O>(
            &mut values,
            &mut def_levels,
            &mut converted,
            batch_row_count,
            &convert,
        );
    });
}

/// A big-endian two's-complement decimal as arrow-rs's array readers convert it to
/// `Decimal128`: sign-extended to 16 bytes, then read as `i128`, with an empty value read
/// as `0` (`parquet::arrow::buffer::bit_util::sign_extend_be`, which is not public).
fn arrow_decimal128(value: &[u8]) -> i128 {
    let Some(&first) = value.first() else {
        return 0;
    };
    let mut extended = if first & 0x80 == 0 {
        [0_u8; 16]
    } else {
        [u8::MAX; 16]
    };
    extended[16 - value.len()..].copy_from_slice(value);
    i128::from_be_bytes(extended)
}

fn bench_skip_and_sparse<'a>(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    name: &str,
    case: impl Fn() -> &'a Case<'a>,
) {
    if SPARSE_ENTRIES.contains(&name) {
        group.bench_function("read_sparse", |b| {
            let case = case();
            let mut reader = ColumnReader::new();
            let mut codecs = Codecs::new();
            let mut buffers = case.buffers(SPARSE_READ_ROW_COUNT);
            b.iter(|| black_box(case.read_sparse(&mut reader, &mut codecs, &mut buffers)));
        });
    }
    if SKIP_ENTRIES.contains(&name) {
        group.bench_function("skip", |b| {
            let case = case();
            let mut reader = ColumnReader::new();
            let mut codecs = Codecs::new();
            b.iter(|| black_box(case.skip(&mut reader, &mut codecs)));
        });
        group.bench_function("arrow_skip", |b| {
            let case = case();
            match case.physical_type {
                PhysicalType::Int32 => b.iter(|| black_box(case.arrow_skip::<Int32Type>())),
                PhysicalType::Int64 => b.iter(|| black_box(case.arrow_skip::<Int64Type>())),
                PhysicalType::ByteArray => {
                    b.iter(|| black_box(case.arrow_skip::<ByteArrayType>()));
                }
                other => panic!("unexpected benchmark physical type {other:?}"),
            }
        });
    }
}

/// Benchmarks `ColumnReader::filter` (`encoded_pushdown(true)` vs `false`) on ALP and
/// PLAIN entries across mixed, pruning, and sparse-selection regimes.
fn column_filter_spec(
    name: &str,
) -> Option<(Predicate<'static>, Option<Predicate<'static>>, bool)> {
    let spec = match name {
        "float_alp" => (
            Predicate::GtEq(Value::Float(0.0)),
            Some(Predicate::GtEq(Value::Float(100.0))),
            false,
        ),
        "double_alp" => (
            Predicate::GtEq(Value::Double(0.0)),
            Some(Predicate::GtEq(Value::Double(100.0))),
            true,
        ),
        "double_alp_exceptions" | "double_alp_nullable_half" => {
            (Predicate::GtEq(Value::Double(0.0)), None, false)
        }
        "int32" | "int32_delta" => (Predicate::GtEq(Value::Int32(0)), None, true),
        "int64_delta" | "int64_delta_nullable_half" => {
            (Predicate::GtEq(Value::Int64(0)), None, false)
        }
        "int64_delta_step" => (
            Predicate::GtEq(Value::Int64(0)),
            Some(Predicate::Lt(Value::Int64(-1))),
            true,
        ),
        "float_split" => (
            Predicate::GtEq(Value::Float(0.0)),
            Some(Predicate::GtEq(Value::Float(1000.0))),
            true,
        ),
        "double_split" => (
            Predicate::GtEq(Value::Double(0.0)),
            Some(Predicate::GtEq(Value::Double(1000.0))),
            true,
        ),
        "float_split_nullable_half" => (Predicate::GtEq(Value::Float(0.0)), None, false),
        "byte_array_short"
        | "byte_array_long"
        | "byte_array_delta_length_short"
        | "byte_array_delta_length_long"
        | "byte_array_delta_prefix_short"
        | "byte_array_delta_prefix_long" => (
            Predicate::Contains {
                needle: b"abc",
                ignore_ascii_case: false,
            },
            None,
            true,
        ),
        "byte_array_delta_length_nullable_half" | "byte_array_delta_prefix_nullable_half" => (
            Predicate::Contains {
                needle: b"abc",
                ignore_ascii_case: false,
            },
            None,
            false,
        ),
        "flba16_delta_prefix" => (
            Predicate::GtEq(Value::FixedLenByteArray(&[0x80_u8; 16])),
            None,
            true,
        ),
        _ => return None,
    };
    Some(spec)
}

fn bench_column_filter<'a>(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    name: &str,
    case: impl Fn() -> &'a Case<'a> + Copy,
) {
    let Some((mixed_pred, prune_pred, bench_sparse)) = column_filter_spec(name) else {
        return;
    };

    let bench_pair = |g: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
                      label: &str,
                      predicate: Predicate<'static>,
                      sparse: bool| {
        for (variant, enabled) in [("pushdown", true), ("materialized", false)] {
            g.bench_function(format!("filter_{label}_{variant}"), |b| {
                let case = case();
                let max_rows = case
                    .chunks
                    .iter()
                    .map(|c| u32::try_from(c.value_count()).unwrap())
                    .max()
                    .unwrap_or(0);
                let mask_bytes = (max_rows as usize).div_ceil(8);
                let sparse_mask = sparse.then(|| {
                    let mut mask = vec![0_u8; mask_bytes];
                    let mut row = 0_usize;
                    while row < max_rows as usize {
                        for i in 0..16 {
                            let idx = row + i;
                            if idx < max_rows as usize {
                                mask[idx >> 3] |= 1_u8 << (idx & 7);
                            }
                        }
                        row += 1600;
                    }
                    mask
                });
                let options = ReadOptions::new().with_encoded_pushdown(enabled);
                let mut reader = ColumnReader::new();
                let mut codecs = Codecs::new();
                let mut sel_buf = Vec::with_capacity(mask_bytes);
                b.iter(|| {
                    black_box(case.filter(
                        &mut reader,
                        &mut codecs,
                        options,
                        &predicate,
                        sparse_mask.as_deref(),
                        &mut sel_buf,
                    ))
                });
            });
        }
    };

    bench_pair(group, "mixed", mixed_pred, false);
    if let Some(prune) = prune_pred {
        bench_pair(group, "prune", prune, false);
    }
    if bench_sparse {
        bench_pair(group, "sparse", mixed_pred, true);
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
    for (workload, batch_row_count) in [
        ("read", BATCH_ROW_COUNT),
        ("read_wide", BATCH_ROW_COUNT_WIDE),
    ] {
        bench_read_variant(
            &mut group,
            workload,
            case,
            batch_row_count,
            ReadOptions::new(),
            &[],
        );
        if fixture.has_crc {
            let no_crc = ReadOptions::new().with_verify_checksums(false);
            bench_read_variant(
                &mut group,
                format!("{workload}_no_crc"),
                case,
                batch_row_count,
                no_crc,
                &[],
            );
        }
        if fixture.bench_utf8 {
            let utf8 = ReadOptions::new().with_validate_utf8(true);
            bench_read_variant(
                &mut group,
                format!("{workload}_utf8"),
                case,
                batch_row_count,
                utf8,
                &[],
            );
        }
        if fixture.bench_dict_codes {
            bench_codes_variant(
                &mut group,
                format!("{workload}_codes"),
                case,
                batch_row_count,
                ReadOptions::new(),
            );
        }
        group.bench_function(format!("arrow_{workload}"), |b| {
            bench_arrow_read_any(b, case(), batch_row_count);
        });
    }
    if let Some((_, ancestor_workloads)) = NESTED_ANCESTOR_WORKLOADS
        .iter()
        .find(|(name, _)| *name == fixture.name)
    {
        for &(workload, thresholds) in *ancestor_workloads {
            bench_read_variant(
                &mut group,
                workload,
                case,
                BATCH_ROW_COUNT,
                ReadOptions::new(),
                thresholds,
            );
        }
    }
    bench_skip_and_sparse(&mut group, fixture.name, case);
    bench_column_filter(&mut group, fixture.name, case);
    bench_decompress(&mut group, case, fixture.codec);
    group.bench_function("memcpy", |b| {
        let case = case();
        let mut batch = case.buffers(BATCH_ROW_COUNT).values;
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

/// arrow-rs reading every chunk of `case` in batches of `batch_row_count` rows, with the
/// conversion its array readers make for the column's type.
fn bench_arrow_read_any(b: &mut criterion::Bencher<'_>, case: &Case<'_>, batch_row_count: u32) {
    match (case.physical_type, case.is_decimal) {
        (PhysicalType::Boolean, _) => {
            bench_arrow_read::<BoolType>(b, case, batch_row_count);
        }
        (PhysicalType::Int32, _) => bench_arrow_read::<Int32Type>(b, case, batch_row_count),
        (PhysicalType::Int64, _) => bench_arrow_read::<Int64Type>(b, case, batch_row_count),
        (PhysicalType::Float, _) => bench_arrow_read::<FloatType>(b, case, batch_row_count),
        (PhysicalType::Double, _) => bench_arrow_read::<DoubleType>(b, case, batch_row_count),
        (PhysicalType::Int96, _) => {
            bench_arrow_read_converted::<Int96Type, i64>(b, case, batch_row_count, Int96::to_nanos);
        }
        (PhysicalType::ByteArray, false) => {
            bench_arrow_read::<ByteArrayType>(b, case, batch_row_count);
        }
        (PhysicalType::ByteArray, true) => {
            bench_arrow_read_converted::<ByteArrayType, i128>(b, case, batch_row_count, |value| {
                arrow_decimal128(value.data())
            });
        }
        (PhysicalType::FixedLenByteArray, false) => {
            bench_arrow_read::<FixedLenByteArrayType>(b, case, batch_row_count);
        }
        (PhysicalType::FixedLenByteArray, true) => {
            bench_arrow_read_converted::<FixedLenByteArrayType, i128>(
                b,
                case,
                batch_row_count,
                |value| arrow_decimal128(value.data()),
            );
        }
    }
}

fn benches(c: &mut Criterion) {
    let fixtures = column_fixtures();
    for name in SKIP_ENTRIES {
        assert!(
            fixtures.iter().any(|fixture| fixture.name == name),
            "`{name}` in SKIP_ENTRIES is not a corpus entry"
        );
    }
    for (name, _) in NESTED_ANCESTOR_WORKLOADS {
        assert!(
            fixtures.iter().any(|fixture| fixture.name == name),
            "`{name}` in NESTED_ANCESTOR_WORKLOADS is not a corpus entry"
        );
    }
    for fixture in &fixtures {
        bench_entry(c, fixture);
    }
}

criterion_group!(column, benches);
criterion_main!(column);
