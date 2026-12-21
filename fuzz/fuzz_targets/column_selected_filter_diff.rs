//! Differential fuzz target for [`ColumnReader::read_selected`],
//! [`ColumnReader::read_selected_indexed`], [`ColumnReader::filter`], and
//! [`ColumnReader::filter_indexed`].
//!
//! Generates small valid multi-page Parquet column chunks via `arrow-rs` covering:
//! - Physical types: `INT32`, `INT64`, `FLOAT`, `DOUBLE`, `BOOLEAN`, `BYTE_ARRAY`,
//!   `FIXED_LEN_BYTE_ARRAY`
//! - Nesting: required flat, nullable flat, optional struct (nullable & required leaf),
//!   repeated `List<Int32>`
//! - Page versions: V1 & V2
//! - Encodings: `PLAIN`, `RLE_DICTIONARY`, `DELTA_BINARY_PACKED`, `BYTE_STREAM_SPLIT`,
//!   `RLE` (boolean)
//! - Compression: `UNCOMPRESSED`, `LZ4_RAW`
//! - `OffsetIndex` with skipped pages poisoned (`0xFF`)
//!
//! Differential oracles:
//! 1. `read_selected` & `read_selected_indexed` vs unfiltered `ColumnReader::read`
//!    filtered in-memory (values, offsets, leaf validity + null count, ancestor validity &
//!    offsets, unaligned `RowSelection` slices, and multi-call sliced resume).
//! 2. `filter` & `filter_indexed` (non-repeated columns) vs unfiltered
//!    `ColumnReader::read` + row-by-row predicate evaluation combined with a fuzzed
//!    pre-populated `RowSelectionMut`, verifying bits outside `[bit_offset, bit_offset +
//!    row_count)` are untouched.

#![no_main]

use std::sync::Arc;

use libfuzzer_sys::arbitrary::Unstructured;
use libfuzzer_sys::fuzz_target;
use parkay::Limits;
use parkay::index::OffsetIndex;
use parkay::read::column::{
    AncestorOutput, AncestorState, Chunk, ChunkBytes, Codecs, ColumnOutput, ColumnReader,
    OutputState, ReadOptions, RowSelection, RowSelectionMut, Stopped, ValuesLayout,
};
use parkay::read::metadata::{
    ChunkFacts, ChunkSlot, Columns, Opened, PageIndexLocations, Repetition, Request, open,
};
use parkay::read::pruning::{Predicate, Value};
use parkay::schema::{Node, Schema};
use parquet::basic::{Compression, Encoding};
use parquet::data_type::{
    BoolType, ByteArray, ByteArrayType, DataType, DoubleType, FixedLenByteArray,
    FixedLenByteArrayType, FloatType, Int32Type, Int64Type,
};
use parquet::file::properties::{WriterProperties, WriterPropertiesBuilder, WriterVersion};
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;

/// Upper bound on generated rows per fuzz case so every iteration stays fast.
const MAX_ROWS: usize = 160;
/// Upper bound on `BYTE_ARRAY` element length.
const MAX_VAR_LEN: usize = 24;
/// Upper bound on `List<Int32>` elements per row.
const MAX_LIST_LEN: usize = 6;
/// Upper bound on `Predicate::In` literal count.
const MAX_IN_LEN: usize = 6;

#[derive(Clone, Copy, Debug)]
enum ColKind {
    Int32,
    Int64,
    Float,
    Double,
    Boolean,
    ByteArray,
    FixedLen(u8),
}

#[derive(Clone, Copy, Debug)]
enum Nesting {
    Required,
    Nullable,
    OptionalStructNullableLeaf,
    OptionalStructRequiredLeaf,
    RepeatedListInt32,
}

#[derive(Clone, Copy, Debug)]
enum EncodingChoice {
    Plain,
    Dictionary,
    DeltaBinaryPacked,
    ByteStreamSplit,
    RleBool,
}

fn bit_at(bitmap: &[u8], index: usize) -> bool {
    (bitmap[index >> 3] >> (index & 7)) & 1 != 0
}

fn set_bit(bitmap: &mut [u8], index: usize, value: bool) {
    if value {
        bitmap[index >> 3] |= 1_u8 << (index & 7);
    } else {
        bitmap[index >> 3] &= !(1_u8 << (index & 7));
    }
}

fn decode_i32_offsets(bytes: &[u8], count: u32) -> Vec<i32> {
    let n = count as usize + 1;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let off = i * 4;
        out.push(i32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()));
    }
    out
}

// ---------------------------------------------------------------------------
// Parquet file generation via arrow-rs
// ---------------------------------------------------------------------------

fn choose_col_kind(u: &mut Unstructured<'_>) -> ColKind {
    match u.arbitrary::<u8>().unwrap_or(0) % 7 {
        0 => ColKind::Int32,
        1 => ColKind::Int64,
        2 => ColKind::Float,
        3 => ColKind::Double,
        4 => ColKind::Boolean,
        5 => ColKind::ByteArray,
        _ => {
            const WIDTHS: [u8; 5] = [1, 2, 4, 8, 16];
            let w = WIDTHS[usize::from(u.arbitrary::<u8>().unwrap_or(0)) % WIDTHS.len()];
            ColKind::FixedLen(w)
        }
    }
}

fn choose_nesting(u: &mut Unstructured<'_>, kind: ColKind) -> Nesting {
    let modes = if matches!(kind, ColKind::Int32) { 5 } else { 4 };
    match u.arbitrary::<u8>().unwrap_or(0) % modes {
        0 => Nesting::Required,
        1 => Nesting::Nullable,
        2 => Nesting::OptionalStructNullableLeaf,
        3 => Nesting::OptionalStructRequiredLeaf,
        _ => Nesting::RepeatedListInt32,
    }
}

fn choose_encoding(
    u: &mut Unstructured<'_>,
    kind: ColKind,
    version: WriterVersion,
) -> EncodingChoice {
    match kind {
        ColKind::Int32 | ColKind::Int64 => match u.arbitrary::<u8>().unwrap_or(0) % 4 {
            0 => EncodingChoice::Plain,
            1 => EncodingChoice::Dictionary,
            2 => EncodingChoice::DeltaBinaryPacked,
            _ => EncodingChoice::ByteStreamSplit,
        },
        ColKind::Float | ColKind::Double | ColKind::FixedLen(_) => {
            match u.arbitrary::<u8>().unwrap_or(0) % 3 {
                0 => EncodingChoice::Plain,
                1 => EncodingChoice::Dictionary,
                _ => EncodingChoice::ByteStreamSplit,
            }
        }
        ColKind::ByteArray => match u.arbitrary::<u8>().unwrap_or(0) % 2 {
            0 => EncodingChoice::Plain,
            _ => EncodingChoice::Dictionary,
        },
        ColKind::Boolean => {
            if matches!(version, WriterVersion::PARQUET_2_0)
                && (u.arbitrary::<u8>().unwrap_or(0) & 1) != 0
            {
                EncodingChoice::RleBool
            } else {
                EncodingChoice::Plain
            }
        }
    }
}

fn build_writer_props(
    version: WriterVersion,
    compression: Compression,
    encoding: EncodingChoice,
    page_row_limit: usize,
) -> WriterPropertiesBuilder {
    let mut b = WriterProperties::builder()
        .set_writer_version(version)
        .set_compression(compression)
        .set_write_batch_size(12)
        .set_data_page_row_count_limit(page_row_limit);
    match encoding {
        EncodingChoice::Plain => {
            b = b
                .set_dictionary_enabled(false)
                .set_encoding(Encoding::PLAIN);
        }
        EncodingChoice::Dictionary => {
            b = b.set_dictionary_enabled(true);
        }
        EncodingChoice::DeltaBinaryPacked => {
            b = b
                .set_dictionary_enabled(false)
                .set_encoding(Encoding::DELTA_BINARY_PACKED);
        }
        EncodingChoice::ByteStreamSplit => {
            b = b
                .set_dictionary_enabled(false)
                .set_encoding(Encoding::BYTE_STREAM_SPLIT);
        }
        EncodingChoice::RleBool => {
            b = b.set_dictionary_enabled(false).set_encoding(Encoding::RLE);
        }
    }
    b
}

fn schema_type_decl(kind: ColKind) -> String {
    match kind {
        ColKind::Int32 => "int32".to_owned(),
        ColKind::Int64 => "int64".to_owned(),
        ColKind::Float => "float".to_owned(),
        ColKind::Double => "double".to_owned(),
        ColKind::Boolean => "boolean".to_owned(),
        ColKind::ByteArray => "binary".to_owned(),
        ColKind::FixedLen(w) => format!("fixed_len_byte_array({w})"),
    }
}

fn build_schema_string(kind: ColKind, nesting: Nesting) -> String {
    let ty = schema_type_decl(kind);
    match nesting {
        Nesting::Required => format!("message m {{ required {ty} a; }}"),
        Nesting::Nullable => format!("message m {{ optional {ty} a; }}"),
        Nesting::OptionalStructNullableLeaf => {
            format!("message m {{ optional group s {{ optional {ty} a; }} }}")
        }
        Nesting::OptionalStructRequiredLeaf => {
            format!("message m {{ optional group s {{ required {ty} a; }} }}")
        }
        Nesting::RepeatedListInt32 => {
            "message m { optional group items (LIST) { repeated group list { optional int32 element; } } }"
                .to_owned()
        }
    }
}

fn write_column_file<T: DataType>(
    schema_str: &str,
    values: &[T::T],
    def_levels: Option<&[i16]>,
    rep_levels: Option<&[i16]>,
    props: WriterPropertiesBuilder,
) -> Option<Vec<u8>> {
    let schema = Arc::new(parse_message_type(schema_str).ok()?);
    let mut buf = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut buf, schema, Arc::new(props.build())).ok()?;
    let mut rg = writer.next_row_group().ok()?;
    let mut col = rg.next_column().ok()??;
    col.typed::<T>()
        .write_batch(values, def_levels, rep_levels)
        .ok()?;
    col.close().ok()?;
    rg.close().ok()?;
    writer.close().ok()?;
    Some(buf)
}

fn gen_i32(u: &mut Unstructured<'_>, small_domain: bool) -> i32 {
    if small_domain {
        i32::from(u.arbitrary::<i8>().unwrap_or(0) % 16)
    } else {
        match u.arbitrary::<u8>().unwrap_or(0) % 8 {
            0 => i32::MIN,
            1 => i32::MAX,
            2 => 0,
            3 => -1,
            4 => 1,
            _ => u.arbitrary::<i32>().unwrap_or(0),
        }
    }
}

fn gen_i64(u: &mut Unstructured<'_>, small_domain: bool) -> i64 {
    if small_domain {
        i64::from(u.arbitrary::<i8>().unwrap_or(0) % 16)
    } else {
        match u.arbitrary::<u8>().unwrap_or(0) % 8 {
            0 => i64::MIN,
            1 => i64::MAX,
            2 => 0,
            3 => -1,
            4 => 1,
            _ => u.arbitrary::<i64>().unwrap_or(0),
        }
    }
}

fn gen_f32(u: &mut Unstructured<'_>, small_domain: bool) -> f32 {
    const SPECIALS: [f32; 8] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        42.5,
    ];
    let tag = u.arbitrary::<u8>().unwrap_or(0);
    if small_domain || tag.trailing_zeros() >= 2 {
        SPECIALS[usize::from(tag) % SPECIALS.len()]
    } else {
        f32::from_bits(u.arbitrary::<u32>().unwrap_or(0))
    }
}

fn gen_f64(u: &mut Unstructured<'_>, small_domain: bool) -> f64 {
    const SPECIALS: [f64; 8] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        42.5,
    ];
    let tag = u.arbitrary::<u8>().unwrap_or(0);
    if small_domain || tag.trailing_zeros() >= 2 {
        SPECIALS[usize::from(tag) % SPECIALS.len()]
    } else {
        f64::from_bits(u.arbitrary::<u64>().unwrap_or(0))
    }
}

fn gen_bytes(u: &mut Unstructured<'_>, small_domain: bool) -> Vec<u8> {
    if small_domain {
        const POOL: [&[u8]; 6] = [b"", b"a", b"ab", b"b", b"hello", b"\x00\xff"];
        POOL[usize::from(u.arbitrary::<u8>().unwrap_or(0)) % POOL.len()].to_vec()
    } else {
        let len = usize::from(u.arbitrary::<u8>().unwrap_or(0)) % (MAX_VAR_LEN + 1);
        u.bytes(len).unwrap_or(&[]).to_vec()
    }
}

fn gen_flba(u: &mut Unstructured<'_>, width: u8, small_domain: bool) -> Vec<u8> {
    let w = usize::from(width);
    if small_domain {
        let fill = u.arbitrary::<u8>().unwrap_or(0) % 6;
        vec![fill; w]
    } else {
        let mut v = vec![0_u8; w];
        let raw = u.bytes(w).unwrap_or(&[]);
        v[..raw.len()].copy_from_slice(raw);
        v
    }
}

fn gen_flat_def_levels(
    u: &mut Unstructured<'_>,
    nesting: Nesting,
    row_count: usize,
) -> Option<Vec<i16>> {
    match nesting {
        Nesting::Required => None,
        Nesting::Nullable | Nesting::OptionalStructRequiredLeaf => {
            let mut defs = Vec::with_capacity(row_count);
            for _ in 0..row_count {
                let is_valid = !u.arbitrary::<u8>().unwrap_or(0).is_multiple_of(4);
                defs.push(i16::from(is_valid));
            }
            Some(defs)
        }
        Nesting::OptionalStructNullableLeaf => {
            let mut defs = Vec::with_capacity(row_count);
            for _ in 0..row_count {
                let d = match u.arbitrary::<u8>().unwrap_or(0) % 6 {
                    0 => 0, // struct null
                    1 => 1, // struct valid, leaf null
                    _ => 2, // both valid
                };
                defs.push(d);
            }
            Some(defs)
        }
        Nesting::RepeatedListInt32 => unreachable!("handled separately"),
    }
}

fn generate_parquet_file(
    u: &mut Unstructured<'_>,
    kind: ColKind,
    nesting: Nesting,
    encoding: EncodingChoice,
    props: WriterPropertiesBuilder,
    row_count: usize,
) -> Option<Vec<u8>> {
    let schema_str = build_schema_string(kind, nesting);
    let small_domain = matches!(encoding, EncodingChoice::Dictionary);

    if matches!(nesting, Nesting::RepeatedListInt32) {
        let mut defs = Vec::new();
        let mut reps = Vec::new();
        let mut vals = Vec::new();
        for _ in 0..row_count {
            match u.arbitrary::<u8>().unwrap_or(0) % 6 {
                0 => {
                    reps.push(0);
                    defs.push(0); // null list
                }
                1 => {
                    reps.push(0);
                    defs.push(1); // empty list
                }
                _ => {
                    let len = (usize::from(u.arbitrary::<u8>().unwrap_or(0)) % MAX_LIST_LEN) + 1;
                    for i in 0..len {
                        reps.push(i16::from(i != 0));
                        if u.arbitrary::<u8>().unwrap_or(0).is_multiple_of(4) {
                            defs.push(2); // null element
                        } else {
                            defs.push(3); // present element
                            vals.push(gen_i32(u, small_domain));
                        }
                    }
                }
            }
        }
        return write_column_file::<Int32Type>(&schema_str, &vals, Some(&defs), Some(&reps), props);
    }

    let defs = gen_flat_def_levels(u, nesting, row_count);
    let max_def: i16 = match nesting {
        Nesting::Required => 0,
        Nesting::Nullable | Nesting::OptionalStructRequiredLeaf => 1,
        Nesting::OptionalStructNullableLeaf => 2,
        Nesting::RepeatedListInt32 => unreachable!(),
    };
    let present_count = defs
        .as_ref()
        .map_or(row_count, |ds| ds.iter().filter(|&&d| d == max_def).count());

    match kind {
        ColKind::Int32 => {
            let vals: Vec<i32> = (0..present_count)
                .map(|_| gen_i32(u, small_domain))
                .collect();
            write_column_file::<Int32Type>(&schema_str, &vals, defs.as_deref(), None, props)
        }
        ColKind::Int64 => {
            let vals: Vec<i64> = (0..present_count)
                .map(|_| gen_i64(u, small_domain))
                .collect();
            write_column_file::<Int64Type>(&schema_str, &vals, defs.as_deref(), None, props)
        }
        ColKind::Float => {
            let vals: Vec<f32> = (0..present_count)
                .map(|_| gen_f32(u, small_domain))
                .collect();
            write_column_file::<FloatType>(&schema_str, &vals, defs.as_deref(), None, props)
        }
        ColKind::Double => {
            let vals: Vec<f64> = (0..present_count)
                .map(|_| gen_f64(u, small_domain))
                .collect();
            write_column_file::<DoubleType>(&schema_str, &vals, defs.as_deref(), None, props)
        }
        ColKind::Boolean => {
            let vals: Vec<bool> = (0..present_count)
                .map(|_| (u.arbitrary::<u8>().unwrap_or(0) & 1) != 0)
                .collect();
            write_column_file::<BoolType>(&schema_str, &vals, defs.as_deref(), None, props)
        }
        ColKind::ByteArray => {
            let vals: Vec<ByteArray> = (0..present_count)
                .map(|_| ByteArray::from(gen_bytes(u, small_domain)))
                .collect();
            write_column_file::<ByteArrayType>(&schema_str, &vals, defs.as_deref(), None, props)
        }
        ColKind::FixedLen(w) => {
            let vals: Vec<FixedLenByteArray> = (0..present_count)
                .map(|_| FixedLenByteArray::from(gen_flba(u, w, small_domain)))
                .collect();
            write_column_file::<FixedLenByteArrayType>(
                &schema_str,
                &vals,
                defs.as_deref(),
                None,
                props,
            )
        }
    }
}

// ---------------------------------------------------------------------------
// Parkay opening & OffsetIndex helpers
// ---------------------------------------------------------------------------

struct OpenedParkay {
    schema: Schema,
    chunk: Chunk,
    offset_index: Option<(OffsetIndex, u64)>,
}

fn open_parkay(file: &[u8]) -> Option<OpenedParkay> {
    let limits = Limits::new();
    let Opened::File { metadata, schema } = open(file, file.len() as u64, &limits, None).ok()?
    else {
        return None;
    };
    let schema = schema?;
    let request = Request::new(Columns::All, 0..1)
        .with_location()
        .with_data_page_encodings()
        .with_page_index_locations();
    let mut facts = ChunkFacts::new();
    metadata.extract(&request, &mut facts).ok()?;
    let slot = ChunkSlot {
        row_group: 0,
        column: 0,
    };
    let chunk = Chunk::new(schema.column(0)?, facts.location(slot)?).ok()?;

    let offset_index = facts
        .page_index_locations(slot)
        .and_then(PageIndexLocations::offset_index)
        .and_then(|range| {
            let rg_rows = metadata.row_group_row_count(0)?;
            let start = usize::try_from(range.offset()).ok()?;
            let end = usize::try_from(range.end()).ok()?;
            let mut idx = OffsetIndex::new();
            idx.decode(&file[start..end], rg_rows, &limits).ok()?;
            Some((idx, rg_rows))
        });

    Some(OpenedParkay {
        schema,
        chunk,
        offset_index,
    })
}

fn poison_skipped_pages(
    file: &[u8],
    offset_index: &OffsetIndex,
    rg_rows: u64,
    selection: RowSelection<'_>,
) -> Vec<u8> {
    let mut poisoned = file.to_vec();
    let bit_offset = selection.bit_offset() as usize;
    let bytes = selection.bytes();
    let sel_rows = u64::from(selection.row_count());

    for page_idx in 0..offset_index.page_count() {
        let Some(range) = offset_index.page_row_range(page_idx, rg_rows) else {
            continue;
        };
        if range.end > sel_rows {
            continue;
        }
        let start_row = usize::try_from(range.start).unwrap();
        let end_row = usize::try_from(range.end).unwrap();
        let all_zero = (start_row..end_row).all(|r| !bit_at(bytes, bit_offset + r));
        if all_zero {
            let loc = offset_index.locations()[page_idx as usize];
            let start = usize::try_from(loc.offset()).unwrap();
            let end = start + loc.compressed_size() as usize;
            poisoned[start..end].fill(0xFF);
        }
    }
    poisoned
}

// ---------------------------------------------------------------------------
// Selection mask generation (with unaligned bit_offset + sentinel guards)
// ---------------------------------------------------------------------------

struct PaddedMask {
    bytes: Vec<u8>,
    bit_offset: u32,
    row_count: u32,
}

impl PaddedMask {
    fn as_selection(&self) -> RowSelection<'_> {
        let full = RowSelection::new(&self.bytes, self.bit_offset + self.row_count).unwrap();
        full.slice(self.bit_offset, self.row_count).unwrap()
    }
}

fn generate_padded_mask(u: &mut Unstructured<'_>, row_count: u32) -> PaddedMask {
    let bit_offset = u32::from(u.arbitrary::<u8>().unwrap_or(0) % 16);
    let total_bits = bit_offset as usize + row_count as usize + 13;
    let total_bytes = total_bits.div_ceil(8);
    // Fill with non-trivial sentinel pattern so untouched-bit checks catch any corruption.
    let mut bytes = vec![0xA5_u8; total_bytes];

    let mode = u.arbitrary::<u8>().unwrap_or(0) % 6;
    for r in 0..row_count as usize {
        let keep = match mode {
            0 => false,                                // all zeros (SkipAll)
            1 => true,                                 // all ones (ReadAll)
            2 => (r % 2 == 0) || (r % 7 == 1),         // fragmented dense (DecodeThenCompact)
            3 => (r % 37 == 3) || (5..9).contains(&r), // sparse runs (SkipRuns)
            4 => {
                // Mix strategies across ~24-row pages: skip page 0, read all page 1, etc.
                let page_approx = r / 24;
                match page_approx % 4 {
                    0 => false,
                    1 => true,
                    2 => r % 2 == 0,
                    _ => r % 11 == 2,
                }
            }
            _ => (u.arbitrary::<u8>().unwrap_or(0) & 1) != 0, // random bits
        };
        set_bit(&mut bytes, bit_offset as usize + r, keep);
    }

    PaddedMask {
        bytes,
        bit_offset,
        row_count,
    }
}

// ---------------------------------------------------------------------------
// Ancestor descriptor & read result structures
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct AncestorMeta {
    is_offsets: bool,
}

struct ReadBuffers {
    values: Vec<u8>,
    offsets: Vec<u8>,
    validity: Option<Vec<u8>>,
    anc_bufs: Vec<Vec<u8>>,
}

#[derive(Debug, PartialEq, Eq)]
struct AncestorResult {
    is_offsets: bool,
    slot_count: u32,
    null_count: u32,
    validity: Vec<u8>,
    offsets: Vec<i32>,
}

#[derive(Debug)]
struct ReadResult {
    layout: ValuesLayout,
    row_count: u32,
    slot_count: u32,
    null_count: u32,
    values: Vec<u8>,
    offsets: Vec<i32>,
    validity: Option<Vec<u8>>,
    ancestors: Vec<AncestorResult>,
}

fn collect_ancestors(schema: &Schema) -> Vec<(Node<'_>, AncestorMeta)> {
    let leaf = schema.column(0).expect("single leaf column");
    let mut path = Vec::new();
    let mut cur = leaf.parent();
    while let Some(node) = cur {
        if node.parent().is_none() {
            break; // skip root
        }
        path.push(node);
        cur = node.parent();
    }
    path.reverse();

    let mut out = Vec::new();
    for node in path {
        match node.repetition() {
            Some(Repetition::Repeated) => {
                out.push((node, AncestorMeta { is_offsets: true }));
            }
            Some(Repetition::Optional) => {
                out.push((node, AncestorMeta { is_offsets: false }));
            }
            Some(Repetition::Required) | None => {}
        }
    }
    out
}

fn alloc_output_buffers(
    chunk: &Chunk,
    max_slots: usize,
    anc_metas: &[AncestorMeta],
    max_rows: usize,
) -> ReadBuffers {
    let values = match chunk.values_layout(ReadOptions::new()) {
        ValuesLayout::Fixed { value_size } => vec![0xCD_u8; max_slots * value_size as usize],
        ValuesLayout::Bitmap => vec![0xCD_u8; max_slots.div_ceil(8)],
        ValuesLayout::Variable => vec![0xCD_u8; (max_slots * MAX_VAR_LEN).max(64)],
        _ => panic!("unknown layout"),
    };
    let offsets = if matches!(
        chunk.values_layout(ReadOptions::new()),
        ValuesLayout::Variable
    ) {
        vec![0xCD_u8; (max_slots + 1) * 4]
    } else {
        Vec::new()
    };
    let validity = (chunk.definition_level_max() > 0).then(|| vec![0xCD_u8; max_slots.div_ceil(8)]);
    let anc_bufs = anc_metas
        .iter()
        .map(|meta| {
            if meta.is_offsets {
                vec![0xCD_u8; (max_rows + 1) * 4]
            } else {
                vec![0xCD_u8; max_rows.div_ceil(8)]
            }
        })
        .collect();
    ReadBuffers {
        values,
        offsets,
        validity,
        anc_bufs,
    }
}

fn build_read_result(
    chunk: &Chunk,
    state: OutputState,
    mut bufs: ReadBuffers,
    anc_metas: &[AncestorMeta],
    anc_states: &[AncestorState],
) -> ReadResult {
    let layout = chunk.values_layout(ReadOptions::new());
    let slot_count = state.slot_count();
    let used_values = usize::try_from(state.values_size()).unwrap();
    bufs.values.truncate(used_values);

    let offsets = if matches!(layout, ValuesLayout::Variable) {
        if slot_count == 0 && bufs.offsets.len() < 4 {
            vec![0_i32]
        } else {
            decode_i32_offsets(&bufs.offsets, slot_count)
        }
    } else {
        Vec::new()
    };

    let validity = bufs.validity.map(|mut v| {
        v.truncate((slot_count as usize).div_ceil(8));
        // Clear any trailing unused bits in the final byte for clean comparison.
        let rem = (slot_count as usize) & 7;
        if rem != 0
            && let Some(last) = v.last_mut()
        {
            *last &= (1_u8 << rem) - 1;
        }
        v
    });

    let ancestors = anc_metas
        .iter()
        .zip(bufs.anc_bufs)
        .zip(anc_states)
        .map(|((meta, mut buf), st)| {
            if meta.is_offsets {
                let offs = if st.slot_count() == 0 && buf.len() < 4 {
                    vec![0_i32]
                } else {
                    decode_i32_offsets(&buf, st.slot_count())
                };
                AncestorResult {
                    is_offsets: true,
                    slot_count: st.slot_count(),
                    null_count: st.null_count(),
                    validity: Vec::new(),
                    offsets: offs,
                }
            } else {
                buf.truncate((st.slot_count() as usize).div_ceil(8));
                let rem = (st.slot_count() as usize) & 7;
                if rem != 0
                    && let Some(last) = buf.last_mut()
                {
                    *last &= (1_u8 << rem) - 1;
                }
                AncestorResult {
                    is_offsets: false,
                    slot_count: st.slot_count(),
                    null_count: st.null_count(),
                    validity: buf,
                    offsets: Vec::new(),
                }
            }
        })
        .collect();

    ReadResult {
        layout,
        row_count: state.row_count(),
        slot_count,
        null_count: state.null_count(),
        values: bufs.values,
        offsets,
        validity,
        ancestors,
    }
}

fn read_unfiltered(file: &[u8], schema: &Schema, chunk: &Chunk, row_count: u32) -> ReadResult {
    let anc_nodes = collect_ancestors(schema);
    let anc_metas: Vec<AncestorMeta> = anc_nodes.iter().map(|&(_, m)| m).collect();
    let max_slots = if chunk.repetition_level_max() > 0 {
        row_count as usize * MAX_LIST_LEN + 8
    } else {
        row_count as usize
    };
    let mut bufs = alloc_output_buffers(chunk, max_slots, &anc_metas, row_count as usize);

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(chunk, &Limits::new(), ReadOptions::new());

    let (state, anc_states) = {
        let mut anc_outputs: Vec<AncestorOutput<'_>> = anc_nodes
            .iter()
            .zip(bufs.anc_bufs.iter_mut())
            .map(|(&(node, meta), buf)| {
                if meta.is_offsets {
                    AncestorOutput::offsets(node, buf).unwrap()
                } else {
                    AncestorOutput::validity(node, buf)
                }
            })
            .collect();
        let mut output = ColumnOutput::new(&mut bufs.values);
        if !bufs.offsets.is_empty() {
            output = output.with_offsets(&mut bufs.offsets);
        }
        if let Some(ref mut v) = bufs.validity {
            output = output.with_validity(v);
        }
        let mut output = output.with_ancestors(&mut anc_outputs);

        if row_count > 0 {
            let progress = reader
                .read(
                    ChunkBytes::new(file, 0),
                    &mut codecs,
                    &mut output,
                    row_count,
                )
                .expect("unfiltered read on valid arrow-rs chunk must succeed");
            assert_eq!(progress.row_count(), row_count);
            assert!(matches!(
                progress.stopped(),
                Stopped::Done | Stopped::ChunkEnd
            ));
        }

        let anc_states: Vec<AncestorState> = output
            .ancestors()
            .iter()
            .map(AncestorOutput::state)
            .collect();
        (output.state(), anc_states)
    };

    build_read_result(chunk, state, bufs, &anc_metas, &anc_states)
}

fn read_selected_driver(
    file: &[u8],
    schema: &Schema,
    chunk: &Chunk,
    selection: RowSelection<'_>,
    split_at: Option<u32>,
    indexed: Option<(&OffsetIndex, u64)>,
) -> ReadResult {
    let anc_nodes = collect_ancestors(schema);
    let anc_metas: Vec<AncestorMeta> = anc_nodes.iter().map(|&(_, m)| m).collect();
    let selected_rows = selection.selected_count() as usize;
    let max_slots = if chunk.repetition_level_max() > 0 {
        selected_rows * MAX_LIST_LEN + 8
    } else {
        selected_rows
    };
    let mut bufs = alloc_output_buffers(chunk, max_slots, &anc_metas, selected_rows);

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(chunk, &Limits::new(), ReadOptions::new());

    let slices: Vec<RowSelection<'_>> = match split_at {
        Some(mid) if mid > 0 && mid < selection.row_count() => vec![
            selection.slice(0, mid).unwrap(),
            selection.slice(mid, selection.row_count() - mid).unwrap(),
        ],
        _ => vec![selection],
    };

    let (state, anc_states) = {
        let mut anc_outputs: Vec<AncestorOutput<'_>> = anc_nodes
            .iter()
            .zip(bufs.anc_bufs.iter_mut())
            .map(|(&(node, meta), buf)| {
                if meta.is_offsets {
                    AncestorOutput::offsets(node, buf).unwrap()
                } else {
                    AncestorOutput::validity(node, buf)
                }
            })
            .collect();
        let mut output = ColumnOutput::new(&mut bufs.values);
        if !bufs.offsets.is_empty() {
            output = output.with_offsets(&mut bufs.offsets);
        }
        if let Some(ref mut v) = bufs.validity {
            output = output.with_validity(v);
        }
        let mut output = output.with_ancestors(&mut anc_outputs);

        for sel in slices {
            let progress = match indexed {
                Some((oi, rg_rows)) => reader
                    .read_selected_indexed(
                        ChunkBytes::new(file, 0),
                        &mut codecs,
                        oi,
                        rg_rows,
                        sel,
                        &mut output,
                    )
                    .expect("read_selected_indexed must succeed"),
                None => reader
                    .read_selected(ChunkBytes::new(file, 0), &mut codecs, sel, &mut output)
                    .expect("read_selected must succeed"),
            };
            assert_eq!(progress.rows_consumed(), sel.row_count());
            assert_eq!(progress.rows_written(), sel.selected_count());
            assert!(matches!(progress.stopped(), None | Some(Stopped::ChunkEnd)));
        }

        let anc_states: Vec<AncestorState> = output
            .ancestors()
            .iter()
            .map(AncestorOutput::state)
            .collect();
        (output.state(), anc_states)
    };

    build_read_result(chunk, state, bufs, &anc_metas, &anc_states)
}

#[expect(
    clippy::too_many_lines,
    reason = "in-memory oracle handles flat, struct, and repeated list layouts together"
)]
fn filter_in_memory(
    raw: &ReadResult,
    selection: RowSelection<'_>,
    is_repeated: bool,
) -> ReadResult {
    let row_count = selection.row_count() as usize;
    let bit_offset = selection.bit_offset() as usize;
    let sel_bytes = selection.bytes();

    // Map selected top-level rows to selected leaf slots (1-to-1 for flat/struct,
    // via list offsets for List<Int32>).
    let mut selected_rows_vec = Vec::new();
    for r in 0..row_count {
        if bit_at(sel_bytes, bit_offset + r) {
            selected_rows_vec.push(r);
        }
    }

    let mut out_ancestors = Vec::with_capacity(raw.ancestors.len());
    let selected_slots: Vec<usize> = if is_repeated {
        // List<Int32> has depth-0 validity (optional group items) and depth-0 offsets
        // (repeated group list).
        let mut leaf_slots = Vec::new();
        for anc in &raw.ancestors {
            if anc.is_offsets {
                let mut new_offs = Vec::with_capacity(selected_rows_vec.len() + 1);
                new_offs.push(0_i32);
                for &r in &selected_rows_vec {
                    let s = usize::try_from(anc.offsets[r]).unwrap();
                    let e = usize::try_from(anc.offsets[r + 1]).unwrap();
                    leaf_slots.extend(s..e);
                    new_offs.push(i32::try_from(leaf_slots.len()).unwrap());
                }
                out_ancestors.push(AncestorResult {
                    is_offsets: true,
                    slot_count: u32::try_from(selected_rows_vec.len()).unwrap(),
                    null_count: 0,
                    validity: Vec::new(),
                    offsets: new_offs,
                });
            } else {
                let mut new_val = vec![0_u8; selected_rows_vec.len().div_ceil(8)];
                let mut nulls = 0_u32;
                for (out_i, &r) in selected_rows_vec.iter().enumerate() {
                    let v = bit_at(&anc.validity, r);
                    set_bit(&mut new_val, out_i, v);
                    if !v {
                        nulls += 1;
                    }
                }
                out_ancestors.push(AncestorResult {
                    is_offsets: false,
                    slot_count: u32::try_from(selected_rows_vec.len()).unwrap(),
                    null_count: nulls,
                    validity: new_val,
                    offsets: Vec::new(),
                });
            }
        }
        leaf_slots
    } else {
        for anc in &raw.ancestors {
            let mut new_val = vec![0_u8; selected_rows_vec.len().div_ceil(8)];
            let mut nulls = 0_u32;
            for (out_i, &r) in selected_rows_vec.iter().enumerate() {
                let v = bit_at(&anc.validity, r);
                set_bit(&mut new_val, out_i, v);
                if !v {
                    nulls += 1;
                }
            }
            out_ancestors.push(AncestorResult {
                is_offsets: false,
                slot_count: u32::try_from(selected_rows_vec.len()).unwrap(),
                null_count: nulls,
                validity: new_val,
                offsets: Vec::new(),
            });
        }
        selected_rows_vec.clone()
    };

    let out_slot_count = selected_slots.len();
    let mut null_count = 0_u32;
    let validity = raw.validity.as_ref().map(|raw_v| {
        let mut new_v = vec![0_u8; out_slot_count.div_ceil(8)];
        for (out_i, &s) in selected_slots.iter().enumerate() {
            let v = bit_at(raw_v, s);
            set_bit(&mut new_v, out_i, v);
            if !v {
                null_count += 1;
            }
        }
        new_v
    });

    let (values, offsets) = match raw.layout {
        ValuesLayout::Fixed { value_size } => {
            let w = value_size as usize;
            let mut out_v = Vec::with_capacity(out_slot_count * w);
            for &s in &selected_slots {
                out_v.extend_from_slice(&raw.values[s * w..(s + 1) * w]);
            }
            (out_v, Vec::new())
        }
        ValuesLayout::Bitmap => {
            let mut out_v = vec![0_u8; out_slot_count.div_ceil(8)];
            for (out_i, &s) in selected_slots.iter().enumerate() {
                set_bit(&mut out_v, out_i, bit_at(&raw.values, s));
            }
            (out_v, Vec::new())
        }
        ValuesLayout::Variable => {
            let mut out_v = Vec::new();
            let mut out_o = Vec::with_capacity(out_slot_count + 1);
            out_o.push(0_i32);
            for &s in &selected_slots {
                let is_valid = raw.validity.as_ref().is_none_or(|v| bit_at(v, s));
                if is_valid {
                    let start = usize::try_from(raw.offsets[s]).unwrap();
                    let end = usize::try_from(raw.offsets[s + 1]).unwrap();
                    out_v.extend_from_slice(&raw.values[start..end]);
                }
                out_o.push(i32::try_from(out_v.len()).unwrap());
            }
            (out_v, out_o)
        }
        _ => panic!("unknown layout"),
    };

    ReadResult {
        layout: raw.layout,
        row_count: u32::try_from(selected_rows_vec.len()).unwrap(),
        slot_count: u32::try_from(out_slot_count).unwrap(),
        null_count,
        values,
        offsets,
        validity,
        ancestors: out_ancestors,
    }
}

fn assert_read_results_equal(expected: &ReadResult, actual: &ReadResult, context: &str) {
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
            assert_eq!(actual.values.len(), expected.values.len(), "{context}: len");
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
                "{context}: bool len"
            );
            for s in 0..expected.slot_count as usize {
                let valid = expected.validity.as_ref().is_none_or(|v| bit_at(v, s));
                if valid {
                    assert_eq!(
                        bit_at(&actual.values, s),
                        bit_at(&expected.values, s),
                        "{context}: bool at slot {s}"
                    );
                }
            }
        }
        ValuesLayout::Variable => {
            assert_eq!(actual.offsets, expected.offsets, "{context}: offsets");
            assert_eq!(actual.values, expected.values, "{context}: var values");
        }
        _ => panic!("unknown layout"),
    }
}

// ---------------------------------------------------------------------------
// Predicate generation & row-by-row reference evaluator
// ---------------------------------------------------------------------------

enum OwnedLiteral {
    Boolean(bool),
    Int32(i32),
    Int64(i64),
    Float(f32),
    Double(f64),
    ByteArray(Vec<u8>),
    FixedLenByteArray(Vec<u8>),
}

impl OwnedLiteral {
    fn as_value(&self) -> Value<'_> {
        match self {
            Self::Boolean(v) => Value::Boolean(*v),
            Self::Int32(v) => Value::Int32(*v),
            Self::Int64(v) => Value::Int64(*v),
            Self::Float(v) => Value::Float(*v),
            Self::Double(v) => Value::Double(*v),
            Self::ByteArray(v) => Value::ByteArray(v.as_slice()),
            Self::FixedLenByteArray(v) => Value::FixedLenByteArray(v.as_slice()),
        }
    }
}

enum OwnedPredicate {
    Eq(OwnedLiteral),
    NotEq(OwnedLiteral),
    Lt(OwnedLiteral),
    LtEq(OwnedLiteral),
    Gt(OwnedLiteral),
    GtEq(OwnedLiteral),
    Between {
        low: OwnedLiteral,
        high: OwnedLiteral,
    },
    In(Vec<OwnedLiteral>),
    IsNull,
    IsNotNull,
}

fn gen_literal(u: &mut Unstructured<'_>, kind: ColKind, raw: &ReadResult) -> OwnedLiteral {
    // 50% of the time, sample a real value from `raw` so predicates match non-trivially.
    let pick_existing = raw.slot_count > 0 && (u.arbitrary::<u8>().unwrap_or(0) & 1) != 0;
    if pick_existing {
        let idx = usize::from(u.arbitrary::<u8>().unwrap_or(0)) % raw.slot_count as usize;
        let is_valid = raw.validity.as_ref().is_none_or(|v| bit_at(v, idx));
        if is_valid {
            match kind {
                ColKind::Int32 => {
                    let v =
                        i32::from_le_bytes(raw.values[idx * 4..(idx + 1) * 4].try_into().unwrap());
                    return OwnedLiteral::Int32(v);
                }
                ColKind::Int64 => {
                    let v =
                        i64::from_le_bytes(raw.values[idx * 8..(idx + 1) * 8].try_into().unwrap());
                    return OwnedLiteral::Int64(v);
                }
                ColKind::Float => {
                    let v =
                        f32::from_le_bytes(raw.values[idx * 4..(idx + 1) * 4].try_into().unwrap());
                    return OwnedLiteral::Float(v);
                }
                ColKind::Double => {
                    let v =
                        f64::from_le_bytes(raw.values[idx * 8..(idx + 1) * 8].try_into().unwrap());
                    return OwnedLiteral::Double(v);
                }
                ColKind::Boolean => return OwnedLiteral::Boolean(bit_at(&raw.values, idx)),
                ColKind::ByteArray => {
                    let s = usize::try_from(raw.offsets[idx]).unwrap();
                    let e = usize::try_from(raw.offsets[idx + 1]).unwrap();
                    return OwnedLiteral::ByteArray(raw.values[s..e].to_vec());
                }
                ColKind::FixedLen(w) => {
                    let w = usize::from(w);
                    return OwnedLiteral::FixedLenByteArray(
                        raw.values[idx * w..(idx + 1) * w].to_vec(),
                    );
                }
            }
        }
    }

    match kind {
        ColKind::Int32 => OwnedLiteral::Int32(gen_i32(u, false)),
        ColKind::Int64 => OwnedLiteral::Int64(gen_i64(u, false)),
        ColKind::Float => OwnedLiteral::Float(gen_f32(u, false)),
        ColKind::Double => OwnedLiteral::Double(gen_f64(u, false)),
        ColKind::Boolean => OwnedLiteral::Boolean((u.arbitrary::<u8>().unwrap_or(0) & 1) != 0),
        ColKind::ByteArray => OwnedLiteral::ByteArray(gen_bytes(u, false)),
        ColKind::FixedLen(w) => OwnedLiteral::FixedLenByteArray(gen_flba(u, w, false)),
    }
}

fn gen_predicate(u: &mut Unstructured<'_>, kind: ColKind, raw: &ReadResult) -> OwnedPredicate {
    match u.arbitrary::<u8>().unwrap_or(0) % 10 {
        0 => OwnedPredicate::Eq(gen_literal(u, kind, raw)),
        1 => OwnedPredicate::NotEq(gen_literal(u, kind, raw)),
        2 => OwnedPredicate::Lt(gen_literal(u, kind, raw)),
        3 => OwnedPredicate::LtEq(gen_literal(u, kind, raw)),
        4 => OwnedPredicate::Gt(gen_literal(u, kind, raw)),
        5 => OwnedPredicate::GtEq(gen_literal(u, kind, raw)),
        6 => OwnedPredicate::Between {
            low: gen_literal(u, kind, raw),
            high: gen_literal(u, kind, raw),
        },
        7 => {
            let n = usize::from(u.arbitrary::<u8>().unwrap_or(0)) % (MAX_IN_LEN + 1);
            let lits = (0..n).map(|_| gen_literal(u, kind, raw)).collect();
            OwnedPredicate::In(lits)
        }
        8 => OwnedPredicate::IsNull,
        _ => OwnedPredicate::IsNotNull,
    }
}

fn eval_ord<'a, T: Copy + PartialOrd>(
    val: T,
    pred: &Predicate<'a>,
    extract: impl Fn(&Value<'a>) -> T,
) -> bool {
    match pred {
        Predicate::Eq(lit) => val == extract(lit),
        Predicate::NotEq(lit) => val != extract(lit),
        Predicate::Lt(lit) => val < extract(lit),
        Predicate::LtEq(lit) => val <= extract(lit),
        Predicate::Gt(lit) => val > extract(lit),
        Predicate::GtEq(lit) => val >= extract(lit),
        Predicate::Between { low, high } => val >= extract(low) && val <= extract(high),
        Predicate::In(lits) => lits.iter().any(|lit| val == extract(lit)),
        Predicate::IsNull => false,
        Predicate::IsNotNull => true,
        _ => unreachable!(),
    }
}

fn eval_row_predicate(raw: &ReadResult, kind: ColKind, row: usize, pred: &Predicate<'_>) -> bool {
    let valid = raw.validity.as_ref().is_none_or(|v| bit_at(v, row));
    if !valid {
        return matches!(pred, Predicate::IsNull);
    }
    match pred {
        Predicate::IsNull => return false,
        Predicate::IsNotNull => return true,
        _ => {}
    }

    match kind {
        ColKind::Int32 => {
            let v = i32::from_le_bytes(raw.values[row * 4..(row + 1) * 4].try_into().unwrap());
            eval_ord(v, pred, |lit| match *lit {
                Value::Int32(x) => x,
                _ => unreachable!(),
            })
        }
        ColKind::Int64 => {
            let v = i64::from_le_bytes(raw.values[row * 8..(row + 1) * 8].try_into().unwrap());
            eval_ord(v, pred, |lit| match *lit {
                Value::Int64(x) => x,
                _ => unreachable!(),
            })
        }
        ColKind::Float => {
            let v = f32::from_le_bytes(raw.values[row * 4..(row + 1) * 4].try_into().unwrap());
            eval_ord(v, pred, |lit| match *lit {
                Value::Float(x) => x,
                _ => unreachable!(),
            })
        }
        ColKind::Double => {
            let v = f64::from_le_bytes(raw.values[row * 8..(row + 1) * 8].try_into().unwrap());
            eval_ord(v, pred, |lit| match *lit {
                Value::Double(x) => x,
                _ => unreachable!(),
            })
        }
        ColKind::Boolean => {
            let v = bit_at(&raw.values, row);
            eval_ord(v, pred, |lit| match *lit {
                Value::Boolean(x) => x,
                _ => unreachable!(),
            })
        }
        ColKind::ByteArray => {
            let s = usize::try_from(raw.offsets[row]).unwrap();
            let e = usize::try_from(raw.offsets[row + 1]).unwrap();
            let v = &raw.values[s..e];
            eval_ord(v, pred, |lit| match *lit {
                Value::ByteArray(x) => x,
                _ => unreachable!(),
            })
        }
        ColKind::FixedLen(w) => {
            let w = usize::from(w);
            let v = &raw.values[row * w..(row + 1) * w];
            eval_ord(v, pred, |lit| match *lit {
                Value::FixedLenByteArray(x) => x,
                _ => unreachable!(),
            })
        }
    }
}

fn check_filter_oracle(
    file: &[u8],
    chunk: &Chunk,
    kind: ColKind,
    raw: &ReadResult,
    mask: &PaddedMask,
    pred: &Predicate<'_>,
    indexed: Option<(&OffsetIndex, u64)>,
) {
    let bit_offset = mask.bit_offset as usize;
    let row_count = mask.row_count as usize;

    // Build expected full backing buffer (preserving every bit outside
    // `[bit_offset, bit_offset + row_count)`).
    let mut expected_buf = mask.bytes.clone();
    let mut expected_matched = 0_u32;
    for r in 0..row_count {
        let initial = bit_at(&mask.bytes, bit_offset + r);
        let keep = initial && eval_row_predicate(raw, kind, r, pred);
        set_bit(&mut expected_buf, bit_offset + r, keep);
        if keep {
            expected_matched += 1;
        }
    }

    // 1. `ColumnReader::filter`
    {
        let mut actual_buf = mask.bytes.clone();
        let mut full = RowSelectionMut::new(&mut actual_buf, mask.bit_offset + mask.row_count)
            .expect("padded buffer fits");
        let mut sel = full.slice_mut(mask.bit_offset, mask.row_count).unwrap();

        let mut reader = ColumnReader::new();
        let mut codecs = Codecs::new();
        reader.begin(chunk, &Limits::new(), ReadOptions::new());
        let progress = reader
            .filter(ChunkBytes::new(file, 0), &mut codecs, pred, &mut sel)
            .expect("filter must succeed");
        assert_eq!(progress.rows_consumed(), mask.row_count);
        assert_eq!(progress.rows_matched(), expected_matched);
        assert_eq!(sel.selected_count(), expected_matched);
        assert!(matches!(progress.stopped(), None | Some(Stopped::ChunkEnd)));
        assert_eq!(
            actual_buf, expected_buf,
            "filter bitmask mismatch (including untouched guard bits)"
        );
    }

    // 2. `ColumnReader::filter_indexed` with skipped pages poisoned.
    if let Some((oi, rg_rows)) = indexed {
        let poisoned = poison_skipped_pages(file, oi, rg_rows, mask.as_selection());
        let mut actual_buf = mask.bytes.clone();
        let mut full = RowSelectionMut::new(&mut actual_buf, mask.bit_offset + mask.row_count)
            .expect("padded buffer fits");
        let mut sel = full.slice_mut(mask.bit_offset, mask.row_count).unwrap();

        let mut reader = ColumnReader::new();
        let mut codecs = Codecs::new();
        reader.begin(chunk, &Limits::new(), ReadOptions::new());
        let progress = reader
            .filter_indexed(
                ChunkBytes::new(&poisoned, 0),
                &mut codecs,
                oi,
                rg_rows,
                pred,
                &mut sel,
            )
            .expect("filter_indexed must succeed on poisoned skipped pages");
        assert_eq!(progress.rows_consumed(), mask.row_count);
        assert_eq!(progress.rows_matched(), expected_matched);
        assert_eq!(sel.selected_count(), expected_matched);
        assert!(matches!(progress.stopped(), None | Some(Stopped::ChunkEnd)));
        assert_eq!(
            actual_buf, expected_buf,
            "filter_indexed bitmask mismatch (including untouched guard bits)"
        );
    }
}

fuzz_target!(|data: &[u8]| {
    let mut u = Unstructured::new(data);

    let kind = choose_col_kind(&mut u);
    let nesting = choose_nesting(&mut u, kind);
    let version = if (u.arbitrary::<u8>().unwrap_or(0) & 1) == 0 {
        WriterVersion::PARQUET_1_0
    } else {
        WriterVersion::PARQUET_2_0
    };
    let compression = if (u.arbitrary::<u8>().unwrap_or(0) & 1) == 0 {
        Compression::UNCOMPRESSED
    } else {
        Compression::LZ4_RAW
    };
    let encoding = choose_encoding(&mut u, kind, version);
    let page_row_limit = 12 + usize::from(u.arbitrary::<u8>().unwrap_or(0) % 37);
    let row_count = usize::from(u.arbitrary::<u8>().unwrap_or(0)) % (MAX_ROWS + 1);

    let props = build_writer_props(version, compression, encoding, page_row_limit);
    let Some(file) = generate_parquet_file(&mut u, kind, nesting, encoding, props, row_count)
    else {
        return;
    };

    let Some(OpenedParkay {
        schema,
        chunk,
        offset_index,
    }) = open_parkay(&file)
    else {
        return;
    };
    let row_count_u32 = u32::try_from(row_count).unwrap();
    let is_repeated = matches!(nesting, Nesting::RepeatedListInt32);

    // Unfiltered baseline read.
    let raw = read_unfiltered(&file, &schema, &chunk, row_count_u32);

    // Generate fuzzed selection mask with unaligned bit_offset + guard bits.
    let mask = generate_padded_mask(&mut u, row_count_u32);
    let selection = mask.as_selection();
    let split_at = if row_count_u32 > 1 {
        Some(1 + u32::from(u.arbitrary::<u8>().unwrap_or(0)) % (row_count_u32 - 1))
    } else {
        None
    };

    // Oracle 1: `read_selected` (direct + sliced) & `read_selected_indexed` (with
    // skipped pages poisoned).
    let expected_selected = filter_in_memory(&raw, selection, is_repeated);

    let actual_direct = read_selected_driver(&file, &schema, &chunk, selection, None, None);
    assert_read_results_equal(&expected_selected, &actual_direct, "read_selected direct");

    if split_at.is_some() {
        let actual_sliced = read_selected_driver(&file, &schema, &chunk, selection, split_at, None);
        assert_read_results_equal(&expected_selected, &actual_sliced, "read_selected sliced");
    }

    if let Some((ref oi, rg_rows)) = offset_index {
        let poisoned = poison_skipped_pages(&file, oi, rg_rows, selection);
        let actual_indexed = read_selected_driver(
            &poisoned,
            &schema,
            &chunk,
            selection,
            None,
            Some((oi, rg_rows)),
        );
        assert_read_results_equal(
            &expected_selected,
            &actual_indexed,
            "read_selected_indexed direct",
        );

        // Sliced `read_selected_indexed` uses the unpoisoned file because a slice ending
        // mid-page cannot skip that page (it only sees a prefix of the page's rows).
        if split_at.is_some() {
            let actual_indexed_sliced = read_selected_driver(
                &file,
                &schema,
                &chunk,
                selection,
                split_at,
                Some((oi, rg_rows)),
            );
            assert_read_results_equal(
                &expected_selected,
                &actual_indexed_sliced,
                "read_selected_indexed sliced",
            );
        }
    }

    // Oracle 2: `filter` & `filter_indexed` (non-repeated columns).
    if !is_repeated {
        let filter_mask = generate_padded_mask(&mut u, row_count_u32);
        let owned_pred = gen_predicate(&mut u, kind, &raw);
        let in_values: Vec<Value<'_>>;
        let pred = match &owned_pred {
            OwnedPredicate::Eq(l) => Predicate::Eq(l.as_value()),
            OwnedPredicate::NotEq(l) => Predicate::NotEq(l.as_value()),
            OwnedPredicate::Lt(l) => Predicate::Lt(l.as_value()),
            OwnedPredicate::LtEq(l) => Predicate::LtEq(l.as_value()),
            OwnedPredicate::Gt(l) => Predicate::Gt(l.as_value()),
            OwnedPredicate::GtEq(l) => Predicate::GtEq(l.as_value()),
            OwnedPredicate::Between { low, high } => Predicate::Between {
                low: low.as_value(),
                high: high.as_value(),
            },
            OwnedPredicate::In(lits) => {
                in_values = lits.iter().map(OwnedLiteral::as_value).collect();
                Predicate::In(&in_values)
            }
            OwnedPredicate::IsNull => Predicate::IsNull,
            OwnedPredicate::IsNotNull => Predicate::IsNotNull,
        };

        let indexed = offset_index.as_ref().map(|(oi, rg_rows)| (oi, *rg_rows));
        check_filter_oracle(&file, &chunk, kind, &raw, &filter_mask, &pred, indexed);
    }
});
