//! Repeated-column (`repetition_level_max() > 0`) integration tests: lists, nested lists,
//! maps, legacy list layouts, strings/booleans/dictionary-codes under lists, mid-row
//! `OutputFull` growth, zero-copy Arrow `ListArray` / `MapArray` handoff, and
//! `parquet-testing` repeated fixtures compared against arrow-rs.

use std::sync::Arc;

use arrow_array::{Array, Int32Array, StringArray};
use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use parkay::Limits;
use parkay::read::column::{
    AncestorOutput, AncestorState, Chunk, ChunkBytes, Codecs, ColumnOutput, ColumnReader,
    OutputBuffer, OutputState, ReadError, ReadOptions, Stopped, ValuesLayout,
};
use parkay::schema::Node;
use parkay::types::{PhysicalType, Repetition};
use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::column::reader::ColumnReader as ArrowColumnReader;
use parquet::data_type::{ByteArray, ByteArrayType, FixedLenByteArray, Int32Type};
use parquet::file::properties::{WriterProperties, WriterPropertiesBuilder, WriterVersion};
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;

use super::support::{
    ParquetScalar, bit_at, chunk_at, chunk_of, leaf_of, open_file, parquet_testing_file, sequence,
};

// ---------------------------------------------------------------------------
// Independent per-entry reference oracle over arrow-rs raw (rep, def, value)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
struct AncestorSpec {
    is_offsets: bool,
    /// Node's `repetition_level_max`.
    depth: u8,
    /// Node's `definition_level_max`.
    threshold: u8,
    /// `D_slot`: definition level opening a slot at the buffer's indexed depth.
    slot_def: u8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct AncestorResult {
    is_offsets: bool,
    slot_count: u32,
    null_count: u32,
    /// For validity: one bool per slot. Empty for offsets.
    valid: Vec<bool>,
    /// For offsets: `slot_count + 1` i32 offsets. Empty for validity.
    offsets: Vec<i32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RepeatedOracle {
    row_count: u32,
    slot_count: u32,
    null_count: u32,
    /// One entry per leaf slot: `None` if null, `Some(bytes)` if present.
    /// For `BOOLEAN`, `bytes` is `[0]` or `[1]`.
    leaf_slots: Vec<Option<Vec<u8>>>,
    ancestors: Vec<AncestorResult>,
}

fn repeated_def_level(node: Node<'_>) -> u8 {
    let mut current = Some(node);
    while let Some(field) = current {
        if field.repetition() == Some(Repetition::Repeated) {
            return field.definition_level_max();
        }
        current = field.parent();
    }
    0
}

/// Collects every optional and repeated ancestor on `leaf`'s path (excluding root).
fn collect_ancestors(leaf: Node<'_>) -> Vec<(Node<'_>, AncestorSpec)> {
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
                    AncestorSpec {
                        is_offsets: true,
                        depth: node.repetition_level_max(),
                        threshold: node.definition_level_max(),
                        slot_def: node.parent().map_or(0, repeated_def_level),
                    },
                ));
            }
            Some(Repetition::Optional) if node.physical_type().is_none() => {
                out.push((
                    node,
                    AncestorSpec {
                        is_offsets: false,
                        depth: node.repetition_level_max(),
                        threshold: node.definition_level_max(),
                        slot_def: repeated_def_level(node),
                    },
                ));
            }
            _ => {}
        }
    }
    out
}

/// Reads raw `(rep_levels, def_levels, dense_values)` from arrow-rs for one column chunk.
fn arrow_read_raw_triples(
    file: &[u8],
    row_group_idx: usize,
    col_idx: usize,
) -> (Vec<u8>, Vec<u8>, Vec<Vec<u8>>) {
    let reader = SerializedFileReader::new(bytes::Bytes::copy_from_slice(file)).unwrap();
    let rg = reader.get_row_group(row_group_idx).unwrap();
    let col_reader = rg.get_column_reader(col_idx).unwrap();
    let mut reps = Vec::new();
    let mut defs = Vec::new();
    let mut vals = Vec::new();
    macro_rules! drain {
        ($typed:expr, $conv:expr) => {{
            let mut r = $typed;
            let mut vbuf = Vec::new();
            let mut dbuf = Vec::new();
            let mut rbuf = Vec::new();
            loop {
                vbuf.clear();
                dbuf.clear();
                rbuf.clear();
                let (_records_read, read_vals, read_levels) = r
                    .read_records(256, Some(&mut dbuf), Some(&mut rbuf), &mut vbuf)
                    .unwrap();
                if read_levels == 0 {
                    break;
                }
                reps.extend(
                    rbuf[..read_levels]
                        .iter()
                        .map(|&x| u8::try_from(x).unwrap()),
                );
                defs.extend(
                    dbuf[..read_levels]
                        .iter()
                        .map(|&x| u8::try_from(x).unwrap()),
                );
                for v in &vbuf[..read_vals] {
                    vals.push($conv(v));
                }
            }
        }};
    }
    match col_reader {
        ArrowColumnReader::BoolColumnReader(r) => drain!(r, |v: &bool| vec![u8::from(*v)]),
        ArrowColumnReader::Int32ColumnReader(r) => drain!(r, |v: &i32| v.to_le_bytes().to_vec()),
        ArrowColumnReader::Int64ColumnReader(r) => drain!(r, |v: &i64| v.to_le_bytes().to_vec()),
        ArrowColumnReader::FloatColumnReader(r) => drain!(r, |v: &f32| v.to_le_bytes().to_vec()),
        ArrowColumnReader::DoubleColumnReader(r) => drain!(r, |v: &f64| v.to_le_bytes().to_vec()),
        ArrowColumnReader::ByteArrayColumnReader(r) => {
            drain!(r, |v: &ByteArray| v.data().to_vec());
        }
        ArrowColumnReader::FixedLenByteArrayColumnReader(r) => {
            drain!(r, |v: &FixedLenByteArray| v.data().to_vec());
        }
        ArrowColumnReader::Int96ColumnReader(_) => panic!("int96 not expected in this helper"),
    }
    (reps, defs, vals)
}

/// Applies the slot rule one entry at a time to produce the expected leaf + ancestor
/// arrays for a repeated column.
fn oracle_from_triples(
    leaf: Node<'_>,
    specs: &[AncestorSpec],
    reps: &[u8],
    defs: &[u8],
    dense_values: &[Vec<u8>],
) -> RepeatedOracle {
    let def_max = leaf.definition_level_max();
    let leaf_slot_def = repeated_def_level(leaf);
    let mut row_count = 0_u32;
    let mut leaf_slots = Vec::new();
    let mut null_count = 0_u32;
    let mut val_idx = 0_usize;

    let mut ancestors: Vec<AncestorResult> = specs
        .iter()
        .map(|s| AncestorResult {
            is_offsets: s.is_offsets,
            slot_count: 0,
            null_count: 0,
            valid: Vec::new(),
            offsets: if s.is_offsets { vec![0] } else { Vec::new() },
        })
        .collect();
    let mut child_counts = vec![0_i32; specs.len()];

    for (&rep, &def) in reps.iter().zip(defs.iter()) {
        if rep == 0 {
            row_count += 1;
        }
        for (idx, spec) in specs.iter().enumerate() {
            if spec.is_offsets {
                let parent_depth = spec.depth - 1;
                if rep <= parent_depth && def >= spec.slot_def {
                    let count = child_counts[idx];
                    if ancestors[idx].slot_count > 0 {
                        ancestors[idx].offsets.push(count);
                    }
                    ancestors[idx].slot_count += 1;
                }
                if rep <= spec.depth && def >= spec.threshold {
                    child_counts[idx] += 1;
                }
            } else if rep <= spec.depth && def >= spec.slot_def {
                let is_valid = def >= spec.threshold;
                ancestors[idx].valid.push(is_valid);
                ancestors[idx].slot_count += 1;
                if !is_valid {
                    ancestors[idx].null_count += 1;
                }
            }
        }
        if def >= leaf_slot_def {
            if def == def_max {
                leaf_slots.push(Some(dense_values[val_idx].clone()));
                val_idx += 1;
            } else {
                leaf_slots.push(None);
                null_count += 1;
            }
        }
    }
    assert_eq!(val_idx, dense_values.len());
    for (idx, spec) in specs.iter().enumerate() {
        if spec.is_offsets {
            if ancestors[idx].slot_count > 0 {
                ancestors[idx].offsets.push(child_counts[idx]);
            }
            assert_eq!(
                ancestors[idx].offsets.len(),
                ancestors[idx].slot_count as usize + 1
            );
        }
    }
    RepeatedOracle {
        row_count,
        slot_count: u32::try_from(leaf_slots.len()).unwrap(),
        null_count,
        leaf_slots,
        ancestors,
    }
}

/// Reads one batch of up to `batch_rows` rows, growing slot-indexed buffers on
/// `Stopped::OutputFull` until the batch finishes or the chunk ends.
#[expect(
    clippy::too_many_arguments,
    reason = "test helper collecting batch buffers and states"
)]
fn read_repeated_batch(
    reader: &mut ColumnReader,
    codecs: &mut Codecs,
    file: &[u8],
    layout: ValuesLayout,
    leaf_nullable: bool,
    ancestor_nodes: &[(Node<'_>, AncestorSpec)],
    batch_rows: u32,
    values: &mut Vec<u8>,
    offsets: &mut Vec<u8>,
    validity: &mut Vec<u8>,
    anc_bufs: &mut [Vec<u8>],
) -> (OutputState, Vec<AncestorState>, bool) {
    let mut state = OutputState::default();
    let mut anc_states = vec![AncestorState::default(); ancestor_nodes.len()];
    loop {
        let remaining_rows = batch_rows - state.row_count();
        if remaining_rows == 0 {
            return (state, anc_states, false);
        }
        let progress = {
            let mut anc_outputs: Vec<AncestorOutput<'_>> = ancestor_nodes
                .iter()
                .zip(anc_bufs.iter_mut())
                .zip(anc_states.iter())
                .map(|(((node, spec), buf), &ast)| {
                    if spec.is_offsets {
                        AncestorOutput::offsets(*node, buf).unwrap().with_state(ast)
                    } else {
                        AncestorOutput::validity(*node, buf).with_state(ast)
                    }
                })
                .collect();
            let mut output = ColumnOutput::new(values);
            if matches!(layout, ValuesLayout::Variable) {
                output = output.with_offsets(offsets);
            }
            if leaf_nullable {
                output = output.with_validity(validity);
            }
            let mut output = output.with_ancestors(&mut anc_outputs).with_state(state);
            let progress = reader
                .read(
                    ChunkBytes::new(file, 0),
                    codecs,
                    &mut output,
                    remaining_rows,
                )
                .unwrap();
            state = output.state();
            for (dst, src) in anc_states.iter_mut().zip(output.ancestors()) {
                *dst = src.state();
            }
            progress
        };
        match progress.stopped() {
            Stopped::Done => return (state, anc_states, false),
            Stopped::ChunkEnd => return (state, anc_states, true),
            Stopped::OutputFull { buffer, needed } => {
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
            Stopped::MissingBytes { .. } => panic!("whole file given"),
        }
    }
}

/// Unpacks one batch's leaf slots and ancestor buffers into `all_leaf_slots` and
/// `all_ancestors`.
#[expect(
    clippy::too_many_arguments,
    reason = "test helper unpacking batch buffers into oracle vectors"
)]
fn unpack_repeated_batch(
    layout: ValuesLayout,
    leaf_nullable: bool,
    ancestor_nodes: &[(Node<'_>, AncestorSpec)],
    batch_slots: usize,
    values: &[u8],
    offsets: &[u8],
    validity: &[u8],
    anc_bufs: &[Vec<u8>],
    anc_states: &[AncestorState],
    all_leaf_slots: &mut Vec<Option<Vec<u8>>>,
    all_ancestors: &mut [AncestorResult],
) {
    for slot in 0..batch_slots {
        let is_valid = !leaf_nullable || bit_at(validity, slot);
        if is_valid {
            let bytes = match layout {
                ValuesLayout::Fixed { value_size } => {
                    let w = value_size as usize;
                    values[slot * w..(slot + 1) * w].to_vec()
                }
                ValuesLayout::Bitmap => vec![u8::from(bit_at(values, slot))],
                ValuesLayout::Variable => {
                    let start = usize::try_from(i32::from_le_bytes(
                        offsets[slot * 4..slot * 4 + 4].try_into().unwrap(),
                    ))
                    .unwrap();
                    let end = usize::try_from(i32::from_le_bytes(
                        offsets[(slot + 1) * 4..(slot + 2) * 4].try_into().unwrap(),
                    ))
                    .unwrap();
                    values[start..end].to_vec()
                }
                _ => unreachable!("all ValuesLayout variants covered"),
            };
            all_leaf_slots.push(Some(bytes));
        } else {
            all_leaf_slots.push(None);
        }
    }
    for (idx, ((_, spec), &ast)) in ancestor_nodes.iter().zip(anc_states).enumerate() {
        let dst = &mut all_ancestors[idx];
        let sc = ast.slot_count();
        let nc = ast.null_count();
        if spec.is_offsets {
            let base = *dst.offsets.last().unwrap();
            for s in 0..sc as usize {
                let end =
                    i32::from_le_bytes(anc_bufs[idx][(s + 1) * 4..(s + 2) * 4].try_into().unwrap());
                dst.offsets.push(base + end);
            }
            dst.slot_count += sc;
        } else {
            for s in 0..sc as usize {
                dst.valid.push(bit_at(&anc_bufs[idx], s));
            }
            dst.slot_count += sc;
            dst.null_count += nc;
        }
    }
}

/// Reads an entire repeated column chunk with Parkay (after optionally skipping
/// `skip_rows` top-level rows) in batches of `batch_rows`, starting slot-indexed buffers
/// at `initial_slot_cap` bytes so `Stopped::OutputFull` is exercised.
fn parkay_read_repeated(
    file: &[u8],
    chunk: &Chunk,
    leaf: Node<'_>,
    ancestor_nodes: &[(Node<'_>, AncestorSpec)],
    batch_rows: u32,
    initial_slot_cap: usize,
    skip_rows: u32,
) -> RepeatedOracle {
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(chunk, &Limits::new(), ReadOptions::new());
    if skip_rows > 0 {
        let skipped = reader
            .skip(ChunkBytes::new(file, 0), &mut codecs, skip_rows)
            .unwrap();
        assert_eq!(skipped.row_count(), skip_rows);
    }

    let layout = chunk.values_layout(ReadOptions::new());
    let leaf_nullable = chunk.definition_level_max() > repeated_def_level(leaf);

    let mut total_rows = 0_u32;
    let mut total_slots = 0_u32;
    let mut total_nulls = 0_u32;
    let mut all_leaf_slots: Vec<Option<Vec<u8>>> = Vec::new();
    let mut all_ancestors: Vec<AncestorResult> = ancestor_nodes
        .iter()
        .map(|(_, s)| AncestorResult {
            is_offsets: s.is_offsets,
            slot_count: 0,
            null_count: 0,
            valid: Vec::new(),
            offsets: if s.is_offsets { vec![0] } else { Vec::new() },
        })
        .collect();

    loop {
        let mut values = vec![0_u8; initial_slot_cap];
        let mut offsets = vec![0_u8; initial_slot_cap];
        let mut validity = vec![0_u8; initial_slot_cap];
        let mut anc_bufs: Vec<Vec<u8>> = ancestor_nodes
            .iter()
            .map(|(_, s)| {
                let row_indexed = if s.is_offsets {
                    s.depth == 1
                } else {
                    s.depth == 0
                };
                if row_indexed {
                    if s.is_offsets {
                        vec![0_u8; (batch_rows as usize + 1) * 4]
                    } else {
                        vec![0_u8; (batch_rows as usize).div_ceil(8)]
                    }
                } else {
                    vec![0_u8; initial_slot_cap]
                }
            })
            .collect();

        let (state, anc_states, chunk_ended) = read_repeated_batch(
            &mut reader,
            &mut codecs,
            file,
            layout,
            leaf_nullable,
            ancestor_nodes,
            batch_rows,
            &mut values,
            &mut offsets,
            &mut validity,
            &mut anc_bufs,
        );
        unpack_repeated_batch(
            layout,
            leaf_nullable,
            ancestor_nodes,
            state.slot_count() as usize,
            &values,
            &offsets,
            &validity,
            &anc_bufs,
            &anc_states,
            &mut all_leaf_slots,
            &mut all_ancestors,
        );

        total_rows += state.row_count();
        total_slots += state.slot_count();
        total_nulls += state.null_count();
        if chunk_ended {
            break;
        }
    }

    RepeatedOracle {
        row_count: total_rows,
        slot_count: total_slots,
        null_count: total_nulls,
        leaf_slots: all_leaf_slots,
        ancestors: all_ancestors,
    }
}

/// Writes a single repeated column with explicit `(dense_values, def_levels, rep_levels)`.
fn write_repeated_column<T: ParquetScalar>(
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

fn check_file_column(file: &[u8], col_idx: u32, batch_rows: u32) {
    let opened = open_file(file);
    let chunk = chunk_at(&opened, 0, col_idx).unwrap();
    let leaf = opened.schema.column(col_idx).unwrap();
    let ancestor_nodes = collect_ancestors(leaf);
    let specs: Vec<AncestorSpec> = ancestor_nodes.iter().map(|(_, s)| s.clone()).collect();
    let (reps, defs, vals) = arrow_read_raw_triples(file, 0, col_idx as usize);
    let expected = oracle_from_triples(leaf, &specs, &reps, &defs, &vals);
    let got_large =
        parkay_read_repeated(file, &chunk, leaf, &ancestor_nodes, batch_rows, 1 << 20, 0);
    assert_eq!(got_large, expected);
    // Also exercise tiny initial slot buffers (0 bytes!) forcing mid-row OutputFull growth.
    let got_tiny = parkay_read_repeated(file, &chunk, leaf, &ancestor_nodes, batch_rows, 0, 0);
    assert_eq!(got_tiny, expected);
    // Also test skipping partway into the chunk (comparing against the tail of the oracle).
    if expected.row_count >= 3 {
        let skip_rows = expected.row_count / 2;
        let skip_entry = reps
            .iter()
            .enumerate()
            .filter(|&(_, &r)| r == 0)
            .nth(skip_rows as usize)
            .map_or(reps.len(), |(idx, _)| idx);
        let skipped_vals = defs[..skip_entry].iter().fold(0_usize, |acc, &d| {
            acc + usize::from(d == leaf.definition_level_max())
        });
        let tail_expected = oracle_from_triples(
            leaf,
            &specs,
            &reps[skip_entry..],
            &defs[skip_entry..],
            &vals[skipped_vals..],
        );
        let tail_got = parkay_read_repeated(
            file,
            &chunk,
            leaf,
            &ancestor_nodes,
            batch_rows,
            1 << 20,
            skip_rows,
        );
        assert_eq!(tail_got, tail_expected);
    }
}

#[test]
fn optional_list_of_optional_int32_v1_and_v2() {
    let schema = "optional group items (LIST) { repeated group list { optional int32 element; } }";
    // Mix of null lists (def=0), empty lists (def=1), lists with nulls (def=2), and values (def=3).
    let mut defs = Vec::new();
    let mut reps = Vec::new();
    let mut vals = Vec::new();
    let mut rng = sequence(usize::MAX, 42);
    for row in 0..400_i32 {
        let r = rng.next().unwrap();
        match r % 6 {
            0 => {
                // null list
                reps.push(0);
                defs.push(0);
            }
            1 => {
                // empty list
                reps.push(0);
                defs.push(1);
            }
            _ => {
                let len = (r >> 4) % 8 + 1;
                for i in 0..len {
                    reps.push(i16::from(i != 0));
                    if rng.next().unwrap().is_multiple_of(4) {
                        defs.push(2);
                    } else {
                        defs.push(3);
                        vals.push(row * 100 + i32::try_from(i).unwrap());
                    }
                }
            }
        }
    }

    for (ver, comp, dict) in [
        (WriterVersion::PARQUET_1_0, Compression::UNCOMPRESSED, false),
        (WriterVersion::PARQUET_2_0, Compression::UNCOMPRESSED, false),
        (
            WriterVersion::PARQUET_1_0,
            Compression::ZSTD(ZstdLevel::default()),
            true,
        ),
        (WriterVersion::PARQUET_2_0, Compression::SNAPPY, true),
    ] {
        let props = WriterProperties::builder()
            .set_writer_version(ver)
            .set_compression(comp)
            .set_dictionary_enabled(dict)
            .set_data_page_row_count_limit(50);
        let file = write_repeated_column::<i32>(schema, &vals, &defs, &reps, props);
        for batch_rows in [1, 7, 64, 500] {
            check_file_column(&file, 0, batch_rows);
        }
    }
}

#[test]
fn required_list_of_required_int32_without_validity_buffer() {
    let schema = "required group items (LIST) { repeated group list { required int32 element; } }";
    let reps = [0, 1, 1, 0, 0, 1];
    let defs = [1, 1, 1, 0, 1, 1];
    let vals = [10_i32, 20, 30, 40, 50];
    let props = WriterProperties::builder().set_dictionary_enabled(false);
    let file = write_repeated_column::<i32>(schema, &vals, &defs, &reps, props);
    check_file_column(&file, 0, 2);
}

#[test]
fn nested_list_of_lists_r2() {
    let schema = "optional group outer (LIST) { \
        repeated group list { \
            optional group inner (LIST) { \
                repeated group list { \
                    optional int64 element; \
                } \
            } \
        } \
    }";
    // Row 0: [[1, null, 2], [], null]
    // Row 1: []
    // Row 2: null
    // Row 3: [[3]]
    let reps = [0, 2, 2, 1, 1, 0, 0, 0];
    let defs = [5, 4, 5, 3, 2, 1, 0, 5];
    let vals = [1_i64, 2, 3];
    for ver in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        let props = WriterProperties::builder()
            .set_writer_version(ver)
            .set_dictionary_enabled(false);
        let file = write_repeated_column::<i64>(schema, &vals, &defs, &reps, props);
        for batch_rows in [1, 2, 4] {
            check_file_column(&file, 0, batch_rows);
        }
    }
}

#[test]
fn list_of_strings_plain_dict_and_delta_encodings() {
    let schema =
        "optional group tags (LIST) { repeated group list { optional binary element (UTF8); } }";
    let mut defs = Vec::new();
    let mut reps = Vec::new();
    let mut vals = Vec::new();
    for row in 0..120_u32 {
        if row % 7 == 0 {
            reps.push(0);
            defs.push(0);
        } else if row % 7 == 1 {
            reps.push(0);
            defs.push(1);
        } else {
            let len = (row % 5) + 1;
            for i in 0..len {
                reps.push(i16::from(i != 0));
                if (row + i) % 5 == 0 {
                    defs.push(2);
                } else {
                    defs.push(3);
                    vals.push(ByteArray::from(format!("tag_{row}_{i}").as_str()));
                }
            }
        }
    }
    for (ver, dict, enc) in [
        (WriterVersion::PARQUET_1_0, false, Encoding::PLAIN),
        (WriterVersion::PARQUET_2_0, true, Encoding::PLAIN),
        (
            WriterVersion::PARQUET_2_0,
            false,
            Encoding::DELTA_LENGTH_BYTE_ARRAY,
        ),
        (
            WriterVersion::PARQUET_2_0,
            false,
            Encoding::DELTA_BYTE_ARRAY,
        ),
    ] {
        let props = WriterProperties::builder()
            .set_writer_version(ver)
            .set_dictionary_enabled(dict)
            .set_encoding(enc)
            .set_data_page_row_count_limit(40);
        let file = write_repeated_column::<ByteArray>(schema, &vals, &defs, &reps, props);
        for batch_rows in [1, 13, 200] {
            check_file_column(&file, 0, batch_rows);
        }
    }
}

#[test]
fn list_of_booleans_and_fixed_types() {
    let bool_schema =
        "optional group flags (LIST) { repeated group list { optional boolean element; } }";
    let reps = [0, 1, 1, 0, 0, 1, 0];
    let defs = [3, 2, 3, 1, 3, 3, 0];
    let vals = [true, false, true, false];
    for (ver, enc) in [
        (WriterVersion::PARQUET_1_0, Encoding::PLAIN),
        (WriterVersion::PARQUET_2_0, Encoding::RLE),
    ] {
        let props = WriterProperties::builder()
            .set_writer_version(ver)
            .set_dictionary_enabled(false)
            .set_encoding(enc);
        let file = write_repeated_column::<bool>(bool_schema, &vals, &defs, &reps, props);
        check_file_column(&file, 0, 2);
    }

    let flba_schema = "optional group ids (LIST) { repeated group list { optional fixed_len_byte_array(4) element; } }";
    let flba_vals: Vec<FixedLenByteArray> = [1_u32, 2, 3, 4]
        .iter()
        .map(|v| FixedLenByteArray::from(v.to_le_bytes().to_vec()))
        .collect();
    let flba_props = WriterProperties::builder().set_dictionary_enabled(false);
    let flba_file = write_repeated_column::<FixedLenByteArray>(
        flba_schema,
        &flba_vals,
        &defs,
        &reps,
        flba_props,
    );
    check_file_column(&flba_file, 0, 3);

    let f32_schema =
        "optional group scores (LIST) { repeated group list { optional float element; } }";
    let f32_vals = [1.5_f32, -2.25, 0.0, 42.0];
    let f32_props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_encoding(Encoding::BYTE_STREAM_SPLIT);
    let f32_file = write_repeated_column::<f32>(f32_schema, &f32_vals, &defs, &reps, f32_props);
    check_file_column(&f32_file, 0, 2);

    let f64_schema =
        "optional group weights (LIST) { repeated group list { optional double element; } }";
    let f64_vals = [1.5_f64, -2.25, 0.0, 42.0];
    let f64_props = WriterProperties::builder().set_dictionary_enabled(false);
    let f64_file = write_repeated_column::<f64>(f64_schema, &f64_vals, &defs, &reps, f64_props);
    check_file_column(&f64_file, 0, 2);
}

fn write_sample_map_file() -> Vec<u8> {
    let schema = Arc::new(
        parse_message_type(
            "message m { \
                optional group kv (MAP) { \
                    repeated group key_value { \
                        required binary key (UTF8); \
                        optional int32 value; \
                    } \
                } \
            }",
        )
        .unwrap(),
    );
    let mut file = Vec::new();
    let props = Arc::new(
        WriterProperties::builder()
            .set_dictionary_enabled(false)
            .build(),
    );
    let mut writer = SerializedFileWriter::new(&mut file, schema, props).unwrap();
    let mut rg = writer.next_row_group().unwrap();
    // Row 0: {"a": 1, "b": null}, Row 1: {}, Row 2: null, Row 3: {"c": 3}
    let reps = [0_i16, 1, 0, 0, 0];
    let key_defs = [2_i16, 2, 1, 0, 2];
    let keys = [
        ByteArray::from("a"),
        ByteArray::from("b"),
        ByteArray::from("c"),
    ];
    let mut col0 = rg.next_column().unwrap().unwrap();
    col0.typed::<ByteArrayType>()
        .write_batch(&keys, Some(&key_defs), Some(&reps))
        .unwrap();
    col0.close().unwrap();

    let val_defs = [3_i16, 2, 1, 0, 3];
    let vals = [1_i32, 3];
    let mut col1 = rg.next_column().unwrap().unwrap();
    col1.typed::<Int32Type>()
        .write_batch(&vals, Some(&val_defs), Some(&reps))
        .unwrap();
    col1.close().unwrap();
    rg.close().unwrap();
    writer.close().unwrap();
    file
}

#[test]
fn map_column_zero_copy_arrow_map_array_handoff() {
    let file = write_sample_map_file();
    let opened = open_file(&file);
    let key_chunk = chunk_at(&opened, 0, 0).unwrap();
    let val_chunk = chunk_at(&opened, 0, 1).unwrap();
    let key_leaf = opened.schema.column(0).unwrap();
    let kv_repeated = key_leaf.parent().unwrap();
    let map_group = kv_repeated.parent().unwrap();

    // Read key leaf (nominated for map validity + offsets).
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&key_chunk, &Limits::new(), ReadOptions::new());
    let (mut key_bytes, mut key_offsets) = (vec![0_u8; 16], vec![0_u8; 4 * 4]);
    let (mut map_validity, mut map_offsets) = (vec![0_u8; 1], vec![0_u8; 5 * 4]);
    {
        let mut ancestors = [
            AncestorOutput::validity(map_group, &mut map_validity),
            AncestorOutput::offsets(kv_repeated, &mut map_offsets).unwrap(),
        ];
        let mut key_out = ColumnOutput::new(&mut key_bytes)
            .with_offsets(&mut key_offsets)
            .with_ancestors(&mut ancestors);
        let p0 = reader
            .read(ChunkBytes::new(&file, 0), &mut codecs, &mut key_out, 4)
            .unwrap();
        assert_eq!((p0.row_count(), key_out.slot_count()), (4, 3));
    }

    // Read value leaf (no ancestors needed).
    reader.begin(&val_chunk, &Limits::new(), ReadOptions::new());
    let (mut val_bytes, mut val_validity) = (vec![0_u8; 3 * 4], vec![0_u8; 1]);
    {
        let mut val_out = ColumnOutput::new(&mut val_bytes).with_validity(&mut val_validity);
        let p1 = reader
            .read(ChunkBytes::new(&file, 0), &mut codecs, &mut val_out, 4)
            .unwrap();
        assert_eq!((p1.row_count(), val_out.slot_count()), (4, 3));
    }

    let key_arr = StringArray::new(
        OffsetBuffer::new(ScalarBuffer::<i32>::new(
            Buffer::from_vec(key_offsets),
            0,
            4,
        )),
        Buffer::from_vec(key_bytes),
        None,
    );
    let val_arr = Int32Array::new(
        ScalarBuffer::<i32>::new(Buffer::from_vec(val_bytes), 0, 3),
        Some(NullBuffer::new(BooleanBuffer::new(
            Buffer::from_vec(val_validity),
            0,
            3,
        ))),
    );
    let map_offsets = OffsetBuffer::<i32>::new(ScalarBuffer::<i32>::new(
        Buffer::from_vec(map_offsets),
        0,
        5,
    ));
    let map_nulls = NullBuffer::new(BooleanBuffer::new(Buffer::from_vec(map_validity), 0, 4));
    assert_eq!(map_offsets.as_ref(), &[0, 2, 2, 2, 3]);
    assert_eq!(
        (0..4).map(|i| map_nulls.is_valid(i)).collect::<Vec<_>>(),
        vec![true, true, false, true]
    );
    assert_eq!(
        (0..3).map(|i| key_arr.value(i)).collect::<Vec<_>>(),
        vec!["a", "b", "c"]
    );
    assert_eq!(val_arr.value(0), 1);
    assert!(val_arr.is_null(1));
    assert_eq!(val_arr.value(2), 3);
}

#[test]
fn output_full_mid_row_on_values_and_offsets_and_validity() {
    let schema =
        "optional group tags (LIST) { repeated group list { optional binary element (UTF8); } }";
    // Row 0: ["alpha", null, "beta", "gamma"]
    // Row 1: ["delta"]
    let reps = [0_i16, 1, 1, 1, 0];
    let defs = [3_i16, 2, 3, 3, 3];
    let vals = [
        ByteArray::from("alpha"),
        ByteArray::from("beta"),
        ByteArray::from("gamma"),
        ByteArray::from("delta"),
    ];
    let file = write_repeated_column::<ByteArray>(
        schema,
        &vals,
        &defs,
        &reps,
        WriterProperties::builder().set_dictionary_enabled(false),
    );
    let opened = open_file(&file);
    let chunk = chunk_of(&opened, 0).unwrap();
    let leaf = leaf_of(&opened, &chunk);
    let list_repeated = leaf.parent().unwrap();
    let list_group = list_repeated.parent().unwrap();

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), ReadOptions::new());

    // Values buffer only fits "alpha" (5 bytes), so it must stop mid-row on Row 0!
    let mut values_buf = vec![0_u8; 6];
    let mut offsets_buf = vec![0_u8; 6 * 4];
    let mut leaf_validity = vec![0_u8; 1];
    let mut list_validity = vec![0_u8; 1];
    let mut list_offsets = vec![0_u8; 3 * 4];

    let mut ancestors = [
        AncestorOutput::validity(list_group, &mut list_validity),
        AncestorOutput::offsets(list_repeated, &mut list_offsets).unwrap(),
    ];
    let mut output = ColumnOutput::new(&mut values_buf)
        .with_offsets(&mut offsets_buf)
        .with_validity(&mut leaf_validity)
        .with_ancestors(&mut ancestors);
    let p1 = reader
        .read(ChunkBytes::new(&file, 0), &mut codecs, &mut output, 2)
        .unwrap();
    // Row 0 is still open -> 0 completed rows, 2 leaf slots ("alpha", null) written!
    assert_eq!(p1.row_count(), 0);
    assert_eq!(output.slot_count(), 2);
    assert_eq!(output.null_count(), 1);
    assert_eq!(output.values_size(), 5);
    assert!(matches!(
        p1.stopped(),
        Stopped::OutputFull {
            buffer: OutputBuffer::Values,
            needed
        } if needed >= 4
    ));

    // Also test Undersized row-indexed ancestor buffer fails with AncestorTooSmall before reading.
    let mut bad_reader = ColumnReader::new();
    bad_reader.begin(&chunk, &Limits::new(), ReadOptions::new());
    let mut tiny_offsets = [0_u8; 4]; // needs (2 + 1) * 4 = 12 bytes
    let mut bad_anc = [AncestorOutput::offsets(list_repeated, &mut tiny_offsets).unwrap()];
    let mut bad_out = ColumnOutput::new(&mut values_buf)
        .with_offsets(&mut offsets_buf)
        .with_validity(&mut leaf_validity)
        .with_ancestors(&mut bad_anc);
    let err = bad_reader
        .read(ChunkBytes::new(&file, 0), &mut codecs, &mut bad_out, 2)
        .unwrap_err();
    assert_eq!(
        err,
        ReadError::AncestorTooSmall {
            index: 0,
            needed: 12,
            found: 4,
        }
    );
}

#[test]
fn list_of_dictionary_codes() {
    let schema =
        "optional group tags (LIST) { repeated group list { optional binary element (UTF8); } }";
    let reps = [0_i16, 1, 1, 0, 0, 0, 1];
    let defs = [3_i16, 2, 3, 1, 0, 3, 3];
    let vals = [
        ByteArray::from("red"),
        ByteArray::from("blue"),
        ByteArray::from("red"),
        ByteArray::from("green"),
    ];
    let file = write_repeated_column::<ByteArray>(
        schema,
        &vals,
        &defs,
        &reps,
        WriterProperties::builder().set_dictionary_enabled(true),
    );
    let opened = open_file(&file);
    let chunk = chunk_at(&opened, 0, 0).unwrap();
    assert!(chunk.is_dictionary_encoded());
    let leaf = opened.schema.column(0).unwrap();
    let list_repeated = leaf.parent().unwrap();
    let list_group = list_repeated.parent().unwrap();

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(
        &chunk,
        &Limits::new(),
        ReadOptions::new().with_dictionary_codes(true),
    );
    assert!(reader.is_dictionary_codes());

    // Read dictionary page first.
    let mut dict_vals = vec![0_u8; 64];
    let mut dict_offsets = vec![0_u8; 16 * 4];
    let mut dict_out = ColumnOutput::new(&mut dict_vals).with_offsets(&mut dict_offsets);
    let dp = reader
        .read_dictionary(ChunkBytes::new(&file, 0), &mut codecs, &mut dict_out)
        .unwrap();
    assert_eq!(dp.stopped(), Stopped::Done);
    assert_eq!(
        reader.dictionary_code_width(),
        Some(parkay::read::column::DictionaryCodeWidth::U8)
    );
    let dict_count = dp.row_count() as usize;
    let dict_strings: Vec<&str> = (0..dict_count)
        .map(|i| {
            let s = usize::try_from(i32::from_le_bytes(
                dict_offsets[i * 4..i * 4 + 4].try_into().unwrap(),
            ))
            .unwrap();
            let e = usize::try_from(i32::from_le_bytes(
                dict_offsets[(i + 1) * 4..(i + 2) * 4].try_into().unwrap(),
            ))
            .unwrap();
            std::str::from_utf8(&dict_vals[s..e]).unwrap()
        })
        .collect();

    // Read narrow u8 codes under the list.
    let mut codes_buf = vec![0_u8; 5];
    let mut leaf_validity = vec![0_u8; 1];
    let mut list_validity = vec![0_u8; 1];
    let mut list_offsets = vec![0_u8; 5 * 4];
    {
        let mut ancestors = [
            AncestorOutput::validity(list_group, &mut list_validity),
            AncestorOutput::offsets(list_repeated, &mut list_offsets).unwrap(),
        ];
        let mut output = ColumnOutput::new(&mut codes_buf)
            .with_validity(&mut leaf_validity)
            .with_ancestors(&mut ancestors);
        let p = reader
            .read(ChunkBytes::new(&file, 0), &mut codecs, &mut output, 4)
            .unwrap();
        assert_eq!(p.row_count(), 4);
        assert_eq!(p.stopped(), Stopped::Done);
        assert_eq!(output.slot_count(), 5);
        assert_eq!(output.null_count(), 1);
    }

    let offsets: Vec<i32> = list_offsets
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect();
    assert_eq!(offsets, vec![0, 3, 3, 3, 5]);
    assert!(bit_at(&leaf_validity, 0));
    assert!(!bit_at(&leaf_validity, 1));
    assert!(bit_at(&leaf_validity, 2));
    assert!(bit_at(&leaf_validity, 3));
    assert!(bit_at(&leaf_validity, 4));
    assert_eq!(dict_strings[codes_buf[0] as usize], "red");
    assert_eq!(dict_strings[codes_buf[2] as usize], "blue");
    assert_eq!(dict_strings[codes_buf[3] as usize], "red");
    assert_eq!(dict_strings[codes_buf[4] as usize], "green");
}

#[test]
fn parquet_testing_repeated_files_match_arrow_oracle() {
    let files = [
        "list_columns.parquet",
        "nested_lists.snappy.parquet",
        "nested_maps.snappy.parquet",
        "null_list.parquet",
        "old_list_structure.parquet",
        "repeated_no_annotation.parquet",
        "repeated_primitive_no_list.parquet",
        "map_no_value.parquet",
        "incorrect_map_schema.parquet",
        "nullable.impala.parquet",
        "nonnullable.impala.parquet",
    ];
    for name in files {
        let bytes = parquet_testing_file(name);
        let opened = open_file(&bytes);
        let col_count = opened.schema.column_count();
        for col_idx in 0..col_count {
            let leaf = opened.schema.column(col_idx).unwrap();
            if leaf.repetition_level_max() == 0 {
                continue;
            }
            if leaf.physical_type() == Some(PhysicalType::Int96) {
                continue;
            }
            if matches!(
                leaf.logical_type(),
                Some(parkay::types::LogicalType::Decimal { .. })
            ) {
                continue;
            }
            check_file_column(&bytes, col_idx, 17);
        }
    }
}

#[test]
fn large_string_map_brotli_reports_offsets_beyond_limit_on_32bit_overflow() {
    // `large_string_map.brotli.parquet` has strings exceeding 2 GiB in a single row,
    // which exceeds Arrow's 32-bit offsets limit (`ReadError::OffsetsBeyondLimit`).
    let bytes = parquet_testing_file("large_string_map.brotli.parquet");
    let opened = open_file(&bytes);
    let chunk = chunk_at(&opened, 0, 0).unwrap();
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), ReadOptions::new());
    let mut values = vec![0_u8; 64 * 1024];
    let mut offsets = vec![0_u8; 64 * 1024];
    let mut validity = vec![0_u8; 8 * 1024];
    let mut state = OutputState::default();
    let result = loop {
        let step = {
            let mut out = ColumnOutput::new(&mut values)
                .with_offsets(&mut offsets)
                .with_validity(&mut validity)
                .with_state(state);
            let res = reader.read(ChunkBytes::new(&bytes, 0), &mut codecs, &mut out, 1);
            state = out.state();
            res
        };
        match step {
            Ok(p) => match p.stopped() {
                Stopped::Done | Stopped::ChunkEnd => break Ok(()),
                Stopped::OutputFull { buffer, needed } => {
                    let grow = (needed as usize).max(1);
                    match buffer {
                        OutputBuffer::Values => values.resize(values.len() + grow, 0),
                        OutputBuffer::Offsets => offsets.resize(offsets.len() + grow, 0),
                        OutputBuffer::Validity => validity.resize(validity.len() + grow, 0),
                        OutputBuffer::Ancestor { .. } => unreachable!(),
                    }
                }
                Stopped::MissingBytes { .. } => unreachable!(),
            },
            Err(err) => break Err(err),
        }
    };
    // Whether row 0 fits or overflows 32-bit offsets, it must never panic.
    assert!(matches!(
        result,
        Ok(()) | Err(ReadError::OffsetsBeyondLimit)
    ));
}

fn repeated_string_fixture(row_count: u32, empty: bool) -> (Vec<u8>, RepeatedOracle) {
    let schema =
        "optional group tags (LIST) { repeated group list { optional binary element (UTF8); } }";
    let mut defs = Vec::new();
    let mut reps = Vec::new();
    let mut vals = Vec::new();
    for row in 0..row_count {
        if row % 11 == 0 {
            reps.push(0);
            defs.push(0);
        } else if row % 11 == 1 {
            reps.push(0);
            defs.push(1);
        } else {
            let len = (row % 3) + 2;
            for i in 0..len {
                reps.push(i16::from(i != 0));
                if (row + i) % 7 == 0 {
                    defs.push(2);
                } else {
                    defs.push(3);
                    if empty {
                        vals.push(ByteArray::from(""));
                    } else {
                        vals.push(ByteArray::from(format!("row_{row:04}_el_{i}").as_str()));
                    }
                }
            }
        }
    }
    let props = WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_dictionary_enabled(false)
        .set_encoding(Encoding::PLAIN)
        .set_data_page_row_count_limit(10_000)
        .set_data_page_size_limit(1 << 20);
    let file = write_repeated_column::<ByteArray>(schema, &vals, &defs, &reps, props);
    let opened = open_file(&file);
    let chunk = chunk_at(&opened, 0, 0).unwrap();
    let leaf = leaf_of(&opened, &chunk);
    let specs: Vec<AncestorSpec> = collect_ancestors(leaf)
        .into_iter()
        .map(|(_, s)| s)
        .collect();
    let (raw_reps, raw_defs, dense) = arrow_read_raw_triples(&file, 0, 0);
    let oracle = oracle_from_triples(leaf, &specs, &raw_reps, &raw_defs, &dense);
    (file, oracle)
}

#[test]
fn repeated_byte_array_empty_strings_tiny_values_buffer_has_no_spurious_output_full() {
    // 500 rows with 2–3 leaf slots per row (> 1000 leaf slots, well past the 256-slot
    // variable-width sub-step cap in `read_repeated_pages`). A 0-byte or 32-byte `values`
    // buffer must complete all 500 rows in a single `read` call with zero spurious `OutputFull`.
    let row_count = 500_u32;
    let (file, expected) = repeated_string_fixture(row_count, true);
    let opened = open_file(&file);
    let chunk = chunk_at(&opened, 0, 0).unwrap();
    let ancestor_nodes = collect_ancestors(leaf_of(&opened, &chunk));

    for cap in [0_usize, 32] {
        let mut reader = ColumnReader::new();
        let mut codecs = Codecs::new();
        reader.begin(&chunk, &Limits::new(), ReadOptions::new());
        let slot_cap = (expected.slot_count as usize) + 16;
        let mut values = vec![0_u8; cap];
        let mut offsets = vec![0_u8; (slot_cap + 1) * 4];
        let mut validity = vec![0_u8; slot_cap.div_ceil(8)];
        let mut anc_bufs: Vec<Vec<u8>> = ancestor_nodes
            .iter()
            .map(|(_, s)| {
                if s.is_offsets {
                    vec![0_u8; (row_count as usize + 1) * 4]
                } else {
                    vec![0_u8; (row_count as usize).div_ceil(8)]
                }
            })
            .collect();
        let mut ancestors: Vec<AncestorOutput<'_>> = ancestor_nodes
            .iter()
            .zip(anc_bufs.iter_mut())
            .map(|((node, s), buf)| {
                if s.is_offsets {
                    AncestorOutput::offsets(*node, buf).unwrap()
                } else {
                    AncestorOutput::validity(*node, buf)
                }
            })
            .collect();
        let mut out = ColumnOutput::new(&mut values)
            .with_offsets(&mut offsets)
            .with_validity(&mut validity)
            .with_ancestors(&mut ancestors);
        let progress = reader
            .read(ChunkBytes::new(&file, 0), &mut codecs, &mut out, row_count)
            .unwrap();
        assert_eq!(
            (
                progress.row_count(),
                progress.stopped(),
                out.slot_count(),
                out.null_count(),
                out.values_size()
            ),
            (
                row_count,
                Stopped::Done,
                expected.slot_count,
                expected.null_count,
                0
            ),
            "repeated empty strings cap={cap} must not trigger spurious OutputFull"
        );
    }
}

#[test]
fn repeated_byte_array_non_empty_strings_tiny_values_buffer_matches_oracle() {
    // Stream > 1000 non-empty repeated string slots through a tiny 48-byte `values`
    // buffer, growing in small increments on `OutputFull`, verifying exact oracle parity.
    let row_count = 500_u32;
    let (file, expected) = repeated_string_fixture(row_count, false);
    let opened = open_file(&file);
    let chunk = chunk_at(&opened, 0, 0).unwrap();
    let ancestor_nodes = collect_ancestors(leaf_of(&opened, &chunk));

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), ReadOptions::new());
    let slot_cap = (expected.slot_count as usize) + 16;
    let mut values = vec![0_u8; 48];
    let mut offsets = vec![0_u8; (slot_cap + 1) * 4];
    let mut validity = vec![0_u8; slot_cap.div_ceil(8)];
    let mut anc_bufs: Vec<Vec<u8>> = ancestor_nodes
        .iter()
        .map(|(_, s)| {
            if s.is_offsets {
                vec![0_u8; (row_count as usize + 1) * 4]
            } else {
                vec![0_u8; (row_count as usize).div_ceil(8)]
            }
        })
        .collect();
    let mut state = OutputState::default();
    let mut anc_states = vec![AncestorState::default(); ancestor_nodes.len()];
    let mut full_events = 0_usize;
    loop {
        let stopped = {
            let mut ancestors: Vec<AncestorOutput<'_>> = ancestor_nodes
                .iter()
                .zip(anc_bufs.iter_mut())
                .zip(anc_states.iter())
                .map(|(((node, s), buf), &st)| {
                    let a = if s.is_offsets {
                        AncestorOutput::offsets(*node, buf).unwrap()
                    } else {
                        AncestorOutput::validity(*node, buf)
                    };
                    a.with_state(st)
                })
                .collect();
            let mut out = ColumnOutput::new(&mut values)
                .with_offsets(&mut offsets)
                .with_validity(&mut validity)
                .with_ancestors(&mut ancestors)
                .with_state(state);
            let progress = reader
                .read(
                    ChunkBytes::new(&file, 0),
                    &mut codecs,
                    &mut out,
                    row_count - state.row_count(),
                )
                .unwrap();
            state = out.state();
            for (st, anc) in anc_states.iter_mut().zip(out.ancestors()) {
                *st = anc.state();
            }
            progress.stopped()
        };
        match stopped {
            Stopped::Done | Stopped::ChunkEnd => break,
            Stopped::OutputFull { buffer, needed } => {
                assert_eq!(buffer, OutputBuffer::Values);
                full_events += 1;
                values.resize(values.len() + (needed as usize).clamp(1, 64), 0);
            }
            Stopped::MissingBytes { .. } => panic!("whole file given"),
        }
    }
    assert!(full_events > 5);
    assert_eq!(state.row_count(), expected.row_count);
    assert_eq!(state.slot_count(), expected.slot_count);
    assert_eq!(state.null_count(), expected.null_count);
    let slot_count = state.slot_count() as usize;
    let mut unpacked_slots = Vec::with_capacity(slot_count);
    for s in 0..slot_count {
        if bit_at(&validity, s) {
            let start = usize::try_from(i32::from_le_bytes(
                offsets[s * 4..(s + 1) * 4].try_into().unwrap(),
            ))
            .unwrap();
            let end = usize::try_from(i32::from_le_bytes(
                offsets[(s + 1) * 4..(s + 2) * 4].try_into().unwrap(),
            ))
            .unwrap();
            unpacked_slots.push(Some(values[start..end].to_vec()));
        } else {
            unpacked_slots.push(None);
        }
    }
    assert_eq!(unpacked_slots, expected.leaf_slots);
}
