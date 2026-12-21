use proptest::prelude::*;

use super::super::levels::source::{LevelBlock, LevelSource};
use super::super::output::{AncestorKind, AncestorOutput, AncestorState};
use super::block::{
    LeafValidity, OFFSET_MAX, OffsetMasks, ValidityMasks, append_offsets, append_validity,
};
use super::walk::{LevelStream, LevelStreams, walk_levels_with};
use super::{LeafLevels, SlotLevel, WalkBudget, WalkProgress, WalkStop};
use crate::encoding::rle::tests::{GeneralTestRun, pack_msb_u8, serialize_general_runs};
use crate::encoding::rle::{
    BitPackedMsb, BitRleDecoder, ByteRleDecoder, ByteRun, ByteRunSink, bit_width_for_max,
};
use crate::errors::{PageReadError, RleError};

/// Test wrapper over [`walk_levels_with`] without a separate leaf-validity bitmap.
fn walk_levels<Repetition: LevelSource, Definition: LevelSource>(
    streams: &mut LevelStreams<'_, Repetition, Definition>,
    leaf: LeafLevels,
    budget: WalkBudget,
    buffers: &mut [AncestorOutput<'_>],
) -> Result<WalkProgress, PageReadError> {
    walk_levels_with(streams, leaf, budget, None, buffers)
}

/// A leaf's schema as levels: `D_j` for each depth `j` in `0..=R`, and the maximum
/// definition level.
#[derive(Debug, Clone)]
struct Schema {
    slot_definition_levels: Vec<u8>,
    definition_level_max: u8,
}

impl Schema {
    /// A leaf under `optional_lists.len()` lists, each optional or not, and itself
    /// optional or not.
    fn new(optional_lists: &[bool], optional_leaf: bool) -> Self {
        let mut slot_definition_levels = vec![0_u8];
        let mut level = 0_u8;
        for &optional in optional_lists {
            // An optional list's group, then the repeated node.
            level += u8::from(optional) + 1;
            slot_definition_levels.push(level);
        }
        Self {
            slot_definition_levels,
            definition_level_max: level + u8::from(optional_leaf),
        }
    }

    fn repetition_level_max(&self) -> u8 {
        u8::try_from(self.slot_definition_levels.len() - 1).unwrap()
    }

    fn slot(&self, depth: u8) -> SlotLevel {
        SlotLevel {
            depth,
            definition_level: self.slot_definition_levels[usize::from(depth)],
        }
    }

    fn leaf(&self) -> LeafLevels {
        LeafLevels {
            slot: self.slot(self.repetition_level_max()),
            definition_level_max: self.definition_level_max,
        }
    }
}

/// What a test buffer holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TestBufferKind {
    Validity { threshold: u8 },
    Offsets { child: SlotLevel },
}

fn test_validity(
    slot: SlotLevel,
    threshold: u8,
    bitmap: &mut [u8],
    state: AncestorState,
) -> AncestorOutput<'_> {
    AncestorOutput {
        buffer: bitmap,
        kind: AncestorKind::Validity {
            depth: slot.depth,
            slot_definition_level: slot.definition_level,
            threshold,
        },
        state,
    }
}

fn test_offsets(
    parent: SlotLevel,
    child_definition_level: u8,
    offsets: &mut [u8],
    state: AncestorState,
) -> AncestorOutput<'_> {
    debug_assert!(parent.depth < u8::MAX);
    debug_assert!(offsets.len() / 4 > state.slot_count as usize);
    AncestorOutput {
        buffer: offsets,
        kind: AncestorKind::Offsets {
            parent_depth: parent.depth,
            parent_definition_level: parent.definition_level,
            child_definition_level,
            large: false,
        },
        state,
    }
}

const fn ancestor_counts(output: &AncestorOutput<'_>) -> AncestorState {
    output.state
}

/// A buffer as the per-entry reference keeps it.
#[derive(Debug, Clone)]
struct ReferenceBuffer {
    slot: SlotLevel,
    kind: TestBufferKind,
    validity: Vec<bool>,
    offsets: Vec<u32>,
    null_count: u32,
    child_count: u32,
}

impl ReferenceBuffer {
    fn new(slot: SlotLevel, kind: TestBufferKind, child_count: u32) -> Self {
        Self {
            slot,
            kind,
            validity: Vec::new(),
            offsets: Vec::new(),
            null_count: 0,
            child_count,
        }
    }

    fn slot_count(&self) -> usize {
        match self.kind {
            TestBufferKind::Validity { .. } => self.validity.len(),
            TestBufferKind::Offsets { .. } => self.offsets.len(),
        }
    }
}

/// The slot rule for one entry, with nothing shared with the kernels.
fn opens(entry: (u8, u8), slot: SlotLevel) -> bool {
    entry.0 <= slot.depth && entry.1 >= slot.definition_level
}

/// The oracle: walks `levels` one entry at a time from `start` under `budget`,
/// appending to `buffers`, whose room in slots is `rooms` (the same limits, checked
/// in the same order, as the kernel's).
fn reference_walk(
    levels: &[(u8, u8)],
    start: usize,
    leaf: LeafLevels,
    budget: WalkBudget,
    buffers: &mut [ReferenceBuffer],
    rooms: &[usize],
) -> WalkProgress {
    let mut progress = WalkProgress {
        entry_count: 0,
        row_start_count: 0,
        leaf_slot_count: 0,
        value_count: 0,
        stop: WalkStop::EntriesExhausted,
    };
    let entry_count = budget.entry_count as usize;
    for &entry in &levels[start..start + entry_count] {
        let mut stop = None;
        if entry.0 == 0 && progress.row_start_count == budget.row_start_count {
            stop = Some(WalkStop::RowBudget);
        } else if opens(entry, leaf.slot) && progress.leaf_slot_count == budget.leaf_slot_count {
            stop = Some(WalkStop::LeafSlotsFull);
        } else {
            for (index, (buffer, &room)) in buffers.iter().zip(rooms).enumerate() {
                let index = u32::try_from(index).unwrap();
                if opens(entry, buffer.slot) && buffer.slot_count() == room {
                    stop = Some(WalkStop::BufferFull { index });
                    break;
                }
                if let TestBufferKind::Offsets { child } = buffer.kind
                    && opens(entry, child)
                    && buffer.child_count == OFFSET_MAX
                {
                    stop = Some(WalkStop::OffsetsLimit { index });
                    break;
                }
            }
        }
        if let Some(stop) = stop {
            progress.stop = stop;
            return progress;
        }
        progress.entry_count += 1;
        progress.row_start_count += u32::from(entry.0 == 0);
        progress.leaf_slot_count += u32::from(opens(entry, leaf.slot));
        progress.value_count += u32::from(entry.1 == leaf.definition_level_max);
        for buffer in &mut *buffers {
            match buffer.kind {
                TestBufferKind::Validity { threshold } => {
                    if opens(entry, buffer.slot) {
                        buffer.validity.push(entry.1 >= threshold);
                        buffer.null_count += u32::from(entry.1 < threshold);
                    }
                }
                TestBufferKind::Offsets { child } => {
                    if opens(entry, buffer.slot) {
                        buffer.offsets.push(buffer.child_count);
                    }
                    if opens(entry, child) {
                        buffer.child_count += 1;
                    }
                }
            }
        }
    }
    progress
}

/// A level decoder as the tests build and move it.
trait TestSource: LevelSource + PartialEq + std::fmt::Debug {
    fn open(input: &[u8], entry_count: u32, bit_width: u8) -> Self;
    fn skip(&mut self, input: &[u8], count: u32);
}

struct IgnoreRuns;

impl ByteRunSink for IgnoreRuns {
    fn run(&mut self, _run: ByteRun<'_>) -> Result<(), RleError> {
        Ok(())
    }
}

impl TestSource for BitRleDecoder {
    fn open(_input: &[u8], _entry_count: u32, bit_width: u8) -> Self {
        assert_eq!(bit_width, 1);
        Self::new()
    }
    fn skip(&mut self, input: &[u8], count: u32) {
        self.skip_bits(input, count).unwrap();
    }
}

impl TestSource for ByteRleDecoder {
    fn open(_input: &[u8], _entry_count: u32, bit_width: u8) -> Self {
        Self::new(bit_width)
    }
    fn skip(&mut self, input: &[u8], count: u32) {
        self.walk_runs(input, count, &mut IgnoreRuns).unwrap();
    }
}

impl TestSource for BitPackedMsb {
    fn open(input: &[u8], entry_count: u32, bit_width: u8) -> Self {
        Self::new(input, entry_count, bit_width).unwrap()
    }
    fn skip(&mut self, input: &[u8], count: u32) {
        self.walk_runs(input, count, &mut IgnoreRuns).unwrap();
    }
}

/// How a level stream is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamForm {
    /// RLE/bit-packed hybrid, read by `BitRleDecoder` at one bit and
    /// `ByteRleDecoder` above.
    Hybrid,
    /// Deprecated MSB-first `BIT_PACKED`.
    BitPacked,
}

/// Encodes `levels` as a hybrid stream: runs of 8 or more equal levels as repeated
/// runs unless `packed_only`, the rest as bit-packed groups, the last padded.
fn encode_hybrid(levels: &[u8], bit_width: u8, packed_only: bool) -> Vec<u8> {
    let mut runs = Vec::new();
    let mut packed: Vec<u32> = Vec::new();
    let mut index = 0;
    while index < levels.len() {
        let level = levels[index];
        let run_length = levels[index..]
            .iter()
            .take_while(|&&other| other == level)
            .count();
        if run_length >= 8 && !packed_only {
            if !packed.is_empty() {
                runs.push(GeneralTestRun::BitPacked {
                    values: std::mem::take(&mut packed),
                });
            }
            runs.push(GeneralTestRun::Repeated {
                value: u32::from(level),
                count: u32::try_from(run_length).unwrap(),
            });
            index += run_length;
        } else {
            for offset in 0..8 {
                packed.push(levels.get(index + offset).copied().map_or(0, u32::from));
            }
            index += 8;
        }
    }
    if !packed.is_empty() {
        runs.push(GeneralTestRun::BitPacked { values: packed });
    }
    serialize_general_runs(&runs, bit_width).0
}

fn encode(levels: &[u8], bit_width: u8, form: StreamForm, packed_only: bool) -> Vec<u8> {
    match form {
        StreamForm::Hybrid => encode_hybrid(levels, bit_width, packed_only),
        StreamForm::BitPacked => pack_msb_u8(levels, bit_width),
    }
}

/// One attached buffer of a test: the kernel's bytes and counts, and the reference's.
#[derive(Debug, Clone)]
struct TestBuffer {
    bytes: Vec<u8>,
    counts: AncestorState,
    reference: ReferenceBuffer,
}

/// One call's budgets: rows, leaf slots, and slots of room past what each buffer
/// holds.
#[derive(Debug, Clone)]
struct CallBudget {
    row_start_count: u32,
    leaf_slot_count: u32,
    extra_slots: u64,
}

/// A whole test: the levels, how they are stored, the buffers, and the call budgets.
#[derive(Debug, Clone)]
struct WalkCase {
    schema: Schema,
    levels: Vec<(u8, u8)>,
    repetition_form: StreamForm,
    definition_form: StreamForm,
    packed_only: bool,
    buffers: Vec<(SlotLevel, TestBufferKind, u32)>,
    calls: Vec<CallBudget>,
}

/// Bytes a buffer needs to hold `slot_count` slots, and `extra` more.
fn buffer_size(kind: TestBufferKind, slot_count: usize, extra: usize) -> usize {
    match kind {
        TestBufferKind::Validity { .. } => slot_count.div_ceil(8) + extra.div_ceil(8),
        TestBufferKind::Offsets { .. } => (slot_count + 1 + extra) * 4,
    }
}

/// Runs `case` with the decoder types its stream forms and widths call for.
fn run_case(case: &WalkCase) {
    let repetition_width = bit_width_for_max(case.schema.repetition_level_max());
    match (case.repetition_form, repetition_width) {
        (StreamForm::BitPacked, _) => run_case_definition::<BitPackedMsb>(case),
        (StreamForm::Hybrid, 1) => run_case_definition::<BitRleDecoder>(case),
        (StreamForm::Hybrid, _) => run_case_definition::<ByteRleDecoder>(case),
    }
}

fn run_case_definition<Repetition: TestSource>(case: &WalkCase) {
    let definition_width = bit_width_for_max(case.schema.definition_level_max);
    match (case.definition_form, definition_width) {
        (StreamForm::BitPacked, _) => run_case_with::<Repetition, BitPackedMsb>(case),
        (StreamForm::Hybrid, 1) => run_case_with::<Repetition, BitRleDecoder>(case),
        (StreamForm::Hybrid, _) => run_case_with::<Repetition, ByteRleDecoder>(case),
    }
}

/// The repetition and definition streams of `case`, encoded as it says.
fn encode_case(case: &WalkCase) -> [Vec<u8>; 2] {
    let repetition_levels: Vec<u8> = case.levels.iter().map(|entry| entry.0).collect();
    let definition_levels: Vec<u8> = case.levels.iter().map(|entry| entry.1).collect();
    [
        encode(
            &repetition_levels,
            bit_width_for_max(case.schema.repetition_level_max()),
            case.repetition_form,
            case.packed_only,
        ),
        encode(
            &definition_levels,
            bit_width_for_max(case.schema.definition_level_max),
            case.definition_form,
            case.packed_only,
        ),
    ]
}

/// Walks `case` in calls under its budgets, checking every call against the reference
/// on the same entries, and the decoders against a fresh skip of the entries taken.
fn run_case_with<Repetition: TestSource, Definition: TestSource>(case: &WalkCase) {
    let schema = &case.schema;
    let leaf = schema.leaf();
    let entry_total = case.levels.len();
    let entry_total_u32 = u32::try_from(entry_total).unwrap();
    let repetition_width = bit_width_for_max(schema.repetition_level_max());
    let definition_width = bit_width_for_max(schema.definition_level_max);
    let [repetition_input, definition_input] = encode_case(case);
    let mut streams = LevelStreams {
        repetition: LevelStream {
            decoder: Repetition::open(&repetition_input, entry_total_u32, repetition_width),
            input: &repetition_input[..],
        },
        definition: LevelStream {
            decoder: Definition::open(&definition_input, entry_total_u32, definition_width),
            input: &definition_input[..],
        },
    };
    let mut buffers: Vec<TestBuffer> = case
        .buffers
        .iter()
        .map(|&(slot, kind, child_count)| TestBuffer {
            // Room for every slot written plus the most extra any call asks.
            bytes: vec![0xA5; buffer_size(kind, 2 * entry_total + 64, 64)],
            counts: AncestorState {
                child_count,
                ..AncestorState::default()
            },
            reference: ReferenceBuffer::new(slot, kind, child_count),
        })
        .collect();

    let mut taken = 0_usize;
    let mut unlimited_next = false;
    let mut call_index = 0_usize;
    // Bounded: a call that takes nothing is followed by one without limits, which
    // takes every entry left.
    while taken < entry_total {
        assert!(call_index <= 2 * entry_total + 2, "the walk stalled");
        let call = &case.calls[call_index % case.calls.len()];
        call_index += 1;
        let budget = WalkBudget {
            entry_count: u32::try_from(entry_total - taken).unwrap(),
            row_start_count: if unlimited_next {
                u32::MAX
            } else {
                call.row_start_count
            },
            leaf_slot_count: if unlimited_next {
                u32::MAX
            } else {
                call.leaf_slot_count
            },
        };
        let extra_slots = if unlimited_next {
            None
        } else {
            Some(call.extra_slots)
        };
        let sizes = call_sizes(&buffers, extra_slots, entry_total);
        let rooms: Vec<usize> = buffers
            .iter()
            .zip(&sizes)
            .map(|(buffer, &size)| match buffer.reference.kind {
                TestBufferKind::Validity { .. } => size * 8,
                TestBufferKind::Offsets { .. } => size / 4 - 1,
            })
            .collect();
        let mut ancestor_buffers = attach_buffers(&mut buffers, &sizes);
        let progress = walk_levels(&mut streams, leaf, budget, &mut ancestor_buffers).unwrap();
        let counts: Vec<AncestorState> = ancestor_buffers.iter().map(ancestor_counts).collect();
        drop(ancestor_buffers);

        let mut references: Vec<ReferenceBuffer> = buffers
            .iter()
            .map(|buffer| buffer.reference.clone())
            .collect();
        let expected = reference_walk(&case.levels, taken, leaf, budget, &mut references, &rooms);
        assert_eq!(progress, expected, "call {call_index}");
        for ((buffer, reference), count) in buffers.iter_mut().zip(references).zip(counts) {
            buffer.counts = count;
            buffer.reference = reference;
            check_buffer(buffer);
        }

        taken += progress.entry_count as usize;
        let mut repetition_skipped =
            Repetition::open(&repetition_input, entry_total_u32, repetition_width);
        repetition_skipped.skip(&repetition_input, u32::try_from(taken).unwrap());
        assert_eq!(streams.repetition.decoder, repetition_skipped);
        let mut definition_skipped =
            Definition::open(&definition_input, entry_total_u32, definition_width);
        definition_skipped.skip(&definition_input, u32::try_from(taken).unwrap());
        assert_eq!(streams.definition.decoder, definition_skipped);
        if let WalkStop::OffsetsLimit { .. } = progress.stop {
            // No budget lifts the 32-bit offset limit: the walk ends here.
            break;
        }
        unlimited_next = progress.entry_count == 0;
    }
}

/// Each buffer's size for one call: what it holds plus the call's extra slots for it
/// (6 bits of `extra_slots` a buffer), or room for every entry when `None`. A buffer
/// grows from call to call and keeps what it holds.
fn call_sizes(buffers: &[TestBuffer], extra_slots: Option<u64>, entry_total: usize) -> Vec<usize> {
    buffers
        .iter()
        .enumerate()
        .map(|(index, buffer)| {
            let extra = extra_slots.map_or(entry_total, |extra_slots| {
                ((extra_slots >> ((index * 6) % 60)) & 0x3F) as usize
            });
            buffer_size(
                buffer.reference.kind,
                buffer.counts.slot_count as usize,
                extra,
            )
        })
        .collect()
}

/// The kernel's view of `buffers`, each cut to its size for the call.
fn attach_buffers<'a>(buffers: &'a mut [TestBuffer], sizes: &[usize]) -> Vec<AncestorOutput<'a>> {
    buffers
        .iter_mut()
        .zip(sizes)
        .map(|(buffer, &size)| {
            let bytes = &mut buffer.bytes[..size];
            match buffer.reference.kind {
                TestBufferKind::Validity { threshold } => {
                    test_validity(buffer.reference.slot, threshold, bytes, buffer.counts)
                }
                TestBufferKind::Offsets { child } => test_offsets(
                    buffer.reference.slot,
                    child.definition_level,
                    bytes,
                    buffer.counts,
                ),
            }
        })
        .collect()
}

/// The 32-bit little-endian offsets of `bytes`.
fn read_offsets(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|offset| u32::from_le_bytes(*offset))
        .collect()
}

/// Checks a buffer's bytes and counts against its reference.
fn check_buffer(buffer: &TestBuffer) {
    let reference = &buffer.reference;
    let slot_count = buffer.counts.slot_count as usize;
    assert_eq!(slot_count, reference.slot_count());
    match reference.kind {
        TestBufferKind::Validity { .. } => {
            assert_eq!(buffer.counts.null_count, reference.null_count);
            for (index, &valid) in reference.validity.iter().enumerate() {
                let bit = (buffer.bytes[index / 8] >> (index % 8)) & 1 == 1;
                assert_eq!(bit, valid, "validity bit {index}");
            }
        }
        TestBufferKind::Offsets { .. } => {
            assert_eq!(buffer.counts.child_count, reference.child_count);
            let offsets = read_offsets(&buffer.bytes[..(slot_count + 1) * 4]);
            assert_eq!(offsets[..slot_count], reference.offsets[..]);
            assert_eq!(offsets[slot_count], reference.child_count);
        }
    }
}

const STREAM_FORMS: [StreamForm; 2] = [StreamForm::Hybrid, StreamForm::BitPacked];

/// The worked example: `optional group a (LIST) { repeated group list { optional
/// int32 element } }`, rows `[1, null]`, `null`, `[]`, `[2]`.
const EXAMPLE_LEVELS: [(u8, u8); 5] = [(0, 3), (1, 2), (0, 0), (0, 1), (0, 3)];

#[test]
fn a_full_buffer_and_the_offset_limit_stop_the_walk() {
    let schema = Schema::new(&[true], true);
    let repetition_input = encode_hybrid(&EXAMPLE_LEVELS.map(|entry| entry.0), 1, false);
    let definition_input = encode_hybrid(&EXAMPLE_LEVELS.map(|entry| entry.1), 2, false);
    let streams = LevelStreams {
        repetition: LevelStream {
            decoder: BitRleDecoder::new(),
            input: &repetition_input[..],
        },
        definition: LevelStream {
            decoder: ByteRleDecoder::new(2),
            input: &definition_input[..],
        },
    };
    let budget = WalkBudget {
        entry_count: 5,
        row_start_count: u32::MAX,
        leaf_slot_count: u32::MAX,
    };
    // Room for 2 offsets: the third row, entry 3, does not fit.
    let mut offsets = [0_u8; 12];
    let mut buffers = [test_offsets(
        schema.slot(0),
        2,
        &mut offsets,
        AncestorState::default(),
    )];
    let progress = walk_levels(&mut streams.clone(), schema.leaf(), budget, &mut buffers).unwrap();
    assert_eq!(progress.entry_count, 3);
    assert_eq!(progress.stop, WalkStop::BufferFull { index: 0 });
    assert_eq!(offsets, [0, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0]);
    // One child short of the limit: the second element does not fit.
    let mut limit_offsets = [0_u8; 24];
    let near_limit = AncestorState {
        child_count: OFFSET_MAX - 1,
        ..AncestorState::default()
    };
    let mut limit_buffers = [test_offsets(
        schema.slot(0),
        2,
        &mut limit_offsets,
        near_limit,
    )];
    let limit_progress = walk_levels(
        &mut streams.clone(),
        schema.leaf(),
        budget,
        &mut limit_buffers,
    )
    .unwrap();
    assert_eq!(limit_progress.entry_count, 1);
    assert_eq!(limit_progress.stop, WalkStop::OffsetsLimit { index: 0 });
    assert_eq!(ancestor_counts(&limit_buffers[0]).child_count, OFFSET_MAX);
    assert_eq!(
        limit_offsets[..8],
        [0xFE, 0xFF, 0xFF, 0x7F, 0xFF, 0xFF, 0xFF, 0x7F]
    );
}

#[test]
fn levels_above_their_maximum_are_errors() {
    let schema = Schema::new(&[true], true);
    let budget = WalkBudget {
        entry_count: 5,
        row_start_count: u32::MAX,
        leaf_slot_count: u32::MAX,
    };
    let out_of_range = |value| {
        Err(PageReadError::Rle(RleError::ValueOutOfRange {
            value,
            max: 3,
        }))
    };
    // A definition level of 4 in a 3-bit stream, as a repeated run and bit-packed.
    for packed_only in [false, true] {
        let definition_input = encode_hybrid(&[4; 8], 3, packed_only);
        let mut streams = LevelStreams {
            repetition: LevelStream {
                decoder: BitRleDecoder::new(),
                input: &[0x0A, 0x00][..],
            },
            definition: LevelStream {
                decoder: ByteRleDecoder::new(3),
                input: &definition_input[..],
            },
        };
        assert_eq!(
            walk_levels(&mut streams, schema.leaf(), budget, &mut []),
            out_of_range(4)
        );
    }
    // A repetition level of 2 or 3 where `R = 1`, in two-bit bit-planes (a whole
    // group of 8 is walked as planes) and repeated.
    let group_budget = WalkBudget {
        entry_count: 8,
        ..budget
    };
    for (levels, packed_only, value) in [
        ([0, 1, 3, 0, 0, 0, 0, 0], true, 3),
        ([0, 2, 0, 0, 0, 0, 0, 0], true, 2),
        ([2; 8], false, 2),
    ] {
        let repetition_input = encode_hybrid(&levels, 2, packed_only);
        let definition_input = encode_hybrid(&[0; 8], 3, false);
        let mut streams = LevelStreams {
            repetition: LevelStream {
                decoder: ByteRleDecoder::new(2),
                input: &repetition_input[..],
            },
            definition: LevelStream {
                decoder: ByteRleDecoder::new(3),
                input: &definition_input[..],
            },
        };
        assert_eq!(
            walk_levels(&mut streams, schema.leaf(), group_budget, &mut []),
            Err(PageReadError::Rle(RleError::ValueOutOfRange {
                value,
                max: 1
            }))
        );
    }
    // Deprecated `BIT_PACKED` definition levels above the maximum.
    let definition_input = pack_msb_u8(&[3, 4, 0, 0, 0], 3);
    let mut streams = LevelStreams {
        repetition: LevelStream {
            decoder: BitRleDecoder::new(),
            input: &[0x0A, 0x00][..],
        },
        definition: LevelStream {
            decoder: BitPackedMsb::new(&definition_input, 5, 3).unwrap(),
            input: &definition_input[..],
        },
    };
    assert_eq!(
        walk_levels(&mut streams, schema.leaf(), budget, &mut []),
        out_of_range(4)
    );
}

/// Repetition and definition levels: `consistent` ones as a writer stores nested
/// lists, else any in range. Each segment repeats one choice, so runs occur.
fn generate_levels(schema: &Schema, segments: &[(u8, u8, u32)], consistent: bool) -> Vec<(u8, u8)> {
    let repetition_level_max = schema.repetition_level_max();
    let definition_level_max = schema.definition_level_max;
    let mut levels = Vec::new();
    // The deepest list the last entry left open, non-empty: a next entry may
    // continue any list down to it.
    let mut open_depth = 0_u8;
    for &(repetition_seed, definition_seed, count) in segments {
        for _ in 0..count {
            let entry = if consistent {
                let repetition = repetition_seed % (open_depth + 1);
                // A list continued at depth `r` is present and non-empty down to it.
                let definition_min = schema.slot(repetition).definition_level;
                let definition =
                    definition_min + definition_seed % (definition_level_max - definition_min + 1);
                (repetition, definition)
            } else {
                (
                    repetition_seed % (repetition_level_max + 1),
                    definition_seed % (definition_level_max + 1),
                )
            };
            open_depth = (0..=repetition_level_max)
                .rev()
                .find(|&depth| entry.1 >= schema.slot(depth).definition_level)
                .unwrap_or(0);
            levels.push(entry);
        }
    }
    levels
}

fn arb_schema() -> impl Strategy<Value = Schema> {
    (prop::collection::vec(any::<bool>(), 1..=3), any::<bool>())
        .prop_map(|(optional_lists, optional_leaf)| Schema::new(&optional_lists, optional_leaf))
}

fn arb_case() -> impl Strategy<Value = WalkCase> {
    arb_schema().prop_flat_map(|schema| {
        let segments = prop::collection::vec((any::<u8>(), any::<u8>(), 1_u32..48), 0..24);
        let buffer_seed_list = prop::collection::vec(
            (any::<bool>(), any::<u8>(), any::<u8>(), any::<bool>()),
            0..6,
        );
        let calls = prop::collection::vec(
            (0_u32..8, 0_u32..96, any::<u64>()).prop_map(
                |(row_start_count, leaf_slot_count, extra_slots)| CallBudget {
                    row_start_count,
                    leaf_slot_count,
                    extra_slots,
                },
            ),
            1..8,
        );
        (
            Just(schema),
            segments,
            buffer_seed_list,
            calls,
            prop::sample::select(STREAM_FORMS.to_vec()),
            prop::sample::select(STREAM_FORMS.to_vec()),
            any::<bool>(),
        )
            .prop_map(
                |(
                    schema,
                    segments,
                    buffer_seeds,
                    calls,
                    repetition_form,
                    definition_form,
                    packed_only,
                )| {
                    let levels = generate_levels(&schema, &segments, true);
                    let repetition_level_max = schema.repetition_level_max();
                    // The leaf's validity always, then random validity at any depth
                    // and threshold, and offsets at any depth, some near the limit.
                    let mut buffers = vec![(
                        schema.leaf().slot,
                        TestBufferKind::Validity {
                            threshold: schema.definition_level_max,
                        },
                        0,
                    )];
                    for (is_validity, depth_seed, threshold_seed, near_limit) in buffer_seeds {
                        if is_validity {
                            let depth = depth_seed % (repetition_level_max + 1);
                            let threshold = threshold_seed % (schema.definition_level_max + 1);
                            buffers.push((
                                schema.slot(depth),
                                TestBufferKind::Validity { threshold },
                                0,
                            ));
                        } else {
                            let depth = depth_seed % repetition_level_max;
                            let child_count = if near_limit {
                                OFFSET_MAX - u32::from(threshold_seed % 64)
                            } else {
                                0
                            };
                            buffers.push((
                                schema.slot(depth),
                                TestBufferKind::Offsets {
                                    child: schema.slot(depth + 1),
                                },
                                child_count,
                            ));
                        }
                    }
                    WalkCase {
                        schema,
                        levels,
                        repetition_form,
                        definition_form,
                        packed_only,
                        buffers,
                        calls,
                    }
                },
            )
    })
}

proptest! {
    #[test]
    fn walks_resumed_across_calls_match_the_per_entry_reference(case in arb_case()) {
        run_case(&case);
    }
}

/// Reference oracle for [`append_offsets`] on a single 64-entry block.
fn reference_offsets_for_block(masks: OffsetMasks, base: u32) -> Vec<u32> {
    let mut out = Vec::new();
    let mut child_count = base;
    for bit in 0..64 {
        if (masks.parents >> bit) & 1 != 0 {
            out.push(child_count);
        }
        if (masks.children >> bit) & 1 != 0 {
            child_count += 1;
        }
    }
    out
}

#[test]
fn append_offsets_dense_and_mixed_split_half_cases() {
    let cases = [
        // 1-to-1 ramp (`parents == children`) with non-zero starting slot and child counts.
        (
            OffsetMasks {
                parents: 0x00FF_00AA_5555_0F0F,
                children: 0x00FF_00AA_5555_0F0F,
            },
            3_u32,
            100_u32,
        ),
        // General path: mixed empty, single, and multi-element lists with non-zero start.
        (
            OffsetMasks {
                parents: 0b1010_0101,
                children: 0b1111_0011,
            },
            2,
            10,
        ),
        // All-children-before-parents: dense children across both halves, unbalanced parent counts.
        (
            OffsetMasks {
                parents: 0x8000_0001_0010_0105,
                children: u64::MAX,
            },
            7_u32,
            40_u32,
        ),
        // All-children-before-parents with highest parent at bit 63 and bit 63 NOT a child.
        (
            OffsetMasks {
                parents: (1_u64 << 63) | (1_u64 << 32) | (1_u64 << 5) | 1,
                children: (1_u64 << 63) - 1,
            },
            0,
            12,
        ),
        // High-bit-only parent (bit 63) with all-children-before-parents.
        (
            OffsetMasks {
                parents: 1_u64 << 63,
                children: (1_u64 << 63) - 1,
            },
            2,
            100,
        ),
        // High-bit-only parent (bit 63) with sparse children (mixed path).
        (
            OffsetMasks {
                parents: 1_u64 << 63,
                children: 0x00FF_0000_F0F0_0001,
            },
            1,
            50,
        ),
        // Low-bit-only parent (bit 0) with sparse children above it.
        (
            OffsetMasks {
                parents: 1,
                children: 0xFFFF_0000_0000_0000,
            },
            3,
            9,
        ),
        // Mixed across 32-bit boundary: many low parents, few high parents.
        (
            OffsetMasks {
                parents: 0x0001_0000_AAAA_5555,
                children: 0xF0F0_0F0F_3333_CCCC,
            },
            4,
            200,
        ),
        // Mixed across 32-bit boundary: few low parents, many high parents.
        (
            OffsetMasks {
                parents: 0xDEAD_BEEF_0000_0003,
                children: 0x5555_AAAA_1234_5678,
            },
            0,
            0,
        ),
    ];

    for (masks, start_slot, base_child) in cases {
        let parent_count = masks.parents.count_ones();
        let child_count = masks.children.count_ones();
        let mut offsets = vec![0xEE_u8; (start_slot as usize + parent_count as usize + 1) * 4];
        let updated = append_offsets::<4>(
            &mut offsets,
            AncestorState {
                slot_count: start_slot,
                null_count: 0,
                child_count: base_child,
            },
            masks,
        );
        assert_eq!(updated.slot_count, start_slot + parent_count);
        assert_eq!(updated.child_count, base_child + child_count);
        let written =
            read_offsets(&offsets[start_slot as usize * 4..updated.slot_count as usize * 4]);
        assert_eq!(written, reference_offsets_for_block(masks, base_child));
    }
}

#[test]
fn append_validity_all_valid_all_null_and_mixed_sparse_slots() {
    use crate::primitives::BitCursor;

    let cases = [
        // All-valid sparse slots (valid has extra bits set outside slots).
        (
            ValidityMasks {
                slots: 0x8000_0010_0001_0105,
                valid: 0xFFFF_FFFF_FFFF_FFFF,
            },
            0_u32,
        ),
        // All-valid sparse slots (valid == slots exactly).
        (
            ValidityMasks {
                slots: 0x00F0_0000_0F00_000F,
                valid: 0x00F0_0000_0F00_000F,
            },
            5,
        ),
        // All-null sparse slots (valid has bits set only outside slots).
        (
            ValidityMasks {
                slots: 0x8000_0010_0001_0105,
                valid: !0x8000_0010_0001_0105,
            },
            3,
        ),
        // Mixed sparse slots across 64 bits.
        (
            ValidityMasks {
                slots: 0x8080_0101_5555_00FF,
                valid: 0x8000_0100_1111_00AA,
            },
            7,
        ),
        // Full 64-slot all-valid block.
        (
            ValidityMasks {
                slots: u64::MAX,
                valid: u64::MAX,
            },
            1,
        ),
        // Full 64-slot all-null block.
        (
            ValidityMasks {
                slots: u64::MAX,
                valid: 0,
            },
            2,
        ),
    ];

    for (masks, start_bit) in cases {
        let mut expected_bits = Vec::new();
        let mut expected_nulls = 0_u32;
        for bit in 0..64 {
            if (masks.slots >> bit) & 1 != 0 {
                let is_valid = (masks.valid >> bit) & 1 != 0;
                expected_bits.push(is_valid);
                expected_nulls += u32::from(!is_valid);
            }
        }
        let initial = AncestorState {
            slot_count: start_bit,
            null_count: 11,
            child_count: 0,
        };

        // Test both direct write (`None`) and streaming (`Some(&mut cursor)`).
        for use_cursor in [false, true] {
            let mut bitmap = vec![0xA5_u8; 16];
            let updated = if use_cursor {
                let mut cursor = BitCursor::new(&bitmap, start_bit as usize);
                let state = append_validity(Some(&mut cursor), &mut bitmap, initial, masks);
                cursor.finish(&mut bitmap);
                state
            } else {
                append_validity(None, &mut bitmap, initial, masks)
            };
            assert_eq!(
                updated.slot_count,
                start_bit + u32::try_from(expected_bits.len()).unwrap()
            );
            assert_eq!(updated.null_count, 11 + expected_nulls);
            for (i, &valid) in expected_bits.iter().enumerate() {
                let idx = start_bit as usize + i;
                let got = (bitmap[idx / 8] >> (idx % 8)) & 1 == 1;
                assert_eq!(got, valid, "bit {i} (use_cursor={use_cursor})");
            }
        }
    }
}

/// Deterministic synthetic Dremel-consistent `(rep, def)` levels for a single optional
/// list of optional elements: mixes null lists, empty lists, multi-element continuations,
/// and null elements.
fn synthetic_list_levels(count: usize, list_period: usize) -> Vec<(u8, u8)> {
    let mut levels = Vec::with_capacity(count);
    let mut row = 0_usize;
    while levels.len() < count {
        match row % 4 {
            0 => levels.push((0, 0)),
            1 => levels.push((0, 1)),
            _ => {
                let first_def = 2 + u8::try_from(row % 2).unwrap();
                levels.push((0, first_def));
                for elem in 1..list_period {
                    if levels.len() == count {
                        break;
                    }
                    let def = 2 + u8::try_from((row + elem) % 2).unwrap();
                    levels.push((1, def));
                }
            }
        }
        row += 1;
    }
    levels
}

fn assert_validity_bitmap_matches(
    bitmap: &[u8],
    bit_offset: usize,
    levels: &[(u8, u8)],
    slot: SlotLevel,
    threshold: u8,
    expected_counts: Option<AncestorState>,
) {
    let mut expected = Vec::new();
    let mut expected_nulls = 0_u32;
    for &entry in levels {
        if opens(entry, slot) {
            let valid = entry.1 >= threshold;
            expected.push(valid);
            expected_nulls += u32::from(!valid);
        }
    }
    if let Some(counts) = expected_counts {
        assert_eq!(counts.slot_count as usize, expected.len());
        assert_eq!(counts.null_count, expected_nulls);
    }
    for (i, &valid) in expected.iter().enumerate() {
        let bit_idx = bit_offset + i;
        let got = (bitmap[bit_idx / 8] >> (bit_idx % 8)) & 1 == 1;
        assert_eq!(got, valid, "bit {i}");
    }
}

#[test]
fn persistent_validity_cursors_flush_across_blocks_stops_and_overflow_ancestors() {
    // 10 validity ancestors (> INLINE_ANCESTOR_CURSORS == 8) interleaved with an offsets
    // buffer, plus a leaf validity bitmap, over > 2 full 64-entry blocks.
    let schema = Schema::new(&[true], true);
    let levels = synthetic_list_levels(170, 3);
    let rep_input = encode_hybrid(&levels.iter().map(|e| e.0).collect::<Vec<_>>(), 1, true);
    let def_input = encode_hybrid(&levels.iter().map(|e| e.1).collect::<Vec<_>>(), 2, true);

    let mut leaf_bitmap = vec![0xAA_u8; 32];
    let mut ancestor_bitmaps = vec![vec![0x55_u8; 32]; 10];
    let mut offsets_bytes = vec![0_u8; 1024];
    let mut streams = LevelStreams {
        repetition: LevelStream {
            decoder: BitRleDecoder::new(),
            input: &rep_input[..],
        },
        definition: LevelStream {
            decoder: ByteRleDecoder::new(2),
            input: &def_input[..],
        },
    };

    let mut leaf_offset = 3_u32;
    let mut ancestor_counts_vec = vec![AncestorState::default(); 10];
    let mut offsets_counts = AncestorState::default();
    // Call 1 stops mid-block at RowBudget (38 rows = 74 entries); Call 2 finishes.
    for (budget_rows, remaining, expected_entries, expected_stop) in [
        (38_u32, 170_u32, 74_u32, WalkStop::RowBudget),
        (u32::MAX, 96_u32, 96_u32, WalkStop::EntriesExhausted),
    ] {
        let mut buffers: Vec<AncestorOutput<'_>> = ancestor_bitmaps
            .iter_mut()
            .zip(&ancestor_counts_vec)
            .enumerate()
            .map(|(i, (bitmap, &counts))| {
                let threshold = u8::try_from((i % 3) + 1).unwrap();
                let depth = u8::from(i % 2 == 1);
                test_validity(schema.slot(depth), threshold, bitmap, counts)
            })
            .collect();
        buffers.insert(
            2,
            test_offsets(schema.slot(0), 2, &mut offsets_bytes, offsets_counts),
        );
        let progress = walk_levels_with(
            &mut streams,
            schema.leaf(),
            WalkBudget {
                entry_count: remaining,
                row_start_count: budget_rows,
                leaf_slot_count: u32::MAX,
            },
            Some(LeafValidity {
                bitmap: &mut leaf_bitmap,
                bit_offset: leaf_offset,
            }),
            &mut buffers,
        )
        .unwrap();
        assert_eq!(progress.stop, expected_stop);
        assert_eq!(progress.entry_count, expected_entries);
        leaf_offset += progress.leaf_slot_count;
        let mut v_idx = 0;
        for buf in &buffers {
            if matches!(buf.kind, AncestorKind::Offsets { .. }) {
                offsets_counts = ancestor_counts(buf);
            } else {
                ancestor_counts_vec[v_idx] = ancestor_counts(buf);
                v_idx += 1;
            }
        }
    }

    assert_validity_bitmap_matches(
        &leaf_bitmap,
        3,
        &levels,
        schema.leaf().slot,
        schema.definition_level_max,
        None,
    );
    for (anc_idx, (bitmap, &counts)) in ancestor_bitmaps
        .iter()
        .zip(&ancestor_counts_vec)
        .enumerate()
    {
        let threshold = u8::try_from((anc_idx % 3) + 1).unwrap();
        let depth = u8::from(anc_idx % 2 == 1);
        assert_validity_bitmap_matches(
            bitmap,
            0,
            &levels,
            schema.slot(depth),
            threshold,
            Some(counts),
        );
    }
}

#[test]
fn persistent_validity_cursors_flush_before_returning_error() {
    let schema = Schema::new(&[true], true);
    let levels = synthetic_list_levels(100, 3);
    let rep_input = encode_hybrid(&levels.iter().map(|e| e.0).collect::<Vec<_>>(), 1, true);
    let short_def = encode_hybrid(
        &levels[..64].iter().map(|e| e.1).collect::<Vec<_>>(),
        2,
        true,
    );
    let mut streams = LevelStreams {
        repetition: LevelStream {
            decoder: BitRleDecoder::new(),
            input: &rep_input[..],
        },
        definition: LevelStream {
            decoder: ByteRleDecoder::new(2),
            input: &short_def[..],
        },
    };
    let mut err_leaf = vec![0_u8; 32];
    let mut err_anc = vec![0_u8; 32];
    let mut err_buffers = [test_validity(
        schema.slot(0),
        1,
        &mut err_anc,
        AncestorState::default(),
    )];
    let err = walk_levels_with(
        &mut streams,
        schema.leaf(),
        WalkBudget {
            entry_count: 100,
            row_start_count: u32::MAX,
            leaf_slot_count: u32::MAX,
        },
        Some(LeafValidity {
            bitmap: &mut err_leaf,
            bit_offset: 0,
        }),
        &mut err_buffers,
    );
    assert_eq!(err, Err(PageReadError::Rle(RleError::UnexpectedEof)));
    let err_anc_counts = ancestor_counts(&err_buffers[0]);
    // First 64-entry block's bits were accumulated and must be flushed before returning.
    assert_validity_bitmap_matches(
        &err_anc,
        0,
        &levels[..64],
        schema.slot(0),
        1,
        Some(err_anc_counts),
    );
    assert_validity_bitmap_matches(
        &err_leaf,
        0,
        &levels[..64],
        schema.leaf().slot,
        schema.definition_level_max,
        None,
    );
}

/// Wrapper recording every `fill_block` count and whether `ByteRleDecoder` was
/// aligned (`bit_packed_align_hint() == 0`) at entry.
#[derive(Clone, Copy)]
struct RecordingByteSource {
    inner: ByteRleDecoder,
    block_count: usize,
    unaligned_blocks: usize,
    first_block_size: u32,
}

impl LevelSource for RecordingByteSource {
    fn fill_block(
        &mut self,
        input: &[u8],
        count: u32,
        level_max: u8,
        block: &mut LevelBlock,
    ) -> Result<(), RleError> {
        if self.block_count == 0 {
            self.first_block_size = count;
        }
        if self.inner.bit_packed_align_hint() != 0 {
            self.unaligned_blocks += 1;
        }
        self.block_count += 1;
        self.inner.fill_block(input, count, level_max, block)
    }

    fn bit_packed_align_hint(&self) -> u32 {
        self.inner.bit_packed_align_hint()
    }
}

#[test]
fn unaligned_two_bit_walk_realigns_to_group_boundary() {
    let schema = Schema::new(&[true], true);
    let levels = synthetic_list_levels(200, 5);
    let rep_input = encode_hybrid(&levels.iter().map(|e| e.0).collect::<Vec<_>>(), 1, true);
    let def_input = encode_hybrid(&levels.iter().map(|e| e.1).collect::<Vec<_>>(), 2, true);
    let mut streams = LevelStreams {
        repetition: LevelStream {
            decoder: BitRleDecoder::new(),
            input: &rep_input[..],
        },
        definition: LevelStream {
            decoder: RecordingByteSource {
                inner: ByteRleDecoder::new(2),
                block_count: 0,
                unaligned_blocks: 0,
                first_block_size: 0,
            },
            input: &def_input[..],
        },
    };

    // Batch 1: take 13 entries (`13 % 8 == 5`), leaving `offset == 5` (`align_hint == 3`).
    let mut leaf_bitmap = vec![0_u8; 32];
    let mut offsets = vec![0_u8; 1024];
    let mut buffers = [test_offsets(
        schema.slot(0),
        2,
        &mut offsets,
        AncestorState::default(),
    )];
    let p1 = walk_levels_with(
        &mut streams,
        schema.leaf(),
        WalkBudget {
            entry_count: 13,
            row_start_count: u32::MAX,
            leaf_slot_count: u32::MAX,
        },
        Some(LeafValidity {
            bitmap: &mut leaf_bitmap,
            bit_offset: 0,
        }),
        &mut buffers,
    )
    .unwrap();
    assert_eq!(p1.entry_count, 13);
    assert_eq!(streams.definition.decoder.bit_packed_align_hint(), 3);

    // Batch 2: reset counters and take the remaining 187 entries (`3 + 64 + 64 + 56`).
    streams.definition.decoder.block_count = 0;
    streams.definition.decoder.unaligned_blocks = 0;
    streams.definition.decoder.first_block_size = 0;
    let p2 = walk_levels_with(
        &mut streams,
        schema.leaf(),
        WalkBudget {
            entry_count: 187,
            row_start_count: u32::MAX,
            leaf_slot_count: u32::MAX,
        },
        Some(LeafValidity {
            bitmap: &mut leaf_bitmap,
            bit_offset: p1.leaf_slot_count,
        }),
        &mut buffers,
    )
    .unwrap();
    assert_eq!(p2.entry_count, 187);
    // Only the 3-entry aligning block ran unaligned; all subsequent 64-entry blocks
    // started at `offset == 0`.
    assert_eq!(streams.definition.decoder.first_block_size, 3);
    assert_eq!(streams.definition.decoder.unaligned_blocks, 1);
    assert_eq!(streams.definition.decoder.block_count, 4);
    assert_eq!(streams.definition.decoder.bit_packed_align_hint(), 0);
    assert_validity_bitmap_matches(
        &leaf_bitmap,
        0,
        &levels,
        schema.leaf().slot,
        schema.definition_level_max,
        None,
    );
}

#[test]
fn bulk_repeated_runs_match_reference_oracle() {
    let schema = Schema::new(&[true], true);
    let buffers = vec![
        (
            schema.leaf().slot,
            TestBufferKind::Validity {
                threshold: schema.definition_level_max,
            },
            0,
        ),
        (schema.slot(0), TestBufferKind::Validity { threshold: 1 }, 0),
        (
            schema.slot(0),
            TestBufferKind::Offsets {
                child: schema.slot(1),
            },
            0,
        ),
    ];
    let unlimited = vec![CallBudget {
        row_start_count: u32::MAX,
        leaf_slot_count: u32::MAX,
        extra_slots: u64::MAX,
    }];

    // 1. Long single-list repeated run: 1 row start + 10,000 continuations (`rep = 1, def = 3`).
    let mut single_list = Vec::with_capacity(10_001);
    single_list.push((0, 3));
    single_list.resize(10_001, (1, 3));
    run_case(&WalkCase {
        schema: schema.clone(),
        levels: single_list,
        repetition_form: StreamForm::Hybrid,
        definition_form: StreamForm::Hybrid,
        packed_only: false,
        buffers: buffers.clone(),
        calls: unlimited.clone(),
    });

    // 2. Long all-null (`rep = 0, def = 0`) and all-empty (`rep = 0, def = 1`) list runs.
    for def in [0_u8, 1_u8] {
        run_case(&WalkCase {
            schema: schema.clone(),
            levels: vec![(0, def); 10_000],
            repetition_form: StreamForm::Hybrid,
            definition_form: StreamForm::Hybrid,
            packed_only: false,
            buffers: buffers.clone(),
            calls: unlimited.clone(),
        });
    }

    // 3. Long 1-element list run (`rep = 0, def = 3`), including null-element variant (`def = 2`).
    for def in [2_u8, 3_u8] {
        run_case(&WalkCase {
            schema: schema.clone(),
            levels: vec![(0, def); 10_000],
            repetition_form: StreamForm::Hybrid,
            definition_form: StreamForm::Hybrid,
            packed_only: false,
            buffers: buffers.clone(),
            calls: unlimited.clone(),
        });
    }
}

fn assert_bulk_matches_packed(
    schema: &Schema,
    levels: &[(u8, u8)],
    budget: WalkBudget,
    val_cap_bytes: usize,
    off_cap_bytes: usize,
    initial_child: u32,
) -> WalkProgress {
    let mut results = Vec::new();
    for packed_only in [false, true] {
        let rep_in = encode_hybrid(
            &levels.iter().map(|e| e.0).collect::<Vec<_>>(),
            1,
            packed_only,
        );
        let def_in = encode_hybrid(
            &levels.iter().map(|e| e.1).collect::<Vec<_>>(),
            2,
            packed_only,
        );
        let mut streams = LevelStreams {
            repetition: LevelStream {
                decoder: BitRleDecoder::new(),
                input: &rep_in[..],
            },
            definition: LevelStream {
                decoder: ByteRleDecoder::new(2),
                input: &def_in[..],
            },
        };
        let mut leaf_bitmap = vec![0xA5_u8; 128];
        let mut anc_bitmap = vec![0x5A_u8; val_cap_bytes];
        let mut anc_offsets = vec![0_u8; off_cap_bytes];
        let mut buffers = [
            test_validity(schema.slot(0), 1, &mut anc_bitmap, AncestorState::default()),
            test_offsets(
                schema.slot(0),
                2,
                &mut anc_offsets,
                AncestorState {
                    slot_count: u32::from(initial_child > 0),
                    child_count: initial_child,
                    ..AncestorState::default()
                },
            ),
        ];
        let progress = walk_levels_with(
            &mut streams,
            schema.leaf(),
            budget,
            Some(LeafValidity {
                bitmap: &mut leaf_bitmap,
                bit_offset: 3,
            }),
            &mut buffers,
        )
        .unwrap();
        let counts: Vec<AncestorState> = buffers.iter().map(ancestor_counts).collect();
        results.push((progress, counts, leaf_bitmap, anc_bitmap, anc_offsets));
    }
    assert_eq!(results[0].0, results[1].0);
    assert_eq!(results[0].1, results[1].1);
    assert_eq!(results[0].2, results[1].2);
    assert_eq!(results[0].3, results[1].3);
    assert_eq!(results[0].4, results[1].4);
    results[0].0
}

#[test]
fn bulk_repeated_runs_respect_budgets_and_stop_precedence() {
    let schema = Schema::new(&[true], true);
    let run_len = 500_u32;
    let one_elem = vec![(0_u8, 3_u8); run_len as usize];
    let long_list = vec![(1_u8, 3_u8); run_len as usize];

    let cases = [
        // RowBudget stop mid-run.
        (
            &one_elem[..],
            WalkBudget {
                entry_count: run_len,
                row_start_count: 137,
                leaf_slot_count: u32::MAX,
            },
            128_usize,
            4096_usize,
            0_u32,
            137_u32,
            WalkStop::RowBudget,
        ),
        // LeafSlotsFull stop mid-run.
        (
            &one_elem[..],
            WalkBudget {
                entry_count: run_len,
                row_start_count: u32::MAX,
                leaf_slot_count: 120,
            },
            128,
            4096,
            0,
            120,
            WalkStop::LeafSlotsFull,
        ),
        // Precedence tie: RowBudget == LeafSlotsFull == 100 -> RowBudget wins.
        (
            &one_elem[..],
            WalkBudget {
                entry_count: run_len,
                row_start_count: 100,
                leaf_slot_count: 100,
            },
            128,
            4096,
            0,
            100,
            WalkStop::RowBudget,
        ),
        // Ancestor validity BufferFull (10 bytes = 80 bits).
        (
            &one_elem[..],
            WalkBudget {
                entry_count: run_len,
                row_start_count: u32::MAX,
                leaf_slot_count: u32::MAX,
            },
            10,
            4096,
            0,
            80,
            WalkStop::BufferFull { index: 0 },
        ),
        // Ancestor offsets BufferFull (101 * 4 bytes = 100 slots).
        (
            &one_elem[..],
            WalkBudget {
                entry_count: run_len,
                row_start_count: u32::MAX,
                leaf_slot_count: u32::MAX,
            },
            128,
            101 * 4,
            0,
            100,
            WalkStop::BufferFull { index: 1 },
        ),
        // Ancestor OffsetsLimit on long continuation run (`rep = 1, def = 3`).
        (
            &long_list[..],
            WalkBudget {
                entry_count: run_len,
                row_start_count: u32::MAX,
                leaf_slot_count: u32::MAX,
            },
            128,
            4096,
            OFFSET_MAX - 95,
            95,
            WalkStop::OffsetsLimit { index: 1 },
        ),
    ];

    for (levels, budget, val_cap, off_cap, init_child, expected_entries, expected_stop) in cases {
        let progress =
            assert_bulk_matches_packed(&schema, levels, budget, val_cap, off_cap, init_child);
        assert_eq!(progress.entry_count, expected_entries);
        assert_eq!(progress.stop, expected_stop);
    }
}

#[test]
fn bulk_repeated_runs_reject_invalid_levels() {
    let schema = Schema::new(&[true], true);
    let budget = WalkBudget {
        entry_count: 128,
        row_start_count: u32::MAX,
        leaf_slot_count: u32::MAX,
    };

    // Invalid repeated definition level (`4 > 3`) in a long (>= 64) repeated run.
    let valid_rep = encode_hybrid(&[0_u8; 128], 1, false);
    let bad_def = encode_hybrid(&[4_u8; 128], 3, false);
    let mut def_err_streams = LevelStreams {
        repetition: LevelStream {
            decoder: BitRleDecoder::new(),
            input: &valid_rep[..],
        },
        definition: LevelStream {
            decoder: ByteRleDecoder::new(3),
            input: &bad_def[..],
        },
    };
    assert_eq!(
        walk_levels(&mut def_err_streams, schema.leaf(), budget, &mut []),
        Err(PageReadError::Rle(RleError::ValueOutOfRange {
            value: 4,
            max: 3
        }))
    );

    // Invalid repeated repetition level (`2 > 1`) in a long (>= 64) repeated run.
    let bad_rep = encode_hybrid(&[2_u8; 128], 2, false);
    let valid_def = encode_hybrid(&[3_u8; 128], 2, false);
    let mut rep_err_streams = LevelStreams {
        repetition: LevelStream {
            decoder: ByteRleDecoder::new(2),
            input: &bad_rep[..],
        },
        definition: LevelStream {
            decoder: ByteRleDecoder::new(2),
            input: &valid_def[..],
        },
    };
    assert_eq!(
        walk_levels(&mut rep_err_streams, schema.leaf(), budget, &mut []),
        Err(PageReadError::Rle(RleError::ValueOutOfRange {
            value: 2,
            max: 1
        }))
    );
}

#[test]
fn bulk_repeated_runs_handle_page_levels_constants_and_overflow_ancestors() {
    use super::super::levels::{PageLevels, RepetitionLevels};
    use crate::page::LevelsEncoding;

    let schema = Schema::new(&[true], true);
    let count = 1_000_u32;
    let rep_input = encode_hybrid(&vec![0_u8; count as usize], 1, false);
    let rep = RepetitionLevels::new(&rep_input, LevelsEncoding::Rle, 1, count).unwrap();
    let def = PageLevels::AllValid;

    // 10 validity ancestors (> INLINE_ANCESTOR_CURSORS == 8) to exercise both
    // BitCursor::push_repeated and the fill_bits fallback.
    let mut bitmaps = vec![vec![0_u8; 200]; 10];
    let mut leaf_bitmap = vec![0_u8; 200];
    let mut buffers: Vec<AncestorOutput<'_>> = bitmaps
        .iter_mut()
        .enumerate()
        .map(|(i, bitmap)| {
            let threshold = u8::try_from((i % 3) + 1).unwrap();
            test_validity(schema.slot(0), threshold, bitmap, AncestorState::default())
        })
        .collect();
    let mut streams = LevelStreams {
        repetition: LevelStream {
            decoder: rep,
            input: &rep_input[..],
        },
        definition: LevelStream {
            decoder: def,
            input: &[][..],
        },
    };
    let progress = walk_levels_with(
        &mut streams,
        schema.leaf(),
        WalkBudget {
            entry_count: count,
            row_start_count: u32::MAX,
            leaf_slot_count: u32::MAX,
        },
        Some(LeafValidity {
            bitmap: &mut leaf_bitmap,
            bit_offset: 5,
        }),
        &mut buffers,
    )
    .unwrap();
    assert_eq!(progress.entry_count, count);
    assert_eq!(progress.row_start_count, count);
    assert_eq!(progress.leaf_slot_count, count);
    assert_eq!(progress.value_count, count);
    assert_eq!(progress.stop, WalkStop::EntriesExhausted);

    let expected_levels = vec![(0_u8, 3_u8); count as usize];
    assert_validity_bitmap_matches(
        &leaf_bitmap,
        5,
        &expected_levels,
        schema.leaf().slot,
        schema.definition_level_max,
        None,
    );
    for (i, buf) in buffers.iter().enumerate() {
        let counts = ancestor_counts(buf);
        assert_eq!(counts.slot_count, count);
        assert_eq!(counts.null_count, 0);
        let threshold = u8::try_from((i % 3) + 1).unwrap();
        assert_validity_bitmap_matches(
            buf.buffer,
            0,
            &expected_levels,
            schema.slot(0),
            threshold,
            Some(counts),
        );
    }
}

/// Runs `walk_levels` on `levels` under `schema` with either all repeated-ancestor
/// `Offsets` buffers attached (`with_offsets = true`) or no ancestor buffers.
fn walk_for_consistency(
    schema: &Schema,
    levels: &[(u8, u8)],
    packed_only: bool,
    with_offsets: bool,
    budget: WalkBudget,
) -> Result<(WalkProgress, Vec<Vec<u32>>), PageReadError> {
    let rep_max = schema.repetition_level_max();
    let rep_width = bit_width_for_max(rep_max);
    let def_width = bit_width_for_max(schema.definition_level_max);
    let rep_levels: Vec<u8> = levels.iter().map(|entry| entry.0).collect();
    let def_levels: Vec<u8> = levels.iter().map(|entry| entry.1).collect();
    let rep_input = encode_hybrid(&rep_levels, rep_width, packed_only);
    let def_input = encode_hybrid(&def_levels, def_width, packed_only);

    let depth_count = usize::from(rep_max);
    let mut offset_bytes = if with_offsets {
        vec![vec![0_u8; (levels.len() + 2) * 4]; depth_count]
    } else {
        Vec::new()
    };
    let mut buffers: Vec<AncestorOutput<'_>> = offset_bytes
        .iter_mut()
        .enumerate()
        .map(|(parent_depth, bytes)| {
            let parent_depth = u8::try_from(parent_depth).unwrap();
            test_offsets(
                schema.slot(parent_depth),
                schema.slot(parent_depth + 1).definition_level,
                bytes,
                AncestorState::default(),
            )
        })
        .collect();

    let progress = match (rep_width, def_width) {
        (1, 1) => {
            let mut streams = LevelStreams {
                repetition: LevelStream {
                    decoder: BitRleDecoder::new(),
                    input: &rep_input[..],
                },
                definition: LevelStream {
                    decoder: BitRleDecoder::new(),
                    input: &def_input[..],
                },
            };
            walk_levels(&mut streams, schema.leaf(), budget, &mut buffers)?
        }
        (1, _) => {
            let mut streams = LevelStreams {
                repetition: LevelStream {
                    decoder: BitRleDecoder::new(),
                    input: &rep_input[..],
                },
                definition: LevelStream {
                    decoder: ByteRleDecoder::new(def_width),
                    input: &def_input[..],
                },
            };
            walk_levels(&mut streams, schema.leaf(), budget, &mut buffers)?
        }
        (_, 1) => {
            let mut streams = LevelStreams {
                repetition: LevelStream {
                    decoder: ByteRleDecoder::new(rep_width),
                    input: &rep_input[..],
                },
                definition: LevelStream {
                    decoder: BitRleDecoder::new(),
                    input: &def_input[..],
                },
            };
            walk_levels(&mut streams, schema.leaf(), budget, &mut buffers)?
        }
        (_, _) => {
            let mut streams = LevelStreams {
                repetition: LevelStream {
                    decoder: ByteRleDecoder::new(rep_width),
                    input: &rep_input[..],
                },
                definition: LevelStream {
                    decoder: ByteRleDecoder::new(def_width),
                    input: &def_input[..],
                },
            };
            walk_levels(&mut streams, schema.leaf(), budget, &mut buffers)?
        }
    };

    let slot_counts: Vec<usize> = buffers
        .iter()
        .map(|buf| ancestor_counts(buf).slot_count as usize)
        .collect();
    drop(buffers);
    let decoded_offsets = offset_bytes
        .iter()
        .zip(slot_counts)
        .map(|(bytes, slots)| read_offsets(&bytes[..(slots + 1) * 4]))
        .collect();
    Ok((progress, decoded_offsets))
}

#[test]
fn dremel_invalid_list_of_list_levels_return_levels_invalid() {
    // `List<List<Int32>>`: D_1 = 2, D_2 = 4, D_max = 5.
    let schema = Schema::new(&[true, true], true);

    // Short invalid sequences violating Rule A or Rule B at depth 2 (checked both with
    // and without ancestor offset buffers, and in both bit-packed and RLE forms).
    let invalid_depth2_cases: Vec<Vec<(u8, u8)>> = vec![
        // Bug #4: NULL outer list followed by orphan inner-list continuation.
        vec![(0, 0), (2, 5)],
        vec![(0, 0), (2, 5), (0, 5)],
        // Outer list with NULL inner list `[null]` followed by `rep = 2`.
        vec![(0, 2), (2, 5)],
        // Outer list with empty inner list `[[]]` followed by `rep = 2`.
        vec![(0, 3), (2, 5)],
        // Rule A at depth 2: `rep = 2` requires `def >= 4`.
        vec![(0, 5), (2, 2)],
        vec![(0, 5), (2, 3)],
        // Block-boundary violation: entry 63 is `(0, 0)` (bit 63 of block 0), entry 64
        // is `(2, 5)` (bit 0 of block 1).
        {
            let mut v = vec![(0, 5), (2, 5)];
            v.resize(64, (0, 0));
            v.push((2, 5));
            v
        },
        // >=64-entry RLE repeated-run path after a single `(0, 0)` entry.
        {
            let mut v = vec![(0, 0)];
            v.resize(81, (2, 5));
            v
        },
        // >=64-entry RLE repeated-run `(0, 0)` directly into >=64-entry RLE `(2, 5)`.
        {
            let mut v = vec![(0, 0); 80];
            v.resize(160, (2, 5));
            v
        },
    ];

    for levels in &invalid_depth2_cases {
        let budget = WalkBudget {
            entry_count: u32::try_from(levels.len()).unwrap(),
            row_start_count: u32::MAX,
            leaf_slot_count: u32::MAX,
        };
        for packed_only in [false, true] {
            for with_offsets in [false, true] {
                assert_eq!(
                    walk_for_consistency(&schema, levels, packed_only, with_offsets, budget),
                    Err(PageReadError::LevelsInvalid),
                    "levels={levels:?} packed_only={packed_only} with_offsets={with_offsets}"
                );
            }
        }
    }

    // Rule A/B violations at outer depth 1 (`D_1 = 2`) when ancestor offsets are attached.
    let invalid_depth1_cases: Vec<Vec<(u8, u8)>> = vec![
        vec![(0, 0), (1, 5)],
        vec![(0, 1), (1, 5)],
        vec![(0, 5), (1, 0)],
        vec![(0, 5), (1, 1)],
        // Direct repeated-run orphan child with `slot_count == 0`.
        vec![(2, 5); 80],
    ];
    for levels in &invalid_depth1_cases {
        let budget = WalkBudget {
            entry_count: u32::try_from(levels.len()).unwrap(),
            row_start_count: u32::MAX,
            leaf_slot_count: u32::MAX,
        };
        for packed_only in [false, true] {
            assert_eq!(
                walk_for_consistency(&schema, levels, packed_only, true, budget),
                Err(PageReadError::LevelsInvalid),
                "levels={levels:?} packed_only={packed_only}"
            );
        }
    }

    // Even when `leaf_slot_count == 0` would cut right before `(2, 5)`, `(0, 0) -> (2, 5)`
    // is rejected before returning `WalkStop::LeafSlotsFull`.
    let zero_leaf_budget = WalkBudget {
        entry_count: 2,
        row_start_count: u32::MAX,
        leaf_slot_count: 0,
    };
    assert_eq!(
        walk_for_consistency(&schema, &[(0, 0), (2, 5)], false, true, zero_leaf_budget),
        Err(PageReadError::LevelsInvalid)
    );
}

#[test]
fn dremel_invalid_single_list_levels_return_levels_invalid() {
    // `List<Int32>`: D_1 = 2, D_max = 3.
    let schema = Schema::new(&[true], true);
    let invalid_cases: Vec<Vec<(u8, u8)>> = vec![
        vec![(0, 0), (1, 3)],
        vec![(0, 1), (1, 3)],
        vec![(0, 0), (1, 2)],
        vec![(0, 1), (1, 2)],
        vec![(0, 3), (1, 0)],
        vec![(0, 3), (1, 1)],
        // Repeated-run `(0, 0)` into repeated-run `(1, 3)`.
        {
            let mut v = vec![(0, 0); 80];
            v.resize(160, (1, 3));
            v
        },
        // Rule A failure in repeated-run path: `(0, 3)` followed by 80x `(1, 1)`.
        {
            let mut v = vec![(0, 3); 80];
            v.resize(160, (1, 1));
            v
        },
    ];

    for levels in &invalid_cases {
        let budget = WalkBudget {
            entry_count: u32::try_from(levels.len()).unwrap(),
            row_start_count: u32::MAX,
            leaf_slot_count: u32::MAX,
        };
        for packed_only in [false, true] {
            for with_offsets in [false, true] {
                assert_eq!(
                    walk_for_consistency(&schema, levels, packed_only, with_offsets, budget),
                    Err(PageReadError::LevelsInvalid),
                    "levels={levels:?} packed_only={packed_only} with_offsets={with_offsets}"
                );
            }
        }
    }
}

#[test]
fn dremel_valid_complex_nested_lists_and_mid_row_resumes() {
    // `List<List<Int32>>`: D_1 = 2, D_2 = 4, D_max = 5.
    // Rows:
    //   0: [[1, 2], [3]]      -> (0,5), (2,5), (1,5)
    //   1: [null, [1]]        -> (0,2), (1,5)
    //   2: [[], [1]]          -> (0,3), (1,5)
    //   3: [[null], []]       -> (0,4), (1,3)
    //   4: []                 -> (0,1)
    //   5: null               -> (0,0)
    //   6: [[]]               -> (0,3)
    //   7: [null]             -> (0,2)
    //   8: [[1, null, 2], []] -> (0,5), (2,4), (2,5), (1,3)
    let schema = Schema::new(&[true, true], true);
    let levels = vec![
        (0, 5),
        (2, 5),
        (1, 5),
        (0, 2),
        (1, 5),
        (0, 3),
        (1, 5),
        (0, 4),
        (1, 3),
        (0, 1),
        (0, 0),
        (0, 3),
        (0, 2),
        (0, 5),
        (2, 4),
        (2, 5),
        (1, 3),
    ];

    let buffers = vec![
        (
            schema.leaf().slot,
            TestBufferKind::Validity {
                threshold: schema.definition_level_max,
            },
            0,
        ),
        (schema.slot(0), TestBufferKind::Validity { threshold: 1 }, 0),
        (schema.slot(1), TestBufferKind::Validity { threshold: 3 }, 0),
        (
            schema.slot(0),
            TestBufferKind::Offsets {
                child: schema.slot(1),
            },
            0,
        ),
        (
            schema.slot(1),
            TestBufferKind::Offsets {
                child: schema.slot(2),
            },
            0,
        ),
    ];

    // Single-call full walk, plus multi-batch and mid-row OutputFull / LeafSlotsFull /
    // BufferFull resume budgets (resuming on both `rep = 1` and `rep = 2`).
    for calls in [
        vec![CallBudget {
            row_start_count: u32::MAX,
            leaf_slot_count: u32::MAX,
            extra_slots: u64::MAX,
        }],
        vec![CallBudget {
            row_start_count: 1,
            leaf_slot_count: u32::MAX,
            extra_slots: u64::MAX,
        }],
        vec![CallBudget {
            row_start_count: u32::MAX,
            leaf_slot_count: 1,
            extra_slots: u64::MAX,
        }],
        vec![CallBudget {
            row_start_count: 2,
            leaf_slot_count: 2,
            extra_slots: 0x0410_4104_1041_0410,
        }],
    ] {
        for packed_only in [false, true] {
            run_case(&WalkCase {
                schema: schema.clone(),
                levels: levels.clone(),
                repetition_form: StreamForm::Hybrid,
                definition_form: StreamForm::Hybrid,
                packed_only,
                buffers: buffers.clone(),
                calls: calls.clone(),
            });
        }
    }

    // Verify exact expected outer and inner offsets directly.
    let budget = WalkBudget {
        entry_count: u32::try_from(levels.len()).unwrap(),
        row_start_count: u32::MAX,
        leaf_slot_count: u32::MAX,
    };
    let (progress, offsets) = walk_for_consistency(&schema, &levels, false, true, budget).unwrap();
    assert_eq!(progress.row_start_count, 9);
    assert_eq!(progress.leaf_slot_count, 9);
    assert_eq!(offsets[0], vec![0, 2, 4, 6, 8, 8, 8, 9, 10, 12]);
    assert_eq!(offsets[1], vec![0, 2, 3, 3, 4, 4, 5, 6, 6, 6, 6, 9, 9]);
}

#[test]
fn dremel_deep_nested_schema_exceeds_inline_constraints() {
    // 10 nested optional lists (`R = 10 > INLINE_DEPTH_CONSTRAINTS = 8`) exercises the
    // heap spill path of `LevelValidator`.
    let schema = Schema::new(&[true; 10], true);
    let d_max = schema.definition_level_max; // 21
    let d_10 = schema.slot(10).definition_level; // 20

    let valid = vec![(0, d_max), (10, d_10), (5, d_max), (1, d_max)];
    let valid_budget = WalkBudget {
        entry_count: u32::try_from(valid.len()).unwrap(),
        row_start_count: u32::MAX,
        leaf_slot_count: u32::MAX,
    };
    let (progress, offsets) =
        walk_for_consistency(&schema, &valid, false, true, valid_budget).unwrap();
    assert_eq!(progress.entry_count, 4);
    assert!(offsets.iter().all(|offs| offs[0] == 0));

    // Continuing at depth 10 after `def = d_10 - 1` (empty innermost list) must fail.
    let invalid = vec![(0, d_10 - 1), (10, d_max)];
    let invalid_budget = WalkBudget {
        entry_count: 2,
        row_start_count: u32::MAX,
        leaf_slot_count: u32::MAX,
    };
    assert_eq!(
        walk_for_consistency(&schema, &invalid, false, true, invalid_budget),
        Err(PageReadError::LevelsInvalid)
    );
}

/// Independent per-entry Dremel consistency oracle for a full walk starting from empty
/// offset buffers (`slot_count == 0` at every depth `1..=R`).
fn is_dremel_consistent(schema: &Schema, levels: &[(u8, u8)]) -> bool {
    let rep_max = schema.repetition_level_max();
    let mut prev_def: Option<u8> = None;
    for &(rep, def) in levels {
        if rep > 0 {
            let Some(prev) = prev_def else {
                return false;
            };
            for depth in 1..=rep.min(rep_max) {
                let min_def = schema.slot(depth).definition_level;
                if def < min_def || prev < min_def {
                    return false;
                }
            }
        }
        prev_def = Some(def);
    }
    true
}

proptest! {
    #[test]
    fn arbitrary_level_pairs_match_dremel_consistency(
        schema in arb_schema(),
        segments in prop::collection::vec((any::<u8>(), any::<u8>(), 1_u32..48), 1..16),
        packed_only in any::<bool>(),
    ) {
        let levels = generate_levels(&schema, &segments, false);
        let budget = WalkBudget {
            entry_count: u32::try_from(levels.len()).unwrap(),
            row_start_count: u32::MAX,
            leaf_slot_count: u32::MAX,
        };
        let result = walk_for_consistency(&schema, &levels, packed_only, true, budget);
        if is_dremel_consistent(&schema, &levels) {
            let (progress, offsets) = result.expect("consistent levels must succeed");
            assert_eq!(progress.entry_count, budget.entry_count);
            for offs in &offsets {
                assert_eq!(offs[0], 0, "leading offset must always be 0");
            }
        } else {
            assert_eq!(result, Err(PageReadError::LevelsInvalid));
        }
    }
}
