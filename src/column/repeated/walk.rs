//! Bulk repeated-column level walking: persistent cursor management, repeated-run fast
//! path, 64-entry block walk, and page-level entrypoint ([`decode_repeated`]).

use super::super::levels::source::{
    BLOCK_ENTRY_COUNT_MAX, INLINE_ANCESTOR_CURSORS, LevelSource, below,
};
use super::super::levels::{LevelsTarget, PageLevels, RepetitionLevels};
use super::super::output::{AncestorKind, AncestorOutput};
use super::block::{
    Cut, CutLimit, LeafValidity, LevelBlocks, OFFSET_MAX, OffsetMasks, SlotLevel, ValidityMasks,
    WalkStop, append_offsets, append_validity, fill_constant_offsets, fill_ramp_offsets,
    write_trailing_offset,
};
use crate::errors::{PageReadError, RleError};
use crate::primitives::{BitCursor, fill_bits};

/// A level decoder and the levels it reads.
#[derive(Debug, Clone, Copy)]
pub(super) struct LevelStream<'a, S> {
    pub(super) decoder: S,
    pub(super) input: &'a [u8],
}

/// The two level streams of a page's entries.
#[derive(Debug, Clone, Copy)]
pub(super) struct LevelStreams<'a, Repetition, Definition> {
    pub(super) repetition: LevelStream<'a, Repetition>,
    pub(super) definition: LevelStream<'a, Definition>,
}

/// The levels of a leaf that a walk needs whatever buffers it writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in super::super) struct LeafLevels {
    /// Where the leaf's slots open: depth `R`, the chunk's maximum repetition level, and
    /// its `D_R`.
    pub(in super::super) slot: SlotLevel,
    /// The chunk's maximum definition level: a leaf slot holds a value at this level.
    pub(in super::super) definition_level_max: u8,
}

/// The most a walk takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::struct_field_names,
    reason = "every budget is a count, and the qualifier goes last in a name"
)]
pub(in super::super) struct WalkBudget {
    /// Entries left in the streams.
    pub(in super::super) entry_count: u32,
    /// Row starts the walk may take: it stops before the one after them, which ends the
    /// last row owed.
    pub(in super::super) row_start_count: u32,
    /// Leaf slots the values have room for.
    pub(in super::super) leaf_slot_count: u32,
}

/// What a walk took.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in super::super) struct WalkProgress {
    /// Entries taken from both streams.
    pub(in super::super) entry_count: u32,
    /// Row starts among them: entries with repetition level 0.
    pub(in super::super) row_start_count: u32,
    /// Leaf slots among them.
    pub(in super::super) leaf_slot_count: u32,
    /// Leaf slots holding a value: definition level at the maximum.
    pub(in super::super) value_count: u32,
    /// Why the walk ended.
    pub(in super::super) stop: WalkStop,
}

/// Inputs to one repeated level-walk step.
#[derive(Debug, Clone, Copy)]
pub(in super::super) struct RepeatedLevelsInput<'a> {
    pub(in super::super) rep_bytes: &'a [u8],
    pub(in super::super) def_bytes: &'a [u8],
    pub(in super::super) leaf: LeafLevels,
    pub(in super::super) leaf_nullable: bool,
    pub(in super::super) bit_offset: u32,
    pub(in super::super) budget: WalkBudget,
}

/// Walks both level streams of a repeated page in blocks of up to 64 entries, filling
/// the leaf validity bitmap (when `input.leaf_nullable` and provided) and every
/// attached ancestor buffer in `target`.
pub(in super::super) fn decode_repeated(
    definition: &mut PageLevels,
    repetition: &mut RepetitionLevels,
    input: RepeatedLevelsInput<'_>,
    target: &mut LevelsTarget<'_, '_>,
) -> Result<WalkProgress, PageReadError> {
    let leaf_validity = if input.leaf_nullable {
        target.leaf.as_deref_mut().map(|bitmap| LeafValidity {
            bitmap,
            bit_offset: input.bit_offset,
        })
    } else {
        None
    };
    let mut streams = LevelStreams {
        repetition: LevelStream {
            decoder: *repetition,
            input: input.rep_bytes,
        },
        definition: LevelStream {
            decoder: *definition,
            input: input.def_bytes,
        },
    };
    let progress = walk_levels_with(
        &mut streams,
        input.leaf,
        input.budget,
        leaf_validity,
        target.ancestors,
    )?;
    *repetition = streams.repetition.decoder;
    *definition = streams.definition.decoder;
    Ok(progress)
}

/// Number of repetition depths and definition thresholds cached directly per 64-entry
/// block; deeper schemas fall back to recomputing from [`LevelBlocks`].
const MASK_CACHE_LEN: usize = 16;

/// Stack-allocated per-block cache for repetition `starts(depth)` and definition
/// `ge_mask(threshold)` masks so each unique level is evaluated at most once per 64-entry
/// block across the leaf and every attached ancestor buffer.
struct BlockMasks {
    repetition_level_max: u8,
    all: u64,
    starts_valid: u16,
    def_ge_valid: u16,
    starts_cache: [u64; MASK_CACHE_LEN],
    def_ge_cache: [u64; MASK_CACHE_LEN],
}

impl BlockMasks {
    #[inline]
    const fn new(repetition_level_max: u8) -> Self {
        Self {
            repetition_level_max,
            all: 0,
            starts_valid: 0,
            def_ge_valid: 0,
            starts_cache: [0; MASK_CACHE_LEN],
            def_ge_cache: [0; MASK_CACHE_LEN],
        }
    }

    /// Invalidates cached masks for the next block of `block_count` (`<= 64`) entries.
    #[inline]
    fn reset(&mut self, block_count: u32) {
        self.all = below(block_count);
        self.starts_valid = 0;
        self.def_ge_valid = 0;
    }

    /// Entries that start a new element at `depth` or above (`rep <= depth`).
    ///
    /// Because repetition levels are validated `<= repetition_level_max`, any `depth` at
    /// or above `repetition_level_max` (including the leaf slot depth) matches every entry
    /// in the block without inspecting the repetition block.
    #[inline(always)]
    fn starts(&mut self, blocks: &LevelBlocks, depth: u8) -> u64 {
        if depth >= self.repetition_level_max {
            return self.all;
        }
        let index = usize::from(depth);
        if index < MASK_CACHE_LEN {
            let bit = 1_u16 << index;
            if self.starts_valid & bit == 0 {
                // `depth < repetition_level_max <= u8::MAX`, so `depth + 1` cannot overflow.
                self.starts_cache[index] = !blocks.repetition.ge_mask(depth + 1) & self.all;
                self.starts_valid |= bit;
            }
            self.starts_cache[index]
        } else {
            blocks.starts(depth)
        }
    }

    /// Entries with definition level `>= threshold`.
    #[inline(always)]
    fn def_ge(&mut self, blocks: &LevelBlocks, threshold: u8) -> u64 {
        if threshold == 0 {
            return self.all;
        }
        let index = usize::from(threshold);
        if index < MASK_CACHE_LEN {
            let bit = 1_u16 << index;
            if self.def_ge_valid & bit == 0 {
                self.def_ge_cache[index] = blocks.definition.ge_mask(threshold);
                self.def_ge_valid |= bit;
            }
            self.def_ge_cache[index]
        } else {
            blocks.definition.ge_mask(threshold)
        }
    }

    /// Entries that open a slot at `slot`.
    #[inline(always)]
    fn slots(&mut self, blocks: &LevelBlocks, slot: SlotLevel) -> u64 {
        self.starts(blocks, slot.depth) & self.def_ge(blocks, slot.definition_level)
    }
}

/// A constant `(repetition, definition)` level pair repeated `count` times.
#[derive(Debug, Clone, Copy)]
struct RepeatedRun {
    repetition: u8,
    definition: u8,
    count: u32,
}

impl AncestorOutput<'_> {
    /// Depth of the slots this buffer is indexed by.
    const fn slot_depth(&self) -> u8 {
        match self.kind {
            AncestorKind::Validity { depth, .. } => depth,
            AncestorKind::Offsets { parent_depth, .. } => parent_depth,
            AncestorKind::InvalidOffsets { .. } => {
                debug_assert!(false, "InvalidOffsets rejected by BatchTarget::reserve");
                0
            }
        }
    }

    /// Slot level for entries indexed by this buffer.
    #[inline]
    const fn slot_level(&self) -> SlotLevel {
        match self.kind {
            AncestorKind::Validity {
                depth,
                slot_definition_level,
                ..
            } => SlotLevel {
                depth,
                definition_level: slot_definition_level,
            },
            AncestorKind::Offsets {
                parent_depth,
                parent_definition_level,
                ..
            } => SlotLevel {
                depth: parent_depth,
                definition_level: parent_definition_level,
            },
            AncestorKind::InvalidOffsets { .. } => {
                debug_assert!(false, "InvalidOffsets rejected by BatchTarget::reserve");
                SlotLevel {
                    depth: 0,
                    definition_level: 0,
                }
            }
        }
    }

    /// Remaining slot capacity in this buffer.
    #[inline]
    fn slot_room(&self) -> u32 {
        let capacity = match self.kind {
            AncestorKind::Validity { .. } => self.buffer.len().saturating_mul(8),
            AncestorKind::Offsets { .. } => (self.buffer.len() / 4).saturating_sub(1),
            AncestorKind::InvalidOffsets { .. } => 0,
        };
        u32::try_from(capacity)
            .unwrap_or(u32::MAX)
            .saturating_sub(self.state.slot_count)
    }

    /// Cuts `cut` before the first entry of `blocks` this buffer has no room for.
    #[inline]
    fn limit_cut(&self, blocks: &LevelBlocks, masks: &mut BlockMasks, cut: &mut Cut, index: u32) {
        let room = self.slot_room();
        if room < cut.entry_count() {
            cut.limit(
                CutLimit {
                    slots: masks.slots(blocks, self.slot_level()),
                    room,
                },
                WalkStop::BufferFull { index },
            );
        }
        if let AncestorKind::Offsets {
            parent_depth,
            child_definition_level,
            ..
        } = self.kind
        {
            let child_room = OFFSET_MAX - self.state.child_count;
            if child_room < cut.entry_count() {
                let child = SlotLevel {
                    depth: parent_depth + 1,
                    definition_level: child_definition_level,
                };
                cut.limit(
                    CutLimit {
                        slots: masks.slots(blocks, child),
                        room: child_room,
                    },
                    WalkStop::OffsetsLimit { index },
                );
            }
        }
    }

    /// Appends this buffer's share of `run` in bulk, using `cursor` for validity buffers
    /// when provided. Caller guarantees `run.count` fits every room and offset limit.
    #[inline]
    fn append_repeated(&mut self, run: RepeatedRun, cursor: Option<&mut BitCursor>) {
        let produces_slot = self.slot_level().opens(run.repetition, run.definition);
        match self.kind {
            AncestorKind::Validity { threshold, .. } => {
                if !produces_slot {
                    return;
                }
                let valid = run.definition >= threshold;
                match cursor {
                    Some(cursor) => cursor.push_repeated(self.buffer, valid, run.count),
                    None => fill_bits(
                        self.buffer,
                        self.state.slot_count as usize,
                        run.count,
                        valid,
                    ),
                }
                self.state.slot_count += run.count;
                if !valid {
                    self.state.null_count += run.count;
                }
            }
            AncestorKind::Offsets {
                parent_depth,
                child_definition_level,
                ..
            } => {
                let child = SlotLevel {
                    depth: parent_depth + 1,
                    definition_level: child_definition_level,
                };
                let produces_child = child.opens(run.repetition, run.definition);
                if produces_slot {
                    if produces_child {
                        fill_ramp_offsets(
                            self.buffer,
                            self.state.slot_count,
                            run.count,
                            self.state.child_count,
                        );
                        self.state.child_count += run.count;
                    } else {
                        fill_constant_offsets(
                            self.buffer,
                            self.state.slot_count,
                            run.count,
                            self.state.child_count,
                        );
                    }
                    self.state.slot_count += run.count;
                } else if produces_child {
                    debug_assert!(self.state.child_count + run.count <= OFFSET_MAX);
                    self.state.child_count += run.count;
                }
            }
            AncestorKind::InvalidOffsets { .. } => {
                debug_assert!(false, "InvalidOffsets rejected by BatchTarget::reserve");
            }
        }
    }

    /// Appends this buffer's share of the entries of `blocks` in `keep`, using `cursor`
    /// for validity buffers when provided.
    #[inline]
    fn append_with_cursor(
        &mut self,
        blocks: &LevelBlocks,
        masks: &mut BlockMasks,
        keep: u64,
        cursor: Option<&mut BitCursor>,
    ) {
        let slots = masks.slots(blocks, self.slot_level()) & keep;
        self.state = match self.kind {
            AncestorKind::Validity { threshold, .. } => append_validity(
                cursor,
                self.buffer,
                self.state,
                ValidityMasks {
                    slots,
                    valid: masks.def_ge(blocks, threshold),
                },
            ),
            AncestorKind::Offsets {
                parent_depth,
                child_definition_level,
                ..
            } => {
                let child = SlotLevel {
                    depth: parent_depth + 1,
                    definition_level: child_definition_level,
                };
                append_offsets(
                    self.buffer,
                    self.state,
                    OffsetMasks {
                        parents: slots,
                        children: masks.slots(blocks, child) & keep,
                    },
                )
            }
            AncestorKind::InvalidOffsets { .. } => {
                debug_assert!(false, "InvalidOffsets rejected by BatchTarget::reserve");
                self.state
            }
        };
    }

    /// Writes the trailing offset if this buffer holds offsets and has room for it.
    fn finish_offsets(&mut self) {
        if matches!(self.kind, AncestorKind::Offsets { .. })
            && self.buffer.len() / 4 > self.state.slot_count as usize
        {
            write_trailing_offset(self.buffer, self.state);
        }
    }
}

/// Persistent [`BitCursor`]s held across a [`walk_levels_with`] call for the optional leaf
/// validity bitmap and up to [`INLINE_ANCESTOR_CURSORS`] validity ancestor buffers.
struct ValidityCursors {
    leaf: Option<BitCursor>,
    ancestors: [BitCursor; INLINE_ANCESTOR_CURSORS],
    /// Strictly increasing indices into `buffers` for each inline validity cursor.
    ancestor_indices: [usize; INLINE_ANCESTOR_CURSORS],
    ancestor_count: usize,
}

impl ValidityCursors {
    /// Initializes a cursor for `leaf_validity` (if any) and for the first
    /// [`INLINE_ANCESTOR_CURSORS`] validity entries in `buffers`.
    #[inline]
    fn new(leaf_validity: Option<&LeafValidity<'_>>, buffers: &[AncestorOutput<'_>]) -> Self {
        let leaf = leaf_validity
            .map(|leaf_buf| BitCursor::new(leaf_buf.bitmap, leaf_buf.bit_offset as usize));
        let mut ancestors = [BitCursor::default(); INLINE_ANCESTOR_CURSORS];
        let mut ancestor_indices = [0_usize; INLINE_ANCESTOR_CURSORS];
        let mut ancestor_count = 0_usize;
        for (buffer_index, buffer) in buffers.iter().enumerate() {
            if matches!(buffer.kind, AncestorKind::Validity { .. })
                && ancestor_count < INLINE_ANCESTOR_CURSORS
            {
                ancestors[ancestor_count] =
                    BitCursor::new(buffer.buffer, buffer.state.slot_count as usize);
                ancestor_indices[ancestor_count] = buffer_index;
                ancestor_count += 1;
            }
        }
        Self {
            leaf,
            ancestors,
            ancestor_indices,
            ancestor_count,
        }
    }

    /// Visits each buffer in `buffers` alongside its persistent [`BitCursor`] when it is
    /// one of the inline validity buffers.
    #[inline(always)]
    fn for_each_buffer(
        &mut self,
        buffers: &mut [AncestorOutput<'_>],
        mut apply: impl FnMut(&mut AncestorOutput<'_>, Option<&mut BitCursor>),
    ) {
        let mut cursor_index = 0_usize;
        for (buffer_index, buffer) in buffers.iter_mut().enumerate() {
            let cursor = if cursor_index < self.ancestor_count
                && self.ancestor_indices[cursor_index] == buffer_index
            {
                let slot = &mut self.ancestors[cursor_index];
                cursor_index += 1;
                Some(slot)
            } else {
                None
            };
            apply(buffer, cursor);
        }
    }

    /// Appends one block's leaf validity and ancestor buffers using the persistent cursors.
    #[inline]
    fn append_block(
        &mut self,
        leaf_validity: &mut Option<LeafValidity<'_>>,
        leaf_masks: ValidityMasks,
        buffers: &mut [AncestorOutput<'_>],
        blocks: &LevelBlocks,
        masks: &mut BlockMasks,
        keep: u64,
    ) {
        if let (Some(leaf_buf), Some(cursor)) = (leaf_validity.as_mut(), self.leaf.as_mut()) {
            leaf_buf.append_with_cursor(cursor, leaf_masks.slots, leaf_masks.valid);
        }
        self.for_each_buffer(buffers, |buffer, cursor| {
            buffer.append_with_cursor(blocks, masks, keep, cursor);
        });
    }

    /// Appends a bulk repeated run's leaf validity and ancestor buffers using the
    /// persistent cursors.
    #[inline]
    fn append_repeated(
        &mut self,
        leaf_validity: &mut Option<LeafValidity<'_>>,
        leaf: LeafLevels,
        buffers: &mut [AncestorOutput<'_>],
        run: RepeatedRun,
    ) {
        if leaf.slot.opens(run.repetition, run.definition)
            && let (Some(leaf_buf), Some(cursor)) = (leaf_validity.as_mut(), self.leaf.as_mut())
        {
            cursor.push_repeated(
                leaf_buf.bitmap,
                run.definition == leaf.definition_level_max,
                run.count,
            );
            leaf_buf.bit_offset += run.count;
        }
        self.for_each_buffer(buffers, |buffer, cursor| {
            buffer.append_repeated(run, cursor);
        });
    }

    /// Flushes every persistent cursor to its bitmap.
    #[inline]
    fn finish(
        self,
        leaf_validity: &mut Option<LeafValidity<'_>>,
        buffers: &mut [AncestorOutput<'_>],
    ) {
        if let (Some(leaf_buf), Some(cursor)) = (leaf_validity.as_mut(), self.leaf) {
            cursor.finish(leaf_buf.bitmap);
        }
        for (cursor, &buffer_index) in self.ancestors[..self.ancestor_count]
            .iter()
            .zip(&self.ancestor_indices[..self.ancestor_count])
        {
            cursor.finish(buffers[buffer_index].buffer);
        }
    }
}

/// Walks both level streams in blocks of up to 64 entries (or bulk repeated runs),
/// writing optional `leaf_validity` (already bounded by `budget.leaf_slot_count`) and
/// every buffer in `buffers` until the budget's entries are taken or a limit stops it.
pub(super) fn walk_levels_with<Repetition: LevelSource, Definition: LevelSource>(
    streams: &mut LevelStreams<'_, Repetition, Definition>,
    leaf: LeafLevels,
    budget: WalkBudget,
    mut leaf_validity: Option<LeafValidity<'_>>,
    buffers: &mut [AncestorOutput<'_>],
) -> Result<WalkProgress, RleError> {
    debug_assert!(leaf.slot.definition_level <= leaf.definition_level_max);
    debug_assert!(
        buffers
            .iter()
            .all(|buffer| buffer.slot_depth() <= leaf.slot.depth)
    );
    let mut cursors = ValidityCursors::new(leaf_validity.as_ref(), buffers);
    let result = walk_levels_loop(
        streams,
        leaf,
        budget,
        &mut leaf_validity,
        buffers,
        &mut cursors,
    );
    // Always flush every persistent validity cursor before returning, including on early
    // stops and errors, so no accumulated bits remain unflushed.
    cursors.finish(&mut leaf_validity, buffers);
    let progress = result?;
    for buffer in &mut *buffers {
        buffer.finish_offsets();
    }
    Ok(progress)
}

impl<Repetition: LevelSource, Definition: LevelSource> LevelStreams<'_, Repetition, Definition> {
    /// Fills both level blocks with `count` entries from their streams.
    #[inline]
    fn fill_blocks(
        &mut self,
        count: u32,
        repetition_level_max: u8,
        definition_level_max: u8,
        blocks: &mut LevelBlocks,
    ) -> Result<(), RleError> {
        self.repetition.decoder.fill_block(
            self.repetition.input,
            count,
            repetition_level_max,
            &mut blocks.repetition,
        )?;
        self.definition.decoder.fill_block(
            self.definition.input,
            count,
            definition_level_max,
            &mut blocks.definition,
        )
    }

    /// Remaining lanes (`1..=7`) to align a mid-group 2..=8-bit decoder, or `0`.
    ///
    /// Prefers aligning `definition`; only aligns `repetition` when `definition` is not
    /// already aligned in a multi-bit bit-packed run, preventing two out-of-phase multi-bit
    /// bit-packed runs from oscillating between short aligning blocks.
    #[inline]
    fn bit_packed_align_hint(&self) -> u32 {
        let def_align = self.definition.decoder.bit_packed_align_hint();
        if def_align > 0 {
            return def_align;
        }
        let rep_align = self.repetition.decoder.bit_packed_align_hint();
        if rep_align > 0 && !self.definition.decoder.is_in_group_aligned_bit_packed_run() {
            return rep_align;
        }
        0
    }
}

/// Maximum entries of `run` that fit the row budget, leaf-slot budget, every ancestor
/// buffer's remaining room, and `OFFSET_MAX`.
#[inline]
fn repeated_run_entries(
    run: RepeatedRun,
    leaf: LeafLevels,
    budget: WalkBudget,
    progress: WalkProgress,
    buffers: &[AncestorOutput<'_>],
) -> u32 {
    let mut entries = run.count;
    if run.repetition == 0 {
        entries = entries.min(budget.row_start_count - progress.row_start_count);
    }
    if leaf.slot.opens(run.repetition, run.definition) {
        entries = entries.min(budget.leaf_slot_count - progress.leaf_slot_count);
    }
    for buffer in buffers {
        if buffer.slot_level().opens(run.repetition, run.definition) {
            entries = entries.min(buffer.slot_room());
        }
        if let AncestorKind::Offsets {
            parent_depth,
            child_definition_level,
            ..
        } = buffer.kind
            && (SlotLevel {
                depth: parent_depth + 1,
                definition_level: child_definition_level,
            })
            .opens(run.repetition, run.definition)
        {
            entries = entries.min(OFFSET_MAX - buffer.state.child_count);
        }
    }
    entries
}

/// Attempts to advance both streams through a shared repeated run of at least
/// [`BLOCK_ENTRY_COUNT_MAX`] entries in bulk. Returns `Ok(true)` when entries were
/// consumed (caller should continue to the next iteration), or `Ok(false)` to fall
/// through to the 64-entry block path.
#[inline]
fn try_walk_repeated_run<Repetition: LevelSource, Definition: LevelSource>(
    streams: &mut LevelStreams<'_, Repetition, Definition>,
    leaf: LeafLevels,
    budget: WalkBudget,
    progress: &mut WalkProgress,
    leaf_validity: &mut Option<LeafValidity<'_>>,
    buffers: &mut [AncestorOutput<'_>],
    cursors: &mut ValidityCursors,
) -> Result<bool, RleError> {
    let remaining = budget.entry_count - progress.entry_count;
    if remaining < BLOCK_ENTRY_COUNT_MAX
        || streams.repetition.decoder.is_in_bit_packed_run()
        || streams.definition.decoder.is_in_bit_packed_run()
    {
        return Ok(false);
    }
    let Some((repetition, repetition_remaining)) = streams
        .repetition
        .decoder
        .peek_repeated_run(streams.repetition.input, leaf.slot.depth)?
    else {
        return Ok(false);
    };
    if repetition_remaining < BLOCK_ENTRY_COUNT_MAX {
        return Ok(false);
    }
    let Some((definition, definition_remaining)) = streams
        .definition
        .decoder
        .peek_repeated_run(streams.definition.input, leaf.definition_level_max)?
    else {
        return Ok(false);
    };
    if definition_remaining < BLOCK_ENTRY_COUNT_MAX {
        return Ok(false);
    }
    let available = RepeatedRun {
        repetition,
        definition,
        count: remaining
            .min(repetition_remaining)
            .min(definition_remaining),
    };
    let run_entries = repeated_run_entries(available, leaf, budget, *progress, buffers);
    if run_entries == 0 {
        return Ok(false);
    }
    let run = RepeatedRun {
        count: run_entries,
        ..available
    };
    cursors.append_repeated(leaf_validity, leaf, buffers, run);
    streams.repetition.decoder.consume_repeated(run_entries);
    streams.definition.decoder.consume_repeated(run_entries);
    progress.entry_count += run_entries;
    if repetition == 0 {
        progress.row_start_count += run_entries;
    }
    if leaf.slot.opens(repetition, definition) {
        progress.leaf_slot_count += run_entries;
    }
    if definition == leaf.definition_level_max {
        progress.value_count += run_entries;
    }
    Ok(true)
}

/// Inner block loop of [`walk_levels_with`], separated so cursor flushing always runs on
/// both normal exit and error paths.
#[inline]
fn walk_levels_loop<Repetition: LevelSource, Definition: LevelSource>(
    streams: &mut LevelStreams<'_, Repetition, Definition>,
    leaf: LeafLevels,
    budget: WalkBudget,
    leaf_validity: &mut Option<LeafValidity<'_>>,
    buffers: &mut [AncestorOutput<'_>],
    cursors: &mut ValidityCursors,
) -> Result<WalkProgress, RleError> {
    let repetition_level_max = leaf.slot.depth;
    let mut blocks = LevelBlocks::default();
    let mut masks = BlockMasks::new(repetition_level_max);
    let mut progress = WalkProgress {
        entry_count: 0,
        row_start_count: 0,
        leaf_slot_count: 0,
        value_count: 0,
        stop: WalkStop::EntriesExhausted,
    };
    // Bounded: each pass takes a repeated run or a block of `1..=64` entries of
    // `budget.entry_count`, or ends the walk.
    while progress.entry_count < budget.entry_count {
        let remaining = budget.entry_count - progress.entry_count;
        let repetition_before = streams.repetition.decoder;
        let definition_before = streams.definition.decoder;
        if try_walk_repeated_run(
            streams,
            leaf,
            budget,
            &mut progress,
            leaf_validity,
            buffers,
            cursors,
        )? {
            continue;
        }
        // If a 2..=8-bit decoder is mid-group (resumed from an earlier cut or after a
        // repeated run ended mid-group), take one short aligning block so subsequent
        // 64-entry blocks hit the group-aligned fast path (`walk_full_groups`).
        let align_hint = streams.bit_packed_align_hint();
        let block_count = if align_hint > 0 && remaining > align_hint {
            align_hint
        } else {
            remaining.min(BLOCK_ENTRY_COUNT_MAX)
        };
        streams.fill_blocks(
            block_count,
            repetition_level_max,
            leaf.definition_level_max,
            &mut blocks,
        )?;
        masks.reset(block_count);

        let row_starts = masks.starts(&blocks, 0);
        let leaf_slots = masks.slots(&blocks, leaf.slot);
        let mut cut = Cut::new(block_count);
        let row_room = budget.row_start_count - progress.row_start_count;
        if row_room < cut.entry_count() {
            cut.limit(
                CutLimit {
                    slots: row_starts,
                    room: row_room,
                },
                WalkStop::RowBudget,
            );
        }
        let leaf_room = budget.leaf_slot_count - progress.leaf_slot_count;
        if leaf_room < cut.entry_count() {
            cut.limit(
                CutLimit {
                    slots: leaf_slots,
                    room: leaf_room,
                },
                WalkStop::LeafSlotsFull,
            );
        }
        for (index, buffer) in buffers.iter().enumerate() {
            // A caller attaches a buffer per ancestor of one leaf, a handful, never
            // `u32::MAX`; the index only names a buffer in a stop.
            let index = u32::try_from(index).unwrap_or(u32::MAX);
            buffer.limit_cut(&blocks, &mut masks, &mut cut, index);
        }

        let keep = below(cut.entry_count());
        let kept_leaf_slots = leaf_slots & keep;
        let valid_leaf = masks.def_ge(&blocks, leaf.definition_level_max);
        cursors.append_block(
            leaf_validity,
            ValidityMasks {
                slots: kept_leaf_slots,
                valid: valid_leaf,
            },
            buffers,
            &blocks,
            &mut masks,
            keep,
        );
        progress.entry_count += cut.entry_count();
        progress.row_start_count += (row_starts & keep).count_ones();
        progress.leaf_slot_count += kept_leaf_slots.count_ones();
        progress.value_count += (valid_leaf & keep).count_ones();

        if let Some(stop) = cut.stop() {
            // Back to the block's start, a 12-byte copy each, and on to the cut.
            streams.repetition.decoder = repetition_before;
            streams.definition.decoder = definition_before;
            if cut.entry_count() > 0 {
                streams.fill_blocks(
                    cut.entry_count(),
                    repetition_level_max,
                    leaf.definition_level_max,
                    &mut blocks,
                )?;
            }
            progress.stop = stop;
            break;
        }
    }
    Ok(progress)
}
