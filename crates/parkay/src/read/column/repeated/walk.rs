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
use crate::primitives::{BitCursor, BitsMut, fill_bits};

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

/// A constant `(repetition, definition)` level pair repeated `count` times.
#[derive(Debug, Clone, Copy)]
struct RepeatedRun {
    repetition: u8,
    definition: u8,
    count: u32,
}

impl AncestorOutput<'_> {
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
        }
    }

    /// Remaining slot capacity in this buffer.
    #[inline]
    fn slot_room(&self) -> u32 {
        let capacity = match self.kind {
            AncestorKind::Validity { .. } => self.buffer.len().saturating_mul(8),
            AncestorKind::Offsets { large: false, .. } => (self.buffer.len() / 4).saturating_sub(1),
            AncestorKind::Offsets { large: true, .. } => (self.buffer.len() / 8).saturating_sub(1),
        };
        u32::try_from(capacity)
            .unwrap_or(u32::MAX)
            .saturating_sub(self.state.slot_count)
    }

    /// Cuts `cut` before the first entry of `blocks` this buffer has no room for.
    #[inline]
    fn limit_cut(&self, blocks: &mut LevelBlocks, cut: &mut Cut, index: u32) {
        let room = self.slot_room();
        if room < cut.entry_count() {
            cut.limit(
                CutLimit {
                    slots: blocks.slots(self.slot_level()),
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
                        slots: blocks.slots(child),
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
                        BitsMut {
                            bytes: self.buffer,
                            bit_offset: self.state.slot_count as usize,
                        },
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
                large,
                ..
            } => {
                let child = SlotLevel {
                    depth: parent_depth + 1,
                    definition_level: child_definition_level,
                };
                let produces_child = child.opens(run.repetition, run.definition);
                if produces_slot {
                    if produces_child {
                        if large {
                            fill_ramp_offsets::<8>(
                                self.buffer,
                                self.state.slot_count,
                                run.count,
                                self.state.child_count,
                            );
                        } else {
                            fill_ramp_offsets::<4>(
                                self.buffer,
                                self.state.slot_count,
                                run.count,
                                self.state.child_count,
                            );
                        }
                        self.state.child_count += run.count;
                    } else if large {
                        fill_constant_offsets::<8>(
                            self.buffer,
                            self.state.slot_count,
                            run.count,
                            self.state.child_count,
                        );
                    } else {
                        fill_constant_offsets::<4>(
                            self.buffer,
                            self.state.slot_count,
                            run.count,
                            self.state.child_count,
                        );
                    }
                    self.state.slot_count += run.count;
                } else if produces_child {
                    debug_assert!(self.state.slot_count > 0);
                    debug_assert!(self.state.child_count + run.count <= OFFSET_MAX);
                    self.state.child_count += run.count;
                }
            }
        }
    }

    /// Appends this buffer's share of the entries of `blocks` in `keep`, using `cursor`
    /// for validity buffers when provided.
    #[inline]
    fn append_with_cursor(
        &mut self,
        blocks: &mut LevelBlocks,
        keep: u64,
        cursor: Option<&mut BitCursor>,
    ) {
        let slots = blocks.slots(self.slot_level()) & keep;
        self.state = match self.kind {
            AncestorKind::Validity { threshold, .. } => append_validity(
                cursor,
                self.buffer,
                self.state,
                ValidityMasks {
                    slots,
                    valid: blocks.def_ge(threshold),
                },
            ),
            AncestorKind::Offsets {
                parent_depth,
                child_definition_level,
                large,
                ..
            } => {
                let child = SlotLevel {
                    depth: parent_depth + 1,
                    definition_level: child_definition_level,
                };
                let masks = OffsetMasks {
                    parents: slots,
                    children: blocks.slots(child) & keep,
                };
                if large {
                    append_offsets::<8>(self.buffer, self.state, masks)
                } else {
                    append_offsets::<4>(self.buffer, self.state, masks)
                }
            }
        };
    }

    /// Writes the trailing offset if this buffer holds offsets and has room for it.
    fn finish_offsets(&mut self) {
        if let AncestorKind::Offsets { large, .. } = self.kind {
            if large {
                if self.buffer.len() / 8 > self.state.slot_count as usize {
                    write_trailing_offset::<8>(self.buffer, self.state);
                }
            } else if self.buffer.len() / 4 > self.state.slot_count as usize {
                write_trailing_offset::<4>(self.buffer, self.state);
            }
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
        let mut ancestors = [const { BitCursor::EMPTY }; INLINE_ANCESTOR_CURSORS];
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
        blocks: &mut LevelBlocks,
        keep: u64,
    ) {
        if let (Some(leaf_buf), Some(cursor)) = (leaf_validity.as_mut(), self.leaf.as_mut()) {
            leaf_buf.append_with_cursor(cursor, leaf_masks.slots, leaf_masks.valid);
        }
        self.for_each_buffer(buffers, |buffer, cursor| {
            buffer.append_with_cursor(blocks, keep, cursor);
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
        for (cursor, &buffer_index) in self
            .ancestors
            .into_iter()
            .take(self.ancestor_count)
            .zip(&self.ancestor_indices[..self.ancestor_count])
        {
            cursor.finish(buffers[buffer_index].buffer);
        }
    }
}

/// Maximum distinct repeated-depth constraints tracked inline on the stack.
const INLINE_DEPTH_CONSTRAINTS: usize = 8;

/// Dremel `(repetition, definition)` consistency state for one repeated depth `r >= 1`.
///
/// For any repeated ancestor at depth `r` with child definition level `D_r`:
/// - Every entry with `rep >= r` must have `def >= D_r` (the enclosing element at depth
///   `r` must be defined).
/// - Every entry with `rep >= r` must follow an entry with `def >= D_r` (the list at
///   depth `r - 1` must already be open and non-empty).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DepthConstraint {
    /// Repeated depth `r` (`1 <= r <= repetition_level_max`).
    depth: u8,
    /// Minimum definition level `D_r` required when `rep >= depth`.
    min_definition_level: u8,
    /// Whether the immediately preceding entry had `def >= min_definition_level` (or,
    /// before entry 0 of a walk, whether an enclosing list could already be open from an
    /// earlier step in the same batch).
    prev_ok: bool,
}

impl DepthConstraint {
    const EMPTY: Self = Self {
        depth: 0,
        min_definition_level: 0,
        prev_ok: false,
    };
}

/// Stack-backed collection of [`DepthConstraint`]s, spilling to the heap only for schemas
/// with more than [`INLINE_DEPTH_CONSTRAINTS`] repeated levels.
enum LevelValidator {
    Inline {
        items: [DepthConstraint; INLINE_DEPTH_CONSTRAINTS],
        len: usize,
    },
    Heap(Vec<DepthConstraint>),
}

impl LevelValidator {
    /// Builds consistency constraints from `leaf` and every repeated or nested ancestor
    /// in `buffers`.
    #[inline]
    fn new(leaf: LeafLevels, buffers: &[AncestorOutput<'_>]) -> Self {
        let mut validator = Self::Inline {
            items: [DepthConstraint::EMPTY; INLINE_DEPTH_CONSTRAINTS],
            len: 0,
        };
        if leaf.slot.depth > 0 {
            validator.push(leaf.slot.depth, leaf.slot.definition_level, true);
        }
        for buffer in buffers {
            match buffer.kind {
                AncestorKind::Offsets {
                    parent_depth,
                    parent_definition_level,
                    child_definition_level,
                    ..
                } => {
                    if let Some(child_depth) = parent_depth.checked_add(1) {
                        // A child continuation at `child_depth` before any parent or child
                        // has ever been opened in this offsets buffer is impossible in a
                        // valid Dremel stream (and would leave `offsets[0] > 0`).
                        let has_open_child =
                            buffer.state.slot_count > 0 && buffer.state.child_count > 0;
                        validator.push(child_depth, child_definition_level, has_open_child);
                    }
                    if parent_depth > 0 {
                        // A parent slot of this inner offsets buffer is a child slot of
                        // `parent_depth`; if none has opened yet, `parent_depth` cannot
                        // already be open.
                        validator.push(
                            parent_depth,
                            parent_definition_level,
                            buffer.state.slot_count > 0,
                        );
                    }
                }
                AncestorKind::Validity {
                    depth,
                    slot_definition_level,
                    ..
                } => {
                    if depth > 0 {
                        validator.push(depth, slot_definition_level, buffer.state.slot_count > 0);
                    }
                }
            }
        }
        validator
    }

    #[inline]
    fn push(&mut self, depth: u8, min_definition_level: u8, prev_ok: bool) {
        for existing in self.as_mut_slice() {
            if existing.depth == depth && existing.min_definition_level == min_definition_level {
                existing.prev_ok &= prev_ok;
                return;
            }
        }
        let constraint = DepthConstraint {
            depth,
            min_definition_level,
            prev_ok,
        };
        match self {
            Self::Inline { items, len } => {
                if *len < INLINE_DEPTH_CONSTRAINTS {
                    items[*len] = constraint;
                    *len += 1;
                } else {
                    let mut heap = Vec::with_capacity(INLINE_DEPTH_CONSTRAINTS * 2);
                    heap.extend_from_slice(&items[..*len]);
                    heap.push(constraint);
                    *self = Self::Heap(heap);
                }
            }
            Self::Heap(items) => items.push(constraint),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[DepthConstraint] {
        match self {
            Self::Inline { items, len } => &items[..*len],
            Self::Heap(items) => items.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [DepthConstraint] {
        match self {
            Self::Inline { items, len } => &mut items[..*len],
            Self::Heap(items) => items.as_mut_slice(),
        }
    }

    /// Validates Dremel `(repetition, definition)` consistency across all `count`
    /// (`1..=64`) entries in `blocks` and advances the cross-block `prev_ok` state to
    /// entry `count - 1`.
    #[inline]
    fn check_block(&mut self, blocks: &mut LevelBlocks, count: u32) -> Result<(), PageReadError> {
        debug_assert!((1..=BLOCK_ENTRY_COUNT_MAX).contains(&count));
        let last_shift = count - 1;
        for constraint in self.as_mut_slice() {
            let rep_ge = blocks.repetition.ge_mask(constraint.depth);
            let def_ok = blocks.def_ge(constraint.min_definition_level);
            let prev_def_ok = (def_ok << 1) | u64::from(constraint.prev_ok);
            if (rep_ge & !(def_ok & prev_def_ok)) != 0 {
                return Err(PageReadError::LevelsInvalid);
            }
            constraint.prev_ok = ((def_ok >> last_shift) & 1) != 0;
        }
        Ok(())
    }

    /// Validates Dremel `(repetition, definition)` consistency for a constant repeated
    /// run of `(repetition, definition)`.
    ///
    /// Does not advance `prev_ok`; call [`Self::record_repeated_run`] after consuming at
    /// least one entry of the run.
    #[inline]
    fn check_repeated_run(&self, run: RepeatedRun) -> Result<(), PageReadError> {
        if run.repetition == 0 {
            return Ok(());
        }
        for constraint in self.as_slice() {
            if run.repetition >= constraint.depth
                && (run.definition < constraint.min_definition_level || !constraint.prev_ok)
            {
                return Err(PageReadError::LevelsInvalid);
            }
        }
        Ok(())
    }

    /// Updates `prev_ok` after consuming one or more entries of a repeated run with
    /// definition level `definition`.
    #[inline]
    fn record_repeated_run(&mut self, definition: u8) {
        for constraint in self.as_mut_slice() {
            constraint.prev_ok = definition >= constraint.min_definition_level;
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
) -> Result<WalkProgress, PageReadError> {
    debug_assert!(leaf.slot.definition_level <= leaf.definition_level_max);
    debug_assert!(
        buffers
            .iter()
            .all(|buffer| buffer.slot_level().depth <= leaf.slot.depth)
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
        )?;
        blocks.reset_cache();
        Ok(())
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
    state: &mut WalkState<'_, '_, '_>,
) -> Result<bool, PageReadError> {
    let remaining = budget.entry_count - state.progress.entry_count;
    if remaining < BLOCK_ENTRY_COUNT_MAX
        || streams.repetition.decoder.is_in_bit_packed_run()
        || streams.definition.decoder.is_in_bit_packed_run()
    {
        return Ok(false);
    }
    let Some(rep_run) = streams
        .repetition
        .decoder
        .peek_repeated_run(streams.repetition.input, leaf.slot.depth)?
    else {
        return Ok(false);
    };
    let repetition = rep_run.value();
    let repetition_remaining = rep_run.remaining();
    if repetition_remaining < BLOCK_ENTRY_COUNT_MAX {
        return Ok(false);
    }
    let Some(def_run) = streams
        .definition
        .decoder
        .peek_repeated_run(streams.definition.input, leaf.definition_level_max)?
    else {
        return Ok(false);
    };
    let definition = def_run.value();
    let definition_remaining = def_run.remaining();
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
    state.validator.check_repeated_run(available)?;
    let run_entries = repeated_run_entries(available, leaf, budget, state.progress, state.buffers);
    if run_entries == 0 {
        return Ok(false);
    }
    let run = RepeatedRun {
        count: run_entries,
        ..available
    };
    state
        .cursors
        .append_repeated(state.leaf_validity, leaf, state.buffers, run);
    rep_run.consume(run_entries);
    def_run.consume(run_entries);
    state.validator.record_repeated_run(definition);
    state.progress.entry_count += run_entries;
    if repetition == 0 {
        state.progress.row_start_count += run_entries;
    }
    if leaf.slot.opens(repetition, definition) {
        state.progress.leaf_slot_count += run_entries;
    }
    if definition == leaf.definition_level_max {
        state.progress.value_count += run_entries;
    }
    Ok(true)
}

/// Mutable walk state threaded between the uncut fast path and the checked tail path.
struct WalkState<'a, 'leaf, 'buf> {
    blocks: LevelBlocks,
    validator: LevelValidator,
    progress: WalkProgress,
    leaf_validity: &'a mut Option<LeafValidity<'leaf>>,
    buffers: &'a mut [AncestorOutput<'buf>],
    cursors: &'a mut ValidityCursors,
}

/// Minimum remaining room across entry, row, leaf-slot, and every ancestor buffer limit.
/// Any block of at most this many entries is guaranteed never to be cut.
#[inline]
fn min_uncut_room(
    budget: WalkBudget,
    progress: WalkProgress,
    buffers: &[AncestorOutput<'_>],
) -> u32 {
    let mut room = (budget.entry_count - progress.entry_count)
        .min(budget.row_start_count - progress.row_start_count)
        .min(budget.leaf_slot_count - progress.leaf_slot_count);
    for buffer in buffers {
        room = room.min(buffer.slot_room());
        if matches!(buffer.kind, AncestorKind::Offsets { .. }) {
            room = room.min(OFFSET_MAX - buffer.state.child_count);
        }
    }
    room
}

/// Runs `safe_blocks` full (or aligning) blocks known to fit every budget and buffer
/// limit without checking `Cut`, calling `limit_cut`, or snapshotting decoders.
#[inline]
fn walk_uncut_blocks<Repetition: LevelSource, Definition: LevelSource>(
    streams: &mut LevelStreams<'_, Repetition, Definition>,
    leaf: LeafLevels,
    budget: WalkBudget,
    state: &mut WalkState<'_, '_, '_>,
    mut safe_blocks: u32,
) -> Result<(), PageReadError> {
    let repetition_level_max = leaf.slot.depth;
    // Bounded: each iteration advances `state.progress.entry_count` by >= 1 up to
    // `budget.entry_count`, and decrements or recomputes `safe_blocks`.
    while safe_blocks > 0 {
        if try_walk_repeated_run(streams, leaf, budget, state)? {
            safe_blocks =
                min_uncut_room(budget, state.progress, state.buffers) / BLOCK_ENTRY_COUNT_MAX;
            continue;
        }
        // If a 2..=8-bit decoder is mid-group (resumed from an earlier cut or after a
        // repeated run ended mid-group), take one short aligning block (`1..=7` entries,
        // `< 64 <= min_uncut_room`) so subsequent 64-entry blocks hit the group-aligned
        // fast path.
        let align_hint = streams.bit_packed_align_hint();
        let block_count = if align_hint > 0 {
            align_hint
        } else {
            BLOCK_ENTRY_COUNT_MAX
        };
        streams.fill_blocks(
            block_count,
            repetition_level_max,
            leaf.definition_level_max,
            &mut state.blocks,
        )?;
        state
            .validator
            .check_block(&mut state.blocks, block_count)?;

        let row_starts = state.blocks.starts(0);
        // `leaf.slot.depth == repetition_level_max`, so every entry starts a leaf slot
        // whenever its definition level reaches `leaf.slot.definition_level`.
        let leaf_slots = state.blocks.def_ge(leaf.slot.definition_level);
        let valid_leaf = state.blocks.def_ge(leaf.definition_level_max);
        let keep = below(block_count);
        state.cursors.append_block(
            state.leaf_validity,
            ValidityMasks {
                slots: leaf_slots,
                valid: valid_leaf,
            },
            state.buffers,
            &mut state.blocks,
            keep,
        );
        state.progress.entry_count += block_count;
        state.progress.row_start_count += row_starts.count_ones();
        state.progress.leaf_slot_count += leaf_slots.count_ones();
        state.progress.value_count += valid_leaf.count_ones();
        safe_blocks -= 1;
    }
    Ok(())
}

/// Runs one repeated run or boundary block (`<= 64` entries) with full `Cut` checks and
/// decoder rewind on early stop. Returns `Ok(Some(stop))` when a limit stopped the walk.
#[inline]
fn walk_checked_block<Repetition: LevelSource, Definition: LevelSource>(
    streams: &mut LevelStreams<'_, Repetition, Definition>,
    leaf: LeafLevels,
    budget: WalkBudget,
    state: &mut WalkState<'_, '_, '_>,
) -> Result<Option<WalkStop>, PageReadError> {
    let repetition_level_max = leaf.slot.depth;
    let remaining = budget.entry_count - state.progress.entry_count;
    let repetition_before = streams.repetition.decoder;
    let definition_before = streams.definition.decoder;
    if try_walk_repeated_run(streams, leaf, budget, state)? {
        return Ok(None);
    }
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
        &mut state.blocks,
    )?;
    state
        .validator
        .check_block(&mut state.blocks, block_count)?;

    let row_starts = state.blocks.starts(0);
    // `leaf.slot.depth == repetition_level_max`, so every entry starts a leaf slot
    // whenever its definition level reaches `leaf.slot.definition_level`.
    let leaf_slots = state.blocks.def_ge(leaf.slot.definition_level);
    let mut cut = Cut::new(block_count);
    let row_room = budget.row_start_count - state.progress.row_start_count;
    if row_room < cut.entry_count() {
        cut.limit(
            CutLimit {
                slots: row_starts,
                room: row_room,
            },
            WalkStop::RowBudget,
        );
    }
    let leaf_room = budget.leaf_slot_count - state.progress.leaf_slot_count;
    if leaf_room < cut.entry_count() {
        cut.limit(
            CutLimit {
                slots: leaf_slots,
                room: leaf_room,
            },
            WalkStop::LeafSlotsFull,
        );
    }
    for (index, buffer) in state.buffers.iter().enumerate() {
        // A caller attaches a buffer per ancestor of one leaf, a handful, never
        // `u32::MAX`; the index only names a buffer in a stop.
        let index = u32::try_from(index).unwrap_or(u32::MAX);
        buffer.limit_cut(&mut state.blocks, &mut cut, index);
    }

    let keep = below(cut.entry_count());
    let kept_leaf_slots = leaf_slots & keep;
    let valid_leaf = state.blocks.def_ge(leaf.definition_level_max);
    state.cursors.append_block(
        state.leaf_validity,
        ValidityMasks {
            slots: kept_leaf_slots,
            valid: valid_leaf,
        },
        state.buffers,
        &mut state.blocks,
        keep,
    );
    state.progress.entry_count += cut.entry_count();
    state.progress.row_start_count += (row_starts & keep).count_ones();
    state.progress.leaf_slot_count += kept_leaf_slots.count_ones();
    state.progress.value_count += (valid_leaf & keep).count_ones();

    if let Some(stop) = cut.stop() {
        // Back to the block's start, a 12-byte copy each, and on to the cut.
        streams.repetition.decoder = repetition_before;
        streams.definition.decoder = definition_before;
        if cut.entry_count() > 0 {
            streams.fill_blocks(
                cut.entry_count(),
                repetition_level_max,
                leaf.definition_level_max,
                &mut state.blocks,
            )?;
        }
        return Ok(Some(stop));
    }
    Ok(None)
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
) -> Result<WalkProgress, PageReadError> {
    let validator = LevelValidator::new(leaf, buffers);
    let mut state = WalkState {
        blocks: LevelBlocks::default(),
        validator,
        progress: WalkProgress {
            entry_count: 0,
            row_start_count: 0,
            leaf_slot_count: 0,
            value_count: 0,
            stop: WalkStop::EntriesExhausted,
        },
        leaf_validity,
        buffers,
        cursors,
    };
    // Bounded: each pass takes a repeated run or one or more blocks of `1..=64` entries
    // of `budget.entry_count`, or ends the walk.
    while state.progress.entry_count < budget.entry_count {
        let safe_blocks =
            min_uncut_room(budget, state.progress, state.buffers) / BLOCK_ENTRY_COUNT_MAX;
        if safe_blocks > 0 {
            walk_uncut_blocks(streams, leaf, budget, &mut state, safe_blocks)?;
            continue;
        }
        if let Some(stop) = walk_checked_block(streams, leaf, budget, &mut state)? {
            state.progress.stop = stop;
            break;
        }
    }
    Ok(state.progress)
}
