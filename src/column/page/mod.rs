//! One page of a column chunk, read or skipped a step at a time.
//!
//! - `header.rs`: a page header held to its chunk ([`PageEncoding`],
//!   [`parse_page_header`]) and the size checks a header and a page's levels allow.
//! - `prepare.rs`: making a page ready ([`PendingPage::prepare_ready`],
//!   [`PendingPage::prepare_or_direct`]): its stored body fetched and checksummed,
//!   decompressed, framed through `crate::page`, and its levels classified.
//! - `values/`: the values cursor each encoding keeps across a page's steps, and the one
//!   `match` a step on how the page encodes its values.
//! - `mod.rs`: the page being read ([`ActivePage`]) and a ready page's steps,
//!   [`ReaderBuffers`] and [`StepTarget`], and loading the dictionary page.

mod header;
mod prepare;
mod values;

pub(super) use header::{PageEncoding, ParsedHeader, parse_page_header};
pub(super) use prepare::StoredBody;
pub(super) use values::{DeltaByteArrayState, ValuesBuffers};

use super::chunk::{ChunkPlan, ValuesLayout};
use super::layout::dictionary::{
    DictionaryBuffer, INDEX_BLOCK_LEN, IndexBuf, decode_indices_into, dictionary_size_max,
};
use super::layout::{PageEntries, SlotValidity, Step, ValuesDecode, ValuesTarget};
use super::levels::{LevelsTarget, PageLevels, RepeatedSkip, RepetitionLevels};
use super::output::{AncestorOutput, AncestorState, ChunkBytes, Stopped};
use super::predicate::dict_match_bit;
use super::repeated::{
    LeafLevels, RepeatedLevelsInput, SlotLevel, WalkBudget, WalkProgress, WalkStop, decode_repeated,
};
use super::selection::RowSelectionMut;
use crate::encoding::rle::{IntRleDecoder, RleChunk};
use crate::errors::{PageError, PageReadError, ReadError};
use crate::page::{
    Codec, Codecs, LevelsEncoding, PageLayout, V2LevelsSizes, decompress_section, ensure_scratch,
    frame_v2_body,
};
use header::PageFormat;
use prepare::{PendingPage, Prepared};
use values::{PlainCursor, ValuesState, dictionary_indices};

/// The reader's reusable buffers borrowed once per call for preparing and decoding pages.
pub(in crate::column) struct ReaderBuffers<'a> {
    pub(in crate::column) codecs: &'a mut Codecs,
    /// A page decompressed to be read.
    pub(in crate::column) scratch: &'a mut Vec<u8>,
    pub(in crate::column) values: ValuesBuffers<'a>,
}

/// The caller's buffers one step writes: the bitmaps its levels write, and its values.
/// The step's first slot is at `values.bit_offset` in every bitmap.
pub(super) struct StepTarget<'a, 'b> {
    pub(super) levels: LevelsTarget<'a, 'b>,
    pub(super) values: ValuesTarget<'a>,
}

/// What one repeated decode step consumed and wrote.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RepeatedStep {
    /// Page entries consumed from both level streams.
    pub(super) entries: u32,
    /// Row starts (`rep == 0`) among those entries.
    pub(super) row_starts: u32,
    /// Leaf slots, values, and value bytes written (and `output_full` if variable
    /// string bytes filled).
    pub(super) step: Step,
    /// Why the level walk stopped.
    pub(super) walk_stop: WalkStop,
}

/// Where a prepared page's body sections live.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BodyStorage {
    /// Both levels and values are read straight from the caller's stored bytes.
    Stored,
    /// The whole body (a compressed V1 page, or a compressed V2 page with no stored
    /// levels) was decompressed into `scratch[..uncompressed_size]`.
    ScratchWhole,
    /// A compressed V2 page with uncompressed levels: levels stay in the caller's stored
    /// bytes, and only the values section was decompressed into `scratch[..values_size]`.
    ScratchValues,
}

/// The framed sections of a prepared page's body, resolved from `stored` and/or `scratch`.
#[derive(Clone, Copy)]
pub(super) struct BodySlices<'a> {
    pub(super) repetition_levels: &'a [u8],
    pub(super) definition_levels: &'a [u8],
    pub(super) values: &'a [u8],
}

impl BodyStorage {
    /// Resolves a framed page's sections from `stored` and/or `scratch` through `layout`.
    #[inline]
    pub(super) fn resolve<'a>(
        self,
        layout: PageLayout,
        stored: &'a [u8],
        scratch: &'a [u8],
    ) -> BodySlices<'a> {
        match self {
            Self::Stored => BodySlices {
                repetition_levels: layout.repetition_levels(stored),
                definition_levels: layout.definition_levels(stored),
                values: layout.values(stored),
            },
            Self::ScratchWhole => BodySlices {
                repetition_levels: layout.repetition_levels(scratch),
                definition_levels: layout.definition_levels(scratch),
                values: layout.values(scratch),
            },
            Self::ScratchValues => BodySlices {
                repetition_levels: layout.repetition_levels(stored),
                definition_levels: layout.definition_levels(stored),
                values: layout.values_unshifted(scratch),
            },
        }
    }
}

/// A data page whose checksum is verified, levels classified, and bytes ready to decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ReadyPage {
    /// Where the page's levels and values live.
    storage: BodyStorage,
    layout: PageLayout,
    levels: PageLevels,
    repetition_levels: RepetitionLevels,
    values: ValuesState,
}

impl ReadyPage {
    /// A ready PLAIN page, none of it read yet.
    const fn plain(storage: BodyStorage, layout: PageLayout, levels: PageLevels) -> Self {
        Self {
            storage,
            layout,
            levels,
            repetition_levels: RepetitionLevels::None,
            values: ValuesState::plain(),
        }
    }

    /// Decodes the entries of `target`'s slots from `body`, into `target`, fewer only
    /// when byte arrays fill the values buffer.
    fn decode_step(
        &mut self,
        body: BodySlices<'_>,
        plan: ChunkPlan,
        target: StepTarget<'_, '_>,
        values_buffers: &mut ValuesBuffers<'_>,
        page: PageEntries,
    ) -> Result<Step, PageReadError> {
        let StepTarget {
            levels: mut levels_target,
            values: values_target,
        } = target;
        // Every entry of a column without repetition fills one slot.
        let entry_count = values_target.slot_count;
        let bit_offset = values_target.bit_offset;
        let levels = body.definition_levels;
        let values = body.values;
        let levels_before = self.levels;
        let slot_validity =
            self.levels
                .decode(levels, &mut levels_target, bit_offset, entry_count)?;
        let step = self.values.decode_step(
            values,
            plan,
            slot_validity,
            values_target,
            values_buffers,
            page,
        )?;
        if step.slots < entry_count {
            // Byte arrays filled the values buffer: rewind levels and ancestor null counts
            // to the slot that did not fit, where the next read resumes.
            self.levels.rewind_step(
                levels_before,
                levels,
                &mut levels_target,
                bit_offset,
                step.slots..entry_count,
            )?;
        }
        // The page's last entry ends its values: bytes or delta values left over are an
        // error, and for split values, levels that disagree with the streams' length. This
        // is the one place that is checked, for every stored form and encoding.
        if step.slots == page.left {
            self.values.check_page_end(
                plan.stored_form,
                values,
                page.count,
                values_buffers.delta_byte_array,
            )?;
        }
        Ok(step)
    }

    /// Decodes one step of a repeated page from `body`: walks both level streams up to the
    /// row, leaf-slot, and ancestor budgets, decodes the leaf values for the slots opened,
    /// and re-walks to `step.slots` if variable-width string bytes filled partway through.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal page step passing page body, plan, targets, buffers, and budgets"
    )]
    fn decode_repeated_step(
        &mut self,
        body: BodySlices<'_>,
        plan: ChunkPlan,
        target: StepTarget<'_, '_>,
        values_buffers: &mut ValuesBuffers<'_>,
        page: PageEntries,
        row_start_budget: u32,
        must_start_row: bool,
        page_offset: u64,
    ) -> Result<RepeatedStep, ReadError> {
        let StepTarget {
            levels: mut levels_target,
            values: mut values_target,
        } = target;
        let at_page = |source| ReadError::page(page_offset, source);
        if must_start_row {
            self.repetition_levels
                .check_starts_row(body.repetition_levels, plan.repetition_level_max)
                .map_err(at_page)?;
        }
        let bit_offset = values_target.bit_offset;
        let budget = WalkBudget {
            entry_count: page.left,
            row_start_count: row_start_budget,
            leaf_slot_count: values_target.slot_count,
        };
        let levels_input = repeated_levels_input(body, plan, bit_offset, budget);
        let (rep_before, def_before) = (self.repetition_levels, self.levels);
        let saved_ancestors =
            AncestorSnapshot::capture_if_variable(plan.values_layout(), levels_target.ancestors);
        let mut walk = decode_repeated(
            &mut self.levels,
            &mut self.repetition_levels,
            levels_input,
            &mut levels_target,
        )
        .map_err(at_page)?;
        if matches!(walk.stop, WalkStop::OffsetsLimit { .. }) {
            return Err(ReadError::OffsetsBeyondLimit);
        }
        let step = if walk.leaf_slot_count > 0 {
            let slot_validity = repeated_slot_validity(
                walk.leaf_slot_count,
                walk.value_count,
                levels_target.leaf.as_deref(),
                bit_offset,
            );
            narrow_values_target(
                &mut values_target,
                plan.values_layout(),
                walk.leaf_slot_count,
            );
            let step_page = PageEntries {
                count: page.count,
                left: walk.leaf_slot_count,
                all_valid_page: false,
            };
            let step = self
                .values
                .decode_step(
                    body.values,
                    plan,
                    slot_validity,
                    values_target,
                    values_buffers,
                    step_page,
                )
                .map_err(at_page)?;
            if step.slots < walk.leaf_slot_count {
                walk = self
                    .rewalk_repeated_step(
                        rep_before,
                        def_before,
                        saved_ancestors,
                        levels_input,
                        walk.entry_count,
                        row_start_budget,
                        step.slots,
                        &mut levels_target,
                    )
                    .map_err(at_page)?;
                debug_assert_eq!(walk.leaf_slot_count, step.slots);
                debug_assert_eq!(walk.value_count, step.values);
            }
            step
        } else {
            Step::whole(0, 0, 0)
        };
        if walk.entry_count == page.left {
            self.values
                .check_page_end(
                    plan.stored_form,
                    body.values,
                    page.count,
                    values_buffers.delta_byte_array,
                )
                .map_err(at_page)?;
        }
        Ok(RepeatedStep {
            entries: walk.entry_count,
            row_starts: walk.row_start_count,
            step,
            walk_stop: walk.stop,
        })
    }

    /// Cold rollback for variable-width string `OutputFull` mid-step: restores the level
    /// decoders and ancestor counts, then re-walks to the exact leaf slot `kept_slots`.
    #[cold]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "cold rollback restoring pre-step decoders and ancestor counts"
    )]
    fn rewalk_repeated_step(
        &mut self,
        rep_before: RepetitionLevels,
        def_before: PageLevels,
        saved_ancestors: AncestorSnapshot,
        levels_input: RepeatedLevelsInput<'_>,
        entry_count: u32,
        row_start_budget: u32,
        kept_slots: u32,
        levels_target: &mut LevelsTarget<'_, '_>,
    ) -> Result<WalkProgress, PageReadError> {
        self.repetition_levels = rep_before;
        self.levels = def_before;
        saved_ancestors.restore(levels_target.ancestors);
        let rewalk_budget = WalkBudget {
            entry_count,
            row_start_count: row_start_budget,
            leaf_slot_count: kept_slots,
        };
        decode_repeated(
            &mut self.levels,
            &mut self.repetition_levels,
            RepeatedLevelsInput {
                budget: rewalk_budget,
                ..levels_input
            },
            levels_target,
        )
    }

    /// Passes over `count` entries of `body`, fewer than the page has left, advancing the
    /// definition levels and values cursors without writing anything.
    ///
    /// Repetition levels are never deferred in `skip_pending`: on a repeated page,
    /// `skip_repeated` advances `repetition_levels` immediately and only defers definition
    /// levels and values.
    fn skip_entries(
        &mut self,
        body: BodySlices<'_>,
        count: u32,
        plan: ChunkPlan,
        page_entry_count: u32,
        delta_byte_array: &mut DeltaByteArrayState,
    ) -> Result<(), PageReadError> {
        let value_count = self.levels.skip(body.definition_levels, count)?;
        self.values.skip(
            body.values,
            value_count,
            plan.stored_form,
            page_entry_count,
            delta_byte_array,
        )
    }

    /// Walks `selection.row_count()` rows of a nullable page in 256-row blocks, decoding
    /// definition levels into `validity_buf` and invoking `on_block` with each block's
    /// classified validity and sliced mutable selection.
    fn for_each_nullable_block(
        &mut self,
        def_levels: &[u8],
        page_offset: u64,
        selection: &mut RowSelectionMut<'_>,
        validity_buf: &mut [u8; 32],
        mut on_block: impl FnMut(
            &mut ValuesState,
            BlockValidity,
            &mut [u8; 32],
            &mut RowSelectionMut<'_>,
        ) -> Result<(), PageReadError>,
    ) -> Result<(), ReadError> {
        let row_count = selection.row_count();
        let mut done = 0_u32;
        while done < row_count {
            let block = (row_count - done).min(256);
            let mut target = LevelsTarget {
                leaf: Some(&mut validity_buf[..]),
                ancestors: &mut [],
            };
            let validity = match self
                .levels
                .decode(def_levels, &mut target, 0, block)
                .map_err(|source| ReadError::page(page_offset, source))?
            {
                SlotValidity::AllValid => BlockValidity::AllValid,
                SlotValidity::AllNull => BlockValidity::AllNull,
                SlotValidity::Mixed(mask) => BlockValidity::Mixed {
                    valid_count: mask.ones_count,
                },
            };
            let Some(mut block_sel) = selection.slice_mut(done, block) else {
                debug_assert!(false, "block within selection bounds");
                break;
            };
            on_block(&mut self.values, validity, validity_buf, &mut block_sel)
                .map_err(|source| ReadError::page(page_offset, source))?;
            done += block;
        }
        Ok(())
    }
}

/// Validity classification for one 256-row nullable filter block, decoupled from the
/// mutable borrow of `validity_buf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockValidity {
    AllValid,
    AllNull,
    Mixed { valid_count: u32 },
}

/// Immutable context shared across dictionary filter calls on one page.
#[derive(Clone, Copy)]
struct DictFilter<'a> {
    indices: &'a [u8],
    dict_len: u32,
    match_bits: &'a [u64],
}

/// Builds the [`RepeatedLevelsInput`] for one repeated-page step.
#[inline]
fn repeated_levels_input(
    body: BodySlices<'_>,
    plan: ChunkPlan,
    bit_offset: usize,
    budget: WalkBudget,
) -> RepeatedLevelsInput<'_> {
    RepeatedLevelsInput {
        rep_bytes: body.repetition_levels,
        def_bytes: body.definition_levels,
        leaf: LeafLevels {
            slot: SlotLevel {
                depth: plan.repetition_level_max,
                definition_level: plan.leaf_slot_definition_level,
            },
            definition_level_max: plan.definition_level_max,
        },
        leaf_nullable: plan.leaf_nullable(),
        bit_offset: u32::try_from(bit_offset).unwrap_or(u32::MAX),
        budget,
    }
}

/// Builds the [`SlotValidity`] view for `leaf_slot_count` (`> 0`) leaf slots opened by a
/// repeated walk, of which `value_count` hold non-null values.
#[inline]
fn repeated_slot_validity(
    leaf_slot_count: u32,
    value_count: u32,
    leaf_bitmap: Option<&[u8]>,
    bit_offset: usize,
) -> SlotValidity<'_> {
    debug_assert!(
        value_count == leaf_slot_count || value_count == 0 || leaf_bitmap.is_some(),
        "mixed repeated step requires a leaf validity bitmap"
    );
    SlotValidity::from_counts(
        leaf_slot_count,
        value_count,
        leaf_bitmap.unwrap_or(&[]),
        bit_offset,
    )
}

/// Narrows `target` from its full available leaf-slot room down to the `slot_count` slots
/// that the repeated level walk actually opened.
#[inline]
fn narrow_values_target(target: &mut ValuesTarget<'_>, layout: ValuesLayout, slot_count: u32) {
    match layout {
        ValuesLayout::Fixed { value_size } => {
            let bytes = slot_count as usize * value_size as usize;
            let values = std::mem::take(&mut target.values);
            target.values = &mut values[..bytes];
        }
        ValuesLayout::Bitmap => {}
        ValuesLayout::Variable => {
            let bytes = slot_count as usize * 4;
            let offsets = std::mem::take(&mut target.offsets);
            target.offsets = &mut offsets[..bytes];
        }
    }
    target.slot_count = slot_count;
}

/// Snapshot of attached ancestors' counts before a variable-width repeated step, so an
/// `OutputFull` rollback can restore them without heap allocation in the common case.
enum AncestorSnapshot {
    /// No tracked ancestors (or non-variable layout): avoids zero-initializing the inline
    /// 96-byte array on every step.
    Empty,
    Inline {
        states: [AncestorState; 8],
        len: usize,
    },
    Heap(Vec<AncestorState>),
}

impl AncestorSnapshot {
    #[inline]
    fn capture_if_variable(layout: ValuesLayout, ancestors: &[AncestorOutput<'_>]) -> Self {
        if !matches!(layout, ValuesLayout::Variable) || ancestors.is_empty() {
            return Self::Empty;
        }
        Self::capture_non_empty(ancestors)
    }

    #[inline(never)]
    fn capture_non_empty(ancestors: &[AncestorOutput<'_>]) -> Self {
        if ancestors.len() <= 8 {
            let mut states = [AncestorState::default(); 8];
            for (dst, src) in states.iter_mut().zip(ancestors) {
                *dst = src.state;
            }
            Self::Inline {
                states,
                len: ancestors.len(),
            }
        } else {
            Self::Heap(ancestors.iter().map(|src| src.state).collect())
        }
    }

    fn restore(self, ancestors: &mut [AncestorOutput<'_>]) {
        let slice = match &self {
            Self::Empty => return,
            Self::Inline { states, len } => &states[..*len],
            Self::Heap(vec) => vec.as_slice(),
        };
        for (dst, &state) in ancestors.iter_mut().zip(slice) {
            dst.state = state;
        }
    }
}

/// Preparation state of an [`ActivePage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PageState {
    /// Body not yet fetched, checksummed, or decompressed.
    Pending,
    /// A V2 repeated page partially skipped by walking its uncompressed repetition
    /// levels directly from stored bytes, without verifying CRC, decompressing values,
    /// or touching `scratch`.
    V2RepetitionOnly(RepetitionLevels),
    /// Body fetched, checksummed, decompressed (if needed), levels classified, and
    /// values cursor started.
    Ready(ReadyPage),
}

/// A data page, or the dictionary page, being read or skipped.
///
/// The reader updates its active page in place, batch after batch. The ready state sits
/// beside the header's facts, not replacing them, so the read loop can prepare a page and
/// keep a reference to it without copying the page out of the reader and back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ActivePage {
    /// Entries in the page (`> 0` for a data page).
    entry_count: u32,
    /// Entries not yet read or skipped (`1..=entry_count` between calls).
    entry_count_left: u32,
    /// Entries skipped that `state`'s cursors have not been moved past yet.
    ///
    /// A skip only counts. The page is prepared, and its cursors catch up, when a read
    /// next needs it, so a page that is skipped through in pieces is never fetched,
    /// checksummed, or decompressed.
    skip_pending: u32,
    /// Header `row_count` for a version 2 data page (used for header-only whole-page
    /// skips); `0` for V1 and dictionary pages. Sits in the 4-byte padding ahead of
    /// `pending` so `ActivePage` stays 208 bytes.
    v2_row_count: u32,
    /// What the page header says about the body.
    pending: PendingPage,
    /// `Pending` until a read or V1 skip needs the body, or `V2RepetitionOnly` while a
    /// V2 repeated page is being partially skipped.
    state: PageState,
}

// The reader starts one of these a page, in place: its size is the cost of that. The
// largest values state is a `DELTA_LENGTH_BYTE_ARRAY` section's decoder, a delta stream's
// and the offset of its next value, which took it from 176 bytes to 184. A
// `DELTA_BYTE_ARRAY` section's two streams would take it past 240, so that decoder is the
// reader's (`DeltaByteArrayState`). Repeated data keeps both of its own in the page: the
// repetition levels' section in `PageLayout`, which took it to 192 bytes, and their
// decoder in `ReadyPage`, which takes it to 208. Growing a page start by those 24 bytes
// measured as noise on every regression entry, `int32_small_pages` included ("Decision
// 4" in `docs/subsystems/columns.md`).
const _: () = assert!(size_of::<ActivePage>() <= 208);

impl ActivePage {
    /// A page of `entry_count` entries, none read yet. Only a dictionary page may have
    /// none.
    pub(super) const fn new(entry_count: u32, v2_row_count: u32, pending: PendingPage) -> Self {
        // A PLAIN page with no levels and nothing to verify or decompress is its values as
        // stored, so it starts ready without a call to prepare it (measured at 12–17% of
        // `int32_small_pages` reads; `docs/perf/column-read.md`).
        let has_no_v2_level_bytes = match pending.format {
            PageFormat::V1 => true,
            PageFormat::V2(sizes) => {
                sizes.repetition_levels_size == 0 && sizes.definition_levels_size == 0
            }
        };
        let is_stored_values = has_no_v2_level_bytes
            && pending.definition_levels.is_none()
            && matches!(pending.encoding, PageEncoding::Plain)
            && pending.codec.is_none()
            && pending.body.crc.is_none();
        let state = if is_stored_values {
            let layout = PageLayout::values_only(pending.body.size);
            PageState::Ready(ReadyPage::plain(
                BodyStorage::Stored,
                layout,
                PageLevels::AllValid,
            ))
        } else {
            PageState::Pending
        };
        Self {
            entry_count,
            entry_count_left: entry_count,
            skip_pending: 0,
            v2_row_count,
            pending,
            state,
        }
    }

    /// Total entries in this page (`> 0` for a data page).
    pub(super) const fn entry_count(&self) -> u32 {
        self.entry_count
    }

    /// Entries not yet read or skipped.
    pub(super) const fn entries_left(&self) -> u32 {
        self.entry_count_left
    }

    /// Whether this is a version 2 data page.
    pub(super) const fn is_v2(&self) -> bool {
        self.pending.is_v2()
    }

    /// Whether this data page's values are dictionary-encoded.
    pub(super) const fn uses_dictionary(&self) -> bool {
        matches!(self.pending.encoding, PageEncoding::Dictionary(_))
    }

    /// Whether this data page's values use `RLE` `BOOLEAN` encoding.
    pub(super) const fn is_rle_boolean(&self) -> bool {
        matches!(self.pending.encoding, PageEncoding::RleBoolean)
    }

    /// Whether this page currently holds decompressed bytes in `ColumnReader`'s `scratch`.
    pub(super) const fn uses_scratch(&self) -> bool {
        matches!(
            self.state,
            PageState::Ready(ReadyPage {
                storage: BodyStorage::ScratchWhole | BodyStorage::ScratchValues,
                ..
            })
        )
    }

    /// Whether no entries of this page have been read or skipped yet.
    pub(super) const fn is_at_start(&self) -> bool {
        self.entry_count_left == self.entry_count
    }

    /// Whether a step must verify that the next entry starts a row (`rep == 0`): V2 pages
    /// already verified entry 0 in `PendingPage::frame`.
    const fn needs_row_start_check(&self, must_start_row: bool) -> bool {
        must_start_row && !(self.is_v2() && self.is_at_start())
    }

    /// The header's `row_count` when this is an untouched version 2 data page that can be
    /// skipped whole from its header alone.
    pub(super) const fn v2_whole_row_count(&self) -> Option<u32> {
        if self.pending.is_v2()
            && self.entry_count_left == self.entry_count
            && self.skip_pending == 0
        {
            Some(self.v2_row_count)
        } else {
            None
        }
    }

    /// Passes over `count` entries (`<= entries_left`) without touching the page's body.
    pub(super) const fn skip(&mut self, count: u32) {
        debug_assert!(count <= self.entry_count_left);
        self.entry_count_left -= count;
        self.skip_pending += count;
    }

    /// Prepares a pending page into `PageState::Ready` and returns a mutable reference to
    /// the ready state.
    ///
    /// Kept out of line because it runs once per page; [`Self::resolve_body`] handles the
    /// already-ready fast path inline before calling this.
    ///
    /// Returns `Ok(Err(stop))` when `bytes` does not hold the page's body.
    #[inline(never)]
    fn prepare_state<'s>(
        pending: &PendingPage,
        entry_count: u32,
        state: &'s mut PageState,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
    ) -> Result<Result<&'s mut ReadyPage, Stopped>, ReadError> {
        let existing_repetition = match *state {
            PageState::V2RepetitionOnly(rep_levels) => Some(rep_levels),
            PageState::Pending | PageState::Ready(_) => None,
        };
        let Some(prepared) =
            pending.prepare_ready(bytes, entry_count, plan, buffers, existing_repetition)?
        else {
            return Ok(Err(pending.body.missing_bytes()));
        };
        *state = PageState::Ready(prepared);
        match state {
            PageState::Ready(ready) => Ok(Ok(ready)),
            PageState::Pending | PageState::V2RepetitionOnly(_) => {
                Ok(Err(pending.body.missing_bytes()))
            }
        }
    }

    /// Ensures this page is prepared and resolves its body slices together with the
    /// values buffers. When `flush_skip` is true, any deferred `skip_pending` entries are
    /// skipped before returning. Returns `Ok(Err(stop))` when `bytes` does not hold the
    /// page's body.
    #[inline]
    fn resolve_body<'s, 'b, 'c>(
        &'s mut self,
        bytes: ChunkBytes<'b>,
        plan: ChunkPlan,
        buffers: &'b mut ReaderBuffers<'c>,
        flush_skip: bool,
    ) -> Result<
        Result<(&'s mut ReadyPage, BodySlices<'b>, &'b mut ValuesBuffers<'c>), Stopped>,
        ReadError,
    > {
        let ready = match &mut self.state {
            PageState::Ready(ready) => ready,
            state @ (PageState::Pending | PageState::V2RepetitionOnly(_)) => {
                match Self::prepare_state(
                    &self.pending,
                    self.entry_count,
                    state,
                    bytes,
                    plan,
                    buffers,
                )? {
                    Ok(ready) => ready,
                    Err(stop) => return Ok(Err(stop)),
                }
            }
        };
        let ReaderBuffers {
            scratch,
            values: values_buffers,
            ..
        } = buffers;
        let stored = match ready.storage {
            BodyStorage::Stored | BodyStorage::ScratchValues => {
                let Some(stored) = self.pending.body.fetch(bytes) else {
                    return Ok(Err(self.pending.body.missing_bytes()));
                };
                stored
            }
            BodyStorage::ScratchWhole => &[],
        };
        let body = ready.storage.resolve(ready.layout, stored, scratch);
        if flush_skip && self.skip_pending > 0 {
            ready
                .skip_entries(
                    body,
                    self.skip_pending,
                    plan,
                    self.entry_count,
                    values_buffers.delta_byte_array,
                )
                .map_err(|source| ReadError::page(self.pending.body.page_offset, source))?;
            self.skip_pending = 0;
        }
        Ok(Ok((ready, body, values_buffers)))
    }

    /// Decodes the entries of `target`'s slots (`1..=entries_left`) into `target`,
    /// preparing the page first if no read has needed it yet. Fewer are decoded only when
    /// byte arrays fill the values buffer.
    ///
    /// Returns `Ok(Err(stop))` when `bytes` does not hold the page's body.
    pub(super) fn read(
        &mut self,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
        mut target: StepTarget<'_, '_>,
    ) -> Result<Result<Step, Stopped>, ReadError> {
        // Every entry of a column without repetition fills one slot.
        let entry_count = target.values.slot_count;
        debug_assert!(entry_count > 0);
        debug_assert!(entry_count <= self.entry_count_left);
        // A fixed-width batch that takes the page whole can be decompressed into, when
        // its slots are the stored values as they are.
        let is_stored_values =
            plan.codes.is_none() && matches!(plan.values_decode, ValuesDecode::Fixed(_));
        if matches!(self.state, PageState::Pending)
            && entry_count == self.entry_count
            && is_stored_values
        {
            match self.pending.prepare_or_direct(
                bytes,
                self.entry_count,
                plan,
                buffers,
                target.values.values,
            )? {
                Prepared::Ready(ready) => self.state = PageState::Ready(ready),
                Prepared::Written => {
                    PageLevels::fill_all_valid(
                        &mut target.levels,
                        target.values.bit_offset,
                        entry_count,
                    );
                    self.entry_count_left = 0;
                    return Ok(Ok(Step::whole(
                        entry_count,
                        entry_count,
                        target.values.values.len(),
                    )));
                }
                Prepared::Missing(stop) => return Ok(Err(stop)),
            }
        }
        let page_offset = self.pending.body.page_offset;
        let page_entry_count = self.entry_count;
        let page_entry_count_left = self.entry_count_left;
        let (ready, buf, values_buffers) = match self.resolve_body(bytes, plan, buffers, true)? {
            Ok(resolved) => resolved,
            Err(stop) => return Ok(Err(stop)),
        };
        let page = PageEntries {
            count: page_entry_count,
            left: page_entry_count_left,
            all_valid_page: matches!(ready.levels, PageLevels::AllValid),
        };
        let step = ready
            .decode_step(buf, plan, target, values_buffers, page)
            .map_err(|source| ReadError::page(page_offset, source))?;
        // A step's slots are as many of the page's entries.
        self.entry_count_left -= step.slots;
        Ok(Ok(step))
    }

    /// Decodes one step of a repeated page into `target`, preparing the page first if
    /// needed.
    ///
    /// `target.values.slot_count` is the caller's available leaf-slot room. Returns
    /// `Ok(Err(stop))` when `bytes` does not hold the page's body.
    pub(super) fn read_repeated(
        &mut self,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
        target: StepTarget<'_, '_>,
        row_start_budget: u32,
        must_start_row: bool,
    ) -> Result<Result<RepeatedStep, Stopped>, ReadError> {
        debug_assert!(plan.repeated());
        debug_assert!(self.entry_count_left > 0);
        let page_offset = self.pending.body.page_offset;
        let must_check_row_start = self.needs_row_start_check(must_start_row);
        let page = PageEntries {
            count: self.entry_count,
            left: self.entry_count_left,
            all_valid_page: false,
        };
        let (ready, buf, values_buffers) = match self.resolve_body(bytes, plan, buffers, true)? {
            Ok(resolved) => resolved,
            Err(stop) => return Ok(Err(stop)),
        };
        let repeated = ready.decode_repeated_step(
            buf,
            plan,
            target,
            values_buffers,
            page,
            row_start_budget,
            must_check_row_start,
            page_offset,
        )?;
        self.entry_count_left -= repeated.entries;
        Ok(Ok(repeated))
    }

    /// Evaluates `IsNull` (`is_null == true`) or `IsNotNull` (`is_null == false`) over
    /// `selection.row_count()` (`<= entries_left`) rows of this page using only its
    /// definition levels, without decoding values.
    ///
    /// For an unprepared V2 page consumed through its end (`row_count == entries_left`),
    /// reads only the uncompressed definition levels directly from stored `bytes` without
    /// verifying CRC, decompressing values, or touching `scratch` or `codecs`.
    pub(super) fn filter_nullness(
        &mut self,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
        is_null: bool,
        selection: &mut RowSelectionMut<'_>,
        validity_buf: &mut [u8; 32],
    ) -> Result<Option<Stopped>, ReadError> {
        let row_count = selection.row_count();
        debug_assert!(row_count > 0 && row_count <= self.entry_count_left);
        let page_offset = self.pending.body.page_offset;
        let page_entry_count = self.entry_count;
        let remaining_after = self.entry_count_left - row_count;
        if remaining_after == 0
            && matches!(self.state, PageState::Pending)
            && let PageFormat::V2(sizes) = self.pending.format
        {
            return self.filter_v2_nullness_only(
                bytes,
                sizes,
                plan,
                is_null,
                selection,
                validity_buf,
            );
        }
        let (ready, body, values_buffers) = match self.resolve_body(bytes, plan, buffers, true)? {
            Ok(resolved) => resolved,
            Err(stop) => return Ok(Some(stop)),
        };
        match ready.levels {
            PageLevels::AllValid => {
                if is_null {
                    selection.fill(false);
                }
                self.skip(row_count);
            }
            PageLevels::AllNull { .. } => {
                if !is_null {
                    selection.fill(false);
                }
                self.skip(row_count);
            }
            PageLevels::Flat(_) | PageLevels::Nested { .. } | PageLevels::BitPackedMsb { .. } => {
                let values_passed = filter_levels_nullness(
                    &mut ready.levels,
                    body.definition_levels,
                    page_offset,
                    is_null,
                    selection,
                    validity_buf,
                )?;
                if remaining_after > 0 && values_passed > 0 {
                    ready
                        .values
                        .skip(
                            body.values,
                            values_passed,
                            plan.stored_form,
                            page_entry_count,
                            values_buffers.delta_byte_array,
                        )
                        .map_err(|source| ReadError::page(page_offset, source))?;
                }
                self.entry_count_left = remaining_after;
            }
        }
        Ok(None)
    }

    /// Evaluates `IsNull` / `IsNotNull` over the remaining rows of an unprepared V2 page
    /// directly from its uncompressed definition levels in stored `bytes`, without
    /// verifying CRC, decompressing values, or touching `scratch` or `codecs`.
    fn filter_v2_nullness_only(
        &mut self,
        bytes: ChunkBytes<'_>,
        sizes: V2LevelsSizes,
        plan: ChunkPlan,
        is_null: bool,
        selection: &mut RowSelectionMut<'_>,
        validity_buf: &mut [u8; 32],
    ) -> Result<Option<Stopped>, ReadError> {
        let page_offset = self.pending.body.page_offset;
        let layout = frame_v2_body(sizes, self.pending.uncompressed_size)
            .map_err(|source| ReadError::page(page_offset, PageReadError::from(source)))?;
        let levels_end = sizes.repetition_levels_size + sizes.definition_levels_size;
        if levels_end > self.pending.body.size {
            return Err(ReadError::page(
                page_offset,
                PageReadError::from(PageError::LevelsTruncated {
                    needed: u64::from(levels_end),
                    found: self.pending.body.size,
                }),
            ));
        }
        let body_offset = self.pending.body.offset;
        let Some(level_bytes) = bytes.from(body_offset).get(..levels_end as usize) else {
            return Ok(Some(Stopped::MissingBytes {
                start: body_offset,
                end: body_offset + u64::from(levels_end),
            }));
        };
        let def_bytes = layout.definition_levels(level_bytes);
        let mut levels = match self.pending.definition_levels {
            Some(encoding) => PageLevels::classify(
                def_bytes,
                encoding,
                plan.definition_level_max,
                self.entry_count,
            )
            .map_err(|source| ReadError::page(page_offset, source))?,
            None => PageLevels::AllValid,
        };
        if self.skip_pending > 0 {
            levels
                .skip(def_bytes, self.skip_pending)
                .map_err(|source| ReadError::page(page_offset, source))?;
        }
        match levels {
            PageLevels::AllValid => {
                if is_null {
                    selection.fill(false);
                }
            }
            PageLevels::AllNull { .. } => {
                if !is_null {
                    selection.fill(false);
                }
            }
            PageLevels::Flat(_) | PageLevels::Nested { .. } | PageLevels::BitPackedMsb { .. } => {
                filter_levels_nullness(
                    &mut levels,
                    def_bytes,
                    page_offset,
                    is_null,
                    selection,
                    validity_buf,
                )?;
            }
        }
        self.entry_count_left = 0;
        self.skip_pending = 0;
        Ok(None)
    }

    /// Evaluates a mixed-match dictionary predicate over `selection.row_count()`
    /// (`<= entries_left`) rows of this dictionary-encoded page using `dict_match_bits`,
    /// evaluating `RleChunk::Repeated` once per run and `RleChunk::Values` via bitset
    /// lookup.
    pub(super) fn filter_dictionary(
        &mut self,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
        dict_match_bits: &[u64],
        selection: &mut RowSelectionMut<'_>,
        validity_buf: &mut [u8; 32],
    ) -> Result<Option<Stopped>, ReadError> {
        let row_count = selection.row_count();
        debug_assert!(self.uses_dictionary());
        debug_assert!(row_count > 0 && row_count <= self.entry_count_left);
        let page_offset = self.pending.body.page_offset;
        let (ready, body, values_buffers) = match self.resolve_body(bytes, plan, buffers, true)? {
            Ok(resolved) => resolved,
            Err(stop) => return Ok(Some(stop)),
        };
        let dict_filter = DictFilter {
            indices: dictionary_indices(body.values),
            dict_len: values_buffers.dictionary.entry_count(),
            match_bits: dict_match_bits,
        };
        match ready.levels {
            PageLevels::AllNull { .. } => {
                selection.fill(false);
                self.skip(row_count);
            }
            PageLevels::AllValid => {
                let ValuesState::Dictionary { rle, .. } = &mut ready.values else {
                    debug_assert!(false, "filter_dictionary called on non-dictionary page");
                    return Ok(None);
                };
                filter_dict_dense(rle, dict_filter, values_buffers.index_buf, selection)
                    .map_err(|source| ReadError::page(page_offset, source))?;
                self.entry_count_left -= row_count;
            }
            PageLevels::Flat(_) | PageLevels::Nested { .. } | PageLevels::BitPackedMsb { .. } => {
                ready.for_each_nullable_block(
                    body.definition_levels,
                    page_offset,
                    selection,
                    validity_buf,
                    |values, validity, validity_buf, block_sel| {
                        let ValuesState::Dictionary { rle, .. } = values else {
                            debug_assert!(false, "filter_dictionary called on non-dictionary page");
                            return Ok(());
                        };
                        match validity {
                            BlockValidity::AllNull => {
                                block_sel.fill(false);
                                Ok(())
                            }
                            BlockValidity::AllValid => filter_dict_dense(
                                rle,
                                dict_filter,
                                values_buffers.index_buf,
                                block_sel,
                            ),
                            BlockValidity::Mixed { valid_count } => filter_dict_mixed_block(
                                rle,
                                dict_filter,
                                values_buffers.index_buf,
                                validity_buf,
                                valid_count,
                                block_sel,
                            ),
                        }
                    },
                )?;
                self.entry_count_left -= row_count;
            }
        }
        Ok(None)
    }

    /// Evaluates a `BOOLEAN` equality predicate (`col == target`) over
    /// `selection.row_count()` (`<= entries_left`) rows of this `RLE` `BOOLEAN` page,
    /// evaluating repeated runs once per run.
    pub(super) fn filter_rle_boolean(
        &mut self,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
        target: bool,
        selection: &mut RowSelectionMut<'_>,
        validity_buf: &mut [u8; 32],
    ) -> Result<Option<Stopped>, ReadError> {
        let row_count = selection.row_count();
        debug_assert!(self.is_rle_boolean());
        debug_assert!(row_count > 0 && row_count <= self.entry_count_left);
        let page_offset = self.pending.body.page_offset;
        let page_entry_count = self.entry_count;
        let remaining_after = self.entry_count_left - row_count;
        let (ready, body, _) = match self.resolve_body(bytes, plan, buffers, true)? {
            Ok(resolved) => resolved,
            Err(stop) => return Ok(Some(stop)),
        };
        match ready.levels {
            PageLevels::AllNull { .. } => {
                selection.fill(false);
                self.skip(row_count);
            }
            PageLevels::AllValid => {
                let ValuesState::RleBoolean(rle) = &mut ready.values else {
                    debug_assert!(false, "filter_rle_boolean called on non-RLE-boolean page");
                    return Ok(None);
                };
                rle.filter_dense(body.values, target, selection)
                    .map_err(|source| ReadError::page(page_offset, source))?;
                if remaining_after == 0 {
                    rle.check_page_end(body.values, page_entry_count)
                        .map_err(|source| ReadError::page(page_offset, source))?;
                }
                self.entry_count_left = remaining_after;
            }
            PageLevels::Flat(_) | PageLevels::Nested { .. } | PageLevels::BitPackedMsb { .. } => {
                ready.for_each_nullable_block(
                    body.definition_levels,
                    page_offset,
                    selection,
                    validity_buf,
                    |values, validity, validity_buf, block_sel| {
                        let ValuesState::RleBoolean(rle) = values else {
                            debug_assert!(
                                false,
                                "filter_rle_boolean called on non-RLE-boolean page"
                            );
                            return Ok(());
                        };
                        match validity {
                            BlockValidity::AllNull => {
                                block_sel.fill(false);
                                Ok(())
                            }
                            BlockValidity::AllValid => {
                                rle.filter_dense(body.values, target, block_sel)
                            }
                            BlockValidity::Mixed { valid_count } => {
                                let block = block_sel.row_count();
                                let mut bool_buf = [0_u8; 32];
                                let values_target = ValuesTarget {
                                    values: &mut bool_buf,
                                    offsets: &mut [],
                                    bit_offset: 0,
                                    base_offset: 0,
                                    slot_count: block,
                                };
                                let slot_validity =
                                    SlotValidity::from_counts(block, valid_count, validity_buf, 0);
                                rle.decode_step(body.values, slot_validity, values_target)?;
                                let byte_count = (block as usize).div_ceil(8);
                                for i in 0..byte_count {
                                    let matched = if target { bool_buf[i] } else { !bool_buf[i] };
                                    bool_buf[i] = validity_buf[i] & matched;
                                }
                                block_sel.and_range(0, &bool_buf, 0, block);
                                Ok(())
                            }
                        }
                    },
                )?;
                if remaining_after == 0
                    && let ValuesState::RleBoolean(rle) = &mut ready.values
                {
                    rle.check_page_end(body.values, page_entry_count)
                        .map_err(|source| ReadError::page(page_offset, source))?;
                }
                self.entry_count_left = remaining_after;
            }
        }
        Ok(None)
    }

    /// Walks only the repetition levels of this repeated page to skip up to
    /// `row_start_budget` row starts (stopping right before the next row start).
    ///
    /// On an unprepared V2 page, repetition levels are read directly from stored `bytes`
    /// without verifying CRC, decompressing values, or touching `buffers.scratch` or
    /// `buffers.codecs`. Definition levels and values are not decoded here: the skipped
    /// entry count is recorded in `skip_pending` and caught up lazily if a later `read`
    /// needs the rest of this page. Returns `Ok(Ok(skip))`, or `Ok(Err(stop))` when
    /// `bytes` does not hold the needed bytes.
    pub(super) fn skip_repeated(
        &mut self,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
        row_start_budget: u32,
        must_start_row: bool,
    ) -> Result<Result<RepeatedSkip, Stopped>, ReadError> {
        debug_assert!(plan.repeated());
        debug_assert!(self.entry_count_left > 0);
        let skip = if let (
            PageState::Pending | PageState::V2RepetitionOnly(_),
            PageFormat::V2(sizes),
            Some(rep_encoding),
        ) = (
            self.state,
            self.pending.format,
            self.pending.repetition_levels,
        ) {
            let existing = match self.state {
                PageState::V2RepetitionOnly(rep_levels) => Some(rep_levels),
                PageState::Pending | PageState::Ready(_) => None,
            };
            match self.skip_v2_repetition_only(
                existing,
                bytes,
                sizes.repetition_levels_size,
                rep_encoding,
                plan,
                row_start_budget,
            )? {
                Ok(res) => res,
                Err(stop) => return Ok(Err(stop)),
            }
        } else {
            let page_offset = self.pending.body.page_offset;
            let entry_count_left = self.entry_count_left;
            let must_check_row_start = self.needs_row_start_check(must_start_row);
            let (ready, body, _) = match self.resolve_body(bytes, plan, buffers, false)? {
                Ok(resolved) => resolved,
                Err(stop) => return Ok(Err(stop)),
            };
            skip_repetition_rows(
                &mut ready.repetition_levels,
                body.repetition_levels,
                plan.repetition_level_max,
                entry_count_left,
                row_start_budget,
                must_check_row_start,
                page_offset,
            )?
        };
        self.entry_count_left -= skip.entries;
        self.skip_pending += skip.entries;
        Ok(Ok(skip))
    }

    /// Walks only the uncompressed repetition levels of an unprepared V2 repeated page
    /// directly from stored `bytes`, without verifying CRC, decompressing values, or
    /// touching `scratch` or `codecs`.
    fn skip_v2_repetition_only(
        &mut self,
        existing: Option<RepetitionLevels>,
        bytes: ChunkBytes<'_>,
        rep_size: u32,
        rep_encoding: LevelsEncoding,
        plan: ChunkPlan,
        row_start_budget: u32,
    ) -> Result<Result<RepeatedSkip, Stopped>, ReadError> {
        let body_offset = self.pending.body.offset;
        let Some(rep_bytes) = bytes.from(body_offset).get(..rep_size as usize) else {
            return Ok(Err(Stopped::MissingBytes {
                start: body_offset,
                end: body_offset + u64::from(rep_size),
            }));
        };
        let page_offset = self.pending.body.page_offset;
        let mut rep_levels = if let Some(repetition) = existing {
            repetition
        } else {
            RepetitionLevels::new(
                rep_bytes,
                rep_encoding,
                plan.repetition_level_max,
                self.entry_count,
            )
            .map_err(|source| ReadError::page(page_offset, source))?
        };
        let result = skip_repetition_rows(
            &mut rep_levels,
            rep_bytes,
            plan.repetition_level_max,
            self.entry_count_left,
            row_start_budget,
            existing.is_none(),
            page_offset,
        )?;
        self.state = PageState::V2RepetitionOnly(rep_levels);
        Ok(Ok(result))
    }
}

/// Evaluates `IsNull` (`is_null == true`) or `IsNotNull` (`is_null == false`) over
/// `selection.row_count()` rows from `levels` and `def_levels` in 256-row blocks,
/// returning the number of non-null values passed.
fn filter_levels_nullness(
    levels: &mut PageLevels,
    def_levels: &[u8],
    page_offset: u64,
    is_null: bool,
    selection: &mut RowSelectionMut<'_>,
    validity_buf: &mut [u8; 32],
) -> Result<u32, ReadError> {
    let row_count = selection.row_count();
    let mut done = 0_u32;
    let mut values_passed = 0_u32;
    while done < row_count {
        let block = (row_count - done).min(256);
        let mut target = LevelsTarget {
            leaf: Some(&mut validity_buf[..]),
            ancestors: &mut [],
        };
        let validity = levels
            .decode(def_levels, &mut target, 0, block)
            .map_err(|source| ReadError::page(page_offset, source))?;
        let Some(mut block_sel) = selection.slice_mut(done, block) else {
            debug_assert!(false, "block within selection bounds");
            break;
        };
        match validity {
            SlotValidity::AllValid => {
                values_passed += block;
                if is_null {
                    block_sel.fill(false);
                }
            }
            SlotValidity::AllNull => {
                if !is_null {
                    block_sel.fill(false);
                }
            }
            SlotValidity::Mixed(mask) => {
                values_passed += mask.ones_count;
                if is_null {
                    let byte_count = (block as usize).div_ceil(8);
                    for byte in &mut validity_buf[..byte_count] {
                        *byte = !*byte;
                    }
                }
                block_sel.and_range(0, validity_buf, 0, block);
            }
        }
        done += block;
    }
    Ok(values_passed)
}

/// Checks [`RepetitionLevels::check_starts_row`] when `must_check_row_start` is set, then
/// skips up to `row_start_budget` row starts in `rep_levels`.
fn skip_repetition_rows(
    rep_levels: &mut RepetitionLevels,
    rep_bytes: &[u8],
    repetition_level_max: u8,
    entry_count_left: u32,
    row_start_budget: u32,
    must_check_row_start: bool,
    page_offset: u64,
) -> Result<RepeatedSkip, ReadError> {
    let at_page = |source| ReadError::page(page_offset, source);
    if must_check_row_start {
        rep_levels
            .check_starts_row(rep_bytes, repetition_level_max)
            .map_err(at_page)?;
    }
    rep_levels
        .skip_rows(
            rep_bytes,
            repetition_level_max,
            entry_count_left,
            row_start_budget,
        )
        .map_err(at_page)
}

/// Filters one nullable mixed block (`<= 256` rows) of dictionary-encoded values against
/// `dict.match_bits`, clearing null rows and combining matching valid rows into
/// `selection`.
fn filter_dict_mixed_block(
    rle: &mut IntRleDecoder,
    dict: DictFilter<'_>,
    index_buf: &mut Option<Box<IndexBuf>>,
    validity_buf: &[u8; 32],
    valid_count: u32,
    selection: &mut RowSelectionMut<'_>,
) -> Result<(), PageReadError> {
    let block = selection.row_count();
    let buf = IndexBuf::get_or_init(index_buf);
    if let Some(repeated_idx) = decode_indices_into(
        rle,
        dict.indices,
        dict.dict_len,
        &mut buf[..valid_count as usize],
    )? {
        if dict_match_bit(dict.match_bits, repeated_idx) {
            selection.and_range(0, validity_buf, 0, block);
        } else {
            selection.fill(false);
        }
        return Ok(());
    }
    let mut match_mask = [0_u8; 32];
    let mut val_cursor = 0_usize;
    let word_count = (block as usize).div_ceil(64);
    for word_idx in 0..word_count {
        let word_rows = (block as usize - word_idx * 64).min(64);
        let byte_pos = word_idx * 8;
        let mut valid_bits = u64::from_le_bytes([
            validity_buf[byte_pos],
            validity_buf[byte_pos + 1],
            validity_buf[byte_pos + 2],
            validity_buf[byte_pos + 3],
            validity_buf[byte_pos + 4],
            validity_buf[byte_pos + 5],
            validity_buf[byte_pos + 6],
            validity_buf[byte_pos + 7],
        ]);
        if word_rows < 64 {
            valid_bits &= (1_u64 << word_rows) - 1;
        }
        let mut matched = 0_u64;
        while valid_bits != 0 {
            let bit = valid_bits.trailing_zeros();
            valid_bits &= valid_bits - 1;
            if dict_match_bit(dict.match_bits, buf[val_cursor]) {
                matched |= 1_u64 << bit;
            }
            val_cursor += 1;
        }
        match_mask[byte_pos..byte_pos + 8].copy_from_slice(&matched.to_le_bytes());
    }
    debug_assert_eq!(val_cursor, valid_count as usize);
    selection.and_range(0, &match_mask, 0, block);
    Ok(())
}

/// Filters `selection.row_count()` dense (non-null) dictionary-encoded rows against
/// `dict.match_bits` directly from `rle`, evaluating `RleChunk::Repeated` once per run
/// and `RleChunk::Values` via bitset lookup.
fn filter_dict_dense(
    rle: &mut IntRleDecoder,
    dict: DictFilter<'_>,
    index_buf: &mut Option<Box<IndexBuf>>,
    selection: &mut RowSelectionMut<'_>,
) -> Result<(), PageReadError> {
    let count = selection.row_count();
    let buf = IndexBuf::get_or_init(index_buf);
    let mut done = 0_u32;
    while done < count {
        let remaining = count - done;
        match rle.decode_next_run(dict.indices, buf, remaining, dict.dict_len)? {
            RleChunk::Repeated { value, count: n } => {
                if !dict_match_bit(dict.match_bits, value) {
                    selection.fill_range(done, n, false);
                }
                done += n;
            }
            RleChunk::Values { count: n } => {
                let mut mask = [0_u8; INDEX_BLOCK_LEN / 8];
                let mut offset = 0_usize;
                let n_usize = n as usize;
                while offset < n_usize {
                    let take = (n_usize - offset).min(64);
                    let mut word = 0_u64;
                    for bit in 0..take {
                        if dict_match_bit(dict.match_bits, buf[offset + bit]) {
                            word |= 1_u64 << bit;
                        }
                    }
                    let byte_pos = offset >> 3;
                    mask[byte_pos..byte_pos + 8].copy_from_slice(&word.to_le_bytes());
                    offset += take;
                }
                selection.and_range(done, &mask, 0, n);
                done += n;
            }
        }
    }
    Ok(())
}

/// Where a prepared dictionary page's body lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DictionaryBodyState {
    /// Body not yet fetched, checksummed, or decompressed.
    Pending,
    /// Uncompressed body read straight from the caller's stored bytes.
    Stored,
    /// Compressed body decompressed into `ColumnReader`'s `scratch[..uncompressed_size]`.
    Scratch,
}

/// A dictionary page whose header has been read and validated: always a V1 PLAIN page
/// with no levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::column) struct PendingDictionary {
    body: StoredBody,
    uncompressed_size: u32,
    entry_count: u32,
    entries_left: u32,
    cursor: PlainCursor,
    codec: Option<Codec>,
    state: DictionaryBodyState,
}

const _: () = assert!(size_of::<PendingDictionary>() <= 64);

impl PendingDictionary {
    /// A dictionary page of `entry_count` entries, none read yet.
    pub(super) const fn new(
        body: StoredBody,
        uncompressed_size: u32,
        codec: Option<Codec>,
        entry_count: u32,
    ) -> Self {
        let state = if codec.is_none() && body.crc.is_none() {
            DictionaryBodyState::Stored
        } else {
            DictionaryBodyState::Pending
        };
        Self {
            body,
            uncompressed_size,
            entry_count,
            entries_left: entry_count,
            cursor: PlainCursor::new(),
            codec,
            state,
        }
    }

    /// Total entries in the dictionary page.
    pub(super) const fn entry_count(&self) -> u32 {
        self.entry_count
    }

    /// Entries not yet read out by `read_dictionary`.
    pub(super) const fn entries_left(&self) -> u32 {
        self.entries_left
    }

    /// Ensures the dictionary body is fetched, CRC-verified, and (if compressed)
    /// decompressed into `scratch`, and returns the uncompressed values slice.
    /// Returns `Ok(Err(stop))` when `bytes` does not hold the body.
    fn resolve_values<'a>(
        &mut self,
        bytes: ChunkBytes<'a>,
        codecs: &mut Codecs,
        scratch: &'a mut Vec<u8>,
    ) -> Result<Result<&'a [u8], Stopped>, ReadError> {
        match self.state {
            DictionaryBodyState::Pending => {
                let Some(body) = self.body.fetch_and_verify(bytes)? else {
                    return Ok(Err(self.body.missing_bytes()));
                };
                if let Some(codec) = self.codec {
                    let target = ensure_scratch(scratch, self.uncompressed_size as usize);
                    decompress_section(codecs, codec, body, target)
                        .map_err(|source| ReadError::page(self.body.page_offset, source))?;
                    self.state = DictionaryBodyState::Scratch;
                    Ok(Ok(&scratch[..self.uncompressed_size as usize]))
                } else {
                    self.state = DictionaryBodyState::Stored;
                    Ok(Ok(body))
                }
            }
            DictionaryBodyState::Stored => match self.body.fetch(bytes) {
                Some(stored) => Ok(Ok(stored)),
                None => Ok(Err(self.body.missing_bytes())),
            },
            DictionaryBodyState::Scratch => Ok(Ok(&scratch[..self.uncompressed_size as usize])),
        }
    }

    /// Decodes up to `target.slot_count` entries (`1..=entries_left`) of this dictionary
    /// page into `target`, streaming `BYTE_ARRAY` entries across `OutputFull` pauses.
    pub(super) fn read(
        &mut self,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
        target: ValuesTarget<'_>,
    ) -> Result<Result<Step, Stopped>, ReadError> {
        let slot_count = target.slot_count;
        debug_assert!(slot_count > 0);
        debug_assert!(slot_count <= self.entries_left);
        // Fixed-width compressed dictionary taken whole: decompress straight into `target`
        // without touching `scratch`.
        if matches!(self.state, DictionaryBodyState::Pending)
            && slot_count == self.entry_count
            && matches!(plan.values_decode, ValuesDecode::Fixed(_))
            && let Some(codec) = self.codec
        {
            let Some(body) = self.body.fetch_and_verify(bytes)? else {
                return Ok(Err(self.body.missing_bytes()));
            };
            decompress_section(buffers.codecs, codec, body, target.values)
                .map_err(|source| ReadError::page(self.body.page_offset, source))?;
            self.entries_left = 0;
            return Ok(Ok(Step::whole(slot_count, slot_count, target.values.len())));
        }
        let page_offset = self.body.page_offset;
        let ReaderBuffers {
            codecs,
            scratch,
            values: values_buffers,
        } = buffers;
        let values = match self.resolve_values(bytes, codecs, scratch)? {
            Ok(values) => values,
            Err(stop) => return Ok(Err(stop)),
        };
        let page = PageEntries {
            count: self.entry_count,
            left: self.entries_left,
            all_valid_page: true,
        };
        let step = self
            .cursor
            .decode_step(
                values,
                plan.values_decode,
                SlotValidity::AllValid,
                target,
                page,
                values_buffers.dense_staging,
            )
            .map_err(|source| ReadError::page(page_offset, source))?;
        if step.slots == self.entries_left {
            self.cursor
                .check_page_end(plan.stored_form, values, self.entry_count)
                .map_err(|source| ReadError::page(page_offset, source))?;
        }
        self.entries_left -= step.slots;
        Ok(Ok(step))
    }

    /// Reads this dictionary page into `dictionary`, as the required PLAIN page it is.
    ///
    /// Fixed-width and converted dictionaries decode through [`Self::read`] in one step;
    /// variable-width `BYTE_ARRAY` dictionaries decode directly from the decompressed page
    /// body into `dictionary` without an intermediate offsets buffer.
    ///
    /// Returns `Ok(Some(stop))` if `bytes` does not hold the page's body. The storage holds
    /// every entry, so the read never stops for room. A compressed page decompresses
    /// through the scratch, which no page is using: a page is prepared only by a read or
    /// V1 skip, and both load the dictionary before preparing any dictionary-encoded page.
    pub(super) fn load_dictionary(
        mut self,
        dictionary: &mut DictionaryBuffer,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
        page_size_max: u32,
    ) -> Result<Option<Stopped>, ReadError> {
        let entry_count = self.entry_count;
        let page_offset = self.body.page_offset;
        let dict_size_max = dictionary_size_max(page_size_max);
        let value_size = match plan.values_layout() {
            ValuesLayout::Fixed { value_size } => value_size,
            ValuesLayout::Variable => {
                let validate_utf8 = match plan.values_decode {
                    ValuesDecode::ByteArray { validate_utf8 } => validate_utf8,
                    ValuesDecode::Fixed(_) | ValuesDecode::Converted(_) | ValuesDecode::Bits => {
                        false
                    }
                };
                if entry_count == 0 {
                    dictionary
                        .load_byte_arrays(&[], 0, validate_utf8, dict_size_max)
                        .map_err(|source| ReadError::page(page_offset, source))?;
                    return Ok(None);
                }
                let values = match self.resolve_values(bytes, buffers.codecs, buffers.scratch)? {
                    Ok(values) => values,
                    Err(stop) => return Ok(Some(stop)),
                };
                dictionary
                    .load_byte_arrays(values, entry_count, validate_utf8, dict_size_max)
                    .map_err(|source| ReadError::page(page_offset, source))?;
                return Ok(None);
            }
            // `parse_page_header` turns away a dictionary page in a chunk of bits, so this
            // is not reached; it is the same error, not a panic.
            ValuesLayout::Bitmap => {
                return Err(ReadError::page(
                    page_offset,
                    PageReadError::UnexpectedDictionary,
                ));
            }
        };
        // The entry count comes from the header, so the header alone must not size an
        // allocation larger than the page it describes.
        if entry_count > 0 {
            let stop = match plan.values_decode {
                // A converted entry can be 32 times as wide as its stored bytes (a decimal
                // stored in 1 byte), and a compressed page's stored bytes say nothing of
                // how many entries it holds. The page is prepared first, so the entries
                // are allocated only for bytes that were really decompressed.
                ValuesDecode::Converted(_) => self
                    .resolve_values(bytes, buffers.codecs, buffers.scratch)?
                    .err(),
                // Entries as wide as they are stored take no more than the page's
                // decompressed size, which the scratch is sized by too.
                ValuesDecode::Fixed(_) | ValuesDecode::Bits | ValuesDecode::ByteArray { .. } => {
                    match self.body.fetch(bytes) {
                        Some(_) => None,
                        None => Some(self.body.missing_bytes()),
                    }
                }
            };
            if let Some(stop) = stop {
                return Ok(Some(stop));
            }
        }
        let outcome = dictionary
            .load_fixed(entry_count, value_size, dict_size_max, |values| {
                if entry_count == 0 {
                    return Ok(());
                }
                let target = ValuesTarget {
                    values,
                    offsets: &mut [],
                    bit_offset: 0,
                    base_offset: 0,
                    slot_count: entry_count,
                };
                match self.read(bytes, plan, buffers, target) {
                    Ok(Ok(step)) => {
                        debug_assert_eq!(step.slots, entry_count);
                        debug_assert!(step.output_full.is_none());
                        Ok(())
                    }
                    Ok(Err(stop)) => Err(Ok(stop)),
                    Err(error) => Err(Err(error)),
                }
            })
            .map_err(|source| ReadError::page(page_offset, source))?;
        match outcome {
            Ok(()) => Ok(None),
            Err(Ok(stop)) => Ok(Some(stop)),
            Err(Err(error)) => Err(error),
        }
    }
}

/// Lifecycle state of the chunk's dictionary page on [`ColumnReader`](super::ColumnReader).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum DictionaryState {
    /// No dictionary page has been seen in this chunk yet.
    #[default]
    None,
    /// The dictionary page's header was read: a read or V1 repeated skip loads the page
    /// before preparing a data page, and `read_dictionary` reads its entries out across
    /// calls.
    Pending(PendingDictionary),
    /// The dictionary is loaded into `ColumnReader::storage.dictionary`, or in
    /// dictionary-codes mode was read out by `read_dictionary`.
    Ready { entry_count: u32 },
}

const _: () = assert!(size_of::<DictionaryState>() <= 64);

impl DictionaryState {
    /// Number of entries in the chunk's dictionary once its header has been read.
    pub(super) const fn entry_count(self) -> Option<u32> {
        match self {
            Self::None => None,
            Self::Pending(dict) => Some(dict.entry_count()),
            Self::Ready { entry_count } => Some(entry_count),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::column::chunk::TypeEncodings;
    use crate::column::layout::{OutputFull, StoredForm};

    #[test]
    fn a_full_values_buffer_rolls_the_levels_and_ancestors_back_to_the_slot_that_did_not_fit() {
        // A version 2 page of 8 entries of PLAIN byte arrays, entries 0, 2, 4, and 5 valid.
        let mut body = vec![0x03, 0b0011_0101];
        for value in [b"ab", b"cd", b"ef", b"gh"] {
            body.extend(2_u32.to_le_bytes());
            body.extend(value);
        }
        let pending = v2_plain_byte_array_pending(&body, 2);
        let mut page = ActivePage::new(8, 8, pending);
        let bytes = ChunkBytes::new(&body, 0);
        let (mut codecs, mut scratch) = (Codecs::new(), Vec::new());
        let dictionary = DictionaryBuffer::default();
        let mut delta_byte_array = DeltaByteArrayState::default();
        let (mut dense_staging, mut index_buf, mut alp_unsorted_scratch) =
            (Vec::new(), None, Vec::new());
        let mut buffers = ReaderBuffers {
            codecs: &mut codecs,
            scratch: &mut scratch,
            values: ValuesBuffers {
                dictionary: &dictionary,
                delta_byte_array: &mut delta_byte_array,
                dense_staging: &mut dense_staging,
                index_buf: &mut index_buf,
                alp_unsorted_scratch: &mut alp_unsorted_scratch,
            },
        };
        let plan = v2_plain_byte_array_plan();
        let (mut validity, mut ancestor_bitmap) = ([0_u8; 1], [0_u8; 1]);
        let mut ancestors = [AncestorOutput::validity_at(1, &mut ancestor_bitmap)];

        // Room for the first value only: the step ends at slot 2, and the null slot before
        // it is all the ancestor keeps of the levels decoded past it.
        let (mut first_values, mut first_offsets) = ([0_u8; 3], [0_u8; 32]);
        let first_step = StepTarget {
            levels: LevelsTarget {
                leaf: Some(&mut validity),
                ancestors: &mut ancestors,
            },
            values: ValuesTarget {
                values: &mut first_values,
                offsets: &mut first_offsets,
                bit_offset: 0,
                base_offset: 0,
                slot_count: 8,
            },
        };
        assert_eq!(
            page.read(bytes, plan, &mut buffers, first_step),
            Ok(Ok(Step {
                slots: 2,
                values: 1,
                bytes_written: 2,
                // The bytes of the three values left.
                output_full: Some(OutputFull {
                    needed: 6,
                    next_value_size: 2,
                }),
            }))
        );
        assert_eq!(first_values[..2], *b"ab");
        assert_eq!(ancestors[0].null_count(), 1);
        assert_eq!(page.entries_left(), 6);

        // Passing over entry 2 moves the levels and values past it when the page is next
        // read, which runs to the page's end and checks every value byte was read.
        page.skip(1);
        let (mut last_values, mut last_offsets) = ([0_u8; 16], [0_u8; 20]);
        let last_step = StepTarget {
            levels: LevelsTarget {
                leaf: Some(&mut validity),
                ancestors: &mut ancestors,
            },
            values: ValuesTarget {
                values: &mut last_values,
                offsets: &mut last_offsets,
                bit_offset: 3,
                base_offset: 2,
                slot_count: 5,
            },
        };
        assert_eq!(
            page.read(bytes, plan, &mut buffers, last_step),
            Ok(Ok(Step::whole(5, 2, 4)))
        );
        assert_eq!(last_values[..4], *b"efgh");
        assert_eq!(ancestors[0].null_count(), 4);
        assert_eq!(page.entries_left(), 0);
        assert_eq!(validity, [0b0011_0101]);
        assert_eq!(ancestor_bitmap, validity);
    }

    fn v2_plain_byte_array_pending(body: &[u8], def_levels_size: u32) -> PendingPage {
        let size = u32::try_from(body.len()).unwrap();
        PendingPage {
            body: StoredBody {
                page_offset: 0,
                offset: 0,
                size,
                crc: None,
            },
            uncompressed_size: size,
            codec: None,
            encoding: PageEncoding::Plain,
            format: PageFormat::V2(V2LevelsSizes {
                repetition_levels_size: 0,
                definition_levels_size: def_levels_size,
            }),
            definition_levels: Some(LevelsEncoding::Rle),
            repetition_levels: None,
        }
    }

    const fn v2_plain_byte_array_plan() -> ChunkPlan {
        ChunkPlan {
            stored_form: StoredForm::ByteArray,
            values_decode: ValuesDecode::ByteArray {
                validate_utf8: false,
            },
            codes: None,
            type_encodings: TypeEncodings::DeltaByteArray,
            compare_order: super::super::chunk::CompareOrder::Bytes,
            definition_level_max: 1,
            repetition_level_max: 0,
            leaf_slot_definition_level: 0,
            codec: None,
        }
    }

    #[test]
    fn plain_byte_array_output_full_needed_on_mixed_page_with_all_valid_first_step() {
        // 16 entries: first 3 valid ("aa", "bbbb", "cccc"), remaining 13 null.
        // Step asks for 3 slots (all valid -> collapses to `SlotValidity::AllValid`), with
        // room for only "aa" (2 B). Remaining values section = (4+4) + (4+4) = 16 bytes.
        // With `all_valid_page == false`: `values_left_min = 3`, so `16 - (3 - 1) * 4 = 8`.
        // Using `page.left == 16` would wrongly compute `16.saturating_sub(15 * 4) = 0 -> 4`.
        let mut body = vec![0x05, 0b0000_0111, 0b0000_0000];
        for value in [b"aa".as_slice(), b"bbbb".as_slice(), b"cccc".as_slice()] {
            body.extend_from_slice(&u32::try_from(value.len()).unwrap().to_le_bytes());
            body.extend_from_slice(value);
        }
        let mut page = ActivePage::new(16, 16, v2_plain_byte_array_pending(&body, 3));
        let (mut codecs, mut scratch) = (Codecs::new(), Vec::new());
        let dictionary = DictionaryBuffer::default();
        let mut delta_byte_array = DeltaByteArrayState::default();
        let (mut dense_staging, mut index_buf, mut alp_unsorted_scratch) =
            (Vec::new(), None, Vec::new());
        let mut buffers = ReaderBuffers {
            codecs: &mut codecs,
            scratch: &mut scratch,
            values: ValuesBuffers {
                dictionary: &dictionary,
                delta_byte_array: &mut delta_byte_array,
                dense_staging: &mut dense_staging,
                index_buf: &mut index_buf,
                alp_unsorted_scratch: &mut alp_unsorted_scratch,
            },
        };
        let mut validity = [0_u8; 2];
        let (mut values, mut offsets) = ([0_u8; 2], [0_u8; 12]);
        let step = page
            .read(
                ChunkBytes::new(&body, 0),
                v2_plain_byte_array_plan(),
                &mut buffers,
                StepTarget {
                    levels: LevelsTarget {
                        leaf: Some(&mut validity),
                        ancestors: &mut [],
                    },
                    values: ValuesTarget {
                        values: &mut values,
                        offsets: &mut offsets,
                        bit_offset: 0,
                        base_offset: 0,
                        slot_count: 3,
                    },
                },
            )
            .unwrap()
            .unwrap();
        assert_eq!(
            step,
            Step {
                slots: 1,
                values: 1,
                bytes_written: 2,
                output_full: Some(OutputFull {
                    needed: 8,
                    next_value_size: 4,
                }),
            }
        );
    }

    #[test]
    fn active_page_new_does_not_treat_v2_with_level_bytes_as_stored_values() {
        let base = PendingPage {
            body: StoredBody {
                page_offset: 0,
                offset: 0,
                size: 18,
                crc: None,
            },
            uncompressed_size: 18,
            codec: None,
            encoding: PageEncoding::Plain,
            format: PageFormat::V2(V2LevelsSizes {
                repetition_levels_size: 2,
                definition_levels_size: 0,
            }),
            definition_levels: None,
            repetition_levels: None,
        };
        let with_v2_levels = ActivePage::new(4, 4, base);
        assert!(matches!(with_v2_levels.state, PageState::Pending));

        let without_v2_levels = ActivePage::new(
            4,
            4,
            PendingPage {
                format: PageFormat::V2(V2LevelsSizes::default()),
                ..base
            },
        );
        assert!(matches!(without_v2_levels.state, PageState::Ready(_)));

        let v1 = ActivePage::new(
            4,
            0,
            PendingPage {
                format: PageFormat::V1,
                ..base
            },
        );
        assert!(matches!(v1.state, PageState::Ready(_)));
    }
}
