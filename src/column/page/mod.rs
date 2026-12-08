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
pub(super) use prepare::{PendingPage, StoredBody};
pub(super) use values::{DeltaByteArrayState, ValuesBuffers};

use super::chunk::{ChunkPlan, ValuesLayout};
use super::layout::dictionary::DictionaryBuffer;
use super::layout::{PageEntries, SlotValidity, Step, ValuesDecode, ValuesTarget};
use super::levels::{LevelsTarget, PageLevels, RepeatedLevelsInput, RepetitionLevels};
use super::output::{ChunkBytes, Stopped};
use super::repeated::{LeafLevels, SlotLevel, WalkBudget, WalkStop};
use crate::errors::{PageReadError, ReadError};
use crate::page::{Codecs, LevelsEncoding, PageLayout};
use crate::primitives::BitMaskSlice;
use header::PageFormat;
use prepare::Prepared;
use values::ValuesState;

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
    /// Leaf slots, values, and value bytes written (and `output_full_needed` if variable
    /// string bytes filled).
    pub(super) step: Step,
    /// Why the level walk stopped.
    pub(super) walk_stop: WalkStop,
}

/// Where a prepared page's body sections live.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BodyStorage {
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
struct BodySlices<'a> {
    repetition_levels: &'a [u8],
    definition_levels: &'a [u8],
    values: &'a [u8],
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
        if must_start_row
            && !self
                .repetition_levels
                .next_level_is_zero(body.repetition_levels, plan.repetition_level_max)
                .map_err(at_page)?
        {
            return Err(at_page(PageReadError::LevelsInvalid));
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
        let mut walk = self
            .levels
            .decode_repeated(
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
    ) -> Result<super::repeated::WalkProgress, PageReadError> {
        self.repetition_levels = rep_before;
        self.levels = def_before;
        saved_ancestors.restore(levels_target.ancestors);
        let rewalk_budget = WalkBudget {
            entry_count,
            row_start_count: row_start_budget,
            leaf_slot_count: kept_slots,
        };
        self.levels.decode_repeated(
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
    if value_count == leaf_slot_count {
        SlotValidity::AllValid
    } else if value_count == 0 {
        SlotValidity::AllNull
    } else {
        debug_assert!(
            leaf_bitmap.is_some(),
            "mixed repeated step requires a leaf validity bitmap"
        );
        SlotValidity::Mixed(BitMaskSlice {
            bytes: leaf_bitmap.unwrap_or(&[]),
            bit_offset,
            ones_count: value_count,
        })
    }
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
        counts: [(u32, u32, u32); 8],
        len: usize,
    },
    Heap(Vec<(u32, u32, u32)>),
}

impl AncestorSnapshot {
    #[inline]
    fn capture_if_variable(
        layout: ValuesLayout,
        ancestors: &[super::output::AncestorOutput<'_>],
    ) -> Self {
        if !matches!(layout, ValuesLayout::Variable) || ancestors.is_empty() {
            return Self::Empty;
        }
        Self::capture_non_empty(ancestors)
    }

    #[inline(never)]
    fn capture_non_empty(ancestors: &[super::output::AncestorOutput<'_>]) -> Self {
        if ancestors.len() <= 8 {
            let mut counts = [(0, 0, 0); 8];
            for (dst, src) in counts.iter_mut().zip(ancestors) {
                *dst = (src.slot_count, src.null_count, src.child_count);
            }
            Self::Inline {
                counts,
                len: ancestors.len(),
            }
        } else {
            Self::Heap(
                ancestors
                    .iter()
                    .map(|src| (src.slot_count, src.null_count, src.child_count))
                    .collect(),
            )
        }
    }

    fn restore(self, ancestors: &mut [super::output::AncestorOutput<'_>]) {
        let slice = match &self {
            Self::Empty => return,
            Self::Inline { counts, len } => &counts[..*len],
            Self::Heap(vec) => vec.as_slice(),
        };
        for (dst, &(slot_count, null_count, child_count)) in ancestors.iter_mut().zip(slice) {
            dst.slot_count = slot_count;
            dst.null_count = null_count;
            dst.child_count = child_count;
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
    /// Entries skipped that `ready`'s cursors have not been moved past yet.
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
// 4" in `docs/subsystems/columns.md`). The bound is the size now, and moves to 208 with
// the decoder.
const _: () = assert!(size_of::<ActivePage>() <= 208);

impl ActivePage {
    /// A page of `entry_count` entries, none read yet. Only a dictionary page may have
    /// none.
    pub(super) const fn new(entry_count: u32, v2_row_count: u32, pending: PendingPage) -> Self {
        // A PLAIN page with no levels and nothing to verify or decompress is its values as
        // stored, so it starts ready without a call to prepare it (measured at 12–17% of
        // `int32_small_pages` reads; `docs/perf/column-read.md`).
        let is_stored_values = pending.definition_levels.is_none()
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

    /// Entries in the page.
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

    /// Prepares the page ahead of its first read: its body fetched, checksummed, and
    /// decompressed, so that what its header claims is proven before a caller sizes
    /// anything by it.
    ///
    /// Returns `Ok(Some(stop))` when `bytes` does not hold the page's body.
    fn prepare(
        &mut self,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
    ) -> Result<Option<Stopped>, ReadError> {
        if matches!(self.state, PageState::Ready(_)) {
            return Ok(None);
        }
        match self
            .pending
            .prepare_ready(bytes, self.entry_count, plan, buffers)?
        {
            Some(mut ready) => {
                if let PageState::V2RepetitionOnly(rep_levels) = self.state {
                    ready.repetition_levels = rep_levels;
                }
                self.state = PageState::Ready(ready);
                Ok(None)
            }
            None => Ok(Some(self.pending.body.missing_bytes())),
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
        if !matches!(self.state, PageState::Ready(_)) {
            let Some(mut ready) =
                self.pending
                    .prepare_ready(bytes, self.entry_count, plan, buffers)?
            else {
                return Ok(Err(self.pending.body.missing_bytes()));
            };
            if let PageState::V2RepetitionOnly(rep_levels) = self.state {
                ready.repetition_levels = rep_levels;
            }
            self.state = PageState::Ready(ready);
        }
        let PageState::Ready(ready) = &mut self.state else {
            return Ok(Err(self.pending.body.missing_bytes()));
        };
        let ReaderBuffers {
            scratch,
            values: values_buffers,
            ..
        } = buffers;
        let body = match ready.storage {
            BodyStorage::Stored => {
                let Some(stored) = self.pending.body.fetch(bytes) else {
                    return Ok(Err(self.pending.body.missing_bytes()));
                };
                BodySlices {
                    repetition_levels: ready.layout.repetition_levels(stored),
                    definition_levels: ready.layout.definition_levels(stored),
                    values: ready.layout.values(stored),
                }
            }
            BodyStorage::ScratchWhole => {
                let scratch = scratch.as_slice();
                BodySlices {
                    repetition_levels: ready.layout.repetition_levels(scratch),
                    definition_levels: ready.layout.definition_levels(scratch),
                    values: ready.layout.values(scratch),
                }
            }
            BodyStorage::ScratchValues => {
                let Some(stored) = self.pending.body.fetch(bytes) else {
                    return Ok(Err(self.pending.body.missing_bytes()));
                };
                BodySlices {
                    repetition_levels: ready.layout.repetition_levels(stored),
                    definition_levels: ready.layout.definition_levels(stored),
                    values: &scratch[..ready.layout.values_size() as usize],
                }
            }
        };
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
        // V2 pages already verified entry 0 starts a row in `PendingPage::frame`.
        let must_check_row_start =
            must_start_row && !(self.is_v2() && self.entry_count_left == self.entry_count);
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

    /// Walks only the repetition levels of this repeated page to skip up to
    /// `row_start_budget` row starts (stopping right before the next row start).
    ///
    /// On an unprepared V2 page, repetition levels are read directly from stored `bytes`
    /// without verifying CRC, decompressing values, or touching `buffers.scratch` or
    /// `buffers.codecs`. Definition levels and values are not decoded here: the skipped
    /// entry count is recorded in `skip_pending` and caught up lazily if a later `read`
    /// needs the rest of this page. Returns
    /// `Ok(Ok((entries_consumed, row_starts_consumed, hit_row_budget)))`, or
    /// `Ok(Err(stop))` when `bytes` does not hold the needed bytes.
    pub(super) fn skip_repeated(
        &mut self,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
        row_start_budget: u32,
        must_start_row: bool,
    ) -> Result<Result<(u32, u32, bool), Stopped>, ReadError> {
        debug_assert!(plan.repeated());
        debug_assert!(self.entry_count_left > 0);
        match (
            self.state,
            self.pending.format,
            self.pending.repetition_levels,
        ) {
            (PageState::Pending, PageFormat::V2(sizes), Some(rep_encoding)) => self
                .skip_v2_repetition_only(
                    None,
                    bytes,
                    sizes.repetition_levels_size,
                    rep_encoding,
                    plan,
                    row_start_budget,
                    must_start_row,
                ),
            (
                PageState::V2RepetitionOnly(rep_levels),
                PageFormat::V2(sizes),
                Some(rep_encoding),
            ) => self.skip_v2_repetition_only(
                Some(rep_levels),
                bytes,
                sizes.repetition_levels_size,
                rep_encoding,
                plan,
                row_start_budget,
                must_start_row,
            ),
            _ => {
                let page_offset = self.pending.body.page_offset;
                let entry_count_left = self.entry_count_left;
                // V2 pages already verified entry 0 starts a row in `PendingPage::frame`.
                let must_check_row_start =
                    must_start_row && !(self.is_v2() && self.entry_count_left == self.entry_count);
                let (ready, body, _) = match self.resolve_body(bytes, plan, buffers, false)? {
                    Ok(resolved) => resolved,
                    Err(stop) => return Ok(Err(stop)),
                };
                if must_check_row_start
                    && !ready
                        .repetition_levels
                        .next_level_is_zero(body.repetition_levels, plan.repetition_level_max)
                        .map_err(|source| ReadError::page(page_offset, source))?
                {
                    return Err(ReadError::page(page_offset, PageReadError::LevelsInvalid));
                }
                let (entries, row_starts, hit_budget) = ready
                    .repetition_levels
                    .skip_rows(
                        body.repetition_levels,
                        plan.repetition_level_max,
                        entry_count_left,
                        row_start_budget,
                    )
                    .map_err(|source| ReadError::page(page_offset, source))?;
                self.entry_count_left -= entries;
                self.skip_pending += entries;
                Ok(Ok((entries, row_starts, hit_budget)))
            }
        }
    }

    /// Walks only the uncompressed repetition levels of an unprepared V2 repeated page
    /// directly from stored `bytes`, without verifying CRC, decompressing values, or
    /// touching `scratch` or `codecs`.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal V2 lazy skip passing state, bytes, framing sizes, plan, and budget"
    )]
    fn skip_v2_repetition_only(
        &mut self,
        existing: Option<RepetitionLevels>,
        bytes: ChunkBytes<'_>,
        rep_size: u32,
        rep_encoding: LevelsEncoding,
        plan: ChunkPlan,
        row_start_budget: u32,
        must_start_row: bool,
    ) -> Result<Result<(u32, u32, bool), Stopped>, ReadError> {
        let body_offset = self.pending.body.offset;
        let Some(rep_bytes) = bytes.from(body_offset).get(..rep_size as usize) else {
            return Ok(Err(Stopped::MissingBytes {
                start: body_offset,
                end: body_offset + u64::from(rep_size),
            }));
        };
        let page_offset = self.pending.body.page_offset;
        let at_page = |source| ReadError::page(page_offset, source);
        let mut rep_levels = if let Some(repetition) = existing {
            if must_start_row
                && self.entry_count_left < self.entry_count
                && !repetition
                    .next_level_is_zero(rep_bytes, plan.repetition_level_max)
                    .map_err(at_page)?
            {
                return Err(at_page(PageReadError::LevelsInvalid));
            }
            repetition
        } else {
            let repetition = RepetitionLevels::new(
                rep_bytes,
                rep_encoding,
                plan.repetition_level_max,
                self.entry_count,
            )
            .map_err(at_page)?;
            if !repetition
                .next_level_is_zero(rep_bytes, plan.repetition_level_max)
                .map_err(at_page)?
            {
                return Err(at_page(PageReadError::LevelsInvalid));
            }
            repetition
        };
        let (entries, row_starts, hit_budget) = rep_levels
            .skip_rows(
                rep_bytes,
                plan.repetition_level_max,
                self.entry_count_left,
                row_start_budget,
            )
            .map_err(at_page)?;
        self.state = PageState::V2RepetitionOnly(rep_levels);
        self.entry_count_left -= entries;
        self.skip_pending += entries;
        Ok(Ok((entries, row_starts, hit_budget)))
    }

    /// Reads this dictionary page into `dictionary`, as the required PLAIN page it is.
    ///
    /// Fixed-width and converted dictionaries decode through [`Self::read`] in one step;
    /// variable-width `BYTE_ARRAY` dictionaries decode directly from the decompressed page
    /// body into `dictionary` without an intermediate offsets buffer.
    ///
    /// Returns `Ok(Some(stop))` if `bytes` does not hold the page's body. The storage holds
    /// every entry, so the read never stops for room. A compressed page decompresses
    /// through the scratch, which no page is using: a page is prepared only by a read, and
    /// a read loads the dictionary before preparing any dictionary-encoded data page.
    pub(super) fn load_dictionary(
        mut self,
        dictionary: &mut DictionaryBuffer,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
        buffers: &mut ReaderBuffers<'_>,
    ) -> Result<Option<Stopped>, ReadError> {
        let entry_count = self.entry_count;
        let page_offset = self.pending.body.page_offset;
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
                        .load_byte_arrays(&[], 0, validate_utf8)
                        .map_err(|source| ReadError::page(page_offset, source))?;
                    return Ok(None);
                }
                let (_ready, body, _) = match self.resolve_body(bytes, plan, buffers, false)? {
                    Ok(resolved) => resolved,
                    Err(stop) => return Ok(Some(stop)),
                };
                dictionary
                    .load_byte_arrays(body.values, entry_count, validate_utf8)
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
                ValuesDecode::Converted(_) => self.prepare(bytes, plan, buffers)?,
                // Entries as wide as they are stored take no more than the page's
                // decompressed size, which the scratch is sized by too.
                ValuesDecode::Fixed(_) | ValuesDecode::Bits | ValuesDecode::ByteArray { .. } => {
                    match self.pending.body.fetch(bytes) {
                        Some(_) => None,
                        None => Some(self.pending.body.missing_bytes()),
                    }
                }
            };
            if let Some(stop) = stop {
                return Ok(Some(stop));
            }
        }
        let values = dictionary.prepare_fixed(entry_count, value_size);
        if entry_count > 0 {
            let target = StepTarget {
                levels: LevelsTarget::empty(),
                values: ValuesTarget {
                    values,
                    offsets: &mut [],
                    bit_offset: 0,
                    base_offset: 0,
                    slot_count: entry_count,
                },
            };
            let step = match self.read(bytes, plan, buffers, target)? {
                Ok(step) => step,
                Err(stop) => return Ok(Some(stop)),
            };
            debug_assert_eq!(step.slots, entry_count);
            debug_assert!(step.output_full_needed.is_none());
        }
        dictionary.finish_fixed(entry_count);
        Ok(None)
    }
}

/// Lifecycle state of the chunk's dictionary page on [`ColumnReader`](super::ColumnReader).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[expect(
    clippy::large_enum_variant,
    reason = "ActivePage is 208 bytes on the reader, held once per chunk"
)]
pub(super) enum DictionaryState {
    /// No dictionary page has been seen in this chunk yet.
    #[default]
    None,
    /// The dictionary page's header was read: a read loads the page before it prepares a
    /// data page, and `read_dictionary` reads its entries out, as a required PLAIN page,
    /// across calls.
    Pending(ActivePage),
    /// The dictionary is loaded into `ColumnReader::dictionary`, or in dictionary-codes
    /// mode was read out by `read_dictionary`.
    Ready { entry_count: u32 },
}

impl DictionaryState {
    /// Number of entries in the chunk's dictionary once its header has been read.
    pub(super) const fn entry_count(self) -> Option<u32> {
        match self {
            Self::None => None,
            Self::Pending(page) => Some(page.entry_count()),
            Self::Ready { entry_count } => Some(entry_count),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::column::chunk::TypeEncodings;
    use crate::column::layout::StoredForm;
    use crate::column::output::AncestorOutput;
    use crate::page::V2LevelsSizes;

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
        let (mut dense_staging, mut index_buf) = (Vec::new(), None);
        let mut buffers = ReaderBuffers {
            codecs: &mut codecs,
            scratch: &mut scratch,
            values: ValuesBuffers {
                dictionary: &dictionary,
                delta_byte_array: &mut delta_byte_array,
                dense_staging: &mut dense_staging,
                index_buf: &mut index_buf,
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
                output_full_needed: Some(6),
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
        let (mut dense_staging, mut index_buf) = (Vec::new(), None);
        let mut buffers = ReaderBuffers {
            codecs: &mut codecs,
            scratch: &mut scratch,
            values: ValuesBuffers {
                dictionary: &dictionary,
                delta_byte_array: &mut delta_byte_array,
                dense_staging: &mut dense_staging,
                index_buf: &mut index_buf,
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
                output_full_needed: Some(8),
            }
        );
    }
}
