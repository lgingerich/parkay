//! One page of a column chunk, read or skipped a step at a time.
//!
//! - `header.rs`: a page header held to its chunk ([`PageEncoding`],
//!   [`parse_page_header`]) and the size checks a header and a page's levels allow.
//! - `prepare.rs`: making a page ready ([`PendingPage::prepare_ready`],
//!   [`PendingPage::prepare_or_direct`]): its stored body fetched and checksummed,
//!   decompressed, framed through `crate::page`, and its levels classified.
//! - `values/`: the values cursor each encoding keeps across a page's steps, and the one
//!   `match` a step on how the page encodes its values.
//! - `dictionary.rs`: the chunk's dictionary page ([`PendingDictionary`]) and loading it.
//! - `filter.rs`: page-level predicate filtering on [`ActivePage`] (definition-level
//!   nullness and unified encoded pushdown via `ValuesState::eval_predicate`).
//! - `mod.rs`: the page being read ([`ActivePage`]) and a ready page's steps,
//!   [`ReaderBuffers`], [`StepTarget`], and [`RepeatedStep`].

mod dictionary;
mod filter;
mod header;
mod prepare;
mod values;

pub(super) use dictionary::PendingDictionary;
pub(super) use filter::{EncodedFilter, FilterContext};
pub(super) use header::{PageEncoding, ParsedHeader, parse_page_header};
pub(super) use prepare::StoredBody;
pub(super) use values::{
    DeltaByteArrayState, DeltaByteArrayValues, DeltaLengthValues, DeltaValues, SplitValues,
    ValuesBuffers,
};
#[cfg(feature = "frse")]
pub(super) use values::{FrseScratch, FrseSelectionScratch};

use std::sync::Arc;

use super::chunk::{ChunkPlan, ValuesLayout};
use super::layout::dictionary::{DictViewBacking, DictionaryBuffer, DictionaryValues};
use super::layout::{PageEntries, SlotValidity, Step, ValuesDecode, ValuesTarget};
use super::levels::{LevelsTarget, PageLevels, RepeatedSkip, RepetitionLevels};
use super::options::BinaryLayout;
use super::output::{AncestorOutput, AncestorState, ChunkBytes, Stopped, ViewBuffer, ViewPageSink};
use super::repeated::{
    LeafLevels, RepeatedLevelsInput, SlotLevel, WalkBudget, WalkProgress, WalkStop, decode_repeated,
};
#[cfg(feature = "frse")]
use super::selection::RowSelection;
#[cfg(feature = "encryption")]
use crate::crypto::ColumnDecryptor;
use crate::errors::{PageReadError, ReadError};
use crate::page::{Codecs, LevelsEncoding, PageLayout};
use header::PageFormat;
use prepare::{PendingPage, Prepared};
use values::ValuesState;

/// The reader's reusable buffers borrowed once per call for preparing and decoding pages.
pub(in crate::read::column) struct ReaderBuffers<'a> {
    pub(in crate::read::column) codecs: &'a mut Codecs,
    /// A page decompressed to be read.
    pub(in crate::read::column) scratch: &'a mut Arc<Vec<u8>>,
    pub(in crate::read::column) values: ValuesBuffers<'a>,
    #[cfg(feature = "encryption")]
    pub(in crate::read::column) decryptor: Option<&'a ColumnDecryptor>,
    #[cfg(feature = "encryption")]
    pub(in crate::read::column) decrypt_buf: &'a mut Vec<u8>,
    #[cfg(feature = "encryption")]
    pub(in crate::read::column) aad_buf: &'a mut Vec<u8>,
}

/// The caller's buffers one step writes: the bitmaps its levels write, and its values.
/// The step's first slot is at `values.bit_offset` in every bitmap.
pub(super) struct StepTarget<'a, 'b> {
    pub(super) levels: LevelsTarget<'a, 'b>,
    pub(super) values: ValuesTarget<'a>,
    pub(super) view_page_sink: Option<ViewPageSink<'a>>,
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
struct BodySlices<'a> {
    repetition_levels: &'a [u8],
    definition_levels: &'a [u8],
    values: &'a [u8],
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

    /// Registers `scratch`, the stored page range, or the loaded `BYTE_ARRAY` dictionary
    /// buffer into `view_page_sink` when zero-copy `ByteView` decoding applies to this
    /// page, returning the Arrow view buffer index to write into out-of-line views, or
    /// `None` to use the standard copy path.
    fn resolve_borrowed_view_buffer(
        &self,
        body_offset: u64,
        plan: ChunkPlan,
        scratch: &Arc<Vec<u8>>,
        dictionary: &DictionaryBuffer,
        view_page_sink: Option<&mut ViewPageSink<'_>>,
    ) -> Option<u32> {
        let sink = view_page_sink?;
        if !matches!(
            plan.values_decode,
            ValuesDecode::ByteArray {
                layout: BinaryLayout::View,
                ..
            }
        ) {
            return None;
        }
        match self.values {
            ValuesState::Plain(_) => {
                let len = self.layout.values_size();
                match self.storage {
                    BodyStorage::ScratchWhole | BodyStorage::ScratchValues => {
                        let offset = match self.storage {
                            BodyStorage::ScratchWhole => self.layout.values_start(),
                            BodyStorage::ScratchValues => 0,
                            BodyStorage::Stored => return None,
                        };
                        if let Some(last) = sink.buffers.last()
                            && last.matches_scratch(scratch, offset, len)
                        {
                            return u32::try_from(sink.buffers.len() - 1)
                                .ok()
                                .and_then(|n| sink.base_index.checked_add(n));
                        }
                        let buf_idx = u32::try_from(sink.buffers.len())
                            .ok()
                            .and_then(|n| sink.base_index.checked_add(n))?;
                        sink.buffers
                            .push(ViewBuffer::owned(Arc::clone(scratch), offset, len));
                        Some(buf_idx)
                    }
                    BodyStorage::Stored => {
                        let file_offset =
                            body_offset.checked_add(u64::from(self.layout.values_start()))?;
                        if let Some(last) = sink.buffers.last()
                            && last.matches_stored(file_offset, len)
                        {
                            return u32::try_from(sink.buffers.len() - 1)
                                .ok()
                                .and_then(|n| sink.base_index.checked_add(n));
                        }
                        let buf_idx = u32::try_from(sink.buffers.len())
                            .ok()
                            .and_then(|n| sink.base_index.checked_add(n))?;
                        sink.buffers.push(ViewBuffer::stored(file_offset, len));
                        Some(buf_idx)
                    }
                }
            }
            ValuesState::Dictionary {
                values: DictionaryValues::ByteArray,
                ..
            } if plan.codes.is_none() => match dictionary.byte_array_view_backing()? {
                DictViewBacking::InlineOnly => Some(0),
                DictViewBacking::Buffer(dict_arc, dict_len) => {
                    if let Some(last) = sink.buffers.last()
                        && last.matches_scratch(dict_arc, 0, dict_len)
                    {
                        return u32::try_from(sink.buffers.len() - 1)
                            .ok()
                            .and_then(|n| sink.base_index.checked_add(n));
                    }
                    let buf_idx = u32::try_from(sink.buffers.len())
                        .ok()
                        .and_then(|n| sink.base_index.checked_add(n))?;
                    sink.buffers
                        .push(ViewBuffer::owned(Arc::clone(dict_arc), 0, dict_len));
                    Some(buf_idx)
                }
            },
            _ => None,
        }
    }

    /// Decodes the entries of `target`'s slots from `body`, into `target`, fewer only
    /// when byte arrays fill the values buffer.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal page step passing page body, offsets, plan, targets, and buffers"
    )]
    fn decode_step(
        &mut self,
        body: BodySlices<'_>,
        body_offset: u64,
        scratch: &Arc<Vec<u8>>,
        plan: ChunkPlan,
        target: StepTarget<'_, '_>,
        values_buffers: &mut ValuesBuffers<'_>,
        page: PageEntries,
    ) -> Result<Step, PageReadError> {
        let StepTarget {
            levels: mut levels_target,
            values: mut values_target,
            mut view_page_sink,
        } = target;
        values_target.borrowed_view_buffer_index = self.resolve_borrowed_view_buffer(
            body_offset,
            plan,
            scratch,
            values_buffers.dictionary,
            view_page_sink.as_mut(),
        );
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
            view_page_sink,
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
        body_offset: u64,
        scratch: &Arc<Vec<u8>>,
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
            mut view_page_sink,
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
            let dict = values_buffers.dictionary;
            let sink_mut = view_page_sink.as_mut();
            values_target.borrowed_view_buffer_index =
                self.resolve_borrowed_view_buffer(body_offset, plan, scratch, dict, sink_mut);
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
                    view_page_sink,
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
        ValuesLayout::LargeVariable => {
            let bytes = slot_count as usize * 8;
            let offsets = std::mem::take(&mut target.offsets);
            target.offsets = &mut offsets[..bytes];
        }
        ValuesLayout::View => {
            let bytes = slot_count as usize * 16;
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
        if !matches!(
            layout,
            ValuesLayout::Variable | ValuesLayout::LargeVariable | ValuesLayout::View
        ) || ancestors.is_empty()
        {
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

/// A prepared [`ActivePage`] with its body slices and values buffers resolved once for a
/// sequence of skips and decode steps on the same page.
pub(super) struct PreparedPageRun<'p, 'b, 'c> {
    page_offset: u64,
    body_offset: u64,
    entry_count: u32,
    entry_count_left: &'p mut u32,
    skip_pending: &'p mut u32,
    all_valid_page: bool,
    ready: &'p mut ReadyPage,
    body: BodySlices<'b>,
    scratch: &'b Arc<Vec<u8>>,
    values_buffers: &'b mut ValuesBuffers<'c>,
}

impl PreparedPageRun<'_, '_, '_> {
    /// Defers skipping `count` (`<= entries_left`) entries on this page until the next
    /// decode step (or drops them without decoding if the page finishes on a skip).
    #[inline]
    pub(super) fn skip(&mut self, count: u32) {
        debug_assert!(count <= *self.entry_count_left);
        *self.entry_count_left -= count;
        *self.skip_pending += count;
    }

    /// Flushes any deferred `skip_pending` entries on this page.
    #[inline]
    fn flush_pending_skips(&mut self, plan: ChunkPlan) -> Result<(), ReadError> {
        if *self.skip_pending > 0 {
            self.ready
                .skip_entries(
                    self.body,
                    *self.skip_pending,
                    plan,
                    self.entry_count,
                    self.values_buffers.delta_byte_array,
                )
                .map_err(|source| ReadError::page(self.page_offset, source))?;
            *self.skip_pending = 0;
        }
        Ok(())
    }

    /// Flushes any deferred skips and decodes one step into `target` through the canonical
    /// `ReadyPage::decode_step` path.
    #[inline]
    pub(super) fn read_step(
        &mut self,
        plan: ChunkPlan,
        target: StepTarget<'_, '_>,
    ) -> Result<Step, ReadError> {
        debug_assert!(target.values.slot_count > 0);
        debug_assert!(target.values.slot_count <= *self.entry_count_left);
        self.flush_pending_skips(plan)?;
        let page = PageEntries {
            count: self.entry_count,
            left: *self.entry_count_left,
            all_valid_page: self.all_valid_page,
        };
        let step = self
            .ready
            .decode_step(
                self.body,
                self.body_offset,
                self.scratch,
                plan,
                target,
                self.values_buffers,
                page,
            )
            .map_err(|source| ReadError::page(self.page_offset, source))?;
        *self.entry_count_left -= step.slots;
        Ok(step)
    }

    /// Gather-decodes only the rows selected by `page_selection` (having `selected_count`
    /// set bits, `0 < selected_count < page_selection.row_count()`) from an `FRSE` page
    /// in a single hoisted pass, skipping unselected rows without decompressing them.
    ///
    /// Returns `Step { slots: selected_count, .. }` on success (advancing this page by
    /// `page_selection.row_count()`), or `Step { slots: 0, output_full: Some(..) }` without
    /// advancing the page when `target.values` is too small for `Offsets32`/`Offsets64`.
    #[cfg(feature = "frse")]
    pub(super) fn read_selected_frse(
        &mut self,
        plan: ChunkPlan,
        page_selection: RowSelection<'_>,
        selected_count: u32,
        target: StepTarget<'_, '_>,
    ) -> Result<Step, ReadError> {
        let page_rows = page_selection.row_count();
        debug_assert!(page_rows > 0 && page_rows <= *self.entry_count_left);
        debug_assert!(selected_count > 0 && selected_count == target.values.slot_count);

        self.flush_pending_skips(plan)?;

        let page_offset = self.page_offset;
        let at_page = |source| ReadError::page(page_offset, source);
        let step = match self.ready.levels {
            PageLevels::AllNull { .. } => {
                self.read_selected_frse_uniform(page_selection, selected_count, false, target)?
            }
            PageLevels::AllValid => {
                self.read_selected_frse_uniform(page_selection, selected_count, true, target)?
            }
            PageLevels::Flat(_) | PageLevels::Nested { .. } | PageLevels::BitPackedMsb { .. } => {
                self.read_selected_frse_nullable(page_selection, selected_count, target)?
            }
        };
        if step.output_full.is_some() {
            return Ok(step);
        }

        *self.entry_count_left -= page_rows;
        if *self.entry_count_left == 0 {
            self.ready
                .values
                .check_page_end(
                    plan.stored_form,
                    self.body.values,
                    self.entry_count,
                    self.values_buffers.delta_byte_array,
                )
                .map_err(at_page)?;
        }
        Ok(step)
    }

    #[cfg(feature = "frse")]
    fn read_selected_frse_uniform(
        &mut self,
        page_selection: RowSelection<'_>,
        selected_count: u32,
        all_valid: bool,
        target: StepTarget<'_, '_>,
    ) -> Result<Step, ReadError> {
        let ValuesState::Frse(cursor) = &mut self.ready.values else {
            debug_assert!(false, "read_selected_frse_uniform called on non-FRSE page");
            return Ok(Step::whole(0, 0, 0));
        };
        decode_frse_uniform_selection(
            cursor,
            self.body.values,
            page_selection,
            selected_count,
            all_valid,
            target,
            self.values_buffers.frse_scratch,
        )
        .map_err(|source| ReadError::page(self.page_offset, source))
    }

    #[cfg(feature = "frse")]
    fn read_selected_frse_nullable(
        &mut self,
        page_selection: RowSelection<'_>,
        selected_count: u32,
        target: StepTarget<'_, '_>,
    ) -> Result<Step, ReadError> {
        let page_rows = page_selection.row_count();
        let levels_before = self.ready.levels;
        let page_offset = self.page_offset;
        let at_page = |source| ReadError::page(page_offset, source);
        let sel_scratch = &mut *self.values_buffers.frse_selection_scratch;
        let validity_bytes = (page_rows as usize).div_ceil(8);
        if sel_scratch.validity.len() < validity_bytes {
            sel_scratch.validity.resize(validity_bytes, 0);
        }
        let mut tmp_levels = LevelsTarget {
            leaf: Some(&mut sel_scratch.validity[..validity_bytes]),
            ancestors: &mut [],
        };
        let decoded_validity = self
            .ready
            .levels
            .decode(self.body.definition_levels, &mut tmp_levels, 0, page_rows)
            .map_err(|source| ReadError::page(page_offset, source))?;

        let ValuesState::Frse(cursor) = &mut self.ready.values else {
            debug_assert!(false, "read_selected_frse_nullable called on non-FRSE page");
            return Ok(Step::whole(0, 0, 0));
        };

        let step = match decoded_validity {
            SlotValidity::AllNull => decode_frse_uniform_selection(
                cursor,
                self.body.values,
                page_selection,
                selected_count,
                false,
                target,
                self.values_buffers.frse_scratch,
            )
            .map_err(at_page)?,
            SlotValidity::AllValid => decode_frse_uniform_selection(
                cursor,
                self.body.values,
                page_selection,
                selected_count,
                true,
                target,
                self.values_buffers.frse_scratch,
            )
            .map_err(at_page)?,
            SlotValidity::Mixed(mask) => decode_frse_mixed_selection(
                cursor,
                self.body.values,
                page_selection,
                selected_count,
                mask.ones_count,
                validity_bytes,
                target,
                self.values_buffers.frse_scratch,
                sel_scratch,
            )
            .map_err(at_page)?,
        };
        if step.output_full.is_some() {
            self.ready.levels = levels_before;
        }
        Ok(step)
    }
}

#[cfg(feature = "frse")]
fn decode_frse_uniform_selection(
    cursor: &mut values::FrseCursor,
    values: &[u8],
    page_selection: RowSelection<'_>,
    selected_count: u32,
    all_valid: bool,
    target: StepTarget<'_, '_>,
    scratch: &mut FrseScratch,
) -> Result<Step, PageReadError> {
    use crate::primitives::{Bits, BitsMut, fill_bits_preserving};

    let StepTarget {
        levels: mut levels_target,
        values: values_target,
        view_page_sink,
    } = target;
    let bit_offset = values_target.bit_offset;
    let (dense_range_len, dense_sel, slot_val) = if all_valid {
        (
            page_selection.row_count(),
            page_selection.bits(),
            SlotValidity::AllValid,
        )
    } else {
        (
            0,
            Bits {
                bytes: &[],
                bit_offset: 0,
            },
            SlotValidity::AllNull,
        )
    };
    let step = cursor.decode_masked_step(
        values,
        dense_range_len,
        dense_sel,
        slot_val,
        values_target,
        scratch,
        view_page_sink,
    )?;
    if step.output_full.is_none()
        && let Some(leaf) = levels_target.leaf.as_deref_mut()
    {
        fill_bits_preserving(
            BitsMut {
                bytes: leaf,
                bit_offset,
            },
            selected_count,
            all_valid,
        );
    }
    Ok(step)
}

#[cfg(feature = "frse")]
#[expect(
    clippy::too_many_arguments,
    reason = "internal helper compacting mixed validity and selection masks for FRSE masked decode"
)]
fn decode_frse_mixed_selection(
    cursor: &mut values::FrseCursor,
    values: &[u8],
    page_selection: RowSelection<'_>,
    selected_count: u32,
    dense_range_len: u32,
    validity_bytes: usize,
    target: StepTarget<'_, '_>,
    scratch: &mut FrseScratch,
    sel_scratch: &mut FrseSelectionScratch,
) -> Result<Step, PageReadError> {
    use crate::primitives::{BitMaskSlice, Bits, BitsMut, compact_bits, copy_bits};

    let StepTarget {
        levels: mut levels_target,
        values: values_target,
        view_page_sink,
    } = target;
    let page_rows = page_selection.row_count();
    let bit_offset = values_target.bit_offset;
    let out_val_bytes = (selected_count as usize).div_ceil(8);
    if sel_scratch.out_validity.len() < out_val_bytes {
        sel_scratch.out_validity.resize(out_val_bytes, 0);
    }
    let dense_sel_bytes = (dense_range_len as usize).div_ceil(8);
    if sel_scratch.dense_sel.len() < dense_sel_bytes {
        sel_scratch.dense_sel.resize(dense_sel_bytes, 0);
    }
    let validity_bits = Bits {
        bytes: &sel_scratch.validity[..validity_bytes],
        bit_offset: 0,
    };
    let (out_written, selected_valid) = compact_bits(
        validity_bits,
        page_selection.bits(),
        BitsMut {
            bytes: &mut sel_scratch.out_validity[..out_val_bytes],
            bit_offset: 0,
        },
        page_rows,
    );
    debug_assert_eq!(out_written, selected_count);
    let (dense_written, dense_selected) = compact_bits(
        page_selection.bits(),
        validity_bits,
        BitsMut {
            bytes: &mut sel_scratch.dense_sel[..dense_sel_bytes],
            bit_offset: 0,
        },
        page_rows,
    );
    debug_assert_eq!(dense_written, dense_range_len);
    debug_assert_eq!(dense_selected, selected_valid);

    let slot_val = if selected_valid == 0 {
        SlotValidity::AllNull
    } else if selected_valid == selected_count {
        SlotValidity::AllValid
    } else {
        SlotValidity::Mixed(BitMaskSlice {
            bytes: &sel_scratch.out_validity[..out_val_bytes],
            bit_offset: 0,
            ones_count: selected_valid,
        })
    };
    let step = cursor.decode_masked_step(
        values,
        dense_range_len,
        Bits {
            bytes: &sel_scratch.dense_sel[..dense_sel_bytes],
            bit_offset: 0,
        },
        slot_val,
        values_target,
        scratch,
        view_page_sink,
    )?;
    if step.output_full.is_none()
        && let Some(leaf) = levels_target.leaf.as_deref_mut()
    {
        copy_bits(
            Bits {
                bytes: &sel_scratch.out_validity[..out_val_bytes],
                bit_offset: 0,
            },
            BitsMut {
                bytes: leaf,
                bit_offset,
            },
            selected_count as usize,
        );
    }
    Ok(step)
}

/// Resolves a ready page's framed sections from `bytes` and/or `buffers.scratch`.
#[inline]
fn resolve_ready_body<'b, 'c>(
    pending: &PendingPage,
    ready: &ReadyPage,
    bytes: ChunkBytes<'b>,
    buffers: &'b mut ReaderBuffers<'c>,
) -> Result<(BodySlices<'b>, &'b Arc<Vec<u8>>, &'b mut ValuesBuffers<'c>), Stopped> {
    let ReaderBuffers {
        scratch,
        values: values_buffers,
        ..
    } = buffers;
    let stored = match ready.storage {
        BodyStorage::Stored | BodyStorage::ScratchValues => {
            let Some(stored) = pending.body.fetch(bytes) else {
                return Err(pending.body.missing_bytes());
            };
            stored
        }
        BodyStorage::ScratchWhole => &[],
    };
    let scratch_ref: &Arc<Vec<u8>> = scratch;
    let body = ready.storage.resolve(ready.layout, stored, scratch_ref);
    Ok((body, scratch_ref, values_buffers))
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
            && !pending.levels.has_levels()
            && matches!(pending.encoding, PageEncoding::Plain)
            && pending.codec.is_none()
            && pending.body.crc.is_none()
            && !pending.body.is_encrypted();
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

    /// Whether this page's body is encrypted.
    pub(in crate::read::column) const fn is_encrypted(&self) -> bool {
        self.pending.body.is_encrypted()
    }

    /// The resolved data-page values encoding.
    pub(super) const fn encoding(&self) -> PageEncoding {
        self.pending.encoding
    }

    /// Whether this data page's values are dictionary-encoded.
    pub(super) const fn uses_dictionary(&self) -> bool {
        matches!(self.pending.encoding, PageEncoding::Dictionary(_))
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
        Result<
            (
                &'s mut ReadyPage,
                BodySlices<'b>,
                &'b Arc<Vec<u8>>,
                &'b mut ValuesBuffers<'c>,
            ),
            Stopped,
        >,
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
        let (body, scratch, values_buffers) =
            match resolve_ready_body(&self.pending, ready, bytes, buffers) {
                Ok(resolved) => resolved,
                Err(stop) => return Ok(Err(stop)),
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
        Ok(Ok((ready, body, scratch, values_buffers)))
    }

    /// Prepares this page (if pending) and resolves its body slices once so a caller can
    /// execute multiple skips and decode steps on the same page without re-fetching
    /// `ChunkBytes` or re-resolving `BodyStorage` on every run.
    ///
    /// Returns `Ok(Err(stop))` when `bytes` does not hold the page's body.
    pub(super) fn prepare_run<'p, 'b, 'c>(
        &'p mut self,
        bytes: ChunkBytes<'b>,
        plan: ChunkPlan,
        buffers: &'b mut ReaderBuffers<'c>,
    ) -> Result<Result<PreparedPageRun<'p, 'b, 'c>, Stopped>, ReadError> {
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
        let (body, scratch, values_buffers) =
            match resolve_ready_body(&self.pending, ready, bytes, buffers) {
                Ok(resolved) => resolved,
                Err(stop) => return Ok(Err(stop)),
            };
        let all_valid_page = matches!(ready.levels, PageLevels::AllValid);
        Ok(Ok(PreparedPageRun {
            page_offset: self.pending.body.page_offset,
            body_offset: self.pending.body.offset,
            entry_count: self.entry_count,
            entry_count_left: &mut self.entry_count_left,
            skip_pending: &mut self.skip_pending,
            all_valid_page,
            ready,
            body,
            scratch,
            values_buffers,
        }))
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
        let body_offset = self.pending.body.offset;
        let page_entry_count = self.entry_count;
        let page_entry_count_left = self.entry_count_left;
        let (ready, buf, scratch, values_buffers) =
            match self.resolve_body(bytes, plan, buffers, true)? {
                Ok(resolved) => resolved,
                Err(stop) => return Ok(Err(stop)),
            };
        let page = PageEntries {
            count: page_entry_count,
            left: page_entry_count_left,
            all_valid_page: matches!(ready.levels, PageLevels::AllValid),
        };
        let step = ready
            .decode_step(
                buf,
                body_offset,
                scratch,
                plan,
                target,
                values_buffers,
                page,
            )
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
        let body_offset = self.pending.body.offset;
        let must_check_row_start = self.needs_row_start_check(must_start_row);
        let page = PageEntries {
            count: self.entry_count,
            left: self.entry_count_left,
            all_valid_page: false,
        };
        let (ready, buf, scratch, values_buffers) =
            match self.resolve_body(bytes, plan, buffers, true)? {
                Ok(resolved) => resolved,
                Err(stop) => return Ok(Err(stop)),
            };
        let repeated = ready.decode_repeated_step(
            buf,
            body_offset,
            scratch,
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
        let skip = if !self.is_encrypted()
            && let (
                PageState::Pending | PageState::V2RepetitionOnly(_),
                PageFormat::V2(sizes),
                Some(rep_encoding),
            ) = (
                self.state,
                self.pending.format,
                self.pending.levels.repetition(),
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
            let (ready, body, _, _) = match self.resolve_body(bytes, plan, buffers, false)? {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page::V2LevelsSizes;
    use crate::read::column::chunk::TypeEncodings;
    use crate::read::column::layout::dictionary::IndexBuf;
    use crate::read::column::layout::{OutputFull, StoredForm};

    struct TestReaderBuffers {
        codecs: Codecs,
        scratch: Arc<Vec<u8>>,
        dictionary: DictionaryBuffer,
        delta_byte_array: DeltaByteArrayState,
        dense_staging: Vec<u8>,
        index_buf: Option<Box<IndexBuf>>,
        alp_unsorted_scratch: Vec<u32>,
        #[cfg(feature = "frse")]
        frse_scratch: FrseScratch,
        #[cfg(feature = "frse")]
        frse_selection_scratch: FrseSelectionScratch,
        #[cfg(feature = "encryption")]
        decrypt_buf: Vec<u8>,
        #[cfg(feature = "encryption")]
        aad_buf: Vec<u8>,
    }

    impl TestReaderBuffers {
        fn new() -> Self {
            Self {
                codecs: Codecs::new(),
                scratch: Arc::new(Vec::new()),
                dictionary: DictionaryBuffer::default(),
                delta_byte_array: DeltaByteArrayState::default(),
                dense_staging: Vec::new(),
                index_buf: None,
                alp_unsorted_scratch: Vec::new(),
                #[cfg(feature = "frse")]
                frse_scratch: FrseScratch::default(),
                #[cfg(feature = "frse")]
                frse_selection_scratch: FrseSelectionScratch::default(),
                #[cfg(feature = "encryption")]
                decrypt_buf: Vec::new(),
                #[cfg(feature = "encryption")]
                aad_buf: Vec::new(),
            }
        }

        fn as_buffers(&mut self) -> ReaderBuffers<'_> {
            ReaderBuffers {
                codecs: &mut self.codecs,
                scratch: &mut self.scratch,
                values: ValuesBuffers {
                    dictionary: &self.dictionary,
                    delta_byte_array: &mut self.delta_byte_array,
                    dense_staging: &mut self.dense_staging,
                    index_buf: &mut self.index_buf,
                    alp_unsorted_scratch: &mut self.alp_unsorted_scratch,
                    #[cfg(feature = "frse")]
                    frse_scratch: &mut self.frse_scratch,
                    #[cfg(feature = "frse")]
                    frse_selection_scratch: &mut self.frse_selection_scratch,
                },
                #[cfg(feature = "encryption")]
                decryptor: None,
                #[cfg(feature = "encryption")]
                decrypt_buf: &mut self.decrypt_buf,
                #[cfg(feature = "encryption")]
                aad_buf: &mut self.aad_buf,
            }
        }
    }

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
        let mut test_buffers = TestReaderBuffers::new();
        let mut buffers = test_buffers.as_buffers();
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
                binary_layout: BinaryLayout::Offsets32,
                view_buffer_index: 0,
                borrowed_view_buffer_index: None,
                slot_count: 8,
            },
            view_page_sink: None,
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
                binary_layout: BinaryLayout::Offsets32,
                view_buffer_index: 0,
                borrowed_view_buffer_index: None,
                slot_count: 5,
            },
            view_page_sink: None,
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
                #[cfg(feature = "encryption")]
                encryption: None,
            },
            uncompressed_size: size,
            codec: None,
            encoding: PageEncoding::Plain,
            format: PageFormat::V2(V2LevelsSizes {
                repetition_levels_size: 0,
                definition_levels_size: def_levels_size,
            }),
            levels: prepare::PageLevelsEncoding::Definition(LevelsEncoding::Rle),
        }
    }

    const fn v2_plain_byte_array_plan() -> ChunkPlan {
        ChunkPlan {
            stored_form: StoredForm::ByteArray,
            values_decode: ValuesDecode::ByteArray {
                validate_utf8: false,
                layout: BinaryLayout::Offsets32,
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
        let mut test_buffers = TestReaderBuffers::new();
        let mut buffers = test_buffers.as_buffers();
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
                        binary_layout: BinaryLayout::Offsets32,
                        view_buffer_index: 0,
                        borrowed_view_buffer_index: None,
                        slot_count: 3,
                    },
                    view_page_sink: None,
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
                #[cfg(feature = "encryption")]
                encryption: None,
            },
            uncompressed_size: 18,
            codec: None,
            encoding: PageEncoding::Plain,
            format: PageFormat::V2(V2LevelsSizes {
                repetition_levels_size: 2,
                definition_levels_size: 0,
            }),
            levels: prepare::PageLevelsEncoding::None,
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
