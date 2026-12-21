//! Caller output buffer validation, per-step slicing, and commit for one read call
//! ([`BatchTarget`]).

use std::ops::Range;

use super::chunk::{ChunkPlan, ValuesLayout};
use super::layout::compact::{
    compact_byte_array_bytes, compact_byte_views, compact_fixed_bytes, compact_validity,
};
use super::layout::{Step, ValuesTarget};
use super::levels::{LevelsTarget, PageLevels};
use super::options::BinaryLayout;
use super::output::{
    AncestorKind, AncestorOutput, ColumnOutput, OutputBuffer, Progress, Stopped, ViewPageSink,
};
use super::page::StepTarget;
use super::reader::{COMPACT_BITMAP_BYTES, CompactScratch};
use super::selection::RowSelection;
use crate::errors::ReadError;
use crate::primitives::{Bits, BitsMut, compact_bits};

/// Leaf-slot budget for one repeated step: either capped by the variable-width per-step
/// bound (hitting it continues looping), or bounded by a real caller buffer (hitting it
/// reports [`Stopped::OutputFull`] for that buffer).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LeafSlotLimit {
    /// Capped by [`BatchTarget::variable_step_slot_cap`]; hitting it is not `OutputFull`.
    StepCap(u32),
    /// Bounded by a caller buffer; hitting it reports `OutputFull` for `buffer`.
    Buffer { room: u32, buffer: OutputBuffer },
}

impl LeafSlotLimit {
    /// Maximum leaf slots this step may open.
    #[inline]
    pub(super) const fn slot_count(self) -> u32 {
        match self {
            Self::StepCap(cap) => cap,
            Self::Buffer { room, .. } => room,
        }
    }
}

/// Minimum per-step slot cap for variable-width columns when the `values` buffer has
/// little room left: keeps `OutputFull` level rewinds and re-walks bounded while still
/// amortizing per-step overhead on empty-string and all-null pages.
const VARIABLE_STEP_SLOTS_MIN: u32 = 256;

/// The caller's values buffers for one call, by how its chunk lays values out, each
/// checked to hold the call's slots.
enum BatchValues<'a> {
    /// The bytes of the call's slots, `value_size` a slot, back to back.
    Fixed {
        values: &'a mut [u8],
        value_size: u32,
    },
    /// The bitmap through the call's last slot. Slots share bytes, so every step is
    /// handed the whole of it and finds its slots at its bit offset, as levels do.
    Bitmap { values: &'a mut [u8] },
    /// All the room the call has for string bytes, of which `size_written` are written,
    /// the first at Arrow offset `base_offset`, and the call's per-slot metadata buffer:
    /// 4-byte (`Offsets32`), 8-byte (`Offsets64`), or 16-byte German-style views (`View`).
    Variable {
        values: &'a mut [u8],
        base_offset: u64,
        size_written: usize,
        offsets: &'a mut [u8],
        binary_layout: BinaryLayout,
        view_buffer_index: u32,
        /// Whether variable-width `values` was capped by `i32::MAX` rather than buffer size.
        capped_by_i32_max: bool,
    },
}

/// Flat vs. repeated progress tracking for [`BatchTarget`].
enum BatchMode {
    /// Non-repeated column: one slot equals one row, reserved up front.
    Flat {
        reserved: u32,
        /// When a non-repeated selection read reserved fewer rows than `selected_count`, the
        /// tightest caller buffer to report in [`Stopped::OutputFull`].
        limiting_buffer: Option<OutputBuffer>,
    },
    /// Repeated column: top-level rows are counted as repetition levels close them.
    Repeated { rows_written: u32 },
}

/// Validated caller buffers and running progress for one `read` or `read_dictionary` call.
pub(super) struct BatchTarget<'a, 'b> {
    values: BatchValues<'a>,
    /// Written by a nullable leaf's levels a step at a time, and by `commit` for a
    /// required leaf's.
    validity: Option<&'a mut [u8]>,
    ancestors: &'a mut [AncestorOutput<'b>],
    leaf_nullable: bool,
    mode: BatchMode,
    /// Optional sink for zero-copy `PLAIN` `ByteView` page buffers.
    view_page_sink: Option<ViewPageSink<'a>>,
    /// The output's counts, which `commit` adds the call's to. Until then `*slot_count`
    /// is the bit of the call's first leaf slot in leaf bitmaps.
    row_count: &'a mut u32,
    slot_count: &'a mut u32,
    null_count: &'a mut u32,
    values_size: &'a mut u64,
    slots_written: u32,
    null_count_written: u32,
}

impl<'a, 'b> BatchTarget<'a, 'b> {
    /// Checks that `output` (including any attached ancestors) can take `row_count` more
    /// rows of what `plan` writes, initializes leading `0` offsets when appending to an
    /// empty batch, and reserves the batch target for stepping.
    ///
    /// For a non-repeated column, every buffer is validated to hold `row_count` slots up
    /// front; for a repeated column, only row-indexed buffers are validated up front and
    /// slot-indexed buffers stop with [`Stopped::OutputFull`] when full.
    pub(super) fn reserve(
        output: &'a mut ColumnOutput<'_, 'b>,
        plan: ChunkPlan,
        row_count: u32,
    ) -> Result<Self, ReadError> {
        Self::reserve_mode(output, plan, ReserveMode::Exact(row_count))
    }

    /// Validates `output` for a non-repeated selection read with `selected_count` selected
    /// rows, reserving up to the caller's available buffer room.
    ///
    /// When the caller's `output` can hold fewer than `selected_count` rows, the tightest
    /// buffer is recorded internally so [`Self::limiting_buffer`] reports it in
    /// [`Stopped::OutputFull`] once `slots_left() == 0`.
    pub(super) fn reserve_selected(
        output: &'a mut ColumnOutput<'_, 'b>,
        plan: ChunkPlan,
        selected_count: u32,
    ) -> Result<Self, ReadError> {
        debug_assert!(!plan.repeated());
        Self::reserve_mode(output, plan, ReserveMode::UpTo(selected_count))
    }

    fn reserve_mode(
        output: &'a mut ColumnOutput<'_, 'b>,
        plan: ChunkPlan,
        mode: ReserveMode,
    ) -> Result<Self, ReadError> {
        let ColumnOutput {
            values,
            offsets,
            validity,
            ancestors,
            row_count: output_row_count,
            slot_count: output_slot_count,
            null_count,
            values_size,
            view_buffer_index,
            view_page_buffers,
            view_page_buffer_base,
        } = output;
        let (repeated, leaf_nullable) = (plan.repeated(), plan.leaf_nullable());
        if leaf_nullable && validity.is_none() {
            return Err(ReadError::ValidityMissing);
        }
        let requested = mode.requested();
        check_u32_limit(*output_row_count, requested)?;
        if !repeated {
            check_u32_limit(*output_slot_count, requested)?;
        }
        let (row_count, limiting_buffer) = match mode {
            ReserveMode::Exact(n) => (n, None),
            ReserveMode::UpTo(selected_count) => {
                let (room, buffer) = non_repeated_slot_room(
                    values.len(),
                    offsets.as_deref().map(<[u8]>::len),
                    validity.as_deref().map(<[u8]>::len),
                    ancestors,
                    *output_row_count,
                    *output_slot_count,
                    plan,
                );
                let reserve_rows = selected_count.min(room);
                let limiting = (room < selected_count).then_some(buffer);
                (reserve_rows, limiting)
            }
        };
        let rows =
            u64::from(*output_row_count)..u64::from(*output_row_count) + u64::from(row_count);
        let slots =
            u64::from(*output_slot_count)..u64::from(*output_slot_count) + u64::from(row_count);
        let values = reserve_values(
            values,
            offsets.as_deref_mut(),
            plan.values_layout(),
            repeated,
            slots.clone(),
            *output_slot_count,
            *values_size,
            *view_buffer_index,
        )?;
        if let Some(validity) = validity.as_deref() {
            let min_slots = if repeated {
                u64::from(*output_slot_count)
            } else {
                slots.end
            };
            check_validity_len(validity, min_slots)?;
        }
        // Non-repeated steps write ancestor validity bits at `slot_count + slots_written`,
        // so cross-column `OutputState` reuse with `slot_count > row_count` must validate
        // ancestors against `slots.end` rather than `rows.end`.
        let ancestor_end = if repeated { rows.end } else { slots.end };
        validate_ancestors(ancestors, plan, ancestor_end)?;
        let batch_mode = if repeated {
            BatchMode::Repeated { rows_written: 0 }
        } else {
            BatchMode::Flat {
                reserved: row_count,
                limiting_buffer,
            }
        };
        let view_page_sink = view_page_buffers
            .as_deref_mut()
            .map(|buffers| ViewPageSink {
                buffers,
                base_index: *view_page_buffer_base,
            });
        Ok(Self {
            values,
            validity: validity.as_deref_mut(),
            ancestors: &mut **ancestors,
            leaf_nullable,
            mode: batch_mode,
            view_page_sink,
            row_count: output_row_count,
            slot_count: output_slot_count,
            null_count,
            values_size,
            slots_written: 0,
            null_count_written: 0,
        })
    }

    /// Tightest caller buffer recorded by [`Self::reserve_selected`] when `output` could
    /// not hold every selected row, defaulting to [`OutputBuffer::Values`].
    #[inline]
    pub(super) const fn limiting_buffer(&self) -> OutputBuffer {
        match self.mode {
            BatchMode::Flat {
                limiting_buffer: Some(buffer),
                ..
            } => buffer,
            _ => OutputBuffer::Values,
        }
    }

    /// Reserved slots not yet filled in this call (for non-repeated columns, where slots
    /// equal rows).
    #[inline]
    pub(super) const fn slots_left(&self) -> u32 {
        match self.mode {
            BatchMode::Flat { reserved, .. } => reserved - self.slots_written,
            BatchMode::Repeated { .. } => {
                debug_assert!(false, "slots_left called on repeated BatchTarget");
                0
            }
        }
    }

    /// Slots written so far in this call.
    #[inline]
    pub(super) const fn slots_written(&self) -> u32 {
        self.slots_written
    }

    /// Top-level rows completed so far in this call.
    #[inline]
    pub(super) const fn rows_written(&self) -> u32 {
        match self.mode {
            BatchMode::Repeated { rows_written } => rows_written,
            BatchMode::Flat { .. } => self.slots_written,
        }
    }

    /// Remaining byte room in the `values` buffer for a variable-width (`BYTE_ARRAY`)
    /// column, or `0` for fixed-width and bitmap columns.
    #[inline]
    pub(super) const fn variable_values_room(&self) -> usize {
        match &self.values {
            BatchValues::Variable {
                values,
                size_written,
                ..
            } => values.len() - *size_written,
            BatchValues::Fixed { .. } | BatchValues::Bitmap { .. } => 0,
        }
    }

    /// Attached ancestors of this batch.
    #[inline]
    pub(super) const fn ancestors(&self) -> &[AncestorOutput<'b>] {
        self.ancestors
    }

    /// Whether a zero-copy `ByteView` page-buffer sink is attached to this batch.
    #[cfg(feature = "frse")]
    #[inline]
    pub(super) const fn has_view_page_sink(&self) -> bool {
        self.view_page_sink.is_some()
    }

    /// Compacts `selection.row_count()` rows decoded into `compact` into `self` according
    /// to `selection`.
    ///
    /// The caller guarantees that every selected row in `selection` fits in `self`'s
    /// reserved slots and variable-width values room.
    pub(super) fn compact_block(&mut self, compact: &CompactScratch, selection: RowSelection<'_>) {
        debug_assert!(matches!(self.mode, BatchMode::Flat { .. }));
        let staged_rows = selection.row_count();
        let mask = selection.bytes();
        let mask_offset = selection.bit_offset();
        let bit_offset = *self.slot_count + self.slots_written;
        let written = match &mut self.values {
            BatchValues::Fixed { values, value_size } => {
                let dst_start = self.slots_written as usize * *value_size as usize;
                compact_fixed_bytes(
                    &compact.values,
                    *value_size,
                    mask,
                    mask_offset,
                    staged_rows,
                    &mut values[dst_start..],
                )
            }
            BatchValues::Bitmap { values } => {
                compact_bits(
                    Bits {
                        bytes: &compact.values,
                        bit_offset: 0,
                    },
                    Bits {
                        bytes: mask,
                        bit_offset: mask_offset as usize,
                    },
                    BitsMut {
                        bytes: values,
                        bit_offset: bit_offset as usize,
                    },
                    staged_rows,
                )
                .0
            }
            BatchValues::Variable {
                values,
                base_offset,
                size_written,
                offsets,
                binary_layout,
                view_buffer_index,
                ..
            } => compact_variable_block(
                compact,
                mask,
                mask_offset,
                staged_rows,
                bit_offset,
                *binary_layout,
                *view_buffer_index,
                *base_offset,
                size_written,
                values,
                offsets,
            ),
        };
        debug_assert!(written <= self.slots_left());
        if self.leaf_nullable
            && let Some(dst_validity) = self.validity.as_deref_mut()
        {
            let (val_written, nulls) = compact_validity(
                &compact.validity,
                0,
                mask,
                mask_offset,
                staged_rows,
                dst_validity,
                bit_offset,
            );
            debug_assert_eq!(val_written, written);
            self.null_count_written += nulls;
        }
        if !self.ancestors.is_empty() {
            let (src_chunks, _) = compact.ancestor_bitmaps.as_chunks::<COMPACT_BITMAP_BYTES>();
            for (dst_ancestor, src_ancestor) in self.ancestors.iter_mut().zip(src_chunks) {
                let (anc_written, anc_nulls) = compact_validity(
                    src_ancestor,
                    0,
                    mask,
                    mask_offset,
                    staged_rows,
                    dst_ancestor.buffer,
                    bit_offset,
                );
                debug_assert_eq!(anc_written, written);
                dst_ancestor.state.null_count += anc_nulls;
            }
        }
        self.slots_written += written;
    }

    /// Records `count` completed top-level rows in a repeated read.
    #[inline]
    pub(super) const fn add_rows(&mut self, count: u32) {
        if let BatchMode::Repeated { rows_written } = &mut self.mode {
            *rows_written += count;
        } else {
            debug_assert!(false, "add_rows called on flat BatchTarget");
        }
    }

    /// Whether a variable-width `OutputFull` happened because 32-bit offsets hit
    /// `i32::MAX` rather than because the caller's slice ran out of space.
    #[inline]
    pub(super) const fn is_variable_at_offset_limit(&self) -> bool {
        matches!(
            self.values,
            BatchValues::Variable {
                capped_by_i32_max: true,
                ..
            }
        )
    }

    /// Per-step slot cap for variable-width columns proportional to the remaining
    /// `values` byte room (at least [`VARIABLE_STEP_SLOTS_MIN`]), bounding eager level
    /// decoding and `OutputFull` rollback work when the caller passes a small `values`
    /// buffer. Returns `u32::MAX` for fixed-width and bitmap columns.
    #[inline]
    pub(super) const fn variable_step_slot_cap(&self) -> u32 {
        match &self.values {
            BatchValues::Variable {
                values,
                size_written,
                binary_layout,
                ..
            } => {
                if matches!(binary_layout, BinaryLayout::View) && self.view_page_sink.is_some() {
                    return u32::MAX;
                }
                let room = values.len() - *size_written;
                let cap = room / 4;
                if cap < VARIABLE_STEP_SLOTS_MIN as usize {
                    VARIABLE_STEP_SLOTS_MIN
                } else if cap > u32::MAX as usize {
                    u32::MAX
                } else {
                    cap as u32
                }
            }
            BatchValues::Fixed { .. } | BatchValues::Bitmap { .. } => u32::MAX,
        }
    }

    /// Checks that leaf `offsets` (for variable-width columns) and every ancestor offsets
    /// buffer have room for `(slot_count + 1)` offsets before stepping.
    pub(super) fn check_slot_offsets_room(&self, entries_left: u32) -> Option<Stopped> {
        if let BatchValues::Variable {
            offsets,
            binary_layout,
            ..
        } = &self.values
        {
            let total_slots = u64::from(*self.slot_count) + u64::from(self.slots_written);
            if (offsets.len() as u64) < binary_layout.buffer_size(total_slots) {
                return Some(self.output_full_for(OutputBuffer::Offsets, entries_left));
            }
        }
        for (index, ancestor) in self.ancestors.iter().enumerate() {
            if let AncestorKind::Offsets { large, .. } = ancestor.kind {
                let off_bytes = if large { 8 } else { 4 };
                if ancestor.buffer.len() / off_bytes <= ancestor.state.slot_count as usize {
                    let index = u32::try_from(index).unwrap_or(u32::MAX);
                    return Some(
                        self.output_full_for(OutputBuffer::Ancestor { index }, entries_left),
                    );
                }
            }
        }
        None
    }

    /// Leaf-slot budget for one repeated step: the caller's remaining leaf-slot room
    /// capped by [`Self::variable_step_slot_cap`].
    #[inline]
    pub(super) fn repeated_step_limit(&self) -> LeafSlotLimit {
        let (room, buffer) = self.leaf_slot_room();
        let step_cap = self.variable_step_slot_cap();
        if step_cap < room {
            LeafSlotLimit::StepCap(step_cap)
        } else {
            LeafSlotLimit::Buffer { room, buffer }
        }
    }

    /// How many more leaf slots fit across `values`, leaf `offsets` (for strings), and
    /// leaf `validity`, together with which buffer is the tightest limit, capped so
    /// `slot_count` never overflows `u32::MAX`.
    fn leaf_slot_room(&self) -> (u32, OutputBuffer) {
        let slots_written = self.slots_written as usize;
        let total_slots = *self.slot_count as usize + slots_written;
        let (layout, values_size, offsets_size) = match &self.values {
            BatchValues::Fixed { values, value_size } => (
                ValuesLayout::Fixed {
                    value_size: *value_size,
                },
                values.len(),
                None,
            ),
            BatchValues::Bitmap { values } => (ValuesLayout::Bitmap, values.len(), None),
            BatchValues::Variable {
                values,
                offsets,
                binary_layout,
                ..
            } => (
                ValuesLayout::from_binary_layout(*binary_layout),
                values.len(),
                Some(offsets.len()),
            ),
        };
        leaf_slot_capacity(&LeafBuffers {
            layout,
            values_size,
            offsets_size,
            validity_size: self.validity.as_deref().map(<[u8]>::len),
            fixed_slots_used: slots_written,
            total_slots_used: total_slots,
        })
    }

    /// Computes [`Stopped::OutputFull`] with an upper-bound `needed` byte count for the
    /// remaining `entries_left` entries of the current page.
    pub(super) fn output_full_for(&self, buffer: OutputBuffer, entries_left: u32) -> Stopped {
        let total_slots = u64::from(*self.slot_count) + u64::from(self.slots_written);
        let entries = u64::from(entries_left.max(1));
        let needed_u64 = match buffer {
            OutputBuffer::Values => match &self.values {
                BatchValues::Fixed { values, value_size } => {
                    let needed_tail =
                        (u64::from(self.slots_written) + entries) * u64::from(*value_size);
                    needed_tail
                        .saturating_sub(values.len() as u64)
                        .max(u64::from(*value_size))
                }
                BatchValues::Bitmap { values } => bitmap_size(total_slots + entries)
                    .saturating_sub(values.len() as u64)
                    .max(1),
                BatchValues::Variable { .. } => entries,
            },
            OutputBuffer::Offsets => {
                let (found, layout) = match &self.values {
                    BatchValues::Variable {
                        offsets,
                        binary_layout,
                        ..
                    } => (offsets.len() as u64, *binary_layout),
                    _ => (0, BinaryLayout::Offsets32),
                };
                let slot_size = layout.slot_size() as u64;
                layout
                    .buffer_size(total_slots + entries)
                    .saturating_sub(found)
                    .max(slot_size)
            }
            OutputBuffer::Validity => {
                let found = self.validity.as_deref().map_or(0, <[u8]>::len) as u64;
                bitmap_size(total_slots + entries)
                    .saturating_sub(found)
                    .max(1)
            }
            OutputBuffer::Ancestor { index } => {
                if let Some(ancestor) = self.ancestors.get(index as usize) {
                    let found = ancestor.buffer.len() as u64;
                    let slots = match self.mode {
                        BatchMode::Repeated { .. } => u64::from(ancestor.state.slot_count),
                        BatchMode::Flat { .. } => total_slots.max(
                            u64::from(ancestor.state.slot_count) + u64::from(self.slots_written),
                        ),
                    };
                    match ancestor.kind {
                        AncestorKind::Validity { .. } => {
                            bitmap_size(slots + entries).saturating_sub(found).max(1)
                        }
                        AncestorKind::Offsets { large, .. } => {
                            let width = if large { 8_u64 } else { 4_u64 };
                            ((slots + entries + 1) * width)
                                .saturating_sub(found)
                                .max(width)
                        }
                    }
                } else {
                    entries
                }
            }
        };
        Stopped::OutputFull {
            buffer,
            needed: u32::try_from(needed_u64).unwrap_or(u32::MAX),
        }
    }

    /// Slices the levels and values targets for the next `slot_count` slots (`<= slots_left`
    /// for a non-repeated call, or up to the available leaf-slot room for a repeated call),
    /// attaching the caller's zero-copy view page buffer sink when `allow_borrowed_view` is
    /// `true`.
    #[inline]
    pub(super) fn step(
        &mut self,
        slot_count: u32,
        allow_borrowed_view: bool,
    ) -> StepTarget<'_, 'b> {
        debug_assert!(
            matches!(self.mode, BatchMode::Repeated { .. }) || slot_count <= self.slots_left()
        );
        let slots_written = self.slots_written as usize;
        let (values, offsets, base_offset, binary_layout, view_buffer_index) =
            match &mut self.values {
                BatchValues::Fixed { values, value_size } => {
                    let start = slots_written * *value_size as usize;
                    let end = start + slot_count as usize * *value_size as usize;
                    (
                        &mut values[start..end],
                        &mut [][..],
                        0,
                        BinaryLayout::Offsets32,
                        0,
                    )
                }
                BatchValues::Bitmap { values } => {
                    (&mut **values, &mut [][..], 0, BinaryLayout::Offsets32, 0)
                }
                BatchValues::Variable {
                    values,
                    base_offset,
                    size_written,
                    offsets,
                    binary_layout,
                    view_buffer_index,
                    ..
                } => {
                    let slot_size = binary_layout.slot_size();
                    let start =
                        (*self.slot_count as usize + slots_written + binary_layout.leading_slots())
                            * slot_size;
                    let end = start + slot_count as usize * slot_size;
                    let offsets_len = offsets.len();
                    debug_assert!(end <= offsets_len);
                    let offset = *base_offset + *size_written as u64;
                    let step_values = &mut values[*size_written..];
                    // Cap one decode step's value room to `i32::MAX` so relative 32-bit offsets
                    // fit before in-place 64-bit widening or view packing.
                    let max_step = i32::MAX.cast_unsigned() as usize;
                    let step_values = if step_values.len() > max_step {
                        &mut step_values[..max_step]
                    } else {
                        step_values
                    };
                    (
                        step_values,
                        &mut offsets[start..end],
                        offset,
                        *binary_layout,
                        *view_buffer_index,
                    )
                }
            };
        let view_page_sink = if allow_borrowed_view {
            self.view_page_sink.as_mut().map(|sink| ViewPageSink {
                buffers: sink.buffers,
                base_index: sink.base_index,
            })
        } else {
            None
        };
        StepTarget {
            levels: LevelsTarget {
                // A required leaf's validity, if passed, is filled once in `commit`.
                leaf: if self.leaf_nullable {
                    self.validity.as_deref_mut()
                } else {
                    None
                },
                ancestors: &mut *self.ancestors,
            },
            values: ValuesTarget {
                values,
                offsets,
                bit_offset: *self.slot_count as usize + slots_written,
                base_offset,
                binary_layout,
                view_buffer_index,
                borrowed_view_buffer_index: None,
                slot_count,
            },
            view_page_sink,
        }
    }

    /// Records the slots and bytes written by one decode step.
    #[inline]
    pub(super) fn advance(&mut self, step: &Step) {
        self.slots_written += step.slots;
        self.null_count_written += step.slots - step.values;
        match &mut self.values {
            BatchValues::Fixed { value_size, .. } => {
                debug_assert_eq!(
                    step.bytes_written,
                    step.slots as usize * *value_size as usize
                );
            }
            BatchValues::Bitmap { .. } => debug_assert_eq!(step.bytes_written, 0),
            BatchValues::Variable { size_written, .. } => *size_written += step.bytes_written,
        }
    }

    /// Commits the written rows, slots, null count, and value bytes onto `ColumnOutput`
    /// (filling an optional validity bitmap for a required leaf once through `levels/`),
    /// and returns the call's [`Progress`].
    pub(super) fn commit(self, stopped: Stopped) -> Progress {
        let bit_offset = *self.slot_count as usize;
        let values_size = match self.values {
            BatchValues::Fixed { value_size, .. } => {
                u64::from(self.slots_written) * u64::from(value_size)
            }
            // A bitmap's slots share bytes, so its steps report none: what it grew by
            // follows from the slots, and summed over calls is exactly the bytes that hold
            // them.
            BatchValues::Bitmap { .. } => {
                bitmap_size(bit_offset as u64 + u64::from(self.slots_written))
                    - bitmap_size(bit_offset as u64)
            }
            BatchValues::Variable { size_written, .. } => size_written as u64,
        };
        // A required leaf's validity, if the caller passed one, is filled once here
        // through `levels/`, not page by page.
        if !self.leaf_nullable
            && let Some(validity) = self.validity
        {
            PageLevels::fill_all_valid(
                &mut LevelsTarget {
                    leaf: Some(validity),
                    ancestors: &mut [],
                },
                bit_offset,
                self.slots_written,
            );
        }
        let rows_completed = match self.mode {
            BatchMode::Repeated { rows_written } => rows_written,
            BatchMode::Flat { .. } => {
                // Every slot of a column without repetition is a row, at every depth.
                for ancestor in self.ancestors {
                    ancestor.state.slot_count += self.slots_written;
                }
                self.slots_written
            }
        };
        *self.row_count += rows_completed;
        *self.slot_count += self.slots_written;
        *self.null_count += self.null_count_written;
        *self.values_size += values_size;
        Progress {
            row_count: rows_completed,
            null_count: self.null_count_written,
            stopped,
        }
    }
}

/// Compacts staged variable-width rows (`Offsets32`, `Offsets64`, or `View`) from
/// `compact` into `(values, offsets)` according to `mask`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal compaction dispatch splitting BatchValues::Variable fields"
)]
fn compact_variable_block(
    compact: &CompactScratch,
    mask: &[u8],
    mask_offset: u32,
    staged_rows: u32,
    bit_offset: u32,
    binary_layout: BinaryLayout,
    view_buffer_index: u32,
    base_offset: u64,
    size_written: &mut usize,
    values: &mut [u8],
    offsets: &mut [u8],
) -> u32 {
    let compacted = match binary_layout {
        BinaryLayout::View => {
            let src_views = &compact.offsets[..staged_rows as usize * 16];
            let dst_view_start = bit_offset as usize * 16;
            let cur_offset = (base_offset + *size_written as u64) as u32;
            compact_byte_views(
                &compact.values,
                src_views,
                mask,
                mask_offset,
                staged_rows,
                &mut values[*size_written..],
                &mut offsets[dst_view_start..],
                cur_offset,
                view_buffer_index,
            )
        }
        BinaryLayout::Offsets32 | BinaryLayout::Offsets64 => {
            let large_offsets = matches!(binary_layout, BinaryLayout::Offsets64);
            let off_bytes = if large_offsets { 8 } else { 4 };
            let src_offsets = &compact.offsets[..(staged_rows as usize + 1) * off_bytes];
            let dst_off_start = (bit_offset as usize + 1) * off_bytes;
            let cur_offset = base_offset + *size_written as u64;
            compact_byte_array_bytes(
                &compact.values,
                src_offsets,
                mask,
                mask_offset,
                staged_rows,
                &mut values[*size_written..],
                &mut offsets[dst_off_start..],
                cur_offset,
                large_offsets,
            )
        }
    };
    debug_assert!(compacted.is_some());
    let (rows, bytes_written) = compacted.unwrap_or((0, 0));
    *size_written += bytes_written;
    rows
}

/// Validates and slices the caller's values (and leaf offsets, for variable-width columns)
/// for one call, returning the prepared [`BatchValues`].
#[expect(
    clippy::too_many_arguments,
    reason = "internal buffer reservation splitting ColumnOutput fields"
)]
fn reserve_values<'a>(
    values: &'a mut [u8],
    offsets: Option<&'a mut [u8]>,
    layout: ValuesLayout,
    repeated: bool,
    rows: Range<u64>,
    output_slot_count: u32,
    values_size: u64,
    view_buffer_index: u32,
) -> Result<BatchValues<'a>, ReadError> {
    match (layout, offsets) {
        (ValuesLayout::Fixed { value_size }, _) if repeated => {
            let start = (output_slot_count as usize)
                .saturating_mul(value_size as usize)
                .min(values.len());
            Ok(BatchValues::Fixed {
                values: &mut values[start..],
                value_size,
            })
        }
        (ValuesLayout::Fixed { value_size }, _) => {
            let reserved = reserve_values_stride(values.len(), rows, value_size)?;
            Ok(BatchValues::Fixed {
                values: &mut values[reserved],
                value_size,
            })
        }
        (ValuesLayout::Bitmap, _) if repeated => Ok(BatchValues::Bitmap { values }),
        (ValuesLayout::Bitmap, _) => {
            let size = reserve_values_bits(values.len(), rows.end)?;
            Ok(BatchValues::Bitmap {
                values: &mut values[..size],
            })
        }
        (ValuesLayout::Variable | ValuesLayout::LargeVariable | ValuesLayout::View, offsets) => {
            let Some(binary_layout) = layout.binary_layout() else {
                return Err(ReadError::OffsetsMissing);
            };
            let Some(offsets) = offsets else {
                return Err(ReadError::OffsetsMissing);
            };
            let large_offsets = matches!(binary_layout, BinaryLayout::Offsets64);
            let (offsets, (room, base_offset, capped_by_i32_max)) = match binary_layout {
                BinaryLayout::View => {
                    let views = if repeated {
                        offsets
                    } else {
                        let needed = rows.end * 16;
                        let found = offsets.len() as u64;
                        if needed > found {
                            return Err(ReadError::OffsetsTooSmall { needed, found });
                        }
                        &mut offsets[..needed as usize]
                    };
                    let value_room = reserve_byte_array_values(values.len(), values_size, false)?;
                    (views, value_room)
                }
                BinaryLayout::Offsets32 | BinaryLayout::Offsets64 => {
                    let off_bytes = if large_offsets { 8 } else { 4 };
                    let offs = if repeated {
                        if output_slot_count == 0 && offsets.len() >= off_bytes {
                            offsets[..off_bytes].fill(0);
                        }
                        offsets
                    } else {
                        reserve_offsets(offsets, rows, off_bytes)?
                    };
                    let value_room =
                        reserve_byte_array_values(values.len(), values_size, large_offsets)?;
                    (offs, value_room)
                }
            };
            Ok(BatchValues::Variable {
                values: &mut values[room],
                base_offset,
                size_written: 0,
                offsets,
                binary_layout,
                view_buffer_index,
                capped_by_i32_max,
            })
        }
    }
}

/// Validates that a values buffer of `values_len` bytes holds `slots` (from the
/// output's first) at `value_size` bytes each, and returns the bytes of `slots`.
fn reserve_values_stride(
    values_len: usize,
    slots: Range<u64>,
    value_size: u32,
) -> Result<Range<usize>, ReadError> {
    let needed = slots.end * u64::from(value_size);
    let found = values_len as u64;
    if needed > found {
        return Err(ReadError::OutputTooSmall { needed, found });
    }
    // At most `values_len`, just checked.
    let start = slots.start * u64::from(value_size);
    Ok(start as usize..needed as usize)
}

/// The bytes of a bitmap that hold `slot_count` slots, a bit each.
const fn bitmap_size(slot_count: u64) -> u64 {
    slot_count.div_ceil(8)
}

/// Validates that a bitmap values buffer of `values_len` bytes holds `slot_count` slots,
/// a bit each, and returns the bytes that hold them: slots share bytes, so every step is
/// handed the whole bitmap.
fn reserve_values_bits(values_len: usize, slot_count: u64) -> Result<usize, ReadError> {
    let needed = bitmap_size(slot_count);
    let found = values_len as u64;
    if needed > found {
        return Err(ReadError::OutputTooSmall { needed, found });
    }
    Ok(needed as usize)
}

/// Reserves the appendable tail of a variable-width values buffer of `values_len` bytes
/// starting at `values_size`, capped so 32-bit Arrow offsets never exceed `i32::MAX`, and
/// returns its bytes and the Arrow offset of its first.
///
/// # Errors
///
/// Returns [`ReadError::ValuesBeyondOffsets`] if `values_size` is past `i32::MAX`: byte
/// array batches never write past it, so the output was filled by fixed-width reads.
fn reserve_byte_array_values(
    values_len: usize,
    values_size: u64,
    large_offsets: bool,
) -> Result<(Range<usize>, u64, bool), ReadError> {
    let offset_max = if large_offsets {
        i64::MAX.cast_unsigned()
    } else {
        u64::from(i32::MAX.cast_unsigned())
    };
    if values_size > offset_max {
        return Err(ReadError::ValuesBeyondOffsets { values_size });
    }
    let start = usize::try_from(values_size)
        .unwrap_or(values_len)
        .min(values_len);
    let max_room = usize::try_from(offset_max - values_size).unwrap_or(usize::MAX);
    let available = values_len - start;
    let capped = available > max_room;
    let room = max_room.min(available);
    Ok((start..start + room, values_size, capped))
}

/// Validates that `offsets` holds an ending offset (`off_bytes` = 4 or 8) for every slot
/// through `slots` (from the output's first) after the leading one, initializes that
/// leading `0` when `slots` start the output, and returns the offsets slice through
/// `slots.end`.
fn reserve_offsets(
    offsets: &mut [u8],
    slots: Range<u64>,
    off_bytes: usize,
) -> Result<&mut [u8], ReadError> {
    let needed = (slots.end + 1) * off_bytes as u64;
    let found = offsets.len() as u64;
    if needed > found {
        return Err(ReadError::OffsetsTooSmall { needed, found });
    }
    if slots.start == 0 {
        offsets[..off_bytes].fill(0);
    }
    // At most `offsets.len()`, just checked.
    Ok(&mut offsets[..needed as usize])
}

/// Whether `ancestor`'s levels are within those of the chunk `plan` reads: a depth the
/// chunk has (offsets one of its repeated depths, `1..=R`), and a threshold among its
/// definition levels (`1..=definition_level_max`).
const fn is_ancestor_in_chunk(ancestor: &AncestorOutput<'_>, plan: ChunkPlan) -> bool {
    match ancestor.kind {
        AncestorKind::Validity {
            depth,
            slot_definition_level,
            threshold,
        } => {
            threshold > 0
                && threshold <= plan.definition_level_max
                && depth <= plan.repetition_level_max
                && slot_definition_level <= threshold
        }
        AncestorKind::Offsets {
            parent_depth,
            parent_definition_level,
            child_definition_level,
            ..
        } => {
            let Some(child_depth) = parent_depth.checked_add(1) else {
                return false;
            };
            child_definition_level > 0
                && child_definition_level <= plan.definition_level_max
                && child_depth <= plan.repetition_level_max
                && parent_definition_level <= child_definition_level
        }
    }
}

/// Validates that every ancestor matches `plan` and has enough buffer room for
/// `ancestor_end` (`rows.end` for repeated columns, `slots.end` for non-repeated columns),
/// initializing the leading `0` offset on empty offset buffers.
fn validate_ancestors(
    ancestors: &mut [AncestorOutput<'_>],
    plan: ChunkPlan,
    ancestor_end: u64,
) -> Result<(), ReadError> {
    for (index, ancestor) in ancestors.iter_mut().enumerate() {
        let index = index as u64;
        if !is_ancestor_in_chunk(ancestor, plan) {
            let (depth, threshold) = match ancestor.kind {
                AncestorKind::Validity {
                    depth, threshold, ..
                } => (depth, threshold),
                AncestorKind::Offsets {
                    parent_depth,
                    child_definition_level,
                    ..
                } => (parent_depth.saturating_add(1), child_definition_level),
            };
            return Err(ReadError::InvalidAncestor {
                index,
                depth,
                threshold,
            });
        }
        let needed = match ancestor.kind {
            AncestorKind::Validity { .. } => {
                let min_slots = if ancestor.is_row_indexed() {
                    ancestor_end.max(u64::from(ancestor.state.slot_count))
                } else {
                    u64::from(ancestor.state.slot_count)
                };
                bitmap_size(min_slots)
            }
            AncestorKind::Offsets { large, .. } if ancestor.is_row_indexed() => {
                (ancestor_end + 1) * if large { 8 } else { 4 }
            }
            AncestorKind::Offsets { .. } => 0,
        };
        let found = ancestor.buffer.len() as u64;
        if needed > found {
            return Err(ReadError::AncestorTooSmall {
                index,
                needed,
                found,
            });
        }
        if let AncestorKind::Offsets { large, .. } = ancestor.kind {
            let off_bytes = if large { 8 } else { 4 };
            if ancestor.state.slot_count == 0 && ancestor.buffer.len() >= off_bytes {
                ancestor.buffer[..off_bytes].fill(0);
            }
        }
    }
    Ok(())
}

/// Validates that `validity` has a bit for each of `slot_count` slots.
const fn check_validity_len(validity: &[u8], slot_count: u64) -> Result<(), ReadError> {
    let needed = bitmap_size(slot_count);
    let found = validity.len() as u64;
    if needed > found {
        return Err(ReadError::ValidityTooSmall { needed, found });
    }
    Ok(())
}

/// Buffer byte lengths and already-occupied slot counts for [`leaf_slot_capacity`].
struct LeafBuffers {
    layout: ValuesLayout,
    values_size: usize,
    offsets_size: Option<usize>,
    validity_size: Option<usize>,
    /// Slots already occupied in `values` for fixed-width layouts (tail-relative in
    /// [`BatchTarget`], buffer-relative in [`ColumnOutput`]).
    fixed_slots_used: usize,
    /// Total slots already occupied in bitmaps and offset buffers.
    total_slots_used: usize,
}

/// How many more leaf slots fit across `values`, `offsets` (for variable-width), and
/// `validity`, together with the tightest buffer, capped so `total_slots_used` never
/// overflows `u32::MAX`.
fn leaf_slot_capacity(buffers: &LeafBuffers) -> (u32, OutputBuffer) {
    let max_extra = (u32::MAX as usize).saturating_sub(buffers.total_slots_used);
    let values_cap = match buffers.layout {
        ValuesLayout::Fixed { value_size } => (buffers.values_size / value_size as usize)
            .saturating_sub(buffers.fixed_slots_used)
            .min(max_extra) as u32,
        ValuesLayout::Bitmap => buffers
            .values_size
            .saturating_mul(8)
            .saturating_sub(buffers.total_slots_used)
            .min(max_extra) as u32,
        ValuesLayout::Variable | ValuesLayout::LargeVariable | ValuesLayout::View => {
            max_extra as u32
        }
    };
    let mut best = (values_cap, OutputBuffer::Values);
    if let Some(binary_layout) = buffers.layout.binary_layout()
        && let Some(offsets_size) = buffers.offsets_size
    {
        let offsets_cap = binary_layout
            .slot_capacity(offsets_size, buffers.total_slots_used)
            .min(max_extra) as u32;
        if offsets_cap < best.0 {
            best = (offsets_cap, OutputBuffer::Offsets);
        }
    }
    if let Some(validity_size) = buffers.validity_size {
        let validity_cap = validity_size
            .saturating_mul(8)
            .saturating_sub(buffers.total_slots_used)
            .min(max_extra) as u32;
        if validity_cap < best.0 {
            best = (validity_cap, OutputBuffer::Validity);
        }
    }
    best
}

/// Checks that `existing + added` fits within `u32::MAX`.
fn check_u32_limit(existing: u32, added: u32) -> Result<(), ReadError> {
    let rows = u64::from(existing) + u64::from(added);
    if rows > u64::from(u32::MAX) {
        return Err(ReadError::RowsBeyondLimit { rows });
    }
    Ok(())
}

/// Reservation strategy for [`BatchTarget::reserve_mode`].
#[derive(Debug, Clone, Copy)]
enum ReserveMode {
    /// Require room for all `n` rows up front, returning a `TooSmall` error otherwise.
    Exact(u32),
    /// Reserve up to `n` rows that fit in the caller's buffers and record the tightest
    /// buffer when fewer than `n` fit.
    UpTo(u32),
}

impl ReserveMode {
    const fn requested(self) -> u32 {
        match self {
            Self::Exact(n) | Self::UpTo(n) => n,
        }
    }
}

/// How many additional non-repeated rows fit across `values`, `offsets`, `validity`, and
/// row-indexed `ancestors`, together with the tightest buffer.
fn non_repeated_slot_room(
    values_size: usize,
    offsets_size: Option<usize>,
    validity_size: Option<usize>,
    ancestors: &[AncestorOutput<'_>],
    output_row_count: u32,
    output_slot_count: u32,
    plan: ChunkPlan,
) -> (u32, OutputBuffer) {
    let existing_rows = output_row_count as usize;
    let existing_slots = output_slot_count as usize;
    let max_extra = (u32::MAX as usize).saturating_sub(existing_rows.max(existing_slots));
    let mut best = leaf_slot_capacity(&LeafBuffers {
        layout: plan.values_layout(),
        values_size,
        offsets_size,
        validity_size,
        fixed_slots_used: existing_slots,
        total_slots_used: existing_slots,
    });
    if best.0 > max_extra as u32 {
        best.0 = max_extra as u32;
    }
    for (index, ancestor) in ancestors.iter().enumerate() {
        // Non-repeated steps write ancestor validity bits at `output_slot_count + slots_written`.
        let anc_existing = existing_slots.max(ancestor.state.slot_count as usize);
        let anc_cap = ancestor
            .buffer
            .len()
            .saturating_mul(8)
            .saturating_sub(anc_existing)
            .min(max_extra) as u32;
        if anc_cap < best.0 {
            best = (
                anc_cap,
                OutputBuffer::Ancestor {
                    index: u32::try_from(index).unwrap_or(u32::MAX),
                },
            );
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An output that fixed-width reads filled past an Arrow offset's reach cannot take
    /// byte arrays: an error, where the base offset used to be clamped.
    #[test]
    fn byte_array_values_past_an_offset_are_an_error() {
        let offset_max = u64::from(i32::MAX.cast_unsigned());
        assert!(matches!(
            reserve_byte_array_values(8, offset_max + 1, false),
            Err(ReadError::ValuesBeyondOffsets { values_size }) if values_size == offset_max + 1
        ));
        let (full_room, full_offset, _) = reserve_byte_array_values(8, offset_max, false).unwrap();
        assert_eq!(full_offset, offset_max);
        assert!(full_room.is_empty());
        assert_eq!(reserve_byte_array_values(8, 3, false), Ok((3..8, 3, false)));
        // 64-bit offsets allow values past `i32::MAX`.
        assert_eq!(
            reserve_byte_array_values(8, offset_max + 1, true),
            Ok((8..8, offset_max + 1, false))
        );
    }

    #[test]
    fn leaf_slot_room_caps_at_u32_max_minus_total_slots() {
        let remaining = 5_u32;
        let near_max = u32::MAX - remaining;

        // Fixed-width buffer with room for 64 more slots: capped to `u32::MAX - total_slots`.
        let mut fixed_values = vec![0_u8; 64];
        let mut row_count = 0_u32;
        let mut slot_count = near_max;
        let mut null_count = 0_u32;
        let mut values_size = 0_u64;
        let batch = BatchTarget {
            values: BatchValues::Fixed {
                values: &mut fixed_values,
                value_size: 1,
            },
            validity: None,
            ancestors: &mut [],
            leaf_nullable: false,
            mode: BatchMode::Repeated { rows_written: 0 },
            view_page_sink: None,
            row_count: &mut row_count,
            slot_count: &mut slot_count,
            null_count: &mut null_count,
            values_size: &mut values_size,
            slots_written: 0,
            null_count_written: 0,
        };
        assert_eq!(batch.leaf_slot_room().0, remaining);

        // Variable-width buffer: capped to `u32::MAX - total_slots` even when `values` has
        // unbounded slot room.
        let mut var_values = vec![0_u8; 64];
        let mut var_offsets = vec![0_u8; 64];
        slot_count = near_max;
        let batch_var = BatchTarget {
            values: BatchValues::Variable {
                values: &mut var_values,
                base_offset: 0,
                size_written: 0,
                offsets: &mut var_offsets,
                binary_layout: BinaryLayout::Offsets32,
                view_buffer_index: 0,
                capped_by_i32_max: false,
            },
            validity: None,
            ancestors: &mut [],
            leaf_nullable: false,
            mode: BatchMode::Repeated { rows_written: 0 },
            view_page_sink: None,
            row_count: &mut row_count,
            slot_count: &mut slot_count,
            null_count: &mut null_count,
            values_size: &mut values_size,
            slots_written: 0,
            null_count_written: 0,
        };
        // `var_offsets` is smaller than `near_max * 4`, so `offsets_cap` is 0; test with
        // `slots_written` advancing close to `u32::MAX` as well.
        assert_eq!(batch_var.leaf_slot_room(), (0, OutputBuffer::Offsets));

        // Bitmap buffer with plenty of room (2 bytes = 16 bits) when `slot_count = 0` and
        // `slots_written = 0` vs `slot_count = near_max` with `values` larger than `total_slots`.
        // Here verify `slots_written` is also subtracted from `u32::MAX - total_slots`.
        let mut fixed_values2 = vec![0_u8; 64];
        slot_count = near_max;
        let batch_mid = BatchTarget {
            values: BatchValues::Fixed {
                values: &mut fixed_values2,
                value_size: 1,
            },
            validity: None,
            ancestors: &mut [],
            leaf_nullable: false,
            mode: BatchMode::Repeated { rows_written: 0 },
            view_page_sink: None,
            row_count: &mut row_count,
            slot_count: &mut slot_count,
            null_count: &mut null_count,
            values_size: &mut values_size,
            slots_written: 2,
            null_count_written: 0,
        };
        assert_eq!(batch_mid.leaf_slot_room().0, remaining - 2);
    }

    #[test]
    fn non_repeated_reserve_checks_slot_count_on_cross_column_state_reuse() {
        use crate::read::column::chunk::{CompareOrder, TypeEncodings};
        use crate::read::column::layout::{StoredForm, ValuesDecode};

        let bool_plan = ChunkPlan {
            stored_form: StoredForm::Bits,
            values_decode: ValuesDecode::Bits,
            codes: None,
            type_encodings: TypeEncodings::None,
            compare_order: CompareOrder::Boolean,
            definition_level_max: 1,
            repetition_level_max: 0,
            leaf_slot_definition_level: 0,
            codec: None,
        };
        let mut values = [0_u8; 1];
        let mut validity = [0_u8; 2];
        let mut out_small = ColumnOutput::new(&mut values).with_validity(&mut validity);
        out_small.row_count = 1;
        out_small.slot_count = 16;
        // 16 existing slots + 1 requested = 17 bits -> needs 3 bytes, not 1.
        assert!(matches!(
            BatchTarget::reserve(&mut out_small, bool_plan, 1),
            Err(ReadError::OutputTooSmall {
                needed: 3,
                found: 1
            })
        ));
        // Even with enough values room, validity needs 3 bytes for slot 16.
        let mut values_ok = [0_u8; 3];
        let mut out_val = ColumnOutput::new(&mut values_ok).with_validity(&mut validity);
        out_val.row_count = 1;
        out_val.slot_count = 16;
        assert!(matches!(
            BatchTarget::reserve(&mut out_val, bool_plan, 1),
            Err(ReadError::ValidityTooSmall {
                needed: 3,
                found: 2
            })
        ));

        let var_plan = ChunkPlan {
            stored_form: StoredForm::ByteArray,
            values_decode: ValuesDecode::ByteArray {
                validate_utf8: false,
                layout: BinaryLayout::Offsets32,
            },
            type_encodings: TypeEncodings::DeltaByteArray,
            compare_order: CompareOrder::Boolean,
            definition_level_max: 0,
            ..bool_plan
        };
        let mut var_values = [0_u8; 8];
        let mut offsets = [0_u8; 12]; // enough for row_count=1..2, NOT slot_count=16..17
        let mut out_bytes = ColumnOutput::new(&mut var_values).with_offsets(&mut offsets);
        out_bytes.row_count = 1;
        out_bytes.slot_count = 16;
        assert!(matches!(
            BatchTarget::reserve(&mut out_bytes, var_plan, 1),
            Err(ReadError::OffsetsTooSmall {
                needed: 72,
                found: 12
            })
        ));
    }

    #[test]
    fn non_repeated_reserve_checks_ancestor_slot_count_on_cross_column_state_reuse() {
        use crate::read::column::chunk::{CompareOrder, TypeEncodings};
        use crate::read::column::layout::{StoredForm, ValuesDecode};

        let nested_bool_plan = ChunkPlan {
            stored_form: StoredForm::Bits,
            values_decode: ValuesDecode::Bits,
            codes: None,
            type_encodings: TypeEncodings::None,
            compare_order: CompareOrder::Boolean,
            definition_level_max: 2,
            repetition_level_max: 0,
            leaf_slot_definition_level: 1,
            codec: None,
        };

        // 1-byte ancestor validity buffer holds 8 bits: enough for `row_count = 1..2`, but
        // `slot_count = 16` writes at bit 16 and needs 3 bytes (17 bits).
        let mut values = [0_u8; 4];
        let mut validity = [0_u8; 4];
        let mut ancestor_buf = [0_u8; 1];
        let mut ancestors = [AncestorOutput::validity_at(1, &mut ancestor_buf)];
        let mut out = ColumnOutput::new(&mut values)
            .with_validity(&mut validity)
            .with_ancestors(&mut ancestors);
        out.row_count = 1;
        out.slot_count = 16;
        assert!(matches!(
            BatchTarget::reserve(&mut out, nested_bool_plan, 1),
            Err(ReadError::AncestorTooSmall {
                index: 0,
                needed: 3,
                found: 1,
            })
        ));

        // 2-byte ancestor buffer (16 bits) is still too small for slot 16 (`slots.end = 17`).
        let mut ancestor_buf_2 = [0_u8; 2];
        let mut ancestors_2 = [AncestorOutput::validity_at(1, &mut ancestor_buf_2)];
        let mut out_2 = ColumnOutput::new(&mut values)
            .with_validity(&mut validity)
            .with_ancestors(&mut ancestors_2);
        out_2.row_count = 1;
        out_2.slot_count = 16;
        assert!(matches!(
            BatchTarget::reserve(&mut out_2, nested_bool_plan, 1),
            Err(ReadError::AncestorTooSmall {
                index: 0,
                needed: 3,
                found: 2,
            })
        ));

        // 3-byte ancestor buffer (24 bits) succeeds and `step` targets bit_offset = 16 safely.
        let mut ancestor_buf_3 = [0_u8; 3];
        let mut ancestors_3 = [AncestorOutput::validity_at(1, &mut ancestor_buf_3)];
        let mut out_3 = ColumnOutput::new(&mut values)
            .with_validity(&mut validity)
            .with_ancestors(&mut ancestors_3);
        out_3.row_count = 1;
        out_3.slot_count = 16;
        let mut batch = BatchTarget::reserve(&mut out_3, nested_bool_plan, 1).unwrap();
        let mut step = batch.step(1, false);
        assert_eq!(step.values.bit_offset, 16);
        PageLevels::fill_all_valid(&mut step.levels, step.values.bit_offset, 1);
        assert_eq!(ancestor_buf_3[2], 1);
    }

    #[test]
    fn non_repeated_reserve_selected_checks_ancestor_slot_count_on_cross_column_state_reuse() {
        use crate::read::column::chunk::{CompareOrder, TypeEncodings};
        use crate::read::column::layout::{StoredForm, ValuesDecode};

        let nested_bool_plan = ChunkPlan {
            stored_form: StoredForm::Bits,
            values_decode: ValuesDecode::Bits,
            codes: None,
            type_encodings: TypeEncodings::None,
            compare_order: CompareOrder::Boolean,
            definition_level_max: 2,
            repetition_level_max: 0,
            leaf_slot_definition_level: 1,
            codec: None,
        };

        // 1-byte ancestor buffer cannot even hold the 16 existing slots -> `AncestorTooSmall`.
        let mut values = [0_u8; 8];
        let mut validity = [0_u8; 8];
        let mut small_buf = [0_u8; 1];
        let mut ancestors_small = [AncestorOutput::validity_at(1, &mut small_buf)];
        let mut out_small = ColumnOutput::new(&mut values)
            .with_validity(&mut validity)
            .with_ancestors(&mut ancestors_small);
        out_small.row_count = 1;
        out_small.slot_count = 16;
        assert!(matches!(
            BatchTarget::reserve_selected(&mut out_small, nested_bool_plan, 4),
            Err(ReadError::AncestorTooSmall {
                index: 0,
                needed: 2,
                found: 1,
            })
        ));

        // 2-byte ancestor buffer holds exactly 16 bits -> 0 room left at slot 16, reports
        // `OutputFull` for ancestor 0 with `needed` sized from bit 16 (`bitmap_size(26) - 2 = 2`).
        let mut exact_buf = [0_u8; 2];
        let mut ancestors_exact = [AncestorOutput::validity_at(1, &mut exact_buf)];
        let mut out_exact = ColumnOutput::new(&mut values)
            .with_validity(&mut validity)
            .with_ancestors(&mut ancestors_exact);
        out_exact.row_count = 1;
        out_exact.slot_count = 16;
        let batch_full =
            BatchTarget::reserve_selected(&mut out_exact, nested_bool_plan, 10).unwrap();
        assert_eq!(batch_full.slots_left(), 0);
        assert_eq!(
            batch_full.limiting_buffer(),
            OutputBuffer::Ancestor { index: 0 }
        );
        assert_eq!(
            batch_full.output_full_for(batch_full.limiting_buffer(), 10),
            Stopped::OutputFull {
                buffer: OutputBuffer::Ancestor { index: 0 },
                needed: 2,
            }
        );

        // 3-byte ancestor buffer (24 bits) leaves room for 8 rows starting at slot 16.
        let mut room_buf = [0_u8; 3];
        let mut ancestors_room = [AncestorOutput::validity_at(1, &mut room_buf)];
        let mut out_room = ColumnOutput::new(&mut values)
            .with_validity(&mut validity)
            .with_ancestors(&mut ancestors_room);
        out_room.row_count = 1;
        out_room.slot_count = 16;
        let batch_room =
            BatchTarget::reserve_selected(&mut out_room, nested_bool_plan, 10).unwrap();
        assert_eq!(batch_room.slots_left(), 8);
        assert_eq!(
            batch_room.limiting_buffer(),
            OutputBuffer::Ancestor { index: 0 }
        );
    }
}
