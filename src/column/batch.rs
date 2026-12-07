//! Caller output buffer validation, per-step slicing, and commit for one read call
//! ([`BatchTarget`]).

use std::ops::Range;

use super::chunk::{ChunkPlan, ValuesLayout};
use super::layout::{Step, ValuesTarget};
use super::levels::{LevelsTarget, PageLevels};
use super::output::{
    AncestorBuffer, AncestorOutput, ColumnOutput, OutputBuffer, Progress, Stopped,
};
use super::page::StepTarget;
use crate::errors::ReadError;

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
    /// the first at Arrow offset `base_offset`, and the call's ending offsets, four bytes
    /// a slot.
    Variable {
        values: &'a mut [u8],
        base_offset: u32,
        size_written: usize,
        offsets: &'a mut [u8],
    },
}

/// Validated caller buffers and running progress for one `read` or `read_dictionary` call.
pub(super) struct BatchTarget<'a, 'b> {
    values: BatchValues<'a>,
    /// Written by a nullable leaf's levels a step at a time, and by `commit` for a
    /// required leaf's.
    validity: Option<&'a mut [u8]>,
    ancestors: &'a mut [AncestorOutput<'b>],
    leaf_nullable: bool,
    repeated: bool,
    /// Whether variable-width `values` was capped by `i32::MAX` rather than buffer size.
    variable_capped_by_i32_max: bool,
    /// The output's counts, which `commit` adds the call's to. Until then `*slot_count`
    /// is the bit of the call's first leaf slot in leaf bitmaps.
    row_count: &'a mut u32,
    slot_count: &'a mut u32,
    null_count: &'a mut u32,
    values_size: &'a mut u64,
    row_count_reserved: u32,
    rows_written: u32,
    slots_written: u32,
    null_count_written: u32,
}

impl<'a, 'b> BatchTarget<'a, 'b> {
    /// Checks that `output` (including any attached ancestors) can take `row_count` more
    /// rows of what `plan` writes, initializes leading `0` offsets when appending to an
    /// empty batch, and reserves the batch target for stepping.
    pub(super) fn reserve(
        output: &'a mut ColumnOutput<'_, 'b>,
        plan: ChunkPlan,
        row_count: u32,
    ) -> Result<Self, ReadError> {
        if plan.repeated() {
            return Self::reserve_repeated(output, plan, row_count);
        }
        let ColumnOutput {
            values,
            offsets,
            validity,
            ancestors,
            row_count: output_row_count,
            slot_count: output_slot_count,
            null_count,
            values_size,
        } = output;
        let leaf_nullable = plan.leaf_nullable();
        if leaf_nullable && validity.is_none() {
            return Err(ReadError::ValidityMissing);
        }
        // The one place the `u32` row count is enforced: past it, the buffers' sizes below
        // are reported as they are rather than capped.
        let slots =
            u64::from(*output_row_count)..u64::from(*output_row_count) + u64::from(row_count);
        if slots.end > u64::from(u32::MAX) {
            return Err(ReadError::RowsBeyondLimit { rows: slots.end });
        }
        let mut variable_capped_by_i32_max = false;
        let values = match (plan.values_layout(), offsets.as_deref_mut()) {
            (ValuesLayout::Fixed { value_size }, _) => {
                let reserved = reserve_values_stride(values.len(), slots.clone(), value_size)?;
                BatchValues::Fixed {
                    values: &mut values[reserved],
                    value_size,
                }
            }
            (ValuesLayout::Bitmap, _) => {
                let size = reserve_values_bits(values.len(), slots.end)?;
                BatchValues::Bitmap {
                    values: &mut values[..size],
                }
            }
            (ValuesLayout::Variable, Some(offsets)) => {
                let offsets = reserve_offsets(offsets, slots.clone())?;
                let (room, base_offset, capped) =
                    reserve_byte_array_values(values.len(), *values_size)?;
                variable_capped_by_i32_max = capped;
                BatchValues::Variable {
                    values: &mut values[room],
                    base_offset,
                    size_written: 0,
                    offsets,
                }
            }
            (ValuesLayout::Variable, None) => return Err(ReadError::OffsetsMissing),
        };
        if let Some(validity) = validity.as_deref() {
            check_validity_len(validity, slots.end)?;
        }
        let needed_bitmap_size = bitmap_size(slots.end);
        for (index, ancestor) in ancestors.iter().enumerate() {
            let index = index as u64;
            if !is_ancestor_in_chunk(ancestor, plan) {
                return Err(ReadError::InvalidAncestor {
                    index,
                    depth: ancestor.depth,
                    threshold: ancestor.threshold,
                });
            }
            // Every buffer that passed is a validity bitmap indexed by rows: a chunk with
            // no repetition has no depth but 0, and no repeated field to give offsets.
            let found = ancestor.buffer.len() as u64;
            if needed_bitmap_size > found {
                return Err(ReadError::AncestorTooSmall {
                    index,
                    needed: needed_bitmap_size,
                    found,
                });
            }
        }
        Ok(Self {
            values,
            validity: validity.as_deref_mut(),
            ancestors: &mut **ancestors,
            leaf_nullable,
            repeated: false,
            variable_capped_by_i32_max,
            row_count: output_row_count,
            slot_count: output_slot_count,
            null_count,
            values_size,
            row_count_reserved: row_count,
            rows_written: 0,
            slots_written: 0,
            null_count_written: 0,
        })
    }

    /// Validates row-indexed buffers and prepares slot-indexed buffers for a repeated
    /// column read of up to `row_count` whole rows.
    fn reserve_repeated(
        output: &'a mut ColumnOutput<'_, 'b>,
        plan: ChunkPlan,
        row_count: u32,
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
        } = output;
        let leaf_nullable = plan.leaf_nullable();
        if leaf_nullable && validity.is_none() {
            return Err(ReadError::ValidityMissing);
        }
        let rows =
            u64::from(*output_row_count)..u64::from(*output_row_count) + u64::from(row_count);
        if rows.end > u64::from(u32::MAX) {
            return Err(ReadError::RowsBeyondLimit { rows: rows.end });
        }
        let mut variable_capped_by_i32_max = false;
        let values = match (plan.values_layout(), offsets.as_deref_mut()) {
            (ValuesLayout::Fixed { value_size }, _) => {
                let start = (*output_slot_count as usize)
                    .saturating_mul(value_size as usize)
                    .min(values.len());
                BatchValues::Fixed {
                    values: &mut values[start..],
                    value_size,
                }
            }
            (ValuesLayout::Bitmap, _) => BatchValues::Bitmap { values },
            (ValuesLayout::Variable, Some(offsets)) => {
                if *output_slot_count == 0 && offsets.len() >= 4 {
                    offsets[..4].copy_from_slice(&0_i32.to_le_bytes());
                }
                let (room, base_offset, capped) =
                    reserve_byte_array_values(values.len(), *values_size)?;
                variable_capped_by_i32_max = capped;
                let offsets_start = (*output_slot_count as usize)
                    .saturating_add(1)
                    .saturating_mul(4)
                    .min(offsets.len());
                BatchValues::Variable {
                    values: &mut values[room],
                    base_offset,
                    size_written: 0,
                    offsets: &mut offsets[offsets_start..],
                }
            }
            (ValuesLayout::Variable, None) => return Err(ReadError::OffsetsMissing),
        };
        for (index, ancestor) in ancestors.iter_mut().enumerate() {
            let index = index as u64;
            if !is_ancestor_in_chunk(ancestor, plan) {
                return Err(ReadError::InvalidAncestor {
                    index,
                    depth: ancestor.depth,
                    threshold: ancestor.threshold,
                });
            }
            if ancestor.is_row_indexed() {
                let needed = match ancestor.kind {
                    AncestorBuffer::Validity => bitmap_size(rows.end),
                    AncestorBuffer::Offsets => (rows.end + 1) * 4,
                };
                let found = ancestor.buffer.len() as u64;
                if needed > found {
                    return Err(ReadError::AncestorTooSmall {
                        index,
                        needed,
                        found,
                    });
                }
            }
            if ancestor.kind == AncestorBuffer::Offsets
                && ancestor.slot_count == 0
                && ancestor.buffer.len() >= 4
            {
                ancestor.buffer[..4].copy_from_slice(&0_i32.to_le_bytes());
            }
        }
        Ok(Self {
            values,
            validity: validity.as_deref_mut(),
            ancestors: &mut **ancestors,
            leaf_nullable,
            repeated: true,
            variable_capped_by_i32_max,
            row_count: output_row_count,
            slot_count: output_slot_count,
            null_count,
            values_size,
            row_count_reserved: row_count,
            rows_written: 0,
            slots_written: 0,
            null_count_written: 0,
        })
    }

    /// Reserved slots not yet filled in this call (for non-repeated columns, where slots
    /// equal rows).
    #[inline]
    pub(super) const fn slots_left(&self) -> u32 {
        self.row_count_reserved - self.slots_written
    }

    /// Whole rows still owed by this call (for repeated columns).
    #[inline]
    pub(super) const fn rows_left(&self) -> u32 {
        self.row_count_reserved - self.rows_written
    }

    /// Records `count` completed top-level rows in a repeated read.
    #[inline]
    pub(super) const fn add_rows(&mut self, count: u32) {
        self.rows_written += count;
    }

    /// Whether a variable-width `OutputFull` happened because 32-bit offsets hit
    /// `i32::MAX` rather than because the caller's slice ran out of space.
    #[inline]
    pub(super) const fn is_variable_at_offset_limit(&self) -> bool {
        self.variable_capped_by_i32_max
    }

    /// Checks that every slot-indexed offsets buffer (including the leaf's for variable
    /// strings) has at least 4 bytes for its trailing/leading `0` offset before stepping.
    pub(super) fn check_slot_offsets_room(&self, entries_left: u32) -> Option<Stopped> {
        for (index, ancestor) in self.ancestors.iter().enumerate() {
            if ancestor.kind == AncestorBuffer::Offsets
                && ancestor.buffer.len() / 4 <= ancestor.slot_count as usize
            {
                let index = u32::try_from(index).unwrap_or(u32::MAX);
                return Some(self.output_full_for(OutputBuffer::Ancestor { index }, entries_left));
            }
        }
        None
    }

    /// How many more leaf slots fit across `values`, leaf `offsets` (for strings), and
    /// leaf `validity`, together with which buffer is the tightest limit.
    pub(super) fn leaf_slot_room(&self) -> (u32, OutputBuffer) {
        let slots_written = self.slots_written as usize;
        let total_slots = *self.slot_count as usize + slots_written;
        let values_cap = match &self.values {
            BatchValues::Fixed { values, value_size } => (values.len() / *value_size as usize)
                .saturating_sub(slots_written)
                .min(u32::MAX as usize)
                as u32,
            BatchValues::Bitmap { values } => values
                .len()
                .saturating_mul(8)
                .saturating_sub(total_slots)
                .min(u32::MAX as usize) as u32,
            BatchValues::Variable { .. } => u32::MAX,
        };
        let mut best = (values_cap, OutputBuffer::Values);
        if let BatchValues::Variable { offsets, .. } = &self.values {
            let offsets_cap = (offsets.len() / 4)
                .saturating_sub(slots_written)
                .min(u32::MAX as usize) as u32;
            if offsets_cap < best.0 {
                best = (offsets_cap, OutputBuffer::Offsets);
            }
        }
        if let Some(validity) = self.validity.as_deref() {
            let validity_cap = validity
                .len()
                .saturating_mul(8)
                .saturating_sub(total_slots)
                .min(u32::MAX as usize) as u32;
            if validity_cap < best.0 {
                best = (validity_cap, OutputBuffer::Validity);
            }
        }
        best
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
                let extra = match &self.values {
                    BatchValues::Variable { offsets, .. } => {
                        let tail_needed = (u64::from(self.slots_written) + entries) * 4;
                        let leading = if *self.slot_count == 0
                            && self.slots_written == 0
                            && offsets.is_empty()
                        {
                            4
                        } else {
                            0
                        };
                        tail_needed
                            .saturating_sub(offsets.len() as u64)
                            .saturating_add(leading)
                    }
                    _ => entries * 4,
                };
                extra.max(4)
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
                    let slots = u64::from(ancestor.slot_count);
                    match ancestor.kind {
                        AncestorBuffer::Validity => {
                            bitmap_size(slots + entries).saturating_sub(found).max(1)
                        }
                        AncestorBuffer::Offsets => {
                            ((slots + entries + 1) * 4).saturating_sub(found).max(4)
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

    /// Slices the levels and values targets for the next `slot_count` (`<= slots_left`)
    /// slots of a non-repeated call.
    #[inline]
    pub(super) fn step(&mut self, slot_count: u32) -> StepTarget<'_, 'b> {
        debug_assert!(!self.repeated);
        debug_assert!(slot_count <= self.slots_left());
        let slots_written = self.slots_written as usize;
        let (values, offsets, base_offset) = match &mut self.values {
            BatchValues::Fixed { values, value_size } => {
                let start = slots_written * *value_size as usize;
                let end = start + slot_count as usize * *value_size as usize;
                (&mut values[start..end], &mut [][..], 0)
            }
            BatchValues::Bitmap { values } => (&mut **values, &mut [][..], 0),
            BatchValues::Variable {
                values,
                base_offset,
                size_written,
                offsets,
            } => {
                let start = slots_written * 4;
                // At most `i32::MAX` past `base_offset`: `reserve` capped the room there.
                let offset = *base_offset + *size_written as u32;
                (
                    &mut values[*size_written..],
                    &mut offsets[start..start + slot_count as usize * 4],
                    offset,
                )
            }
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
                slot_count,
            },
        }
    }

    /// Slices the levels and values targets for a repeated step with up to
    /// `leaf_slot_room` leaf slots available.
    #[inline]
    pub(super) fn repeated_step(&mut self, leaf_slot_room: u32) -> StepTarget<'_, 'b> {
        debug_assert!(self.repeated);
        let slots_written = self.slots_written as usize;
        let (values, offsets, base_offset) = match &mut self.values {
            BatchValues::Fixed { values, value_size } => {
                let start = slots_written * *value_size as usize;
                let end = start + leaf_slot_room as usize * *value_size as usize;
                (&mut values[start..end], &mut [][..], 0)
            }
            BatchValues::Bitmap { values } => (&mut **values, &mut [][..], 0),
            BatchValues::Variable {
                values,
                base_offset,
                size_written,
                offsets,
            } => {
                let start = (slots_written * 4).min(offsets.len());
                let end = (start + leaf_slot_room as usize * 4).min(offsets.len());
                let offset = *base_offset + *size_written as u32;
                (
                    &mut values[*size_written..],
                    &mut offsets[start..end],
                    offset,
                )
            }
        };
        StepTarget {
            levels: LevelsTarget {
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
                slot_count: leaf_slot_room,
            },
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
    /// (filling an optional validity bitmap for a required leaf once through `levels.rs`),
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
        // through `levels.rs`, not page by page.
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
        let rows_completed = if self.repeated {
            self.rows_written
        } else {
            // Every slot of a column without repetition is a row, at every depth.
            for ancestor in self.ancestors {
                ancestor.slot_count += self.slots_written;
            }
            self.slots_written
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
) -> Result<(Range<usize>, u32, bool), ReadError> {
    let offset_max = i32::MAX.cast_unsigned();
    if values_size > u64::from(offset_max) {
        return Err(ReadError::ValuesBeyondOffsets { values_size });
    }
    // At most `i32::MAX`, just checked.
    let base_offset = values_size as u32;
    let start = (base_offset as usize).min(values_len);
    let max_room = (offset_max - base_offset) as usize;
    let available = values_len - start;
    let capped = available > max_room;
    let room = max_room.min(available);
    Ok((start..start + room, base_offset, capped))
}

/// Validates that `offsets` holds an ending offset for every slot through `slots` (from
/// the output's first) after the leading one, initializes that leading `0` when `slots`
/// start the output, and returns the ending offsets of `slots`.
fn reserve_offsets(offsets: &mut [u8], slots: Range<u64>) -> Result<&mut [u8], ReadError> {
    let needed = (slots.end + 1) * 4;
    let found = offsets.len() as u64;
    if needed > found {
        return Err(ReadError::OffsetsTooSmall { needed, found });
    }
    if slots.start == 0 {
        offsets[..4].copy_from_slice(&0_i32.to_le_bytes());
    }
    // At most `offsets.len()`, just checked.
    Ok(&mut offsets[(slots.start as usize + 1) * 4..needed as usize])
}

/// Whether `ancestor`'s levels are within those of the chunk `plan` reads: a depth the
/// chunk has (offsets one of its repeated depths, `1..=R`), and a threshold among its
/// definition levels (`1..=definition_level_max`).
const fn is_ancestor_in_chunk(ancestor: &AncestorOutput<'_>, plan: ChunkPlan) -> bool {
    if ancestor.threshold == 0 {
        return false;
    }
    if ancestor.threshold > plan.definition_level_max {
        return false;
    }
    if ancestor.depth > plan.repetition_level_max {
        return false;
    }
    if ancestor.slot_definition_level > ancestor.threshold {
        return false;
    }
    match ancestor.kind {
        AncestorBuffer::Validity => true,
        AncestorBuffer::Offsets => ancestor.depth > 0,
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// An output that fixed-width reads filled past an Arrow offset's reach cannot take
    /// byte arrays: an error, where the base offset used to be clamped.
    #[test]
    fn byte_array_values_past_an_offset_are_an_error() {
        let offset_max = u64::from(i32::MAX.cast_unsigned());
        assert!(matches!(
            reserve_byte_array_values(8, offset_max + 1),
            Err(ReadError::ValuesBeyondOffsets { values_size }) if values_size == offset_max + 1
        ));
        let (full_room, full_offset, _) = reserve_byte_array_values(8, offset_max).unwrap();
        assert_eq!(full_offset, i32::MAX.cast_unsigned());
        assert!(full_room.is_empty());
        assert_eq!(reserve_byte_array_values(8, 3), Ok((3..8, 3, false)));
    }
}
