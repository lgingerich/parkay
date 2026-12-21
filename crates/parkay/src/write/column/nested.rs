//! Nested (Dremel level-driven) column-batch ingest loops for [`ColumnWriter`].

use crate::encoding::plain::encode_plain_byte_array;
use crate::errors::WriteError;
use crate::page::Compressors;
use crate::types::PhysicalType;

use super::super::dictionary::{DictInsertOutcome, DictionaryTable};
use super::super::input::{
    ColumnInput, DecimalInputWidth, DictionaryKeyWidth, DictionaryValuesInput, NarrowIntInput,
    ValuesInput, byte_array32_slot, byte_array64_slot, byte_view_slot, check_utf8,
    decimal_slot_to_be, validate_values_layout,
};
use super::{ColumnWriter, DictState, insert_bloom_raw};

/// One record-aligned nested chunk slice returned by [`find_nested_chunk`].
#[derive(Clone, Copy)]
struct NestedChunk {
    end: usize,
    rows: usize,
    slots: usize,
    non_null: usize,
}

impl ColumnWriter {
    #[expect(
        clippy::too_many_lines,
        reason = "chunked nested batch dispatcher across all ValuesInput variants"
    )]
    pub(super) fn write_nested_batch(
        &mut self,
        input: ColumnInput<'_>,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        if input.validity().is_some() {
            return Err(WriteError::UnexpectedValidity);
        }
        let Some(defs) = input.definition_levels() else {
            return Err(WriteError::MissingLevels {
                level_kind: "definition",
            });
        };
        let reps = input.repetition_levels();
        let row_count = input.row_count() as usize;
        let (slot_count, non_null_count) = self.level_geom.validate_batch(defs, reps, row_count)?;

        if matches!(input.values(), ValuesInput::AllNull) {
            if non_null_count > 0 {
                return Err(WriteError::InputLengthMismatch {
                    expected: slot_count,
                    found: 0,
                });
            }
        } else {
            validate_values_layout(
                input.values(),
                self.physical_type,
                self.type_length,
                slot_count,
            )?;
        }
        if defs.is_empty() {
            return Ok(());
        }

        if let ValuesInput::Dictionary { .. } = input.values() {
            return self.write_nested_dictionary_batch(input, defs, reps, slot_count, compressors);
        }

        let def_max = self.def_level_max;
        let leaf_slot_def_min = self.level_geom.leaf_slot_def_min;
        let mut entry_idx = 0_usize;
        let mut slot_idx = 0_usize;
        let mut dec_scratch = [0_u8; 32];

        while entry_idx < defs.len() {
            if self.page_value_count > 0 {
                if self.dict_state == DictState::SoftCapped {
                    self.flush_open_page(compressors)?;
                    self.activate_bloom_from_dict();
                    self.deactivate_dictionary();
                } else if self.should_flush_page() {
                    self.flush_open_page(compressors)?;
                }
            }

            let row_budget = self.rows_until_page_limit();
            let value_budget = (i32::MAX as u32 - self.page_value_count) as usize;
            if value_budget == 0 {
                return Err(WriteError::PageTooLarge {
                    size: u64::from(self.page_value_count) + 1,
                    limit: i32::MAX as u64,
                });
            }
            let fixed_non_null_budget = match input.values() {
                ValuesInput::Fixed { value_size, .. } if !self.dict_state.is_active() => {
                    let bytes_left = (self.options.data_page_size_target as usize)
                        .saturating_sub(self.page_plain_bytes.len());
                    Some((bytes_left / (value_size as usize).max(1)).max(1))
                }
                _ => None,
            };

            let chunk = find_nested_chunk(
                defs,
                reps,
                entry_idx,
                def_max,
                leaf_slot_def_min,
                row_budget,
                value_budget,
                fixed_non_null_budget,
            )?;
            let c_defs = &defs[entry_idx..chunk.end];
            let c_reps = reps.map(|rs| &rs[entry_idx..chunk.end]);

            let accepted = match input.values() {
                ValuesInput::AllNull => {
                    self.commit_nested_levels(c_reps, c_defs, chunk.rows, 0);
                    chunk
                }
                ValuesInput::Bitmap(bits) => {
                    let mut saw_false = false;
                    let mut saw_true = false;
                    let mut cur_slot = slot_idx;
                    for &d in c_defs {
                        if d == def_max {
                            let val = bits.is_set(cur_slot);
                            self.page_bool_encoder.push_bit(val);
                            saw_true |= val;
                            saw_false |= !val;
                            cur_slot += 1;
                        } else if d >= leaf_slot_def_min {
                            cur_slot += 1;
                        }
                    }
                    self.stats
                        .update_bool_summary(chunk.non_null as u64, saw_false, saw_true);
                    self.commit_nested_levels(c_reps, c_defs, chunk.rows, chunk.non_null);
                    chunk
                }
                ValuesInput::Fixed { values, value_size } => self.write_nested_fixed_chunk(
                    values,
                    value_size as usize,
                    c_defs,
                    c_reps,
                    slot_idx,
                    chunk,
                    compressors,
                )?,
                ValuesInput::ByteView { views, buffers } => self.write_nested_bytes_chunk(
                    c_defs,
                    c_reps,
                    slot_idx,
                    chunk,
                    |s| byte_view_slot(views, buffers, s),
                    compressors,
                )?,
                ValuesInput::ByteArray32 { values, offsets } => self.write_nested_bytes_chunk(
                    c_defs,
                    c_reps,
                    slot_idx,
                    chunk,
                    |s| byte_array32_slot(values, offsets, s),
                    compressors,
                )?,
                ValuesInput::ByteArray64 { values, offsets } => self.write_nested_bytes_chunk(
                    c_defs,
                    c_reps,
                    slot_idx,
                    chunk,
                    |s| byte_array64_slot(values, offsets, s),
                    compressors,
                )?,
                ValuesInput::NarrowInt { values, width } => self.write_nested_narrow_int_chunk(
                    values,
                    width,
                    c_defs,
                    c_reps,
                    slot_idx,
                    chunk,
                    compressors,
                )?,
                ValuesInput::Decimal {
                    values,
                    input_width,
                } => self.write_nested_decimal_chunk(
                    values,
                    input_width,
                    c_defs,
                    c_reps,
                    slot_idx,
                    chunk,
                    &mut dec_scratch,
                    compressors,
                )?,
                ValuesInput::Dictionary { .. } => unreachable!("handled above"),
            };

            entry_idx = accepted.end;
            slot_idx += accepted.slots;
        }
        debug_assert_eq!(slot_idx, slot_count);
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal chunked nested narrow-int writer"
    )]
    fn write_nested_narrow_int_chunk(
        &mut self,
        values: &[u8],
        width: NarrowIntInput,
        c_defs: &[u8],
        c_reps: Option<&[u8]>,
        slot_start: usize,
        chunk: NestedChunk,
        compressors: &mut Compressors,
    ) -> Result<NestedChunk, WriteError> {
        let def_max = self.def_level_max;
        let leaf_slot_def_min = self.level_geom.leaf_slot_def_min;
        let mut cur_slot = slot_start;
        let mut accepted_end = c_defs.len();
        let mut accepted_rows = 0_usize;
        let mut accepted_non_null = 0_usize;
        for (local_idx, &d) in c_defs.iter().enumerate() {
            let rep = c_reps.map_or(0, |rs| rs[local_idx]);
            if rep == 0 && local_idx > 0 && self.dict_state == DictState::SoftCapped {
                accepted_end = local_idx;
                break;
            }
            if rep == 0 {
                accepted_rows += 1;
            }
            if d == def_max {
                let raw = width.read_i32(values, cur_slot).to_le_bytes();
                if !self.push_nested_fixed_value(&raw, rep > 0, local_idx, compressors)? {
                    accepted_end = local_idx;
                    accepted_rows -= usize::from(rep == 0);
                    break;
                }
                accepted_non_null += 1;
                cur_slot += 1;
            } else if d >= leaf_slot_def_min {
                cur_slot += 1;
            }
        }
        self.commit_nested_levels(
            c_reps.map(|rs| &rs[..accepted_end]),
            &c_defs[..accepted_end],
            accepted_rows,
            accepted_non_null,
        );
        Ok(NestedChunk {
            end: (chunk.end - c_defs.len()) + accepted_end,
            rows: accepted_rows,
            slots: cur_slot - slot_start,
            non_null: accepted_non_null,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal chunked nested decimal writer"
    )]
    fn write_nested_decimal_chunk(
        &mut self,
        values: &[u8],
        input_width: DecimalInputWidth,
        c_defs: &[u8],
        c_reps: Option<&[u8]>,
        slot_start: usize,
        chunk: NestedChunk,
        dec_scratch: &mut [u8; 32],
        compressors: &mut Compressors,
    ) -> Result<NestedChunk, WriteError> {
        let def_max = self.def_level_max;
        let leaf_slot_def_min = self.level_geom.leaf_slot_def_min;
        let mut cur_slot = slot_start;
        let mut accepted_end = c_defs.len();
        let mut accepted_rows = 0_usize;
        let mut accepted_non_null = 0_usize;
        for (local_idx, &d) in c_defs.iter().enumerate() {
            let rep = c_reps.map_or(0, |rs| rs[local_idx]);
            if rep == 0 && local_idx > 0 && self.dict_state == DictState::SoftCapped {
                accepted_end = local_idx;
                break;
            }
            if rep == 0 {
                accepted_rows += 1;
            }
            if d == def_max {
                let ok = match (input_width, self.physical_type) {
                    (DecimalInputWidth::Decimal32, PhysicalType::Int32) => {
                        let raw = &values[cur_slot * 4..(cur_slot + 1) * 4];
                        self.push_nested_fixed_value(raw, rep > 0, local_idx, compressors)?
                    }
                    (DecimalInputWidth::Decimal64, PhysicalType::Int64) => {
                        let raw = &values[cur_slot * 8..(cur_slot + 1) * 8];
                        self.push_nested_fixed_value(raw, rep > 0, local_idx, compressors)?
                    }
                    _ => {
                        let bytes = decimal_slot_to_be(
                            values,
                            input_width,
                            self.physical_type,
                            self.type_length,
                            cur_slot,
                            dec_scratch,
                        )?;
                        if self.physical_type == PhysicalType::ByteArray {
                            self.push_nested_bytes_value(bytes, rep > 0, local_idx, compressors)?
                        } else {
                            self.push_nested_fixed_value(bytes, rep > 0, local_idx, compressors)?
                        }
                    }
                };
                if !ok {
                    accepted_end = local_idx;
                    accepted_rows -= usize::from(rep == 0);
                    break;
                }
                accepted_non_null += 1;
                cur_slot += 1;
            } else if d >= leaf_slot_def_min {
                cur_slot += 1;
            }
        }
        self.commit_nested_levels(
            c_reps.map(|rs| &rs[..accepted_end]),
            &c_defs[..accepted_end],
            accepted_rows,
            accepted_non_null,
        );
        Ok(NestedChunk {
            end: (chunk.end - c_defs.len()) + accepted_end,
            rows: accepted_rows,
            slots: cur_slot - slot_start,
            non_null: accepted_non_null,
        })
    }

    #[inline]
    fn commit_nested_levels(
        &mut self,
        reps: Option<&[u8]>,
        defs: &[u8],
        rows: usize,
        non_null: usize,
    ) {
        if self.rep_level_max > 0
            && let Some(rs) = reps
        {
            self.rep_level_encoder.push_slice_u8(rs);
        }
        if self.def_level_max > 0 {
            self.def_level_encoder.push_slice_u8(defs);
        }
        self.histograms.record_slice(reps, defs);
        self.page_value_count += defs.len() as u32;
        self.page_null_count += (defs.len() - non_null) as u32;
        self.page_row_count += rows as u32;
    }

    /// Pushes one fixed-width value inside a chunked nested batch without touching level
    /// encoders (committed in bulk at chunk end). Returns `false` if a dictionary cap hit at
    /// `rep == 0` requires splitting the chunk before `local_idx`.
    fn push_nested_fixed_value(
        &mut self,
        raw: &[u8],
        mid_record: bool,
        local_idx: usize,
        compressors: &mut Compressors,
    ) -> Result<bool, WriteError> {
        if self.dict_state.is_active()
            && let Some(dict) = self.dict.as_mut()
        {
            let allow_overflow = mid_record && self.dict_pages_flushed > 0;
            let outcome = match raw.len() {
                4 => dict.insert_u32_with_overflow(
                    u32::from_le_bytes(raw.try_into().unwrap_or([0; 4])),
                    allow_overflow,
                ),
                8 => dict.insert_u64_with_overflow(
                    u64::from_le_bytes(raw.try_into().unwrap_or([0; 8])),
                    allow_overflow,
                ),
                _ => dict.insert_bytes_with_overflow(raw, allow_overflow),
            };
            match outcome {
                DictInsertOutcome::Id(id) => {
                    if allow_overflow && dict.is_at_or_above_soft_cap() {
                        self.dict_state = DictState::SoftCapped;
                    }
                    self.page_dict_ids.push(id);
                    if self.dict_pages_flushed == 0
                        && self
                            .dict
                            .as_ref()
                            .is_some_and(DictionaryTable::should_abandon_checkpoint1)
                    {
                        self.abandon_dictionary_on_page_zero();
                    }
                    return Ok(true);
                }
                DictInsertOutcome::LimitReached => {
                    if self.dict_pages_flushed == 0 {
                        self.abandon_dictionary_on_page_zero();
                    } else if local_idx > 0 {
                        self.dict_state = DictState::SoftCapped;
                        return Ok(false);
                    } else {
                        self.handle_dictionary_limit_reached(compressors)?;
                    }
                }
            }
        }
        self.page_plain_bytes.extend_from_slice(raw);
        self.record_plain_stats_and_bloom(raw);
        Ok(true)
    }

    /// Pushes one byte-array value inside a chunked nested batch without touching level
    /// encoders. Returns `false` if a dictionary cap hit at `rep == 0` requires splitting.
    fn push_nested_bytes_value(
        &mut self,
        bytes: &[u8],
        mid_record: bool,
        local_idx: usize,
        compressors: &mut Compressors,
    ) -> Result<bool, WriteError> {
        if self.dict_state.is_active()
            && let Some(dict) = self.dict.as_mut()
        {
            let allow_overflow = mid_record && self.dict_pages_flushed > 0;
            match dict.insert_bytes_with_overflow(bytes, allow_overflow) {
                DictInsertOutcome::Id(id) => {
                    if allow_overflow && dict.is_at_or_above_soft_cap() {
                        self.dict_state = DictState::SoftCapped;
                    }
                    self.page_dict_ids.push(id);
                    self.page_byte_array_bytes += bytes.len() as u64;
                    if self.dict_pages_flushed == 0
                        && self
                            .dict
                            .as_ref()
                            .is_some_and(DictionaryTable::should_abandon_checkpoint1)
                    {
                        self.abandon_dictionary_on_page_zero();
                    }
                    return Ok(true);
                }
                DictInsertOutcome::LimitReached => {
                    if self.dict_pages_flushed == 0 {
                        self.abandon_dictionary_on_page_zero();
                    } else if local_idx > 0 {
                        self.dict_state = DictState::SoftCapped;
                        return Ok(false);
                    } else {
                        self.handle_dictionary_limit_reached(compressors)?;
                    }
                }
            }
        }
        encode_plain_byte_array(&mut self.page_plain_bytes, bytes);
        self.page_byte_array_bytes += bytes.len() as u64;
        self.record_plain_stats_and_bloom(bytes);
        Ok(true)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal chunked nested fixed-width writer"
    )]
    fn write_nested_fixed_chunk(
        &mut self,
        values: &[u8],
        sz: usize,
        c_defs: &[u8],
        c_reps: Option<&[u8]>,
        slot_start: usize,
        chunk: NestedChunk,
        compressors: &mut Compressors,
    ) -> Result<NestedChunk, WriteError> {
        let def_max = self.def_level_max;
        let leaf_slot_def_min = self.level_geom.leaf_slot_def_min;

        if !self.dict_state.is_active() {
            self.write_nested_fixed_plain_slice(
                values,
                sz,
                c_defs,
                slot_start,
                chunk.slots,
                chunk.non_null,
            );
            self.commit_nested_levels(c_reps, c_defs, chunk.rows, chunk.non_null);
            return Ok(chunk);
        }

        let mut cur_slot = slot_start;
        let mut accepted_end = c_defs.len();
        let mut accepted_rows = 0_usize;
        let mut accepted_non_null = 0_usize;
        for (local_idx, &d) in c_defs.iter().enumerate() {
            let rep = c_reps.map_or(0, |rs| rs[local_idx]);
            if rep == 0 && local_idx > 0 && self.dict_state == DictState::SoftCapped {
                accepted_end = local_idx;
                break;
            }
            if rep == 0 {
                accepted_rows += 1;
            }
            if d == def_max {
                let raw = &values[cur_slot * sz..(cur_slot + 1) * sz];
                if !self.push_nested_fixed_value(raw, rep > 0, local_idx, compressors)? {
                    accepted_end = local_idx;
                    accepted_rows -= usize::from(rep == 0);
                    break;
                }
                accepted_non_null += 1;
                cur_slot += 1;
                // If page-0 dictionary abandonment just triggered, finish the rest of the chunk
                // on the bulk PLAIN + SIMD stats path immediately.
                if !self.dict_state.is_active() && local_idx + 1 < c_defs.len() {
                    let rem_defs = &c_defs[local_idx + 1..];
                    let rem_slots = chunk.slots - (cur_slot - slot_start);
                    let rem_non_null = chunk.non_null - accepted_non_null;
                    self.write_nested_fixed_plain_slice(
                        values,
                        sz,
                        rem_defs,
                        cur_slot,
                        rem_slots,
                        rem_non_null,
                    );
                    self.commit_nested_levels(c_reps, c_defs, chunk.rows, chunk.non_null);
                    return Ok(chunk);
                }
            } else if d >= leaf_slot_def_min {
                cur_slot += 1;
            }
        }
        self.commit_nested_levels(
            c_reps.map(|rs| &rs[..accepted_end]),
            &c_defs[..accepted_end],
            accepted_rows,
            accepted_non_null,
        );
        Ok(NestedChunk {
            end: (chunk.end - c_defs.len()) + accepted_end,
            rows: accepted_rows,
            slots: cur_slot - slot_start,
            non_null: accepted_non_null,
        })
    }

    fn write_nested_fixed_plain_slice(
        &mut self,
        values: &[u8],
        sz: usize,
        defs: &[u8],
        slot_start: usize,
        slot_count: usize,
        non_null_count: usize,
    ) {
        if non_null_count == 0 {
            return;
        }
        let plain_start = self.page_plain_bytes.len();
        if non_null_count == slot_count {
            let slice = &values[slot_start * sz..(slot_start + slot_count) * sz];
            self.page_plain_bytes.extend_from_slice(slice);
        } else {
            let def_max = self.def_level_max;
            let leaf_slot_def_min = self.level_geom.leaf_slot_def_min;
            self.page_plain_bytes.reserve(non_null_count * sz);
            let mut cur_slot = slot_start;
            for &d in defs {
                if d == def_max {
                    self.page_plain_bytes
                        .extend_from_slice(&values[cur_slot * sz..(cur_slot + 1) * sz]);
                    cur_slot += 1;
                } else if d >= leaf_slot_def_min {
                    cur_slot += 1;
                }
            }
        }
        let written = &self.page_plain_bytes[plain_start..];
        self.stats.update_fixed_slice(written, sz);
        if let Some(bloom) = self.bloom.as_mut()
            && !bloom.is_deferred()
        {
            for raw in written.chunks_exact(sz) {
                insert_bloom_raw(bloom, self.physical_type, self.logical_type, raw);
            }
        }
    }

    fn write_nested_bytes_chunk<'a>(
        &mut self,
        c_defs: &[u8],
        c_reps: Option<&[u8]>,
        slot_start: usize,
        chunk: NestedChunk,
        mut read_slot: impl FnMut(usize) -> Result<&'a [u8], WriteError>,
        compressors: &mut Compressors,
    ) -> Result<NestedChunk, WriteError> {
        let def_max = self.def_level_max;
        let leaf_slot_def_min = self.level_geom.leaf_slot_def_min;
        let validate_utf8 = self.validate_utf8;
        let mut cur_slot = slot_start;
        let mut accepted_end = c_defs.len();
        let mut accepted_rows = 0_usize;
        let mut accepted_non_null = 0_usize;

        for (local_idx, &d) in c_defs.iter().enumerate() {
            let rep = c_reps.map_or(0, |rs| rs[local_idx]);
            if rep == 0 && local_idx > 0 && self.dict_state == DictState::SoftCapped {
                accepted_end = local_idx;
                break;
            }
            if rep == 0 {
                accepted_rows += 1;
            }
            if d == def_max {
                let bytes = read_slot(cur_slot)?;
                check_utf8(bytes, cur_slot, validate_utf8)?;
                if !self.push_nested_bytes_value(bytes, rep > 0, local_idx, compressors)? {
                    accepted_end = local_idx;
                    accepted_rows -= usize::from(rep == 0);
                    break;
                }
                accepted_non_null += 1;
                cur_slot += 1;
            } else if d >= leaf_slot_def_min {
                cur_slot += 1;
            }
        }

        self.commit_nested_levels(
            c_reps.map(|rs| &rs[..accepted_end]),
            &c_defs[..accepted_end],
            accepted_rows,
            accepted_non_null,
        );
        Ok(NestedChunk {
            end: (chunk.end - c_defs.len()) + accepted_end,
            rows: accepted_rows,
            slots: cur_slot - slot_start,
            non_null: accepted_non_null,
        })
    }

    fn write_nested_dictionary_batch(
        &mut self,
        input: ColumnInput<'_>,
        defs: &[u8],
        reps: Option<&[u8]>,
        slot_count: usize,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        let ValuesInput::Dictionary {
            keys,
            key_width,
            dictionary,
        } = input.values()
        else {
            unreachable!("caller dispatches only Dictionary input");
        };
        self.prepare_dict_remap(dictionary);

        let mut slot_idx = 0_usize;
        let mut dec_scratch = [0_u8; 32];
        for (entry_idx, &def) in defs.iter().enumerate() {
            let rep = reps.map_or(0, |rs| rs[entry_idx]);

            if rep == 0 && self.page_value_count > 0 {
                if self.dict_state == DictState::SoftCapped {
                    self.flush_open_page(compressors)?;
                    self.activate_bloom_from_dict();
                    self.deactivate_dictionary();
                } else if self.should_flush_page() {
                    self.flush_open_page(compressors)?;
                }
            }

            if self.page_value_count >= i32::MAX as u32 {
                return Err(WriteError::PageTooLarge {
                    size: u64::from(self.page_value_count) + 1,
                    limit: i32::MAX as u64,
                });
            }
            if def == self.def_level_max {
                self.push_nested_dictionary_slot(
                    keys,
                    key_width,
                    dictionary,
                    slot_idx,
                    rep,
                    &mut dec_scratch,
                    compressors,
                )?;
                slot_idx += 1;
            } else {
                self.push_nested_null(rep, def);
                if def >= self.level_geom.leaf_slot_def_min {
                    slot_idx += 1;
                }
            }
        }
        debug_assert_eq!(slot_idx, slot_count);
        Ok(())
    }

    #[inline]
    fn push_nested_null(&mut self, rep: u8, def: u8) {
        if self.rep_level_max > 0 {
            self.rep_level_encoder.push(u32::from(rep));
        }
        if self.def_level_max > 0 {
            self.def_level_encoder.push(u32::from(def));
        }
        self.histograms.record(rep, def);
        self.page_value_count += 1;
        self.page_null_count += 1;
        if rep == 0 {
            self.page_row_count += 1;
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal nested dictionary slot dispatcher"
    )]
    fn push_nested_dictionary_slot(
        &mut self,
        keys: &[u8],
        key_width: DictionaryKeyWidth,
        dictionary: DictionaryValuesInput<'_>,
        slot: usize,
        rep: u8,
        dec_scratch: &mut [u8; 32],
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        let key = key_width.read_validated_key(keys, slot, dictionary.len())?;
        if !dictionary.validity().is_valid(key as usize) {
            if !self.level_geom.leaf_is_optional {
                return Err(WriteError::UnexpectedValidity);
            }
            self.push_nested_null(rep, self.def_level_max - 1);
            return Ok(());
        }
        let mid_record = rep > 0;
        if self.dict_state.is_active() {
            let cached = self.dict_remap[key as usize];
            if cached != u32::MAX {
                self.record_nested_present_levels(rep);
                self.page_dict_ids.push(cached);
                if self.physical_type == PhysicalType::ByteArray
                    && let Some(dict) = self.dict.as_ref()
                {
                    self.page_byte_array_bytes += dict.entry_byte_len(cached) as u64;
                }
                return Ok(());
            }
        }
        let dict_slot = key as usize;
        match *dictionary.values() {
            ValuesInput::Bitmap(bits) => {
                let val = bits.is_set(dict_slot);
                self.record_nested_present_levels(rep);
                self.page_bool_encoder.push_bit(val);
                self.stats.update_bool(val);
            }
            ValuesInput::Fixed { values, value_size } => {
                let sz = value_size as usize;
                let raw = &values[dict_slot * sz..(dict_slot + 1) * sz];
                self.push_nested_fixed(raw, rep, mid_record, false, compressors)?;
            }
            ValuesInput::NarrowInt { values, width } => {
                let raw = width.read_i32(values, dict_slot).to_le_bytes();
                self.push_nested_fixed(&raw, rep, mid_record, false, compressors)?;
            }
            ValuesInput::Decimal {
                values,
                input_width,
            } => {
                self.push_nested_decimal(
                    values,
                    input_width,
                    dict_slot,
                    rep,
                    mid_record,
                    false,
                    dec_scratch,
                    compressors,
                )?;
            }
            ValuesInput::ByteArray32 { values, offsets } => {
                let bytes = byte_array32_slot(values, offsets, dict_slot)?;
                check_utf8(bytes, dict_slot, self.validate_utf8)?;
                self.push_nested_byte_array(bytes, rep, mid_record, false, compressors)?;
            }
            ValuesInput::ByteArray64 { values, offsets } => {
                let bytes = byte_array64_slot(values, offsets, dict_slot)?;
                check_utf8(bytes, dict_slot, self.validate_utf8)?;
                self.push_nested_byte_array(bytes, rep, mid_record, false, compressors)?;
            }
            ValuesInput::ByteView { views, buffers } => {
                let bytes = byte_view_slot(views, buffers, dict_slot)?;
                check_utf8(bytes, dict_slot, self.validate_utf8)?;
                self.push_nested_byte_array(bytes, rep, mid_record, false, compressors)?;
            }
            ValuesInput::AllNull | ValuesInput::Dictionary { .. } => {
                unreachable!("validated dictionary values")
            }
        }
        if self.dict_state.is_active()
            && let Some(&mapped_id) = self.page_dict_ids.last()
        {
            self.dict_remap[dict_slot] = mapped_id;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal nested decimal helper forwarding slot and record flags"
    )]
    fn push_nested_decimal(
        &mut self,
        values: &[u8],
        input_width: DecimalInputWidth,
        slot: usize,
        rep: u8,
        mid_record: bool,
        allow_checkpoint1: bool,
        dec_scratch: &mut [u8; 32],
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        match (input_width, self.physical_type) {
            (DecimalInputWidth::Decimal32, PhysicalType::Int32) => {
                let raw = &values[slot * 4..(slot + 1) * 4];
                self.push_nested_fixed(raw, rep, mid_record, allow_checkpoint1, compressors)
            }
            (DecimalInputWidth::Decimal64, PhysicalType::Int64) => {
                let raw = &values[slot * 8..(slot + 1) * 8];
                self.push_nested_fixed(raw, rep, mid_record, allow_checkpoint1, compressors)
            }
            _ => {
                let bytes = decimal_slot_to_be(
                    values,
                    input_width,
                    self.physical_type,
                    self.type_length,
                    slot,
                    dec_scratch,
                )?;
                if self.physical_type == PhysicalType::ByteArray {
                    self.push_nested_byte_array(
                        bytes,
                        rep,
                        mid_record,
                        allow_checkpoint1,
                        compressors,
                    )
                } else {
                    self.push_nested_fixed(bytes, rep, mid_record, allow_checkpoint1, compressors)
                }
            }
        }
    }

    #[inline]
    fn record_nested_present_levels(&mut self, rep: u8) {
        if self.rep_level_max > 0 {
            self.rep_level_encoder.push(u32::from(rep));
        }
        if self.def_level_max > 0 {
            self.def_level_encoder.push(u32::from(self.def_level_max));
        }
        self.histograms.record(rep, self.def_level_max);
        self.page_value_count += 1;
        if rep == 0 {
            self.page_row_count += 1;
        }
    }

    fn push_nested_fixed(
        &mut self,
        raw: &[u8],
        rep: u8,
        mid_record: bool,
        allow_checkpoint1: bool,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        if self.dict_state.is_active()
            && let Some(dict) = self.dict.as_mut()
        {
            let allow_overflow = mid_record && self.dict_pages_flushed > 0;
            let outcome = match raw.len() {
                4 => dict.insert_u32_with_overflow(
                    u32::from_le_bytes(raw.try_into().unwrap_or([0; 4])),
                    allow_overflow,
                ),
                8 => dict.insert_u64_with_overflow(
                    u64::from_le_bytes(raw.try_into().unwrap_or([0; 8])),
                    allow_overflow,
                ),
                _ => dict.insert_bytes_with_overflow(raw, allow_overflow),
            };
            match outcome {
                DictInsertOutcome::Id(id) => {
                    if allow_overflow && dict.is_at_or_above_soft_cap() {
                        self.dict_state = DictState::SoftCapped;
                    }
                    self.record_nested_present_levels(rep);
                    self.page_dict_ids.push(id);
                    if allow_checkpoint1
                        && self.dict_pages_flushed == 0
                        && self
                            .dict
                            .as_ref()
                            .is_some_and(DictionaryTable::should_abandon_checkpoint1)
                    {
                        self.abandon_dictionary_on_page_zero();
                    }
                    return Ok(());
                }
                DictInsertOutcome::LimitReached => {
                    self.handle_dictionary_limit_reached(compressors)?;
                }
            }
        }
        self.record_nested_present_levels(rep);
        self.page_plain_bytes.extend_from_slice(raw);
        self.record_plain_stats_and_bloom(raw);
        Ok(())
    }

    fn push_nested_byte_array(
        &mut self,
        bytes: &[u8],
        rep: u8,
        mid_record: bool,
        allow_checkpoint1: bool,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        if self.dict_state.is_active()
            && let Some(dict) = self.dict.as_mut()
        {
            let allow_overflow = mid_record && self.dict_pages_flushed > 0;
            match dict.insert_bytes_with_overflow(bytes, allow_overflow) {
                DictInsertOutcome::Id(id) => {
                    if allow_overflow && dict.is_at_or_above_soft_cap() {
                        self.dict_state = DictState::SoftCapped;
                    }
                    self.record_nested_present_levels(rep);
                    self.page_dict_ids.push(id);
                    self.page_byte_array_bytes += bytes.len() as u64;
                    if allow_checkpoint1
                        && self.dict_pages_flushed == 0
                        && self
                            .dict
                            .as_ref()
                            .is_some_and(DictionaryTable::should_abandon_checkpoint1)
                    {
                        self.abandon_dictionary_on_page_zero();
                    }
                    return Ok(());
                }
                DictInsertOutcome::LimitReached => {
                    self.handle_dictionary_limit_reached(compressors)?;
                }
            }
        }
        self.record_nested_present_levels(rep);
        encode_plain_byte_array(&mut self.page_plain_bytes, bytes);
        self.page_byte_array_bytes += bytes.len() as u64;
        self.record_plain_stats_and_bloom(bytes);
        Ok(())
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "record-aligned nested page boundary scanner"
)]
fn find_nested_chunk(
    defs: &[u8],
    reps: Option<&[u8]>,
    start: usize,
    def_max: u8,
    leaf_slot_def_min: u8,
    row_budget: usize,
    value_budget: usize,
    fixed_non_null_budget: Option<usize>,
) -> Result<NestedChunk, WriteError> {
    let mut rows = 0_usize;
    let mut slots = 0_usize;
    let mut non_null = 0_usize;
    let mut i = start;

    while i < defs.len() {
        let rep = reps.map_or(0, |rs| rs[i]);
        if rep == 0 && i > start {
            let hit_rows = rows >= row_budget;
            let hit_bytes = fixed_non_null_budget.is_some_and(|b| non_null >= b);
            if hit_rows || hit_bytes {
                break;
            }
        }
        if i - start >= value_budget {
            return Err(WriteError::PageTooLarge {
                size: (i - start) as u64 + 1,
                limit: i32::MAX as u64,
            });
        }
        if rep == 0 {
            rows += 1;
        }
        let d = defs[i];
        if d == def_max {
            non_null += 1;
            slots += 1;
        } else if d >= leaf_slot_def_min {
            slots += 1;
        }
        i += 1;
    }

    Ok(NestedChunk {
        end: i,
        rows,
        slots,
        non_null,
    })
}
