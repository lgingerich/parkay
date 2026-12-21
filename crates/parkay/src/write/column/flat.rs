//! Flat (non-nested) column-batch ingest loops for [`ColumnWriter`].

use crate::encoding::plain::encode_plain_byte_array;
use crate::errors::WriteError;
use crate::page::Compressors;
use crate::types::PhysicalType;

use super::super::dictionary::{DictInsertOutcome, DictionaryTable};
use super::super::input::{
    BitSlice, DecimalInputWidth, DictionaryKeyWidth, DictionaryValuesInput, NarrowIntInput,
    ValidityInput, ValuesInput, byte_array32_slot, byte_array64_slot, byte_view_slot, check_utf8,
    decimal_slot_to_be,
};
use super::{ColumnWriter, insert_bloom_raw};

/// Action returned when a chunked flat dictionary loop hits a dictionary transition mid-chunk.
enum FlatDictBreak {
    /// Completed the full chunk while dictionary remained active.
    Completed { nulls: u32 },
    /// Page-0 Checkpoint 1 triggered after `accepted` rows; caller must abandon dict and
    /// continue remaining rows on the non-dict path.
    AbandonPageZero { accepted: usize, nulls: u32 },
    /// Dictionary cap reached BEFORE processing row `offset + accepted`; caller must commit
    /// `accepted` rows, flush/abandon dict, and continue from `offset + accepted`.
    LimitReached { accepted: usize, nulls: u32 },
}

impl ColumnWriter {
    pub(super) fn write_all_null_rows(
        &mut self,
        row_count: usize,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        let mut remaining = row_count;
        while remaining > 0 {
            let take = remaining.min(self.rows_until_page_limit());
            self.def_level_encoder.push_repeated(0, take);
            self.page_value_count += take as u32;
            self.page_null_count += take as u32;
            self.page_row_count += take as u32;
            remaining -= take;
            if self.should_flush_page() {
                self.flush_open_page(compressors)?;
            }
        }
        Ok(())
    }

    pub(super) fn write_boolean_batch(
        &mut self,
        bits: BitSlice<'_>,
        validity: ValidityInput<'_>,
        row_count: usize,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        match validity {
            ValidityInput::AllValid => {
                let mut offset = 0_usize;
                while offset < row_count {
                    let take = (row_count - offset).min(self.rows_until_page_limit());
                    if self.def_level_max > 0 {
                        self.def_level_encoder.push_repeated(1, take);
                    }
                    self.page_bool_encoder.push_bits(
                        bits.bytes(),
                        bits.bit_offset() + offset,
                        take,
                    );
                    self.stats
                        .update_bool_bits(bits.bytes(), bits.bit_offset() + offset, take);
                    self.page_value_count += take as u32;
                    self.page_row_count += take as u32;
                    offset += take;
                    if self.should_flush_page() {
                        self.flush_open_page(compressors)?;
                    }
                }
            }
            ValidityInput::Bitmap(val_bits) => {
                let mut offset = 0_usize;
                while offset < row_count {
                    let take = (row_count - offset).min(self.rows_until_page_limit());
                    self.def_level_encoder.push_bitmap_1bit(
                        val_bits.bytes(),
                        val_bits.bit_offset() + offset,
                        take,
                    );
                    let mut saw_false = false;
                    let mut saw_true = false;
                    let mut non_null = 0_u64;
                    for i in offset..offset + take {
                        if val_bits.is_set(i) {
                            let val = bits.is_set(i);
                            self.page_bool_encoder.push_bit(val);
                            saw_true |= val;
                            saw_false |= !val;
                            non_null += 1;
                        } else {
                            self.page_null_count += 1;
                        }
                    }
                    self.stats
                        .update_bool_summary(non_null, saw_false, saw_true);
                    self.page_value_count += take as u32;
                    self.page_row_count += take as u32;
                    offset += take;
                    if self.should_flush_page() {
                        self.flush_open_page(compressors)?;
                    }
                }
            }
            ValidityInput::AllNull => unreachable!("handled above"),
        }
        Ok(())
    }

    pub(super) fn write_fixed_batch(
        &mut self,
        values: &[u8],
        value_size: usize,
        validity: ValidityInput<'_>,
        row_count: usize,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        if !self.dict_state.is_active() {
            return self.write_fixed_plain_bulk_from(
                values,
                value_size,
                validity,
                0,
                row_count,
                compressors,
            );
        }

        let mut offset = 0_usize;
        while offset < row_count {
            let take = (row_count - offset)
                .min(self.rows_until_page_limit())
                .min(self.dict_ids_until_page_limit());
            match self.ingest_fixed_dict_chunk(values, value_size, validity, offset, take) {
                FlatDictBreak::Completed { nulls } => {
                    self.commit_flat_levels(validity, offset, take, nulls);
                    offset += take;
                    if self.should_flush_page() {
                        self.flush_open_page(compressors)?;
                    }
                }
                FlatDictBreak::AbandonPageZero { accepted, nulls } => {
                    self.commit_flat_levels(validity, offset, accepted, nulls);
                    self.abandon_dictionary_on_page_zero();
                    offset += accepted;
                    if self.should_flush_page() {
                        self.flush_open_page(compressors)?;
                    }
                    if offset < row_count {
                        return self.write_fixed_plain_bulk_from(
                            values,
                            value_size,
                            validity,
                            offset,
                            row_count,
                            compressors,
                        );
                    }
                }
                FlatDictBreak::LimitReached { accepted, nulls } => {
                    if accepted > 0 {
                        self.commit_flat_levels(validity, offset, accepted, nulls);
                        offset += accepted;
                    }
                    self.handle_dictionary_limit_reached(compressors)?;
                    return self.write_fixed_plain_bulk_from(
                        values,
                        value_size,
                        validity,
                        offset,
                        row_count,
                        compressors,
                    );
                }
            }
        }
        Ok(())
    }

    fn ingest_fixed_dict_chunk(
        &mut self,
        values: &[u8],
        value_size: usize,
        validity: ValidityInput<'_>,
        offset: usize,
        take: usize,
    ) -> FlatDictBreak {
        let Some(dict) = self.dict.as_mut() else {
            return FlatDictBreak::LimitReached {
                accepted: 0,
                nulls: 0,
            };
        };
        let check_cp1 = self.dict_pages_flushed == 0;
        let ids = &mut self.page_dict_ids;
        let mut nulls = 0_u32;

        match validity {
            ValidityInput::AllValid => {
                ids.reserve(take);
                for local in 0..take {
                    let slot = offset + local;
                    let raw = &values[slot * value_size..(slot + 1) * value_size];
                    let outcome = match value_size {
                        4 => dict.insert_u32(u32::from_le_bytes(raw.try_into().unwrap_or([0; 4]))),
                        8 => dict.insert_u64(u64::from_le_bytes(raw.try_into().unwrap_or([0; 8]))),
                        _ => dict.insert_bytes(raw),
                    };
                    match outcome {
                        DictInsertOutcome::Id(id) => {
                            ids.push(id);
                            if check_cp1 && dict.should_abandon_checkpoint1() {
                                return FlatDictBreak::AbandonPageZero {
                                    accepted: local + 1,
                                    nulls: 0,
                                };
                            }
                        }
                        DictInsertOutcome::LimitReached => {
                            return FlatDictBreak::LimitReached {
                                accepted: local,
                                nulls: 0,
                            };
                        }
                    }
                }
                FlatDictBreak::Completed { nulls: 0 }
            }
            ValidityInput::Bitmap(val_bits) => {
                for local in 0..take {
                    let slot = offset + local;
                    if !val_bits.is_set(slot) {
                        nulls += 1;
                        continue;
                    }
                    let raw = &values[slot * value_size..(slot + 1) * value_size];
                    let outcome = match value_size {
                        4 => dict.insert_u32(u32::from_le_bytes(raw.try_into().unwrap_or([0; 4]))),
                        8 => dict.insert_u64(u64::from_le_bytes(raw.try_into().unwrap_or([0; 8]))),
                        _ => dict.insert_bytes(raw),
                    };
                    match outcome {
                        DictInsertOutcome::Id(id) => {
                            ids.push(id);
                            if check_cp1 && dict.should_abandon_checkpoint1() {
                                return FlatDictBreak::AbandonPageZero {
                                    accepted: local + 1,
                                    nulls,
                                };
                            }
                        }
                        DictInsertOutcome::LimitReached => {
                            return FlatDictBreak::LimitReached {
                                accepted: local,
                                nulls,
                            };
                        }
                    }
                }
                FlatDictBreak::Completed { nulls }
            }
            ValidityInput::AllNull => unreachable!("handled above"),
        }
    }

    pub(super) fn write_fixed_plain_bulk_from(
        &mut self,
        values: &[u8],
        value_size: usize,
        validity: ValidityInput<'_>,
        mut offset: usize,
        row_count: usize,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        let max_by_bytes = (self.options.data_page_size_target as usize / value_size.max(1)).max(1);
        match validity {
            ValidityInput::AllValid => {
                while offset < row_count {
                    let by_rows = self.rows_until_page_limit();
                    let bytes_left = (self.options.data_page_size_target as usize)
                        .saturating_sub(self.page_plain_bytes.len());
                    let by_bytes = (bytes_left / value_size.max(1)).max(1).min(max_by_bytes);
                    let take = (row_count - offset).min(by_rows).min(by_bytes);
                    if self.def_level_max > 0 {
                        self.def_level_encoder.push_repeated(1, take);
                    }
                    let slice = &values[offset * value_size..(offset + take) * value_size];
                    self.page_plain_bytes.extend_from_slice(slice);
                    self.stats.update_fixed_slice(slice, value_size);
                    if let Some(bloom) = self.bloom.as_mut()
                        && !bloom.is_deferred()
                    {
                        for raw in slice.chunks_exact(value_size) {
                            insert_bloom_raw(bloom, self.physical_type, self.logical_type, raw);
                        }
                    }
                    self.page_value_count += take as u32;
                    self.page_row_count += take as u32;
                    offset += take;
                    if self.should_flush_page() {
                        self.flush_open_page(compressors)?;
                    }
                }
            }
            ValidityInput::Bitmap(val_bits) => {
                while offset < row_count {
                    let by_rows = self.rows_until_page_limit();
                    let bytes_left = (self.options.data_page_size_target as usize)
                        .saturating_sub(self.page_plain_bytes.len());
                    let by_bytes = (bytes_left / value_size.max(1)).max(1).min(max_by_bytes);
                    let take = (row_count - offset).min(by_rows).min(by_bytes);
                    self.def_level_encoder.push_bitmap_1bit(
                        val_bits.bytes(),
                        val_bits.bit_offset() + offset,
                        take,
                    );
                    let plain_start = self.page_plain_bytes.len();
                    let mut nulls = 0_u32;
                    for i in offset..offset + take {
                        if val_bits.is_set(i) {
                            let raw = &values[i * value_size..(i + 1) * value_size];
                            self.page_plain_bytes.extend_from_slice(raw);
                        } else {
                            nulls += 1;
                        }
                    }
                    let written = &self.page_plain_bytes[plain_start..];
                    self.stats.update_fixed_slice(written, value_size);
                    if let Some(bloom) = self.bloom.as_mut()
                        && !bloom.is_deferred()
                    {
                        for raw in written.chunks_exact(value_size) {
                            insert_bloom_raw(bloom, self.physical_type, self.logical_type, raw);
                        }
                    }
                    self.page_null_count += nulls;
                    self.page_value_count += take as u32;
                    self.page_row_count += take as u32;
                    offset += take;
                    if self.should_flush_page() {
                        self.flush_open_page(compressors)?;
                    }
                }
            }
            ValidityInput::AllNull => unreachable!("handled above"),
        }
        Ok(())
    }

    pub(super) fn write_flat_bytes_batch<'a>(
        &mut self,
        validity: ValidityInput<'_>,
        row_count: usize,
        mut read_slot: impl FnMut(usize) -> Result<&'a [u8], WriteError>,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        let mut offset = 0_usize;

        // Dictionary-active chunked fast path: zero per-row `def_level_encoder.push(1)`,
        // zero per-row `stats`, and zero per-row `should_flush_page()`.
        while offset < row_count && self.dict_state.is_active() {
            let take = (row_count - offset)
                .min(self.rows_until_page_limit())
                .min(self.dict_ids_until_page_limit());
            match self.ingest_bytes_dict_chunk(validity, offset, take, &mut read_slot)? {
                FlatDictBreak::Completed { nulls } => {
                    self.commit_flat_levels(validity, offset, take, nulls);
                    offset += take;
                    if self.should_flush_page() {
                        self.flush_open_page(compressors)?;
                    }
                }
                FlatDictBreak::AbandonPageZero { accepted, nulls } => {
                    self.commit_flat_levels(validity, offset, accepted, nulls);
                    self.abandon_dictionary_on_page_zero();
                    offset += accepted;
                    if self.should_flush_page() {
                        self.flush_open_page(compressors)?;
                    }
                }
                FlatDictBreak::LimitReached { accepted, nulls } => {
                    if accepted > 0 {
                        self.commit_flat_levels(validity, offset, accepted, nulls);
                        offset += accepted;
                    }
                    self.handle_dictionary_limit_reached(compressors)?;
                }
            }
        }

        // Non-dictionary chunked path: bulk def-level encoding per page chunk, respecting
        // both row-count and byte-size page limits.
        let target_bytes = self.options.data_page_size_target as usize;
        let validate_utf8 = self.validate_utf8;
        while offset < row_count {
            let max_take = (row_count - offset).min(self.rows_until_page_limit());
            let mut accepted = 0_usize;
            let mut nulls = 0_u32;
            match validity {
                ValidityInput::AllValid => {
                    for local in 0..max_take {
                        let slot = offset + local;
                        let bytes = read_slot(slot)?;
                        check_utf8(bytes, slot, validate_utf8)?;
                        encode_plain_byte_array(&mut self.page_plain_bytes, bytes);
                        self.page_byte_array_bytes += bytes.len() as u64;
                        self.record_plain_stats_and_bloom(bytes);
                        accepted = local + 1;
                        if self.page_plain_bytes.len() >= target_bytes {
                            break;
                        }
                    }
                }
                ValidityInput::Bitmap(val_bits) => {
                    for local in 0..max_take {
                        let slot = offset + local;
                        if val_bits.is_set(slot) {
                            let bytes = read_slot(slot)?;
                            check_utf8(bytes, slot, validate_utf8)?;
                            encode_plain_byte_array(&mut self.page_plain_bytes, bytes);
                            self.page_byte_array_bytes += bytes.len() as u64;
                            self.record_plain_stats_and_bloom(bytes);
                        } else {
                            nulls += 1;
                        }
                        accepted = local + 1;
                        if self.page_plain_bytes.len() >= target_bytes {
                            break;
                        }
                    }
                }
                ValidityInput::AllNull => unreachable!("handled above"),
            }
            self.commit_flat_levels(validity, offset, accepted, nulls);
            offset += accepted;
            if self.should_flush_page() {
                self.flush_open_page(compressors)?;
            }
        }
        Ok(())
    }

    fn ingest_bytes_dict_chunk<'a>(
        &mut self,
        validity: ValidityInput<'_>,
        offset: usize,
        take: usize,
        read_slot: &mut impl FnMut(usize) -> Result<&'a [u8], WriteError>,
    ) -> Result<FlatDictBreak, WriteError> {
        let Some(dict) = self.dict.as_mut() else {
            return Ok(FlatDictBreak::LimitReached {
                accepted: 0,
                nulls: 0,
            });
        };
        let check_cp1 = self.dict_pages_flushed == 0;
        let validate_utf8 = self.validate_utf8;
        let ids = &mut self.page_dict_ids;
        let mut ba_bytes = self.page_byte_array_bytes;
        let mut nulls = 0_u32;

        let result = match validity {
            ValidityInput::AllValid => {
                ids.reserve(take);
                let mut res = FlatDictBreak::Completed { nulls: 0 };
                for local in 0..take {
                    let slot = offset + local;
                    let bytes = read_slot(slot)?;
                    check_utf8(bytes, slot, validate_utf8)?;
                    match dict.insert_bytes(bytes) {
                        DictInsertOutcome::Id(id) => {
                            ids.push(id);
                            ba_bytes += bytes.len() as u64;
                            if check_cp1 && dict.should_abandon_checkpoint1() {
                                res = FlatDictBreak::AbandonPageZero {
                                    accepted: local + 1,
                                    nulls: 0,
                                };
                                break;
                            }
                        }
                        DictInsertOutcome::LimitReached => {
                            res = FlatDictBreak::LimitReached {
                                accepted: local,
                                nulls: 0,
                            };
                            break;
                        }
                    }
                }
                res
            }
            ValidityInput::Bitmap(val_bits) => {
                let mut res = None;
                for local in 0..take {
                    let slot = offset + local;
                    if !val_bits.is_set(slot) {
                        nulls += 1;
                        continue;
                    }
                    let bytes = read_slot(slot)?;
                    check_utf8(bytes, slot, validate_utf8)?;
                    match dict.insert_bytes(bytes) {
                        DictInsertOutcome::Id(id) => {
                            ids.push(id);
                            ba_bytes += bytes.len() as u64;
                            if check_cp1 && dict.should_abandon_checkpoint1() {
                                res = Some(FlatDictBreak::AbandonPageZero {
                                    accepted: local + 1,
                                    nulls,
                                });
                                break;
                            }
                        }
                        DictInsertOutcome::LimitReached => {
                            res = Some(FlatDictBreak::LimitReached {
                                accepted: local,
                                nulls,
                            });
                            break;
                        }
                    }
                }
                res.unwrap_or(FlatDictBreak::Completed { nulls })
            }
            ValidityInput::AllNull => unreachable!("handled above"),
        };
        self.page_byte_array_bytes = ba_bytes;
        Ok(result)
    }

    #[inline]
    fn commit_flat_levels(
        &mut self,
        validity: ValidityInput<'_>,
        offset: usize,
        count: usize,
        nulls: u32,
    ) {
        if self.def_level_max > 0 {
            match validity {
                ValidityInput::AllValid => self.def_level_encoder.push_repeated(1, count),
                ValidityInput::Bitmap(val_bits) => self.def_level_encoder.push_bitmap_1bit(
                    val_bits.bytes(),
                    val_bits.bit_offset() + offset,
                    count,
                ),
                ValidityInput::AllNull => unreachable!("handled above"),
            }
        }
        self.page_null_count += nulls;
        self.page_value_count += count as u32;
        self.page_row_count += count as u32;
    }

    pub(super) fn write_narrow_int_batch(
        &mut self,
        values: &[u8],
        width: NarrowIntInput,
        validity: ValidityInput<'_>,
        row_count: usize,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        for slot in 0..row_count {
            if validity.is_valid(slot) {
                let raw = width.read_i32(values, slot).to_le_bytes();
                self.push_valid_fixed(&raw, compressors)?;
            } else {
                self.push_flat_null();
            }
            if self.should_flush_page() {
                self.flush_open_page(compressors)?;
            }
        }
        Ok(())
    }

    pub(super) fn write_decimal_batch(
        &mut self,
        values: &[u8],
        input_width: DecimalInputWidth,
        validity: ValidityInput<'_>,
        row_count: usize,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        match (input_width, self.physical_type) {
            (DecimalInputWidth::Decimal32, PhysicalType::Int32) => {
                return self.write_fixed_batch(values, 4, validity, row_count, compressors);
            }
            (DecimalInputWidth::Decimal64, PhysicalType::Int64) => {
                return self.write_fixed_batch(values, 8, validity, row_count, compressors);
            }
            _ => {}
        }
        let mut scratch = [0_u8; 32];
        for slot in 0..row_count {
            if validity.is_valid(slot) {
                let bytes = decimal_slot_to_be(
                    values,
                    input_width,
                    self.physical_type,
                    self.type_length,
                    slot,
                    &mut scratch,
                )?;
                if self.physical_type == PhysicalType::ByteArray {
                    self.push_valid_byte_array(bytes, compressors)?;
                } else {
                    self.push_valid_fixed(bytes, compressors)?;
                }
            } else {
                self.push_flat_null();
            }
            if self.should_flush_page() {
                self.flush_open_page(compressors)?;
            }
        }
        Ok(())
    }

    pub(super) fn write_dictionary_input(
        &mut self,
        keys: &[u8],
        key_width: DictionaryKeyWidth,
        dictionary: DictionaryValuesInput<'_>,
        validity: ValidityInput<'_>,
        row_count: usize,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        let dict_len = dictionary.len();
        self.prepare_dict_remap(dictionary);

        let mut dec_scratch = [0_u8; 32];
        for slot in 0..row_count {
            if validity.is_valid(slot) {
                let key = key_width.read_validated_key(keys, slot, dict_len)?;
                // Arrow allows null entries inside `DictionaryArray::values()`. Fold them
                // into logical nulls when the leaf itself is optional; reject on required
                // leaves (including `struct [OPTIONAL] -> leaf [REQUIRED]`).
                if !dictionary.validity().is_valid(key as usize) {
                    if !self.level_geom.leaf_is_optional {
                        return Err(WriteError::UnexpectedValidity);
                    }
                    self.push_flat_null();
                } else if self.dict_state.is_active() {
                    let cached = self.dict_remap[key as usize];
                    if cached == u32::MAX {
                        self.insert_dictionary_value_slot(
                            *dictionary.values(),
                            key as usize,
                            &mut dec_scratch,
                            compressors,
                        )?;
                        if self.dict_state.is_active()
                            && let Some(&mapped_id) = self.page_dict_ids.last()
                        {
                            self.dict_remap[key as usize] = mapped_id;
                        }
                    } else {
                        if self.def_level_max > 0 {
                            self.def_level_encoder.push(1);
                        }
                        self.page_dict_ids.push(cached);
                        if self.physical_type == PhysicalType::ByteArray
                            && let Some(dict) = self.dict.as_ref()
                        {
                            self.page_byte_array_bytes += dict.entry_byte_len(cached) as u64;
                        }
                        self.page_value_count += 1;
                        self.page_row_count += 1;
                    }
                } else {
                    self.materialize_dictionary_value_slot(
                        *dictionary.values(),
                        key as usize,
                        &mut dec_scratch,
                    )?;
                }
            } else {
                self.push_flat_null();
            }
            if self.should_flush_page() {
                self.flush_open_page(compressors)?;
            }
        }
        Ok(())
    }

    fn insert_dictionary_value_slot(
        &mut self,
        dict_values: ValuesInput<'_>,
        dict_slot: usize,
        dec_scratch: &mut [u8; 32],
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        match dict_values {
            ValuesInput::Fixed { values, value_size } => {
                let sz = value_size as usize;
                let raw = &values[dict_slot * sz..(dict_slot + 1) * sz];
                self.push_valid_fixed_inner(raw, false, compressors)
            }
            ValuesInput::NarrowInt { values, width } => {
                let raw = width.read_i32(values, dict_slot).to_le_bytes();
                self.push_valid_fixed_inner(&raw, false, compressors)
            }
            ValuesInput::Decimal {
                values,
                input_width,
            } => match (input_width, self.physical_type) {
                (DecimalInputWidth::Decimal32, PhysicalType::Int32) => {
                    let raw = &values[dict_slot * 4..(dict_slot + 1) * 4];
                    self.push_valid_fixed_inner(raw, false, compressors)
                }
                (DecimalInputWidth::Decimal64, PhysicalType::Int64) => {
                    let raw = &values[dict_slot * 8..(dict_slot + 1) * 8];
                    self.push_valid_fixed_inner(raw, false, compressors)
                }
                _ => {
                    let bytes = decimal_slot_to_be(
                        values,
                        input_width,
                        self.physical_type,
                        self.type_length,
                        dict_slot,
                        dec_scratch,
                    )?;
                    if self.physical_type == PhysicalType::ByteArray {
                        self.push_valid_byte_array_inner(bytes, false, compressors)
                    } else {
                        self.push_valid_fixed_inner(bytes, false, compressors)
                    }
                }
            },
            ValuesInput::ByteArray32 { values, offsets } => {
                let bytes = byte_array32_slot(values, offsets, dict_slot)?;
                check_utf8(bytes, dict_slot, self.validate_utf8)?;
                self.push_valid_byte_array_inner(bytes, false, compressors)
            }
            ValuesInput::ByteArray64 { values, offsets } => {
                let bytes = byte_array64_slot(values, offsets, dict_slot)?;
                check_utf8(bytes, dict_slot, self.validate_utf8)?;
                self.push_valid_byte_array_inner(bytes, false, compressors)
            }
            ValuesInput::ByteView { views, buffers } => {
                let bytes = byte_view_slot(views, buffers, dict_slot)?;
                check_utf8(bytes, dict_slot, self.validate_utf8)?;
                self.push_valid_byte_array_inner(bytes, false, compressors)
            }
            ValuesInput::Bitmap(_) | ValuesInput::AllNull | ValuesInput::Dictionary { .. } => {
                unreachable!("validated or non-dictionary physical type")
            }
        }
    }

    fn materialize_dictionary_value_slot(
        &mut self,
        dict_values: ValuesInput<'_>,
        dict_slot: usize,
        dec_scratch: &mut [u8; 32],
    ) -> Result<(), WriteError> {
        if self.def_level_max > 0 {
            self.def_level_encoder.push(1);
        }
        match dict_values {
            ValuesInput::Bitmap(bits) => {
                let val = bits.is_set(dict_slot);
                self.page_bool_encoder.push_bit(val);
                self.stats.update_bool(val);
            }
            ValuesInput::Fixed { values, value_size } => {
                let sz = value_size as usize;
                let raw = &values[dict_slot * sz..(dict_slot + 1) * sz];
                self.page_plain_bytes.extend_from_slice(raw);
                self.record_plain_stats_and_bloom(raw);
            }
            ValuesInput::NarrowInt { values, width } => {
                let raw = width.read_i32(values, dict_slot).to_le_bytes();
                self.page_plain_bytes.extend_from_slice(&raw);
                self.record_plain_stats_and_bloom(&raw);
            }
            ValuesInput::Decimal {
                values,
                input_width,
            } => match (input_width, self.physical_type) {
                (DecimalInputWidth::Decimal32, PhysicalType::Int32) => {
                    let raw = &values[dict_slot * 4..(dict_slot + 1) * 4];
                    self.page_plain_bytes.extend_from_slice(raw);
                    self.record_plain_stats_and_bloom(raw);
                }
                (DecimalInputWidth::Decimal64, PhysicalType::Int64) => {
                    let raw = &values[dict_slot * 8..(dict_slot + 1) * 8];
                    self.page_plain_bytes.extend_from_slice(raw);
                    self.record_plain_stats_and_bloom(raw);
                }
                _ => {
                    let bytes = decimal_slot_to_be(
                        values,
                        input_width,
                        self.physical_type,
                        self.type_length,
                        dict_slot,
                        dec_scratch,
                    )?;
                    if self.physical_type == PhysicalType::ByteArray {
                        encode_plain_byte_array(&mut self.page_plain_bytes, bytes);
                        self.page_byte_array_bytes += bytes.len() as u64;
                    } else {
                        self.page_plain_bytes.extend_from_slice(bytes);
                    }
                    self.record_plain_stats_and_bloom(bytes);
                }
            },
            ValuesInput::ByteArray32 { values, offsets } => {
                let bytes = byte_array32_slot(values, offsets, dict_slot)?;
                check_utf8(bytes, dict_slot, self.validate_utf8)?;
                encode_plain_byte_array(&mut self.page_plain_bytes, bytes);
                self.page_byte_array_bytes += bytes.len() as u64;
                self.record_plain_stats_and_bloom(bytes);
            }
            ValuesInput::ByteArray64 { values, offsets } => {
                let bytes = byte_array64_slot(values, offsets, dict_slot)?;
                check_utf8(bytes, dict_slot, self.validate_utf8)?;
                encode_plain_byte_array(&mut self.page_plain_bytes, bytes);
                self.page_byte_array_bytes += bytes.len() as u64;
                self.record_plain_stats_and_bloom(bytes);
            }
            ValuesInput::ByteView { views, buffers } => {
                let bytes = byte_view_slot(views, buffers, dict_slot)?;
                check_utf8(bytes, dict_slot, self.validate_utf8)?;
                encode_plain_byte_array(&mut self.page_plain_bytes, bytes);
                self.page_byte_array_bytes += bytes.len() as u64;
                self.record_plain_stats_and_bloom(bytes);
            }
            ValuesInput::AllNull | ValuesInput::Dictionary { .. } => {
                unreachable!("validated")
            }
        }
        self.page_value_count += 1;
        self.page_row_count += 1;
        Ok(())
    }

    #[inline]
    fn push_valid_fixed(
        &mut self,
        raw: &[u8],
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        self.push_valid_fixed_inner(raw, true, compressors)
    }

    #[inline]
    fn push_valid_fixed_inner(
        &mut self,
        raw: &[u8],
        allow_checkpoint1: bool,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        if self.dict_state.is_active()
            && let Some(dict) = self.dict.as_mut()
        {
            let outcome = match raw.len() {
                4 => dict.insert_u32(u32::from_le_bytes(raw.try_into().unwrap_or([0; 4]))),
                8 => dict.insert_u64(u64::from_le_bytes(raw.try_into().unwrap_or([0; 8]))),
                _ => dict.insert_bytes(raw),
            };
            match outcome {
                DictInsertOutcome::Id(id) => {
                    if self.def_level_max > 0 {
                        self.def_level_encoder.push(1);
                    }
                    self.page_dict_ids.push(id);
                    self.page_value_count += 1;
                    self.page_row_count += 1;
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
        if self.def_level_max > 0 {
            self.def_level_encoder.push(1);
        }
        self.page_plain_bytes.extend_from_slice(raw);
        self.record_plain_stats_and_bloom(raw);
        self.page_value_count += 1;
        self.page_row_count += 1;
        Ok(())
    }

    #[inline]
    fn push_valid_byte_array(
        &mut self,
        bytes: &[u8],
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        self.push_valid_byte_array_inner(bytes, true, compressors)
    }

    #[inline]
    fn push_valid_byte_array_inner(
        &mut self,
        bytes: &[u8],
        allow_checkpoint1: bool,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        if self.dict_state.is_active()
            && let Some(dict) = self.dict.as_mut()
        {
            match dict.insert_bytes(bytes) {
                DictInsertOutcome::Id(id) => {
                    if self.def_level_max > 0 {
                        self.def_level_encoder.push(1);
                    }
                    self.page_dict_ids.push(id);
                    self.page_byte_array_bytes += bytes.len() as u64;
                    self.page_value_count += 1;
                    self.page_row_count += 1;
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
        if self.def_level_max > 0 {
            self.def_level_encoder.push(1);
        }
        encode_plain_byte_array(&mut self.page_plain_bytes, bytes);
        self.page_byte_array_bytes += bytes.len() as u64;
        self.record_plain_stats_and_bloom(bytes);
        self.page_value_count += 1;
        self.page_row_count += 1;
        Ok(())
    }
}
