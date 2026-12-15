//! `ALP` `FLOAT` and `DOUBLE` values: decoding, skipping, and compressed-domain
//! predicate pushdown (vector-level `O(1)` pruning, integer-space delta comparison,
//! exception patching, and `O(1)` unselected-vector skipping).

use crate::column::layout::blocks::decode_nullable_fixed_blocks;
use crate::column::layout::{
    PageValues, SlotValidity, Step, ValuesTarget, check_header_value_count, values_size_error,
};
use crate::column::predicate::{FloatCompareOp, PreparedPredicate};
use crate::column::selection::RowSelectionMut;
use crate::encoding::alp::{
    AlpDecoder, AlpValueType, AlpVectorInfo, decode_f32_delta, decode_f64_delta,
};
use crate::errors::{AlpError, PageReadError};

/// Stack tile size (in elements) for integer-space delta unpacking during ALP filtering.
const FILTER_TILE_LEN: usize = 128;

/// Maximum rows per sub-block evaluated into a 32-byte (`256`-bit) stack match mask.
const FILTER_BLOCK_ROWS: u32 = 256;

/// Compressed-domain predicate rule over a monotonic ALP vector's non-exception deltas
/// (`0..=max_delta`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VectorDeltaRule<U> {
    /// Zero non-exception deltas match.
    AllFalse,
    /// Every non-exception delta matches.
    AllTrue,
    /// Non-exception delta `d` matches iff `low <= d && d <= high`.
    InRange { low: U, high: U },
    /// Non-exception delta `d` matches iff `d < low || d > high`.
    OutsideRange { low: U, high: U },
}

/// Where an `ALP` page's reads are in its values section: the section's decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::column::page) struct AlpCursor {
    decoder: AlpDecoder,
}

impl AlpCursor {
    /// A cursor at the first value of `stream`, the values section of a page of
    /// `page_entry_count` entries holding `page_values`, whose header is checked here,
    /// and its element count against what the levels tell of the page's values.
    ///
    /// An all-null page holds no values and may store either an empty values section or
    /// the 7-byte header with `num_elements == 0`.
    pub(super) fn begin(
        stream: &[u8],
        value_type: AlpValueType,
        page_values: PageValues,
        page_entry_count: u32,
    ) -> Result<Self, PageReadError> {
        let decoder = AlpDecoder::new(stream, value_type)?;
        check_header_value_count(
            decoder.value_count(),
            page_values,
            page_entry_count,
            |value_count, read| PageReadError::Alp(AlpError::ValueCount { value_count, read }),
        )?;
        Ok(Self { decoder })
    }

    /// Passes over `value_count` values of `stream`, the page's values section.
    pub(super) fn skip(&mut self, stream: &[u8], value_count: u32) -> Result<(), PageReadError> {
        self.decoder.skip(stream, value_count)?;
        Ok(())
    }

    /// Checks, at the page's last entry, that its entries read every value of `stream`,
    /// the values section of a page of `page_entry_count` entries, and that no bytes
    /// follow the section.
    pub(super) fn check_page_end(
        self,
        stream: &[u8],
        page_entry_count: u32,
    ) -> Result<(), PageReadError> {
        self.decoder.check_values_read()?;
        let size_read = self.decoder.size_read();
        if size_read < stream.len() as u64 {
            return Err(values_size_error(page_entry_count, size_read, stream));
        }
        Ok(())
    }

    /// Decodes one step's slots from `stream`, the page's values section, into `target`,
    /// whose values hold exactly the step's slots as little-endian floats, and moves past
    /// the step's values.
    pub(super) fn decode_step(
        &mut self,
        stream: &[u8],
        slot_validity: SlotValidity<'_>,
        target: ValuesTarget<'_>,
        dense_staging: &mut Vec<u8>,
        unsorted_scratch: &mut Vec<u32>,
    ) -> Result<Step, PageReadError> {
        let slot_count = target.slot_count;
        let dst = target.values;
        debug_assert_eq!(
            dst.len(),
            slot_count as usize * self.decoder.value_type().value_size()
        );
        match self.decoder.value_type() {
            AlpValueType::Float => {
                decode_nullable_fixed_blocks::<4, AlpError>(
                    slot_validity,
                    dst,
                    dense_staging,
                    |dense| self.decoder.decode(stream, dense, unsorted_scratch),
                )?;
            }
            AlpValueType::Double => {
                decode_nullable_fixed_blocks::<8, AlpError>(
                    slot_validity,
                    dst,
                    dense_staging,
                    |dense| self.decoder.decode(stream, dense, unsorted_scratch),
                )?;
            }
        }
        let value_count = slot_validity.value_count(slot_count);
        Ok(Step::whole(slot_count, value_count, dst.len()))
    }

    /// Filters `selection.row_count()` dense (non-null) `ALP` values against `predicate`
    /// vector-by-vector: skips unselected vectors in `O(1)`, prunes/accepts uniform
    /// vectors in `O(1)`, evaluates mixed vectors in integer delta space, and patches
    /// raw IEEE-754 exceptions.
    pub(in crate::column::page) fn filter_dense(
        &mut self,
        stream: &[u8],
        predicate: &PreparedPredicate<'_>,
        unsorted_scratch: &mut Vec<u32>,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(), PageReadError> {
        match self.decoder.value_type() {
            AlpValueType::Float => {
                let Some(op) = predicate.as_float_compare_op() else {
                    debug_assert!(false, "ALP float pushdown requires FloatCompareOp<f32>");
                    return Ok(());
                };
                self.filter_dense_f32(stream, op, unsorted_scratch, selection)?;
            }
            AlpValueType::Double => {
                let Some(op) = predicate.as_double_compare_op() else {
                    debug_assert!(false, "ALP double pushdown requires FloatCompareOp<f64>");
                    return Ok(());
                };
                self.filter_dense_f64(stream, op, unsorted_scratch, selection)?;
            }
        }
        Ok(())
    }

    /// Filters one nullable mixed block (`<= 256` rows, `valid_count` non-nulls) of `ALP`
    /// values against `predicate`, scattering the dense match mask through `validity_buf`
    /// and combining into `selection`.
    pub(in crate::column::page) fn filter_mixed_block(
        &mut self,
        stream: &[u8],
        predicate: &PreparedPredicate<'_>,
        unsorted_scratch: &mut Vec<u32>,
        validity_buf: &[u8; 32],
        valid_count: u32,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(), PageReadError> {
        debug_assert!(valid_count <= FILTER_BLOCK_ROWS);
        let mut dense_mask = [0xFF_u8; 32];
        let mut dense_selection = RowSelectionMut::new(&mut dense_mask, valid_count)
            .unwrap_or_else(|_| unreachable!("valid_count <= 256 fits in 32-byte stack buffer"));
        self.filter_dense(stream, predicate, unsorted_scratch, &mut dense_selection)?;

        let block_rows = selection.row_count();
        let mut row_mask = [0_u8; 32];
        let mut dense_cursor = 0_usize;
        let word_count = (block_rows as usize).div_ceil(64);
        for word_index in 0..word_count {
            let word_rows = (block_rows as usize - word_index * 64).min(64);
            let byte_pos = word_index * 8;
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
                if (dense_mask[dense_cursor >> 3] >> (dense_cursor & 7)) & 1 != 0 {
                    matched |= 1_u64 << bit;
                }
                dense_cursor += 1;
            }
            row_mask[byte_pos..byte_pos + 8].copy_from_slice(&matched.to_le_bytes());
        }
        debug_assert_eq!(dense_cursor, valid_count as usize);
        selection.and_range(0, &row_mask, 0, block_rows);
        Ok(())
    }

    fn filter_dense_f32(
        &mut self,
        stream: &[u8],
        op: FloatCompareOp<f32>,
        unsorted_scratch: &mut Vec<u32>,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(), AlpError> {
        let total = selection.row_count();
        if total > self.decoder.elements_left() {
            return Err(AlpError::ValueCount {
                value_count: self.decoder.value_count(),
                read: u64::from(self.decoder.value_count() - self.decoder.elements_left())
                    + u64::from(total),
            });
        }
        let mut tile = [0_u32; FILTER_TILE_LEN];
        let mut done = 0_u32;
        while done < total {
            let info = self.decoder.ensure_active_vector(stream)?;
            let vector_take = (total - done).min(u32::from(info.vector_left));
            if !selection.any_selected_in(done, vector_take) {
                self.decoder.skip(stream, vector_take)?;
                done += vector_take;
                continue;
            }
            let Some(rule) = resolve_delta_rule_f32(info, op) else {
                self.filter_decoded_f32(
                    stream,
                    op,
                    vector_take,
                    done,
                    unsorted_scratch,
                    selection,
                )?;
                done += vector_take;
                continue;
            };
            if info.exception_count == 0 {
                match rule {
                    VectorDeltaRule::AllFalse => {
                        selection.fill_range(done, vector_take, false);
                        self.decoder.advance_active_vector(vector_take as u16);
                        done += vector_take;
                        continue;
                    }
                    VectorDeltaRule::AllTrue => {
                        self.decoder.advance_active_vector(vector_take as u16);
                        done += vector_take;
                        continue;
                    }
                    VectorDeltaRule::InRange { .. } | VectorDeltaRule::OutsideRange { .. } => {}
                }
            }
            let mut sub_done = 0_u32;
            while sub_done < vector_take {
                let sub_take = (vector_take - sub_done).min(FILTER_BLOCK_ROWS);
                let row_offset = done + sub_done;
                if !selection.any_selected_in(row_offset, sub_take) {
                    self.decoder.skip(stream, sub_take)?;
                    sub_done += sub_take;
                    continue;
                }
                self.filter_vector_block_f32(
                    stream,
                    info,
                    rule,
                    op,
                    info.in_vector + sub_done as u16,
                    sub_take,
                    row_offset,
                    &mut tile,
                    unsorted_scratch,
                    selection,
                )?;
                sub_done += sub_take;
            }
            done += vector_take;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "inner ALP FLOAT vector sub-block filter over reusable stack tile"
    )]
    fn filter_vector_block_f32(
        &mut self,
        stream: &[u8],
        info: AlpVectorInfo,
        rule: VectorDeltaRule<u32>,
        op: FloatCompareOp<f32>,
        in_vector: u16,
        sub_take: u32,
        row_offset: u32,
        tile: &mut [u32; FILTER_TILE_LEN],
        unsorted_scratch: &mut Vec<u32>,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(), AlpError> {
        let mut match_mask = [0_u8; 32];
        match rule {
            VectorDeltaRule::AllFalse => {}
            VectorDeltaRule::AllTrue => {
                let byte_count = (sub_take as usize).div_ceil(8);
                match_mask[..byte_count].fill(0xFF);
            }
            VectorDeltaRule::InRange { low, high } => eval_deltas_u32_in_range(
                &self.decoder,
                stream,
                in_vector,
                sub_take as usize,
                low,
                high,
                tile,
                &mut match_mask,
            )?,
            VectorDeltaRule::OutsideRange { low, high } => eval_deltas_u32_outside_range(
                &self.decoder,
                stream,
                in_vector,
                sub_take as usize,
                low,
                high,
                tile,
                &mut match_mask,
            )?,
        }
        if info.exception_count > 0 {
            self.decoder.for_each_active_exception::<4>(
                stream,
                in_vector,
                sub_take as u16,
                unsorted_scratch,
                |rel_pos, raw| {
                    set_mask_bit(&mut match_mask, rel_pos, op.eval(f32::from_le_bytes(raw)));
                },
            )?;
        }
        selection.and_range(row_offset, &match_mask, 0, sub_take);
        self.decoder.advance_active_vector(sub_take as u16);
        Ok(())
    }

    fn filter_dense_f64(
        &mut self,
        stream: &[u8],
        op: FloatCompareOp<f64>,
        unsorted_scratch: &mut Vec<u32>,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(), AlpError> {
        let total = selection.row_count();
        if total > self.decoder.elements_left() {
            return Err(AlpError::ValueCount {
                value_count: self.decoder.value_count(),
                read: u64::from(self.decoder.value_count() - self.decoder.elements_left())
                    + u64::from(total),
            });
        }
        let mut tile = [0_u64; FILTER_TILE_LEN];
        let mut done = 0_u32;
        while done < total {
            let info = self.decoder.ensure_active_vector(stream)?;
            let vector_take = (total - done).min(u32::from(info.vector_left));
            if !selection.any_selected_in(done, vector_take) {
                self.decoder.skip(stream, vector_take)?;
                done += vector_take;
                continue;
            }
            let Some(rule) = resolve_delta_rule_f64(info, op) else {
                self.filter_decoded_f64(
                    stream,
                    op,
                    vector_take,
                    done,
                    unsorted_scratch,
                    selection,
                )?;
                done += vector_take;
                continue;
            };
            if info.exception_count == 0 {
                match rule {
                    VectorDeltaRule::AllFalse => {
                        selection.fill_range(done, vector_take, false);
                        self.decoder.advance_active_vector(vector_take as u16);
                        done += vector_take;
                        continue;
                    }
                    VectorDeltaRule::AllTrue => {
                        self.decoder.advance_active_vector(vector_take as u16);
                        done += vector_take;
                        continue;
                    }
                    VectorDeltaRule::InRange { .. } | VectorDeltaRule::OutsideRange { .. } => {}
                }
            }
            let mut sub_done = 0_u32;
            while sub_done < vector_take {
                let sub_take = (vector_take - sub_done).min(FILTER_BLOCK_ROWS);
                let row_offset = done + sub_done;
                if !selection.any_selected_in(row_offset, sub_take) {
                    self.decoder.skip(stream, sub_take)?;
                    sub_done += sub_take;
                    continue;
                }
                self.filter_vector_block_f64(
                    stream,
                    info,
                    rule,
                    op,
                    info.in_vector + sub_done as u16,
                    sub_take,
                    row_offset,
                    &mut tile,
                    unsorted_scratch,
                    selection,
                )?;
                sub_done += sub_take;
            }
            done += vector_take;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "inner ALP DOUBLE vector sub-block filter over reusable stack tile"
    )]
    fn filter_vector_block_f64(
        &mut self,
        stream: &[u8],
        info: AlpVectorInfo,
        rule: VectorDeltaRule<u64>,
        op: FloatCompareOp<f64>,
        in_vector: u16,
        sub_take: u32,
        row_offset: u32,
        tile: &mut [u64; FILTER_TILE_LEN],
        unsorted_scratch: &mut Vec<u32>,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(), AlpError> {
        let mut match_mask = [0_u8; 32];
        match rule {
            VectorDeltaRule::AllFalse => {}
            VectorDeltaRule::AllTrue => {
                let byte_count = (sub_take as usize).div_ceil(8);
                match_mask[..byte_count].fill(0xFF);
            }
            VectorDeltaRule::InRange { low, high } => eval_deltas_u64_in_range(
                &self.decoder,
                stream,
                in_vector,
                sub_take as usize,
                low,
                high,
                tile,
                &mut match_mask,
            )?,
            VectorDeltaRule::OutsideRange { low, high } => eval_deltas_u64_outside_range(
                &self.decoder,
                stream,
                in_vector,
                sub_take as usize,
                low,
                high,
                tile,
                &mut match_mask,
            )?,
        }
        if info.exception_count > 0 {
            self.decoder.for_each_active_exception::<8>(
                stream,
                in_vector,
                sub_take as u16,
                unsorted_scratch,
                |rel_pos, raw| {
                    set_mask_bit(&mut match_mask, rel_pos, op.eval(f64::from_le_bytes(raw)));
                },
            )?;
        }
        selection.and_range(row_offset, &match_mask, 0, sub_take);
        self.decoder.advance_active_vector(sub_take as u16);
        Ok(())
    }

    /// Fallback for rare wrapping-`frame_of_reference` `FLOAT` vectors where `for + delta`
    /// wraps across `i32::MAX`.
    fn filter_decoded_f32(
        &mut self,
        stream: &[u8],
        op: FloatCompareOp<f32>,
        count: u32,
        base_offset: u32,
        unsorted_scratch: &mut Vec<u32>,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(), AlpError> {
        let mut buf = [0_u8; FILTER_BLOCK_ROWS as usize * 4];
        let mut done = 0_u32;
        while done < count {
            let take = (count - done).min(FILTER_BLOCK_ROWS);
            let dst = &mut buf[..take as usize * 4];
            self.decoder.decode(stream, dst, unsorted_scratch)?;
            let mut match_mask = [0_u8; 32];
            for (idx, chunk) in dst.as_chunks::<4>().0.iter().enumerate() {
                set_mask_bit(&mut match_mask, idx, op.eval(f32::from_le_bytes(*chunk)));
            }
            selection.and_range(base_offset + done, &match_mask, 0, take);
            done += take;
        }
        Ok(())
    }

    /// Fallback for rare wrapping-`frame_of_reference` `DOUBLE` vectors where `for + delta`
    /// wraps across `i64::MAX`.
    fn filter_decoded_f64(
        &mut self,
        stream: &[u8],
        op: FloatCompareOp<f64>,
        count: u32,
        base_offset: u32,
        unsorted_scratch: &mut Vec<u32>,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(), AlpError> {
        let mut buf = [0_u8; FILTER_BLOCK_ROWS as usize * 8];
        let mut done = 0_u32;
        while done < count {
            let take = (count - done).min(FILTER_BLOCK_ROWS);
            let dst = &mut buf[..take as usize * 8];
            self.decoder.decode(stream, dst, unsorted_scratch)?;
            let mut match_mask = [0_u8; 32];
            for (idx, chunk) in dst.as_chunks::<8>().0.iter().enumerate() {
                set_mask_bit(&mut match_mask, idx, op.eval(f64::from_le_bytes(*chunk)));
            }
            selection.and_range(base_offset + done, &match_mask, 0, take);
            done += take;
        }
        Ok(())
    }
}

#[inline]
fn set_mask_bit(mask: &mut [u8; 32], bit_index: usize, value: bool) {
    let byte = &mut mask[bit_index >> 3];
    let bit = 1_u8 << (bit_index & 7);
    if value {
        *byte |= bit;
    } else {
        *byte &= !bit;
    }
}

/// Computes the exact [`VectorDeltaRule`] over `0..=max_delta` for a `FLOAT` vector, or
/// returns `None` if `frame_of_reference + max_delta` wraps across `i32::MAX`.
fn resolve_delta_rule_f32(
    info: AlpVectorInfo,
    op: FloatCompareOp<f32>,
) -> Option<VectorDeltaRule<u32>> {
    let max_delta = if info.bit_width == 32 {
        u32::MAX
    } else {
        (1_u32 << info.bit_width) - 1
    };
    let for_signed = (info.frame_of_reference as u32).cast_signed();
    for_signed.checked_add_unsigned(max_delta)?;
    let decode = |d: u32| decode_f32_delta(d, info);
    Some(resolve_monotonic_rule_u32(max_delta, op, decode))
}

/// Computes the exact [`VectorDeltaRule`] over `0..=max_delta` for a `DOUBLE` vector, or
/// returns `None` if `frame_of_reference + max_delta` wraps across `i64::MAX`.
fn resolve_delta_rule_f64(
    info: AlpVectorInfo,
    op: FloatCompareOp<f64>,
) -> Option<VectorDeltaRule<u64>> {
    let max_delta = if info.bit_width == 64 {
        u64::MAX
    } else {
        (1_u64 << info.bit_width) - 1
    };
    let for_signed = info.frame_of_reference.cast_signed();
    for_signed.checked_add_unsigned(max_delta)?;
    let decode = |d: u64| decode_f64_delta(d, info);
    Some(resolve_monotonic_rule_u64(max_delta, op, decode))
}

fn first_delta_u32(max_delta: u32, pred: impl Fn(u32) -> bool) -> Option<u32> {
    if !pred(max_delta) {
        return None;
    }
    if pred(0) {
        return Some(0);
    }
    let mut low = 0_u32;
    let mut high = max_delta;
    while low < high {
        let mid = low + (high - low) / 2;
        if pred(mid) {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    Some(low)
}

fn first_delta_u64(max_delta: u64, pred: impl Fn(u64) -> bool) -> Option<u64> {
    if !pred(max_delta) {
        return None;
    }
    if pred(0) {
        return Some(0);
    }
    let mut low = 0_u64;
    let mut high = max_delta;
    while low < high {
        let mid = low + (high - low) / 2;
        if pred(mid) {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    Some(low)
}

fn resolve_monotonic_rule_u32(
    max_delta: u32,
    op: FloatCompareOp<f32>,
    decode: impl Fn(u32) -> f32,
) -> VectorDeltaRule<u32> {
    match op {
        FloatCompareOp::Eq(target) => {
            let Some(low) = first_delta_u32(max_delta, |d| decode(d) >= target) else {
                return VectorDeltaRule::AllFalse;
            };
            let high = match first_delta_u32(max_delta, |d| decode(d) > target) {
                Some(0) => return VectorDeltaRule::AllFalse,
                Some(h) => h - 1,
                None => max_delta,
            };
            if low > high {
                VectorDeltaRule::AllFalse
            } else if low == 0 && high == max_delta {
                VectorDeltaRule::AllTrue
            } else {
                VectorDeltaRule::InRange { low, high }
            }
        }
        FloatCompareOp::NotEq(target) => {
            match resolve_monotonic_rule_u32(max_delta, FloatCompareOp::Eq(target), decode) {
                VectorDeltaRule::AllFalse => VectorDeltaRule::AllTrue,
                VectorDeltaRule::AllTrue => VectorDeltaRule::AllFalse,
                VectorDeltaRule::InRange { low, high } => {
                    VectorDeltaRule::OutsideRange { low, high }
                }
                VectorDeltaRule::OutsideRange { low, high } => {
                    VectorDeltaRule::InRange { low, high }
                }
            }
        }
        FloatCompareOp::Lt(target) => match first_delta_u32(max_delta, |d| decode(d) >= target) {
            Some(0) => VectorDeltaRule::AllFalse,
            Some(high_excl) => VectorDeltaRule::InRange {
                low: 0,
                high: high_excl - 1,
            },
            None => VectorDeltaRule::AllTrue,
        },
        FloatCompareOp::LtEq(target) => match first_delta_u32(max_delta, |d| decode(d) > target) {
            Some(0) => VectorDeltaRule::AllFalse,
            Some(high_excl) => VectorDeltaRule::InRange {
                low: 0,
                high: high_excl - 1,
            },
            None => VectorDeltaRule::AllTrue,
        },
        FloatCompareOp::Gt(target) => match first_delta_u32(max_delta, |d| decode(d) > target) {
            None => VectorDeltaRule::AllFalse,
            Some(0) => VectorDeltaRule::AllTrue,
            Some(low) => VectorDeltaRule::InRange {
                low,
                high: max_delta,
            },
        },
        FloatCompareOp::GtEq(target) => match first_delta_u32(max_delta, |d| decode(d) >= target) {
            None => VectorDeltaRule::AllFalse,
            Some(0) => VectorDeltaRule::AllTrue,
            Some(low) => VectorDeltaRule::InRange {
                low,
                high: max_delta,
            },
        },
        FloatCompareOp::Between {
            low: lo_f,
            high: hi_f,
        } => {
            let Some(low) = first_delta_u32(max_delta, |d| decode(d) >= lo_f) else {
                return VectorDeltaRule::AllFalse;
            };
            let high = match first_delta_u32(max_delta, |d| decode(d) > hi_f) {
                Some(0) => return VectorDeltaRule::AllFalse,
                Some(h) => h - 1,
                None => max_delta,
            };
            if low > high {
                VectorDeltaRule::AllFalse
            } else if low == 0 && high == max_delta {
                VectorDeltaRule::AllTrue
            } else {
                VectorDeltaRule::InRange { low, high }
            }
        }
    }
}

fn resolve_monotonic_rule_u64(
    max_delta: u64,
    op: FloatCompareOp<f64>,
    decode: impl Fn(u64) -> f64,
) -> VectorDeltaRule<u64> {
    match op {
        FloatCompareOp::Eq(target) => {
            let Some(low) = first_delta_u64(max_delta, |d| decode(d) >= target) else {
                return VectorDeltaRule::AllFalse;
            };
            let high = match first_delta_u64(max_delta, |d| decode(d) > target) {
                Some(0) => return VectorDeltaRule::AllFalse,
                Some(h) => h - 1,
                None => max_delta,
            };
            if low > high {
                VectorDeltaRule::AllFalse
            } else if low == 0 && high == max_delta {
                VectorDeltaRule::AllTrue
            } else {
                VectorDeltaRule::InRange { low, high }
            }
        }
        FloatCompareOp::NotEq(target) => {
            match resolve_monotonic_rule_u64(max_delta, FloatCompareOp::Eq(target), decode) {
                VectorDeltaRule::AllFalse => VectorDeltaRule::AllTrue,
                VectorDeltaRule::AllTrue => VectorDeltaRule::AllFalse,
                VectorDeltaRule::InRange { low, high } => {
                    VectorDeltaRule::OutsideRange { low, high }
                }
                VectorDeltaRule::OutsideRange { low, high } => {
                    VectorDeltaRule::InRange { low, high }
                }
            }
        }
        FloatCompareOp::Lt(target) => match first_delta_u64(max_delta, |d| decode(d) >= target) {
            Some(0) => VectorDeltaRule::AllFalse,
            Some(high_excl) => VectorDeltaRule::InRange {
                low: 0,
                high: high_excl - 1,
            },
            None => VectorDeltaRule::AllTrue,
        },
        FloatCompareOp::LtEq(target) => match first_delta_u64(max_delta, |d| decode(d) > target) {
            Some(0) => VectorDeltaRule::AllFalse,
            Some(high_excl) => VectorDeltaRule::InRange {
                low: 0,
                high: high_excl - 1,
            },
            None => VectorDeltaRule::AllTrue,
        },
        FloatCompareOp::Gt(target) => match first_delta_u64(max_delta, |d| decode(d) > target) {
            None => VectorDeltaRule::AllFalse,
            Some(0) => VectorDeltaRule::AllTrue,
            Some(low) => VectorDeltaRule::InRange {
                low,
                high: max_delta,
            },
        },
        FloatCompareOp::GtEq(target) => match first_delta_u64(max_delta, |d| decode(d) >= target) {
            None => VectorDeltaRule::AllFalse,
            Some(0) => VectorDeltaRule::AllTrue,
            Some(low) => VectorDeltaRule::InRange {
                low,
                high: max_delta,
            },
        },
        FloatCompareOp::Between {
            low: lo_f,
            high: hi_f,
        } => {
            let Some(low) = first_delta_u64(max_delta, |d| decode(d) >= lo_f) else {
                return VectorDeltaRule::AllFalse;
            };
            let high = match first_delta_u64(max_delta, |d| decode(d) > hi_f) {
                Some(0) => return VectorDeltaRule::AllFalse,
                Some(h) => h - 1,
                None => max_delta,
            };
            if low > high {
                VectorDeltaRule::AllFalse
            } else if low == 0 && high == max_delta {
                VectorDeltaRule::AllTrue
            } else {
                VectorDeltaRule::InRange { low, high }
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "tight inner ALP integer-space delta filter over stack tile"
)]
fn eval_deltas_u32_in_range(
    decoder: &AlpDecoder,
    stream: &[u8],
    in_vector: u16,
    count: usize,
    low: u32,
    high: u32,
    tile: &mut [u32; FILTER_TILE_LEN],
    match_mask: &mut [u8; 32],
) -> Result<(), AlpError> {
    let mut done = 0_usize;
    while done < count {
        let take = (count - done).min(FILTER_TILE_LEN);
        decoder.unpack_active_deltas_u32(stream, in_vector + done as u16, &mut tile[..take])?;
        pack_delta_matches_u32(&tile[..take], done, |d| d >= low && d <= high, match_mask);
        done += take;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "tight inner ALP integer-space delta filter over stack tile"
)]
fn eval_deltas_u32_outside_range(
    decoder: &AlpDecoder,
    stream: &[u8],
    in_vector: u16,
    count: usize,
    low: u32,
    high: u32,
    tile: &mut [u32; FILTER_TILE_LEN],
    match_mask: &mut [u8; 32],
) -> Result<(), AlpError> {
    let mut done = 0_usize;
    while done < count {
        let take = (count - done).min(FILTER_TILE_LEN);
        decoder.unpack_active_deltas_u32(stream, in_vector + done as u16, &mut tile[..take])?;
        pack_delta_matches_u32(&tile[..take], done, |d| d < low || d > high, match_mask);
        done += take;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "tight inner ALP integer-space delta filter over stack tile"
)]
fn eval_deltas_u64_in_range(
    decoder: &AlpDecoder,
    stream: &[u8],
    in_vector: u16,
    count: usize,
    low: u64,
    high: u64,
    tile: &mut [u64; FILTER_TILE_LEN],
    match_mask: &mut [u8; 32],
) -> Result<(), AlpError> {
    let mut done = 0_usize;
    while done < count {
        let take = (count - done).min(FILTER_TILE_LEN);
        decoder.unpack_active_deltas_u64(stream, in_vector + done as u16, &mut tile[..take])?;
        pack_delta_matches_u64(&tile[..take], done, |d| d >= low && d <= high, match_mask);
        done += take;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "tight inner ALP integer-space delta filter over stack tile"
)]
fn eval_deltas_u64_outside_range(
    decoder: &AlpDecoder,
    stream: &[u8],
    in_vector: u16,
    count: usize,
    low: u64,
    high: u64,
    tile: &mut [u64; FILTER_TILE_LEN],
    match_mask: &mut [u8; 32],
) -> Result<(), AlpError> {
    let mut done = 0_usize;
    while done < count {
        let take = (count - done).min(FILTER_TILE_LEN);
        decoder.unpack_active_deltas_u64(stream, in_vector + done as u16, &mut tile[..take])?;
        pack_delta_matches_u64(&tile[..take], done, |d| d < low || d > high, match_mask);
        done += take;
    }
    Ok(())
}

#[inline]
fn pack_delta_matches_u32(
    deltas: &[u32],
    bit_offset: usize,
    pred: impl Fn(u32) -> bool,
    match_mask: &mut [u8; 32],
) {
    debug_assert_eq!(bit_offset & 7, 0);
    let mut offset = 0_usize;
    while offset < deltas.len() {
        let take = (deltas.len() - offset).min(8);
        let mut byte = 0_u8;
        for bit in 0..take {
            byte |= u8::from(pred(deltas[offset + bit])) << bit;
        }
        match_mask[(bit_offset + offset) >> 3] = byte;
        offset += take;
    }
}

#[inline]
fn pack_delta_matches_u64(
    deltas: &[u64],
    bit_offset: usize,
    pred: impl Fn(u64) -> bool,
    match_mask: &mut [u8; 32],
) {
    debug_assert_eq!(bit_offset & 7, 0);
    let mut offset = 0_usize;
    while offset < deltas.len() {
        let take = (deltas.len() - offset).min(8);
        let mut byte = 0_u8;
        for bit in 0..take {
            byte |= u8::from(pred(deltas[offset + bit])) << bit;
        }
        match_mask[(bit_offset + offset) >> 3] = byte;
        offset += take;
    }
}
