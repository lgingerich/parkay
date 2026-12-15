//! `ALP` `FLOAT` and `DOUBLE` values: decoding, skipping, and compressed-domain
//! predicate evaluation (vector-level `O(1)` pruning, integer-space delta comparison,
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

/// Stack tile size (in elements) for integer-space delta unpacking during ALP evaluation.
const TILE_LEN: usize = 128;

/// Maximum rows per sub-block evaluated into a 32-byte (`256`-bit) stack match mask.
const BLOCK_ROWS: u32 = 256;

/// Compressed-domain predicate rule over a monotonic ALP vector's non-exception deltas
/// (`0..=max_delta`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VectorDeltaRule {
    /// Zero non-exception deltas match.
    AllFalse,
    /// Every non-exception delta matches.
    AllTrue,
    /// Non-exception delta `d` matches iff `low <= d && d <= high`.
    InRange { low: u64, high: u64 },
    /// Non-exception delta `d` matches iff `d < low || d > high`.
    OutsideRange { low: u64, high: u64 },
}

/// Sealed numeric lane trait unifying `FLOAT` (`f32`) and `DOUBLE` (`f64`) ALP pushdown.
trait AlpLane<const W: usize>: Copy + PartialOrd {
    type Delta: Copy + Default;

    fn max_delta(bit_width: u8) -> u64;
    fn is_monotonic(info: AlpVectorInfo, max_delta: u64) -> bool;
    fn decode_delta(delta: u64, info: AlpVectorInfo) -> Self;
    fn from_le_bytes(bytes: [u8; W]) -> Self;
    fn delta_as_u64(delta: Self::Delta) -> u64;
    fn unpack_deltas(
        decoder: &AlpDecoder,
        stream: &[u8],
        in_vector: u16,
        dst: &mut [Self::Delta],
    ) -> Result<(), AlpError>;
}

impl AlpLane<4> for f32 {
    type Delta = u32;

    #[inline]
    fn max_delta(bit_width: u8) -> u64 {
        if bit_width == 32 {
            u64::from(u32::MAX)
        } else {
            (1_u64 << bit_width) - 1
        }
    }

    #[inline]
    fn is_monotonic(info: AlpVectorInfo, max_delta: u64) -> bool {
        let for_signed = (info.frame_of_reference as u32).cast_signed();
        for_signed.checked_add_unsigned(max_delta as u32).is_some()
    }

    #[inline]
    fn decode_delta(delta: u64, info: AlpVectorInfo) -> Self {
        decode_f32_delta(delta as u32, info)
    }

    #[inline]
    fn from_le_bytes(bytes: [u8; 4]) -> Self {
        Self::from_le_bytes(bytes)
    }

    #[inline]
    fn delta_as_u64(delta: u32) -> u64 {
        u64::from(delta)
    }

    #[inline]
    fn unpack_deltas(
        decoder: &AlpDecoder,
        stream: &[u8],
        in_vector: u16,
        dst: &mut [u32],
    ) -> Result<(), AlpError> {
        decoder.unpack_active_deltas_u32(stream, in_vector, dst)
    }
}

impl AlpLane<8> for f64 {
    type Delta = u64;

    #[inline]
    fn max_delta(bit_width: u8) -> u64 {
        if bit_width == 64 {
            u64::MAX
        } else {
            (1_u64 << bit_width) - 1
        }
    }

    #[inline]
    fn is_monotonic(info: AlpVectorInfo, max_delta: u64) -> bool {
        let for_signed = info.frame_of_reference.cast_signed();
        for_signed.checked_add_unsigned(max_delta).is_some()
    }

    #[inline]
    fn decode_delta(delta: u64, info: AlpVectorInfo) -> Self {
        decode_f64_delta(delta, info)
    }

    #[inline]
    fn from_le_bytes(bytes: [u8; 8]) -> Self {
        Self::from_le_bytes(bytes)
    }

    #[inline]
    fn delta_as_u64(delta: u64) -> u64 {
        delta
    }

    #[inline]
    fn unpack_deltas(
        decoder: &AlpDecoder,
        stream: &[u8],
        in_vector: u16,
        dst: &mut [u64],
    ) -> Result<(), AlpError> {
        decoder.unpack_active_deltas_u64(stream, in_vector, dst)
    }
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

    /// Evaluates `predicate` over `selection.row_count()` dense (non-null) `ALP` values
    /// vector-by-vector: skips unselected vectors in `O(1)`, prunes/accepts uniform
    /// vectors in `O(1)`, compares mixed vectors in integer delta space, and patches raw
    /// IEEE-754 exceptions.
    pub(super) fn eval_predicate(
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
                self.eval_typed::<f32, 4>(stream, op, unsorted_scratch, selection)?;
            }
            AlpValueType::Double => {
                let Some(op) = predicate.as_double_compare_op() else {
                    debug_assert!(false, "ALP double pushdown requires FloatCompareOp<f64>");
                    return Ok(());
                };
                self.eval_typed::<f64, 8>(stream, op, unsorted_scratch, selection)?;
            }
        }
        Ok(())
    }

    fn eval_typed<L: AlpLane<W>, const W: usize>(
        &mut self,
        stream: &[u8],
        op: FloatCompareOp<L>,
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
        let mut tile = [L::Delta::default(); TILE_LEN];
        let mut done = 0_u32;
        while done < total {
            let info = self.decoder.ensure_active_vector(stream)?;
            let vector_take = (total - done).min(u32::from(info.vector_left));
            if !selection.any_selected_in(done, vector_take) {
                self.decoder.skip(stream, vector_take)?;
                done += vector_take;
                continue;
            }
            let Some(rule) = resolve_delta_rule::<L, W>(info, op) else {
                self.eval_decoded_fallback::<L, W>(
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
                let sub_take = (vector_take - sub_done).min(BLOCK_ROWS);
                let row_offset = done + sub_done;
                if !selection.any_selected_in(row_offset, sub_take) {
                    self.decoder.skip(stream, sub_take)?;
                    sub_done += sub_take;
                    continue;
                }
                self.eval_vector_block::<L, W>(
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
        reason = "inner ALP vector sub-block evaluator over reusable stack tile"
    )]
    fn eval_vector_block<L: AlpLane<W>, const W: usize>(
        &mut self,
        stream: &[u8],
        info: AlpVectorInfo,
        rule: VectorDeltaRule,
        op: FloatCompareOp<L>,
        in_vector: u16,
        sub_take: u32,
        row_offset: u32,
        tile: &mut [L::Delta; TILE_LEN],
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
            VectorDeltaRule::InRange { low, high } => eval_delta_tiles::<L, W>(
                &self.decoder,
                stream,
                in_vector,
                sub_take as usize,
                tile,
                |d| d >= low && d <= high,
                &mut match_mask,
            )?,
            VectorDeltaRule::OutsideRange { low, high } => eval_delta_tiles::<L, W>(
                &self.decoder,
                stream,
                in_vector,
                sub_take as usize,
                tile,
                |d| d < low || d > high,
                &mut match_mask,
            )?,
        }
        if info.exception_count > 0 {
            self.decoder.for_each_active_exception::<W>(
                stream,
                in_vector,
                sub_take as u16,
                unsorted_scratch,
                |rel_pos, raw| {
                    set_mask_bit(&mut match_mask, rel_pos, op.eval(L::from_le_bytes(raw)));
                },
            )?;
        }
        selection.and_range(row_offset, &match_mask, 0, sub_take);
        self.decoder.advance_active_vector(sub_take as u16);
        Ok(())
    }

    /// Fallback for rare wrapping-`frame_of_reference` vectors where `for + delta` wraps.
    fn eval_decoded_fallback<L: AlpLane<W>, const W: usize>(
        &mut self,
        stream: &[u8],
        op: FloatCompareOp<L>,
        count: u32,
        base_offset: u32,
        unsorted_scratch: &mut Vec<u32>,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(), AlpError> {
        let mut buf = [0_u8; BLOCK_ROWS as usize * 8];
        let mut done = 0_u32;
        while done < count {
            let take = (count - done).min(BLOCK_ROWS);
            let dst = &mut buf[..take as usize * W];
            self.decoder.decode(stream, dst, unsorted_scratch)?;
            let mut match_mask = [0_u8; 32];
            for (idx, chunk) in dst.as_chunks::<W>().0.iter().enumerate() {
                set_mask_bit(&mut match_mask, idx, op.eval(L::from_le_bytes(*chunk)));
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

/// Computes the exact [`VectorDeltaRule`] over `0..=max_delta` for a monotonic ALP
/// vector, or returns `None` when `frame_of_reference + max_delta` wraps.
fn resolve_delta_rule<L: AlpLane<W>, const W: usize>(
    info: AlpVectorInfo,
    op: FloatCompareOp<L>,
) -> Option<VectorDeltaRule> {
    let max_delta = L::max_delta(info.bit_width);
    if !L::is_monotonic(info, max_delta) {
        return None;
    }
    Some(resolve_monotonic_rule(max_delta, op, |d| {
        L::decode_delta(d, info)
    }))
}

fn first_delta(max_delta: u64, pred: impl Fn(u64) -> bool) -> Option<u64> {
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

fn resolve_monotonic_rule<L: Copy + PartialOrd>(
    max_delta: u64,
    op: FloatCompareOp<L>,
    decode: impl Fn(u64) -> L,
) -> VectorDeltaRule {
    match op {
        FloatCompareOp::Eq(target) => {
            let Some(low) = first_delta(max_delta, |d| decode(d) >= target) else {
                return VectorDeltaRule::AllFalse;
            };
            let high = match first_delta(max_delta, |d| decode(d) > target) {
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
            match resolve_monotonic_rule(max_delta, FloatCompareOp::Eq(target), decode) {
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
        FloatCompareOp::Lt(target) => match first_delta(max_delta, |d| decode(d) >= target) {
            Some(0) => VectorDeltaRule::AllFalse,
            Some(high_excl) => VectorDeltaRule::InRange {
                low: 0,
                high: high_excl - 1,
            },
            None => VectorDeltaRule::AllTrue,
        },
        FloatCompareOp::LtEq(target) => match first_delta(max_delta, |d| decode(d) > target) {
            Some(0) => VectorDeltaRule::AllFalse,
            Some(high_excl) => VectorDeltaRule::InRange {
                low: 0,
                high: high_excl - 1,
            },
            None => VectorDeltaRule::AllTrue,
        },
        FloatCompareOp::Gt(target) => match first_delta(max_delta, |d| decode(d) > target) {
            None => VectorDeltaRule::AllFalse,
            Some(0) => VectorDeltaRule::AllTrue,
            Some(low) => VectorDeltaRule::InRange {
                low,
                high: max_delta,
            },
        },
        FloatCompareOp::GtEq(target) => match first_delta(max_delta, |d| decode(d) >= target) {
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
            let Some(low) = first_delta(max_delta, |d| decode(d) >= lo_f) else {
                return VectorDeltaRule::AllFalse;
            };
            let high = match first_delta(max_delta, |d| decode(d) > hi_f) {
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

fn eval_delta_tiles<L: AlpLane<W>, const W: usize>(
    decoder: &AlpDecoder,
    stream: &[u8],
    in_vector: u16,
    count: usize,
    tile: &mut [L::Delta; TILE_LEN],
    pred: impl Fn(u64) -> bool,
    match_mask: &mut [u8; 32],
) -> Result<(), AlpError> {
    let mut done = 0_usize;
    while done < count {
        let take = (count - done).min(TILE_LEN);
        L::unpack_deltas(decoder, stream, in_vector + done as u16, &mut tile[..take])?;
        let mut offset = 0_usize;
        while offset < take {
            let octet = (take - offset).min(8);
            let mut byte = 0_u8;
            for bit in 0..octet {
                byte |= u8::from(pred(L::delta_as_u64(tile[offset + bit]))) << bit;
            }
            match_mask[(done + offset) >> 3] = byte;
            offset += octet;
        }
        done += take;
    }
    Ok(())
}
