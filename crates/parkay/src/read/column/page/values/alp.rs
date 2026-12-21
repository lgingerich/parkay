//! `ALP` `FLOAT` and `DOUBLE` page cursor: header checks, decoding, skipping, and
//! forwarding compressed-domain predicate evaluation to [`AlpDecoder`].

use crate::encoding::ScalarCompareOp;
use crate::encoding::alp::{AlpDecoder, AlpValueType};
use crate::errors::{AlpError, PageReadError};
use crate::read::column::layout::blocks::decode_nullable_fixed_blocks;
use crate::read::column::layout::{
    PageValues, SlotValidity, Step, ValuesTarget, check_header_value_count, values_size_error,
};
use crate::read::column::selection::RowSelectionMut;

/// Where an `ALP` page's reads are in its values section: the section's decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::read::column::page) struct AlpCursor {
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

    /// Evaluates a `FLOAT` comparison operator over `selection.row_count()` dense
    /// (non-null) `ALP` values via [`AlpDecoder::eval_f32`] or
    /// [`AlpDecoder::eval_f32_total`].
    pub(super) fn eval_f32(
        &mut self,
        stream: &[u8],
        op: ScalarCompareOp<f32>,
        total_order: bool,
        unsorted_scratch: &mut Vec<u32>,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(), PageReadError> {
        let count = selection.row_count();
        if total_order {
            self.decoder.eval_f32_total(
                stream,
                op,
                selection.bits_mut(),
                count,
                unsorted_scratch,
            )?;
        } else {
            self.decoder
                .eval_f32(stream, op, selection.bits_mut(), count, unsorted_scratch)?;
        }
        Ok(())
    }

    /// Evaluates a `DOUBLE` comparison operator over `selection.row_count()` dense
    /// (non-null) `ALP` values via [`AlpDecoder::eval_f64`] or
    /// [`AlpDecoder::eval_f64_total`].
    pub(super) fn eval_f64(
        &mut self,
        stream: &[u8],
        op: ScalarCompareOp<f64>,
        total_order: bool,
        unsorted_scratch: &mut Vec<u32>,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(), PageReadError> {
        let count = selection.row_count();
        if total_order {
            self.decoder.eval_f64_total(
                stream,
                op,
                selection.bits_mut(),
                count,
                unsorted_scratch,
            )?;
        } else {
            self.decoder
                .eval_f64(stream, op, selection.bits_mut(), count, unsorted_scratch)?;
        }
        Ok(())
    }
}
