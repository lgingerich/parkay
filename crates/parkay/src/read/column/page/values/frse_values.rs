//! `FRSE` `BYTE_ARRAY` page cursor: header checks, O(1) skipping, range decoding into
//! Arrow offset/view buffers, and compressed-domain predicate pushdown via
//! [`FrseDecoder`].

use crate::encoding::frse_codec::{FrseDecoder, FrseScratch};
use crate::errors::{FrseError, PageReadError};
use crate::read::column::layout::byte_array::{ByteArrayDecoded, decode_byte_array_slots};
use crate::read::column::layout::{
    DenseByteArrays, PageValues, SlotValidity, Step, ValuesTarget, check_header_value_count,
};
use crate::read::column::predicate::BytesPredicate;
use crate::read::column::selection::RowSelectionMut;

/// Where an `FRSE` page's reads are in its values section, and whether UTF-8 validation
/// applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::read::column::page) struct FrseCursor {
    decoder: FrseDecoder,
    validate_utf8: bool,
}

impl FrseCursor {
    /// A cursor at the first value of `section`, the values section of a page of
    /// `page_entry_count` entries holding `page_values`. Validates the compact FRSE
    /// header and checks its row count against what the levels tell of the page's values.
    pub(super) fn begin(
        section: &[u8],
        validate_utf8: bool,
        page_values: PageValues,
        page_entry_count: u32,
    ) -> Result<Self, PageReadError> {
        let decoder = FrseDecoder::new(section)?;
        check_header_value_count(
            decoder.value_count(),
            page_values,
            page_entry_count,
            |value_count, read| PageReadError::Frse(FrseError::ValueCount { value_count, read }),
        )?;
        Ok(Self {
            decoder,
            validate_utf8,
        })
    }

    /// Passes over `value_count` values in O(1) time without decoding or decompressing.
    pub(super) const fn skip(&mut self, value_count: u32) -> Result<(), PageReadError> {
        match self.decoder.skip(value_count) {
            Ok(()) => Ok(()),
            Err(err) => Err(PageReadError::Frse(err)),
        }
    }

    /// Evaluates `bytes_pred` directly on the FRSE compressed block without materializing
    /// strings into Arrow buffers.
    pub(super) fn eval_byte_arrays(
        &mut self,
        section: &[u8],
        bytes_pred: BytesPredicate<'_>,
        precollected_in: &[&[u8]],
        scratch: &mut FrseScratch,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(), PageReadError> {
        let count = selection.row_count();
        bytes_pred.with_frse_filter_op(precollected_in, |op| {
            self.decoder
                .eval(section, op, selection.bits_mut(), count, scratch)
        })?;
        Ok(())
    }

    /// Checks, at the page's last entry, that its entries consumed every value in the
    /// FRSE block.
    pub(super) const fn check_page_end(self) -> Result<(), PageReadError> {
        match self.decoder.check_values_read() {
            Ok(()) => Ok(()),
            Err(err) => Err(PageReadError::Frse(err)),
        }
    }

    /// Decodes one step's slots from `section` into `target` (supporting `Offsets32`,
    /// `Offsets64`, and `View` layouts, nullable and non-nullable), and moves past them.
    pub(super) fn decode_step(
        &mut self,
        section: &[u8],
        slot_validity: SlotValidity<'_>,
        target: ValuesTarget<'_>,
        scratch: &mut FrseScratch,
    ) -> Result<Step, PageReadError> {
        decode_byte_array_slots(slot_validity, target, self.validate_utf8, |output| {
            let decoded = self.decoder.decode_range(
                section,
                output.values,
                output.offsets,
                output.base_offset,
                scratch,
            )?;
            let byte_decoded = ByteArrayDecoded {
                value_count: decoded.value_count,
                src_consumed: 0,
                dst_written: decoded.dst_written,
                next_value_size: decoded.next_value_size,
            };
            DenseByteArrays::new(byte_decoded, || {
                self.decoder
                    .value_size_left(section, scratch)
                    .map_err(PageReadError::Frse)
            })
        })
    }
}
