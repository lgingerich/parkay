//! `ALP` `FLOAT` and `DOUBLE` values.

use crate::column::errors::DecodeError;
use crate::column::layout::blocks::decode_nullable_fixed_blocks;
use crate::column::layout::{
    PageValues, RowValidity, Step, Target, check_header_value_count, values_size_error,
};
use crate::encoding::alp::{AlpDecoder, AlpValueType};
use crate::errors::AlpError;

/// Where an `ALP` page's reads are in its values section: the section's decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::column::page) struct AlpCursor {
    decoder: AlpDecoder,
}

impl AlpCursor {
    /// A cursor at the first value of `stream`, the values section of a page of
    /// `page_value_count` rows holding `page_values`, whose header is checked here, and its
    /// element count against what the levels tell of the page's values.
    ///
    /// An all-null page holds no values and may store either an empty values section or
    /// the 7-byte header with `num_elements == 0`.
    pub(super) fn begin(
        stream: &[u8],
        value_type: AlpValueType,
        page_values: PageValues,
        page_value_count: u32,
    ) -> Result<Self, DecodeError> {
        let decoder = AlpDecoder::new(stream, value_type)?;
        check_header_value_count(
            decoder.value_count(),
            page_values,
            page_value_count,
            |value_count, read| DecodeError::Alp(AlpError::ValueCount { value_count, read }),
        )?;
        Ok(Self { decoder })
    }

    /// Passes over `valid_count` values of `stream`, the page's values section.
    pub(super) fn skip(&mut self, stream: &[u8], valid_count: u32) -> Result<(), DecodeError> {
        self.decoder.skip(stream, valid_count)?;
        Ok(())
    }

    /// Checks, at the page's last row, that its rows read every value of `stream`, the
    /// values section of a page of `page_value_count` rows, and that no bytes follow the
    /// section.
    pub(super) fn check_page_end(
        self,
        stream: &[u8],
        page_value_count: u32,
    ) -> Result<(), DecodeError> {
        self.decoder.check_values_read()?;
        let size_read = self.decoder.size_read();
        if size_read < stream.len() as u64 {
            return Err(values_size_error(page_value_count, size_read, stream));
        }
        Ok(())
    }

    /// Decodes one step's rows from `stream`, the page's values section, into `target`,
    /// whose values hold exactly the step's rows as little-endian floats, and moves past
    /// the step's values.
    pub(super) fn decode_step(
        &mut self,
        stream: &[u8],
        row_validity: RowValidity<'_>,
        target: Target<'_, '_>,
    ) -> Result<Step, DecodeError> {
        let row_count = target.row_count;
        let dst = target.values;
        debug_assert_eq!(
            dst.len(),
            row_count as usize * self.decoder.value_type().value_size()
        );
        match self.decoder.value_type() {
            AlpValueType::Float => {
                decode_nullable_fixed_blocks::<4, AlpError>(row_validity, dst, |dense| {
                    self.decoder.decode(stream, dense)
                })?;
            }
            AlpValueType::Double => {
                decode_nullable_fixed_blocks::<8, AlpError>(row_validity, dst, |dense| {
                    self.decoder.decode(stream, dense)
                })?;
            }
        }
        let valid_count = row_validity.valid_count(row_count);
        Ok(Step::whole(row_count, valid_count, dst.len()))
    }
}
