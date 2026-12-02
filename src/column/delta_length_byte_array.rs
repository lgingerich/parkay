//! Decoding `DELTA_LENGTH_BYTE_ARRAY` pages of `BYTE_ARRAY` values, as stored or
//! converted to 16- or 32-byte little-endian decimals: one step's rows from a page's
//! values section, which the kernel's [`DeltaLengthByteArrayDecoder`] decodes or passes
//! over.
//!
//! When the page is prepared, the lengths header is checked against the page's levels and
//! the end of the lengths stream is found without unpacking any length. Each step decodes
//! a block of lengths into offsets and copies the step's value bytes in one slice copy.

use super::chunk::DecimalWidth;
use super::conversion::decode_converted_rows;
use super::delta_binary_packed::check_header_value_count;
use super::errors::PageDecodeError;
use super::page::{DenseByteArrays, RowValidity, Step, Target, decode_byte_array_rows};
use super::plain::check_values_read;
use crate::kernel::{DeltaLengthByteArrayDecoder, PageLevels};

/// What a `DELTA_LENGTH_BYTE_ARRAY` page decodes to, settled when its header is parsed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DeltaLengthValues {
    /// Variable-width byte arrays (Arrow `Binary` or `Utf8`).
    ByteArray { validate_utf8: bool },
    /// Big-endian two's-complement decimals in a `BYTE_ARRAY`, converted to 16- or
    /// 32-byte little-endian integers.
    Decimal(DecimalWidth),
}

/// Where a `DELTA_LENGTH_BYTE_ARRAY` page's reads are in its values section, and what
/// they decode to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DeltaLengthCursor {
    decoder: DeltaLengthByteArrayDecoder,
    values: DeltaLengthValues,
}

impl DeltaLengthCursor {
    /// A cursor at the first value of `section`, the values section of a page of
    /// `page_value_count` rows with `levels`, that decodes to `values`. The lengths
    /// header's value count is checked against what the levels tell of the page's values.
    ///
    /// The section of a page of nothing but nulls holds no values, and may be empty.
    pub(super) fn begin(
        section: &[u8],
        values: DeltaLengthValues,
        levels: &PageLevels,
        page_value_count: u32,
    ) -> Result<Self, PageDecodeError> {
        let decoder = DeltaLengthByteArrayDecoder::new(section)?;
        check_header_value_count(decoder.lengths(), levels, page_value_count)?;
        Ok(Self { decoder, values })
    }

    /// Passes over `valid_count` values of `section` without reading their bytes.
    pub(super) fn skip(&mut self, section: &[u8], valid_count: u32) -> Result<(), PageDecodeError> {
        self.decoder.skip(section, valid_count)?;
        Ok(())
    }

    /// Checks, at the page's last row, that its rows read every length and every value
    /// byte of `section`, the values section of a page of `page_value_count` rows.
    pub(super) fn check_page_end(
        self,
        section: &[u8],
        page_value_count: u32,
    ) -> Result<(), PageDecodeError> {
        self.decoder.lengths().check_values_read()?;
        let size_read = u64::from(self.decoder.size_read());
        check_values_read(size_read, section, page_value_count)?;
        Ok(())
    }

    /// Decodes one step's rows from `section` into `target`, and moves past their values.
    pub(super) fn decode_step(
        &mut self,
        section: &[u8],
        row_validity: RowValidity<'_>,
        target: Target<'_>,
    ) -> Result<Step, PageDecodeError> {
        match self.values {
            DeltaLengthValues::ByteArray { validate_utf8 } => {
                decode_byte_array_rows(row_validity, target, validate_utf8, |output| {
                    let decoded = self.decoder.decode_byte_arrays(section, output)?;
                    // Every value's bytes are in the section, back to back.
                    DenseByteArrays::new(decoded, || Ok(self.decoder.value_size_left(section)))
                })
            }
            DeltaLengthValues::Decimal(output) => {
                let row_count = target.row_count;
                let dst = target.values;
                decode_converted_rows(output.value_width(), row_validity, dst, |dense| {
                    match output {
                        DecimalWidth::Sixteen => self.decoder.decode_decimals_128(section, dense),
                        DecimalWidth::ThirtyTwo => self.decoder.decode_decimals_256(section, dense),
                    }?;
                    Ok(())
                })?;
                let valid_count = row_validity.valid_count(row_count);
                Ok(Step::whole(row_count, valid_count, dst.len()))
            }
        }
    }
}
