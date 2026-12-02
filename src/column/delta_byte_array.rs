//! Decoding `DELTA_BYTE_ARRAY` (prefix-encoded) pages of `BYTE_ARRAY` and
//! `FIXED_LEN_BYTE_ARRAY` values, as stored or converted to 16- or 32-byte little-endian
//! decimals: one step's rows from a page's values section, which the kernel's
//! [`DeltaByteArrayDecoder`] decodes or passes over.
//!
//! When the page is prepared, both length headers are checked against each other and the
//! page's levels, and both streams' ends are found without unpacking any length.
//!
//! Each value is built on the one before it, which a step or skip ends on and the next
//! begins from, so the value before the next is kept between calls. It and the decoder
//! are the reader's ([`DeltaByteArrayState`]), not the page's: the value's buffer is
//! reused from page to page, and the decoder, twice a `DELTA_BINARY_PACKED` stream's,
//! would grow every page the reader starts.

use super::chunk::{DecimalWidth, ValueWidth};
use super::conversion::decode_converted_rows;
use super::delta_binary_packed::check_header_value_count;
use super::dense_blocks::decode_dense_blocks;
use super::errors::PageDecodeError;
use super::page::{DenseByteArrays, RowValidity, Step, Target, decode_byte_array_rows};
use super::plain::check_values_read;
use crate::kernel::{
    DeltaByteArrayDecoder, PageLevels, ValidityWindow, spread_values_width_in_place,
};

/// What a `DELTA_BYTE_ARRAY` page decodes to, settled when its header is parsed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DeltaByteArrayValues {
    /// Variable-width byte arrays (Arrow `Binary` or `Utf8`).
    ByteArray { validate_utf8: bool },
    /// Fixed-width byte arrays (`FIXED_LEN_BYTE_ARRAY(W)`), written as stored.
    Fixed(ValueWidth),
    /// Big-endian two's-complement decimals in a `BYTE_ARRAY`, converted to 16- or
    /// 32-byte little-endian integers.
    DecimalFromByteArray(DecimalWidth),
    /// Big-endian two's-complement decimals in a `FIXED_LEN_BYTE_ARRAY(stored_width)`,
    /// converted to 16- or 32-byte little-endian integers.
    DecimalFromFixed {
        stored_width: ValueWidth,
        output: DecimalWidth,
    },
}

impl DeltaByteArrayValues {
    /// The width every value must have, or `None` for a `BYTE_ARRAY`'s.
    const fn fixed_width(self) -> Option<u32> {
        match self {
            Self::Fixed(width)
            | Self::DecimalFromFixed {
                stored_width: width,
                ..
            } => Some(width.bytes()),
            Self::ByteArray { .. } | Self::DecimalFromByteArray(_) => None,
        }
    }
}

/// The reader's state for its `DELTA_BYTE_ARRAY` pages: the decoder of the page it is in,
/// and the value before its next.
#[derive(Debug, Default)]
pub(super) struct DeltaByteArrayState {
    decoder: DeltaByteArrayDecoder,
    /// The last value read or skipped in the page, empty before its first. Reused from
    /// page to page, so it allocates only for a value longer than any before.
    previous: Vec<u8>,
}

impl DeltaByteArrayState {
    /// Starts a page at the first value of `section`, the values section of a page of
    /// `page_value_count` rows with `levels`. Both length headers' value counts are
    /// checked: against each other, and against what the levels tell of the page's
    /// values.
    ///
    /// The section of a page of nothing but nulls holds no values, and may be empty.
    pub(super) fn begin(
        &mut self,
        section: &[u8],
        levels: &PageLevels,
        page_value_count: u32,
    ) -> Result<(), PageDecodeError> {
        let decoder = DeltaByteArrayDecoder::new(section)?;
        check_header_value_count(decoder.prefix_lengths(), levels, page_value_count)?;
        self.decoder = decoder;
        self.previous.clear();
        Ok(())
    }

    /// Passes over `valid_count` values of `section`, which decode to `values`, without
    /// writing them.
    pub(super) fn skip(
        &mut self,
        section: &[u8],
        values: DeltaByteArrayValues,
        valid_count: u32,
    ) -> Result<(), PageDecodeError> {
        let fixed_width = values.fixed_width();
        self.decoder
            .skip(section, &mut self.previous, fixed_width, valid_count)?;
        Ok(())
    }

    /// Checks, at the page's last row, that its rows read every length and every suffix
    /// byte of `section`, the values section of a page of `page_value_count` rows.
    pub(super) fn check_page_end(
        &self,
        section: &[u8],
        page_value_count: u32,
    ) -> Result<(), PageDecodeError> {
        // The suffix lengths are read with the prefix lengths, a value at a time, and
        // their counts are the same.
        self.decoder.prefix_lengths().check_values_read()?;
        let size_read = u64::from(self.decoder.size_read());
        check_values_read(size_read, section, page_value_count)?;
        Ok(())
    }

    /// Decodes one step's rows from `section`, whose values decode to `values`, into
    /// `target`, and moves past their values.
    pub(super) fn decode_step(
        &mut self,
        section: &[u8],
        values: DeltaByteArrayValues,
        row_validity: RowValidity<'_>,
        target: Target<'_>,
    ) -> Result<Step, PageDecodeError> {
        match values {
            DeltaByteArrayValues::ByteArray { validate_utf8 } => {
                decode_byte_array_rows(row_validity, target, validate_utf8, |output| {
                    let decoded =
                        self.decoder
                            .decode_byte_arrays(section, &mut self.previous, output)?;
                    // A value's prefix is not among the bytes left in the section, so a
                    // full buffer decodes the prefix lengths left to say what the page
                    // needs.
                    DenseByteArrays::new(decoded, || Ok(self.decoder.value_size_left(section)?))
                })
            }
            DeltaByteArrayValues::Fixed(value_width) => {
                let row_count = target.row_count;
                let dst = target.values;
                self.decode_fixed_rows(section, value_width, row_validity, dst)?;
                let valid_count = row_validity.valid_count(row_count);
                Ok(Step::whole(row_count, valid_count, dst.len()))
            }
            DeltaByteArrayValues::DecimalFromByteArray(output) => {
                self.decode_decimal_step(section, output, None, row_validity, target)
            }
            DeltaByteArrayValues::DecimalFromFixed {
                stored_width,
                output,
            } => {
                let fixed_width = Some(stored_width.bytes());
                self.decode_decimal_step(section, output, fixed_width, row_validity, target)
            }
        }
    }

    /// Decodes one step of `FIXED_LEN_BYTE_ARRAY(value_width)` rows into `dst`. Rows with
    /// nulls have their values decoded at the tail of `dst`, then spread forward over the
    /// rows in place, a copy per run of valid rows; 16-byte rows (UUIDs, decimals) a block
    /// at a time onto the stack and spread a row at a time from a table. Spreading them in
    /// place, with the kernel's 16-byte blend also taken out, measured 56.5% slower on
    /// `flba16_delta_prefix_nullable_half` (`docs/perf/column-read.md`). No other width
    /// was measured.
    fn decode_fixed_rows(
        &mut self,
        section: &[u8],
        value_width: ValueWidth,
        row_validity: RowValidity<'_>,
        dst: &mut [u8],
    ) -> Result<(), PageDecodeError> {
        let width = value_width.bytes_usize();
        match row_validity {
            RowValidity::AllValid => {
                self.decoder
                    .decode_fixed(section, &mut self.previous, width, dst)?;
            }
            RowValidity::AllNull => {}
            RowValidity::Mixed(window) if width == 16 => {
                self.decode_fixed_16_blocks(section, window, dst)?;
            }
            RowValidity::Mixed(window) => {
                let dense_start = dst.len() - window.valid_count as usize * width;
                let dense = &mut dst[dense_start..];
                self.decoder
                    .decode_fixed(section, &mut self.previous, width, dense)?;
                spread_values_width_in_place(dst, window, width);
            }
        }
        Ok(())
    }

    /// Decodes the 16-byte rows of `window` into `dst` a block at a time, onto the stack
    /// and spread over the block's rows.
    ///
    /// Kept out of line: the block is on the stack, and inlined into the per-step page
    /// read that frame would be carried by every other step too.
    #[inline(never)]
    fn decode_fixed_16_blocks(
        &mut self,
        section: &[u8],
        window: ValidityWindow<'_>,
        dst: &mut [u8],
    ) -> Result<(), PageDecodeError> {
        decode_dense_blocks::<16, PageDecodeError>(window, dst, |dense| {
            self.decoder
                .decode_fixed(section, &mut self.previous, 16, dense)?;
            Ok(())
        })
    }

    /// Decodes one step of decimals, of a `BYTE_ARRAY` (`fixed_width` `None`) or a
    /// `FIXED_LEN_BYTE_ARRAY` of `fixed_width` bytes, into `target` as `output` integers.
    fn decode_decimal_step(
        &mut self,
        section: &[u8],
        output: DecimalWidth,
        fixed_width: Option<u32>,
        row_validity: RowValidity<'_>,
        target: Target<'_>,
    ) -> Result<Step, PageDecodeError> {
        let row_count = target.row_count;
        let dst = target.values;
        let previous = &mut self.previous;
        decode_converted_rows(output.value_width(), row_validity, dst, |dense| {
            match output {
                DecimalWidth::Sixteen => {
                    self.decoder
                        .decode_decimals_128(section, previous, fixed_width, dense)
                }
                DecimalWidth::ThirtyTwo => {
                    self.decoder
                        .decode_decimals_256(section, previous, fixed_width, dense)
                }
            }?;
            Ok(())
        })?;
        let valid_count = row_validity.valid_count(row_count);
        Ok(Step::whole(row_count, valid_count, dst.len()))
    }
}
