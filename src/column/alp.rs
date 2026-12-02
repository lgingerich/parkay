//! Decoding `ALP` pages of `FLOAT` and `DOUBLE` values: one step's rows from a page's
//! values section, which the kernel's [`AlpDecoder`] decodes or passes over.
//!
//! The ALP header gives its non-null element count, which is held to the page's levels:
//! when the page is prepared as far as the levels' classification tells (all of its rows,
//! none, or no more than its rows), and exactly at its last row, where no bytes may follow
//! the section. Rows with nulls are decoded a block at a time onto the stack and spread
//! (`dense_blocks.rs`).

use super::dense_blocks::decode_dense_blocks;
use super::errors::PageDecodeError;
use super::page::{RowValidity, Step, Target};
use super::plain::values_size_error;
use crate::kernel::{AlpDecoder, AlpError, AlpValueType, PageLevels, ValidityWindow};

/// Where an `ALP` page's reads are in its values section: the section's decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct AlpCursor {
    decoder: AlpDecoder,
}

impl AlpCursor {
    /// A cursor at the first value of `stream`, the values section of a page of
    /// `page_value_count` rows with `levels`, whose header is checked here, and its
    /// element count against what the levels tell of the page's values.
    ///
    /// An all-null page holds no values and may store either an empty values section or
    /// the 7-byte header with `num_elements == 0`.
    pub(super) fn begin(
        stream: &[u8],
        value_type: AlpValueType,
        levels: &PageLevels,
        page_value_count: u32,
    ) -> Result<Self, PageDecodeError> {
        let decoder = AlpDecoder::new(stream, value_type)?;
        check_header_value_count(&decoder, levels, page_value_count)?;
        Ok(Self { decoder })
    }

    /// Passes over `valid_count` values of `stream`, the page's values section.
    pub(super) fn skip(&mut self, stream: &[u8], valid_count: u32) -> Result<(), PageDecodeError> {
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
    ) -> Result<(), PageDecodeError> {
        self.decoder.check_values_read()?;
        let size_read = self.decoder.size_read();
        if size_read < stream.len() as u64 {
            return Err(PageDecodeError::Page(values_size_error(
                page_value_count,
                size_read,
                stream,
            )));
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
        target: Target<'_>,
    ) -> Result<Step, PageDecodeError> {
        let row_count = target.row_count;
        let dst = target.values;
        debug_assert_eq!(
            dst.len(),
            row_count as usize * self.decoder.value_type().value_size()
        );
        match row_validity {
            RowValidity::AllValid => self.decoder.decode(stream, dst)?,
            RowValidity::AllNull => {}
            RowValidity::Mixed(window) => match self.decoder.value_type() {
                AlpValueType::Float => {
                    decode_alp_blocks::<4>(&mut self.decoder, stream, window, dst)?;
                }
                AlpValueType::Double => {
                    decode_alp_blocks::<8>(&mut self.decoder, stream, window, dst)?;
                }
            },
        }
        let valid_count = row_validity.valid_count(row_count);
        Ok(Step::whole(row_count, valid_count, dst.len()))
    }
}

/// Checks the element count of `decoder`'s header against what `levels`, the levels of a
/// page of `page_value_count` rows, tell before they are read: that it is every row,
/// none, or no more than the rows. Its exact count is checked at the page's last row
/// ([`AlpDecoder::check_values_read`]).
fn check_header_value_count(
    decoder: &AlpDecoder,
    levels: &PageLevels,
    page_value_count: u32,
) -> Result<(), PageDecodeError> {
    let value_count = decoder.value_count();
    let read = match levels {
        PageLevels::AllValid => Some(page_value_count),
        PageLevels::AllNull => Some(0),
        PageLevels::Mixed(_) => (value_count > page_value_count).then_some(page_value_count),
    };
    if let Some(read) = read
        && read != value_count
    {
        return Err(PageDecodeError::Alp(AlpError::ValueCount {
            value_count,
            read,
        }));
    }
    Ok(())
}

/// Decodes the valid rows of `window` from `stream` into `dst`, `W` bytes a row, a block
/// at a time: onto the stack, then spread over the block's rows.
///
/// Kept out of line: the block is on the stack, and inlined into the per-step page read
/// that frame would be carried by every other step too.
#[inline(never)]
fn decode_alp_blocks<const W: usize>(
    decoder: &mut AlpDecoder,
    stream: &[u8],
    window: ValidityWindow<'_>,
    dst: &mut [u8],
) -> Result<(), AlpError> {
    decode_dense_blocks::<W, AlpError>(window, dst, |dense| decoder.decode(stream, dense))
}
