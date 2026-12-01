//! Decoding `RLE` `BOOLEAN` pages: a 4-byte little-endian length, then an RLE/bit-packed
//! hybrid stream of bit width 1, which the kernel's [`BitRleDecoder`] decodes straight
//! into the values bitmap, as it decodes definition levels into validity.
//!
//! The stream carries no value count, so its end is held to its page at the page's last
//! row: the run holding the last value must end the stream, its own values left over
//! accepted. A bit-packed run is padded to a group of 8 by every writer (arrow-rs and
//! parquet-java), and a repeated run longer than the page needs is accepted alike, as
//! arrow-rs accepts it; any byte after that run is an error.

use super::dense_blocks::decode_dense_bit_blocks;
use super::errors::PageDecodeError;
use super::page::{RowValidity, Step, Target};
use super::plain::values_size_error;
use crate::kernel::{BitRleDecoder, BitsMut, PageLevels, RleError, ValidityWindow};
use crate::page::PageError;

/// Bytes of the length prefix ahead of a page's stream.
const LENGTH_PREFIX_SIZE: u32 = 4;

/// Where an `RLE` `BOOLEAN` page's reads are in its stream: the stream's decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RleBooleanCursor {
    decoder: BitRleDecoder,
}

impl RleBooleanCursor {
    /// A cursor at the first value of the stream in `values`, the values section of a
    /// page of `page_value_count` rows with `levels`, and the size of the length prefix
    /// ahead of the stream, which is checked here.
    ///
    /// The length must be the rest of the section exactly: a writer gives the stream's
    /// length, and nothing follows it. A page of nothing but nulls holds no values, and
    /// its writer may store nothing at all (no prefix) or an empty stream.
    pub(super) fn begin(
        values: &[u8],
        levels: &PageLevels,
        page_value_count: u32,
    ) -> Result<(Self, u32), PageDecodeError> {
        let cursor = Self {
            decoder: BitRleDecoder::default(),
        };
        if values.is_empty() && matches!(levels, PageLevels::AllNull) {
            return Ok((cursor, 0));
        }
        let Some((length, stream)) = values.split_first_chunk::<4>() else {
            let expected = u64::from(LENGTH_PREFIX_SIZE);
            let error = values_size_error(page_value_count, expected, values);
            return Err(PageDecodeError::Page(error));
        };
        let length = u32::from_le_bytes(*length);
        if u64::from(length) != stream.len() as u64 {
            let expected = u64::from(length) + u64::from(LENGTH_PREFIX_SIZE);
            let error = values_size_error(page_value_count, expected, values);
            return Err(PageDecodeError::Page(error));
        }
        Ok((cursor, LENGTH_PREFIX_SIZE))
    }

    /// Passes over `valid_count` values of `stream`.
    pub(super) fn skip(&mut self, stream: &[u8], valid_count: u32) -> Result<(), PageDecodeError> {
        self.decoder.skip_bits(stream, valid_count)?;
        Ok(())
    }

    /// Checks, at the page's last row, that the run holding its last value ends `stream`,
    /// the stream of a page of `page_value_count` rows.
    pub(super) fn check_page_end(
        self,
        stream: &[u8],
        page_value_count: u32,
    ) -> Result<(), PageDecodeError> {
        let size_read = self.decoder.size_read();
        if size_read != stream.len() as u64 {
            // The sizes are the section's, prefix included: a stream that was read has
            // one.
            let prefix = u64::from(LENGTH_PREFIX_SIZE);
            return Err(PageDecodeError::Page(PageError::ValuesSize {
                values: page_value_count,
                expected: size_read + prefix,
                found: u32::try_from(stream.len() as u64 + prefix).unwrap_or(u32::MAX),
            }));
        }
        Ok(())
    }

    /// Decodes one step's rows from `stream` into `target`, whose values are the bitmap
    /// through the step's last row, and moves past the step's values. A row that is null
    /// is left alone when the whole step is, and gets a `0` bit otherwise.
    pub(super) fn decode_step(
        &mut self,
        stream: &[u8],
        row_validity: RowValidity<'_>,
        target: Target<'_>,
    ) -> Result<Step, PageDecodeError> {
        let Target {
            values: bytes,
            bit_offset,
            row_count,
            ..
        } = target;
        let mut dst = BitsMut { bytes, bit_offset };
        match row_validity {
            RowValidity::AllValid => {
                self.decoder
                    .decode_bits(stream, dst.bytes, dst.bit_offset, row_count)?;
            }
            RowValidity::AllNull => {}
            RowValidity::Mixed(window) => {
                decode_rle_bit_blocks(&mut self.decoder, stream, window, &mut dst, row_count)?;
            }
        }
        // A bitmap is handed whole to every step, so a step moves no values start.
        Ok(Step::whole(
            row_count,
            row_validity.valid_count(row_count),
            0,
        ))
    }
}

/// Decodes the valid rows of `window`, `row_count` rows, from `stream` into `dst`, a block
/// at a time: onto the stack, then deposited among the block's rows.
///
/// Kept out of line: the block is on the stack, and inlined into the per-step page read
/// that frame would be carried by every other step too.
#[inline(never)]
fn decode_rle_bit_blocks(
    decoder: &mut BitRleDecoder,
    stream: &[u8],
    window: ValidityWindow<'_>,
    dst: &mut BitsMut<'_>,
    row_count: u32,
) -> Result<(), RleError> {
    decode_dense_bit_blocks(window, dst, row_count as usize, |dense, valid_count| {
        decoder.decode_bits(stream, dense.bytes, dense.bit_offset, valid_count)?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_length_prefix_is_the_rest_of_the_section() {
        let levels = PageLevels::AllValid;
        let prefix_size = |values: &[u8], page_levels: &PageLevels| {
            RleBooleanCursor::begin(values, page_levels, 8).map(|(_, size)| size)
        };
        assert_eq!(prefix_size(&[2, 0, 0, 0, 16, 1], &levels), Ok(4));
        let size_error = |expected, found| {
            PageDecodeError::Page(PageError::ValuesSize {
                values: 8,
                expected,
                found,
            })
        };
        for (values, expected) in [
            (&[3_u8, 0, 0, 0, 16, 1][..], 7),
            (&[1, 0, 0, 0, 16, 1], 5),
            (&[0xFF, 0xFF, 0xFF, 0xFF, 16, 1], u64::from(u32::MAX) + 4),
            (&[2, 0, 0], 4),
            (&[], 4),
        ] {
            let found = u32::try_from(values.len()).unwrap();
            assert_eq!(
                prefix_size(values, &levels),
                Err(size_error(expected, found)),
                "{values:?}"
            );
        }
        // A page of nulls may store no stream, or an empty one.
        assert_eq!(prefix_size(&[], &PageLevels::AllNull), Ok(0));
        assert_eq!(prefix_size(&[0, 0, 0, 0], &PageLevels::AllNull), Ok(4));
    }
}
