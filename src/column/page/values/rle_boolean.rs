//! `RLE` `BOOLEAN` values: a 4-byte length, then a hybrid stream of bit width 1.

use crate::column::layout::blocks::decode_nullable_bit_blocks;
use crate::column::layout::{PageValues, RowValidity, Step, Target, values_size_error};
use crate::encoding::rle::BitRleDecoder;
use crate::errors::{DecodeError, RleError};
use crate::primitives::BitsMut;

/// Bytes of the length prefix ahead of an `RLE` `BOOLEAN` page's stream.
const RLE_BOOLEAN_LENGTH_PREFIX_SIZE: u32 = 4;

/// Where an `RLE` `BOOLEAN` page's reads are in its stream: the stream's decoder.
///
/// The stream carries no value count, so its end is held to its page at the page's last
/// row: the run holding the last value must end the stream, its own values left over
/// accepted. A bit-packed run is padded to a group of 8 by every writer (arrow-rs and
/// parquet-java), and a repeated run longer than the page needs is accepted alike, as
/// arrow-rs accepts it; any byte after that run is an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::column::page) struct RleBooleanCursor {
    decoder: BitRleDecoder,
}

impl RleBooleanCursor {
    /// A cursor at the first value of the stream in `values`, the values section of a
    /// page of `page_value_count` rows holding `page_values`, and the size of the length
    /// prefix ahead of the stream, which is checked here.
    ///
    /// The length must be the rest of the section exactly: a writer gives the stream's
    /// length, and nothing follows it. A page of nothing but nulls holds no values, and
    /// its writer may store nothing at all (no prefix) or an empty stream; in nested
    /// columns a page with mixed definition levels all below `definition_level_max` also
    /// holds no values.
    pub(super) fn begin(
        values: &[u8],
        page_values: PageValues,
        page_value_count: u32,
    ) -> Result<(Self, u32), DecodeError> {
        let cursor = Self {
            decoder: BitRleDecoder::new(),
        };
        if values.is_empty() && matches!(page_values, PageValues::None | PageValues::SomeOrNone) {
            return Ok((cursor, 0));
        }
        let Some((length, stream)) = values.split_first_chunk::<4>() else {
            let expected = u64::from(RLE_BOOLEAN_LENGTH_PREFIX_SIZE);
            return Err(values_size_error(page_value_count, expected, values));
        };
        let length = u32::from_le_bytes(*length);
        if u64::from(length) != stream.len() as u64 {
            let expected = u64::from(length) + u64::from(RLE_BOOLEAN_LENGTH_PREFIX_SIZE);
            return Err(values_size_error(page_value_count, expected, values));
        }
        Ok((cursor, RLE_BOOLEAN_LENGTH_PREFIX_SIZE))
    }

    /// Passes over `valid_count` values of `stream`.
    pub(super) fn skip(&mut self, stream: &[u8], valid_count: u32) -> Result<(), DecodeError> {
        self.decoder.skip_bits(stream, valid_count)?;
        Ok(())
    }

    /// Checks, at the page's last row, that the run holding its last value ends `stream`,
    /// the stream of a page of `page_value_count` rows.
    pub(super) fn check_page_end(
        self,
        stream: &[u8],
        page_value_count: u32,
    ) -> Result<(), DecodeError> {
        let size_read = self.decoder.size_read();
        if size_read != stream.len() as u64 {
            // The sizes are the section's, prefix included: a stream that was read has
            // one.
            let prefix = u64::from(RLE_BOOLEAN_LENGTH_PREFIX_SIZE);
            return Err(DecodeError::ValuesSize {
                values: page_value_count,
                expected: size_read + prefix,
                found: u32::try_from(stream.len() as u64 + prefix).unwrap_or(u32::MAX),
            });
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
        target: Target<'_, '_>,
    ) -> Result<Step, DecodeError> {
        let Target {
            values: bytes,
            bit_offset,
            row_count,
            ..
        } = target;
        let dst = BitsMut { bytes, bit_offset };
        decode_nullable_bit_blocks::<RleError>(row_validity, dst, row_count, |dense, count| {
            self.decoder
                .decode_bits(stream, dense.bytes, dense.bit_offset, count)?;
            Ok(())
        })?;
        // A bitmap is handed whole to every step, so a step moves no values start.
        Ok(Step::whole(
            row_count,
            row_validity.valid_count(row_count),
            0,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_length_prefix_is_the_rest_of_the_section() {
        let prefix_size = |values: &[u8], page_values: PageValues| {
            RleBooleanCursor::begin(values, page_values, 8).map(|(_, size)| size)
        };
        assert_eq!(prefix_size(&[2, 0, 0, 0, 16, 1], PageValues::All), Ok(4));
        let size_error = |expected, found| DecodeError::ValuesSize {
            values: 8,
            expected,
            found,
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
                prefix_size(values, PageValues::All),
                Err(size_error(expected, found)),
                "{values:?}"
            );
        }
        // A page of nulls (or mixed nested levels with zero valid values) may store no
        // stream, or an empty one.
        assert_eq!(prefix_size(&[], PageValues::None), Ok(0));
        assert_eq!(prefix_size(&[0, 0, 0, 0], PageValues::None), Ok(4));
        assert_eq!(prefix_size(&[], PageValues::SomeOrNone), Ok(0));
        // A flat page with mixed levels has values, so its prefix must be there.
        assert_eq!(prefix_size(&[], PageValues::Some), Err(size_error(4, 0)));
    }
}
