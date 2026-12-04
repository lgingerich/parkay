//! Wire-level `DELTA_LENGTH_BYTE_ARRAY` values section decoder and skipper.
//!
//! A section is a `DELTA_BINARY_PACKED` `INT32` stream of non-negative value lengths,
//! then the bytes of every value back to back. Arrow-layout materialization (32-bit
//! offsets and decimal conversions) lives in `column::layout`, and the per-page cursor in
//! `column::page::values`.

use super::delta_binary_packed::{DeltaDecoder, DeltaValueType};
use super::{DeltaValuesError, first_negative_length, sum_lengths};
use crate::errors::{DeltaByteArrayError, DeltaError};

/// Lengths decoded onto the stack at a time for skips: 2 KiB.
const LENGTH_BLOCK_COUNT: usize = 512;

/// The decoder of one `DELTA_LENGTH_BYTE_ARRAY` values section: where its reads are in
/// the lengths stream and in the value bytes after it.
///
/// Holds positions and counts only, so it is `Copy`, and every call is handed the same
/// section.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DeltaLengthByteArrayDecoder {
    lengths: DeltaDecoder,
    /// Byte offset in the section of the first value byte: where the lengths stream ends.
    values_start: u32,
    /// Byte offset in the section of the next value's first byte.
    values_offset: u32,
}

impl DeltaLengthByteArrayDecoder {
    /// A decoder at the first value of `section`, its lengths header checked and the end
    /// of its lengths stream found, without unpacking any length.
    ///
    /// An empty `section` holds no values: a page of nothing but nulls may store none.
    ///
    /// # Errors
    ///
    /// Returns [`DeltaError`] if the lengths stream is malformed or ends before its
    /// blocks do.
    pub(crate) fn new(section: &[u8]) -> Result<Self, DeltaError> {
        let lengths = DeltaDecoder::new(section, DeltaValueType::Int32)?;
        let values_start = lengths.end_offset(section)?;
        Ok(Self {
            lengths,
            values_start,
            values_offset: values_start,
        })
    }

    /// The stream of value lengths: its header's value count is the section's.
    #[must_use]
    pub(crate) const fn lengths(&self) -> &DeltaDecoder {
        &self.lengths
    }

    /// Bytes of the section through the last value read or skipped: all of it once every
    /// value is.
    #[must_use]
    pub(crate) const fn size_read(&self) -> u32 {
        self.values_offset
    }

    /// Byte offset in the section of the next unread value byte.
    #[must_use]
    pub(crate) const fn values_offset(&self) -> u32 {
        self.values_offset
    }

    /// Bytes of the values not yet read or skipped.
    #[must_use]
    pub(crate) const fn value_size_left(&self, section: &[u8]) -> u64 {
        (section.len() as u64).saturating_sub(self.values_offset as u64)
    }

    /// Sub-slice of `section` holding the `DELTA_BINARY_PACKED` lengths stream.
    #[inline]
    pub(crate) fn lengths_stream<'a>(
        &self,
        section: &'a [u8],
    ) -> Result<&'a [u8], DeltaByteArrayError> {
        section
            .get(..self.values_start as usize)
            .ok_or(DeltaByteArrayError::Truncated)
    }

    /// Sub-slice of `section` holding the unread concatenated value bytes.
    #[inline]
    pub(crate) fn remaining_values<'a>(
        &self,
        section: &'a [u8],
    ) -> Result<&'a [u8], DeltaByteArrayError> {
        section
            .get(self.values_offset as usize..)
            .ok_or(DeltaByteArrayError::Truncated)
    }

    /// Decodes the next `dst.len()` little-endian 32-bit lengths from `lengths_stream`.
    #[inline]
    pub(crate) fn decode_lengths(
        &mut self,
        lengths_stream: &[u8],
        dst: &mut [[u8; 4]],
    ) -> Result<(), DeltaError> {
        self.lengths.decode(lengths_stream, dst.as_flattened_mut())
    }

    /// Skips `count` lengths in `lengths_stream`.
    #[inline]
    pub(crate) fn skip_lengths(
        &mut self,
        lengths_stream: &[u8],
        count: u32,
    ) -> Result<(), DeltaError> {
        self.lengths.skip(lengths_stream, count)
    }

    /// Advances the unread value-bytes cursor by `byte_count`.
    #[inline]
    pub(crate) const fn advance_values(&mut self, byte_count: u32) {
        self.values_offset += byte_count;
    }

    /// Passes over the next `count` values of `section` without reading their bytes.
    ///
    /// # Errors
    ///
    /// Returns [`DeltaValuesError`] if the lengths stream is malformed or holds fewer
    /// values than `count`, a length is negative, or the section ends before the values'
    /// bytes do.
    pub(crate) fn skip(&mut self, section: &[u8], count: u32) -> Result<(), DeltaValuesError> {
        let lengths_stream = self.lengths_stream(section)?;
        let values = self.remaining_values(section)?;
        let values_size_left = values.len() as u64;
        let mut lengths = [[0_u8; 4]; LENGTH_BLOCK_COUNT];
        let mut size_skipped = 0_u64;
        let mut count_left = count as usize;
        // Bounded: every pass takes `block_count >= 1` off `count_left`.
        while count_left > 0 {
            let block_count = count_left.min(LENGTH_BLOCK_COUNT);
            let block = &mut lengths[..block_count];
            self.lengths
                .decode(lengths_stream, block.as_flattened_mut())?;
            let (sign_bits, block_size) = sum_lengths(block);
            if sign_bits < 0 {
                return Err(first_negative_length(block).into());
            }
            // At most `u32::MAX` lengths of at most `i32::MAX`: below `u64::MAX`.
            size_skipped += block_size;
            if size_skipped > values_size_left {
                return Err(DeltaByteArrayError::Truncated.into());
            }
            count_left -= block_count;
        }
        // At most the section's bytes left, which fit a `u32`.
        self.values_offset += u32::try_from(size_skipped).unwrap_or(0);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoding::delta_binary_packed::test_support::{
        encode_delta_length_byte_array, encode_i32_stream,
    };

    #[test]
    fn a_skip_moves_past_the_values_bytes() {
        let owned: Vec<Vec<u8>> = (0..300).map(|index| vec![b'x'; index % 29]).collect();
        let slices: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let section = encode_delta_length_byte_array(&slices);
        for skip_count in [0_u32, 1, 31, 128, 250, 300] {
            let mut decoder = DeltaLengthByteArrayDecoder::new(&section).unwrap();
            decoder.skip(&section, skip_count).unwrap();
            let rest: Vec<u8> = owned[skip_count as usize..].concat();
            assert_eq!(decoder.value_size_left(&section), rest.len() as u64);
            assert_eq!(
                decoder.remaining_values(&section).unwrap(),
                rest.as_slice(),
                "skip {skip_count}"
            );
        }
    }

    #[test]
    fn negative_lengths_and_truncated_values_error_on_skip() {
        let mut negative = encode_i32_stream(&[3, -1, 2]);
        negative.extend_from_slice(b"abcde");
        assert_eq!(
            DeltaLengthByteArrayDecoder::new(&negative)
                .unwrap()
                .skip(&negative, 2),
            Err(DeltaValuesError::ByteArray(
                DeltaByteArrayError::NegativeLength { length: -1 }
            ))
        );

        let mut truncated = encode_i32_stream(&[3, 4]);
        truncated.extend_from_slice(b"abcdef");
        assert_eq!(
            DeltaLengthByteArrayDecoder::new(&truncated)
                .unwrap()
                .skip(&truncated, 2),
            Err(DeltaValuesError::ByteArray(DeltaByteArrayError::Truncated))
        );
    }

    #[test]
    fn shorter_section_returns_truncated_instead_of_panicking() {
        let section = encode_delta_length_byte_array(&[b"ab", b"cdef"]);
        let mut decoder = DeltaLengthByteArrayDecoder::new(&section).unwrap();
        let empty: &[u8] = &[];
        assert_eq!(decoder.value_size_left(empty), 0);
        assert_eq!(
            decoder.skip(empty, 2),
            Err(DeltaValuesError::ByteArray(DeltaByteArrayError::Truncated))
        );
    }
}
