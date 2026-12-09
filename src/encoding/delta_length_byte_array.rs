//! Wire-level `DELTA_LENGTH_BYTE_ARRAY` values section decoder and skipper.
//!
//! A section is a `DELTA_BINARY_PACKED` `INT32` stream of non-negative value lengths,
//! then the bytes of every value back to back. Arrow-layout materialization (32-bit
//! offsets and decimal conversions) lives in `column::layout`, and the per-page cursor in
//! `column::page::values`.

use super::delta_binary_packed::{DeltaDecoder, DeltaValueType};
use super::{DeltaValuesError, sum_delta_lengths};
use crate::errors::{DeltaByteArrayError, DeltaError};

/// The decoder of one `DELTA_LENGTH_BYTE_ARRAY` values section: where its reads are in
/// the lengths stream and in the value bytes after it.
///
/// Holds positions and counts only, so it is `Copy`, and every call is handed the same
/// section.
///
/// After any decoding or skipping method returns `Err`, the decoder's state is
/// unspecified; callers that need to retry or inspect partial progress must copy it
/// beforehand.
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
    pub(crate) const fn size_read(&self) -> u64 {
        self.values_offset as u64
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
    fn lengths_stream<'a>(&self, section: &'a [u8]) -> Result<&'a [u8], DeltaByteArrayError> {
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

    /// Decodes the next `dst.len()` little-endian 32-bit lengths from `section`.
    #[inline]
    pub(crate) fn decode_lengths(
        &mut self,
        section: &[u8],
        dst: &mut [[u8; 4]],
    ) -> Result<(), DeltaValuesError> {
        let lengths_stream = self.lengths_stream(section)?;
        self.lengths
            .decode(lengths_stream, dst.as_flattened_mut())?;
        Ok(())
    }

    /// Skips `count` lengths in `section`.
    #[inline]
    pub(crate) fn skip_lengths(
        &mut self,
        section: &[u8],
        count: u32,
    ) -> Result<(), DeltaValuesError> {
        let lengths_stream = self.lengths_stream(section)?;
        self.lengths.skip(lengths_stream, count)?;
        Ok(())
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
        let size_skipped = sum_delta_lengths(
            &mut self.lengths,
            lengths_stream,
            count,
            Some(values.len() as u64),
        )?;
        let size_skipped_u32 = u32::try_from(size_skipped)
            .ok()
            .ok_or(DeltaByteArrayError::Truncated)?;
        self.values_offset = self
            .values_offset
            .checked_add(size_skipped_u32)
            .ok_or(DeltaByteArrayError::Truncated)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoding::delta_binary_packed::test_support::encode_delta_length_byte_array;

    #[test]
    fn decode_and_skip_lengths_take_section_and_report_u64_size_read() {
        let section = encode_delta_length_byte_array(&[b"hi", b"", b"rust", b"parkay"]);
        let mut decoder = DeltaLengthByteArrayDecoder::new(&section).unwrap();

        let mut two = [[0_u8; 4]; 2];
        decoder.decode_lengths(&section, &mut two).unwrap();
        assert_eq!(two.map(i32::from_le_bytes), [2, 0]);
        decoder.advance_values(2);

        decoder.skip_lengths(&section, 1).unwrap();
        decoder.advance_values(4);

        let mut one = [[0_u8; 4]; 1];
        decoder.decode_lengths(&section, &mut one).unwrap();
        assert_eq!(one.map(i32::from_le_bytes), [6]);
        decoder.advance_values(6);

        let size_read = decoder.size_read();
        assert_eq!(size_read, section.len() as u64);

        // Passing a truncated section reports `Truncated` cleanly.
        let mut bad = DeltaLengthByteArrayDecoder::new(&section).unwrap();
        assert_eq!(
            bad.decode_lengths(&[], &mut one),
            Err(DeltaValuesError::ByteArray(DeltaByteArrayError::Truncated))
        );
        assert_eq!(
            bad.skip_lengths(&[], 1),
            Err(DeltaValuesError::ByteArray(DeltaByteArrayError::Truncated))
        );
    }
}
