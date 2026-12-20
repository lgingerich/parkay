//! Wire-level `DELTA_LENGTH_BYTE_ARRAY` values section decoder and skipper.
//!
//! A section is a `DELTA_BINARY_PACKED` `INT32` stream of non-negative value lengths,
//! then the bytes of every value back to back. Arrow-layout materialization (32-bit
//! offsets and decimal conversions) lives in `column::layout`, and the per-page cursor in
//! `column::page::values`.

use super::delta_binary_packed::{DeltaDecoder, DeltaValueType, encode_delta_binary_packed_i32};
use super::{
    DeltaValuesError, LENGTH_BLOCK_COUNT, first_negative_length, sum_delta_lengths, sum_lengths,
};
use crate::errors::{DeltaByteArrayError, DeltaError};
use crate::primitives::{BitsMut, any_bit_set};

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
        let (lengths, values_start) =
            DeltaDecoder::new_with_end_offset(section, DeltaValueType::Int32)?;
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

    /// Evaluates `matches(value)` directly over the next `count` borrowed byte slices in
    /// `section`, combining the result into `selection` in place with bitwise AND and
    /// advancing the decoder past those values.
    ///
    /// Unselected 512-value blocks and unselected individual values advance past their
    /// lengths without reading value bytes or invoking `matches`.
    ///
    /// # Errors
    ///
    /// Returns [`DeltaValuesError`] if the lengths stream is malformed or holds fewer
    /// values than `count`, a length is negative, or the section ends before the values'
    /// bytes do.
    pub(crate) fn eval(
        &mut self,
        section: &[u8],
        selection: BitsMut<'_>,
        count: u32,
        mut matches: impl FnMut(&[u8]) -> bool,
    ) -> Result<(), DeltaValuesError> {
        if count == 0 {
            return Ok(());
        }
        let lengths_stream = self.lengths_stream(section)?;
        let values = self.remaining_values(section)?;
        let BitsMut {
            bytes: sel_bytes,
            bit_offset: sel_bit_offset,
        } = selection;
        assert!((sel_bit_offset + count as usize).div_ceil(8) <= sel_bytes.len());
        debug_assert!(u32::try_from(sel_bit_offset).is_ok());
        let sel_bit_offset_u32 = sel_bit_offset as u32;

        let mut block_buf = [[0_u8; 4]; LENGTH_BLOCK_COUNT];
        let mut done = 0_u32;
        let mut val_pos = 0_usize;

        // Bounded: every pass takes `block_count >= 1` off `count - done`.
        while done < count {
            let block_count = (count - done).min(LENGTH_BLOCK_COUNT as u32);
            let block = &mut block_buf[..block_count as usize];
            self.lengths
                .decode(lengths_stream, block.as_flattened_mut())?;
            let (sign_bits, block_size) = sum_lengths(block);
            if sign_bits < 0 {
                return Err(first_negative_length(block).into());
            }
            let block_size_usize = usize::try_from(block_size)
                .ok()
                .ok_or(DeltaByteArrayError::Truncated)?;
            let block_end = val_pos
                .checked_add(block_size_usize)
                .ok_or(DeltaByteArrayError::Truncated)?;
            if block_end > values.len() {
                return Err(DeltaByteArrayError::Truncated.into());
            }
            if !any_bit_set(sel_bytes, sel_bit_offset_u32 + done, block_count) {
                val_pos = block_end;
                done += block_count;
                continue;
            }
            let base_bit = sel_bit_offset + done as usize;
            for (idx, slot) in block.iter().enumerate() {
                let len = i32::from_le_bytes(*slot).cast_unsigned() as usize;
                let end = val_pos + len;
                let bit = base_bit + idx;
                let byte_idx = bit >> 3;
                let mask = 1_u8 << (bit & 7);
                if sel_bytes[byte_idx] & mask != 0 && !matches(&values[val_pos..end]) {
                    sel_bytes[byte_idx] &= !mask;
                }
                val_pos = end;
            }
            done += block_count;
        }

        let consumed_u32 = u32::try_from(val_pos)
            .ok()
            .ok_or(DeltaByteArrayError::Truncated)?;
        self.values_offset = self
            .values_offset
            .checked_add(consumed_u32)
            .ok_or(DeltaByteArrayError::Truncated)?;
        Ok(())
    }
}

/// Encodes a sequence of `PLAIN`-encoded `BYTE_ARRAY` values (`[len: u32 LE][bytes]...`)
/// into `DELTA_LENGTH_BYTE_ARRAY` appended to `out`, reusing `lengths_scratch`.
pub(crate) fn encode_delta_length_byte_array_plain(
    plain_values: &[u8],
    out: &mut Vec<u8>,
    lengths_scratch: &mut Vec<i32>,
) {
    lengths_scratch.clear();
    let mut pos = 0_usize;
    let mut payload_bytes = 0_usize;
    while pos < plain_values.len() {
        let len = u32::from_le_bytes([
            plain_values[pos],
            plain_values[pos + 1],
            plain_values[pos + 2],
            plain_values[pos + 3],
        ]);
        debug_assert!(i32::try_from(len).is_ok());
        lengths_scratch.push(len.cast_signed());
        pos += 4 + len as usize;
        payload_bytes += len as usize;
    }
    debug_assert_eq!(pos, plain_values.len());
    encode_delta_binary_packed_i32(lengths_scratch, out);
    out.reserve(payload_bytes);
    pos = 0;
    while pos < plain_values.len() {
        let len = u32::from_le_bytes([
            plain_values[pos],
            plain_values[pos + 1],
            plain_values[pos + 2],
            plain_values[pos + 3],
        ]) as usize;
        pos += 4;
        out.extend_from_slice(&plain_values[pos..pos + len]);
        pos += len;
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

    #[test]
    fn eval_matches_borrowed_slices_respects_selection_and_rejects_malformed() {
        let items: Vec<Vec<u8>> = (0..600_usize)
            .map(|i| format!("row-{i:04}-payload").into_bytes())
            .collect();
        let refs: Vec<&[u8]> = items.iter().map(Vec::as_slice).collect();
        let section = encode_delta_length_byte_array(&refs);

        for bit_offset in [0, 3, 7] {
            let total_bits = bit_offset + items.len() + 5;
            let mut sel = vec![0xAA_u8; total_bits.div_ceil(8)];
            // Leave an unselected gap across the first 64 rows to exercise skip + bit preserve.
            for i in 0..items.len() {
                let bit = bit_offset + i;
                if i < 64 || i % 3 == 0 {
                    sel[bit >> 3] &= !(1_u8 << (bit & 7));
                } else {
                    sel[bit >> 3] |= 1_u8 << (bit & 7);
                }
            }
            let mut expected = sel.clone();
            for (i, item) in items.iter().enumerate() {
                let bit = bit_offset + i;
                let mask = 1_u8 << (bit & 7);
                if expected[bit >> 3] & mask != 0 && !item.starts_with(b"row-02") {
                    expected[bit >> 3] &= !mask;
                }
            }

            let mut decoder = DeltaLengthByteArrayDecoder::new(&section).unwrap();
            decoder
                .eval(
                    &section,
                    BitsMut {
                        bytes: &mut sel,
                        bit_offset,
                    },
                    u32::try_from(items.len()).unwrap(),
                    |slice| slice.starts_with(b"row-02"),
                )
                .unwrap();
            assert_eq!(sel, expected, "mismatch at bit_offset={bit_offset}");
            assert_eq!(decoder.size_read(), section.len() as u64);
        }

        // Truncated value bytes return `Truncated`.
        let truncated = &section[..section.len() - 1];
        let mut bad = DeltaLengthByteArrayDecoder::new(truncated).unwrap();
        let mut sel = vec![0xFF_u8; items.len().div_ceil(8)];
        assert_eq!(
            bad.eval(
                truncated,
                BitsMut {
                    bytes: &mut sel,
                    bit_offset: 0,
                },
                u32::try_from(items.len()).unwrap(),
                |_| true,
            ),
            Err(DeltaValuesError::ByteArray(DeltaByteArrayError::Truncated))
        );
    }
}
