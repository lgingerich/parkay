//! Decoding and skipping `DELTA_LENGTH_BYTE_ARRAY` values sections and pages into Arrow
//! 32-bit offsets and value bytes, or into 16- or 32-byte little-endian decimals.
//!
//! A section is a `DELTA_BINARY_PACKED` `INT32` stream of non-negative value lengths,
//! then the bytes of every value back to back. A batch's bytes are already contiguous, so
//! a batch decodes its lengths in L1-resident blocks straight into the caller's offsets,
//! turns them into offsets in place, and copies all its bytes in one `copy_from_slice`.

use super::PageValues;
use super::convert::{convert_decimal_at_128, convert_decimal_at_256, decode_converted_rows};
use super::delta_binary_packed::{DeltaDecoder, DeltaValueType, check_delta_header_value_count};
use super::plain::{ByteArrayDecoded, ByteArrayOutput, byte_array_output_rows};
use super::{
    DecimalWidth, DenseByteArrays, RowValidity, Step, Target, check_values_read,
    decode_byte_array_rows,
};
use crate::errors::{DecodeError, DeltaByteArrayError, DeltaError};
use crate::primitives::bounded_u32;

/// Lengths decoded straight into the output's offsets at a time: 4 KiB, which stays in L1
/// while amortizing the decoder's per-call setup.
const OFFSET_BLOCK_COUNT: usize = 1024;

/// Lengths decoded onto the stack at a time for skips and decimals: 2 KiB.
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

    /// Bytes of the values not yet read or skipped.
    #[must_use]
    pub(crate) const fn value_size_left(&self, section: &[u8]) -> u64 {
        (section.len() as u64).saturating_sub(self.values_offset as u64)
    }

    /// Decodes the next values of `section` into `output`, one for each of its offsets,
    /// each offset the value's end from `output.base_offset`.
    ///
    /// Stops before the value that does not fit in `output.values`, at which the next call
    /// resumes, and reports its length in [`ByteArrayDecoded::next_value_size`].
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError`] if the lengths stream is malformed or holds fewer values
    /// than asked for, a length is negative, or the section ends before a value's bytes
    /// do.
    ///
    /// # Panics
    ///
    /// Panics if `output` is not one a decoder can be handed: offsets of four bytes, and
    /// values whose end fits an Arrow offset.
    pub(crate) fn decode_byte_arrays(
        &mut self,
        section: &[u8],
        output: ByteArrayOutput<'_>,
    ) -> Result<ByteArrayDecoded, DecodeError> {
        let row_count = byte_array_output_rows(&output);
        let ByteArrayOutput {
            values: dst_values,
            offsets: dst_offsets,
            base_offset,
        } = output;
        let lengths_stream = section
            .get(..self.values_start as usize)
            .ok_or(DeltaByteArrayError::Truncated)?;
        let values = section
            .get(self.values_offset as usize..)
            .ok_or(DeltaByteArrayError::Truncated)?;
        let (offset_slots, _) = dst_offsets.as_chunks_mut::<4>();
        let mut row_index = 0_usize;
        let mut size_written = 0_usize;
        let mut offset = base_offset;
        let mut next_value_size = None;
        // Bounded: every pass moves `row_index` forward by `block.len() >= 1`, or stops.
        while row_index < row_count {
            let block_count = (row_count - row_index).min(OFFSET_BLOCK_COUNT);
            let lengths_before = self.lengths;
            let block = &mut offset_slots[row_index..row_index + block_count];
            self.lengths
                .decode(lengths_stream, block.as_flattened_mut())?;
            let (sign_bits, block_size) = sum_lengths(block);
            let dst_size_left = (dst_values.len() - size_written) as u64;
            let values_size_left = (values.len() - size_written) as u64;
            if sign_bits >= 0 && block_size <= dst_size_left && block_size <= values_size_left {
                offset = prefix_sum_offsets_in_place(block, offset);
                // At most `dst_values.len()`.
                size_written += usize::try_from(block_size).unwrap_or(0);
                row_index += block_count;
                continue;
            }
            // A negative length, the section's end, or a value that does not fit is in
            // this block: rows are taken one at a time up to it.
            for (index, slot) in block.iter_mut().enumerate() {
                let length = i32::from_le_bytes(*slot);
                let Ok(size) = usize::try_from(length) else {
                    return Err(DeltaByteArrayError::NegativeLength { length }.into());
                };
                if size > values.len() - size_written {
                    return Err(DeltaByteArrayError::Truncated.into());
                }
                if size > dst_values.len() - size_written {
                    // The lengths stream goes back to this value, where the next call
                    // resumes.
                    self.lengths = lengths_before;
                    self.lengths.skip(lengths_stream, bounded_u32(index))?;
                    row_index += index;
                    next_value_size = Some(length.cast_unsigned());
                    break;
                }
                offset += length.cast_unsigned();
                *slot = offset.to_le_bytes();
                size_written += size;
            }
            if next_value_size.is_some() {
                break;
            }
            row_index += block_count;
        }
        dst_values[..size_written].copy_from_slice(&values[..size_written]);
        self.values_offset += bounded_u32(size_written);
        Ok(ByteArrayDecoded {
            rows: bounded_u32(row_index),
            src_consumed: bounded_u32(size_written),
            dst_written: bounded_u32(size_written),
            next_value_size,
        })
    }

    /// Passes over the next `count` values of `section` without reading their bytes.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError`] if the lengths stream is malformed or holds fewer values
    /// than `count`, a length is negative, or the section ends before the values' bytes
    /// do.
    pub(crate) fn skip(&mut self, section: &[u8], count: u32) -> Result<(), DecodeError> {
        let lengths_stream = section
            .get(..self.values_start as usize)
            .ok_or(DeltaByteArrayError::Truncated)?;
        let values = section
            .get(self.values_offset as usize..)
            .ok_or(DeltaByteArrayError::Truncated)?;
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

    /// Decodes the next `dst.len() / 16` values of `section`, big-endian two's-complement
    /// decimals, into 16-byte little-endian integers (`Decimal128`).
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError`] if the lengths stream is malformed, a length is negative,
    /// a value is longer than 16 bytes, or the section ends before a value's bytes do.
    ///
    /// # Panics
    ///
    /// Panics if `dst.len()` is not a multiple of 16.
    pub(crate) fn decode_decimals_128(
        &mut self,
        section: &[u8],
        dst: &mut [u8],
    ) -> Result<(), DecodeError> {
        self.decode_decimals::<16>(section, dst, convert_decimal_at_128)
    }

    /// Decodes the next `dst.len() / 32` values of `section`, big-endian two's-complement
    /// decimals, into 32-byte little-endian integers (`Decimal256`).
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError`] as [`Self::decode_decimals_128`] does, for values longer
    /// than 32 bytes.
    ///
    /// # Panics
    ///
    /// Panics if `dst.len()` is not a multiple of 32.
    pub(crate) fn decode_decimals_256(
        &mut self,
        section: &[u8],
        dst: &mut [u8],
    ) -> Result<(), DecodeError> {
        self.decode_decimals::<32>(section, dst, convert_decimal_at_256)
    }

    #[inline]
    fn decode_decimals<const SIZE: usize>(
        &mut self,
        section: &[u8],
        dst: &mut [u8],
        convert: impl Fn(&[u8], usize, usize) -> [u8; SIZE],
    ) -> Result<(), DecodeError> {
        let (outputs, rest) = dst.as_chunks_mut::<SIZE>();
        assert_eq!(rest.len(), 0);
        let lengths_stream = section
            .get(..self.values_start as usize)
            .ok_or(DeltaByteArrayError::Truncated)?;
        let mut position = self.values_offset as usize;
        if position > section.len() {
            return Err(DeltaByteArrayError::Truncated.into());
        }
        let mut lengths = [[0_u8; 4]; LENGTH_BLOCK_COUNT];
        // Bounded: one pass per block of `outputs`.
        for output_block in outputs.chunks_mut(LENGTH_BLOCK_COUNT) {
            let block = &mut lengths[..output_block.len()];
            self.lengths
                .decode(lengths_stream, block.as_flattened_mut())?;
            for (slot, output) in block.iter().zip(output_block) {
                let length = i32::from_le_bytes(*slot);
                let Ok(size) = usize::try_from(length) else {
                    return Err(DeltaByteArrayError::NegativeLength { length }.into());
                };
                if size > SIZE {
                    return Err(DecodeError::DecimalTooWide {
                        value_size: length.cast_unsigned(),
                        value_size_max: bounded_u32(SIZE),
                    });
                }
                if size > section.len() - position {
                    return Err(DeltaByteArrayError::Truncated.into());
                }
                *output = convert(section, position, size);
                position += size;
            }
        }
        self.values_offset = bounded_u32(position);
        Ok(())
    }
}

/// What a `DELTA_LENGTH_BYTE_ARRAY` page decodes to, settled when its header is parsed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DeltaLengthValues {
    /// Variable-width byte arrays (Arrow `Binary` or `Utf8`).
    ByteArray { validate_utf8: bool },
    /// Big-endian two's-complement decimals in a `BYTE_ARRAY`, converted to 16- or
    /// 32-byte little-endian integers.
    Decimal(DecimalWidth),
}

/// Where a `DELTA_LENGTH_BYTE_ARRAY` page's reads are in its values section, and what
/// they decode to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DeltaLengthCursor {
    decoder: DeltaLengthByteArrayDecoder,
    values: DeltaLengthValues,
}

impl DeltaLengthCursor {
    /// A cursor at the first value of `section`, the values section of a page of
    /// `page_value_count` rows holding `page_values`, that decodes to `values`. The lengths
    /// header's value count is checked against what the levels tell of the page's values.
    ///
    /// The section of a page of nothing but nulls holds no values, and may be empty.
    pub(crate) fn begin(
        section: &[u8],
        values: DeltaLengthValues,
        page_values: PageValues,
        page_value_count: u32,
    ) -> Result<Self, DecodeError> {
        let decoder = DeltaLengthByteArrayDecoder::new(section)?;
        check_delta_header_value_count(decoder.lengths(), page_values, page_value_count)?;
        Ok(Self { decoder, values })
    }

    /// Passes over `valid_count` values of `section` without reading their bytes.
    pub(crate) fn skip(&mut self, section: &[u8], valid_count: u32) -> Result<(), DecodeError> {
        self.decoder.skip(section, valid_count)
    }

    /// Checks, at the page's last row, that its rows read every length and every value
    /// byte of `section`, the values section of a page of `page_value_count` rows.
    pub(crate) fn check_page_end(
        self,
        section: &[u8],
        page_value_count: u32,
    ) -> Result<(), DecodeError> {
        self.decoder.lengths().check_values_read()?;
        let size_read = u64::from(self.decoder.size_read());
        check_values_read(size_read, section, page_value_count)
    }

    /// Decodes one step's rows from `section` into `target`, and moves past their values.
    pub(crate) fn decode_step(
        &mut self,
        section: &[u8],
        row_validity: RowValidity<'_>,
        target: Target<'_>,
    ) -> Result<Step, DecodeError> {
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
                decode_converted_rows(
                    output.value_width(),
                    row_validity,
                    dst,
                    |dense| match output {
                        DecimalWidth::Sixteen => self.decoder.decode_decimals_128(section, dense),
                        DecimalWidth::ThirtyTwo => self.decoder.decode_decimals_256(section, dense),
                    },
                )?;
                let valid_count = row_validity.valid_count(row_count);
                Ok(Step::whole(row_count, valid_count, dst.len()))
            }
        }
    }
}

/// The lengths of `block`, OR-ed together, whose sign is set when any is negative, and
/// their sum, each taken as unsigned.
#[inline]
pub(super) fn sum_lengths(block: &[[u8; 4]]) -> (i32, u64) {
    let mut sign_bits = 0_i32;
    let mut size = 0_u64;
    for slot in block {
        let length = i32::from_le_bytes(*slot);
        sign_bits |= length;
        size += u64::from(length.cast_unsigned());
    }
    (sign_bits, size)
}

/// The error for the first negative length of `block`, which [`sum_lengths`] found has
/// one.
#[cold]
pub(super) fn first_negative_length(block: &[[u8; 4]]) -> DeltaByteArrayError {
    let length = block
        .iter()
        .map(|slot| i32::from_le_bytes(*slot))
        .find(|&length| length < 0)
        .unwrap_or(i32::MIN);
    DeltaByteArrayError::NegativeLength { length }
}

/// Replaces each little-endian length in `block` with the offset of its value's end,
/// from `offset`, and returns the last.
///
/// An 8-lane tree prefix sum: the chain from one group of 8 to the next is one add, not
/// one a value. A one-add-a-value loop measured 8–15% slower on the short-string entries
/// (`docs/perf/column-read.md`).
#[inline]
fn prefix_sum_offsets_in_place(block: &mut [[u8; 4]], offset: u32) -> u32 {
    let mut offset = offset;
    let (groups, tail) = block.as_chunks_mut::<8>();
    for group in groups {
        let lengths = group.map(u32::from_le_bytes);
        let sum_01 = lengths[0].wrapping_add(lengths[1]);
        let sum_23 = lengths[2].wrapping_add(lengths[3]);
        let sum_45 = lengths[4].wrapping_add(lengths[5]);
        let sum_67 = lengths[6].wrapping_add(lengths[7]);
        let sum_0123 = sum_01.wrapping_add(sum_23);
        let partials = [
            lengths[0],
            sum_01,
            sum_01.wrapping_add(lengths[2]),
            sum_0123,
            sum_0123.wrapping_add(lengths[4]),
            sum_0123.wrapping_add(sum_45),
            sum_0123.wrapping_add(sum_45.wrapping_add(lengths[6])),
            sum_0123.wrapping_add(sum_45.wrapping_add(sum_67)),
        ];
        for (slot, partial) in group.iter_mut().zip(partials) {
            *slot = offset.wrapping_add(partial).to_le_bytes();
        }
        offset = offset.wrapping_add(partials[7]);
    }
    for slot in tail {
        offset = offset.wrapping_add(u32::from_le_bytes(*slot));
        *slot = offset.to_le_bytes();
    }
    offset
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoding::delta_binary_packed::test_support::{
        encode_delta_length_byte_array, encode_i32_stream,
    };

    /// Decodes the `row_count` values of `section` left after `decoder` into an output of
    /// `values_size` bytes of values.
    fn decode_rows(
        decoder: &mut DeltaLengthByteArrayDecoder,
        section: &[u8],
        values: &mut [u8],
        row_count: usize,
    ) -> Result<(ByteArrayDecoded, Vec<u8>), DecodeError> {
        let mut offsets = vec![0_u8; row_count * 4];
        let output = ByteArrayOutput {
            values,
            offsets: &mut offsets,
            base_offset: 0,
        };
        let outcome = decoder.decode_byte_arrays(section, output)?;
        Ok((outcome, offsets))
    }

    /// Decodes every value of `section` in batches of `batch_row_count` rows into a values
    /// buffer of `values_size` bytes, grown to the hint whenever a value does not fit.
    fn decode_all(
        section: &[u8],
        values_size: usize,
        batch_row_count: u32,
    ) -> Result<Vec<Vec<u8>>, DecodeError> {
        let mut decoder = DeltaLengthByteArrayDecoder::new(section)?;
        let mut count_left = decoder.lengths().value_count();
        let mut strings = Vec::with_capacity(count_left as usize);
        let mut buffer = vec![0_u8; values_size];
        while count_left > 0 {
            let row_count = count_left.min(batch_row_count) as usize;
            let (outcome, offsets) = decode_rows(&mut decoder, section, &mut buffer, row_count)?;
            let mut start = 0_usize;
            for end in &offsets.as_chunks::<4>().0[..outcome.rows as usize] {
                let end = u32::from_le_bytes(*end) as usize;
                strings.push(buffer[start..end].to_vec());
                start = end;
            }
            assert_eq!(start, outcome.dst_written as usize);
            assert_eq!(outcome.src_consumed, outcome.dst_written);
            count_left -= outcome.rows;
            if let Some(needed) = outcome.next_value_size {
                assert!(needed as usize > buffer.len() - start);
                if outcome.rows == 0 {
                    buffer.resize(needed as usize, 0);
                }
            }
        }
        assert_eq!(decoder.size_read() as usize, section.len());
        decoder.lengths().check_values_read()?;
        Ok(strings)
    }

    #[test]
    fn strings_round_trip_through_full_buffers() {
        let owned: Vec<Vec<u8>> = (0..300)
            .map(|index| {
                let byte = b'a' + u8::try_from(index % 26).unwrap();
                vec![byte; (index * 13) % 29]
            })
            .collect();
        let slices: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let section = encode_delta_length_byte_array(&slices);
        for values_size in [1, 7, 32, 200, 10_000] {
            for batch_row_count in [1, 17, 128, 300] {
                let strings = decode_all(&section, values_size, batch_row_count).unwrap();
                assert_eq!(
                    strings, owned,
                    "{values_size} bytes, {batch_row_count} rows"
                );
            }
        }
    }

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
            let mut buffer = vec![0_u8; rest.len()];
            let row_count = 300 - skip_count as usize;
            let (outcome, _) = decode_rows(&mut decoder, &section, &mut buffer, row_count).unwrap();
            assert_eq!(outcome.rows as usize, row_count);
            assert_eq!(outcome.next_value_size, None);
            assert_eq!(buffer, rest, "skip {skip_count}");
            assert_eq!(decoder.size_read() as usize, section.len());
        }
    }

    #[test]
    fn a_full_buffer_reports_the_size_left_in_the_section() {
        let section = encode_delta_length_byte_array(&[b"ab", b"cdef", b"ghijkl"]);
        let mut decoder = DeltaLengthByteArrayDecoder::new(&section).unwrap();
        let mut buffer = [0_u8; 3];
        let (outcome, _) = decode_rows(&mut decoder, &section, &mut buffer, 3).unwrap();
        assert_eq!(outcome.rows, 1);
        assert_eq!(outcome.next_value_size, Some(4));
        assert_eq!(decoder.value_size_left(&section), 10);
    }

    /// What reading `section`'s two or more values as byte arrays, skipping them, and
    /// reading them as 16-byte decimals each return.
    fn read_skip_and_convert(section: &[u8]) -> [Result<(), DecodeError>; 3] {
        let new = || DeltaLengthByteArrayDecoder::new(section).unwrap();
        let mut buffer = [0_u8; 64];
        let mut decimals = [0_u8; 32];
        [
            decode_rows(&mut new(), section, &mut buffer, 2).map(|_| ()),
            new().skip(section, 2),
            new().decode_decimals_128(section, &mut decimals),
        ]
    }

    #[test]
    fn negative_lengths_and_truncated_values_are_errors() {
        let mut negative = encode_i32_stream(&[3, -1, 2]);
        negative.extend_from_slice(b"abcde");
        let negative_length = Err(DecodeError::DeltaByteArray(
            DeltaByteArrayError::NegativeLength { length: -1 },
        ));
        assert_eq!(read_skip_and_convert(&negative), [negative_length; 3]);

        // 6 bytes, and the lengths add up to 7.
        let mut truncated = encode_i32_stream(&[3, 4]);
        truncated.extend_from_slice(b"abcdef");
        let truncated_values = Err(DecodeError::DeltaByteArray(DeltaByteArrayError::Truncated));
        assert_eq!(read_skip_and_convert(&truncated), [truncated_values; 3]);
    }

    #[test]
    fn shorter_section_returns_truncated_instead_of_panicking() {
        let section = encode_delta_length_byte_array(&[b"ab", b"cdef"]);
        let decoder = DeltaLengthByteArrayDecoder::new(&section).unwrap();
        let empty: &[u8] = &[];
        assert_eq!(decoder.value_size_left(empty), 0);
        let mut buffer = [0_u8; 16];
        let mut decimals = [0_u8; 32];
        assert_eq!(
            decode_rows(&mut decoder.clone(), empty, &mut buffer, 2).map(|_| ()),
            Err(DecodeError::DeltaByteArray(DeltaByteArrayError::Truncated))
        );
        assert_eq!(
            decoder.clone().skip(empty, 2),
            Err(DecodeError::DeltaByteArray(DeltaByteArrayError::Truncated))
        );
        assert_eq!(
            decoder.clone().decode_decimals_128(empty, &mut decimals),
            Err(DecodeError::DeltaByteArray(DeltaByteArrayError::Truncated))
        );
    }

    #[test]
    fn decimals_longer_than_their_output_are_errors() {
        let section = encode_delta_length_byte_array(&[&[1], &[1; 17], &[1; 33]]);
        let mut decimals = [0_u8; 96];
        assert_eq!(
            DeltaLengthByteArrayDecoder::new(&section)
                .unwrap()
                .decode_decimals_128(&section, &mut decimals[..32]),
            Err(DecodeError::DecimalTooWide {
                value_size: 17,
                value_size_max: 16,
            })
        );
        assert_eq!(
            DeltaLengthByteArrayDecoder::new(&section)
                .unwrap()
                .decode_decimals_256(&section, &mut decimals),
            Err(DecodeError::DecimalTooWide {
                value_size: 33,
                value_size_max: 32,
            })
        );
    }

    #[test]
    fn decimals_convert_from_big_endian_values_of_any_length() {
        let section =
            encode_delta_length_byte_array(&[&[], &[0x01], &[0xFF], &[0x01, 0x02], &[0x80; 16]]);
        let mut decoder = DeltaLengthByteArrayDecoder::new(&section).unwrap();
        let mut decimals = [0_u8; 80];
        decoder
            .decode_decimals_128(&section, &mut decimals)
            .unwrap();
        let integers: Vec<i128> = decimals
            .as_chunks::<16>()
            .0
            .iter()
            .map(|decimal| i128::from_le_bytes(*decimal))
            .collect();
        assert_eq!(
            integers,
            [0, 1, -1, 0x0102, i128::from_be_bytes([0x80; 16])]
        );
        assert_eq!(decoder.size_read() as usize, section.len());
    }

    proptest::proptest! {
        #[test]
        fn random_strings_round_trip_at_any_buffer_and_batch_size(
            strings in proptest::collection::vec(
                proptest::collection::vec(proptest::prelude::any::<u8>(), 0..40),
                0..200,
            ),
            values_size in 1_usize..128,
            batch_row_count in 1_u32..160,
        ) {
            let slices: Vec<&[u8]> = strings.iter().map(Vec::as_slice).collect();
            let section = encode_delta_length_byte_array(&slices);
            let decoded_strings = decode_all(&section, values_size, batch_row_count).unwrap();
            proptest::prop_assert_eq!(decoded_strings, strings);
        }
    }
}
