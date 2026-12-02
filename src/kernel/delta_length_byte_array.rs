//! Decoding and skipping `DELTA_LENGTH_BYTE_ARRAY` values sections into Arrow 32-bit
//! offsets and value bytes, or into 16- or 32-byte little-endian decimals.
//!
//! A section is a `DELTA_BINARY_PACKED` `INT32` stream of non-negative value lengths,
//! then the bytes of every value back to back. A batch's bytes are already contiguous, so
//! a batch decodes its lengths in L1-resident blocks straight into the caller's offsets,
//! turns them into offsets in place, and copies all its bytes in one `copy_from_slice`.

use super::byte_array::{ByteArrayDecoded, ByteArrayOutput, bounded_u32, byte_array_output_rows};
use super::convert::{convert_decimal_at_128, convert_decimal_at_256};
use super::delta_binary_packed::{DeltaDecoder, DeltaValueType};
use super::errors::DeltaByteArrayError;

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
pub struct DeltaLengthByteArrayDecoder {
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
    /// Returns [`DeltaByteArrayError::Lengths`] if the lengths stream is malformed or
    /// ends before its blocks do.
    pub fn new(section: &[u8]) -> Result<Self, DeltaByteArrayError> {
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
    pub const fn lengths(&self) -> &DeltaDecoder {
        &self.lengths
    }

    /// Bytes of the section through the last value read or skipped: all of it once every
    /// value is.
    #[must_use]
    pub const fn size_read(&self) -> u32 {
        self.values_offset
    }

    /// Bytes of the values not yet read or skipped.
    #[must_use]
    pub const fn value_size_left(&self, section: &[u8]) -> u64 {
        section.len() as u64 - self.values_offset as u64
    }

    /// Decodes the next values of `section` into `output`, one for each of its offsets,
    /// each offset the value's end from `output.base_offset`.
    ///
    /// Stops before the value that does not fit in `output.values`, at which the next call
    /// resumes, and reports its length in [`ByteArrayDecoded::next_value_size`].
    ///
    /// # Errors
    ///
    /// Returns [`DeltaByteArrayError`] if the lengths stream is malformed or holds fewer
    /// values than asked for, a length is negative, or the section ends before a value's
    /// bytes do.
    ///
    /// # Panics
    ///
    /// Panics if `output` is not one a decoder can be handed: offsets of four bytes, and
    /// values whose end fits an Arrow offset.
    pub fn decode_byte_arrays(
        &mut self,
        section: &[u8],
        output: ByteArrayOutput<'_>,
    ) -> Result<ByteArrayDecoded, DeltaByteArrayError> {
        let row_count = byte_array_output_rows(&output);
        let ByteArrayOutput {
            values: dst_values,
            offsets: dst_offsets,
            base_offset,
        } = output;
        let lengths_stream = &section[..self.values_start as usize];
        let values = &section[self.values_offset as usize..];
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
                    return Err(DeltaByteArrayError::NegativeLength { length });
                };
                if size > values.len() - size_written {
                    return Err(DeltaByteArrayError::Truncated);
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
    /// Returns [`DeltaByteArrayError`] if the lengths stream is malformed or holds fewer
    /// values than `count`, a length is negative, or the section ends before the values'
    /// bytes do.
    pub fn skip(&mut self, section: &[u8], count: u32) -> Result<(), DeltaByteArrayError> {
        let lengths_stream = &section[..self.values_start as usize];
        let values_size_left = self.value_size_left(section);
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
                return Err(first_negative_length(block));
            }
            // At most `u32::MAX` lengths of at most `i32::MAX`: below `u64::MAX`.
            size_skipped += block_size;
            if size_skipped > values_size_left {
                return Err(DeltaByteArrayError::Truncated);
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
    /// Returns [`DeltaByteArrayError`] if the lengths stream is malformed, a length is
    /// negative, a value is longer than 16 bytes, or the section ends before a value's
    /// bytes do.
    ///
    /// # Panics
    ///
    /// Panics if `dst.len()` is not a multiple of 16.
    pub fn decode_decimals_128(
        &mut self,
        section: &[u8],
        dst: &mut [u8],
    ) -> Result<(), DeltaByteArrayError> {
        self.decode_decimals::<16>(section, dst, convert_decimal_at_128)
    }

    /// Decodes the next `dst.len() / 32` values of `section`, big-endian two's-complement
    /// decimals, into 32-byte little-endian integers (`Decimal256`).
    ///
    /// # Errors
    ///
    /// Returns [`DeltaByteArrayError`] as [`Self::decode_decimals_128`] does, for values
    /// longer than 32 bytes.
    ///
    /// # Panics
    ///
    /// Panics if `dst.len()` is not a multiple of 32.
    pub fn decode_decimals_256(
        &mut self,
        section: &[u8],
        dst: &mut [u8],
    ) -> Result<(), DeltaByteArrayError> {
        self.decode_decimals::<32>(section, dst, convert_decimal_at_256)
    }

    #[inline]
    fn decode_decimals<const SIZE: usize>(
        &mut self,
        section: &[u8],
        dst: &mut [u8],
        convert: impl Fn(&[u8], usize, usize) -> [u8; SIZE],
    ) -> Result<(), DeltaByteArrayError> {
        let (outputs, rest) = dst.as_chunks_mut::<SIZE>();
        assert_eq!(rest.len(), 0);
        let lengths_stream = &section[..self.values_start as usize];
        let mut lengths = [[0_u8; 4]; LENGTH_BLOCK_COUNT];
        let mut position = self.values_offset as usize;
        // Bounded: one pass per block of `outputs`.
        for output_block in outputs.chunks_mut(LENGTH_BLOCK_COUNT) {
            let block = &mut lengths[..output_block.len()];
            self.lengths
                .decode(lengths_stream, block.as_flattened_mut())?;
            for (slot, output) in block.iter().zip(output_block) {
                let length = i32::from_le_bytes(*slot);
                let Ok(size) = usize::try_from(length) else {
                    return Err(DeltaByteArrayError::NegativeLength { length });
                };
                if size > SIZE {
                    return Err(DeltaByteArrayError::DecimalTooWide {
                        value_size: length.cast_unsigned(),
                        value_size_max: bounded_u32(SIZE),
                    });
                }
                if size > section.len() - position {
                    return Err(DeltaByteArrayError::Truncated);
                }
                *output = convert(section, position, size);
                position += size;
            }
        }
        self.values_offset = bounded_u32(position);
        Ok(())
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
mod tests;
