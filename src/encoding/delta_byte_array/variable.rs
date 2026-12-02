//! Rebuilding variable-width values, `BYTE_ARRAY`s, into Arrow offsets and value bytes:
//! each value's prefix copied from the value before it in the output.

use super::super::delta_length_byte_array::sum_lengths;
use super::super::plain::{ByteArrayDecoded, ByteArrayOutput, byte_array_output_rows};
use super::{
    DeltaByteArrayDecoder, DeltaByteArrayError, LENGTH_BLOCK_COUNT, LengthBlocks, LengthPair,
    LengthPairs, Rebuild, check_pair, prefix_too_long,
};
use crate::errors::DecodeError;
use crate::primitives::{bounded_u32, copy_bytes_slack, copy_prefix_within};

impl DeltaByteArrayDecoder {
    /// Decodes the next values of `section` into `output`, one for each of its offsets,
    /// each offset the value's end from `output.base_offset`, and leaves `previous`
    /// holding the last.
    ///
    /// Stops before the value that does not fit in `output.values`, at which the next call
    /// resumes, and reports its length in [`ByteArrayDecoded::next_value_size`].
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError`] if a length stream is malformed or holds fewer values than
    /// asked for, a length is negative, a prefix is longer than the value before it, or
    /// the section ends before a suffix does.
    ///
    /// # Panics
    ///
    /// Panics if `output` is not one a decoder can be handed: offsets of four bytes, and
    /// values whose end fits an Arrow offset.
    pub(crate) fn decode_byte_arrays(
        &mut self,
        section: &[u8],
        previous: &mut Vec<u8>,
        output: ByteArrayOutput<'_>,
    ) -> Result<ByteArrayDecoded, DecodeError> {
        let row_count = byte_array_output_rows(&output);
        let ByteArrayOutput {
            values,
            offsets,
            base_offset,
        } = output;
        let (offset_slots, _) = offsets.as_chunks_mut::<4>();
        let mut rebuild = Rebuild {
            suffixes: section
                .get(self.suffixes_offset as usize..)
                .ok_or(DeltaByteArrayError::Truncated)?,
            written: 0,
            suffix_position: 0,
            previous_start: 0,
            previous_size: previous.len(),
            offset: base_offset,
        };
        let mut lengths = LengthBlocks::new();
        let mut row_index = 0_usize;
        let mut next_value_size = None;
        // Bounded: every pass moves `row_index` forward by `block_count >= 1`, or stops.
        while row_index < row_count {
            let block_count = (row_count - row_index).min(LENGTH_BLOCK_COUNT);
            let decoder_before = *self;
            let pairs = self.decode_lengths(section, &mut lengths, block_count)?;
            let offsets_block = &mut offset_slots[row_index..row_index + block_count];
            // A call's first value takes its prefix from `previous`; every other, from the
            // value before it in `values`.
            let first_index = if row_index == 0 {
                let first = rebuild_first_byte_array(
                    pairs.get(0),
                    previous,
                    values,
                    &mut offsets_block[0],
                    &mut rebuild,
                )?;
                if let Some(size) = first {
                    *self = decoder_before;
                    next_value_size = Some(size);
                    break;
                }
                1
            } else {
                0
            };
            let rest = pairs.from(first_index);
            let offsets_rest = &mut offsets_block[first_index..];
            if byte_arrays_fit(rest, &rebuild, values.len()) {
                rebuild_byte_arrays(rest, values, offsets_rest, &mut rebuild)?;
                row_index += block_count;
                continue;
            }
            let stop = rebuild_byte_arrays_checked(rest, values, offsets_rest, &mut rebuild)?;
            if let Some((index, size)) = stop {
                // The length streams go back to the value that does not fit, where the
                // next call resumes.
                let read_count = first_index + index;
                *self = decoder_before;
                self.skip_lengths(section, bounded_u32(read_count))?;
                row_index += read_count;
                next_value_size = Some(size);
                break;
            }
            row_index += block_count;
        }
        if row_index > 0 {
            previous.clear();
            previous.extend_from_slice(&values[rebuild.previous_start..rebuild.written]);
        }
        self.suffixes_offset += bounded_u32(rebuild.suffix_position);
        Ok(ByteArrayDecoded {
            rows: bounded_u32(row_index),
            src_consumed: bounded_u32(rebuild.suffix_position),
            dst_written: bounded_u32(rebuild.written),
            next_value_size,
        })
    }
}

/// Rebuilds a call's first value, whose prefix is `previous`'s, at the front of `values`.
/// Returns its size, and writes nothing, when `values` cannot hold it.
#[inline]
fn rebuild_first_byte_array(
    pair: LengthPair,
    previous: &[u8],
    values: &mut [u8],
    offset_slot: &mut [u8; 4],
    rebuild: &mut Rebuild<'_>,
) -> Result<Option<u32>, DeltaByteArrayError> {
    let (prefix_size, suffix_size) = check_pair(pair, rebuild.previous_size)?;
    if suffix_size > rebuild.suffixes.len() {
        return Err(DeltaByteArrayError::Truncated);
    }
    let size = prefix_size + suffix_size;
    if size > values.len() {
        // A prefix and a suffix, each at most `i32::MAX`.
        return Ok(Some(u32::try_from(size).unwrap_or(u32::MAX)));
    }
    values[..prefix_size].copy_from_slice(&previous[..prefix_size]);
    values[prefix_size..size].copy_from_slice(&rebuild.suffixes[..suffix_size]);
    rebuild.previous_size = size;
    rebuild.written = size;
    rebuild.suffix_position = suffix_size;
    rebuild.offset += bounded_u32(size);
    *offset_slot = rebuild.offset.to_le_bytes();
    Ok(None)
}

/// Whether every length of `pairs` is non-negative and their values fit both the output
/// and the suffixes left, so [`rebuild_byte_arrays`] needs no other check than prefixes'.
#[inline]
fn byte_arrays_fit(pairs: LengthPairs<'_>, rebuild: &Rebuild<'_>, values_size: usize) -> bool {
    let (prefix_sign_bits, prefix_size) = sum_lengths(pairs.prefixes);
    let (suffix_sign_bits, suffix_size) = sum_lengths(pairs.suffixes);
    let values_size_left = (values_size - rebuild.written) as u64;
    let suffix_size_left = (rebuild.suffixes.len() - rebuild.suffix_position) as u64;
    (prefix_sign_bits | suffix_sign_bits) >= 0
        && prefix_size + suffix_size <= values_size_left
        && suffix_size <= suffix_size_left
}

/// Rebuilds the byte arrays of `pairs`, which [`byte_arrays_fit`] passed, into `values`
/// after the last one written, each prefix copied from the value before it there.
#[inline]
fn rebuild_byte_arrays(
    pairs: LengthPairs<'_>,
    values: &mut [u8],
    offset_slots: &mut [[u8; 4]],
    rebuild: &mut Rebuild<'_>,
) -> Result<(), DeltaByteArrayError> {
    let mut written = rebuild.written;
    let mut suffix_position = rebuild.suffix_position;
    let mut previous_start = rebuild.previous_start;
    let mut previous_size = rebuild.previous_size;
    let mut offset = rebuild.offset;
    for (pair, offset_slot) in pairs.iter().zip(offset_slots) {
        let prefix_size = pair.prefix.cast_unsigned() as usize;
        let suffix_size = pair.suffix.cast_unsigned() as usize;
        if prefix_size > previous_size {
            return Err(prefix_too_long(prefix_size, previous_size));
        }
        copy_prefix_within(values, previous_start, written, prefix_size);
        copy_bytes_slack(
            rebuild.suffixes,
            suffix_position,
            values,
            written + prefix_size,
            suffix_size,
        );
        let size = prefix_size + suffix_size;
        previous_start = written;
        previous_size = size;
        written += size;
        suffix_position += suffix_size;
        offset += pair.prefix.cast_unsigned() + pair.suffix.cast_unsigned();
        *offset_slot = offset.to_le_bytes();
    }
    rebuild.written = written;
    rebuild.suffix_position = suffix_position;
    rebuild.previous_start = previous_start;
    rebuild.previous_size = previous_size;
    rebuild.offset = offset;
    Ok(())
}

/// Rebuilds the byte arrays of `pairs` one at a time, each checked, as far as the first
/// that does not fit `values`: its index in `pairs` and its size, or `None` if all do.
#[cold]
#[inline(never)]
fn rebuild_byte_arrays_checked(
    pairs: LengthPairs<'_>,
    values: &mut [u8],
    offset_slots: &mut [[u8; 4]],
    rebuild: &mut Rebuild<'_>,
) -> Result<Option<(usize, u32)>, DeltaByteArrayError> {
    for (index, (pair, offset_slot)) in pairs.iter().zip(offset_slots).enumerate() {
        let (prefix_size, suffix_size) = check_pair(pair, rebuild.previous_size)?;
        if suffix_size > rebuild.suffixes.len() - rebuild.suffix_position {
            return Err(DeltaByteArrayError::Truncated);
        }
        let size = prefix_size + suffix_size;
        if size > values.len() - rebuild.written {
            // A prefix and a suffix, each at most `i32::MAX`.
            return Ok(Some((index, u32::try_from(size).unwrap_or(u32::MAX))));
        }
        let written = rebuild.written;
        values.copy_within(
            rebuild.previous_start..rebuild.previous_start + prefix_size,
            written,
        );
        values[written + prefix_size..written + size].copy_from_slice(
            &rebuild.suffixes[rebuild.suffix_position..rebuild.suffix_position + suffix_size],
        );
        rebuild.previous_start = written;
        rebuild.previous_size = size;
        rebuild.written += size;
        rebuild.suffix_position += suffix_size;
        rebuild.offset += bounded_u32(size);
        *offset_slot = rebuild.offset.to_le_bytes();
    }
    Ok(None)
}
