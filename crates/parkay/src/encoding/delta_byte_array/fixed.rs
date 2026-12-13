//! Rebuilding fixed-width values, a `FIXED_LEN_BYTE_ARRAY`'s, as stored: each value's
//! prefix copied from the value before it in the output.

use super::{
    DeltaByteArrayDecoder, DeltaValuesError, LENGTH_BLOCK_COUNT, LengthBlocks, LengthPair,
    LengthPairs, check_fixed_size, check_pair,
};
use crate::encoding::ValueWidth;
use crate::errors::DeltaByteArrayError;
use crate::primitives::{copy_bytes_slack, copy_prefix_within};

/// How far a fixed-width rebuild has progressed into its output and through the suffixes.
struct FixedRebuild<'a> {
    /// The suffixes from the call's first value's.
    suffixes: &'a [u8],
    /// Bytes written to the output.
    written: usize,
    /// Bytes of `suffixes` read.
    suffix_position: usize,
    /// Where in the output the last value written starts.
    previous_start: usize,
    /// Bytes of the last value written, or of the value before the call's first.
    previous_size: usize,
}

impl DeltaByteArrayDecoder {
    /// Decodes the next `dst.len() / width` values of `section`, of a
    /// `FIXED_LEN_BYTE_ARRAY(width)`, into `dst`, and leaves `previous` holding the last.
    ///
    /// # Errors
    ///
    /// Returns [`DeltaValuesError`] if a length stream is malformed or holds fewer values
    /// than asked for, a length is negative, a prefix is longer than the value before it,
    /// a value is not `width` bytes, or the section ends before a suffix does.
    ///
    /// # Panics
    ///
    /// Panics if `dst` is not a whole number of values, or `previous` is neither empty nor
    /// one value.
    pub(crate) fn decode_fixed(
        &mut self,
        section: &[u8],
        previous: &mut Vec<u8>,
        width: ValueWidth,
        dst: &mut [u8],
    ) -> Result<(), DeltaValuesError> {
        let width_usize = width.bytes_usize();
        assert!(dst.len().is_multiple_of(width_usize));
        // Every call and skip holds a value to the width, so `previous` is one or none.
        assert!(previous.is_empty() || previous.len() == width_usize);
        let row_count = dst.len() / width_usize;
        if row_count == 0 {
            return Ok(());
        }
        let mut rebuild = FixedRebuild {
            suffixes: self.remaining_suffixes(section)?,
            written: 0,
            suffix_position: 0,
            previous_start: 0,
            previous_size: previous.len(),
        };
        let mut lengths = LengthBlocks::new();
        let mut row_index = 0_usize;
        // Bounded: every pass moves `row_index` forward by `block_count >= 1`.
        while row_index < row_count {
            let block_count = (row_count - row_index).min(LENGTH_BLOCK_COUNT);
            let pairs = self.decode_lengths(section, &mut lengths, block_count)?;
            let first_index = if row_index == 0 {
                rebuild_first_fixed(pairs.get(0), previous, width, dst, &mut rebuild)?;
                1
            } else {
                0
            };
            let rest = pairs.from(first_index);
            let suffix_size_left = (rebuild.suffixes.len() - rebuild.suffix_position) as u64;
            match fixed_suffix_size(rest, width_usize) {
                // Note: the blend loads 16 suffix bytes a value, so it needs that many past
                // the block's; a page's last block takes the copying loop.
                Some(suffix_size) if width_usize == 16 && suffix_size + 16 <= suffix_size_left => {
                    rebuild_fixed_16(rest, dst, &mut rebuild);
                }
                Some(suffix_size) if suffix_size <= suffix_size_left => {
                    rebuild_fixed(rest, width_usize, dst, &mut rebuild);
                }
                Some(_) | None => rebuild_fixed_checked(rest, width, dst, &mut rebuild)?,
            }
            row_index += block_count;
        }
        previous.clear();
        previous.extend_from_slice(&dst[dst.len() - width_usize..]);
        let suffix_consumed = u32::try_from(rebuild.suffix_position)
            .ok()
            .ok_or(DeltaByteArrayError::Truncated)?;
        self.suffixes_offset = self
            .suffixes_offset
            .checked_add(suffix_consumed)
            .ok_or(DeltaByteArrayError::Truncated)?;
        Ok(())
    }
}

/// Rebuilds a call's first value, whose prefix is `previous`'s, at the front of `dst`.
#[inline]
fn rebuild_first_fixed(
    pair: LengthPair,
    previous: &[u8],
    width: ValueWidth,
    dst: &mut [u8],
    rebuild: &mut FixedRebuild<'_>,
) -> Result<(), DeltaByteArrayError> {
    let width_usize = width.bytes_usize();
    let (prefix_size, suffix_size) = check_pair(pair, rebuild.previous_size)?;
    check_fixed_size(prefix_size + suffix_size, width.bytes())?;
    if suffix_size > rebuild.suffixes.len() {
        return Err(DeltaByteArrayError::Truncated);
    }
    dst[..prefix_size].copy_from_slice(&previous[..prefix_size]);
    dst[prefix_size..width_usize].copy_from_slice(&rebuild.suffixes[..suffix_size]);
    rebuild.previous_size = width_usize;
    rebuild.written = width_usize;
    rebuild.suffix_position = suffix_size;
    Ok(())
}

/// The bytes of the suffixes of `pairs`, when every length is non-negative and every
/// value `width` bytes: then, if the suffixes left hold them, [`rebuild_fixed`] needs no
/// check.
#[inline]
pub(super) fn fixed_suffix_size(pairs: LengthPairs<'_>, width: usize) -> Option<u64> {
    // A width above `i32::MAX`, which no type has, takes the checked path.
    let width = i32::try_from(width).ok()?;
    let mut sign_bits = 0_i32;
    let mut mismatch_bits = 0_i32;
    let mut suffix_size = 0_u64;
    for pair in pairs.iter() {
        sign_bits |= pair.prefix | pair.suffix;
        mismatch_bits |= pair.prefix.wrapping_add(pair.suffix) ^ width;
        suffix_size += u64::from(pair.suffix.cast_unsigned());
    }
    (sign_bits >= 0 && mismatch_bits == 0).then_some(suffix_size)
}

/// `PREFIX_MASKS_16[size]` has the low `size` bytes set, for `size` in `0..=16`: the
/// prefix's bytes of a 16-byte value. Padded to 32 entries so an index masked with 31
/// needs no bounds check.
const PREFIX_MASKS_16: [u128; 32] = {
    let mut masks = [0_u128; 32];
    let mut size = 1;
    while size <= 16 {
        masks[size] = u128::MAX >> (128 - 8 * size);
        size += 1;
    }
    masks
};

/// Rebuilds the 16-byte values of `pairs`, which [`fixed_suffix_size`] passed with 16
/// suffix bytes to spare, into `dst` after the last one written: each value blended in a
/// register from the one before it and a 16-byte load of its suffix, without a branch
/// or a copy of a run-time size. The copying loop in its place measured 17.1% slower on
/// `flba16_delta_prefix` (`docs/perf/column-read.md`).
#[inline]
fn rebuild_fixed_16(pairs: LengthPairs<'_>, dst: &mut [u8], rebuild: &mut FixedRebuild<'_>) {
    let value_count = pairs.prefixes().len();
    if value_count == 0 {
        return;
    }
    let mut value = u128::from_le_bytes(load_16(dst, rebuild.previous_start));
    let mut suffix_position = rebuild.suffix_position;
    let values = &mut dst[rebuild.written..rebuild.written + value_count * 16];
    let (slots, _) = values.as_chunks_mut::<16>();
    for (pair, slot) in pairs.iter().zip(slots) {
        let prefix_size = pair.prefix.cast_unsigned();
        let suffix = u128::from_le_bytes(load_16(rebuild.suffixes, suffix_position));
        let mask = PREFIX_MASKS_16[(prefix_size & 31) as usize];
        let shift = (prefix_size & 15) * 8;
        value = (value & mask) | ((suffix << shift) & !mask);
        *slot = value.to_le_bytes();
        suffix_position += pair.suffix.cast_unsigned() as usize;
    }
    rebuild.suffix_position = suffix_position;
    rebuild.written += value_count * 16;
    rebuild.previous_start = rebuild.written - 16;
}

/// The 16 bytes of `bytes` from `start`, which the caller has checked are there.
#[inline(always)]
fn load_16(bytes: &[u8], start: usize) -> [u8; 16] {
    let mut block = [0_u8; 16];
    block.copy_from_slice(&bytes[start..start + 16]);
    block
}

/// Rebuilds the fixed-width values of `pairs`, which [`fixed_suffix_size`] passed, into
/// `dst` after the last one written, each prefix copied from the value before it there.
#[inline]
fn rebuild_fixed(
    pairs: LengthPairs<'_>,
    width: usize,
    dst: &mut [u8],
    rebuild: &mut FixedRebuild<'_>,
) {
    let mut written = rebuild.written;
    let mut suffix_position = rebuild.suffix_position;
    let mut previous_start = rebuild.previous_start;
    for pair in pairs.iter() {
        let prefix_size = pair.prefix.cast_unsigned() as usize;
        let suffix_size = pair.suffix.cast_unsigned() as usize;
        copy_prefix_within(dst, previous_start, written, prefix_size);
        copy_bytes_slack(
            rebuild.suffixes,
            suffix_position,
            dst,
            written + prefix_size,
            suffix_size,
        );
        previous_start = written;
        written += width;
        suffix_position += suffix_size;
    }
    rebuild.written = written;
    rebuild.suffix_position = suffix_position;
    rebuild.previous_start = previous_start;
}

/// Rebuilds the fixed-width values of `pairs` one at a time, each checked, to find the
/// first that is malformed.
#[cold]
#[inline(never)]
fn rebuild_fixed_checked(
    pairs: LengthPairs<'_>,
    width: ValueWidth,
    dst: &mut [u8],
    rebuild: &mut FixedRebuild<'_>,
) -> Result<(), DeltaByteArrayError> {
    let width_usize = width.bytes_usize();
    for pair in pairs.iter() {
        let (prefix_size, suffix_size) = check_pair(pair, width_usize)?;
        check_fixed_size(prefix_size + suffix_size, width.bytes())?;
        if suffix_size > rebuild.suffixes.len() - rebuild.suffix_position {
            return Err(DeltaByteArrayError::Truncated);
        }
        let written = rebuild.written;
        dst.copy_within(
            rebuild.previous_start..rebuild.previous_start + prefix_size,
            written,
        );
        dst[written + prefix_size..written + width_usize].copy_from_slice(
            &rebuild.suffixes[rebuild.suffix_position..rebuild.suffix_position + suffix_size],
        );
        rebuild.previous_start = written;
        rebuild.written += width_usize;
        rebuild.suffix_position += suffix_size;
    }
    Ok(())
}
