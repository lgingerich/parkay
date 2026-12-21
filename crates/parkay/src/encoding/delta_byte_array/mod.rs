//! Wire-level `DELTA_BYTE_ARRAY` (prefix-encoded) decoder, skipper, and fixed-width
//! rebuilding.
//!
//! A section holds two `DELTA_BINARY_PACKED` `INT32` streams (prefix lengths, then suffix
//! lengths) followed by concatenated suffix bytes; value `i` is `prev[..prefix[i]]` plus
//! `suffix[i]`. Lengths are decoded in 512-value stack blocks; callers own the `previous`
//! buffer across steps.
//!
//! Arrow-layout materialization (`BYTE_ARRAY` 32-bit offsets and decimal conversions)
//! lives in `column::layout`, and the per-page state in `column::page::values`.

use super::delta_binary_packed::{DeltaDecoder, DeltaValueType, encode_delta_binary_packed_i32};
use super::{DeltaValuesError, LENGTH_BLOCK_COUNT, sum_delta_lengths};
use crate::errors::{DeltaByteArrayError, DeltaError};
use crate::primitives::{BitsMut, FIXED_COPY_LEN, any_bit_set, copy_bytes_slack};

mod fixed;

/// The decoder of one `DELTA_BYTE_ARRAY` values section: where its reads are in the two
/// length streams and in the suffixes after them.
///
/// Holds positions and counts only, so it is `Copy`, and every call is handed the same
/// section. The value before the next one is the caller's to keep (`previous`).
///
/// After any decoding or skipping method returns `Err`, the decoder's state is
/// unspecified; callers that need to retry or inspect partial progress must copy it
/// beforehand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DeltaByteArrayDecoder {
    prefix_lengths: DeltaDecoder,
    suffix_lengths: DeltaDecoder,
    /// Byte offset in the section where the suffix lengths stream starts: where the
    /// prefix lengths stream ends.
    suffix_lengths_start: u32,
    /// Byte offset in the section of the first suffix byte: where the suffix lengths
    /// stream ends.
    suffixes_start: u32,
    /// Byte offset in the section of the next value's suffix.
    suffixes_offset: u32,
}

impl Default for DeltaByteArrayDecoder {
    /// The decoder of an empty section, which holds no values.
    fn default() -> Self {
        let empty = DeltaDecoder::empty(DeltaValueType::Int32);
        Self {
            prefix_lengths: empty,
            suffix_lengths: empty,
            suffix_lengths_start: 0,
            suffixes_start: 0,
            suffixes_offset: 0,
        }
    }
}

impl DeltaByteArrayDecoder {
    /// A decoder at the first value of `section`, both length headers checked and the
    /// ends of both streams found, without unpacking any length.
    ///
    /// An empty `section` holds no values: a page of nothing but nulls may store none.
    ///
    /// # Errors
    ///
    /// Returns [`DeltaValuesError`] if a length stream is malformed or ends before its
    /// blocks do, or the two hold different counts of values.
    pub(crate) fn new(section: &[u8]) -> Result<Self, DeltaValuesError> {
        let (prefix_lengths, suffix_lengths_start) =
            DeltaDecoder::new_with_end_offset(section, DeltaValueType::Int32)?;
        let suffix_section = &section[suffix_lengths_start as usize..];
        let (suffix_lengths, suffix_lengths_size) =
            DeltaDecoder::new_with_end_offset(suffix_section, DeltaValueType::Int32)?;
        if suffix_lengths.value_count() != prefix_lengths.value_count() {
            return Err(DeltaByteArrayError::LengthCounts {
                prefix_count: prefix_lengths.value_count(),
                suffix_count: suffix_lengths.value_count(),
            }
            .into());
        }
        let suffixes_start = suffix_lengths_start
            .checked_add(suffix_lengths_size)
            .ok_or(DeltaError::HeaderOverflow)?;
        Ok(Self {
            prefix_lengths,
            suffix_lengths,
            suffix_lengths_start,
            suffixes_start,
            suffixes_offset: suffixes_start,
        })
    }

    /// The stream of prefix lengths: its header's value count is the section's, and the
    /// suffix lengths stream's is the same.
    #[must_use]
    pub(crate) const fn prefix_lengths(&self) -> &DeltaDecoder {
        &self.prefix_lengths
    }

    /// Bytes of the section through the last value read or skipped: all of it once every
    /// value is.
    #[must_use]
    pub(crate) const fn size_read(&self) -> u64 {
        self.suffixes_offset as u64
    }

    /// Sub-slices of `section` holding the prefix and suffix `DELTA_BINARY_PACKED` length
    /// streams.
    #[inline]
    fn length_streams<'a>(
        &self,
        section: &'a [u8],
    ) -> Result<(&'a [u8], &'a [u8]), DeltaByteArrayError> {
        let suffix_lengths_start = self.suffix_lengths_start as usize;
        let suffixes_start = self.suffixes_start as usize;
        let prefix_stream = section
            .get(..suffix_lengths_start)
            .ok_or(DeltaByteArrayError::Truncated)?;
        let suffix_stream = section
            .get(suffix_lengths_start..suffixes_start)
            .ok_or(DeltaByteArrayError::Truncated)?;
        Ok((prefix_stream, suffix_stream))
    }

    /// Sub-slice of `section` holding the unread suffix bytes.
    #[inline]
    pub(crate) fn remaining_suffixes<'a>(
        &self,
        section: &'a [u8],
    ) -> Result<&'a [u8], DeltaByteArrayError> {
        section
            .get(self.suffixes_offset as usize..)
            .ok_or(DeltaByteArrayError::Truncated)
    }

    /// Advances the unread suffix-bytes cursor by `byte_count`.
    #[inline]
    pub(crate) const fn advance_suffixes(&mut self, byte_count: u32) {
        self.suffixes_offset += byte_count;
    }

    /// Bytes of the values not yet read or skipped, each one's prefix and suffix: what an
    /// output must hold to read the rest of the section. Decodes the prefix lengths left.
    ///
    /// # Errors
    ///
    /// Returns [`DeltaValuesError`] if the rest of the prefix lengths stream is malformed
    /// or holds a negative length, or if `section` is shorter than the slice validated by
    /// [`Self::new`].
    pub(crate) fn value_size_left(&self, section: &[u8]) -> Result<u64, DeltaValuesError> {
        let (prefixes_stream, _) = self.length_streams(section)?;
        let suffixes = self.remaining_suffixes(section)?;
        let mut prefix_lengths = self.prefix_lengths;
        let count_left = prefix_lengths.value_count_left();
        let prefix_size =
            sum_delta_lengths(&mut prefix_lengths, prefixes_stream, count_left, None)?;
        Ok(suffixes.len() as u64 + prefix_size)
    }

    /// Passes over the next `count` values of `section` without writing them, and leaves
    /// `previous` holding the last. Values of a `FIXED_LEN_BYTE_ARRAY` (`fixed_width`
    /// `Some`) are held to its width, as a read holds them.
    ///
    /// A block of values has its lengths checked ([`check_block_lengths`]), and only its
    /// last value is rebuilt, back to front ([`rebuild_last_value`]). Rebuilding every
    /// value front to back measured 1.9 to 4.4 times slower on `read_sparse`
    /// (`docs/perf/column-read.md`).
    ///
    /// # Errors
    ///
    /// Returns [`DeltaValuesError`] if a length stream is malformed or holds fewer values
    /// than `count`, a length is negative, a prefix is longer than the value before it, a
    /// value is not `fixed_width` bytes, or the section ends before a suffix does.
    pub(crate) fn skip(
        &mut self,
        section: &[u8],
        previous: &mut Vec<u8>,
        fixed_width: Option<u32>,
        count: u32,
    ) -> Result<(), DeltaValuesError> {
        self.for_each_checked_block(
            section,
            previous,
            fixed_width,
            count,
            |_done, pairs, block_suffixes, checked, previous| {
                rebuild_last_value(pairs, block_suffixes, previous, checked.last_size);
            },
        )
    }

    /// Evaluates `matches(value)` directly over the next `count` prefix-encoded values in
    /// `section`, rebuilding each value in place in `previous` (without copying shared
    /// prefixes), combining results into `selection` with bitwise AND, and advancing the
    /// decoder past those values.
    ///
    /// Unselected 512-value blocks check lengths and rebuild only the block's last value
    /// back to front via [`rebuild_last_value`], without reconstructing intermediate rows.
    ///
    /// # Errors
    ///
    /// Returns [`DeltaValuesError`] under the same conditions as [`Self::skip`].
    pub(crate) fn eval(
        &mut self,
        section: &[u8],
        previous: &mut Vec<u8>,
        fixed_width: Option<u32>,
        selection: BitsMut<'_>,
        count: u32,
        mut matches: impl FnMut(&[u8]) -> bool,
    ) -> Result<(), DeltaValuesError> {
        if count == 0 {
            return Ok(());
        }
        let BitsMut {
            bytes: sel_bytes,
            bit_offset: sel_bit_offset,
        } = selection;
        assert!((sel_bit_offset + count as usize).div_ceil(8) <= sel_bytes.len());
        debug_assert!(u32::try_from(sel_bit_offset).is_ok());
        let sel_bit_offset_u32 = sel_bit_offset as u32;

        self.for_each_checked_block(
            section,
            previous,
            fixed_width,
            count,
            |done, pairs, block_suffixes, checked, previous| {
                let block_count_u32 = pairs.prefixes().len() as u32;
                if !any_bit_set(sel_bytes, sel_bit_offset_u32 + done, block_count_u32) {
                    rebuild_last_value(pairs, block_suffixes, previous, checked.last_size);
                    return;
                }
                // Grow `previous` once per 512-row block with `FIXED_COPY_LEN` bytes of
                // slack so short suffixes (`<= 32` bytes) copy via `copy_bytes_slack`.
                let needed = checked.value_size_max + FIXED_COPY_LEN;
                if previous.len() < needed {
                    previous.resize(needed, 0);
                }
                let buf = previous.as_mut_slice();
                let base_bit = sel_bit_offset + done as usize;
                let mut local_pos = 0_usize;
                for (idx, pair) in pairs.iter().enumerate() {
                    let prefix_size = pair.prefix.cast_unsigned() as usize;
                    let suffix_size = pair.suffix.cast_unsigned() as usize;
                    let value_len = prefix_size + suffix_size;
                    copy_bytes_slack(block_suffixes, local_pos, buf, prefix_size, suffix_size);
                    local_pos += suffix_size;
                    let bit = base_bit + idx;
                    let byte_idx = bit >> 3;
                    let mask = 1_u8 << (bit & 7);
                    if sel_bytes[byte_idx] & mask != 0 && !matches(&buf[..value_len]) {
                        sel_bytes[byte_idx] &= !mask;
                    }
                }
                previous.truncate(checked.last_size);
            },
        )
    }

    /// Walks `count` values of `section` in validated 512-value blocks, invoking
    /// `on_block` for each checked block and committing `self.suffixes_offset` at the end.
    #[inline]
    fn for_each_checked_block(
        &mut self,
        section: &[u8],
        previous: &mut Vec<u8>,
        fixed_width: Option<u32>,
        count: u32,
        mut on_block: impl FnMut(u32, LengthPairs<'_>, &[u8], BlockLengths, &mut Vec<u8>),
    ) -> Result<(), DeltaValuesError> {
        let suffixes = self.remaining_suffixes(section)?;
        let mut suffix_position = 0_usize;
        let mut lengths = LengthBlocks::new();
        let mut done = 0_u32;
        // Bounded: every pass takes `block_count >= 1` off `count - done`.
        while done < count {
            let block_count = (count - done).min(LENGTH_BLOCK_COUNT as u32);
            let pairs = self.decode_lengths(section, &mut lengths, block_count as usize)?;
            let checked = check_block_lengths(pairs, previous.len(), fixed_width)?;
            let suffix_size_left = (suffixes.len() - suffix_position) as u64;
            if checked.suffix_size > suffix_size_left {
                return Err(DeltaByteArrayError::Truncated.into());
            }
            let block_suffix_size = usize::try_from(checked.suffix_size)
                .ok()
                .ok_or(DeltaByteArrayError::Truncated)?;
            let block_end = suffix_position
                .checked_add(block_suffix_size)
                .ok_or(DeltaByteArrayError::Truncated)?;
            let block_suffixes = &suffixes[suffix_position..block_end];
            on_block(done, pairs, block_suffixes, checked, previous);
            suffix_position = block_end;
            done += block_count;
        }
        self.commit_suffixes(suffix_position)?;
        Ok(())
    }

    /// Advances `self.suffixes_offset` by `consumed` bytes with overflow checking.
    #[inline]
    fn commit_suffixes(&mut self, consumed: usize) -> Result<(), DeltaByteArrayError> {
        let suffix_consumed = u32::try_from(consumed)
            .ok()
            .ok_or(DeltaByteArrayError::Truncated)?;
        self.suffixes_offset = self
            .suffixes_offset
            .checked_add(suffix_consumed)
            .ok_or(DeltaByteArrayError::Truncated)?;
        Ok(())
    }

    /// Decodes the next `count` prefix and suffix lengths into `lengths`.
    #[inline]
    pub(crate) fn decode_lengths<'a>(
        &mut self,
        section: &[u8],
        lengths: &'a mut LengthBlocks,
        count: usize,
    ) -> Result<LengthPairs<'a>, DeltaValuesError> {
        let (prefix_stream, suffix_stream) = self.length_streams(section)?;
        let prefixes = &mut lengths.prefixes[..count];
        let suffixes = &mut lengths.suffixes[..count];
        self.prefix_lengths
            .decode(prefix_stream, prefixes.as_flattened_mut())?;
        self.suffix_lengths
            .decode(suffix_stream, suffixes.as_flattened_mut())?;
        Ok(LengthPairs { prefixes, suffixes })
    }

    /// Passes over the next `count` prefix and suffix lengths.
    #[inline]
    pub(crate) fn skip_lengths(
        &mut self,
        section: &[u8],
        count: u32,
    ) -> Result<(), DeltaValuesError> {
        let (prefix_stream, suffix_stream) = self.length_streams(section)?;
        self.prefix_lengths.skip(prefix_stream, count)?;
        self.suffix_lengths.skip(suffix_stream, count)?;
        Ok(())
    }
}

/// The stack blocks a call decodes prefix and suffix lengths into.
pub(crate) struct LengthBlocks {
    prefixes: [[u8; 4]; LENGTH_BLOCK_COUNT],
    suffixes: [[u8; 4]; LENGTH_BLOCK_COUNT],
}

impl LengthBlocks {
    pub(crate) const fn new() -> Self {
        Self {
            prefixes: [[0; 4]; LENGTH_BLOCK_COUNT],
            suffixes: [[0; 4]; LENGTH_BLOCK_COUNT],
        }
    }
}

/// One value's prefix and suffix lengths, as the streams hold them.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LengthPair {
    pub(crate) prefix: i32,
    pub(crate) suffix: i32,
}

/// A block of values' prefix and suffix lengths, side by side, as little-endian bytes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LengthPairs<'a> {
    prefixes: &'a [[u8; 4]],
    suffixes: &'a [[u8; 4]],
}

impl<'a> LengthPairs<'a> {
    #[inline]
    pub(crate) const fn prefixes(self) -> &'a [[u8; 4]] {
        self.prefixes
    }

    #[inline]
    pub(crate) const fn suffixes(self) -> &'a [[u8; 4]] {
        self.suffixes
    }

    #[inline]
    pub(crate) fn get(self, index: usize) -> LengthPair {
        LengthPair {
            prefix: i32::from_le_bytes(self.prefixes[index]),
            suffix: i32::from_le_bytes(self.suffixes[index]),
        }
    }

    /// The pairs from `index` on.
    #[inline]
    pub(crate) fn from(self, index: usize) -> Self {
        Self {
            prefixes: &self.prefixes[index..],
            suffixes: &self.suffixes[index..],
        }
    }

    #[inline]
    pub(crate) fn iter(
        self,
    ) -> impl DoubleEndedIterator<Item = LengthPair> + ExactSizeIterator + 'a {
        self.prefixes
            .iter()
            .zip(self.suffixes)
            .map(|(prefix, suffix)| LengthPair {
                prefix: i32::from_le_bytes(*prefix),
                suffix: i32::from_le_bytes(*suffix),
            })
    }
}

/// Checks a value's lengths: neither negative, and its prefix no longer than the
/// `previous_size` bytes of the value before it. Returns both, as sizes.
#[inline(always)]
pub(crate) fn check_pair(
    pair: LengthPair,
    previous_size: usize,
) -> Result<(usize, usize), DeltaByteArrayError> {
    let Ok(prefix_size) = usize::try_from(pair.prefix) else {
        return Err(DeltaByteArrayError::NegativeLength {
            length: pair.prefix,
        });
    };
    let Ok(suffix_size) = usize::try_from(pair.suffix) else {
        return Err(DeltaByteArrayError::NegativeLength {
            length: pair.suffix,
        });
    };
    if prefix_size > previous_size {
        return Err(prefix_too_long(prefix_size, previous_size));
    }
    Ok((prefix_size, suffix_size))
}

#[cold]
pub(crate) fn prefix_too_long(prefix_size: usize, previous_size: usize) -> DeltaByteArrayError {
    DeltaByteArrayError::PrefixTooLong {
        prefix_size: prefix_size as u32,
        previous_size: previous_size as u32,
    }
}

/// What a block of checked values' lengths add up to.
struct BlockLengths {
    /// Bytes of the block's last value.
    last_size: usize,
    /// Maximum byte length of any value in the block.
    value_size_max: usize,
    /// Bytes of the block's suffixes.
    suffix_size: u64,
}

/// Checks the lengths of a block of values, the first after a value of `previous_size`
/// bytes, as a read checks them, but for whether the suffixes are there.
///
/// Values of a `FIXED_LEN_BYTE_ARRAY` (`fixed_width` `Some`) are checked a block at a
/// time: when every one is the width, no prefix is longer than the value before it but
/// perhaps the first's, before which may be none. Any other block, or one that fails
/// that check, is checked a value at a time, to find which is malformed.
fn check_block_lengths(
    pairs: LengthPairs<'_>,
    previous_size: usize,
    fixed_width: Option<u32>,
) -> Result<BlockLengths, DeltaByteArrayError> {
    if let Some(width) = fixed_width {
        check_pair(pairs.get(0), previous_size)?;
        let width = width as usize;
        if let Some(suffix_size) = fixed::fixed_suffix_size(pairs, width) {
            return Ok(BlockLengths {
                last_size: width,
                value_size_max: width,
                suffix_size,
            });
        }
    }
    let mut size = previous_size;
    let mut max_size = previous_size;
    let mut suffix_size = 0_u64;
    for pair in pairs.iter() {
        let (prefix_size, value_suffix_size) = check_pair(pair, size)?;
        size = prefix_size + value_suffix_size;
        max_size = max_size.max(size);
        if let Some(expected) = fixed_width {
            check_fixed_size(size, expected)?;
        }
        suffix_size += value_suffix_size as u64;
    }
    Ok(BlockLengths {
        last_size: size,
        value_size_max: max_size,
        suffix_size,
    })
}

/// Rebuilds in `previous`, which holds the value before a block of values whose lengths
/// [`check_block_lengths`] passed, the block's last value, `size` bytes, from `suffixes`,
/// the block's suffixes back to back.
///
/// Back to front: the last value's bytes from its prefix on are its suffix's; those
/// before, the value before it's, as far back as a shorter prefix; and so on, down to
/// the bytes of the value before the block, which stay in `previous`. Each value is at
/// least as long as the next one's prefix, so every copy is inside one suffix.
fn rebuild_last_value(
    pairs: LengthPairs<'_>,
    suffixes: &[u8],
    previous: &mut Vec<u8>,
    size: usize,
) {
    previous.resize(size, 0);
    let mut size_needed = size;
    let mut suffix_end = suffixes.len();
    for pair in pairs.iter().rev() {
        if size_needed == 0 {
            break;
        }
        let prefix_size = pair.prefix.cast_unsigned() as usize;
        let suffix_start = suffix_end - pair.suffix.cast_unsigned() as usize;
        if prefix_size < size_needed {
            let copy_size = size_needed - prefix_size;
            debug_assert!(suffix_start + copy_size <= suffix_end);
            previous[prefix_size..size_needed]
                .copy_from_slice(&suffixes[suffix_start..suffix_start + copy_size]);
            size_needed = prefix_size;
        }
        suffix_end = suffix_start;
    }
}

/// Checks that a value of a `FIXED_LEN_BYTE_ARRAY` of `expected` bytes is that size.
#[inline(always)]
pub(crate) fn check_fixed_size(size: usize, expected: u32) -> Result<(), DeltaByteArrayError> {
    if size != expected as usize {
        return Err(DeltaByteArrayError::FixedValueSize {
            expected,
            // A prefix and a suffix, each at most `i32::MAX`.
            found: u32::try_from(size).unwrap_or(u32::MAX),
        });
    }
    Ok(())
}

/// Computes the longest common prefix byte length of `a` and `b` using 8-byte little-endian
/// word XOR + `trailing_zeros() / 8` (endian-independent).
#[must_use]
#[inline]
pub(crate) fn common_prefix_len(a: &[u8], b: &[u8]) -> usize {
    let limit = a.len().min(b.len());
    let mut matched = 0_usize;
    while matched + 8 <= limit {
        let wa = u64::from_le_bytes([
            a[matched],
            a[matched + 1],
            a[matched + 2],
            a[matched + 3],
            a[matched + 4],
            a[matched + 5],
            a[matched + 6],
            a[matched + 7],
        ]);
        let wb = u64::from_le_bytes([
            b[matched],
            b[matched + 1],
            b[matched + 2],
            b[matched + 3],
            b[matched + 4],
            b[matched + 5],
            b[matched + 6],
            b[matched + 7],
        ]);
        let diff = wa ^ wb;
        if diff != 0 {
            return matched + (diff.trailing_zeros() as usize >> 3);
        }
        matched += 8;
    }
    while matched < limit && a[matched] == b[matched] {
        matched += 1;
    }
    matched
}

/// Encodes `PLAIN`-encoded `BYTE_ARRAY` values (`[len: u32 LE][bytes]...`) into
/// `DELTA_BYTE_ARRAY` appended to `out`, reusing `prefix_scratch` and `suffix_scratch`.
pub(crate) fn encode_delta_byte_array_plain(
    plain_values: &[u8],
    out: &mut Vec<u8>,
    prefix_scratch: &mut Vec<i32>,
    suffix_scratch: &mut Vec<i32>,
) {
    prefix_scratch.clear();
    suffix_scratch.clear();
    let mut prev: &[u8] = &[];
    let mut pos = 0_usize;
    let mut suffix_bytes = 0_usize;
    while pos < plain_values.len() {
        let len = u32::from_le_bytes([
            plain_values[pos],
            plain_values[pos + 1],
            plain_values[pos + 2],
            plain_values[pos + 3],
        ]) as usize;
        pos += 4;
        let cur = &plain_values[pos..pos + len];
        pos += len;
        let prefix = if prefix_scratch.is_empty() {
            0
        } else {
            common_prefix_len(prev, cur)
        };
        let suffix = len - prefix;
        prefix_scratch.push((prefix as u32).cast_signed());
        suffix_scratch.push((suffix as u32).cast_signed());
        suffix_bytes += suffix;
        prev = cur;
    }
    encode_delta_binary_packed_i32(prefix_scratch, out);
    encode_delta_binary_packed_i32(suffix_scratch, out);
    out.reserve(suffix_bytes);

    pos = 0;
    let mut idx = 0_usize;
    while pos < plain_values.len() {
        let len = u32::from_le_bytes([
            plain_values[pos],
            plain_values[pos + 1],
            plain_values[pos + 2],
            plain_values[pos + 3],
        ]) as usize;
        pos += 4;
        let prefix = prefix_scratch[idx].cast_unsigned() as usize;
        out.extend_from_slice(&plain_values[pos + prefix..pos + len]);
        pos += len;
        idx += 1;
    }
}

/// Encodes contiguous `FIXED_LEN_BYTE_ARRAY` values (each `width` bytes) into
/// `DELTA_BYTE_ARRAY` appended to `out`, reusing `prefix_scratch` and `suffix_scratch`.
pub(crate) fn encode_delta_byte_array_fixed(
    fixed_values: &[u8],
    width: usize,
    out: &mut Vec<u8>,
    prefix_scratch: &mut Vec<i32>,
    suffix_scratch: &mut Vec<i32>,
) {
    debug_assert!(width > 0);
    debug_assert!(fixed_values.len().is_multiple_of(width));
    prefix_scratch.clear();
    suffix_scratch.clear();
    let mut prev: &[u8] = &[];
    let mut suffix_bytes = 0_usize;
    for cur in fixed_values.chunks_exact(width) {
        let prefix = if prefix_scratch.is_empty() {
            0
        } else {
            common_prefix_len(prev, cur)
        };
        let suffix = width - prefix;
        prefix_scratch.push((prefix as u32).cast_signed());
        suffix_scratch.push((suffix as u32).cast_signed());
        suffix_bytes += suffix;
        prev = cur;
    }
    encode_delta_binary_packed_i32(prefix_scratch, out);
    encode_delta_binary_packed_i32(suffix_scratch, out);
    out.reserve(suffix_bytes);
    for (cur, &pfx) in fixed_values.chunks_exact(width).zip(prefix_scratch.iter()) {
        out.extend_from_slice(&cur[pfx.cast_unsigned() as usize..]);
    }
}

#[cfg(test)]
mod tests;
