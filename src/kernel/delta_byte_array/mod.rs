//! Decoding and skipping `DELTA_BYTE_ARRAY` (prefix-encoded) values sections of
//! `BYTE_ARRAY` and `FIXED_LEN_BYTE_ARRAY` values, as stored or converted to 16- or
//! 32-byte little-endian decimals.
//!
//! A section is a `DELTA_BINARY_PACKED` `INT32` stream of prefix lengths, a second one of
//! suffix lengths, then every suffix's bytes back to back. Value `i` is the first
//! `prefix[i]` bytes of value `i - 1` (of nothing, for the first) followed by suffix `i`.
//!
//! Each value depends on the one before it, so values are rebuilt one at a time, from
//! 512-value blocks of both lengths decoded onto the stack. A value's prefix is copied
//! from the value before it where that was just written to the output, with a fixed
//! 32-byte copy when it is short. The value before a call's first is the caller's
//! `previous` buffer, which every call leaves holding the last value it read or skipped:
//! the one buffer a kernel here grows, to the longest value it has held.
//!
//! # How to read this module
//!
//! - `mod.rs`: [`DeltaByteArrayDecoder`], the streams' headers, skips, and the checks of
//!   a value's lengths every output form shares.
//! - `variable.rs`: byte arrays, into Arrow offsets and value bytes.
//! - `fixed.rs`: `FIXED_LEN_BYTE_ARRAY` values, as stored.
//! - `decimal.rs`: decimals of either, converted to 16- or 32-byte integers.

use super::byte_array::bounded_u32;
use super::delta_binary_packed::{DeltaDecoder, DeltaValueType};
use super::delta_length_byte_array::{first_negative_length, sum_lengths};
use super::errors::DeltaByteArrayError;

mod decimal;
mod fixed;
mod variable;

/// Prefix and suffix lengths decoded onto the stack at a time: 4 KiB of both, which
/// amortizes the decoders' per-call setup and stays in L1.
const LENGTH_BLOCK_COUNT: usize = 512;

/// The decoder of one `DELTA_BYTE_ARRAY` values section: where its reads are in the two
/// length streams and in the suffixes after them.
///
/// Holds positions and counts only, so it is `Copy`, and every call is handed the same
/// section. The value before the next one is the caller's to keep (`previous`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeltaByteArrayDecoder {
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
    /// Returns [`DeltaByteArrayError`] if a length stream is malformed or ends before its
    /// blocks do, or the two hold different counts of values.
    pub fn new(section: &[u8]) -> Result<Self, DeltaByteArrayError> {
        let prefix_lengths = DeltaDecoder::new(section, DeltaValueType::Int32)?;
        let suffix_lengths_start = prefix_lengths.end_offset(section)?;
        let suffix_section = &section[suffix_lengths_start as usize..];
        let suffix_lengths = DeltaDecoder::new(suffix_section, DeltaValueType::Int32)?;
        if suffix_lengths.value_count() != prefix_lengths.value_count() {
            return Err(DeltaByteArrayError::LengthCounts {
                prefix_count: prefix_lengths.value_count(),
                suffix_count: suffix_lengths.value_count(),
            });
        }
        let suffixes_start = suffix_lengths_start + suffix_lengths.end_offset(suffix_section)?;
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
    pub const fn prefix_lengths(&self) -> &DeltaDecoder {
        &self.prefix_lengths
    }

    /// Bytes of the section through the last value read or skipped: all of it once every
    /// value is.
    #[must_use]
    pub const fn size_read(&self) -> u32 {
        self.suffixes_offset
    }

    /// Bytes of the values not yet read or skipped, each one's prefix and suffix: what an
    /// output must hold to read the rest of the section. Decodes the prefix lengths left.
    ///
    /// # Errors
    ///
    /// Returns [`DeltaByteArrayError`] if the rest of the prefix lengths stream is
    /// malformed or holds a negative length.
    pub fn value_size_left(&self, section: &[u8]) -> Result<u64, DeltaByteArrayError> {
        let prefixes_stream = &section[..self.suffix_lengths_start as usize];
        let mut prefix_lengths = self.prefix_lengths;
        let mut lengths = [[0_u8; 4]; LENGTH_BLOCK_COUNT];
        let mut size = section.len() as u64 - u64::from(self.suffixes_offset);
        let mut count_left = prefix_lengths.value_count_left() as usize;
        // Bounded: every pass takes `block_count >= 1` off `count_left`.
        while count_left > 0 {
            let block_count = count_left.min(LENGTH_BLOCK_COUNT);
            let block = &mut lengths[..block_count];
            prefix_lengths.decode(prefixes_stream, block.as_flattened_mut())?;
            let (sign_bits, block_size) = sum_lengths(block);
            if sign_bits < 0 {
                return Err(first_negative_length(block));
            }
            // At most `u32::MAX` lengths of at most `i32::MAX`: below `u64::MAX`.
            size += block_size;
            count_left -= block_count;
        }
        Ok(size)
    }

    /// Passes over the next `count` values of `section` without writing them, and leaves
    /// `previous` holding the last. Values of a `FIXED_LEN_BYTE_ARRAY` (`fixed_width`
    /// `Some`) are held to its width, as a read holds them.
    ///
    /// A block of values has its lengths checked ([`check_skipped_lengths`]), and only its
    /// last value is rebuilt, back to front ([`rebuild_last_value`]). Rebuilding every
    /// value front to back measured 1.9 to 4.4 times slower on `read_sparse`
    /// (`docs/perf/column-read.md`).
    ///
    /// # Errors
    ///
    /// Returns [`DeltaByteArrayError`] if a length stream is malformed or holds fewer
    /// values than `count`, a length is negative, a prefix is longer than the value
    /// before it, a value is not `fixed_width` bytes, or the section ends before a suffix
    /// does.
    pub fn skip(
        &mut self,
        section: &[u8],
        previous: &mut Vec<u8>,
        fixed_width: Option<u32>,
        count: u32,
    ) -> Result<(), DeltaByteArrayError> {
        let suffixes = &section[self.suffixes_offset as usize..];
        let mut suffix_position = 0_usize;
        let mut lengths = LengthBlocks::new();
        let mut count_left = count as usize;
        // Bounded: every pass takes `block_count >= 1` off `count_left`.
        while count_left > 0 {
            let block_count = count_left.min(LENGTH_BLOCK_COUNT);
            let pairs = self.decode_lengths(section, &mut lengths, block_count)?;
            let skipped = check_skipped_lengths(pairs, previous.len(), fixed_width)?;
            let suffix_size_left = (suffixes.len() - suffix_position) as u64;
            if skipped.suffix_size > suffix_size_left {
                return Err(DeltaByteArrayError::Truncated);
            }
            // At most the suffixes left.
            let block_end = suffix_position + usize::try_from(skipped.suffix_size).unwrap_or(0);
            let block_suffixes = &suffixes[suffix_position..block_end];
            rebuild_last_value(pairs, block_suffixes, previous, skipped.last_size);
            suffix_position = block_end;
            count_left -= block_count;
        }
        self.suffixes_offset += bounded_u32(suffix_position);
        Ok(())
    }

    /// Decodes the next `count` prefix and suffix lengths into `lengths`.
    fn decode_lengths<'a>(
        &mut self,
        section: &[u8],
        lengths: &'a mut LengthBlocks,
        count: usize,
    ) -> Result<LengthPairs<'a>, DeltaByteArrayError> {
        let suffix_lengths_start = self.suffix_lengths_start as usize;
        let prefixes = &mut lengths.prefixes[..count];
        let suffixes = &mut lengths.suffixes[..count];
        self.prefix_lengths.decode(
            &section[..suffix_lengths_start],
            prefixes.as_flattened_mut(),
        )?;
        self.suffix_lengths.decode(
            &section[suffix_lengths_start..self.suffixes_start as usize],
            suffixes.as_flattened_mut(),
        )?;
        Ok(LengthPairs { prefixes, suffixes })
    }

    /// Passes over the next `count` prefix and suffix lengths.
    fn skip_lengths(&mut self, section: &[u8], count: u32) -> Result<(), DeltaByteArrayError> {
        let suffix_lengths_start = self.suffix_lengths_start as usize;
        self.prefix_lengths
            .skip(&section[..suffix_lengths_start], count)?;
        self.suffix_lengths.skip(
            &section[suffix_lengths_start..self.suffixes_start as usize],
            count,
        )?;
        Ok(())
    }
}

/// The stack blocks a call decodes prefix and suffix lengths into.
struct LengthBlocks {
    prefixes: [[u8; 4]; LENGTH_BLOCK_COUNT],
    suffixes: [[u8; 4]; LENGTH_BLOCK_COUNT],
}

impl LengthBlocks {
    const fn new() -> Self {
        Self {
            prefixes: [[0; 4]; LENGTH_BLOCK_COUNT],
            suffixes: [[0; 4]; LENGTH_BLOCK_COUNT],
        }
    }
}

/// One value's prefix and suffix lengths, as the streams hold them.
#[derive(Debug, Clone, Copy)]
struct LengthPair {
    prefix: i32,
    suffix: i32,
}

/// A block of values' prefix and suffix lengths, side by side, as little-endian bytes.
#[derive(Debug, Clone, Copy)]
struct LengthPairs<'a> {
    prefixes: &'a [[u8; 4]],
    suffixes: &'a [[u8; 4]],
}

impl<'a> LengthPairs<'a> {
    fn get(self, index: usize) -> LengthPair {
        LengthPair {
            prefix: i32::from_le_bytes(self.prefixes[index]),
            suffix: i32::from_le_bytes(self.suffixes[index]),
        }
    }

    /// The pairs from `index` on.
    fn from(self, index: usize) -> Self {
        Self {
            prefixes: &self.prefixes[index..],
            suffixes: &self.suffixes[index..],
        }
    }

    fn iter(self) -> impl DoubleEndedIterator<Item = LengthPair> + ExactSizeIterator + 'a {
        self.prefixes
            .iter()
            .zip(self.suffixes)
            .map(|(prefix, suffix)| LengthPair {
                prefix: i32::from_le_bytes(*prefix),
                suffix: i32::from_le_bytes(*suffix),
            })
    }
}

/// How far a call has rebuilt its values into its output (byte arrays, or fixed-width
/// values), and through the suffixes.
struct Rebuild<'a> {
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
    /// For byte arrays, the end offset of the last value written.
    offset: u32,
}

/// Checks a value's lengths: neither negative, and its prefix no longer than the
/// `previous_size` bytes of the value before it. Returns both, as sizes.
#[inline(always)]
fn check_pair(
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
fn prefix_too_long(prefix_size: usize, previous_size: usize) -> DeltaByteArrayError {
    DeltaByteArrayError::PrefixTooLong {
        prefix_size: bounded_u32(prefix_size),
        previous_size: u32::try_from(previous_size).unwrap_or(u32::MAX),
    }
}

/// What a block of skipped values' lengths add up to.
struct SkippedLengths {
    /// Bytes of the block's last value.
    last_size: usize,
    /// Bytes of the block's suffixes.
    suffix_size: u64,
}

/// Checks the lengths of a block of skipped values, the first after a value of
/// `previous_size` bytes, as a read checks them, but for whether the suffixes are there.
///
/// Values of a `FIXED_LEN_BYTE_ARRAY` (`fixed_width` `Some`) are checked a block at a
/// time: when every one is the width, no prefix is longer than the value before it but
/// perhaps the first's, before which may be none. Any other block, or one that fails
/// that check, is checked a value at a time, to find which is malformed.
fn check_skipped_lengths(
    pairs: LengthPairs<'_>,
    previous_size: usize,
    fixed_width: Option<u32>,
) -> Result<SkippedLengths, DeltaByteArrayError> {
    if let Some(width) = fixed_width {
        check_pair(pairs.get(0), previous_size)?;
        let width = width as usize;
        if let Some(suffix_size) = fixed::fixed_suffix_size(pairs, width) {
            return Ok(SkippedLengths {
                last_size: width,
                suffix_size,
            });
        }
    }
    let mut size = previous_size;
    let mut suffix_size = 0_u64;
    for pair in pairs.iter() {
        let (prefix_size, value_suffix_size) = check_pair(pair, size)?;
        size = prefix_size + value_suffix_size;
        if let Some(expected) = fixed_width {
            check_fixed_size(size, expected)?;
        }
        suffix_size += value_suffix_size as u64;
    }
    Ok(SkippedLengths {
        last_size: size,
        suffix_size,
    })
}

/// Rebuilds in `previous`, which holds the value before a block of values whose lengths
/// [`check_skipped_lengths`] passed, the block's last value, `size` bytes, from
/// `suffixes`, the block's suffixes back to back.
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
fn check_fixed_size(size: usize, expected: u32) -> Result<(), DeltaByteArrayError> {
    if size != expected as usize {
        return Err(DeltaByteArrayError::FixedValueSize {
            expected,
            // A prefix and a suffix, each at most `i32::MAX`.
            found: u32::try_from(size).unwrap_or(u32::MAX),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests;
