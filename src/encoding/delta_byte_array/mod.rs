//! `DELTA_BYTE_ARRAY` (prefix-encoded) decoding and skipping for `BYTE_ARRAY`,
//! `FIXED_LEN_BYTE_ARRAY`, and 16-/32-byte little-endian decimals.
//!
//! A section holds two `DELTA_BINARY_PACKED` `INT32` streams (prefix lengths, then suffix
//! lengths) followed by concatenated suffix bytes; value `i` is `prev[..prefix[i]]` plus
//! `suffix[i]`. Lengths are decoded in 512-value stack blocks; callers own the `previous`
//! buffer across steps.
//!
//! - `mod.rs`: [`DeltaByteArrayDecoder`], [`DeltaByteArrayState`], [`DeltaByteArrayValues`],
//!   header parsing, skipping, and shared length checks.
//! - `variable.rs`: `BYTE_ARRAY` into Arrow offsets and value bytes.
//! - `fixed.rs`: `FIXED_LEN_BYTE_ARRAY` values as stored.
//! - `decimal.rs`: `BYTE_ARRAY` and `FIXED_LEN_BYTE_ARRAY` decimals to 16-/32-byte ints.

use super::PageValues;
use super::convert::decode_converted_rows;
use super::delta_binary_packed::{DeltaDecoder, DeltaValueType, check_delta_header_value_count};
use super::delta_length_byte_array::{first_negative_length, sum_lengths};
use super::{
    DecimalWidth, DenseByteArrays, RowValidity, Step, Target, ValueWidth, check_values_read,
    decode_byte_array_rows,
};
use crate::errors::{DecodeError, DeltaByteArrayError};
use crate::primitives::{
    BitMaskSlice, bounded_u32, decode_dense_blocks, spread_values_width_in_place,
};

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
    /// Returns [`DecodeError`] if a length stream is malformed or ends before its blocks
    /// do, or the two hold different counts of values.
    pub(crate) fn new(section: &[u8]) -> Result<Self, DecodeError> {
        let prefix_lengths = DeltaDecoder::new(section, DeltaValueType::Int32)?;
        let suffix_lengths_start = prefix_lengths.end_offset(section)?;
        let suffix_section = &section[suffix_lengths_start as usize..];
        let suffix_lengths = DeltaDecoder::new(suffix_section, DeltaValueType::Int32)?;
        if suffix_lengths.value_count() != prefix_lengths.value_count() {
            return Err(DeltaByteArrayError::LengthCounts {
                prefix_count: prefix_lengths.value_count(),
                suffix_count: suffix_lengths.value_count(),
            }
            .into());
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
    pub(crate) const fn prefix_lengths(&self) -> &DeltaDecoder {
        &self.prefix_lengths
    }

    /// Bytes of the section through the last value read or skipped: all of it once every
    /// value is.
    #[must_use]
    pub(crate) const fn size_read(&self) -> u32 {
        self.suffixes_offset
    }

    /// Bytes of the values not yet read or skipped, each one's prefix and suffix: what an
    /// output must hold to read the rest of the section. Decodes the prefix lengths left.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError`] if the rest of the prefix lengths stream is malformed or
    /// holds a negative length, or if `section` is shorter than the slice validated by
    /// [`Self::new`].
    pub(crate) fn value_size_left(&self, section: &[u8]) -> Result<u64, DecodeError> {
        let prefixes_stream = section
            .get(..self.suffix_lengths_start as usize)
            .ok_or(DeltaByteArrayError::Truncated)?;
        let suffixes = section
            .get(self.suffixes_offset as usize..)
            .ok_or(DeltaByteArrayError::Truncated)?;
        let mut prefix_lengths = self.prefix_lengths;
        let mut lengths = [[0_u8; 4]; LENGTH_BLOCK_COUNT];
        let mut size = suffixes.len() as u64;
        let mut count_left = prefix_lengths.value_count_left() as usize;
        // Bounded: every pass takes `block_count >= 1` off `count_left`.
        while count_left > 0 {
            let block_count = count_left.min(LENGTH_BLOCK_COUNT);
            let block = &mut lengths[..block_count];
            prefix_lengths.decode(prefixes_stream, block.as_flattened_mut())?;
            let (sign_bits, block_size) = sum_lengths(block);
            if sign_bits < 0 {
                return Err(first_negative_length(block).into());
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
    /// Returns [`DecodeError`] if a length stream is malformed or holds fewer values than
    /// `count`, a length is negative, a prefix is longer than the value before it, a
    /// value is not `fixed_width` bytes, or the section ends before a suffix does.
    pub(crate) fn skip(
        &mut self,
        section: &[u8],
        previous: &mut Vec<u8>,
        fixed_width: Option<u32>,
        count: u32,
    ) -> Result<(), DecodeError> {
        let suffixes = section
            .get(self.suffixes_offset as usize..)
            .ok_or(DeltaByteArrayError::Truncated)?;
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
                return Err(DeltaByteArrayError::Truncated.into());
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
    ) -> Result<LengthPairs<'a>, DecodeError> {
        let suffix_lengths_start = self.suffix_lengths_start as usize;
        let suffixes_start = self.suffixes_start as usize;
        let prefix_stream = section
            .get(..suffix_lengths_start)
            .ok_or(DeltaByteArrayError::Truncated)?;
        let suffix_stream = section
            .get(suffix_lengths_start..suffixes_start)
            .ok_or(DeltaByteArrayError::Truncated)?;
        let prefixes = &mut lengths.prefixes[..count];
        let suffixes = &mut lengths.suffixes[..count];
        self.prefix_lengths
            .decode(prefix_stream, prefixes.as_flattened_mut())?;
        self.suffix_lengths
            .decode(suffix_stream, suffixes.as_flattened_mut())?;
        Ok(LengthPairs { prefixes, suffixes })
    }

    /// Passes over the next `count` prefix and suffix lengths.
    fn skip_lengths(&mut self, section: &[u8], count: u32) -> Result<(), DecodeError> {
        let suffix_lengths_start = self.suffix_lengths_start as usize;
        let suffixes_start = self.suffixes_start as usize;
        let prefix_stream = section
            .get(..suffix_lengths_start)
            .ok_or(DeltaByteArrayError::Truncated)?;
        let suffix_stream = section
            .get(suffix_lengths_start..suffixes_start)
            .ok_or(DeltaByteArrayError::Truncated)?;
        self.prefix_lengths.skip(prefix_stream, count)?;
        self.suffix_lengths.skip(suffix_stream, count)?;
        Ok(())
    }
}

/// What a `DELTA_BYTE_ARRAY` page decodes to, settled when its header is parsed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DeltaByteArrayValues {
    /// Variable-width byte arrays (Arrow `Binary` or `Utf8`).
    ByteArray { validate_utf8: bool },
    /// Fixed-width byte arrays (`FIXED_LEN_BYTE_ARRAY(W)`), written as stored.
    Fixed(ValueWidth),
    /// Big-endian two's-complement decimals in a `BYTE_ARRAY`, converted to 16- or
    /// 32-byte little-endian integers.
    DecimalFromByteArray(DecimalWidth),
    /// Big-endian two's-complement decimals in a `FIXED_LEN_BYTE_ARRAY(stored_width)`,
    /// converted to 16- or 32-byte little-endian integers.
    DecimalFromFixed {
        stored_width: ValueWidth,
        output: DecimalWidth,
    },
}

impl DeltaByteArrayValues {
    /// The width every value must have, or `None` for a `BYTE_ARRAY`'s.
    const fn fixed_width(self) -> Option<u32> {
        match self {
            Self::Fixed(width)
            | Self::DecimalFromFixed {
                stored_width: width,
                ..
            } => Some(width.bytes()),
            Self::ByteArray { .. } | Self::DecimalFromByteArray(_) => None,
        }
    }
}

/// The reader's state for its `DELTA_BYTE_ARRAY` pages: the decoder of the page it is in,
/// and the value before its next.
#[derive(Debug, Default)]
pub(crate) struct DeltaByteArrayState {
    decoder: DeltaByteArrayDecoder,
    /// The last value read or skipped in the page, empty before its first. Reused from
    /// page to page, so it allocates only for a value longer than any before.
    previous: Vec<u8>,
}

impl DeltaByteArrayState {
    /// Starts a page at the first value of `section`, the values section of a page of
    /// `page_value_count` rows holding `page_values`. Both length headers' value counts are
    /// checked: against each other, and against what the levels tell of the page's
    /// values.
    ///
    /// The section of a page of nothing but nulls holds no values, and may be empty.
    pub(crate) fn begin(
        &mut self,
        section: &[u8],
        page_values: PageValues,
        page_value_count: u32,
    ) -> Result<(), DecodeError> {
        let decoder = DeltaByteArrayDecoder::new(section)?;
        check_delta_header_value_count(decoder.prefix_lengths(), page_values, page_value_count)?;
        self.decoder = decoder;
        self.previous.clear();
        Ok(())
    }

    /// Passes over `valid_count` values of `section`, which decode to `values`, without
    /// writing them.
    pub(crate) fn skip(
        &mut self,
        section: &[u8],
        values: DeltaByteArrayValues,
        valid_count: u32,
    ) -> Result<(), DecodeError> {
        let fixed_width = values.fixed_width();
        self.decoder
            .skip(section, &mut self.previous, fixed_width, valid_count)
    }

    /// Checks, at the page's last row, that its rows read every length and every suffix
    /// byte of `section`, the values section of a page of `page_value_count` rows.
    pub(crate) fn check_page_end(
        &self,
        section: &[u8],
        page_value_count: u32,
    ) -> Result<(), DecodeError> {
        // The suffix lengths are read with the prefix lengths, a value at a time, and
        // their counts are the same.
        self.decoder.prefix_lengths().check_values_read()?;
        let size_read = u64::from(self.decoder.size_read());
        check_values_read(size_read, section, page_value_count)
    }

    /// Decodes one step's rows from `section`, whose values decode to `values`, into
    /// `target`, and moves past their values.
    pub(crate) fn decode_step(
        &mut self,
        section: &[u8],
        values: DeltaByteArrayValues,
        row_validity: RowValidity<'_>,
        target: Target<'_>,
    ) -> Result<Step, DecodeError> {
        match values {
            DeltaByteArrayValues::ByteArray { validate_utf8 } => {
                decode_byte_array_rows(row_validity, target, validate_utf8, |output| {
                    let decoded =
                        self.decoder
                            .decode_byte_arrays(section, &mut self.previous, output)?;
                    // A value's prefix is not among the bytes left in the section, so a
                    // full buffer decodes the prefix lengths left to say what the page
                    // needs.
                    DenseByteArrays::new(decoded, || self.decoder.value_size_left(section))
                })
            }
            DeltaByteArrayValues::Fixed(value_width) => {
                let row_count = target.row_count;
                let dst = target.values;
                self.decode_fixed_rows(section, value_width, row_validity, dst)?;
                let valid_count = row_validity.valid_count(row_count);
                Ok(Step::whole(row_count, valid_count, dst.len()))
            }
            DeltaByteArrayValues::DecimalFromByteArray(output) => {
                self.decode_decimal_step(section, output, None, row_validity, target)
            }
            DeltaByteArrayValues::DecimalFromFixed {
                stored_width,
                output,
            } => {
                let fixed_width = Some(stored_width.bytes());
                self.decode_decimal_step(section, output, fixed_width, row_validity, target)
            }
        }
    }

    /// Decodes one step of `FIXED_LEN_BYTE_ARRAY(value_width)` rows into `dst`. Rows with
    /// nulls have their values decoded at the tail of `dst`, then spread forward over the
    /// rows in place, a copy per run of valid rows; 16-byte rows (UUIDs, decimals) a block
    /// at a time onto the stack and spread a row at a time from a table. Spreading them in
    /// place, with the kernel's 16-byte blend also taken out, measured 56.5% slower on
    /// `flba16_delta_prefix_nullable_half` (`docs/perf/column-read.md`). No other width
    /// was measured.
    fn decode_fixed_rows(
        &mut self,
        section: &[u8],
        value_width: ValueWidth,
        row_validity: RowValidity<'_>,
        dst: &mut [u8],
    ) -> Result<(), DecodeError> {
        let width = value_width.bytes_usize();
        match row_validity {
            RowValidity::AllValid => {
                self.decoder
                    .decode_fixed(section, &mut self.previous, width, dst)?;
            }
            RowValidity::AllNull => {}
            RowValidity::Mixed(window) if width == 16 => {
                self.decode_fixed_16_blocks(section, window, dst)?;
            }
            RowValidity::Mixed(window) => {
                let dense_start = dst.len() - window.ones_count as usize * width;
                let dense = &mut dst[dense_start..];
                self.decoder
                    .decode_fixed(section, &mut self.previous, width, dense)?;
                spread_values_width_in_place(dst, window, width);
            }
        }
        Ok(())
    }

    /// Decodes the 16-byte rows of `window` into `dst` a block at a time, onto the stack
    /// and spread over the block's rows.
    ///
    /// Kept out of line: the block is on the stack, and inlined into the per-step page
    /// read that frame would be carried by every other step too.
    #[inline(never)]
    fn decode_fixed_16_blocks(
        &mut self,
        section: &[u8],
        window: BitMaskSlice<'_>,
        dst: &mut [u8],
    ) -> Result<(), DecodeError> {
        decode_dense_blocks::<16, DecodeError>(window, dst, |dense| {
            self.decoder
                .decode_fixed(section, &mut self.previous, 16, dense)
        })
    }

    /// Decodes one step of decimals, of a `BYTE_ARRAY` (`fixed_width` `None`) or a
    /// `FIXED_LEN_BYTE_ARRAY` of `fixed_width` bytes, into `target` as `output` integers.
    fn decode_decimal_step(
        &mut self,
        section: &[u8],
        output: DecimalWidth,
        fixed_width: Option<u32>,
        row_validity: RowValidity<'_>,
        target: Target<'_>,
    ) -> Result<Step, DecodeError> {
        let row_count = target.row_count;
        let dst = target.values;
        let previous = &mut self.previous;
        decode_converted_rows(
            output.value_width(),
            row_validity,
            dst,
            |dense| match output {
                DecimalWidth::Sixteen => {
                    self.decoder
                        .decode_decimals_128(section, previous, fixed_width, dense)
                }
                DecimalWidth::ThirtyTwo => {
                    self.decoder
                        .decode_decimals_256(section, previous, fixed_width, dense)
                }
            },
        )?;
        let valid_count = row_validity.valid_count(row_count);
        Ok(Step::whole(row_count, valid_count, dst.len()))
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
