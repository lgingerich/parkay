//! Parquet RLE/bit-packed hybrid decoders and `RLE` `BOOLEAN` page cursor:
//! - [`BitRleDecoder`] / [`LevelRleDecoder`] / [`PageLevels`]: specialized 1-bit and
//!   multi-bit (`2..=8`) definition-level decoders, streaming directly into Arrow
//!   validity bitmaps fused with popcount; [`BitRleDecoder`] also decodes `RLE` `BOOLEAN`
//!   values.
//! - [`RleBooleanCursor`]: per-page cursor for `RLE`-encoded `BOOLEAN` values sections.
//! - [`RleDecoder`] / [`RleChunk`]: general `0..=32`-bit hybrid decoder for dictionary
//!   indices (`RLE_DICTIONARY` / `PLAIN_DICTIONARY`).

use super::{RowValidity, Step, Target, values_size_error};
use crate::errors::{DecodeError, RleError};
use crate::primitives::{
    BitWriter, BitsMut, ValidityWindow, count_ones_bits, decode_dense_bit_blocks,
    levels_ge_mask_64, levels_ge_mask_tail, unpack_group_padded_u8, unpack_group_padded_u32,
    unpack_groups_u8, unpack_groups_u32,
};

/// Maximum bytes in an unsigned 32-bit LEB128 varint.
const VARINT_LEN_MAX: usize = 5;

/// Bytes of the length prefix ahead of an `RLE` `BOOLEAN` page's stream.
const LENGTH_PREFIX_SIZE: u32 = 4;

/// Minimum bit width (`0..=8`) needed to represent `0..=max_level`.
#[must_use]
pub(crate) const fn bit_width_for_max(max_level: u8) -> u8 {
    match max_level {
        0 => 0,
        1 => 1,
        2..=3 => 2,
        4..=7 => 3,
        8..=15 => 4,
        16..=31 => 5,
        32..=63 => 6,
        64..=127 => 7,
        128..=255 => 8,
    }
}

/// Reads an unsigned 32-bit LEB128 varint from `input[start..]`, returning
/// `(value, bytes_consumed)`.
///
/// Fast-paths 1-byte and 2-byte varints (covers repeated runs up to 8,191 rows and
/// bit-packed runs up to 65,528 rows) inline and delegates longer or truncated varints
/// to [`read_rle_varint_slow`].
///
/// # Errors
///
/// Returns [`RleError::UnexpectedEof`] if the varint is truncated, or
/// [`RleError::HeaderOverflow`] if it exceeds 32 bits.
#[inline]
fn read_rle_varint(input: &[u8], start: usize) -> Result<(u32, u32), RleError> {
    let Some(&first) = input.get(start) else {
        return Err(RleError::UnexpectedEof);
    };
    if first < 0x80 {
        return Ok((u32::from(first), 1));
    }
    if let Some(&second) = input.get(start + 1)
        && second < 0x80
    {
        return Ok((u32::from(first & 0x7F) | (u32::from(second) << 7), 2));
    }
    read_rle_varint_slow(input, start)
}

/// General 1..=5-byte unsigned LEB128 varint path for [`read_rle_varint`].
#[cold]
#[inline(never)]
fn read_rle_varint_slow(input: &[u8], start: usize) -> Result<(u32, u32), RleError> {
    let mut value = 0_u32;
    let mut shift = 0_u32;
    for index in 0..VARINT_LEN_MAX {
        let Some(&byte) = input.get(start + index) else {
            return Err(RleError::UnexpectedEof);
        };
        if index == VARINT_LEN_MAX - 1 {
            // The 5th byte holds only the top 4 bits (bits 28..32); any higher bit or
            // continuation bit overflows `u32`.
            if byte >= 0x10 {
                return Err(RleError::HeaderOverflow);
            }
            return Ok((value | (u32::from(byte) << shift), 5));
        }
        value |= u32::from(byte & 0x7F) << shift;
        if byte < 0x80 {
            return Ok((value, u32::try_from(index + 1).unwrap_or(5)));
        }
        shift += 7;
    }
    Err(RleError::HeaderOverflow)
}

/// Decoded Parquet RLE/bit-packed run header.
enum RunHeader {
    /// `count` repetitions of `value`.
    Repeated { value: u32, count: u32 },
    /// Bit-packed run of `count` values (a multiple of 8).
    BitPacked { count: u32 },
}

/// Parses the next run header (and 1-byte repeated value, if any) for a decoder whose
/// bit width is in `1..=8`, advancing `*pos` past the header and repeated value.
#[inline]
fn read_run_header_byte(input: &[u8], pos: &mut u32) -> Result<RunHeader, RleError> {
    let (header, header_len) = read_rle_varint(input, *pos as usize)?;
    // A header of zero is a repeated run of no values. No writer puts one inside a
    // stream, but fastparquet pads the end of a page with zero bytes, so arrow-rs and
    // Arrow C++ both read a zero header as the end of the values. It is the end here too:
    // a value asked for past it is missing, where reading on would decode padding.
    if header == 0 {
        return Err(RleError::UnexpectedEof);
    }
    let after_header = pos
        .checked_add(header_len)
        .ok_or(RleError::HeaderOverflow)?;
    if header & 1 == 0 {
        let count = header >> 1;
        let Some(&value) = input.get(after_header as usize) else {
            return Err(RleError::UnexpectedEof);
        };
        *pos = after_header
            .checked_add(1)
            .ok_or(RleError::HeaderOverflow)?;
        Ok(RunHeader::Repeated {
            value: u32::from(value),
            count,
        })
    } else {
        let count = (header >> 1)
            .checked_mul(8)
            .ok_or(RleError::HeaderOverflow)?;
        *pos = after_header;
        Ok(RunHeader::BitPacked { count })
    }
}

/// Parses the next run header (and repeated value bytes, if any) starting at `*pos`,
/// advancing `*pos` past the header and repeated value.
#[inline]
fn read_run_header(input: &[u8], pos: &mut u32, bit_width: u8) -> Result<RunHeader, RleError> {
    let (header, header_len) = read_rle_varint(input, *pos as usize)?;
    // A header of zero is a repeated run of no values. No writer puts one inside a
    // stream, but fastparquet pads the end of a page with zero bytes, so arrow-rs and
    // Arrow C++ both read a zero header as the end of the values. It is the end here too:
    // a value asked for past it is missing, where reading on would decode padding.
    if header == 0 {
        return Err(RleError::UnexpectedEof);
    }
    *pos = pos
        .checked_add(header_len)
        .ok_or(RleError::HeaderOverflow)?;
    if header & 1 == 0 {
        let count = header >> 1;
        let byte_width = bit_width.div_ceil(8);
        let start = *pos as usize;
        let end = start
            .checked_add(usize::from(byte_width))
            .ok_or(RleError::HeaderOverflow)?;
        let Some(val_bytes) = input.get(start..end) else {
            return Err(RleError::UnexpectedEof);
        };
        let mut padded = [0_u8; 4];
        padded[..usize::from(byte_width)].copy_from_slice(val_bytes);
        *pos = pos
            .checked_add(u32::from(byte_width))
            .ok_or(RleError::HeaderOverflow)?;
        Ok(RunHeader::Repeated {
            value: u32::from_le_bytes(padded),
            count,
        })
    } else {
        let count = (header >> 1)
            .checked_mul(8)
            .ok_or(RleError::HeaderOverflow)?;
        Ok(RunHeader::BitPacked { count })
    }
}

/// The kind of run currently active in a [`BitRleDecoder`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum RunKind {
    /// A repeated run of `false` (null, `0`).
    #[default]
    RepeatedFalse,
    /// A repeated run of `true` (valid, `1`).
    RepeatedTrue,
    /// A bit-packed run of 8-value groups (1 byte per group for `bit_width == 1`).
    BitPacked,
}

/// Stateful, borrow-free RLE/bit-packed hybrid decoder for `bit_width == 1`: a flat
/// column's definition levels, and `RLE` `BOOLEAN` values.
///
/// Keeps only byte/bit positions and the current run state (never borrows the input
/// slice), so [`ColumnReader`](crate::column::ColumnReader) can store it directly and
/// pass the page's levels or values slice on each call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct BitRleDecoder {
    /// Byte position in the levels slice. For repeated runs this is the start of the
    /// next run header; for bit-packed runs it is the byte holding the next unread bit.
    pos: u32,
    /// Bit offset within `input[pos]` for an in-progress bit-packed run (`0..8`).
    bit_offset: u8,
    /// Kind of the current run.
    run_kind: RunKind,
    /// Values left in the current run.
    run_remaining: u32,
}

/// Kind of run currently active in a [`LevelRleDecoder`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum MultiRunKind {
    /// A repeated run of one `u8` level (`<= max_level`).
    #[default]
    Repeated,
    /// A standard hybrid bit-packed run of 8-value LSB-first groups (`bit_width` bytes
    /// per group).
    BitPacked,
    /// Deprecated V1 `BIT_PACKED` levels: a single MSB-first bit stream of `value_count`
    /// levels with no run headers.
    BitPackedMsb,
}

/// One validated chunk of definition levels yielded by
/// [`LevelRleDecoder::decode_with_runs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LevelRun<'a> {
    /// `count` identical copies of `value` (`<= max_level`).
    Repeated { value: u8, count: u32 },
    /// `count` (`1..=64`) validated 2-bit definition levels (`<= 3`) in bit-plane form:
    /// bit `i` of `bit0` is bit 0 of level `i`, bit `i` of `bit1` is bit 1 of level `i`,
    /// and bits at and above `count` are zero.
    BitPlanes2 { bit0: u64, bit1: u64, count: u32 },
    /// `1..=64` validated definition levels (`<= max_level`).
    Values(&'a [u8]),
}

/// Stateful, borrow-free definition-level decoder for `definition_level_max >= 2`
/// (`bit_width` in `2..=8`), supporting both RLE/bit-packed hybrid streams and deprecated
/// V1 MSB-first `BIT_PACKED` streams.
///
/// Keeps only positions and run state (12 bytes, `Copy`), deriving `bit_width` from
/// `max_level` on demand and never buffering an unpacked group in the struct, so
/// [`PageLevels`] stays 16 bytes inside `ActivePage` and rewinding on `OutputFull` is a
/// plain copy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct LevelRleDecoder {
    /// Byte position in the levels slice:
    /// - `Repeated`: start of the next run header.
    /// - `BitPacked`: start of the current 8-value group (`offset` is lane `0..8`).
    /// - `BitPackedMsb`: byte holding the next unread bit (`offset` is MSB bit `0..8`).
    pos: u32,
    /// Unconsumed values left in the current run.
    /// For `BitPacked`, `(u32::from(offset) + run_remaining)` is always a multiple of 8.
    run_remaining: u32,
    /// Maximum legal definition level (`>= 2`).
    max_level: u8,
    /// Kind of the current run.
    run_kind: MultiRunKind,
    /// Repeated level value for [`MultiRunKind::Repeated`] (validated `<= max_level`).
    run_value: u8,
    /// Sub-unit cursor within `input[pos..]`: lane index (`0..8`) for `BitPacked`, or
    /// MSB-first bit offset (`0..8`) for `BitPackedMsb`.
    offset: u8,
}

/// Classification of a nullable page's definition levels after inspecting the first run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum PageLevels {
    /// The first run alone is a repeated run of `definition_level_max` covering every
    /// value in the page: every row is valid for the leaf and every optional ancestor.
    #[default]
    AllValid,
    /// The first run alone is a repeated run of `level < definition_level_max` covering
    /// every value in the page: every leaf row is null, while an ancestor with
    /// `threshold <= level` is valid for every row.
    AllNull { level: u8 },
    /// Flat nullable page (`definition_level_max == 1`) with bit-packed levels or
    /// multiple runs; decoded directly into the leaf validity bitmap.
    BitMixed(BitRleDecoder),
    /// Multi-bit nullable page (`definition_level_max >= 2`) with bit-packed levels or
    /// multiple runs; decoded with [`LevelRleDecoder`].
    MultiMixed(LevelRleDecoder),
}

// Keep `LevelRleDecoder` at 12 bytes so `PageLevels` stays 16 bytes (identical to
// `BitRleDecoder` alone) and adding multi-bit levels does not grow `ActivePage`.
const _: () = assert!(size_of::<LevelRleDecoder>() == 12);
const _: () = assert!(size_of::<PageLevels>() == 16);

impl BitRleDecoder {
    /// Inspects the first run of `input` for a page of `value_count` values (`> 0`).
    ///
    /// A page whose levels begin with one repeated run of `1`s covering at least
    /// `value_count` rows is proven all-valid without decoding anything further; one
    /// beginning with a repeated run of `0`s covering `value_count` rows is proven
    /// all-null. Otherwise returns [`PageLevels::BitMixed`] with the first run already
    /// loaded.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if the first run header is malformed, truncated, or holds a
    /// definition level above `1`.
    pub(crate) fn classify(input: &[u8], value_count: u32) -> Result<PageLevels, RleError> {
        debug_assert!(value_count > 0);
        let mut decoder = Self::default();
        decoder.next_non_empty_run(input)?;
        if decoder.run_remaining >= value_count {
            match decoder.run_kind {
                RunKind::RepeatedTrue => return Ok(PageLevels::AllValid),
                RunKind::RepeatedFalse => return Ok(PageLevels::AllNull { level: 0 }),
                RunKind::BitPacked => {}
            }
        }
        Ok(PageLevels::BitMixed(decoder))
    }

    /// Classifies `input` as one bit-packed run of `value_count` values (`> 0`) from its
    /// first bit, least significant first, with no run header: the levels of a page whose
    /// deprecated `BIT_PACKED` levels were put into this bit order. All `1`s are
    /// [`PageLevels::AllValid`] and all `0`s [`PageLevels::AllNull`]; otherwise a decoder
    /// at the run's first value is returned in [`PageLevels::BitMixed`].
    ///
    /// # Errors
    ///
    /// Returns [`RleError::UnexpectedEof`] if `input` holds fewer than `value_count` bits.
    pub(crate) fn classify_bit_packed(
        input: &[u8],
        value_count: u32,
    ) -> Result<PageLevels, RleError> {
        debug_assert!(value_count > 0);
        if (input.len() as u64) < u64::from(value_count).div_ceil(8) {
            return Err(RleError::UnexpectedEof);
        }
        let ones = count_ones_bits(input, 0, value_count as usize);
        if ones == value_count {
            return Ok(PageLevels::AllValid);
        }
        if ones == 0 {
            return Ok(PageLevels::AllNull { level: 0 });
        }
        Ok(PageLevels::BitMixed(Self {
            pos: 0,
            bit_offset: 0,
            run_kind: RunKind::BitPacked,
            run_remaining: value_count,
        }))
    }

    /// The bytes of `input` up to the end of the run the decoder is in: past every run
    /// read, and the bits of the current bit-packed run, its values read or not. A run of
    /// `count` bit-packed values covers `count / 8` bytes, its last group padded.
    #[must_use]
    pub(crate) const fn size_read(&self) -> u64 {
        let run_bits = match self.run_kind {
            RunKind::BitPacked => self.bit_offset as u64 + self.run_remaining as u64,
            RunKind::RepeatedFalse | RunKind::RepeatedTrue => 0,
        };
        self.pos as u64 + run_bits.div_ceil(8)
    }

    /// Advances past any exhausted runs, and bit-packed runs of no groups, until
    /// `self.run_remaining > 0`.
    ///
    /// Bounded: every iteration consumes at least 1 byte from `input` in [`Self::next_run`].
    #[inline]
    fn next_non_empty_run(&mut self, input: &[u8]) -> Result<(), RleError> {
        while self.run_remaining == 0 {
            self.next_run(input)?;
        }
        Ok(())
    }

    /// Parses the next run header from `input` at `self.pos`.
    #[inline]
    fn next_run(&mut self, input: &[u8]) -> Result<(), RleError> {
        debug_assert_eq!(self.run_remaining, 0);
        debug_assert_eq!(self.bit_offset, 0);
        match read_run_header_byte(input, &mut self.pos)? {
            RunHeader::Repeated { value, count } => {
                self.run_kind = match value {
                    0 => RunKind::RepeatedFalse,
                    1 => RunKind::RepeatedTrue,
                    other => {
                        return Err(RleError::ValueOutOfRange {
                            value: other,
                            max: 1,
                        });
                    }
                };
                self.run_remaining = count;
            }
            RunHeader::BitPacked { count } => {
                self.run_kind = RunKind::BitPacked;
                self.run_remaining = count;
            }
        }
        self.bit_offset = 0;
        Ok(())
    }

    /// Validates that `input` holds `take` bits starting at `(self.pos, self.bit_offset)`
    /// and returns `input[self.pos..]`, which covers those bits.
    ///
    /// Returning the rest of `input` (not just the span's exact bytes) lets
    /// [`BitWriter::push_bits`] load a short span as one 8-byte word.
    ///
    /// Uses `u64` and checked arithmetic so untrusted large run lengths cannot overflow
    /// `usize` on 32-bit targets before the bounds check against `input.len()`.
    fn bit_packed_span<'a>(&self, input: &'a [u8], take: u32) -> Result<&'a [u8], RleError> {
        let bit_len = u64::from(self.bit_offset) + u64::from(take);
        let Ok(start_byte) = usize::try_from(self.pos) else {
            return Err(RleError::UnexpectedEof);
        };
        let Ok(byte_len) = usize::try_from(bit_len.div_ceil(8)) else {
            return Err(RleError::UnexpectedEof);
        };
        let Some(end_byte) = start_byte.checked_add(byte_len) else {
            return Err(RleError::UnexpectedEof);
        };
        if end_byte > input.len() {
            return Err(RleError::UnexpectedEof);
        }
        // Ensure `usize::from(self.bit_offset) + take as usize` cannot overflow `usize`
        // inside `BitWriter::push_bits` or `count_ones_bits` on 32-bit targets.
        if usize::try_from(bit_len).is_err() {
            return Err(RleError::HeaderOverflow);
        }
        Ok(&input[start_byte..])
    }

    /// Advances `(self.pos, self.bit_offset)` by `take` bits inside a bit-packed run.
    fn advance_bit_cursor(&mut self, take: u32) -> Result<(), RleError> {
        let bit_advance = u64::from(self.bit_offset) + u64::from(take);
        let byte_advance = u32::try_from(bit_advance >> 3)
            .ok()
            .and_then(|bytes| self.pos.checked_add(bytes))
            .ok_or(RleError::HeaderOverflow)?;
        self.pos = byte_advance;
        self.bit_offset = u8::try_from(bit_advance & 7).unwrap_or(0);
        Ok(())
    }

    /// Walks `count` bits across runs, writing them into `writer` when `Some` and
    /// returning the number of `1`s (valid rows, or `true` values) encountered.
    #[inline(always)]
    fn walk_runs(
        &mut self,
        input: &[u8],
        count: u32,
        mut writer: Option<&mut BitWriter<'_>>,
    ) -> Result<u32, RleError> {
        let mut done = 0_u32;
        let mut valid = 0_u32;
        // Bounded: every iteration advances `done` by >= 1 up to `count`, and
        // `next_non_empty_run` consumes >= 1 byte per run header.
        while done < count {
            if self.run_remaining == 0 {
                self.next_non_empty_run(input)?;
            }
            let take = (count - done).min(self.run_remaining);
            match self.run_kind {
                RunKind::RepeatedFalse => {
                    if let Some(writer) = writer.as_deref_mut() {
                        writer.push_repeated(false, take);
                    }
                }
                RunKind::RepeatedTrue => {
                    if let Some(writer) = writer.as_deref_mut() {
                        writer.push_repeated(true, take);
                    }
                    valid += take;
                }
                RunKind::BitPacked => {
                    let span = self.bit_packed_span(input, take)?;
                    let bit_offset = usize::from(self.bit_offset);
                    valid += if let Some(writer) = writer.as_deref_mut() {
                        writer.push_bits::<true>(span, bit_offset, take as usize)
                    } else {
                        count_ones_bits(span, bit_offset, take as usize)
                    };
                    self.advance_bit_cursor(take)?;
                }
            }
            self.run_remaining -= take;
            done += take;
        }
        Ok(valid)
    }

    /// Decodes the next `count` bits of `input` straight into the bitmap `dst` starting
    /// at `dst_bit_offset`, returning how many are `1`: definition levels into validity
    /// (the count is the valid rows), or `BOOLEAN` values into values.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if `input` is truncated, overflows a run header, or holds a
    /// repeated value above `1`.
    pub(crate) fn decode_bits(
        &mut self,
        input: &[u8],
        dst: &mut [u8],
        dst_bit_offset: usize,
        count: u32,
    ) -> Result<u32, RleError> {
        if count == 0 {
            return Ok(0);
        }
        assert!((dst_bit_offset + count as usize).div_ceil(8) <= dst.len());

        let mut writer = BitWriter::new(dst, dst_bit_offset);
        let ones = self.walk_runs(input, count, Some(&mut writer))?;
        writer.finish();
        Ok(ones)
    }

    /// Passes over the next `count` bits of `input` without writing them, returning how
    /// many are `1`: for definition levels, the valid rows a skip moves the values past.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if `input` is truncated, overflows a run header, or holds a
    /// repeated value above `1`.
    pub(crate) fn skip_bits(&mut self, input: &[u8], count: u32) -> Result<u32, RleError> {
        self.walk_runs(input, count, None)
    }
}

/// Validates that every level in `levels` is at most `max_level`, folding the maximum so
/// the loop auto-vectorizes and branches once per chunk.
#[inline]
fn validate_levels_u8(levels: &[u8], max_level: u8) -> Result<(), RleError> {
    let max_value = levels.iter().copied().fold(0_u8, u8::max);
    if max_value > max_level {
        return Err(RleError::ValueOutOfRange {
            value: u32::from(max_value),
            max: u32::from(max_level),
        });
    }
    Ok(())
}

/// Compacts the 32 even-indexed bits (`0, 2, ..., 62`) of `x` (odd bits must be zero)
/// into a `u32`, preserving order (`bit i` of output = `bit 2 * i` of `x`).
#[inline]
const fn compact_even_bits(mut x: u64) -> u32 {
    x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
    x = (x | (x >> 2)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x >> 4)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x >> 8)) & 0x0000_FFFF_0000_FFFF;
    x = (x | (x >> 16)) & 0x0000_0000_FFFF_FFFF;
    let bytes = x.to_le_bytes();
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Extracts `(bit0, bit1)` bit-planes from 32 LSB-first 2-bit levels packed in `word`,
/// validating `level <= max_level` (`2` or `3`).
///
/// When `!NEED_BOTH_PLANES`, only the leaf validity mask (`level == max_level`) is
/// compacted and returned in the second tuple element (the first is `0`), halving
/// compaction work when no ancestor bitmaps are requested.
#[inline]
fn decode_2bit_word<const NEED_BOTH_PLANES: bool>(
    word: u64,
    max_level: u8,
) -> Result<(u32, u32), RleError> {
    const EVEN: u64 = 0x5555_5555_5555_5555;
    let low = word & EVEN;
    let high = (word >> 1) & EVEN;
    if max_level == 2 && (low & high) != 0 {
        return Err(RleError::ValueOutOfRange { value: 3, max: 2 });
    }
    if NEED_BOTH_PLANES {
        Ok((compact_even_bits(low), compact_even_bits(high)))
    } else {
        let leaf_even = if max_level == 2 { high } else { low & high };
        Ok((0, compact_even_bits(leaf_even)))
    }
}

impl LevelRleDecoder {
    /// Inspects the first run of an RLE/bit-packed hybrid definition-level stream for a
    /// page of `value_count` (`> 0`) rows with `max_level >= 2`.
    ///
    /// A single repeated run of `max_level` covering at least `value_count` rows
    /// classifies as [`PageLevels::AllValid`]; a single repeated run of `level < max_level`
    /// covering at least `value_count` rows classifies as [`PageLevels::AllNull`];
    /// otherwise returns [`PageLevels::MultiMixed`] with the first run loaded.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if the first run header is malformed, truncated, or holds a
    /// definition level above `max_level`.
    pub(crate) fn classify(
        input: &[u8],
        value_count: u32,
        max_level: u8,
    ) -> Result<PageLevels, RleError> {
        debug_assert!(value_count > 0);
        debug_assert!(max_level >= 2);
        let mut decoder = Self {
            pos: 0,
            run_remaining: 0,
            max_level,
            run_kind: MultiRunKind::Repeated,
            run_value: 0,
            offset: 0,
        };
        decoder.next_non_empty_run(input)?;
        if decoder.run_kind == MultiRunKind::Repeated && decoder.run_remaining >= value_count {
            if decoder.run_value == max_level {
                return Ok(PageLevels::AllValid);
            }
            return Ok(PageLevels::AllNull {
                level: decoder.run_value,
            });
        }
        Ok(PageLevels::MultiMixed(decoder))
    }

    /// Wraps a deprecated V1 `BIT_PACKED` definition-level slice (MSB-first, no run
    /// headers) for a page of `value_count` (`> 0`) rows with `max_level >= 2`.
    ///
    /// # Errors
    ///
    /// Returns [`RleError::UnexpectedEof`] if `input` holds fewer than
    /// `value_count * bit_width` bits.
    pub(crate) fn classify_bit_packed_msb(
        input: &[u8],
        value_count: u32,
        max_level: u8,
    ) -> Result<PageLevels, RleError> {
        debug_assert!(value_count > 0);
        debug_assert!(max_level >= 2);
        let bit_width = bit_width_for_max(max_level);
        let needed_bytes = (u64::from(value_count) * u64::from(bit_width)).div_ceil(8);
        if (input.len() as u64) < needed_bytes {
            return Err(RleError::UnexpectedEof);
        }
        Ok(PageLevels::MultiMixed(Self {
            pos: 0,
            run_remaining: value_count,
            max_level,
            run_kind: MultiRunKind::BitPackedMsb,
            run_value: 0,
            offset: 0,
        }))
    }

    /// Bit width (`2..=8`) derived from `self.max_level`.
    const fn bit_width(&self) -> u8 {
        bit_width_for_max(self.max_level)
    }

    /// Returns `true` when every `bit_width`-bit unsigned integer is `<= max_level`,
    /// proving all unpacked bit-packed levels in range with zero per-value checks.
    const fn values_bounded_by_bit_width(&self, bit_width: u8) -> bool {
        (1_u16 << bit_width) == (self.max_level as u16) + 1
    }

    /// Advances past any exhausted runs, and bit-packed runs of no groups, until
    /// `self.run_remaining > 0`.
    #[inline]
    fn next_non_empty_run(&mut self, input: &[u8]) -> Result<(), RleError> {
        while self.run_remaining == 0 {
            self.next_run(input)?;
        }
        Ok(())
    }

    /// Parses the next run header from `input` at `self.pos`.
    #[inline]
    fn next_run(&mut self, input: &[u8]) -> Result<(), RleError> {
        debug_assert_eq!(self.run_remaining, 0);
        debug_assert_eq!(self.offset, 0);
        match read_run_header_byte(input, &mut self.pos)? {
            RunHeader::Repeated { value, count } => {
                if value > u32::from(self.max_level) {
                    return Err(RleError::ValueOutOfRange {
                        value,
                        max: u32::from(self.max_level),
                    });
                }
                self.run_kind = MultiRunKind::Repeated;
                self.run_value = u8::try_from(value).unwrap_or(0);
                self.run_remaining = count;
            }
            RunHeader::BitPacked { count } => {
                self.run_kind = MultiRunKind::BitPacked;
                self.run_remaining = count;
            }
        }
        self.offset = 0;
        Ok(())
    }

    /// Direct 2-bit (`max_level` in `2..=3`) fast path for complete 8-value LSB-first
    /// groups (`offset == 0`): extracts `(bit0, bit1)` bit-planes straight from packed
    /// `u64` words without unpacking to `[u8; 64]`, validating `level <= max_level` in
    /// one bitwise AND per 32 rows.
    #[inline(always)]
    fn walk_bit_packed_2bit<const EMIT_RUNS: bool>(
        &mut self,
        input: &[u8],
        full_groups: u32,
        row_offset: u32,
        mut writer: Option<&mut BitWriter<'_>>,
        on_run: &mut impl FnMut(u32, LevelRun<'_>),
    ) -> Result<u32, RleError> {
        debug_assert_eq!(self.offset, 0);
        debug_assert!(self.max_level == 2 || self.max_level == 3);
        let total_bytes = u64::from(full_groups) * 2;
        let Ok(start) = usize::try_from(self.pos) else {
            return Err(RleError::UnexpectedEof);
        };
        let Ok(byte_len) = usize::try_from(total_bytes) else {
            return Err(RleError::UnexpectedEof);
        };
        let Some(end) = start.checked_add(byte_len) else {
            return Err(RleError::UnexpectedEof);
        };
        let Some(packed_all) = input.get(start..end) else {
            return Err(RleError::UnexpectedEof);
        };

        let (blocks, rem) = packed_all.as_chunks::<16>();
        let mut valid = 0_u32;
        let mut done_rows = 0_u32;
        for block in blocks {
            let lo = u64::from_le_bytes([
                block[0], block[1], block[2], block[3], block[4], block[5], block[6], block[7],
            ]);
            let hi = u64::from_le_bytes([
                block[8], block[9], block[10], block[11], block[12], block[13], block[14],
                block[15],
            ]);
            let (lo0, lo1) = decode_2bit_word::<EMIT_RUNS>(lo, self.max_level)?;
            let (hi0, hi1) = decode_2bit_word::<EMIT_RUNS>(hi, self.max_level)?;
            let bit0 = u64::from(lo0) | (u64::from(hi0) << 32);
            let bit1 = u64::from(lo1) | (u64::from(hi1) << 32);
            let leaf = if !EMIT_RUNS || self.max_level == 2 {
                bit1
            } else {
                bit0 & bit1
            };
            if let Some(writer) = writer.as_deref_mut() {
                writer.push_word(leaf, 64);
            }
            if EMIT_RUNS {
                on_run(
                    row_offset + done_rows,
                    LevelRun::BitPlanes2 {
                        bit0,
                        bit1,
                        count: 64,
                    },
                );
            }
            valid += leaf.count_ones();
            done_rows += 64;
        }

        if !rem.is_empty() {
            // `rem` holds `1..=7` complete 2-byte groups (`8..=56` values).
            let count = u32::try_from(rem.len() * 4).unwrap_or(0);
            let (bit0, bit1) = if rem.len() <= 8 {
                let lo = if let [b0, b1] = rem {
                    u64::from(u16::from_le_bytes([*b0, *b1]))
                } else {
                    let mut buf = [0_u8; 8];
                    buf[..rem.len()].copy_from_slice(rem);
                    u64::from_le_bytes(buf)
                };
                let (lo0, lo1) = decode_2bit_word::<EMIT_RUNS>(lo, self.max_level)?;
                (u64::from(lo0), u64::from(lo1))
            } else {
                let lo = u64::from_le_bytes([
                    rem[0], rem[1], rem[2], rem[3], rem[4], rem[5], rem[6], rem[7],
                ]);
                let hi_rem = &rem[8..];
                let mut hi_buf = [0_u8; 8];
                hi_buf[..hi_rem.len()].copy_from_slice(hi_rem);
                let hi = u64::from_le_bytes(hi_buf);
                let (lo0, lo1) = decode_2bit_word::<EMIT_RUNS>(lo, self.max_level)?;
                let (hi0, hi1) = decode_2bit_word::<EMIT_RUNS>(hi, self.max_level)?;
                (
                    u64::from(lo0) | (u64::from(hi0) << 32),
                    u64::from(lo1) | (u64::from(hi1) << 32),
                )
            };
            let leaf = if !EMIT_RUNS || self.max_level == 2 {
                bit1
            } else {
                bit0 & bit1
            };
            if let Some(writer) = writer {
                writer.push_word(leaf, count);
            }
            if EMIT_RUNS {
                on_run(
                    row_offset + done_rows,
                    LevelRun::BitPlanes2 { bit0, bit1, count },
                );
            }
            valid += leaf.count_ones();
        }

        self.pos = u32::try_from(end).ok().ok_or(RleError::HeaderOverflow)?;
        self.run_remaining -= full_groups * 8;
        Ok(valid)
    }

    /// Unpacks `full_groups` complete 8-value LSB-first groups (`offset == 0`) in 64-byte
    /// stack blocks, writing leaf validity and emitting validated slices to `on_run`.
    #[inline(always)]
    fn walk_bit_packed_full_groups<const EMIT_RUNS: bool>(
        &mut self,
        input: &[u8],
        full_groups: u32,
        row_offset: u32,
        mut writer: Option<&mut BitWriter<'_>>,
        on_run: &mut impl FnMut(u32, LevelRun<'_>),
    ) -> Result<u32, RleError> {
        debug_assert_eq!(self.offset, 0);
        if self.max_level <= 3 {
            return self.walk_bit_packed_2bit::<EMIT_RUNS>(
                input,
                full_groups,
                row_offset,
                writer,
                on_run,
            );
        }
        let bit_width = self.bit_width();
        let bounded = self.values_bounded_by_bit_width(bit_width);
        let bit_width_usize = usize::from(bit_width);
        let total_full_bytes = u64::from(full_groups) * u64::from(bit_width);
        let Ok(start) = usize::try_from(self.pos) else {
            return Err(RleError::UnexpectedEof);
        };
        let Ok(byte_len) = usize::try_from(total_full_bytes) else {
            return Err(RleError::UnexpectedEof);
        };
        let Some(end) = start.checked_add(byte_len) else {
            return Err(RleError::UnexpectedEof);
        };
        let Some(packed_all) = input.get(start..end) else {
            return Err(RleError::UnexpectedEof);
        };
        let mut levels = [0_u8; 64];
        let mut group_index = 0_u32;
        let mut valid = 0_u32;
        while group_index < full_groups {
            let groups = (full_groups - group_index).min(8);
            let value_count = (groups * 8) as usize;
            let src_start = group_index as usize * bit_width_usize;
            let src_end = src_start + groups as usize * bit_width_usize;
            unpack_groups_u8(
                &packed_all[src_start..src_end],
                &mut levels[..value_count],
                bit_width,
            );
            let slice = &levels[..value_count];
            if !bounded {
                validate_levels_u8(slice, self.max_level)?;
            }
            let mask = if value_count == 64 {
                levels_ge_mask_64(&levels, self.max_level)
            } else {
                levels_ge_mask_tail(slice, self.max_level)
            };
            if let Some(writer) = writer.as_deref_mut() {
                writer.push_word(mask, groups * 8);
            }
            if EMIT_RUNS {
                on_run(row_offset + group_index * 8, LevelRun::Values(slice));
            }
            valid += mask.count_ones();
            group_index += groups;
        }
        self.pos = u32::try_from(end).ok().ok_or(RleError::HeaderOverflow)?;
        self.run_remaining -= full_groups * 8;
        Ok(valid)
    }

    /// Unpacks a partial 8-value LSB-first group (finishing a prior partial group or
    /// reading `< 8` values from a new group, including a truncated final group),
    /// returning `(rows_consumed, valid_rows)`.
    #[inline]
    fn walk_bit_packed_partial<const EMIT_RUNS: bool>(
        &mut self,
        input: &[u8],
        take: u32,
        row_offset: u32,
        writer: Option<&mut BitWriter<'_>>,
        on_run: &mut impl FnMut(u32, LevelRun<'_>),
    ) -> Result<(u32, u32), RleError> {
        let bit_width = self.bit_width();
        let bit_width_usize = usize::from(bit_width);
        let lane = usize::from(self.offset);
        let in_group = u32::from(8 - self.offset);
        let step = take.min(in_group);
        let end_lane = lane + step as usize;
        let needed = (end_lane * bit_width_usize).div_ceil(8);
        let Some(available) = input.get(self.pos as usize..) else {
            return Err(RleError::UnexpectedEof);
        };
        if available.len() < needed {
            return Err(RleError::UnexpectedEof);
        }
        let packed = &available[..available.len().min(bit_width_usize)];
        let group = unpack_group_padded_u8(packed, bit_width);
        let slice = &group[lane..end_lane];
        if !self.values_bounded_by_bit_width(bit_width) {
            validate_levels_u8(slice, self.max_level)?;
        }
        let mask = levels_ge_mask_tail(slice, self.max_level);
        if let Some(writer) = writer {
            writer.push_word(mask, step);
        }
        if EMIT_RUNS {
            on_run(row_offset, LevelRun::Values(slice));
        }
        if end_lane == 8 {
            self.pos = self
                .pos
                .checked_add(u32::from(bit_width))
                .ok_or(RleError::HeaderOverflow)?;
            self.offset = 0;
        } else {
            self.offset = u8::try_from(end_lane).unwrap_or(0);
        }
        self.run_remaining -= step;
        Ok((step, mask.count_ones()))
    }

    /// Unpacks `take` values from a deprecated V1 MSB-first `BIT_PACKED` level stream in
    /// 64-byte stack blocks, returning the count of valid leaf rows.
    ///
    /// Kept cold and out of line: deprecated V1 encoding, rarely seen in modern files.
    #[cold]
    #[inline(never)]
    fn walk_bit_packed_msb<const EMIT_RUNS: bool>(
        &mut self,
        input: &[u8],
        take: u32,
        row_offset: u32,
        mut writer: Option<&mut BitWriter<'_>>,
        on_run: &mut impl FnMut(u32, LevelRun<'_>),
    ) -> Result<u32, RleError> {
        let bit_width = self.bit_width();
        let bounded = self.values_bounded_by_bit_width(bit_width);
        let bit_width_u16 = u16::from(bit_width);
        let needed_bits = u64::from(self.offset) + u64::from(take) * u64::from(bit_width);
        let Ok(start_byte) = usize::try_from(self.pos) else {
            return Err(RleError::UnexpectedEof);
        };
        let Ok(needed_bytes) = usize::try_from(needed_bits.div_ceil(8)) else {
            return Err(RleError::UnexpectedEof);
        };
        let Some(end_byte) = start_byte.checked_add(needed_bytes) else {
            return Err(RleError::UnexpectedEof);
        };
        if end_byte > input.len() {
            return Err(RleError::UnexpectedEof);
        }
        let value_mask = u16::try_from((1_u32 << bit_width) - 1).unwrap_or(u16::MAX);
        let mut levels = [0_u8; 64];
        let mut byte_index = start_byte;
        let mut bit_offset = u16::from(self.offset);
        let mut done = 0_u32;
        let mut valid = 0_u32;
        while done < take {
            let chunk = (take - done).min(64) as usize;
            for slot in &mut levels[..chunk] {
                let first_byte = input[byte_index];
                let second_byte = input.get(byte_index + 1).copied().unwrap_or(0);
                let word = u16::from_be_bytes([first_byte, second_byte]);
                let shift = 16 - bit_offset - bit_width_u16;
                *slot = u8::try_from((word >> shift) & value_mask).unwrap_or(0);
                bit_offset += bit_width_u16;
                if bit_offset >= 8 {
                    byte_index += 1;
                    bit_offset -= 8;
                }
            }
            let slice = &levels[..chunk];
            if !bounded {
                validate_levels_u8(slice, self.max_level)?;
            }
            let mask = if chunk == 64 {
                levels_ge_mask_64(&levels, self.max_level)
            } else {
                levels_ge_mask_tail(slice, self.max_level)
            };
            let chunk_u32 = u32::try_from(chunk).unwrap_or(0);
            if let Some(writer) = writer.as_deref_mut() {
                writer.push_word(mask, chunk_u32);
            }
            if EMIT_RUNS {
                on_run(row_offset + done, LevelRun::Values(slice));
            }
            valid += mask.count_ones();
            done += chunk_u32;
        }
        self.pos = u32::try_from(byte_index)
            .ok()
            .ok_or(RleError::HeaderOverflow)?;
        self.offset = u8::try_from(bit_offset).unwrap_or(0);
        self.run_remaining -= take;
        Ok(valid)
    }

    /// Walks `count` definition levels across runs, writing leaf validity
    /// (`level == max_level`) into `writer` when `Some`, emitting each validated run to
    /// `on_run(row_offset_within_step, run)` when `EMIT_RUNS`, and returning the count of
    /// valid leaf rows.
    #[inline(always)]
    fn walk_runs<const EMIT_RUNS: bool>(
        &mut self,
        input: &[u8],
        count: u32,
        mut writer: Option<&mut BitWriter<'_>>,
        mut on_run: impl FnMut(u32, LevelRun<'_>),
    ) -> Result<u32, RleError> {
        let mut done = 0_u32;
        let mut valid = 0_u32;
        // Bounded: every iteration advances `done` by >= 1 up to `count`, and
        // `next_non_empty_run` consumes >= 1 byte per run header.
        while done < count {
            if self.run_remaining == 0 {
                if self.run_kind == MultiRunKind::BitPackedMsb {
                    return Err(RleError::UnexpectedEof);
                }
                self.next_non_empty_run(input)?;
            }
            let take = (count - done).min(self.run_remaining);
            match self.run_kind {
                MultiRunKind::Repeated => {
                    let is_valid = self.run_value == self.max_level;
                    if let Some(writer) = writer.as_deref_mut() {
                        writer.push_repeated(is_valid, take);
                    }
                    if EMIT_RUNS {
                        on_run(
                            done,
                            LevelRun::Repeated {
                                value: self.run_value,
                                count: take,
                            },
                        );
                    }
                    if is_valid {
                        valid += take;
                    }
                    self.run_remaining -= take;
                    done += take;
                }
                MultiRunKind::BitPacked if self.offset == 0 && take >= 8 => {
                    let full_groups = take / 8;
                    valid += self.walk_bit_packed_full_groups::<EMIT_RUNS>(
                        input,
                        full_groups,
                        done,
                        writer.as_deref_mut(),
                        &mut on_run,
                    )?;
                    done += full_groups * 8;
                }
                MultiRunKind::BitPacked => {
                    let (step, step_valid) = self.walk_bit_packed_partial::<EMIT_RUNS>(
                        input,
                        take,
                        done,
                        writer.as_deref_mut(),
                        &mut on_run,
                    )?;
                    valid += step_valid;
                    done += step;
                }
                MultiRunKind::BitPackedMsb => {
                    valid += self.walk_bit_packed_msb::<EMIT_RUNS>(
                        input,
                        take,
                        done,
                        writer.as_deref_mut(),
                        &mut on_run,
                    )?;
                    done += take;
                }
            }
        }
        Ok(valid)
    }

    /// Decodes the next `count` definition levels from `input`, writing leaf validity
    /// (`level == max_level`) into `dst` starting at `dst_bit_offset` and returning the
    /// number of valid leaf rows.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if `input` is truncated, overflows a run header, or holds a
    /// definition level above `max_level`.
    pub(crate) fn decode_leaf(
        &mut self,
        input: &[u8],
        dst: &mut [u8],
        dst_bit_offset: usize,
        count: u32,
    ) -> Result<u32, RleError> {
        if count == 0 {
            return Ok(0);
        }
        assert!((dst_bit_offset + count as usize).div_ceil(8) <= dst.len());

        let mut writer = BitWriter::new(dst, dst_bit_offset);
        let valid = self.walk_runs::<false>(input, count, Some(&mut writer), |_, _| {})?;
        writer.finish();
        Ok(valid)
    }

    /// Decodes the next `count` definition levels from `input`, writing leaf validity
    /// (`level == max_level`) into `dst` starting at `dst_bit_offset` and passing each
    /// validated level run to `on_run(row_offset_within_step, run)` for ancestor validity
    /// thresholding in the same pass. Returns the number of valid leaf rows.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if `input` is truncated, overflows a run header, or holds a
    /// definition level above `max_level`.
    pub(crate) fn decode_with_runs(
        &mut self,
        input: &[u8],
        dst: &mut [u8],
        dst_bit_offset: usize,
        count: u32,
        on_run: impl FnMut(u32, LevelRun<'_>),
    ) -> Result<u32, RleError> {
        if count == 0 {
            return Ok(0);
        }
        assert!((dst_bit_offset + count as usize).div_ceil(8) <= dst.len());

        let mut writer = BitWriter::new(dst, dst_bit_offset);
        let valid = self.walk_runs::<true>(input, count, Some(&mut writer), on_run)?;
        writer.finish();
        Ok(valid)
    }

    /// Passes over the next `count` definition levels of `input` without writing any
    /// validity bitmap, returning how many have `level == max_level` (valid leaf rows).
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if `input` is truncated, overflows a run header, or holds a
    /// definition level above `max_level`.
    pub(crate) fn skip_levels(&mut self, input: &[u8], count: u32) -> Result<u32, RleError> {
        self.walk_runs::<false>(input, count, None, |_, _| {})
    }
}

/// Where an `RLE` `BOOLEAN` page's reads are in its stream: the stream's decoder.
///
/// The stream carries no value count, so its end is held to its page at the page's last
/// row: the run holding the last value must end the stream, its own values left over
/// accepted. A bit-packed run is padded to a group of 8 by every writer (arrow-rs and
/// parquet-java), and a repeated run longer than the page needs is accepted alike, as
/// arrow-rs accepts it; any byte after that run is an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RleBooleanCursor {
    decoder: BitRleDecoder,
}

impl RleBooleanCursor {
    /// A cursor at the first value of the stream in `values`, the values section of a
    /// page of `page_value_count` rows with `levels`, and the size of the length prefix
    /// ahead of the stream, which is checked here.
    ///
    /// The length must be the rest of the section exactly: a writer gives the stream's
    /// length, and nothing follows it. A page of nothing but nulls holds no values, and
    /// its writer may store nothing at all (no prefix) or an empty stream; in nested
    /// columns a page with mixed definition levels all below `definition_level_max` also
    /// holds no values.
    pub(crate) fn begin(
        values: &[u8],
        levels: &PageLevels,
        page_value_count: u32,
    ) -> Result<(Self, u32), DecodeError> {
        let cursor = Self {
            decoder: BitRleDecoder::default(),
        };
        if values.is_empty()
            && matches!(
                levels,
                PageLevels::AllNull { .. } | PageLevels::MultiMixed(_)
            )
        {
            return Ok((cursor, 0));
        }
        let Some((length, stream)) = values.split_first_chunk::<4>() else {
            let expected = u64::from(LENGTH_PREFIX_SIZE);
            return Err(values_size_error(page_value_count, expected, values));
        };
        let length = u32::from_le_bytes(*length);
        if u64::from(length) != stream.len() as u64 {
            let expected = u64::from(length) + u64::from(LENGTH_PREFIX_SIZE);
            return Err(values_size_error(page_value_count, expected, values));
        }
        Ok((cursor, LENGTH_PREFIX_SIZE))
    }

    /// Passes over `valid_count` values of `stream`.
    pub(crate) fn skip(&mut self, stream: &[u8], valid_count: u32) -> Result<(), DecodeError> {
        self.decoder.skip_bits(stream, valid_count)?;
        Ok(())
    }

    /// Checks, at the page's last row, that the run holding its last value ends `stream`,
    /// the stream of a page of `page_value_count` rows.
    pub(crate) fn check_page_end(
        self,
        stream: &[u8],
        page_value_count: u32,
    ) -> Result<(), DecodeError> {
        let size_read = self.decoder.size_read();
        if size_read != stream.len() as u64 {
            // The sizes are the section's, prefix included: a stream that was read has
            // one.
            let prefix = u64::from(LENGTH_PREFIX_SIZE);
            return Err(DecodeError::ValuesSize {
                values: page_value_count,
                expected: size_read + prefix,
                found: u32::try_from(stream.len() as u64 + prefix).unwrap_or(u32::MAX),
            });
        }
        Ok(())
    }

    /// Decodes one step's rows from `stream` into `target`, whose values are the bitmap
    /// through the step's last row, and moves past the step's values. A row that is null
    /// is left alone when the whole step is, and gets a `0` bit otherwise.
    pub(crate) fn decode_step(
        &mut self,
        stream: &[u8],
        row_validity: RowValidity<'_>,
        target: Target<'_>,
    ) -> Result<Step, DecodeError> {
        let Target {
            values: bytes,
            bit_offset,
            row_count,
            ..
        } = target;
        let mut dst = BitsMut { bytes, bit_offset };
        match row_validity {
            RowValidity::AllValid => {
                self.decoder
                    .decode_bits(stream, dst.bytes, dst.bit_offset, row_count)?;
            }
            RowValidity::AllNull => {}
            RowValidity::Mixed(window) => {
                decode_rle_bit_blocks(&mut self.decoder, stream, window, &mut dst, row_count)?;
            }
        }
        // A bitmap is handed whole to every step, so a step moves no values start.
        Ok(Step::whole(
            row_count,
            row_validity.valid_count(row_count),
            0,
        ))
    }
}

/// Decodes the valid rows of `window`, `row_count` rows, from `stream` into `dst`, a block
/// at a time: onto the stack, then deposited among the block's rows.
///
/// Kept out of line: the block is on the stack, and inlined into the per-step page read
/// that frame would be carried by every other step too.
#[inline(never)]
fn decode_rle_bit_blocks(
    decoder: &mut BitRleDecoder,
    stream: &[u8],
    window: ValidityWindow<'_>,
    dst: &mut BitsMut<'_>,
    row_count: u32,
) -> Result<(), RleError> {
    decode_dense_bit_blocks(window, dst, row_count as usize, |dense, valid_count| {
        decoder.decode_bits(stream, dense.bytes, dense.bit_offset, valid_count)?;
        Ok(())
    })
}

/// Kind of run currently active in a general [`RleDecoder`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum GeneralRunKind {
    /// A repeated run of one `u32` value.
    #[default]
    Repeated,
    /// A bit-packed run of 8-value groups (`bit_width` bytes per group).
    BitPacked,
}

/// One decoded chunk yielded by [`RleDecoder::decode_next_run`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RleChunk {
    /// `count` identical copies of `value` (already validated `< max_exclusive`).
    Repeated {
        /// The repeated value.
        value: u32,
        /// Number of repetitions (`>= 1`).
        count: usize,
    },
    /// `count` validated values written into the caller's scratch buffer (`buf[..count]`).
    Values {
        /// Number of values written (`>= 1`).
        count: usize,
    },
}

/// Stateful, borrow-free RLE/bit-packed hybrid decoder for general bit widths (`0..=32`).
///
/// Used for dictionary index streams (`RLE_DICTIONARY` / `PLAIN_DICTIONARY`). Keeps only
/// positions, the current run state, and at most one partial 8-value bit-packed group, so
/// callers can store it directly and rewind via `Copy` when a variable-width output
/// buffer fills mid-page.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct RleDecoder {
    /// Byte position in the RLE payload slice (after the leading `bit_width` byte).
    pos: u32,
    /// Value bit width (`0..=32`).
    bit_width: u8,
    /// Kind of the current run.
    run_kind: GeneralRunKind,
    /// Value for [`GeneralRunKind::Repeated`].
    run_value: u32,
    /// Unconsumed values left in the current run (always a multiple of 8 for
    /// [`GeneralRunKind::BitPacked`], because partially consumed groups live in
    /// `group_buf`).
    run_remaining: u32,
    /// Buffered values from the most recently unpacked partial 8-value group.
    group_buf: [u32; 8],
    /// Next unread lane in `group_buf` (`0..=group_len`).
    group_pos: u8,
    /// Valid lanes in `group_buf` (`0` or `8`, or fewer than 8 for a truncated final
    /// group).
    group_len: u8,
}

impl RleDecoder {
    /// Creates a new decoder for an RLE/bit-packed hybrid stream with `bit_width` bits
    /// per value (`0..=32`).
    ///
    /// # Errors
    ///
    /// Returns [`RleError::InvalidBitWidth`] if `bit_width > 32`.
    pub(crate) const fn new(bit_width: u8) -> Result<Self, RleError> {
        if bit_width > 32 {
            return Err(RleError::InvalidBitWidth { bit_width });
        }
        Ok(Self {
            pos: 0,
            bit_width,
            run_kind: GeneralRunKind::Repeated,
            run_value: 0,
            run_remaining: 0,
            group_buf: [0; 8],
            group_pos: 0,
            group_len: 0,
        })
    }

    /// Returns `true` when every `bit_width`-bit unsigned integer is strictly less than
    /// `max_exclusive`, proving all unpacked bit-packed values in range with zero
    /// per-value checks.
    #[must_use]
    pub(crate) const fn values_bounded_by_bit_width(&self, max_exclusive: u32) -> bool {
        self.bit_width < 32 && (1_u64 << self.bit_width) <= (max_exclusive as u64)
    }

    /// Advances past any exhausted runs, and bit-packed runs of no groups, until
    /// `self.run_remaining > 0`.
    fn next_non_empty_run(&mut self, input: &[u8]) -> Result<(), RleError> {
        while self.run_remaining == 0 {
            self.next_run(input)?;
        }
        Ok(())
    }

    /// Parses the next run header from `input` at `self.pos`.
    fn next_run(&mut self, input: &[u8]) -> Result<(), RleError> {
        debug_assert_eq!(self.run_remaining, 0);
        debug_assert_eq!(self.group_pos, self.group_len);
        match read_run_header(input, &mut self.pos, self.bit_width)? {
            RunHeader::Repeated { value, count } => {
                self.run_kind = GeneralRunKind::Repeated;
                self.run_value = value;
                self.run_remaining = count;
            }
            RunHeader::BitPacked { count } => {
                self.run_kind = GeneralRunKind::BitPacked;
                self.run_remaining = count;
            }
        }
        Ok(())
    }

    /// The bytes at `self.pos` of the bit-packed groups holding the next `value_count`
    /// values, with their length.
    ///
    /// Some writers end a page's final group at the byte holding its last value instead
    /// of padding the group to `bit_width` bytes, and arrow-rs reads them. So the span is
    /// cut short at the end of `input` as long as every requested value's bits are there.
    fn bit_packed_bytes<'a>(
        &self,
        input: &'a [u8],
        value_count: u32,
    ) -> Result<(&'a [u8], u32), RleError> {
        let bit_width = u64::from(self.bit_width);
        let group_size = u64::from(value_count.div_ceil(8)) * bit_width;
        let needed_size = (u64::from(value_count) * bit_width).div_ceil(8);
        let Some(available) = input.get(self.pos as usize..) else {
            return Err(RleError::UnexpectedEof);
        };
        let size = group_size.min(available.len() as u64);
        if size < needed_size {
            return Err(RleError::UnexpectedEof);
        }
        let Ok(size_u32) = u32::try_from(size) else {
            return Err(RleError::HeaderOverflow);
        };
        Ok((&available[..size_u32 as usize], size_u32))
    }

    /// Unpacks the bit-packed group in `packed` into `self.group_buf`, marking `consumed`
    /// of its values as already taken.
    ///
    /// `packed` is shorter than `bit_width` bytes only for a truncated final group (see
    /// [`bit_packed_bytes`](Self::bit_packed_bytes)). Then it is zero-padded to unpack, and
    /// only the values its bytes fully hold are kept, so asking for more is an error
    /// rather than a padding zero.
    fn unpack_tail_group(&mut self, packed: &[u8], consumed: u8) {
        let group_size = usize::from(self.bit_width);
        self.group_buf = unpack_group_padded_u32(packed, self.bit_width);
        self.group_len = if packed.len() == group_size {
            8
        } else {
            debug_assert!(packed.len() < group_size);
            // `packed.len() < group_size` makes this less than 8.
            u8::try_from(packed.len() * 8 / group_size).unwrap_or(0)
        };
        debug_assert!(consumed <= self.group_len);
        self.group_pos = consumed;
    }

    /// Advances the current bit-packed run by `take` values (`<= self.run_remaining`),
    /// unpacking into `dst` when `Some` and buffering any unread tail values of the final
    /// partial 8-value group in `self.group_buf`.
    fn step_bit_packed(
        &mut self,
        input: &[u8],
        take: u32,
        dst: Option<&mut [u32]>,
    ) -> Result<(), RleError> {
        let full_groups = take / 8;
        let tail = take % 8;
        let total_groups = full_groups + u32::from(tail > 0);
        let (packed, byte_len) = self.bit_packed_bytes(input, take)?;
        let full_values = full_groups as usize * 8;
        let full_bytes = full_groups as usize * usize::from(self.bit_width);
        if let Some(buf) = dst {
            if full_groups > 0 {
                unpack_groups_u32(
                    &packed[..full_bytes],
                    &mut buf[..full_values],
                    self.bit_width,
                );
            }
            if tail > 0 {
                // `tail < 8`.
                self.unpack_tail_group(&packed[full_bytes..], u8::try_from(tail).unwrap_or(0));
                buf[full_values..full_values + tail as usize]
                    .copy_from_slice(&self.group_buf[..tail as usize]);
            }
        } else if tail > 0 {
            self.unpack_tail_group(&packed[full_bytes..], u8::try_from(tail).unwrap_or(0));
        }
        self.pos = self
            .pos
            .checked_add(byte_len)
            .ok_or(RleError::HeaderOverflow)?;
        self.run_remaining -= total_groups * 8;
        Ok(())
    }

    /// Decodes the next chunk of up to `max_count` values (`max_count > 0`) from `input`,
    /// validating that every decoded value is strictly less than `max_exclusive`.
    ///
    /// Repeated runs are returned as [`RleChunk::Repeated`] without writing to `buf`;
    /// bit-packed runs (and buffered partial groups) unpack up to `max_count.min(buf.len())`
    /// values into `buf` and return [`RleChunk::Values`].
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if `input` is truncated, overflows a run header, or holds a
    /// value `>= max_exclusive`.
    pub(crate) fn decode_next_run(
        &mut self,
        input: &[u8],
        buf: &mut [u32],
        max_count: usize,
        max_exclusive: u32,
    ) -> Result<RleChunk, RleError> {
        debug_assert!(max_count > 0);
        debug_assert_ne!(buf.len(), 0);

        // For `bit_width == 0`, an empty payload represents an unlimited stream of zeros
        // (e.g. a 1-entry dictionary where Parquet writes only the 1-byte `bit_width = 0`).
        if self.bit_width == 0 && input.is_empty() {
            if max_exclusive == 0 {
                return Err(RleError::ValueOutOfRange { value: 0, max: 0 });
            }
            return Ok(RleChunk::Repeated {
                value: 0,
                count: max_count,
            });
        }

        // Drain leftover values from an already-unpacked partial 8-value group first.
        let buffered = usize::from(self.group_len - self.group_pos);
        if buffered > 0 {
            let take = max_count.min(buf.len()).min(buffered);
            let start = usize::from(self.group_pos);
            buf[..take].copy_from_slice(&self.group_buf[start..start + take]);
            if !self.values_bounded_by_bit_width(max_exclusive) {
                validate_indices(&buf[..take], max_exclusive)?;
            }
            self.group_pos += u8::try_from(take).unwrap_or(0);
            return Ok(RleChunk::Values { count: take });
        }

        if self.run_remaining == 0 {
            self.next_non_empty_run(input)?;
        }

        match self.run_kind {
            GeneralRunKind::Repeated => {
                if self.run_value >= max_exclusive {
                    return Err(RleError::ValueOutOfRange {
                        value: self.run_value,
                        max: max_exclusive.saturating_sub(1),
                    });
                }
                let take = max_count.min(self.run_remaining as usize);
                self.run_remaining -= u32::try_from(take).unwrap_or(u32::MAX);
                Ok(RleChunk::Repeated {
                    value: self.run_value,
                    count: take,
                })
            }
            GeneralRunKind::BitPacked => {
                let take = max_count.min(buf.len()).min(self.run_remaining as usize);
                // `take <= run_remaining`, a `u32`.
                let take_u32 = u32::try_from(take).ok().ok_or(RleError::HeaderOverflow)?;
                self.step_bit_packed(input, take_u32, Some(&mut buf[..take]))?;
                if !self.values_bounded_by_bit_width(max_exclusive) {
                    validate_indices(&buf[..take], max_exclusive)?;
                }
                Ok(RleChunk::Values { count: take })
            }
        }
    }

    /// Skips `count` values in `input` without writing output or unpacking full
    /// bit-packed groups.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if `input` is truncated or overflows a run header.
    pub(crate) fn skip(&mut self, input: &[u8], count: u32) -> Result<(), RleError> {
        if count == 0 || (self.bit_width == 0 && input.is_empty()) {
            return Ok(());
        }
        let mut remaining = count;
        while remaining > 0 {
            let buffered = u32::from(self.group_len - self.group_pos);
            if buffered > 0 {
                let take = remaining.min(buffered);
                self.group_pos += u8::try_from(take).unwrap_or(0);
                remaining -= take;
                continue;
            }
            if self.run_remaining == 0 {
                self.next_non_empty_run(input)?;
            }
            let take = remaining.min(self.run_remaining);
            match self.run_kind {
                GeneralRunKind::Repeated => {
                    self.run_remaining -= take;
                }
                GeneralRunKind::BitPacked => {
                    self.step_bit_packed(input, take, None)?;
                }
            }
            remaining -= take;
        }
        Ok(())
    }
}

/// Validates that every index in `values` is strictly less than `max_exclusive`, folding
/// the maximum so the loop auto-vectorizes and branches once per block.
fn validate_indices(values: &[u32], max_exclusive: u32) -> Result<(), RleError> {
    if max_exclusive == 0 {
        if let Some(&first) = values.first() {
            return Err(RleError::ValueOutOfRange {
                value: first,
                max: 0,
            });
        }
        return Ok(());
    }
    let max_val = values.iter().copied().fold(0_u32, u32::max);
    if max_val >= max_exclusive {
        return Err(RleError::ValueOutOfRange {
            value: max_val,
            max: max_exclusive - 1,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::primitives::{fill_bits, pack_lsb_u32, write_word_bits};

    /// Expands a [`LevelRun`] into individual `u8` levels in `out`, verifying all run
    /// representations (`Repeated`, `BitPlanes2`, `Values`).
    fn push_level_run(out: &mut Vec<u8>, run: LevelRun<'_>) {
        match run {
            LevelRun::Repeated { value, count } => {
                out.extend(std::iter::repeat_n(value, count as usize));
            }
            LevelRun::BitPlanes2 { bit0, bit1, count } => {
                for bit in 0..count {
                    let b0 = u8::try_from((bit0 >> bit) & 1).unwrap();
                    let b1 = u8::try_from((bit1 >> bit) & 1).unwrap();
                    out.push(b0 | (b1 << 1));
                }
            }
            LevelRun::Values(vs) => out.extend_from_slice(vs),
        }
    }

    impl RleDecoder {
        /// Decodes exactly `dst.len()` values from `input` into `dst`, each checked to be
        /// below `max_exclusive`.
        fn decode_u32(
            &mut self,
            input: &[u8],
            dst: &mut [u32],
            max_exclusive: u32,
        ) -> Result<(), RleError> {
            let mut done = 0_usize;
            while done < dst.len() {
                let remaining = dst.len() - done;
                match self.decode_next_run(input, &mut dst[done..], remaining, max_exclusive)? {
                    RleChunk::Repeated { value, count } => {
                        dst[done..done + count].fill(value);
                        done += count;
                    }
                    RleChunk::Values { count } => {
                        done += count;
                    }
                }
            }
            Ok(())
        }
    }

    #[test]
    fn the_length_prefix_is_the_rest_of_the_section() {
        let levels = PageLevels::AllValid;
        let prefix_size = |values: &[u8], page_levels: &PageLevels| {
            RleBooleanCursor::begin(values, page_levels, 8).map(|(_, size)| size)
        };
        assert_eq!(prefix_size(&[2, 0, 0, 0, 16, 1], &levels), Ok(4));
        let size_error = |expected, found| DecodeError::ValuesSize {
            values: 8,
            expected,
            found,
        };
        for (values, expected) in [
            (&[3_u8, 0, 0, 0, 16, 1][..], 7),
            (&[1, 0, 0, 0, 16, 1], 5),
            (&[0xFF, 0xFF, 0xFF, 0xFF, 16, 1], u64::from(u32::MAX) + 4),
            (&[2, 0, 0], 4),
            (&[], 4),
        ] {
            let found = u32::try_from(values.len()).unwrap();
            assert_eq!(
                prefix_size(values, &levels),
                Err(size_error(expected, found)),
                "{values:?}"
            );
        }
        // A page of nulls (or mixed nested levels with zero valid values) may store no
        // stream, or an empty one.
        let all_null = PageLevels::AllNull { level: 0 };
        assert_eq!(prefix_size(&[], &all_null), Ok(0));
        assert_eq!(prefix_size(&[0, 0, 0, 0], &all_null), Ok(4));
        let multi = PageLevels::MultiMixed(LevelRleDecoder::default());
        assert_eq!(prefix_size(&[], &multi), Ok(0));
    }

    /// Test-only run description for generating arbitrary legal 1-bit RLE/bit-packed
    /// streams, including streams arrow-rs never writes (runs of length 1, bit-packed
    /// runs of no groups, padded final bit-packed groups).
    #[derive(Debug, Clone)]
    enum TestRun {
        Repeated { value: bool, count: u32 },
        BitPacked { bytes: Vec<u8> },
    }

    fn write_varint(out: &mut Vec<u8>, mut value: u32) {
        loop {
            let byte = (value & 0x7F) as u8;
            value >>= 7;
            if value == 0 {
                out.push(byte);
                break;
            }
            out.push(byte | 0x80);
        }
    }

    fn serialize_runs(runs: &[TestRun]) -> (Vec<u8>, Vec<bool>) {
        let mut encoded = Vec::new();
        let mut expected = Vec::new();
        for run in runs {
            match run {
                TestRun::Repeated { value, count } => {
                    write_varint(&mut encoded, count << 1);
                    encoded.push(u8::from(*value));
                    expected.extend(std::iter::repeat_n(*value, *count as usize));
                }
                TestRun::BitPacked { bytes } => {
                    let groups = u32::try_from(bytes.len()).unwrap();
                    write_varint(&mut encoded, (groups << 1) | 1);
                    encoded.extend_from_slice(bytes);
                    for &byte in bytes {
                        for bit in 0..8 {
                            expected.push((byte >> bit) & 1 != 0);
                        }
                    }
                }
            }
        }
        (encoded, expected)
    }

    fn bit_at(bytes: &[u8], index: usize) -> bool {
        (bytes[index >> 3] >> (index & 7)) & 1 != 0
    }

    /// Counts occurrences of `target` in `slice`.
    fn count_eq_u8(slice: &[u8], target: u8) -> u32 {
        slice
            .iter()
            .fold(0_u32, |acc, &v| acc + u32::from(v == target))
    }

    /// Packs `values` (`bit_width` in `2..=8`) in deprecated Parquet `BIT_PACKED` MSB-first
    /// order, zero-padding the final byte.
    fn pack_msb_u8(values: &[u8], bit_width: u8) -> Vec<u8> {
        let total_bits = values.len() * usize::from(bit_width);
        let mut out = vec![0_u8; total_bits.div_ceil(8)];
        let mut bit_pos = 0_usize;
        for &val in values {
            for b in (0..bit_width).rev() {
                let bit = (val >> b) & 1;
                let byte_idx = bit_pos >> 3;
                let shift = 7 - (bit_pos & 7);
                out[byte_idx] |= bit << shift;
                bit_pos += 1;
            }
        }
        out
    }

    #[test]
    fn compact_even_bits_and_2bit_fast_path_cover_all_group_counts() {
        for bit in 0_u32..32 {
            assert_eq!(compact_even_bits(1_u64 << (bit * 2)), 1_u32 << bit);
        }
        assert_eq!(compact_even_bits(0x5555_5555_5555_5555), u32::MAX);
        assert_eq!(compact_even_bits(0), 0);

        for max_level in [2_u8, 3] {
            // Exercise every group count across the 1-group u16, 2..=4-group single-word,
            // 5..=7-group two-word, and multi-block 8-group paths.
            for groups in 1_usize..=20 {
                let value_count = groups * 8;
                let values: Vec<u32> = (0..value_count)
                    .map(|i| {
                        u32::try_from((i * 5 + groups) % (usize::from(max_level) + 1)).unwrap()
                    })
                    .collect();
                let expected: Vec<u8> = values.iter().map(|&v| u8::try_from(v).unwrap()).collect();
                let (encoded, _) =
                    serialize_general_runs(&[GeneralTestRun::BitPacked { values }], 2);
                let total_u32 = u32::try_from(value_count).unwrap();

                // 0-ancestor (`decode_leaf`) path.
                let PageLevels::MultiMixed(mut dec_leaf) =
                    LevelRleDecoder::classify(&encoded, total_u32, max_level).unwrap()
                else {
                    panic!("expected MultiMixed");
                };
                let mut leaf_val = vec![0xAA_u8; value_count.div_ceil(8)];
                let valid = dec_leaf
                    .decode_leaf(&encoded, &mut leaf_val, 0, total_u32)
                    .unwrap();
                assert_eq!(valid, count_eq_u8(&expected, max_level));
                for (i, &lvl) in expected.iter().enumerate() {
                    assert_eq!(bit_at(&leaf_val, i), lvl == max_level);
                }

                // Ancestor (`decode_with_runs`) path.
                let PageLevels::MultiMixed(mut dec_anc) =
                    LevelRleDecoder::classify(&encoded, total_u32, max_level).unwrap()
                else {
                    panic!("expected MultiMixed");
                };
                let mut anc_val = vec![0x55_u8; value_count.div_ceil(8)];
                let mut reconstructed = Vec::with_capacity(value_count);
                let valid_anc = dec_anc
                    .decode_with_runs(&encoded, &mut anc_val, 0, total_u32, |_, run| {
                        push_level_run(&mut reconstructed, run);
                    })
                    .unwrap();
                assert_eq!(valid_anc, valid);
                assert_eq!(reconstructed, expected);
                assert_eq!(anc_val, leaf_val);
            }

            // Out-of-range `3` inside `max_level == 2` at every lane of a 15-group run.
            if max_level == 2 {
                let value_count = 15 * 8;
                for bad_lane in [0_usize, 7, 31, 32, 63, 64, 95, 96, 119] {
                    let mut values = vec![1_u32; value_count];
                    values[bad_lane] = 3;
                    let (encoded, _) =
                        serialize_general_runs(&[GeneralTestRun::BitPacked { values }], 2);
                    let total_u32 = u32::try_from(value_count).unwrap();
                    let PageLevels::MultiMixed(mut dec) =
                        LevelRleDecoder::classify(&encoded, total_u32, 2).unwrap()
                    else {
                        panic!("expected MultiMixed");
                    };
                    let mut validity = vec![0_u8; value_count.div_ceil(8)];
                    assert_eq!(
                        dec.decode_leaf(&encoded, &mut validity, 0, total_u32),
                        Err(RleError::ValueOutOfRange { value: 3, max: 2 }),
                        "bad_lane={bad_lane}"
                    );
                    assert_eq!(
                        dec.decode_with_runs(&encoded, &mut validity, 0, total_u32, |_, _| {}),
                        Err(RleError::ValueOutOfRange { value: 3, max: 2 }),
                        "with_runs bad_lane={bad_lane}"
                    );
                }
            }
        }
    }

    #[test]
    fn classify_recognizes_all_valid_all_null_and_mixed() {
        let (all_valid, _) = serialize_runs(&[TestRun::Repeated {
            value: true,
            count: 100,
        }]);
        assert_eq!(
            BitRleDecoder::classify(&all_valid, 100),
            Ok(PageLevels::AllValid)
        );
        // Oversized single RLE run still covers the whole page.
        assert_eq!(
            BitRleDecoder::classify(&all_valid, 50),
            Ok(PageLevels::AllValid)
        );

        let (all_null, _) = serialize_runs(&[TestRun::Repeated {
            value: false,
            count: 100,
        }]);
        assert_eq!(
            BitRleDecoder::classify(&all_null, 100),
            Ok(PageLevels::AllNull { level: 0 })
        );

        // A leading bit-packed run of no groups before an all-valid run still classifies
        // cleanly.
        let (with_empty, _) = serialize_runs(&[
            TestRun::BitPacked { bytes: vec![] },
            TestRun::Repeated {
                value: true,
                count: 20,
            },
        ]);
        assert_eq!(
            BitRleDecoder::classify(&with_empty, 20),
            Ok(PageLevels::AllValid)
        );

        // A zero header is the end of the values, as other readers take it: the levels
        // after it are missing.
        let (with_zero, _) = serialize_runs(&[
            TestRun::Repeated {
                value: false,
                count: 0,
            },
            TestRun::Repeated {
                value: true,
                count: 20,
            },
        ]);
        assert_eq!(
            BitRleDecoder::classify(&with_zero, 20),
            Err(RleError::UnexpectedEof)
        );

        // A shorter repeated run followed by another run is BitMixed.
        let (mixed, _) = serialize_runs(&[
            TestRun::Repeated {
                value: true,
                count: 10,
            },
            TestRun::Repeated {
                value: false,
                count: 5,
            },
        ]);
        assert!(matches!(
            BitRleDecoder::classify(&mixed, 15),
            Ok(PageLevels::BitMixed(_))
        ));
    }

    #[test]
    fn bit_packed_levels_with_no_header_are_classified_and_decoded() {
        // Thirteen levels, least significant bit first, the last three bits of the second
        // byte padding that must not count.
        assert_eq!(
            BitRleDecoder::classify_bit_packed(&[0xFF, 0x1F], 13),
            Ok(PageLevels::AllValid)
        );
        assert_eq!(
            BitRleDecoder::classify_bit_packed(&[0xFF, 0xFF], 13),
            Ok(PageLevels::AllValid)
        );
        assert_eq!(
            BitRleDecoder::classify_bit_packed(&[0, 0xE0], 13),
            Ok(PageLevels::AllNull { level: 0 })
        );
        assert_eq!(
            BitRleDecoder::classify_bit_packed(&[0xFF], 13),
            Err(RleError::UnexpectedEof)
        );
        let levels = [0b1010_0101, 0b0001_0110];
        let Ok(PageLevels::BitMixed(mut decoder)) = BitRleDecoder::classify_bit_packed(&levels, 13)
        else {
            panic!("mixed levels");
        };
        // Read in pieces at a destination bit offset, then the rest passed over.
        let mut validity = [0xFF_u8; 3];
        assert_eq!(decoder.decode_bits(&levels, &mut validity, 3, 5), Ok(2));
        assert_eq!(decoder.decode_bits(&levels, &mut validity, 8, 6), Ok(4));
        assert_eq!(validity[0] >> 3, 0b0_0101);
        assert_eq!(validity[1] & 0x3F, 0b11_0101);
        assert_eq!(decoder.skip_bits(&levels, 2), Ok(1));
        assert_eq!(decoder.size_read(), 2);
    }

    #[test]
    fn size_read_ends_at_the_current_run() {
        // A repeated run of 20 `true`s, then a bit-packed run of two groups.
        let stream = [40_u8, 1, 5, 0xAA, 0x55];
        let mut decoder = BitRleDecoder::default();
        assert_eq!(decoder.size_read(), 0);
        // Inside the repeated run, its value read: the run's bytes are read.
        assert_eq!(decoder.skip_bits(&stream, 3), Ok(3));
        assert_eq!(decoder.size_read(), 2);
        assert_eq!(decoder.skip_bits(&stream, 17), Ok(17));
        assert_eq!(decoder.size_read(), 2);
        // Inside the bit-packed run: its groups count whatever was read of them.
        assert_eq!(decoder.skip_bits(&stream, 1), Ok(0));
        assert_eq!(decoder.size_read(), 5);
        assert_eq!(decoder.skip_bits(&stream, 15), Ok(8));
        assert_eq!(decoder.size_read(), 5);
    }

    #[test]
    fn malformed_streams_return_errors() {
        // Empty input.
        assert_eq!(
            BitRleDecoder::classify(&[], 1),
            Err(RleError::UnexpectedEof)
        );
        // Truncated varint.
        assert_eq!(
            BitRleDecoder::classify(&[0x80], 1),
            Err(RleError::UnexpectedEof)
        );
        // 5th byte overflow (>= 0x10).
        assert_eq!(
            BitRleDecoder::classify(&[0x80, 0x80, 0x80, 0x80, 0x10], 1),
            Err(RleError::HeaderOverflow)
        );
        // Bit-packed group count overflowing `u32` when multiplied by 8.
        let mut overflow_bp = Vec::new();
        write_varint(&mut overflow_bp, ((u32::MAX / 8 + 1) << 1) | 1);
        assert_eq!(
            BitRleDecoder::classify(&overflow_bp, 1),
            Err(RleError::HeaderOverflow)
        );
        // RLE run missing its value byte.
        assert_eq!(
            BitRleDecoder::classify(&[4], 2),
            Err(RleError::UnexpectedEof)
        );
        // RLE run with level value > 1.
        assert_eq!(
            BitRleDecoder::classify(&[4, 2], 2),
            Err(RleError::ValueOutOfRange { value: 2, max: 1 })
        );
        // Bit-packed run missing payload bytes.
        let PageLevels::BitMixed(mut decoder) = BitRleDecoder::classify(&[3], 5).unwrap() else {
            panic!("expected BitMixed");
        };
        let mut validity = [0_u8; 1];
        assert_eq!(
            decoder.decode_bits(&[3], &mut validity, 0, 5),
            Err(RleError::UnexpectedEof)
        );
        // Max legal bit-packed group count on a truncated buffer must return UnexpectedEof
        // without overflowing span math on either 32-bit or 64-bit targets.
        let mut huge_bp = Vec::new();
        write_varint(&mut huge_bp, ((u32::MAX / 8) << 1) | 1);
        let PageLevels::BitMixed(mut huge_dec) = BitRleDecoder::classify(&huge_bp, 1).unwrap()
        else {
            panic!("expected BitMixed");
        };
        assert_eq!(
            huge_dec.skip_bits(&huge_bp, u32::MAX / 8 * 8),
            Err(RleError::UnexpectedEof)
        );
        let mut huge_validity = [0_u8; 2];
        assert_eq!(
            huge_dec.decode_bits(&huge_bp, &mut huge_validity, 0, 16),
            Err(RleError::UnexpectedEof)
        );
    }

    #[test]
    fn level_rle_classifies_all_valid_all_null_and_mixed() {
        // Repeated max_level (3) -> AllValid.
        let (all_valid, _) = serialize_general_runs(
            &[GeneralTestRun::Repeated {
                value: 3,
                count: 50,
            }],
            2,
        );
        assert_eq!(
            LevelRleDecoder::classify(&all_valid, 50, 3),
            Ok(PageLevels::AllValid)
        );

        // Repeated level 2 < max_level 3 -> AllNull { level: 2 }.
        let (all_null_2, _) = serialize_general_runs(
            &[GeneralTestRun::Repeated {
                value: 2,
                count: 50,
            }],
            2,
        );
        assert_eq!(
            LevelRleDecoder::classify(&all_null_2, 50, 3),
            Ok(PageLevels::AllNull { level: 2 })
        );

        // Repeated level > max_level -> ValueOutOfRange.
        let (oob, _) = serialize_general_runs(
            &[GeneralTestRun::Repeated {
                value: 3,
                count: 10,
            }],
            2,
        );
        assert_eq!(
            LevelRleDecoder::classify(&oob, 10, 2),
            Err(RleError::ValueOutOfRange { value: 3, max: 2 })
        );
    }

    #[test]
    fn level_rle_accepts_truncated_final_bit_packed_group_and_rejects_past_end() {
        for max_level in [2_u8, 3, 5, 7, 10, 15, 20, 40, 100, 200, 255] {
            let bit_width = bit_width_for_max(max_level);
            let values: Vec<u32> = (0_u32..20)
                .map(|i| (i * 7 + 1) % (u32::from(max_level) + 1))
                .collect();
            let packed = pack_lsb_u32(&values, bit_width);
            let backed_count = (packed.len() * 8 / usize::from(bit_width)).min(24);
            let mut encoded = vec![(3_u8 << 1) | 1];
            encoded.extend_from_slice(&packed);

            let PageLevels::MultiMixed(mut dec) =
                LevelRleDecoder::classify(&encoded, 20, max_level).unwrap()
            else {
                panic!("expected MultiMixed");
            };
            let mut validity = vec![0_u8; 4];
            let mut decoded_levels = Vec::new();
            // Decode in pieces that cross the truncated final group boundary.
            let v1 = dec
                .decode_with_runs(&encoded, &mut validity, 0, 17, |_, run| {
                    push_level_run(&mut decoded_levels, run);
                })
                .unwrap();
            let v2 = dec
                .decode_with_runs(&encoded, &mut validity, 17, 3, |_, run| {
                    push_level_run(&mut decoded_levels, run);
                })
                .unwrap();
            let expected_u8: Vec<u8> = values.iter().map(|&v| u8::try_from(v).unwrap()).collect();
            assert_eq!(decoded_levels, expected_u8, "max_level {max_level}");
            assert_eq!(v1 + v2, count_eq_u8(&expected_u8, max_level));

            // Asking for more than the backed values in the truncated final group errors.
            let PageLevels::MultiMixed(mut too_many) =
                LevelRleDecoder::classify(&encoded, 20, max_level).unwrap()
            else {
                panic!("expected MultiMixed");
            };
            let mut big_validity = vec![0_u8; 4];
            assert_eq!(
                too_many.decode_leaf(
                    &encoded,
                    &mut big_validity,
                    0,
                    u32::try_from(backed_count + 1).unwrap()
                ),
                Err(RleError::UnexpectedEof),
                "max_level {max_level}"
            );
        }
    }

    #[test]
    fn level_rle_rejects_out_of_range_bit_packed_and_msb_values() {
        // Hybrid bit-packed value 3 when max_level == 2 (bit_width == 2).
        let (encoded, _) = serialize_general_runs(
            &[GeneralTestRun::BitPacked {
                values: vec![0, 1, 2, 3, 0, 1, 2, 0],
            }],
            2,
        );
        let PageLevels::MultiMixed(mut dec) = LevelRleDecoder::classify(&encoded, 8, 2).unwrap()
        else {
            panic!("expected MultiMixed");
        };
        let mut validity = [0_u8; 1];
        assert_eq!(
            dec.decode_leaf(&encoded, &mut validity, 0, 8),
            Err(RleError::ValueOutOfRange { value: 3, max: 2 })
        );

        // Deprecated MSB-first BIT_PACKED with value 3 when max_level == 2.
        let msb = pack_msb_u8(&[0, 1, 2, 3, 2], 2);
        let PageLevels::MultiMixed(mut msb_dec) =
            LevelRleDecoder::classify_bit_packed_msb(&msb, 5, 2).unwrap()
        else {
            panic!("expected MultiMixed");
        };
        assert_eq!(
            msb_dec.decode_leaf(&msb, &mut validity, 0, 5),
            Err(RleError::ValueOutOfRange { value: 3, max: 2 })
        );

        // Valid values in first 3 lanes, invalid 4th lane: reading only 3 succeeds.
        let PageLevels::MultiMixed(mut partial_dec) =
            LevelRleDecoder::classify(&encoded, 3, 2).unwrap()
        else {
            panic!("expected MultiMixed");
        };
        assert_eq!(
            partial_dec.decode_leaf(&encoded, &mut validity, 0, 3),
            Ok(1)
        );
    }

    #[test]
    fn level_rle_msb_bit_packed_decodes_all_bit_widths_2_to_8() {
        for max_level in [2_u8, 3, 5, 7, 12, 15, 25, 63, 100, 128, 255] {
            let bit_width = bit_width_for_max(max_level);
            let levels: Vec<u8> = (0_usize..137)
                .map(|i| u8::try_from((i * 11 + 3) % (usize::from(max_level) + 1)).unwrap())
                .collect();
            let packed = pack_msb_u8(&levels, bit_width);
            let total_count = u32::try_from(levels.len()).unwrap();
            let PageLevels::MultiMixed(mut dec) =
                LevelRleDecoder::classify_bit_packed_msb(&packed, total_count, max_level).unwrap()
            else {
                panic!("expected MultiMixed");
            };
            let mut validity = vec![0xAA_u8; (levels.len() + 5).div_ceil(8)];
            let mut got_levels = Vec::new();
            let mut done = 0_usize;
            for step in [1_usize, 7, 64, 13, 52] {
                let take = (levels.len() - done).min(step);
                let _ = dec
                    .decode_with_runs(
                        &packed,
                        &mut validity,
                        5 + done,
                        u32::try_from(take).unwrap(),
                        |_, run| push_level_run(&mut got_levels, run),
                    )
                    .unwrap();
                done += take;
            }
            assert_eq!(got_levels, levels, "max_level {max_level}");
            for (i, &lvl) in levels.iter().enumerate() {
                assert_eq!(bit_at(&validity, 5 + i), lvl == max_level);
            }
            // Reading one more past `value_count` fails with UnexpectedEof.
            assert_eq!(
                dec.decode_leaf(&packed, &mut validity, 0, 1),
                Err(RleError::UnexpectedEof)
            );
        }
    }

    #[derive(Debug, Clone)]
    enum GeneralTestRun {
        Repeated { value: u32, count: u32 },
        BitPacked { values: Vec<u32> },
    }

    fn serialize_general_runs(runs: &[GeneralTestRun], bit_width: u8) -> (Vec<u8>, Vec<u32>) {
        let mask = if bit_width == 0 {
            0_u32
        } else if bit_width == 32 {
            u32::MAX
        } else {
            (1_u32 << bit_width) - 1
        };
        let byte_width = usize::from(bit_width.div_ceil(8));
        let mut encoded = Vec::new();
        let mut expected = Vec::new();
        for run in runs {
            match run {
                GeneralTestRun::Repeated { value, count } => {
                    let v = value & mask;
                    write_varint(&mut encoded, count << 1);
                    encoded.extend_from_slice(&v.to_le_bytes()[..byte_width]);
                    expected.extend(std::iter::repeat_n(v, *count as usize));
                }
                GeneralTestRun::BitPacked { values } => {
                    let groups = values.len() / 8;
                    let group_count = u32::try_from(groups).unwrap();
                    write_varint(&mut encoded, (group_count << 1) | 1);
                    let masked: Vec<u32> = values[..groups * 8].iter().map(|&v| v & mask).collect();
                    expected.extend_from_slice(&masked);
                    encoded.extend_from_slice(&pack_lsb_u32(&masked, bit_width));
                }
            }
        }
        (encoded, expected)
    }

    #[test]
    fn general_rle_accepts_truncated_final_bit_packed_group() {
        // arrow-rs reads writers that end a page's final bit-packed group at the last
        // value's byte instead of padding the group; the decoder must too.
        for bit_width in 1_u8..=32 {
            let max_value = u32::MAX >> (32 - u32::from(bit_width));
            let values: Vec<u32> = (0_u32..20)
                .map(|i| i.wrapping_mul(0x9E37_79B9) & max_value)
                .collect();
            let packed = pack_lsb_u32(&values, bit_width);
            // Values whose bits the stored bytes fully hold: the 20 written plus any the
            // final byte's padding bits happen to cover.
            let backed_count = (packed.len() * 8 / usize::from(bit_width)).min(24);
            let mut encoded = vec![(3_u8 << 1) | 1];
            encoded.extend_from_slice(&packed);
            let max_exclusive = u32::MAX;

            let new_decoder = || RleDecoder::new(bit_width).unwrap();

            let mut whole = new_decoder();
            let mut whole_values = vec![0_u32; 20];
            whole
                .decode_u32(&encoded, &mut whole_values, max_exclusive)
                .unwrap();
            assert_eq!(whole_values, values, "bit_width {bit_width}");

            // Batches that end inside the truncated group, then resume from it.
            let mut batched = new_decoder();
            let mut batched_values = vec![0_u32; 20];
            batched
                .decode_u32(&encoded, &mut batched_values[..17], max_exclusive)
                .unwrap();
            batched
                .decode_u32(&encoded, &mut batched_values[17..], max_exclusive)
                .unwrap();
            assert_eq!(batched_values, values, "bit_width {bit_width}");

            new_decoder().skip(&encoded, 20).unwrap();
            let mut skipped = new_decoder();
            skipped.skip(&encoded, 18).unwrap();
            let mut tail = [0_u32; 2];
            skipped
                .decode_u32(&encoded, &mut tail, max_exclusive)
                .unwrap();
            assert_eq!(tail, values[18..], "bit_width {bit_width}");

            // A value the stored bytes do not hold is still an error, not a padded zero,
            // whether asked for in one call or after draining the truncated group.
            let mut drained = new_decoder();
            let mut backed = vec![0_u32; backed_count];
            drained
                .decode_u32(&encoded, &mut backed, max_exclusive)
                .unwrap();
            assert_eq!(backed[..20], values, "bit_width {bit_width}");
            assert_eq!(
                drained.decode_u32(&encoded, &mut [0_u32; 1], max_exclusive),
                Err(RleError::UnexpectedEof),
                "bit_width {bit_width}"
            );
            let mut too_many = vec![0_u32; backed_count + 1];
            assert_eq!(
                new_decoder().decode_u32(&encoded, &mut too_many, max_exclusive),
                Err(RleError::UnexpectedEof),
                "bit_width {bit_width}"
            );
            assert_eq!(
                new_decoder().skip(&encoded, u32::try_from(backed_count + 1).unwrap()),
                Err(RleError::UnexpectedEof),
                "bit_width {bit_width}"
            );
        }
    }

    #[test]
    fn general_rle_rejects_bad_bit_widths_and_out_of_range_values() {
        assert_eq!(
            RleDecoder::new(33),
            Err(RleError::InvalidBitWidth { bit_width: 33 })
        );

        // bit_width == 0 with empty payload.
        let mut dec0 = RleDecoder::new(0).unwrap();
        let mut out = [99_u32; 17];
        dec0.decode_u32(&[], &mut out, 1).unwrap();
        assert_eq!(out, [0_u32; 17]);
        assert_eq!(
            dec0.decode_u32(&[], &mut out, 0),
            Err(RleError::ValueOutOfRange { value: 0, max: 0 })
        );

        // Out-of-range detection on a bit-packed run.
        let (encoded, _) = serialize_general_runs(
            &[GeneralTestRun::BitPacked {
                values: vec![0, 1, 2, 5, 0, 1, 2, 3],
            }],
            3,
        );
        let mut dec = RleDecoder::new(3).unwrap();
        let mut oob_out = [0_u32; 8];
        assert_eq!(
            dec.decode_u32(&encoded, &mut oob_out, 5),
            Err(RleError::ValueOutOfRange { value: 5, max: 4 })
        );
    }

    fn arb_test_run() -> impl Strategy<Value = TestRun> {
        prop_oneof![
            (any::<bool>(), 1_u32..400)
                .prop_map(|(value, count)| TestRun::Repeated { value, count }),
            prop::collection::vec(any::<u8>(), 0..20)
                .prop_map(|bytes| TestRun::BitPacked { bytes }),
        ]
    }

    fn arb_general_run() -> impl Strategy<Value = GeneralTestRun> {
        prop_oneof![
            (any::<u32>(), 1_u32..64)
                .prop_map(|(value, count)| GeneralTestRun::Repeated { value, count }),
            prop::collection::vec(any::<u32>(), 0..48).prop_map(|mut values| {
                values.truncate((values.len() / 8) * 8);
                GeneralTestRun::BitPacked { values }
            }),
        ]
    }

    fn arb_level_run(max_level: u8) -> impl Strategy<Value = GeneralTestRun> {
        let max_u32 = u32::from(max_level);
        prop_oneof![
            (0_u32..=max_u32, 1_u32..160)
                .prop_map(|(value, count)| GeneralTestRun::Repeated { value, count }),
            prop::collection::vec(0_u32..=max_u32, 0..160).prop_map(|mut values| {
                values.truncate((values.len() / 8) * 8);
                GeneralTestRun::BitPacked { values }
            }),
        ]
    }

    proptest! {
        #[test]
        fn random_legal_rle_streams_match_reference(
            runs in prop::collection::vec(arb_test_run(), 1..15),
            trim in 0_usize..7,
            batch_sizes in prop::collection::vec(1_u32..140, 1..20),
            init_offset in 0_usize..8,
        ) {
            let (encoded, full_bits) = serialize_runs(&runs);
            if full_bits.is_empty() {
                return Ok(());
            }
            let total = full_bits.len().saturating_sub(trim).max(1);
            let expected = &full_bits[..total];
            let total_u32 = u32::try_from(total).unwrap();

            // Skipping counts the same valid rows as the reference, whatever the steps.
            if let PageLevels::BitMixed(mut skipper) =
                BitRleDecoder::classify(&encoded, total_u32).unwrap()
            {
                let mut done = 0_usize;
                let mut step_index = 0_usize;
                while done < total {
                    let step = batch_sizes[step_index % batch_sizes.len()] as usize;
                    step_index += 1;
                    let take = (total - done).min(step);
                    let skipped = skipper
                        .skip_bits(&encoded, u32::try_from(take).unwrap())
                        .unwrap();
                    let want: u32 = expected[done..done + take].iter().map(|&b| u32::from(b)).sum();
                    prop_assert_eq!(skipped, want);
                    done += take;
                }
            }

            let classified = BitRleDecoder::classify(&encoded, total_u32).unwrap();
            let mut validity = vec![0x55_u8; (init_offset + total).div_ceil(8)];
            let valid_total = match classified {
                PageLevels::AllValid => {
                    fill_bits(&mut validity, init_offset, total, true);
                    total_u32
                }
                PageLevels::AllNull { .. } => {
                    fill_bits(&mut validity, init_offset, total, false);
                    0
                }
                PageLevels::BitMixed(mut decoder) => {
                    let mut done = 0_usize;
                    let mut valid = 0_u32;
                    let mut step_index = 0_usize;
                    while done < total {
                        let step = batch_sizes[step_index % batch_sizes.len()] as usize;
                        step_index += 1;
                        let take = (total - done).min(step);
                        valid += decoder
                            .decode_bits(
                                &encoded,
                                &mut validity,
                                init_offset + done,
                                u32::try_from(take).unwrap(),
                            )
                            .unwrap();
                        done += take;
                    }
                    valid
                }
                PageLevels::MultiMixed(_) => unreachable!("1-bit classifier"),
            };

            let expected_valid: u32 = expected.iter().map(|&b| u32::from(b)).sum();
            prop_assert_eq!(valid_total, expected_valid);
            for (i, &want) in expected.iter().enumerate() {
                prop_assert_eq!(bit_at(&validity, init_offset + i), want);
            }
        }

        #[test]
        fn random_multi_bit_level_streams_decode_skip_and_threshold(
            (max_level, runs) in (2_u8..=255).prop_flat_map(|max_level| {
                (Just(max_level), prop::collection::vec(arb_level_run(max_level), 1..12))
            }),
            trim in 0_usize..7,
            batch_sizes in prop::collection::vec(1_u32..140, 1..20),
            init_offset in 0_usize..8,
        ) {
            let bit_width = bit_width_for_max(max_level);
            let (encoded, full_vals) = serialize_general_runs(&runs, bit_width);
            if full_vals.is_empty() {
                return Ok(());
            }
            let total = full_vals.len().saturating_sub(trim).max(1);
            let expected: Vec<u8> = full_vals[..total]
                .iter()
                .map(|&v| u8::try_from(v).unwrap())
                .collect();
            let total_u32 = u32::try_from(total).unwrap();
            let anc_threshold = (max_level / 2).max(1);

            let classified = LevelRleDecoder::classify(&encoded, total_u32, max_level).unwrap();
            let mut leaf_validity = vec![0x55_u8; (init_offset + total).div_ceil(8)];
            let mut anc_validity = vec![0xAA_u8; (init_offset + total).div_ceil(8)];

            let valid_total = match classified {
                PageLevels::AllValid => {
                    fill_bits(&mut leaf_validity, init_offset, total, true);
                    fill_bits(&mut anc_validity, init_offset, total, true);
                    total_u32
                }
                PageLevels::AllNull { level } => {
                    fill_bits(&mut leaf_validity, init_offset, total, false);
                    fill_bits(&mut anc_validity, init_offset, total, level >= anc_threshold);
                    0
                }
                PageLevels::MultiMixed(mut decoder) => {
                    // Check skipping matches reference first on a copy.
                    let mut skipper = decoder;
                    let mut skip_done = 0_usize;
                    let mut skip_step = 0_usize;
                    while skip_done < total {
                        let take = (total - skip_done)
                            .min(batch_sizes[skip_step % batch_sizes.len()] as usize);
                        skip_step += 1;
                        let skipped = skipper
                            .skip_levels(&encoded, u32::try_from(take).unwrap())
                            .unwrap();
                        let want = count_eq_u8(&expected[skip_done..skip_done + take], max_level);
                        prop_assert_eq!(skipped, want);
                        skip_done += take;
                    }

                    // Decode leaf + ancestor threshold in one pass.
                    let mut done = 0_usize;
                    let mut valid = 0_u32;
                    let mut step_index = 0_usize;
                    while done < total {
                        let step = batch_sizes[step_index % batch_sizes.len()] as usize;
                        step_index += 1;
                        let take = (total - done).min(step);
                        let step_bit = init_offset + done;
                        valid += decoder
                            .decode_with_runs(
                                &encoded,
                                &mut leaf_validity,
                                step_bit,
                                u32::try_from(take).unwrap(),
                                |offset, run| {
                                    let bit = step_bit + offset as usize;
                                    match run {
                                        LevelRun::Repeated { value, count } => {
                                            fill_bits(
                                                &mut anc_validity,
                                                bit,
                                                count as usize,
                                                value >= anc_threshold,
                                            );
                                        }
                                        LevelRun::BitPlanes2 { bit0, bit1, count } => {
                                            let mask = match anc_threshold {
                                                1 => bit0 | bit1,
                                                2 => bit1,
                                                3 => bit0 & bit1,
                                                _ => 0,
                                            };
                                            write_word_bits(&mut anc_validity, bit, mask, count);
                                        }
                                        LevelRun::Values(levels) => {
                                            let mask = levels_ge_mask_tail(levels, anc_threshold);
                                            write_word_bits(
                                                &mut anc_validity,
                                                bit,
                                                mask,
                                                u32::try_from(levels.len()).unwrap(),
                                            );
                                        }
                                    }
                                },
                            )
                            .unwrap();
                        done += take;
                    }
                    valid
                }
                PageLevels::BitMixed(_) => unreachable!("multi-bit classifier"),
            };

            prop_assert_eq!(valid_total, count_eq_u8(&expected, max_level));
            for (i, &lvl) in expected.iter().enumerate() {
                prop_assert_eq!(bit_at(&leaf_validity, init_offset + i), lvl == max_level);
                prop_assert_eq!(
                    bit_at(&anc_validity, init_offset + i),
                    lvl >= anc_threshold
                );
            }
        }

        #[test]
        fn random_general_rle_streams_decode_and_skip(
            bit_width in 0_u8..=31,
            runs in prop::collection::vec(arb_general_run(), 1..12),
            trim in 0_usize..7,
            batch_sizes in prop::collection::vec(1_usize..40, 1..12),
            skip_count in 0_usize..64,
        ) {
            let (encoded, full_vals) = serialize_general_runs(&runs, bit_width);
            if full_vals.is_empty() {
                return Ok(());
            }
            let total = full_vals.len().saturating_sub(trim).max(1);
            let expected = &full_vals[..total];
            let max_exclusive = 1_u32 << bit_width;

            let mut dec = RleDecoder::new(bit_width).unwrap();
            let mut got = vec![0_u32; total];
            let mut done = 0_usize;
            let mut step = 0_usize;
            while done < total {
                let take = (total - done).min(batch_sizes[step % batch_sizes.len()]);
                step += 1;
                dec.decode_u32(&encoded, &mut got[done..done + take], max_exclusive).unwrap();
                done += take;
            }
            prop_assert_eq!(&got, expected);

            let skip = skip_count.min(total);
            let mut dec_skip = RleDecoder::new(bit_width).unwrap();
            dec_skip.skip(&encoded, u32::try_from(skip).unwrap()).unwrap();
            let mut tail = vec![0_u32; total - skip];
            dec_skip.decode_u32(&encoded, &mut tail, max_exclusive).unwrap();
            prop_assert_eq!(&tail, &expected[skip..]);
        }

        #[test]
        fn arbitrary_bytes_never_panic_rle(
            input in prop::collection::vec(any::<u8>(), 0..128),
            count in 1_u32..256,
            bit_width in 0_u8..=33,
            max_exclusive in 0_u32..512,
            max_level in 2_u8..=255,
        ) {
            if let Ok(PageLevels::BitMixed(mut decoder)) = BitRleDecoder::classify(&input, count) {
                let mut validity = vec![0_u8; (count as usize).div_ceil(8)];
                let _ = decoder.decode_bits(&input, &mut validity, 0, count);
            }
            if let Ok(PageLevels::BitMixed(mut decoder)) = BitRleDecoder::classify(&input, count) {
                let _ = decoder.skip_bits(&input, count);
            }
            if let Ok(PageLevels::MultiMixed(mut decoder)) =
                LevelRleDecoder::classify(&input, count, max_level)
            {
                let mut validity = vec![0_u8; (count as usize).div_ceil(8)];
                let _ = decoder.decode_leaf(&input, &mut validity, 0, count);
            }
            if let Ok(PageLevels::MultiMixed(mut decoder)) =
                LevelRleDecoder::classify(&input, count, max_level)
            {
                let _ = decoder.skip_levels(&input, count);
            }
            if let Ok(PageLevels::MultiMixed(mut decoder)) =
                LevelRleDecoder::classify_bit_packed_msb(&input, count, max_level)
            {
                let mut validity = vec![0_u8; (count as usize).div_ceil(8)];
                let _ = decoder.decode_leaf(&input, &mut validity, 0, count);
            }
            if let Ok(mut dec) = RleDecoder::new(bit_width) {
                let mut out = vec![0_u32; count as usize];
                let _ = dec.decode_u32(&input, &mut out, max_exclusive);
            }
            if let Ok(mut dec) = RleDecoder::new(bit_width) {
                let _ = dec.skip(&input, count);
            }
        }
    }
}
