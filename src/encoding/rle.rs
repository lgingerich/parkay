//! Parquet RLE/bit-packed hybrid decoders and `RLE` `BOOLEAN` page cursor:
//! - [`BitRleDecoder`] / [`PageLevels`]: specialized 1-bit decoder, streaming directly
//!   into Arrow bitmaps fused with popcount: flat nullable definition levels
//!   (`definition_level_max == 1`) into validity, and `RLE` `BOOLEAN` values into values.
//! - [`RleBooleanCursor`]: per-page cursor for `RLE`-encoded `BOOLEAN` values sections.
//! - [`RleDecoder`] / [`RleChunk`]: general `0..=32`-bit hybrid decoder for dictionary
//!   indices (`RLE_DICTIONARY` / `PLAIN_DICTIONARY`) and future multi-bit streams.

use super::{RowValidity, Step, Target, values_size_error};
use crate::errors::{DecodeError, RleError};
use crate::primitives::{
    BitWriter, BitsMut, ValidityWindow, count_ones_bits, decode_dense_bit_blocks,
    unpack_group_padded_u32, unpack_groups_u32,
};

/// Maximum bytes in an unsigned 32-bit LEB128 varint.
const VARINT_LEN_MAX: usize = 5;

/// Bytes of the length prefix ahead of an `RLE` `BOOLEAN` page's stream.
const LENGTH_PREFIX_SIZE: u32 = 4;

/// Reads an unsigned 32-bit LEB128 varint from `input[start..]`, returning
/// `(value, bytes_consumed)`.
///
/// # Errors
///
/// Returns [`RleError::UnexpectedEof`] if the varint is truncated, or
/// [`RleError::HeaderOverflow`] if it exceeds 32 bits.
fn read_rle_varint(input: &[u8], start: usize) -> Result<(u32, u32), RleError> {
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

/// Classification of a nullable page's definition levels after inspecting the first run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum PageLevels {
    /// The first run alone is a repeated run of `1`s covering every value in the page:
    /// the page is proven to have zero nulls.
    #[default]
    AllValid,
    /// The first run alone is a repeated run of `0`s covering every value in the page:
    /// every row in the page is null.
    AllNull,
    /// The page has bit-packed levels or multiple runs; decode on demand with the
    /// already-primed decoder.
    Mixed(BitRleDecoder),
}

impl BitRleDecoder {
    /// Inspects the first run of `input` for a page of `value_count` values (`> 0`).
    ///
    /// A page whose levels begin with one repeated run of `1`s covering at least
    /// `value_count` rows is proven all-valid without decoding anything further; one
    /// beginning with a repeated run of `0`s covering `value_count` rows is proven
    /// all-null. Otherwise returns [`PageLevels::Mixed`] with the first run already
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
                RunKind::RepeatedFalse => return Ok(PageLevels::AllNull),
                RunKind::BitPacked => {}
            }
        }
        Ok(PageLevels::Mixed(decoder))
    }

    /// Classifies `input` as one bit-packed run of `value_count` values (`> 0`) from its
    /// first bit, least significant first, with no run header: the levels of a page whose
    /// deprecated `BIT_PACKED` levels were put into this bit order. All `1`s are
    /// [`PageLevels::AllValid`] and all `0`s [`PageLevels::AllNull`]; otherwise a decoder
    /// at the run's first value is returned in [`PageLevels::Mixed`].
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
            return Ok(PageLevels::AllNull);
        }
        Ok(PageLevels::Mixed(Self {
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
    fn next_non_empty_run(&mut self, input: &[u8]) -> Result<(), RleError> {
        while self.run_remaining == 0 {
            self.next_run(input)?;
        }
        Ok(())
    }

    /// Parses the next run header from `input` at `self.pos`.
    fn next_run(&mut self, input: &[u8]) -> Result<(), RleError> {
        debug_assert_eq!(self.run_remaining, 0);
        debug_assert_eq!(self.bit_offset, 0);
        match read_run_header(input, &mut self.pos, 1)? {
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
                    if let Some(w) = writer.as_deref_mut() {
                        w.push_repeated(false, take);
                    }
                }
                RunKind::RepeatedTrue => {
                    if let Some(w) = writer.as_deref_mut() {
                        w.push_repeated(true, take);
                    }
                    valid += take;
                }
                RunKind::BitPacked => {
                    let span = self.bit_packed_span(input, take)?;
                    let bit_offset = usize::from(self.bit_offset);
                    valid += if let Some(w) = writer.as_deref_mut() {
                        w.push_bits::<true>(span, bit_offset, take as usize)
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
    /// its writer may store nothing at all (no prefix) or an empty stream.
    pub(crate) fn begin(
        values: &[u8],
        levels: &PageLevels,
        page_value_count: u32,
    ) -> Result<(Self, u32), DecodeError> {
        let cursor = Self {
            decoder: BitRleDecoder::default(),
        };
        if values.is_empty() && matches!(levels, PageLevels::AllNull) {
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
    use crate::primitives::{fill_bits, pack_lsb_u32};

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
        // A page of nulls may store no stream, or an empty one.
        assert_eq!(prefix_size(&[], &PageLevels::AllNull), Ok(0));
        assert_eq!(prefix_size(&[0, 0, 0, 0], &PageLevels::AllNull), Ok(4));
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
            Ok(PageLevels::AllNull)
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

        // A shorter repeated run followed by another run is Mixed.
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
            Ok(PageLevels::Mixed(_))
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
            Ok(PageLevels::AllNull)
        );
        assert_eq!(
            BitRleDecoder::classify_bit_packed(&[0xFF], 13),
            Err(RleError::UnexpectedEof)
        );
        let levels = [0b1010_0101, 0b0001_0110];
        let Ok(PageLevels::Mixed(mut decoder)) = BitRleDecoder::classify_bit_packed(&levels, 13)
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
        let PageLevels::Mixed(mut decoder) = BitRleDecoder::classify(&[3], 5).unwrap() else {
            panic!("expected Mixed");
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
        let PageLevels::Mixed(mut huge_dec) = BitRleDecoder::classify(&huge_bp, 1).unwrap() else {
            panic!("expected Mixed");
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
            if let PageLevels::Mixed(mut skipper) =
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
                PageLevels::AllNull => {
                    fill_bits(&mut validity, init_offset, total, false);
                    0
                }
                PageLevels::Mixed(mut decoder) => {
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
            };

            let expected_valid: u32 = expected.iter().map(|&b| u32::from(b)).sum();
            prop_assert_eq!(valid_total, expected_valid);
            for (i, &want) in expected.iter().enumerate() {
                prop_assert_eq!(bit_at(&validity, init_offset + i), want);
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
        ) {
            if let Ok(PageLevels::Mixed(mut decoder)) = BitRleDecoder::classify(&input, count) {
                let mut validity = vec![0_u8; (count as usize).div_ceil(8)];
                let _ = decoder.decode_bits(&input, &mut validity, 0, count);
            }
            if let Ok(PageLevels::Mixed(mut decoder)) = BitRleDecoder::classify(&input, count) {
                let _ = decoder.skip_bits(&input, count);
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
