//! Parquet RLE/bit-packed hybrid decoders:
//! - [`BitRleDecoder`] / [`PageLevels`]: specialized 1-bit decoder, streaming directly
//!   into Arrow bitmaps fused with popcount: flat nullable definition levels
//!   (`definition_level_max == 1`) into validity, and `RLE` `BOOLEAN` values into values.
//! - [`RleDecoder`] / [`RleChunk`]: general `0..=32`-bit hybrid decoder for dictionary
//!   indices (`RLE_DICTIONARY` / `PLAIN_DICTIONARY`) and future multi-bit streams.

use super::bitmap::{BitWriter, count_ones_bits};
use super::bitpack::unpack_groups_u32;
use super::errors::RleError;

/// Maximum bytes in an unsigned 32-bit LEB128 varint.
const VARINT_LEN_MAX: usize = 5;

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
pub struct BitRleDecoder {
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
pub enum PageLevels {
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
    pub fn classify(input: &[u8], value_count: u32) -> Result<PageLevels, RleError> {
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
    pub fn classify_bit_packed(input: &[u8], value_count: u32) -> Result<PageLevels, RleError> {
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
    pub const fn size_read(&self) -> u64 {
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
    pub fn decode_bits(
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
    pub fn skip_bits(&mut self, input: &[u8], count: u32) -> Result<u32, RleError> {
        self.walk_runs(input, count, None)
    }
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
pub enum RleChunk {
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
pub struct RleDecoder {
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
    pub const fn new(bit_width: u8) -> Result<Self, RleError> {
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
    pub const fn values_bounded_by_bit_width(&self, max_exclusive: u32) -> bool {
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
        if packed.len() == group_size {
            unpack_groups_u32(packed, &mut self.group_buf, self.bit_width);
            self.group_len = 8;
        } else {
            debug_assert!(packed.len() < group_size);
            let mut padded = [0_u8; 32];
            padded[..packed.len()].copy_from_slice(packed);
            unpack_groups_u32(&padded[..group_size], &mut self.group_buf, self.bit_width);
            // `packed.len() < group_size` makes this less than 8.
            self.group_len = u8::try_from(packed.len() * 8 / group_size).unwrap_or(0);
        }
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
    pub fn decode_next_run(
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
    pub fn skip(&mut self, input: &[u8], count: u32) -> Result<(), RleError> {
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
mod tests;
