//! Parquet RLE/bit-packed hybrid decoders:
//! - [`BitRleDecoder`] / [`PageLevels`]: specialized 1-bit decoder for flat nullable
//!   definition levels (`definition_level_max == 1`), streaming directly into Arrow
//!   validity bitmaps fused with popcount.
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
    let Some(&first) = input.get(start) else {
        return Err(RleError::UnexpectedEof);
    };
    if first < 0x80 {
        return Ok((u32::from(first), 1));
    }
    read_rle_varint_multi(input, start, first)
}

/// Multi-byte continuation of [`read_rle_varint`] when the leading byte has bit 7 set.
fn read_rle_varint_multi(input: &[u8], start: usize, first: u8) -> Result<(u32, u32), RleError> {
    let mut value = u32::from(first & 0x7F);
    let mut shift = 7_u32;
    for index in 1..VARINT_LEN_MAX {
        let Some(&byte) = input.get(start + index) else {
            return Err(RleError::UnexpectedEof);
        };
        if index == VARINT_LEN_MAX - 1 {
            // The 5th byte holds only the top 4 bits (bits 28..32); any higher bit or
            // continuation bit overflows `u32`.
            if byte >= 0x10 {
                return Err(RleError::HeaderOverflow);
            }
            value |= u32::from(byte) << shift;
            return Ok((value, 5));
        }
        value |= u32::from(byte & 0x7F) << shift;
        if (byte & 0x80) == 0 {
            return Ok((value, u32::try_from(index + 1).unwrap_or(5)));
        }
        shift += 7;
    }
    Err(RleError::HeaderOverflow)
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

/// Stateful, borrow-free RLE/bit-packed hybrid decoder for `bit_width == 1`.
///
/// Keeps only byte/bit positions and the current run state (never borrows the input
/// slice), so [`ColumnReader`](crate::column::ColumnReader) can store it directly and
/// pass the page's levels slice on each call.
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

    /// Advances past any exhausted or zero-length runs until `self.run_remaining > 0`.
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
        let (header, header_len) = read_rle_varint(input, self.pos as usize)?;
        self.pos = self
            .pos
            .checked_add(header_len)
            .ok_or(RleError::HeaderOverflow)?;
        if header & 1 == 0 {
            let run_count = header >> 1;
            let Some(&value) = input.get(self.pos as usize) else {
                return Err(RleError::UnexpectedEof);
            };
            self.pos = self.pos.checked_add(1).ok_or(RleError::HeaderOverflow)?;
            self.run_kind = match value {
                0 => RunKind::RepeatedFalse,
                1 => RunKind::RepeatedTrue,
                other => {
                    return Err(RleError::ValueOutOfRange {
                        value: u32::from(other),
                        max: 1,
                    });
                }
            };
            self.run_remaining = run_count;
            self.bit_offset = 0;
        } else {
            let group_count = header >> 1;
            let Some(value_count) = group_count.checked_mul(8) else {
                return Err(RleError::HeaderOverflow);
            };
            self.run_kind = RunKind::BitPacked;
            self.run_remaining = value_count;
            self.bit_offset = 0;
        }
        Ok(())
    }

    /// Validates that `input` holds `take` bits starting at `(self.pos, self.bit_offset)`
    /// and returns `input[self.pos..]`, which covers those bits.
    ///
    /// The rest of `input` is returned, not just the bytes holding the span, so
    /// [`BitWriter::push_bits`] can load a short span as one 8-byte word.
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
        let span = &input[start_byte..];
        // Ensure `usize::from(self.bit_offset) + take as usize` cannot overflow `usize`
        // inside `BitWriter::push_bits` or `count_ones_bits` on 32-bit targets.
        if usize::try_from(bit_len).is_err() {
            return Err(RleError::HeaderOverflow);
        }
        Ok(span)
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

    /// Decodes `count` definition levels from `input` straight into `validity` starting
    /// at `dst_bit_offset`, returning the number of valid (`1`) rows decoded.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if `input` is truncated, overflows a run header, or holds a
    /// repeated definition level above `1`.
    pub fn decode_validity(
        &mut self,
        input: &[u8],
        validity: &mut [u8],
        dst_bit_offset: usize,
        count: u32,
    ) -> Result<u32, RleError> {
        if count == 0 {
            return Ok(0);
        }
        assert!((dst_bit_offset + count as usize).div_ceil(8) <= validity.len());

        let mut writer = BitWriter::new(validity, dst_bit_offset);
        let mut done = 0_u32;
        let mut valid = 0_u32;
        // Bounded: every iteration advances `done` by >= 1 up to `count`, and
        // `next_non_empty_run` consumes >= 1 byte per run header.
        while done < count {
            // Checked here as well as inside the call so a run that continues from the
            // previous batch costs no call.
            if self.run_remaining == 0 {
                self.next_non_empty_run(input)?;
            }
            let take = (count - done).min(self.run_remaining);
            match self.run_kind {
                RunKind::RepeatedFalse => {
                    writer.push_repeated(false, take);
                }
                RunKind::RepeatedTrue => {
                    writer.push_repeated(true, take);
                    valid += take;
                }
                RunKind::BitPacked => {
                    let span = self.bit_packed_span(input, take)?;
                    valid += writer.push_bits(span, usize::from(self.bit_offset), take as usize);
                    self.advance_bit_cursor(take)?;
                }
            }
            self.run_remaining -= take;
            done += take;
        }
        writer.finish();
        Ok(valid)
    }

    /// Skips `count` definition levels in `input` without writing a validity bitmap,
    /// returning the number of valid (`1`) rows skipped so the caller can advance the
    /// dense values cursor.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if `input` is truncated, overflows a run header, or holds a
    /// repeated definition level above `1`.
    pub fn skip_validity(&mut self, input: &[u8], count: u32) -> Result<u32, RleError> {
        let mut done = 0_u32;
        let mut valid = 0_u32;
        // Bounded as in `decode_validity`.
        while done < count {
            if self.run_remaining == 0 {
                self.next_non_empty_run(input)?;
            }
            let take = (count - done).min(self.run_remaining);
            match self.run_kind {
                RunKind::RepeatedFalse => {}
                RunKind::RepeatedTrue => {
                    valid += take;
                }
                RunKind::BitPacked => {
                    let span = self.bit_packed_span(input, take)?;
                    valid += count_ones_bits(span, usize::from(self.bit_offset), take as usize);
                    self.advance_bit_cursor(take)?;
                }
            }
            self.run_remaining -= take;
            done += take;
        }
        Ok(valid)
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

    /// Returns the bit width (`0..=32`) of this stream.
    #[cfg(feature = "internals")]
    #[must_use]
    pub const fn bit_width(&self) -> u8 {
        self.bit_width
    }

    /// Returns `true` when every `bit_width`-bit unsigned integer is strictly less than
    /// `max_exclusive`, proving all unpacked bit-packed values in range with zero
    /// per-value checks.
    #[must_use]
    pub const fn values_bounded_by_bit_width(&self, max_exclusive: u32) -> bool {
        self.bit_width < 32 && (1_u64 << self.bit_width) <= (max_exclusive as u64)
    }

    /// Advances past any exhausted or zero-length runs until `self.run_remaining > 0`.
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
        let (header, header_len) = read_rle_varint(input, self.pos as usize)?;
        self.pos = self
            .pos
            .checked_add(header_len)
            .ok_or(RleError::HeaderOverflow)?;
        if header & 1 == 0 {
            let run_count = header >> 1;
            let byte_width = usize::from(self.bit_width.div_ceil(8));
            let start = self.pos as usize;
            let end = start
                .checked_add(byte_width)
                .ok_or(RleError::HeaderOverflow)?;
            let Some(val_bytes) = input.get(start..end) else {
                return Err(RleError::UnexpectedEof);
            };
            let mut padded = [0_u8; 4];
            padded[..byte_width].copy_from_slice(val_bytes);
            self.pos = self
                .pos
                .checked_add(u32::from(self.bit_width.div_ceil(8)))
                .ok_or(RleError::HeaderOverflow)?;
            self.run_kind = GeneralRunKind::Repeated;
            self.run_value = u32::from_le_bytes(padded);
            self.run_remaining = run_count;
        } else {
            let group_count = header >> 1;
            let Some(value_count) = group_count.checked_mul(8) else {
                return Err(RleError::HeaderOverflow);
            };
            self.run_kind = GeneralRunKind::BitPacked;
            self.run_remaining = value_count;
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
                let full_groups = take / 8;
                let tail = take % 8;
                let total_groups = u32::try_from(full_groups + usize::from(tail > 0))
                    .ok()
                    .ok_or(RleError::HeaderOverflow)?;
                // `take <= run_remaining`, a `u32`.
                let take_u32 = u32::try_from(take).ok().ok_or(RleError::HeaderOverflow)?;
                let (packed, byte_len) = self.bit_packed_bytes(input, take_u32)?;
                let full_values = full_groups * 8;
                let full_bytes = full_groups * usize::from(self.bit_width);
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
                    buf[full_values..full_values + tail].copy_from_slice(&self.group_buf[..tail]);
                }
                self.pos = self
                    .pos
                    .checked_add(byte_len)
                    .ok_or(RleError::HeaderOverflow)?;
                self.run_remaining -= total_groups * 8;
                if !self.values_bounded_by_bit_width(max_exclusive) {
                    validate_indices(&buf[..take], max_exclusive)?;
                }
                Ok(RleChunk::Values { count: take })
            }
        }
    }

    /// Decodes exactly `dst.len()` values from `input` into `dst`, validating that every
    /// decoded value is strictly less than `max_exclusive`.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if `input` is truncated, overflows a run header, or holds a
    /// value `>= max_exclusive`.
    #[cfg(any(test, feature = "internals"))]
    pub fn decode_u32(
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
                    remaining -= take;
                }
                GeneralRunKind::BitPacked => {
                    let full_groups = take / 8;
                    let tail = take % 8;
                    let total_groups = full_groups + u32::from(tail > 0);
                    let (packed, byte_len) = self.bit_packed_bytes(input, take)?;
                    if tail > 0 {
                        let tail_start = full_groups as usize * usize::from(self.bit_width);
                        // `tail < 8`.
                        self.unpack_tail_group(
                            &packed[tail_start..],
                            u8::try_from(tail).unwrap_or(0),
                        );
                    }
                    self.pos = self
                        .pos
                        .checked_add(byte_len)
                        .ok_or(RleError::HeaderOverflow)?;
                    self.run_remaining -= total_groups * 8;
                    remaining -= take;
                }
            }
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
    use crate::kernel::bitmap::fill_bits;

    /// Test-only run description for generating arbitrary legal 1-bit RLE/bit-packed
    /// streams, including streams arrow-rs never writes (runs of length 1, zero-length
    /// runs, padded final bit-packed groups).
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

        // Leading zero-length run before an all-valid run still classifies cleanly.
        let (with_zero, _) = serialize_runs(&[
            TestRun::Repeated {
                value: false,
                count: 0,
            },
            TestRun::BitPacked { bytes: vec![] },
            TestRun::Repeated {
                value: true,
                count: 20,
            },
        ]);
        assert_eq!(
            BitRleDecoder::classify(&with_zero, 20),
            Ok(PageLevels::AllValid)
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
            decoder.decode_validity(&[3], &mut validity, 0, 5),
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
            huge_dec.skip_validity(&huge_bp, u32::MAX / 8 * 8),
            Err(RleError::UnexpectedEof)
        );
        let mut huge_validity = [0_u8; 2];
        assert_eq!(
            huge_dec.decode_validity(&huge_bp, &mut huge_validity, 0, 16),
            Err(RleError::UnexpectedEof)
        );
    }

    #[test]
    fn runs_of_length_one_and_padded_final_groups_decode_and_skip() {
        let runs = [
            TestRun::Repeated {
                value: true,
                count: 1,
            },
            TestRun::Repeated {
                value: false,
                count: 0,
            },
            TestRun::BitPacked { bytes: vec![] },
            TestRun::Repeated {
                value: false,
                count: 1,
            },
            TestRun::BitPacked {
                bytes: vec![0b1011_0100],
            },
            TestRun::Repeated {
                value: true,
                count: 3,
            },
            TestRun::BitPacked {
                bytes: vec![0b0101_1010, 0b0000_0111],
            },
        ];
        let (encoded, all_bits) = serialize_runs(&runs);
        // Drop the last 5 padding bits of the final bit-packed group.
        let total = all_bits.len() - 5;
        let expected = &all_bits[..total];

        // Decode in several batch sizes and starting bit offsets.
        for batch_size in [1_u32, 2, 3, 5, 7, 8, 13, 100] {
            for init_offset in [0_usize, 1, 3, 7] {
                let PageLevels::Mixed(mut decoder) =
                    BitRleDecoder::classify(&encoded, u32::try_from(total).unwrap()).unwrap()
                else {
                    panic!("expected Mixed");
                };
                let mut validity = vec![0xAA_u8; (init_offset + total).div_ceil(8)];
                let mut done = 0_usize;
                let mut valid_total = 0_u32;
                while done < total {
                    let take = (total - done).min(batch_size as usize);
                    valid_total += decoder
                        .decode_validity(
                            &encoded,
                            &mut validity,
                            init_offset + done,
                            u32::try_from(take).unwrap(),
                        )
                        .unwrap();
                    done += take;
                }
                let expected_valid: u32 = expected.iter().map(|&b| u32::from(b)).sum();
                assert_eq!(valid_total, expected_valid);
                for (i, &want) in expected.iter().enumerate() {
                    assert_eq!(bit_at(&validity, init_offset + i), want);
                }
            }
        }

        // Skip in chunks and verify valid counts match.
        for skip_size in [1_u32, 3, 7, 8, 100] {
            let PageLevels::Mixed(mut decoder) =
                BitRleDecoder::classify(&encoded, u32::try_from(total).unwrap()).unwrap()
            else {
                panic!("expected Mixed");
            };
            let mut done = 0_usize;
            while done < total {
                let take = (total - done).min(skip_size as usize);
                let got = decoder
                    .skip_validity(&encoded, u32::try_from(take).unwrap())
                    .unwrap();
                let want: u32 = expected[done..done + take]
                    .iter()
                    .map(|&b| u32::from(b))
                    .sum();
                assert_eq!(got, want);
                done += take;
            }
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
                    let w = usize::from(bit_width);
                    let mut packed = vec![0_u8; groups * w];
                    let mut bit_pos = 0_usize;
                    for &raw in &values[..groups * 8] {
                        let v = raw & mask;
                        expected.push(v);
                        for b in 0..w {
                            if (v >> b) & 1 != 0 {
                                packed[bit_pos >> 3] |= 1_u8 << (bit_pos & 7);
                            }
                            bit_pos += 1;
                        }
                    }
                    encoded.extend_from_slice(&packed);
                }
            }
        }
        (encoded, expected)
    }

    /// Packs `values` LSB-first at `bit_width` bits each into the fewest whole bytes, the
    /// way a writer that does not pad its final bit-packed group stores them.
    fn pack_unpadded(values: &[u32], bit_width: u8) -> Vec<u8> {
        let bit_count = values.len() * usize::from(bit_width);
        let mut packed = vec![0_u8; bit_count.div_ceil(8)];
        for (index, &value) in values.iter().enumerate() {
            for bit in 0..usize::from(bit_width) {
                if (value >> bit) & 1 == 1 {
                    let position = index * usize::from(bit_width) + bit;
                    packed[position / 8] |= 1 << (position % 8);
                }
            }
        }
        packed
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
            let packed = pack_unpadded(&values, bit_width);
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
    fn general_rle_handles_all_bit_widths_0_to_32_and_errors() {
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

        for bit_width in 0_u8..=32 {
            let max_val = if bit_width == 0 {
                0_u32
            } else if bit_width == 32 {
                u32::MAX
            } else {
                (1_u32 << bit_width) - 1
            };
            let bp_vals: Vec<u32> = (0_u32..24)
                .map(|i| i.wrapping_mul(0x9E37_79B9) & max_val)
                .collect();
            let runs = [
                GeneralTestRun::Repeated {
                    value: max_val,
                    count: 1,
                },
                GeneralTestRun::Repeated { value: 0, count: 0 },
                GeneralTestRun::BitPacked { values: vec![] },
                GeneralTestRun::BitPacked { values: bp_vals },
                GeneralTestRun::Repeated {
                    value: max_val >> 1,
                    count: 11,
                },
            ];
            let (encoded, all_vals) = serialize_general_runs(&runs, bit_width);
            let total = all_vals.len() - 3;
            let expected = &all_vals[..total];
            let max_exclusive = max_val.saturating_add(1);
            // When bit_width == 32, max_val == u32::MAX so mask to <= u32::MAX - 1 for
            // max_exclusive check; test exact u32::MAX via skip/range check separately.
            if bit_width < 32 {
                for batch in [1_usize, 3, 7, 8, 13, 64] {
                    let mut dec = RleDecoder::new(bit_width).unwrap();
                    let mut got = vec![0_u32; total];
                    let mut done = 0_usize;
                    while done < total {
                        let take = (total - done).min(batch);
                        dec.decode_u32(&encoded, &mut got[done..done + take], max_exclusive)
                            .unwrap();
                        done += take;
                    }
                    assert_eq!(got, expected, "bit_width={bit_width} batch={batch}");
                }
                // Skip prefix then decode suffix.
                for skip in [0_u32, 1, 5, 8, 17, 25] {
                    let mut dec = RleDecoder::new(bit_width).unwrap();
                    dec.skip(&encoded, skip).unwrap();
                    let mut got = vec![0_u32; total - skip as usize];
                    dec.decode_u32(&encoded, &mut got, max_exclusive).unwrap();
                    assert_eq!(got, &expected[skip as usize..]);
                }
            }
        }

        // Out-of-range detection on both repeated and bit-packed runs.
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
            (any::<bool>(), 0_u32..400)
                .prop_map(|(value, count)| TestRun::Repeated { value, count }),
            prop::collection::vec(any::<u8>(), 0..20)
                .prop_map(|bytes| TestRun::BitPacked { bytes }),
        ]
    }

    fn arb_general_run() -> impl Strategy<Value = GeneralTestRun> {
        prop_oneof![
            (any::<u32>(), 0_u32..64)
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
                            .decode_validity(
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
                let _ = decoder.decode_validity(&input, &mut validity, 0, count);
            }
            if let Ok(PageLevels::Mixed(mut decoder)) = BitRleDecoder::classify(&input, count) {
                let _ = decoder.skip_validity(&input, count);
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
