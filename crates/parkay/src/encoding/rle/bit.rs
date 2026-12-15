//! The 1-bit front end: a flat column's definition levels, and `RLE` `BOOLEAN` values.

use super::core::{RunHeader, advance_pos, checked_span, next_non_empty_run};
use crate::errors::RleError;
use crate::primitives::{
    BitCursor, Bits, BitsMut, and_bits_in_place, any_bit_set, count_ones_bits, fill_bits_preserving,
};

/// The kind of run a [`BitRleDecoder`] is in, its bit folded in: one byte both picks the
/// run's path and gives a repeated run's fill.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum BitRunKind {
    /// A repeated run of `0`s.
    #[default]
    Zeros,
    /// A repeated run of `1`s.
    Ones,
    /// A bit-packed run.
    BitPacked,
}

/// Stateful, borrow-free RLE/bit-packed hybrid decoder for `bit_width == 1`, writing the
/// bits it decodes into a bitmap.
///
/// Keeps only positions and the current run (12 bytes, `Copy`), so a page's state holds
/// it and passes the stream on each call. Headers are read by the shared
/// [`next_non_empty_run`]; the bit is folded into [`BitRunKind`], which measured 6–13%
/// faster on reads of many short runs (`bool_rle_runs`, `int32_nullable_dense`).
///
/// After any decoding or skipping method returns `Err`, the decoder's state is
/// unspecified; callers that need to retry or inspect partial progress must copy it
/// beforehand.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct BitRleDecoder {
    /// Byte position in the stream: the next run header in a repeated run, and the byte
    /// holding the next unread bit in a bit-packed run.
    pos: u32,
    /// Bit offset within the byte at `pos` in a bit-packed run (`0..8`).
    bit_offset: u8,
    /// Kind of the current run.
    run_kind: BitRunKind,
    /// Values left in the current run.
    run_remaining: u32,
}

const _: () = assert!(size_of::<BitRleDecoder>() == 12);

impl BitRleDecoder {
    /// A decoder at the start of a hybrid stream.
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// True when the decoder is currently inside a non-empty bit-packed run.
    #[inline]
    #[must_use]
    pub(crate) const fn is_in_bit_packed_run(&self) -> bool {
        matches!(self.run_kind, BitRunKind::BitPacked) && self.run_remaining > 0
    }

    /// If the current (or next non-empty) run is a repeated run, returns
    /// `Some((value, remaining))` without consuming any bits.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if the run header is malformed or truncated, or its repeated
    /// value is above `1`.
    #[inline]
    pub(crate) fn peek_repeated_run(
        &mut self,
        input: &[u8],
    ) -> Result<Option<(bool, u32)>, RleError> {
        if self.run_remaining == 0 {
            self.next_non_empty_run(input)?;
        }
        Ok(match self.run_kind {
            BitRunKind::Zeros => Some((false, self.run_remaining)),
            BitRunKind::Ones => Some((true, self.run_remaining)),
            BitRunKind::BitPacked => None,
        })
    }

    /// Consumes `count` (`<= run_remaining`) bits from the current repeated run.
    #[inline]
    pub(crate) fn consume_repeated(&mut self, count: u32) {
        debug_assert!(!matches!(self.run_kind, BitRunKind::BitPacked));
        debug_assert!(count <= self.run_remaining);
        self.run_remaining -= count;
    }

    /// The bytes of `input` up to the end of the run the decoder is in: past every run
    /// read, and the bits of the current bit-packed run, its values read or not. A run of
    /// `count` bit-packed values covers `count / 8` bytes, its last group padded.
    #[must_use]
    pub(crate) const fn size_read(&self) -> u64 {
        let run_bits = match self.run_kind {
            BitRunKind::BitPacked => self.bit_offset as u64 + self.run_remaining as u64,
            BitRunKind::Zeros | BitRunKind::Ones => 0,
        };
        self.pos as u64 + run_bits.div_ceil(8)
    }

    /// Reads run headers up to a run with values left, checking a repeated run's value is
    /// a bit.
    ///
    /// Bounded: every header read consumes at least one byte of `input`.
    #[inline]
    fn next_non_empty_run(&mut self, input: &[u8]) -> Result<(), RleError> {
        debug_assert_eq!(self.run_remaining, 0);
        debug_assert_eq!(self.bit_offset, 0);
        match next_non_empty_run::<u8>(input, &mut self.pos, 1)? {
            RunHeader::Repeated { value, count } => {
                self.run_kind = match value {
                    0 => BitRunKind::Zeros,
                    1 => BitRunKind::Ones,
                    other => {
                        return Err(RleError::ValueOutOfRange {
                            value: u32::from(other),
                            max: 1,
                        });
                    }
                };
                self.run_remaining = count;
            }
            RunHeader::BitPacked { count } => {
                self.run_kind = BitRunKind::BitPacked;
                self.run_remaining = count;
            }
        }
        Ok(())
    }

    /// Validates that `input` holds `take` bits starting at `(pos, offset)` and returns
    /// `input[pos..]`, which covers those bits.
    ///
    /// Returning the rest of `input` (not just the span's exact bytes) lets
    /// [`BitCursor::push_bits`] load a short span as one 8-byte word.
    ///
    /// Uses `u64` and checked arithmetic so untrusted large run lengths cannot overflow
    /// `usize` on 32-bit targets before the bounds check against `input.len()`.
    fn bit_packed_span<'a>(&self, input: &'a [u8], take: u32) -> Result<&'a [u8], RleError> {
        let bit_len = u64::from(self.bit_offset) + u64::from(take);
        let _ = checked_span(input, self.pos, bit_len.div_ceil(8))?;
        // Ensure `usize::from(offset) + take as usize` cannot overflow `usize` inside
        // `BitCursor::push_bits` or `count_ones_bits` on 32-bit targets.
        if usize::try_from(bit_len).is_err() {
            return Err(RleError::HeaderOverflow);
        }
        Ok(&input[self.pos as usize..])
    }

    /// Advances `(pos, offset)` by `take` bits inside a bit-packed run.
    #[inline]
    fn advance_bit_cursor(&mut self, take: u32) -> Result<(), RleError> {
        let bit_advance = u64::from(self.bit_offset) + u64::from(take);
        advance_pos(&mut self.pos, bit_advance >> 3)?;
        self.bit_offset = (bit_advance & 7) as u8;
        Ok(())
    }

    /// Walks `count` bits across runs, writing them through `dst` when `Some` and
    /// returning the number of `1`s when `COUNT_ONES` (or `0` otherwise).
    #[inline(always)]
    fn walk_runs<const COUNT_ONES: bool>(
        &mut self,
        input: &[u8],
        count: u32,
        mut dst: Option<(&mut [u8], &mut BitCursor)>,
    ) -> Result<u32, RleError> {
        let mut done = 0_u32;
        let mut ones = 0_u32;
        // Bounded: every iteration advances `done` by >= 1 up to `count`, and
        // `next_non_empty_run` consumes >= 1 byte per run header.
        while done < count {
            if self.run_remaining == 0 {
                self.next_non_empty_run(input)?;
            }
            let take = (count - done).min(self.run_remaining);
            match self.run_kind {
                BitRunKind::Zeros => {
                    if let Some((bytes, cursor)) = dst.as_mut() {
                        cursor.push_repeated(bytes, false, take);
                    }
                }
                BitRunKind::Ones => {
                    if let Some((bytes, cursor)) = dst.as_mut() {
                        cursor.push_repeated(bytes, true, take);
                    }
                    if COUNT_ONES {
                        ones += take;
                    }
                }
                BitRunKind::BitPacked => {
                    let span = self.bit_packed_span(input, take)?;
                    let bit_offset = usize::from(self.bit_offset);
                    let run_ones = if let Some((bytes, cursor)) = dst.as_mut() {
                        cursor.push_bits::<COUNT_ONES>(bytes, span, bit_offset, take as usize)
                    } else if COUNT_ONES {
                        count_ones_bits(span, bit_offset, take as usize)
                    } else {
                        0
                    };
                    if COUNT_ONES {
                        ones += run_ones;
                    }
                    self.advance_bit_cursor(take)?;
                }
            }
            self.run_remaining -= take;
            done += take;
        }
        Ok(ones)
    }

    /// Loads `take` (`1..=64`) bits from the current bit-packed run into the low `take`
    /// bits of a `u64` (higher bits are zero) and advances `(pos, bit_offset)`.
    #[inline(always)]
    fn take_bit_packed_word(&mut self, input: &[u8], take: u32) -> Result<u64, RleError> {
        debug_assert!(take > 0 && take <= 64);
        let bit_offset = u32::from(self.bit_offset);
        let total_bits = bit_offset + take;
        let span = self.bit_packed_span(input, take)?;
        let raw = if let Some((&low_bytes, tail)) = span.split_first_chunk::<8>() {
            let low = u64::from_le_bytes(low_bytes) >> bit_offset;
            if total_bits <= 64 {
                low
            } else {
                // `total_bits > 64` with `take <= 64` implies `bit_offset` is in `1..=7`,
                // so `bit_packed_span` validated at least 9 bytes.
                low | (u64::from(tail[0]) << (64 - bit_offset))
            }
        } else {
            // Near the end of `input`: `span.len() < 8`, so `total_bits <= span.len() * 8`.
            let byte_count = total_bits.div_ceil(8) as usize;
            let mut buf = [0_u8; 8];
            buf[..byte_count].copy_from_slice(&span[..byte_count]);
            u64::from_le_bytes(buf) >> bit_offset
        };
        self.advance_bit_cursor(take)?;
        Ok(raw & (u64::MAX >> (64 - take)))
    }

    /// Accumulates `count` (`1..=64`) 1-bit values across multiple runs directly into a
    /// `u64`, without constructing a [`BitCursor`].
    #[inline(never)]
    fn decode_word_multi_run(&mut self, input: &[u8], count: u32) -> Result<u64, RleError> {
        let mut word = 0_u64;
        let mut filled = 0_u32;
        // Bounded: every iteration advances `filled` by >= 1 up to `count <= 64`.
        while filled < count {
            if self.run_remaining == 0 {
                self.next_non_empty_run(input)?;
            }
            let take = (count - filled).min(self.run_remaining);
            match self.run_kind {
                BitRunKind::Zeros => {}
                BitRunKind::Ones => {
                    word |= (u64::MAX >> (64 - take)) << filled;
                }
                BitRunKind::BitPacked => {
                    let bits = self.take_bit_packed_word(input, take)?;
                    word |= bits << filled;
                }
            }
            self.run_remaining -= take;
            filled += take;
        }
        Ok(word)
    }

    /// Decodes `count` (`1..=64`) 1-bit values into the low `count` bits of a `u64`
    /// (bits at and above `count` are zero).
    ///
    /// Fast-paths the common cases where the current run covers all `count` values, and
    /// otherwise accumulates directly into a `u64` across runs without constructing a
    /// [`BitCursor`].
    #[inline]
    pub(crate) fn decode_word(&mut self, input: &[u8], count: u32) -> Result<u64, RleError> {
        debug_assert!(count > 0 && count <= 64);
        if self.run_remaining == 0 {
            self.next_non_empty_run(input)?;
        }
        if self.run_remaining >= count {
            let word = match self.run_kind {
                BitRunKind::Zeros => 0,
                BitRunKind::Ones => u64::MAX >> (64 - count),
                BitRunKind::BitPacked => self.take_bit_packed_word(input, count)?,
            };
            self.run_remaining -= count;
            return Ok(word);
        }
        self.decode_word_multi_run(input, count)
    }

    /// Shared body of [`Self::decode_bits`] and [`Self::decode_bits_uncounted`].
    #[inline(always)]
    fn decode_bits_inner<const COUNT_ONES: bool>(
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

        let mut cursor = BitCursor::new(dst, dst_bit_offset);
        let ones = self.walk_runs::<COUNT_ONES>(input, count, Some((&mut *dst, &mut cursor)))?;
        cursor.finish(dst);
        Ok(ones)
    }

    /// Decodes the next `count` bits of `input` into the bitmap `dst` from
    /// `dst_bit_offset`, returning how many are `1`.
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
        self.decode_bits_inner::<true>(input, dst, dst_bit_offset, count)
    }

    /// Decodes the next `count` bits of `input` into the bitmap `dst` from
    /// `dst_bit_offset` without counting `1` bits.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if `input` is truncated, overflows a run header, or holds a
    /// repeated value above `1`.
    pub(crate) fn decode_bits_uncounted(
        &mut self,
        input: &[u8],
        dst: &mut [u8],
        dst_bit_offset: usize,
        count: u32,
    ) -> Result<(), RleError> {
        self.decode_bits_inner::<false>(input, dst, dst_bit_offset, count)?;
        Ok(())
    }

    /// Passes over the next `count` bits of `input`, returning how many are `1`.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if `input` is truncated, overflows a run header, or holds a
    /// repeated value above `1`.
    pub(crate) fn skip_bits(&mut self, input: &[u8], count: u32) -> Result<u32, RleError> {
        self.walk_runs::<true>(input, count, None)
    }

    /// Evaluates `value == target` over the next `count` bits of `input`, combining the
    /// result into `selection` in place with bitwise AND.
    ///
    /// Repeated runs are evaluated in `O(1)` per run; unselected 64-bit windows of
    /// bit-packed runs are skipped without matching.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if `input` is truncated, overflows a run header, or holds a
    /// repeated value above `1`.
    pub(crate) fn eval_bool(
        &mut self,
        input: &[u8],
        target: bool,
        selection: BitsMut<'_>,
        count: u32,
    ) -> Result<(), RleError> {
        let BitsMut {
            bytes: sel_bytes,
            bit_offset: sel_bit_offset,
        } = selection;
        let sel_base = sel_bit_offset as u32;
        let mut done = 0_u32;
        while done < count {
            let remaining = count - done;
            if let Some((run_val, run_rem)) = self.peek_repeated_run(input)? {
                let take = remaining.min(run_rem);
                self.consume_repeated(take);
                if run_val != target {
                    fill_bits_preserving(
                        BitsMut {
                            bytes: sel_bytes,
                            bit_offset: sel_bit_offset + done as usize,
                        },
                        take,
                        false,
                    );
                }
                done += take;
            } else {
                let take = remaining.min(64);
                if any_bit_set(sel_bytes, sel_base + done, take) {
                    let bits = self.decode_word(input, take)?;
                    let mask = if target { bits } else { !bits };
                    and_bits_in_place(
                        BitsMut {
                            bytes: sel_bytes,
                            bit_offset: sel_bit_offset + done as usize,
                        },
                        Bits {
                            bytes: &mask.to_le_bytes(),
                            bit_offset: 0,
                        },
                        take,
                    );
                } else {
                    self.skip_bits(input, take)?;
                }
                done += take;
            }
        }
        Ok(())
    }
}
