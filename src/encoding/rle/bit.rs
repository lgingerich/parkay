//! The 1-bit front end: a flat column's definition levels, and `RLE` `BOOLEAN` values.

use super::core::{RunHeader, read_run_header};
use crate::errors::RleError;
use crate::primitives::{BitCursor, count_ones_bits};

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
/// [`read_run_header`]; the run state is its own rather than the `HybridCore` of the wider
/// front ends, because folding the bit into the run kind measured 6–13% faster on reads
/// of many short runs (`bool_rle_runs`, `int32_nullable_dense`).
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

    /// Reads up to the first run with values left and returns its `(value, count)` if it
    /// repeats one bit, so a caller can tell a page whose first run covers it.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if the run header is malformed or truncated, or its repeated
    /// value is above `1`.
    pub(crate) fn first_repeated_run(
        &mut self,
        input: &[u8],
    ) -> Result<Option<(bool, u32)>, RleError> {
        self.peek_repeated_run(input)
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
        while self.run_remaining == 0 {
            debug_assert_eq!(self.bit_offset, 0);
            match read_run_header::<u8>(input, &mut self.pos, 1)? {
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
        // Ensure `usize::from(offset) + take as usize` cannot overflow `usize` inside
        // `BitCursor::push_bits` or `count_ones_bits` on 32-bit targets.
        if usize::try_from(bit_len).is_err() {
            return Err(RleError::HeaderOverflow);
        }
        Ok(&input[start_byte..])
    }

    /// Advances `(pos, offset)` by `take` bits inside a bit-packed run.
    #[inline]
    fn advance_bit_cursor(&mut self, take: u32) -> Result<(), RleError> {
        let bit_advance = u64::from(self.bit_offset) + u64::from(take);
        self.pos = u32::try_from(bit_advance >> 3)
            .ok()
            .and_then(|bytes| self.pos.checked_add(bytes))
            .ok_or(RleError::HeaderOverflow)?;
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

    /// Decodes `count` (`1..=64`) 1-bit values into the low `count` bits of a `u64`
    /// (bits at and above `count` are zero).
    ///
    /// Fast-paths the common cases where the current run covers all `count` values (a
    /// single register fill for repeated runs, or a direct 8- or 9-byte load for a
    /// bit-packed chunk at any bit offset) without constructing a [`BitCursor`].
    #[inline]
    pub(crate) fn decode_word(&mut self, input: &[u8], count: u32) -> Result<u64, RleError> {
        debug_assert!(count > 0 && count <= 64);
        if self.run_remaining == 0 {
            self.next_non_empty_run(input)?;
        }
        if self.run_remaining >= count {
            match self.run_kind {
                BitRunKind::Zeros => {
                    self.run_remaining -= count;
                    return Ok(0);
                }
                BitRunKind::Ones => {
                    self.run_remaining -= count;
                    return Ok(u64::MAX >> (64 - count));
                }
                BitRunKind::BitPacked => {
                    let bit_offset = u32::from(self.bit_offset);
                    let total_bits = bit_offset + count;
                    if let Ok(start) = usize::try_from(self.pos)
                        && let Some((&low_bytes, tail)) =
                            input.get(start..).and_then(<[u8]>::split_first_chunk::<8>)
                    {
                        let raw = if total_bits <= 64 {
                            Some(u64::from_le_bytes(low_bytes) >> bit_offset)
                        } else if let Some(&high_byte) = tail.first() {
                            // `total_bits > 64` with `count <= 64` implies `bit_offset` is in
                            // `1..=7`, so `64 - bit_offset` is in `57..=63`.
                            let low = u64::from_le_bytes(low_bytes) >> bit_offset;
                            let high = u64::from(high_byte) << (64 - bit_offset);
                            Some(low | high)
                        } else {
                            None
                        };
                        if let Some(raw) = raw {
                            self.advance_bit_cursor(count)?;
                            self.run_remaining -= count;
                            return Ok(raw & (u64::MAX >> (64 - count)));
                        }
                    }
                }
            }
        }
        let mut bits = [0_u8; 8];
        self.decode_bits_uncounted(input, &mut bits, 0, count)?;
        Ok(u64::from_le_bytes(bits))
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
}
