//! The `2..=8`-bit front end: runs of byte-sized symbols, such as a nested column's
//! definition levels.

use super::core::{RunHeader, RunKind, advance_pos, checked_span, next_non_empty_run};
use crate::errors::RleError;
use crate::primitives::{
    BitCursor, unpack_group_padded, unpack_groups_checked_u8, unpack_groups_u8, unpack_u8_ge_mask,
    unpack_u8_ge_mask_checked,
};

/// One stretch of symbols from [`ByteRleDecoder::walk_runs`], exactly as the stream holds
/// them: nothing is checked against a maximum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ByteRun<'a> {
    /// `count` copies of `value`.
    Repeated { value: u8, count: u32 },
    /// `count` (`1..=64`) 2-bit symbols as bit-planes left spread over even bits: bit 0
    /// of symbol `i` is bit `2 * (i % 32)` of `bit0[i / 32]`, its bit 1 the same bit of
    /// `bit1`, and every other bit is zero. Bitwise operations combine the planes in this
    /// form, and [`compact_plane`] packs the one result a caller needs into a mask.
    BitPlanes2 {
        bit0: [u64; 2],
        bit1: [u64; 2],
        count: u32,
    },
    /// `1..=64` symbols unpacked one a byte.
    Symbols(&'a [u8]),
}

/// Where [`ByteRleDecoder::walk_runs`] and
/// [`BitPackedMsb::walk_runs`](super::BitPackedMsb::walk_runs) hand each stretch of
/// symbols, in order; an error stops the walk and is returned.
///
/// A trait rather than a closure so the caller marks its handler `#[inline(always)]`:
/// called from several places in the walk, a closure is left out of line, a call per run.
pub(crate) trait ByteRunSink {
    /// Takes the next stretch of symbols.
    fn run(&mut self, run: ByteRun<'_>) -> Result<(), RleError>;
}

impl<F: FnMut(ByteRun<'_>) -> Result<(), RleError>> ByteRunSink for F {
    #[inline(always)]
    fn run(&mut self, run: ByteRun<'_>) -> Result<(), RleError> {
        self(run)
    }
}

/// Stateful, borrow-free RLE/bit-packed hybrid decoder for `bit_width` in `2..=8`.
///
/// Keeps only positions and the current run (12 bytes, `Copy`), never an unpacked group,
/// so a page's state stays small and rewinding is a plain copy. In a bit-packed run, `pos`
/// is the start of the current 8-value group and `lane` the next unread lane in it
/// (`0..8`).
///
/// After any decoding or skipping method returns `Err`, the decoder's state is
/// unspecified; callers that need to retry or inspect partial progress must copy it
/// beforehand.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ByteRleDecoder {
    /// Byte position in the stream: the next run header in a repeated run, and in a
    /// bit-packed run the start of the current 8-symbol group.
    pos: u32,
    /// Symbols left in the current run.
    run_remaining: u32,
    /// The value of a repeated run.
    run_value: u8,
    /// Next unread lane (`0..8`) within the current 8-symbol bit-packed group at `pos`;
    /// always `0` outside a partial group.
    lane: u8,
    /// Bits per symbol (`2..=8`).
    bit_width: u8,
    /// Kind of the current run.
    kind: RunKind,
}

const _: () = assert!(size_of::<ByteRleDecoder>() == 12);

/// Compacts the 32 even-indexed bits (`0, 2, ..., 62`) of `x` (odd bits must be zero)
/// into a `u32`, preserving order (`bit i` of output = `bit 2 * i` of `x`).
#[inline(always)]
const fn compact_even_bits(mut x: u64) -> u32 {
    x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
    x = (x | (x >> 2)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x >> 4)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x >> 8)) & 0x0000_FFFF_0000_FFFF;
    x = (x | (x >> 16)) & 0x0000_0000_FFFF_FFFF;
    let bytes = x.to_le_bytes();
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Packs a bit-plane of [`ByteRun::BitPlanes2`], spread over even bits, into a mask of
/// up to 64 symbols: bit `i` of the result is symbol `i`'s bit.
#[inline(always)]
#[must_use]
pub(crate) const fn compact_plane(plane: [u64; 2]) -> u64 {
    compact_even_bits(plane[0]) as u64 | ((compact_even_bits(plane[1]) as u64) << 32)
}

/// Splits up to 64 LSB-first 2-bit symbols packed in `lo` then `hi` into their
/// `(bit0, bit1)` planes, left spread over even bits.
#[inline(always)]
const fn split_2bit_words(lo: u64, hi: u64) -> ([u64; 2], [u64; 2]) {
    const EVEN: u64 = 0x5555_5555_5555_5555;
    ([lo & EVEN, hi & EVEN], [(lo >> 1) & EVEN, (hi >> 1) & EVEN])
}

/// Position within a non-empty bit-packed run of [`ByteRleDecoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BitPackedRun {
    /// Next unread lane (`0..8`) within the current 8-symbol group.
    pub(crate) lane: u8,
    /// Symbols remaining in the current bit-packed run (`> 0`).
    pub(crate) remaining: u32,
}

impl ByteRleDecoder {
    /// A decoder at the start of a hybrid stream of `bit_width`-bit symbols.
    #[must_use]
    pub(crate) fn new(bit_width: u8) -> Self {
        debug_assert!((2..=8).contains(&bit_width));
        Self {
            bit_width,
            ..Self::default()
        }
    }

    /// Bits per symbol (`2..=8`).
    #[must_use]
    pub(crate) const fn bit_width(&self) -> u8 {
        self.bit_width
    }

    /// Position in the current bit-packed run, or `None` when not in a non-empty
    /// bit-packed run.
    #[inline]
    #[must_use]
    pub(crate) const fn bit_packed_run(&self) -> Option<BitPackedRun> {
        if matches!(self.kind, RunKind::BitPacked) && self.run_remaining > 0 {
            Some(BitPackedRun {
                lane: self.lane,
                remaining: self.run_remaining,
            })
        } else {
            None
        }
    }

    /// Reads run headers until a run with symbols left.
    #[inline]
    fn load_next_run(&mut self, input: &[u8]) -> Result<(), RleError> {
        debug_assert_eq!(self.run_remaining, 0);
        debug_assert_eq!(self.lane, 0);
        match next_non_empty_run::<u8>(input, &mut self.pos, self.bit_width)? {
            RunHeader::Repeated { value, count } => {
                self.kind = RunKind::Repeated;
                self.run_value = value;
                self.run_remaining = count;
            }
            RunHeader::BitPacked { count } => {
                self.kind = RunKind::BitPacked;
                self.run_remaining = count;
            }
        }
        Ok(())
    }

    /// If the current (or next non-empty) run is a repeated run, returns
    /// `Some((value, remaining))` without consuming any symbols.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if the run header is malformed or truncated.
    #[inline]
    pub(crate) fn peek_repeated_run(
        &mut self,
        input: &[u8],
    ) -> Result<Option<super::RepeatedRun<'_, u8>>, RleError> {
        if self.run_remaining == 0 {
            self.load_next_run(input)?;
        }
        Ok(match self.kind {
            RunKind::Repeated => Some(super::RepeatedRun::new(
                self.run_value,
                &mut self.run_remaining,
            )),
            RunKind::BitPacked => None,
        })
    }

    /// Emits `full_groups` whole 2-bit groups (`lane == 0`) as bit-planes, 64 symbols at
    /// a time, straight from the packed words without unpacking a byte per symbol.
    #[inline(always)]
    fn walk_full_groups_2bit(
        &mut self,
        input: &[u8],
        full_groups: u32,
        emit: &mut impl ByteRunSink,
    ) -> Result<(), RleError> {
        debug_assert_eq!(self.bit_width, 2);
        let packed_size = u64::from(full_groups) * 2;
        let packed = checked_span(input, self.pos, packed_size)?;
        let (blocks, rest) = packed.as_chunks::<16>();
        for block in blocks {
            let (lo, hi) = block.split_at(8);
            let lo = u64::from_le_bytes(lo.try_into().unwrap_or_default());
            let hi = u64::from_le_bytes(hi.try_into().unwrap_or_default());
            let (bit0, bit1) = split_2bit_words(lo, hi);
            emit.run(ByteRun::BitPlanes2 {
                bit0,
                bit1,
                count: 64,
            })?;
        }
        if !rest.is_empty() {
            // `rest` holds `1..=7` whole 2-byte groups (`8..=56` symbols). Short bit-packed
            // runs between repeated ones end here, so one group and one word are loaded
            // without a variable-length copy.
            let (lo, hi) = match rest {
                [b0, b1] => (u64::from(u16::from_le_bytes([*b0, *b1])), 0),
                _ if rest.len() <= 8 => {
                    let mut word = [0_u8; 8];
                    word[..rest.len()].copy_from_slice(rest);
                    (u64::from_le_bytes(word), 0)
                }
                _ => {
                    let (lo, hi_bytes) = rest.split_at(8);
                    let mut hi = [0_u8; 8];
                    hi[..hi_bytes.len()].copy_from_slice(hi_bytes);
                    let lo = u64::from_le_bytes(lo.try_into().unwrap_or_default());
                    (lo, u64::from_le_bytes(hi))
                }
            };
            let (bit0, bit1) = split_2bit_words(lo, hi);
            // The groups past the last whole 16-byte block, 8 symbols each.
            let count = (full_groups % 8) * 8;
            debug_assert_eq!(count as usize, rest.len() * 4);
            emit.run(ByteRun::BitPlanes2 { bit0, bit1, count })?;
        }
        advance_pos(&mut self.pos, packed_size)?;
        self.run_remaining -= full_groups * 8;
        Ok(())
    }

    /// Emits `full_groups` whole groups (`lane == 0`) unpacked a byte per symbol, up to 64
    /// symbols at a time.
    #[inline(always)]
    fn walk_full_groups(
        &mut self,
        input: &[u8],
        full_groups: u32,
        emit: &mut impl ByteRunSink,
    ) -> Result<(), RleError> {
        let bit_width = self.bit_width;
        if bit_width == 2 {
            return self.walk_full_groups_2bit(input, full_groups, emit);
        }
        let group_size = usize::from(bit_width);
        let packed_size = u64::from(full_groups) * u64::from(bit_width);
        let packed = checked_span(input, self.pos, packed_size)?;
        let mut symbols = [0_u8; 64];
        for block in packed.chunks(8 * group_size) {
            let count = block.len() / group_size * 8;
            unpack_groups_u8(block, &mut symbols[..count], bit_width);
            emit.run(ByteRun::Symbols(&symbols[..count]))?;
        }
        advance_pos(&mut self.pos, packed_size)?;
        self.run_remaining -= full_groups * 8;
        Ok(())
    }

    /// Emits up to `take` symbols from the current group, from its `lane`: the rest of a
    /// group begun before, or fewer than 8 of a new one, including a final group the
    /// stream cut short. Returns how many it emitted.
    #[inline]
    fn walk_partial_group(
        &mut self,
        input: &[u8],
        take: u32,
        emit: &mut impl ByteRunSink,
    ) -> Result<u32, RleError> {
        let bit_width = self.bit_width;
        let group_size = usize::from(bit_width);
        let lanes_left = 8 - self.lane;
        // A `take` past a `u8` takes the rest of the group.
        let step = u8::try_from(take).map_or(lanes_left, |take| take.min(lanes_left));
        let end_lane = self.lane + step;
        let lane_index = usize::from(self.lane);
        let end_lane_index = usize::from(end_lane);
        let needed = (end_lane_index * group_size).div_ceil(8);
        let _ = checked_span(input, self.pos, needed as u64)?;
        let available = &input[self.pos as usize..];
        let packed = &available[..available.len().min(group_size)];
        let group = unpack_group_padded::<u8>(packed, bit_width);
        emit.run(ByteRun::Symbols(&group[lane_index..end_lane_index]))?;
        if end_lane == 8 {
            advance_pos(&mut self.pos, u64::from(bit_width))?;
            self.lane = 0;
        } else {
            self.lane = end_lane;
        }
        self.run_remaining -= u32::from(step);
        Ok(u32::from(step))
    }

    /// Loads `take` (`1..=64`) 2-bit symbols from the current bit-packed run into the low
    /// `take * 2` bits of a `u128` (higher bits are zero) and advances `(pos, lane,
    /// run_remaining)`.
    #[inline(always)]
    fn take_bit_packed_2bit(&mut self, input: &[u8], take: u32) -> Result<u128, RleError> {
        debug_assert_eq!(self.bit_width, 2);
        debug_assert!(take > 0 && take <= 64);
        debug_assert!(take <= self.run_remaining);
        let start_lane = u32::from(self.lane);
        let end_lane = start_lane + take;
        let bit_offset = start_lane * 2;
        let total_bits = end_lane * 2;
        let needed_bytes = total_bits.div_ceil(8);
        let _ = checked_span(input, self.pos, u64::from(needed_bytes))?;
        let available = &input[self.pos as usize..];
        let raw = if let Some((&low_bytes, tail)) = available.split_first_chunk::<16>() {
            let low = u128::from_le_bytes(low_bytes) >> bit_offset;
            if total_bits <= 128 {
                low
            } else {
                // `total_bits > 128` with `take <= 64` implies `bit_offset` is in `2..=14`,
                // so `needed_bytes` is `17` or `18` and `tail` has at least 1 byte (2 when
                // `total_bits > 136`).
                let high = if tail.len() >= 2 {
                    u128::from(u16::from_le_bytes([tail[0], tail[1]]))
                } else {
                    u128::from(tail[0])
                };
                low | (high << (128 - bit_offset))
            }
        } else {
            // Near the end of `input`: `available.len() < 16`, so `needed_bytes < 16`.
            let byte_count = needed_bytes as usize;
            let mut buf = [0_u8; 16];
            buf[..byte_count].copy_from_slice(&available[..byte_count]);
            u128::from_le_bytes(buf) >> bit_offset
        };
        let groups_advanced = end_lane / 8;
        if groups_advanced > 0 {
            advance_pos(&mut self.pos, u64::from(groups_advanced) * 2)?;
        }
        self.lane = (end_lane % 8) as u8;
        self.run_remaining -= take;
        let mask = u128::MAX >> (128 - take * 2);
        Ok(raw & mask)
    }

    /// Decodes `max_count` (`<= 64`) 2-bit symbols across arbitrary repeated and
    /// bit-packed runs directly into compacted `(bit0, bit1)` bit-planes, returning
    /// `(bit0, bit1, written)`.
    ///
    /// Bits at and above `written` in both planes are zero.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if `input` is malformed or truncated, or if a repeated run
    /// holds a value above `3`.
    #[inline]
    pub(crate) fn decode_word_2bit(
        &mut self,
        input: &[u8],
        max_count: u32,
    ) -> Result<(u64, u64, u32), RleError> {
        const REPEAT_2BIT: u128 = u128::MAX / 3;
        debug_assert_eq!(self.bit_width, 2);
        debug_assert!(max_count <= 64);
        if max_count == 0 {
            return Ok((0, 0, 0));
        }
        let mut acc = 0_u128;
        let mut written = 0_u32;
        // Bounded: every iteration advances `written` by >= 1 up to `max_count <= 64`,
        // and `load_next_run` consumes >= 1 byte per run header.
        while written < max_count {
            if self.run_remaining == 0 {
                self.load_next_run(input)?;
            }
            let take = (max_count - written).min(self.run_remaining);
            let chunk = match self.kind {
                RunKind::Repeated => {
                    let value = self.run_value;
                    if value > 3 {
                        return Err(RleError::ValueOutOfRange {
                            value: u32::from(value),
                            max: 3,
                        });
                    }
                    self.run_remaining -= take;
                    if value == 0 {
                        0_u128
                    } else {
                        let mask = u128::MAX >> (128 - take * 2);
                        (REPEAT_2BIT * u128::from(value)) & mask
                    }
                }
                RunKind::BitPacked => self.take_bit_packed_2bit(input, take)?,
            };
            acc |= chunk << (written * 2);
            written += take;
        }
        let lo = acc as u64;
        let hi = (acc >> 64) as u64;
        let (plane0, plane1) = split_2bit_words(lo, hi);
        let (bit0, bit1) = if written <= 32 {
            (
                u64::from(compact_even_bits(plane0[0])),
                u64::from(compact_even_bits(plane1[0])),
            )
        } else {
            (compact_plane(plane0), compact_plane(plane1))
        };
        Ok((bit0, bit1, written))
    }

    /// Walks the next `count` symbols of `input` across runs, passing each stretch to
    /// `emit` in order; an error from `emit` stops the walk and is returned.
    ///
    /// Generic over `emit` so a caller's handling of each stretch is inlined into the
    /// walk: the decoder stays one loop, with what the symbols mean kept out of it.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if `input` is truncated or overflows a run header, or the
    /// first error `emit` returns.
    #[inline(always)]
    pub(crate) fn walk_runs(
        &mut self,
        input: &[u8],
        count: u32,
        emit: &mut impl ByteRunSink,
    ) -> Result<(), RleError> {
        let mut done = 0_u32;
        // Bounded: every iteration advances `done` by >= 1 up to `count`, and
        // `load_next_run` consumes >= 1 byte per run header.
        while done < count {
            if self.run_remaining == 0 {
                self.load_next_run(input)?;
            }
            let take = (count - done).min(self.run_remaining);
            match self.kind {
                RunKind::Repeated => {
                    emit.run(ByteRun::Repeated {
                        value: self.run_value,
                        count: take,
                    })?;
                    self.run_remaining -= take;
                    done += take;
                }
                RunKind::BitPacked if self.lane == 0 && take >= 8 => {
                    let full_groups = take / 8;
                    self.walk_full_groups(input, full_groups, emit)?;
                    done += full_groups * 8;
                }
                RunKind::BitPacked => {
                    done += self.walk_partial_group(input, take, emit)?;
                }
            }
        }
        Ok(())
    }

    /// Fast path for full 64-symbol group-aligned bit-packed blocks (`bit_width >= 3`):
    /// unpacks 8 groups directly into `dst` with fused SIMD bounds validation (`<= max_value`)
    /// and returns `Ok(true)`, avoiding intermediate stack staging.
    ///
    /// Returns `Ok(false)` without consuming input if the stream is not currently
    /// group-aligned inside a bit-packed run with at least 64 symbols remaining.
    #[inline]
    pub(crate) fn try_decode_full_block_bytes(
        &mut self,
        input: &[u8],
        dst: &mut [u8; 64],
        max_value: u8,
    ) -> Result<bool, RleError> {
        if !matches!(self.kind, RunKind::BitPacked) || self.lane != 0 || self.run_remaining < 64 {
            return Ok(false);
        }
        let bit_width = self.bit_width;
        let packed_size = 8 * u64::from(bit_width);
        let packed = checked_span(input, self.pos, packed_size)?;
        let bounded = (1_u16 << bit_width) <= u16::from(max_value) + 1;
        if bounded {
            unpack_groups_u8(packed, dst, bit_width);
        } else {
            unpack_groups_checked_u8(packed, dst, bit_width, u32::from(max_value) + 1).map_err(
                |value| RleError::ValueOutOfRange {
                    value,
                    max: u32::from(max_value),
                },
            )?;
        }
        advance_pos(&mut self.pos, packed_size)?;
        self.run_remaining -= 64;
        Ok(true)
    }

    /// Consumes `full_groups` whole 8-symbol groups (`lane == 0`) via fused SIMD
    /// `unpack_u8_ge_mask` / `unpack_u8_ge_mask_checked`, pushing mask bits into `dst` (when
    /// present) and returning the number of `1` bits.
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "borrows caller-hoisted stack words buffer to avoid per-run zeroing"
    )]
    fn walk_ge_full_groups(
        &mut self,
        input: &[u8],
        mut dst: Option<(&mut [u8], &mut BitCursor)>,
        full_groups: usize,
        threshold: u8,
        max_value: u8,
        bounded: bool,
        words: &mut [u64; 32],
    ) -> Result<u32, RleError> {
        let bit_width = self.bit_width;
        let group_size = usize::from(bit_width);
        let packed_size = (full_groups as u64) * u64::from(bit_width);
        let packed = checked_span(input, self.pos, packed_size)?;
        let max_groups_per_batch = words.len() * 8;
        let mut ones = 0_u32;
        let mut group_done = 0_usize;

        while group_done < full_groups {
            let batch_groups = (full_groups - group_done).min(max_groups_per_batch);
            let batch_words = batch_groups.div_ceil(8);
            let batch_src =
                &packed[group_done * group_size..(group_done + batch_groups) * group_size];
            if bounded {
                unpack_u8_ge_mask(
                    batch_src,
                    bit_width,
                    batch_groups,
                    threshold,
                    &mut words[..batch_words],
                );
            } else {
                unpack_u8_ge_mask_checked(
                    batch_src,
                    bit_width,
                    batch_groups,
                    threshold,
                    max_value,
                    &mut words[..batch_words],
                )
                .map_err(|value| RleError::ValueOutOfRange {
                    value: u32::from(value),
                    max: u32::from(max_value),
                })?;
            }
            let full_w = batch_groups / 8;
            for &word in &words[..full_w] {
                if let Some((buf, cursor)) = dst.as_mut() {
                    cursor.push_word(buf, word, 64);
                }
                ones += word.count_ones();
            }
            let rem_groups = batch_groups % 8;
            if rem_groups > 0 {
                let last_word = words[full_w];
                if let Some((buf, cursor)) = dst.as_mut() {
                    cursor.push_word(buf, last_word, (rem_groups * 8) as u32);
                }
                ones += last_word.count_ones();
            }
            group_done += batch_groups;
        }
        advance_pos(&mut self.pos, packed_size)?;
        self.run_remaining -= (full_groups * 8) as u32;
        Ok(ones)
    }

    /// Consumes up to `take` symbols from a partial 8-symbol bit-packed group, returning
    /// `(step_count, ones_count)`.
    #[inline]
    fn walk_ge_partial_group(
        &mut self,
        input: &[u8],
        dst: Option<(&mut [u8], &mut BitCursor)>,
        take: u32,
        threshold: u8,
        max_value: u8,
        bounded: bool,
    ) -> Result<(u32, u32), RleError> {
        let bit_width = self.bit_width;
        let group_size = usize::from(bit_width);
        let lanes_left = 8 - self.lane;
        let step = u8::try_from(take).map_or(lanes_left, |t| t.min(lanes_left));
        let end_lane = self.lane + step;
        let lane_index = usize::from(self.lane);
        let end_lane_index = usize::from(end_lane);
        let needed = (end_lane_index * group_size).div_ceil(8);
        let _ = checked_span(input, self.pos, needed as u64)?;
        let available = &input[self.pos as usize..];
        let packed = &available[..available.len().min(group_size)];
        let group = unpack_group_padded::<u8>(packed, bit_width);
        let slice = &group[lane_index..end_lane_index];
        if !bounded {
            let max_seen = slice.iter().copied().fold(0_u8, u8::max);
            if max_seen > max_value {
                return Err(RleError::ValueOutOfRange {
                    value: u32::from(max_seen),
                    max: u32::from(max_value),
                });
            }
        }
        let mut mask = 0_u64;
        for (bit, &v) in slice.iter().enumerate() {
            mask |= u64::from(v >= threshold) << bit;
        }
        let step_u32 = u32::from(step);
        if let Some((buf, cursor)) = dst {
            cursor.push_word(buf, mask, step_u32);
        }
        if end_lane == 8 {
            advance_pos(&mut self.pos, u64::from(bit_width))?;
            self.lane = 0;
        } else {
            self.lane = end_lane;
        }
        self.run_remaining -= step_u32;
        Ok((step_u32, mask.count_ones()))
    }

    /// Walks `count` symbols from `input`, validating every symbol is `<= max_value` and
    /// optionally writing `symbol >= threshold` bits into `dst`, returning the number of
    /// symbols `>= threshold`.
    ///
    /// Full 8-symbol bit-packed groups run through [`unpack_u8_ge_mask`] /
    /// [`unpack_u8_ge_mask_checked`] directly into `u64` words with zero intermediate
    /// `[u8; 64]` byte-buffer staging.
    #[inline(always)]
    fn walk_ge_bits(
        &mut self,
        input: &[u8],
        mut dst: Option<(&mut [u8], &mut BitCursor)>,
        count: u32,
        threshold: u8,
        max_value: u8,
    ) -> Result<u32, RleError> {
        let bounded = (1_u16 << self.bit_width) <= u16::from(max_value) + 1;
        let mut words = [0_u64; 32];
        let mut ones = 0_u32;
        let mut done = 0_u32;

        // Bounded: every iteration advances `done` by >= 1 up to `count`, and
        // `load_next_run` consumes >= 1 byte per run header.
        while done < count {
            if self.run_remaining == 0 {
                self.load_next_run(input)?;
            }
            let take = (count - done).min(self.run_remaining);
            match self.kind {
                RunKind::Repeated => {
                    let value = self.run_value;
                    if value > max_value {
                        return Err(RleError::ValueOutOfRange {
                            value: u32::from(value),
                            max: u32::from(max_value),
                        });
                    }
                    let bit = value >= threshold;
                    if let Some((buf, cursor)) = dst.as_mut() {
                        cursor.push_repeated(buf, bit, take);
                    }
                    if bit {
                        ones += take;
                    }
                    self.run_remaining -= take;
                    done += take;
                }
                RunKind::BitPacked if self.lane == 0 && take >= 8 => {
                    let full_groups = (take / 8) as usize;
                    let sub_dst = dst
                        .as_mut()
                        .map(|(buf, cursor)| (&mut **buf, &mut **cursor));
                    ones += self.walk_ge_full_groups(
                        input,
                        sub_dst,
                        full_groups,
                        threshold,
                        max_value,
                        bounded,
                        &mut words,
                    )?;
                    done += (full_groups * 8) as u32;
                }
                RunKind::BitPacked => {
                    let sub_dst = dst
                        .as_mut()
                        .map(|(buf, cursor)| (&mut **buf, &mut **cursor));
                    let (step, step_ones) = self.walk_ge_partial_group(
                        input, sub_dst, take, threshold, max_value, bounded,
                    )?;
                    ones += step_ones;
                    done += step;
                }
            }
        }
        Ok(ones)
    }

    /// Decodes `count` symbols from `input`, validating every symbol is `<= max_value` and
    /// writing `symbol >= threshold` bits into `dst` from `bit_offset`, returning the number
    /// of `1` bits written.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if `input` is truncated, overflows a run header, or holds a
    /// symbol above `max_value`.
    #[inline(never)]
    pub(crate) fn decode_ge_bits(
        &mut self,
        input: &[u8],
        dst: &mut [u8],
        bit_offset: usize,
        count: u32,
        threshold: u8,
        max_value: u8,
    ) -> Result<u32, RleError> {
        if count == 0 {
            return Ok(0);
        }
        assert!((bit_offset + count as usize).div_ceil(8) <= dst.len());
        let mut cursor = BitCursor::new(dst, bit_offset);
        let ones =
            self.walk_ge_bits(input, Some((dst, &mut cursor)), count, threshold, max_value)?;
        cursor.finish(dst);
        Ok(ones)
    }

    /// Passes over `count` symbols from `input`, validating every symbol is `<= max_value`
    /// and returning how many are `>= threshold`.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if `input` is truncated, overflows a run header, or holds a
    /// symbol above `max_value`.
    #[inline(never)]
    pub(crate) fn skip_ge_count(
        &mut self,
        input: &[u8],
        count: u32,
        threshold: u8,
        max_value: u8,
    ) -> Result<u32, RleError> {
        if count == 0 {
            return Ok(0);
        }
        self.walk_ge_bits(input, None, count, threshold, max_value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_even_bits_keeps_order() {
        for bit in 0_u32..32 {
            assert_eq!(compact_even_bits(1_u64 << (bit * 2)), 1_u32 << bit);
        }
        assert_eq!(compact_even_bits(0x5555_5555_5555_5555), u32::MAX);
        assert_eq!(compact_even_bits(0), 0);
    }

    #[test]
    fn byte_rle_tracks_lane_across_partial_reads() {
        assert_eq!(size_of::<ByteRleDecoder>(), 12);
        // Bit-packed run of 1 group (8 values) of 3-bit symbols [0,1,2,3,4,5,6,7],
        // followed by a repeated run of 4 copies of 5.
        let packed: u32 =
            (1 << 3) | (2 << 6) | (3 << 9) | (4 << 12) | (5 << 15) | (6 << 18) | (7 << 21);
        let packed_bytes = packed.to_le_bytes();
        let stream = [
            (1 << 1) | 1, // bit-packed: 1 group = 8 symbols
            packed_bytes[0],
            packed_bytes[1],
            packed_bytes[2],
            4 << 1, // repeated: 4 copies
            5,
        ];
        let mut decoder = ByteRleDecoder::new(3);
        let mut out = Vec::new();
        let mut collect = |run: ByteRun<'_>| -> Result<(), RleError> {
            match run {
                ByteRun::Repeated { value, count } => {
                    out.extend(std::iter::repeat_n(value, count as usize));
                }
                ByteRun::Symbols(s) => out.extend_from_slice(s),
                ByteRun::BitPlanes2 { .. } => unreachable!(),
            }
            Ok(())
        };

        assert_eq!(decoder.bit_packed_run(), None);
        decoder.walk_runs(&stream, 3, &mut collect).unwrap();
        assert_eq!(
            decoder.bit_packed_run(),
            Some(BitPackedRun {
                lane: 3,
                remaining: 5,
            })
        );
        decoder.walk_runs(&stream, 2, &mut collect).unwrap();
        assert_eq!(
            decoder.bit_packed_run(),
            Some(BitPackedRun {
                lane: 5,
                remaining: 3,
            })
        );
        decoder.walk_runs(&stream, 3, &mut collect).unwrap();
        assert_eq!(decoder.bit_packed_run(), None);
        decoder.walk_runs(&stream, 4, &mut collect).unwrap();
        assert_eq!(decoder.bit_packed_run(), None);
        assert_eq!(out, [0, 1, 2, 3, 4, 5, 6, 7, 5, 5, 5, 5]);

        // Long bit-packed run (10 groups = 80 symbols): tracks lane and remaining across
        // partial reads and returns `lane: 0` once group-aligned with symbols left.
        let mut long_stream = vec![(10 << 1) | 1];
        for _ in 0..10 {
            long_stream.extend_from_slice(&packed_bytes[..3]);
        }
        let mut long_decoder = ByteRleDecoder::new(3);
        let mut ignore = |_: ByteRun<'_>| Ok(());
        assert_eq!(long_decoder.bit_packed_run(), None);
        long_decoder
            .walk_runs(&long_stream, 3, &mut ignore)
            .unwrap();
        assert_eq!(
            long_decoder.bit_packed_run(),
            Some(BitPackedRun {
                lane: 3,
                remaining: 77,
            })
        );
        long_decoder
            .walk_runs(&long_stream, 2, &mut ignore)
            .unwrap();
        assert_eq!(
            long_decoder.bit_packed_run(),
            Some(BitPackedRun {
                lane: 5,
                remaining: 75,
            })
        );
        long_decoder
            .walk_runs(&long_stream, 3, &mut ignore)
            .unwrap();
        assert_eq!(
            long_decoder.bit_packed_run(),
            Some(BitPackedRun {
                lane: 0,
                remaining: 72,
            })
        );
    }

    #[test]
    fn decode_word_2bit_matches_walk_runs_across_mixed_runs() {
        fn pack_2bit_group(symbols: [u8; 8]) -> [u8; 2] {
            let mut word = 0_u16;
            for (index, symbol) in symbols.into_iter().enumerate() {
                word |= u16::from(symbol & 0b11) << (index * 2);
            }
            word.to_le_bytes()
        }

        // Build a mixed stream: repeated runs of 0..=3, short 1-group bit-packed run,
        // long 10-group (80-symbol) bit-packed run, another repeated run, and a 2-group
        // bit-packed tail.
        let mut stream = Vec::new();
        // Repeated 3 x 5
        stream.extend_from_slice(&[5 << 1, 3]);
        // Bit-packed 1 group (8 symbols)
        stream.push((1 << 1) | 1);
        stream.extend_from_slice(&pack_2bit_group([0, 1, 2, 3, 3, 2, 1, 0]));
        // Repeated 0 x 3, Repeated 1 x 7, Repeated 2 x 4
        stream.extend_from_slice(&[3 << 1, 0, 7 << 1, 1, 4 << 1, 2]);
        // Bit-packed 10 groups (80 symbols)
        stream.push((10 << 1) | 1);
        for group in 0_u8..10 {
            let syms = std::array::from_fn(|i| (group.wrapping_add(i as u8)) & 0b11);
            stream.extend_from_slice(&pack_2bit_group(syms));
        }
        // Repeated 2 x 40
        stream.extend_from_slice(&[40 << 1, 2]);
        // Bit-packed 2 groups (16 symbols) at the end of `stream` (< 16 bytes tail)
        stream.push((2 << 1) | 1);
        stream.extend_from_slice(&pack_2bit_group([1, 3, 0, 2, 2, 0, 3, 1]));
        stream.extend_from_slice(&pack_2bit_group([3, 3, 1, 0, 2, 1, 0, 3]));
        // Total symbols: 5 + 8 + 3 + 7 + 4 + 80 + 40 + 16 = 163.

        // Reference via `walk_runs`.
        let mut ref_decoder = ByteRleDecoder::new(2);
        let mut expected = Vec::new();
        ref_decoder
            .walk_runs(&stream, 163, &mut |run: ByteRun<'_>| {
                match run {
                    ByteRun::Repeated { value, count } => {
                        expected.extend(std::iter::repeat_n(value, count as usize));
                    }
                    ByteRun::BitPlanes2 { bit0, bit1, count } => {
                        let b0 = compact_plane(bit0);
                        let b1 = compact_plane(bit1);
                        for i in 0..count {
                            let sym = (((b0 >> i) & 1) | (((b1 >> i) & 1) << 1)) as u8;
                            expected.push(sym);
                        }
                    }
                    ByteRun::Symbols(s) => expected.extend_from_slice(s),
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(expected.len(), 163);

        // Chunk sizes chosen to exercise 0, <=32, >32, mid-group starts, `lane > 0` with
        // `take == 64` (crossing 128 bits), and short EOF tail.
        let chunks = [0_u32, 3, 7, 19, 64, 32, 25, 13];
        assert_eq!(chunks.iter().sum::<u32>(), 163);

        let mut fast_decoder = ByteRleDecoder::new(2);
        let mut actual = Vec::new();
        for chunk_len in chunks {
            let (bit0, bit1, written) = fast_decoder.decode_word_2bit(&stream, chunk_len).unwrap();
            assert_eq!(written, chunk_len);
            if written < 64 {
                assert_eq!(bit0 >> written, 0);
                assert_eq!(bit1 >> written, 0);
            }
            for i in 0..written {
                let sym = (((bit0 >> i) & 1) | (((bit1 >> i) & 1) << 1)) as u8;
                actual.push(sym);
            }
        }
        assert_eq!(actual, expected);
        assert_eq!(fast_decoder.bit_packed_run(), None);
    }

    #[test]
    fn decode_word_2bit_rejects_out_of_range_and_truncated_input() {
        // Repeated value 4 is out of range for 2-bit symbols.
        let bad_repeated = [4 << 1, 4];
        let mut decoder = ByteRleDecoder::new(2);
        assert_eq!(
            decoder.decode_word_2bit(&bad_repeated, 4),
            Err(RleError::ValueOutOfRange { value: 4, max: 3 })
        );

        // Truncated bit-packed run: header says 1 group (2 bytes), only 1 byte present,
        // asking for 5 symbols requires 2 bytes.
        let truncated_bp = [(1 << 1) | 1, 0xAA];
        let mut trunc_dec = ByteRleDecoder::new(2);
        assert_eq!(
            trunc_dec.decode_word_2bit(&truncated_bp, 5),
            Err(RleError::UnexpectedEof)
        );

        // Asking for only 4 symbols from that 1-byte tail succeeds (Parquet allows a
        // truncated final group at the exact needed byte boundary).
        let mut partial_dec = ByteRleDecoder::new(2);
        let (bit0, bit1, written) = partial_dec.decode_word_2bit(&truncated_bp, 4).unwrap();
        assert_eq!(written, 4);
        assert_eq!(bit0, 0);
        assert_eq!(bit1, 0b1111);

        // Truncated repeated run (missing value byte).
        let truncated_rep = [4 << 1];
        let mut rep_dec = ByteRleDecoder::new(2);
        assert_eq!(
            rep_dec.decode_word_2bit(&truncated_rep, 2),
            Err(RleError::UnexpectedEof)
        );
    }

    #[test]
    fn decode_ge_bits_and_skip_ge_count_match_walk_runs_across_widths() {
        use crate::encoding::rle::tests::{GeneralTestRun, serialize_general_runs};

        for bit_width in 2_u8..=8 {
            let max_possible = ((1_u16 << bit_width) - 1) as u8;
            let max_value = max_possible.saturating_sub(1).max(2);
            let vals_a: Vec<u32> = (0_u32..160)
                .map(|i| (i * 7 + 3) % (u32::from(max_value) + 1))
                .collect();
            let vals_b: Vec<u32> = (0_u32..24)
                .map(|i| (i * 5 + 1) % (u32::from(max_value) + 1))
                .collect();
            let (stream, all_values) = serialize_general_runs(
                &[
                    GeneralTestRun::Repeated {
                        value: u32::from(max_value),
                        count: 11,
                    },
                    GeneralTestRun::BitPacked { values: vals_a },
                    GeneralTestRun::Repeated { value: 0, count: 9 },
                    GeneralTestRun::BitPacked { values: vals_b },
                ],
                bit_width,
            );
            let levels: Vec<u8> = all_values.iter().map(|&v| v as u8).collect();
            let total = levels.len();

            for threshold in [0_u8, 1, max_value / 2, max_value] {
                for bit_offset in [0_usize, 3, 7] {
                    let mut dst = vec![0xA5_u8; (bit_offset + total).div_ceil(8)];
                    let mut dec = ByteRleDecoder::new(bit_width);
                    let mut skip_dec = ByteRleDecoder::new(bit_width);
                    let steps = [5_usize, 71, 3, 64, 17, total];
                    let mut done = 0_usize;
                    let mut total_ones = 0_u32;
                    for step in steps {
                        if done >= total {
                            break;
                        }
                        let take = (total - done).min(step);
                        let take_u32 = u32::try_from(take).unwrap();
                        let ones = dec
                            .decode_ge_bits(
                                &stream,
                                &mut dst,
                                bit_offset + done,
                                take_u32,
                                threshold,
                                max_value,
                            )
                            .unwrap();
                        let skipped = skip_dec
                            .skip_ge_count(&stream, take_u32, threshold, max_value)
                            .unwrap();
                        assert_eq!(ones, skipped);
                        total_ones += ones;
                        done += take;
                    }
                    let expected_ones: u32 =
                        levels.iter().map(|&v| u32::from(v >= threshold)).sum();
                    assert_eq!(
                        total_ones, expected_ones,
                        "bw={bit_width} thresh={threshold} off={bit_offset}"
                    );
                    for (i, &lvl) in levels.iter().enumerate() {
                        let bit_pos = bit_offset + i;
                        let got = (dst[bit_pos >> 3] >> (bit_pos & 7)) & 1 != 0;
                        assert_eq!(
                            got,
                            lvl >= threshold,
                            "bw={bit_width} thresh={threshold} off={bit_offset} i={i}"
                        );
                    }
                }
            }

            // Out-of-range check in bit-packed run for `decode_ge_bits` and `try_decode_full_block_bytes`.
            if max_value < max_possible {
                let mut bad_vals = vec![0_u32; 72];
                bad_vals[65] = u32::from(max_possible);
                let (bad_stream, _) = serialize_general_runs(
                    &[GeneralTestRun::BitPacked { values: bad_vals }],
                    bit_width,
                );
                let mut dst = [0_u8; 9];
                let mut dec = ByteRleDecoder::new(bit_width);
                assert_eq!(
                    dec.decode_ge_bits(&bad_stream, &mut dst, 0, 72, max_value, max_value),
                    Err(RleError::ValueOutOfRange {
                        value: u32::from(max_possible),
                        max: u32::from(max_value),
                    })
                );
            }
        }
    }
}
