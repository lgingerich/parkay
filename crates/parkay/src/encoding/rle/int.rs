//! The general `0..=32`-bit front end: dictionary indices (`RLE_DICTIONARY` /
//! `PLAIN_DICTIONARY`).

use fearless_simd::{mask8x16, prelude::*, u8x16, u16x8, u32x4, u64x2};

use super::core::{RunHeader, RunKind, advance_pos, checked_span, next_non_empty_run};
use crate::errors::RleError;
use crate::primitives::{
    BitsMut, PackedU32Sink, PackedU32SinkFactory, and_bits_word, any_bit_set, drive_packed_u32,
    fill_bits_preserving, unpack_group_padded, unpack_groups_checked_u32, unpack_groups_u32,
};

/// One decoded chunk yielded by [`IntRleDecoder::decode_next_run`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RleChunk {
    /// `count` identical copies of `value` (already validated `< max_exclusive`).
    Repeated {
        /// The repeated value.
        value: u32,
        /// Number of repetitions (`>= 1`).
        count: u32,
    },
    /// `count` validated values written into the caller's scratch buffer (`buf[..count]`).
    Values {
        /// Number of values written (`>= 1`).
        count: u32,
    },
}

/// One raw chunk yielded by [`IntRleDecoder::next_raw_chunk`], allowing callers to fuse
/// bit-unpacking, bounds validation, and emission without staging through `[u32; 512]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RleRawChunk<'a> {
    /// `count` identical copies of `value` (already validated `< max_exclusive`).
    Repeated {
        /// The repeated value.
        value: u32,
        /// Number of repetitions (`>= 1`).
        count: u32,
    },
    /// `len` (`1..=7`) already-unpacked values in `values[..len]` (already validated
    /// `< max_exclusive`).
    Buffered {
        /// Values in the low `len` lanes.
        values: [u32; 8],
        /// Number of valid lanes (`1..=7`).
        len: u8,
    },
    /// `group_count * 8` tightly bit-packed values (`group_count >= 1`, `bit_width` bits
    /// each, `bytes.len() == group_count as usize * usize::from(bit_width)`).
    /// `bounded` is `true` iff every `bit_width`-bit value is guaranteed `< max_exclusive`.
    PackedGroups {
        /// Raw packed bytes of `group_count` full 8-value groups.
        bytes: &'a [u8],
        /// Bits per value (`1..=32`).
        bit_width: u8,
        /// Number of full 8-value groups (`>= 1`).
        group_count: u32,
        /// Whether every possible `bit_width`-bit value is `< max_exclusive`.
        bounded: bool,
    },
}

/// Stateful, borrow-free RLE/bit-packed hybrid decoder for bit widths `0..=32`.
///
/// Keeps only positions, the current run, and at most one partial 8-value bit-packed
/// group (48 bytes, `Copy`), so callers store it directly and rewind with a copy when a
/// variable-width output buffer fills mid-page.
///
/// `buffered_count` counts the partial group's unread values. They are always the last
/// `buffered_count` lanes of `group_buf`: a group cut short by the end of the stream is
/// unpacked into the high lanes, so its first value is not at lane 0.
///
/// After any decoding or skipping method returns `Err`, the decoder's state is
/// unspecified; callers that need to retry or inspect partial progress must copy it
/// beforehand.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct IntRleDecoder {
    /// Byte position in the stream: the next run header in a repeated run, and in a
    /// bit-packed run the start of the next unread group.
    pos: u32,
    /// Values left in the current run.
    run_remaining: u32,
    /// The value of a repeated run.
    run_value: u32,
    /// Unread values (`0..8`) buffered in the high lanes of `group_buf`.
    buffered_count: u8,
    /// Bits per value (`0..=32`).
    bit_width: u8,
    /// Kind of the current run.
    kind: RunKind,
    /// Values of the most recently unpacked partial group.
    group_buf: [u32; 8],
}

const _: () = assert!(size_of::<IntRleDecoder>() == 48);

impl IntRleDecoder {
    /// A decoder at the start of a hybrid stream with `bit_width` bits per value
    /// (`0..=32`).
    ///
    /// # Errors
    ///
    /// Returns [`RleError::InvalidBitWidth`] if `bit_width > 32`.
    pub(crate) fn new(bit_width: u8) -> Result<Self, RleError> {
        if bit_width > 32 {
            return Err(RleError::InvalidBitWidth { bit_width });
        }
        Ok(Self {
            bit_width,
            ..Self::default()
        })
    }

    /// Reads run headers until a run with values left.
    #[inline]
    fn load_next_run(&mut self, input: &[u8]) -> Result<(), RleError> {
        debug_assert_eq!(self.run_remaining, 0);
        debug_assert_eq!(self.buffered_count, 0);
        match next_non_empty_run::<u32>(input, &mut self.pos, self.bit_width)? {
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

    /// Returns `true` when every `bit_width`-bit unsigned integer is strictly less than
    /// `max_exclusive`, proving all unpacked bit-packed values in range with zero
    /// per-value checks.
    #[must_use]
    const fn values_bounded_by_bit_width(&self, max_exclusive: u32) -> bool {
        self.bit_width < 32 && (1_u64 << self.bit_width) <= (max_exclusive as u64)
    }

    /// The buffered values of the current partial group still to be read.
    fn buffered(&self) -> &[u32] {
        &self.group_buf[8 - usize::from(self.buffered_count)..]
    }

    /// The bytes at `pos` of the bit-packed groups holding the next `value_count`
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
        let _ = checked_span(input, self.pos, needed_size)?;
        let available = &input[self.pos as usize..];
        let size = group_size.min(available.len() as u64);
        let Ok(size_u32) = u32::try_from(size) else {
            return Err(RleError::HeaderOverflow);
        };
        Ok((&available[..size_u32 as usize], size_u32))
    }

    /// Unpacks the bit-packed group in `packed` into the high lanes of `group_buf`,
    /// marking `consumed` of its values as already taken, and returns the consumed
    /// values.
    ///
    /// `packed` is shorter than `bit_width` bytes only for a truncated final group (see
    /// [`bit_packed_bytes`](Self::bit_packed_bytes)). Then it is zero-padded to unpack, and
    /// only the values its bytes fully hold are kept, so asking for more is an error
    /// rather than a padding zero.
    fn unpack_tail_group(&mut self, packed: &[u8], consumed: u8) -> &[u32] {
        let group_size = usize::from(self.bit_width);
        if packed.len() == group_size {
            unpack_groups_u32(packed, &mut self.group_buf, self.bit_width);
            self.buffered_count = 8 - consumed;
            return &self.group_buf[..usize::from(consumed)];
        }
        debug_assert!(packed.len() < group_size);
        let group: [u32; 8] = unpack_group_padded(packed, self.bit_width);
        // `packed.len() < group_size` makes this less than 8. Runs once, for a truncated
        // final group.
        let Ok(group_len) = u8::try_from(packed.len() * 8 / group_size) else {
            unreachable!("a group shorter than its bit width holds fewer than 8 values")
        };
        debug_assert!(consumed <= group_len);
        let group_len_index = usize::from(group_len);
        let start = 8 - group_len_index;
        self.group_buf[start..].copy_from_slice(&group[..group_len_index]);
        self.buffered_count = group_len - consumed;
        &self.group_buf[start..start + usize::from(consumed)]
    }

    /// Advances the current bit-packed run by `take` values (`<= run_remaining`),
    /// unpacking into `dst` when `Some` (fusing `< max_exclusive` bounds validation when
    /// `max_exclusive` is `Some`) and buffering any unread tail values of the final
    /// partial 8-value group in `group_buf`.
    fn step_bit_packed(
        &mut self,
        input: &[u8],
        take: u32,
        dst: Option<&mut [u32]>,
        max_exclusive: Option<u32>,
    ) -> Result<(), RleError> {
        let full_groups = take / 8;
        let tail = (take % 8) as u8;
        let total_groups = full_groups + u32::from(tail > 0);
        let (packed, byte_len) = self.bit_packed_bytes(input, take)?;
        let full_values = full_groups as usize * 8;
        let full_bytes = full_groups as usize * usize::from(self.bit_width);
        if let Some(buf) = dst {
            if full_groups > 0 {
                if let Some(limit) = max_exclusive {
                    unpack_groups_checked_u32(
                        &packed[..full_bytes],
                        &mut buf[..full_values],
                        self.bit_width,
                        limit,
                    )
                    .map_err(|value| RleError::ValueOutOfRange {
                        value,
                        max: limit.saturating_sub(1),
                    })?;
                } else {
                    unpack_groups_u32(
                        &packed[..full_bytes],
                        &mut buf[..full_values],
                        self.bit_width,
                    );
                }
            }
            if tail > 0 {
                let consumed = self.unpack_tail_group(&packed[full_bytes..], tail);
                let tail_dst = &mut buf[full_values..full_values + usize::from(tail)];
                tail_dst.copy_from_slice(consumed);
                if let Some(limit) = max_exclusive {
                    validate_indices(tail_dst, limit)?;
                }
            }
        } else if tail > 0 {
            self.unpack_tail_group(&packed[full_bytes..], tail);
        }
        advance_pos(&mut self.pos, u64::from(byte_len))?;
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
        max_count: u32,
        max_exclusive: u32,
    ) -> Result<RleChunk, RleError> {
        debug_assert!(max_count > 0);
        debug_assert_ne!(buf.len(), 0);
        // The most values `buf` takes this call: a `buf` longer than `u32::MAX` holds
        // every one of the `max_count`.
        let unpack_count_max = u32::try_from(buf.len()).map_or(max_count, |len| len.min(max_count));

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
        let buffered = self.buffered();
        if !buffered.is_empty() {
            // At most `buffered_count`, a partial group's buffered values (fewer than 8);
            // a count past a `u8` takes all of them.
            let take = u8::try_from(unpack_count_max)
                .map_or(self.buffered_count, |count| count.min(self.buffered_count));
            let take_index = usize::from(take);
            buf[..take_index].copy_from_slice(&buffered[..take_index]);
            if !self.values_bounded_by_bit_width(max_exclusive) {
                validate_indices(&buf[..take_index], max_exclusive)?;
            }
            self.buffered_count -= take;
            return Ok(RleChunk::Values {
                count: u32::from(take),
            });
        }

        if self.run_remaining == 0 {
            self.load_next_run(input)?;
        }

        match self.kind {
            RunKind::Repeated => {
                if self.run_value >= max_exclusive {
                    return Err(RleError::ValueOutOfRange {
                        value: self.run_value,
                        max: max_exclusive.saturating_sub(1),
                    });
                }
                let take = max_count.min(self.run_remaining);
                self.run_remaining -= take;
                Ok(RleChunk::Repeated {
                    value: self.run_value,
                    count: take,
                })
            }
            RunKind::BitPacked => {
                let take = unpack_count_max.min(self.run_remaining);
                let take_index = take as usize;
                let limit =
                    (!self.values_bounded_by_bit_width(max_exclusive)).then_some(max_exclusive);
                self.step_bit_packed(input, take, Some(&mut buf[..take_index]), limit)?;
                Ok(RleChunk::Values { count: take })
            }
        }
    }

    /// Drains up to `max_count` leftover values from `group_buf` into a stack `[u32; 8]`.
    #[inline]
    fn drain_buffered_raw(
        &mut self,
        max_count: u32,
        max_exclusive: u32,
    ) -> Result<RleRawChunk<'static>, RleError> {
        let take = u8::try_from(max_count)
            .map_or(self.buffered_count, |count| count.min(self.buffered_count));
        let take_usize = usize::from(take);
        let start = 8 - usize::from(self.buffered_count);
        let mut values = [0_u32; 8];
        for (dst_slot, &src_val) in values
            .iter_mut()
            .zip(&self.group_buf[start..start + take_usize])
        {
            *dst_slot = src_val;
        }
        if !self.values_bounded_by_bit_width(max_exclusive) {
            validate_indices(&values[..take_usize], max_exclusive)?;
        }
        self.buffered_count -= take;
        Ok(RleRawChunk::Buffered { values, len: take })
    }

    /// Decodes the next raw chunk of up to `max_count` values (`max_count > 0`) from
    /// `input`, returning packed 8-value groups as a borrowed slice when full groups are
    /// available so callers can fuse unpacking, validation, and emission without staging
    /// through an intermediate `[u32; 512]` buffer.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if `input` is truncated, overflows a run header, or holds a
    /// repeated/buffered value `>= max_exclusive`. For [`RleRawChunk::PackedGroups`] with
    /// `bounded == false`, the caller must validate every unpacked value `< max_exclusive`.
    pub(crate) fn next_raw_chunk<'a>(
        &mut self,
        input: &'a [u8],
        max_count: u32,
        max_exclusive: u32,
    ) -> Result<RleRawChunk<'a>, RleError> {
        debug_assert!(max_count > 0);
        if self.bit_width == 0 && input.is_empty() {
            if max_exclusive == 0 {
                return Err(RleError::ValueOutOfRange { value: 0, max: 0 });
            }
            return Ok(RleRawChunk::Repeated {
                value: 0,
                count: max_count,
            });
        }

        if self.buffered_count > 0 {
            return self.drain_buffered_raw(max_count, max_exclusive);
        }

        if self.run_remaining == 0 {
            self.load_next_run(input)?;
        }

        match self.kind {
            RunKind::Repeated => {
                if self.run_value >= max_exclusive {
                    return Err(RleError::ValueOutOfRange {
                        value: self.run_value,
                        max: max_exclusive.saturating_sub(1),
                    });
                }
                let take = max_count.min(self.run_remaining);
                self.run_remaining -= take;
                Ok(RleRawChunk::Repeated {
                    value: self.run_value,
                    count: take,
                })
            }
            RunKind::BitPacked => {
                let take = max_count.min(self.run_remaining);
                if self.bit_width == 0 {
                    if max_exclusive == 0 {
                        return Err(RleError::ValueOutOfRange { value: 0, max: 0 });
                    }
                    let total_groups = take.div_ceil(8);
                    let tail = (take % 8) as u8;
                    if tail > 0 {
                        self.group_buf = [0; 8];
                        self.buffered_count = 8 - tail;
                    }
                    self.run_remaining -= total_groups * 8;
                    return Ok(RleRawChunk::Repeated {
                        value: 0,
                        count: take,
                    });
                }
                let full_groups = take / 8;
                let bw = usize::from(self.bit_width);
                if full_groups > 0 {
                    let available_bytes = input.len().saturating_sub(self.pos as usize);
                    let avail_groups = (available_bytes / bw).min(full_groups as usize) as u32;
                    if avail_groups > 0 {
                        let byte_len = avail_groups * u32::from(self.bit_width);
                        let start = self.pos as usize;
                        let bytes = &input[start..start + byte_len as usize];
                        advance_pos(&mut self.pos, u64::from(byte_len))?;
                        self.run_remaining -= avail_groups * 8;
                        return Ok(RleRawChunk::PackedGroups {
                            bytes,
                            bit_width: self.bit_width,
                            group_count: avail_groups,
                            bounded: self.values_bounded_by_bit_width(max_exclusive),
                        });
                    }
                }
                // Tail of 1..=7 values, or a truncated final group shorter than `bit_width`
                // bytes (whose remaining bits still cover `take <= 7` or `take == 8`?).
                // Note: if `take >= 8` and `available_bytes < bw`, then `bit_packed_bytes`
                // will return `UnexpectedEof` because `needed_size == bw > available_bytes`.
                let (packed, byte_len) = self.bit_packed_bytes(input, take)?;
                let take_u8 = u8::try_from(take).unwrap_or(8);
                let mut values = [0_u32; 8];
                let consumed = self.unpack_tail_group(packed, take_u8);
                for (dst_slot, &src_val) in values.iter_mut().zip(consumed) {
                    *dst_slot = src_val;
                }
                advance_pos(&mut self.pos, u64::from(byte_len))?;
                self.run_remaining -= 8;
                if !self.values_bounded_by_bit_width(max_exclusive) {
                    validate_indices(&values[..usize::from(take_u8)], max_exclusive)?;
                }
                Ok(RleRawChunk::Buffered {
                    values,
                    len: take_u8,
                })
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
            let buffered = self.buffered_count;
            if buffered > 0 {
                // A `remaining` past a `u8` takes every buffered value.
                let take = u8::try_from(remaining).map_or(buffered, |left| left.min(buffered));
                self.buffered_count -= take;
                remaining -= u32::from(take);
                continue;
            }
            if self.run_remaining == 0 {
                self.load_next_run(input)?;
            }
            let take = remaining.min(self.run_remaining);
            match self.kind {
                RunKind::Repeated => {
                    self.run_remaining -= take;
                }
                RunKind::BitPacked => {
                    self.step_bit_packed(input, take, None, None)?;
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

/// Applies a 64-lane match-word producer across every full 64-value chunk, combining
/// directly into `u64` words with bitwise AND on the common byte-aligned path (zero
/// per-chunk bounds checks) and falling back to [`and_bits_word`] for unaligned bit offsets.
#[inline(always)]
fn apply_chunk_words(
    chunks: &[[u32; 64]],
    sel_bytes: &mut [u8],
    bit_offset: usize,
    mut eval_chunk: impl FnMut(&[u32; 64]) -> u64,
) {
    if bit_offset.is_multiple_of(8) {
        let byte_start = bit_offset >> 3;
        if let Some(byte_end) = chunks
            .len()
            .checked_mul(8)
            .and_then(|byte_len| byte_start.checked_add(byte_len))
            && let Some(dst_bytes) = sel_bytes.get_mut(byte_start..byte_end)
        {
            let (dst_words, _) = dst_bytes.as_chunks_mut::<8>();
            for (chunk, dst_word) in chunks.iter().zip(dst_words.iter_mut()) {
                let word = eval_chunk(chunk);
                *dst_word = (u64::from_le_bytes(*dst_word) & word).to_le_bytes();
            }
            return;
        }
    }
    let mut offset = 0_usize;
    for chunk in chunks {
        let word = eval_chunk(chunk);
        and_bits_word(sel_bytes, bit_offset + offset, word, 64);
        offset += 64;
    }
}

/// Strategy for evaluating decoded dictionary indices on repeated runs, `< 64`-value
/// tails, and full 64-value blocks while sharing one outer RLE decode/skip loop.
trait IndexMatcher {
    fn matches(&self, index: u32) -> bool;

    #[inline]
    fn eval_chunks(&self, chunks: &[[u32; 64]], sel_bytes: &mut [u8], bit_offset: usize) {
        apply_chunk_words(chunks, sel_bytes, bit_offset, |chunk| {
            let mut word = 0_u64;
            for (bit, &idx) in chunk.iter().enumerate() {
                word |= u64::from(self.matches(idx)) << bit;
            }
            word
        });
    }

    /// Optional register-fused evaluation directly over full bit-packed 8-value groups,
    /// returning `Some` when handled or `None` to fall back to staged decoding into `buf`.
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "internal RLE matcher hook forwarding packed slice, width, group count, bounds, and selection"
    )]
    fn eval_packed_groups(
        &self,
        _src: &[u8],
        _bit_width: u8,
        _group_count: usize,
        _max_exclusive: u32,
        _bounded: bool,
        _sel_bytes: &mut [u8],
        _sel_bit_offset: usize,
    ) -> Option<Result<(), u32>> {
        None
    }
}

// ---------------------------------------------------------------------------------------
// Layer 2 SIMD RLE dictionary predicate sinks over Layer 1 `drive_packed_u32`

/// Runs a byte-aligned mask-AND evaluator directly on `sel_bytes` when `sel_bit_offset`
/// is byte-aligned, or through a 64-byte stack scratch buffer + [`and_bits_word`] when
/// unaligned. Returns the observed maximum unpacked value across all groups.
#[inline]
fn run_aligned_mask_eval(
    src: &[u8],
    bit_width: u8,
    group_count: usize,
    sel_bytes: &mut [u8],
    sel_bit_offset: usize,
    mut run: impl FnMut(&[u8], &mut [u8]) -> u32,
) -> u32 {
    if sel_bit_offset.is_multiple_of(8) {
        let byte_start = sel_bit_offset >> 3;
        return run(src, &mut sel_bytes[byte_start..byte_start + group_count]);
    }
    let width = usize::from(bit_width);
    let mut scratch = [0xFF_u8; 64];
    let mut done = 0_usize;
    let mut observed_max = 0_u32;
    while done < group_count {
        let batch = (group_count - done).min(scratch.len());
        scratch[..batch].fill(0xFF);
        let batch_max = run(&src[done * width..], &mut scratch[..batch]);
        observed_max = observed_max.max(batch_max);
        let (words, tail) = scratch[..batch].as_chunks::<8>();
        let base_bit = sel_bit_offset + done * 8;
        for (i, w) in words.iter().enumerate() {
            and_bits_word(sel_bytes, base_bit + i * 64, u64::from_le_bytes(*w), 64);
        }
        if !tail.is_empty() {
            let mut last = [0_u8; 8];
            last[..tail.len()].copy_from_slice(tail);
            and_bits_word(
                sel_bytes,
                base_bit + words.len() * 64,
                u64::from_le_bytes(last),
                (tail.len() * 8) as u32,
            );
        }
        done += batch;
    }
    observed_max
}

#[inline(always)]
fn and_pair_slot(dst: &mut [u8; 2], bits: u16) {
    *dst = (u16::from_le_bytes(*dst) & bits).to_le_bytes();
}

#[cold]
#[inline(never)]
fn find_first_ge_packed_u32(
    src: &[u8],
    bit_width: u8,
    group_count: usize,
    max_exclusive: u32,
) -> u32 {
    let width = usize::from(bit_width);
    let mut tmp = [0_u32; 8];
    for group in src[..group_count * width].chunks_exact(width) {
        unpack_groups_u32(group, &mut tmp, bit_width);
        for v in tmp {
            if v >= max_exclusive {
                return v;
            }
        }
    }
    unreachable!("observed max >= max_exclusive guarantees an offending lane")
}

#[cold]
#[inline(never)]
fn validate_packed_u32_range(
    src: &[u8],
    bit_width: u8,
    group_count: usize,
    max_exclusive: u32,
) -> Result<(), u32> {
    let width = usize::from(bit_width);
    let mut tmp = [0_u32; 64];
    let mut done = 0_usize;
    while done < group_count {
        let batch = (group_count - done).min(8);
        unpack_groups_checked_u32(
            &src[done * width..(done + batch) * width],
            &mut tmp[..batch * 8],
            bit_width,
            max_exclusive,
        )?;
        done += batch;
    }
    Ok(())
}

struct EqMaskFactory<const CHECKED: bool> {
    target: u32,
    observed_max: u32,
}

struct EqMaskSink<S: Simd, const CHECKED: bool> {
    bytes: u8x16<S>,
    halves: u16x8<S>,
    words: u32x4<S>,
    max_u8: u8x16<S>,
    max_u16: u16x8<S>,
    max_lo: u32x4<S>,
    max_hi: u32x4<S>,
}

impl<S: Simd, const CHECKED: bool> PackedU32Sink<S> for EqMaskSink<S, CHECKED> {
    type Group = u8;
    type State = u32;

    #[inline(always)]
    fn emit_u8x16(&mut self, _simd: S, dst: &mut [u8; 2], v: u8x16<S>) {
        if CHECKED {
            self.max_u8 = self.max_u8.max(v);
        }
        and_pair_slot(dst, v.simd_eq(self.bytes).to_bitmask() as u16);
    }

    #[inline(always)]
    fn emit_u16x8(&mut self, _simd: S, dst: &mut u8, v: u16x8<S>) {
        if CHECKED {
            self.max_u16 = self.max_u16.max(v);
        }
        *dst &= v.simd_eq(self.halves).to_bitmask() as u8;
    }

    #[inline(always)]
    fn emit_u32x4_pair(&mut self, _simd: S, dst: &mut u8, lo: u32x4<S>, hi: u32x4<S>) {
        if CHECKED {
            self.max_lo = self.max_lo.max(lo);
            self.max_hi = self.max_hi.max(hi);
        }
        let m = lo.simd_eq(self.words).narrow(hi.simd_eq(self.words));
        *dst &= m.to_bitmask() as u8;
    }

    #[inline(always)]
    fn emit_u32x4_quad(
        &mut self,
        _simd: S,
        dst: &mut [u8; 2],
        lo0: u32x4<S>,
        hi0: u32x4<S>,
        lo1: u32x4<S>,
        hi1: u32x4<S>,
    ) {
        if CHECKED {
            self.max_lo = self.max_lo.max(lo0).max(lo1);
            self.max_hi = self.max_hi.max(hi0).max(hi1);
        }
        let m01 = lo0.simd_eq(self.words).narrow(hi0.simd_eq(self.words));
        let m23 = lo1.simd_eq(self.words).narrow(hi1.simd_eq(self.words));
        and_pair_slot(dst, m01.narrow(m23).to_bitmask() as u16);
    }

    #[inline(always)]
    fn finish_simd(self, _simd: S) -> u32 {
        if CHECKED {
            u32::from(self.max_u8.reduce_max())
                .max(u32::from(self.max_u16.reduce_max()))
                .max(self.max_lo.max(self.max_hi).reduce_max())
        } else {
            0
        }
    }
}

impl<const CHECKED: bool> PackedU32SinkFactory for EqMaskFactory<CHECKED> {
    type Group = u8;
    type State = u32;
    type Sink<S: Simd> = EqMaskSink<S, CHECKED>;
    type Output = u32;

    #[inline(always)]
    fn create<S: Simd>(&self, simd: S) -> Self::Sink<S> {
        EqMaskSink {
            bytes: u8x16::splat(simd, (self.target & 0xFF) as u8),
            halves: u16x8::splat(simd, (self.target & 0xFFFF) as u16),
            words: u32x4::splat(simd, self.target),
            max_u8: u8x16::splat(simd, 0),
            max_u16: u16x8::splat(simd, 0),
            max_lo: u32x4::splat(simd, 0),
            max_hi: u32x4::splat(simd, 0),
        }
    }

    #[inline(always)]
    fn apply_simd(&mut self, state: u32) {
        if CHECKED {
            self.observed_max = self.observed_max.max(state);
        }
    }

    #[inline(always)]
    fn emit_scalar_group(&mut self, dst: &mut u8, values: [u32; 8]) {
        let mut mask = 0_u8;
        for (bit, v) in values.into_iter().enumerate() {
            if CHECKED {
                self.observed_max = self.observed_max.max(v);
            }
            mask |= u8::from(v == self.target) << bit;
        }
        *dst &= mask;
    }

    #[inline(always)]
    fn finish(self) -> u32 {
        self.observed_max
    }
}

struct Bitset128MaskFactory<const CHECKED: bool> {
    words: [u64; 2],
    observed_max: u32,
}

struct Bitset128MaskSink<S: Simd, const CHECKED: bool> {
    byte_table: u8x16<S>,
    bit_mask_table: u8x16<S>,
    seven: u8x16<S>,
    zero: u8x16<S>,
    max_u8: u8x16<S>,
    max_lo: u32x4<S>,
    max_hi: u32x4<S>,
}

impl<S: Simd, const CHECKED: bool> Bitset128MaskSink<S, CHECKED> {
    #[inline(always)]
    fn eval_u8x16(&self, v: u8x16<S>) -> mask8x16<S> {
        let byte_val = self.byte_table.swizzle_dyn(v >> 3);
        let bit_mask = self.bit_mask_table.swizzle_dyn(v & self.seven);
        (byte_val & bit_mask).simd_ne(self.zero)
    }
}

impl<S: Simd, const CHECKED: bool> PackedU32Sink<S> for Bitset128MaskSink<S, CHECKED> {
    type Group = u8;
    type State = u32;

    #[inline(always)]
    fn emit_u8x16(&mut self, _simd: S, dst: &mut [u8; 2], v: u8x16<S>) {
        if CHECKED {
            self.max_u8 = self.max_u8.max(v);
        }
        and_pair_slot(dst, self.eval_u8x16(v).to_bitmask() as u16);
    }

    #[inline(always)]
    fn emit_u32x4_pair(&mut self, _simd: S, dst: &mut u8, lo: u32x4<S>, hi: u32x4<S>) {
        if CHECKED {
            self.max_lo = self.max_lo.max(lo);
            self.max_hi = self.max_hi.max(hi);
        }
        let v16 = lo.narrow(hi);
        let v8 = v16.narrow(v16);
        *dst &= self.eval_u8x16(v8).to_bitmask() as u8;
    }

    #[inline(always)]
    fn emit_u32x4_quad(
        &mut self,
        _simd: S,
        dst: &mut [u8; 2],
        lo0: u32x4<S>,
        hi0: u32x4<S>,
        lo1: u32x4<S>,
        hi1: u32x4<S>,
    ) {
        if CHECKED {
            self.max_lo = self.max_lo.max(lo0).max(lo1);
            self.max_hi = self.max_hi.max(hi0).max(hi1);
        }
        let v8 = lo0.narrow(hi0).narrow(lo1.narrow(hi1));
        and_pair_slot(dst, self.eval_u8x16(v8).to_bitmask() as u16);
    }

    #[inline(always)]
    fn finish_simd(self, _simd: S) -> u32 {
        if CHECKED {
            u32::from(self.max_u8.reduce_max()).max(self.max_lo.max(self.max_hi).reduce_max())
        } else {
            0
        }
    }
}

impl<const CHECKED: bool> PackedU32SinkFactory for Bitset128MaskFactory<CHECKED> {
    // Valid indices are `< max_exclusive <= 128`, so SIMD only covers `bit_width <= 8`;
    // wider bit widths fall straight through to scalar without compiling dead SIMD loops.
    const MAX_BIT_WIDTH: u8 = 8;
    type Group = u8;
    type State = u32;
    type Sink<S: Simd> = Bitset128MaskSink<S, CHECKED>;
    type Output = u32;

    #[inline(always)]
    fn create<S: Simd>(&self, simd: S) -> Self::Sink<S> {
        let words_le = [self.words[0].to_le(), self.words[1].to_le()];
        Bitset128MaskSink {
            byte_table: u64x2::from_slice(simd, &words_le).bitcast(),
            bit_mask_table: u8x16::load_array_ref(
                simd,
                &[1, 2, 4, 8, 16, 32, 64, 128, 0, 0, 0, 0, 0, 0, 0, 0],
            ),
            seven: u8x16::splat(simd, 7),
            zero: u8x16::splat(simd, 0),
            max_u8: u8x16::splat(simd, 0),
            max_lo: u32x4::splat(simd, 0),
            max_hi: u32x4::splat(simd, 0),
        }
    }

    #[inline(always)]
    fn apply_simd(&mut self, state: u32) {
        if CHECKED {
            self.observed_max = self.observed_max.max(state);
        }
    }

    #[inline(always)]
    fn emit_scalar_group(&mut self, dst: &mut u8, values: [u32; 8]) {
        let mut mask = 0_u8;
        for (bit, v) in values.into_iter().enumerate() {
            if CHECKED {
                self.observed_max = self.observed_max.max(v);
            }
            let matched = v < 128 && ((self.words[(v as usize) >> 6] >> (v & 63)) & 1) != 0;
            mask |= u8::from(matched) << bit;
        }
        *dst &= mask;
    }

    #[inline(always)]
    fn finish(self) -> u32 {
        self.observed_max
    }
}

struct SingleCodeMatcher {
    code: u32,
}

impl IndexMatcher for SingleCodeMatcher {
    #[inline]
    fn matches(&self, index: u32) -> bool {
        index == self.code
    }

    #[inline]
    fn eval_packed_groups(
        &self,
        src: &[u8],
        bit_width: u8,
        group_count: usize,
        max_exclusive: u32,
        bounded: bool,
        sel_bytes: &mut [u8],
        sel_bit_offset: usize,
    ) -> Option<Result<(), u32>> {
        debug_assert!((1..=32).contains(&bit_width));
        let max_possible = if bit_width == 32 {
            u32::MAX
        } else {
            (1_u32 << bit_width) - 1
        };
        if self.code > max_possible {
            if !bounded
                && let Err(bad) =
                    validate_packed_u32_range(src, bit_width, group_count, max_exclusive)
            {
                return Some(Err(bad));
            }
            fill_bits_preserving(
                BitsMut {
                    bytes: sel_bytes,
                    bit_offset: sel_bit_offset,
                },
                (group_count * 8) as u32,
                false,
            );
            return Some(Ok(()));
        }
        let target = self.code;
        let observed_max = if bounded {
            run_aligned_mask_eval(
                src,
                bit_width,
                group_count,
                sel_bytes,
                sel_bit_offset,
                |s, dst| {
                    drive_packed_u32(
                        s,
                        dst,
                        bit_width,
                        EqMaskFactory::<false> {
                            target,
                            observed_max: 0,
                        },
                    )
                },
            )
        } else {
            run_aligned_mask_eval(
                src,
                bit_width,
                group_count,
                sel_bytes,
                sel_bit_offset,
                |s, dst| {
                    drive_packed_u32(
                        s,
                        dst,
                        bit_width,
                        EqMaskFactory::<true> {
                            target,
                            observed_max: 0,
                        },
                    )
                },
            )
        };
        if !bounded && observed_max >= max_exclusive {
            return Some(Err(find_first_ge_packed_u32(
                src,
                bit_width,
                group_count,
                max_exclusive,
            )));
        }
        Some(Ok(()))
    }
}

struct SmallBitsetMatcher {
    words: [u64; 2],
}

impl IndexMatcher for SmallBitsetMatcher {
    #[inline]
    fn matches(&self, index: u32) -> bool {
        let word = self.words[((index as usize) >> 6) & 1];
        ((word >> (index & 63)) & 1) != 0
    }

    #[inline]
    fn eval_packed_groups(
        &self,
        src: &[u8],
        bit_width: u8,
        group_count: usize,
        max_exclusive: u32,
        bounded: bool,
        sel_bytes: &mut [u8],
        sel_bit_offset: usize,
    ) -> Option<Result<(), u32>> {
        debug_assert!((1..=32).contains(&bit_width));
        debug_assert!(max_exclusive <= 128);
        let words = self.words;
        let observed_max = if bounded {
            run_aligned_mask_eval(
                src,
                bit_width,
                group_count,
                sel_bytes,
                sel_bit_offset,
                |s, dst| {
                    drive_packed_u32(
                        s,
                        dst,
                        bit_width,
                        Bitset128MaskFactory::<false> {
                            words,
                            observed_max: 0,
                        },
                    )
                },
            )
        } else {
            run_aligned_mask_eval(
                src,
                bit_width,
                group_count,
                sel_bytes,
                sel_bit_offset,
                |s, dst| {
                    drive_packed_u32(
                        s,
                        dst,
                        bit_width,
                        Bitset128MaskFactory::<true> {
                            words,
                            observed_max: 0,
                        },
                    )
                },
            )
        };
        if !bounded && observed_max >= max_exclusive {
            return Some(Err(find_first_ge_packed_u32(
                src,
                bit_width,
                group_count,
                max_exclusive,
            )));
        }
        Some(Ok(()))
    }
}

struct MultiWordBitsetMatcher<'a> {
    match_bits: &'a [u64],
}

impl IndexMatcher for MultiWordBitsetMatcher<'_> {
    #[inline]
    fn matches(&self, index: u32) -> bool {
        let word = (index as usize) >> 6;
        ((self.match_bits[word] >> (index & 63)) & 1) != 0
    }
}

impl IntRleDecoder {
    /// Evaluates `index == code` over the next `count` values of `input` (each validated
    /// `< max_exclusive`), combining the result into `selection` in place with bitwise
    /// AND.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if `input` is truncated, overflows a run header, or contains
    /// a value `>= max_exclusive`.
    pub(crate) fn eval_single_code(
        &mut self,
        input: &[u8],
        buf: &mut [u32],
        count: u32,
        max_exclusive: u32,
        code: u32,
        selection: BitsMut<'_>,
    ) -> Result<(), RleError> {
        let matcher = SingleCodeMatcher { code };
        self.eval_indices(input, buf, count, max_exclusive, selection, &matcher)
    }

    /// Evaluates membership in `match_bits` (LSB-first bitset) over the next `count`
    /// values of `input` (each validated `< max_exclusive`), combining the result into
    /// `selection` in place with bitwise AND.
    ///
    /// # Panics
    ///
    /// Panics if `match_bits` has fewer than `max_exclusive.div_ceil(64)` words.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if `input` is truncated, overflows a run header, or contains
    /// a value `>= max_exclusive`.
    pub(crate) fn eval_bitset(
        &mut self,
        input: &[u8],
        buf: &mut [u32],
        count: u32,
        max_exclusive: u32,
        match_bits: &[u64],
        selection: BitsMut<'_>,
    ) -> Result<(), RleError> {
        let word_count = (max_exclusive as usize).div_ceil(64);
        assert!(match_bits.len() >= word_count);
        let match_bits = &match_bits[..word_count];
        if word_count == 1 || word_count == 2 {
            let matcher = SmallBitsetMatcher {
                words: [
                    match_bits[0],
                    if word_count == 2 { match_bits[1] } else { 0 },
                ],
            };
            return self.eval_indices(input, buf, count, max_exclusive, selection, &matcher);
        }
        let matcher = MultiWordBitsetMatcher { match_bits };
        self.eval_indices(input, buf, count, max_exclusive, selection, &matcher)
    }

    /// Evaluates `matcher` over `count` values of `input` through the single canonical
    /// [`next_raw_chunk`](Self::next_raw_chunk) state machine, handling repeated runs in
    /// `O(1)` and skipping all-zero incoming selection blocks.
    fn eval_indices(
        &mut self,
        input: &[u8],
        buf: &mut [u32],
        count: u32,
        max_exclusive: u32,
        selection: BitsMut<'_>,
        matcher: &impl IndexMatcher,
    ) -> Result<(), RleError> {
        const SKIP_BLOCK_ROWS: u32 = 256;
        const FUSED_BLOCK_MAX: u32 = 512;
        let BitsMut {
            bytes: sel_bytes,
            bit_offset: sel_bit_offset,
        } = selection;
        let sel_base = sel_bit_offset as u32;
        let mut done = 0_u32;
        while done < count {
            let remaining = count - done;
            let block = remaining.min(SKIP_BLOCK_ROWS);
            if !any_bit_set(sel_bytes, sel_base + done, block) {
                self.skip(input, block)?;
                done += block;
                continue;
            }
            let start_bit = sel_bit_offset + done as usize;
            match self.next_raw_chunk(input, remaining.min(FUSED_BLOCK_MAX), max_exclusive)? {
                RleRawChunk::Repeated { value, count: n } => {
                    if !matcher.matches(value) {
                        fill_bits_preserving(
                            BitsMut {
                                bytes: sel_bytes,
                                bit_offset: start_bit,
                            },
                            n,
                            false,
                        );
                    }
                    done += n;
                }
                RleRawChunk::Buffered { values, len } => {
                    let mut word = 0_u64;
                    for (bit, &idx) in values[..usize::from(len)].iter().enumerate() {
                        word |= u64::from(matcher.matches(idx)) << bit;
                    }
                    and_bits_word(sel_bytes, start_bit, word, u32::from(len));
                    done += u32::from(len);
                }
                RleRawChunk::PackedGroups {
                    bytes,
                    bit_width,
                    group_count,
                    bounded,
                } => {
                    let groups = group_count as usize;
                    if let Some(result) = matcher.eval_packed_groups(
                        bytes,
                        bit_width,
                        groups,
                        max_exclusive,
                        bounded,
                        sel_bytes,
                        start_bit,
                    ) {
                        result.map_err(|value| RleError::ValueOutOfRange {
                            value,
                            max: max_exclusive.saturating_sub(1),
                        })?;
                    } else {
                        eval_packed_groups_staged(
                            bytes,
                            bit_width,
                            groups,
                            max_exclusive,
                            bounded,
                            buf,
                            sel_bytes,
                            start_bit,
                            matcher,
                        )?;
                    }
                    done += group_count * 8;
                }
            }
        }
        Ok(())
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal staged fallback for multi-word dictionary bitsets"
)]
fn eval_packed_groups_staged(
    bytes: &[u8],
    bit_width: u8,
    groups: usize,
    max_exclusive: u32,
    bounded: bool,
    buf: &mut [u32],
    sel_bytes: &mut [u8],
    start_bit: usize,
    matcher: &impl IndexMatcher,
) -> Result<(), RleError> {
    let bw = usize::from(bit_width);
    let cap_groups = buf.len() / 8;
    let mut g_done = 0_usize;
    while g_done < groups {
        let batch_groups = if cap_groups > 0 {
            (groups - g_done).min(cap_groups)
        } else {
            1
        };
        let batch_src = &bytes[g_done * bw..(g_done + batch_groups) * bw];
        let mut one_group = [0_u32; 8];
        let slice = if cap_groups > 0 {
            &mut buf[..batch_groups * 8]
        } else {
            &mut one_group[..]
        };
        if bounded {
            unpack_groups_u32(batch_src, slice, bit_width);
        } else {
            unpack_groups_checked_u32(batch_src, slice, bit_width, max_exclusive).map_err(
                |value| RleError::ValueOutOfRange {
                    value,
                    max: max_exclusive.saturating_sub(1),
                },
            )?;
        }
        let batch_bit = start_bit + g_done * 8;
        let (chunks, tail) = slice.as_chunks::<64>();
        if !chunks.is_empty() {
            matcher.eval_chunks(chunks, sel_bytes, batch_bit);
        }
        if !tail.is_empty() {
            let mut word = 0_u64;
            for (bit, &idx) in tail.iter().enumerate() {
                word |= u64::from(matcher.matches(idx)) << bit;
            }
            and_bits_word(
                sel_bytes,
                batch_bit + chunks.len() * 64,
                word,
                tail.len() as u32,
            );
        }
        g_done += batch_groups;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn int_rle_tracks_buffered_count_across_partial_reads_and_skips() {
        assert_eq!(size_of::<IntRleDecoder>(), 48);
        // Bit-packed run of 1 group (8 values) of 4-bit values [0..8], then repeated 3x 9.
        let stream = [
            (1 << 1) | 1, // bit-packed: 1 group = 8 values
            0x10,
            0x32,
            0x54,
            0x76,
            3 << 1, // repeated: 3 copies
            9,
        ];
        let mut decoder = IntRleDecoder::new(4).unwrap();
        let mut buf = [0_u32; 8];

        assert_eq!(decoder.buffered_count, 0);
        let first = decoder.decode_next_run(&stream, &mut buf, 3, 16).unwrap();
        assert_eq!(first, RleChunk::Values { count: 3 });
        assert_eq!(&buf[..3], &[0, 1, 2]);
        assert_eq!(decoder.buffered_count, 5);

        decoder.skip(&stream, 2).unwrap();
        assert_eq!(decoder.buffered_count, 3);

        let second = decoder.decode_next_run(&stream, &mut buf, 8, 16).unwrap();
        assert_eq!(second, RleChunk::Values { count: 3 });
        assert_eq!(&buf[..3], &[5, 6, 7]);
        assert_eq!(decoder.buffered_count, 0);

        let third = decoder.decode_next_run(&stream, &mut buf, 8, 16).unwrap();
        assert_eq!(third, RleChunk::Repeated { value: 9, count: 3 });
    }

    #[test]
    fn eval_bitset_single_word_and_multi_word_match_oracle() {
        use crate::encoding::rle::tests::{GeneralTestRun, serialize_general_runs};

        for (bit_width, max_exclusive, bitset) in [
            (6_u8, 40_u32, vec![0xA55A_0F0F_1234_5678_u64]),
            (
                7_u8,
                128_u32,
                vec![0xA55A_0F0F_1234_5678_u64, 0xF00F_5AA5_8765_4321_u64],
            ),
            (
                8_u8,
                200_u32,
                vec![
                    0x1111_2222_3333_4444_u64,
                    0xAAAA_5555_CCCC_3333,
                    0xF0F0_0F0F_8001_0001,
                    0x00FF_u64,
                ],
            ),
        ] {
            let runs = vec![
                GeneralTestRun::BitPacked {
                    values: (0..136).map(|i| (i * 13 + 5) % max_exclusive).collect(),
                },
                GeneralTestRun::Repeated {
                    value: 7 % max_exclusive,
                    count: 11,
                },
                GeneralTestRun::BitPacked {
                    values: (0..16).map(|i| (i * 7 + 2) % max_exclusive).collect(),
                },
            ];
            let (encoded, values) = serialize_general_runs(&runs, bit_width);
            let total = values.len();

            for bit_offset in [0_usize, 3] {
                let mut sel = vec![0xFF_u8; (bit_offset + total).div_ceil(8)];
                // Clear a few initial selection bits to confirm AND preserves zeros.
                for row in (0..total).step_by(11) {
                    let pos = bit_offset + row;
                    sel[pos >> 3] &= !(1_u8 << (pos & 7));
                }
                let before = sel.clone();

                let mut decoder = IntRleDecoder::new(bit_width).unwrap();
                let mut buf = [0_u32; 512];
                decoder
                    .eval_bitset(
                        &encoded,
                        &mut buf,
                        u32::try_from(total).unwrap(),
                        max_exclusive,
                        &bitset,
                        BitsMut {
                            bytes: &mut sel,
                            bit_offset,
                        },
                    )
                    .unwrap();

                for (row, &val) in values.iter().enumerate() {
                    let pos = bit_offset + row;
                    let was_set = (before[pos >> 3] >> (pos & 7)) & 1 != 0;
                    let matches = ((bitset[(val as usize) >> 6] >> (val & 63)) & 1) != 0;
                    let got = (sel[pos >> 3] >> (pos & 7)) & 1 != 0;
                    assert_eq!(
                        got,
                        was_set && matches,
                        "bw={bit_width} bit_offset={bit_offset} row={row} val={val}"
                    );
                }
            }
        }
    }

    #[test]
    fn eval_single_code_matches_oracle_across_chunks_offsets_and_skips() {
        use crate::encoding::rle::tests::{GeneralTestRun, serialize_general_runs};

        // Cover every bit lane 0..64, multiple 64-lane SIMD chunks, a `< 64` tail,
        // matching and non-matching repeated runs, and an all-zero 256-row skipped block.
        let max_exclusive = 128_u32;
        let target_code = 37_u32;
        let mut first_run = vec![1_u32; 64];
        for lane in [0_usize, 1, 7, 15, 16, 31, 32, 47, 48, 62, 63] {
            first_run[lane] = target_code;
        }
        let runs = vec![
            GeneralTestRun::BitPacked { values: first_run },
            GeneralTestRun::BitPacked {
                values: (0..320).map(|i| (i * 11 + 4) % max_exclusive).collect(),
            },
            GeneralTestRun::Repeated {
                value: target_code,
                count: 19,
            },
            GeneralTestRun::Repeated {
                value: 12,
                count: 13,
            },
            GeneralTestRun::BitPacked {
                values: (0..72).map(|i| (i * 5 + 37) % max_exclusive).collect(),
            },
        ];
        let (encoded, values) = serialize_general_runs(&runs, 7);
        let total = values.len();

        for bit_offset in [0_usize, 3, 8] {
            let mut sel = vec![0xFF_u8; (bit_offset + total).div_ceil(8)];
            // Clear a full 256-row window inside the second bit-packed run to exercise skip().
            for row in 64..320 {
                let pos = bit_offset + row;
                sel[pos >> 3] &= !(1_u8 << (pos & 7));
            }
            for row in (0..total).step_by(17) {
                let pos = bit_offset + row;
                sel[pos >> 3] &= !(1_u8 << (pos & 7));
            }
            let before = sel.clone();

            let mut decoder = IntRleDecoder::new(7).unwrap();
            let mut buf = [0_u32; 512];
            decoder
                .eval_single_code(
                    &encoded,
                    &mut buf,
                    u32::try_from(total).unwrap(),
                    max_exclusive,
                    target_code,
                    BitsMut {
                        bytes: &mut sel,
                        bit_offset,
                    },
                )
                .unwrap();

            for (row, &val) in values.iter().enumerate() {
                let pos = bit_offset + row;
                let was_set = (before[pos >> 3] >> (pos & 7)) & 1 != 0;
                let got = (sel[pos >> 3] >> (pos & 7)) & 1 != 0;
                assert_eq!(
                    got,
                    was_set && val == target_code,
                    "bit_offset={bit_offset} row={row} val={val}"
                );
            }
        }
    }

    #[test]
    fn eval_packed_eq_all_widths_and_first_offender() {
        use crate::encoding::rle::tests::{GeneralTestRun, serialize_general_runs};

        // Exercise EqMaskSink across every bit width 1..=32 (w4, w8, w16, w32, one_load,
        // two_loads, wide) including out-of-range first-offender detection.
        for bit_width in 1_u8..=32 {
            let max_possible = if bit_width == 32 {
                u32::MAX
            } else {
                (1_u32 << bit_width) - 1
            };
            let limit = max_possible.clamp(1, 1000);
            let mut vals: Vec<u32> = (0_u32..144).map(|i| (i * 19 + 3) % limit).collect();
            let target = vals[37];
            let (encoded, _) = serialize_general_runs(
                &[GeneralTestRun::BitPacked {
                    values: vals.clone(),
                }],
                bit_width,
            );
            let mut sel = vec![0xFF_u8; vals.len().div_ceil(8)];
            let mut dec = IntRleDecoder::new(bit_width).unwrap();
            let mut buf = [0_u32; 64];
            dec.eval_single_code(
                &encoded,
                &mut buf,
                u32::try_from(vals.len()).unwrap(),
                limit,
                target,
                BitsMut {
                    bytes: &mut sel,
                    bit_offset: 0,
                },
            )
            .unwrap();
            for (row, &v) in vals.iter().enumerate() {
                assert_eq!(
                    (sel[row >> 3] >> (row & 7)) & 1 != 0,
                    v == target,
                    "eq bw={bit_width} row={row}"
                );
            }

            if limit < max_possible {
                vals[51] = limit;
                vals[55] = max_possible;
                let (bad_encoded, _) = serialize_general_runs(
                    &[GeneralTestRun::BitPacked { values: vals }],
                    bit_width,
                );
                let mut bad_sel = vec![0xFF_u8; 18];
                let mut bad_dec = IntRleDecoder::new(bit_width).unwrap();
                assert_eq!(
                    bad_dec.eval_single_code(
                        &bad_encoded,
                        &mut buf,
                        144,
                        limit,
                        target,
                        BitsMut {
                            bytes: &mut bad_sel,
                            bit_offset: 0,
                        },
                    ),
                    Err(RleError::ValueOutOfRange {
                        value: limit,
                        max: limit - 1,
                    }),
                    "eq offender bw={bit_width}"
                );
            }
        }
    }

    #[test]
    fn eval_packed_bitset128_all_widths_and_first_offender() {
        use crate::encoding::rle::tests::{GeneralTestRun, serialize_general_runs};

        // Exercise Bitset128MaskSink for widths 1..=8 (SIMD) and 9..=10 (scalar fallback).
        let bitset = [0xA5A5_5A5A_1234_5678_u64, 0x0F0F_F0F0_8001_0003_u64];
        for bit_width in 1_u8..=10 {
            let max_possible = (1_u32 << bit_width) - 1;
            let limit = max_possible.clamp(1, 120);
            let mut vals: Vec<u32> = (0_u32..144).map(|i| (i * 11 + 1) % limit).collect();
            let (encoded, _) = serialize_general_runs(
                &[GeneralTestRun::BitPacked {
                    values: vals.clone(),
                }],
                bit_width,
            );
            let mut sel = vec![0xFF_u8; 19];
            let mut dec = IntRleDecoder::new(bit_width).unwrap();
            let mut buf = [0_u32; 64];
            dec.eval_bitset(
                &encoded,
                &mut buf,
                144,
                limit,
                &bitset,
                BitsMut {
                    bytes: &mut sel,
                    bit_offset: 3,
                },
            )
            .unwrap();
            for (row, &v) in vals.iter().enumerate() {
                let pos = row + 3;
                let expected = ((bitset[(v as usize) >> 6] >> (v & 63)) & 1) != 0;
                assert_eq!(
                    (sel[pos >> 3] >> (pos & 7)) & 1 != 0,
                    expected,
                    "bitset128 bw={bit_width} row={row}"
                );
            }

            if limit < max_possible {
                vals[42] = limit;
                vals[47] = max_possible;
                let (bad_encoded, _) = serialize_general_runs(
                    &[GeneralTestRun::BitPacked { values: vals }],
                    bit_width,
                );
                let mut bad_sel = vec![0xFF_u8; 18];
                let mut bad_dec = IntRleDecoder::new(bit_width).unwrap();
                assert_eq!(
                    bad_dec.eval_bitset(
                        &bad_encoded,
                        &mut buf,
                        144,
                        limit,
                        &bitset,
                        BitsMut {
                            bytes: &mut bad_sel,
                            bit_offset: 0,
                        },
                    ),
                    Err(RleError::ValueOutOfRange {
                        value: limit,
                        max: limit - 1,
                    }),
                    "bitset128 offender bw={bit_width}"
                );
            }
        }
    }
}
