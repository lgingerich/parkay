//! The general `0..=32`-bit front end: dictionary indices (`RLE_DICTIONARY` /
//! `PLAIN_DICTIONARY`).

use fearless_simd::{Level, dispatch, mask8x16, mask8x32, prelude::*, u8x16, u32x4, u32x8, u64x2};

use super::core::{RunHeader, RunKind, advance_pos, checked_span, next_non_empty_run};
use crate::errors::RleError;
use crate::primitives::{
    BitsMut, and_bits_word, any_bit_set, fill_bits_preserving, unpack_group_padded,
    unpack_groups_checked_u32, unpack_groups_u32,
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

/// Returns `true` when `level` supports a hardware 16-byte shuffle (`vqtbl1q_u8` on NEON,
/// `pshufb` on SSE4.2/AVX2/AVX-512, `i8x16.swizzle` on WASM SIMD128).
#[inline]
fn has_hardware_swizzle(level: Level) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        !level.is_fallback() && level.as_sse2().is_none()
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        !level.is_fallback()
    }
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

/// Compares 32 `u32` dictionary indices against `target` and narrows the match mask to
/// `mask8x32` (native 256-bit `vpcmpeqd` on AVX2, 8 × `cmeq.4s` on NEON).
#[inline(always)]
fn eval_eq_32<S: Simd>(simd: S, lanes: &[u32; 32], target: u32x8<S>) -> mask8x32<S> {
    let m0 = u32x8::from_slice(simd, &lanes[0..8]).simd_eq(target);
    let m1 = u32x8::from_slice(simd, &lanes[8..16]).simd_eq(target);
    let m2 = u32x8::from_slice(simd, &lanes[16..24]).simd_eq(target);
    let m3 = u32x8::from_slice(simd, &lanes[24..32]).simd_eq(target);
    m0.narrow(m1).narrow(m2.narrow(m3))
}

/// Compares 64 `u32` dictionary indices against `target`, packing all 64 match bits into
/// one LSB-first `u64` via `mask8x64::to_bitmask` (`uzp1`/`uzp2`/`sri` on NEON, two
/// `vpmovmskb` on AVX2).
#[inline(always)]
fn eval_eq_64<S: Simd>(simd: S, chunk: &[u32; 64], target: u32x8<S>) -> u64 {
    let (halves, _) = chunk.as_chunks::<32>();
    let lo = eval_eq_32(simd, &halves[0], target);
    let hi = eval_eq_32(simd, &halves[1], target);
    simd.combine_mask8x32(lo, hi).to_bitmask()
}

/// Out-of-line SIMD kernel evaluating `index == code` across full 64-value chunks.
///
/// Kept `#[inline(never)]` so the SIMD register set stays isolated from `eval_predicate`
/// and avoids spilling vector registers across the outer RLE decode loop.
#[inline(never)]
fn eval_single_code_chunks(
    level: Level,
    chunks: &[[u32; 64]],
    code: u32,
    sel_bytes: &mut [u8],
    bit_offset: usize,
) {
    #[inline(always)]
    fn run<S: Simd>(
        simd: S,
        chunks: &[[u32; 64]],
        code: u32,
        sel_bytes: &mut [u8],
        bit_offset: usize,
    ) {
        let target = u32x8::splat(simd, code);
        apply_chunk_words(chunks, sel_bytes, bit_offset, |chunk| {
            eval_eq_64(simd, chunk, target)
        });
    }

    dispatch!(level, simd => run(simd, chunks, code, sel_bytes, bit_offset));
}

/// Evaluates membership of 16 validated dictionary indices (`< 128`) in a 128-bit bitset
/// via two 16-byte hardware shuffles (`tbl` on NEON, `pshufb` on x86).
#[inline(always)]
fn eval_small_bitset_16<S: Simd>(
    simd: S,
    lanes: &[u32; 16],
    byte_table: u8x16<S>,
    bit_mask_table: u8x16<S>,
    seven: u8x16<S>,
    zero: u8x16<S>,
) -> mask8x16<S> {
    let v0 = u32x4::from_slice(simd, &lanes[0..4]);
    let v1 = u32x4::from_slice(simd, &lanes[4..8]);
    let v2 = u32x4::from_slice(simd, &lanes[8..12]);
    let v3 = u32x4::from_slice(simd, &lanes[12..16]);
    // Every decoded index is already validated `< max_exclusive <= 128`, so narrowing to
    // `u8` is exact and `idx >> 3` stays in `0..16`.
    let idx: u8x16<S> = v0.narrow(v1).narrow(v2.narrow(v3));
    let byte_val = byte_table.swizzle_dyn(idx >> 3);
    let bit_mask = bit_mask_table.swizzle_dyn(idx & seven);
    (byte_val & bit_mask).simd_ne(zero)
}

/// Out-of-line SIMD kernel evaluating membership in a `<= 128`-bit dictionary bitset
/// across full 64-value chunks.
#[inline(never)]
fn eval_small_bitset_chunks(
    level: Level,
    chunks: &[[u32; 64]],
    words: [u64; 2],
    sel_bytes: &mut [u8],
    bit_offset: usize,
) {
    #[inline(always)]
    fn run<S: Simd>(
        simd: S,
        chunks: &[[u32; 64]],
        words: [u64; 2],
        sel_bytes: &mut [u8],
        bit_offset: usize,
    ) {
        let words_le = [words[0].to_le(), words[1].to_le()];
        let byte_table: u8x16<S> = u64x2::from_slice(simd, &words_le).bitcast();
        let bit_mask_table =
            u8x16::from_slice(simd, &[1, 2, 4, 8, 16, 32, 64, 128, 0, 0, 0, 0, 0, 0, 0, 0]);
        let seven = u8x16::splat(simd, 7);
        let zero = u8x16::splat(simd, 0);
        apply_chunk_words(chunks, sel_bytes, bit_offset, |chunk| {
            let (groups, _) = chunk.as_chunks::<16>();
            let g0 =
                eval_small_bitset_16(simd, &groups[0], byte_table, bit_mask_table, seven, zero);
            let g1 =
                eval_small_bitset_16(simd, &groups[1], byte_table, bit_mask_table, seven, zero);
            let g2 =
                eval_small_bitset_16(simd, &groups[2], byte_table, bit_mask_table, seven, zero);
            let g3 =
                eval_small_bitset_16(simd, &groups[3], byte_table, bit_mask_table, seven, zero);
            simd.combine_mask8x32(simd.combine_mask8x16(g0, g1), simd.combine_mask8x16(g2, g3))
                .to_bitmask()
        });
    }

    dispatch!(level, simd => run(simd, chunks, words, sel_bytes, bit_offset));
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
}

struct SingleCodeMatcher {
    code: u32,
    level: Level,
}

impl IndexMatcher for SingleCodeMatcher {
    #[inline]
    fn matches(&self, index: u32) -> bool {
        index == self.code
    }

    #[inline]
    fn eval_chunks(&self, chunks: &[[u32; 64]], sel_bytes: &mut [u8], bit_offset: usize) {
        eval_single_code_chunks(self.level, chunks, self.code, sel_bytes, bit_offset);
    }
}

struct SmallBitsetMatcher {
    words: [u64; 2],
    simd_level: Option<Level>,
}

impl IndexMatcher for SmallBitsetMatcher {
    #[inline]
    fn matches(&self, index: u32) -> bool {
        let word = self.words[((index as usize) >> 6) & 1];
        ((word >> (index & 63)) & 1) != 0
    }

    #[inline]
    fn eval_chunks(&self, chunks: &[[u32; 64]], sel_bytes: &mut [u8], bit_offset: usize) {
        if let Some(level) = self.simd_level {
            eval_small_bitset_chunks(level, chunks, self.words, sel_bytes, bit_offset);
        } else {
            apply_chunk_words(chunks, sel_bytes, bit_offset, |chunk| {
                let mut word = 0_u64;
                for (bit, &idx) in chunk.iter().enumerate() {
                    word |= u64::from(self.matches(idx)) << bit;
                }
                word
            });
        }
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
        // Hoist SIMD feature detection once per page, outside the RLE run loop.
        let matcher = SingleCodeMatcher {
            code,
            level: Level::new(),
        };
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
            let level = Level::new();
            let matcher = SmallBitsetMatcher {
                words: [
                    match_bits[0],
                    if word_count == 2 { match_bits[1] } else { 0 },
                ],
                simd_level: has_hardware_swizzle(level).then_some(level),
            };
            return self.eval_indices(input, buf, count, max_exclusive, selection, &matcher);
        }
        let matcher = MultiWordBitsetMatcher { match_bits };
        self.eval_indices(input, buf, count, max_exclusive, selection, &matcher)
    }

    /// Evaluates `matcher` over `count` values of `input`, handling repeated runs in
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
            match self.decode_next_run(input, buf, remaining, max_exclusive)? {
                RleChunk::Repeated { value, count: n } => {
                    if !matcher.matches(value) {
                        fill_bits_preserving(
                            BitsMut {
                                bytes: sel_bytes,
                                bit_offset: sel_bit_offset + done as usize,
                            },
                            n,
                            false,
                        );
                    }
                    done += n;
                }
                RleChunk::Values { count: n } => {
                    let (chunks, tail) = buf[..n as usize].as_chunks::<64>();
                    let start_bit = sel_bit_offset + done as usize;
                    if !chunks.is_empty() {
                        matcher.eval_chunks(chunks, sel_bytes, start_bit);
                    }
                    if !tail.is_empty() {
                        let mut word = 0_u64;
                        for (bit, &idx) in tail.iter().enumerate() {
                            word |= u64::from(matcher.matches(idx)) << bit;
                        }
                        and_bits_word(
                            sel_bytes,
                            start_bit + chunks.len() * 64,
                            word,
                            tail.len() as u32,
                        );
                    }
                    done += n;
                }
            }
        }
        Ok(())
    }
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
}
