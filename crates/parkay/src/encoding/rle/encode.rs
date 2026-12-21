//! Parquet RLE/bit-packed hybrid encoder (`bit_width: 0..=32`) with a 64-bit word fast
//! path for 1-bit bitmaps (flat definition levels and `RLE` `BOOLEAN`).
//!
//! - **`bit_width == 0`** (1-entry dictionary): emits a single RLE repeated run
//!   `(count << 1)` with 0 value bytes; never emits a bit-packed run.
//! - **`bit_width: 1..=32`**: buffers up to 8 values for run detection and packs full
//!   8-value bit-packed groups immediately into an open run (at most 63 groups per run so
//!   every bit-packed header is a single byte `(groups << 1) | 1 < 128`).
//! - **1-bit bitmap fast path (`push_bitmap_1bit`)**: processes 64-bit words directly
//!   (`0` / `u64::MAX` -> RLE runs; mixed -> 8 raw bytes appended directly to a bit-packed
//!   run flushed at 56 groups = 7 words), handling arbitrary `bit_offset` and multi-batch
//!   carries seamlessly.

use crate::primitives::bitpack::{pack_group_u8, pack_group_u32};
use crate::primitives::varint::{write_uleb128_u32, write_uleb128_u64};

/// Maximum 8-value groups per bit-packed run (`(63 << 1) | 1 = 127 < 128`, always 1 byte).
const MAX_BIT_PACKED_GROUPS: u8 = 63;

/// Flush threshold for the 64-bit (8-group) 1-bit bitmap fast path: `56 = 7 * 8 <= 63`.
const BITMAP_FLUSH_GROUPS: u8 = 56;

/// Minimum consecutive equal values before promoting to an RLE repeated run.
const MIN_REPEAT_RUN: u32 = 8;

/// Reusable Parquet RLE/bit-packed hybrid encoder for bit widths `0..=32`.
#[derive(Debug)]
pub(crate) struct RleEncoder {
    bit_width: u8,
    byte_width: u8,
    /// Encoded stream accumulated so far (not including leading `bit_width` byte or length
    /// prefix).
    buf: Vec<u8>,
    /// Value count accumulated when `bit_width == 0`.
    zero_width_count: u64,
    /// Pending values (`0..8`) waiting for either a repeat run or a full 8-value group.
    pending: [u32; 8],
    pending_len: usize,
    /// Active RLE repeat run (`repeat_count >= MIN_REPEAT_RUN` when active, `0` otherwise).
    repeat_value: u32,
    repeat_count: u32,
    /// Active bit-packed run header offset in `buf`, plus how many 8-value groups it holds
    /// (`0` when no bit-packed run is open).
    bp_header_pos: usize,
    bp_groups: u8,
}

impl Default for RleEncoder {
    fn default() -> Self {
        Self::new(0)
    }
}

impl RleEncoder {
    /// Creates an encoder configured for `bit_width` (`0..=32`).
    #[must_use]
    pub(crate) const fn new(bit_width: u8) -> Self {
        debug_assert!(bit_width <= 32);
        Self {
            bit_width,
            byte_width: bit_width.div_ceil(8),
            buf: Vec::new(),
            zero_width_count: 0,
            pending: [0; 8],
            pending_len: 0,
            repeat_value: 0,
            repeat_count: 0,
            bp_header_pos: 0,
            bp_groups: 0,
        }
    }

    /// Resets the encoder for a new stream at `bit_width` (`0..=32`), keeping capacity.
    #[inline]
    pub(crate) fn reset(&mut self, bit_width: u8) {
        debug_assert!(bit_width <= 32);
        self.bit_width = bit_width;
        self.byte_width = bit_width.div_ceil(8);
        self.buf.clear();
        self.zero_width_count = 0;
        self.pending_len = 0;
        self.repeat_value = 0;
        self.repeat_count = 0;
        self.bp_header_pos = 0;
        self.bp_groups = 0;
    }

    /// Appends one value (`value < (1 << bit_width)` for `bit_width < 32`).
    #[inline]
    pub(crate) fn push(&mut self, value: u32) {
        if self.bit_width == 0 {
            debug_assert_eq!(value, 0);
            self.zero_width_count += 1;
            return;
        }
        debug_assert!(self.bit_width == 32 || value < (1_u32 << self.bit_width));

        if self.repeat_count > 0 {
            if value == self.repeat_value && self.repeat_count < (i32::MAX as u32) {
                self.repeat_count += 1;
                return;
            }
            self.flush_repeat_run();
        }

        self.pending[self.pending_len] = value;
        self.pending_len += 1;
        if self.pending_len == 8 {
            self.flush_pending_group();
        }
    }

    /// Appends `count` copies of `value`.
    pub(crate) fn push_repeated(&mut self, value: u32, count: usize) {
        if count == 0 {
            return;
        }
        if self.bit_width == 0 {
            debug_assert_eq!(value, 0);
            self.zero_width_count += count as u64;
            return;
        }
        debug_assert!(self.bit_width == 32 || value < (1_u32 << self.bit_width));

        let mut remaining = count;
        if self.repeat_count > 0 && self.repeat_value == value {
            let max_add = (i32::MAX as u32 - self.repeat_count) as usize;
            let add = remaining.min(max_add);
            self.repeat_count += add as u32;
            remaining -= add;
            if remaining == 0 {
                return;
            }
            self.flush_repeat_run();
        }

        if remaining < MIN_REPEAT_RUN as usize {
            for _ in 0..remaining {
                self.push(value);
            }
            return;
        }

        // Complete any partial pending group first so values stay in exact order.
        if self.pending_len > 0 {
            let need = 8 - self.pending_len;
            let fill = remaining.min(need);
            for _ in 0..fill {
                self.pending[self.pending_len] = value;
                self.pending_len += 1;
            }
            remaining -= fill;
            if self.pending_len == 8 {
                self.flush_pending_group();
            }
            if remaining == 0 {
                return;
            }
        }

        // Now `pending_len == 0`: emit directly into RLE repeat runs (capped at `i32::MAX`).
        if self.repeat_count > 0 && self.repeat_value != value {
            self.flush_repeat_run();
        }
        self.close_bit_packed_run();
        while remaining > 0 {
            let max_chunk = (i32::MAX as u32 - self.repeat_count) as usize;
            let chunk = remaining.min(max_chunk);
            self.repeat_value = value;
            self.repeat_count += chunk as u32;
            remaining -= chunk;
            if remaining > 0 {
                self.flush_repeat_run();
            }
        }
    }

    /// Appends a slice of `u8` values (`bit_width <= 8`), packing full 8-value groups
    /// directly via SWAR repeat checks and `pack_group_u8`.
    pub(crate) fn push_slice_u8(&mut self, values: &[u8]) {
        if values.is_empty() {
            return;
        }
        if self.bit_width == 0 {
            self.zero_width_count += values.len() as u64;
            return;
        }
        debug_assert!(self.bit_width <= 8);

        let mut rest = values;
        // Finish any partial pending group so the 8-byte loop starts aligned at `pending_len == 0`.
        if self.pending_len > 0 {
            let take = (8 - self.pending_len).min(rest.len());
            for &v in &rest[..take] {
                self.push(u32::from(v));
            }
            rest = &rest[take..];
        }

        let bit_width = self.bit_width;
        let width = usize::from(bit_width);
        let (chunks, tail) = rest.as_chunks::<8>();
        let mut packed = [0_u8; 8];
        for chunk in chunks {
            let first = chunk[0];
            let all_equal = u64::from_ne_bytes(*chunk) == u64::from_ne_bytes([first; 8]);
            if all_equal {
                let val = u32::from(first);
                if self.repeat_count > 0 && self.repeat_value == val {
                    if self.repeat_count <= (i32::MAX as u32 - 8) {
                        self.repeat_count += 8;
                        continue;
                    }
                    self.flush_repeat_run();
                } else if self.repeat_count > 0 {
                    self.flush_repeat_run();
                }
                self.close_bit_packed_run();
                self.repeat_value = val;
                self.repeat_count = 8;
            } else {
                if self.repeat_count > 0 {
                    self.flush_repeat_run();
                }
                if self.bp_groups == MAX_BIT_PACKED_GROUPS {
                    self.close_bit_packed_run();
                }
                if self.bp_groups == 0 {
                    self.bp_header_pos = self.buf.len();
                    self.buf.push(0);
                }
                pack_group_u8(*chunk, &mut packed[..width], bit_width);
                self.buf.extend_from_slice(&packed[..width]);
                self.bp_groups += 1;
            }
        }
        for &v in tail {
            self.push(u32::from(v));
        }
    }

    /// Appends a slice of `u32` values, packing full 8-value groups directly.
    pub(crate) fn push_slice_u32(&mut self, values: &[u32]) {
        if values.is_empty() {
            return;
        }
        if self.bit_width == 0 {
            self.zero_width_count += values.len() as u64;
            return;
        }

        let mut rest = values;
        if self.pending_len > 0 {
            let take = (8 - self.pending_len).min(rest.len());
            for &v in &rest[..take] {
                self.push(v);
            }
            rest = &rest[take..];
        }

        let bit_width = self.bit_width;
        let width = usize::from(bit_width);
        let (chunks, tail) = rest.as_chunks::<8>();
        let mut packed = [0_u8; 32];
        for chunk in chunks {
            let first = chunk[0];
            let all_equal = chunk[1] == first
                && chunk[2] == first
                && chunk[3] == first
                && chunk[4] == first
                && chunk[5] == first
                && chunk[6] == first
                && chunk[7] == first;
            if all_equal {
                if self.repeat_count > 0 && self.repeat_value == first {
                    if self.repeat_count <= (i32::MAX as u32 - 8) {
                        self.repeat_count += 8;
                        continue;
                    }
                    self.flush_repeat_run();
                } else if self.repeat_count > 0 {
                    self.flush_repeat_run();
                }
                self.close_bit_packed_run();
                self.repeat_value = first;
                self.repeat_count = 8;
            } else {
                if self.repeat_count > 0 {
                    self.flush_repeat_run();
                }
                if self.bp_groups == MAX_BIT_PACKED_GROUPS {
                    self.close_bit_packed_run();
                }
                if self.bp_groups == 0 {
                    self.bp_header_pos = self.buf.len();
                    self.buf.push(0);
                }
                pack_group_u32(chunk, &mut packed[..width], bit_width);
                self.buf.extend_from_slice(&packed[..width]);
                self.bp_groups += 1;
            }
        }
        for &v in tail {
            self.push(v);
        }
    }

    /// Extends or opens a 1-bit RLE repeat run by `count` copies of `bit_val` (`0` or `1`).
    #[inline]
    fn push_1bit_repeat_block(&mut self, bit_val: u32, count: u32) {
        if self.repeat_count > 0 && self.repeat_value == bit_val {
            if self.repeat_count <= (i32::MAX as u32 - count) {
                self.repeat_count += count;
                return;
            }
            self.flush_repeat_run();
        } else if self.repeat_count > 0 {
            self.flush_repeat_run();
        }
        self.close_bit_packed_run();
        self.repeat_value = bit_val;
        self.repeat_count = count;
    }

    /// Fast 1-bit bitmap encoder (`bit_width == 1`) processing 64-bit words directly.
    ///
    /// Handles arbitrary `bit_offset` (including `bit_offset & 7 != 0`), arbitrary
    /// multi-batch carries via `self.pending`, and masks dirty tail bits past `len`.
    pub(crate) fn push_bitmap_1bit(&mut self, src: &[u8], bit_offset: usize, len: usize) {
        debug_assert_eq!(self.bit_width, 1);
        if len == 0 {
            return;
        }
        debug_assert!(bit_offset.saturating_add(len).div_ceil(8) <= src.len());

        let mut remaining = len;
        let mut cur_bit = bit_offset;

        // First align `self.pending_len` to 0 so the 64-bit loop operates on exact 8-bit groups.
        while self.pending_len > 0 && remaining > 0 {
            let bit = u32::from((src[cur_bit >> 3] >> (cur_bit & 7)) & 1);
            self.push(bit);
            cur_bit += 1;
            remaining -= 1;
        }
        if remaining == 0 {
            return;
        }
        debug_assert_eq!(self.pending_len, 0);

        // Process 64-bit words (8 groups of 8 values per word).
        while remaining >= 64 {
            let word = load_u64_unaligned_bits(src, cur_bit);
            cur_bit += 64;
            remaining -= 64;
            if word == 0 || word == u64::MAX {
                self.push_1bit_repeat_block(u32::from(word != 0), 64);
            } else {
                if self.repeat_count > 0 {
                    self.flush_repeat_run();
                }
                if self.bp_groups >= BITMAP_FLUSH_GROUPS {
                    self.close_bit_packed_run();
                }
                if self.bp_groups == 0 {
                    self.bp_header_pos = self.buf.len();
                    self.buf.push(0);
                }
                self.buf.extend_from_slice(&word.to_le_bytes());
                self.bp_groups += 8;
                if self.bp_groups >= BITMAP_FLUSH_GROUPS {
                    self.close_bit_packed_run();
                }
            }
        }

        // Process remaining full 8-bit groups.
        while remaining >= 8 {
            let byte = load_u8_unaligned_bits(src, cur_bit);
            cur_bit += 8;
            remaining -= 8;
            if byte == 0 || byte == 0xFF {
                self.push_1bit_repeat_block(u32::from(byte != 0), 8);
            } else {
                if self.repeat_count > 0 {
                    self.flush_repeat_run();
                }
                if self.bp_groups == MAX_BIT_PACKED_GROUPS {
                    self.close_bit_packed_run();
                }
                if self.bp_groups == 0 {
                    self.bp_header_pos = self.buf.len();
                    self.buf.push(0);
                }
                self.buf.push(byte);
                self.bp_groups += 1;
            }
        }

        // Carry final 0..7 bits in `self.pending` (zero-padded only on `finish`).
        while remaining > 0 {
            let bit = u32::from((src[cur_bit >> 3] >> (cur_bit & 7)) & 1);
            self.push(bit);
            cur_bit += 1;
            remaining -= 1;
        }
    }

    /// Finishes the RLE stream and returns the encoded bytes (without leading `bit_width`
    /// or 4-byte length prefix).
    pub(crate) fn finish(&mut self) -> &[u8] {
        if self.bit_width == 0 {
            if self.zero_width_count > 0 {
                // Emit a single RLE repeated run `(count << 1)` with 0 value bytes (split
                // only if count ever exceeded `i32::MAX`).
                let mut rem = self.zero_width_count;
                while rem > 0 {
                    let chunk = rem.min(i32::MAX as u64);
                    write_uleb128_u64(&mut self.buf, chunk << 1);
                    rem -= chunk;
                }
                self.zero_width_count = 0;
            }
            return &self.buf;
        }

        if self.repeat_count > 0 {
            self.flush_repeat_run();
        }
        if self.pending_len > 0 {
            // Zero-pad the remaining tail slots of the final 8-value group.
            for slot in &mut self.pending[self.pending_len..8] {
                *slot = 0;
            }
            self.pending_len = 0;
            self.emit_bit_packed_group();
        }
        self.close_bit_packed_run();
        &self.buf
    }

    /// Finishes the RLE stream and appends `[bit_width: u8][rle_stream]` to `out` (the
    /// format required for `RLE_DICTIONARY` / `PLAIN_DICTIONARY` data pages).
    pub(crate) fn finish_with_bit_width(&mut self, out: &mut Vec<u8>) {
        out.push(self.bit_width);
        let bytes = self.finish();
        out.extend_from_slice(bytes);
    }

    /// Flushes a full 8-value `self.pending` group, promoting all-equal groups to a repeat
    /// run and otherwise appending into the current bit-packed run.
    #[inline]
    fn flush_pending_group(&mut self) {
        debug_assert_eq!(self.pending_len, 8);
        self.pending_len = 0;
        let first = self.pending[0];
        if self.pending[1..].iter().all(|&v| v == first) {
            self.close_bit_packed_run();
            self.repeat_value = first;
            self.repeat_count = 8;
        } else {
            self.emit_bit_packed_group();
        }
    }

    /// Packs `self.pending` into the active bit-packed run, opening a new run if needed.
    #[inline]
    fn emit_bit_packed_group(&mut self) {
        if self.bp_groups == MAX_BIT_PACKED_GROUPS {
            self.close_bit_packed_run();
        }
        if self.bp_groups == 0 {
            self.bp_header_pos = self.buf.len();
            self.buf.push(0);
        }
        let width = usize::from(self.bit_width);
        let mut packed = [0_u8; 32];
        pack_group_u32(&self.pending, &mut packed[..width], self.bit_width);
        self.buf.extend_from_slice(&packed[..width]);
        self.bp_groups += 1;
    }

    /// Backpatches and closes the active bit-packed run, if one is open.
    #[inline]
    fn close_bit_packed_run(&mut self) {
        if self.bp_groups > 0 {
            debug_assert!(self.bp_groups <= MAX_BIT_PACKED_GROUPS);
            self.buf[self.bp_header_pos] = (self.bp_groups << 1) | 1;
            self.bp_groups = 0;
        }
    }

    /// Emits and clears the active RLE repeated run.
    #[inline]
    fn flush_repeat_run(&mut self) {
        debug_assert!(self.repeat_count > 0);
        self.close_bit_packed_run();
        write_uleb128_u32(&mut self.buf, self.repeat_count << 1);
        let bytes = self.repeat_value.to_le_bytes();
        self.buf
            .extend_from_slice(&bytes[..usize::from(self.byte_width)]);
        self.repeat_count = 0;
    }
}

/// Loads 64 bits from `src` starting at arbitrary bit index `bit_offset`.
#[inline]
fn load_u64_unaligned_bits(src: &[u8], bit_offset: usize) -> u64 {
    let byte_idx = bit_offset >> 3;
    let shift = bit_offset & 7;
    let lo = u64::from_le_bytes(src[byte_idx..byte_idx + 8].try_into().unwrap_or([0; 8]));
    if shift == 0 {
        lo
    } else {
        let hi = u64::from(src[byte_idx + 8]);
        (lo >> shift) | (hi << (64 - shift))
    }
}

/// Loads 8 bits from `src` starting at arbitrary bit index `bit_offset`.
#[inline]
fn load_u8_unaligned_bits(src: &[u8], bit_offset: usize) -> u8 {
    let byte_idx = bit_offset >> 3;
    let shift = bit_offset & 7;
    if shift == 0 {
        src[byte_idx]
    } else {
        (src[byte_idx] >> shift) | (src[byte_idx + 1] << (8 - shift))
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::RleEncoder;
    use crate::encoding::rle::{BitRleDecoder, IntRleDecoder, RleChunk};

    fn decode_all_u32(encoded: &[u8], bit_width: u8, expected_count: usize) -> Vec<u32> {
        let mut dec = IntRleDecoder::new(bit_width).unwrap();
        let mut out = Vec::with_capacity(expected_count);
        let mut rem = expected_count as u32;
        let mut buf = [0_u32; 64];
        while rem > 0 {
            let chunk = dec
                .decode_next_run(encoded, &mut buf, rem, u32::MAX)
                .unwrap();
            match chunk {
                RleChunk::Repeated { value, count } => {
                    out.extend(std::iter::repeat_n(value, count as usize));
                    rem -= count;
                }
                RleChunk::Values { count } => {
                    out.extend_from_slice(&buf[..count as usize]);
                    rem -= count;
                }
            }
        }
        out
    }

    #[test]
    fn bit_width_zero_emits_repeated_run_only() {
        let mut enc = RleEncoder::new(0);
        enc.push_repeated(0, 1234);
        let bytes = enc.finish();
        assert_eq!(decode_all_u32(bytes, 0, 1234), vec![0_u32; 1234]);
        // Must start with an RLE header (LSB == 0), never a bit-packed header.
        assert_eq!(bytes[0] & 1, 0);
    }

    #[test]
    fn bitmap_1bit_handles_unaligned_offsets_and_multi_batch_carries() {
        // Test across all bit offsets 0..=65 and split points around 56*8 = 448 bits.
        let raw: Vec<u8> = (0_usize..200)
            .map(|i| match i % 23 {
                0..=7 => 0x00,
                8..=15 => 0xFF,
                _ => ((i * 73 + 19) & 0xFF) as u8,
            })
            .collect();
        for bit_offset in [0_usize, 1, 3, 7, 8, 9, 15, 63, 64, 65] {
            for len in [0_usize, 1, 7, 8, 9, 63, 64, 65, 447, 448, 449, 1000] {
                let mut enc = RleEncoder::new(1);
                // Split into two uneven chunks to exercise cross-batch carry.
                let split = len / 3;
                enc.push_bitmap_1bit(&raw, bit_offset, split);
                enc.push_bitmap_1bit(&raw, bit_offset + split, len - split);
                let encoded = enc.finish().to_vec();

                let mut dec = BitRleDecoder::new();
                let mut out = vec![0_u8; len.div_ceil(8)];
                let ones = dec.decode_bits(&encoded, &mut out, 0, len as u32).unwrap();
                let mut expected_ones = 0_u32;
                for i in 0..len {
                    let expected = (raw[(bit_offset + i) >> 3] >> ((bit_offset + i) & 7)) & 1;
                    let actual = (out[i >> 3] >> (i & 7)) & 1;
                    assert_eq!(actual, expected, "offset={bit_offset} len={len} bit={i}");
                    expected_ones += u32::from(expected);
                }
                assert_eq!(ones, expected_ones);
            }
        }
    }

    proptest! {
        #[test]
        fn proptest_rle_u8_slice_roundtrip_all_widths(
            bit_width in 0_u8..=8,
            raw in prop::collection::vec(any::<u8>(), 0..300),
            split in 0_usize..300,
        ) {
            let mask = if bit_width == 0 {
                0
            } else if bit_width == 8 {
                u8::MAX
            } else {
                (1_u8 << bit_width) - 1
            };
            let values: Vec<u8> = raw.into_iter().map(|v| v & mask).collect();
            let mid = split.min(values.len());
            let mut enc = RleEncoder::new(bit_width);
            enc.push_slice_u8(&values[..mid]);
            enc.push_slice_u8(&values[mid..]);
            let encoded = enc.finish().to_vec();
            let decoded = decode_all_u32(&encoded, bit_width, values.len());
            let expected: Vec<u32> = values.into_iter().map(u32::from).collect();
            prop_assert_eq!(decoded, expected);
        }

        #[test]
        fn proptest_rle_roundtrip_all_widths(
            bit_width in 0_u8..=32,
            raw in prop::collection::vec(any::<u32>(), 0..300),
        ) {
            let mask = if bit_width == 0 {
                0
            } else if bit_width == 32 {
                u32::MAX
            } else {
                (1_u32 << bit_width) - 1
            };
            let values: Vec<u32> = raw.into_iter().map(|v| v & mask).collect();
            let mut enc = RleEncoder::new(bit_width);
            enc.push_slice_u32(&values);
            let encoded = enc.finish().to_vec();
            let decoded = decode_all_u32(&encoded, bit_width, values.len());
            prop_assert_eq!(decoded, values);
        }
    }
}
