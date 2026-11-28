//! Bit-level operations on Arrow validity bitmaps (least significant bit first, `1` =
//! present, `0` = null).
//!
//! Every write operation preserves bits strictly below `dst_bit_offset` in the first
//! touched byte, overwrites `[dst_bit_offset .. dst_bit_offset + bit_count]`, and clears
//! unused high bits above the written range in the last touched byte when that byte is
//! partial.

/// Writes `full_words` 8-byte words filled with `fill_byte` into
/// `dst[dst_byte..dst_byte + full_words * 8]`.
fn write_repeated_words(dst: &mut [u8], dst_byte: usize, full_words: usize, fill_byte: u8) {
    let slice = &mut dst[dst_byte..dst_byte + full_words * 8];
    if full_words <= 4 {
        let word = [fill_byte; 8];
        let (words, _) = slice.as_chunks_mut::<8>();
        for slot in words {
            *slot = word;
        }
    } else {
        slice.fill(fill_byte);
    }
}

/// 64-bit register accumulator for streaming bits into an Arrow validity bitmap.
///
/// Packs alternating repeated runs and bit-packed slices into aligned 64-bit stores
/// without per-run `memset` calls or intermediate flush/seek round-trips.
pub(super) struct BitWriter<'a> {
    dst: &'a mut [u8],
    dst_byte: usize,
    /// Pending bits in `[0..acc_bits)`, with all bits `>= acc_bits` guaranteed zero.
    acc: u64,
    /// Number of pending bits in `acc` (`0..64`).
    acc_bits: u32,
}

impl<'a> BitWriter<'a> {
    /// Creates a writer positioned at `dst_bit_offset` in `dst`, preserving any existing
    /// bits below `dst_bit_offset` in the initial byte.
    pub(super) fn new(dst: &'a mut [u8], dst_bit_offset: usize) -> Self {
        let dst_byte = dst_bit_offset >> 3;
        let sub = dst_bit_offset & 7;
        let acc = if sub == 0 {
            0
        } else {
            u64::from(dst[dst_byte] & ((1_u8 << sub) - 1))
        };
        Self {
            dst,
            dst_byte,
            acc,
            acc_bits: u32::try_from(sub).unwrap_or(0),
        }
    }

    /// Writes the full 64-bit accumulator to `dst` and advances `dst_byte` by 8.
    fn flush_word(&mut self) {
        self.dst[self.dst_byte..self.dst_byte + 8].copy_from_slice(&self.acc.to_le_bytes());
        self.dst_byte += 8;
    }

    /// Appends `count` copies of `value` (`true` -> `1`, `false` -> `0`).
    pub(super) fn push_repeated(&mut self, value: bool, count: u32) {
        let space = 64 - self.acc_bits;
        if count < space {
            if value {
                self.acc |= ((1_u64 << count) - 1) << self.acc_bits;
            }
            self.acc_bits += count;
            return;
        }
        if value {
            self.acc |= u64::MAX << self.acc_bits;
        }
        self.flush_word();
        let rem = count - space;
        let full_words = (rem >> 6) as usize;
        if full_words > 0 {
            let fill_byte = if value { 0xFF } else { 0x00 };
            write_repeated_words(self.dst, self.dst_byte, full_words, fill_byte);
            self.dst_byte += full_words * 8;
        }
        let tail = rem & 63;
        self.acc = if value { (1_u64 << tail) - 1 } else { 0 };
        self.acc_bits = tail;
    }

    /// Appends `count` (`1..=64`) right-aligned bits from `bits` (bits at and above
    /// `count` must be zero).
    fn push_word(&mut self, bits: u64, count: u32) {
        debug_assert!((1..=64).contains(&count));
        debug_assert_eq!(bits.checked_shr(count).unwrap_or(0), 0);

        self.acc |= bits << self.acc_bits;
        let total = self.acc_bits + count;
        if total >= 64 {
            self.flush_word();
            // The bits of `bits` that did not fit above the old `acc_bits`; none when
            // the accumulator was empty, where the shift would be by 64.
            self.acc = bits.checked_shr(64 - self.acc_bits).unwrap_or(0);
            self.acc_bits = total - 64;
        } else {
            self.acc_bits = total;
        }
    }

    /// Streams whole bytes into the accumulator, returning the number of set (`1`) bits.
    fn push_bytes(&mut self, bytes: &[u8]) -> u32 {
        let mut ones = 0_u32;
        let (chunks, remainder) = bytes.as_chunks::<8>();
        if !chunks.is_empty() {
            let byte_count = chunks.len() * 8;
            let (dst_words, _) =
                self.dst[self.dst_byte..self.dst_byte + byte_count].as_chunks_mut::<8>();
            if self.acc_bits == 0 {
                for (src_word, dst_word) in chunks.iter().zip(dst_words.iter_mut()) {
                    *dst_word = *src_word;
                    ones += u64::from_le_bytes(*src_word).count_ones();
                }
            } else {
                let shift = self.acc_bits;
                let inv_shift = 64 - shift;
                let mut acc = self.acc;
                for (src_word, dst_word) in chunks.iter().zip(dst_words.iter_mut()) {
                    let w = u64::from_le_bytes(*src_word);
                    let out = acc | (w << shift);
                    *dst_word = out.to_le_bytes();
                    acc = w >> inv_shift;
                    ones += w.count_ones();
                }
                self.acc = acc;
            }
            self.dst_byte += byte_count;
        }
        for &byte in remainder {
            self.push_word(u64::from(byte), 8);
            ones += byte.count_ones();
        }
        ones
    }

    /// Streams `bit_count` bits from `src[src_bit_offset..]` into the writer and returns
    /// the number of set (`1`) bits written.
    ///
    /// A span that fits in one 8-byte load from `src` (the common case for the short
    /// bit-packed runs between repeated runs) is pushed as a single word; longer spans,
    /// and spans within 8 bytes of the end of `src`, take the streaming path.
    ///
    /// Inlined so the writer stays in registers in the caller's run loop.
    #[inline]
    pub(super) fn push_bits(&mut self, src: &[u8], src_bit_offset: usize, bit_count: usize) -> u32 {
        if bit_count == 0 {
            return 0;
        }
        debug_assert!((src_bit_offset + bit_count).div_ceil(8) <= src.len());

        let src_byte = src_bit_offset >> 3;
        let src_sub = src_bit_offset & 7;
        if src_sub + bit_count <= 64
            && let Some(word) = src.get(src_byte..src_byte + 8)
        {
            let mut bytes = [0_u8; 8];
            bytes.copy_from_slice(word);
            let shifted = u64::from_le_bytes(bytes) >> src_sub;
            let bits = shifted & (u64::MAX >> (64 - bit_count));
            // `bit_count <= 64` from the branch condition.
            self.push_word(bits, u32::try_from(bit_count).unwrap_or(64));
            return bits.count_ones();
        }
        // The streaming path runs on a copy of the position so no out-of-line call takes
        // the address of `self`: that keeps `acc`, `acc_bits`, and `dst_byte` in
        // registers across the caller's run loop.
        let mut streaming = BitWriter {
            dst: &mut *self.dst,
            dst_byte: self.dst_byte,
            acc: self.acc,
            acc_bits: self.acc_bits,
        };
        let ones = streaming.push_bits_streaming(src, src_bit_offset, bit_count);
        let (dst_byte, acc, acc_bits) = (streaming.dst_byte, streaming.acc, streaming.acc_bits);
        self.dst_byte = dst_byte;
        self.acc = acc;
        self.acc_bits = acc_bits;
        ones
    }

    /// The general path of [`Self::push_bits`]: aligns `src` to a byte, streams whole
    /// words and bytes, then the trailing bits.
    ///
    /// Kept out of line so [`Self::push_bits`] stays small enough to inline.
    #[inline(never)]
    fn push_bits_streaming(
        &mut self,
        src: &[u8],
        mut src_bit_offset: usize,
        mut remaining: usize,
    ) -> u32 {
        let mut ones = 0_u32;

        // Align `src` to a byte boundary so the bulk path streams whole bytes and words.
        let src_sub = src_bit_offset & 7;
        if src_sub != 0 {
            let take = (8 - src_sub).min(remaining);
            let mask = (1_u8 << take) - 1;
            let bits = (src[src_bit_offset >> 3] >> src_sub) & mask;
            self.push_word(u64::from(bits), u32::try_from(take).unwrap_or(0));
            ones += bits.count_ones();
            src_bit_offset += take;
            remaining -= take;
            if remaining == 0 {
                return ones;
            }
        }

        debug_assert_eq!(src_bit_offset & 7, 0);
        let src_byte = src_bit_offset >> 3;
        let full_bytes = remaining >> 3;
        if full_bytes > 0 {
            ones += self.push_bytes(&src[src_byte..src_byte + full_bytes]);
        }

        let tail_bits = remaining & 7;
        if tail_bits != 0 {
            let mask = (1_u8 << tail_bits) - 1;
            let bits = src[src_byte + full_bytes] & mask;
            self.push_word(u64::from(bits), u32::try_from(tail_bits).unwrap_or(0));
            ones += bits.count_ones();
        }
        ones
    }

    /// Flushes any remaining pending bits to `dst`, clearing unused high bits in the
    /// final partial byte.
    pub(super) fn finish(mut self) {
        while self.acc_bits >= 8 {
            self.dst[self.dst_byte] = (self.acc & 0xFF) as u8;
            self.dst_byte += 1;
            self.acc >>= 8;
            self.acc_bits -= 8;
        }
        if self.acc_bits > 0 {
            self.dst[self.dst_byte] = (self.acc & 0xFF) as u8;
        }
    }
}

/// Counts the number of set (`1`) bits in `bytes`.
#[must_use]
fn count_ones_bytes(bytes: &[u8]) -> u32 {
    let (chunks, remainder) = bytes.as_chunks::<8>();
    let mut ones = 0_u32;
    for chunk in chunks {
        ones += u64::from_le_bytes(*chunk).count_ones();
    }
    for &byte in remainder {
        ones += byte.count_ones();
    }
    ones
}

/// Counts the number of set (`1`) bits in `src` over the bit range
/// `[src_bit_offset .. src_bit_offset + bit_count]`.
///
/// # Panics
///
/// Panics if `src` does not hold `(src_bit_offset + bit_count).div_ceil(8)` bytes.
#[must_use]
pub fn count_ones_bits(src: &[u8], src_bit_offset: usize, bit_count: usize) -> u32 {
    if bit_count == 0 {
        return 0;
    }
    let end_bit_total = src_bit_offset + bit_count;
    assert!(end_bit_total.div_ceil(8) <= src.len());

    let start_byte = src_bit_offset >> 3;
    let start_bit = src_bit_offset & 7;
    let end_byte = end_bit_total >> 3;
    let end_bit = end_bit_total & 7;

    if start_byte == end_byte {
        let mask = ((1_u8 << bit_count) - 1) << start_bit;
        return (src[start_byte] & mask).count_ones();
    }

    let mut ones = 0_u32;
    let full_start = if start_bit != 0 {
        let high_mask = !((1_u8 << start_bit) - 1);
        ones += (src[start_byte] & high_mask).count_ones();
        start_byte + 1
    } else {
        start_byte
    };
    ones += count_ones_bytes(&src[full_start..end_byte]);
    if end_bit != 0 {
        let low_mask = (1_u8 << end_bit) - 1;
        ones += (src[end_byte] & low_mask).count_ones();
    }
    ones
}

/// Fills `[dst_bit_offset .. dst_bit_offset + bit_count]` in `dst` with `value`
/// (`true` -> `1`, `false` -> `0`).
///
/// # Panics
///
/// Panics if `dst` does not hold `(dst_bit_offset + bit_count).div_ceil(8)` bytes.
pub fn fill_bits(dst: &mut [u8], dst_bit_offset: usize, bit_count: usize, value: bool) {
    if bit_count == 0 {
        return;
    }
    let end_bit_total = dst_bit_offset + bit_count;
    assert!(end_bit_total.div_ceil(8) <= dst.len());

    let fill_byte = if value { 0xFF_u8 } else { 0x00_u8 };
    let start_byte = dst_bit_offset >> 3;
    let start_bit = dst_bit_offset & 7;
    let end_byte = end_bit_total >> 3;
    let end_bit = end_bit_total & 7;

    if start_byte == end_byte {
        let low_mask = (1_u8 << start_bit) - 1;
        let write_mask = ((1_u8 << bit_count) - 1) << start_bit;
        dst[start_byte] = (dst[start_byte] & low_mask) | (fill_byte & write_mask);
        return;
    }

    let full_start = if start_bit != 0 {
        let low_mask = (1_u8 << start_bit) - 1;
        dst[start_byte] = (dst[start_byte] & low_mask) | (fill_byte & !low_mask);
        start_byte + 1
    } else {
        start_byte
    };
    if full_start < end_byte {
        dst[full_start..end_byte].fill(fill_byte);
    }
    if end_bit != 0 {
        let low_mask = (1_u8 << end_bit) - 1;
        dst[end_byte] = fill_byte & low_mask;
    }
}

/// Copies `bit_count` bits from `src[src_bit_offset..]` to `dst[dst_bit_offset..]` and
/// returns the number of set (`1`) bits copied.
///
/// # Panics
///
/// Panics if `src` or `dst` does not hold the bytes required for their bit ranges.
#[cfg(any(test, feature = "internals"))]
#[must_use]
pub fn copy_bits_and_count_ones(
    src: &[u8],
    src_bit_offset: usize,
    dst: &mut [u8],
    dst_bit_offset: usize,
    bit_count: usize,
) -> u32 {
    if bit_count == 0 {
        return 0;
    }
    assert!((src_bit_offset + bit_count).div_ceil(8) <= src.len());
    assert!((dst_bit_offset + bit_count).div_ceil(8) <= dst.len());

    let mut writer = BitWriter::new(dst, dst_bit_offset);
    let ones = writer.push_bits(src, src_bit_offset, bit_count);
    writer.finish();
    ones
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    fn bit_at(bytes: &[u8], bit_index: usize) -> bool {
        (bytes[bit_index >> 3] >> (bit_index & 7)) & 1 != 0
    }

    #[test]
    fn fill_bits_preserves_prefix_and_sets_range() {
        for start in 0_usize..24 {
            for count in 0_usize..300 {
                let len = (start + count).div_ceil(8).max(4);
                for value in [false, true] {
                    let mut dst = vec![0xA5_u8; len];
                    let before = dst.clone();
                    fill_bits(&mut dst, start, count, value);
                    for i in 0..start {
                        assert_eq!(
                            bit_at(&dst, i),
                            bit_at(&before, i),
                            "prefix bit {i} (start={start}, count={count}, value={value})"
                        );
                    }
                    for i in start..start + count {
                        assert_eq!(
                            bit_at(&dst, i),
                            value,
                            "written bit {i} (start={start}, count={count}, value={value})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn copy_bits_and_count_ones_matches_bit_by_bit_for_all_alignments() {
        let src: Vec<u8> = (0_u8..48)
            .map(|i| i.wrapping_mul(73).wrapping_add(19))
            .collect();
        for src_off in 0_usize..16 {
            for dst_off in 0_usize..16 {
                for count in [
                    0, 1, 2, 3, 7, 8, 9, 15, 16, 56, 57, 63, 64, 65, 127, 128, 129, 137, 256,
                ] {
                    let src_len = (src_off + count).div_ceil(8);
                    let src_slice = &src[..src_len];
                    let dst_len = (dst_off + count).div_ceil(8);
                    let mut dst = vec![0x5A_u8; dst_len];
                    let before = dst.clone();

                    let ones =
                        copy_bits_and_count_ones(src_slice, src_off, &mut dst, dst_off, count);
                    let expected_ones = count_ones_bits(src_slice, src_off, count);
                    assert_eq!(ones, expected_ones);

                    let mut manual_ones = 0_u32;
                    for i in 0..dst_off {
                        assert_eq!(
                            bit_at(&dst, i),
                            bit_at(&before, i),
                            "prefix bit {i} (src_off={src_off}, dst_off={dst_off}, count={count})"
                        );
                    }
                    for i in 0..count {
                        let expected = bit_at(src_slice, src_off + i);
                        if expected {
                            manual_ones += 1;
                        }
                        assert_eq!(
                            bit_at(&dst, dst_off + i),
                            expected,
                            "bit {i} (src_off={src_off}, dst_off={dst_off}, count={count})"
                        );
                    }
                    // Unused high bits in the final partial byte are cleared when count > 0.
                    if count > 0 {
                        for i in (dst_off + count)..(dst_len * 8) {
                            assert!(
                                !bit_at(&dst, i),
                                "tail bit {i} (src_off={src_off}, dst_off={dst_off}, count={count})"
                            );
                        }
                    }
                    assert_eq!(ones, manual_ones);
                }
            }
        }
    }

    #[test]
    fn bit_writer_interleaves_repeated_and_bit_slices_across_word_boundaries() {
        let src: Vec<u8> = (0_u8..40)
            .map(|i| i.wrapping_mul(131).wrapping_add(7))
            .collect();
        // Mix short repeated runs, multi-word repeated runs, small bit slices, and
        // multi-word bit slices across all initial destination bit offsets.
        let ops: &[(bool, usize, usize)] = &[
            (true, 1, 3),    // repeated true, 3 bits
            (false, 5, 67),  // push_bits(src, 5, 67)
            (true, 0, 129),  // repeated false, 129 bits
            (false, 0, 136), // push_bits(src, 0, 136) — 17 bytes
            (true, 1, 64),   // repeated true, 64 bits
            (false, 7, 1),   // push_bits(src, 7, 1)
            (true, 0, 7),    // repeated false, 7 bits
            (false, 3, 57),  // push_bits(src, 3, 57)
        ];
        let total_bits: usize = ops.iter().map(|&(_, _, c)| c).sum();

        for dst_off in 0_usize..16 {
            let dst_len = (dst_off + total_bits).div_ceil(8);
            let mut dst = vec![0xA5_u8; dst_len];
            let before = dst.clone();

            let mut expected = Vec::with_capacity(total_bits);
            let mut writer = BitWriter::new(&mut dst, dst_off);
            let mut ones = 0_u32;
            for &(is_rep, a, count) in ops {
                if is_rep {
                    let value = a != 0;
                    let count_u32 = u32::try_from(count).unwrap();
                    writer.push_repeated(value, count_u32);
                    if value {
                        ones += count_u32;
                    }
                    expected.extend(std::iter::repeat_n(value, count));
                } else {
                    ones += writer.push_bits(&src, a, count);
                    for i in 0..count {
                        expected.push(bit_at(&src, a + i));
                    }
                }
            }
            writer.finish();

            let expected_ones: u32 = expected.iter().map(|&b| u32::from(b)).sum();
            assert_eq!(ones, expected_ones);
            for i in 0..dst_off {
                assert_eq!(bit_at(&dst, i), bit_at(&before, i));
            }
            for (i, &want) in expected.iter().enumerate() {
                assert_eq!(bit_at(&dst, dst_off + i), want, "dst_off={dst_off} i={i}");
            }
            for i in (dst_off + total_bits)..(dst_len * 8) {
                assert!(!bit_at(&dst, i), "dst_off={dst_off} tail i={i}");
            }
        }
    }

    proptest! {
        #[test]
        fn copy_and_count_match_naive(
            src in prop::collection::vec(any::<u8>(), 1..64),
            dst_init in prop::collection::vec(any::<u8>(), 64..128),
            src_off in 0_usize..32,
            dst_off in 0_usize..32,
            count in 0_usize..256,
        ) {
            let max_src = src.len() * 8;
            let max_dst = dst_init.len() * 8;
            if src_off <= max_src && dst_off <= max_dst {
                let count = count.min(max_src - src_off).min(max_dst - dst_off);
                let src_exact = &src[..(src_off + count).div_ceil(8)];
                let mut dst = dst_init[..(dst_off + count).div_ceil(8)].to_vec();
                let ones = copy_bits_and_count_ones(src_exact, src_off, &mut dst, dst_off, count);
                prop_assert_eq!(ones, count_ones_bits(src_exact, src_off, count));
                let mut manual = 0_u32;
                for i in 0..dst_off {
                    prop_assert_eq!(bit_at(&dst, i), bit_at(&dst_init, i));
                }
                for i in 0..count {
                    let expected = bit_at(src_exact, src_off + i);
                    manual += u32::from(expected);
                    prop_assert_eq!(bit_at(&dst, dst_off + i), expected);
                }
                prop_assert_eq!(ones, manual);
            }
        }
    }
}
