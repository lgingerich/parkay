//! Borrow-free 64-bit register accumulator for streaming bits into a bitmap
//! ([`BitCursor`]) and single-word bit writes ([`write_word_bits`]).

use super::{BIT_COUNT_MAX, bits_at_end};

/// Writes `full_words` 8-byte words filled with `fill_byte` into
/// `dst[dst_byte..dst_byte + full_words * 8]`.
fn write_repeated_words(dst: &mut [u8], dst_byte: usize, full_words: usize, fill_byte: u8) {
    // Note: a `memset` call, 25% of `bool_rle_runs` in a profile. A loop of word stores
    // for short runs compiles to the same call, and four separate stores, each behind a
    // branch on the count, measured slower (+8.7% on `bool_rle_runs`, +6.7% on
    // `int32_nullable_dense`): the branches on random run lengths mispredict where
    // `memset`'s do not.
    dst[dst_byte..dst_byte + full_words * 8].fill(fill_byte);
}

/// Borrow-free 64-bit register accumulator for streaming bits into a bitmap: the one
/// bit-writing engine behind every fill, copy, and run-by-run write.
///
/// It packs repeated runs and bit slices into aligned 64-bit stores; only the whole words
/// inside a long repeated run are a `memset`. Holding no borrow of the bitmap lets
/// callers keep a small stack array of cursors across a batch (one per bitmap) without
/// heap allocation or per-block setup.
///
/// A write keeps the bits before its start, clears the bits after its end in its last
/// byte to `0`, and leaves every later byte alone. It writes whole bytes, never
/// read-modify-write past its end, because bits are appended in order: nothing is past
/// the end yet. This is Arrow C++'s `FirstTimeBitmapWriter` contract (Parquet C++ builds
/// list validity with it), and the cleared bits keep arrow-rs's `BooleanBufferBuilder`
/// invariant that a bitmap's bits past its length are `0`. Arrow's format leaves those
/// bits unspecified, so readers must not depend on them, but some arrow-rs builders `OR`
/// into the last byte and rely on them being `0`. A caller that needs the bits after a
/// write kept must save and restore them itself.
#[derive(Debug, Default)]
pub(crate) struct BitCursor {
    dst_byte: usize,
    /// Pending bits in `[0..acc_bits)`, with all bits `>= acc_bits` guaranteed zero.
    acc: u64,
    /// Number of pending bits in `acc` (`0..64`).
    acc_bits: u32,
}

impl BitCursor {
    /// An empty cursor at byte 0 with no pending bits, for stack array initialization
    /// (`[const { BitCursor::EMPTY }; N]`) and temporary swaps.
    pub(crate) const EMPTY: Self = Self {
        dst_byte: 0,
        acc: 0,
        acc_bits: 0,
    };

    /// Creates a cursor positioned at `dst_bit_offset` in `dst`, preserving any existing
    /// bits below `dst_bit_offset` in the initial byte.
    #[inline]
    pub(crate) fn new(dst: &[u8], dst_bit_offset: usize) -> Self {
        let dst_byte = dst_bit_offset >> 3;
        let sub = dst_bit_offset & 7;
        let acc = if sub == 0 {
            0
        } else {
            u64::from(dst[dst_byte] & ((1_u8 << sub) - 1))
        };
        Self {
            dst_byte,
            acc,
            acc_bits: u32::try_from(sub).unwrap_or(0),
        }
    }

    /// Writes the full 64-bit accumulator to `dst` and advances `dst_byte` by 8.
    #[inline]
    fn flush_word(&mut self, dst: &mut [u8]) {
        dst[self.dst_byte..self.dst_byte + 8].copy_from_slice(&self.acc.to_le_bytes());
        self.dst_byte += 8;
    }

    /// Appends `count` copies of `value` (`true` -> `1`, `false` -> `0`) into `dst`.
    ///
    /// Always inlined: with `fill_bits` as a second caller, LLVM stopped inlining it into
    /// the RLE run loops, and the call per run cost `bool_rle_runs/read` 17%.
    #[inline(always)]
    pub(crate) fn push_repeated(&mut self, dst: &mut [u8], value: bool, count: u32) {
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
        self.flush_word(dst);
        let rem = count - space;
        let full_words = (rem >> 6) as usize;
        if full_words > 0 {
            let fill_byte = if value { 0xFF } else { 0x00 };
            write_repeated_words(dst, self.dst_byte, full_words, fill_byte);
            self.dst_byte += full_words * 8;
        }
        let tail = rem & 63;
        self.acc = if value { (1_u64 << tail) - 1 } else { 0 };
        self.acc_bits = tail;
    }

    /// Appends `count` (`1..=64`) right-aligned bits from `bits` (bits at and above
    /// `count` must be zero) into `dst`.
    #[inline]
    pub(crate) fn push_word(&mut self, dst: &mut [u8], bits: u64, count: u32) {
        debug_assert!((1..=64).contains(&count));
        debug_assert_eq!(bits.checked_shr(count).unwrap_or(0), 0);

        self.acc |= bits << self.acc_bits;
        let total = self.acc_bits + count;
        if total >= 64 {
            self.flush_word(dst);
            // The bits of `bits` that did not fit above the old `acc_bits`; none when
            // the accumulator was empty, where the shift would be by 64.
            self.acc = bits.checked_shr(64 - self.acc_bits).unwrap_or(0);
            self.acc_bits = total - 64;
        } else {
            self.acc_bits = total;
        }
    }

    /// Flushes any remaining pending bits to `dst`, clearing unused high bits in the
    /// final partial byte.
    #[inline]
    pub(crate) fn finish(mut self, dst: &mut [u8]) {
        while self.acc_bits >= 8 {
            dst[self.dst_byte] = (self.acc & 0xFF) as u8;
            self.dst_byte += 1;
            self.acc >>= 8;
            self.acc_bits -= 8;
        }
        if self.acc_bits > 0 {
            dst[self.dst_byte] = (self.acc & 0xFF) as u8;
        }
    }
}

impl BitCursor {
    /// Streams `bit_count` bits from `src[src_bit_offset..]` into `dst` and returns the
    /// number of set (`1`) bits written when `COUNT_ONES` (and `0` otherwise): validity
    /// needs the count, values do not.
    ///
    /// A span that fits in one 8-byte load from `src` (the common case for short
    /// bit-packed runs between repeated runs) is pushed as a single word; longer spans,
    /// and spans within 8 bytes of the end of `src`, take the out-of-line streaming path.
    ///
    /// Inlined so the cursor stays in registers in the caller's run loop.
    ///
    /// # Panics
    ///
    /// Panics if `COUNT_ONES` is `true` and `bit_count > u32::MAX as usize`.
    #[inline]
    pub(crate) fn push_bits<const COUNT_ONES: bool>(
        &mut self,
        dst: &mut [u8],
        src: &[u8],
        src_bit_offset: usize,
        bit_count: usize,
    ) -> u32 {
        if bit_count == 0 {
            return 0;
        }
        debug_assert!((src_bit_offset + bit_count).div_ceil(8) <= src.len());
        debug_assert!(!COUNT_ONES || bit_count <= BIT_COUNT_MAX);

        let src_byte = src_bit_offset >> 3;
        let src_sub = src_bit_offset & 7;
        if src_sub + bit_count <= 64
            && let Some(word) = src.get(src_byte..).and_then(<[u8]>::first_chunk::<8>)
        {
            let shifted = u64::from_le_bytes(*word) >> src_sub;
            let bits = shifted & (u64::MAX >> (64 - bit_count));
            // `bit_count <= 64` from the branch condition.
            self.push_word(dst, bits, u32::try_from(bit_count).unwrap_or(64));
            return if COUNT_ONES { bits.count_ones() } else { 0 };
        }
        // The streaming path runs on a moved-out cursor so no out-of-line call takes
        // the address of `self`: that keeps `acc`, `acc_bits`, and `dst_byte` in
        // registers across the caller's run loop.
        let mut streaming = std::mem::replace(self, Self::EMPTY);
        let ones = streaming.push_bits_streaming::<COUNT_ONES>(dst, src, src_bit_offset, bit_count);
        *self = streaming;
        ones
    }

    /// General path of [`Self::push_bits`]: aligns `src` to a byte, streams 8-byte words,
    /// then pushes the remaining `1..=63` bits in one 8-byte load.
    ///
    /// Kept out of line so [`Self::push_bits`] stays small enough to inline.
    #[inline(never)]
    fn push_bits_streaming<const COUNT_ONES: bool>(
        &mut self,
        dst: &mut [u8],
        src: &[u8],
        mut src_bit_offset: usize,
        mut remaining: usize,
    ) -> u32 {
        if COUNT_ONES {
            assert!(remaining <= BIT_COUNT_MAX);
        }
        let mut ones = 0_u32;

        // Align `src` to a byte boundary so the bulk path streams whole 8-byte words.
        let src_sub = src_bit_offset & 7;
        if src_sub != 0 {
            let take = (8 - src_sub).min(remaining);
            let mask = (1_u8 << take) - 1;
            let bits = (src[src_bit_offset >> 3] >> src_sub) & mask;
            self.push_word(dst, u64::from(bits), u32::try_from(take).unwrap_or(0));
            if COUNT_ONES {
                ones += bits.count_ones();
            }
            src_bit_offset += take;
            remaining -= take;
            if remaining == 0 {
                return ones;
            }
        }

        debug_assert_eq!(src_bit_offset & 7, 0);
        let src_byte = src_bit_offset >> 3;
        let full_words = remaining >> 6;
        let word_bytes = full_words * 8;
        if full_words > 0 {
            let (chunks, _) = src[src_byte..src_byte + word_bytes].as_chunks::<8>();
            let (dst_words, _) =
                dst[self.dst_byte..self.dst_byte + word_bytes].as_chunks_mut::<8>();
            if self.acc_bits == 0 {
                for (src_word, dst_word) in chunks.iter().zip(dst_words.iter_mut()) {
                    *dst_word = *src_word;
                    if COUNT_ONES {
                        ones += u64::from_le_bytes(*src_word).count_ones();
                    }
                }
            } else {
                let shift = self.acc_bits;
                let inv_shift = 64 - shift;
                // Each word after the first is made from two source words loaded afresh,
                // not from a value carried from the word before, so the loop has no
                // dependency from one pass to the next and vectorizes on long copies
                // (e.g., PLAIN `bool/read` across unaligned page boundaries).
                let first = u64::from_le_bytes(chunks[0]);
                dst_words[0] = (self.acc | (first << shift)).to_le_bytes();
                if COUNT_ONES {
                    ones += first.count_ones();
                }
                for (pair, dst_word) in chunks.windows(2).zip(dst_words[1..].iter_mut()) {
                    let low = u64::from_le_bytes(pair[0]);
                    let high = u64::from_le_bytes(pair[1]);
                    *dst_word = ((high << shift) | (low >> inv_shift)).to_le_bytes();
                    if COUNT_ONES {
                        ones += high.count_ones();
                    }
                }
                self.acc = u64::from_le_bytes(chunks[chunks.len() - 1]) >> inv_shift;
            }
            self.dst_byte += word_bytes;
        }

        let rem_bits = remaining & 63;
        if rem_bits != 0 {
            let rem_src = &src[src_byte + word_bytes..];
            let raw = match rem_src.first_chunk::<8>() {
                Some(chunk) => u64::from_le_bytes(*chunk),
                None => bits_at_end(rem_src),
            };
            let word = raw & (u64::MAX >> (64 - rem_bits));
            // `rem_bits` is in `1..=63`.
            self.push_word(dst, word, u32::try_from(rem_bits).unwrap_or(0));
            if COUNT_ONES {
                ones += word.count_ones();
            }
        }
        ones
    }
}

/// Writes `count` (`1..=64`) right-aligned bits from `bits` into `dst` starting at
/// `dst_bit_offset`, preserving bits strictly below `dst_bit_offset` in the first
/// touched byte and clearing unused high bits in the last partial byte.
///
/// Preconditions (checked by `debug_assert!` so hot level loops pay no extra branch):
/// `count` is in `1..=64`, bits at and above `count` in `bits` are zero, and `dst` holds
/// at least `(dst_bit_offset + count as usize).div_ceil(8)` bytes.
#[inline(always)]
pub(crate) fn write_word_bits(dst: &mut [u8], dst_bit_offset: usize, bits: u64, count: u32) {
    debug_assert!((1..=64).contains(&count));
    debug_assert!((dst_bit_offset + count as usize).div_ceil(8) <= dst.len());
    let mut cursor = BitCursor::new(dst, dst_bit_offset);
    cursor.push_word(dst, bits, count);
    cursor.finish(dst);
}
