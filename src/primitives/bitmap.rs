//! Bit-level operations on LSB-first bitmaps: copies, fills, popcounts, a register
//! accumulator for streaming bits in ([`BitCursor`]), and SWAR byte-threshold masks.
//! Callers use them for validity bitmaps and packed booleans alike.
//!
//! Every write operation preserves bits strictly below `dst_bit_offset` in the first
//! touched byte, overwrites `[dst_bit_offset .. dst_bit_offset + bit_count]`, and clears
//! unused high bits above the written range in the last touched byte when that byte is
//! partial.

/// Maximum bit count whose popcount is guaranteed to fit in a `u32`.
const BIT_COUNT_MAX: usize = u32::MAX as usize;

/// Bits read from `bytes`, from bit `bit_offset` on, least significant bit first.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Bits<'a> {
    pub(crate) bytes: &'a [u8],
    pub(crate) bit_offset: usize,
}

/// Bits written into `bytes`, from bit `bit_offset` on, least significant bit first. The
/// bits below `bit_offset` are kept.
#[derive(Debug)]
pub(crate) struct BitsMut<'a> {
    pub(crate) bytes: &'a mut [u8],
    pub(crate) bit_offset: usize,
}

/// A run of mask bits (LSB first) with its count of set bits known: the validity of one
/// batch's rows, to callers that spread dense values by it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BitMaskSlice<'a> {
    /// LSB-first mask bytes.
    pub(crate) bytes: &'a [u8],
    /// Starting bit index inside `bytes`.
    pub(crate) bit_offset: usize,
    /// Number of set (`1`) bits in the slice's bits from `bit_offset`.
    pub(crate) ones_count: u32,
}

/// Bits of the word [`bits_at`] returns that always hold the slice's bits: a load of 8
/// bytes shifted down by at most 7 bits.
pub(crate) const BITS_AT_WINDOW: usize = 56;

/// The bits of `bytes` from bit `bit` onward, in the low bits of a word. The low
/// [`BITS_AT_WINDOW`] are `bytes`'s, read as `0` past its end, so a borrowed slice needs
/// no padding.
///
/// `bit >> 3` must be at most `bytes.len()`.
#[inline]
pub(crate) fn bits_at(bytes: &[u8], bit: usize) -> u64 {
    let rest = &bytes[bit >> 3..];
    let word = match rest.first_chunk::<8>() {
        Some(word) => u64::from_le_bytes(*word),
        None => bits_at_end(rest),
    };
    word >> (bit & 7)
}

/// The last bytes of a slice, fewer than 8, as the low bytes of a word.
///
/// Kept out of line and cold: it runs only in the last word of a slice, and inlined its
/// copy call made the loops that call [`bits_at`] spill their pointers every pass.
#[cold]
#[inline(never)]
fn bits_at_end(rest: &[u8]) -> u64 {
    let mut word = [0_u8; 8];
    word[..rest.len()].copy_from_slice(rest);
    u64::from_le_bytes(word)
}

/// Copies `bit_count` bits from `src` into `dst`, shifting them to `dst`'s bit offset.
/// The bits after the copy in its last byte become `0` ([`BitCursor`]).
///
/// # Panics
///
/// Panics if `src` or `dst` does not hold `bit_count` bits from its offset.
pub(crate) fn copy_bits(src: Bits<'_>, dst: BitsMut<'_>, bit_count: usize) {
    if bit_count == 0 {
        return;
    }
    let BitsMut { bytes, bit_offset } = dst;
    assert!((src.bit_offset + bit_count).div_ceil(8) <= src.bytes.len());
    assert!((bit_offset + bit_count).div_ceil(8) <= bytes.len());
    let mut cursor = BitCursor::new(bytes, bit_offset);
    cursor.push_bits::<false>(bytes, src.bytes, src.bit_offset, bit_count);
    cursor.finish(bytes);
}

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
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct BitCursor {
    dst_byte: usize,
    /// Pending bits in `[0..acc_bits)`, with all bits `>= acc_bits` guaranteed zero.
    acc: u64,
    /// Number of pending bits in `acc` (`0..64`).
    acc_bits: u32,
}

impl BitCursor {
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
        // The streaming path runs on a copy of the cursor so no out-of-line call takes
        // the address of `self`: that keeps `acc`, `acc_bits`, and `dst_byte` in
        // registers across the caller's run loop.
        let mut streaming = *self;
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

/// Packs 8 unsigned comparisons `chunk[i] >= threshold` into one LSB-first mask byte.
///
/// `low_threshold` must be `u64::from(threshold & 0x7F) * 0x0101_0101_0101_0101`, and
/// `THRESHOLD_HIGH` must equal `threshold >= 128`.
///
/// Subtracting `threshold & 0x7F` from `(word | 0x80..80)` stays in `[1, 255]` per lane
/// (so borrows never cross lanes) and leaves bit 7 set iff `(byte & 0x7F) >= (threshold &
/// 0x7F)`. Combining with bit 7 of `word` (`|` for `threshold < 128`, `&` for `>= 128`)
/// resolves the full `0..=255` unsigned comparison, and multiplying by `GATHER_MUL` packs
/// bits `7, 15, ..., 63` into bits `56..64` with zero bit collisions.
#[inline]
fn bytes_ge_mask_8<const THRESHOLD_HIGH: bool>(chunk: [u8; 8], low_threshold: u64) -> u8 {
    const HIGH_BITS: u64 = 0x8080_8080_8080_8080;
    const GATHER_MUL: u64 = 0x0002_0408_1020_4081;

    let word = u64::from_le_bytes(chunk);
    let diff = (word | HIGH_BITS).wrapping_sub(low_threshold);
    let ge_high = if THRESHOLD_HIGH {
        (word & diff) & HIGH_BITS
    } else {
        (word | diff) & HIGH_BITS
    };
    (ge_high.wrapping_mul(GATHER_MUL) >> 56) as u8
}

/// Packs 64 comparisons `values[i] >= threshold` into an LSB-first `u64` mask.
///
/// Always inlined: called per 64 levels in the nested-level loops, which LLVM otherwise
/// leaves calling it.
#[inline(always)]
pub(crate) fn bytes_ge_mask_64(values: &[u8; 64], threshold: u8) -> u64 {
    const LANE_ONES: u64 = 0x0101_0101_0101_0101;

    let low_threshold = u64::from(threshold & 0x7F) * LANE_ONES;
    let mut mask_bytes = [0_u8; 8];
    let (chunks, _) = values.as_chunks::<8>();
    if threshold < 128 {
        for (chunk, out) in chunks.iter().zip(mask_bytes.iter_mut()) {
            *out = bytes_ge_mask_8::<false>(*chunk, low_threshold);
        }
    } else {
        for (chunk, out) in chunks.iter().zip(mask_bytes.iter_mut()) {
            *out = bytes_ge_mask_8::<true>(*chunk, low_threshold);
        }
    }
    u64::from_le_bytes(mask_bytes)
}

/// Packs `values.len()` (`<= 64`) comparisons `values[i] >= threshold` into the low bits
/// of an LSB-first `u64` mask (bits at and above `values.len()` are zero).
#[inline]
pub(crate) fn bytes_ge_mask_tail(values: &[u8], threshold: u8) -> u64 {
    const LANE_ONES: u64 = 0x0101_0101_0101_0101;

    debug_assert!(values.len() <= 64);
    let (chunks, remainder) = values.as_chunks::<8>();
    let mut mask_bytes = [0_u8; 8];
    if !chunks.is_empty() {
        let low_threshold = u64::from(threshold & 0x7F) * LANE_ONES;
        if threshold < 128 {
            for (chunk, out) in chunks.iter().zip(mask_bytes.iter_mut()) {
                *out = bytes_ge_mask_8::<false>(*chunk, low_threshold);
            }
        } else {
            for (chunk, out) in chunks.iter().zip(mask_bytes.iter_mut()) {
                *out = bytes_ge_mask_8::<true>(*chunk, low_threshold);
            }
        }
    }
    if !remainder.is_empty() {
        let mut last = 0_u8;
        for (bit, &value) in remainder.iter().enumerate() {
            last |= u8::from(value >= threshold) << bit;
        }
        mask_bytes[chunks.len()] = last;
    }
    u64::from_le_bytes(mask_bytes)
}

/// The position of the set bit of `mask` with exactly `rank` set bits below it (the
/// `rank`-th set bit, counted from 0 at the least significant end), or 64 when `mask` has
/// `rank` or fewer set bits.
///
/// With one set bit an item and room for `rank` more items, the result is where to cut:
/// the bits below it are the items that fit, at most `rank` of them, and 64 means every
/// set bit fits.
#[inline]
#[must_use]
pub(crate) fn select_bit(mask: u64, rank: u32) -> u32 {
    if rank >= mask.count_ones() {
        return 64;
    }
    // A binary search on the set bits of the low half of a window that halves each pass:
    // six passes whatever the mask, where clearing the lowest set bit `rank` times would
    // loop up to 63 times on a dense mask.
    // Note: under a profile, try BMI2 `pdep(1 << rank, mask).trailing_zeros()` where the
    // target has a fast `pdep`, or a byte-wise popcount prefix (a multiply) followed by a
    // select inside one byte.
    let mut rank_left = rank;
    let mut position = 0_u32;
    let mut width = 32_u32;
    // Bounded: `width` halves from 32 to 1, six passes. The window `position..position +
    // 2 * width` always holds the bit sought and stays inside the word.
    while width > 0 {
        let low_count = ((mask >> position) & ((1_u64 << width) - 1)).count_ones();
        if rank_left >= low_count {
            rank_left -= low_count;
            position += width;
        }
        width >>= 1;
    }
    debug_assert_eq!(rank_left, 0);
    debug_assert!(position < 64);
    position
}

/// The bit index (relative to `bit_offset`) of the `rank`-th set (`1`) bit (0-indexed)
/// among the `bit_count` bits of `bytes` starting at `bit_offset`, or `bit_count` if
/// fewer than `rank + 1` set bits exist in that range.
///
/// # Panics
///
/// Panics if `bytes` does not hold `(bit_offset + bit_count).div_ceil(8)` bytes.
#[must_use]
pub(crate) fn select_nth_one(
    bytes: &[u8],
    bit_offset: usize,
    bit_count: usize,
    rank: usize,
) -> usize {
    if bit_count == 0 {
        return 0;
    }
    assert!((bit_offset + bit_count).div_ceil(8) <= bytes.len());
    if rank >= bit_count {
        return bit_count;
    }
    let mut remaining_rank = rank;
    let mut pos = 0_usize;
    // Bounded: every pass advances `pos` by at least 1 (up to `BITS_AT_WINDOW`).
    while pos < bit_count {
        let window_bits = (bit_count - pos).min(BITS_AT_WINDOW);
        let window_mask = u64::MAX >> (64 - window_bits);
        let word = bits_at(bytes, bit_offset + pos) & window_mask;
        let ones = word.count_ones() as usize;
        if remaining_rank < ones {
            // `remaining_rank < ones <= 56`, so `u32` conversion is exact.
            let bit = select_bit(word, u32::try_from(remaining_rank).unwrap_or(0)) as usize;
            debug_assert!(bit < window_bits);
            return pos + bit;
        }
        remaining_rank -= ones;
        pos += window_bits;
    }
    bit_count
}

/// The bits of `bits` at the positions set in `mask`, packed together from bit 0 in
/// order: a branch-free software `pext` (Hacker's Delight 7-4). Bits of the result at and
/// above `mask.count_ones()` are 0.
#[inline]
#[must_use]
pub(crate) fn compress_bits(bits: u64, mut mask: u64) -> u64 {
    if mask == u64::MAX {
        return bits;
    }
    let mut x = bits & mask;
    let mut mk = !mask << 1;
    for i in 0_u32..6 {
        let mut mp = mk ^ (mk << 1);
        mp ^= mp << 2;
        mp ^= mp << 4;
        mp ^= mp << 8;
        mp ^= mp << 16;
        mp ^= mp << 32;
        let mv = mp & mask;
        mask = (mask ^ mv) | (mv >> (1_u32 << i));
        let t = x & mv;
        x = (x ^ t) | (t >> (1_u32 << i));
        mk &= !mp;
    }
    x
}

/// Counts the number of set (`1`) bits in `bytes` using 8-byte chunks.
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
/// Panics if `bit_count > u32::MAX as usize` or if `src` does not hold
/// `(src_bit_offset + bit_count).div_ceil(8)` bytes.
#[must_use]
pub(crate) fn count_ones_bits(src: &[u8], src_bit_offset: usize, bit_count: usize) -> u32 {
    if bit_count == 0 {
        return 0;
    }
    assert!(bit_count <= BIT_COUNT_MAX);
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
/// (`true` -> `1`, `false` -> `0`). The bits after the range in its last byte become `0`
/// ([`BitCursor`]).
///
/// # Panics
///
/// Panics if `dst` does not hold `(dst_bit_offset + bit_count).div_ceil(8)` bytes.
pub(crate) fn fill_bits(dst: &mut [u8], dst_bit_offset: usize, bit_count: u32, value: bool) {
    if bit_count == 0 {
        return;
    }
    assert!((dst_bit_offset + bit_count as usize).div_ceil(8) <= dst.len());
    let mut cursor = BitCursor::new(dst, dst_bit_offset);
    cursor.push_repeated(dst, value, bit_count);
    cursor.finish(dst);
}

/// Fills `[dst_offset .. dst_offset + bit_count]` in `dst` with `value` (`true` -> `1`,
/// `false` -> `0`), preserving all bits strictly outside `[dst_offset, dst_offset + bit_count)`.
///
/// # Panics
///
/// Panics if `dst` does not hold `(dst_offset + bit_count).div_ceil(8)` bytes.
pub(crate) fn fill_bits_preserving(dst: &mut [u8], dst_offset: u32, bit_count: u32, value: bool) {
    if bit_count == 0 {
        return;
    }
    assert!((u64::from(dst_offset) + u64::from(bit_count)).div_ceil(8) <= dst.len() as u64);

    let mut bit = dst_offset as usize;
    let mut remaining = bit_count as usize;
    let sub = bit & 7;
    if sub != 0 {
        let take = (8 - sub).min(remaining);
        let mask = ((1_u8 << take) - 1) << sub;
        if value {
            dst[bit >> 3] |= mask;
        } else {
            dst[bit >> 3] &= !mask;
        }
        bit += take;
        remaining -= take;
        if remaining == 0 {
            return;
        }
    }

    debug_assert_eq!(bit & 7, 0);
    let byte = bit >> 3;
    let full_bytes = remaining >> 3;
    let fill_byte = if value { 0xFF } else { 0x00 };
    dst[byte..byte + full_bytes].fill(fill_byte);

    let tail = remaining & 7;
    if tail != 0 {
        let mask = (1_u8 << tail) - 1;
        if value {
            dst[byte + full_bytes] |= mask;
        } else {
            dst[byte + full_bytes] &= !mask;
        }
    }
}

/// Summary of a row-selection bitmap slice: how many rows are selected and how many
/// maximal contiguous runs of selected (`1`) rows they form.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SelectionStats {
    /// Number of set (`1`) bits in the range.
    pub(crate) selected_count: u32,
    /// Number of maximal contiguous runs of set (`1`) bits in the range.
    pub(crate) run_count: u32,
}

/// Packs `0..=7` whole bytes plus an optional `1..=7`-bit partial byte into the low bits
/// of a `u64`, returning `(word, bit_width)` with `bit_width <= 63`.
#[inline]
fn pack_tail_word(remainder: &[u8], partial: Option<(u8, usize)>) -> (u64, u32) {
    debug_assert!(remainder.len() <= 7);
    let mut word = 0_u64;
    for (index, &byte) in remainder.iter().enumerate() {
        word |= u64::from(byte) << (index * 8);
    }
    let mut width = remainder.len() * 8;
    if let Some((byte, bits)) = partial {
        debug_assert!((1..=7).contains(&bits));
        let mask = (1_u8 << bits) - 1;
        word |= u64::from(byte & mask) << width;
        width += bits;
    }
    // `remainder.len() <= 7` and `bits <= 7`, so `width <= 63`.
    (word, u32::try_from(width).unwrap_or(0))
}

/// Returns whether at least one bit in `bitmap[bit_offset .. bit_offset + bit_count]` is
/// set (`1`), exiting on the first non-zero 64-bit word.
///
/// Returns `false` when `bit_count == 0`.
///
/// # Panics
///
/// Panics if `bitmap` does not hold `(bit_offset + bit_count).div_ceil(8)` bytes.
#[must_use]
pub(crate) fn any_bit_set(bitmap: &[u8], bit_offset: u32, bit_count: u32) -> bool {
    if bit_count == 0 {
        return false;
    }
    assert!((u64::from(bit_offset) + u64::from(bit_count)).div_ceil(8) <= bitmap.len() as u64);

    let start = bit_offset as usize;
    let count = bit_count as usize;
    let start_byte = start >> 3;
    let start_sub = start & 7;

    let (byte_pos, remaining) = if start_sub != 0 {
        let take = (8 - start_sub).min(count);
        let mask = (1_u8 << take) - 1;
        if ((bitmap[start_byte] >> start_sub) & mask) != 0 {
            return true;
        }
        if take == count {
            return false;
        }
        (start_byte + 1, count - take)
    } else {
        (start_byte, count)
    };

    let full_bytes = remaining >> 3;
    let (chunks, remainder) = bitmap[byte_pos..byte_pos + full_bytes].as_chunks::<8>();
    for chunk in chunks {
        if u64::from_le_bytes(*chunk) != 0 {
            return true;
        }
    }
    for &byte in remainder {
        if byte != 0 {
            return true;
        }
    }

    let end_bits = remaining & 7;
    if end_bits != 0 {
        let mask = (1_u8 << end_bits) - 1;
        if (bitmap[byte_pos + full_bytes] & mask) != 0 {
            return true;
        }
    }
    false
}

/// Counts selected (`1`) bits and maximal contiguous `1`-runs in
/// `bitmap[bit_offset .. bit_offset + bit_count]` in a single 64-bit word pass.
///
/// # Panics
///
/// Panics if `bitmap` does not hold `(bit_offset + bit_count).div_ceil(8)` bytes.
#[must_use]
pub(crate) fn selection_stats(bitmap: &[u8], bit_offset: u32, bit_count: u32) -> SelectionStats {
    if bit_count == 0 {
        return SelectionStats::default();
    }
    assert!((u64::from(bit_offset) + u64::from(bit_count)).div_ceil(8) <= bitmap.len() as u64);

    let start = bit_offset as usize;
    let count = bit_count as usize;
    let start_byte = start >> 3;
    let start_sub = start & 7;

    let mut selected_count = 0_u32;
    let mut run_count = 0_u32;
    let mut prev_msb = 0_u64;

    let (byte_pos, remaining) = if start_sub != 0 {
        let take = (8 - start_sub).min(count);
        let mask = (1_u8 << take) - 1;
        let word = u64::from((bitmap[start_byte] >> start_sub) & mask);
        selected_count += word.count_ones();
        run_count += (word & !(word << 1)).count_ones();
        if take == count {
            return SelectionStats {
                selected_count,
                run_count,
            };
        }
        prev_msb = (word >> (take - 1)) & 1;
        (start_byte + 1, count - take)
    } else {
        (start_byte, count)
    };

    let full_bytes = remaining >> 3;
    let (chunks, remainder) = bitmap[byte_pos..byte_pos + full_bytes].as_chunks::<8>();
    for chunk in chunks {
        let word = u64::from_le_bytes(*chunk);
        selected_count += word.count_ones();
        run_count += (word & !((word << 1) | prev_msb)).count_ones();
        prev_msb = word >> 63;
    }

    let end_bits = remaining & 7;
    let partial = if end_bits != 0 {
        Some((bitmap[byte_pos + full_bytes], end_bits))
    } else {
        None
    };
    let (tail, tail_bits) = pack_tail_word(remainder, partial);
    if tail_bits > 0 {
        selected_count += tail.count_ones();
        run_count += (tail & !((tail << 1) | prev_msb)).count_ones();
    }

    SelectionStats {
        selected_count,
        run_count,
    }
}

/// Returns `(is_set, run_len)` for the maximal contiguous run of `1`s or `0`s starting at
/// `bit_offset` within `bit_count` bits of `bitmap`.
///
/// Returns `(false, 0)` when `bit_count == 0`.
///
/// # Panics
///
/// Panics if `bitmap` does not hold `(bit_offset + bit_count).div_ceil(8)` bytes.
#[inline]
#[must_use]
pub(crate) fn next_bit_run(bitmap: &[u8], bit_offset: u32, bit_count: u32) -> (bool, u32) {
    if bit_count == 0 {
        return (false, 0);
    }
    assert!((u64::from(bit_offset) + u64::from(bit_count)).div_ceil(8) <= bitmap.len() as u64);

    let start = bit_offset as usize;
    let first_word = bits_at(bitmap, start);
    let is_set = (first_word & 1) != 0;
    let diff = if is_set { !first_word } else { first_word };
    let window = bit_count.min(BITS_AT_WINDOW as u32);
    let first_run = diff.trailing_zeros();
    if first_run < window || bit_count <= BITS_AT_WINDOW as u32 {
        return (is_set, first_run.min(bit_count));
    }
    next_bit_run_long(bitmap, start, bit_count, is_set)
}

/// Slow path of [`next_bit_run`] when the first [`BITS_AT_WINDOW`] (56) bits all match
/// `is_set` and more bits remain. Starts byte-aligned at `(start >> 3) + 7`.
#[cold]
#[inline(never)]
fn next_bit_run_long(bitmap: &[u8], start: usize, bit_count: u32, is_set: bool) -> (bool, u32) {
    let start_byte = start >> 3;
    let start_sub = start & 7;
    // The first `56 - start_sub` bits reach the exact byte boundary `start_byte + 7`,
    // and the caller already verified all 56 bits starting at `start` match `is_set`.
    let checked = BITS_AT_WINDOW - start_sub;
    let mut run_len = u32::try_from(checked).unwrap_or(0);
    let byte_pos = start_byte + 7;
    let remaining = (bit_count as usize) - checked;

    let full_bytes = remaining >> 3;
    let (chunks, remainder) = bitmap[byte_pos..byte_pos + full_bytes].as_chunks::<8>();
    for chunk in chunks {
        let word = u64::from_le_bytes(*chunk);
        let diff = if is_set { !word } else { word };
        if diff != 0 {
            return (is_set, run_len + diff.trailing_zeros());
        }
        run_len += 64;
    }

    let end_bits = remaining & 7;
    let partial = if end_bits != 0 {
        Some((bitmap[byte_pos + full_bytes], end_bits))
    } else {
        None
    };
    let (tail, tail_bits) = pack_tail_word(remainder, partial);
    if tail_bits > 0 {
        let diff = if is_set { !tail } else { tail };
        run_len += diff.trailing_zeros().min(tail_bits);
    }

    (is_set, run_len)
}

/// Compacts the bits of `src[src_offset .. src_offset + bit_count]` at positions set in
/// `mask[mask_offset .. mask_offset + bit_count]` into `dst` starting at `dst_offset`.
///
/// Returns `(written_count, ones_count)` where `written_count` is the number of selected
/// bits written and `ones_count` is the number of `1` bits among them. When at least one
/// bit is written, preserves bits strictly below `dst_offset` in the first touched byte
/// and clears unused high bits in the last partial byte ([`BitCursor`]).
///
/// # Panics
///
/// Panics if `src` or `mask` does not hold `bit_count` bits from its offset, or if `dst`
/// does not hold `selected_count` bits from `dst_offset`.
pub(crate) fn compact_bits(
    src: &[u8],
    src_offset: u32,
    mask: &[u8],
    mask_offset: u32,
    bit_count: u32,
    dst: &mut [u8],
    dst_offset: u32,
) -> (u32, u32) {
    if bit_count == 0 {
        return (0, 0);
    }
    assert!((u64::from(src_offset) + u64::from(bit_count)).div_ceil(8) <= src.len() as u64);
    assert!((u64::from(mask_offset) + u64::from(bit_count)).div_ceil(8) <= mask.len() as u64);

    let src_start = src_offset as usize;
    let mask_start = mask_offset as usize;
    let count = bit_count as usize;
    let mut cursor = BitCursor::new(dst, dst_offset as usize);
    let mut written = 0_u32;
    let mut ones_written = 0_u32;

    // Fast path when both `src` and `mask` are byte-aligned: stream 64 bits per word.
    let mut pos = if src_start.is_multiple_of(8) && mask_start.is_multiple_of(8) {
        let full_words = count >> 6;
        let full_bytes = full_words * 8;
        let src_byte = src_start >> 3;
        let mask_byte = mask_start >> 3;
        let (src_chunks, _) = src[src_byte..src_byte + full_bytes].as_chunks::<8>();
        let (mask_chunks, _) = mask[mask_byte..mask_byte + full_bytes].as_chunks::<8>();
        for (src_chunk, mask_chunk) in src_chunks.iter().zip(mask_chunks.iter()) {
            let mask_word = u64::from_le_bytes(*mask_chunk);
            if mask_word == 0 {
                continue;
            }
            let src_word = u64::from_le_bytes(*src_chunk);
            if mask_word == u64::MAX {
                cursor.push_word(dst, src_word, 64);
                written += 64;
                ones_written += src_word.count_ones();
            } else {
                let compacted = compress_bits(src_word, mask_word);
                let selected = mask_word.count_ones();
                cursor.push_word(dst, compacted, selected);
                written += selected;
                ones_written += compacted.count_ones();
            }
        }
        full_words * 64
    } else {
        0_usize
    };

    // General path (any alignment, plus the `< 64`-bit tail of the aligned path):
    // `BITS_AT_WINDOW` (56) bits at a time via `bits_at`.
    // Bounded: every pass advances `pos` by at least 1 (up to `BITS_AT_WINDOW`).
    while pos < count {
        let window = (count - pos).min(BITS_AT_WINDOW);
        let window_u32 = u32::try_from(window).unwrap_or(0);
        let window_mask = (1_u64 << window) - 1;
        let mask_word = bits_at(mask, mask_start + pos) & window_mask;
        if mask_word != 0 {
            if mask_word == window_mask {
                let src_word = bits_at(src, src_start + pos) & window_mask;
                cursor.push_word(dst, src_word, window_u32);
                written += window_u32;
                ones_written += src_word.count_ones();
            } else {
                let src_word = bits_at(src, src_start + pos);
                let compacted = compress_bits(src_word, mask_word);
                let selected = mask_word.count_ones();
                cursor.push_word(dst, compacted, selected);
                written += selected;
                ones_written += compacted.count_ones();
            }
        }
        pos += window;
    }

    if written > 0 {
        cursor.finish(dst);
    }
    (written, ones_written)
}

/// Bitwise-ANDs `rhs[rhs_offset .. rhs_offset + bit_count]` into
/// `dst[dst_offset .. dst_offset + bit_count]` word-at-a-time, without disturbing any
/// bits outside `[dst_offset, dst_offset + bit_count)`.
///
/// # Panics
///
/// Panics if `dst` or `rhs` does not hold `bit_count` bits from its offset.
pub(crate) fn and_bits_in_place(
    dst: &mut [u8],
    dst_offset: u32,
    rhs: &[u8],
    rhs_offset: u32,
    bit_count: u32,
) {
    if bit_count == 0 {
        return;
    }
    assert!((u64::from(dst_offset) + u64::from(bit_count)).div_ceil(8) <= dst.len() as u64);
    assert!((u64::from(rhs_offset) + u64::from(bit_count)).div_ceil(8) <= rhs.len() as u64);

    let mut dst_bit = dst_offset as usize;
    let mut rhs_bit = rhs_offset as usize;
    let mut remaining = bit_count as usize;

    // Align `dst` to a byte boundary, preserving bits outside the touched range.
    let dst_sub = dst_bit & 7;
    if dst_sub != 0 {
        let take = (8 - dst_sub).min(remaining);
        let range_mask = ((1_u8 << take) - 1) << dst_sub;
        let rhs_bits = (bits_at(rhs, rhs_bit) as u8) << dst_sub;
        dst[dst_bit >> 3] &= rhs_bits | !range_mask;
        dst_bit += take;
        rhs_bit += take;
        remaining -= take;
        if remaining == 0 {
            return;
        }
    }

    debug_assert_eq!(dst_bit & 7, 0);
    let dst_byte = dst_bit >> 3;
    let full_bytes = remaining >> 3;
    let (dst_chunks, dst_rem) = dst[dst_byte..dst_byte + full_bytes].as_chunks_mut::<8>();

    let rhs_sub = rhs_bit & 7;
    if rhs_sub == 0 {
        let rhs_byte = rhs_bit >> 3;
        let (rhs_chunks, rhs_rem) = rhs[rhs_byte..rhs_byte + full_bytes].as_chunks::<8>();
        for (dst_chunk, rhs_chunk) in dst_chunks.iter_mut().zip(rhs_chunks.iter()) {
            let word = u64::from_le_bytes(*dst_chunk) & u64::from_le_bytes(*rhs_chunk);
            *dst_chunk = word.to_le_bytes();
        }
        for (dst_b, &rhs_b) in dst_rem.iter_mut().zip(rhs_rem.iter()) {
            *dst_b &= rhs_b;
        }
        rhs_bit += full_bytes * 8;
    } else {
        let inv_shift = 64 - rhs_sub;
        for dst_chunk in dst_chunks {
            let rhs_byte = rhs_bit >> 3;
            // `rhs_sub > 0` and 64 bits remain, so `rhs_byte + 9 <= rhs.len()`.
            if let Some(&[b0, b1, b2, b3, b4, b5, b6, b7, b8]) = rhs[rhs_byte..].first_chunk::<9>()
            {
                let low = u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]);
                let high = u64::from(b8);
                let rhs_word = (low >> rhs_sub) | (high << inv_shift);
                let word = u64::from_le_bytes(*dst_chunk) & rhs_word;
                *dst_chunk = word.to_le_bytes();
            }
            rhs_bit += 64;
        }
        for dst_b in dst_rem {
            *dst_b &= bits_at(rhs, rhs_bit) as u8;
            rhs_bit += 8;
        }
    }

    let end_bits = remaining & 7;
    if end_bits != 0 {
        let range_mask = (1_u8 << end_bits) - 1;
        let rhs_bits = bits_at(rhs, rhs_bit) as u8;
        dst[dst_byte + full_bytes] &= rhs_bits | !range_mask;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Copies `bit_count` bits through one [`BitCursor`], returning the ones copied.
    fn copy_bits_and_count_ones(
        src: &[u8],
        src_bit_offset: usize,
        dst: &mut [u8],
        dst_bit_offset: usize,
        bit_count: usize,
    ) -> u32 {
        if bit_count == 0 {
            return 0;
        }
        let mut cursor = BitCursor::new(dst, dst_bit_offset);
        let ones = cursor.push_bits::<true>(dst, src, src_bit_offset, bit_count);
        cursor.finish(dst);
        ones
    }

    fn bit_at(bytes: &[u8], bit_index: usize) -> bool {
        (bytes[bit_index >> 3] >> (bit_index & 7)) & 1 != 0
    }

    /// Asserts that the bits from `end_bit` to the end of its byte are `0`, as every
    /// write through a [`BitCursor`] leaves them.
    fn assert_cleared_after(bytes: &[u8], end_bit: usize) {
        for i in end_bit..end_bit.div_ceil(8) * 8 {
            assert!(!bit_at(bytes, i), "bit {i} after the write's end {end_bit}");
        }
    }

    #[test]
    fn bytes_ge_mask_matches_elementwise_comparisons() {
        // Test every possible `u8` level (`0..=255`) against every possible `u8`
        // threshold (`0..=255`), including boundary values around 127/128.
        let blocks: [[u8; 64]; 4] = std::array::from_fn(|block| {
            std::array::from_fn(|i| u8::try_from(block * 64 + i).unwrap())
        });
        for threshold in 0_u8..=255 {
            for levels in &blocks {
                let word = bytes_ge_mask_64(levels, threshold);
                for (i, &level) in levels.iter().enumerate() {
                    assert_eq!(
                        (word >> i) & 1 == 1,
                        level >= threshold,
                        "64 threshold={threshold} level={level} i={i}"
                    );
                }
            }
            let mixed: [u8; 64] =
                std::array::from_fn(|i| u8::try_from((i * 37 + 125) & 0xFF).unwrap());
            let word = bytes_ge_mask_64(&mixed, threshold);
            for len in [0_usize, 1, 7, 8, 9, 16, 31, 63, 64] {
                let tail = bytes_ge_mask_tail(&mixed[..len], threshold);
                let expected = if len == 64 {
                    word
                } else {
                    word & ((1_u64 << len) - 1)
                };
                assert_eq!(tail, expected, "tail threshold={threshold} len={len}");
            }
        }
    }

    #[test]
    fn fill_bits_preserves_prefix_and_sets_range() {
        for start in 0_usize..24 {
            // Counts on either side of every byte and 64-bit word boundary.
            for count in [0_u32, 1, 7, 8, 9, 63, 64, 65, 127, 128, 129, 299] {
                // One byte more than the range needs, to check nothing past it changes.
                let end_byte = (start + count as usize).div_ceil(8);
                let len = end_byte + 1;
                for value in [false, true] {
                    let mut dst = vec![0xA5_u8; len];
                    let before = dst.clone();
                    fill_bits(&mut dst, start, count, value);
                    assert_eq!(
                        dst[end_byte..],
                        before[end_byte..],
                        "bytes after the range (start={start}, count={count}, value={value})"
                    );
                    for i in 0..start {
                        assert_eq!(
                            bit_at(&dst, i),
                            bit_at(&before, i),
                            "prefix bit {i} (start={start}, count={count}, value={value})"
                        );
                    }
                    for i in start..start + count as usize {
                        assert_eq!(
                            bit_at(&dst, i),
                            value,
                            "written bit {i} (start={start}, count={count}, value={value})"
                        );
                    }
                    if count > 0 {
                        assert_cleared_after(&dst, start + count as usize);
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
        // Every bit phase of both sides, and one offset past a whole byte.
        for src_off in 0_usize..9 {
            for dst_off in 0_usize..9 {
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

    /// Checks `copy_bits` against a bit-by-bit copy: the bits below `dst_off` and past
    /// the copy's last byte are kept, the copy's bits are `src`'s, and the bits after
    /// them in their last byte are `0`.
    fn verify_copy_bits(src: &[u8], src_off: usize, dst_off: usize, count: usize) {
        let dst_len = (dst_off + count).div_ceil(8) + 1;
        let mut dst = vec![0xA5_u8; dst_len];
        let before = dst.clone();
        copy_bits(
            Bits {
                bytes: src,
                bit_offset: src_off,
            },
            BitsMut {
                bytes: &mut dst,
                bit_offset: dst_off,
            },
            count,
        );
        for i in 0..dst_off {
            assert_eq!(bit_at(&dst, i), bit_at(&before, i), "prefix bit {i}");
        }
        for i in 0..count {
            assert_eq!(
                bit_at(&dst, dst_off + i),
                bit_at(src, src_off + i),
                "bit {i} (src_off={src_off}, dst_off={dst_off}, count={count})"
            );
        }
        let end_byte = (dst_off + count).div_ceil(8);
        assert_eq!(dst[end_byte..], before[end_byte..], "bytes after the copy");
        if count > 0 {
            assert_cleared_after(&dst, dst_off + count);
        }
    }

    #[test]
    fn copy_bits_matches_bit_by_bit_for_all_alignments() {
        let src: Vec<u8> = (0_u8..80)
            .map(|i| i.wrapping_mul(97).wrapping_add(13))
            .collect();
        for src_off in 0_usize..17 {
            for dst_off in 0_usize..17 {
                for count in [
                    0, 1, 2, 7, 8, 9, 55, 56, 57, 63, 64, 65, 120, 127, 128, 129, 300, 500,
                ] {
                    // `src` holds exactly the copied bits, so the tail of the copy reads the
                    // last bytes of a borrowed slice with no padding.
                    let src_len = (src_off + count).div_ceil(8);
                    verify_copy_bits(&src[..src_len], src_off, dst_off, count);
                }
            }
        }
    }

    /// `select_bit` one bit at a time.
    fn select_bit_naive(mask: u64, rank: u32) -> u32 {
        let mut seen = 0_u32;
        for position in 0_u32..64 {
            if (mask >> position) & 1 == 1 {
                if seen == rank {
                    return position;
                }
                seen += 1;
            }
        }
        64
    }

    /// `compress_bits` one bit at a time.
    fn compress_bits_naive(bits: u64, mask: u64) -> u64 {
        let mut packed = 0_u64;
        let mut packed_count = 0_u32;
        for position in 0_u32..64 {
            if (mask >> position) & 1 == 1 {
                packed |= ((bits >> position) & 1) << packed_count;
                packed_count += 1;
            }
        }
        packed
    }

    #[test]
    fn compress_bits_packs_the_masked_bits_in_order() {
        let bits = 0xF0F0_1234_5678_9ABC_u64;
        assert_eq!(compress_bits(bits, u64::MAX), bits);
        assert_eq!(compress_bits(bits, 0), 0);
        assert_eq!(compress_bits(0b1010, 0b1110), 0b101);
        assert_eq!(compress_bits(u64::MAX, 1 << 63), 1);
        assert_eq!(compress_bits(1 << 63, 1 << 63), 1);
        // A hole at either end, and one in the middle.
        assert_eq!(compress_bits(bits, u64::MAX - 1), bits >> 1);
        assert_eq!(compress_bits(bits, u64::MAX >> 1), bits & (u64::MAX >> 1));
        let holed = !(1_u64 << 20);
        assert_eq!(compress_bits(bits, holed), compress_bits_naive(bits, holed));
        // Every other bit: 32 runs, the most a word has.
        let alternate = 0x5555_5555_5555_5555;
        assert_eq!(
            compress_bits(bits, alternate),
            compress_bits_naive(bits, alternate)
        );
    }

    proptest::proptest! {
        #[test]
        fn select_bit_matches_a_bit_by_bit_search(
            random in proptest::prelude::any::<u64>(),
            sparse_mask in proptest::prelude::any::<[u64; 3]>(),
            rank in 0_u32..70,
        ) {
            let sparse = sparse_mask[0] & sparse_mask[1] & sparse_mask[2];
            for mask in [random, sparse, !sparse] {
                proptest::prop_assert_eq!(select_bit(mask, rank), select_bit_naive(mask, rank));
            }
        }

        #[test]
        fn compress_bits_matches_a_bit_by_bit_pack(
            bits in proptest::prelude::any::<u64>(),
            random in proptest::prelude::any::<u64>(),
            sparse_mask in proptest::prelude::any::<[u64; 3]>(),
        ) {
            let sparse = sparse_mask[0] & sparse_mask[1] & sparse_mask[2];
            // Random, few set bits, and nearly all ones with a few holes.
            for mask in [random, sparse, !sparse] {
                proptest::prop_assert_eq!(
                    compress_bits(bits, mask),
                    compress_bits_naive(bits, mask)
                );
            }
        }

        #[test]
        fn copy_bits_matches_bit_by_bit_on_random_bits(
            src in proptest::collection::vec(proptest::prelude::any::<u8>(), 1..200),
            src_off in 0_usize..64,
            dst_off in 0_usize..64,
            count_seed in 0_usize..1600,
        ) {
            let src_bits = src.len() * 8;
            let src_off = src_off.min(src_bits);
            let count = count_seed % (src_bits - src_off + 1);
            verify_copy_bits(&src, src_off, dst_off, count);
        }

        #[test]
        fn select_nth_one_matches_bit_by_bit_search(
            bytes in proptest::collection::vec(proptest::prelude::any::<u8>(), 1..32),
            bit_offset in 0_usize..16,
            bit_count_seed in 0_usize..256,
            rank_seed in 0_usize..260,
        ) {
            let total_bits = bytes.len() * 8;
            let bit_offset = bit_offset.min(total_bits);
            let bit_count = bit_count_seed % (total_bits - bit_offset + 1);
            let rank = rank_seed % (bit_count + 3);
            let expected = (0..bit_count)
                .filter(|&i| bit_at(&bytes, bit_offset + i))
                .nth(rank)
                .unwrap_or(bit_count);
            proptest::prop_assert_eq!(
                select_nth_one(&bytes, bit_offset, bit_count, rank),
                expected
            );
        }
    }

    #[test]
    fn select_nth_one_handles_edges_and_multi_window_spans() {
        // Empty range always returns 0.
        assert_eq!(select_nth_one(&[], 0, 0, 0), 0);
        assert_eq!(select_nth_one(&[0xFF], 3, 0, 0), 0);

        // Multi-window (>56-bit) span with all-zero middle window, unaligned offsets,
        // exact ranks, and out-of-range ranks.
        let mut bytes = vec![0_u8; 32];
        // Set bits at positions 3, 55, 56, 120, 199.
        let set_positions = [3_usize, 55, 56, 120, 199];
        for &pos in &set_positions {
            bytes[pos >> 3] |= 1 << (pos & 7);
        }
        for bit_offset in [0_usize, 1, 3, 4, 7, 8, 13] {
            let bit_count = 220 - bit_offset;
            let expected: Vec<usize> = set_positions
                .iter()
                .copied()
                .filter(|&p| p >= bit_offset && p < bit_offset + bit_count)
                .map(|p| p - bit_offset)
                .collect();
            for (rank, &want) in expected.iter().enumerate() {
                assert_eq!(
                    select_nth_one(&bytes, bit_offset, bit_count, rank),
                    want,
                    "offset={bit_offset} rank={rank}"
                );
            }
            for oob_rank in [expected.len(), expected.len() + 1, bit_count, usize::MAX] {
                assert_eq!(
                    select_nth_one(&bytes, bit_offset, bit_count, oob_rank),
                    bit_count,
                    "offset={bit_offset} oob_rank={oob_rank}"
                );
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
            let mut cursor = BitCursor::new(&dst, dst_off);
            let mut ones = 0_u32;
            for &(is_rep, a, count) in ops {
                if is_rep {
                    let value = a != 0;
                    let count_u32 = u32::try_from(count).unwrap();
                    cursor.push_repeated(&mut dst, value, count_u32);
                    if value {
                        ones += count_u32;
                    }
                    expected.extend(std::iter::repeat_n(value, count));
                } else {
                    ones += cursor.push_bits::<true>(&mut dst, &src, a, count);
                    for i in 0..count {
                        expected.push(bit_at(&src, a + i));
                    }
                }
            }
            cursor.finish(&mut dst);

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

    #[test]
    fn bit_cursor_byte_aligned_multi_run_paths() {
        let src: Vec<u8> = (0_u8..128)
            .map(|i| i.wrapping_mul(97).wrapping_add(13))
            .collect();
        // Exercise `acc_bits` = 0, 8, 16, ..., 56 before byte-aligned 63-byte runs
        // (matching Parquet RLE bit-packed runs), both counted and uncounted.
        for prefix_bytes in 0_usize..8 {
            let prefix_bits = prefix_bytes * 8;
            let run_bits = 63 * 8;
            let total_bits = prefix_bits + run_bits * 3;
            let mut expected = vec![0xFF_u8; prefix_bytes];
            expected.extend_from_slice(&src[0..63]);
            expected.extend_from_slice(&src[1..64]);
            expected.extend_from_slice(&src[64..127]);
            let expected_ones: u32 = expected.iter().map(|b| b.count_ones()).sum();

            let mut dst_uncounted = vec![0xA5_u8; total_bits / 8];
            let mut cursor = BitCursor::new(&dst_uncounted, 0);
            if prefix_bits > 0 {
                cursor.push_repeated(
                    &mut dst_uncounted,
                    true,
                    u32::try_from(prefix_bits).unwrap(),
                );
            }
            assert_eq!(
                cursor.push_bits::<false>(&mut dst_uncounted, &src, 0, run_bits),
                0
            );
            assert_eq!(
                cursor.push_bits::<false>(&mut dst_uncounted, &src, 8, run_bits),
                0
            );
            assert_eq!(
                cursor.push_bits::<false>(&mut dst_uncounted, &src, 64 * 8, run_bits),
                0
            );
            cursor.finish(&mut dst_uncounted);
            assert_eq!(dst_uncounted, expected, "uncounted prefix={prefix_bytes}");

            let mut dst_counted = vec![0xA5_u8; total_bits / 8];
            let mut counted_cursor = BitCursor::new(&dst_counted, 0);
            let mut ones = 0_u32;
            if prefix_bits > 0 {
                let bits_u32 = u32::try_from(prefix_bits).unwrap();
                counted_cursor.push_repeated(&mut dst_counted, true, bits_u32);
                ones += bits_u32;
            }
            ones += counted_cursor.push_bits::<true>(&mut dst_counted, &src, 0, run_bits);
            ones += counted_cursor.push_bits::<true>(&mut dst_counted, &src, 8, run_bits);
            ones += counted_cursor.push_bits::<true>(&mut dst_counted, &src, 64 * 8, run_bits);
            counted_cursor.finish(&mut dst_counted);
            assert_eq!(dst_counted, expected, "counted prefix={prefix_bytes}");
            assert_eq!(ones, expected_ones, "ones prefix={prefix_bytes}");
        }
    }

    /// Bit-by-bit oracle for [`selection_stats`].
    fn selection_stats_naive(bitmap: &[u8], bit_offset: u32, bit_count: u32) -> SelectionStats {
        let mut selected_count = 0_u32;
        let mut run_count = 0_u32;
        let mut prev = false;
        for i in 0..bit_count as usize {
            let cur = bit_at(bitmap, bit_offset as usize + i);
            if cur {
                selected_count += 1;
                if !prev {
                    run_count += 1;
                }
            }
            prev = cur;
        }
        SelectionStats {
            selected_count,
            run_count,
        }
    }

    /// Bit-by-bit oracle for [`next_bit_run`].
    fn next_bit_run_naive(bitmap: &[u8], bit_offset: u32, bit_count: u32) -> (bool, u32) {
        if bit_count == 0 {
            return (false, 0);
        }
        let first = bit_at(bitmap, bit_offset as usize);
        let mut len = 1_u32;
        while len < bit_count && bit_at(bitmap, bit_offset as usize + len as usize) == first {
            len += 1;
        }
        (first, len)
    }

    #[test]
    fn selection_stats_and_next_bit_run_handle_edges_patterns_and_word_boundaries() {
        assert_eq!(selection_stats(&[], 0, 0), SelectionStats::default());
        assert_eq!(selection_stats(&[0xFF], 3, 0), SelectionStats::default());
        assert_eq!(next_bit_run(&[], 0, 0), (false, 0));
        assert_eq!(next_bit_run(&[0xFF], 3, 0), (false, 0));
        assert!(!any_bit_set(&[], 0, 0));
        assert!(!any_bit_set(&[0xFF], 3, 0));

        let patterns: [Vec<u8>; 6] = [
            vec![0x00; 32],
            vec![0xFF; 32],
            vec![0x55; 32],
            vec![0xAA; 32],
            // Single bit set at 63 and 64 (straddling a 64-bit word boundary).
            {
                let mut v = vec![0x00; 32];
                v[7] = 0x80;
                v[8] = 0x01;
                v
            },
            (0_u8..32)
                .map(|i| i.wrapping_mul(53).wrapping_add(11))
                .collect(),
        ];

        for bitmap in &patterns {
            for offset in 0_u32..16 {
                for count in [0_u32, 1, 2, 7, 8, 9, 63, 64, 65, 127, 128, 129, 200] {
                    let exact_len = (offset as usize + count as usize).div_ceil(8);
                    let slice = &bitmap[..exact_len];
                    let expected_stats = selection_stats_naive(slice, offset, count);
                    assert_eq!(
                        selection_stats(slice, offset, count),
                        expected_stats,
                        "stats offset={offset} count={count}"
                    );
                    assert_eq!(
                        any_bit_set(slice, offset, count),
                        expected_stats.selected_count > 0,
                        "any_bit_set offset={offset} count={count}"
                    );
                    assert_eq!(
                        next_bit_run(slice, offset, count),
                        next_bit_run_naive(slice, offset, count),
                        "next_bit_run offset={offset} count={count}"
                    );
                }
            }
        }
    }

    fn verify_compact_bits(
        src: &[u8],
        src_offset: u32,
        mask: &[u8],
        mask_offset: u32,
        bit_count: u32,
        dst_offset: u32,
    ) {
        let mut expected = Vec::new();
        for i in 0..bit_count as usize {
            if bit_at(mask, mask_offset as usize + i) {
                expected.push(bit_at(src, src_offset as usize + i));
            }
        }
        let expected_written = u32::try_from(expected.len()).unwrap();
        let expected_ones = u32::try_from(expected.iter().filter(|&&b| b).count()).unwrap();
        let end_bit = dst_offset as usize + expected.len();
        let end_byte = end_bit.div_ceil(8);
        let mut dst = vec![0xA5_u8; end_byte + 1];
        let before = dst.clone();

        let (written, ones) = compact_bits(
            src,
            src_offset,
            mask,
            mask_offset,
            bit_count,
            &mut dst,
            dst_offset,
        );
        assert_eq!(written, expected_written);
        assert_eq!(ones, expected_ones);

        if written == 0 {
            assert_eq!(dst, before);
            return;
        }
        for i in 0..dst_offset as usize {
            assert_eq!(bit_at(&dst, i), bit_at(&before, i), "prefix bit {i}");
        }
        for (i, &want) in expected.iter().enumerate() {
            assert_eq!(
                bit_at(&dst, dst_offset as usize + i),
                want,
                "compacted bit {i} (src_off={src_offset}, mask_off={mask_offset}, dst_off={dst_offset}, count={bit_count})"
            );
        }
        assert_cleared_after(&dst, end_bit);
        assert_eq!(dst[end_byte..], before[end_byte..], "bytes after compact");
    }

    #[test]
    fn compact_bits_matches_oracle_for_edges_and_alignments() {
        // Empty and all-zero mask with empty dst slice.
        assert_eq!(compact_bits(&[], 0, &[], 0, 0, &mut [], 0), (0, 0));
        assert_eq!(
            compact_bits(&[0xFF; 16], 0, &[0x00; 16], 0, 128, &mut [], 0),
            (0, 0)
        );

        let src: Vec<u8> = (0_u8..32)
            .map(|i| i.wrapping_mul(73).wrapping_add(19))
            .collect();
        let masks: [Vec<u8>; 4] = [
            vec![0x00; 32],
            vec![0xFF; 32],
            vec![0x55; 32],
            (0_u8..32)
                .map(|i| i.wrapping_mul(41).wrapping_add(7))
                .collect(),
        ];

        for mask in &masks {
            for src_off in [0_u32, 1, 7, 8, 13] {
                for mask_off in [0_u32, 1, 7, 8, 11] {
                    for dst_off in [0_u32, 3, 8, 15] {
                        for count in [0_u32, 1, 7, 8, 9, 56, 63, 64, 65, 127, 128, 129] {
                            let src_len = (src_off as usize + count as usize).div_ceil(8);
                            let mask_len = (mask_off as usize + count as usize).div_ceil(8);
                            verify_compact_bits(
                                &src[..src_len],
                                src_off,
                                &mask[..mask_len],
                                mask_off,
                                count,
                                dst_off,
                            );
                        }
                    }
                }
            }
        }
    }

    fn verify_and_bits_in_place(
        initial_dst: &[u8],
        dst_offset: u32,
        rhs: &[u8],
        rhs_offset: u32,
        bit_count: u32,
    ) {
        let mut dst = initial_dst.to_vec();
        and_bits_in_place(&mut dst, dst_offset, rhs, rhs_offset, bit_count);

        let total_bits = dst.len() * 8;
        let start = dst_offset as usize;
        let end = start + bit_count as usize;
        for i in 0..total_bits {
            let expected = if (start..end).contains(&i) {
                bit_at(initial_dst, i) && bit_at(rhs, rhs_offset as usize + (i - start))
            } else {
                bit_at(initial_dst, i)
            };
            assert_eq!(
                bit_at(&dst, i),
                expected,
                "bit {i} (dst_off={dst_offset}, rhs_off={rhs_offset}, count={bit_count})"
            );
        }
    }

    #[test]
    fn and_bits_in_place_preserves_surrounding_bits_across_alignments() {
        let initial: Vec<u8> = (0_u8..32)
            .map(|i| i.wrapping_mul(67).wrapping_add(0xA5))
            .collect();
        let rhs: Vec<u8> = (0_u8..32)
            .map(|i| i.wrapping_mul(31).wrapping_add(0x3C))
            .collect();

        for dst_off in 0_u32..16 {
            for rhs_off in [0_u32, 1, 3, 7, 8, 13] {
                for count in [0_u32, 1, 2, 7, 8, 9, 63, 64, 65, 127, 128, 129, 175] {
                    let rhs_len = (rhs_off as usize + count as usize).div_ceil(8);
                    verify_and_bits_in_place(&initial, dst_off, &rhs[..rhs_len], rhs_off, count);
                }
            }
        }
    }

    proptest::proptest! {
        #[test]
        fn selection_stats_and_next_bit_run_match_oracles(
            bytes in proptest::collection::vec(proptest::prelude::any::<u8>(), 1..40),
            offset_seed in 0_u32..32,
            count_seed in 0_u32..320,
        ) {
            let total_bits = u32::try_from(bytes.len() * 8).unwrap();
            let offset = offset_seed.min(total_bits);
            let count = count_seed % (total_bits - offset + 1);
            let expected_stats = selection_stats_naive(&bytes, offset, count);
            proptest::prop_assert_eq!(
                selection_stats(&bytes, offset, count),
                expected_stats
            );
            proptest::prop_assert_eq!(
                any_bit_set(&bytes, offset, count),
                expected_stats.selected_count > 0
            );
            proptest::prop_assert_eq!(
                next_bit_run(&bytes, offset, count),
                next_bit_run_naive(&bytes, offset, count)
            );
        }

        #[test]
        fn compact_bits_matches_oracle_on_random_inputs(
            src in proptest::collection::vec(proptest::prelude::any::<u8>(), 1..40),
            mask in proptest::collection::vec(proptest::prelude::any::<u8>(), 1..40),
            src_off_seed in 0_u32..24,
            mask_off_seed in 0_u32..24,
            dst_off in 0_u32..24,
            count_seed in 0_u32..320,
        ) {
            let src_bits = u32::try_from(src.len() * 8).unwrap();
            let mask_bits = u32::try_from(mask.len() * 8).unwrap();
            let src_off = src_off_seed.min(src_bits);
            let mask_off = mask_off_seed.min(mask_bits);
            let max_count = (src_bits - src_off).min(mask_bits - mask_off);
            let count = count_seed % (max_count + 1);
            verify_compact_bits(&src, src_off, &mask, mask_off, count, dst_off);
        }

        #[test]
        fn and_bits_in_place_matches_oracle_on_random_inputs(
            dst in proptest::collection::vec(proptest::prelude::any::<u8>(), 1..40),
            rhs in proptest::collection::vec(proptest::prelude::any::<u8>(), 1..40),
            dst_off_seed in 0_u32..24,
            rhs_off_seed in 0_u32..24,
            count_seed in 0_u32..320,
        ) {
            let dst_bits = u32::try_from(dst.len() * 8).unwrap();
            let rhs_bits = u32::try_from(rhs.len() * 8).unwrap();
            let dst_off = dst_off_seed.min(dst_bits);
            let rhs_off = rhs_off_seed.min(rhs_bits);
            let max_count = (dst_bits - dst_off).min(rhs_bits - rhs_off);
            let count = count_seed % (max_count + 1);
            verify_and_bits_in_place(&dst, dst_off, &rhs, rhs_off, count);
        }
    }
}
