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
pub(super) const BITS_AT_WINDOW: usize = 56;

/// The bits of `bytes` from bit `bit` onward, in the low bits of a word. The low
/// [`BITS_AT_WINDOW`] are `bytes`'s, read as `0` past its end, so a borrowed slice needs
/// no padding.
///
/// `bit >> 3` must be at most `bytes.len()`.
#[inline]
pub(super) fn bits_at(bytes: &[u8], bit: usize) -> u64 {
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
    /// Streams whole bytes into `dst`, returning the number of set (`1`) bits when
    /// `COUNT_ONES` (and `0` otherwise).
    fn push_bytes<const COUNT_ONES: bool>(&mut self, dst: &mut [u8], bytes: &[u8]) -> u32 {
        let mut ones = 0_u32;
        let (chunks, remainder) = bytes.as_chunks::<8>();
        if !chunks.is_empty() {
            let byte_count = chunks.len() * 8;
            let (dst_words, _) =
                dst[self.dst_byte..self.dst_byte + byte_count].as_chunks_mut::<8>();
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
                // dependency from one pass to the next and vectorizes.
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
            self.dst_byte += byte_count;
        }
        // The last 0 to 7 bytes go in as one word: a short span (a bit-packed run of
        // levels or values ends with up to 7 bytes) costs one push, not one a byte.
        if !remainder.is_empty() {
            let mut word = 0_u64;
            for (index, &byte) in remainder.iter().enumerate() {
                word |= u64::from(byte) << (index * 8);
            }
            // At most 7 bytes, so 56 bits.
            self.push_word(dst, word, u32::try_from(remainder.len() * 8).unwrap_or(56));
            if COUNT_ONES {
                ones += word.count_ones();
            }
        }
        ones
    }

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

    /// General path of [`Self::push_bits`]: aligns `src` to a byte, streams whole words
    /// and bytes, then the trailing bits.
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

        // Align `src` to a byte boundary so the bulk path streams whole bytes and words.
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
        let full_bytes = remaining >> 3;
        if full_bytes > 0 {
            ones += self.push_bytes::<COUNT_ONES>(dst, &src[src_byte..src_byte + full_bytes]);
        }

        let tail_bits = remaining & 7;
        if tail_bits != 0 {
            let mask = (1_u8 << tail_bits) - 1;
            let bits = src[src_byte + full_bytes] & mask;
            self.push_word(dst, u64::from(bits), u32::try_from(tail_bits).unwrap_or(0));
            if COUNT_ONES {
                ones += bits.count_ones();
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
}
