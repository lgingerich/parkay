//! Bit-level operations on LSB-first bitmaps: copies, fills, popcounts, a register
//! accumulator for streaming bits in ([`BitCursor`]), and SWAR byte-threshold masks.
//! Callers use them for validity bitmaps and packed booleans alike.
//!
//! Every write operation preserves bits strictly below `dst_bit_offset` in the first
//! touched byte, overwrites `[dst_bit_offset .. dst_bit_offset + bit_count]`, and clears
//! unused high bits above the written range in the last touched byte when that byte is
//! partial.

mod cursor;
mod selection;
mod swar;
#[cfg(test)]
mod tests;

pub(crate) use cursor::{BitCursor, write_word_bits};
pub(crate) use selection::{
    SelectionStats, and_bits_in_place, any_bit_set, clear_first_n_ones, compact_bits,
    count_ones_bits, fill_bits, fill_bits_preserving, keep_first_n_ones, next_bit_run,
    not_bits_in_place, or_bits_in_place, selection_stats,
};
pub(crate) use swar::{bytes_ge_mask_64, bytes_ge_mask_tail};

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
