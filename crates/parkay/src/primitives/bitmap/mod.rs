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
#[cfg(test)]
mod tests;

pub(crate) use cursor::{BitCursor, write_word_bits};
pub(crate) use selection::{
    SelectionStats, and_bits_in_place, and_bits_word, any_bit_set, clear_first_n_ones,
    compact_bits, count_ones_bits, fill_bits, fill_bits_preserving, keep_first_n_ones,
    next_bit_run, not_bits_in_place, or_bits_in_place, selection_stats,
};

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
    const ONES_STEP_8: u64 = 0x0101_0101_0101_0101;
    const MSBS_STEP_8: u64 = 0x8080_8080_8080_8080;

    if rank >= 64 {
        return 64;
    }

    // Parallel SWAR popcount tree (`s2`: 2-bit pairs, `s4`: 4-bit nibbles, `s8`: bytes)
    // and inclusive byte-wise prefix sum. Keeping all popcount math in GP registers avoids
    // the six sequential GP-to-SIMD crossings of a `.count_ones()` binary search on
    // aarch64.
    let s2 = mask - ((mask >> 1) & 0x5555_5555_5555_5555);
    let s4 = (s2 & 0x3333_3333_3333_3333) + ((s2 >> 2) & 0x3333_3333_3333_3333);
    let s8 = (s4 + (s4 >> 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    let prefix = s8.wrapping_mul(ONES_STEP_8);

    // Every byte of `prefix` is in `0..=64` and `rank` is in `0..=63`, so
    // `(rank + 128) - prefix_byte` stays in `64..=191` (no cross-byte borrows) and has
    // bit 7 set iff `prefix_byte <= rank`. Shifting bit 7 down by 4 puts `8` in each such
    // byte, so summing across all 8 bytes yields `byte_index * 8` (`0, 8, ..., 64`).
    let rank_splat = u64::from(rank).wrapping_mul(ONES_STEP_8);
    let diff = (rank_splat | MSBS_STEP_8).wrapping_sub(prefix);
    let byte_shift = ((((diff & MSBS_STEP_8) >> 4).wrapping_mul(ONES_STEP_8)) >> 56) as u32;
    if byte_shift >= 64 {
        return 64;
    }

    // Reuse `s4`, `s2`, and `mask` for a branchless 3-step binary search inside the
    // winning byte (`csel`/`cinc` on aarch64).
    let mut rank_left = rank - (((prefix << 8) >> byte_shift) as u32 & 0xFF);
    let mut position = byte_shift;

    let low4 = ((s4 >> position) & 0x0F) as u32;
    if rank_left >= low4 {
        rank_left -= low4;
        position += 4;
    }
    let low2 = ((s2 >> position) & 0x03) as u32;
    if rank_left >= low2 {
        rank_left -= low2;
        position += 2;
    }
    let low1 = ((mask >> position) & 1) as u32;
    position += u32::from(rank_left >= low1);

    debug_assert!(position < 64);
    debug_assert_eq!((mask >> position) & 1, 1);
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

/// Packs 16 unsigned comparisons `chunk[i] >= threshold` into an LSB-first `u16` mask.
///
/// Fixed 16-byte chunks lower directly to a single 128-bit vector compare (`cmhs.16b` +
/// pairwise `addp` on aarch64 NEON; `pminub`/`pcmpeqb`/`pmovmskb` on `x86_64`) with zero
/// branches and zero `unsafe`.
#[inline(always)]
fn bytes_ge_mask_16(chunk: &[u8; 16], threshold: u8) -> u16 {
    let mut mask = 0_u16;
    for (bit, &value) in chunk.iter().enumerate() {
        mask |= u16::from(value >= threshold) << bit;
    }
    mask
}

/// Packs 64 comparisons `values[i] >= threshold` into an LSB-first `u64` mask.
///
/// Always inlined: called per 64 levels in the nested-level loops, which LLVM otherwise
/// leaves calling it, and inlining lets LLVM hoist the splatted `threshold` vector and
/// bit-weight constant out of the caller's loop.
#[inline(always)]
pub(crate) fn bytes_ge_mask_64(values: &[u8; 64], threshold: u8) -> u64 {
    let (chunks, _) = values.as_chunks::<16>();
    u64::from(bytes_ge_mask_16(&chunks[0], threshold))
        | (u64::from(bytes_ge_mask_16(&chunks[1], threshold)) << 16)
        | (u64::from(bytes_ge_mask_16(&chunks[2], threshold)) << 32)
        | (u64::from(bytes_ge_mask_16(&chunks[3], threshold)) << 48)
}

/// Packs `values.len()` (`<= 64`) comparisons `values[i] >= threshold` into the low bits
/// of an LSB-first `u64` mask (bits at and above `values.len()` are zero).
#[inline]
pub(crate) fn bytes_ge_mask_tail(values: &[u8], threshold: u8) -> u64 {
    debug_assert!(values.len() <= 64);
    let (chunks, remainder) = values.as_chunks::<16>();
    let mut mask = 0_u64;
    for (index, chunk) in chunks.iter().enumerate() {
        mask |= u64::from(bytes_ge_mask_16(chunk, threshold)) << (index * 16);
    }
    if !remainder.is_empty() {
        let mut last = 0_u16;
        for (bit, &value) in remainder.iter().enumerate() {
            last |= u16::from(value >= threshold) << bit;
        }
        mask |= u64::from(last) << (chunks.len() * 16);
    }
    mask
}

#[cfg(test)]
mod swar_tests {
    use super::*;

    fn select_bit_reference(mask: u64, rank: u32) -> u32 {
        let mut seen = 0_u32;
        for bit in 0_u32..64 {
            if (mask >> bit) & 1 != 0 {
                if seen == rank {
                    return bit;
                }
                seen += 1;
            }
        }
        64
    }

    #[test]
    fn select_bit_exhaustive_edge_cases_and_random_masks() {
        // Every single-bit mask `1 << b` across ranks 0, 1, 63, 64, MAX.
        for bit in 0_u32..64 {
            let mask = 1_u64 << bit;
            assert_eq!(select_bit(mask, 0), bit);
            for rank in [1_u32, 2, 63, 64, u32::MAX] {
                assert_eq!(select_bit(mask, rank), 64);
            }
        }

        // All-zeros, all-ones, alternating, and byte-boundary masks across all ranks 0..=65.
        let special_masks = [
            0_u64,
            u64::MAX,
            1_u64 << 63,
            1_u64 | (1_u64 << 63),
            0x5555_5555_5555_5555,
            0xAAAA_AAAA_AAAA_AAAA,
            0x0101_0101_0101_0101,
            0x8080_8080_8080_8080,
            0x00FF_00FF_00FF_00FF,
            0xFF00_FF00_FF00_FF00,
            0x0000_0000_FFFF_FFFF,
            0xFFFF_FFFF_0000_0000,
        ];
        for mask in special_masks {
            for rank in (0_u32..=65).chain([u32::MAX]) {
                assert_eq!(
                    select_bit(mask, rank),
                    select_bit_reference(mask, rank),
                    "mask={mask:#018x} rank={rank}"
                );
            }
        }

        // Deterministic pseudo-random masks across every valid rank plus boundary rank.
        let mut state = 0xD1B5_4A32_D192_ED03_u64;
        for _ in 0..2_000 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let ones = state.count_ones();
            for rank in 0..=ones.min(64) {
                assert_eq!(
                    select_bit(state, rank),
                    select_bit_reference(state, rank),
                    "mask={state:#018x} rank={rank}"
                );
            }
        }
    }

    #[test]
    fn bytes_ge_mask_64_and_tail_match_scalar_for_all_thresholds() {
        let mut ramp = [0_u8; 64];
        for (i, slot) in ramp.iter_mut().enumerate() {
            *slot = u8::try_from((i * 4 + (i & 3)) & 0xFF).unwrap();
        }
        let mut boundaries = [0_u8; 64];
        for (i, slot) in boundaries.iter_mut().enumerate() {
            *slot = [0_u8, 1, 126, 127, 128, 129, 254, 255][i & 7];
        }
        for values in [
            &ramp,
            &boundaries,
            &[0_u8; 64],
            &[128_u8; 64],
            &[255_u8; 64],
        ] {
            for threshold in 0_u8..=255 {
                let mut expected = 0_u64;
                for (bit, &v) in values.iter().enumerate() {
                    expected |= u64::from(v >= threshold) << bit;
                }
                assert_eq!(
                    bytes_ge_mask_64(values, threshold),
                    expected,
                    "threshold={threshold}"
                );
            }
        }
        for len in 0_usize..=64 {
            let slice = &ramp[..len];
            for threshold in [0_u8, 1, 64, 127, 128, 200, 255] {
                let mut expected = 0_u64;
                for (bit, &v) in slice.iter().enumerate() {
                    expected |= u64::from(v >= threshold) << bit;
                }
                assert_eq!(
                    bytes_ge_mask_tail(slice, threshold),
                    expected,
                    "len={len} threshold={threshold}"
                );
            }
        }
    }
}
