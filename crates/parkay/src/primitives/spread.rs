//! Spreading dense fixed-width values (or mapped dictionary indices) into sparse output
//! rows guided by a validity bitmap.
//!
//! For a validity bitmap (LSB-first, `1` = valid, `0` = null), each valid row receives
//! the next `W`-byte value from `src`, and each null row's bytes in `dst` are left
//! unspecified. Written once over `[[u8; W]]` so every width known at compile time shares
//! one kernel with zero `unsafe`: `INT32`/`FLOAT` (`W = 4`), `INT64`/`DOUBLE` (`W = 8`),
//! and the 2-, 16-, and 32-byte values of float16, UUIDs, and decimals. Values whose width
//! is known only at run time (`FIXED_LEN_BYTE_ARRAY`) are spread one run of valid rows at a
//! time ([`spread_values_width`]), and one-bit values (`BOOLEAN`) by a bit-level deposit
//! ([`spread_bits`]).

use super::bitmap::{
    BITS_AT_WINDOW, BitCursor, BitMaskSlice, Bits, BitsMut, bits_at, copy_bits, fill_bits,
};
use super::bytes::copy_bytes_slack;

/// Packed 8-lane prefix-sum offsets and popcount indexed by an 8-bit validity mask.
///
/// Layout of `SPREAD_PACKED[mask]`:
/// - bits `(i - 1) * 3 .. i * 3` for `i in 1..=7`: number of `1` bits strictly below
///   bit `i` in `mask` (always in `0..=7`; lane 0's offset is always `0`).
/// - bits `21..25`: total popcount `mask.count_ones()` (`0..=8`).
pub(crate) const SPREAD_PACKED: [u32; 256] = {
    let mut table = [0_u32; 256];
    let mut mask = 0_usize;
    while mask < 256 {
        let mut entry = 0_u32;
        let mut rank = 0_u32;
        let mut lane = 0_usize;
        while lane < 8 {
            if lane > 0 {
                entry |= rank << ((lane - 1) * 3);
            }
            if (mask >> lane) & 1 != 0 {
                rank += 1;
            }
            lane += 1;
        }
        entry |= rank << 21;
        table[mask] = entry;
        mask += 1;
    }
    table
};

/// The valid rows below row `lane` (`0..8`) of the validity byte whose [`SPREAD_PACKED`]
/// entry is `packed`.
#[inline(always)]
pub(crate) const fn valid_below(packed: u32, lane: usize) -> u32 {
    if lane == 0 {
        0
    } else {
        (packed >> ((lane - 1) * 3)) & 7
    }
}

/// The valid rows of the validity byte whose [`SPREAD_PACKED`] entry is `packed`.
#[inline(always)]
pub(crate) const fn valid_in_byte(packed: u32) -> u32 {
    packed >> 21
}

/// Spreads the dense `W`-byte values of `src` into the rows of `dst`, placing values at
/// the rows whose bit in `validity` is `1`.
///
/// `dst` holds `dst.len() / W` rows, and `src` exactly `validity.ones_count` values.
/// Null rows' bytes in `dst` are unspecified.
///
/// # Panics
///
/// Panics if `src` or `dst` is not a whole number of values, if `src` does not hold
/// `validity.ones_count` of them, or if `validity` is shorter than the rows.
pub(crate) fn spread_values<const W: usize>(
    src: &[u8],
    validity: BitMaskSlice<'_>,
    dst: &mut [u8],
) {
    const { assert!(W > 0) };
    let row_count = dst.len() / W;
    let valid_count = validity.ones_count as usize;
    assert_eq!(dst.len(), row_count * W);
    assert_eq!(src.len(), valid_count * W);
    assert!(valid_count <= row_count);
    assert!((validity.bit_offset + row_count).div_ceil(8) <= validity.bytes.len());

    if valid_count == row_count {
        dst.copy_from_slice(src);
        return;
    }
    if valid_count == 0 {
        return;
    }

    let (src_vals, _) = src.as_chunks::<W>();
    spread_mapped::<W, [u8; W], _>(
        src_vals,
        validity.bytes,
        validity.bit_offset,
        dst,
        row_count,
        |v| v,
    );
}

/// Fused spread kernel that maps each dense source element through `map` while spreading
/// into `row_count` output rows in `dst`.
///
/// Used by [`spread_values`] (identity map) and by nullable narrow-code dictionary
/// kernels (fused code emission + spread in a single pass with no staging buffer).
///
/// `map` must be pure (side-effect-free) and total over every element in `src_vals`: the
/// branchless path invokes `map` for null slots as well (re-reading valid elements and
/// padding the tail with `src_vals[0]`), leaving those null output slots unspecified.
///
/// # Panics
///
/// Panics if slice lengths do not match `row_count`, `src_vals.len()`, and `bit_offset`.
pub(crate) fn spread_mapped<const W: usize, S: Copy, F: Fn(S) -> [u8; W]>(
    src_vals: &[S],
    validity: &[u8],
    bit_offset: usize,
    dst: &mut [u8],
    row_count: usize,
    map: F,
) {
    const { assert!(W > 0) };
    let valid_count = src_vals.len();
    assert_eq!(dst.len(), row_count * W);
    assert!(valid_count <= row_count);
    assert!((bit_offset + row_count).div_ceil(8) <= validity.len());

    if valid_count == 0 {
        return;
    }

    let (dst_vals, _) = dst.as_chunks_mut::<W>();

    let mut src_idx = 0_usize;
    let mut dst_idx = 0_usize;

    // Align `validity` to a byte boundary with at most 7 scalar rows.
    let sub = bit_offset & 7;
    if sub != 0 {
        let prefix = (8 - sub).min(row_count);
        let byte = validity[bit_offset >> 3] >> sub;
        src_idx = spread_tail_bits(src_vals, src_idx, &mut dst_vals[..prefix], byte, &map);
        dst_idx = prefix;
    }

    let remaining_rows = row_count - dst_idx;
    let full_bytes = remaining_rows >> 3;
    let tail_bits = remaining_rows & 7;
    let validity_byte_start = (bit_offset + dst_idx) >> 3;
    let validity_bytes = &validity[validity_byte_start..validity_byte_start + full_bytes];

    if valid_count <= row_count / 4 {
        // Dense nulls (>= 75% null): scatter only the valid positions via
        // `trailing_zeros`, skipping null slots completely.
        src_idx = spread_sparse_valid(
            src_vals,
            src_idx,
            validity_bytes,
            &mut dst_vals[dst_idx..dst_idx + full_bytes * 8],
            &map,
        );
    } else {
        // Mixed and sparse nulls (< 75% null): branchless packed-LUT spread.
        src_idx = spread_branchless(
            src_vals,
            src_idx,
            validity_bytes,
            &mut dst_vals[dst_idx..dst_idx + full_bytes * 8],
            &map,
        );
    }
    dst_idx += full_bytes * 8;

    // Final partial byte (0..7 rows).
    if tail_bits != 0 {
        let byte = validity[validity_byte_start + full_bytes];
        src_idx = spread_tail_bits(src_vals, src_idx, &mut dst_vals[dst_idx..], byte, &map);
    }

    debug_assert_eq!(src_idx, valid_count);
}

/// Scatters mapped dense values into `dst` by iterating only over set (`1`) bits of
/// `validity_bytes`, optimal when most rows are null.
///
/// Kept out of line (called at most once per batch/block) so the inner loop has full
/// scratch-register budget instead of competing with `ColumnReader::read`'s state.
#[inline(never)]
fn spread_sparse_valid<const W: usize, S: Copy, F: Fn(S) -> [u8; W]>(
    src_vals: &[S],
    mut src_idx: usize,
    validity_bytes: &[u8],
    dst: &mut [[u8; W]],
    map: &F,
) -> usize {
    debug_assert_eq!(dst.len(), validity_bytes.len() * 8);
    let (validity_words, validity_rem) = validity_bytes.as_chunks::<8>();
    let (dst_words, dst_rem) = dst.as_chunks_mut::<64>();

    for (word_bytes, dst_64) in validity_words.iter().zip(dst_words.iter_mut()) {
        let mut word = u64::from_le_bytes(*word_bytes);
        if word == 0 {
            continue;
        }
        let ones = word.count_ones() as usize;
        let src_slice = &src_vals[src_idx..src_idx + ones];
        src_idx += ones;
        for &val in src_slice {
            let tz = (word.trailing_zeros() as usize) & 63;
            dst_64[tz] = map(val);
            word &= word - 1;
        }
    }

    let (dst_rem_8s, _) = dst_rem.as_chunks_mut::<8>();
    for (&byte, dst_8) in validity_rem.iter().zip(dst_rem_8s.iter_mut()) {
        src_idx = spread_tail_bits(src_vals, src_idx, dst_8, byte, map);
    }
    src_idx
}

/// Applies the packed 8-lane LUT for `byte` to `window` and writes 8 output values
/// directly into `dst_8`.
///
/// Writing each lane straight into `dst_8` (rather than building an intermediate `[T; 8]`
/// via `std::array::from_fn`) lets LLVM stream loads to stores without stack spills on
/// wide elements (`W = 16`, `W = 32`).
#[inline(always)]
fn spread_byte_window<const W: usize, S: Copy, F: Fn(S) -> [u8; W]>(
    window: &[S],
    byte: u8,
    dst_8: &mut [[u8; W]; 8],
    map: &F,
) -> usize {
    debug_assert!(window.len() >= 8);
    let packed = SPREAD_PACKED[usize::from(byte)];
    dst_8[0] = map(window[0]);
    dst_8[1] = map(window[valid_below(packed, 1) as usize]);
    dst_8[2] = map(window[valid_below(packed, 2) as usize]);
    dst_8[3] = map(window[valid_below(packed, 3) as usize]);
    dst_8[4] = map(window[valid_below(packed, 4) as usize]);
    dst_8[5] = map(window[valid_below(packed, 5) as usize]);
    dst_8[6] = map(window[valid_below(packed, 6) as usize]);
    dst_8[7] = map(window[valid_below(packed, 7) as usize]);
    valid_in_byte(packed) as usize
}

/// Branchless packed-LUT spread over byte-aligned `validity_bytes` into `dst`.
///
/// Kept out of line so LLVM hoists the `SPREAD_PACKED` address outside the loop and uses
/// paired `stp` stores across all 8 lanes instead of spilling into `ColumnReader::read`'s
/// register pressure. When fewer than 8 source values remain at the end of a block, the
/// remainder is staged into a padded 15-element stack buffer so even the final bytes stay
/// branchless (eliminating per-bit mispredicts on short 512-row dictionary blocks).
#[inline(never)]
fn spread_branchless<const W: usize, S: Copy, F: Fn(S) -> [u8; W]>(
    src_vals: &[S],
    mut src_idx: usize,
    validity_bytes: &[u8],
    dst: &mut [[u8; W]],
    map: &F,
) -> usize {
    debug_assert_eq!(dst.len(), validity_bytes.len() * 8);
    let (dst_8s, _) = dst.as_chunks_mut::<8>();
    let mut byte_idx = 0_usize;

    if let Some(src_limit) = src_vals.len().checked_sub(8) {
        for (&byte, dst_8) in validity_bytes.iter().zip(dst_8s.iter_mut()) {
            if src_idx > src_limit {
                break;
            }
            let window = &src_vals[src_idx..src_idx + 8];
            src_idx += spread_byte_window(window, byte, dst_8, map);
            byte_idx += 1;
        }
    }

    if byte_idx < validity_bytes.len() {
        let rem = src_vals.len() - src_idx;
        if rem > 0 {
            // `rem <= 7`: copy into a 15-element stack buffer padded with `src_vals[0]`
            // so `tail[tail_idx..tail_idx + 8]` stays in bounds for every remaining byte.
            let mut tail = [src_vals[0]; 15];
            for (dst_slot, &src_val) in tail.iter_mut().zip(&src_vals[src_idx..]) {
                *dst_slot = src_val;
            }
            let mut tail_idx = 0_usize;
            for (&byte, dst_8) in validity_bytes[byte_idx..]
                .iter()
                .zip(dst_8s[byte_idx..].iter_mut())
            {
                if byte == 0 {
                    continue;
                }
                if tail_idx > 7 {
                    break;
                }
                let window = &tail[tail_idx..tail_idx + 8];
                tail_idx += spread_byte_window(window, byte, dst_8, map);
            }
            src_idx += tail_idx;
        }
    }
    src_idx
}

/// Calls `copy_run(dense_index, row, count)` for each run of `count` valid rows starting
/// at `row`, among the `row_count` rows whose validity starts at bit `bit_offset`, in row
/// order. `dense_index` is the number of valid rows before the run. Returns the number of
/// valid rows.
///
/// A run that crosses a 56-row window is reported in two parts. This is the spread for
/// values whose width is known only at run time: one copy per run of valid rows, instead
/// of one per row, so a column with few nulls costs a few large copies.
#[inline]
pub(crate) fn for_each_set_run(
    validity: &[u8],
    bit_offset: usize,
    row_count: usize,
    mut copy_run: impl FnMut(usize, usize, usize),
) -> usize {
    debug_assert!((bit_offset + row_count).div_ceil(8) <= validity.len());
    let mut window_start = 0_usize;
    let mut dense_index = 0_usize;
    // Bounded: every pass moves `window_start` forward by at least one row.
    while window_start < row_count {
        let window_rows = (row_count - window_start).min(BITS_AT_WINDOW);
        let mask = (1_u64 << window_rows) - 1;
        let mut bits = bits_at(validity, bit_offset + window_start) & mask;
        let mut row = window_start;
        // Bounded: every pass clears at least one set bit of `bits`.
        while bits != 0 {
            let nulls = bits.trailing_zeros();
            bits >>= nulls;
            // `bits` has at most `BITS_AT_WINDOW` set, so this shift is below 64.
            let valid = bits.trailing_ones();
            bits >>= valid;
            row += nulls as usize;
            copy_run(dense_index, row, valid as usize);
            row += valid as usize;
            dense_index += valid as usize;
        }
        window_start += window_rows;
    }
    dense_index
}

/// Spreads the dense `width`-byte values of `src` into the rows of `dst` whose bit in
/// `validity` is `1`: the counterpart of [`spread_values`] for a width known only at run
/// time, such as a `FIXED_LEN_BYTE_ARRAY` column's.
///
/// `dst` holds `dst.len() / width` rows, and `src` exactly `validity.ones_count` values.
/// Null rows' bytes in `dst` are unspecified.
///
/// # Panics
///
/// Panics if `width` is `0`, if `src` or `dst` is not a whole number of values, if `src`
/// does not hold `validity.ones_count` of them, or if `validity` is shorter than the rows.
pub(crate) fn spread_values_width(
    src: &[u8],
    validity: BitMaskSlice<'_>,
    dst: &mut [u8],
    width: usize,
) {
    assert_ne!(width, 0);
    assert_eq!(src.len(), validity.ones_count as usize * width);
    assert!(dst.len().is_multiple_of(width));
    let row_count = dst.len() / width;
    let valid_count = validity.ones_count as usize;
    assert!(valid_count <= row_count);
    assert!((validity.bit_offset + row_count).div_ceil(8) <= validity.bytes.len());
    if valid_count == 0 {
        return;
    }
    if valid_count == row_count {
        dst.copy_from_slice(src);
        return;
    }
    // A run of at most 32 bytes is copied as a fixed 32-byte block where both sides have
    // room: the bytes past the run land on rows that are null or written next, and runs
    // average two rows at half nulls, where a `memcpy` call per run would dominate.
    let spread_count = for_each_set_run(
        validity.bytes,
        validity.bit_offset,
        row_count,
        |dense, row, count| {
            copy_bytes_slack(src, dense * width, dst, row * width, count * width);
        },
    );
    debug_assert_eq!(spread_count * width, src.len());
}

/// Spreads the dense `width`-byte values at the tail of `dst`, `validity.ones_count` of
/// them, forward into the rows of `dst` whose bit in `validity` is `1`, in place: for
/// values decoded straight into the output rather than onto the stack.
///
/// A run's rows never start after its dense values, nor end after the next run's start,
/// so runs copied in row order read only values not yet overwritten. Each run is one
/// copy of its exact size: a fixed 32-byte block could overwrite the next run's values.
/// Null rows' bytes in `dst` are unspecified.
///
/// # Panics
///
/// Panics if `width` is `0`, if `dst` is not a whole number of values or holds fewer
/// rows than `validity.ones_count`, or if `validity` is shorter than the rows.
pub(crate) fn spread_values_width_in_place(
    dst: &mut [u8],
    validity: BitMaskSlice<'_>,
    width: usize,
) {
    assert_ne!(width, 0);
    assert!(dst.len().is_multiple_of(width));
    let row_count = dst.len() / width;
    let valid_count = validity.ones_count as usize;
    assert!(valid_count <= row_count);
    assert!((validity.bit_offset + row_count).div_ceil(8) <= validity.bytes.len());
    if valid_count == 0 || valid_count == row_count {
        return;
    }
    let dense_start = (row_count - valid_count) * width;
    let spread_count = for_each_set_run(
        validity.bytes,
        validity.bit_offset,
        row_count,
        |dense, row, count| {
            let source = dense_start + dense * width;
            let destination = row * width;
            debug_assert!(destination <= source);
            if destination < source {
                dst.copy_within(source..source + count * width, destination);
            }
        },
    );
    debug_assert_eq!(spread_count, valid_count);
}

/// Spreads the dense bits of `dense` (`BOOLEAN` values) into the `row_count` rows of
/// `dst` whose bit in `validity` is `1`: a bit-level deposit, 56 rows at a time. A null
/// row's bit is written as `0`, as are the bits after the rows in their last byte
/// ([`BitCursor`]).
///
/// # Panics
///
/// Panics if `validity` or `dst` holds fewer than `row_count` bits from its offset, or
/// `dense` fewer than `validity.ones_count`.
pub(crate) fn spread_bits(
    dense: Bits<'_>,
    validity: BitMaskSlice<'_>,
    dst: BitsMut<'_>,
    row_count: usize,
) {
    let valid_count = validity.ones_count as usize;
    assert!((dense.bit_offset + valid_count).div_ceil(8) <= dense.bytes.len());
    assert!((validity.bit_offset + row_count).div_ceil(8) <= validity.bytes.len());
    assert!((dst.bit_offset + row_count).div_ceil(8) <= dst.bytes.len());
    assert!(valid_count <= row_count);
    if valid_count == 0
        && let Ok(count) = u32::try_from(row_count)
    {
        fill_bits(dst, count, false);
        return;
    }
    if valid_count == row_count {
        copy_bits(dense, dst, row_count);
        return;
    }
    let mut cursor = BitCursor::new(dst.bytes, dst.bit_offset);
    let mut dense_bit = dense.bit_offset;
    let mut row = 0_usize;
    // Bounded: every pass moves `row` forward by at least one row.
    while row < row_count {
        let window_rows = (row_count - row).min(BITS_AT_WINDOW);
        let window_rows_u32 = u32::try_from(window_rows).unwrap_or(0);
        let window_mask = u64::MAX >> (64 - window_rows);
        let valid = bits_at(validity.bytes, validity.bit_offset + row) & window_mask;
        let values = bits_at(dense.bytes, dense_bit);
        let (deposited, window_valid_count) = deposit_bits(values, valid);
        dense_bit += window_valid_count;
        // `window_rows` is in `1..=56`.
        cursor.push_word(dst.bytes, deposited, window_rows_u32);
        row += window_rows;
    }
    cursor.finish(dst.bytes);
    debug_assert_eq!(dense_bit - dense.bit_offset, valid_count);
}

/// For each 4-bit validity mask `m` (`0..16`) and 4-bit dense value nibble `v` (`0..16`),
/// at `(m << 4) | v`: the lowest `m.count_ones()` bits of `v` placed, in order, at the set
/// bits of `m` (upper 4 bits are always `0`).
///
/// 256 bytes (4 cache lines) total, indexed by a `u8` so every lookup is in bounds by
/// construction with no bounds check.
static DEPOSIT_NIBBLES: [u8; 256] = {
    let mut table = [0_u8; 256];
    let mut mask = 0_usize;
    while mask < 16 {
        let mut value = 0_usize;
        while value < 16 {
            let mut out = 0_u8;
            let mut next = 0_usize;
            let mut bit = 0_usize;
            while bit < 4 {
                if (mask >> bit) & 1 != 0 {
                    if (value >> next) & 1 != 0 {
                        out |= 1 << bit;
                    }
                    next += 1;
                }
                bit += 1;
            }
            table[(mask << 4) | value] = out;
            value += 1;
        }
        mask += 1;
    }
    table
};

/// Places the low bits of `values`, in order, at the set bits of `valid` (whose bits past
/// the 56th are `0`) and returns `(deposited, valid_count)`: a branchless software `PDEP`
/// backed by the 256-byte [`DEPOSIT_NIBBLES`] table.
///
/// Parallel SWAR computes every nibble popcount and every byte's cumulative bit shift up
/// front so all 14 nibble lookups are independent (no loop-carried shift chain) and the
/// total popcount is recovered without a GP-to-SIMD crossing.
#[inline]
fn deposit_bits(values: u64, valid: u64) -> (u64, usize) {
    debug_assert_eq!(valid >> BITS_AT_WINDOW, 0);

    let pairs = valid - ((valid >> 1) & 0x5555_5555_5555_5555);
    let nibble_counts = (pairs & 0x3333_3333_3333_3333) + ((pairs >> 2) & 0x3333_3333_3333_3333);
    let byte_counts = (nibble_counts + (nibble_counts >> 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    // Inclusive prefix sum of per-byte popcounts: byte 7 holds total popcount (`<= 56`),
    // and shifting left by 8 gives each byte's exclusive starting bit offset in `values`.
    let prefix = byte_counts.wrapping_mul(0x0101_0101_0101_0101);
    let valid_count = (prefix >> 56) as usize;
    let shift_bytes = (prefix << 8).to_le_bytes();
    let mask_bytes = valid.to_le_bytes();
    let nibble_bytes = nibble_counts.to_le_bytes();

    let mut out_bytes = [0_u8; 8];
    for byte in 0..BITS_AT_WINDOW / 8 {
        let mask = mask_bytes[byte];
        let byte_vals = (values >> shift_bytes[byte]).to_le_bytes()[0];
        let lo_count = nibble_bytes[byte] & 0x0F;
        let lo_index = (mask << 4) | (byte_vals & 0x0F);
        let hi_index = (mask & 0xF0) | ((byte_vals >> lo_count) & 0x0F);
        out_bytes[byte] =
            DEPOSIT_NIBBLES[usize::from(lo_index)] | (DEPOSIT_NIBBLES[usize::from(hi_index)] << 4);
    }
    (u64::from_le_bytes(out_bytes), valid_count)
}

/// Spreads `dst.len()` (`1..=8`) rows using the lowest bits of `byte`, returning the
/// updated `src_idx`.
fn spread_tail_bits<const W: usize, S: Copy, F: Fn(S) -> [u8; W]>(
    src: &[S],
    mut src_idx: usize,
    dst: &mut [[u8; W]],
    mut byte: u8,
    map: &F,
) -> usize {
    for slot in dst {
        if (byte & 1) != 0 {
            *slot = map(src[src_idx]);
            src_idx += 1;
        }
        byte >>= 1;
    }
    src_idx
}

#[cfg(test)]
mod tests {
    use super::super::bitmap::count_ones_bits;
    use super::*;

    fn bit_at(bytes: &[u8], index: usize) -> bool {
        (bytes[index >> 3] >> (index & 7)) & 1 != 0
    }

    fn verify_spread<const W: usize>(validity: &[u8], bit_offset: usize, row_count: usize) {
        let valid_count = count_ones_bits(validity, bit_offset, row_count) as usize;
        let src: Vec<u8> = (0..valid_count * W)
            .map(|i| u8::try_from((i.wrapping_mul(37).wrapping_add(11)) & 0xFF).unwrap())
            .collect();
        let mut dst = vec![0xCC_u8; row_count * W];
        let window = BitMaskSlice {
            bytes: validity,
            bit_offset,
            ones_count: u32::try_from(valid_count).unwrap(),
        };
        spread_values::<W>(&src, window, &mut dst);

        let mut expected_src = 0_usize;
        for row in 0..row_count {
            if bit_at(validity, bit_offset + row) {
                assert_eq!(
                    &dst[row * W..(row + 1) * W],
                    &src[expected_src * W..(expected_src + 1) * W],
                    "W={W}, bit_offset={bit_offset}, row={row}/{row_count}"
                );
                expected_src += 1;
            }
        }
        assert_eq!(expected_src, valid_count);
    }

    #[test]
    fn spread_handles_all_valid_all_null_and_every_byte_pattern() {
        // Every possible 8-bit validity mask (0..=255) back to back.
        let all_masks: Vec<u8> = (0_u8..=255).collect();
        for bit_offset in 0_usize..16 {
            for row_count in [0, 1, 2, 7, 8, 9, 63, 64, 65, 130, 2000] {
                verify_spread::<4>(&all_masks, bit_offset, row_count);
                verify_spread::<8>(&all_masks, bit_offset, row_count);
            }
        }
        let all_ones = vec![0xFF_u8; 32];
        let all_zeros = vec![0x00_u8; 32];
        for bit_offset in [0, 3, 7] {
            verify_spread::<4>(&all_ones, bit_offset, 200);
            verify_spread::<8>(&all_ones, bit_offset, 200);
            verify_spread::<4>(&all_zeros, bit_offset, 200);
            verify_spread::<8>(&all_zeros, bit_offset, 200);
        }
        // Density threshold boundaries (12.5%, 25%, 37.5%, 87.5% valid).
        for byte_pattern in [0x01_u8, 0x81, 0x85, 0xFE] {
            let validity = vec![byte_pattern; 128];
            for bit_offset in [0, 1, 5, 7] {
                for row_count in [1, 7, 8, 63, 64, 65, 128, 255, 256, 257, 900] {
                    verify_spread::<4>(&validity, bit_offset, row_count);
                    verify_spread::<8>(&validity, bit_offset, row_count);
                }
            }
        }
        // Very sparse valid bits with all-zero 64-bit words between set bits.
        let mut mostly_null = vec![0_u8; 64];
        mostly_null[0] = 0x04;
        mostly_null[23] = 0x80;
        mostly_null[50] = 0x01;
        for bit_offset in [0, 2, 7] {
            verify_spread::<4>(&mostly_null, bit_offset, 500);
            verify_spread::<8>(&mostly_null, bit_offset, 500);
        }
    }

    /// What spreading `src` over the valid rows does, one row at a time.
    fn spread_reference(
        src: &[u8],
        validity: &[u8],
        bit_offset: usize,
        dst: &mut [u8],
        width: usize,
    ) {
        let mut dense = src.chunks_exact(width);
        for (row, out) in dst.chunks_exact_mut(width).enumerate() {
            if bit_at(validity, bit_offset + row) {
                out.copy_from_slice(dense.next().unwrap());
            }
        }
        assert!(dense.next().is_none());
    }

    fn verify_spread_width(validity: &[u8], bit_offset: usize, row_count: usize, width: usize) {
        let valid_count = count_ones_bits(validity, bit_offset, row_count) as usize;
        let src: Vec<u8> = (0..valid_count * width)
            .map(|i| u8::try_from(i.wrapping_mul(31).wrapping_add(7) & 0xFF).unwrap())
            .collect();
        let mut expected = vec![0xCC_u8; row_count * width];
        spread_reference(&src, validity, bit_offset, &mut expected, width);
        let mut dst = vec![0xCC_u8; row_count * width];
        let window = BitMaskSlice {
            bytes: validity,
            bit_offset,
            ones_count: u32::try_from(valid_count).unwrap(),
        };
        spread_values_width(&src, window, &mut dst, width);
        // Null rows' bytes are unspecified, so only valid rows are compared.
        for (row, (got, want)) in dst
            .chunks_exact(width)
            .zip(expected.chunks_exact(width))
            .enumerate()
        {
            if bit_at(validity, bit_offset + row) {
                assert_eq!(
                    got, want,
                    "width={width}, bit_offset={bit_offset}, row={row}/{row_count}"
                );
            }
        }
    }

    #[test]
    fn spread_of_any_width_matches_a_row_by_row_spread() {
        let all_masks: Vec<u8> = (0_u8..=255).collect();
        let mostly_null: Vec<u8> = (0_u8..=255).map(|byte| byte & 0x11).collect();
        let all_ones = vec![0xFF_u8; 64];
        let all_zeros = vec![0x00_u8; 64];
        for validity in [&all_masks, &mostly_null, &all_ones, &all_zeros] {
            for width in [1, 2, 3, 12, 16, 33] {
                for bit_offset in [0, 1, 7, 8, 13] {
                    for row_count in [0, 1, 7, 55, 56, 57, 63, 64, 65, 130, 400] {
                        verify_spread_width(validity, bit_offset, row_count, width);
                    }
                }
            }
        }
    }

    /// Checks `spread_bits` against a bit-by-bit spread: each valid row takes the next
    /// dense bit, a null row's bit is `0`, the bits after the rows in their last byte are
    /// `0`, and the bits below `dst_off` and past the spread's last byte are kept.
    fn verify_spread_bits(
        dense: &[u8],
        dense_off: usize,
        validity: &[u8],
        validity_off: usize,
        dst_off: usize,
        row_count: usize,
    ) {
        let valid_count = count_ones_bits(validity, validity_off, row_count);
        // `dense` holds exactly the bits spread, so the last window reads the end of a
        // borrowed slice with no padding.
        let dense = &dense[..(dense_off + valid_count as usize).div_ceil(8)];
        let dst_len = (dst_off + row_count).div_ceil(8) + 1;
        let mut dst = vec![0x5A_u8; dst_len];
        let before = dst.clone();
        spread_bits(
            Bits {
                bytes: dense,
                bit_offset: dense_off,
            },
            BitMaskSlice {
                bytes: validity,
                bit_offset: validity_off,
                ones_count: valid_count,
            },
            BitsMut {
                bytes: &mut dst,
                bit_offset: dst_off,
            },
            row_count,
        );
        for i in 0..dst_off {
            assert_eq!(bit_at(&dst, i), bit_at(&before, i), "prefix bit {i}");
        }
        let mut dense_index = dense_off;
        for row in 0..row_count {
            let expected = if bit_at(validity, validity_off + row) {
                dense_index += 1;
                bit_at(dense, dense_index - 1)
            } else {
                false
            };
            assert_eq!(
                bit_at(&dst, dst_off + row),
                expected,
                "row {row}/{row_count} (dense_off={dense_off}, validity_off={validity_off}, \
                 dst_off={dst_off})"
            );
        }
        let end_byte = (dst_off + row_count).div_ceil(8);
        assert_eq!(
            dst[end_byte..],
            before[end_byte..],
            "bytes after the spread"
        );
        if row_count > 0 {
            for i in dst_off + row_count..end_byte * 8 {
                assert!(!bit_at(&dst, i), "bit {i} after the rows");
            }
        }
    }

    #[test]
    fn spread_bits_matches_bit_by_bit_for_all_alignments() {
        let dense: Vec<u8> = (0_u8..=255)
            .map(|i| i.wrapping_mul(59).wrapping_add(3))
            .collect();
        let all_masks: Vec<u8> = (0_u8..=255).collect();
        let mostly_null: Vec<u8> = (0_u8..=255).map(|byte| byte & 0x11).collect();
        let mostly_valid: Vec<u8> = (0_u8..=255).map(|byte| byte | 0xEE).collect();
        let all_ones = vec![0xFF_u8; 256];
        let all_zeros = vec![0x00_u8; 256];
        // Mixed windows: all-null 56-bit window, all-valid 56-bit window, mixed window,
        // all-null window, and partial tail.
        let mut mixed_windows = vec![0_u8; 256];
        for b in &mut mixed_windows[7..15] {
            *b = 0xFF;
        }
        mixed_windows[16] = 0b1010_0101;
        mixed_windows[28] = 0b0000_1111;
        for validity in [
            &all_masks,
            &mostly_null,
            &mostly_valid,
            &all_ones,
            &all_zeros,
            &mixed_windows,
        ] {
            for dense_off in [0, 1, 3, 7, 8, 13] {
                for validity_off in [0, 1, 5, 7, 8] {
                    for dst_off in [0, 1, 6, 7, 8, 9] {
                        for row_count in [0, 1, 7, 8, 9, 55, 56, 57, 63, 64, 65, 113, 230, 400] {
                            verify_spread_bits(
                                &dense,
                                dense_off,
                                validity,
                                validity_off,
                                dst_off,
                                row_count,
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn spread_values_width_and_in_place_handle_all_null_and_all_valid() {
        for width in [1_usize, 3, 12, 17] {
            for row_count in [0_usize, 1, 7, 16, 65] {
                let all_null = vec![0x00_u8; row_count.div_ceil(8) + 1];
                let all_valid = vec![0xFF_u8; row_count.div_ceil(8) + 1];
                let src: Vec<u8> = (0..row_count * width)
                    .map(|i| u8::try_from((i * 29 + 5) & 0xFF).unwrap())
                    .collect();

                for bit_offset in [0_usize, 3, 7] {
                    // `spread_values_width`: all-null leaves `dst` untouched.
                    let mut dst = vec![0xEE_u8; row_count * width];
                    spread_values_width(
                        &[],
                        BitMaskSlice {
                            bytes: &all_null,
                            bit_offset,
                            ones_count: 0,
                        },
                        &mut dst,
                        width,
                    );
                    assert_eq!(dst, vec![0xEE_u8; row_count * width]);

                    // `spread_values_width_in_place`: all-null leaves `dst` untouched.
                    let mut in_place = vec![0xDD_u8; row_count * width];
                    spread_values_width_in_place(
                        &mut in_place,
                        BitMaskSlice {
                            bytes: &all_null,
                            bit_offset,
                            ones_count: 0,
                        },
                        width,
                    );
                    assert_eq!(in_place, vec![0xDD_u8; row_count * width]);

                    // `spread_values_width_in_place`: all-valid leaves `dst` in place.
                    let mut in_place_valid = src.clone();
                    spread_values_width_in_place(
                        &mut in_place_valid,
                        BitMaskSlice {
                            bytes: &all_valid,
                            bit_offset,
                            ones_count: u32::try_from(row_count).unwrap(),
                        },
                        width,
                    );
                    assert_eq!(in_place_valid, src);
                }
            }
        }
    }

    #[test]
    fn spread_mapped_applies_map_across_sparse_and_branchless_paths() {
        let map = |code: u8| -> [u8; 4] { u32::from(code).wrapping_mul(0x0102_0304).to_le_bytes() };
        for pattern in [0x00_u8, 0x01, 0x81, 0x85, 0xFF] {
            let validity = vec![pattern; 32];
            for bit_offset in [0_usize, 3, 7] {
                for row_count in [0_usize, 1, 7, 8, 9, 64, 65, 200] {
                    let valid_count = count_ones_bits(&validity, bit_offset, row_count) as usize;
                    let src: Vec<u8> = (0..valid_count)
                        .map(|i| u8::try_from((i * 17 + 3) & 0xFF).unwrap())
                        .collect();
                    let mut dst = vec![0xAA_u8; row_count * 4];
                    spread_mapped::<4, u8, _>(
                        &src, &validity, bit_offset, &mut dst, row_count, map,
                    );
                    let mut expected_src = 0_usize;
                    for row in 0..row_count {
                        if bit_at(&validity, bit_offset + row) {
                            assert_eq!(
                                &dst[row * 4..(row + 1) * 4],
                                &map(src[expected_src]),
                                "pattern={pattern:#x} bit_offset={bit_offset} row={row}/{row_count}"
                            );
                            expected_src += 1;
                        }
                    }
                    assert_eq!(expected_src, valid_count);
                }
            }
        }
    }

    fn deposit_bits_reference(values: u64, valid: u64) -> (u64, usize) {
        let mut out = 0_u64;
        let mut next = 0_usize;
        for bit in 0..BITS_AT_WINDOW {
            if (valid >> bit) & 1 != 0 {
                if (values >> next) & 1 != 0 {
                    out |= 1_u64 << bit;
                }
                next += 1;
            }
        }
        (out, next)
    }

    #[test]
    fn deposit_bits_matches_reference_exhaustively_per_byte_and_multi_word() {
        // Exhaustive over all 256 byte masks and all 256 byte values in every byte lane.
        for lane in 0..BITS_AT_WINDOW / 8 {
            for mask in 0_u64..256 {
                let valid = mask << (lane * 8);
                for value in 0_u64..256 {
                    // Populate unused high bits of `values` with noise to verify masking.
                    let noisy = value | (!value << 8) | (0xA5A5_5A5A_u64 << 16);
                    assert_eq!(
                        deposit_bits(noisy, valid),
                        deposit_bits_reference(noisy, valid),
                        "lane={lane} mask={mask:#x} value={value:#x}"
                    );
                }
            }
        }

        // Edge cases and deterministic pseudo-random 56-bit patterns.
        let mask_56 = (1_u64 << BITS_AT_WINDOW) - 1;
        let fixed_cases = [
            (0_u64, 0_u64),
            (u64::MAX, 0_u64),
            (0_u64, mask_56),
            (u64::MAX, mask_56),
            (0xAAAA_AAAA_AAAA_AAAA, 0x0055_5555_5555_5555),
            (0x5555_5555_5555_5555, 0x00AA_AAAA_AAAA_AAAA),
            (1_u64, 1_u64 << 55),
            (u64::MAX, 1_u64 | (1_u64 << 55)),
        ];
        for (values, valid) in fixed_cases {
            assert_eq!(
                deposit_bits(values, valid),
                deposit_bits_reference(values, valid)
            );
        }

        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        for _ in 0..10_000 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let values = state;
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let valid = state & mask_56;
            assert_eq!(
                deposit_bits(values, valid),
                deposit_bits_reference(values, valid),
                "values={values:#x} valid={valid:#x}"
            );
        }
    }
}
