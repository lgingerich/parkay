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

/// Byte-shuffle table for 4-byte NEON `vqtbl1q_u8` spreading, indexed by a 4-bit
/// validity nibble (`0..16`).
///
/// Output lane `i in 0..4` maps to dense slot `rank` (`[rank * 4 .. rank * 4 + 4]`) when
/// bit `i` is set, or `[0x80; 4]` (zeroed by `vqtbl1q_u8`) when bit `i` is clear.
#[cfg(target_arch = "aarch64")]
const SPREAD4_SHUFFLE: [[u8; 16]; 16] = build_spread4_shuffle();

#[cfg(target_arch = "aarch64")]
const fn build_spread4_shuffle() -> [[u8; 16]; 16] {
    let mut table = [[0x80_u8; 16]; 16];
    let mut mask = 0_usize;
    while mask < 16 {
        let mut rank = 0_u8;
        let mut lane = 0_usize;
        while lane < 4 {
            if (mask >> lane) & 1 != 0 {
                let base = rank * 4;
                let dst = lane * 4;
                table[mask][dst] = base;
                table[mask][dst + 1] = base + 1;
                table[mask][dst + 2] = base + 2;
                table[mask][dst + 3] = base + 3;
                rank += 1;
            }
            lane += 1;
        }
        mask += 1;
    }
    table
}

// NEON `vqtbl1q_u8` 4-byte spread over whole byte-aligned validity bytes.
//
// Processes 8 rows (32 output bytes) per validity byte while at least 32 dense bytes
// remain so both 16-byte nibble loads stay in bounds. Returns
// `(bytes_processed, dense_bytes_consumed)`.
#[cfg(target_arch = "aarch64")]
fearless_simd::kernel!(
    fn spread_values_4_neon(
        neon: Neon,
        dense: &[u8],
        validity: &[u8],
        dst: &mut [u8],
    ) -> (usize, usize) {
        use core::arch::aarch64::{uint8x16_t, vqtbl1q_u8};
        use fearless_simd::{SimdBase, SimdInto, u8x16};

        let (dst_32s, _) = dst.as_chunks_mut::<32>();
        let mut bytes_processed = 0_usize;
        let mut dense_pos = 0_usize;

        for (&byte, dst_32) in validity.iter().zip(dst_32s.iter_mut()) {
            if dense_pos + 32 > dense.len() {
                break;
            }
            let (dst_lo, dst_hi) = dst_32.split_at_mut(16);

            let m0 = usize::from(byte & 0x0F);
            let v0: uint8x16_t = u8x16::from_slice(neon, &dense[dense_pos..dense_pos + 16]).into();
            let tbl0: uint8x16_t = u8x16::load_array_ref(neon, &SPREAD4_SHUFFLE[m0]).into();
            let out0: u8x16<_> = vqtbl1q_u8(v0, tbl0).simd_into(neon);
            out0.store_slice(dst_lo);
            dense_pos += (m0.count_ones() as usize) * 4;

            let m1 = usize::from(byte >> 4);
            let v1: uint8x16_t = u8x16::from_slice(neon, &dense[dense_pos..dense_pos + 16]).into();
            let tbl1: uint8x16_t = u8x16::load_array_ref(neon, &SPREAD4_SHUFFLE[m1]).into();
            let out1: u8x16<_> = vqtbl1q_u8(v1, tbl1).simd_into(neon);
            out1.store_slice(dst_hi);
            dense_pos += (m1.count_ones() as usize) * 4;

            bytes_processed += 1;
        }

        (bytes_processed, dense_pos)
    }
);

/// Runs [`spread_values_4_neon`] on the byte-aligned bulk of a 4-byte spread and finishes
/// any remaining full bytes and partial trailing bits with the scalar kernels.
#[cfg(target_arch = "aarch64")]
fn spread_values_4_neon_with_tail(
    neon: fearless_simd::Neon,
    src: &[u8],
    validity: BitMaskSlice<'_>,
    dst: &mut [u8],
) {
    let row_count = dst.len() / 4;
    let valid_count = validity.ones_count as usize;
    debug_assert_eq!(validity.bit_offset & 7, 0);

    let full_bytes = row_count >> 3;
    let tail_bits = row_count & 7;
    let validity_byte_start = validity.bit_offset >> 3;
    let validity_bytes = &validity.bytes[validity_byte_start..validity_byte_start + full_bytes];

    let (bytes_processed, dense_pos) = spread_values_4_neon(neon, src, validity_bytes, dst);
    debug_assert_eq!(dense_pos & 3, 0);

    let (src_vals, _) = src.as_chunks::<4>();
    let (dst_vals, _) = dst.as_chunks_mut::<4>();
    let mut src_idx = dense_pos >> 2;

    if bytes_processed < full_bytes {
        src_idx = spread_branchless::<4, [u8; 4], _>(
            src_vals,
            src_idx,
            &validity_bytes[bytes_processed..],
            &mut dst_vals[bytes_processed * 8..full_bytes * 8],
            &|v| v,
        );
    }

    if tail_bits != 0 {
        let byte = validity.bytes[validity_byte_start + full_bytes];
        src_idx = spread_tail_bits::<4, [u8; 4], _>(
            src_vals,
            src_idx,
            &mut dst_vals[full_bytes * 8..],
            byte,
            &|v| v,
        );
    }

    debug_assert_eq!(src_idx, valid_count);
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

    #[cfg(target_arch = "aarch64")]
    if W == 4
        && validity.bit_offset.is_multiple_of(8)
        && row_count >= 16
        && let Some(neon) = fearless_simd::Level::new().as_neon()
    {
        spread_values_4_neon_with_tail(neon, src, validity, dst);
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

/// Applies the packed 8-lane LUT for `byte` to `window` and stores 8 output values.
#[inline(always)]
fn spread_byte_window<const W: usize, S: Copy, F: Fn(S) -> [u8; W]>(
    window: &[S; 8],
    byte: u8,
    dst_8: &mut [[u8; W]; 8],
    map: &F,
) -> usize {
    let packed = SPREAD_PACKED[usize::from(byte)];
    *dst_8 = std::array::from_fn(|lane| map(window[valid_below(packed, lane) as usize]));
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

    for (&byte, dst_8) in validity_bytes.iter().zip(dst_8s.iter_mut()) {
        let Some(window) = src_vals.get(src_idx..).and_then(<[S]>::first_chunk::<8>) else {
            break;
        };
        src_idx += spread_byte_window(window, byte, dst_8, map);
        byte_idx += 1;
    }

    if byte_idx < validity_bytes.len() {
        let rem = src_vals.len() - src_idx;
        if rem > 0 {
            // `rem <= 7`: copy into a 15-element stack buffer padded with `src_vals[0]`
            // so `tail[tail_idx..tail_idx + 8]` stays in bounds for every remaining byte.
            let mut tail = [src_vals[0]; 15];
            tail[..rem].copy_from_slice(&src_vals[src_idx..]);
            let mut tail_idx = 0_usize;
            for (&byte, dst_8) in validity_bytes[byte_idx..]
                .iter()
                .zip(dst_8s[byte_idx..].iter_mut())
            {
                if byte == 0 {
                    continue;
                }
                let Some(window) = tail.get(tail_idx..).and_then(<[S]>::first_chunk::<8>) else {
                    break;
                };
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
        let window_valid_count = valid.count_ones();
        let values = bits_at(dense.bytes, dense_bit) & !(u64::MAX << window_valid_count);
        dense_bit += window_valid_count as usize;
        // `window_rows` is in `1..=56`.
        cursor.push_word(dst.bytes, deposit_bits(values, valid), window_rows_u32);
        row += window_rows;
    }
    cursor.finish(dst.bytes);
    debug_assert_eq!(dense_bit - dense.bit_offset, valid_count);
}

/// Entries of [`DEPOSIT_BYTES`]: one for each 8-bit mask and each value of as many bits
/// as the mask has set, `3^8` in all, padded to a power of two so an index masked by
/// `DEPOSIT_BYTES_SIZE - 1` is in range by construction.
const DEPOSIT_BYTES_SIZE: usize = 8192;

/// For each 8-bit validity mask: where its entries start in [`DEPOSIT_BYTES`], how many
/// bits it has set, and a mask of that many low bits.
static DEPOSIT_INDEX: [(u16, u8, u8); 256] = deposit_tables().0;

/// For each 8-bit mask `m` and each value `v` of `m.count_ones()` bits, at
/// `DEPOSIT_INDEX[m].0 + v`: `v`'s bits placed, in order, at the set bits of `m`.
static DEPOSIT_BYTES: [u8; DEPOSIT_BYTES_SIZE] = deposit_tables().1;

/// Builds [`DEPOSIT_INDEX`] and [`DEPOSIT_BYTES`] at compile time.
const fn deposit_tables() -> ([(u16, u8, u8); 256], [u8; DEPOSIT_BYTES_SIZE]) {
    let mut index = [(0_u16, 0_u8, 0_u8); 256];
    let mut bytes = [0_u8; DEPOSIT_BYTES_SIZE];
    // `start` in two types, kept equal, since a `const fn` has no checked conversion.
    let mut start = 0_usize;
    let mut start_u16 = 0_u16;
    let mut mask = 0_usize;
    while mask < 256 {
        let mut count = 0_u8;
        let mut value_mask = 0_u8;
        let mut bit = 0_usize;
        while bit < 8 {
            if (mask >> bit) & 1 != 0 {
                value_mask |= 1 << count;
                count += 1;
            }
            bit += 1;
        }
        index[mask] = (start_u16, count, value_mask);
        let mut value = 0_usize;
        while value < 1 << count {
            let mut out = 0_u8;
            let mut next = 0_usize;
            let mut out_bit = 0_usize;
            while out_bit < 8 {
                if (mask >> out_bit) & 1 != 0 {
                    if (value >> next) & 1 != 0 {
                        out |= 1 << out_bit;
                    }
                    next += 1;
                }
                out_bit += 1;
            }
            bytes[start + value] = out;
            value += 1;
        }
        start += 1 << count;
        start_u16 += 1 << count;
        mask += 1;
    }
    assert!(start <= DEPOSIT_BYTES_SIZE);
    (index, bytes)
}

/// The low bits of `values` placed, in order, at the set bits of `valid`, whose bits
/// past the 56th are `0`: a software `PDEP`, one table lookup per byte of `valid`, with
/// no branch on the bits.
#[inline]
fn deposit_bits(mut values: u64, valid: u64) -> u64 {
    let mut out = 0_u64;
    for (byte, &mask) in valid.to_le_bytes()[..BITS_AT_WINDOW / 8].iter().enumerate() {
        let (start, count, value_mask) = DEPOSIT_INDEX[usize::from(mask)];
        let value = values.to_le_bytes()[0] & value_mask;
        let index = (usize::from(start) + usize::from(value)) & (DEPOSIT_BYTES_SIZE - 1);
        out |= u64::from(DEPOSIT_BYTES[index]) << (byte * 8);
        values >>= count;
    }
    out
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

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn spread_values_4_neon_matches_scalar_branchless() {
        let neon = fearless_simd::Level::new()
            .as_neon()
            .expect("aarch64 baseline supports NEON");

        // Direct kernel check across all 256 validity byte patterns.
        let all_masks: Vec<u8> = (0_u8..=255).collect();
        let all_valid_count = count_ones_bits(&all_masks, 0, all_masks.len() * 8) as usize;
        let all_src: Vec<u8> = (0..all_valid_count * 4)
            .map(|i| u8::try_from((i.wrapping_mul(41).wrapping_add(13)) & 0xFF).unwrap())
            .collect();
        let (all_src_vals, _) = all_src.as_chunks::<4>();

        let mut neon_dst = vec![0xCC_u8; all_masks.len() * 32];
        let (bytes_processed, dense_pos) =
            spread_values_4_neon(neon, &all_src, &all_masks, &mut neon_dst);
        assert!(bytes_processed > 0);
        assert_eq!(dense_pos & 3, 0);
        let expected_dense_vals = count_ones_bits(&all_masks, 0, bytes_processed * 8) as usize;
        assert_eq!(dense_pos, expected_dense_vals * 4);

        let mut scalar_dst = vec![0xCC_u8; all_masks.len() * 32];
        let (scalar_vals, _) = scalar_dst.as_chunks_mut::<4>();
        let scalar_consumed =
            spread_branchless::<4, [u8; 4], _>(all_src_vals, 0, &all_masks, scalar_vals, &|v| v);
        assert_eq!(scalar_consumed, all_valid_count);

        for row in 0..bytes_processed * 8 {
            if bit_at(&all_masks, row) {
                assert_eq!(
                    &neon_dst[row * 4..(row + 1) * 4],
                    &scalar_dst[row * 4..(row + 1) * 4],
                    "direct neon mismatch at row {row}"
                );
            } else {
                assert_eq!(
                    &neon_dst[row * 4..(row + 1) * 4],
                    &[0_u8; 4],
                    "direct neon null slot not zeroed at row {row}"
                );
            }
        }

        // End-to-end `spread_values::<4>` vs scalar `spread_branchless::<4>` across
        // all 256 single-byte patterns and tail lengths 0..64 rows.
        for pattern in 0_u8..=255 {
            let validity = [pattern; 10];
            for bit_offset in [0_usize, 8] {
                for row_count in 0_usize..64 {
                    let valid_count = count_ones_bits(&validity, bit_offset, row_count) as usize;
                    let src: Vec<u8> = (0..valid_count * 4)
                        .map(|i| u8::try_from((i.wrapping_mul(53).wrapping_add(7)) & 0xFF).unwrap())
                        .collect();

                    let mut got = vec![0xAA_u8; row_count * 4];
                    let window = BitMaskSlice {
                        bytes: &validity,
                        bit_offset,
                        ones_count: u32::try_from(valid_count).unwrap(),
                    };
                    spread_values::<4>(&src, window, &mut got);

                    let mut expected = vec![0xBB_u8; row_count * 4];
                    if valid_count > 0 {
                        let (src_vals, _) = src.as_chunks::<4>();
                        let (exp_vals, _) = expected.as_chunks_mut::<4>();
                        let full_bytes = row_count >> 3;
                        let tail_bits = row_count & 7;
                        let start = bit_offset >> 3;
                        let mut src_idx = spread_branchless::<4, [u8; 4], _>(
                            src_vals,
                            0,
                            &validity[start..start + full_bytes],
                            &mut exp_vals[..full_bytes * 8],
                            &|v| v,
                        );
                        if tail_bits != 0 {
                            src_idx = spread_tail_bits::<4, [u8; 4], _>(
                                src_vals,
                                src_idx,
                                &mut exp_vals[full_bytes * 8..],
                                validity[start + full_bytes],
                                &|v| v,
                            );
                        }
                        assert_eq!(src_idx, valid_count);
                    }

                    for row in 0..row_count {
                        if bit_at(&validity, bit_offset + row) {
                            assert_eq!(
                                &got[row * 4..(row + 1) * 4],
                                &expected[row * 4..(row + 1) * 4],
                                "pattern={pattern:#04x} bit_offset={bit_offset} row={row}/{row_count}"
                            );
                        }
                    }
                }
            }
        }
    }
}
