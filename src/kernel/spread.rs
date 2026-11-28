//! Spreading dense fixed-width values (or mapped dictionary indices) into sparse output
//! rows guided by a validity bitmap.
//!
//! For a validity bitmap (LSB-first, `1` = valid, `0` = null), each valid row receives
//! the next `W`-byte value from `src`, and each null row's bytes in `dst` are left
//! unspecified. Written once over `[[u8; W]]` so `INT32`/`FLOAT` (`W = 4`) and
//! `INT64`/`DOUBLE` (`W = 8`) share one kernel with zero `unsafe`.

/// Packed 8-lane prefix-sum offsets and popcount indexed by an 8-bit validity mask.
///
/// Layout of `SPREAD_PACKED[mask]`:
/// - bits `(i - 1) * 3 .. i * 3` for `i in 1..=7`: number of `1` bits strictly below
///   bit `i` in `mask` (always in `0..=7`; lane 0's offset is always `0`).
/// - bits `21..25`: total popcount `mask.count_ones()` (`0..=8`).
const SPREAD_PACKED: [u32; 256] = {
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

/// Spreads `valid_count` dense `W`-byte values from `src` into `row_count` output rows in
/// `dst`, placing values at the positions where `validity[bit_offset + r]` is `1`.
///
/// Null rows' bytes in `dst` are unspecified.
///
/// # Panics
///
/// Panics if slice lengths do not match `row_count`, `valid_count`, and `bit_offset`.
pub fn spread_values<const W: usize>(
    src: &[u8],
    validity: &[u8],
    bit_offset: usize,
    dst: &mut [u8],
    row_count: usize,
    valid_count: usize,
) {
    assert_eq!(dst.len(), row_count * W);
    assert_eq!(src.len(), valid_count * W);
    assert!(valid_count <= row_count);
    assert!((bit_offset + row_count).div_ceil(8) <= validity.len());

    if valid_count == row_count {
        dst.copy_from_slice(src);
        return;
    }
    if valid_count == 0 {
        return;
    }

    let (src_vals, _) = src.as_chunks::<W>();
    spread_mapped::<W, [u8; W], _>(src_vals, validity, bit_offset, dst, row_count, |v| v);
}

/// Fused spread kernel that maps each dense source element through `map` while spreading
/// into `row_count` output rows in `dst`.
///
/// Used by [`spread_values`] (identity map) and by nullable narrow-code dictionary
/// kernels (fused code emission + spread in a single pass with no staging buffer).
///
/// # Panics
///
/// Panics if slice lengths do not match `row_count`, `src_vals.len()`, and `bit_offset`.
pub(super) fn spread_mapped<const W: usize, S: Copy, F: Fn(S) -> [u8; W]>(
    src_vals: &[S],
    validity: &[u8],
    bit_offset: usize,
    dst: &mut [u8],
    row_count: usize,
    map: F,
) {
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

    if valid_count * 4 <= row_count {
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
    let v0 = map(window[0]);
    let v1 = map(window[(packed & 7) as usize]);
    let v2 = map(window[((packed >> 3) & 7) as usize]);
    let v3 = map(window[((packed >> 6) & 7) as usize]);
    let v4 = map(window[((packed >> 9) & 7) as usize]);
    let v5 = map(window[((packed >> 12) & 7) as usize]);
    let v6 = map(window[((packed >> 15) & 7) as usize]);
    let v7 = map(window[((packed >> 18) & 7) as usize]);
    *dst_8 = [v0, v1, v2, v3, v4, v5, v6, v7];
    (packed >> 21) as usize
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
    use proptest::prelude::*;

    use super::*;
    use crate::kernel::bitmap::count_ones_bits;

    fn bit_at(bytes: &[u8], index: usize) -> bool {
        (bytes[index >> 3] >> (index & 7)) & 1 != 0
    }

    fn verify_spread<const W: usize>(validity: &[u8], bit_offset: usize, row_count: usize) {
        let valid_count = count_ones_bits(validity, bit_offset, row_count) as usize;
        let src: Vec<u8> = (0..valid_count * W)
            .map(|i| u8::try_from((i.wrapping_mul(37).wrapping_add(11)) & 0xFF).unwrap())
            .collect();
        let mut dst = vec![0xCC_u8; row_count * W];
        spread_values::<W>(&src, validity, bit_offset, &mut dst, row_count, valid_count);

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
    }

    #[test]
    fn spread_handles_dense_null_and_density_threshold_boundaries() {
        for (byte_pattern, label) in [
            (0x01_u8, "12.5% valid"),
            (0x81_u8, "25% valid"),
            (0x85_u8, "37.5% valid"),
            (0xFE_u8, "87.5% valid"),
        ] {
            let validity = vec![byte_pattern; 128];
            for bit_offset in [0, 1, 5, 7] {
                for row_count in [1, 7, 8, 63, 64, 65, 128, 255, 256, 257, 900] {
                    verify_spread::<4>(&validity, bit_offset, row_count);
                    verify_spread::<8>(&validity, bit_offset, row_count);
                    let _ = label;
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

    proptest! {
        #[test]
        fn spread_matches_naive_for_random_bitmaps(
            validity in prop::collection::vec(any::<u8>(), 1..64),
            bit_offset in 0_usize..24,
            row_count in 0_usize..400,
        ) {
            let max_bits = validity.len() * 8;
            if bit_offset <= max_bits {
                let rows = row_count.min(max_bits - bit_offset);
                verify_spread::<4>(&validity, bit_offset, rows);
                verify_spread::<8>(&validity, bit_offset, rows);
            }
        }
    }
}
