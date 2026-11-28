//! Bit-unpacking kernels for Parquet RLE/bit-packed hybrid runs (`bit_width` in `0..=32`).
//!
//! Each Parquet bit-packed group holds 8 little-endian values packed tightly into
//! `bit_width` bytes. Dispatch happens once per run (`unpack_groups_u32`), giving the
//! compiler fixed shift and mask constants across every 8-value group with zero `unsafe`.

/// Unpacks `dst.len()` values (`dst.len()` must be a multiple of 8) packed at
/// `bit_width` (`0..=32`) bits per value from `src` into `dst`.
///
/// # Panics
///
/// Panics if `bit_width > 32`, `dst.len()` is not a multiple of 8, or `src` holds fewer
/// than `(dst.len() / 8) * usize::from(bit_width)` bytes.
pub fn unpack_groups_u32(src: &[u8], dst: &mut [u32], bit_width: u8) {
    assert!(bit_width <= 32);
    assert!(dst.len().is_multiple_of(8));
    let groups = dst.len() / 8;
    let needed = groups * usize::from(bit_width);
    assert!(src.len() >= needed);
    let src = &src[..needed];

    match bit_width {
        0 => dst.fill(0),
        1 => unpack_groups_w::<1>(src, dst),
        2 => unpack_groups_w::<2>(src, dst),
        3 => unpack_groups_w::<3>(src, dst),
        4 => unpack_groups_w::<4>(src, dst),
        5 => unpack_groups_w::<5>(src, dst),
        6 => unpack_groups_w::<6>(src, dst),
        7 => unpack_groups_w::<7>(src, dst),
        8 => unpack_groups_w::<8>(src, dst),
        9 => unpack_groups_w::<9>(src, dst),
        10 => unpack_groups_w::<10>(src, dst),
        11 => unpack_groups_w::<11>(src, dst),
        12 => unpack_groups_w::<12>(src, dst),
        13 => unpack_groups_w::<13>(src, dst),
        14 => unpack_groups_w::<14>(src, dst),
        15 => unpack_groups_w::<15>(src, dst),
        16 => unpack_groups_w::<16>(src, dst),
        17 => unpack_groups_w::<17>(src, dst),
        18 => unpack_groups_w::<18>(src, dst),
        19 => unpack_groups_w::<19>(src, dst),
        20 => unpack_groups_w::<20>(src, dst),
        21 => unpack_groups_w::<21>(src, dst),
        22 => unpack_groups_w::<22>(src, dst),
        23 => unpack_groups_w::<23>(src, dst),
        24 => unpack_groups_w::<24>(src, dst),
        25 => unpack_groups_w::<25>(src, dst),
        26 => unpack_groups_w::<26>(src, dst),
        27 => unpack_groups_w::<27>(src, dst),
        28 => unpack_groups_w::<28>(src, dst),
        29 => unpack_groups_w::<29>(src, dst),
        30 => unpack_groups_w::<30>(src, dst),
        31 => unpack_groups_w::<31>(src, dst),
        32 => unpack_groups_w::<32>(src, dst),
        _ => unreachable!("bit_width <= 32 asserted above"),
    }
}

/// Unpacks one 8-value group of `W`-bit little-endian integers (`1 <= W <= 32`) from
/// `input` into `[u32; 8]`.
#[inline]
fn unpack_group_w<const W: usize>(input: &[u8; W]) -> [u32; 8] {
    const { assert!(W >= 1 && W <= 32) };
    if W == 8 {
        return std::array::from_fn(|i| u32::from(input[i]));
    }
    if W == 16 {
        let (pairs, _) = input.as_chunks::<2>();
        return std::array::from_fn(|i| u32::from(u16::from_le_bytes(pairs[i])));
    }
    if W == 32 {
        let (quads, _) = input.as_chunks::<4>();
        return std::array::from_fn(|i| u32::from_le_bytes(quads[i]));
    }

    let mut buf = [0_u8; 32];
    buf[..W].copy_from_slice(input);
    let (word_bytes, _) = buf.as_chunks::<8>();
    let words = [
        u64::from_le_bytes(word_bytes[0]),
        u64::from_le_bytes(word_bytes[1]),
        u64::from_le_bytes(word_bytes[2]),
        u64::from_le_bytes(word_bytes[3]),
    ];
    std::array::from_fn(|i| extract_lane::<W>(&words, i))
}

/// Extracts lane `i` (`0..8`) of a `W`-bit (`1..=31`) packed 8-value group from `words`.
#[inline]
const fn extract_lane<const W: usize>(words: &[u64; 4], i: usize) -> u32 {
    let mask = (1_u64 << W) - 1;
    let bit = i * W;
    let word = bit / 64;
    let shift = bit % 64;
    let value = if shift + W <= 64 {
        (words[word] >> shift) & mask
    } else {
        let lo = words[word] >> shift;
        let hi = words[word + 1] << (64 - shift);
        (lo | hi) & mask
    };
    let bytes = value.to_le_bytes();
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Tight per-width loop unpacking `src` (length `groups * W`) into `dst` (length
/// `groups * 8`).
fn unpack_groups_w<const W: usize>(src: &[u8], dst: &mut [u32]) {
    let (src_chunks, _) = src.as_chunks::<W>();
    let (dst_chunks, _) = dst.as_chunks_mut::<8>();
    for (in_group, out_group) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
        *out_group = unpack_group_w::<W>(in_group);
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    /// Bit-by-bit reference packer for `values` (`values.len()` multiple of 8).
    fn pack_reference(values: &[u32], bit_width: u8) -> Vec<u8> {
        let w = usize::from(bit_width);
        let mut out = vec![0_u8; (values.len() / 8) * w];
        let mut bit_pos = 0_usize;
        for &val in values {
            for b in 0..w {
                if (val >> b) & 1 != 0 {
                    out[bit_pos >> 3] |= 1_u8 << (bit_pos & 7);
                }
                bit_pos += 1;
            }
        }
        out
    }

    #[test]
    fn unpack_all_bit_widths_0_to_32() {
        for bit_width in 0_u8..=32 {
            let max_val = if bit_width == 0 {
                0_u32
            } else if bit_width == 32 {
                u32::MAX
            } else {
                (1_u32 << bit_width) - 1
            };
            let mut expected = Vec::with_capacity(64);
            for i in 0_u32..64 {
                let raw = match i {
                    0 => 0,
                    1 => max_val,
                    2 => max_val >> 1,
                    3 => 1,
                    _ => i.wrapping_mul(0x9E37_79B9).wrapping_add(i) & max_val,
                };
                expected.push(raw & max_val);
            }
            let packed = pack_reference(&expected, bit_width);
            let mut got = vec![0xDEAD_BEEF_u32; expected.len()];
            unpack_groups_u32(&packed, &mut got, bit_width);
            assert_eq!(got, expected, "bit_width={bit_width}");
        }
    }

    proptest! {
        #[test]
        fn unpack_matches_reference_for_random_values(
            bit_width in 0_u8..=32,
            groups in 0_usize..16,
            raw_values in prop::collection::vec(any::<u32>(), 128),
        ) {
            let count = groups * 8;
            let mask = if bit_width == 0 {
                0_u32
            } else if bit_width == 32 {
                u32::MAX
            } else {
                (1_u32 << bit_width) - 1
            };
            let expected: Vec<u32> = raw_values[..count].iter().map(|&v| v & mask).collect();
            let packed = pack_reference(&expected, bit_width);
            let mut got = vec![0_u32; count];
            unpack_groups_u32(&packed, &mut got, bit_width);
            prop_assert_eq!(got, expected);
        }
    }
}
