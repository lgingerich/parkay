//! Bit-unpacking kernels for Parquet bit-packed groups: multi-bit level runs
//! (`bit_width` in `0..=8`, into `u8`), RLE/bit-packed hybrid runs (`bit_width` in
//! `0..=32`, into `u32`), and `DELTA_BINARY_PACKED` miniblocks (`0..=64`, into `u64`).
//!
//! Each Parquet bit-packed group holds 8 little-endian values packed tightly into
//! `bit_width` bytes. Dispatch happens once per run (`unpack_groups_u8`,
//! `unpack_groups_u32`, `unpack_groups_u64`), giving the compiler fixed shift and mask
//! constants across every 8-value group with zero `unsafe`.

/// Unpacks `dst.len()` values (`dst.len()` must be a multiple of 8) packed at
/// `bit_width` (`0..=8`) bits per value from `src` into `dst`.
///
/// # Panics
///
/// Panics if `bit_width > 8`, `dst.len()` is not a multiple of 8, or `src` holds fewer
/// than `(dst.len() / 8) * usize::from(bit_width)` bytes.
pub(crate) fn unpack_groups_u8(src: &[u8], dst: &mut [u8], bit_width: u8) {
    assert!(dst.len().is_multiple_of(8));

    match bit_width {
        0 => dst.fill(0),
        1 => unpack_groups_w8::<1>(src, dst),
        2 => unpack_groups_w8::<2>(src, dst),
        3 => unpack_groups_w8::<3>(src, dst),
        4 => unpack_groups_w8::<4>(src, dst),
        5 => unpack_groups_w8::<5>(src, dst),
        6 => unpack_groups_w8::<6>(src, dst),
        7 => unpack_groups_w8::<7>(src, dst),
        8 => {
            assert!(src.len() >= dst.len());
            dst.copy_from_slice(&src[..dst.len()]);
        }
        other => panic!("bit_width {other} exceeds 8"),
    }
}

/// An integer lane that bit-packed groups unpack into: `u8`, `u32`, or `u64`.
pub(crate) trait PackedLane: Copy + Default {
    /// Unpacks `dst.len()` values (a multiple of 8) packed at `bit_width` bits per value.
    fn unpack_groups(src: &[u8], dst: &mut [Self], bit_width: u8);
}

impl PackedLane for u8 {
    #[inline]
    fn unpack_groups(src: &[u8], dst: &mut [Self], bit_width: u8) {
        unpack_groups_u8(src, dst, bit_width);
    }
}

impl PackedLane for u32 {
    #[inline]
    fn unpack_groups(src: &[u8], dst: &mut [Self], bit_width: u8) {
        unpack_groups_u32(src, dst, bit_width);
    }
}

impl PackedLane for u64 {
    #[inline]
    fn unpack_groups(src: &[u8], dst: &mut [Self], bit_width: u8) {
        unpack_groups_u64(src, dst, bit_width);
    }
}

/// Bytes in the widest packed group: 8 values of 64 bits.
const GROUP_SIZE_MAX: usize = 64;

/// Unpacks one 8-value group of `bit_width`-bit integers from `src`, zero-padding a copy
/// only when `src` holds fewer than `bit_width` bytes (a truncated final group).
///
/// # Panics
///
/// Panics if `bit_width` is wider than `T`.
#[inline]
pub(crate) fn unpack_group_padded<T: PackedLane>(src: &[u8], bit_width: u8) -> [T; 8] {
    let group_size = usize::from(bit_width);
    let mut group = [T::default(); 8];
    match src.get(..group_size) {
        Some(full) => T::unpack_groups(full, &mut group, bit_width),
        None => T::unpack_groups(&zero_padded_group(src)[..group_size], &mut group, bit_width),
    }
    group
}

/// `src`, a truncated group shorter than [`GROUP_SIZE_MAX`], followed by zeros.
#[cold]
#[inline(never)]
fn zero_padded_group(src: &[u8]) -> [u8; GROUP_SIZE_MAX] {
    let mut padded = [0_u8; GROUP_SIZE_MAX];
    padded[..src.len()].copy_from_slice(src);
    padded
}

/// The loop every width shares: unpacks each `W`-byte group of `src` (at least
/// `(dst.len() / 8) * W` bytes) into 8 lanes of `dst` with `unpack_group`.
#[inline]
fn unpack_groups_with<const W: usize, T>(
    src: &[u8],
    dst: &mut [T],
    unpack_group: impl Fn(&[u8; W]) -> [T; 8],
) {
    let needed = (dst.len() / 8) * W;
    assert!(src.len() >= needed);
    let (src_chunks, _) = src[..needed].as_chunks::<W>();
    let (dst_chunks, _) = dst.as_chunks_mut::<8>();
    for (in_group, out_group) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
        *out_group = unpack_group(in_group);
    }
}

/// [`unpack_groups_with`] for `u8` lanes of widths `1..=7`. Every 8-value group is
/// `W <= 7` bytes, so it fits in one `u64` register.
fn unpack_groups_w8<const W: usize>(src: &[u8], dst: &mut [u8]) {
    const { assert!(W >= 1 && W <= 7) };
    let mask = (1_u64 << W) - 1;
    unpack_groups_with::<W, u8>(src, dst, |in_group| {
        let mut bytes = [0_u8; 8];
        bytes[..W].copy_from_slice(in_group);
        let word = u64::from_le_bytes(bytes);
        std::array::from_fn(|i| u8::try_from((word >> (i * W)) & mask).unwrap_or(0))
    });
}

/// Unpacks `dst.len()` values (`dst.len()` must be a multiple of 8) packed at
/// `bit_width` (`0..=32`) bits per value from `src` into `dst`.
///
/// # Panics
///
/// Panics if `bit_width > 32`, `dst.len()` is not a multiple of 8, or `src` holds fewer
/// than `(dst.len() / 8) * usize::from(bit_width)` bytes.
pub(crate) fn unpack_groups_u32(src: &[u8], dst: &mut [u32], bit_width: u8) {
    assert!(dst.len().is_multiple_of(8));

    match bit_width {
        0 => dst.fill(0),
        1 => unpack_groups_w::<1, 1>(src, dst),
        2 => unpack_groups_w::<2, 1>(src, dst),
        3 => unpack_groups_w::<3, 1>(src, dst),
        4 => unpack_groups_w::<4, 1>(src, dst),
        5 => unpack_groups_w::<5, 1>(src, dst),
        6 => unpack_groups_w::<6, 1>(src, dst),
        7 => unpack_groups_w::<7, 1>(src, dst),
        8 => unpack_groups_w::<8, 1>(src, dst),
        9 => unpack_groups_w::<9, 2>(src, dst),
        10 => unpack_groups_w::<10, 2>(src, dst),
        11 => unpack_groups_w::<11, 2>(src, dst),
        12 => unpack_groups_w::<12, 2>(src, dst),
        13 => unpack_groups_w::<13, 2>(src, dst),
        14 => unpack_groups_w::<14, 2>(src, dst),
        15 => unpack_groups_w::<15, 2>(src, dst),
        16 => unpack_groups_w::<16, 2>(src, dst),
        17 => unpack_groups_w::<17, 3>(src, dst),
        18 => unpack_groups_w::<18, 3>(src, dst),
        19 => unpack_groups_w::<19, 3>(src, dst),
        20 => unpack_groups_w::<20, 3>(src, dst),
        21 => unpack_groups_w::<21, 3>(src, dst),
        22 => unpack_groups_w::<22, 3>(src, dst),
        23 => unpack_groups_w::<23, 3>(src, dst),
        24 => unpack_groups_w::<24, 3>(src, dst),
        25 => unpack_groups_w::<25, 4>(src, dst),
        26 => unpack_groups_w::<26, 4>(src, dst),
        27 => unpack_groups_w::<27, 4>(src, dst),
        28 => unpack_groups_w::<28, 4>(src, dst),
        29 => unpack_groups_w::<29, 4>(src, dst),
        30 => unpack_groups_w::<30, 4>(src, dst),
        31 => unpack_groups_w::<31, 4>(src, dst),
        32 => unpack_groups_w::<32, 4>(src, dst),
        other => panic!("bit_width {other} exceeds 32"),
    }
}

/// Unpacks one 8-value group of `W`-bit little-endian integers (`1 <= W <= 32`) from
/// `input` into `[u32; 8]`.
#[inline]
fn unpack_group_w<const W: usize>(input: &[u8; W]) -> [u32; 8] {
    const { assert!(W >= 1 && W <= 32) };
    if W == 4 {
        let (quads, _) = input.as_chunks::<4>();
        let word = u32::from_le_bytes(quads[0]);
        return std::array::from_fn(|i| (word >> (i * 4)) & 0xF);
    }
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
    std::array::from_fn(|i| extract_lane::<W, 4>(&words, i) as u32)
}

/// Extracts lane `i` (`0..8`) of a `W`-bit (`1..=64`) packed 8-value group from `words`.
#[inline]
const fn extract_lane<const W: usize, const WORDS: usize>(words: &[u64; WORDS], i: usize) -> u64 {
    let mask = u64::MAX >> (64 - W);
    let bit = i * W;
    let word = bit / 64;
    let shift = bit % 64;
    if shift + W <= 64 {
        (words[word] >> shift) & mask
    } else {
        // `shift > 0` here, and the group's `8 * W` bits end inside `words`.
        let lo = words[word] >> shift;
        let hi = words[word + 1] << (64 - shift);
        (lo | hi) & mask
    }
}

/// Unpacks `dst.len()` values (a multiple of 8) of `W`-bit packed integers (`1 <= W <= 32`)
/// using direct overlapping `u64` loads for every group whose `WORDS * 8` bytes fit in
/// `src`, and [`unpack_group_w`] for the trailing groups at the end of `src`.
#[inline]
fn unpack_groups_u32_with<const W: usize, const WORDS: usize, T>(
    src: &[u8],
    dst: &mut [T],
    convert: impl Fn([u32; 8]) -> [T; 8],
) {
    const { assert!(W >= 1 && W <= 32) };
    const { assert!(WORDS == W.div_ceil(8)) };
    if matches!(W, 4 | 8 | 16 | 32) {
        unpack_groups_with::<W, T>(src, dst, |in_group| convert(unpack_group_w::<W>(in_group)));
        return;
    }

    let group_count = dst.len() / 8;
    let needed = group_count * W;
    assert!(src.len() >= needed);

    let load_size = WORDS * 8;
    // Direct overlapping loads are valid for every group `g` with `g * W + load_size <= src.len()`.
    let direct_groups = if src.len() >= load_size {
        ((src.len() - load_size) / W + 1).min(group_count)
    } else {
        0
    };

    let (dst_chunks, _) = dst.as_chunks_mut::<8>();
    let (direct_dst, tail_dst) = dst_chunks.split_at_mut(direct_groups);

    let mut src_pos = 0_usize;
    for out_group in direct_dst {
        let (word_bytes, _) = src[src_pos..src_pos + load_size].as_chunks::<8>();
        let words = std::array::from_fn(|k| u64::from_le_bytes(word_bytes[k]));
        let group = std::array::from_fn(|i| extract_lane::<W, WORDS>(&words, i) as u32);
        *out_group = convert(group);
        src_pos += W;
    }

    let (tail_src, _) = src[src_pos..needed].as_chunks::<W>();
    for (in_group, out_group) in tail_src.iter().zip(tail_dst) {
        *out_group = convert(unpack_group_w::<W>(in_group));
    }
}

/// [`unpack_groups_u32_with`] for `u32` lanes of widths `1..=32`.
fn unpack_groups_w<const W: usize, const WORDS: usize>(src: &[u8], dst: &mut [u32]) {
    unpack_groups_u32_with::<W, WORDS, u32>(src, dst, std::convert::identity);
}

/// Unpacks `dst.len()` values (`dst.len()` must be a multiple of 8) packed at
/// `bit_width` (`0..=64`) bits per value from `src` into `dst`.
///
/// # Panics
///
/// Panics if `bit_width > 64`, `dst.len()` is not a multiple of 8, or `src` holds fewer
/// than `(dst.len() / 8) * usize::from(bit_width)` bytes.
pub(crate) fn unpack_groups_u64(src: &[u8], dst: &mut [u64], bit_width: u8) {
    assert!(dst.len().is_multiple_of(8));

    match bit_width {
        0 => dst.fill(0),
        1 => unpack_groups_widened::<1, 1>(src, dst),
        2 => unpack_groups_widened::<2, 1>(src, dst),
        3 => unpack_groups_widened::<3, 1>(src, dst),
        4 => unpack_groups_widened::<4, 1>(src, dst),
        5 => unpack_groups_widened::<5, 1>(src, dst),
        6 => unpack_groups_widened::<6, 1>(src, dst),
        7 => unpack_groups_widened::<7, 1>(src, dst),
        8 => unpack_groups_widened::<8, 1>(src, dst),
        9 => unpack_groups_widened::<9, 2>(src, dst),
        10 => unpack_groups_widened::<10, 2>(src, dst),
        11 => unpack_groups_widened::<11, 2>(src, dst),
        12 => unpack_groups_widened::<12, 2>(src, dst),
        13 => unpack_groups_widened::<13, 2>(src, dst),
        14 => unpack_groups_widened::<14, 2>(src, dst),
        15 => unpack_groups_widened::<15, 2>(src, dst),
        16 => unpack_groups_widened::<16, 2>(src, dst),
        17 => unpack_groups_widened::<17, 3>(src, dst),
        18 => unpack_groups_widened::<18, 3>(src, dst),
        19 => unpack_groups_widened::<19, 3>(src, dst),
        20 => unpack_groups_widened::<20, 3>(src, dst),
        21 => unpack_groups_widened::<21, 3>(src, dst),
        22 => unpack_groups_widened::<22, 3>(src, dst),
        23 => unpack_groups_widened::<23, 3>(src, dst),
        24 => unpack_groups_widened::<24, 3>(src, dst),
        25 => unpack_groups_widened::<25, 4>(src, dst),
        26 => unpack_groups_widened::<26, 4>(src, dst),
        27 => unpack_groups_widened::<27, 4>(src, dst),
        28 => unpack_groups_widened::<28, 4>(src, dst),
        29 => unpack_groups_widened::<29, 4>(src, dst),
        30 => unpack_groups_widened::<30, 4>(src, dst),
        31 => unpack_groups_widened::<31, 4>(src, dst),
        32 => unpack_groups_widened::<32, 4>(src, dst),
        33 => unpack_groups_w64::<33>(src, dst),
        34 => unpack_groups_w64::<34>(src, dst),
        35 => unpack_groups_w64::<35>(src, dst),
        36 => unpack_groups_w64::<36>(src, dst),
        37 => unpack_groups_w64::<37>(src, dst),
        38 => unpack_groups_w64::<38>(src, dst),
        39 => unpack_groups_w64::<39>(src, dst),
        40 => unpack_groups_w64::<40>(src, dst),
        41 => unpack_groups_w64::<41>(src, dst),
        42 => unpack_groups_w64::<42>(src, dst),
        43 => unpack_groups_w64::<43>(src, dst),
        44 => unpack_groups_w64::<44>(src, dst),
        45 => unpack_groups_w64::<45>(src, dst),
        46 => unpack_groups_w64::<46>(src, dst),
        47 => unpack_groups_w64::<47>(src, dst),
        48 => unpack_groups_w64::<48>(src, dst),
        49 => unpack_groups_w64::<49>(src, dst),
        50 => unpack_groups_w64::<50>(src, dst),
        51 => unpack_groups_w64::<51>(src, dst),
        52 => unpack_groups_w64::<52>(src, dst),
        53 => unpack_groups_w64::<53>(src, dst),
        54 => unpack_groups_w64::<54>(src, dst),
        55 => unpack_groups_w64::<55>(src, dst),
        56 => unpack_groups_w64::<56>(src, dst),
        57 => unpack_groups_w64::<57>(src, dst),
        58 => unpack_groups_w64::<58>(src, dst),
        59 => unpack_groups_w64::<59>(src, dst),
        60 => unpack_groups_w64::<60>(src, dst),
        61 => unpack_groups_w64::<61>(src, dst),
        62 => unpack_groups_w64::<62>(src, dst),
        63 => unpack_groups_w64::<63>(src, dst),
        64 => unpack_groups_w64::<64>(src, dst),
        other => panic!("bit_width {other} exceeds 64"),
    }
}

/// [`unpack_groups_u32_with`] for `u64` lanes of widths `1..=32`: the 32-bit group kernel,
/// widened.
fn unpack_groups_widened<const W: usize, const WORDS: usize>(src: &[u8], dst: &mut [u64]) {
    unpack_groups_u32_with::<W, WORDS, u64>(src, dst, |group| group.map(u64::from));
}

/// [`unpack_groups_with`] for `u64` lanes of widths `33..=64`.
fn unpack_groups_w64<const W: usize>(src: &[u8], dst: &mut [u64]) {
    unpack_groups_with::<W, u64>(src, dst, unpack_group_w64::<W>);
}

/// Unpacks one 8-value group of `W`-bit little-endian integers (`33 <= W <= 64`) from
/// `input` into `[u64; 8]`.
#[inline]
fn unpack_group_w64<const W: usize>(input: &[u8; W]) -> [u64; 8] {
    const { assert!(W >= 33 && W <= 64) };
    if W == 64 {
        let (words, _) = input.as_chunks::<8>();
        return std::array::from_fn(|i| u64::from_le_bytes(words[i]));
    }
    let mut buf = [0_u8; 64];
    buf[..W].copy_from_slice(input);
    let (word_bytes, _) = buf.as_chunks::<8>();
    let words: [u64; 8] = std::array::from_fn(|i| u64::from_le_bytes(word_bytes[i]));
    std::array::from_fn(|i| extract_lane::<W, 8>(&words, i))
}

/// Packs `values` LSB-first at `bit_width` (`0..=32`) bits per value into
/// `ceil(values.len() * bit_width / 8)` bytes.
#[cfg(test)]
pub(crate) fn pack_lsb_u32(values: &[u32], bit_width: u8) -> Vec<u8> {
    let width = usize::from(bit_width);
    let mut out = vec![0_u8; (values.len() * width).div_ceil(8)];
    let mut bit_pos = 0_usize;
    for &value in values {
        for bit in 0..width {
            if (value >> bit) & 1 != 0 {
                out[bit_pos >> 3] |= 1_u8 << (bit_pos & 7);
            }
            bit_pos += 1;
        }
    }
    out
}

/// Packs `values` LSB-first at `bit_width` (`0..=64`) bits per value into
/// `ceil(values.len() * bit_width / 8)` bytes.
#[cfg(test)]
pub(crate) fn pack_lsb_u64(values: &[u64], bit_width: u8) -> Vec<u8> {
    let width = usize::from(bit_width);
    let mut out = vec![0_u8; (values.len() * width).div_ceil(8)];
    let mut bit_pos = 0_usize;
    for &value in values {
        for bit in 0..width {
            if (value >> bit) & 1 != 0 {
                out[bit_pos >> 3] |= 1_u8 << (bit_pos & 7);
            }
            bit_pos += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpack_u8_all_bit_widths_0_to_8() {
        for bit_width in 0_u8..=8 {
            let max_val = if bit_width == 0 {
                0_u8
            } else if bit_width == 8 {
                u8::MAX
            } else {
                (1_u8 << bit_width) - 1
            };
            let expected: Vec<u8> = (0_u8..64)
                .map(|i| match i {
                    0 => 0,
                    1 => max_val,
                    2 => max_val >> 1,
                    3 => 1 & max_val,
                    _ => i.wrapping_mul(37).wrapping_add(11) & max_val,
                })
                .collect();
            let as_u32: Vec<u32> = expected.iter().copied().map(u32::from).collect();
            let packed = pack_lsb_u32(&as_u32, bit_width);
            let mut got = vec![0xAA_u8; expected.len()];
            unpack_groups_u8(&packed, &mut got, bit_width);
            assert_eq!(got, expected, "bit_width={bit_width}");
            unpack_groups_u8(&[], &mut [], bit_width);
            // Full and truncated single groups.
            assert_eq!(
                unpack_group_padded::<u8>(&packed[..usize::from(bit_width)], bit_width),
                expected[..8]
            );
            if bit_width > 0 {
                let needed = (3 * usize::from(bit_width)).div_ceil(8);
                let partial = unpack_group_padded::<u8>(&packed[..needed], bit_width);
                assert_eq!(&partial[..3], &expected[..3], "u8 partial bw={bit_width}");
            }
        }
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
            let packed = pack_lsb_u32(&expected, bit_width);
            let mut got = vec![0xDEAD_BEEF_u32; expected.len()];
            unpack_groups_u32(&packed, &mut got, bit_width);
            assert_eq!(got, expected, "bit_width={bit_width}");
            // Exact-length slices from 0 through 8 groups (direct + tail boundaries).
            for group_count in 0..=8 {
                let value_count = group_count * 8;
                let byte_count = group_count * usize::from(bit_width);
                let mut exact = vec![0xDEAD_BEEF_u32; value_count];
                unpack_groups_u32(&packed[..byte_count], &mut exact, bit_width);
                assert_eq!(
                    exact,
                    expected[..value_count],
                    "u32 exact bit_width={bit_width} groups={group_count}"
                );
            }
            // Full and truncated single groups.
            assert_eq!(
                unpack_group_padded::<u32>(&packed[..usize::from(bit_width)], bit_width),
                expected[..8]
            );
            if bit_width > 0 {
                let needed = (3 * usize::from(bit_width)).div_ceil(8);
                let partial = unpack_group_padded::<u32>(&packed[..needed], bit_width);
                assert_eq!(&partial[..3], &expected[..3], "u32 partial bw={bit_width}");
            }
        }
    }

    #[test]
    fn unpack_u64_all_bit_widths_0_to_64() {
        for bit_width in 0_u8..=64 {
            let max = if bit_width == 0 {
                0
            } else {
                u64::MAX >> (64 - bit_width)
            };
            let expected: Vec<u64> = (0_u64..64)
                .map(|index| match index {
                    0 => 0,
                    1 => max,
                    2 => max >> 1,
                    3 => 1 & max,
                    _ => index.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17) & max,
                })
                .collect();
            let packed = pack_lsb_u64(&expected, bit_width);
            let mut got = vec![0xDEAD_BEEF_u64; expected.len()];
            unpack_groups_u64(&packed, &mut got, bit_width);
            assert_eq!(got, expected, "bit_width={bit_width}");
            // Exact-length slices from 0 through 8 groups (direct + tail boundaries).
            for group_count in 0..=8 {
                let value_count = group_count * 8;
                let byte_count = group_count * usize::from(bit_width);
                let mut exact = vec![0xDEAD_BEEF_u64; value_count];
                unpack_groups_u64(&packed[..byte_count], &mut exact, bit_width);
                assert_eq!(
                    exact,
                    expected[..value_count],
                    "u64 exact bit_width={bit_width} groups={group_count}"
                );
            }
            // Full and truncated single groups.
            assert_eq!(
                unpack_group_padded::<u64>(&packed[..usize::from(bit_width)], bit_width),
                expected[..8]
            );
            if bit_width > 0 {
                let needed = (3 * usize::from(bit_width)).div_ceil(8);
                let partial = unpack_group_padded::<u64>(&packed[..needed], bit_width);
                assert_eq!(&partial[..3], &expected[..3], "u64 partial bw={bit_width}");
            }
        }
    }
}
