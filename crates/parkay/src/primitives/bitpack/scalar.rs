//! Scalar tail and fallback bit-unpacking kernels.
//!
//! Used for the final 1–3 groups when the remaining input slice is narrower than a 16-byte
//! SIMD load window, for `u64` widths `58..=63` (where a lane can straddle 9 bytes), for
//! targets without hardware shuffle + variable shift, and for truncated final groups via
//! [`unpack_group_padded`].

use super::PackedLane;

/// Bytes in the widest packed group: 8 values of 64 bits.
const GROUP_SIZE_MAX: usize = 64;

/// Loads `< 8` little-endian bytes into the low bytes of a `u64` without calling `memcpy`.
#[inline]
fn load_u64_le_short(src: &[u8]) -> u64 {
    debug_assert!(src.len() < 8);
    let mut word = 0_u64;
    for (i, &byte) in src.iter().enumerate() {
        word |= u64::from(byte) << (i * 8);
    }
    word
}

/// Loads up to 8 little-endian bytes from `src`, zero-filling any bytes past `src.len()`.
#[inline]
fn load_u64_le_padded(src: &[u8]) -> u64 {
    if let Some(full) = src.first_chunk::<8>() {
        u64::from_le_bytes(*full)
    } else {
        load_u64_le_short(src)
    }
}

/// Unpacks one 8-value group of `bit_width`-bit (`1..=7`) integers into `[u8; 8]`.
///
/// Every group is at most 7 bytes, so it fits in one `u64` register.
#[inline]
pub(super) fn unpack_group_u8_scalar(group_src: &[u8], bit_width: u8) -> [u8; 8] {
    let w = usize::from(bit_width);
    debug_assert!((1..=7).contains(&w));
    debug_assert!(group_src.len() >= w);
    let mask = (1_u64 << w) - 1;
    let word = load_u64_le_padded(&group_src[..w]);
    std::array::from_fn(|i| ((word >> (i * w)) & mask) as u8)
}

/// Unpacks one 8-value group of `bit_width`-bit (`1..=15`) integers into `[u16; 8]`.
///
/// Groups of width `<= 7` fit in one `u64`; widths `8..=15` assemble one `u128` from an
/// 8-byte load plus the remaining `1..=7` high bytes with zero stack zeroing or `memcpy`.
#[inline]
pub(super) fn unpack_group_u16_scalar(group_src: &[u8], bit_width: u8) -> [u16; 8] {
    let w = usize::from(bit_width);
    debug_assert!((1..=15).contains(&w));
    debug_assert!(group_src.len() >= w);
    if w <= 7 {
        return unpack_group_u8_scalar(group_src, bit_width).map(u16::from);
    }
    let group = &group_src[..w];
    let lo = load_u64_le_padded(group);
    let hi = load_u64_le_short(&group[8..]);
    let word = u128::from(lo) | (u128::from(hi) << 64);
    let mask = (1_u128 << w) - 1;
    std::array::from_fn(|i| ((word >> (i * w)) & mask) as u16)
}

/// Unpacks one 8-value group of `bit_width`-bit (`1..=31`) integers into `[u32; 8]`.
///
/// Widths `1..=7` and `8..=15` delegate to the single-`u64` / single-`u128` extractors;
/// widths `16..=31` extract each lane with one unaligned `u64` load (`shift + w <= 38`).
#[inline]
pub(super) fn unpack_group_u32_scalar(group_src: &[u8], bit_width: u8) -> [u32; 8] {
    let w = usize::from(bit_width);
    debug_assert!((1..=31).contains(&w));
    debug_assert!(group_src.len() >= w);
    if w <= 7 {
        return unpack_group_u8_scalar(group_src, bit_width).map(u32::from);
    }
    if w <= 15 {
        return unpack_group_u16_scalar(group_src, bit_width).map(u32::from);
    }
    let group = &group_src[..w];
    let mask = (1_u64 << w) - 1;
    std::array::from_fn(|i| {
        let bit = i * w;
        let byte = bit / 8;
        let shift = bit % 8;
        ((load_u64_le_padded(&group[byte..]) >> shift) & mask) as u32
    })
}

/// Unpacks one 8-value group of `bit_width`-bit (`1..=63`) integers into `[u64; 8]`.
///
/// For `w <= 57`, every lane fits in one `u64` load; for `58..=63`, a lane with
/// `shift + w > 64` pulls its remaining high bits from `group[byte + 8]`.
#[inline]
pub(super) fn unpack_group_u64_scalar(group_src: &[u8], bit_width: u8) -> [u64; 8] {
    let w = usize::from(bit_width);
    debug_assert!((1..=63).contains(&w));
    debug_assert!(group_src.len() >= w);
    if w <= 7 {
        return unpack_group_u8_scalar(group_src, bit_width).map(u64::from);
    }
    if w <= 15 {
        return unpack_group_u16_scalar(group_src, bit_width).map(u64::from);
    }
    let group = &group_src[..w];
    let mask = u64::MAX >> (64 - w);
    std::array::from_fn(|i| {
        let bit = i * w;
        let byte = bit / 8;
        let shift = bit % 8;
        let lo = load_u64_le_padded(&group[byte..]) >> shift;
        if shift + w <= 64 {
            lo & mask
        } else {
            // `shift + w <= 7 + 63 = 70`, and the last bit of lane `i` is `< 8 * w`, so
            // `byte + 8 < w` is guaranteed in bounds.
            let hi = u64::from(group[byte + 8]) << (64 - shift);
            (lo | hi) & mask
        }
    })
}

/// Scalar loop unpacking `dst.len() / 8` full groups of `bit_width` (`1..=7`) into `u8`,
/// returning the maximum unpacked value (for fused bounds validation).
pub(super) fn unpack_tail_u8(src: &[u8], dst: &mut [u8], bit_width: u8) -> u32 {
    let w = usize::from(bit_width);
    let (dst_groups, _) = dst.as_chunks_mut::<8>();
    let needed = dst_groups.len() * w;
    assert!(src.len() >= needed);
    let mut max_val = 0_u8;
    for (src_group, dst_group) in src[..needed].chunks_exact(w).zip(dst_groups.iter_mut()) {
        let vals = unpack_group_u8_scalar(src_group, bit_width);
        *dst_group = vals;
        for v in vals {
            max_val = max_val.max(v);
        }
    }
    u32::from(max_val)
}

/// Scalar loop unpacking `dst.len() / 8` full groups of `bit_width` (`1..=15`) into `u16`,
/// returning the maximum unpacked value.
pub(super) fn unpack_tail_u16(src: &[u8], dst: &mut [u16], bit_width: u8) -> u32 {
    let w = usize::from(bit_width);
    let (dst_groups, _) = dst.as_chunks_mut::<8>();
    let needed = dst_groups.len() * w;
    assert!(src.len() >= needed);
    let mut max_val = 0_u16;
    for (src_group, dst_group) in src[..needed].chunks_exact(w).zip(dst_groups.iter_mut()) {
        let vals = unpack_group_u16_scalar(src_group, bit_width);
        *dst_group = vals;
        for v in vals {
            max_val = max_val.max(v);
        }
    }
    u32::from(max_val)
}

/// Scalar loop unpacking `dst.len() / 16` full 8-value groups of `bit_width` (`1..=15`)
/// into little-endian `u16` byte slots in `dst`, returning the maximum unpacked value.
pub(super) fn unpack_tail_le_bytes_u16(src: &[u8], dst: &mut [u8], bit_width: u8) -> u32 {
    let w = usize::from(bit_width);
    let (dst_groups, _) = dst.as_chunks_mut::<16>();
    let needed = dst_groups.len() * w;
    assert!(src.len() >= needed);
    let mut max_val = 0_u16;
    for (src_group, dst_group) in src[..needed].chunks_exact(w).zip(dst_groups.iter_mut()) {
        let vals = unpack_group_u16_scalar(src_group, bit_width);
        let (lanes, _) = dst_group.as_chunks_mut::<2>();
        for (slot, v) in lanes.iter_mut().zip(vals) {
            *slot = v.to_le_bytes();
            max_val = max_val.max(v);
        }
    }
    u32::from(max_val)
}

/// Scalar loop unpacking `dst.len() / 8` full groups of `bit_width` (`1..=31`) into `u32`,
/// returning the maximum unpacked value.
pub(super) fn unpack_tail_u32(src: &[u8], dst: &mut [u32], bit_width: u8) -> u32 {
    let w = usize::from(bit_width);
    let (dst_groups, _) = dst.as_chunks_mut::<8>();
    let needed = dst_groups.len() * w;
    assert!(src.len() >= needed);
    let mut max_val = 0_u32;
    for (src_group, dst_group) in src[..needed].chunks_exact(w).zip(dst_groups.iter_mut()) {
        let vals = unpack_group_u32_scalar(src_group, bit_width);
        *dst_group = vals;
        for v in vals {
            max_val = max_val.max(v);
        }
    }
    max_val
}

/// Scalar loop unpacking `dst.len() / 32` full 8-value groups of `bit_width` (`1..=31`)
/// into little-endian `u32` byte slots in `dst`, returning the maximum unpacked value.
pub(super) fn unpack_tail_le_bytes_u32(src: &[u8], dst: &mut [u8], bit_width: u8) -> u32 {
    let w = usize::from(bit_width);
    let (dst_groups, _) = dst.as_chunks_mut::<32>();
    let needed = dst_groups.len() * w;
    assert!(src.len() >= needed);
    let mut max_val = 0_u32;
    for (src_group, dst_group) in src[..needed].chunks_exact(w).zip(dst_groups.iter_mut()) {
        let vals = unpack_group_u32_scalar(src_group, bit_width);
        let (lanes, _) = dst_group.as_chunks_mut::<4>();
        for (slot, v) in lanes.iter_mut().zip(vals) {
            *slot = v.to_le_bytes();
            max_val = max_val.max(v);
        }
    }
    max_val
}

/// Scalar loop unpacking `dst.len() / 8` full groups of `bit_width` (`1..=63`) into `u64`.
pub(super) fn unpack_tail_u64(src: &[u8], dst: &mut [u64], bit_width: u8) {
    let w = usize::from(bit_width);
    let (dst_groups, _) = dst.as_chunks_mut::<8>();
    let needed = dst_groups.len() * w;
    assert!(src.len() >= needed);
    for (src_group, dst_group) in src[..needed].chunks_exact(w).zip(dst_groups.iter_mut()) {
        *dst_group = unpack_group_u64_scalar(src_group, bit_width);
    }
}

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
