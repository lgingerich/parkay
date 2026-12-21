//! Scalar LSB-first bit-packing kernels mirroring `unpack`: packs 8-value groups of
//! `u8`, `u32`, or `u64` into tightly packed little-endian bit streams.
//!
//! Each group of 8 values at `bit_width` occupies exactly `bit_width` bytes. Values must
//! already fit within `bit_width` bits (verified with `debug_assert!`).

/// Packs one 8-value group of `u8` at `bit_width` (`0..=8`) bits per value into `out`
/// (`out.len() == usize::from(bit_width)`).
#[inline]
pub(crate) fn pack_group_u8(group: [u8; 8], out: &mut [u8], bit_width: u8) {
    let width = usize::from(bit_width);
    debug_assert!(bit_width <= 8);
    debug_assert_eq!(out.len(), width);

    match bit_width {
        0 => {}
        1 => {
            debug_assert!(group.iter().all(|&v| v <= 1));
            out[0] = (group[0] & 1)
                | ((group[1] & 1) << 1)
                | ((group[2] & 1) << 2)
                | ((group[3] & 1) << 3)
                | ((group[4] & 1) << 4)
                | ((group[5] & 1) << 5)
                | ((group[6] & 1) << 6)
                | ((group[7] & 1) << 7);
        }
        2 => {
            debug_assert!(group.iter().all(|&v| v <= 3));
            out[0] = (group[0] & 3)
                | ((group[1] & 3) << 2)
                | ((group[2] & 3) << 4)
                | ((group[3] & 3) << 6);
            out[1] = (group[4] & 3)
                | ((group[5] & 3) << 2)
                | ((group[6] & 3) << 4)
                | ((group[7] & 3) << 6);
        }
        4 => {
            debug_assert!(group.iter().all(|&v| v <= 15));
            out[0] = (group[0] & 15) | ((group[1] & 15) << 4);
            out[1] = (group[2] & 15) | ((group[3] & 15) << 4);
            out[2] = (group[4] & 15) | ((group[5] & 15) << 4);
            out[3] = (group[6] & 15) | ((group[7] & 15) << 4);
        }
        8 => out.copy_from_slice(&group),
        _ => {
            let mask = (1_u64 << width) - 1;
            let mut word = 0_u64;
            for (i, &val) in group.iter().enumerate() {
                debug_assert!(u64::from(val) <= mask);
                word |= (u64::from(val) & mask) << (i * width);
            }
            for dst_byte in out.iter_mut() {
                *dst_byte = word as u8;
                word >>= 8;
            }
        }
    }
}

/// Packs `src.len()` `u8` values (`src.len()` must be a multiple of 8) at `bit_width`
/// (`0..=8`) bits per value into `dst`, which must have length
/// `(src.len() / 8) * usize::from(bit_width)`.
#[cfg(test)]
pub(crate) fn pack_groups_u8(src: &[u8], dst: &mut [u8], bit_width: u8) {
    let width = usize::from(bit_width);
    debug_assert!(bit_width <= 8);
    debug_assert!(src.len().is_multiple_of(8));
    debug_assert_eq!(dst.len(), (src.len() / 8) * width);

    let (groups, _) = src.as_chunks::<8>();
    match bit_width {
        0 => {}
        1 => {
            for (group, out) in groups.iter().zip(dst.iter_mut()) {
                debug_assert!(group.iter().all(|&v| v <= 1));
                *out = (group[0] & 1)
                    | ((group[1] & 1) << 1)
                    | ((group[2] & 1) << 2)
                    | ((group[3] & 1) << 3)
                    | ((group[4] & 1) << 4)
                    | ((group[5] & 1) << 5)
                    | ((group[6] & 1) << 6)
                    | ((group[7] & 1) << 7);
            }
        }
        2 => {
            let (out_chunks, _) = dst.as_chunks_mut::<2>();
            for (group, out) in groups.iter().zip(out_chunks.iter_mut()) {
                debug_assert!(group.iter().all(|&v| v <= 3));
                out[0] = (group[0] & 3)
                    | ((group[1] & 3) << 2)
                    | ((group[2] & 3) << 4)
                    | ((group[3] & 3) << 6);
                out[1] = (group[4] & 3)
                    | ((group[5] & 3) << 2)
                    | ((group[6] & 3) << 4)
                    | ((group[7] & 3) << 6);
            }
        }
        4 => {
            let (out_chunks, _) = dst.as_chunks_mut::<4>();
            for (group, out) in groups.iter().zip(out_chunks.iter_mut()) {
                debug_assert!(group.iter().all(|&v| v <= 15));
                out[0] = (group[0] & 15) | ((group[1] & 15) << 4);
                out[1] = (group[2] & 15) | ((group[3] & 15) << 4);
                out[2] = (group[4] & 15) | ((group[5] & 15) << 4);
                out[3] = (group[6] & 15) | ((group[7] & 15) << 4);
            }
        }
        8 => dst.copy_from_slice(src),
        _ => {
            let mask = (1_u64 << width) - 1;
            for (group, out) in groups.iter().zip(dst.chunks_exact_mut(width)) {
                let mut word = 0_u64;
                for (i, &val) in group.iter().enumerate() {
                    debug_assert!(u64::from(val) <= mask);
                    word |= (u64::from(val) & mask) << (i * width);
                }
                out.copy_from_slice(&word.to_le_bytes()[..width]);
            }
        }
    }
}

/// Packs one 8-value group of `u32` at `bit_width` (`1..=7`, `9..=15`, or `17..=31`) bits
/// per value into `out`.
#[inline]
fn pack_group_u32_general(group: &[u32; 8], out: &mut [u8], bit_width: u8) {
    let width = usize::from(bit_width);
    if width <= 7 {
        let mask = (1_u64 << width) - 1;
        let mut word = 0_u64;
        for (i, &val) in group.iter().enumerate() {
            debug_assert!(u64::from(val) <= mask);
            word |= (u64::from(val) & mask) << (i * width);
        }
        for dst_byte in out.iter_mut() {
            *dst_byte = word as u8;
            word >>= 8;
        }
        return;
    }
    if width <= 15 {
        let mask = (1_u128 << width) - 1;
        let mut word = 0_u128;
        for (i, &val) in group.iter().enumerate() {
            debug_assert!(u128::from(val) <= mask);
            word |= (u128::from(val) & mask) << (i * width);
        }
        for dst_byte in out.iter_mut() {
            *dst_byte = word as u8;
            word >>= 8;
        }
        return;
    }
    let mask = (1_u64 << width) - 1;
    let mut acc = 0_u64;
    let mut acc_bits = 0_usize;
    let mut pos = 0_usize;
    for &val in group {
        debug_assert!(u64::from(val) <= mask);
        acc |= (u64::from(val) & mask) << acc_bits;
        acc_bits += width;
        while acc_bits >= 8 {
            out[pos] = acc as u8;
            pos += 1;
            acc >>= 8;
            acc_bits -= 8;
        }
    }
    debug_assert_eq!(acc_bits, 0);
    debug_assert_eq!(pos, width);
}

/// Packs one 8-value group of `u32` at `bit_width` (`0..=32`) bits per value into `out`
/// (`out.len() == usize::from(bit_width)`).
#[inline]
pub(crate) fn pack_group_u32(group: &[u32; 8], out: &mut [u8], bit_width: u8) {
    let width = usize::from(bit_width);
    debug_assert!(bit_width <= 32);
    debug_assert_eq!(out.len(), width);

    match bit_width {
        0 => {}
        1 => {
            out[0] = ((group[0] & 1)
                | ((group[1] & 1) << 1)
                | ((group[2] & 1) << 2)
                | ((group[3] & 1) << 3)
                | ((group[4] & 1) << 4)
                | ((group[5] & 1) << 5)
                | ((group[6] & 1) << 6)
                | ((group[7] & 1) << 7)) as u8;
        }
        2 => {
            out[0] = ((group[0] & 3)
                | ((group[1] & 3) << 2)
                | ((group[2] & 3) << 4)
                | ((group[3] & 3) << 6)) as u8;
            out[1] = ((group[4] & 3)
                | ((group[5] & 3) << 2)
                | ((group[6] & 3) << 4)
                | ((group[7] & 3) << 6)) as u8;
        }
        4 => {
            out[0] = ((group[0] & 15) | ((group[1] & 15) << 4)) as u8;
            out[1] = ((group[2] & 15) | ((group[3] & 15) << 4)) as u8;
            out[2] = ((group[4] & 15) | ((group[5] & 15) << 4)) as u8;
            out[3] = ((group[6] & 15) | ((group[7] & 15) << 4)) as u8;
        }
        8 => {
            for (dst_byte, &val) in out.iter_mut().zip(group.iter()) {
                debug_assert!(u8::try_from(val).is_ok());
                *dst_byte = val as u8;
            }
        }
        16 => {
            let (out_chunks, _) = out.as_chunks_mut::<2>();
            for (chunk, &val) in out_chunks.iter_mut().zip(group.iter()) {
                debug_assert!(u16::try_from(val).is_ok());
                *chunk = (val as u16).to_le_bytes();
            }
        }
        32 => {
            let (out_chunks, _) = out.as_chunks_mut::<4>();
            for (chunk, &val) in out_chunks.iter_mut().zip(group.iter()) {
                *chunk = val.to_le_bytes();
            }
        }
        _ => pack_group_u32_general(group, out, bit_width),
    }
}

/// Packs `src.len()` `u32` values (`src.len()` must be a multiple of 8) at `bit_width`
/// (`0..=32`) bits per value into `dst`, which must have length
/// `(src.len() / 8) * usize::from(bit_width)`.
pub(crate) fn pack_groups_u32(src: &[u32], dst: &mut [u8], bit_width: u8) {
    let width = usize::from(bit_width);
    debug_assert!(bit_width <= 32);
    debug_assert!(src.len().is_multiple_of(8));
    debug_assert_eq!(dst.len(), (src.len() / 8) * width);

    let (groups, _) = src.as_chunks::<8>();
    match bit_width {
        0 => {}
        1 => {
            for (group, out) in groups.iter().zip(dst.iter_mut()) {
                *out = ((group[0] & 1)
                    | ((group[1] & 1) << 1)
                    | ((group[2] & 1) << 2)
                    | ((group[3] & 1) << 3)
                    | ((group[4] & 1) << 4)
                    | ((group[5] & 1) << 5)
                    | ((group[6] & 1) << 6)
                    | ((group[7] & 1) << 7)) as u8;
            }
        }
        2 => {
            let (out_chunks, _) = dst.as_chunks_mut::<2>();
            for (group, out) in groups.iter().zip(out_chunks.iter_mut()) {
                out[0] = ((group[0] & 3)
                    | ((group[1] & 3) << 2)
                    | ((group[2] & 3) << 4)
                    | ((group[3] & 3) << 6)) as u8;
                out[1] = ((group[4] & 3)
                    | ((group[5] & 3) << 2)
                    | ((group[6] & 3) << 4)
                    | ((group[7] & 3) << 6)) as u8;
            }
        }
        4 => {
            let (out_chunks, _) = dst.as_chunks_mut::<4>();
            for (group, out) in groups.iter().zip(out_chunks.iter_mut()) {
                out[0] = ((group[0] & 15) | ((group[1] & 15) << 4)) as u8;
                out[1] = ((group[2] & 15) | ((group[3] & 15) << 4)) as u8;
                out[2] = ((group[4] & 15) | ((group[5] & 15) << 4)) as u8;
                out[3] = ((group[6] & 15) | ((group[7] & 15) << 4)) as u8;
            }
        }
        8 => {
            for (dst_byte, &val) in dst.iter_mut().zip(src.iter()) {
                debug_assert!(u8::try_from(val).is_ok());
                *dst_byte = val as u8;
            }
        }
        16 => {
            let (out_chunks, _) = dst.as_chunks_mut::<2>();
            for (chunk, &val) in out_chunks.iter_mut().zip(src.iter()) {
                debug_assert!(u16::try_from(val).is_ok());
                *chunk = (val as u16).to_le_bytes();
            }
        }
        32 => {
            let (out_chunks, _) = dst.as_chunks_mut::<4>();
            for (chunk, &val) in out_chunks.iter_mut().zip(src.iter()) {
                *chunk = val.to_le_bytes();
            }
        }
        _ => {
            for (group, out) in groups.iter().zip(dst.chunks_exact_mut(width)) {
                pack_group_u32_general(group, out, bit_width);
            }
        }
    }
}

/// Packs one 8-value group of `u64` at `bit_width` (`1..=63`) bits per value into `out`.
#[inline]
fn pack_group_u64_general(group: &[u64; 8], out: &mut [u8], bit_width: u8) {
    let width = usize::from(bit_width);
    if width <= 7 {
        let mask = (1_u64 << width) - 1;
        let mut word = 0_u64;
        for (i, &val) in group.iter().enumerate() {
            debug_assert!(val <= mask);
            word |= (val & mask) << (i * width);
        }
        for dst_byte in out.iter_mut() {
            *dst_byte = word as u8;
            word >>= 8;
        }
        return;
    }
    if width <= 15 {
        let mask = (1_u128 << width) - 1;
        let mut word = 0_u128;
        for (i, &val) in group.iter().enumerate() {
            debug_assert!(u128::from(val) <= mask);
            word |= (u128::from(val) & mask) << (i * width);
        }
        for dst_byte in out.iter_mut() {
            *dst_byte = word as u8;
            word >>= 8;
        }
        return;
    }
    let mask = u64::MAX >> (64 - width);
    let mut acc = 0_u128;
    let mut acc_bits = 0_usize;
    let mut pos = 0_usize;
    for &val in group {
        debug_assert!(val <= mask);
        acc |= u128::from(val & mask) << acc_bits;
        acc_bits += width;
        while acc_bits >= 8 {
            out[pos] = acc as u8;
            pos += 1;
            acc >>= 8;
            acc_bits -= 8;
        }
    }
    debug_assert_eq!(acc_bits, 0);
    debug_assert_eq!(pos, width);
}

/// Packs `src.len()` `u64` values (`src.len()` must be a multiple of 8) at `bit_width`
/// (`0..=64`) bits per value into `dst`, which must have length
/// `(src.len() / 8) * usize::from(bit_width)`.
pub(crate) fn pack_groups_u64(src: &[u64], dst: &mut [u8], bit_width: u8) {
    let width = usize::from(bit_width);
    debug_assert!(bit_width <= 64);
    debug_assert!(src.len().is_multiple_of(8));
    debug_assert_eq!(dst.len(), (src.len() / 8) * width);

    match bit_width {
        0 => {}
        1 => {
            let (groups, _) = src.as_chunks::<8>();
            for (group, out) in groups.iter().zip(dst.iter_mut()) {
                *out = ((group[0] & 1)
                    | ((group[1] & 1) << 1)
                    | ((group[2] & 1) << 2)
                    | ((group[3] & 1) << 3)
                    | ((group[4] & 1) << 4)
                    | ((group[5] & 1) << 5)
                    | ((group[6] & 1) << 6)
                    | ((group[7] & 1) << 7)) as u8;
            }
        }
        2 => {
            let (groups, _) = src.as_chunks::<8>();
            let (out_chunks, _) = dst.as_chunks_mut::<2>();
            for (group, out) in groups.iter().zip(out_chunks.iter_mut()) {
                out[0] = ((group[0] & 3)
                    | ((group[1] & 3) << 2)
                    | ((group[2] & 3) << 4)
                    | ((group[3] & 3) << 6)) as u8;
                out[1] = ((group[4] & 3)
                    | ((group[5] & 3) << 2)
                    | ((group[6] & 3) << 4)
                    | ((group[7] & 3) << 6)) as u8;
            }
        }
        4 => {
            let (groups, _) = src.as_chunks::<8>();
            let (out_chunks, _) = dst.as_chunks_mut::<4>();
            for (group, out) in groups.iter().zip(out_chunks.iter_mut()) {
                out[0] = ((group[0] & 15) | ((group[1] & 15) << 4)) as u8;
                out[1] = ((group[2] & 15) | ((group[3] & 15) << 4)) as u8;
                out[2] = ((group[4] & 15) | ((group[5] & 15) << 4)) as u8;
                out[3] = ((group[6] & 15) | ((group[7] & 15) << 4)) as u8;
            }
        }
        64 => {
            let (out_chunks, _) = dst.as_chunks_mut::<8>();
            for (out, &val) in out_chunks.iter_mut().zip(src.iter()) {
                *out = val.to_le_bytes();
            }
        }
        32 => {
            let (out_chunks, _) = dst.as_chunks_mut::<4>();
            for (out, &val) in out_chunks.iter_mut().zip(src.iter()) {
                debug_assert!(u32::try_from(val).is_ok());
                *out = (val as u32).to_le_bytes();
            }
        }
        16 => {
            let (out_chunks, _) = dst.as_chunks_mut::<2>();
            for (out, &val) in out_chunks.iter_mut().zip(src.iter()) {
                debug_assert!(u16::try_from(val).is_ok());
                *out = (val as u16).to_le_bytes();
            }
        }
        8 => {
            for (out, &val) in dst.iter_mut().zip(src.iter()) {
                debug_assert!(u8::try_from(val).is_ok());
                *out = val as u8;
            }
        }
        _ => {
            let (groups, _) = src.as_chunks::<8>();
            for (group, out) in groups.iter().zip(dst.chunks_exact_mut(width)) {
                pack_group_u64_general(group, out, bit_width);
            }
        }
    }
}

/// Packs one 32-value `u32` miniblock (4 groups of 8) into a stack buffer and appends to
/// `out`, avoiding per-miniblock `Vec::resize` zero-fills and variable-length `memcpy`.
pub(crate) fn pack_miniblock_u32(src: &[u32; 32], bit_width: u8, out: &mut Vec<u8>) {
    let width = usize::from(bit_width);
    debug_assert!(bit_width <= 32);
    if width == 0 {
        return;
    }
    let byte_len = 4 * width;
    let mut buf = [0_u8; 4 * 32 + 16];
    let (groups, _) = src.as_chunks::<8>();
    if width <= 7 {
        let mask = (1_u64 << width) - 1;
        let mut pos = 0_usize;
        for group in groups {
            let word = (u64::from(group[0]) & mask)
                | ((u64::from(group[1]) & mask) << width)
                | ((u64::from(group[2]) & mask) << (2 * width))
                | ((u64::from(group[3]) & mask) << (3 * width))
                | ((u64::from(group[4]) & mask) << (4 * width))
                | ((u64::from(group[5]) & mask) << (5 * width))
                | ((u64::from(group[6]) & mask) << (6 * width))
                | ((u64::from(group[7]) & mask) << (7 * width));
            buf[pos..pos + 8].copy_from_slice(&word.to_le_bytes());
            pos += width;
        }
    } else if width <= 15 {
        let mask = (1_u128 << width) - 1;
        let mut pos = 0_usize;
        for group in groups {
            let word = (u128::from(group[0]) & mask)
                | ((u128::from(group[1]) & mask) << width)
                | ((u128::from(group[2]) & mask) << (2 * width))
                | ((u128::from(group[3]) & mask) << (3 * width))
                | ((u128::from(group[4]) & mask) << (4 * width))
                | ((u128::from(group[5]) & mask) << (5 * width))
                | ((u128::from(group[6]) & mask) << (6 * width))
                | ((u128::from(group[7]) & mask) << (7 * width));
            buf[pos..pos + 16].copy_from_slice(&word.to_le_bytes());
            pos += width;
        }
    } else {
        pack_groups_u32(src, &mut buf[..byte_len], bit_width);
    }
    out.extend_from_slice(&buf[..byte_len]);
}

/// Packs one 32-value `u64` miniblock (4 groups of 8) into a stack buffer and appends to
/// `out`, avoiding per-miniblock `Vec::resize` zero-fills and variable-length `memcpy`.
pub(crate) fn pack_miniblock_u64(src: &[u64; 32], bit_width: u8, out: &mut Vec<u8>) {
    let width = usize::from(bit_width);
    debug_assert!(bit_width <= 64);
    if width == 0 {
        return;
    }
    let byte_len = 4 * width;
    let mut buf = [0_u8; 4 * 64 + 16];
    let (groups, _) = src.as_chunks::<8>();
    if width <= 7 {
        let mask = (1_u64 << width) - 1;
        let mut pos = 0_usize;
        for group in groups {
            let word = (group[0] & mask)
                | ((group[1] & mask) << width)
                | ((group[2] & mask) << (2 * width))
                | ((group[3] & mask) << (3 * width))
                | ((group[4] & mask) << (4 * width))
                | ((group[5] & mask) << (5 * width))
                | ((group[6] & mask) << (6 * width))
                | ((group[7] & mask) << (7 * width));
            buf[pos..pos + 8].copy_from_slice(&word.to_le_bytes());
            pos += width;
        }
    } else if width <= 15 {
        let mask = (1_u128 << width) - 1;
        let mut pos = 0_usize;
        for group in groups {
            let word = (u128::from(group[0]) & mask)
                | ((u128::from(group[1]) & mask) << width)
                | ((u128::from(group[2]) & mask) << (2 * width))
                | ((u128::from(group[3]) & mask) << (3 * width))
                | ((u128::from(group[4]) & mask) << (4 * width))
                | ((u128::from(group[5]) & mask) << (5 * width))
                | ((u128::from(group[6]) & mask) << (6 * width))
                | ((u128::from(group[7]) & mask) << (7 * width));
            buf[pos..pos + 16].copy_from_slice(&word.to_le_bytes());
            pos += width;
        }
    } else {
        pack_groups_u64(src, &mut buf[..byte_len], bit_width);
    }
    out.extend_from_slice(&buf[..byte_len]);
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::{pack_groups_u8, pack_groups_u32, pack_groups_u64};
    use crate::primitives::bitpack::{unpack_groups_u8, unpack_groups_u32, unpack_groups_u64};

    #[test]
    fn pack_unpack_roundtrip_every_width_u8_u32_u64() {
        for bit_width in 0_u8..=8 {
            let mask = if bit_width == 0 {
                0
            } else {
                u8::MAX >> (8 - bit_width)
            };
            let src: Vec<u8> = (0_u8..32).map(|i| i.wrapping_mul(37) & mask).collect();
            let mut packed = vec![0_u8; 4 * usize::from(bit_width)];
            pack_groups_u8(&src, &mut packed, bit_width);
            let mut unpacked = vec![0_u8; src.len()];
            unpack_groups_u8(&packed, &mut unpacked, bit_width);
            assert_eq!(unpacked, src, "u8 width={bit_width}");
        }

        for bit_width in 0_u8..=32 {
            let mask = if bit_width == 0 {
                0
            } else {
                u32::MAX >> (32 - bit_width)
            };
            let src: Vec<u32> = (0_u32..32)
                .map(|i| i.wrapping_mul(0x9E37_79B9) & mask)
                .collect();
            let mut packed = vec![0_u8; 4 * usize::from(bit_width)];
            pack_groups_u32(&src, &mut packed, bit_width);
            let mut unpacked = vec![0_u32; src.len()];
            unpack_groups_u32(&packed, &mut unpacked, bit_width);
            assert_eq!(unpacked, src, "u32 width={bit_width}");
        }

        for bit_width in 0_u8..=64 {
            let mask = if bit_width == 0 {
                0
            } else {
                u64::MAX >> (64 - bit_width)
            };
            let src: Vec<u64> = (0_u64..32)
                .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15) & mask)
                .collect();
            let mut packed = vec![0_u8; 4 * usize::from(bit_width)];
            pack_groups_u64(&src, &mut packed, bit_width);
            let mut unpacked = vec![0_u64; src.len()];
            unpack_groups_u64(&packed, &mut unpacked, bit_width);
            assert_eq!(unpacked, src, "u64 width={bit_width}");
        }
    }

    proptest! {
        #[test]
        fn proptest_pack_u32_roundtrip(bit_width in 0_u8..=32, groups in 1_usize..=6, raw in prop::collection::vec(any::<u32>(), 48)) {
            let n = groups * 8;
            let mask = if bit_width == 0 { 0 } else { u32::MAX >> (32 - bit_width) };
            let src: Vec<u32> = raw[..n].iter().map(|&v| v & mask).collect();
            let mut packed = vec![0_u8; groups * usize::from(bit_width)];
            pack_groups_u32(&src, &mut packed, bit_width);
            let mut unpacked = vec![0_u32; n];
            unpack_groups_u32(&packed, &mut unpacked, bit_width);
            prop_assert_eq!(unpacked, src);
        }

        #[test]
        fn proptest_pack_u64_roundtrip(bit_width in 0_u8..=64, groups in 1_usize..=4, raw in prop::collection::vec(any::<u64>(), 32)) {
            let n = groups * 8;
            let mask = if bit_width == 0 { 0 } else { u64::MAX >> (64 - bit_width) };
            let src: Vec<u64> = raw[..n].iter().map(|&v| v & mask).collect();
            let mut packed = vec![0_u8; groups * usize::from(bit_width)];
            pack_groups_u64(&src, &mut packed, bit_width);
            let mut unpacked = vec![0_u64; n];
            unpack_groups_u64(&packed, &mut unpacked, bit_width);
            prop_assert_eq!(unpacked, src);
        }
    }
}
