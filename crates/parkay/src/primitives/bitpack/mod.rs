//! Zero-`unsafe` SIMD bit-unpacking kernels for Parquet bit-packed groups: multi-bit
//! level runs (`bit_width` in `0..=8`, into `u8`), narrow dictionary codes (`0..=16` into
//! `u16`, `0..=32` into `u32`), RLE/bit-packed hybrid runs (`0..=32`, into `u32`), and
//! `DELTA_BINARY_PACKED` / `ALP` blocks (`0..=64`, into `u64`).
//!
//! Each Parquet bit-packed group holds 8 little-endian values packed tightly into
//! `bit_width` bytes. Full groups with a 16-byte load window inside `src` run through a
//! table-driven horizontal `fearless_simd` kernel (`swizzle_dyn` + variable right shift +
//! mask, with optional fused register-level `max` bounds validation); the remaining 1–3
//! tail groups finish via scalar extraction with zero input over-read slack required.

mod fused;
mod scalar;
mod tables;
#[cfg(test)]
mod tests;
mod unpack;

pub(crate) use scalar::unpack_group_padded;

/// An integer lane that bit-packed groups unpack into: `u8`, `u16`, `u32`, or `u64`.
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

impl PackedLane for u16 {
    #[inline]
    fn unpack_groups(src: &[u8], dst: &mut [Self], bit_width: u8) {
        unpack_groups_u16(src, dst, bit_width);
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

/// Unpacks `dst.len()` values (`dst.len()` must be a multiple of 8) packed at
/// `bit_width` (`0..=8`) bits per value from `src` into `dst`.
///
/// # Panics
///
/// Panics if `bit_width > 8`, `dst.len()` is not a multiple of 8, or `src` holds fewer
/// than `(dst.len() / 8) * usize::from(bit_width)` bytes.
pub(crate) fn unpack_groups_u8(src: &[u8], dst: &mut [u8], bit_width: u8) {
    unpack::unpack_u8_impl(src, dst, bit_width);
}

/// Unpacks `dst.len()` values (`dst.len()` must be a multiple of 8) packed at
/// `bit_width` (`0..=16`) bits per value from `src` into `dst`.
///
/// # Panics
///
/// Panics if `bit_width > 16`, `dst.len()` is not a multiple of 8, or `src` holds fewer
/// than `(dst.len() / 8) * usize::from(bit_width)` bytes.
pub(crate) fn unpack_groups_u16(src: &[u8], dst: &mut [u16], bit_width: u8) {
    unpack::unpack_u16_impl(src, dst, bit_width);
}

/// Unpacks `dst.len() / 2` values (`dst.len()` must be a multiple of 16) packed at
/// `bit_width` (`0..=16`) bits per value from `src` directly into little-endian `u16`
/// byte slots in `dst`.
///
/// # Panics
///
/// Panics if `bit_width > 16`, `dst.len()` is not a multiple of 16, or `src` holds fewer
/// than `(dst.len() / 16) * usize::from(bit_width)` bytes.
pub(crate) fn unpack_groups_le_bytes_u16(src: &[u8], dst: &mut [u8], bit_width: u8) {
    unpack::unpack_le_bytes_u16_impl(src, dst, bit_width);
}

/// Unpacks `dst.len()` values (`dst.len()` must be a multiple of 8) packed at
/// `bit_width` (`0..=32`) bits per value from `src` into `dst`.
///
/// # Panics
///
/// Panics if `bit_width > 32`, `dst.len()` is not a multiple of 8, or `src` holds fewer
/// than `(dst.len() / 8) * usize::from(bit_width)` bytes.
pub(crate) fn unpack_groups_u32(src: &[u8], dst: &mut [u32], bit_width: u8) {
    unpack::unpack_u32_impl(src, dst, bit_width);
}

/// Unpacks `dst.len() / 4` values (`dst.len()` must be a multiple of 32) packed at
/// `bit_width` (`0..=32`) bits per value from `src` directly into little-endian `u32`
/// byte slots in `dst`.
///
/// # Panics
///
/// Panics if `bit_width > 32`, `dst.len()` is not a multiple of 32, or `src` holds fewer
/// than `(dst.len() / 32) * usize::from(bit_width)` bytes.
pub(crate) fn unpack_groups_le_bytes_u32(src: &[u8], dst: &mut [u8], bit_width: u8) {
    unpack::unpack_le_bytes_u32_impl(src, dst, bit_width);
}

/// Unpacks `dst.len()` values (`dst.len()` must be a multiple of 8) packed at
/// `bit_width` (`0..=64`) bits per value from `src` into `dst`.
///
/// # Panics
///
/// Panics if `bit_width > 64`, `dst.len()` is not a multiple of 8, or `src` holds fewer
/// than `(dst.len() / 8) * usize::from(bit_width)` bytes.
pub(crate) fn unpack_groups_u64(src: &[u8], dst: &mut [u64], bit_width: u8) {
    unpack::unpack_u64_impl(src, dst, bit_width);
}

/// Unpacks `dst.len()` values (`dst.len()` must be a multiple of 8) packed at
/// `bit_width` (`0..=8`) bits per value from `src` into `dst`, fusing bounds validation
/// (`< max_exclusive`) into the unpack loop.
///
/// # Errors
///
/// Returns `Err(first_offending_value)` if any unpacked value is `>= max_exclusive`.
///
/// # Panics
///
/// Panics if `bit_width > 8`, `dst.len()` is not a multiple of 8, or `src` holds fewer
/// than `(dst.len() / 8) * usize::from(bit_width)` bytes.
pub(crate) fn unpack_groups_checked_u8(
    src: &[u8],
    dst: &mut [u8],
    bit_width: u8,
    max_exclusive: u32,
) -> Result<(), u32> {
    unpack::unpack_checked_u8_impl(src, dst, bit_width, max_exclusive)
}

/// Unpacks `dst.len()` values (`dst.len()` must be a multiple of 8) packed at
/// `bit_width` (`0..=16`) bits per value from `src` into `dst`, fusing bounds validation
/// (`< max_exclusive`) into the unpack loop.
///
/// # Errors
///
/// Returns `Err(first_offending_value)` if any unpacked value is `>= max_exclusive`.
///
/// # Panics
///
/// Panics if `bit_width > 16`, `dst.len()` is not a multiple of 8, or `src` holds fewer
/// than `(dst.len() / 8) * usize::from(bit_width)` bytes.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "Phase 1 u16 checked lane API for upcoming phases")
)]
pub(crate) fn unpack_groups_checked_u16(
    src: &[u8],
    dst: &mut [u16],
    bit_width: u8,
    max_exclusive: u32,
) -> Result<(), u32> {
    unpack::unpack_checked_u16_impl(src, dst, bit_width, max_exclusive)
}

/// Unpacks `dst.len() / 2` values (`dst.len()` must be a multiple of 16) packed at
/// `bit_width` (`0..=16`) bits per value from `src` directly into little-endian `u16`
/// byte slots in `dst`, fusing bounds validation (`< max_exclusive`) into the unpack loop.
///
/// # Errors
///
/// Returns `Err(first_offending_value)` if any unpacked value is `>= max_exclusive`.
///
/// # Panics
///
/// Panics if `bit_width > 16`, `dst.len()` is not a multiple of 16, or `src` holds fewer
/// than `(dst.len() / 16) * usize::from(bit_width)` bytes.
pub(crate) fn unpack_groups_checked_le_bytes_u16(
    src: &[u8],
    dst: &mut [u8],
    bit_width: u8,
    max_exclusive: u32,
) -> Result<(), u32> {
    unpack::unpack_checked_le_bytes_u16_impl(src, dst, bit_width, max_exclusive)
}

/// Unpacks `dst.len()` values (`dst.len()` must be a multiple of 8) packed at
/// `bit_width` (`0..=32`) bits per value from `src` into `dst`, fusing bounds validation
/// (`< max_exclusive`) into the unpack loop.
///
/// # Errors
///
/// Returns `Err(first_offending_value)` if any unpacked value is `>= max_exclusive`.
///
/// # Panics
///
/// Panics if `bit_width > 32`, `dst.len()` is not a multiple of 8, or `src` holds fewer
/// than `(dst.len() / 8) * usize::from(bit_width)` bytes.
pub(crate) fn unpack_groups_checked_u32(
    src: &[u8],
    dst: &mut [u32],
    bit_width: u8,
    max_exclusive: u32,
) -> Result<(), u32> {
    unpack::unpack_checked_u32_impl(src, dst, bit_width, max_exclusive)
}

/// Unpacks `dst.len() / 4` values (`dst.len()` must be a multiple of 32) packed at
/// `bit_width` (`0..=32`) bits per value from `src` directly into little-endian `u32`
/// byte slots in `dst`, fusing bounds validation (`< max_exclusive`) into the unpack loop.
///
/// # Errors
///
/// Returns `Err(first_offending_value)` if any unpacked value is `>= max_exclusive`.
///
/// # Panics
///
/// Panics if `bit_width > 32`, `dst.len()` is not a multiple of 32, or `src` holds fewer
/// than `(dst.len() / 32) * usize::from(bit_width)` bytes.
pub(crate) fn unpack_groups_checked_le_bytes_u32(
    src: &[u8],
    dst: &mut [u8],
    bit_width: u8,
    max_exclusive: u32,
) -> Result<(), u32> {
    unpack::unpack_checked_le_bytes_u32_impl(src, dst, bit_width, max_exclusive)
}

/// Unpacks `dst.len() / 4` values (`dst.len()` must be a multiple of 32) packed at
/// `bit_width` (`0..=32`) bits per value from `src`, adds `min_delta` to each delta, and
/// computes the wrapping inclusive prefix sum starting from `prev`, writing little-endian
/// `u32` bytes directly into `dst`. Returns the final running accumulator.
///
/// # Panics
///
/// Panics if `bit_width > 32`, `dst.len()` is not a multiple of 32, or `src` holds fewer
/// than `(dst.len() / 32) * usize::from(bit_width)` bytes.
#[inline]
pub(crate) fn unpack_delta_prefix_sum_u32(
    src: &[u8],
    dst: &mut [u8],
    bit_width: u8,
    min_delta: u32,
    prev: u32,
) -> u32 {
    fused::unpack_delta_prefix_sum_u32_impl(src, dst, bit_width, min_delta, prev)
}

/// Unpacks `dst.len() / 8` values (`dst.len()` must be a multiple of 64) packed at
/// `bit_width` (`0..=64`) bits per value from `src`, adds `min_delta` to each delta, and
/// computes the wrapping inclusive prefix sum starting from `prev`, writing little-endian
/// `u64` bytes directly into `dst`. Returns the final running accumulator.
///
/// # Panics
///
/// Panics if `bit_width > 64`, `dst.len()` is not a multiple of 64, or `src` holds fewer
/// than `(dst.len() / 64) * usize::from(bit_width)` bytes.
#[inline]
pub(crate) fn unpack_delta_prefix_sum_u64(
    src: &[u8],
    dst: &mut [u8],
    bit_width: u8,
    min_delta: u64,
    prev: u64,
) -> u64 {
    fused::unpack_delta_prefix_sum_u64_impl(src, dst, bit_width, min_delta, prev)
}

#[cfg(test)]
fn pack_lsb<T: Copy + Into<u64>>(values: &[T], bit_width: u8) -> Vec<u8> {
    let width = usize::from(bit_width);
    let mut out = vec![0_u8; (values.len() * width).div_ceil(8)];
    let mut bit_pos = 0_usize;
    for &value in values {
        let bits: u64 = value.into();
        for bit in 0..width {
            if (bits >> bit) & 1 != 0 {
                out[bit_pos >> 3] |= 1_u8 << (bit_pos & 7);
            }
            bit_pos += 1;
        }
    }
    out
}

/// Packs `values` LSB-first at `bit_width` (`0..=32`) bits per value into
/// `ceil(values.len() * bit_width / 8)` bytes.
#[cfg(test)]
pub(crate) fn pack_lsb_u32(values: &[u32], bit_width: u8) -> Vec<u8> {
    pack_lsb(values, bit_width)
}

/// Packs `values` LSB-first at `bit_width` (`0..=64`) bits per value into
/// `ceil(values.len() * bit_width / 8)` bytes.
#[cfg(test)]
pub(crate) fn pack_lsb_u64(values: &[u64], bit_width: u8) -> Vec<u8> {
    pack_lsb(values, bit_width)
}
