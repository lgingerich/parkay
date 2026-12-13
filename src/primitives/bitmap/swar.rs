//! SWAR byte-threshold comparison masks: packing `values[i] >= threshold` into LSB-first
//! bitmasks without branches.

/// Packs 8 unsigned comparisons `chunk[i] >= threshold` into one LSB-first mask byte.
///
/// `low_threshold` must be `u64::from(threshold & 0x7F) * 0x0101_0101_0101_0101`, and
/// `THRESHOLD_HIGH` must equal `threshold >= 128`.
///
/// Subtracting `threshold & 0x7F` from `(word | 0x80..80)` stays in `[1, 255]` per lane
/// (so borrows never cross lanes) and leaves bit 7 set iff `(byte & 0x7F) >= (threshold &
/// 0x7F)`. Combining with bit 7 of `word` (`|` for `threshold < 128`, `&` for `>= 128`)
/// resolves the full `0..=255` unsigned comparison, and multiplying by `GATHER_MUL` packs
/// bits `7, 15, ..., 63` into bits `56..64` with zero bit collisions.
#[inline]
fn bytes_ge_mask_8<const THRESHOLD_HIGH: bool>(chunk: [u8; 8], low_threshold: u64) -> u8 {
    const HIGH_BITS: u64 = 0x8080_8080_8080_8080;
    const GATHER_MUL: u64 = 0x0002_0408_1020_4081;

    let word = u64::from_le_bytes(chunk);
    let diff = (word | HIGH_BITS).wrapping_sub(low_threshold);
    let ge_high = if THRESHOLD_HIGH {
        (word & diff) & HIGH_BITS
    } else {
        (word | diff) & HIGH_BITS
    };
    (ge_high.wrapping_mul(GATHER_MUL) >> 56) as u8
}

/// Packs `chunks.len()` 8-byte comparisons `chunk[i] >= threshold` into the leading bytes
/// of `out` (one LSB-first mask byte per chunk).
#[inline(always)]
fn bytes_ge_mask_chunks(chunks: &[[u8; 8]], threshold: u8, out: &mut [u8]) {
    const LANE_ONES: u64 = 0x0101_0101_0101_0101;

    let low_threshold = u64::from(threshold & 0x7F) * LANE_ONES;
    if threshold < 128 {
        for (chunk, out_byte) in chunks.iter().zip(out.iter_mut()) {
            *out_byte = bytes_ge_mask_8::<false>(*chunk, low_threshold);
        }
    } else {
        for (chunk, out_byte) in chunks.iter().zip(out.iter_mut()) {
            *out_byte = bytes_ge_mask_8::<true>(*chunk, low_threshold);
        }
    }
}

/// Packs 64 comparisons `values[i] >= threshold` into an LSB-first `u64` mask.
///
/// Always inlined: called per 64 levels in the nested-level loops, which LLVM otherwise
/// leaves calling it.
#[inline(always)]
pub(crate) fn bytes_ge_mask_64(values: &[u8; 64], threshold: u8) -> u64 {
    let mut mask_bytes = [0_u8; 8];
    let (chunks, _) = values.as_chunks::<8>();
    bytes_ge_mask_chunks(chunks, threshold, &mut mask_bytes);
    u64::from_le_bytes(mask_bytes)
}

/// Packs `values.len()` (`<= 64`) comparisons `values[i] >= threshold` into the low bits
/// of an LSB-first `u64` mask (bits at and above `values.len()` are zero).
#[inline]
pub(crate) fn bytes_ge_mask_tail(values: &[u8], threshold: u8) -> u64 {
    debug_assert!(values.len() <= 64);
    let (chunks, remainder) = values.as_chunks::<8>();
    let mut mask_bytes = [0_u8; 8];
    if !chunks.is_empty() {
        bytes_ge_mask_chunks(chunks, threshold, &mut mask_bytes);
    }
    if !remainder.is_empty() {
        let mut last = 0_u8;
        for (bit, &value) in remainder.iter().enumerate() {
            last |= u8::from(value >= threshold) << bit;
        }
        mask_bytes[chunks.len()] = last;
    }
    u64::from_le_bytes(mask_bytes)
}
