//! Pure leaf physical-format ↔ Arrow-layout value conversions (`INT96` timestamps and
//! big-endian two's-complement decimals), shared by the reader and writer.
//!
//! Pure Layer 2 module with zero allocations and no reader or writer state.

/// Bytes of an `INT96` value: 8 of nanoseconds within the day, then 4 of Julian day.
pub(crate) const INT96_SIZE: usize = 12;

/// The Julian day number of 1970-01-01, the Unix epoch.
pub(crate) const JULIAN_DAY_OF_UNIX_EPOCH: i64 = 2_440_588;

/// Nanoseconds in a day.
pub(crate) const NANOSECONDS_PER_DAY: i64 = 86_400 * 1_000_000_000;

/// Bytes of a decimal converted to Arrow's `Decimal128`.
pub(crate) const DECIMAL128_SIZE: usize = 16;

/// Bytes of a decimal converted to Arrow's `Decimal256`.
pub(crate) const DECIMAL256_SIZE: usize = 32;

/// The nanoseconds since the Unix epoch of one `INT96` timestamp, wrapping.
#[inline]
pub(crate) fn int96_nanoseconds(value: &[u8; INT96_SIZE]) -> i64 {
    let (nanoseconds_of_day, julian_day) = value.split_at(8);
    let nanoseconds_of_day: [u8; 8] = std::array::from_fn(|index| nanoseconds_of_day[index]);
    let julian_day: [u8; 4] = std::array::from_fn(|index| julian_day[index]);
    // Both halves are read as signed, as arrow-rs reads them, so a day number past
    // `i32::MAX` is a date before the epoch rather than after it. The subtraction cannot
    // overflow: both operands are within 32 bits.
    let days_since_epoch = i64::from(i32::from_le_bytes(julian_day)) - JULIAN_DAY_OF_UNIX_EPOCH;
    days_since_epoch
        .wrapping_mul(NANOSECONDS_PER_DAY)
        .wrapping_add(i64::from_le_bytes(nanoseconds_of_day))
}

/// Copies a short big-endian decimal slice (`1..=SIZE` bytes) into the leading bytes of a
/// `SIZE`-byte stack word.
///
/// Kept out of line: it runs for the last few values of an input only, and its copy of a
/// run-time length would otherwise be inlined into every loop.
#[cold]
#[inline(never)]
pub(crate) fn decimal_tail_word<const SIZE: usize>(value: &[u8]) -> [u8; SIZE] {
    let mut word = [0; SIZE];
    word[..value.len()].copy_from_slice(value);
    word
}

/// Packs `(out_lo, out_hi)` into a 16-byte little-endian `Decimal128`.
#[inline(always)]
pub(crate) fn pack_decimal128(out_lo: u64, out_hi: i64) -> [u8; 16] {
    let mut out = [0_u8; 16];
    out[..8].copy_from_slice(&out_lo.to_le_bytes());
    out[8..].copy_from_slice(&out_hi.to_le_bytes());
    out
}

/// Fixed-width `Decimal128` conversion for `value_size <= 8`, with `shift = (8 - value_size) * 8`.
#[inline(always)]
pub(crate) fn decimal128_small_from_word(word: &[u8; DECIMAL128_SIZE], shift: u32) -> [u8; 16] {
    let hi = i64::from_be_bytes([
        word[0], word[1], word[2], word[3], word[4], word[5], word[6], word[7],
    ]);
    let out_lo = (hi >> shift).cast_unsigned();
    let out_hi = hi >> 63;
    pack_decimal128(out_lo, out_hi)
}

/// Fixed-width `Decimal128` conversion for `9..=16`, with `shift = (16 - value_size) * 8`.
#[inline(always)]
pub(crate) fn decimal128_large_from_word(word: &[u8; DECIMAL128_SIZE], shift: u32) -> [u8; 16] {
    let hi = i64::from_be_bytes([
        word[0], word[1], word[2], word[3], word[4], word[5], word[6], word[7],
    ]);
    let lo = u64::from_be_bytes([
        word[8], word[9], word[10], word[11], word[12], word[13], word[14], word[15],
    ]);
    let out_hi = hi >> shift;
    let out_lo = (lo >> shift) | ((hi.cast_unsigned() << 1) << (63 - shift));
    pack_decimal128(out_lo, out_hi)
}

/// The 16-byte little-endian integer whose big-endian two's complement is the first
/// `value_size` (`1..=16`) bytes of `word`.
#[inline(always)]
pub(crate) fn decimal128_from_word(word: &[u8; DECIMAL128_SIZE], value_size: usize) -> [u8; 16] {
    debug_assert!((1..=DECIMAL128_SIZE).contains(&value_size));
    // The value is the word's high bytes: shifting the rest out, arithmetically,
    // extends its sign over them. Written branchlessly over two 64-bit halves so the
    // variable-width byte-array loop keeps a single `ldp` load and `csel` without a
    // mispredicted split on `value_size <= 8`.
    let hi = i64::from_be_bytes([
        word[0], word[1], word[2], word[3], word[4], word[5], word[6], word[7],
    ]);
    let lo = u64::from_be_bytes([
        word[8], word[9], word[10], word[11], word[12], word[13], word[14], word[15],
    ]);
    let shift = u32::from(16_u8.wrapping_sub(value_size.to_le_bytes()[0])) << 3;
    let hi_shifted = hi.wrapping_shr(shift);
    let lo_shifted = lo.wrapping_shr(shift) | (hi.cast_unsigned() << 1).wrapping_shl(!shift);
    let sign = hi >> 63;
    let small = value_size <= 8;
    let out_lo = std::hint::select_unpredictable(small, hi_shifted.cast_unsigned(), lo_shifted);
    let out_hi = std::hint::select_unpredictable(small, sign, hi_shifted);
    pack_decimal128(out_lo, out_hi)
}

/// Packs four little-endian 64-bit limbs into a 32-byte `Decimal256`, letting LLVM emit
/// two paired 64-bit stores instead of scalar byte-by-byte lane inserts.
#[inline(always)]
pub(crate) fn pack_decimal256_limbs(l0: u64, l1: u64, l2: u64, l3: u64) -> [u8; 32] {
    let mut out = [0_u8; 32];
    out[0..8].copy_from_slice(&l0.to_le_bytes());
    out[8..16].copy_from_slice(&l1.to_le_bytes());
    out[16..24].copy_from_slice(&l2.to_le_bytes());
    out[24..32].copy_from_slice(&l3.to_le_bytes());
    out
}

/// Packs `(low, high)` into a 32-byte little-endian `Decimal256`.
#[inline(always)]
pub(crate) fn pack_decimal256(low: u128, high: i128) -> [u8; 32] {
    let mut out = [0_u8; 32];
    out[..16].copy_from_slice(&low.to_le_bytes());
    out[16..].copy_from_slice(&high.to_le_bytes());
    out
}

/// Fixed-width `Decimal256` conversion for `value_size <= 16`, with
/// `shift = (16 - value_size) * 8`.
#[inline(always)]
pub(crate) fn decimal256_small_from_word(word: &[u8; DECIMAL256_SIZE], shift: u32) -> [u8; 32] {
    let mut hi_bytes = [0_u8; 16];
    hi_bytes.copy_from_slice(&word[..16]);
    let high = i128::from_be_bytes(hi_bytes);
    pack_decimal256((high >> shift).cast_unsigned(), high >> 127)
}

/// Fixed-width `Decimal256` conversion for `17..=32`, with
/// `shift = (32 - value_size) * 8`.
#[inline(always)]
pub(crate) fn decimal256_large_from_word(word: &[u8; DECIMAL256_SIZE], shift: u32) -> [u8; 32] {
    let mut hi_bytes = [0_u8; 16];
    let mut lo_bytes = [0_u8; 16];
    hi_bytes.copy_from_slice(&word[..16]);
    lo_bytes.copy_from_slice(&word[16..]);
    let high = i128::from_be_bytes(hi_bytes);
    let low = u128::from_be_bytes(lo_bytes);
    let carried = (high.cast_unsigned() << 1) << (127 - shift);
    pack_decimal256((low >> shift) | carried, high >> shift)
}

/// The 32-byte little-endian integer whose big-endian two's complement is the first
/// `value_size` (`1..=32`) bytes of `word`: [`decimal128_from_word`] over two 128-bit
/// halves.
#[inline(always)]
pub(crate) fn decimal256_from_word(word: &[u8; DECIMAL256_SIZE], value_size: usize) -> [u8; 32] {
    debug_assert!((1..=DECIMAL256_SIZE).contains(&value_size));
    if value_size <= 16 {
        decimal256_small_from_word(word, ((16 - value_size) * 8) as u32)
    } else {
        decimal256_large_from_word(word, ((DECIMAL256_SIZE - value_size) * 8) as u32)
    }
}

/// Encodes a signed `i128` as two's-complement big-endian into `dst` (`1..=32` bytes),
/// returning `false` if any truncated high bytes are not pure sign extension of the
/// remaining value.
#[inline]
pub(crate) fn i128_to_be_fixed_bytes(value: i128, dst: &mut [u8]) -> bool {
    let target = dst.len();
    debug_assert!((1..=32).contains(&target));
    let be = value.to_be_bytes();
    let sign_byte = if value < 0 { 0xFF_u8 } else { 0x00_u8 };
    if target >= 16 {
        let pad = target - 16;
        dst[..pad].fill(sign_byte);
        dst[pad..].copy_from_slice(&be);
        return true;
    }
    let drop = 16 - target;
    // Every dropped leading byte must equal `sign_byte`, AND the MSB of the first kept
    // byte must match the sign bit so two's-complement sign extension recovers `value`.
    if be[..drop].iter().any(|&b| b != sign_byte) {
        return false;
    }
    let sign_bit_matches = ((be[drop] & 0x80) != 0) == (value < 0);
    if !sign_bit_matches {
        return false;
    }
    dst.copy_from_slice(&be[drop..]);
    true
}

/// Encodes a signed `i128` as minimal (`1..=16` bytes) two's-complement big-endian into
/// `dst[..len]`, returning `len`.
#[inline]
pub(crate) fn i128_to_be_minimal_bytes(value: i128, dst: &mut [u8; 32]) -> usize {
    let be = value.to_be_bytes();
    let sign_byte = if value < 0 { 0xFF_u8 } else { 0x00_u8 };
    let sign_bit = if value < 0 { 0x80_u8 } else { 0x00_u8 };
    let mut start = 0_usize;
    while start + 1 < 16 && be[start] == sign_byte && (be[start + 1] & 0x80) == sign_bit {
        start += 1;
    }
    let len = 16 - start;
    dst[..len].copy_from_slice(&be[start..]);
    len
}

/// Encodes a 32-byte little-endian signed `Decimal256` into `dst` (`1..=32` bytes) as
/// big-endian two's complement, returning `false` if dropped high bytes are not pure sign
/// extension.
#[inline]
pub(crate) fn i256_to_be_fixed_bytes(le_bytes: &[u8; 32], dst: &mut [u8]) -> bool {
    let target = dst.len();
    debug_assert!((1..=32).contains(&target));
    let is_neg = (le_bytes[31] & 0x80) != 0;
    let sign_byte = if is_neg { 0xFF_u8 } else { 0x00_u8 };
    // High bytes in little-endian sit at `le_bytes[target..32]`.
    if le_bytes[target..].iter().any(|&b| b != sign_byte) {
        return false;
    }
    if ((le_bytes[target - 1] & 0x80) != 0) != is_neg {
        return false;
    }
    for (i, slot) in dst.iter_mut().enumerate() {
        *slot = le_bytes[target - 1 - i];
    }
    true
}

/// Encodes a 32-byte little-endian signed `Decimal256` as minimal (`1..=32` bytes)
/// big-endian two's complement into `dst[..len]`, returning `len`.
#[inline]
pub(crate) fn i256_to_be_minimal_bytes(le_bytes: &[u8; 32], dst: &mut [u8; 32]) -> usize {
    let is_neg = (le_bytes[31] & 0x80) != 0;
    let sign_byte = if is_neg { 0xFF_u8 } else { 0x00_u8 };
    let sign_bit = if is_neg { 0x80_u8 } else { 0x00_u8 };
    let mut len = 32_usize;
    while len > 1 && le_bytes[len - 1] == sign_byte && (le_bytes[len - 2] & 0x80) == sign_bit {
        len -= 1;
    }
    for (i, slot) in dst[..len].iter_mut().enumerate() {
        *slot = le_bytes[len - 1 - i];
    }
    len
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimal128_and_decimal256_be_roundtrip_with_reader_converters() {
        let cases: &[i128] = &[
            0,
            1,
            -1,
            127,
            -128,
            128,
            -129,
            32_767,
            -32_768,
            i128::from(i64::MAX),
            i128::from(i64::MIN),
            i128::MAX,
            i128::MIN,
        ];
        let mut scratch = [0_u8; 32];
        for &val in cases {
            let min_len = i128_to_be_minimal_bytes(val, &mut scratch);
            assert!((1..=16).contains(&min_len));
            let word = decimal_tail_word::<DECIMAL128_SIZE>(&scratch[..min_len]);
            let decoded = i128::from_le_bytes(decimal128_from_word(&word, min_len));
            assert_eq!(decoded, val, "minimal i128={val}");

            let mut fixed = [0_u8; 16];
            assert!(i128_to_be_fixed_bytes(val, &mut fixed));
            let decoded_fixed = i128::from_le_bytes(decimal128_from_word(&fixed, 16));
            assert_eq!(decoded_fixed, val, "fixed16 i128={val}");

            // Promote to 256-bit LE and verify i256 fixed & minimal round-trips.
            let mut le256 = [if val < 0 { 0xFF } else { 0x00 }; 32];
            le256[..16].copy_from_slice(&val.to_le_bytes());
            let min256 = i256_to_be_minimal_bytes(&le256, &mut scratch);
            let word256 = decimal_tail_word::<DECIMAL256_SIZE>(&scratch[..min256]);
            assert_eq!(decimal256_from_word(&word256, min256), le256);
        }
        // Overflow detection: 128 does not fit in 1 signed byte (-128..=127).
        let mut one_byte = [0_u8; 1];
        assert!(!i128_to_be_fixed_bytes(128, &mut one_byte));
        assert!(!i128_to_be_fixed_bytes(-129, &mut one_byte));
        assert!(i128_to_be_fixed_bytes(127, &mut one_byte));
        assert!(i128_to_be_fixed_bytes(-128, &mut one_byte));
    }
}
