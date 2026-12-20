//! IEEE 754 binary16 (`FLOAT16`) bit-level operations and ordering.
//!
//! Provides IEEE 754 `totalOrder` (matching `f32::total_cmp` / `f64::total_cmp`) and
//! IEEE 754 / SQL partial ordering (`-0.0 == +0.0`, `NaN` unordered) directly over the
//! raw 16-bit representation.

use std::cmp::Ordering;

/// IEEE 754 binary16 bit pattern with IEEE 754 / SQL partial ordering (`-0.0 == +0.0`,
/// `NaN` unordered).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Float16(u16);

impl Float16 {
    /// Wraps a raw IEEE 754 binary16 bit pattern.
    #[inline]
    #[must_use]
    pub(crate) const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    /// Returns the raw IEEE 754 binary16 bit pattern.
    #[inline]
    #[must_use]
    pub(crate) const fn to_bits(self) -> u16 {
        self.0
    }

    /// Decodes an IEEE 754 binary16 value from its little-endian 2-byte representation.
    #[inline]
    #[must_use]
    pub(crate) const fn from_le_bytes(bytes: [u8; 2]) -> Self {
        Self::from_bits(u16::from_le_bytes(bytes))
    }

    /// Returns `true` if this value is `NaN`.
    #[inline]
    #[must_use]
    pub(crate) const fn is_nan(self) -> bool {
        (self.0 & 0x7C00) == 0x7C00 && (self.0 & 0x03FF) != 0
    }

    /// Returns `true` if this value is `+0.0` or `-0.0`.
    #[inline]
    #[must_use]
    pub(crate) const fn is_zero(self) -> bool {
        self.0.trailing_zeros() >= 15
    }

    /// Returns `true` if the sign bit is set (including `-0.0` and `-NaN`).
    #[inline]
    #[must_use]
    pub(crate) const fn is_sign_negative(self) -> bool {
        (self.0 & 0x8000) != 0
    }

    /// Normalizes `-0.0` to `+0.0` so [`Self::total_cmp`] agrees with IEEE 754 / SQL
    /// equality on non-`NaN` values.
    #[inline]
    #[must_use]
    pub(crate) const fn normalize_zero(self) -> Self {
        if self.is_zero() { Self(0) } else { self }
    }

    /// Maps the bit pattern to a signed integer key whose order matches IEEE 754
    /// `totalOrder` (matching `f32::total_cmp` / `f64::total_cmp`).
    #[inline]
    #[must_use]
    const fn total_order_key(self) -> i16 {
        let mut signed = self.0.cast_signed();
        signed ^= ((signed >> 15).cast_unsigned() >> 1).cast_signed();
        signed
    }

    /// Compares two binary16 values under IEEE 754 `totalOrder`.
    #[inline]
    #[must_use]
    pub(crate) fn total_cmp(self, other: Self) -> Ordering {
        self.total_order_key().cmp(&other.total_order_key())
    }
}

impl PartialEq for Float16 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        if self.is_nan() || other.is_nan() {
            return false;
        }
        (self.is_zero() && other.is_zero()) || self.0 == other.0
    }
}

impl PartialOrd for Float16 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        if self.is_nan() || other.is_nan() {
            return None;
        }
        if self.is_zero() && other.is_zero() {
            return Some(Ordering::Equal);
        }
        Some(self.total_order_key().cmp(&other.total_order_key()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordering_matches_ieee754() {
        let neg_nan = Float16::from_bits(0xFE00);
        let neg_inf = Float16::from_bits(0xFC00);
        let neg_one = Float16::from_bits(0xBC00);
        let neg_zero = Float16::from_bits(0x8000);
        let pos_zero = Float16::from_bits(0x0000);
        let pos_one = Float16::from_bits(0x3C00);
        let pos_inf = Float16::from_bits(0x7C00);
        let pos_nan = Float16::from_bits(0x7E00);

        let total = [
            neg_nan, neg_inf, neg_one, neg_zero, pos_zero, pos_one, pos_inf, pos_nan,
        ];
        for (i, &a) in total.iter().enumerate() {
            for (j, &b) in total.iter().enumerate() {
                assert_eq!(a.total_cmp(b), i.cmp(&j));
            }
        }

        assert_eq!(neg_zero, pos_zero);
        assert_ne!(neg_nan, neg_nan);
        assert_ne!(pos_nan, pos_nan);
        assert_ne!(neg_nan, pos_nan);
        assert_eq!(neg_zero.partial_cmp(&pos_zero), Some(Ordering::Equal));
        assert_eq!(neg_one.partial_cmp(&pos_zero), Some(Ordering::Less));
        assert_eq!(pos_one.partial_cmp(&neg_zero), Some(Ordering::Greater));
        assert_eq!(neg_nan.partial_cmp(&pos_zero), None);
        assert_eq!(pos_zero.partial_cmp(&pos_nan), None);
        assert_eq!(neg_nan.partial_cmp(&pos_nan), None);
    }

    #[test]
    fn classification_and_normalization() {
        let neg_zero = Float16::from_le_bytes(0x8000_u16.to_le_bytes());
        let pos_zero = Float16::from_le_bytes(0x0000_u16.to_le_bytes());
        let neg_nan = Float16::from_bits(0xFE00);
        let pos_inf = Float16::from_bits(0x7C00);

        assert!(neg_zero.is_zero());
        assert!(pos_zero.is_zero());
        assert!(neg_zero.is_sign_negative());
        assert!(!pos_zero.is_sign_negative());
        assert_eq!(
            neg_zero.normalize_zero().total_cmp(pos_zero),
            Ordering::Equal
        );

        assert!(neg_nan.is_nan());
        assert!(neg_nan.is_sign_negative());
        assert!(!pos_inf.is_nan());
        assert!(!pos_inf.is_zero());
    }
}
