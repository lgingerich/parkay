//! Centralized Parquet statistics trust rules and value orderings.
//!
//! Silent row drops are worse than errors: every trust check fails closed to
//! [`PruneResult::MayMatch`](super::PruneResult::MayMatch) whenever column order,
//! writer version, bound width, or NaN/null state cannot guarantee soundness.

use std::cmp::Ordering;

use crate::metadata::Node;
use crate::types::{ColumnOrder, LogicalType, PhysicalType};

/// Trusted comparison order for a column's encoded min/max statistics bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ValueOrder {
    Boolean,
    SignedInt32,
    UnsignedInt32,
    SignedInt64,
    UnsignedInt64,
    Float { ieee_total: bool },
    Double { ieee_total: bool },
    Float16 { ieee_total: bool },
    UnsignedBytes,
    SignedDecimalBytes,
    Int96Timestamp,
}

/// Precomputed statistics trust policy and ordering for one leaf column.
///
/// Construct once per column from its schema [`Node`], file [`ColumnOrder`], and
/// `created_by` string, then reuse across every row group, page index, and Bloom filter
/// for that column.
#[derive(Debug, Clone, Copy)]
pub struct ColumnPruner {
    physical_type: Option<PhysicalType>,
    type_length: Option<u32>,
    flags: u8,
    modern_order: Option<ValueOrder>,
    deprecated_order: Option<ValueOrder>,
}

impl ColumnPruner {
    const FLAG_REPEATED: u8 = 1 << 0;
    const FLAG_NON_NULLABLE: u8 = 1 << 1;
    const FLAG_FLOAT16: u8 = 1 << 2;
    const FLAG_BYTE_ARRAY_DECIMAL: u8 = 1 << 3;

    /// Builds a pruner for `node` using the file's `column_order` for that leaf column
    /// and the file's `created_by` writer string.
    #[must_use]
    pub fn new(
        node: Node<'_>,
        column_order: Option<ColumnOrder>,
        created_by: Option<&str>,
    ) -> Self {
        let physical_type = node.physical_type();
        let logical_type = node.logical_type();
        let type_length = node.type_length();
        let mut flags = 0_u8;
        if node.repetition_level_max() > 0 {
            flags |= Self::FLAG_REPEATED;
        }
        if node.definition_level_max() == 0 {
            flags |= Self::FLAG_NON_NULLABLE;
        }
        if physical_type == Some(PhysicalType::FixedLenByteArray)
            && logical_type == Some(LogicalType::Float16)
            && type_length == Some(2)
        {
            flags |= Self::FLAG_FLOAT16;
        }
        if physical_type == Some(PhysicalType::ByteArray)
            && matches!(logical_type, Some(LogicalType::Decimal { .. }))
        {
            flags |= Self::FLAG_BYTE_ARRAY_DECIMAL;
        }

        let modern_order = physical_type
            .and_then(|phys| resolve_modern_order(phys, logical_type, type_length, column_order));
        let deprecated_order = if is_buggy_deprecated_writer(created_by) {
            None
        } else {
            physical_type.and_then(|phys| resolve_deprecated_order(phys, logical_type))
        };

        Self {
            physical_type,
            type_length,
            flags,
            modern_order,
            deprecated_order,
        }
    }

    pub(super) const fn physical_type(&self) -> Option<PhysicalType> {
        self.physical_type
    }

    pub(super) const fn type_length(&self) -> Option<u32> {
        self.type_length
    }

    pub(super) const fn is_repeated(&self) -> bool {
        self.flags & Self::FLAG_REPEATED != 0
    }

    pub(super) const fn is_non_nullable(&self) -> bool {
        self.flags & Self::FLAG_NON_NULLABLE != 0
    }

    pub(super) const fn is_float16(&self) -> bool {
        self.flags & Self::FLAG_FLOAT16 != 0
    }

    pub(super) const fn is_byte_array_decimal(&self) -> bool {
        self.flags & Self::FLAG_BYTE_ARRAY_DECIMAL != 0
    }

    pub(super) const fn modern_order(&self) -> Option<ValueOrder> {
        self.modern_order
    }

    pub(super) const fn deprecated_order(&self) -> Option<ValueOrder> {
        self.deprecated_order
    }
}

/// Resolves the trusted [`ValueOrder`] for modern `min_value`/`max_value` and
/// `ColumnIndex` bounds under `column_order`.
fn resolve_modern_order(
    physical_type: PhysicalType,
    logical_type: Option<LogicalType>,
    type_length: Option<u32>,
    column_order: Option<ColumnOrder>,
) -> Option<ValueOrder> {
    let order = column_order?;
    match order {
        ColumnOrder::Unrecognized => None,
        ColumnOrder::Int96Timestamp => match physical_type {
            PhysicalType::Int96 => Some(ValueOrder::Int96Timestamp),
            _ => None,
        },
        ColumnOrder::Ieee754Total => match physical_type {
            PhysicalType::Float => Some(ValueOrder::Float { ieee_total: true }),
            PhysicalType::Double => Some(ValueOrder::Double { ieee_total: true }),
            PhysicalType::FixedLenByteArray
                if logical_type == Some(LogicalType::Float16) && type_length == Some(2) =>
            {
                Some(ValueOrder::Float16 { ieee_total: true })
            }
            _ => None,
        },
        ColumnOrder::TypeDefined => {
            resolve_type_defined_order(physical_type, logical_type, type_length)
        }
    }
}

/// Resolves `ColumnOrder::TypeDefined` according to `format/parquet.thrift`.
fn resolve_type_defined_order(
    physical_type: PhysicalType,
    logical_type: Option<LogicalType>,
    type_length: Option<u32>,
) -> Option<ValueOrder> {
    // Logical types whose sort order is undefined in the Parquet specification.
    if matches!(
        logical_type,
        Some(
            LogicalType::Interval
                | LogicalType::List
                | LogicalType::Map
                | LogicalType::MapKeyValue
                | LogicalType::Unknown
                | LogicalType::File
                | LogicalType::Unrecognized
        )
    ) {
        return None;
    }

    match physical_type {
        PhysicalType::Boolean => Some(ValueOrder::Boolean),
        PhysicalType::Int32 => {
            if matches!(
                logical_type,
                Some(LogicalType::Integer { signed: false, .. })
            ) {
                Some(ValueOrder::UnsignedInt32)
            } else {
                Some(ValueOrder::SignedInt32)
            }
        }
        PhysicalType::Int64 => {
            if matches!(
                logical_type,
                Some(LogicalType::Integer { signed: false, .. })
            ) {
                Some(ValueOrder::UnsignedInt64)
            } else {
                Some(ValueOrder::SignedInt64)
            }
        }
        // Per parquet.thrift: INT96 under TYPE_ORDER has undefined statistics order.
        PhysicalType::Int96 => None,
        PhysicalType::Float => Some(ValueOrder::Float { ieee_total: false }),
        PhysicalType::Double => Some(ValueOrder::Double { ieee_total: false }),
        PhysicalType::ByteArray => match logical_type {
            Some(LogicalType::Decimal { .. }) => Some(ValueOrder::SignedDecimalBytes),
            None
            | Some(
                LogicalType::String | LogicalType::Enum | LogicalType::Json | LogicalType::Bson,
            ) => Some(ValueOrder::UnsignedBytes),
            _ => None,
        },
        PhysicalType::FixedLenByteArray => match logical_type {
            Some(LogicalType::Float16) if type_length == Some(2) => {
                Some(ValueOrder::Float16 { ieee_total: false })
            }
            Some(LogicalType::Decimal { .. }) => Some(ValueOrder::SignedDecimalBytes),
            None | Some(LogicalType::Uuid) => Some(ValueOrder::UnsignedBytes),
            _ => None,
        },
    }
}

/// Resolves the trusted [`ValueOrder`] for deprecated `Statistics.min` / `Statistics.max`.
///
/// Deprecated bounds were computed with signed comparison only; trust them solely when
/// signed order matches the column's physical and logical type. Never trust deprecated
/// bounds for unsigned integers, `BYTE_ARRAY`, `FIXED_LEN_BYTE_ARRAY`, `DECIMAL`,
/// `FLOAT16`, or `INT96`.
fn resolve_deprecated_order(
    physical_type: PhysicalType,
    logical_type: Option<LogicalType>,
) -> Option<ValueOrder> {
    match physical_type {
        PhysicalType::Boolean if logical_type.is_none() => Some(ValueOrder::Boolean),
        PhysicalType::Int32
            if matches!(
                logical_type,
                None | Some(
                    LogicalType::Date
                        | LogicalType::Time { .. }
                        | LogicalType::Integer { signed: true, .. }
                )
            ) =>
        {
            Some(ValueOrder::SignedInt32)
        }
        PhysicalType::Int64
            if matches!(
                logical_type,
                None | Some(
                    LogicalType::Time { .. }
                        | LogicalType::Timestamp { .. }
                        | LogicalType::Integer { signed: true, .. }
                )
            ) =>
        {
            Some(ValueOrder::SignedInt64)
        }
        PhysicalType::Float if logical_type.is_none() => {
            Some(ValueOrder::Float { ieee_total: false })
        }
        PhysicalType::Double if logical_type.is_none() => {
            Some(ValueOrder::Double { ieee_total: false })
        }
        _ => None,
    }
}

/// Returns `true` if `created_by` identifies a known writer with buggy deprecated
/// `min`/`max` statistics (specifically `parquet-mr` older than `1.8.0`, or `parquet-mr`
/// without a parseable semantic version).
fn is_buggy_deprecated_writer(created_by: Option<&str>) -> bool {
    let Some(created_by) = created_by else {
        return false;
    };
    let trimmed = created_by.trim();
    let Some(rest) = trimmed.strip_prefix("parquet-mr") else {
        return false;
    };
    // Require exact application name boundary (whitespace, `(`, or end of string).
    if let Some(first) = rest.as_bytes().first()
        && !first.is_ascii_whitespace()
        && *first != b'('
    {
        return false;
    }

    let Some((major, minor, patch, has_prerelease)) = parse_parquet_mr_version(rest) else {
        // `parquet-mr` with no parseable version (e.g. `parquet-mr (build ...)`):
        // fail closed and ignore deprecated min/max bounds.
        return true;
    };

    (major, minor, patch) < (1, 8, 0) || ((major, minor, patch) == (1, 8, 0) && has_prerelease)
}

/// Parses `version <major>.<minor>.<patch>[<prerelease>]` from the tail after
/// `"parquet-mr"`.
fn parse_parquet_mr_version(after_app: &str) -> Option<(u32, u32, u32, bool)> {
    let rest = after_app.trim_start();
    let after_keyword = rest.strip_prefix("version")?;
    if !after_keyword
        .as_bytes()
        .first()
        .is_some_and(u8::is_ascii_whitespace)
    {
        return None;
    }
    let version_token = after_keyword.split_whitespace().next()?;
    let bytes = version_token.as_bytes();
    let (major, pos) = parse_u32_prefix(bytes, 0)?;
    if bytes.get(pos) != Some(&b'.') {
        return None;
    }
    let (minor, pos) = parse_u32_prefix(bytes, pos + 1)?;
    if bytes.get(pos) != Some(&b'.') {
        return None;
    }
    let (patch, pos) = parse_u32_prefix(bytes, pos + 1)?;
    let has_prerelease = pos < bytes.len();
    Some((major, minor, patch, has_prerelease))
}

fn parse_u32_prefix(bytes: &[u8], start: usize) -> Option<(u32, usize)> {
    let mut pos = start;
    let mut value = 0_u32;
    while pos < bytes.len() && bytes[pos].is_ascii_digit() {
        value = value
            .checked_mul(10)?
            .checked_add(u32::from(bytes[pos] - b'0'))?;
        pos += 1;
    }
    if pos == start {
        return None;
    }
    Some((value, pos))
}

// ---------------------------------------------------------------------------------------
// Physical value decoding & comparison helpers.

/// Decodes a 1-byte PLAIN `BOOLEAN` statistic (`0` = false, `1` = true).
#[inline]
pub(super) fn decode_bool_bound(bytes: &[u8]) -> Option<bool> {
    match bytes {
        [0] => Some(false),
        [1] => Some(true),
        _ => None,
    }
}

/// Decodes a 4-byte little-endian `INT32` statistic.
#[inline]
pub(super) fn decode_i32_bound(bytes: &[u8]) -> Option<i32> {
    let raw: [u8; 4] = bytes.try_into().ok()?;
    Some(i32::from_le_bytes(raw))
}

/// Decodes an 8-byte little-endian `INT64` statistic.
#[inline]
pub(super) fn decode_i64_bound(bytes: &[u8]) -> Option<i64> {
    let raw: [u8; 8] = bytes.try_into().ok()?;
    Some(i64::from_le_bytes(raw))
}

/// Decodes a 4-byte little-endian `FLOAT` statistic.
#[inline]
pub(super) fn decode_f32_bound(bytes: &[u8]) -> Option<f32> {
    let raw: [u8; 4] = bytes.try_into().ok()?;
    Some(f32::from_le_bytes(raw))
}

/// Decodes an 8-byte little-endian `DOUBLE` statistic.
#[inline]
pub(super) fn decode_f64_bound(bytes: &[u8]) -> Option<f64> {
    let raw: [u8; 8] = bytes.try_into().ok()?;
    Some(f64::from_le_bytes(raw))
}

/// Decodes a 2-byte little-endian IEEE 754 `FLOAT16` statistic as raw `u16` bits.
#[inline]
pub(super) fn decode_f16_bound(bytes: &[u8]) -> Option<u16> {
    let raw: [u8; 2] = bytes.try_into().ok()?;
    Some(u16::from_le_bytes(raw))
}

/// Decodes a 12-byte `INT96` statistic.
#[inline]
pub(super) fn decode_int96_bound(bytes: &[u8]) -> Option<[u8; 12]> {
    bytes.try_into().ok()
}

/// Returns `true` if IEEE 754 binary16 `bits` is NaN.
#[inline]
pub(super) const fn f16_is_nan(bits: u16) -> bool {
    (bits & 0x7C00) == 0x7C00 && (bits & 0x03FF) != 0
}

/// Returns `true` if IEEE 754 binary16 `bits` is `+0.0` or `-0.0`.
#[inline]
pub(super) const fn f16_is_zero(bits: u16) -> bool {
    bits.trailing_zeros() >= 15
}

/// Maps IEEE 754 binary16 `bits` to a signed integer key whose order matches IEEE 754
/// `totalOrder` (matching `f32::total_cmp` / `f64::total_cmp`).
#[inline]
const fn f16_total_order_key(bits: u16) -> i16 {
    let mut signed = bits.cast_signed();
    signed ^= ((signed >> 15).cast_unsigned() >> 1).cast_signed();
    signed
}

/// Compares two IEEE 754 binary16 bit patterns under IEEE 754 `totalOrder`.
#[inline]
pub(super) fn f16_total_cmp(a: u16, b: u16) -> Ordering {
    f16_total_order_key(a).cmp(&f16_total_order_key(b))
}

/// Compares two IEEE 754 binary16 bit patterns under IEEE 754 / SQL partial order
/// (`-0.0 == +0.0`, `NaN` is unordered).
#[inline]
pub(super) fn f16_partial_cmp(a: u16, b: u16) -> Option<Ordering> {
    if f16_is_nan(a) || f16_is_nan(b) {
        return None;
    }
    if f16_is_zero(a) && f16_is_zero(b) {
        return Some(Ordering::Equal);
    }
    Some(f16_total_cmp(a, b))
}

/// Compares two `INT96` timestamps in chronological order: signed 32-bit LE Julian day
/// at bytes `8..12`, then signed 64-bit LE nanoseconds-in-day at bytes `0..8`.
#[inline]
pub(super) fn cmp_int96_timestamp(a: &[u8; 12], b: &[u8; 12]) -> Ordering {
    let a_days = i32::from_le_bytes([a[8], a[9], a[10], a[11]]);
    let b_days = i32::from_le_bytes([b[8], b[9], b[10], b[11]]);
    a_days.cmp(&b_days).then_with(|| {
        let a_nanos = i64::from_le_bytes([a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]]);
        let b_nanos = i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        a_nanos.cmp(&b_nanos)
    })
}

/// Compares two non-empty big-endian two's-complement signed `DECIMAL` byte slices of
/// possibly different lengths, with zero allocations.
///
/// Returns `None` if either slice is empty.
#[inline]
pub(super) fn cmp_signed_be_decimal(a: &[u8], b: &[u8]) -> Option<Ordering> {
    let &a_first = a.first()?;
    let &b_first = b.first()?;
    let a_neg = (a_first & 0x80) != 0;
    let b_neg = (b_first & 0x80) != 0;
    if a_neg != b_neg {
        return Some(if a_neg {
            Ordering::Less
        } else {
            Ordering::Greater
        });
    }

    let pad = if a_neg { 0xFF_u8 } else { 0x00_u8 };
    let max_len = a.len().max(b.len());
    let a_pad = max_len - a.len();
    let b_pad = max_len - b.len();

    for i in 0..max_len {
        let a_byte = if i < a_pad { pad } else { a[i - a_pad] };
        let b_byte = if i < b_pad { pad } else { b[i - b_pad] };
        if a_byte != b_byte {
            return Some(a_byte.cmp(&b_byte));
        }
    }
    Some(Ordering::Equal)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buggy_deprecated_writer_detection() {
        // Known buggy parquet-mr versions (< 1.8.0, 1.8.0 prerelease, missing version).
        assert!(is_buggy_deprecated_writer(Some(
            "parquet-mr version 1.6.0 (build 6aa21f8776626b5fa6b18059cfebe7549f2e00cb)"
        )));
        assert!(is_buggy_deprecated_writer(Some(
            "parquet-mr version 1.7.0-SNAPSHOT"
        )));
        assert!(is_buggy_deprecated_writer(Some(
            "parquet-mr version 1.8.0-SNAPSHOT (build abc)"
        )));
        assert!(is_buggy_deprecated_writer(Some("parquet-mr (build abc)")));
        assert!(is_buggy_deprecated_writer(Some("parquet-mr")));
        assert!(is_buggy_deprecated_writer(Some(
            "parquet-mr version invalid"
        )));

        // Non-buggy writers (>= 1.8.0 or other implementations).
        assert!(!is_buggy_deprecated_writer(None));
        assert!(!is_buggy_deprecated_writer(Some(
            "parquet-mr version 1.8.0 (build 0fda28af84b9746396014ad6a415b90592a98b3b)"
        )));
        assert!(!is_buggy_deprecated_writer(Some(
            "parquet-mr version 1.8.1 (build abc)"
        )));
        assert!(!is_buggy_deprecated_writer(Some(
            "parquet-mr version 1.18.0-SNAPSHOT (build abc)"
        )));
        assert!(!is_buggy_deprecated_writer(Some(
            "parquet-rs version 55.1.0"
        )));
        assert!(!is_buggy_deprecated_writer(Some(
            "parquet-cpp-arrow version 15.0.0"
        )));
        assert!(!is_buggy_deprecated_writer(Some(
            "parquet-mr-impala version 1.5.0"
        )));
    }

    #[test]
    fn deprecated_order_trust_matrix() {
        // Trusted signed types.
        assert_eq!(
            resolve_deprecated_order(PhysicalType::Boolean, None),
            Some(ValueOrder::Boolean)
        );
        assert_eq!(
            resolve_deprecated_order(PhysicalType::Int32, None),
            Some(ValueOrder::SignedInt32)
        );
        assert_eq!(
            resolve_deprecated_order(
                PhysicalType::Int32,
                Some(LogicalType::Integer {
                    bit_width: 16,
                    signed: true
                })
            ),
            Some(ValueOrder::SignedInt32)
        );
        assert_eq!(
            resolve_deprecated_order(PhysicalType::Int32, Some(LogicalType::Date)),
            Some(ValueOrder::SignedInt32)
        );
        assert_eq!(
            resolve_deprecated_order(PhysicalType::Int64, None),
            Some(ValueOrder::SignedInt64)
        );
        assert_eq!(
            resolve_deprecated_order(PhysicalType::Float, None),
            Some(ValueOrder::Float { ieee_total: false })
        );
        assert_eq!(
            resolve_deprecated_order(PhysicalType::Double, None),
            Some(ValueOrder::Double { ieee_total: false })
        );

        // Untrusted under deprecated min/max.
        assert_eq!(
            resolve_deprecated_order(
                PhysicalType::Int32,
                Some(LogicalType::Integer {
                    bit_width: 32,
                    signed: false
                })
            ),
            None
        );
        assert_eq!(
            resolve_deprecated_order(
                PhysicalType::Int64,
                Some(LogicalType::Integer {
                    bit_width: 64,
                    signed: false
                })
            ),
            None
        );
        assert_eq!(
            resolve_deprecated_order(
                PhysicalType::Int32,
                Some(LogicalType::Decimal {
                    scale: 2,
                    precision: 9
                })
            ),
            None
        );
        assert_eq!(
            resolve_deprecated_order(PhysicalType::ByteArray, None),
            None
        );
        assert_eq!(
            resolve_deprecated_order(PhysicalType::ByteArray, Some(LogicalType::String)),
            None
        );
        assert_eq!(
            resolve_deprecated_order(PhysicalType::FixedLenByteArray, None),
            None
        );
        assert_eq!(
            resolve_deprecated_order(PhysicalType::FixedLenByteArray, Some(LogicalType::Float16)),
            None
        );
        assert_eq!(
            resolve_deprecated_order(
                PhysicalType::FixedLenByteArray,
                Some(LogicalType::Decimal {
                    scale: 2,
                    precision: 10
                })
            ),
            None
        );
        assert_eq!(resolve_deprecated_order(PhysicalType::Int96, None), None);
    }

    #[test]
    fn f16_ordering_matches_ieee754() {
        let neg_nan: u16 = 0xFE00;
        let neg_inf: u16 = 0xFC00;
        let neg_one: u16 = 0xBC00;
        let neg_zero: u16 = 0x8000;
        let pos_zero: u16 = 0x0000;
        let pos_one: u16 = 0x3C00;
        let pos_inf: u16 = 0x7C00;
        let pos_nan: u16 = 0x7E00;

        let total = [
            neg_nan, neg_inf, neg_one, neg_zero, pos_zero, pos_one, pos_inf, pos_nan,
        ];
        for i in 0..total.len() {
            for j in 0..total.len() {
                assert_eq!(f16_total_cmp(total[i], total[j]), i.cmp(&j));
            }
        }

        assert_eq!(f16_partial_cmp(neg_zero, pos_zero), Some(Ordering::Equal));
        assert_eq!(f16_partial_cmp(neg_one, pos_zero), Some(Ordering::Less));
        assert_eq!(f16_partial_cmp(pos_one, neg_zero), Some(Ordering::Greater));
        assert_eq!(f16_partial_cmp(neg_nan, pos_zero), None);
        assert_eq!(f16_partial_cmp(pos_zero, pos_nan), None);
        assert_eq!(f16_partial_cmp(neg_nan, pos_nan), None);
    }

    #[test]
    fn signed_be_decimal_comparison_handles_varying_widths() {
        assert_eq!(
            cmp_signed_be_decimal(&[0xFF], &[0xFF, 0xFF]),
            Some(Ordering::Equal)
        );
        assert_eq!(
            cmp_signed_be_decimal(&[0x00, 0x05], &[0x05]),
            Some(Ordering::Equal)
        );
        assert_eq!(
            cmp_signed_be_decimal(&[0xFF], &[0x00]),
            Some(Ordering::Less)
        );
        assert_eq!(
            cmp_signed_be_decimal(&[0x80], &[0xFF, 0x7F]),
            Some(Ordering::Greater) // -128 > -129
        );
        assert_eq!(
            cmp_signed_be_decimal(&[0x00, 0x80], &[0x7F]),
            Some(Ordering::Greater) // +128 > +127
        );
        assert_eq!(cmp_signed_be_decimal(&[], &[0x00]), None);
    }
}
