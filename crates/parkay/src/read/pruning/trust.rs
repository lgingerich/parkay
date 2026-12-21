//! Centralized Parquet statistics trust rules and value orderings.
//!
//! Silent row drops are worse than errors: every trust check fails closed to
//! [`PruneResult::MayMatch`](super::PruneResult::MayMatch) whenever column order,
//! writer version, bound width, or NaN/null state cannot guarantee soundness.

use crate::order::{ValueOrder, resolve_deprecated_order, resolve_modern_order};
use crate::types::{ColumnOrder, LogicalType, PhysicalType};

/// Returns `true` when Parquet row-group `min`/`max` statistics bounds are sound to use
/// for value ordering and exact min/max summaries under Parquet's fail-closed trust rules.
///
/// Rejects deprecated bounds from buggy `parquet-mr < 1.8.0` writers, unsigned/float/string
/// deprecated bounds, unrecognized or missing modern `ColumnOrder`s, and floating-point
/// bounds (under both `TYPE_DEFINED_ORDER` and `IEEE_754_TOTAL_ORDER`, since writers
/// including `parquet-rs` exclude NaNs from `min_value`/`max_value` per PARQUET-2249
/// whenever non-NaN values exist) unless `nan_count == Some(0)`.
#[must_use]
pub fn can_trust_statistics_bounds(
    physical_type: PhysicalType,
    logical_type: Option<LogicalType>,
    type_length: Option<u32>,
    column_order: Option<ColumnOrder>,
    created_by: Option<&str>,
    bounds_are_deprecated: bool,
    nan_count: Option<u64>,
) -> bool {
    if bounds_are_deprecated {
        if is_buggy_deprecated_writer(created_by) {
            return false;
        }
        return resolve_deprecated_order(physical_type, logical_type).is_some();
    }

    let Some(order) = resolve_modern_order(physical_type, logical_type, type_length, column_order)
    else {
        return false;
    };

    match order {
        ValueOrder::Float { .. } | ValueOrder::Double { .. } | ValueOrder::Float16 { .. } => {
            nan_count == Some(0)
        }
        _ => true,
    }
}

/// Returns `true` if `created_by` identifies a known writer with buggy deprecated
/// `min`/`max` statistics (specifically `parquet-mr` older than `1.8.0`, or `parquet-mr`
/// without a parseable semantic version).
pub(super) fn is_buggy_deprecated_writer(created_by: Option<&str>) -> bool {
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

        // Untrusted under deprecated min/max (including FLOAT/DOUBLE per PARQUET-1246).
        assert_eq!(resolve_deprecated_order(PhysicalType::Float, None), None);
        assert_eq!(resolve_deprecated_order(PhysicalType::Double, None), None);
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
    fn variant_logical_type_has_undefined_order() {
        for spec_version in [None, Some(1)] {
            let variant = Some(LogicalType::Variant {
                specification_version: spec_version,
            });
            for phys in [
                PhysicalType::Boolean,
                PhysicalType::Int32,
                PhysicalType::Int64,
                PhysicalType::Int96,
                PhysicalType::Float,
                PhysicalType::Double,
                PhysicalType::ByteArray,
                PhysicalType::FixedLenByteArray,
            ] {
                assert_eq!(
                    resolve_modern_order(phys, variant, Some(4), Some(ColumnOrder::TypeDefined)),
                    None,
                    "Variant on {phys:?} must not resolve to a trusted order"
                );
                assert_eq!(resolve_deprecated_order(phys, variant), None);
            }
        }
    }

    #[test]
    fn float_bounds_require_zero_nan_count_under_both_column_orders() {
        let cases = [
            (PhysicalType::Float, None, None),
            (PhysicalType::Double, None, None),
            (
                PhysicalType::FixedLenByteArray,
                Some(LogicalType::Float16),
                Some(2),
            ),
        ];
        for (phys, logical, type_length) in cases {
            for order in [ColumnOrder::TypeDefined, ColumnOrder::Ieee754Total] {
                assert!(can_trust_statistics_bounds(
                    phys,
                    logical,
                    type_length,
                    Some(order),
                    None,
                    false,
                    Some(0),
                ));
                assert!(!can_trust_statistics_bounds(
                    phys,
                    logical,
                    type_length,
                    Some(order),
                    None,
                    false,
                    Some(1),
                ));
                assert!(!can_trust_statistics_bounds(
                    phys,
                    logical,
                    type_length,
                    Some(order),
                    None,
                    false,
                    None,
                ));
            }
        }
    }
}
