//! Canonical Parquet value orderings shared by metadata pruning (read) and statistics /
//! `ColumnIndex` accumulation (write).
//!
//! Pure Layer 2 module: depends only on Layer 0 vocabulary (`types`), with no I/O, no
//! allocations, and no reader or writer state.

use std::cmp::Ordering;

use crate::primitives::float16::Float16;
use crate::types::{ColumnOrder, LogicalType, PhysicalType};

/// Trusted comparison order for a column's encoded min/max statistics bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ValueOrder {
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

/// Resolves the trusted [`ValueOrder`] for modern `min_value`/`max_value` and
/// `ColumnIndex` bounds under `column_order`.
pub(crate) const fn resolve_modern_order(
    physical_type: PhysicalType,
    logical_type: Option<LogicalType>,
    type_length: Option<u32>,
    column_order: Option<ColumnOrder>,
) -> Option<ValueOrder> {
    let Some(order) = column_order else {
        return None;
    };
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
                if matches!(logical_type, Some(LogicalType::Float16))
                    && matches!(type_length, Some(2)) =>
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
pub(crate) const fn resolve_type_defined_order(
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
                | LogicalType::Geometry
                | LogicalType::Geography { .. }
                | LogicalType::Variant { .. }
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
            Some(LogicalType::Float16) if matches!(type_length, Some(2)) => {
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
/// bounds for unsigned integers, `FLOAT`, `DOUBLE` (PARQUET-1246 NaN / signed-zero
/// corruption in pre-1.10 `parquet-mr`, pre-1.4 `parquet-cpp`, and unknown writers),
/// `BYTE_ARRAY`, `FIXED_LEN_BYTE_ARRAY`, `DECIMAL`, `FLOAT16`, or `INT96`.
pub(crate) const fn resolve_deprecated_order(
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
        _ => None,
    }
}

/// Compares two `INT96` timestamps in chronological order: signed 32-bit LE Julian day
/// at bytes `8..12`, then signed 64-bit LE nanoseconds-in-day at bytes `0..8`.
#[inline]
pub(crate) fn cmp_int96_timestamp(a: &[u8; 12], b: &[u8; 12]) -> Ordering {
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
pub(crate) fn cmp_signed_be_decimal(a: &[u8], b: &[u8]) -> Option<Ordering> {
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

/// Compares two Parquet-encoded statistics / `ColumnIndex` bound byte slices under `order`.
///
/// Returns `None` if either slice has the wrong byte length for `order` or if comparing
/// unordered `NaN` values under non-total IEEE 754 ordering.
#[inline]
pub(crate) fn cmp_encoded_bounds(order: ValueOrder, a: &[u8], b: &[u8]) -> Option<Ordering> {
    match order {
        ValueOrder::Boolean => {
            if a.len() == 1 && b.len() == 1 {
                Some((a[0] != 0).cmp(&(b[0] != 0)))
            } else {
                None
            }
        }
        ValueOrder::SignedInt32 => {
            let a = i32::from_le_bytes(a.try_into().ok()?);
            let b = i32::from_le_bytes(b.try_into().ok()?);
            Some(a.cmp(&b))
        }
        ValueOrder::UnsignedInt32 => {
            let a = u32::from_le_bytes(a.try_into().ok()?);
            let b = u32::from_le_bytes(b.try_into().ok()?);
            Some(a.cmp(&b))
        }
        ValueOrder::SignedInt64 => {
            let a = i64::from_le_bytes(a.try_into().ok()?);
            let b = i64::from_le_bytes(b.try_into().ok()?);
            Some(a.cmp(&b))
        }
        ValueOrder::UnsignedInt64 => {
            let a = u64::from_le_bytes(a.try_into().ok()?);
            let b = u64::from_le_bytes(b.try_into().ok()?);
            Some(a.cmp(&b))
        }
        ValueOrder::Float { ieee_total } => {
            let a = f32::from_le_bytes(a.try_into().ok()?);
            let b = f32::from_le_bytes(b.try_into().ok()?);
            if ieee_total {
                Some(a.total_cmp(&b))
            } else {
                a.partial_cmp(&b)
            }
        }
        ValueOrder::Double { ieee_total } => {
            let a = f64::from_le_bytes(a.try_into().ok()?);
            let b = f64::from_le_bytes(b.try_into().ok()?);
            if ieee_total {
                Some(a.total_cmp(&b))
            } else {
                a.partial_cmp(&b)
            }
        }
        ValueOrder::Float16 { ieee_total } => {
            let a = Float16::from_le_bytes(a.try_into().ok()?);
            let b = Float16::from_le_bytes(b.try_into().ok()?);
            if ieee_total {
                Some(a.total_cmp(b))
            } else {
                a.partial_cmp(&b)
            }
        }
        ValueOrder::UnsignedBytes => Some(a.cmp(b)),
        ValueOrder::SignedDecimalBytes => cmp_signed_be_decimal(a, b),
        ValueOrder::Int96Timestamp => {
            let a: &[u8; 12] = a.try_into().ok()?;
            let b: &[u8; 12] = b.try_into().ok()?;
            Some(cmp_int96_timestamp(a, b))
        }
    }
}
