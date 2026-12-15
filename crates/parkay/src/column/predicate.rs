//! Single-column predicate preparation and evaluation into bitmasks.
//!
//! [`PreparedPredicate`] validates predicate literal types once per
//! [`ColumnReader::filter`](super::ColumnReader::filter) call, decodes decimal / `INT96` /
//! `FLOAT16` literals up front, and folds degenerate cases (`NaN` bounds, empty `In`,
//! inverted `Between`, boolean truth tables) before any page or row loop runs.
//!
//! Evaluation runs directly on Parkay's decoded Arrow-layout buffers (dictionary entries
//! or 256-row staged blocks) with zero heap allocations and `#![deny(unsafe_code)]`.

#![deny(unsafe_code)]

use std::cmp::Ordering;

use super::chunk::CompareOrder;
use super::layout::StoredForm;
use super::layout::convert::{convert_decimal_at_128, convert_decimal_at_256, int96_nanoseconds};
use super::layout::dictionary::DictionaryBuffer;
use crate::encoding::{
    ValueWidth, WIDTH_EIGHT, WIDTH_FOUR, WIDTH_ONE, WIDTH_SIXTEEN, WIDTH_THIRTY_TWO, WIDTH_TWO,
};
use crate::errors::ReadError;
use crate::primitives::float16::Float16;
use crate::pruning::{Predicate, Value};
use crate::types::PhysicalType;

/// Element count above which `Predicate::In` sorts, deduplicates, and evaluates via
/// binary search instead of scanning the pre-decoded slice linearly.
const IN_BINARY_SEARCH_THRESHOLD: usize = 8;

/// Maximum `Predicate::In` literal count evaluated via branchless SIMD linear-OR before
/// falling back to `O(log K)` binary search. Matches [`IN_BINARY_SEARCH_THRESHOLD`] so SIMD
/// only replaces the scalar linear scan and never competes with binary search on 64-bit lanes.
#[cfg(target_endian = "little")]
const SIMD_IN_MAX_LEN: usize = IN_BINARY_SEARCH_THRESHOLD;

/// `is_nan` callback for non-floating-point types.
#[inline]
fn never_nan<T>(_: T) -> bool {
    false
}

/// Identity normalizer for non-floating-point types.
#[inline]
const fn identity<T>(v: T) -> T {
    v
}

/// Normalizes `-0.0` to `+0.0` so `f32::total_cmp` matches IEEE 754 / SQL equality on
/// non-NaN values.
#[inline]
fn normalize_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

/// Normalizes `-0.0` to `+0.0` so `f64::total_cmp` matches IEEE 754 / SQL equality on
/// non-NaN values.
#[inline]
fn normalize_f64(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Reusable `'static` storage for pre-decoded `Predicate::In` value sets, kept in
/// `ReaderStorage` so steady-state `filter()` calls perform zero heap allocations.
#[derive(Debug, Default)]
pub(super) struct InScratch {
    i32s: Vec<i32>,
    u32s: Vec<u32>,
    i64s: Vec<i64>,
    u64s: Vec<u64>,
    f32s: Vec<f32>,
    f64s: Vec<f64>,
    f16s: Vec<Float16>,
    i128s: Vec<i128>,
    d256s: Vec<Decimal256Key>,
    byte_indices: Vec<usize>,
}

/// Static pushdown feature set supported by a data-page encoding or required by a
/// [`PreparedPredicate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::column) struct PushdownCapabilities(u16);

impl PushdownCapabilities {
    /// No encoded pushdown capabilities (routes to materialized decode-then-evaluate).
    pub(in crate::column) const NONE: Self = Self(0);
    /// `O(1)` / `O(log D)` whole-page reject before scanning rows (e.g., dictionary summary).
    pub(in crate::column) const PAGE_PRUNE: Self = Self(1 << 0);
    /// `O(1)` intra-page block/vector pruning from compressed metadata (e.g., ALP vector bounds).
    pub(in crate::column) const BLOCK_PRUNE: Self = Self(1 << 1);
    /// `O(1)` evaluation of repeated/constant runs (RLE runs, `DELTA_BINARY_PACKED` `bit_width == 0`).
    pub(in crate::column) const RUN_EVAL: Self = Self(1 << 2);
    /// Direct evaluation of `Eq`/`NotEq`/`Lt`/`LtEq`/`Gt`/`GtEq`/`Between` without materializing.
    pub(in crate::column) const DIRECT_COMPARE: Self = Self(1 << 3);
    /// Direct evaluation of `In` without materializing.
    pub(in crate::column) const DIRECT_IN: Self = Self(1 << 4);
    /// Native `StartsWith`/`EndsWith`/`Contains`/`Like` evaluation.
    pub(in crate::column) const STRING_PATTERN: Self = Self(1 << 5);
    /// Native ASCII case-insensitive (`ignore_ascii_case`) evaluation.
    pub(in crate::column) const IGNORE_ASCII_CASE: Self = Self(1 << 6);
    /// Honors incoming `RowSelection` mask during encoded filtering.
    pub(in crate::column) const SELECTION_MASK_FILTER: Self = Self(1 << 7);
    /// `O(1)` random-access seek across unselected blocks/vectors.
    pub(in crate::column) const RANDOM_ACCESS_SKIP: Self = Self(1 << 8);

    /// Combines two capability sets.
    #[inline]
    pub(in crate::column) const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `true` when `self` satisfies every capability bit in `required`.
    #[inline]
    pub(in crate::column) const fn contains(self, required: Self) -> bool {
        (self.0 & required.0) == required.0
    }
}

/// Summary of evaluating a [`PreparedPredicate`] across all entries of a loaded
/// dictionary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DictionaryMatchSummary {
    /// Zero dictionary entries match; every dictionary-encoded page can be cleared
    /// without fetching or decompressing its body.
    AllFalse,
    /// Every dictionary entry matches; dictionary-encoded pages reduce to `IsNotNull`.
    AllTrue,
    /// Exactly one dictionary entry matches; compare each index directly against `code`
    /// without bitset lookup.
    SingleCode { code: u32 },
    /// Multiple dictionary entries match; look up each index in the bitset.
    Bitset,
}

/// High-level dispatch category of a [`PreparedPredicate`] for page-level fast paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FilterKind {
    /// No row (null or non-null) can match.
    AlwaysFalse,
    /// Matches null rows only.
    IsNull,
    /// Matches every non-null row.
    IsNotNull,
    /// Matches non-null `BOOLEAN` rows equal to the given target.
    Boolean(bool),
    /// General value predicate evaluated against decoded values or dictionary entries.
    Values,
}

/// 256-bit signed two's-complement integer stored as `(high_signed, low_unsigned)` so
/// derived lexicographical [`Ord`] matches exact signed 256-bit order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Decimal256Key(i128, u128);

impl Decimal256Key {
    #[inline]
    fn from_le_bytes(bytes: [u8; 32]) -> Self {
        let lo = u128::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let hi = i128::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
            bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
        ]);
        Self(hi, lo)
    }
}

/// Non-`In` float comparison operator extracted from a [`PreparedPredicate`] for
/// compressed-domain encodings such as `ALP`.
#[derive(Debug, Clone, Copy)]
pub(in crate::column) enum FloatCompareOp<T> {
    Eq(T),
    NotEq(T),
    Lt(T),
    LtEq(T),
    Gt(T),
    GtEq(T),
    Between { low: T, high: T },
}

impl<T: Copy + PartialOrd> FloatCompareOp<T> {
    /// Evaluates this IEEE-754 comparison operator against `value`.
    #[inline]
    pub(in crate::column) fn eval(self, value: T) -> bool {
        match self {
            Self::Eq(lit) => value == lit,
            Self::NotEq(lit) => value != lit,
            Self::Lt(lit) => value < lit,
            Self::LtEq(lit) => value <= lit,
            Self::Gt(lit) => value > lit,
            Self::GtEq(lit) => value >= lit,
            Self::Between { low, high } => value >= low && value <= high,
        }
    }
}

/// Value comparison operator over already-validated literals of type `T`.
///
/// For [`CompareOp::In`], the decoded (and, when larger than
/// [`IN_BINARY_SEARCH_THRESHOLD`], sorted and deduplicated) values live in [`InScratch`].
#[derive(Debug, Clone, Copy)]
enum CompareOp<T> {
    Eq(T),
    NotEq(T),
    Lt(T),
    LtEq(T),
    Gt(T),
    GtEq(T),
    Between { low: T, high: T },
    In,
}

/// Byte-slice comparison operator over already-validated literals.
#[derive(Debug, Clone, Copy)]
enum BytesCompare<'a> {
    Eq(&'a [u8]),
    NotEq(&'a [u8]),
    Lt(&'a [u8]),
    LtEq(&'a [u8]),
    Gt(&'a [u8]),
    GtEq(&'a [u8]),
    Between {
        low: &'a [u8],
        high: &'a [u8],
    },
    In(&'a [Value<'a>]),
    StartsWith {
        prefix: &'a [u8],
        ignore_ascii_case: bool,
    },
    EndsWith {
        suffix: &'a [u8],
        ignore_ascii_case: bool,
    },
    Contains {
        needle: &'a [u8],
        ignore_ascii_case: bool,
    },
    Like {
        pattern: &'a [u8],
        ignore_ascii_case: bool,
    },
    EqIgnoreAsciiCase(&'a [u8]),
    NotEqIgnoreAsciiCase(&'a [u8]),
    InIgnoreAsciiCase(&'a [&'a [u8]]),
}

/// Outcome of preparing a value predicate for a specific fixed-width column type.
enum PreparedOp<T> {
    AlwaysFalse,
    IsNotNull,
    Op(CompareOp<T>),
}

/// Fixed-width numeric, decimal, or `INT96` comparison prepared for direct evaluation.
#[derive(Debug, Clone, Copy)]
enum FixedCompare {
    SignedInt8(CompareOp<i32>),
    UnsignedInt8(CompareOp<u32>),
    SignedInt16(CompareOp<i32>),
    UnsignedInt16(CompareOp<u32>),
    SignedInt32(CompareOp<i32>),
    UnsignedInt32(CompareOp<u32>),
    SignedInt64(CompareOp<i64>),
    UnsignedInt64(CompareOp<u64>),
    Float(CompareOp<f32>),
    Double(CompareOp<f64>),
    Float16(CompareOp<Float16>),
    Decimal128(CompareOp<i128>),
    Decimal256(CompareOp<Decimal256Key>),
    Int96Nanos(CompareOp<i64>),
}

/// Internal typed representation of a [`PreparedPredicate`].
#[derive(Debug, Clone, Copy)]
enum PreparedKind<'a> {
    AlwaysFalse,
    IsNull,
    IsNotNull,
    Boolean(bool),
    Bytes(BytesCompare<'a>),
    Fixed(FixedCompare),
}

/// Validated, pre-decoded single-column predicate ready for fast per-page evaluation.
#[derive(Debug, Clone, Copy)]
pub(super) struct PreparedPredicate<'a>(PreparedKind<'a>);

/// Maps `(CompareOrder, StoredForm)` to the column's Parquet [`PhysicalType`] for
/// [`ReadError::PredicateTypeMismatch`] reporting.
const fn expected_physical_type(order: CompareOrder, stored_form: StoredForm) -> PhysicalType {
    match order {
        CompareOrder::Boolean => PhysicalType::Boolean,
        CompareOrder::SignedInt8
        | CompareOrder::UnsignedInt8
        | CompareOrder::SignedInt16
        | CompareOrder::UnsignedInt16
        | CompareOrder::SignedInt32
        | CompareOrder::UnsignedInt32 => PhysicalType::Int32,
        CompareOrder::SignedInt64 | CompareOrder::UnsignedInt64 => PhysicalType::Int64,
        CompareOrder::Float => PhysicalType::Float,
        CompareOrder::Double => PhysicalType::Double,
        CompareOrder::Float16 => PhysicalType::FixedLenByteArray,
        CompareOrder::Int96Nanos => PhysicalType::Int96,
        CompareOrder::Bytes | CompareOrder::Decimal128 | CompareOrder::Decimal256 => {
            match stored_form {
                StoredForm::ByteArray => PhysicalType::ByteArray,
                StoredForm::Fixed(_) => PhysicalType::FixedLenByteArray,
                StoredForm::Bits => PhysicalType::Boolean,
            }
        }
    }
}

/// Returns a [`ReadError::PredicateTypeMismatch`] for `value`.
#[cold]
const fn type_mismatch(
    order: CompareOrder,
    stored_form: StoredForm,
    value: Value<'_>,
) -> ReadError {
    ReadError::PredicateTypeMismatch {
        expected: expected_physical_type(order, stored_form),
        found: value.physical_type(),
    }
}

/// Validates and converts a [`Predicate`] into a [`PreparedOp`] using `extract`,
/// `is_nan`, `normalize`, and `cmp`, populating `in_scratch` for `Predicate::In`.
fn prepare_fixed_op<'a, T: Copy + PartialOrd>(
    predicate: &Predicate<'a>,
    in_scratch: &mut Vec<T>,
    extract: impl Fn(Value<'a>) -> Option<T>,
    on_mismatch: impl Fn(Value<'a>) -> ReadError,
    is_nan: impl Fn(T) -> bool,
    normalize: impl Fn(T) -> T,
    cmp: impl Fn(&T, &T) -> Ordering,
) -> Result<PreparedOp<T>, ReadError> {
    let parse = |v| extract(v).ok_or_else(|| on_mismatch(v));
    Ok(match *predicate {
        Predicate::IsNull | Predicate::IsNotNull => {
            debug_assert!(false, "null predicates handled before prepare_fixed_op");
            PreparedOp::AlwaysFalse
        }
        Predicate::Eq(v) => {
            let v = parse(v)?;
            if is_nan(v) {
                PreparedOp::AlwaysFalse
            } else {
                PreparedOp::Op(CompareOp::Eq(v))
            }
        }
        Predicate::NotEq(v) => {
            let v = parse(v)?;
            if is_nan(v) {
                PreparedOp::IsNotNull
            } else {
                PreparedOp::Op(CompareOp::NotEq(v))
            }
        }
        Predicate::Lt(v) => {
            let v = parse(v)?;
            if is_nan(v) {
                PreparedOp::AlwaysFalse
            } else {
                PreparedOp::Op(CompareOp::Lt(v))
            }
        }
        Predicate::LtEq(v) => {
            let v = parse(v)?;
            if is_nan(v) {
                PreparedOp::AlwaysFalse
            } else {
                PreparedOp::Op(CompareOp::LtEq(v))
            }
        }
        Predicate::Gt(v) => {
            let v = parse(v)?;
            if is_nan(v) {
                PreparedOp::AlwaysFalse
            } else {
                PreparedOp::Op(CompareOp::Gt(v))
            }
        }
        Predicate::GtEq(v) => {
            let v = parse(v)?;
            if is_nan(v) {
                PreparedOp::AlwaysFalse
            } else {
                PreparedOp::Op(CompareOp::GtEq(v))
            }
        }
        Predicate::Between { low, high } => {
            let low = parse(low)?;
            let high = parse(high)?;
            if is_nan(low) || is_nan(high) || low.partial_cmp(&high).is_none_or(Ordering::is_gt) {
                PreparedOp::AlwaysFalse
            } else {
                PreparedOp::Op(CompareOp::Between { low, high })
            }
        }
        Predicate::In(values) => {
            in_scratch.clear();
            for &value in values {
                let decoded = parse(value)?;
                if !is_nan(decoded) {
                    in_scratch.push(normalize(decoded));
                }
            }
            if in_scratch.is_empty() {
                PreparedOp::AlwaysFalse
            } else if in_scratch.len() == 1 {
                PreparedOp::Op(CompareOp::Eq(in_scratch[0]))
            } else {
                if in_scratch.len() > IN_BINARY_SEARCH_THRESHOLD {
                    in_scratch.sort_unstable_by(&cmp);
                    in_scratch.dedup_by(|a, b| cmp(a, b) == Ordering::Equal);
                    if in_scratch.len() == 1 {
                        return Ok(PreparedOp::Op(CompareOp::Eq(in_scratch[0])));
                    }
                }
                PreparedOp::Op(CompareOp::In)
            }
        }
        Predicate::StartsWith { .. }
        | Predicate::EndsWith { .. }
        | Predicate::Contains { .. }
        | Predicate::Like { .. }
        | Predicate::EqIgnoreAsciiCase(_)
        | Predicate::NotEqIgnoreAsciiCase(_)
        | Predicate::InIgnoreAsciiCase(_) => {
            return Err(on_mismatch(Value::ByteArray(&[])));
        }
    })
}

/// Validates and converts a byte-slice [`Predicate`] into a [`PreparedKind`], sorting and
/// deduplicating indices into `in_indices` when `Predicate::In` exceeds
/// [`IN_BINARY_SEARCH_THRESHOLD`].
fn prepare_bytes_kind<'a>(
    predicate: &Predicate<'a>,
    stored_form: StoredForm,
    in_indices: &mut Vec<usize>,
    on_mismatch: impl Fn(Value<'a>) -> ReadError,
) -> Result<PreparedKind<'a>, ReadError> {
    let parse = |v| extract_bytes_for_form(v, stored_form, None).ok_or_else(|| on_mismatch(v));
    Ok(match *predicate {
        Predicate::IsNull | Predicate::IsNotNull => {
            debug_assert!(false, "null predicates handled before prepare_bytes_kind");
            PreparedKind::AlwaysFalse
        }
        Predicate::Eq(v) => PreparedKind::Bytes(BytesCompare::Eq(parse(v)?)),
        Predicate::NotEq(v) => PreparedKind::Bytes(BytesCompare::NotEq(parse(v)?)),
        Predicate::Lt(v) => PreparedKind::Bytes(BytesCompare::Lt(parse(v)?)),
        Predicate::LtEq(v) => PreparedKind::Bytes(BytesCompare::LtEq(parse(v)?)),
        Predicate::Gt(v) => PreparedKind::Bytes(BytesCompare::Gt(parse(v)?)),
        Predicate::GtEq(v) => PreparedKind::Bytes(BytesCompare::GtEq(parse(v)?)),
        Predicate::Between { low, high } => {
            let low = parse(low)?;
            let high = parse(high)?;
            if low > high {
                PreparedKind::AlwaysFalse
            } else {
                PreparedKind::Bytes(BytesCompare::Between { low, high })
            }
        }
        Predicate::In(values) => {
            in_indices.clear();
            for &value in values {
                parse(value)?;
            }
            if values.is_empty() {
                PreparedKind::AlwaysFalse
            } else if values.len() == 1
                && let Some(single) = extract_bytes(values[0])
            {
                PreparedKind::Bytes(BytesCompare::Eq(single))
            } else {
                if values.len() > IN_BINARY_SEARCH_THRESHOLD {
                    in_indices.extend(0..values.len());
                    in_indices.sort_unstable_by(|&a, &b| {
                        extract_bytes(values[a]).cmp(&extract_bytes(values[b]))
                    });
                    in_indices
                        .dedup_by(|a, b| extract_bytes(values[*a]) == extract_bytes(values[*b]));
                    if in_indices.len() == 1
                        && let Some(single) = extract_bytes(values[in_indices[0]])
                    {
                        return Ok(PreparedKind::Bytes(BytesCompare::Eq(single)));
                    }
                }
                PreparedKind::Bytes(BytesCompare::In(values))
            }
        }
        Predicate::StartsWith { .. }
        | Predicate::EndsWith { .. }
        | Predicate::Contains { .. }
        | Predicate::Like { .. }
        | Predicate::EqIgnoreAsciiCase(_)
        | Predicate::NotEqIgnoreAsciiCase(_)
        | Predicate::InIgnoreAsciiCase(_) => prepare_bytes_pattern(predicate),
    })
}

/// Prepares a string pattern or ASCII case-insensitive predicate on a byte-slice column.
fn prepare_bytes_pattern<'a>(predicate: &Predicate<'a>) -> PreparedKind<'a> {
    match *predicate {
        Predicate::StartsWith {
            prefix,
            ignore_ascii_case,
        } => {
            if prefix.is_empty() {
                PreparedKind::IsNotNull
            } else {
                PreparedKind::Bytes(BytesCompare::StartsWith {
                    prefix,
                    ignore_ascii_case,
                })
            }
        }
        Predicate::EndsWith {
            suffix,
            ignore_ascii_case,
        } => {
            if suffix.is_empty() {
                PreparedKind::IsNotNull
            } else {
                PreparedKind::Bytes(BytesCompare::EndsWith {
                    suffix,
                    ignore_ascii_case,
                })
            }
        }
        Predicate::Contains {
            needle,
            ignore_ascii_case,
        } => {
            if needle.is_empty() {
                PreparedKind::IsNotNull
            } else {
                PreparedKind::Bytes(BytesCompare::Contains {
                    needle,
                    ignore_ascii_case,
                })
            }
        }
        Predicate::Like {
            pattern,
            ignore_ascii_case,
        } => fold_like_pattern(pattern, ignore_ascii_case),
        Predicate::EqIgnoreAsciiCase(lit) => {
            PreparedKind::Bytes(BytesCompare::EqIgnoreAsciiCase(lit))
        }
        Predicate::NotEqIgnoreAsciiCase(lit) => {
            PreparedKind::Bytes(BytesCompare::NotEqIgnoreAsciiCase(lit))
        }
        Predicate::InIgnoreAsciiCase(values) => {
            if values.is_empty() {
                PreparedKind::AlwaysFalse
            } else if values.len() == 1 {
                PreparedKind::Bytes(BytesCompare::EqIgnoreAsciiCase(values[0]))
            } else {
                PreparedKind::Bytes(BytesCompare::InIgnoreAsciiCase(values))
            }
        }
        _ => {
            debug_assert!(
                false,
                "non-pattern predicate passed to prepare_bytes_pattern"
            );
            PreparedKind::AlwaysFalse
        }
    }
}

/// Folds simple escape-free, underscore-free `LIKE` patterns into `IsNotNull`, `Eq`,
/// `StartsWith`, `EndsWith`, or `Contains` so downstream filters take direct fast paths.
fn fold_like_pattern(pattern: &[u8], ignore_ascii_case: bool) -> PreparedKind<'_> {
    if pattern.contains(&b'_') || pattern.contains(&b'\\') {
        return PreparedKind::Bytes(BytesCompare::Like {
            pattern,
            ignore_ascii_case,
        });
    }
    let Some(first_pct) = pattern.iter().position(|&b| b == b'%') else {
        return PreparedKind::Bytes(if ignore_ascii_case {
            BytesCompare::EqIgnoreAsciiCase(pattern)
        } else {
            BytesCompare::Eq(pattern)
        });
    };
    let trimmed_start = pattern
        .iter()
        .position(|&b| b != b'%')
        .unwrap_or(pattern.len());
    if trimmed_start == pattern.len() {
        return PreparedKind::IsNotNull;
    }
    let trimmed_end = pattern
        .iter()
        .rposition(|&b| b != b'%')
        .map_or(trimmed_start, |i| i + 1);
    let inner = &pattern[trimmed_start..trimmed_end];
    if inner.contains(&b'%') {
        return PreparedKind::Bytes(BytesCompare::Like {
            pattern,
            ignore_ascii_case,
        });
    }
    let has_leading = first_pct == 0;
    let has_trailing = trimmed_end < pattern.len();
    PreparedKind::Bytes(match (has_leading, has_trailing) {
        (false, true) => BytesCompare::StartsWith {
            prefix: inner,
            ignore_ascii_case,
        },
        (true, false) => BytesCompare::EndsWith {
            suffix: inner,
            ignore_ascii_case,
        },
        (true, true) => BytesCompare::Contains {
            needle: inner,
            ignore_ascii_case,
        },
        (false, false) => {
            if ignore_ascii_case {
                BytesCompare::EqIgnoreAsciiCase(inner)
            } else {
                BytesCompare::Eq(inner)
            }
        }
    })
}

/// Maps a fixed-width [`PreparedOp`] into [`PreparedKind::Fixed`] using `wrap`.
#[inline]
fn wrap_fixed_op<'a, T>(
    op: PreparedOp<T>,
    wrap: impl FnOnce(CompareOp<T>) -> FixedCompare,
) -> PreparedKind<'a> {
    match op {
        PreparedOp::AlwaysFalse => PreparedKind::AlwaysFalse,
        PreparedOp::IsNotNull => PreparedKind::IsNotNull,
        PreparedOp::Op(compare_op) => PreparedKind::Fixed(wrap(compare_op)),
    }
}

/// Shared `Value -> Option<T>` extractors used by [`prepare_value_kind`] (for literal
/// validation).
#[inline]
const fn extract_bool(v: Value<'_>) -> Option<bool> {
    if let Value::Boolean(b) = v {
        Some(b)
    } else {
        None
    }
}

#[inline]
const fn extract_i32(v: Value<'_>) -> Option<i32> {
    if let Value::Int32(n) = v {
        Some(n)
    } else {
        None
    }
}

#[inline]
const fn extract_u32(v: Value<'_>) -> Option<u32> {
    if let Value::Int32(n) = v {
        Some(n.cast_unsigned())
    } else {
        None
    }
}

#[inline]
const fn extract_i64(v: Value<'_>) -> Option<i64> {
    if let Value::Int64(n) = v {
        Some(n)
    } else {
        None
    }
}

#[inline]
const fn extract_u64(v: Value<'_>) -> Option<u64> {
    if let Value::Int64(n) = v {
        Some(n.cast_unsigned())
    } else {
        None
    }
}

#[inline]
const fn extract_f32(v: Value<'_>) -> Option<f32> {
    if let Value::Float(f) = v {
        Some(f)
    } else {
        None
    }
}

#[inline]
const fn extract_f64(v: Value<'_>) -> Option<f64> {
    if let Value::Double(f) = v {
        Some(f)
    } else {
        None
    }
}

#[inline]
fn extract_f16(v: Value<'_>) -> Option<Float16> {
    let Value::FixedLenByteArray(bytes) = v else {
        return None;
    };
    let raw: [u8; 2] = bytes.try_into().ok()?;
    Some(Float16::from_le_bytes(raw))
}

#[inline]
fn extract_int96_nanos(v: Value<'_>) -> Option<i64> {
    if let Value::Int96(raw) = v {
        Some(int96_nanoseconds(&raw))
    } else {
        None
    }
}

#[inline]
const fn extract_bytes(v: Value<'_>) -> Option<&[u8]> {
    match v {
        Value::ByteArray(b) | Value::FixedLenByteArray(b) => Some(b),
        Value::Boolean(_)
        | Value::Int32(_)
        | Value::Int64(_)
        | Value::Float(_)
        | Value::Double(_)
        | Value::Int96(_) => None,
    }
}

/// Extracts a byte slice matching `stored_form` (and bounded by `max_byte_array_len` for
/// `BYTE_ARRAY` decimals) from `value`.
#[inline]
fn extract_bytes_for_form(
    value: Value<'_>,
    stored_form: StoredForm,
    max_byte_array_len: Option<usize>,
) -> Option<&[u8]> {
    match (stored_form, value) {
        (StoredForm::ByteArray, Value::ByteArray(bytes))
            if max_byte_array_len.is_none_or(|max_len| bytes.len() <= max_len) =>
        {
            Some(bytes)
        }
        (StoredForm::Fixed(width), Value::FixedLenByteArray(bytes))
            if bytes.len() == width.bytes_usize() =>
        {
            Some(bytes)
        }
        (
            StoredForm::ByteArray | StoredForm::Fixed(_) | StoredForm::Bits,
            Value::Boolean(_)
            | Value::Int32(_)
            | Value::Int64(_)
            | Value::Float(_)
            | Value::Double(_)
            | Value::ByteArray(_)
            | Value::FixedLenByteArray(_)
            | Value::Int96(_),
        ) => None,
    }
}

/// Evaluates `pred` over an 8-element group of fixed-width `N`-byte values, packing the
/// results into an LSB-first `u8` bitmask so LLVM can auto-vectorize numeric comparisons.
#[inline(always)]
fn pack_octet<const N: usize, T>(
    octet: &[[u8; N]; 8],
    decode: &impl Fn([u8; N]) -> T,
    pred: &impl Fn(T) -> bool,
) -> u8 {
    u8::from(pred(decode(octet[0])))
        | (u8::from(pred(decode(octet[1]))) << 1)
        | (u8::from(pred(decode(octet[2]))) << 2)
        | (u8::from(pred(decode(octet[3]))) << 3)
        | (u8::from(pred(decode(octet[4]))) << 4)
        | (u8::from(pred(decode(octet[5]))) << 5)
        | (u8::from(pred(decode(octet[6]))) << 6)
        | (u8::from(pred(decode(octet[7]))) << 7)
}

/// Evaluates `pred` over `chunks`, packing 64 elements per word via 8-element groups into
/// `out_words` and returning the number of matching items.
#[inline(always)]
fn pack_chunk_matches<const N: usize, T>(
    chunks: &[[u8; N]],
    decode: impl Fn([u8; N]) -> T,
    pred: impl Fn(T) -> bool,
    out_words: &mut [u64],
) -> u32 {
    let (blocks, tail) = chunks.as_chunks::<64>();
    let mut matched = 0_u32;
    for (word_out, block) in out_words.iter_mut().zip(blocks) {
        let (octets, _) = block.as_chunks::<8>();
        let mut bytes = [0_u8; 8];
        for (byte_out, octet) in bytes.iter_mut().zip(octets) {
            *byte_out = pack_octet(octet, &decode, &pred);
        }
        let word = u64::from_le_bytes(bytes);
        *word_out = word;
        matched += word.count_ones();
    }
    if !tail.is_empty() {
        let mut word = 0_u64;
        for (bit, &raw) in tail.iter().enumerate() {
            word |= u64::from(pred(decode(raw))) << bit;
        }
        out_words[blocks.len()] = word;
        matched += word.count_ones();
    }
    matched
}

/// Scalar bit-packing loop for non-vectorizable predicates (`CompareOp::In`) to avoid
/// 8-way unrolling code bloat around binary search.
#[inline]
fn pack_chunk_matches_scalar<const N: usize, T>(
    chunks: &[[u8; N]],
    decode: impl Fn([u8; N]) -> T,
    pred: impl Fn(T) -> bool,
    out_words: &mut [u64],
) -> u32 {
    let (blocks, tail) = chunks.as_chunks::<64>();
    let mut matched = 0_u32;
    for (word_out, block) in out_words.iter_mut().zip(blocks) {
        let mut word = 0_u64;
        for (bit, &raw) in block.iter().enumerate() {
            word |= u64::from(pred(decode(raw))) << bit;
        }
        *word_out = word;
        matched += word.count_ones();
    }
    if !tail.is_empty() {
        let mut word = 0_u64;
        for (bit, &raw) in tail.iter().enumerate() {
            word |= u64::from(pred(decode(raw))) << bit;
        }
        out_words[blocks.len()] = word;
        matched += word.count_ones();
    }
    matched
}

/// Evaluates a single [`BytesCompare`] against a byte slice `value`, using sorted
/// `in_indices` when `Predicate::In` exceeded [`IN_BINARY_SEARCH_THRESHOLD`].
#[inline]
fn eval_bytes_op(op: BytesCompare<'_>, value: &[u8], in_indices: &[usize]) -> bool {
    match op {
        BytesCompare::Eq(lit) => value == lit,
        BytesCompare::NotEq(lit) => value != lit,
        BytesCompare::Lt(lit) => value < lit,
        BytesCompare::LtEq(lit) => value <= lit,
        BytesCompare::Gt(lit) => value > lit,
        BytesCompare::GtEq(lit) => value >= lit,
        BytesCompare::Between { low, high } => value >= low && value <= high,
        BytesCompare::In(values) => {
            if in_indices.len() > IN_BINARY_SEARCH_THRESHOLD {
                in_indices
                    .binary_search_by(|&idx| extract_bytes(values[idx]).unwrap_or(&[]).cmp(value))
                    .is_ok()
            } else if !in_indices.is_empty() {
                in_indices
                    .iter()
                    .any(|&idx| extract_bytes(values[idx]).is_some_and(|lit| value == lit))
            } else {
                values
                    .iter()
                    .any(|&v| extract_bytes(v).is_some_and(|lit| value == lit))
            }
        }
        BytesCompare::StartsWith {
            prefix,
            ignore_ascii_case,
        } => {
            if ignore_ascii_case {
                value.len() >= prefix.len() && value[..prefix.len()].eq_ignore_ascii_case(prefix)
            } else {
                value.starts_with(prefix)
            }
        }
        BytesCompare::EndsWith {
            suffix,
            ignore_ascii_case,
        } => {
            if ignore_ascii_case {
                value.len() >= suffix.len()
                    && value[value.len() - suffix.len()..].eq_ignore_ascii_case(suffix)
            } else {
                value.ends_with(suffix)
            }
        }
        BytesCompare::Contains {
            needle,
            ignore_ascii_case,
        } => bytes_contains(value, needle, ignore_ascii_case),
        BytesCompare::Like {
            pattern,
            ignore_ascii_case,
        } => bytes_like_match(value, pattern, ignore_ascii_case),
        BytesCompare::EqIgnoreAsciiCase(lit) => value.eq_ignore_ascii_case(lit),
        BytesCompare::NotEqIgnoreAsciiCase(lit) => !value.eq_ignore_ascii_case(lit),
        BytesCompare::InIgnoreAsciiCase(values) => {
            values.iter().any(|lit| value.eq_ignore_ascii_case(lit))
        }
    }
}

/// Returns `true` if `haystack` contains `needle` (optionally ASCII case-insensitive).
#[inline]
fn bytes_contains(haystack: &[u8], needle: &[u8], ignore_ascii_case: bool) -> bool {
    if needle.is_empty() {
        return true;
    }
    if needle.len() > haystack.len() {
        return false;
    }
    let first = needle[0];
    let limit = haystack.len() - needle.len();
    if ignore_ascii_case {
        let mut i = 0;
        while i <= limit {
            if haystack[i].eq_ignore_ascii_case(&first)
                && haystack[i..i + needle.len()].eq_ignore_ascii_case(needle)
            {
                return true;
            }
            i += 1;
        }
    } else {
        let mut i = 0;
        while i <= limit {
            if haystack[i] == first && &haystack[i..i + needle.len()] == needle {
                return true;
            }
            i += 1;
        }
    }
    false
}

/// Byte length of the leading UTF-8 scalar value at `bytes[0..]` (or `1` if invalid UTF-8).
#[inline]
fn utf8_char_len(bytes: &[u8]) -> usize {
    let b0 = bytes[0];
    if b0 < 0x80 {
        return 1;
    }
    let len = match b0 {
        0xC2..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => return 1,
    };
    if bytes.len() >= len && std::str::from_utf8(&bytes[..len]).is_ok() {
        len
    } else {
        1
    }
}

/// Zero-allocation SQL `LIKE` / `ILIKE` matcher (`%` matches 0+ UTF-8 characters / bytes,
/// `_` matches 1 UTF-8 character or 1 invalid byte, `\` escapes the next byte).
fn bytes_like_match(haystack: &[u8], pattern: &[u8], ignore_ascii_case: bool) -> bool {
    let mut h = 0_usize;
    let mut p = 0_usize;
    let mut star_p: Option<usize> = None;
    let mut star_h = 0_usize;

    while h < haystack.len() {
        if p < pattern.len() {
            match pattern[p] {
                b'%' => {
                    while p < pattern.len() && pattern[p] == b'%' {
                        p += 1;
                    }
                    star_p = Some(p);
                    star_h = h;
                    continue;
                }
                b'_' => {
                    h += utf8_char_len(&haystack[h..]);
                    p += 1;
                    continue;
                }
                b'\\' => {
                    let (lit, step) = if p + 1 < pattern.len() {
                        (pattern[p + 1], 2)
                    } else {
                        (b'\\', 1)
                    };
                    let matched = if ignore_ascii_case {
                        haystack[h].eq_ignore_ascii_case(&lit)
                    } else {
                        haystack[h] == lit
                    };
                    if matched {
                        h += 1;
                        p += step;
                        continue;
                    }
                }
                lit => {
                    let matched = if ignore_ascii_case {
                        haystack[h].eq_ignore_ascii_case(&lit)
                    } else {
                        haystack[h] == lit
                    };
                    if matched {
                        h += 1;
                        p += 1;
                        continue;
                    }
                }
            }
        }
        if let Some(sp) = star_p {
            star_h += utf8_char_len(&haystack[star_h..]);
            h = star_h;
            p = sp;
        } else {
            return false;
        }
    }

    while p < pattern.len() && pattern[p] == b'%' {
        p += 1;
    }
    p == pattern.len()
}

/// Evaluates `pred` over `count` items from `iter`, packing LSB-first results into
/// `out_words` and returning the number of matching items.
#[inline]
fn pack_matches<T>(
    mut iter: impl Iterator<Item = T>,
    count: u32,
    mut pred: impl FnMut(T) -> bool,
    out_words: &mut [u64],
) -> u32 {
    let mut remaining = count as usize;
    let mut word_index = 0_usize;
    let mut matched = 0_u32;
    while remaining > 0 {
        let take = remaining.min(64);
        let mut word = 0_u64;
        for bit in 0..take {
            if let Some(item) = iter.next()
                && pred(item)
            {
                word |= 1_u64 << bit;
            }
        }
        out_words[word_index] = word;
        matched += word.count_ones();
        word_index += 1;
        remaining -= take;
    }
    matched
}

/// Evaluates `op` over `count` fixed-width `N`-byte values in `values`, packing results
/// into `out_words`.
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "generic fixed-width evaluation kernel parameterized by decode/order callbacks"
)]
fn eval_fixed_chunks<const N: usize, T: Copy + PartialOrd>(
    values: &[u8],
    count: u32,
    op: CompareOp<T>,
    in_values: &[T],
    decode: impl Fn([u8; N]) -> T,
    is_nan: impl Fn(T) -> bool,
    normalize: impl Fn(T) -> T,
    cmp: impl Fn(&T, &T) -> Ordering,
    out_words: &mut [u64],
) -> u32 {
    let (chunks, _) = values.as_chunks::<N>();
    debug_assert!(chunks.len() >= count as usize);
    let chunks = &chunks[..count as usize];
    match op {
        CompareOp::Eq(lit) => pack_chunk_matches(chunks, decode, |v| v == lit, out_words),
        CompareOp::NotEq(lit) => pack_chunk_matches(chunks, decode, |v| v != lit, out_words),
        CompareOp::Lt(lit) => pack_chunk_matches(chunks, decode, |v| v < lit, out_words),
        CompareOp::LtEq(lit) => pack_chunk_matches(chunks, decode, |v| v <= lit, out_words),
        CompareOp::Gt(lit) => pack_chunk_matches(chunks, decode, |v| v > lit, out_words),
        CompareOp::GtEq(lit) => pack_chunk_matches(chunks, decode, |v| v >= lit, out_words),
        CompareOp::Between { low, high } => {
            pack_chunk_matches(chunks, decode, |v| v >= low && v <= high, out_words)
        }
        CompareOp::In => {
            if in_values.len() > IN_BINARY_SEARCH_THRESHOLD {
                pack_chunk_matches_scalar(
                    chunks,
                    decode,
                    |v| {
                        !is_nan(v)
                            && in_values
                                .binary_search_by(|x| cmp(x, &normalize(v)))
                                .is_ok()
                    },
                    out_words,
                )
            } else {
                pack_chunk_matches_scalar(
                    chunks,
                    decode,
                    |v| !is_nan(v) && in_values.contains(&normalize(v)),
                    out_words,
                )
            }
        }
    }
}

/// Shorthand for [`prepare_fixed_op`] on totally ordered (`Ord`) non-float types.
#[inline]
fn prepare_ord_op<'a, T: Copy + Ord>(
    predicate: &Predicate<'a>,
    in_scratch: &mut Vec<T>,
    extract: impl Fn(Value<'a>) -> Option<T>,
    on_mismatch: impl Fn(Value<'a>) -> ReadError,
) -> Result<PreparedOp<T>, ReadError> {
    prepare_fixed_op(
        predicate,
        in_scratch,
        extract,
        on_mismatch,
        never_nan,
        identity,
        Ord::cmp,
    )
}

/// Shorthand for [`eval_fixed_chunks`] on totally ordered (`Ord`) non-float types.
#[inline]
fn eval_ord_chunks<const N: usize, T: Copy + Ord>(
    values: &[u8],
    count: u32,
    op: CompareOp<T>,
    in_values: &[T],
    decode: impl Fn([u8; N]) -> T,
    out_words: &mut [u64],
) -> u32 {
    eval_fixed_chunks(
        values,
        count,
        op,
        in_values,
        decode,
        never_nan,
        identity,
        Ord::cmp,
        out_words,
    )
}

#[cfg(target_endian = "little")]
mod simd_eval {
    use fearless_simd::{Level, dispatch, prelude::*};

    use super::{CompareOp, SIMD_IN_MAX_LEN};

    /// Narrows four SIMD masks (covering `4 * V::LEN` lanes) into a single LSB-first bitmask.
    #[inline(always)]
    fn pack_4_masks<S: Simd, M>(m0: M, m1: M, m2: M, m3: M) -> u64
    where
        M: MaskNarrow<S>,
        M::Narrowed: MaskNarrow<S>,
    {
        m0.narrow(m1).narrow(m2.narrow(m3)).to_bitmask()
    }

    /// Evaluates `eval_4` across `full_words` 64-element blocks of little-endian `N`-byte
    /// values in `values`, writing one `u64` match word per block into `out_words`.
    #[inline(always)]
    fn eval_blocks<S, V, const N: usize>(
        simd: S,
        values: &[u8],
        full_words: usize,
        out_words: &mut [u64],
        mut eval_4: impl FnMut(V, V, V, V) -> (V::Mask, V::Mask, V::Mask, V::Mask),
    ) -> u32
    where
        S: Simd,
        V: SimdBase<S>,
        V::ByteVector: SimdBase<S, Element = u8>,
        V::Mask: MaskNarrow<S>,
        <V::Mask as MaskNarrow<S>>::Narrowed: MaskNarrow<S>,
    {
        let vec_bytes = V::LEN * N;
        let group_lanes = V::LEN * 4;
        let group_bytes = vec_bytes * 4;
        let word_bytes = 64 * N;
        debug_assert!(full_words * word_bytes <= values.len());
        debug_assert!(full_words <= out_words.len());
        debug_assert!(64_usize.is_multiple_of(group_lanes));

        let mut matched = 0_u32;
        for (word_idx, word_out) in out_words[..full_words].iter_mut().enumerate() {
            let mut off = word_idx * word_bytes;
            let mut word = 0_u64;
            let mut shift = 0_usize;
            // Bounded: `group_lanes` is 8, 16, 32, or 64 (divides 64).
            while shift < 64 {
                let v0: V =
                    V::ByteVector::from_slice(simd, &values[off..off + vec_bytes]).bitcast();
                let v1: V =
                    V::ByteVector::from_slice(simd, &values[off + vec_bytes..off + 2 * vec_bytes])
                        .bitcast();
                let v2: V = V::ByteVector::from_slice(
                    simd,
                    &values[off + 2 * vec_bytes..off + 3 * vec_bytes],
                )
                .bitcast();
                let v3: V = V::ByteVector::from_slice(
                    simd,
                    &values[off + 3 * vec_bytes..off + group_bytes],
                )
                .bitcast();
                let (m0, m1, m2, m3) = eval_4(v0, v1, v2, v3);
                word |= pack_4_masks(m0, m1, m2, m3) << shift;
                shift += group_lanes;
                off += group_bytes;
            }
            *word_out = word;
            matched += word.count_ones();
        }
        matched
    }

    /// Evaluates `op` over `full_words * 64` little-endian `N`-byte elements using native
    /// SIMD vectors `V`, returning the total number of matched elements.
    #[inline(always)]
    fn eval_op_blocks<S, V, const N: usize>(
        simd: S,
        values: &[u8],
        full_words: usize,
        op: CompareOp<V::Element>,
        in_values: &[V::Element],
        out_words: &mut [u64],
    ) -> u32
    where
        S: Simd,
        V: SimdBase<S>,
        V::ByteVector: SimdBase<S, Element = u8>,
        V::Mask: MaskNarrow<S>,
        <V::Mask as MaskNarrow<S>>::Narrowed: MaskNarrow<S>,
    {
        match op {
            CompareOp::Eq(lit) => {
                let target = V::splat(simd, lit);
                eval_blocks::<S, V, N>(simd, values, full_words, out_words, |v0, v1, v2, v3| {
                    (
                        v0.simd_eq(target),
                        v1.simd_eq(target),
                        v2.simd_eq(target),
                        v3.simd_eq(target),
                    )
                })
            }
            CompareOp::NotEq(lit) => {
                let target = V::splat(simd, lit);
                eval_blocks::<S, V, N>(simd, values, full_words, out_words, |v0, v1, v2, v3| {
                    (
                        v0.simd_ne(target),
                        v1.simd_ne(target),
                        v2.simd_ne(target),
                        v3.simd_ne(target),
                    )
                })
            }
            CompareOp::Lt(lit) => {
                let target = V::splat(simd, lit);
                eval_blocks::<S, V, N>(simd, values, full_words, out_words, |v0, v1, v2, v3| {
                    (
                        v0.simd_lt(target),
                        v1.simd_lt(target),
                        v2.simd_lt(target),
                        v3.simd_lt(target),
                    )
                })
            }
            CompareOp::LtEq(lit) => {
                let target = V::splat(simd, lit);
                eval_blocks::<S, V, N>(simd, values, full_words, out_words, |v0, v1, v2, v3| {
                    (
                        v0.simd_le(target),
                        v1.simd_le(target),
                        v2.simd_le(target),
                        v3.simd_le(target),
                    )
                })
            }
            CompareOp::Gt(lit) => {
                let target = V::splat(simd, lit);
                eval_blocks::<S, V, N>(simd, values, full_words, out_words, |v0, v1, v2, v3| {
                    (
                        v0.simd_gt(target),
                        v1.simd_gt(target),
                        v2.simd_gt(target),
                        v3.simd_gt(target),
                    )
                })
            }
            CompareOp::GtEq(lit) => {
                let target = V::splat(simd, lit);
                eval_blocks::<S, V, N>(simd, values, full_words, out_words, |v0, v1, v2, v3| {
                    (
                        v0.simd_ge(target),
                        v1.simd_ge(target),
                        v2.simd_ge(target),
                        v3.simd_ge(target),
                    )
                })
            }
            CompareOp::Between { low, high } => {
                let lo = V::splat(simd, low);
                let hi = V::splat(simd, high);
                eval_blocks::<S, V, N>(simd, values, full_words, out_words, |v0, v1, v2, v3| {
                    (
                        v0.simd_ge(lo) & v0.simd_le(hi),
                        v1.simd_ge(lo) & v1.simd_le(hi),
                        v2.simd_ge(lo) & v2.simd_le(hi),
                        v3.simd_ge(lo) & v3.simd_le(hi),
                    )
                })
            }
            CompareOp::In => {
                eval_blocks::<S, V, N>(simd, values, full_words, out_words, |v0, v1, v2, v3| {
                    let mut m0 = V::Mask::splat(simd, false);
                    let mut m1 = V::Mask::splat(simd, false);
                    let mut m2 = V::Mask::splat(simd, false);
                    let mut m3 = V::Mask::splat(simd, false);
                    for &lit in in_values {
                        let target = V::splat(simd, lit);
                        m0 |= v0.simd_eq(target);
                        m1 |= v1.simd_eq(target);
                        m2 |= v2.simd_eq(target);
                        m3 |= v3.simd_eq(target);
                    }
                    (m0, m1, m2, m3)
                })
            }
        }
    }

    #[inline]
    pub(super) fn should_use_simd<T: Copy>(count: u32, op: CompareOp<T>, in_values: &[T]) -> bool {
        count >= 64 && (!matches!(op, CompareOp::In) || in_values.len() <= SIMD_IN_MAX_LEN)
    }

    macro_rules! define_dispatch {
        ($fn_name:ident, $elem:ty, $vec_ty:ident, $width:literal) => {
            pub(super) fn $fn_name(
                values: &[u8],
                full_words: usize,
                op: CompareOp<$elem>,
                in_values: &[$elem],
                out_words: &mut [u64],
            ) -> u32 {
                #[inline(always)]
                fn run<S: Simd>(
                    simd: S,
                    values: &[u8],
                    full_words: usize,
                    op: CompareOp<$elem>,
                    in_values: &[$elem],
                    out_words: &mut [u64],
                ) -> u32 {
                    eval_op_blocks::<S, S::$vec_ty, $width>(
                        simd,
                        values,
                        full_words,
                        op,
                        in_values,
                        out_words,
                    )
                }

                dispatch!(Level::new(), simd => run(simd, values, full_words, op, in_values, out_words))
            }
        };
    }

    define_dispatch!(eval_i32_blocks, i32, i32s, 4);
    define_dispatch!(eval_u32_blocks, u32, u32s, 4);
    define_dispatch!(eval_i64_blocks, i64, i64s, 8);
    define_dispatch!(eval_u64_blocks, u64, u64s, 8);
    define_dispatch!(eval_f32_blocks, f32, f32s, 4);
    define_dispatch!(eval_f64_blocks, f64, f64s, 8);
}

/// Prepares a value predicate for `order` and `stored_form` into a [`PreparedKind`],
/// populating `in_scratch` for `Predicate::In`.
fn prepare_value_kind<'a>(
    predicate: &Predicate<'a>,
    order: CompareOrder,
    stored_form: StoredForm,
    in_scratch: &mut InScratch,
) -> Result<PreparedKind<'a>, ReadError> {
    let err = |v| type_mismatch(order, stored_form, v);
    Ok(match order {
        CompareOrder::Boolean => prepare_boolean_kind(predicate, err)?,
        CompareOrder::SignedInt8
        | CompareOrder::UnsignedInt8
        | CompareOrder::SignedInt16
        | CompareOrder::UnsignedInt16
        | CompareOrder::SignedInt32
        | CompareOrder::UnsignedInt32
        | CompareOrder::SignedInt64
        | CompareOrder::UnsignedInt64 => prepare_int_kind(predicate, order, in_scratch, err)?,
        CompareOrder::Float => wrap_fixed_op(
            prepare_fixed_op(
                predicate,
                &mut in_scratch.f32s,
                extract_f32,
                err,
                f32::is_nan,
                normalize_f32,
                f32::total_cmp,
            )?,
            FixedCompare::Float,
        ),
        CompareOrder::Double => wrap_fixed_op(
            prepare_fixed_op(
                predicate,
                &mut in_scratch.f64s,
                extract_f64,
                err,
                f64::is_nan,
                normalize_f64,
                f64::total_cmp,
            )?,
            FixedCompare::Double,
        ),
        CompareOrder::Int96Nanos => wrap_fixed_op(
            prepare_ord_op(predicate, &mut in_scratch.i64s, extract_int96_nanos, err)?,
            FixedCompare::Int96Nanos,
        ),
        CompareOrder::Float16 => wrap_fixed_op(
            prepare_fixed_op(
                predicate,
                &mut in_scratch.f16s,
                extract_f16,
                err,
                Float16::is_nan,
                Float16::normalize_zero,
                |a, b| a.total_cmp(*b),
            )?,
            FixedCompare::Float16,
        ),
        CompareOrder::Bytes => {
            prepare_bytes_kind(predicate, stored_form, &mut in_scratch.byte_indices, err)?
        }
        CompareOrder::Decimal128 => wrap_fixed_op(
            prepare_ord_op(
                predicate,
                &mut in_scratch.i128s,
                |v| {
                    let bytes = extract_bytes_for_form(v, stored_form, Some(16))?;
                    Some(i128::from_le_bytes(convert_decimal_at_128(
                        bytes,
                        0,
                        bytes.len(),
                    )))
                },
                err,
            )?,
            FixedCompare::Decimal128,
        ),
        CompareOrder::Decimal256 => wrap_fixed_op(
            prepare_ord_op(
                predicate,
                &mut in_scratch.d256s,
                |v| {
                    let bytes = extract_bytes_for_form(v, stored_form, Some(32))?;
                    Some(Decimal256Key::from_le_bytes(convert_decimal_at_256(
                        bytes,
                        0,
                        bytes.len(),
                    )))
                },
                err,
            )?,
            FixedCompare::Decimal256,
        ),
    })
}

/// Prepares an 8-, 16-, 32-, or 64-bit signed/unsigned integer predicate.
fn prepare_int_kind<'a>(
    predicate: &Predicate<'a>,
    order: CompareOrder,
    in_scratch: &mut InScratch,
    err: impl Fn(Value<'a>) -> ReadError,
) -> Result<PreparedKind<'a>, ReadError> {
    Ok(match order {
        CompareOrder::SignedInt8 => wrap_fixed_op(
            prepare_ord_op(predicate, &mut in_scratch.i32s, extract_i32, err)?,
            FixedCompare::SignedInt8,
        ),
        CompareOrder::UnsignedInt8 => wrap_fixed_op(
            prepare_ord_op(predicate, &mut in_scratch.u32s, extract_u32, err)?,
            FixedCompare::UnsignedInt8,
        ),
        CompareOrder::SignedInt16 => wrap_fixed_op(
            prepare_ord_op(predicate, &mut in_scratch.i32s, extract_i32, err)?,
            FixedCompare::SignedInt16,
        ),
        CompareOrder::UnsignedInt16 => wrap_fixed_op(
            prepare_ord_op(predicate, &mut in_scratch.u32s, extract_u32, err)?,
            FixedCompare::UnsignedInt16,
        ),
        CompareOrder::SignedInt32 => wrap_fixed_op(
            prepare_ord_op(predicate, &mut in_scratch.i32s, extract_i32, err)?,
            FixedCompare::SignedInt32,
        ),
        CompareOrder::UnsignedInt32 => wrap_fixed_op(
            prepare_ord_op(predicate, &mut in_scratch.u32s, extract_u32, err)?,
            FixedCompare::UnsignedInt32,
        ),
        CompareOrder::SignedInt64 => wrap_fixed_op(
            prepare_ord_op(predicate, &mut in_scratch.i64s, extract_i64, err)?,
            FixedCompare::SignedInt64,
        ),
        CompareOrder::UnsignedInt64 => wrap_fixed_op(
            prepare_ord_op(predicate, &mut in_scratch.u64s, extract_u64, err)?,
            FixedCompare::UnsignedInt64,
        ),
        _ => unreachable!(),
    })
}

/// Folds any `BOOLEAN` value predicate into its 2-bit truth table (`AlwaysFalse`,
/// `IsNotNull`, or `Boolean(target)`).
fn prepare_boolean_kind<'a>(
    predicate: &Predicate<'a>,
    err: impl Fn(Value<'a>) -> ReadError,
) -> Result<PreparedKind<'a>, ReadError> {
    let parse = |v| extract_bool(v).ok_or_else(|| err(v));
    let (m_false, m_true) = match *predicate {
        Predicate::IsNull | Predicate::IsNotNull => {
            debug_assert!(false, "null predicates handled before prepare_boolean_kind");
            (false, false)
        }
        Predicate::Eq(v) => {
            let lit = parse(v)?;
            (!lit, lit)
        }
        Predicate::NotEq(v) => {
            let lit = parse(v)?;
            (lit, !lit)
        }
        Predicate::Lt(v) => {
            let lit = parse(v)?;
            (lit, false)
        }
        Predicate::LtEq(v) => {
            let lit = parse(v)?;
            (true, lit)
        }
        Predicate::Gt(v) => {
            let lit = parse(v)?;
            (false, !lit)
        }
        Predicate::GtEq(v) => {
            let lit = parse(v)?;
            (!lit, true)
        }
        Predicate::Between { low, high } => {
            let low = parse(low)?;
            let high = parse(high)?;
            if low && !high {
                (false, false)
            } else {
                (!low, high)
            }
        }
        Predicate::In(values) => {
            let mut has_false = false;
            let mut has_true = false;
            for &v in values {
                if parse(v)? {
                    has_true = true;
                } else {
                    has_false = true;
                }
            }
            (has_false, has_true)
        }
        Predicate::StartsWith { .. }
        | Predicate::EndsWith { .. }
        | Predicate::Contains { .. }
        | Predicate::Like { .. }
        | Predicate::EqIgnoreAsciiCase(_)
        | Predicate::NotEqIgnoreAsciiCase(_)
        | Predicate::InIgnoreAsciiCase(_) => {
            return Err(err(Value::ByteArray(&[])));
        }
    };
    Ok(match (m_false, m_true) {
        (false, false) => PreparedKind::AlwaysFalse,
        (true, true) => PreparedKind::IsNotNull,
        (false, true) => PreparedKind::Boolean(true),
        (true, false) => PreparedKind::Boolean(false),
    })
}

/// Evaluates `count` fixed-width `N`-byte values using the SIMD block path on
/// little-endian targets when eligible, finishing any `< 64`-element tail via `eval_scalar`.
#[inline]
fn eval_with_simd_fallback<const N: usize, T: Copy>(
    values: &[u8],
    count: u32,
    op: CompareOp<T>,
    in_values: &[T],
    out_words: &mut [u64],
    #[cfg_attr(not(target_endian = "little"), expect(unused_variables))] eval_simd: fn(
        &[u8],
        usize,
        CompareOp<T>,
        &[T],
        &mut [u64],
    ) -> u32,
    eval_scalar: impl FnOnce(&[u8], u32, &mut [u64]) -> u32,
) -> u32 {
    #[cfg(target_endian = "little")]
    if simd_eval::should_use_simd(count, op, in_values) {
        let full_words = (count as usize) / 64;
        let tail_count = count - (full_words * 64) as u32;
        let mut matched = eval_simd(values, full_words, op, in_values, out_words);
        if tail_count > 0 {
            matched += eval_scalar(
                &values[full_words * 64 * N..],
                tail_count,
                &mut out_words[full_words..],
            );
        }
        return matched;
    }
    eval_scalar(values, count, out_words)
}

#[inline]
fn eval_f32_scalar(
    values: &[u8],
    count: u32,
    op: CompareOp<f32>,
    in_values: &[f32],
    out_words: &mut [u64],
) -> u32 {
    eval_fixed_chunks::<4, _>(
        values,
        count,
        op,
        in_values,
        f32::from_le_bytes,
        f32::is_nan,
        normalize_f32,
        f32::total_cmp,
        out_words,
    )
}

#[inline]
fn eval_f64_scalar(
    values: &[u8],
    count: u32,
    op: CompareOp<f64>,
    in_values: &[f64],
    out_words: &mut [u64],
) -> u32 {
    eval_fixed_chunks::<8, _>(
        values,
        count,
        op,
        in_values,
        f64::from_le_bytes,
        f64::is_nan,
        normalize_f64,
        f64::total_cmp,
        out_words,
    )
}

#[inline]
fn eval_narrow_int_to_words(
    fixed: FixedCompare,
    values: &[u8],
    count: u32,
    in_scratch: &InScratch,
    out_words: &mut [u64],
) -> u32 {
    match fixed {
        FixedCompare::SignedInt8(op) => eval_ord_chunks::<1, _>(
            values,
            count,
            op,
            &in_scratch.i32s,
            |b| i32::from(i8::from_le_bytes(b)),
            out_words,
        ),
        FixedCompare::UnsignedInt8(op) => eval_ord_chunks::<1, _>(
            values,
            count,
            op,
            &in_scratch.u32s,
            |b| u32::from(u8::from_le_bytes(b)),
            out_words,
        ),
        FixedCompare::SignedInt16(op) => eval_ord_chunks::<2, _>(
            values,
            count,
            op,
            &in_scratch.i32s,
            |b| i32::from(i16::from_le_bytes(b)),
            out_words,
        ),
        FixedCompare::UnsignedInt16(op) => eval_ord_chunks::<2, _>(
            values,
            count,
            op,
            &in_scratch.u32s,
            |b| u32::from(u16::from_le_bytes(b)),
            out_words,
        ),
        _ => unreachable!(),
    }
}

/// Evaluates any fixed-width numeric / decimal / `INT96` [`FixedCompare`] over `count`
/// decoded values in `values`, packing LSB-first match bits into `out_words`.
fn eval_fixed_kind_to_words(
    fixed: FixedCompare,
    values: &[u8],
    count: u32,
    in_scratch: &InScratch,
    out_words: &mut [u64],
) -> u32 {
    match fixed {
        FixedCompare::SignedInt8(_)
        | FixedCompare::UnsignedInt8(_)
        | FixedCompare::SignedInt16(_)
        | FixedCompare::UnsignedInt16(_) => {
            eval_narrow_int_to_words(fixed, values, count, in_scratch, out_words)
        }
        FixedCompare::SignedInt32(op) => eval_with_simd_fallback::<4, _>(
            values,
            count,
            op,
            &in_scratch.i32s,
            out_words,
            simd_eval::eval_i32_blocks,
            |v, n, w| eval_ord_chunks::<4, _>(v, n, op, &in_scratch.i32s, i32::from_le_bytes, w),
        ),
        FixedCompare::UnsignedInt32(op) => eval_with_simd_fallback::<4, _>(
            values,
            count,
            op,
            &in_scratch.u32s,
            out_words,
            simd_eval::eval_u32_blocks,
            |v, n, w| eval_ord_chunks::<4, _>(v, n, op, &in_scratch.u32s, u32::from_le_bytes, w),
        ),
        FixedCompare::SignedInt64(op) | FixedCompare::Int96Nanos(op) => eval_with_simd_fallback::<
            8,
            _,
        >(
            values,
            count,
            op,
            &in_scratch.i64s,
            out_words,
            simd_eval::eval_i64_blocks,
            |v, n, w| eval_ord_chunks::<8, _>(v, n, op, &in_scratch.i64s, i64::from_le_bytes, w),
        ),
        FixedCompare::UnsignedInt64(op) => eval_with_simd_fallback::<8, _>(
            values,
            count,
            op,
            &in_scratch.u64s,
            out_words,
            simd_eval::eval_u64_blocks,
            |v, n, w| eval_ord_chunks::<8, _>(v, n, op, &in_scratch.u64s, u64::from_le_bytes, w),
        ),
        FixedCompare::Float(op) => eval_with_simd_fallback::<4, _>(
            values,
            count,
            op,
            &in_scratch.f32s,
            out_words,
            simd_eval::eval_f32_blocks,
            |v, n, w| eval_f32_scalar(v, n, op, &in_scratch.f32s, w),
        ),
        FixedCompare::Double(op) => eval_with_simd_fallback::<8, _>(
            values,
            count,
            op,
            &in_scratch.f64s,
            out_words,
            simd_eval::eval_f64_blocks,
            |v, n, w| eval_f64_scalar(v, n, op, &in_scratch.f64s, w),
        ),
        FixedCompare::Float16(op) => eval_fixed_chunks::<2, _>(
            values,
            count,
            op,
            &in_scratch.f16s,
            Float16::from_le_bytes,
            Float16::is_nan,
            Float16::normalize_zero,
            |a, b| a.total_cmp(*b),
            out_words,
        ),
        FixedCompare::Decimal128(op) => eval_ord_chunks::<16, _>(
            values,
            count,
            op,
            &in_scratch.i128s,
            i128::from_le_bytes,
            out_words,
        ),
        FixedCompare::Decimal256(op) => eval_ord_chunks::<32, _>(
            values,
            count,
            op,
            &in_scratch.d256s,
            Decimal256Key::from_le_bytes,
            out_words,
        ),
    }
}

/// Decoded fixed-width dictionary entry size for numeric / decimal / `INT96` comparisons.
const fn fixed_kind_width(fixed: FixedCompare) -> ValueWidth {
    match fixed {
        FixedCompare::SignedInt8(_) | FixedCompare::UnsignedInt8(_) => WIDTH_ONE,
        FixedCompare::SignedInt16(_)
        | FixedCompare::UnsignedInt16(_)
        | FixedCompare::Float16(_) => WIDTH_TWO,
        FixedCompare::SignedInt32(_) | FixedCompare::UnsignedInt32(_) | FixedCompare::Float(_) => {
            WIDTH_FOUR
        }
        FixedCompare::SignedInt64(_)
        | FixedCompare::UnsignedInt64(_)
        | FixedCompare::Double(_)
        | FixedCompare::Int96Nanos(_) => WIDTH_EIGHT,
        FixedCompare::Decimal128(_) => WIDTH_SIXTEEN,
        FixedCompare::Decimal256(_) => WIDTH_THIRTY_TWO,
    }
}

impl<'a> PreparedPredicate<'a> {
    /// Validates and prepares `predicate` once for a column with `order`, `stored_form`,
    /// and `leaf_nullable`, populating `in_scratch` for `Predicate::In`.
    pub(super) fn new(
        predicate: &Predicate<'a>,
        order: CompareOrder,
        stored_form: StoredForm,
        leaf_nullable: bool,
        in_scratch: &mut InScratch,
    ) -> Result<Self, ReadError> {
        let kind = match *predicate {
            Predicate::IsNull => {
                if leaf_nullable {
                    PreparedKind::IsNull
                } else {
                    PreparedKind::AlwaysFalse
                }
            }
            Predicate::IsNotNull => PreparedKind::IsNotNull,
            Predicate::Eq(_)
            | Predicate::NotEq(_)
            | Predicate::Lt(_)
            | Predicate::LtEq(_)
            | Predicate::Gt(_)
            | Predicate::GtEq(_)
            | Predicate::Between { .. }
            | Predicate::In(_)
            | Predicate::StartsWith { .. }
            | Predicate::EndsWith { .. }
            | Predicate::Contains { .. }
            | Predicate::Like { .. }
            | Predicate::EqIgnoreAsciiCase(_)
            | Predicate::NotEqIgnoreAsciiCase(_)
            | Predicate::InIgnoreAsciiCase(_) => {
                prepare_value_kind(predicate, order, stored_form, in_scratch)?
            }
        };
        Ok(Self(kind))
    }

    /// Extracts a non-`In` `f32` comparison operator when this predicate targets `FLOAT`.
    #[inline]
    pub(in crate::column) const fn as_float_compare_op(&self) -> Option<FloatCompareOp<f32>> {
        let PreparedKind::Fixed(FixedCompare::Float(op)) = self.0 else {
            return None;
        };
        match op {
            CompareOp::Eq(v) => Some(FloatCompareOp::Eq(v)),
            CompareOp::NotEq(v) => Some(FloatCompareOp::NotEq(v)),
            CompareOp::Lt(v) => Some(FloatCompareOp::Lt(v)),
            CompareOp::LtEq(v) => Some(FloatCompareOp::LtEq(v)),
            CompareOp::Gt(v) => Some(FloatCompareOp::Gt(v)),
            CompareOp::GtEq(v) => Some(FloatCompareOp::GtEq(v)),
            CompareOp::Between { low, high } => Some(FloatCompareOp::Between { low, high }),
            CompareOp::In => None,
        }
    }

    /// Extracts a non-`In` `f64` comparison operator when this predicate targets `DOUBLE`.
    #[inline]
    pub(in crate::column) const fn as_double_compare_op(&self) -> Option<FloatCompareOp<f64>> {
        let PreparedKind::Fixed(FixedCompare::Double(op)) = self.0 else {
            return None;
        };
        match op {
            CompareOp::Eq(v) => Some(FloatCompareOp::Eq(v)),
            CompareOp::NotEq(v) => Some(FloatCompareOp::NotEq(v)),
            CompareOp::Lt(v) => Some(FloatCompareOp::Lt(v)),
            CompareOp::LtEq(v) => Some(FloatCompareOp::LtEq(v)),
            CompareOp::Gt(v) => Some(FloatCompareOp::Gt(v)),
            CompareOp::GtEq(v) => Some(FloatCompareOp::GtEq(v)),
            CompareOp::Between { low, high } => Some(FloatCompareOp::Between { low, high }),
            CompareOp::In => None,
        }
    }

    /// High-level dispatch category for page-level fast paths.
    #[inline]
    pub(super) const fn kind(&self) -> FilterKind {
        match self.0 {
            PreparedKind::AlwaysFalse => FilterKind::AlwaysFalse,
            PreparedKind::IsNull => FilterKind::IsNull,
            PreparedKind::IsNotNull => FilterKind::IsNotNull,
            PreparedKind::Boolean(target) => FilterKind::Boolean(target),
            PreparedKind::Bytes(_) | PreparedKind::Fixed(_) => FilterKind::Values,
        }
    }

    /// Static [`PushdownCapabilities`] an encoding must advertise to evaluate this
    /// predicate via encoded pushdown instead of materialized block evaluation.
    #[inline]
    pub(super) const fn required_capabilities(&self) -> PushdownCapabilities {
        match self.0 {
            PreparedKind::AlwaysFalse | PreparedKind::IsNull | PreparedKind::IsNotNull => {
                PushdownCapabilities::NONE
            }
            PreparedKind::Boolean(_) => PushdownCapabilities::DIRECT_COMPARE,
            PreparedKind::Fixed(fixed) => {
                if matches!(
                    fixed,
                    FixedCompare::SignedInt8(CompareOp::In)
                        | FixedCompare::UnsignedInt8(CompareOp::In)
                        | FixedCompare::SignedInt16(CompareOp::In)
                        | FixedCompare::UnsignedInt16(CompareOp::In)
                        | FixedCompare::SignedInt32(CompareOp::In)
                        | FixedCompare::UnsignedInt32(CompareOp::In)
                        | FixedCompare::SignedInt64(CompareOp::In)
                        | FixedCompare::UnsignedInt64(CompareOp::In)
                        | FixedCompare::Float(CompareOp::In)
                        | FixedCompare::Double(CompareOp::In)
                        | FixedCompare::Float16(CompareOp::In)
                        | FixedCompare::Decimal128(CompareOp::In)
                        | FixedCompare::Decimal256(CompareOp::In)
                        | FixedCompare::Int96Nanos(CompareOp::In)
                ) {
                    PushdownCapabilities::DIRECT_IN
                } else {
                    PushdownCapabilities::DIRECT_COMPARE
                }
            }
            PreparedKind::Bytes(op) => match op {
                BytesCompare::Eq(_)
                | BytesCompare::NotEq(_)
                | BytesCompare::Lt(_)
                | BytesCompare::LtEq(_)
                | BytesCompare::Gt(_)
                | BytesCompare::GtEq(_)
                | BytesCompare::Between { .. } => PushdownCapabilities::DIRECT_COMPARE,
                BytesCompare::In(_) => PushdownCapabilities::DIRECT_IN,
                BytesCompare::StartsWith {
                    ignore_ascii_case, ..
                }
                | BytesCompare::EndsWith {
                    ignore_ascii_case, ..
                }
                | BytesCompare::Contains {
                    ignore_ascii_case, ..
                }
                | BytesCompare::Like {
                    ignore_ascii_case, ..
                } => {
                    if ignore_ascii_case {
                        PushdownCapabilities::STRING_PATTERN
                            .union(PushdownCapabilities::IGNORE_ASCII_CASE)
                    } else {
                        PushdownCapabilities::STRING_PATTERN
                    }
                }
                BytesCompare::EqIgnoreAsciiCase(_) | BytesCompare::NotEqIgnoreAsciiCase(_) => {
                    PushdownCapabilities::DIRECT_COMPARE
                        .union(PushdownCapabilities::IGNORE_ASCII_CASE)
                }
                BytesCompare::InIgnoreAsciiCase(_) => {
                    PushdownCapabilities::DIRECT_IN.union(PushdownCapabilities::IGNORE_ASCII_CASE)
                }
            },
        }
    }

    /// Evaluates this predicate over every entry of `dictionary` into `out_bits`,
    /// returning whether zero, all, one, or multiple entries matched.
    pub(super) fn eval_dictionary(
        &self,
        dictionary: &DictionaryBuffer,
        stored_form: StoredForm,
        in_scratch: &InScratch,
        out_bits: &mut Vec<u64>,
    ) -> DictionaryMatchSummary {
        let count = dictionary.entry_count();
        if count == 0 {
            return DictionaryMatchSummary::AllFalse;
        }
        let word_count = (count as usize).div_ceil(64);
        if out_bits.len() < word_count {
            out_bits.resize(word_count, 0);
        }
        let out = &mut out_bits[..word_count];
        let matched = match self.0 {
            PreparedKind::AlwaysFalse | PreparedKind::IsNull => {
                return DictionaryMatchSummary::AllFalse;
            }
            PreparedKind::IsNotNull => return DictionaryMatchSummary::AllTrue,
            PreparedKind::Boolean(_) => {
                debug_assert!(false, "boolean column cannot have a dictionary");
                return DictionaryMatchSummary::AllFalse;
            }
            PreparedKind::Bytes(op) => match stored_form {
                StoredForm::ByteArray => {
                    let (bytes, entries) = dictionary.byte_array_values();
                    pack_matches(
                        entries.iter().copied(),
                        count,
                        |[start, len]| {
                            let s = start as usize;
                            let e = s + len as usize;
                            eval_bytes_op(op, &bytes[s..e], &in_scratch.byte_indices)
                        },
                        out,
                    )
                }
                StoredForm::Fixed(width) => {
                    let raw = dictionary.fixed_values(width);
                    pack_matches(
                        raw.chunks_exact(width.bytes_usize()),
                        count,
                        |slice| eval_bytes_op(op, slice, &in_scratch.byte_indices),
                        out,
                    )
                }
                StoredForm::Bits => 0,
            },
            PreparedKind::Fixed(fixed) => {
                let width = fixed_kind_width(fixed);
                eval_fixed_kind_to_words(
                    fixed,
                    dictionary.fixed_values(width),
                    count,
                    in_scratch,
                    out,
                )
            }
        };
        if matched == 0 {
            DictionaryMatchSummary::AllFalse
        } else if matched == count {
            DictionaryMatchSummary::AllTrue
        } else if matched == 1 {
            let code = out
                .iter()
                .enumerate()
                .find_map(|(word_index, &word)| {
                    (word != 0).then_some((word_index as u32) * 64 + word.trailing_zeros())
                })
                .unwrap_or(0);
            DictionaryMatchSummary::SingleCode { code }
        } else {
            DictionaryMatchSummary::Bitset
        }
    }

    /// Evaluates this value predicate over `row_count` (`<= 256`) staged rows in
    /// `values` (and `offsets` for `BYTE_ARRAY`) into `out_mask`.
    pub(super) fn eval_staged_block(
        &self,
        values: &[u8],
        offsets: &[u8],
        row_count: u32,
        stored_form: StoredForm,
        in_scratch: &InScratch,
        out_mask: &mut [u8; 32],
    ) {
        debug_assert!(row_count <= 256);
        let byte_count = (row_count as usize).div_ceil(8);
        let word_count = (row_count as usize).div_ceil(64);
        let mut words = [0_u64; 4];
        match self.0 {
            PreparedKind::AlwaysFalse | PreparedKind::IsNull => {
                out_mask[..byte_count].fill(0);
                return;
            }
            PreparedKind::IsNotNull => {
                out_mask[..byte_count].fill(0xFF);
                return;
            }
            PreparedKind::Boolean(target) => {
                if target {
                    out_mask[..byte_count].copy_from_slice(&values[..byte_count]);
                } else {
                    for (dst, &src) in out_mask[..byte_count].iter_mut().zip(&values[..byte_count])
                    {
                        *dst = !src;
                    }
                }
                return;
            }
            PreparedKind::Bytes(op) => match stored_form {
                StoredForm::ByteArray => {
                    let (offset_chunks, _) = offsets.as_chunks::<4>();
                    pack_matches(
                        offset_chunks.windows(2).take(row_count as usize),
                        row_count,
                        |pair| {
                            let start = i32::from_le_bytes(pair[0]).cast_unsigned() as usize;
                            let end = i32::from_le_bytes(pair[1]).cast_unsigned() as usize;
                            eval_bytes_op(op, &values[start..end], &in_scratch.byte_indices)
                        },
                        &mut words[..word_count],
                    );
                }
                StoredForm::Fixed(width) => {
                    pack_matches(
                        values
                            .chunks_exact(width.bytes_usize())
                            .take(row_count as usize),
                        row_count,
                        |slice| eval_bytes_op(op, slice, &in_scratch.byte_indices),
                        &mut words[..word_count],
                    );
                }
                StoredForm::Bits => {}
            },
            PreparedKind::Fixed(fixed) => {
                eval_fixed_kind_to_words(
                    fixed,
                    values,
                    row_count,
                    in_scratch,
                    &mut words[..word_count],
                );
            }
        }
        for (dst, word) in out_mask.as_chunks_mut::<8>().0.iter_mut().zip(words) {
            *dst = word.to_le_bytes();
        }
    }
}

/// Returns whether dictionary entry `index` matched in `dict_match_bits`.
#[inline]
pub(super) fn dict_match_bit(dict_match_bits: &[u64], index: u32) -> bool {
    let idx = index as usize;
    ((dict_match_bits[idx >> 6] >> (idx & 63)) & 1) != 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_fixed_matches_scalar_all_ops_and_tails() {
        for count in [0_u32, 1, 7, 63, 64, 65, 127, 128, 129, 256] {
            let word_count = (count as usize).div_ceil(64);

            // Signed i32: all ops + small/boundary/large In.
            let i32_vals: Vec<i32> = (0..count.cast_signed())
                .map(|i| (i * 17 - 900) % 500)
                .collect();
            let i32_bytes: Vec<u8> = i32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let scratch = InScratch {
                i32s: vec![-100, -17, 0, 17, 42, 100, 250, 499],
                f64s: vec![f64::NEG_INFINITY, -10.0, 0.0, 5.5, f64::INFINITY],
                ..InScratch::default()
            };
            for op in [
                CompareOp::Eq(17),
                CompareOp::NotEq(17),
                CompareOp::Lt(0),
                CompareOp::LtEq(0),
                CompareOp::Gt(100),
                CompareOp::GtEq(100),
                CompareOp::Between {
                    low: -50,
                    high: 150,
                },
                CompareOp::In,
            ] {
                let mut simd_words = vec![0_u64; word_count];
                let mut scalar_words = vec![0_u64; word_count];
                let simd_n = eval_fixed_kind_to_words(
                    FixedCompare::SignedInt32(op),
                    &i32_bytes,
                    count,
                    &scratch,
                    &mut simd_words,
                );
                let scalar_n = eval_ord_chunks::<4, _>(
                    &i32_bytes,
                    count,
                    op,
                    &scratch.i32s,
                    i32::from_le_bytes,
                    &mut scalar_words,
                );
                assert_eq!(simd_n, scalar_n, "i32 count={count} op={op:?}");
                assert_eq!(simd_words, scalar_words, "i32 count={count} op={op:?}");
            }

            // f64 with NaN, -0.0, +0.0, infinities.
            let f64_vals: Vec<f64> = (0..count)
                .map(|i| match i % 7 {
                    0 => f64::NAN,
                    1 => -0.0,
                    2 => 0.0,
                    3 => f64::NEG_INFINITY,
                    4 => f64::INFINITY,
                    _ => f64::from(i) * 0.5 - 20.0,
                })
                .collect();
            let f64_bytes: Vec<u8> = f64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            for op in [
                CompareOp::Eq(0.0),
                CompareOp::NotEq(0.0),
                CompareOp::Lt(0.0),
                CompareOp::LtEq(0.0),
                CompareOp::Gt(0.0),
                CompareOp::GtEq(0.0),
                CompareOp::Between {
                    low: -10.0,
                    high: 10.0,
                },
                CompareOp::In,
            ] {
                let mut simd_words = vec![0_u64; word_count];
                let mut scalar_words = vec![0_u64; word_count];
                let simd_n = eval_fixed_kind_to_words(
                    FixedCompare::Double(op),
                    &f64_bytes,
                    count,
                    &scratch,
                    &mut simd_words,
                );
                let scalar_n = eval_fixed_chunks::<8, _>(
                    &f64_bytes,
                    count,
                    op,
                    &scratch.f64s,
                    f64::from_le_bytes,
                    f64::is_nan,
                    normalize_f64,
                    f64::total_cmp,
                    &mut scalar_words,
                );
                assert_eq!(simd_n, scalar_n, "f64 count={count} op={op:?}");
                assert_eq!(simd_words, scalar_words, "f64 count={count} op={op:?}");
            }
        }
    }
}
