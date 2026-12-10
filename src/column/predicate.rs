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
use crate::encoding::{ValueWidth, WIDTH_EIGHT, WIDTH_FOUR, WIDTH_SIXTEEN, WIDTH_THIRTY_TWO};
use crate::errors::ReadError;
use crate::pruning::{Predicate, Value};
use crate::types::PhysicalType;

/// Stored byte width of IEEE 754 `FLOAT16`.
const WIDTH_TWO: ValueWidth = match ValueWidth::new(2) {
    Some(w) => w,
    None => unreachable!(),
};

/// `is_nan` callback for non-floating-point types.
#[inline]
fn never_nan<T>(_: T) -> bool {
    false
}

/// Summary of evaluating a [`PreparedPredicate`] across all entries of a loaded
/// dictionary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DictMatchSummary {
    /// Zero dictionary entries match; every dictionary-encoded page can be cleared
    /// without fetching or decompressing its body.
    AllFalse,
    /// Every dictionary entry matches; dictionary-encoded pages reduce to `IsNotNull`.
    AllTrue,
    /// Some dictionary entries match and some do not; look up each index in the bitset.
    Mixed,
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

/// IEEE 754 binary16 bit pattern with IEEE 754 / SQL partial ordering (`-0.0 == +0.0`,
/// `NaN` unordered).
#[derive(Debug, Clone, Copy)]
struct F16(u16);

impl F16 {
    #[inline]
    const fn is_nan(self) -> bool {
        (self.0 & 0x7C00) == 0x7C00 && (self.0 & 0x03FF) != 0
    }

    #[inline]
    const fn is_zero(self) -> bool {
        self.0.trailing_zeros() >= 15
    }

    #[inline]
    const fn total_order_key(self) -> i16 {
        let mut signed = self.0.cast_signed();
        signed ^= ((signed >> 15).cast_unsigned() >> 1).cast_signed();
        signed
    }
}

impl PartialEq for F16 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        if self.is_nan() || other.is_nan() {
            return false;
        }
        (self.is_zero() && other.is_zero()) || self.0 == other.0
    }
}

impl PartialOrd for F16 {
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

/// Value comparison operator over already-validated literals of type `T`.
#[derive(Debug, Clone, Copy)]
enum CompareOp<'a, T> {
    Eq(T),
    NotEq(T),
    Lt(T),
    LtEq(T),
    Gt(T),
    GtEq(T),
    Between { low: T, high: T },
    In(&'a [Value<'a>]),
}

/// Outcome of preparing a value predicate for a specific column type.
enum PreparedOp<'a, T> {
    AlwaysFalse,
    IsNotNull,
    Op(CompareOp<'a, T>),
}

/// Internal typed representation of a [`PreparedPredicate`].
#[derive(Debug, Clone, Copy)]
enum PreparedKind<'a> {
    AlwaysFalse,
    IsNull,
    IsNotNull,
    Boolean(bool),
    SignedInt32(CompareOp<'a, i32>),
    UnsignedInt32(CompareOp<'a, u32>),
    SignedInt64(CompareOp<'a, i64>),
    UnsignedInt64(CompareOp<'a, u64>),
    Float(CompareOp<'a, f32>),
    Double(CompareOp<'a, f64>),
    Float16(CompareOp<'a, F16>),
    Bytes(CompareOp<'a, &'a [u8]>),
    Decimal128(CompareOp<'a, i128>),
    Decimal256(CompareOp<'a, Decimal256Key>),
    Int96Nanos(CompareOp<'a, i64>),
}

/// Validated, pre-decoded single-column predicate ready for fast per-page evaluation.
#[derive(Debug, Clone, Copy)]
pub(super) struct PreparedPredicate<'a>(PreparedKind<'a>);

/// Maps `(CompareOrder, StoredForm)` to the column's Parquet [`PhysicalType`] for
/// [`ReadError::PredicateTypeMismatch`] reporting.
const fn expected_physical_type(order: CompareOrder, stored_form: StoredForm) -> PhysicalType {
    match order {
        CompareOrder::Boolean => PhysicalType::Boolean,
        CompareOrder::SignedInt32 | CompareOrder::UnsignedInt32 => PhysicalType::Int32,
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

/// Validates and converts a [`Predicate`] into a [`PreparedOp`] using `extract` and
/// `is_nan`.
fn prepare_op<'a, T: Copy + PartialOrd>(
    predicate: &Predicate<'a>,
    extract: impl Fn(Value<'a>) -> Result<T, ReadError>,
    is_nan: impl Fn(T) -> bool,
) -> Result<PreparedOp<'a, T>, ReadError> {
    Ok(match *predicate {
        Predicate::IsNull | Predicate::IsNotNull => {
            debug_assert!(false, "null predicates handled before prepare_op");
            PreparedOp::AlwaysFalse
        }
        Predicate::Eq(v) => {
            let v = extract(v)?;
            if is_nan(v) {
                PreparedOp::AlwaysFalse
            } else {
                PreparedOp::Op(CompareOp::Eq(v))
            }
        }
        Predicate::NotEq(v) => {
            let v = extract(v)?;
            if is_nan(v) {
                PreparedOp::IsNotNull
            } else {
                PreparedOp::Op(CompareOp::NotEq(v))
            }
        }
        Predicate::Lt(v) => {
            let v = extract(v)?;
            if is_nan(v) {
                PreparedOp::AlwaysFalse
            } else {
                PreparedOp::Op(CompareOp::Lt(v))
            }
        }
        Predicate::LtEq(v) => {
            let v = extract(v)?;
            if is_nan(v) {
                PreparedOp::AlwaysFalse
            } else {
                PreparedOp::Op(CompareOp::LtEq(v))
            }
        }
        Predicate::Gt(v) => {
            let v = extract(v)?;
            if is_nan(v) {
                PreparedOp::AlwaysFalse
            } else {
                PreparedOp::Op(CompareOp::Gt(v))
            }
        }
        Predicate::GtEq(v) => {
            let v = extract(v)?;
            if is_nan(v) {
                PreparedOp::AlwaysFalse
            } else {
                PreparedOp::Op(CompareOp::GtEq(v))
            }
        }
        Predicate::Between { low, high } => {
            let low = extract(low)?;
            let high = extract(high)?;
            if is_nan(low) || is_nan(high) || low.partial_cmp(&high).is_none_or(Ordering::is_gt) {
                PreparedOp::AlwaysFalse
            } else {
                PreparedOp::Op(CompareOp::Between { low, high })
            }
        }
        Predicate::In(values) => {
            let mut non_nan_count = 0_usize;
            let mut last_non_nan = None;
            for &value in values {
                let decoded = extract(value)?;
                if !is_nan(decoded) {
                    non_nan_count += 1;
                    last_non_nan = Some(decoded);
                }
            }
            if non_nan_count == 0 {
                PreparedOp::AlwaysFalse
            } else if non_nan_count == 1
                && let Some(single) = last_non_nan
            {
                PreparedOp::Op(CompareOp::Eq(single))
            } else {
                PreparedOp::Op(CompareOp::In(values))
            }
        }
    })
}

/// Maps a [`PreparedOp`] into a [`PreparedKind`] using `wrap`.
#[inline]
fn wrap_op<'a, T>(
    op: PreparedOp<'a, T>,
    wrap: impl FnOnce(CompareOp<'a, T>) -> PreparedKind<'a>,
) -> PreparedKind<'a> {
    match op {
        PreparedOp::AlwaysFalse => PreparedKind::AlwaysFalse,
        PreparedOp::IsNotNull => PreparedKind::IsNotNull,
        PreparedOp::Op(compare_op) => wrap(compare_op),
    }
}

/// Extracts a byte slice matching `stored_form` (and bounded by `max_byte_array_len` for
/// `BYTE_ARRAY` decimals) from `value`.
#[inline]
fn extract_bytes_checked(
    value: Value<'_>,
    order: CompareOrder,
    stored_form: StoredForm,
    max_byte_array_len: Option<usize>,
) -> Result<&[u8], ReadError> {
    match (stored_form, value) {
        (StoredForm::ByteArray, Value::ByteArray(bytes)) => {
            if let Some(max_len) = max_byte_array_len
                && bytes.len() > max_len
            {
                return Err(type_mismatch(order, stored_form, value));
            }
            Ok(bytes)
        }
        (StoredForm::Fixed(width), Value::FixedLenByteArray(bytes))
            if bytes.len() == width.bytes_usize() =>
        {
            Ok(bytes)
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
        ) => Err(type_mismatch(order, stored_form, value)),
    }
}

/// Evaluates a single [`CompareOp`] against `value`, using `extract_in` only for
/// [`CompareOp::In`].
#[inline]
fn eval_op<T: Copy + PartialOrd>(
    op: CompareOp<'_, T>,
    value: T,
    extract_in: impl Fn(Value<'_>) -> T,
) -> bool {
    match op {
        CompareOp::Eq(lit) => value == lit,
        CompareOp::NotEq(lit) => value != lit,
        CompareOp::Lt(lit) => value < lit,
        CompareOp::LtEq(lit) => value <= lit,
        CompareOp::Gt(lit) => value > lit,
        CompareOp::GtEq(lit) => value >= lit,
        CompareOp::Between { low, high } => value >= low && value <= high,
        CompareOp::In(values) => values.iter().any(|&v| value == extract_in(v)),
    }
}

/// Evaluates a single [`CompareOp`] against a byte slice `value` (separate from
/// [`eval_op`] so `value`'s lifetime is independent of `op`'s literal lifetime).
#[inline]
fn eval_bytes_op(op: CompareOp<'_, &[u8]>, value: &[u8]) -> bool {
    match op {
        CompareOp::Eq(lit) => value == lit,
        CompareOp::NotEq(lit) => value != lit,
        CompareOp::Lt(lit) => value < lit,
        CompareOp::LtEq(lit) => value <= lit,
        CompareOp::Gt(lit) => value > lit,
        CompareOp::GtEq(lit) => value >= lit,
        CompareOp::Between { low, high } => value >= low && value <= high,
        CompareOp::In(values) => values.iter().any(|&v| value == extract_bytes_unchecked(v)),
    }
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
fn eval_fixed_chunks<const N: usize, T: Copy + PartialOrd>(
    values: &[u8],
    count: u32,
    op: CompareOp<'_, T>,
    decode: impl Fn([u8; N]) -> T,
    extract_in: impl Fn(Value<'_>) -> T,
    out_words: &mut [u64],
) -> u32 {
    let (chunks, _) = values.as_chunks::<N>();
    debug_assert!(chunks.len() >= count as usize);
    pack_matches(
        chunks[..count as usize].iter().copied(),
        count,
        |raw| eval_op(op, decode(raw), &extract_in),
        out_words,
    )
}

/// Prepares a value predicate for `order` and `stored_form` into a [`PreparedKind`].
fn prepare_value_kind<'a>(
    predicate: &Predicate<'a>,
    order: CompareOrder,
    stored_form: StoredForm,
) -> Result<PreparedKind<'a>, ReadError> {
    let err = |v| type_mismatch(order, stored_form, v);
    macro_rules! scalar {
        ($variant:ident, $pat:pat => $expr:expr, $is_nan:expr) => {
            wrap_op(
                prepare_op(
                    predicate,
                    |v| match v {
                        $pat => Ok($expr),
                        other => Err(err(other)),
                    },
                    $is_nan,
                )?,
                PreparedKind::$variant,
            )
        };
    }
    Ok(match order {
        CompareOrder::Boolean => prepare_boolean_kind(predicate, err)?,
        CompareOrder::SignedInt32 => scalar!(SignedInt32, Value::Int32(n) => n, never_nan),
        CompareOrder::UnsignedInt32 => {
            scalar!(UnsignedInt32, Value::Int32(n) => n.cast_unsigned(), never_nan)
        }
        CompareOrder::SignedInt64 => scalar!(SignedInt64, Value::Int64(n) => n, never_nan),
        CompareOrder::UnsignedInt64 => {
            scalar!(UnsignedInt64, Value::Int64(n) => n.cast_unsigned(), never_nan)
        }
        CompareOrder::Float => scalar!(Float, Value::Float(f) => f, f32::is_nan),
        CompareOrder::Double => scalar!(Double, Value::Double(f) => f, f64::is_nan),
        CompareOrder::Int96Nanos => {
            scalar!(Int96Nanos, Value::Int96(raw) => int96_nanoseconds(&raw), never_nan)
        }
        CompareOrder::Float16 => wrap_op(
            prepare_op(
                predicate,
                |v| {
                    let bytes = extract_bytes_checked(v, order, stored_form, None)?;
                    Ok(F16(u16::from_le_bytes([bytes[0], bytes[1]])))
                },
                F16::is_nan,
            )?,
            PreparedKind::Float16,
        ),
        CompareOrder::Bytes => wrap_op(
            prepare_op(
                predicate,
                |v| extract_bytes_checked(v, order, stored_form, None),
                never_nan,
            )?,
            PreparedKind::Bytes,
        ),
        CompareOrder::Decimal128 => wrap_op(
            prepare_op(
                predicate,
                |v| {
                    let bytes = extract_bytes_checked(v, order, stored_form, Some(16))?;
                    Ok(i128::from_le_bytes(convert_decimal_at_128(
                        bytes,
                        0,
                        bytes.len(),
                    )))
                },
                never_nan,
            )?,
            PreparedKind::Decimal128,
        ),
        CompareOrder::Decimal256 => wrap_op(
            prepare_op(
                predicate,
                |v| {
                    let bytes = extract_bytes_checked(v, order, stored_form, Some(32))?;
                    Ok(Decimal256Key::from_le_bytes(convert_decimal_at_256(
                        bytes,
                        0,
                        bytes.len(),
                    )))
                },
                never_nan,
            )?,
            PreparedKind::Decimal256,
        ),
    })
}

/// Folds any `BOOLEAN` value predicate into its 2-bit truth table (`AlwaysFalse`,
/// `IsNotNull`, or `Boolean(target)`).
fn prepare_boolean_kind<'a>(
    predicate: &Predicate<'a>,
    err: impl Fn(Value<'a>) -> ReadError,
) -> Result<PreparedKind<'a>, ReadError> {
    let op = prepare_op(
        predicate,
        |v| match v {
            Value::Boolean(b) => Ok(b),
            other => Err(err(other)),
        },
        never_nan,
    )?;
    Ok(match op {
        PreparedOp::AlwaysFalse => PreparedKind::AlwaysFalse,
        PreparedOp::IsNotNull => PreparedKind::IsNotNull,
        PreparedOp::Op(cmp) => {
            let m_false = eval_op(cmp, false, extract_bool_unchecked);
            let m_true = eval_op(cmp, true, extract_bool_unchecked);
            match (m_false, m_true) {
                (false, false) => PreparedKind::AlwaysFalse,
                (true, true) => PreparedKind::IsNotNull,
                (false, true) => PreparedKind::Boolean(true),
                (true, false) => PreparedKind::Boolean(false),
            }
        }
    })
}

/// Evaluates any fixed-width numeric / decimal / `INT96` [`PreparedKind`] over `count`
/// decoded values in `values`, packing LSB-first match bits into `out_words`.
fn eval_fixed_kind_to_words(
    kind: PreparedKind<'_>,
    values: &[u8],
    count: u32,
    out_words: &mut [u64],
) -> u32 {
    match kind {
        PreparedKind::SignedInt32(op) => eval_fixed_chunks::<4, _>(
            values,
            count,
            op,
            i32::from_le_bytes,
            extract_i32_unchecked,
            out_words,
        ),
        PreparedKind::UnsignedInt32(op) => eval_fixed_chunks::<4, _>(
            values,
            count,
            op,
            u32::from_le_bytes,
            extract_u32_unchecked,
            out_words,
        ),
        PreparedKind::SignedInt64(op) => eval_fixed_chunks::<8, _>(
            values,
            count,
            op,
            i64::from_le_bytes,
            extract_i64_unchecked,
            out_words,
        ),
        PreparedKind::UnsignedInt64(op) => eval_fixed_chunks::<8, _>(
            values,
            count,
            op,
            u64::from_le_bytes,
            extract_u64_unchecked,
            out_words,
        ),
        PreparedKind::Float(op) => eval_fixed_chunks::<4, _>(
            values,
            count,
            op,
            f32::from_le_bytes,
            extract_f32_unchecked,
            out_words,
        ),
        PreparedKind::Double(op) => eval_fixed_chunks::<8, _>(
            values,
            count,
            op,
            f64::from_le_bytes,
            extract_f64_unchecked,
            out_words,
        ),
        PreparedKind::Float16(op) => eval_fixed_chunks::<2, _>(
            values,
            count,
            op,
            |b| F16(u16::from_le_bytes(b)),
            extract_f16_unchecked,
            out_words,
        ),
        PreparedKind::Decimal128(op) => eval_fixed_chunks::<16, _>(
            values,
            count,
            op,
            i128::from_le_bytes,
            extract_decimal128_unchecked,
            out_words,
        ),
        PreparedKind::Decimal256(op) => eval_fixed_chunks::<32, _>(
            values,
            count,
            op,
            Decimal256Key::from_le_bytes,
            extract_decimal256_unchecked,
            out_words,
        ),
        PreparedKind::Int96Nanos(op) => eval_fixed_chunks::<8, _>(
            values,
            count,
            op,
            i64::from_le_bytes,
            extract_int96_nanos_unchecked,
            out_words,
        ),
        PreparedKind::AlwaysFalse
        | PreparedKind::IsNull
        | PreparedKind::IsNotNull
        | PreparedKind::Boolean(_)
        | PreparedKind::Bytes(_) => {
            debug_assert!(false, "eval_fixed_kind_to_words called on non-fixed kind");
            0
        }
    }
}

/// Decoded fixed-width dictionary entry size for numeric / decimal / `INT96` kinds.
const fn fixed_kind_width(kind: PreparedKind<'_>) -> Option<ValueWidth> {
    match kind {
        PreparedKind::Float16(_) => Some(WIDTH_TWO),
        PreparedKind::SignedInt32(_) | PreparedKind::UnsignedInt32(_) | PreparedKind::Float(_) => {
            Some(WIDTH_FOUR)
        }
        PreparedKind::SignedInt64(_)
        | PreparedKind::UnsignedInt64(_)
        | PreparedKind::Double(_)
        | PreparedKind::Int96Nanos(_) => Some(WIDTH_EIGHT),
        PreparedKind::Decimal128(_) => Some(WIDTH_SIXTEEN),
        PreparedKind::Decimal256(_) => Some(WIDTH_THIRTY_TWO),
        PreparedKind::AlwaysFalse
        | PreparedKind::IsNull
        | PreparedKind::IsNotNull
        | PreparedKind::Boolean(_)
        | PreparedKind::Bytes(_) => None,
    }
}

impl<'a> PreparedPredicate<'a> {
    /// Validates and prepares `predicate` once for a column with `order`, `stored_form`,
    /// and `leaf_nullable`.
    pub(super) fn new(
        predicate: &Predicate<'a>,
        order: CompareOrder,
        stored_form: StoredForm,
        leaf_nullable: bool,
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
            | Predicate::In(_) => prepare_value_kind(predicate, order, stored_form)?,
        };
        Ok(Self(kind))
    }

    /// High-level dispatch category for page-level fast paths.
    #[inline]
    pub(super) const fn kind(&self) -> FilterKind {
        match self.0 {
            PreparedKind::AlwaysFalse => FilterKind::AlwaysFalse,
            PreparedKind::IsNull => FilterKind::IsNull,
            PreparedKind::IsNotNull => FilterKind::IsNotNull,
            PreparedKind::Boolean(target) => FilterKind::Boolean(target),
            PreparedKind::SignedInt32(_)
            | PreparedKind::UnsignedInt32(_)
            | PreparedKind::SignedInt64(_)
            | PreparedKind::UnsignedInt64(_)
            | PreparedKind::Float(_)
            | PreparedKind::Double(_)
            | PreparedKind::Float16(_)
            | PreparedKind::Bytes(_)
            | PreparedKind::Decimal128(_)
            | PreparedKind::Decimal256(_)
            | PreparedKind::Int96Nanos(_) => FilterKind::Values,
        }
    }

    /// Evaluates this predicate over every entry of `dictionary` into `out_bits`,
    /// returning whether zero, all, or some entries matched.
    pub(super) fn eval_dictionary(
        &self,
        dictionary: &DictionaryBuffer,
        stored_form: StoredForm,
        out_bits: &mut Vec<u64>,
    ) -> DictMatchSummary {
        let count = dictionary.entry_count();
        if count == 0 {
            return DictMatchSummary::AllFalse;
        }
        let word_count = (count as usize).div_ceil(64);
        if out_bits.len() < word_count {
            out_bits.resize(word_count, 0);
        }
        let out = &mut out_bits[..word_count];
        let matched = match self.0 {
            PreparedKind::AlwaysFalse | PreparedKind::IsNull => {
                return DictMatchSummary::AllFalse;
            }
            PreparedKind::IsNotNull => return DictMatchSummary::AllTrue,
            PreparedKind::Boolean(_) => {
                debug_assert!(false, "boolean column cannot have a dictionary");
                return DictMatchSummary::AllFalse;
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
                            eval_bytes_op(op, &bytes[s..e])
                        },
                        out,
                    )
                }
                StoredForm::Fixed(width) => {
                    let raw = dictionary.fixed_values(width);
                    pack_matches(
                        raw.chunks_exact(width.bytes_usize()),
                        count,
                        |slice| eval_bytes_op(op, slice),
                        out,
                    )
                }
                StoredForm::Bits => 0,
            },
            kind => {
                let Some(width) = fixed_kind_width(kind) else {
                    return DictMatchSummary::AllFalse;
                };
                eval_fixed_kind_to_words(kind, dictionary.fixed_values(width), count, out)
            }
        };
        if matched == 0 {
            DictMatchSummary::AllFalse
        } else if matched == count {
            DictMatchSummary::AllTrue
        } else {
            DictMatchSummary::Mixed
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
                            eval_bytes_op(op, &values[start..end])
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
                        |slice| eval_bytes_op(op, slice),
                        &mut words[..word_count],
                    );
                }
                StoredForm::Bits => {}
            },
            kind => {
                eval_fixed_kind_to_words(kind, values, row_count, &mut words[..word_count]);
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

// Fast extractors for `Predicate::In` elements already validated by `PreparedPredicate::new`.

macro_rules! define_validated_extractor {
    ($name:ident, $ret:ty, $pat:pat => $expr:expr, $rest:pat, $fallback:expr) => {
        #[inline]
        fn $name(v: Value<'_>) -> $ret {
            match v {
                $pat => $expr,
                $rest => {
                    debug_assert!(false, "validated predicate literal");
                    $fallback
                }
            }
        }
    };
}

define_validated_extractor!(
    extract_bool_unchecked,
    bool,
    Value::Boolean(b) => b,
    Value::Int32(_)
        | Value::Int64(_)
        | Value::Float(_)
        | Value::Double(_)
        | Value::ByteArray(_)
        | Value::FixedLenByteArray(_)
        | Value::Int96(_),
    false
);
define_validated_extractor!(
    extract_i32_unchecked,
    i32,
    Value::Int32(n) => n,
    Value::Boolean(_)
        | Value::Int64(_)
        | Value::Float(_)
        | Value::Double(_)
        | Value::ByteArray(_)
        | Value::FixedLenByteArray(_)
        | Value::Int96(_),
    0
);
define_validated_extractor!(
    extract_u32_unchecked,
    u32,
    Value::Int32(n) => n.cast_unsigned(),
    Value::Boolean(_)
        | Value::Int64(_)
        | Value::Float(_)
        | Value::Double(_)
        | Value::ByteArray(_)
        | Value::FixedLenByteArray(_)
        | Value::Int96(_),
    0
);
define_validated_extractor!(
    extract_i64_unchecked,
    i64,
    Value::Int64(n) => n,
    Value::Boolean(_)
        | Value::Int32(_)
        | Value::Float(_)
        | Value::Double(_)
        | Value::ByteArray(_)
        | Value::FixedLenByteArray(_)
        | Value::Int96(_),
    0
);
define_validated_extractor!(
    extract_u64_unchecked,
    u64,
    Value::Int64(n) => n.cast_unsigned(),
    Value::Boolean(_)
        | Value::Int32(_)
        | Value::Float(_)
        | Value::Double(_)
        | Value::ByteArray(_)
        | Value::FixedLenByteArray(_)
        | Value::Int96(_),
    0
);
define_validated_extractor!(
    extract_f32_unchecked,
    f32,
    Value::Float(f) => f,
    Value::Boolean(_)
        | Value::Int32(_)
        | Value::Int64(_)
        | Value::Double(_)
        | Value::ByteArray(_)
        | Value::FixedLenByteArray(_)
        | Value::Int96(_),
    0.0
);
define_validated_extractor!(
    extract_f64_unchecked,
    f64,
    Value::Double(f) => f,
    Value::Boolean(_)
        | Value::Int32(_)
        | Value::Int64(_)
        | Value::Float(_)
        | Value::ByteArray(_)
        | Value::FixedLenByteArray(_)
        | Value::Int96(_),
    0.0
);
define_validated_extractor!(
    extract_f16_unchecked,
    F16,
    Value::FixedLenByteArray(b) => F16(u16::from_le_bytes([b[0], b[1]])),
    Value::Boolean(_)
        | Value::Int32(_)
        | Value::Int64(_)
        | Value::Float(_)
        | Value::Double(_)
        | Value::ByteArray(_)
        | Value::Int96(_),
    F16(0)
);
define_validated_extractor!(
    extract_int96_nanos_unchecked,
    i64,
    Value::Int96(raw) => int96_nanoseconds(&raw),
    Value::Boolean(_)
        | Value::Int32(_)
        | Value::Int64(_)
        | Value::Float(_)
        | Value::Double(_)
        | Value::ByteArray(_)
        | Value::FixedLenByteArray(_),
    0
);

#[inline]
fn extract_bytes_unchecked(v: Value<'_>) -> &[u8] {
    match v {
        Value::ByteArray(b) | Value::FixedLenByteArray(b) => b,
        Value::Boolean(_)
        | Value::Int32(_)
        | Value::Int64(_)
        | Value::Float(_)
        | Value::Double(_)
        | Value::Int96(_) => {
            debug_assert!(false, "validated byte slice literal");
            &[]
        }
    }
}

#[inline]
fn extract_decimal128_unchecked(v: Value<'_>) -> i128 {
    let b = extract_bytes_unchecked(v);
    i128::from_le_bytes(convert_decimal_at_128(b, 0, b.len()))
}

#[inline]
fn extract_decimal256_unchecked(v: Value<'_>) -> Decimal256Key {
    let b = extract_bytes_unchecked(v);
    Decimal256Key::from_le_bytes(convert_decimal_at_256(b, 0, b.len()))
}
