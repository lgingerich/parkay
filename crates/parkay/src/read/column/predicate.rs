//! Single-column predicate preparation and evaluation into bitmasks.
//!
//! [`PreparedPredicate`] validates predicate literal types once per
//! [`ColumnReader::filter`](super::ColumnReader::filter) call, decodes decimal / `INT96` /
//! `FLOAT16` literals up front, and folds degenerate cases (`NaN` bounds, empty `In`,
//! inverted `Between`, boolean truth tables) before any page or row loop runs.
//!
//! Evaluation runs directly on Parkay's decoded Arrow-layout buffers (dictionary entries
//! or staged blocks of up to 2,048 rows) with zero heap allocations and `#![deny(unsafe_code)]`.

#![deny(unsafe_code)]

use std::cmp::Ordering;

use super::chunk::CompareOrder;
use super::layout::StoredForm;
use super::layout::convert::{convert_decimal_at_128, convert_decimal_at_256};
use super::layout::dictionary::DictionaryBuffer;
use crate::convert::int96_nanoseconds;
#[cfg(feature = "frse")]
use crate::encoding::frse_codec::FrseFilterOp;
use crate::encoding::{
    NumericCompareOp, ScalarCompareOp, ValueWidth, WIDTH_EIGHT, WIDTH_FOUR, WIDTH_ONE,
    WIDTH_SIXTEEN, WIDTH_THIRTY_TWO, WIDTH_TWO,
};
use crate::errors::ReadError;
use crate::primitives::float16::Float16;
use crate::read::pruning::{FloatOrder, Predicate, Value, bytes_contains, bytes_like_match};
use crate::types::PhysicalType;

/// Element count above which `Predicate::In` sorts, deduplicates, and evaluates via
/// binary search instead of scanning the pre-decoded slice linearly.
const IN_BINARY_SEARCH_THRESHOLD: usize = 8;

/// Number of `u64` words in [`InBloomFilter`] (32 words = 2,048 bits = 256 bytes = 4 cache
/// lines).
const IN_BLOOM_WORDS: usize = 32;

/// Maximum deduplicated `Predicate::In` set size for which [`InBloomFilter`] is enabled;
/// larger sets saturate a 2,048-bit 2-bit blocked filter and skip straight from SIMD
/// `[min, max]` range filtering to `binary_search`.
const IN_BLOOM_MAX_LEN: usize = 1_536;

/// Golden-ratio odd constant used for multiplicative mixing in [`InBloomFilter`].
const BLOOM_MIX: u64 = 0x9E37_79B9_7F4A_7C15;

/// Maximum `Predicate::In` literal count evaluated via branchless SIMD linear-OR before
/// falling back to `O(log K)` binary search. Matches [`IN_BINARY_SEARCH_THRESHOLD`] so SIMD
/// only replaces the scalar linear scan and never competes with binary search on 64-bit lanes.
#[cfg(target_endian = "little")]
const SIMD_IN_MAX_LEN: usize = IN_BINARY_SEARCH_THRESHOLD;

/// 2,048-bit (256-byte) single-word 2-bit blocked bloom filter prebuilt once per
/// [`PreparedPredicate::new`] call for large numeric `Predicate::In` sets.
///
/// Both probe bits live in one `u64` word (`word_index` is 5 bits, `0..32`, so lookups
/// need no bounds check and issue at most one L1D load). At 100 distinct literals, ~99.1%
/// of in-range misses reject before `binary_search`; every positive is verified by exact
/// `binary_search` so false positives never affect results.
#[derive(Debug, Clone)]
struct InBloomFilter {
    active: bool,
    words: [u64; IN_BLOOM_WORDS],
}

impl Default for InBloomFilter {
    fn default() -> Self {
        Self {
            active: false,
            words: [0; IN_BLOOM_WORDS],
        }
    }
}

impl InBloomFilter {
    #[inline(always)]
    const fn slot(hash: u64) -> (usize, u64) {
        let word_index = (hash >> 59) as usize;
        let bit1 = (hash >> 53) & 63;
        let bit2 = (hash >> 47) & 63;
        (word_index, (1_u64 << bit1) | (1_u64 << bit2))
    }

    #[inline]
    fn clear(&mut self) {
        self.active = false;
    }

    fn build<T: Copy>(&mut self, values: &[T], to_hash: impl Fn(T) -> u64) {
        if values.len() <= IN_BINARY_SEARCH_THRESHOLD || values.len() > IN_BLOOM_MAX_LEN {
            self.active = false;
            return;
        }
        self.words.fill(0);
        for &value in values {
            let (word_index, mask) = Self::slot(to_hash(value));
            self.words[word_index] |= mask;
        }
        self.active = true;
    }

    #[inline(always)]
    const fn might_contain(&self, hash: u64) -> bool {
        let (word_index, mask) = Self::slot(hash);
        (self.words[word_index] & mask) == mask
    }
}

#[inline(always)]
fn hash_u32(v: u32) -> u64 {
    u64::from(v).wrapping_mul(BLOOM_MIX)
}

#[inline(always)]
const fn hash_u64(v: u64) -> u64 {
    (v ^ (v >> 32)).wrapping_mul(BLOOM_MIX)
}

/// Maximum number of `u64` bitmask words evaluated per [`PreparedPredicate::eval_staged_block`]
/// call (32 words = 2,048 rows = 256 bytes on the stack).
const EVAL_BLOCK_MAX_WORDS: usize = 32;

/// Maximum number of rows evaluated per [`PreparedPredicate::eval_staged_block`] call.
const EVAL_BLOCK_MAX_ROWS: u32 = 2_048;

const _: () = assert!(EVAL_BLOCK_MAX_WORDS * 64 == EVAL_BLOCK_MAX_ROWS as usize);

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

/// Bijective order-preserving bit transform matching `f32::total_cmp` (`-NaN < -∞ < ...
/// < -0.0 < +0.0 < ... < +∞ < +NaN`).
#[inline(always)]
const fn f32_total_order_key(v: f32) -> u32 {
    let b = v.to_bits();
    let mask = (b.cast_signed() >> 31).cast_unsigned() | 0x8000_0000;
    b ^ mask
}

/// Inverse of [`f32_total_order_key`], recovering the exact IEEE 754 `f32` bit pattern.
#[inline(always)]
const fn f32_from_total_order_key(key: u32) -> f32 {
    let mask = ((!key).cast_signed() >> 31).cast_unsigned() | 0x8000_0000;
    f32::from_bits(key ^ mask)
}

/// Bijective order-preserving bit transform matching `f64::total_cmp`.
#[inline(always)]
const fn f64_total_order_key(v: f64) -> u64 {
    let b = v.to_bits();
    let mask = (b.cast_signed() >> 63).cast_unsigned() | 0x8000_0000_0000_0000;
    b ^ mask
}

/// Inverse of [`f64_total_order_key`], recovering the exact IEEE 754 `f64` bit pattern.
#[inline(always)]
const fn f64_from_total_order_key(key: u64) -> f64 {
    let mask = ((!key).cast_signed() >> 63).cast_unsigned() | 0x8000_0000_0000_0000;
    f64::from_bits(key ^ mask)
}

/// Bijective order-preserving bit transform matching `Float16::total_cmp`.
#[inline(always)]
const fn f16_total_order_key(v: Float16) -> u16 {
    let b = v.to_bits();
    let mask = (b.cast_signed() >> 15).cast_unsigned() | 0x8000;
    b ^ mask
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
    bloom: InBloomFilter,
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

/// Converts a non-`In` [`CompareOp`] into a Layer 2 [`ScalarCompareOp`].
#[inline]
const fn to_scalar_compare_op<T: Copy>(op: CompareOp<T>) -> Option<ScalarCompareOp<T>> {
    match op {
        CompareOp::Eq(v) => Some(ScalarCompareOp::Eq(v)),
        CompareOp::NotEq(v) => Some(ScalarCompareOp::NotEq(v)),
        CompareOp::Lt(v) => Some(ScalarCompareOp::Lt(v)),
        CompareOp::LtEq(v) => Some(ScalarCompareOp::LtEq(v)),
        CompareOp::Gt(v) => Some(ScalarCompareOp::Gt(v)),
        CompareOp::GtEq(v) => Some(ScalarCompareOp::GtEq(v)),
        CompareOp::Between { low, high } => Some(ScalarCompareOp::Between { low, high }),
        CompareOp::In => None,
    }
}

/// Stack capacity for inline FRSE `IN` needle lists before using page-hoisted storage.
#[cfg(feature = "frse")]
const FRSE_IN_STACK_CAP: usize = 16;

/// Typed byte-slice predicate extracted from a [`PreparedPredicate`] for zero-copy
/// `BYTE_ARRAY` pushdown (`PLAIN`, `DELTA_LENGTH_BYTE_ARRAY`, and `DELTA_BYTE_ARRAY`).
#[derive(Debug, Clone, Copy)]
pub(in crate::read::column) struct BytesPredicate<'a>(BytesCompare<'a>);

impl<'a> BytesPredicate<'a> {
    /// Evaluates this byte-slice predicate against `value`.
    #[inline]
    pub(in crate::read::column) fn eval(self, value: &[u8], in_scratch: &InScratch) -> bool {
        eval_bytes_op(self.0, value, &in_scratch.byte_indices)
    }

    /// Returns the needle when this predicate is a case-sensitive `Contains`.
    #[inline]
    pub(in crate::read::column) const fn as_contains_needle(self) -> Option<&'a [u8]> {
        match self.0 {
            BytesCompare::Contains {
                needle,
                ignore_ascii_case: false,
            } => Some(needle),
            _ => None,
        }
    }
    /// Returns `true` when `self` has identical semantics under `frse::PageFilter` and
    /// Parkay's materialized byte-slice evaluator.
    ///
    /// Rejects `LIKE` patterns where an unescaped `%` wildcard is followed by a UTF-8
    /// continuation byte (`0x80..=0xBF`): Parkay advances `%` on UTF-8 character
    /// boundaries, whereas `frse::PageFilter::like` folds `%<suffix>` to raw-byte suffix
    /// matching.
    #[cfg(feature = "frse")]
    pub(in crate::read::column) fn supports_frse_pushdown(self) -> bool {
        match self.0 {
            BytesCompare::Like { pattern, .. } => {
                let mut idx = 0_usize;
                while idx < pattern.len() {
                    if pattern[idx] == b'\\' {
                        idx += 2;
                        continue;
                    }
                    if pattern[idx] == b'%' {
                        let mut next_idx = idx + 1;
                        while next_idx < pattern.len() && pattern[next_idx] == b'%' {
                            next_idx += 1;
                        }
                        if next_idx < pattern.len() {
                            let next_byte =
                                if pattern[next_idx] == b'\\' && next_idx + 1 < pattern.len() {
                                    pattern[next_idx + 1]
                                } else {
                                    pattern[next_idx]
                                };
                            if (next_byte & 0xC0) == 0x80 {
                                return false;
                            }
                        }
                        idx = next_idx;
                    } else {
                        idx += 1;
                    }
                }
                true
            }
            _ => true,
        }
    }

    /// Populates `dst` with borrowed byte slices once per page when `self` is `In(values)`
    /// with more than [`FRSE_IN_STACK_CAP`] entries, avoiding per-block heap
    /// allocations during nullable FRSE evaluation.
    #[cfg(feature = "frse")]
    pub(in crate::read::column) fn collect_frse_in_needles(self, dst: &mut Vec<&'a [u8]>) {
        if let BytesCompare::In(values) = self.0
            && values.len() > FRSE_IN_STACK_CAP
        {
            dst.clear();
            dst.reserve(values.len());
            for val in values {
                if let Value::ByteArray(bytes) | Value::FixedLenByteArray(bytes) = *val {
                    dst.push(bytes);
                }
            }
        }
    }

    /// Invokes `run` with the equivalent Layer 2 [`FrseFilterOp`] for compressed-domain
    /// FRSE page evaluation.
    #[cfg(feature = "frse")]
    pub(in crate::read::column) fn with_frse_filter_op<R>(
        self,
        precollected_in: &[&[u8]],
        run: impl FnOnce(FrseFilterOp<'_>) -> R,
    ) -> R {
        match self.0 {
            BytesCompare::Eq(v) => run(FrseFilterOp::Eq(v)),
            BytesCompare::NotEq(v) => run(FrseFilterOp::NotEq(v)),
            BytesCompare::Lt(v) => run(FrseFilterOp::Lt(v)),
            BytesCompare::LtEq(v) => run(FrseFilterOp::LtEq(v)),
            BytesCompare::Gt(v) => run(FrseFilterOp::Gt(v)),
            BytesCompare::GtEq(v) => run(FrseFilterOp::GtEq(v)),
            BytesCompare::Between { low, high } => run(FrseFilterOp::Between { low, high }),
            BytesCompare::In(values) => {
                if values.len() <= FRSE_IN_STACK_CAP {
                    let mut buf: [&[u8]; FRSE_IN_STACK_CAP] = [&[]; FRSE_IN_STACK_CAP];
                    let mut count = 0_usize;
                    for val in values {
                        if let Value::ByteArray(bytes) | Value::FixedLenByteArray(bytes) = *val {
                            buf[count] = bytes;
                            count += 1;
                        }
                    }
                    run(FrseFilterOp::In(&buf[..count]))
                } else {
                    debug_assert_ne!(precollected_in.len(), 0);
                    run(FrseFilterOp::In(precollected_in))
                }
            }
            BytesCompare::StartsWith {
                prefix,
                ignore_ascii_case,
            } => run(FrseFilterOp::StartsWith {
                prefix,
                ignore_ascii_case,
            }),
            BytesCompare::EndsWith {
                suffix,
                ignore_ascii_case,
            } => run(FrseFilterOp::EndsWith {
                suffix,
                ignore_ascii_case,
            }),
            BytesCompare::Contains {
                needle,
                ignore_ascii_case,
            } => run(FrseFilterOp::Contains {
                needle,
                ignore_ascii_case,
            }),
            BytesCompare::Like {
                pattern,
                ignore_ascii_case,
            } => run(FrseFilterOp::Like {
                pattern,
                ignore_ascii_case,
            }),
            BytesCompare::EqIgnoreAsciiCase(v) => run(FrseFilterOp::EqIgnoreAsciiCase(v)),
            BytesCompare::NotEqIgnoreAsciiCase(v) => run(FrseFilterOp::NotEqIgnoreAsciiCase(v)),
            BytesCompare::InIgnoreAsciiCase(values) => run(FrseFilterOp::InIgnoreAsciiCase(values)),
        }
    }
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
    FloatTotal(CompareOp<u32>),
    DoubleTotal(CompareOp<u64>),
    Float16Total(CompareOp<u32>),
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
    // `%` in `bytes_like_match` advances by UTF-8 character boundaries; folding `%inner`
    // or `%inner%` into raw-byte `EndsWith`/`Contains` would diverge on binary values if
    // `inner` starts with a UTF-8 continuation byte (`0x80..=0xBF`).
    if has_leading && inner.first().is_some_and(|&b| (b & 0xC0) == 0x80) {
        return PreparedKind::Bytes(BytesCompare::Like {
            pattern,
            ignore_ascii_case,
        });
    }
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

/// Packs the results of `pred` over at most 64 values into an LSB-first `u64` bitmask.
#[inline(always)]
fn pack_word<T: Copy>(values: &[T], mut pred: impl FnMut(T) -> bool) -> u64 {
    debug_assert!(values.len() <= 64);
    let mut word = 0_u64;
    for (bit, &v) in values.iter().enumerate() {
        word |= u64::from(pred(v)) << bit;
    }
    word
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

/// Evaluates `op` over at most 64 totally ordered (`Ord`) values, returning an LSB-first
/// `u64` match bitmask.
#[inline(never)]
fn eval_ord_word<T: Copy + Ord>(values: &[T], op: CompareOp<T>, in_values: &[T]) -> u64 {
    match op {
        CompareOp::Eq(lit) => pack_word(values, |v| v == lit),
        CompareOp::NotEq(lit) => pack_word(values, |v| v != lit),
        CompareOp::Lt(lit) => pack_word(values, |v| v < lit),
        CompareOp::LtEq(lit) => pack_word(values, |v| v <= lit),
        CompareOp::Gt(lit) => pack_word(values, |v| v > lit),
        CompareOp::GtEq(lit) => pack_word(values, |v| v >= lit),
        CompareOp::Between { low, high } => pack_word(values, |v| v >= low && v <= high),
        CompareOp::In => {
            if in_values.len() > IN_BINARY_SEARCH_THRESHOLD {
                let min = in_values[0];
                let max = in_values[in_values.len() - 1];
                pack_word(values, |v| {
                    v >= min && v <= max && in_values.binary_search(&v).is_ok()
                })
            } else {
                pack_word(values, |v| in_values.contains(&v))
            }
        }
    }
}

/// Evaluates `op` over at most 64 IEEE 754 floating-point values under SQL partial order,
/// returning an LSB-first `u64` match bitmask.
#[inline(never)]
fn eval_float_word<T: Copy + PartialOrd>(
    values: &[T],
    op: CompareOp<T>,
    in_values: &[T],
    is_nan: fn(T) -> bool,
    normalize: fn(T) -> T,
    cmp: fn(T, T) -> Ordering,
) -> u64 {
    match op {
        CompareOp::Eq(lit) => pack_word(values, |v| v == lit),
        CompareOp::NotEq(lit) => pack_word(values, |v| v != lit),
        CompareOp::Lt(lit) => pack_word(values, |v| v < lit),
        CompareOp::LtEq(lit) => pack_word(values, |v| v <= lit),
        CompareOp::Gt(lit) => pack_word(values, |v| v > lit),
        CompareOp::GtEq(lit) => pack_word(values, |v| v >= lit),
        CompareOp::Between { low, high } => pack_word(values, |v| v >= low && v <= high),
        CompareOp::In => {
            if in_values.len() > IN_BINARY_SEARCH_THRESHOLD {
                let min = in_values[0];
                let max = in_values[in_values.len() - 1];
                pack_word(values, |v| {
                    if is_nan(v) {
                        return false;
                    }
                    let nv = normalize(v);
                    cmp(nv, min) != Ordering::Less
                        && cmp(nv, max) != Ordering::Greater
                        && in_values.binary_search_by(|&x| cmp(x, nv)).is_ok()
                })
            } else {
                pack_word(values, |v| !is_nan(v) && in_values.contains(&normalize(v)))
            }
        }
    }
}

/// Decodes `count` fixed-width `N`-byte floating-point values in 64-element stack blocks
/// and evaluates `op` under SQL partial order via [`eval_float_word`].
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "generic floating-point evaluation driver parameterized by decode and SQL order callbacks"
)]
fn eval_float_chunks<const N: usize, T: Copy + PartialOrd>(
    values: &[u8],
    count: u32,
    op: CompareOp<T>,
    in_values: &[T],
    decode: impl Fn([u8; N]) -> T,
    is_nan: fn(T) -> bool,
    normalize: fn(T) -> T,
    cmp: fn(T, T) -> Ordering,
    out_words: &mut [u64],
) -> u32 {
    let (chunks, _) = values.as_chunks::<N>();
    debug_assert!(chunks.len() >= count as usize);
    let chunks = &chunks[..count as usize];
    let Some(&first) = chunks.first() else {
        return 0;
    };
    debug_assert!(out_words.len() >= (count as usize).div_ceil(64));
    let mut buf = [decode(first); 64];
    let mut matched = 0_u32;
    for (word_out, block) in out_words.iter_mut().zip(chunks.chunks(64)) {
        let len = block.len();
        for (dst, &raw) in buf[..len].iter_mut().zip(block) {
            *dst = decode(raw);
        }
        let word = eval_float_word(&buf[..len], op, in_values, is_nan, normalize, cmp);
        *word_out = word;
        matched += word.count_ones();
    }
    matched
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

/// Decodes `count` fixed-width `N`-byte values in 64-element stack blocks and evaluates
/// `op` via the shared [`eval_ord_word`] kernel for `T`.
#[inline(never)]
fn eval_ord_chunks<const N: usize, T: Copy + Ord>(
    values: &[u8],
    count: u32,
    op: CompareOp<T>,
    in_values: &[T],
    decode: impl Fn([u8; N]) -> T,
    out_words: &mut [u64],
) -> u32 {
    let (chunks, _) = values.as_chunks::<N>();
    debug_assert!(chunks.len() >= count as usize);
    let chunks = &chunks[..count as usize];
    let Some(&first) = chunks.first() else {
        return 0;
    };
    debug_assert!(out_words.len() >= (count as usize).div_ceil(64));
    let mut buf = [decode(first); 64];
    let mut matched = 0_u32;
    for (word_out, block) in out_words.iter_mut().zip(chunks.chunks(64)) {
        let len = block.len();
        for (dst, &raw) in buf[..len].iter_mut().zip(block) {
            *dst = decode(raw);
        }
        let word = eval_ord_word(&buf[..len], op, in_values);
        *word_out = word;
        matched += word.count_ones();
    }
    matched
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
    /// values in `values` after transforming each vector with `map`, writing one `u64`
    /// match word per block into `out_words`.
    #[inline(always)]
    fn eval_blocks<S, V, const N: usize>(
        simd: S,
        values: &[u8],
        full_words: usize,
        out_words: &mut [u64],
        mut map: impl FnMut(V) -> V,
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
        debug_assert!(64_usize.is_multiple_of(group_lanes));
        debug_assert!(word_bytes.is_multiple_of(group_bytes));

        let values = &values[..full_words * word_bytes];
        let out_words = &mut out_words[..full_words];

        let mut matched = 0_u32;
        for (word_slice, word_out) in values.chunks_exact(word_bytes).zip(out_words.iter_mut()) {
            let mut word = 0_u64;
            let mut shift = 0_usize;
            // Bounded: `group_lanes` is 8, 16, 32, or 64 (divides 64).
            for group in word_slice.chunks_exact(group_bytes) {
                let (b0, rest) = group.split_at(vec_bytes);
                let (b1, rest) = rest.split_at(vec_bytes);
                let (b2, b3) = rest.split_at(vec_bytes);
                let v0: V = map(V::ByteVector::from_slice(simd, b0).bitcast());
                let v1: V = map(V::ByteVector::from_slice(simd, b1).bitcast());
                let v2: V = map(V::ByteVector::from_slice(simd, b2).bitcast());
                let v3: V = map(V::ByteVector::from_slice(simd, b3).bitcast());
                let (m0, m1, m2, m3) = eval_4(v0, v1, v2, v3);
                word |= pack_4_masks(m0, m1, m2, m3) << shift;
                shift += group_lanes;
            }
            *word_out = word;
            matched += word.count_ones();
        }
        matched
    }

    /// Evaluates `CompareOp::In` over `full_words * 64` elements by pre-splatting up to
    /// [`SIMD_IN_MAX_LEN`] literals once outside the inner block loop.
    #[inline(always)]
    fn eval_in_blocks<S, V, const N: usize>(
        simd: S,
        values: &[u8],
        full_words: usize,
        in_values: &[V::Element],
        out_words: &mut [u64],
        map: impl FnMut(V) -> V,
    ) -> u32
    where
        S: Simd,
        V: SimdBase<S>,
        V::ByteVector: SimdBase<S, Element = u8>,
        V::Mask: MaskNarrow<S>,
        <V::Mask as MaskNarrow<S>>::Narrowed: MaskNarrow<S>,
    {
        debug_assert!(in_values.len() <= SIMD_IN_MAX_LEN);
        let Some((&first_lit, rest_lits)) = in_values.split_first() else {
            out_words[..full_words].fill(0);
            return 0;
        };
        let first_target = V::splat(simd, first_lit);
        let mut targets = [first_target; SIMD_IN_MAX_LEN];
        let mut target_count = 1_usize;
        for &lit in rest_lits.iter().take(SIMD_IN_MAX_LEN - 1) {
            targets[target_count] = V::splat(simd, lit);
            target_count += 1;
        }
        let rest_targets = &targets[1..target_count];
        eval_blocks::<S, V, N>(
            simd,
            values,
            full_words,
            out_words,
            map,
            |v0, v1, v2, v3| {
                let mut m0 = v0.simd_eq(first_target);
                let mut m1 = v1.simd_eq(first_target);
                let mut m2 = v2.simd_eq(first_target);
                let mut m3 = v3.simd_eq(first_target);
                for &target in rest_targets {
                    m0 |= v0.simd_eq(target);
                    m1 |= v1.simd_eq(target);
                    m2 |= v2.simd_eq(target);
                    m3 |= v3.simd_eq(target);
                }
                (m0, m1, m2, m3)
            },
        )
    }

    /// Evaluates `op` over `full_words * 64` little-endian `N`-byte elements using native
    /// SIMD vectors `V` (transformed via `map`), returning the total number of matched
    /// elements.
    #[inline(always)]
    fn eval_op_blocks<S, V, const N: usize>(
        simd: S,
        values: &[u8],
        full_words: usize,
        op: CompareOp<V::Element>,
        in_values: &[V::Element],
        out_words: &mut [u64],
        map: impl FnMut(V) -> V,
    ) -> u32
    where
        S: Simd,
        V: SimdBase<S>,
        V::ByteVector: SimdBase<S, Element = u8>,
        V::Mask: MaskNarrow<S>,
        <V::Mask as MaskNarrow<S>>::Narrowed: MaskNarrow<S>,
    {
        macro_rules! cmp_single {
            ($lit:expr, $method:ident) => {{
                let target = V::splat(simd, $lit);
                eval_blocks::<S, V, N>(
                    simd,
                    values,
                    full_words,
                    out_words,
                    map,
                    |v0, v1, v2, v3| {
                        (
                            v0.$method(target),
                            v1.$method(target),
                            v2.$method(target),
                            v3.$method(target),
                        )
                    },
                )
            }};
        }
        match op {
            CompareOp::Eq(lit) => cmp_single!(lit, simd_eq),
            CompareOp::NotEq(lit) => cmp_single!(lit, simd_ne),
            CompareOp::Lt(lit) => cmp_single!(lit, simd_lt),
            CompareOp::LtEq(lit) => cmp_single!(lit, simd_le),
            CompareOp::Gt(lit) => cmp_single!(lit, simd_gt),
            CompareOp::GtEq(lit) => cmp_single!(lit, simd_ge),
            CompareOp::Between { low, high } => {
                let lo = V::splat(simd, low);
                let hi = V::splat(simd, high);
                eval_blocks::<S, V, N>(
                    simd,
                    values,
                    full_words,
                    out_words,
                    map,
                    |v0, v1, v2, v3| {
                        (
                            v0.simd_ge(lo) & v0.simd_le(hi),
                            v1.simd_ge(lo) & v1.simd_le(hi),
                            v2.simd_ge(lo) & v2.simd_le(hi),
                            v3.simd_ge(lo) & v3.simd_le(hi),
                        )
                    },
                )
            }
            CompareOp::In => {
                eval_in_blocks::<S, V, N>(simd, values, full_words, in_values, out_words, map)
            }
        }
    }

    #[inline]
    pub(super) fn should_use_simd<T: Copy>(count: u32, op: CompareOp<T>, in_values: &[T]) -> bool {
        count >= 64 && (!matches!(op, CompareOp::In) || in_values.len() <= SIMD_IN_MAX_LEN)
    }

    macro_rules! define_dispatch {
        ($fn_name:ident, $elem:ty, $vec_ty:ident, $width:literal) => {
            #[inline(never)]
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
                        |v| v,
                    )
                }

                dispatch!(Level::new(), simd => run(simd, values, full_words, op, in_values, out_words))
            }
        };
    }

    macro_rules! define_float_total_dispatch {
        ($fn_name:ident, $elem:ty, $vec_ty:ident, $width:literal, $sign_bit:expr) => {
            #[inline(never)]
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
                    let sign_bit = S::$vec_ty::splat(simd, $sign_bit);
                    let all_ones = S::$vec_ty::splat(simd, <$elem>::MAX);
                    eval_op_blocks::<S, S::$vec_ty, $width>(
                        simd,
                        values,
                        full_words,
                        op,
                        in_values,
                        out_words,
                        |v| v ^ v.simd_ge(sign_bit).select(all_ones, sign_bit),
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
    define_float_total_dispatch!(eval_f32_total_blocks, u32, u32s, 4, 0x8000_0000_u32);
    define_float_total_dispatch!(
        eval_f64_total_blocks,
        u64,
        u64s,
        8,
        0x8000_0000_0000_0000_u64
    );
}

/// Prepares a totally ordered predicate and populates `bloom` when the result is a large
/// `CompareOp::In` set.
fn prepare_ord_with_bloom<'a, T: Copy + Ord>(
    predicate: &Predicate<'a>,
    in_scratch: &mut Vec<T>,
    bloom: &mut InBloomFilter,
    extract: impl Fn(Value<'a>) -> Option<T>,
    on_mismatch: impl Fn(Value<'a>) -> ReadError,
    to_hash: impl Fn(T) -> u64,
    wrap: impl FnOnce(CompareOp<T>) -> FixedCompare,
) -> Result<PreparedKind<'a>, ReadError> {
    let op = prepare_ord_op(predicate, in_scratch, extract, on_mismatch)?;
    if matches!(op, PreparedOp::Op(CompareOp::In)) {
        bloom.build(in_scratch, to_hash);
    }
    Ok(wrap_fixed_op(op, wrap))
}

/// Prepares a floating-point predicate and populates `bloom` when the result is a large
/// `CompareOp::In` set.
#[expect(
    clippy::too_many_arguments,
    reason = "internal helper pairing float predicate preparation with bloom filter build"
)]
fn prepare_float_with_bloom<'a, T: Copy + PartialOrd>(
    predicate: &Predicate<'a>,
    in_scratch: &mut Vec<T>,
    bloom: &mut InBloomFilter,
    extract: impl Fn(Value<'a>) -> Option<T>,
    on_mismatch: impl Fn(Value<'a>) -> ReadError,
    is_nan: impl Fn(T) -> bool,
    normalize: impl Fn(T) -> T,
    cmp: impl Fn(&T, &T) -> Ordering,
    to_hash: impl Fn(T) -> u64,
    wrap: impl FnOnce(CompareOp<T>) -> FixedCompare,
) -> Result<PreparedKind<'a>, ReadError> {
    let op = prepare_fixed_op(
        predicate,
        in_scratch,
        extract,
        on_mismatch,
        is_nan,
        normalize,
        cmp,
    )?;
    if matches!(op, PreparedOp::Op(CompareOp::In)) {
        bloom.build(in_scratch, to_hash);
    }
    Ok(wrap_fixed_op(op, wrap))
}

/// Prepares floating-point predicates (`Float`, `Double`, `Float16`) under `float_order`.
fn prepare_float_kind<'a>(
    predicate: &Predicate<'a>,
    order: CompareOrder,
    float_order: FloatOrder,
    in_scratch: &mut InScratch,
    err: impl Fn(Value<'a>) -> ReadError,
) -> Result<PreparedKind<'a>, ReadError> {
    let bloom = &mut in_scratch.bloom;
    Ok(match (order, float_order) {
        (CompareOrder::Float, FloatOrder::Sql) => prepare_float_with_bloom(
            predicate,
            &mut in_scratch.f32s,
            bloom,
            extract_f32,
            err,
            f32::is_nan,
            normalize_f32,
            f32::total_cmp,
            |v| hash_u32(v.to_bits()),
            FixedCompare::Float,
        )?,
        (CompareOrder::Float, FloatOrder::Total) => prepare_ord_with_bloom(
            predicate,
            &mut in_scratch.u32s,
            bloom,
            |v| extract_f32(v).map(f32_total_order_key),
            err,
            hash_u32,
            FixedCompare::FloatTotal,
        )?,
        (CompareOrder::Double, FloatOrder::Sql) => prepare_float_with_bloom(
            predicate,
            &mut in_scratch.f64s,
            bloom,
            extract_f64,
            err,
            f64::is_nan,
            normalize_f64,
            f64::total_cmp,
            |v| hash_u64(v.to_bits()),
            FixedCompare::Double,
        )?,
        (CompareOrder::Double, FloatOrder::Total) => prepare_ord_with_bloom(
            predicate,
            &mut in_scratch.u64s,
            bloom,
            |v| extract_f64(v).map(f64_total_order_key),
            err,
            hash_u64,
            FixedCompare::DoubleTotal,
        )?,
        (CompareOrder::Float16, FloatOrder::Sql) => wrap_fixed_op(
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
        (CompareOrder::Float16, FloatOrder::Total) => wrap_fixed_op(
            prepare_ord_op(
                predicate,
                &mut in_scratch.u32s,
                |v| extract_f16(v).map(|f| u32::from(f16_total_order_key(f))),
                err,
            )?,
            FixedCompare::Float16Total,
        ),
        _ => unreachable!("non-float order passed to prepare_float_kind"),
    })
}

/// Prepares non-integer value predicates (`Float`, `Double`, `Float16`, `Bytes`, `Decimal*`).
fn prepare_non_int_kind<'a>(
    predicate: &Predicate<'a>,
    order: CompareOrder,
    stored_form: StoredForm,
    float_order: FloatOrder,
    in_scratch: &mut InScratch,
) -> Result<PreparedKind<'a>, ReadError> {
    let err = |v| type_mismatch(order, stored_form, v);
    Ok(match order {
        CompareOrder::Float | CompareOrder::Double | CompareOrder::Float16 => {
            prepare_float_kind(predicate, order, float_order, in_scratch, err)?
        }
        CompareOrder::Bytes => {
            prepare_bytes_kind(predicate, stored_form, &mut in_scratch.byte_indices, err)?
        }
        CompareOrder::Decimal128 => wrap_fixed_op(
            prepare_ord_op(
                predicate,
                &mut in_scratch.i128s,
                |v| extract_decimal_128(v, stored_form),
                err,
            )?,
            FixedCompare::Decimal128,
        ),
        CompareOrder::Decimal256 => wrap_fixed_op(
            prepare_ord_op(
                predicate,
                &mut in_scratch.d256s,
                |v| extract_decimal_256(v, stored_form),
                err,
            )?,
            FixedCompare::Decimal256,
        ),
        CompareOrder::Boolean
        | CompareOrder::SignedInt8
        | CompareOrder::SignedInt16
        | CompareOrder::SignedInt32
        | CompareOrder::UnsignedInt8
        | CompareOrder::UnsignedInt16
        | CompareOrder::UnsignedInt32
        | CompareOrder::SignedInt64
        | CompareOrder::UnsignedInt64
        | CompareOrder::Int96Nanos => {
            unreachable!("integer/boolean orders are handled by prepare_value_kind")
        }
    })
}

/// Prepares a value predicate for `order` and `stored_form` into a [`PreparedKind`],
/// populating `in_scratch` for `Predicate::In`.
fn prepare_value_kind<'a>(
    predicate: &Predicate<'a>,
    order: CompareOrder,
    stored_form: StoredForm,
    float_order: FloatOrder,
    in_scratch: &mut InScratch,
) -> Result<PreparedKind<'a>, ReadError> {
    in_scratch.bloom.clear();
    let err = |v| type_mismatch(order, stored_form, v);
    let bloom = &mut in_scratch.bloom;
    Ok(match order {
        CompareOrder::Boolean => prepare_boolean_kind(predicate, err)?,
        CompareOrder::SignedInt8 | CompareOrder::SignedInt16 | CompareOrder::SignedInt32 => {
            let wrap = match order {
                CompareOrder::SignedInt8 => FixedCompare::SignedInt8,
                CompareOrder::SignedInt16 => FixedCompare::SignedInt16,
                _ => FixedCompare::SignedInt32,
            };
            prepare_ord_with_bloom(
                predicate,
                &mut in_scratch.i32s,
                bloom,
                extract_i32,
                err,
                |v| hash_u32(v.cast_unsigned()),
                wrap,
            )?
        }
        CompareOrder::UnsignedInt8 | CompareOrder::UnsignedInt16 | CompareOrder::UnsignedInt32 => {
            let wrap = match order {
                CompareOrder::UnsignedInt8 => FixedCompare::UnsignedInt8,
                CompareOrder::UnsignedInt16 => FixedCompare::UnsignedInt16,
                _ => FixedCompare::UnsignedInt32,
            };
            prepare_ord_with_bloom(
                predicate,
                &mut in_scratch.u32s,
                bloom,
                extract_u32,
                err,
                hash_u32,
                wrap,
            )?
        }
        CompareOrder::SignedInt64 => prepare_ord_with_bloom(
            predicate,
            &mut in_scratch.i64s,
            bloom,
            extract_i64,
            err,
            |v| hash_u64(v.cast_unsigned()),
            FixedCompare::SignedInt64,
        )?,
        CompareOrder::UnsignedInt64 => prepare_ord_with_bloom(
            predicate,
            &mut in_scratch.u64s,
            bloom,
            extract_u64,
            err,
            hash_u64,
            FixedCompare::UnsignedInt64,
        )?,
        CompareOrder::Int96Nanos => prepare_ord_with_bloom(
            predicate,
            &mut in_scratch.i64s,
            bloom,
            extract_int96_nanos,
            err,
            |v| hash_u64(v.cast_unsigned()),
            FixedCompare::Int96Nanos,
        )?,
        CompareOrder::Float
        | CompareOrder::Double
        | CompareOrder::Float16
        | CompareOrder::Bytes
        | CompareOrder::Decimal128
        | CompareOrder::Decimal256 => {
            prepare_non_int_kind(predicate, order, stored_form, float_order, in_scratch)?
        }
    })
}

fn extract_decimal_128(value: Value<'_>, stored_form: StoredForm) -> Option<i128> {
    let bytes = extract_bytes_for_form(value, stored_form, Some(16))?;
    Some(i128::from_le_bytes(convert_decimal_at_128(
        bytes,
        0,
        bytes.len(),
    )))
}

fn extract_decimal_256(value: Value<'_>, stored_form: StoredForm) -> Option<Decimal256Key> {
    let bytes = extract_bytes_for_form(value, stored_form, Some(32))?;
    Some(Decimal256Key::from_le_bytes(convert_decimal_at_256(
        bytes,
        0,
        bytes.len(),
    )))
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
fn cmp_f32(a: f32, b: f32) -> Ordering {
    a.total_cmp(&b)
}

#[inline]
fn cmp_f64(a: f64, b: f64) -> Ordering {
    a.total_cmp(&b)
}

#[inline(never)]
fn eval_f32_scalar(
    values: &[u8],
    count: u32,
    op: CompareOp<f32>,
    in_values: &[f32],
    out_words: &mut [u64],
) -> u32 {
    eval_float_chunks::<4, _>(
        values,
        count,
        op,
        in_values,
        f32::from_le_bytes,
        f32::is_nan,
        normalize_f32,
        cmp_f32,
        out_words,
    )
}

#[inline(never)]
fn eval_f64_scalar(
    values: &[u8],
    count: u32,
    op: CompareOp<f64>,
    in_values: &[f64],
    out_words: &mut [u64],
) -> u32 {
    eval_float_chunks::<8, _>(
        values,
        count,
        op,
        in_values,
        f64::from_le_bytes,
        f64::is_nan,
        normalize_f64,
        cmp_f64,
        out_words,
    )
}

#[inline(never)]
fn eval_f32_kind(
    values: &[u8],
    count: u32,
    op: CompareOp<f32>,
    in_scratch: &InScratch,
    out_words: &mut [u64],
) -> u32 {
    eval_float_simd::<4, _>(
        values,
        count,
        op,
        &in_scratch.f32s,
        &in_scratch.bloom,
        out_words,
        simd_eval::eval_f32_blocks,
        eval_f32_scalar,
        f32::from_le_bytes,
        f32::is_nan,
        normalize_f32,
        f32::total_cmp,
        |v| hash_u32(v.to_bits()),
    )
}

#[inline(never)]
fn eval_f64_kind(
    values: &[u8],
    count: u32,
    op: CompareOp<f64>,
    in_scratch: &InScratch,
    out_words: &mut [u64],
) -> u32 {
    eval_float_simd::<8, _>(
        values,
        count,
        op,
        &in_scratch.f64s,
        &in_scratch.bloom,
        out_words,
        simd_eval::eval_f64_blocks,
        eval_f64_scalar,
        f64::from_le_bytes,
        f64::is_nan,
        normalize_f64,
        f64::total_cmp,
        |v| hash_u64(v.to_bits()),
    )
}

#[inline(never)]
fn eval_f32_total_kind(
    values: &[u8],
    count: u32,
    op: CompareOp<u32>,
    in_scratch: &InScratch,
    out_words: &mut [u64],
) -> u32 {
    eval_ord_simd::<4, _>(
        values,
        count,
        op,
        &in_scratch.u32s,
        &in_scratch.bloom,
        out_words,
        simd_eval::eval_f32_total_blocks,
        |b| f32_total_order_key(f32::from_le_bytes(b)),
        hash_u32,
    )
}

#[inline(never)]
fn eval_f64_total_kind(
    values: &[u8],
    count: u32,
    op: CompareOp<u64>,
    in_scratch: &InScratch,
    out_words: &mut [u64],
) -> u32 {
    eval_ord_simd::<8, _>(
        values,
        count,
        op,
        &in_scratch.u64s,
        &in_scratch.bloom,
        out_words,
        simd_eval::eval_f64_total_blocks,
        |b| f64_total_order_key(f64::from_le_bytes(b)),
        hash_u64,
    )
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
    use simd_eval::{eval_i32_blocks, eval_i64_blocks, eval_u32_blocks, eval_u64_blocks};
    let s = in_scratch;
    let w = out_words;
    match fixed {
        FixedCompare::SignedInt8(op) => eval_ord_chunks::<1, _>(
            values,
            count,
            op,
            &s.i32s,
            |b| i32::from(b[0].cast_signed()),
            w,
        ),
        FixedCompare::UnsignedInt8(op) => {
            eval_ord_chunks::<1, _>(values, count, op, &s.u32s, |b| u32::from(b[0]), w)
        }
        FixedCompare::SignedInt16(op) => eval_ord_chunks::<2, _>(
            values,
            count,
            op,
            &s.i32s,
            |b| i32::from(i16::from_le_bytes(b)),
            w,
        ),
        FixedCompare::UnsignedInt16(op) => eval_ord_chunks::<2, _>(
            values,
            count,
            op,
            &s.u32s,
            |b| u32::from(u16::from_le_bytes(b)),
            w,
        ),
        FixedCompare::SignedInt32(op) => eval_ord_simd::<4, _>(
            values,
            count,
            op,
            &s.i32s,
            &s.bloom,
            w,
            eval_i32_blocks,
            i32::from_le_bytes,
            |v| hash_u32(v.cast_unsigned()),
        ),
        FixedCompare::UnsignedInt32(op) => eval_ord_simd::<4, _>(
            values,
            count,
            op,
            &s.u32s,
            &s.bloom,
            w,
            eval_u32_blocks,
            u32::from_le_bytes,
            hash_u32,
        ),
        FixedCompare::SignedInt64(op) | FixedCompare::Int96Nanos(op) => eval_ord_simd::<8, _>(
            values,
            count,
            op,
            &s.i64s,
            &s.bloom,
            w,
            eval_i64_blocks,
            i64::from_le_bytes,
            |v| hash_u64(v.cast_unsigned()),
        ),
        FixedCompare::UnsignedInt64(op) => eval_ord_simd::<8, _>(
            values,
            count,
            op,
            &s.u64s,
            &s.bloom,
            w,
            eval_u64_blocks,
            u64::from_le_bytes,
            hash_u64,
        ),
        FixedCompare::Float(op) => eval_f32_kind(values, count, op, s, w),
        FixedCompare::Double(op) => eval_f64_kind(values, count, op, s, w),
        FixedCompare::Float16(op) => eval_f16_scalar(values, count, op, &s.f16s, w),
        FixedCompare::FloatTotal(op) => eval_f32_total_kind(values, count, op, s, w),
        FixedCompare::DoubleTotal(op) => eval_f64_total_kind(values, count, op, s, w),
        FixedCompare::Float16Total(op) => eval_ord_chunks::<2, _>(
            values,
            count,
            op,
            &s.u32s,
            |b| u32::from(f16_total_order_key(Float16::from_le_bytes(b))),
            w,
        ),
        FixedCompare::Decimal128(op) => {
            eval_ord_chunks::<16, _>(values, count, op, &s.i128s, i128::from_le_bytes, w)
        }
        FixedCompare::Decimal256(op) => {
            eval_ord_chunks::<32, _>(values, count, op, &s.d256s, Decimal256Key::from_le_bytes, w)
        }
    }
}

/// Evaluates `Float16` scalar comparisons over `count` 2-byte values in `values`.
#[inline(never)]
fn eval_f16_scalar(
    values: &[u8],
    count: u32,
    op: CompareOp<Float16>,
    in_values: &[Float16],
    out_words: &mut [u64],
) -> u32 {
    eval_float_chunks::<2, _>(
        values,
        count,
        op,
        in_values,
        Float16::from_le_bytes,
        Float16::is_nan,
        Float16::normalize_zero,
        Float16::total_cmp,
        out_words,
    )
}

/// Evaluates `CompareOp::In` with `in_values.len() > IN_BINARY_SEARCH_THRESHOLD` using a
/// SIMD `[min, max]` pre-filter over 64-element blocks, followed by the L1-resident blocked
/// bloom filter and exact `binary_search` verification.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "generic large-In kernel combining SIMD range pre-filter, bloom filter, and exact binary search"
)]
fn eval_in_large_simd<const N: usize, T: Copy + PartialOrd>(
    values: &[u8],
    count: u32,
    in_values: &[T],
    bloom: &InBloomFilter,
    out_words: &mut [u64],
    #[cfg_attr(not(target_endian = "little"), expect(unused_variables))] simd_eval_fn: fn(
        &[u8],
        usize,
        CompareOp<T>,
        &[T],
        &mut [u64],
    )
        -> u32,
    decode: impl Fn([u8; N]) -> T,
    is_nan: impl Fn(T) -> bool,
    normalize: impl Fn(T) -> T,
    cmp: impl Fn(&T, &T) -> Ordering,
    to_hash: impl Fn(T) -> u64,
) -> u32 {
    debug_assert!(in_values.len() > IN_BINARY_SEARCH_THRESHOLD);
    let min = in_values[0];
    let max = in_values[in_values.len() - 1];
    let (chunks, _) = values.as_chunks::<N>();
    debug_assert!(chunks.len() >= count as usize);
    let chunks = &chunks[..count as usize];
    let (blocks, tail) = chunks.as_chunks::<64>();
    let full_words = blocks.len();
    let use_bloom = bloom.active;
    let mut matched = 0_u32;

    #[cfg(target_endian = "little")]
    if full_words > 0 {
        let in_range = simd_eval_fn(
            values,
            full_words,
            CompareOp::Between {
                low: min,
                high: max,
            },
            &[],
            out_words,
        );
        if in_range > 0 {
            for (word_out, block) in out_words[..full_words].iter_mut().zip(blocks) {
                let range_mask = *word_out;
                if range_mask == 0 {
                    continue;
                }
                let mut word = 0_u64;
                if range_mask == u64::MAX {
                    for (bit, &raw) in block.iter().enumerate() {
                        let nv = normalize(decode(raw));
                        if (!use_bloom || bloom.might_contain(to_hash(nv)))
                            && in_values.binary_search_by(|x| cmp(x, &nv)).is_ok()
                        {
                            word |= 1_u64 << bit;
                        }
                    }
                } else {
                    let mut rem = range_mask;
                    // Bounded: every pass clears one set bit of `rem`.
                    while rem != 0 {
                        let bit = rem.trailing_zeros() as usize;
                        rem &= rem - 1;
                        let nv = normalize(decode(block[bit]));
                        if (!use_bloom || bloom.might_contain(to_hash(nv)))
                            && in_values.binary_search_by(|x| cmp(x, &nv)).is_ok()
                        {
                            word |= 1_u64 << bit;
                        }
                    }
                }
                *word_out = word;
                matched += word.count_ones();
            }
        }
    }

    #[cfg(not(target_endian = "little"))]
    for (word_out, block) in out_words[..full_words].iter_mut().zip(blocks) {
        let mut word = 0_u64;
        for (bit, &raw) in block.iter().enumerate() {
            let v = decode(raw);
            if !is_nan(v) {
                let nv = normalize(v);
                if cmp(&nv, &min) != Ordering::Less
                    && cmp(&nv, &max) != Ordering::Greater
                    && (!use_bloom || bloom.might_contain(to_hash(nv)))
                    && in_values.binary_search_by(|x| cmp(x, &nv)).is_ok()
                {
                    word |= 1_u64 << bit;
                }
            }
        }
        *word_out = word;
        matched += word.count_ones();
    }

    if !tail.is_empty() {
        let mut word = 0_u64;
        for (bit, &raw) in tail.iter().enumerate() {
            let v = decode(raw);
            if !is_nan(v) {
                let nv = normalize(v);
                if cmp(&nv, &min) != Ordering::Less
                    && cmp(&nv, &max) != Ordering::Greater
                    && (!use_bloom || bloom.might_contain(to_hash(nv)))
                    && in_values.binary_search_by(|x| cmp(x, &nv)).is_ok()
                {
                    word |= 1_u64 << bit;
                }
            }
        }
        out_words[full_words] = word;
        matched += word.count_ones();
    }

    matched
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "internal dispatch helper forwarding SIMD/scalar/order/hash callbacks for floating-point types"
)]
fn eval_float_simd<const W: usize, T: Copy + PartialOrd>(
    values: &[u8],
    count: u32,
    op: CompareOp<T>,
    in_values: &[T],
    bloom: &InBloomFilter,
    out_words: &mut [u64],
    simd_eval_fn: fn(&[u8], usize, CompareOp<T>, &[T], &mut [u64]) -> u32,
    scalar_eval_fn: fn(&[u8], u32, CompareOp<T>, &[T], &mut [u64]) -> u32,
    decode: impl Fn([u8; W]) -> T,
    is_nan: impl Fn(T) -> bool,
    normalize: impl Fn(T) -> T,
    cmp: impl Fn(&T, &T) -> Ordering,
    to_hash: impl Fn(T) -> u64,
) -> u32 {
    if matches!(op, CompareOp::In) && in_values.len() > IN_BINARY_SEARCH_THRESHOLD {
        return eval_in_large_simd::<W, _>(
            values,
            count,
            in_values,
            bloom,
            out_words,
            simd_eval_fn,
            decode,
            is_nan,
            normalize,
            cmp,
            to_hash,
        );
    }
    eval_with_simd_fallback::<W, _>(
        values,
        count,
        op,
        in_values,
        out_words,
        simd_eval_fn,
        |v, n, out| scalar_eval_fn(v, n, op, in_values, out),
    )
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "internal dispatch helper forwarding SIMD/scalar/hash callbacks for Ord fixed-width types"
)]
fn eval_ord_simd<const W: usize, T: Copy + Ord>(
    values: &[u8],
    count: u32,
    op: CompareOp<T>,
    in_values: &[T],
    bloom: &InBloomFilter,
    out_words: &mut [u64],
    simd_eval_fn: fn(&[u8], usize, CompareOp<T>, &[T], &mut [u64]) -> u32,
    decode: impl Fn([u8; W]) -> T,
    to_hash: impl Fn(T) -> u64,
) -> u32 {
    if matches!(op, CompareOp::In) && in_values.len() > IN_BINARY_SEARCH_THRESHOLD {
        return eval_in_large_simd::<W, _>(
            values,
            count,
            in_values,
            bloom,
            out_words,
            simd_eval_fn,
            decode,
            never_nan,
            identity,
            Ord::cmp,
            to_hash,
        );
    }
    eval_with_simd_fallback::<W, _>(
        values,
        count,
        op,
        in_values,
        out_words,
        simd_eval_fn,
        |v, n, w| eval_ord_chunks::<W, _>(v, n, op, in_values, &decode, w),
    )
}

/// Decoded fixed-width dictionary entry size for numeric / decimal / `INT96` comparisons.
const fn fixed_kind_width(fixed: FixedCompare) -> ValueWidth {
    match fixed {
        FixedCompare::SignedInt8(_) | FixedCompare::UnsignedInt8(_) => WIDTH_ONE,
        FixedCompare::SignedInt16(_)
        | FixedCompare::UnsignedInt16(_)
        | FixedCompare::Float16(_)
        | FixedCompare::Float16Total(_) => WIDTH_TWO,
        FixedCompare::SignedInt32(_)
        | FixedCompare::UnsignedInt32(_)
        | FixedCompare::Float(_)
        | FixedCompare::FloatTotal(_) => WIDTH_FOUR,
        FixedCompare::SignedInt64(_)
        | FixedCompare::UnsignedInt64(_)
        | FixedCompare::Double(_)
        | FixedCompare::DoubleTotal(_)
        | FixedCompare::Int96Nanos(_) => WIDTH_EIGHT,
        FixedCompare::Decimal128(_) => WIDTH_SIXTEEN,
        FixedCompare::Decimal256(_) => WIDTH_THIRTY_TWO,
    }
}

impl<'a> PreparedPredicate<'a> {
    /// Validates and prepares `predicate` once for a column with `order`, `stored_form`,
    /// `leaf_nullable`, and `float_order`, populating `in_scratch` for `Predicate::In`.
    pub(super) fn new(
        predicate: &Predicate<'a>,
        order: CompareOrder,
        stored_form: StoredForm,
        leaf_nullable: bool,
        float_order: FloatOrder,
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
                prepare_value_kind(predicate, order, stored_form, float_order, in_scratch)?
            }
        };
        Ok(Self(kind))
    }

    /// Extracts a non-`In` numeric comparison operator for encoding-native pushdown
    /// (`ALP`, `DELTA_BINARY_PACKED`, `BYTE_STREAM_SPLIT`).
    #[inline]
    pub(in crate::read::column) fn as_numeric_compare_op(&self) -> Option<NumericCompareOp> {
        let PreparedKind::Fixed(compare) = self.0 else {
            return None;
        };
        match compare {
            FixedCompare::SignedInt32(op) => to_scalar_compare_op(op).map(NumericCompareOp::Int32),
            FixedCompare::UnsignedInt32(op) => {
                to_scalar_compare_op(op).map(NumericCompareOp::UInt32)
            }
            FixedCompare::SignedInt64(op) => to_scalar_compare_op(op).map(NumericCompareOp::Int64),
            FixedCompare::UnsignedInt64(op) => {
                to_scalar_compare_op(op).map(NumericCompareOp::UInt64)
            }
            FixedCompare::Float(op) => to_scalar_compare_op(op).map(NumericCompareOp::Float),
            FixedCompare::Double(op) => to_scalar_compare_op(op).map(NumericCompareOp::Double),
            FixedCompare::FloatTotal(op) => to_scalar_compare_op(op)
                .map(|op| NumericCompareOp::FloatTotal(op.map(f32_from_total_order_key))),
            FixedCompare::DoubleTotal(op) => to_scalar_compare_op(op)
                .map(|op| NumericCompareOp::DoubleTotal(op.map(f64_from_total_order_key))),
            _ => None,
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

    /// Extracts a typed [`BytesPredicate`] when this predicate targets `BYTE_ARRAY` /
    /// `FIXED_LEN_BYTE_ARRAY` byte values.
    #[inline]
    pub(in crate::read::column) const fn as_bytes_predicate(&self) -> Option<BytesPredicate<'a>> {
        match self.0 {
            PreparedKind::Bytes(op) => Some(BytesPredicate(op)),
            _ => None,
        }
    }

    /// Evaluates this value predicate over `row_count` (`<= 2_048`) staged rows in
    /// `values` (and `offsets` for `BYTE_ARRAY`) into `out_mask`.
    ///
    /// `out_mask` must hold at least `row_count.div_ceil(64) * 8` bytes.
    pub(in crate::read::column) fn eval_staged_block(
        &self,
        values: &[u8],
        offsets: &[u8],
        row_count: u32,
        stored_form: StoredForm,
        in_scratch: &InScratch,
        out_mask: &mut [u8],
    ) {
        debug_assert!(row_count <= EVAL_BLOCK_MAX_ROWS);
        let byte_count = (row_count as usize).div_ceil(8);
        let word_count = (row_count as usize).div_ceil(64);
        debug_assert!(out_mask.len() >= word_count * 8);
        let mut words = [0_u64; EVAL_BLOCK_MAX_WORDS];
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
        for (dst, &word) in out_mask[..word_count * 8]
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(&words[..word_count])
        {
            *dst = word.to_le_bytes();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_fixed_matches_scalar_all_ops_and_tails() {
        for count in [0_u32, 1, 7, 63, 64, 65, 127, 128, 129, 256, 2_048, 2_049] {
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
                let scalar_n = eval_float_chunks::<8, _>(
                    &f64_bytes,
                    count,
                    op,
                    &scratch.f64s,
                    f64::from_le_bytes,
                    f64::is_nan,
                    normalize_f64,
                    cmp_f64,
                    &mut scalar_words,
                );
                assert_eq!(simd_n, scalar_n, "f64 count={count} op={op:?}");
                assert_eq!(simd_words, scalar_words, "f64 count={count} op={op:?}");
            }
        }
    }

    fn test_bit_at(mask: &[u8], i: usize) -> bool {
        (mask[i >> 3] >> (i & 7)) & 1 != 0
    }

    #[test]
    fn large_in_i32_and_u32_match_reference() {
        for set_len in [9_i32, 100, 1_000, 1_600] {
            let mut lits: Vec<Value<'_>> =
                (0..set_len).map(|i| Value::Int32(i * 19 - 500)).collect();
            lits.extend([
                Value::Int32(i32::MIN),
                Value::Int32(i32::MAX),
                Value::Int32(-500),
                Value::Int32(0),
            ]);
            let mut scratch = InScratch::default();
            let pred = PreparedPredicate::new(
                &Predicate::In(&lits),
                CompareOrder::SignedInt32,
                StoredForm::Fixed(WIDTH_FOUR),
                false,
                FloatOrder::Sql,
                &mut scratch,
            )
            .unwrap();
            let expected_set: std::collections::HashSet<i32> = lits
                .iter()
                .map(|v| match *v {
                    Value::Int32(n) => n,
                    _ => unreachable!(),
                })
                .collect();
            let mut rows = vec![
                i32::MIN,
                i32::MIN + 1,
                -501,
                -500,
                -1,
                0,
                1,
                i32::MAX - 1,
                i32::MAX,
            ];
            rows.extend((0_i32..64).map(|i| 1_000_000 + i));
            rows.extend((0_i32..256).flat_map(|i| [i * 19 - 500, i * 19 - 499]));
            rows.extend((0_i32..131).map(|i| i - 600));
            let raw: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut mask = vec![0_u8; rows.len().div_ceil(64) * 8];
            pred.eval_staged_block(
                &raw,
                &[],
                u32::try_from(rows.len()).unwrap(),
                StoredForm::Fixed(WIDTH_FOUR),
                &scratch,
                &mut mask,
            );
            for (i, &val) in rows.iter().enumerate() {
                assert_eq!(
                    test_bit_at(&mask, i),
                    expected_set.contains(&val),
                    "i32 set_len={set_len} row={i} val={val}"
                );
            }
        }

        let mut u32_lits: Vec<Value<'_>> = (0..100_u32)
            .map(|i| Value::Int32((i * 1_009).cast_signed()))
            .collect();
        u32_lits.extend([Value::Int32(u32::MAX.cast_signed()), Value::Int32(0)]);
        let mut scratch = InScratch::default();
        let pred = PreparedPredicate::new(
            &Predicate::In(&u32_lits),
            CompareOrder::UnsignedInt32,
            StoredForm::Fixed(WIDTH_FOUR),
            false,
            FloatOrder::Sql,
            &mut scratch,
        )
        .unwrap();
        let expected_set: std::collections::HashSet<u32> = u32_lits
            .iter()
            .map(|v| match *v {
                Value::Int32(n) => n.cast_unsigned(),
                _ => unreachable!(),
            })
            .collect();
        let mut rows: Vec<u32> = (0..200_u32).map(|i| i * 504).collect();
        rows.extend([0, 1, u32::MAX - 1, u32::MAX, 1_009, 1_010]);
        let raw: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut mask = vec![0_u8; rows.len().div_ceil(64) * 8];
        pred.eval_staged_block(
            &raw,
            &[],
            u32::try_from(rows.len()).unwrap(),
            StoredForm::Fixed(WIDTH_FOUR),
            &scratch,
            &mut mask,
        );
        for (i, &val) in rows.iter().enumerate() {
            assert_eq!(
                test_bit_at(&mask, i),
                expected_set.contains(&val),
                "u32 row={i}"
            );
        }
    }

    #[test]
    fn large_in_i64_and_u64_match_reference() {
        for set_len in [9_i64, 100, 1_000] {
            let mut lits: Vec<Value<'_>> = (0..set_len)
                .map(|i| Value::Int64(i * 9_731 - 10_000))
                .collect();
            lits.extend([
                Value::Int64(i64::MIN),
                Value::Int64(i64::MAX),
                Value::Int64(-10_000),
            ]);
            let mut scratch = InScratch::default();
            let pred = PreparedPredicate::new(
                &Predicate::In(&lits),
                CompareOrder::SignedInt64,
                StoredForm::Fixed(WIDTH_EIGHT),
                false,
                FloatOrder::Sql,
                &mut scratch,
            )
            .unwrap();
            let expected_set: std::collections::HashSet<i64> = lits
                .iter()
                .map(|v| match *v {
                    Value::Int64(n) => n,
                    _ => unreachable!(),
                })
                .collect();
            let mut rows = vec![
                i64::MIN,
                i64::MIN + 1,
                -10_001,
                -10_000,
                0,
                i64::MAX - 1,
                i64::MAX,
            ];
            for i in 0_i64..200 {
                rows.push(i * 9_731 - 10_000);
                rows.push(i * 9_731 - 9_999);
            }
            let raw: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut mask = vec![0_u8; rows.len().div_ceil(64) * 8];
            pred.eval_staged_block(
                &raw,
                &[],
                u32::try_from(rows.len()).unwrap(),
                StoredForm::Fixed(WIDTH_EIGHT),
                &scratch,
                &mut mask,
            );
            for (i, &val) in rows.iter().enumerate() {
                assert_eq!(
                    test_bit_at(&mask, i),
                    expected_set.contains(&val),
                    "i64 set_len={set_len} row={i} val={val}"
                );
            }
        }
    }

    #[test]
    fn large_in_f32_handles_signed_zero_and_nan() {
        let mut f32_lits: Vec<Value<'_>> = (0..100_u16)
            .map(|i| Value::Float(f32::from(i) * 0.5 - 25.0))
            .collect();
        f32_lits.extend([
            Value::Float(-0.0),
            Value::Float(f32::NAN),
            Value::Float(f32::NEG_INFINITY),
            Value::Float(f32::INFINITY),
        ]);
        let mut scratch = InScratch::default();
        let pred = PreparedPredicate::new(
            &Predicate::In(&f32_lits),
            CompareOrder::Float,
            StoredForm::Fixed(WIDTH_FOUR),
            false,
            FloatOrder::Sql,
            &mut scratch,
        )
        .unwrap();
        let mut rows = vec![
            f32::NAN,
            f32::from_bits(0x7FC0_0001),
            -0.0_f32,
            0.0_f32,
            f32::NEG_INFINITY,
            f32::INFINITY,
            -100.0,
            100.0,
        ];
        rows.extend((0..200_u16).map(|i| f32::from(i) * 0.25 - 30.0));
        let raw: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut mask = vec![0_u8; rows.len().div_ceil(64) * 8];
        pred.eval_staged_block(
            &raw,
            &[],
            u32::try_from(rows.len()).unwrap(),
            StoredForm::Fixed(WIDTH_FOUR),
            &scratch,
            &mut mask,
        );
        for (i, &val) in rows.iter().enumerate() {
            let want = !val.is_nan()
                && f32_lits.iter().any(|v| match *v {
                    Value::Float(lit) => {
                        !lit.is_nan()
                            && normalize_f32(val).to_bits() == normalize_f32(lit).to_bits()
                    }
                    _ => false,
                });
            assert_eq!(test_bit_at(&mask, i), want, "f32 row={i} val={val}");
        }
    }

    #[test]
    fn large_in_f64_handles_signed_zero_and_nan() {
        let mut f64_lits: Vec<Value<'_>> = (0..100_u16)
            .map(|i| Value::Double(f64::from(i) * 0.5 - 25.0))
            .collect();
        f64_lits.extend([
            Value::Double(-0.0),
            Value::Double(f64::NAN),
            Value::Double(f64::NEG_INFINITY),
            Value::Double(f64::INFINITY),
        ]);
        let mut scratch = InScratch::default();
        let pred = PreparedPredicate::new(
            &Predicate::In(&f64_lits),
            CompareOrder::Double,
            StoredForm::Fixed(WIDTH_EIGHT),
            false,
            FloatOrder::Sql,
            &mut scratch,
        )
        .unwrap();
        let mut rows = vec![
            f64::NAN,
            -0.0_f64,
            0.0_f64,
            f64::NEG_INFINITY,
            f64::INFINITY,
            -100.0,
            100.0,
        ];
        rows.extend((0..200_u16).map(|i| f64::from(i) * 0.25 - 30.0));
        let raw: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut mask = vec![0_u8; rows.len().div_ceil(64) * 8];
        pred.eval_staged_block(
            &raw,
            &[],
            u32::try_from(rows.len()).unwrap(),
            StoredForm::Fixed(WIDTH_EIGHT),
            &scratch,
            &mut mask,
        );
        for (i, &val) in rows.iter().enumerate() {
            let want = !val.is_nan()
                && f64_lits.iter().any(|v| match *v {
                    Value::Double(lit) => {
                        !lit.is_nan()
                            && normalize_f64(val).to_bits() == normalize_f64(lit).to_bits()
                    }
                    _ => false,
                });
            assert_eq!(test_bit_at(&mask, i), want, "f64 row={i} val={val}");
        }
    }

    #[test]
    fn total_order_key_round_trip_and_monotonicity() {
        let f32_edges = [
            f32::from_bits(0xFFFF_FFFF),
            -f32::NAN,
            f32::from_bits(0xFF80_0001),
            f32::NEG_INFINITY,
            -f32::MAX,
            -1.0,
            -f32::MIN_POSITIVE,
            f32::from_bits(0x8000_0001),
            -0.0_f32,
            0.0_f32,
            f32::from_bits(0x0000_0001),
            f32::MIN_POSITIVE,
            1.0,
            f32::MAX,
            f32::INFINITY,
            f32::from_bits(0x7F80_0001),
            f32::NAN,
            f32::from_bits(0x7FFF_FFFF),
        ];
        for (i, &a) in f32_edges.iter().enumerate() {
            let ka = f32_total_order_key(a);
            assert_eq!(f32_from_total_order_key(ka).to_bits(), a.to_bits());
            for (j, &b) in f32_edges.iter().enumerate() {
                let kb = f32_total_order_key(b);
                assert_eq!(ka.cmp(&kb), a.total_cmp(&b), "f32 i={i} j={j}");
                assert_eq!(ka.cmp(&kb), i.cmp(&j), "f32 order i={i} j={j}");
            }
        }

        let f64_edges = [
            f64::from_bits(0xFFFF_FFFF_FFFF_FFFF),
            -f64::NAN,
            f64::from_bits(0xFFF0_0000_0000_0001),
            f64::NEG_INFINITY,
            -f64::MAX,
            -1.0,
            -f64::MIN_POSITIVE,
            f64::from_bits(0x8000_0000_0000_0001),
            -0.0_f64,
            0.0_f64,
            f64::from_bits(0x0000_0000_0000_0001),
            f64::MIN_POSITIVE,
            1.0,
            f64::MAX,
            f64::INFINITY,
            f64::from_bits(0x7FF0_0000_0000_0001),
            f64::NAN,
            f64::from_bits(0x7FFF_FFFF_FFFF_FFFF),
        ];
        for (i, &a) in f64_edges.iter().enumerate() {
            let ka = f64_total_order_key(a);
            assert_eq!(f64_from_total_order_key(ka).to_bits(), a.to_bits());
            for (j, &b) in f64_edges.iter().enumerate() {
                let kb = f64_total_order_key(b);
                assert_eq!(ka.cmp(&kb), a.total_cmp(&b), "f64 i={i} j={j}");
                assert_eq!(ka.cmp(&kb), i.cmp(&j), "f64 order i={i} j={j}");
            }
        }

        let f16_edges = [
            0xFFFF_u16, 0xFE00, 0xFC01, 0xFC00, 0xBC00, 0x8001, 0x8000, 0x0000, 0x0001, 0x3C00,
            0x7C00, 0x7C01, 0x7E00, 0x7FFF,
        ];
        for (i, &a) in f16_edges.iter().enumerate() {
            let fa = Float16::from_bits(a);
            let ka = f16_total_order_key(fa);
            for (j, &b) in f16_edges.iter().enumerate() {
                let fb = Float16::from_bits(b);
                let kb = f16_total_order_key(fb);
                assert_eq!(ka.cmp(&kb), fa.total_cmp(fb), "f16 i={i} j={j}");
                assert_eq!(ka.cmp(&kb), i.cmp(&j), "f16 order i={i} j={j}");
            }
        }
    }

    fn eval_total_ref<T: Copy>(
        val: T,
        pred: &Predicate<'_>,
        extract: fn(Value<'_>) -> T,
        cmp: fn(T, T) -> Ordering,
    ) -> bool {
        match *pred {
            Predicate::Eq(v) => cmp(val, extract(v)) == Ordering::Equal,
            Predicate::NotEq(v) => cmp(val, extract(v)) != Ordering::Equal,
            Predicate::Lt(v) => cmp(val, extract(v)) == Ordering::Less,
            Predicate::LtEq(v) => cmp(val, extract(v)) != Ordering::Greater,
            Predicate::Gt(v) => cmp(val, extract(v)) == Ordering::Greater,
            Predicate::GtEq(v) => cmp(val, extract(v)) != Ordering::Less,
            Predicate::Between { low, high } => {
                cmp(val, extract(low)) != Ordering::Less
                    && cmp(val, extract(high)) != Ordering::Greater
            }
            Predicate::In(vs) => vs.iter().any(|&v| cmp(val, extract(v)) == Ordering::Equal),
            _ => unreachable!(),
        }
    }

    #[test]
    fn float_total_order_simd_and_large_in_match_total_cmp() {
        let f32_palette = [
            f32::from_bits(0xFFFF_FFFF),
            -f32::NAN,
            f32::NEG_INFINITY,
            -2.5,
            -0.0_f32,
            0.0_f32,
            2.5,
            f32::INFINITY,
            f32::NAN,
            f32::from_bits(0x7FFF_FFFF),
        ];
        let mut f32_rows: Vec<f32> = (0..131)
            .map(|i| f32_palette[i % f32_palette.len()])
            .collect();
        f32_rows.extend((0..32_u16).map(|i| f32::from(i) * 0.5 - 8.0));
        let f32_raw: Vec<u8> = f32_rows.iter().flat_map(|v| v.to_le_bytes()).collect();
        let small_in = [
            Value::Float(-0.0),
            Value::Float(f32::NAN),
            Value::Float(-f32::NAN),
        ];
        let mut large_in: Vec<Value<'_>> = (0..20_u16)
            .map(|i| Value::Float(f32::from(i) - 5.0))
            .collect();
        large_in.extend([
            Value::Float(-0.0),
            Value::Float(f32::NAN),
            Value::Float(f32::from_bits(0xFFFF_FFFF)),
        ]);
        let preds = [
            Predicate::Eq(Value::Float(-0.0)),
            Predicate::Eq(Value::Float(0.0)),
            Predicate::Eq(Value::Float(f32::NAN)),
            Predicate::NotEq(Value::Float(-f32::NAN)),
            Predicate::Lt(Value::Float(0.0)),
            Predicate::LtEq(Value::Float(-0.0)),
            Predicate::Gt(Value::Float(-0.0)),
            Predicate::GtEq(Value::Float(f32::NAN)),
            Predicate::Between {
                low: Value::Float(-f32::NAN),
                high: Value::Float(-0.0),
            },
            Predicate::Between {
                low: Value::Float(f32::NAN),
                high: Value::Float(-f32::NAN),
            },
            Predicate::In(&small_in),
            Predicate::In(&large_in),
        ];
        let mut scratch = InScratch::default();
        for pred in &preds {
            let prepared = PreparedPredicate::new(
                pred,
                CompareOrder::Float,
                StoredForm::Fixed(WIDTH_FOUR),
                false,
                FloatOrder::Total,
                &mut scratch,
            )
            .unwrap();
            let mut mask = vec![0_u8; f32_rows.len().div_ceil(64) * 8];
            prepared.eval_staged_block(
                &f32_raw,
                &[],
                u32::try_from(f32_rows.len()).unwrap(),
                StoredForm::Fixed(WIDTH_FOUR),
                &scratch,
                &mut mask,
            );
            for (i, &val) in f32_rows.iter().enumerate() {
                let want = eval_total_ref(
                    val,
                    pred,
                    |v| match v {
                        Value::Float(f) => f,
                        _ => unreachable!(),
                    },
                    |a, b| a.total_cmp(&b),
                );
                assert_eq!(
                    test_bit_at(&mask, i),
                    want,
                    "f32 total pred={pred:?} row={i}"
                );
            }
        }
    }

    #[test]
    fn double_total_order_match_total_cmp() {
        let f64_palette = [
            f64::from_bits(0xFFFF_FFFF_FFFF_FFFF),
            -f64::NAN,
            f64::NEG_INFINITY,
            -1.0,
            -0.0_f64,
            0.0_f64,
            1.0,
            f64::INFINITY,
            f64::NAN,
            f64::from_bits(0x7FFF_FFFF_FFFF_FFFF),
        ];
        let f64_rows: Vec<f64> = (0..135)
            .map(|i| f64_palette[i % f64_palette.len()])
            .collect();
        let f64_raw: Vec<u8> = f64_rows.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut large_in: Vec<Value<'_>> = (0..15_u16)
            .map(|i| Value::Double(f64::from(i) - 5.0))
            .collect();
        large_in.extend([Value::Double(-0.0), Value::Double(f64::NAN)]);
        let f64_preds = [
            Predicate::Eq(Value::Double(-0.0)),
            Predicate::Eq(Value::Double(f64::NAN)),
            Predicate::Lt(Value::Double(0.0)),
            Predicate::Gt(Value::Double(-0.0)),
            Predicate::Between {
                low: Value::Double(-0.0),
                high: Value::Double(f64::NAN),
            },
            Predicate::In(&large_in),
        ];
        let mut scratch = InScratch::default();
        for pred in &f64_preds {
            let prepared = PreparedPredicate::new(
                pred,
                CompareOrder::Double,
                StoredForm::Fixed(WIDTH_EIGHT),
                false,
                FloatOrder::Total,
                &mut scratch,
            )
            .unwrap();
            let mut mask = vec![0_u8; f64_rows.len().div_ceil(64) * 8];
            prepared.eval_staged_block(
                &f64_raw,
                &[],
                u32::try_from(f64_rows.len()).unwrap(),
                StoredForm::Fixed(WIDTH_EIGHT),
                &scratch,
                &mut mask,
            );
            for (i, &val) in f64_rows.iter().enumerate() {
                let want = eval_total_ref(
                    val,
                    pred,
                    |v| match v {
                        Value::Double(f) => f,
                        _ => unreachable!(),
                    },
                    |a, b| a.total_cmp(&b),
                );
                assert_eq!(
                    test_bit_at(&mask, i),
                    want,
                    "f64 total pred={pred:?} row={i}"
                );
            }
        }
    }

    #[test]
    fn float16_total_order_match_total_cmp() {
        let f16_palette: [u16; 8] = [
            0xFE00, 0xFC00, 0xBC00, 0x8000, 0x0000, 0x3C00, 0x7C00, 0x7E00,
        ];
        let f16_rows: Vec<u16> = (0..75)
            .map(|i| f16_palette[i % f16_palette.len()])
            .collect();
        let f16_raw: Vec<u8> = f16_rows.iter().flat_map(|v| v.to_le_bytes()).collect();
        let neg_zero = 0x8000_u16.to_le_bytes();
        let pos_zero = 0x0000_u16.to_le_bytes();
        let pos_nan = 0x7E00_u16.to_le_bytes();
        let f16_preds = [
            Predicate::Eq(Value::FixedLenByteArray(&neg_zero)),
            Predicate::Eq(Value::FixedLenByteArray(&pos_nan)),
            Predicate::Lt(Value::FixedLenByteArray(&pos_zero)),
            Predicate::Gt(Value::FixedLenByteArray(&neg_zero)),
            Predicate::Between {
                low: Value::FixedLenByteArray(&neg_zero),
                high: Value::FixedLenByteArray(&pos_nan),
            },
        ];
        let mut scratch = InScratch::default();
        for pred in &f16_preds {
            let prepared = PreparedPredicate::new(
                pred,
                CompareOrder::Float16,
                StoredForm::Fixed(WIDTH_TWO),
                false,
                FloatOrder::Total,
                &mut scratch,
            )
            .unwrap();
            let mut mask = vec![0_u8; f16_rows.len().div_ceil(64) * 8];
            prepared.eval_staged_block(
                &f16_raw,
                &[],
                u32::try_from(f16_rows.len()).unwrap(),
                StoredForm::Fixed(WIDTH_TWO),
                &scratch,
                &mut mask,
            );
            for (i, &bits) in f16_rows.iter().enumerate() {
                let want = eval_total_ref(
                    Float16::from_bits(bits),
                    pred,
                    |v| extract_f16(v).unwrap(),
                    Float16::total_cmp,
                );
                assert_eq!(
                    test_bit_at(&mask, i),
                    want,
                    "f16 total pred={pred:?} row={i}"
                );
            }
        }
    }
}
