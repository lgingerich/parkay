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
use crate::primitives::float16::Float16;
use crate::pruning::{Predicate, Value};
use crate::types::PhysicalType;

/// Stored byte width of IEEE 754 `FLOAT16`.
const WIDTH_TWO: ValueWidth = match ValueWidth::new(2) {
    Some(w) => w,
    None => unreachable!(),
};

/// Element count above which `Predicate::In` switches from linear scan to hash probing
/// (for 32/64-bit numeric columns) or binary search (for wider/byte columns).
const IN_BINARY_SEARCH_THRESHOLD: usize = 8;

/// 32-bit Fibonacci / Knuth multiplicative hash constant (`floor(2^32 / phi)`).
const FIB_HASH_32: u32 = 0x9E37_79B9;

/// 64-bit Fibonacci / Knuth multiplicative hash constant (`floor(2^64 / phi)`).
const FIB_HASH_64: u64 = 0x9E37_79B9_7F4A_7C15;

/// Reusable L1-resident open-addressed hash table for 32-bit and 64-bit `Predicate::In`
/// value sets exceeding [`IN_BINARY_SEARCH_THRESHOLD`].
///
/// Sized to `(unique_len * 2).next_power_of_two()` (load factor <= 50%) so linear probing
/// is guaranteed to terminate at an unoccupied slot.
#[derive(Debug, Default)]
struct InHashTable {
    keys: Vec<u64>,
    occupied: Vec<u64>,
    mask: usize,
    shift_32: u32,
    shift_64: u32,
}

impl InHashTable {
    fn reset(&mut self, unique_len: usize) {
        debug_assert!(unique_len > 0);
        let capacity = unique_len.saturating_mul(2).next_power_of_two();
        debug_assert!(capacity >= 2);
        let word_count = capacity.div_ceil(64);
        self.keys.resize(capacity, 0);
        self.occupied.clear();
        self.occupied.resize(word_count, 0);
        let log2_cap = capacity.trailing_zeros();
        self.mask = capacity - 1;
        self.shift_32 = 32_u32.saturating_sub(log2_cap);
        self.shift_64 = 64_u32.saturating_sub(log2_cap);
    }

    fn build_32(&mut self, keys: impl Iterator<Item = u32>, unique_len: usize) {
        self.reset(unique_len);
        let mask = self.mask;
        let shift = self.shift_32;
        for key in keys {
            let mut slot = ((key.wrapping_mul(FIB_HASH_32) >> shift) as usize) & mask;
            // Bounded: load factor is <= 50%, so at least half the slots are unoccupied.
            while (self.occupied[slot >> 6] & (1_u64 << (slot & 63))) != 0 {
                slot = (slot + 1) & mask;
            }
            self.occupied[slot >> 6] |= 1_u64 << (slot & 63);
            self.keys[slot] = u64::from(key);
        }
    }

    fn build_64(&mut self, keys: impl Iterator<Item = u64>, unique_len: usize) {
        self.reset(unique_len);
        let mask = self.mask;
        let shift = self.shift_64;
        for key in keys {
            let mut slot = ((key.wrapping_mul(FIB_HASH_64) >> shift) as usize) & mask;
            // Bounded: load factor is <= 50%, so at least half the slots are unoccupied.
            while (self.occupied[slot >> 6] & (1_u64 << (slot & 63))) != 0 {
                slot = (slot + 1) & mask;
            }
            self.occupied[slot >> 6] |= 1_u64 << (slot & 63);
            self.keys[slot] = key;
        }
    }

    #[inline(always)]
    fn contains_32(&self, key: u32) -> bool {
        let key_u64 = u64::from(key);
        let mask = self.mask;
        let keys = self.keys.as_slice();
        let occupied = self.occupied.as_slice();
        let mut slot = ((key.wrapping_mul(FIB_HASH_32) >> self.shift_32) as usize) & mask;
        // Bounded: load factor is <= 50%, so probing always reaches an unoccupied slot.
        loop {
            if (occupied[slot >> 6] & (1_u64 << (slot & 63))) == 0 {
                return false;
            }
            if keys[slot] == key_u64 {
                return true;
            }
            slot = (slot + 1) & mask;
        }
    }

    #[inline(always)]
    fn contains_64(&self, key: u64) -> bool {
        let mask = self.mask;
        let keys = self.keys.as_slice();
        let occupied = self.occupied.as_slice();
        let mut slot = ((key.wrapping_mul(FIB_HASH_64) >> self.shift_64) as usize) & mask;
        // Bounded: load factor is <= 50%, so probing always reaches an unoccupied slot.
        loop {
            if (occupied[slot >> 6] & (1_u64 << (slot & 63))) == 0 {
                return false;
            }
            if keys[slot] == key {
                return true;
            }
            slot = (slot + 1) & mask;
        }
    }
}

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
    hash_table: InHashTable,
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

/// Byte-slice comparison operator over already-validated literals.
#[derive(Debug, Clone, Copy)]
enum BytesCompare<'a> {
    Eq(&'a [u8]),
    NotEq(&'a [u8]),
    Lt(&'a [u8]),
    LtEq(&'a [u8]),
    Gt(&'a [u8]),
    GtEq(&'a [u8]),
    Between { low: &'a [u8], high: &'a [u8] },
    In(&'a [Value<'a>]),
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

/// Populates `hash_table` for a 32-bit `Predicate::In` exceeding
/// [`IN_BINARY_SEARCH_THRESHOLD`] and wraps `op` into [`PreparedKind`].
fn prepare_hashed_32<'a, T: Copy>(
    op: PreparedOp<T>,
    in_values: &[T],
    hash_table: &mut InHashTable,
    to_key: impl Fn(T) -> u32,
    wrap: impl FnOnce(CompareOp<T>) -> FixedCompare,
) -> PreparedKind<'a> {
    if matches!(op, PreparedOp::Op(CompareOp::In)) && in_values.len() > IN_BINARY_SEARCH_THRESHOLD {
        hash_table.build_32(in_values.iter().map(|&v| to_key(v)), in_values.len());
    }
    wrap_fixed_op(op, wrap)
}

/// Populates `hash_table` for a 64-bit `Predicate::In` exceeding
/// [`IN_BINARY_SEARCH_THRESHOLD`] and wraps `op` into [`PreparedKind`].
fn prepare_hashed_64<'a, T: Copy>(
    op: PreparedOp<T>,
    in_values: &[T],
    hash_table: &mut InHashTable,
    to_key: impl Fn(T) -> u64,
    wrap: impl FnOnce(CompareOp<T>) -> FixedCompare,
) -> PreparedKind<'a> {
    if matches!(op, PreparedOp::Op(CompareOp::In)) && in_values.len() > IN_BINARY_SEARCH_THRESHOLD {
        hash_table.build_64(in_values.iter().map(|&v| to_key(v)), in_values.len());
    }
    wrap_fixed_op(op, wrap)
}

/// Evaluates a hashed `Predicate::In` over `count` fixed-width `N`-byte values in `values`.
#[inline]
fn eval_hashed_in_chunks<const N: usize, T: Copy>(
    values: &[u8],
    count: u32,
    decode: impl Fn([u8; N]) -> T,
    probe: impl Fn(T) -> bool,
    out_words: &mut [u64],
) -> u32 {
    let (chunks, _) = values.as_chunks::<N>();
    debug_assert!(chunks.len() >= count as usize);
    pack_chunk_matches_scalar(&chunks[..count as usize], decode, probe, out_words)
}

/// Evaluates a 32-bit integer [`CompareOp`], probing `hash_table` for large `In` sets.
#[inline]
fn eval_ord_hashed_32<T: Copy + Ord>(
    values: &[u8],
    count: u32,
    op: CompareOp<T>,
    in_values: &[T],
    hash_table: &InHashTable,
    decode: impl Fn([u8; 4]) -> T,
    out_words: &mut [u64],
) -> u32 {
    if matches!(op, CompareOp::In) && in_values.len() > IN_BINARY_SEARCH_THRESHOLD {
        debug_assert!(hash_table.keys.len().is_power_of_two());
        debug_assert_eq!(hash_table.mask, hash_table.keys.len() - 1);
        eval_hashed_in_chunks::<4, _>(
            values,
            count,
            u32::from_le_bytes,
            |k| hash_table.contains_32(k),
            out_words,
        )
    } else {
        eval_ord_chunks::<4, _>(values, count, op, in_values, decode, out_words)
    }
}

/// Evaluates a 64-bit integer [`CompareOp`], probing `hash_table` for large `In` sets.
#[inline]
fn eval_ord_hashed_64<T: Copy + Ord>(
    values: &[u8],
    count: u32,
    op: CompareOp<T>,
    in_values: &[T],
    hash_table: &InHashTable,
    decode: impl Fn([u8; 8]) -> T,
    out_words: &mut [u64],
) -> u32 {
    if matches!(op, CompareOp::In) && in_values.len() > IN_BINARY_SEARCH_THRESHOLD {
        debug_assert!(hash_table.keys.len().is_power_of_two());
        debug_assert_eq!(hash_table.mask, hash_table.keys.len() - 1);
        eval_hashed_in_chunks::<8, _>(
            values,
            count,
            u64::from_le_bytes,
            |k| hash_table.contains_64(k),
            out_words,
        )
    } else {
        eval_ord_chunks::<8, _>(values, count, op, in_values, decode, out_words)
    }
}

/// Evaluates an `f32` [`CompareOp`], probing `hash_table` for large `In` sets while
/// preserving SQL `NaN` and `-0.0 == +0.0` semantics.
#[inline]
fn eval_f32_hashed(
    values: &[u8],
    count: u32,
    op: CompareOp<f32>,
    in_values: &[f32],
    hash_table: &InHashTable,
    out_words: &mut [u64],
) -> u32 {
    if matches!(op, CompareOp::In) && in_values.len() > IN_BINARY_SEARCH_THRESHOLD {
        debug_assert!(hash_table.keys.len().is_power_of_two());
        debug_assert_eq!(hash_table.mask, hash_table.keys.len() - 1);
        eval_hashed_in_chunks::<4, _>(
            values,
            count,
            f32::from_le_bytes,
            |v| !v.is_nan() && hash_table.contains_32(normalize_f32(v).to_bits()),
            out_words,
        )
    } else {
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
}

/// Evaluates an `f64` [`CompareOp`], probing `hash_table` for large `In` sets while
/// preserving SQL `NaN` and `-0.0 == +0.0` semantics.
#[inline]
fn eval_f64_hashed(
    values: &[u8],
    count: u32,
    op: CompareOp<f64>,
    in_values: &[f64],
    hash_table: &InHashTable,
    out_words: &mut [u64],
) -> u32 {
    if matches!(op, CompareOp::In) && in_values.len() > IN_BINARY_SEARCH_THRESHOLD {
        debug_assert!(hash_table.keys.len().is_power_of_two());
        debug_assert_eq!(hash_table.mask, hash_table.keys.len() - 1);
        eval_hashed_in_chunks::<8, _>(
            values,
            count,
            f64::from_le_bytes,
            |v| !v.is_nan() && hash_table.contains_64(normalize_f64(v).to_bits()),
            out_words,
        )
    } else {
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
}

/// Prepares a 32-bit or 64-bit numeric predicate into a [`PreparedKind`], building the
/// open-addressed hash table in `in_scratch` when `Predicate::In` exceeds
/// [`IN_BINARY_SEARCH_THRESHOLD`].
fn prepare_hashed_numeric<'a>(
    predicate: &Predicate<'a>,
    order: CompareOrder,
    in_scratch: &mut InScratch,
    err: impl Fn(Value<'a>) -> ReadError,
) -> Result<PreparedKind<'a>, ReadError> {
    Ok(match order {
        CompareOrder::SignedInt32 => {
            let op = prepare_ord_op(predicate, &mut in_scratch.i32s, extract_i32, err)?;
            prepare_hashed_32(
                op,
                &in_scratch.i32s,
                &mut in_scratch.hash_table,
                i32::cast_unsigned,
                FixedCompare::SignedInt32,
            )
        }
        CompareOrder::UnsignedInt32 => {
            let op = prepare_ord_op(predicate, &mut in_scratch.u32s, extract_u32, err)?;
            prepare_hashed_32(
                op,
                &in_scratch.u32s,
                &mut in_scratch.hash_table,
                identity,
                FixedCompare::UnsignedInt32,
            )
        }
        CompareOrder::SignedInt64 => {
            let op = prepare_ord_op(predicate, &mut in_scratch.i64s, extract_i64, err)?;
            prepare_hashed_64(
                op,
                &in_scratch.i64s,
                &mut in_scratch.hash_table,
                i64::cast_unsigned,
                FixedCompare::SignedInt64,
            )
        }
        CompareOrder::UnsignedInt64 => {
            let op = prepare_ord_op(predicate, &mut in_scratch.u64s, extract_u64, err)?;
            prepare_hashed_64(
                op,
                &in_scratch.u64s,
                &mut in_scratch.hash_table,
                identity,
                FixedCompare::UnsignedInt64,
            )
        }
        CompareOrder::Float => {
            let op = prepare_fixed_op(
                predicate,
                &mut in_scratch.f32s,
                extract_f32,
                err,
                f32::is_nan,
                normalize_f32,
                f32::total_cmp,
            )?;
            prepare_hashed_32(
                op,
                &in_scratch.f32s,
                &mut in_scratch.hash_table,
                f32::to_bits,
                FixedCompare::Float,
            )
        }
        CompareOrder::Double => {
            let op = prepare_fixed_op(
                predicate,
                &mut in_scratch.f64s,
                extract_f64,
                err,
                f64::is_nan,
                normalize_f64,
                f64::total_cmp,
            )?;
            prepare_hashed_64(
                op,
                &in_scratch.f64s,
                &mut in_scratch.hash_table,
                f64::to_bits,
                FixedCompare::Double,
            )
        }
        CompareOrder::Boolean
        | CompareOrder::Int96Nanos
        | CompareOrder::Float16
        | CompareOrder::Bytes
        | CompareOrder::Decimal128
        | CompareOrder::Decimal256 => {
            debug_assert!(false, "non-hashed order passed to prepare_hashed_numeric");
            PreparedKind::AlwaysFalse
        }
    })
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
        CompareOrder::SignedInt32
        | CompareOrder::UnsignedInt32
        | CompareOrder::SignedInt64
        | CompareOrder::UnsignedInt64
        | CompareOrder::Float
        | CompareOrder::Double => prepare_hashed_numeric(predicate, order, in_scratch, err)?,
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
    };
    Ok(match (m_false, m_true) {
        (false, false) => PreparedKind::AlwaysFalse,
        (true, true) => PreparedKind::IsNotNull,
        (false, true) => PreparedKind::Boolean(true),
        (true, false) => PreparedKind::Boolean(false),
    })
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
        FixedCompare::SignedInt32(op) => eval_ord_hashed_32(
            values,
            count,
            op,
            &in_scratch.i32s,
            &in_scratch.hash_table,
            i32::from_le_bytes,
            out_words,
        ),
        FixedCompare::UnsignedInt32(op) => eval_ord_hashed_32(
            values,
            count,
            op,
            &in_scratch.u32s,
            &in_scratch.hash_table,
            u32::from_le_bytes,
            out_words,
        ),
        FixedCompare::SignedInt64(op) => eval_ord_hashed_64(
            values,
            count,
            op,
            &in_scratch.i64s,
            &in_scratch.hash_table,
            i64::from_le_bytes,
            out_words,
        ),
        FixedCompare::Int96Nanos(op) => eval_ord_chunks::<8, _>(
            values,
            count,
            op,
            &in_scratch.i64s,
            i64::from_le_bytes,
            out_words,
        ),
        FixedCompare::UnsignedInt64(op) => eval_ord_hashed_64(
            values,
            count,
            op,
            &in_scratch.u64s,
            &in_scratch.hash_table,
            u64::from_le_bytes,
            out_words,
        ),
        FixedCompare::Float(op) => eval_f32_hashed(
            values,
            count,
            op,
            &in_scratch.f32s,
            &in_scratch.hash_table,
            out_words,
        ),
        FixedCompare::Double(op) => eval_f64_hashed(
            values,
            count,
            op,
            &in_scratch.f64s,
            &in_scratch.hash_table,
            out_words,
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
        FixedCompare::Float16(_) => WIDTH_TWO,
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
            | Predicate::In(_) => prepare_value_kind(predicate, order, stored_form, in_scratch)?,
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
            PreparedKind::Bytes(_) | PreparedKind::Fixed(_) => FilterKind::Values,
        }
    }

    /// Evaluates this predicate over every entry of `dictionary` into `out_bits`,
    /// returning whether zero, all, or some entries matched.
    pub(super) fn eval_dictionary(
        &self,
        dictionary: &DictionaryBuffer,
        stored_form: StoredForm,
        in_scratch: &InScratch,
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

    fn bit_at(mask: &[u8; 32], idx: usize) -> bool {
        ((mask[idx >> 3] >> (idx & 7)) & 1) != 0
    }

    #[test]
    fn in_hash_table_i32_and_u32_match_linear_search() {
        // 100 values including boundary integers and duplicates.
        let mut set: Vec<i32> = (0..96).map(|i| i * 17 - 500).collect();
        set.extend([i32::MIN, i32::MAX, 0, -1, 0, i32::MIN]);
        let values_lit: Vec<Value<'_>> = set.iter().map(|&v| Value::Int32(v)).collect();

        // Build probe inputs including hits, misses, boundaries, and hash-slot neighbors.
        let mut probes: Vec<i32> = (-20..120).map(|i| i * 17 - 500).collect();
        probes.extend([i32::MIN, i32::MIN + 1, i32::MAX - 1, i32::MAX, -1, 0, 1]);
        // Add keys guaranteed to collide in the 256-slot table (same top 8 bits after Fibonacci hash).
        let shift = 32 - 8;
        let target_slot = (0_u32.wrapping_mul(FIB_HASH_32) >> shift) as usize;
        let mut collisions = 0;
        for candidate in 1_u32..10_000 {
            if ((candidate.wrapping_mul(FIB_HASH_32) >> shift) as usize) == target_slot {
                probes.push(candidate.cast_signed());
                collisions += 1;
                if collisions >= 8 {
                    break;
                }
            }
        }
        assert!(collisions >= 4);
        probes.truncate(256);

        let raw: Vec<u8> = probes.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut scratch = InScratch::default();

        for order in [CompareOrder::SignedInt32, CompareOrder::UnsignedInt32] {
            let pred = PreparedPredicate::new(
                &Predicate::In(&values_lit),
                order,
                StoredForm::Fixed(WIDTH_FOUR),
                false,
                &mut scratch,
            )
            .unwrap();
            assert_eq!(scratch.hash_table.keys.len(), 256);
            let mut mask = [0_u8; 32];
            pred.eval_staged_block(
                &raw,
                &[],
                u32::try_from(probes.len()).unwrap(),
                StoredForm::Fixed(WIDTH_FOUR),
                &scratch,
                &mut mask,
            );
            for (idx, &probe) in probes.iter().enumerate() {
                assert_eq!(
                    bit_at(&mask, idx),
                    set.contains(&probe),
                    "mismatch for {order:?} probe={probe} at idx={idx}"
                );
            }
        }
    }

    #[test]
    fn in_hash_table_i64_and_u64_match_linear_search() {
        let mut set: Vec<i64> = (0..96).map(|i| i * 1_000_003 - 50_000_000).collect();
        set.extend([i64::MIN, i64::MAX, 0, -1, i64::MAX]);
        let values_lit: Vec<Value<'_>> = set.iter().map(|&v| Value::Int64(v)).collect();

        let mut probes: Vec<i64> = (-10..120).map(|i| i * 1_000_003 - 50_000_000).collect();
        probes.extend([i64::MIN, i64::MIN + 1, i64::MAX - 1, i64::MAX, -1, 0, 1]);
        // Force hash collisions in the 256-slot table.
        let shift = 64 - 8;
        let target_slot = (0_u64.wrapping_mul(FIB_HASH_64) >> shift) as usize;
        let mut collisions = 0;
        for candidate in 1_u64..10_000 {
            if ((candidate.wrapping_mul(FIB_HASH_64) >> shift) as usize) == target_slot {
                probes.push(candidate.cast_signed());
                collisions += 1;
                if collisions >= 8 {
                    break;
                }
            }
        }
        assert!(collisions >= 4);
        probes.truncate(256);

        let raw: Vec<u8> = probes.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut scratch = InScratch::default();

        for order in [CompareOrder::SignedInt64, CompareOrder::UnsignedInt64] {
            let pred = PreparedPredicate::new(
                &Predicate::In(&values_lit),
                order,
                StoredForm::Fixed(WIDTH_EIGHT),
                false,
                &mut scratch,
            )
            .unwrap();
            assert_eq!(scratch.hash_table.keys.len(), 256);
            let mut mask = [0_u8; 32];
            pred.eval_staged_block(
                &raw,
                &[],
                u32::try_from(probes.len()).unwrap(),
                StoredForm::Fixed(WIDTH_EIGHT),
                &scratch,
                &mut mask,
            );
            for (idx, &probe) in probes.iter().enumerate() {
                assert_eq!(
                    bit_at(&mask, idx),
                    set.contains(&probe),
                    "mismatch for {order:?} probe={probe} at idx={idx}"
                );
            }
        }
    }

    #[test]
    fn in_hash_table_f32_and_f64_preserve_signed_zero_and_nan_semantics() {
        let mut set_f32: Vec<f32> = (1_u16..=20).map(|i| f32::from(i) * 0.5).collect();
        set_f32.extend([-0.0_f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY]);
        let lits_f32: Vec<Value<'_>> = set_f32.iter().map(|&v| Value::Float(v)).collect();
        let probes_f32: Vec<f32> = vec![
            0.0,
            -0.0,
            f32::NAN,
            -f32::NAN,
            f32::from_bits(0x7fc0_0001),
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.5,
            1.0,
            10.0,
            10.5,
            -1.0,
        ];
        let raw_f32: Vec<u8> = probes_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut scratch = InScratch::default();
        let pred_f32 = PreparedPredicate::new(
            &Predicate::In(&lits_f32),
            CompareOrder::Float,
            StoredForm::Fixed(WIDTH_FOUR),
            false,
            &mut scratch,
        )
        .unwrap();
        let mut mask_f32 = [0_u8; 32];
        pred_f32.eval_staged_block(
            &raw_f32,
            &[],
            u32::try_from(probes_f32.len()).unwrap(),
            StoredForm::Fixed(WIDTH_FOUR),
            &scratch,
            &mut mask_f32,
        );
        for (idx, &probe) in probes_f32.iter().enumerate() {
            let expected = !probe.is_nan() && set_f32.contains(&probe);
            assert_eq!(bit_at(&mask_f32, idx), expected, "f32 probe={probe:?}");
        }

        let mut set_f64: Vec<f64> = (1..=20).map(|i| f64::from(i) * 0.25).collect();
        set_f64.extend([0.0_f64, f64::NAN, f64::INFINITY, f64::NEG_INFINITY]);
        let lits_f64: Vec<Value<'_>> = set_f64.iter().map(|&v| Value::Double(v)).collect();
        let probes_f64: Vec<f64> = vec![
            0.0,
            -0.0,
            f64::NAN,
            -f64::NAN,
            f64::from_bits(0x7ff8_0000_0000_0001),
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.25,
            5.0,
            5.25,
            -0.25,
        ];
        let raw_f64: Vec<u8> = probes_f64.iter().flat_map(|v| v.to_le_bytes()).collect();
        let pred_f64 = PreparedPredicate::new(
            &Predicate::In(&lits_f64),
            CompareOrder::Double,
            StoredForm::Fixed(WIDTH_EIGHT),
            false,
            &mut scratch,
        )
        .unwrap();
        let mut mask_f64 = [0_u8; 32];
        pred_f64.eval_staged_block(
            &raw_f64,
            &[],
            u32::try_from(probes_f64.len()).unwrap(),
            StoredForm::Fixed(WIDTH_EIGHT),
            &scratch,
            &mut mask_f64,
        );
        for (idx, &probe) in probes_f64.iter().enumerate() {
            let expected = !probe.is_nan() && set_f64.contains(&probe);
            assert_eq!(bit_at(&mask_f64, idx), expected, "f64 probe={probe:?}");
        }
    }

    #[test]
    fn in_hash_table_reuses_scratch_buffers_without_stale_entries() {
        let mut scratch = InScratch::default();
        let first: Vec<Value<'_>> = (0..100_i32).map(Value::Int32).collect();
        let _ = PreparedPredicate::new(
            &Predicate::In(&first),
            CompareOrder::SignedInt32,
            StoredForm::Fixed(WIDTH_FOUR),
            false,
            &mut scratch,
        )
        .unwrap();
        let keys_cap = scratch.hash_table.keys.capacity();
        let occ_cap = scratch.hash_table.occupied.capacity();

        let second_vals: Vec<i32> = (1000..1020_i32).collect();
        let second: Vec<Value<'_>> = second_vals.iter().map(|&v| Value::Int32(v)).collect();
        let pred = PreparedPredicate::new(
            &Predicate::In(&second),
            CompareOrder::SignedInt32,
            StoredForm::Fixed(WIDTH_FOUR),
            false,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(scratch.hash_table.keys.capacity(), keys_cap);
        assert_eq!(scratch.hash_table.occupied.capacity(), occ_cap);

        let probes: Vec<i32> = (0..50).chain(1000..1030).collect();
        let raw: Vec<u8> = probes.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut mask = [0_u8; 32];
        pred.eval_staged_block(
            &raw,
            &[],
            u32::try_from(probes.len()).unwrap(),
            StoredForm::Fixed(WIDTH_FOUR),
            &scratch,
            &mut mask,
        );
        for (idx, &probe) in probes.iter().enumerate() {
            assert_eq!(bit_at(&mask, idx), second_vals.contains(&probe));
        }
    }
}
