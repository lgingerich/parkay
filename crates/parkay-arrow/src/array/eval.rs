//! In-memory predicate evaluation on already-decoded Arrow arrays for batch-synchronous
//! filtering of projected filter columns (avoiding double decompression).

use arrow_array::types::{
    ArrowDictionaryKeyType, ArrowPrimitiveType, ByteArrayType, ByteViewType, Date32Type,
    Date64Type, Decimal32Type, Decimal64Type, Decimal128Type, DurationMicrosecondType,
    DurationMillisecondType, DurationNanosecondType, DurationSecondType, Float16Type, Float32Type,
    Float64Type, Int8Type, Int16Type, Int32Type, Int64Type, Time32MillisecondType,
    Time32SecondType, Time64MicrosecondType, Time64NanosecondType, TimestampMicrosecondType,
    TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType, UInt8Type, UInt16Type,
    UInt32Type, UInt64Type,
};
use arrow_array::{
    Array, BooleanArray, DictionaryArray, FixedSizeBinaryArray, GenericByteArray,
    GenericByteViewArray, OffsetSizeTrait, PrimitiveArray,
};
use arrow_buffer::{ArrowNativeType as _, NullBuffer};
use arrow_schema::{DataType, TimeUnit};
use parkay::metadata::Node;
use parkay::pruning::{FloatOrder, bytes_contains, bytes_like_match};
use parkay::types::{LogicalType, PhysicalType};

use crate::ArrowError;
use crate::filter::{DeferredPredicate, FilterPredicate, FilterValue};
use crate::schema::{LeafConversion, LeafPlan};

/// Returns `true` when `leaf` can be decoded once per batch and evaluated directly on its
/// Arrow [`Array`] (avoiding double decompression in Stage 4), rather than running
/// `ColumnReader::filter` over the whole row group beforehand.
pub(crate) fn supports_arrow_eval(leaf: &LeafPlan, node: Node<'_>) -> bool {
    // Non-nullable leaves inside optional ancestor structs have their Parquet validity
    // bitmap stripped when decoded into Arrow child arrays (`LeafBuffers::take_nulls`),
    // leaving placeholder values on null-struct rows. Route them through Stage 4a
    // (`ColumnReader::filter`), which evaluates against Parquet definition levels.
    if !leaf.ancestors.is_empty()
        || node.repetition_level_max() > 0
        || (!leaf.nullable && node.definition_level_max() > 0)
    {
        return false;
    }
    let Some(phys) = node.physical_type() else {
        return false;
    };
    let is_special_flba = matches!(
        node.logical_type(),
        Some(LogicalType::Decimal { .. } | LogicalType::Float16)
    );
    let is_unsigned_parquet = matches!(
        node.logical_type(),
        Some(LogicalType::Integer { signed: false, .. })
    );
    match (phys, leaf.value_type(), leaf.conversion) {
        (PhysicalType::Boolean, DataType::Boolean, LeafConversion::Identity)
        | (
            PhysicalType::Int32,
            DataType::Int8 | DataType::Int16 | DataType::Int32,
            LeafConversion::Identity
            | LeafConversion::Int32ToNarrow1
            | LeafConversion::Int32ToNarrow2,
        )
        | (PhysicalType::Int64, DataType::Int64, LeafConversion::Identity) => !is_unsigned_parquet,
        (
            PhysicalType::Int32,
            DataType::UInt8 | DataType::UInt16 | DataType::UInt32,
            LeafConversion::Identity
            | LeafConversion::Int32ToNarrow1
            | LeafConversion::Int32ToNarrow2,
        )
        | (PhysicalType::Int64, DataType::UInt64, LeafConversion::Identity) => is_unsigned_parquet,
        (
            PhysicalType::Int32,
            DataType::Date32 | DataType::Time32(_) | DataType::Decimal32(_, _),
            LeafConversion::Identity,
        )
        | (
            PhysicalType::Int32,
            DataType::Decimal64(_, _) | DataType::Decimal128(_, _),
            LeafConversion::Int32ToDecimal64 | LeafConversion::Int32ToDecimal128,
        )
        | (
            PhysicalType::Int64,
            DataType::Date64
            | DataType::Time64(_)
            | DataType::Timestamp(_, _)
            | DataType::Duration(_)
            | DataType::Decimal64(_, _),
            LeafConversion::Identity,
        )
        | (PhysicalType::Int64, DataType::Decimal128(_, _), LeafConversion::Int64ToDecimal128)
        | (PhysicalType::Float, DataType::Float32, LeafConversion::Identity)
        | (PhysicalType::Double, DataType::Float64, LeafConversion::Identity) => true,
        (PhysicalType::FixedLenByteArray, DataType::Float16, LeafConversion::Identity) => {
            node.logical_type() == Some(LogicalType::Float16) && node.type_length() == Some(2)
        }
        (
            PhysicalType::ByteArray,
            DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Utf8View
            | DataType::Binary
            | DataType::LargeBinary
            | DataType::BinaryView,
            LeafConversion::Identity,
        )
        | (
            PhysicalType::FixedLenByteArray,
            DataType::FixedSizeBinary(_),
            LeafConversion::Identity,
        ) => !is_special_flba,
        _ => false,
    }
}

/// Evaluates a conjunction of `predicates` against `array`, AND-ing each predicate's
/// result into `out` (`out.len() == array.len()`).
///
/// For [`DataType::Dictionary`], evaluates each predicate once over the dictionary's
/// unique values and looks up each row's key in O(1).
pub(crate) fn eval_predicates_on_array(
    array: &dyn Array,
    conversion: LeafConversion,
    predicates: &[DeferredPredicate],
    out: &mut [bool],
) -> Result<(), ArrowError> {
    debug_assert_eq!(out.len(), array.len());
    out.fill(true);
    if array.is_empty() {
        return Ok(());
    }
    if let DataType::Dictionary(key_type, _) = array.data_type() {
        match key_type.as_ref() {
            DataType::Int8 => eval_dict::<Int8Type>(array, conversion, predicates, out),
            DataType::Int16 => eval_dict::<Int16Type>(array, conversion, predicates, out),
            DataType::Int32 => eval_dict::<Int32Type>(array, conversion, predicates, out),
            DataType::Int64 => eval_dict::<Int64Type>(array, conversion, predicates, out),
            DataType::UInt8 => eval_dict::<UInt8Type>(array, conversion, predicates, out),
            DataType::UInt16 => eval_dict::<UInt16Type>(array, conversion, predicates, out),
            DataType::UInt32 => eval_dict::<UInt32Type>(array, conversion, predicates, out),
            DataType::UInt64 => eval_dict::<UInt64Type>(array, conversion, predicates, out),
            other => Err(ArrowError::InvalidFilter {
                reason: format!("unsupported dictionary key type {other} in batch filter"),
            }),
        }
    } else {
        for pred in predicates {
            eval_one_flat(array, conversion, pred, out)?;
        }
        Ok(())
    }
}

fn eval_dict<K: ArrowDictionaryKeyType>(
    array: &dyn Array,
    conversion: LeafConversion,
    predicates: &[DeferredPredicate],
    out: &mut [bool],
) -> Result<(), ArrowError> {
    let Some(dict) = array.as_any().downcast_ref::<DictionaryArray<K>>() else {
        return Err(ArrowError::InvalidFilter {
            reason: format!("unexpected dictionary array type {}", array.data_type()),
        });
    };
    let values = dict.values();
    let mut dict_matches = vec![true; values.len()];
    let mut need_null = false;
    let mut need_non_null = false;
    for deferred in predicates {
        match &deferred.predicate {
            FilterPredicate::IsNull => need_null = true,
            FilterPredicate::IsNotNull => need_non_null = true,
            _ => {
                need_non_null = true;
                eval_one_flat(values.as_ref(), conversion, deferred, &mut dict_matches)?;
            }
        }
    }
    if need_null && need_non_null {
        out.fill(false);
        return Ok(());
    }
    let keys = dict.keys();
    if need_null {
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = keys.is_null(i);
        }
        return Ok(());
    }
    let raw_keys = keys.values();
    for (slot, &key) in out.iter_mut().zip(raw_keys.iter()) {
        *slot = dict_matches.get(key.as_usize()).copied().unwrap_or(false);
    }
    if let Some(nulls) = keys.nulls().filter(|n| n.null_count() > 0) {
        clear_nulls(nulls, out);
    }
    Ok(())
}

fn eval_null_predicate(array: &dyn Array, pred: &FilterPredicate, out: &mut [bool]) -> bool {
    match pred {
        FilterPredicate::IsNull => {
            if array.null_count() == 0 {
                out.fill(false);
            } else {
                for (i, slot) in out.iter_mut().enumerate() {
                    if *slot && array.is_valid(i) {
                        *slot = false;
                    }
                }
            }
            true
        }
        FilterPredicate::IsNotNull => {
            if let Some(nulls) = array.nulls().filter(|n| n.null_count() > 0) {
                clear_nulls(nulls, out);
            }
            true
        }
        _ => false,
    }
}

fn eval_one_flat(
    array: &dyn Array,
    conversion: LeafConversion,
    deferred: &DeferredPredicate,
    out: &mut [bool],
) -> Result<(), ArrowError> {
    let pred = &deferred.predicate;
    if eval_null_predicate(array, pred, out) {
        return Ok(());
    }
    let float_order = deferred.float_order;

    macro_rules! prim {
        ($ty:ty, $parse:expr) => {{
            let (vals, nulls) = downcast_prim::<$ty>(array)?;
            eval_ord_slice(vals, nulls, pred, $parse, out)
        }};
    }
    macro_rules! prim_mapped {
        ($ty:ty, $map:expr, $parse:expr) => {{
            let (vals, nulls) = downcast_prim::<$ty>(array)?;
            eval_ord_mapped(vals, nulls, pred, $map, $parse, out)
        }};
    }
    match array.data_type() {
        DataType::Boolean => eval_bool(array, pred, out),
        DataType::Int8 => prim_mapped!(Int8Type, i32::from, parse_i32),
        DataType::Int16 => prim_mapped!(Int16Type, i32::from, parse_i32),
        DataType::Int32 => prim!(Int32Type, parse_i32),
        DataType::Date32 => prim!(Date32Type, parse_i32),
        DataType::Time32(TimeUnit::Second) => prim!(Time32SecondType, parse_i32),
        DataType::Time32(TimeUnit::Millisecond) => prim!(Time32MillisecondType, parse_i32),
        DataType::Decimal32(_, _) => prim!(Decimal32Type, parse_i32),
        DataType::UInt8 => prim_mapped!(UInt8Type, u32::from, parse_u32),
        DataType::UInt16 => prim_mapped!(UInt16Type, u32::from, parse_u32),
        DataType::UInt32 => prim!(UInt32Type, parse_u32),
        DataType::Int64 => prim!(Int64Type, parse_i64),
        DataType::Date64 => prim!(Date64Type, parse_i64),
        DataType::Time64(TimeUnit::Microsecond) => prim!(Time64MicrosecondType, parse_i64),
        DataType::Time64(TimeUnit::Nanosecond) => prim!(Time64NanosecondType, parse_i64),
        DataType::Timestamp(TimeUnit::Second, _) => prim!(TimestampSecondType, parse_i64),
        DataType::Timestamp(TimeUnit::Millisecond, _) => prim!(TimestampMillisecondType, parse_i64),
        DataType::Timestamp(TimeUnit::Microsecond, _) => prim!(TimestampMicrosecondType, parse_i64),
        DataType::Timestamp(TimeUnit::Nanosecond, _) => prim!(TimestampNanosecondType, parse_i64),
        DataType::Duration(TimeUnit::Second) => prim!(DurationSecondType, parse_i64),
        DataType::Duration(TimeUnit::Millisecond) => prim!(DurationMillisecondType, parse_i64),
        DataType::Duration(TimeUnit::Microsecond) => prim!(DurationMicrosecondType, parse_i64),
        DataType::Duration(TimeUnit::Nanosecond) => prim!(DurationNanosecondType, parse_i64),
        DataType::Decimal64(_, _) => {
            if matches!(conversion, LeafConversion::Int32ToDecimal64) {
                prim!(Decimal64Type, parse_i32_as_i64)
            } else {
                prim!(Decimal64Type, parse_i64)
            }
        }
        DataType::UInt64 => prim!(UInt64Type, parse_u64),
        DataType::Decimal128(_, _) => {
            if matches!(conversion, LeafConversion::Int32ToDecimal128) {
                prim!(Decimal128Type, parse_i32_as_i128)
            } else {
                prim!(Decimal128Type, parse_i64_as_i128)
            }
        }
        DataType::Float16 | DataType::Float32 | DataType::Float64 => {
            eval_float_typed(array, pred, float_order, out)
        }
        DataType::Utf8 => eval_generic_bytes::<arrow_array::types::Utf8Type>(array, pred, out),
        DataType::LargeUtf8 => {
            eval_generic_bytes::<arrow_array::types::LargeUtf8Type>(array, pred, out)
        }
        DataType::Utf8View => {
            eval_byte_view_array::<arrow_array::types::StringViewType>(array, pred, out)
        }
        DataType::Binary => eval_generic_bytes::<arrow_array::types::BinaryType>(array, pred, out),
        DataType::LargeBinary => {
            eval_generic_bytes::<arrow_array::types::LargeBinaryType>(array, pred, out)
        }
        DataType::BinaryView => {
            eval_byte_view_array::<arrow_array::types::BinaryViewType>(array, pred, out)
        }
        DataType::FixedSizeBinary(width) => {
            let expected_len = usize::try_from(*width).unwrap_or(0);
            eval_bytes_array::<FixedSizeBinaryArray>(
                array,
                pred,
                out,
                FixedSizeBinaryArray::value,
                |v| parse_fixed_bytes(v, expected_len),
            )
        }
        other => Err(ArrowError::InvalidFilter {
            reason: format!("unsupported Arrow type {other} for batch-synchronous filter"),
        }),
    }
}

fn eval_bool(
    array: &dyn Array,
    pred: &FilterPredicate,
    out: &mut [bool],
) -> Result<(), ArrowError> {
    let Some(arr) = array.as_any().downcast_ref::<BooleanArray>() else {
        return Err(ArrowError::InvalidFilter {
            reason: "expected BooleanArray".to_owned(),
        });
    };
    let parse_b = |v: &FilterValue| -> Result<bool, ArrowError> {
        match v {
            FilterValue::Boolean(b) => Ok(*b),
            other => Err(type_mismatch("Boolean", other)),
        }
    };
    let has_nulls = arr.null_count() > 0;
    eval_ord_loop(
        arr.len(),
        has_nulls,
        |i| arr.is_null(i),
        |i| arr.value(i),
        pred,
        parse_b,
        out,
    )
}

fn downcast_prim<T: ArrowPrimitiveType>(
    array: &dyn Array,
) -> Result<(&[T::Native], Option<&NullBuffer>), ArrowError> {
    let Some(arr) = array.as_any().downcast_ref::<PrimitiveArray<T>>() else {
        return Err(ArrowError::InvalidFilter {
            reason: format!("unexpected primitive array type {}", array.data_type()),
        });
    };
    Ok((arr.values().as_ref(), arr.nulls()))
}

/// 2,048-bit (256-byte) single-word 2-bit blocked bloom filter for large `IN` sets.
/// Both probe bits live in one `u64` word (at most one L1D load); every hit is verified
/// by exact `binary_search` so false positives never affect results.
struct InBloomFilter {
    words: [u64; 32],
}

impl InBloomFilter {
    const MAX_LEN: usize = 1_536;
    const MIX: u64 = 0x9E37_79B9_7F4A_7C15;

    #[inline(always)]
    const fn hash(v: u64) -> u64 {
        (v ^ (v >> 32)).wrapping_mul(Self::MIX)
    }

    #[inline(always)]
    const fn slot(h: u64) -> (usize, u64) {
        let word_index = (h >> 59) as usize;
        let bit1 = (h >> 53) & 63;
        let bit2 = (h >> 47) & 63;
        (word_index, (1_u64 << bit1) | (1_u64 << bit2))
    }

    fn build<V: OrdBloomKey>(values: &[V]) -> Option<Self> {
        if values.len() > Self::MAX_LEN {
            return None;
        }
        let mut words = [0_u64; 32];
        for &v in values {
            let (word_index, mask) = Self::slot(Self::hash(v.bloom_key()));
            words[word_index] |= mask;
        }
        Some(Self { words })
    }

    #[inline(always)]
    const fn might_contain(&self, key: u64) -> bool {
        let (word_index, mask) = Self::slot(Self::hash(key));
        (self.words[word_index] & mask) == mask
    }
}

trait OrdBloomKey: Ord + Copy {
    fn bloom_key(self) -> u64;
}

impl OrdBloomKey for i8 {
    #[inline(always)]
    fn bloom_key(self) -> u64 {
        u64::from(self.cast_unsigned())
    }
}
impl OrdBloomKey for i16 {
    #[inline(always)]
    fn bloom_key(self) -> u64 {
        u64::from(self.cast_unsigned())
    }
}
impl OrdBloomKey for i32 {
    #[inline(always)]
    fn bloom_key(self) -> u64 {
        u64::from(self.cast_unsigned())
    }
}
impl OrdBloomKey for i64 {
    #[inline(always)]
    fn bloom_key(self) -> u64 {
        self.cast_unsigned()
    }
}
impl OrdBloomKey for u8 {
    #[inline(always)]
    fn bloom_key(self) -> u64 {
        u64::from(self)
    }
}
impl OrdBloomKey for u16 {
    #[inline(always)]
    fn bloom_key(self) -> u64 {
        u64::from(self)
    }
}
impl OrdBloomKey for u32 {
    #[inline(always)]
    fn bloom_key(self) -> u64 {
        u64::from(self)
    }
}
impl OrdBloomKey for u64 {
    #[inline(always)]
    fn bloom_key(self) -> u64 {
        self
    }
}
impl OrdBloomKey for i128 {
    #[inline(always)]
    fn bloom_key(self) -> u64 {
        let u = self.cast_unsigned();
        (u as u64) ^ ((u >> 64) as u64)
    }
}

enum ParsedOrdPred<V> {
    Eq(V),
    NotEq(V),
    Lt(V),
    LtEq(V),
    Gt(V),
    GtEq(V),
    Between {
        low: V,
        high: V,
    },
    InSmall(Vec<V>),
    InSorted {
        set: Vec<V>,
        bloom: Option<Box<InBloomFilter>>,
    },
}

fn parse_ord_pred<V: OrdBloomKey>(
    pred: &FilterPredicate,
    parse: fn(&FilterValue) -> Result<V, ArrowError>,
) -> Result<Option<ParsedOrdPred<V>>, ArrowError> {
    Ok(match pred {
        FilterPredicate::Eq(v) => Some(ParsedOrdPred::Eq(parse(v)?)),
        FilterPredicate::NotEq(v) => Some(ParsedOrdPred::NotEq(parse(v)?)),
        FilterPredicate::Lt(v) => Some(ParsedOrdPred::Lt(parse(v)?)),
        FilterPredicate::LtEq(v) => Some(ParsedOrdPred::LtEq(parse(v)?)),
        FilterPredicate::Gt(v) => Some(ParsedOrdPred::Gt(parse(v)?)),
        FilterPredicate::GtEq(v) => Some(ParsedOrdPred::GtEq(parse(v)?)),
        FilterPredicate::Between { low, high } => Some(ParsedOrdPred::Between {
            low: parse(low)?,
            high: parse(high)?,
        }),
        FilterPredicate::In(list) => {
            let mut targets: Vec<V> = list.iter().map(parse).collect::<Result<_, _>>()?;
            if targets.len() <= 8 {
                Some(ParsedOrdPred::InSmall(targets))
            } else {
                targets.sort_unstable();
                targets.dedup();
                let bloom = InBloomFilter::build(&targets).map(Box::new);
                Some(ParsedOrdPred::InSorted {
                    set: targets,
                    bloom,
                })
            }
        }
        FilterPredicate::IsNull | FilterPredicate::IsNotNull => None,
        FilterPredicate::StartsWith { .. }
        | FilterPredicate::EndsWith { .. }
        | FilterPredicate::Contains { .. }
        | FilterPredicate::Like { .. }
        | FilterPredicate::EqIgnoreAsciiCase(_)
        | FilterPredicate::NotEqIgnoreAsciiCase(_)
        | FilterPredicate::InIgnoreAsciiCase(_) => {
            return Err(ArrowError::InvalidFilter {
                reason:
                    "string pattern / ASCII case-insensitive predicate requires a byte/string column"
                        .to_owned(),
            });
        }
    })
}

#[inline(never)]
fn eval_ord_slice_op<V: OrdBloomKey>(vals: &[V], op: &ParsedOrdPred<V>, out: &mut [bool]) {
    match op {
        ParsedOrdPred::Eq(t) => apply_slice_mask(vals, out, |x| x == *t),
        ParsedOrdPred::NotEq(t) => apply_slice_mask(vals, out, |x| x != *t),
        ParsedOrdPred::Lt(t) => apply_slice_mask(vals, out, |x| x < *t),
        ParsedOrdPred::LtEq(t) => apply_slice_mask(vals, out, |x| x <= *t),
        ParsedOrdPred::Gt(t) => apply_slice_mask(vals, out, |x| x > *t),
        ParsedOrdPred::GtEq(t) => apply_slice_mask(vals, out, |x| x >= *t),
        ParsedOrdPred::Between { low, high } => {
            let lo = *low;
            let hi = *high;
            apply_slice_mask(vals, out, |x| x >= lo && x <= hi);
        }
        ParsedOrdPred::InSmall(set) => {
            apply_slice_mask(vals, out, |x| {
                let mut hit = false;
                for &t in set {
                    hit |= x == t;
                }
                hit
            });
        }
        ParsedOrdPred::InSorted { set, bloom } => {
            let lo = set[0];
            let hi = set[set.len() - 1];
            if let Some(bloom) = bloom {
                apply_slice_mask(vals, out, |x| {
                    x >= lo
                        && x <= hi
                        && bloom.might_contain(x.bloom_key())
                        && set.binary_search(&x).is_ok()
                });
            } else {
                apply_slice_mask(vals, out, |x| {
                    x >= lo && x <= hi && set.binary_search(&x).is_ok()
                });
            }
        }
    }
}

#[inline(never)]
fn eval_ord_slice<V: OrdBloomKey>(
    vals: &[V],
    nulls: Option<&NullBuffer>,
    pred: &FilterPredicate,
    parse: fn(&FilterValue) -> Result<V, ArrowError>,
    out: &mut [bool],
) -> Result<(), ArrowError> {
    let out = &mut out[..vals.len()];
    let Some(parsed) = parse_ord_pred(pred, parse)? else {
        return Ok(());
    };
    eval_ord_slice_op(vals, &parsed, out);
    if let Some(nulls) = nulls.filter(|n| n.null_count() > 0) {
        clear_nulls(nulls, out);
    }
    Ok(())
}

#[inline(never)]
fn eval_ord_mapped<T: Copy, W: OrdBloomKey + Default>(
    vals: &[T],
    nulls: Option<&NullBuffer>,
    pred: &FilterPredicate,
    map: impl Fn(T) -> W,
    parse: fn(&FilterValue) -> Result<W, ArrowError>,
    out: &mut [bool],
) -> Result<(), ArrowError> {
    const CHUNK: usize = 256;
    let out = &mut out[..vals.len()];
    let Some(parsed) = parse_ord_pred(pred, parse)? else {
        return Ok(());
    };
    let mut buf = [W::default(); CHUNK];
    for (val_chunk, out_chunk) in vals.chunks(CHUNK).zip(out.chunks_mut(CHUNK)) {
        let len = val_chunk.len();
        for (dst, &src) in buf[..len].iter_mut().zip(val_chunk) {
            *dst = map(src);
        }
        eval_ord_slice_op(&buf[..len], &parsed, out_chunk);
    }
    if let Some(nulls) = nulls.filter(|n| n.null_count() > 0) {
        clear_nulls(nulls, out);
    }
    Ok(())
}

fn eval_generic_bytes<T: ByteArrayType>(
    array: &dyn Array,
    pred: &FilterPredicate,
    out: &mut [bool],
) -> Result<(), ArrowError> {
    let Some(arr) = array.as_any().downcast_ref::<GenericByteArray<T>>() else {
        return Err(ArrowError::InvalidFilter {
            reason: format!("unexpected byte array type {}", array.data_type()),
        });
    };
    eval_byte_offsets(
        arr.len(),
        arr.offsets().as_ref(),
        arr.values().as_slice(),
        arr.nulls(),
        pred,
        out,
    )
}

#[inline(never)]
fn eval_byte_offsets<'a, O: OffsetSizeTrait>(
    len: usize,
    offsets: &'a [O],
    data: &'a [u8],
    nulls: Option<&'a NullBuffer>,
    pred: &'a FilterPredicate,
    out: &mut [bool],
) -> Result<(), ArrowError> {
    eval_bytes_core(
        len,
        nulls,
        |i| {
            let start = offsets[i].as_usize();
            let end = offsets[i + 1].as_usize();
            &data[start..end]
        },
        pred,
        parse_byte_array,
        out,
    )
}

fn eval_byte_view_array<T: ByteViewType>(
    array: &dyn Array,
    pred: &FilterPredicate,
    out: &mut [bool],
) -> Result<(), ArrowError> {
    let Some(arr) = array.as_any().downcast_ref::<GenericByteViewArray<T>>() else {
        return Err(ArrowError::InvalidFilter {
            reason: format!("unexpected byte view array type {}", array.data_type()),
        });
    };
    eval_byte_view_core(
        arr.views().as_ref(),
        arr.nulls(),
        |i| arr.value(i).as_ref(),
        pred,
        out,
    )
}

/// Encodes a byte slice of length `<= 12` into its canonical little-endian Arrow `ByteView`
/// representation (4-byte length followed by inline bytes, zero-padded to 16 bytes).
#[inline]
fn inline_byte_view(target: &[u8]) -> u128 {
    debug_assert!(target.len() <= 12);
    let mut raw = [0u8; 16];
    raw[..4].copy_from_slice(&(target.len() as u32).to_le_bytes());
    raw[4..4 + target.len()].copy_from_slice(target);
    u128::from_le_bytes(raw)
}

/// Packs a 32-bit length and 4-byte little-endian prefix into the low 64 bits of a `ByteView`.
#[inline]
fn view_len_and_prefix(len: u32, bytes: &[u8]) -> u64 {
    debug_assert!(bytes.len() >= 4);
    let prefix = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    u64::from(len) | (u64::from(prefix) << 32)
}

#[inline(never)]
fn eval_byte_view_core<'a>(
    views: &'a [u128],
    nulls: Option<&'a NullBuffer>,
    get: impl Fn(usize) -> &'a [u8],
    pred: &'a FilterPredicate,
    out: &mut [bool],
) -> Result<(), ArrowError> {
    let out = &mut out[..views.len()];
    match pred {
        FilterPredicate::Eq(v) => {
            let target = parse_byte_array(v)?;
            eval_byte_view_eq(views, nulls, &get, target, false, out);
            Ok(())
        }
        FilterPredicate::NotEq(v) => {
            let target = parse_byte_array(v)?;
            eval_byte_view_eq(views, nulls, &get, target, true, out);
            Ok(())
        }
        FilterPredicate::StartsWith {
            prefix,
            ignore_ascii_case: false,
        } => {
            eval_byte_view_starts_with(views, nulls, &get, prefix, out);
            Ok(())
        }
        FilterPredicate::EndsWith {
            suffix,
            ignore_ascii_case: false,
        } => {
            eval_byte_view_ends_with(views, nulls, &get, suffix, out);
            Ok(())
        }
        FilterPredicate::Contains {
            needle,
            ignore_ascii_case: false,
        } => {
            eval_byte_view_contains(views, nulls, &get, needle, out);
            Ok(())
        }
        _ => eval_bytes_core(views.len(), nulls, get, pred, parse_byte_array, out),
    }
}

fn eval_byte_view_eq<'a>(
    views: &[u128],
    nulls: Option<&NullBuffer>,
    get: &impl Fn(usize) -> &'a [u8],
    target: &[u8],
    negate: bool,
    out: &mut [bool],
) {
    if target.len() <= 12 {
        let expected = inline_byte_view(target);
        if negate {
            apply_slice_mask(views, out, |v| v != expected);
        } else {
            apply_slice_mask(views, out, |v| v == expected);
        }
        if let Some(nulls) = nulls.filter(|n| n.null_count() > 0) {
            clear_nulls(nulls, out);
        }
        return;
    }
    let Ok(target_len) = u32::try_from(target.len()) else {
        if negate {
            if let Some(nulls) = nulls.filter(|n| n.null_count() > 0) {
                clear_nulls(nulls, out);
            }
        } else {
            out.fill(false);
        }
        return;
    };
    let expected_lo = view_len_and_prefix(target_len, target);
    let has_nulls = nulls.is_some_and(|n| n.null_count() > 0);
    let is_null = |i| nulls.is_some_and(|n| n.is_null(i));
    if negate {
        apply_mask(
            views.len(),
            has_nulls,
            is_null,
            |i| (views[i] as u64) != expected_lo || get(i) != target,
            out,
        );
    } else {
        apply_mask(
            views.len(),
            has_nulls,
            is_null,
            |i| (views[i] as u64) == expected_lo && get(i) == target,
            out,
        );
    }
}

fn eval_byte_view_starts_with<'a>(
    views: &[u128],
    nulls: Option<&NullBuffer>,
    get: &impl Fn(usize) -> &'a [u8],
    prefix: &[u8],
    out: &mut [bool],
) {
    if prefix.is_empty() {
        if let Some(nulls) = nulls.filter(|n| n.null_count() > 0) {
            clear_nulls(nulls, out);
        }
        return;
    }
    let Ok(prefix_len) = u32::try_from(prefix.len()) else {
        out.fill(false);
        return;
    };
    if prefix.len() <= 4 {
        apply_slice_mask(views, out, |view| {
            (view as u32) >= prefix_len
                && ((view >> 32) as u32).to_le_bytes()[..prefix.len()] == *prefix
        });
        if let Some(nulls) = nulls.filter(|n| n.null_count() > 0) {
            clear_nulls(nulls, out);
        }
        return;
    }
    let prefix4 = u32::from_le_bytes([prefix[0], prefix[1], prefix[2], prefix[3]]);
    let has_nulls = nulls.is_some_and(|n| n.null_count() > 0);
    let is_null = |i| nulls.is_some_and(|n| n.is_null(i));
    if prefix.len() <= 12 {
        apply_mask(
            views.len(),
            has_nulls,
            is_null,
            |i| {
                let view = views[i];
                let row_len = view as u32;
                if row_len < prefix_len || ((view >> 32) as u32) != prefix4 {
                    false
                } else if row_len <= 12 {
                    view.to_le_bytes()[4..4 + prefix.len()] == *prefix
                } else {
                    get(i).starts_with(prefix)
                }
            },
            out,
        );
    } else {
        apply_mask(
            views.len(),
            has_nulls,
            is_null,
            |i| {
                let view = views[i];
                (view as u32) >= prefix_len
                    && ((view >> 32) as u32) == prefix4
                    && get(i).starts_with(prefix)
            },
            out,
        );
    }
}

fn eval_byte_view_ends_with<'a>(
    views: &[u128],
    nulls: Option<&NullBuffer>,
    get: &impl Fn(usize) -> &'a [u8],
    suffix: &[u8],
    out: &mut [bool],
) {
    if suffix.is_empty() {
        if let Some(nulls) = nulls.filter(|n| n.null_count() > 0) {
            clear_nulls(nulls, out);
        }
        return;
    }
    let Ok(suffix_len) = u32::try_from(suffix.len()) else {
        out.fill(false);
        return;
    };
    let has_nulls = nulls.is_some_and(|n| n.null_count() > 0);
    let is_null = |i| nulls.is_some_and(|n| n.is_null(i));
    apply_mask(
        views.len(),
        has_nulls,
        is_null,
        |i| (views[i] as u32) >= suffix_len && get(i).ends_with(suffix),
        out,
    );
}

fn eval_byte_view_contains<'a>(
    views: &[u128],
    nulls: Option<&NullBuffer>,
    get: &impl Fn(usize) -> &'a [u8],
    needle: &[u8],
    out: &mut [bool],
) {
    if needle.is_empty() {
        if let Some(nulls) = nulls.filter(|n| n.null_count() > 0) {
            clear_nulls(nulls, out);
        }
        return;
    }
    let Ok(needle_len) = u32::try_from(needle.len()) else {
        out.fill(false);
        return;
    };
    let has_nulls = nulls.is_some_and(|n| n.null_count() > 0);
    let is_null = |i| nulls.is_some_and(|n| n.is_null(i));
    apply_mask(
        views.len(),
        has_nulls,
        is_null,
        |i| (views[i] as u32) >= needle_len && bytes_contains(get(i), needle, false),
        out,
    );
}

fn eval_bytes_array<'a, A: Array + 'static>(
    array: &'a dyn Array,
    pred: &'a FilterPredicate,
    out: &mut [bool],
    get: impl Fn(&'a A, usize) -> &'a [u8],
    parse: impl Fn(&'a FilterValue) -> Result<&'a [u8], ArrowError>,
) -> Result<(), ArrowError> {
    let Some(arr) = array.as_any().downcast_ref::<A>() else {
        return Err(ArrowError::InvalidFilter {
            reason: format!("unexpected byte array type {}", array.data_type()),
        });
    };
    eval_bytes_core(arr.len(), arr.nulls(), |i| get(arr, i), pred, parse, out)
}

fn eval_bytes_core<'a>(
    len: usize,
    nulls: Option<&'a NullBuffer>,
    get: impl Fn(usize) -> &'a [u8],
    pred: &'a FilterPredicate,
    parse: impl Fn(&'a FilterValue) -> Result<&'a [u8], ArrowError>,
    out: &mut [bool],
) -> Result<(), ArrowError> {
    let has_nulls = nulls.is_some_and(|n| n.null_count() > 0);
    let is_null = |i| nulls.is_some_and(|n| n.is_null(i));
    // Avoid per-row libc `memcmp(..., 0)` calls on empty-string / empty-binary predicates.
    match pred {
        FilterPredicate::Eq(v) if parse(v)?.is_empty() => {
            apply_mask(len, has_nulls, is_null, |i| get(i).is_empty(), out);
            return Ok(());
        }
        FilterPredicate::NotEq(v) if parse(v)?.is_empty() => {
            apply_mask(len, has_nulls, is_null, |i| !get(i).is_empty(), out);
            return Ok(());
        }
        _ => {}
    }
    if eval_bytes_pattern(len, has_nulls, is_null, pred, &get, out) {
        return Ok(());
    }
    eval_ord_loop(len, has_nulls, is_null, get, pred, parse, out)
}

fn eval_bytes_pattern<'a>(
    len: usize,
    has_nulls: bool,
    is_null: impl Fn(usize) -> bool,
    pred: &'a FilterPredicate,
    get: &impl Fn(usize) -> &'a [u8],
    out: &mut [bool],
) -> bool {
    match pred {
        FilterPredicate::StartsWith {
            prefix,
            ignore_ascii_case,
        } => apply_mask(
            len,
            has_nulls,
            is_null,
            |i| {
                let v = get(i);
                if *ignore_ascii_case {
                    v.len() >= prefix.len() && v[..prefix.len()].eq_ignore_ascii_case(prefix)
                } else {
                    v.starts_with(prefix)
                }
            },
            out,
        ),
        FilterPredicate::EndsWith {
            suffix,
            ignore_ascii_case,
        } => apply_mask(
            len,
            has_nulls,
            is_null,
            |i| {
                let v = get(i);
                if *ignore_ascii_case {
                    v.len() >= suffix.len()
                        && v[v.len() - suffix.len()..].eq_ignore_ascii_case(suffix)
                } else {
                    v.ends_with(suffix)
                }
            },
            out,
        ),
        FilterPredicate::Contains {
            needle,
            ignore_ascii_case,
        } => apply_mask(
            len,
            has_nulls,
            is_null,
            |i| bytes_contains(get(i), needle, *ignore_ascii_case),
            out,
        ),
        FilterPredicate::Like {
            pattern,
            ignore_ascii_case,
        } => apply_mask(
            len,
            has_nulls,
            is_null,
            |i| bytes_like_match(get(i), pattern, *ignore_ascii_case),
            out,
        ),
        FilterPredicate::EqIgnoreAsciiCase(lit) => {
            apply_mask(
                len,
                has_nulls,
                is_null,
                |i| get(i).eq_ignore_ascii_case(lit),
                out,
            );
        }
        FilterPredicate::NotEqIgnoreAsciiCase(lit) => {
            apply_mask(
                len,
                has_nulls,
                is_null,
                |i| !get(i).eq_ignore_ascii_case(lit),
                out,
            );
        }
        FilterPredicate::InIgnoreAsciiCase(list) => apply_mask(
            len,
            has_nulls,
            is_null,
            |i| list.iter().any(|lit| get(i).eq_ignore_ascii_case(lit)),
            out,
        ),
        _ => return false,
    }
    true
}

/// Clears `out[i]` wherever `nulls` marks row `i` as null, preserving SQL null semantics
/// without polluting value-comparison loops with per-row null checks.
fn clear_nulls(nulls: &NullBuffer, out: &mut [bool]) {
    let len = out.len();
    let null_count = nulls.null_count();
    if null_count == 0 {
        return;
    }
    if null_count == len {
        out.fill(false);
        return;
    }
    let validity = nulls.inner();
    if validity.offset().is_multiple_of(8) {
        let byte_off = validity.offset() / 8;
        let bytes = &validity.values()[byte_off..];
        let (out_chunks, out_rem) = out.as_chunks_mut::<8>();
        for (dst, &valid_byte) in out_chunks.iter_mut().zip(bytes) {
            if valid_byte == 0xFF {
                continue;
            }
            if valid_byte == 0 {
                *dst = [false; 8];
                continue;
            }
            for (bit, slot) in dst.iter_mut().enumerate() {
                *slot &= ((valid_byte >> bit) & 1) != 0;
            }
        }
        if !out_rem.is_empty() {
            let valid_byte = bytes[out_chunks.len()];
            for (bit, slot) in out_rem.iter_mut().enumerate() {
                *slot &= ((valid_byte >> bit) & 1) != 0;
            }
        }
    } else {
        for (i, slot) in out.iter_mut().enumerate() {
            *slot &= nulls.is_valid(i);
        }
    }
}

#[inline]
fn apply_slice_mask<T: Copy>(vals: &[T], out: &mut [bool], keep: impl Fn(T) -> bool) {
    debug_assert_eq!(vals.len(), out.len());
    for (slot, &v) in out.iter_mut().zip(vals.iter()) {
        *slot &= keep(v);
    }
}

#[inline]
fn apply_mask(
    len: usize,
    has_nulls: bool,
    is_null: impl Fn(usize) -> bool,
    keep: impl Fn(usize) -> bool,
    out: &mut [bool],
) {
    if has_nulls {
        for (i, slot) in out[..len].iter_mut().enumerate() {
            if *slot && (is_null(i) || !keep(i)) {
                *slot = false;
            }
        }
    } else {
        for (i, slot) in out[..len].iter_mut().enumerate() {
            if *slot && !keep(i) {
                *slot = false;
            }
        }
    }
}

fn eval_cmp_loop<'p, V, F, In>(
    has_nulls: bool,
    is_null: impl Fn(usize) -> bool,
    get: impl Fn(usize) -> V,
    pred: &'p FilterPredicate,
    parse: F,
    eval_in: In,
    out: &mut [bool],
) -> Result<(), ArrowError>
where
    V: PartialOrd + Copy,
    F: Fn(&'p FilterValue) -> Result<V, ArrowError>,
    In: FnOnce(Vec<V>, &mut [bool]),
{
    let len = out.len();
    match pred {
        FilterPredicate::Eq(v) => {
            let t = parse(v)?;
            apply_mask(len, has_nulls, is_null, |i| get(i) == t, out);
        }
        FilterPredicate::NotEq(v) => {
            let t = parse(v)?;
            apply_mask(len, has_nulls, is_null, |i| get(i) != t, out);
        }
        FilterPredicate::Lt(v) => {
            let t = parse(v)?;
            apply_mask(len, has_nulls, is_null, |i| get(i) < t, out);
        }
        FilterPredicate::LtEq(v) => {
            let t = parse(v)?;
            apply_mask(len, has_nulls, is_null, |i| get(i) <= t, out);
        }
        FilterPredicate::Gt(v) => {
            let t = parse(v)?;
            apply_mask(len, has_nulls, is_null, |i| get(i) > t, out);
        }
        FilterPredicate::GtEq(v) => {
            let t = parse(v)?;
            apply_mask(len, has_nulls, is_null, |i| get(i) >= t, out);
        }
        FilterPredicate::Between { low, high } => {
            let lo = parse(low)?;
            let hi = parse(high)?;
            apply_mask(
                len,
                has_nulls,
                is_null,
                |i| {
                    let x = get(i);
                    x >= lo && x <= hi
                },
                out,
            );
        }
        FilterPredicate::In(list) => {
            let targets: Vec<V> = list.iter().map(parse).collect::<Result<_, _>>()?;
            eval_in(targets, out);
        }
        FilterPredicate::IsNull | FilterPredicate::IsNotNull => {}
        FilterPredicate::StartsWith { .. }
        | FilterPredicate::EndsWith { .. }
        | FilterPredicate::Contains { .. }
        | FilterPredicate::Like { .. }
        | FilterPredicate::EqIgnoreAsciiCase(_)
        | FilterPredicate::NotEqIgnoreAsciiCase(_)
        | FilterPredicate::InIgnoreAsciiCase(_) => {
            return Err(ArrowError::InvalidFilter {
                reason:
                    "string pattern / ASCII case-insensitive predicate requires a byte/string column"
                        .to_owned(),
            });
        }
    }
    Ok(())
}

fn eval_ord_loop<'p, V, F>(
    len: usize,
    has_nulls: bool,
    is_null: impl Fn(usize) -> bool,
    get: impl Fn(usize) -> V,
    pred: &'p FilterPredicate,
    parse: F,
    out: &mut [bool],
) -> Result<(), ArrowError>
where
    V: Ord + Copy,
    F: Fn(&'p FilterValue) -> Result<V, ArrowError>,
{
    eval_cmp_loop(
        has_nulls,
        &is_null,
        &get,
        pred,
        parse,
        |mut set, out| {
            if set.len() <= 8 {
                apply_mask(len, has_nulls, &is_null, |i| set.contains(&get(i)), out);
            } else {
                set.sort_unstable();
                set.dedup();
                apply_mask(
                    len,
                    has_nulls,
                    &is_null,
                    |i| set.binary_search(&get(i)).is_ok(),
                    out,
                );
            }
        },
        &mut out[..len],
    )
}

type ArrowF16 = <Float16Type as ArrowPrimitiveType>::Native;

/// Bijective order-preserving bit transform matching `f16::total_cmp`.
#[inline]
const fn f16_total_order_key(value: ArrowF16) -> u16 {
    let bits = value.to_bits();
    let mask = (bits.cast_signed() >> 15).cast_unsigned() | 0x8000;
    bits ^ mask
}

/// Bijective order-preserving bit transform matching `f32::total_cmp`.
#[inline]
const fn f32_total_order_key(value: f32) -> u32 {
    let bits = value.to_bits();
    let mask = (bits.cast_signed() >> 31).cast_unsigned() | 0x8000_0000;
    bits ^ mask
}

/// Bijective order-preserving bit transform matching `f64::total_cmp`.
#[inline]
const fn f64_total_order_key(value: f64) -> u64 {
    let bits = value.to_bits();
    let mask = (bits.cast_signed() >> 63).cast_unsigned() | 0x8000_0000_0000_0000;
    bits ^ mask
}

fn eval_float_typed(
    array: &dyn Array,
    pred: &FilterPredicate,
    float_order: FloatOrder,
    out: &mut [bool],
) -> Result<(), ArrowError> {
    match (array.data_type(), float_order) {
        (DataType::Float16, FloatOrder::Sql) => {
            let (vals, nulls) = downcast_prim::<Float16Type>(array)?;
            eval_float_sql(vals, nulls, pred, parse_f16, out)
        }
        (DataType::Float16, FloatOrder::Total) => {
            let (vals, nulls) = downcast_prim::<Float16Type>(array)?;
            eval_ord_mapped(
                vals,
                nulls,
                pred,
                |v| u32::from(f16_total_order_key(v)),
                parse_f16_total_key,
                out,
            )
        }
        (DataType::Float32, FloatOrder::Sql) => {
            let (vals, nulls) = downcast_prim::<Float32Type>(array)?;
            eval_float_sql(vals, nulls, pred, parse_f32, out)
        }
        (DataType::Float32, FloatOrder::Total) => {
            let (vals, nulls) = downcast_prim::<Float32Type>(array)?;
            eval_ord_mapped(
                vals,
                nulls,
                pred,
                f32_total_order_key,
                parse_f32_total_key,
                out,
            )
        }
        (DataType::Float64, FloatOrder::Sql) => {
            let (vals, nulls) = downcast_prim::<Float64Type>(array)?;
            eval_float_sql(vals, nulls, pred, parse_f64, out)
        }
        (DataType::Float64, FloatOrder::Total) => {
            let (vals, nulls) = downcast_prim::<Float64Type>(array)?;
            eval_ord_mapped(
                vals,
                nulls,
                pred,
                f64_total_order_key,
                parse_f64_total_key,
                out,
            )
        }
        (other, _) => Err(ArrowError::InvalidFilter {
            reason: format!("unexpected float array type {other}"),
        }),
    }
}

#[inline(never)]
fn eval_float_sql<V: PartialOrd + Copy>(
    vals: &[V],
    nulls: Option<&NullBuffer>,
    pred: &FilterPredicate,
    parse: fn(&FilterValue) -> Result<V, ArrowError>,
    out: &mut [bool],
) -> Result<(), ArrowError> {
    let out = &mut out[..vals.len()];
    match pred {
        FilterPredicate::Eq(v) => {
            let t = parse(v)?;
            apply_slice_mask(vals, out, |x| x == t);
        }
        FilterPredicate::NotEq(v) => {
            let t = parse(v)?;
            apply_slice_mask(vals, out, |x| x != t);
        }
        FilterPredicate::Lt(v) => {
            let t = parse(v)?;
            apply_slice_mask(vals, out, |x| x < t);
        }
        FilterPredicate::LtEq(v) => {
            let t = parse(v)?;
            apply_slice_mask(vals, out, |x| x <= t);
        }
        FilterPredicate::Gt(v) => {
            let t = parse(v)?;
            apply_slice_mask(vals, out, |x| x > t);
        }
        FilterPredicate::GtEq(v) => {
            let t = parse(v)?;
            apply_slice_mask(vals, out, |x| x >= t);
        }
        FilterPredicate::Between { low, high } => {
            let lo = parse(low)?;
            let hi = parse(high)?;
            apply_slice_mask(vals, out, |x| x >= lo && x <= hi);
        }
        FilterPredicate::In(list) => {
            let targets: Vec<V> = list.iter().map(parse).collect::<Result<_, _>>()?;
            if targets.len() <= 8 {
                apply_slice_mask(vals, out, |v| {
                    let mut hit = false;
                    for &t in &targets {
                        hit |= v == t;
                    }
                    hit
                });
            } else {
                apply_slice_mask(vals, out, |v| targets.contains(&v));
            }
        }
        FilterPredicate::IsNull | FilterPredicate::IsNotNull => {}
        FilterPredicate::StartsWith { .. }
        | FilterPredicate::EndsWith { .. }
        | FilterPredicate::Contains { .. }
        | FilterPredicate::Like { .. }
        | FilterPredicate::EqIgnoreAsciiCase(_)
        | FilterPredicate::NotEqIgnoreAsciiCase(_)
        | FilterPredicate::InIgnoreAsciiCase(_) => {
            return Err(ArrowError::InvalidFilter {
                reason:
                    "string pattern / ASCII case-insensitive predicate requires a byte/string column"
                        .to_owned(),
            });
        }
    }
    if let Some(nulls) = nulls.filter(|n| n.null_count() > 0) {
        clear_nulls(nulls, out);
    }
    Ok(())
}

fn parse_f16_total_key(v: &FilterValue) -> Result<u32, ArrowError> {
    parse_f16(v).map(|f| u32::from(f16_total_order_key(f)))
}

fn parse_f32_total_key(v: &FilterValue) -> Result<u32, ArrowError> {
    parse_f32(v).map(f32_total_order_key)
}

fn parse_f64_total_key(v: &FilterValue) -> Result<u64, ArrowError> {
    parse_f64(v).map(f64_total_order_key)
}

fn parse_byte_array(v: &FilterValue) -> Result<&[u8], ArrowError> {
    match v {
        FilterValue::ByteArray(b) => Ok(b.as_slice()),
        other => Err(type_mismatch("ByteArray", other)),
    }
}

fn parse_fixed_bytes(v: &FilterValue, expected_len: usize) -> Result<&[u8], ArrowError> {
    match v {
        FilterValue::FixedLenByteArray(b) if b.len() == expected_len => Ok(b.as_slice()),
        FilterValue::FixedLenByteArray(b) => Err(ArrowError::InvalidFilter {
            reason: format!(
                "filter literal FixedLenByteArray length {} does not match column width {expected_len}",
                b.len()
            ),
        }),
        other => Err(type_mismatch("FixedLenByteArray", other)),
    }
}

fn type_mismatch(expected: &str, found: &FilterValue) -> ArrowError {
    ArrowError::InvalidFilter {
        reason: format!("filter literal {found:?} incompatible with {expected} column"),
    }
}

fn parse_i32(v: &FilterValue) -> Result<i32, ArrowError> {
    match v {
        FilterValue::Int32(n) => Ok(*n),
        other => Err(type_mismatch("Int32", other)),
    }
}

fn parse_u32(v: &FilterValue) -> Result<u32, ArrowError> {
    match v {
        FilterValue::Int32(n) => Ok(n.cast_unsigned()),
        other => Err(type_mismatch("UInt32", other)),
    }
}

fn parse_i32_as_i64(v: &FilterValue) -> Result<i64, ArrowError> {
    match v {
        FilterValue::Int32(n) => Ok(i64::from(*n)),
        other => Err(type_mismatch("Int32", other)),
    }
}

fn parse_i64(v: &FilterValue) -> Result<i64, ArrowError> {
    match v {
        FilterValue::Int64(n) => Ok(*n),
        other => Err(type_mismatch("Int64", other)),
    }
}

fn parse_u64(v: &FilterValue) -> Result<u64, ArrowError> {
    match v {
        FilterValue::Int64(n) => Ok(n.cast_unsigned()),
        other => Err(type_mismatch("UInt64", other)),
    }
}

fn parse_i32_as_i128(v: &FilterValue) -> Result<i128, ArrowError> {
    match v {
        FilterValue::Int32(n) => Ok(i128::from(*n)),
        other => Err(type_mismatch("Int32", other)),
    }
}

fn parse_i64_as_i128(v: &FilterValue) -> Result<i128, ArrowError> {
    match v {
        FilterValue::Int64(n) => Ok(i128::from(*n)),
        other => Err(type_mismatch("Int64", other)),
    }
}

fn parse_f16(v: &FilterValue) -> Result<ArrowF16, ArrowError> {
    match v {
        FilterValue::FixedLenByteArray(bytes) => {
            let Ok(raw) = <[u8; 2]>::try_from(bytes.as_slice()) else {
                return Err(ArrowError::InvalidFilter {
                    reason: format!(
                        "filter literal FixedLenByteArray length {} does not match Float16 width 2",
                        bytes.len()
                    ),
                });
            };
            Ok(ArrowF16::from_le_bytes(raw))
        }
        other => Err(type_mismatch("Float16", other)),
    }
}

fn parse_f32(v: &FilterValue) -> Result<f32, ArrowError> {
    match v {
        FilterValue::Float(n) => Ok(*n),
        other => Err(type_mismatch("Float32", other)),
    }
}

fn parse_f64(v: &FilterValue) -> Result<f64, ArrowError> {
    match v {
        FilterValue::Double(n) => Ok(*n),
        other => Err(type_mismatch("Float64", other)),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{
        BinaryViewArray, Float16Array, Float32Array, Float64Array, Int32Array, StringViewArray,
    };

    use super::*;

    fn eval_single(
        array: &dyn Array,
        predicate: FilterPredicate,
        float_order: FloatOrder,
    ) -> Vec<bool> {
        let mut out = vec![false; array.len()];
        eval_predicates_on_array(
            array,
            LeafConversion::Identity,
            &[DeferredPredicate {
                predicate,
                float_order,
            }],
            &mut out,
        )
        .unwrap();
        out
    }

    #[test]
    fn f16_total_order_key_matches_total_cmp_exhaustively() {
        let mut sorted: Vec<ArrowF16> = (0..=u16::MAX).map(ArrowF16::from_bits).collect();
        sorted.sort_by_key(|&v| f16_total_order_key(v));
        for pair in sorted.windows(2) {
            assert_eq!(
                pair[0].total_cmp(&pair[1]),
                std::cmp::Ordering::Less,
                "order mismatch between 0x{:04x} and 0x{:04x}",
                pair[0].to_bits(),
                pair[1].to_bits()
            );
        }
    }

    #[test]
    fn float_total_order_and_sql_eval_on_flat_and_dict_arrays() {
        let neg_nan_64 = f64::from_bits(f64::NAN.to_bits() | (1_u64 << 63));
        let pos_nan_64 = f64::from_bits(f64::NAN.to_bits() & !(1_u64 << 63));
        let f64_arr = Float64Array::from(vec![
            Some(neg_nan_64),
            Some(f64::NEG_INFINITY),
            Some(-0.0),
            Some(0.0),
            Some(1.5),
            Some(f64::INFINITY),
            Some(pos_nan_64),
            None,
        ]);
        assert_eq!(
            eval_single(
                &f64_arr,
                FilterPredicate::Eq(FilterValue::Double(-0.0)),
                FloatOrder::Total
            ),
            vec![false, false, true, false, false, false, false, false]
        );
        assert_eq!(
            eval_single(
                &f64_arr,
                FilterPredicate::Eq(FilterValue::Double(-0.0)),
                FloatOrder::Sql
            ),
            vec![false, false, true, true, false, false, false, false]
        );
        assert_eq!(
            eval_single(
                &f64_arr,
                FilterPredicate::Lt(FilterValue::Double(0.0)),
                FloatOrder::Total
            ),
            vec![true, true, true, false, false, false, false, false]
        );
        assert_eq!(
            eval_single(
                &f64_arr,
                FilterPredicate::Gt(FilterValue::Double(1.5)),
                FloatOrder::Total
            ),
            vec![false, false, false, false, false, true, true, false]
        );
        assert_eq!(
            eval_single(
                &f64_arr,
                FilterPredicate::Eq(FilterValue::Double(pos_nan_64)),
                FloatOrder::Total,
            ),
            vec![false, false, false, false, false, false, true, false]
        );
        assert_eq!(
            eval_single(
                &f64_arr,
                FilterPredicate::Between {
                    low: FilterValue::Double(-0.0),
                    high: FilterValue::Double(1.5),
                },
                FloatOrder::Total,
            ),
            vec![false, false, true, true, true, false, false, false]
        );
        assert_eq!(
            eval_single(
                &f64_arr,
                FilterPredicate::In(vec![
                    FilterValue::Double(neg_nan_64),
                    FilterValue::Double(0.0),
                ]),
                FloatOrder::Total,
            ),
            vec![true, false, false, true, false, false, false, false]
        );
    }

    #[test]
    fn float_total_order_and_sql_eval_on_dict_and_f16_arrays() {
        // DictionaryArray with Float32 values.
        let neg_nan_32 = f32::from_bits(f32::NAN.to_bits() | (1_u32 << 31));
        let dict_vals = Arc::new(Float32Array::from(vec![
            neg_nan_32,
            -0.0_f32,
            0.0_f32,
            f32::NAN,
        ]));
        let keys = Int32Array::from(vec![Some(0), Some(1), Some(2), Some(3), None]);
        let dict = DictionaryArray::try_new(keys, dict_vals).unwrap();
        assert_eq!(
            eval_single(
                &dict,
                FilterPredicate::Eq(FilterValue::Float(-0.0)),
                FloatOrder::Total
            ),
            vec![false, true, false, false, false]
        );
        assert_eq!(
            eval_single(
                &dict,
                FilterPredicate::Gt(FilterValue::Float(-0.0)),
                FloatOrder::Total
            ),
            vec![false, false, true, true, false]
        );

        // Float16 array.
        let f16_neg_nan = ArrowF16::from_bits(0xFE00);
        let f16_neg_zero = ArrowF16::from_bits(0x8000);
        let f16_pos_zero = ArrowF16::from_bits(0x0000);
        let f16_pos_nan = ArrowF16::from_bits(0x7E00);
        let f16_arr = Float16Array::from(vec![
            Some(f16_neg_nan),
            Some(f16_neg_zero),
            Some(f16_pos_zero),
            Some(f16_pos_nan),
            None,
        ]);
        let f16_val = |v: ArrowF16| FilterValue::FixedLenByteArray(v.to_le_bytes().to_vec());
        assert_eq!(
            eval_single(
                &f16_arr,
                FilterPredicate::Eq(f16_val(f16_neg_zero)),
                FloatOrder::Total
            ),
            vec![false, true, false, false, false]
        );
        assert_eq!(
            eval_single(
                &f16_arr,
                FilterPredicate::Eq(f16_val(f16_neg_zero)),
                FloatOrder::Sql
            ),
            vec![false, true, true, false, false]
        );
        assert_eq!(
            eval_single(
                &f16_arr,
                FilterPredicate::Lt(f16_val(f16_pos_zero)),
                FloatOrder::Total
            ),
            vec![true, true, false, false, false]
        );
        assert_eq!(
            eval_single(
                &f16_arr,
                FilterPredicate::Eq(f16_val(f16_pos_nan)),
                FloatOrder::Total
            ),
            vec![false, false, false, true, false]
        );
    }

    fn sample_string_view() -> StringViewArray {
        StringViewArray::from(vec![
            Some(""),                       // 0: empty
            Some("hi"),                     // 1: short inline (2 bytes)
            Some("abcd"),                   // 2: 4-byte inline
            Some("abcdef"),                 // 3: 6-byte inline (5..=12)
            Some("0123456789ab"),           // 4: exact 12-byte inline
            Some("abcd_long_string_alpha"), // 5: long out-of-line, prefix "abcd"
            Some("abcd_long_string_betax"), // 6: long out-of-line, same len & prefix "abcd"
            Some("wxyz_long_string_alpha"), // 7: long out-of-line, different prefix "wxyz"
            None,                           // 8: null
        ])
    }

    fn eval_bytes_single(array: &dyn Array, predicate: FilterPredicate) -> Vec<bool> {
        eval_single(array, predicate, FloatOrder::Sql)
    }

    fn eval_with_mask(
        array: &dyn Array,
        predicate: FilterPredicate,
        mut mask: Vec<bool>,
    ) -> Vec<bool> {
        let deferred = DeferredPredicate {
            predicate,
            float_order: FloatOrder::Sql,
        };
        eval_one_flat(array, LeafConversion::Identity, &deferred, &mut mask).unwrap();
        mask
    }

    #[test]
    fn string_view_eq_and_not_eq() {
        let arr = sample_string_view();
        let bv = |s: &str| FilterValue::ByteArray(s.as_bytes().to_vec());

        assert_eq!(
            eval_bytes_single(&arr, FilterPredicate::Eq(bv(""))),
            vec![true, false, false, false, false, false, false, false, false]
        );
        assert_eq!(
            eval_bytes_single(&arr, FilterPredicate::NotEq(bv(""))),
            vec![false, true, true, true, true, true, true, true, false]
        );
        assert_eq!(
            eval_bytes_single(&arr, FilterPredicate::Eq(bv("hi"))),
            vec![false, true, false, false, false, false, false, false, false]
        );
        assert_eq!(
            eval_bytes_single(&arr, FilterPredicate::Eq(bv("0123456789ab"))),
            vec![false, false, false, false, true, false, false, false, false]
        );
        assert_eq!(
            eval_bytes_single(&arr, FilterPredicate::NotEq(bv("0123456789ab"))),
            vec![true, true, true, true, false, true, true, true, false]
        );
        // Long out-of-line sharing 4-byte prefix and exact length with index 6.
        assert_eq!(
            eval_bytes_single(&arr, FilterPredicate::Eq(bv("abcd_long_string_alpha"))),
            vec![false, false, false, false, false, true, false, false, false]
        );
        assert_eq!(
            eval_bytes_single(&arr, FilterPredicate::NotEq(bv("abcd_long_string_alpha"))),
            vec![true, true, true, true, true, false, true, true, false]
        );
        // Long out-of-line with no match.
        assert_eq!(
            eval_bytes_single(&arr, FilterPredicate::Eq(bv("abcd_long_string_gamma"))),
            vec![false; 9]
        );

        // Non-null array exercises the `!has_nulls` path.
        let non_null = StringViewArray::from(vec![
            "",
            "0123456789ab",
            "abcd_long_string_alpha",
            "abcd_long_string_betax",
        ]);
        assert_eq!(
            eval_bytes_single(&non_null, FilterPredicate::Eq(bv("abcd_long_string_alpha"))),
            vec![false, false, true, false]
        );
        assert_eq!(
            eval_bytes_single(&non_null, FilterPredicate::Eq(bv("0123456789ab"))),
            vec![false, true, false, false]
        );
    }

    #[test]
    fn string_view_starts_with_ends_with_contains_and_fallbacks() {
        let arr = sample_string_view();
        let sw = |p: &str, ci: bool| FilterPredicate::StartsWith {
            prefix: p.as_bytes().to_vec(),
            ignore_ascii_case: ci,
        };
        let ew = |s: &str, ci: bool| FilterPredicate::EndsWith {
            suffix: s.as_bytes().to_vec(),
            ignore_ascii_case: ci,
        };
        let ct = |n: &str, ci: bool| FilterPredicate::Contains {
            needle: n.as_bytes().to_vec(),
            ignore_ascii_case: ci,
        };

        // StartsWith: empty, <=4, 5..=12 inline & out-of-line, exact 12, >12.
        assert_eq!(
            eval_bytes_single(&arr, sw("", false)),
            vec![true, true, true, true, true, true, true, true, false]
        );
        assert_eq!(
            eval_bytes_single(&arr, sw("ab", false)),
            vec![false, false, true, true, false, true, true, false, false]
        );
        assert_eq!(
            eval_bytes_single(&arr, sw("abcd", false)),
            vec![false, false, true, true, false, true, true, false, false]
        );
        assert_eq!(
            eval_bytes_single(&arr, sw("abcdef", false)),
            vec![false, false, false, true, false, false, false, false, false]
        );
        assert_eq!(
            eval_bytes_single(&arr, sw("abcd_long", false)),
            vec![false, false, false, false, false, true, true, false, false]
        );
        assert_eq!(
            eval_bytes_single(&arr, sw("0123456789ab", false)),
            vec![false, false, false, false, true, false, false, false, false]
        );
        assert_eq!(
            eval_bytes_single(&arr, sw("abcd_long_string_a", false)),
            vec![false, false, false, false, false, true, false, false, false]
        );

        // EndsWith & Contains.
        assert_eq!(
            eval_bytes_single(&arr, ew("", false)),
            vec![true, true, true, true, true, true, true, true, false]
        );
        assert_eq!(
            eval_bytes_single(&arr, ew("alpha", false)),
            vec![false, false, false, false, false, true, false, true, false]
        );
        assert_eq!(
            eval_bytes_single(&arr, ew("9ab", false)),
            vec![false, false, false, false, true, false, false, false, false]
        );
        assert_eq!(
            eval_bytes_single(&arr, ct("", false)),
            vec![true, true, true, true, true, true, true, true, false]
        );
        assert_eq!(
            eval_bytes_single(&arr, ct("long_string", false)),
            vec![false, false, false, false, false, true, true, true, false]
        );
        assert_eq!(
            eval_bytes_single(&arr, ct("456", false)),
            vec![false, false, false, false, true, false, false, false, false]
        );

        // Fallback paths: ignore_ascii_case, Gt, In.
        assert_eq!(
            eval_bytes_single(&arr, sw("ABCD", true)),
            vec![false, false, true, true, false, true, true, false, false]
        );
        assert_eq!(
            eval_bytes_single(
                &arr,
                FilterPredicate::Gt(FilterValue::ByteArray(b"hi".to_vec()))
            ),
            vec![false, false, false, false, false, false, false, true, false]
        );
        assert_eq!(
            eval_bytes_single(
                &arr,
                FilterPredicate::In(vec![
                    FilterValue::ByteArray(b"hi".to_vec()),
                    FilterValue::ByteArray(b"wxyz_long_string_alpha".to_vec()),
                ])
            ),
            vec![false, true, false, false, false, false, false, true, false]
        );
    }

    #[test]
    fn string_view_preserves_prefiltered_false_slots() {
        let arr = sample_string_view();
        // Pre-mask out indices 0, 2, 4, 5, 7 (leaving 1, 3, 6, 8 active).
        let base_mask = vec![false, true, false, true, false, false, true, false, true];
        let bv = |s: &str| FilterValue::ByteArray(s.as_bytes().to_vec());

        assert_eq!(
            eval_with_mask(&arr, FilterPredicate::Eq(bv("hi")), base_mask.clone()),
            vec![false, true, false, false, false, false, false, false, false]
        );
        assert_eq!(
            eval_with_mask(&arr, FilterPredicate::NotEq(bv("hi")), base_mask.clone()),
            vec![false, false, false, true, false, false, true, false, false]
        );
        assert_eq!(
            eval_with_mask(
                &arr,
                FilterPredicate::Eq(bv("abcd_long_string_alpha")),
                base_mask.clone()
            ),
            vec![false; 9]
        );
        assert_eq!(
            eval_with_mask(
                &arr,
                FilterPredicate::NotEq(bv("abcd_long_string_alpha")),
                base_mask.clone()
            ),
            vec![false, true, false, true, false, false, true, false, false]
        );
        for pred in [
            FilterPredicate::StartsWith {
                prefix: Vec::new(),
                ignore_ascii_case: false,
            },
            FilterPredicate::EndsWith {
                suffix: Vec::new(),
                ignore_ascii_case: false,
            },
            FilterPredicate::Contains {
                needle: Vec::new(),
                ignore_ascii_case: false,
            },
        ] {
            assert_eq!(
                eval_with_mask(&arr, pred, base_mask.clone()),
                vec![false, true, false, true, false, false, true, false, false]
            );
        }
        assert_eq!(
            eval_with_mask(
                &arr,
                FilterPredicate::StartsWith {
                    prefix: b"ab".to_vec(),
                    ignore_ascii_case: false,
                },
                base_mask.clone()
            ),
            vec![false, false, false, true, false, false, true, false, false]
        );
        assert_eq!(
            eval_with_mask(
                &arr,
                FilterPredicate::StartsWith {
                    prefix: b"abcd_long_string_b".to_vec(),
                    ignore_ascii_case: false,
                },
                base_mask
            ),
            vec![false, false, false, false, false, false, true, false, false]
        );
    }

    #[test]
    fn binary_view_fast_paths_and_prefiltered_mask() {
        let exact12: &[u8] = b"\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c";
        let long_a: &[u8] = b"\xde\xad\xbe\xef_payload_aaaa_01";
        let long_b: &[u8] = b"\xde\xad\xbe\xef_payload_bbbb_01";
        let long_c: &[u8] = b"\xca\xfe\xba\xbe_payload_aaaa_01";
        let arr = BinaryViewArray::from(vec![
            Some(b"".as_slice()),
            Some(b"\xde\xad".as_slice()),
            Some(exact12),
            Some(long_a),
            Some(long_b),
            Some(long_c),
            None,
        ]);
        let bv = |b: &[u8]| FilterValue::ByteArray(b.to_vec());

        assert_eq!(
            eval_bytes_single(&arr, FilterPredicate::Eq(bv(b""))),
            vec![true, false, false, false, false, false, false]
        );
        assert_eq!(
            eval_bytes_single(&arr, FilterPredicate::Eq(bv(exact12))),
            vec![false, false, true, false, false, false, false]
        );
        assert_eq!(
            eval_bytes_single(&arr, FilterPredicate::Eq(bv(long_a))),
            vec![false, false, false, true, false, false, false]
        );
        assert_eq!(
            eval_bytes_single(&arr, FilterPredicate::NotEq(bv(long_a))),
            vec![true, true, true, false, true, true, false]
        );
        assert_eq!(
            eval_bytes_single(
                &arr,
                FilterPredicate::StartsWith {
                    prefix: b"\xde\xad".to_vec(),
                    ignore_ascii_case: false,
                }
            ),
            vec![false, true, false, true, true, false, false]
        );
        assert_eq!(
            eval_bytes_single(
                &arr,
                FilterPredicate::StartsWith {
                    prefix: b"\xde\xad\xbe\xef_pay".to_vec(),
                    ignore_ascii_case: false,
                }
            ),
            vec![false, false, false, true, true, false, false]
        );
        assert_eq!(
            eval_bytes_single(
                &arr,
                FilterPredicate::StartsWith {
                    prefix: b"\xde\xad\xbe\xef_payload_bb".to_vec(),
                    ignore_ascii_case: false,
                }
            ),
            vec![false, false, false, false, true, false, false]
        );
        assert_eq!(
            eval_bytes_single(
                &arr,
                FilterPredicate::EndsWith {
                    suffix: b"aaaa_01".to_vec(),
                    ignore_ascii_case: false,
                }
            ),
            vec![false, false, false, true, false, true, false]
        );
        assert_eq!(
            eval_bytes_single(
                &arr,
                FilterPredicate::Contains {
                    needle: b"payload".to_vec(),
                    ignore_ascii_case: false,
                }
            ),
            vec![false, false, false, true, true, true, false]
        );

        let pre_mask = vec![true, false, true, false, true, false, true];
        assert_eq!(
            eval_with_mask(
                &arr,
                FilterPredicate::Contains {
                    needle: b"payload".to_vec(),
                    ignore_ascii_case: false,
                },
                pre_mask
            ),
            vec![false, false, false, false, true, false, false]
        );
    }
}
