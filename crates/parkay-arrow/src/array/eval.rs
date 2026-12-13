//! In-memory predicate evaluation on already-decoded Arrow arrays for batch-synchronous
//! filtering of projected filter columns (avoiding double decompression).

use arrow_array::types::{
    ArrowDictionaryKeyType, ArrowPrimitiveType, Date32Type, Date64Type, Decimal32Type,
    Decimal64Type, Decimal128Type, DurationMicrosecondType, DurationMillisecondType,
    DurationNanosecondType, DurationSecondType, Float32Type, Float64Type, Int8Type, Int16Type,
    Int32Type, Int64Type, Time32MillisecondType, Time32SecondType, Time64MicrosecondType,
    Time64NanosecondType, TimestampMicrosecondType, TimestampMillisecondType,
    TimestampNanosecondType, TimestampSecondType, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use arrow_array::{
    Array, BinaryArray, BinaryViewArray, BooleanArray, DictionaryArray, FixedSizeBinaryArray,
    LargeBinaryArray, LargeStringArray, PrimitiveArray, StringArray, StringViewArray,
};
use arrow_buffer::ArrowNativeType as _;
use arrow_schema::{DataType, TimeUnit};
use parkay::metadata::Node;
use parkay::types::{LogicalType, PhysicalType};

use crate::ArrowError;
use crate::filter::{FilterPredicate, FilterValue};
use crate::schema::{LeafConversion, LeafPlan};

/// Returns `true` when `leaf` can be decoded once per batch and evaluated directly on its
/// Arrow [`Array`] (avoiding double decompression in Stage 4), rather than running
/// `ColumnReader::filter` over the whole row group beforehand.
pub(crate) fn supports_arrow_eval(leaf: &LeafPlan, node: Node<'_>) -> bool {
    if !leaf.ancestors.is_empty() || node.repetition_level_max() > 0 {
        return false;
    }
    let Some(phys) = node.physical_type() else {
        return false;
    };
    let is_decimal = matches!(node.logical_type(), Some(LogicalType::Decimal { .. }));
    match (phys, leaf.value_type(), leaf.conversion) {
        (PhysicalType::Boolean, DataType::Boolean, LeafConversion::Identity)
        | (
            PhysicalType::Int32,
            DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::Date32
            | DataType::Time32(_)
            | DataType::Decimal32(_, _),
            LeafConversion::Identity
            | LeafConversion::Int32ToNarrow1
            | LeafConversion::Int32ToNarrow2,
        )
        | (
            PhysicalType::Int32,
            DataType::Decimal64(_, _) | DataType::Decimal128(_, _),
            LeafConversion::Int32ToDecimal64 | LeafConversion::Int32ToDecimal128,
        )
        | (
            PhysicalType::Int64,
            DataType::Int64
            | DataType::UInt64
            | DataType::Date64
            | DataType::Time64(_)
            | DataType::Timestamp(_, _)
            | DataType::Duration(_)
            | DataType::Decimal64(_, _),
            LeafConversion::Identity,
        )
        | (PhysicalType::Int64, DataType::Decimal128(_, _), LeafConversion::Int64ToDecimal128)
        | (PhysicalType::Float, DataType::Float32, LeafConversion::Identity)
        | (PhysicalType::Double, DataType::Float64, LeafConversion::Identity) => true,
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
        ) => !is_decimal,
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
    predicates: &[FilterPredicate],
    out: &mut [bool],
) -> Result<(), ArrowError> {
    debug_assert_eq!(out.len(), array.len());
    out.fill(true);
    if array.is_empty() {
        return Ok(());
    }
    if let DataType::Dictionary(key_type, _) = array.data_type() {
        match key_type.as_ref() {
            DataType::Int8 => eval_dict::<Int8Type>(array, predicates, out),
            DataType::Int16 => eval_dict::<Int16Type>(array, predicates, out),
            DataType::Int32 => eval_dict::<Int32Type>(array, predicates, out),
            DataType::Int64 => eval_dict::<Int64Type>(array, predicates, out),
            DataType::UInt8 => eval_dict::<UInt8Type>(array, predicates, out),
            DataType::UInt16 => eval_dict::<UInt16Type>(array, predicates, out),
            DataType::UInt32 => eval_dict::<UInt32Type>(array, predicates, out),
            DataType::UInt64 => eval_dict::<UInt64Type>(array, predicates, out),
            other => Err(ArrowError::InvalidFilter {
                reason: format!("unsupported dictionary key type {other} in batch filter"),
            }),
        }
    } else {
        for pred in predicates {
            eval_one_flat(array, pred, out)?;
        }
        Ok(())
    }
}

fn eval_dict<K: ArrowDictionaryKeyType>(
    array: &dyn Array,
    predicates: &[FilterPredicate],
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
    for pred in predicates {
        match pred {
            FilterPredicate::IsNull => need_null = true,
            FilterPredicate::IsNotNull => need_non_null = true,
            value_pred => {
                need_non_null = true;
                eval_one_flat(values.as_ref(), value_pred, &mut dict_matches)?;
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
    if keys.null_count() == 0 {
        for (slot, &key) in out.iter_mut().zip(raw_keys.iter()) {
            *slot = dict_matches.get(key.as_usize()).copied().unwrap_or(false);
        }
    } else {
        for (i, (slot, &key)) in out.iter_mut().zip(raw_keys.iter()).enumerate() {
            if keys.is_null(i) {
                *slot = false;
            } else {
                *slot = dict_matches.get(key.as_usize()).copied().unwrap_or(false);
            }
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "flat exhaustive DataType dispatch table across Arrow primitive and byte types"
)]
fn eval_one_flat(
    array: &dyn Array,
    pred: &FilterPredicate,
    out: &mut [bool],
) -> Result<(), ArrowError> {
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
            return Ok(());
        }
        FilterPredicate::IsNotNull => {
            if array.null_count() > 0 {
                for (i, slot) in out.iter_mut().enumerate() {
                    if *slot && array.is_null(i) {
                        *slot = false;
                    }
                }
            }
            return Ok(());
        }
        _ => {}
    }

    match array.data_type() {
        DataType::Boolean => eval_bool(array, pred, out),
        DataType::Int8 => eval_prim::<Int8Type, _>(array, pred, out, parse_i8),
        DataType::Int16 => eval_prim::<Int16Type, _>(array, pred, out, parse_i16),
        DataType::Int32 => eval_prim::<Int32Type, _>(array, pred, out, parse_i32),
        DataType::Date32 => eval_prim::<Date32Type, _>(array, pred, out, parse_i32),
        DataType::Time32(TimeUnit::Second) => {
            eval_prim::<Time32SecondType, _>(array, pred, out, parse_i32)
        }
        DataType::Time32(TimeUnit::Millisecond) => {
            eval_prim::<Time32MillisecondType, _>(array, pred, out, parse_i32)
        }
        DataType::Decimal32(_, _) => eval_prim::<Decimal32Type, _>(array, pred, out, parse_i32),
        DataType::UInt8 => eval_prim::<UInt8Type, _>(array, pred, out, parse_u8),
        DataType::UInt16 => eval_prim::<UInt16Type, _>(array, pred, out, parse_u16),
        DataType::UInt32 => eval_prim::<UInt32Type, _>(array, pred, out, parse_u32),
        DataType::Int64 => eval_prim::<Int64Type, _>(array, pred, out, parse_i64),
        DataType::Date64 => eval_prim::<Date64Type, _>(array, pred, out, parse_i64),
        DataType::Time64(TimeUnit::Microsecond) => {
            eval_prim::<Time64MicrosecondType, _>(array, pred, out, parse_i64)
        }
        DataType::Time64(TimeUnit::Nanosecond) => {
            eval_prim::<Time64NanosecondType, _>(array, pred, out, parse_i64)
        }
        DataType::Timestamp(TimeUnit::Second, _) => {
            eval_prim::<TimestampSecondType, _>(array, pred, out, parse_i64)
        }
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            eval_prim::<TimestampMillisecondType, _>(array, pred, out, parse_i64)
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            eval_prim::<TimestampMicrosecondType, _>(array, pred, out, parse_i64)
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            eval_prim::<TimestampNanosecondType, _>(array, pred, out, parse_i64)
        }
        DataType::Duration(TimeUnit::Second) => {
            eval_prim::<DurationSecondType, _>(array, pred, out, parse_i64)
        }
        DataType::Duration(TimeUnit::Millisecond) => {
            eval_prim::<DurationMillisecondType, _>(array, pred, out, parse_i64)
        }
        DataType::Duration(TimeUnit::Microsecond) => {
            eval_prim::<DurationMicrosecondType, _>(array, pred, out, parse_i64)
        }
        DataType::Duration(TimeUnit::Nanosecond) => {
            eval_prim::<DurationNanosecondType, _>(array, pred, out, parse_i64)
        }
        DataType::Decimal64(_, _) => eval_prim::<Decimal64Type, _>(array, pred, out, parse_i64),
        DataType::UInt64 => eval_prim::<UInt64Type, _>(array, pred, out, parse_u64),
        DataType::Decimal128(_, _) => eval_prim::<Decimal128Type, _>(array, pred, out, parse_i128),
        DataType::Float32 => eval_float::<Float32Type, _>(array, pred, out, parse_f32),
        DataType::Float64 => eval_float::<Float64Type, _>(array, pred, out, parse_f64),
        DataType::Utf8 => eval_bytes(array, pred, out, |a, i| {
            a.as_any()
                .downcast_ref::<StringArray>()
                .map(|s| s.value(i).as_bytes())
        }),
        DataType::LargeUtf8 => eval_bytes(array, pred, out, |a, i| {
            a.as_any()
                .downcast_ref::<LargeStringArray>()
                .map(|s| s.value(i).as_bytes())
        }),
        DataType::Utf8View => eval_bytes(array, pred, out, |a, i| {
            a.as_any()
                .downcast_ref::<StringViewArray>()
                .map(|s| s.value(i).as_bytes())
        }),
        DataType::Binary => eval_bytes(array, pred, out, |a, i| {
            a.as_any().downcast_ref::<BinaryArray>().map(|s| s.value(i))
        }),
        DataType::LargeBinary => eval_bytes(array, pred, out, |a, i| {
            a.as_any()
                .downcast_ref::<LargeBinaryArray>()
                .map(|s| s.value(i))
        }),
        DataType::BinaryView => eval_bytes(array, pred, out, |a, i| {
            a.as_any()
                .downcast_ref::<BinaryViewArray>()
                .map(|s| s.value(i))
        }),
        DataType::FixedSizeBinary(_) => eval_bytes(array, pred, out, |a, i| {
            a.as_any()
                .downcast_ref::<FixedSizeBinaryArray>()
                .map(|s| s.value(i))
        }),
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

fn eval_prim<T, F>(
    array: &dyn Array,
    pred: &FilterPredicate,
    out: &mut [bool],
    parse: F,
) -> Result<(), ArrowError>
where
    T: ArrowPrimitiveType,
    T::Native: Ord + Copy,
    F: Fn(&FilterValue) -> Result<T::Native, ArrowError>,
{
    let Some(arr) = array.as_any().downcast_ref::<PrimitiveArray<T>>() else {
        return Err(ArrowError::InvalidFilter {
            reason: format!("unexpected primitive array type {}", array.data_type()),
        });
    };
    let vals = arr.values();
    let has_nulls = arr.null_count() > 0;
    eval_ord_loop(
        arr.len(),
        has_nulls,
        |i| arr.is_null(i),
        |i| vals[i],
        pred,
        parse,
        out,
    )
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
            *slot &= keep(i);
        }
    }
}

fn eval_ord_loop<V, F>(
    len: usize,
    has_nulls: bool,
    is_null: impl Fn(usize) -> bool,
    get: impl Fn(usize) -> V,
    pred: &FilterPredicate,
    parse: F,
    out: &mut [bool],
) -> Result<(), ArrowError>
where
    V: Ord + Copy,
    F: Fn(&FilterValue) -> Result<V, ArrowError>,
{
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
            let mut set: Vec<V> = list.iter().map(parse).collect::<Result<_, _>>()?;
            if set.len() <= 8 {
                apply_mask(len, has_nulls, is_null, |i| set.contains(&get(i)), out);
            } else {
                set.sort_unstable();
                set.dedup();
                apply_mask(
                    len,
                    has_nulls,
                    is_null,
                    |i| set.binary_search(&get(i)).is_ok(),
                    out,
                );
            }
        }
        FilterPredicate::IsNull | FilterPredicate::IsNotNull => {}
    }
    Ok(())
}

fn eval_float<T, F>(
    array: &dyn Array,
    pred: &FilterPredicate,
    out: &mut [bool],
    parse: F,
) -> Result<(), ArrowError>
where
    T: ArrowPrimitiveType,
    T::Native: PartialOrd + Copy,
    F: Fn(&FilterValue) -> Result<T::Native, ArrowError>,
{
    let Some(arr) = array.as_any().downcast_ref::<PrimitiveArray<T>>() else {
        return Err(ArrowError::InvalidFilter {
            reason: format!("unexpected float array type {}", array.data_type()),
        });
    };
    let vals = arr.values();
    let len = arr.len();
    let has_nulls = arr.null_count() > 0;
    let is_null = |i| arr.is_null(i);
    match pred {
        FilterPredicate::Eq(v) => {
            let t = parse(v)?;
            apply_mask(len, has_nulls, is_null, |i| vals[i] == t, out);
        }
        FilterPredicate::NotEq(v) => {
            let t = parse(v)?;
            apply_mask(len, has_nulls, is_null, |i| vals[i] != t, out);
        }
        FilterPredicate::Lt(v) => {
            let t = parse(v)?;
            apply_mask(len, has_nulls, is_null, |i| vals[i] < t, out);
        }
        FilterPredicate::LtEq(v) => {
            let t = parse(v)?;
            apply_mask(len, has_nulls, is_null, |i| vals[i] <= t, out);
        }
        FilterPredicate::Gt(v) => {
            let t = parse(v)?;
            apply_mask(len, has_nulls, is_null, |i| vals[i] > t, out);
        }
        FilterPredicate::GtEq(v) => {
            let t = parse(v)?;
            apply_mask(len, has_nulls, is_null, |i| vals[i] >= t, out);
        }
        FilterPredicate::Between { low, high } => {
            let lo = parse(low)?;
            let hi = parse(high)?;
            apply_mask(
                len,
                has_nulls,
                is_null,
                |i| vals[i] >= lo && vals[i] <= hi,
                out,
            );
        }
        FilterPredicate::In(list) => {
            let targets: Vec<T::Native> = list.iter().map(parse).collect::<Result<_, _>>()?;
            apply_mask(
                len,
                has_nulls,
                is_null,
                |i| targets.iter().any(|&t| vals[i] == t),
                out,
            );
        }
        FilterPredicate::IsNull | FilterPredicate::IsNotNull => {}
    }
    Ok(())
}

fn parse_bytes(v: &FilterValue) -> Result<&[u8], ArrowError> {
    match v {
        FilterValue::ByteArray(b) | FilterValue::FixedLenByteArray(b) => Ok(b.as_slice()),
        other => Err(type_mismatch("ByteArray", other)),
    }
}

fn eval_bytes<'a>(
    array: &'a dyn Array,
    pred: &FilterPredicate,
    out: &mut [bool],
    get: impl Fn(&'a dyn Array, usize) -> Option<&'a [u8]>,
) -> Result<(), ArrowError> {
    let parse_b = parse_bytes;
    let len = array.len();
    let has_nulls = array.null_count() > 0;
    let is_null = |i| array.is_null(i);
    match pred {
        FilterPredicate::Eq(v) => {
            let t = parse_b(v)?;
            apply_mask(len, has_nulls, is_null, |i| get(array, i) == Some(t), out);
        }
        FilterPredicate::NotEq(v) => {
            let t = parse_b(v)?;
            apply_mask(
                len,
                has_nulls,
                is_null,
                |i| get(array, i).is_some_and(|x| x != t),
                out,
            );
        }
        FilterPredicate::Lt(v) => {
            let t = parse_b(v)?;
            apply_mask(
                len,
                has_nulls,
                is_null,
                |i| get(array, i).is_some_and(|x| x < t),
                out,
            );
        }
        FilterPredicate::LtEq(v) => {
            let t = parse_b(v)?;
            apply_mask(
                len,
                has_nulls,
                is_null,
                |i| get(array, i).is_some_and(|x| x <= t),
                out,
            );
        }
        FilterPredicate::Gt(v) => {
            let t = parse_b(v)?;
            apply_mask(
                len,
                has_nulls,
                is_null,
                |i| get(array, i).is_some_and(|x| x > t),
                out,
            );
        }
        FilterPredicate::GtEq(v) => {
            let t = parse_b(v)?;
            apply_mask(
                len,
                has_nulls,
                is_null,
                |i| get(array, i).is_some_and(|x| x >= t),
                out,
            );
        }
        FilterPredicate::Between { low, high } => {
            let lo = parse_b(low)?;
            let hi = parse_b(high)?;
            apply_mask(
                len,
                has_nulls,
                is_null,
                |i| get(array, i).is_some_and(|x| x >= lo && x <= hi),
                out,
            );
        }
        FilterPredicate::In(list) => {
            let mut set: Vec<&[u8]> = list.iter().map(parse_b).collect::<Result<_, _>>()?;
            if set.len() <= 8 {
                apply_mask(
                    len,
                    has_nulls,
                    is_null,
                    |i| get(array, i).is_some_and(|x| set.contains(&x)),
                    out,
                );
            } else {
                set.sort_unstable();
                set.dedup();
                apply_mask(
                    len,
                    has_nulls,
                    is_null,
                    |i| get(array, i).is_some_and(|x| set.binary_search(&x).is_ok()),
                    out,
                );
            }
        }
        FilterPredicate::IsNull | FilterPredicate::IsNotNull => {}
    }
    Ok(())
}

fn type_mismatch(expected: &str, found: &FilterValue) -> ArrowError {
    ArrowError::InvalidFilter {
        reason: format!("filter literal {found:?} incompatible with {expected} column"),
    }
}

fn parse_i8(v: &FilterValue) -> Result<i8, ArrowError> {
    match v {
        FilterValue::Int32(n) => Ok(*n as i8),
        other => Err(type_mismatch("Int8", other)),
    }
}

fn parse_i16(v: &FilterValue) -> Result<i16, ArrowError> {
    match v {
        FilterValue::Int32(n) => Ok(*n as i16),
        other => Err(type_mismatch("Int16", other)),
    }
}

fn parse_i32(v: &FilterValue) -> Result<i32, ArrowError> {
    match v {
        FilterValue::Int32(n) => Ok(*n),
        other => Err(type_mismatch("Int32", other)),
    }
}

fn parse_u8(v: &FilterValue) -> Result<u8, ArrowError> {
    match v {
        FilterValue::Int32(n) => Ok(n.cast_unsigned() as u8),
        other => Err(type_mismatch("UInt8", other)),
    }
}

fn parse_u16(v: &FilterValue) -> Result<u16, ArrowError> {
    match v {
        FilterValue::Int32(n) => Ok(n.cast_unsigned() as u16),
        other => Err(type_mismatch("UInt16", other)),
    }
}

fn parse_u32(v: &FilterValue) -> Result<u32, ArrowError> {
    match v {
        FilterValue::Int32(n) => Ok(n.cast_unsigned()),
        other => Err(type_mismatch("UInt32", other)),
    }
}

fn parse_i64(v: &FilterValue) -> Result<i64, ArrowError> {
    match v {
        FilterValue::Int64(n) => Ok(*n),
        FilterValue::Int32(n) => Ok(i64::from(*n)),
        other => Err(type_mismatch("Int64", other)),
    }
}

fn parse_u64(v: &FilterValue) -> Result<u64, ArrowError> {
    match v {
        FilterValue::Int64(n) => Ok(n.cast_unsigned()),
        other => Err(type_mismatch("UInt64", other)),
    }
}

fn parse_i128(v: &FilterValue) -> Result<i128, ArrowError> {
    match v {
        FilterValue::Int64(n) => Ok(i128::from(*n)),
        FilterValue::Int32(n) => Ok(i128::from(*n)),
        other => Err(type_mismatch("Decimal128", other)),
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
