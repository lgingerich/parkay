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
                eval_one_flat(values.as_ref(), conversion, value_pred, &mut dict_matches)?;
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
    conversion: LeafConversion,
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
        DataType::Int8 => eval_prim_as::<Int8Type, i32, _>(array, pred, out, i32::from, parse_i32),
        DataType::Int16 => {
            eval_prim_as::<Int16Type, i32, _>(array, pred, out, i32::from, parse_i32)
        }
        DataType::Int32 => eval_prim::<Int32Type, _>(array, pred, out, parse_i32),
        DataType::Date32 => eval_prim::<Date32Type, _>(array, pred, out, parse_i32),
        DataType::Time32(TimeUnit::Second) => {
            eval_prim::<Time32SecondType, _>(array, pred, out, parse_i32)
        }
        DataType::Time32(TimeUnit::Millisecond) => {
            eval_prim::<Time32MillisecondType, _>(array, pred, out, parse_i32)
        }
        DataType::Decimal32(_, _) => eval_prim::<Decimal32Type, _>(array, pred, out, parse_i32),
        DataType::UInt8 => {
            eval_prim_as::<UInt8Type, u32, _>(array, pred, out, u32::from, parse_u32)
        }
        DataType::UInt16 => {
            eval_prim_as::<UInt16Type, u32, _>(array, pred, out, u32::from, parse_u32)
        }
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
        DataType::Decimal64(_, _) => {
            if matches!(conversion, LeafConversion::Int32ToDecimal64) {
                eval_prim::<Decimal64Type, _>(array, pred, out, parse_i32_as_i64)
            } else {
                eval_prim::<Decimal64Type, _>(array, pred, out, parse_i64)
            }
        }
        DataType::UInt64 => eval_prim::<UInt64Type, _>(array, pred, out, parse_u64),
        DataType::Decimal128(_, _) => {
            if matches!(conversion, LeafConversion::Int32ToDecimal128) {
                eval_prim::<Decimal128Type, _>(array, pred, out, parse_i32_as_i128)
            } else {
                eval_prim::<Decimal128Type, _>(array, pred, out, parse_i64_as_i128)
            }
        }
        DataType::Float32 => eval_float::<Float32Type, _>(array, pred, out, parse_f32),
        DataType::Float64 => eval_float::<Float64Type, _>(array, pred, out, parse_f64),
        DataType::Utf8 => eval_bytes_array::<StringArray>(
            array,
            pred,
            out,
            |s, i| s.value(i).as_bytes(),
            parse_byte_array,
        ),
        DataType::LargeUtf8 => eval_bytes_array::<LargeStringArray>(
            array,
            pred,
            out,
            |s, i| s.value(i).as_bytes(),
            parse_byte_array,
        ),
        DataType::Utf8View => eval_bytes_array::<StringViewArray>(
            array,
            pred,
            out,
            |s, i| s.value(i).as_bytes(),
            parse_byte_array,
        ),
        DataType::Binary => {
            eval_bytes_array::<BinaryArray>(array, pred, out, BinaryArray::value, parse_byte_array)
        }
        DataType::LargeBinary => eval_bytes_array::<LargeBinaryArray>(
            array,
            pred,
            out,
            LargeBinaryArray::value,
            parse_byte_array,
        ),
        DataType::BinaryView => eval_bytes_array::<BinaryViewArray>(
            array,
            pred,
            out,
            BinaryViewArray::value,
            parse_byte_array,
        ),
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
    eval_prim_as::<T, T::Native, _>(array, pred, out, |v| v, parse)
}

fn eval_prim_as<T, W, F>(
    array: &dyn Array,
    pred: &FilterPredicate,
    out: &mut [bool],
    widen: impl Fn(T::Native) -> W,
    parse: F,
) -> Result<(), ArrowError>
where
    T: ArrowPrimitiveType,
    W: Ord + Copy,
    F: Fn(&FilterValue) -> Result<W, ArrowError>,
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
        |i| widen(vals[i]),
        pred,
        parse,
        out,
    )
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
    let len = arr.len();
    let has_nulls = arr.null_count() > 0;
    // Avoid per-row libc `memcmp(..., 0)` calls on empty-string / empty-binary predicates.
    match pred {
        FilterPredicate::Eq(v) if parse(v)?.is_empty() => {
            apply_mask(
                len,
                has_nulls,
                |i| arr.is_null(i),
                |i| get(arr, i).is_empty(),
                out,
            );
            return Ok(());
        }
        FilterPredicate::NotEq(v) if parse(v)?.is_empty() => {
            apply_mask(
                len,
                has_nulls,
                |i| arr.is_null(i),
                |i| !get(arr, i).is_empty(),
                out,
            );
            return Ok(());
        }
        _ => {}
    }
    if eval_bytes_pattern(arr, len, has_nulls, pred, &get, out) {
        return Ok(());
    }
    eval_ord_loop(
        len,
        has_nulls,
        |i| arr.is_null(i),
        |i| get(arr, i),
        pred,
        parse,
        out,
    )
}

fn eval_bytes_pattern<'a, A: Array + 'static>(
    arr: &'a A,
    len: usize,
    has_nulls: bool,
    pred: &'a FilterPredicate,
    get: &impl Fn(&'a A, usize) -> &'a [u8],
    out: &mut [bool],
) -> bool {
    let is_null = |i| arr.is_null(i);
    match pred {
        FilterPredicate::StartsWith {
            prefix,
            ignore_ascii_case,
        } => apply_mask(
            len,
            has_nulls,
            is_null,
            |i| {
                let v = get(arr, i);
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
                let v = get(arr, i);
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
            |i| bytes_contains(get(arr, i), needle, *ignore_ascii_case),
            out,
        ),
        FilterPredicate::Like {
            pattern,
            ignore_ascii_case,
        } => apply_mask(
            len,
            has_nulls,
            is_null,
            |i| bytes_like_match(get(arr, i), pattern, *ignore_ascii_case),
            out,
        ),
        FilterPredicate::EqIgnoreAsciiCase(lit) => {
            apply_mask(
                len,
                has_nulls,
                is_null,
                |i| get(arr, i).eq_ignore_ascii_case(lit),
                out,
            );
        }
        FilterPredicate::NotEqIgnoreAsciiCase(lit) => {
            apply_mask(
                len,
                has_nulls,
                is_null,
                |i| !get(arr, i).eq_ignore_ascii_case(lit),
                out,
            );
        }
        FilterPredicate::InIgnoreAsciiCase(list) => apply_mask(
            len,
            has_nulls,
            is_null,
            |i| list.iter().any(|lit| get(arr, i).eq_ignore_ascii_case(lit)),
            out,
        ),
        _ => return false,
    }
    true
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
        FilterPredicate::StartsWith { .. }
        | FilterPredicate::EndsWith { .. }
        | FilterPredicate::Contains { .. }
        | FilterPredicate::Like { .. }
        | FilterPredicate::EqIgnoreAsciiCase(_)
        | FilterPredicate::NotEqIgnoreAsciiCase(_)
        | FilterPredicate::InIgnoreAsciiCase(_) => {
            return Err(ArrowError::InvalidFilter {
                reason: "string pattern / ASCII case-insensitive predicate requires a byte/string column"
                    .to_owned(),
            });
        }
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
        FilterPredicate::StartsWith { .. }
        | FilterPredicate::EndsWith { .. }
        | FilterPredicate::Contains { .. }
        | FilterPredicate::Like { .. }
        | FilterPredicate::EqIgnoreAsciiCase(_)
        | FilterPredicate::NotEqIgnoreAsciiCase(_)
        | FilterPredicate::InIgnoreAsciiCase(_) => {
            return Err(ArrowError::InvalidFilter {
                reason: "string pattern / ASCII case-insensitive predicate requires a byte/string column"
                    .to_owned(),
            });
        }
    }
    Ok(())
}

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
        (0..=limit).any(|i| {
            haystack[i].eq_ignore_ascii_case(&first)
                && haystack[i..i + needle.len()].eq_ignore_ascii_case(needle)
        })
    } else {
        (0..=limit).any(|i| haystack[i] == first && &haystack[i..i + needle.len()] == needle)
    }
}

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
