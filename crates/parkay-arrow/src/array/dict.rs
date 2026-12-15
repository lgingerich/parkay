//! Dictionary-preserved Arrow decoding: decodes the Parquet dictionary once per row
//! group via [`ColumnReader::read_dictionary`], reads narrow integer codes per batch, and
//! wraps them into Arrow [`DictionaryArray`](arrow_array::DictionaryArray) with zero-copy
//! key handoff when widths match.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::types::{
    ArrowDictionaryKeyType, Date32Type, Date64Type, Decimal32Type, Decimal64Type, Decimal128Type,
    Decimal256Type, DurationMicrosecondType, DurationMillisecondType, DurationNanosecondType,
    DurationSecondType, Float16Type, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type,
    Int64Type, IntervalDayTimeType, IntervalMonthDayNanoType, IntervalYearMonthType,
    Time32MillisecondType, Time32SecondType, Time64MicrosecondType, Time64NanosecondType,
    TimestampMicrosecondType, TimestampMillisecondType, TimestampNanosecondType,
    TimestampSecondType, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use arrow_array::{
    Array, ArrayRef, ArrowPrimitiveType, BinaryArray, BinaryViewArray, BooleanArray,
    FixedSizeBinaryArray, LargeBinaryArray, LargeStringArray, PrimitiveArray, StringArray,
    StringViewArray,
};
use arrow_buffer::{Buffer, MutableBuffer, NullBuffer, ScalarBuffer};
use arrow_schema::{DataType, IntervalUnit, TimeUnit};
use parkay::column::{Chunk, ChunkBytes, Codecs, ColumnReader, ValuesLayout};
use parkay::metadata::Schema as ParquetSchema;

use super::leaf::{
    BatchSizing, BatchWindow, DecodedLeaf, LeafBuffers, LeafInput, decode_leaf_batch,
};
use crate::ArrowError;
use crate::decoder::ChunkDataSource;
use crate::schema::LeafPlan;
use crate::unchecked;

/// Decoded dictionary state cached once per row group for a dictionary-encoded leaf.
#[derive(Debug)]
pub(crate) struct LoadedDictionary {
    pub(crate) values: ArrayRef,
    pub(crate) code_size: u32,
}

/// Decodes a chunk's dictionary page once into an Arrow [`ArrayRef`] and returns it
/// alongside `parkay`'s narrow code width (`1`, `2`, or `4` bytes).
pub(crate) fn load_dictionary<'a, S: ChunkDataSource>(
    reader: &mut ColumnReader,
    chunk: &Chunk,
    bytes: ChunkBytes<'a>,
    source: &'a S,
    codecs: &mut Codecs,
    plan: &LeafPlan,
) -> Result<LoadedDictionary, ArrowError> {
    let layout = chunk.values_layout_for(plan.read_options);
    let mut bufs = LeafBuffers::allocate(layout, false, BatchSizing::for_rows(256), &[]);
    bufs.read_dictionary(reader, bytes, source, codecs, plan.column_index)?;

    let code_size = reader.dictionary_code_size().unwrap_or(1);
    let value_type = plan.value_type();
    let decoded = bufs.finish(value_type, plan.conversion, false, &[])?;
    Ok(LoadedDictionary {
        values: decoded.array,
        code_size,
    })
}

/// Decodes one batch of narrow dictionary codes from `reader` and wraps them together
/// with `dict.values` into an Arrow `DictionaryArray` matching `key_type`.
pub(crate) fn decode_dictionary_batch<S: ChunkDataSource>(
    input: LeafInput<'_, S>,
    codecs: &mut Codecs,
    parquet_schema: &ParquetSchema,
    plan: &LeafPlan,
    dict: (&LoadedDictionary, &DataType),
    window: BatchWindow<'_>,
) -> Result<DecodedLeaf, ArrowError> {
    let (dict, key_type) = dict;
    let code_layout = ValuesLayout::Fixed {
        value_size: dict.code_size,
    };
    let mut bufs = LeafBuffers::allocate(
        code_layout,
        input.chunk.is_leaf_nullable(),
        window.initial_sizing(),
        &plan.ancestors,
    );
    bufs.read_window(input, codecs, parquet_schema, plan, window)?;

    // Drop `nulls` for non-nullable leaves when the dictionary is non-empty (so masked
    // zero keys are in-bounds and a `REQUIRED Struct` parent sees no unmasked nulls).
    // Only preserve `nulls` on a non-nullable leaf when the dictionary page has 0 entries
    // (an all-null row group) so key `0` is never treated as a valid dictionary index.
    let keep_nulls = plan.nullable || dict.values.is_empty();
    let (raw_codes, slot_count, row_count, nulls, ancestors) =
        bufs.into_raw_fixed(keep_nulls, &plan.ancestors);
    let array = build_dictionary_from_codes(
        raw_codes,
        dict.code_size,
        slot_count,
        nulls,
        Arc::clone(&dict.values),
        key_type,
        plan.column_index,
    )?;
    Ok(DecodedLeaf {
        array,
        row_count,
        ancestors,
        var_bytes_written: 0,
    })
}

/// Decodes a non-dictionary (or dictionary-fallback) chunk as materialized values, then
/// dictionary-encodes the batch so it conforms to a schema requiring
/// `DataType::Dictionary(key_type, value_type)`.
pub(crate) fn decode_fallback_dictionary_batch<S: ChunkDataSource>(
    input: LeafInput<'_, S>,
    codecs: &mut Codecs,
    parquet_schema: &ParquetSchema,
    plan: &LeafPlan,
    window: BatchWindow<'_>,
    convert_scratch: &mut Option<MutableBuffer>,
) -> Result<DecodedLeaf, ArrowError> {
    let key_type = match &plan.data_type {
        DataType::Dictionary(k, _) => k.as_ref(),
        _ => &DataType::Int32,
    };
    let mut decoded =
        decode_leaf_batch(input, codecs, parquet_schema, plan, window, convert_scratch)?;
    decoded.array = encode_array_as_dictionary(&decoded.array, key_type, plan.column_index)?;
    Ok(decoded)
}

fn build_dictionary_from_codes(
    raw_codes: MutableBuffer,
    code_size: u32,
    slot_count: usize,
    nulls: Option<NullBuffer>,
    values: ArrayRef,
    key_type: &DataType,
    column: u32,
) -> Result<ArrayRef, ArrowError> {
    let dict_len = values.len();
    match key_type {
        DataType::UInt8 => Ok(wrap_dict_keys::<UInt8Type>(
            cast_codes_1byte(
                raw_codes,
                code_size,
                slot_count,
                dict_len,
                usize::from(u8::MAX) + 1,
                DataType::UInt8,
                column,
            )?,
            slot_count,
            nulls,
            values,
        )),
        DataType::Int8 => Ok(wrap_dict_keys::<Int8Type>(
            cast_codes_1byte(
                raw_codes,
                code_size,
                slot_count,
                dict_len,
                i8::MAX as usize + 1,
                DataType::Int8,
                column,
            )?,
            slot_count,
            nulls,
            values,
        )),
        DataType::UInt16 => Ok(wrap_dict_keys::<UInt16Type>(
            cast_codes_2byte(
                raw_codes,
                code_size,
                slot_count,
                dict_len,
                usize::from(u16::MAX) + 1,
                DataType::UInt16,
                column,
            )?,
            slot_count,
            nulls,
            values,
        )),
        DataType::Int16 => Ok(wrap_dict_keys::<Int16Type>(
            cast_codes_2byte(
                raw_codes,
                code_size,
                slot_count,
                dict_len,
                i16::MAX as usize + 1,
                DataType::Int16,
                column,
            )?,
            slot_count,
            nulls,
            values,
        )),
        DataType::UInt32 => Ok(wrap_dict_keys::<UInt32Type>(
            cast_codes_u32(raw_codes, code_size, slot_count),
            slot_count,
            nulls,
            values,
        )),
        DataType::Int32 => Ok(wrap_dict_keys::<Int32Type>(
            cast_codes_i32(raw_codes, code_size, slot_count, dict_len, column)?,
            slot_count,
            nulls,
            values,
        )),
        DataType::UInt64 => Ok(wrap_dict_keys::<UInt64Type>(
            cast_codes_u64(&raw_codes, code_size, slot_count),
            slot_count,
            nulls,
            values,
        )),
        DataType::Int64 => Ok(wrap_dict_keys::<Int64Type>(
            cast_codes_u64(&raw_codes, code_size, slot_count),
            slot_count,
            nulls,
            values,
        )),
        other => Err(ArrowError::IncompatibleSchema {
            field: format!("column {column}"),
            arrow_type: other.clone(),
            reason: "unsupported dictionary key type".to_owned(),
        }),
    }
}

fn wrap_dict_keys<K: ArrowDictionaryKeyType>(
    buf: Buffer,
    slot_count: usize,
    nulls: Option<NullBuffer>,
    values: ArrayRef,
) -> ArrayRef {
    let scalar = ScalarBuffer::<K::Native>::new(buf, 0, slot_count);
    let keys = PrimitiveArray::<K>::new(scalar, nulls);
    unchecked::into_ref(unchecked::dictionary_array(keys, values))
}

fn check_key_range(
    dict_len: usize,
    max_entries: usize,
    key_type: DataType,
    column: u32,
) -> Result<(), ArrowError> {
    if dict_len > max_entries {
        return Err(ArrowError::IncompatibleSchema {
            field: format!("column {column}"),
            arrow_type: key_type,
            reason: format!("dictionary has {dict_len} entries, exceeding {max_entries}"),
        });
    }
    Ok(())
}

fn cast_codes_1byte(
    raw: MutableBuffer,
    code_size: u32,
    count: usize,
    dict_len: usize,
    max_entries: usize,
    key_type: DataType,
    column: u32,
) -> Result<Buffer, ArrowError> {
    check_key_range(dict_len, max_entries, key_type, column)?;
    if code_size == 1 {
        return Ok(Buffer::from(raw));
    }
    let src = raw.as_slice();
    let out: Vec<u8> = if code_size == 2 {
        let (in_chunks, _) = src[..count * 2].as_chunks::<2>();
        in_chunks
            .iter()
            .map(|chunk| u16::from_le_bytes(*chunk) as u8)
            .collect()
    } else {
        let (in_chunks, _) = src[..count * 4].as_chunks::<4>();
        in_chunks
            .iter()
            .map(|chunk| u32::from_le_bytes(*chunk) as u8)
            .collect()
    };
    Ok(Buffer::from_vec(out))
}

fn cast_codes_2byte(
    raw: MutableBuffer,
    code_size: u32,
    count: usize,
    dict_len: usize,
    max_entries: usize,
    key_type: DataType,
    column: u32,
) -> Result<Buffer, ArrowError> {
    check_key_range(dict_len, max_entries, key_type, column)?;
    if code_size == 2 {
        return Ok(Buffer::from(raw));
    }
    let src = raw.as_slice();
    let out: Vec<u16> = if code_size == 1 {
        src[..count].iter().map(|&byte| u16::from(byte)).collect()
    } else {
        let (in_chunks, _) = src[..count * 4].as_chunks::<4>();
        in_chunks
            .iter()
            .map(|chunk| u32::from_le_bytes(*chunk) as u16)
            .collect()
    };
    Ok(Buffer::from_vec(out))
}

fn cast_codes_u32(raw: MutableBuffer, code_size: u32, count: usize) -> Buffer {
    if code_size == 4 {
        return Buffer::from(raw);
    }
    let src = raw.as_slice();
    let out: Vec<u32> = if code_size == 1 {
        src[..count].iter().map(|&byte| u32::from(byte)).collect()
    } else {
        let (in_chunks, _) = src[..count * 2].as_chunks::<2>();
        in_chunks
            .iter()
            .map(|chunk| u32::from(u16::from_le_bytes(*chunk)))
            .collect()
    };
    Buffer::from_vec(out)
}

fn cast_codes_i32(
    raw: MutableBuffer,
    code_size: u32,
    count: usize,
    dict_len: usize,
    column: u32,
) -> Result<Buffer, ArrowError> {
    check_key_range(dict_len, i32::MAX as usize, DataType::Int32, column)?;
    Ok(cast_codes_u32(raw, code_size, count))
}

fn cast_codes_u64(raw: &MutableBuffer, code_size: u32, count: usize) -> Buffer {
    let src = raw.as_slice();
    let out: Vec<u64> = match code_size {
        1 => src[..count].iter().map(|&byte| u64::from(byte)).collect(),
        2 => {
            let (in_chunks, _) = src[..count * 2].as_chunks::<2>();
            in_chunks
                .iter()
                .map(|chunk| u64::from(u16::from_le_bytes(*chunk)))
                .collect()
        }
        _ => {
            let (in_chunks, _) = src[..count * 4].as_chunks::<4>();
            in_chunks
                .iter()
                .map(|chunk| u64::from(u32::from_le_bytes(*chunk)))
                .collect()
        }
    };
    Buffer::from_vec(out)
}

/// Fallback per-batch dictionary encoder for chunks whose Parquet pages fell back from
/// dictionary encoding to PLAIN/DELTA while `"ARROW:schema"` requires `Dictionary(K, V)`.
fn encode_array_as_dictionary(
    array: &ArrayRef,
    key_type: &DataType,
    column: u32,
) -> Result<ArrayRef, ArrowError> {
    let len = array.len();
    let nulls = array.nulls().cloned();
    let (codes, values) = match array.data_type() {
        DataType::Utf8 => {
            let a = downcast::<StringArray>(array)?;
            let (codes, uniq) =
                deduplicate_bytes(len, |i| (!a.is_null(i)).then(|| a.value(i).as_bytes()));
            let dict: StringArray = uniq
                .into_iter()
                .map(|b| std::str::from_utf8(b).ok())
                .collect();
            (codes, unchecked::into_ref(dict))
        }
        DataType::LargeUtf8 => {
            let a = downcast::<LargeStringArray>(array)?;
            let (codes, uniq) =
                deduplicate_bytes(len, |i| (!a.is_null(i)).then(|| a.value(i).as_bytes()));
            let dict: LargeStringArray = uniq
                .into_iter()
                .map(|b| std::str::from_utf8(b).ok())
                .collect();
            (codes, unchecked::into_ref(dict))
        }
        DataType::Utf8View => {
            let a = downcast::<StringViewArray>(array)?;
            let (codes, uniq) =
                deduplicate_bytes(len, |i| (!a.is_null(i)).then(|| a.value(i).as_bytes()));
            let dict: StringViewArray = uniq
                .into_iter()
                .map(|b| std::str::from_utf8(b).ok())
                .collect();
            (codes, unchecked::into_ref(dict))
        }
        DataType::Binary => {
            let a = downcast::<BinaryArray>(array)?;
            let (codes, uniq) = deduplicate_bytes(len, |i| (!a.is_null(i)).then(|| a.value(i)));
            let dict: BinaryArray = uniq.into_iter().map(Some).collect();
            (codes, unchecked::into_ref(dict))
        }
        DataType::LargeBinary => {
            let a = downcast::<LargeBinaryArray>(array)?;
            let (codes, uniq) = deduplicate_bytes(len, |i| (!a.is_null(i)).then(|| a.value(i)));
            let dict: LargeBinaryArray = uniq.into_iter().map(Some).collect();
            (codes, unchecked::into_ref(dict))
        }
        DataType::BinaryView => {
            let a = downcast::<BinaryViewArray>(array)?;
            let (codes, uniq) = deduplicate_bytes(len, |i| (!a.is_null(i)).then(|| a.value(i)));
            let dict: BinaryViewArray = uniq.into_iter().map(Some).collect();
            (codes, unchecked::into_ref(dict))
        }
        DataType::FixedSizeBinary(size) => {
            let a = downcast::<FixedSizeBinaryArray>(array)?;
            let (codes, uniq) = deduplicate_bytes(len, |i| (!a.is_null(i)).then(|| a.value(i)));
            let dict = if uniq.is_empty() {
                FixedSizeBinaryArray::try_new(*size, Buffer::from(&[]), None)?
            } else {
                FixedSizeBinaryArray::try_from_iter(uniq.into_iter())?
            };
            debug_assert_eq!(dict.value_length(), *size);
            (codes, unchecked::into_ref(dict))
        }
        DataType::Boolean => encode_boolean_fallback(array)?,
        _ => encode_primitive_fallback(array, column)?,
    };

    let mut raw_u32 = MutableBuffer::from_len_zeroed(codes.len() * 4);
    let (out_chunks, _) = raw_u32.as_slice_mut().as_chunks_mut::<4>();
    for (out, code) in out_chunks.iter_mut().zip(codes) {
        *out = code.to_le_bytes();
    }
    build_dictionary_from_codes(raw_u32, 4, len, nulls, values, key_type, column)
}

fn downcast<A: Array + 'static>(array: &ArrayRef) -> Result<&A, ArrowError> {
    array
        .as_any()
        .downcast_ref::<A>()
        .ok_or_else(|| ArrowError::UnsupportedType {
            field: String::new(),
            reason: format!("unexpected array type {}", array.data_type()),
        })
}

fn deduplicate_bytes<'a>(
    len: usize,
    mut get: impl FnMut(usize) -> Option<&'a [u8]>,
) -> (Vec<u32>, Vec<&'a [u8]>) {
    let mut map: HashMap<&'a [u8], u32> = HashMap::new();
    let mut unique: Vec<&'a [u8]> = Vec::new();
    let mut codes = Vec::with_capacity(len);
    for i in 0..len {
        if let Some(val) = get(i) {
            let next_id = unique.len() as u32;
            let code = *map.entry(val).or_insert_with(|| {
                unique.push(val);
                next_id
            });
            codes.push(code);
        } else {
            codes.push(0);
        }
    }
    (codes, unique)
}

fn encode_boolean_fallback(array: &ArrayRef) -> Result<(Vec<u32>, ArrayRef), ArrowError> {
    let a = downcast::<BooleanArray>(array)?;
    let mut false_code: Option<u32> = None;
    let mut true_code: Option<u32> = None;
    let mut unique: Vec<bool> = Vec::with_capacity(2);
    let mut codes = Vec::with_capacity(a.len());
    for i in 0..a.len() {
        if a.is_null(i) {
            codes.push(0);
        } else if a.value(i) {
            let code = *true_code.get_or_insert_with(|| {
                let id = unique.len() as u32;
                unique.push(true);
                id
            });
            codes.push(code);
        } else {
            let code = *false_code.get_or_insert_with(|| {
                let id = unique.len() as u32;
                unique.push(false);
                id
            });
            codes.push(code);
        }
    }
    let dict = BooleanArray::from(unique);
    Ok((codes, unchecked::into_ref(dict)))
}

fn dedup_primitive<T, K>(
    array: &ArrayRef,
    to_key: impl Fn(T::Native) -> K,
) -> Result<(Vec<u32>, PrimitiveArray<T>), ArrowError>
where
    T: ArrowPrimitiveType,
    K: Eq + std::hash::Hash,
{
    let a = downcast::<PrimitiveArray<T>>(array)?;
    let mut map: HashMap<K, u32> = HashMap::new();
    let mut unique: Vec<T::Native> = Vec::new();
    let mut codes = Vec::with_capacity(a.len());
    for i in 0..a.len() {
        if a.is_null(i) {
            codes.push(0);
        } else {
            let v = a.value(i);
            let key = to_key(v);
            let next_id = unique.len() as u32;
            let code = *map.entry(key).or_insert_with(|| {
                unique.push(v);
                next_id
            });
            codes.push(code);
        }
    }
    Ok((
        codes,
        PrimitiveArray::<T>::new(ScalarBuffer::from(unique), None),
    ))
}

#[expect(
    clippy::too_many_lines,
    reason = "flat exhaustive DataType dispatch table across Arrow primitive, temporal, interval, and decimal types"
)]
fn encode_primitive_fallback(
    array: &ArrayRef,
    column: u32,
) -> Result<(Vec<u32>, ArrayRef), ArrowError> {
    macro_rules! prim_dedup {
        ($ty:ty) => {{
            let (codes, dict) = dedup_primitive::<$ty, _>(array, |v| v)?;
            Ok((codes, unchecked::into_ref(dict)))
        }};
    }

    match array.data_type() {
        DataType::Int8 => prim_dedup!(Int8Type),
        DataType::UInt8 => prim_dedup!(UInt8Type),
        DataType::Int16 => prim_dedup!(Int16Type),
        DataType::UInt16 => prim_dedup!(UInt16Type),
        DataType::Int32 => prim_dedup!(Int32Type),
        DataType::UInt32 => prim_dedup!(UInt32Type),
        DataType::Int64 => prim_dedup!(Int64Type),
        DataType::UInt64 => prim_dedup!(UInt64Type),
        DataType::Float16 => {
            let (codes, dict) = dedup_primitive::<Float16Type, _>(
                array,
                <Float16Type as ArrowPrimitiveType>::Native::to_bits,
            )?;
            Ok((codes, unchecked::into_ref(dict)))
        }
        DataType::Float32 => {
            let (codes, dict) = dedup_primitive::<Float32Type, _>(array, f32::to_bits)?;
            Ok((codes, unchecked::into_ref(dict)))
        }
        DataType::Float64 => {
            let (codes, dict) = dedup_primitive::<Float64Type, _>(array, f64::to_bits)?;
            Ok((codes, unchecked::into_ref(dict)))
        }
        DataType::Date32 => prim_dedup!(Date32Type),
        DataType::Date64 => prim_dedup!(Date64Type),
        DataType::Time32(TimeUnit::Second) => prim_dedup!(Time32SecondType),
        DataType::Time32(TimeUnit::Millisecond) => prim_dedup!(Time32MillisecondType),
        DataType::Time64(TimeUnit::Microsecond) => prim_dedup!(Time64MicrosecondType),
        DataType::Time64(TimeUnit::Nanosecond) => prim_dedup!(Time64NanosecondType),
        DataType::Timestamp(TimeUnit::Second, tz) => {
            let (codes, dict) = dedup_primitive::<TimestampSecondType, _>(array, |v| v)?;
            Ok((
                codes,
                unchecked::into_ref(dict.with_timezone_opt(tz.clone())),
            ))
        }
        DataType::Timestamp(TimeUnit::Millisecond, tz) => {
            let (codes, dict) = dedup_primitive::<TimestampMillisecondType, _>(array, |v| v)?;
            Ok((
                codes,
                unchecked::into_ref(dict.with_timezone_opt(tz.clone())),
            ))
        }
        DataType::Timestamp(TimeUnit::Microsecond, tz) => {
            let (codes, dict) = dedup_primitive::<TimestampMicrosecondType, _>(array, |v| v)?;
            Ok((
                codes,
                unchecked::into_ref(dict.with_timezone_opt(tz.clone())),
            ))
        }
        DataType::Timestamp(TimeUnit::Nanosecond, tz) => {
            let (codes, dict) = dedup_primitive::<TimestampNanosecondType, _>(array, |v| v)?;
            Ok((
                codes,
                unchecked::into_ref(dict.with_timezone_opt(tz.clone())),
            ))
        }
        DataType::Duration(TimeUnit::Second) => prim_dedup!(DurationSecondType),
        DataType::Duration(TimeUnit::Millisecond) => prim_dedup!(DurationMillisecondType),
        DataType::Duration(TimeUnit::Microsecond) => prim_dedup!(DurationMicrosecondType),
        DataType::Duration(TimeUnit::Nanosecond) => prim_dedup!(DurationNanosecondType),
        DataType::Interval(IntervalUnit::YearMonth) => prim_dedup!(IntervalYearMonthType),
        DataType::Interval(IntervalUnit::DayTime) => {
            let (codes, dict) =
                dedup_primitive::<IntervalDayTimeType, _>(array, |v| (v.days, v.milliseconds))?;
            Ok((codes, unchecked::into_ref(dict)))
        }
        DataType::Interval(IntervalUnit::MonthDayNano) => {
            let (codes, dict) = dedup_primitive::<IntervalMonthDayNanoType, _>(array, |v| {
                (v.months, v.days, v.nanoseconds)
            })?;
            Ok((codes, unchecked::into_ref(dict)))
        }
        DataType::Decimal32(p, s) => {
            let (codes, dict) = dedup_primitive::<Decimal32Type, _>(array, |v| v)?;
            Ok((
                codes,
                unchecked::into_ref(dict.with_precision_and_scale(*p, *s)?),
            ))
        }
        DataType::Decimal64(p, s) => {
            let (codes, dict) = dedup_primitive::<Decimal64Type, _>(array, |v| v)?;
            Ok((
                codes,
                unchecked::into_ref(dict.with_precision_and_scale(*p, *s)?),
            ))
        }
        DataType::Decimal128(p, s) => {
            let (codes, dict) = dedup_primitive::<Decimal128Type, _>(array, |v| v)?;
            Ok((
                codes,
                unchecked::into_ref(dict.with_precision_and_scale(*p, *s)?),
            ))
        }
        DataType::Decimal256(p, s) => {
            let (codes, dict) =
                dedup_primitive::<Decimal256Type, _>(array, arrow_buffer::i256::to_le_bytes)?;
            Ok((
                codes,
                unchecked::into_ref(dict.with_precision_and_scale(*p, *s)?),
            ))
        }
        other => Err(ArrowError::UnsupportedType {
            field: format!("column {column}"),
            reason: format!("dictionary fallback not supported for value type {other}"),
        }),
    }
}
