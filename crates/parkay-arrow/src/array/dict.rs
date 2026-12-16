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

use super::leaf::{BatchWindow, DecodedLeaf, LeafBuffers, LeafInput, decode_leaf_batch_with_nulls};
use crate::ArrowError;
use crate::decoder::ChunkDataSource;
use crate::schema::LeafPlan;
use crate::unchecked;

/// Narrow unsigned integer code width emitted by `parkay` in dictionary-codes mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DictCodeWidth {
    U8,
    U16,
    U32,
}

impl DictCodeWidth {
    fn from_byte_size(bytes: u32, column: u32) -> Result<Self, ArrowError> {
        match bytes {
            1 => Ok(Self::U8),
            2 => Ok(Self::U16),
            4 => Ok(Self::U32),
            other => Err(ArrowError::IncompatibleSchema {
                field: format!("column {column}"),
                arrow_type: DataType::UInt32,
                reason: format!("unsupported dictionary code width {other}"),
            }),
        }
    }

    pub(crate) const fn bytes(self) -> u32 {
        match self {
            Self::U8 => 1,
            Self::U16 => 2,
            Self::U32 => 4,
        }
    }
}

/// Validated Arrow dictionary key integer type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DictKeyType {
    Int8,
    Int16,
    Int32,
    Int64,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
}

impl DictKeyType {
    pub(crate) fn try_from_data_type(
        data_type: &DataType,
        column: u32,
    ) -> Result<Self, ArrowError> {
        match data_type {
            DataType::Int8 => Ok(Self::Int8),
            DataType::Int16 => Ok(Self::Int16),
            DataType::Int32 => Ok(Self::Int32),
            DataType::Int64 => Ok(Self::Int64),
            DataType::UInt8 => Ok(Self::UInt8),
            DataType::UInt16 => Ok(Self::UInt16),
            DataType::UInt32 => Ok(Self::UInt32),
            DataType::UInt64 => Ok(Self::UInt64),
            other => Err(ArrowError::IncompatibleSchema {
                field: format!("column {column}"),
                arrow_type: other.clone(),
                reason: "unsupported dictionary key type".to_owned(),
            }),
        }
    }
}

/// Decoded dictionary state cached once per row group for a dictionary-encoded leaf.
#[derive(Debug)]
pub(crate) struct LoadedDictionary {
    pub(crate) values: ArrayRef,
    pub(crate) code_width: DictCodeWidth,
}

/// Decodes a chunk's dictionary page once into an Arrow [`ArrayRef`] and returns it
/// alongside `parkay`'s narrow code width ([`DictCodeWidth`]).
pub(crate) fn load_dictionary<'a, S: ChunkDataSource>(
    reader: &mut ColumnReader,
    chunk: &Chunk,
    bytes: ChunkBytes<'a>,
    source: &'a S,
    codecs: &mut Codecs,
    plan: &LeafPlan,
) -> Result<LoadedDictionary, ArrowError> {
    let layout = chunk.values_layout_for(plan.read_options);
    let mut bufs = LeafBuffers::allocate_dictionary(layout)?;
    bufs.read_dictionary(reader, bytes, source, codecs, plan.column_index)?;

    let code_width = DictCodeWidth::from_byte_size(
        reader.dictionary_code_size().unwrap_or(1),
        plan.column_index,
    )?;
    let value_type = plan.value_type();
    let decoded = bufs.finish(value_type, plan.conversion, false, &[])?;
    Ok(LoadedDictionary {
        values: decoded.array,
        code_width,
    })
}

/// Decodes one batch of narrow dictionary codes from `reader` and wraps them together
/// with `dict.values` into an Arrow `DictionaryArray` matching `key_type`.
pub(crate) fn decode_dictionary_batch<S: ChunkDataSource>(
    input: LeafInput<'_, S>,
    codecs: &mut Codecs,
    parquet_schema: &ParquetSchema,
    plan: &LeafPlan,
    dict: (&LoadedDictionary, DictKeyType),
    window: BatchWindow<'_>,
) -> Result<DecodedLeaf, ArrowError> {
    let (dict, key_type) = dict;
    let code_layout = ValuesLayout::Fixed {
        value_size: dict.code_width.bytes(),
    };
    let mut bufs = LeafBuffers::allocate(
        code_layout,
        input.chunk.is_leaf_nullable(),
        window.initial_sizing(),
        &plan.ancestors,
    )?;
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
        dict.code_width,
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
    key_type: DictKeyType,
    window: BatchWindow<'_>,
    convert_scratch: &mut Option<MutableBuffer>,
) -> Result<DecodedLeaf, ArrowError> {
    // Preserve masked ancestor nulls (for example, a REQUIRED dictionary leaf inside an
    // OPTIONAL Struct) during deduplication so null struct rows do not synthesize phantom
    // `""`/`0` dictionary entries and overflow narrow key types.
    let preserve_nulls = input.chunk.is_leaf_nullable();
    let mut decoded = decode_leaf_batch_with_nulls(
        input,
        codecs,
        parquet_schema,
        plan,
        window,
        convert_scratch,
        preserve_nulls,
    )?;
    decoded.array =
        encode_array_as_dictionary(&decoded.array, key_type, plan.nullable, plan.column_index)?;
    Ok(decoded)
}

fn build_dictionary_from_codes(
    raw_codes: MutableBuffer,
    code_width: DictCodeWidth,
    slot_count: usize,
    nulls: Option<NullBuffer>,
    values: ArrayRef,
    key_type: DictKeyType,
    column: u32,
) -> Result<ArrayRef, ArrowError> {
    let dict_len = values.len();
    match key_type {
        DictKeyType::UInt8 => Ok(wrap_dict_keys::<UInt8Type>(
            cast_codes_1byte(
                raw_codes,
                code_width,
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
        DictKeyType::Int8 => Ok(wrap_dict_keys::<Int8Type>(
            cast_codes_1byte(
                raw_codes,
                code_width,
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
        DictKeyType::UInt16 => Ok(wrap_dict_keys::<UInt16Type>(
            cast_codes_2byte(
                raw_codes,
                code_width,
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
        DictKeyType::Int16 => Ok(wrap_dict_keys::<Int16Type>(
            cast_codes_2byte(
                raw_codes,
                code_width,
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
        DictKeyType::UInt32 => Ok(wrap_dict_keys::<UInt32Type>(
            cast_codes_u32(raw_codes, code_width, slot_count),
            slot_count,
            nulls,
            values,
        )),
        DictKeyType::Int32 => Ok(wrap_dict_keys::<Int32Type>(
            cast_codes_i32(raw_codes, code_width, slot_count, dict_len, column)?,
            slot_count,
            nulls,
            values,
        )),
        DictKeyType::UInt64 => Ok(wrap_dict_keys::<UInt64Type>(
            cast_codes_u64(&raw_codes, code_width, slot_count),
            slot_count,
            nulls,
            values,
        )),
        DictKeyType::Int64 => Ok(wrap_dict_keys::<Int64Type>(
            cast_codes_u64(&raw_codes, code_width, slot_count),
            slot_count,
            nulls,
            values,
        )),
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
    code_width: DictCodeWidth,
    count: usize,
    dict_len: usize,
    max_entries: usize,
    key_type: DataType,
    column: u32,
) -> Result<Buffer, ArrowError> {
    check_key_range(dict_len, max_entries, key_type, column)?;
    let out: Vec<u8> = match code_width {
        DictCodeWidth::U8 => return Ok(Buffer::from(raw)),
        DictCodeWidth::U16 => {
            let (in_chunks, _) = raw.as_slice()[..count * 2].as_chunks::<2>();
            in_chunks
                .iter()
                .map(|chunk| u16::from_le_bytes(*chunk) as u8)
                .collect()
        }
        DictCodeWidth::U32 => {
            let (in_chunks, _) = raw.as_slice()[..count * 4].as_chunks::<4>();
            in_chunks
                .iter()
                .map(|chunk| u32::from_le_bytes(*chunk) as u8)
                .collect()
        }
    };
    Ok(Buffer::from_vec(out))
}

fn cast_codes_2byte(
    raw: MutableBuffer,
    code_width: DictCodeWidth,
    count: usize,
    dict_len: usize,
    max_entries: usize,
    key_type: DataType,
    column: u32,
) -> Result<Buffer, ArrowError> {
    check_key_range(dict_len, max_entries, key_type, column)?;
    let out: Vec<u16> = match code_width {
        DictCodeWidth::U16 => return Ok(Buffer::from(raw)),
        DictCodeWidth::U8 => raw.as_slice()[..count]
            .iter()
            .map(|&byte| u16::from(byte))
            .collect(),
        DictCodeWidth::U32 => {
            let (in_chunks, _) = raw.as_slice()[..count * 4].as_chunks::<4>();
            in_chunks
                .iter()
                .map(|chunk| u32::from_le_bytes(*chunk) as u16)
                .collect()
        }
    };
    Ok(Buffer::from_vec(out))
}

fn cast_codes_u32(raw: MutableBuffer, code_width: DictCodeWidth, count: usize) -> Buffer {
    let out: Vec<u32> = match code_width {
        DictCodeWidth::U32 => return Buffer::from(raw),
        DictCodeWidth::U8 => raw.as_slice()[..count]
            .iter()
            .map(|&byte| u32::from(byte))
            .collect(),
        DictCodeWidth::U16 => {
            let (in_chunks, _) = raw.as_slice()[..count * 2].as_chunks::<2>();
            in_chunks
                .iter()
                .map(|chunk| u32::from(u16::from_le_bytes(*chunk)))
                .collect()
        }
    };
    Buffer::from_vec(out)
}

fn cast_codes_i32(
    raw: MutableBuffer,
    code_width: DictCodeWidth,
    count: usize,
    dict_len: usize,
    column: u32,
) -> Result<Buffer, ArrowError> {
    check_key_range(dict_len, i32::MAX as usize, DataType::Int32, column)?;
    Ok(cast_codes_u32(raw, code_width, count))
}

fn cast_codes_u64(raw: &MutableBuffer, code_width: DictCodeWidth, count: usize) -> Buffer {
    let src = raw.as_slice();
    let out: Vec<u64> = match code_width {
        DictCodeWidth::U8 => src[..count].iter().map(|&byte| u64::from(byte)).collect(),
        DictCodeWidth::U16 => {
            let (in_chunks, _) = src[..count * 2].as_chunks::<2>();
            in_chunks
                .iter()
                .map(|chunk| u64::from(u16::from_le_bytes(*chunk)))
                .collect()
        }
        DictCodeWidth::U32 => {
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
    key_type: DictKeyType,
    arrow_nullable: bool,
    column: u32,
) -> Result<ArrayRef, ArrowError> {
    let len = array.len();
    let (codes, values) = match array.data_type() {
        DataType::Utf8 => {
            let a = downcast::<StringArray>(array)?;
            encode_utf8_fallback::<StringArray>(len, |i| {
                (!a.is_null(i)).then(|| a.value(i).as_bytes())
            })
        }
        DataType::LargeUtf8 => {
            let a = downcast::<LargeStringArray>(array)?;
            encode_utf8_fallback::<LargeStringArray>(len, |i| {
                (!a.is_null(i)).then(|| a.value(i).as_bytes())
            })
        }
        DataType::Utf8View => {
            let a = downcast::<StringViewArray>(array)?;
            encode_utf8_fallback::<StringViewArray>(len, |i| {
                (!a.is_null(i)).then(|| a.value(i).as_bytes())
            })
        }
        DataType::Binary => {
            let a = downcast::<BinaryArray>(array)?;
            encode_binary_fallback::<BinaryArray>(len, |i| (!a.is_null(i)).then(|| a.value(i)))
        }
        DataType::LargeBinary => {
            let a = downcast::<LargeBinaryArray>(array)?;
            encode_binary_fallback::<LargeBinaryArray>(len, |i| (!a.is_null(i)).then(|| a.value(i)))
        }
        DataType::BinaryView => {
            let a = downcast::<BinaryViewArray>(array)?;
            encode_binary_fallback::<BinaryViewArray>(len, |i| (!a.is_null(i)).then(|| a.value(i)))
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

    // Match `decode_dictionary_batch`: drop `nulls` for non-nullable Arrow leaves when the
    // dictionary is non-empty (so masked zero keys are in-bounds), but keep `nulls` when
    // the dictionary is empty (an all-null batch) so key `0` is never treated as valid.
    let keep_nulls = arrow_nullable || values.is_empty();
    let nulls = keep_nulls.then(|| array.nulls().cloned()).flatten();

    let raw_u32 = MutableBuffer::from(codes);
    build_dictionary_from_codes(
        raw_u32,
        DictCodeWidth::U32,
        len,
        nulls,
        values,
        key_type,
        column,
    )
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

fn encode_utf8_fallback<'a, D>(
    len: usize,
    get: impl FnMut(usize) -> Option<&'a [u8]>,
) -> (Vec<u32>, ArrayRef)
where
    D: Array + FromIterator<Option<&'a str>> + 'static,
{
    let (codes, uniq) = deduplicate_bytes(len, get);
    let dict: D = uniq
        .into_iter()
        .map(|b| std::str::from_utf8(b).ok())
        .collect();
    (codes, unchecked::into_ref(dict))
}

fn encode_binary_fallback<'a, D>(
    len: usize,
    get: impl FnMut(usize) -> Option<&'a [u8]>,
) -> (Vec<u32>, ArrayRef)
where
    D: Array + FromIterator<Option<&'a [u8]>> + 'static,
{
    let (codes, uniq) = deduplicate_bytes(len, get);
    let dict: D = uniq.into_iter().map(Some).collect();
    (codes, unchecked::into_ref(dict))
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

fn encode_primitive_fallback(
    array: &ArrayRef,
    column: u32,
) -> Result<(Vec<u32>, ArrayRef), ArrowError> {
    macro_rules! prim_dedup {
        ($ty:ty) => {
            prim_dedup!($ty, |v| v)
        };
        ($ty:ty, $key:expr) => {{
            let (codes, dict) = dedup_primitive::<$ty, _>(array, $key)?;
            Ok((codes, unchecked::into_ref(dict)))
        }};
        (ts $ty:ty, $tz:expr) => {{
            let (codes, dict) = dedup_primitive::<$ty, _>(array, |v| v)?;
            Ok((
                codes,
                unchecked::into_ref(dict.with_timezone_opt($tz.clone())),
            ))
        }};
        (dec $ty:ty, $p:expr, $s:expr) => {
            prim_dedup!(dec $ty, |v| v, $p, $s)
        };
        (dec $ty:ty, $key:expr, $p:expr, $s:expr) => {{
            let (codes, dict) = dedup_primitive::<$ty, _>(array, $key)?;
            Ok((
                codes,
                unchecked::into_ref(dict.with_precision_and_scale(*$p, *$s)?),
            ))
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
        DataType::Float16 => prim_dedup!(
            Float16Type,
            <Float16Type as ArrowPrimitiveType>::Native::to_bits
        ),
        DataType::Float32 => prim_dedup!(Float32Type, f32::to_bits),
        DataType::Float64 => prim_dedup!(Float64Type, f64::to_bits),
        DataType::Date32 => prim_dedup!(Date32Type),
        DataType::Date64 => prim_dedup!(Date64Type),
        DataType::Time32(TimeUnit::Second) => prim_dedup!(Time32SecondType),
        DataType::Time32(TimeUnit::Millisecond) => prim_dedup!(Time32MillisecondType),
        DataType::Time64(TimeUnit::Microsecond) => prim_dedup!(Time64MicrosecondType),
        DataType::Time64(TimeUnit::Nanosecond) => prim_dedup!(Time64NanosecondType),
        DataType::Timestamp(TimeUnit::Second, tz) => prim_dedup!(ts TimestampSecondType, tz),
        DataType::Timestamp(TimeUnit::Millisecond, tz) => {
            prim_dedup!(ts TimestampMillisecondType, tz)
        }
        DataType::Timestamp(TimeUnit::Microsecond, tz) => {
            prim_dedup!(ts TimestampMicrosecondType, tz)
        }
        DataType::Timestamp(TimeUnit::Nanosecond, tz) => {
            prim_dedup!(ts TimestampNanosecondType, tz)
        }
        DataType::Duration(TimeUnit::Second) => prim_dedup!(DurationSecondType),
        DataType::Duration(TimeUnit::Millisecond) => prim_dedup!(DurationMillisecondType),
        DataType::Duration(TimeUnit::Microsecond) => prim_dedup!(DurationMicrosecondType),
        DataType::Duration(TimeUnit::Nanosecond) => prim_dedup!(DurationNanosecondType),
        DataType::Interval(IntervalUnit::YearMonth) => prim_dedup!(IntervalYearMonthType),
        DataType::Interval(IntervalUnit::DayTime) => {
            prim_dedup!(IntervalDayTimeType, |v| (v.days, v.milliseconds))
        }
        DataType::Interval(IntervalUnit::MonthDayNano) => {
            prim_dedup!(IntervalMonthDayNanoType, |v| (
                v.months,
                v.days,
                v.nanoseconds
            ))
        }
        DataType::Decimal32(p, s) => prim_dedup!(dec Decimal32Type, p, s),
        DataType::Decimal64(p, s) => prim_dedup!(dec Decimal64Type, p, s),
        DataType::Decimal128(p, s) => prim_dedup!(dec Decimal128Type, p, s),
        DataType::Decimal256(p, s) => {
            prim_dedup!(dec Decimal256Type, arrow_buffer::i256::to_le_bytes, p, s)
        }
        other => Err(ArrowError::UnsupportedType {
            field: format!("column {column}"),
            reason: format!("dictionary fallback not supported for value type {other}"),
        }),
    }
}
