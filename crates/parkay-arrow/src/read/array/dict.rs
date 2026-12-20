//! Dictionary-preserved Arrow decoding: decodes the Parquet dictionary once per row
//! group via [`ColumnReader::read_dictionary`], reads narrow integer codes per batch, and
//! wraps them into Arrow [`DictionaryArray`](arrow_array::DictionaryArray) with zero-copy
//! key handoff when widths match.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::types::{
    ArrowDictionaryKeyType, Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type,
    UInt32Type, UInt64Type,
};
use arrow_array::{
    Array, ArrayRef, BinaryArray, BinaryViewArray, BooleanArray, FixedSizeBinaryArray,
    LargeBinaryArray, LargeStringArray, PrimitiveArray, StringArray, StringViewArray, make_array,
};
use arrow_buffer::{Buffer, MutableBuffer, NullBuffer, ScalarBuffer};
use arrow_data::ArrayDataBuilder;
use arrow_schema::{DataType, IntervalUnit, TimeUnit};
use parkay::read::column::{
    Chunk, ChunkBytes, Codecs, ColumnReader, DictionaryCodeWidth, ValuesLayout,
};
use parkay::schema::Schema as ParquetSchema;

use super::leaf::{BatchWindow, DecodedLeaf, LeafBuffers, LeafInput, decode_leaf_batch_with_nulls};
use crate::ArrowError;
use crate::read::decoder::ChunkDataSource;
use crate::read::schema::LeafPlan;
use crate::read::unchecked;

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

    /// Minimum `parkay` dictionary code width enabling zero-copy key handoff for this
    /// Arrow key type (`U16` for 16-bit keys, `U32` for 32-bit keys, `U8` otherwise).
    pub(crate) const fn min_code_width(self) -> DictionaryCodeWidth {
        match self {
            Self::Int8 | Self::UInt8 | Self::Int64 | Self::UInt64 => DictionaryCodeWidth::U8,
            Self::Int16 | Self::UInt16 => DictionaryCodeWidth::U16,
            Self::Int32 | Self::UInt32 => DictionaryCodeWidth::U32,
        }
    }
}

/// Decoded dictionary state cached once per row group for a dictionary-encoded leaf.
#[derive(Debug)]
pub(crate) struct LoadedDictionary {
    pub(crate) values: ArrayRef,
    pub(crate) code_width: DictionaryCodeWidth,
}

/// Decodes a chunk's dictionary page once into an Arrow [`ArrayRef`] and returns it
/// alongside `parkay`'s narrow code width ([`DictionaryCodeWidth`]).
pub(crate) fn load_dictionary<'a, S: ChunkDataSource>(
    reader: &mut ColumnReader,
    chunk: &Chunk,
    bytes: ChunkBytes<'a>,
    source: &'a S,
    codecs: &mut Codecs,
    plan: &LeafPlan,
) -> Result<LoadedDictionary, ArrowError> {
    let layout = chunk.values_layout(plan.read_options);
    let mut bufs = LeafBuffers::allocate_dictionary(layout)?;
    bufs.read_dictionary(reader, bytes, source, codecs, plan.column_index)?;

    let code_width = reader
        .dictionary_code_width()
        .unwrap_or(DictionaryCodeWidth::U8);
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
#[cold]
#[inline(never)]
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
    code_width: DictionaryCodeWidth,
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
    code_width: DictionaryCodeWidth,
    count: usize,
    dict_len: usize,
    max_entries: usize,
    key_type: DataType,
    column: u32,
) -> Result<Buffer, ArrowError> {
    check_key_range(dict_len, max_entries, key_type, column)?;
    let out = match code_width {
        DictionaryCodeWidth::U8 => return Ok(Buffer::from(raw)),
        DictionaryCodeWidth::U16 => {
            let (in_chunks, _) = raw.as_slice()[..count * 2].as_chunks::<2>();
            MutableBuffer::from_iter(
                in_chunks
                    .iter()
                    .map(|chunk| u16::from_le_bytes(*chunk) as u8),
            )
        }
        DictionaryCodeWidth::U32 => {
            let (in_chunks, _) = raw.as_slice()[..count * 4].as_chunks::<4>();
            MutableBuffer::from_iter(
                in_chunks
                    .iter()
                    .map(|chunk| u32::from_le_bytes(*chunk) as u8),
            )
        }
    };
    Ok(Buffer::from(out))
}

fn cast_codes_2byte(
    raw: MutableBuffer,
    code_width: DictionaryCodeWidth,
    count: usize,
    dict_len: usize,
    max_entries: usize,
    key_type: DataType,
    column: u32,
) -> Result<Buffer, ArrowError> {
    check_key_range(dict_len, max_entries, key_type, column)?;
    let out = match code_width {
        DictionaryCodeWidth::U16 => return Ok(Buffer::from(raw)),
        DictionaryCodeWidth::U8 => {
            MutableBuffer::from_iter(raw.as_slice()[..count].iter().map(|&byte| u16::from(byte)))
        }
        DictionaryCodeWidth::U32 => {
            let (in_chunks, _) = raw.as_slice()[..count * 4].as_chunks::<4>();
            MutableBuffer::from_iter(
                in_chunks
                    .iter()
                    .map(|chunk| u32::from_le_bytes(*chunk) as u16),
            )
        }
    };
    Ok(Buffer::from(out))
}

fn cast_codes_u32(raw: MutableBuffer, code_width: DictionaryCodeWidth, count: usize) -> Buffer {
    let out = match code_width {
        DictionaryCodeWidth::U32 => return Buffer::from(raw),
        DictionaryCodeWidth::U8 => {
            MutableBuffer::from_iter(raw.as_slice()[..count].iter().map(|&byte| u32::from(byte)))
        }
        DictionaryCodeWidth::U16 => {
            let (in_chunks, _) = raw.as_slice()[..count * 2].as_chunks::<2>();
            MutableBuffer::from_iter(
                in_chunks
                    .iter()
                    .map(|chunk| u32::from(u16::from_le_bytes(*chunk))),
            )
        }
    };
    Buffer::from(out)
}

fn cast_codes_i32(
    raw: MutableBuffer,
    code_width: DictionaryCodeWidth,
    count: usize,
    dict_len: usize,
    column: u32,
) -> Result<Buffer, ArrowError> {
    check_key_range(dict_len, i32::MAX as usize, DataType::Int32, column)?;
    Ok(cast_codes_u32(raw, code_width, count))
}

fn cast_codes_u64(raw: &MutableBuffer, code_width: DictionaryCodeWidth, count: usize) -> Buffer {
    let src = raw.as_slice();
    let out = match code_width {
        DictionaryCodeWidth::U8 => {
            MutableBuffer::from_iter(src[..count].iter().map(|&byte| u64::from(byte)))
        }
        DictionaryCodeWidth::U16 => {
            let (in_chunks, _) = src[..count * 2].as_chunks::<2>();
            MutableBuffer::from_iter(
                in_chunks
                    .iter()
                    .map(|chunk| u64::from(u16::from_le_bytes(*chunk))),
            )
        }
        DictionaryCodeWidth::U32 => {
            let (in_chunks, _) = src[..count * 4].as_chunks::<4>();
            MutableBuffer::from_iter(
                in_chunks
                    .iter()
                    .map(|chunk| u64::from(u32::from_le_bytes(*chunk))),
            )
        }
    };
    Buffer::from(out)
}

/// Fallback per-batch dictionary encoder for chunks whose Parquet pages fell back from
/// dictionary encoding to PLAIN/DELTA while `"ARROW:schema"` requires `Dictionary(K, V)`.
#[cold]
#[inline(never)]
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
            encode_utf8_fallback::<StringArray>(len, |i| (!a.is_null(i)).then(|| a.value(i)))
        }
        DataType::LargeUtf8 => {
            let a = downcast::<LargeStringArray>(array)?;
            encode_utf8_fallback::<LargeStringArray>(len, |i| (!a.is_null(i)).then(|| a.value(i)))
        }
        DataType::Utf8View => {
            let a = downcast::<StringViewArray>(array)?;
            encode_utf8_fallback::<StringViewArray>(len, |i| (!a.is_null(i)).then(|| a.value(i)))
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
            let mut get = |i| (!a.is_null(i)).then(|| a.value(i));
            let (codes, uniq) = deduplicate_bytes(len, &mut get);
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

    let raw_u32 = MutableBuffer::from_iter(codes);
    build_dictionary_from_codes(
        raw_u32,
        DictionaryCodeWidth::U32,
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

fn deduplicate_str<'a>(
    len: usize,
    get: &mut dyn FnMut(usize) -> Option<&'a str>,
) -> (Vec<u32>, Vec<&'a str>) {
    let cap = len.min(256);
    let mut map: HashMap<&'a str, u32> = HashMap::with_capacity(cap);
    let mut unique: Vec<&'a str> = Vec::with_capacity(cap);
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

fn deduplicate_bytes<'a>(
    len: usize,
    get: &mut dyn FnMut(usize) -> Option<&'a [u8]>,
) -> (Vec<u32>, Vec<&'a [u8]>) {
    let cap = len.min(256);
    let mut map: HashMap<&'a [u8], u32> = HashMap::with_capacity(cap);
    let mut unique: Vec<&'a [u8]> = Vec::with_capacity(cap);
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
    mut get: impl FnMut(usize) -> Option<&'a str>,
) -> (Vec<u32>, ArrayRef)
where
    D: Array + FromIterator<Option<&'a str>> + 'static,
{
    let (codes, uniq) = deduplicate_str(len, &mut get);
    let dict: D = uniq.into_iter().map(Some).collect();
    (codes, unchecked::into_ref(dict))
}

fn encode_binary_fallback<'a, D>(
    len: usize,
    mut get: impl FnMut(usize) -> Option<&'a [u8]>,
) -> (Vec<u32>, ArrayRef)
where
    D: Array + FromIterator<Option<&'a [u8]>> + 'static,
{
    let (codes, uniq) = deduplicate_bytes(len, &mut get);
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

fn dedup_fixed_width<const W: usize>(
    raw_bytes: &[u8],
    nulls: Option<&NullBuffer>,
    len: usize,
) -> (Vec<u32>, Buffer, usize) {
    let (chunks, _) = raw_bytes.as_chunks::<W>();
    debug_assert_eq!(chunks.len(), len);
    let cap = len.min(256);
    let mut map: HashMap<[u8; W], u32> = HashMap::with_capacity(cap);
    let mut unique = MutableBuffer::with_capacity(cap * W);
    let mut unique_count = 0_usize;
    let mut codes = Vec::with_capacity(len);
    if let Some(nulls) = nulls {
        for (i, &val) in chunks.iter().enumerate() {
            if nulls.is_null(i) {
                codes.push(0);
            } else {
                let next_id = unique_count as u32;
                let code = *map.entry(val).or_insert_with(|| {
                    unique.extend_from_slice(&val);
                    unique_count += 1;
                    next_id
                });
                codes.push(code);
            }
        }
    } else {
        for &val in chunks {
            let next_id = unique_count as u32;
            let code = *map.entry(val).or_insert_with(|| {
                unique.extend_from_slice(&val);
                unique_count += 1;
                next_id
            });
            codes.push(code);
        }
    }
    (codes, Buffer::from(unique), unique_count)
}

/// Deduplicates any fixed-width Arrow primitive array by raw byte width (`1..=32`) and
/// wraps the unique bytes directly into the target `DataType`, avoiding 26 monomorphized
/// `HashMap` instantiations on this cold fallback path.
#[cold]
#[inline(never)]
fn encode_primitive_fallback(
    array: &ArrayRef,
    column: u32,
) -> Result<(Vec<u32>, ArrayRef), ArrowError> {
    let width = match array.data_type() {
        DataType::Int8 | DataType::UInt8 => 1_usize,
        DataType::Int16 | DataType::UInt16 | DataType::Float16 => 2,
        DataType::Int32
        | DataType::UInt32
        | DataType::Float32
        | DataType::Date32
        | DataType::Time32(TimeUnit::Second | TimeUnit::Millisecond)
        | DataType::Interval(IntervalUnit::YearMonth)
        | DataType::Decimal32(_, _) => 4,
        DataType::Int64
        | DataType::UInt64
        | DataType::Float64
        | DataType::Date64
        | DataType::Time64(TimeUnit::Microsecond | TimeUnit::Nanosecond)
        | DataType::Timestamp(
            TimeUnit::Second | TimeUnit::Millisecond | TimeUnit::Microsecond | TimeUnit::Nanosecond,
            _,
        )
        | DataType::Duration(
            TimeUnit::Second | TimeUnit::Millisecond | TimeUnit::Microsecond | TimeUnit::Nanosecond,
        )
        | DataType::Interval(IntervalUnit::DayTime)
        | DataType::Decimal64(_, _) => 8,
        DataType::Interval(IntervalUnit::MonthDayNano) | DataType::Decimal128(_, _) => 16,
        DataType::Decimal256(_, _) => 32,
        other => {
            return Err(ArrowError::UnsupportedType {
                field: format!("column {column}"),
                reason: format!("dictionary fallback not supported for value type {other}"),
            });
        }
    };

    let data = array.to_data();
    let len = data.len();
    let byte_start = data.offset() * width;
    let byte_end = byte_start + len * width;
    let Some(raw_bytes) = data
        .buffers()
        .first()
        .and_then(|buf| buf.as_slice().get(byte_start..byte_end))
    else {
        return Err(ArrowError::UnsupportedType {
            field: format!("column {column}"),
            reason: format!("unexpected buffer layout for {}", array.data_type()),
        });
    };
    let nulls = array.nulls().filter(|n| n.null_count() > 0);
    let (codes, unique_buf, unique_count) = match width {
        1 => dedup_fixed_width::<1>(raw_bytes, nulls, len),
        2 => dedup_fixed_width::<2>(raw_bytes, nulls, len),
        4 => dedup_fixed_width::<4>(raw_bytes, nulls, len),
        8 => dedup_fixed_width::<8>(raw_bytes, nulls, len),
        16 => dedup_fixed_width::<16>(raw_bytes, nulls, len),
        32 => dedup_fixed_width::<32>(raw_bytes, nulls, len),
        _ => {
            debug_assert!(false, "unexpected primitive byte width {width}");
            return Err(ArrowError::UnsupportedType {
                field: format!("column {column}"),
                reason: format!("unsupported primitive byte width {width}"),
            });
        }
    };
    let dict_data = ArrayDataBuilder::new(array.data_type().clone())
        .len(unique_count)
        .add_buffer(unique_buf)
        .build()?;
    Ok((codes, make_array(dict_data)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn min_code_width_matches_zero_copy_key_types() {
        assert_eq!(DictKeyType::Int8.min_code_width(), DictionaryCodeWidth::U8);
        assert_eq!(DictKeyType::UInt8.min_code_width(), DictionaryCodeWidth::U8);
        assert_eq!(
            DictKeyType::Int16.min_code_width(),
            DictionaryCodeWidth::U16
        );
        assert_eq!(
            DictKeyType::UInt16.min_code_width(),
            DictionaryCodeWidth::U16
        );
        assert_eq!(
            DictKeyType::Int32.min_code_width(),
            DictionaryCodeWidth::U32
        );
        assert_eq!(
            DictKeyType::UInt32.min_code_width(),
            DictionaryCodeWidth::U32
        );
        assert_eq!(DictKeyType::Int64.min_code_width(), DictionaryCodeWidth::U8);
        assert_eq!(
            DictKeyType::UInt64.min_code_width(),
            DictionaryCodeWidth::U8
        );
    }

    #[test]
    fn cast_codes_is_zero_copy_when_widths_match_and_keeps_signed_bounds() {
        // U32 -> Int32 / UInt32: zero-copy pointer identity.
        let raw_signed32 = MutableBuffer::from_iter([0_u32, 1, 2, 3]);
        let ptr_signed32 = raw_signed32.as_ptr();
        let signed32_buf = cast_codes_i32(raw_signed32, DictionaryCodeWidth::U32, 4, 4, 0).unwrap();
        assert_eq!(signed32_buf.as_ptr(), ptr_signed32);

        let raw_unsigned32 = MutableBuffer::from_iter([0_u32, 1, 2, 3]);
        let ptr_unsigned32 = raw_unsigned32.as_ptr();
        let unsigned32_buf = cast_codes_u32(raw_unsigned32, DictionaryCodeWidth::U32, 4);
        assert_eq!(unsigned32_buf.as_ptr(), ptr_unsigned32);

        // U16 -> Int16 / UInt16: zero-copy pointer identity.
        let raw_signed16 = MutableBuffer::from_iter([0_u16, 1, 2, 3]);
        let ptr_signed16 = raw_signed16.as_ptr();
        let signed16_buf = cast_codes_2byte(
            raw_signed16,
            DictionaryCodeWidth::U16,
            4,
            4,
            i16::MAX as usize + 1,
            DataType::Int16,
            0,
        )
        .unwrap();
        assert_eq!(signed16_buf.as_ptr(), ptr_signed16);

        // Signed overflow bounds still enforced on Int8 and Int16.
        let raw_over_i8 = MutableBuffer::from_iter([0_u8; 4]);
        cast_codes_1byte(
            raw_over_i8,
            DictionaryCodeWidth::U8,
            4,
            129,
            i8::MAX as usize + 1,
            DataType::Int8,
            0,
        )
        .unwrap_err();
        let raw_over_i16 = MutableBuffer::from_iter([0_u16; 4]);
        cast_codes_2byte(
            raw_over_i16,
            DictionaryCodeWidth::U16,
            4,
            32_769,
            i16::MAX as usize + 1,
            DataType::Int16,
            0,
        )
        .unwrap_err();
    }
}
