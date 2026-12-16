//! Zero-copy Parquet Variant binary value decoder.

use super::metadata::{VariantMetadata, read_uint};
use crate::errors::VariantError;

/// Maximum Variant object/array nesting depth enforced during recursive validation,
/// comparison, and re-encoding.
pub const VARIANT_DEPTH_MAX: u16 = 128;

/// Maximum scale for `Decimal4` (9 decimal digits).
pub const DECIMAL4_MAX_SCALE: u8 = 9;
/// Maximum scale for `Decimal8` (18 decimal digits).
pub const DECIMAL8_MAX_SCALE: u8 = 18;
/// Maximum scale for `Decimal16` (38 decimal digits).
pub const DECIMAL16_MAX_SCALE: u8 = 38;
/// Maximum absolute unscaled value for `Decimal4` (`10^9 - 1`, 9 decimal digits).
pub(super) const DECIMAL4_MAX_UNSCALED: u32 = 999_999_999;
/// Maximum absolute unscaled value for `Decimal8` (`10^18 - 1`, 18 decimal digits).
pub(super) const DECIMAL8_MAX_UNSCALED: u64 = 999_999_999_999_999_999;
/// Maximum absolute unscaled value for `Decimal16` (`10^38 - 1`, 38 decimal digits).
pub(super) const DECIMAL16_MAX_UNSCALED: u128 = 99_999_999_999_999_999_999_999_999_999_999_999_999;

const _: () = assert!(DECIMAL4_MAX_UNSCALED == 10_u32.pow(DECIMAL4_MAX_SCALE as u32) - 1);
const _: () = assert!(DECIMAL8_MAX_UNSCALED == 10_u64.pow(DECIMAL8_MAX_SCALE as u32) - 1);
const _: () = assert!(DECIMAL16_MAX_UNSCALED == 10_u128.pow(DECIMAL16_MAX_SCALE as u32) - 1);
/// Exclusive upper bound for Variant `TIME` (microseconds in a 24-hour day).
pub(super) const TIME_NTZ_MAX_MICROS: i64 = 86_400_000_000;

/// Basic type tag in bits `0..=1` of a Variant value header byte.
pub(super) const BASIC_PRIMITIVE: u8 = 0;
pub(super) const BASIC_SHORT_STRING: u8 = 1;
pub(super) const BASIC_OBJECT: u8 = 2;
pub(super) const BASIC_ARRAY: u8 = 3;

/// Primitive type IDs in bits `2..=7` when `basic_type == BASIC_PRIMITIVE`.
pub(super) const PRIM_NULL: u8 = 0;
pub(super) const PRIM_BOOLEAN_TRUE: u8 = 1;
pub(super) const PRIM_BOOLEAN_FALSE: u8 = 2;
pub(super) const PRIM_INT8: u8 = 3;
pub(super) const PRIM_INT16: u8 = 4;
pub(super) const PRIM_INT32: u8 = 5;
pub(super) const PRIM_INT64: u8 = 6;
pub(super) const PRIM_DOUBLE: u8 = 7;
pub(super) const PRIM_DECIMAL4: u8 = 8;
pub(super) const PRIM_DECIMAL8: u8 = 9;
pub(super) const PRIM_DECIMAL16: u8 = 10;
pub(super) const PRIM_DATE: u8 = 11;
pub(super) const PRIM_TIMESTAMP: u8 = 12;
pub(super) const PRIM_TIMESTAMP_NTZ: u8 = 13;
pub(super) const PRIM_FLOAT: u8 = 14;
pub(super) const PRIM_BINARY: u8 = 15;
pub(super) const PRIM_STRING: u8 = 16;
pub(super) const PRIM_TIME_NTZ: u8 = 17;
pub(super) const PRIM_TIMESTAMP_NANOS: u8 = 18;
pub(super) const PRIM_TIMESTAMP_NTZ_NANOS: u8 = 19;
pub(super) const PRIM_UUID: u8 = 20;

/// A decoded Parquet Variant pairing its metadata dictionary and value slice.
#[derive(Debug, Clone, Copy)]
pub struct Variant<'a> {
    metadata: VariantMetadata<'a>,
    value_bytes: &'a [u8],
}

impl<'a> Variant<'a> {
    /// Parses a Variant from separate `metadata` and `value` byte slices, validating the
    /// metadata header/dictionary and the top-level value header.
    ///
    /// # Errors
    ///
    /// Returns [`VariantError`] if `metadata` or the top-level `value` header is invalid.
    pub fn try_new(metadata: &'a [u8], value: &'a [u8]) -> Result<Self, VariantError> {
        let metadata = VariantMetadata::parse(metadata)?;
        Self::from_metadata(metadata, value)
    }

    /// Parses a Variant from a validated [`VariantMetadata`] and a `value` byte slice,
    /// rejecting trailing bytes.
    ///
    /// # Errors
    ///
    /// Returns [`VariantError`] if the top-level value header is invalid, truncated, or
    /// followed by trailing bytes.
    pub fn from_metadata(
        metadata: VariantMetadata<'a>,
        value: &'a [u8],
    ) -> Result<Self, VariantError> {
        let (_decoded, consumed) = decode_value(metadata, value)?;
        if consumed != value.len() {
            return Err(VariantError::TrailingBytes);
        }
        Ok(Self {
            metadata,
            value_bytes: value,
        })
    }

    /// Parses a Variant from a concatenated `metadata || value` buffer (such as official
    /// `.variant.bin` test fixtures).
    ///
    /// # Errors
    ///
    /// Returns [`VariantError`] if either the metadata prefix or value suffix is invalid.
    pub fn parse_concatenated(bytes: &'a [u8]) -> Result<Self, VariantError> {
        let (metadata, consumed) = VariantMetadata::parse_prefix(bytes)?;
        Self::from_metadata(metadata, &bytes[consumed..])
    }

    /// Returns the Variant's metadata dictionary.
    #[must_use]
    pub const fn metadata(&self) -> VariantMetadata<'a> {
        self.metadata
    }

    /// Returns the raw Variant value bytes.
    #[must_use]
    pub const fn value_bytes(&self) -> &'a [u8] {
        self.value_bytes
    }

    /// Decodes the top-level [`VariantValue`] (zero-copy).
    ///
    /// # Errors
    ///
    /// Returns [`VariantError`] if the value bytes are malformed or truncated.
    pub fn decode(&self) -> Result<VariantValue<'a>, VariantError> {
        decode_value(self.metadata, self.value_bytes).map(|(v, _)| v)
    }

    /// Recursively validates this Variant and all nested objects/arrays up to
    /// [`VARIANT_DEPTH_MAX`].
    ///
    /// # Errors
    ///
    /// Returns [`VariantError`] if any nested element is invalid or exceeds
    /// [`VARIANT_DEPTH_MAX`].
    pub fn validate(&self) -> Result<(), VariantError> {
        self.validate_bounded(VARIANT_DEPTH_MAX)
    }

    /// Recursively validates this Variant and all nested objects/arrays up to `max_depth`.
    ///
    /// # Errors
    ///
    /// Returns [`VariantError`] if any nested element is invalid or exceeds `max_depth`.
    pub fn validate_bounded(&self, max_depth: u16) -> Result<(), VariantError> {
        validate_and_decode(self.metadata, self.value_bytes, max_depth).map(|_| ())
    }

    /// Compares two Variants for semantic equality independent of metadata dictionary
    /// ordering, object key IDs, or short-vs-long string encoding.
    ///
    /// # Errors
    ///
    /// Returns [`VariantError`] if either Variant contains malformed nested values or
    /// exceeds [`VARIANT_DEPTH_MAX`].
    pub fn semantic_eq(&self, other: &Variant<'_>) -> Result<bool, VariantError> {
        // Validate both trees in O(bytes) before recursing so aliased/overlapping object
        // offsets cannot trigger exponential traversal and unsorted/duplicate keys are
        // rejected instead of misclassified as equal/unequal.
        let a = validate_and_decode(self.metadata, self.value_bytes, VARIANT_DEPTH_MAX)?;
        let b = validate_and_decode(other.metadata, other.value_bytes, VARIANT_DEPTH_MAX)?;
        semantic_eq_decoded(a, b, 0)
    }
}

/// Decoded zero-copy Variant value.
#[derive(Debug, Clone, Copy)]
pub enum VariantValue<'a> {
    /// Variant `NULL` primitive (distinct from SQL/Parquet missing value).
    Null,
    /// Boolean primitive.
    Boolean(bool),
    /// Signed 8-bit integer.
    Int8(i8),
    /// Signed 16-bit integer.
    Int16(i16),
    /// Signed 32-bit integer.
    Int32(i32),
    /// Signed 64-bit integer.
    Int64(i64),
    /// IEEE 754 32-bit float.
    Float(f32),
    /// IEEE 754 64-bit float.
    Double(f64),
    /// 4-byte unscaled decimal (`value * 10^-scale`, `scale <= 9`).
    Decimal4 {
        /// Unscaled integer value.
        value: i32,
        /// Decimal scale (`0..=9`).
        scale: u8,
    },
    /// 8-byte unscaled decimal (`value * 10^-scale`, `scale <= 18`).
    Decimal8 {
        /// Unscaled integer value.
        value: i64,
        /// Decimal scale (`0..=18`).
        scale: u8,
    },
    /// 16-byte unscaled decimal (`value * 10^-scale`, `scale <= 38`).
    Decimal16 {
        /// Unscaled integer value.
        value: i128,
        /// Decimal scale (`0..=38`).
        scale: u8,
    },
    /// Calendar date (days since `1970-01-01`).
    Date(i32),
    /// Microseconds since Unix epoch in UTC.
    Timestamp(i64),
    /// Microseconds since Unix epoch without timezone.
    TimestampNtz(i64),
    /// Nanoseconds since Unix epoch in UTC.
    TimestampNanos(i64),
    /// Nanoseconds since Unix epoch without timezone.
    TimestampNtzNanos(i64),
    /// Microseconds since midnight without timezone (`0..86_400_000_000`).
    TimeNtz(i64),
    /// 16-byte big-endian UUID.
    Uuid([u8; 16]),
    /// Arbitrary binary bytes.
    Binary(&'a [u8]),
    /// UTF-8 string (decoded from either `ShortString` or `String`).
    String(&'a str),
    /// Zero-copy Variant object.
    Object(VariantObject<'a>),
    /// Zero-copy Variant array.
    Array(VariantArray<'a>),
}

/// Zero-copy view over a Variant object.
#[derive(Debug, Clone, Copy)]
pub struct VariantObject<'a> {
    metadata: VariantMetadata<'a>,
    bytes: &'a [u8],
    field_id_size: u8,
    field_offset_size: u8,
    len: u32,
    field_ids_start: usize,
    offsets_start: usize,
    values_start: usize,
    values_end: usize,
}

impl<'a> VariantObject<'a> {
    /// Number of fields in this object.
    #[must_use]
    pub const fn len(&self) -> u32 {
        self.len
    }

    /// Whether this object has zero fields.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the `(field_name, field_value)` entry at position `index` (`0..self.len()`).
    ///
    /// # Errors
    ///
    /// Returns [`VariantError`] if `index >= self.len()`, the field ID is out of bounds,
    /// or the field's value slice is malformed.
    pub fn entry(&self, index: u32) -> Result<(&'a str, Variant<'a>), VariantError> {
        let (name, _decoded, slice, _start) = self.entry_parts(index)?;
        Ok((
            name,
            Variant {
                metadata: self.metadata,
                value_bytes: slice,
            },
        ))
    }

    pub(super) fn entry_parts(
        &self,
        index: u32,
    ) -> Result<(&'a str, VariantValue<'a>, &'a [u8], usize), VariantError> {
        if index >= self.len {
            return Err(VariantError::InvalidOffsets);
        }
        let idx = index as usize;
        let id_off = self.field_ids_start + idx * self.field_id_size as usize;
        let field_id = read_uint(self.bytes, id_off, self.field_id_size)?;
        let name = self.metadata.get(field_id)?;

        let off_w = self.field_offset_size as usize;
        let start = read_uint(
            self.bytes,
            self.offsets_start + idx * off_w,
            self.field_offset_size,
        )? as usize;
        let tail = self
            .bytes
            .get(self.values_start + start..self.values_end)
            .ok_or(VariantError::InvalidOffsets)?;
        let (decoded, consumed) = decode_value(self.metadata, tail)?;
        Ok((name, decoded, &tail[..consumed], start))
    }

    /// Looks up a field by `name`, returning `Ok(None)` if absent.
    ///
    /// # Errors
    ///
    /// Returns [`VariantError`] if the matching field's value is malformed.
    pub fn get(&self, name: &str) -> Result<Option<Variant<'a>>, VariantError> {
        // Object fields are ordered by field name per the Variant spec, so binary search
        // works even when metadata strings are unsorted.
        let mut low = 0_u32;
        let mut high = self.len;
        while low < high {
            let mid = low + (high - low) / 2;
            let id_off = self.field_ids_start + mid as usize * self.field_id_size as usize;
            let field_id = read_uint(self.bytes, id_off, self.field_id_size)?;
            let entry_name = self.metadata.get(field_id)?;
            match entry_name.cmp(name) {
                std::cmp::Ordering::Less => low = mid + 1,
                std::cmp::Ordering::Greater => high = mid,
                std::cmp::Ordering::Equal => {
                    let (_, val) = self.entry(mid)?;
                    return Ok(Some(val));
                }
            }
        }
        Ok(None)
    }

    /// Iterates over all `(field_name, Variant)` entries in stored order.
    pub fn iter(&self) -> impl Iterator<Item = Result<(&'a str, Variant<'a>), VariantError>> + '_ {
        (0..self.len).map(|i| self.entry(i))
    }
}

/// Zero-copy view over a Variant array.
#[derive(Debug, Clone, Copy)]
pub struct VariantArray<'a> {
    metadata: VariantMetadata<'a>,
    bytes: &'a [u8],
    field_offset_size: u8,
    len: u32,
    offsets_start: usize,
    values_start: usize,
}

impl<'a> VariantArray<'a> {
    /// Number of elements in this array.
    #[must_use]
    pub const fn len(&self) -> u32 {
        self.len
    }

    /// Whether this array has zero elements.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the element at `index` (`0..self.len()`).
    ///
    /// # Errors
    ///
    /// Returns [`VariantError`] if `index >= self.len()` or the element is malformed.
    pub fn get(&self, index: u32) -> Result<Variant<'a>, VariantError> {
        let (_decoded, slice) = self.get_parts(index)?;
        Ok(Variant {
            metadata: self.metadata,
            value_bytes: slice,
        })
    }

    pub(super) fn get_parts(
        &self,
        index: u32,
    ) -> Result<(VariantValue<'a>, &'a [u8]), VariantError> {
        if index >= self.len {
            return Err(VariantError::InvalidOffsets);
        }
        let idx = index as usize;
        let off_w = self.field_offset_size as usize;
        let start = read_uint(
            self.bytes,
            self.offsets_start + idx * off_w,
            self.field_offset_size,
        )? as usize;
        let end = read_uint(
            self.bytes,
            self.offsets_start + (idx + 1) * off_w,
            self.field_offset_size,
        )? as usize;
        let val_slice = self
            .bytes
            .get(self.values_start + start..self.values_start + end)
            .ok_or(VariantError::InvalidOffsets)?;
        let (decoded, consumed) = decode_value(self.metadata, val_slice)?;
        if consumed != val_slice.len() {
            return Err(VariantError::TrailingBytes);
        }
        Ok((decoded, val_slice))
    }

    /// Iterates over all elements in index order.
    pub fn iter(&self) -> impl Iterator<Item = Result<Variant<'a>, VariantError>> + '_ {
        (0..self.len).map(|i| self.get(i))
    }
}

fn read_exact_bytes(bytes: &[u8], offset: usize, len: usize) -> Result<&[u8], VariantError> {
    let end = offset
        .checked_add(len)
        .ok_or(VariantError::InvalidOffsets)?;
    bytes
        .get(offset..end)
        .ok_or_else(|| VariantError::Truncated {
            needed: u32::try_from(end).unwrap_or(u32::MAX),
            available: u32::try_from(bytes.len()).unwrap_or(u32::MAX),
        })
}

fn read_array<const N: usize>(bytes: &[u8], offset: usize) -> Result<[u8; N], VariantError> {
    let slice = read_exact_bytes(bytes, offset, N)?;
    let mut buf = [0_u8; N];
    buf.copy_from_slice(slice);
    Ok(buf)
}

pub(super) fn decode_value<'a>(
    metadata: VariantMetadata<'a>,
    bytes: &'a [u8],
) -> Result<(VariantValue<'a>, usize), VariantError> {
    let Some(&header) = bytes.first() else {
        return Err(VariantError::Truncated {
            needed: 1,
            available: 0,
        });
    };
    let basic_type = header & 0x03;
    let header_value = header >> 2;

    match basic_type {
        BASIC_PRIMITIVE => decode_primitive(header_value, bytes),
        BASIC_SHORT_STRING => {
            let len = header_value as usize;
            let raw = read_exact_bytes(bytes, 1, len)?;
            let s = std::str::from_utf8(raw).map_err(|_err| VariantError::InvalidUtf8)?;
            Ok((VariantValue::String(s), 1 + len))
        }
        BASIC_OBJECT => {
            let obj = decode_object(metadata, header_value, bytes)?;
            let consumed = obj.values_end;
            Ok((VariantValue::Object(obj), consumed))
        }
        BASIC_ARRAY => {
            let (arr, consumed) = decode_array(metadata, header_value, bytes)?;
            Ok((VariantValue::Array(arr), consumed))
        }
        _ => unreachable!("2-bit basic_type is always 0..=3"),
    }
}

fn decode_primitive(type_id: u8, bytes: &[u8]) -> Result<(VariantValue<'_>, usize), VariantError> {
    match type_id {
        PRIM_NULL => Ok((VariantValue::Null, 1)),
        PRIM_BOOLEAN_TRUE => Ok((VariantValue::Boolean(true), 1)),
        PRIM_BOOLEAN_FALSE => Ok((VariantValue::Boolean(false), 1)),
        PRIM_INT8 => Ok((
            VariantValue::Int8(read_array::<1>(bytes, 1)?[0].cast_signed()),
            2,
        )),
        PRIM_INT16 => Ok((
            VariantValue::Int16(i16::from_le_bytes(read_array(bytes, 1)?)),
            3,
        )),
        PRIM_INT32 => Ok((
            VariantValue::Int32(i32::from_le_bytes(read_array(bytes, 1)?)),
            5,
        )),
        PRIM_INT64 => Ok((
            VariantValue::Int64(i64::from_le_bytes(read_array(bytes, 1)?)),
            9,
        )),
        PRIM_DOUBLE => Ok((
            VariantValue::Double(f64::from_le_bytes(read_array(bytes, 1)?)),
            9,
        )),
        PRIM_DECIMAL4 => {
            let scale = read_array::<1>(bytes, 1)?[0];
            let value = i32::from_le_bytes(read_array(bytes, 2)?);
            validate_decimal4(value, scale)?;
            Ok((VariantValue::Decimal4 { value, scale }, 6))
        }
        PRIM_DECIMAL8 => {
            let scale = read_array::<1>(bytes, 1)?[0];
            let value = i64::from_le_bytes(read_array(bytes, 2)?);
            validate_decimal8(value, scale)?;
            Ok((VariantValue::Decimal8 { value, scale }, 10))
        }
        PRIM_DECIMAL16 => {
            let scale = read_array::<1>(bytes, 1)?[0];
            let value = i128::from_le_bytes(read_array(bytes, 2)?);
            validate_decimal16(value, scale)?;
            Ok((VariantValue::Decimal16 { value, scale }, 18))
        }
        PRIM_DATE => Ok((
            VariantValue::Date(i32::from_le_bytes(read_array(bytes, 1)?)),
            5,
        )),
        PRIM_TIMESTAMP => Ok((
            VariantValue::Timestamp(i64::from_le_bytes(read_array(bytes, 1)?)),
            9,
        )),
        PRIM_TIMESTAMP_NTZ => Ok((
            VariantValue::TimestampNtz(i64::from_le_bytes(read_array(bytes, 1)?)),
            9,
        )),
        PRIM_FLOAT => Ok((
            VariantValue::Float(f32::from_le_bytes(read_array(bytes, 1)?)),
            5,
        )),
        PRIM_BINARY => {
            let len = u32::from_le_bytes(read_array(bytes, 1)?) as usize;
            let raw = read_exact_bytes(bytes, 5, len)?;
            Ok((VariantValue::Binary(raw), 5 + len))
        }
        PRIM_STRING => {
            let len = u32::from_le_bytes(read_array(bytes, 1)?) as usize;
            let raw = read_exact_bytes(bytes, 5, len)?;
            let s = std::str::from_utf8(raw).map_err(|_err| VariantError::InvalidUtf8)?;
            Ok((VariantValue::String(s), 5 + len))
        }
        PRIM_TIME_NTZ => {
            let micros = i64::from_le_bytes(read_array(bytes, 1)?);
            if !(0..TIME_NTZ_MAX_MICROS).contains(&micros) {
                return Err(VariantError::InvalidTimeValue);
            }
            Ok((VariantValue::TimeNtz(micros), 9))
        }
        PRIM_TIMESTAMP_NANOS => Ok((
            VariantValue::TimestampNanos(i64::from_le_bytes(read_array(bytes, 1)?)),
            9,
        )),
        PRIM_TIMESTAMP_NTZ_NANOS => Ok((
            VariantValue::TimestampNtzNanos(i64::from_le_bytes(read_array(bytes, 1)?)),
            9,
        )),
        PRIM_UUID => Ok((VariantValue::Uuid(read_array(bytes, 1)?), 17)),
        _ => Err(VariantError::UnknownPrimitiveType { type_id }),
    }
}

pub(super) fn validate_decimal4(value: i32, scale: u8) -> Result<(), VariantError> {
    if scale > DECIMAL4_MAX_SCALE {
        return Err(VariantError::InvalidDecimalScale {
            scale,
            max_scale: DECIMAL4_MAX_SCALE,
        });
    }
    if value.unsigned_abs() > DECIMAL4_MAX_UNSCALED {
        return Err(VariantError::InvalidDecimalValue {
            max_precision: DECIMAL4_MAX_SCALE,
        });
    }
    Ok(())
}

pub(super) fn validate_decimal8(value: i64, scale: u8) -> Result<(), VariantError> {
    if scale > DECIMAL8_MAX_SCALE {
        return Err(VariantError::InvalidDecimalScale {
            scale,
            max_scale: DECIMAL8_MAX_SCALE,
        });
    }
    if value.unsigned_abs() > DECIMAL8_MAX_UNSCALED {
        return Err(VariantError::InvalidDecimalValue {
            max_precision: DECIMAL8_MAX_SCALE,
        });
    }
    Ok(())
}

pub(super) fn validate_decimal16(value: i128, scale: u8) -> Result<(), VariantError> {
    if scale > DECIMAL16_MAX_SCALE {
        return Err(VariantError::InvalidDecimalScale {
            scale,
            max_scale: DECIMAL16_MAX_SCALE,
        });
    }
    if value.unsigned_abs() > DECIMAL16_MAX_UNSCALED {
        return Err(VariantError::InvalidDecimalValue {
            max_precision: DECIMAL16_MAX_SCALE,
        });
    }
    Ok(())
}

fn decode_object<'a>(
    metadata: VariantMetadata<'a>,
    header_value: u8,
    bytes: &'a [u8],
) -> Result<VariantObject<'a>, VariantError> {
    let field_offset_size = (header_value & 0x03) + 1;
    let field_id_size = ((header_value >> 2) & 0x03) + 1;
    let is_large = ((header_value >> 4) & 0x01) != 0;
    let len_width = if is_large { 4_u8 } else { 1_u8 };

    let len = read_uint(bytes, 1, len_width)?;
    let field_ids_start = 1 + len_width as usize;
    let ids_bytes = (len as usize)
        .checked_mul(field_id_size as usize)
        .ok_or(VariantError::InvalidOffsets)?;
    let offsets_start = field_ids_start
        .checked_add(ids_bytes)
        .ok_or(VariantError::InvalidOffsets)?;
    let offset_count = (len as usize)
        .checked_add(1)
        .ok_or(VariantError::InvalidOffsets)?;
    let offsets_bytes = offset_count
        .checked_mul(field_offset_size as usize)
        .ok_or(VariantError::InvalidOffsets)?;
    let values_start = offsets_start
        .checked_add(offsets_bytes)
        .ok_or(VariantError::InvalidOffsets)?;

    if bytes.len() < values_start {
        return Err(VariantError::Truncated {
            needed: u32::try_from(values_start).unwrap_or(u32::MAX),
            available: u32::try_from(bytes.len()).unwrap_or(u32::MAX),
        });
    }
    // Object value offsets may appear in any order; the final offset gives the total
    // byte length of the object's values section, and every entry offset must be <= it.
    let values_len = bytes.len() - values_start;
    let w = field_offset_size as usize;
    let total_values_len =
        read_uint(bytes, offsets_start + (len as usize) * w, field_offset_size)? as usize;
    if total_values_len > values_len {
        return Err(VariantError::InvalidOffsets);
    }
    // An empty object has no field values, so its sole offset entry must be zero.
    if len == 0 {
        if total_values_len != 0 {
            return Err(VariantError::InvalidOffsets);
        }
    } else {
        for i in 0..len as usize {
            let off = read_uint(bytes, offsets_start + i * w, field_offset_size)? as usize;
            if off >= total_values_len {
                return Err(VariantError::InvalidOffsets);
            }
        }
    }

    Ok(VariantObject {
        metadata,
        bytes,
        field_id_size,
        field_offset_size,
        len,
        field_ids_start,
        offsets_start,
        values_start,
        values_end: values_start + total_values_len,
    })
}

fn decode_array<'a>(
    metadata: VariantMetadata<'a>,
    header_value: u8,
    bytes: &'a [u8],
) -> Result<(VariantArray<'a>, usize), VariantError> {
    let field_offset_size = (header_value & 0x03) + 1;
    let is_large = ((header_value >> 2) & 0x01) != 0;
    let len_width = if is_large { 4_u8 } else { 1_u8 };

    let len = read_uint(bytes, 1, len_width)?;
    let offsets_start = 1 + len_width as usize;
    let offset_count = (len as usize)
        .checked_add(1)
        .ok_or(VariantError::InvalidOffsets)?;
    let offsets_bytes = offset_count
        .checked_mul(field_offset_size as usize)
        .ok_or(VariantError::InvalidOffsets)?;
    let values_start = offsets_start
        .checked_add(offsets_bytes)
        .ok_or(VariantError::InvalidOffsets)?;

    if bytes.len() < values_start {
        return Err(VariantError::Truncated {
            needed: u32::try_from(values_start).unwrap_or(u32::MAX),
            available: u32::try_from(bytes.len()).unwrap_or(u32::MAX),
        });
    }
    let total_values_len = validate_offset_table(
        bytes,
        offsets_start,
        offset_count,
        field_offset_size,
        values_start,
    )?;

    Ok((
        VariantArray {
            metadata,
            bytes,
            field_offset_size,
            len,
            offsets_start,
            values_start,
        },
        values_start + total_values_len,
    ))
}

fn validate_offset_table(
    bytes: &[u8],
    offsets_start: usize,
    offset_count: usize,
    width: u8,
    values_start: usize,
) -> Result<usize, VariantError> {
    let values_len = bytes.len() - values_start;
    let w = width as usize;
    let mut prev = read_uint(bytes, offsets_start, width)? as usize;
    if prev != 0 {
        return Err(VariantError::InvalidOffsets);
    }
    for i in 1..offset_count {
        let cur = read_uint(bytes, offsets_start + i * w, width)? as usize;
        if cur <= prev || cur > values_len {
            return Err(VariantError::InvalidOffsets);
        }
        prev = cur;
    }
    Ok(prev)
}

fn validate_and_decode<'a>(
    metadata: VariantMetadata<'a>,
    value_bytes: &'a [u8],
    max_depth: u16,
) -> Result<VariantValue<'a>, VariantError> {
    let (decoded, consumed) = decode_value(metadata, value_bytes)?;
    if consumed != value_bytes.len() {
        return Err(VariantError::TrailingBytes);
    }
    validate_decoded(decoded, 0, max_depth.min(VARIANT_DEPTH_MAX))?;
    Ok(decoded)
}

fn validate_decoded(
    decoded: VariantValue<'_>,
    depth: u16,
    max_depth: u16,
) -> Result<(), VariantError> {
    if depth > max_depth {
        return Err(VariantError::DepthExceeded {
            limit: VARIANT_DEPTH_MAX,
        });
    }
    match decoded {
        VariantValue::Object(obj) => {
            // Check strictly sorted unique field names and disjoint non-overlapping value
            // byte intervals (preventing exponential overlap/aliasing DoS).
            let mut entries: Vec<(usize, usize, VariantValue<'_>)> =
                Vec::with_capacity(obj.len() as usize);
            let mut prev_name: Option<&str> = None;
            let total_values_len = obj.values_end - obj.values_start;
            for i in 0..obj.len() {
                let (name, child_val, child_slice, start) = obj.entry_parts(i)?;
                if let Some(prev) = prev_name {
                    match prev.cmp(name) {
                        std::cmp::Ordering::Less => {}
                        std::cmp::Ordering::Equal => return Err(VariantError::DuplicateFieldName),
                        std::cmp::Ordering::Greater => return Err(VariantError::UnsortedKeys),
                    }
                }
                prev_name = Some(name);
                let end = start + child_slice.len();
                if end > total_values_len {
                    return Err(VariantError::InvalidOffsets);
                }
                entries.push((start, end, child_val));
            }
            entries.sort_unstable_by_key(|&(start, _, _)| start);
            if entries.windows(2).any(|pair| pair[0].1 > pair[1].0) {
                return Err(VariantError::InvalidOffsets);
            }
            for (_, _, child_val) in entries {
                validate_decoded(child_val, depth + 1, max_depth)?;
            }
            Ok(())
        }
        VariantValue::Array(arr) => {
            for i in 0..arr.len() {
                let (child_val, _slice) = arr.get_parts(i)?;
                validate_decoded(child_val, depth + 1, max_depth)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn semantic_eq_decoded(
    a: VariantValue<'_>,
    b: VariantValue<'_>,
    depth: u16,
) -> Result<bool, VariantError> {
    if depth > VARIANT_DEPTH_MAX {
        return Err(VariantError::DepthExceeded {
            limit: VARIANT_DEPTH_MAX,
        });
    }
    let equal = match (a, b) {
        (VariantValue::Null, VariantValue::Null) => true,
        (VariantValue::Boolean(x), VariantValue::Boolean(y)) => x == y,
        (VariantValue::Int8(x), VariantValue::Int8(y)) => x == y,
        (VariantValue::Int16(x), VariantValue::Int16(y)) => x == y,
        (VariantValue::Int32(x), VariantValue::Int32(y))
        | (VariantValue::Date(x), VariantValue::Date(y)) => x == y,
        (VariantValue::Int64(x), VariantValue::Int64(y))
        | (VariantValue::Timestamp(x), VariantValue::Timestamp(y))
        | (VariantValue::TimestampNtz(x), VariantValue::TimestampNtz(y))
        | (VariantValue::TimestampNanos(x), VariantValue::TimestampNanos(y))
        | (VariantValue::TimestampNtzNanos(x), VariantValue::TimestampNtzNanos(y))
        | (VariantValue::TimeNtz(x), VariantValue::TimeNtz(y)) => x == y,
        (VariantValue::Float(x), VariantValue::Float(y)) => x.to_bits() == y.to_bits(),
        (VariantValue::Double(x), VariantValue::Double(y)) => x.to_bits() == y.to_bits(),
        (
            VariantValue::Decimal4 {
                value: v1,
                scale: s1,
            },
            VariantValue::Decimal4 {
                value: v2,
                scale: s2,
            },
        ) => v1 == v2 && s1 == s2,
        (
            VariantValue::Decimal8 {
                value: v1,
                scale: s1,
            },
            VariantValue::Decimal8 {
                value: v2,
                scale: s2,
            },
        ) => v1 == v2 && s1 == s2,
        (
            VariantValue::Decimal16 {
                value: v1,
                scale: s1,
            },
            VariantValue::Decimal16 {
                value: v2,
                scale: s2,
            },
        ) => v1 == v2 && s1 == s2,
        (VariantValue::Uuid(x), VariantValue::Uuid(y)) => x == y,
        (VariantValue::Binary(x), VariantValue::Binary(y)) => x == y,
        (VariantValue::String(x), VariantValue::String(y)) => x == y,
        (VariantValue::Array(arr_a), VariantValue::Array(arr_b)) => {
            if arr_a.len() != arr_b.len() {
                return Ok(false);
            }
            for i in 0..arr_a.len() {
                let (ea, _) = arr_a.get_parts(i)?;
                let (eb, _) = arr_b.get_parts(i)?;
                if !semantic_eq_decoded(ea, eb, depth + 1)? {
                    return Ok(false);
                }
            }
            true
        }
        (VariantValue::Object(obj_a), VariantValue::Object(obj_b)) => {
            if obj_a.len() != obj_b.len() {
                return Ok(false);
            }
            for i in 0..obj_a.len() {
                let (name_a, va, _, _) = obj_a.entry_parts(i)?;
                let (name_b, vb, _, _) = obj_b.entry_parts(i)?;
                if name_a != name_b || !semantic_eq_decoded(va, vb, depth + 1)? {
                    return Ok(false);
                }
            }
            true
        }
        _ => false,
    };
    Ok(equal)
}
