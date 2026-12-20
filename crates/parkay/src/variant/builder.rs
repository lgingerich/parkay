//! Canonical Parquet Variant binary encoder ([`VariantBuilder`]).
//!
//! Encodes primitives, nested objects, and arrays into canonical v1 Variant `(metadata,
//! value)` byte pairs with a lexicographically sorted, deduplicated metadata dictionary
//! (`sorted_strings = 1`) and compact `1`/`2`/`3`/`4`-byte offsets and field IDs.

use super::metadata::VARIANT_VERSION;
use super::value::{
    BASIC_ARRAY, BASIC_OBJECT, BASIC_PRIMITIVE, BASIC_SHORT_STRING, PRIM_BINARY,
    PRIM_BOOLEAN_FALSE, PRIM_BOOLEAN_TRUE, PRIM_DATE, PRIM_DECIMAL4, PRIM_DECIMAL8, PRIM_DECIMAL16,
    PRIM_DOUBLE, PRIM_FLOAT, PRIM_INT8, PRIM_INT16, PRIM_INT32, PRIM_INT64, PRIM_NULL, PRIM_STRING,
    PRIM_TIME_NTZ, PRIM_TIMESTAMP, PRIM_TIMESTAMP_NANOS, PRIM_TIMESTAMP_NTZ,
    PRIM_TIMESTAMP_NTZ_NANOS, PRIM_UUID, TIME_NTZ_MAX_MICROS, VARIANT_DEPTH_MAX, Variant,
    VariantValue, decode_value, validate_decimal4, validate_decimal8, validate_decimal16,
};
use crate::errors::VariantError;

/// Owned Variant node tree used to construct or re-encode canonical Variant binaries
/// (including reconstructed shredded Variants).
#[derive(Debug, Clone, PartialEq)]
pub enum OwnedVariant {
    /// Variant `NULL`.
    Null,
    /// Boolean.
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
    /// 4-byte decimal (`scale <= 9`).
    Decimal4 {
        /// Unscaled integer value.
        value: i32,
        /// Decimal scale (`0..=9`).
        scale: u8,
    },
    /// 8-byte decimal (`scale <= 18`).
    Decimal8 {
        /// Unscaled integer value.
        value: i64,
        /// Decimal scale (`0..=18`).
        scale: u8,
    },
    /// 16-byte decimal (`scale <= 38`).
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
    /// Microseconds since midnight without timezone.
    TimeNtz(i64),
    /// 16-byte big-endian UUID.
    Uuid([u8; 16]),
    /// Binary bytes.
    Binary(Vec<u8>),
    /// UTF-8 string.
    String(String),
    /// Object entries `(field_name, value)`. Duplicate keys are rejected on encode.
    Object(Vec<(String, Self)>),
    /// Array elements.
    Array(Vec<Self>),
}

impl OwnedVariant {
    /// Validates and converts a borrowed [`Variant`] into an [`OwnedVariant`] tree with
    /// an explicit `max_depth` ceiling (capped at [`VARIANT_DEPTH_MAX`]).
    ///
    /// # Errors
    ///
    /// Returns [`VariantError`] if any nested element is invalid or exceeds `max_depth`.
    pub fn from_variant_bounded(
        variant: Variant<'_>,
        max_depth: u16,
    ) -> Result<Self, VariantError> {
        let cap = max_depth.min(VARIANT_DEPTH_MAX);
        variant.validate_bounded(cap)?;
        let (decoded, _) = decode_value(variant.metadata(), variant.value_bytes())?;
        Self::from_decoded(decoded, 0, cap)
    }

    fn from_decoded(
        decoded: VariantValue<'_>,
        depth: u16,
        max_depth: u16,
    ) -> Result<Self, VariantError> {
        if depth > max_depth {
            return Err(VariantError::DepthExceeded {
                limit: VARIANT_DEPTH_MAX,
            });
        }
        let owned = match decoded {
            VariantValue::Null => Self::Null,
            VariantValue::Boolean(v) => Self::Boolean(v),
            VariantValue::Int8(v) => Self::Int8(v),
            VariantValue::Int16(v) => Self::Int16(v),
            VariantValue::Int32(v) => Self::Int32(v),
            VariantValue::Int64(v) => Self::Int64(v),
            VariantValue::Float(v) => Self::Float(v),
            VariantValue::Double(v) => Self::Double(v),
            VariantValue::Decimal4 { value, scale } => Self::Decimal4 { value, scale },
            VariantValue::Decimal8 { value, scale } => Self::Decimal8 { value, scale },
            VariantValue::Decimal16 { value, scale } => Self::Decimal16 { value, scale },
            VariantValue::Date(v) => Self::Date(v),
            VariantValue::Timestamp(v) => Self::Timestamp(v),
            VariantValue::TimestampNtz(v) => Self::TimestampNtz(v),
            VariantValue::TimestampNanos(v) => Self::TimestampNanos(v),
            VariantValue::TimestampNtzNanos(v) => Self::TimestampNtzNanos(v),
            VariantValue::TimeNtz(v) => Self::TimeNtz(v),
            VariantValue::Uuid(v) => Self::Uuid(v),
            VariantValue::Binary(v) => Self::Binary(v.to_vec()),
            VariantValue::String(v) => Self::String(v.to_owned()),
            VariantValue::Object(obj) => {
                let mut entries = Vec::with_capacity(obj.len() as usize);
                for i in 0..obj.len() {
                    let (name, child_val, _, _) = obj.entry_parts(i)?;
                    entries.push((
                        name.to_owned(),
                        Self::from_decoded(child_val, depth + 1, max_depth)?,
                    ));
                }
                Self::Object(entries)
            }
            VariantValue::Array(arr) => {
                let mut elems = Vec::with_capacity(arr.len() as usize);
                for i in 0..arr.len() {
                    let (child_val, _) = arr.get_parts(i)?;
                    elems.push(Self::from_decoded(child_val, depth + 1, max_depth)?);
                }
                Self::Array(elems)
            }
        };
        Ok(owned)
    }
}

impl TryFrom<Variant<'_>> for OwnedVariant {
    type Error = VariantError;

    fn try_from(variant: Variant<'_>) -> Result<Self, Self::Error> {
        Self::from_variant_bounded(variant, VARIANT_DEPTH_MAX)
    }
}

/// Stateless encoder that serializes an [`OwnedVariant`] into canonical v1 Variant
/// `(metadata, value)` buffers without cloning dictionary keys.
#[derive(Debug, Default, Clone, Copy)]
pub struct VariantBuilder;

impl VariantBuilder {
    /// Creates a [`VariantBuilder`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Encodes `variant` into `metadata_out` and `value_out` (clearing both buffers first).
    ///
    /// # Errors
    ///
    /// Returns [`VariantError`] if `variant` exceeds [`VARIANT_DEPTH_MAX`], contains
    /// duplicate keys in any object, or has an out-of-range decimal scale/value or time value.
    pub fn encode(
        &mut self,
        variant: &OwnedVariant,
        metadata_out: &mut Vec<u8>,
        value_out: &mut Vec<u8>,
    ) -> Result<(), VariantError> {
        metadata_out.clear();
        value_out.clear();

        let initial_cap = match variant {
            OwnedVariant::Object(entries) => entries.len(),
            _ => 0,
        };
        let mut keys: Vec<&str> = Vec::with_capacity(initial_cap);
        collect_keys(variant, &mut keys, 0)?;
        keys.sort_unstable();
        keys.dedup();

        encode_metadata(&keys, metadata_out)?;
        encode_value(variant, &keys, value_out, 0)?;
        Ok(())
    }
}

fn collect_keys<'a>(
    variant: &'a OwnedVariant,
    keys: &mut Vec<&'a str>,
    depth: u16,
) -> Result<(), VariantError> {
    if depth > VARIANT_DEPTH_MAX {
        return Err(VariantError::DepthExceeded {
            limit: VARIANT_DEPTH_MAX,
        });
    }
    match variant {
        OwnedVariant::Object(entries) => {
            for (k, v) in entries {
                keys.push(k.as_str());
                collect_keys(v, keys, depth + 1)?;
            }
        }
        OwnedVariant::Array(elems) => {
            for v in elems {
                collect_keys(v, keys, depth + 1)?;
            }
        }
        _ => {}
    }
    Ok(())
}

#[derive(Clone, Copy)]
#[repr(u8)]
enum UintWidth {
    One = 1,
    Two = 2,
    Three = 3,
    Four = 4,
}

impl UintWidth {
    #[inline]
    const fn bytes(self) -> usize {
        self as usize
    }

    #[inline]
    const fn header_bits(self) -> u8 {
        (self as u8) - 1
    }
}

fn uint_width(max_value: usize) -> Result<UintWidth, VariantError> {
    if u8::try_from(max_value).is_ok() {
        Ok(UintWidth::One)
    } else if u16::try_from(max_value).is_ok() {
        Ok(UintWidth::Two)
    } else if max_value <= 0x00FF_FFFF {
        Ok(UintWidth::Three)
    } else if u32::try_from(max_value).is_ok() {
        Ok(UintWidth::Four)
    } else {
        Err(VariantError::InvalidOffsets)
    }
}

#[inline]
fn push_uint(out: &mut Vec<u8>, value: usize, width: UintWidth) {
    match width {
        UintWidth::One => out.push(value as u8),
        UintWidth::Two => out.extend_from_slice(&(value as u16).to_le_bytes()),
        UintWidth::Three => {
            let bytes = (value as u32).to_le_bytes();
            out.extend_from_slice(&[bytes[0], bytes[1], bytes[2]]);
        }
        UintWidth::Four => out.extend_from_slice(&(value as u32).to_le_bytes()),
    }
}

fn push_uint_slice(out: &mut Vec<u8>, values: &[usize], width: UintWidth) {
    match width {
        UintWidth::One => {
            for &value in values {
                out.push(value as u8);
            }
        }
        UintWidth::Two => {
            for &value in values {
                out.extend_from_slice(&(value as u16).to_le_bytes());
            }
        }
        UintWidth::Three => {
            for &value in values {
                let bytes = (value as u32).to_le_bytes();
                out.extend_from_slice(&[bytes[0], bytes[1], bytes[2]]);
            }
        }
        UintWidth::Four => {
            for &value in values {
                out.extend_from_slice(&(value as u32).to_le_bytes());
            }
        }
    }
}

fn encode_metadata(keys: &[&str], out: &mut Vec<u8>) -> Result<(), VariantError> {
    let total_str_bytes: usize = keys.iter().map(|k| k.len()).sum();
    let max_val = total_str_bytes.max(keys.len());
    let offset_size = uint_width(max_val)?;

    // Exact layout: header(1) + dictionary_size(w) + offsets((n + 1) * w) + string_bytes.
    let total_size = keys
        .len()
        .checked_add(2)
        .and_then(|count| count.checked_mul(offset_size.bytes()))
        .and_then(|n| n.checked_add(1))
        .and_then(|n| n.checked_add(total_str_bytes))
        .ok_or(VariantError::InvalidOffsets)?;
    out.reserve(total_size);

    let sorted_bit = if keys.is_empty() { 0_u8 } else { 1_u8 << 4 };
    let header = VARIANT_VERSION | sorted_bit | (offset_size.header_bits() << 6);
    out.push(header);
    push_uint(out, keys.len(), offset_size);

    let mut running = 0_usize;
    match offset_size {
        UintWidth::One => {
            out.push(0);
            for key in keys {
                running += key.len();
                out.push(running as u8);
            }
        }
        UintWidth::Two => {
            out.extend_from_slice(&0_u16.to_le_bytes());
            for key in keys {
                running += key.len();
                out.extend_from_slice(&(running as u16).to_le_bytes());
            }
        }
        UintWidth::Three => {
            out.extend_from_slice(&[0_u8; 3]);
            for key in keys {
                running += key.len();
                let bytes = (running as u32).to_le_bytes();
                out.extend_from_slice(&[bytes[0], bytes[1], bytes[2]]);
            }
        }
        UintWidth::Four => {
            out.extend_from_slice(&0_u32.to_le_bytes());
            for key in keys {
                running += key.len();
                out.extend_from_slice(&(running as u32).to_le_bytes());
            }
        }
    }

    for key in keys {
        out.extend_from_slice(key.as_bytes());
    }
    Ok(())
}

fn push_prim(prim_id: u8, payload: &[u8], out: &mut Vec<u8>) {
    out.push((prim_id << 2) | BASIC_PRIMITIVE);
    out.extend_from_slice(payload);
}

fn encode_value(
    variant: &OwnedVariant,
    keys: &[&str],
    out: &mut Vec<u8>,
    depth: u16,
) -> Result<(), VariantError> {
    if depth > VARIANT_DEPTH_MAX {
        return Err(VariantError::DepthExceeded {
            limit: VARIANT_DEPTH_MAX,
        });
    }
    match variant {
        OwnedVariant::Null => push_prim(PRIM_NULL, &[], out),
        OwnedVariant::Boolean(true) => push_prim(PRIM_BOOLEAN_TRUE, &[], out),
        OwnedVariant::Boolean(false) => push_prim(PRIM_BOOLEAN_FALSE, &[], out),
        OwnedVariant::Int8(v) => push_prim(PRIM_INT8, &[v.cast_unsigned()], out),
        OwnedVariant::Int16(v) => push_prim(PRIM_INT16, &v.to_le_bytes(), out),
        OwnedVariant::Int32(v) => push_prim(PRIM_INT32, &v.to_le_bytes(), out),
        OwnedVariant::Int64(v) => push_prim(PRIM_INT64, &v.to_le_bytes(), out),
        OwnedVariant::Float(v) => push_prim(PRIM_FLOAT, &v.to_le_bytes(), out),
        OwnedVariant::Double(v) => push_prim(PRIM_DOUBLE, &v.to_le_bytes(), out),
        OwnedVariant::Decimal4 { value, scale } => {
            validate_decimal4(*value, *scale)?;
            push_decimal(PRIM_DECIMAL4, *scale, &value.to_le_bytes(), out);
        }
        OwnedVariant::Decimal8 { value, scale } => {
            validate_decimal8(*value, *scale)?;
            push_decimal(PRIM_DECIMAL8, *scale, &value.to_le_bytes(), out);
        }
        OwnedVariant::Decimal16 { value, scale } => {
            validate_decimal16(*value, *scale)?;
            push_decimal(PRIM_DECIMAL16, *scale, &value.to_le_bytes(), out);
        }
        OwnedVariant::Date(v) => push_prim(PRIM_DATE, &v.to_le_bytes(), out),
        OwnedVariant::Timestamp(v) => push_prim(PRIM_TIMESTAMP, &v.to_le_bytes(), out),
        OwnedVariant::TimestampNtz(v) => push_prim(PRIM_TIMESTAMP_NTZ, &v.to_le_bytes(), out),
        OwnedVariant::TimestampNanos(v) => push_prim(PRIM_TIMESTAMP_NANOS, &v.to_le_bytes(), out),
        OwnedVariant::TimestampNtzNanos(v) => {
            push_prim(PRIM_TIMESTAMP_NTZ_NANOS, &v.to_le_bytes(), out);
        }
        OwnedVariant::TimeNtz(v) => {
            if !(0..TIME_NTZ_MAX_MICROS).contains(v) {
                return Err(VariantError::InvalidTimeValue);
            }
            push_prim(PRIM_TIME_NTZ, &v.to_le_bytes(), out);
        }
        OwnedVariant::Uuid(v) => push_prim(PRIM_UUID, v, out),
        OwnedVariant::Binary(v) => {
            let len = u32::try_from(v.len()).map_err(|_err| VariantError::InvalidOffsets)?;
            out.push((PRIM_BINARY << 2) | BASIC_PRIMITIVE);
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(v);
        }
        OwnedVariant::String(s) => {
            if s.len() <= 63 {
                out.push(((s.len() as u8) << 2) | BASIC_SHORT_STRING);
                out.extend_from_slice(s.as_bytes());
            } else {
                let len = u32::try_from(s.len()).map_err(|_err| VariantError::InvalidOffsets)?;
                out.push((PRIM_STRING << 2) | BASIC_PRIMITIVE);
                out.extend_from_slice(&len.to_le_bytes());
                out.extend_from_slice(s.as_bytes());
            }
        }
        OwnedVariant::Object(entries) => encode_object(entries, keys, out, depth)?,
        OwnedVariant::Array(elems) => encode_array(elems, keys, out, depth)?,
    }
    Ok(())
}

fn push_decimal(prim_id: u8, scale: u8, le_bytes: &[u8], out: &mut Vec<u8>) {
    out.push((prim_id << 2) | BASIC_PRIMITIVE);
    out.push(scale);
    out.extend_from_slice(le_bytes);
}

fn encode_object(
    entries: &[(String, OwnedVariant)],
    keys: &[&str],
    out: &mut Vec<u8>,
    depth: u16,
) -> Result<(), VariantError> {
    // Sort fields by key name and reject duplicates.
    let mut sorted: Vec<(usize, &OwnedVariant)> = Vec::with_capacity(entries.len());
    for (k, v) in entries {
        let field_id = keys
            .binary_search(&k.as_str())
            .map_err(|_err| VariantError::DuplicateFieldName)?;
        sorted.push((field_id, v));
    }
    sorted.sort_unstable_by_key(|&(id, _)| id);
    for pair in sorted.windows(2) {
        if pair[0].0 == pair[1].0 {
            return Err(VariantError::DuplicateFieldName);
        }
    }

    let mut values_buf = Vec::new();
    let mut offsets = Vec::with_capacity(sorted.len() + 1);
    offsets.push(0_usize);
    for &(_, val) in &sorted {
        encode_value(val, keys, &mut values_buf, depth + 1)?;
        offsets.push(values_buf.len());
    }

    let is_large = sorted.len() > u8::MAX as usize;
    let field_offset_size = uint_width(values_buf.len())?;
    let max_field_id = sorted.last().map_or(0, |&(id, _)| id);
    let field_id_size = uint_width(max_field_id)?;

    let count_size = if is_large { 4_usize } else { 1_usize };
    let total_size = 1_usize
        + count_size
        + sorted.len() * field_id_size.bytes()
        + offsets.len() * field_offset_size.bytes()
        + values_buf.len();
    out.reserve(total_size);

    let header = BASIC_OBJECT
        | (field_offset_size.header_bits() << 2)
        | (field_id_size.header_bits() << 4)
        | (u8::from(is_large) << 6);
    out.push(header);
    if is_large {
        let len = u32::try_from(sorted.len()).map_err(|_err| VariantError::InvalidOffsets)?;
        out.extend_from_slice(&len.to_le_bytes());
    } else {
        out.push(sorted.len() as u8);
    }
    match field_id_size {
        UintWidth::One => {
            for &(field_id, _) in &sorted {
                out.push(field_id as u8);
            }
        }
        UintWidth::Two => {
            for &(field_id, _) in &sorted {
                out.extend_from_slice(&(field_id as u16).to_le_bytes());
            }
        }
        UintWidth::Three => {
            for &(field_id, _) in &sorted {
                let bytes = (field_id as u32).to_le_bytes();
                out.extend_from_slice(&[bytes[0], bytes[1], bytes[2]]);
            }
        }
        UintWidth::Four => {
            for &(field_id, _) in &sorted {
                out.extend_from_slice(&(field_id as u32).to_le_bytes());
            }
        }
    }
    push_uint_slice(out, &offsets, field_offset_size);
    out.extend_from_slice(&values_buf);
    Ok(())
}

fn encode_array(
    elems: &[OwnedVariant],
    keys: &[&str],
    out: &mut Vec<u8>,
    depth: u16,
) -> Result<(), VariantError> {
    let mut values_buf = Vec::new();
    let mut offsets = Vec::with_capacity(elems.len() + 1);
    offsets.push(0_usize);
    for elem in elems {
        encode_value(elem, keys, &mut values_buf, depth + 1)?;
        offsets.push(values_buf.len());
    }

    let is_large = elems.len() > u8::MAX as usize;
    let field_offset_size = uint_width(values_buf.len())?;
    let count_size = if is_large { 4_usize } else { 1_usize };
    let total_size =
        1_usize + count_size + offsets.len() * field_offset_size.bytes() + values_buf.len();
    out.reserve(total_size);

    let header = BASIC_ARRAY | (field_offset_size.header_bits() << 2) | (u8::from(is_large) << 4);
    out.push(header);
    if is_large {
        let len = u32::try_from(elems.len()).map_err(|_err| VariantError::InvalidOffsets)?;
        out.extend_from_slice(&len.to_le_bytes());
    } else {
        out.push(elems.len() as u8);
    }
    push_uint_slice(out, &offsets, field_offset_size);
    out.extend_from_slice(&values_buf);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_metadata_specializes_offset_widths_and_round_trips() {
        let mut builder = VariantBuilder::new();
        let mut metadata = Vec::new();
        let mut value = Vec::new();

        // Width 1: small object.
        let small = OwnedVariant::Object(vec![
            ("b".to_owned(), OwnedVariant::Int32(2)),
            ("a".to_owned(), OwnedVariant::Int32(1)),
        ]);
        builder.encode(&small, &mut metadata, &mut value).unwrap();
        assert_eq!(metadata[0] >> 6, 0);
        let decoded = OwnedVariant::try_from(Variant::try_new(&metadata, &value).unwrap()).unwrap();
        assert_eq!(
            decoded,
            OwnedVariant::Object(vec![
                ("a".to_owned(), OwnedVariant::Int32(1)),
                ("b".to_owned(), OwnedVariant::Int32(2)),
            ])
        );

        // Width 2: total dictionary string bytes > 255 (<= 65535).
        let medium = OwnedVariant::Object(
            (0..40_i32)
                .map(|i| (format!("field_{i:04}_padding"), OwnedVariant::Int32(i)))
                .collect(),
        );
        builder.encode(&medium, &mut metadata, &mut value).unwrap();
        assert_eq!(metadata[0] >> 6, 1);
        let decoded_med =
            OwnedVariant::try_from(Variant::try_new(&metadata, &value).unwrap()).unwrap();
        assert_eq!(decoded_med, medium);

        // Width 3: total dictionary string bytes > 65535.
        let large_key = "k".repeat(70_000);
        let large = OwnedVariant::Object(vec![
            ("a".to_owned(), OwnedVariant::Null),
            (large_key, OwnedVariant::Boolean(true)),
        ]);
        builder.encode(&large, &mut metadata, &mut value).unwrap();
        assert_eq!(metadata[0] >> 6, 2);
        let decoded_large =
            OwnedVariant::try_from(Variant::try_new(&metadata, &value).unwrap()).unwrap();
        assert_eq!(decoded_large, large);
    }
}
