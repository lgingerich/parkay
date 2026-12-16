//! Parquet Variant unshredding (reconstruction) over Arrow [`StructArray`]s.
//!
//! Converts any Parquet `VARIANT` Arrow [`StructArray`] — whether unshredded
//! (`{ metadata, value }`) or shredded (`{ metadata, value?, typed_value? }` with
//! arbitrary primitive, object, or array shredding) — into a canonical unshredded Arrow
//! [`StructArray`] with non-null `metadata: Binary` and `value: Binary` columns (preserving
//! top-level row nulls).

use std::sync::Arc;

use arrow_array::builder::BinaryBuilder;
use arrow_array::cast::AsArray;
use arrow_array::types::{
    Date32Type, Decimal32Type, Decimal64Type, Decimal128Type, Float32Type, Float64Type, Int8Type,
    Int16Type, Int32Type, Int64Type, Time64MicrosecondType, TimestampMicrosecondType,
    TimestampNanosecondType,
};
use arrow_array::{Array, ArrayRef, GenericListArray, OffsetSizeTrait, StructArray};
use arrow_schema::{DataType, Field, Fields, TimeUnit};
use parkay::variant::{
    OwnedVariant, VARIANT_DEPTH_MAX, Variant, VariantBuilder, VariantError, VariantMetadata,
    VariantValue,
};

use crate::ArrowError;

/// Reconstructs a canonical unshredded Arrow Variant [`StructArray`] (`{ metadata: Binary,
/// value: Binary }`) from an unshredded or shredded Parquet Variant [`StructArray`].
///
/// Validates all shredded schema types, Variant metadata headers, and shredding invariants
/// (rejecting conflicting `value`/`typed_value`, non-object `value` paired with shredded
/// object fields, duplicate keys between `value` and shredded fields, and unsupported
/// shredded physical/logical types such as unsigned integers or non-UUID fixed-size binary).
///
/// # Errors
///
/// Returns [`ArrowError::Variant`] or [`ArrowError::UnsupportedType`] if the array schema
/// or any row violates the Parquet Variant or Variant Shredding specification.
pub fn unshred_variant_array(array: &StructArray) -> Result<StructArray, ArrowError> {
    let Some(metadata_col) = array.column_by_name("metadata") else {
        return Err(ArrowError::Variant(VariantError::InvalidShredding));
    };
    let value_col = array.column_by_name("value");
    let typed_col = array.column_by_name("typed_value");

    validate_binary_column(metadata_col)?;
    if let Some(val) = value_col {
        validate_binary_column(val)?;
    }
    if let Some(typed) = typed_col {
        validate_shredded_type(typed.data_type(), 0)?;
    }

    let row_count = array.len();
    let mut meta_builder = BinaryBuilder::with_capacity(row_count, row_count * 16);
    let mut val_builder = BinaryBuilder::with_capacity(row_count, row_count * 32);
    let mut variant_builder = VariantBuilder::new();
    let mut encoded_meta = Vec::new();
    let mut encoded_val = Vec::new();

    for row in 0..row_count {
        if array.is_null(row) {
            meta_builder.append_null();
            val_builder.append_null();
            continue;
        }
        let Some(meta_bytes) = read_binary_at(metadata_col, row)? else {
            return Err(ArrowError::Variant(VariantError::InvalidShredding));
        };
        let meta = VariantMetadata::parse(meta_bytes)?;

        // Fast path: already unshredded (no `typed_value` column).
        if typed_col.is_none() {
            let Some(val_col) = value_col else {
                return Err(ArrowError::Variant(VariantError::InvalidShredding));
            };
            let Some(val_bytes) = read_binary_at(val_col, row)? else {
                // Top-level null value with no typed_value -> Variant::Null.
                variant_builder.encode(&OwnedVariant::Null, &mut encoded_meta, &mut encoded_val)?;
                meta_builder.append_value(&encoded_meta);
                val_builder.append_value(&encoded_val);
                continue;
            };
            let v = Variant::from_metadata(meta, val_bytes)?;
            v.validate()?;
            meta_builder.append_value(meta.as_bytes());
            val_builder.append_value(val_bytes);
            continue;
        }

        let reconstructed = reconstruct_node(meta, value_col, typed_col, row, 0)?;
        let owned = reconstructed.unwrap_or(OwnedVariant::Null);
        variant_builder.encode(&owned, &mut encoded_meta, &mut encoded_val)?;
        meta_builder.append_value(&encoded_meta);
        val_builder.append_value(&encoded_val);
    }

    let fields = Fields::from(vec![
        Arc::new(Field::new("metadata", DataType::Binary, false)),
        Arc::new(Field::new("value", DataType::Binary, false)),
    ]);
    let columns: Vec<ArrayRef> = vec![
        Arc::new(meta_builder.finish()),
        Arc::new(val_builder.finish()),
    ];
    let nulls = array.nulls().cloned();
    Ok(StructArray::try_new(fields, columns, nulls)?)
}

fn validate_binary_column(col: &ArrayRef) -> Result<(), ArrowError> {
    match col.data_type() {
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView => Ok(()),
        other => Err(ArrowError::UnsupportedType {
            field: "variant".to_owned(),
            reason: format!("expected binary column for variant metadata/value, found {other}"),
        }),
    }
}

fn read_binary_at(col: &ArrayRef, row: usize) -> Result<Option<&[u8]>, ArrowError> {
    if col.is_null(row) {
        return Ok(None);
    }
    let slice = match col.data_type() {
        DataType::Binary => col.as_binary::<i32>().value(row),
        DataType::LargeBinary => col.as_binary::<i64>().value(row),
        DataType::BinaryView => col.as_binary_view().value(row),
        other => {
            return Err(ArrowError::UnsupportedType {
                field: "variant".to_owned(),
                reason: format!("expected binary column, found {other}"),
            });
        }
    };
    Ok(Some(slice))
}

fn validate_shredded_type(data_type: &DataType, depth: u16) -> Result<(), ArrowError> {
    if depth > VARIANT_DEPTH_MAX {
        return Err(ArrowError::Variant(VariantError::DepthExceeded {
            limit: VARIANT_DEPTH_MAX,
        }));
    }
    match data_type {
        DataType::Boolean
        | DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::Float32
        | DataType::Float64
        | DataType::Date32
        | DataType::Time64(TimeUnit::Microsecond)
        | DataType::Timestamp(TimeUnit::Microsecond | TimeUnit::Nanosecond, _)
        | DataType::Binary
        | DataType::LargeBinary
        | DataType::BinaryView
        | DataType::Utf8
        | DataType::LargeUtf8
        | DataType::Utf8View
        | DataType::FixedSizeBinary(16) => Ok(()),
        DataType::Decimal32(p, s) if *p <= 9 && *s >= 0 && (*s).cast_unsigned() <= *p => Ok(()),
        DataType::Decimal64(p, s) if *p <= 18 && *s >= 0 && (*s).cast_unsigned() <= *p => Ok(()),
        DataType::Decimal128(p, s) if *p <= 38 && *s >= 0 && (*s).cast_unsigned() <= *p => Ok(()),
        DataType::List(elem) | DataType::LargeList(elem) => {
            validate_shredded_field_struct(elem.data_type(), depth + 1)
        }
        DataType::Struct(fields) => {
            for field in fields {
                validate_shredded_field_struct(field.data_type(), depth + 1)?;
            }
            Ok(())
        }
        other => Err(ArrowError::UnsupportedType {
            field: "typed_value".to_owned(),
            reason: format!("unsupported shredded variant type: {other}"),
        }),
    }
}

fn validate_shredded_field_struct(data_type: &DataType, depth: u16) -> Result<(), ArrowError> {
    if depth > VARIANT_DEPTH_MAX {
        return Err(ArrowError::Variant(VariantError::DepthExceeded {
            limit: VARIANT_DEPTH_MAX,
        }));
    }
    let DataType::Struct(fields) = data_type else {
        return Err(ArrowError::Variant(VariantError::InvalidShredding));
    };
    for field in fields {
        match field.name().as_str() {
            "value" => match field.data_type() {
                DataType::Binary | DataType::LargeBinary | DataType::BinaryView => {}
                other => {
                    return Err(ArrowError::UnsupportedType {
                        field: "value".to_owned(),
                        reason: format!("shredded field `value` must be binary, found {other}"),
                    });
                }
            },
            "typed_value" => validate_shredded_type(field.data_type(), depth + 1)?,
            _ => return Err(ArrowError::Variant(VariantError::InvalidShredding)),
        }
    }
    Ok(())
}

/// Reconstructs one Variant node from optional `(value_col, typed_col)` at `row`.
///
/// Returns `Ok(None)` when BOTH `value` and `typed_value` are null/absent (representing a
/// missing field inside a shredded object, or `Variant::Null` at the top level / array
/// element).
fn reconstruct_node(
    meta: VariantMetadata<'_>,
    value_col: Option<&ArrayRef>,
    typed_col: Option<&ArrayRef>,
    row: usize,
    depth: u16,
) -> Result<Option<OwnedVariant>, ArrowError> {
    if depth > VARIANT_DEPTH_MAX {
        return Err(ArrowError::Variant(VariantError::DepthExceeded {
            limit: VARIANT_DEPTH_MAX,
        }));
    }

    let raw_value = match value_col {
        Some(col) => read_binary_at(col, row)?,
        None => None,
    };
    let typed_present = typed_col.is_some_and(|col| !col.is_null(row));

    match (raw_value, typed_present) {
        (None, false) => Ok(None),
        (Some(val_bytes), false) => {
            let v = Variant::from_metadata(meta, val_bytes)?;
            Ok(Some(OwnedVariant::from_variant(v)?))
        }
        (val_opt, true) => {
            let typed = typed_col.ok_or(ArrowError::Variant(VariantError::InvalidShredding))?;
            if let DataType::Struct(_) = typed.data_type() {
                reconstruct_shredded_object(meta, val_opt, typed.as_struct(), row, depth).map(Some)
            } else {
                // For primitive or array `typed_value`, `value` MUST be null.
                if val_opt.is_some() {
                    return Err(ArrowError::Variant(VariantError::InvalidShredding));
                }
                reconstruct_typed_non_object(meta, typed, row, depth).map(Some)
            }
        }
    }
}

fn reconstruct_shredded_object(
    meta: VariantMetadata<'_>,
    raw_value: Option<&[u8]>,
    typed_struct: &StructArray,
    row: usize,
    depth: u16,
) -> Result<OwnedVariant, ArrowError> {
    let mut entries: Vec<(String, OwnedVariant)> = Vec::new();
    let shredded_fields = typed_struct.fields();

    // 1. Collect all present shredded fields.
    for (field_idx, field) in shredded_fields.iter().enumerate() {
        let field_col = typed_struct.column(field_idx);
        if field_col.is_null(row) {
            continue;
        }
        let field_struct = field_col.as_struct();
        let sub_val = field_struct.column_by_name("value");
        let sub_typed = field_struct.column_by_name("typed_value");
        if let Some(reconstructed) = reconstruct_node(meta, sub_val, sub_typed, row, depth + 1)? {
            entries.push((field.name().clone(), reconstructed));
        }
    }

    // 2. If unshredded `value` is also present, it MUST be a Variant Object and MUST NOT
    //    contain any field name that belongs to the shredded schema.
    if let Some(val_bytes) = raw_value {
        let v = Variant::from_metadata(meta, val_bytes)?;
        let VariantValue::Object(obj) = v.decode()? else {
            return Err(ArrowError::Variant(VariantError::InvalidShredding));
        };
        for entry in obj.iter() {
            let (name, sub_var) = entry?;
            if shredded_fields.iter().any(|f| f.name() == name) {
                return Err(ArrowError::Variant(VariantError::InvalidShredding));
            }
            entries.push((name.to_owned(), OwnedVariant::from_variant(sub_var)?));
        }
    }

    Ok(OwnedVariant::Object(entries))
}

fn reconstruct_typed_non_object(
    meta: VariantMetadata<'_>,
    typed: &ArrayRef,
    row: usize,
    depth: u16,
) -> Result<OwnedVariant, ArrowError> {
    let owned = match typed.data_type() {
        DataType::Boolean => OwnedVariant::Boolean(typed.as_boolean().value(row)),
        DataType::Int8 => OwnedVariant::Int8(typed.as_primitive::<Int8Type>().value(row)),
        DataType::Int16 => OwnedVariant::Int16(typed.as_primitive::<Int16Type>().value(row)),
        DataType::Int32 => OwnedVariant::Int32(typed.as_primitive::<Int32Type>().value(row)),
        DataType::Int64 => OwnedVariant::Int64(typed.as_primitive::<Int64Type>().value(row)),
        DataType::Float32 => OwnedVariant::Float(typed.as_primitive::<Float32Type>().value(row)),
        DataType::Float64 => OwnedVariant::Double(typed.as_primitive::<Float64Type>().value(row)),
        DataType::Date32 => OwnedVariant::Date(typed.as_primitive::<Date32Type>().value(row)),
        DataType::Time64(TimeUnit::Microsecond) => {
            OwnedVariant::TimeNtz(typed.as_primitive::<Time64MicrosecondType>().value(row))
        }
        DataType::Timestamp(TimeUnit::Microsecond, tz) => {
            let v = typed.as_primitive::<TimestampMicrosecondType>().value(row);
            if tz.is_some() {
                OwnedVariant::Timestamp(v)
            } else {
                OwnedVariant::TimestampNtz(v)
            }
        }
        DataType::Timestamp(TimeUnit::Nanosecond, tz) => {
            let v = typed.as_primitive::<TimestampNanosecondType>().value(row);
            if tz.is_some() {
                OwnedVariant::TimestampNanos(v)
            } else {
                OwnedVariant::TimestampNtzNanos(v)
            }
        }
        DataType::Decimal32(_, s) => OwnedVariant::Decimal4 {
            value: typed.as_primitive::<Decimal32Type>().value(row),
            scale: (*s).cast_unsigned(),
        },
        DataType::Decimal64(_, s) => OwnedVariant::Decimal8 {
            value: typed.as_primitive::<Decimal64Type>().value(row),
            scale: (*s).cast_unsigned(),
        },
        DataType::Decimal128(p, s) => {
            let v = typed.as_primitive::<Decimal128Type>().value(row);
            let scale = (*s).cast_unsigned();
            if *p <= 9 {
                let v32 = i32::try_from(v)
                    .map_err(|_err| ArrowError::Variant(VariantError::InvalidShredding))?;
                OwnedVariant::Decimal4 { value: v32, scale }
            } else if *p <= 18 {
                let v64 = i64::try_from(v)
                    .map_err(|_err| ArrowError::Variant(VariantError::InvalidShredding))?;
                OwnedVariant::Decimal8 { value: v64, scale }
            } else {
                OwnedVariant::Decimal16 { value: v, scale }
            }
        }
        DataType::Binary => OwnedVariant::Binary(typed.as_binary::<i32>().value(row).to_vec()),
        DataType::LargeBinary => OwnedVariant::Binary(typed.as_binary::<i64>().value(row).to_vec()),
        DataType::BinaryView => OwnedVariant::Binary(typed.as_binary_view().value(row).to_vec()),
        DataType::Utf8 => OwnedVariant::String(typed.as_string::<i32>().value(row).to_owned()),
        DataType::LargeUtf8 => OwnedVariant::String(typed.as_string::<i64>().value(row).to_owned()),
        DataType::Utf8View => OwnedVariant::String(typed.as_string_view().value(row).to_owned()),
        DataType::FixedSizeBinary(16) => {
            let slice = typed.as_fixed_size_binary().value(row);
            let mut uuid = [0_u8; 16];
            uuid.copy_from_slice(slice);
            OwnedVariant::Uuid(uuid)
        }
        DataType::List(_) => reconstruct_shredded_list(meta, typed.as_list::<i32>(), row, depth)?,
        DataType::LargeList(_) => {
            reconstruct_shredded_list(meta, typed.as_list::<i64>(), row, depth)?
        }
        other => {
            return Err(ArrowError::UnsupportedType {
                field: "typed_value".to_owned(),
                reason: format!("unsupported shredded variant type: {other}"),
            });
        }
    };
    Ok(owned)
}

fn reconstruct_shredded_list<O: OffsetSizeTrait>(
    meta: VariantMetadata<'_>,
    list: &GenericListArray<O>,
    row: usize,
    depth: u16,
) -> Result<OwnedVariant, ArrowError> {
    let offsets = list.value_offsets();
    let start = offsets[row].as_usize();
    let end = offsets[row + 1].as_usize();
    let elem_struct = list.values().as_struct();
    let sub_val = elem_struct.column_by_name("value");
    let sub_typed = elem_struct.column_by_name("typed_value");

    let mut elems = Vec::with_capacity(end - start);
    for idx in start..end {
        if elem_struct.is_null(idx) {
            elems.push(OwnedVariant::Null);
            continue;
        }
        let elem = reconstruct_node(meta, sub_val, sub_typed, idx, depth + 1)?
            .unwrap_or(OwnedVariant::Null);
        elems.push(elem);
    }
    Ok(OwnedVariant::Array(elems))
}
