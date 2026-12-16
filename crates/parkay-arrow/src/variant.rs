//! Parquet Variant unshredding (reconstruction) over Arrow [`StructArray`]s.
//!
//! Converts any Parquet `VARIANT` Arrow [`StructArray`] — whether unshredded
//! (`{ metadata, value }`) or shredded (`{ metadata, value?, typed_value? }` with
//! arbitrary primitive, object, or array shredding) — into a canonical unshredded Arrow
//! [`StructArray`] with non-null `metadata: Binary` and `value: Binary` columns (preserving
//! top-level row nulls).
//!
//! The shredded Arrow schema is validated and compiled once before the row loop into a
//! borrowed [`ShreddedNode`] plan (one canonical `DataType` match, zero per-row field-name
//! lookups or dynamic downcasts).

use std::collections::HashSet;
use std::sync::Arc;

use arrow_array::builder::BinaryBuilder;
use arrow_array::cast::AsArray;
use arrow_array::types::{
    Date32Type, Decimal32Type, Decimal64Type, Decimal128Type, Float32Type, Float64Type, Int8Type,
    Int16Type, Int32Type, Int64Type, Time64MicrosecondType, TimestampMicrosecondType,
    TimestampNanosecondType,
};
use arrow_array::{
    Array, ArrayRef, BinaryArray, BinaryViewArray, BooleanArray, FixedSizeBinaryArray,
    LargeBinaryArray, LargeListArray, LargeStringArray, ListArray, PrimitiveArray, StringArray,
    StringViewArray, StructArray,
};
use arrow_schema::{DataType, Field, Fields, TimeUnit};
use parkay::variant::{
    EMPTY_VARIANT_METADATA, OwnedVariant, VARIANT_DEPTH_MAX, Variant, VariantBuilder, VariantError,
    VariantMetadata, VariantValue,
};

use crate::ArrowError;

/// Canonical single-byte Variant `NULL` value (`basic_type=0, primitive_id=0`).
const VARIANT_NULL_VALUE: &[u8] = &[0x00];

/// Borrowed view over any Arrow binary array (`Binary`, `LargeBinary`, `BinaryView`).
enum BinaryCol<'a> {
    Binary(&'a BinaryArray),
    LargeBinary(&'a LargeBinaryArray),
    BinaryView(&'a BinaryViewArray),
}

impl<'a> BinaryCol<'a> {
    fn compile(col: &'a ArrayRef, field_name: &str) -> Result<Self, ArrowError> {
        match col.data_type() {
            DataType::Binary => Ok(Self::Binary(col.as_binary::<i32>())),
            DataType::LargeBinary => Ok(Self::LargeBinary(col.as_binary::<i64>())),
            DataType::BinaryView => Ok(Self::BinaryView(col.as_binary_view())),
            other => Err(ArrowError::UnsupportedType {
                field: field_name.to_owned(),
                reason: format!("expected binary column for variant `{field_name}`, found {other}"),
            }),
        }
    }

    fn get(&self, row: usize) -> Option<&'a [u8]> {
        match self {
            Self::Binary(a) => (!a.is_null(row)).then(|| a.value(row)),
            Self::LargeBinary(a) => (!a.is_null(row)).then(|| a.value(row)),
            Self::BinaryView(a) => (!a.is_null(row)).then(|| a.value(row)),
        }
    }
}

/// Pre-validated, pre-downcast shredded `typed_value` column plan.
enum TypedCol<'a> {
    Boolean(&'a BooleanArray),
    Int8(&'a PrimitiveArray<Int8Type>),
    Int16(&'a PrimitiveArray<Int16Type>),
    Int32(&'a PrimitiveArray<Int32Type>),
    Int64(&'a PrimitiveArray<Int64Type>),
    Float32(&'a PrimitiveArray<Float32Type>),
    Float64(&'a PrimitiveArray<Float64Type>),
    Date32(&'a PrimitiveArray<Date32Type>),
    Time64Micros(&'a PrimitiveArray<Time64MicrosecondType>),
    TimestampMicros {
        arr: &'a PrimitiveArray<TimestampMicrosecondType>,
        has_tz: bool,
    },
    TimestampNanos {
        arr: &'a PrimitiveArray<TimestampNanosecondType>,
        has_tz: bool,
    },
    Decimal32 {
        arr: &'a PrimitiveArray<Decimal32Type>,
        scale: u8,
    },
    Decimal64 {
        arr: &'a PrimitiveArray<Decimal64Type>,
        scale: u8,
    },
    Decimal128 {
        arr: &'a PrimitiveArray<Decimal128Type>,
        precision: u8,
        scale: u8,
    },
    Binary(&'a BinaryArray),
    LargeBinary(&'a LargeBinaryArray),
    BinaryView(&'a BinaryViewArray),
    Utf8(&'a StringArray),
    LargeUtf8(&'a LargeStringArray),
    Utf8View(&'a StringViewArray),
    Uuid(&'a FixedSizeBinaryArray),
    List {
        arr: &'a ListArray,
        elem_struct: &'a StructArray,
        elem_plan: Box<ShreddedNode<'a>>,
    },
    LargeList {
        arr: &'a LargeListArray,
        elem_struct: &'a StructArray,
        elem_plan: Box<ShreddedNode<'a>>,
    },
    Object {
        arr: &'a StructArray,
        fields: Vec<ShreddedField<'a>>,
    },
}

struct ShreddedField<'a> {
    name: &'a str,
    struct_arr: &'a StructArray,
    node: ShreddedNode<'a>,
}

struct ShreddedNode<'a> {
    value: Option<BinaryCol<'a>>,
    typed: Option<TypedCol<'a>>,
}

impl TypedCol<'_> {
    fn is_null(&self, row: usize) -> bool {
        match self {
            Self::Boolean(a) => a.is_null(row),
            Self::Int8(a) => a.is_null(row),
            Self::Int16(a) => a.is_null(row),
            Self::Int32(a) => a.is_null(row),
            Self::Int64(a) => a.is_null(row),
            Self::Float32(a) => a.is_null(row),
            Self::Float64(a) => a.is_null(row),
            Self::Date32(a) => a.is_null(row),
            Self::Time64Micros(a) => a.is_null(row),
            Self::TimestampMicros { arr, .. } => arr.is_null(row),
            Self::TimestampNanos { arr, .. } => arr.is_null(row),
            Self::Decimal32 { arr, .. } => arr.is_null(row),
            Self::Decimal64 { arr, .. } => arr.is_null(row),
            Self::Decimal128 { arr, .. } => arr.is_null(row),
            Self::Binary(a) => a.is_null(row),
            Self::LargeBinary(a) => a.is_null(row),
            Self::BinaryView(a) => a.is_null(row),
            Self::Utf8(a) => a.is_null(row),
            Self::LargeUtf8(a) => a.is_null(row),
            Self::Utf8View(a) => a.is_null(row),
            Self::Uuid(a) => a.is_null(row),
            Self::List { arr, .. } => arr.is_null(row),
            Self::LargeList { arr, .. } => arr.is_null(row),
            Self::Object { arr, .. } => arr.is_null(row),
        }
    }
}

fn shredding_err(reason: impl Into<String>) -> ArrowError {
    ArrowError::InvalidVariantShredding {
        reason: reason.into(),
    }
}

fn compile_shredded_object(
    obj_struct: &StructArray,
    depth: u16,
) -> Result<TypedCol<'_>, ArrowError> {
    if obj_struct.fields().is_empty() {
        return Err(shredding_err(
            "shredded object struct must have at least one field",
        ));
    }
    let mut seen = HashSet::with_capacity(obj_struct.fields().len());
    let mut fields = Vec::with_capacity(obj_struct.fields().len());
    for (idx, field) in obj_struct.fields().iter().enumerate() {
        let name = field.name().as_str();
        if !seen.insert(name) {
            return Err(shredding_err(format!(
                "duplicate shredded object field `{name}`"
            )));
        }
        let Some(field_struct) = obj_struct.column(idx).as_struct_opt() else {
            return Err(shredding_err(format!(
                "shredded object field `{name}` must be a struct"
            )));
        };
        let node = compile_field_struct(field_struct, depth + 1)?;
        fields.push(ShreddedField {
            name,
            struct_arr: field_struct,
            node,
        });
    }
    Ok(TypedCol::Object {
        arr: obj_struct,
        fields,
    })
}

fn compile_typed(col: &ArrayRef, depth: u16) -> Result<TypedCol<'_>, ArrowError> {
    if depth > VARIANT_DEPTH_MAX {
        return Err(ArrowError::Variant(VariantError::DepthExceeded {
            limit: VARIANT_DEPTH_MAX,
        }));
    }
    let compiled = match col.data_type() {
        DataType::Boolean => TypedCol::Boolean(col.as_boolean()),
        DataType::Int8 => TypedCol::Int8(col.as_primitive::<Int8Type>()),
        DataType::Int16 => TypedCol::Int16(col.as_primitive::<Int16Type>()),
        DataType::Int32 => TypedCol::Int32(col.as_primitive::<Int32Type>()),
        DataType::Int64 => TypedCol::Int64(col.as_primitive::<Int64Type>()),
        DataType::Float32 => TypedCol::Float32(col.as_primitive::<Float32Type>()),
        DataType::Float64 => TypedCol::Float64(col.as_primitive::<Float64Type>()),
        DataType::Date32 => TypedCol::Date32(col.as_primitive::<Date32Type>()),
        DataType::Time64(TimeUnit::Microsecond) => {
            TypedCol::Time64Micros(col.as_primitive::<Time64MicrosecondType>())
        }
        DataType::Timestamp(TimeUnit::Microsecond, tz) => TypedCol::TimestampMicros {
            arr: col.as_primitive::<TimestampMicrosecondType>(),
            has_tz: tz.is_some(),
        },
        DataType::Timestamp(TimeUnit::Nanosecond, tz) => TypedCol::TimestampNanos {
            arr: col.as_primitive::<TimestampNanosecondType>(),
            has_tz: tz.is_some(),
        },
        DataType::Decimal32(p, s)
            if (1..=9).contains(p) && *s >= 0 && (*s).cast_unsigned() <= *p =>
        {
            TypedCol::Decimal32 {
                arr: col.as_primitive::<Decimal32Type>(),
                scale: (*s).cast_unsigned(),
            }
        }
        DataType::Decimal64(p, s)
            if (1..=18).contains(p) && *s >= 0 && (*s).cast_unsigned() <= *p =>
        {
            TypedCol::Decimal64 {
                arr: col.as_primitive::<Decimal64Type>(),
                scale: (*s).cast_unsigned(),
            }
        }
        DataType::Decimal128(p, s)
            if (1..=38).contains(p) && *s >= 0 && (*s).cast_unsigned() <= *p =>
        {
            TypedCol::Decimal128 {
                arr: col.as_primitive::<Decimal128Type>(),
                precision: *p,
                scale: (*s).cast_unsigned(),
            }
        }
        DataType::Binary => TypedCol::Binary(col.as_binary::<i32>()),
        DataType::LargeBinary => TypedCol::LargeBinary(col.as_binary::<i64>()),
        DataType::BinaryView => TypedCol::BinaryView(col.as_binary_view()),
        DataType::Utf8 => TypedCol::Utf8(col.as_string::<i32>()),
        DataType::LargeUtf8 => TypedCol::LargeUtf8(col.as_string::<i64>()),
        DataType::Utf8View => TypedCol::Utf8View(col.as_string_view()),
        DataType::FixedSizeBinary(16) => TypedCol::Uuid(col.as_fixed_size_binary()),
        DataType::List(_) => {
            let list = col.as_list::<i32>();
            let Some(elem_struct) = list.values().as_struct_opt() else {
                return Err(shredding_err("shredded list element must be a struct"));
            };
            let elem_plan = compile_field_struct(elem_struct, depth + 1)?;
            TypedCol::List {
                arr: list,
                elem_struct,
                elem_plan: Box::new(elem_plan),
            }
        }
        DataType::LargeList(_) => {
            let list = col.as_list::<i64>();
            let Some(elem_struct) = list.values().as_struct_opt() else {
                return Err(shredding_err(
                    "shredded large-list element must be a struct",
                ));
            };
            let elem_plan = compile_field_struct(elem_struct, depth + 1)?;
            TypedCol::LargeList {
                arr: list,
                elem_struct,
                elem_plan: Box::new(elem_plan),
            }
        }
        DataType::Struct(_) => compile_shredded_object(col.as_struct(), depth)?,
        other => {
            return Err(ArrowError::UnsupportedType {
                field: "typed_value".to_owned(),
                reason: format!("unsupported shredded variant type: {other}"),
            });
        }
    };
    Ok(compiled)
}

fn compile_field_struct<'a>(
    field_struct: &'a StructArray,
    depth: u16,
) -> Result<ShreddedNode<'a>, ArrowError> {
    if depth > VARIANT_DEPTH_MAX {
        return Err(ArrowError::Variant(VariantError::DepthExceeded {
            limit: VARIANT_DEPTH_MAX,
        }));
    }
    let mut value: Option<BinaryCol<'a>> = None;
    let mut typed: Option<TypedCol<'a>> = None;
    for (idx, field) in field_struct.fields().iter().enumerate() {
        match field.name().as_str() {
            "value" => {
                if value.is_some() {
                    return Err(shredding_err("duplicate `value` field in shredded struct"));
                }
                value = Some(BinaryCol::compile(field_struct.column(idx), "value")?);
            }
            "typed_value" => {
                if typed.is_some() {
                    return Err(shredding_err(
                        "duplicate `typed_value` field in shredded struct",
                    ));
                }
                // Depth was already incremented when entering the parent container (`Object` or
                // `List`), so pass `depth` through without double-counting this level.
                typed = Some(compile_typed(field_struct.column(idx), depth)?);
            }
            other => {
                return Err(shredding_err(format!(
                    "unexpected field `{other}` in shredded variant struct"
                )));
            }
        }
    }
    if value.is_none() && typed.is_none() {
        return Err(shredding_err(
            "shredded variant struct must contain `value` or `typed_value`",
        ));
    }
    Ok(ShreddedNode { value, typed })
}

/// Reconstructs a canonical unshredded Arrow Variant [`StructArray`] (`{ metadata: Binary,
/// value: Binary }`) from an unshredded or shredded Parquet Variant [`StructArray`].
///
/// Validates all shredded schema types, Variant metadata headers, and shredding invariants
/// upfront and per row (rejecting unknown or duplicate top-level/nested fields, conflicting
/// `value`/`typed_value`, non-object `value` paired with shredded object fields, duplicate
/// keys between `value` and shredded fields, and unsupported shredded physical/logical
/// types such as unsigned integers or non-UUID fixed-size binary).
///
/// # Errors
///
/// Returns [`ArrowError::Variant`], [`ArrowError::InvalidVariantShredding`], or
/// [`ArrowError::UnsupportedType`] if the array schema or any row violates the Parquet
/// Variant or Variant Shredding specification.
pub fn unshred_variant_array(array: &StructArray) -> Result<StructArray, ArrowError> {
    let mut metadata_col: Option<BinaryCol<'_>> = None;
    let mut value_col: Option<BinaryCol<'_>> = None;
    let mut typed_col: Option<TypedCol<'_>> = None;

    for (idx, field) in array.fields().iter().enumerate() {
        match field.name().as_str() {
            "metadata" => {
                if metadata_col.is_some() {
                    return Err(shredding_err("duplicate top-level `metadata` field"));
                }
                metadata_col = Some(BinaryCol::compile(array.column(idx), "metadata")?);
            }
            "value" => {
                if value_col.is_some() {
                    return Err(shredding_err("duplicate top-level `value` field"));
                }
                value_col = Some(BinaryCol::compile(array.column(idx), "value")?);
            }
            "typed_value" => {
                if typed_col.is_some() {
                    return Err(shredding_err("duplicate top-level `typed_value` field"));
                }
                typed_col = Some(compile_typed(array.column(idx), 0)?);
            }
            other => {
                return Err(shredding_err(format!(
                    "unexpected top-level field `{other}` in variant struct"
                )));
            }
        }
    }

    let Some(metadata_col) = metadata_col else {
        return Err(shredding_err("missing required top-level `metadata` field"));
    };
    if value_col.is_none() && typed_col.is_none() {
        return Err(shredding_err(
            "top-level variant struct must contain `value` or `typed_value`",
        ));
    }

    let row_count = array.len();
    let mut meta_builder = BinaryBuilder::with_capacity(row_count, row_count * 16);
    let mut val_builder = BinaryBuilder::with_capacity(row_count, row_count * 32);

    if let Some(typed) = typed_col {
        let root = ShreddedNode {
            value: value_col,
            typed: Some(typed),
        };
        let mut variant_builder = VariantBuilder::new();
        let mut encoded_meta = Vec::new();
        let mut encoded_val = Vec::new();

        for row in 0..row_count {
            if array.is_null(row) {
                meta_builder.append_null();
                val_builder.append_null();
                continue;
            }
            let Some(meta_bytes) = metadata_col.get(row) else {
                return Err(shredding_err("null `metadata` on non-null variant row"));
            };
            let meta = VariantMetadata::parse(meta_bytes)?;
            let owned = reconstruct_node(meta, &root, row, 0)?.unwrap_or(OwnedVariant::Null);
            variant_builder.encode(&owned, &mut encoded_meta, &mut encoded_val)?;
            meta_builder.append_value(&encoded_meta);
            val_builder.append_value(&encoded_val);
        }
    } else {
        // Unshredded fast path: validate and pass through without re-encoding.
        let val_col = value_col.ok_or_else(|| shredding_err("missing `value` field"))?;
        for row in 0..row_count {
            if array.is_null(row) {
                meta_builder.append_null();
                val_builder.append_null();
                continue;
            }
            let Some(meta_bytes) = metadata_col.get(row) else {
                return Err(shredding_err("null `metadata` on non-null variant row"));
            };
            let meta = VariantMetadata::parse(meta_bytes)?;
            if let Some(val_bytes) = val_col.get(row) {
                let v = Variant::from_metadata(meta, val_bytes)?;
                v.validate()?;
                meta_builder.append_value(meta.as_bytes());
                val_builder.append_value(val_bytes);
            } else {
                meta_builder.append_value(EMPTY_VARIANT_METADATA);
                val_builder.append_value(VARIANT_NULL_VALUE);
            }
        }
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

fn reconstruct_node(
    meta: VariantMetadata<'_>,
    node: &ShreddedNode<'_>,
    row: usize,
    depth: u16,
) -> Result<Option<OwnedVariant>, ArrowError> {
    if depth > VARIANT_DEPTH_MAX {
        return Err(ArrowError::Variant(VariantError::DepthExceeded {
            limit: VARIANT_DEPTH_MAX,
        }));
    }

    let raw_value = node.value.as_ref().and_then(|col| col.get(row));
    let present_typed = node.typed.as_ref().filter(|col| !col.is_null(row));

    match (raw_value, present_typed) {
        (None, None) => Ok(None),
        (Some(val_bytes), None) => {
            let v = Variant::from_metadata(meta, val_bytes)?;
            let remaining_depth = VARIANT_DEPTH_MAX.saturating_sub(depth);
            Ok(Some(OwnedVariant::from_variant_bounded(
                v,
                remaining_depth,
            )?))
        }
        (val_opt, Some(TypedCol::Object { fields, .. })) => {
            reconstruct_shredded_object(meta, val_opt, fields, row, depth).map(Some)
        }
        (Some(_), Some(_)) => Err(shredding_err(
            "conflicting non-null `value` and non-object `typed_value`",
        )),
        (None, Some(typed)) => reconstruct_typed_non_object(meta, typed, row, depth).map(Some),
    }
}

fn reconstruct_shredded_object(
    meta: VariantMetadata<'_>,
    raw_value: Option<&[u8]>,
    shredded_fields: &[ShreddedField<'_>],
    row: usize,
    depth: u16,
) -> Result<OwnedVariant, ArrowError> {
    let mut entries: Vec<(String, OwnedVariant)> = Vec::new();

    for field in shredded_fields {
        if field.struct_arr.is_null(row) {
            continue;
        }
        if let Some(reconstructed) = reconstruct_node(meta, &field.node, row, depth + 1)? {
            entries.push((field.name.to_owned(), reconstructed));
        }
    }

    if let Some(val_bytes) = raw_value {
        let v = Variant::from_metadata(meta, val_bytes)?;
        let remaining_depth = VARIANT_DEPTH_MAX.saturating_sub(depth);
        v.validate_bounded(remaining_depth)?;
        let VariantValue::Object(obj) = v.decode()? else {
            return Err(shredding_err(
                "non-object `value` paired with shredded object `typed_value`",
            ));
        };
        let child_depth = remaining_depth.saturating_sub(1);
        for entry in obj.iter() {
            let (name, sub_var) = entry?;
            if shredded_fields.iter().any(|f| f.name == name) {
                return Err(shredding_err(format!(
                    "field `{name}` appears in both unshredded `value` and shredded object schema"
                )));
            }
            entries.push((
                name.to_owned(),
                OwnedVariant::from_variant_bounded(sub_var, child_depth)?,
            ));
        }
    }

    Ok(OwnedVariant::Object(entries))
}

fn reconstruct_typed_non_object(
    meta: VariantMetadata<'_>,
    typed: &TypedCol<'_>,
    row: usize,
    depth: u16,
) -> Result<OwnedVariant, ArrowError> {
    let owned = match typed {
        TypedCol::Boolean(a) => OwnedVariant::Boolean(a.value(row)),
        TypedCol::Int8(a) => OwnedVariant::Int8(a.value(row)),
        TypedCol::Int16(a) => OwnedVariant::Int16(a.value(row)),
        TypedCol::Int32(a) => OwnedVariant::Int32(a.value(row)),
        TypedCol::Int64(a) => OwnedVariant::Int64(a.value(row)),
        TypedCol::Float32(a) => OwnedVariant::Float(a.value(row)),
        TypedCol::Float64(a) => OwnedVariant::Double(a.value(row)),
        TypedCol::Date32(a) => OwnedVariant::Date(a.value(row)),
        TypedCol::Time64Micros(a) => OwnedVariant::TimeNtz(a.value(row)),
        TypedCol::TimestampMicros { arr, has_tz } => {
            let v = arr.value(row);
            if *has_tz {
                OwnedVariant::Timestamp(v)
            } else {
                OwnedVariant::TimestampNtz(v)
            }
        }
        TypedCol::TimestampNanos { arr, has_tz } => {
            let v = arr.value(row);
            if *has_tz {
                OwnedVariant::TimestampNanos(v)
            } else {
                OwnedVariant::TimestampNtzNanos(v)
            }
        }
        TypedCol::Decimal32 { arr, scale } => OwnedVariant::Decimal4 {
            value: arr.value(row),
            scale: *scale,
        },
        TypedCol::Decimal64 { arr, scale } => OwnedVariant::Decimal8 {
            value: arr.value(row),
            scale: *scale,
        },
        TypedCol::Decimal128 {
            arr,
            precision,
            scale,
        } => {
            let v = arr.value(row);
            if *precision <= 9 {
                let v32 = i32::try_from(v)
                    .map_err(|_err| shredding_err("decimal value overflows Decimal4"))?;
                OwnedVariant::Decimal4 {
                    value: v32,
                    scale: *scale,
                }
            } else if *precision <= 18 {
                let v64 = i64::try_from(v)
                    .map_err(|_err| shredding_err("decimal value overflows Decimal8"))?;
                OwnedVariant::Decimal8 {
                    value: v64,
                    scale: *scale,
                }
            } else {
                OwnedVariant::Decimal16 {
                    value: v,
                    scale: *scale,
                }
            }
        }
        TypedCol::Binary(a) => OwnedVariant::Binary(a.value(row).to_vec()),
        TypedCol::LargeBinary(a) => OwnedVariant::Binary(a.value(row).to_vec()),
        TypedCol::BinaryView(a) => OwnedVariant::Binary(a.value(row).to_vec()),
        TypedCol::Utf8(a) => OwnedVariant::String(a.value(row).to_owned()),
        TypedCol::LargeUtf8(a) => OwnedVariant::String(a.value(row).to_owned()),
        TypedCol::Utf8View(a) => OwnedVariant::String(a.value(row).to_owned()),
        TypedCol::Uuid(a) => {
            let mut uuid = [0_u8; 16];
            uuid.copy_from_slice(a.value(row));
            OwnedVariant::Uuid(uuid)
        }
        TypedCol::List {
            arr,
            elem_struct,
            elem_plan,
        } => {
            let (start, end) = list_offset_range(arr.value_offsets(), row)?;
            reconstruct_list_elements(meta, elem_struct, elem_plan, start, end, depth)?
        }
        TypedCol::LargeList {
            arr,
            elem_struct,
            elem_plan,
        } => {
            let (start, end) = list_offset_range(arr.value_offsets(), row)?;
            reconstruct_list_elements(meta, elem_struct, elem_plan, start, end, depth)?
        }
        TypedCol::Object { .. } => {
            unreachable!("object typed_value handled by reconstruct_shredded_object")
        }
    };
    Ok(owned)
}

fn list_offset_range<T: Copy>(offsets: &[T], row: usize) -> Result<(usize, usize), ArrowError>
where
    usize: TryFrom<T>,
{
    let start =
        usize::try_from(offsets[row]).map_err(|_err| shredding_err("negative list offset"))?;
    let end =
        usize::try_from(offsets[row + 1]).map_err(|_err| shredding_err("negative list offset"))?;
    Ok((start, end))
}

fn reconstruct_list_elements(
    meta: VariantMetadata<'_>,
    elem_struct: &StructArray,
    elem_plan: &ShreddedNode<'_>,
    start: usize,
    end: usize,
    depth: u16,
) -> Result<OwnedVariant, ArrowError> {
    let mut elems = Vec::with_capacity(end - start);
    for idx in start..end {
        if elem_struct.is_null(idx) {
            elems.push(OwnedVariant::Null);
            continue;
        }
        let elem = reconstruct_node(meta, elem_plan, idx, depth + 1)?.unwrap_or(OwnedVariant::Null);
        elems.push(elem);
    }
    Ok(OwnedVariant::Array(elems))
}
