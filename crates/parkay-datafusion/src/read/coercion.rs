//! Decode-time Arrow schema coercion for `parkay-datafusion`.
//!
//! Aligns a Parquet file's inferred physical Arrow schema towards the `DataFusion` logical
//! table schema before constructing [`ParquetFile`](parkay_arrow::ParquetFile) via
//! [`ArrowReaderOptions::with_schema`](parkay_arrow::ArrowReaderOptions::with_schema) so
//! compatible string/binary/view/dictionary coercions happen directly inside `parkay-arrow`'s
//! column decoders instead of post-decode `arrow::compute::cast` passes.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_schema::{DataType, FieldRef, Fields, Schema};

/// Maximum nested Arrow schema depth traversed during coercion.
const COERCION_DEPTH_MAX: u16 = 256;

/// Applies decode-time type coercions from `file_schema` towards `table_schema`.
///
/// Handles:
/// - `Binary`/`LargeBinary`/`BinaryView` -> `Utf8`/`LargeUtf8`/`Utf8View` (outside `Map` values)
/// - `Utf8`/`LargeUtf8` -> `Utf8View`, `Binary`/`LargeBinary` -> `BinaryView`
/// - `Utf8` <-> `LargeUtf8`, `Binary` <-> `LargeBinary`
/// - Unwrapping `Dictionary(_, V)` -> plain `V` (or view/large string variant) when the
///   table schema expects a non-dictionary type
/// - Promoting plain `V` -> `Dictionary(K, V)` when `preserve_dictionary` is enabled and
///   `K` has at least `Int32` capacity (never narrowing dictionary keys)
///
/// Returns `None` without allocating when no field changes.
pub(crate) fn apply_file_schema_type_coercions(
    table_schema: &Schema,
    file_schema: &Schema,
    preserve_dictionary: bool,
) -> Option<Schema> {
    let fields = coerce_fields_by_name(
        table_schema.fields(),
        file_schema.fields(),
        true,
        preserve_dictionary,
        0,
    )?;
    Some(Schema::new_with_metadata(
        fields,
        file_schema.metadata().clone(),
    ))
}

fn coerce_fields_by_name(
    table_fields: &Fields,
    file_fields: &Fields,
    binary_to_string: bool,
    preserve_dictionary: bool,
    depth: u16,
) -> Option<Fields> {
    if depth >= COERCION_DEPTH_MAX {
        return None;
    }
    let table_types: HashMap<&str, &DataType> = table_fields
        .iter()
        .map(|f| (f.name().as_str(), f.data_type()))
        .collect();

    coerce_fields(file_fields, |_, field| {
        let table_type = table_types.get(field.name().as_str())?;
        coerce_data_type(
            table_type,
            field.data_type(),
            binary_to_string,
            preserve_dictionary,
            depth,
        )
        .map(|new_type| Arc::new(field.as_ref().clone().with_data_type(new_type)))
    })
}

fn coerce_fields(
    file_fields: &Fields,
    mut coerce: impl FnMut(usize, &FieldRef) -> Option<FieldRef>,
) -> Option<Fields> {
    let mut coerced: Option<Vec<FieldRef>> = None;
    for (idx, field) in file_fields.iter().enumerate() {
        match coerce(idx, field) {
            Some(new_field) => coerced
                .get_or_insert_with(|| {
                    let mut fields = Vec::with_capacity(file_fields.len());
                    fields.extend_from_slice(&file_fields[..idx]);
                    fields
                })
                .push(new_field),
            None => {
                if let Some(coerced) = &mut coerced {
                    coerced.push(Arc::clone(field));
                }
            }
        }
    }
    coerced.map(Fields::from)
}

fn is_string_type(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
    )
}

fn is_binary_type(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView
    )
}

fn key_width_is_safe_for_plain_promotion(key: &DataType) -> bool {
    matches!(
        key,
        DataType::Int32 | DataType::Int64 | DataType::UInt32 | DataType::UInt64
    )
}

fn coerce_scalar_byte_array_type(
    table_type: &DataType,
    file_type: &DataType,
    binary_to_string: bool,
) -> Option<DataType> {
    if table_type == file_type {
        return None;
    }
    if is_string_type(table_type) && is_string_type(file_type) {
        return Some(table_type.clone());
    }
    if is_binary_type(table_type) && is_binary_type(file_type) {
        return Some(table_type.clone());
    }
    if binary_to_string && is_string_type(table_type) && is_binary_type(file_type) {
        return Some(table_type.clone());
    }
    None
}

fn coerce_data_type(
    table_type: &DataType,
    file_type: &DataType,
    binary_to_string: bool,
    preserve_dictionary: bool,
    depth: u16,
) -> Option<DataType> {
    if table_type == file_type || depth >= COERCION_DEPTH_MAX {
        return None;
    }

    if let Some(coerced) = coerce_scalar_byte_array_type(table_type, file_type, binary_to_string) {
        return Some(coerced);
    }

    match (table_type, file_type) {
        // Table expects plain string/binary, file preserved dictionary: decode directly into
        // the table's target scalar type instead of decoding a dictionary and casting it.
        (target, DataType::Dictionary(_, file_val))
            if (is_string_type(target) || is_binary_type(target))
                && (target == file_val.as_ref()
                    || coerce_scalar_byte_array_type(target, file_val, binary_to_string)
                        .is_some()) =>
        {
            Some(target.clone())
        }
        // Table expects Dictionary(K, V) with safe key width, file has plain compatible type:
        // only promote when dictionary preservation is explicitly enabled.
        (DataType::Dictionary(table_key, table_val), plain)
            if preserve_dictionary
                && key_width_is_safe_for_plain_promotion(table_key)
                && !matches!(plain, DataType::Dictionary(_, _))
                && (table_val.as_ref() == plain
                    || coerce_scalar_byte_array_type(table_val, plain, binary_to_string)
                        .is_some()) =>
        {
            Some(table_type.clone())
        }
        // Both are Dictionary with same key type: coerce inner value type if compatible.
        (DataType::Dictionary(table_key, table_val), DataType::Dictionary(file_key, file_val))
            if table_key == file_key =>
        {
            let new_val =
                coerce_data_type(table_val, file_val, binary_to_string, false, depth + 1)?;
            Some(DataType::Dictionary(table_key.clone(), Box::new(new_val)))
        }
        (DataType::Struct(t_fields), DataType::Struct(f_fields)) => {
            let new_fields = coerce_fields_by_name(
                t_fields,
                f_fields,
                binary_to_string,
                preserve_dictionary,
                depth + 1,
            )?;
            Some(DataType::Struct(new_fields))
        }
        (
            DataType::List(t_item)
            | DataType::LargeList(t_item)
            | DataType::ListView(t_item)
            | DataType::LargeListView(t_item)
            | DataType::FixedSizeList(t_item, _),
            DataType::List(f_item)
            | DataType::LargeList(f_item)
            | DataType::ListView(f_item)
            | DataType::LargeListView(f_item)
            | DataType::FixedSizeList(f_item, _),
        ) => {
            let new_item_type = coerce_data_type(
                t_item.data_type(),
                f_item.data_type(),
                binary_to_string,
                preserve_dictionary,
                depth + 1,
            )?;
            let new_item = Arc::new(f_item.as_ref().clone().with_data_type(new_item_type));
            Some(rebuild_list_type(file_type, new_item))
        }
        (DataType::Map(t_entries, _), DataType::Map(f_entries, f_sorted)) => {
            let (DataType::Struct(t_kv), DataType::Struct(f_kv)) =
                (t_entries.data_type(), f_entries.data_type())
            else {
                return None;
            };
            if t_kv.len() != 2 || f_kv.len() != 2 {
                return None;
            }
            // Do not reinterpret binary map values as unvalidated UTF-8 strings; leave that
            // to the validating cast path.
            let new_kv = coerce_fields(f_kv, |idx, field| {
                let target_type = t_kv[idx].data_type();
                coerce_data_type(
                    target_type,
                    field.data_type(),
                    false,
                    preserve_dictionary,
                    depth + 1,
                )
                .map(|dt| Arc::new(field.as_ref().clone().with_data_type(dt)))
            })?;
            let new_entries = Arc::new(
                f_entries
                    .as_ref()
                    .clone()
                    .with_data_type(DataType::Struct(new_kv)),
            );
            Some(DataType::Map(new_entries, *f_sorted))
        }
        _ => None,
    }
}

fn rebuild_list_type(original: &DataType, item: FieldRef) -> DataType {
    match original {
        DataType::List(_) => DataType::List(item),
        DataType::LargeList(_) => DataType::LargeList(item),
        DataType::ListView(_) => DataType::ListView(item),
        DataType::LargeListView(_) => DataType::LargeListView(item),
        DataType::FixedSizeList(_, size) => DataType::FixedSizeList(item, *size),
        _ => original.clone(),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_schema::{DataType, Field, Fields, Schema};

    use super::apply_file_schema_type_coercions;

    #[test]
    fn coerces_utf8_to_view_and_binary_to_utf8_and_unwraps_dict() {
        let table = Schema::new(vec![
            Field::new("s", DataType::Utf8View, true),
            Field::new("b", DataType::Utf8View, true),
            Field::new("d", DataType::Utf8View, true),
            Field::new("i", DataType::Int64, false),
        ]);
        let file = Schema::new(vec![
            Field::new("s", DataType::Utf8, true),
            Field::new("b", DataType::Binary, true),
            Field::new(
                "d",
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                true,
            ),
            Field::new("i", DataType::Int32, false),
        ]);

        let coerced = apply_file_schema_type_coercions(&table, &file, false).expect("coerced");
        assert_eq!(coerced.field(0).data_type(), &DataType::Utf8View);
        assert_eq!(coerced.field(1).data_type(), &DataType::Utf8View);
        assert_eq!(coerced.field(2).data_type(), &DataType::Utf8View);
        // Unrelated numeric widening stays untouched for PhysicalExprAdapter CastExpr.
        assert_eq!(coerced.field(3).data_type(), &DataType::Int32);
    }

    #[test]
    fn returns_none_when_schema_already_matches() {
        let schema = Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8View, true),
        ]);
        assert!(apply_file_schema_type_coercions(&schema, &schema, false).is_none());
    }

    #[test]
    fn coerces_nested_struct_and_list_without_reinterpreting_map_binary() {
        let table = Schema::new(vec![
            Field::new(
                "nested",
                DataType::Struct(Fields::from(vec![Field::new(
                    "txt",
                    DataType::Utf8View,
                    true,
                )])),
                true,
            ),
            Field::new(
                "m",
                DataType::Map(
                    Arc::new(Field::new(
                        "entries",
                        DataType::Struct(Fields::from(vec![
                            Field::new("k", DataType::Utf8View, false),
                            Field::new("v", DataType::Utf8View, true),
                        ])),
                        false,
                    )),
                    false,
                ),
                true,
            ),
        ]);
        let file = Schema::new(vec![
            Field::new(
                "nested",
                DataType::Struct(Fields::from(vec![Field::new(
                    "txt",
                    DataType::Binary,
                    true,
                )])),
                true,
            ),
            Field::new(
                "m",
                DataType::Map(
                    Arc::new(Field::new(
                        "entries",
                        DataType::Struct(Fields::from(vec![
                            Field::new("k", DataType::Utf8, false),
                            Field::new("v", DataType::Binary, true),
                        ])),
                        false,
                    )),
                    false,
                ),
                true,
            ),
        ]);

        let coerced = apply_file_schema_type_coercions(&table, &file, false).expect("coerced");
        let DataType::Struct(sf) = coerced.field(0).data_type() else {
            panic!("expected struct");
        };
        assert_eq!(sf[0].data_type(), &DataType::Utf8View);

        let DataType::Map(entries, _) = coerced.field(1).data_type() else {
            panic!("expected map");
        };
        let DataType::Struct(kv) = entries.data_type() else {
            panic!("expected map entries struct");
        };
        // Map key Utf8 -> Utf8View is coerced; map value Binary stays Binary for validating cast.
        assert_eq!(kv[0].data_type(), &DataType::Utf8View);
        assert_eq!(kv[1].data_type(), &DataType::Binary);
    }
}
