//! Zero-copy Arrow [`Array`] to [`parkay::write::ColumnInput`] conversion and iterative
//! Dremel level extraction for nested/masked/sliced Arrow columns.

use arrow_array::cast::AsArray;
use arrow_array::types::{
    Date32Type, Date64Type, Decimal32Type, Decimal64Type, Decimal128Type, Decimal256Type,
    DurationMicrosecondType, DurationMillisecondType, DurationNanosecondType, DurationSecondType,
    Float16Type, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type,
    IntervalDayTimeType, IntervalMonthDayNanoType, IntervalYearMonthType, Time32MillisecondType,
    Time32SecondType, Time64MicrosecondType, Time64NanosecondType, TimestampMicrosecondType,
    TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType, UInt8Type, UInt16Type,
    UInt32Type, UInt64Type,
};
use arrow_array::{Array, ArrayRef, DictionaryArray, RecordBatch, UInt32Array};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, IntervalUnit};
use arrow_select::take::take;
use parkay::write::{
    BitSlice, ColumnInput, ColumnWriter, Compressors, DecimalInputWidth, DictionaryKeyWidth,
    DictionaryValuesInput, NarrowIntInput, ValidityInput, ValuesInput,
};

use crate::ArrowError;
use crate::schema::write::{ContainerStep, LeafValueKind, LeafWritePlan};

/// Reusable scratch buffers shared across leaf writes in one [`super::ArrowPushEncoder`].
#[derive(Debug, Default)]
pub(crate) struct WriteScratch {
    def_levels: Vec<u8>,
    rep_levels: Vec<u8>,
    live_indices: Vec<u32>,
    converted: Vec<u8>,
}

/// Writes one Parquet leaf column from `batch` into `column_writer`.
pub(crate) fn write_leaf_from_batch(
    batch: &RecordBatch,
    plan: &LeafWritePlan,
    column_writer: &mut ColumnWriter,
    compressors: &mut Compressors,
    scratch: &mut WriteScratch,
) -> Result<(), ArrowError> {
    let row_count = batch.num_rows();
    if row_count == 0 {
        return Ok(());
    }
    let root_col = batch.column(plan.root_column);

    if plan.steps.is_empty() {
        return write_flat_leaf(
            root_col.as_ref(),
            plan,
            row_count,
            column_writer,
            compressors,
            scratch,
        );
    }

    write_nested_leaf(
        root_col,
        plan,
        row_count,
        column_writer,
        compressors,
        scratch,
    )
}

fn write_flat_leaf(
    array: &dyn Array,
    plan: &LeafWritePlan,
    row_count: usize,
    column_writer: &mut ColumnWriter,
    compressors: &mut Compressors,
    scratch: &mut WriteScratch,
) -> Result<(), ArrowError> {
    let Ok(row_count_u32) = u32::try_from(row_count) else {
        return Err(ArrowError::InvalidWriteState {
            reason: format!("batch row count {row_count} exceeds u32::MAX"),
        });
    };

    if plan.value_kind == LeafValueKind::Null {
        let input =
            ColumnInput::nullable(ValuesInput::AllNull, ValidityInput::AllNull, row_count_u32);
        column_writer.write_batch(input, compressors)?;
        return Ok(());
    }

    if plan.def_max == 0 && array.null_count() > 0 {
        return Err(ArrowError::Write(
            parkay::errors::WriteError::UnexpectedValidity,
        ));
    }
    let validity = validity_from_nulls(array.nulls(), array.len())?;

    if plan.is_dictionary {
        return write_flat_dictionary(
            array,
            plan,
            validity,
            row_count_u32,
            column_writer,
            compressors,
            &mut scratch.converted,
        );
    }

    write_flat_non_dict(
        array,
        plan,
        validity,
        row_count_u32,
        None,
        None,
        column_writer,
        compressors,
        &mut scratch.converted,
    )
}

fn with_byte_view_buffers(
    data_buffers: &[arrow_buffer::Buffer],
    f: impl FnOnce(&[&[u8]]) -> Result<(), ArrowError>,
) -> Result<(), ArrowError> {
    if data_buffers.len() <= 16 {
        let mut stack: [&[u8]; 16] = [&[]; 16];
        for (dst, buf) in stack.iter_mut().zip(data_buffers) {
            *dst = buf.as_slice();
        }
        f(&stack[..data_buffers.len()])
    } else {
        let heap: Vec<&[u8]> = data_buffers
            .iter()
            .map(arrow_buffer::Buffer::as_slice)
            .collect();
        f(&heap)
    }
}

fn build_column_input<'a>(
    values: ValuesInput<'a>,
    validity: ValidityInput<'a>,
    def_max: u8,
    row_count_u32: u32,
    nested_defs: Option<&'a [u8]>,
    nested_reps: Option<&'a [u8]>,
) -> ColumnInput<'a> {
    if let Some(defs) = nested_defs {
        ColumnInput::nested(values, defs, nested_reps, row_count_u32)
    } else if def_max == 0 {
        ColumnInput::required(values, row_count_u32)
    } else {
        ColumnInput::nullable(values, validity, row_count_u32)
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "internal helper dispatching all Arrow non-dictionary leaf types into ColumnInput"
)]
fn write_flat_non_dict(
    array: &dyn Array,
    plan: &LeafWritePlan,
    validity: ValidityInput<'_>,
    row_count_u32: u32,
    nested_defs: Option<&[u8]>,
    nested_reps: Option<&[u8]>,
    column_writer: &mut ColumnWriter,
    compressors: &mut Compressors,
    converted: &mut Vec<u8>,
) -> Result<(), ArrowError> {
    macro_rules! make_input {
        ($values:expr) => {
            build_column_input(
                $values,
                validity,
                plan.def_max,
                row_count_u32,
                nested_defs,
                nested_reps,
            )
        };
    }

    match plan.value_kind {
        LeafValueKind::Null => {
            let input = make_input!(ValuesInput::AllNull);
            column_writer.write_batch(input, compressors)?;
        }
        LeafValueKind::Boolean => {
            let arr = array.as_boolean();
            let bits = arr.values();
            let bit_slice = BitSlice::new(bits.inner().as_slice(), bits.offset(), bits.len())?;
            column_writer.write_batch(make_input!(ValuesInput::Bitmap(bit_slice)), compressors)?;
        }
        LeafValueKind::NarrowInt8 => {
            let bytes = array.as_primitive::<Int8Type>().values().inner().as_slice();
            let values = ValuesInput::NarrowInt {
                values: bytes,
                width: NarrowIntInput::I8,
            };
            column_writer.write_batch(make_input!(values), compressors)?;
        }
        LeafValueKind::NarrowUInt8 => {
            let bytes = array
                .as_primitive::<UInt8Type>()
                .values()
                .inner()
                .as_slice();
            let values = ValuesInput::NarrowInt {
                values: bytes,
                width: NarrowIntInput::U8,
            };
            column_writer.write_batch(make_input!(values), compressors)?;
        }
        LeafValueKind::NarrowInt16 => {
            let bytes = array
                .as_primitive::<Int16Type>()
                .values()
                .inner()
                .as_slice();
            let values = ValuesInput::NarrowInt {
                values: bytes,
                width: NarrowIntInput::I16,
            };
            column_writer.write_batch(make_input!(values), compressors)?;
        }
        LeafValueKind::NarrowUInt16 => {
            let bytes = array
                .as_primitive::<UInt16Type>()
                .values()
                .inner()
                .as_slice();
            let values = ValuesInput::NarrowInt {
                values: bytes,
                width: NarrowIntInput::U16,
            };
            column_writer.write_batch(make_input!(values), compressors)?;
        }
        LeafValueKind::Fixed(value_size) => {
            let bytes = fixed_bytes_slice(array, value_size, &plan.path)?;
            let values = ValuesInput::Fixed {
                values: bytes,
                value_size,
            };
            column_writer.write_batch(make_input!(values), compressors)?;
        }
        LeafValueKind::Decimal128 => {
            let bytes = array
                .as_primitive::<Decimal128Type>()
                .values()
                .inner()
                .as_slice();
            let values = ValuesInput::Decimal {
                values: bytes,
                input_width: DecimalInputWidth::Decimal128,
            };
            column_writer.write_batch(make_input!(values), compressors)?;
        }
        LeafValueKind::Decimal256 => {
            let bytes = array
                .as_primitive::<Decimal256Type>()
                .values()
                .inner()
                .as_slice();
            let values = ValuesInput::Decimal {
                values: bytes,
                input_width: DecimalInputWidth::Decimal256,
            };
            column_writer.write_batch(make_input!(values), compressors)?;
        }
        LeafValueKind::ByteArray32 { is_utf8 } => {
            let (values_bytes, offsets_bytes) = if is_utf8 {
                let arr = array.as_string::<i32>();
                (arr.value_data(), arr.offsets().inner().inner().as_slice())
            } else {
                let arr = array.as_binary::<i32>();
                (arr.value_data(), arr.offsets().inner().inner().as_slice())
            };
            let values = ValuesInput::ByteArray32 {
                values: values_bytes,
                offsets: offsets_bytes,
            };
            column_writer.write_batch(make_input!(values), compressors)?;
        }
        LeafValueKind::ByteArray64 { is_utf8 } => {
            let (values_bytes, offsets_bytes) = if is_utf8 {
                let arr = array.as_string::<i64>();
                (arr.value_data(), arr.offsets().inner().inner().as_slice())
            } else {
                let arr = array.as_binary::<i64>();
                (arr.value_data(), arr.offsets().inner().inner().as_slice())
            };
            let values = ValuesInput::ByteArray64 {
                values: values_bytes,
                offsets: offsets_bytes,
            };
            column_writer.write_batch(make_input!(values), compressors)?;
        }
        LeafValueKind::ByteView { is_utf8 } => {
            let (views_bytes, data_buffers): (&[u8], &[arrow_buffer::Buffer]) = if is_utf8 {
                let arr = array.as_string_view();
                (arr.views().inner().as_slice(), arr.data_buffers())
            } else {
                let arr = array.as_binary_view();
                (arr.views().inner().as_slice(), arr.data_buffers())
            };
            with_byte_view_buffers(data_buffers, |buffers| {
                let values = ValuesInput::ByteView {
                    views: views_bytes,
                    buffers,
                };
                column_writer.write_batch(make_input!(values), compressors)?;
                Ok(())
            })?;
        }
        LeafValueKind::Date64ToDate32 => {
            let mask = slot_mask_for_leaf(nested_defs, plan);
            convert_date64(array, mask, &plan.path, converted)?;
            let values = ValuesInput::Fixed {
                values: converted,
                value_size: 4,
            };
            column_writer.write_batch(make_input!(values), compressors)?;
        }
        LeafValueKind::Time32SecondToMillis => {
            let mask = slot_mask_for_leaf(nested_defs, plan);
            convert_time32_seconds(array, mask, &plan.path, converted)?;
            let values = ValuesInput::Fixed {
                values: converted,
                value_size: 4,
            };
            column_writer.write_batch(make_input!(values), compressors)?;
        }
        LeafValueKind::TimestampSecondToMillis => {
            let mask = slot_mask_for_leaf(nested_defs, plan);
            convert_timestamp_seconds(array, mask, &plan.path, converted)?;
            let values = ValuesInput::Fixed {
                values: converted,
                value_size: 8,
            };
            column_writer.write_batch(make_input!(values), compressors)?;
        }
        LeafValueKind::Interval(unit) => {
            let mask = slot_mask_for_leaf(nested_defs, plan);
            convert_interval(array, unit, mask, &plan.path, converted)?;
            let values = ValuesInput::Fixed {
                values: converted,
                value_size: 12,
            };
            column_writer.write_batch(make_input!(values), compressors)?;
        }
    }
    Ok(())
}

fn write_flat_dictionary(
    array: &dyn Array,
    plan: &LeafWritePlan,
    validity: ValidityInput<'_>,
    row_count_u32: u32,
    column_writer: &mut ColumnWriter,
    compressors: &mut Compressors,
    converted: &mut Vec<u8>,
) -> Result<(), ArrowError> {
    write_dictionary_dispatch(
        array,
        plan,
        validity,
        row_count_u32,
        None,
        None,
        column_writer,
        compressors,
        converted,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper dispatching all 8 Arrow DictionaryArray key types"
)]
fn write_dictionary_dispatch(
    array: &dyn Array,
    plan: &LeafWritePlan,
    validity: ValidityInput<'_>,
    row_count_u32: u32,
    nested_defs: Option<&[u8]>,
    nested_reps: Option<&[u8]>,
    column_writer: &mut ColumnWriter,
    compressors: &mut Compressors,
    converted: &mut Vec<u8>,
) -> Result<(), ArrowError> {
    let DataType::Dictionary(key_dt, _) = array.data_type() else {
        return Err(ArrowError::SchemaMismatch {
            reason: format!(
                "expected Dictionary array for column `{}`, got {}",
                plan.path,
                array.data_type()
            ),
        });
    };

    macro_rules! dispatch_key {
        ($key_ty:ty, $width:expr) => {{
            let dict_arr = array
                .as_any()
                .downcast_ref::<DictionaryArray<$key_ty>>()
                .ok_or_else(|| ArrowError::SchemaMismatch {
                    reason: format!("failed to downcast DictionaryArray for `{}`", plan.path),
                })?;
            write_typed_dictionary(
                dict_arr.keys().values().inner().as_slice(),
                $width,
                dict_arr.values().as_ref(),
                dict_arr.len(),
                dict_arr.nulls(),
                plan,
                validity,
                row_count_u32,
                nested_defs,
                nested_reps,
                column_writer,
                compressors,
                converted,
            )
        }};
    }

    match key_dt.as_ref() {
        DataType::Int8 => dispatch_key!(Int8Type, DictionaryKeyWidth::I8),
        DataType::UInt8 => dispatch_key!(UInt8Type, DictionaryKeyWidth::U8),
        DataType::Int16 => dispatch_key!(Int16Type, DictionaryKeyWidth::I16),
        DataType::UInt16 => dispatch_key!(UInt16Type, DictionaryKeyWidth::U16),
        DataType::Int32 => dispatch_key!(Int32Type, DictionaryKeyWidth::I32),
        DataType::UInt32 => dispatch_key!(UInt32Type, DictionaryKeyWidth::U32),
        DataType::Int64 => dispatch_key!(Int64Type, DictionaryKeyWidth::I64),
        DataType::UInt64 => dispatch_key!(UInt64Type, DictionaryKeyWidth::U64),
        other => Err(ArrowError::IncompatibleSchema {
            field: plan.path.clone(),
            arrow_type: other.clone(),
            reason: format!("unsupported dictionary key type {other}"),
        }),
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "internal helper writing dictionary-encoded Arrow leaf with zero-copy or converted values"
)]
fn write_typed_dictionary(
    keys_bytes: &[u8],
    key_width: DictionaryKeyWidth,
    dict_values: &dyn Array,
    slot_count: usize,
    slot_nulls: Option<&NullBuffer>,
    plan: &LeafWritePlan,
    validity: ValidityInput<'_>,
    row_count_u32: u32,
    nested_defs: Option<&[u8]>,
    nested_reps: Option<&[u8]>,
    column_writer: &mut ColumnWriter,
    compressors: &mut Compressors,
    converted: &mut Vec<u8>,
) -> Result<(), ArrowError> {
    let Ok(dict_len) = u32::try_from(dict_values.len()) else {
        return Err(ArrowError::InvalidWriteState {
            reason: format!(
                "dictionary value count {} exceeds u32::MAX for `{}`",
                dict_values.len(),
                plan.path
            ),
        });
    };

    // Empty dictionary: valid only when every key slot is null (or 0 live slots).
    if dict_len == 0 {
        let all_slots_null =
            slot_count == 0 || slot_nulls.is_some_and(|n| n.null_count() == slot_count);
        if all_slots_null {
            if let Some(defs) = nested_defs {
                // Every entry has def < def_max (no live non-null values); pass zero-len Fixed/AllNull.
                let input =
                    ColumnInput::nested(ValuesInput::AllNull, defs, nested_reps, row_count_u32);
                column_writer.write_batch(input, compressors)?;
                return Ok(());
            }
            if plan.def_max > 0 {
                let input = ColumnInput::nullable(
                    ValuesInput::AllNull,
                    ValidityInput::AllNull,
                    row_count_u32,
                );
                column_writer.write_batch(input, compressors)?;
                return Ok(());
            }
        }
    }

    let dict_validity = validity_from_nulls(dict_values.nulls(), dict_values.len())?;

    let emit_dict = |dict_val_input: ValuesInput<'_>,
                     writer: &mut ColumnWriter,
                     comps: &mut Compressors|
     -> Result<(), ArrowError> {
        let dictionary = DictionaryValuesInput::new(&dict_val_input, dict_validity, dict_len);
        let values = ValuesInput::Dictionary {
            keys: keys_bytes,
            key_width,
            dictionary,
        };
        let input = if let Some(defs) = nested_defs {
            ColumnInput::nested(values, defs, nested_reps, row_count_u32)
        } else if plan.def_max == 0 {
            ColumnInput::required(values, row_count_u32)
        } else {
            ColumnInput::nullable(values, validity, row_count_u32)
        };
        writer.write_batch(input, comps)?;
        Ok(())
    };

    match plan.value_kind {
        LeafValueKind::Boolean => {
            let arr = dict_values.as_boolean();
            let bits = arr.values();
            let bit_slice = BitSlice::new(bits.inner().as_slice(), bits.offset(), bits.len())?;
            emit_dict(ValuesInput::Bitmap(bit_slice), column_writer, compressors)
        }
        LeafValueKind::NarrowInt8 => emit_dict(
            ValuesInput::NarrowInt {
                values: dict_values
                    .as_primitive::<Int8Type>()
                    .values()
                    .inner()
                    .as_slice(),
                width: NarrowIntInput::I8,
            },
            column_writer,
            compressors,
        ),
        LeafValueKind::NarrowUInt8 => emit_dict(
            ValuesInput::NarrowInt {
                values: dict_values
                    .as_primitive::<UInt8Type>()
                    .values()
                    .inner()
                    .as_slice(),
                width: NarrowIntInput::U8,
            },
            column_writer,
            compressors,
        ),
        LeafValueKind::NarrowInt16 => emit_dict(
            ValuesInput::NarrowInt {
                values: dict_values
                    .as_primitive::<Int16Type>()
                    .values()
                    .inner()
                    .as_slice(),
                width: NarrowIntInput::I16,
            },
            column_writer,
            compressors,
        ),
        LeafValueKind::NarrowUInt16 => emit_dict(
            ValuesInput::NarrowInt {
                values: dict_values
                    .as_primitive::<UInt16Type>()
                    .values()
                    .inner()
                    .as_slice(),
                width: NarrowIntInput::U16,
            },
            column_writer,
            compressors,
        ),
        LeafValueKind::Fixed(value_size) => {
            let bytes = fixed_bytes_slice(dict_values, value_size, &plan.path)?;
            emit_dict(
                ValuesInput::Fixed {
                    values: bytes,
                    value_size,
                },
                column_writer,
                compressors,
            )
        }
        LeafValueKind::Decimal128 => emit_dict(
            ValuesInput::Decimal {
                values: dict_values
                    .as_primitive::<Decimal128Type>()
                    .values()
                    .inner()
                    .as_slice(),
                input_width: DecimalInputWidth::Decimal128,
            },
            column_writer,
            compressors,
        ),
        LeafValueKind::Decimal256 => emit_dict(
            ValuesInput::Decimal {
                values: dict_values
                    .as_primitive::<Decimal256Type>()
                    .values()
                    .inner()
                    .as_slice(),
                input_width: DecimalInputWidth::Decimal256,
            },
            column_writer,
            compressors,
        ),
        LeafValueKind::ByteArray32 { is_utf8 } => {
            let (values_bytes, offsets_bytes) = if is_utf8 {
                let arr = dict_values.as_string::<i32>();
                (arr.value_data(), arr.offsets().inner().inner().as_slice())
            } else {
                let arr = dict_values.as_binary::<i32>();
                (arr.value_data(), arr.offsets().inner().inner().as_slice())
            };
            emit_dict(
                ValuesInput::ByteArray32 {
                    values: values_bytes,
                    offsets: offsets_bytes,
                },
                column_writer,
                compressors,
            )
        }
        LeafValueKind::ByteArray64 { is_utf8 } => {
            let (values_bytes, offsets_bytes) = if is_utf8 {
                let arr = dict_values.as_string::<i64>();
                (arr.value_data(), arr.offsets().inner().inner().as_slice())
            } else {
                let arr = dict_values.as_binary::<i64>();
                (arr.value_data(), arr.offsets().inner().inner().as_slice())
            };
            emit_dict(
                ValuesInput::ByteArray64 {
                    values: values_bytes,
                    offsets: offsets_bytes,
                },
                column_writer,
                compressors,
            )
        }
        LeafValueKind::ByteView { is_utf8 } => {
            let (views_bytes, data_buffers): (&[u8], &[arrow_buffer::Buffer]) = if is_utf8 {
                let arr = dict_values.as_string_view();
                (arr.views().inner().as_slice(), arr.data_buffers())
            } else {
                let arr = dict_values.as_binary_view();
                (arr.views().inner().as_slice(), arr.data_buffers())
            };
            with_byte_view_buffers(data_buffers, |buffers| {
                emit_dict(
                    ValuesInput::ByteView {
                        views: views_bytes,
                        buffers,
                    },
                    column_writer,
                    compressors,
                )
            })
        }
        LeafValueKind::Date64ToDate32 => {
            let ref_bits = referenced_dict_slots(
                keys_bytes,
                key_width,
                slot_count,
                dict_len,
                slot_nulls,
                nested_defs,
                plan,
            );
            convert_date64(
                dict_values,
                SlotMask::ReferencedBitmap(&ref_bits),
                &plan.path,
                converted,
            )?;
            emit_dict(
                ValuesInput::Fixed {
                    values: converted,
                    value_size: 4,
                },
                column_writer,
                compressors,
            )
        }
        LeafValueKind::Time32SecondToMillis => {
            let ref_bits = referenced_dict_slots(
                keys_bytes,
                key_width,
                slot_count,
                dict_len,
                slot_nulls,
                nested_defs,
                plan,
            );
            convert_time32_seconds(
                dict_values,
                SlotMask::ReferencedBitmap(&ref_bits),
                &plan.path,
                converted,
            )?;
            emit_dict(
                ValuesInput::Fixed {
                    values: converted,
                    value_size: 4,
                },
                column_writer,
                compressors,
            )
        }
        LeafValueKind::TimestampSecondToMillis => {
            let ref_bits = referenced_dict_slots(
                keys_bytes,
                key_width,
                slot_count,
                dict_len,
                slot_nulls,
                nested_defs,
                plan,
            );
            convert_timestamp_seconds(
                dict_values,
                SlotMask::ReferencedBitmap(&ref_bits),
                &plan.path,
                converted,
            )?;
            emit_dict(
                ValuesInput::Fixed {
                    values: converted,
                    value_size: 8,
                },
                column_writer,
                compressors,
            )
        }
        LeafValueKind::Interval(unit) => {
            let ref_bits = referenced_dict_slots(
                keys_bytes,
                key_width,
                slot_count,
                dict_len,
                slot_nulls,
                nested_defs,
                plan,
            );
            convert_interval(
                dict_values,
                unit,
                SlotMask::ReferencedBitmap(&ref_bits),
                &plan.path,
                converted,
            )?;
            emit_dict(
                ValuesInput::Fixed {
                    values: converted,
                    value_size: 12,
                },
                column_writer,
                compressors,
            )
        }
        LeafValueKind::Null => {
            let input = if let Some(defs) = nested_defs {
                ColumnInput::nested(ValuesInput::AllNull, defs, nested_reps, row_count_u32)
            } else {
                ColumnInput::nullable(ValuesInput::AllNull, ValidityInput::AllNull, row_count_u32)
            };
            column_writer.write_batch(input, compressors)?;
            Ok(())
        }
    }
}

/// Pre-downcast container step avoiding `&dyn Array` virtual calls and `Any::downcast_ref`
/// inside per-row Dremel extraction loops.
enum ResolvedStep<'a> {
    Struct {
        nulls: Option<&'a NullBuffer>,
        is_nullable: bool,
    },
    List32 {
        offsets: &'a [i32],
        nulls: Option<&'a NullBuffer>,
        is_nullable: bool,
    },
    List64 {
        offsets: &'a [i64],
        nulls: Option<&'a NullBuffer>,
        is_nullable: bool,
    },
    FixedSizeList {
        size: usize,
        base_offset: usize,
        nulls: Option<&'a NullBuffer>,
        is_nullable: bool,
    },
    ListView32 {
        offsets: &'a [i32],
        sizes: &'a [i32],
        nulls: Option<&'a NullBuffer>,
        is_nullable: bool,
    },
    ListView64 {
        offsets: &'a [i64],
        sizes: &'a [i64],
        nulls: Option<&'a NullBuffer>,
        is_nullable: bool,
    },
    Map {
        offsets: &'a [i32],
        nulls: Option<&'a NullBuffer>,
        is_nullable: bool,
    },
}

/// Tracks live leaf slot indices without writing to `Vec<u32>` on the common contiguous path.
struct LiveSlots<'a> {
    contiguous: bool,
    start: usize,
    len: usize,
    scattered: &'a mut Vec<u32>,
}

impl<'a> LiveSlots<'a> {
    fn new(scattered: &'a mut Vec<u32>) -> Self {
        scattered.clear();
        Self {
            contiguous: true,
            start: 0,
            len: 0,
            scattered,
        }
    }

    #[inline]
    fn push(&mut self, idx: usize) -> Result<(), ArrowError> {
        if self.contiguous {
            if self.len == 0 {
                self.start = idx;
                self.len = 1;
                return Ok(());
            }
            if idx == self.start + self.len {
                self.len += 1;
                return Ok(());
            }
            // Transition lazily from contiguous range to scattered index vector.
            self.contiguous = false;
            self.scattered.reserve(self.len + 1);
            for prev in self.start..self.start + self.len {
                let Ok(prev_u32) = u32::try_from(prev) else {
                    return Err(ArrowError::InvalidWriteState {
                        reason: format!("leaf index {prev} exceeds u32::MAX"),
                    });
                };
                self.scattered.push(prev_u32);
            }
        }
        let Ok(idx_u32) = u32::try_from(idx) else {
            return Err(ArrowError::InvalidWriteState {
                reason: format!("leaf index {idx} exceeds u32::MAX"),
            });
        };
        self.scattered.push(idx_u32);
        self.len += 1;
        Ok(())
    }

    #[inline]
    fn push_range(&mut self, start: usize, end: usize) -> Result<(), ArrowError> {
        let count = end - start;
        if count == 0 {
            return Ok(());
        }
        if self.contiguous {
            if self.len == 0 {
                self.start = start;
                self.len = count;
                return Ok(());
            }
            if start == self.start + self.len {
                self.len += count;
                return Ok(());
            }
        }
        for idx in start..end {
            self.push(idx)?;
        }
        Ok(())
    }
}

struct ExtractCtx<'a> {
    steps: &'a [ResolvedStep<'a>],
    leaf_nulls: Option<&'a NullBuffer>,
    leaf_is_optional: bool,
    leaf_is_null_type: bool,
    leaf_slot_def_min: u8,
    need_reps: bool,
    path: &'a str,
    def_levels: &'a mut Vec<u8>,
    rep_levels: &'a mut Vec<u8>,
    live: LiveSlots<'a>,
}

impl ExtractCtx<'_> {
    /// Recursively extracts Dremel levels and live slot indices across `start..end` at
    /// `depth`. Recursion depth is strictly bounded by `steps.len() <= SCHEMA_DEPTH_MAX (255)`.
    #[expect(
        clippy::too_many_lines,
        reason = "bounded recursive Dremel extractor across all 7 Arrow container step variants"
    )]
    fn walk_range(
        &mut self,
        depth: usize,
        start: usize,
        end: usize,
        first_rep: u8,
        repeat_rep: u8,
        def_before: u8,
    ) -> Result<(), ArrowError> {
        if start >= end {
            return Ok(());
        }

        // Collapse contiguous non-null `Struct` steps with zero recursion overhead.
        let mut cur_depth = depth;
        let mut cur_def = def_before;
        while let Some(ResolvedStep::Struct {
            nulls: None,
            is_nullable,
        }) = self.steps.get(cur_depth)
        {
            cur_def += u8::from(*is_nullable);
            cur_depth += 1;
        }

        if cur_depth == self.steps.len() {
            return self.emit_leaf_range(start, end, first_rep, repeat_rep, cur_def);
        }

        let path = self.path;
        match self.steps[cur_depth] {
            ResolvedStep::Struct { nulls, is_nullable } => {
                let child_def = cur_def + u8::from(is_nullable);
                let mut rep = first_rep;
                for idx in start..end {
                    if nulls.is_some_and(|n| n.is_null(idx)) {
                        if !is_nullable {
                            return Err(ArrowError::Write(
                                parkay::errors::WriteError::UnexpectedValidity,
                            ));
                        }
                        if cur_def >= self.leaf_slot_def_min {
                            self.live.push(idx)?;
                        }
                        self.def_levels.push(cur_def);
                        if self.need_reps {
                            self.rep_levels.push(rep);
                        }
                    } else {
                        self.walk_range(cur_depth + 1, idx, idx + 1, rep, repeat_rep, child_def)?;
                    }
                    rep = repeat_rep;
                }
                Ok(())
            }
            ResolvedStep::List32 {
                offsets,
                nulls,
                is_nullable,
            }
            | ResolvedStep::Map {
                offsets,
                nulls,
                is_nullable,
            } => self.walk_repeated(
                cur_depth,
                start,
                end,
                first_rep,
                repeat_rep,
                cur_def,
                nulls,
                is_nullable,
                |idx| {
                    Ok((
                        checked_offset_usize(offsets[idx], "List offset", path)?,
                        checked_offset_usize(offsets[idx + 1], "List offset", path)?,
                    ))
                },
            ),
            ResolvedStep::List64 {
                offsets,
                nulls,
                is_nullable,
            } => self.walk_repeated(
                cur_depth,
                start,
                end,
                first_rep,
                repeat_rep,
                cur_def,
                nulls,
                is_nullable,
                |idx| {
                    Ok((
                        checked_offset_usize(offsets[idx], "LargeList offset", path)?,
                        checked_offset_usize(offsets[idx + 1], "LargeList offset", path)?,
                    ))
                },
            ),
            ResolvedStep::FixedSizeList {
                size,
                base_offset,
                nulls,
                is_nullable,
            } => self.walk_repeated(
                cur_depth,
                start,
                end,
                first_rep,
                repeat_rep,
                cur_def,
                nulls,
                is_nullable,
                |idx| {
                    let c_start = base_offset + idx * size;
                    Ok((c_start, c_start + size))
                },
            ),
            ResolvedStep::ListView32 {
                offsets,
                sizes,
                nulls,
                is_nullable,
            } => self.walk_repeated(
                cur_depth,
                start,
                end,
                first_rep,
                repeat_rep,
                cur_def,
                nulls,
                is_nullable,
                |idx| {
                    let c_start = checked_offset_usize(offsets[idx], "ListView offset", path)?;
                    let len = checked_offset_usize(sizes[idx], "ListView size", path)?;
                    Ok((c_start, c_start + len))
                },
            ),
            ResolvedStep::ListView64 {
                offsets,
                sizes,
                nulls,
                is_nullable,
            } => self.walk_repeated(
                cur_depth,
                start,
                end,
                first_rep,
                repeat_rep,
                cur_def,
                nulls,
                is_nullable,
                |idx| {
                    let c_start = checked_offset_usize(offsets[idx], "LargeListView offset", path)?;
                    let len = checked_offset_usize(sizes[idx], "LargeListView size", path)?;
                    Ok((c_start, c_start + len))
                },
            ),
        }
    }

    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "monomorphized repeated-container loop sharing Dremel level emission"
    )]
    fn walk_repeated(
        &mut self,
        cur_depth: usize,
        start: usize,
        end: usize,
        first_rep: u8,
        repeat_rep: u8,
        cur_def: u8,
        nulls: Option<&NullBuffer>,
        is_nullable: bool,
        mut child_range: impl FnMut(usize) -> Result<(usize, usize), ArrowError>,
    ) -> Result<(), ArrowError> {
        let empty_def = cur_def + u8::from(is_nullable);
        let elem_def = empty_def + 1;
        let child_rep = repeat_rep + 1;
        let mut rep = first_rep;
        for idx in start..end {
            if nulls.is_some_and(|n| n.is_null(idx)) {
                if !is_nullable {
                    return Err(ArrowError::Write(
                        parkay::errors::WriteError::UnexpectedValidity,
                    ));
                }
                self.def_levels.push(cur_def);
                if self.need_reps {
                    self.rep_levels.push(rep);
                }
            } else {
                let (c_start, c_end) = child_range(idx)?;
                if c_start == c_end {
                    self.def_levels.push(empty_def);
                    if self.need_reps {
                        self.rep_levels.push(rep);
                    }
                } else {
                    self.walk_range(cur_depth + 1, c_start, c_end, rep, child_rep, elem_def)?;
                }
            }
            rep = repeat_rep;
        }
        Ok(())
    }

    #[inline]
    fn emit_leaf_range(
        &mut self,
        start: usize,
        end: usize,
        first_rep: u8,
        repeat_rep: u8,
        def_before: u8,
    ) -> Result<(), ArrowError> {
        let count = end - start;
        self.live.push_range(start, end)?;

        if self.need_reps {
            self.rep_levels.push(first_rep);
            if count > 1 {
                self.rep_levels
                    .resize(self.rep_levels.len() + count - 1, repeat_rep);
            }
        }

        if self.leaf_is_null_type {
            self.def_levels
                .resize(self.def_levels.len() + count, def_before);
            return Ok(());
        }

        let present_def = def_before + u8::from(self.leaf_is_optional);
        let Some(nulls) = self.leaf_nulls else {
            self.def_levels
                .resize(self.def_levels.len() + count, present_def);
            return Ok(());
        };

        if !self.leaf_is_optional {
            for idx in start..end {
                if nulls.is_null(idx) {
                    return Err(ArrowError::Write(
                        parkay::errors::WriteError::UnexpectedValidity,
                    ));
                }
            }
            self.def_levels
                .resize(self.def_levels.len() + count, def_before);
            return Ok(());
        }

        self.def_levels.reserve(count);
        for idx in start..end {
            self.def_levels
                .push(def_before + u8::from(nulls.is_valid(idx)));
        }
        Ok(())
    }
}

fn non_empty_nulls(nulls: Option<&NullBuffer>) -> Option<&NullBuffer> {
    nulls.filter(|n| n.null_count() > 0)
}

#[expect(
    clippy::too_many_lines,
    reason = "exhaustive pre-downcast dispatch over all 7 Arrow container step variants"
)]
fn resolve_step<'a>(
    container: &'a dyn Array,
    step: &ContainerStep,
    path: &str,
) -> Result<(ResolvedStep<'a>, &'a ArrayRef), ArrowError> {
    match *step {
        ContainerStep::Struct {
            field_index,
            is_nullable,
        } => {
            let s = container
                .as_struct_opt()
                .ok_or_else(|| ArrowError::SchemaMismatch {
                    reason: format!("expected StructArray along `{path}`"),
                })?;
            Ok((
                ResolvedStep::Struct {
                    nulls: non_empty_nulls(s.nulls()),
                    is_nullable,
                },
                s.column(field_index),
            ))
        }
        ContainerStep::List { is_nullable } => {
            let l = container
                .as_list_opt::<i32>()
                .ok_or_else(|| ArrowError::SchemaMismatch {
                    reason: format!("expected ListArray along `{path}`"),
                })?;
            Ok((
                ResolvedStep::List32 {
                    offsets: l.value_offsets(),
                    nulls: non_empty_nulls(l.nulls()),
                    is_nullable,
                },
                l.values(),
            ))
        }
        ContainerStep::LargeList { is_nullable } => {
            let l = container
                .as_list_opt::<i64>()
                .ok_or_else(|| ArrowError::SchemaMismatch {
                    reason: format!("expected LargeListArray along `{path}`"),
                })?;
            Ok((
                ResolvedStep::List64 {
                    offsets: l.value_offsets(),
                    nulls: non_empty_nulls(l.nulls()),
                    is_nullable,
                },
                l.values(),
            ))
        }
        ContainerStep::FixedSizeList { size, is_nullable } => {
            let l =
                container
                    .as_fixed_size_list_opt()
                    .ok_or_else(|| ArrowError::SchemaMismatch {
                        reason: format!("expected FixedSizeListArray along `{path}`"),
                    })?;
            Ok((
                ResolvedStep::FixedSizeList {
                    size,
                    base_offset: l.offset() * size,
                    nulls: non_empty_nulls(l.nulls()),
                    is_nullable,
                },
                l.values(),
            ))
        }
        ContainerStep::ListView { is_nullable } => {
            let l =
                container
                    .as_list_view_opt::<i32>()
                    .ok_or_else(|| ArrowError::SchemaMismatch {
                        reason: format!("expected ListViewArray along `{path}`"),
                    })?;
            Ok((
                ResolvedStep::ListView32 {
                    offsets: l.value_offsets(),
                    sizes: l.value_sizes(),
                    nulls: non_empty_nulls(l.nulls()),
                    is_nullable,
                },
                l.values(),
            ))
        }
        ContainerStep::LargeListView { is_nullable } => {
            let l =
                container
                    .as_list_view_opt::<i64>()
                    .ok_or_else(|| ArrowError::SchemaMismatch {
                        reason: format!("expected LargeListViewArray along `{path}`"),
                    })?;
            Ok((
                ResolvedStep::ListView64 {
                    offsets: l.value_offsets(),
                    sizes: l.value_sizes(),
                    nulls: non_empty_nulls(l.nulls()),
                    is_nullable,
                },
                l.values(),
            ))
        }
        ContainerStep::Map {
            entry_field_index,
            is_nullable,
        } => {
            let m = container
                .as_map_opt()
                .ok_or_else(|| ArrowError::SchemaMismatch {
                    reason: format!("expected MapArray along `{path}`"),
                })?;
            Ok((
                ResolvedStep::Map {
                    offsets: m.value_offsets(),
                    nulls: non_empty_nulls(m.nulls()),
                    is_nullable,
                },
                m.entries().column(entry_field_index),
            ))
        }
    }
}

fn write_nested_leaf(
    root_col: &ArrayRef,
    plan: &LeafWritePlan,
    row_count: usize,
    column_writer: &mut ColumnWriter,
    compressors: &mut Compressors,
    scratch: &mut WriteScratch,
) -> Result<(), ArrowError> {
    let Ok(row_count_u32) = u32::try_from(row_count) else {
        return Err(ArrowError::InvalidWriteState {
            reason: format!("batch row count {row_count} exceeds u32::MAX"),
        });
    };

    // Pre-downcast the container chain once per batch (zero `&dyn Array` virtual calls or
    // `Any::downcast_ref` inside the per-row traversal).
    let mut resolved_steps = Vec::with_capacity(plan.steps.len());
    let mut current: &ArrayRef = root_col;
    for step in &plan.steps {
        let (resolved, next) = resolve_step(current.as_ref(), step, &plan.path)?;
        resolved_steps.push(resolved);
        current = next;
    }
    let leaf_array = current;

    let need_reps = plan.rep_max > 0;
    let est_entries = leaf_array.len().max(row_count);
    scratch.def_levels.clear();
    scratch.def_levels.reserve(est_entries);
    scratch.rep_levels.clear();
    if need_reps {
        scratch.rep_levels.reserve(est_entries);
    }

    let (contiguous, first_live, live_count) = {
        let mut ctx = ExtractCtx {
            steps: &resolved_steps,
            leaf_nulls: non_empty_nulls(leaf_array.nulls()),
            leaf_is_optional: plan.leaf_is_optional,
            leaf_is_null_type: plan.value_kind == LeafValueKind::Null,
            leaf_slot_def_min: plan.leaf_slot_def_min,
            need_reps,
            path: &plan.path,
            def_levels: &mut scratch.def_levels,
            rep_levels: &mut scratch.rep_levels,
            live: LiveSlots::new(&mut scratch.live_indices),
        };
        ctx.walk_range(0, 0, row_count, 0, 0, 0)?;
        (ctx.live.contiguous, ctx.live.start, ctx.live.len)
    };

    // Extract live leaf slots: zero-copy slice when contiguous, compact `take` when scattered.
    let compacted_leaf: ArrayRef = if live_count == 0 {
        leaf_array.slice(0, 0)
    } else if contiguous {
        if first_live == 0 && live_count == leaf_array.len() {
            std::sync::Arc::clone(leaf_array)
        } else {
            leaf_array.slice(first_live, live_count)
        }
    } else {
        let indices = UInt32Array::from(scratch.live_indices.clone());
        take(leaf_array.as_ref(), &indices, None)?
    };

    let defs_slice = scratch.def_levels.as_slice();
    let reps_opt = need_reps.then_some(scratch.rep_levels.as_slice());

    if plan.value_kind == LeafValueKind::Null {
        let input = ColumnInput::nested(ValuesInput::AllNull, defs_slice, reps_opt, row_count_u32);
        column_writer
            .write_batch(input, compressors)
            .map_err(ArrowError::from)
    } else if plan.is_dictionary {
        write_dictionary_dispatch(
            compacted_leaf.as_ref(),
            plan,
            ValidityInput::AllValid,
            row_count_u32,
            Some(defs_slice),
            reps_opt,
            column_writer,
            compressors,
            &mut scratch.converted,
        )
    } else {
        write_flat_non_dict(
            compacted_leaf.as_ref(),
            plan,
            ValidityInput::AllValid,
            row_count_u32,
            Some(defs_slice),
            reps_opt,
            column_writer,
            compressors,
            &mut scratch.converted,
        )
    }
}

fn checked_offset_usize<T: TryInto<usize>>(
    value: T,
    kind: &str,
    path: &str,
) -> Result<usize, ArrowError> {
    value
        .try_into()
        .map_err(|_err| ArrowError::InvalidWriteState {
            reason: format!("invalid {kind} in `{path}`"),
        })
}

fn validity_from_nulls(
    nulls: Option<&NullBuffer>,
    len: usize,
) -> Result<ValidityInput<'_>, ArrowError> {
    let Some(null_buf) = nulls else {
        return Ok(ValidityInput::AllValid);
    };
    let null_count = null_buf.null_count();
    if null_count == 0 {
        return Ok(ValidityInput::AllValid);
    }
    if null_count == len {
        return Ok(ValidityInput::AllNull);
    }
    let bits = BitSlice::new(
        null_buf.inner().inner().as_slice(),
        null_buf.offset(),
        null_buf.len(),
    )?;
    Ok(ValidityInput::Bitmap(bits))
}

#[expect(
    clippy::too_many_lines,
    reason = "flat dispatch across all Arrow fixed-width primitive and FixedSizeBinary types"
)]
fn fixed_bytes_slice<'a>(
    array: &'a dyn Array,
    expected_size: u32,
    path: &str,
) -> Result<&'a [u8], ArrowError> {
    let bytes: &'a [u8] = match array.data_type() {
        DataType::Int32 => array
            .as_primitive::<Int32Type>()
            .values()
            .inner()
            .as_slice(),
        DataType::Int64 => array
            .as_primitive::<Int64Type>()
            .values()
            .inner()
            .as_slice(),
        DataType::UInt32 => array
            .as_primitive::<UInt32Type>()
            .values()
            .inner()
            .as_slice(),
        DataType::UInt64 => array
            .as_primitive::<UInt64Type>()
            .values()
            .inner()
            .as_slice(),
        DataType::Float16 => array
            .as_primitive::<Float16Type>()
            .values()
            .inner()
            .as_slice(),
        DataType::Float32 => array
            .as_primitive::<Float32Type>()
            .values()
            .inner()
            .as_slice(),
        DataType::Float64 => array
            .as_primitive::<Float64Type>()
            .values()
            .inner()
            .as_slice(),
        DataType::Decimal32(_, _) => array
            .as_primitive::<Decimal32Type>()
            .values()
            .inner()
            .as_slice(),
        DataType::Decimal64(_, _) => array
            .as_primitive::<Decimal64Type>()
            .values()
            .inner()
            .as_slice(),
        DataType::Date32 => array
            .as_primitive::<Date32Type>()
            .values()
            .inner()
            .as_slice(),
        DataType::Time32(arrow_schema::TimeUnit::Millisecond) => array
            .as_primitive::<Time32MillisecondType>()
            .values()
            .inner()
            .as_slice(),
        DataType::Time64(arrow_schema::TimeUnit::Microsecond) => array
            .as_primitive::<Time64MicrosecondType>()
            .values()
            .inner()
            .as_slice(),
        DataType::Time64(arrow_schema::TimeUnit::Nanosecond) => array
            .as_primitive::<Time64NanosecondType>()
            .values()
            .inner()
            .as_slice(),
        DataType::Timestamp(arrow_schema::TimeUnit::Millisecond, _) => array
            .as_primitive::<TimestampMillisecondType>()
            .values()
            .inner()
            .as_slice(),
        DataType::Timestamp(arrow_schema::TimeUnit::Microsecond, _) => array
            .as_primitive::<TimestampMicrosecondType>()
            .values()
            .inner()
            .as_slice(),
        DataType::Timestamp(arrow_schema::TimeUnit::Nanosecond, _) => array
            .as_primitive::<TimestampNanosecondType>()
            .values()
            .inner()
            .as_slice(),
        DataType::Duration(arrow_schema::TimeUnit::Second) => array
            .as_primitive::<DurationSecondType>()
            .values()
            .inner()
            .as_slice(),
        DataType::Duration(arrow_schema::TimeUnit::Millisecond) => array
            .as_primitive::<DurationMillisecondType>()
            .values()
            .inner()
            .as_slice(),
        DataType::Duration(arrow_schema::TimeUnit::Microsecond) => array
            .as_primitive::<DurationMicrosecondType>()
            .values()
            .inner()
            .as_slice(),
        DataType::Duration(arrow_schema::TimeUnit::Nanosecond) => array
            .as_primitive::<DurationNanosecondType>()
            .values()
            .inner()
            .as_slice(),
        DataType::FixedSizeBinary(_) => {
            let arr = array.as_fixed_size_binary();
            if arr.is_empty() {
                return Ok(&[]);
            }
            let sz = expected_size as usize;
            let start = arr.offset().saturating_mul(sz);
            let end = start.saturating_add(arr.len().saturating_mul(sz));
            arr.value_data()
                .get(start..end)
                .ok_or_else(|| ArrowError::InvalidWriteState {
                    reason: format!("FixedSizeBinary slice out of bounds for `{path}`"),
                })?
        }
        other => {
            return Err(ArrowError::SchemaMismatch {
                reason: format!("unexpected fixed-width array type {other} for `{path}`"),
            });
        }
    };
    debug_assert_eq!(bytes.len(), array.len() * (expected_size as usize));
    Ok(bytes)
}

#[derive(Clone, Copy)]
enum SlotMask<'a> {
    /// Flat non-dictionary array: `array.is_null(idx)` is the exact slot liveness.
    ArrayNulls,
    /// Nested leaf array: slot `k` aligns with the `k`-th `def >= leaf_slot_def_min`;
    /// only entries with `def == def_max` are live (masked parent-struct nulls are skipped).
    NestedDefs {
        defs: &'a [u8],
        def_max: u8,
        leaf_slot_def_min: u8,
    },
    /// Dictionary values array: only slots with bit `idx` set are referenced by a live key.
    ReferencedBitmap(&'a [u64]),
}

struct SlotMaskCursor<'a> {
    mask: SlotMask<'a>,
    def_pos: usize,
}

impl<'a> SlotMaskCursor<'a> {
    const fn new(mask: SlotMask<'a>) -> Self {
        Self { mask, def_pos: 0 }
    }

    #[inline]
    fn is_live(&mut self, array: &dyn Array, idx: usize) -> bool {
        if array.is_null(idx) {
            // Still advance the nested def cursor so subsequent slots stay aligned.
            if let SlotMask::NestedDefs {
                defs,
                leaf_slot_def_min,
                ..
            } = self.mask
            {
                while self.def_pos < defs.len() && defs[self.def_pos] < leaf_slot_def_min {
                    self.def_pos += 1;
                }
                self.def_pos += usize::from(self.def_pos < defs.len());
            }
            return false;
        }
        match self.mask {
            SlotMask::ArrayNulls => true,
            SlotMask::NestedDefs {
                defs,
                def_max,
                leaf_slot_def_min,
            } => {
                while self.def_pos < defs.len() && defs[self.def_pos] < leaf_slot_def_min {
                    self.def_pos += 1;
                }
                if self.def_pos < defs.len() {
                    let live = defs[self.def_pos] == def_max;
                    self.def_pos += 1;
                    live
                } else {
                    false
                }
            }
            SlotMask::ReferencedBitmap(words) => {
                let word = idx >> 6;
                word < words.len() && ((words[word] >> (idx & 63)) & 1) != 0
            }
        }
    }
}

const fn slot_mask_for_leaf<'a>(
    nested_defs: Option<&'a [u8]>,
    plan: &LeafWritePlan,
) -> SlotMask<'a> {
    match nested_defs {
        Some(defs) => SlotMask::NestedDefs {
            defs,
            def_max: plan.def_max,
            leaf_slot_def_min: plan.leaf_slot_def_min,
        },
        None => SlotMask::ArrayNulls,
    }
}

/// Builds a bitset of dictionary value indices actually referenced by live key slots so
/// unreferenced dictionary entries with extreme temporal/interval values are not rejected.
fn referenced_dict_slots(
    keys_bytes: &[u8],
    key_width: DictionaryKeyWidth,
    slot_count: usize,
    dict_len: u32,
    slot_nulls: Option<&NullBuffer>,
    nested_defs: Option<&[u8]>,
    plan: &LeafWritePlan,
) -> Vec<u64> {
    let mut words = vec![0_u64; (dict_len as usize).div_ceil(64)];
    let mut def_pos = 0_usize;
    for slot in 0..slot_count {
        let live = if let Some(defs) = nested_defs {
            while def_pos < defs.len() && defs[def_pos] < plan.leaf_slot_def_min {
                def_pos += 1;
            }
            if def_pos < defs.len() {
                let is_live = defs[def_pos] == plan.def_max;
                def_pos += 1;
                is_live
            } else {
                false
            }
        } else {
            slot_nulls.is_none_or(|n| n.is_valid(slot))
        };
        if !live {
            continue;
        }
        let key_opt: Option<usize> = match key_width {
            DictionaryKeyWidth::I8 => keys_bytes
                .get(slot)
                .and_then(|&b| usize::try_from(b.cast_signed()).ok()),
            DictionaryKeyWidth::I16 => keys_bytes
                .get(slot * 2..slot * 2 + 2)
                .and_then(|s| usize::try_from(i16::from_le_bytes([s[0], s[1]])).ok()),
            DictionaryKeyWidth::I32 => keys_bytes
                .get(slot * 4..slot * 4 + 4)
                .and_then(|s| usize::try_from(i32::from_le_bytes([s[0], s[1], s[2], s[3]])).ok()),
            DictionaryKeyWidth::I64 => keys_bytes.get(slot * 8..slot * 8 + 8).and_then(|s| {
                usize::try_from(i64::from_le_bytes([
                    s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
                ]))
                .ok()
            }),
            DictionaryKeyWidth::U8 => keys_bytes.get(slot).map(|&b| usize::from(b)),
            DictionaryKeyWidth::U16 => keys_bytes
                .get(slot * 2..slot * 2 + 2)
                .map(|s| usize::from(u16::from_le_bytes([s[0], s[1]]))),
            DictionaryKeyWidth::U32 => keys_bytes
                .get(slot * 4..slot * 4 + 4)
                .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize),
            DictionaryKeyWidth::U64 => keys_bytes.get(slot * 8..slot * 8 + 8).and_then(|s| {
                usize::try_from(u64::from_le_bytes([
                    s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
                ]))
                .ok()
            }),
        };
        if let Some(k) = key_opt
            && k < dict_len as usize
        {
            words[k >> 6] |= 1_u64 << (k & 63);
        }
    }
    words
}

fn convert_date64(
    array: &dyn Array,
    mask: SlotMask<'_>,
    path: &str,
    out: &mut Vec<u8>,
) -> Result<(), ArrowError> {
    let arr = array.as_primitive::<Date64Type>();
    let mut cursor = SlotMaskCursor::new(mask);
    out.clear();
    out.reserve(arr.len() * 4);
    for (idx, &ms) in arr.values().iter().enumerate() {
        let days = if cursor.is_live(array, idx) {
            let d = ms.div_euclid(86_400_000);
            let Ok(days_i32) = i32::try_from(d) else {
                return Err(ArrowError::InvalidWriteState {
                    reason: format!(
                        "Date64 value {ms} ms overflows Parquet INT32 Date in `{path}`"
                    ),
                });
            };
            days_i32
        } else {
            0_i32
        };
        out.extend_from_slice(&days.to_le_bytes());
    }
    Ok(())
}

fn convert_time32_seconds(
    array: &dyn Array,
    mask: SlotMask<'_>,
    path: &str,
    out: &mut Vec<u8>,
) -> Result<(), ArrowError> {
    let arr = array.as_primitive::<Time32SecondType>();
    let mut cursor = SlotMaskCursor::new(mask);
    out.clear();
    out.reserve(arr.len() * 4);
    for (idx, &secs) in arr.values().iter().enumerate() {
        let millis = if cursor.is_live(array, idx) {
            secs.checked_mul(1_000)
                .ok_or_else(|| ArrowError::InvalidWriteState {
                    reason: format!(
                        "Time32(Second) value {secs} overflows millisecond conversion in `{path}`"
                    ),
                })?
        } else {
            0_i32
        };
        out.extend_from_slice(&millis.to_le_bytes());
    }
    Ok(())
}

fn convert_timestamp_seconds(
    array: &dyn Array,
    mask: SlotMask<'_>,
    path: &str,
    out: &mut Vec<u8>,
) -> Result<(), ArrowError> {
    let arr = array.as_primitive::<TimestampSecondType>();
    let mut cursor = SlotMaskCursor::new(mask);
    out.clear();
    out.reserve(arr.len() * 8);
    for (idx, &secs) in arr.values().iter().enumerate() {
        let millis = if cursor.is_live(array, idx) {
            secs.checked_mul(1_000)
                .ok_or_else(|| ArrowError::InvalidWriteState {
                    reason: format!(
                        "Timestamp(Second) value {secs} overflows millisecond conversion in `{path}`"
                    ),
                })?
        } else {
            0_i64
        };
        out.extend_from_slice(&millis.to_le_bytes());
    }
    Ok(())
}

fn convert_interval(
    array: &dyn Array,
    unit: IntervalUnit,
    mask: SlotMask<'_>,
    path: &str,
    out: &mut Vec<u8>,
) -> Result<(), ArrowError> {
    let mut cursor = SlotMaskCursor::new(mask);
    out.clear();
    out.reserve(array.len() * 12);
    match unit {
        IntervalUnit::YearMonth => {
            let arr = array.as_primitive::<IntervalYearMonthType>();
            for (idx, &months) in arr.values().iter().enumerate() {
                if cursor.is_live(array, idx) {
                    out.extend_from_slice(&months.to_le_bytes());
                    out.extend_from_slice(&0_i32.to_le_bytes());
                    out.extend_from_slice(&0_i32.to_le_bytes());
                } else {
                    out.extend_from_slice(&[0_u8; 12]);
                }
            }
        }
        IntervalUnit::DayTime => {
            let arr = array.as_primitive::<IntervalDayTimeType>();
            for (idx, val) in arr.values().iter().enumerate() {
                if cursor.is_live(array, idx) {
                    out.extend_from_slice(&0_i32.to_le_bytes());
                    out.extend_from_slice(&val.days.to_le_bytes());
                    out.extend_from_slice(&val.milliseconds.to_le_bytes());
                } else {
                    out.extend_from_slice(&[0_u8; 12]);
                }
            }
        }
        IntervalUnit::MonthDayNano => {
            let arr = array.as_primitive::<IntervalMonthDayNanoType>();
            for (idx, val) in arr.values().iter().enumerate() {
                if cursor.is_live(array, idx) {
                    let millis_i64 = val.nanoseconds / 1_000_000;
                    let Ok(millis) = i32::try_from(millis_i64) else {
                        return Err(ArrowError::InvalidWriteState {
                            reason: format!(
                                "Interval(MonthDayNano) nanoseconds {} out of Parquet i32 ms range in `{path}`",
                                val.nanoseconds
                            ),
                        });
                    };
                    out.extend_from_slice(&val.months.to_le_bytes());
                    out.extend_from_slice(&val.days.to_le_bytes());
                    out.extend_from_slice(&millis.to_le_bytes());
                } else {
                    out.extend_from_slice(&[0_u8; 12]);
                }
            }
        }
    }
    Ok(())
}
