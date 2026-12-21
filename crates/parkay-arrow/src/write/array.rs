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
    bool_bits: Vec<u8>,
    frames: Vec<TraversalFrame>,
}

/// One active frame on the iterative Dremel traversal stack (bounded by `SCHEMA_DEPTH_MAX <= 255`).
#[derive(Debug, Clone, Copy)]
struct TraversalFrame {
    depth: usize,
    next_index: usize,
    end_index: usize,
    first_rep: u8,
    repeat_rep: u8,
    def_before: u8,
    is_first: bool,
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
            scratch,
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
        scratch,
    )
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
    scratch: &mut WriteScratch,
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
            let buf_slices: Vec<&[u8]> = data_buffers
                .iter()
                .map(arrow_buffer::Buffer::as_slice)
                .collect();
            let values = ValuesInput::ByteView {
                views: views_bytes,
                buffers: &buf_slices,
            };
            column_writer.write_batch(make_input!(values), compressors)?;
        }
        LeafValueKind::Date64ToDate32 => {
            let mask = slot_mask_for_leaf(nested_defs, plan);
            convert_date64(array, mask, &plan.path, &mut scratch.converted)?;
            let values = ValuesInput::Fixed {
                values: &scratch.converted,
                value_size: 4,
            };
            column_writer.write_batch(make_input!(values), compressors)?;
        }
        LeafValueKind::Time32SecondToMillis => {
            let mask = slot_mask_for_leaf(nested_defs, plan);
            convert_time32_seconds(array, mask, &plan.path, &mut scratch.converted)?;
            let values = ValuesInput::Fixed {
                values: &scratch.converted,
                value_size: 4,
            };
            column_writer.write_batch(make_input!(values), compressors)?;
        }
        LeafValueKind::TimestampSecondToMillis => {
            let mask = slot_mask_for_leaf(nested_defs, plan);
            convert_timestamp_seconds(array, mask, &plan.path, &mut scratch.converted)?;
            let values = ValuesInput::Fixed {
                values: &scratch.converted,
                value_size: 8,
            };
            column_writer.write_batch(make_input!(values), compressors)?;
        }
        LeafValueKind::Interval(unit) => {
            let mask = slot_mask_for_leaf(nested_defs, plan);
            convert_interval(array, unit, mask, &plan.path, &mut scratch.converted)?;
            let values = ValuesInput::Fixed {
                values: &scratch.converted,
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
    scratch: &mut WriteScratch,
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
        scratch,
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
    scratch: &mut WriteScratch,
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
                scratch,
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
    scratch: &mut WriteScratch,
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
            let buf_slices: Vec<&[u8]> = data_buffers
                .iter()
                .map(arrow_buffer::Buffer::as_slice)
                .collect();
            emit_dict(
                ValuesInput::ByteView {
                    views: views_bytes,
                    buffers: &buf_slices,
                },
                column_writer,
                compressors,
            )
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
                &mut scratch.converted,
            )?;
            emit_dict(
                ValuesInput::Fixed {
                    values: &scratch.converted,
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
                &mut scratch.converted,
            )?;
            emit_dict(
                ValuesInput::Fixed {
                    values: &scratch.converted,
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
                &mut scratch.converted,
            )?;
            emit_dict(
                ValuesInput::Fixed {
                    values: &scratch.converted,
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
                &mut scratch.converted,
            )?;
            emit_dict(
                ValuesInput::Fixed {
                    values: &scratch.converted,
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

#[expect(
    clippy::too_many_lines,
    reason = "iterative Dremel level and live-slot extractor with contiguous slice fast path"
)]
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

    // Resolve container array chain and final leaf array once per batch.
    let mut containers: Vec<ArrayRef> = Vec::with_capacity(plan.steps.len());
    let mut current: ArrayRef = std::sync::Arc::clone(root_col);
    for step in &plan.steps {
        containers.push(std::sync::Arc::clone(&current));
        current = child_array_for_step(&current, step, &plan.path)?;
    }
    let leaf_array = current;

    // Iteratively walk top-level rows 0..row_count collecting Dremel levels and live leaf indices.
    scratch.def_levels.clear();
    scratch.rep_levels.clear();
    scratch.live_indices.clear();
    scratch.frames.clear();

    let need_reps = plan.rep_max > 0;
    let leaf_nulls = leaf_array.nulls();
    let leaf_is_null_type = plan.value_kind == LeafValueKind::Null;

    let mut contiguous = true;
    let mut first_live: Option<usize> = None;
    let mut expected_next_live = 0_usize;

    scratch.frames.push(TraversalFrame {
        depth: 0,
        next_index: 0,
        end_index: row_count,
        first_rep: 0,
        repeat_rep: 0,
        def_before: 0,
        is_first: true,
    });

    while let Some(mut frame) = scratch.frames.pop() {
        if frame.next_index >= frame.end_index {
            continue;
        }
        let idx = frame.next_index;
        let active_rep = if frame.is_first {
            frame.first_rep
        } else {
            frame.repeat_rep
        };
        frame.next_index += 1;
        frame.is_first = false;
        if frame.next_index < frame.end_index {
            scratch.frames.push(frame);
        }

        if frame.depth == plan.steps.len() {
            // Reached a live leaf slot.
            let Ok(idx_u32) = u32::try_from(idx) else {
                return Err(ArrowError::InvalidWriteState {
                    reason: format!("leaf index {idx} exceeds u32::MAX"),
                });
            };
            if first_live.is_some() {
                if idx != expected_next_live {
                    contiguous = false;
                }
                expected_next_live = idx + 1;
            } else {
                first_live = Some(idx);
                expected_next_live = idx + 1;
            }
            scratch.live_indices.push(idx_u32);

            let raw_null = leaf_nulls.is_some_and(|n| n.is_null(idx));
            if !plan.leaf_is_optional && !leaf_is_null_type && raw_null {
                return Err(ArrowError::Write(
                    parkay::errors::WriteError::UnexpectedValidity,
                ));
            }
            let leaf_is_null = leaf_is_null_type || (plan.leaf_is_optional && raw_null);
            let def = if !plan.leaf_is_optional || leaf_is_null {
                frame.def_before
            } else {
                frame.def_before + 1
            };
            scratch.def_levels.push(def);
            if need_reps {
                scratch.rep_levels.push(active_rep);
            }
            continue;
        }

        let step = &plan.steps[frame.depth];
        let container = containers[frame.depth].as_ref();
        match *step {
            ContainerStep::Struct { is_nullable, .. } => {
                if container.is_null(idx) {
                    if !is_nullable {
                        return Err(ArrowError::Write(
                            parkay::errors::WriteError::UnexpectedValidity,
                        ));
                    }
                    if frame.def_before >= plan.leaf_slot_def_min {
                        let Ok(idx_u32) = u32::try_from(idx) else {
                            return Err(ArrowError::InvalidWriteState {
                                reason: format!("leaf index {idx} exceeds u32::MAX"),
                            });
                        };
                        if first_live.is_some() {
                            if idx != expected_next_live {
                                contiguous = false;
                            }
                            expected_next_live = idx + 1;
                        } else {
                            first_live = Some(idx);
                            expected_next_live = idx + 1;
                        }
                        scratch.live_indices.push(idx_u32);
                    }
                    scratch.def_levels.push(frame.def_before);
                    if need_reps {
                        scratch.rep_levels.push(active_rep);
                    }
                } else {
                    let child_def = frame.def_before + u8::from(is_nullable);
                    scratch.frames.push(TraversalFrame {
                        depth: frame.depth + 1,
                        next_index: idx,
                        end_index: idx + 1,
                        first_rep: active_rep,
                        repeat_rep: frame.repeat_rep,
                        def_before: child_def,
                        is_first: true,
                    });
                }
            }
            ContainerStep::List { is_nullable }
            | ContainerStep::LargeList { is_nullable }
            | ContainerStep::FixedSizeList { is_nullable, .. }
            | ContainerStep::ListView { is_nullable }
            | ContainerStep::LargeListView { is_nullable }
            | ContainerStep::Map { is_nullable, .. } => {
                if container.is_null(idx) {
                    if !is_nullable {
                        return Err(ArrowError::Write(
                            parkay::errors::WriteError::UnexpectedValidity,
                        ));
                    }
                    scratch.def_levels.push(frame.def_before);
                    if need_reps {
                        scratch.rep_levels.push(active_rep);
                    }
                } else {
                    let empty_def = frame.def_before + u8::from(is_nullable);
                    let (start, end) = container_child_range(container, step, idx, &plan.path)?;
                    if start == end {
                        scratch.def_levels.push(empty_def);
                        if need_reps {
                            scratch.rep_levels.push(active_rep);
                        }
                    } else {
                        let elem_def = empty_def + 1;
                        let child_repeat_rep = frame.repeat_rep + 1;
                        scratch.frames.push(TraversalFrame {
                            depth: frame.depth + 1,
                            next_index: start,
                            end_index: end,
                            first_rep: active_rep,
                            repeat_rep: child_repeat_rep,
                            def_before: elem_def,
                            is_first: true,
                        });
                    }
                }
            }
        }
    }

    // Extract live leaf slots: zero-copy slice when contiguous, compact `take` when masked/non-contiguous.
    let live_count = scratch.live_indices.len();
    let compacted_leaf: ArrayRef = if live_count == 0 {
        leaf_array.slice(0, 0)
    } else if contiguous {
        let start = first_live.unwrap_or(0);
        leaf_array.slice(start, live_count)
    } else {
        let indices = UInt32Array::from(scratch.live_indices.clone());
        take(leaf_array.as_ref(), &indices, None)?
    };

    let defs_slice = scratch.def_levels.as_slice();
    let reps_opt = need_reps.then_some(scratch.rep_levels.as_slice());

    // We need `scratch.converted` to be borrowable separately from `defs`/`reps`; take local
    // references via split fields.
    let mut conv_scratch = WriteScratch {
        converted: std::mem::take(&mut scratch.converted),
        bool_bits: std::mem::take(&mut scratch.bool_bits),
        ..WriteScratch::default()
    };

    let result = if plan.value_kind == LeafValueKind::Null {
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
            &mut conv_scratch,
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
            &mut conv_scratch,
        )
    };

    scratch.converted = conv_scratch.converted;
    scratch.bool_bits = conv_scratch.bool_bits;
    result
}

fn child_array_for_step(
    container: &ArrayRef,
    step: &ContainerStep,
    path: &str,
) -> Result<ArrayRef, ArrowError> {
    match *step {
        ContainerStep::Struct { field_index, .. } => {
            let s = container
                .as_struct_opt()
                .ok_or_else(|| ArrowError::SchemaMismatch {
                    reason: format!("expected StructArray along `{path}`"),
                })?;
            Ok(std::sync::Arc::clone(s.column(field_index)))
        }
        ContainerStep::List { .. } => {
            let l = container
                .as_list_opt::<i32>()
                .ok_or_else(|| ArrowError::SchemaMismatch {
                    reason: format!("expected ListArray along `{path}`"),
                })?;
            Ok(std::sync::Arc::clone(l.values()))
        }
        ContainerStep::LargeList { .. } => {
            let l = container
                .as_list_opt::<i64>()
                .ok_or_else(|| ArrowError::SchemaMismatch {
                    reason: format!("expected LargeListArray along `{path}`"),
                })?;
            Ok(std::sync::Arc::clone(l.values()))
        }
        ContainerStep::FixedSizeList { .. } => {
            let l =
                container
                    .as_fixed_size_list_opt()
                    .ok_or_else(|| ArrowError::SchemaMismatch {
                        reason: format!("expected FixedSizeListArray along `{path}`"),
                    })?;
            Ok(std::sync::Arc::clone(l.values()))
        }
        ContainerStep::ListView { .. } => {
            let l =
                container
                    .as_list_view_opt::<i32>()
                    .ok_or_else(|| ArrowError::SchemaMismatch {
                        reason: format!("expected ListViewArray along `{path}`"),
                    })?;
            Ok(std::sync::Arc::clone(l.values()))
        }
        ContainerStep::LargeListView { .. } => {
            let l =
                container
                    .as_list_view_opt::<i64>()
                    .ok_or_else(|| ArrowError::SchemaMismatch {
                        reason: format!("expected LargeListViewArray along `{path}`"),
                    })?;
            Ok(std::sync::Arc::clone(l.values()))
        }
        ContainerStep::Map {
            entry_field_index, ..
        } => {
            let m = container
                .as_map_opt()
                .ok_or_else(|| ArrowError::SchemaMismatch {
                    reason: format!("expected MapArray along `{path}`"),
                })?;
            Ok(std::sync::Arc::clone(m.entries().column(entry_field_index)))
        }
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

fn container_child_range(
    container: &dyn Array,
    step: &ContainerStep,
    idx: usize,
    path: &str,
) -> Result<(usize, usize), ArrowError> {
    match *step {
        ContainerStep::List { .. } => {
            let l = container.as_list::<i32>();
            let offsets = l.value_offsets();
            let start = checked_offset_usize(offsets[idx], "List offset", path)?;
            let end = checked_offset_usize(offsets[idx + 1], "List offset", path)?;
            Ok((start, end))
        }
        ContainerStep::LargeList { .. } => {
            let l = container.as_list::<i64>();
            let offsets = l.value_offsets();
            let start = checked_offset_usize(offsets[idx], "LargeList offset", path)?;
            let end = checked_offset_usize(offsets[idx + 1], "LargeList offset", path)?;
            Ok((start, end))
        }
        ContainerStep::FixedSizeList { size, .. } => {
            let l = container.as_fixed_size_list();
            let start = l.value_offset_at(idx);
            Ok((start, start + size))
        }
        ContainerStep::ListView { .. } => {
            let l = container.as_list_view::<i32>();
            let start = checked_offset_usize(l.value_offsets()[idx], "ListView offset", path)?;
            let len = checked_offset_usize(l.value_sizes()[idx], "ListView size", path)?;
            Ok((start, start + len))
        }
        ContainerStep::LargeListView { .. } => {
            let l = container.as_list_view::<i64>();
            let start = checked_offset_usize(l.value_offsets()[idx], "LargeListView offset", path)?;
            let len = checked_offset_usize(l.value_sizes()[idx], "LargeListView size", path)?;
            Ok((start, start + len))
        }
        ContainerStep::Map { .. } => {
            let m = container.as_map();
            let offsets = m.value_offsets();
            let start = checked_offset_usize(offsets[idx], "Map offset", path)?;
            let end = checked_offset_usize(offsets[idx + 1], "Map offset", path)?;
            Ok((start, end))
        }
        ContainerStep::Struct { .. } => unreachable!("Struct handled directly"),
    }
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
