//! Bottom-up zero-copy Arrow assembly of nested and repeated columns (`Struct`, `List`,
//! `LargeList`, `ListView`, `LargeListView`, `FixedSizeList`, `Map`, and `Null`) from
//! decoded leaf arrays and single-driver ancestor buffers.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, Int32Array, Int64Array, NullArray, OffsetSizeTrait, make_array,
};
use arrow_buffer::{ArrowNativeType, Buffer, MutableBuffer, NullBuffer, ScalarBuffer};
use arrow_data::transform::MutableArrayData;
use arrow_schema::{DataType, FieldRef, IntervalUnit, UnionMode};
use parkay::read::column::RowSelection;

use super::leaf::{DecodedAncestor, DecodedLeaf};
use crate::ArrowError;
use crate::read::schema::{AncestorPlanKind, FieldPlan, ListKind, ValidityBinding};
use crate::read::unchecked;

/// Upper bound on estimated bytes allocated when padding null `FixedSizeList` rows.
///
/// Prevents a single null row of `FixedSizeList(T, i32::MAX)` (0 bytes on disk) from
/// triggering multi-GiB eager allocation in `MutableArrayData::new`.
const MAX_FIXED_SIZE_LIST_PAD_BYTES: usize = 256 * 1024 * 1024;

/// Maximum type-nesting depth walked by fixed-size-list padding helpers.
const PAD_TYPE_DEPTH_MAX: u16 = 256;

/// Per-batch row-origin metadata used to synthesize virtual `file_row_index` and
/// `row_group_index` columns during batch assembly.
#[derive(Clone, Copy)]
pub(crate) struct RowIndexContext<'a> {
    pub(crate) row_group_index: u32,
    pub(crate) file_row_offset: u64,
    pub(crate) batch_start_row: u64,
    pub(crate) selection: Option<RowSelection<'a>>,
}

/// Mutable leaf and ancestor arrays consumed once during bottom-up batch assembly.
struct AssemblyState<'a> {
    leaves: Vec<Option<ArrayRef>>,
    ancestors: Vec<Option<DecodedAncestor>>,
    row_ctx: RowIndexContext<'a>,
}

impl AssemblyState<'_> {
    fn take_leaf(&mut self, leaf_id: usize) -> ArrayRef {
        let Some(array) = self.leaves[leaf_id].take() else {
            panic!("leaf {leaf_id} already consumed during assembly");
        };
        array
    }

    fn take_ancestor(&mut self, id: usize) -> DecodedAncestor {
        let Some(anc) = self.ancestors[id].take() else {
            panic!("ancestor {id} missing or already consumed during assembly");
        };
        anc
    }

    fn take_validity(
        &mut self,
        id: usize,
        expected_slots: usize,
        field: &FieldRef,
    ) -> Result<Option<NullBuffer>, ArrowError> {
        let anc = self.take_ancestor(id);
        debug_assert_eq!(anc.kind, AncestorPlanKind::Validity);
        check_len(field, anc.slot_count, expected_slots)?;
        Ok(unchecked::null_buffer(
            anc.buffer,
            expected_slots,
            anc.null_count,
        ))
    }

    fn assemble_field(
        &mut self,
        plan: &FieldPlan,
        parent_slots: usize,
        enclosing_nulls: Option<&NullBuffer>,
    ) -> Result<ArrayRef, ArrowError> {
        match plan {
            FieldPlan::Leaf { field, leaf_id } => {
                let array = self.take_leaf(*leaf_id);
                check_len(field, array.len(), parent_slots)?;
                Ok(array)
            }
            FieldPlan::Null { field, leaf_id } => {
                if let Some(id) = leaf_id {
                    let array = self.take_leaf(*id);
                    check_len(field, array.len(), parent_slots)?;
                    Ok(array)
                } else {
                    Ok(Arc::new(NullArray::new(parent_slots)))
                }
            }
            FieldPlan::Struct {
                field,
                children,
                validity_ancestor,
                ..
            } => self.assemble_struct(
                field,
                children,
                *validity_ancestor,
                parent_slots,
                enclosing_nulls,
            ),
            FieldPlan::List {
                field,
                item,
                offsets_ancestor,
                validity_ancestor,
                kind,
                ..
            } => self.assemble_list(
                field,
                item,
                *offsets_ancestor,
                *validity_ancestor,
                *kind,
                parent_slots,
            ),
            FieldPlan::FixedSizeList {
                field,
                item,
                size,
                offsets_ancestor,
                validity_ancestor,
                ..
            } => self.assemble_fixed_size_list(
                field,
                item,
                *size,
                *offsets_ancestor,
                *validity_ancestor,
                parent_slots,
                enclosing_nulls,
            ),
            FieldPlan::Map {
                field,
                entries_field,
                key,
                value,
                offsets_ancestor,
                validity_ancestor,
                ordered,
                ..
            } => self.assemble_map(
                field,
                entries_field,
                key,
                value,
                *offsets_ancestor,
                *validity_ancestor,
                *ordered,
                parent_slots,
            ),
            FieldPlan::FileRowIndex { .. } => {
                Ok(build_file_row_index_array(self.row_ctx, parent_slots))
            }
            FieldPlan::RowGroupIndex { .. } => Ok(build_row_group_index_array(
                self.row_ctx.row_group_index,
                parent_slots,
            )),
        }
    }

    fn assemble_struct(
        &mut self,
        field: &FieldRef,
        children: &[FieldPlan],
        validity_ancestor: ValidityBinding,
        parent_slots: usize,
        enclosing_nulls: Option<&NullBuffer>,
    ) -> Result<ArrayRef, ArrowError> {
        let DataType::Struct(sub_fields) = field.data_type() else {
            return Err(ArrowError::UnsupportedType {
                field: field.name().clone(),
                reason: format!("expected Struct data type, found {}", field.data_type()),
            });
        };
        let nulls = match validity_ancestor.bound_id() {
            Some(id) => self.take_validity(id, parent_slots, field)?,
            None => None,
        };
        // In Parquet, an optional struct's validity bitmap already masks rows where any
        // enclosing ancestor struct is null, so `nulls.or(enclosing_nulls)` is exact.
        let child_enclosing = nulls.as_ref().or(enclosing_nulls);
        let mut child_arrays = Vec::with_capacity(children.len());
        for child in children {
            child_arrays.push(self.assemble_field(child, parent_slots, child_enclosing)?);
        }
        let mut child_has_masked_nulls = false;
        for (sub_field, child_arr) in sub_fields.iter().zip(&child_arrays) {
            check_len(sub_field, child_arr.len(), parent_slots)?;
            if !sub_field.is_nullable() {
                check_child_non_null(sub_field, child_arr, child_enclosing)?;
                if child_arr.nulls().is_some_and(|n| n.null_count() > 0)
                    || child_arr.logical_null_count() > 0
                {
                    child_has_masked_nulls = true;
                }
            }
        }
        let struct_nulls = if nulls.is_none() && child_has_masked_nulls {
            enclosing_nulls.cloned()
        } else {
            nulls
        };
        Ok(unchecked::into_ref(unchecked::struct_array(
            sub_fields.clone(),
            child_arrays,
            struct_nulls,
            parent_slots,
        )))
    }

    fn assemble_list(
        &mut self,
        field: &FieldRef,
        item: &FieldPlan,
        offsets_ancestor: usize,
        validity_ancestor: ValidityBinding,
        kind: ListKind,
        parent_slots: usize,
    ) -> Result<ArrayRef, ArrowError> {
        match kind {
            ListKind::List => self.assemble_list_typed::<i32>(
                field,
                item,
                offsets_ancestor,
                validity_ancestor,
                false,
                parent_slots,
            ),
            ListKind::ListView => self.assemble_list_typed::<i32>(
                field,
                item,
                offsets_ancestor,
                validity_ancestor,
                true,
                parent_slots,
            ),
            ListKind::LargeList => self.assemble_list_typed::<i64>(
                field,
                item,
                offsets_ancestor,
                validity_ancestor,
                false,
                parent_slots,
            ),
            ListKind::LargeListView => self.assemble_list_typed::<i64>(
                field,
                item,
                offsets_ancestor,
                validity_ancestor,
                true,
                parent_slots,
            ),
        }
    }

    fn assemble_list_typed<O: OffsetSizeTrait>(
        &mut self,
        field: &FieldRef,
        item: &FieldPlan,
        offsets_ancestor: usize,
        validity_ancestor: ValidityBinding,
        is_view: bool,
        parent_slots: usize,
    ) -> Result<ArrayRef, ArrowError> {
        let offs_anc = self.take_ancestor(offsets_ancestor);
        check_len(field, offs_anc.slot_count, parent_slots)?;
        let nulls = match validity_ancestor.bound_id() {
            Some(id) => self.take_validity(id, parent_slots, field)?,
            None => None,
        };

        let item_field = match field.data_type() {
            DataType::List(f)
            | DataType::LargeList(f)
            | DataType::ListView(f)
            | DataType::LargeListView(f) => Arc::clone(f),
            other => {
                return Err(ArrowError::UnsupportedType {
                    field: field.name().clone(),
                    reason: format!("expected List/LargeList/ListView data type, found {other}"),
                });
            }
        };

        let child_slots = last_offset::<O>(&offs_anc.buffer, parent_slots);
        let child = self.assemble_field(item, child_slots, None)?;
        if !item_field.is_nullable() {
            check_child_non_null(&item_field, &child, None)?;
        }

        if is_view {
            let (offsets, sizes) = offsets_to_view_buffers::<O>(&offs_anc.buffer, parent_slots);
            Ok(unchecked::into_ref(unchecked::list_view_array::<O>(
                item_field, offsets, sizes, child, nulls,
            )))
        } else {
            let offsets = unchecked::offset_buffer::<O>(offs_anc.buffer, parent_slots, child.len());
            Ok(unchecked::into_ref(unchecked::list_array::<O>(
                item_field, offsets, child, nulls,
            )))
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal assembly helper receiving destructured FieldPlan::FixedSizeList fields"
    )]
    fn assemble_fixed_size_list(
        &mut self,
        field: &FieldRef,
        item: &FieldPlan,
        size: i32,
        offsets_ancestor: usize,
        validity_ancestor: ValidityBinding,
        parent_slots: usize,
        enclosing_nulls: Option<&NullBuffer>,
    ) -> Result<ArrayRef, ArrowError> {
        let DataType::FixedSizeList(item_field, _) = field.data_type() else {
            return Err(ArrowError::UnsupportedType {
                field: field.name().clone(),
                reason: format!(
                    "expected FixedSizeList data type, found {}",
                    field.data_type()
                ),
            });
        };
        let offs_anc = self.take_ancestor(offsets_ancestor);
        check_len(field, offs_anc.slot_count, parent_slots)?;
        let nulls = match validity_ancestor.bound_id() {
            Some(id) => self.take_validity(id, parent_slots, field)?,
            None => None,
        };
        let offs_scalar = ScalarBuffer::<i32>::new(offs_anc.buffer, 0, parent_slots + 1);
        let child_slots = offs_scalar[parent_slots].as_usize();
        let child = self.assemble_field(item, child_slots, None)?;

        // A required `FixedSizeList` inside an optional `Struct` has `nulls == None` on the
        // list itself, yet Parquet writes 0 elements for rows where the enclosing struct is
        // null; use `effective_nulls` to distinguish masked rows from malformed list lengths.
        let effective_nulls = nulls.as_ref().or(enclosing_nulls);
        let size_usize = usize::try_from(size).unwrap_or(0);
        let mut needs_padding = false;
        if let Some(null_buf) = effective_nulls.filter(|n| n.null_count() > 0) {
            for i in 0..parent_slots {
                let len_i = (offs_scalar[i + 1] - offs_scalar[i]).as_usize();
                if null_buf.is_valid(i) || size_usize == 0 {
                    if len_i != size_usize {
                        return Err(ArrowError::InvalidFixedSizeListLength {
                            field: field.name().clone(),
                            row: i,
                            found: len_i,
                            expected: size_usize,
                        });
                    }
                } else if len_i != size_usize {
                    needs_padding = true;
                }
            }
        } else {
            let all_match = offs_scalar[..=parent_slots]
                .windows(2)
                .fold(true, |acc, w| acc & (w[1].wrapping_sub(w[0]) == size));
            if !all_match
                && let Some((row, w)) = offs_scalar[..=parent_slots]
                    .windows(2)
                    .enumerate()
                    .find(|(_, w)| (w[1] - w[0]).as_usize() != size_usize)
            {
                return Err(ArrowError::InvalidFixedSizeListLength {
                    field: field.name().clone(),
                    row,
                    found: (w[1] - w[0]).as_usize(),
                    expected: size_usize,
                });
            }
        }

        let final_child = if needs_padding {
            pad_fixed_size_list_child(
                field,
                &child,
                &offs_scalar,
                effective_nulls,
                item_field.is_nullable() || nulls.is_some(),
                parent_slots,
                size_usize,
            )?
        } else {
            child
        };

        let mut child_has_masked_nulls = false;
        if !item_field.is_nullable() {
            child_has_masked_nulls = final_child.nulls().is_some_and(|n| n.null_count() > 0)
                || final_child.logical_null_count() > 0;
            if child_has_masked_nulls {
                let expanded_parent = effective_nulls.map(|n| n.expand(size_usize));
                check_child_non_null(item_field, &final_child, expanded_parent.as_ref())?;
            }
        }

        // A required `FixedSizeList` inside an optional `Struct` may hold a non-nullable
        // child whose null slots are masked by `enclosing_nulls` (for example an empty-value
        // `Dictionary` or a `Null` item). Propagate `enclosing_nulls` onto the list so the
        // `FixedSizeListArray` itself satisfies Arrow's non-nullable child invariant.
        let fsl_nulls = if nulls.is_none() && child_has_masked_nulls {
            enclosing_nulls.cloned()
        } else {
            nulls
        };

        Ok(unchecked::into_ref(unchecked::fixed_size_list_array(
            Arc::clone(item_field),
            size,
            final_child,
            fsl_nulls,
            parent_slots,
        )))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal assembly helper receiving destructured FieldPlan::Map fields"
    )]
    fn assemble_map(
        &mut self,
        field: &FieldRef,
        entries_field: &FieldRef,
        key_plan: &FieldPlan,
        val_plan: &FieldPlan,
        offsets_ancestor: usize,
        validity_ancestor: ValidityBinding,
        ordered: bool,
        parent_slots: usize,
    ) -> Result<ArrayRef, ArrowError> {
        let DataType::Struct(entry_fields) = entries_field.data_type() else {
            return Err(ArrowError::UnsupportedType {
                field: field.name().clone(),
                reason: format!(
                    "expected Struct for Map entries, found {}",
                    entries_field.data_type()
                ),
            });
        };
        let offs_anc = self.take_ancestor(offsets_ancestor);
        check_len(field, offs_anc.slot_count, parent_slots)?;
        let nulls = match validity_ancestor.bound_id() {
            Some(id) => self.take_validity(id, parent_slots, field)?,
            None => None,
        };
        let child_slots = last_offset::<i32>(&offs_anc.buffer, parent_slots);

        let key_array = self.assemble_field(key_plan, child_slots, None)?;
        let val_array = self.assemble_field(val_plan, child_slots, None)?;
        if !entry_fields[0].is_nullable() {
            check_child_non_null(&entry_fields[0], &key_array, None)?;
        }
        if !entry_fields[1].is_nullable() {
            check_child_non_null(&entry_fields[1], &val_array, None)?;
        }
        let entries = unchecked::struct_array(
            entry_fields.clone(),
            vec![key_array, val_array],
            None,
            child_slots,
        );
        let offsets = unchecked::offset_buffer::<i32>(offs_anc.buffer, parent_slots, child_slots);
        Ok(unchecked::into_ref(unchecked::map_array(
            Arc::clone(entries_field),
            offsets,
            entries,
            nulls,
            ordered,
        )))
    }
}

/// Assembles every top-level Arrow column in `fields` from `decoded_leaves` and their
/// driven ancestor buffers.
pub(crate) fn assemble_columns(
    fields: &[FieldPlan],
    decoded_leaves: Vec<DecodedLeaf>,
    ancestor_count: usize,
    row_count: usize,
    row_ctx: RowIndexContext<'_>,
) -> Result<Vec<ArrayRef>, ArrowError> {
    let mut leaves: Vec<Option<ArrayRef>> = Vec::with_capacity(decoded_leaves.len());
    let mut ancestors: Vec<Option<DecodedAncestor>> = (0..ancestor_count).map(|_| None).collect();

    for leaf in decoded_leaves {
        leaves.push(Some(leaf.array));
        for (anc_id, anc) in leaf.ancestors {
            debug_assert!(anc_id < ancestors.len());
            ancestors[anc_id] = Some(anc);
        }
    }

    let mut state = AssemblyState {
        leaves,
        ancestors,
        row_ctx,
    };
    let mut columns = Vec::with_capacity(fields.len());
    for plan in fields {
        columns.push(state.assemble_field(plan, row_count, None)?);
    }
    Ok(columns)
}

fn build_file_row_index_array(row_ctx: RowIndexContext<'_>, row_count: usize) -> ArrayRef {
    let base = row_ctx
        .file_row_offset
        .saturating_add(row_ctx.batch_start_row);
    let mut values = Vec::with_capacity(row_count);
    if let Some(sel) = row_ctx.selection {
        let bytes = sel.bytes();
        let start_bit = sel.bit_offset() as usize;
        let total_bits = sel.row_count() as usize;
        let mut rel_row = 0_usize;
        while rel_row < total_bits {
            let bit_pos = start_bit + rel_row;
            let byte_idx = bit_pos / 8;
            let bit_in_byte = bit_pos % 8;
            let bits_in_this_byte = (8 - bit_in_byte).min(total_bits - rel_row);
            let mask = ((1_u16 << bits_in_this_byte) - 1) as u8;
            let mut active = (bytes[byte_idx] >> bit_in_byte) & mask;
            while active != 0 {
                let tz = active.trailing_zeros() as usize;
                let file_row = base.saturating_add((rel_row + tz) as u64);
                values.push(i64::try_from(file_row).unwrap_or(i64::MAX));
                active &= active - 1;
            }
            rel_row += bits_in_this_byte;
        }
    } else {
        for offset in 0..row_count {
            let file_row = base.saturating_add(offset as u64);
            values.push(i64::try_from(file_row).unwrap_or(i64::MAX));
        }
    }
    debug_assert_eq!(values.len(), row_count);
    Arc::new(Int64Array::from(values))
}

fn build_row_group_index_array(row_group_index: u32, row_count: usize) -> ArrayRef {
    let rg_i32 = i32::try_from(row_group_index).unwrap_or(i32::MAX);
    Arc::new(Int32Array::from(vec![rg_i32; row_count]))
}

fn check_len(field: &FieldRef, found: usize, expected: usize) -> Result<(), ArrowError> {
    if found != expected {
        return Err(ArrowError::IncompatibleSchema {
            field: field.name().clone(),
            arrow_type: field.data_type().clone(),
            reason: format!(
                "decoded array length {found} does not match expected slot count {expected}"
            ),
        });
    }
    Ok(())
}

/// Validates that a non-nullable child array has no nulls unmasked by `parent_nulls`.
fn check_child_non_null(
    field: &FieldRef,
    child: &ArrayRef,
    parent_nulls: Option<&NullBuffer>,
) -> Result<(), ArrowError> {
    if let Some(child_nulls) = child.nulls() {
        if child_nulls.null_count() == 0 {
            return Ok(());
        }
        let unmasked = match parent_nulls {
            None => true,
            Some(parent) => (0..child.len()).any(|i| child_nulls.is_null(i) && parent.is_valid(i)),
        };
        if unmasked {
            return Err(ArrowError::IncompatibleSchema {
                field: field.name().clone(),
                arrow_type: field.data_type().clone(),
                reason: "non-nullable nested field contains null values".to_owned(),
            });
        }
        return Ok(());
    }
    // `NullArray` has `nulls() == None` and `null_count() == 0`, while every slot is
    // logically null (`logical_null_count() == len()`).
    if child.logical_null_count() > 0
        && parent_nulls.is_none_or(|parent| parent.null_count() < child.len())
    {
        return Err(ArrowError::IncompatibleSchema {
            field: field.name().clone(),
            arrow_type: field.data_type().clone(),
            reason: "non-nullable nested field contains null values".to_owned(),
        });
    }
    Ok(())
}

/// Inserts `size` null/default padding slots for every null `FixedSizeList` row (which
/// Parquet stores with 0 elements) while preserving valid lists verbatim.
fn pad_fixed_size_list_child(
    field: &FieldRef,
    child: &ArrayRef,
    offsets: &ScalarBuffer<i32>,
    nulls: Option<&NullBuffer>,
    use_nulls: bool,
    parent_slots: usize,
    size: usize,
) -> Result<ArrayRef, ArrowError> {
    let Some(total_slots) = parent_slots.checked_mul(size) else {
        return Err(ArrowError::IncompatibleSchema {
            field: field.name().clone(),
            arrow_type: field.data_type().clone(),
            reason: format!("FixedSizeList padded length overflow: {parent_slots} * {size}"),
        });
    };
    if total_slots > i32::MAX as usize {
        return Err(ArrowError::IncompatibleSchema {
            field: field.name().clone(),
            arrow_type: field.data_type().clone(),
            reason: format!("FixedSizeList padded length {total_slots} exceeds i32::MAX"),
        });
    }
    let elem_bytes = estimated_element_bytes(child.data_type());
    let Some(padded_bytes) = total_slots.checked_mul(elem_bytes) else {
        return Err(ArrowError::IncompatibleSchema {
            field: field.name().clone(),
            arrow_type: field.data_type().clone(),
            reason: format!(
                "FixedSizeList padded size overflow: {total_slots} slots * {elem_bytes} bytes/slot"
            ),
        });
    };
    if padded_bytes > MAX_FIXED_SIZE_LIST_PAD_BYTES {
        return Err(ArrowError::IncompatibleSchema {
            field: field.name().clone(),
            arrow_type: field.data_type().clone(),
            reason: format!(
                "FixedSizeList padded allocation {padded_bytes} bytes exceeds limit \
                 {MAX_FIXED_SIZE_LIST_PAD_BYTES} bytes"
            ),
        });
    }
    let data = child.to_data();
    let mut mutable = MutableArrayData::new(vec![&data], true, total_slots);
    let mut i = 0;
    while i < parent_slots {
        let is_valid = nulls.is_none_or(|n| n.is_valid(i));
        if is_valid {
            // Coalesce consecutive valid lists into a single `try_extend` range.
            let run_start = offsets[i].as_usize();
            let mut j = i + 1;
            while j < parent_slots && nulls.is_none_or(|n| n.is_valid(j)) {
                j += 1;
            }
            let run_end = offsets[j].as_usize();
            mutable.try_extend(0, run_start, run_end)?;
            i = j;
        } else {
            // Coalesce consecutive null lists into a single `try_extend_nulls`.
            let mut j = i + 1;
            while j < parent_slots && nulls.is_some_and(|n| n.is_null(j)) {
                j += 1;
            }
            mutable.try_extend_nulls((j - i) * size)?;
            i = j;
        }
    }
    let frozen = mutable.freeze();
    let frozen = if use_nulls {
        frozen
    } else {
        // Non-nullable items inside a required `FixedSizeList` (masked by an enclosing
        // optional `Struct`) must carry no null bitmap; `try_extend_nulls` already wrote
        // zeroed default values for the padded slots.
        strip_padded_nulls(frozen, &data)?
    };
    Ok(make_array(frozen))
}

fn estimated_element_bytes(data_type: &DataType) -> usize {
    estimated_element_bytes_bounded(data_type, 0)
}

fn estimated_element_bytes_bounded(data_type: &DataType, depth: u16) -> usize {
    if depth >= PAD_TYPE_DEPTH_MAX {
        return usize::MAX;
    }
    let next_depth = depth + 1;
    match data_type {
        DataType::Null | DataType::Boolean | DataType::Int8 | DataType::UInt8 => 1,
        DataType::Int16 | DataType::UInt16 | DataType::Float16 => 2,
        DataType::Int32
        | DataType::UInt32
        | DataType::Float32
        | DataType::Date32
        | DataType::Time32(_)
        | DataType::Interval(IntervalUnit::YearMonth)
        | DataType::Decimal32(_, _)
        | DataType::Utf8
        | DataType::Binary
        | DataType::List(_)
        | DataType::Map(_, _) => 4,
        DataType::Int64
        | DataType::UInt64
        | DataType::Float64
        | DataType::Date64
        | DataType::Time64(_)
        | DataType::Timestamp(_, _)
        | DataType::Duration(_)
        | DataType::Interval(IntervalUnit::DayTime)
        | DataType::Decimal64(_, _)
        | DataType::LargeUtf8
        | DataType::LargeBinary
        | DataType::LargeList(_)
        | DataType::ListView(_) => 8,
        DataType::Decimal128(_, _)
        | DataType::Interval(IntervalUnit::MonthDayNano)
        | DataType::Utf8View
        | DataType::BinaryView
        | DataType::LargeListView(_) => 16,
        DataType::Decimal256(_, _) => 32,
        DataType::FixedSizeBinary(width) => usize::try_from(*width).unwrap_or(0).max(1),
        DataType::Dictionary(key_type, _) => estimated_element_bytes_bounded(key_type, next_depth),
        DataType::FixedSizeList(item_field, size) => {
            let count = usize::try_from(*size).unwrap_or(0);
            if count == 0 {
                1
            } else {
                estimated_element_bytes_bounded(item_field.data_type(), next_depth)
                    .saturating_mul(count)
                    .max(1)
            }
        }
        DataType::Struct(fields) => {
            let mut total: usize = 0;
            for child in fields {
                total = total.saturating_add(estimated_element_bytes_bounded(
                    child.data_type(),
                    next_depth,
                ));
            }
            total.max(1)
        }
        DataType::Union(fields, mode) => {
            let mut total: usize = match mode {
                UnionMode::Sparse => 1,
                UnionMode::Dense => 5,
            };
            for (_, child) in fields.iter() {
                total = total.saturating_add(estimated_element_bytes_bounded(
                    child.data_type(),
                    next_depth,
                ));
            }
            total.max(1)
        }
        DataType::RunEndEncoded(run_ends, values) => {
            estimated_element_bytes_bounded(run_ends.data_type(), next_depth)
                .saturating_add(estimated_element_bytes_bounded(
                    values.data_type(),
                    next_depth,
                ))
                .max(1)
        }
    }
}

fn strip_padded_nulls(
    data: arrow_data::ArrayData,
    original: &arrow_data::ArrayData,
) -> Result<arrow_data::ArrayData, arrow_schema::ArrowError> {
    strip_padded_nulls_bounded(data, original, 0)
}

fn strip_padded_nulls_bounded(
    data: arrow_data::ArrayData,
    original: &arrow_data::ArrayData,
    depth: u16,
) -> Result<arrow_data::ArrayData, arrow_schema::ArrowError> {
    if original.nulls().is_some() || depth >= PAD_TYPE_DEPTH_MAX {
        return Ok(data);
    }
    let next_depth = depth + 1;
    match data.data_type() {
        DataType::Null => Ok(data),
        DataType::Dictionary(_, _) => {
            // Never strip nulls from a dictionary whose values array is empty: padded
            // keys are `0`, which would become out-of-bounds non-null indices (`0 >= 0`).
            // Leave the dictionary values child untouched because padding only extends keys.
            if data
                .child_data()
                .first()
                .is_some_and(arrow_data::ArrayData::is_empty)
            {
                return Ok(data);
            }
            data.into_builder().nulls(None).build()
        }
        DataType::Struct(fields) => {
            let child_data: Vec<arrow_data::ArrayData> = data
                .child_data()
                .iter()
                .zip(original.child_data())
                .map(|(child, orig_child)| {
                    strip_padded_nulls_bounded(child.clone(), orig_child, next_depth)
                })
                .collect::<Result<_, _>>()?;
            let must_keep_nulls = fields
                .iter()
                .zip(&child_data)
                .any(|(f, c)| !f.is_nullable() && array_data_has_logical_nulls(c));
            let builder = data.into_builder().child_data(child_data);
            if must_keep_nulls {
                builder.build()
            } else {
                builder.nulls(None).build()
            }
        }
        DataType::FixedSizeList(item_field, _) => {
            let child_data: Vec<arrow_data::ArrayData> = data
                .child_data()
                .iter()
                .zip(original.child_data())
                .map(|(child, orig_child)| {
                    strip_padded_nulls_bounded(child.clone(), orig_child, next_depth)
                })
                .collect::<Result<_, _>>()?;
            let must_keep_nulls = !item_field.is_nullable()
                && child_data.first().is_some_and(array_data_has_logical_nulls);
            let builder = data.into_builder().child_data(child_data);
            if must_keep_nulls {
                builder.build()
            } else {
                builder.nulls(None).build()
            }
        }
        _ => data.into_builder().nulls(None).build(),
    }
}

fn array_data_has_logical_nulls(data: &arrow_data::ArrayData) -> bool {
    data.null_count() > 0 || (matches!(data.data_type(), DataType::Null) && !data.is_empty())
}

fn last_offset<O: OffsetSizeTrait>(buffer: &Buffer, slot_count: usize) -> usize {
    let scalar = ScalarBuffer::<O>::new(buffer.clone(), 0, slot_count + 1);
    scalar[slot_count].as_usize()
}

/// Converts monotonic `O` offsets `[0..=len]` into `(offsets[0..len], sizes[0..len])` for
/// Arrow `ListView` / `LargeListView` without touching the child array.
fn offsets_to_view_buffers<O: OffsetSizeTrait>(
    buffer: &Buffer,
    slot_count: usize,
) -> (ScalarBuffer<O>, ScalarBuffer<O>) {
    let full = ScalarBuffer::<O>::new(buffer.clone(), 0, slot_count + 1);
    let sizes_buf = MutableBuffer::from_iter((0..slot_count).map(|i| full[i + 1] - full[i]));
    let offsets = full.slice(0, slot_count);
    let sizes = ScalarBuffer::<O>::new(Buffer::from(sizes_buf), 0, slot_count);
    (offsets, sizes)
}
