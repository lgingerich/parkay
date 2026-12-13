//! Bottom-up zero-copy Arrow assembly of nested and repeated columns (`Struct`, `List`,
//! `LargeList`, `ListView`, `LargeListView`, `FixedSizeList`, `Map`, and `Null`) from
//! decoded leaf arrays and single-driver ancestor buffers.

use std::sync::Arc;

use arrow_array::{Array, ArrayRef, NullArray, OffsetSizeTrait, make_array};
use arrow_buffer::{ArrowNativeType, Buffer, NullBuffer, ScalarBuffer};
use arrow_data::transform::MutableArrayData;
use arrow_schema::{DataType, FieldRef};

use super::leaf::{DecodedAncestor, DecodedLeaf};
use crate::ArrowError;
use crate::schema::{AncestorPlanKind, FieldPlan};
use crate::unchecked;

/// Assembles every top-level Arrow column in `fields` from `decoded_leaves` and their
/// driven ancestor buffers.
pub(crate) fn assemble_columns(
    fields: &[FieldPlan],
    decoded_leaves: Vec<DecodedLeaf>,
    ancestor_count: usize,
    row_count: usize,
) -> Result<Vec<ArrayRef>, ArrowError> {
    let mut leaf_arrays: Vec<Option<ArrayRef>> = Vec::with_capacity(decoded_leaves.len());
    let mut ancestors: Vec<Option<DecodedAncestor>> = (0..ancestor_count).map(|_| None).collect();

    for leaf in decoded_leaves {
        leaf_arrays.push(Some(leaf.array));
        for (anc_id, anc) in leaf.ancestors {
            debug_assert!(anc_id < ancestors.len());
            ancestors[anc_id] = Some(anc);
        }
    }

    let mut columns = Vec::with_capacity(fields.len());
    for plan in fields {
        columns.push(assemble_field(
            plan,
            &mut leaf_arrays,
            &mut ancestors,
            row_count,
        )?);
    }
    Ok(columns)
}

fn assemble_field(
    plan: &FieldPlan,
    leaves: &mut [Option<ArrayRef>],
    ancestors: &mut [Option<DecodedAncestor>],
    parent_slots: usize,
) -> Result<ArrayRef, ArrowError> {
    match plan {
        FieldPlan::Leaf { leaf_id, .. } => Ok(take_leaf(leaves, *leaf_id)),
        FieldPlan::Null { leaf_id, .. } => {
            if let Some(id) = leaf_id {
                Ok(take_leaf(leaves, *id))
            } else {
                Ok(Arc::new(NullArray::new(parent_slots)))
            }
        }
        FieldPlan::Struct {
            field,
            children,
            validity_ancestor,
            ..
        } => {
            let DataType::Struct(sub_fields) = field.data_type() else {
                return Err(ArrowError::UnsupportedType {
                    field: field.name().clone(),
                    reason: format!("expected Struct data type, found {}", field.data_type()),
                });
            };
            let mut child_arrays = Vec::with_capacity(children.len());
            for child in children {
                child_arrays.push(assemble_field(child, leaves, ancestors, parent_slots)?);
            }
            let nulls = validity_ancestor.and_then(|id| take_validity(ancestors, id, parent_slots));
            Ok(unchecked::into_ref(unchecked::struct_array(
                sub_fields.clone(),
                child_arrays,
                nulls,
                parent_slots,
            )))
        }
        FieldPlan::List {
            field,
            item,
            offsets_ancestor,
            validity_ancestor,
            large,
            view,
            ..
        } => assemble_list(
            field,
            item,
            *offsets_ancestor,
            *validity_ancestor,
            (*large, *view),
            leaves,
            ancestors,
            parent_slots,
        ),
        FieldPlan::FixedSizeList {
            field,
            item,
            size,
            offsets_ancestor,
            validity_ancestor,
            ..
        } => assemble_fixed_size_list(
            field,
            item,
            *size,
            *offsets_ancestor,
            *validity_ancestor,
            leaves,
            ancestors,
            parent_slots,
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
        } => assemble_map(
            field,
            entries_field,
            (key, value),
            (*offsets_ancestor, *validity_ancestor, *ordered),
            leaves,
            ancestors,
            parent_slots,
        ),
    }
}

fn take_leaf(leaves: &mut [Option<ArrayRef>], leaf_id: usize) -> ArrayRef {
    let Some(array) = leaves[leaf_id].take() else {
        panic!("leaf {leaf_id} already consumed during assembly");
    };
    array
}

fn take_ancestor(ancestors: &mut [Option<DecodedAncestor>], id: usize) -> DecodedAncestor {
    let Some(anc) = ancestors[id].take() else {
        panic!("ancestor {id} missing or already consumed during assembly");
    };
    anc
}

fn take_validity(
    ancestors: &mut [Option<DecodedAncestor>],
    id: usize,
    expected_slots: usize,
) -> Option<NullBuffer> {
    let anc = take_ancestor(ancestors, id);
    debug_assert_eq!(anc.kind, AncestorPlanKind::Validity);
    debug_assert_eq!(anc.slot_count, expected_slots);
    unchecked::null_buffer(anc.buffer, expected_slots, anc.null_count)
}

#[expect(
    clippy::too_many_arguments,
    reason = "dispatches list assembly state cleanly"
)]
fn assemble_list(
    field: &FieldRef,
    item: &FieldPlan,
    offsets_ancestor: usize,
    validity_ancestor: Option<usize>,
    flags: (bool, bool),
    leaves: &mut [Option<ArrayRef>],
    ancestors: &mut [Option<DecodedAncestor>],
    parent_slots: usize,
) -> Result<ArrayRef, ArrowError> {
    let (large, view) = flags;
    let offs_anc = take_ancestor(ancestors, offsets_ancestor);
    let nulls = validity_ancestor.and_then(|id| take_validity(ancestors, id, parent_slots));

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

    if large {
        debug_assert_eq!(offs_anc.kind, AncestorPlanKind::Offsets64);
        let child_slots = last_offset::<i64>(&offs_anc.buffer, parent_slots);
        let child = assemble_field(item, leaves, ancestors, child_slots)?;
        if view {
            let (offsets, sizes) = offsets_to_view_buffers::<i64>(&offs_anc.buffer, parent_slots);
            Ok(unchecked::into_ref(unchecked::list_view_array::<i64>(
                item_field, offsets, sizes, child, nulls,
            )))
        } else {
            let offsets =
                unchecked::offset_buffer::<i64>(offs_anc.buffer, parent_slots, child.len());
            Ok(unchecked::into_ref(unchecked::list_array::<i64>(
                item_field, offsets, child, nulls,
            )))
        }
    } else {
        debug_assert_eq!(offs_anc.kind, AncestorPlanKind::Offsets32);
        let child_slots = last_offset::<i32>(&offs_anc.buffer, parent_slots);
        let child = assemble_field(item, leaves, ancestors, child_slots)?;
        if view {
            let (offsets, sizes) = offsets_to_view_buffers::<i32>(&offs_anc.buffer, parent_slots);
            Ok(unchecked::into_ref(unchecked::list_view_array::<i32>(
                item_field, offsets, sizes, child, nulls,
            )))
        } else {
            let offsets =
                unchecked::offset_buffer::<i32>(offs_anc.buffer, parent_slots, child.len());
            Ok(unchecked::into_ref(unchecked::list_array::<i32>(
                item_field, offsets, child, nulls,
            )))
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "dispatches fixed-size list assembly cleanly"
)]
fn assemble_fixed_size_list(
    field: &FieldRef,
    item: &FieldPlan,
    size: i32,
    offsets_ancestor: usize,
    validity_ancestor: Option<usize>,
    leaves: &mut [Option<ArrayRef>],
    ancestors: &mut [Option<DecodedAncestor>],
    parent_slots: usize,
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
    let offs_anc = take_ancestor(ancestors, offsets_ancestor);
    let nulls = validity_ancestor.and_then(|id| take_validity(ancestors, id, parent_slots));
    let offs_scalar = ScalarBuffer::<i32>::new(offs_anc.buffer, 0, parent_slots + 1);
    let child_slots = offs_scalar[parent_slots].as_usize();
    let child = assemble_field(item, leaves, ancestors, child_slots)?;

    let size_usize = usize::try_from(size).unwrap_or(0);
    let mut needs_padding = false;
    for i in 0..parent_slots {
        let len_i = (offs_scalar[i + 1] - offs_scalar[i]).as_usize();
        let is_valid = nulls.as_ref().is_none_or(|n| n.is_valid(i));
        if is_valid {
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

    let final_child = if needs_padding && size_usize > 0 {
        pad_fixed_size_list_child(
            &child,
            &offs_scalar,
            nulls.as_ref(),
            parent_slots,
            size_usize,
        )?
    } else {
        child
    };

    Ok(unchecked::into_ref(unchecked::fixed_size_list_array(
        Arc::clone(item_field),
        size,
        final_child,
        nulls,
        parent_slots,
    )))
}

/// Inserts `size` null/default padding slots for every null `FixedSizeList` row (which
/// Parquet stores with 0 elements) while preserving valid lists verbatim.
fn pad_fixed_size_list_child(
    child: &ArrayRef,
    offsets: &ScalarBuffer<i32>,
    nulls: Option<&NullBuffer>,
    parent_slots: usize,
    size: usize,
) -> Result<ArrayRef, ArrowError> {
    let data = child.to_data();
    let mut mutable = MutableArrayData::new(vec![&data], true, parent_slots * size);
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
    Ok(make_array(mutable.freeze()))
}

fn assemble_map(
    field: &FieldRef,
    entries_field: &FieldRef,
    children: (&FieldPlan, &FieldPlan),
    meta: (usize, Option<usize>, bool),
    leaves: &mut [Option<ArrayRef>],
    ancestors: &mut [Option<DecodedAncestor>],
    parent_slots: usize,
) -> Result<ArrayRef, ArrowError> {
    let (key_plan, val_plan) = children;
    let (offsets_ancestor, validity_ancestor, ordered) = meta;
    let DataType::Struct(entry_fields) = entries_field.data_type() else {
        return Err(ArrowError::UnsupportedType {
            field: field.name().clone(),
            reason: format!(
                "expected Struct for Map entries, found {}",
                entries_field.data_type()
            ),
        });
    };
    let offs_anc = take_ancestor(ancestors, offsets_ancestor);
    let nulls = validity_ancestor.and_then(|id| take_validity(ancestors, id, parent_slots));
    let child_slots = last_offset::<i32>(&offs_anc.buffer, parent_slots);

    let key_array = assemble_field(key_plan, leaves, ancestors, child_slots)?;
    let val_array = assemble_field(val_plan, leaves, ancestors, child_slots)?;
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
    let mut sizes_vec = Vec::with_capacity(slot_count);
    for i in 0..slot_count {
        sizes_vec.push(full[i + 1] - full[i]);
    }
    let offsets = ScalarBuffer::<O>::new(buffer.clone(), 0, slot_count);
    let sizes = ScalarBuffer::<O>::from(sizes_vec);
    (offsets, sizes)
}
