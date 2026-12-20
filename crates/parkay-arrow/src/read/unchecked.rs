//! Audited zero-rescan Arrow array constructors.
//!
//! This module is the **only** place in the workspace that invokes `unsafe` code. Every
//! `unsafe` block wraps an `arrow-array` or `arrow-buffer` `*_unchecked` constructor whose
//! invariants `parkay` core has already established while decoding the page:
//!
//! - Validity bitmaps have exact `null_count` zero bits tracked during level decoding.
//! - UTF-8 bytes were validated in-place via `simdutf8` (`ReadOptions::with_validate_utf8(true)`).
//! - Offsets (`i32` / `i64`) are monotonic, start at `0`, and end at the data/child length.
//! - German-style views (`u128`) have zero-padded inline payloads (`<= 12` bytes), valid
//!   4-byte prefixes, valid `(buffer_index, offset)` references, and zeroed null slots.
//! - Dictionary codes were bounds-checked against the dictionary length per block during RLE
//!   decoding.
//!
//! Each wrapper asserts all O(1) structural bounds in every build and runs Arrow's full
//! O(N) `validate_full()` oracle in debug/test builds (`#[cfg(debug_assertions)]`).

#![expect(
    unsafe_code,
    reason = "sole audited boundary wrapping arrow-rs *_unchecked constructors to avoid O(N) rescans of invariants parkay already proved"
)]

use std::sync::Arc;

use arrow_array::types::{ArrowDictionaryKeyType, ByteArrayType, ByteViewType};
use arrow_array::{
    Array, ArrayRef, DictionaryArray, FixedSizeListArray, GenericByteArray, GenericByteViewArray,
    GenericListArray, GenericListViewArray, MapArray, OffsetSizeTrait, PrimitiveArray, RecordBatch,
    RecordBatchOptions, StructArray,
};
use arrow_buffer::{
    ArrowNativeType, BooleanBuffer, Buffer, NullBuffer, OffsetBuffer, ScalarBuffer,
};
use arrow_data::ArrayData;
use arrow_schema::{FieldRef, Fields, SchemaRef};

/// Verifies every Arrow invariant in debug/test builds so any bug in `parkay` or
/// `parkay-arrow` is caught immediately as a test failure rather than silent UB.
#[inline]
fn debug_validate(data: &ArrayData) {
    #[cfg(debug_assertions)]
    {
        if let Err(err) = data.validate_full() {
            panic!("parkay-arrow debug invariant violation: {err}");
        }
    }
    #[cfg(not(debug_assertions))]
    let _ = data;
}

/// Wraps a decoded validity bitmap buffer into an optional [`NullBuffer`] without
/// rescanning set bits, dropping the buffer entirely when `null_count == 0`.
///
/// # Preconditions (caller / `parkay` invariant)
/// - `buffer` holds at least `slot_count.div_ceil(8)` bytes whose first `slot_count` bits
///   contain exactly `null_count` zero bits.
pub(crate) fn null_buffer(
    buffer: Buffer,
    slot_count: usize,
    null_count: usize,
) -> Option<NullBuffer> {
    if null_count == 0 {
        return None;
    }
    assert!(
        null_count <= slot_count,
        "null_count ({null_count}) exceeds slot_count ({slot_count})"
    );
    assert!(
        buffer.len() >= slot_count.div_ceil(8),
        "validity buffer too short: {} < {}",
        buffer.len(),
        slot_count.div_ceil(8)
    );
    let bools = BooleanBuffer::new(buffer, 0, slot_count);
    debug_assert_eq!(
        slot_count - bools.count_set_bits(),
        null_count,
        "parkay null_count disagreed with decoded validity bitmap"
    );
    // SAFETY: `null_count <= slot_count`, `bools` has length `slot_count`, and `parkay`
    // tracks the exact zero-bit count while writing the validity bitmap (verified in debug
    // builds above).
    Some(unsafe { NullBuffer::new_unchecked(bools, null_count) })
}

/// Wraps a decoded `i32` or `i64` offsets buffer produced by `parkay` into an
/// [`OffsetBuffer`] without rescanning monotonicity.
///
/// # Preconditions (caller / `parkay` invariant)
/// - `buffer` holds at least `slot_count + 1` monotonically non-decreasing `O` values
///   in `0..=child_len`.
pub(crate) fn offset_buffer<O: OffsetSizeTrait>(
    buffer: Buffer,
    slot_count: usize,
    child_len: usize,
) -> OffsetBuffer<O> {
    let Some(needed_entries) = slot_count.checked_add(1) else {
        panic!("offset entry count overflow");
    };
    let Some(needed_bytes) = needed_entries.checked_mul(size_of::<O>()) else {
        panic!("offset byte size overflow");
    };
    assert!(
        buffer.len() >= needed_bytes,
        "offset buffer too short: {} < {needed_bytes}",
        buffer.len()
    );
    let scalar: ScalarBuffer<O> = ScalarBuffer::new(buffer, 0, needed_entries);
    assert_eq!(
        scalar[0].as_usize(),
        0,
        "decoded offsets must start at 0, found {}",
        scalar[0].as_usize()
    );
    assert!(
        scalar[slot_count].as_usize() <= child_len,
        "final offset ({}) exceeds data/child length ({child_len})",
        scalar[slot_count].as_usize()
    );
    // SAFETY: `scalar` has length `slot_count + 1 >= 1`, starts at 0, ends within
    // `child_len`, and `parkay` guarantees monotonic non-decreasing offsets.
    unsafe { OffsetBuffer::new_unchecked(scalar) }
}

/// Wraps decoded offsets, values bytes, and optional validity into a [`GenericByteArray`]
/// (`StringArray`, `LargeStringArray`, `BinaryArray`, or `LargeBinaryArray`) without
/// rescanning offsets or UTF-8.
///
/// # Preconditions
/// - For UTF-8 types, `parkay` decoded `values` with `validate_utf8 = true`.
pub(crate) fn byte_array<T: ByteArrayType>(
    offsets: OffsetBuffer<T::Offset>,
    values: Buffer,
    nulls: Option<NullBuffer>,
) -> GenericByteArray<T> {
    let len = offsets.len() - 1;
    if let Some(ref null_buf) = nulls {
        assert_eq!(null_buf.len(), len, "null buffer length mismatch");
    }
    assert!(
        offsets[len].as_usize() <= values.len(),
        "last offset ({}) exceeds values length ({})",
        offsets[len].as_usize(),
        values.len()
    );
    // SAFETY: `offsets` is valid (`OffsetBuffer`), `offsets[len] <= values.len()`,
    // `nulls` length matches `len`, and UTF-8 (when `T` is a string type) was validated by
    // `parkay` via `simdutf8`.
    let array = unsafe { GenericByteArray::<T>::new_unchecked(offsets, values, nulls) };
    debug_validate(&array.to_data());
    array
}

/// Wraps decoded 16-byte German-style views, data buffers, and optional validity into a
/// [`GenericByteViewArray`] (`StringViewArray` or `BinaryViewArray`) without rescanning
/// views or UTF-8.
///
/// # Preconditions
/// - `views` and `buffers` were produced by `parkay` under `BinaryLayout::View` (with
///   `validate_utf8 = true` for `StringViewArray`).
pub(crate) fn byte_view_array<T: ByteViewType>(
    views: ScalarBuffer<u128>,
    buffers: Vec<Buffer>,
    nulls: Option<NullBuffer>,
) -> GenericByteViewArray<T> {
    if let Some(ref null_buf) = nulls {
        assert_eq!(null_buf.len(), views.len(), "null buffer length mismatch");
    }
    // SAFETY: `parkay` writes valid 16-byte German-style views with zero-padded inline
    // payloads (<= 12 B), valid 4-byte prefixes and `(buffer_index, offset)` references into
    // `buffers`, zeroed null slots, and `simdutf8`-validated bytes for UTF-8 columns.
    let array = unsafe { GenericByteViewArray::<T>::new_unchecked(views, buffers.into(), nulls) };
    debug_validate(&array.to_data());
    array
}

/// Wraps a decoded child array and monotonic offsets into a [`GenericListArray`]
/// (`ListArray` or `LargeListArray`).
pub(crate) fn list_array<O: OffsetSizeTrait>(
    field: FieldRef,
    offsets: OffsetBuffer<O>,
    values: ArrayRef,
    nulls: Option<NullBuffer>,
) -> GenericListArray<O> {
    let len = offsets.len() - 1;
    if let Some(ref null_buf) = nulls {
        assert_eq!(null_buf.len(), len, "list null buffer length mismatch");
    }
    assert!(
        offsets[len].as_usize() <= values.len(),
        "list final offset ({}) exceeds child length ({})",
        offsets[len].as_usize(),
        values.len()
    );
    // SAFETY: `offsets` is monotonic and bounded by `values.len()`, `field` matches
    // `values.data_type()`, and `nulls` length matches `len`.
    let array = unsafe { GenericListArray::<O>::new_unchecked(field, offsets, values, nulls) };
    debug_validate(&array.to_data());
    array
}

/// Wraps a decoded child array, offsets, and sizes into a [`GenericListViewArray`]
/// (`ListViewArray` or `LargeListViewArray`).
pub(crate) fn list_view_array<O: OffsetSizeTrait>(
    field: FieldRef,
    offsets: ScalarBuffer<O>,
    sizes: ScalarBuffer<O>,
    values: ArrayRef,
    nulls: Option<NullBuffer>,
) -> GenericListViewArray<O> {
    assert_eq!(
        offsets.len(),
        sizes.len(),
        "list view offsets/sizes length mismatch"
    );
    if let Some(ref null_buf) = nulls {
        assert_eq!(
            null_buf.len(),
            offsets.len(),
            "list view null buffer length mismatch"
        );
    }
    // SAFETY: `offsets` and `sizes` were derived directly from a valid monotonic
    // `OffsetBuffer` bounded by `values.len()`.
    let array =
        unsafe { GenericListViewArray::<O>::new_unchecked(field, offsets, sizes, values, nulls) };
    debug_validate(&array.to_data());
    array
}

/// Wraps a decoded child array into a [`FixedSizeListArray`].
pub(crate) fn fixed_size_list_array(
    field: FieldRef,
    size: i32,
    values: ArrayRef,
    nulls: Option<NullBuffer>,
    len: usize,
) -> FixedSizeListArray {
    let Ok(size_usize) = usize::try_from(size) else {
        panic!("fixed-size list size must be non-negative, found {size}");
    };
    let expected_values = len
        .checked_mul(size_usize)
        .unwrap_or_else(|| panic!("fixed-size list child length overflow: {len} * {size_usize}"));
    assert_eq!(
        values.len(),
        expected_values,
        "fixed-size list child length mismatch"
    );
    if let Some(ref null_buf) = nulls {
        assert_eq!(null_buf.len(), len, "fixed-size list null length mismatch");
    }
    // SAFETY: `size >= 0`, `values.len() == len * size`, `nulls` (if present) has length
    // `len`, and `field` matches `values.data_type()`.
    let array = unsafe { FixedSizeListArray::new_unchecked(field, size, values, nulls, len) };
    debug_validate(&array.to_data());
    array
}

/// Wraps a decoded entries [`StructArray`] and monotonic 32-bit offsets into a [`MapArray`].
pub(crate) fn map_array(
    field: FieldRef,
    offsets: OffsetBuffer<i32>,
    entries: StructArray,
    nulls: Option<NullBuffer>,
    ordered: bool,
) -> MapArray {
    let len = offsets.len() - 1;
    if let Some(ref null_buf) = nulls {
        assert_eq!(null_buf.len(), len, "map null buffer length mismatch");
    }
    assert_eq!(
        entries.num_columns(),
        2,
        "map entries struct must have 2 fields"
    );
    assert!(
        offsets[len].as_usize() <= entries.len(),
        "map final offset ({}) exceeds entries length ({})",
        offsets[len].as_usize(),
        entries.len()
    );
    // SAFETY: `offsets` is monotonic and bounded by `entries.len()`, `entries` is a
    // 2-column struct matching `field`, and `nulls` length matches `len`.
    let array = unsafe { MapArray::new_unchecked(field, offsets, entries, nulls, ordered) };
    debug_validate(&array.to_data());
    array
}

/// Wraps decoded child arrays and optional struct-level validity into a [`StructArray`].
pub(crate) fn struct_array(
    fields: Fields,
    arrays: Vec<ArrayRef>,
    nulls: Option<NullBuffer>,
    row_count: usize,
) -> StructArray {
    assert_eq!(
        fields.len(),
        arrays.len(),
        "struct fields/arrays count mismatch"
    );
    if fields.is_empty() {
        return StructArray::new_empty_fields(row_count, nulls);
    }
    for array in &arrays {
        assert_eq!(array.len(), row_count, "struct child length mismatch");
    }
    if let Some(ref null_buf) = nulls {
        assert_eq!(
            null_buf.len(),
            row_count,
            "struct null buffer length mismatch"
        );
    }
    // SAFETY: `fields.len() == arrays.len() > 0`, every child has length `row_count`,
    // `nulls` (if present) has length `row_count`, and each field's data type matches its
    // corresponding child array.
    let array = unsafe { StructArray::new_unchecked(fields, arrays, nulls) };
    debug_validate(&array.to_data());
    array
}

/// Wraps decoded dictionary keys and dictionary values into a [`DictionaryArray`] without
/// rescanning every key against `values.len()`.
///
/// # Preconditions
/// - Every valid (non-null) key in `keys` was bounds-checked to `0 <= k < values.len()`
///   during `parkay`'s dictionary RLE decoding.
pub(crate) fn dictionary_array<K: ArrowDictionaryKeyType>(
    keys: PrimitiveArray<K>,
    values: ArrayRef,
) -> DictionaryArray<K> {
    assert!(
        !values.is_empty() || keys.null_count() == keys.len(),
        "dictionary array has non-null keys with empty dictionary values"
    );
    // SAFETY: `parkay` validates every non-null dictionary code `< values.len()` per block
    // before writing it into `keys`, and above we verify an empty dictionary has only null keys.
    let array = unsafe { DictionaryArray::<K>::new_unchecked(keys, values) };
    debug_validate(&array.to_data());
    array
}

/// Builds a [`RecordBatch`] from already-aligned columns and `row_count` (handling
/// zero-column projections cleanly).
pub(crate) fn record_batch(
    schema: SchemaRef,
    columns: Vec<ArrayRef>,
    row_count: usize,
) -> Result<RecordBatch, arrow_schema::ArrowError> {
    let options = RecordBatchOptions::new().with_row_count(Some(row_count));
    RecordBatch::try_new_with_options(schema, columns, &options)
}

/// Helper to box any concrete Arrow array as an [`ArrayRef`].
#[inline]
pub(crate) fn into_ref<A: Array + 'static>(array: A) -> ArrayRef {
    Arc::new(array)
}

#[cfg(test)]
mod tests {
    use arrow_array::types::{StringViewType, UInt8Type, Utf8Type};
    use arrow_array::{Int32Array, LargeStringArray, StringArray};
    use arrow_buffer::MutableBuffer;
    use arrow_schema::{DataType, Field, Schema};

    use super::*;

    #[test]
    fn null_buffer_drops_all_valid_and_preserves_nulls() {
        let valid = Buffer::from_slice_ref([0b0000_1111_u8]);
        assert!(null_buffer(valid, 4, 0).is_none());

        let with_null = Buffer::from_slice_ref([0b0000_1011_u8]);
        let nulls = null_buffer(with_null, 4, 1).unwrap();
        assert_eq!(nulls.len(), 4);
        assert_eq!(nulls.null_count(), 1);
        assert!(nulls.is_valid(0));
        assert!(nulls.is_valid(1));
        assert!(nulls.is_null(2));
        assert!(nulls.is_valid(3));

        // All-null and non-byte-aligned trailing bits (`slot_count = 10`).
        let all_null = Buffer::from_slice_ref([0x00_u8, 0b1111_1100_u8]);
        let nulls_all = null_buffer(all_null, 10, 10).unwrap();
        assert_eq!(nulls_all.len(), 10);
        assert_eq!(nulls_all.null_count(), 10);
        for i in 0..10 {
            assert!(nulls_all.is_null(i));
        }
    }

    #[test]
    fn byte_and_large_byte_arrays_validate() {
        let offs32 = offset_buffer::<i32>(Buffer::from_slice_ref([0_i32, 2, 2, 5]), 3, 5);
        let vals = Buffer::from_slice_ref(b"hibye");
        let nulls = null_buffer(Buffer::from_slice_ref([0b101_u8]), 3, 1);
        let arr: StringArray = byte_array::<Utf8Type>(offs32, vals.clone(), nulls.clone());
        assert_eq!(arr.len(), 3);
        assert_eq!(arr.value(0), "hi");
        assert!(arr.is_null(1));
        assert_eq!(arr.value(2), "bye");

        let offs64 = offset_buffer::<i64>(Buffer::from_slice_ref([0_i64, 2, 2, 5]), 3, 5);
        let large: LargeStringArray = byte_array(offs64, vals, nulls);
        assert_eq!(large.value(0), "hi");
        assert!(large.is_null(1));
        assert_eq!(large.value(2), "bye");
    }

    #[test]
    fn byte_view_array_validates_inline_and_ool() {
        let mut ool = MutableBuffer::from_len_zeroed(16);
        ool.as_slice_mut()[..16].copy_from_slice(b"0123456789abcdef");
        let ool_buf = Buffer::from(ool);

        // View 0: inline "hi" (len 2)
        let mut v0 = [0_u8; 16];
        v0[..4].copy_from_slice(&2_u32.to_le_bytes());
        v0[4..6].copy_from_slice(b"hi");
        // View 1: null (zeroed)
        let v1 = [0_u8; 16];
        // View 2: out-of-line "0123456789abcdef" (len 16, prefix "0123", buf 0, off 0)
        let mut v2 = [0_u8; 16];
        v2[..4].copy_from_slice(&16_u32.to_le_bytes());
        v2[4..8].copy_from_slice(b"0123");
        v2[8..12].copy_from_slice(&0_u32.to_le_bytes());
        v2[12..16].copy_from_slice(&0_u32.to_le_bytes());

        let mut views_raw = MutableBuffer::from_len_zeroed(48);
        views_raw.as_slice_mut()[..16].copy_from_slice(&v0);
        views_raw.as_slice_mut()[16..32].copy_from_slice(&v1);
        views_raw.as_slice_mut()[32..48].copy_from_slice(&v2);
        let views = ScalarBuffer::<u128>::new(Buffer::from(views_raw), 0, 3);
        let nulls = null_buffer(Buffer::from_slice_ref([0b101_u8]), 3, 1);

        let arr = byte_view_array::<StringViewType>(views, vec![ool_buf], nulls);
        assert_eq!(arr.value(0), "hi");
        assert!(arr.is_null(1));
        assert_eq!(arr.value(2), "0123456789abcdef");
    }

    #[test]
    fn nested_and_dictionary_wrappers_validate() {
        let child = into_ref(Int32Array::from(vec![10, 20, 30, 40]));
        let item_field = Arc::new(Field::new("item", DataType::Int32, false));

        // List: [[10, 20], [], [30, 40]]
        let list_offs = offset_buffer::<i32>(Buffer::from_slice_ref([0_i32, 2, 2, 4]), 3, 4);
        let list = list_array(Arc::clone(&item_field), list_offs, Arc::clone(&child), None);
        assert_eq!(list.len(), 3);

        // ListView: same logical data
        let lv_offs = ScalarBuffer::<i32>::from(vec![0, 2, 2]);
        let lv_sizes = ScalarBuffer::<i32>::from(vec![2, 0, 2]);
        let lv = list_view_array(
            Arc::clone(&item_field),
            lv_offs,
            lv_sizes,
            Arc::clone(&child),
            None,
        );
        assert_eq!(lv.len(), 3);

        // FixedSizeList(2): [[10, 20], [30, 40]]
        let fsl = fixed_size_list_array(Arc::clone(&item_field), 2, Arc::clone(&child), None, 2);
        assert_eq!(fsl.len(), 2);

        // Struct + empty Struct
        let s_fields = Fields::from(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
        ]);
        let st = struct_array(
            s_fields,
            vec![Arc::clone(&child), Arc::clone(&child)],
            None,
            4,
        );
        assert_eq!(st.len(), 4);
        let empty = struct_array(Fields::empty(), vec![], None, 5);
        assert_eq!(empty.len(), 5);

        // Map
        let entry_fields = Fields::from(vec![
            Field::new("key", DataType::Int32, false),
            Field::new("value", DataType::Int32, true),
        ]);
        let entries = struct_array(
            entry_fields.clone(),
            vec![Arc::clone(&child), child],
            None,
            4,
        );
        let map_field = Arc::new(Field::new("entries", DataType::Struct(entry_fields), false));
        let map_offs = offset_buffer::<i32>(Buffer::from_slice_ref([0_i32, 1, 4]), 2, 4);
        let map = map_array(map_field, map_offs, entries, None, false);
        assert_eq!(map.len(), 2);

        // Dictionary
        let dict_values = into_ref(StringArray::from(vec!["a", "b"]));
        let keys = PrimitiveArray::<UInt8Type>::from(vec![Some(0), None, Some(1)]);
        let dict = dictionary_array(keys, dict_values);
        assert_eq!(dict.len(), 3);

        // RecordBatch (including 0-column batch)
        let batch = record_batch(Arc::new(Schema::empty()), vec![], 7).unwrap();
        assert_eq!(batch.num_rows(), 7);
        assert_eq!(batch.num_columns(), 0);
    }
}
