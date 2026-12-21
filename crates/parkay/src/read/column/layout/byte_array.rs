//! Arrow variable-width `BYTE_ARRAY` materialization: 32-bit/64-bit signed ending
//! offsets, German-style 16-byte views (`BinaryView` / `Utf8View`), nullable offset/view
//! spreading, UTF-8 validation (`simdutf8`), and dense byte-array decoders for PLAIN,
//! `DELTA_LENGTH_BYTE_ARRAY`, and `DELTA_BYTE_ARRAY`.

use super::{DenseByteArrays, SlotValidity, Step, ValuesTarget, truncated_byte_arrays};
use crate::encoding::delta_byte_array::{
    DeltaByteArrayDecoder, LengthBlocks, LengthPair, LengthPairs, check_pair, prefix_too_long,
};
use crate::encoding::delta_length_byte_array::DeltaLengthByteArrayDecoder;
use crate::encoding::plain::next_plain_value;
use crate::encoding::{ByteArrayTruncated, LENGTH_BLOCK_COUNT, sum_lengths};
use crate::errors::DeltaByteArrayError;
use crate::errors::PageReadError;
use crate::primitives::{
    BitMaskSlice, FIXED_COPY_LEN, SPREAD_PACKED, copy_bytes_slack, copy_prefix_within,
    select_nth_one, valid_below, valid_in_byte,
};
use crate::read::column::options::BinaryLayout;

/// Lengths decoded straight into the output's offsets at a time for
/// `DELTA_LENGTH_BYTE_ARRAY`: 4 KiB, which stays in L1 while amortizing the decoder's
/// per-call setup.
const DELTA_LENGTH_OFFSET_BLOCK_COUNT: usize = 1024;

/// The caller's buffers dense byte arrays are decoded into, as Arrow lays them out: the
/// values' bytes back to back, and each value's ending offset.
#[derive(Debug)]
pub(in crate::read::column) struct ByteArrayOutput<'a> {
    /// All the room left for value bytes.
    pub(in crate::read::column) values: &'a mut [u8],
    /// Four bytes a value to decode: its ending offset, a 32-bit little-endian integer.
    pub(in crate::read::column) offsets: &'a mut [u8],
    /// The offset the first byte of `values` has.
    pub(in crate::read::column) base_offset: u32,
}

/// Outcome of decoding byte arrays (PLAIN, `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`,
/// or `FRSE`) into a [`ByteArrayOutput`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::read::column) struct ByteArrayDecoded {
    /// Values written into the output's offsets.
    pub(in crate::read::column) value_count: u32,
    /// Bytes read from the input: PLAIN length prefixes and value bytes, or the value
    /// bytes or suffixes of a delta encoding.
    pub(in crate::read::column) src_consumed: u32,
    /// Value bytes written into the output's values.
    pub(in crate::read::column) dst_written: u32,
    /// When decoding stopped early because the next value did not fit in the output's
    /// values, that value's byte length (`> values.len() - dst_written`). `None` when
    /// every requested value was decoded.
    pub(in crate::read::column) next_value_size: Option<u32>,
}

/// Checks the buffers a byte-array decoder is handed, and returns the values it decodes:
/// one per four bytes of `output.offsets`.
///
/// # Panics
///
/// Panics if `output.offsets` is not a whole number of offsets, or if
/// `u64::from(output.base_offset) + output.values.len() as u64 > i32::MAX as u64`: an
/// Arrow offset is an `i32`, and the reader sizes the values it hands out to fit.
pub(super) fn byte_array_output_value_count(output: &ByteArrayOutput<'_>) -> usize {
    let offset_max = i32::MAX.cast_unsigned();
    assert!(output.offsets.len().is_multiple_of(4));
    assert!(output.base_offset <= offset_max);
    assert!(output.values.len() <= (offset_max - output.base_offset) as usize);
    output.offsets.len() / 4
}

/// Decodes one step's byte arrays into `target`, stopping at the slot whose bytes do not
/// fit in its values.
///
/// The dense (non-null) values are decoded first, by `decode_dense` (PLAIN, a delta
/// encoding, or looked up in the dictionary): it is handed the room for string bytes and
/// the tail of the step's offsets, four bytes a dense value. Their bytes are validated as
/// UTF-8 when `validate_utf8` asks, for every encoding here (a dictionary's entries are
/// validated once, when it is loaded). The offsets are then spread over the null slots in
/// place.
pub(in crate::read::column) fn decode_byte_array_slots(
    slot_validity: SlotValidity<'_>,
    target: ValuesTarget<'_>,
    validate_utf8: bool,
    mut decode_dense: impl FnMut(ByteArrayOutput<'_>) -> Result<DenseByteArrays, PageReadError>,
) -> Result<Step, PageReadError> {
    let ValuesTarget {
        values: dst_values,
        offsets: dst_offsets,
        base_offset,
        binary_layout,
        view_buffer_index,
        slot_count,
        ..
    } = target;
    debug_assert_eq!(
        dst_offsets.len(),
        slot_count as usize * binary_layout.slot_size()
    );
    if matches!(binary_layout, BinaryLayout::View) {
        return decode_byte_view_slots(
            slot_validity,
            dst_values,
            dst_offsets,
            base_offset as u32,
            view_buffer_index,
            slot_count,
            validate_utf8,
            decode_dense,
        );
    }
    let large_offsets = matches!(binary_layout, BinaryLayout::Offsets64);
    let value_count = slot_validity.value_count(slot_count);
    if value_count == 0 {
        if large_offsets {
            fill_offsets_64(dst_offsets, base_offset);
        } else {
            fill_offsets(dst_offsets, base_offset as u32);
        }
        return Ok(Step::whole(slot_count, 0, 0));
    }
    let (offsets_32, step_base_offset) = if large_offsets {
        (&mut dst_offsets[..slot_count as usize * 4], 0_u32)
    } else {
        (&mut *dst_offsets, base_offset as u32)
    };
    let dense_start = (slot_count - value_count) as usize * 4;
    let dense = decode_dense(ByteArrayOutput {
        values: &mut *dst_values,
        offsets: &mut offsets_32[dense_start..],
        base_offset: step_base_offset,
    })?;
    if validate_utf8 {
        let dense_end = dense_start + dense.count as usize * 4;
        let values = &dst_values[..dense.bytes_written as usize];
        if !validate_utf8_byte_arrays(
            values,
            &offsets_32[dense_start..dense_end],
            step_base_offset,
        ) {
            return Err(PageReadError::InvalidUtf8);
        }
    }
    let slots = match slot_validity {
        SlotValidity::AllValid => dense.count,
        // `value_count == 0` returned early above.
        SlotValidity::AllNull => slot_count,
        SlotValidity::Mixed(window) => {
            spread_offsets_in_place(offsets_32, window, dense.count, step_base_offset)
        }
    };
    if large_offsets {
        widen_offsets_in_place(dst_offsets, slots as usize, base_offset);
    }
    Ok(Step {
        slots,
        values: dense.count,
        bytes_written: dense.bytes_written as usize,
        output_full: dense.output_full,
    })
}

/// Packs a 16-byte Arrow `ByteView` descriptor for `values[data_start..data_start + len]`.
///
/// Uses a branch-free 16-byte load + mask when `len <= 12` and `values` has 16 bytes of
/// slack from `data_start`, avoiding per-string `memmove` calls.
#[inline(always)]
pub(super) fn pack_byte_view(
    values: &[u8],
    data_start: usize,
    len_u32: u32,
    buf_idx: u32,
    offset: u32,
) -> [u8; 16] {
    let len = len_u32 as usize;
    if len <= 12 {
        if let Some(raw16) = values.get(data_start..).and_then(<[u8]>::first_chunk::<16>) {
            let mask = (1_u128 << (len * 8)) - 1;
            let inline = (u128::from_le_bytes(*raw16) & mask) << 32;
            return (u128::from(len_u32) | inline).to_le_bytes();
        }
        let mut view = [0_u8; 16];
        view[..4].copy_from_slice(&len_u32.to_le_bytes());
        view[4..4 + len].copy_from_slice(&values[data_start..data_start + len]);
        view
    } else {
        let mut view = [0_u8; 16];
        view[..4].copy_from_slice(&len_u32.to_le_bytes());
        view[4..8].copy_from_slice(&values[data_start..data_start + 4]);
        view[8..12].copy_from_slice(&buf_idx.to_le_bytes());
        view[12..16].copy_from_slice(&offset.to_le_bytes());
        view
    }
}

/// Decodes `slot_count` PLAIN `BYTE_ARRAY` slots from `values[*cursor as usize..]` into
/// 16-byte German-style Arrow views (`dst_views`) without copying out-of-line string bytes
/// out of `values`.
///
/// Strings `<= 12` bytes are inlined directly in the 16-byte view. Strings `> 12` bytes
/// reference `(buf_idx, data_start)` where `data_start` is the byte offset within `values`
/// (matching [`ViewBuffer::as_slice_in`](crate::read::column::ViewBuffer::as_slice_in)). Writes zero
/// bytes to any caller data buffer.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors decode_byte_view_slots target buffers and view metadata"
)]
pub(in crate::read::column) fn decode_plain_byte_views_zero_copy(
    cursor: &mut u32,
    values: &[u8],
    slot_validity: SlotValidity<'_>,
    dst_views: &mut [u8],
    slot_count: u32,
    buf_idx: u32,
    validate_utf8: bool,
    page_entry_count: u32,
) -> Result<Step, PageReadError> {
    debug_assert_eq!(dst_views.len(), slot_count as usize * 16);
    let value_count = slot_validity.value_count(slot_count);
    if value_count == 0 {
        dst_views.fill(0);
        return Ok(Step::whole(slot_count, 0, 0));
    }

    let values_size = u32::try_from(values.len()).unwrap_or(u32::MAX);
    let mut pos = *cursor as usize;
    let (view_slots, _) = dst_views.as_chunks_mut::<16>();
    // Bulk UTF-8 validation: any 4-byte LE length prefix with `len < 128` consists solely
    // of ASCII bytes (`0x00..=0x7F`), which can neither repair an invalid UTF-8 sequence
    // nor invalidate a valid one. We therefore validate contiguous spans across `< 128`
    // length prefixes in one NEON `simdutf8` pass and only break a span around `>= 128`
    // length prefixes.
    let mut utf8_span_start = pos;
    for slot in &mut view_slots[..value_count as usize] {
        let (len_u32, data_start, data_end) = next_plain_value(values, pos)
            .map_err(|ByteArrayTruncated| truncated_byte_arrays(page_entry_count, values_size))?;
        if validate_utf8 && len_u32 >= 128 {
            if utf8_span_start < pos && validate_utf8_buffer(&values[utf8_span_start..pos]).is_err()
            {
                return Err(PageReadError::InvalidUtf8);
            }
            utf8_span_start = data_start;
        }
        *slot = pack_byte_view(values, data_start, len_u32, buf_idx, data_start as u32);
        pos = data_end;
    }
    if validate_utf8
        && utf8_span_start < pos
        && validate_utf8_buffer(&values[utf8_span_start..pos]).is_err()
    {
        return Err(PageReadError::InvalidUtf8);
    }
    *cursor = pos as u32;

    if let SlotValidity::Mixed(window) = slot_validity {
        let covered = spread_views_in_place(dst_views, window, value_count);
        debug_assert_eq!(covered, slot_count);
    }
    Ok(Step::whole(slot_count, value_count, 0))
}

/// Decodes one step's byte arrays into 16-byte German-style views (`dst_views`) and
/// out-of-line data bytes (`dst_values`), storing strings `<= 12` bytes inline with zero
/// data-buffer bytes consumed.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors decode_byte_array_slots target buffers and view metadata"
)]
fn decode_byte_view_slots(
    slot_validity: SlotValidity<'_>,
    dst_values: &mut [u8],
    dst_views: &mut [u8],
    base_offset: u32,
    buffer_index: u32,
    slot_count: u32,
    validate_utf8: bool,
    mut decode_dense: impl FnMut(ByteArrayOutput<'_>) -> Result<DenseByteArrays, PageReadError>,
) -> Result<Step, PageReadError> {
    let value_count = slot_validity.value_count(slot_count);
    if value_count == 0 {
        dst_views.fill(0);
        return Ok(Step::whole(slot_count, 0, 0));
    }

    let mut dense_count = 0_u32;
    let mut out_bytes = 0_usize;
    let mut output_full = None;

    // Bounded: every pass either advances `dense_count` by >= 1 (up to `value_count`) or
    // breaks with `output_full = Some(...)`.
    while dense_count < value_count {
        let rem_values = (value_count - dense_count) as usize;
        let view_start = dense_count as usize * 16;
        let rem_data = &mut dst_values[out_bytes..];

        // When fewer than 12 data bytes remain (including `&mut []` for all-inline
        // columns), decode one inline value at a time into a 12-byte stack buffer so
        // `<= 12`-byte strings keep advancing without over-advancing on `> 12`-byte ones.
        if rem_data.len() < 12 {
            let mut inline_buf = [0_u8; 12];
            let mut one_off = [0_u8; 4];
            let dense = decode_dense(ByteArrayOutput {
                values: &mut inline_buf,
                offsets: &mut one_off,
                base_offset: 0,
            })?;
            if dense.count == 1 {
                let len = dense.bytes_written as usize;
                if validate_utf8 && simdutf8::basic::from_utf8(&inline_buf[..len]).is_err() {
                    return Err(PageReadError::InvalidUtf8);
                }
                let mut view = [0_u8; 16];
                view[..4].copy_from_slice(&(len as u32).to_le_bytes());
                view[4..4 + len].copy_from_slice(&inline_buf[..len]);
                dst_views[view_start..view_start + 16].copy_from_slice(&view);
                dense_count += 1;
                continue;
            }
            output_full = dense.output_full;
            break;
        }

        let dense = decode_dense(ByteArrayOutput {
            values: &mut *rem_data,
            offsets: &mut dst_views[view_start..view_start + rem_values * 4],
            base_offset: 0,
        })?;
        if validate_utf8 {
            let offsets_end = view_start + dense.count as usize * 4;
            let values = &rem_data[..dense.bytes_written as usize];
            if !validate_utf8_byte_arrays(values, &dst_views[view_start..offsets_end], 0) {
                return Err(PageReadError::InvalidUtf8);
            }
        }
        let packed_bytes = pack_views_in_place(
            rem_data,
            &mut dst_views[view_start..],
            dense.count as usize,
            base_offset + out_bytes as u32,
            buffer_index,
        );
        dense_count += dense.count;
        out_bytes += packed_bytes;

        if let Some(full) = dense.output_full {
            let remaining_room = dst_values.len() - out_bytes;
            let can_continue =
                full.next_value_size <= 12 || remaining_room >= full.next_value_size as usize;
            if !can_continue || (dense.count == 0 && remaining_room >= 12) {
                output_full = Some(full);
                break;
            }
        }
    }

    let slots = match slot_validity {
        SlotValidity::AllValid => dense_count,
        SlotValidity::AllNull => slot_count,
        SlotValidity::Mixed(window) => spread_views_in_place(dst_views, window, dense_count),
    };
    Ok(Step {
        slots,
        values: dense_count,
        bytes_written: out_bytes,
        output_full,
    })
}

/// Converts `dense_count` dense strings in `dst_values` (with 32-bit ending offsets at
/// `dst_views[..dense_count * 4]`) into 16-byte Arrow `ByteView`s in place in
/// `dst_views[..dense_count * 16]`, compacting out `<= 12`-byte inline strings from
/// `dst_values` and returning the out-of-line byte count written to `dst_values`.
fn pack_views_in_place(
    dst_values: &mut [u8],
    dst_views: &mut [u8],
    dense_count: usize,
    base_offset: u32,
    buffer_index: u32,
) -> usize {
    if dense_count == 0 {
        return 0;
    }
    // Pass 1 (backwards, zero overlap): stash `(start, len)` in bytes `8..16` of each
    // 16-byte view slot so pass 2 can walk forward without overwriting unread offsets.
    let last_off = (dense_count - 1) * 4;
    let mut end = u32::from_le_bytes([
        dst_views[last_off],
        dst_views[last_off + 1],
        dst_views[last_off + 2],
        dst_views[last_off + 3],
    ]);
    for i in (1..dense_count).rev() {
        let prev_base = (i - 1) * 4;
        let start = u32::from_le_bytes([
            dst_views[prev_base],
            dst_views[prev_base + 1],
            dst_views[prev_base + 2],
            dst_views[prev_base + 3],
        ]);
        let len = end - start;
        let slot_base = i * 16;
        dst_views[slot_base + 8..slot_base + 12].copy_from_slice(&start.to_le_bytes());
        dst_views[slot_base + 12..slot_base + 16].copy_from_slice(&len.to_le_bytes());
        end = start;
    }
    dst_views[8..12].copy_from_slice(&0_u32.to_le_bytes());
    dst_views[12..16].copy_from_slice(&end.to_le_bytes());

    // Pass 2 (forwards): inline `<= 12`-byte strings via branch-free `pack_byte_view` and
    // compact `> 12`-byte strings in place.
    let mut out_pos = 0_usize;
    for slot in dst_views[..dense_count * 16].as_chunks_mut::<16>().0 {
        let start = u32::from_le_bytes([slot[8], slot[9], slot[10], slot[11]]) as usize;
        let len_u32 = u32::from_le_bytes([slot[12], slot[13], slot[14], slot[15]]);
        let len = len_u32 as usize;
        if len <= 12 {
            *slot = pack_byte_view(dst_values, start, len_u32, buffer_index, 0);
        } else {
            if out_pos != start {
                dst_values.copy_within(start..start + len, out_pos);
            }
            *slot = pack_byte_view(
                dst_values,
                out_pos,
                len_u32,
                buffer_index,
                base_offset + out_pos as u32,
            );
            out_pos += len;
        }
    }
    out_pos
}

/// Spreads `count` trailing views backward from `slots[..*src]` into
/// `slots[*dst_end - count..*dst_end]`, writing `[0; 16]` for null rows.
#[inline]
fn spread_views_scalar_rev(
    slots: &mut [[u8; 16]],
    validity: &[u8],
    bit_offset: usize,
    src: &mut usize,
    dst_end: &mut usize,
    count: usize,
) {
    let start = *dst_end - count;
    for dst in (start..*dst_end).rev() {
        let bit_idx = bit_offset + dst;
        let is_valid = (validity[bit_idx >> 3] >> (bit_idx & 7)) & 1 != 0;
        if is_valid {
            *src -= 1;
            slots[dst] = slots[*src];
        } else {
            slots[dst] = [0_u8; 16];
        }
    }
    *dst_end = start;
}

/// Spreads one byte (8 rows) of views backward into `slots[*dst_end - 8..*dst_end]`.
#[inline(always)]
fn spread_views_byte(slots: &mut [[u8; 16]], src: &mut usize, dst_end: &mut usize, byte: u8) {
    let chunk_start = *dst_end - 8;
    if byte == 0xFF {
        *src -= 8;
        slots.copy_within(*src..*src + 8, chunk_start);
    } else if byte == 0x00 {
        slots[chunk_start..*dst_end].fill([0_u8; 16]);
    } else {
        let packed = SPREAD_PACKED[usize::from(byte)];
        let ones = valid_in_byte(packed) as usize;
        let base_src = *src - ones;
        let max_off = ones - 1;
        if *src <= chunk_start {
            // Source and destination are disjoint: splitting removes aliasing stalls so
            // LLVM can pipeline loads, branchless `u128` masks, and stores across all 8 lanes.
            let (src_half, dst_half) = slots.split_at_mut(chunk_start);
            let src_slice = &src_half[base_src..*src];
            let dst_8 = &mut dst_half[..8];
            for (lane, dst_slot) in dst_8.iter_mut().enumerate() {
                let off = (valid_below(packed, lane) as usize).min(max_off);
                let keep = 0_u128.wrapping_sub(u128::from((byte >> lane) & 1));
                *dst_slot = (u128::from_ne_bytes(src_slice[off]) & keep).to_ne_bytes();
            }
        } else {
            for lane in (0..8).rev() {
                let off = (valid_below(packed, lane) as usize).min(max_off);
                let keep = 0_u128.wrapping_sub(u128::from((byte >> lane) & 1));
                slots[chunk_start + lane] =
                    (u128::from_ne_bytes(slots[base_src + off]) & keep).to_ne_bytes();
            }
        }
        *src = base_src;
    }
    *dst_end = chunk_start;
}

/// Spreads `dense_count` 16-byte views at the front of `views` across the covered slots of
/// `validity`, writing `[0; 16]` into every null slot.
pub(in crate::read::column) fn spread_views_in_place(
    views: &mut [u8],
    validity: BitMaskSlice<'_>,
    dense_count: u32,
) -> u32 {
    debug_assert!(views.len().is_multiple_of(16));
    let (slots, _) = views.as_chunks_mut::<16>();
    let row_count = slots.len();
    let valid_count = validity.ones_count as usize;
    let dense_count = dense_count as usize;
    let covered = if dense_count == valid_count {
        row_count
    } else {
        select_nth_one(validity.bytes, validity.bit_offset, row_count, dense_count)
    };
    if dense_count == 0 {
        slots[..covered].fill([0_u8; 16]);
        return covered as u32;
    }
    if dense_count == covered {
        return covered as u32;
    }

    let mut src = dense_count;
    let mut dst_end = covered;

    // Align `validity.bit_offset + dst_end` down to a byte boundary (0..7 rows) so the
    // main loop reads byte-aligned 64-bit validity words directly.
    let end_sub = (validity.bit_offset + dst_end) & 7;
    if end_sub != 0 {
        let suffix = end_sub.min(dst_end);
        spread_views_scalar_rev(
            slots,
            validity.bytes,
            validity.bit_offset,
            &mut src,
            &mut dst_end,
            suffix,
        );
    }

    let full_bytes = dst_end >> 3;
    let byte_end = (validity.bit_offset + dst_end) >> 3;
    let byte_start = byte_end - full_bytes;
    let valid_bytes = &validity.bytes[byte_start..byte_end];
    let (rem_bytes, words) = valid_bytes.as_rchunks::<8>();

    for word_bytes in words.iter().rev() {
        if src == dst_end {
            return covered as u32;
        }
        if src == 0 {
            slots[..dst_end].fill([0_u8; 16]);
            return covered as u32;
        }
        let word = u64::from_le_bytes(*word_bytes);
        if word == u64::MAX {
            src -= 64;
            let chunk_start = dst_end - 64;
            slots.copy_within(src..src + 64, chunk_start);
            dst_end = chunk_start;
        } else if word == 0 {
            let chunk_start = dst_end - 64;
            slots[chunk_start..dst_end].fill([0_u8; 16]);
            dst_end = chunk_start;
        } else {
            for &byte in word_bytes.iter().rev() {
                if src == dst_end {
                    return covered as u32;
                }
                spread_views_byte(slots, &mut src, &mut dst_end, byte);
            }
        }
    }

    for &byte in rem_bytes.iter().rev() {
        if src == dst_end {
            return covered as u32;
        }
        if src == 0 {
            slots[..dst_end].fill([0_u8; 16]);
            return covered as u32;
        }
        spread_views_byte(slots, &mut src, &mut dst_end, byte);
    }

    if src == dst_end {
        return covered as u32;
    }
    if dst_end != 0 {
        let prefix = dst_end;
        spread_views_scalar_rev(
            slots,
            validity.bytes,
            validity.bit_offset,
            &mut src,
            &mut dst_end,
            prefix,
        );
    }
    debug_assert_eq!(src, 0);
    covered as u32
}

/// Fills every 8-byte slot in `dst_offsets` with `offset` as a little-endian `u64`.
fn fill_offsets_64(dst_offsets: &mut [u8], offset: u64) {
    let bytes = offset.to_le_bytes();
    for slot in dst_offsets.as_chunks_mut::<8>().0 {
        *slot = bytes;
    }
}

/// Widens `count` relative 32-bit offsets in `dst_offsets[..count * 4]` in place (back to
/// front) into absolute 64-bit offsets `base_offset + rel` in `dst_offsets[..count * 8]`.
fn widen_offsets_in_place(dst_offsets: &mut [u8], count: usize, base_offset: u64) {
    debug_assert!(count * 8 <= dst_offsets.len());
    for i in (0..count).rev() {
        let rel = u32::from_le_bytes([
            dst_offsets[i * 4],
            dst_offsets[i * 4 + 1],
            dst_offsets[i * 4 + 2],
            dst_offsets[i * 4 + 3],
        ]);
        let abs = base_offset + u64::from(rel);
        dst_offsets[i * 8..i * 8 + 8].copy_from_slice(&abs.to_le_bytes());
    }
}

/// Decodes PLAIN `BYTE_ARRAY` values, stored back to back in `src`, into `output`: one
/// for each of its offsets, each offset the value's end from `output.base_offset`.
///
/// These are the dense values of a batch. For a batch with nulls the caller passes the
/// tail of its offsets and then spreads them with [`spread_offsets_in_place`].
///
/// Stops before consuming the value that would overflow `output.values` and reports its
/// length in [`ByteArrayDecoded::next_value_size`].
///
/// # Errors
///
/// Returns [`ByteArrayTruncated`] if `src` ends inside a length prefix or value body.
///
/// # Panics
///
/// Panics if `output` is not one a decoder can be handed (`byte_array_output_value_count`).
pub(in crate::read::column) fn decode_plain_byte_arrays(
    src: &[u8],
    output: ByteArrayOutput<'_>,
) -> Result<ByteArrayDecoded, ByteArrayTruncated> {
    let row_count = byte_array_output_value_count(&output);
    let ByteArrayOutput {
        values: dst_values,
        offsets: dst_offsets,
        base_offset,
    } = output;
    let (offset_chunks, _) = dst_offsets.as_chunks_mut::<4>();
    let mut row_start = 0_usize;
    let mut src_pos = 0_usize;
    let mut dst_pos = 0_usize;
    let mut cur_offset = base_offset;

    // Fast path for constant-length short strings: when the first three values share a
    // length in `1..=32`, verify and decode 8 values in parallel per iteration.
    if offset_chunks.len() >= 8
        && let Some(first_len) = src.first_chunk::<4>()
    {
        let len0_u32 = u32::from_le_bytes(*first_len);
        let len0 = len0_u32 as usize;
        if (1..=FIXED_COPY_LEN).contains(&len0) {
            let stride = 4 + len0;
            if src
                .get(stride..)
                .and_then(<[u8]>::first_chunk::<4>)
                .is_some_and(|b| u32::from_le_bytes(*b) == len0_u32)
                && src
                    .get(2 * stride..)
                    .and_then(<[u8]>::first_chunk::<4>)
                    .is_some_and(|b| u32::from_le_bytes(*b) == len0_u32)
            {
                let done = if len0 <= 16 {
                    decode_const_len_blocks::<16>(src, dst_values, offset_chunks, base_offset, len0)
                } else {
                    decode_const_len_blocks::<32>(src, dst_values, offset_chunks, base_offset, len0)
                };
                row_start = done;
                src_pos = done * stride;
                dst_pos = done * len0;
                cur_offset = base_offset + dst_pos as u32;
            }
        }
    }

    for (rel_idx, offset_slot) in offset_chunks[row_start..].iter_mut().enumerate() {
        let (len_u32, data_start, data_end) = next_plain_value(src, src_pos)?;
        let len = len_u32 as usize;
        if len > dst_values.len() - dst_pos {
            return Ok(ByteArrayDecoded {
                value_count: (row_start + rel_idx) as u32,
                src_consumed: src_pos as u32,
                dst_written: dst_pos as u32,
                next_value_size: Some(len_u32),
            });
        }
        copy_bytes_slack(src, data_start, dst_values, dst_pos, len);
        src_pos = data_end;
        dst_pos += len;
        cur_offset += len_u32;
        *offset_slot = cur_offset.to_le_bytes();
    }

    Ok(ByteArrayDecoded {
        value_count: row_count as u32,
        src_consumed: src_pos as u32,
        dst_written: dst_pos as u32,
        next_value_size: None,
    })
}

/// Verifies and decodes blocks of 8 constant-length (`1..=COPY_W`) PLAIN byte arrays in
/// parallel, returning the number of rows decoded (a multiple of 8). Stops cleanly on the
/// first length mismatch or when the remaining tail lacks `COPY_W` bytes of slack.
fn decode_const_len_blocks<const COPY_W: usize>(
    src: &[u8],
    dst_values: &mut [u8],
    offset_chunks: &mut [[u8; 4]],
    base_offset: u32,
    len0: usize,
) -> usize {
    debug_assert!((1..=COPY_W).contains(&len0));
    let Ok(len0_u32) = u32::try_from(len0) else {
        return 0;
    };
    let stride = 4 + len0;
    let src_need = 7 * stride + 4 + COPY_W;
    let dst_need = 7 * len0 + COPY_W;

    let mut rows_done = 0_usize;
    let mut src_pos = 0_usize;
    let mut dst_pos = 0_usize;
    let mut cur = base_offset;

    while offset_chunks.len() - rows_done >= 8
        && src.len() - src_pos >= src_need
        && dst_values.len() - dst_pos >= dst_need
    {
        let s = &src[src_pos..src_pos + src_need];
        // Verify all 8 length prefixes without a serial dependency chain.
        let mut diff = 0_u32;
        for lane in 0..8 {
            let mut raw = [0_u8; 4];
            raw.copy_from_slice(&s[lane * stride..lane * stride + 4]);
            diff |= u32::from_le_bytes(raw) ^ len0_u32;
        }
        if diff != 0 {
            break;
        }

        let d = &mut dst_values[dst_pos..dst_pos + dst_need];
        for lane in 0..8 {
            let src_off = lane * stride + 4;
            let dst_off = lane * len0;
            d[dst_off..dst_off + COPY_W].copy_from_slice(&s[src_off..src_off + COPY_W]);
        }

        let out_offsets: [[u8; 4]; 8] = std::array::from_fn(|lane| {
            let n = u32::try_from(lane + 1).unwrap_or(0);
            (cur + n * len0_u32).to_le_bytes()
        });
        offset_chunks[rows_done..rows_done + 8].copy_from_slice(&out_offsets);

        cur += 8 * len0_u32;
        src_pos += 8 * stride;
        dst_pos += 8 * len0;
        rows_done += 8;
    }

    rows_done
}

/// Decodes the next `DELTA_LENGTH_BYTE_ARRAY` values of `section` from `decoder` into
/// `output`, one for each of its offsets, each offset the value's end from
/// `output.base_offset`.
///
/// Lengths are decoded in L1-resident blocks straight into `output.offsets`, turned into
/// ending offsets in place by an 8-lane tree prefix sum, and the batch's value bytes are
/// copied in one `copy_from_slice`. Stops before the value that does not fit in
/// `output.values`, rewinding `decoder` to that value so the next call resumes there.
///
/// Kept out of line: when inlined into [`decode_byte_array_slots`], LLVM reassociates the
/// 8-lane tree prefix sum into a serial 8-add chain (+14% on short-string reads).
#[inline(never)]
pub(in crate::read::column) fn decode_delta_length_byte_arrays(
    decoder: &mut DeltaLengthByteArrayDecoder,
    section: &[u8],
    output: ByteArrayOutput<'_>,
) -> Result<ByteArrayDecoded, PageReadError> {
    let row_count = byte_array_output_value_count(&output);
    let ByteArrayOutput {
        values: dst_values,
        offsets: dst_offsets,
        base_offset,
    } = output;
    let values = decoder.remaining_values(section)?;
    let (offset_slots, _) = dst_offsets.as_chunks_mut::<4>();
    let mut row_index = 0_usize;
    let mut size_written = 0_usize;
    let mut offset = base_offset;
    let mut next_value_size = None;
    // Bounded: every pass moves `row_index` forward by `block.len() >= 1`, or stops.
    while row_index < row_count {
        let block_count = (row_count - row_index).min(DELTA_LENGTH_OFFSET_BLOCK_COUNT);
        let decoder_before = *decoder;
        let block = &mut offset_slots[row_index..row_index + block_count];
        decoder.decode_lengths(section, block)?;
        let (sign_bits, block_size) = sum_lengths(block);
        let dst_size_left = (dst_values.len() - size_written) as u64;
        let values_size_left = (values.len() - size_written) as u64;
        if sign_bits >= 0 && block_size <= dst_size_left && block_size <= values_size_left {
            offset = prefix_sum_offsets_in_place(block, offset);
            // At most `dst_values.len()`.
            size_written += usize::try_from(block_size).unwrap_or(0);
            row_index += block_count;
            continue;
        }
        // A negative length, the section's end, or a value that does not fit is in this
        // block: rows are taken one at a time up to it.
        for (index, slot) in block.iter_mut().enumerate() {
            let length = i32::from_le_bytes(*slot);
            let Ok(size) = usize::try_from(length) else {
                return Err(DeltaByteArrayError::NegativeLength { length }.into());
            };
            if size > values.len() - size_written {
                return Err(DeltaByteArrayError::Truncated.into());
            }
            if size > dst_values.len() - size_written {
                // The lengths stream goes back to this value, where the next call resumes.
                *decoder = decoder_before;
                decoder.skip_lengths(section, index as u32)?;
                row_index += index;
                next_value_size = Some(length.cast_unsigned());
                break;
            }
            offset += length.cast_unsigned();
            *slot = offset.to_le_bytes();
            size_written += size;
        }
        if next_value_size.is_some() {
            break;
        }
        row_index += block_count;
    }
    dst_values[..size_written].copy_from_slice(&values[..size_written]);
    decoder.advance_values(size_written as u32);
    Ok(ByteArrayDecoded {
        value_count: row_index as u32,
        src_consumed: size_written as u32,
        dst_written: size_written as u32,
        next_value_size,
    })
}

/// Replaces each little-endian length in `block` with the offset of its value's end, from
/// `offset`, and returns the last.
///
/// An 8-lane tree prefix sum: the chain from one group of 8 to the next is one add, not
/// one a value. A one-add-a-value loop measured 8-15% slower on the short-string entries
/// (`docs/perf/column-read.md`).
#[inline]
fn prefix_sum_offsets_in_place(block: &mut [[u8; 4]], offset: u32) -> u32 {
    let mut offset = offset;
    let (groups, tail) = block.as_chunks_mut::<8>();
    for group in groups {
        let lengths = group.map(u32::from_le_bytes);
        let sum_01 = lengths[0].wrapping_add(lengths[1]);
        let sum_23 = lengths[2].wrapping_add(lengths[3]);
        let sum_45 = lengths[4].wrapping_add(lengths[5]);
        let sum_67 = lengths[6].wrapping_add(lengths[7]);
        let sum_0123 = sum_01.wrapping_add(sum_23);
        let partials = [
            lengths[0],
            sum_01,
            sum_01.wrapping_add(lengths[2]),
            sum_0123,
            sum_0123.wrapping_add(lengths[4]),
            sum_0123.wrapping_add(sum_45),
            sum_0123.wrapping_add(sum_45.wrapping_add(lengths[6])),
            sum_0123.wrapping_add(sum_45.wrapping_add(sum_67)),
        ];
        for (slot, partial) in group.iter_mut().zip(partials) {
            *slot = offset.wrapping_add(partial).to_le_bytes();
        }
        offset = offset.wrapping_add(partials[7]);
    }
    for slot in tail {
        offset = offset.wrapping_add(u32::from_le_bytes(*slot));
        *slot = offset.to_le_bytes();
    }
    offset
}

/// How far [`decode_delta_byte_arrays`] has rebuilt its values into `output` and through
/// the suffix stream.
struct DeltaByteArrayRebuild<'a> {
    /// The suffixes from the call's first value's.
    suffixes: &'a [u8],
    /// Bytes written to the output.
    written: usize,
    /// Bytes of `suffixes` read.
    suffix_position: usize,
    /// Where in the output the last value written starts.
    previous_start: usize,
    /// Bytes of the last value written, or of the value before the call's first.
    previous_size: usize,
    /// End offset of the last value written.
    offset: u32,
}

/// Decodes the next `DELTA_BYTE_ARRAY` values of `section` from `decoder` into `output`,
/// one for each of its offsets, each offset the value's end from `output.base_offset`,
/// and leaves `previous` holding the last.
///
/// Stops before the value that does not fit in `output.values`, at which the next call
/// resumes, and reports its length in [`ByteArrayDecoded::next_value_size`].
pub(in crate::read::column) fn decode_delta_byte_arrays(
    decoder: &mut DeltaByteArrayDecoder,
    section: &[u8],
    previous: &mut Vec<u8>,
    output: ByteArrayOutput<'_>,
) -> Result<ByteArrayDecoded, PageReadError> {
    let row_count = byte_array_output_value_count(&output);
    let ByteArrayOutput {
        values,
        offsets,
        base_offset,
    } = output;
    let (offset_slots, _) = offsets.as_chunks_mut::<4>();
    let mut rebuild = DeltaByteArrayRebuild {
        suffixes: decoder.remaining_suffixes(section)?,
        written: 0,
        suffix_position: 0,
        previous_start: 0,
        previous_size: previous.len(),
        offset: base_offset,
    };
    let mut lengths = LengthBlocks::new();
    let mut row_index = 0_usize;
    let mut next_value_size = None;
    // Bounded: every pass moves `row_index` forward by `block_count >= 1`, or stops.
    while row_index < row_count {
        let block_count = (row_count - row_index).min(LENGTH_BLOCK_COUNT);
        let decoder_before = *decoder;
        let pairs = decoder.decode_lengths(section, &mut lengths, block_count)?;
        let offsets_block = &mut offset_slots[row_index..row_index + block_count];
        // A call's first value takes its prefix from `previous`; every other, from the
        // value before it in `values`.
        let first_index = if row_index == 0 {
            let first = rebuild_first_byte_array(
                pairs.get(0),
                previous,
                values,
                &mut offsets_block[0],
                &mut rebuild,
            )?;
            if let Some(size) = first {
                *decoder = decoder_before;
                next_value_size = Some(size);
                break;
            }
            1
        } else {
            0
        };
        let rest = pairs.from(first_index);
        let offsets_rest = &mut offsets_block[first_index..];
        if byte_arrays_fit(rest, &rebuild, values.len()) {
            rebuild_byte_arrays(rest, values, offsets_rest, &mut rebuild)?;
            row_index += block_count;
            continue;
        }
        let stop = rebuild_byte_arrays_checked(rest, values, offsets_rest, &mut rebuild)?;
        if let Some((index, size)) = stop {
            // The length streams go back to the value that does not fit, where the next
            // call resumes.
            let read_count = first_index + index;
            *decoder = decoder_before;
            decoder.skip_lengths(section, read_count as u32)?;
            row_index += read_count;
            next_value_size = Some(size);
            break;
        }
        row_index += block_count;
    }
    if row_index > 0 {
        previous.clear();
        previous.extend_from_slice(&values[rebuild.previous_start..rebuild.written]);
    }
    decoder.advance_suffixes(rebuild.suffix_position as u32);
    Ok(ByteArrayDecoded {
        value_count: row_index as u32,
        src_consumed: rebuild.suffix_position as u32,
        dst_written: rebuild.written as u32,
        next_value_size,
    })
}

/// Rebuilds a call's first value, whose prefix is `previous`'s, at the front of `values`.
/// Returns its size, and writes nothing, when `values` cannot hold it.
#[inline]
fn rebuild_first_byte_array(
    pair: LengthPair,
    previous: &[u8],
    values: &mut [u8],
    offset_slot: &mut [u8; 4],
    rebuild: &mut DeltaByteArrayRebuild<'_>,
) -> Result<Option<u32>, DeltaByteArrayError> {
    let (prefix_size, suffix_size) = check_pair(pair, rebuild.previous_size)?;
    let size = prefix_size + suffix_size;
    if size > i32::MAX as usize {
        return Err(DeltaByteArrayError::ValueTooLarge { size: size as u32 });
    }
    if suffix_size > rebuild.suffixes.len() {
        return Err(DeltaByteArrayError::Truncated);
    }
    if size > values.len() {
        return Ok(Some(size as u32));
    }
    values[..prefix_size].copy_from_slice(&previous[..prefix_size]);
    values[prefix_size..size].copy_from_slice(&rebuild.suffixes[..suffix_size]);
    rebuild.previous_size = size;
    rebuild.written = size;
    rebuild.suffix_position = suffix_size;
    rebuild.offset += size as u32;
    *offset_slot = rebuild.offset.to_le_bytes();
    Ok(None)
}

/// Whether every length of `pairs` is non-negative and their values fit both the output
/// and the suffixes left, so [`rebuild_byte_arrays`] needs no other check than prefixes'.
#[inline]
fn byte_arrays_fit(
    pairs: LengthPairs<'_>,
    rebuild: &DeltaByteArrayRebuild<'_>,
    values_size: usize,
) -> bool {
    let (prefix_sign_bits, prefix_size) = sum_lengths(pairs.prefixes());
    let (suffix_sign_bits, suffix_size) = sum_lengths(pairs.suffixes());
    let values_size_left = (values_size - rebuild.written) as u64;
    let suffix_size_left = (rebuild.suffixes.len() - rebuild.suffix_position) as u64;
    (prefix_sign_bits | suffix_sign_bits) >= 0
        && prefix_size + suffix_size <= values_size_left
        && suffix_size <= suffix_size_left
}

/// Rebuilds the byte arrays of `pairs`, which [`byte_arrays_fit`] passed, into `values`
/// after the last one written, each prefix copied from the value before it there.
#[inline]
fn rebuild_byte_arrays(
    pairs: LengthPairs<'_>,
    values: &mut [u8],
    offset_slots: &mut [[u8; 4]],
    rebuild: &mut DeltaByteArrayRebuild<'_>,
) -> Result<(), DeltaByteArrayError> {
    let mut written = rebuild.written;
    let mut suffix_position = rebuild.suffix_position;
    let mut previous_start = rebuild.previous_start;
    let mut previous_size = rebuild.previous_size;
    let mut offset = rebuild.offset;
    for (pair, offset_slot) in pairs.iter().zip(offset_slots) {
        let prefix_size = pair.prefix.cast_unsigned() as usize;
        let suffix_size = pair.suffix.cast_unsigned() as usize;
        if prefix_size > previous_size {
            return Err(prefix_too_long(prefix_size, previous_size));
        }
        copy_prefix_within(values, previous_start, written, prefix_size);
        copy_bytes_slack(
            rebuild.suffixes,
            suffix_position,
            values,
            written + prefix_size,
            suffix_size,
        );
        let size = prefix_size + suffix_size;
        previous_start = written;
        previous_size = size;
        written += size;
        suffix_position += suffix_size;
        offset += pair.prefix.cast_unsigned() + pair.suffix.cast_unsigned();
        *offset_slot = offset.to_le_bytes();
    }
    rebuild.written = written;
    rebuild.suffix_position = suffix_position;
    rebuild.previous_start = previous_start;
    rebuild.previous_size = previous_size;
    rebuild.offset = offset;
    Ok(())
}

/// Rebuilds the byte arrays of `pairs` one at a time, each checked, as far as the first
/// that does not fit `values`: its index in `pairs` and its size, or `None` if all do.
#[cold]
#[inline(never)]
fn rebuild_byte_arrays_checked(
    pairs: LengthPairs<'_>,
    values: &mut [u8],
    offset_slots: &mut [[u8; 4]],
    rebuild: &mut DeltaByteArrayRebuild<'_>,
) -> Result<Option<(usize, u32)>, DeltaByteArrayError> {
    for (index, (pair, offset_slot)) in pairs.iter().zip(offset_slots).enumerate() {
        let (prefix_size, suffix_size) = check_pair(pair, rebuild.previous_size)?;
        let size = prefix_size + suffix_size;
        if size > i32::MAX as usize {
            return Err(DeltaByteArrayError::ValueTooLarge { size: size as u32 });
        }
        if suffix_size > rebuild.suffixes.len() - rebuild.suffix_position {
            return Err(DeltaByteArrayError::Truncated);
        }
        if size > values.len() - rebuild.written {
            return Ok(Some((index, size as u32)));
        }
        let written = rebuild.written;
        values.copy_within(
            rebuild.previous_start..rebuild.previous_start + prefix_size,
            written,
        );
        values[written + prefix_size..written + size].copy_from_slice(
            &rebuild.suffixes[rebuild.suffix_position..rebuild.suffix_position + suffix_size],
        );
        rebuild.previous_start = written;
        rebuild.previous_size = size;
        rebuild.written += size;
        rebuild.suffix_position += suffix_size;
        rebuild.offset += size as u32;
        *offset_slot = rebuild.offset.to_le_bytes();
    }
    Ok(None)
}

/// Spreads `count` (`1..=8`) offset slots from the lowest bits of `byte`, returning `true`
/// when `dst_idx` catches up to `src_idx` (meaning all remaining rows are valid and
/// already sit in place).
fn spread_offsets_scalar(
    slots: &mut [[u8; 4]],
    src_idx: &mut usize,
    dst_idx: &mut usize,
    cur: &mut [u8; 4],
    mut byte: u8,
    count: usize,
) -> bool {
    for _ in 0..count {
        if *dst_idx == *src_idx {
            return true;
        }
        if (byte & 1) != 0 {
            *cur = slots[*src_idx];
            *src_idx += 1;
        }
        slots[*dst_idx] = *cur;
        *dst_idx += 1;
        byte >>= 1;
    }
    *dst_idx == *src_idx
}

/// Spreads the dense 32-bit LE ending offsets of a batch's valid rows, held at the tail
/// of `offsets`, across the batch's rows, repeating the previous offset (starting from
/// `base_offset`) at each null row. Returns the number of rows the offsets now cover.
///
/// `offsets` holds one entry per row of the batch, and `validity.ones_count` is the
/// batch's valid rows. `dense_count` of them were decoded, into
/// `offsets[(row_count - valid_count) * 4..]`. When that is all of them, every row is
/// covered. When the values buffer filled first, the rows covered are those before the
/// first valid row left undecoded, so a caller can stop there and resume at that row.
///
/// # Panics
///
/// Panics if `offsets.len()` is not a multiple of 4, if `validity` does not hold a bit for
/// every row, or if `dense_count > validity.ones_count` or `validity.ones_count` exceeds
/// the row count.
fn spread_offsets_in_place(
    offsets: &mut [u8],
    validity: BitMaskSlice<'_>,
    dense_count: u32,
    base_offset: u32,
) -> u32 {
    assert!(offsets.len().is_multiple_of(4));
    let (slots, _) = offsets.as_chunks_mut::<4>();
    let row_count = slots.len();
    let valid_count = validity.ones_count as usize;
    let dense_count = dense_count as usize;
    assert!((validity.bit_offset + row_count).div_ceil(8) <= validity.bytes.len());
    assert!(valid_count <= row_count);
    assert!(dense_count <= valid_count);

    let dense_start = row_count - valid_count;
    let covered = if dense_count == valid_count {
        row_count
    } else {
        select_nth_one(validity.bytes, validity.bit_offset, row_count, dense_count)
    };
    if dense_count == 0 {
        slots[..covered].fill(base_offset.to_le_bytes());
    } else {
        spread_offsets(
            slots,
            covered,
            validity.bytes,
            validity.bit_offset,
            dense_start,
            dense_count,
            base_offset,
        );
    }
    u32::try_from(covered).unwrap_or(u32::MAX)
}

/// Spreads one byte (8 rows) of offsets forward into `slots[*dst_idx..*dst_idx + 8]`.
/// Returns `true` when `*dst_idx == *src_idx` and all remaining rows already sit in place.
#[inline(always)]
fn spread_offsets_byte(
    slots: &mut [[u8; 4]],
    src_idx: &mut usize,
    src_end: usize,
    dst_idx: &mut usize,
    cur: &mut [u8; 4],
    window: &mut [[u8; 4]; 16],
    byte: u8,
) -> bool {
    if *dst_idx == *src_idx {
        return true;
    }
    if byte == 0x00 {
        slots[*dst_idx..*dst_idx + 8].fill(*cur);
        *dst_idx += 8;
        return false;
    }
    if byte == 0xFF {
        slots.copy_within(*src_idx..*src_idx + 8, *dst_idx);
        *cur = slots[*dst_idx + 7];
        *src_idx += 8;
        *dst_idx += 8;
        return false;
    }
    window[0] = *cur;
    if *src_idx + 8 <= src_end {
        window[1..9].copy_from_slice(&slots[*src_idx..*src_idx + 8]);
    } else {
        let avail = src_end - *src_idx;
        window[1..=avail].copy_from_slice(&slots[*src_idx..*src_idx + avail]);
    }
    let packed = SPREAD_PACKED[usize::from(byte)];
    let ones = valid_in_byte(packed) as usize;
    let b = u32::from(byte);
    // A row takes the offset of the last valid row up to and including it: the offset
    // before the byte (`window[0]`) when there is none. Write directly into `slots`
    // without an intermediate `[T; 8]` array copy.
    let dst_8 = &mut slots[*dst_idx..*dst_idx + 8];
    dst_8[0] = window[(b & 1) as usize];
    dst_8[1] = window[(valid_below(packed, 1) + ((b >> 1) & 1)) as usize];
    dst_8[2] = window[(valid_below(packed, 2) + ((b >> 2) & 1)) as usize];
    dst_8[3] = window[(valid_below(packed, 3) + ((b >> 3) & 1)) as usize];
    dst_8[4] = window[(valid_below(packed, 4) + ((b >> 4) & 1)) as usize];
    dst_8[5] = window[(valid_below(packed, 5) + ((b >> 5) & 1)) as usize];
    dst_8[6] = window[(valid_below(packed, 6) + ((b >> 6) & 1)) as usize];
    let last = window[ones & 15];
    dst_8[7] = last;
    *src_idx += ones;
    *cur = last;
    *dst_idx += 8;
    false
}

/// Spreads `dense_count` dense offsets at `slots[dense_start..dense_start + dense_count]`
/// across `slots[..covered]`.
///
/// Sweeping left-to-right never overwrites an unread dense offset because at row `dst`,
/// `dst - consumed_valid == nulls_seen <= covered - dense_count <= row_count - valid_count
/// == dense_start`, so `dst <= dense_start + consumed_valid == src`. Equality `dst == src`
/// implies every null in the batch has already been seen, so all remaining rows in
/// `dst..covered` are valid and already sit in place at `slots[src..src_end]`.
fn spread_offsets(
    slots: &mut [[u8; 4]],
    covered: usize,
    validity: &[u8],
    bit_offset: usize,
    dense_start: usize,
    dense_count: usize,
    base_offset: u32,
) {
    let src_end = dense_start + dense_count;
    debug_assert!(covered <= src_end);
    debug_assert!(src_end <= slots.len());
    if dense_count == covered {
        if dense_start > 0 {
            slots.copy_within(dense_start..dense_start + covered, 0);
        }
        return;
    }

    let mut src_idx = dense_start;
    let mut dst_idx = 0_usize;
    let mut cur = base_offset.to_le_bytes();

    // Align `validity` to a byte boundary with at most 7 scalar rows.
    let sub = bit_offset & 7;
    if sub != 0 {
        let prefix = (8 - sub).min(covered);
        let byte = validity[bit_offset >> 3] >> sub;
        if spread_offsets_scalar(slots, &mut src_idx, &mut dst_idx, &mut cur, byte, prefix) {
            return;
        }
    }

    let remaining = covered - dst_idx;
    let full_bytes = remaining >> 3;
    let tail_bits = remaining & 7;
    let byte_start = (bit_offset + dst_idx) >> 3;
    let (words, rem_bytes) = validity[byte_start..byte_start + full_bytes].as_chunks::<8>();

    // 16-entry scratch window: a lane's index is at most `7 + 1`, so every lookup is
    // branch-free and bounds-check-free while staging `slots[src_idx..+avail]` before
    // writing `slots[dst_idx..+8]` (safe even when source and dest overlap).
    let mut window = [[0_u8; 4]; 16];
    for word_bytes in words {
        if dst_idx == src_idx {
            return;
        }
        let word = u64::from_le_bytes(*word_bytes);
        if word == u64::MAX {
            slots.copy_within(src_idx..src_idx + 64, dst_idx);
            cur = slots[dst_idx + 63];
            src_idx += 64;
            dst_idx += 64;
        } else if word == 0 {
            slots[dst_idx..dst_idx + 64].fill(cur);
            dst_idx += 64;
        } else {
            for &byte in word_bytes {
                if spread_offsets_byte(
                    slots,
                    &mut src_idx,
                    src_end,
                    &mut dst_idx,
                    &mut cur,
                    &mut window,
                    byte,
                ) {
                    return;
                }
            }
        }
    }

    for &byte in rem_bytes {
        if spread_offsets_byte(
            slots,
            &mut src_idx,
            src_end,
            &mut dst_idx,
            &mut cur,
            &mut window,
            byte,
        ) {
            return;
        }
    }

    if tail_bits != 0 {
        let byte = validity[byte_start + full_bytes];
        if spread_offsets_scalar(slots, &mut src_idx, &mut dst_idx, &mut cur, byte, tail_bits) {
            return;
        }
    }

    debug_assert_eq!(src_idx, src_end);
    debug_assert_eq!(dst_idx, covered);
}

/// Fills every 4-byte entry of `dst_offsets` with `offset` in little-endian byte order.
///
/// # Panics
///
/// Panics if `dst_offsets.len()` is not a multiple of 4.
fn fill_offsets(dst_offsets: &mut [u8], offset: u32) {
    assert!(dst_offsets.len().is_multiple_of(4));
    let (chunks, _) = dst_offsets.as_chunks_mut::<4>();
    chunks.fill(offset.to_le_bytes());
}

/// Returns the index of the first non-ASCII byte (`>= 0x80`) in a short slice (`<= 64`
/// bytes), or `bytes.len()` if every byte is ASCII.
#[inline]
fn first_non_ascii_short(bytes: &[u8]) -> usize {
    const HIGH_BITS: u64 = 0x8080_8080_8080_8080;
    let (chunks, remainder) = bytes.as_chunks::<8>();
    for (chunk_idx, chunk) in chunks.iter().enumerate() {
        let high = u64::from_le_bytes(*chunk) & HIGH_BITS;
        if high != 0 {
            return chunk_idx * 8 + (high.trailing_zeros() as usize >> 3);
        }
    }
    let base = chunks.len() * 8;
    for (i, &byte) in remainder.iter().enumerate() {
        if byte >= 0x80 {
            return base + i;
        }
    }
    bytes.len()
}

/// Returns the index of the first non-ASCII byte (`>= 0x80`) in `bytes`, or `None` if all
/// bytes are ASCII.
///
/// Scans 64-byte chunks with a branchless bitwise-OR reduction so LLVM auto-vectorizes
/// the common pure-ASCII loop (4× 16-byte SIMD `orr` + one high-bit check per 64 bytes),
/// and falls back to 8-byte SWAR only inside the matching chunk or final remainder.
#[inline]
fn first_non_ascii(bytes: &[u8]) -> Option<usize> {
    let (chunks, remainder) = bytes.as_chunks::<64>();
    for (chunk_idx, chunk) in chunks.iter().enumerate() {
        let mut acc = 0_u8;
        for &byte in chunk {
            acc |= byte;
        }
        if (acc & 0x80) != 0 {
            return Some(chunk_idx * 64 + first_non_ascii_short(chunk));
        }
    }
    let local = first_non_ascii_short(remainder);
    if local < remainder.len() {
        Some(chunks.len() * 64 + local)
    } else {
        None
    }
}

/// Validates `values` as UTF-8, fast-pathing pure-ASCII buffers in one pass.
///
/// Returns `Ok(None)` if every byte is ASCII, `Ok(Some(non_ascii_start))` if valid UTF-8
/// with its first non-ASCII byte at `non_ascii_start`, or `Err(())` if invalid UTF-8.
#[inline]
fn validate_utf8_buffer(values: &[u8]) -> Result<Option<usize>, ()> {
    let Some(non_ascii_start) = first_non_ascii(values) else {
        return Ok(None);
    };
    if simdutf8::basic::from_utf8(&values[non_ascii_start..]).is_err() {
        return Err(());
    }
    Ok(Some(non_ascii_start))
}

/// Validates that every string referenced by 16-byte German-style `views` (with
/// out-of-line `len > 12` payloads stored in `out_of_line`) is valid UTF-8.
///
/// Fast-paths pure-ASCII `out_of_line` buffers and inline views via a single high-bit
/// mask per inline view; only non-ASCII inline views or out-of-line boundaries past the
/// first non-ASCII byte perform detailed checks.
///
/// # Panics
///
/// Panics if `views.len()` is not a multiple of 16.
#[cfg(feature = "frse")]
#[must_use]
pub(in crate::read::column) fn validate_utf8_byte_views(out_of_line: &[u8], views: &[u8]) -> bool {
    const INLINE_HIGH_BITS: u128 = 0x8080_8080_8080_8080_8080_8080_0000_0000;
    assert!(views.len().is_multiple_of(16));
    let Ok(ool_non_ascii) = validate_utf8_buffer(out_of_line) else {
        return false;
    };
    let (view_chunks, _) = views.as_chunks::<16>();
    if let Some(non_ascii_start) = ool_non_ascii {
        for view_bytes in view_chunks {
            let raw = u128::from_le_bytes(*view_bytes);
            let len = raw as u32 as usize;
            if len <= 12 {
                if (raw & INLINE_HIGH_BITS) != 0
                    && simdutf8::basic::from_utf8(&view_bytes[4..4 + len]).is_err()
                {
                    return false;
                }
            } else {
                let off = (raw >> 96) as u32 as usize;
                let end = off + len;
                if end > non_ascii_start {
                    if let Some(&b) = out_of_line.get(off)
                        && (b & 0xC0) == 0x80
                    {
                        return false;
                    }
                    if let Some(&b) = out_of_line.get(end)
                        && (b & 0xC0) == 0x80
                    {
                        return false;
                    }
                }
            }
        }
    } else {
        for view_bytes in view_chunks {
            let raw = u128::from_le_bytes(*view_bytes);
            let len = raw as u32 as usize;
            if len <= 12
                && (raw & INLINE_HIGH_BITS) != 0
                && simdutf8::basic::from_utf8(&view_bytes[4..4 + len]).is_err()
            {
                return false;
            }
        }
    }
    true
}

/// Validates that every string in `bytes` delimited by cumulative `u32` `offsets`
/// (`count + 1` monotonically non-decreasing entries starting at 0) is valid UTF-8.
///
/// Fast-paths pure-ASCII buffers in one pass and skips boundary checks for offsets
/// strictly before the first non-ASCII byte.
#[cfg(feature = "frse")]
#[must_use]
pub(in crate::read::column) fn validate_utf8_u32_offsets(bytes: &[u8], offsets: &[u32]) -> bool {
    let non_ascii_start = match validate_utf8_buffer(bytes) {
        Ok(None) => return true,
        Ok(Some(start)) => start,
        Err(()) => return false,
    };
    let ends = offsets.get(1..).unwrap_or(&[]);
    let first_check = ends.partition_point(|&end| (end as usize) < non_ascii_start);
    let mut bad = 0_u8;
    for &end in &ends[first_check..] {
        if let Some(&b) = bytes.get(end as usize) {
            bad |= u8::from((b & 0xC0) == 0x80);
        }
    }
    bad == 0
}

/// Validates that every string in `values` delimited by `offsets` (each a monotonically
/// non-decreasing 32-bit LE ending offset starting from `base_offset`) is valid UTF-8.
///
/// Fast-paths pure-ASCII buffers in one pass (no byte can be invalid UTF-8 or a
/// continuation byte, so per-string boundaries need not be visited). When a non-ASCII
/// byte is found at `non_ascii_start`, validates only `&values[non_ascii_start..]` with
/// `simdutf8` (the ASCII prefix is already known valid) and skips offset-boundary checks
/// for offsets strictly inside the ASCII prefix before checking that no remaining string
/// boundary lands on a UTF-8 continuation byte (`0x80..=0xBF`). Together those two
/// conditions are necessary and sufficient for every individual string to be valid UTF-8.
///
/// # Panics
///
/// Panics if `offsets.len()` is not a multiple of 4.
#[must_use]
fn validate_utf8_byte_arrays(values: &[u8], offsets: &[u8], base_offset: u32) -> bool {
    assert!(offsets.len().is_multiple_of(4));
    let non_ascii_start = match validate_utf8_buffer(values) {
        Ok(None) => return true,
        Ok(Some(start)) => start,
        Err(()) => return false,
    };
    let (offset_chunks, _) = offsets.as_chunks::<4>();
    let first_check = offset_chunks.partition_point(|&raw| {
        (u32::from_le_bytes(raw).wrapping_sub(base_offset) as usize) < non_ascii_start
    });
    let mut bad = 0_u8;
    for &raw in &offset_chunks[first_check..] {
        let pos = u32::from_le_bytes(raw).wrapping_sub(base_offset) as usize;
        if let Some(&b) = values.get(pos) {
            bad |= u8::from((b & 0xC0) == 0x80);
        }
    }
    bad == 0
}

/// Validates that every string in `values` described by monotonically ordered `[start, len]`
/// dictionary `entries` covering `values` back to back is valid UTF-8.
///
/// Shares the single-pass ASCII fast path and tail `simdutf8` validation of
/// [`validate_utf8_byte_arrays`], checking entry starts from the first non-ASCII byte onward
/// against UTF-8 continuation bytes (`0x80..=0xBF`).
#[must_use]
pub(super) fn validate_utf8_dict_entries(values: &[u8], entries: &[[u32; 2]]) -> bool {
    let non_ascii_start = match validate_utf8_buffer(values) {
        Ok(None) => return true,
        Ok(Some(start)) => start,
        Err(()) => return false,
    };
    let first_check = entries.partition_point(|&[start, _]| (start as usize) < non_ascii_start);
    let mut bad = 0_u8;
    for &[start, _] in &entries[first_check..] {
        if let Some(&b) = values.get(start as usize) {
            bad |= u8::from((b & 0xC0) == 0x80);
        }
    }
    bad == 0
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::encoding::delta_binary_packed::test_support::{
        encode_delta_byte_array, encode_delta_length_byte_array, encode_i32_stream,
    };
    use crate::primitives::count_ones_bits;

    fn encode_plain(strings: &[&[u8]]) -> Vec<u8> {
        let mut out = Vec::new();
        for s in strings {
            out.extend_from_slice(&u32::try_from(s.len()).unwrap().to_le_bytes());
            out.extend_from_slice(s);
        }
        out
    }

    fn read_offsets(raw: &[u8], base: u32) -> Vec<u32> {
        std::iter::once(base)
            .chain(
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(u32::from_le_bytes),
            )
            .collect()
    }

    fn assert_decoded_strings(values: &[u8], offsets: &[u8], base: u32, expected: &[&[u8]]) {
        let offsets = read_offsets(offsets, base);
        assert_eq!(offsets.len(), expected.len() + 1);
        for (i, want) in expected.iter().enumerate() {
            let start = (offsets[i] - base) as usize;
            let end = (offsets[i + 1] - base) as usize;
            assert_eq!(&values[start..end], *want);
        }
    }

    #[test]
    fn const_len_fast_path_and_mismatch_fallback() {
        for len in [1_usize, 10, 16, 17, 24, 32] {
            let owned: Vec<Vec<u8>> = (0..35)
                .map(|i| vec![u8::try_from((i * 13 + len) & 0x7F).unwrap(); len])
                .collect();
            let mut with_mismatch = owned.clone();
            with_mismatch[19] = vec![b'z'; len + 3];

            for case in [&owned, &with_mismatch] {
                let slices: Vec<&[u8]> = case.iter().map(Vec::as_slice).collect();
                let encoded = encode_plain(&slices);
                let total: usize = slices.iter().map(|s| s.len()).sum();
                let mut dst_values = vec![0xAA_u8; total + 64];
                let mut dst_offsets = vec![0_u8; slices.len() * 4];
                let decoded = decode_plain_byte_arrays(
                    &encoded,
                    ByteArrayOutput {
                        values: &mut dst_values,
                        offsets: &mut dst_offsets,
                        base_offset: 12,
                    },
                )
                .unwrap();
                assert_eq!(
                    (
                        decoded.value_count as usize,
                        decoded.dst_written as usize,
                        decoded.src_consumed as usize
                    ),
                    (slices.len(), total, encoded.len())
                );
                assert_decoded_strings(&dst_values, &dst_offsets, 12, &slices);
            }
        }
    }

    #[test]
    fn utf8_validation_catches_split_multibyte_sequences_across_boundaries() {
        let check = |strings: &[&[u8]], base: u32| {
            let encoded = encode_plain(strings);
            let total: usize = strings.iter().map(|s| s.len()).sum();
            let mut values = vec![0_u8; total];
            let mut offsets = vec![0_u8; strings.len() * 4];
            decode_plain_byte_arrays(
                &encoded,
                ByteArrayOutput {
                    values: &mut values,
                    offsets: &mut offsets,
                    base_offset: base,
                },
            )
            .unwrap();
            validate_utf8_byte_arrays(&values, &offsets, base)
        };

        assert!(!check(&[&[0xC2], &[0xA2]], 0));
        assert!(!check(&[&[0xE2], &[], &[0x82, 0xAC]], 7));
        assert!(!check(&[b"ok", &[0xFF]], 0));
        assert!(check(
            &[
                b"",
                "café".as_bytes(),
                "日本語".as_bytes(),
                "🦀".as_bytes(),
                b""
            ],
            5
        ));
        assert!(check(&[b"hello", b"", b"world"], 0));
        assert!(check(&["🦀".as_bytes()], 3));
    }

    #[test]
    fn first_non_ascii_finds_exact_index_across_chunk_boundaries() {
        assert_eq!(first_non_ascii(&[]), None);
        let lengths: Vec<usize> = (0..=66)
            .chain([71, 72, 127, 128, 129, 191, 192, 193])
            .collect();
        for len in lengths {
            let ascii = vec![0x7F_u8; len];
            assert_eq!(first_non_ascii(&ascii), None, "all-ascii len={len}");
            for pos in 0..len {
                for marker in [0x80_u8, 0xBF, 0xC2, 0xF4, 0xFF] {
                    let mut buf = vec![0x7F_u8; len];
                    buf[pos] = marker;
                    if pos + 3 < len {
                        buf[pos + 3] = 0xFE;
                    }
                    assert_eq!(
                        first_non_ascii(&buf),
                        Some(pos),
                        "len={len}, pos={pos}, marker={marker:#x}"
                    );
                }
            }
        }
    }

    #[test]
    fn utf8_validation_handles_ascii_prefix_and_boundary_edge_cases() {
        let check = |strings: &[&[u8]], base: u32| {
            let mut values = Vec::new();
            let mut offsets = Vec::with_capacity(strings.len() * 4);
            for s in strings {
                values.extend_from_slice(s);
                let end = base + u32::try_from(values.len()).unwrap();
                offsets.extend_from_slice(&end.to_le_bytes());
            }
            validate_utf8_byte_arrays(&values, &offsets, base)
        };

        // Empty and all-ASCII buffers with base_offset == 0 and > 0.
        assert!(check(&[], 0));
        assert!(check(&[b"", b""], 19));
        let ascii_prefix: Vec<Vec<u8>> = (0..64)
            .map(|i| format!("row-{i:04}-ascii"))
            .map(String::into_bytes)
            .collect();
        let ascii_slices: Vec<&[u8]> = ascii_prefix.iter().map(Vec::as_slice).collect();
        assert!(check(&ascii_slices, 0));
        assert!(check(&ascii_slices, 1_024));

        // Large ASCII prefix followed by valid multibyte tail with empty strings before,
        // right at, and after `non_ascii_start`.
        let mut with_valid_tail = ascii_slices.clone();
        with_valid_tail.push(b"");
        with_valid_tail.push("café".as_bytes());
        with_valid_tail.push(b"");
        with_valid_tail.push("日本語".as_bytes());
        with_valid_tail.push(b"tail");
        with_valid_tail.push(b"");
        assert!(check(&with_valid_tail, 0));
        assert!(check(&with_valid_tail, 4_096));

        // Valid multibyte starting immediately at `non_ascii_start` after empty strings.
        assert!(check(&[b"prefix", b"", b"", "é".as_bytes(), b""], 17));

        // Split multibyte right at `non_ascii_start` (with and without ASCII prefix / empty strings).
        let mut split_at_start = ascii_slices.clone();
        split_at_start.push(&[b'x', 0xC3]);
        split_at_start.push(&[0xA9, b'y']);
        assert!(!check(&split_at_start, 0));
        assert!(!check(&split_at_start, 512));

        let mut split_at_start_with_empty = ascii_slices.clone();
        split_at_start_with_empty.push(b"");
        split_at_start_with_empty.push(&[0xE2, 0x82]);
        split_at_start_with_empty.push(b"");
        split_at_start_with_empty.push(&[0xAC]);
        assert!(!check(&split_at_start_with_empty, 99));

        // Split multibyte later after a valid multibyte string.
        let mut split_later = ascii_slices.clone();
        split_later.push("é".as_bytes());
        split_later.push(&[0xF0, 0x9F]);
        split_later.push(&[0xA6, 0x80]);
        assert!(!check(&split_later, 33));

        // Continuation byte right at `non_ascii_start`.
        let mut cont_at_start = ascii_slices.clone();
        cont_at_start.push(&[0x80, b'a']);
        assert!(!check(&cont_at_start, 0));
        assert!(!check(&cont_at_start, 77));
        assert!(!check(&[b"ascii", &[0xBF]], 12));

        // Invalid UTF-8 in tail after large ASCII prefix.
        let mut invalid_tail = ascii_slices;
        invalid_tail.push(&[0xC3, 0x28]);
        assert!(!check(&invalid_tail, 256));
    }

    proptest! {
        #[test]
        fn utf8_validation_matches_per_string_from_utf8(
            strings in prop::collection::vec(
                prop::collection::vec(any::<u8>(), 0..=16),
                0..=32,
            ),
            base_offset in 0_u32..=10_000,
        ) {
            let mut values = Vec::new();
            let mut offsets = Vec::with_capacity(strings.len() * 4);
            for s in &strings {
                values.extend_from_slice(s);
                let end = base_offset + u32::try_from(values.len()).unwrap();
                offsets.extend_from_slice(&end.to_le_bytes());
            }
            let expected = strings.iter().all(|s| std::str::from_utf8(s).is_ok());
            prop_assert_eq!(validate_utf8_byte_arrays(&values, &offsets, base_offset), expected);
        }
    }

    fn decode_delta_length_values(
        decoder: &mut DeltaLengthByteArrayDecoder,
        section: &[u8],
        values: &mut [u8],
        row_count: usize,
    ) -> Result<(ByteArrayDecoded, Vec<u8>), PageReadError> {
        let mut offsets = vec![0_u8; row_count * 4];
        let output = ByteArrayOutput {
            values,
            offsets: &mut offsets,
            base_offset: 0,
        };
        let outcome = decode_delta_length_byte_arrays(decoder, section, output)?;
        Ok((outcome, offsets))
    }

    fn decode_delta_length_all(
        section: &[u8],
        values_size: usize,
        batch_row_count: u32,
    ) -> Result<Vec<Vec<u8>>, PageReadError> {
        let mut decoder = DeltaLengthByteArrayDecoder::new(section)?;
        let mut count_left = decoder.lengths().value_count();
        let mut strings = Vec::with_capacity(count_left as usize);
        let mut buffer = vec![0_u8; values_size];
        while count_left > 0 {
            let row_count = count_left.min(batch_row_count) as usize;
            let (outcome, offsets) =
                decode_delta_length_values(&mut decoder, section, &mut buffer, row_count)?;
            let mut start = 0_usize;
            for end in &offsets.as_chunks::<4>().0[..outcome.value_count as usize] {
                let end = u32::from_le_bytes(*end) as usize;
                strings.push(buffer[start..end].to_vec());
                start = end;
            }
            assert_eq!(start, outcome.dst_written as usize);
            assert_eq!(outcome.src_consumed, outcome.dst_written);
            count_left -= outcome.value_count;
            if let Some(needed) = outcome.next_value_size {
                assert!(needed as usize > buffer.len() - start);
                if outcome.value_count == 0 {
                    buffer.resize(needed as usize, 0);
                }
            }
        }
        assert_eq!(decoder.size_read() as usize, section.len());
        decoder.lengths().check_values_read()?;
        Ok(strings)
    }

    fn split_strings(buffer: &[u8], offsets: &[u8]) -> Vec<Vec<u8>> {
        let mut start = 0_usize;
        offsets
            .as_chunks::<4>()
            .0
            .iter()
            .map(|end| {
                let end = u32::from_le_bytes(*end) as usize;
                let string = buffer[start..end].to_vec();
                start = end;
                string
            })
            .collect()
    }

    fn decode_delta_byte_array_values(
        decoder: &mut DeltaByteArrayDecoder,
        section: &[u8],
        previous: &mut Vec<u8>,
        buffer: &mut [u8],
        row_count: usize,
    ) -> Result<(ByteArrayDecoded, Vec<u8>), PageReadError> {
        let mut offsets = vec![0_u8; row_count * 4];
        let output = ByteArrayOutput {
            values: buffer,
            offsets: &mut offsets,
            base_offset: 0,
        };
        let outcome = decode_delta_byte_arrays(decoder, section, previous, output)?;
        Ok((outcome, offsets))
    }

    fn decode_delta_byte_array_all(
        section: &[u8],
        skip_count: u32,
        values_size: usize,
        batch_row_count: u32,
    ) -> Result<Vec<Vec<u8>>, PageReadError> {
        let mut decoder = DeltaByteArrayDecoder::new(section)?;
        let mut previous = Vec::new();
        decoder.skip(section, &mut previous, None, skip_count)?;
        let mut count_left = decoder.prefix_lengths().value_count_left();
        let mut strings = Vec::with_capacity(count_left as usize);
        let mut buffer = vec![0_u8; values_size];
        while count_left > 0 {
            let row_count = count_left.min(batch_row_count) as usize;
            let size_left = decoder.value_size_left(section)?;
            let (outcome, offsets) = decode_delta_byte_array_values(
                &mut decoder,
                section,
                &mut previous,
                &mut buffer,
                row_count,
            )?;
            let rows = outcome.value_count as usize;
            strings.extend(split_strings(&buffer, &offsets[..rows * 4]));
            if rows > 0 {
                assert_eq!(&previous, strings.last().unwrap());
            }
            assert_eq!(
                decoder.value_size_left(section)?,
                size_left - u64::from(outcome.dst_written)
            );
            count_left -= outcome.value_count;
            if let Some(needed) = outcome.next_value_size
                && rows == 0
            {
                buffer.resize(needed as usize, 0);
            }
        }
        assert_eq!(decoder.size_read() as usize, section.len());
        decoder.prefix_lengths().check_values_read()?;
        Ok(strings)
    }

    proptest! {
        #[test]
        fn dense_decode_and_offset_spread_match_reference(
            validity in prop::collection::vec(any::<u8>(), 1..32),
            bit_offset in 0_usize..16,
            row_count in 0_usize..160,
            strings in prop::collection::vec(prop::collection::vec(any::<u8>(), 0..48), 0..160),
            base_offset in 0_u32..1000,
            cap_limit in 0_usize..512,
        ) {
            let max_bits = validity.len() * 8;
            if bit_offset > max_bits {
                return Ok(());
            }
            let rows = row_count.min(max_bits - bit_offset);
            let valid_count = count_ones_bits(&validity, bit_offset, rows) as usize;
            let dense_strings: Vec<&[u8]> = (0..valid_count)
                .map(|i| if strings.is_empty() { &[][..] } else { strings[i % strings.len()].as_slice() })
                .collect();
            let encoded = encode_plain(&dense_strings);
            let total_bytes: usize = dense_strings.iter().map(|s| s.len()).sum();

            for cap in [total_bytes + 64, total_bytes, cap_limit] {
                let mut dst_values = vec![0xDE_u8; cap];
                let mut dst_offsets = vec![0xAA_u8; rows * 4];
                let valid_count_u32 = u32::try_from(valid_count).unwrap();
                let decoded = decode_plain_byte_arrays(
                    &encoded,
                    ByteArrayOutput {
                        values: &mut dst_values,
                        offsets: &mut dst_offsets[(rows - valid_count) * 4..],
                        base_offset,
                    },
                )
                .unwrap();
                let covered = spread_offsets_in_place(
                    &mut dst_offsets,
                    BitMaskSlice {
                        bytes: &validity,
                        bit_offset,
                        ones_count: valid_count_u32,
                    },
                    decoded.value_count,
                    base_offset,
                ) as usize;

                let offsets = read_offsets(&dst_offsets[..covered * 4], base_offset);
                let mut dense_idx = 0_usize;
                let mut expected_bytes = 0_usize;
                for row in 0..covered {
                    let bit = bit_offset + row;
                    let is_valid = (validity[bit >> 3] >> (bit & 7)) & 1 != 0;
                    let start = (offsets[row] - base_offset) as usize;
                    let end = (offsets[row + 1] - base_offset) as usize;
                    if is_valid {
                        let want = dense_strings[dense_idx];
                        prop_assert_eq!(&dst_values[start..end], want);
                        dense_idx += 1;
                        expected_bytes += want.len();
                    } else {
                        prop_assert_eq!(start, end);
                    }
                }
                prop_assert_eq!(dense_idx, decoded.value_count as usize);
                let dst_written = decoded.dst_written as usize;
                let src_consumed = decoded.src_consumed as usize;
                prop_assert_eq!(expected_bytes, dst_written);
                prop_assert_eq!(src_consumed, expected_bytes + dense_idx * 4);
                if covered == rows {
                    prop_assert_eq!(decoded.next_value_size, None);
                    prop_assert_eq!(src_consumed, encoded.len());
                } else {
                    let next_len = dense_strings[dense_idx].len();
                    prop_assert_eq!(decoded.next_value_size, Some(u32::try_from(next_len).unwrap()));
                    prop_assert!(next_len > cap - dst_written);
                }
            }
        }

        #[test]
        fn random_delta_length_strings_round_trip_at_any_buffer_and_batch_size(
            strings in prop::collection::vec(
                prop::collection::vec(any::<u8>(), 0..40),
                0..200,
            ),
            values_size in 1_usize..128,
            batch_row_count in 1_u32..160,
        ) {
            let slices: Vec<&[u8]> = strings.iter().map(Vec::as_slice).collect();
            let section = encode_delta_length_byte_array(&slices);
            let decoded_strings = decode_delta_length_all(&section, values_size, batch_row_count).unwrap();
            prop_assert_eq!(decoded_strings, strings);
        }

        #[test]
        fn random_delta_byte_array_strings_read_after_any_skip_match_a_whole_read(
            mut strings in prop::collection::vec(
                prop::collection::vec(b'a'..=b'f', 0..48),
                0..160,
            ),
            values_size in 1_usize..96,
            batch_row_count in 1_u32..80,
            skip_count in 0_usize..=160,
        ) {
            if values_size % 2 == 0 {
                strings.sort();
            }
            let slices: Vec<&[u8]> = strings.iter().map(Vec::as_slice).collect();
            let section = encode_delta_byte_array(&slices);
            let skip_count = skip_count.min(strings.len());
            let skip_count_u32 = u32::try_from(skip_count).unwrap();
            let decoded_strings =
                decode_delta_byte_array_all(&section, skip_count_u32, values_size, batch_row_count)
                    .unwrap();
            prop_assert_eq!(&decoded_strings[..], &strings[skip_count..]);
        }
    }

    #[test]
    fn spread_offsets_in_place_handles_partial_output_full_and_sparse_nulls() {
        let base_offset = 100_u32;

        // Helper: run `spread_offsets_in_place` and verify every covered row against
        // a direct reference.
        let check = |validity: &[u8], bit_offset: usize, row_count: usize, dense_count: usize| {
            let valid_count = count_ones_bits(validity, bit_offset, row_count) as usize;
            let dense_start = row_count - valid_count;
            let mut offsets = vec![0xCC_u8; row_count * 4];
            let dense_vals: Vec<u32> = (0..dense_count)
                .map(|i| base_offset + u32::try_from((i + 1) * 7).unwrap())
                .collect();
            for (i, &val) in dense_vals.iter().enumerate() {
                let start = (dense_start + i) * 4;
                offsets[start..start + 4].copy_from_slice(&val.to_le_bytes());
            }
            let covered = spread_offsets_in_place(
                &mut offsets,
                BitMaskSlice {
                    bytes: validity,
                    bit_offset,
                    ones_count: u32::try_from(valid_count).unwrap(),
                },
                u32::try_from(dense_count).unwrap(),
                base_offset,
            ) as usize;

            let expected_covered = if dense_count == valid_count {
                row_count
            } else {
                (0..row_count)
                    .filter(|&r| {
                        let bit = bit_offset + r;
                        (validity[bit >> 3] >> (bit & 7)) & 1 != 0
                    })
                    .nth(dense_count)
                    .unwrap_or(row_count)
            };
            assert_eq!(covered, expected_covered);

            let mut cur = base_offset;
            let mut next_dense = 0_usize;
            for row in 0..covered {
                let bit = bit_offset + row;
                if (validity[bit >> 3] >> (bit & 7)) & 1 != 0 {
                    cur = dense_vals[next_dense];
                    next_dense += 1;
                }
                let got = u32::from_le_bytes(offsets[row * 4..row * 4 + 4].try_into().unwrap());
                assert_eq!(got, cur, "row {row}/{covered}");
            }
            assert_eq!(next_dense, dense_count);
        };

        // 1. Leading nulls then all valid, partial `dense_count < valid_count` (triggers
        // `dst_idx == src_idx` early exit with `covered < row_count`).
        let leading_nulls = [0b1111_0000_u8, 0xFF, 0xFF];
        check(&leading_nulls, 0, 24, 0);
        check(&leading_nulls, 0, 24, 3);
        check(&leading_nulls, 0, 24, 12);
        check(&leading_nulls, 2, 20, 5);

        // 2. Sparse validity with all-zero full bytes (`byte == 0` fast path) and fewer
        // than 8 dense offsets remaining across multiple trailing full bytes.
        let sparse = [0x00_u8, 0x05, 0x00, 0x00, 0x10, 0x00, 0x01, 0x00];
        for bit_offset in [0_usize, 1, 5, 7] {
            let row_count = 64 - bit_offset;
            let valid_count = count_ones_bits(&sparse, bit_offset, row_count) as usize;
            for dense_count in 0..=valid_count {
                check(&sparse, bit_offset, row_count, dense_count);
            }
        }

        // 3. Multi-word (> 256 rows) exercising 64-bit all-ones, all-zeros, mixed words,
        // `byte == 0xFF`, and early exit across unaligned bit offsets.
        let mut multi_word = Vec::new();
        multi_word.extend_from_slice(&[0xFF; 8]); // 64 valid
        multi_word.extend_from_slice(&[0x00; 8]); // 64 null
        multi_word.extend_from_slice(&[0xAA, 0x55, 0xFF, 0x00, 0x01, 0x80, 0xF0, 0x0F]); // mixed
        multi_word.extend_from_slice(&[0xFF; 10]); // 80 valid (triggers `dst_idx == src_idx`)
        for bit_offset in 0_usize..8 {
            let row_count = multi_word.len() * 8 - bit_offset;
            let valid_count = count_ones_bits(&multi_word, bit_offset, row_count) as usize;
            for dense_count in [0, 1, 32, 64, 70, valid_count / 2, valid_count] {
                if dense_count <= valid_count {
                    check(&multi_word, bit_offset, row_count, dense_count);
                }
            }
        }
    }

    #[test]
    fn decode_byte_array_slots_short_circuits_zero_values() {
        let mut values = [0_u8; 8];
        let mut offsets = [0xFF_u8; 16];
        let validity_zero = [0_u8; 1];
        for slot_validity in [
            SlotValidity::AllNull,
            SlotValidity::Mixed(BitMaskSlice {
                bytes: &validity_zero,
                bit_offset: 0,
                ones_count: 0,
            }),
        ] {
            offsets.fill(0xFF);
            let target = ValuesTarget {
                values: &mut values,
                offsets: &mut offsets,
                bit_offset: 0,
                base_offset: 42,
                binary_layout: BinaryLayout::Offsets32,
                view_buffer_index: 0,
                borrowed_view_buffer_index: None,
                slot_count: 4,
            };
            let step = decode_byte_array_slots(slot_validity, target, true, |_| {
                panic!("decode_dense must not be called when value_count == 0");
            })
            .unwrap();
            assert_eq!(step, Step::whole(4, 0, 0));
            for slot in offsets.as_chunks::<4>().0 {
                assert_eq!(u32::from_le_bytes(*slot), 42);
            }
        }
    }

    #[test]
    fn decode_plain_byte_arrays_rejects_huge_first_length_without_overflow() {
        // `len0_u32 >= u32::MAX - 3` with `>= 8` rows must not overflow `4 + len0`
        // in the constant-length fast-path check.
        let mut src = Vec::new();
        src.extend_from_slice(&u32::MAX.to_le_bytes());
        src.extend_from_slice(&[0_u8; 32]);
        let mut dst_values = [0_u8; 64];
        let mut dst_offsets = [0_u8; 8 * 4];
        let output = ByteArrayOutput {
            values: &mut dst_values,
            offsets: &mut dst_offsets,
            base_offset: 0,
        };
        assert_eq!(
            decode_plain_byte_arrays(&src, output),
            Err(ByteArrayTruncated)
        );
    }

    #[test]
    fn delta_byte_array_rejects_rebuilt_value_exceeding_i32_max() {
        // Case 1: first value in call (`rebuild_first_byte_array`) exceeds `i32::MAX`.
        let mut section1 = encode_i32_stream(&[1]);
        section1.extend_from_slice(&encode_i32_stream(&[i32::MAX]));
        let mut decoder1 = DeltaByteArrayDecoder::new(&section1).unwrap();
        let mut previous1 = vec![b'x'];
        let mut dst_offsets1 = [0_u8; 4];
        assert_eq!(
            decode_delta_byte_arrays(
                &mut decoder1,
                &section1,
                &mut previous1,
                ByteArrayOutput {
                    values: &mut [],
                    offsets: &mut dst_offsets1,
                    base_offset: 0,
                },
            ),
            Err(DeltaByteArrayError::ValueTooLarge {
                size: i32::MAX.cast_unsigned() + 1,
            }
            .into())
        );

        // Case 2: second value in call (`rebuild_byte_arrays_checked`) exceeds `i32::MAX`.
        let mut section2 = encode_i32_stream(&[0, 1]);
        section2.extend_from_slice(&encode_i32_stream(&[1, i32::MAX]));
        section2.push(b'a');
        let mut decoder2 = DeltaByteArrayDecoder::new(&section2).unwrap();
        let mut previous2 = Vec::new();
        let mut dst_values2 = [0_u8; 8];
        let mut dst_offsets2 = [0_u8; 8];
        assert_eq!(
            decode_delta_byte_arrays(
                &mut decoder2,
                &section2,
                &mut previous2,
                ByteArrayOutput {
                    values: &mut dst_values2,
                    offsets: &mut dst_offsets2,
                    base_offset: 0,
                },
            ),
            Err(DeltaByteArrayError::ValueTooLarge {
                size: i32::MAX.cast_unsigned() + 1,
            }
            .into())
        );
    }

    #[test]
    fn pack_byte_view_matches_reference_with_and_without_slack() {
        for len in 0_usize..=20 {
            let payload: Vec<u8> = (0..len).map(|i| b'a' + (i as u8 % 26)).collect();
            let mut with_slack = payload.clone();
            with_slack.extend_from_slice(&[0xFF; 20]);

            let expected = {
                let mut view = [0_u8; 16];
                view[..4].copy_from_slice(&(len as u32).to_le_bytes());
                if len <= 12 {
                    view[4..4 + len].copy_from_slice(&payload);
                } else {
                    view[4..8].copy_from_slice(&payload[..4]);
                    view[8..12].copy_from_slice(&7_u32.to_le_bytes());
                    view[12..16].copy_from_slice(&42_u32.to_le_bytes());
                }
                view
            };
            assert_eq!(
                pack_byte_view(&payload, 0, len as u32, 7, 42),
                expected,
                "no slack len={len}"
            );
            assert_eq!(
                pack_byte_view(&with_slack, 0, len as u32, 7, 42),
                expected,
                "with slack len={len}"
            );
        }
    }

    #[test]
    fn spread_views_in_place_matches_scalar_across_masks_and_bit_offsets() {
        let mut multi_word = Vec::new();
        multi_word.extend_from_slice(&[0xFF; 8]); // 64 valid (triggers `src == dst_end`)
        multi_word.extend_from_slice(&[0x00; 8]); // 64 null
        multi_word.extend_from_slice(&[0xAA, 0x55, 0xFF, 0x00, 0x01, 0x80, 0xF0, 0x0F]); // mixed
        multi_word.extend_from_slice(&[0xFF; 9]); // 72 valid
        multi_word.extend_from_slice(&[0x00; 9]); // 72 null
        let patterns: &[&[u8]] = &[
            &[0xFF, 0xFF, 0xFF],
            &[0x00, 0x00, 0x00],
            &[0xFF, 0x00, 0xAA, 0x55, 0x01, 0x80],
            &multi_word,
        ];
        for &bytes in patterns {
            for bit_offset in 0_usize..8 {
                let max_rows = bytes.len() * 8 - bit_offset;
                for row_count in [0_usize, 1, 7, 8, 9, 16, 64, 71, 135, max_rows] {
                    if row_count > max_rows {
                        continue;
                    }
                    let ones = count_ones_bits(bytes, bit_offset, row_count);
                    for dense_count in [0, ones / 2, ones] {
                        let expected_covered = if dense_count == ones {
                            row_count
                        } else {
                            (0..row_count)
                                .filter(|&r| {
                                    let b = bit_offset + r;
                                    (bytes[b >> 3] >> (b & 7)) & 1 != 0
                                })
                                .nth(dense_count as usize)
                                .unwrap_or(row_count)
                        };
                        let mut dense = vec![0xEE_u8; row_count * 16];
                        for i in 0..dense_count as usize {
                            let slot = &mut dense[i * 16..(i + 1) * 16];
                            slot[..4].copy_from_slice(&(i as u32 + 1).to_le_bytes());
                            slot[4..16].fill((i as u8).wrapping_add(1));
                        }
                        let mut expected = vec![0_u8; expected_covered * 16];
                        let mut src = 0_usize;
                        for dst in 0..expected_covered {
                            let b = bit_offset + dst;
                            if (bytes[b >> 3] >> (b & 7)) & 1 != 0 {
                                expected[dst * 16..(dst + 1) * 16]
                                    .copy_from_slice(&dense[src * 16..(src + 1) * 16]);
                                src += 1;
                            }
                        }
                        let covered = spread_views_in_place(
                            &mut dense,
                            BitMaskSlice {
                                bytes,
                                bit_offset,
                                ones_count: ones,
                            },
                            dense_count,
                        ) as usize;
                        assert_eq!(covered, expected_covered);
                        assert_eq!(
                            &dense[..covered * 16],
                            expected.as_slice(),
                            "bit_offset={bit_offset} rows={row_count} dense={dense_count}"
                        );
                    }
                }
            }
        }
    }
}
