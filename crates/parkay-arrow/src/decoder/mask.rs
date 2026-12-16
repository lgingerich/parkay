//! Pure LSB-first row-selection bitmask kernels used by [`super::RowGroupDecoder`].

use arrow_array::{Array, BooleanArray};
use arrow_buffer::{BooleanBuffer, Buffer, MutableBuffer};

/// Returns the 0-based index of the first set bit in `mask[0..bit_len]`, or `None` if all
/// `bit_len` bits are zero.
pub(super) fn first_set_bit(mask: &[u8], bit_len: u32) -> Option<u32> {
    let full_bytes = (bit_len / 8) as usize;
    for (byte_idx, &byte) in mask[..full_bytes].iter().enumerate() {
        if byte != 0 {
            return Some((byte_idx as u32) * 8 + byte.trailing_zeros());
        }
    }
    let rem = bit_len % 8;
    if rem != 0 {
        let byte = mask[full_bytes] & ((1_u8 << rem) - 1);
        if byte != 0 {
            return Some((full_bytes as u32) * 8 + byte.trailing_zeros());
        }
    }
    None
}

/// Returns the 0-based index of the last set bit in `mask[0..bit_len]`, or `None` if all
/// `bit_len` bits are zero.
pub(super) fn last_set_bit(mask: &[u8], bit_len: u32) -> Option<u32> {
    let full_bytes = (bit_len / 8) as usize;
    let rem = bit_len % 8;
    if rem != 0 {
        let byte = mask[full_bytes] & ((1_u8 << rem) - 1);
        if byte != 0 {
            return Some((full_bytes as u32) * 8 + byte.ilog2());
        }
    }
    for (byte_idx, &byte) in mask[..full_bytes].iter().enumerate().rev() {
        if byte != 0 {
            return Some((byte_idx as u32) * 8 + byte.ilog2());
        }
    }
    None
}

/// Extracts `window_rows` bits starting at `start_bit` from `src` into a fresh 0-aligned
/// LSB-first bitmask.
pub(super) fn extract_window_mask(src: &[u8], start_bit: u32, window_rows: u32) -> Vec<u8> {
    let rows = window_rows as usize;
    let byte_len = rows.div_ceil(8);
    let mut out = vec![0_u8; byte_len];
    let bit_off = (start_bit as usize) % 8;
    let byte_off = (start_bit as usize) / 8;
    if bit_off == 0 {
        out.copy_from_slice(&src[byte_off..byte_off + byte_len]);
    } else {
        let shift = bit_off;
        let inv = 8 - shift;
        for (i, dst) in out.iter_mut().enumerate() {
            let lo = src[byte_off + i] >> shift;
            let hi = src.get(byte_off + i + 1).copied().unwrap_or(0) << inv;
            *dst = lo | hi;
        }
    }
    let rem = rows % 8;
    if rem != 0 {
        out[byte_len - 1] &= (1_u8 << rem) - 1;
    }
    out
}

/// Builds an LSB-first bitmask of `window_rows` set bits (`1`).
pub(super) fn all_ones_mask(window_rows: u32) -> Vec<u8> {
    let rows = window_rows as usize;
    let byte_len = rows.div_ceil(8);
    let mut mask = vec![0xFF_u8; byte_len];
    let rem = rows % 8;
    if rem != 0 {
        mask[byte_len - 1] = (1_u8 << rem) - 1;
    }
    mask
}

/// Packs `eval_results` (covering all `window_rows` rows) into a fresh LSB-first bitmask,
/// returning `(surviving, mask)`.
pub(super) fn build_mask_from_eval(eval_results: &[bool], window_rows: u32) -> (usize, Vec<u8>) {
    let rows = window_rows as usize;
    debug_assert_eq!(eval_results.len(), rows);
    let mut window_mask = vec![0_u8; rows.div_ceil(8)];
    let mut surviving = 0_usize;
    for (out_byte, chunk) in window_mask.iter_mut().zip(eval_results.chunks(8)) {
        let mut byte = 0_u8;
        for (bit, &keep) in chunk.iter().enumerate() {
            byte |= u8::from(keep) << bit;
        }
        *out_byte = byte;
        surviving += byte.count_ones() as usize;
    }
    (surviving, window_mask)
}

/// Clears bits in `window_mask` wherever `eval_results[k]` is `false` for the `k`-th
/// currently selected row, returning the new surviving row count.
pub(super) fn apply_eval_to_subset_mask(
    eval_results: &[bool],
    window_rows: u32,
    window_mask: &mut [u8],
) -> usize {
    let rows = window_rows as usize;
    let mut k = 0_usize;
    let mut surviving = 0_usize;
    for (byte_idx, out_byte) in window_mask.iter_mut().enumerate() {
        let mut bits = *out_byte;
        let base_row = byte_idx * 8;
        let mut new_byte = bits;
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            let row = base_row + tz;
            if row >= rows {
                break;
            }
            if eval_results[k] {
                surviving += 1;
            } else {
                new_byte &= !(1_u8 << tz);
            }
            k += 1;
            bits &= bits - 1;
        }
        *out_byte = new_byte;
    }
    debug_assert_eq!(k, eval_results.len());
    surviving
}

/// Packs a [`BooleanArray`] (covering all `window_rows` rows) into a fresh LSB-first
/// bitmask, returning `(surviving, mask)`.
pub(super) fn build_mask_from_boolean_array(
    mask_arr: &BooleanArray,
    window_rows: u32,
) -> (usize, Vec<u8>) {
    let rows = window_rows as usize;
    debug_assert_eq!(mask_arr.len(), rows);
    let byte_len = rows.div_ceil(8);
    let mut window_mask = vec![0_u8; byte_len];
    let values = mask_arr.values();
    if mask_arr.null_count() == 0 && values.offset().is_multiple_of(8) {
        let byte_off = values.offset() / 8;
        let src = &values.inner().as_slice()[byte_off..byte_off + byte_len];
        window_mask.copy_from_slice(src);
        let rem = rows % 8;
        if rem != 0 {
            window_mask[byte_len - 1] &= (1_u8 << rem) - 1;
        }
        let surviving = window_mask.iter().map(|b| b.count_ones() as usize).sum();
        return (surviving, window_mask);
    }
    let mut surviving = 0_usize;
    for (byte_idx, out_byte) in window_mask.iter_mut().enumerate() {
        let base = byte_idx * 8;
        let end = (base + 8).min(rows);
        let mut byte = 0_u8;
        for i in base..end {
            if mask_arr.is_valid(i) && mask_arr.value(i) {
                byte |= 1_u8 << (i - base);
            }
        }
        *out_byte = byte;
        surviving += byte.count_ones() as usize;
    }
    (surviving, window_mask)
}

/// Applies a [`BooleanArray`] predicate mask directly to a subset `window_mask` without
/// staging an intermediate `Vec<bool>`, returning the surviving row count.
pub(super) fn apply_boolean_array_to_subset_mask(
    mask_arr: &BooleanArray,
    window_rows: u32,
    window_mask: &mut [u8],
) -> usize {
    let rows = window_rows as usize;
    let mut k = 0_usize;
    let mut surviving = 0_usize;
    for (byte_idx, out_byte) in window_mask.iter_mut().enumerate() {
        let mut bits = *out_byte;
        let base_row = byte_idx * 8;
        let mut new_byte = bits;
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            let row = base_row + tz;
            if row >= rows {
                break;
            }
            if mask_arr.is_valid(k) && mask_arr.value(k) {
                surviving += 1;
            } else {
                new_byte &= !(1_u8 << tz);
            }
            k += 1;
            bits &= bits - 1;
        }
        *out_byte = new_byte;
    }
    debug_assert_eq!(k, mask_arr.len());
    surviving
}

/// Builds the relative [`BooleanArray`] compacting a leaf decoded under `decoded_mask`
/// (`None` means all `window_rows` were decoded) down to the final `final_mask` subset.
pub(super) fn build_relative_filter_mask(
    decoded_mask: Option<&[u8]>,
    final_mask: &[u8],
    window_rows: u32,
    decoded_len: usize,
) -> BooleanArray {
    let rows = window_rows as usize;
    let Some(orig_mask) = decoded_mask else {
        debug_assert_eq!(decoded_len, rows);
        let buf = BooleanBuffer::new(Buffer::from_slice_ref(final_mask), 0, rows);
        return BooleanArray::new(buf, None);
    };

    let mut packed = MutableBuffer::with_capacity(decoded_len.div_ceil(8));
    let mut out_byte = 0_u8;
    let mut bit_pos = 0_u8;
    for (byte_idx, (&orig_byte, &fin_byte)) in orig_mask.iter().zip(final_mask).enumerate() {
        let mut bits = orig_byte;
        let base_row = byte_idx * 8;
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            if base_row + tz >= rows {
                break;
            }
            out_byte |= ((fin_byte >> tz) & 1) << bit_pos;
            bit_pos += 1;
            if bit_pos == 8 {
                packed.push(out_byte);
                out_byte = 0;
                bit_pos = 0;
            }
            bits &= bits - 1;
        }
    }
    if bit_pos != 0 {
        packed.push(out_byte);
    }
    let buf = BooleanBuffer::new(packed.into(), 0, decoded_len);
    BooleanArray::new(buf, None)
}

/// Scans an LSB-first row-selection bitmask from `start_row` up to `total_rows`, returning
/// `(window_rows, selected_count)` where `selected_count <= max_selected` and `window_rows`
/// ends immediately after the `max_selected`-th set bit (or at `total_rows`).
pub(super) fn find_selection_window(
    mask: &[u8],
    start_row: u32,
    total_rows: u32,
    max_selected: u32,
) -> (u32, u32) {
    let mut row = start_row;
    let mut selected = 0_u32;

    // Leading partial byte.
    let bit_in_byte = row % 8;
    if bit_in_byte != 0 && row < total_rows {
        let limit = (total_rows - row).min(8 - bit_in_byte);
        let bits = (mask[(row / 8) as usize] >> bit_in_byte) & ((1_u16 << limit) - 1) as u8;
        if let Some(done) = scan_byte_bits(
            bits,
            limit,
            start_row,
            &mut row,
            &mut selected,
            max_selected,
        ) {
            return done;
        }
    }

    // Whole aligned bytes (and u64 words when 8+ full bytes remain).
    while total_rows - row >= 64 {
        let byte_idx = (row / 8) as usize;
        let word = u64::from_le_bytes([
            mask[byte_idx],
            mask[byte_idx + 1],
            mask[byte_idx + 2],
            mask[byte_idx + 3],
            mask[byte_idx + 4],
            mask[byte_idx + 5],
            mask[byte_idx + 6],
            mask[byte_idx + 7],
        ]);
        let ones = word.count_ones();
        if ones < max_selected - selected {
            selected += ones;
            row += 64;
        } else {
            let mut rem_word = word;
            while rem_word != 0 {
                let tz = rem_word.trailing_zeros();
                selected += 1;
                if selected == max_selected {
                    return (row + tz + 1 - start_row, selected);
                }
                rem_word &= rem_word - 1;
            }
            return (row + 64 - start_row, selected);
        }
    }

    while row < total_rows {
        let limit = (total_rows - row).min(8);
        let bits = mask[(row / 8) as usize] & ((1_u16 << limit) - 1) as u8;
        if let Some(done) = scan_byte_bits(
            bits,
            limit,
            start_row,
            &mut row,
            &mut selected,
            max_selected,
        ) {
            return done;
        }
    }

    (total_rows - start_row, selected)
}

/// Scans `limit` (`<= 8`) low bits of `bits`, advancing `*row` and `*selected` or returning
/// `Some((window_rows, selected))` once `max_selected` set bits have been reached.
#[inline]
fn scan_byte_bits(
    mut bits: u8,
    limit: u32,
    start_row: u32,
    row: &mut u32,
    selected: &mut u32,
    max_selected: u32,
) -> Option<(u32, u32)> {
    let ones = bits.count_ones();
    if ones < max_selected - *selected {
        *selected += ones;
        *row += limit;
        return None;
    }
    for offset in 0..limit {
        if bits & 1 != 0 {
            *selected += 1;
            if *selected == max_selected {
                return Some((*row + offset + 1 - start_row, *selected));
            }
        }
        bits >>= 1;
    }
    Some((*row + limit - start_row, *selected))
}

/// Appends `add_bits` zero bits onto `dst` (which currently holds `cur_bits` LSB-first bits).
pub(super) fn append_zero_bits(dst: &mut Vec<u8>, cur_bits: u32, add_bits: u32) {
    let total_bytes = ((cur_bits + add_bits) as usize).div_ceil(8);
    if dst.len() < total_bytes {
        dst.resize(total_bytes, 0);
    }
}

/// Appends `add_bits` LSB-first bits from `src` onto `dst` starting at bit `cur_bits`.
pub(super) fn append_window_bits(dst: &mut Vec<u8>, cur_bits: u32, src: &[u8], add_bits: u32) {
    if add_bits == 0 {
        return;
    }
    let src_bytes = (add_bits as usize).div_ceil(8);
    let rem = (add_bits % 8) as usize;
    let last_mask = if rem == 0 { 0xFF_u8 } else { (1_u8 << rem) - 1 };
    let bit_offset = (cur_bits % 8) as usize;
    if bit_offset == 0 {
        dst.extend_from_slice(&src[..src_bytes]);
        if let Some(last) = dst.last_mut() {
            *last &= last_mask;
        }
        return;
    }
    let total_bytes = ((cur_bits + add_bits) as usize).div_ceil(8);
    dst.resize(total_bytes, 0);
    let start_byte = (cur_bits / 8) as usize;
    let shift_right = 8 - bit_offset;
    for (idx, &raw) in src[..src_bytes].iter().enumerate() {
        let byte = if idx + 1 == src_bytes {
            raw & last_mask
        } else {
            raw
        };
        dst[start_byte + idx] |= byte << bit_offset;
        if start_byte + idx + 1 < total_bytes {
            dst[start_byte + idx + 1] |= byte >> shift_right;
        }
    }
}
