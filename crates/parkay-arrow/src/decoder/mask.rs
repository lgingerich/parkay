//! Pure LSB-first row-selection bitmask kernels used by [`super::RowGroupDecoder`].

use arrow_array::{Array, BooleanArray};
use arrow_buffer::{BooleanBuffer, Buffer, MutableBuffer};

/// Returns the 0-based index of the first set bit in `mask[0..bit_len]`, or `None` if all
/// `bit_len` bits are zero.
pub(super) fn first_set_bit(mask: &[u8], bit_len: u32) -> Option<u32> {
    let full_bytes = (bit_len / 8) as usize;
    let (word_chunks, tail_bytes) = mask[..full_bytes].as_chunks::<8>();
    for (word_idx, &chunk) in word_chunks.iter().enumerate() {
        let word = u64::from_le_bytes(chunk);
        if word != 0 {
            return Some((word_idx as u32) * 64 + word.trailing_zeros());
        }
    }
    let tail_base = word_chunks.len() * 8;
    for (offset, &byte) in tail_bytes.iter().enumerate() {
        if byte != 0 {
            return Some(((tail_base + offset) as u32) * 8 + byte.trailing_zeros());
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
    let (word_chunks, tail_bytes) = mask[..full_bytes].as_chunks::<8>();
    let tail_base = word_chunks.len() * 8;
    for (offset, &byte) in tail_bytes.iter().enumerate().rev() {
        if byte != 0 {
            return Some(((tail_base + offset) as u32) * 8 + byte.ilog2());
        }
    }
    for (word_idx, &chunk) in word_chunks.iter().enumerate().rev() {
        let word = u64::from_le_bytes(chunk);
        if word != 0 {
            return Some((word_idx as u32) * 64 + word.ilog2());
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
        let src_tail = &src[byte_off..];
        let word_count = (byte_len / 8).min(src_tail.len().saturating_sub(1) / 8);
        let word_bytes = word_count * 8;
        if word_count > 0 {
            let src_needed = &src_tail[..=word_bytes];
            let (out_words, _) = out[..word_bytes].as_chunks_mut::<8>();
            let (src_words, _) = src_needed[..word_bytes].as_chunks::<8>();
            let hi_shift = 64 - shift;
            for (word_idx, (dst, &lo_bytes)) in
                out_words.iter_mut().zip(src_words.iter()).enumerate()
            {
                let hi_byte = src_needed[word_idx * 8 + 8];
                let word =
                    (u64::from_le_bytes(lo_bytes) >> shift) | (u64::from(hi_byte) << hi_shift);
                *dst = word.to_le_bytes();
            }
        }
        for (offset, dst) in out[word_bytes..].iter_mut().enumerate() {
            let idx = word_bytes + offset;
            let lo = src_tail[idx] >> shift;
            let hi = src_tail.get(idx + 1).copied().unwrap_or(0) << inv;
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

/// Packs 8 booleans into one LSB-first byte via a single SWAR `u64` multiply.
#[inline]
fn pack_8_bools(chunk: [bool; 8]) -> u8 {
    // Each `u8::from(chunk[k])` sits at bit `8 * k`; multiplying by `MAGIC` shifts bit
    // `8 * k` to bit `56 + k` with zero carry into byte 7 even when all 8 lanes are 1.
    const MAGIC: u64 = 0x0102_0408_1020_4080;
    let word = u64::from_le_bytes([
        u8::from(chunk[0]),
        u8::from(chunk[1]),
        u8::from(chunk[2]),
        u8::from(chunk[3]),
        u8::from(chunk[4]),
        u8::from(chunk[5]),
        u8::from(chunk[6]),
        u8::from(chunk[7]),
    ]);
    (word.wrapping_mul(MAGIC) >> 56) as u8
}

/// Packs `eval_results` (covering all `window_rows` rows) into a fresh LSB-first bitmask,
/// returning `(surviving, mask)`.
pub(super) fn build_mask_from_eval(eval_results: &[bool], window_rows: u32) -> (usize, Vec<u8>) {
    let rows = window_rows as usize;
    debug_assert_eq!(eval_results.len(), rows);
    let byte_len = rows.div_ceil(8);
    let mut window_mask = vec![0_u8; byte_len];
    let mut surviving = 0_usize;

    let (eval_blocks, eval_after_blocks) = eval_results.as_chunks::<64>();
    let block_bytes = eval_blocks.len() * 8;
    let (out_words, _) = window_mask[..block_bytes].as_chunks_mut::<8>();
    for (out_word, block) in out_words.iter_mut().zip(eval_blocks.iter()) {
        let (lanes, _) = block.as_chunks::<8>();
        let bytes = [
            pack_8_bools(lanes[0]),
            pack_8_bools(lanes[1]),
            pack_8_bools(lanes[2]),
            pack_8_bools(lanes[3]),
            pack_8_bools(lanes[4]),
            pack_8_bools(lanes[5]),
            pack_8_bools(lanes[6]),
            pack_8_bools(lanes[7]),
        ];
        *out_word = bytes;
        surviving += u64::from_le_bytes(bytes).count_ones() as usize;
    }

    let (eval_bytes, eval_tail) = eval_after_blocks.as_chunks::<8>();
    let tail_out = &mut window_mask[block_bytes..];
    for (out_byte, &chunk) in tail_out.iter_mut().zip(eval_bytes.iter()) {
        let byte = pack_8_bools(chunk);
        *out_byte = byte;
        surviving += byte.count_ones() as usize;
    }
    if !eval_tail.is_empty() {
        let mut byte = 0_u8;
        for (bit, &keep) in eval_tail.iter().enumerate() {
            byte |= u8::from(keep) << bit;
        }
        tail_out[eval_bytes.len()] = byte;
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
    let src_slice = &src[..src_bytes];
    if src_bytes == 1 {
        let byte = src_slice[0] & last_mask;
        dst[start_byte] |= byte << bit_offset;
        if start_byte + 1 < total_bytes {
            dst[start_byte + 1] |= byte >> shift_right;
        }
        return;
    }
    dst[start_byte] |= src_slice[0] << bit_offset;
    // Write each middle destination byte once from adjacent read-only `src` bytes so there
    // is no loop-carried read-after-write dependency on `dst`.
    for (out_byte, pair) in dst[start_byte + 1..start_byte + src_bytes - 1]
        .iter_mut()
        .zip(src_slice[..src_bytes - 1].windows(2))
    {
        *out_byte |= (pair[0] >> shift_right) | (pair[1] << bit_offset);
    }
    let last = src_slice[src_bytes - 1] & last_mask;
    dst[start_byte + src_bytes - 1] |=
        (src_slice[src_bytes - 2] >> shift_right) | (last << bit_offset);
    if start_byte + src_bytes < total_bytes {
        dst[start_byte + src_bytes] |= last >> shift_right;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bit_at(mask: &[u8], bit: usize) -> bool {
        (mask[bit / 8] >> (bit % 8)) & 1 != 0
    }

    #[test]
    fn first_and_last_set_bit_across_word_boundaries() {
        for bit_len in [0_u32, 1, 7, 8, 9, 63, 64, 65, 127, 128, 133] {
            let byte_len = (bit_len as usize).div_ceil(8);
            let mut zeros = vec![0_u8; byte_len];
            // Set out-of-range high bits in the partial tail byte to confirm masking.
            if bit_len % 8 != 0 {
                zeros[byte_len - 1] = !((1_u8 << (bit_len % 8)) - 1);
            }
            assert_eq!(first_set_bit(&zeros, bit_len), None);
            assert_eq!(last_set_bit(&zeros, bit_len), None);

            for pos in 0..bit_len {
                let mut mask = zeros.clone();
                mask[(pos / 8) as usize] |= 1_u8 << (pos % 8);
                assert_eq!(first_set_bit(&mask, bit_len), Some(pos));
                assert_eq!(last_set_bit(&mask, bit_len), Some(pos));
            }
            if bit_len >= 2 {
                let mut mask = zeros.clone();
                let lo = 1_u32;
                let hi = bit_len - 1;
                mask[(lo / 8) as usize] |= 1_u8 << (lo % 8);
                mask[(hi / 8) as usize] |= 1_u8 << (hi % 8);
                assert_eq!(first_set_bit(&mask, bit_len), Some(lo));
                assert_eq!(last_set_bit(&mask, bit_len), Some(hi));
            }
        }
    }

    #[test]
    fn extract_window_mask_matches_bit_extraction() {
        let src: Vec<u8> = (0_u8..32)
            .map(|i| i.wrapping_mul(37).wrapping_add(13))
            .collect();
        for start in [0_u32, 1, 3, 7, 8, 13, 63, 64, 67] {
            for len in [0_u32, 1, 5, 8, 15, 64, 65, 128, 131] {
                if (start + len) as usize > src.len() * 8 {
                    continue;
                }
                let got = extract_window_mask(&src, start, len);
                assert_eq!(got.len(), (len as usize).div_ceil(8));
                for i in 0..len as usize {
                    assert_eq!(
                        bit_at(&got, i),
                        bit_at(&src, start as usize + i),
                        "start={start} len={len} bit={i}"
                    );
                }
                if len % 8 != 0 {
                    let tail_mask = (1_u8 << (len % 8)) - 1;
                    assert_eq!(got[got.len() - 1] & !tail_mask, 0);
                }
            }
        }
    }

    #[test]
    fn build_mask_from_eval_packs_words_and_tails() {
        for len in [0_usize, 1, 7, 8, 9, 63, 64, 65, 72, 128, 135] {
            let eval: Vec<bool> = (0..len).map(|i| (i * 7 + 3) % 5 < 2).collect();
            let (count, mask) = build_mask_from_eval(&eval, len as u32);
            let expected_count = eval.iter().filter(|&&b| b).count();
            assert_eq!(count, expected_count);
            assert_eq!(mask.len(), len.div_ceil(8));
            for (i, &expected) in eval.iter().enumerate() {
                assert_eq!(bit_at(&mask, i), expected, "len={len} bit={i}");
            }
        }
        // All-ones 64-bit block verifies SWAR multiply carries zero into byte 7.
        let all_true = vec![true; 64];
        let (count, mask) = build_mask_from_eval(&all_true, 64);
        assert_eq!(count, 64);
        assert_eq!(mask, [0xFF; 8]);
    }

    #[test]
    fn append_window_bits_handles_unaligned_lengths() {
        let src: Vec<u8> = (0_u8..24)
            .map(|i| i.wrapping_mul(53).wrapping_add(7))
            .collect();
        for cur_bits in [0_u32, 1, 3, 7, 8, 11] {
            for add_bits in [0_u32, 1, 5, 8, 9, 16, 17, 64, 73] {
                let mut dst = Vec::new();
                append_zero_bits(&mut dst, 0, cur_bits);
                // Seed prefix bits with alternating pattern.
                for b in 0..cur_bits as usize {
                    if b % 2 == 0 {
                        dst[b / 8] |= 1_u8 << (b % 8);
                    }
                }
                let prefix_copy = dst.clone();
                append_window_bits(&mut dst, cur_bits, &src, add_bits);
                assert_eq!(dst.len(), ((cur_bits + add_bits) as usize).div_ceil(8));
                for b in 0..cur_bits as usize {
                    assert_eq!(bit_at(&dst, b), bit_at(&prefix_copy, b));
                }
                for b in 0..add_bits as usize {
                    assert_eq!(
                        bit_at(&dst, cur_bits as usize + b),
                        bit_at(&src, b),
                        "cur_bits={cur_bits} add_bits={add_bits} b={b}"
                    );
                }
            }
        }
    }
}
