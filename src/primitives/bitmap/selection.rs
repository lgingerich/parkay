//! Bitmap popcounts, fills, row-selection statistics and run scanning, compaction, and
//! in-place bitwise algebra (`AND`, `OR`, `NOT`, skip/limit).

use super::{
    BIT_COUNT_MAX, BITS_AT_WINDOW, BitCursor, Bits, BitsMut, bits_at, compress_bits, select_bit,
};

/// Counts the number of set (`1`) bits in `bytes` using 8-byte chunks.
#[must_use]
fn count_ones_bytes(bytes: &[u8]) -> u32 {
    let (chunks, remainder) = bytes.as_chunks::<8>();
    let mut ones = 0_u32;
    for chunk in chunks {
        ones += u64::from_le_bytes(*chunk).count_ones();
    }
    for &byte in remainder {
        ones += byte.count_ones();
    }
    ones
}

/// Counts the number of set (`1`) bits in `src` over the bit range
/// `[src_bit_offset .. src_bit_offset + bit_count]`.
///
/// # Panics
///
/// Panics if `bit_count > u32::MAX as usize` or if `src` does not hold
/// `(src_bit_offset + bit_count).div_ceil(8)` bytes.
#[must_use]
pub(crate) fn count_ones_bits(src: &[u8], src_bit_offset: usize, bit_count: usize) -> u32 {
    if bit_count == 0 {
        return 0;
    }
    assert!(bit_count <= BIT_COUNT_MAX);
    let end_bit_total = src_bit_offset + bit_count;
    assert!(end_bit_total.div_ceil(8) <= src.len());

    let start_byte = src_bit_offset >> 3;
    let start_bit = src_bit_offset & 7;
    let end_byte = end_bit_total >> 3;
    let end_bit = end_bit_total & 7;

    if start_byte == end_byte {
        let mask = ((1_u8 << bit_count) - 1) << start_bit;
        return (src[start_byte] & mask).count_ones();
    }

    let mut ones = 0_u32;
    let full_start = if start_bit != 0 {
        let high_mask = !((1_u8 << start_bit) - 1);
        ones += (src[start_byte] & high_mask).count_ones();
        start_byte + 1
    } else {
        start_byte
    };
    ones += count_ones_bytes(&src[full_start..end_byte]);
    if end_bit != 0 {
        let low_mask = (1_u8 << end_bit) - 1;
        ones += (src[end_byte] & low_mask).count_ones();
    }
    ones
}

/// Fills `[dst.bit_offset .. dst.bit_offset + bit_count]` in `dst` with `value`
/// (`true` -> `1`, `false` -> `0`). The bits after the range in its last byte become `0`
/// ([`BitCursor`]).
///
/// # Panics
///
/// Panics if `dst` does not hold `(dst.bit_offset + bit_count).div_ceil(8)` bytes.
pub(crate) fn fill_bits(dst: BitsMut<'_>, bit_count: u32, value: bool) {
    if bit_count == 0 {
        return;
    }
    let BitsMut { bytes, bit_offset } = dst;
    assert!((bit_offset + bit_count as usize).div_ceil(8) <= bytes.len());
    let mut cursor = BitCursor::new(bytes, bit_offset);
    cursor.push_repeated(bytes, value, bit_count);
    cursor.finish(bytes);
}

/// Fills `[dst.bit_offset .. dst.bit_offset + bit_count]` in `dst` with `value`
/// (`true` -> `1`, `false` -> `0`), preserving all bits strictly outside
/// `[dst.bit_offset, dst.bit_offset + bit_count)`.
///
/// # Panics
///
/// Panics if `dst` does not hold `(dst.bit_offset + bit_count).div_ceil(8)` bytes.
pub(crate) fn fill_bits_preserving(dst: BitsMut<'_>, bit_count: u32, value: bool) {
    if bit_count == 0 {
        return;
    }
    let BitsMut { bytes, bit_offset } = dst;
    assert!((bit_offset + bit_count as usize).div_ceil(8) <= bytes.len());

    let mut bit = bit_offset;
    let mut remaining = bit_count as usize;
    let sub = bit & 7;
    if sub != 0 {
        let take = (8 - sub).min(remaining);
        let mask = ((1_u8 << take) - 1) << sub;
        if value {
            bytes[bit >> 3] |= mask;
        } else {
            bytes[bit >> 3] &= !mask;
        }
        bit += take;
        remaining -= take;
        if remaining == 0 {
            return;
        }
    }

    debug_assert_eq!(bit & 7, 0);
    let byte = bit >> 3;
    let full_bytes = remaining >> 3;
    let fill_byte = if value { 0xFF } else { 0x00 };
    bytes[byte..byte + full_bytes].fill(fill_byte);

    let tail = remaining & 7;
    if tail != 0 {
        let mask = (1_u8 << tail) - 1;
        if value {
            bytes[byte + full_bytes] |= mask;
        } else {
            bytes[byte + full_bytes] &= !mask;
        }
    }
}

/// Summary of a row-selection bitmap slice: how many rows are selected and how many
/// maximal contiguous runs of selected (`1`) rows they form.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SelectionStats {
    /// Number of set (`1`) bits in the range.
    pub(crate) selected_count: u32,
    /// Number of maximal contiguous runs of set (`1`) bits in the range.
    pub(crate) run_count: u32,
}

/// Packs `0..=7` whole bytes plus an optional `1..=7`-bit partial byte into the low bits
/// of a `u64`, returning `(word, bit_width)` with `bit_width <= 63`.
#[inline]
fn pack_tail_word(remainder: &[u8], partial: Option<(u8, usize)>) -> (u64, u32) {
    debug_assert!(remainder.len() <= 7);
    let mut word = 0_u64;
    for (index, &byte) in remainder.iter().enumerate() {
        word |= u64::from(byte) << (index * 8);
    }
    let mut width = remainder.len() * 8;
    if let Some((byte, bits)) = partial {
        debug_assert!((1..=7).contains(&bits));
        let mask = (1_u8 << bits) - 1;
        word |= u64::from(byte & mask) << width;
        width += bits;
    }
    // `remainder.len() <= 7` and `bits <= 7`, so `width <= 63`.
    (word, u32::try_from(width).unwrap_or(0))
}

/// Returns whether at least one bit in `bitmap[bit_offset .. bit_offset + bit_count]` is
/// set (`1`), exiting on the first non-zero 64-bit word.
///
/// Returns `false` when `bit_count == 0`.
///
/// # Panics
///
/// Panics if `bitmap` does not hold `(bit_offset + bit_count).div_ceil(8)` bytes.
#[must_use]
pub(crate) fn any_bit_set(bitmap: &[u8], bit_offset: u32, bit_count: u32) -> bool {
    if bit_count == 0 {
        return false;
    }
    assert!((u64::from(bit_offset) + u64::from(bit_count)).div_ceil(8) <= bitmap.len() as u64);

    let start = bit_offset as usize;
    let count = bit_count as usize;
    let start_byte = start >> 3;
    let start_sub = start & 7;

    let (byte_pos, remaining) = if start_sub != 0 {
        let take = (8 - start_sub).min(count);
        let mask = (1_u8 << take) - 1;
        if ((bitmap[start_byte] >> start_sub) & mask) != 0 {
            return true;
        }
        if take == count {
            return false;
        }
        (start_byte + 1, count - take)
    } else {
        (start_byte, count)
    };

    let full_bytes = remaining >> 3;
    let (chunks, remainder) = bitmap[byte_pos..byte_pos + full_bytes].as_chunks::<8>();
    for chunk in chunks {
        if u64::from_le_bytes(*chunk) != 0 {
            return true;
        }
    }
    for &byte in remainder {
        if byte != 0 {
            return true;
        }
    }

    let end_bits = remaining & 7;
    if end_bits != 0 {
        let mask = (1_u8 << end_bits) - 1;
        if (bitmap[byte_pos + full_bytes] & mask) != 0 {
            return true;
        }
    }
    false
}

/// Counts selected (`1`) bits and maximal contiguous `1`-runs in
/// `bitmap[bit_offset .. bit_offset + bit_count]` in a single 64-bit word pass.
///
/// # Panics
///
/// Panics if `bitmap` does not hold `(bit_offset + bit_count).div_ceil(8)` bytes.
#[must_use]
pub(crate) fn selection_stats(bitmap: &[u8], bit_offset: u32, bit_count: u32) -> SelectionStats {
    if bit_count == 0 {
        return SelectionStats::default();
    }
    assert!((u64::from(bit_offset) + u64::from(bit_count)).div_ceil(8) <= bitmap.len() as u64);

    let start = bit_offset as usize;
    let count = bit_count as usize;
    let start_byte = start >> 3;
    let start_sub = start & 7;

    let mut selected_count = 0_u32;
    let mut run_count = 0_u32;
    let mut prev_msb = 0_u64;

    let (byte_pos, remaining) = if start_sub != 0 {
        let take = (8 - start_sub).min(count);
        let mask = (1_u8 << take) - 1;
        let word = u64::from((bitmap[start_byte] >> start_sub) & mask);
        selected_count += word.count_ones();
        run_count += (word & !(word << 1)).count_ones();
        if take == count {
            return SelectionStats {
                selected_count,
                run_count,
            };
        }
        prev_msb = (word >> (take - 1)) & 1;
        (start_byte + 1, count - take)
    } else {
        (start_byte, count)
    };

    let full_bytes = remaining >> 3;
    let (chunks, remainder) = bitmap[byte_pos..byte_pos + full_bytes].as_chunks::<8>();
    for chunk in chunks {
        let word = u64::from_le_bytes(*chunk);
        selected_count += word.count_ones();
        run_count += (word & !((word << 1) | prev_msb)).count_ones();
        prev_msb = word >> 63;
    }

    let end_bits = remaining & 7;
    let partial = if end_bits != 0 {
        Some((bitmap[byte_pos + full_bytes], end_bits))
    } else {
        None
    };
    let (tail, tail_bits) = pack_tail_word(remainder, partial);
    if tail_bits > 0 {
        selected_count += tail.count_ones();
        run_count += (tail & !((tail << 1) | prev_msb)).count_ones();
    }

    SelectionStats {
        selected_count,
        run_count,
    }
}

/// Returns `(is_set, run_len)` for the maximal contiguous run of `1`s or `0`s starting at
/// `bit_offset` within `bit_count` bits of `bitmap`.
///
/// Returns `(false, 0)` when `bit_count == 0`.
///
/// # Panics
///
/// Panics if `bitmap` does not hold `(bit_offset + bit_count).div_ceil(8)` bytes.
#[inline]
#[must_use]
pub(crate) fn next_bit_run(bitmap: &[u8], bit_offset: u32, bit_count: u32) -> (bool, u32) {
    if bit_count == 0 {
        return (false, 0);
    }
    assert!((u64::from(bit_offset) + u64::from(bit_count)).div_ceil(8) <= bitmap.len() as u64);

    let start = bit_offset as usize;
    let first_word = bits_at(bitmap, start);
    let is_set = (first_word & 1) != 0;
    let diff = if is_set { !first_word } else { first_word };
    let window = bit_count.min(BITS_AT_WINDOW as u32);
    let first_run = diff.trailing_zeros();
    if first_run < window || bit_count <= BITS_AT_WINDOW as u32 {
        return (is_set, first_run.min(bit_count));
    }
    next_bit_run_long(bitmap, start, bit_count, is_set)
}

/// Slow path of [`next_bit_run`] when the first [`BITS_AT_WINDOW`] (56) bits all match
/// `is_set` and more bits remain. Starts byte-aligned at `(start >> 3) + 7`.
#[cold]
#[inline(never)]
fn next_bit_run_long(bitmap: &[u8], start: usize, bit_count: u32, is_set: bool) -> (bool, u32) {
    let start_byte = start >> 3;
    let start_sub = start & 7;
    // The first `56 - start_sub` bits reach the exact byte boundary `start_byte + 7`,
    // and the caller already verified all 56 bits starting at `start` match `is_set`.
    let checked = BITS_AT_WINDOW - start_sub;
    let mut run_len = u32::try_from(checked).unwrap_or(0);
    let byte_pos = start_byte + 7;
    let remaining = (bit_count as usize) - checked;

    let full_bytes = remaining >> 3;
    let (chunks, remainder) = bitmap[byte_pos..byte_pos + full_bytes].as_chunks::<8>();
    for chunk in chunks {
        let word = u64::from_le_bytes(*chunk);
        let diff = if is_set { !word } else { word };
        if diff != 0 {
            return (is_set, run_len + diff.trailing_zeros());
        }
        run_len += 64;
    }

    let end_bits = remaining & 7;
    let partial = if end_bits != 0 {
        Some((bitmap[byte_pos + full_bytes], end_bits))
    } else {
        None
    };
    let (tail, tail_bits) = pack_tail_word(remainder, partial);
    if tail_bits > 0 {
        let diff = if is_set { !tail } else { tail };
        run_len += diff.trailing_zeros().min(tail_bits);
    }

    (is_set, run_len)
}

/// Compacts the bits of `src[src.bit_offset .. src.bit_offset + bit_count]` at positions
/// set in `mask[mask.bit_offset .. mask.bit_offset + bit_count]` into `dst`.
///
/// Returns `(written_count, ones_count)` where `written_count` is the number of selected
/// bits written and `ones_count` is the number of `1` bits among them. When at least one
/// bit is written, preserves bits strictly below `dst.bit_offset` in the first touched
/// byte and clears unused high bits in the last partial byte ([`BitCursor`]).
///
/// # Panics
///
/// Panics if `src` or `mask` does not hold `bit_count` bits from its offset, or if `dst`
/// does not hold `selected_count` bits from `dst.bit_offset`.
pub(crate) fn compact_bits(
    src: Bits<'_>,
    mask: Bits<'_>,
    dst: BitsMut<'_>,
    bit_count: u32,
) -> (u32, u32) {
    if bit_count == 0 {
        return (0, 0);
    }
    let count = bit_count as usize;
    assert!((src.bit_offset + count).div_ceil(8) <= src.bytes.len());
    assert!((mask.bit_offset + count).div_ceil(8) <= mask.bytes.len());

    let BitsMut {
        bytes: dst_bytes,
        bit_offset: dst_offset,
    } = dst;
    let src_start = src.bit_offset;
    let mask_start = mask.bit_offset;
    let mut cursor = BitCursor::new(dst_bytes, dst_offset);
    let mut written = 0_u32;
    let mut ones_written = 0_u32;

    // Fast path when both `src` and `mask` are byte-aligned: stream 64 bits per word.
    let mut pos = if src_start.is_multiple_of(8) && mask_start.is_multiple_of(8) {
        let full_words = count >> 6;
        let full_bytes = full_words * 8;
        let src_byte = src_start >> 3;
        let mask_byte = mask_start >> 3;
        let (src_chunks, _) = src.bytes[src_byte..src_byte + full_bytes].as_chunks::<8>();
        let (mask_chunks, _) = mask.bytes[mask_byte..mask_byte + full_bytes].as_chunks::<8>();
        for (src_chunk, mask_chunk) in src_chunks.iter().zip(mask_chunks.iter()) {
            let mask_word = u64::from_le_bytes(*mask_chunk);
            if mask_word == 0 {
                continue;
            }
            let src_word = u64::from_le_bytes(*src_chunk);
            if mask_word == u64::MAX {
                cursor.push_word(dst_bytes, src_word, 64);
                written += 64;
                ones_written += src_word.count_ones();
            } else {
                let compacted = compress_bits(src_word, mask_word);
                let selected = mask_word.count_ones();
                cursor.push_word(dst_bytes, compacted, selected);
                written += selected;
                ones_written += compacted.count_ones();
            }
        }
        full_words * 64
    } else {
        0_usize
    };

    // General path (any alignment, plus the `< 64`-bit tail of the aligned path):
    // `BITS_AT_WINDOW` (56) bits at a time via `bits_at`.
    // Bounded: every pass advances `pos` by at least 1 (up to `BITS_AT_WINDOW`).
    while pos < count {
        let window = (count - pos).min(BITS_AT_WINDOW);
        let window_u32 = u32::try_from(window).unwrap_or(0);
        let window_mask = (1_u64 << window) - 1;
        let mask_word = bits_at(mask.bytes, mask_start + pos) & window_mask;
        if mask_word != 0 {
            if mask_word == window_mask {
                let src_word = bits_at(src.bytes, src_start + pos) & window_mask;
                cursor.push_word(dst_bytes, src_word, window_u32);
                written += window_u32;
                ones_written += src_word.count_ones();
            } else {
                let src_word = bits_at(src.bytes, src_start + pos);
                let compacted = compress_bits(src_word, mask_word);
                let selected = mask_word.count_ones();
                cursor.push_word(dst_bytes, compacted, selected);
                written += selected;
                ones_written += compacted.count_ones();
            }
        }
        pos += window;
    }

    if written > 0 {
        cursor.finish(dst_bytes);
    }
    (written, ones_written)
}

/// Shared implementation for [`and_bits_in_place`] (`IS_OR = false`) and
/// [`or_bits_in_place`] (`IS_OR = true`).
fn combine_bits_in_place<const IS_OR: bool>(dst: BitsMut<'_>, rhs: Bits<'_>, bit_count: u32) {
    if bit_count == 0 {
        return;
    }
    let count = bit_count as usize;
    let BitsMut {
        bytes: dst_bytes,
        bit_offset: mut dst_bit,
    } = dst;
    let mut rhs_bit = rhs.bit_offset;
    assert!((dst_bit + count).div_ceil(8) <= dst_bytes.len());
    assert!((rhs_bit + count).div_ceil(8) <= rhs.bytes.len());

    let mut remaining = count;

    // Align `dst` to a byte boundary, preserving bits outside the touched range.
    let dst_sub = dst_bit & 7;
    if dst_sub != 0 {
        let take = (8 - dst_sub).min(remaining);
        let range_mask = ((1_u8 << take) - 1) << dst_sub;
        let rhs_bits = (bits_at(rhs.bytes, rhs_bit) as u8) << dst_sub;
        if IS_OR {
            dst_bytes[dst_bit >> 3] |= rhs_bits & range_mask;
        } else {
            dst_bytes[dst_bit >> 3] &= rhs_bits | !range_mask;
        }
        dst_bit += take;
        rhs_bit += take;
        remaining -= take;
        if remaining == 0 {
            return;
        }
    }

    debug_assert_eq!(dst_bit & 7, 0);
    let dst_byte = dst_bit >> 3;
    let full_bytes = remaining >> 3;
    let (dst_chunks, dst_rem) = dst_bytes[dst_byte..dst_byte + full_bytes].as_chunks_mut::<8>();

    let rhs_sub = rhs_bit & 7;
    if rhs_sub == 0 {
        let rhs_byte = rhs_bit >> 3;
        let (rhs_chunks, rhs_rem) = rhs.bytes[rhs_byte..rhs_byte + full_bytes].as_chunks::<8>();
        for (dst_chunk, rhs_chunk) in dst_chunks.iter_mut().zip(rhs_chunks.iter()) {
            let lhs_word = u64::from_le_bytes(*dst_chunk);
            let rhs_word = u64::from_le_bytes(*rhs_chunk);
            let word = if IS_OR {
                lhs_word | rhs_word
            } else {
                lhs_word & rhs_word
            };
            *dst_chunk = word.to_le_bytes();
        }
        for (dst_b, &rhs_b) in dst_rem.iter_mut().zip(rhs_rem.iter()) {
            if IS_OR {
                *dst_b |= rhs_b;
            } else {
                *dst_b &= rhs_b;
            }
        }
        rhs_bit += full_bytes * 8;
    } else {
        let inv_shift = 64 - rhs_sub;
        for dst_chunk in dst_chunks {
            let rhs_byte = rhs_bit >> 3;
            // `rhs_sub > 0` and 64 bits remain, so `rhs_byte + 9 <= rhs.bytes.len()`.
            if let Some(&[b0, b1, b2, b3, b4, b5, b6, b7, b8]) =
                rhs.bytes[rhs_byte..].first_chunk::<9>()
            {
                let low = u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]);
                let high = u64::from(b8);
                let rhs_word = (low >> rhs_sub) | (high << inv_shift);
                let lhs_word = u64::from_le_bytes(*dst_chunk);
                let word = if IS_OR {
                    lhs_word | rhs_word
                } else {
                    lhs_word & rhs_word
                };
                *dst_chunk = word.to_le_bytes();
            }
            rhs_bit += 64;
        }
        for dst_b in dst_rem {
            let rhs_b = bits_at(rhs.bytes, rhs_bit) as u8;
            if IS_OR {
                *dst_b |= rhs_b;
            } else {
                *dst_b &= rhs_b;
            }
            rhs_bit += 8;
        }
    }

    let end_bits = remaining & 7;
    if end_bits != 0 {
        let range_mask = (1_u8 << end_bits) - 1;
        let rhs_bits = bits_at(rhs.bytes, rhs_bit) as u8;
        if IS_OR {
            dst_bytes[dst_byte + full_bytes] |= rhs_bits & range_mask;
        } else {
            dst_bytes[dst_byte + full_bytes] &= rhs_bits | !range_mask;
        }
    }
}

/// Bitwise-ANDs `rhs[rhs.bit_offset .. rhs.bit_offset + bit_count]` into
/// `dst[dst.bit_offset .. dst.bit_offset + bit_count]` word-at-a-time, without disturbing
/// any bits outside `[dst.bit_offset, dst.bit_offset + bit_count)`.
///
/// # Panics
///
/// Panics if `dst` or `rhs` does not hold `bit_count` bits from its offset.
pub(crate) fn and_bits_in_place(dst: BitsMut<'_>, rhs: Bits<'_>, bit_count: u32) {
    combine_bits_in_place::<false>(dst, rhs, bit_count);
}

/// Bitwise-ORs `rhs[rhs.bit_offset .. rhs.bit_offset + bit_count]` into
/// `dst[dst.bit_offset .. dst.bit_offset + bit_count]` word-at-a-time, without disturbing
/// any bits outside `[dst.bit_offset, dst.bit_offset + bit_count)`.
///
/// # Panics
///
/// Panics if `dst` or `rhs` does not hold `bit_count` bits from its offset.
pub(crate) fn or_bits_in_place(dst: BitsMut<'_>, rhs: Bits<'_>, bit_count: u32) {
    combine_bits_in_place::<true>(dst, rhs, bit_count);
}

/// Bitwise-inverts `dst[dst.bit_offset .. dst.bit_offset + bit_count]` word-at-a-time,
/// without disturbing any bits outside `[dst.bit_offset, dst.bit_offset + bit_count)`.
///
/// # Panics
///
/// Panics if `dst` does not hold `bit_count` bits from its offset.
pub(crate) fn not_bits_in_place(dst: BitsMut<'_>, bit_count: u32) {
    if bit_count == 0 {
        return;
    }
    let count = bit_count as usize;
    let BitsMut { bytes, bit_offset } = dst;
    assert!((bit_offset + count).div_ceil(8) <= bytes.len());

    let mut bit = bit_offset;
    let mut remaining = count;
    let sub = bit & 7;
    if sub != 0 {
        let take = (8 - sub).min(remaining);
        let mask = ((1_u8 << take) - 1) << sub;
        bytes[bit >> 3] ^= mask;
        bit += take;
        remaining -= take;
        if remaining == 0 {
            return;
        }
    }

    debug_assert_eq!(bit & 7, 0);
    let byte = bit >> 3;
    let full_bytes = remaining >> 3;
    let (chunks, remainder) = bytes[byte..byte + full_bytes].as_chunks_mut::<8>();
    for chunk in chunks {
        *chunk = (!u64::from_le_bytes(*chunk)).to_le_bytes();
    }
    for b in remainder {
        *b = !*b;
    }

    let end_bits = remaining & 7;
    if end_bits != 0 {
        let mask = (1_u8 << end_bits) - 1;
        bytes[byte + full_bytes] ^= mask;
    }
}

/// Clears up to `skip` set (`1`) bits starting from `dst.bit_offset` within
/// `[dst.bit_offset, dst.bit_offset + bit_count)`, preserving all bits outside that range.
///
/// # Panics
///
/// Panics if `dst` does not hold `bit_count` bits from its offset.
pub(crate) fn clear_first_n_ones(dst: BitsMut<'_>, bit_count: u32, skip: u32) {
    if bit_count == 0 || skip == 0 {
        return;
    }
    let count = bit_count as usize;
    let BitsMut { bytes, bit_offset } = dst;
    assert!((bit_offset + count).div_ceil(8) <= bytes.len());

    let mut to_clear = skip;
    let mut bit = bit_offset;
    let mut remaining = count;

    let sub = bit & 7;
    if sub != 0 {
        let take = (8 - sub).min(remaining);
        let range_mask = ((1_u8 << take) - 1) << sub;
        let masked = bytes[bit >> 3] & range_mask;
        let ones = masked.count_ones();
        if to_clear >= ones {
            bytes[bit >> 3] &= !range_mask;
            to_clear -= ones;
            if to_clear == 0 {
                return;
            }
        } else {
            let cut = select_bit(u64::from(masked), to_clear);
            debug_assert!(cut < 8);
            let clear_mask = range_mask & ((1_u8 << cut) - 1);
            bytes[bit >> 3] &= !clear_mask;
            return;
        }
        bit += take;
        remaining -= take;
        if remaining == 0 {
            return;
        }
    }

    debug_assert_eq!(bit & 7, 0);
    let byte = bit >> 3;
    let full_bytes = remaining >> 3;
    let (chunks, remainder) = bytes[byte..byte + full_bytes].as_chunks_mut::<8>();
    for chunk in chunks {
        let word = u64::from_le_bytes(*chunk);
        let ones = word.count_ones();
        if to_clear >= ones {
            *chunk = [0_u8; 8];
            to_clear -= ones;
            if to_clear == 0 {
                return;
            }
        } else {
            let cut = select_bit(word, to_clear);
            debug_assert!(cut < 64);
            *chunk = (word & (u64::MAX << cut)).to_le_bytes();
            return;
        }
    }
    for b in remainder {
        let val = *b;
        let ones = val.count_ones();
        if to_clear >= ones {
            *b = 0;
            to_clear -= ones;
            if to_clear == 0 {
                return;
            }
        } else {
            let cut = select_bit(u64::from(val), to_clear);
            debug_assert!(cut < 8);
            *b = val & (u8::MAX << cut);
            return;
        }
    }

    let end_bits = remaining & 7;
    if end_bits != 0 {
        let range_mask = (1_u8 << end_bits) - 1;
        let masked = bytes[byte + full_bytes] & range_mask;
        let ones = masked.count_ones();
        if to_clear >= ones {
            bytes[byte + full_bytes] &= !range_mask;
        } else {
            let cut = select_bit(u64::from(masked), to_clear);
            debug_assert!(cut < 8);
            let clear_mask = range_mask & ((1_u8 << cut) - 1);
            bytes[byte + full_bytes] &= !clear_mask;
        }
    }
}

/// Keeps up to `to_keep` set bits within `range_mask` of `byte`, returning `true` when
/// the quota is reached (so all subsequent bits in the range must be cleared).
#[inline]
fn keep_masked_byte_ones(byte: &mut u8, range_mask: u8, to_keep: &mut u32) -> bool {
    let masked = *byte & range_mask;
    let ones = masked.count_ones();
    if *to_keep < ones {
        let cut = select_bit(u64::from(masked), *to_keep);
        debug_assert!(cut < 8);
        *byte &= !(range_mask & (u8::MAX << cut));
        *to_keep = 0;
        return true;
    }
    *to_keep -= ones;
    *to_keep == 0
}

/// Scans byte-aligned `bytes` keeping at most `*to_keep` set bits, returning the bit
/// index (relative to `start_bit`) from which remaining bits must be cleared, if reached.
fn keep_aligned_ones(bytes: &mut [u8], start_bit: usize, to_keep: &mut u32) -> Option<usize> {
    let (chunks, remainder) = bytes.as_chunks_mut::<8>();
    let mut cursor_bit = start_bit;
    for chunk in chunks {
        let word = u64::from_le_bytes(*chunk);
        let ones = word.count_ones();
        if *to_keep < ones {
            let cut = select_bit(word, *to_keep);
            debug_assert!(cut < 64);
            *chunk = (word & ((1_u64 << cut) - 1)).to_le_bytes();
            *to_keep = 0;
            return Some(cursor_bit + 64);
        }
        *to_keep -= ones;
        cursor_bit += 64;
        if *to_keep == 0 {
            return Some(cursor_bit);
        }
    }
    for b in remainder {
        if keep_masked_byte_ones(b, u8::MAX, to_keep) {
            return Some(cursor_bit + 8);
        }
        cursor_bit += 8;
    }
    None
}

/// Keeps at most the first `limit` set (`1`) bits in `[dst.bit_offset, dst.bit_offset + bit_count)`
/// and clears all remaining bits in that range to `0`, preserving all bits outside
/// `[dst.bit_offset, dst.bit_offset + bit_count)`.
///
/// # Panics
///
/// Panics if `dst` does not hold `bit_count` bits from its offset.
pub(crate) fn keep_first_n_ones(dst: BitsMut<'_>, bit_count: u32, limit: u32) {
    if bit_count == 0 || limit >= bit_count {
        return;
    }
    let count = bit_count as usize;
    let BitsMut { bytes, bit_offset } = dst;
    let end_bit = bit_offset + count;
    assert!(end_bit.div_ceil(8) <= bytes.len());
    if limit == 0 {
        fill_bits_preserving(BitsMut { bytes, bit_offset }, bit_count, false);
        return;
    }

    let mut to_keep = limit;
    let mut bit = bit_offset;
    let mut remaining = count;

    let sub = bit & 7;
    if sub != 0 {
        let take = (8 - sub).min(remaining);
        let range_mask = ((1_u8 << take) - 1) << sub;
        let exhausted = keep_masked_byte_ones(&mut bytes[bit >> 3], range_mask, &mut to_keep);
        bit += take;
        remaining -= take;
        if exhausted || remaining == 0 {
            if remaining > 0 {
                fill_bits_preserving(
                    BitsMut {
                        bytes,
                        bit_offset: bit,
                    },
                    u32::try_from(remaining).unwrap_or(0),
                    false,
                );
            }
            return;
        }
    }

    debug_assert_eq!(bit & 7, 0);
    let byte = bit >> 3;
    let full_bytes = remaining >> 3;
    if let Some(clear_bit) =
        keep_aligned_ones(&mut bytes[byte..byte + full_bytes], bit, &mut to_keep)
    {
        let clear_len = end_bit - clear_bit;
        if clear_len > 0 {
            fill_bits_preserving(
                BitsMut {
                    bytes,
                    bit_offset: clear_bit,
                },
                u32::try_from(clear_len).unwrap_or(0),
                false,
            );
        }
        return;
    }

    let end_bits = remaining & 7;
    if end_bits != 0 {
        let range_mask = (1_u8 << end_bits) - 1;
        let _ = keep_masked_byte_ones(&mut bytes[byte + full_bytes], range_mask, &mut to_keep);
    }
}
