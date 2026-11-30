//! Dictionary gather and narrow-code kernels (`#![deny(unsafe_code)]`).
//!
//! Reader-owned dictionary storage is rounded up to a power-of-two entry count, so
//! indexing by `(index as usize) & (capacity - 1)` after block-level validation proves
//! every access in bounds to the compiler and drops per-element bounds checks in safe
//! Rust.

use super::byte_array::copy_plain_value;
use super::spread::{for_each_valid_run, spread_mapped};

/// Trailing zero padding appended to `BYTE_ARRAY` dictionary value buffers so 32-byte
/// fixed-block copies for short strings never read past the end of the buffer.
pub const DICT_VALUE_PAD: usize = 32;

/// Fixed slot size (in bytes) for short-string dictionary entries (Hypothesis 3).
pub const SHORT_DICT_SLOT_SIZE: usize = 32;

/// Maximum dictionary entry count that builds fixed 32-byte short-string slots (caps
/// slot storage at 2 MiB, where a dictionary would already be cache-miss bound).
pub const SHORT_DICT_MAX_ENTRIES: usize = 65_536;

/// Number of indices unpacked per stack block during fused RLE + gather loops.
pub const INDEX_BLOCK_LEN: usize = 512;

/// Gathers `indices.len()` fixed-width `W`-byte values from a power-of-two `dict` buffer
/// into `dst`.
///
/// Callers must have already validated every index `< dict_len <= dict.len() / W`.
///
/// # Panics
///
/// Panics if `dict` does not hold a power-of-two number of `W`-byte entries or if
/// `dst.len() != indices.len() * W`.
pub fn gather_fixed<const W: usize>(dict: &[u8], indices: &[u32], dst: &mut [u8]) {
    let (dict_vals, dict_rem) = dict.as_chunks::<W>();
    assert_eq!(dict_rem.len(), 0);
    assert!(dict_vals.len().is_power_of_two());
    assert_eq!(dst.len(), indices.len() * W);

    let mask = dict_vals.len() - 1;
    let (dst_vals, _) = dst.as_chunks_mut::<W>();
    let (idx_chunks, idx_tail) = indices.as_chunks::<8>();
    let (dst_chunks, dst_tail) = dst_vals.as_chunks_mut::<8>();

    for (idxs, out) in idx_chunks.iter().zip(dst_chunks.iter_mut()) {
        *out = std::array::from_fn(|lane| dict_vals[(idxs[lane] as usize) & mask]);
    }
    for (&idx, out) in idx_tail.iter().zip(dst_tail.iter_mut()) {
        *out = dict_vals[(idx as usize) & mask];
    }
}

/// Fills `dst` with copies of the single `W`-byte dictionary entry at `index`.
///
/// # Panics
///
/// Panics if `dict` does not hold a power-of-two number of `W`-byte entries or if
/// `dst.len()` is not a multiple of `W`.
pub fn fill_fixed<const W: usize>(dict: &[u8], index: u32, dst: &mut [u8]) {
    let (dict_vals, dict_rem) = dict.as_chunks::<W>();
    assert_eq!(dict_rem.len(), 0);
    assert!(dict_vals.len().is_power_of_two());
    let (dst_vals, dst_rem) = dst.as_chunks_mut::<W>();
    assert_eq!(dst_rem.len(), 0);

    let value = dict_vals[(index as usize) & (dict_vals.len() - 1)];
    dst_vals.fill(value);
}

/// The number of `width`-byte entries in `dict`, checked to be a power of two.
fn power_of_two_entry_count(dict: &[u8], width: usize) -> usize {
    assert_ne!(width, 0);
    assert!(dict.len().is_multiple_of(width));
    let entry_count = dict.len() / width;
    assert!(entry_count.is_power_of_two());
    entry_count
}

/// Copies the `width`-byte entries of `dict` at `indices`, masked by `mask`, into `dst`.
///
/// An entry of at most 32 bytes is copied as a fixed 32-byte block where both sides have
/// room, as short strings are: the bytes past the entry land on rows written next, and a
/// copy of a length known only at run time would otherwise be a `memcpy` call per row.
#[inline]
fn gather_entries(dict: &[u8], width: usize, mask: usize, indices: &[u32], dst: &mut [u8]) {
    debug_assert_eq!(dst.len(), indices.len() * width);
    for (row, &index) in indices.iter().enumerate() {
        let start = (index as usize & mask) * width;
        copy_plain_value(dict, start, dst, row * width, width);
    }
}

/// Gathers the `width`-byte entries of a power-of-two `dict` at validated `indices` into
/// `dst`: the counterpart of [`gather_fixed`] for a width known only at run time.
///
/// # Panics
///
/// Panics if `width` is `0`, if `dict` does not hold a power-of-two number of entries, or
/// if `dst.len() != indices.len() * width`.
pub fn gather_fixed_width(dict: &[u8], width: usize, indices: &[u32], dst: &mut [u8]) {
    let entry_count = power_of_two_entry_count(dict, width);
    assert_eq!(dst.len(), indices.len() * width);
    gather_entries(dict, width, entry_count - 1, indices, dst);
}

/// Fills `dst` with copies of the `width`-byte entry of a power-of-two `dict` at `index`:
/// the counterpart of [`fill_fixed`] for a width known only at run time.
///
/// The filled part is copied onto the rest, doubling each time, so a fill is a few large
/// copies however narrow the entry is.
///
/// # Panics
///
/// Panics if `width` is `0`, if `dict` does not hold a power-of-two number of entries, or
/// if `dst.len()` is not a multiple of `width`.
pub fn fill_fixed_width(dict: &[u8], width: usize, index: u32, dst: &mut [u8]) {
    let entry_count = power_of_two_entry_count(dict, width);
    assert!(dst.len().is_multiple_of(width));
    if dst.is_empty() {
        return;
    }
    let start = (index as usize & (entry_count - 1)) * width;
    dst[..width].copy_from_slice(&dict[start..start + width]);
    let mut filled = width;
    // Bounded: `filled` at least doubles every pass, up to `dst.len()`.
    while filled < dst.len() {
        let count = filled.min(dst.len() - filled);
        dst.copy_within(..count, filled);
        filled += count;
    }
}

/// Gathers the `width`-byte entries of a power-of-two `dict` at validated `indices` into
/// the rows of `dst` whose bit in `validity` (from `bit_offset`) is `1`, one gather per
/// run of valid rows. `dst` holds `dst.len() / width` rows, and `indices` one index per
/// valid row. Null rows' bytes are unspecified.
///
/// Unlike [`spread_values`](super::spread_values) after [`gather_fixed`], this needs no
/// staging buffer for the dense values, whose size a run-time width does not bound.
///
/// # Panics
///
/// Panics if `width` is `0`, if `dict` does not hold a power-of-two number of entries, if
/// `dst` is not a whole number of rows, or if `validity` is shorter than the rows.
pub fn spread_gather_fixed_width(
    dict: &[u8],
    width: usize,
    indices: &[u32],
    validity: &[u8],
    bit_offset: usize,
    dst: &mut [u8],
) {
    let mask = power_of_two_entry_count(dict, width) - 1;
    assert!(dst.len().is_multiple_of(width));
    let row_count = dst.len() / width;
    assert!((bit_offset + row_count).div_ceil(8) <= validity.len());
    let valid_count = for_each_valid_run(validity, bit_offset, row_count, |dense, row, count| {
        gather_entries(
            dict,
            width,
            mask,
            &indices[dense..dense + count],
            &mut dst[row * width..(row + count) * width],
        );
    });
    debug_assert_eq!(valid_count, indices.len());
}

/// The low `W` bytes (`1`, `2`, or `4`) of a validated dictionary index: its `W`-byte
/// little-endian unsigned code.
#[inline]
fn code_bytes<const W: usize>(index: u32) -> [u8; W] {
    const { assert!(W <= 4) };
    let bytes = index.to_le_bytes();
    std::array::from_fn(|lane| bytes[lane])
}

/// Writes validated `indices` (`< 256^W`) as `W`-byte little-endian unsigned codes into
/// `dst`.
///
/// # Panics
///
/// Panics if `dst.len() != indices.len() * W`.
pub fn write_codes<const W: usize>(indices: &[u32], dst: &mut [u8]) {
    assert_eq!(dst.len(), indices.len() * W);
    let (dst_chunks, _) = dst.as_chunks_mut::<W>();
    for (&index, out) in indices.iter().zip(dst_chunks.iter_mut()) {
        *out = code_bytes(index);
    }
}

/// Fused `W`-byte code write + spread into `row_count` rows of `dst` according to
/// `validity`.
///
/// # Panics
///
/// Panics if slice lengths do not match `row_count`, `indices.len()`, and `bit_offset`.
pub fn spread_codes<const W: usize>(
    indices: &[u32],
    validity: &[u8],
    bit_offset: usize,
    dst: &mut [u8],
    row_count: usize,
) {
    spread_mapped::<W, u32, _>(
        indices,
        validity,
        bit_offset,
        dst,
        row_count,
        code_bytes::<W>,
    );
}

/// Fills `dst` with `W`-byte little-endian unsigned codes equal to `value`.
///
/// # Panics
///
/// Panics if `dst.len()` is not a multiple of `W`.
pub fn fill_codes<const W: usize>(value: u32, dst: &mut [u8]) {
    let (dst_chunks, rem) = dst.as_chunks_mut::<W>();
    assert_eq!(rem.len(), 0);
    dst_chunks.fill(code_bytes(value));
}

/// Outcome of gathering `BYTE_ARRAY` values from a dictionary into caller buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ByteArrayGatherResult {
    /// Number of values successfully written into `dst_values` and `dst_offsets`.
    pub count: usize,
    /// Number of value bytes written into `dst_values`.
    pub dst_written: usize,
    /// If `dst_values` lacked room for the next string, its byte length; otherwise `None`.
    pub next_value_size: Option<u32>,
}

/// Gathers `BYTE_ARRAY` strings for validated `indices` from a power-of-two `dict_entries`
/// table (`[start, len]` pairs) and 32-byte-padded `dict_values` into `dst_values` and
/// `dst_offsets`.
///
/// Stops before the first value whose bytes do not fit in `dst_values`, reporting its
/// length in [`ByteArrayGatherResult::next_value_size`].
///
/// # Panics
///
/// Panics if `dict_entries.len()` is not a power of two or `dst_offsets.len() != indices.len() * 4`.
pub fn gather_byte_arrays(
    dict_values: &[u8],
    dict_entries: &[[u32; 2]],
    indices: &[u32],
    dst_values: &mut [u8],
    dst_offsets: &mut [u8],
    base_offset: u32,
) -> ByteArrayGatherResult {
    assert!(dict_entries.len().is_power_of_two());
    assert_eq!(dst_offsets.len(), indices.len() * 4);

    let mask = dict_entries.len() - 1;
    let (offset_chunks, _) = dst_offsets.as_chunks_mut::<4>();
    let mut dst_pos = 0_usize;
    let mut cur_offset = base_offset;

    for (i, (&idx, off_slot)) in indices.iter().zip(offset_chunks.iter_mut()).enumerate() {
        let [start_u32, len_u32] = dict_entries[(idx as usize) & mask];
        let len = len_u32 as usize;
        if len > dst_values.len() - dst_pos {
            return ByteArrayGatherResult {
                count: i,
                dst_written: dst_pos,
                next_value_size: Some(len_u32),
            };
        }
        copy_plain_value(dict_values, start_u32 as usize, dst_values, dst_pos, len);
        dst_pos += len;
        cur_offset += len_u32;
        *off_slot = cur_offset.to_le_bytes();
    }

    ByteArrayGatherResult {
        count: indices.len(),
        dst_written: dst_pos,
        next_value_size: None,
    }
}

/// Repeats the single `BYTE_ARRAY` dictionary entry at `index` up to `count` times into
/// `dst_values` and `dst_offsets`, stopping cleanly if `dst_values` fills up.
///
/// # Panics
///
/// Panics if `dict_entries.len()` is not a power of two or `dst_offsets.len() != count * 4`.
pub fn gather_byte_arrays_repeated(
    dict_values: &[u8],
    dict_entries: &[[u32; 2]],
    index: u32,
    count: usize,
    dst_values: &mut [u8],
    dst_offsets: &mut [u8],
    base_offset: u32,
) -> ByteArrayGatherResult {
    assert!(dict_entries.len().is_power_of_two());
    assert_eq!(dst_offsets.len(), count * 4);

    let [start_u32, len_u32] = dict_entries[(index as usize) & (dict_entries.len() - 1)];
    let (offset_chunks, _) = dst_offsets.as_chunks_mut::<4>();
    if len_u32 == 0 {
        offset_chunks.fill(base_offset.to_le_bytes());
        return ByteArrayGatherResult {
            count,
            dst_written: 0,
            next_value_size: None,
        };
    }

    let start = start_u32 as usize;
    let len = len_u32 as usize;
    let fit = (dst_values.len() / len).min(count);
    let mut dst_pos = 0_usize;
    let mut cur_offset = base_offset;

    for off_slot in &mut offset_chunks[..fit] {
        copy_plain_value(dict_values, start, dst_values, dst_pos, len);
        dst_pos += len;
        cur_offset += len_u32;
        *off_slot = cur_offset.to_le_bytes();
    }

    ByteArrayGatherResult {
        count: fit,
        dst_written: dst_pos,
        next_value_size: (fit < count).then_some(len_u32),
    }
}

/// Gathers `BYTE_ARRAY` strings for validated `indices` from power-of-two fixed 32-byte
/// slots (`short_slots`) and lengths (`short_lens`, each `<= 32`), eliminating the
/// `[start, len]` indirection and per-entry length branch of [`gather_byte_arrays`].
///
/// # Panics
///
/// Panics if `short_slots.len()` is not a power of two, `short_slots.len() != short_lens.len()`,
/// or `dst_offsets.len() != indices.len() * 4`.
pub fn gather_byte_arrays_short_slots(
    short_slots: &[[u8; SHORT_DICT_SLOT_SIZE]],
    short_lens: &[u8],
    indices: &[u32],
    dst_values: &mut [u8],
    dst_offsets: &mut [u8],
    base_offset: u32,
) -> ByteArrayGatherResult {
    assert!(short_slots.len().is_power_of_two());
    assert_eq!(short_slots.len(), short_lens.len());
    assert_eq!(dst_offsets.len(), indices.len() * 4);

    let mask = short_slots.len() - 1;
    let (offset_chunks, _) = dst_offsets.as_chunks_mut::<4>();
    let mut dst_pos = 0_usize;
    let mut cur_offset = base_offset;

    for (i, (&idx, off_slot)) in indices.iter().zip(offset_chunks.iter_mut()).enumerate() {
        let slot_idx = (idx as usize) & mask;
        let len_u8 = short_lens[slot_idx];
        let len = usize::from(len_u8);
        if let Some(dst_slot) = dst_values.get_mut(dst_pos..dst_pos + SHORT_DICT_SLOT_SIZE) {
            dst_slot.copy_from_slice(&short_slots[slot_idx]);
        } else {
            if len > dst_values.len() - dst_pos {
                return ByteArrayGatherResult {
                    count: i,
                    dst_written: dst_pos,
                    next_value_size: Some(u32::from(len_u8)),
                };
            }
            dst_values[dst_pos..dst_pos + len].copy_from_slice(&short_slots[slot_idx][..len]);
        }
        dst_pos += len;
        cur_offset += u32::from(len_u8);
        *off_slot = cur_offset.to_le_bytes();
    }

    ByteArrayGatherResult {
        count: indices.len(),
        dst_written: dst_pos,
        next_value_size: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::count_ones_bits;

    /// A power-of-two dictionary of `entry_count` distinct `width`-byte entries.
    fn dictionary(entry_count: usize, width: usize) -> Vec<u8> {
        (0..entry_count * width)
            .map(|i| u8::try_from(i.wrapping_mul(13).wrapping_add(i / width) & 0xFF).unwrap())
            .collect()
    }

    fn entry(dict: &[u8], width: usize, index: u32) -> &[u8] {
        &dict[index as usize * width..(index as usize + 1) * width]
    }

    fn verify_fixed_width_kernels(
        width: usize,
        indices: &[u32],
        validity: &[u8],
        bit_offset: usize,
    ) {
        let dict = dictionary(8, width);
        let gathered_expected: Vec<u8> = indices
            .iter()
            .flat_map(|&index| entry(&dict, width, index).to_vec())
            .collect();
        let mut gathered = vec![0_u8; indices.len() * width];
        gather_fixed_width(&dict, width, indices, &mut gathered);
        assert_eq!(gathered, gathered_expected, "gather, width {width}");

        for rows in [0, 1, 2, 3, 9, 100] {
            let mut filled = vec![0_u8; rows * width];
            fill_fixed_width(&dict, width, 5, &mut filled);
            assert_eq!(
                filled,
                entry(&dict, width, 5).repeat(rows),
                "fill, width {width}"
            );
        }

        let row_count = validity.len() * 8 - bit_offset;
        let valid_count = count_ones_bits(validity, bit_offset, row_count) as usize;
        let valid_indices: Vec<u32> = indices.iter().copied().cycle().take(valid_count).collect();
        let mut expected = vec![0xEE_u8; row_count * width];
        let mut dense = valid_indices.iter();
        for (row, out) in expected.chunks_exact_mut(width).enumerate() {
            let bit = bit_offset + row;
            if (validity[bit >> 3] >> (bit & 7)) & 1 != 0 {
                out.copy_from_slice(entry(&dict, width, *dense.next().unwrap()));
            }
        }
        let mut spread = vec![0xEE_u8; row_count * width];
        spread_gather_fixed_width(
            &dict,
            width,
            &valid_indices,
            validity,
            bit_offset,
            &mut spread,
        );
        // Null rows' bytes are unspecified, so only valid rows are compared.
        for (row, (got, want)) in spread
            .chunks_exact(width)
            .zip(expected.chunks_exact(width))
            .enumerate()
        {
            let bit = bit_offset + row;
            if (validity[bit >> 3] >> (bit & 7)) & 1 != 0 {
                assert_eq!(got, want, "spread gather, width {width}, row {row}");
            }
        }
    }

    #[test]
    fn fixed_width_kernels_match_a_gather_one_entry_at_a_time() {
        let indices = [0_u32, 7, 3, 3, 1, 6, 2, 5, 4, 0, 7];
        let all_masks: Vec<u8> = (0_u8..=255).collect();
        for width in [1, 2, 3, 12, 16, 20, 33] {
            for bit_offset in [0, 3, 7] {
                verify_fixed_width_kernels(width, &indices, &all_masks, bit_offset);
                verify_fixed_width_kernels(width, &indices, &[0xFF; 9], bit_offset);
                verify_fixed_width_kernels(width, &indices, &[0; 9], bit_offset);
            }
        }
    }

    proptest::proptest! {
        #[test]
        fn fixed_width_kernels_match_on_random_input(
            indices in proptest::collection::vec(0_u32..8, 1..100),
            validity in proptest::collection::vec(proptest::prelude::any::<u8>(), 1..40),
            width in 1_usize..40,
            bit_offset in 0_usize..8,
        ) {
            verify_fixed_width_kernels(width, &indices, &validity, bit_offset);
        }
    }

    #[test]
    fn write_and_fill_narrow_codes() {
        let indices = [0_u32, 1, 255, 42];
        let mut u8_out = [0_u8; 4];
        write_codes::<1>(&indices, &mut u8_out);
        assert_eq!(u8_out, [0, 1, 255, 42]);
        fill_codes::<1>(200, &mut u8_out);
        assert_eq!(u8_out, [200; 4]);

        let indices16 = [0_u32, 300, 65535];
        let mut u16_out = [0_u8; 6];
        write_codes::<2>(&indices16, &mut u16_out);
        assert_eq!(u16_out, [0, 0, 0x2C, 0x01, 0xFF, 0xFF]);
        fill_codes::<2>(300, &mut u16_out);
        assert_eq!(u16_out, [0x2C, 0x01, 0x2C, 0x01, 0x2C, 0x01]);

        // Two codes spread over rows 1 and 3 of four.
        let mut spread_out = [0xAA_u8; 8];
        spread_codes::<2>(&[300, 7], &[0b1010], 0, &mut spread_out, 4);
        assert_eq!(spread_out[2..4], [0x2C, 0x01]);
        assert_eq!(spread_out[6..8], [7, 0]);

        let mut u32_out = [0_u8; 8];
        write_codes::<4>(&[100_000, 7], &mut u32_out);
        assert_eq!(
            u32::from_le_bytes(u32_out[0..4].try_into().unwrap()),
            100_000
        );
        assert_eq!(u32::from_le_bytes(u32_out[4..8].try_into().unwrap()), 7);
    }

    #[test]
    fn byte_array_dict_gather_and_output_full() {
        let mut values = Vec::new();
        let mut entries = Vec::new();
        for s in ["", "alpha", "hello world!", "café"] {
            let start = u32::try_from(values.len()).unwrap();
            entries.push([start, u32::try_from(s.len()).unwrap()]);
            values.extend_from_slice(s.as_bytes());
        }
        values.resize(values.len() + DICT_VALUE_PAD, 0);

        let indices = [1_u32, 0, 3, 2];
        let mut dst_values = vec![0_u8; 64];
        let mut dst_offsets = vec![0_u8; indices.len() * 4];
        let res = gather_byte_arrays(
            &values,
            &entries,
            &indices,
            &mut dst_values,
            &mut dst_offsets,
            0,
        );
        assert_eq!(res.next_value_size, None);
        assert_eq!(res.count, 4);
        assert_eq!(
            &dst_values[..res.dst_written],
            "alphacaféhello world!".as_bytes()
        );

        // OutputFull midway through gather.
        let mut small_values = vec![0_u8; 10];
        let mut small_offsets = vec![0_u8; indices.len() * 4];
        let partial = gather_byte_arrays(
            &values,
            &entries,
            &indices,
            &mut small_values,
            &mut small_offsets,
            0,
        );
        // "alpha" (5) + "" (0) + "café" (5) = 10 bytes fit; "hello world!" (12) overflows.
        assert_eq!(partial.count, 3);
        assert_eq!(partial.dst_written, 10);
        assert_eq!(partial.next_value_size, Some(12));

        // Repeated gather hitting OutputFull.
        let mut rep_values = vec![0_u8; 12];
        let mut rep_offsets = vec![0_u8; 4 * 4];
        let rep = gather_byte_arrays_repeated(
            &values,
            &entries,
            1,
            4,
            &mut rep_values,
            &mut rep_offsets,
            0,
        );
        assert_eq!(rep.count, 2);
        assert_eq!(rep.dst_written, 10);
        assert_eq!(rep.next_value_size, Some(5));
        assert_eq!(&rep_values[..10], b"alphaalpha");
    }

    #[test]
    fn short_slot_gather_matches_general_including_output_full() {
        let mut slots = vec![[0_u8; SHORT_DICT_SLOT_SIZE]; 4];
        let mut lens = vec![0_u8; 4];
        for (i, s) in ["", "alpha", "hello world!", "café"].iter().enumerate() {
            let bytes = s.as_bytes();
            slots[i][..bytes.len()].copy_from_slice(bytes);
            lens[i] = u8::try_from(bytes.len()).unwrap();
        }
        let indices = [1_u32, 0, 3, 2];
        let mut dst_values = vec![0_u8; 64];
        let mut dst_offsets = vec![0_u8; indices.len() * 4];
        let res = gather_byte_arrays_short_slots(
            &slots,
            &lens,
            &indices,
            &mut dst_values,
            &mut dst_offsets,
            0,
        );
        assert_eq!(res.next_value_size, None);
        assert_eq!(res.count, 4);
        assert_eq!(
            &dst_values[..res.dst_written],
            "alphacaféhello world!".as_bytes()
        );

        let mut small_values = vec![0_u8; 10];
        let mut small_offsets = vec![0_u8; indices.len() * 4];
        let partial = gather_byte_arrays_short_slots(
            &slots,
            &lens,
            &indices,
            &mut small_values,
            &mut small_offsets,
            0,
        );
        assert_eq!(partial.count, 3);
        assert_eq!(partial.dst_written, 10);
        assert_eq!(partial.next_value_size, Some(12));
    }
}
