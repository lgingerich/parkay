//! Dictionary gather and narrow-code kernels (`#![deny(unsafe_code)]`).
//!
//! Reader-owned dictionary storage is rounded up to a power-of-two entry count, so
//! indexing by `(index as usize) & (capacity - 1)` after block-level validation proves
//! every access in bounds to the compiler and drops per-element bounds checks in safe
//! Rust.

use super::byte_array::{ByteArrayTruncated, copy_plain_value, next_plain_value};
use super::spread::spread_mapped;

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
        *out = [
            dict_vals[(idxs[0] as usize) & mask],
            dict_vals[(idxs[1] as usize) & mask],
            dict_vals[(idxs[2] as usize) & mask],
            dict_vals[(idxs[3] as usize) & mask],
            dict_vals[(idxs[4] as usize) & mask],
            dict_vals[(idxs[5] as usize) & mask],
            dict_vals[(idxs[6] as usize) & mask],
            dict_vals[(idxs[7] as usize) & mask],
        ];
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

/// Writes validated `indices` (`< 256`) as 1-byte unsigned codes into `dst`.
///
/// # Panics
///
/// Panics if `dst.len() != indices.len()`.
pub fn write_codes_u8(indices: &[u32], dst: &mut [u8]) {
    assert_eq!(dst.len(), indices.len());
    for (&idx, out) in indices.iter().zip(dst.iter_mut()) {
        *out = idx.to_le_bytes()[0];
    }
}

/// Writes validated `indices` (`< 65536`) as 2-byte little-endian unsigned codes into `dst`.
///
/// # Panics
///
/// Panics if `dst.len() != indices.len() * 2`.
pub fn write_codes_u16(indices: &[u32], dst: &mut [u8]) {
    assert_eq!(dst.len(), indices.len() * 2);
    let (dst_chunks, _) = dst.as_chunks_mut::<2>();
    for (&idx, out) in indices.iter().zip(dst_chunks.iter_mut()) {
        let b = idx.to_le_bytes();
        *out = [b[0], b[1]];
    }
}

/// Writes validated `indices` as 4-byte little-endian unsigned codes into `dst`.
///
/// # Panics
///
/// Panics if `dst.len() != indices.len() * 4`.
pub fn write_codes_u32(indices: &[u32], dst: &mut [u8]) {
    assert_eq!(dst.len(), indices.len() * 4);
    let (dst_chunks, _) = dst.as_chunks_mut::<4>();
    for (&idx, out) in indices.iter().zip(dst_chunks.iter_mut()) {
        *out = idx.to_le_bytes();
    }
}

/// Fused narrow `u8` code write + spread into `row_count` rows of `dst` according to
/// `validity`.
///
/// # Panics
///
/// Panics if slice lengths do not match `row_count`, `indices.len()`, and `bit_offset`.
pub fn spread_codes_u8(
    indices: &[u32],
    validity: &[u8],
    bit_offset: usize,
    dst: &mut [u8],
    row_count: usize,
) {
    spread_mapped::<1, u32, _>(indices, validity, bit_offset, dst, row_count, |idx| {
        [idx.to_le_bytes()[0]]
    });
}

/// Fused narrow `u16` code write + spread into `row_count` rows of `dst` according to
/// `validity`.
///
/// # Panics
///
/// Panics if slice lengths do not match `row_count`, `indices.len()`, and `bit_offset`.
pub fn spread_codes_u16(
    indices: &[u32],
    validity: &[u8],
    bit_offset: usize,
    dst: &mut [u8],
    row_count: usize,
) {
    spread_mapped::<2, u32, _>(indices, validity, bit_offset, dst, row_count, |idx| {
        let b = idx.to_le_bytes();
        [b[0], b[1]]
    });
}

/// Fused narrow `u32` code write + spread into `row_count` rows of `dst` according to
/// `validity`.
///
/// # Panics
///
/// Panics if slice lengths do not match `row_count`, `indices.len()`, and `bit_offset`.
pub fn spread_codes_u32(
    indices: &[u32],
    validity: &[u8],
    bit_offset: usize,
    dst: &mut [u8],
    row_count: usize,
) {
    spread_mapped::<4, u32, _>(
        indices,
        validity,
        bit_offset,
        dst,
        row_count,
        u32::to_le_bytes,
    );
}

/// Fills `dst` with 1-byte unsigned codes equal to `value`.
pub fn fill_codes_u8(value: u32, dst: &mut [u8]) {
    dst.fill(value.to_le_bytes()[0]);
}

/// Fills `dst` with 2-byte little-endian unsigned codes equal to `value`.
///
/// # Panics
///
/// Panics if `dst.len()` is not a multiple of 2.
pub fn fill_codes_u16(value: u32, dst: &mut [u8]) {
    let (dst_chunks, rem) = dst.as_chunks_mut::<2>();
    assert_eq!(rem.len(), 0);
    let b = value.to_le_bytes();
    dst_chunks.fill([b[0], b[1]]);
}

/// Fills `dst` with 4-byte little-endian unsigned codes equal to `value`.
///
/// # Panics
///
/// Panics if `dst.len()` is not a multiple of 4.
pub fn fill_codes_u32(value: u32, dst: &mut [u8]) {
    let (dst_chunks, rem) = dst.as_chunks_mut::<4>();
    assert_eq!(rem.len(), 0);
    dst_chunks.fill(value.to_le_bytes());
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

/// Repeats a single short-slot `BYTE_ARRAY` dictionary entry up to `count` times into
/// `dst_values` and `dst_offsets`, stopping cleanly if `dst_values` fills up.
///
/// # Panics
///
/// Panics if `short_slots.len()` is not a power of two, `short_slots.len() != short_lens.len()`,
/// or `dst_offsets.len() != count * 4`.
pub fn gather_byte_arrays_short_slots_repeated(
    short_slots: &[[u8; SHORT_DICT_SLOT_SIZE]],
    short_lens: &[u8],
    index: u32,
    count: usize,
    dst_values: &mut [u8],
    dst_offsets: &mut [u8],
    base_offset: u32,
) -> ByteArrayGatherResult {
    assert!(short_slots.len().is_power_of_two());
    assert_eq!(short_slots.len(), short_lens.len());
    assert_eq!(dst_offsets.len(), count * 4);

    let slot_idx = (index as usize) & (short_slots.len() - 1);
    let len_u8 = short_lens[slot_idx];
    let (offset_chunks, _) = dst_offsets.as_chunks_mut::<4>();
    if len_u8 == 0 {
        offset_chunks.fill(base_offset.to_le_bytes());
        return ByteArrayGatherResult {
            count,
            dst_written: 0,
            next_value_size: None,
        };
    }

    let slot = short_slots[slot_idx];
    let len_u32 = u32::from(len_u8);
    let len = usize::from(len_u8);
    let fit = (dst_values.len() / len).min(count);
    let mut dst_pos = 0_usize;
    let mut cur_offset = base_offset;

    for off_slot in &mut offset_chunks[..fit] {
        if let Some(dst_slot) = dst_values.get_mut(dst_pos..dst_pos + SHORT_DICT_SLOT_SIZE) {
            dst_slot.copy_from_slice(&slot);
        } else {
            dst_values[dst_pos..dst_pos + len].copy_from_slice(&slot[..len]);
        }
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

/// Returns the row index (`0..row_count`) of the `target_valid`-th (`0`-indexed) valid
/// (`1`) bit in `validity` starting at `bit_offset`.
///
/// Used when a nullable `BYTE_ARRAY` dictionary batch runs out of room in `dst_values`
/// after `target_valid` non-null strings so all preceding valid and null rows stay
/// written and the reader stops cleanly right at the overflowing valid row.
///
/// # Panics
///
/// Panics if `validity` does not hold `bit_offset + row_count` bits or has fewer than
/// `target_valid + 1` set bits in that window.
#[must_use]
pub fn find_nth_valid_row(
    validity: &[u8],
    bit_offset: usize,
    row_count: usize,
    target_valid: usize,
) -> usize {
    assert!((bit_offset + row_count).div_ceil(8) <= validity.len());
    let mut seen = 0_usize;
    for row in 0..row_count {
        let bit = bit_offset + row;
        if (validity[bit >> 3] >> (bit & 7)) & 1 != 0 {
            if seen == target_valid {
                return row;
            }
            seen += 1;
        }
    }
    unreachable!("target_valid < valid_count in caller");
}

/// Error returned when decoding a PLAIN `BYTE_ARRAY` dictionary page into reader storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ByteArrayDictError {
    /// The dictionary page bytes were truncated or had trailing unconsumed bytes.
    TruncatedOrTrailing {
        /// Bytes consumed or needed.
        expected: u64,
    },
    /// One or more dictionary entries contained invalid UTF-8 when validation was requested.
    InvalidUtf8,
}

/// Decodes `entry_count` PLAIN `BYTE_ARRAY` entries from `src` into reusable reader
/// storage (`values` with [`DICT_VALUE_PAD`] trailing zero bytes, and `entries` rounded
/// up to a power-of-two capacity with `[start, len]` pairs), returning the maximum entry
/// byte length seen.
///
/// When `validate_utf8` is `true`, validates every dictionary entry as UTF-8 once here so
/// materialized dictionary data pages pay zero per-row UTF-8 cost.
///
/// # Errors
///
/// Returns [`ByteArrayDictError::TruncatedOrTrailing`] if `src` is truncated or leaves
/// trailing bytes after `entry_count` values, or [`ByteArrayDictError::InvalidUtf8`] if
/// `validate_utf8` is enabled and any entry is not valid UTF-8.
pub fn decode_byte_array_dict(
    src: &[u8],
    entry_count: u32,
    validate_utf8: bool,
    values: &mut Vec<u8>,
    entries: &mut Vec<[u32; 2]>,
) -> Result<u32, ByteArrayDictError> {
    let count = entry_count as usize;
    let capacity = count.max(1).next_power_of_two();
    let max_value_bytes = src.len().saturating_sub(count * 4);

    values.clear();
    values.reserve(max_value_bytes + DICT_VALUE_PAD);
    entries.clear();
    entries.reserve(capacity);

    let mut src_pos = 0_usize;
    let mut dst_pos = 0_u32;
    let mut max_len = 0_u32;
    for _ in 0..count {
        let (len_u32, data_start, data_end) =
            next_plain_value(src, src_pos).map_err(|ByteArrayTruncated| {
                ByteArrayDictError::TruncatedOrTrailing {
                    expected: src.len() as u64 + 1,
                }
            })?;
        values.extend_from_slice(&src[data_start..data_end]);
        entries.push([dst_pos, len_u32]);
        max_len = max_len.max(len_u32);
        dst_pos += len_u32;
        src_pos = data_end;
    }

    if src_pos != src.len() {
        return Err(ByteArrayDictError::TruncatedOrTrailing {
            expected: src_pos as u64,
        });
    }

    if validate_utf8 && !validate_dict_utf8(values, entries) {
        return Err(ByteArrayDictError::InvalidUtf8);
    }

    // Pad `values` so 32-byte fixed-block copies for short strings always stay in bounds,
    // and pad `entries` to power-of-two capacity so `& (capacity - 1)` is always valid.
    values.resize(values.len() + DICT_VALUE_PAD, 0);
    entries.resize(capacity, [0, 0]);
    Ok(max_len)
}

/// Validates that every string in `values` indexed by `[start, len]` pairs in `entries`
/// is valid UTF-8, reusing the ASCII fast path and `simdutf8`.
fn validate_dict_utf8(values: &[u8], entries: &[[u32; 2]]) -> bool {
    if values.is_empty() || values.is_ascii() {
        return true;
    }
    if simdutf8::basic::from_utf8(values).is_err() {
        return false;
    }
    // Concatenate-valid UTF-8 is valid per entry iff no entry begins on a continuation
    // byte (`0x80..=0xBF`).
    let mut bad = 0_u8;
    for &[start, len] in entries {
        if len > 0 {
            bad |= u8::from((values[start as usize] & 0xC0) == 0x80);
        }
    }
    bad == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gather_and_fill_fixed_round_trip() {
        let dict_u32: Vec<u8> = [10_u32, 20, 30, 40]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let indices = [3, 0, 2, 1, 1, 3, 2, 0, 2];
        let mut dst = vec![0_u8; indices.len() * 4];
        gather_fixed::<4>(&dict_u32, &indices, &mut dst);
        let got: Vec<u32> = dst
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect();
        assert_eq!(got, vec![40, 10, 30, 20, 20, 40, 30, 10, 30]);

        let mut filled = vec![0_u8; 20];
        fill_fixed::<4>(&dict_u32, 2, &mut filled);
        assert_eq!(
            filled,
            [30_u32; 5]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn write_and_fill_narrow_codes() {
        let indices = [0_u32, 1, 255, 42];
        let mut u8_out = [0_u8; 4];
        write_codes_u8(&indices, &mut u8_out);
        assert_eq!(u8_out, [0, 1, 255, 42]);

        let indices16 = [0_u32, 300, 65535];
        let mut u16_out = [0_u8; 6];
        write_codes_u16(&indices16, &mut u16_out);
        assert_eq!(u16_out, [0, 0, 0x2C, 0x01, 0xFF, 0xFF]);

        let mut u32_out = [0_u8; 8];
        write_codes_u32(&[100_000, 7], &mut u32_out);
        assert_eq!(
            u32::from_le_bytes(u32_out[0..4].try_into().unwrap()),
            100_000
        );
        assert_eq!(u32::from_le_bytes(u32_out[4..8].try_into().unwrap()), 7);
    }

    #[test]
    fn byte_array_dict_decode_gather_and_output_full() {
        let mut raw = Vec::new();
        for s in ["", "alpha", "hello world!", "café"] {
            raw.extend_from_slice(&u32::try_from(s.len()).unwrap().to_le_bytes());
            raw.extend_from_slice(s.as_bytes());
        }
        let mut values = Vec::new();
        let mut entries = Vec::new();
        let max_len = decode_byte_array_dict(&raw, 4, true, &mut values, &mut entries).unwrap();
        assert_eq!(entries.len(), 4);
        assert_eq!(max_len, 12);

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

        let mut rep_values = vec![0_u8; 12];
        let mut rep_offsets = vec![0_u8; 4 * 4];
        let rep = gather_byte_arrays_short_slots_repeated(
            &slots,
            &lens,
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
    fn byte_array_dict_rejects_split_utf8_across_entries() {
        // Two-byte UTF-8 "é" (0xC3 0xA9) split across two dictionary entries.
        let mut raw = Vec::new();
        raw.extend_from_slice(&1_u32.to_le_bytes());
        raw.push(0xC3);
        raw.extend_from_slice(&1_u32.to_le_bytes());
        raw.push(0xA9);
        let mut values = Vec::new();
        let mut entries = Vec::new();
        assert_eq!(
            decode_byte_array_dict(&raw, 2, true, &mut values, &mut entries),
            Err(ByteArrayDictError::InvalidUtf8)
        );
        // Raw binary (validate_utf8 = false) succeeds.
        decode_byte_array_dict(&raw, 2, false, &mut values, &mut entries).unwrap();
    }

    #[test]
    fn find_nth_valid_row_locates_exact_positions() {
        // Bits: 0, 1, 0, 0, 1, 1, 0, 1 -> valid rows at 1, 4, 5, 7
        let validity = [0b1011_0010_u8];
        assert_eq!(find_nth_valid_row(&validity, 0, 8, 0), 1);
        assert_eq!(find_nth_valid_row(&validity, 0, 8, 1), 4);
        assert_eq!(find_nth_valid_row(&validity, 0, 8, 2), 5);
        assert_eq!(find_nth_valid_row(&validity, 0, 8, 3), 7);
        // With bit_offset = 2: bits 0, 0, 1, 1, 0, 1 -> valid rows at 2, 3, 5
        assert_eq!(find_nth_valid_row(&validity, 2, 6, 0), 2);
        assert_eq!(find_nth_valid_row(&validity, 2, 6, 1), 3);
        assert_eq!(find_nth_valid_row(&validity, 2, 6, 2), 5);
    }
}
