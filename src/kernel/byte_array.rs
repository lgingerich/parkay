//! Decoding, skipping, and UTF-8 validation for PLAIN `BYTE_ARRAY` values into Arrow
//! 32-bit offset and value byte buffers.
//!
//! Parquet stores PLAIN `BYTE_ARRAY` values back to back, each preceded by a 4-byte
//! little-endian byte length. Arrow stores the string bytes back to back alongside
//! `rows + 1` 32-bit little-endian signed offsets (repeating the previous offset for
//! null rows).

/// Fixed-block copy width for short strings (covers up to 32-byte strings with a single
/// branch-free 2x128-bit load/store pair instead of calling `memmove`).
const FIXED_COPY_LEN: usize = 32;

/// Packed 8-lane LUT for branchless offset spreading.
///
/// For each 8-bit validity byte `b`, nibble `lane` (`(packed >> (lane * 4)) & 0xF`) holds
/// the inclusive prefix popcount of bits `0..=lane` in `b` (a value in `0..=8`). Nibble 7
/// (`packed >> 28`) equals `b.count_ones()`.
const SPREAD_OFFSET_LUT: [u32; 256] = {
    let mut table = [0_u32; 256];
    let mut byte = 0_u32;
    while byte < 256 {
        let mut packed = 0_u32;
        let mut count = 0_u32;
        let mut lane = 0_u32;
        while lane < 8 {
            count += (byte >> lane) & 1;
            packed |= count << (lane * 4);
            lane += 1;
        }
        table[byte as usize] = packed;
        byte += 1;
    }
    table
};

/// The PLAIN `BYTE_ARRAY` input ended inside a 4-byte length prefix or before a value
/// held as many bytes as its length prefix declared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ByteArrayTruncated;

/// The validity bits of the rows of one batch, after their levels were decoded.
#[derive(Debug, Clone, Copy)]
pub struct ValidityWindow<'a> {
    /// Arrow LSB-first validity bitmap bytes (`1` = valid, `0` = null).
    pub bytes: &'a [u8],
    /// Starting bit index inside `bytes`.
    pub bit_offset: usize,
    /// Number of valid (`1`) bits in `bit_offset..bit_offset + row_count`.
    pub valid_count: u32,
}

/// Outcome of decoding PLAIN `BYTE_ARRAY` values into caller buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ByteArrayDecoded {
    /// Values written into `dst_offsets`.
    pub rows: u32,
    /// Bytes consumed from `src` (4-byte length prefixes plus string bytes).
    pub src_consumed: usize,
    /// String bytes written into `dst_values`.
    pub dst_written: usize,
    /// When decoding stopped early because the next value did not fit in `dst_values`,
    /// that value's byte length (`> dst_values.len() - dst_written`). `None` when every
    /// requested row was decoded.
    pub next_value_size: Option<u32>,
}

/// Parses one PLAIN `BYTE_ARRAY` value header at `pos` in `src`, returning
/// `(len_u32, data_start, data_end)`.
pub(super) fn next_plain_value(
    src: &[u8],
    pos: usize,
) -> Result<(u32, usize, usize), ByteArrayTruncated> {
    let Some(len_bytes) = src.get(pos..).and_then(<[u8]>::first_chunk::<4>) else {
        return Err(ByteArrayTruncated);
    };
    let len_u32 = u32::from_le_bytes(*len_bytes);
    let data_start = pos + 4;
    let Some(data_end) = data_start.checked_add(len_u32 as usize) else {
        return Err(ByteArrayTruncated);
    };
    if data_end > src.len() {
        return Err(ByteArrayTruncated);
    }
    Ok((len_u32, data_start, data_end))
}

/// Copies `len` bytes from `src[data_start..]` to `dst[dst_pos..]`, using a branch-free
/// 32-byte fixed block when `len <= FIXED_COPY_LEN` and both slices have 32 bytes of
/// slack.
pub(super) fn copy_plain_value(
    src: &[u8],
    data_start: usize,
    dst: &mut [u8],
    dst_pos: usize,
    len: usize,
) {
    if len <= FIXED_COPY_LEN
        && let (Some(src_block), Some(dst_block)) = (
            src.get(data_start..)
                .and_then(<[u8]>::first_chunk::<FIXED_COPY_LEN>),
            dst.get_mut(dst_pos..)
                .and_then(<[u8]>::first_chunk_mut::<FIXED_COPY_LEN>),
        )
    {
        *dst_block = *src_block;
        return;
    }
    dst[dst_pos..dst_pos + len].copy_from_slice(&src[data_start..data_start + len]);
}

/// Decodes up to `row_count` PLAIN `BYTE_ARRAY` values, stored back to back in `src`,
/// into `dst_values` and `dst_offsets` (`row_count * 4` bytes, writing each value's ending
/// 32-bit LE offset starting from `base_offset`).
///
/// These are the dense values of a batch. For a batch with nulls the caller passes the
/// tail of its offsets and then spreads them with [`spread_offsets_in_place`].
///
/// Stops before consuming the value that would overflow `dst_values` and reports its
/// length in [`ByteArrayDecoded::next_value_size`].
///
/// # Errors
///
/// Returns [`ByteArrayTruncated`] if `src` ends inside a length prefix or value body.
///
/// # Panics
///
/// Panics if `dst_offsets.len() != row_count as usize * 4` or if
/// `u64::from(base_offset) + dst_values.len() as u64 > i32::MAX as u64`.
pub fn decode_plain_byte_arrays(
    src: &[u8],
    dst_values: &mut [u8],
    dst_offsets: &mut [u8],
    base_offset: u32,
    row_count: u32,
) -> Result<ByteArrayDecoded, ByteArrayTruncated> {
    let offset_max = i32::MAX.cast_unsigned();
    assert_eq!(dst_offsets.len(), row_count as usize * 4);
    assert!(base_offset <= offset_max);
    assert!(dst_values.len() <= (offset_max - base_offset) as usize);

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
        let stride = 4 + len0;
        if (1..=FIXED_COPY_LEN).contains(&len0)
            && src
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
            cur_offset = base_offset + u32::try_from(dst_pos).unwrap_or(0);
        }
    }

    for (rel_idx, offset_slot) in offset_chunks[row_start..].iter_mut().enumerate() {
        let (len_u32, data_start, data_end) = next_plain_value(src, src_pos)?;
        let len = len_u32 as usize;
        if len > dst_values.len() - dst_pos {
            return Ok(ByteArrayDecoded {
                rows: u32::try_from(row_start + rel_idx).unwrap_or(row_count),
                src_consumed: src_pos,
                dst_written: dst_pos,
                next_value_size: Some(len_u32),
            });
        }
        copy_plain_value(src, data_start, dst_values, dst_pos, len);
        src_pos = data_end;
        dst_pos += len;
        cur_offset += len_u32;
        *offset_slot = cur_offset.to_le_bytes();
    }

    Ok(ByteArrayDecoded {
        rows: row_count,
        src_consumed: src_pos,
        dst_written: dst_pos,
        next_value_size: None,
    })
}

/// Reads an unaligned little-endian `u32` at `offset` within `slice`.
fn read_u32_le(slice: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        slice[offset],
        slice[offset + 1],
        slice[offset + 2],
        slice[offset + 3],
    ])
}

/// Verifies and decodes blocks of 8 constant-length (`len0 <= COPY_W`) PLAIN byte arrays
/// in parallel, returning the number of rows decoded (a multiple of 8). Stops cleanly on
/// the first length mismatch or when the remaining tail lacks `COPY_W` bytes of slack.
fn decode_const_len_blocks<const COPY_W: usize>(
    src: &[u8],
    dst_values: &mut [u8],
    offset_chunks: &mut [[u8; 4]],
    base_offset: u32,
    len0: usize,
) -> usize {
    debug_assert!(len0 > 0 && len0 <= COPY_W);
    let Ok(len0_u32) = u32::try_from(len0) else {
        return 0;
    };
    let stride = 4 + len0;
    let block_src = 8 * stride;
    let block_dst = 8 * len0;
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
        // Verify all 8 length prefixes in parallel (no serial dependency chain).
        let diff = (read_u32_le(s, 0) ^ len0_u32)
            | (read_u32_le(s, stride) ^ len0_u32)
            | (read_u32_le(s, 2 * stride) ^ len0_u32)
            | (read_u32_le(s, 3 * stride) ^ len0_u32)
            | (read_u32_le(s, 4 * stride) ^ len0_u32)
            | (read_u32_le(s, 5 * stride) ^ len0_u32)
            | (read_u32_le(s, 6 * stride) ^ len0_u32)
            | (read_u32_le(s, 7 * stride) ^ len0_u32);
        if diff != 0 {
            break;
        }

        let d = &mut dst_values[dst_pos..dst_pos + dst_need];
        d[..COPY_W].copy_from_slice(&s[4..4 + COPY_W]);
        d[len0..len0 + COPY_W].copy_from_slice(&s[stride + 4..stride + 4 + COPY_W]);
        d[2 * len0..2 * len0 + COPY_W].copy_from_slice(&s[2 * stride + 4..2 * stride + 4 + COPY_W]);
        d[3 * len0..3 * len0 + COPY_W].copy_from_slice(&s[3 * stride + 4..3 * stride + 4 + COPY_W]);
        d[4 * len0..4 * len0 + COPY_W].copy_from_slice(&s[4 * stride + 4..4 * stride + 4 + COPY_W]);
        d[5 * len0..5 * len0 + COPY_W].copy_from_slice(&s[5 * stride + 4..5 * stride + 4 + COPY_W]);
        d[6 * len0..6 * len0 + COPY_W].copy_from_slice(&s[6 * stride + 4..6 * stride + 4 + COPY_W]);
        d[7 * len0..7 * len0 + COPY_W].copy_from_slice(&s[7 * stride + 4..7 * stride + 4 + COPY_W]);

        let out_offsets = [
            (cur + len0_u32).to_le_bytes(),
            (cur + 2 * len0_u32).to_le_bytes(),
            (cur + 3 * len0_u32).to_le_bytes(),
            (cur + 4 * len0_u32).to_le_bytes(),
            (cur + 5 * len0_u32).to_le_bytes(),
            (cur + 6 * len0_u32).to_le_bytes(),
            (cur + 7 * len0_u32).to_le_bytes(),
            (cur + 8 * len0_u32).to_le_bytes(),
        ];
        offset_chunks[rows_done..rows_done + 8].copy_from_slice(&out_offsets);

        cur += 8 * len0_u32;
        src_pos += block_src;
        dst_pos += block_dst;
        rows_done += 8;
    }

    rows_done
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
/// `offsets` holds one entry per row of the batch, and `validity.valid_count` is the
/// batch's valid rows. `dense_count` of them were decoded, into
/// `offsets[(row_count - valid_count) * 4..]`. When that is all of them, every row is
/// covered. When the values buffer filled first, the rows covered are those before the
/// first valid row left undecoded, so a caller can stop there and resume at that row.
///
/// # Panics
///
/// Panics if `offsets.len()` is not a multiple of 4, if `validity` does not hold a bit for
/// every row, or if `dense_count > validity.valid_count` or `validity.valid_count` exceeds
/// the row count.
pub fn spread_offsets_in_place(
    offsets: &mut [u8],
    validity: ValidityWindow<'_>,
    dense_count: u32,
    base_offset: u32,
) -> u32 {
    assert!(offsets.len().is_multiple_of(4));
    let (slots, _) = offsets.as_chunks_mut::<4>();
    let row_count = slots.len();
    let valid_count = validity.valid_count as usize;
    let dense_count = dense_count as usize;
    assert!((validity.bit_offset + row_count).div_ceil(8) <= validity.bytes.len());
    assert!(valid_count <= row_count);
    assert!(dense_count <= valid_count);

    let dense_start = row_count - valid_count;
    let covered = if dense_count == valid_count {
        row_count
    } else {
        valid_row_index(validity.bytes, validity.bit_offset, row_count, dense_count)
    };
    if dense_count == 0 {
        slots[..covered].fill(base_offset.to_le_bytes());
    } else {
        if covered < row_count {
            // The dense offsets move to the tail of the rows they cover.
            slots.copy_within(
                dense_start..dense_start + dense_count,
                covered - dense_count,
            );
        }
        spread_offsets(
            &mut slots[..covered],
            validity.bytes,
            validity.bit_offset,
            dense_count,
            base_offset,
        );
    }
    u32::try_from(covered).unwrap_or(u32::MAX)
}

/// The row index of the valid bit numbered `valid_index` (from 0) among the `row_count`
/// bits of `validity` starting at `bit_offset`, or `row_count` if there are not that many.
fn valid_row_index(
    validity: &[u8],
    bit_offset: usize,
    row_count: usize,
    valid_index: usize,
) -> usize {
    let mut seen = 0_usize;
    for row in 0..row_count {
        let bit = bit_offset + row;
        if (validity[bit >> 3] >> (bit & 7)) & 1 != 0 {
            if seen == valid_index {
                return row;
            }
            seen += 1;
        }
    }
    row_count
}

/// Spreads the `valid_count` dense offsets at the tail of `slots` across all of `slots`.
///
/// Sweeping left-to-right never overwrites an unread dense offset because at row `dst`,
/// `dst - consumed_valid == nulls_seen <= total_nulls == row_count - valid_count`, so
/// `dst <= (row_count - valid_count) + consumed_valid == src`.
fn spread_offsets(
    slots: &mut [[u8; 4]],
    validity: &[u8],
    bit_offset: usize,
    valid_count: usize,
    base_offset: u32,
) {
    let row_count = slots.len();
    let mut src_idx = row_count - valid_count;
    let mut dst_idx = 0_usize;
    let mut cur = base_offset.to_le_bytes();

    // Align `validity` to a byte boundary with at most 7 scalar rows.
    let sub = bit_offset & 7;
    if sub != 0 {
        let prefix = (8 - sub).min(row_count);
        let byte = validity[bit_offset >> 3] >> sub;
        if spread_offsets_scalar(slots, &mut src_idx, &mut dst_idx, &mut cur, byte, prefix) {
            return;
        }
    }

    let remaining = row_count - dst_idx;
    let full_bytes = remaining >> 3;
    let tail_bits = remaining & 7;
    let byte_start = (bit_offset + dst_idx) >> 3;

    // 16-entry scratch window: `(packed >> shift) & 0xF` is guaranteed `< 16`, so every
    // lane lookup is branch-free and bounds-check-free while staging `slots[src_idx..+8]`
    // before writing `slots[dst_idx..+8]` (safe even when source and dest overlap).
    let mut window = [[0_u8; 4]; 16];
    for &byte in &validity[byte_start..byte_start + full_bytes] {
        if dst_idx == src_idx {
            return;
        }
        if src_idx + 8 <= row_count {
            window[0] = cur;
            window[1..9].copy_from_slice(&slots[src_idx..src_idx + 8]);
            let packed = SPREAD_OFFSET_LUT[usize::from(byte)];
            let out: [[u8; 4]; 8] = [
                window[(packed & 0xF) as usize],
                window[((packed >> 4) & 0xF) as usize],
                window[((packed >> 8) & 0xF) as usize],
                window[((packed >> 12) & 0xF) as usize],
                window[((packed >> 16) & 0xF) as usize],
                window[((packed >> 20) & 0xF) as usize],
                window[((packed >> 24) & 0xF) as usize],
                window[((packed >> 28) & 0xF) as usize],
            ];
            slots[dst_idx..dst_idx + 8].copy_from_slice(&out);
            src_idx += (packed >> 28) as usize;
            cur = out[7];
            dst_idx += 8;
        } else if spread_offsets_scalar(slots, &mut src_idx, &mut dst_idx, &mut cur, byte, 8) {
            return;
        }
    }

    if tail_bits != 0 {
        let byte = validity[byte_start + full_bytes];
        if spread_offsets_scalar(slots, &mut src_idx, &mut dst_idx, &mut cur, byte, tail_bits) {
            return;
        }
    }

    debug_assert_eq!(src_idx, row_count);
    debug_assert_eq!(dst_idx, row_count);
}

/// Fills every 4-byte entry of `dst_offsets` with `offset` in little-endian byte order.
///
/// # Panics
///
/// Panics if `dst_offsets.len()` is not a multiple of 4.
pub fn fill_offsets(dst_offsets: &mut [u8], offset: u32) {
    assert!(dst_offsets.len().is_multiple_of(4));
    let (chunks, _) = dst_offsets.as_chunks_mut::<4>();
    chunks.fill(offset.to_le_bytes());
}

/// Skips `count` PLAIN `BYTE_ARRAY` values in `src` without copying their bytes,
/// returning the total byte length skipped.
///
/// # Errors
///
/// Returns [`ByteArrayTruncated`] if `src` ends inside a length prefix or value body.
pub fn skip_plain_byte_arrays(src: &[u8], count: u32) -> Result<usize, ByteArrayTruncated> {
    let mut pos = 0_usize;
    for _ in 0..count {
        (_, _, pos) = next_plain_value(src, pos)?;
    }
    Ok(pos)
}

/// Validates that every string in `values` delimited by `offsets` (each a 32-bit LE
/// ending offset starting from `base_offset`) is valid UTF-8.
///
/// Fast-paths pure-ASCII buffers in one pass (no byte can be invalid UTF-8 or a
/// continuation byte, so per-string boundaries need not be visited). For non-ASCII
/// buffers, validates the contiguous bytes with `simdutf8` and checks that no string
/// boundary lands on a UTF-8 continuation byte (`0x80..=0xBF`). Together those two
/// conditions are necessary and sufficient for every individual string to be valid UTF-8.
///
/// # Panics
///
/// Panics if `offsets.len()` is not a multiple of 4.
#[must_use]
pub fn validate_utf8_byte_arrays(values: &[u8], offsets: &[u8], base_offset: u32) -> bool {
    assert!(offsets.len().is_multiple_of(4));
    if values.is_empty() || values.is_ascii() {
        return true;
    }
    if simdutf8::basic::from_utf8(values).is_err() {
        return false;
    }
    let (offset_chunks, _) = offsets.as_chunks::<4>();
    let mut bad = 0_u8;
    for &raw in offset_chunks {
        let pos = u32::from_le_bytes(raw).wrapping_sub(base_offset) as usize;
        if let Some(&b) = values.get(pos) {
            bad |= u8::from((b & 0xC0) == 0x80);
        }
    }
    bad == 0
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::kernel::bitmap::count_ones_bits;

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
    fn decode_and_skip_required_byte_arrays() {
        let items: &[&[u8]] = &[b"", b"a", b"hello", b"rust \xF0\x9F\xA6\x80", b""];
        let encoded = encode_plain(items);
        let total_bytes: usize = items.iter().map(|s| s.len()).sum();

        let mut dst_values = vec![0xCC_u8; total_bytes];
        let mut dst_offsets = vec![0_u8; items.len() * 4];
        let decoded = decode_plain_byte_arrays(
            &encoded,
            &mut dst_values,
            &mut dst_offsets,
            10,
            u32::try_from(items.len()).unwrap(),
        )
        .unwrap();
        assert_eq!(
            decoded,
            ByteArrayDecoded {
                rows: 5,
                src_consumed: encoded.len(),
                dst_written: total_bytes,
                next_value_size: None,
            }
        );
        assert_decoded_strings(&dst_values, &dst_offsets, 10, items);
        assert!(validate_utf8_byte_arrays(&dst_values, &dst_offsets, 10));

        // Skip matches exact byte positions for every prefix length.
        let mut expected_pos = 0_usize;
        for (count, item) in items.iter().enumerate() {
            assert_eq!(
                skip_plain_byte_arrays(&encoded, u32::try_from(count).unwrap()),
                Ok(expected_pos)
            );
            expected_pos += 4 + item.len();
        }
        assert_eq!(
            skip_plain_byte_arrays(&encoded, u32::try_from(items.len()).unwrap()),
            Ok(encoded.len())
        );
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
                    &mut dst_values,
                    &mut dst_offsets,
                    12,
                    u32::try_from(slices.len()).unwrap(),
                )
                .unwrap();
                assert_eq!(
                    (
                        decoded.rows as usize,
                        decoded.dst_written,
                        decoded.src_consumed
                    ),
                    (slices.len(), total, encoded.len())
                );
                assert_decoded_strings(&dst_values, &dst_offsets, 12, &slices);
            }
        }
    }

    #[test]
    fn valid_row_index_locates_exact_positions() {
        // Bits: 0, 1, 0, 0, 1, 1, 0, 1 -> valid rows at 1, 4, 5, 7
        let validity = [0b1011_0010_u8];
        assert_eq!(valid_row_index(&validity, 0, 8, 0), 1);
        assert_eq!(valid_row_index(&validity, 0, 8, 1), 4);
        assert_eq!(valid_row_index(&validity, 0, 8, 2), 5);
        assert_eq!(valid_row_index(&validity, 0, 8, 3), 7);
        assert_eq!(valid_row_index(&validity, 0, 8, 4), 8);
        // With bit_offset = 2: bits 0, 0, 1, 1, 0, 1 -> valid rows at 2, 3, 5
        assert_eq!(valid_row_index(&validity, 2, 6, 0), 2);
        assert_eq!(valid_row_index(&validity, 2, 6, 1), 3);
        assert_eq!(valid_row_index(&validity, 2, 6, 2), 5);
    }

    #[test]
    fn stops_cleanly_when_values_buffer_fills() {
        let items: &[&[u8]] = &[b"ab", b"cde", b"fghi", b"j"];
        let encoded = encode_plain(items);

        // Buffer holds 5 bytes: fits "ab" (2) + "cde" (3), stops before "fghi" (4).
        let mut dst_values = vec![0xAA_u8; 5];
        let mut dst_offsets = vec![0xEE_u8; 4 * 4];
        let first =
            decode_plain_byte_arrays(&encoded, &mut dst_values, &mut dst_offsets, 0, 4).unwrap();
        assert_eq!(
            first,
            ByteArrayDecoded {
                rows: 2,
                src_consumed: (4 + 2) + (4 + 3),
                dst_written: 5,
                next_value_size: Some(4),
            }
        );
        assert_decoded_strings(&dst_values, &dst_offsets[..8], 0, &items[..2]);

        // Buffer of 3 bytes cannot fit "fghi" (4 bytes): stops at 0 rows.
        let mut tiny = [0_u8; 3];
        let mut offsets = [0_u8; 8];
        let blocked = decode_plain_byte_arrays(
            &encoded[first.src_consumed..],
            &mut tiny,
            &mut offsets,
            5,
            2,
        )
        .unwrap();
        assert_eq!(
            blocked,
            ByteArrayDecoded {
                rows: 0,
                src_consumed: 0,
                dst_written: 0,
                next_value_size: Some(4),
            }
        );
    }

    #[test]
    fn truncated_and_negative_length_inputs_error() {
        let mut dst = [0_u8; 16];
        let mut offsets = [0_u8; 4];
        for bad in [
            // Truncated length prefix.
            &[1_u8, 0, 0][..],
            // Length exceeds remaining bytes.
            &[5, 0, 0, 0, b'a', b'b'],
            // Negative i32 length (u32::MAX) must error without overflowing.
            &[0xFF, 0xFF, 0xFF, 0xFF, 0, 0],
        ] {
            assert_eq!(
                decode_plain_byte_arrays(bad, &mut dst, &mut offsets, 0, 1),
                Err(ByteArrayTruncated)
            );
            assert_eq!(skip_plain_byte_arrays(bad, 1), Err(ByteArrayTruncated));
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
                &mut values,
                &mut offsets,
                base,
                u32::try_from(strings.len()).unwrap(),
            )
            .unwrap();
            validate_utf8_byte_arrays(&values, &offsets, base)
        };

        // "¢" ([0xC2, 0xA2]) and "€" ([0xE2, 0x82, 0xAC]) split across boundaries.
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

            // Values buffers with room to spare, with exactly enough room, and (often)
            // filling partway through the batch.
            for cap in [total_bytes + 64, total_bytes, cap_limit] {
                let mut dst_values = vec![0xDE_u8; cap];
                let mut dst_offsets = vec![0xAA_u8; rows * 4];
                let valid_count_u32 = u32::try_from(valid_count).unwrap();
                let decoded = decode_plain_byte_arrays(
                    &encoded,
                    &mut dst_values,
                    &mut dst_offsets[(rows - valid_count) * 4..],
                    base_offset,
                    valid_count_u32,
                )
                .unwrap();
                let covered = spread_offsets_in_place(
                    &mut dst_offsets,
                    ValidityWindow {
                        bytes: &validity,
                        bit_offset,
                        valid_count: valid_count_u32,
                    },
                    decoded.rows,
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
                prop_assert_eq!(dense_idx, decoded.rows as usize);
                prop_assert_eq!(expected_bytes, decoded.dst_written);
                if covered == rows {
                    prop_assert_eq!(decoded.next_value_size, None);
                    prop_assert_eq!(decoded.src_consumed, encoded.len());
                } else {
                    let next_len = dense_strings[dense_idx].len();
                    prop_assert_eq!(decoded.next_value_size, Some(u32::try_from(next_len).unwrap()));
                    prop_assert!(next_len > cap - decoded.dst_written);
                }
            }
        }
    }
}
