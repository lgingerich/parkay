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

/// Validity bitmap window for one nullable byte-array decode call.
#[derive(Debug, Clone, Copy)]
pub struct ValidityWindow<'a> {
    /// Arrow LSB-first validity bitmap bytes (`1` = valid, `0` = null).
    pub bytes: &'a [u8],
    /// Starting bit index inside `bytes`.
    pub bit_offset: usize,
    /// Number of valid (`1`) bits in `bit_offset..bit_offset + row_count`.
    pub valid_count: u32,
}

/// Outcome of decoding PLAIN `BYTE_ARRAY` rows into caller buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ByteArrayDecoded {
    /// Total rows written into `dst_offsets` (valid plus null).
    pub rows: u32,
    /// Number of non-null values consumed from `src`.
    pub valid: u32,
    /// Bytes consumed from `src` (4-byte length prefixes plus string bytes).
    pub src_consumed: usize,
    /// String bytes written into `dst_values`.
    pub dst_written: usize,
    /// When decoding stopped early because the next value did not fit in `dst_values`,
    /// that value's byte length (`> dst_values.len() - dst_written`). `None` when every
    /// requested row was decoded.
    pub next_value_size: Option<u32>,
}

/// Asserts caller-supplied output buffer and 32-bit offset bounds shared by required and
/// nullable byte-array decode kernels.
fn assert_decode_bounds(dst_values: &[u8], dst_offsets: &[u8], base_offset: u32, row_count: u32) {
    let max_offset = i32::MAX.cast_unsigned();
    assert_eq!(dst_offsets.len(), row_count as usize * 4);
    assert!(base_offset <= max_offset);
    assert!(dst_values.len() <= (max_offset - base_offset) as usize);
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

/// Decodes up to `row_count` required (all-valid) PLAIN `BYTE_ARRAY` values from `src`
/// into `dst_values` and `dst_offsets` (`row_count * 4` bytes, writing each row's ending
/// 32-bit LE offset starting from `base_offset`).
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
    assert_decode_bounds(dst_values, dst_offsets, base_offset, row_count);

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
            let rows = u32::try_from(row_start + rel_idx).unwrap_or(row_count);
            return Ok(ByteArrayDecoded {
                rows,
                valid: rows,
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
        valid: row_count,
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

/// Decodes up to `row_count` nullable PLAIN `BYTE_ARRAY` rows guided by `validity`,
/// writing string bytes into `dst_values` and ending 32-bit LE offsets into
/// `dst_offsets`.
///
/// When `dst_values` is guaranteed to hold every remaining string byte in `src`, decodes
/// the `validity.valid_count` dense strings via [`decode_plain_byte_arrays`] into the
/// tail of `dst_offsets` and spreads the offsets in place. Otherwise walks row-by-row so
/// decoding stops cleanly at the exact row that fills `dst_values`.
///
/// # Errors
///
/// Returns [`ByteArrayTruncated`] if `src` ends inside a length prefix or value body.
///
/// # Panics
///
/// Panics if slice lengths do not match `row_count` and `validity`, or if
/// `u64::from(base_offset) + dst_values.len() as u64 > i32::MAX as u64`.
pub fn decode_plain_byte_arrays_nullable(
    src: &[u8],
    validity: ValidityWindow<'_>,
    dst_values: &mut [u8],
    dst_offsets: &mut [u8],
    base_offset: u32,
    row_count: u32,
) -> Result<ByteArrayDecoded, ByteArrayTruncated> {
    assert_decode_bounds(dst_values, dst_offsets, base_offset, row_count);
    assert!(validity.valid_count <= row_count);
    assert!((validity.bit_offset + row_count as usize).div_ceil(8) <= validity.bytes.len());

    if validity.valid_count == row_count {
        return decode_plain_byte_arrays(src, dst_values, dst_offsets, base_offset, row_count);
    }
    if validity.valid_count == 0 {
        fill_offsets(dst_offsets, base_offset);
        return Ok(ByteArrayDecoded {
            rows: row_count,
            valid: 0,
            src_consumed: 0,
            dst_written: 0,
            next_value_size: None,
        });
    }

    // Every valid value carries a 4-byte length prefix in `src`, so the string bytes of
    // `valid_count` values can never exceed `src.len() - 4 * valid_count`. When that
    // upper bound fits in `dst_values`, decode dense values at full speed into the tail
    // of `dst_offsets` and spread offsets in place with zero extra scratch.
    let min_prefix_bytes = validity.valid_count as usize * 4;
    if src.len() >= min_prefix_bytes && src.len() - min_prefix_bytes <= dst_values.len() {
        let tail_start = (row_count - validity.valid_count) as usize * 4;
        let dense = decode_plain_byte_arrays(
            src,
            dst_values,
            &mut dst_offsets[tail_start..],
            base_offset,
            validity.valid_count,
        )?;
        if dense.next_value_size.is_some() {
            // A malformed prefix claimed more bytes than `dst_values.len()`, which is
            // already `>= src.len() - 4 * valid_count`, proving the remaining
            // `valid_count - dense.valid` values cannot fit in `src`.
            return Err(ByteArrayTruncated);
        }
        debug_assert_eq!(dense.rows, validity.valid_count);
        spread_offsets_in_place(dst_offsets, validity, base_offset, row_count as usize);
        return Ok(ByteArrayDecoded {
            rows: row_count,
            valid: validity.valid_count,
            src_consumed: dense.src_consumed,
            dst_written: dense.dst_written,
            next_value_size: None,
        });
    }

    decode_plain_byte_arrays_nullable_bounded(
        src,
        validity,
        dst_values,
        dst_offsets,
        base_offset,
        row_count,
    )
}

/// Row-by-row nullable PLAIN `BYTE_ARRAY` decode used only when `dst_values` may fill up
/// partway through the batch.
fn decode_plain_byte_arrays_nullable_bounded(
    src: &[u8],
    validity: ValidityWindow<'_>,
    dst_values: &mut [u8],
    dst_offsets: &mut [u8],
    base_offset: u32,
    row_count: u32,
) -> Result<ByteArrayDecoded, ByteArrayTruncated> {
    let (offset_chunks, _) = dst_offsets.as_chunks_mut::<4>();
    let mut src_pos = 0_usize;
    let mut dst_pos = 0_usize;
    let mut cur_offset = base_offset;
    let mut valid = 0_u32;

    for (row_idx, offset_slot) in offset_chunks.iter_mut().enumerate() {
        let bit = validity.bit_offset + row_idx;
        if (validity.bytes[bit >> 3] >> (bit & 7)) & 1 != 0 {
            let (len_u32, data_start, data_end) = next_plain_value(src, src_pos)?;
            let len = len_u32 as usize;
            if len > dst_values.len() - dst_pos {
                let rows = u32::try_from(row_idx).unwrap_or(row_count);
                return Ok(ByteArrayDecoded {
                    rows,
                    valid,
                    src_consumed: src_pos,
                    dst_written: dst_pos,
                    next_value_size: Some(len_u32),
                });
            }
            copy_plain_value(src, data_start, dst_values, dst_pos, len);
            src_pos = data_end;
            dst_pos += len;
            cur_offset += len_u32;
            valid += 1;
        }
        *offset_slot = cur_offset.to_le_bytes();
    }

    debug_assert_eq!(valid, validity.valid_count);
    Ok(ByteArrayDecoded {
        rows: row_count,
        valid,
        src_consumed: src_pos,
        dst_written: dst_pos,
        next_value_size: None,
    })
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

/// Spreads `validity.valid_count` dense 32-bit LE ending offsets stored in
/// `offsets[(row_count - valid_count) * 4..]` across all `row_count` entries of
/// `offsets`, repeating the previous offset (starting from `base_offset`) at each null
/// row.
///
/// Sweeping left-to-right never overwrites an unread dense offset because at row `dst`,
/// `dst - consumed_valid == nulls_seen <= total_nulls == row_count - valid_count`, so
/// `dst <= (row_count - valid_count) + consumed_valid == src`.
pub fn spread_offsets_in_place(
    offsets: &mut [u8],
    validity: ValidityWindow<'_>,
    base_offset: u32,
    row_count: usize,
) {
    let (slots, _) = offsets.as_chunks_mut::<4>();
    debug_assert_eq!(slots.len(), row_count);
    let mut src_idx = row_count - validity.valid_count as usize;
    let mut dst_idx = 0_usize;
    let mut cur = base_offset.to_le_bytes();

    // Align `validity` to a byte boundary with at most 7 scalar rows.
    let sub = validity.bit_offset & 7;
    if sub != 0 {
        let prefix = (8 - sub).min(row_count);
        let byte = validity.bytes[validity.bit_offset >> 3] >> sub;
        if spread_offsets_scalar(slots, &mut src_idx, &mut dst_idx, &mut cur, byte, prefix) {
            return;
        }
    }

    let remaining = row_count - dst_idx;
    let full_bytes = remaining >> 3;
    let tail_bits = remaining & 7;
    let byte_start = (validity.bit_offset + dst_idx) >> 3;

    // 16-entry scratch window: `(packed >> shift) & 0xF` is guaranteed `< 16`, so every
    // lane lookup is branch-free and bounds-check-free while staging `slots[src_idx..+8]`
    // before writing `slots[dst_idx..+8]` (safe even when source and dest overlap).
    let mut window = [[0_u8; 4]; 16];
    for &byte in &validity.bytes[byte_start..byte_start + full_bytes] {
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
        let byte = validity.bytes[byte_start + full_bytes];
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
                valid: 5,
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
    fn nullable_fast_path_rejects_corrupt_oversized_length_without_panicking() {
        let mut src = vec![0_u8; 20];
        src[0..4].copy_from_slice(&14_u32.to_le_bytes());
        let validity = [0b0000_0111_u8];
        let mut dst_values = [0_u8; 10];
        let mut dst_offsets = [0_u8; 16];
        assert_eq!(
            decode_plain_byte_arrays_nullable(
                &src,
                ValidityWindow {
                    bytes: &validity,
                    bit_offset: 0,
                    valid_count: 3,
                },
                &mut dst_values,
                &mut dst_offsets,
                0,
                4,
            ),
            Err(ByteArrayTruncated)
        );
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
                valid: 2,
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
                valid: 0,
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
        fn nullable_decode_matches_reference_fast_and_bounded(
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

            // Test both generous (fast-path) and constrained (bounded-path) capacities.
            for cap in [total_bytes + 64, total_bytes, cap_limit] {
                let mut dst_values = vec![0xDE_u8; cap];
                let mut dst_offsets = vec![0xAA_u8; rows * 4];
                let decoded = decode_plain_byte_arrays_nullable(
                    &encoded,
                    ValidityWindow {
                        bytes: &validity,
                        bit_offset,
                        valid_count: u32::try_from(valid_count).unwrap(),
                    },
                    &mut dst_values,
                    &mut dst_offsets,
                    base_offset,
                    u32::try_from(rows).unwrap(),
                )
                .unwrap();

                let offsets = read_offsets(&dst_offsets[..decoded.rows as usize * 4], base_offset);
                let mut dense_idx = 0_usize;
                let mut expected_bytes = 0_usize;
                for row in 0..decoded.rows as usize {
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
                prop_assert_eq!(dense_idx, decoded.valid as usize);
                prop_assert_eq!(expected_bytes, decoded.dst_written);
                if decoded.rows as usize == rows {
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
