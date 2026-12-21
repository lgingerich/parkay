//! PLAIN wire-level primitives: length-prefixed `BYTE_ARRAY` header parsing and skipping,
//! plus fixed-width byte-range and packed-bit cursor bounds checks.

use std::ops::Range;

use super::{ByteArrayTruncated, ValueWidth};
use crate::primitives::{BITS_AT_WINDOW, Bits, BitsMut, and_bits_in_place, and_bits_word, bits_at};

/// Parses one PLAIN `BYTE_ARRAY` value header at `pos` in `src`, returning
/// `(len_u32, data_start, data_end)`.
#[inline]
pub(crate) fn next_plain_value(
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

/// Skips `count` PLAIN `BYTE_ARRAY` values in `src` without copying their bytes,
/// returning the total byte length skipped.
///
/// # Errors
///
/// Returns [`ByteArrayTruncated`] if `src` ends inside a length prefix or value body.
pub(crate) fn skip_plain_byte_arrays(src: &[u8], count: u32) -> Result<usize, ByteArrayTruncated> {
    let mut pos = 0_usize;
    for _ in 0..count {
        (_, _, pos) = next_plain_value(src, pos)?;
    }
    Ok(pos)
}

/// Advances `cursor` past `valid` one-bit values and returns the bit offset in `values`
/// that the first of them sits at, or `Err(expected_bytes)` if `values` is too short or
/// `cursor + valid` overflows `u32`.
#[inline]
pub(crate) fn plain_bits_start(cursor: &mut u32, values: &[u8], valid: u32) -> Result<usize, u64> {
    // In `u64`, so the end cannot wrap before it is compared with the page's bytes.
    let end = u64::from(*cursor) + u64::from(valid);
    let size = end.div_ceil(8);
    if size > values.len() as u64 {
        return Err(size);
    }
    let Some(next_cursor) = cursor.checked_add(valid) else {
        return Err(size);
    };
    let start = *cursor as usize;
    *cursor = next_cursor;
    Ok(start)
}

/// Advances `cursor` past `valid` fixed-width values and returns the byte range they occupy
/// in `values`, or `Err(expected_bytes)` if `values` is too short or `cursor + valid`
/// overflows `u32`.
#[inline]
pub(crate) fn plain_fixed_range(
    cursor: &mut u32,
    values: &[u8],
    valid: u32,
    value_width: ValueWidth,
) -> Result<Range<usize>, u64> {
    // Checked in `u64`, so that no width times a count of values can wrap before it is
    // compared with the page's bytes. Past the check both ends fit in `values`, so the
    // same products in `usize` do not wrap either.
    let end = (u64::from(*cursor) + u64::from(valid)) * u64::from(value_width.bytes());
    if end > values.len() as u64 {
        return Err(end);
    }
    let Some(next_cursor) = cursor.checked_add(valid) else {
        return Err(end);
    };
    let width = value_width.bytes_usize();
    let start = *cursor as usize * width;
    *cursor = next_cursor;
    Ok(start..next_cursor as usize * width)
}

/// Evaluates `bit == target` over `count` PLAIN packed bits in `values` starting at
/// `*cursor`, combining the result into `selection` with bitwise AND and advancing
/// `*cursor` by `count`.
///
/// # Errors
///
/// Returns `Err(expected_bytes)` if `values` is shorter than `(*cursor + count).div_ceil(8)`
/// or `*cursor + count` overflows `u32`.
pub(crate) fn eval_plain_bits(
    cursor: &mut u32,
    values: &[u8],
    target: bool,
    selection: BitsMut<'_>,
    count: u32,
) -> Result<(), u64> {
    let start_bit = plain_bits_start(cursor, values, count)?;
    if target {
        and_bits_in_place(
            selection,
            Bits {
                bytes: values,
                bit_offset: start_bit,
            },
            count,
        );
    } else {
        let BitsMut {
            bytes: sel_bytes,
            bit_offset: sel_bit_offset,
        } = selection;
        let mut done = 0_u32;
        while done < count {
            let take = (count - done).min(BITS_AT_WINDOW as u32);
            let inverted = !bits_at(values, start_bit + done as usize);
            and_bits_word(sel_bytes, sel_bit_offset + done as usize, inverted, take);
            done += take;
        }
    }
    Ok(())
}

/// Evaluates `matches(value)` over `count` PLAIN length-prefixed `BYTE_ARRAY` values in
/// `values` starting at byte offset `*cursor`, combining the result into `selection` with
/// bitwise AND and advancing `*cursor` past the consumed bytes.
///
/// Unselected windows skip length prefixes without invoking `matches`.
///
/// # Errors
///
/// Returns [`ByteArrayTruncated`] if `values` ends inside a length prefix or value body.
pub(crate) fn eval_plain_byte_arrays(
    cursor: &mut u32,
    values: &[u8],
    selection: BitsMut<'_>,
    count: u32,
    mut matches: impl FnMut(&[u8]) -> bool,
) -> Result<(), ByteArrayTruncated> {
    let mut pos = *cursor as usize;
    let BitsMut {
        bytes: sel_bytes,
        bit_offset: sel_bit_offset,
    } = selection;
    let mut done = 0_u32;
    while done < count {
        let take = (count - done).min(BITS_AT_WINDOW as u32);
        let window_mask = (1_u64 << take) - 1;
        let sel_word = bits_at(sel_bytes, sel_bit_offset + done as usize) & window_mask;
        if sel_word == 0 {
            pos += skip_plain_byte_arrays(&values[pos..], take)?;
        } else {
            let mut out_word = 0_u64;
            for bit in 0..take {
                let (_, data_start, data_end) = next_plain_value(values, pos)?;
                pos = data_end;
                if (sel_word >> bit) & 1 != 0 && matches(&values[data_start..data_end]) {
                    out_word |= 1_u64 << bit;
                }
            }
            and_bits_word(sel_bytes, sel_bit_offset + done as usize, out_word, take);
        }
        done += take;
    }
    *cursor = u32::try_from(pos).unwrap_or(u32::MAX);
    Ok(())
}

/// Appends one PLAIN `BYTE_ARRAY` value (`[len: u32 LE][bytes]`) into `out`.
#[inline]
pub(crate) fn encode_plain_byte_array(out: &mut Vec<u8>, bytes: &[u8]) {
    debug_assert!(i32::try_from(bytes.len()).is_ok());
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(bytes);
}

/// Streaming LSB-first PLAIN `BOOLEAN` bit-packer supporting arbitrary multi-batch appends
/// and arbitrary input `bit_offset` slices with zero per-bit work on aligned inputs.
#[derive(Debug, Default)]
pub(crate) struct PlainBoolEncoder {
    bytes: Vec<u8>,
    bit_len: usize,
}

impl PlainBoolEncoder {
    /// Creates an empty encoder.
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            bytes: Vec::new(),
            bit_len: 0,
        }
    }

    /// Clears encoded bits while retaining buffer capacity.
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.bytes.clear();
        self.bit_len = 0;
    }

    /// Current byte size of the encoded bitmap.
    #[must_use]
    #[inline]
    pub(crate) fn byte_len(&self) -> usize {
        self.bytes.len()
    }

    /// Encoded PLAIN boolean bytes (trailing unused bits in the final byte are zeroed).
    #[must_use]
    #[inline]
    pub(crate) fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Appends one boolean bit.
    #[inline]
    pub(crate) fn push_bit(&mut self, value: bool) {
        let bit_in_byte = self.bit_len & 7;
        if bit_in_byte == 0 {
            self.bytes.push(u8::from(value));
        } else if value {
            let last = self.bytes.len() - 1;
            self.bytes[last] |= 1_u8 << bit_in_byte;
        }
        self.bit_len += 1;
    }

    /// Appends `len` bits starting at `bit_offset` in `src`.
    pub(crate) fn push_bits(&mut self, src: &[u8], bit_offset: usize, len: usize) {
        if len == 0 {
            return;
        }
        debug_assert!(bit_offset.saturating_add(len).div_ceil(8) <= src.len());

        let mut remaining = len;
        let mut src_bit = bit_offset;

        // Finish any partially filled tail byte in `self.bytes`.
        let dst_rem = self.bit_len & 7;
        if dst_rem != 0 {
            let take = remaining.min(8 - dst_rem);
            let word = bits_at(src, src_bit);
            let mask = (1_u8 << take) - 1;
            let last = self.bytes.len() - 1;
            self.bytes[last] |= ((word as u8) & mask) << dst_rem;
            self.bit_len += take;
            src_bit += take;
            remaining -= take;
        }

        if remaining == 0 {
            return;
        }
        debug_assert_eq!(self.bit_len & 7, 0);

        // Fast path: source is also byte-aligned.
        if src_bit.trailing_zeros() >= 3 {
            let byte_start = src_bit >> 3;
            let full_bytes = remaining >> 3;
            self.bytes
                .extend_from_slice(&src[byte_start..byte_start + full_bytes]);
            self.bit_len += full_bytes << 3;
            let tail_bits = remaining & 7;
            if tail_bits != 0 {
                let mask = (1_u8 << tail_bits) - 1;
                self.bytes.push(src[byte_start + full_bytes] & mask);
                self.bit_len += tail_bits;
            }
            return;
        }

        // Unaligned source, byte-aligned destination: `bits_at` yields 56 guaranteed-valid
        // bits (7 bytes) regardless of `src_bit & 7`, so advance by 56 bits per step.
        while remaining >= 56 {
            let word = bits_at(src, src_bit);
            self.bytes.extend_from_slice(&word.to_le_bytes()[..7]);
            self.bit_len += 56;
            src_bit += 56;
            remaining -= 56;
        }
        while remaining >= 8 {
            let byte_idx = src_bit >> 3;
            let shift = src_bit & 7;
            let lo = src[byte_idx] >> shift;
            let hi = src[byte_idx + 1] << (8 - shift);
            self.bytes.push(lo | hi);
            self.bit_len += 8;
            src_bit += 8;
            remaining -= 8;
        }
        if remaining != 0 {
            let mut last = 0_u8;
            for i in 0..remaining {
                let bit = (src[(src_bit + i) >> 3] >> ((src_bit + i) & 7)) & 1;
                last |= bit << i;
            }
            self.bytes.push(last);
            self.bit_len += remaining;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_plain(strings: &[&[u8]]) -> Vec<u8> {
        let mut out = Vec::new();
        for s in strings {
            out.extend_from_slice(&u32::try_from(s.len()).unwrap().to_le_bytes());
            out.extend_from_slice(s);
        }
        out
    }

    #[test]
    fn skip_plain_byte_arrays_matches_exact_positions() {
        let items: &[&[u8]] = &[b"", b"a", b"hello", b"rust \xF0\x9F\xA6\x80", b""];
        let encoded = encode_plain(items);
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
    fn truncated_and_negative_length_inputs_error() {
        for bad in [
            // Truncated length prefix.
            &[1_u8, 0, 0][..],
            // Length exceeds remaining bytes.
            &[5, 0, 0, 0, b'a', b'b'],
            // Negative i32 length (u32::MAX) must error without overflowing.
            &[0xFF, 0xFF, 0xFF, 0xFF, 0, 0],
        ] {
            assert_eq!(next_plain_value(bad, 0), Err(ByteArrayTruncated));
            assert_eq!(skip_plain_byte_arrays(bad, 1), Err(ByteArrayTruncated));
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn plain_bits_start_rejects_u32_cursor_overflow() {
        // 512 MiB of demand-paged zeros: enough bytes for `u32::MAX + 1` bits.
        let half_gib = vec![0_u8; 1 << 29];
        let mut cursor = u32::MAX - 3;
        assert_eq!(
            plain_bits_start(&mut cursor, &half_gib, 3),
            Ok((u32::MAX - 3) as usize)
        );
        assert_eq!(cursor, u32::MAX);

        // Advancing by 1 more bit fits in `half_gib.len()`, but overflows the `u32` cursor.
        let expected_bytes = (u64::from(u32::MAX) + 1).div_ceil(8);
        assert_eq!(
            plain_bits_start(&mut cursor, &half_gib, 1),
            Err(expected_bytes)
        );
        assert_eq!(cursor, u32::MAX);
    }

    #[test]
    fn eval_plain_bits_handles_unaligned_offsets_and_both_targets() {
        // 16 bits: 0b1010_0110_1100_0011 (bits 0..16)
        let values = [0b1100_0011_u8, 0b1010_0110_u8];
        for target in [true, false] {
            let mut cursor = 3_u32;
            let mut sel = [0xFF_u8; 3];
            eval_plain_bits(
                &mut cursor,
                &values,
                target,
                BitsMut {
                    bytes: &mut sel,
                    bit_offset: 5,
                },
                11,
            )
            .unwrap();
            assert_eq!(cursor, 14);
            // Surrounding bits 0..5 and 16..24 stay 1.
            for i in 0..5 {
                assert_eq!((sel[i >> 3] >> (i & 7)) & 1, 1);
            }
            for i in 0..11_usize {
                let src_bit = ((values[(3 + i) >> 3] >> ((3 + i) & 7)) & 1) != 0;
                let dst_bit = ((sel[(5 + i) >> 3] >> ((5 + i) & 7)) & 1) != 0;
                assert_eq!(dst_bit, src_bit == target);
            }
            for i in 16..24 {
                assert_eq!((sel[i >> 3] >> (i & 7)) & 1, 1);
            }
        }
    }

    #[test]
    fn eval_plain_byte_arrays_skips_unselected_and_detects_truncation() {
        let items: &[&[u8]] = &[b"aa", b"bb", b"ac", b"dd", b"ae"];
        let encoded = encode_plain(items);
        let mut cursor = 0_u32;
        // Select rows 0, 2, 4 (0b10101).
        let mut sel = [0b0001_0101_u8];
        let mut visited = 0_u32;
        eval_plain_byte_arrays(
            &mut cursor,
            &encoded,
            BitsMut {
                bytes: &mut sel,
                bit_offset: 0,
            },
            5,
            |s| {
                visited += 1;
                s.starts_with(b"a") && s != b"ac"
            },
        )
        .unwrap();
        assert_eq!(cursor as usize, encoded.len());
        assert_eq!(visited, 3);
        assert_eq!(sel[0], 0b0001_0001);

        let mut bad_cursor = 0_u32;
        let mut bad_sel = [0xFF_u8];
        assert_eq!(
            eval_plain_byte_arrays(
                &mut bad_cursor,
                &encoded[..encoded.len() - 1],
                BitsMut {
                    bytes: &mut bad_sel,
                    bit_offset: 0,
                },
                5,
                |_| true,
            ),
            Err(ByteArrayTruncated)
        );
    }

    #[test]
    fn plain_bool_encoder_push_bits_unaligned_preserves_all_bits() {
        // Dense pattern with `1`s in high bit positions of every byte/word so any
        // `bits_at` top-bit truncation bug is immediately caught.
        let mut src = vec![0_u8; 40];
        for (idx, b) in src.iter_mut().enumerate() {
            *b = if idx % 3 == 0 {
                0xFF
            } else {
                0xA5 ^ (idx as u8)
            };
        }
        let bit_at = |buf: &[u8], i: usize| (buf[i >> 3] >> (i & 7)) & 1;

        for offset in 0..16 {
            for len in [0_usize, 1, 7, 8, 9, 55, 56, 57, 63, 64, 65, 127, 128, 193] {
                let mut enc = PlainBoolEncoder::new();
                enc.push_bits(&src, offset, len);
                assert_eq!(enc.bit_len, len);
                let out = enc.as_bytes();
                for i in 0..len {
                    assert_eq!(
                        bit_at(out, i),
                        bit_at(&src, offset + i),
                        "single push mismatch offset={offset} len={len} i={i}"
                    );
                }

                // Also verify appending onto an already unaligned destination (`bit_len % 8 != 0`).
                let mut multi = PlainBoolEncoder::new();
                multi.push_bit(true);
                multi.push_bit(false);
                multi.push_bit(true);
                multi.push_bits(&src, offset, len);
                assert_eq!(multi.bit_len, 3 + len);
                let mout = multi.as_bytes();
                assert_eq!(bit_at(mout, 0), 1);
                assert_eq!(bit_at(mout, 1), 0);
                assert_eq!(bit_at(mout, 2), 1);
                for i in 0..len {
                    assert_eq!(
                        bit_at(mout, 3 + i),
                        bit_at(&src, offset + i),
                        "multi push mismatch offset={offset} len={len} i={i}"
                    );
                }
            }
        }
    }
}
