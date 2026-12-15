//! PLAIN wire-level primitives: length-prefixed `BYTE_ARRAY` header parsing and skipping,
//! plus fixed-width byte-range and packed-bit cursor bounds checks.

use std::ops::Range;

use super::{ByteArrayTruncated, ValueWidth};
use crate::primitives::{BITS_AT_WINDOW, Bits, BitsMut, and_bits_in_place, bits_at};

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
            and_bits_in_place(
                BitsMut {
                    bytes: sel_bytes,
                    bit_offset: sel_bit_offset + done as usize,
                },
                Bits {
                    bytes: &inverted.to_le_bytes(),
                    bit_offset: 0,
                },
                take,
            );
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
            and_bits_in_place(
                BitsMut {
                    bytes: sel_bytes,
                    bit_offset: sel_bit_offset + done as usize,
                },
                Bits {
                    bytes: &out_word.to_le_bytes(),
                    bit_offset: 0,
                },
                take,
            );
        }
        done += take;
    }
    *cursor = u32::try_from(pos).unwrap_or(u32::MAX);
    Ok(())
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
}
