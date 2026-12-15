use super::*;
use crate::encoding::delta_binary_packed::test_support::{
    encode_delta_byte_array, encode_delta_byte_array_lengths, encode_i32_stream,
};
use crate::encoding::{ValueWidth, WIDTH_FOUR};

/// 600 values of `width` bytes, sharing prefixes in runs.
fn fixed_values(width: usize) -> Vec<Vec<u8>> {
    (0..600_usize)
        .map(|index| {
            let mut value = vec![b'A' + u8::try_from((index / 20) % 26).unwrap(); width];
            if width >= 2 {
                value[width - 1] = u8::try_from(index & 0xFF).unwrap();
                value[width - 2] = u8::try_from((index >> 8) & 0xFF).unwrap();
            }
            value
        })
        .collect()
}

/// Skips `skip_count` values of a `FIXED_LEN_BYTE_ARRAY(width)` section, then decodes
/// the rest in calls of up to 137 values.
fn decode_fixed_after_skip(section: &[u8], width: usize, skip_count: usize) -> Vec<u8> {
    let mut decoder = DeltaByteArrayDecoder::new(section).unwrap();
    let mut previous = Vec::new();
    let fixed_width_u32 = u32::try_from(width).unwrap();
    let value_width = ValueWidth::new(fixed_width_u32).unwrap();
    let fixed_width = Some(fixed_width_u32);
    let skip_count_u32 = u32::try_from(skip_count).unwrap();
    decoder
        .skip(section, &mut previous, fixed_width, skip_count_u32)
        .unwrap();
    let mut bytes = Vec::new();
    let mut count_left = decoder.prefix_lengths().value_count_left() as usize;
    while count_left > 0 {
        let row_count = count_left.min(137);
        let mut dst = vec![0_u8; row_count * width];
        decoder
            .decode_fixed(section, &mut previous, value_width, &mut dst)
            .unwrap();
        assert_eq!(previous, dst[dst.len() - width..]);
        bytes.extend_from_slice(&dst);
        count_left -= row_count;
    }
    assert_eq!(decoder.size_read() as usize, section.len());
    bytes
}

#[test]
fn fixed_width_values_round_trip_and_skip() {
    for width in [1_usize, 4, 12, 16, 40] {
        let owned = fixed_values(width);
        let slices: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let section = encode_delta_byte_array(&slices);
        for skip_count in [0_usize, 1, 513] {
            assert_eq!(
                decode_fixed_after_skip(&section, width, skip_count),
                owned[skip_count..].concat(),
                "width {width}, skip {skip_count}"
            );
        }
    }
}

#[test]
fn malformed_lengths_are_errors_in_skips() {
    let cases = [
        // The first value's prefix, with nothing before it.
        (
            encode_delta_byte_array_lengths(&[1, 0], &[2, 2], b"abcd"),
            DeltaByteArrayError::PrefixTooLong {
                prefix_size: 1,
                previous_size: 0,
            },
        ),
        // A prefix longer than the 2-byte value before it.
        (
            encode_delta_byte_array_lengths(&[0, 3], &[2, 1], b"abc"),
            DeltaByteArrayError::PrefixTooLong {
                prefix_size: 3,
                previous_size: 2,
            },
        ),
        (
            encode_delta_byte_array_lengths(&[0, -2], &[2, 1], b"abc"),
            DeltaByteArrayError::NegativeLength { length: -2 },
        ),
        (
            encode_delta_byte_array_lengths(&[0, 0], &[2, -1], b"abc"),
            DeltaByteArrayError::NegativeLength { length: -1 },
        ),
        // 6 suffix bytes, and the suffix lengths add up to 7.
        (
            encode_delta_byte_array_lengths(&[0, 1], &[3, 4], b"abcdef"),
            DeltaByteArrayError::Truncated,
        ),
    ];
    for (section, error) in cases {
        let mut decoder = DeltaByteArrayDecoder::new(&section).unwrap();
        assert_eq!(
            decoder.skip(&section, &mut Vec::new(), None, 2),
            Err(DeltaValuesError::ByteArray(error)),
            "{error:?}"
        );
    }
}

#[test]
fn shorter_section_returns_truncated_instead_of_panicking() {
    let section = encode_delta_byte_array(&[b"abcd", b"abef"]);
    let decoder = DeltaByteArrayDecoder::new(&section).unwrap();
    let empty: &[u8] = &[];
    let mut fixed = [0_u8; 8];
    let truncated = DeltaValuesError::ByteArray(DeltaByteArrayError::Truncated);
    assert_eq!(decoder.value_size_left(empty), Err(truncated));
    assert_eq!(
        decoder
            .clone()
            .decode_fixed(empty, &mut Vec::new(), WIDTH_FOUR, &mut fixed),
        Err(truncated)
    );
    assert_eq!(
        decoder.clone().skip(empty, &mut Vec::new(), None, 2),
        Err(truncated)
    );
}

#[test]
fn length_streams_of_different_counts_or_cut_short_are_errors() {
    assert_eq!(
        DeltaByteArrayDecoder::new(&encode_delta_byte_array_lengths(&[0, 0, 0], &[1, 1], b"ab")),
        Err(DeltaValuesError::ByteArray(
            DeltaByteArrayError::LengthCounts {
                prefix_count: 3,
                suffix_count: 2,
            }
        ))
    );
    // No suffix lengths stream at all, and one cut off inside its header.
    let mut prefixes_only = encode_i32_stream(&[0, 0]);
    assert_eq!(
        DeltaByteArrayDecoder::new(&prefixes_only),
        Err(DeltaValuesError::ByteArray(
            DeltaByteArrayError::LengthCounts {
                prefix_count: 2,
                suffix_count: 0,
            }
        ))
    );
    prefixes_only.push(0x80);
    assert_eq!(
        DeltaByteArrayDecoder::new(&prefixes_only),
        Err(DeltaValuesError::Delta(DeltaError::UnexpectedEof))
    );
    assert_eq!(
        DeltaByteArrayDecoder::new(&[]).map(|empty| empty.prefix_lengths().value_count()),
        Ok(0)
    );
}

#[test]
fn fixed_width_values_of_another_size_are_errors() {
    let error = Err(DeltaValuesError::ByteArray(
        DeltaByteArrayError::FixedValueSize {
            expected: 4,
            found: 3,
        },
    ));
    let check = |section: &[u8], value_count: usize| {
        let mut dst = vec![0_u8; value_count * 4];
        let count = u32::try_from(value_count).unwrap();
        assert_eq!(
            DeltaByteArrayDecoder::new(section).unwrap().decode_fixed(
                section,
                &mut Vec::new(),
                WIDTH_FOUR,
                &mut dst
            ),
            error
        );
        assert_eq!(
            DeltaByteArrayDecoder::new(section).unwrap().skip(
                section,
                &mut Vec::new(),
                Some(4),
                count
            ),
            error
        );
    };
    let short_second = encode_delta_byte_array(&[b"abcd", b"abX"]);
    check(&short_second, 2);
    // A malformed value deep in a block takes the checked path to be found.
    let mut owned: Vec<Vec<u8>> = (0..600_u32)
        .map(|index| index.to_be_bytes().to_vec())
        .collect();
    owned[555] = vec![1, 2, 3];
    let slices: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
    let deep = encode_delta_byte_array(&slices);
    check(&deep, 600);
}

#[test]
fn eval_rebuilds_in_place_skips_unselected_blocks_and_checks_errors() {
    let items: Vec<Vec<u8>> = (0..1_100_usize)
        .map(|i| format!("https://example.com/v1/bucket-{:02}/item-{i:04}", i / 32).into_bytes())
        .collect();
    let refs: Vec<&[u8]> = items.iter().map(Vec::as_slice).collect();
    let section = encode_delta_byte_array(&refs);

    for bit_offset in [0, 3, 7] {
        let total_bits = bit_offset + items.len() + 5;
        let mut sel = vec![0xAA_u8; total_bits.div_ceil(8)];
        // Leave the entire first 512-row block unselected to exercise `rebuild_last_value`,
        // then alternate selected/unselected rows across the remaining blocks.
        for i in 0..items.len() {
            let bit = bit_offset + i;
            if i < 512 || i % 3 == 0 {
                sel[bit >> 3] &= !(1_u8 << (bit & 7));
            } else {
                sel[bit >> 3] |= 1_u8 << (bit & 7);
            }
        }
        let mut expected = sel.clone();
        for (i, item) in items.iter().enumerate() {
            let bit = bit_offset + i;
            let mask = 1_u8 << (bit & 7);
            if expected[bit >> 3] & mask != 0
                && !item.starts_with(b"https://example.com/v1/bucket-2")
            {
                expected[bit >> 3] &= !mask;
            }
        }

        let mut decoder = DeltaByteArrayDecoder::new(&section).unwrap();
        let mut previous = Vec::new();
        decoder
            .eval(
                &section,
                &mut previous,
                None,
                BitsMut {
                    bytes: &mut sel,
                    bit_offset,
                },
                u32::try_from(items.len()).unwrap(),
                |slice| slice.starts_with(b"https://example.com/v1/bucket-2"),
            )
            .unwrap();
        assert_eq!(sel, expected, "mismatch at bit_offset={bit_offset}");
        assert_eq!(previous.as_slice(), items.last().unwrap().as_slice());
        assert_eq!(decoder.size_read(), section.len() as u64);
    }

    // Fixed-width mismatch is rejected even when unselected.
    let short = encode_delta_byte_array(&[b"abcd", b"abX"]);
    let mut bad = DeltaByteArrayDecoder::new(&short).unwrap();
    let mut sel = [0_u8; 1];
    assert_eq!(
        bad.eval(
            &short,
            &mut Vec::new(),
            Some(4),
            BitsMut {
                bytes: &mut sel,
                bit_offset: 0,
            },
            2,
            |_| true,
        ),
        Err(DeltaValuesError::ByteArray(
            DeltaByteArrayError::FixedValueSize {
                expected: 4,
                found: 3,
            }
        ))
    );
}
