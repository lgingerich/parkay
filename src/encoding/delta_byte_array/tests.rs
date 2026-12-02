use super::*;
use crate::encoding::delta_binary_packed::test_support::{
    encode_delta_byte_array, encode_delta_byte_array_lengths, encode_i32_stream,
};
use crate::encoding::plain::{ByteArrayDecoded, ByteArrayOutput};
use crate::errors::DeltaError;

/// The byte arrays of `offsets`, ending offsets from 0, in `buffer`.
fn split_strings(buffer: &[u8], offsets: &[u8]) -> Vec<Vec<u8>> {
    let mut start = 0_usize;
    offsets
        .as_chunks::<4>()
        .0
        .iter()
        .map(|end| {
            let end = u32::from_le_bytes(*end) as usize;
            let string = buffer[start..end].to_vec();
            start = end;
            string
        })
        .collect()
}

/// Decodes the next `row_count` byte arrays of `section` into `buffer`, after `previous`.
fn decode_rows(
    decoder: &mut DeltaByteArrayDecoder,
    section: &[u8],
    previous: &mut Vec<u8>,
    buffer: &mut [u8],
    row_count: usize,
) -> Result<(ByteArrayDecoded, Vec<u8>), DecodeError> {
    let mut offsets = vec![0_u8; row_count * 4];
    let output = ByteArrayOutput {
        values: buffer,
        offsets: &mut offsets,
        base_offset: 0,
    };
    let outcome = decoder.decode_byte_arrays(section, previous, output)?;
    Ok((outcome, offsets))
}

/// Skips `skip_count` values of `section`, then decodes the rest in batches of
/// `batch_row_count` rows into a values buffer of `values_size` bytes, grown to the hint
/// whenever a value does not fit, checking the hint against what is left.
fn decode_all(
    section: &[u8],
    skip_count: u32,
    values_size: usize,
    batch_row_count: u32,
) -> Result<Vec<Vec<u8>>, DecodeError> {
    let mut decoder = DeltaByteArrayDecoder::new(section)?;
    let mut previous = Vec::new();
    decoder.skip(section, &mut previous, None, skip_count)?;
    let mut count_left = decoder.prefix_lengths().value_count_left();
    let mut strings = Vec::with_capacity(count_left as usize);
    let mut buffer = vec![0_u8; values_size];
    while count_left > 0 {
        let row_count = count_left.min(batch_row_count) as usize;
        let size_left = decoder.value_size_left(section)?;
        let (outcome, offsets) =
            decode_rows(&mut decoder, section, &mut previous, &mut buffer, row_count)?;
        let rows = outcome.rows as usize;
        strings.extend(split_strings(&buffer, &offsets[..rows * 4]));
        if rows > 0 {
            assert_eq!(&previous, strings.last().unwrap());
        }
        assert_eq!(
            decoder.value_size_left(section)?,
            size_left - u64::from(outcome.dst_written)
        );
        count_left -= outcome.rows;
        if let Some(needed) = outcome.next_value_size
            && rows == 0
        {
            buffer.resize(needed as usize, 0);
        }
    }
    assert_eq!(decoder.size_read() as usize, section.len());
    decoder.prefix_lengths().check_values_read()?;
    Ok(strings)
}

/// Strings with shared prefixes, empty strings, repeats, resets, and strings longer than
/// a fixed 32-byte copy.
fn mixed_strings() -> Vec<Vec<u8>> {
    let mut strings: Vec<Vec<u8>> = Vec::with_capacity(700);
    for index in 0..700_usize {
        let string = match index % 7 {
            0 => format!("https://example.com/api/v1/items/{index:06}"),
            1 => format!("https://example.com/api/v1/items/{index:06}/details/extra-long-suffix"),
            2 => strings
                .last()
                .map_or_else(String::new, |last| String::from_utf8(last.clone()).unwrap()),
            3 => String::new(),
            4 => format!("prefix_{:04}", index / 10),
            5 => format!("prefix_{:04}_tail_{index}", index / 10),
            _ => format!("z{index}"),
        };
        strings.push(string.into_bytes());
    }
    strings
}

#[test]
fn strings_round_trip_through_full_buffers_and_skips() {
    let owned = mixed_strings();
    let slices: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
    let section = encode_delta_byte_array(&slices);
    for values_size in [1, 7, 32, 200, 100_000] {
        for batch_row_count in [1, 17, 512, 700] {
            let strings = decode_all(&section, 0, values_size, batch_row_count).unwrap();
            assert_eq!(
                strings, owned,
                "{values_size} bytes, {batch_row_count} rows"
            );
        }
    }
    // Skips ending on each side of a block of lengths, then the rest.
    for skip_count in [1_u32, 2, 31, 511, 512, 513, 699, 700] {
        let strings = decode_all(&section, skip_count, 100_000, 700).unwrap();
        assert_eq!(strings, owned[skip_count as usize..], "skip {skip_count}");
    }
}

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
    let fixed_width = Some(u32::try_from(width).unwrap());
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
            .decode_fixed(section, &mut previous, width, &mut dst)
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

/// Skips `skip_count` values of `section`, then decodes the rest as 16-byte decimals in
/// two calls, the first of one value, so the second rebuilds from what it left.
fn decimals_after_skip(section: &[u8], skip_count: usize, value_count: usize) -> Vec<i128> {
    let mut decoder = DeltaByteArrayDecoder::new(section).unwrap();
    let mut previous = Vec::new();
    let skip_count_u32 = u32::try_from(skip_count).unwrap();
    decoder
        .skip(section, &mut previous, None, skip_count_u32)
        .unwrap();
    let mut decimals = vec![0_u8; (value_count - skip_count) * 16];
    let (first, second) = decimals.split_at_mut(16);
    decoder
        .decode_decimals_128(section, &mut previous, None, first)
        .unwrap();
    decoder
        .decode_decimals_128(section, &mut previous, None, second)
        .unwrap();
    decimals
        .as_chunks::<16>()
        .0
        .iter()
        .map(|decimal| i128::from_le_bytes(*decimal))
        .collect()
}

#[test]
fn decimals_convert_after_reads_and_skips() {
    let slices: [&[u8]; 7] = [
        &[],
        &[0x00],
        &[0x01],
        &[0x01, 0x02],
        &[0xFF, 0xFE],
        &[0xFF, 0xFE, 0x00, 0x01],
        &[0xFF, 0xFE, 0x00, 0x01, 0x07],
    ];
    let integers: [i128; 7] = [0, 0, 1, 0x0102, -2, -131_071, -33_554_169];
    let section = encode_delta_byte_array(&slices);
    for skip_count in [0_usize, 1, 4] {
        assert_eq!(
            decimals_after_skip(&section, skip_count, slices.len()),
            integers[skip_count..],
            "skip {skip_count}"
        );
    }
}

#[test]
fn a_decimal_longer_than_its_output_is_an_error() {
    let section = encode_delta_byte_array(&[&[0x01; 20], &[0x01; 33]]);
    let mut decoder = DeltaByteArrayDecoder::new(&section).unwrap();
    let mut previous = Vec::new();
    let mut decimals = [0_u8; 64];
    let (first, second) = decimals.split_at_mut(32);
    decoder
        .decode_decimals_256(&section, &mut previous, None, first)
        .unwrap();
    assert_eq!(
        decoder.decode_decimals_256(&section, &mut previous, None, second),
        Err(DecodeError::DecimalTooWide {
            value_size: 33,
            value_size_max: 32,
        })
    );
}

#[test]
fn a_full_buffer_reports_the_rebuilt_size_left() {
    // Shared prefixes: the values left need far more bytes than their suffixes.
    let owned: Vec<Vec<u8>> = (0..300_u32)
        .map(|index| {
            let mut value = vec![b'p'; 90];
            value.extend_from_slice(format!("{index:010}").as_bytes());
            value
        })
        .collect();
    let slices: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
    let section = encode_delta_byte_array(&slices);
    let mut decoder = DeltaByteArrayDecoder::new(&section).unwrap();
    let mut previous = Vec::new();
    let mut buffer = [0_u8; 250];
    let (outcome, _) =
        decode_rows(&mut decoder, &section, &mut previous, &mut buffer, 300).unwrap();
    assert_eq!(outcome.rows, 2);
    assert_eq!(outcome.next_value_size, Some(100));
    assert_eq!(decoder.value_size_left(&section), Ok(298 * 100));
}

/// What reading the two byte arrays of `section`, and skipping them, each return.
fn read_and_skip(section: &[u8]) -> [Result<(), DecodeError>; 2] {
    let new = || DeltaByteArrayDecoder::new(section).unwrap();
    let mut buffer = [0_u8; 64];
    [
        decode_rows(&mut new(), section, &mut Vec::new(), &mut buffer, 2).map(|_| ()),
        new().skip(section, &mut Vec::new(), None, 2),
    ]
}

#[test]
fn malformed_lengths_are_errors_in_reads_and_skips() {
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
        assert_eq!(
            read_and_skip(&section),
            [Err(DecodeError::DeltaByteArray(error)); 2],
            "{error:?}"
        );
    }
}

#[test]
fn shorter_section_returns_truncated_instead_of_panicking() {
    let section = encode_delta_byte_array(&[b"abcd", b"abef"]);
    let decoder = DeltaByteArrayDecoder::new(&section).unwrap();
    let empty: &[u8] = &[];
    let mut buffer = [0_u8; 16];
    let mut fixed = [0_u8; 8];
    let mut decimals = [0_u8; 32];
    let truncated = DecodeError::DeltaByteArray(DeltaByteArrayError::Truncated);
    assert_eq!(decoder.value_size_left(empty), Err(truncated));
    assert_eq!(
        decode_rows(&mut decoder.clone(), empty, &mut Vec::new(), &mut buffer, 2).map(|_| ()),
        Err(truncated)
    );
    assert_eq!(
        decoder
            .clone()
            .decode_fixed(empty, &mut Vec::new(), 4, &mut fixed),
        Err(truncated)
    );
    assert_eq!(
        decoder
            .clone()
            .decode_decimals_128(empty, &mut Vec::new(), None, &mut decimals),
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
        Err(DecodeError::DeltaByteArray(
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
        Err(DecodeError::DeltaByteArray(
            DeltaByteArrayError::LengthCounts {
                prefix_count: 2,
                suffix_count: 0,
            }
        ))
    );
    prefixes_only.push(0x80);
    assert_eq!(
        DeltaByteArrayDecoder::new(&prefixes_only),
        Err(DecodeError::Delta(DeltaError::UnexpectedEof))
    );
    assert_eq!(
        DeltaByteArrayDecoder::new(&[]).map(|empty| empty.prefix_lengths().value_count()),
        Ok(0)
    );
}

/// What decoding the values of `section` as `FIXED_LEN_BYTE_ARRAY(4)` values, skipping
/// them, and decoding them as decimals of that width each return.
fn fixed_read_skip_and_convert(section: &[u8], value_count: usize) -> [Result<(), DecodeError>; 3] {
    let new = || DeltaByteArrayDecoder::new(section).unwrap();
    let mut dst = vec![0_u8; value_count * 4];
    let mut decimals = vec![0_u8; value_count * 16];
    let count = u32::try_from(value_count).unwrap();
    [
        new().decode_fixed(section, &mut Vec::new(), 4, &mut dst),
        new().skip(section, &mut Vec::new(), Some(4), count),
        new().decode_decimals_128(section, &mut Vec::new(), Some(4), &mut decimals),
    ]
}

#[test]
fn fixed_width_values_of_another_size_are_errors() {
    let error = Err(DecodeError::DeltaByteArray(
        DeltaByteArrayError::FixedValueSize {
            expected: 4,
            found: 3,
        },
    ));
    let short_second = encode_delta_byte_array(&[b"abcd", b"abX"]);
    assert_eq!(fixed_read_skip_and_convert(&short_second, 2), [error; 3]);
    // A malformed value deep in a block takes the checked path to be found.
    let mut owned: Vec<Vec<u8>> = (0..600_u32)
        .map(|index| index.to_be_bytes().to_vec())
        .collect();
    owned[555] = vec![1, 2, 3];
    let slices: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
    let deep = encode_delta_byte_array(&slices);
    assert_eq!(fixed_read_skip_and_convert(&deep, 600), [error; 3]);
}

proptest::proptest! {
    #[test]
    fn random_strings_read_after_any_skip_match_a_whole_read(
        mut strings in proptest::collection::vec(
            proptest::collection::vec(b'a'..=b'f', 0..48),
            0..160,
        ),
        values_size in 1_usize..96,
        batch_row_count in 1_u32..80,
        skip_count in 0_usize..=160,
    ) {
        // Sorted half the time, so prefixes are long.
        if values_size % 2 == 0 {
            strings.sort();
        }
        let slices: Vec<&[u8]> = strings.iter().map(Vec::as_slice).collect();
        let section = encode_delta_byte_array(&slices);
        let skip_count = skip_count.min(strings.len());
        let skip_count_u32 = u32::try_from(skip_count).unwrap();
        let decoded_strings =
            decode_all(&section, skip_count_u32, values_size, batch_row_count).unwrap();
        proptest::prop_assert_eq!(&decoded_strings[..], &strings[skip_count..]);
    }
}
