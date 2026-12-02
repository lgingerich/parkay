use super::*;
use crate::kernel::delta_test_support::{encode_delta_length_byte_array, encode_i32_stream};

/// Decodes the `row_count` values of `section` left after `decoder` into an output of
/// `values_size` bytes of values.
fn decode_rows(
    decoder: &mut DeltaLengthByteArrayDecoder,
    section: &[u8],
    values: &mut [u8],
    row_count: usize,
) -> Result<(ByteArrayDecoded, Vec<u8>), DeltaByteArrayError> {
    let mut offsets = vec![0_u8; row_count * 4];
    let output = ByteArrayOutput {
        values,
        offsets: &mut offsets,
        base_offset: 0,
    };
    let outcome = decoder.decode_byte_arrays(section, output)?;
    Ok((outcome, offsets))
}

/// Decodes every value of `section` in batches of `batch_row_count` rows into a values
/// buffer of `values_size` bytes, grown to the hint whenever a value does not fit.
fn decode_all(
    section: &[u8],
    values_size: usize,
    batch_row_count: u32,
) -> Result<Vec<Vec<u8>>, DeltaByteArrayError> {
    let mut decoder = DeltaLengthByteArrayDecoder::new(section)?;
    let mut count_left = decoder.lengths().value_count();
    let mut strings = Vec::with_capacity(count_left as usize);
    let mut buffer = vec![0_u8; values_size];
    while count_left > 0 {
        let row_count = count_left.min(batch_row_count) as usize;
        let (outcome, offsets) = decode_rows(&mut decoder, section, &mut buffer, row_count)?;
        let mut start = 0_usize;
        for end in &offsets.as_chunks::<4>().0[..outcome.rows as usize] {
            let end = u32::from_le_bytes(*end) as usize;
            strings.push(buffer[start..end].to_vec());
            start = end;
        }
        assert_eq!(start, outcome.dst_written as usize);
        assert_eq!(outcome.src_consumed, outcome.dst_written);
        count_left -= outcome.rows;
        if let Some(needed) = outcome.next_value_size {
            assert!(needed as usize > buffer.len() - start);
            if outcome.rows == 0 {
                buffer.resize(needed as usize, 0);
            }
        }
    }
    assert_eq!(decoder.size_read() as usize, section.len());
    decoder.lengths().check_values_read()?;
    Ok(strings)
}

#[test]
fn strings_round_trip_through_full_buffers() {
    let owned: Vec<Vec<u8>> = (0..300)
        .map(|index| {
            let byte = b'a' + u8::try_from(index % 26).unwrap();
            vec![byte; (index * 13) % 29]
        })
        .collect();
    let slices: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
    let section = encode_delta_length_byte_array(&slices);
    for values_size in [1, 7, 32, 200, 10_000] {
        for batch_row_count in [1, 17, 128, 300] {
            let strings = decode_all(&section, values_size, batch_row_count).unwrap();
            assert_eq!(
                strings, owned,
                "{values_size} bytes, {batch_row_count} rows"
            );
        }
    }
}

#[test]
fn a_skip_moves_past_the_values_bytes() {
    let owned: Vec<Vec<u8>> = (0..300).map(|index| vec![b'x'; index % 29]).collect();
    let slices: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
    let section = encode_delta_length_byte_array(&slices);
    for skip_count in [0_u32, 1, 31, 128, 250, 300] {
        let mut decoder = DeltaLengthByteArrayDecoder::new(&section).unwrap();
        decoder.skip(&section, skip_count).unwrap();
        let rest: Vec<u8> = owned[skip_count as usize..].concat();
        assert_eq!(decoder.value_size_left(&section), rest.len() as u64);
        let mut buffer = vec![0_u8; rest.len()];
        let row_count = 300 - skip_count as usize;
        let (outcome, _) = decode_rows(&mut decoder, &section, &mut buffer, row_count).unwrap();
        assert_eq!(outcome.rows as usize, row_count);
        assert_eq!(outcome.next_value_size, None);
        assert_eq!(buffer, rest, "skip {skip_count}");
        assert_eq!(decoder.size_read() as usize, section.len());
    }
}

#[test]
fn a_full_buffer_reports_the_size_left_in_the_section() {
    let section = encode_delta_length_byte_array(&[b"ab", b"cdef", b"ghijkl"]);
    let mut decoder = DeltaLengthByteArrayDecoder::new(&section).unwrap();
    let mut buffer = [0_u8; 3];
    let (outcome, _) = decode_rows(&mut decoder, &section, &mut buffer, 3).unwrap();
    assert_eq!(outcome.rows, 1);
    assert_eq!(outcome.next_value_size, Some(4));
    assert_eq!(decoder.value_size_left(&section), 10);
}

/// What reading `section`'s two or more values as byte arrays, skipping them, and
/// reading them as 16-byte decimals each return.
fn read_skip_and_convert(section: &[u8]) -> [Result<(), DeltaByteArrayError>; 3] {
    let new = || DeltaLengthByteArrayDecoder::new(section).unwrap();
    let mut buffer = [0_u8; 64];
    let mut decimals = [0_u8; 32];
    [
        decode_rows(&mut new(), section, &mut buffer, 2).map(|_| ()),
        new().skip(section, 2),
        new().decode_decimals_128(section, &mut decimals),
    ]
}

#[test]
fn negative_lengths_and_truncated_values_are_errors() {
    let mut negative = encode_i32_stream(&[3, -1, 2]);
    negative.extend_from_slice(b"abcde");
    let negative_length = Err(DeltaByteArrayError::NegativeLength { length: -1 });
    assert_eq!(read_skip_and_convert(&negative), [negative_length; 3]);

    // 6 bytes, and the lengths add up to 7.
    let mut truncated = encode_i32_stream(&[3, 4]);
    truncated.extend_from_slice(b"abcdef");
    let truncated_values = Err(DeltaByteArrayError::Truncated);
    assert_eq!(read_skip_and_convert(&truncated), [truncated_values; 3]);
}

#[test]
fn decimals_longer_than_their_output_are_errors() {
    let section = encode_delta_length_byte_array(&[&[1], &[1; 17], &[1; 33]]);
    let mut decimals = [0_u8; 96];
    assert_eq!(
        DeltaLengthByteArrayDecoder::new(&section)
            .unwrap()
            .decode_decimals_128(&section, &mut decimals[..32]),
        Err(DeltaByteArrayError::DecimalTooWide {
            value_size: 17,
            value_size_max: 16,
        })
    );
    assert_eq!(
        DeltaLengthByteArrayDecoder::new(&section)
            .unwrap()
            .decode_decimals_256(&section, &mut decimals),
        Err(DeltaByteArrayError::DecimalTooWide {
            value_size: 33,
            value_size_max: 32,
        })
    );
}

#[test]
fn decimals_convert_from_big_endian_values_of_any_length() {
    let section =
        encode_delta_length_byte_array(&[&[], &[0x01], &[0xFF], &[0x01, 0x02], &[0x80; 16]]);
    let mut decoder = DeltaLengthByteArrayDecoder::new(&section).unwrap();
    let mut decimals = [0_u8; 80];
    decoder
        .decode_decimals_128(&section, &mut decimals)
        .unwrap();
    let integers: Vec<i128> = decimals
        .as_chunks::<16>()
        .0
        .iter()
        .map(|decimal| i128::from_le_bytes(*decimal))
        .collect();
    assert_eq!(
        integers,
        [0, 1, -1, 0x0102, i128::from_be_bytes([0x80; 16])]
    );
    assert_eq!(decoder.size_read() as usize, section.len());
}

proptest::proptest! {
    #[test]
    fn random_strings_round_trip_at_any_buffer_and_batch_size(
        strings in proptest::collection::vec(
            proptest::collection::vec(proptest::prelude::any::<u8>(), 0..40),
            0..200,
        ),
        values_size in 1_usize..128,
        batch_row_count in 1_u32..160,
    ) {
        let slices: Vec<&[u8]> = strings.iter().map(Vec::as_slice).collect();
        let section = encode_delta_length_byte_array(&slices);
        let decoded_strings = decode_all(&section, values_size, batch_row_count).unwrap();
        proptest::prop_assert_eq!(decoded_strings, strings);
    }
}
