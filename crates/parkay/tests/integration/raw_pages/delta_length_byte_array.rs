//! `DELTA_LENGTH_BYTE_ARRAY` pages, hand-built: reads and skips from any row,
//! `OutputFull` resumption and its hint, UTF-8 validation, `BIT_PACKED` levels, decimal
//! conversion, the stream's count and end held to the page, malformed streams, and the
//! chunks that do not allow the encoding.

use parkay::errors::{DeltaByteArrayError, DeltaError};
use parkay::read::column::{Codecs, ColumnOutput, ReadError, ReadOptions, Stopped};
use parkay::types::Encoding;

use super::support::{
    ByteArrayRead, CHUNK_OFFSET, ColumnSpec, LEVELS, dict_page_header,
    encode_delta_length_byte_array, encode_i32_stream, read_byte_arrays, v1_bit_packed_page,
    v2_values_page, wrap_raw_chunk, write_uleb128, write_zigzag,
};

/// `DELTA_LENGTH_BYTE_ARRAY` in `parquet.thrift`.
const DELTA_LENGTH_BYTE_ARRAY: i32 = 6;

/// A version 2 `DELTA_LENGTH_BYTE_ARRAY` page of `value_count` rows, `null_count` of them
/// null, whose levels are `levels` and whose values section is `section`.
fn dlba_page(value_count: i32, null_count: i32, levels: &[u8], section: &[u8]) -> Vec<u8> {
    v2_values_page(
        value_count,
        null_count,
        DELTA_LENGTH_BYTE_ARRAY,
        levels,
        section,
    )
}

/// Reads with `values_size` bytes of values in batches of `batch_row_count`, after
/// skipping `skip_count` rows.
const fn read(
    nullable: bool,
    skip_count: u32,
    batch_row_count: u32,
    values_size: usize,
) -> ByteArrayRead {
    ByteArrayRead {
        nullable,
        validate_utf8: true,
        skip_count,
        batch_row_count,
        values_size,
    }
}

#[test]
fn pages_read_and_skip_from_any_row_and_buffer_size() {
    let required_values: [&[u8]; 10] = [
        b"",
        b"a",
        b"hello",
        b"world!",
        b"",
        b"0123456789abcdef",
        b"x",
        b"caf\xc3\xa9",
        b"tail",
        b"end",
    ];
    let dense_values: [&[u8]; 5] = [b"zero", b"", b"four", b"six_longer", b"eight"];
    let required = dlba_page(
        10,
        0,
        &[],
        &encode_delta_length_byte_array(&required_values),
    );
    let nullable = dlba_page(
        10,
        5,
        &LEVELS,
        &encode_delta_length_byte_array(&dense_values),
    );
    let required_expected: Vec<Option<Vec<u8>>> = required_values
        .iter()
        .map(|value| Some(value.to_vec()))
        .collect();
    let nullable_expected: Vec<Option<Vec<u8>>> = (0..10)
        .map(|row| (row % 2 == 0).then(|| dense_values[row / 2].to_vec()))
        .collect();
    for skip_count in [0, 1, 4, 9] {
        for batch_row_count in [1, 3, 10] {
            for values_size in [1, 7, 64] {
                let label = format!("skip {skip_count}, batch {batch_row_count}, {values_size}");
                assert_eq!(
                    read_byte_arrays(
                        &required,
                        10,
                        read(false, skip_count, batch_row_count, values_size)
                    )
                    .unwrap(),
                    required_expected[skip_count as usize..],
                    "required {label}"
                );
                assert_eq!(
                    read_byte_arrays(
                        &nullable,
                        10,
                        read(true, skip_count, batch_row_count, values_size)
                    )
                    .unwrap(),
                    nullable_expected[skip_count as usize..],
                    "nullable {label}"
                );
            }
        }
    }
}

#[test]
fn a_full_buffer_asks_for_the_bytes_left_in_the_page() {
    let values: [&[u8]; 4] = [b"ab", b"cdef", b"ghi", b"jklmn"];
    let page = dlba_page(4, 0, &[], &encode_delta_length_byte_array(&values));
    let raw = wrap_raw_chunk(&page, 4, ColumnSpec::byte_array());
    let mut reader = raw.reader(ReadOptions::new());
    let mut buffer = [0_u8; 4];
    let mut offsets = [0_u8; 20];
    let mut output = ColumnOutput::new(&mut buffer).with_offsets(&mut offsets);
    let progress = reader
        .read(raw.bytes(), &mut Codecs::new(), &mut output, 4)
        .unwrap();
    assert_eq!(progress.row_count(), 1);
    assert_eq!(
        progress.stopped(),
        Stopped::OutputFull {
            buffer: parkay::read::column::OutputBuffer::Values,
            needed: 12,
        }
    );
}

#[test]
fn bit_packed_levels_decode() {
    // 8 rows, valid at rows 0, 2, 5, and 7: most significant bit first, 0b1010_0101.
    let dense: [&[u8]; 4] = [b"r0", b"r2", b"r5_long", b""];
    let mut body = vec![0xA5];
    body.extend_from_slice(&encode_delta_length_byte_array(&dense));
    let page = v1_bit_packed_page(8, DELTA_LENGTH_BYTE_ARRAY, &body, false);
    let expected = [
        Some(b"r0".to_vec()),
        None,
        Some(b"r2".to_vec()),
        None,
        None,
        Some(b"r5_long".to_vec()),
        None,
        Some(b"".to_vec()),
    ];
    for skip_count in [0, 2, 5] {
        for values_size in [2, 32] {
            assert_eq!(
                read_byte_arrays(&page, 8, read(true, skip_count, 3, values_size)).unwrap(),
                expected[skip_count as usize..],
                "skip {skip_count}, {values_size} bytes"
            );
        }
    }
}

#[test]
fn the_value_count_and_section_end_are_held_to_the_page() {
    let values: [&[u8]; 6] = [b"a", b"bb", b"ccc", b"dddd", b"e", b"ff"];
    let count_error = |value_count, read| {
        Err(ReadError::Page {
            offset: CHUNK_OFFSET,
            source: parkay::read::column::PageReadError::Delta(DeltaError::ValueCount {
                value_count,
                read,
            }),
        })
    };
    // A required page's count, checked when it is prepared.
    let short = dlba_page(6, 0, &[], &encode_delta_length_byte_array(&values[..5]));
    assert_eq!(
        read_byte_arrays(&short, 6, read(false, 0, 6, 64)),
        count_error(5, 6)
    );
    let long = dlba_page(5, 0, &[], &encode_delta_length_byte_array(&values));
    assert_eq!(
        read_byte_arrays(&long, 5, read(false, 0, 5, 64)),
        count_error(6, 5)
    );

    // 5 valid rows, and 6 values: found at the page's end.
    let six = dlba_page(10, 5, &LEVELS, &encode_delta_length_byte_array(&values));
    for (skip_count, batch_row_count) in [(0, 10), (0, 3), (9, 1)] {
        assert_eq!(
            read_byte_arrays(&six, 10, read(true, skip_count, batch_row_count, 64)),
            count_error(6, 5)
        );
    }
    // 5 valid rows, and 4 values: found at the fifth.
    let four = dlba_page(
        10,
        5,
        &LEVELS,
        &encode_delta_length_byte_array(&values[..4]),
    );
    assert_eq!(
        read_byte_arrays(&four, 10, read(true, 0, 10, 64)),
        count_error(4, 5)
    );
    assert_eq!(
        read_byte_arrays(&four, 10, read(true, 9, 1, 64)),
        count_error(4, 5)
    );

    // A page of nulls may store an empty section, or a lengths header of no values.
    let all_null_empty = dlba_page(10, 10, &[20, 0], &[]);
    assert_eq!(
        read_byte_arrays(&all_null_empty, 10, read(true, 0, 10, 16)),
        Ok(vec![None; 10])
    );
    let all_null_header = dlba_page(10, 10, &[20, 0], &encode_delta_length_byte_array(&[]));
    assert_eq!(
        read_byte_arrays(&all_null_header, 10, read(true, 3, 4, 16)),
        Ok(vec![None; 7])
    );
    let all_null_one = dlba_page(10, 10, &[20, 0], &encode_delta_length_byte_array(&[b"x"]));
    assert_eq!(
        read_byte_arrays(&all_null_one, 10, read(true, 0, 10, 16)),
        count_error(1, 0)
    );

    // A value byte after the last value's, found at the page's end.
    let mut section = encode_delta_length_byte_array(&values[..2]);
    let size_read = section.len() as u64;
    section.push(0x99);
    let trailing = dlba_page(2, 0, &[], &section);
    let size_error = Err(ReadError::Page {
        offset: CHUNK_OFFSET,
        source: parkay::read::column::PageReadError::ValuesSize {
            values: 2,
            expected: size_read,
            found: u32::try_from(section.len()).unwrap(),
        },
    });
    assert_eq!(
        read_byte_arrays(&trailing, 2, read(false, 0, 2, 64)),
        size_error
    );
    assert_eq!(
        read_byte_arrays(&trailing, 2, read(false, 1, 1, 64)),
        size_error
    );
}

#[test]
fn malformed_sections_and_invalid_utf8_are_errors() {
    let values_error = |source| {
        Err(ReadError::Page {
            offset: CHUNK_OFFSET,
            source: parkay::read::column::PageReadError::DeltaByteArray(source),
        })
    };
    // A negative length, read and skipped.
    let mut negative = encode_i32_stream(&[2, -3, 1]);
    negative.extend_from_slice(b"abc");
    let negative_page = dlba_page(3, 0, &[], &negative);
    let negative_error = values_error(DeltaByteArrayError::NegativeLength { length: -3 });
    assert_eq!(
        read_byte_arrays(&negative_page, 3, read(false, 0, 3, 64)),
        negative_error
    );
    assert_eq!(
        read_byte_arrays(&negative_page, 3, read(false, 2, 1, 64)),
        negative_error
    );

    // 5 value bytes, and the lengths add up to 7: read and skipped.
    let mut truncated = encode_i32_stream(&[3, 4]);
    truncated.extend_from_slice(b"abcde");
    let truncated_page = dlba_page(2, 0, &[], &truncated);
    let truncated_error = values_error(DeltaByteArrayError::Truncated);
    assert_eq!(
        read_byte_arrays(&truncated_page, 2, read(false, 0, 2, 64)),
        truncated_error
    );
    assert_eq!(
        read_byte_arrays(&truncated_page, 2, read(false, 1, 1, 64)),
        truncated_error
    );

    // A lengths header of a block shape the format does not allow.
    let mut bad_header = Vec::new();
    for value in [128, 8, 2] {
        write_uleb128(&mut bad_header, value);
    }
    write_zigzag(&mut bad_header, 1);
    let bad_shape = dlba_page(2, 0, &[], &bad_header);
    assert_eq!(
        read_byte_arrays(&bad_shape, 2, read(false, 0, 2, 64)),
        Err(ReadError::Page {
            offset: CHUNK_OFFSET,
            source: parkay::read::column::PageReadError::Delta(DeltaError::InvalidBlockShape {
                block_size: 128,
                miniblock_count: 8,
            }),
        })
    );

    // Invalid UTF-8, turned away when asked to be.
    let bad_utf8 = dlba_page(
        2,
        0,
        &[],
        &encode_delta_length_byte_array(&[b"ok", &[0xFF, 0xFE]]),
    );
    assert_eq!(
        read_byte_arrays(&bad_utf8, 2, read(false, 0, 2, 64)),
        Err(ReadError::Page {
            offset: CHUNK_OFFSET,
            source: parkay::read::column::PageReadError::InvalidUtf8,
        })
    );
    let unvalidated = ByteArrayRead {
        validate_utf8: false,
        ..read(false, 0, 2, 64)
    };
    assert_eq!(
        read_byte_arrays(&bad_utf8, 2, unvalidated),
        Ok(vec![Some(b"ok".to_vec()), Some(vec![0xFF, 0xFE])])
    );
}

/// Reads the one decimal page of `page`, `row_count` rows, into 16-byte integers.
fn read_decimals(
    page: &[u8],
    row_count: u32,
    nullable: bool,
) -> Result<Vec<Option<i128>>, ReadError> {
    let raw = wrap_raw_chunk(
        page,
        u64::from(row_count),
        ColumnSpec::decimal_byte_array(18).nullable(nullable),
    );
    let mut reader = raw.reader(ReadOptions::new());
    let mut values = vec![0_u8; row_count as usize * 16];
    let mut validity = vec![0_u8; (row_count as usize).div_ceil(8)];
    let mut output = ColumnOutput::new(&mut values);
    if nullable {
        output = output.with_validity(&mut validity);
    }
    reader.read(raw.bytes(), &mut Codecs::new(), &mut output, row_count)?;
    Ok(values
        .as_chunks::<16>()
        .0
        .iter()
        .enumerate()
        .map(|(row, value)| {
            let valid = !nullable || (validity[row / 8] >> (row % 8)) & 1 == 1;
            valid.then(|| i128::from_le_bytes(*value))
        })
        .collect())
}

#[test]
fn decimals_convert_and_one_too_wide_is_an_error() {
    let values: [&[u8]; 5] = [b"", &[0x01], &[0xFF], &[0x01, 0x02], &[0xFE, 0xFE]];
    let page = dlba_page(10, 5, &LEVELS, &encode_delta_length_byte_array(&values));
    let expected: Vec<Option<i128>> = [0, 1, -1, 258, -258]
        .into_iter()
        .flat_map(|value| [Some(value), None])
        .collect();
    assert_eq!(read_decimals(&page, 10, true), Ok(expected));

    let wide = dlba_page(1, 0, &[], &encode_delta_length_byte_array(&[&[0x01; 17]]));
    assert_eq!(
        read_decimals(&wide, 1, false),
        Err(ReadError::Page {
            offset: CHUNK_OFFSET,
            source: parkay::read::column::PageReadError::DecimalTooWide {
                value_size: 17,
                value_size_max: 16,
            },
        })
    );
    let mut truncated = encode_i32_stream(&[2, 4]);
    truncated.extend_from_slice(&[0x01, 0x02, 0x03]);
    let truncated_page = dlba_page(2, 0, &[], &truncated);
    assert_eq!(
        read_decimals(&truncated_page, 2, false),
        Err(ReadError::Page {
            offset: CHUNK_OFFSET,
            source: parkay::read::column::PageReadError::DeltaByteArray(
                DeltaByteArrayError::Truncated
            ),
        })
    );
}

#[test]
fn a_page_in_a_chunk_not_of_byte_arrays_or_read_as_codes_is_an_error() {
    let not_allowed = ReadError::Page {
        offset: CHUNK_OFFSET,
        source: parkay::read::column::PageReadError::EncodingNotAllowed {
            encoding: Encoding::DeltaLengthByteArray,
        },
    };
    let page = dlba_page(2, 0, &[], &encode_delta_length_byte_array(&[b"ab", b"cd"]));
    let cases = [
        ColumnSpec::boolean(),
        ColumnSpec::int96(),
        ColumnSpec::decimal_fixed(8, 18),
        ColumnSpec::int32(),
        ColumnSpec::int64(),
        ColumnSpec::fixed(16),
    ];
    for spec in cases {
        let raw = wrap_raw_chunk(&page, 2, spec);
        let mut reader = raw.reader(ReadOptions::new());
        let mut values = [0_u8; 32];
        let mut output = ColumnOutput::new(&mut values);
        assert_eq!(
            reader.read(raw.bytes(), &mut Codecs::new(), &mut output, 2),
            Err(not_allowed),
            "{spec:?}"
        );
        let mut skipper = raw.reader(ReadOptions::new());
        assert_eq!(
            skipper.skip(raw.bytes(), &mut Codecs::new(), 2),
            Err(not_allowed),
            "{spec:?}"
        );
    }

    // A chunk read as dictionary codes turns away a page that is not dictionary-encoded.
    let mut chunk = dict_page_header(1, 6, 6, 0, None);
    chunk.extend_from_slice(&2_u32.to_le_bytes());
    chunk.extend_from_slice(b"hi");
    let page_offset = CHUNK_OFFSET + chunk.len() as u64;
    chunk.extend_from_slice(&page);
    let raw = wrap_raw_chunk(&chunk, 2, ColumnSpec::byte_array().all_dictionary(true));
    let mut reader = raw.reader(ReadOptions::new().with_dictionary_codes(true));
    let mut codecs = Codecs::new();
    let mut dictionary_values = [0_u8; 8];
    let mut dictionary_offsets = [0_u8; 8];
    let mut dictionary_output =
        ColumnOutput::new(&mut dictionary_values).with_offsets(&mut dictionary_offsets);
    reader
        .read_dictionary(raw.bytes(), &mut codecs, &mut dictionary_output)
        .unwrap();
    let mut code_rows = [0_u8; 2];
    assert_eq!(
        reader.read(
            raw.bytes(),
            &mut codecs,
            &mut ColumnOutput::new(&mut code_rows),
            2
        ),
        Err(ReadError::Page {
            offset: page_offset,
            source: parkay::read::column::PageReadError::DictionaryFallback,
        })
    );
}
