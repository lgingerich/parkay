//! `PLAIN` and `RLE` `BOOLEAN` pages (plus V2 repetition-level framing), hand-built:
//! bit-size bounds, rejected dictionaries, RLE length prefix and stream-end checks,
//! malformed streams, and levels offset validation.

use parkay::errors::RleError;
use parkay::read::column::{Codecs, ColumnOutput, ReadError, ReadOptions, Stopped};
use parkay::types::Encoding;

use super::support::{
    CHUNK_OFFSET, ColumnSpec, LEVELS, V2HeaderSpec, dict_page_header, v2_encoded_page_header,
    v2_nullable_page_header, v2_page_header, v2_page_header_with_rep_levels, wrap_raw_chunk,
};

/// Reads the one page of `chunk`, `value_count` booleans, in one call, returning the
/// values bitmap and the validity bitmap.
fn read_boolean_page(
    chunk: &[u8],
    value_count: u32,
    nullable: bool,
) -> Result<([u8; 4], [u8; 4]), ReadError> {
    let raw = wrap_raw_chunk(
        chunk,
        u64::from(value_count),
        ColumnSpec::boolean().nullable(nullable),
    );
    let mut reader = raw.reader(ReadOptions::new());
    let mut values = [0xA5_u8; 4];
    let mut validity = [0xA5_u8; 4];
    let mut output = ColumnOutput::new(&mut values);
    if nullable {
        output = output.with_validity(&mut validity);
    }
    let progress = reader.read(raw.bytes(), &mut Codecs::new(), &mut output, value_count)?;
    assert_eq!(
        (progress.row_count(), progress.stopped()),
        (value_count, Stopped::Done)
    );
    assert_eq!(output.values_size(), u64::from(value_count.div_ceil(8)));
    Ok((values, validity))
}

/// A version 2 page of `value_count` required booleans stored as `body`.
fn boolean_v2_page(value_count: i32, body: &[u8]) -> Vec<u8> {
    let size = i32::try_from(body.len()).unwrap();
    let mut chunk = v2_page_header(value_count, size, size, false, None);
    chunk.extend_from_slice(body);
    chunk
}

#[test]
fn a_required_boolean_page_holds_exactly_its_bytes_of_bits() {
    let bits = [0b1010_1010, 0xFF, 0b1111_1011];
    let (values, _) = read_boolean_page(&boolean_v2_page(20, &bits), 20, false).unwrap();
    // The bits past the 20th row in the last byte written are cleared.
    assert_eq!(values, [0b1010_1010, 0xFF, 0b0000_1011, 0xA5]);
    for (body, found) in [(&bits[..2], 2), (&[0, 0, 0, 0][..], 4)] {
        assert_eq!(
            read_boolean_page(&boolean_v2_page(20, body), 20, false),
            Err(ReadError::Page {
                offset: CHUNK_OFFSET,
                source: parkay::read::column::PageReadError::ValuesSize {
                    values: 20,
                    expected: 3,
                    found,
                },
            })
        );
    }
}

#[test]
fn a_nullable_boolean_page_holds_no_more_than_its_values_bits() {
    // Ten rows in two bit-packed groups of levels, valid at rows 0, 2, 4, 6, and 8.
    let levels = [5_u8, 0x55, 0x01];
    let page = |values: &[u8]| {
        let size = i32::try_from(levels.len() + values.len()).unwrap();
        let mut chunk = v2_nullable_page_header(10, 5, 3, size, size, false, None);
        chunk.extend_from_slice(&levels);
        chunk.extend_from_slice(values);
        chunk
    };
    // The dense bits 0, 1, 1, 0, 1 go to rows 0, 2, 4, 6, 8; a null row's bit is 0.
    let (values, validity) = read_boolean_page(&page(&[0b1_0110]), 10, true).unwrap();
    assert_eq!(values[..2], [0b0001_0100, 0b0000_0001]);
    assert_eq!(validity[..2], [0x55, 0x01]);
    let size_error = |expected, found| {
        Err(ReadError::Page {
            offset: CHUNK_OFFSET,
            source: parkay::read::column::PageReadError::ValuesSize {
                values: 10,
                expected,
                found,
            },
        })
    };
    // A byte past the five values' one is found at the page's last row; more bytes
    // than ten values could take are found before any row is read; and a page with
    // no bytes for its values is truncated.
    assert_eq!(
        read_boolean_page(&page(&[0b1_0110, 0]), 10, true),
        size_error(1, 2)
    );
    assert_eq!(
        read_boolean_page(&page(&[0b1_0110, 0, 0]), 10, true),
        size_error(2, 3)
    );
    assert_eq!(read_boolean_page(&page(&[]), 10, true), size_error(1, 0));
    // An all-null page stores no values.
    let all_null_levels = [20_u8, 0];
    let mut all_null = v2_nullable_page_header(10, 10, 2, 3, 3, false, None);
    all_null.extend_from_slice(&all_null_levels);
    all_null.push(0xFF);
    assert_eq!(
        read_boolean_page(&all_null, 10, true),
        Err(ReadError::Page {
            offset: CHUNK_OFFSET,
            source: parkay::read::column::PageReadError::ValuesSize {
                values: 0,
                expected: 0,
                found: 1,
            },
        })
    );
}

#[test]
fn a_dictionary_in_a_boolean_chunk_is_an_error() {
    let mut dictionary = dict_page_header(1, 1, 1, 0, None);
    dictionary.push(1);
    dictionary.extend_from_slice(&boolean_v2_page(8, &[0xFF]));
    let unexpected = ReadError::Page {
        offset: CHUNK_OFFSET,
        source: parkay::read::column::PageReadError::UnexpectedDictionary,
    };
    assert_eq!(read_boolean_page(&dictionary, 8, false), Err(unexpected));
    let raw = wrap_raw_chunk(&dictionary, 8, ColumnSpec::boolean());
    let mut skipper = raw.reader(ReadOptions::new());
    assert_eq!(
        skipper.skip(raw.bytes(), &mut Codecs::new(), 8),
        Err(unexpected)
    );

    // Nor does the format allow a dictionary-encoded data page in a chunk of bits.
    let mut encoded = v2_encoded_page_header(&V2HeaderSpec {
        value_count: 8,
        null_count: 0,
        def_levels_size: 0,
        encoding: 8, // RLE_DICTIONARY
        uncompressed_size: 3,
        compressed_size: 3,
        is_compressed: false,
        crc: None,
    });
    encoded.extend_from_slice(&[0, 16, 0]);
    assert_eq!(
        read_boolean_page(&encoded, 8, false),
        Err(ReadError::Page {
            offset: CHUNK_OFFSET,
            source: parkay::read::column::PageReadError::EncodingNotAllowed {
                encoding: Encoding::RleDictionary,
            },
        })
    );
}

/// `RLE` in `parquet.thrift`.
const RLE: i32 = 3;

/// `stream` behind its 4-byte length.
fn with_length(stream: &[u8]) -> Vec<u8> {
    let mut values = u32::try_from(stream.len()).unwrap().to_le_bytes().to_vec();
    values.extend_from_slice(stream);
    values
}

/// A version 2 page of `value_count` rows, `null_count` of them null, whose
/// `rep_levels_size` bytes of repetition levels are zeros, whose definition levels are
/// `levels`, and whose values section is `values`, all stored as they are.
fn rle_v2_page(
    value_count: i32,
    null_count: i32,
    rep_levels_size: i32,
    levels: &[u8],
    values: &[u8],
) -> Vec<u8> {
    let rep_levels = vec![0_u8; usize::try_from(rep_levels_size).unwrap()];
    let size = i32::try_from(rep_levels.len() + levels.len() + values.len()).unwrap();
    let spec = V2HeaderSpec {
        value_count,
        null_count,
        def_levels_size: i32::try_from(levels.len()).unwrap(),
        encoding: RLE,
        uncompressed_size: size,
        compressed_size: size,
        is_compressed: false,
        crc: None,
    };
    let mut chunk = v2_page_header_with_rep_levels(&spec, rep_levels_size);
    chunk.extend_from_slice(&rep_levels);
    chunk.extend_from_slice(levels);
    chunk.extend_from_slice(values);
    chunk
}

/// Writes 3 prefix rows into `output` using a valid 3-row PLAIN boolean chunk so the
/// subsequent read starts at bit offset 3 through the public API.
fn prime_three_boolean_rows(output: &mut ColumnOutput<'_, '_>, codecs: &mut Codecs) {
    let mut prefix = v2_page_header(3, 1, 1, false, None);
    prefix.push(0b101);
    let raw = wrap_raw_chunk(&prefix, 3, ColumnSpec::boolean());
    let mut reader = raw.reader(ReadOptions::new());
    let progress = reader.read(raw.bytes(), codecs, output, 3).unwrap();
    assert_eq!(progress.row_count(), 3);
}

/// Reads the one page of `chunk`, `value_count` booleans, skipping `skip` rows first and
/// then reading in batches of `batch` into one output at bit offset 3: one entry per row
/// read.
fn read_rle(
    chunk: &[u8],
    value_count: u32,
    nullable: bool,
    skip: u32,
    batch: u32,
) -> Result<Vec<Option<bool>>, ReadError> {
    let raw = wrap_raw_chunk(
        chunk,
        u64::from(value_count),
        ColumnSpec::boolean().nullable(nullable),
    );
    let mut reader = raw.reader(ReadOptions::new());
    let bytes = raw.bytes();
    assert_eq!(
        reader.skip(bytes, &mut Codecs::new(), skip)?.row_count(),
        skip
    );
    let row_count = value_count - skip;
    let offset = 3;
    let mut values = vec![0xA5_u8; (row_count as usize + offset).div_ceil(8)];
    let mut validity = vec![0xA5_u8; values.len()];
    let mut output = ColumnOutput::new(&mut values);
    if nullable {
        output = output.with_validity(&mut validity);
    }
    let mut codecs = Codecs::new();
    prime_three_boolean_rows(&mut output, &mut codecs);
    while output.row_count() - 3 < row_count {
        let asked = batch.min(row_count + 3 - output.row_count());
        let progress = reader.read(bytes, &mut codecs, &mut output, asked)?;
        assert_eq!(progress.row_count(), asked);
    }
    let bit = |bitmap: &[u8], row: usize| (bitmap[row / 8] >> (row % 8)) & 1 == 1;
    Ok((offset..offset + row_count as usize)
        .map(|row| (!nullable || bit(&validity, row)).then(|| bit(&values, row)))
        .collect())
}

const fn rle_error(source: RleError) -> ReadError {
    ReadError::Page {
        offset: CHUNK_OFFSET,
        source: parkay::read::column::PageReadError::Rle(source),
    }
}

/// Ten values: a bit-packed run of eight, then a repeated run of two `true`s.
const TEN_VALUES: [u8; 4] = [3, 0b1001_0110, 4, 1];

/// [`TEN_VALUES`] as rows.
fn ten_rows() -> Vec<bool> {
    let mut rows: Vec<bool> = (0..8).map(|bit| (0b1001_0110 >> bit) & 1 == 1).collect();
    rows.extend([true, true]);
    rows
}

#[test]
fn rle_pages_read_and_skip_from_any_row() {
    // Five dense values for the nullable page: a repeated run of three `false`s, then a
    // bit-packed run padded to eight (`true`, `true`).
    let dense = [6_u8, 0, 3, 0b0000_0011];
    let dense_rows = [false, false, false, true, true];
    for rep_levels_size in [0, 2] {
        let required = rle_v2_page(10, 0, rep_levels_size, &[], &with_length(&TEN_VALUES));
        let nullable = rle_v2_page(10, 5, rep_levels_size, &LEVELS, &with_length(&dense));
        let nullable_rows: Vec<Option<bool>> = (0..10)
            .map(|row| (row % 2 == 0).then(|| dense_rows[row / 2]))
            .collect();
        for skip in [0, 1, 4, 9] {
            for batch in [1, 3, 10] {
                let label =
                    format!("repetition bytes {rep_levels_size}, skip {skip}, batch {batch}");
                let expected: Vec<Option<bool>> = ten_rows()[skip as usize..]
                    .iter()
                    .copied()
                    .map(Some)
                    .collect();
                // A required column's page must store no level bytes at all.
                let required_rows = if rep_levels_size == 0 {
                    Ok(expected)
                } else {
                    Err(ReadError::Page {
                        offset: CHUNK_OFFSET,
                        source: parkay::read::column::PageReadError::LevelsInvalid,
                    })
                };
                assert_eq!(
                    read_rle(&required, 10, false, skip, batch),
                    required_rows,
                    "{label}"
                );
                assert_eq!(
                    read_rle(&nullable, 10, true, skip, batch).unwrap(),
                    nullable_rows[skip as usize..],
                    "{label}"
                );
            }
        }
    }
}

#[test]
fn a_page_of_nulls_stores_no_stream_or_an_empty_one() {
    let all_null = [20_u8, 0];
    for values in [&[][..], &[0, 0, 0, 0]] {
        let page = rle_v2_page(10, 10, 0, &all_null, values);
        assert_eq!(
            read_rle(&page, 10, true, 0, 4),
            Ok(vec![None; 10]),
            "{values:?}"
        );
    }
    // Levels that are a bit-packed run of zeros do not say the page is all nulls until
    // they are read: such a page must store the empty stream.
    let packed_nulls = [5_u8, 0, 0];
    let empty_stream = rle_v2_page(10, 10, 0, &packed_nulls, &[0, 0, 0, 0]);
    assert_eq!(read_rle(&empty_stream, 10, true, 0, 4), Ok(vec![None; 10]));
    let no_stream = rle_v2_page(10, 10, 0, &packed_nulls, &[]);
    assert_eq!(
        read_rle(&no_stream, 10, true, 0, 4),
        Err(ReadError::Page {
            offset: CHUNK_OFFSET,
            source: parkay::read::column::PageReadError::ValuesSize {
                values: 10,
                expected: 4,
                found: 0,
            },
        })
    );
    // A stream that holds anything, or a section that is not an empty stream's length.
    let size_error = |expected, found| ReadError::Page {
        offset: CHUNK_OFFSET,
        source: parkay::read::column::PageReadError::ValuesSize {
            values: 10,
            expected,
            found,
        },
    };
    for (values, error) in [
        (&[0_u8, 0, 0][..], size_error(4, 3)),
        (&[1, 0, 0, 0, 2], size_error(4, 5)),
    ] {
        let page = rle_v2_page(10, 10, 0, &all_null, values);
        assert_eq!(read_rle(&page, 10, true, 0, 10), Err(error), "{values:?}");
    }
    // A length of a stream the page's levels never read is found to follow nothing.
    let page = rle_v2_page(10, 10, 0, &all_null, &[1, 0, 0, 0]);
    assert_eq!(
        read_rle(&page, 10, true, 0, 10),
        Err(ReadError::Page {
            offset: CHUNK_OFFSET,
            source: parkay::read::column::PageReadError::ValuesSize {
                values: 10,
                expected: 5,
                found: 4,
            },
        })
    );
}

#[test]
fn the_length_prefix_is_the_rest_of_the_section() {
    let size_error = |expected, found| ReadError::Page {
        offset: CHUNK_OFFSET,
        source: parkay::read::column::PageReadError::ValuesSize {
            values: 10,
            expected,
            found,
        },
    };
    let mut longer = with_length(&TEN_VALUES);
    longer[0] = 5;
    let mut shorter = with_length(&TEN_VALUES);
    shorter[0] = 3;
    let cases = [
        // Too short for the length: found from the header, before any row is read.
        (vec![4_u8, 0, 0], size_error(4, 3)),
        (vec![], size_error(4, 0)),
        // A length that is not the rest of the section, either way.
        (longer, size_error(9, 8)),
        (shorter, size_error(7, 8)),
    ];
    for (values, error) in cases {
        let page = rle_v2_page(10, 0, 0, &[], &values);
        assert_eq!(read_rle(&page, 10, false, 0, 10), Err(error), "{values:?}");
        // A skip of part of the page prepares it too, at the read after it.
        assert_eq!(read_rle(&page, 10, false, 4, 10), Err(error), "{values:?}");
    }
}

#[test]
fn the_run_of_the_last_value_ends_the_stream() {
    // A repeated run longer than the page needs, and a bit-packed run's padding, are
    // left over and accepted.
    let long_run = rle_v2_page(10, 0, 0, &[], &with_length(&[40, 1]));
    assert_eq!(
        read_rle(&long_run, 10, false, 0, 10),
        Ok(vec![Some(true); 10])
    );
    let padded = rle_v2_page(10, 0, 0, &[], &with_length(&[5, 0xFF, 0x03]));
    assert_eq!(
        read_rle(&padded, 10, false, 0, 10),
        Ok(vec![Some(true); 10])
    );
    // A byte after that run, a whole run after it, or a zero header after it is an
    // error at the page's last row, whether it was read or skipped to.
    for trailing in [&[0_u8][..], &[4, 1], &[0, 0]] {
        let mut stream = TEN_VALUES.to_vec();
        stream.extend_from_slice(trailing);
        let trailing_page = rle_v2_page(10, 0, 0, &[], &with_length(&stream));
        let section = u32::try_from(stream.len() + 4).unwrap();
        let error = ReadError::Page {
            offset: CHUNK_OFFSET,
            source: parkay::read::column::PageReadError::ValuesSize {
                values: 10,
                expected: 8,
                found: section,
            },
        };
        let read = read_rle(&trailing_page, 10, false, 0, 10);
        assert_eq!(read, Err(error), "{trailing:?}");
        let skipped = read_rle(&trailing_page, 10, false, 9, 1);
        assert_eq!(skipped, Err(error), "{trailing:?}");
    }
    // A bit-packed run that claims more groups than the stream holds bytes for: its
    // values are found, its end is not.
    let short_run = [5_u8, 0xFF];
    let eight_values = rle_v2_page(8, 0, 0, &[], &with_length(&short_run));
    assert_eq!(
        read_rle(&eight_values, 8, false, 0, 8),
        Err(ReadError::Page {
            offset: CHUNK_OFFSET,
            source: parkay::read::column::PageReadError::ValuesSize {
                values: 8,
                expected: 7,
                found: 6,
            },
        })
    );
    // A ninth value is not in the stream at all.
    let nine_values = rle_v2_page(9, 0, 0, &[], &with_length(&short_run));
    assert_eq!(
        read_rle(&nine_values, 9, false, 0, 9),
        Err(rle_error(RleError::UnexpectedEof))
    );
}

#[test]
fn malformed_streams_are_rle_errors() {
    let cases = [
        // Ends inside the first bit-packed run.
        (vec![3_u8], RleError::UnexpectedEof),
        // A zero header ends the values, before the tenth.
        (vec![18, 1, 0, 4, 1], RleError::UnexpectedEof),
        // A repeated value above 1.
        (vec![20, 2], RleError::ValueOutOfRange { value: 2, max: 1 }),
        // A header longer than 32 bits.
        (vec![0x80, 0x80, 0x80, 0x80, 0x10], RleError::HeaderOverflow),
    ];
    for (stream, error) in cases {
        let page = rle_v2_page(10, 0, 0, &[], &with_length(&stream));
        assert_eq!(
            read_rle(&page, 10, false, 0, 10),
            Err(rle_error(error)),
            "{stream:?}"
        );
        assert_eq!(
            read_rle(&page, 10, false, 4, 3),
            Err(rle_error(error)),
            "{stream:?}"
        );
    }
}

#[test]
fn repetition_level_bytes_must_fit_the_page() {
    let levels_invalid = ReadError::Page {
        offset: CHUNK_OFFSET,
        source: parkay::read::column::PageReadError::LevelsInvalid,
    };
    let values = with_length(&TEN_VALUES);
    let size = i32::try_from(values.len()).unwrap();
    let size_u32 = u32::try_from(values.len()).unwrap();
    for nullable in [false, true] {
        let null_count = 0;
        // Repetition levels larger than the page, alone or with the definition levels.
        for (rep_levels_size, def_levels_size) in [(size + 1, 0), (size, 1), (i32::MAX, 2)] {
            let spec = V2HeaderSpec {
                value_count: 10,
                null_count,
                def_levels_size,
                encoding: RLE,
                uncompressed_size: size,
                compressed_size: size,
                is_compressed: false,
                crc: None,
            };
            let mut page = v2_page_header_with_rep_levels(&spec, rep_levels_size);
            page.extend_from_slice(&values);
            let raw = wrap_raw_chunk(&page, 10, ColumnSpec::boolean().nullable(nullable));
            let mut reader = raw.reader(ReadOptions::new());
            let skipped = reader.skip(raw.bytes(), &mut Codecs::new(), 10);
            let label = format!("nullable {nullable}, sizes {rep_levels_size}, {def_levels_size}");
            let expected = ReadError::Page {
                offset: CHUNK_OFFSET,
                source: parkay::read::column::PageReadError::Framing(
                    parkay::errors::PageError::LevelsTruncated {
                        needed: u64::try_from(rep_levels_size).unwrap()
                            + u64::try_from(def_levels_size).unwrap(),
                        found: size_u32,
                    },
                ),
            };
            assert_eq!(
                skipped.map(|progress| progress.row_count()),
                Err(expected),
                "{label}"
            );
        }
    }
    // A required column's page still has no definition levels.
    let required = rle_v2_page(10, 0, 2, &[2, 1], &values);
    assert_eq!(read_rle(&required, 10, false, 0, 10), Err(levels_invalid));
}
