//! PLAIN `BOOLEAN` pages, hand-built: the size of a page's bits held to its rows, a
//! dictionary turned away, and the cap on a bitmap's rows.

use super::*;

/// Reads the one page of `chunk`, `value_count` booleans, in one call, returning the
/// values bitmap and the validity bitmap.
fn read_boolean_page(
    chunk: &[u8],
    value_count: u32,
    nullable: bool,
) -> Result<([u8; 4], [u8; 4]), ReadError> {
    let mut reader = boolean_reader(chunk.len(), u64::from(value_count), nullable);
    let mut values = [0xA5_u8; 4];
    let mut validity = [0xA5_u8; 4];
    let mut output = ColumnOutput::new(&mut values);
    if nullable {
        output = output.with_validity(&mut validity);
    }
    let progress = reader.read(
        ChunkBytes::new(chunk, 0),
        &mut Codecs::new(),
        &mut output,
        value_count,
    )?;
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
                offset: 0,
                source: PageError::ValuesSize {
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
            offset: 0,
            source: PageError::ValuesSize {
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
            offset: 0,
            source: PageError::ValuesSize {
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
        offset: 0,
        source: PageError::UnexpectedDictionary,
    };
    assert_eq!(read_boolean_page(&dictionary, 8, false), Err(unexpected));
    let mut skipper = boolean_reader(dictionary.len(), 8, false);
    assert_eq!(
        skipper.skip(ChunkBytes::new(&dictionary, 0), 8),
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
            offset: 0,
            source: PageError::EncodingNotAllowed {
                encoding: crate::metadata::Encoding::RleDictionary,
            },
        })
    );
}

#[test]
fn a_bitmap_output_is_capped_at_u32_max_rows() {
    let chunk = boolean_v2_page(8, &[0xFF]);
    let mut reader = boolean_reader(chunk.len(), 8, false);
    let mut values = [0_u8; 4];
    let mut output = ColumnOutput {
        values: &mut values,
        offsets: None,
        validity: None,
        row_count: u32::MAX - 1,
        null_count: 0,
        values_size: 0,
    };
    assert_eq!(
        reader.read(
            ChunkBytes::new(&chunk, 0),
            &mut Codecs::new(),
            &mut output,
            2
        ),
        Err(ReadError::OutputTooSmall {
            needed: (u64::from(u32::MAX) + 1) / 8,
            found: 4,
        })
    );
}
