//! `BYTE_STREAM_SPLIT` pages, hand-built: reads and skips from any row, the streams held
//! to the page's values, the chunks that do not allow the encoding, and split decimals.

use parkay::column::{Codecs, ColumnOutput, ReadError, ReadOptions};
use parkay::metadata::Encoding;

use super::support::{
    CHUNK_OFFSET, ColumnSpec, LEVELS, dict_page_header, v2_values_page, wrap_raw_chunk,
};

/// `values` as `BYTE_STREAM_SPLIT` streams: byte `j` of every value, for each `j`.
fn split_streams(values: &[i32]) -> Vec<u8> {
    (0..4)
        .flat_map(|byte| values.iter().map(move |value| value.to_le_bytes()[byte]))
        .collect()
}

/// A version 2 page of `value_count` rows, `null_count` of them null, whose levels are
/// `levels` and whose values are `values` in `BYTE_STREAM_SPLIT`, stored as they are.
fn split_v2_page(value_count: i32, null_count: i32, levels: &[u8], values: &[u8]) -> Vec<u8> {
    v2_values_page(value_count, null_count, 9, levels, values)
}

/// Reads the one `INT32` page of `chunk`, `value_count` rows, skipping `skip` rows first,
/// then reading in batches of `batch` into one output: one entry per row read.
fn read_split_int32(
    chunk: &[u8],
    value_count: u32,
    nullable: bool,
    skip: u32,
    batch: u32,
) -> Result<Vec<Option<i32>>, ReadError> {
    let raw = wrap_raw_chunk(
        chunk,
        u64::from(value_count),
        ColumnSpec::int32().nullable(nullable),
    );
    let mut reader = raw.reader(ReadOptions::new());
    let bytes = raw.bytes();
    assert_eq!(reader.skip(bytes, skip)?.row_count(), skip);
    let row_count = value_count - skip;
    let mut values = vec![0xA5_u8; row_count as usize * 4];
    let mut validity = vec![0xA5_u8; (row_count as usize).div_ceil(8)];
    let mut output = ColumnOutput::new(&mut values);
    if nullable {
        output = output.with_validity(&mut validity);
    }
    let mut codecs = Codecs::new();
    while output.row_count() < row_count {
        let asked = batch.min(row_count - output.row_count());
        let progress = reader.read(bytes, &mut codecs, &mut output, asked)?;
        assert_eq!(progress.row_count(), asked);
    }
    Ok((0..row_count as usize)
        .map(|row| {
            let valid = !nullable || (validity[row / 8] >> (row % 8)) & 1 == 1;
            let value = i32::from_le_bytes(values[row * 4..row * 4 + 4].try_into().unwrap());
            valid.then_some(value)
        })
        .collect())
}

#[test]
fn split_pages_read_and_skip_from_any_row() {
    let values: Vec<i32> = (0..10).map(|index| index * 0x0102_0304 - 7).collect();
    let required = split_v2_page(10, 0, &[], &split_streams(&values));
    let dense = [11, -22, 0x7FFF_FFFF, i32::MIN, 55];
    let nullable = split_v2_page(10, 5, &LEVELS, &split_streams(&dense));
    let nullable_rows: Vec<Option<i32>> = (0..10)
        .map(|row| (row % 2 == 0).then(|| dense[row / 2]))
        .collect();
    for skip in [0, 1, 4, 9] {
        for batch in [1, 3, 10] {
            let expected: Vec<Option<i32>> =
                values[skip as usize..].iter().copied().map(Some).collect();
            assert_eq!(
                read_split_int32(&required, 10, false, skip, batch),
                Ok(expected),
                "skip {skip}, batch {batch}"
            );
            assert_eq!(
                read_split_int32(&nullable, 10, true, skip, batch).unwrap(),
                nullable_rows[skip as usize..],
                "skip {skip}, batch {batch}"
            );
        }
    }
}

#[test]
fn a_split_page_holds_exactly_its_values_streams() {
    let size_error = |values, expected, found| {
        Err(ReadError::ValuesSize {
            offset: CHUNK_OFFSET,
            values,
            expected,
            found,
        })
    };
    // A required page's streams are its rows' values exactly, checked from its header.
    let short = split_v2_page(2, 0, &[], &[0; 7]);
    assert_eq!(
        read_split_int32(&short, 2, false, 0, 2),
        size_error(2, 8, 7)
    );
    let long = split_v2_page(2, 0, &[], &[0; 9]);
    assert_eq!(read_split_int32(&long, 2, false, 0, 2), size_error(2, 8, 9));
    // A nullable page's streams are a whole number of values, no more than its rows'.
    let ragged = split_v2_page(10, 5, &LEVELS, &[0; 21]);
    assert_eq!(
        read_split_int32(&ragged, 10, true, 0, 10),
        size_error(10, 40, 21)
    );
    let too_many = split_v2_page(10, 5, &LEVELS, &[0; 44]);
    assert_eq!(
        read_split_int32(&too_many, 10, true, 0, 10),
        size_error(10, 40, 44)
    );
    // Streams of six values under levels of five valid rows: the page's last row finds
    // a value left over, whether the rows before it were read or skipped.
    let six = split_v2_page(10, 5, &LEVELS, &split_streams(&[1, 2, 3, 4, 5, 6]));
    for (skip, batch) in [(0, 10), (0, 3), (9, 1)] {
        assert_eq!(
            read_split_int32(&six, 10, true, skip, batch),
            size_error(10, 20, 24)
        );
    }
    // Streams of four values under five valid rows: the fifth value is past them.
    let four = split_v2_page(10, 5, &LEVELS, &split_streams(&[1, 2, 3, 4]));
    assert_eq!(
        read_split_int32(&four, 10, true, 0, 10),
        size_error(10, 20, 16)
    );
    assert_eq!(
        read_split_int32(&four, 10, true, 9, 1),
        size_error(10, 20, 16)
    );
    // An all-null page stores no values.
    let all_null_with_values = split_v2_page(10, 10, &[20, 0], &[0; 4]);
    assert_eq!(
        read_split_int32(&all_null_with_values, 10, true, 0, 10),
        size_error(0, 0, 4)
    );
    let all_null = split_v2_page(10, 10, &[20, 0], &[]);
    assert_eq!(
        read_split_int32(&all_null, 10, true, 0, 10),
        Ok(vec![None; 10])
    );
}

#[test]
fn a_split_page_in_a_chunk_whose_type_does_not_allow_it_is_an_error() {
    let not_allowed = ReadError::EncodingNotAllowed {
        offset: CHUNK_OFFSET,
        encoding: Encoding::ByteStreamSplit,
    };
    let page = split_v2_page(2, 0, &[], &[0; 8]);
    // Every chunk whose values are not fixed-width as stored, but for a decimal in a
    // `FIXED_LEN_BYTE_ARRAY`.
    let cases = [
        ColumnSpec::boolean(),
        ColumnSpec::byte_array(),
        ColumnSpec::int96(),
        ColumnSpec::decimal_byte_array(18),
    ];
    for spec in cases {
        let raw = wrap_raw_chunk(&page, 2, spec);
        let mut reader = raw.reader(ReadOptions::new());
        let mut values = [0_u8; 32];
        let mut offsets = [0_u8; 12];
        let mut output = ColumnOutput::new(&mut values).with_offsets(&mut offsets);
        assert_eq!(
            reader.read(raw.bytes(), &mut Codecs::new(), &mut output, 2),
            Err(not_allowed),
            "{spec:?}"
        );
        let mut skipper = raw.reader(ReadOptions::new());
        assert_eq!(skipper.skip(raw.bytes(), 2), Err(not_allowed), "{spec:?}");
    }
}

#[test]
fn a_split_page_in_a_chunk_read_as_dictionary_codes_is_an_error() {
    let dict_body = 42_i32.to_le_bytes();
    let mut chunk = dict_page_header(1, 4, 4, 0, None);
    chunk.extend_from_slice(&dict_body);
    let split_offset = CHUNK_OFFSET + chunk.len() as u64;
    chunk.extend_from_slice(&split_v2_page(2, 0, &[], &split_streams(&[1, 2])));
    let raw = wrap_raw_chunk(&chunk, 2, ColumnSpec::int32().all_dictionary(true));
    let mut reader = raw.reader(ReadOptions::new().with_dictionary_codes(true));
    let mut codecs = Codecs::new();
    let mut entries = [0_u8; 4];
    reader
        .read_dictionary(
            raw.bytes(),
            &mut codecs,
            &mut ColumnOutput::new(&mut entries),
        )
        .unwrap();
    let mut code_rows = [0_u8; 2];
    assert_eq!(
        reader.read(
            raw.bytes(),
            &mut codecs,
            &mut ColumnOutput::new(&mut code_rows),
            2
        ),
        Err(ReadError::DictionaryFallback {
            offset: split_offset,
        })
    );
}

#[test]
fn split_decimals_are_converted_in_place_of_their_rows() {
    // Five 3-byte big-endian decimals, split, at the valid rows 0, 2, 4, 6, and 8.
    let dense: [[u8; 3]; 5] = [
        [0, 0, 1],
        [0xFF, 0xFF, 0xFF],
        [0x7F, 0xFF, 0xFF],
        [0x80, 0, 0],
        [1, 2, 3],
    ];
    let streams: Vec<u8> = (0..3)
        .flat_map(|byte| dense.iter().map(move |value| value[byte]))
        .collect();
    let chunk = split_v2_page(10, 5, &LEVELS, &streams);
    let raw = wrap_raw_chunk(&chunk, 10, ColumnSpec::decimal_fixed(3, 18).nullable(true));
    let mut reader = raw.reader(ReadOptions::new());
    let mut values = [0_u8; 160];
    let mut validity = [0_u8; 2];
    let mut output = ColumnOutput::new(&mut values).with_validity(&mut validity);
    let bytes = raw.bytes();
    let mut codecs = Codecs::new();
    // Rows 0..3, then the rest, so the second read starts after a valid value.
    reader.read(bytes, &mut codecs, &mut output, 3).unwrap();
    reader.read(bytes, &mut codecs, &mut output, 7).unwrap();
    let expected = [1_i128, -1, 0x7F_FFFF, -0x80_0000, 0x01_0203];
    for (index, want) in expected.iter().enumerate() {
        let row = index * 2;
        let got = i128::from_le_bytes(values[row * 16..row * 16 + 16].try_into().unwrap());
        assert_eq!(got, *want, "row {row}");
    }
    assert_eq!(validity, [0x55, 0x01]);
}
