//! `DELTA_BINARY_PACKED` pages, hand-built: reads and skips from any row, the stream's
//! count and end held to the page, and the chunks that do not allow the encoding.

use super::*;
use crate::kernel::DeltaError;
use crate::kernel::delta_test_support::{DeltaStream, write_uleb128, write_zigzag};
use crate::metadata::Encoding;

/// `values` as a writer's `DELTA_BINARY_PACKED` stream of `value_type`.
fn delta_stream(values: &[i64], value_type: DeltaValueType) -> Vec<u8> {
    DeltaStream::of_values(values, value_type).encode()
}

/// A version 2 page of `value_count` rows, `null_count` of them null, whose levels are
/// `levels` and whose values are `stream`, stored as they are.
fn delta_v2_page(value_count: i32, null_count: i32, levels: &[u8], stream: &[u8]) -> Vec<u8> {
    let size = i32::try_from(levels.len() + stream.len()).unwrap();
    let mut chunk = v2_encoded_page_header(&V2HeaderSpec {
        value_count,
        null_count,
        def_levels_size: i32::try_from(levels.len()).unwrap(),
        encoding: 5, // DELTA_BINARY_PACKED
        uncompressed_size: size,
        compressed_size: size,
        is_compressed: false,
        crc: None,
    });
    chunk.extend_from_slice(levels);
    chunk.extend_from_slice(stream);
    chunk
}

/// Levels of ten rows in two bit-packed groups, valid at rows 0, 2, 4, 6, and 8.
const LEVELS: [u8; 3] = [5, 0x55, 0x01];

/// Reads the one page of `chunk`, `value_count` rows of `value_type`, skipping `skip`
/// rows first, then reading in batches of `batch` into one output: one entry per row
/// read.
fn read_delta(
    chunk: &[u8],
    value_type: DeltaValueType,
    value_count: u32,
    nullable: bool,
    skip: u32,
    batch: u32,
) -> Result<Vec<Option<i64>>, ReadError> {
    let size = value_type.value_size();
    let mut reader = reader_for_raw_chunk(chunk.len(), u64::from(value_count), None);
    let width = ValueWidth::new(u32::try_from(size).unwrap()).unwrap();
    reader.set_value_form(ValueForm::AsStored(StoredForm::Fixed(width)));
    reader.shape_mut().delta_binary_packed = Some(value_type);
    reader.shape_mut().nullable = nullable;
    let bytes = ChunkBytes::new(chunk, 0);
    assert_eq!(reader.skip(bytes, skip)?.row_count(), skip);
    let row_count = value_count - skip;
    let mut values = vec![0xA5_u8; row_count as usize * size];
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
            let mut value = [0_u8; 8];
            value[..size].copy_from_slice(&values[row * size..(row + 1) * size]);
            let value = match value_type {
                DeltaValueType::Int32 => {
                    i64::from(i32::from_le_bytes(value[..4].try_into().unwrap()))
                }
                DeltaValueType::Int64 => i64::from_le_bytes(value),
            };
            valid.then_some(value)
        })
        .collect())
}

fn delta_error(source: DeltaError) -> ReadError {
    ReadError::Delta { offset: 0, source }
}

#[test]
fn delta_pages_read_and_skip_from_any_row() {
    // Values that wrap past `i32::MAX`.
    let int32: Vec<i64> = (0..10)
        .map(|index: i32| i64::from(index.wrapping_mul(0x0102_0304).wrapping_add(i32::MAX - 3)))
        .collect();
    // Values whose deltas wrap past `i64::MAX`.
    let int64: Vec<i64> = (0..10)
        .map(|index: i64| (i64::MIN / 3).wrapping_mul(index).wrapping_add(11))
        .collect();
    let dense = [11_i64, -22, 0x7FFF_FFFF, i64::from(i32::MIN), 55];
    for (value_type, values) in [
        (DeltaValueType::Int32, int32),
        (DeltaValueType::Int64, int64),
    ] {
        let required = delta_v2_page(10, 0, &[], &delta_stream(&values, value_type));
        let nullable = delta_v2_page(10, 5, &LEVELS, &delta_stream(&dense, value_type));
        let nullable_rows: Vec<Option<i64>> = (0..10)
            .map(|row| (row % 2 == 0).then(|| dense[row / 2]))
            .collect();
        for skip in [0, 1, 4, 9] {
            for batch in [1, 3, 10] {
                let expected: Vec<Option<i64>> =
                    values[skip as usize..].iter().copied().map(Some).collect();
                let label = format!("{value_type:?}, skip {skip}, batch {batch}");
                assert_eq!(
                    read_delta(&required, value_type, 10, false, skip, batch),
                    Ok(expected),
                    "{label}"
                );
                assert_eq!(
                    read_delta(&nullable, value_type, 10, true, skip, batch).unwrap(),
                    nullable_rows[skip as usize..],
                    "{label}"
                );
            }
        }
    }
}

#[test]
fn a_delta_streams_value_count_is_held_to_its_pages_values() {
    let int32 = DeltaValueType::Int32;
    let count_error =
        |value_count, read| Err(delta_error(DeltaError::ValueCount { value_count, read }));
    let values: Vec<i64> = (0..11).collect();
    // A required page's stream holds one value a row, checked as the page is prepared.
    let short = delta_v2_page(10, 0, &[], &delta_stream(&values[..9], int32));
    assert_eq!(
        read_delta(&short, int32, 10, false, 0, 10),
        count_error(9, 10)
    );
    let long = delta_v2_page(10, 0, &[], &delta_stream(&values, int32));
    assert_eq!(
        read_delta(&long, int32, 10, false, 0, 10),
        count_error(11, 10)
    );
    // A nullable page's stream holds no more values than rows, and exactly its valid
    // rows' by its last row, whether the rows before it were read or skipped.
    let over_rows = delta_v2_page(10, 5, &LEVELS, &delta_stream(&values, int32));
    assert_eq!(
        read_delta(&over_rows, int32, 10, true, 0, 10),
        count_error(11, 10)
    );
    let six = delta_v2_page(10, 5, &LEVELS, &delta_stream(&values[..6], int32));
    for (skip, batch) in [(0, 10), (0, 3), (9, 1)] {
        assert_eq!(
            read_delta(&six, int32, 10, true, skip, batch),
            count_error(6, 5)
        );
    }
    // Four values under five valid rows: the fifth is past the stream.
    let four = delta_v2_page(10, 5, &LEVELS, &delta_stream(&values[..4], int32));
    assert_eq!(read_delta(&four, int32, 10, true, 0, 10), count_error(4, 5));
    assert_eq!(read_delta(&four, int32, 10, true, 9, 1), count_error(4, 5));
    // An all-null page's stream holds no values, and may be empty.
    let all_null = delta_v2_page(10, 10, &[20, 0], &delta_stream(&[], int32));
    assert_eq!(
        read_delta(&all_null, int32, 10, true, 0, 10),
        Ok(vec![None; 10])
    );
    let all_null_empty = delta_v2_page(10, 10, &[20, 0], &[]);
    assert_eq!(
        read_delta(&all_null_empty, int32, 10, true, 3, 4),
        Ok(vec![None; 7])
    );
    let all_null_one = delta_v2_page(10, 10, &[20, 0], &delta_stream(&[5], int32));
    assert_eq!(
        read_delta(&all_null_one, int32, 10, true, 0, 10),
        count_error(1, 0)
    );
}

#[test]
fn a_delta_stream_ends_with_its_pages_values() {
    let int64 = DeltaValueType::Int64;
    let values: Vec<i64> = (0..10).map(|index| index * index).collect();
    let stream = delta_stream(&values, int64);
    // Bytes after the stream's last miniblock are an error.
    let trailing = delta_v2_page(10, 0, &[], &[&stream[..], &[0]].concat());
    let size = u64::try_from(stream.len()).unwrap();
    let found = u32::try_from(stream.len() + 1).unwrap();
    let size_error = Err(ReadError::Page {
        offset: 0,
        source: PageError::ValuesSize {
            values: 10,
            expected: size,
            found,
        },
    });
    assert_eq!(read_delta(&trailing, int64, 10, false, 0, 10), size_error);
    assert_eq!(read_delta(&trailing, int64, 10, false, 9, 1), size_error);
    // A last miniblock cut at the byte holding its last value is read, as arrow-rs
    // reads it: the nine deltas here are of 5 bits, in 6 of the miniblock's 20 bytes.
    let mut cut = DeltaStream::of_values(&values, int64);
    cut.truncate_last = true;
    let cut = delta_v2_page(10, 0, &[], &cut.encode());
    let expected: Vec<Option<i64>> = values.iter().copied().map(Some).collect();
    assert_eq!(read_delta(&cut, int64, 10, false, 0, 10), Ok(expected));
    // A page too short for a stream's header ends inside it.
    let header_short = delta_v2_page(10, 0, &[], &stream[..3]);
    assert_eq!(
        read_delta(&header_short, int64, 10, false, 0, 10),
        Err(delta_error(DeltaError::UnexpectedEof))
    );
}

#[test]
fn malformed_delta_streams_are_errors_read_or_skipped() {
    let int32 = DeltaValueType::Int32;
    let mut header = Vec::new();
    for value in [128, 8, 10] {
        write_uleb128(&mut header, value);
    }
    write_zigzag(&mut header, 1);
    let shape = delta_v2_page(10, 0, &[], &header);
    let shape_error = delta_error(DeltaError::InvalidBlockShape {
        block_size: 128,
        miniblock_count: 8,
    });
    assert_eq!(
        read_delta(&shape, int32, 10, false, 0, 10),
        Err(shape_error)
    );
    assert_eq!(read_delta(&shape, int32, 10, false, 9, 1), Err(shape_error));
    // A miniblock of 33-bit deltas in a 32-bit stream.
    let mut wide = DeltaStream::of_values(&(0..10).collect::<Vec<i64>>(), int32);
    wide.blocks[0].miniblocks[0].bit_width = 33;
    let wide = delta_v2_page(10, 0, &[], &wide.encode());
    let width_error = delta_error(DeltaError::InvalidBitWidth {
        bit_width: 33,
        bit_width_max: 32,
    });
    assert_eq!(read_delta(&wide, int32, 10, false, 0, 10), Err(width_error));
    assert_eq!(read_delta(&wide, int32, 10, false, 9, 1), Err(width_error));
}

#[test]
fn a_delta_page_in_a_chunk_whose_type_does_not_allow_it_is_an_error() {
    let not_allowed = ReadError::Page {
        offset: 0,
        source: PageError::EncodingNotAllowed {
            encoding: Encoding::DeltaBinaryPacked,
        },
    };
    let page = delta_v2_page(2, 0, &[], &delta_stream(&[1, 2], DeltaValueType::Int32));
    let fixed = |bytes| ValueForm::AsStored(StoredForm::Fixed(ValueWidth::new(bytes).unwrap()));
    // `set_value_form` makes each a chunk of a type other than `INT32` and `INT64`.
    let cases = [
        ValueForm::AsStored(StoredForm::Bits),
        ValueForm::AsStored(StoredForm::ByteArray),
        ValueForm::Converted(Conversion::Int96ToNanoseconds),
        // `FLOAT`, `DOUBLE`, and `FIXED_LEN_BYTE_ARRAY`.
        fixed(4),
        fixed(8),
        fixed(16),
    ];
    for value_form in cases {
        let mut reader = reader_for_raw_chunk(page.len(), 2, None);
        reader.set_value_form(value_form);
        let mut values = [0_u8; 32];
        let mut offsets = [0_u8; 12];
        let mut output = ColumnOutput::new(&mut values).with_offsets(&mut offsets);
        let bytes = ChunkBytes::new(&page, 0);
        assert_eq!(
            reader.read(bytes, &mut Codecs::new(), &mut output, 2),
            Err(not_allowed),
            "{value_form:?}"
        );
        let mut skipper = reader_for_raw_chunk(page.len(), 2, None);
        skipper.set_value_form(value_form);
        assert_eq!(skipper.skip(bytes, 2), Err(not_allowed), "{value_form:?}");
    }
}

#[test]
fn a_delta_page_in_a_chunk_read_as_dictionary_codes_is_an_error() {
    let dict_body = 42_i32.to_le_bytes();
    let mut chunk = dict_page_header(1, 4, 4, 0, None);
    chunk.extend_from_slice(&dict_body);
    let delta_offset = chunk.len() as u64;
    let stream = delta_stream(&[1, 2], DeltaValueType::Int32);
    chunk.extend_from_slice(&delta_v2_page(2, 0, &[], &stream));
    let mut reader = reader_for_raw_chunk(chunk.len(), 2, None);
    reader.dictionary_codes = true;
    let mut codecs = Codecs::new();
    let mut entries = [0_u8; 4];
    reader
        .read_dictionary(
            ChunkBytes::new(&chunk, 0),
            &mut codecs,
            &mut ColumnOutput::new(&mut entries),
        )
        .unwrap();
    let mut code_rows = [0_u8; 2];
    assert_eq!(
        reader.read(
            ChunkBytes::new(&chunk, 0),
            &mut codecs,
            &mut ColumnOutput::new(&mut code_rows),
            2
        ),
        Err(ReadError::Page {
            offset: delta_offset,
            source: PageError::DictionaryFallback,
        })
    );
}
