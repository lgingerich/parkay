//! `DELTA_LENGTH_BYTE_ARRAY` column chunk tests, beside the byte-array and decimal tests
//! every encoding of their values shares: a fallback from dictionary pages,
//! parquet-testing's `delta_length_byte_array.parquet` against arrow-rs, and the types
//! that do not allow the encoding.

use parkay::column::{PageError, ReadError, ReadOptions};
use parkay::metadata::Encoding;
use parquet::basic::{Compression, Encoding as ArrowEncoding};
use parquet::data_type::ByteArray;
use parquet::file::properties::WriterVersion;

use super::dictionary::{arrow_expected_rows, dict_properties};
use super::support::{
    chunk_at, chunk_of, data_page_encodings, open_file, parquet_testing_file, properties,
    read_byte_array_chunk, read_chunk, read_rows, value_size, with_first_page_claimed, write_file,
};

/// `DELTA_LENGTH_BYTE_ARRAY` in `parquet.thrift`.
const DELTA_LENGTH_BYTE_ARRAY: u8 = 6;

#[test]
fn dictionary_fallback_to_delta_length_byte_array_reads_materialized() {
    // A small dictionary limit falls back to `DELTA_LENGTH_BYTE_ARRAY` after page 0.
    let values: Vec<ByteArray> = (0..1200)
        .map(|index| ByteArray::from(format!("unique_value_{index:06}_payload").into_bytes()))
        .collect();
    let properties = dict_properties(Compression::UNCOMPRESSED, WriterVersion::PARQUET_2_0)
        .set_encoding(ArrowEncoding::DELTA_LENGTH_BYTE_ARRAY)
        .set_dictionary_page_size_limit(512);
    let file = write_file(
        "required binary a",
        std::slice::from_ref(&values),
        properties,
    );
    let encodings = data_page_encodings(&file, 0);
    assert!(
        encodings.contains(Encoding::DeltaLengthByteArray),
        "expected a fallback to DELTA_LENGTH_BYTE_ARRAY, got {encodings:?}"
    );
    let chunk = chunk_of(&open_file(&file), 0).unwrap();
    let options = ReadOptions::new().with_validate_utf8(true);
    let rows = read_byte_array_chunk(&file, &chunk, 137, 4096, options).unwrap();
    let expected: Vec<Vec<u8>> = values.iter().map(|value| value.data().to_vec()).collect();
    assert_eq!(rows, expected);
}

#[test]
fn parquet_testing_delta_length_byte_array_matches_arrow_rs() {
    let file = parquet_testing_file("delta_length_byte_array.parquet");
    let opened = open_file(&file);
    assert_eq!(opened.metadata.row_group_count(), 1);
    assert_eq!(opened.schema.column_count(), 1);
    let chunk = chunk_at(&opened, 0, 0).unwrap();
    assert!(data_page_encodings(&file, 0).contains(Encoding::DeltaLengthByteArray));
    let expected = arrow_expected_rows(
        &file,
        0,
        0,
        chunk.physical_type(),
        chunk.definition_level_max() > 0,
        value_size(&chunk),
        false,
    );
    assert_ne!(expected.len(), 0);
    // Through a values buffer too small for most of its strings, too.
    for (batch, values_capacity) in [(1, 1 << 16), (17, 1 << 16), (100_000, 1 << 16), (64, 32)] {
        let (rows, _) =
            read_rows(&file, &chunk, batch, values_capacity, ReadOptions::new()).unwrap();
        assert_eq!(rows, expected, "batch {batch}, {values_capacity} bytes");
    }
}

#[test]
fn a_page_in_a_column_whose_type_does_not_allow_it_is_an_error() {
    let int_file = write_file(
        "required int32 a",
        &[vec![1_i32, 2, 3, 4]],
        properties(Compression::UNCOMPRESSED),
    );
    let int_chunk = chunk_of(&open_file(&int_file), 0).unwrap();
    let claimed = with_first_page_claimed(&int_file, &int_chunk, 4, DELTA_LENGTH_BYTE_ARRAY);
    assert_eq!(
        read_chunk(&claimed, &int_chunk, 4),
        Err(ReadError::Page {
            offset: int_chunk.byte_range().start,
            source: PageError::EncodingNotAllowed {
                encoding: Encoding::DeltaLengthByteArray,
            },
        })
    );
}
