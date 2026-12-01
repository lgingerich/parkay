//! `BYTE_STREAM_SPLIT` column chunk tests: `FLOAT`, `DOUBLE`, `INT32`, `INT64`, and
//! `FIXED_LEN_BYTE_ARRAY` values of several widths, as stored and as converted decimals,
//! written by arrow-rs and read against arrow-rs: required and nullable, version 1 and 2
//! pages, several codecs, small pages and odd batch sizes, skips, reads from the bytes
//! each call asks for, a fallback from dictionary pages, parquet-testing's files, and the
//! pages a column's type does not allow.

use parkay::column::{PageError, ReadError, ReadOptions, ValuesLayout};
use parkay::metadata::{Encoding, LogicalType, PhysicalType};
use parquet::basic::{Compression, Encoding as ArrowEncoding};
use parquet::data_type::{ByteArray, FixedLenByteArray, Int96};
use parquet::file::properties::{WriterPropertiesBuilder, WriterVersion};

use super::decimal::fixed_case;
use super::dictionary::{arrow_expected_rows, dict_properties, read_as_dictionary_codes};
use super::fixed_len_byte_array::case as flba_case;
use super::matrix::{
    BATCH_ROW_COUNTS, ColumnCase, SKIPS, assert_rows_read_from_requested_bytes,
    assert_skips_leave_rows_out,
};
use super::support::{
    ParquetScalar, chunk_at, configs, data_page_encodings, open_file, parquet_testing_file,
    properties, read_rows, sequence, value_size, with_first_page_claimed, with_nulls,
    with_pages_claimed_dictionary_encoded, write_file,
};

/// Properties for a file of small `BYTE_STREAM_SPLIT` pages, 320 rows each, compressed
/// with `compression`.
fn split_properties(compression: Compression) -> WriterPropertiesBuilder {
    properties(compression).set_encoding(ArrowEncoding::BYTE_STREAM_SPLIT)
}

/// A numeric column of `T` declared as `type_name`, read as stored: its little-endian
/// bytes.
fn numeric_case<T: ParquetScalar + Copy + 'static>(
    physical_type: PhysicalType,
    type_name: &'static str,
    width: u32,
    from_bits: fn(u64) -> T,
    to_bytes: fn(T) -> Vec<u8>,
) -> ColumnCase<T> {
    ColumnCase {
        physical_type,
        values_layout: ValuesLayout::Fixed { value_size: width },
        declaration: Box::new(move |repetition| format!("{repetition} {type_name} a")),
        values: Box::new(move |count, seed| sequence(count, seed).map(from_bits).collect()),
        output: Box::new(move |value| to_bytes(*value)),
    }
}

/// The low 32 bits of `bits`.
fn low_half(bits: u64) -> u32 {
    u32::from_le_bytes(bits.to_le_bytes()[..4].try_into().unwrap())
}

fn float_case() -> ColumnCase<f32> {
    numeric_case(
        PhysicalType::Float,
        "float",
        4,
        // Any bits but a NaN's, which do not compare equal to themselves in a `Vec`.
        |bits| f32::from_bits(low_half(bits) & 0xBFFF_FFFF),
        |value| value.to_le_bytes().to_vec(),
    )
}

fn double_case() -> ColumnCase<f64> {
    numeric_case(
        PhysicalType::Double,
        "double",
        8,
        |bits| f64::from_bits(bits & 0xBFFF_FFFF_FFFF_FFFF),
        |value| value.to_le_bytes().to_vec(),
    )
}

fn int32_case() -> ColumnCase<i32> {
    numeric_case(
        PhysicalType::Int32,
        "int32",
        4,
        |bits| low_half(bits).cast_signed(),
        |value| value.to_le_bytes().to_vec(),
    )
}

fn int64_case() -> ColumnCase<i64> {
    numeric_case(PhysicalType::Int64, "int64", 8, u64::cast_signed, |value| {
        value.to_le_bytes().to_vec()
    })
}

/// Every column shape the tests read split: the four numeric types, `FIXED_LEN_BYTE_ARRAY`
/// as float16 (2 bytes), an odd width (5), and UUIDs (16), and decimals read as 16 and 32
/// bytes.
fn flba_cases() -> Vec<ColumnCase<FixedLenByteArray>> {
    vec![
        flba_case(2),
        flba_case(5),
        flba_case(16),
        // 9 bytes read as 16, 16 as 16, and 17 as 32.
        fixed_case(9, 21),
        fixed_case(16, 38),
        fixed_case(17, 40),
    ]
}

/// Checks that every chunk `case` writes with `properties` holds split pages, and reads
/// what arrow-rs reads in every batch size.
fn assert_split_case_matches_arrow_rs<T: ParquetScalar>(
    case: &ColumnCase<T>,
    properties: impl Fn() -> WriterPropertiesBuilder,
) {
    let required = (case.values)(10, 99);
    let (file, _) = case.written_chunk("required", &required, properties());
    assert!(data_page_encodings(&file, 0).contains(Encoding::ByteStreamSplit));
    case.assert_matches_arrow_rs(properties, &BATCH_ROW_COUNTS);
}

#[test]
fn split_numeric_columns_match_arrow_rs() {
    for (compression, version) in configs() {
        let properties = || split_properties(compression).set_writer_version(version);
        assert_split_case_matches_arrow_rs(&float_case(), properties);
        assert_split_case_matches_arrow_rs(&double_case(), properties);
        assert_split_case_matches_arrow_rs(&int32_case(), properties);
        assert_split_case_matches_arrow_rs(&int64_case(), properties);
    }
}

#[test]
fn split_fixed_len_byte_arrays_and_decimals_match_arrow_rs() {
    for case in flba_cases() {
        for (compression, version) in configs() {
            let properties = || split_properties(compression).set_writer_version(version);
            assert_split_case_matches_arrow_rs(&case, properties);
        }
    }
}

#[test]
fn split_pages_of_a_few_rows_read_in_odd_batches() {
    // Pages of 10 rows, read in batches that start and end inside pages and bytes.
    let tiny = |version| {
        split_properties(Compression::SNAPPY)
            .set_writer_version(version)
            .set_write_batch_size(10)
            .set_data_page_row_count_limit(10)
    };
    let float = float_case();
    let flba = flba_case(5);
    let decimal = fixed_case(17, 40);
    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        {
            let rows = with_nulls((float.values)(301, 1), 30, 2);
            let (file, chunk) = float.written_chunk("optional", &rows, tiny(version));
            let read = float.assert_rows_match_arrow(&file, &chunk, &[1, 3, 13, 301]);
            assert_eq!(read, float.output_rows(&rows));
        }
        {
            let rows = (flba.values)(301, 3);
            let (file, chunk) = flba.written_chunk("required", &rows, tiny(version));
            let read = flba.assert_rows_match_arrow(&file, &chunk, &[3, 11, 29]);
            assert_eq!(read, flba.required_output_rows(&rows));
        }
        let rows = with_nulls((decimal.values)(301, 4), 40, 5);
        let (file, chunk) = decimal.written_chunk("optional", &rows, tiny(version));
        let read = decimal.assert_rows_match_arrow(&file, &chunk, &[3, 17]);
        assert_eq!(read, decimal.output_rows(&rows));
    }
}

#[test]
fn split_skipped_rows_are_left_out() {
    fn check<T: ParquetScalar>(case: &ColumnCase<T>, seed: u64) {
        for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
            let properties = split_properties(Compression::LZ4_RAW).set_writer_version(version);
            let rows = with_nulls((case.values)(2000, seed), 40, seed + 1);
            let (file, chunk) = case.written_chunk("optional", &rows, properties);
            let expected = case.assert_rows_match_arrow(&file, &chunk, &[]);
            assert_eq!(expected, case.output_rows(&rows));
            assert_skips_leave_rows_out(&file, &chunk, &expected, &SKIPS);
        }
        let required = (case.values)(2000, seed + 2);
        let properties = split_properties(Compression::UNCOMPRESSED);
        let (file, chunk) = case.written_chunk("required", &required, properties);
        let expected = case.required_output_rows(&required);
        assert_skips_leave_rows_out(&file, &chunk, &expected, &SKIPS);
    }
    check(&float_case(), 11);
    check(&int64_case(), 12);
    check(&flba_case(5), 13);
    check(&fixed_case(9, 21), 14);
}

#[test]
fn split_chunks_are_read_from_the_bytes_each_call_asks_for() {
    fn check<T: ParquetScalar>(case: &ColumnCase<T>, seed: u64) {
        for (compression, version) in configs().into_iter().take(2) {
            let properties = || split_properties(compression).set_writer_version(version);
            let label = format!("{compression:?} {version:?}");
            {
                let required = (case.values)(2000, seed);
                let (file, chunk) = case.written_chunk("required", &required, properties());
                let expected = case.required_output_rows(&required);
                assert_rows_read_from_requested_bytes(&file, &chunk, 500, &expected, &label);
            }
            // One output filled by many appended calls, at unaligned bits.
            let rows = with_nulls((case.values)(2003, seed + 1), 30, seed + 2);
            let (file, chunk) = case.written_chunk("optional", &rows, properties());
            let expected = case.output_rows(&rows);
            assert_rows_read_from_requested_bytes(&file, &chunk, 503, &expected, &label);
            assert_rows_read_from_requested_bytes(&file, &chunk, 7, &expected, &label);
        }
    }
    check(&double_case(), 21);
    check(&flba_case(16), 22);
    check(&fixed_case(16, 38), 23);
}

#[test]
fn split_pages_after_a_dictionary_falls_back_are_read() {
    // Dictionary pages until the dictionary outgrows 256 bytes, then split pages.
    let fallback = |version| {
        dict_properties(Compression::SNAPPY, version)
            .set_dictionary_page_size_limit(256)
            .set_encoding(ArrowEncoding::BYTE_STREAM_SPLIT)
    };
    let float = float_case();
    let decimal = fixed_case(9, 21);
    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        {
            let rows = with_nulls((float.values)(1200, 31), 30, 32);
            let (file, chunk) = float.written_chunk("optional", &rows, fallback(version));
            let encodings = data_page_encodings(&file, 0);
            assert!(encodings.contains(Encoding::ByteStreamSplit));
            assert!(encodings.contains(Encoding::RleDictionary));
            assert!(!chunk.is_dictionary_encoded());
            let read = float.assert_rows_match_arrow(&file, &chunk, &[7, 137, 1200]);
            assert_eq!(read, float.output_rows(&rows));
        }
        let required = (decimal.values)(1200, 33);
        let (file, chunk) = decimal.written_chunk("required", &required, fallback(version));
        let read = decimal.assert_rows_match_arrow(&file, &chunk, &[7, 1200]);
        assert_eq!(read, decimal.required_output_rows(&required));
    }
}

/// `BYTE_STREAM_SPLIT` in `parquet.thrift`.
const BYTE_STREAM_SPLIT: u8 = 9;

#[test]
fn a_dictionary_codes_read_that_finds_a_split_page_is_an_error() {
    let float = float_case();
    let rows = (float.values)(1200, 41);
    let properties = dict_properties(Compression::UNCOMPRESSED, WriterVersion::PARQUET_1_0)
        .set_dictionary_page_size_limit(256)
        .set_encoding(ArrowEncoding::BYTE_STREAM_SPLIT);
    let file = write_file("required float a", &[rows], properties);
    let file = with_pages_claimed_dictionary_encoded(&file, BYTE_STREAM_SPLIT);
    let chunk = chunk_at(&open_file(&file), 0, 0).unwrap();
    assert!(chunk.is_dictionary_encoded());
    let result = read_as_dictionary_codes(&file, &chunk, 100, 1 << 16, ReadOptions::new());
    assert!(
        matches!(
            result,
            Err(ReadError::Page {
                source: PageError::DictionaryFallback,
                ..
            })
        ),
        "{result:?}"
    );
}

#[test]
fn a_split_page_in_a_column_whose_type_does_not_allow_it_is_an_error() {
    let plain = || properties(Compression::UNCOMPRESSED).set_data_page_row_count_limit(1000);
    let booleans: Vec<bool> = (0..100).map(|index| index % 3 == 0).collect();
    let strings: Vec<ByteArray> = (0..100)
        .map(|index: u32| ByteArray::from(index.to_le_bytes().to_vec()))
        .collect();
    let timestamps: Vec<Int96> = (0..100)
        .map(|index| {
            let mut value = Int96::new();
            value.set_data(index, 0, 2_440_588);
            value
        })
        .collect();
    let files = [
        write_file("required boolean a", &[booleans], plain()),
        write_file("required binary a", &[strings], plain()),
        write_file("required int96 a", &[timestamps], plain()),
    ];
    for written in files {
        let chunk = chunk_at(&open_file(&written), 0, 0).unwrap();
        let file = with_first_page_claimed(&written, &chunk, 100, BYTE_STREAM_SPLIT);
        let expected = ReadError::Page {
            offset: chunk.byte_range().start,
            source: PageError::EncodingNotAllowed {
                encoding: Encoding::ByteStreamSplit,
            },
        };
        let result = read_rows(&file, &chunk, 10, 1 << 16, ReadOptions::new());
        assert_eq!(result, Err(expected), "{:?}", chunk.physical_type());
        // A skip reads the header too, and turns the page away alike.
        let mut reader = parkay::column::ColumnReader::new();
        reader.begin(&chunk, &parkay::Limits::new(), ReadOptions::new());
        let skipped = reader.skip(parkay::column::ChunkBytes::new(&file, 0), 10);
        assert_eq!(skipped, Err(expected));
    }
}

/// Reads every column of the parquet-testing file `name` against arrow-rs, and returns
/// how many held split pages.
fn assert_parquet_testing_file_matches_arrow_rs(name: &str) -> usize {
    let file = parquet_testing_file(name);
    let opened = open_file(&file);
    let mut split_columns = 0;
    for column in 0..opened.schema.column_count() {
        let node = opened.schema.column(column).unwrap();
        let chunk = chunk_at(&opened, 0, column).unwrap();
        let is_decimal = matches!(node.logical_type(), Some(LogicalType::Decimal { .. }));
        let expected = arrow_expected_rows(
            &file,
            0,
            column as usize,
            node.physical_type().unwrap(),
            chunk.definition_level_max() > 0,
            value_size(&chunk),
            is_decimal,
        );
        for batch in [1, 37, 1000] {
            let (rows, _) = read_rows(&file, &chunk, batch, 1 << 16, ReadOptions::new()).unwrap();
            assert_eq!(rows, expected, "{name}: column {column}, batch {batch}");
        }
        if data_page_encodings(&file, column).contains(Encoding::ByteStreamSplit) {
            split_columns += 1;
        }
    }
    split_columns
}

#[test]
fn parquet_testing_split_files_match_arrow_rs() {
    assert_eq!(
        assert_parquet_testing_file_matches_arrow_rs("byte_stream_split.zstd.parquet"),
        2
    );
    // Seven types, each written PLAIN and split.
    assert_eq!(
        assert_parquet_testing_file_matches_arrow_rs("byte_stream_split_extended.gzip.parquet"),
        7
    );
}
