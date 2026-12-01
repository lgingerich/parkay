//! `DELTA_BINARY_PACKED` column chunk tests: `INT32` and `INT64` values of narrow deltas
//! (sorted ids, timestamps), wide ones (random values), and constant ones (bit width 0),
//! and logical types riding on them, written by arrow-rs and read against arrow-rs:
//! required and nullable, version 1 and 2 pages, every codec, small pages and odd batch
//! sizes, skips, reads from the bytes each call asks for, a fallback from dictionary
//! pages, parquet-testing's files (against arrow-rs and their CSV), and the pages a
//! column's type does not allow.

use parkay::column::{PageError, ReadError, ReadOptions, Unsupported, ValuesLayout};
use parkay::metadata::{Encoding, PhysicalType};
use parquet::basic::{Compression, Encoding as ArrowEncoding};
use parquet::data_type::{ByteArray, FixedLenByteArray, Int96};
use parquet::file::properties::{WriterPropertiesBuilder, WriterVersion};

use super::dictionary::{arrow_expected_rows, dict_properties, read_as_dictionary_codes};
use super::matrix::{
    BATCH_ROW_COUNTS, ColumnCase, SKIPS, assert_rows_read_from_requested_bytes,
    assert_skips_leave_rows_out,
};
use super::support::{
    ParquetScalar, chunk_at, codecs, configs, data_page_encodings, open_file, parquet_testing_file,
    properties, read_rows, sequence, value_size, with_first_page_claimed, with_nulls,
    with_pages_claimed_dictionary_encoded, write_file,
};

/// `DELTA_BINARY_PACKED` in `parquet.thrift`.
const DELTA_BINARY_PACKED: u8 = 5;

/// Properties for a file of small `DELTA_BINARY_PACKED` pages, 320 rows each, compressed
/// with `compression`.
fn delta_properties(compression: Compression) -> WriterPropertiesBuilder {
    properties(compression).set_encoding(ArrowEncoding::DELTA_BINARY_PACKED)
}

/// A column of `T` declared as `declaration` (with `{}` for its repetition), of values
/// `values` makes, read as their little-endian bytes.
fn case<T: ParquetScalar + Copy + 'static>(
    physical_type: PhysicalType,
    declaration: &'static str,
    width: u32,
    values: fn(usize, u64) -> Vec<T>,
    to_bytes: fn(T) -> Vec<u8>,
) -> ColumnCase<T> {
    ColumnCase {
        physical_type,
        values_layout: ValuesLayout::Fixed { value_size: width },
        declaration: Box::new(move |repetition| declaration.replace("{}", repetition)),
        values: Box::new(values),
        output: Box::new(move |value| to_bytes(*value)),
    }
}

/// Values in increasing order, each 1 to 16 above the last: deltas of a few bits.
fn ascending(count: usize, seed: u64) -> impl Iterator<Item = i64> {
    sequence(count, seed).scan(
        i64::from(u8::try_from(seed % 200).unwrap()),
        |last, word| {
            *last += i64::try_from(word % 16).unwrap() + 1;
            Some(*last)
        },
    )
}

fn int32_bytes(value: i32) -> Vec<u8> {
    value.to_le_bytes().to_vec()
}

fn int64_bytes(value: i64) -> Vec<u8> {
    value.to_le_bytes().to_vec()
}

/// `INT32` values over the whole range: deltas of up to 32 bits, wrapping.
fn int32_random_case() -> ColumnCase<i32> {
    case(
        PhysicalType::Int32,
        "{} int32 a",
        4,
        |count, seed| {
            sequence(count, seed)
                .map(|word| i32::from_le_bytes(word.to_le_bytes()[..4].try_into().unwrap()))
                .collect()
        },
        int32_bytes,
    )
}

/// Sorted `INT32` ids.
fn int32_sorted_case() -> ColumnCase<i32> {
    case(
        PhysicalType::Int32,
        "{} int32 a",
        4,
        |count, seed| {
            ascending(count, seed)
                .map(|value| i32::try_from(value).unwrap())
                .collect()
        },
        int32_bytes,
    )
}

/// `INT32` values a constant step apart: miniblocks of bit width 0.
fn int32_step_case() -> ColumnCase<i32> {
    case(
        PhysicalType::Int32,
        "{} int32 a",
        4,
        |count, seed| {
            let start = i32::try_from(seed % 1000).unwrap() - 500;
            (0..count)
                .map(|index| start + 7 * i32::try_from(index).unwrap())
                .collect()
        },
        int32_bytes,
    )
}

/// `INT64` values over the whole range: deltas of up to 64 bits, wrapping.
fn int64_random_case() -> ColumnCase<i64> {
    case(
        PhysicalType::Int64,
        "{} int64 a",
        8,
        |count, seed| sequence(count, seed).map(u64::cast_signed).collect(),
        int64_bytes,
    )
}

/// `INT64` microsecond timestamps a few microseconds apart, as a log's are.
fn int64_timestamp_case() -> ColumnCase<i64> {
    case(
        PhysicalType::Int64,
        "{} int64 a (TIMESTAMP(MICROS,true))",
        8,
        |count, seed| {
            ascending(count, seed)
                .map(|value| 1_700_000_000_000_000 + value)
                .collect()
        },
        int64_bytes,
    )
}

/// `INT64` values a constant, negative step apart: miniblocks of bit width 0.
fn int64_step_case() -> ColumnCase<i64> {
    case(
        PhysicalType::Int64,
        "{} int64 a",
        8,
        |count, seed| {
            let start = i64::try_from(seed).unwrap() << 40;
            (0..count)
                .map(|index| start - 1_000_003 * i64::try_from(index).unwrap())
                .collect()
        },
        int64_bytes,
    )
}

/// `INT32` dates, days since the Unix epoch.
fn date_case() -> ColumnCase<i32> {
    case(
        PhysicalType::Int32,
        "{} int32 a (DATE)",
        4,
        |count, seed| {
            ascending(count, seed)
                .map(|value| 18_000 + i32::try_from(value / 4).unwrap())
                .collect()
        },
        int32_bytes,
    )
}

/// Decimals in `INT64`, read as stored.
fn decimal_case() -> ColumnCase<i64> {
    case(
        PhysicalType::Int64,
        "{} int64 a (DECIMAL(18,2))",
        8,
        |count, seed| {
            sequence(count, seed)
                .map(|word| (word % 2_000_000_000).cast_signed() - 1_000_000_000)
                .collect()
        },
        int64_bytes,
    )
}

/// Checks that every chunk `case` writes with `properties` holds delta pages, and reads
/// what arrow-rs reads in every batch size.
fn assert_delta_case_matches_arrow_rs<T: ParquetScalar>(
    case: &ColumnCase<T>,
    properties: impl Fn() -> WriterPropertiesBuilder,
) {
    let required = (case.values)(10, 99);
    let (file, _) = case.written_chunk("required", &required, properties());
    assert!(data_page_encodings(&file, 0).contains(Encoding::DeltaBinaryPacked));
    case.assert_matches_arrow_rs(properties, &BATCH_ROW_COUNTS);
}

#[test]
fn delta_integer_columns_match_arrow_rs() {
    for (compression, version) in configs() {
        let properties = || delta_properties(compression).set_writer_version(version);
        assert_delta_case_matches_arrow_rs(&int32_random_case(), properties);
        assert_delta_case_matches_arrow_rs(&int32_sorted_case(), properties);
        assert_delta_case_matches_arrow_rs(&int32_step_case(), properties);
        assert_delta_case_matches_arrow_rs(&int64_random_case(), properties);
        assert_delta_case_matches_arrow_rs(&int64_timestamp_case(), properties);
        assert_delta_case_matches_arrow_rs(&int64_step_case(), properties);
    }
}

#[test]
fn delta_logical_types_and_every_codec_match_arrow_rs() {
    for (compression, version) in configs().into_iter().take(2) {
        let properties = || delta_properties(compression).set_writer_version(version);
        assert_delta_case_matches_arrow_rs(&date_case(), properties);
        assert_delta_case_matches_arrow_rs(&decimal_case(), properties);
    }
    let timestamps = int64_timestamp_case();
    for compression in codecs() {
        for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
            let properties = || delta_properties(compression).set_writer_version(version);
            let rows = with_nulls((timestamps.values)(1001, 2), 30, 3);
            let (file, chunk) = timestamps.written_chunk("optional", &rows, properties());
            let read = timestamps.assert_rows_match_arrow(&file, &chunk, &[7, 1000]);
            assert_eq!(
                read,
                timestamps.output_rows(&rows),
                "{compression:?} {version:?}"
            );
        }
    }
}

#[test]
fn delta_pages_of_a_few_rows_read_in_odd_batches() {
    // Pages of 10 rows, read in batches that start and end inside pages and groups.
    let tiny = |version| {
        delta_properties(Compression::SNAPPY)
            .set_writer_version(version)
            .set_write_batch_size(10)
            .set_data_page_row_count_limit(10)
    };
    let int32 = int32_random_case();
    let int64 = int64_timestamp_case();
    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        {
            let rows = with_nulls((int32.values)(301, 1), 30, 2);
            let (file, chunk) = int32.written_chunk("optional", &rows, tiny(version));
            let read = int32.assert_rows_match_arrow(&file, &chunk, &[1, 3, 13, 301]);
            assert_eq!(read, int32.output_rows(&rows));
        }
        let rows = (int64.values)(301, 3);
        let (file, chunk) = int64.written_chunk("required", &rows, tiny(version));
        let read = int64.assert_rows_match_arrow(&file, &chunk, &[3, 11, 29]);
        assert_eq!(read, int64.required_output_rows(&rows));
    }
}

#[test]
fn delta_skipped_rows_are_left_out() {
    fn check<T: ParquetScalar>(case: &ColumnCase<T>, seed: u64) {
        for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
            let properties = delta_properties(Compression::LZ4_RAW).set_writer_version(version);
            let rows = with_nulls((case.values)(2000, seed), 40, seed + 1);
            let (file, chunk) = case.written_chunk("optional", &rows, properties);
            let expected = case.assert_rows_match_arrow(&file, &chunk, &[]);
            assert_eq!(expected, case.output_rows(&rows));
            assert_skips_leave_rows_out(&file, &chunk, &expected, &SKIPS);
        }
        let required = (case.values)(2000, seed + 2);
        let properties = delta_properties(Compression::UNCOMPRESSED);
        let (file, chunk) = case.written_chunk("required", &required, properties);
        let expected = case.required_output_rows(&required);
        assert_skips_leave_rows_out(&file, &chunk, &expected, &SKIPS);
    }
    check(&int32_random_case(), 11);
    check(&int32_step_case(), 12);
    check(&int64_random_case(), 13);
    check(&int64_timestamp_case(), 14);
}

#[test]
fn delta_chunks_are_read_from_the_bytes_each_call_asks_for() {
    fn check<T: ParquetScalar>(case: &ColumnCase<T>, seed: u64) {
        for (compression, version) in configs().into_iter().take(2) {
            let properties = || delta_properties(compression).set_writer_version(version);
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
    // Values whose pages are large enough that a fetch holds at most one.
    check(&int32_random_case(), 21);
    check(&int64_random_case(), 22);
}

#[test]
fn delta_pages_after_a_dictionary_falls_back_are_read() {
    // Dictionary pages until the dictionary outgrows 256 bytes, then delta pages.
    let fallback = |version| {
        dict_properties(Compression::SNAPPY, version)
            .set_dictionary_page_size_limit(256)
            .set_encoding(ArrowEncoding::DELTA_BINARY_PACKED)
    };
    let int32 = int32_random_case();
    let int64 = int64_timestamp_case();
    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        {
            let rows = with_nulls((int32.values)(1200, 31), 30, 32);
            let (file, chunk) = int32.written_chunk("optional", &rows, fallback(version));
            let encodings = data_page_encodings(&file, 0);
            assert!(encodings.contains(Encoding::DeltaBinaryPacked));
            assert!(encodings.contains(Encoding::RleDictionary));
            assert!(!chunk.is_dictionary_encoded());
            let read = int32.assert_rows_match_arrow(&file, &chunk, &[7, 137, 1200]);
            assert_eq!(read, int32.output_rows(&rows));
        }
        let required = (int64.values)(1200, 33);
        let (file, chunk) = int64.written_chunk("required", &required, fallback(version));
        let read = int64.assert_rows_match_arrow(&file, &chunk, &[7, 1200]);
        assert_eq!(read, int64.required_output_rows(&required));
    }
}

#[test]
fn a_dictionary_codes_read_that_finds_a_delta_page_is_an_error() {
    let int64 = int64_random_case();
    let rows = (int64.values)(1200, 41);
    let properties = dict_properties(Compression::UNCOMPRESSED, WriterVersion::PARQUET_1_0)
        .set_dictionary_page_size_limit(256)
        .set_encoding(ArrowEncoding::DELTA_BINARY_PACKED);
    let file = write_file("required int64 a", &[rows], properties);
    let file = with_pages_claimed_dictionary_encoded(&file, DELTA_BINARY_PACKED);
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
fn a_delta_page_in_a_column_whose_type_does_not_allow_it_is_an_error() {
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
    let floats: Vec<f32> = (0..100_u16).map(f32::from).collect();
    let doubles: Vec<f64> = (0..100_u32).map(f64::from).collect();
    let fixed: Vec<FixedLenByteArray> = (0..100_u64)
        .map(|index| FixedLenByteArray::from(ByteArray::from(index.to_le_bytes().to_vec())))
        .collect();
    let files = [
        write_file("required boolean a", &[booleans], plain()),
        write_file("required binary a", &[strings], plain()),
        write_file("required int96 a", &[timestamps], plain()),
        write_file("required float a", &[floats], plain()),
        write_file("required double a", &[doubles], plain()),
        write_file("required fixed_len_byte_array(8) a", &[fixed], plain()),
    ];
    for written in files {
        let chunk = chunk_at(&open_file(&written), 0, 0).unwrap();
        let file = with_first_page_claimed(&written, &chunk, 100, DELTA_BINARY_PACKED);
        let expected = ReadError::Page {
            offset: chunk.byte_range().start,
            source: PageError::EncodingNotAllowed {
                encoding: Encoding::DeltaBinaryPacked,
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

/// The fields of the parquet-testing CSV `name`, a column at a time, unquoted.
///
/// The integer columns, the only ones read from these, come first in every file, ahead
/// of any string that might quote a comma.
fn csv_columns(name: &str, column_count: usize) -> Vec<Vec<String>> {
    let csv = String::from_utf8(parquet_testing_file(name)).unwrap();
    let mut columns = vec![Vec::new(); column_count];
    // The first line names the columns.
    for line in csv.lines().skip(1) {
        for (column, field) in columns.iter_mut().zip(line.split(',')) {
            column.push(field.trim_matches('"').to_owned());
        }
    }
    columns
}

/// Reads every column of the parquet-testing file `name` against arrow-rs, and the
/// integer ones against `csv` too. A column of another encoding Parkay does not read yet
/// (`DELTA_BYTE_ARRAY` strings) must say so. Returns how many columns held delta pages.
fn assert_parquet_testing_file_matches(name: &str, csv: &str) -> usize {
    let file = parquet_testing_file(name);
    let opened = open_file(&file);
    let mut delta_columns = 0;
    let column_count = opened.schema.column_count();
    let csv_columns = csv_columns(csv, column_count as usize);
    for column in 0..column_count {
        let node = opened.schema.column(column).unwrap();
        let chunk = chunk_at(&opened, 0, column).unwrap();
        let physical_type = node.physical_type().unwrap();
        let label = format!("{name}: column {column}");
        if physical_type == PhysicalType::ByteArray {
            let result = read_rows(&file, &chunk, 37, 1 << 16, ReadOptions::new());
            let Err(ReadError::Unsupported { feature, .. }) = result else {
                panic!("{label}: {result:?}");
            };
            assert_eq!(
                feature,
                Unsupported::Encoding(Encoding::DeltaByteArray),
                "{label}"
            );
            continue;
        }
        let expected = arrow_expected_rows(
            &file,
            0,
            column as usize,
            physical_type,
            chunk.definition_level_max() > 0,
            value_size(&chunk),
            false,
        );
        for batch in [1, 37, 1000] {
            let (rows, _) = read_rows(&file, &chunk, batch, 1 << 16, ReadOptions::new()).unwrap();
            assert_eq!(rows, expected, "{label}, batch {batch}");
        }
        // An empty field is a null.
        let from_csv: Vec<Option<Vec<u8>>> = csv_columns[column as usize]
            .iter()
            .map(|field| {
                (!field.is_empty()).then(|| match physical_type {
                    PhysicalType::Int32 => int32_bytes(field.parse().unwrap()),
                    _ => int64_bytes(field.parse().unwrap()),
                })
            })
            .collect();
        assert_eq!(expected, from_csv, "{label} against its CSV");
        if data_page_encodings(&file, column).contains(Encoding::DeltaBinaryPacked) {
            delta_columns += 1;
        }
    }
    delta_columns
}

#[test]
fn parquet_testing_delta_files_match_arrow_rs_and_their_csv() {
    // 65 `INT64` columns of every bit width from 0 to 64, and one `INT32`.
    assert_eq!(
        assert_parquet_testing_file_matches(
            "delta_binary_packed.parquet",
            "delta_binary_packed_expect.csv"
        ),
        66
    );
    // Nine integer columns each, beside eight `DELTA_BYTE_ARRAY` strings.
    assert_eq!(
        assert_parquet_testing_file_matches(
            "delta_encoding_required_column.parquet",
            "delta_encoding_required_column_expect.csv"
        ),
        9
    );
    assert_eq!(
        assert_parquet_testing_file_matches(
            "delta_encoding_optional_column.parquet",
            "delta_encoding_optional_column_expect.csv"
        ),
        9
    );
}
