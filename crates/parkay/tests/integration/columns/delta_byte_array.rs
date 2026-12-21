//! `DELTA_BYTE_ARRAY` column chunk tests, beside the byte-array and decimal tests every
//! encoding of their values shares: strings and `FIXED_LEN_BYTE_ARRAY` values of every
//! width with long shared prefixes, against arrow-rs, through values buffers too small for
//! them, and with rows skipped inside pages; a fallback from dictionary pages;
//! parquet-testing's files, against arrow-rs and their CSV; and the types that do not
//! allow the encoding.

use parkay::Limits;
use parkay::read::column::{
    ChunkBytes, Codecs, ColumnOutput, ColumnReader, OutputBuffer, ReadError, ReadOptions, Stopped,
    ValuesLayout,
};
use parkay::types::{Encoding, PhysicalType};
use parquet::basic::{Compression, Encoding as ArrowEncoding};
use parquet::data_type::{ByteArray, FixedLenByteArray, Int96};
use parquet::file::properties::{WriterPropertiesBuilder, WriterVersion};

use super::dictionary::{arrow_expected_rows, dict_properties};
use super::matrix::{BATCH_ROW_COUNTS, ColumnCase, SKIPS, assert_skips_leave_rows_out};
use super::support::{
    assert_parquet_testing_file_matches, chunk_at, chunk_of, configs, data_page_encodings,
    open_file, parquet_testing_file, properties, read_byte_array_chunk, read_rows, sequence,
    unpack_byte_array_rows, value_size, with_first_page_claimed, with_nulls, write_file,
};

/// `DELTA_BYTE_ARRAY` in `parquet.thrift`.
const DELTA_BYTE_ARRAY: u8 = 7;

/// `FIXED_LEN_BYTE_ARRAY` widths read: those of the constant-width kernels elsewhere (1,
/// 2, 4, 8, and 16) and others (3, 12, 20, and 33).
const FIXED_WIDTHS: [usize; 9] = [1, 2, 3, 4, 8, 12, 16, 20, 33];

/// Properties for a file of small `DELTA_BYTE_ARRAY` pages compressed with `compression`.
fn dba_properties(compression: Compression) -> WriterPropertiesBuilder {
    properties(compression).set_encoding(ArrowEncoding::DELTA_BYTE_ARRAY)
}

/// Sorted strings of path and identifier shapes, with empty and multibyte ones among
/// them: long shared prefixes, prefixes of none, and values shorter than the one before.
fn prefix_utf8_values(count: usize, seed: u64) -> Vec<ByteArray> {
    let mut strings: Vec<String> = sequence(count, seed)
        .enumerate()
        .map(|(index, word)| {
            if index % 47 == 0 {
                String::new()
            } else if index % 29 == 0 {
                format!("café/résumé/{:03}/λ{:04x}", word % 7, word & 0xFFFF)
            } else {
                format!(
                    "org.apache.parquet/region-{:02}/table-{:02}/row-{:06x}",
                    word % 5,
                    (word >> 8) % 11,
                    word & 0xFF_FFFF
                )
            }
        })
        .collect();
    strings.sort();
    strings
        .into_iter()
        .map(|string| ByteArray::from(string.into_bytes()))
        .collect()
}

/// Sorted `width`-byte values whose first half is drawn from few bytes, so consecutive
/// values share leading bytes at every width.
fn prefix_flba_values(count: usize, width: usize, seed: u64) -> Vec<FixedLenByteArray> {
    let mut values: Vec<Vec<u8>> = sequence(count, seed)
        .map(|word| {
            (0..width)
                .map(|index| {
                    if index < width / 2 {
                        ((word >> ((index % 3) * 2)) & 0x03) as u8
                    } else {
                        (word.rotate_left(u32::try_from(index * 7).unwrap()) & 0xFF) as u8
                    }
                })
                .collect()
        })
        .collect();
    values.sort();
    values
        .into_iter()
        .map(|value| FixedLenByteArray::from(ByteArray::from(value)))
        .collect()
}

/// A string column of prefix-sharing values as the shared tests see it.
fn prefix_strings_case() -> ColumnCase<ByteArray> {
    ColumnCase {
        physical_type: PhysicalType::ByteArray,
        values_layout: ValuesLayout::Variable,
        declaration: Box::new(|repetition| format!("{repetition} binary a (STRING)")),
        values: Box::new(prefix_utf8_values),
        output: Box::new(|value| value.data().to_vec()),
    }
}

/// A `FIXED_LEN_BYTE_ARRAY(width)` column of prefix-sharing values as the shared tests
/// see it.
fn prefix_flba_case(width: usize) -> ColumnCase<FixedLenByteArray> {
    ColumnCase {
        physical_type: PhysicalType::FixedLenByteArray,
        values_layout: ValuesLayout::Fixed {
            value_size: u32::try_from(width).unwrap(),
        },
        declaration: Box::new(move |repetition| {
            format!("{repetition} fixed_len_byte_array({width}) a")
        }),
        values: Box::new(move |count, seed| prefix_flba_values(count, width, seed)),
        output: Box::new(|value| value.data().to_vec()),
    }
}

#[test]
fn prefix_sharing_strings_match_arrow_rs_through_full_values_buffers() {
    let case = prefix_strings_case();
    for (compression, version) in configs() {
        let properties = || dba_properties(compression).set_writer_version(version);
        let required_rows = case.assert_matches_arrow_rs(properties, &BATCH_ROW_COUNTS);
        let (file, chunk) = case.written_chunk("required", &(case.values)(1001, 1), properties());
        assert!(data_page_encodings(&file, 0).contains(Encoding::DeltaByteArray));
        // Each full buffer asks for the rest of its page, prefixes and all.
        let options = ReadOptions::new().with_validate_utf8(true);
        for (batch, values_capacity) in [(7, 64), (320, 64), (1000, 4096)] {
            let (rows, _) = read_rows(&file, &chunk, batch, values_capacity, options).unwrap();
            assert_eq!(rows, required_rows, "{compression:?} {version:?} {batch}");
        }
    }
}

#[test]
fn prefix_sharing_fixed_len_byte_arrays_match_arrow_rs() {
    for width in FIXED_WIDTHS {
        let case = prefix_flba_case(width);
        for (compression, version) in configs() {
            let properties = || dba_properties(compression).set_writer_version(version);
            case.assert_matches_arrow_rs(properties, &BATCH_ROW_COUNTS);
        }
        let (file, _) = case.written_chunk(
            "required",
            &(case.values)(10, 1),
            dba_properties(Compression::UNCOMPRESSED),
        );
        assert!(
            data_page_encodings(&file, 0).contains(Encoding::DeltaByteArray),
            "width {width}"
        );
    }
}

#[test]
fn fixed_len_byte_array_rows_skipped_inside_pages_are_left_out() {
    for width in [3, 16] {
        let case = prefix_flba_case(width);
        let rows = with_nulls(prefix_flba_values(2000, width, 838), 40, 839);
        let properties =
            dba_properties(Compression::SNAPPY).set_writer_version(WriterVersion::PARQUET_2_0);
        let (file, chunk) = case.written_chunk("optional", &rows, properties);
        assert_skips_leave_rows_out(&file, &chunk, &case.output_rows(&rows), &SKIPS);
    }
}

#[test]
fn dictionary_fallback_to_delta_byte_array_reads_materialized() {
    let values: Vec<ByteArray> = (0..1200)
        .map(|index| ByteArray::from(format!("shared/prefix/row_{index:06}_payload").into_bytes()))
        .collect();
    let properties = dict_properties(Compression::UNCOMPRESSED, WriterVersion::PARQUET_2_0)
        .set_encoding(ArrowEncoding::DELTA_BYTE_ARRAY)
        .set_dictionary_page_size_limit(512);
    let file = write_file(
        "required binary a",
        std::slice::from_ref(&values),
        properties,
    );
    let encodings = data_page_encodings(&file, 0);
    assert!(
        encodings.contains(Encoding::DeltaByteArray),
        "expected a fallback to DELTA_BYTE_ARRAY, got {encodings:?}"
    );
    let chunk = chunk_at(&open_file(&file), 0, 0).unwrap();
    let options = ReadOptions::new().with_validate_utf8(true);
    let rows = read_byte_array_chunk(&file, &chunk, 137, 4096, options).unwrap();
    let expected: Vec<Vec<u8>> = values.iter().map(|value| value.data().to_vec()).collect();
    assert_eq!(rows, expected);
}

#[test]
fn parquet_testing_delta_files_match_arrow_rs_and_their_csv() {
    // Nine string columns.
    let string_encodings = assert_parquet_testing_file_matches(
        "delta_byte_array.parquet",
        "delta_byte_array_expect.csv",
    );
    assert_eq!(string_encodings.len(), 9);
    for column_encodings in string_encodings {
        assert!(column_encodings.contains(Encoding::DeltaByteArray));
    }
    // Nine `DELTA_BINARY_PACKED` integer columns each, beside eight strings.
    for name in [
        "delta_encoding_required_column",
        "delta_encoding_optional_column",
    ] {
        let encodings = assert_parquet_testing_file_matches(
            &format!("{name}.parquet"),
            &format!("{name}_expect.csv"),
        );
        let count = |encoding| {
            encodings
                .iter()
                .filter(|column_encodings| column_encodings.contains(encoding))
                .count()
        };
        assert_eq!(count(Encoding::DeltaBinaryPacked), 9, "{name}");
        assert_eq!(count(Encoding::DeltaByteArray), 8, "{name}");
    }
}

#[test]
fn a_page_in_a_column_whose_type_does_not_allow_it_is_an_error() {
    let props = || properties(Compression::UNCOMPRESSED);
    let files = [
        write_file("required int32 a", &[vec![1_i32, 2, 3, 4]], props()),
        write_file("required int64 a", &[vec![1_i64, 2, 3, 4]], props()),
        write_file(
            "required boolean a",
            &[vec![true, false, true, false]],
            props(),
        ),
        write_file(
            "required int96 a",
            &[vec![Int96::from(vec![0, 0, 2_440_588]); 4]],
            props(),
        ),
        // Of the widths of a `FIXED_LEN_BYTE_ARRAY` that does, but not one.
        write_file("required float a", &[vec![1.0_f32, 2.0, 3.0, 4.0]], props()),
        write_file(
            "required double a",
            &[vec![1.0_f64, 2.0, 3.0, 4.0]],
            props(),
        ),
        // A decimal in an `INT32`, unlike one in a `FIXED_LEN_BYTE_ARRAY` or `BYTE_ARRAY`.
        write_file(
            "required int32 a (DECIMAL(9, 2))",
            &[vec![100_i32, 200, 300, 400]],
            props(),
        ),
    ];
    for written in files {
        let chunk = chunk_at(&open_file(&written), 0, 0).unwrap();
        let file = with_first_page_claimed(&written, &chunk, 4, DELTA_BYTE_ARRAY);
        let expected = ReadError::Page {
            offset: chunk.byte_range().start,
            source: parkay::read::column::PageReadError::EncodingNotAllowed {
                encoding: Encoding::DeltaByteArray,
            },
        };
        assert_eq!(
            read_rows(&file, &chunk, 4, 1 << 16, ReadOptions::new()),
            Err(expected),
            "{:?}",
            chunk.physical_type()
        );
    }
}

#[test]
fn delta_byte_array_repeated_output_full_reports_exact_remaining_bytes() {
    // Single-page `DELTA_BYTE_ARRAY` column so every `OutputFull` reports the exact
    // remaining decoded value bytes of the page (cached on the first `OutputFull` and
    // decremented on every subsequent step, including steps that do not hit `OutputFull`).
    let values = prefix_utf8_values(200, 901);
    let expected: Vec<Vec<u8>> = values.iter().map(|v| v.data().to_vec()).collect();
    let total_bytes: u64 = expected.iter().map(|v| v.len() as u64).sum();
    let props = dba_properties(Compression::UNCOMPRESSED)
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_data_page_row_count_limit(10_000)
        .set_data_page_size_limit(1 << 20);
    let file = write_file("required binary a (STRING)", &[values], props);
    assert!(data_page_encodings(&file, 0).contains(Encoding::DeltaByteArray));
    let chunk = chunk_at(&open_file(&file), 0, 0).unwrap();

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(
        &chunk,
        &Limits::new(),
        ReadOptions::new().with_validate_utf8(true),
    );

    let mut values_buf = vec![0_u8; 96];
    let mut offsets_buf = vec![0_u8; (expected.len() + 1) * 4];
    let mut collected = Vec::new();
    let mut emitted_bytes = 0_u64;
    let mut full_events = 0_usize;
    let mut non_full_steps = 0_usize;

    while collected.len() < expected.len() {
        // After the first `OutputFull`, interleave a small 1-row read that fits cleanly
        // without hitting `OutputFull`, verifying the cached count still decrements.
        let ask = if full_events == 1 && non_full_steps == 0 {
            1
        } else {
            u32::try_from(expected.len() - collected.len()).unwrap()
        };
        let (rows, written, stopped) = {
            let mut out = ColumnOutput::new(&mut values_buf).with_offsets(&mut offsets_buf);
            let progress = reader
                .read(ChunkBytes::new(&file, 0), &mut codecs, &mut out, ask)
                .unwrap();
            (
                progress.row_count() as usize,
                out.values_size(),
                progress.stopped(),
            )
        };
        let written_usize = usize::try_from(written).unwrap();
        collected.extend(unpack_byte_array_rows(
            &values_buf[..written_usize],
            &offsets_buf,
            rows,
        ));
        emitted_bytes += written;
        match stopped {
            Stopped::Done => {
                non_full_steps += 1;
            }
            Stopped::ChunkEnd => break,
            Stopped::OutputFull { buffer, needed } => {
                assert_eq!(buffer, OutputBuffer::Values);
                assert_eq!(
                    u64::from(needed),
                    total_bytes - emitted_bytes,
                    "flush #{full_events}: needed must equal exact remaining page bytes"
                );
                full_events += 1;
                if rows == 0 {
                    values_buf.resize(needed as usize, 0);
                }
            }
            Stopped::MissingBytes { .. } => panic!("whole file given"),
        }
    }
    assert!(
        full_events > 5,
        "expected multiple flushes, got {full_events}"
    );
    assert!(non_full_steps >= 1);
    assert_eq!(emitted_bytes, total_bytes);
    assert_eq!(collected, expected);
}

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
