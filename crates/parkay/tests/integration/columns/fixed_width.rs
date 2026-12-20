//! Fixed-width column chunk tests: `FIXED_LEN_BYTE_ARRAY` (values read as stored across
//! every width a writer uses, required/nullable, PLAIN/dictionary, zero-copy Arrow handoff)
//! and `INT96` (12-byte timestamps converted to 8-byte LE nanoseconds since the Unix epoch).
//! Decimals, which are converted, live in `decimal.rs`.

use parkay::Limits;
use parkay::read::column::{ColumnReader, ReadOptions, ValuesLayout};
use parkay::read::metadata::{FooterError, OpenError, PhysicalType, SchemaProblem, open};
use parquet::basic::Compression;
use parquet::data_type::{ByteArray, FixedLenByteArray, Int96};
use parquet::file::properties::WriterVersion;

use super::dictionary::dict_properties;
use super::matrix::{BATCH_ROW_COUNTS, ColumnCase, assert_short_values_read_nothing};
use super::support::{
    assert_round_trip, configs, int96_output, properties, sequence, with_nulls, with_run_nulls,
    write_file,
};

/// The widths read: one byte, float16 (2), an odd width (3), `INTERVAL` (12), UUID (16),
/// and widths no specialized kernel covers (20, 33).
const WIDTHS: [usize; 7] = [1, 2, 3, 12, 16, 20, 33];

/// The Julian day number of the Unix epoch.
const JULIAN_DAY_OF_UNIX_EPOCH: u32 = 2_440_588;

/// Nanoseconds in a day.
const NANOSECONDS_PER_DAY: u64 = 86_400_000_000_000;

/// The column declaration for `width`-byte values, annotated where a logical type has
/// that width.
fn flba_column(repetition: &str, width: usize) -> String {
    let annotation = match width {
        2 => " (FLOAT16)",
        12 => " (INTERVAL)",
        16 => " (UUID)",
        _ => "",
    };
    format!("{repetition} fixed_len_byte_array({width}) a{annotation}")
}

/// `count` repeatable `width`-byte values that do not repeat.
fn flba_values(count: usize, width: usize, seed: u64) -> Vec<FixedLenByteArray> {
    let bytes: Vec<u8> = sequence(count * width / 8 + 1, seed)
        .flat_map(u64::to_le_bytes)
        .collect();
    bytes
        .chunks_exact(width)
        .take(count)
        .map(|value| FixedLenByteArray::from(ByteArray::from(value.to_vec())))
        .collect()
}

/// A column of `width`-byte values as the shared tests see it: read as stored.
pub(super) fn flba_case(width: usize) -> ColumnCase<FixedLenByteArray> {
    ColumnCase {
        physical_type: PhysicalType::FixedLenByteArray,
        values_layout: ValuesLayout::Fixed {
            value_size: u32::try_from(width).unwrap(),
        },
        declaration: Box::new(move |repetition| flba_column(repetition, width)),
        values: Box::new(move |count, seed| flba_values(count, width, seed)),
        output: Box::new(|value| value.data().to_vec()),
    }
}

#[test]
fn fixed_len_byte_array_columns_round_trip() {
    for width in WIDTHS {
        for (compression, version) in configs() {
            let properties = || properties(compression).set_writer_version(version);
            let required = [
                flba_values(1001, width, 1),
                flba_values(1, width, 2),
                vec![],
            ];
            assert_round_trip(&flba_column("required", width), &required, properties());
            let nullable = [
                // No nulls (the copy and decompress-into-output paths), all nulls, half
                // random nulls, runs of nulls, and mostly nulls.
                with_nulls(flba_values(700, width, 3), 0, 4),
                vec![None; 650],
                with_nulls(flba_values(1001, width, 5), 50, 6),
                with_run_nulls(flba_values(1003, width, 7), 8),
                with_nulls(flba_values(900, width, 9), 90, 10),
            ];
            assert_round_trip(&flba_column("optional", width), &nullable, properties());
        }
    }
}

#[test]
fn fixed_len_byte_array_dictionaries_materialized_and_as_codes() {
    for width in [2, 16, 20] {
        let case = flba_case(width);
        for (compression, version) in configs() {
            case.assert_dictionary_read_and_read_as_codes(compression, version);
        }
    }
}

#[test]
fn fixed_len_byte_array_dictionary_of_runs_and_one_entry() {
    // Long repeated runs fill rows from one entry, in blocks with and without nulls.
    for width in [3, 16] {
        let case = flba_case(width);
        let runs: Vec<FixedLenByteArray> = flba_values(8, width, 31)
            .into_iter()
            .flat_map(|value| std::iter::repeat_n(value, 300))
            .collect();
        let rows = with_run_nulls(runs.clone(), 32);
        let one_entry = vec![flba_values(1, width, 33)[0].clone(); 700];
        for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
            let dictionary = || dict_properties(Compression::UNCOMPRESSED, version);
            {
                let (file, chunk) = case.written_chunk("required", &runs, dictionary());
                case.assert_rows_match_arrow(&file, &chunk, &[1000]);
            }
            {
                let (file, chunk) = case.written_chunk("optional", &rows, dictionary());
                case.assert_rows_match_arrow(&file, &chunk, &[777]);
            }
            let (file, chunk) = case.written_chunk(
                "required",
                &one_entry,
                dict_properties(Compression::SNAPPY, version),
            );
            assert_eq!(
                case.assert_rows_match_arrow(&file, &chunk, &[131]),
                case.required_output_rows(&one_entry)
            );
        }
    }
}

#[test]
fn fixed_len_byte_array_dictionary_falls_back_to_plain() {
    for width in [16, 20] {
        flba_case(width).assert_dictionary_falls_back_to_plain();
    }
}

#[test]
fn fixed_len_byte_array_skipped_rows_are_left_out() {
    flba_case(20).assert_skipped_rows_are_left_out();
}

#[test]
fn zero_length_fixed_len_byte_arrays_are_turned_away() {
    let empty_values = vec![FixedLenByteArray::from(ByteArray::from(Vec::new())); 10];
    let zero_length = write_file(
        "required fixed_len_byte_array(0) a",
        &[empty_values],
        properties(Compression::UNCOMPRESSED),
    );
    let err = open(&zero_length, zero_length.len() as u64, &Limits::new(), None).unwrap_err();
    assert!(matches!(
        err,
        OpenError::Footer {
            source: FooterError::Schema {
                problem: SchemaProblem::LengthMissing,
                element: 1,
            },
            ..
        }
    ));
}

/// An `INT96` of `nanoseconds_of_day` (taken as 64 bits) and `julian_day`.
fn int96(nanoseconds_of_day: u64, julian_day: u32) -> Int96 {
    let mut value = Int96::new();
    let [low, high] = [nanoseconds_of_day, nanoseconds_of_day >> 32]
        .map(|half| u32::try_from(half & u64::from(u32::MAX)).unwrap());
    value.set_data(low, high, julian_day);
    value
}

/// Timestamps no reading should get wrong: the epoch, either side of it, the first day of
/// the Julian count and before it (a negative day), the edges of the nanosecond range,
/// and dates and times far outside it, which wrap.
fn edge_timestamps() -> Vec<Int96> {
    vec![
        int96(0, JULIAN_DAY_OF_UNIX_EPOCH),
        int96(1, JULIAN_DAY_OF_UNIX_EPOCH),
        int96(NANOSECONDS_PER_DAY - 1, JULIAN_DAY_OF_UNIX_EPOCH - 1),
        int96(12_345, 2_299_161), // 1582-10-15, the first Gregorian day.
        int96(0, 0),
        int96(7, u32::MAX),                                       // Julian day -1.
        int96(7, i32::MIN.cast_unsigned()),                       // The least day.
        int96(0, 2_440_588 + 106_751), // 2262-04-11, near the top of the range.
        int96(0, 2_440_588 - 106_752), // 1677-09-21, near the bottom.
        int96(0, 2_440_588 + 200_000), // Year 2517: wraps.
        int96(0, 1_000_000),           // Year -1975: wraps.
        int96(5 * NANOSECONDS_PER_DAY, JULIAN_DAY_OF_UNIX_EPOCH), // Past the day's end.
        int96(u64::MAX, JULIAN_DAY_OF_UNIX_EPOCH), // Negative nanoseconds.
        int96(u64::MAX >> 1, i32::MAX.cast_unsigned()),
    ]
}

/// `count` repeatable timestamps, the edges first and then dates within about 55 years of
/// the epoch.
fn timestamps(count: usize, seed: u64) -> Vec<Int96> {
    let random = sequence(count, seed).map(|random| {
        let day = JULIAN_DAY_OF_UNIX_EPOCH + u32::try_from((random >> 40) % 20_000).unwrap();
        int96(random % NANOSECONDS_PER_DAY, day)
    });
    edge_timestamps()
        .into_iter()
        .chain(random)
        .take(count)
        .collect()
}

/// An `INT96` column as the shared tests see it: read as 8-byte nanoseconds.
fn int96_case() -> ColumnCase<Int96> {
    ColumnCase {
        physical_type: PhysicalType::Int96,
        values_layout: ValuesLayout::Fixed { value_size: 8 },
        declaration: Box::new(|repetition| format!("{repetition} int96 a")),
        values: Box::new(timestamps),
        output: Box::new(int96_output),
    }
}

#[test]
fn int96_timestamps_match_arrow_rs() {
    let case = int96_case();
    for (compression, version) in configs() {
        let properties = || properties(compression).set_writer_version(version);
        case.assert_matches_arrow_rs(properties, &BATCH_ROW_COUNTS);
    }
}

#[test]
fn int96_dictionaries_are_converted_once_and_read_as_codes() {
    let case = int96_case();
    for (compression, version) in configs() {
        case.assert_dictionary_read_and_read_as_codes(compression, version);
    }
}

#[test]
fn int96_dictionaries_fall_back_to_plain() {
    int96_case().assert_dictionary_falls_back_to_plain();
}

#[test]
fn int96_skipped_rows_are_left_out() {
    int96_case().assert_skipped_rows_are_left_out();
}

#[test]
fn int96_output_too_small_reads_nothing() {
    let (file, chunk) = int96_case().written_chunk(
        "required",
        &timestamps(100, 71),
        properties(Compression::UNCOMPRESSED),
    );
    let mut reader = ColumnReader::new();
    reader.begin(&chunk, &Limits::new(), ReadOptions::new());
    // Sized by the output's 8 bytes a row, not the 12 stored.
    assert_short_values_read_nothing(&mut reader, &file, &chunk, 10, 80);
}
