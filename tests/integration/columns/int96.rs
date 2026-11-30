//! `INT96` column chunk tests: 12-byte timestamps (nanoseconds within the day, then the
//! Julian day) read as 8-byte little-endian nanoseconds since the Unix epoch, compared with
//! the nanosecond timestamps arrow-rs reads, out-of-range dates wrapping as they do there.
//! Required and nullable, PLAIN, dictionary (materialized and as codes), and falling back
//! to PLAIN, with skips, incremental reads, and the zero-copy Arrow handoff.

use arrow_array::types::TimestampNanosecondType;
use arrow_array::{Array, PrimitiveArray, TimestampNanosecondArray};
use arrow_buffer::{BooleanBuffer, NullBuffer, ScalarBuffer};
use parkay::Limits;
use parkay::column::{ColumnReader, ReadOptions, ValuesLayout};
use parkay::metadata::PhysicalType;
use parquet::basic::Compression;
use parquet::data_type::Int96;
use parquet::file::properties::WriterVersion;

use super::matrix::{
    BATCH_ROW_COUNTS, ColumnCase, assert_short_values_read_nothing, read_into_arrow_buffers,
};
use super::support::{codecs, configs, int96_output, properties, sequence, with_nulls};

/// The Julian day number of the Unix epoch.
const JULIAN_DAY_OF_UNIX_EPOCH: u32 = 2_440_588;

/// Nanoseconds in a day.
const NANOSECONDS_PER_DAY: u64 = 86_400_000_000_000;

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
fn case() -> ColumnCase<Int96> {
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
    let case = case();
    for (compression, version) in configs() {
        let properties = || properties(compression).set_writer_version(version);
        case.assert_matches_arrow_rs(properties, &BATCH_ROW_COUNTS);
    }
}

#[test]
fn int96_timestamps_read_with_every_codec() {
    let case = case();
    for compression in codecs() {
        let rows = with_nulls(timestamps(1000, 11), 20, 12);
        let properties = properties(compression).set_writer_version(WriterVersion::PARQUET_2_0);
        let (file, chunk) = case.written_chunk("optional", &rows, properties);
        let read = case.assert_rows_match_arrow(&file, &chunk, &[333]);
        assert_eq!(read, case.output_rows(&rows));
    }
}

#[test]
fn int96_dictionaries_are_converted_once_and_read_as_codes() {
    let case = case();
    for (compression, version) in configs() {
        case.assert_dictionary_read_and_read_as_codes(compression, version);
    }
}

#[test]
fn int96_dictionaries_fall_back_to_plain() {
    case().assert_dictionary_falls_back_to_plain();
}

#[test]
fn int96_skipped_rows_are_left_out() {
    case().assert_skipped_rows_are_left_out();
}

#[test]
fn an_int96_chunk_is_read_from_the_bytes_each_call_asks_for() {
    case().assert_read_from_the_bytes_each_call_asks_for();
}

/// What an Arrow adapter does: Arrow allocates the buffers, Parkay fills them, and the
/// same allocations become a `TimestampNanosecondArray`.
#[test]
fn output_is_an_arrow_timestamp_array_without_a_copy() {
    let rows = with_nulls(timestamps(1003, 61), 25, 62);
    let (file, chunk) = case().written_chunk("optional", &rows, properties(Compression::LZ4_RAW));
    let buffers = read_into_arrow_buffers(&file, &chunk, rows.len());
    let values_pointer = buffers.values.as_ptr();
    let validity_pointer = buffers.validity.as_ptr();
    let nulls = NullBuffer::new(BooleanBuffer::new(buffers.validity.into(), 0, rows.len()));
    let array = PrimitiveArray::<TimestampNanosecondType>::try_new(
        ScalarBuffer::new(buffers.values.into(), 0, rows.len()),
        Some(nulls),
    )
    .unwrap();
    assert_eq!(array.values().inner().as_ptr(), values_pointer);
    assert_eq!(
        array.nulls().unwrap().inner().inner().as_ptr(),
        validity_pointer
    );
    let expected: TimestampNanosecondArray = rows
        .iter()
        .map(|row| row.as_ref().map(Int96::to_nanos))
        .collect();
    assert_eq!(array, expected);
}

#[test]
fn int96_output_too_small_reads_nothing() {
    let (file, chunk) = case().written_chunk(
        "required",
        &timestamps(100, 71),
        properties(Compression::UNCOMPRESSED),
    );
    let mut reader = ColumnReader::new();
    reader.begin(&chunk, &Limits::new(), ReadOptions::new());
    // Sized by the output's 8 bytes a row, not the 12 stored.
    assert_short_values_read_nothing(&mut reader, &file, &chunk, 10, 80);
}
