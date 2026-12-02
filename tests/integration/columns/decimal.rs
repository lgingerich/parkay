//! Decimal column chunk tests: big-endian two's-complement decimals stored in
//! `FIXED_LEN_BYTE_ARRAY` and `BYTE_ARRAY`, read as little-endian integers of 16 bytes
//! (precision up to 38, Arrow's `Decimal128`) or 32 bytes (up to 76, `Decimal256`), and
//! compared with the values arrow-rs reads. Required and nullable, PLAIN,
//! `DELTA_LENGTH_BYTE_ARRAY` and `DELTA_BYTE_ARRAY`, dictionary (materialized and as
//! codes), and falling back to PLAIN, with skips, incremental reads, the zero-copy Arrow
//! handoff, and the decimals that are turned away or fail to read.

use arrow_array::types::{Decimal128Type, Decimal256Type};
use arrow_array::{Array, Decimal128Array, Decimal256Array, PrimitiveArray};
use arrow_buffer::{BooleanBuffer, NullBuffer, ScalarBuffer, i256};
use parkay::Limits;
use parkay::column::{ChunkError, ColumnReader, ReadError, ReadOptions, Unsupported, ValuesLayout};
use parkay::metadata::{LogicalType, PhysicalType};
use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::data_type::{ByteArray, FixedLenByteArray};
use parquet::file::properties::WriterVersion;

use super::byte_array::ENCODINGS;
use super::dictionary::{dict_properties, read_as_dictionary_codes};
use super::matrix::{
    BATCH_ROW_COUNTS, ColumnCase, assert_short_values_read_nothing, read_into_arrow_buffers,
};
use super::support::{
    chunk_of, configs, decimal_output, open_file, properties, read_chunk, read_nullable_chunk,
    sequence, with_nulls, write_file, written_chunk,
};

/// `FIXED_LEN_BYTE_ARRAY` widths read, each with the most digits it holds: six convert to
/// 16 bytes and three to 32.
const FIXED_WIDTHS: [(usize, u8); 9] = [
    (1, 2),
    (2, 4),
    (5, 11),
    (9, 21),
    (15, 35),
    (16, 38),
    (17, 40),
    (24, 57),
    (32, 76),
];

/// The bytes a decimal of `precision` digits converts to.
const fn output_size(precision: u8) -> usize {
    if precision <= 38 { 16 } else { 32 }
}

/// The declaration of a decimal column of `precision` digits in a `width`-byte
/// `FIXED_LEN_BYTE_ARRAY`.
fn fixed_column(repetition: &str, width: usize, precision: u8) -> String {
    format!("{repetition} fixed_len_byte_array({width}) a (DECIMAL({precision}, 2))")
}

/// The declaration of a decimal column of `precision` digits in a `BYTE_ARRAY`.
fn byte_array_column(repetition: &str, precision: u8) -> String {
    format!("{repetition} binary a (DECIMAL({precision}, 2))")
}

/// The extremes of a `width`-byte two's-complement integer: zero, one, minus one, and the
/// least and greatest values.
fn extremes(width: usize) -> Vec<Vec<u8>> {
    let with_first = |first: u8, rest: u8| {
        let mut value = vec![rest; width];
        value[0] = first;
        value
    };
    let mut one = vec![0; width];
    one[width - 1] = 1;
    vec![
        vec![0; width],
        one,
        vec![0xFF; width],
        with_first(0x80, 0),
        with_first(0x7F, 0xFF),
    ]
}

/// `count` repeatable `width`-byte decimals, the extremes first and then values that do
/// not repeat.
fn fixed_decimals(count: usize, width: usize, seed: u64) -> Vec<FixedLenByteArray> {
    let random: Vec<u8> = sequence(count * width / 8 + 1, seed)
        .flat_map(u64::to_le_bytes)
        .collect();
    extremes(width)
        .into_iter()
        .chain(random.chunks_exact(width).map(<[u8]>::to_vec))
        .take(count)
        .map(|value| FixedLenByteArray::from(ByteArray::from(value)))
        .collect()
}

/// `value` with the leading bytes that only extend its sign taken off: the shortest
/// big-endian two's complement of the same integer, as writers store a `BYTE_ARRAY`
/// decimal.
fn minimal(value: &[u8]) -> Vec<u8> {
    let mut start = 0;
    while start + 1 < value.len() {
        let is_sign_byte = (value[start] == 0 && value[start + 1] & 0x80 == 0)
            || (value[start] == 0xFF && value[start + 1] & 0x80 != 0);
        if !is_sign_byte {
            break;
        }
        start += 1;
    }
    value[start..].to_vec()
}

/// `count` repeatable `BYTE_ARRAY` decimals of at most `size_max` bytes: the empty value,
/// the extremes in minimal and in full length, then values of every length up to
/// `size_max`, minimal or not.
fn byte_array_decimals(count: usize, size_max: usize, seed: u64) -> Vec<ByteArray> {
    let random: Vec<u8> = sequence(count * size_max / 8 + 1, seed)
        .flat_map(u64::to_le_bytes)
        .collect();
    let fixed = extremes(size_max);
    let mut values: Vec<Vec<u8>> = vec![Vec::new()];
    values.extend(fixed.iter().map(|value| minimal(value)));
    values.extend(fixed);
    values.extend(
        random
            .chunks_exact(size_max)
            .enumerate()
            .map(|(index, value)| {
                let value = &value[..=(index % size_max)];
                if index % 3 == 0 {
                    minimal(value)
                } else {
                    value.to_vec()
                }
            }),
    );
    values
        .into_iter()
        .take(count)
        .map(ByteArray::from)
        .collect()
}

/// A decimal column of `precision` digits in a `width`-byte `FIXED_LEN_BYTE_ARRAY` as the
/// shared tests see it: read as the integer arrow-rs reads it as.
pub(super) fn fixed_case(width: usize, precision: u8) -> ColumnCase<FixedLenByteArray> {
    let size = output_size(precision);
    ColumnCase {
        physical_type: PhysicalType::FixedLenByteArray,
        values_layout: ValuesLayout::Fixed {
            value_size: u32::try_from(size).unwrap(),
        },
        declaration: Box::new(move |repetition| fixed_column(repetition, width, precision)),
        values: Box::new(move |count, seed| fixed_decimals(count, width, seed)),
        output: Box::new(move |value| decimal_output(value.data(), size)),
    }
}

/// A decimal column of `precision` digits in a `BYTE_ARRAY`, of values up to `size_max`
/// bytes, as the shared tests see it.
fn byte_array_case(precision: u8, size_max: usize) -> ColumnCase<ByteArray> {
    let size = output_size(precision);
    ColumnCase {
        physical_type: PhysicalType::ByteArray,
        values_layout: ValuesLayout::Fixed {
            value_size: u32::try_from(size).unwrap(),
        },
        declaration: Box::new(move |repetition| byte_array_column(repetition, precision)),
        values: Box::new(move |count, seed| byte_array_decimals(count, size_max, seed)),
        output: Box::new(move |value| decimal_output(value.data(), size)),
    }
}

#[test]
fn fixed_len_byte_array_decimals_match_arrow_rs() {
    // The encodings of a `FIXED_LEN_BYTE_ARRAY`'s pages that store the values themselves.
    for encoding in [Encoding::PLAIN, Encoding::DELTA_BYTE_ARRAY] {
        for (width, precision) in FIXED_WIDTHS {
            let case = fixed_case(width, precision);
            for (compression, version) in configs() {
                let properties = || {
                    properties(compression)
                        .set_writer_version(version)
                        .set_encoding(encoding)
                };
                case.assert_matches_arrow_rs(properties, &BATCH_ROW_COUNTS);
            }
        }
    }
}

#[test]
fn byte_array_decimals_match_arrow_rs() {
    // Values of every length up to 16 bytes (precision 38) and up to 32 (precision 60),
    // minimal and not, and empty values, which read as zero.
    for encoding in ENCODINGS {
        for (precision, size_max) in [(38, 16), (60, 32)] {
            let case = byte_array_case(precision, size_max);
            for (compression, version) in configs() {
                let properties = || {
                    properties(compression)
                        .set_writer_version(version)
                        .set_encoding(encoding)
                };
                let required = case.assert_matches_arrow_rs(properties, &BATCH_ROW_COUNTS);
                assert_eq!(required[0], Some(vec![0; output_size(precision)]));
            }
        }
    }
}

#[test]
fn decimal_dictionaries_are_converted_once_and_read_as_codes() {
    for (compression, version) in configs() {
        for (width, precision) in [(5, 11), (16, 38), (24, 57)] {
            fixed_case(width, precision)
                .assert_dictionary_read_and_read_as_codes(compression, version);
        }
        for (precision, size_max) in [(38, 16), (60, 32)] {
            byte_array_case(precision, size_max)
                .assert_dictionary_read_and_read_as_codes(compression, version);
        }
    }
}

#[test]
fn decimal_dictionaries_fall_back_to_plain() {
    for (width, precision) in [(9, 21), (16, 38), (24, 57)] {
        fixed_case(width, precision).assert_dictionary_falls_back_to_plain();
    }
    byte_array_case(38, 16).assert_dictionary_falls_back_to_plain();
}

#[test]
fn decimal_skipped_rows_are_left_out() {
    fixed_case(9, 21).assert_skipped_rows_are_left_out();
    fixed_case(24, 57).assert_skipped_rows_are_left_out();
    byte_array_case(38, 16).assert_skipped_rows_are_left_out();
}

#[test]
fn a_decimal_chunk_is_read_from_the_bytes_each_call_asks_for() {
    fixed_case(5, 11).assert_read_from_the_bytes_each_call_asks_for();
    byte_array_case(70, 32).assert_read_from_the_bytes_each_call_asks_for();
}

/// What an Arrow adapter does: Arrow allocates the buffers, Parkay fills them, and the
/// same allocations become a `Decimal128Array` or a `Decimal256Array`.
#[test]
fn output_is_an_arrow_decimal_array_without_a_copy() {
    {
        let rows = with_nulls(fixed_decimals(1003, 16, 61), 25, 62);
        let (file, chunk) = fixed_case(16, 38).written_chunk(
            "optional",
            &rows,
            properties(Compression::ZSTD(ZstdLevel::default())),
        );
        let buffers = read_into_arrow_buffers(&file, &chunk, rows.len());
        let values_pointer = buffers.values.as_ptr();
        let validity_pointer = buffers.validity.as_ptr();
        let nulls = NullBuffer::new(BooleanBuffer::new(buffers.validity.into(), 0, rows.len()));
        let array = PrimitiveArray::<Decimal128Type>::try_new(
            ScalarBuffer::new(buffers.values.into(), 0, rows.len()),
            Some(nulls),
        )
        .unwrap()
        .with_precision_and_scale(38, 2)
        .unwrap();
        assert_eq!(array.values().inner().as_ptr(), values_pointer);
        assert_eq!(
            array.nulls().unwrap().inner().inner().as_ptr(),
            validity_pointer
        );
        let expected: Decimal128Array = rows
            .iter()
            .map(|row| {
                row.as_ref().map(|value| {
                    let bytes = decimal_output(value.data(), 16);
                    i128::from_le_bytes(bytes.try_into().unwrap())
                })
            })
            .collect::<Decimal128Array>()
            .with_precision_and_scale(38, 2)
            .unwrap();
        assert_eq!(array, expected);
    }
    let rows = with_nulls(byte_array_decimals(1003, 32, 63), 25, 64);
    let (file, chunk) = byte_array_case(76, 32).written_chunk(
        "optional",
        &rows,
        properties(Compression::SNAPPY).set_writer_version(WriterVersion::PARQUET_2_0),
    );
    let buffers = read_into_arrow_buffers(&file, &chunk, rows.len());
    let values_pointer = buffers.values.as_ptr();
    let nulls = NullBuffer::new(BooleanBuffer::new(buffers.validity.into(), 0, rows.len()));
    let array = PrimitiveArray::<Decimal256Type>::try_new(
        ScalarBuffer::new(buffers.values.into(), 0, rows.len()),
        Some(nulls),
    )
    .unwrap()
    .with_precision_and_scale(76, 2)
    .unwrap();
    assert_eq!(array.values().inner().as_ptr(), values_pointer);
    let expected: Decimal256Array = rows
        .iter()
        .map(|row| {
            row.as_ref().map(|value| {
                let bytes = decimal_output(value.data(), 32);
                i256::from_le_bytes(bytes.try_into().unwrap())
            })
        })
        .collect::<Decimal256Array>()
        .with_precision_and_scale(76, 2)
        .unwrap();
    assert_eq!(array, expected);
}

#[test]
fn decimal_output_too_small_reads_nothing() {
    let rows = with_nulls(fixed_decimals(100, 5, 71), 20, 72);
    let (file, chunk) =
        fixed_case(5, 11).written_chunk("optional", &rows, properties(Compression::UNCOMPRESSED));
    let mut reader = ColumnReader::new();
    reader.begin(&chunk, &Limits::new(), ReadOptions::new());
    // Sized by the output's 16 bytes a row, not the 5 stored.
    assert_short_values_read_nothing(&mut reader, &file, &chunk, 10, 160);
}

/// The error of reading a `BYTE_ARRAY` decimal of `value_size` bytes into an integer of
/// `value_size_max`, at any page.
fn is_too_wide<T>(result: &Result<T, ReadError>, value_size: u32, value_size_max: u32) -> bool {
    matches!(
        result,
        Err(ReadError::DecimalTooWide { value_size: found, value_size_max: max, .. })
            if *found == value_size && *max == value_size_max
    )
}

#[test]
fn a_byte_array_decimal_longer_than_its_integer_is_an_error() {
    let mut values = byte_array_decimals(600, 16, 81);
    values[450] = ByteArray::from(vec![0x80; 17]);
    for (compression, version) in configs().into_iter().take(2) {
        let plain = || properties(compression).set_writer_version(version);
        // Required and nullable PLAIN pages, whatever the batch.
        {
            let declaration = byte_array_column("required", 38);
            let (file, chunk) = written_chunk(&declaration, &values, plain());
            for batch in [7, 1000] {
                assert!(is_too_wide(&read_chunk(&file, &chunk, batch), 17, 16));
            }
        }
        {
            let mut rows = with_nulls(values.clone(), 30, 82);
            rows[450] = Some(values[450].clone());
            let declaration = byte_array_column("optional", 38);
            let (file, chunk) = written_chunk(&declaration, &rows, plain());
            assert!(is_too_wide(&read_nullable_chunk(&file, &chunk, 64), 17, 16));
        }
        // A dictionary holding it fails as it is loaded, in a read and in `read_dictionary`.
        let (file, chunk) = written_chunk(
            &byte_array_column("required", 38),
            &values,
            dict_properties(compression, version),
        );
        assert!(chunk.is_dictionary_encoded());
        assert!(is_too_wide(&read_chunk(&file, &chunk, 100), 17, 16));
        let codes = read_as_dictionary_codes(&file, &chunk, 100, 64, ReadOptions::new());
        assert!(is_too_wide(&codes, 17, 16));
    }
    // A 32-byte integer takes 32 bytes, and no more.
    let mut wide = byte_array_decimals(100, 32, 83);
    wide[50] = ByteArray::from(vec![0x7F; 33]);
    let (file, chunk) = written_chunk(
        &byte_array_column("required", 60),
        &wide,
        properties(Compression::UNCOMPRESSED),
    );
    assert!(is_too_wide(&read_chunk(&file, &chunk, 100), 33, 32));
}

#[test]
fn decimals_no_arrow_integer_holds_are_turned_away() {
    let turned_away = |declaration: &str, write: &dyn Fn() -> Vec<u8>, scale, precision| {
        let file = write();
        assert_eq!(
            chunk_of(&open_file(&file), 0),
            Err(ChunkError::Unsupported(Unsupported::LogicalType(
                LogicalType::Decimal { scale, precision }
            ))),
            "{declaration}"
        );
    };
    let plain = || properties(Compression::UNCOMPRESSED);
    // Wider than the integer its precision converts to.
    for (width, precision) in [(17, 38), (33, 76)] {
        let declaration = fixed_column("required", width, precision);
        let write = || write_file(&declaration, &[fixed_decimals(10, width, 91)], plain());
        turned_away(&declaration, &write, 2, i32::from(precision));
    }
    // More digits than any Arrow decimal holds.
    {
        let declaration = fixed_column("required", 33, 77);
        let write = || write_file(&declaration, &[fixed_decimals(10, 33, 92)], plain());
        turned_away(&declaration, &write, 2, 77);
    }
    let declaration = byte_array_column("optional", 77);
    let write = || {
        write_file(
            &declaration,
            &[with_nulls(byte_array_decimals(10, 16, 93), 50, 94)],
            plain(),
        )
    };
    turned_away(&declaration, &write, 2, 77);
}
