//! `FIXED_LEN_BYTE_ARRAY` column chunk tests: values read as stored, `type_length` bytes
//! per row (Arrow's `FixedSizeBinary` layout), for every width a writer uses, required
//! and nullable, PLAIN and dictionary-encoded, with the zero-copy Arrow handoff and the
//! columns that are turned away. Decimals, which are converted, are in `decimal.rs`.

use parkay::Limits;
use parkay::column::ValuesLayout;
use parkay::metadata::{FooterError, OpenError, PhysicalType, SchemaProblem, open};
use parquet::basic::Compression;
use parquet::data_type::{ByteArray, FixedLenByteArray};
use parquet::file::properties::WriterVersion;

use super::dictionary::dict_properties;
use super::matrix::ColumnCase;
use super::support::{
    assert_round_trip, configs, properties, sequence, with_nulls, with_run_nulls, write_file,
};

/// The widths read: one byte, float16 (2), an odd width (3), `INTERVAL` (12), UUID (16),
/// and widths no specialized kernel covers (20, 33).
const WIDTHS: [usize; 7] = [1, 2, 3, 12, 16, 20, 33];

/// The column declaration for `width`-byte values, annotated where a logical type has
/// that width.
fn column(repetition: &str, width: usize) -> String {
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
pub(super) fn case(width: usize) -> ColumnCase<FixedLenByteArray> {
    ColumnCase {
        physical_type: PhysicalType::FixedLenByteArray,
        values_layout: ValuesLayout::Fixed {
            value_size: u32::try_from(width).unwrap(),
        },
        declaration: Box::new(move |repetition| column(repetition, width)),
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
            assert_round_trip(&column("required", width), &required, properties());
            let nullable = [
                // No nulls (the copy and decompress-into-output paths), all nulls, half
                // random nulls, runs of nulls, and mostly nulls.
                with_nulls(flba_values(700, width, 3), 0, 4),
                vec![None; 650],
                with_nulls(flba_values(1001, width, 5), 50, 6),
                with_run_nulls(flba_values(1003, width, 7), 8),
                with_nulls(flba_values(900, width, 9), 90, 10),
            ];
            assert_round_trip(&column("optional", width), &nullable, properties());
        }
    }
}

#[test]
fn fixed_len_byte_array_dictionaries_materialized_and_as_codes() {
    for width in [2, 16, 20] {
        let case = case(width);
        for (compression, version) in configs() {
            case.assert_dictionary_read_and_read_as_codes(compression, version);
        }
    }
}

#[test]
fn fixed_len_byte_array_dictionary_of_runs_and_one_entry() {
    // Long repeated runs fill rows from one entry, in blocks with and without nulls.
    for width in [3, 16] {
        let case = case(width);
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
        case(width).assert_dictionary_falls_back_to_plain();
    }
}

#[test]
fn fixed_len_byte_array_skipped_rows_are_left_out() {
    case(20).assert_skipped_rows_are_left_out();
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
