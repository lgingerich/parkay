//! `ALP` column chunk tests: `FLOAT` and `DOUBLE` values (clean decimals, mixed decimals
//! with IEEE-754 exceptions including custom NaN payloads / `-0.0` / `±Inf` / subnormals,
//! constant runs, high-entropy values), written by arrow-rs and read against arrow-rs:
//! required and nullable, version 1 and 2 pages, every codec, small pages and odd batch
//! sizes, skips, reads from the bytes each call asks for, a fallback from dictionary
//! pages, parquet-testing's `alp_extended.zstd.parquet` (bit-for-bit across all 5 row
//! groups and 8 columns, including NaN payloads), and the pages a column's type does not
//! allow.

use std::path::Path;

use parkay::column::{PageError, ReadError, ReadOptions, ValuesLayout};
use parkay::metadata::{Encoding, PhysicalType};
use parquet::basic::{Compression, Encoding as ArrowEncoding};
use parquet::data_type::{ByteArray, DoubleType, FixedLenByteArray, FloatType, Int96};
use parquet::file::properties::{WriterPropertiesBuilder, WriterVersion};

use super::dictionary::{dict_properties, read_as_dictionary_codes};
use super::matrix::{
    BATCH_ROW_COUNTS, ColumnCase, SKIPS, assert_rows_read_from_requested_bytes,
    assert_skips_leave_rows_out,
};
use super::support::{
    ParquetScalar, arrow_rows_at, chunk_at, codecs, configs, data_page_encodings, open_file,
    properties, read_rows, sequence, with_first_page_claimed, with_nulls,
    with_pages_claimed_dictionary_encoded, write_file,
};

/// `ALP` in `parquet.thrift`.
const ALP_ENCODING: u8 = 10;

/// Properties for a file of `ALP` data pages compressed with `compression`.
fn alp_properties(compression: Compression) -> WriterPropertiesBuilder {
    properties(compression).set_encoding(ArrowEncoding::ALP)
}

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

fn f32_bytes(value: f32) -> Vec<u8> {
    value.to_le_bytes().to_vec()
}

fn f64_bytes(value: f64) -> Vec<u8> {
    value.to_le_bytes().to_vec()
}

/// Clean 2-decimal `FLOAT` values: ALP encodes them with zero exceptions and narrow deltas.
fn float_decimal_case() -> ColumnCase<f32> {
    case(
        PhysicalType::Float,
        "{} float a",
        4,
        |count, seed| {
            sequence(count, seed)
                .map(|word| {
                    let cents = i32::try_from(word % 200_000).unwrap() - 100_000;
                    #[expect(clippy::cast_precision_loss, reason = "test generator")]
                    {
                        (cents as f32) * 0.01
                    }
                })
                .collect()
        },
        f32_bytes,
    )
}

/// `FLOAT` decimals mixed with ~5% IEEE-754 exceptions (custom NaN payloads, `-0.0`,
/// `±Inf`, subnormals, high-precision floats).
fn float_exceptions_case() -> ColumnCase<f32> {
    case(
        PhysicalType::Float,
        "{} float a",
        4,
        |count, seed| {
            let specials: [u32; 8] = [
                0x7FC0_0000,
                0x7FC0_DEAD,
                0xFFC0_0001,
                f32::INFINITY.to_bits(),
                f32::NEG_INFINITY.to_bits(),
                (-0.0_f32).to_bits(),
                1e-40_f32.to_bits(),
                std::f32::consts::PI.to_bits(),
            ];
            sequence(count, seed)
                .enumerate()
                .map(|(i, word)| {
                    if i % 19 == 0 {
                        f32::from_bits(specials[(i / 19) % specials.len()])
                    } else {
                        let tenths = i32::try_from(word % 40_000).unwrap() - 20_000;
                        #[expect(clippy::cast_precision_loss, reason = "test generator")]
                        {
                            (tenths as f32) * 0.1
                        }
                    }
                })
                .collect()
        },
        f32_bytes,
    )
}

/// Constant `FLOAT` values: ALP encodes them with `bit_width == 0`.
fn float_constant_case() -> ColumnCase<f32> {
    case(
        PhysicalType::Float,
        "{} float a",
        4,
        |count, seed| {
            let base = if seed % 2 == 0 { 42.25_f32 } else { -12.5_f32 };
            vec![base; count]
        },
        f32_bytes,
    )
}

/// Clean 4-decimal `DOUBLE` values: ALP encodes them with zero exceptions and narrow deltas.
fn double_decimal_case() -> ColumnCase<f64> {
    case(
        PhysicalType::Double,
        "{} double a",
        8,
        |count, seed| {
            sequence(count, seed)
                .map(|word| {
                    let basis = i64::try_from(word % 2_000_000).unwrap() - 1_000_000;
                    #[expect(clippy::cast_precision_loss, reason = "test generator")]
                    {
                        (basis as f64) * 0.0001
                    }
                })
                .collect()
        },
        f64_bytes,
    )
}

/// `DOUBLE` decimals mixed with ~5% IEEE-754 exceptions (custom NaN payloads, `-0.0`,
/// `±Inf`, subnormals, irrational values).
fn double_exceptions_case() -> ColumnCase<f64> {
    case(
        PhysicalType::Double,
        "{} double a",
        8,
        |count, seed| {
            let specials: [u64; 8] = [
                0x7FF8_0000_0000_0000,
                0x7FF8_00DE_ADBE_EF00,
                0xFFF8_0000_0000_0001,
                f64::INFINITY.to_bits(),
                f64::NEG_INFINITY.to_bits(),
                (-0.0_f64).to_bits(),
                5e-324_f64.to_bits(),
                std::f64::consts::PI.to_bits(),
            ];
            sequence(count, seed)
                .enumerate()
                .map(|(i, word)| {
                    if i % 17 == 0 {
                        f64::from_bits(specials[(i / 17) % specials.len()])
                    } else {
                        let units = i64::try_from(word % 500_000).unwrap() - 250_000;
                        #[expect(clippy::cast_precision_loss, reason = "test generator")]
                        {
                            (units as f64) * 0.001
                        }
                    }
                })
                .collect()
        },
        f64_bytes,
    )
}

/// Constant `DOUBLE` values: ALP encodes them with `bit_width == 0`.
fn double_constant_case() -> ColumnCase<f64> {
    case(
        PhysicalType::Double,
        "{} double a",
        8,
        |count, seed| {
            let base = if seed % 2 == 0 {
                1234.5678_f64
            } else {
                -0.0625_f64
            };
            vec![base; count]
        },
        f64_bytes,
    )
}

fn assert_alp_case_matches_arrow_rs<T: ParquetScalar>(
    case: &ColumnCase<T>,
    properties: impl Fn() -> WriterPropertiesBuilder,
) {
    let required = (case.values)(10, 99);
    let (file, _) = case.written_chunk("required", &required, properties());
    assert!(data_page_encodings(&file, 0).contains(Encoding::Alp));
    case.assert_matches_arrow_rs(properties, &BATCH_ROW_COUNTS);
}

#[test]
fn alp_float_and_double_columns_match_arrow_rs() {
    for (compression, version) in configs() {
        let properties = || alp_properties(compression).set_writer_version(version);
        assert_alp_case_matches_arrow_rs(&float_decimal_case(), properties);
        assert_alp_case_matches_arrow_rs(&float_exceptions_case(), properties);
        assert_alp_case_matches_arrow_rs(&float_constant_case(), properties);
        assert_alp_case_matches_arrow_rs(&double_decimal_case(), properties);
        assert_alp_case_matches_arrow_rs(&double_exceptions_case(), properties);
        assert_alp_case_matches_arrow_rs(&double_constant_case(), properties);
    }
}

#[test]
fn alp_every_codec_and_writer_version_matches_arrow_rs() {
    let doubles = double_exceptions_case();
    for compression in codecs() {
        for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
            let properties = || alp_properties(compression).set_writer_version(version);
            let rows = with_nulls((doubles.values)(1050, 7), 30, 8);
            let (file, chunk) = doubles.written_chunk("optional", &rows, properties());
            let read = doubles.assert_rows_match_arrow(&file, &chunk, &[7, 1024]);
            assert_eq!(
                read,
                doubles.output_rows(&rows),
                "{compression:?} {version:?}"
            );
        }
    }
}

#[test]
fn alp_all_null_pages_match_arrow_rs() {
    let floats = float_decimal_case();
    let doubles = double_decimal_case();
    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        let properties = || alp_properties(Compression::SNAPPY).set_writer_version(version);
        {
            let null_f32: Vec<Option<f32>> = vec![None; 500];
            let (file, chunk) = floats.written_chunk("optional", &null_f32, properties());
            assert_eq!(
                floats.assert_rows_match_arrow(&file, &chunk, &[1, 13, 500]),
                vec![None; 500]
            );
        }

        let null_f64: Vec<Option<f64>> = vec![None; 500];
        let (file, chunk) = doubles.written_chunk("optional", &null_f64, properties());
        assert_eq!(
            doubles.assert_rows_match_arrow(&file, &chunk, &[1, 13, 500]),
            vec![None; 500]
        );
    }
}

#[test]
fn alp_small_pages_and_odd_batches() {
    let tiny = |version| {
        alp_properties(Compression::SNAPPY)
            .set_writer_version(version)
            .set_write_batch_size(13)
            .set_data_page_row_count_limit(13)
    };
    let floats = float_exceptions_case();
    let doubles = double_exceptions_case();
    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        {
            let rows = with_nulls((floats.values)(301, 1), 30, 2);
            let (file, chunk) = floats.written_chunk("optional", &rows, tiny(version));
            let read = floats.assert_rows_match_arrow(&file, &chunk, &[1, 3, 17, 301]);
            assert_eq!(read, floats.output_rows(&rows));
        }

        let req = (doubles.values)(301, 3);
        let (file, chunk) = doubles.written_chunk("required", &req, tiny(version));
        let read = doubles.assert_rows_match_arrow(&file, &chunk, &[3, 11, 29]);
        assert_eq!(read, doubles.required_output_rows(&req));
    }
}

#[test]
fn alp_skipped_rows_are_left_out() {
    fn check<T: ParquetScalar>(case: &ColumnCase<T>, seed: u64) {
        for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
            let properties = alp_properties(Compression::LZ4_RAW).set_writer_version(version);
            let rows = with_nulls((case.values)(2500, seed), 40, seed + 1);
            let (file, chunk) = case.written_chunk("optional", &rows, properties);
            let expected = case.assert_rows_match_arrow(&file, &chunk, &[]);
            assert_eq!(expected, case.output_rows(&rows));
            assert_skips_leave_rows_out(&file, &chunk, &expected, &SKIPS);
        }
        let required = (case.values)(2500, seed + 2);
        let properties = alp_properties(Compression::UNCOMPRESSED);
        let (file, chunk) = case.written_chunk("required", &required, properties);
        let expected = case.required_output_rows(&required);
        assert_skips_leave_rows_out(&file, &chunk, &expected, &SKIPS);
    }
    check(&float_decimal_case(), 11);
    check(&float_exceptions_case(), 12);
    check(&double_decimal_case(), 13);
    check(&double_exceptions_case(), 14);
}

#[test]
fn alp_chunks_are_read_from_the_bytes_each_call_asks_for() {
    fn check<T: ParquetScalar>(case: &ColumnCase<T>, seed: u64) {
        for (compression, version) in configs().into_iter().take(2) {
            let properties = || alp_properties(compression).set_writer_version(version);
            let label = format!("{compression:?} {version:?}");
            {
                let required = (case.values)(2500, seed);
                let (file, chunk) = case.written_chunk("required", &required, properties());
                let expected = case.required_output_rows(&required);
                assert_rows_read_from_requested_bytes(&file, &chunk, 500, &expected, &label);
            }

            let rows = with_nulls((case.values)(2503, seed + 1), 30, seed + 2);
            let (file, chunk) = case.written_chunk("optional", &rows, properties());
            let expected = case.output_rows(&rows);
            assert_rows_read_from_requested_bytes(&file, &chunk, 503, &expected, &label);
            assert_rows_read_from_requested_bytes(&file, &chunk, 7, &expected, &label);
        }
    }
    check(&float_exceptions_case(), 21);
    check(&double_exceptions_case(), 22);
}

#[test]
fn alp_pages_after_a_dictionary_falls_back_are_read() {
    let fallback = |version| {
        dict_properties(Compression::SNAPPY, version)
            .set_dictionary_page_size_limit(256)
            .set_encoding(ArrowEncoding::ALP)
    };
    let floats = float_exceptions_case();
    let doubles = double_exceptions_case();
    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        {
            let rows = with_nulls((floats.values)(1200, 31), 30, 32);
            let (file, chunk) = floats.written_chunk("optional", &rows, fallback(version));
            let encodings = data_page_encodings(&file, 0);
            assert!(encodings.contains(Encoding::Alp));
            assert!(encodings.contains(Encoding::RleDictionary));
            assert!(!chunk.is_dictionary_encoded());
            let read = floats.assert_rows_match_arrow(&file, &chunk, &[7, 137, 1200]);
            assert_eq!(read, floats.output_rows(&rows));
        }

        let req = (doubles.values)(1200, 33);
        let (file, chunk) = doubles.written_chunk("required", &req, fallback(version));
        let read = doubles.assert_rows_match_arrow(&file, &chunk, &[7, 1200]);
        assert_eq!(read, doubles.required_output_rows(&req));
    }
}

#[test]
fn a_dictionary_codes_read_that_finds_an_alp_page_is_an_error() {
    let doubles = double_decimal_case();
    let rows = (doubles.values)(1200, 41);
    let properties = dict_properties(Compression::UNCOMPRESSED, WriterVersion::PARQUET_1_0)
        .set_dictionary_page_size_limit(256)
        .set_encoding(ArrowEncoding::ALP);
    let file = write_file("required double a", &[rows], properties);
    let file = with_pages_claimed_dictionary_encoded(&file, ALP_ENCODING);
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
fn an_alp_page_in_a_column_whose_type_does_not_allow_it_is_an_error() {
    let plain = || properties(Compression::UNCOMPRESSED).set_data_page_row_count_limit(1000);
    let booleans: Vec<bool> = (0..100).map(|index| index % 3 == 0).collect();
    let int32s: Vec<i32> = (0..100).collect();
    let int64s: Vec<i64> = (0..100).collect();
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
    let fixed: Vec<FixedLenByteArray> = (0..100_u64)
        .map(|index| FixedLenByteArray::from(ByteArray::from(index.to_le_bytes().to_vec())))
        .collect();
    let files = [
        write_file("required boolean a", &[booleans], plain()),
        write_file("required int32 a", &[int32s], plain()),
        write_file("required int64 a", &[int64s], plain()),
        write_file("required binary a", &[strings], plain()),
        write_file("required int96 a", &[timestamps], plain()),
        write_file("required fixed_len_byte_array(8) a", &[fixed], plain()),
    ];
    for written in files {
        let chunk = chunk_at(&open_file(&written), 0, 0).unwrap();
        let file = with_first_page_claimed(&written, &chunk, 100, ALP_ENCODING);
        let expected = ReadError::Page {
            offset: chunk.byte_range().start,
            source: PageError::EncodingNotAllowed {
                encoding: Encoding::Alp,
            },
        };
        let result = read_rows(&file, &chunk, 10, 1 << 16, ReadOptions::new());
        assert_eq!(result, Err(expected), "{:?}", chunk.physical_type());
        let mut reader = parkay::column::ColumnReader::new();
        reader.begin(&chunk, &parkay::Limits::new(), ReadOptions::new());
        let skipped = reader.skip(parkay::column::ChunkBytes::new(&file, 0), 10);
        assert_eq!(skipped, Err(expected));
    }
}

#[test]
fn parquet_testing_alp_extended_matches_plain_and_arrow_rs_bit_for_bit() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("testdata/parquet-testing/data/alp_extended.zstd.parquet");
    let file = std::fs::read(&path).expect("alp_extended.zstd.parquet fixture must exist");
    let opened = open_file(&file);
    let rg_count = opened.metadata.row_group_count();
    let col_count = opened.metadata.column_count();
    assert_eq!(rg_count, 5);
    assert_eq!(col_count, 8);

    // Interleaved layout:
    //   0: float_plain,    1: double_plain,
    //   2: float_alp_1024, 3: double_alp_1024,
    //   4: float_alp_4096, 5: double_alp_4096,
    //   6: float_alp_32,   7: double_alp_32
    let mut saw_custom_nan_f32 = false;
    let mut saw_custom_nan_f64 = false;
    for rg in 0..rg_count {
        let mut float_columns: Vec<Vec<Option<Vec<u8>>>> = Vec::with_capacity(4);
        let mut double_columns: Vec<Vec<Option<Vec<u8>>>> = Vec::with_capacity(4);
        for col in 0..col_count {
            let chunk = chunk_at(&opened, rg, col).unwrap();
            let nullable = chunk.definition_level_max() > 0;
            let arrow_rows = match chunk.physical_type() {
                PhysicalType::Float => {
                    arrow_rows_at::<FloatType>(&file, (rg as usize, col as usize), nullable, |v| {
                        v.to_le_bytes().to_vec()
                    })
                }
                PhysicalType::Double => {
                    arrow_rows_at::<DoubleType>(&file, (rg as usize, col as usize), nullable, |v| {
                        v.to_le_bytes().to_vec()
                    })
                }
                other => panic!("unexpected physical type {other:?}"),
            };
            for batch in [13, 257, 4096] {
                let (got, _) =
                    read_rows(&file, &chunk, batch, 1 << 20, ReadOptions::new()).unwrap();
                assert_eq!(
                    got, arrow_rows,
                    "alp_extended rg={rg} col={col} batch={batch}"
                );
            }
            // Exercise intra- and cross-vector skips in the real fixture too.
            let n = u32::try_from(arrow_rows.len()).unwrap();
            let mut skip_plan = vec![
                (0, 17.min(n), n.saturating_sub(17).min(15)),
                (n / 3, (n / 5).max(1).min(n - n / 3), n / 4),
                (n.saturating_sub(1), 1, 0),
            ];
            if n >= 2600 {
                skip_plan.push((1025, 37, 1500));
            }
            assert_skips_leave_rows_out(&file, &chunk, &arrow_rows, &skip_plan);
            match chunk.physical_type() {
                PhysicalType::Float => float_columns.push(arrow_rows),
                PhysicalType::Double => double_columns.push(arrow_rows),
                other => panic!("unexpected physical type {other:?}"),
            }
        }
        assert_eq!(float_columns.len(), 4);
        assert_eq!(double_columns.len(), 4);

        // Every ALP column in the same row group must match its PLAIN sibling bit-for-bit
        // (including all custom NaN bit patterns, -0.0, ±Inf, and subnormals).
        for alp_idx in 1..4 {
            assert_eq!(
                float_columns[alp_idx], float_columns[0],
                "rg={rg} float ALP col {alp_idx} != float_plain"
            );
            assert_eq!(
                double_columns[alp_idx], double_columns[0],
                "rg={rg} double ALP col {alp_idx} != double_plain"
            );
        }
        // Confirm the fixture actually contained distinct custom NaN bit patterns.
        for bytes in float_columns[1].iter().flatten() {
            let bits = u32::from_le_bytes(bytes.as_slice().try_into().unwrap());
            if bits == 0x7FC0_DEAD {
                saw_custom_nan_f32 = true;
            }
        }
        for bytes in double_columns[1].iter().flatten() {
            let bits = u64::from_le_bytes(bytes.as_slice().try_into().unwrap());
            if bits == 0x7FF8_00DE_ADBE_EF00 {
                saw_custom_nan_f64 = true;
            }
        }
    }
    assert!(
        saw_custom_nan_f32,
        "expected custom f32 NaN payload in fixture"
    );
    assert!(
        saw_custom_nan_f64,
        "expected custom f64 NaN payload in fixture"
    );
}
