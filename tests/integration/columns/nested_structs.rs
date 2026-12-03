//! Optional-struct (`definition_level_max > 1`, `repetition_level_max == 0`) column chunk
//! integration tests: multi-depth definition levels, ancestor validity bitmaps, all
//! physical types and encodings, edge-case pages, `OutputFull` rollback, skipping,
//! zero-copy Arrow buffer assembly, and `parquet-testing` fixtures.

use std::fmt::Write as _;
use std::sync::Arc;

use arrow_array::{Array, Int32Array, Int64Array, StringArray};
use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use parkay::Limits;
use parkay::column::{
    AncestorValidity, Chunk, ChunkBytes, Codecs, ColumnOutput, ColumnReader, ReadError,
    ReadOptions, Stopped, ValuesLayout,
};
use parkay::metadata::PhysicalType;
use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::data_type::{
    BoolType, ByteArray, ByteArrayType, DoubleType, FixedLenByteArray, FixedLenByteArrayType,
    FloatType, Int32Type, Int64Type, Int96, Int96Type,
};
use parquet::file::properties::{WriterProperties, WriterPropertiesBuilder, WriterVersion};
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;

use super::dictionary::arrow_expected_rows;
use super::support::{
    BYTE_ARRAY_VALUES_CAPACITY, OutputBuffers, ParquetScalar, arrow_read_raw, bit_at,
    boolean_output, chunk_at, chunk_of, configs, open_file, parquet_testing_file, properties,
    read_rows, sequence, value_size,
};

// ---------------------------------------------------------------------------
// Nested fixture writer & ancestor-aware Parkay test driver
// ---------------------------------------------------------------------------

/// Writes a single-leaf Parquet file whose schema is `message m { <schema_body> }` using
/// explicit definition levels (`0..=def_max`) and dense present values.
fn write_nested_column<T: ParquetScalar>(
    schema_body: &str,
    dense_values: &[T],
    def_levels: &[i16],
    props: WriterPropertiesBuilder,
) -> Vec<u8> {
    let schema = Arc::new(parse_message_type(&format!("message m {{ {schema_body} }}")).unwrap());
    let mut file = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut file, schema, Arc::new(props.build())).unwrap();
    let mut row_group = writer.next_row_group().unwrap();
    let mut col_writer = row_group.next_column().unwrap().unwrap();
    col_writer
        .typed::<T::Data>()
        .write_batch(dense_values, Some(def_levels), None)
        .unwrap();
    col_writer.close().unwrap();
    row_group.close().unwrap();
    writer.close().unwrap();
    file
}

/// Builds a schema string of `depth` nested optional groups wrapping `leaf_decl`.
///
/// For `depth == 2` and `"optional int32 x"`, returns
/// `"optional group g0 { optional group g1 { optional int32 x; } }"` (`def_max == 3`).
fn nested_optional_schema(depth: u8, leaf_decl: &str) -> String {
    let mut out = String::new();
    for level in 0..depth {
        write!(out, "optional group g{level} {{ ").unwrap();
    }
    out.push_str(leaf_decl);
    out.push(';');
    for _ in 0..depth {
        out.push_str(" }");
    }
    out
}

/// Generates `count` deterministic definition levels in `0..=def_max`, alternating short
/// bit-packed runs with longer repeated runs so both RLE and bit-packed encodings appear.
fn mixed_def_levels(count: usize, def_max: u8, seed: u64) -> Vec<i16> {
    let mut levels = Vec::with_capacity(count);
    let mut rng = sequence(usize::MAX, seed);
    let modulus = u64::from(def_max) + 1;
    while levels.len() < count {
        let r = rng.next().unwrap();
        let val = i16::try_from((r >> 8) % modulus).unwrap();
        let run_len = if r & 1 == 0 {
            1
        } else {
            usize::try_from((r >> 1) % 24 + 8).unwrap()
        };
        let take = run_len.min(count - levels.len());
        levels.extend(std::iter::repeat_n(val, take));
    }
    levels
}

/// Builds writer properties for encoding tests with a 200-row data page limit.
fn encoding_props(
    ver: WriterVersion,
    dict: bool,
    enc: Encoding,
    comp: Compression,
) -> WriterPropertiesBuilder {
    WriterProperties::builder()
        .set_writer_version(ver)
        .set_dictionary_enabled(dict)
        .set_encoding(enc)
        .set_compression(comp)
        .set_data_page_row_count_limit(200)
}

/// Result of reading a chunk with ancestor validity for a set of thresholds.
struct NestedReadResult {
    rows: Vec<Option<Vec<u8>>>,
    leaf_null_count: u32,
    ancestor_valid: Vec<Vec<bool>>,
    ancestor_null_counts: Vec<u32>,
}

/// Reads all of `chunk` (after optionally skipping `skip_rows`) in batches of
/// `batch_row_count` via `ColumnOutput::with_ancestors` and `ColumnReader::read`,
/// returning decoded leaf rows, leaf null count, and per-threshold ancestor validity
/// booleans and summed null counts.
fn read_rows_with_ancestors(
    file: &[u8],
    chunk: &Chunk,
    thresholds: &[u8],
    skip_rows: u32,
    batch_row_count: u32,
    values_capacity: usize,
    options: ReadOptions,
) -> Result<NestedReadResult, ReadError> {
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(chunk, &Limits::new(), options);
    if skip_rows > 0 {
        let skipped = reader.skip(ChunkBytes::new(file, 0), skip_rows)?;
        assert_eq!(skipped.row_count(), skip_rows);
    }

    let mut buffers = OutputBuffers::new(chunk, batch_row_count as usize, values_capacity);
    let anc_bytes_len = (batch_row_count as usize).div_ceil(8);
    let mut anc_bufs: Vec<Vec<u8>> = thresholds
        .iter()
        .map(|_| vec![0xAA; anc_bytes_len])
        .collect();
    let mut decoded_rows = Vec::new();
    let mut total_leaf_nulls = 0_u32;
    let mut ancestor_valid: Vec<Vec<bool>> = thresholds.iter().map(|_| Vec::new()).collect();
    let mut ancestor_null_counts = vec![0_u32; thresholds.len()];

    loop {
        for buf in &mut anc_bufs {
            buf.fill(0xAA);
        }
        let (progress, values_size, batch_anc_nulls) = {
            let mut ancestors: Vec<AncestorValidity<'_>> = thresholds
                .iter()
                .zip(anc_bufs.iter_mut())
                .map(|(&threshold, buf)| AncestorValidity::new(threshold, buf))
                .collect();
            let mut output = buffers.output().with_ancestors(&mut ancestors);
            let progress = reader.read(
                ChunkBytes::new(file, 0),
                &mut codecs,
                &mut output,
                batch_row_count,
            )?;
            let values_size = output.values_size();
            let batch_anc_nulls: Vec<u32> = output
                .ancestors()
                .iter()
                .map(AncestorValidity::null_count)
                .collect();
            (progress, values_size, batch_anc_nulls)
        };
        let rows = progress.row_count();

        let batch = buffers.rows(rows as usize, values_size);
        let batch_nulls = batch.iter().filter(|row| row.is_none()).count();
        assert_eq!(batch_nulls, progress.null_count() as usize);
        decoded_rows.extend(batch);
        total_leaf_nulls += progress.null_count();

        for (idx, buf) in anc_bufs.iter().enumerate() {
            let mut batch_anc_null = 0_u32;
            for row in 0..rows as usize {
                let valid = bit_at(buf, row);
                ancestor_valid[idx].push(valid);
                if !valid {
                    batch_anc_null += 1;
                }
            }
            assert_eq!(
                batch_anc_null, batch_anc_nulls[idx],
                "ancestor threshold {} null count mismatch",
                thresholds[idx]
            );
            ancestor_null_counts[idx] += batch_anc_nulls[idx];
        }

        match progress.stopped() {
            Stopped::Done => {}
            Stopped::ChunkEnd => {
                return Ok(NestedReadResult {
                    rows: decoded_rows,
                    leaf_null_count: total_leaf_nulls,
                    ancestor_valid,
                    ancestor_null_counts,
                });
            }
            Stopped::MissingBytes { .. } => panic!("full file provided"),
            Stopped::OutputFull { needed } => {
                assert_eq!(chunk.values_layout(), ValuesLayout::Variable);
                if rows == 0 {
                    buffers = OutputBuffers::new(chunk, batch_row_count as usize, needed as usize);
                }
            }
        }
    }
}

/// Checks that `result` matches `expected_rows` and `expected_def_levels` for every
/// threshold in `thresholds`.
fn assert_nested_matches(
    result: &NestedReadResult,
    expected_rows: &[Option<Vec<u8>>],
    expected_def_levels: &[i16],
    thresholds: &[u8],
    label: &str,
) {
    assert_eq!(result.rows, expected_rows, "{label}: leaf rows");
    let want_leaf_nulls =
        u32::try_from(expected_rows.iter().filter(|r| r.is_none()).count()).unwrap();
    assert_eq!(
        result.leaf_null_count, want_leaf_nulls,
        "{label}: leaf nulls"
    );
    for (idx, &threshold) in thresholds.iter().enumerate() {
        let want_valid: Vec<bool> = expected_def_levels
            .iter()
            .map(|&lvl| lvl >= i16::from(threshold))
            .collect();
        let want_nulls = u32::try_from(want_valid.iter().filter(|&&v| !v).count()).unwrap();
        assert_eq!(
            result.ancestor_valid[idx], want_valid,
            "{label}: ancestor threshold {threshold}"
        );
        assert_eq!(
            result.ancestor_null_counts[idx], want_nulls,
            "{label}: ancestor threshold {threshold} null count"
        );
    }
}

/// Verifies a single-column `def_max == 2` file against `arrow-rs` and `def_levels`.
fn verify_def_max_2(
    file: &[u8],
    phys: PhysicalType,
    is_decimal: bool,
    def_levels: &[i16],
    label: &str,
) {
    let chunk = chunk_of(&open_file(file), 0).unwrap();
    assert_eq!(chunk.definition_level_max(), 2, "{label}");
    let expected = if phys == PhysicalType::Boolean {
        super::support::arrow_rows_at::<BoolType>(file, (0, 0), true, |&v| boolean_output(v))
    } else {
        arrow_expected_rows(file, 0, 0, phys, true, value_size(&chunk), is_decimal)
    };
    let thresholds = [1_u8, 2];
    for batch in [17_u32, 320, 1000] {
        let res = read_rows_with_ancestors(
            file,
            &chunk,
            &thresholds,
            0,
            batch,
            BYTE_ARRAY_VALUES_CAPACITY,
            ReadOptions::new(),
        )
        .unwrap();
        assert_nested_matches(&res, &expected, def_levels, &thresholds, label);
    }
}

/// Returns `arrow-rs` definition levels for `(row_group, column)` regardless of physical type.
fn arrow_def_levels_for_type(
    file: &[u8],
    row_group: usize,
    column: usize,
    phys: PhysicalType,
) -> Vec<i16> {
    match phys {
        PhysicalType::Boolean => arrow_read_raw::<BoolType>(file, row_group, column, true).1,
        PhysicalType::Int32 => arrow_read_raw::<Int32Type>(file, row_group, column, true).1,
        PhysicalType::Int64 => arrow_read_raw::<Int64Type>(file, row_group, column, true).1,
        PhysicalType::Int96 => arrow_read_raw::<Int96Type>(file, row_group, column, true).1,
        PhysicalType::Float => arrow_read_raw::<FloatType>(file, row_group, column, true).1,
        PhysicalType::Double => arrow_read_raw::<DoubleType>(file, row_group, column, true).1,
        PhysicalType::ByteArray => arrow_read_raw::<ByteArrayType>(file, row_group, column, true).1,
        PhysicalType::FixedLenByteArray => {
            arrow_read_raw::<FixedLenByteArrayType>(file, row_group, column, true).1
        }
    }
}

// ---------------------------------------------------------------------------
// Multi-depth optional structs & ancestor threshold tests
// ---------------------------------------------------------------------------

#[test]
fn multi_depth_optional_structs_match_arrow_rs_and_all_ancestor_thresholds() {
    // Depths cover bit widths 1 (def_max 1, required leaf inside optional struct),
    // 2 (def_max 2, 3), 3 (def_max 4), 4 (def_max 8), 5 (def_max 16), and 8 (def_max 128).
    let cases: &[(String, u8)] = &[
        ("optional group g { required int32 a; }".to_owned(), 1),
        (
            "optional group a { required group b { optional int32 x; } }".to_owned(),
            2,
        ),
        (nested_optional_schema(2, "optional int32 a"), 3),
        (nested_optional_schema(3, "optional int32 a"), 4),
        (nested_optional_schema(7, "optional int32 a"), 8),
        (nested_optional_schema(15, "optional int32 a"), 16),
        (nested_optional_schema(127, "optional int32 a"), 128),
    ];

    for (case_idx, (schema, def_max)) in cases.iter().enumerate() {
        let def_levels = mixed_def_levels(730, *def_max, 1000 + case_idx as u64);
        let present = def_levels
            .iter()
            .filter(|&&lvl| lvl == i16::from(*def_max))
            .count();
        let dense: Vec<i32> = (0..present)
            .map(|i| i32::try_from(i).unwrap() * 13 - 500)
            .collect();
        let expected_rows: Vec<Option<Vec<u8>>> = {
            let mut iter = dense.iter();
            def_levels
                .iter()
                .map(|&lvl| {
                    (lvl == i16::from(*def_max))
                        .then(|| iter.next().unwrap().to_le_bytes().to_vec())
                })
                .collect()
        };

        let mut thresholds: Vec<u8> = if *def_max <= 8 {
            (1..=*def_max).collect()
        } else {
            vec![1, 2, *def_max / 4, *def_max / 2, *def_max - 1, *def_max]
        };
        thresholds.dedup();

        for (compression, version) in configs() {
            let props = properties(compression).set_writer_version(version);
            let file = write_nested_column(schema, &dense, &def_levels, props);
            let chunk = chunk_of(&open_file(&file), 0).unwrap();
            assert_eq!(chunk.definition_level_max(), *def_max);

            let (_, arrow_defs, arrow_max) = arrow_read_raw::<Int32Type>(&file, 0, 0, true);
            assert_eq!(arrow_max, i16::from(*def_max));
            assert_eq!(arrow_defs, def_levels);

            for batch in [1_u32, 7, 63, 64, 65, 320, 2000] {
                let res = read_rows_with_ancestors(
                    &file,
                    &chunk,
                    &thresholds,
                    0,
                    batch,
                    0,
                    ReadOptions::new(),
                )
                .unwrap();
                assert_nested_matches(
                    &res,
                    &expected_rows,
                    &def_levels,
                    &thresholds,
                    &format!("def_max={def_max} {compression:?} {version:?} batch={batch}"),
                );
            }
        }
    }
}

#[test]
fn accumulating_multiple_reads_with_ancestors_into_same_buffers() {
    // Tests non-zero starting `bit_offset` inside `ColumnOutput` and `AncestorValidity`
    // across consecutive calls before flushing.
    let schema = nested_optional_schema(2, "optional int32 a");
    let def_levels = mixed_def_levels(500, 3, 2024);
    let present = def_levels.iter().filter(|&&l| l == 3).count();
    let dense: Vec<i32> = (0..present)
        .map(|i| i32::try_from(i).unwrap() * 3 + 7)
        .collect();
    let file = write_nested_column(
        &schema,
        &dense,
        &def_levels,
        properties(Compression::SNAPPY).set_writer_version(WriterVersion::PARQUET_2_0),
    );
    let chunk = chunk_of(&open_file(&file), 0).unwrap();
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), ReadOptions::new());

    let n = 500_usize;
    let mut values = vec![0xDE_u8; n * 4];
    let mut leaf_val = vec![0x55_u8; n.div_ceil(8)];
    let mut outer_buf = vec![0xAA_u8; n.div_ceil(8)];
    let mut inner_buf = vec![0xAA_u8; n.div_ceil(8)];
    let (leaf_nulls, outer_nulls, inner_nulls) = {
        let mut ancestors = [
            AncestorValidity::new(1, &mut outer_buf),
            AncestorValidity::new(2, &mut inner_buf),
        ];
        let mut output = ColumnOutput::new(&mut values)
            .with_validity(&mut leaf_val)
            .with_ancestors(&mut ancestors);
        let steps = [1_u32, 2, 5, 7, 13, 64, 65, 19, 123, 201];
        let mut total = 0_u32;
        for step in steps {
            let p = reader
                .read(ChunkBytes::new(&file, 0), &mut codecs, &mut output, step)
                .unwrap();
            assert_eq!(p.row_count(), step);
            total += step;
            assert_eq!(output.row_count(), total);
        }
        (
            output.null_count(),
            output.ancestors()[0].null_count(),
            output.ancestors()[1].null_count(),
        )
    };

    let mut dense_iter = dense.iter();
    let mut want_leaf_nulls = 0_u32;
    let mut want_outer_nulls = 0_u32;
    let mut want_inner_nulls = 0_u32;
    for (row, &lvl) in def_levels.iter().enumerate() {
        assert_eq!(bit_at(&leaf_val, row), lvl == 3);
        assert_eq!(bit_at(&outer_buf, row), lvl >= 1);
        assert_eq!(bit_at(&inner_buf, row), lvl >= 2);
        if lvl == 3 {
            let v = i32::from_le_bytes(values[row * 4..(row + 1) * 4].try_into().unwrap());
            assert_eq!(v, *dense_iter.next().unwrap());
        } else {
            want_leaf_nulls += 1;
        }
        if lvl < 1 {
            want_outer_nulls += 1;
        }
        if lvl < 2 {
            want_inner_nulls += 1;
        }
    }
    assert!(dense_iter.next().is_none());
    assert_eq!(leaf_nulls, want_leaf_nulls);
    assert_eq!(outer_nulls, want_outer_nulls);
    assert_eq!(inner_nulls, want_inner_nulls);
}

// ---------------------------------------------------------------------------
// All physical types & encodings in optional structs
// ---------------------------------------------------------------------------

#[test]
fn optional_struct_integer_encodings() {
    let def_levels = mixed_def_levels(640, 2, 3001);
    let present = def_levels.iter().filter(|&&l| l == 2).count();

    let i32_vals: Vec<i32> = (0..present)
        .map(|i| i32::try_from(i % 19).unwrap() * 17)
        .collect();
    for (enc, dict, ver) in [
        (Encoding::PLAIN, false, WriterVersion::PARQUET_1_0),
        (Encoding::PLAIN, true, WriterVersion::PARQUET_2_0),
        (
            Encoding::DELTA_BINARY_PACKED,
            false,
            WriterVersion::PARQUET_2_0,
        ),
        (
            Encoding::BYTE_STREAM_SPLIT,
            false,
            WriterVersion::PARQUET_2_0,
        ),
    ] {
        let props = encoding_props(ver, dict, enc, Compression::SNAPPY);
        let file = write_nested_column(
            "optional group s { optional int32 a; }",
            &i32_vals,
            &def_levels,
            props,
        );
        verify_def_max_2(
            &file,
            PhysicalType::Int32,
            false,
            &def_levels,
            &format!("i32 {enc:?} dict={dict}"),
        );
    }

    let i64_vals: Vec<i64> = (0..present)
        .map(|i| i64::try_from(i).unwrap() * 100_003)
        .collect();
    for enc in [Encoding::DELTA_BINARY_PACKED, Encoding::BYTE_STREAM_SPLIT] {
        let props = encoding_props(WriterVersion::PARQUET_2_0, false, enc, Compression::LZ4_RAW);
        let file = write_nested_column(
            "optional group s { optional int64 a; }",
            &i64_vals,
            &def_levels,
            props,
        );
        verify_def_max_2(
            &file,
            PhysicalType::Int64,
            false,
            &def_levels,
            &format!("i64 {enc:?}"),
        );
    }
}

#[test]
fn optional_struct_float_and_boolean_encodings() {
    let def_levels = mixed_def_levels(640, 2, 3003);
    let present = def_levels.iter().filter(|&&l| l == 2).count();

    let f32_vals: Vec<f32> = (0..present)
        .map(|i| f32::from(u16::try_from(i % 13).unwrap()) * 0.25)
        .collect();
    let f64_vals: Vec<f64> = (0..present)
        .map(|i| f64::from(u16::try_from(i % 17).unwrap()) * 1.125)
        .collect();
    let zstd = Compression::ZSTD(ZstdLevel::default());
    for enc in [Encoding::PLAIN, Encoding::BYTE_STREAM_SPLIT] {
        let f_file = write_nested_column(
            "optional group s { optional float a; }",
            &f32_vals,
            &def_levels,
            encoding_props(WriterVersion::PARQUET_2_0, false, enc, zstd),
        );
        verify_def_max_2(
            &f_file,
            PhysicalType::Float,
            false,
            &def_levels,
            &format!("f32 {enc:?}"),
        );

        let d_file = write_nested_column(
            "optional group s { optional double a; }",
            &f64_vals,
            &def_levels,
            encoding_props(WriterVersion::PARQUET_2_0, false, enc, zstd),
        );
        verify_def_max_2(
            &d_file,
            PhysicalType::Double,
            false,
            &def_levels,
            &format!("f64 {enc:?}"),
        );
    }

    let bool_vals: Vec<bool> = (0..present).map(|i| (i * 7 + 1) % 3 == 0).collect();
    for (enc, ver) in [
        (Encoding::PLAIN, WriterVersion::PARQUET_1_0),
        (Encoding::RLE, WriterVersion::PARQUET_2_0),
    ] {
        let file = write_nested_column(
            "optional group s { optional boolean a; }",
            &bool_vals,
            &def_levels,
            encoding_props(ver, false, enc, Compression::SNAPPY),
        );
        verify_def_max_2(
            &file,
            PhysicalType::Boolean,
            false,
            &def_levels,
            &format!("bool {enc:?}"),
        );
    }
}

#[test]
fn optional_struct_binary_and_fixed_encodings() {
    let def_levels = mixed_def_levels(640, 2, 3002);
    let present = def_levels.iter().filter(|&&l| l == 2).count();

    let ba_vals: Vec<ByteArray> = (0..present)
        .map(|i| ByteArray::from(format!("prefix_{:02}_item_{}", i % 9, i % 23).into_bytes()))
        .collect();
    for (enc, dict, ver) in [
        (Encoding::PLAIN, false, WriterVersion::PARQUET_1_0),
        (Encoding::PLAIN, true, WriterVersion::PARQUET_2_0),
        (
            Encoding::DELTA_LENGTH_BYTE_ARRAY,
            false,
            WriterVersion::PARQUET_2_0,
        ),
        (
            Encoding::DELTA_BYTE_ARRAY,
            false,
            WriterVersion::PARQUET_2_0,
        ),
    ] {
        let file = write_nested_column(
            "optional group s { optional binary a (UTF8); }",
            &ba_vals,
            &def_levels,
            encoding_props(ver, dict, enc, Compression::SNAPPY),
        );
        verify_def_max_2(
            &file,
            PhysicalType::ByteArray,
            false,
            &def_levels,
            &format!("ba {enc:?} dict={dict}"),
        );
    }

    let flba_vals: Vec<FixedLenByteArray> = (0..present)
        .map(|i| {
            let mut b = [0_u8; 6];
            b[0] = u8::try_from(i % 11).unwrap();
            b[5] = u8::try_from((i * 3) % 251).unwrap();
            FixedLenByteArray::from(b.to_vec())
        })
        .collect();
    for (enc, dict) in [
        (Encoding::PLAIN, false),
        (Encoding::PLAIN, true),
        (Encoding::BYTE_STREAM_SPLIT, false),
        (Encoding::DELTA_BYTE_ARRAY, false),
    ] {
        let file = write_nested_column(
            "optional group s { optional fixed_len_byte_array(6) a; }",
            &flba_vals,
            &def_levels,
            encoding_props(WriterVersion::PARQUET_2_0, dict, enc, Compression::LZ4_RAW),
        );
        verify_def_max_2(
            &file,
            PhysicalType::FixedLenByteArray,
            false,
            &def_levels,
            &format!("flba {enc:?} dict={dict}"),
        );
    }
}

#[test]
fn optional_struct_int96_and_decimal_encodings() {
    let def_levels = mixed_def_levels(640, 2, 3004);
    let present = def_levels.iter().filter(|&&l| l == 2).count();

    let int96_vals: Vec<Int96> = (0..present)
        .map(|i| {
            let mut v = Int96::new();
            v.set_data(u32::try_from(i).unwrap() * 1000, 0, 2_459_000);
            v
        })
        .collect();
    let int96_file = write_nested_column(
        "optional group s { optional int96 a; }",
        &int96_vals,
        &def_levels,
        properties(Compression::SNAPPY).set_writer_version(WriterVersion::PARQUET_1_0),
    );
    verify_def_max_2(
        &int96_file,
        PhysicalType::Int96,
        false,
        &def_levels,
        "int96",
    );

    let dec_flba: Vec<FixedLenByteArray> = (0..present)
        .map(|i| {
            FixedLenByteArray::from(
                (i64::try_from(i).unwrap() * 17 - 100)
                    .to_be_bytes()
                    .to_vec(),
            )
        })
        .collect();
    let dec_flba_file = write_nested_column(
        "optional group s { optional fixed_len_byte_array(8) a (DECIMAL(18, 2)); }",
        &dec_flba,
        &def_levels,
        properties(Compression::SNAPPY).set_writer_version(WriterVersion::PARQUET_2_0),
    );
    verify_def_max_2(
        &dec_flba_file,
        PhysicalType::FixedLenByteArray,
        true,
        &def_levels,
        "decimal flba",
    );

    let dec_ba: Vec<ByteArray> = (0..present)
        .map(|i| ByteArray::from((i32::try_from(i).unwrap() - 50).to_be_bytes().to_vec()))
        .collect();
    let dec_ba_file = write_nested_column(
        "optional group s { optional binary a (DECIMAL(9, 2)); }",
        &dec_ba,
        &def_levels,
        properties(Compression::SNAPPY).set_writer_version(WriterVersion::PARQUET_2_0),
    );
    verify_def_max_2(
        &dec_ba_file,
        PhysicalType::ByteArray,
        true,
        &def_levels,
        "decimal ba",
    );
}

#[test]
fn optional_struct_dictionary_codes_mode_with_ancestors() {
    let def_levels = mixed_def_levels(520, 3, 4040);
    let present = def_levels.iter().filter(|&&l| l == 3).count();
    let palette = ["alpha", "beta", "gamma", "delta", "epsilon"];
    let dense: Vec<ByteArray> = (0..present)
        .map(|i| ByteArray::from(palette[i % palette.len()]))
        .collect();
    let props = WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_dictionary_enabled(true)
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .set_data_page_row_count_limit(180);
    let file = write_nested_column(
        &nested_optional_schema(2, "optional binary a (UTF8)"),
        &dense,
        &def_levels,
        props,
    );
    let chunk = chunk_of(&open_file(&file), 0).unwrap();
    assert!(chunk.is_dictionary_encoded());

    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(
        &chunk,
        &Limits::new(),
        ReadOptions::new()
            .with_validate_utf8(true)
            .with_dictionary_codes(true),
    );
    let mut dict_vals = vec![0_u8; 4096];
    let mut dict_offs = vec![0_u8; 64 * 4];
    let mut dict_out = ColumnOutput::new(&mut dict_vals).with_offsets(&mut dict_offs);
    let dict_step = reader
        .read_dictionary(ChunkBytes::new(&file, 0), &mut codecs, &mut dict_out)
        .unwrap();
    assert_eq!(dict_step.stopped(), Stopped::Done);
    let dict_used = usize::try_from(dict_out.values_size()).unwrap();
    let dict_entries = super::support::unpack_byte_array_rows(
        &dict_vals[..dict_used],
        &dict_offs,
        dict_step.row_count() as usize,
    );
    assert_eq!(reader.dictionary_code_size(), Some(1));

    let mut code_buf = vec![0xDE_u8; 520];
    let mut leaf_validity = vec![0x55_u8; 520_usize.div_ceil(8)];
    let mut first_level_validity = vec![0xAA_u8; 520_usize.div_ceil(8)];
    let mut second_level_validity = vec![0xAA_u8; 520_usize.div_ceil(8)];
    {
        let mut ancestors = [
            AncestorValidity::new(1, &mut first_level_validity),
            AncestorValidity::new(2, &mut second_level_validity),
        ];
        let mut code_out = ColumnOutput::new(&mut code_buf)
            .with_validity(&mut leaf_validity)
            .with_ancestors(&mut ancestors);
        let step = reader
            .read(ChunkBytes::new(&file, 0), &mut codecs, &mut code_out, 520)
            .unwrap();
        assert_eq!((step.row_count(), step.stopped()), (520, Stopped::Done));
    }

    let mut dense_iter = dense.iter();
    for (row, &lvl) in def_levels.iter().enumerate() {
        assert_eq!(bit_at(&leaf_validity, row), lvl == 3);
        assert_eq!(bit_at(&first_level_validity, row), lvl >= 1);
        assert_eq!(bit_at(&second_level_validity, row), lvl >= 2);
        if lvl == 3 {
            let entry = &dict_entries[usize::from(code_buf[row])];
            assert_eq!(entry.as_slice(), dense_iter.next().unwrap().data());
        }
    }
    assert!(dense_iter.next().is_none());
}

// ---------------------------------------------------------------------------
// Edge-case page classifications, OutputFull rollback, skip, and MissingBytes
// ---------------------------------------------------------------------------

#[test]
fn all_valid_and_all_null_leaf_with_valid_ancestor_pages() {
    let schema = nested_optional_schema(2, "optional int32 a"); // def_max == 3
    let thresholds = [1_u8, 2, 3];

    let all_valid_defs = vec![3_i16; 250];
    let all_valid_vals: Vec<i32> = (0..250).collect();
    let all_null_lvl2 = vec![2_i16; 250];
    let all_null_lvl1 = vec![1_i16; 250];
    let all_null_lvl0 = vec![0_i16; 250];
    let mixed_all_null: Vec<i16> = (0..250).map(|i| i16::try_from(i % 3).unwrap()).collect();

    for (compression, version) in configs() {
        for (label, defs, vals) in [
            ("all_valid", &all_valid_defs, &all_valid_vals[..]),
            ("all_null_lvl2", &all_null_lvl2, &[][..]),
            ("all_null_lvl1", &all_null_lvl1, &[][..]),
            ("all_null_lvl0", &all_null_lvl0, &[][..]),
            ("mixed_all_null", &mixed_all_null, &[][..]),
        ] {
            let props = properties(compression).set_writer_version(version);
            let file = write_nested_column(&schema, vals, defs, props);
            let chunk = chunk_of(&open_file(&file), 0).unwrap();
            let expected: Vec<Option<Vec<u8>>> = if vals.is_empty() {
                vec![None; defs.len()]
            } else {
                vals.iter()
                    .map(|v| Some(v.to_le_bytes().to_vec()))
                    .collect()
            };
            for batch in [17_u32, 250] {
                let res = read_rows_with_ancestors(
                    &file,
                    &chunk,
                    &thresholds,
                    0,
                    batch,
                    0,
                    ReadOptions::new(),
                )
                .unwrap();
                assert_nested_matches(
                    &res,
                    &expected,
                    defs,
                    &thresholds,
                    &format!("{label} {compression:?} {version:?} batch={batch}"),
                );
            }
        }
    }
}

#[test]
fn mixed_all_null_pages_across_rle_bool_dictionary_and_delta() {
    let mixed_zero_one: Vec<i16> = (0..180).map(|i| i16::try_from(i % 2).unwrap()).collect();

    let rle_bool_file = write_nested_column::<bool>(
        "optional group s { optional boolean a; }",
        &[],
        &mixed_zero_one,
        WriterProperties::builder()
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_dictionary_enabled(false)
            .set_encoding(Encoding::RLE)
            .set_compression(Compression::SNAPPY),
    );
    let rle_bool_chunk = chunk_of(&open_file(&rle_bool_file), 0).unwrap();
    let rle_res = read_rows_with_ancestors(
        &rle_bool_file,
        &rle_bool_chunk,
        &[1, 2],
        0,
        43,
        0,
        ReadOptions::new(),
    )
    .unwrap();
    assert_nested_matches(
        &rle_res,
        &vec![None; 180],
        &mixed_zero_one,
        &[1, 2],
        "mixed_all_null rle_bool",
    );

    let dict_file = write_nested_column::<i32>(
        "optional group s { optional int32 a; }",
        &[],
        &mixed_zero_one,
        WriterProperties::builder()
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_dictionary_enabled(true)
            .set_compression(Compression::SNAPPY),
    );
    let dict_chunk = chunk_of(&open_file(&dict_file), 0).unwrap();
    let dict_res = read_rows_with_ancestors(
        &dict_file,
        &dict_chunk,
        &[1, 2],
        0,
        43,
        0,
        ReadOptions::new(),
    )
    .unwrap();
    assert_nested_matches(
        &dict_res,
        &vec![None; 180],
        &mixed_zero_one,
        &[1, 2],
        "mixed_all_null dict",
    );

    let delta_file = write_nested_column::<i32>(
        "optional group s { optional int32 a; }",
        &[],
        &mixed_zero_one,
        WriterProperties::builder()
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_dictionary_enabled(false)
            .set_encoding(Encoding::DELTA_BINARY_PACKED)
            .set_compression(Compression::SNAPPY),
    );
    let delta_chunk = chunk_of(&open_file(&delta_file), 0).unwrap();
    let delta_res = read_rows_with_ancestors(
        &delta_file,
        &delta_chunk,
        &[1, 2],
        0,
        43,
        0,
        ReadOptions::new(),
    )
    .unwrap();
    assert_nested_matches(
        &delta_res,
        &vec![None; 180],
        &mixed_zero_one,
        &[1, 2],
        "mixed_all_null delta",
    );
}

#[test]
fn output_full_mid_page_rollback_preserves_exact_ancestor_bitmaps_and_null_counts() {
    let schema = nested_optional_schema(2, "optional binary a (UTF8)"); // def_max == 3
    let def_levels = mixed_def_levels(400, 3, 5050);
    let present = def_levels.iter().filter(|&&l| l == 3).count();
    let dense: Vec<ByteArray> = (0..present)
        .map(|i| ByteArray::from("x".repeat((i * 11) % 37 + 1).into_bytes()))
        .collect();
    let expected: Vec<Option<Vec<u8>>> = {
        let mut iter = dense.iter();
        def_levels
            .iter()
            .map(|&l| (l == 3).then(|| iter.next().unwrap().data().to_vec()))
            .collect()
    };

    for (enc, dict) in [
        (Encoding::PLAIN, false),
        (Encoding::PLAIN, true),
        (Encoding::DELTA_LENGTH_BYTE_ARRAY, false),
        (Encoding::DELTA_BYTE_ARRAY, false),
    ] {
        let props = WriterProperties::builder()
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_dictionary_enabled(dict)
            .set_encoding(enc)
            .set_compression(Compression::SNAPPY)
            .set_data_page_row_count_limit(150);
        let file = write_nested_column(&schema, &dense, &def_levels, props);
        let chunk = chunk_of(&open_file(&file), 0).unwrap();

        // Tiny values_capacity (1, 12, 29 bytes) forces frequent OutputFull mid-page
        // rollbacks (both with 0 rows committed and with partial rows committed).
        for (batch, cap) in [(1_u32, 1_usize), (13, 12), (47, 29), (120, 64)] {
            let res = read_rows_with_ancestors(
                &file,
                &chunk,
                &[1, 2, 3],
                0,
                batch,
                cap,
                ReadOptions::new().with_validate_utf8(true),
            )
            .unwrap();
            assert_nested_matches(
                &res,
                &expected,
                &def_levels,
                &[1, 2, 3],
                &format!("output_full {enc:?} dict={dict} batch={batch} cap={cap}"),
            );
        }
    }
}

#[test]
fn skip_and_incremental_missing_bytes_with_ancestors() {
    let schema = nested_optional_schema(3, "optional int32 a"); // def_max == 4
    let def_levels = mixed_def_levels(900, 4, 6060);
    let present = def_levels.iter().filter(|&&l| l == 4).count();
    let dense: Vec<i32> = (0..present)
        .map(|i| i32::try_from(i).unwrap() * 5 - 11)
        .collect();
    let expected: Vec<Option<Vec<u8>>> = {
        let mut iter = dense.iter();
        def_levels
            .iter()
            .map(|&l| (l == 4).then(|| iter.next().unwrap().to_le_bytes().to_vec()))
            .collect()
    };

    let props = properties(Compression::SNAPPY)
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_data_page_row_count_limit(200);
    let file = write_nested_column(&schema, &dense, &def_levels, props);
    let chunk = chunk_of(&open_file(&file), 0).unwrap();

    // 1. Skip various prefixes (intra-page, exact page boundary, multi-page) then read.
    for skip in [1_u32, 13, 199, 200, 201, 450, 899] {
        let res = read_rows_with_ancestors(
            &file,
            &chunk,
            &[1, 2, 3, 4],
            skip,
            53,
            0,
            ReadOptions::new(),
        )
        .unwrap();
        assert_nested_matches(
            &res,
            &expected[skip as usize..],
            &def_levels[skip as usize..],
            &[1, 2, 3, 4],
            &format!("skip={skip}"),
        );
    }

    // 2. Incremental MissingBytes feeding exact requested slices to `read` with ancestors.
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), ReadOptions::new());
    let range = chunk.byte_range();
    let mut window = range.start..range.start;
    let total = 900_usize;
    let mut values = vec![0xDE_u8; total * 4];
    let mut leaf_val = vec![0x55_u8; total.div_ceil(8)];
    let mut outer_anc = vec![0xAA_u8; total.div_ceil(8)];
    let mut inner_anc = vec![0xAA_u8; total.div_ceil(8)];
    {
        let mut ancestors = [
            AncestorValidity::new(1, &mut outer_anc),
            AncestorValidity::new(2, &mut inner_anc),
        ];
        let mut output = ColumnOutput::new(&mut values)
            .with_validity(&mut leaf_val)
            .with_ancestors(&mut ancestors);
        loop {
            let held =
                &file[usize::try_from(window.start).unwrap()..usize::try_from(window.end).unwrap()];
            let room = (900_u32 - output.row_count()).min(77);
            let p = reader
                .read(
                    ChunkBytes::new(held, window.start),
                    &mut codecs,
                    &mut output,
                    room,
                )
                .unwrap();
            match p.stopped() {
                Stopped::Done if output.row_count() == 900 => break,
                Stopped::Done => {}
                Stopped::ChunkEnd => break,
                Stopped::MissingBytes { start, end } => window = start..end,
                Stopped::OutputFull { .. } => panic!("fixed-width column"),
            }
        }
    }
    let mut dense_iter = dense.iter();
    for (row, &lvl) in def_levels.iter().enumerate() {
        assert_eq!(bit_at(&leaf_val, row), lvl == 4);
        assert_eq!(bit_at(&outer_anc, row), lvl >= 1);
        assert_eq!(bit_at(&inner_anc, row), lvl >= 2);
        if lvl == 4 {
            let v = i32::from_le_bytes(values[row * 4..(row + 1) * 4].try_into().unwrap());
            assert_eq!(v, *dense_iter.next().unwrap());
        }
    }
}

// ---------------------------------------------------------------------------
// Zero-copy Arrow buffer assembly for nested optional structs
// ---------------------------------------------------------------------------

struct NestedStructFixture {
    file: Vec<u8>,
    n: usize,
    user_valid: Vec<bool>,
    score_present: Vec<bool>,
    score_vals: Vec<i64>,
    meta_valid: Vec<bool>,
    tag_present: Vec<bool>,
    tag_vals: Vec<ByteArray>,
    rank_vals: Vec<i32>,
}

fn build_nested_struct_fixture() -> NestedStructFixture {
    let schema_str = "message m {
        required int32 id;
        optional group user {
            optional int64 score;
            optional group meta {
                optional binary tag (UTF8);
                required int32 rank;
            }
        }
    }";
    let n = 300_usize;
    let ids: Vec<i32> = (0..n).map(|i| i32::try_from(i).unwrap()).collect();
    let user_valid: Vec<bool> = (0..n).map(|i| i % 5 != 0).collect();
    let score_present: Vec<bool> = (0..n).map(|i| user_valid[i] && i % 3 != 1).collect();
    let meta_valid: Vec<bool> = (0..n).map(|i| user_valid[i] && i % 4 != 2).collect();
    let tag_present: Vec<bool> = (0..n).map(|i| meta_valid[i] && i % 2 == 0).collect();

    let score_defs: Vec<i16> = (0..n)
        .map(|i| i16::from(user_valid[i]) + i16::from(score_present[i]))
        .collect();
    let score_vals: Vec<i64> = (0..n)
        .filter(|&i| score_present[i])
        .map(|i| i64::try_from(i).unwrap() * 10)
        .collect();
    let tag_defs: Vec<i16> = (0..n)
        .map(|i| i16::from(user_valid[i]) + i16::from(meta_valid[i]) + i16::from(tag_present[i]))
        .collect();
    let tag_vals: Vec<ByteArray> = (0..n)
        .filter(|&i| tag_present[i])
        .map(|i| ByteArray::from(format!("tag_{i}").into_bytes()))
        .collect();
    let rank_defs: Vec<i16> = (0..n)
        .map(|i| i16::from(user_valid[i]) + i16::from(meta_valid[i]))
        .collect();
    let rank_vals: Vec<i32> = (0..n)
        .filter(|&i| meta_valid[i])
        .map(|i| i32::try_from(i).unwrap() + 100)
        .collect();

    let schema = Arc::new(parse_message_type(schema_str).unwrap());
    let props = Arc::new(
        properties(Compression::SNAPPY)
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .build(),
    );
    let mut file = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut file, schema, props).unwrap();
    let mut rg = writer.next_row_group().unwrap();
    let mut c0 = rg.next_column().unwrap().unwrap();
    c0.typed::<Int32Type>()
        .write_batch(&ids, None, None)
        .unwrap();
    c0.close().unwrap();
    let mut c1 = rg.next_column().unwrap().unwrap();
    c1.typed::<Int64Type>()
        .write_batch(&score_vals, Some(&score_defs), None)
        .unwrap();
    c1.close().unwrap();
    let mut c2 = rg.next_column().unwrap().unwrap();
    c2.typed::<ByteArrayType>()
        .write_batch(&tag_vals, Some(&tag_defs), None)
        .unwrap();
    c2.close().unwrap();
    let mut c3 = rg.next_column().unwrap().unwrap();
    c3.typed::<Int32Type>()
        .write_batch(&rank_vals, Some(&rank_defs), None)
        .unwrap();
    c3.close().unwrap();
    rg.close().unwrap();
    writer.close().unwrap();

    NestedStructFixture {
        file,
        n,
        user_valid,
        score_present,
        score_vals,
        meta_valid,
        tag_present,
        tag_vals,
        rank_vals,
    }
}

#[test]
fn zero_copy_arrow_struct_buffers_with_sibling_leaves() {
    let fixture = build_nested_struct_fixture();
    let opened = open_file(&fixture.file);
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    let bytes = ChunkBytes::new(&fixture.file, 0);
    let n = fixture.n;
    let n_u32 = u32::try_from(n).unwrap();
    let bitmap_len = n.div_ceil(8);

    // Column 1 (`user.score`, def_max 2): leaf only (sibling `tag` extracts both
    // `user` and `meta` ancestor validity in one pass).
    let score_chunk = chunk_at(&opened, 0, 1).unwrap();
    reader.begin(&score_chunk, &Limits::new(), ReadOptions::new());
    let mut score_buf = vec![0_u8; n * 8];
    let mut score_val_buf = vec![0_u8; bitmap_len];
    let mut score_out = ColumnOutput::new(&mut score_buf).with_validity(&mut score_val_buf);
    reader
        .read(bytes, &mut codecs, &mut score_out, n_u32)
        .unwrap();
    let score_ptr = score_buf.as_ptr();

    // Column 2 (`user.meta.tag`, def_max 3): extract BOTH `user` (threshold 1) and
    // `meta` (threshold 2) ancestor validity bitmaps in one pass.
    let tag_chunk = chunk_at(&opened, 0, 2).unwrap();
    reader.begin(
        &tag_chunk,
        &Limits::new(),
        ReadOptions::new().with_validate_utf8(true),
    );
    let mut tag_buf = vec![0_u8; 8192];
    let mut tag_offs = vec![0_u8; (n + 1) * 4];
    let mut tag_val_buf = vec![0_u8; bitmap_len];
    let mut user_val_buf = vec![0_u8; bitmap_len];
    let mut meta_val_buf = vec![0_u8; bitmap_len];
    let tag_used = {
        let mut ancestors = [
            AncestorValidity::new(1, &mut user_val_buf),
            AncestorValidity::new(2, &mut meta_val_buf),
        ];
        let mut tag_out = ColumnOutput::new(&mut tag_buf)
            .with_offsets(&mut tag_offs)
            .with_validity(&mut tag_val_buf)
            .with_ancestors(&mut ancestors);
        reader
            .read(bytes, &mut codecs, &mut tag_out, n_u32)
            .unwrap();
        usize::try_from(tag_out.values_size()).unwrap()
    };
    tag_buf.truncate(tag_used);
    let tag_ptr = tag_buf.as_ptr();
    let user_val_ptr = user_val_buf.as_ptr();
    let meta_val_ptr = meta_val_buf.as_ptr();

    // Column 3 (`user.meta.rank`, required inside optional `meta` -> def_max 2): leaf only.
    let rank_chunk = chunk_at(&opened, 0, 3).unwrap();
    reader.begin(&rank_chunk, &Limits::new(), ReadOptions::new());
    let mut rank_buf = vec![0_u8; n * 4];
    let mut rank_val_buf = vec![0_u8; bitmap_len];
    let mut rank_out = ColumnOutput::new(&mut rank_buf).with_validity(&mut rank_val_buf);
    reader
        .read(bytes, &mut codecs, &mut rank_out, n_u32)
        .unwrap();
    let rank_ptr = rank_buf.as_ptr();

    // Hand off directly to Arrow arrays and NullBuffers with zero copies.
    let make_nulls =
        |buf: Vec<u8>| NullBuffer::new(BooleanBuffer::new(Buffer::from_vec(buf), 0, n));
    let score_arr = Int64Array::new(
        ScalarBuffer::<i64>::from(Buffer::from_vec(score_buf)),
        Some(make_nulls(score_val_buf)),
    );
    let tag_arr = StringArray::try_new(
        OffsetBuffer::new(ScalarBuffer::<i32>::from(Buffer::from_vec(tag_offs))),
        Buffer::from_vec(tag_buf),
        Some(make_nulls(tag_val_buf)),
    )
    .unwrap();
    let rank_arr = Int32Array::new(
        ScalarBuffer::<i32>::from(Buffer::from_vec(rank_buf)),
        Some(make_nulls(rank_val_buf)),
    );
    let user_nulls = make_nulls(user_val_buf);
    let meta_nulls = make_nulls(meta_val_buf);

    assert_eq!(score_arr.values().inner().as_ptr(), score_ptr);
    assert_eq!(tag_arr.value_data().as_ptr(), tag_ptr);
    assert_eq!(rank_arr.values().inner().as_ptr(), rank_ptr);
    assert_eq!(user_nulls.inner().inner().as_ptr(), user_val_ptr);
    assert_eq!(meta_nulls.inner().inner().as_ptr(), meta_val_ptr);

    let mut score_iter = fixture.score_vals.iter();
    let mut tag_iter = fixture.tag_vals.iter();
    let mut rank_iter = fixture.rank_vals.iter();
    for i in 0..n {
        assert_eq!(user_nulls.is_valid(i), fixture.user_valid[i]);
        assert_eq!(meta_nulls.is_valid(i), fixture.meta_valid[i]);
        assert_eq!(score_arr.is_valid(i), fixture.score_present[i]);
        if fixture.score_present[i] {
            assert_eq!(score_arr.value(i), *score_iter.next().unwrap());
        }
        assert_eq!(tag_arr.is_valid(i), fixture.tag_present[i]);
        if fixture.tag_present[i] {
            assert_eq!(tag_arr.value(i).as_bytes(), tag_iter.next().unwrap().data());
        }
        assert_eq!(rank_arr.is_valid(i), fixture.meta_valid[i]);
        if fixture.meta_valid[i] {
            assert_eq!(rank_arr.value(i), *rank_iter.next().unwrap());
        }
    }
}

// ---------------------------------------------------------------------------
// Real parquet-testing fixtures with nested structs
// ---------------------------------------------------------------------------

#[test]
fn parquet_testing_nested_struct_fixtures_match_arrow_rs_and_ancestors() {
    // `nested_structs.rust.parquet`: 36 required nested structs (216 required columns).
    let file = parquet_testing_file("nested_structs.rust.parquet");
    let opened = open_file(&file);
    let mut checked_required = 0_u32;
    for rg in 0..opened.metadata.row_group_count() {
        for col in 0..opened.schema.column_count() {
            let chunk = chunk_at(&opened, rg, col).unwrap();
            let phys = chunk.physical_type();
            let expected = arrow_expected_rows(
                &file,
                rg as usize,
                col as usize,
                phys,
                false,
                value_size(&chunk),
                false,
            );
            let (rows, _) = read_rows(
                &file,
                &chunk,
                37,
                BYTE_ARRAY_VALUES_CAPACITY,
                ReadOptions::new(),
            )
            .unwrap();
            assert_eq!(rows, expected, "nested_structs rg={rg} col={col}");
            checked_required += 1;
        }
    }
    assert_eq!(checked_required, 216);

    // `nullable.impala.parquet` (`nested_struct.A`, def_max == 2) and
    // `nulls.snappy.parquet` (`b_struct.b_c_int`, def_max == 2) across batch sizes.
    for name in ["nullable.impala.parquet", "nulls.snappy.parquet"] {
        let data = parquet_testing_file(name);
        let fixture_opened = open_file(&data);
        let mut checked = 0_u32;
        for rg in 0..fixture_opened.metadata.row_group_count() {
            for col in 0..fixture_opened.schema.column_count() {
                let col_schema = fixture_opened.schema.column(col).unwrap();
                if col_schema.repetition_level_max() > 0 || col_schema.definition_level_max() <= 1 {
                    continue;
                }
                let chunk = chunk_at(&fixture_opened, rg, col).unwrap();
                let phys = chunk.physical_type();
                let expected = arrow_expected_rows(
                    &data,
                    rg as usize,
                    col as usize,
                    phys,
                    true,
                    value_size(&chunk),
                    false,
                );
                let def_levels = arrow_def_levels_for_type(&data, rg as usize, col as usize, phys);
                let thresholds: Vec<u8> = (1..=chunk.definition_level_max()).collect();
                for batch in [1_u32, 7, 37, 1000] {
                    let res = read_rows_with_ancestors(
                        &data,
                        &chunk,
                        &thresholds,
                        0,
                        batch,
                        BYTE_ARRAY_VALUES_CAPACITY,
                        ReadOptions::new(),
                    )
                    .unwrap();
                    assert_nested_matches(
                        &res,
                        &expected,
                        &def_levels,
                        &thresholds,
                        &format!("{name} rg={rg} col={col} batch={batch}"),
                    );
                }
                checked += 1;
            }
        }
        assert!(
            checked >= 1,
            "{name}: expected at least 1 optional-struct column"
        );
    }
}

/// Checks all non-repeated `def_max > 1` columns in one `parquet-testing` file, returning
/// how many columns were verified.
fn verify_parquet_testing_optional_structs(name: &str, file: &[u8]) -> u32 {
    if parquet::file::reader::SerializedFileReader::new(bytes::Bytes::copy_from_slice(file))
        .is_err()
    {
        return 0;
    }
    let Ok(parkay::metadata::Opened::File {
        metadata,
        schema: Some(schema),
    }) = parkay::metadata::open(file, file.len() as u64, &Limits::new(), None)
    else {
        return 0;
    };
    let opened = super::support::OpenedFile { metadata, schema };
    let mut checked = 0_u32;
    for rg in 0..opened.metadata.row_group_count() {
        for col in 0..opened.schema.column_count() {
            let col_schema = opened.schema.column(col).unwrap();
            if col_schema.repetition_level_max() > 0 || col_schema.definition_level_max() <= 1 {
                continue;
            }
            let Ok(chunk) = chunk_at(&opened, rg, col) else {
                continue;
            };
            let def_max = chunk.definition_level_max();
            let phys = chunk.physical_type();
            let is_decimal = matches!(
                col_schema.logical_type(),
                Some(parkay::metadata::LogicalType::Decimal { .. })
            );
            let thresholds: Vec<u8> = (1..=def_max).collect();
            let res = match read_rows_with_ancestors(
                file,
                &chunk,
                &thresholds,
                0,
                37,
                BYTE_ARRAY_VALUES_CAPACITY,
                ReadOptions::new(),
            ) {
                Ok(res) => res,
                Err(ReadError::Unsupported { .. }) => continue,
                Err(other) => panic!("{name} rg={rg} col={col}: unexpected {other:?}"),
            };
            let expected = if phys == PhysicalType::Boolean {
                super::support::arrow_rows_at::<BoolType>(
                    file,
                    (rg as usize, col as usize),
                    true,
                    |&v| boolean_output(v),
                )
            } else {
                arrow_expected_rows(
                    file,
                    rg as usize,
                    col as usize,
                    phys,
                    true,
                    value_size(&chunk),
                    is_decimal,
                )
            };
            let def_levels = arrow_def_levels_for_type(file, rg as usize, col as usize, phys);
            assert_nested_matches(
                &res,
                &expected,
                &def_levels,
                &thresholds,
                &format!("{name} rg={rg} col={col}"),
            );
            checked += 1;
        }
    }
    checked
}

#[test]
fn parquet_testing_all_optional_struct_columns_match_arrow_rs_and_ancestors() {
    let dir =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/parquet-testing/data");
    let mut entries: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("parquet"))
        .collect();
    entries.sort();

    let mut nested_columns_checked = 0_u32;
    let mut files_with_nested = 0_u32;
    for path in entries {
        let name = path.file_name().unwrap().to_str().unwrap();
        if name.contains("corrupt-checksum")
            || name == "nation.dict-malformed.parquet"
            || name.starts_with("empty_data_pages_")
        {
            continue;
        }
        let file = std::fs::read(&path).unwrap();
        let checked = verify_parquet_testing_optional_structs(name, &file);
        if checked > 0 {
            nested_columns_checked += checked;
            files_with_nested += 1;
        }
    }
    assert!(
        nested_columns_checked >= 2 && files_with_nested >= 2,
        "checked {nested_columns_checked} nested columns across {files_with_nested} files"
    );
}
