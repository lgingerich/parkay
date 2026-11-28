//! Nullable flat fixed-width column chunk tests and `parquet-testing` fixture files.

use arrow_array::{Array, Int32Array};
use arrow_buffer::{BooleanBuffer, MutableBuffer, NullBuffer, ScalarBuffer};
use parkay::Limits;
use parkay::column::{
    ChunkBytes, Codecs, ColumnOutput, ColumnReader, ReadError, ReadOptions, Stopped, Unsupported,
};
use parkay::metadata::PhysicalType;
use parquet::data_type::{DoubleType, FloatType, Int32Type, Int64Type};
use parquet::file::properties::WriterVersion;

use super::support::{
    arrow_nullable_at, assert_nullable_i32_rows, assert_round_trip, chunk_at, chunk_of, codecs,
    int32_run_values, int32_values, low_half, open_file, parquet_testing_file, properties,
    read_chunk, read_nullable_chunk, read_nullable_chunk_incrementally, sequence, with_nulls,
    with_run_nulls, write_file,
};

#[test]
fn nullable_fixed_width_columns_match_arrow_rs() {
    for compression in codecs() {
        for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
            let properties = || properties(compression).set_writer_version(version);
            let int32: Vec<Vec<Option<i32>>> = vec![
                // All valid (exercises `AllValid` fast path and V2 direct decompression).
                with_nulls(int32_values(1000, 101), 0, 201),
                // All null (exercises `AllNull` fast path).
                vec![None; 1000],
                // Single valid, single null, empty chunk.
                vec![Some(42)],
                vec![None],
                vec![],
                // Sparse (2%), half (50%), dense (90%), and mixed RLE + bit-packed runs.
                with_nulls(int32_values(1500, 102), 2, 202),
                with_nulls(int32_values(1501, 103), 50, 203),
                with_nulls(int32_run_values(1500, 104), 90, 204),
                with_run_nulls(int32_run_values(1503, 105), 205),
            ];
            assert_round_trip("optional int32 a", &int32, properties());

            let int64 = [
                with_nulls(sequence(1000, 106).map(u64::cast_signed).collect(), 0, 206),
                with_nulls(sequence(1203, 107).map(u64::cast_signed).collect(), 50, 207),
                with_run_nulls(
                    int32_run_values(1000, 108)
                        .into_iter()
                        .map(i64::from)
                        .collect(),
                    208,
                ),
            ];
            assert_round_trip("optional int64 a", &int64, properties());

            let float = [with_nulls(
                sequence(999, 109)
                    .map(|value| f32::from_bits(low_half(value)))
                    .collect(),
                35,
                209,
            )];
            assert_round_trip("optional float a", &float, properties());

            let double = [with_nulls(
                sequence(999, 110).map(f64::from_bits).collect(),
                65,
                210,
            )];
            assert_round_trip("optional double a", &double, properties());
        }
    }
}

#[test]
fn nullable_output_is_an_arrow_array_without_a_copy() {
    for compression in codecs() {
        for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
            let rows = with_nulls(int32_run_values(1003, 301), 40, 401);
            let expected_nulls = rows.iter().filter(|v| v.is_none()).count();
            let file = write_file(
                "optional int32 a",
                std::slice::from_ref(&rows),
                properties(compression).set_writer_version(version),
            );
            let chunk = chunk_of(&open_file(&file), 0).unwrap();

            let mut values_buf = MutableBuffer::from_len_zeroed(rows.len() * size_of::<i32>());
            let mut validity_buf = MutableBuffer::from_len_zeroed(rows.len().div_ceil(8));
            let values_ptr = values_buf.as_ptr();
            let validity_ptr = validity_buf.as_ptr();

            let mut reader = ColumnReader::new();
            reader.begin(&chunk, &Limits::new(), ReadOptions::new());
            let mut output = ColumnOutput::new(values_buf.as_slice_mut())
                .with_validity(validity_buf.as_slice_mut());
            let progress = reader
                .read(
                    ChunkBytes::new(&file, 0),
                    &mut Codecs::new(),
                    &mut output,
                    u32::try_from(rows.len()).unwrap(),
                )
                .unwrap();
            assert_eq!(progress.row_count(), u32::try_from(rows.len()).unwrap());
            assert_eq!(
                progress.null_count(),
                u32::try_from(expected_nulls).unwrap()
            );
            assert_eq!(output.null_count(), progress.null_count());
            assert_eq!(progress.stopped(), Stopped::Done);

            let nulls = NullBuffer::new(BooleanBuffer::new(validity_buf.into(), 0, rows.len()));
            let array = Int32Array::new(
                ScalarBuffer::new(values_buf.into(), 0, rows.len()),
                Some(nulls),
            );
            assert_eq!(array, Int32Array::from(rows));
            assert_eq!(array.values().inner().as_ptr(), values_ptr);
            assert_eq!(
                array.nulls().unwrap().inner().inner().as_ptr(),
                validity_ptr
            );
            assert_eq!(array.null_count(), expected_nulls);
        }
    }
}

#[test]
fn nullable_one_batch_is_filled_from_several_chunks_at_unaligned_bit_offsets() {
    for compression in codecs() {
        // Non-multiple-of-8 chunk sizes exercise unaligned validity bit appends across
        // chunks, mixing all-valid, mixed, and all-null row groups in one batch.
        let row_groups = [
            with_nulls(int32_values(451, 310), 0, 410),
            with_nulls(int32_run_values(53, 311), 50, 411),
            vec![None; 61],
            with_run_nulls(int32_run_values(635, 312), 412),
        ];
        let total_rows = 1200_u32;
        let file = write_file("optional int32 a", &row_groups, properties(compression));
        let opened = open_file(&file);
        let mut batch = vec![0xEE_u8; total_rows as usize * 4];
        let mut validity = vec![0xAA_u8; (total_rows as usize).div_ceil(8)];
        let mut output = ColumnOutput::new(&mut batch).with_validity(&mut validity);
        let mut reader = ColumnReader::new();
        let mut codecs = Codecs::new();
        for row_group in 0..4 {
            reader.begin(
                &chunk_of(&opened, row_group).unwrap(),
                &Limits::new(),
                ReadOptions::new(),
            );
            let room = total_rows - output.row_count();
            let progress = reader
                .read(ChunkBytes::new(&file, 0), &mut codecs, &mut output, room)
                .unwrap();
            let expected = if output.row_count() == total_rows {
                Stopped::Done
            } else {
                Stopped::ChunkEnd
            };
            assert_eq!(progress.stopped(), expected);
        }
        assert_eq!(output.row_count(), total_rows);
        let all_expected = row_groups.concat();
        let expected_nulls =
            u32::try_from(all_expected.iter().filter(|v| v.is_none()).count()).unwrap();
        assert_eq!(output.null_count(), expected_nulls);
        assert_nullable_i32_rows(&batch, &validity, &all_expected);
    }
}

#[test]
fn a_nullable_chunk_is_read_from_the_bytes_each_call_asks_for() {
    for compression in codecs() {
        for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
            let rows = with_nulls(int32_values(2003, 320), 30, 420);
            let expected: Vec<Option<Vec<u8>>> = rows
                .iter()
                .map(|opt| opt.map(|v| v.to_le_bytes().to_vec()))
                .collect();
            let expected_nulls =
                u32::try_from(rows.iter().filter(|v| v.is_none()).count()).unwrap();
            let file = write_file(
                "optional int32 a",
                std::slice::from_ref(&rows),
                properties(compression).set_writer_version(version),
            );
            let chunk = chunk_of(&open_file(&file), 0).unwrap();
            let (decoded, nulls, fetch_count) =
                read_nullable_chunk_incrementally(&file, &chunk, 503, ReadOptions::new()).unwrap();
            assert!(fetch_count > 7, "{compression:?} {version:?}");
            assert_eq!(nulls, expected_nulls);
            assert_eq!(decoded, expected);
        }
    }
}

#[test]
fn nullable_skipped_rows_are_left_out() {
    for compression in codecs() {
        for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
            let rows = with_nulls(int32_run_values(2000, 330), 40, 430);
            let file = write_file(
                "optional int32 a",
                std::slice::from_ref(&rows),
                properties(compression).set_writer_version(version),
            );
            let chunk = chunk_of(&open_file(&file), 0).unwrap();
            let bytes = ChunkBytes::new(&file, 0);
            let mut codecs = Codecs::new();
            let cases = [
                (0, 10, 5),
                (299, 2, 600),
                (320, 320, 320),
                (330, 5, 5),
                (1999, 1, 0),
            ];
            for (skip_first, read, skip_second) in cases {
                let mut reader = ColumnReader::new();
                reader.begin(&chunk, &Limits::new(), ReadOptions::new());
                let mut batch = vec![0xDE_u8; 2000 * 4];
                let mut validity = vec![0xAA_u8; 2000_usize.div_ceil(8)];
                let mut output = ColumnOutput::new(&mut batch).with_validity(&mut validity);
                let skipped_first = reader.skip(bytes, &mut codecs, skip_first).unwrap();
                assert_eq!(
                    (skipped_first.row_count(), skipped_first.null_count()),
                    (skip_first, 0)
                );
                let first = reader.read(bytes, &mut codecs, &mut output, read).unwrap();
                assert_eq!(first.row_count(), read);
                let skipped_second = reader.skip(bytes, &mut codecs, skip_second).unwrap();
                assert_eq!(
                    (skipped_second.row_count(), skipped_second.null_count()),
                    (skip_second, 0)
                );
                let rest = 2000 - skip_first - read - skip_second;
                let last = reader
                    .read(bytes, &mut codecs, &mut output, 2000 - read)
                    .unwrap();
                assert_eq!(
                    (last.row_count(), last.stopped()),
                    (rest, Stopped::ChunkEnd)
                );
                let kept = [
                    &rows[skip_first as usize..][..read as usize],
                    &rows[(skip_first + read + skip_second) as usize..],
                ]
                .concat();
                let expected_nulls =
                    u32::try_from(kept.iter().filter(|v| v.is_none()).count()).unwrap();
                assert_eq!(output.null_count(), expected_nulls);
                assert_nullable_i32_rows(&batch, &validity, &kept);
            }
            // Skipping past the end stops at the end.
            let mut reader = ColumnReader::new();
            reader.begin(&chunk, &Limits::new(), ReadOptions::new());
            let progress = reader.skip(bytes, &mut codecs, 5000).unwrap();
            assert_eq!(
                (
                    progress.row_count(),
                    progress.null_count(),
                    progress.stopped()
                ),
                (2000, 0, Stopped::ChunkEnd)
            );
        }
    }
}

#[test]
fn nullable_whole_page_skip_never_decompresses_or_reads_body() {
    for compression in codecs() {
        for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
            let rows = with_nulls(int32_values(2000, 340), 25, 440);
            let mut file = write_file(
                "optional int32 a",
                std::slice::from_ref(&rows),
                properties(compression).set_writer_version(version),
            );
            let chunk = chunk_of(&open_file(&file), 0).unwrap();
            let range = chunk.byte_range();
            let (start, end) = (
                usize::try_from(range.start).unwrap(),
                usize::try_from(range.end).unwrap(),
            );
            let intact = file.clone();
            // Damage the first page's body (well past its ~25-byte header).
            assert!(end - start > 200);
            for byte in &mut file[start + 40..start + 200] {
                *byte = 0xFF;
            }
            let mut reader = ColumnReader::new();
            let mut codecs = Codecs::new();
            reader.begin(&chunk, &Limits::new(), ReadOptions::new());
            // Skip the first page (320 rows) using the damaged bytes.
            let skipped = reader
                .skip(ChunkBytes::new(&file, 0), &mut codecs, 320)
                .unwrap();
            assert_eq!(skipped.row_count(), 320);
            // Read the rest from intact bytes.
            let mut batch = vec![0_u8; 1680 * 4];
            let mut validity = vec![0_u8; 1680_usize.div_ceil(8)];
            let mut output = ColumnOutput::new(&mut batch).with_validity(&mut validity);
            let progress = reader
                .read(ChunkBytes::new(&intact, 0), &mut codecs, &mut output, 1680)
                .unwrap();
            assert_eq!(progress.row_count(), 1680);
            assert_nullable_i32_rows(&batch, &validity, &rows[320..]);
        }
    }
}

#[test]
fn parquet_testing_nullable_files_match_arrow_rs() {
    // `int32_with_null_pages.parquet`: parquet-mr nullable INT32 with an all-null page.
    {
        let file = parquet_testing_file("int32_with_null_pages.parquet");
        let opened = open_file(&file);
        let chunk = chunk_at(&opened, 0, 0).unwrap();
        let expected = arrow_nullable_at::<Int32Type>(&file, 0, 0);
        assert_eq!(expected.len(), 1000);
        for batch in [1, 7, 100, 1000] {
            let (got, nulls) = read_nullable_chunk(&file, &chunk, batch).unwrap();
            assert_eq!(got, expected, "int32_with_null_pages batch {batch}");
            assert_eq!(nulls, 275);
        }
    }

    // Real-world nullable V1 & V2 files from parquet-testing: decode every PLAIN
    // fixed-width column and compare row-for-row against arrow-rs.
    let mut decoded_columns = 0_usize;
    for name in [
        "alltypes_plain.parquet",
        "alltypes_plain.snappy.parquet",
        "alltypes_tiny_pages_plain.parquet",
        "datapage_v2.snappy.parquet",
        "datapage_v2_empty_datapage.snappy.parquet",
        "page_v2_empty_compressed.parquet",
    ] {
        let file = parquet_testing_file(name);
        let opened = open_file(&file);
        for col in 0..opened.schema.column_count() {
            let node = opened.schema.column(col).unwrap();
            let Ok(chunk) = chunk_at(&opened, 0, col) else {
                continue;
            };
            if chunk.definition_level_max() == 0 {
                continue;
            }
            let expected = match node.physical_type().unwrap() {
                PhysicalType::Int32 => arrow_nullable_at::<Int32Type>(&file, 0, col as usize),
                PhysicalType::Int64 => arrow_nullable_at::<Int64Type>(&file, 0, col as usize),
                PhysicalType::Float => arrow_nullable_at::<FloatType>(&file, 0, col as usize),
                PhysicalType::Double => arrow_nullable_at::<DoubleType>(&file, 0, col as usize),
                _ => continue,
            };
            let mut matched = false;
            for batch in [1, 13, 1000] {
                match read_nullable_chunk(&file, &chunk, batch) {
                    Ok((got, _)) => {
                        assert_eq!(got, expected, "{name}: col {col} batch {batch}");
                        matched = true;
                    }
                    Err(ReadError::Unsupported {
                        feature: Unsupported::DictionaryPage | Unsupported::Encoding(_),
                        ..
                    }) => break,
                    Err(other) => panic!("{name}: col {col} unexpected error {other:?}"),
                }
            }
            if matched {
                decoded_columns += 1;
            }
        }
    }
    assert!(
        decoded_columns >= 10,
        "expected PLAIN fixed-width columns across parquet-testing files, got {decoded_columns}"
    );

    // `empty_data_pages_v1.parquet` and `empty_data_pages_v2.parquet`: required INT64
    // with empty (`num_values = 0`) pages mixed in; readers must skip empty pages and
    // return [1, 2, 3].
    let expected_empty_pages: Vec<u8> = [1_i64, 2, 3]
        .into_iter()
        .flat_map(i64::to_le_bytes)
        .collect();
    for name in ["empty_data_pages_v1.parquet", "empty_data_pages_v2.parquet"] {
        let file = parquet_testing_file(name);
        let opened = open_file(&file);
        let chunk = chunk_at(&opened, 0, 0).unwrap();
        for batch in [1, 2, 10] {
            assert_eq!(
                read_chunk(&file, &chunk, batch).unwrap(),
                expected_empty_pages,
                "{name}: batch {batch}"
            );
        }
    }
}
