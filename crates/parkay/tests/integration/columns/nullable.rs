//! Nullable flat fixed-width column chunk tests, the Arrow handoff of fixed-width
//! output, and `parquet-testing` fixture files.

use arrow_array::{Array, Int32Array};
use arrow_buffer::{BooleanBuffer, MutableBuffer, NullBuffer, ScalarBuffer};
use parkay::Limits;
use parkay::read::column::{ChunkBytes, Codecs, ColumnOutput, ColumnReader, ReadOptions, Stopped};
use parquet::basic::Compression;
use parquet::data_type::Int32Type;
use parquet::file::properties::WriterVersion;

use super::support::{
    arrow_nullable_at, assert_nullable_i32_rows, assert_round_trip, chunk_at, chunk_of, configs,
    int32_run_values, int32_values, open_file, parquet_testing_file, properties, read_chunk,
    read_nullable_chunk, read_nullable_chunk_incrementally, sequence, with_nulls, with_run_nulls,
    write_file,
};

#[test]
fn nullable_fixed_width_columns_round_trip() {
    // FLOAT and DOUBLE are read as the 4- and 8-byte values INT32 and INT64 are, so the
    // two integer types cover both widths.
    for (compression, version) in configs() {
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
            // Half null, which bit-packs the levels, and mixed RLE and bit-packed runs.
            with_nulls(int32_values(1501, 103), 50, 203),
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
    }
}

/// What an Arrow adapter does: Arrow allocates the buffers, Parkay fills them as bytes,
/// and the same allocations become the array. Which codec the pages use does not matter
/// to this.
#[test]
fn output_is_an_arrow_array_without_a_copy() {
    {
        let values = int32_run_values(1000, 8);
        let file = write_file(
            "required int32 a",
            std::slice::from_ref(&values),
            properties(Compression::SNAPPY),
        );
        let chunk = chunk_of(&open_file(&file), 0).unwrap();
        let mut buffer = MutableBuffer::from_len_zeroed(values.len() * size_of::<i32>());
        let allocation = buffer.as_ptr();
        let mut reader = ColumnReader::new();
        reader.begin(&chunk, &Limits::new(), ReadOptions::new());
        let mut output = ColumnOutput::new(buffer.as_slice_mut());
        let progress = reader
            .read(
                ChunkBytes::new(&file, 0),
                &mut Codecs::new(),
                &mut output,
                1000,
            )
            .unwrap();
        assert_eq!(
            (
                progress.row_count(),
                progress.null_count(),
                progress.stopped()
            ),
            (1000, 0, Stopped::Done)
        );
        let array = Int32Array::new(ScalarBuffer::new(buffer.into(), 0, values.len()), None);
        assert_eq!(array, Int32Array::from(values));
        assert_eq!(array.values().inner().as_ptr(), allocation);
        assert_eq!(array.null_count(), 0);
    }
    {
        let rows = with_nulls(int32_run_values(1003, 301), 40, 401);
        let expected_nulls = rows.iter().filter(|v| v.is_none()).count();
        let file = write_file(
            "optional int32 a",
            std::slice::from_ref(&rows),
            properties(Compression::SNAPPY).set_writer_version(WriterVersion::PARQUET_2_0),
        );
        let chunk = chunk_of(&open_file(&file), 0).unwrap();

        let mut values_buf = MutableBuffer::from_len_zeroed(rows.len() * size_of::<i32>());
        let mut validity_buf = MutableBuffer::from_len_zeroed(rows.len().div_ceil(8));
        let values_ptr = values_buf.as_ptr();
        let validity_ptr = validity_buf.as_ptr();

        let mut reader = ColumnReader::new();
        reader.begin(&chunk, &Limits::new(), ReadOptions::new());
        let mut output =
            ColumnOutput::new(values_buf.as_slice_mut()).with_validity(validity_buf.as_slice_mut());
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

#[test]
fn nullable_one_batch_is_filled_from_several_chunks_at_unaligned_bit_offsets() {
    // Non-multiple-of-8 chunk sizes exercise unaligned validity bit appends across
    // chunks, mixing all-valid, mixed, and all-null row groups in one batch.
    let row_groups = [
        with_nulls(int32_values(451, 310), 0, 410),
        with_nulls(int32_run_values(53, 311), 50, 411),
        vec![None; 61],
        with_run_nulls(int32_run_values(635, 312), 412),
    ];
    let total_rows = 1200_u32;
    let file = write_file(
        "optional int32 a",
        &row_groups,
        properties(Compression::SNAPPY),
    );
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

#[test]
fn a_nullable_chunk_is_read_from_the_bytes_each_call_asks_for() {
    for (compression, version) in configs().into_iter().take(2) {
        let rows = with_nulls(int32_values(2003, 320), 30, 420);
        let expected: Vec<Option<Vec<u8>>> = rows
            .iter()
            .map(|opt| opt.map(|v| v.to_le_bytes().to_vec()))
            .collect();
        let expected_nulls = u32::try_from(rows.iter().filter(|v| v.is_none()).count()).unwrap();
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

#[test]
fn nullable_skipped_rows_are_left_out() {
    for (compression, version) in configs().into_iter().take(2) {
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

#[test]
fn parquet_testing_null_pages_and_empty_pages_match_arrow_rs() {
    // Every other `parquet-testing` file is read by
    // `parquet_testing_all_supported_columns_match_arrow_rs`. These are read here for
    // what is known about them: the null count of one, and the values of the two that
    // test leaves out.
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
