//! Required (non-nullable) flat fixed-width column chunk tests, and skipping a whole
//! page of any kind of column.

use parkay::Limits;
use parkay::read::column::{ChunkBytes, Codecs, ColumnOutput, ColumnReader, ReadOptions, Stopped};
use parquet::basic::{BrotliLevel, Compression, GzipLevel, ZstdLevel};
use parquet::file::properties::WriterVersion;

use super::byte_array::raw_binary_values;
use super::support::{
    WriteRows, assert_nullable_i32_rows, assert_round_trip, chunk_of, configs, int32_run_values,
    int32_values, le_bytes, open_file, properties, read_chunk_incrementally, sequence,
    unpack_byte_array_rows, with_nulls, write_file,
};

#[test]
fn required_fixed_width_columns_round_trip() {
    // FLOAT and DOUBLE are read as the 4- and 8-byte values INT32 and INT64 are, so the
    // two integer types cover both widths.
    for (compression, version) in configs() {
        let properties = || properties(compression).set_writer_version(version);
        let int32 = [
            int32_values(2500, 1),
            int32_values(1, 2),
            vec![],
            int32_run_values(2501, 3),
        ];
        assert_round_trip("required int32 a", &int32, properties());
        let int64 = [
            sequence(2500, 4).map(u64::cast_signed).collect::<Vec<_>>(),
            int32_run_values(999, 5)
                .into_iter()
                .map(i64::from)
                .collect(),
        ];
        assert_round_trip("required int64 a", &int64, properties());
    }
}

#[test]
fn one_batch_is_filled_from_several_chunks() {
    let row_groups = [
        int32_values(450, 9),
        int32_run_values(50, 10),
        int32_run_values(700, 11),
    ];
    let file = write_file(
        "required int32 a",
        &row_groups,
        properties(Compression::SNAPPY),
    );
    let opened = open_file(&file);
    let mut batch = vec![0_u8; 1200 * 4];
    // Also pass a validity buffer on a required column: every bit must be written `1`.
    let mut validity = vec![0_u8; 1200_usize.div_ceil(8)];
    let mut output = ColumnOutput::new(&mut batch).with_validity(&mut validity);
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    for row_group in 0..3 {
        reader.begin(
            &chunk_of(&opened, row_group).unwrap(),
            &Limits::new(),
            ReadOptions::new(),
        );
        // Ask for every row the batch still has room for.
        let room = 1200 - output.row_count();
        let progress = reader
            .read(ChunkBytes::new(&file, 0), &mut codecs, &mut output, room)
            .unwrap();
        let expected = if output.row_count() == 1200 {
            Stopped::Done
        } else {
            Stopped::ChunkEnd
        };
        assert_eq!(progress.stopped(), expected);
        assert_eq!(progress.null_count(), 0);
    }
    assert_eq!(output.row_count(), 1200);
    assert_eq!(output.null_count(), 0);
    assert_eq!(batch, le_bytes(&row_groups.concat()));
    assert!(validity.iter().all(|&b| b == 0xFF));
}

#[test]
fn one_reader_and_codecs_are_reused_across_different_codecs() {
    let values = int32_run_values(1000, 19);
    let written = std::slice::from_ref(&values);
    let expected = le_bytes(&values);
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    let mut batch = vec![0_u8; 100 * 4];
    for compression in [
        Compression::UNCOMPRESSED,
        Compression::ZSTD(ZstdLevel::default()),
        Compression::SNAPPY,
        Compression::GZIP(GzipLevel::default()),
        Compression::LZ4_RAW,
        Compression::BROTLI(BrotliLevel::default()),
        Compression::LZ4,
        Compression::GZIP(GzipLevel::default()),
        Compression::ZSTD(ZstdLevel::default()),
    ] {
        let file = write_file("required int32 a", written, properties(compression));
        let chunk = chunk_of(&open_file(&file), 0).unwrap();
        reader.begin(&chunk, &Limits::new(), ReadOptions::new());
        let mut decoded = Vec::new();
        loop {
            let mut output = ColumnOutput::new(&mut batch);
            let progress = reader
                .read(ChunkBytes::new(&file, 0), &mut codecs, &mut output, 100)
                .unwrap();
            decoded.extend_from_slice(&batch[..progress.row_count() as usize * 4]);
            if progress.stopped() == Stopped::ChunkEnd {
                break;
            }
        }
        assert_eq!(decoded, expected, "{compression:?}");
    }
}

#[test]
fn a_chunk_is_read_from_the_bytes_each_call_asks_for() {
    for (compression, version) in configs().into_iter().take(2) {
        // Values a codec cannot shrink, so that a compressed page is still larger than
        // the bytes one request for a page header brings.
        let values = int32_values(2000, 12);
        let written = std::slice::from_ref(&values);
        let file = write_file(
            "required int32 a",
            written,
            properties(compression).set_writer_version(version),
        );
        let chunk = chunk_of(&open_file(&file), 0).unwrap();
        let (batch, fetch_count) =
            read_chunk_incrementally(&file, &chunk, 500, ReadOptions::new()).unwrap();
        assert!(fetch_count > 7, "seven pages, each asked for at least once");
        assert_eq!(batch, le_bytes(&values));
    }
}

#[test]
fn skipped_rows_are_left_out() {
    for (compression, version) in configs().into_iter().take(2) {
        let values = int32_run_values(2000, 13);
        let written = std::slice::from_ref(&values);
        let file = write_file(
            "required int32 a",
            written,
            properties(compression).set_writer_version(version),
        );
        let chunk = chunk_of(&open_file(&file), 0).unwrap();
        let bytes = ChunkBytes::new(&file, 0);
        let mut codecs = Codecs::new();
        // Skips that end on a page boundary, inside a page, and at the chunk's end, and
        // reads that start inside a page part of which was skipped.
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
            let mut batch = vec![0_u8; 2000 * 4];
            let mut output = ColumnOutput::new(&mut batch);
            let skipped_first = reader.skip(bytes, &mut codecs, skip_first).unwrap();
            assert_eq!(skipped_first.row_count(), skip_first);
            let first = reader.read(bytes, &mut codecs, &mut output, read).unwrap();
            assert_eq!(first.row_count(), read);
            let skipped_second = reader.skip(bytes, &mut codecs, skip_second).unwrap();
            assert_eq!(skipped_second.row_count(), skip_second);
            let rest = 2000 - skip_first - read - skip_second;
            let last = reader
                .read(bytes, &mut codecs, &mut output, 2000 - read)
                .unwrap();
            assert_eq!(
                (last.row_count(), last.stopped()),
                (rest, Stopped::ChunkEnd)
            );
            let kept = [
                &values[skip_first as usize..][..read as usize],
                &values[(skip_first + read + skip_second) as usize..],
            ]
            .concat();
            let expected = le_bytes(&kept);
            assert_eq!(batch[..expected.len()], expected);
        }
        // Skipping past the end stops at the end.
        let mut reader = ColumnReader::new();
        reader.begin(&chunk, &Limits::new(), ReadOptions::new());
        let progress = reader.skip(bytes, &mut codecs, 5000).unwrap();
        assert_eq!(
            (progress.row_count(), progress.stopped()),
            (2000, Stopped::ChunkEnd)
        );
    }
}

/// Writes `rows` as one chunk of compressed pages, overwrites the body of the first page
/// in a copy, and returns the damaged and the intact file. Bytes 40..200 of the chunk
/// lie inside that body: a page header is about 25 bytes, and the values cannot be
/// shrunk, so a compressed page of 320 rows is far longer than 200 bytes.
fn with_first_page_body_damaged<R: WriteRows>(
    column: &str,
    rows: &R,
    version: WriterVersion,
) -> (Vec<u8>, Vec<u8>) {
    let intact = write_file(
        column,
        std::slice::from_ref(rows),
        properties(Compression::SNAPPY).set_writer_version(version),
    );
    let range = chunk_of(&open_file(&intact), 0).unwrap().byte_range();
    let (start, end) = (
        usize::try_from(range.start).unwrap(),
        usize::try_from(range.end).unwrap(),
    );
    assert!(end - start > 200);
    let mut damaged = intact.clone();
    damaged[start + 40..start + 200].fill(0xFF);
    (damaged, intact)
}

/// Skipping a whole page reads its header and nothing else: a skip that touched or
/// decompressed the damaged body would fail. The pages after it read as written.
#[test]
fn skipping_a_whole_page_needs_only_its_header() {
    let mut codecs = Codecs::new();
    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        let mut reader = ColumnReader::new();

        {
            let values = int32_values(2000, 14);
            let (damaged, intact) =
                with_first_page_body_damaged("required int32 a", &values, version);
            let chunk = chunk_of(&open_file(&intact), 0).unwrap();
            // Skipping page by page finds every page.
            reader.begin(&chunk, &Limits::new(), ReadOptions::new());
            let mut page_count = 0;
            while reader
                .skip(ChunkBytes::new(&damaged, 0), &mut codecs, 320)
                .unwrap()
                .row_count()
                > 0
            {
                page_count += 1;
            }
            assert_eq!(page_count, 7);
            reader.begin(&chunk, &Limits::new(), ReadOptions::new());
            let skipped = reader
                .skip(ChunkBytes::new(&damaged, 0), &mut codecs, 320)
                .unwrap();
            assert_eq!(skipped.row_count(), 320);
            let mut batch = vec![0_u8; 1680 * 4];
            let mut output = ColumnOutput::new(&mut batch);
            let progress = reader
                .read(ChunkBytes::new(&intact, 0), &mut codecs, &mut output, 1680)
                .unwrap();
            assert_eq!(progress.row_count(), 1680);
            assert_eq!(batch, le_bytes(&values[320..]));
        }
        {
            let rows = with_nulls(int32_values(2000, 340), 25, 440);
            let (damaged, intact) =
                with_first_page_body_damaged("optional int32 a", &rows, version);
            let chunk = chunk_of(&open_file(&intact), 0).unwrap();
            reader.begin(&chunk, &Limits::new(), ReadOptions::new());
            let skipped = reader
                .skip(ChunkBytes::new(&damaged, 0), &mut codecs, 320)
                .unwrap();
            assert_eq!(skipped.row_count(), 320);
            let mut batch = vec![0_u8; 1680 * 4];
            let mut validity = vec![0_u8; 1680_usize.div_ceil(8)];
            let mut output = ColumnOutput::new(&mut batch).with_validity(&mut validity);
            let progress = reader
                .read(ChunkBytes::new(&intact, 0), &mut codecs, &mut output, 1680)
                .unwrap();
            assert_eq!(progress.row_count(), 1680);
            assert_nullable_i32_rows(&batch, &validity, &rows[320..]);
        }
        {
            let strings = raw_binary_values(1500, 561);
            let (damaged, intact) =
                with_first_page_body_damaged("required binary a", &strings, version);
            let chunk = chunk_of(&open_file(&intact), 0).unwrap();
            reader.begin(&chunk, &Limits::new(), ReadOptions::new());
            let skipped = reader
                .skip(ChunkBytes::new(&damaged, 0), &mut codecs, 320)
                .unwrap();
            assert_eq!(skipped.row_count(), 320);
            let mut values = vec![0_u8; 1 << 18];
            let mut offsets = vec![0_u8; 1181 * 4];
            let mut output = ColumnOutput::new(&mut values).with_offsets(&mut offsets);
            let progress = reader
                .read(ChunkBytes::new(&intact, 0), &mut codecs, &mut output, 1180)
                .unwrap();
            assert_eq!(
                (progress.row_count(), progress.stopped()),
                (1180, Stopped::Done)
            );
            let written = usize::try_from(output.values_size()).unwrap();
            let expected: Vec<Vec<u8>> = strings[320..].iter().map(|b| b.data().to_vec()).collect();
            assert_eq!(
                unpack_byte_array_rows(&values[..written], &offsets, 1180),
                expected
            );
        }
    }
}
