//! Required (non-nullable) flat fixed-width column chunk tests.

use arrow_array::{Array, Int32Array};
use arrow_buffer::{MutableBuffer, ScalarBuffer};
use parkay::Limits;
use parkay::column::{ChunkBytes, Codecs, ColumnOutput, ColumnReader, ReadOptions, Stopped};
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterVersion;

use super::support::{
    assert_round_trip, chunk_of, codecs, int32_run_values, int32_values, le_bytes, low_half,
    open_file, properties, read_chunk_incrementally, sequence, write_file,
};

#[test]
fn required_fixed_width_columns_match_arrow_rs() {
    for compression in codecs() {
        for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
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
            let float = [sequence(999, 6)
                .map(|value| f32::from_bits(low_half(value)))
                .collect::<Vec<_>>()];
            assert_round_trip("required float a", &float, properties());
            let double = [sequence(999, 7).map(f64::from_bits).collect::<Vec<_>>()];
            assert_round_trip("required double a", &double, properties());
        }
    }
}

#[test]
fn output_is_an_arrow_array_without_a_copy() {
    for compression in codecs() {
        let values = int32_run_values(1000, 8);
        let written = std::slice::from_ref(&values);
        let file = write_file("required int32 a", written, properties(compression));
        let chunk = chunk_of(&open_file(&file), 0).unwrap();
        // What an Arrow adapter does: Arrow allocates the buffer, Parkay fills it as
        // bytes, and the same allocation becomes the array.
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
}

#[test]
fn one_batch_is_filled_from_several_chunks() {
    for compression in codecs() {
        let row_groups = [
            int32_values(450, 9),
            int32_run_values(50, 10),
            int32_run_values(700, 11),
        ];
        let file = write_file("required int32 a", &row_groups, properties(compression));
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
        Compression::LZ4_RAW,
        Compression::LZ4,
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
    for compression in codecs() {
        // Values a codec cannot shrink, so that a compressed page is still larger than
        // the bytes one request for a page header brings.
        let values = int32_values(2000, 12);
        let written = std::slice::from_ref(&values);
        let file = write_file("required int32 a", written, properties(compression));
        let chunk = chunk_of(&open_file(&file), 0).unwrap();
        let (batch, fetch_count) =
            read_chunk_incrementally(&file, &chunk, 500, ReadOptions::new()).unwrap();
        assert!(fetch_count > 7, "seven pages, each asked for at least once");
        assert_eq!(batch, le_bytes(&values));
    }
}

#[test]
fn skipped_rows_are_left_out() {
    for compression in codecs() {
        let values = int32_run_values(2000, 13);
        let written = std::slice::from_ref(&values);
        let file = write_file("required int32 a", written, properties(compression));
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

#[test]
fn skipping_needs_only_the_page_headers() {
    for compression in codecs() {
        // Incompressible values so every compressed page body is ~1,280 bytes and bytes
        // 40..200 of the chunk always stay strictly inside the first page's body.
        let values = int32_values(2000, 14);
        let written = std::slice::from_ref(&values);
        let mut file = write_file("required int32 a", written, properties(compression));
        let chunk = chunk_of(&open_file(&file), 0).unwrap();
        let range = chunk.byte_range();
        let mut reader = ColumnReader::new();
        let mut codecs = Codecs::new();
        // Find where each page's own bytes are by skipping page by page, then overwrite
        // the first page's body. A skip that touched or decompressed a page would fail.
        reader.begin(&chunk, &Limits::new(), ReadOptions::new());
        let headers = {
            let bytes = ChunkBytes::new(&file, 0);
            let mut total = 0;
            while reader.skip(bytes, &mut codecs, 320).unwrap().row_count() > 0 {
                total += 1;
            }
            total
        };
        assert_eq!(headers, 7);
        let (start, end) = (
            usize::try_from(range.start).unwrap(),
            usize::try_from(range.end).unwrap(),
        );
        let intact = file.clone();
        // Keep the first 40 bytes of the chunk, which hold the first header, and damage
        // the body that follows it.
        for byte in &mut file[start + 40..start + 200] {
            *byte = 0xFF;
        }
        assert!(end - start > 200);
        reader.begin(&chunk, &Limits::new(), ReadOptions::new());
        let skipped = reader
            .skip(ChunkBytes::new(&file, 0), &mut codecs, 320)
            .unwrap();
        assert_eq!(skipped.row_count(), 320);
        // The rest of the chunk is intact and reads as written.
        let mut batch = vec![0_u8; 1680 * 4];
        let mut output = ColumnOutput::new(&mut batch);
        let progress = reader
            .read(ChunkBytes::new(&intact, 0), &mut codecs, &mut output, 1680)
            .unwrap();
        assert_eq!(progress.row_count(), 1680);
        assert_eq!(batch, le_bytes(&values[320..]));
    }
}
