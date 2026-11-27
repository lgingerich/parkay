//! Reading column chunks.

use std::path::PathBuf;
use std::sync::Arc;

use arrow_array::{Array, Int32Array};
use arrow_buffer::{MutableBuffer, ScalarBuffer};
use bytes::Bytes;
use parkay::Limits;
use parkay::column::{
    Chunk, ChunkBytes, ChunkError, Codecs, ColumnOutput, ColumnReader, PageError, ReadError,
    ReadOptions, Stopped, Unsupported,
};
use parkay::metadata::{
    ChunkFacts, ChunkSlot, Columns, CompressionCodec, Metadata, Opened, PhysicalType, Request,
    Schema, open,
};
use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::column::reader::get_typed_column_reader;
use parquet::data_type::{AsBytes, DataType, DoubleType, FloatType, Int32Type, Int64Type};
use parquet::file::properties::{WriterProperties, WriterPropertiesBuilder, WriterVersion};
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;
use proptest::prelude::*;

// ---------------------------------------------------------------------------
// Writing files with arrow-rs
// ---------------------------------------------------------------------------

/// The codecs a chunk is read with.
fn codecs() -> [Compression; 5] {
    [
        Compression::UNCOMPRESSED,
        Compression::SNAPPY,
        Compression::ZSTD(ZstdLevel::default()),
        Compression::LZ4_RAW,
        Compression::LZ4,
    ]
}

/// Properties for a file of small PLAIN pages, 320 rows each, compressed with
/// `compression`.
fn properties(compression: Compression) -> WriterPropertiesBuilder {
    WriterProperties::builder()
        .set_dictionary_enabled(false)
        // Without this the version 2 writer delta-encodes integers.
        .set_encoding(Encoding::PLAIN)
        .set_compression(compression)
        .set_write_batch_size(64)
        .set_data_page_row_count_limit(300)
}

/// Writes a file with one column declared as `column`, such as `required int32 a`,
/// holding each of `row_groups` as one row group.
fn write_file<T: DataType>(
    column: &str,
    row_groups: &[Vec<T::T>],
    properties: WriterPropertiesBuilder,
) -> Vec<u8> {
    let schema = Arc::new(parse_message_type(&format!("message m {{ {column}; }}")).unwrap());
    let mut file = Vec::new();
    let mut writer =
        SerializedFileWriter::new(&mut file, schema, Arc::new(properties.build())).unwrap();
    for values in row_groups {
        let mut row_group = writer.next_row_group().unwrap();
        let mut column_writer = row_group.next_column().unwrap().unwrap();
        column_writer
            .typed::<T>()
            .write_batch(values, None, None)
            .unwrap();
        column_writer.close().unwrap();
        row_group.close().unwrap();
    }
    writer.close().unwrap();
    file
}

/// What arrow-rs reads from column `column` of row group `row_group`, as the bytes of
/// its values back to back.
fn arrow_values_at<T: DataType>(file: &[u8], row_group: usize, column: usize) -> Vec<u8>
where
    T::T: AsBytes,
{
    let reader = SerializedFileReader::new(Bytes::copy_from_slice(file)).unwrap();
    let column = reader
        .get_row_group(row_group)
        .unwrap()
        .get_column_reader(column)
        .unwrap();
    let mut typed = get_typed_column_reader::<T>(column);
    let mut values = Vec::new();
    loop {
        let (records, _, _) = typed.read_records(1000, None, None, &mut values).unwrap();
        if records == 0 {
            break;
        }
    }
    values
        .iter()
        .flat_map(|value| value.as_bytes().to_vec())
        .collect()
}

/// What arrow-rs reads from the one column of row group `row_group`, as the bytes of
/// its values back to back.
fn arrow_values<T: DataType>(file: &[u8], row_group: usize) -> Vec<u8>
where
    T::T: AsBytes,
{
    arrow_values_at::<T>(file, row_group, 0)
}

/// Loads a fixture file from the pinned `testdata/parquet-testing/data/` submodule.
fn parquet_testing_file(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("testdata/parquet-testing/data")
        .join(name);
    std::fs::read(&path)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", path.display()))
}

/// A repeatable sequence that covers the whole range of a 64-bit value.
fn sequence(count: usize, seed: u64) -> impl Iterator<Item = u64> {
    let mut state = seed;
    (0..count).map(move |_| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state ^ (state >> 29)
    })
}

/// The low half of a value of [`sequence`].
fn low_half(value: u64) -> u32 {
    u32::try_from(value & u64::from(u32::MAX)).unwrap()
}

/// Values a codec cannot shrink.
fn int32_values(count: usize, seed: u64) -> Vec<i32> {
    sequence(count, seed)
        .map(|value| low_half(value).cast_signed())
        .collect()
}

/// Values a codec shrinks well: a few distinct ones, each repeated several times.
fn int32_run_values(count: usize, seed: u64) -> Vec<i32> {
    sequence(count / 5 + 1, seed)
        .flat_map(|value| std::iter::repeat_n(i32::from(value.to_le_bytes()[0] % 7), 5))
        .take(count)
        .collect()
}

fn le_bytes(values: &[i32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

// ---------------------------------------------------------------------------
// Reading them with Parkay
// ---------------------------------------------------------------------------

struct OpenedFile {
    metadata: Metadata,
    schema: Schema,
}

fn open_file(file: &[u8]) -> OpenedFile {
    let Opened::File { metadata, schema } =
        open(file, file.len() as u64, &Limits::new(), None).unwrap()
    else {
        panic!("the whole file was given");
    };
    OpenedFile {
        metadata,
        schema: schema.unwrap(),
    }
}

/// Column `column`'s chunk in row group `row_group`.
fn chunk_at(file: &OpenedFile, row_group: u32, column: u32) -> Result<Chunk, ChunkError> {
    let mut facts = ChunkFacts::new();
    let request = Request::new(Columns::All, 0..file.metadata.row_group_count()).with_location();
    file.metadata.extract(&request, &mut facts).unwrap();
    let slot = ChunkSlot { row_group, column };
    Chunk::new(
        file.schema.column(column).unwrap(),
        facts.location(slot).unwrap(),
    )
}

/// The one column's chunk in row group `row_group`.
fn chunk_of(file: &OpenedFile, row_group: u32) -> Result<Chunk, ChunkError> {
    chunk_at(file, row_group, 0)
}

/// Reads a whole chunk in batches of `batch_row_count` rows with explicit `options`,
/// passing the whole file as the chunk's bytes.
fn read_chunk_with_options(
    file: &[u8],
    chunk: &Chunk,
    batch_row_count: u32,
    options: ReadOptions,
) -> Result<Vec<u8>, ReadError> {
    let value_size = chunk.value_size() as usize;
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(chunk, &Limits::new(), options);
    let mut values = Vec::new();
    let mut batch = vec![0_u8; batch_row_count as usize * value_size];
    loop {
        let mut output = ColumnOutput::new(&mut batch);
        let bytes = ChunkBytes::new(file, 0);
        let progress = reader.read(bytes, &mut codecs, &mut output, batch_row_count)?;
        assert_eq!(output.row_count(), progress.row_count());
        values.extend_from_slice(&batch[..progress.row_count() as usize * value_size]);
        match progress.stopped() {
            Stopped::Done => {}
            Stopped::ChunkEnd => return Ok(values),
            Stopped::MissingBytes { .. } => panic!("the whole file was given"),
        }
    }
}

/// Reads a whole chunk in batches of `batch_row_count` rows with default options,
/// passing the whole file as the chunk's bytes.
fn read_chunk(file: &[u8], chunk: &Chunk, batch_row_count: u32) -> Result<Vec<u8>, ReadError> {
    read_chunk_with_options(file, chunk, batch_row_count, ReadOptions::new())
}

/// Reads a whole chunk by starting with an empty slice and fetching only the exact byte
/// range each [`Stopped::MissingBytes`] asks for.
fn read_chunk_incrementally(
    file: &[u8],
    chunk: &Chunk,
    batch_row_count: u32,
    options: ReadOptions,
) -> Result<(Vec<u8>, usize), ReadError> {
    let value_size = chunk.value_size() as usize;
    let total_rows = u32::try_from(chunk.value_count()).unwrap();
    let range = chunk.byte_range();
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(chunk, &Limits::new(), options);
    let mut batch = vec![0_u8; total_rows as usize * value_size];
    let mut output = ColumnOutput::new(&mut batch);
    let mut window = range.start..range.start;
    let mut fetch_count = 0;
    loop {
        let held =
            &file[usize::try_from(window.start).unwrap()..usize::try_from(window.end).unwrap()];
        let room = (total_rows - output.row_count()).min(batch_row_count);
        let bytes = ChunkBytes::new(held, window.start);
        let progress = reader.read(bytes, &mut codecs, &mut output, room)?;
        match progress.stopped() {
            Stopped::Done if output.row_count() == total_rows => break,
            Stopped::Done => {}
            Stopped::ChunkEnd => break,
            Stopped::MissingBytes { start, end } => {
                assert!(start < end, "a request asks for at least a byte");
                assert!(start >= range.start && end <= range.end, "inside the chunk");
                assert!(
                    window != (start..end),
                    "the same bytes are not asked for twice"
                );
                window = start..end;
                fetch_count += 1;
            }
        }
    }
    assert_eq!(output.row_count(), total_rows);
    Ok((batch, fetch_count))
}

/// Writes `row_groups`, reads every chunk back with Parkay in batches of several
/// sizes, and compares with the values written and with what arrow-rs reads.
fn assert_round_trip<T: DataType>(
    column: &str,
    row_groups: &[Vec<T::T>],
    properties: WriterPropertiesBuilder,
) where
    T::T: AsBytes,
{
    let file = write_file::<T>(column, row_groups, properties);
    let opened = open_file(&file);
    for (index, written) in row_groups.iter().enumerate() {
        let expected: Vec<u8> = written
            .iter()
            .flat_map(|value| value.as_bytes().to_vec())
            .collect();
        assert_eq!(
            arrow_values::<T>(&file, index),
            expected,
            "{column}: arrow-rs"
        );
        let chunk = chunk_of(&opened, u32::try_from(index).unwrap()).unwrap();
        assert_eq!(chunk.value_count(), written.len() as u64);
        // Batches smaller than a page, of exactly a page, of several pages, and of more
        // than the chunk: a compressed page goes through the reader's scratch in the
        // first and straight into the batch in the others (for slice-writing codecs).
        for batch_row_count in [1, 7, 300, 320, 1000, 100_000] {
            assert_eq!(
                read_chunk(&file, &chunk, batch_row_count).unwrap(),
                expected,
                "{column}: row group {index} in batches of {batch_row_count}"
            );
        }
    }
}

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
            assert_round_trip::<Int32Type>("required int32 a", &int32, properties());
            let int64 = [
                sequence(2500, 4).map(u64::cast_signed).collect::<Vec<_>>(),
                int32_run_values(999, 5)
                    .into_iter()
                    .map(i64::from)
                    .collect(),
            ];
            assert_round_trip::<Int64Type>("required int64 a", &int64, properties());
            let float = [sequence(999, 6)
                .map(|value| f32::from_bits(low_half(value)))
                .collect::<Vec<_>>()];
            assert_round_trip::<FloatType>("required float a", &float, properties());
            let double = [sequence(999, 7).map(f64::from_bits).collect::<Vec<_>>()];
            assert_round_trip::<DoubleType>("required double a", &double, properties());
        }
    }
}

#[test]
fn output_is_an_arrow_array_without_a_copy() {
    for compression in codecs() {
        let values = int32_run_values(1000, 8);
        let written = std::slice::from_ref(&values);
        let file = write_file::<Int32Type>("required int32 a", written, properties(compression));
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
            (progress.row_count(), progress.stopped()),
            (1000, Stopped::Done)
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
        let file =
            write_file::<Int32Type>("required int32 a", &row_groups, properties(compression));
        let opened = open_file(&file);
        let mut batch = vec![0_u8; 1200 * 4];
        let mut output = ColumnOutput::new(&mut batch);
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
        }
        assert_eq!(output.row_count(), 1200);
        assert_eq!(batch, le_bytes(&row_groups.concat()));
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
        let file = write_file::<Int32Type>("required int32 a", written, properties(compression));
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
        let file = write_file::<Int32Type>("required int32 a", written, properties(compression));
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
        let file = write_file::<Int32Type>("required int32 a", written, properties(compression));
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
        let mut file =
            write_file::<Int32Type>("required int32 a", written, properties(compression));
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

#[test]
fn valid_page_checksums_match_arrow_rs() {
    for name in [
        "datapage_v1-uncompressed-checksum.parquet",
        "datapage_v1-snappy-compressed-checksum.parquet",
    ] {
        let file = parquet_testing_file(name);
        let opened = open_file(&file);
        for column in 0..2 {
            let expected = arrow_values_at::<Int32Type>(&file, 0, column as usize);
            let chunk = chunk_at(&opened, 0, column).unwrap();
            for batch_row_count in [1, 100, 1024, 100_000] {
                assert_eq!(
                    read_chunk(&file, &chunk, batch_row_count).unwrap(),
                    expected,
                    "{name}: column {column} in batches of {batch_row_count}"
                );
            }
            let (incremental, fetch_count) =
                read_chunk_incrementally(&file, &chunk, 500, ReadOptions::new()).unwrap();
            assert!(fetch_count > 0, "{name}: column {column}");
            assert_eq!(incremental, expected, "{name}: column {column} incremental");
        }
    }
}

#[test]
fn corrupt_page_checksums_are_rejected_unless_disabled() {
    const PAGE_ROWS: u32 = 2560;
    let file = parquet_testing_file("datapage_v1-corrupt-checksum.parquet");
    let opened = open_file(&file);
    let col_a = chunk_at(&opened, 0, 0).unwrap();
    let col_b = chunk_at(&opened, 0, 1).unwrap();
    assert_eq!(col_a.value_count(), u64::from(PAGE_ROWS) * 2);
    assert_eq!(col_b.value_count(), u64::from(PAGE_ROWS) * 2);

    // Confirm arrow-rs (with its `crc` feature enabled) also rejects both columns.
    let arrow = SerializedFileReader::new(Bytes::copy_from_slice(&file)).unwrap();
    for column in 0..2 {
        let reader = arrow
            .get_row_group(0)
            .unwrap()
            .get_column_reader(column)
            .unwrap();
        let mut typed = get_typed_column_reader::<Int32Type>(reader);
        let mut values = Vec::new();
        let mut saw_error = false;
        loop {
            match typed.read_records(1024, None, None, &mut values) {
                Ok((0, _, _)) => break,
                Ok(_) => {}
                Err(_) => {
                    saw_error = true;
                    break;
                }
            }
        }
        assert!(saw_error, "arrow-rs should reject corrupt column {column}");
    }

    // Column `a` has a corrupt byte in page 0 and a valid page 1; column `b` has a valid
    // page 0 and a corrupt byte in page 1.
    for batch_row_count in [100, PAGE_ROWS, 10_000] {
        assert!(
            matches!(
                read_chunk(&file, &col_a, batch_row_count),
                Err(ReadError::Page {
                    offset,
                    source: PageError::Checksum { expected, found }
                }) if offset == col_a.byte_range().start && expected != found
            ),
            "column a should fail CRC on page 0 (batch {batch_row_count})"
        );
        assert!(
            matches!(
                read_chunk(&file, &col_b, batch_row_count),
                Err(ReadError::Page {
                    offset,
                    source: PageError::Checksum { expected, found }
                }) if offset > col_b.byte_range().start && expected != found
            ),
            "column b should fail CRC on page 1 (batch {batch_row_count})"
        );
    }

    // Disabling checksum verification reads both columns cleanly.
    let no_crc = ReadOptions::new().with_verify_checksums(false);
    let a_all = read_chunk_with_options(&file, &col_a, 1000, no_crc).unwrap();
    let b_all = read_chunk_with_options(&file, &col_b, 1000, no_crc).unwrap();
    assert_eq!(a_all.len(), PAGE_ROWS as usize * 2 * 4);
    assert_eq!(b_all.len(), PAGE_ROWS as usize * 2 * 4);
}

#[test]
fn skipping_a_corrupt_checksum_page_reads_the_valid_sibling_page() {
    const PAGE_ROWS: u32 = 2560;
    let file = parquet_testing_file("datapage_v1-corrupt-checksum.parquet");
    let opened = open_file(&file);
    let col_a = chunk_at(&opened, 0, 0).unwrap();
    let col_b = chunk_at(&opened, 0, 1).unwrap();
    let no_crc = ReadOptions::new().with_verify_checksums(false);
    let a_all = read_chunk_with_options(&file, &col_a, 1000, no_crc).unwrap();
    let b_all = read_chunk_with_options(&file, &col_b, 1000, no_crc).unwrap();
    let bytes = ChunkBytes::new(&file, 0);
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();

    // Skipping only part of the corrupt page of `a` still catches the bad CRC when
    // reading the rest of that page.
    reader.begin(&col_a, &Limits::new(), ReadOptions::new());
    let partial = reader.skip(bytes, &mut codecs, 1000).unwrap();
    assert_eq!(
        (partial.row_count(), partial.stopped()),
        (1000, Stopped::Done)
    );
    let mut partial_buf = [0_u8; 40];
    let mut partial_out = ColumnOutput::new(&mut partial_buf);
    assert!(matches!(
        reader.read(bytes, &mut codecs, &mut partial_out, 10),
        Err(ReadError::Page {
            offset,
            source: PageError::Checksum { .. }
        }) if offset == col_a.byte_range().start
    ));

    // Skipping the whole corrupt page of `a` and reading the valid second page succeeds
    // with checksum verification still enabled.
    reader.begin(&col_a, &Limits::new(), ReadOptions::new());
    let skip_a = reader.skip(bytes, &mut codecs, PAGE_ROWS).unwrap();
    assert_eq!(
        (skip_a.row_count(), skip_a.stopped()),
        (PAGE_ROWS, Stopped::Done)
    );
    let mut tail = vec![0_u8; PAGE_ROWS as usize * 4];
    let mut tail_out = ColumnOutput::new(&mut tail);
    let read_a = reader
        .read(bytes, &mut codecs, &mut tail_out, PAGE_ROWS)
        .unwrap();
    assert_eq!(
        (read_a.row_count(), read_a.stopped()),
        (PAGE_ROWS, Stopped::Done)
    );
    assert_eq!(tail, a_all[PAGE_ROWS as usize * 4..]);

    // Reading the valid first page of `b` and skipping its corrupt second page succeeds.
    reader.begin(&col_b, &Limits::new(), ReadOptions::new());
    let mut head = vec![0_u8; PAGE_ROWS as usize * 4];
    let mut head_out = ColumnOutput::new(&mut head);
    let read_b = reader
        .read(bytes, &mut codecs, &mut head_out, PAGE_ROWS)
        .unwrap();
    assert_eq!(
        (read_b.row_count(), read_b.stopped()),
        (PAGE_ROWS, Stopped::Done)
    );
    assert_eq!(head, b_all[..PAGE_ROWS as usize * 4]);
    let skip_b = reader.skip(bytes, &mut codecs, u32::MAX).unwrap();
    assert_eq!(
        (skip_b.row_count(), skip_b.stopped()),
        (PAGE_ROWS, Stopped::ChunkEnd)
    );
}

#[test]
fn an_output_too_small_for_the_rows_asked_for_reads_nothing() {
    let file = write_file::<Int32Type>(
        "required int32 a",
        &[int32_values(100, 15)],
        properties(Compression::UNCOMPRESSED),
    );
    let chunk = chunk_of(&open_file(&file), 0).unwrap();
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), ReadOptions::new());
    let mut batch = vec![0_u8; 99 * 4];
    let mut output = ColumnOutput::new(&mut batch);
    assert_eq!(
        reader.read(ChunkBytes::new(&file, 0), &mut codecs, &mut output, 100),
        Err(ReadError::OutputTooSmall {
            needed: 400,
            found: 396
        })
    );
    assert_eq!(output.row_count(), 0);
    let progress = reader
        .read(ChunkBytes::new(&file, 0), &mut codecs, &mut output, 99)
        .unwrap();
    assert_eq!(
        (progress.row_count(), progress.stopped()),
        (99, Stopped::Done)
    );
}

#[test]
fn a_reader_with_no_chunk_begun_is_at_the_end_of_one() {
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    let mut batch = [0_u8; 16];
    let mut output = ColumnOutput::new(&mut batch);
    let nothing = ChunkBytes::new(&[], 0);
    let progress = reader.read(nothing, &mut codecs, &mut output, 0).unwrap();
    assert_eq!(
        (progress.row_count(), progress.stopped()),
        (0, Stopped::Done)
    );
    assert_eq!(
        reader.skip(nothing, &mut codecs, 4).unwrap().stopped(),
        Stopped::ChunkEnd
    );
}

#[test]
fn what_is_not_read_yet_is_reported_as_unsupported() {
    let plain = || properties(Compression::UNCOMPRESSED);
    let values = [int32_values(100, 16)];
    let chunk_error = |file: &[u8]| chunk_of(&open_file(file), 0).unwrap_err();
    let optional = write_file::<Int32Type>("optional int32 a", &[vec![]], plain());
    assert_eq!(
        chunk_error(&optional),
        ChunkError::Unsupported(Unsupported::Nullable)
    );
    let repeated = write_file::<Int32Type>("repeated int32 a", &[vec![]], plain());
    assert_eq!(
        chunk_error(&repeated),
        ChunkError::Unsupported(Unsupported::Nested)
    );
    let boolean = "required boolean a";
    let booleans = write_file::<parquet::data_type::BoolType>(boolean, &[vec![true]], plain());
    assert_eq!(
        chunk_error(&booleans),
        ChunkError::Unsupported(Unsupported::PhysicalType(PhysicalType::Boolean))
    );
    // A dictionary is found only when its page is reached.
    let dictionary = plain().set_dictionary_enabled(true);
    let dictionary = write_file::<Int32Type>("required int32 a", &values, dictionary);
    let chunk = chunk_of(&open_file(&dictionary), 0).unwrap();
    assert_eq!(
        read_chunk(&dictionary, &chunk, 10),
        Err(ReadError::Unsupported {
            offset: chunk.byte_range().start,
            feature: Unsupported::DictionaryPage
        })
    );
}

#[test]
fn a_page_that_does_not_decompress_is_an_error() {
    let values = int32_run_values(320, 17);
    let written = std::slice::from_ref(&values);
    let cases = [
        (Compression::SNAPPY, CompressionCodec::Snappy),
        (
            Compression::ZSTD(ZstdLevel::default()),
            CompressionCodec::Zstd,
        ),
        (Compression::LZ4_RAW, CompressionCodec::Lz4Raw),
        (Compression::LZ4, CompressionCodec::Lz4),
    ];
    for (compression, codec) in cases {
        let mut file =
            write_file::<Int32Type>("required int32 a", written, properties(compression));
        let chunk = chunk_of(&open_file(&file), 0).unwrap();
        let range = chunk.byte_range();
        let end = usize::try_from(range.end).unwrap();
        // Damage the tail of the single page's compressed body.
        for byte in &mut file[end - 8..end] {
            *byte = 0xFF;
        }
        for batch_row_count in [100, 320] {
            assert_eq!(
                read_chunk(&file, &chunk, batch_row_count),
                Err(ReadError::Page {
                    offset: range.start,
                    source: PageError::Decompression { codec }
                }),
                "{codec:?} in batches of {batch_row_count}"
            );
        }
    }
}

#[test]
fn a_page_whose_decompressed_size_disagrees_with_its_header_is_an_error() {
    let values = int32_run_values(320, 17);
    let written = std::slice::from_ref(&values);
    let mut file =
        write_file::<Int32Type>("required int32 a", written, properties(Compression::SNAPPY));
    let chunk = chunk_of(&open_file(&file), 0).unwrap();
    let range = chunk.byte_range();
    let end = usize::try_from(range.end).unwrap();
    // arrow-rs compresses with `snap`, so the single page's body at the end of the chunk
    // matches what `snap` produces for those 1,280 bytes.
    let compressed = snap::raw::Encoder::new()
        .compress_vec(&le_bytes(&values))
        .unwrap();
    let body_start = end - compressed.len();
    assert_eq!(&file[body_start..end], compressed.as_slice());
    // Change the Snappy block's leading varint from 1,280 (`[0x80, 0x0A]`) to 1,281.
    assert_eq!(&file[body_start..body_start + 2], &[0x80, 0x0A]);
    file[body_start] = 0x81;
    for batch_row_count in [100, 320] {
        assert_eq!(
            read_chunk(&file, &chunk, batch_row_count),
            Err(ReadError::Page {
                offset: range.start,
                source: PageError::DecompressedSize {
                    expected: 1280,
                    found: 1281,
                }
            }),
            "in batches of {batch_row_count}"
        );
    }
}

proptest! {
    /// A chunk with some of its bytes changed is read to the same values, read to other
    /// values, or reported as an error. It never panics and never reads more rows than
    /// the chunk has.
    #[test]
    fn a_damaged_chunk_never_panics(
        changes in prop::collection::vec((any::<prop::sample::Index>(), any::<u8>()), 1..6),
        batch_row_count in 1_u32..700,
        codec_index in 0_usize..5,
        version_2 in any::<bool>(),
    ) {
        let compression = codecs()[codec_index];
        let version = if version_2 { WriterVersion::PARQUET_2_0 } else { WriterVersion::PARQUET_1_0 };
        let mut file = write_file::<Int32Type>(
            "required int32 a",
            &[int32_run_values(1000, 18)],
            properties(compression).set_writer_version(version),
        );
        let chunk = chunk_of(&open_file(&file), 0).unwrap();
        let range = chunk.byte_range();
        let (start, end) = (usize::try_from(range.start).unwrap(), usize::try_from(range.end).unwrap());
        for (index, byte) in changes {
            file[start + index.index(end - start)] = byte;
        }
        if let Ok(values) = read_chunk(&file, &chunk, batch_row_count) {
            prop_assert_eq!(values.len(), 4000);
        }
    }
}
