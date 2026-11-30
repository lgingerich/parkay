//! Shared fixture writers, arrow-rs reference readers, and Parkay test drivers for
//! column chunk integration tests.

use std::path::PathBuf;
use std::sync::Arc;

use bytes::Bytes;
use parkay::Limits;
use parkay::column::{
    Chunk, ChunkBytes, ChunkError, Codecs, ColumnOutput, ColumnReader, ReadError, ReadOptions,
    Stopped,
};
use parkay::metadata::{ChunkFacts, ChunkSlot, Columns, Metadata, Opened, Request, Schema, open};
use parquet::basic::{BrotliLevel, Compression, Encoding, GzipLevel, ZstdLevel};
use parquet::column::reader::get_typed_column_reader;
use parquet::column::writer::ColumnWriterImpl;
use parquet::data_type::{
    AsBytes, BoolType, ByteArray, ByteArrayType, DataType, DoubleType, Int32Type, Int64Type,
};
use parquet::file::properties::{WriterProperties, WriterPropertiesBuilder, WriterVersion};
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;

/// The codecs a chunk is read with.
pub(super) fn codecs() -> [Compression; 7] {
    [
        Compression::UNCOMPRESSED,
        Compression::SNAPPY,
        Compression::GZIP(GzipLevel::default()),
        Compression::BROTLI(BrotliLevel::default()),
        Compression::ZSTD(ZstdLevel::default()),
        Compression::LZ4_RAW,
        Compression::LZ4,
    ]
}

/// The codec and page version pairs most tests write their files with. The reader treats
/// every codec alike outside the one call that decompresses a page, and each codec has
/// tests of its own (`one_reader_and_codecs_are_reused_across_different_codecs`,
/// `a_page_that_does_not_decompress_is_an_error`, the `parquet-testing` files), so
/// crossing every codec with both versions would only repeat the same paths. A test
/// that does not depend on the codec at all takes the first two pairs: uncompressed
/// version 1 pages and compressed version 2 pages.
pub(super) fn configs() -> [(Compression, WriterVersion); 4] {
    [
        (Compression::UNCOMPRESSED, WriterVersion::PARQUET_1_0),
        (Compression::SNAPPY, WriterVersion::PARQUET_2_0),
        (
            Compression::ZSTD(ZstdLevel::default()),
            WriterVersion::PARQUET_1_0,
        ),
        (Compression::LZ4_RAW, WriterVersion::PARQUET_2_0),
    ]
}

/// Batch sizes for reading a chunk of 320-row pages: smaller than a page, exactly a
/// page, several pages and part of another, and more than the chunk. A compressed page
/// goes through the reader's scratch in the first and straight into the batch when the
/// batch has room for all of it.
const ROUND_TRIP_BATCH_ROW_COUNTS: [u32; 4] = [7, 320, 1000, 100_000];

/// Properties for a file of small PLAIN pages, 320 rows each, compressed with
/// `compression`.
pub(super) fn properties(compression: Compression) -> WriterPropertiesBuilder {
    WriterProperties::builder()
        .set_dictionary_enabled(false)
        // Without this the version 2 writer delta-encodes integers and byte arrays.
        .set_encoding(Encoding::PLAIN)
        .set_compression(compression)
        .set_write_batch_size(64)
        .set_data_page_row_count_limit(300)
}

// ---------------------------------------------------------------------------
// Writing files and reading reference values with arrow-rs
// ---------------------------------------------------------------------------

/// Maps a Rust primitive or byte-array type to its `parquet` [`DataType`] marker.
pub(super) trait ParquetScalar: Sized + Clone {
    type Data: DataType<T = Self>;
}

impl ParquetScalar for i32 {
    type Data = Int32Type;
}

impl ParquetScalar for i64 {
    type Data = Int64Type;
}

impl ParquetScalar for f64 {
    type Data = DoubleType;
}

impl ParquetScalar for bool {
    type Data = BoolType;
}

impl ParquetScalar for ByteArray {
    type Data = ByteArrayType;
}

/// One row group's rows, either required (`Vec<T>`) or nullable (`Vec<Option<T>>`).
pub(super) trait WriteRows {
    type Data: DataType;

    fn write_batch(&self, writer: &mut ColumnWriterImpl<'_, Self::Data>);
}

impl<T: ParquetScalar> WriteRows for Vec<T> {
    type Data = T::Data;

    fn write_batch(&self, writer: &mut ColumnWriterImpl<'_, Self::Data>) {
        writer.write_batch(self, None, None).unwrap();
    }
}

impl<T: ParquetScalar> WriteRows for Vec<Option<T>> {
    type Data = T::Data;

    fn write_batch(&self, writer: &mut ColumnWriterImpl<'_, Self::Data>) {
        let def_levels: Vec<i16> = self.iter().map(|v| i16::from(v.is_some())).collect();
        let dense: Vec<T> = self.iter().filter_map(Clone::clone).collect();
        writer.write_batch(&dense, Some(&def_levels), None).unwrap();
    }
}

/// Writes a file with one column declared as `column` (such as `required int32 a` or
/// `optional int32 a`), holding each entry of `row_groups` as one row group.
pub(super) fn write_file<R: WriteRows>(
    column: &str,
    row_groups: &[R],
    properties: WriterPropertiesBuilder,
) -> Vec<u8> {
    let field = if column.ends_with('}') {
        column.to_owned()
    } else {
        format!("{column};")
    };
    let schema = Arc::new(parse_message_type(&format!("message m {{ {field} }}")).unwrap());
    let mut file = Vec::new();
    let mut writer =
        SerializedFileWriter::new(&mut file, schema, Arc::new(properties.build())).unwrap();
    for rows in row_groups {
        let mut row_group = writer.next_row_group().unwrap();
        let mut column_writer = row_group.next_column().unwrap().unwrap();
        rows.write_batch(column_writer.typed::<R::Data>());
        column_writer.close().unwrap();
        row_group.close().unwrap();
    }
    writer.close().unwrap();
    file
}

/// Reads all values (and definition levels when `nullable`) from `column` of `row_group`
/// using arrow-rs.
fn arrow_read_raw<T: DataType>(
    file: &[u8],
    row_group: usize,
    column: usize,
    nullable: bool,
) -> (Vec<T::T>, Vec<i16>) {
    let reader = SerializedFileReader::new(Bytes::copy_from_slice(file)).unwrap();
    let column_reader = reader
        .get_row_group(row_group)
        .unwrap()
        .get_column_reader(column)
        .unwrap();
    let mut typed = get_typed_column_reader::<T>(column_reader);
    let mut values = Vec::new();
    let mut def_levels = Vec::new();
    loop {
        let defs = nullable.then_some(&mut def_levels);
        let (records, _, _) = typed.read_records(1000, defs, None, &mut values).unwrap();
        if records == 0 {
            break;
        }
    }
    (values, def_levels)
}

/// What arrow-rs reads from required column `column` of `row_group`, as value bytes back
/// to back.
pub(super) fn arrow_values_at<T: DataType>(file: &[u8], row_group: usize, column: usize) -> Vec<u8>
where
    T::T: AsBytes,
{
    let (values, _) = arrow_read_raw::<T>(file, row_group, column, false);
    values
        .iter()
        .flat_map(|value| value.as_bytes().to_vec())
        .collect()
}

/// What arrow-rs reads from required `BYTE_ARRAY` column `column` of `row_group`, as
/// individual byte vectors.
pub(super) fn arrow_byte_arrays_at(file: &[u8], row_group: usize, column: usize) -> Vec<Vec<u8>> {
    let (values, _) = arrow_read_raw::<ByteArrayType>(file, row_group, column, false);
    values.into_iter().map(|v| v.data().to_vec()).collect()
}

/// What arrow-rs reads from nullable flat column `column` of `row_group`: one
/// `Option<Vec<u8>>` per row.
pub(super) fn arrow_nullable_at<T: DataType>(
    file: &[u8],
    row_group: usize,
    column: usize,
) -> Vec<Option<Vec<u8>>>
where
    T::T: AsBytes,
{
    let (values, def_levels) = arrow_read_raw::<T>(file, row_group, column, true);
    let mut value_iter = values.iter();
    let out = def_levels
        .into_iter()
        .map(|level| (level == 1).then(|| value_iter.next().unwrap().as_bytes().to_vec()))
        .collect();
    assert!(value_iter.next().is_none());
    out
}

/// Loads a fixture file from the pinned `testdata/parquet-testing/data/` submodule.
pub(super) fn parquet_testing_file(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("testdata/parquet-testing/data")
        .join(name);
    std::fs::read(&path)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", path.display()))
}

// ---------------------------------------------------------------------------
// Deterministic test data generators and row comparison helpers
// ---------------------------------------------------------------------------

/// A repeatable sequence that covers the whole range of a 64-bit value.
pub(super) fn sequence(count: usize, seed: u64) -> impl Iterator<Item = u64> {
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
pub(super) fn int32_values(count: usize, seed: u64) -> Vec<i32> {
    sequence(count, seed)
        .map(|value| low_half(value).cast_signed())
        .collect()
}

/// Values a codec shrinks well: a few distinct ones, each repeated several times.
pub(super) fn int32_run_values(count: usize, seed: u64) -> Vec<i32> {
    sequence(count / 5 + 1, seed)
        .flat_map(|value| std::iter::repeat_n(i32::from(value.to_le_bytes()[0] % 7), 5))
        .take(count)
        .collect()
}

/// Applies a pseudo-random null mask (`null_percent` in `0..=100`) to `values`.
pub(super) fn with_nulls<T>(values: Vec<T>, null_percent: u8, seed: u64) -> Vec<Option<T>> {
    values
        .into_iter()
        .zip(sequence(usize::MAX, seed))
        .map(|(v, r)| ((r % 100) >= u64::from(null_percent)).then_some(v))
        .collect()
}

/// Applies alternating runs of valid and null rows (exercises RLE + bit-packed mix).
pub(super) fn with_run_nulls<T>(values: Vec<T>, seed: u64) -> Vec<Option<T>> {
    let mut mask = Vec::with_capacity(values.len());
    let mut rng = sequence(usize::MAX, seed);
    let mut valid = true;
    while mask.len() < values.len() {
        let r = rng.next().unwrap();
        let len = if r & 1 == 0 {
            // Short runs that get bit-packed.
            usize::try_from((r >> 1) % 7 + 1).unwrap()
        } else {
            // Longer runs that get RLE-encoded.
            usize::try_from((r >> 1) % 45 + 8).unwrap()
        };
        mask.extend(std::iter::repeat_n(valid, len));
        valid = !valid;
    }
    values
        .into_iter()
        .zip(mask)
        .map(|(v, is_valid)| is_valid.then_some(v))
        .collect()
}

pub(super) fn le_bytes(values: &[i32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

pub(super) fn bit_at(bytes: &[u8], index: usize) -> bool {
    (bytes[index >> 3] >> (index & 7)) & 1 != 0
}

fn read_offset(offsets: &[u8], idx: usize) -> usize {
    let raw = i32::from_le_bytes(offsets[idx * 4..(idx + 1) * 4].try_into().unwrap());
    usize::try_from(raw).unwrap()
}

/// Unpacks `(batch, validity)` for `rows` fixed-width values into `Option<Vec<u8>>` per
/// row, returning `(rows_out, null_count)`.
fn unpack_nullable_rows(
    batch: &[u8],
    validity: &[u8],
    rows: usize,
    value_size: usize,
) -> (Vec<Option<Vec<u8>>>, u32) {
    let mut out = Vec::with_capacity(rows);
    let mut nulls = 0_u32;
    for row in 0..rows {
        if bit_at(validity, row) {
            out.push(Some(
                batch[row * value_size..(row + 1) * value_size].to_vec(),
            ));
        } else {
            out.push(None);
            nulls += 1;
        }
    }
    (out, nulls)
}

/// Unpacks `(values, offsets)` for `rows` required `BYTE_ARRAY` values into `Vec<Vec<u8>>`.
pub(super) fn unpack_byte_array_rows(values: &[u8], offsets: &[u8], rows: usize) -> Vec<Vec<u8>> {
    assert_eq!(read_offset(offsets, 0), 0);
    (0..rows)
        .map(|row| values[read_offset(offsets, row)..read_offset(offsets, row + 1)].to_vec())
        .collect()
}

/// Unpacks `(values, offsets, validity)` for `rows` nullable `BYTE_ARRAY` values into
/// `Option<Vec<u8>>` per row, returning `(rows_out, null_count)`.
pub(super) fn unpack_nullable_byte_array_rows(
    values: &[u8],
    offsets: &[u8],
    validity: &[u8],
    rows: usize,
) -> (Vec<Option<Vec<u8>>>, u32) {
    assert_eq!(read_offset(offsets, 0), 0);
    let mut out = Vec::with_capacity(rows);
    let mut nulls = 0_u32;
    for row in 0..rows {
        let (start, end) = (read_offset(offsets, row), read_offset(offsets, row + 1));
        if bit_at(validity, row) {
            out.push(Some(values[start..end].to_vec()));
        } else {
            assert_eq!(start, end, "null row {row} must repeat previous offset");
            out.push(None);
            nulls += 1;
        }
    }
    (out, nulls)
}

/// Asserts that `(batch, validity)` matches `expected` `Option<i32>` rows.
pub(super) fn assert_nullable_i32_rows(batch: &[u8], validity: &[u8], expected: &[Option<i32>]) {
    for (row, want) in expected.iter().enumerate() {
        match want {
            Some(v) => {
                assert!(bit_at(validity, row), "row {row} should be valid");
                assert_eq!(&batch[row * 4..(row + 1) * 4], &v.to_le_bytes());
            }
            None => assert!(!bit_at(validity, row), "row {row} should be null"),
        }
    }
}

// ---------------------------------------------------------------------------
// Reading chunks with Parkay
// ---------------------------------------------------------------------------

pub(super) struct OpenedFile {
    pub(super) metadata: Metadata,
    pub(super) schema: Schema,
}

pub(super) fn open_file(file: &[u8]) -> OpenedFile {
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
pub(super) fn chunk_at(
    file: &OpenedFile,
    row_group: u32,
    column: u32,
) -> Result<Chunk, ChunkError> {
    let mut facts = ChunkFacts::new();
    let request = Request::new(Columns::All, 0..file.metadata.row_group_count())
        .with_location()
        .with_data_page_encodings();
    file.metadata.extract(&request, &mut facts).unwrap();
    let slot = ChunkSlot { row_group, column };
    Chunk::new(
        file.schema.column(column).unwrap(),
        facts.location(slot).unwrap(),
    )
}

/// The one column's chunk in row group `row_group`.
pub(super) fn chunk_of(file: &OpenedFile, row_group: u32) -> Result<Chunk, ChunkError> {
    chunk_at(file, row_group, 0)
}

/// Shared batch-reading driver for required and nullable fixed-width chunks.
fn drive_chunk_read(
    file: &[u8],
    chunk: &Chunk,
    batch_row_count: u32,
    options: ReadOptions,
    nullable: bool,
    mut on_batch: impl FnMut(&[u8], &[u8], u32, u32),
) -> Result<(), ReadError> {
    let value_size = chunk.value_size().unwrap() as usize;
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(chunk, &Limits::new(), options);
    // Reuse dirty buffers across batches to verify the reader overwrites every byte/bit.
    let mut batch = vec![0xDE_u8; batch_row_count as usize * value_size];
    let mut validity = vec![
        0xAA_u8;
        if nullable {
            (batch_row_count as usize).div_ceil(8)
        } else {
            0
        }
    ];
    loop {
        let mut output = if nullable {
            ColumnOutput::new(&mut batch).with_validity(&mut validity)
        } else {
            ColumnOutput::new(&mut batch)
        };
        let progress = reader.read(
            ChunkBytes::new(file, 0),
            &mut codecs,
            &mut output,
            batch_row_count,
        )?;
        assert_eq!(output.row_count(), progress.row_count());
        assert_eq!(output.null_count(), progress.null_count());
        assert_eq!(
            output.values_size(),
            u64::from(progress.row_count()) * value_size as u64
        );
        if !nullable {
            assert_eq!(progress.null_count(), 0);
        }
        let rows = progress.row_count();
        on_batch(
            &batch[..rows as usize * value_size],
            &validity,
            rows,
            progress.null_count(),
        );
        match progress.stopped() {
            Stopped::Done => {}
            Stopped::ChunkEnd => return Ok(()),
            Stopped::MissingBytes { .. } => panic!("the whole file was given"),
            Stopped::OutputFull { .. } => panic!("fixed-width read never returns OutputFull"),
        }
    }
}

/// Reads a whole required fixed-width chunk in batches of `batch_row_count` rows with
/// explicit `options`, passing the whole file as the chunk's bytes.
pub(super) fn read_chunk_with_options(
    file: &[u8],
    chunk: &Chunk,
    batch_row_count: u32,
    options: ReadOptions,
) -> Result<Vec<u8>, ReadError> {
    let mut values = Vec::new();
    drive_chunk_read(
        file,
        chunk,
        batch_row_count,
        options,
        false,
        |batch, _, _, _| values.extend_from_slice(batch),
    )?;
    Ok(values)
}

/// Reads a whole required fixed-width chunk in batches of `batch_row_count` rows with
/// default options, passing the whole file as the chunk's bytes.
pub(super) fn read_chunk(
    file: &[u8],
    chunk: &Chunk,
    batch_row_count: u32,
) -> Result<Vec<u8>, ReadError> {
    read_chunk_with_options(file, chunk, batch_row_count, ReadOptions::new())
}

/// Reads a whole nullable fixed-width chunk in batches of `batch_row_count` rows,
/// returning one `Option<Vec<u8>>` per row and the summed `null_count` reported by
/// `Progress`.
pub(super) fn read_nullable_chunk(
    file: &[u8],
    chunk: &Chunk,
    batch_row_count: u32,
) -> Result<(Vec<Option<Vec<u8>>>, u32), ReadError> {
    let value_size = chunk.value_size().unwrap() as usize;
    let mut decoded = Vec::new();
    let mut total_nulls = 0_u32;
    drive_chunk_read(
        file,
        chunk,
        batch_row_count,
        ReadOptions::new(),
        true,
        |batch, validity, rows, reported_nulls| {
            let (batch_rows, batch_nulls) =
                unpack_nullable_rows(batch, validity, rows as usize, value_size);
            assert_eq!(batch_nulls, reported_nulls);
            decoded.extend(batch_rows);
            total_nulls += batch_nulls;
        },
    )?;
    Ok((decoded, total_nulls))
}

/// Shared batch-reading driver for required and nullable `BYTE_ARRAY` chunks.
fn drive_byte_array_read(
    file: &[u8],
    chunk: &Chunk,
    batch_row_count: u32,
    values_capacity: usize,
    options: ReadOptions,
    nullable: bool,
    mut on_batch: impl FnMut(&[u8], &[u8], &[u8], usize, u32),
) -> Result<(), ReadError> {
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(chunk, &Limits::new(), options);
    let mut values = vec![0xDE_u8; values_capacity];
    let mut offsets = vec![0xAA_u8; (batch_row_count as usize + 1) * 4];
    let mut validity = vec![
        0x55_u8;
        if nullable {
            (batch_row_count as usize).div_ceil(8)
        } else {
            0
        }
    ];
    loop {
        let mut output = ColumnOutput::new(&mut values).with_offsets(&mut offsets);
        if nullable {
            output = output.with_validity(&mut validity);
        }
        let progress = reader.read(
            ChunkBytes::new(file, 0),
            &mut codecs,
            &mut output,
            batch_row_count,
        )?;
        assert_eq!(output.row_count(), progress.row_count());
        assert_eq!(output.null_count(), progress.null_count());
        if !nullable {
            assert_eq!(progress.null_count(), 0);
        }
        let rows = progress.row_count() as usize;
        let bytes_written = usize::try_from(output.values_size()).unwrap();
        on_batch(
            &values[..bytes_written],
            &offsets,
            &validity,
            rows,
            progress.null_count(),
        );
        match progress.stopped() {
            Stopped::Done => {}
            Stopped::ChunkEnd => return Ok(()),
            Stopped::MissingBytes { .. } => panic!("the whole file was given"),
            Stopped::OutputFull { needed } => {
                if rows == 0 {
                    values.resize(needed as usize, 0);
                }
            }
        }
    }
}

/// Reads a whole required `BYTE_ARRAY` chunk in batches of up to `batch_row_count` rows
/// and starting `values_capacity` bytes (growing only when a single value exceeds the
/// buffer).
pub(super) fn read_byte_array_chunk(
    file: &[u8],
    chunk: &Chunk,
    batch_row_count: u32,
    values_capacity: usize,
    options: ReadOptions,
) -> Result<Vec<Vec<u8>>, ReadError> {
    let mut decoded = Vec::new();
    drive_byte_array_read(
        file,
        chunk,
        batch_row_count,
        values_capacity,
        options,
        false,
        |values, offsets, _, rows, _| {
            decoded.extend(unpack_byte_array_rows(values, offsets, rows));
        },
    )?;
    Ok(decoded)
}

/// Reads a whole nullable `BYTE_ARRAY` chunk in batches of up to `batch_row_count` rows
/// and starting `values_capacity` bytes.
pub(super) fn read_nullable_byte_array_chunk(
    file: &[u8],
    chunk: &Chunk,
    batch_row_count: u32,
    values_capacity: usize,
    options: ReadOptions,
) -> Result<(Vec<Option<Vec<u8>>>, u32), ReadError> {
    let mut decoded = Vec::new();
    let mut total_nulls = 0_u32;
    drive_byte_array_read(
        file,
        chunk,
        batch_row_count,
        values_capacity,
        options,
        true,
        |values, offsets, validity, rows, reported_nulls| {
            let (batch_rows, batch_nulls) =
                unpack_nullable_byte_array_rows(values, offsets, validity, rows);
            assert_eq!(batch_nulls, reported_nulls);
            decoded.extend(batch_rows);
            total_nulls += batch_nulls;
        },
    )?;
    Ok((decoded, total_nulls))
}

/// Drives `reader.read` into `output` starting from an empty byte window and fetching
/// only the exact byte range each [`Stopped::MissingBytes`] asks for.
fn drive_incremental_read(
    file: &[u8],
    chunk: &Chunk,
    output: &mut ColumnOutput<'_>,
    batch_row_count: u32,
    options: ReadOptions,
) -> Result<usize, ReadError> {
    let total_rows = u32::try_from(chunk.value_count()).unwrap();
    let range = chunk.byte_range();
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(chunk, &Limits::new(), options);
    let mut window = range.start..range.start;
    let mut fetch_count = 0;
    loop {
        let held =
            &file[usize::try_from(window.start).unwrap()..usize::try_from(window.end).unwrap()];
        let room = (total_rows - output.row_count()).min(batch_row_count);
        let progress = reader.read(
            ChunkBytes::new(held, window.start),
            &mut codecs,
            output,
            room,
        )?;
        match progress.stopped() {
            Stopped::Done if output.row_count() == total_rows => break,
            Stopped::Done => {}
            Stopped::ChunkEnd => break,
            Stopped::OutputFull { .. } => panic!("incremental test sized values buffer generously"),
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
    Ok(fetch_count)
}

/// Reads a whole required fixed-width chunk by starting with an empty slice and fetching
/// only the exact byte range each [`Stopped::MissingBytes`] asks for.
pub(super) fn read_chunk_incrementally(
    file: &[u8],
    chunk: &Chunk,
    batch_row_count: u32,
    options: ReadOptions,
) -> Result<(Vec<u8>, usize), ReadError> {
    let total_rows = usize::try_from(chunk.value_count()).unwrap();
    let mut batch = vec![0_u8; total_rows * chunk.value_size().unwrap() as usize];
    let mut output = ColumnOutput::new(&mut batch);
    let fetch_count = drive_incremental_read(file, chunk, &mut output, batch_row_count, options)?;
    Ok((batch, fetch_count))
}

/// Reads a whole nullable fixed-width chunk incrementally by fetching only the byte
/// ranges requested by [`Stopped::MissingBytes`].
pub(super) fn read_nullable_chunk_incrementally(
    file: &[u8],
    chunk: &Chunk,
    batch_row_count: u32,
    options: ReadOptions,
) -> Result<(Vec<Option<Vec<u8>>>, u32, usize), ReadError> {
    let value_size = chunk.value_size().unwrap() as usize;
    let total_rows = usize::try_from(chunk.value_count()).unwrap();
    let mut batch = vec![0xDE_u8; total_rows * value_size];
    let mut validity = vec![0x55_u8; total_rows.div_ceil(8)];
    let mut output = ColumnOutput::new(&mut batch).with_validity(&mut validity);
    let fetch_count = drive_incremental_read(file, chunk, &mut output, batch_row_count, options)?;
    let null_count = output.null_count();
    let (decoded, unpacked_nulls) = unpack_nullable_rows(&batch, &validity, total_rows, value_size);
    assert_eq!(unpacked_nulls, null_count);
    Ok((decoded, null_count, fetch_count))
}

/// Reads a whole required or nullable `BYTE_ARRAY` chunk incrementally by fetching only
/// the byte ranges requested by [`Stopped::MissingBytes`].
pub(super) fn read_byte_array_chunk_incrementally(
    file: &[u8],
    chunk: &Chunk,
    batch_row_count: u32,
    values_capacity: usize,
    options: ReadOptions,
) -> Result<(Vec<Option<Vec<u8>>>, u32, usize), ReadError> {
    let total_rows = usize::try_from(chunk.value_count()).unwrap();
    let nullable = chunk.definition_level_max() > 0;
    let mut values = vec![0xDE_u8; values_capacity];
    let mut offsets = vec![0xAA_u8; (total_rows + 1) * 4];
    let mut validity = vec![0x55_u8; if nullable { total_rows.div_ceil(8) } else { 0 }];
    let mut output = ColumnOutput::new(&mut values).with_offsets(&mut offsets);
    if nullable {
        output = output.with_validity(&mut validity);
    }
    let fetch_count = drive_incremental_read(file, chunk, &mut output, batch_row_count, options)?;
    let bytes_written = usize::try_from(output.values_size()).unwrap();
    let null_count = output.null_count();
    if nullable {
        let (decoded, unpacked_nulls) = unpack_nullable_byte_array_rows(
            &values[..bytes_written],
            &offsets,
            &validity,
            total_rows,
        );
        assert_eq!(unpacked_nulls, null_count);
        Ok((decoded, null_count, fetch_count))
    } else {
        assert_eq!(null_count, 0);
        let decoded = unpack_byte_array_rows(&values[..bytes_written], &offsets, total_rows)
            .into_iter()
            .map(Some)
            .collect();
        Ok((decoded, 0, fetch_count))
    }
}

// ---------------------------------------------------------------------------
// Unified round-trip verification
// ---------------------------------------------------------------------------

/// Verification counterpart to [`WriteRows`] for [`assert_round_trip`].
pub(super) trait RoundTripRows: WriteRows {
    const DEFINITION_LEVEL_MAX: u8;

    fn row_count(&self) -> usize;

    fn assert_matches(&self, file: &[u8], chunk: &Chunk, column: &str, row_group: usize);
}

impl<T: ParquetScalar + AsBytes> RoundTripRows for Vec<T> {
    const DEFINITION_LEVEL_MAX: u8 = 0;

    fn row_count(&self) -> usize {
        self.len()
    }

    fn assert_matches(&self, file: &[u8], chunk: &Chunk, column: &str, row_group: usize) {
        if chunk.value_size().is_none() {
            let expected: Vec<Vec<u8>> = self.iter().map(|v| v.as_bytes().to_vec()).collect();
            for batch in ROUND_TRIP_BATCH_ROW_COUNTS {
                assert_eq!(
                    read_byte_array_chunk(file, chunk, batch, 1 << 20, ReadOptions::new()).unwrap(),
                    expected,
                    "{column}: row group {row_group} in batches of {batch}"
                );
            }
            return;
        }
        let expected: Vec<u8> = self
            .iter()
            .flat_map(|value| value.as_bytes().to_vec())
            .collect();
        for batch in ROUND_TRIP_BATCH_ROW_COUNTS {
            assert_eq!(
                read_chunk(file, chunk, batch).unwrap(),
                expected,
                "{column}: row group {row_group} in batches of {batch}"
            );
        }
    }
}

impl<T: ParquetScalar + AsBytes> RoundTripRows for Vec<Option<T>> {
    const DEFINITION_LEVEL_MAX: u8 = 1;

    fn row_count(&self) -> usize {
        self.len()
    }

    fn assert_matches(&self, file: &[u8], chunk: &Chunk, column: &str, row_group: usize) {
        let expected: Vec<Option<Vec<u8>>> = self
            .iter()
            .map(|opt| opt.as_ref().map(|value| value.as_bytes().to_vec()))
            .collect();
        let expected_nulls = u32::try_from(self.iter().filter(|v| v.is_none()).count()).unwrap();
        for batch in ROUND_TRIP_BATCH_ROW_COUNTS {
            let (got, nulls) = if chunk.value_size().is_none() {
                read_nullable_byte_array_chunk(file, chunk, batch, 1 << 20, ReadOptions::new())
                    .unwrap()
            } else {
                read_nullable_chunk(file, chunk, batch).unwrap()
            };
            assert_eq!(
                nulls, expected_nulls,
                "{column}: row group {row_group} null count (batch {batch})"
            );
            assert_eq!(
                got, expected,
                "{column}: row group {row_group} values (batch {batch})"
            );
        }
    }
}

/// Writes `row_groups` (required or nullable), reads every chunk back with Parkay in
/// batches of several sizes, and compares with the written values.
pub(super) fn assert_round_trip<R: RoundTripRows>(
    column: &str,
    row_groups: &[R],
    properties: WriterPropertiesBuilder,
) {
    let file = write_file(column, row_groups, properties);
    let opened = open_file(&file);
    for (index, written) in row_groups.iter().enumerate() {
        let chunk = chunk_of(&opened, u32::try_from(index).unwrap()).unwrap();
        assert_eq!(chunk.value_count(), written.row_count() as u64);
        assert_eq!(chunk.definition_level_max(), R::DEFINITION_LEVEL_MAX);
        written.assert_matches(&file, &chunk, column, index);
    }
}
