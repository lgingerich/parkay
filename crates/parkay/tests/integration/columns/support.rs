//! Shared fixture writers, arrow-rs reference readers, and Parkay test drivers for
//! column chunk integration tests.

use std::path::PathBuf;
use std::sync::Arc;

use arrow_buffer::i256;
use bytes::Bytes;
use parkay::Limits;
use parkay::column::{
    Chunk, ChunkBytes, ChunkError, Codecs, ColumnOutput, ColumnReader, ReadError, ReadOptions,
    Stopped, ValuesLayout,
};
use parkay::metadata::{
    ChunkFacts, ChunkSlot, Columns, Metadata, Node, Opened, Request, Schema, open,
};
use parkay::pruning::OffsetIndex;
use parquet::basic::{BrotliLevel, Compression, Encoding, GzipLevel, ZstdLevel};
use parquet::column::reader::get_typed_column_reader;
use parquet::column::writer::ColumnWriterImpl;
use parquet::data_type::{
    AsBytes, BoolType, ByteArray, ByteArrayType, DataType, DoubleType, FixedLenByteArray,
    FixedLenByteArrayType, FloatType, Int32Type, Int64Type, Int96, Int96Type,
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

impl ParquetScalar for f32 {
    type Data = FloatType;
}

impl ParquetScalar for f64 {
    type Data = DoubleType;
}

impl ParquetScalar for bool {
    type Data = BoolType;
}

impl ParquetScalar for Int96 {
    type Data = Int96Type;
}

impl ParquetScalar for ByteArray {
    type Data = ByteArrayType;
}

impl ParquetScalar for FixedLenByteArray {
    type Data = FixedLenByteArrayType;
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

/// Reads all values (and definition levels when `nullable`) plus `max_def_level` from
/// `column` of `row_group` using arrow-rs.
pub(super) fn arrow_read_raw<T: DataType>(
    file: &[u8],
    row_group: usize,
    column: usize,
    nullable: bool,
) -> (Vec<T::T>, Vec<i16>, i16) {
    let reader = SerializedFileReader::new(Bytes::copy_from_slice(file)).unwrap();
    let max_def_level = reader
        .metadata()
        .file_metadata()
        .schema_descr()
        .column(column)
        .max_def_level();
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
    (values, def_levels, max_def_level)
}

/// What arrow-rs reads from required column `column` of `row_group`, as value bytes back
/// to back.
pub(super) fn arrow_values_at<T: DataType>(file: &[u8], row_group: usize, column: usize) -> Vec<u8>
where
    T::T: AsBytes,
{
    let (values, _, _) = arrow_read_raw::<T>(file, row_group, column, false);
    values
        .iter()
        .flat_map(|value| value.as_bytes().to_vec())
        .collect()
}

/// What arrow-rs reads from required `BYTE_ARRAY` column `column` of `row_group`, as
/// individual byte vectors.
pub(super) fn arrow_byte_arrays_at(file: &[u8], row_group: usize, column: usize) -> Vec<Vec<u8>> {
    let (values, _, _) = arrow_read_raw::<ByteArrayType>(file, row_group, column, false);
    values.into_iter().map(|v| v.data().to_vec()).collect()
}

/// What arrow-rs reads from nullable (flat or optional-struct) column `column` of
/// `row_group`: one `Option<Vec<u8>>` per row.
pub(super) fn arrow_nullable_at<T: DataType>(
    file: &[u8],
    row_group: usize,
    column: usize,
) -> Vec<Option<Vec<u8>>>
where
    T::T: AsBytes,
{
    let (values, def_levels, max_def) = arrow_read_raw::<T>(file, row_group, column, true);
    let mut value_iter = values.iter();
    let out = def_levels
        .into_iter()
        .map(|level| (level == max_def).then(|| value_iter.next().unwrap().as_bytes().to_vec()))
        .collect();
    assert!(value_iter.next().is_none());
    out
}

/// What arrow-rs reads from non-repeated column `column` of `row_group`, each value
/// turned into its output bytes by `output`: one entry per row, `None` for a null.
pub(super) fn arrow_rows_at<T: DataType>(
    file: &[u8],
    (row_group, column): (usize, usize),
    nullable: bool,
    output: impl Fn(&T::T) -> Vec<u8>,
) -> Vec<Option<Vec<u8>>> {
    let (values, def_levels, max_def) = arrow_read_raw::<T>(file, row_group, column, nullable);
    if !nullable {
        return values.iter().map(|value| Some(output(value))).collect();
    }
    let mut value_iter = values.iter();
    let out = def_levels
        .into_iter()
        .map(|level| (level == max_def).then(|| output(value_iter.next().unwrap())))
        .collect();
    assert!(value_iter.next().is_none());
    out
}

/// The nanoseconds since the Unix epoch arrow-rs reads an `INT96` timestamp as
/// (`Int96::to_nanos`, its default `Timestamp(Nanosecond)`), as little-endian bytes.
pub(super) fn int96_output(value: &Int96) -> Vec<u8> {
    value.to_nanos().to_le_bytes().to_vec()
}

/// The integer arrow-rs reads a big-endian two's-complement decimal as, `output_size`
/// (16 or 32) bytes little-endian: `Decimal128` or `Decimal256`, from the value
/// sign-extended, and `0` for an empty value.
///
/// # Panics
///
/// Panics, as arrow-rs does, if `value` is longer than `output_size`.
pub(super) fn decimal_output(value: &[u8], output_size: usize) -> Vec<u8> {
    let Some(&first) = value.first() else {
        return vec![0; output_size];
    };
    let mut extended = vec![if first & 0x80 == 0 { 0 } else { u8::MAX }; output_size];
    extended[output_size - value.len()..].copy_from_slice(value);
    match output_size {
        16 => i128::from_be_bytes(extended.try_into().unwrap())
            .to_le_bytes()
            .to_vec(),
        32 => i256::from_be_bytes(extended.try_into().unwrap())
            .to_le_bytes()
            .to_vec(),
        other => panic!("no Arrow decimal is {other} bytes"),
    }
}

/// A `BOOLEAN` value as the rows of a read are compared: its bit as the byte `0` or `1`
/// ([`OutputBuffers::rows`]).
pub(super) fn boolean_output(value: bool) -> Vec<u8> {
    vec![u8::from(value)]
}

/// Loads a fixture file from the pinned `testdata/parquet-testing/data/` submodule.
pub(super) fn parquet_testing_file(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/parquet-testing/data")
        .join(name);
    std::fs::read(&path)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", path.display()))
}

/// Splits one CSV line into optional field values, respecting `"..."` quotes (which may
/// contain commas). An unquoted empty field is `None` (null); a quoted field is `Some`.
fn split_csv_line(line: &str) -> Vec<Option<String>> {
    let mut fields = Vec::new();
    let bytes = line.as_bytes();
    let mut index = 0;
    loop {
        if index < bytes.len() && bytes[index] == b'"' {
            index += 1;
            let start = index;
            while index < bytes.len() && bytes[index] != b'"' {
                index += 1;
            }
            fields.push(Some(line[start..index].to_owned()));
            if index < bytes.len() {
                index += 1; // closing quote
            }
            if index < bytes.len() && bytes[index] == b',' {
                index += 1;
            } else {
                break;
            }
        } else {
            let start = index;
            while index < bytes.len() && bytes[index] != b',' {
                index += 1;
            }
            let raw = &line[start..index];
            fields.push((!raw.is_empty()).then(|| raw.to_owned()));
            if index < bytes.len() && bytes[index] == b',' {
                index += 1;
            } else {
                break;
            }
        }
    }
    fields
}

/// The fields of the parquet-testing CSV `name`, a column at a time, unquoted.
fn csv_columns(name: &str, column_count: usize) -> Vec<Vec<Option<String>>> {
    let csv = String::from_utf8(parquet_testing_file(name)).unwrap();
    let mut columns = vec![Vec::new(); column_count];
    // The first line names the columns.
    for line in csv.lines().skip(1) {
        let fields = split_csv_line(line);
        assert_eq!(fields.len(), column_count, "{name}: row {line:?}");
        for (column, field) in columns.iter_mut().zip(fields) {
            column.push(field);
        }
    }
    columns
}

/// Reads every column of the parquet-testing file `name`, of `INT32`, `INT64`, and
/// `BYTE_ARRAY` values, against arrow-rs and against `csv`, the CSV of its expected
/// values: in batches of a row, of a few rows, and of many, and through a values buffer
/// too small for most of its byte arrays. Returns each column's data page encodings.
pub(super) fn assert_parquet_testing_file_matches(
    name: &str,
    csv: &str,
) -> Vec<parkay::metadata::Encodings> {
    let file = parquet_testing_file(name);
    let opened = open_file(&file);
    let column_count = opened.schema.column_count();
    let csv_columns = csv_columns(csv, column_count as usize);
    (0..column_count)
        .map(|column| {
            let chunk = chunk_at(&opened, 0, column).unwrap();
            let physical_type = chunk.physical_type();
            let label = format!("{name}: column {column}");
            let expected = super::dictionary::arrow_expected_rows(
                &file,
                0,
                column as usize,
                physical_type,
                chunk.definition_level_max() > 0,
                value_size(&chunk),
                false,
            );
            let options = ReadOptions::new().with_validate_utf8(true);
            for (batch, values_capacity) in [(1, 1 << 16), (37, 1 << 16), (1000, 1 << 16), (64, 16)]
            {
                let (rows, _) = read_rows(&file, &chunk, batch, values_capacity, options).unwrap();
                assert_eq!(rows, expected, "{label}, batch {batch}");
            }
            let from_csv: Vec<Option<Vec<u8>>> = csv_columns[column as usize]
                .iter()
                .map(|field| {
                    field.as_ref().map(|text| match physical_type {
                        parkay::metadata::PhysicalType::Int32 => {
                            text.parse::<i32>().unwrap().to_le_bytes().to_vec()
                        }
                        parkay::metadata::PhysicalType::Int64 => {
                            text.parse::<i64>().unwrap().to_le_bytes().to_vec()
                        }
                        parkay::metadata::PhysicalType::ByteArray => text.as_bytes().to_vec(),
                        other => panic!("{label}: unexpected physical type {other:?}"),
                    })
                })
                .collect();
            assert_eq!(expected, from_csv, "{label} against its CSV");
            data_page_encodings(&file, column)
        })
        .collect()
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

/// `count` values drawn from `palette`: all of it in order first, so every entry is
/// written, then repeatable picks from `seed`.
pub(super) fn drawn_from<T: Clone>(palette: &[T], count: usize, seed: u64) -> Vec<T> {
    sequence(count, seed ^ 0x5A5A)
        .enumerate()
        .map(|(index, random)| {
            let pick = if index < palette.len() {
                index
            } else {
                usize::try_from(random % palette.len() as u64).unwrap()
            };
            palette[pick].clone()
        })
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

/// The leaf column of `file` that `chunk` is a chunk of.
pub(super) fn leaf_of<'a>(file: &'a OpenedFile, chunk: &Chunk) -> Node<'a> {
    for row_group in 0..file.metadata.row_group_count() {
        for column in 0..file.schema.column_count() {
            if chunk_at(file, row_group, column).ok().as_ref() == Some(chunk) {
                return file.schema.column(column).unwrap();
            }
        }
    }
    panic!("the chunk is not in the file");
}

/// The node on `leaf`'s path, `leaf` included, whose definition level is `threshold`. In
/// a column without repetition every level `1..=definition_level_max` is one optional
/// node's.
pub(super) fn ancestor_at(leaf: Node<'_>, threshold: u8) -> Node<'_> {
    let mut node = leaf;
    while node.definition_level_max() != threshold {
        node = node.parent().expect("a node on the path has the threshold");
    }
    node
}

/// The bytes one row of `chunk` takes in the output, or `None` for byte arrays, whose
/// rows vary.
pub(super) fn value_size(chunk: &Chunk) -> Option<usize> {
    match chunk.values_layout() {
        ValuesLayout::Fixed { value_size } => Some(value_size as usize),
        ValuesLayout::Variable => None,
        other => panic!("a layout these tests do not read: {other:?}"),
    }
}

/// The one column's chunk in row group `row_group`.
pub(super) fn chunk_of(file: &OpenedFile, row_group: u32) -> Result<Chunk, ChunkError> {
    chunk_at(file, row_group, 0)
}

/// Writes `rows` as the one row group of a file whose column is declared `declaration`,
/// and returns the file with its chunk.
pub(super) fn written_chunk<R: WriteRows>(
    declaration: &str,
    rows: &R,
    properties: WriterPropertiesBuilder,
) -> (Vec<u8>, Chunk) {
    let file = write_file(declaration, std::slice::from_ref(rows), properties);
    let chunk = chunk_of(&open_file(&file), 0).unwrap();
    (file, chunk)
}

/// The data page encodings the footer gives for column `column` of row group 0.
pub(super) fn data_page_encodings(file: &[u8], column: u32) -> parkay::metadata::Encodings {
    let opened = open_file(file);
    let mut facts = ChunkFacts::new();
    let request = Request::new(Columns::All, 0..1)
        .with_location()
        .with_data_page_encodings();
    opened.metadata.extract(&request, &mut facts).unwrap();
    let slot = ChunkSlot {
        row_group: 0,
        column,
    };
    facts.location(slot).unwrap().data_page_encodings().unwrap()
}

/// `file`, written by arrow-rs with one PLAIN chunk, with its first data page's header
/// changed to say its values are in `encoding` (its value in `parquet.thrift`, below 64).
pub(super) fn with_first_page_claimed(
    file: &[u8],
    chunk: &Chunk,
    value_count: i32,
    encoding: u8,
) -> Vec<u8> {
    let mut file = file.to_vec();
    let start = usize::try_from(chunk.byte_range().start).unwrap();
    // The `DataPageHeader`'s fields 1 and 2 as compact `i32`s: `num_values`, then the
    // encoding, PLAIN (zigzag 0), which becomes `encoding`.
    let mut pattern = vec![0x15];
    let mut zigzag = u32::try_from(value_count).unwrap() << 1;
    while zigzag >= 0x80 {
        pattern.push(u8::try_from(zigzag & 0x7F).unwrap() | 0x80);
        zigzag >>= 7;
    }
    pattern.push(u8::try_from(zigzag).unwrap());
    pattern.extend([0x15, 0x00]);
    let header = &file[start..start + 64];
    let at = header
        .windows(pattern.len())
        .position(|window| window == pattern.as_slice())
        .expect("the data page header");
    file[start + at + pattern.len() - 1] = encoding << 1;
    file
}

/// Bytes of values a read of byte arrays starts with when a test does not size them
/// itself: room enough that no value of these tests overflows it.
pub(super) const BYTE_ARRAY_VALUES_CAPACITY: usize = 1 << 20;

/// The caller's buffers for reading rows of a chunk, sized by its values layout and
/// nullability, and dirty, so a test sees every byte and bit the reader must write.
pub(super) struct OutputBuffers {
    layout: ValuesLayout,
    nullable: bool,
    values: Vec<u8>,
    offsets: Vec<u8>,
    validity: Vec<u8>,
}

impl OutputBuffers {
    /// Room for `row_count` rows of `chunk`: the bytes the rows take, or, for byte arrays,
    /// whose rows vary, `values_capacity` bytes.
    pub(super) fn new(chunk: &Chunk, row_count: usize, values_capacity: usize) -> Self {
        let layout = chunk.values_layout();
        let nullable = chunk.definition_level_max() > 0;
        let (values_size, offsets_size) = match layout {
            ValuesLayout::Fixed { value_size } => (row_count * value_size as usize, 0),
            ValuesLayout::Bitmap => (row_count.div_ceil(8), 0),
            ValuesLayout::Variable => (values_capacity, (row_count + 1) * 4),
            other => panic!("a layout these tests do not read: {other:?}"),
        };
        let validity_size = if nullable { row_count.div_ceil(8) } else { 0 };
        Self {
            layout,
            nullable,
            values: vec![0xDE; values_size],
            offsets: vec![0xAA; offsets_size],
            validity: vec![0x55; validity_size],
        }
    }

    /// An output over the buffers, with the offsets of byte arrays and the validity of a
    /// nullable chunk.
    pub(super) fn output(&mut self) -> ColumnOutput<'_, 'static> {
        let mut output = ColumnOutput::new(&mut self.values);
        if self.layout == ValuesLayout::Variable {
            output = output.with_offsets(&mut self.offsets);
        }
        if self.nullable {
            output = output.with_validity(&mut self.validity);
        }
        output
    }

    /// Checks that `values_size`, the bytes an output reports for its `row_count` rows, is
    /// what the rows take.
    fn assert_values_size(&self, row_count: u32, values_size: u64) {
        match self.layout {
            ValuesLayout::Fixed { value_size } => {
                assert_eq!(values_size, u64::from(row_count) * u64::from(value_size));
            }
            ValuesLayout::Bitmap => assert_eq!(values_size, u64::from(row_count.div_ceil(8))),
            // Byte arrays take what their values do, which their offsets say.
            ValuesLayout::Variable => {}
            other => panic!("a layout these tests do not read: {other:?}"),
        }
    }

    /// The first `row_count` rows, of which an output reports `values_size` bytes of
    /// values: one entry per row, `None` for a null, and otherwise a fixed-width row's
    /// bytes, a bit as the byte `0` or `1`, or a byte array's bytes.
    pub(super) fn rows(&self, row_count: usize, values_size: u64) -> Vec<Option<Vec<u8>>> {
        let is_valid = |row| !self.nullable || bit_at(&self.validity, row);
        match self.layout {
            ValuesLayout::Fixed { value_size } => {
                let size = value_size as usize;
                (0..row_count)
                    .map(|row| {
                        is_valid(row).then(|| self.values[row * size..(row + 1) * size].to_vec())
                    })
                    .collect()
            }
            ValuesLayout::Bitmap => (0..row_count)
                .map(|row| is_valid(row).then(|| boolean_output(bit_at(&self.values, row))))
                .collect(),
            ValuesLayout::Variable => {
                let values = &self.values[..usize::try_from(values_size).unwrap()];
                if self.nullable {
                    unpack_nullable_byte_array_rows(
                        values,
                        &self.offsets,
                        &self.validity,
                        row_count,
                    )
                    .0
                } else {
                    unpack_byte_array_rows(values, &self.offsets, row_count)
                        .into_iter()
                        .map(Some)
                        .collect()
                }
            }
            other => panic!("a layout these tests do not read: {other:?}"),
        }
    }
}

/// Reads all of `chunk` in batches of `batch_row_count` rows, each into a fresh output
/// over the same dirty [`OutputBuffers`], whose byte arrays start with `values_capacity`
/// bytes and grow only when a single value does not fit, passing the whole file as the
/// chunk's bytes. Returns one entry per row ([`OutputBuffers::rows`]) and the summed null
/// count `Progress` reported.
pub(super) fn read_rows(
    file: &[u8],
    chunk: &Chunk,
    batch_row_count: u32,
    values_capacity: usize,
    options: ReadOptions,
) -> Result<(Vec<Option<Vec<u8>>>, u32), ReadError> {
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(chunk, &Limits::new(), options);
    // Reused across batches, to check that the reader overwrites every byte and bit.
    let mut buffers = OutputBuffers::new(chunk, batch_row_count as usize, values_capacity);
    let mut decoded = Vec::new();
    let mut total_nulls = 0_u32;
    loop {
        let mut output = buffers.output();
        let progress = reader.read(
            ChunkBytes::new(file, 0),
            &mut codecs,
            &mut output,
            batch_row_count,
        )?;
        let rows = progress.row_count();
        assert_eq!(output.row_count(), rows);
        assert_eq!(output.null_count(), progress.null_count());
        let values_size = output.values_size();
        buffers.assert_values_size(rows, values_size);
        let batch = buffers.rows(rows as usize, values_size);
        let batch_nulls = batch.iter().filter(|row| row.is_none()).count();
        assert_eq!(batch_nulls, progress.null_count() as usize);
        decoded.extend(batch);
        total_nulls += progress.null_count();
        match progress.stopped() {
            Stopped::Done => {}
            Stopped::ChunkEnd => return Ok((decoded, total_nulls)),
            Stopped::MissingBytes { .. } => panic!("the whole file was given"),
            Stopped::OutputFull { needed, .. } => {
                assert_eq!(
                    buffers.layout,
                    ValuesLayout::Variable,
                    "only byte arrays vary"
                );
                if rows == 0 {
                    buffers.values.resize(needed as usize, 0);
                }
            }
        }
    }
}

/// Reads a whole required fixed-width chunk in batches of `batch_row_count` rows with
/// explicit `options`, passing the whole file as the chunk's bytes: its rows back to back.
pub(super) fn read_chunk_with_options(
    file: &[u8],
    chunk: &Chunk,
    batch_row_count: u32,
    options: ReadOptions,
) -> Result<Vec<u8>, ReadError> {
    let (rows, _) = read_rows(file, chunk, batch_row_count, 0, options)?;
    Ok(rows.into_iter().flatten().flatten().collect())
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
    read_rows(file, chunk, batch_row_count, 0, ReadOptions::new())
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
    let (rows, _) = read_rows(file, chunk, batch_row_count, values_capacity, options)?;
    Ok(rows.into_iter().map(Option::unwrap).collect())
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
    read_rows(file, chunk, batch_row_count, values_capacity, options)
}

/// Drives `reader.read` into `output` starting from an empty byte window and fetching
/// only the exact byte range each [`Stopped::MissingBytes`] asks for.
fn drive_incremental_read(
    file: &[u8],
    chunk: &Chunk,
    output: &mut ColumnOutput<'_, '_>,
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

/// Reads all of `chunk` into one output over dirty [`OutputBuffers`], whose byte arrays
/// get `values_capacity` bytes, starting from an empty slice and fetching only the exact
/// byte range each [`Stopped::MissingBytes`] asks for. Returns one entry per row
/// ([`OutputBuffers::rows`]), the null count, and how many fetches it took.
pub(super) fn read_rows_incrementally(
    file: &[u8],
    chunk: &Chunk,
    batch_row_count: u32,
    values_capacity: usize,
    options: ReadOptions,
) -> Result<(Vec<Option<Vec<u8>>>, u32, usize), ReadError> {
    let total_rows = u32::try_from(chunk.value_count()).unwrap();
    let mut buffers = OutputBuffers::new(chunk, total_rows as usize, values_capacity);
    let mut output = buffers.output();
    let fetch_count = drive_incremental_read(file, chunk, &mut output, batch_row_count, options)?;
    let (null_count, values_size) = (output.null_count(), output.values_size());
    buffers.assert_values_size(total_rows, values_size);
    let rows = buffers.rows(total_rows as usize, values_size);
    assert_eq!(
        rows.iter().filter(|row| row.is_none()).count(),
        null_count as usize
    );
    Ok((rows, null_count, fetch_count))
}

/// Reads a whole required fixed-width chunk by starting with an empty slice and fetching
/// only the exact byte range each [`Stopped::MissingBytes`] asks for.
pub(super) fn read_chunk_incrementally(
    file: &[u8],
    chunk: &Chunk,
    batch_row_count: u32,
    options: ReadOptions,
) -> Result<(Vec<u8>, usize), ReadError> {
    let (rows, _, fetch_count) = read_rows_incrementally(file, chunk, batch_row_count, 0, options)?;
    Ok((rows.into_iter().flatten().flatten().collect(), fetch_count))
}

/// Reads a whole nullable fixed-width chunk incrementally by fetching only the byte
/// ranges requested by [`Stopped::MissingBytes`].
pub(super) fn read_nullable_chunk_incrementally(
    file: &[u8],
    chunk: &Chunk,
    batch_row_count: u32,
    options: ReadOptions,
) -> Result<(Vec<Option<Vec<u8>>>, u32, usize), ReadError> {
    read_rows_incrementally(file, chunk, batch_row_count, 0, options)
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
    read_rows_incrementally(file, chunk, batch_row_count, values_capacity, options)
}

// ---------------------------------------------------------------------------
// Unified round-trip verification
// ---------------------------------------------------------------------------

/// Verification counterpart to [`WriteRows`] for [`assert_round_trip`].
pub(super) trait RoundTripRows: WriteRows {
    const DEFINITION_LEVEL_MAX: u8;

    /// The rows as a read writes them: each value's bytes, `None` for a null.
    fn expected_rows(&self) -> Vec<Option<Vec<u8>>>;
}

impl<T: ParquetScalar + AsBytes> RoundTripRows for Vec<T> {
    const DEFINITION_LEVEL_MAX: u8 = 0;

    fn expected_rows(&self) -> Vec<Option<Vec<u8>>> {
        self.iter()
            .map(|value| Some(value.as_bytes().to_vec()))
            .collect()
    }
}

impl<T: ParquetScalar + AsBytes> RoundTripRows for Vec<Option<T>> {
    const DEFINITION_LEVEL_MAX: u8 = 1;

    fn expected_rows(&self) -> Vec<Option<Vec<u8>>> {
        self.iter()
            .map(|row| row.as_ref().map(|value| value.as_bytes().to_vec()))
            .collect()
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
        let expected = written.expected_rows();
        assert_eq!(chunk.value_count(), expected.len() as u64);
        assert_eq!(chunk.definition_level_max(), R::DEFINITION_LEVEL_MAX);
        let expected_nulls =
            u32::try_from(expected.iter().filter(|row| row.is_none()).count()).unwrap();
        for batch in ROUND_TRIP_BATCH_ROW_COUNTS {
            let (got, nulls) = read_rows(
                &file,
                &chunk,
                batch,
                BYTE_ARRAY_VALUES_CAPACITY,
                ReadOptions::new(),
            )
            .unwrap();
            assert_eq!(
                nulls, expected_nulls,
                "{column}: row group {index} null count (batch {batch})"
            );
            assert_eq!(
                got, expected,
                "{column}: row group {index} values (batch {batch})"
            );
        }
    }
}

/// Extracts and decodes the [`OffsetIndex`] and row-group row count for `(row_group, column)`.
pub(super) fn extract_offset_index(
    file: &[u8],
    opened: &OpenedFile,
    row_group: u32,
    column: u32,
) -> Option<(OffsetIndex, u64)> {
    let request = Request::new(Columns::All, row_group..row_group + 1).with_page_index_locations();
    let mut facts = ChunkFacts::new();
    opened.metadata.extract(&request, &mut facts).unwrap();
    let slot = ChunkSlot { row_group, column };
    let locs = facts.page_index_locations(slot)?;
    let range = locs.offset_index()?;
    let rg_rows = opened.metadata.row_group_row_count(row_group).unwrap();
    let start = usize::try_from(range.offset()).unwrap();
    let end = usize::try_from(range.end()).unwrap();
    let mut index = OffsetIndex::new();
    index
        .decode(&file[start..end], rg_rows, &Limits::new())
        .unwrap();
    Some((index, rg_rows))
}

/// Clones `file` and overwrites every completely unselected page's entire byte range
/// (both header and body) with `0xFF`, returning `(poisoned_file, skipped_page_count)`.
pub(super) fn poison_skipped_pages(
    file: &[u8],
    offset_index: &OffsetIndex,
    rg_rows: u64,
    mask: &[u8],
) -> (Vec<u8>, u32) {
    let mut poisoned = file.to_vec();
    let mut skipped_pages = 0_u32;
    for page_idx in 0..offset_index.page_count() {
        let range = offset_index.page_row_range(page_idx, rg_rows).unwrap();
        let all_zero = (range.start as usize..range.end as usize).all(|r| !bit_at(mask, r));
        if all_zero {
            let loc = offset_index.locations()[page_idx as usize];
            let start = usize::try_from(loc.offset()).unwrap();
            let end = start + loc.compressed_size() as usize;
            poisoned[start..end].fill(0xFF);
            skipped_pages += 1;
        }
    }
    (poisoned, skipped_pages)
}

/// Encodes a synthetic Thrift Compact `OffsetIndex` from `(offset, compressed_size, first_row_index)`
/// tuples for untrusted-index error tests.
pub(super) fn encode_synthetic_offset_index(pages: &[(u64, u32, u64)]) -> Vec<u8> {
    fn write_uvarint(buf: &mut Vec<u8>, mut value: u64) {
        while value >= 0x80 {
            buf.push((value as u8 & 0x7F) | 0x80);
            value >>= 7;
        }
        buf.push(value as u8);
    }
    fn write_zigzag_i64(buf: &mut Vec<u8>, value: i64) {
        let encoded = ((value << 1) ^ (value >> 63)).cast_unsigned();
        write_uvarint(buf, encoded);
    }
    fn write_zigzag_i32(buf: &mut Vec<u8>, value: i32) {
        let encoded = ((value << 1) ^ (value >> 31)).cast_unsigned();
        write_uvarint(buf, u64::from(encoded));
    }

    let mut buf = Vec::new();
    // Field 1: list<PageLocation> (delta=1, type=LIST=0x09 -> 0x19)
    buf.push((1 << 4) | 0x09);
    // Element type = STRUCT (0x0C)
    if pages.len() < 15 {
        buf.push(((pages.len() as u8) << 4) | 0x0C);
    } else {
        buf.push(0xF0 | 0x0C);
        write_uvarint(&mut buf, pages.len() as u64);
    }
    for &(offset, compressed_size, first_row_index) in pages {
        // Field 1: i64 offset (delta=1, type=I64=0x06 -> 0x16)
        buf.push((1 << 4) | 0x06);
        write_zigzag_i64(&mut buf, offset.cast_signed());
        // Field 2: i32 compressed_page_size (delta=1, type=I32=0x05 -> 0x15)
        buf.push((1 << 4) | 0x05);
        write_zigzag_i32(&mut buf, compressed_size.cast_signed());
        // Field 3: i64 first_row_index (delta=1, type=I64=0x06 -> 0x16)
        buf.push((1 << 4) | 0x06);
        write_zigzag_i64(&mut buf, first_row_index.cast_signed());
        // End of PageLocation struct
        buf.push(0);
    }
    // End of OffsetIndex struct
    buf.push(0);
    buf
}
