//! Reading column chunks.

use std::sync::Arc;

use arrow_array::{Array, Int32Array};
use arrow_buffer::{MutableBuffer, ScalarBuffer};
use bytes::Bytes;
use parkay::Limits;
use parkay::column::{
    Chunk, ChunkBytes, ChunkError, ColumnOutput, ColumnReader, ReadError, Stopped, Unsupported,
};
use parkay::metadata::{
    ChunkFacts, ChunkSlot, Columns, Metadata, Opened, PhysicalType, Request, Schema, open,
};
use parquet::basic::{Compression, Encoding};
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

/// Properties for a file of small PLAIN pages with nothing compressed.
fn plain_properties() -> WriterPropertiesBuilder {
    WriterProperties::builder()
        .set_dictionary_enabled(false)
        // Without this the version 2 writer delta-encodes integers.
        .set_encoding(Encoding::PLAIN)
        .set_compression(Compression::UNCOMPRESSED)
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

/// What arrow-rs reads from the one column of row group `row_group`, as the bytes of
/// its values back to back.
fn arrow_values<T: DataType>(file: &[u8], row_group: usize) -> Vec<u8>
where
    T::T: AsBytes,
{
    let reader = SerializedFileReader::new(Bytes::copy_from_slice(file)).unwrap();
    let column = reader
        .get_row_group(row_group)
        .unwrap()
        .get_column_reader(0)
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

fn int32_values(count: usize, seed: u64) -> Vec<i32> {
    sequence(count, seed)
        .map(|value| low_half(value).cast_signed())
        .collect()
}

// ---------------------------------------------------------------------------
// Reading them with Parkay
// ---------------------------------------------------------------------------

struct Opened1 {
    metadata: Metadata,
    schema: Schema,
}

fn open_file(file: &[u8]) -> Opened1 {
    let Opened::File { metadata, schema } =
        open(file, file.len() as u64, &Limits::new(), None).unwrap()
    else {
        panic!("the whole file was given");
    };
    Opened1 {
        metadata,
        schema: schema.unwrap(),
    }
}

/// The one column's chunk in row group `row_group`.
fn chunk_of(file: &Opened1, row_group: u32) -> Result<Chunk, ChunkError> {
    let mut facts = ChunkFacts::new();
    let request = Request::new(Columns::All, 0..file.metadata.row_group_count()).with_location();
    file.metadata.extract(&request, &mut facts).unwrap();
    let slot = ChunkSlot {
        row_group,
        column: 0,
    };
    Chunk::new(
        file.schema.column(0).unwrap(),
        facts.location(slot).unwrap(),
    )
}

/// Reads a whole chunk in batches of `batch_row_count` rows, with the whole file
/// passed as the chunk's bytes.
fn read_chunk(file: &[u8], chunk: &Chunk, batch_row_count: u32) -> Result<Vec<u8>, ReadError> {
    let value_size = chunk.value_size() as usize;
    let mut reader = ColumnReader::new();
    reader.begin(chunk, &Limits::new());
    let mut values = Vec::new();
    let mut batch = vec![0_u8; batch_row_count as usize * value_size];
    loop {
        let mut output = ColumnOutput::new(&mut batch);
        let progress = reader.read(ChunkBytes::new(file, 0), &mut output, batch_row_count)?;
        assert_eq!(output.row_count(), progress.row_count());
        values.extend_from_slice(&batch[..progress.row_count() as usize * value_size]);
        match progress.stopped() {
            Stopped::Done => {}
            Stopped::ChunkEnd => return Ok(values),
            Stopped::MissingBytes { .. } => panic!("the whole file was given"),
        }
    }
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
        for batch_row_count in [1, 7, 300, 1000, 100_000] {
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
    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        let properties = || plain_properties().set_writer_version(version);
        let int32 = [
            int32_values(2500, 1),
            int32_values(1, 2),
            vec![],
            int32_values(301, 3),
        ];
        assert_round_trip::<Int32Type>("required int32 a", &int32, properties());
        let int64 = [sequence(2500, 4).map(u64::cast_signed).collect::<Vec<_>>()];
        assert_round_trip::<Int64Type>("required int64 a", &int64, properties());
        let float = [sequence(999, 5)
            .map(|value| f32::from_bits(low_half(value)))
            .collect::<Vec<_>>()];
        assert_round_trip::<FloatType>("required float a", &float, properties());
        let double = [sequence(999, 6).map(f64::from_bits).collect::<Vec<_>>()];
        assert_round_trip::<DoubleType>("required double a", &double, properties());
    }
}

#[test]
fn output_is_an_arrow_array_without_a_copy() {
    let values = int32_values(1000, 7);
    let written = std::slice::from_ref(&values);
    let file = write_file::<Int32Type>("required int32 a", written, plain_properties());
    let chunk = chunk_of(&open_file(&file), 0).unwrap();
    // What an Arrow adapter does: Arrow allocates the buffer, Parkay fills it as bytes,
    // and the same allocation becomes the array.
    let mut buffer = MutableBuffer::from_len_zeroed(values.len() * size_of::<i32>());
    let allocation = buffer.as_ptr();
    let mut reader = ColumnReader::new();
    reader.begin(&chunk, &Limits::new());
    let mut output = ColumnOutput::new(buffer.as_slice_mut());
    let progress = reader
        .read(ChunkBytes::new(&file, 0), &mut output, 1000)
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

#[test]
fn one_batch_is_filled_from_several_chunks() {
    let row_groups = [
        int32_values(450, 8),
        int32_values(50, 9),
        int32_values(700, 10),
    ];
    let file = write_file::<Int32Type>("required int32 a", &row_groups, plain_properties());
    let opened = open_file(&file);
    let mut batch = vec![0_u8; 1200 * 4];
    let mut output = ColumnOutput::new(&mut batch);
    let mut reader = ColumnReader::new();
    for row_group in 0..3 {
        reader.begin(&chunk_of(&opened, row_group).unwrap(), &Limits::new());
        // Ask for every row the batch still has room for.
        let room = 1200 - output.row_count();
        let progress = reader
            .read(ChunkBytes::new(&file, 0), &mut output, room)
            .unwrap();
        let expected = if output.row_count() == 1200 {
            Stopped::Done
        } else {
            Stopped::ChunkEnd
        };
        assert_eq!(progress.stopped(), expected);
    }
    assert_eq!(output.row_count(), 1200);
    let expected: Vec<u8> = row_groups
        .iter()
        .flatten()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    assert_eq!(batch, expected);
}

#[test]
fn a_chunk_is_read_from_the_bytes_each_call_asks_for() {
    let values = int32_values(2000, 11);
    let written = std::slice::from_ref(&values);
    let file = write_file::<Int32Type>("required int32 a", written, plain_properties());
    let chunk = chunk_of(&open_file(&file), 0).unwrap();
    let range = chunk.byte_range();
    let mut reader = ColumnReader::new();
    reader.begin(&chunk, &Limits::new());
    let mut batch = vec![0_u8; 2000 * 4];
    let mut output = ColumnOutput::new(&mut batch);
    // Start with nothing, and fetch exactly what each call says it is missing.
    let mut window = range.start..range.start;
    let mut fetch_count = 0;
    loop {
        let held =
            &file[usize::try_from(window.start).unwrap()..usize::try_from(window.end).unwrap()];
        let room = 2000 - output.row_count();
        let progress = reader
            .read(ChunkBytes::new(held, window.start), &mut output, room)
            .unwrap();
        match progress.stopped() {
            Stopped::Done | Stopped::ChunkEnd => break,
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
    assert!(fetch_count > 7, "seven pages, each asked for at least once");
    assert_eq!(output.row_count(), 2000);
    let expected: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    assert_eq!(batch, expected);
}

#[test]
fn skipped_rows_are_left_out() {
    let values = int32_values(2000, 12);
    let written = std::slice::from_ref(&values);
    let file = write_file::<Int32Type>("required int32 a", written, plain_properties());
    let chunk = chunk_of(&open_file(&file), 0).unwrap();
    let bytes = ChunkBytes::new(&file, 0);
    for (skip_first, read, skip_second) in
        [(0, 10, 5), (299, 2, 600), (300, 300, 300), (1999, 1, 0)]
    {
        let mut reader = ColumnReader::new();
        reader.begin(&chunk, &Limits::new());
        let mut batch = vec![0_u8; 2000 * 4];
        let mut output = ColumnOutput::new(&mut batch);
        assert_eq!(
            reader.skip(bytes, skip_first).unwrap().row_count(),
            skip_first
        );
        assert_eq!(
            reader.read(bytes, &mut output, read).unwrap().row_count(),
            read
        );
        assert_eq!(
            reader.skip(bytes, skip_second).unwrap().row_count(),
            skip_second
        );
        let rest = 2000 - skip_first - read - skip_second;
        let progress = reader.read(bytes, &mut output, 2000 - read).unwrap();
        assert_eq!(
            (progress.row_count(), progress.stopped()),
            (rest, Stopped::ChunkEnd)
        );
        let kept = values[skip_first as usize..][..read as usize]
            .iter()
            .chain(&values[(skip_first + read + skip_second) as usize..]);
        let expected: Vec<u8> = kept.flat_map(|value| value.to_le_bytes()).collect();
        assert_eq!(batch[..expected.len()], expected);
    }
    // Skipping past the end stops at the end.
    let mut reader = ColumnReader::new();
    reader.begin(&chunk, &Limits::new());
    let progress = reader.skip(bytes, 5000).unwrap();
    assert_eq!(
        (progress.row_count(), progress.stopped()),
        (2000, Stopped::ChunkEnd)
    );
}

#[test]
fn an_output_too_small_for_the_rows_asked_for_reads_nothing() {
    let file = write_file::<Int32Type>(
        "required int32 a",
        &[int32_values(100, 13)],
        plain_properties(),
    );
    let chunk = chunk_of(&open_file(&file), 0).unwrap();
    let mut reader = ColumnReader::new();
    reader.begin(&chunk, &Limits::new());
    let mut batch = vec![0_u8; 99 * 4];
    let mut output = ColumnOutput::new(&mut batch);
    assert_eq!(
        reader.read(ChunkBytes::new(&file, 0), &mut output, 100),
        Err(ReadError::OutputTooSmall {
            needed: 400,
            found: 396
        })
    );
    assert_eq!(output.row_count(), 0);
    let progress = reader
        .read(ChunkBytes::new(&file, 0), &mut output, 99)
        .unwrap();
    assert_eq!(
        (progress.row_count(), progress.stopped()),
        (99, Stopped::Done)
    );
}

#[test]
fn a_reader_with_no_chunk_begun_is_at_the_end_of_one() {
    let mut reader = ColumnReader::new();
    let mut batch = [0_u8; 16];
    let mut output = ColumnOutput::new(&mut batch);
    let progress = reader
        .read(ChunkBytes::new(&[], 0), &mut output, 0)
        .unwrap();
    assert_eq!(
        (progress.row_count(), progress.stopped()),
        (0, Stopped::Done)
    );
    assert_eq!(
        reader.skip(ChunkBytes::new(&[], 0), 4).unwrap().stopped(),
        Stopped::ChunkEnd
    );
}

#[test]
fn what_is_not_read_yet_is_reported_as_unsupported() {
    let values = [int32_values(100, 14)];
    let chunk_error = |file: &[u8]| chunk_of(&open_file(file), 0).unwrap_err();
    let optional = write_file::<Int32Type>("optional int32 a", &[vec![]], plain_properties());
    assert_eq!(
        chunk_error(&optional),
        ChunkError::Unsupported(Unsupported::Nullable)
    );
    let repeated = write_file::<Int32Type>("repeated int32 a", &[vec![]], plain_properties());
    assert_eq!(
        chunk_error(&repeated),
        ChunkError::Unsupported(Unsupported::Nested)
    );
    let boolean = "required boolean a";
    let booleans =
        write_file::<parquet::data_type::BoolType>(boolean, &[vec![true]], plain_properties());
    assert_eq!(
        chunk_error(&booleans),
        ChunkError::Unsupported(Unsupported::PhysicalType(PhysicalType::Boolean))
    );
    // A dictionary is found only when its page is reached.
    let dictionary = plain_properties().set_dictionary_enabled(true);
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

proptest! {
    /// A chunk with some of its bytes changed is read to the same values, read to other
    /// values, or reported as an error. It never panics and never reads more rows than
    /// the chunk has.
    #[test]
    fn a_damaged_chunk_never_panics(
        changes in prop::collection::vec((any::<prop::sample::Index>(), any::<u8>()), 1..6),
        batch_row_count in 1_u32..700,
    ) {
        let mut file = write_file::<Int32Type>(
            "required int32 a",
            &[int32_values(1000, 15)],
            plain_properties(),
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
