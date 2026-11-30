//! `BOOLEAN` column chunk tests: PLAIN values read into an Arrow bitmap (one bit per row,
//! least significant bit first), required and nullable, in version 1 and 2 pages whose
//! row counts are not multiples of 8, appended at any bit offset, skipped in pieces, read
//! from short input, and handed to Arrow without a copy, and the encodings turned away.

use arrow_array::{Array, BooleanArray};
use arrow_buffer::{BooleanBuffer, NullBuffer};
use parkay::Limits;
use parkay::column::{
    Chunk, ChunkBytes, Codecs, ColumnOutput, ColumnReader, ReadError, ReadOptions, Stopped,
    Unsupported, ValuesLayout,
};
use parkay::metadata::PhysicalType;
use parquet::basic::{Compression, Encoding};
use parquet::data_type::BoolType;
use parquet::file::properties::{WriterProperties, WriterPropertiesBuilder, WriterVersion};

use super::matrix::{
    assert_rows_read_from_requested_bytes, assert_skips_leave_rows_out, read_into_arrow_buffers,
};
use super::support::{
    BYTE_ARRAY_VALUES_CAPACITY, WriteRows, arrow_rows_at, bit_at, boolean_output, chunk_of, codecs,
    configs, open_file, read_rows, sequence, with_nulls, with_run_nulls, write_file, written_chunk,
};

/// Rows per page: 9 write batches of 37, a count that is not a multiple of 8, so most
/// pages start and end inside a byte of a batch.
const PAGE_ROW_COUNT: usize = 333;

/// Batch sizes that start most reads at a bit that is not the first of a byte, and that
/// fall inside a page, end exactly at a word, or cross several pages.
const BATCH_ROW_COUNTS: [u32; 7] = [1, 7, 9, 63, 64, 65, 1000];

/// Properties for PLAIN boolean pages of [`PAGE_ROW_COUNT`] rows.
fn properties(compression: Compression, version: WriterVersion) -> WriterPropertiesBuilder {
    WriterProperties::builder()
        .set_writer_version(version)
        .set_dictionary_enabled(false)
        // Without this the version 2 writer encodes booleans as `RLE`.
        .set_encoding(Encoding::PLAIN)
        .set_compression(compression)
        .set_write_batch_size(37)
        .set_data_page_row_count_limit(300)
}

/// `count` values: all true, all false, alternating, or random (by `pattern`).
fn values(pattern: usize, count: usize, seed: u64) -> Vec<bool> {
    match pattern {
        0 => vec![true; count],
        1 => vec![false; count],
        2 => (0..count).map(|row| row % 2 == 0).collect(),
        _ => sequence(count, seed).map(|word| word & 1 == 1).collect(),
    }
}

/// Every value pattern of [`values`].
const PATTERNS: [usize; 4] = [0, 1, 2, 3];

/// The rows of nullable `rows`, or of required `rows` all valid.
fn expected_rows(rows: &[bool]) -> Vec<Option<bool>> {
    rows.iter().copied().map(Some).collect()
}

/// `rows` as the shared readers return them: each bit as the byte `0` or `1`.
fn bit_rows(rows: &[Option<bool>]) -> Vec<Option<Vec<u8>>> {
    rows.iter().map(|row| row.map(boolean_output)).collect()
}

/// The rows `0..row_count` of a bitmap of values, with their validity when there is one.
fn unpack_bitmap_rows(
    values: &[u8],
    validity: Option<&[u8]>,
    row_count: usize,
) -> Vec<Option<bool>> {
    (0..row_count)
        .map(|row| {
            let is_valid = validity.is_none_or(|validity| bit_at(validity, row));
            is_valid.then(|| bit_at(values, row))
        })
        .collect()
}

/// Writes `row_groups` and checks that every chunk reads, in batches of each of
/// [`BATCH_ROW_COUNTS`] and in one batch of all of it, what was written and what arrow-rs
/// reads.
fn assert_round_trip<R: WriteRows>(
    declaration: &str,
    row_groups: &[R],
    expected: &[Vec<Option<bool>>],
    properties: WriterPropertiesBuilder,
) {
    let file = write_file(declaration, row_groups, properties);
    let opened = open_file(&file);
    for (index, want) in expected.iter().enumerate() {
        let chunk = chunk_of(&opened, u32::try_from(index).unwrap()).unwrap();
        assert_eq!(chunk.physical_type(), PhysicalType::Boolean);
        assert_eq!(chunk.values_layout(), ValuesLayout::Bitmap);
        assert_eq!(chunk.value_count(), want.len() as u64);
        let nullable = chunk.definition_level_max() > 0;
        let want = bit_rows(want);
        let arrow =
            arrow_rows_at::<BoolType>(&file, (index, 0), nullable, |&value| boolean_output(value));
        assert_eq!(arrow, want);
        let want_nulls = want.iter().filter(|row| row.is_none()).count();
        for batch in BATCH_ROW_COUNTS.into_iter().chain([100_000]) {
            let (got, nulls) = read_rows(
                &file,
                &chunk,
                batch,
                BYTE_ARRAY_VALUES_CAPACITY,
                ReadOptions::new(),
            )
            .unwrap();
            assert_eq!(nulls as usize, want_nulls, "{declaration}: batch {batch}");
            assert_eq!(got, want, "{declaration}: row group {index}, batch {batch}");
        }
    }
}

#[test]
fn boolean_columns_round_trip() {
    for (compression, version) in configs() {
        let properties = || properties(compression, version);
        for pattern in PATTERNS {
            let required = [
                values(pattern, 1001, 1),
                values(pattern, 1, 2),
                values(pattern, PAGE_ROW_COUNT * 3, 3),
                vec![],
            ];
            let expected: Vec<_> = required.iter().map(|rows| expected_rows(rows)).collect();
            assert_round_trip("required boolean a", &required, &expected, properties());
            // No nulls, all nulls, half random nulls, runs of nulls and values long
            // enough for repeated runs of levels, mostly nulls, and few nulls.
            let nullable = [
                with_nulls(values(pattern, 700, 4), 0, 5),
                vec![None; 650],
                with_nulls(values(pattern, 1001, 6), 50, 7),
                with_run_nulls(values(pattern, 1003, 8), 9),
                with_nulls(values(pattern, 900, 10), 90, 11),
                with_nulls(values(pattern, 1500, 12), 2, 13),
            ];
            assert_round_trip("optional boolean a", &nullable, &nullable, properties());
        }
    }
}

#[test]
fn boolean_columns_read_with_every_codec() {
    for compression in codecs() {
        for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
            let required = [values(3, 2000, 21)];
            let expected = [expected_rows(&required[0])];
            let properties = || properties(compression, version);
            assert_round_trip("required boolean a", &required, &expected, properties());
            let nullable = [with_nulls(values(3, 2000, 22), 30, 23)];
            assert_round_trip("optional boolean a", &nullable, &nullable, properties());
        }
    }
}

/// A required chunk of `rows` and a nullable chunk of `rows` with nulls, as written,
/// with the rows each holds.
fn required_and_nullable_chunks(
    rows: &[bool],
    properties: impl Fn() -> WriterPropertiesBuilder,
) -> [(Vec<u8>, Chunk, Vec<Option<bool>>); 2] {
    let required = rows.to_vec();
    let nullable = with_run_nulls(rows.to_vec(), 31);
    let (required_file, required_chunk) =
        written_chunk("required boolean a", &required, properties());
    let (nullable_file, nullable_chunk) =
        written_chunk("optional boolean a", &nullable, properties());
    [
        (required_file, required_chunk, expected_rows(&required)),
        (nullable_file, nullable_chunk, nullable),
    ]
}

/// The caller's buffers for one batch of `row_count` booleans, dirty so a test sees
/// every bit the reader writes and every one it must keep.
struct BitmapBuffers {
    values: Vec<u8>,
    validity: Vec<u8>,
}

impl BitmapBuffers {
    /// Room for `row_count` rows, and one byte more that no read may touch.
    fn new(row_count: usize) -> Self {
        let size = row_count.div_ceil(8) + 1;
        Self {
            values: vec![0xA5; size],
            validity: vec![0x5A; size],
        }
    }

    fn output(&mut self, nullable: bool) -> ColumnOutput<'_> {
        let output = ColumnOutput::new(&mut self.values);
        if nullable {
            output.with_validity(&mut self.validity)
        } else {
            output
        }
    }

    /// The first `row_count` rows.
    fn rows(&self, nullable: bool, row_count: usize) -> Vec<Option<bool>> {
        let validity = nullable.then_some(self.validity.as_slice());
        unpack_bitmap_rows(&self.values, validity, row_count)
    }

    /// Checks that the byte past the rows was not touched.
    fn assert_end_untouched(&self) {
        assert_eq!(self.values.last(), Some(&0xA5));
        assert_eq!(self.validity.last(), Some(&0x5A));
    }
}

#[test]
fn batches_appended_at_any_bit_offset_keep_the_rows_before_them() {
    for (compression, version) in configs() {
        let rows = values(3, 3000, 41);
        for (file, chunk, expected) in
            required_and_nullable_chunks(&rows, || properties(compression, version))
        {
            let nullable = chunk.definition_level_max() > 0;
            let mut reader = ColumnReader::new();
            let mut codecs = Codecs::new();
            reader.begin(&chunk, &Limits::new(), ReadOptions::new());
            let mut buffers = BitmapBuffers::new(rows.len());
            let mut output = buffers.output(nullable);
            let total_rows = u32::try_from(rows.len()).unwrap();
            for batch in BATCH_ROW_COUNTS.iter().cycle() {
                let room = (total_rows - output.row_count()).min(*batch);
                reader
                    .read(ChunkBytes::new(&file, 0), &mut codecs, &mut output, room)
                    .unwrap();
                let row_count = u64::from(output.row_count());
                assert_eq!(output.values_size(), row_count.div_ceil(8));
                if output.row_count() == total_rows {
                    break;
                }
            }
            assert_eq!(output.row_count() as usize, rows.len());
            assert_eq!(
                buffers.rows(nullable, rows.len()),
                expected,
                "{compression:?} {version:?} nullable {nullable}"
            );
            buffers.assert_end_untouched();
        }
    }
}

#[test]
fn one_batch_is_filled_from_several_chunks() {
    // Chunks whose row counts leave the next chunk starting inside a byte.
    let required = [values(3, 1001, 51), values(0, 13, 52), values(2, 500, 53)];
    let nullable = [
        with_nulls(values(3, 1001, 54), 40, 55),
        vec![None; 13],
        with_nulls(values(1, 500, 56), 10, 57),
    ];
    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        let properties = || properties(Compression::SNAPPY, version);
        let files = [
            (
                write_file("required boolean a", &required, properties()),
                required
                    .iter()
                    .flat_map(|rows| expected_rows(rows))
                    .collect(),
            ),
            (
                write_file("optional boolean a", &nullable, properties()),
                nullable.concat(),
            ),
        ];
        for (file, expected) in files {
            let opened = open_file(&file);
            let mut reader = ColumnReader::new();
            let mut codecs = Codecs::new();
            let mut buffers = BitmapBuffers::new(expected.len());
            let is_nullable = chunk_of(&opened, 0).unwrap().definition_level_max() > 0;
            let mut output = buffers.output(is_nullable);
            let total_rows = u32::try_from(expected.len()).unwrap();
            for row_group in 0..3 {
                let chunk = chunk_of(&opened, row_group).unwrap();
                reader.begin(&chunk, &Limits::new(), ReadOptions::new());
                // Bounded: every call reads at least one row or ends the chunk.
                loop {
                    let room = (total_rows - output.row_count()).min(77);
                    let progress = reader
                        .read(ChunkBytes::new(&file, 0), &mut codecs, &mut output, room)
                        .unwrap();
                    if progress.stopped() == Stopped::ChunkEnd || room == 0 {
                        break;
                    }
                }
            }
            let nulls = expected.iter().filter(|row| row.is_none()).count();
            assert_eq!(output.null_count() as usize, nulls);
            assert_eq!(output.values_size(), expected.len().div_ceil(8) as u64);
            assert_eq!(buffers.rows(is_nullable, expected.len()), expected);
            buffers.assert_end_untouched();
        }
    }
}

#[test]
fn skipped_rows_are_left_out() {
    let rows = values(3, 2000, 61);
    for (compression, version) in configs().into_iter().take(2) {
        for (file, chunk, expected) in
            required_and_nullable_chunks(&rows, || properties(compression, version))
        {
            // Skips that leave the page's values cursor inside a byte, end exactly at a
            // page, and cross pages, each followed by a read and a second skip.
            let skips = [
                (0, 10, 5),
                (3, 1, 3),
                (5, 13, 333),
                (299, 2, 600),
                (330, 5, 5),
                (333, 7, 1),
                (1999, 1, 0),
            ];
            assert_skips_leave_rows_out(&file, &chunk, &bit_rows(&expected), &skips);
        }
    }
}

#[test]
fn a_boolean_chunk_is_read_from_the_bytes_each_call_asks_for() {
    let rows = values(3, 20_003, 71);
    for (compression, version) in configs().into_iter().take(2) {
        for (file, chunk, expected) in
            required_and_nullable_chunks(&rows, || properties(compression, version))
        {
            // Sixty pages of 42 bytes of values each, fetched as each call asks.
            let label = format!("{compression:?} {version:?}");
            assert_rows_read_from_requested_bytes(&file, &chunk, 501, &bit_rows(&expected), &label);
        }
    }
}

/// What an Arrow adapter does: Arrow allocates the buffers, Parkay fills them, and the
/// same allocations become a `BooleanArray`.
#[test]
fn output_is_an_arrow_boolean_array_without_a_copy() {
    let rows = with_nulls(values(3, 1003, 81), 25, 82);
    let (file, chunk) = written_chunk(
        "optional boolean a",
        &rows,
        properties(Compression::LZ4_RAW, WriterVersion::PARQUET_2_0),
    );
    let buffers = read_into_arrow_buffers(&file, &chunk, rows.len());
    let values_pointer = buffers.values.as_ptr();
    let validity_pointer = buffers.validity.as_ptr();
    let nulls = NullBuffer::new(BooleanBuffer::new(buffers.validity.into(), 0, rows.len()));
    let array = BooleanArray::new(
        BooleanBuffer::new(buffers.values.into(), 0, rows.len()),
        Some(nulls),
    );
    assert_eq!(array.values().inner().as_ptr(), values_pointer);
    assert_eq!(
        array.nulls().unwrap().inner().inner().as_ptr(),
        validity_pointer
    );
    assert_eq!(array.null_count(), buffers.null_count as usize);
    assert_eq!(array, BooleanArray::from(rows));
}

#[test]
fn boolean_output_too_small_reads_nothing() {
    let rows = with_nulls(values(3, 100, 91), 20, 92);
    let (file, chunk) = written_chunk(
        "optional boolean a",
        &rows,
        properties(Compression::UNCOMPRESSED, WriterVersion::PARQUET_1_0),
    );
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), ReadOptions::new());
    let bytes = ChunkBytes::new(&file, 0);
    {
        let mut values = [0xAB_u8; 2];
        let mut validity = [0xAB_u8; 3];
        let mut output = ColumnOutput::new(&mut values).with_validity(&mut validity);
        // Five rows fit in the first byte. Twelve more need a third byte of values.
        let first = reader.read(bytes, &mut codecs, &mut output, 5).unwrap();
        assert_eq!(first.row_count(), 5);
        assert_eq!(
            reader.read(bytes, &mut codecs, &mut output, 12),
            Err(ReadError::OutputTooSmall {
                needed: 3,
                found: 2
            })
        );
        assert_eq!((output.row_count(), output.values_size()), (5, 1));
    }
    {
        // Seventeen rows fit three bytes of values, but not two of validity.
        let mut values = [0xAB_u8; 3];
        let mut validity = [0xAB_u8; 2];
        let mut output = ColumnOutput::new(&mut values).with_validity(&mut validity);
        assert_eq!(
            reader.read(bytes, &mut codecs, &mut output, 17),
            Err(ReadError::ValidityTooSmall {
                needed: 3,
                found: 2
            })
        );
        assert_eq!(output.row_count(), 0);
        assert_eq!(values, [0xAB; 3]);
    }
    // Nothing was read: the rows after the first five are still there.
    let mut values = [0_u8; 13];
    let mut validity = [0_u8; 13];
    let mut output = ColumnOutput::new(&mut values).with_validity(&mut validity);
    let rest = reader.read(bytes, &mut codecs, &mut output, 100).unwrap();
    assert_eq!((rest.row_count(), rest.stopped()), (95, Stopped::ChunkEnd));
    assert_eq!(unpack_bitmap_rows(&values, Some(&validity), 95), rows[5..]);
}

#[test]
fn rle_booleans_are_not_read_yet() {
    let rows = values(3, 500, 101);
    // The version 2 writer encodes booleans as `RLE` unless told otherwise; the version 1
    // writer does when asked to.
    let rle_v2 = WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_dictionary_enabled(false);
    let rle_v1 = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_encoding(Encoding::RLE);
    for properties in [rle_v2, rle_v1] {
        let (file, chunk) = written_chunk("required boolean a", &rows, properties);
        let unsupported = ReadError::Unsupported {
            offset: chunk.byte_range().start,
            feature: Unsupported::Encoding(parkay::metadata::Encoding::Rle),
        };
        let read = read_rows(
            &file,
            &chunk,
            64,
            BYTE_ARRAY_VALUES_CAPACITY,
            ReadOptions::new(),
        );
        assert_eq!(read, Err(unsupported));
        let mut reader = ColumnReader::new();
        reader.begin(&chunk, &Limits::new(), ReadOptions::new());
        assert_eq!(reader.skip(ChunkBytes::new(&file, 0), 10), Err(unsupported));
    }
}

#[test]
fn a_boolean_chunk_is_never_read_as_dictionary_codes() {
    // arrow-rs writes booleans PLAIN even with dictionaries enabled.
    let rows = values(3, 700, 111);
    let dictionary = WriterProperties::builder()
        .set_dictionary_enabled(true)
        .set_data_page_row_count_limit(300);
    let (file, chunk) = written_chunk("required boolean a", &rows, dictionary);
    assert!(!chunk.is_dictionary_encoded());
    let mut reader = ColumnReader::new();
    reader.begin(
        &chunk,
        &Limits::new(),
        ReadOptions::new().with_dictionary_codes(true),
    );
    assert!(!reader.is_dictionary_codes());
    let mut values = [0_u8; 88];
    let mut output = ColumnOutput::new(&mut values);
    let mut codecs = Codecs::new();
    assert_eq!(
        reader.read_dictionary(ChunkBytes::new(&file, 0), &mut codecs, &mut output),
        Err(ReadError::DictionaryCodesNotActive)
    );
    let progress = reader
        .read(ChunkBytes::new(&file, 0), &mut codecs, &mut output, 700)
        .unwrap();
    assert_eq!(progress.row_count(), 700);
    assert!((0..700).all(|row| bit_at(&values, row) == rows[row]));
}
