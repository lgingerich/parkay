//! The tests every converted and fixed-width column type shares, written once: matching
//! arrow-rs, dictionaries read and read as codes, dictionaries falling back to PLAIN,
//! skipped rows, reads from the bytes each call asks for, buffers handed to Arrow, and
//! values too small for the rows asked for. A type's file describes its column as a
//! [`ColumnCase`] and keeps only what is specific to it.

use arrow_buffer::MutableBuffer;
use parkay::Limits;
use parkay::column::{
    Chunk, ChunkBytes, Codecs, ColumnOutput, ColumnReader, ReadError, ReadOptions, Stopped,
    ValuesLayout,
};
use parkay::metadata::PhysicalType;
use parquet::basic::{Compression, Encoding};
use parquet::file::properties::{WriterProperties, WriterPropertiesBuilder, WriterVersion};

use super::dictionary::{dict_properties, read_as_dictionary_codes};
use super::support::{
    BYTE_ARRAY_VALUES_CAPACITY, OutputBuffers, ParquetScalar, WriteRows, arrow_rows_at, configs,
    drawn_from, properties, read_rows, read_rows_incrementally, with_nulls, with_run_nulls,
    written_chunk,
};

/// Batch sizes for chunks of 320-row pages: a row at a time, smaller than a page, exactly
/// a page, several pages and part of another, and more than the chunk.
pub(super) const BATCH_ROW_COUNTS: [u32; 5] = [1, 7, 320, 1000, 100_000];

/// Skips, reads, and skips again through a chunk of 2,000 rows: from the start, across
/// pages, inside a page, and to the last row.
pub(super) const SKIPS: [(u32, u32, u32); 4] =
    [(0, 10, 5), (299, 2, 600), (330, 5, 5), (1999, 1, 0)];

/// One column type as the shared tests see it: how it is declared, the values written,
/// and the bytes a read writes for each.
pub(super) struct ColumnCase<T> {
    /// The physical type of every chunk of the column.
    pub(super) physical_type: PhysicalType,
    /// How every chunk of the column lays out its rows.
    pub(super) values_layout: ValuesLayout,
    /// The column's declaration with a repetition, `required` or `optional`.
    pub(super) declaration: Box<dyn Fn(&str) -> String>,
    /// `count` repeatable values from a seed, none repeated.
    pub(super) values: Box<dyn Fn(usize, u64) -> Vec<T>>,
    /// The bytes a read writes for a value, which are what arrow-rs reads it as.
    pub(super) output: Box<dyn Fn(&T) -> Vec<u8>>,
}

impl<T: ParquetScalar> ColumnCase<T> {
    /// Writes `rows` as the one row group of the column with `repetition`, and returns the
    /// file with its chunk, checking the chunk's physical type and layout.
    pub(super) fn written_chunk<R: WriteRows>(
        &self,
        repetition: &str,
        rows: &R,
        properties: WriterPropertiesBuilder,
    ) -> (Vec<u8>, Chunk) {
        let (file, chunk) = written_chunk(&(self.declaration)(repetition), rows, properties);
        assert_eq!(chunk.physical_type(), self.physical_type);
        assert_eq!(chunk.values_layout(), self.values_layout);
        (file, chunk)
    }

    /// `count` values drawn from `distinct` of [`Self::values`].
    pub(super) fn dictionary_values(&self, count: usize, distinct: usize, seed: u64) -> Vec<T> {
        drawn_from(&(self.values)(distinct, seed), count, seed)
    }

    /// The rows a read writes for nullable `rows`.
    pub(super) fn output_rows(&self, rows: &[Option<T>]) -> Vec<Option<Vec<u8>>> {
        rows.iter()
            .map(|row| row.as_ref().map(|value| (self.output)(value)))
            .collect()
    }

    /// The rows a read writes for required `rows`.
    pub(super) fn required_output_rows(&self, rows: &[T]) -> Vec<Option<Vec<u8>>> {
        rows.iter()
            .map(|value| Some((self.output)(value)))
            .collect()
    }

    /// Checks that the one chunk of `file` reads, in batches of each of
    /// `batch_row_counts`, what arrow-rs reads, and returns that: one entry per row.
    pub(super) fn assert_rows_match_arrow(
        &self,
        file: &[u8],
        chunk: &Chunk,
        batch_row_counts: &[u32],
    ) -> Vec<Option<Vec<u8>>> {
        let nullable = chunk.definition_level_max() > 0;
        let expected =
            arrow_rows_at::<T::Data>(file, (0, 0), nullable, |value| (self.output)(value));
        for &batch in batch_row_counts {
            let (rows, _) = read_rows(
                file,
                chunk,
                batch,
                BYTE_ARRAY_VALUES_CAPACITY,
                ReadOptions::new(),
            )
            .unwrap();
            assert_eq!(rows, expected, "batch {batch}");
        }
        expected
    }

    /// Checks that a required chunk, and nullable chunks of every density, written with
    /// `properties`, read what was written and what arrow-rs reads in batches of each of
    /// `batch_row_counts`. Returns the required chunk's rows.
    pub(super) fn assert_matches_arrow_rs(
        &self,
        properties: impl Fn() -> WriterPropertiesBuilder,
        batch_row_counts: &[u32],
    ) -> Vec<Option<Vec<u8>>> {
        let required = (self.values)(1001, 1);
        let (file, chunk) = self.written_chunk("required", &required, properties());
        let required_rows = self.assert_rows_match_arrow(&file, &chunk, batch_row_counts);
        assert_eq!(required_rows, self.required_output_rows(&required));
        // No nulls (the copy and decompress-into-output paths), all nulls, half random
        // nulls, runs of nulls, and mostly nulls.
        let nullable = [
            with_nulls((self.values)(700, 3), 0, 4),
            vec![None; 650],
            with_nulls((self.values)(1001, 5), 50, 6),
            with_run_nulls((self.values)(1003, 7), 8),
            with_nulls((self.values)(900, 9), 90, 10),
        ];
        for rows in nullable {
            let (nullable_file, nullable_chunk) =
                self.written_chunk("optional", &rows, properties());
            let read =
                self.assert_rows_match_arrow(&nullable_file, &nullable_chunk, batch_row_counts);
            assert_eq!(read, self.output_rows(&rows));
        }
        required_rows
    }

    /// Checks that dictionary-encoded chunks written with `compression` and `version` read
    /// what arrow-rs reads, both materialized and as codes with the dictionary handed out
    /// as the rows are (converted, if the column is): a required chunk of 37 entries, with
    /// 1-byte codes, and nullable chunks of more than 256 entries, with 2-byte codes, at
    /// two null densities that leave about 500 and 280 of the 1,000 written.
    pub(super) fn assert_dictionary_read_and_read_as_codes(
        &self,
        compression: Compression,
        version: WriterVersion,
    ) {
        let properties = || dict_properties(compression, version);
        {
            let required = self.dictionary_values(900, 37, 21);
            let (file, chunk) = self.written_chunk("required", &required, properties());
            assert!(chunk.is_dictionary_encoded());
            let expected = self.assert_rows_match_arrow(&file, &chunk, &[1, 13, 513, 1000]);
            assert_eq!(expected, self.required_output_rows(&required));
            let (code_rows, code_size, null_count) =
                read_as_dictionary_codes(&file, &chunk, 67, 64, ReadOptions::new()).unwrap();
            assert_eq!((code_size, null_count), (1, 0));
            assert_eq!(code_rows, expected);
        }
        for (null_percent, seed) in [(50, 22), (90, 23)] {
            let rows = with_nulls(self.dictionary_values(3000, 1000, seed), null_percent, 24);
            let (file, chunk) = self.written_chunk("optional", &rows, properties());
            assert!(chunk.is_dictionary_encoded());
            let expected = self.assert_rows_match_arrow(&file, &chunk, &[1, 19, 513, 3000]);
            assert_eq!(expected, self.output_rows(&rows));
            let (code_rows, code_size, _) =
                read_as_dictionary_codes(&file, &chunk, 43, 64, ReadOptions::new()).unwrap();
            assert_eq!(code_size, 2);
            assert_eq!(code_rows, expected);
        }
    }

    /// Checks that required and nullable chunks whose dictionaries outgrow their page and
    /// fall back to PLAIN pages, in version 1 and 2 files, read what was written and what
    /// arrow-rs reads.
    pub(super) fn assert_dictionary_falls_back_to_plain(&self) {
        let required = (self.values)(1200, 41);
        let nullable = with_nulls((self.values)(1200, 42), 40, 43);
        for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
            let fallback = || {
                WriterProperties::builder()
                    .set_writer_version(version)
                    .set_dictionary_enabled(true)
                    .set_dictionary_page_size_limit(256)
                    .set_data_page_row_count_limit(100)
                    // Without this the version 2 writer falls back to `DELTA_BYTE_ARRAY`.
                    .set_encoding(Encoding::PLAIN)
                    .set_compression(Compression::SNAPPY)
            };
            {
                let (file, chunk) = self.written_chunk("required", &required, fallback());
                assert!(!chunk.is_dictionary_encoded());
                let read = self.assert_rows_match_arrow(&file, &chunk, &[7, 137, 1200]);
                assert_eq!(read, self.required_output_rows(&required));
            }
            let (file, chunk) = self.written_chunk("optional", &nullable, fallback());
            assert!(!chunk.is_dictionary_encoded());
            let read = self.assert_rows_match_arrow(&file, &chunk, &[7, 137, 1200]);
            assert_eq!(read, self.output_rows(&nullable));
        }
    }

    /// Checks that rows skipped in nullable chunks of PLAIN and of dictionary-encoded
    /// pages are left out of the rows read around them.
    pub(super) fn assert_skipped_rows_are_left_out(&self) {
        let plain = properties(Compression::SNAPPY).set_writer_version(WriterVersion::PARQUET_2_0);
        let dictionary = dict_properties(Compression::UNCOMPRESSED, WriterVersion::PARQUET_1_0);
        for (rows, properties, is_dictionary_encoded) in [
            (with_nulls((self.values)(2000, 51), 40, 52), plain, false),
            (
                with_nulls(self.dictionary_values(2000, 50, 53), 40, 54),
                dictionary,
                true,
            ),
        ] {
            let (file, chunk) = self.written_chunk("optional", &rows, properties);
            assert_eq!(chunk.is_dictionary_encoded(), is_dictionary_encoded);
            let expected = self.assert_rows_match_arrow(&file, &chunk, &[]);
            assert_eq!(expected, self.output_rows(&rows));
            assert_skips_leave_rows_out(&file, &chunk, &expected, &SKIPS);
        }
    }

    /// Checks that required and nullable chunks, uncompressed in version 1 pages and
    /// compressed in version 2 pages, read what was written from the bytes each call asks
    /// for.
    pub(super) fn assert_read_from_the_bytes_each_call_asks_for(&self) {
        for (compression, version) in configs().into_iter().take(2) {
            let properties = || properties(compression).set_writer_version(version);
            let label = format!("{compression:?} {version:?}");
            {
                let required = (self.values)(2000, 61);
                let (file, chunk) = self.written_chunk("required", &required, properties());
                let expected = self.required_output_rows(&required);
                assert_rows_read_from_requested_bytes(&file, &chunk, 500, &expected, &label);
            }
            let rows = with_nulls((self.values)(2003, 62), 30, 63);
            let (file, chunk) = self.written_chunk("optional", &rows, properties());
            let expected = self.output_rows(&rows);
            assert_rows_read_from_requested_bytes(&file, &chunk, 503, &expected, &label);
        }
    }
}

/// Skips, reads, and skips again through `chunk` for each of `skips`, each into one
/// output over dirty buffers sized by the chunk's layout, and checks the rows read
/// against `expected`, one entry per row of the chunk.
pub(super) fn assert_skips_leave_rows_out(
    file: &[u8],
    chunk: &Chunk,
    expected: &[Option<Vec<u8>>],
    skips: &[(u32, u32, u32)],
) {
    let row_count = u32::try_from(expected.len()).unwrap();
    let bytes = ChunkBytes::new(file, 0);
    let mut codecs = Codecs::new();
    for &(skip_first, read, skip_second) in skips {
        let mut reader = ColumnReader::new();
        reader.begin(chunk, &Limits::new(), ReadOptions::new());
        let mut buffers = OutputBuffers::new(chunk, expected.len(), BYTE_ARRAY_VALUES_CAPACITY);
        let mut output = buffers.output();
        assert_eq!(
            reader.skip(bytes, skip_first).unwrap().row_count(),
            skip_first
        );
        let first = reader.read(bytes, &mut codecs, &mut output, read).unwrap();
        assert_eq!(first.row_count(), read);
        assert_eq!(
            reader.skip(bytes, skip_second).unwrap().row_count(),
            skip_second
        );
        let rest = row_count - skip_first - read - skip_second;
        let last = reader
            .read(bytes, &mut codecs, &mut output, rest + 1)
            .unwrap();
        assert_eq!(
            (last.row_count(), last.stopped()),
            (rest, Stopped::ChunkEnd)
        );
        let values_size = output.values_size();
        let kept = [
            &expected[skip_first as usize..][..read as usize],
            &expected[(skip_first + read + skip_second) as usize..],
        ]
        .concat();
        assert_eq!(
            buffers.rows(kept.len(), values_size),
            kept,
            "skip {skip_first}, read {read}, skip {skip_second}"
        );
    }
}

/// Checks that `chunk` reads `expected`, in batches of `batch_row_count` rows, from the
/// bytes each call asks for starting from none, in more than seven fetches.
pub(super) fn assert_rows_read_from_requested_bytes(
    file: &[u8],
    chunk: &Chunk,
    batch_row_count: u32,
    expected: &[Option<Vec<u8>>],
    label: &str,
) {
    let (rows, null_count, fetch_count) = read_rows_incrementally(
        file,
        chunk,
        batch_row_count,
        BYTE_ARRAY_VALUES_CAPACITY,
        ReadOptions::new(),
    )
    .unwrap();
    assert!(fetch_count > 7, "{label}: {fetch_count}");
    let expected_null_count = expected.iter().filter(|row| row.is_none()).count();
    assert_eq!(null_count as usize, expected_null_count, "{label}");
    assert_eq!(rows, expected, "{label}");
}

/// Buffers Arrow allocated that a read filled, as an Arrow adapter has them.
pub(super) struct ArrowBuffers {
    pub(super) values: MutableBuffer,
    pub(super) validity: MutableBuffer,
    /// The nulls the read reported.
    pub(super) null_count: u32,
}

/// Reads all `row_count` rows of nullable `chunk` in one call into buffers Arrow
/// allocated, sized by the chunk's layout.
pub(super) fn read_into_arrow_buffers(
    file: &[u8],
    chunk: &Chunk,
    row_count: usize,
) -> ArrowBuffers {
    let values_size = match chunk.values_layout() {
        ValuesLayout::Fixed { value_size } => row_count * value_size as usize,
        ValuesLayout::Bitmap => row_count.div_ceil(8),
        other => panic!("a layout these tests do not hand to Arrow: {other:?}"),
    };
    let mut values = MutableBuffer::from_len_zeroed(values_size);
    let mut validity = MutableBuffer::from_len_zeroed(row_count.div_ceil(8));
    let mut reader = ColumnReader::new();
    reader.begin(chunk, &Limits::new(), ReadOptions::new());
    let mut output =
        ColumnOutput::new(values.as_slice_mut()).with_validity(validity.as_slice_mut());
    let progress = reader
        .read(
            ChunkBytes::new(file, 0),
            &mut Codecs::new(),
            &mut output,
            u32::try_from(row_count).unwrap(),
        )
        .unwrap();
    assert_eq!(progress.stopped(), Stopped::Done);
    ArrowBuffers {
        values,
        validity,
        null_count: progress.null_count(),
    }
}

/// Checks that `reader`, begun on `chunk`, turns away a read of `row_count` rows into
/// values one byte short of `values_size_needed`, the bytes those rows take in the
/// output, and writes nothing.
pub(super) fn assert_short_values_read_nothing(
    reader: &mut ColumnReader,
    file: &[u8],
    chunk: &Chunk,
    row_count: u32,
    values_size_needed: u64,
) {
    let mut short_values = vec![0xAB_u8; usize::try_from(values_size_needed - 1).unwrap()];
    let mut validity = vec![0_u8; (row_count as usize).div_ceil(8)];
    let mut output = ColumnOutput::new(&mut short_values);
    if chunk.definition_level_max() > 0 {
        output = output.with_validity(&mut validity);
    }
    assert_eq!(
        reader.read(
            ChunkBytes::new(file, 0),
            &mut Codecs::new(),
            &mut output,
            row_count
        ),
        Err(ReadError::OutputTooSmall {
            needed: values_size_needed,
            found: values_size_needed - 1,
        })
    );
    assert!(short_values.iter().all(|&byte| byte == 0xAB));
}
