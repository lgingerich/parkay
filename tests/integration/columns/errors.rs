//! Error paths, unsupported features, and damaged-chunk property tests.

use parkay::Limits;
use parkay::column::{
    Chunk, ChunkBytes, ChunkError, Codecs, ColumnOutput, ColumnReader, PageError, ReadError,
    ReadOptions, Stopped, Unsupported,
};
use parkay::metadata::{CompressionCodec, PhysicalType};
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterVersion;
use proptest::prelude::*;

use super::support::{
    chunk_of, codecs, int32_run_values, int32_values, le_bytes, open_file, properties, read_chunk,
    read_nullable_chunk, with_nulls, write_file,
};

#[test]
fn an_output_too_small_for_the_rows_asked_for_reads_nothing() {
    let file = write_file(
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
fn nullable_output_missing_or_too_small_validity_reads_nothing() {
    let rows = with_nulls(int32_values(100, 350), 25, 450);
    let file = write_file(
        "optional int32 a",
        std::slice::from_ref(&rows),
        properties(Compression::UNCOMPRESSED),
    );
    let chunk = chunk_of(&open_file(&file), 0).unwrap();
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&chunk, &Limits::new(), ReadOptions::new());

    let mut batch = vec![0_u8; 100 * 4];
    {
        let mut output = ColumnOutput::new(&mut batch);
        assert_eq!(
            reader.read(ChunkBytes::new(&file, 0), &mut codecs, &mut output, 100),
            Err(ReadError::ValidityMissing)
        );
        assert_eq!(output.row_count(), 0);
    }
    let mut short_validity = vec![0_u8; 12]; // 100 rows need 13 bytes
    {
        let mut output = ColumnOutput::new(&mut batch).with_validity(&mut short_validity);
        assert_eq!(
            reader.read(ChunkBytes::new(&file, 0), &mut codecs, &mut output, 100),
            Err(ReadError::ValidityTooSmall {
                needed: 13,
                found: 12
            })
        );
        assert_eq!(output.row_count(), 0);
    }
    // Reader state was untouched by the errors above; reading all 100 rows succeeds.
    let mut validity = vec![0_u8; 13];
    let mut output = ColumnOutput::new(&mut batch).with_validity(&mut validity);
    let progress = reader
        .read(ChunkBytes::new(&file, 0), &mut codecs, &mut output, 100)
        .unwrap();
    assert_eq!(
        (progress.row_count(), progress.stopped()),
        (100, Stopped::Done)
    );
    let expected_nulls = u32::try_from(rows.iter().filter(|v| v.is_none()).count()).unwrap();
    assert_eq!(progress.null_count(), expected_nulls);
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
    let repeated = write_file("repeated int32 a", &[Vec::<i32>::new()], plain());
    assert_eq!(
        chunk_error(&repeated),
        ChunkError::Unsupported(Unsupported::Nested)
    );
    // An optional leaf inside an optional group has definition_level_max == 2 (nested).
    let nested_optional = write_file(
        "optional group g { optional int32 a; }",
        &[Vec::<i32>::new()],
        plain(),
    );
    assert_eq!(
        chunk_error(&nested_optional),
        ChunkError::Unsupported(Unsupported::Nested)
    );
    let booleans = write_file("required boolean a", &[vec![true]], plain());
    assert_eq!(
        chunk_error(&booleans),
        ChunkError::Unsupported(Unsupported::PhysicalType(PhysicalType::Boolean))
    );
    // An unsupported page encoding (DELTA_BINARY_PACKED) is found when its page is reached.
    let delta = plain().set_encoding(parquet::basic::Encoding::DELTA_BINARY_PACKED);
    let delta = write_file("required int32 a", &values, delta);
    let chunk = chunk_of(&open_file(&delta), 0).unwrap();
    assert_eq!(
        read_chunk(&delta, &chunk, 10),
        Err(ReadError::Unsupported {
            offset: chunk.byte_range().start,
            feature: Unsupported::Encoding(parkay::metadata::Encoding::DeltaBinaryPacked),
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
        let mut file = write_file("required int32 a", written, properties(compression));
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
    let mut file = write_file("required int32 a", written, properties(Compression::SNAPPY));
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

fn damage_chunk(file: &mut [u8], chunk: &Chunk, changes: Vec<(prop::sample::Index, u8)>) {
    let range = chunk.byte_range();
    let (start, end) = (
        usize::try_from(range.start).unwrap(),
        usize::try_from(range.end).unwrap(),
    );
    for (index, byte) in changes {
        file[start + index.index(end - start)] = byte;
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
        let mut file = write_file(
            "required int32 a",
            &[int32_run_values(1000, 18)],
            properties(compression).set_writer_version(version),
        );
        let chunk = chunk_of(&open_file(&file), 0).unwrap();
        damage_chunk(&mut file, &chunk, changes);
        if let Ok(values) = read_chunk(&file, &chunk, batch_row_count) {
            prop_assert_eq!(values.len(), 4000);
        }
    }

    /// A damaged nullable chunk never panics and never reads more rows or nulls than the
    /// chunk holds.
    #[test]
    fn a_damaged_nullable_chunk_never_panics(
        changes in prop::collection::vec((any::<prop::sample::Index>(), any::<u8>()), 1..6),
        batch_row_count in 1_u32..700,
        codec_index in 0_usize..5,
        version_2 in any::<bool>(),
    ) {
        let compression = codecs()[codec_index];
        let version = if version_2 { WriterVersion::PARQUET_2_0 } else { WriterVersion::PARQUET_1_0 };
        let rows = with_nulls(int32_run_values(1000, 360), 40, 460);
        let mut file = write_file(
            "optional int32 a",
            &[rows],
            properties(compression).set_writer_version(version),
        );
        let chunk = chunk_of(&open_file(&file), 0).unwrap();
        damage_chunk(&mut file, &chunk, changes);
        if let Ok((values, nulls)) = read_nullable_chunk(&file, &chunk, batch_row_count) {
            prop_assert_eq!(values.len(), 1000);
            prop_assert!(nulls <= 1000);
        }
    }
}
