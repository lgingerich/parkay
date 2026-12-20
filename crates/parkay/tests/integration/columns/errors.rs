//! Error paths, unsupported features, and damaged-chunk property tests.

use std::sync::LazyLock;

use parkay::Limits;
use parkay::read::column::{
    AncestorOutput, ChunkBytes, Codecs, ColumnOutput, ColumnReader, PageError, ReadError,
    ReadOptions, Stopped, Unsupported,
};
use parkay::types::CompressionCodec;
use parquet::basic::{BrotliLevel, Compression, GzipLevel, ZstdLevel};
use parquet::file::properties::WriterVersion;
use proptest::prelude::*;

use super::byte_array::variable_utf8_values;
use super::support::{
    OpenedFile, chunk_of, codecs, int32_run_values, int32_values, le_bytes, open_file, properties,
    read_byte_array_chunk, read_chunk, read_nullable_byte_array_chunk, read_nullable_chunk,
    with_first_page_claimed, with_nulls, write_file,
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

/// The schema of a file whose one column is declared `column`, written with no rows: its
/// nodes stand for ancestors of other files' columns.
fn schema_of(column: &str) -> OpenedFile {
    open_file(&write_file::<Vec<i32>>(
        column,
        &[],
        properties(Compression::UNCOMPRESSED),
    ))
}

#[test]
fn ancestors_outside_the_chunks_levels_read_nothing() {
    // Nodes at depth 0 with definition levels 0 (the root), 1, and 2, and a repeated one.
    let flat = schema_of("optional int32 a");
    let nested = schema_of("optional group s { optional int32 a; }");
    let repeated = schema_of("repeated int32 a");
    let root = flat.schema.node(0).unwrap();
    let flat_leaf = flat.schema.column(0).unwrap();
    let nested_leaf = nested.schema.column(0).unwrap();
    let repeated_leaf = repeated.schema.column(0).unwrap();

    let required_file = write_file(
        "required int32 a",
        &[int32_values(16, 1)],
        properties(Compression::UNCOMPRESSED),
    );
    let required_chunk = chunk_of(&open_file(&required_file), 0).unwrap();
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&required_chunk, &Limits::new(), ReadOptions::new());
    let mut req_values = vec![0_u8; 16 * 4];
    let mut anc_buf = vec![0_u8; 2];
    {
        let mut ancestors = [AncestorOutput::validity(flat_leaf, &mut anc_buf)];
        let mut output = ColumnOutput::new(&mut req_values).with_ancestors(&mut ancestors);
        assert_eq!(
            reader.read(
                ChunkBytes::new(&required_file, 0),
                &mut codecs,
                &mut output,
                16,
            ),
            Err(ReadError::InvalidAncestor {
                index: 0,
                depth: 0,
                threshold: 1,
            })
        );
        assert_eq!(output.row_count(), 0);
    }

    let optional_rows = with_nulls(int32_values(20, 10), 4, 20);
    let optional_file = write_file(
        "optional int32 a",
        std::slice::from_ref(&optional_rows),
        properties(Compression::UNCOMPRESSED),
    );
    let optional_chunk = chunk_of(&open_file(&optional_file), 0).unwrap();
    reader.begin(&optional_chunk, &Limits::new(), ReadOptions::new());
    let mut opt_values = vec![0_u8; 20 * 4];
    let mut validity = vec![0_u8; 3];
    // A threshold of 0 or above the chunk's, a depth the chunk does not have, and offsets
    // in a chunk with no repetition.
    let _ = AncestorOutput::offsets(flat_leaf, &mut []).unwrap_err();
    let cases = [
        (AncestorOutput::validity(root, &mut []), 0, 0),
        (AncestorOutput::validity(nested_leaf, &mut []), 0, 2),
        (AncestorOutput::validity(repeated_leaf, &mut []), 1, 1),
        (
            AncestorOutput::offsets(repeated_leaf, &mut []).unwrap(),
            1,
            1,
        ),
    ];
    for (ancestor, depth, threshold) in cases {
        let mut ancestors = [ancestor];
        let mut output = ColumnOutput::new(&mut opt_values)
            .with_validity(&mut validity)
            .with_ancestors(&mut ancestors);
        assert_eq!(
            reader.read(
                ChunkBytes::new(&optional_file, 0),
                &mut codecs,
                &mut output,
                20,
            ),
            Err(ReadError::InvalidAncestor {
                index: 0,
                depth,
                threshold,
            })
        );
        assert_eq!(output.row_count(), 0);
    }
    // Second ancestor carrying an invalid threshold reports index 1.
    let mut ok_anc = vec![0_u8; 3];
    let mut bad_anc = vec![0_u8; 3];
    let mut ancestors = [
        AncestorOutput::validity(flat_leaf, &mut ok_anc),
        AncestorOutput::validity(nested_leaf, &mut bad_anc),
    ];
    let mut output = ColumnOutput::new(&mut opt_values)
        .with_validity(&mut validity)
        .with_ancestors(&mut ancestors);
    assert_eq!(
        reader.read(
            ChunkBytes::new(&optional_file, 0),
            &mut codecs,
            &mut output,
            20,
        ),
        Err(ReadError::InvalidAncestor {
            index: 1,
            depth: 0,
            threshold: 2,
        })
    );
    assert_eq!(output.row_count(), 0);
}

#[test]
fn ancestor_validity_too_small_reads_nothing() {
    let optional_rows = with_nulls(int32_values(20, 10), 4, 20);
    let optional_file = write_file(
        "optional int32 a",
        std::slice::from_ref(&optional_rows),
        properties(Compression::UNCOMPRESSED),
    );
    let opened = open_file(&optional_file);
    let leaf = opened.schema.column(0).unwrap();
    let optional_chunk = chunk_of(&opened, 0).unwrap();
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    reader.begin(&optional_chunk, &Limits::new(), ReadOptions::new());
    let mut opt_values = vec![0_u8; 20 * 4];
    let mut validity = vec![0_u8; 3];

    // A too-small ancestor bitmap reports its index, reads nothing, and leaves
    // the reader untouched.
    {
        let mut ok_anc = vec![0_u8; 3];
        let mut short_anc = vec![0_u8; 2]; // 20 rows need 3 bytes
        let mut ancestors = [
            AncestorOutput::validity(leaf, &mut ok_anc),
            AncestorOutput::validity(leaf, &mut short_anc),
        ];
        let mut output = ColumnOutput::new(&mut opt_values)
            .with_validity(&mut validity)
            .with_ancestors(&mut ancestors);
        assert_eq!(
            reader.read(
                ChunkBytes::new(&optional_file, 0),
                &mut codecs,
                &mut output,
                20,
            ),
            Err(ReadError::AncestorTooSmall {
                index: 1,
                needed: 3,
                found: 2,
            })
        );
        assert_eq!(output.row_count(), 0);
    }

    let mut anc = vec![0_u8; 3];
    let mut ancestors = [AncestorOutput::validity(leaf, &mut anc)];
    let mut output = ColumnOutput::new(&mut opt_values)
        .with_validity(&mut validity)
        .with_ancestors(&mut ancestors);
    let progress = reader
        .read(
            ChunkBytes::new(&optional_file, 0),
            &mut codecs,
            &mut output,
            20,
        )
        .unwrap();
    assert_eq!(
        (progress.row_count(), progress.stopped()),
        (20, Stopped::Done)
    );
    assert_eq!(output.ancestors()[0].null_count(), progress.null_count());
    assert_eq!(ancestors[0].null_count(), progress.null_count());
    assert_eq!(anc, validity);
}

#[test]
fn read_dictionary_rejects_ancestors() {
    // Dictionary entries have no definition levels, so `read_dictionary` rejects ancestors.
    let dict_props = properties(Compression::UNCOMPRESSED).set_dictionary_enabled(true);
    let dict_file = write_file("optional int32 a", &[vec![Some(7_i32); 32]], dict_props);
    let dict_opened = open_file(&dict_file);
    let dict_leaf = dict_opened.schema.column(0).unwrap();
    let dict_chunk = chunk_of(&dict_opened, 0).unwrap();
    let mut dict_reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    dict_reader.begin(
        &dict_chunk,
        &Limits::new(),
        ReadOptions::new().with_dictionary_codes(true),
    );
    let mut dict_values = vec![0_u8; 16];
    let mut dict_anc_buf = vec![0_u8; 2];
    let mut dict_ancestors = [AncestorOutput::validity(dict_leaf, &mut dict_anc_buf)];
    let mut dict_output = ColumnOutput::new(&mut dict_values).with_ancestors(&mut dict_ancestors);
    assert_eq!(
        dict_reader.read_dictionary(
            ChunkBytes::new(&dict_file, 0),
            &mut codecs,
            &mut dict_output,
        ),
        Err(ReadError::InvalidAncestor {
            index: 0,
            depth: 0,
            threshold: 1,
        })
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
    // Repeated fields and repeated groups are supported (Step 4b).
    let repeated = write_file("repeated int32 a", &[Vec::<i32>::new()], plain());
    let repeated_chunk = chunk_of(&open_file(&repeated), 0).unwrap();
    assert_eq!(repeated_chunk.repetition_level_max(), 1);
    let repeated_group = write_file(
        "repeated group g { optional int32 a; }",
        &[Vec::<i32>::new()],
        plain(),
    );
    let repeated_group_chunk = chunk_of(&open_file(&repeated_group), 0).unwrap();
    assert_eq!(repeated_group_chunk.repetition_level_max(), 1);
    assert_eq!(repeated_group_chunk.definition_level_max(), 2);
    // Optional structs without repetition have definition_level_max == 2 and are supported.
    let nested_optional = write_file(
        "optional group g { optional int32 a; }",
        &[Vec::<i32>::new()],
        plain(),
    );
    let nested_chunk = chunk_of(&open_file(&nested_optional), 0).unwrap();
    assert_eq!(nested_chunk.definition_level_max(), 2);
    // An unsupported page encoding (`BIT_PACKED`, code 4) is found when its page is reached.
    let written = write_file("required int32 a", &[vec![1_i32; 100]], plain());
    let chunk = chunk_of(&open_file(&written), 0).unwrap();
    let bit_packed = with_first_page_claimed(&written, &chunk, 100, 4);
    assert_eq!(
        read_chunk(&bit_packed, &chunk, 10),
        Err(ReadError::Page {
            offset: chunk.byte_range().start,
            source: parkay::read::column::PageReadError::Unsupported(Unsupported::Encoding(
                parkay::types::Encoding::BitPacked,
            )),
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
        (
            Compression::GZIP(GzipLevel::default()),
            CompressionCodec::Gzip,
        ),
        (
            Compression::BROTLI(BrotliLevel::default()),
            CompressionCodec::Brotli,
        ),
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
                    source: parkay::read::column::PageReadError::Framing(
                        PageError::Decompression { codec }
                    ),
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
                source: parkay::read::column::PageReadError::Framing(PageError::DecompressedSize {
                    expected: 1280,
                    found: 1281,
                }),
            }),
            "in batches of {batch_row_count}"
        );
    }
}

/// A kind of PLAIN column the damaged-chunk test reads.
#[derive(Debug, Clone, Copy)]
enum DamagedColumn {
    RequiredInt32,
    NullableInt32,
    RequiredByteArray,
    NullableByteArray,
}

/// The files the damaged-chunk test damages: every kind of column, compressed with every
/// codec, in pages of both versions. They are written once, since a test case differs
/// from another only in the bytes it changes.
static DAMAGED_FILES: LazyLock<Vec<(DamagedColumn, Vec<u8>)>> = LazyLock::new(|| {
    let mut files = Vec::new();
    for compression in codecs() {
        for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
            let properties = || properties(compression).set_writer_version(version);
            files.push((
                DamagedColumn::RequiredInt32,
                write_file(
                    "required int32 a",
                    &[int32_run_values(1000, 18)],
                    properties(),
                ),
            ));
            files.push((
                DamagedColumn::NullableInt32,
                write_file(
                    "optional int32 a",
                    &[with_nulls(int32_run_values(1000, 360), 40, 460)],
                    properties(),
                ),
            ));
            files.push((
                DamagedColumn::RequiredByteArray,
                write_file(
                    "required binary a",
                    &[variable_utf8_values(1000, 581)],
                    properties(),
                ),
            ));
            files.push((
                DamagedColumn::NullableByteArray,
                write_file(
                    "optional binary a",
                    &[with_nulls(variable_utf8_values(1000, 580), 40, 680)],
                    properties(),
                ),
            ));
        }
    }
    files
});

proptest! {
    /// A chunk with some of its bytes changed is read to the same values, read to other
    /// values, or reported as an error. It never panics and never reads more rows or
    /// nulls than the chunk has.
    #[test]
    fn a_damaged_chunk_never_panics(
        changes in prop::collection::vec((any::<prop::sample::Index>(), any::<u8>()), 1..6),
        batch_row_count in 1_u32..700,
        values_capacity in 1_usize..4096,
        file in any::<prop::sample::Index>(),
        validate_utf8 in any::<bool>(),
    ) {
        let (column, file) = file.get(&DAMAGED_FILES);
        let mut file = file.clone();
        let chunk = chunk_of(&open_file(&file), 0).unwrap();
        let range = chunk.byte_range();
        let (start, end) = (
            usize::try_from(range.start).unwrap(),
            usize::try_from(range.end).unwrap(),
        );
        for (index, byte) in changes {
            file[start + index.index(end - start)] = byte;
        }
        let options = ReadOptions::new().with_validate_utf8(validate_utf8);
        match column {
            DamagedColumn::RequiredInt32 => {
                if let Ok(values) = read_chunk(&file, &chunk, batch_row_count) {
                    prop_assert_eq!(values.len(), 4000);
                }
            }
            DamagedColumn::NullableInt32 => {
                if let Ok((rows, nulls)) = read_nullable_chunk(&file, &chunk, batch_row_count) {
                    prop_assert_eq!(rows.len(), 1000);
                    prop_assert!(nulls <= 1000);
                }
            }
            DamagedColumn::RequiredByteArray => {
                if let Ok(rows) =
                    read_byte_array_chunk(&file, &chunk, batch_row_count, values_capacity, options)
                {
                    prop_assert_eq!(rows.len(), 1000);
                }
            }
            DamagedColumn::NullableByteArray => {
                if let Ok((rows, nulls)) = read_nullable_byte_array_chunk(
                    &file,
                    &chunk,
                    batch_row_count,
                    values_capacity,
                    options,
                ) {
                    prop_assert_eq!(rows.len(), 1000);
                    prop_assert!(nulls <= 1000);
                }
            }
        }
    }
}
