//! Page framing, compression, CRC, and dictionary framing tests on hand-built raw pages
//! through Parkay's public API.

use parkay::errors::{PageError, RleError};
use parkay::read::column::{Codecs, ColumnOutput, ReadError, ReadOptions, Stopped};

use super::support::{
    CHUNK_OFFSET, CODEC_SNAPPY, CODEC_ZSTD, ColumnSpec, V2HeaderSpec, dict_page_header,
    v2_encoded_page_header, v2_nullable_page_header, v2_page_header, wrap_raw_chunk,
};
#[cfg(feature = "lzo")]
use super::support::{CODEC_LZO, v1_plain_page_header};

#[test]
fn v2_uncompressed_page_with_mismatched_sizes_in_snappy_chunk_is_rejected() {
    let mut chunk = v2_page_header(4, 16, 12, false, None);
    chunk.extend_from_slice(&[0_u8; 12]);

    let raw = wrap_raw_chunk(&chunk, 4, ColumnSpec::int32().codec(CODEC_SNAPPY));
    let mut reader = raw.reader(ReadOptions::new());
    let mut codecs = Codecs::new();
    let mut batch = [0_u8; 16];
    let mut output = ColumnOutput::new(&mut batch);
    assert_eq!(
        reader.read(raw.bytes(), &mut codecs, &mut output, 4),
        Err(ReadError::Page {
            offset: CHUNK_OFFSET,
            source: parkay::read::column::PageReadError::Framing(PageError::SizesDiffer {
                compressed: 12,
                uncompressed: 16,
            }),
        })
    );
}

#[test]
fn empty_compressed_page_is_skipped_without_decompressing() {
    let mut chunk = v2_page_header(0, 0, 1, true, None);
    chunk.push(0xFF);
    chunk.extend_from_slice(&v2_page_header(2, 8, 8, false, None));
    let expected: Vec<u8> = [7_i32, 9]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    chunk.extend_from_slice(&expected);

    let raw = wrap_raw_chunk(&chunk, 2, ColumnSpec::int32().codec(CODEC_SNAPPY));
    let mut reader = raw.reader(ReadOptions::new());
    let mut codecs = Codecs::new();
    let mut batch = [0_u8; 8];
    let mut output = ColumnOutput::new(&mut batch);
    let progress = reader
        .read(raw.bytes(), &mut codecs, &mut output, 2)
        .unwrap();
    assert_eq!(
        (progress.row_count(), progress.stopped()),
        (2, Stopped::Done)
    );
    assert_eq!(batch, expected.as_slice());
}

#[test]
fn v2_all_null_compressed_page_with_empty_values_section_succeeds() {
    let def_levels = [8_u8, 0];
    let mut chunk = v2_nullable_page_header(4, 4, 2, 2, 2, true, None);
    chunk.extend_from_slice(&def_levels);

    let raw = wrap_raw_chunk(
        &chunk,
        4,
        ColumnSpec::int32().nullable(true).codec(CODEC_ZSTD),
    );
    let mut reader = raw.reader(ReadOptions::new());
    let mut codecs = Codecs::new();
    let mut batch = [0xAA_u8; 16];
    let mut validity = [0xFF_u8; 1];
    let mut output = ColumnOutput::new(&mut batch).with_validity(&mut validity);
    let progress = reader
        .read(raw.bytes(), &mut codecs, &mut output, 4)
        .unwrap();
    assert_eq!(
        (
            progress.row_count(),
            progress.null_count(),
            progress.stopped()
        ),
        (4, 4, Stopped::Done)
    );
    assert_eq!(validity, [0]);
}

#[test]
fn malformed_rle_definition_levels_return_read_error_rle() {
    let make_v2_chunk = |def_levels: &[u8], values_len: usize| {
        let def_len = i32::try_from(def_levels.len()).unwrap();
        let total_len = i32::try_from(def_levels.len() + values_len).unwrap();
        let mut chunk = v2_nullable_page_header(4, 0, def_len, total_len, total_len, false, None);
        chunk.extend_from_slice(def_levels);
        chunk.extend(std::iter::repeat_n(0_u8, values_len));
        chunk
    };
    let read_v2 = |chunk: &[u8]| {
        let raw = wrap_raw_chunk(chunk, 4, ColumnSpec::int32().nullable(true));
        let mut reader = raw.reader(ReadOptions::new());
        let mut codecs = Codecs::new();
        let mut batch = [0_u8; 16];
        let mut validity = [0_u8; 1];
        let mut output = ColumnOutput::new(&mut batch).with_validity(&mut validity);
        reader.read(raw.bytes(), &mut codecs, &mut output, 4)
    };

    let out_of_range = make_v2_chunk(&[8, 2], 16);
    assert_eq!(
        read_v2(&out_of_range),
        Err(ReadError::Page {
            offset: CHUNK_OFFSET,
            source: parkay::read::column::PageReadError::Rle(RleError::ValueOutOfRange {
                value: 2,
                max: 1,
            }),
        })
    );

    let truncated = make_v2_chunk(&[0x80], 16);
    assert_eq!(
        read_v2(&truncated),
        Err(ReadError::Page {
            offset: CHUNK_OFFSET,
            source: parkay::read::column::PageReadError::Rle(RleError::UnexpectedEof),
        })
    );

    let mixed_truncated = make_v2_chunk(&[4, 1, 0x80], 8);
    assert_eq!(
        read_v2(&mixed_truncated),
        Err(ReadError::Page {
            offset: CHUNK_OFFSET,
            source: parkay::read::column::PageReadError::Rle(RleError::UnexpectedEof),
        })
    );

    // A skip partway into the page does not touch its levels. The read after it finds
    // them malformed while catching up on the skipped rows.
    let raw = wrap_raw_chunk(&mixed_truncated, 4, ColumnSpec::int32().nullable(true));
    let mut skip_reader = raw.reader(ReadOptions::new());
    let mut codecs = Codecs::new();
    let skipped = skip_reader
        .skip(raw.bytes(), &mut Codecs::new(), 3)
        .unwrap();
    assert_eq!((skipped.row_count(), skipped.stopped()), (3, Stopped::Done));
    let mut batch = [0_u8; 4];
    let mut validity = [0_u8; 1];
    let mut output = ColumnOutput::new(&mut batch).with_validity(&mut validity);
    assert_eq!(
        skip_reader.read(raw.bytes(), &mut codecs, &mut output, 1),
        Err(ReadError::Page {
            offset: CHUNK_OFFSET,
            source: parkay::read::column::PageReadError::Rle(RleError::UnexpectedEof),
        })
    );
}

#[test]
fn compressed_page_verifies_crc_before_decompressing_or_writing() {
    let plain: Vec<u8> = [1_i32, 2, 3, 4]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let compressed = snap::raw::Encoder::new().compress_vec(&plain).unwrap();
    let bad_crc = crc32fast::hash(&compressed) ^ 1;
    let compressed_len = i32::try_from(compressed.len()).unwrap();

    let corrupt_body = vec![0xFF_u8; compressed.len()];
    let corrupt_found = crc32fast::hash(&corrupt_body);
    let mut bad_chunk = v2_page_header(4, 16, compressed_len, true, Some(bad_crc));
    bad_chunk.extend_from_slice(&corrupt_body);

    let raw = wrap_raw_chunk(&bad_chunk, 4, ColumnSpec::int32().codec(CODEC_SNAPPY));
    let mut reader = raw.reader(ReadOptions::new());
    let mut codecs = Codecs::new();
    let mut batch = [0xAA_u8; 16];
    let mut output = ColumnOutput::new(&mut batch);
    assert_eq!(
        reader.read(raw.bytes(), &mut codecs, &mut output, 4),
        Err(ReadError::Page {
            offset: CHUNK_OFFSET,
            source: parkay::read::column::PageReadError::Framing(PageError::Checksum {
                expected: bad_crc,
                found: corrupt_found,
            }),
        })
    );
    assert_eq!(batch, [0xAA_u8; 16]);
}

#[test]
fn byte_array_trailing_bytes_in_page_are_rejected() {
    let body = [0_u8; 12];
    let mut chunk = v2_page_header(2, 12, 12, false, None);
    chunk.extend_from_slice(&body);

    let raw = wrap_raw_chunk(&chunk, 2, ColumnSpec::byte_array());
    let mut reader = raw.reader(ReadOptions::new());
    let mut codecs = Codecs::new();
    let mut values = [0_u8; 16];
    let mut offsets = [0_u8; 12];
    let mut output = ColumnOutput::new(&mut values).with_offsets(&mut offsets);
    assert_eq!(
        reader.read(raw.bytes(), &mut codecs, &mut output, 2),
        Err(ReadError::Page {
            offset: CHUNK_OFFSET,
            source: parkay::read::column::PageReadError::ValuesSize {
                values: 2,
                expected: 8,
                found: 12,
            },
        })
    );
}

#[test]
fn dictionary_framing_errors_are_reported_cleanly() {
    // Dictionary data page without a preceding dictionary page -> DictionaryMissing.
    let rle_plain = [1_u8, 4, 0];
    let mut missing_dict = v2_encoded_page_header(&V2HeaderSpec {
        value_count: 2,
        null_count: 0,
        def_levels_size: 0,
        encoding: 8,
        uncompressed_size: 3,
        compressed_size: 3,
        is_compressed: false,
        crc: None,
    });
    missing_dict.extend_from_slice(&rle_plain);
    let raw = wrap_raw_chunk(&missing_dict, 2, ColumnSpec::int32());
    let mut reader = raw.reader(ReadOptions::new());
    let mut codecs = Codecs::new();
    let mut batch = [0_u8; 8];
    let mut output = ColumnOutput::new(&mut batch);
    assert_eq!(
        reader.read(raw.bytes(), &mut codecs, &mut output, 2),
        Err(ReadError::Page {
            offset: CHUNK_OFFSET,
            source: parkay::read::column::PageReadError::DictionaryMissing,
        })
    );

    // Two dictionary pages in one chunk -> UnexpectedDictionary.
    let dict_body = 42_i32.to_le_bytes();
    let dict_hdr = dict_page_header(1, 4, 4, 0, None);
    let second_offset = CHUNK_OFFSET + (dict_hdr.len() + dict_body.len()) as u64;
    let mut dup_dict = Vec::new();
    dup_dict.extend_from_slice(&dict_hdr);
    dup_dict.extend_from_slice(&dict_body);
    dup_dict.extend_from_slice(&dict_hdr);
    dup_dict.extend_from_slice(&dict_body);
    let dup_raw = wrap_raw_chunk(&dup_dict, 2, ColumnSpec::int32());
    let mut dup_reader = dup_raw.reader(ReadOptions::new());
    let mut dup_output = ColumnOutput::new(&mut batch);
    assert_eq!(
        dup_reader.read(dup_raw.bytes(), &mut codecs, &mut dup_output, 2),
        Err(ReadError::Page {
            offset: second_offset,
            source: parkay::read::column::PageReadError::UnexpectedDictionary,
        })
    );

    // PLAIN data page in dictionary-codes mode -> DictionaryFallback.
    let mut fallback = Vec::new();
    fallback.extend_from_slice(&dict_hdr);
    fallback.extend_from_slice(&dict_body);
    let plain_offset = CHUNK_OFFSET + fallback.len() as u64;
    fallback.extend_from_slice(&v2_page_header(2, 8, 8, false, None));
    fallback.extend_from_slice(&[0_u8; 8]);
    let fallback_raw = wrap_raw_chunk(&fallback, 2, ColumnSpec::int32().all_dictionary(true));
    let mut fallback_reader = fallback_raw.reader(ReadOptions::new().with_dictionary_codes(true));
    let mut dict_buf = [0_u8; 4];
    let mut dict_out = ColumnOutput::new(&mut dict_buf);
    fallback_reader
        .read_dictionary(fallback_raw.bytes(), &mut codecs, &mut dict_out)
        .unwrap();
    let mut codes_buf = [0_u8; 2];
    let mut codes_out = ColumnOutput::new(&mut codes_buf);
    assert_eq!(
        fallback_reader.read(fallback_raw.bytes(), &mut codecs, &mut codes_out, 2),
        Err(ReadError::Page {
            offset: plain_offset,
            source: parkay::read::column::PageReadError::DictionaryFallback,
        })
    );
}

#[cfg(feature = "lzo")]
#[test]
fn lzo_compressed_parquet_pages_round_trip_hadoop_framed_and_raw() {
    let values: Vec<i32> = (0..128).map(|i| (i / 4) * 1000 + (i % 4)).collect();
    let plain: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let raw_lzo = lzokay::compress::compress(&plain).unwrap();

    // Multi-chunk, multi-subblock Hadoop-framed LZO:
    // chunk 1 = subblock[0..192] + subblock[192..384], chunk 2 = subblock[384..512].
    let sub1 = lzokay::compress::compress(&plain[..192]).unwrap();
    let sub2 = lzokay::compress::compress(&plain[192..384]).unwrap();
    let sub3 = lzokay::compress::compress(&plain[384..]).unwrap();
    let mut hadoop_lzo = Vec::new();
    hadoop_lzo.extend_from_slice(&384_u32.to_be_bytes());
    hadoop_lzo.extend_from_slice(&u32::try_from(sub1.len()).unwrap().to_be_bytes());
    hadoop_lzo.extend_from_slice(&sub1);
    hadoop_lzo.extend_from_slice(&u32::try_from(sub2.len()).unwrap().to_be_bytes());
    hadoop_lzo.extend_from_slice(&sub2);
    hadoop_lzo.extend_from_slice(&128_u32.to_be_bytes());
    hadoop_lzo.extend_from_slice(&u32::try_from(sub3.len()).unwrap().to_be_bytes());
    hadoop_lzo.extend_from_slice(&sub3);

    let uncomp_len = i32::try_from(plain.len()).unwrap();
    for compressed in [&hadoop_lzo, &raw_lzo] {
        let comp_len = i32::try_from(compressed.len()).unwrap();
        // V2 data page
        let mut v2_chunk = v2_page_header(128, uncomp_len, comp_len, true, None);
        v2_chunk.extend_from_slice(compressed);
        // V1 data page
        let mut v1_chunk = v1_plain_page_header(128, uncomp_len, comp_len);
        v1_chunk.extend_from_slice(compressed);

        for chunk in [&v2_chunk, &v1_chunk] {
            let raw = wrap_raw_chunk(chunk, 128, ColumnSpec::int32().codec(CODEC_LZO));
            let mut reader = raw.reader(ReadOptions::new());
            let mut codecs = Codecs::new();
            let mut batch = vec![0_u8; plain.len()];
            let mut output = ColumnOutput::new(&mut batch);
            let progress = reader
                .read(raw.bytes(), &mut codecs, &mut output, 128)
                .unwrap();
            assert_eq!(
                (progress.row_count(), progress.stopped()),
                (128, Stopped::Done)
            );
            assert_eq!(batch, plain);
        }
    }

    // Corrupt LZO payload surfaces PageError::Decompression { codec: CompressionCodec::Lzo }.
    let corrupt = [0xDE_u8, 0xAD, 0xBE, 0xEF];
    let mut bad_chunk = v2_page_header(128, uncomp_len, 4, true, None);
    bad_chunk.extend_from_slice(&corrupt);
    let bad_raw = wrap_raw_chunk(&bad_chunk, 128, ColumnSpec::int32().codec(CODEC_LZO));
    let mut bad_reader = bad_raw.reader(ReadOptions::new());
    let mut codecs = Codecs::new();
    let mut batch = vec![0_u8; plain.len()];
    let mut output = ColumnOutput::new(&mut batch);
    assert_eq!(
        bad_reader.read(bad_raw.bytes(), &mut codecs, &mut output, 128),
        Err(ReadError::Page {
            offset: CHUNK_OFFSET,
            source: parkay::read::column::PageReadError::Framing(PageError::Decompression {
                codec: parkay::types::CompressionCodec::Lzo,
            }),
        })
    );
}
