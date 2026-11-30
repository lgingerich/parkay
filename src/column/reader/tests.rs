use super::*;
use crate::column::chunk::{Conversion, DecimalWidth, StoredForm, ValueForm, ValueWidth};
use crate::kernel::RleError;
use crate::page::Codec;
use crate::thrift::test_support::{Value, encoded};

struct V2HeaderSpec {
    value_count: i32,
    null_count: i32,
    def_levels_size: i32,
    encoding: i32,
    uncompressed_size: i32,
    compressed_size: i32,
    is_compressed: bool,
    crc: Option<u32>,
}

fn v2_page_header(
    value_count: i32,
    uncompressed_size: i32,
    compressed_size: i32,
    is_compressed: bool,
    crc: Option<u32>,
) -> Vec<u8> {
    v2_encoded_page_header(&V2HeaderSpec {
        value_count,
        null_count: 0,
        def_levels_size: 0,
        encoding: 0, // PLAIN
        uncompressed_size,
        compressed_size,
        is_compressed,
        crc,
    })
}

fn v2_nullable_page_header(
    value_count: i32,
    null_count: i32,
    def_levels_size: i32,
    uncompressed_size: i32,
    compressed_size: i32,
    is_compressed: bool,
    crc: Option<u32>,
) -> Vec<u8> {
    v2_encoded_page_header(&V2HeaderSpec {
        value_count,
        null_count,
        def_levels_size,
        encoding: 0, // PLAIN
        uncompressed_size,
        compressed_size,
        is_compressed,
        crc,
    })
}

fn v2_encoded_page_header(spec: &V2HeaderSpec) -> Vec<u8> {
    let data_v2 = vec![
        (1, Value::I32(spec.value_count)),
        (2, Value::I32(spec.null_count)),
        (3, Value::I32(spec.value_count)),
        (4, Value::I32(spec.encoding)),
        (5, Value::I32(spec.def_levels_size)),
        (6, Value::I32(0)),
        (7, Value::Bool(spec.is_compressed)),
    ];
    let mut fields = vec![
        (1, Value::I32(3)), // DATA_PAGE_V2
        (2, Value::I32(spec.uncompressed_size)),
        (3, Value::I32(spec.compressed_size)),
    ];
    if let Some(crc) = spec.crc {
        fields.push((4, Value::I32(crc.cast_signed())));
    }
    fields.push((8, Value::Struct(data_v2)));
    encoded(&Value::Struct(fields))
}

fn dict_page_header(
    value_count: i32,
    uncompressed_size: i32,
    compressed_size: i32,
    encoding: i32,
    crc: Option<u32>,
) -> Vec<u8> {
    let dict_hdr = vec![(1, Value::I32(value_count)), (2, Value::I32(encoding))];
    let mut fields = vec![
        (1, Value::I32(2)), // DICTIONARY_PAGE
        (2, Value::I32(uncompressed_size)),
        (3, Value::I32(compressed_size)),
    ];
    if let Some(crc) = crc {
        fields.push((4, Value::I32(crc.cast_signed())));
    }
    fields.push((7, Value::Struct(dict_hdr)));
    encoded(&Value::Struct(fields))
}

impl ColumnReader {
    fn shape_mut(&mut self) -> &mut ChunkShape {
        &mut self.chunk.as_mut().unwrap().shape
    }

    /// Makes the chunk's values `value_form`, as `begin` would have.
    fn set_value_form(&mut self, value_form: ValueForm) {
        let validate_utf8 = self.options.validate_utf8();
        let chunk = self.chunk.as_mut().unwrap();
        chunk.shape.stored_form = value_form.stored_form();
        chunk.values_decode = Decode::of_values(value_form, validate_utf8);
    }
}

fn reader_for_raw_chunk(chunk_len: usize, value_count: u64, codec: Option<Codec>) -> ColumnReader {
    ColumnReader {
        position: 0,
        chunk_end: chunk_len as u64,
        value_count_left: value_count,
        chunk: Some(ChunkRead {
            shape: ChunkShape {
                stored_form: StoredForm::Fixed(ValueWidth::new(4).unwrap()),
                nullable: false,
                codec,
            },
            values_decode: Decode::Fixed(ValueWidth::new(4).unwrap()),
        }),
        dictionary_codes: false,
        seen_data_page: false,
        options: ReadOptions::new(),
        limits: Limits::new(),
        dict_state: DictionaryState::None,
        page: None,
        scratch: Vec::new(),
        dictionary: DictionaryBuffer::default(),
    }
}

#[test]
fn v2_page_with_is_compressed_false_in_snappy_chunk_is_read_in_place() {
    let values = [10_i32, -20, 30, 40];
    let body: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let mut chunk = v2_page_header(4, 16, 16, false, None);
    chunk.extend_from_slice(&body);

    let mut reader = reader_for_raw_chunk(chunk.len(), 4, Some(Codec::Snappy));
    let mut codecs = Codecs::new();
    let mut batch = [0_u8; 16];
    let mut output = ColumnOutput::new(&mut batch);
    let progress = reader
        .read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output, 4)
        .unwrap();
    assert_eq!(
        (
            progress.row_count(),
            progress.null_count(),
            progress.stopped()
        ),
        (4, 0, Stopped::Done)
    );
    assert_eq!(batch, body.as_slice());
    assert_eq!(reader.scratch, []);
}

#[test]
fn v2_uncompressed_page_with_mismatched_sizes_in_snappy_chunk_is_rejected() {
    let mut chunk = v2_page_header(4, 16, 12, false, None);
    chunk.extend_from_slice(&[0_u8; 12]);

    let mut reader = reader_for_raw_chunk(chunk.len(), 4, Some(Codec::Snappy));
    let mut codecs = Codecs::new();
    let mut batch = [0_u8; 16];
    let mut output = ColumnOutput::new(&mut batch);
    assert_eq!(
        reader.read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output, 4),
        Err(ReadError::Page {
            offset: 0,
            source: PageError::SizesDiffer {
                compressed: 12,
                uncompressed: 16,
            },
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

    let mut reader = reader_for_raw_chunk(chunk.len(), 2, Some(Codec::Snappy));
    let mut codecs = Codecs::new();
    let mut batch = [0_u8; 8];
    let mut output = ColumnOutput::new(&mut batch);
    let progress = reader
        .read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output, 2)
        .unwrap();
    assert_eq!(
        (progress.row_count(), progress.stopped()),
        (2, Stopped::Done)
    );
    assert_eq!(batch, expected.as_slice());
}

#[test]
fn row_count_overflowing_u32_is_rejected_without_panicking() {
    let mut reader = reader_for_raw_chunk(0, 0, None);
    let mut codecs = Codecs::new();
    let mut batch = [0_u8; 16];
    let mut output = ColumnOutput {
        values: &mut batch,
        offsets: None,
        validity: None,
        row_count: u32::MAX - 1,
        null_count: 0,
        values_size: 0,
    };
    assert_eq!(
        reader.read(ChunkBytes::new(&[], 0), &mut codecs, &mut output, 2),
        Err(ReadError::OutputTooSmall {
            needed: (u64::from(u32::MAX) + 1) * 4,
            found: 16,
        })
    );
}

#[test]
fn v2_all_valid_compressed_nullable_page_decompresses_straight_into_output() {
    let values: Vec<u8> = [11_i32, 22, 33, 44]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let compressed = snap::raw::Encoder::new().compress_vec(&values).unwrap();
    let def_levels = [8_u8, 1];
    let uncompressed_size = i32::try_from(def_levels.len() + values.len()).unwrap();
    let compressed_size = i32::try_from(def_levels.len() + compressed.len()).unwrap();
    let mut body = Vec::new();
    body.extend_from_slice(&def_levels);
    body.extend_from_slice(&compressed);
    let crc = crc32fast::hash(&body);

    let mut chunk =
        v2_nullable_page_header(4, 0, 2, uncompressed_size, compressed_size, true, Some(crc));
    chunk.extend_from_slice(&body);

    let mut reader = reader_for_raw_chunk(chunk.len(), 4, Some(Codec::Snappy));
    reader.shape_mut().nullable = true;
    let mut codecs = Codecs::new();
    let mut batch = [0_u8; 16];
    let mut validity = [0_u8; 1];
    let mut output = ColumnOutput::new(&mut batch).with_validity(&mut validity);
    let progress = reader
        .read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output, 4)
        .unwrap();
    assert_eq!(
        (
            progress.row_count(),
            progress.null_count(),
            progress.stopped()
        ),
        (4, 0, Stopped::Done)
    );
    assert_eq!(batch, values.as_slice());
    assert_eq!(validity, [0b0000_1111]);
    assert!(
        reader.scratch.is_empty(),
        "direct path must not grow scratch"
    );
}

#[test]
fn v2_all_null_compressed_page_with_empty_values_section_succeeds() {
    let def_levels = [8_u8, 0];
    let mut chunk = v2_nullable_page_header(4, 4, 2, 2, 2, true, None);
    chunk.extend_from_slice(&def_levels);

    let mut reader = reader_for_raw_chunk(chunk.len(), 4, Some(Codec::Zstd));
    reader.shape_mut().nullable = true;
    let mut codecs = Codecs::new();
    let mut batch = [0xAA_u8; 16];
    let mut validity = [0xFF_u8; 1];
    let mut output = ColumnOutput::new(&mut batch).with_validity(&mut validity);
    let progress = reader
        .read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output, 4)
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
        let mut reader = reader_for_raw_chunk(chunk.len(), 4, None);
        reader.shape_mut().nullable = true;
        let mut codecs = Codecs::new();
        let mut batch = [0_u8; 16];
        let mut validity = [0_u8; 1];
        let mut output = ColumnOutput::new(&mut batch).with_validity(&mut validity);
        reader.read(ChunkBytes::new(chunk, 0), &mut codecs, &mut output, 4)
    };

    let out_of_range = make_v2_chunk(&[8, 2], 16);
    assert_eq!(
        read_v2(&out_of_range),
        Err(ReadError::Rle {
            offset: 0,
            source: RleError::ValueOutOfRange { value: 2, max: 1 },
        })
    );

    let truncated = make_v2_chunk(&[0x80], 16);
    assert_eq!(
        read_v2(&truncated),
        Err(ReadError::Rle {
            offset: 0,
            source: RleError::UnexpectedEof,
        })
    );

    let mixed_truncated = make_v2_chunk(&[4, 1, 0x80], 8);
    assert_eq!(
        read_v2(&mixed_truncated),
        Err(ReadError::Rle {
            offset: 0,
            source: RleError::UnexpectedEof,
        })
    );

    // A skip partway into the page does not touch its levels. The read after it finds
    // them malformed while catching up on the skipped rows.
    let mut skip_reader = reader_for_raw_chunk(mixed_truncated.len(), 4, None);
    skip_reader.shape_mut().nullable = true;
    let mut codecs = Codecs::new();
    let skipped = skip_reader
        .skip(ChunkBytes::new(&mixed_truncated, 0), 3)
        .unwrap();
    assert_eq!((skipped.row_count(), skipped.stopped()), (3, Stopped::Done));
    let mut batch = [0_u8; 4];
    let mut validity = [0_u8; 1];
    let mut output = ColumnOutput::new(&mut batch).with_validity(&mut validity);
    assert_eq!(
        skip_reader.read(
            ChunkBytes::new(&mixed_truncated, 0),
            &mut codecs,
            &mut output,
            1
        ),
        Err(ReadError::Rle {
            offset: 0,
            source: RleError::UnexpectedEof,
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
    let mut reader = reader_for_raw_chunk(bad_chunk.len(), 4, Some(Codec::Snappy));
    let mut codecs = Codecs::new();
    let mut batch = [0xAA_u8; 16];
    let mut output = ColumnOutput::new(&mut batch);
    assert_eq!(
        reader.read(ChunkBytes::new(&bad_chunk, 0), &mut codecs, &mut output, 4),
        Err(ReadError::Page {
            offset: 0,
            source: PageError::Checksum {
                expected: bad_crc,
                found: corrupt_found,
            },
        })
    );
    assert_eq!(batch, [0xAA_u8; 16]);
}

#[test]
fn stored_page_crc_requires_full_page_and_checks_after_partial_skip() {
    let plain: Vec<u8> = [10_i32, 20, 30, 40]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let good_crc = crc32fast::hash(&plain);
    let header = v2_page_header(4, 16, 16, false, Some(good_crc));
    let body_start = header.len() as u64;
    let mut chunk = header;
    chunk.extend_from_slice(&plain);

    let mut reader = reader_for_raw_chunk(chunk.len(), 4, None);
    let mut codecs = Codecs::new();
    let mut batch = [0xCC_u8; 8];
    let mut output = ColumnOutput::new(&mut batch);
    let short = &chunk[..header_plus(body_start, 8)];
    let progress = reader
        .read(ChunkBytes::new(short, 0), &mut codecs, &mut output, 2)
        .unwrap();
    assert_eq!(
        (progress.row_count(), progress.stopped()),
        (
            0,
            Stopped::MissingBytes {
                start: body_start,
                end: body_start + 16,
            }
        )
    );
    assert_eq!(batch, [0xCC_u8; 8]);

    let mut output1 = ColumnOutput::new(&mut batch);
    let p1 = reader
        .read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output1, 2)
        .unwrap();
    assert_eq!((p1.row_count(), p1.stopped()), (2, Stopped::Done));
    assert_eq!(&batch, &plain[..8]);
    assert!(reader.page.is_some_and(|page| page.rows_left() == 2));

    let mut batch2 = [0_u8; 8];
    let mut output2 = ColumnOutput::new(&mut batch2);
    let p2 = reader
        .read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output2, 2)
        .unwrap();
    assert_eq!((p2.row_count(), p2.stopped()), (2, Stopped::Done));
    assert_eq!(&batch2, &plain[8..]);
    assert_eq!(reader.page, None);

    let mut bad_prefix = chunk.clone();
    bad_prefix[usize::try_from(body_start).unwrap()] ^= 0x01;
    let expected_found = crc32fast::hash(&bad_prefix[usize::try_from(body_start).unwrap()..]);
    let mut partial_reader = reader_for_raw_chunk(bad_prefix.len(), 4, None);
    let partial_skip = partial_reader
        .skip(ChunkBytes::new(&bad_prefix, 0), 2)
        .unwrap();
    assert_eq!(
        (partial_skip.row_count(), partial_skip.stopped()),
        (2, Stopped::Done)
    );
    let mut tail = [0xBB_u8; 8];
    let mut tail_out = ColumnOutput::new(&mut tail);
    assert_eq!(
        partial_reader.read(
            ChunkBytes::new(&bad_prefix, 0),
            &mut codecs,
            &mut tail_out,
            2
        ),
        Err(ReadError::Page {
            offset: 0,
            source: PageError::Checksum {
                expected: good_crc,
                found: expected_found,
            },
        })
    );
    assert_eq!(tail, [0xBB_u8; 8]);
}

#[test]
fn byte_array_trailing_bytes_in_page_are_rejected() {
    let body = [0_u8; 12];
    let mut chunk = v2_page_header(2, 12, 12, false, None);
    chunk.extend_from_slice(&body);

    let mut reader = reader_for_raw_chunk(chunk.len(), 2, None);
    reader.set_value_form(ValueForm::AsStored(StoredForm::ByteArray));
    let mut codecs = Codecs::new();
    let mut values = [0_u8; 16];
    let mut offsets = [0_u8; 12];
    let mut output = ColumnOutput::new(&mut values).with_offsets(&mut offsets);
    assert_eq!(
        reader.read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output, 2),
        Err(ReadError::Page {
            offset: 0,
            source: PageError::ValuesSize {
                values: 2,
                expected: 8,
                found: 12,
            },
        })
    );
}

#[test]
fn byte_array_32_bit_offset_cap_triggers_output_full() {
    let mut body = Vec::new();
    body.extend_from_slice(&4_u32.to_le_bytes());
    body.extend_from_slice(b"abcd");
    let mut chunk = v2_page_header(1, 8, 8, false, None);
    chunk.extend_from_slice(&body);

    let mut reader = reader_for_raw_chunk(chunk.len(), 1, None);
    reader.set_value_form(ValueForm::AsStored(StoredForm::ByteArray));
    let mut codecs = Codecs::new();
    let mut values = [0_u8; 16];
    let mut offsets = [0_u8; 12];
    let mut output = ColumnOutput {
        values: &mut values,
        offsets: Some(&mut offsets),
        validity: None,
        row_count: 1,
        null_count: 0,
        values_size: (i32::MAX as u64) - 2,
    };
    let progress = reader
        .read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output, 1)
        .unwrap();
    assert_eq!(
        progress,
        Progress {
            row_count: 0,
            null_count: 0,
            stopped: Stopped::OutputFull { needed: 4 },
        }
    );
}

#[test]
fn skipping_through_a_page_in_pieces_never_touches_its_body() {
    // A compressed page whose body is not valid Snappy and does not match its
    // checksum, followed by a good page.
    let garbage = [0xFF_u8; 6];
    let mut chunk = v2_page_header(4, 16, 6, true, Some(1));
    let header_size = chunk.len();
    chunk.extend_from_slice(&garbage);
    let good: Vec<u8> = [5_i32, 6]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    chunk.extend_from_slice(&v2_page_header(2, 8, 8, false, None));
    chunk.extend_from_slice(&good);

    let mut codecs = Codecs::new();
    for pieces in [&[4_u32][..], &[1, 3], &[1, 1, 2], &[3, 1]] {
        let mut reader = reader_for_raw_chunk(chunk.len(), 6, Some(Codec::Snappy));
        for &count in pieces {
            // Only the header of the page being skipped is passed.
            let skipped = reader
                .skip(ChunkBytes::new(&chunk[..header_size], 0), count)
                .unwrap();
            assert_eq!(
                (skipped.row_count(), skipped.stopped()),
                (count, Stopped::Done)
            );
        }
        assert_eq!(reader.scratch, []);
        let mut batch = [0_u8; 8];
        let mut output = ColumnOutput::new(&mut batch);
        let progress = reader
            .read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output, 2)
            .unwrap();
        assert_eq!(
            (progress.row_count(), progress.stopped()),
            (2, Stopped::Done)
        );
        assert_eq!(batch, good.as_slice());
    }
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
    let mut reader = reader_for_raw_chunk(missing_dict.len(), 2, None);
    let mut codecs = Codecs::new();
    let mut batch = [0_u8; 8];
    let mut output = ColumnOutput::new(&mut batch);
    assert_eq!(
        reader.read(
            ChunkBytes::new(&missing_dict, 0),
            &mut codecs,
            &mut output,
            2
        ),
        Err(ReadError::Page {
            offset: 0,
            source: PageError::DictionaryMissing,
        })
    );

    // Two dictionary pages in one chunk -> UnexpectedDictionary.
    let dict_body = 42_i32.to_le_bytes();
    let dict_hdr = dict_page_header(1, 4, 4, 0, None);
    let second_offset = (dict_hdr.len() + dict_body.len()) as u64;
    let mut dup_dict = Vec::new();
    dup_dict.extend_from_slice(&dict_hdr);
    dup_dict.extend_from_slice(&dict_body);
    dup_dict.extend_from_slice(&dict_hdr);
    dup_dict.extend_from_slice(&dict_body);
    let mut dup_reader = reader_for_raw_chunk(dup_dict.len(), 2, None);
    let mut dup_output = ColumnOutput::new(&mut batch);
    assert_eq!(
        dup_reader.read(
            ChunkBytes::new(&dup_dict, 0),
            &mut codecs,
            &mut dup_output,
            2
        ),
        Err(ReadError::Page {
            offset: second_offset,
            source: PageError::UnexpectedDictionary,
        })
    );

    // PLAIN data page in dictionary-codes mode -> DictionaryFallback.
    let mut fallback = Vec::new();
    fallback.extend_from_slice(&dict_hdr);
    fallback.extend_from_slice(&dict_body);
    let plain_offset = fallback.len() as u64;
    fallback.extend_from_slice(&v2_page_header(2, 8, 8, false, None));
    fallback.extend_from_slice(&[0_u8; 8]);
    let mut fallback_reader = reader_for_raw_chunk(fallback.len(), 2, None);
    fallback_reader.dictionary_codes = true;
    let mut dict_buf = [0_u8; 4];
    let mut dict_out = ColumnOutput::new(&mut dict_buf);
    fallback_reader
        .read_dictionary(ChunkBytes::new(&fallback, 0), &mut codecs, &mut dict_out)
        .unwrap();
    let mut codes_buf = [0_u8; 2];
    let mut codes_out = ColumnOutput::new(&mut codes_buf);
    assert_eq!(
        fallback_reader.read(
            ChunkBytes::new(&fallback, 0),
            &mut codecs,
            &mut codes_out,
            2
        ),
        Err(ReadError::Page {
            offset: plain_offset,
            source: PageError::DictionaryFallback,
        })
    );
}

#[test]
fn an_empty_dictionary_of_very_wide_values_allocates_nothing() {
    // A `FIXED_LEN_BYTE_ARRAY` whose schema says 1 MiB a value (as it could say 4 GiB),
    // with a dictionary of no entries and a page that looks one up.
    let width = 1 << 20;
    let mut chunk = dict_page_header(0, 0, 0, 0, None);
    let data_page_offset = chunk.len() as u64;
    chunk.extend_from_slice(&v2_encoded_page_header(&V2HeaderSpec {
        value_count: 1,
        null_count: 0,
        def_levels_size: 0,
        encoding: 8, // RLE_DICTIONARY
        uncompressed_size: 1,
        compressed_size: 1,
        is_compressed: false,
        crc: None,
    }));
    chunk.push(0); // An index bit width of 0: every index is 0.
    let mut reader = reader_for_raw_chunk(chunk.len(), 1, None);
    reader.set_value_form(ValueForm::AsStored(StoredForm::Fixed(
        ValueWidth::new(width).unwrap(),
    )));
    let mut values = vec![0_u8; width as usize];
    let mut output = ColumnOutput::new(&mut values);
    assert_eq!(
        reader.read(
            ChunkBytes::new(&chunk, 0),
            &mut Codecs::new(),
            &mut output,
            1
        ),
        Err(ReadError::Rle {
            offset: data_page_offset,
            source: RleError::ValueOutOfRange { value: 0, max: 0 },
        })
    );
    assert_eq!(reader.dictionary.values_capacity(), 0);
}

#[test]
fn a_compressed_converted_dictionary_is_allocated_only_once_it_decompresses() {
    // A compressed dictionary of 1-byte decimals whose header claims a million
    // entries, 16 MiB once converted, over four stored bytes that are no Snappy
    // block: the read fails before the entries are allocated.
    let entry_count = 1 << 20;
    let mut chunk = dict_page_header(entry_count, entry_count, 4, 0, None);
    chunk.extend_from_slice(&[0xFF; 4]);
    // The dictionary is loaded when a data page is found after it.
    chunk.extend_from_slice(&v2_encoded_page_header(&V2HeaderSpec {
        value_count: 1,
        null_count: 0,
        def_levels_size: 0,
        encoding: 8, // RLE_DICTIONARY
        uncompressed_size: 4,
        compressed_size: 4,
        is_compressed: false,
        crc: None,
    }));
    chunk.extend_from_slice(&[12, 2, 5, 0]);
    let mut reader = reader_for_raw_chunk(chunk.len(), 1, Some(Codec::Snappy));
    reader.set_value_form(ValueForm::Converted(Conversion::DecimalFromFixed {
        stored_width: ValueWidth::new(1).unwrap(),
        output: DecimalWidth::Sixteen,
    }));
    let mut values = [0_u8; 16];
    let mut output = ColumnOutput::new(&mut values);
    let read = reader.read(
        ChunkBytes::new(&chunk, 0),
        &mut Codecs::new(),
        &mut output,
        1,
    );
    assert!(
        matches!(read, Err(ReadError::Page { offset: 0, .. })),
        "{read:?}"
    );
    assert_eq!(reader.dictionary.values_capacity(), 0);
}

#[test]
fn a_converted_dictionary_is_allocated_only_once_its_bytes_are_at_hand() {
    // A dictionary of 1-byte decimals, each 16 bytes once converted: 4,096 entries
    // the header claims and the bytes passed do not hold.
    let entry_count = 4096;
    let header = dict_page_header(entry_count, entry_count, entry_count, 0, None);
    let mut chunk = header.clone();
    chunk.extend((0..entry_count).map(|index| u8::try_from(index % 128).unwrap()));
    chunk.extend_from_slice(&v2_encoded_page_header(&V2HeaderSpec {
        value_count: 1,
        null_count: 0,
        def_levels_size: 0,
        encoding: 8, // RLE_DICTIONARY
        uncompressed_size: 4,
        compressed_size: 4,
        is_compressed: false,
        crc: None,
    }));
    // Bit width 12, then a run of one index 5 in two bytes.
    chunk.extend_from_slice(&[12, 2, 5, 0]);
    let mut reader = reader_for_raw_chunk(chunk.len(), 1, None);
    reader.set_value_form(ValueForm::Converted(Conversion::DecimalFromFixed {
        stored_width: ValueWidth::new(1).unwrap(),
        output: DecimalWidth::Sixteen,
    }));
    let mut values = [0_u8; 16];
    let mut output = ColumnOutput::new(&mut values);
    let progress = reader
        .read(
            ChunkBytes::new(&header, 0),
            &mut Codecs::new(),
            &mut output,
            1,
        )
        .unwrap();
    assert!(matches!(progress.stopped(), Stopped::MissingBytes { .. }));
    assert_eq!(reader.dictionary.values_capacity(), 0);
    // Given the bytes, the entry is read converted: 5 sign-extended.
    let read = reader
        .read(
            ChunkBytes::new(&chunk, 0),
            &mut Codecs::new(),
            &mut output,
            1,
        )
        .unwrap();
    assert_eq!(read.row_count(), 1);
    assert_eq!(i128::from_le_bytes(values), 5);
}

/// A reader of a chunk of `value_count` booleans, `chunk_len` bytes long.
fn boolean_reader(chunk_len: usize, value_count: u64, nullable: bool) -> ColumnReader {
    let mut reader = reader_for_raw_chunk(chunk_len, value_count, None);
    reader.set_value_form(ValueForm::AsStored(StoredForm::Bits));
    reader.shape_mut().nullable = nullable;
    reader
}

/// Reads the one page of `chunk`, `value_count` booleans, in one call, returning the
/// values bitmap and the validity bitmap.
fn read_boolean_page(
    chunk: &[u8],
    value_count: u32,
    nullable: bool,
) -> Result<([u8; 4], [u8; 4]), ReadError> {
    let mut reader = boolean_reader(chunk.len(), u64::from(value_count), nullable);
    let mut values = [0xA5_u8; 4];
    let mut validity = [0xA5_u8; 4];
    let mut output = ColumnOutput::new(&mut values);
    if nullable {
        output = output.with_validity(&mut validity);
    }
    let progress = reader.read(
        ChunkBytes::new(chunk, 0),
        &mut Codecs::new(),
        &mut output,
        value_count,
    )?;
    assert_eq!(
        (progress.row_count(), progress.stopped()),
        (value_count, Stopped::Done)
    );
    assert_eq!(output.values_size(), u64::from(value_count.div_ceil(8)));
    Ok((values, validity))
}

/// A version 2 page of `value_count` required booleans stored as `body`.
fn boolean_v2_page(value_count: i32, body: &[u8]) -> Vec<u8> {
    let size = i32::try_from(body.len()).unwrap();
    let mut chunk = v2_page_header(value_count, size, size, false, None);
    chunk.extend_from_slice(body);
    chunk
}

#[test]
fn a_required_boolean_page_holds_exactly_its_bytes_of_bits() {
    let bits = [0b1010_1010, 0xFF, 0b1111_1011];
    let (values, _) = read_boolean_page(&boolean_v2_page(20, &bits), 20, false).unwrap();
    // The bits past the 20th row in the last byte written are cleared.
    assert_eq!(values, [0b1010_1010, 0xFF, 0b0000_1011, 0xA5]);
    for (body, found) in [(&bits[..2], 2), (&[0, 0, 0, 0][..], 4)] {
        assert_eq!(
            read_boolean_page(&boolean_v2_page(20, body), 20, false),
            Err(ReadError::Page {
                offset: 0,
                source: PageError::ValuesSize {
                    values: 20,
                    expected: 3,
                    found,
                },
            })
        );
    }
}

#[test]
fn a_nullable_boolean_page_holds_no_more_than_its_values_bits() {
    // Ten rows in two bit-packed groups of levels, valid at rows 0, 2, 4, 6, and 8.
    let levels = [5_u8, 0x55, 0x01];
    let page = |values: &[u8]| {
        let size = i32::try_from(levels.len() + values.len()).unwrap();
        let mut chunk = v2_nullable_page_header(10, 5, 3, size, size, false, None);
        chunk.extend_from_slice(&levels);
        chunk.extend_from_slice(values);
        chunk
    };
    // The dense bits 0, 1, 1, 0, 1 go to rows 0, 2, 4, 6, 8; a null row's bit is 0.
    let (values, validity) = read_boolean_page(&page(&[0b1_0110]), 10, true).unwrap();
    assert_eq!(values[..2], [0b0001_0100, 0b0000_0001]);
    assert_eq!(validity[..2], [0x55, 0x01]);
    let size_error = |expected, found| {
        Err(ReadError::Page {
            offset: 0,
            source: PageError::ValuesSize {
                values: 10,
                expected,
                found,
            },
        })
    };
    // A byte past the five values' one is found at the page's last row; more bytes
    // than ten values could take are found before any row is read; and a page with
    // no bytes for its values is truncated.
    assert_eq!(
        read_boolean_page(&page(&[0b1_0110, 0]), 10, true),
        size_error(1, 2)
    );
    assert_eq!(
        read_boolean_page(&page(&[0b1_0110, 0, 0]), 10, true),
        size_error(2, 3)
    );
    assert_eq!(read_boolean_page(&page(&[]), 10, true), size_error(1, 0));
    // An all-null page stores no values.
    let all_null_levels = [20_u8, 0];
    let mut all_null = v2_nullable_page_header(10, 10, 2, 3, 3, false, None);
    all_null.extend_from_slice(&all_null_levels);
    all_null.push(0xFF);
    assert_eq!(
        read_boolean_page(&all_null, 10, true),
        Err(ReadError::Page {
            offset: 0,
            source: PageError::ValuesSize {
                values: 0,
                expected: 0,
                found: 1,
            },
        })
    );
}

#[test]
fn a_dictionary_in_a_boolean_chunk_is_an_error() {
    let mut dictionary = dict_page_header(1, 1, 1, 0, None);
    dictionary.push(1);
    dictionary.extend_from_slice(&boolean_v2_page(8, &[0xFF]));
    let unexpected = ReadError::Page {
        offset: 0,
        source: PageError::UnexpectedDictionary,
    };
    assert_eq!(read_boolean_page(&dictionary, 8, false), Err(unexpected));
    let mut skipper = boolean_reader(dictionary.len(), 8, false);
    assert_eq!(
        skipper.skip(ChunkBytes::new(&dictionary, 0), 8),
        Err(unexpected)
    );

    // A dictionary-encoded data page finds no dictionary, since none can come first.
    let mut encoded = v2_encoded_page_header(&V2HeaderSpec {
        value_count: 8,
        null_count: 0,
        def_levels_size: 0,
        encoding: 8, // RLE_DICTIONARY
        uncompressed_size: 3,
        compressed_size: 3,
        is_compressed: false,
        crc: None,
    });
    encoded.extend_from_slice(&[0, 16, 0]);
    assert_eq!(
        read_boolean_page(&encoded, 8, false),
        Err(ReadError::Page {
            offset: 0,
            source: PageError::DictionaryMissing,
        })
    );
}

#[test]
fn a_bitmap_output_is_capped_at_u32_max_rows() {
    let chunk = boolean_v2_page(8, &[0xFF]);
    let mut reader = boolean_reader(chunk.len(), 8, false);
    let mut values = [0_u8; 4];
    let mut output = ColumnOutput {
        values: &mut values,
        offsets: None,
        validity: None,
        row_count: u32::MAX - 1,
        null_count: 0,
        values_size: 0,
    };
    assert_eq!(
        reader.read(
            ChunkBytes::new(&chunk, 0),
            &mut Codecs::new(),
            &mut output,
            2
        ),
        Err(ReadError::OutputTooSmall {
            needed: (u64::from(u32::MAX) + 1) / 8,
            found: 4,
        })
    );
}

fn header_plus(header_len: u64, extra: usize) -> usize {
    usize::try_from(header_len).unwrap() + extra
}
