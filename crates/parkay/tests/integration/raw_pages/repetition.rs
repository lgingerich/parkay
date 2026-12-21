//! Hand-built raw-page tests for repeated columns: rows spanning V1 pages, a whole page
//! of continuation entries, V1->V2 page boundary closing an open row, `OpenSkip` across
//! V1 pages, V2 header-only whole-page skips, `MissingBytes` mid-row, `BIT_PACKED`
//! repetition levels, and every repeated-column error case.

use parkay::read::column::{
    AncestorOutput, ChunkBytes, Codecs, ColumnOutput, OutputBuffer, OutputState, PageReadError,
    ReadError, ReadOptions, RleError, Stopped,
};

use super::support::{CODEC_SNAPPY, ColumnSpec, Value, dict_page_header, encoded, wrap_raw_chunk};

const PLAIN: i32 = 0;
const RLE: i32 = 3;
const BIT_PACKED: i32 = 4;

/// Encodes `levels` (each `0` or `1`) as a 1-bit RLE/bit-packed hybrid stream with a
/// 4-byte little-endian length prefix (for V1 pages).
fn v1_rle_1bit(levels: &[u8]) -> Vec<u8> {
    let stream = raw_rle_1bit(levels);
    let mut out = Vec::with_capacity(4 + stream.len());
    out.extend_from_slice(&u32::try_from(stream.len()).unwrap().to_le_bytes());
    out.extend_from_slice(&stream);
    out
}

/// Encodes `levels` (each `0` or `1`) as an unprefixed 1-bit RLE/bit-packed hybrid stream
/// (bit-packed groups of 8).
fn raw_rle_1bit(levels: &[u8]) -> Vec<u8> {
    let groups = levels.len().div_ceil(8);
    let mut out = Vec::with_capacity(1 + groups);
    let header = u8::try_from((groups << 1) | 1).unwrap();
    out.push(header);
    for g in 0..groups {
        let mut byte = 0_u8;
        for b in 0..8 {
            if let Some(&lvl) = levels.get(g * 8 + b)
                && lvl != 0
            {
                byte |= 1 << b;
            }
        }
        out.push(byte);
    }
    out
}

/// Encodes 1-bit levels MSB-first as deprecated V1 `BIT_PACKED` (no length prefix).
fn v1_bit_packed_1bit(levels: &[u8]) -> Vec<u8> {
    let mut out = vec![0_u8; levels.len().div_ceil(8)];
    for (i, &lvl) in levels.iter().enumerate() {
        if lvl != 0 {
            out[i / 8] |= 0x80 >> (i % 8);
        }
    }
    out
}

/// Builds a V1 data page header + body for a repeated `INT32` column.
fn v1_repeated_int32_page(
    reps: &[u8],
    defs: &[u8],
    vals: &[i32],
    rep_encoding: i32,
    def_encoding: i32,
) -> Vec<u8> {
    assert_eq!(reps.len(), defs.len());
    let mut body = Vec::new();
    if rep_encoding == RLE {
        body.extend_from_slice(&v1_rle_1bit(reps));
    } else {
        body.extend_from_slice(&v1_bit_packed_1bit(reps));
    }
    if def_encoding == RLE {
        body.extend_from_slice(&v1_rle_1bit(defs));
    } else {
        body.extend_from_slice(&v1_bit_packed_1bit(defs));
    }
    for &v in vals {
        body.extend_from_slice(&v.to_le_bytes());
    }
    let body_len = i32::try_from(body.len()).unwrap();
    let header = encoded(&Value::Struct(vec![
        (1, Value::I32(0)), // DATA_PAGE
        (2, Value::I32(body_len)),
        (3, Value::I32(body_len)),
        (
            5,
            Value::Struct(vec![
                (1, Value::I32(i32::try_from(reps.len()).unwrap())),
                (2, Value::I32(PLAIN)),
                (3, Value::I32(def_encoding)),
                (4, Value::I32(rep_encoding)),
            ]),
        ),
    ]));
    let mut page = header;
    page.extend_from_slice(&body);
    page
}

/// Builds a V2 data page header + body for a repeated `INT32` column.
fn v2_repeated_int32_page(reps: &[u8], defs: &[u8], vals: &[i32], num_rows: i32) -> Vec<u8> {
    assert_eq!(reps.len(), defs.len());
    let rep_bytes = raw_rle_1bit(reps);
    let def_bytes = raw_rle_1bit(defs);
    let mut val_bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        val_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let body_len = i32::try_from(rep_bytes.len() + def_bytes.len() + val_bytes.len()).unwrap();
    let num_nulls = defs.iter().fold(0_i32, |acc, &d| acc + i32::from(d == 0));
    let header = encoded(&Value::Struct(vec![
        (1, Value::I32(3)), // DATA_PAGE_V2
        (2, Value::I32(body_len)),
        (3, Value::I32(body_len)),
        (
            8,
            Value::Struct(vec![
                (1, Value::I32(i32::try_from(reps.len()).unwrap())),
                (2, Value::I32(num_nulls)),
                (3, Value::I32(num_rows)),
                (4, Value::I32(PLAIN)),
                (5, Value::I32(i32::try_from(def_bytes.len()).unwrap())),
                (6, Value::I32(i32::try_from(rep_bytes.len()).unwrap())),
                (7, Value::Bool(false)),
            ]),
        ),
    ]));
    let mut page = header;
    page.extend_from_slice(&rep_bytes);
    page.extend_from_slice(&def_bytes);
    page.extend_from_slice(&val_bytes);
    page
}

/// Schema: `repeated group r0 { required int32 a; }` (`R = 1`, `D_1 = 1`, `def_max = 1`).
const fn repeated_int32_spec() -> ColumnSpec {
    ColumnSpec::int32().repeated_ancestors(1)
}

#[test]
fn single_row_spanning_three_v1_pages_including_all_continuation_middle_page() {
    // Row 0 spans all 3 V1 pages: [10, 20] + [30, 40] + [50]; then Row 1: [60] at end of page 2.
    let mut chunk_bytes = v1_repeated_int32_page(&[0, 1], &[1, 1], &[10, 20], RLE, RLE);
    chunk_bytes.extend_from_slice(&v1_repeated_int32_page(
        &[1, 1],
        &[1, 1],
        &[30, 40],
        RLE,
        RLE,
    ));
    chunk_bytes.extend_from_slice(&v1_repeated_int32_page(
        &[1, 0],
        &[1, 1],
        &[50, 60],
        RLE,
        RLE,
    ));

    let raw = wrap_raw_chunk(&chunk_bytes, 6, repeated_int32_spec());
    let mut reader = raw.reader(ReadOptions::new());
    let mut codecs = Codecs::new();
    let rep_node = raw.ancestor(1).parent().unwrap();

    let mut values = vec![0_u8; 6 * 4];
    let mut offsets = vec![0_u8; 3 * 4];
    {
        let mut ancestors = [AncestorOutput::offsets(rep_node, &mut offsets).unwrap()];
        let mut out = ColumnOutput::new(&mut values).with_ancestors(&mut ancestors);
        let p = reader.read(raw.bytes(), &mut codecs, &mut out, 2).unwrap();
        assert_eq!(p.row_count(), 2);
        assert_eq!(p.stopped(), Stopped::Done);
        assert_eq!(out.slot_count(), 6);
    }
    let got_vals: Vec<i32> = values
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect();
    let got_offsets: Vec<i32> = offsets
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect();
    assert_eq!(got_vals, vec![10, 20, 30, 40, 50, 60]);
    assert_eq!(got_offsets, vec![0, 5, 6]);
}

#[test]
fn v1_page_followed_by_v2_page_closes_open_row_and_v2_whole_skip_is_header_only() {
    // Page 0 (V1): Row 0 = [1, 2]
    // Page 1 (V2): Row 1 = [3], Row 2 = [4] (2 rows, 2 values)
    let mut chunk_bytes = v1_repeated_int32_page(&[0, 1], &[1, 1], &[1, 2], RLE, RLE);
    let page1_start = chunk_bytes.len();
    chunk_bytes.extend_from_slice(&v2_repeated_int32_page(&[0, 0], &[1, 1], &[3, 4], 2));

    let raw = wrap_raw_chunk(&chunk_bytes, 4, repeated_int32_spec());
    let mut reader = raw.reader(ReadOptions::new());
    let mut codecs = Codecs::new();
    let rep_node = raw.ancestor(1).parent().unwrap();

    // Reading 1 row must close Row 0 as soon as Page 1 (V2) header is seen, without
    // consuming Page 1.
    let mut values = vec![0_u8; 4 * 4];
    let mut offsets = vec![0_u8; 2 * 4];
    {
        let mut ancestors = [AncestorOutput::offsets(rep_node, &mut offsets).unwrap()];
        let mut out = ColumnOutput::new(&mut values).with_ancestors(&mut ancestors);
        let p = reader.read(raw.bytes(), &mut codecs, &mut out, 1).unwrap();
        assert_eq!(p.row_count(), 1);
        assert_eq!(p.stopped(), Stopped::Done);
        assert_eq!(out.slot_count(), 2);
    }

    // Now skip the remaining 2 rows using ONLY the V2 page header (pass truncated bytes
    // that stop right after the V2 header, omitting the body!).
    let v2_header_end = super::support::CHUNK_OFFSET as usize + page1_start + 32;
    let header_only = ChunkBytes::new(&raw.file[..v2_header_end.min(raw.file.len())], 0);
    let skipped = reader.skip(header_only, &mut codecs, 2).unwrap();
    assert_eq!(skipped.row_count(), 2);
    assert_eq!(skipped.stopped(), Stopped::Done);
}

#[test]
fn skip_ending_at_v1_page_boundary_defers_open_skip_until_next_read_or_skip() {
    // Page 0 (V1): Row 0 starts with [10, 20]
    // Page 1 (V1): Row 0 continues with [30], then Row 1 = [40], Row 2 = [50]
    let mut chunk_bytes = v1_repeated_int32_page(&[0, 1], &[1, 1], &[10, 20], RLE, RLE);
    let page0_end = super::support::CHUNK_OFFSET as usize + chunk_bytes.len();
    chunk_bytes.extend_from_slice(&v1_repeated_int32_page(
        &[1, 0, 0],
        &[1, 1, 1],
        &[30, 40, 50],
        RLE,
        RLE,
    ));
    let raw = wrap_raw_chunk(&chunk_bytes, 5, repeated_int32_spec());

    // Case A: skip(1) with ONLY Page 0 bytes available -> succeeds without fetching Page 1,
    // then read(2) drains Page 1's continuation entry [30] and reads Row 1=[40], Row 2=[50].
    let mut reader = raw.reader(ReadOptions::new());
    let mut codecs = Codecs::new();
    let page0_only = ChunkBytes::new(&raw.file[..page0_end], 0);
    let s = reader.skip(page0_only, &mut codecs, 1).unwrap();
    assert_eq!(s.row_count(), 1);
    assert_eq!(s.stopped(), Stopped::Done);

    let mut values = vec![0_u8; 2 * 4];
    let mut out = ColumnOutput::new(&mut values);
    let p = reader.read(raw.bytes(), &mut codecs, &mut out, 2).unwrap();
    assert_eq!(p.row_count(), 2);
    assert_eq!(out.slot_count(), 2);
    let got: Vec<i32> = values
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect();
    assert_eq!(got, vec![40, 50]);

    // Case B: skip(1) then skip(1) -> drains continuation [30] and skips Row 1=[40], leaving Row 2=[50].
    let mut reader2 = raw.reader(ReadOptions::new());
    assert_eq!(
        reader2
            .skip(page0_only, &mut codecs, 1)
            .unwrap()
            .row_count(),
        1
    );
    assert_eq!(
        reader2
            .skip(raw.bytes(), &mut codecs, 1)
            .unwrap()
            .row_count(),
        1
    );
    let mut values2 = vec![0_u8; 4];
    let mut out2 = ColumnOutput::new(&mut values2);
    let p2 = reader2
        .read(raw.bytes(), &mut codecs, &mut out2, 1)
        .unwrap();
    assert_eq!(p2.row_count(), 1);
    assert_eq!(i32::from_le_bytes(values2.try_into().unwrap()), 50);
}

#[test]
fn missing_bytes_mid_row_across_v1_pages_resumes_cleanly() {
    let mut chunk_bytes = v1_repeated_int32_page(&[0, 1], &[1, 1], &[7, 8], RLE, RLE);
    let page0_end = super::support::CHUNK_OFFSET as usize + chunk_bytes.len();
    chunk_bytes.extend_from_slice(&v1_repeated_int32_page(&[1], &[1], &[9], RLE, RLE));
    let raw = wrap_raw_chunk(&chunk_bytes, 3, repeated_int32_spec());

    let mut reader = raw.reader(ReadOptions::new());
    let mut codecs = Codecs::new();
    let mut values = vec![0_u8; 3 * 4];
    let mut state = OutputState::default();

    // Feed only Page 0 -> reads [7, 8] with Row 0 still open, stops with MissingBytes.
    {
        let mut out = ColumnOutput::new(&mut values).with_state(state);
        let p = reader
            .read(
                ChunkBytes::new(&raw.file[..page0_end], 0),
                &mut codecs,
                &mut out,
                1,
            )
            .unwrap();
        assert_eq!(p.row_count(), 0);
        assert_eq!(out.slot_count(), 2);
        assert!(matches!(p.stopped(), Stopped::MissingBytes { .. }));
        state = out.state();
    }
    // Now feed the full file -> finishes Row 0 with [9] and closes it at ChunkEnd.
    {
        let mut out = ColumnOutput::new(&mut values).with_state(state);
        let p = reader.read(raw.bytes(), &mut codecs, &mut out, 1).unwrap();
        assert_eq!(p.row_count(), 1);
        assert_eq!(p.stopped(), Stopped::Done);
        assert_eq!(out.slot_count(), 3);
    }
    let got: Vec<i32> = values
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect();
    assert_eq!(got, vec![7, 8, 9]);
}

#[test]
fn deprecated_bit_packed_repetition_levels_in_v1_page() {
    let chunk_bytes = v1_repeated_int32_page(
        &[0, 1, 0, 1, 1],
        &[1, 1, 1, 1, 1],
        &[1, 2, 3, 4, 5],
        BIT_PACKED,
        RLE,
    );
    let raw = wrap_raw_chunk(&chunk_bytes, 5, repeated_int32_spec());
    let mut reader = raw.reader(ReadOptions::new());
    let mut codecs = Codecs::new();
    let rep_node = raw.ancestor(1).parent().unwrap();

    let mut values = vec![0_u8; 5 * 4];
    let mut offsets = vec![0_u8; 3 * 4];
    {
        let mut ancestors = [AncestorOutput::offsets(rep_node, &mut offsets).unwrap()];
        let mut out = ColumnOutput::new(&mut values).with_ancestors(&mut ancestors);
        let p = reader.read(raw.bytes(), &mut codecs, &mut out, 2).unwrap();
        assert_eq!(p.row_count(), 2);
        assert_eq!(out.slot_count(), 5);
    }
    let got_offsets: Vec<i32> = offsets
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect();
    assert_eq!(got_offsets, vec![0, 2, 5]);
}

#[test]
fn repeated_error_cases_first_entry_nonzero_and_out_of_range() {
    // 1. Chunk's very first entry (V1) has rep == 1 (> 0) -> ReadError::LevelsInvalid.
    let bad_v1 = v1_repeated_int32_page(&[1, 0], &[1, 1], &[1, 2], RLE, RLE);
    let raw_v1 = wrap_raw_chunk(&bad_v1, 2, repeated_int32_spec());
    let mut reader = raw_v1.reader(ReadOptions::new());
    let mut codecs = Codecs::new();
    let mut values = vec![0_u8; 8];
    let mut out = ColumnOutput::new(&mut values);
    assert!(matches!(
        reader.read(raw_v1.bytes(), &mut codecs, &mut out, 2),
        Err(ReadError::Page {
            source: PageReadError::LevelsInvalid,
            ..
        })
    ));

    // 2. V2 page's first entry has rep == 1 (> 0) -> ReadError::LevelsInvalid.
    let bad_v2 = v2_repeated_int32_page(&[1, 0], &[1, 1], &[1, 2], 1);
    let raw_v2 = wrap_raw_chunk(&bad_v2, 2, repeated_int32_spec());
    let mut reader_v2 = raw_v2.reader(ReadOptions::new());
    let mut out_v2 = ColumnOutput::new(&mut values);
    assert!(matches!(
        reader_v2.read(raw_v2.bytes(), &mut codecs, &mut out_v2, 2),
        Err(ReadError::Page {
            source: PageReadError::LevelsInvalid,
            ..
        })
    ));

    // 3. Repetition level > R (RLE repeated run of value 2 when R == 1) -> RleError::ValueOutOfRange.
    let mut oob_body = Vec::new();
    let rep_stream = [4_u8, 2]; // RLE repeated run of length 2, value 2 (> 1)
    oob_body.extend_from_slice(&u32::try_from(rep_stream.len()).unwrap().to_le_bytes());
    oob_body.extend_from_slice(&rep_stream);
    oob_body.extend_from_slice(&v1_rle_1bit(&[1, 1]));
    oob_body.extend_from_slice(&1_i32.to_le_bytes());
    oob_body.extend_from_slice(&2_i32.to_le_bytes());
    let len = i32::try_from(oob_body.len()).unwrap();
    let mut bad_oob = encoded(&Value::Struct(vec![
        (1, Value::I32(0)),
        (2, Value::I32(len)),
        (3, Value::I32(len)),
        (
            5,
            Value::Struct(vec![
                (1, Value::I32(2)),
                (2, Value::I32(PLAIN)),
                (3, Value::I32(RLE)),
                (4, Value::I32(RLE)),
            ]),
        ),
    ]));
    bad_oob.extend_from_slice(&oob_body);
    let raw_oob = wrap_raw_chunk(&bad_oob, 2, repeated_int32_spec());
    let mut reader_oob = raw_oob.reader(ReadOptions::new());
    let mut out_oob = ColumnOutput::new(&mut values);
    assert!(matches!(
        reader_oob.read(raw_oob.bytes(), &mut codecs, &mut out_oob, 2),
        Err(ReadError::Page {
            source: PageReadError::Rle(RleError::ValueOutOfRange { value: 2, max: 1 }),
            ..
        })
    ));
}

/// Parquet `Encoding::RLE_DICTIONARY` code in `parquet.thrift`.
const RLE_DICTIONARY: i32 = 8;

/// Builds a compressed V2 repeated data page with caller-supplied encoded values bytes,
/// uncompressed values size, encoding, and optional CRC-32.
fn v2_compressed_repeated_page(
    reps: &[u8],
    defs: &[u8],
    compressed_values: &[u8],
    uncompressed_values_size: usize,
    encoding: i32,
    num_rows: i32,
    crc: Option<i32>,
) -> Vec<u8> {
    assert_eq!(reps.len(), defs.len());
    let rep_bytes = raw_rle_1bit(reps);
    let def_bytes = raw_rle_1bit(defs);
    let uncompressed_size =
        i32::try_from(rep_bytes.len() + def_bytes.len() + uncompressed_values_size).unwrap();
    let compressed_size =
        i32::try_from(rep_bytes.len() + def_bytes.len() + compressed_values.len()).unwrap();
    let num_nulls = defs.iter().fold(0_i32, |acc, &d| acc + i32::from(d == 0));
    let mut header_fields = vec![
        (1, Value::I32(3)), // DATA_PAGE_V2
        (2, Value::I32(uncompressed_size)),
        (3, Value::I32(compressed_size)),
    ];
    if let Some(crc) = crc {
        header_fields.push((4, Value::I32(crc)));
    }
    header_fields.push((
        8,
        Value::Struct(vec![
            (1, Value::I32(i32::try_from(reps.len()).unwrap())),
            (2, Value::I32(num_nulls)),
            (3, Value::I32(num_rows)),
            (4, Value::I32(encoding)),
            (5, Value::I32(i32::try_from(def_bytes.len()).unwrap())),
            (6, Value::I32(i32::try_from(rep_bytes.len()).unwrap())),
            (7, Value::Bool(true)),
        ]),
    ));
    let mut page = encoded(&Value::Struct(header_fields));
    page.extend_from_slice(&rep_bytes);
    page.extend_from_slice(&def_bytes);
    page.extend_from_slice(compressed_values);
    page
}

#[test]
fn v2_compressed_partial_skip_does_not_decompress_values_or_load_dictionary() {
    // Corrupt Snappy dictionary page: loading it would fail decompression.
    let corrupt_dict_body = [0xFF_u8, 0xFF, 0xFF, 0xFF];
    let mut chunk_bytes = dict_page_header(
        4,
        16,
        i32::try_from(corrupt_dict_body.len()).unwrap(),
        PLAIN,
        None,
    );
    chunk_bytes.extend_from_slice(&corrupt_dict_body);

    // Compressed V2 repeated page with 3 rows: [a, b], [c], [d, e], corrupt Snappy values,
    // and a bogus CRC-32.
    let corrupt_values = [0xFF_u8, 0xFE, 0xFD, 0xFC];
    chunk_bytes.extend_from_slice(&v2_compressed_repeated_page(
        &[0, 1, 0, 0, 1],
        &[1, 1, 1, 1, 1],
        &corrupt_values,
        16,
        RLE_DICTIONARY,
        3,
        Some(0x1234_5678),
    ));

    let raw = wrap_raw_chunk(&chunk_bytes, 5, repeated_int32_spec().codec(CODEC_SNAPPY));
    let mut reader = raw.reader(ReadOptions::new().with_verify_checksums(true));
    let mut codecs = Codecs::new();

    // Consecutive partial skips walk only the uncompressed repetition levels, without
    // loading the corrupt dictionary, verifying CRC, or decompressing the corrupt values.
    for _ in 0..3 {
        let p = reader.skip(raw.bytes(), &mut codecs, 1).unwrap();
        assert_eq!(p.row_count(), 1);
        assert_eq!(p.stopped(), Stopped::Done);
    }
    let end = reader.skip(raw.bytes(), &mut codecs, 1).unwrap();
    assert_eq!(end.row_count(), 0);
    assert_eq!(end.stopped(), Stopped::ChunkEnd);
}

#[test]
fn v2_compressed_partial_skip_then_read_loads_dictionary_verifies_crc_and_decodes_remainder() {
    // Valid Snappy-compressed dictionary: [100, 200, 300, 400].
    let dict_plain: Vec<u8> = [100_i32, 200, 300, 400]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let dict_compressed = snap::raw::Encoder::new().compress_vec(&dict_plain).unwrap();
    let mut dict_page = dict_page_header(
        4,
        i32::try_from(dict_plain.len()).unwrap(),
        i32::try_from(dict_compressed.len()).unwrap(),
        PLAIN,
        None,
    );
    dict_page.extend_from_slice(&dict_compressed);

    // 4 rows: Row 0 = [100, 200], Row 1 = [], Row 2 = [300], Row 3 = [400, 100].
    // Entries: 6 total, 5 non-null values with dictionary indices [0, 1, 2, 3, 0].
    let reps = [0_u8, 1, 0, 0, 0, 1];
    let defs = [1_u8, 1, 0, 1, 1, 1];
    // RLE_DICTIONARY values: bit_width = 2, bit-packed group of 8 values [0, 1, 2, 3, 0, 0, 0, 0].
    // Packed 2-bit LSB-first: byte0 = 0 | (1<<2) | (2<<4) | (3<<6) = 0xE4, byte1 = 0x00.
    let dict_indices = [2_u8, 0x03, 0xE4, 0x00];
    let compressed_values = snap::raw::Encoder::new()
        .compress_vec(&dict_indices)
        .unwrap();

    // Compute exact CRC-32 over the stored V2 body (rep || def || compressed_values).
    let mut stored_body = Vec::new();
    stored_body.extend_from_slice(&raw_rle_1bit(&reps));
    stored_body.extend_from_slice(&raw_rle_1bit(&defs));
    stored_body.extend_from_slice(&compressed_values);
    let good_crc = crc32fast::hash(&stored_body).cast_signed();

    let mut chunk_bytes = dict_page.clone();
    chunk_bytes.extend_from_slice(&v2_compressed_repeated_page(
        &reps,
        &defs,
        &compressed_values,
        dict_indices.len(),
        RLE_DICTIONARY,
        4,
        Some(good_crc),
    ));

    let raw = wrap_raw_chunk(&chunk_bytes, 6, repeated_int32_spec().codec(CODEC_SNAPPY));
    let mut reader = raw.reader(ReadOptions::new().with_verify_checksums(true));
    let mut codecs = Codecs::new();

    // Two consecutive partial skips: Row 0 ([100, 200]) then Row 1 ([]).
    let p0 = reader.skip(raw.bytes(), &mut codecs, 1).unwrap();
    assert_eq!(p0.row_count(), 1);
    assert_eq!(p0.stopped(), Stopped::Done);
    let p1 = reader.skip(raw.bytes(), &mut codecs, 1).unwrap();
    assert_eq!(p1.row_count(), 1);
    assert_eq!(p1.stopped(), Stopped::Done);

    // Read remaining 2 rows: Row 2 ([300]) and Row 3 ([400, 100]).
    let rep_node = raw.ancestor(1).parent().unwrap();
    let mut values = vec![0_u8; 4 * 4];
    let mut offsets = vec![0_u8; 3 * 4];
    let leaf_count = {
        let mut ancestors = [AncestorOutput::offsets(rep_node, &mut offsets).unwrap()];
        let mut out = ColumnOutput::new(&mut values).with_ancestors(&mut ancestors);
        let p2 = reader.read(raw.bytes(), &mut codecs, &mut out, 2).unwrap();
        assert_eq!(p2.row_count(), 2);
        assert_eq!(p2.stopped(), Stopped::Done);
        assert_eq!(out.slot_count(), 3);
        out.slot_count()
    };

    let decoded_vals: Vec<i32> = values[..leaf_count as usize * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect();
    assert_eq!(decoded_vals, vec![300, 400, 100]);
    let decoded_offsets: Vec<i32> = offsets
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect();
    assert_eq!(decoded_offsets, vec![0, 1, 3]);

    // Same page with a corrupted CRC-32: partial skip succeeds lazily, then read fails
    // checksum verification.
    let mut bad_crc_chunk = dict_page;
    bad_crc_chunk.extend_from_slice(&v2_compressed_repeated_page(
        &reps,
        &defs,
        &compressed_values,
        dict_indices.len(),
        RLE_DICTIONARY,
        4,
        Some(good_crc ^ 1),
    ));
    let bad_raw = wrap_raw_chunk(&bad_crc_chunk, 6, repeated_int32_spec().codec(CODEC_SNAPPY));
    let mut bad_reader = bad_raw.reader(ReadOptions::new().with_verify_checksums(true));
    assert_eq!(
        bad_reader
            .skip(bad_raw.bytes(), &mut codecs, 1)
            .unwrap()
            .row_count(),
        1
    );
    let mut bad_out = ColumnOutput::new(&mut values);
    assert!(matches!(
        bad_reader.read(bad_raw.bytes(), &mut codecs, &mut bad_out, 3),
        Err(ReadError::Page {
            source: PageReadError::Framing(parkay::read::column::PageError::Checksum { .. }),
            ..
        })
    ));
}

#[test]
fn skip_before_read_dictionary_in_dictionary_codes_mode_on_compressed_v1_repeated_page() {
    // Compressed dictionary: [100, 200, 300].
    let dict_plain: Vec<u8> = [100_i32, 200, 300]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let dict_compressed = snap::raw::Encoder::new().compress_vec(&dict_plain).unwrap();
    let mut chunk_bytes = dict_page_header(
        3,
        i32::try_from(dict_plain.len()).unwrap(),
        i32::try_from(dict_compressed.len()).unwrap(),
        PLAIN,
        None,
    );
    chunk_bytes.extend_from_slice(&dict_compressed);

    // Compressed V1 repeated dictionary-encoded page:
    // Row 0 = [code 0, code 1], Row 1 = [code 2] -> reps [0, 1, 0], defs [1, 1, 1].
    let mut v1_uncompressed = Vec::new();
    v1_uncompressed.extend_from_slice(&v1_rle_1bit(&[0, 1, 0]));
    v1_uncompressed.extend_from_slice(&v1_rle_1bit(&[1, 1, 1]));
    // bit_width = 2, bit-packed group of 8 values [0, 1, 2, 0, ...]: 0 | (1<<2) | (2<<4) = 0x24.
    v1_uncompressed.extend_from_slice(&[2_u8, 0x03, 0x24, 0x00]);
    let v1_compressed = snap::raw::Encoder::new()
        .compress_vec(&v1_uncompressed)
        .unwrap();
    let v1_header = encoded(&Value::Struct(vec![
        (1, Value::I32(0)), // DATA_PAGE
        (2, Value::I32(i32::try_from(v1_uncompressed.len()).unwrap())),
        (3, Value::I32(i32::try_from(v1_compressed.len()).unwrap())),
        (
            5,
            Value::Struct(vec![
                (1, Value::I32(3)),
                (2, Value::I32(8)), // RLE_DICTIONARY
                (3, Value::I32(RLE)),
                (4, Value::I32(RLE)),
            ]),
        ),
    ]));
    chunk_bytes.extend_from_slice(&v1_header);
    chunk_bytes.extend_from_slice(&v1_compressed);

    let spec = repeated_int32_spec()
        .codec(CODEC_SNAPPY)
        .all_dictionary(true);
    let raw = wrap_raw_chunk(&chunk_bytes, 3, spec);
    let mut reader = raw.reader(ReadOptions::new().with_dictionary_codes(true));
    assert!(reader.is_dictionary_codes());
    let mut codecs = Codecs::new();

    // Skipping a compressed V1 repeated page before reading the dictionary must return
    // `DictionaryNotRead` rather than decompressing into `scratch`.
    assert_eq!(
        reader.skip(raw.bytes(), &mut codecs, 1),
        Err(ReadError::DictionaryNotRead)
    );

    // Reading the dictionary afterwards succeeds without any `scratch` corruption.
    let mut dict_out_buf = vec![0_u8; 3 * 4];
    let mut dict_out = ColumnOutput::new(&mut dict_out_buf);
    let dict_progress = reader
        .read_dictionary(raw.bytes(), &mut codecs, &mut dict_out)
        .unwrap();
    assert_eq!(dict_progress.row_count(), 3);
    assert_eq!(dict_progress.stopped(), Stopped::Done);
    assert_eq!(dict_out_buf, dict_plain);
    assert_eq!(
        reader.dictionary_code_width(),
        Some(parkay::read::column::DictionaryCodeWidth::U8)
    );

    // Now skipping Row 0 and reading Row 1 yields code 2 cleanly.
    let skipped = reader.skip(raw.bytes(), &mut codecs, 1).unwrap();
    assert_eq!(skipped.row_count(), 1);
    assert_eq!(skipped.stopped(), Stopped::Done);

    let mut dict_codes = [0_u8; 4];
    let mut out = ColumnOutput::new(&mut dict_codes);
    let progress = reader.read(raw.bytes(), &mut codecs, &mut out, 1).unwrap();
    assert_eq!(progress.row_count(), 1);
    assert_eq!(out.slot_count(), 1);
    assert_eq!(dict_codes[0], 2);
}

#[test]
fn v2_open_read_abandoned_by_skip_closes_row_at_v2_page_end() {
    // Page 0 (V2): Row 0 = [10, 20] (complete row, ends at V2 page boundary).
    // Page 1 (V1, corrupt): starts with continuation `rep = 1`, which cannot continue a
    // row from a V2 page.
    let mut chunk_bytes = v2_repeated_int32_page(&[0, 1], &[1, 1], &[10, 20], 1);
    chunk_bytes.extend_from_slice(&v1_repeated_int32_page(
        &[1, 0],
        &[1, 1],
        &[30, 40],
        RLE,
        RLE,
    ));

    let raw = wrap_raw_chunk(&chunk_bytes, 4, repeated_int32_spec());
    let mut reader = raw.reader(ReadOptions::new());
    let mut codecs = Codecs::new();

    // Pause mid-row inside the V2 page on `OutputFull` (only 1 slot of room).
    let mut values = [0_u8; 4];
    let mut out = ColumnOutput::new(&mut values);
    let progress = reader.read(raw.bytes(), &mut codecs, &mut out, 1).unwrap();
    assert_eq!(progress.row_count(), 0);
    assert_eq!(out.slot_count(), 1);
    assert!(matches!(
        progress.stopped(),
        Stopped::OutputFull {
            buffer: OutputBuffer::Values,
            ..
        }
    ));

    // Abandon the open row with `skip(1)`. Draining the rest of the V2 page must close
    // the row so the corrupt V1 page starting with `rep > 0` is rejected.
    let err = reader.skip(raw.bytes(), &mut codecs, 1).unwrap_err();
    assert!(
        matches!(
            err,
            ReadError::Page {
                source: PageReadError::LevelsInvalid,
                ..
            }
        ),
        "expected LevelsInvalid, got {err:?}"
    );
}

#[test]
fn restoring_state_onto_too_short_validity_bitmap_returns_error_not_panic() {
    // Nullable repeated leaf (`repeated group r0 { optional int32 a; }` -> R=1, D_1=1, def_max=2).
    // Passing `raw.ancestor(2)` as an `AncestorOutput::validity` gives a depth-1 (non-row-indexed)
    // validity ancestor so we test both leaf validity and nested ancestor validity restored with
    // non-byte-aligned `slot_count` onto an empty bitmap.
    let spec = ColumnSpec::int32().nullable(true).repeated_ancestors(1);
    // 2 rows, 3 entries total: rep [0, 1, 0], def [2, 2, 2], vals [10, 20, 30].
    let mut body = Vec::new();
    body.extend_from_slice(&v1_rle_1bit(&[0, 1, 0]));
    // def: repeated run of 3 values of 2 -> header (3 << 1) = 6, value 2 (1 byte for 2-bit).
    let def_stream = [6_u8, 2];
    body.extend_from_slice(&u32::try_from(def_stream.len()).unwrap().to_le_bytes());
    body.extend_from_slice(&def_stream);
    for v in [10_i32, 20, 30] {
        body.extend_from_slice(&v.to_le_bytes());
    }
    let body_len = i32::try_from(body.len()).unwrap();
    let header = encoded(&Value::Struct(vec![
        (1, Value::I32(0)),
        (2, Value::I32(body_len)),
        (3, Value::I32(body_len)),
        (
            5,
            Value::Struct(vec![
                (1, Value::I32(3)),
                (2, Value::I32(PLAIN)),
                (3, Value::I32(RLE)),
                (4, Value::I32(RLE)),
            ]),
        ),
    ]));
    let mut chunk_bytes = header;
    chunk_bytes.extend_from_slice(&body);

    let raw = wrap_raw_chunk(&chunk_bytes, 3, spec);
    let mut reader = raw.reader(ReadOptions::new());
    let mut codecs = Codecs::new();
    let nested_validity_node = raw.ancestor(2);

    // First read 1 slot (stopping on OutputFull with `slot_count == 1`, non-byte-aligned).
    let mut values = [0_u8; 4];
    let mut leaf_validity = [0_u8; 1];
    let mut anc_validity = [0_u8; 1];
    let (saved_out, saved_anc) = {
        let mut ancestors = [AncestorOutput::validity(
            nested_validity_node,
            &mut anc_validity,
        )];
        let mut out = ColumnOutput::new(&mut values)
            .with_validity(&mut leaf_validity)
            .with_ancestors(&mut ancestors);
        let p = reader.read(raw.bytes(), &mut codecs, &mut out, 2).unwrap();
        assert!(matches!(p.stopped(), Stopped::OutputFull { .. }));
        assert_eq!(out.slot_count(), 1);
        assert_eq!(out.ancestors()[0].slot_count(), 1);
        (out.state(), out.ancestors()[0].state())
    };

    // Case 1: Restore `saved_out` onto an empty leaf validity bitmap -> `ValidityTooSmall`.
    let mut values2 = [0_u8; 16];
    let mut empty_leaf_val = [];
    let mut anc_val2 = [0_u8; 4];
    {
        let mut ancestors =
            [AncestorOutput::validity(nested_validity_node, &mut anc_val2).with_state(saved_anc)];
        let mut out = ColumnOutput::new(&mut values2)
            .with_validity(&mut empty_leaf_val)
            .with_ancestors(&mut ancestors)
            .with_state(saved_out);
        assert_eq!(
            reader.read(raw.bytes(), &mut codecs, &mut out, 2),
            Err(ReadError::ValidityTooSmall {
                needed: 1,
                found: 0,
            })
        );
    }

    // Case 2: Restore `saved_anc` onto an empty nested ancestor validity bitmap -> `AncestorTooSmall`.
    let mut leaf_val2 = [0_u8; 4];
    let mut empty_anc_val = [];
    {
        let mut ancestors = [
            AncestorOutput::validity(nested_validity_node, &mut empty_anc_val)
                .with_state(saved_anc),
        ];
        let mut out = ColumnOutput::new(&mut values2)
            .with_validity(&mut leaf_val2)
            .with_ancestors(&mut ancestors)
            .with_state(saved_out);
        assert_eq!(
            reader.read(raw.bytes(), &mut codecs, &mut out, 2),
            Err(ReadError::AncestorTooSmall {
                index: 0,
                needed: 1,
                found: 0,
            })
        );
    }
}

#[test]
fn malformed_v1_page_with_nonzero_rep_after_v2_page_is_rejected() {
    // Page 0 (V2): Row 0 = [10, 20] (ends on row boundary).
    // Page 1 (V1, malformed): starts with rep=1 even though no row can be open after V2.
    let mut chunk_bytes = v2_repeated_int32_page(&[0, 1], &[1, 1], &[10, 20], 1);
    let page1_offset = super::support::CHUNK_OFFSET + chunk_bytes.len() as u64;
    chunk_bytes.extend_from_slice(&v1_repeated_int32_page(
        &[1, 0],
        &[1, 1],
        &[30, 40],
        RLE,
        RLE,
    ));

    let raw = wrap_raw_chunk(&chunk_bytes, 4, repeated_int32_spec());
    let mut codecs = Codecs::new();

    // `read` across the V2 -> malformed V1 boundary must reject Page 1 with `LevelsInvalid`.
    let mut reader = raw.reader(ReadOptions::new());
    let mut values = vec![0_u8; 4 * 4];
    let mut out = ColumnOutput::new(&mut values);
    assert_eq!(
        reader.read(raw.bytes(), &mut codecs, &mut out, 2),
        Err(ReadError::Page {
            offset: page1_offset,
            source: PageReadError::LevelsInvalid,
        })
    );

    // `skip` across the V2 -> malformed V1 boundary must also reject Page 1 with `LevelsInvalid`.
    let mut skipper = raw.reader(ReadOptions::new());
    assert_eq!(
        skipper.skip(raw.bytes(), &mut codecs, 2),
        Err(ReadError::Page {
            offset: page1_offset,
            source: PageReadError::LevelsInvalid,
        })
    );
}

#[test]
fn empty_and_null_repeated_byte_array_lists_require_leading_leaf_offset() {
    // Repeated BYTE_ARRAY page with 2 rows: Row 0 = [], Row 1 = [] (reps [0, 0], defs [0, 0],
    // 0 leaf slots, 0 value bytes).
    let rep_bytes = raw_rle_1bit(&[0, 0]);
    let def_bytes = raw_rle_1bit(&[0, 0]);
    let body_len = i32::try_from(rep_bytes.len() + def_bytes.len()).unwrap();
    let mut page = encoded(&Value::Struct(vec![
        (1, Value::I32(3)), // DATA_PAGE_V2
        (2, Value::I32(body_len)),
        (3, Value::I32(body_len)),
        (
            8,
            Value::Struct(vec![
                (1, Value::I32(2)), // num_values
                (2, Value::I32(2)), // num_nulls
                (3, Value::I32(2)), // num_rows
                (4, Value::I32(PLAIN)),
                (5, Value::I32(i32::try_from(def_bytes.len()).unwrap())),
                (6, Value::I32(i32::try_from(rep_bytes.len()).unwrap())),
                (7, Value::Bool(false)),
            ]),
        ),
    ]));
    page.extend_from_slice(&rep_bytes);
    page.extend_from_slice(&def_bytes);

    let spec = ColumnSpec {
        physical_type: 6, // BYTE_ARRAY
        ..repeated_int32_spec()
    };
    let raw = wrap_raw_chunk(&page, 2, spec);
    let mut reader = raw.reader(ReadOptions::new());
    let mut codecs = Codecs::new();

    // Reading into a < 4-byte leaf `offsets` buffer must stop with `OutputFull` for
    // `OutputBuffer::Offsets` even though no leaf slots are opened.
    for short_len in [0_usize, 3] {
        let mut values = Vec::new();
        let mut short_offsets = vec![0xFF_u8; short_len];
        let mut out = ColumnOutput::new(&mut values).with_offsets(&mut short_offsets);
        let progress = reader.read(raw.bytes(), &mut codecs, &mut out, 2).unwrap();
        assert_eq!(progress.row_count(), 0);
        assert!(matches!(
            progress.stopped(),
            Stopped::OutputFull {
                buffer: OutputBuffer::Offsets,
                needed,
            } if needed >= 4
        ));
    }

    // With a 4-byte leaf `offsets` buffer, the leading 0 is written and both empty rows succeed.
    let mut values = Vec::new();
    let mut offsets = vec![0xFF_u8; 4];
    let mut out = ColumnOutput::new(&mut values).with_offsets(&mut offsets);
    let progress = reader.read(raw.bytes(), &mut codecs, &mut out, 2).unwrap();
    assert_eq!(progress.row_count(), 2);
    assert_eq!(progress.stopped(), Stopped::Done);
    assert_eq!(out.slot_count(), 0);
    assert_eq!(offsets, 0_i32.to_le_bytes());
}

#[test]
fn skip_after_mid_row_output_full_discards_open_row_and_skips_next() {
    // Single V1 page: Row 0 = [10, 20, 30], Row 1 = [40], Row 2 = [50].
    let chunk_bytes = v1_repeated_int32_page(
        &[0, 1, 1, 0, 0],
        &[1, 1, 1, 1, 1],
        &[10, 20, 30, 40, 50],
        RLE,
        RLE,
    );
    let raw = wrap_raw_chunk(&chunk_bytes, 5, repeated_int32_spec());
    let mut reader = raw.reader(ReadOptions::new());
    let mut codecs = Codecs::new();

    // Read Row 0 into a 1-slot buffer -> pauses mid-row (`RowState::OpenRead`) on OutputFull.
    let mut values = [0_u8; 4];
    let mut out = ColumnOutput::new(&mut values);
    let first = reader.read(raw.bytes(), &mut codecs, &mut out, 1).unwrap();
    assert_eq!(first.row_count(), 0);
    assert_eq!(out.slot_count(), 1);
    assert!(matches!(
        first.stopped(),
        Stopped::OutputFull {
            buffer: OutputBuffer::Values,
            ..
        }
    ));

    // Calling `skip(1)` discards Row 0's remaining entries [20, 30] and skips Row 1 ([40]).
    let skipped = reader.skip(raw.bytes(), &mut codecs, 1).unwrap();
    assert_eq!(skipped.row_count(), 1);
    assert_eq!(skipped.stopped(), Stopped::Done);

    // Next `read(1)` decodes Row 2 ([50]).
    let mut values2 = [0_u8; 4];
    let mut out2 = ColumnOutput::new(&mut values2);
    let last = reader.read(raw.bytes(), &mut codecs, &mut out2, 1).unwrap();
    assert_eq!(last.row_count(), 1);
    assert_eq!(last.stopped(), Stopped::Done);
    assert_eq!(i32::from_le_bytes(values2), 50);
}

#[test]
fn skip_before_read_dictionary_on_compressed_v1_plain_fallback_does_not_touch_scratch() {
    // Untrusted repeated compressed chunk whose footer claims all-dictionary
    // (`dictionary_codes == true`), with Page 0 = compressed Dictionary and Page 1 =
    // compressed V1 PLAIN data page.
    let dict_plain: Vec<u8> = [100_i32, 200, 300]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let dict_compressed = snap::raw::Encoder::new().compress_vec(&dict_plain).unwrap();
    let mut chunk_bytes = dict_page_header(
        3,
        i32::try_from(dict_plain.len()).unwrap(),
        i32::try_from(dict_compressed.len()).unwrap(),
        PLAIN,
        None,
    );
    chunk_bytes.extend_from_slice(&dict_compressed);

    let page1_offset = super::support::CHUNK_OFFSET + chunk_bytes.len() as u64;
    let mut v1_uncompressed = Vec::new();
    v1_uncompressed.extend_from_slice(&v1_rle_1bit(&[0, 1, 0]));
    v1_uncompressed.extend_from_slice(&v1_rle_1bit(&[1, 1, 1]));
    for v in [10_i32, 20, 30] {
        v1_uncompressed.extend_from_slice(&v.to_le_bytes());
    }
    let v1_compressed = snap::raw::Encoder::new()
        .compress_vec(&v1_uncompressed)
        .unwrap();
    let v1_header = encoded(&Value::Struct(vec![
        (1, Value::I32(0)), // DATA_PAGE
        (2, Value::I32(i32::try_from(v1_uncompressed.len()).unwrap())),
        (3, Value::I32(i32::try_from(v1_compressed.len()).unwrap())),
        (
            5,
            Value::Struct(vec![
                (1, Value::I32(3)),
                (2, Value::I32(PLAIN)),
                (3, Value::I32(RLE)),
                (4, Value::I32(RLE)),
            ]),
        ),
    ]));
    chunk_bytes.extend_from_slice(&v1_header);
    chunk_bytes.extend_from_slice(&v1_compressed);

    let spec = repeated_int32_spec()
        .codec(CODEC_SNAPPY)
        .all_dictionary(true);
    let raw = wrap_raw_chunk(&chunk_bytes, 3, spec);
    let mut reader = raw.reader(ReadOptions::new().with_dictionary_codes(true));
    assert!(reader.is_dictionary_codes());
    let mut codecs = Codecs::new();

    // `skip(1)` before `read_dictionary()` must reject the PLAIN fallback page without
    // decompressing it into `scratch`.
    assert_eq!(
        reader.skip(raw.bytes(), &mut codecs, 1),
        Err(ReadError::Page {
            offset: page1_offset,
            source: PageReadError::DictionaryFallback,
        })
    );

    // Calling `read_dictionary()` afterwards must still succeed without panicking on
    // `scratch` aliasing or reading corrupted bytes.
    let mut dict_out_buf = vec![0_u8; 3 * 4];
    let mut dict_out = ColumnOutput::new(&mut dict_out_buf);
    let dict_progress = reader
        .read_dictionary(raw.bytes(), &mut codecs, &mut dict_out)
        .unwrap();
    assert_eq!(dict_progress.row_count(), 3);
    assert_eq!(dict_progress.stopped(), Stopped::Done);
    assert_eq!(dict_out_buf, dict_plain);
}

#[test]
fn skip_during_paused_read_dictionary_in_dictionary_codes_mode_preserves_scratch() {
    // Compressed BYTE_ARRAY dictionary: ["alpha", "bravo", "charlie"].
    let entries: [&[u8]; 3] = [b"alpha", b"bravo", b"charlie"];
    let mut dict_plain = Vec::new();
    for entry in entries {
        dict_plain.extend_from_slice(&u32::try_from(entry.len()).unwrap().to_le_bytes());
        dict_plain.extend_from_slice(entry);
    }
    let dict_compressed = snap::raw::Encoder::new().compress_vec(&dict_plain).unwrap();
    let mut chunk_bytes = dict_page_header(
        3,
        i32::try_from(dict_plain.len()).unwrap(),
        i32::try_from(dict_compressed.len()).unwrap(),
        PLAIN,
        None,
    );
    chunk_bytes.extend_from_slice(&dict_compressed);

    // Compressed V1 repeated RLE_DICTIONARY data page:
    // Row 0 = [code 0, code 1], Row 1 = [code 2].
    let mut v1_uncompressed = Vec::new();
    v1_uncompressed.extend_from_slice(&v1_rle_1bit(&[0, 1, 0]));
    v1_uncompressed.extend_from_slice(&v1_rle_1bit(&[1, 1, 1]));
    v1_uncompressed.extend_from_slice(&[2_u8, 0x03, 0x24, 0x00]);
    let v1_compressed = snap::raw::Encoder::new()
        .compress_vec(&v1_uncompressed)
        .unwrap();
    let v1_header = encoded(&Value::Struct(vec![
        (1, Value::I32(0)), // DATA_PAGE
        (2, Value::I32(i32::try_from(v1_uncompressed.len()).unwrap())),
        (3, Value::I32(i32::try_from(v1_compressed.len()).unwrap())),
        (
            5,
            Value::Struct(vec![
                (1, Value::I32(3)),
                (2, Value::I32(8)), // RLE_DICTIONARY
                (3, Value::I32(RLE)),
                (4, Value::I32(RLE)),
            ]),
        ),
    ]));
    chunk_bytes.extend_from_slice(&v1_header);
    chunk_bytes.extend_from_slice(&v1_compressed);

    let spec = ColumnSpec {
        physical_type: 6, // BYTE_ARRAY
        ..repeated_int32_spec()
    }
    .codec(CODEC_SNAPPY)
    .all_dictionary(true);
    let raw = wrap_raw_chunk(&chunk_bytes, 3, spec);
    let mut reader = raw.reader(ReadOptions::new().with_dictionary_codes(true));
    assert!(reader.is_dictionary_codes());
    let mut codecs = Codecs::new();

    // Start `read_dictionary()` with a 6-byte values buffer: fits "alpha" (5 bytes), then
    // pauses with `OutputFull` while the decompressed dictionary remains in `scratch`.
    let mut vals1 = vec![0_u8; 6];
    let mut offs1 = vec![0_u8; 4 * 4];
    let first = {
        let mut out1 = ColumnOutput::new(&mut vals1).with_offsets(&mut offs1);
        reader
            .read_dictionary(raw.bytes(), &mut codecs, &mut out1)
            .unwrap()
    };
    assert_eq!(first.row_count(), 1);
    assert!(matches!(
        first.stopped(),
        Stopped::OutputFull {
            buffer: OutputBuffer::Values,
            ..
        }
    ));
    assert_eq!(&vals1[..5], b"alpha");

    // Calling `skip(1)` while the dictionary is paused in `scratch` must return
    // `DictionaryNotRead` without overwriting `scratch`.
    assert_eq!(
        reader.skip(raw.bytes(), &mut codecs, 1),
        Err(ReadError::DictionaryNotRead)
    );

    // Resuming `read_dictionary()` reads the remaining two entries cleanly from `scratch`.
    let mut vals2 = vec![0_u8; 32];
    let mut offs2 = vec![0_u8; 4 * 4];
    let second = {
        let mut out2 = ColumnOutput::new(&mut vals2).with_offsets(&mut offs2);
        reader
            .read_dictionary(raw.bytes(), &mut codecs, &mut out2)
            .unwrap()
    };
    assert_eq!(second.row_count(), 2);
    assert_eq!(second.stopped(), Stopped::Done);
    assert_eq!(&vals2[..12], b"bravocharlie");

    // Afterwards, skipping Row 0 and reading Row 1 yields code 2 cleanly.
    let skipped = reader.skip(raw.bytes(), &mut codecs, 1).unwrap();
    assert_eq!(skipped.row_count(), 1);
    assert_eq!(skipped.stopped(), Stopped::Done);

    let mut dict_codes = [0_u8; 4];
    let mut out = ColumnOutput::new(&mut dict_codes);
    let progress = reader.read(raw.bytes(), &mut codecs, &mut out, 1).unwrap();
    assert_eq!(progress.row_count(), 1);
    assert_eq!(out.slot_count(), 1);
    assert_eq!(dict_codes[0], 2);
}
