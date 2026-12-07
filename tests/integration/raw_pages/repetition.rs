//! Hand-built raw-page tests for repeated columns: rows spanning V1 pages, a whole page
//! of continuation entries, V1->V2 page boundary closing an open row, `OpenSkip` across
//! V1 pages, V2 header-only whole-page skips, `MissingBytes` mid-row, `BIT_PACKED`
//! repetition levels, and every repeated-column error case.

use parkay::column::{
    AncestorOutput, ChunkBytes, Codecs, ColumnOutput, OutputState, ReadError, ReadOptions,
    RleError, Stopped,
};

use super::support::{ColumnSpec, Value, encoded, wrap_raw_chunk};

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
        let mut ancestors = [AncestorOutput::offsets(rep_node, &mut offsets)];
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
        let mut ancestors = [AncestorOutput::offsets(rep_node, &mut offsets)];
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
        let mut ancestors = [AncestorOutput::offsets(rep_node, &mut offsets)];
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
            source: parkay::column::PageReadError::LevelsInvalid,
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
            source: parkay::column::PageReadError::LevelsInvalid,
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
            source: parkay::column::PageReadError::Rle(RleError::ValueOutOfRange {
                value: 2,
                max: 1,
            }),
            ..
        })
    ));
}
