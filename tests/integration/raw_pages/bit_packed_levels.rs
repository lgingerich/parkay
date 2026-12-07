//! V1 data pages whose definition levels are in the deprecated `BIT_PACKED` encoding
//! (both 1-bit flat and multi-bit optional structs), plus multi-bit raw-page error and
//! truncated-group checks.

use parkay::column::{
    AncestorValidity, Codecs, ColumnOutput, PageError, ReadError, ReadOptions, RleError,
};

use super::support::{
    CHUNK_OFFSET, CODEC_SNAPPY, CODEC_UNCOMPRESSED, ColumnSpec, dict_page_header,
    v1_bit_packed_page, v2_values_page, wrap_raw_chunk,
};

/// `PLAIN`, `RLE`, and `RLE_DICTIONARY` in `parquet.thrift`.
const PLAIN: i32 = 0;
const RLE: i32 = 3;
const RLE_DICTIONARY: i32 = 8;

/// `validity` as `BIT_PACKED` levels: one bit a row, from the most significant bit of
/// each byte down, as parquet-java's packer writes them and the format describes.
fn bit_packed_levels(validity: &[bool]) -> Vec<u8> {
    let mut levels = vec![0_u8; validity.len().div_ceil(8)];
    for (row, &valid) in validity.iter().enumerate() {
        if valid {
            levels[row / 8] |= 0x80 >> (row % 8);
        }
    }
    levels
}

/// Packs multi-bit `levels` (`bit_width` in `2..=8`) MSB-first as deprecated V1
/// `BIT_PACKED` levels.
fn bit_packed_msb_levels(levels: &[u8], bit_width: u8) -> Vec<u8> {
    let total_bits = levels.len() * usize::from(bit_width);
    let mut out = vec![0_u8; total_bits.div_ceil(8)];
    let mut bit_pos = 0_usize;
    for &lvl in levels {
        for b in (0..bit_width).rev() {
            let bit = (lvl >> b) & 1;
            out[bit_pos >> 3] |= bit << (7 - (bit_pos & 7));
            bit_pos += 1;
        }
    }
    out
}

/// Minimum bit width for `max_level >= 1`.
const fn bit_width_for_max(max_level: u8) -> u8 {
    match max_level {
        0 => 0,
        1 => 1,
        2..=3 => 2,
        4..=7 => 3,
        8..=15 => 4,
        16..=31 => 5,
        32..=63 => 6,
        64..=127 => 7,
        128..=255 => 8,
    }
}

/// Counts entries in `levels` equal to `target`.
fn count_level(levels: &[u8], target: u8) -> usize {
    levels
        .iter()
        .fold(0_usize, |acc, &lvl| acc + usize::from(lvl == target))
}

/// The levels of `validity` followed by `values`, as one page body.
fn body(validity: &[bool], values: &[u8]) -> Vec<u8> {
    let mut body = bit_packed_levels(validity);
    body.extend_from_slice(values);
    body
}

/// Thirteen rows' validity: all valid, all null, or mixed.
fn validities() -> [Vec<bool>; 3] {
    [
        vec![true; 13],
        vec![false; 13],
        (0..13).map(|row| row % 3 != 1).collect(),
    ]
}

/// What a read of `chunk` writes and how, before each row is turned into an `i64`.
#[derive(Clone, Copy)]
enum Values {
    Int32,
    Bits,
}

/// Reads the `value_count` rows of nullable `chunk`, skipping `skip` rows first and then
/// reading in batches of `batch`: one entry per row read, a bit as `0` or `1`.
fn read_nullable(
    chunk: &[u8],
    value_count: u32,
    values_kind: Values,
    compressed: bool,
    skip: u32,
    batch: u32,
) -> Result<Vec<Option<i64>>, ReadError> {
    let codec = if compressed {
        CODEC_SNAPPY
    } else {
        CODEC_UNCOMPRESSED
    };
    let spec = match values_kind {
        Values::Int32 => ColumnSpec::int32(),
        Values::Bits => ColumnSpec::boolean(),
    }
    .nullable(true)
    .codec(codec);
    let raw = wrap_raw_chunk(chunk, u64::from(value_count), spec);
    let mut reader = raw.reader(ReadOptions::new());
    let bytes = raw.bytes();
    let mut codecs = Codecs::new();
    assert_eq!(reader.skip(bytes, skip)?.row_count(), skip);
    let row_count = value_count - skip;
    let mut values = vec![0xA5_u8; row_count as usize * 4];
    let mut validity = vec![0xA5_u8; (row_count as usize).div_ceil(8)];
    let mut output = ColumnOutput::new(&mut values).with_validity(&mut validity);
    while output.row_count() < row_count {
        let asked = batch.min(row_count - output.row_count());
        let progress = reader.read(bytes, &mut codecs, &mut output, asked)?;
        assert_eq!(progress.row_count(), asked);
    }
    let bit = |bitmap: &[u8], row: usize| (bitmap[row / 8] >> (row % 8)) & 1 == 1;
    Ok((0..row_count as usize)
        .map(|row| {
            bit(&validity, row).then(|| match values_kind {
                Values::Int32 => i64::from(i32::from_le_bytes(
                    values[row * 4..row * 4 + 4].try_into().unwrap(),
                )),
                Values::Bits => i64::from(bit(&values, row)),
            })
        })
        .collect())
}

/// The rows of `validity` with the dense values `dense` among them.
fn rows_of(validity: &[bool], dense: &[i64]) -> Vec<Option<i64>> {
    let mut dense = dense.iter();
    validity
        .iter()
        .map(|&valid| valid.then(|| *dense.next().unwrap()))
        .collect()
}

/// Checks that `page` reads `expected` from every row, in batches of every size.
fn assert_reads(page: &[u8], values_kind: Values, compressed: bool, expected: &[Option<i64>]) {
    for skip in [0, 1, 7, 12] {
        for batch in [1, 5, 13] {
            assert_eq!(
                read_nullable(page, 13, values_kind, compressed, skip, batch).unwrap(),
                expected[skip as usize..],
                "compressed {compressed}, skip {skip}, batch {batch}"
            );
        }
    }
}

#[test]
fn bit_packed_levels_over_plain_values() {
    for validity in validities() {
        let dense: Vec<i64> = (0..validity.iter().filter(|&&valid| valid).count())
            .map(|index| i64::try_from(index).unwrap() * 11 - 5)
            .collect();
        let values: Vec<u8> = dense
            .iter()
            .flat_map(|&value| i32::try_from(value).unwrap().to_le_bytes())
            .collect();
        let expected = rows_of(&validity, &dense);
        for compressed in [false, true] {
            let page = v1_bit_packed_page(13, PLAIN, &body(&validity, &values), compressed);
            assert_reads(&page, Values::Int32, compressed, &expected);
        }
    }
}

#[test]
fn bit_packed_levels_over_dictionary_indices() {
    let entries = [100_i32, 200, 300];
    let dictionary_values: Vec<u8> = entries
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    for validity in validities() {
        let valid_count = validity.iter().filter(|&&valid| valid).count();
        // Indices of bit width 2, one repeated run of entry 2.
        let indices = [2_u8, u8::try_from(valid_count * 2).unwrap(), 2];
        let expected = rows_of(&validity, &vec![300; valid_count]);
        for compressed in [false, true] {
            let mut chunk = dict_page_header(3, 12, 12, PLAIN, None);
            chunk.extend_from_slice(&dictionary_values);
            if compressed {
                // The dictionary is compressed too, in a compressed chunk.
                let stored = snap::raw::Encoder::new()
                    .compress_vec(&dictionary_values)
                    .unwrap();
                let size = i32::try_from(stored.len()).unwrap();
                chunk = dict_page_header(3, 12, size, PLAIN, None);
                chunk.extend_from_slice(&stored);
            }
            let values: &[u8] = if valid_count == 0 { &[] } else { &indices };
            chunk.extend(v1_bit_packed_page(
                13,
                RLE_DICTIONARY,
                &body(&validity, values),
                compressed,
            ));
            assert_reads(&chunk, Values::Int32, compressed, &expected);
        }
    }
}

#[test]
fn bit_packed_levels_over_bits() {
    for validity in validities() {
        let valid_count = validity.iter().filter(|&&valid| valid).count();
        let dense: Vec<i64> = (0..valid_count)
            .map(|index| i64::from(index % 3 == 0))
            .collect();
        let mut plain = vec![0_u8; valid_count.div_ceil(8)];
        for (index, &value) in dense.iter().enumerate() {
            plain[index / 8] |= u8::from(value == 1) << (index % 8);
        }
        // The same values `RLE`: one bit-packed run of two groups.
        let mut rle = vec![3_u8, 0, 0, 0, 5];
        let mut packed = [0_u8; 2];
        packed[..plain.len()].copy_from_slice(&plain);
        rle.extend_from_slice(&packed);
        let rle: Vec<u8> = if valid_count == 0 { Vec::new() } else { rle };
        let expected = rows_of(&validity, &dense);
        for (encoding, values) in [(PLAIN, &plain), (RLE, &rle)] {
            for compressed in [false, true] {
                let page = v1_bit_packed_page(13, encoding, &body(&validity, values), compressed);
                assert_reads(&page, Values::Bits, compressed, &expected);
            }
        }
    }
}

#[test]
fn a_page_too_short_for_its_bit_packed_levels_is_an_error() {
    // Twenty rows take three bytes of levels.
    for compressed in [false, true] {
        let page = v1_bit_packed_page(20, PLAIN, &[0xFF, 0xFF], compressed);
        assert_eq!(
            read_nullable(&page, 20, Values::Int32, compressed, 0, 20),
            Err(ReadError::Page {
                offset: CHUNK_OFFSET,
                source: PageError::LevelsTruncated {
                    needed: 3,
                    found: 2,
                },
            })
        );
    }
}

#[test]
fn a_required_page_has_no_level_bytes_whatever_its_header_says() {
    let values: Vec<u8> = [7_i32, 8]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let page = v1_bit_packed_page(2, PLAIN, &values, false);
    let raw = wrap_raw_chunk(&page, 2, ColumnSpec::int32());
    let mut reader = raw.reader(ReadOptions::new());
    let mut out = [0_u8; 8];
    let mut output = ColumnOutput::new(&mut out);
    let progress = reader
        .read(raw.bytes(), &mut Codecs::new(), &mut output, 2)
        .unwrap();
    assert_eq!(progress.row_count(), 2);
    assert_eq!(out.as_slice(), values.as_slice());
}

#[test]
fn multi_bit_v1_bit_packed_levels_decode_with_ancestors_and_skips() {
    // Covers bit widths 2, 3, 4, 5, and 8 (def_max 2, 3, 5, 9, 17, 128).
    for def_max in [2_u8, 3, 5, 9, 17, 128] {
        let bit_width = bit_width_for_max(def_max);
        let row_count = 75_usize;
        let levels: Vec<u8> = (0..row_count)
            .map(|i| u8::try_from((i * 7 + 2) % (usize::from(def_max) + 1)).unwrap())
            .collect();
        let dense: Vec<i32> = (0..count_level(&levels, def_max))
            .map(|i| i32::try_from(i).unwrap() * 19 - 3)
            .collect();
        let mut page_body = bit_packed_msb_levels(&levels, bit_width);
        for &v in &dense {
            page_body.extend_from_slice(&v.to_le_bytes());
        }
        let anc_threshold = (def_max / 2).max(1);
        for compressed in [false, true] {
            let page = v1_bit_packed_page(
                i32::try_from(row_count).unwrap(),
                PLAIN,
                &page_body,
                compressed,
            );
            let spec = ColumnSpec::int32()
                .nullable(true)
                .optional_ancestors(def_max - 1)
                .codec(if compressed {
                    CODEC_SNAPPY
                } else {
                    CODEC_UNCOMPRESSED
                });
            let raw = wrap_raw_chunk(&page, row_count as u64, spec);
            assert_eq!(raw.chunk.definition_level_max(), def_max);

            for skip in [0_u32, 1, 13, 64] {
                let mut reader = raw.reader(ReadOptions::new());
                let mut codecs = Codecs::new();
                assert_eq!(reader.skip(raw.bytes(), skip).unwrap().row_count(), skip);
                let rem = row_count - skip as usize;
                let mut values = vec![0xDE_u8; rem * 4];
                let mut leaf_val = vec![0x55_u8; rem.div_ceil(8)];
                let mut anc_val = vec![0xAA_u8; rem.div_ceil(8)];
                let anc_nulls = {
                    let mut ancestors = [AncestorValidity::new(anc_threshold, &mut anc_val)];
                    let mut output = ColumnOutput::new(&mut values)
                        .with_validity(&mut leaf_val)
                        .with_ancestors(&mut ancestors);
                    while (output.row_count() as usize) < rem {
                        let asked = 11_u32.min(u32::try_from(rem).unwrap() - output.row_count());
                        let p = reader
                            .read(raw.bytes(), &mut codecs, &mut output, asked)
                            .unwrap();
                        assert_eq!(p.row_count(), asked);
                    }
                    output.ancestors()[0].null_count()
                };

                let skip_valid = count_level(&levels[..skip as usize], def_max);
                let mut dense_iter = dense[skip_valid..].iter();
                let mut want_anc_nulls = 0_u32;
                let bit = |b: &[u8], i: usize| (b[i / 8] >> (i % 8)) & 1 == 1;
                for (i, &lvl) in levels[skip as usize..].iter().enumerate() {
                    assert_eq!(bit(&leaf_val, i), lvl == def_max);
                    assert_eq!(bit(&anc_val, i), lvl >= anc_threshold);
                    if lvl < anc_threshold {
                        want_anc_nulls += 1;
                    }
                    if lvl == def_max {
                        let got = i32::from_le_bytes(values[i * 4..i * 4 + 4].try_into().unwrap());
                        assert_eq!(got, *dense_iter.next().unwrap());
                    }
                }
                assert_eq!(anc_nulls, want_anc_nulls);
            }
        }
    }
}

#[test]
fn multi_bit_out_of_range_and_truncated_final_group_pages() {
    // 1. V1 MSB-first BIT_PACKED level 3 when def_max == 2 -> ValueOutOfRange.
    let bad_msb = bit_packed_msb_levels(&[0, 1, 2, 3, 0], 2);
    let mut bad_body = bad_msb;
    bad_body.extend_from_slice(&42_i32.to_le_bytes());
    let bad_page = v1_bit_packed_page(5, PLAIN, &bad_body, false);
    let raw_bad = wrap_raw_chunk(
        &bad_page,
        5,
        ColumnSpec::int32().nullable(true).optional_ancestors(1),
    );
    let mut reader = raw_bad.reader(ReadOptions::new());
    let mut values = [0_u8; 20];
    let mut validity = [0_u8; 1];
    let mut out = ColumnOutput::new(&mut values).with_validity(&mut validity);
    assert_eq!(
        reader.read(raw_bad.bytes(), &mut Codecs::new(), &mut out, 5),
        Err(ReadError::Rle {
            offset: CHUNK_OFFSET,
            source: RleError::ValueOutOfRange { value: 3, max: 2 },
        })
    );

    // 2. V2 hybrid multi-bit page with value 3 when def_max == 2 (bit-packed run).
    // Header 3 = 1 bit-packed group of 8 values (2 bytes at bit_width=2).
    // Values [0, 1, 2, 3, 0, 0, 0, 0] -> byte0 = 0b11_10_01_00 = 0xE4, byte1 = 0x00.
    let bad_v2_levels = [3_u8, 0xE4, 0x00];
    let bad_v2 = v2_values_page(4, 3, PLAIN, &bad_v2_levels, &10_i32.to_le_bytes());
    let raw_v2 = wrap_raw_chunk(
        &bad_v2,
        4,
        ColumnSpec::int32().nullable(true).optional_ancestors(1),
    );
    let mut reader2 = raw_v2.reader(ReadOptions::new());
    let mut out2 = ColumnOutput::new(&mut values).with_validity(&mut validity);
    assert_eq!(
        reader2.read(raw_v2.bytes(), &mut Codecs::new(), &mut out2, 4),
        Err(ReadError::Rle {
            offset: CHUNK_OFFSET,
            source: RleError::ValueOutOfRange { value: 3, max: 2 },
        })
    );

    // 3. V2 hybrid multi-bit page with a truncated final bit-packed group:
    // 3 rows at def_max == 2 (bit_width == 2): only 1 payload byte (6 bits -> 1 byte)
    // instead of the full 2-byte group. Values [2, 1, 2] -> 0b00_10_01_10 = 0x26.
    let trunc_levels = [3_u8, 0x26];
    let mut trunc_vals = Vec::new();
    trunc_vals.extend_from_slice(&111_i32.to_le_bytes());
    trunc_vals.extend_from_slice(&222_i32.to_le_bytes());
    let trunc_page = v2_values_page(3, 1, PLAIN, &trunc_levels, &trunc_vals);
    let raw_trunc = wrap_raw_chunk(
        &trunc_page,
        3,
        ColumnSpec::int32().nullable(true).optional_ancestors(1),
    );
    let mut reader3 = raw_trunc.reader(ReadOptions::new());
    let mut v3 = [0_u8; 12];
    let mut val3 = [0_u8; 1];
    let mut anc3 = [0_u8; 1];
    let mut ancestors = [AncestorValidity::new(1, &mut anc3)];
    let mut out3 = ColumnOutput::new(&mut v3)
        .with_validity(&mut val3)
        .with_ancestors(&mut ancestors);
    let p = reader3
        .read(raw_trunc.bytes(), &mut Codecs::new(), &mut out3, 3)
        .unwrap();
    assert_eq!((p.row_count(), p.null_count()), (3, 1));
    assert_eq!(out3.ancestors()[0].null_count(), 0);
    assert_eq!(ancestors[0].null_count(), 0);
    assert_eq!(val3[0] & 0x07, 0b101);
    assert_eq!(anc3[0] & 0x07, 0b111);
    assert_eq!(i32::from_le_bytes(v3[0..4].try_into().unwrap()), 111);
    assert_eq!(i32::from_le_bytes(v3[8..12].try_into().unwrap()), 222);

    // 4. V2 mixed-all-null nested page (`def_max == 2`, levels `[0, 1, 0, 1]`) with
    // `RLE` boolean encoding and an omitted (0-byte) values section.
    let mixed_null_levels = [3_u8, 0b01_00_01_00, 0x00];
    let rle_bool_page = v2_values_page(4, 4, RLE, &mixed_null_levels, &[]);
    let raw_bool = wrap_raw_chunk(
        &rle_bool_page,
        4,
        ColumnSpec::boolean().nullable(true).optional_ancestors(1),
    );
    let mut reader4 = raw_bool.reader(ReadOptions::new());
    let mut b4 = [0xFF_u8; 1];
    let mut val4 = [0xFF_u8; 1];
    let mut anc4 = [0_u8; 1];
    let mut ancestors4 = [AncestorValidity::new(1, &mut anc4)];
    let mut out4 = ColumnOutput::new(&mut b4)
        .with_validity(&mut val4)
        .with_ancestors(&mut ancestors4);
    let p4 = reader4
        .read(raw_bool.bytes(), &mut Codecs::new(), &mut out4, 4)
        .unwrap();
    assert_eq!((p4.row_count(), p4.null_count()), (4, 4));
    assert_eq!(out4.ancestors()[0].null_count(), 2);
    assert_eq!(ancestors4[0].null_count(), 2);
    assert_eq!(val4[0] & 0x0F, 0b0000);
    assert_eq!(anc4[0] & 0x0F, 0b1010);
}

/// Reads the first `read` rows of the 13-row nullable chunk `chunk`, then skips the rest.
fn read_then_skip(chunk: &[u8], values_kind: Values, read: u32) -> Result<(), ReadError> {
    let spec = match values_kind {
        Values::Int32 => ColumnSpec::int32(),
        Values::Bits => ColumnSpec::boolean(),
    }
    .nullable(true)
    .codec(CODEC_UNCOMPRESSED);
    let raw = wrap_raw_chunk(chunk, 13, spec);
    let mut reader = raw.reader(ReadOptions::new());
    let bytes = raw.bytes();
    let mut values = vec![0_u8; 13 * 4];
    let mut validity = vec![0_u8; 2];
    let mut output = ColumnOutput::new(&mut values).with_validity(&mut validity);
    let progress = reader.read(bytes, &mut Codecs::new(), &mut output, read)?;
    assert_eq!(progress.row_count(), read);
    assert_eq!(reader.skip(bytes, 13 - read)?.row_count(), 13 - read);
    Ok(())
}

/// `count` `INT32` values, PLAIN.
fn plain_int32s(count: i32) -> Vec<u8> {
    (0..count).flat_map(i32::to_le_bytes).collect()
}

#[test]
fn all_valid_bit_packed_levels_hold_plain_values_to_every_row() {
    // One value short of the thirteen rows is found when the page is prepared, before the
    // five rows read, not left to a page end the skip never reaches.
    let page = v1_bit_packed_page(13, PLAIN, &body(&[true; 13], &plain_int32s(12)), false);
    let values_size = ReadError::ValuesSize {
        offset: CHUNK_OFFSET,
        values: 13,
        expected: 52,
        found: 48,
    };
    assert_eq!(read_then_skip(&page, Values::Int32, 5), Err(values_size));
}

#[test]
fn all_null_bit_packed_levels_hold_no_values() {
    let page = v1_bit_packed_page(13, PLAIN, &body(&[false; 13], &plain_int32s(1)), false);
    let values_size = ReadError::ValuesSize {
        offset: CHUNK_OFFSET,
        values: 0,
        expected: 0,
        found: 4,
    };
    for read in [5, 13] {
        assert_eq!(
            read_then_skip(&page, Values::Int32, read),
            Err(values_size),
            "read {read}"
        );
    }
}

#[test]
fn mixed_bit_packed_levels_over_rle_bits_need_the_length_prefix() {
    let mixed: Vec<bool> = (0..13).map(|row| row % 3 != 1).collect();
    let page = v1_bit_packed_page(13, RLE, &body(&mixed, &[]), false);
    let values_size = ReadError::ValuesSize {
        offset: CHUNK_OFFSET,
        values: 13,
        expected: 4,
        found: 0,
    };
    assert_eq!(read_then_skip(&page, Values::Bits, 13), Err(values_size));
}

#[test]
fn all_null_bit_packed_levels_ignore_a_dictionary_bit_width() {
    // An all-null page looks no index up, so a bit width past any index's is not read.
    let mut chunk = dict_page_header(1, 4, 4, PLAIN, None);
    chunk.extend_from_slice(&7_i32.to_le_bytes());
    chunk.extend(v1_bit_packed_page(
        13,
        RLE_DICTIONARY,
        &body(&[false; 13], &[33]),
        false,
    ));
    assert_eq!(read_then_skip(&chunk, Values::Int32, 13), Ok(()));
}
