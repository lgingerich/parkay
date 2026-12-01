//! V1 data pages whose definition levels are in the deprecated `BIT_PACKED` encoding,
//! hand-built: one bit a row, most significant bit first, with no length prefix. Read
//! mixed, all valid, and all null, at row counts that are not multiples of 8, stored as
//! they are and compressed, with PLAIN, dictionary-encoded, and bit values, after skips;
//! and turned away when the page is too short for them.

use super::*;

/// `PLAIN`, `RLE`, `BIT_PACKED`, and `RLE_DICTIONARY` in `parquet.thrift`.
const PLAIN: i32 = 0;
const RLE: i32 = 3;
const BIT_PACKED: i32 = 4;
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

/// A V1 data page of `value_count` rows whose values are in `encoding` and whose body is
/// `body`, compressed with Snappy when `compressed`.
fn v1_page(value_count: i32, encoding: i32, body: &[u8], compressed: bool) -> Vec<u8> {
    let stored = if compressed {
        snap::raw::Encoder::new().compress_vec(body).unwrap()
    } else {
        body.to_vec()
    };
    let data_page = vec![
        (1, Value::I32(value_count)),
        (2, Value::I32(encoding)),
        (3, Value::I32(BIT_PACKED)),
        (4, Value::I32(BIT_PACKED)),
    ];
    let mut page = encoded(&Value::Struct(vec![
        (1, Value::I32(0)), // DATA_PAGE
        (2, Value::I32(i32::try_from(body.len()).unwrap())),
        (3, Value::I32(i32::try_from(stored.len()).unwrap())),
        (5, Value::Struct(data_page)),
    ]));
    page.extend_from_slice(&stored);
    page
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
    let codec = compressed.then_some(Codec::Snappy);
    let mut reader = reader_for_raw_chunk(chunk.len(), u64::from(value_count), codec);
    if let Values::Bits = values_kind {
        reader.set_value_form(ValueForm::AsStored(StoredForm::Bits));
    }
    reader.shape_mut().nullable = true;
    let bytes = ChunkBytes::new(chunk, 0);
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
            let page = v1_page(13, PLAIN, &body(&validity, &values), compressed);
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
            chunk.extend(v1_page(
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
                let page = v1_page(13, encoding, &body(&validity, values), compressed);
                assert_reads(&page, Values::Bits, compressed, &expected);
            }
        }
    }
}

#[test]
fn a_page_too_short_for_its_bit_packed_levels_is_an_error() {
    // Twenty rows take three bytes of levels.
    for compressed in [false, true] {
        let page = v1_page(20, PLAIN, &[0xFF, 0xFF], compressed);
        assert_eq!(
            read_nullable(&page, 20, Values::Int32, compressed, 0, 20),
            Err(ReadError::Page {
                offset: 0,
                source: PageError::LevelsInvalid,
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
    let page = v1_page(2, PLAIN, &values, false);
    let mut reader = reader_for_raw_chunk(page.len(), 2, None);
    let mut out = [0_u8; 8];
    let mut output = ColumnOutput::new(&mut out);
    let progress = reader
        .read(
            ChunkBytes::new(&page, 0),
            &mut Codecs::new(),
            &mut output,
            2,
        )
        .unwrap();
    assert_eq!(progress.row_count(), 2);
    assert_eq!(out.as_slice(), values.as_slice());
}
