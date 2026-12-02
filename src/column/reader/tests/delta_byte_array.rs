//! `DELTA_BYTE_ARRAY` pages, hand-built: `BYTE_ARRAY` and `FIXED_LEN_BYTE_ARRAY` values,
//! as stored and as decimals, read and skipped from any row, `OutputFull` resumption and
//! its hint, UTF-8 validation, `BIT_PACKED` levels, pages of nulls, the streams' counts
//! and the section's end held to the page, malformed sections, and the chunks that do
//! not allow the encoding.

use super::*;
use crate::kernel::delta_test_support::{encode_delta_byte_array, encode_delta_byte_array_lengths};
use crate::kernel::{DeltaByteArrayError, DeltaError};
use crate::metadata::Encoding;

/// `DELTA_BYTE_ARRAY` in `parquet.thrift`.
const DELTA_BYTE_ARRAY: i32 = 7;

/// A version 2 `DELTA_BYTE_ARRAY` page of `value_count` rows, `null_count` of them null,
/// whose levels are `levels` and whose values section is `section`.
fn dba_page(value_count: i32, null_count: i32, levels: &[u8], section: &[u8]) -> Vec<u8> {
    v2_values_page(value_count, null_count, DELTA_BYTE_ARRAY, levels, section)
}

/// Reads with `values_size` bytes of values in batches of `batch_row_count`, after
/// skipping `skip_count` rows.
const fn read(
    nullable: bool,
    skip_count: u32,
    batch_row_count: u32,
    values_size: usize,
) -> ByteArrayRead {
    ByteArrayRead {
        nullable,
        validate_utf8: true,
        skip_count,
        batch_row_count,
        values_size,
    }
}

/// Reads a `FIXED_LEN_BYTE_ARRAY(width)` chunk of `value_count` rows, skipping
/// `skip_count` first, in batches of `batch_row_count`: one entry per row read.
fn read_fixed(
    chunk: &[u8],
    value_count: u32,
    width: u32,
    nullable: bool,
    skip_count: u32,
    batch_row_count: u32,
) -> Result<Vec<Option<Vec<u8>>>, ReadError> {
    let mut reader = reader_for_raw_chunk(chunk.len(), u64::from(value_count), None);
    let value_width = ValueWidth::new(width).unwrap();
    reader.set_value_form(ValueForm::AsStored(StoredForm::Fixed(value_width)));
    reader.shape_mut().delta_encodings = DeltaEncodings::ByteArray;
    reader.shape_mut().nullable = nullable;
    let bytes = ChunkBytes::new(chunk, 0);
    assert_eq!(reader.skip(bytes, skip_count)?.row_count(), skip_count);
    let mut row_count_left = value_count - skip_count;
    let mut rows = Vec::with_capacity(row_count_left as usize);
    let mut codecs = Codecs::new();
    let width = width as usize;
    while row_count_left > 0 {
        let asked = batch_row_count.min(row_count_left);
        let mut values = vec![0_u8; asked as usize * width];
        let mut validity = vec![0_u8; (asked as usize).div_ceil(8)];
        let mut output = ColumnOutput::new(&mut values);
        if nullable {
            output = output.with_validity(&mut validity);
        }
        let progress = reader.read(bytes, &mut codecs, &mut output, asked)?;
        assert_eq!(progress.row_count(), asked);
        for (row, value) in values.chunks_exact(width).enumerate() {
            let valid = !nullable || (validity[row / 8] >> (row % 8)) & 1 == 1;
            rows.push(valid.then(|| value.to_vec()));
        }
        row_count_left -= asked;
    }
    Ok(rows)
}

#[test]
fn byte_array_pages_read_and_skip_from_any_row_and_buffer_size() {
    let required_values: [&[u8]; 10] = [
        b"https://parkay.dev/a",
        b"https://parkay.dev/alpha",
        b"https://parkay.dev/alpha/1",
        b"https://parkay.dev/alpha/1",
        b"",
        b"x",
        b"xyz_0123456789_0123456789_0123456789_end",
        b"xyz_0123456789_0123456789_0123456789_tail",
        b"xyz",
        b"z",
    ];
    let required = dba_page(10, 0, &[], &encode_delta_byte_array(&required_values));
    let required_expected: Vec<Option<Vec<u8>>> = required_values
        .iter()
        .map(|value| Some(value.to_vec()))
        .collect();
    for skip_count in 0..=10 {
        for batch_row_count in [1, 3, 10] {
            for values_size in [1, 16, 128] {
                assert_eq!(
                    read_byte_arrays(
                        &required,
                        10,
                        read(false, skip_count, batch_row_count, values_size)
                    )
                    .unwrap(),
                    required_expected[skip_count as usize..],
                    "skip {skip_count}, batch {batch_row_count}, {values_size} bytes"
                );
            }
        }
    }

    let dense_values: [&[u8]; 5] = [
        b"apple",
        b"application",
        b"apply",
        b"banana",
        b"bandana_long_0123456789_0123456789",
    ];
    let nullable = dba_page(10, 5, &LEVELS, &encode_delta_byte_array(&dense_values));
    let nullable_expected: Vec<Option<Vec<u8>>> = (0..10)
        .map(|row| (row % 2 == 0).then(|| dense_values[row / 2].to_vec()))
        .collect();
    for skip_count in 0..=10 {
        for batch_row_count in [1, 4, 10] {
            assert_eq!(
                read_byte_arrays(&nullable, 10, read(true, skip_count, batch_row_count, 8))
                    .unwrap(),
                nullable_expected[skip_count as usize..],
                "skip {skip_count}, batch {batch_row_count}"
            );
        }
    }

    // A page of nulls may store an empty section, or headers of no values.
    for section in [Vec::new(), encode_delta_byte_array(&[])] {
        let all_null = dba_page(10, 10, &[20, 0], &section);
        assert_eq!(
            read_byte_arrays(&all_null, 10, read(true, 0, 4, 64)),
            Ok(vec![None; 10])
        );
    }
}

#[test]
fn a_full_buffer_asks_for_the_rebuilt_bytes_left_in_the_page() {
    // Each value is 100 bytes of which 90 are its prefix: the rest of the page needs far
    // more bytes than its suffixes take.
    let owned: Vec<Vec<u8>> = (0..50_u32)
        .map(|index| {
            let mut value = vec![b'p'; 90];
            value.extend_from_slice(format!("{index:010}").as_bytes());
            value
        })
        .collect();
    let values: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
    let page = dba_page(50, 0, &[], &encode_delta_byte_array(&values));
    let mut reader = reader_for_raw_chunk(page.len(), 50, None);
    reader.set_value_form(ValueForm::AsStored(StoredForm::ByteArray));
    let bytes = ChunkBytes::new(&page, 0);
    let mut codecs = Codecs::new();
    let mut buffer = vec![0_u8; 250];
    let mut offsets = vec![0_u8; 51 * 4];
    let mut output = ColumnOutput::new(&mut buffer).with_offsets(&mut offsets);
    let progress = reader.read(bytes, &mut codecs, &mut output, 50).unwrap();
    assert_eq!(progress.row_count(), 2);
    assert_eq!(progress.stopped(), Stopped::OutputFull { needed: 4800 });
    // A buffer of the size asked for takes the rest of the page in one read.
    let mut rest_buffer = vec![0_u8; 4800];
    let mut rest_output = ColumnOutput::new(&mut rest_buffer).with_offsets(&mut offsets);
    let rest_progress = reader
        .read(bytes, &mut codecs, &mut rest_output, 48)
        .unwrap();
    assert_eq!(rest_progress.row_count(), 48);
    assert_eq!(rest_buffer, owned[2..].concat());
}

#[test]
fn fixed_width_pages_read_and_skip_across_widths_and_nulls() {
    for width in [1_u32, 4, 12, 16, 40] {
        let size = width as usize;
        let values: Vec<Vec<u8>> = (0..10_usize)
            .map(|index| {
                let mut value = vec![b'A' + u8::try_from(index / 3).unwrap(); size];
                value[size - 1] = b'0' + u8::try_from(index).unwrap();
                value
            })
            .collect();
        let slices: Vec<&[u8]> = values.iter().map(Vec::as_slice).collect();
        let required = dba_page(10, 0, &[], &encode_delta_byte_array(&slices));
        let required_expected: Vec<Option<Vec<u8>>> = values.iter().cloned().map(Some).collect();
        let dense = encode_delta_byte_array(&slices[..5]);
        let nullable = dba_page(10, 5, &LEVELS, &dense);
        let nullable_expected: Vec<Option<Vec<u8>>> = (0..10)
            .map(|row| (row % 2 == 0).then(|| values[row / 2].clone()))
            .collect();
        for skip_count in 0..=10 {
            for batch_row_count in [1, 4, 10] {
                assert_eq!(
                    read_fixed(&required, 10, width, false, skip_count, batch_row_count).unwrap(),
                    required_expected[skip_count as usize..],
                    "required width {width}, skip {skip_count}"
                );
                assert_eq!(
                    read_fixed(&nullable, 10, width, true, skip_count, batch_row_count).unwrap(),
                    nullable_expected[skip_count as usize..],
                    "nullable width {width}, skip {skip_count}"
                );
            }
        }
    }
}

#[test]
fn bit_packed_levels_and_decimals_decode() {
    // Rows 0, 2, 4, 6, and 8 valid: most significant bit first, 0b1010_1010 0b1000_0000.
    let dense: [&[u8]; 5] = [b"aa", b"aab", b"aabc", b"bb", b"bbc"];
    let mut body = vec![0xAA, 0x80];
    body.extend_from_slice(&encode_delta_byte_array(&dense));
    let page = v1_bit_packed_page(10, DELTA_BYTE_ARRAY, &body, false);
    let expected: Vec<Option<Vec<u8>>> = (0..10)
        .map(|row| (row % 2 == 0).then(|| dense[row / 2].to_vec()))
        .collect();
    assert_eq!(
        read_byte_arrays(&page, 10, read(true, 0, 4, 64)).unwrap(),
        expected
    );

    // Decimals of a 4-byte `FIXED_LEN_BYTE_ARRAY`, into 16-byte integers.
    let fixed: [&[u8]; 4] = [
        &[0x00, 0x00, 0x01, 0x00],
        &[0x00, 0x00, 0x01, 0x01],
        &[0xFF, 0xFF, 0xFF, 0xFF],
        &[0xFF, 0xFF, 0xFF, 0xFE],
    ];
    let fixed_page = dba_page(4, 0, &[], &encode_delta_byte_array(&fixed));
    let mut reader = reader_for_raw_chunk(fixed_page.len(), 4, None);
    reader.set_value_form(ValueForm::Converted(Conversion::DecimalFromFixed {
        stored_width: ValueWidth::new(4).unwrap(),
        output: DecimalWidth::Sixteen,
    }));
    let mut codecs = Codecs::new();
    let mut decimals = [0_u8; 64];
    let mut output = ColumnOutput::new(&mut decimals);
    reader
        .read(ChunkBytes::new(&fixed_page, 0), &mut codecs, &mut output, 4)
        .unwrap();
    let decoded: Vec<i128> = decimals
        .as_chunks::<16>()
        .0
        .iter()
        .map(|decimal| i128::from_le_bytes(*decimal))
        .collect();
    assert_eq!(decoded, [256, 257, -1, -2]);
}

/// A reader of a `BYTE_ARRAY` decimal chunk of `row_count` rows, into 16-byte integers.
fn byte_array_decimal_reader(chunk_size: usize, row_count: u64) -> ColumnReader {
    let mut reader = reader_for_raw_chunk(chunk_size, row_count, None);
    reader.set_value_form(ValueForm::Converted(Conversion::DecimalFromByteArray {
        output: DecimalWidth::Sixteen,
    }));
    reader
}

#[test]
fn a_decimal_after_a_skipped_one_too_wide_decodes_and_one_read_is_an_error() {
    // The skip rebuilds the wide value, whose first two bytes the next one's prefix is.
    let values: [&[u8]; 2] = [&[0x01; 20], &[0x01, 0x02]];
    let page = dba_page(2, 0, &[], &encode_delta_byte_array(&values));
    let bytes = ChunkBytes::new(&page, 0);
    let mut codecs = Codecs::new();
    let mut reader = byte_array_decimal_reader(page.len(), 2);
    assert_eq!(reader.skip(bytes, 1).unwrap().row_count(), 1);
    let mut decimal = [0_u8; 16];
    let mut output = ColumnOutput::new(&mut decimal);
    reader.read(bytes, &mut codecs, &mut output, 1).unwrap();
    assert_eq!(i128::from_le_bytes(decimal), 0x0102);

    let mut wide_reader = byte_array_decimal_reader(page.len(), 2);
    let mut decimals = [0_u8; 32];
    let mut wide_output = ColumnOutput::new(&mut decimals);
    assert_eq!(
        wide_reader.read(bytes, &mut codecs, &mut wide_output, 2),
        Err(ReadError::DecimalTooWide {
            offset: 0,
            value_size: 20,
            value_size_max: 16,
        })
    );

    // 2 suffix bytes, and the suffix lengths add up to 3.
    let truncated = encode_delta_byte_array_lengths(&[0, 1], &[1, 2], &[0x01, 0x02]);
    let truncated_page = dba_page(2, 0, &[], &truncated);
    let mut truncated_reader = byte_array_decimal_reader(truncated_page.len(), 2);
    let mut truncated_output = ColumnOutput::new(&mut decimals);
    assert_eq!(
        truncated_reader.read(
            ChunkBytes::new(&truncated_page, 0),
            &mut codecs,
            &mut truncated_output,
            2
        ),
        Err(ReadError::DeltaByteArray {
            offset: 0,
            source: DeltaByteArrayError::Truncated,
        })
    );
}

#[test]
fn malformed_sections_and_invalid_utf8_are_errors() {
    let values_error = |source| Err(ReadError::DeltaByteArray { offset: 0, source });
    let cases = [
        (
            encode_delta_byte_array_lengths(&[0, 5], &[2, 1], b"abc"),
            DeltaByteArrayError::PrefixTooLong {
                prefix_size: 5,
                previous_size: 2,
            },
        ),
        (
            encode_delta_byte_array_lengths(&[0, -1], &[2, 1], b"abc"),
            DeltaByteArrayError::NegativeLength { length: -1 },
        ),
        (
            encode_delta_byte_array_lengths(&[0, 1], &[2, 4], b"abcd"),
            DeltaByteArrayError::Truncated,
        ),
        (
            encode_delta_byte_array_lengths(&[0, 1], &[2], b"ab"),
            DeltaByteArrayError::LengthCounts {
                prefix_count: 2,
                suffix_count: 1,
            },
        ),
    ];
    for (section, source) in cases {
        let page = dba_page(2, 0, &[], &section);
        for skip_count in [0, 1] {
            assert_eq!(
                read_byte_arrays(&page, 2, read(false, skip_count, 2, 64)),
                values_error(source),
                "{source:?}, skip {skip_count}"
            );
        }
    }

    // A prefix lengths stream and no suffix lengths after it.
    let prefixes_only = encode_delta_byte_array_lengths(&[0, 1], &[], b"");
    let suffix_header_size = encode_delta_byte_array_lengths(&[], &[], b"").len() / 2;
    let prefixes_only = &prefixes_only[..prefixes_only.len() - suffix_header_size];
    assert_eq!(
        read_byte_arrays(
            &dba_page(2, 0, &[], prefixes_only),
            2,
            read(false, 0, 2, 64)
        ),
        values_error(DeltaByteArrayError::LengthCounts {
            prefix_count: 2,
            suffix_count: 0,
        })
    );

    // A suffix byte after the last value's, found at the page's end.
    let mut trailing = encode_delta_byte_array(&[b"ab", b"abc"]);
    let size_read = trailing.len() as u64;
    trailing.push(b'X');
    assert_eq!(
        read_byte_arrays(&dba_page(2, 0, &[], &trailing), 2, read(false, 0, 2, 64)),
        Err(ReadError::Page {
            offset: 0,
            source: PageError::ValuesSize {
                values: 2,
                expected: size_read,
                found: u32::try_from(trailing.len()).unwrap(),
            },
        })
    );

    // A required page whose headers count fewer values than its rows.
    let short = dba_page(3, 0, &[], &encode_delta_byte_array(&[b"ab", b"abc"]));
    assert_eq!(
        read_byte_arrays(&short, 3, read(false, 0, 3, 64)),
        Err(ReadError::Delta {
            offset: 0,
            source: DeltaError::ValueCount {
                value_count: 2,
                read: 3,
            },
        })
    );

    // Invalid UTF-8, turned away when asked to be.
    let bad_utf8 = dba_page(2, 0, &[], &encode_delta_byte_array(&[b"ok", &[0xFF, 0xFE]]));
    assert_eq!(
        read_byte_arrays(&bad_utf8, 2, read(false, 0, 2, 64)),
        Err(ReadError::InvalidUtf8 { offset: 0 })
    );
    let unvalidated = ByteArrayRead {
        validate_utf8: false,
        ..read(false, 0, 2, 64)
    };
    assert_eq!(
        read_byte_arrays(&bad_utf8, 2, unvalidated),
        Ok(vec![Some(b"ok".to_vec()), Some(vec![0xFF, 0xFE])])
    );

    // A `FIXED_LEN_BYTE_ARRAY` value of another size, read and skipped: a skip inside a
    // page rebuilds what it passes over.
    let bad_section = encode_delta_byte_array(&[b"abcd", b"abX", b"abYZ"]);
    let bad_fixed = dba_page(3, 0, &[], &bad_section);
    let size_error = values_error(DeltaByteArrayError::FixedValueSize {
        expected: 4,
        found: 3,
    });
    assert_eq!(read_fixed(&bad_fixed, 3, 4, false, 0, 3), size_error);
    assert_eq!(read_fixed(&bad_fixed, 3, 4, false, 2, 1), size_error);
}

#[test]
fn a_page_in_a_chunk_of_a_type_not_allowing_it_is_an_error() {
    let page = dba_page(2, 0, &[], &encode_delta_byte_array(&[b"abcd", b"abef"]));
    let fixed_four = ValueForm::AsStored(StoredForm::Fixed(ValueWidth::new(4).unwrap()));
    // `INT32` (4 bytes, `DELTA_BINARY_PACKED`), `FLOAT` (4 bytes, neither), `BOOLEAN`, and
    // `INT96`.
    let cases = [
        (
            fixed_four,
            DeltaEncodings::BinaryPacked(DeltaValueType::Int32),
        ),
        (fixed_four, DeltaEncodings::Neither),
        (
            ValueForm::AsStored(StoredForm::Bits),
            DeltaEncodings::Neither,
        ),
        (
            ValueForm::Converted(Conversion::Int96ToNanoseconds),
            DeltaEncodings::Neither,
        ),
    ];
    let mut codecs = Codecs::new();
    for (value_form, delta_encodings) in cases {
        let mut reader = reader_for_raw_chunk(page.len(), 2, None);
        reader.set_value_form(value_form);
        reader.shape_mut().delta_encodings = delta_encodings;
        let mut values = [0_u8; 32];
        let mut output = ColumnOutput::new(&mut values);
        assert_eq!(
            reader.read(ChunkBytes::new(&page, 0), &mut codecs, &mut output, 2),
            Err(ReadError::Page {
                offset: 0,
                source: PageError::EncodingNotAllowed {
                    encoding: Encoding::DeltaByteArray,
                },
            }),
            "{value_form:?}, {delta_encodings:?}"
        );
    }
}
