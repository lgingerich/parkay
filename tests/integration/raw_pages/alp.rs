//! `ALP` pages, hand-built: `FLOAT` and `DOUBLE` values, required and nullable reads and
//! skips from any row, empty and 7-byte header all-null pages, header element-count and
//! trailing-byte checks, V1 `BIT_PACKED` levels, malformed section errors, and chunks
//! whose physical type does not allow `ALP`.

use parkay::column::{Codecs, ColumnOutput, ReadError, ReadOptions};
use parkay::errors::AlpError;
use parkay::metadata::Encoding;

use super::support::{
    AlpPageSpec, AlpType, AlpVectorSpec, CHUNK_OFFSET, CODEC_SNAPPY, CODEC_UNCOMPRESSED,
    ColumnSpec, LEVELS, empty_alp_header, v1_bit_packed_page, v2_values_page, wrap_raw_chunk,
};

/// `ALP` in `parquet.thrift`.
const ALP_ENCODING: i32 = 10;

/// A version 2 `ALP` page of `value_count` rows, `null_count` of them null, whose levels
/// are `levels` and whose values section is `stream`, stored as they are.
fn alp_v2_page(value_count: i32, null_count: i32, levels: &[u8], stream: &[u8]) -> Vec<u8> {
    v2_values_page(value_count, null_count, ALP_ENCODING, levels, stream)
}

/// Reads the one page of `chunk`, `value_count` rows of `value_type`, skipping `skip`
/// rows first, then reading in batches of `batch` into one output: raw IEEE-754 bytes
/// per valid row, `None` per null row.
fn read_alp(
    chunk: &[u8],
    value_type: AlpType,
    value_count: u32,
    nullable: bool,
    skip: u32,
    batch: u32,
    codec: i32,
) -> Result<Vec<Option<Vec<u8>>>, ReadError> {
    let size = value_type.value_size();
    let spec = ColumnSpec::new(value_type.physical_type())
        .nullable(nullable)
        .codec(codec);
    let raw = wrap_raw_chunk(chunk, u64::from(value_count), spec);
    let mut reader = raw.reader(ReadOptions::new());
    let bytes = raw.bytes();
    assert_eq!(reader.skip(bytes, skip)?.row_count(), skip);
    let row_count = value_count - skip;
    let mut values = vec![0xA5_u8; row_count as usize * size];
    let mut validity = vec![0xA5_u8; (row_count as usize).div_ceil(8)];
    let mut output = ColumnOutput::new(&mut values);
    if nullable {
        output = output.with_validity(&mut validity);
    }
    let mut codecs = Codecs::new();
    while output.row_count() < row_count {
        let asked = batch.min(row_count - output.row_count());
        let progress = reader.read(bytes, &mut codecs, &mut output, asked)?;
        assert_eq!(progress.row_count(), asked);
    }
    Ok((0..row_count as usize)
        .map(|row| {
            let valid = !nullable || (validity[row / 8] >> (row % 8)) & 1 == 1;
            valid.then(|| values[row * size..(row + 1) * size].to_vec())
        })
        .collect())
}

const fn alp_error(source: AlpError) -> ReadError {
    ReadError::Alp {
        offset: CHUNK_OFFSET,
        source,
    }
}

#[test]
fn alp_pages_read_and_skip_from_any_row() {
    let f32_raw: [u32; 10] = [
        0.0_f32.to_bits(),
        (-0.0_f32).to_bits(),
        1.25_f32.to_bits(),
        (-42.5_f32).to_bits(),
        0x7FC0_DEAD, // custom NaN payload
        f32::INFINITY.to_bits(),
        f32::NEG_INFINITY.to_bits(),
        1e-40_f32.to_bits(), // subnormal
        std::f32::consts::PI.to_bits(),
        0xFFC0_0001, // negative NaN with payload
    ];
    let f64_raw: [u64; 10] = [
        0.0_f64.to_bits(),
        (-0.0_f64).to_bits(),
        1.25_f64.to_bits(),
        (-42.5_f64).to_bits(),
        0x7FF8_00DE_ADBE_EF00,
        f64::INFINITY.to_bits(),
        f64::NEG_INFINITY.to_bits(),
        5e-324_f64.to_bits(), // smallest subnormal
        std::f64::consts::PI.to_bits(),
        0xFFF8_0000_0000_0001,
    ];

    let cases = [
        (
            AlpType::Float,
            AlpPageSpec::from_raw_f32(&f32_raw, 3).encode(),
            AlpPageSpec::from_raw_f32(&f32_raw[..5], 3).encode(),
            f32_raw
                .iter()
                .map(|b| b.to_le_bytes().to_vec())
                .collect::<Vec<_>>(),
        ),
        (
            AlpType::Double,
            AlpPageSpec::from_raw_f64(&f64_raw, 3).encode(),
            AlpPageSpec::from_raw_f64(&f64_raw[..5], 3).encode(),
            f64_raw
                .iter()
                .map(|b| b.to_le_bytes().to_vec())
                .collect::<Vec<_>>(),
        ),
    ];

    for (value_type, req_stream, null_stream, expected_req) in cases {
        let required = alp_v2_page(10, 0, &[], &req_stream);
        let nullable = alp_v2_page(10, 5, &LEVELS, &null_stream);
        let nullable_rows: Vec<Option<Vec<u8>>> = (0..10)
            .map(|row| (row % 2 == 0).then(|| expected_req[row / 2].clone()))
            .collect();
        let required_rows: Vec<Option<Vec<u8>>> = expected_req.iter().cloned().map(Some).collect();

        for skip in [0, 1, 4, 8, 9] {
            for batch in [1, 3, 10] {
                assert_eq!(
                    read_alp(
                        &required,
                        value_type,
                        10,
                        false,
                        skip,
                        batch,
                        CODEC_UNCOMPRESSED
                    ),
                    Ok(required_rows[skip as usize..].to_vec()),
                    "{value_type:?} required skip={skip} batch={batch}"
                );
                assert_eq!(
                    read_alp(
                        &nullable,
                        value_type,
                        10,
                        true,
                        skip,
                        batch,
                        CODEC_UNCOMPRESSED
                    ),
                    Ok(nullable_rows[skip as usize..].to_vec()),
                    "{value_type:?} nullable skip={skip} batch={batch}"
                );
            }
        }
    }
}

#[test]
fn all_null_pages_accept_empty_and_zero_header_and_reject_trailing_bytes() {
    // RLE run of 6 zeros (all null).
    let all_null_levels = [12_u8, 0];
    for value_type in [AlpType::Float, AlpType::Double] {
        // 0-byte values section.
        let empty_section = alp_v2_page(6, 6, &all_null_levels, &[]);
        assert_eq!(
            read_alp(
                &empty_section,
                value_type,
                6,
                true,
                0,
                6,
                CODEC_UNCOMPRESSED
            ),
            Ok(vec![None; 6])
        );

        // 7-byte ALP header with num_elements == 0 (what arrow-rs writes).
        let zero_header = alp_v2_page(6, 6, &all_null_levels, &empty_alp_header(10));
        assert_eq!(
            read_alp(&zero_header, value_type, 6, true, 0, 6, CODEC_UNCOMPRESSED),
            Ok(vec![None; 6])
        );
        // Also works when skipping rows in an all-null page.
        assert_eq!(
            read_alp(&zero_header, value_type, 6, true, 4, 2, CODEC_UNCOMPRESSED),
            Ok(vec![None; 2])
        );

        // Trailing bytes past the 7-byte header must fail ValuesSize.
        let mut with_trailing = empty_alp_header(10);
        with_trailing.push(0xFF);
        let trailing_page = alp_v2_page(6, 6, &all_null_levels, &with_trailing);
        assert_eq!(
            read_alp(
                &trailing_page,
                value_type,
                6,
                true,
                0,
                6,
                CODEC_UNCOMPRESSED
            ),
            Err(ReadError::ValuesSize {
                offset: CHUNK_OFFSET,
                values: 6,
                expected: 7,
                found: 8,
            })
        );
    }
}

#[test]
fn alp_value_count_is_held_to_the_pages_values() {
    let f32_type = AlpType::Float;
    let count_error =
        |value_count, read| Err(alp_error(AlpError::ValueCount { value_count, read }));
    let vals: Vec<u32> = (0_u16..11).map(|i| f32::from(i).to_bits()).collect();

    // Required page with too few or too many ALP values: checked at page open.
    let short_req = alp_v2_page(
        10,
        0,
        &[],
        &AlpPageSpec::from_raw_f32(&vals[..9], 3).encode(),
    );
    assert_eq!(
        read_alp(&short_req, f32_type, 10, false, 0, 10, CODEC_UNCOMPRESSED),
        count_error(9, 10)
    );
    let long_req = alp_v2_page(
        10,
        0,
        &[],
        &AlpPageSpec::from_raw_f32(&vals[..11], 3).encode(),
    );
    assert_eq!(
        read_alp(&long_req, f32_type, 10, false, 0, 10, CODEC_UNCOMPRESSED),
        count_error(11, 10)
    );

    // All-null page whose ALP header declares 1 value: rejected at page open.
    let all_null_levels = [20_u8, 0];
    let non_empty_null = alp_v2_page(
        10,
        10,
        &all_null_levels,
        &AlpPageSpec::from_raw_f32(&vals[..1], 3).encode(),
    );
    assert_eq!(
        read_alp(
            &non_empty_null,
            f32_type,
            10,
            true,
            0,
            10,
            CODEC_UNCOMPRESSED
        ),
        count_error(1, 0)
    );

    // Nullable mixed page (`LEVELS` has 5 valid rows): too few values fails when the 5th
    // valid value is requested; too many values fails at page end.
    let short_mixed = alp_v2_page(
        10,
        5,
        &LEVELS,
        &AlpPageSpec::from_raw_f32(&vals[..4], 3).encode(),
    );
    assert_eq!(
        read_alp(&short_mixed, f32_type, 10, true, 0, 10, CODEC_UNCOMPRESSED),
        count_error(4, 5)
    );
    let long_mixed = alp_v2_page(
        10,
        5,
        &LEVELS,
        &AlpPageSpec::from_raw_f32(&vals[..6], 3).encode(),
    );
    assert_eq!(
        read_alp(&long_mixed, f32_type, 10, true, 0, 10, CODEC_UNCOMPRESSED),
        count_error(6, 5)
    );
}

#[test]
fn v1_bit_packed_levels_with_alp_values() {
    // 8 rows, BIT_PACKED definition levels: MSB-first `0b1010_1010` = valid at 0, 2, 4, 6.
    let f32_vals: [u32; 4] = [
        1.5_f32.to_bits(),
        (-2.5_f32).to_bits(),
        0x7FC0_ABCD,
        0.0_f32.to_bits(),
    ];
    let stream = AlpPageSpec::from_raw_f32(&f32_vals, 3).encode();
    let mut body = vec![0b1010_1010_u8];
    body.extend_from_slice(&stream);
    let expected: Vec<Option<Vec<u8>>> = (0..8)
        .map(|row| (row % 2 == 0).then(|| f32_vals[row / 2].to_le_bytes().to_vec()))
        .collect();

    for (compressed, codec) in [(false, CODEC_UNCOMPRESSED), (true, CODEC_SNAPPY)] {
        let page = v1_bit_packed_page(8, ALP_ENCODING, &body, compressed);
        assert_eq!(
            read_alp(&page, AlpType::Float, 8, true, 0, 3, codec),
            Ok(expected.clone())
        );
    }
}

#[test]
fn malformed_alp_sections_surface_as_read_error_alp() {
    // Bad compression mode in header.
    let mut bad_hdr = empty_alp_header(10);
    bad_hdr[0] = 7;
    let page = alp_v2_page(4, 0, &[], &bad_hdr);
    assert_eq!(
        read_alp(&page, AlpType::Float, 4, false, 0, 4, CODEC_UNCOMPRESSED),
        Err(alp_error(AlpError::UnsupportedCompressionMode { mode: 7 }))
    );

    // Out-of-bounds exception position inside a vector.
    let bad_exc = AlpPageSpec {
        value_type: AlpType::Double,
        log_vector_size: 3,
        vectors: vec![AlpVectorSpec {
            exponent: 0,
            factor: 0,
            frame_of_reference: 0,
            bit_width: 0,
            deltas: vec![0; 4],
            exceptions: vec![(4, 0)],
        }],
    }
    .encode();
    let exc_page = alp_v2_page(4, 0, &[], &bad_exc);
    assert_eq!(
        read_alp(
            &exc_page,
            AlpType::Double,
            4,
            false,
            0,
            4,
            CODEC_UNCOMPRESSED
        ),
        Err(alp_error(AlpError::ExceptionOutOfBounds {
            position: 4,
            vector_len: 4,
        }))
    );
}

#[test]
fn alp_in_non_float_chunks_is_encoding_not_allowed() {
    let stream = AlpPageSpec::from_raw_f32(&[0, 1], 3).encode();
    let page = alp_v2_page(2, 0, &[], &stream);

    let cases = [
        ColumnSpec::int32(),
        ColumnSpec::int64(),
        ColumnSpec::fixed(4),
        ColumnSpec::fixed(8),
        ColumnSpec::byte_array(),
        ColumnSpec::boolean(),
        ColumnSpec::int96(),
    ];

    let mut codecs = Codecs::new();
    for spec in cases {
        let raw = wrap_raw_chunk(&page, 2, spec);
        let mut reader = raw.reader(ReadOptions::new());
        let mut values = [0_u8; 32];
        let mut offsets = [0_u8; 12];
        let mut output = ColumnOutput::new(&mut values).with_offsets(&mut offsets);
        assert_eq!(
            reader.read(raw.bytes(), &mut codecs, &mut output, 2),
            Err(ReadError::EncodingNotAllowed {
                offset: CHUNK_OFFSET,
                encoding: Encoding::Alp,
            }),
            "{spec:?}"
        );
    }
}
