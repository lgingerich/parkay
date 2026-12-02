//! Unit and property tests for [`AlpDecoder`]: every [`AlpError`] path, two-step IEEE-754
//! decimal scaling, exact NaN payload preservation, `bit_width == 0`, 32/64-bit wrapping
//! FOR addition, arbitrary unaligned batch sizes and O(1) skips, and proptest round-trips.

use proptest::prelude::*;

use super::test_support::{AlpPageSpec, AlpVectorSpec, empty_header};
use super::{ALP_HEADER_SIZE, AlpDecoder, AlpValueType};
use crate::kernel::AlpError;

fn decode_in_batches(
    stream: &[u8],
    value_type: AlpValueType,
    skip: u32,
    batch_values: usize,
) -> Result<(Vec<u8>, AlpDecoder), AlpError> {
    let mut decoder = AlpDecoder::new(stream, value_type)?;
    decoder.skip(stream, skip)?;
    let value_size = value_type.value_size();
    let remaining = (decoder.value_count() - skip) as usize;
    let mut out = Vec::with_capacity(remaining * value_size);
    let mut done = 0;
    while done < remaining {
        let take = batch_values.min(remaining - done);
        let mut buf = vec![0xA5_u8; take * value_size];
        decoder.decode(stream, &mut buf)?;
        out.extend_from_slice(&buf);
        done += take;
    }
    decoder.check_values_read()?;
    Ok((out, decoder))
}

#[test]
fn empty_and_zero_element_sections() {
    for value_type in [AlpValueType::Float, AlpValueType::Double] {
        // 0-byte empty section.
        let mut dec = AlpDecoder::new(&[], value_type).unwrap();
        assert_eq!(dec.value_count(), 0);
        assert_eq!(dec.size_read(), 0);
        assert_eq!(dec.check_values_read(), Ok(()));
        assert_eq!(dec.decode(&[], &mut []), Ok(()));
        assert_eq!(dec.skip(&[], 0), Ok(()));
        assert_eq!(
            dec.decode(&[], &mut vec![0_u8; value_type.value_size()]),
            Err(AlpError::ValueCount {
                value_count: 0,
                read: 1,
            })
        );
        assert_eq!(
            dec.skip(&[], 1),
            Err(AlpError::ValueCount {
                value_count: 0,
                read: 1,
            })
        );

        // 7-byte header with num_elements == 0.
        let header = empty_header(10);
        let mut hdr_dec = AlpDecoder::new(&header, value_type).unwrap();
        assert_eq!(hdr_dec.value_count(), 0);
        assert_eq!(hdr_dec.size_read(), ALP_HEADER_SIZE as u64);
        assert_eq!(hdr_dec.check_values_read(), Ok(()));
        assert_eq!(hdr_dec.decode(&header, &mut []), Ok(()));
        assert_eq!(hdr_dec.skip(&header, 0), Ok(()));
    }
}

#[test]
fn header_error_paths() {
    for value_type in [AlpValueType::Float, AlpValueType::Double] {
        // Truncated header (1..7 bytes).
        for len in 1..ALP_HEADER_SIZE {
            assert_eq!(
                AlpDecoder::new(&vec![0_u8; len], value_type),
                Err(AlpError::UnexpectedEof),
                "len {len}"
            );
        }
        // Unsupported compression_mode != 0.
        let mut bad_mode = empty_header(10);
        bad_mode[0] = 1;
        assert_eq!(
            AlpDecoder::new(&bad_mode, value_type),
            Err(AlpError::UnsupportedCompressionMode { mode: 1 })
        );
        // Unsupported integer_encoding != 0.
        let mut bad_int = empty_header(10);
        bad_int[1] = 2;
        assert_eq!(
            AlpDecoder::new(&bad_int, value_type),
            Err(AlpError::UnsupportedIntegerEncoding { encoding: 2 })
        );
        // Invalid log_vector_size outside 3..=15.
        for bad_log in [0_u8, 1, 2, 16, 31, 255] {
            let mut bad = empty_header(bad_log);
            bad[2] = bad_log;
            assert_eq!(
                AlpDecoder::new(&bad, value_type),
                Err(AlpError::InvalidLogVectorSize {
                    log_vector_size: bad_log,
                })
            );
        }
        // Negative num_elements.
        for neg in [-1_i32, -100, i32::MIN] {
            let mut bad = empty_header(10);
            bad[3..7].copy_from_slice(&neg.to_le_bytes());
            assert_eq!(
                AlpDecoder::new(&bad, value_type),
                Err(AlpError::NegativeElementCount { count: neg })
            );
        }
        // Offset table truncated: 1 element needs 1 offset (4 bytes), only 3 bytes present.
        let mut short_offsets = empty_header(10);
        short_offsets[3..7].copy_from_slice(&1_i32.to_le_bytes());
        short_offsets.extend_from_slice(&[0_u8; 3]);
        assert_eq!(
            AlpDecoder::new(&short_offsets, value_type),
            Err(AlpError::UnexpectedEof)
        );
    }
}

fn decode_first(stream: &[u8], value_type: AlpValueType) -> Result<(), AlpError> {
    let mut dec = AlpDecoder::new(stream, value_type)?;
    dec.decode(stream, &mut vec![0_u8; value_type.value_size()])
}

fn sample_valid_spec() -> AlpVectorSpec {
    AlpVectorSpec {
        exponent: 2,
        factor: 1,
        frame_of_reference: 10,
        bit_width: 4,
        deltas: vec![0, 1, 2, 3, 4, 5, 6, 7],
        exceptions: vec![(3, 0x3F80_0000)],
    }
}

#[test]
fn vector_offset_and_truncation_errors() {
    for value_type in [AlpValueType::Float, AlpValueType::Double] {
        let valid_spec = sample_valid_spec();
        let valid_stream = AlpPageSpec {
            value_type,
            log_vector_size: 3,
            vectors: vec![valid_spec.clone()],
        }
        .encode();

        // 1. Offset[0] != offsets_size (4).
        let mut bad_off0 = valid_stream.clone();
        bad_off0[7..11].copy_from_slice(&5_u32.to_le_bytes());
        assert_eq!(
            decode_first(&bad_off0, value_type),
            Err(AlpError::InvalidVectorOffset {
                vector_index: 0,
                offset: 5,
            })
        );

        // 2. Non-monotonic offset[1] < offset[0] in a 2-vector page.
        let two_vec = AlpPageSpec {
            value_type,
            log_vector_size: 3,
            vectors: vec![valid_spec.clone(), valid_spec],
        }
        .encode();
        let mut non_mono = two_vec.clone();
        non_mono[11..15].copy_from_slice(&7_u32.to_le_bytes());
        assert_eq!(
            decode_first(&non_mono, value_type),
            Err(AlpError::InvalidVectorOffset {
                vector_index: 1,
                offset: 7,
            })
        );

        // 3. offset[1] > body.len().
        let mut oob_off = two_vec;
        oob_off[11..15].copy_from_slice(&999_999_u32.to_le_bytes());
        assert_eq!(
            decode_first(&oob_off, value_type),
            Err(AlpError::InvalidVectorOffset {
                vector_index: 1,
                offset: 999_999,
            })
        );

        // 4. Truncated vector header.
        let mut short_vec = valid_stream[..ALP_HEADER_SIZE + 4 + 3].to_vec();
        assert_eq!(
            decode_first(&short_vec, value_type),
            Err(AlpError::UnexpectedEof)
        );
        short_vec.truncate(ALP_HEADER_SIZE + 4);
        assert_eq!(
            decode_first(&short_vec, value_type),
            Err(AlpError::UnexpectedEof)
        );
    }
}

#[test]
fn vector_field_and_bounds_errors() {
    for value_type in [AlpValueType::Float, AlpValueType::Double] {
        let value_size = value_type.value_size();
        let valid_stream = AlpPageSpec {
            value_type,
            log_vector_size: 3,
            vectors: vec![sample_valid_spec()],
        }
        .encode();

        // 5. InvalidExponent (> 10 for FLOAT, > 18 for DOUBLE).
        let exp_max = match value_type {
            AlpValueType::Float => 10,
            AlpValueType::Double => 18,
        };
        let mut bad_exp = valid_stream.clone();
        bad_exp[ALP_HEADER_SIZE + 4] = exp_max + 1;
        assert_eq!(
            decode_first(&bad_exp, value_type),
            Err(AlpError::InvalidExponent {
                exponent: exp_max + 1,
                exponent_max: exp_max,
            })
        );

        // 6. InvalidFactor (> exponent).
        let mut bad_fac = valid_stream.clone();
        bad_fac[ALP_HEADER_SIZE + 4] = 2;
        bad_fac[ALP_HEADER_SIZE + 5] = 3;
        assert_eq!(
            decode_first(&bad_fac, value_type),
            Err(AlpError::InvalidFactor {
                factor: 3,
                exponent: 2,
            })
        );

        // 7. TooManyExceptions (> vector_len = 8).
        let mut bad_exc_count = valid_stream.clone();
        bad_exc_count[ALP_HEADER_SIZE + 6..ALP_HEADER_SIZE + 8]
            .copy_from_slice(&9_u16.to_le_bytes());
        assert_eq!(
            decode_first(&bad_exc_count, value_type),
            Err(AlpError::TooManyExceptions {
                exception_count: 9,
                vector_len: 8,
            })
        );

        // 8. InvalidBitWidth (> 32 for FLOAT, > 64 for DOUBLE).
        let bw_max = match value_type {
            AlpValueType::Float => 32,
            AlpValueType::Double => 64,
        };
        let bw_offset = ALP_HEADER_SIZE + 4 + 4 + value_size;
        let mut bad_bw = valid_stream;
        bad_bw[bw_offset] = bw_max + 1;
        assert_eq!(
            decode_first(&bad_bw, value_type),
            Err(AlpError::InvalidBitWidth {
                bit_width: bw_max + 1,
                bit_width_max: bw_max,
            })
        );
    }
}

#[test]
fn vector_size_and_value_count_errors() {
    for value_type in [AlpValueType::Float, AlpValueType::Double] {
        let value_size = value_type.value_size();
        let valid_stream = AlpPageSpec {
            value_type,
            log_vector_size: 3,
            vectors: vec![sample_valid_spec()],
        }
        .encode();

        // 9. VectorSizeMismatch (trailing byte or missing byte).
        let expected_vec_len = u32::try_from(valid_stream.len() - ALP_HEADER_SIZE - 4).unwrap();
        let mut extra_byte = valid_stream.clone();
        extra_byte.push(0);
        assert_eq!(
            decode_first(&extra_byte, value_type),
            Err(AlpError::VectorSizeMismatch {
                expected: expected_vec_len,
                found: expected_vec_len + 1,
            })
        );
        let short_by_one = &valid_stream[..valid_stream.len() - 1];
        assert_eq!(
            decode_first(short_by_one, value_type),
            Err(AlpError::VectorSizeMismatch {
                expected: expected_vec_len,
                found: expected_vec_len - 1,
            })
        );

        // 10. ExceptionOutOfBounds (position >= vector_len).
        let oob_exc = AlpPageSpec {
            value_type,
            log_vector_size: 3,
            vectors: vec![AlpVectorSpec {
                exponent: 0,
                factor: 0,
                frame_of_reference: 0,
                bit_width: 0,
                deltas: vec![0; 5],
                exceptions: vec![(5, 0)],
            }],
        }
        .encode();
        assert_eq!(
            decode_first(&oob_exc, value_type),
            Err(AlpError::ExceptionOutOfBounds {
                position: 5,
                vector_len: 5,
            })
        );

        // 11. ValueCount when asking for more values than remain.
        let mut dec = AlpDecoder::new(&valid_stream, value_type).unwrap();
        assert_eq!(
            dec.decode(&valid_stream, &mut vec![0_u8; 9 * value_size]),
            Err(AlpError::ValueCount {
                value_count: 8,
                read: 9,
            })
        );
        assert_eq!(
            dec.skip(&valid_stream, 9),
            Err(AlpError::ValueCount {
                value_count: 8,
                read: 9,
            })
        );
    }
}

#[test]
fn two_step_decimal_multiplication_is_exact() {
    // Demonstrate a case where `((n as f64) * 10^f) * 10^-e` differs by 1 ULP from
    // `(n as f64) * 10^(f - e)` when `f > 0` and `e > f`.
    let mut found_diff_f64 = false;
    for e in 2_u8..=18 {
        for f in 1_u8..e {
            for n in [1_i64, 3, 7, 19, 123_456_789] {
                #[expect(clippy::cast_precision_loss, reason = "testing exact ALP formula")]
                let two_step = ((n as f64) * super::POW10_F64[usize::from(f)])
                    * super::NEG_POW10_F64[usize::from(e)];
                #[expect(clippy::cast_precision_loss, reason = "testing exact ALP formula")]
                let collapsed = (n as f64) * super::NEG_POW10_F64[usize::from(e - f)];
                if two_step.to_bits() != collapsed.to_bits() {
                    found_diff_f64 = true;
                    let page = AlpPageSpec {
                        value_type: AlpValueType::Double,
                        log_vector_size: 3,
                        vectors: vec![AlpVectorSpec {
                            exponent: e,
                            factor: f,
                            frame_of_reference: n.cast_unsigned(),
                            bit_width: 0,
                            deltas: vec![0; 8],
                            exceptions: vec![],
                        }],
                    };
                    let stream = page.encode();
                    let (decoded, _) =
                        decode_in_batches(&stream, AlpValueType::Double, 0, 8).unwrap();
                    assert_eq!(decoded, page.expected_bytes());
                    assert_eq!(&decoded[..8], &two_step.to_le_bytes());
                    break;
                }
            }
            if found_diff_f64 {
                break;
            }
        }
        if found_diff_f64 {
            break;
        }
    }
    assert!(
        found_diff_f64,
        "expected to find at least one f64 case where 2-step != 1-step"
    );

    // Same check for f32.
    let mut found_diff_f32 = false;
    for e in 2_u8..=10 {
        for f in 1_u8..e {
            for n in [1_i32, 3, 7, 19, 123_456] {
                #[expect(clippy::cast_precision_loss, reason = "testing exact ALP formula")]
                let two_step = ((n as f32) * super::POW10_F32[usize::from(f)])
                    * super::NEG_POW10_F32[usize::from(e)];
                #[expect(clippy::cast_precision_loss, reason = "testing exact ALP formula")]
                let collapsed = (n as f32) * super::NEG_POW10_F32[usize::from(e - f)];
                if two_step.to_bits() != collapsed.to_bits() {
                    found_diff_f32 = true;
                    let page = AlpPageSpec {
                        value_type: AlpValueType::Float,
                        log_vector_size: 3,
                        vectors: vec![AlpVectorSpec {
                            exponent: e,
                            factor: f,
                            frame_of_reference: u64::from(n.cast_unsigned()),
                            bit_width: 0,
                            deltas: vec![0; 8],
                            exceptions: vec![],
                        }],
                    };
                    let stream = page.encode();
                    let (decoded, _) =
                        decode_in_batches(&stream, AlpValueType::Float, 0, 8).unwrap();
                    assert_eq!(decoded, page.expected_bytes());
                    assert_eq!(&decoded[..4], &two_step.to_le_bytes());
                    break;
                }
            }
            if found_diff_f32 {
                break;
            }
        }
        if found_diff_f32 {
            break;
        }
    }
    assert!(
        found_diff_f32,
        "expected to find at least one f32 case where 2-step != 1-step"
    );
}

#[test]
fn special_ieee754_bits_and_unsorted_exceptions_are_preserved() {
    let f32_specials: [u32; 8] = [
        0x7FC0_0000, // quiet NaN
        0x7FC0_DEAD, // custom NaN payload
        0xFFC0_0001, // negative NaN with payload
        0x7F80_0001, // signaling NaN
        0x7F80_0000, // +Inf
        0xFF80_0000, // -Inf
        0x8000_0000, // -0.0
        0x0000_0001, // smallest positive subnormal
    ];
    // Place exceptions in unsorted order across a 16-element vector.
    let f32_exceptions: Vec<(u16, u64)> = vec![
        (15, u64::from(f32_specials[0])),
        (0, u64::from(f32_specials[1])),
        (9, u64::from(f32_specials[2])),
        (2, u64::from(f32_specials[3])),
        (14, u64::from(f32_specials[4])),
        (7, u64::from(f32_specials[5])),
        (8, u64::from(f32_specials[6])),
        (5, u64::from(f32_specials[7])),
    ];
    let page_f32 = AlpPageSpec {
        value_type: AlpValueType::Float,
        log_vector_size: 4, // 16
        vectors: vec![AlpVectorSpec {
            exponent: 3,
            factor: 1,
            frame_of_reference: u64::from((-500_i32).cast_unsigned()),
            bit_width: 5,
            deltas: (0..16).collect(),
            exceptions: f32_exceptions,
        }],
    };
    let stream = page_f32.encode();
    let expected = page_f32.expected_bytes();
    for skip in [0, 1, 5, 7, 8, 9, 15] {
        for batch in [1, 3, 7, 8, 16] {
            let (got, _) = decode_in_batches(&stream, AlpValueType::Float, skip, batch).unwrap();
            assert_eq!(
                got,
                expected[skip as usize * 4..],
                "f32 skip={skip} batch={batch}"
            );
        }
    }

    let f64_specials: [u64; 8] = [
        0x7FF8_0000_0000_0000, // quiet NaN
        0x7FF8_00DE_ADBE_EF00, // custom NaN payload
        0xFFF8_0000_0000_0001, // negative NaN with payload
        0x7FF0_0000_0000_0001, // signaling NaN
        0x7FF0_0000_0000_0000, // +Inf
        0xFFF0_0000_0000_0000, // -Inf
        0x8000_0000_0000_0000, // -0.0
        0x0000_0000_0000_0001, // smallest positive subnormal
    ];
    let f64_exceptions: Vec<(u16, u64)> = vec![
        (11, f64_specials[0]),
        (1, f64_specials[1]),
        (10, f64_specials[2]),
        (0, f64_specials[3]),
        (6, f64_specials[4]),
        (9, f64_specials[5]),
        (4, f64_specials[6]),
        (12, f64_specials[7]),
    ];
    let page_f64 = AlpPageSpec {
        value_type: AlpValueType::Double,
        log_vector_size: 4, // 16, partial tail of 13
        vectors: vec![AlpVectorSpec {
            exponent: 18,
            factor: 6,
            frame_of_reference: (-1_000_000_000_000_i64).cast_unsigned(),
            bit_width: 64,
            deltas: (0_u64..13)
                .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                .collect(),
            exceptions: f64_exceptions,
        }],
    };
    let f64_stream = page_f64.encode();
    let f64_expected = page_f64.expected_bytes();
    for skip in [0, 1, 4, 7, 8, 12] {
        for batch in [1, 3, 7, 8, 13] {
            let (got, _) =
                decode_in_batches(&f64_stream, AlpValueType::Double, skip, batch).unwrap();
            assert_eq!(
                got,
                f64_expected[skip as usize * 8..],
                "f64 skip={skip} batch={batch}"
            );
        }
    }
}

#[test]
fn multi_vector_skips_and_size_read() {
    // 3 vectors of size 16 + 1 partial tail of 5 = 53 elements, spanning bit widths 0, 7, 32, 13.
    let page = AlpPageSpec {
        value_type: AlpValueType::Float,
        log_vector_size: 4,
        vectors: vec![
            AlpVectorSpec {
                exponent: 0,
                factor: 0,
                frame_of_reference: 42,
                bit_width: 0,
                deltas: vec![0; 16],
                exceptions: vec![(3, 0x7FC0_1234)],
            },
            AlpVectorSpec {
                exponent: 4,
                factor: 2,
                frame_of_reference: u64::from((i32::MAX - 5).cast_unsigned()),
                bit_width: 7,
                deltas: (0..16).map(|i| (i * 7) & 0x7F).collect(),
                exceptions: vec![],
            },
            AlpVectorSpec {
                exponent: 10,
                factor: 0,
                frame_of_reference: u64::from(i32::MIN.cast_unsigned()),
                bit_width: 32,
                deltas: (0..16)
                    .map(|i| u64::from(0xFFFF_FFF0_u32.wrapping_add(i)))
                    .collect(),
                exceptions: vec![(0, 0x8000_0000), (15, 0xFF80_0000)],
            },
            AlpVectorSpec {
                exponent: 1,
                factor: 1,
                frame_of_reference: 0,
                bit_width: 13,
                deltas: vec![1, 17, 4095, 8191, 2],
                exceptions: vec![(4, 0x3F80_0000)],
            },
        ],
    };
    let stream = page.encode();
    let expected = page.expected_bytes();

    // Skipping across every single possible start index, including jumping directly to the end.
    for skip in 0..=53_u32 {
        for batch in [1, 5, 16, 53] {
            let (got, dec) = decode_in_batches(&stream, AlpValueType::Float, skip, batch).unwrap();
            assert_eq!(
                got,
                expected[skip as usize * 4..],
                "skip={skip} batch={batch}"
            );
            assert_eq!(
                dec.size_read(),
                stream.len() as u64,
                "skip={skip} batch={batch}"
            );
        }
    }

    // Skipping to the immediately next vector still detects a gap in the offset table.
    let mut bad_next = stream.clone();
    // Corrupt vector 1's offset by +1 while keeping it in bounds.
    let off1 = u32::from_le_bytes(bad_next[11..15].try_into().unwrap());
    bad_next[11..15].copy_from_slice(&(off1 + 1).to_le_bytes());
    let mut dec = AlpDecoder::new(&bad_next, AlpValueType::Float).unwrap();
    // Vector 0 hasn't been parsed yet; skipping into vector 0 catches nothing wrong with off1,
    // then reading 1 element loads vector 0 whose `end` is `off1 + 1` -> VectorSizeMismatch.
    assert!(matches!(
        dec.decode(&bad_next, &mut [0_u8; 4]),
        Err(AlpError::VectorSizeMismatch { .. })
    ));

    // If vector 0's offset itself is shifted by +1, skipping 3 elements within vector 0
    // catches InvalidVectorOffset immediately on skip.
    let mut bad_off0 = stream;
    let off0 = u32::from_le_bytes(bad_off0[7..11].try_into().unwrap());
    bad_off0[7..11].copy_from_slice(&(off0 + 1).to_le_bytes());
    let mut off0_dec = AlpDecoder::new(&bad_off0, AlpValueType::Float).unwrap();
    assert_eq!(
        off0_dec.skip(&bad_off0, 3),
        Err(AlpError::InvalidVectorOffset {
            vector_index: 0,
            offset: off0 + 1,
        })
    );
}

#[test]
fn all_bit_widths_round_trip() {
    // Test every legal bit width for FLOAT (0..=32) and DOUBLE (0..=64) across both
    // aligned (> 128 elements) and partial-tail lengths.
    for bw in 0_u8..=32 {
        let mask = if bw == 0 {
            0
        } else if bw == 32 {
            u64::from(u32::MAX)
        } else {
            (1_u64 << bw) - 1
        };
        let len = 141_usize; // crosses 128-element tile + partial tail
        let deltas: Vec<u64> = (0..len)
            .map(|i| ((i as u64).wrapping_mul(0x9E37_79B9) ^ 0xA5A5_5A5A) & mask)
            .collect();
        let page = AlpPageSpec {
            value_type: AlpValueType::Float,
            log_vector_size: 8, // 256
            vectors: vec![AlpVectorSpec {
                exponent: bw % 11,
                factor: (bw % 11) / 2,
                frame_of_reference: u64::from(0x1234_5678_u32.wrapping_mul(u32::from(bw) + 1)),
                bit_width: bw,
                deltas,
                exceptions: vec![(0, 0x7FC0_0001), (140, 0x8000_0000)],
            }],
        };
        let stream = page.encode();
        let expected = page.expected_bytes();
        let (got, dec) = decode_in_batches(&stream, AlpValueType::Float, 0, len).unwrap();
        assert_eq!(got, expected, "f32 bw={bw}");
        assert_eq!(dec.size_read(), stream.len() as u64);
        // Also test unaligned start (skip 3) + unaligned batch (19).
        let (got_unaligned, _) = decode_in_batches(&stream, AlpValueType::Float, 3, 19).unwrap();
        assert_eq!(got_unaligned, expected[12..], "f32 unaligned bw={bw}");
    }

    for bw in 0_u8..=64 {
        let mask = if bw == 0 {
            0
        } else if bw == 64 {
            u64::MAX
        } else {
            (1_u64 << bw) - 1
        };
        let len = 141_usize;
        let deltas: Vec<u64> = (0..len)
            .map(|i| {
                ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_A5A5_5A5A) & mask
            })
            .collect();
        let page = AlpPageSpec {
            value_type: AlpValueType::Double,
            log_vector_size: 8, // 256
            vectors: vec![AlpVectorSpec {
                exponent: bw % 19,
                factor: (bw % 19) / 2,
                frame_of_reference: 0x1234_5678_9ABC_DEF0_u64.wrapping_mul(u64::from(bw) + 1),
                bit_width: bw,
                deltas,
                exceptions: vec![(0, 0x7FF8_0000_0000_0001), (140, 0x8000_0000_0000_0000)],
            }],
        };
        let stream = page.encode();
        let expected = page.expected_bytes();
        let (got, dec) = decode_in_batches(&stream, AlpValueType::Double, 0, len).unwrap();
        assert_eq!(got, expected, "f64 bw={bw}");
        assert_eq!(dec.size_read(), stream.len() as u64);
        let (got_unaligned, _) = decode_in_batches(&stream, AlpValueType::Double, 3, 19).unwrap();
        assert_eq!(got_unaligned, expected[24..], "f64 unaligned bw={bw}");
    }
}

fn arb_vector(value_type: AlpValueType, len: usize) -> impl Strategy<Value = AlpVectorSpec> {
    let exp_max = match value_type {
        AlpValueType::Float => 10_u8,
        AlpValueType::Double => 18_u8,
    };
    let bw_max = match value_type {
        AlpValueType::Float => 32_u8,
        AlpValueType::Double => 64_u8,
    };
    (0..=exp_max, 0..=bw_max, any::<u64>()).prop_flat_map(move |(exponent, bit_width, for_val)| {
        let mask = if bit_width == 0 {
            0
        } else if bit_width == 64 {
            u64::MAX
        } else {
            (1_u64 << bit_width) - 1
        };
        let max_exc = len.min(8);
        (
            0..=exponent,
            proptest::collection::vec(any::<u64>().prop_map(move |v| v & mask), len),
            proptest::collection::vec((0..u16::try_from(len).unwrap(), any::<u64>()), 0..=max_exc),
        )
            .prop_map(move |(factor, deltas, exceptions)| AlpVectorSpec {
                exponent,
                factor,
                frame_of_reference: for_val,
                bit_width,
                deltas,
                exceptions,
            })
    })
}

fn arb_page(value_type: AlpValueType) -> impl Strategy<Value = AlpPageSpec> {
    (3_u8..=6, 0_usize..=200).prop_flat_map(move |(log_vector_size, total_elems)| {
        let vector_size = 1_usize << log_vector_size;
        let mut lengths = Vec::new();
        let mut rem = total_elems;
        while rem > 0 {
            let take = rem.min(vector_size);
            lengths.push(take);
            rem -= take;
        }
        let vec_strats: Vec<_> = lengths
            .into_iter()
            .map(|len| arb_vector(value_type, len))
            .collect();
        vec_strats.prop_map(move |vectors| AlpPageSpec {
            value_type,
            log_vector_size,
            vectors,
        })
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn prop_alp_f32_round_trip_arbitrary_ops(
        page in arb_page(AlpValueType::Float),
        ops in proptest::collection::vec((any::<bool>(), 0_u32..40), 1..20),
    ) {
        let stream = page.encode();
        let expected = page.expected_bytes();
        let total = page.num_elements();
        let mut dec = AlpDecoder::new(&stream, AlpValueType::Float).unwrap();
        let mut pos = 0_u32;
        for (is_skip, step) in ops {
            let take = step.min(total - pos);
            if is_skip {
                dec.skip(&stream, take).unwrap();
            } else {
                let mut buf = vec![0_u8; take as usize * 4];
                dec.decode(&stream, &mut buf).unwrap();
                let start = pos as usize * 4;
                prop_assert_eq!(&buf[..], &expected[start..start + take as usize * 4]);
            }
            pos += take;
            if pos == total {
                break;
            }
        }
        if pos < total {
            let rem = total - pos;
            let mut buf = vec![0_u8; rem as usize * 4];
            dec.decode(&stream, &mut buf).unwrap();
            prop_assert_eq!(&buf[..], &expected[pos as usize * 4..]);
        }
        prop_assert_eq!(dec.check_values_read(), Ok(()));
        prop_assert_eq!(dec.size_read(), stream.len() as u64);
    }

    #[test]
    fn prop_alp_f64_round_trip_arbitrary_ops(
        page in arb_page(AlpValueType::Double),
        ops in proptest::collection::vec((any::<bool>(), 0_u32..40), 1..20),
    ) {
        let stream = page.encode();
        let expected = page.expected_bytes();
        let total = page.num_elements();
        let mut dec = AlpDecoder::new(&stream, AlpValueType::Double).unwrap();
        let mut pos = 0_u32;
        for (is_skip, step) in ops {
            let take = step.min(total - pos);
            if is_skip {
                dec.skip(&stream, take).unwrap();
            } else {
                let mut buf = vec![0_u8; take as usize * 8];
                dec.decode(&stream, &mut buf).unwrap();
                let start = pos as usize * 8;
                prop_assert_eq!(&buf[..], &expected[start..start + take as usize * 8]);
            }
            pos += take;
            if pos == total {
                break;
            }
        }
        if pos < total {
            let rem = total - pos;
            let mut buf = vec![0_u8; rem as usize * 8];
            dec.decode(&stream, &mut buf).unwrap();
            prop_assert_eq!(&buf[..], &expected[pos as usize * 8..]);
        }
        prop_assert_eq!(dec.check_values_read(), Ok(()));
        prop_assert_eq!(dec.size_read(), stream.len() as u64);
    }
}
