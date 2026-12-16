//! Wire-level tests of the RLE/bit-packed hybrid decoders: what each front end returns
//! for a stream, never what the symbols mean.

use proptest::prelude::*;

use super::*;
use crate::errors::RleError;
use crate::primitives::pack_lsb_u32;

fn write_varint(out: &mut Vec<u8>, value: u32) {
    crate::primitives::varint::test_support::write_uleb128(out, u64::from(value));
}

fn bit_at(bytes: &[u8], index: usize) -> bool {
    (bytes[index >> 3] >> (index & 7)) & 1 != 0
}

/// Test-only run description for generating arbitrary legal 1-bit RLE/bit-packed
/// streams, including streams arrow-rs never writes (runs of length 1, bit-packed runs of
/// no groups, padded final bit-packed groups).
#[derive(Debug, Clone)]
enum TestRun {
    Repeated { value: bool, count: u32 },
    BitPacked { bytes: Vec<u8> },
}

fn serialize_runs(runs: &[TestRun]) -> (Vec<u8>, Vec<bool>) {
    let mut encoded = Vec::new();
    let mut expected = Vec::new();
    for run in runs {
        match run {
            TestRun::Repeated { value, count } => {
                write_varint(&mut encoded, count << 1);
                encoded.push(u8::from(*value));
                expected.extend(std::iter::repeat_n(*value, *count as usize));
            }
            TestRun::BitPacked { bytes } => {
                let groups = u32::try_from(bytes.len()).unwrap();
                write_varint(&mut encoded, (groups << 1) | 1);
                encoded.extend_from_slice(bytes);
                for &byte in bytes {
                    for bit in 0..8 {
                        expected.push((byte >> bit) & 1 != 0);
                    }
                }
            }
        }
    }
    (encoded, expected)
}

#[derive(Debug, Clone)]
pub(crate) enum GeneralTestRun {
    Repeated { value: u32, count: u32 },
    BitPacked { values: Vec<u32> },
}

/// Encodes `runs` of `bit_width`-bit values as a hybrid stream, returning it and the
/// values it holds.
pub(crate) fn serialize_general_runs(
    runs: &[GeneralTestRun],
    bit_width: u8,
) -> (Vec<u8>, Vec<u32>) {
    let mask = if bit_width == 0 {
        0_u32
    } else if bit_width == 32 {
        u32::MAX
    } else {
        (1_u32 << bit_width) - 1
    };
    let byte_width = usize::from(bit_width.div_ceil(8));
    let mut encoded = Vec::new();
    let mut expected = Vec::new();
    for run in runs {
        match run {
            GeneralTestRun::Repeated { value, count } => {
                let v = value & mask;
                write_varint(&mut encoded, count << 1);
                encoded.extend_from_slice(&v.to_le_bytes()[..byte_width]);
                expected.extend(std::iter::repeat_n(v, *count as usize));
            }
            GeneralTestRun::BitPacked { values } => {
                let groups = values.len() / 8;
                let group_count = u32::try_from(groups).unwrap();
                write_varint(&mut encoded, (group_count << 1) | 1);
                let masked: Vec<u32> = values[..groups * 8].iter().map(|&v| v & mask).collect();
                expected.extend_from_slice(&masked);
                encoded.extend_from_slice(&pack_lsb_u32(&masked, bit_width));
            }
        }
    }
    (encoded, expected)
}

/// Packs `values` (`bit_width` in `2..=8`) in deprecated Parquet `BIT_PACKED` MSB-first
/// order, zero-padding the final byte.
pub(crate) fn pack_msb_u8(values: &[u8], bit_width: u8) -> Vec<u8> {
    let total_bits = values.len() * usize::from(bit_width);
    let mut out = vec![0_u8; total_bits.div_ceil(8)];
    let mut bit_pos = 0_usize;
    for &val in values {
        for b in (0..bit_width).rev() {
            let bit = (val >> b) & 1;
            let byte_idx = bit_pos >> 3;
            let shift = 7 - (bit_pos & 7);
            out[byte_idx] |= bit << shift;
            bit_pos += 1;
        }
    }
    out
}

/// Expands a [`ByteRun`] into its symbols in `out`, covering every representation.
pub(crate) fn push_byte_run(out: &mut Vec<u8>, run: ByteRun<'_>) {
    match run {
        ByteRun::Repeated { value, count } => {
            out.extend(std::iter::repeat_n(value, count as usize));
        }
        ByteRun::BitPlanes2 { bit0, bit1, count } => {
            const ODD: u64 = 0xAAAA_AAAA_AAAA_AAAA;
            assert!((1..=64).contains(&count));
            for word in bit0.iter().chain(&bit1) {
                assert_eq!(word & ODD, 0, "a plane bit off the even bits");
            }
            let set = compact_plane(bit0) | compact_plane(bit1);
            assert!(count == 64 || set >> count == 0, "bits past count");
            for index in 0..count as usize {
                let shift = 2 * (index % 32);
                let b0 = u8::try_from((bit0[index / 32] >> shift) & 1).unwrap();
                let b1 = u8::try_from((bit1[index / 32] >> shift) & 1).unwrap();
                out.push(b0 | (b1 << 1));
            }
        }
        ByteRun::Symbols(symbols) => {
            assert!((1..=64).contains(&symbols.len()));
            out.extend_from_slice(symbols);
        }
    }
}

/// Pins a closure's signature to that of a [`ByteRunSink`], which inference alone does
/// not give a closure passed by reference.
fn sink<F: FnMut(ByteRun<'_>) -> Result<(), RleError>>(f: F) -> F {
    f
}

/// Walks `count` symbols of `input` with `decoder`, appending them to `out`.
fn walk_symbols(
    decoder: &mut ByteRleDecoder,
    input: &[u8],
    count: u32,
    out: &mut Vec<u8>,
) -> Result<(), RleError> {
    decoder.walk_runs(
        input,
        count,
        &mut sink(|run| {
            push_byte_run(out, run);
            Ok(())
        }),
    )
}

impl IntRleDecoder {
    /// Decodes exactly `dst.len()` values from `input` into `dst`, each checked to be
    /// below `max_exclusive`.
    fn decode_u32(
        &mut self,
        input: &[u8],
        dst: &mut [u32],
        max_exclusive: u32,
    ) -> Result<(), RleError> {
        let mut done = 0_usize;
        while done < dst.len() {
            let remaining = u32::try_from(dst.len() - done).unwrap();
            match self.decode_next_run(input, &mut dst[done..], remaining, max_exclusive)? {
                RleChunk::Repeated { value, count } => {
                    let count = count as usize;
                    dst[done..done + count].fill(value);
                    done += count;
                }
                RleChunk::Values { count } => {
                    done += count as usize;
                }
            }
        }
        Ok(())
    }
}

#[test]
fn bit_first_repeated_run_reads_past_empty_runs_and_stops_at_a_zero_header() {
    let (repeated, _) = serialize_runs(&[TestRun::Repeated {
        value: true,
        count: 100,
    }]);
    assert_eq!(
        BitRleDecoder::new()
            .peek_repeated_run(&repeated)
            .map(|r| r.map(|run| (run.value(), run.remaining()))),
        Ok(Some((true, 100)))
    );
    let (with_empty, _) = serialize_runs(&[
        TestRun::BitPacked { bytes: vec![] },
        TestRun::Repeated {
            value: false,
            count: 20,
        },
    ]);
    assert_eq!(
        BitRleDecoder::new()
            .peek_repeated_run(&with_empty)
            .map(|r| r.map(|run| (run.value(), run.remaining()))),
        Ok(Some((false, 20)))
    );
    // A zero header is the end of the values, as other readers take it: the runs after
    // it are missing.
    let (with_zero, _) = serialize_runs(&[
        TestRun::Repeated {
            value: false,
            count: 0,
        },
        TestRun::Repeated {
            value: true,
            count: 20,
        },
    ]);
    assert_eq!(
        BitRleDecoder::new()
            .peek_repeated_run(&with_zero)
            .map(|r| r.map(|run| (run.value(), run.remaining()))),
        Err(RleError::UnexpectedEof)
    );
    let (bit_packed, _) = serialize_runs(&[TestRun::BitPacked { bytes: vec![0xA5] }]);
    assert_eq!(
        BitRleDecoder::new()
            .peek_repeated_run(&bit_packed)
            .map(|r| r.map(|run| (run.value(), run.remaining()))),
        Ok(None)
    );
}

#[test]
fn bit_packed_msb_decodes_one_bit_symbols_in_pieces() {
    assert_eq!(
        BitPackedMsb::new(&[0xFF], 13, 1),
        Err(RleError::UnexpectedEof)
    );
    // MSB-first bits: 1,0,1,0,0,1,0,1, 0,1,1,0,1 (last 3 bits are padding).
    let levels = [0b1010_0101, 0b0110_1000];
    let mut decoder = BitPackedMsb::new(&levels, 13, 1).unwrap();
    let mut out = Vec::new();
    {
        let mut collect = sink(|run| {
            push_byte_run(&mut out, run);
            Ok(())
        });
        decoder.walk_runs(&levels, 5, &mut collect).unwrap();
        decoder.walk_runs(&levels, 6, &mut collect).unwrap();
        decoder.walk_runs(&levels, 2, &mut collect).unwrap();
        assert_eq!(
            decoder.walk_runs(&levels, 1, &mut collect),
            Err(RleError::UnexpectedEof)
        );
    }
    assert_eq!(out, [1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 1]);
}

#[test]
fn size_read_ends_at_the_current_run() {
    // A repeated run of 20 `true`s, then a bit-packed run of two groups.
    let stream = [40_u8, 1, 5, 0xAA, 0x55];
    let mut decoder = BitRleDecoder::new();
    assert_eq!(decoder.size_read(), 0);
    // Inside the repeated run, its value read: the run's bytes are read.
    assert_eq!(decoder.skip_bits(&stream, 3), Ok(3));
    assert_eq!(decoder.size_read(), 2);
    assert_eq!(decoder.skip_bits(&stream, 17), Ok(17));
    assert_eq!(decoder.size_read(), 2);
    // Inside the bit-packed run: its groups count whatever was read of them.
    assert_eq!(decoder.skip_bits(&stream, 1), Ok(0));
    assert_eq!(decoder.size_read(), 5);
    assert_eq!(decoder.skip_bits(&stream, 15), Ok(8));
    assert_eq!(decoder.size_read(), 5);
}

#[test]
fn malformed_streams_return_errors() {
    let first_run = |input: &[u8]| {
        BitRleDecoder::new()
            .peek_repeated_run(input)
            .map(|r| r.map(|run| (run.value(), run.remaining())))
    };
    // Empty input.
    assert_eq!(first_run(&[]), Err(RleError::UnexpectedEof));
    // Truncated varint.
    assert_eq!(first_run(&[0x80]), Err(RleError::UnexpectedEof));
    // 5th byte overflow (>= 0x10).
    assert_eq!(
        first_run(&[0x80, 0x80, 0x80, 0x80, 0x10]),
        Err(RleError::HeaderOverflow)
    );
    // Bit-packed group count overflowing `u32` when multiplied by 8.
    let mut overflow_bp = Vec::new();
    write_varint(&mut overflow_bp, ((u32::MAX / 8 + 1) << 1) | 1);
    assert_eq!(first_run(&overflow_bp), Err(RleError::HeaderOverflow));
    // RLE run missing its value byte, in every front end.
    assert_eq!(first_run(&[4]), Err(RleError::UnexpectedEof));
    assert_eq!(
        ByteRleDecoder::new(3)
            .peek_repeated_run(&[4])
            .map(|r| r.map(|run| (run.value(), run.remaining()))),
        Err(RleError::UnexpectedEof)
    );
    assert_eq!(
        IntRleDecoder::new(9).unwrap().skip(&[4, 1], 1),
        Err(RleError::UnexpectedEof)
    );
    // 1-bit RLE run with a value above 1.
    assert_eq!(
        first_run(&[4, 2]),
        Err(RleError::ValueOutOfRange { value: 2, max: 1 })
    );
    // Bit-packed run missing payload bytes.
    let mut decoder = BitRleDecoder::new();
    let mut validity = [0_u8; 1];
    assert_eq!(
        decoder.decode_bits(&[3], &mut validity, 0, 5),
        Err(RleError::UnexpectedEof)
    );
    // Max legal bit-packed group count on a truncated buffer must return UnexpectedEof
    // without overflowing span math on either 32-bit or 64-bit targets.
    let mut huge_bp = Vec::new();
    write_varint(&mut huge_bp, ((u32::MAX / 8) << 1) | 1);
    assert_eq!(
        BitRleDecoder::new().skip_bits(&huge_bp, u32::MAX / 8 * 8),
        Err(RleError::UnexpectedEof)
    );
    let mut huge_validity = [0_u8; 2];
    assert_eq!(
        BitRleDecoder::new().decode_bits(&huge_bp, &mut huge_validity, 0, 16),
        Err(RleError::UnexpectedEof)
    );
}

fn expected_word(bits: &[bool]) -> u64 {
    assert!(bits.len() <= 64);
    let mut word = 0_u64;
    for (i, &bit) in bits.iter().enumerate() {
        if bit {
            word |= 1_u64 << i;
        }
    }
    word
}

fn assert_decode_word_matches(encoded: &[u8], expected: &[bool], bit_offset: u32, count: u32) {
    let mut word_dec = BitRleDecoder::new();
    let mut ref_dec = BitRleDecoder::new();
    if bit_offset > 0 {
        let prefix = word_dec.decode_word(encoded, bit_offset).unwrap();
        assert_eq!(prefix, expected_word(&expected[..bit_offset as usize]));
        let mut ref_buf = [0_u8; 8];
        ref_dec
            .decode_bits_uncounted(encoded, &mut ref_buf, 0, bit_offset)
            .unwrap();
        assert_eq!(word_dec, ref_dec);
    }
    let got = word_dec.decode_word(encoded, count).unwrap();
    let start = bit_offset as usize;
    let want = expected_word(&expected[start..start + count as usize]);
    assert_eq!(got, want, "offset {bit_offset}, count {count}");
    assert!(
        count == 64 || (got >> count) == 0,
        "high bits not zeroed for offset {bit_offset}, count {count}"
    );
    let mut ref_buf = [0_u8; 8];
    ref_dec
        .decode_bits_uncounted(encoded, &mut ref_buf, 0, count)
        .unwrap();
    assert_eq!(got, u64::from_le_bytes(ref_buf));
    assert_eq!(word_dec, ref_dec);
}

#[test]
fn bit_decode_word_covers_all_offsets_and_counts() {
    let payload: Vec<u8> = (0_u8..24)
        .map(|i| i.wrapping_mul(0x5B).wrapping_add(0x3D))
        .collect();
    let (encoded, expected) = serialize_runs(&[
        TestRun::BitPacked { bytes: payload },
        TestRun::Repeated {
            value: true,
            count: 17,
        },
    ]);
    for bit_offset in 0_u32..8 {
        for count in 1_u32..=64 {
            assert_decode_word_matches(&encoded, &expected, bit_offset, count);
        }
    }
}

#[test]
fn bit_decode_word_handles_tail_boundaries_and_run_transitions() {
    // Exact end-of-buffer boundary with 1..=10 payload bytes (0..=9 bytes left after
    // advancing), exercising both the 8/9-byte fast paths and the short-tail fallback.
    for total_bytes in 1_usize..=10 {
        let tail_payload: Vec<u8> = (0..total_bytes)
            .map(|i| u8::try_from((i * 73 + 19) & 0xFF).unwrap())
            .collect();
        let (tail_encoded, tail_expected) = serialize_runs(&[TestRun::BitPacked {
            bytes: tail_payload,
        }]);
        let total_bits = u32::try_from(tail_expected.len()).unwrap();
        for bit_offset in 0_u32..8 {
            let remaining = (total_bits - bit_offset).min(64);
            for count in 1_u32..=remaining {
                assert_decode_word_matches(&tail_encoded, &tail_expected, bit_offset, count);
            }
        }
    }

    // Exact run-boundary transitions: unaligned bit-packed -> exact end of run ->
    // repeated ones -> repeated zeros -> next bit-packed run.
    let payload: Vec<u8> = (0_u8..24)
        .map(|i| i.wrapping_mul(0x5B).wrapping_add(0x3D))
        .collect();
    let (mixed_encoded, mixed_expected) = serialize_runs(&[
        TestRun::BitPacked {
            bytes: payload[..16].to_vec(),
        },
        TestRun::Repeated {
            value: true,
            count: 17,
        },
        TestRun::Repeated {
            value: false,
            count: 13,
        },
        TestRun::BitPacked {
            bytes: payload[16..24].to_vec(),
        },
    ]);
    let mut mixed_dec = BitRleDecoder::new();
    let mut pos = 0_usize;
    for step in [5_u32, 64, 59, 17, 13, 64] {
        let got = mixed_dec.decode_word(&mixed_encoded, step).unwrap();
        assert_eq!(
            got,
            expected_word(&mixed_expected[pos..pos + step as usize])
        );
        pos += step as usize;
    }
    assert_eq!(pos, mixed_expected.len());
    assert_eq!(
        mixed_dec.size_read(),
        u64::try_from(mixed_encoded.len()).unwrap()
    );
}

#[test]
fn bit_decode_word_rejects_truncated_and_malformed_streams() {
    let payload: Vec<u8> = (0_u8..16)
        .map(|i| i.wrapping_mul(0x5B).wrapping_add(0x3D))
        .collect();
    let (_, expected) = serialize_runs(&[TestRun::BitPacked {
        bytes: payload.clone(),
    }]);

    // Header claims 16 bytes (128 bits), payload truncated to 8 bytes.
    let mut trunc_8 = vec![(16_u8 << 1) | 1];
    trunc_8.extend_from_slice(&payload[..8]);
    // At bit_offset = 1, 63 bits need 8 bytes (succeeds), whereas 64 bits need 9 bytes (EOF).
    let mut dec_63 = BitRleDecoder::new();
    dec_63.decode_word(&trunc_8, 1).unwrap();
    let got_63 = dec_63.decode_word(&trunc_8, 63).unwrap();
    assert_eq!(got_63, expected_word(&expected[1..64]));

    for bit_offset in 1_u32..8 {
        let mut dec_64 = BitRleDecoder::new();
        dec_64.decode_word(&trunc_8, bit_offset).unwrap();
        assert_eq!(
            dec_64.decode_word(&trunc_8, 64),
            Err(RleError::UnexpectedEof),
            "8-byte truncated stream at offset {bit_offset} must fail for count 64"
        );
    }
    // 7-byte truncated stream at offset 0 fails for count 64.
    let trunc_7 = &trunc_8[..8];
    assert_eq!(
        BitRleDecoder::new().decode_word(trunc_7, 64),
        Err(RleError::UnexpectedEof)
    );
    // Empty input and invalid repeated value.
    assert_eq!(
        BitRleDecoder::new().decode_word(&[], 1),
        Err(RleError::UnexpectedEof)
    );
    assert_eq!(
        BitRleDecoder::new().decode_word(&[4, 2], 1),
        Err(RleError::ValueOutOfRange { value: 2, max: 1 })
    );
}

#[test]
fn byte_runs_cover_every_2bit_group_count_as_bit_planes() {
    // Every group count across the single-word, two-word, and multi-block paths.
    for groups in 1_usize..=20 {
        let value_count = groups * 8;
        let values: Vec<u32> = (0..value_count)
            .map(|i| u32::try_from((i * 5 + groups) % 4).unwrap())
            .collect();
        let (encoded, _) = serialize_general_runs(
            &[GeneralTestRun::BitPacked {
                values: values.clone(),
            }],
            2,
        );
        let mut decoder = ByteRleDecoder::new(2);
        let mut planes = 0_usize;
        let mut symbols = Vec::new();
        decoder
            .walk_runs(
                &encoded,
                u32::try_from(value_count).unwrap(),
                &mut sink(|run| {
                    assert!(matches!(run, ByteRun::BitPlanes2 { .. }), "{run:?}");
                    planes += 1;
                    push_byte_run(&mut symbols, run);
                    Ok(())
                }),
            )
            .unwrap();
        assert_eq!(planes, value_count.div_ceil(64), "groups {groups}");
        let expected: Vec<u8> = values.iter().map(|&v| u8::try_from(v).unwrap()).collect();
        assert_eq!(symbols, expected, "groups {groups}");
    }
}

#[test]
fn an_error_from_emit_stops_the_walk() {
    let (encoded, _) = serialize_general_runs(
        &[
            GeneralTestRun::Repeated { value: 1, count: 4 },
            GeneralTestRun::Repeated { value: 2, count: 4 },
        ],
        3,
    );
    let mut runs = 0;
    let stop = RleError::ValueOutOfRange { value: 1, max: 0 };
    assert_eq!(
        ByteRleDecoder::new(3).walk_runs(
            &encoded,
            8,
            &mut sink(|_| {
                runs += 1;
                Err(stop)
            })
        ),
        Err(stop)
    );
    assert_eq!(runs, 1);
}

#[test]
fn byte_runs_accept_a_truncated_final_group_and_reject_past_its_end() {
    for bit_width in 2_u8..=8 {
        let max_value = (1_u32 << bit_width) - 1;
        let values: Vec<u32> = (0_u32..20).map(|i| (i * 7 + 1) % (max_value + 1)).collect();
        let packed = pack_lsb_u32(&values, bit_width);
        let backed_count = (packed.len() * 8 / usize::from(bit_width)).min(24);
        let mut encoded = vec![(3_u8 << 1) | 1];
        encoded.extend_from_slice(&packed);

        // Walk in pieces that cross the truncated final group boundary.
        let mut decoder = ByteRleDecoder::new(bit_width);
        let mut symbols = Vec::new();
        walk_symbols(&mut decoder, &encoded, 17, &mut symbols).unwrap();
        walk_symbols(&mut decoder, &encoded, 3, &mut symbols).unwrap();
        let expected: Vec<u8> = values.iter().map(|&v| u8::try_from(v).unwrap()).collect();
        assert_eq!(symbols, expected, "bit_width {bit_width}");

        // Asking for more than the backed values in the truncated final group errors.
        assert_eq!(
            walk_symbols(
                &mut ByteRleDecoder::new(bit_width),
                &encoded,
                u32::try_from(backed_count + 1).unwrap(),
                &mut Vec::new(),
            ),
            Err(RleError::UnexpectedEof),
            "bit_width {bit_width}"
        );
    }
}

#[test]
fn msb_bit_packed_symbols_decode_for_every_bit_width() {
    for bit_width in 2_u8..=8 {
        let max_value = (1_usize << bit_width) - 1;
        let symbols: Vec<u8> = (0_usize..137)
            .map(|i| u8::try_from((i * 11 + 3) % (max_value + 1)).unwrap())
            .collect();
        let packed = pack_msb_u8(&symbols, bit_width);
        let total_count = u32::try_from(symbols.len()).unwrap();
        assert_eq!(
            BitPackedMsb::new(&packed[..packed.len() - 1], total_count, bit_width),
            Err(RleError::UnexpectedEof)
        );
        let mut decoder = BitPackedMsb::new(&packed, total_count, bit_width).unwrap();
        let mut got = Vec::new();
        let mut done = 0_usize;
        for step in [1_usize, 7, 64, 13, 52] {
            let take = (symbols.len() - done).min(step);
            decoder
                .walk_runs(
                    &packed,
                    u32::try_from(take).unwrap(),
                    &mut sink(|run| {
                        push_byte_run(&mut got, run);
                        Ok(())
                    }),
                )
                .unwrap();
            done += take;
        }
        assert_eq!(got, symbols, "bit_width {bit_width}");
        // Reading one more past `value_count` fails with UnexpectedEof.
        assert_eq!(
            decoder.walk_runs(&packed, 1, &mut sink(|_| Ok(()))),
            Err(RleError::UnexpectedEof)
        );
    }
}

#[test]
fn general_rle_accepts_truncated_final_bit_packed_group() {
    // arrow-rs reads writers that end a page's final bit-packed group at the last value's
    // byte instead of padding the group; the decoder must too.
    for bit_width in 1_u8..=32 {
        let max_value = u32::MAX >> (32 - u32::from(bit_width));
        let values: Vec<u32> = (0_u32..20)
            .map(|i| i.wrapping_mul(0x9E37_79B9) & max_value)
            .collect();
        let packed = pack_lsb_u32(&values, bit_width);
        // Values whose bits the stored bytes fully hold: the 20 written plus any the final
        // byte's padding bits happen to cover.
        let backed_count = (packed.len() * 8 / usize::from(bit_width)).min(24);
        let mut encoded = vec![(3_u8 << 1) | 1];
        encoded.extend_from_slice(&packed);
        let max_exclusive = u32::MAX;

        let new_decoder = || IntRleDecoder::new(bit_width).unwrap();

        let mut whole = new_decoder();
        let mut whole_values = vec![0_u32; 20];
        whole
            .decode_u32(&encoded, &mut whole_values, max_exclusive)
            .unwrap();
        assert_eq!(whole_values, values, "bit_width {bit_width}");

        // Batches that end inside the truncated group, then resume from it.
        let mut batched = new_decoder();
        let mut batched_values = vec![0_u32; 20];
        batched
            .decode_u32(&encoded, &mut batched_values[..17], max_exclusive)
            .unwrap();
        batched
            .decode_u32(&encoded, &mut batched_values[17..], max_exclusive)
            .unwrap();
        assert_eq!(batched_values, values, "bit_width {bit_width}");

        new_decoder().skip(&encoded, 20).unwrap();
        let mut skipped = new_decoder();
        skipped.skip(&encoded, 18).unwrap();
        let mut tail = [0_u32; 2];
        skipped
            .decode_u32(&encoded, &mut tail, max_exclusive)
            .unwrap();
        assert_eq!(tail, values[18..], "bit_width {bit_width}");

        // A value the stored bytes do not hold is still an error, not a padded zero,
        // whether asked for in one call or after draining the truncated group.
        let mut drained = new_decoder();
        let mut backed = vec![0_u32; backed_count];
        drained
            .decode_u32(&encoded, &mut backed, max_exclusive)
            .unwrap();
        assert_eq!(backed[..20], values, "bit_width {bit_width}");
        assert_eq!(
            drained.decode_u32(&encoded, &mut [0_u32; 1], max_exclusive),
            Err(RleError::UnexpectedEof),
            "bit_width {bit_width}"
        );
        let mut too_many = vec![0_u32; backed_count + 1];
        assert_eq!(
            new_decoder().decode_u32(&encoded, &mut too_many, max_exclusive),
            Err(RleError::UnexpectedEof),
            "bit_width {bit_width}"
        );
        assert_eq!(
            new_decoder().skip(&encoded, u32::try_from(backed_count + 1).unwrap()),
            Err(RleError::UnexpectedEof),
            "bit_width {bit_width}"
        );
    }
}

#[test]
fn general_rle_rejects_bad_bit_widths_and_out_of_range_values() {
    assert_eq!(
        IntRleDecoder::new(33),
        Err(RleError::InvalidBitWidth { bit_width: 33 })
    );

    // bit_width == 0 with empty payload.
    let mut dec0 = IntRleDecoder::new(0).unwrap();
    let mut out = [99_u32; 17];
    dec0.decode_u32(&[], &mut out, 1).unwrap();
    assert_eq!(out, [0_u32; 17]);
    assert_eq!(
        dec0.decode_u32(&[], &mut out, 0),
        Err(RleError::ValueOutOfRange { value: 0, max: 0 })
    );

    // Out-of-range detection on a bit-packed run.
    let (encoded, _) = serialize_general_runs(
        &[GeneralTestRun::BitPacked {
            values: vec![0, 1, 2, 5, 0, 1, 2, 3],
        }],
        3,
    );
    let mut dec = IntRleDecoder::new(3).unwrap();
    let mut oob_out = [0_u32; 8];
    assert_eq!(
        dec.decode_u32(&encoded, &mut oob_out, 5),
        Err(RleError::ValueOutOfRange { value: 5, max: 4 })
    );
}

fn arb_test_run() -> impl Strategy<Value = TestRun> {
    prop_oneof![
        (any::<bool>(), 1_u32..400).prop_map(|(value, count)| TestRun::Repeated { value, count }),
        prop::collection::vec(any::<u8>(), 0..20).prop_map(|bytes| TestRun::BitPacked { bytes }),
    ]
}

fn arb_general_run() -> impl Strategy<Value = GeneralTestRun> {
    prop_oneof![
        (any::<u32>(), 1_u32..64)
            .prop_map(|(value, count)| GeneralTestRun::Repeated { value, count }),
        prop::collection::vec(any::<u32>(), 0..48).prop_map(|mut values| {
            values.truncate((values.len() / 8) * 8);
            GeneralTestRun::BitPacked { values }
        }),
    ]
}

fn arb_byte_run(bit_width: u8) -> impl Strategy<Value = GeneralTestRun> {
    let max_value = (1_u32 << bit_width) - 1;
    prop_oneof![
        (0_u32..=max_value, 1_u32..160)
            .prop_map(|(value, count)| GeneralTestRun::Repeated { value, count }),
        prop::collection::vec(0_u32..=max_value, 0..160).prop_map(|mut values| {
            values.truncate((values.len() / 8) * 8);
            GeneralTestRun::BitPacked { values }
        }),
    ]
}

proptest! {
    #[test]
    fn random_bit_streams_decode_and_skip_like_the_reference(
        runs in prop::collection::vec(arb_test_run(), 1..15),
        trim in 0_usize..7,
        batch_sizes in prop::collection::vec(1_u32..140, 1..20),
        init_offset in 0_usize..8,
    ) {
        let (encoded, full_bits) = serialize_runs(&runs);
        if full_bits.is_empty() {
            return Ok(());
        }
        let total = full_bits.len().saturating_sub(trim).max(1);
        let expected = &full_bits[..total];

        // Skipping counts the same `1`s as the reference, whatever the steps, and
        // decoding (counted or uncounted) writes the same bits.
        let mut skipper = BitRleDecoder::new();
        let mut decoder = BitRleDecoder::new();
        let mut uncounted = BitRleDecoder::new();
        let mut bits = vec![0x55_u8; (init_offset + total).div_ceil(8)];
        let mut uncounted_bits = bits.clone();
        let mut done = 0_usize;
        let mut step_index = 0_usize;
        while done < total {
            let step = batch_sizes[step_index % batch_sizes.len()] as usize;
            step_index += 1;
            let take = (total - done).min(step);
            let take_u32 = u32::try_from(take).unwrap();
            let want: u32 = expected[done..done + take].iter().map(|&b| u32::from(b)).sum();
            prop_assert_eq!(skipper.skip_bits(&encoded, take_u32).unwrap(), want);
            let ones = decoder
                .decode_bits(&encoded, &mut bits, init_offset + done, take_u32)
                .unwrap();
            prop_assert_eq!(ones, want);
            uncounted
                .decode_bits_uncounted(&encoded, &mut uncounted_bits, init_offset + done, take_u32)
                .unwrap();
            done += take;
        }
        prop_assert_eq!(&uncounted_bits, &bits);
        prop_assert_eq!(uncounted, decoder);
        for (i, &want) in expected.iter().enumerate() {
            prop_assert_eq!(bit_at(&bits, init_offset + i), want);
        }
    }

    #[test]
    fn random_bit_streams_decode_word_like_the_reference(
        runs in prop::collection::vec(arb_test_run(), 1..15),
        trim in 0_usize..7,
        word_counts in prop::collection::vec(1_u32..=64, 1..30),
    ) {
        let (encoded, full_bits) = serialize_runs(&runs);
        if full_bits.is_empty() {
            return Ok(());
        }
        let total = full_bits.len().saturating_sub(trim).max(1);
        let expected = &full_bits[..total];

        let mut word_dec = BitRleDecoder::new();
        let mut ref_dec = BitRleDecoder::new();
        let mut done = 0_usize;
        let mut step_index = 0_usize;
        while done < total {
            let step = word_counts[step_index % word_counts.len()] as usize;
            step_index += 1;
            let take = (total - done).min(step);
            let take_u32 = u32::try_from(take).unwrap();

            let got = word_dec.decode_word(&encoded, take_u32).unwrap();
            let want = expected_word(&expected[done..done + take]);
            prop_assert_eq!(got, want);
            prop_assert!(take_u32 == 64 || (got >> take_u32) == 0);

            let mut ref_buf = [0_u8; 8];
            ref_dec
                .decode_bits_uncounted(&encoded, &mut ref_buf, 0, take_u32)
                .unwrap();
            prop_assert_eq!(got, u64::from_le_bytes(ref_buf));
            prop_assert_eq!(word_dec, ref_dec);

            done += take;
        }
    }

    #[test]
    fn random_byte_streams_walk_like_the_reference(
        (bit_width, runs) in (2_u8..=8).prop_flat_map(|bit_width| {
            (Just(bit_width), prop::collection::vec(arb_byte_run(bit_width), 1..12))
        }),
        trim in 0_usize..7,
        batch_sizes in prop::collection::vec(1_u32..140, 1..20),
    ) {
        let (encoded, full_values) = serialize_general_runs(&runs, bit_width);
        if full_values.is_empty() {
            return Ok(());
        }
        let total = full_values.len().saturating_sub(trim).max(1);
        let expected: Vec<u8> = full_values[..total]
            .iter()
            .map(|&v| u8::try_from(v).unwrap())
            .collect();
        let mut decoder = ByteRleDecoder::new(bit_width);
        let mut symbols = Vec::new();
        let mut done = 0_usize;
        let mut step_index = 0_usize;
        while done < total {
            let take = (total - done).min(batch_sizes[step_index % batch_sizes.len()] as usize);
            step_index += 1;
            walk_symbols(&mut decoder, &encoded, u32::try_from(take).unwrap(), &mut symbols)
                .unwrap();
            done += take;
        }
        prop_assert_eq!(symbols, expected);
    }

    #[test]
    fn random_general_rle_streams_decode_and_skip(
        bit_width in 0_u8..=31,
        runs in prop::collection::vec(arb_general_run(), 1..12),
        trim in 0_usize..7,
        batch_sizes in prop::collection::vec(1_usize..40, 1..12),
        skip_count in 0_usize..64,
    ) {
        let (encoded, full_vals) = serialize_general_runs(&runs, bit_width);
        if full_vals.is_empty() {
            return Ok(());
        }
        let total = full_vals.len().saturating_sub(trim).max(1);
        let expected = &full_vals[..total];
        let max_exclusive = 1_u32 << bit_width;

        let mut dec = IntRleDecoder::new(bit_width).unwrap();
        let mut got = vec![0_u32; total];
        let mut done = 0_usize;
        let mut step = 0_usize;
        while done < total {
            let take = (total - done).min(batch_sizes[step % batch_sizes.len()]);
            step += 1;
            dec.decode_u32(&encoded, &mut got[done..done + take], max_exclusive).unwrap();
            done += take;
        }
        prop_assert_eq!(&got, expected);

        let skip = skip_count.min(total);
        let mut dec_skip = IntRleDecoder::new(bit_width).unwrap();
        dec_skip.skip(&encoded, u32::try_from(skip).unwrap()).unwrap();
        let mut tail = vec![0_u32; total - skip];
        dec_skip.decode_u32(&encoded, &mut tail, max_exclusive).unwrap();
        prop_assert_eq!(&tail, &expected[skip..]);
    }
}
