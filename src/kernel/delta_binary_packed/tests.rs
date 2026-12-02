use proptest::prelude::*;

use super::test_support::{Block, DeltaStream, Miniblock, write_uleb128, write_zigzag};
use super::*;

/// `values` (the low bits of each) as little-endian bytes of `value_type`'s width.
fn value_bytes(values: &[u64], value_type: DeltaValueType) -> Vec<u8> {
    let size = value_type.value_size();
    values
        .iter()
        .flat_map(|value| value.to_le_bytes()[..size].to_vec())
        .collect()
}

/// Decodes every value of `input` at once.
fn decode_all(input: &[u8], value_type: DeltaValueType) -> Result<Vec<u8>, DeltaError> {
    let mut decoder = DeltaDecoder::new(input, value_type)?;
    let mut out = vec![0xA5; decoder.value_count() as usize * value_type.value_size()];
    decoder.decode(input, &mut out)?;
    assert_eq!(decoder.value_count_left(), 0);
    Ok(out)
}

/// A deterministic stream of random words from `seed` (`SplitMix64`).
fn words(seed: u64) -> impl FnMut() -> u64 {
    let mut state = seed;
    move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Bit widths every generated stream draws from often: the edges of each lane width.
const EDGE_BIT_WIDTHS: [u8; 13] = [0, 1, 2, 7, 8, 13, 16, 31, 32, 33, 47, 63, 64];

/// A legal stream of `value_count` random values of `value_type`, in blocks of
/// `128 * block_factor` values split into a divisor of the allowed miniblock counts
/// chosen by `divisor_pick`, with per-miniblock bit widths drawn from `seed`.
fn random_stream(
    value_type: DeltaValueType,
    block_factor: u32,
    divisor_pick: usize,
    value_count: u32,
    seed: u64,
    truncate_last: bool,
) -> DeltaStream {
    let mut random = words(seed);
    let block_size = 128 * block_factor;
    // A miniblock holds a multiple of 32 values: the count divides `block_size / 32`.
    let divisors: Vec<u32> = (1..=block_size / 32)
        .filter(|count| (block_size / 32).is_multiple_of(*count))
        .collect();
    let miniblock_count = divisors[divisor_pick % divisors.len()];
    let miniblock_value_count = (block_size / miniblock_count) as usize;
    let bit_width_max = match value_type {
        DeltaValueType::Int32 => 32,
        DeltaValueType::Int64 => 64,
    };
    let header_value = |next_word: &mut dyn FnMut() -> u64| -> i64 {
        let word = next_word();
        let value = match word % 8 {
            0 => 0,
            1 => i64::MIN,
            2 => i64::MAX,
            3 => -1,
            _ => (word >> 3).cast_signed(),
        };
        match value_type {
            // A 32-bit stream's header values are 32-bit values.
            DeltaValueType::Int32 => i64::from(i32::from_le_bytes(
                value.to_le_bytes()[..4].try_into().unwrap(),
            )),
            DeltaValueType::Int64 => value,
        }
    };
    let first_value = header_value(&mut random);
    let mut deltas_left = (value_count as usize).saturating_sub(1);
    let mut blocks = Vec::new();
    while deltas_left > 0 {
        let min_delta = header_value(&mut random);
        let in_block = deltas_left.min(block_size as usize);
        deltas_left -= in_block;
        let miniblocks = (0..in_block.div_ceil(miniblock_value_count))
            .map(|_| {
                let word = random();
                let bit_width = if word.is_multiple_of(2) {
                    EDGE_BIT_WIDTHS[usize::try_from((word >> 1) % 13).unwrap()]
                } else {
                    u8::try_from((word >> 1) % 65).unwrap()
                }
                .min(bit_width_max);
                let mask = if bit_width == 0 {
                    0
                } else {
                    u64::MAX >> (64 - bit_width)
                };
                let residuals = (0..miniblock_value_count)
                    .map(|_| random() & mask)
                    .collect();
                Miniblock {
                    bit_width,
                    residuals,
                }
            })
            .collect();
        blocks.push(Block {
            min_delta,
            miniblocks,
            unused_bit_width: u8::try_from(random() % 256).unwrap(),
        });
    }
    DeltaStream {
        block_size,
        miniblock_count,
        value_count,
        first_value,
        blocks,
        truncate_last,
    }
}

fn arb_value_type() -> impl Strategy<Value = DeltaValueType> {
    prop_oneof![Just(DeltaValueType::Int32), Just(DeltaValueType::Int64)]
}

proptest! {
    #[test]
    fn random_legal_streams_match_reference(
        value_type in arb_value_type(),
        block_factor in 1_u32..=4,
        divisor_pick in 0_usize..8,
        value_count in prop_oneof![0_u32..3, 120_u32..140, 250_u32..270, 0_u32..1200],
        seed in any::<u64>(),
        truncate_last in any::<bool>(),
        steps in prop::collection::vec((any::<bool>(), 1_u32..300), 1..12),
    ) {
        let stream = random_stream(
            value_type, block_factor, divisor_pick, value_count, seed, truncate_last,
        );
        let encoded = stream.encode();
        let expected = value_bytes(&stream.values(value_type), value_type);
        let size = value_type.value_size();
        // One read of every value.
        prop_assert_eq!(&decode_all(&encoded, value_type)?, &expected);

        // Reads and skips of any length, cut anywhere, read what one read does.
        let mut decoder = DeltaDecoder::new(&encoded, value_type)?;
        let mut done = 0_u32;
        let mut index = 0_usize;
        while done < value_count {
            let (is_read, length) = steps[index % steps.len()];
            index += 1;
            let take = length.min(value_count - done);
            let start = done as usize * size;
            if is_read {
                let mut out = vec![0_u8; take as usize * size];
                decoder.decode(&encoded, &mut out)?;
                prop_assert_eq!(&out[..], &expected[start..start + out.len()]);
            } else {
                decoder.skip(&encoded, take)?;
            }
            done += take;
            prop_assert_eq!(decoder.value_count_left(), value_count - done);
        }
        // The stream ends with its last miniblock, padded or cut short.
        if truncate_last {
            prop_assert!(decoder.size_read() >= encoded.len() as u64);
        } else {
            prop_assert_eq!(decoder.size_read(), encoded.len() as u64);
        }
        // A value past the last is missing.
        let mut one = vec![0_u8; size];
        prop_assert_eq!(
            decoder.decode(&encoded, &mut one),
            Err(DeltaError::ValueCount { value_count, read: value_count + 1 })
        );
        prop_assert_eq!(
            decoder.skip(&encoded, 1),
            Err(DeltaError::ValueCount { value_count, read: value_count + 1 })
        );
    }

    #[test]
    fn arbitrary_bytes_never_panic(
        input in prop::collection::vec(any::<u8>(), 0..300),
        value_type in arb_value_type(),
        steps in prop::collection::vec((any::<bool>(), 0_u32..100), 1..8),
    ) {
        if let Ok(mut decoder) = DeltaDecoder::new(&input, value_type) {
            for (is_read, length) in steps {
                let result = if is_read {
                    let mut out = vec![0_u8; length as usize * value_type.value_size()];
                    decoder.decode(&input, &mut out)
                } else {
                    decoder.skip(&input, length)
                };
                if result.is_err() {
                    break;
                }
            }
        }
    }
}

/// `values` written as a writer would, then read back.
fn round_trip(values: &[i64], value_type: DeltaValueType) -> Vec<u8> {
    let stream = DeltaStream::of_values(values, value_type);
    decode_all(&stream.encode(), value_type).unwrap()
}

#[test]
fn values_wrap_in_their_own_width() {
    // Deltas that overflow the values' width wrap back: the sum is taken in `i32` for a
    // 32-bit stream (Trino once threw on such a wrap), and in `i64` for a 64-bit one.
    let int32 = [
        i32::MAX,
        i32::MIN,
        i32::MAX,
        0,
        -1,
        i32::MIN,
        1,
        i32::MAX - 1,
    ];
    let wide: Vec<i64> = int32.iter().map(|&value| i64::from(value)).collect();
    let int32_bytes: Vec<u8> = int32.iter().flat_map(|value| value.to_le_bytes()).collect();
    assert_eq!(round_trip(&wide, DeltaValueType::Int32), int32_bytes);
    let int64 = [
        i64::MAX,
        i64::MIN,
        i64::MAX,
        0,
        -1,
        i64::MIN,
        1,
        i64::MAX - 1,
    ];
    let int64_bytes: Vec<u8> = int64.iter().flat_map(|value| value.to_le_bytes()).collect();
    assert_eq!(round_trip(&int64, DeltaValueType::Int64), int64_bytes);
}

#[test]
fn a_min_delta_of_i64_min_and_full_width_deltas_are_read() {
    // One miniblock of the widest residuals, from a min delta of `i64::MIN`.
    let residuals: Vec<u64> = (0..32_u64)
        .map(|index| if index % 2 == 0 { u64::MAX } else { index })
        .collect();
    let stream = DeltaStream {
        block_size: 128,
        miniblock_count: 4,
        value_count: 33,
        first_value: i64::MAX,
        blocks: vec![Block {
            min_delta: i64::MIN,
            miniblocks: vec![Miniblock {
                bit_width: 64,
                residuals,
            }],
            unused_bit_width: 0xFF,
        }],
        truncate_last: false,
    };
    let encoded = stream.encode();
    let expected = value_bytes(&stream.values(DeltaValueType::Int64), DeltaValueType::Int64);
    assert_eq!(
        decode_all(&encoded, DeltaValueType::Int64).unwrap(),
        expected
    );
}

#[test]
fn constant_miniblocks_are_filled_and_skipped_without_bytes() {
    // 1 + 128 + 128 values: two blocks of four bit-width-0 miniblocks each, so the
    // stream is headers and widths alone.
    let block = |min_delta| Block {
        min_delta,
        miniblocks: (0..4)
            .map(|_| Miniblock {
                bit_width: 0,
                residuals: vec![0; 32],
            })
            .collect(),
        unused_bit_width: 0,
    };
    let stream = DeltaStream {
        block_size: 128,
        miniblock_count: 4,
        value_count: 257,
        first_value: 10,
        blocks: vec![block(3), block(-7)],
        truncate_last: false,
    };
    let encoded = stream.encode();
    // A 6-byte header (128 and 257 take two bytes each), then a min delta and four
    // widths a block.
    assert_eq!(encoded.len(), 6 + 2 * (1 + 4));
    let expected: Vec<u64> = (0..257_i64)
        .map(|index| {
            let value = if index <= 128 {
                10 + 3 * index
            } else {
                10 + 3 * 128 - 7 * (index - 128)
            };
            value.cast_unsigned()
        })
        .collect();
    let expected = value_bytes(&expected, DeltaValueType::Int64);
    assert_eq!(
        decode_all(&encoded, DeltaValueType::Int64).unwrap(),
        expected
    );
    let mut decoder = DeltaDecoder::new(&encoded, DeltaValueType::Int64).unwrap();
    decoder.skip(&encoded, 200).unwrap();
    let mut rest = vec![0_u8; 57 * 8];
    decoder.decode(&encoded, &mut rest).unwrap();
    assert_eq!(rest, expected[200 * 8..]);
}

#[test]
fn an_empty_stream_holds_no_values() {
    for value_type in [DeltaValueType::Int32, DeltaValueType::Int64] {
        let mut decoder = DeltaDecoder::new(&[], value_type).unwrap();
        assert_eq!(decoder.value_count(), 0);
        assert_eq!(decoder.size_read(), 0);
        decoder.decode(&[], &mut []).unwrap();
        decoder.skip(&[], 0).unwrap();
        let mut one = [0_u8; 8];
        assert_eq!(
            decoder.decode(&[], &mut one[..value_type.value_size()]),
            Err(DeltaError::ValueCount {
                value_count: 0,
                read: 1
            })
        );
    }
}

#[test]
fn a_stream_of_one_value_is_its_header() {
    let mut encoded = Vec::new();
    for value in [128, 4, 1] {
        write_uleb128(&mut encoded, value);
    }
    write_zigzag(&mut encoded, -5);
    let mut decoder = DeltaDecoder::new(&encoded, DeltaValueType::Int32).unwrap();
    let mut out = [0_u8; 4];
    decoder.decode(&encoded, &mut out).unwrap();
    assert_eq!(i32::from_le_bytes(out), -5);
    assert_eq!(decoder.size_read(), encoded.len() as u64);
}

/// A header of `block_size`, `miniblock_count`, `value_count`, and `first_value`.
fn header(block_size: u64, miniblock_count: u64, value_count: u64, first_value: i64) -> Vec<u8> {
    let mut out = Vec::new();
    write_uleb128(&mut out, block_size);
    write_uleb128(&mut out, miniblock_count);
    write_uleb128(&mut out, value_count);
    write_zigzag(&mut out, first_value);
    out
}

#[test]
fn malformed_headers_are_errors() {
    use DeltaValueType::{Int32, Int64};
    let shape = |block_size, miniblock_count| DeltaError::InvalidBlockShape {
        block_size,
        miniblock_count,
    };
    let full = header(128, 4, 9, 1);
    // Every cut of a header is truncated.
    for cut in 1..full.len() {
        assert_eq!(
            DeltaDecoder::new(&full[..cut], Int64),
            Err(DeltaError::UnexpectedEof),
            "cut {cut}"
        );
    }
    let cases: Vec<(Vec<u8>, DeltaValueType, DeltaError)> = vec![
        (header(0, 4, 9, 1), Int64, shape(0, 4)),
        (header(64, 2, 9, 1), Int64, shape(64, 2)),
        (header(128, 0, 9, 1), Int64, shape(128, 0)),
        (header(128, 3, 9, 1), Int64, shape(128, 3)),
        // Miniblocks of 16 values.
        (header(128, 8, 9, 1), Int64, shape(128, 8)),
        (header(1 << 32, 4, 9, 1), Int64, DeltaError::HeaderOverflow),
        (
            header(128, 1 << 32, 9, 1),
            Int64,
            DeltaError::HeaderOverflow,
        ),
        (
            header(128, 4, 1 << 32, 1),
            Int64,
            DeltaError::HeaderOverflow,
        ),
        (header(128, 4, 9, 1 << 31), Int32, DeltaError::ValueOverflow),
        (
            header(128, 4, 9, -(1 << 31) - 1),
            Int32,
            DeltaError::ValueOverflow,
        ),
        // Eleven bytes, and ten whose last holds more than bit 63.
        (vec![0x80; 11], Int64, DeltaError::HeaderOverflow),
        (
            [vec![0xFF; 9], vec![0x02]].concat(),
            Int64,
            DeltaError::HeaderOverflow,
        ),
    ];
    for (input, value_type, expected) in cases {
        assert_eq!(
            DeltaDecoder::new(&input, value_type),
            Err(expected),
            "{input:?}"
        );
    }
    // The widest varints that fit are read: a 64-bit first value of `i64::MIN`, ten bytes.
    let widest = header(128, 4, 1, i64::MIN);
    assert_eq!(widest.len(), 3 + 1 + 10);
    let mut decoder = DeltaDecoder::new(&widest, Int64).unwrap();
    let mut out = [0_u8; 8];
    decoder.decode(&widest, &mut out).unwrap();
    assert_eq!(i64::from_le_bytes(out), i64::MIN);
    // And a 32-bit stream's edges.
    for edge in [i64::from(i32::MIN), i64::from(i32::MAX)] {
        DeltaDecoder::new(&header(128, 4, 1, edge), Int32).unwrap();
    }
}

/// The values of a stream of `header` and one block, `block`, read at once.
fn decode_block(
    header_bytes: &[u8],
    block: &[u8],
    value_type: DeltaValueType,
) -> Result<Vec<u8>, DeltaError> {
    decode_all(&[header_bytes, block].concat(), value_type)
}

#[test]
fn malformed_blocks_are_errors() {
    use DeltaValueType::{Int32, Int64};
    let two = header(128, 4, 2, 0);
    let width = |bit_width, bit_width_max| DeltaError::InvalidBitWidth {
        bit_width,
        bit_width_max,
    };
    // A min delta and four widths, then one miniblock of 32 values at that width.
    let block = |min_delta: i64, bit_width: u8| {
        let mut out = Vec::new();
        write_zigzag(&mut out, min_delta);
        out.extend([bit_width, 0, 0, 0]);
        out.extend(vec![0xFF_u8; 4 * usize::from(bit_width)]);
        out
    };
    assert_eq!(decode_block(&two, &block(0, 33), Int32), Err(width(33, 32)));
    assert_eq!(decode_block(&two, &block(0, 65), Int64), Err(width(65, 64)));
    decode_block(&two, &block(0, 32), Int32).unwrap();
    decode_block(&two, &block(0, 64), Int64).unwrap();
    assert_eq!(
        decode_block(&two, &block(1 << 31, 1), Int32),
        Err(DeltaError::ValueOverflow)
    );
    // A block cut inside its min delta or its widths.
    let whole = block(-300, 3);
    for cut in [0, 1, 2, 4] {
        assert_eq!(
            decode_block(&two, &whole[..cut], Int64),
            Err(DeltaError::UnexpectedEof),
            "cut {cut}"
        );
    }
    // A miniblock that stops before the bits of its one value.
    assert_eq!(
        decode_block(&two, &whole[..6], Int64),
        Err(DeltaError::UnexpectedEof)
    );
    // Its value's three bits are in the first byte, so the rest may be cut.
    decode_block(&two, &whole[..7], Int64).unwrap();
    // An unneeded miniblock's bit width is never read, whatever it is.
    let mut unneeded = whole.clone();
    unneeded[4] = 0xEE;
    decode_block(&two, &unneeded, Int64).unwrap();
    // Values past the header's count are missing, read or skipped.
    let input = [&two[..], &whole[..]].concat();
    let mut decoder = DeltaDecoder::new(&input, Int64).unwrap();
    let mut three = [0_u8; 24];
    assert_eq!(
        decoder.decode(&input, &mut three),
        Err(DeltaError::ValueCount {
            value_count: 2,
            read: 3
        })
    );
    assert_eq!(
        decoder.skip(&input, 3),
        Err(DeltaError::ValueCount {
            value_count: 2,
            read: 3
        })
    );
}

#[test]
fn a_read_resumes_inside_a_group_at_every_width() {
    // 1 + 64 values in one block of two 32-value miniblocks, at every width, read in
    // pieces of 1, 3, and 5 values, then skipped in the same pieces before one read.
    for (value_type, bit_width_max) in [(DeltaValueType::Int32, 32), (DeltaValueType::Int64, 64)] {
        for bit_width in 0..=bit_width_max {
            let mask = if bit_width == 0 {
                0
            } else {
                u64::MAX >> (64 - bit_width)
            };
            let mut random = words(u64::from(bit_width));
            let miniblock = |next_word: &mut dyn FnMut() -> u64| Miniblock {
                bit_width,
                residuals: (0..32).map(|_| next_word() & mask).collect(),
            };
            let stream = DeltaStream {
                block_size: 128,
                miniblock_count: 4,
                value_count: 65,
                first_value: -3,
                blocks: vec![Block {
                    min_delta: -9,
                    miniblocks: vec![miniblock(&mut random), miniblock(&mut random)],
                    unused_bit_width: 0,
                }],
                truncate_last: false,
            };
            let encoded = stream.encode();
            let expected = value_bytes(&stream.values(value_type), value_type);
            let size = value_type.value_size();
            for piece in [1_usize, 3, 5] {
                let mut decoder = DeltaDecoder::new(&encoded, value_type).unwrap();
                let mut got = Vec::new();
                while got.len() < expected.len() {
                    let take = piece.min((expected.len() - got.len()) / size);
                    let mut out = vec![0_u8; take * size];
                    decoder.decode(&encoded, &mut out).unwrap();
                    got.extend(out);
                }
                assert_eq!(
                    got, expected,
                    "{value_type:?} width {bit_width} piece {piece}"
                );
                let mut skip_decoder = DeltaDecoder::new(&encoded, value_type).unwrap();
                let mut skip_count = 0;
                while skip_count + piece < 65 {
                    skip_decoder
                        .skip(&encoded, u32::try_from(piece).unwrap())
                        .unwrap();
                    skip_count += piece;
                }
                let mut out = vec![0_u8; (65 - skip_count) * size];
                skip_decoder.decode(&encoded, &mut out).unwrap();
                assert_eq!(
                    out,
                    expected[skip_count * size..],
                    "{value_type:?} width {bit_width}"
                );
            }
        }
    }
}

#[test]
fn end_offset_steps_over_the_blocks_holding_values() {
    for value_type in [DeltaValueType::Int32, DeltaValueType::Int64] {
        for count in [0_i64, 1, 2, 31, 32, 33, 127, 128, 129, 300] {
            let values: Vec<i64> = (0..count).map(|index| (index * 7) % 19).collect();
            let mut encoded = DeltaStream::of_values(&values, value_type).encode();
            let end = u32::try_from(encoded.len()).unwrap();
            encoded.extend_from_slice(b"bytes after the stream");
            let decoder = DeltaDecoder::new(&encoded, value_type).unwrap();
            assert_eq!(
                decoder.end_offset(&encoded),
                Ok(end),
                "{value_type:?}, {count} values"
            );
        }
    }
}

#[test]
fn end_offset_ignores_the_widths_of_miniblocks_holding_no_values() {
    // Header (128, 4, 4 values, first 1) in 5 bytes, then the block's min delta 1 in one:
    // the four bit widths start at byte 6. Three deltas fill only the first miniblock.
    let mut encoded = DeltaStream::of_values(&[1, 2, 3, 4], DeltaValueType::Int32).encode();
    let bit_widths_start = 6;
    encoded[bit_widths_start + 1] = 99;
    encoded[bit_widths_start + 2] = 255;
    encoded[bit_widths_start + 3] = 33;
    let decoder = DeltaDecoder::new(&encoded, DeltaValueType::Int32).unwrap();
    assert_eq!(
        decoder.end_offset(&encoded),
        Ok(u32::try_from(encoded.len()).unwrap())
    );
}

#[test]
fn end_offset_rejects_what_decoding_rejects() {
    let encoded = DeltaStream::of_values(&[1, 2, 3, 4], DeltaValueType::Int32).encode();
    let decoder = DeltaDecoder::new(&encoded, DeltaValueType::Int32).unwrap();
    // The block's data cut short, and its bit widths cut off.
    assert_eq!(
        decoder.end_offset(&encoded[..encoded.len() - 1]),
        Err(DeltaError::UnexpectedEof)
    );
    assert_eq!(
        decoder.end_offset(&encoded[..7]),
        Err(DeltaError::UnexpectedEof)
    );
    // The first miniblock, which holds values, wider than 32 bits.
    let mut wide = encoded.clone();
    wide[6] = 33;
    assert_eq!(
        decoder.end_offset(&wide),
        Err(DeltaError::InvalidBitWidth {
            bit_width: 33,
            bit_width_max: 32,
        })
    );
    // A min delta outside the 32-bit range.
    let mut out_of_range = encoded[..5].to_vec();
    write_zigzag(&mut out_of_range, i64::from(i32::MAX) + 1);
    out_of_range.extend_from_slice(&encoded[6..]);
    assert_eq!(
        decoder.end_offset(&out_of_range),
        Err(DeltaError::ValueOverflow)
    );
}

#[test]
fn check_values_read_counts_the_values_left() {
    let encoded = DeltaStream::of_values(&[1, 2, 3], DeltaValueType::Int64).encode();
    let mut decoder = DeltaDecoder::new(&encoded, DeltaValueType::Int64).unwrap();
    decoder.skip(&encoded, 1).unwrap();
    assert_eq!(
        decoder.check_values_read(),
        Err(DeltaError::ValueCount {
            value_count: 3,
            read: 1,
        })
    );
    decoder.skip(&encoded, 2).unwrap();
    assert_eq!(decoder.check_values_read(), Ok(()));
    assert_eq!(
        DeltaDecoder::empty(DeltaValueType::Int32).check_values_read(),
        Ok(())
    );
}
