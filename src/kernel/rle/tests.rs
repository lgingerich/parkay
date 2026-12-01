use proptest::prelude::*;

use super::*;
use crate::kernel::bitmap::fill_bits;

impl RleDecoder {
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
            let remaining = dst.len() - done;
            match self.decode_next_run(input, &mut dst[done..], remaining, max_exclusive)? {
                RleChunk::Repeated { value, count } => {
                    dst[done..done + count].fill(value);
                    done += count;
                }
                RleChunk::Values { count } => {
                    done += count;
                }
            }
        }
        Ok(())
    }
}

/// Test-only run description for generating arbitrary legal 1-bit RLE/bit-packed
/// streams, including streams arrow-rs never writes (runs of length 1, bit-packed
/// runs of no groups, padded final bit-packed groups).
#[derive(Debug, Clone)]
enum TestRun {
    Repeated { value: bool, count: u32 },
    BitPacked { bytes: Vec<u8> },
}

fn write_varint(out: &mut Vec<u8>, mut value: u32) {
    loop {
        let byte = (value & 0x7F) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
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

fn bit_at(bytes: &[u8], index: usize) -> bool {
    (bytes[index >> 3] >> (index & 7)) & 1 != 0
}

#[test]
fn classify_recognizes_all_valid_all_null_and_mixed() {
    let (all_valid, _) = serialize_runs(&[TestRun::Repeated {
        value: true,
        count: 100,
    }]);
    assert_eq!(
        BitRleDecoder::classify(&all_valid, 100),
        Ok(PageLevels::AllValid)
    );
    // Oversized single RLE run still covers the whole page.
    assert_eq!(
        BitRleDecoder::classify(&all_valid, 50),
        Ok(PageLevels::AllValid)
    );

    let (all_null, _) = serialize_runs(&[TestRun::Repeated {
        value: false,
        count: 100,
    }]);
    assert_eq!(
        BitRleDecoder::classify(&all_null, 100),
        Ok(PageLevels::AllNull)
    );

    // A leading bit-packed run of no groups before an all-valid run still classifies
    // cleanly.
    let (with_empty, _) = serialize_runs(&[
        TestRun::BitPacked { bytes: vec![] },
        TestRun::Repeated {
            value: true,
            count: 20,
        },
    ]);
    assert_eq!(
        BitRleDecoder::classify(&with_empty, 20),
        Ok(PageLevels::AllValid)
    );

    // A zero header is the end of the values, as other readers take it: the levels
    // after it are missing.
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
        BitRleDecoder::classify(&with_zero, 20),
        Err(RleError::UnexpectedEof)
    );

    // A shorter repeated run followed by another run is Mixed.
    let (mixed, _) = serialize_runs(&[
        TestRun::Repeated {
            value: true,
            count: 10,
        },
        TestRun::Repeated {
            value: false,
            count: 5,
        },
    ]);
    assert!(matches!(
        BitRleDecoder::classify(&mixed, 15),
        Ok(PageLevels::Mixed(_))
    ));
}

#[test]
fn bit_packed_levels_with_no_header_are_classified_and_decoded() {
    // Thirteen levels, least significant bit first, the last three bits of the second
    // byte padding that must not count.
    assert_eq!(
        BitRleDecoder::classify_bit_packed(&[0xFF, 0x1F], 13),
        Ok(PageLevels::AllValid)
    );
    assert_eq!(
        BitRleDecoder::classify_bit_packed(&[0xFF, 0xFF], 13),
        Ok(PageLevels::AllValid)
    );
    assert_eq!(
        BitRleDecoder::classify_bit_packed(&[0, 0xE0], 13),
        Ok(PageLevels::AllNull)
    );
    assert_eq!(
        BitRleDecoder::classify_bit_packed(&[0xFF], 13),
        Err(RleError::UnexpectedEof)
    );
    let levels = [0b1010_0101, 0b0001_0110];
    let Ok(PageLevels::Mixed(mut decoder)) = BitRleDecoder::classify_bit_packed(&levels, 13) else {
        panic!("mixed levels");
    };
    // Read in pieces at a destination bit offset, then the rest passed over.
    let mut validity = [0xFF_u8; 3];
    assert_eq!(decoder.decode_bits(&levels, &mut validity, 3, 5), Ok(2));
    assert_eq!(decoder.decode_bits(&levels, &mut validity, 8, 6), Ok(4));
    assert_eq!(validity[0] >> 3, 0b0_0101);
    assert_eq!(validity[1] & 0x3F, 0b11_0101);
    assert_eq!(decoder.skip_bits(&levels, 2), Ok(1));
    assert_eq!(decoder.size_read(), 2);
}

#[test]
fn size_read_ends_at_the_current_run() {
    // A repeated run of 20 `true`s, then a bit-packed run of two groups.
    let stream = [40_u8, 1, 5, 0xAA, 0x55];
    let mut decoder = BitRleDecoder::default();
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
    // Empty input.
    assert_eq!(
        BitRleDecoder::classify(&[], 1),
        Err(RleError::UnexpectedEof)
    );
    // Truncated varint.
    assert_eq!(
        BitRleDecoder::classify(&[0x80], 1),
        Err(RleError::UnexpectedEof)
    );
    // 5th byte overflow (>= 0x10).
    assert_eq!(
        BitRleDecoder::classify(&[0x80, 0x80, 0x80, 0x80, 0x10], 1),
        Err(RleError::HeaderOverflow)
    );
    // Bit-packed group count overflowing `u32` when multiplied by 8.
    let mut overflow_bp = Vec::new();
    write_varint(&mut overflow_bp, ((u32::MAX / 8 + 1) << 1) | 1);
    assert_eq!(
        BitRleDecoder::classify(&overflow_bp, 1),
        Err(RleError::HeaderOverflow)
    );
    // RLE run missing its value byte.
    assert_eq!(
        BitRleDecoder::classify(&[4], 2),
        Err(RleError::UnexpectedEof)
    );
    // RLE run with level value > 1.
    assert_eq!(
        BitRleDecoder::classify(&[4, 2], 2),
        Err(RleError::ValueOutOfRange { value: 2, max: 1 })
    );
    // Bit-packed run missing payload bytes.
    let PageLevels::Mixed(mut decoder) = BitRleDecoder::classify(&[3], 5).unwrap() else {
        panic!("expected Mixed");
    };
    let mut validity = [0_u8; 1];
    assert_eq!(
        decoder.decode_bits(&[3], &mut validity, 0, 5),
        Err(RleError::UnexpectedEof)
    );
    // Max legal bit-packed group count on a truncated buffer must return UnexpectedEof
    // without overflowing span math on either 32-bit or 64-bit targets.
    let mut huge_bp = Vec::new();
    write_varint(&mut huge_bp, ((u32::MAX / 8) << 1) | 1);
    let PageLevels::Mixed(mut huge_dec) = BitRleDecoder::classify(&huge_bp, 1).unwrap() else {
        panic!("expected Mixed");
    };
    assert_eq!(
        huge_dec.skip_bits(&huge_bp, u32::MAX / 8 * 8),
        Err(RleError::UnexpectedEof)
    );
    let mut huge_validity = [0_u8; 2];
    assert_eq!(
        huge_dec.decode_bits(&huge_bp, &mut huge_validity, 0, 16),
        Err(RleError::UnexpectedEof)
    );
}

#[derive(Debug, Clone)]
enum GeneralTestRun {
    Repeated { value: u32, count: u32 },
    BitPacked { values: Vec<u32> },
}

fn serialize_general_runs(runs: &[GeneralTestRun], bit_width: u8) -> (Vec<u8>, Vec<u32>) {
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
                let w = usize::from(bit_width);
                let mut packed = vec![0_u8; groups * w];
                let mut bit_pos = 0_usize;
                for &raw in &values[..groups * 8] {
                    let v = raw & mask;
                    expected.push(v);
                    for b in 0..w {
                        if (v >> b) & 1 != 0 {
                            packed[bit_pos >> 3] |= 1_u8 << (bit_pos & 7);
                        }
                        bit_pos += 1;
                    }
                }
                encoded.extend_from_slice(&packed);
            }
        }
    }
    (encoded, expected)
}

/// Packs `values` LSB-first at `bit_width` bits each into the fewest whole bytes, the
/// way a writer that does not pad its final bit-packed group stores them.
fn pack_unpadded(values: &[u32], bit_width: u8) -> Vec<u8> {
    let bit_count = values.len() * usize::from(bit_width);
    let mut packed = vec![0_u8; bit_count.div_ceil(8)];
    for (index, &value) in values.iter().enumerate() {
        for bit in 0..usize::from(bit_width) {
            if (value >> bit) & 1 == 1 {
                let position = index * usize::from(bit_width) + bit;
                packed[position / 8] |= 1 << (position % 8);
            }
        }
    }
    packed
}

#[test]
fn general_rle_accepts_truncated_final_bit_packed_group() {
    // arrow-rs reads writers that end a page's final bit-packed group at the last
    // value's byte instead of padding the group; the decoder must too.
    for bit_width in 1_u8..=32 {
        let max_value = u32::MAX >> (32 - u32::from(bit_width));
        let values: Vec<u32> = (0_u32..20)
            .map(|i| i.wrapping_mul(0x9E37_79B9) & max_value)
            .collect();
        let packed = pack_unpadded(&values, bit_width);
        // Values whose bits the stored bytes fully hold: the 20 written plus any the
        // final byte's padding bits happen to cover.
        let backed_count = (packed.len() * 8 / usize::from(bit_width)).min(24);
        let mut encoded = vec![(3_u8 << 1) | 1];
        encoded.extend_from_slice(&packed);
        let max_exclusive = u32::MAX;

        let new_decoder = || RleDecoder::new(bit_width).unwrap();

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
        RleDecoder::new(33),
        Err(RleError::InvalidBitWidth { bit_width: 33 })
    );

    // bit_width == 0 with empty payload.
    let mut dec0 = RleDecoder::new(0).unwrap();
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
    let mut dec = RleDecoder::new(3).unwrap();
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

proptest! {
    #[test]
    fn random_legal_rle_streams_match_reference(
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
        let total_u32 = u32::try_from(total).unwrap();

        // Skipping counts the same valid rows as the reference, whatever the steps.
        if let PageLevels::Mixed(mut skipper) =
            BitRleDecoder::classify(&encoded, total_u32).unwrap()
        {
            let mut done = 0_usize;
            let mut step_index = 0_usize;
            while done < total {
                let step = batch_sizes[step_index % batch_sizes.len()] as usize;
                step_index += 1;
                let take = (total - done).min(step);
                let skipped = skipper
                    .skip_bits(&encoded, u32::try_from(take).unwrap())
                    .unwrap();
                let want: u32 = expected[done..done + take].iter().map(|&b| u32::from(b)).sum();
                prop_assert_eq!(skipped, want);
                done += take;
            }
        }

        let classified = BitRleDecoder::classify(&encoded, total_u32).unwrap();
        let mut validity = vec![0x55_u8; (init_offset + total).div_ceil(8)];
        let valid_total = match classified {
            PageLevels::AllValid => {
                fill_bits(&mut validity, init_offset, total, true);
                total_u32
            }
            PageLevels::AllNull => {
                fill_bits(&mut validity, init_offset, total, false);
                0
            }
            PageLevels::Mixed(mut decoder) => {
                let mut done = 0_usize;
                let mut valid = 0_u32;
                let mut step_index = 0_usize;
                while done < total {
                    let step = batch_sizes[step_index % batch_sizes.len()] as usize;
                    step_index += 1;
                    let take = (total - done).min(step);
                    valid += decoder
                        .decode_bits(
                            &encoded,
                            &mut validity,
                            init_offset + done,
                            u32::try_from(take).unwrap(),
                        )
                        .unwrap();
                    done += take;
                }
                valid
            }
        };

        let expected_valid: u32 = expected.iter().map(|&b| u32::from(b)).sum();
        prop_assert_eq!(valid_total, expected_valid);
        for (i, &want) in expected.iter().enumerate() {
            prop_assert_eq!(bit_at(&validity, init_offset + i), want);
        }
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

        let mut dec = RleDecoder::new(bit_width).unwrap();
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
        let mut dec_skip = RleDecoder::new(bit_width).unwrap();
        dec_skip.skip(&encoded, u32::try_from(skip).unwrap()).unwrap();
        let mut tail = vec![0_u32; total - skip];
        dec_skip.decode_u32(&encoded, &mut tail, max_exclusive).unwrap();
        prop_assert_eq!(&tail, &expected[skip..]);
    }

    #[test]
    fn arbitrary_bytes_never_panic_rle(
        input in prop::collection::vec(any::<u8>(), 0..128),
        count in 1_u32..256,
        bit_width in 0_u8..=33,
        max_exclusive in 0_u32..512,
    ) {
        if let Ok(PageLevels::Mixed(mut decoder)) = BitRleDecoder::classify(&input, count) {
            let mut validity = vec![0_u8; (count as usize).div_ceil(8)];
            let _ = decoder.decode_bits(&input, &mut validity, 0, count);
        }
        if let Ok(PageLevels::Mixed(mut decoder)) = BitRleDecoder::classify(&input, count) {
            let _ = decoder.skip_bits(&input, count);
        }
        if let Ok(mut dec) = RleDecoder::new(bit_width) {
            let mut out = vec![0_u32; count as usize];
            let _ = dec.decode_u32(&input, &mut out, max_exclusive);
        }
        if let Ok(mut dec) = RleDecoder::new(bit_width) {
            let _ = dec.skip(&input, count);
        }
    }
}
