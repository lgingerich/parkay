use proptest::prelude::*;

use super::*;

const GROUP_COUNTS: &[usize] = &[0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 32, 64];

fn max_value_for_width(bit_width: u8) -> u64 {
    if bit_width == 0 {
        0
    } else {
        u64::MAX >> (64 - bit_width)
    }
}

fn pattern_values(count: usize, bit_width: u8) -> Vec<u64> {
    let max_val = max_value_for_width(bit_width);
    (0..count)
        .map(|i| {
            let idx = i as u64;
            let raw = match i {
                0 => 0,
                1 => max_val,
                2 => max_val >> 1,
                3 => 1 & max_val,
                _ => idx
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .rotate_left(17)
                    .wrapping_add(idx),
            };
            raw & max_val
        })
        .collect()
}

#[test]
fn unpack_u8_all_bit_widths_and_group_counts() {
    for bit_width in 0_u8..=8 {
        for &groups in GROUP_COUNTS {
            let count = groups * 8;
            let expected: Vec<u8> = pattern_values(count, bit_width)
                .into_iter()
                .map(|v| v as u8)
                .collect();
            let packed = pack_lsb(&expected, bit_width);
            let mut got = vec![0xAA_u8; count];
            unpack_groups_u8(&packed, &mut got, bit_width);
            assert_eq!(got, expected, "u8 bw={bit_width} groups={groups}");

            if groups >= 1 {
                assert_eq!(
                    unpack_group_padded::<u8>(&packed[..usize::from(bit_width)], bit_width),
                    expected[..8],
                    "u8 padded full bw={bit_width}"
                );
                if bit_width > 0 {
                    let needed = (3 * usize::from(bit_width)).div_ceil(8);
                    let partial = unpack_group_padded::<u8>(&packed[..needed], bit_width);
                    assert_eq!(&partial[..3], &expected[..3], "u8 partial bw={bit_width}");
                }
            }
        }
    }
}

#[test]
fn unpack_u16_all_bit_widths_and_group_counts() {
    for bit_width in 0_u8..=16 {
        for &groups in GROUP_COUNTS {
            let count = groups * 8;
            let expected: Vec<u16> = pattern_values(count, bit_width)
                .into_iter()
                .map(|v| v as u16)
                .collect();
            let packed = pack_lsb(&expected, bit_width);
            let mut got = vec![0xBEEF_u16; count];
            unpack_groups_u16(&packed, &mut got, bit_width);
            assert_eq!(got, expected, "u16 bw={bit_width} groups={groups}");

            let mut got_bytes = vec![0xA5_u8; count * 2];
            unpack_groups_le_bytes_u16(&packed, &mut got_bytes, bit_width);
            let expected_bytes: Vec<u8> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
            assert_eq!(
                got_bytes, expected_bytes,
                "u16 le bytes bw={bit_width} groups={groups}"
            );

            if groups >= 1 {
                assert_eq!(
                    unpack_group_padded::<u16>(&packed[..usize::from(bit_width)], bit_width),
                    expected[..8],
                    "u16 padded full bw={bit_width}"
                );
                if bit_width > 0 {
                    let needed = (3 * usize::from(bit_width)).div_ceil(8);
                    let partial = unpack_group_padded::<u16>(&packed[..needed], bit_width);
                    assert_eq!(&partial[..3], &expected[..3], "u16 partial bw={bit_width}");
                }
            }
        }
    }
}

#[test]
fn unpack_u32_all_bit_widths_and_group_counts() {
    for bit_width in 0_u8..=32 {
        for &groups in GROUP_COUNTS {
            let count = groups * 8;
            let expected: Vec<u32> = pattern_values(count, bit_width)
                .into_iter()
                .map(|v| v as u32)
                .collect();
            let packed = pack_lsb_u32(&expected, bit_width);
            let mut got = vec![0xDEAD_BEEF_u32; count];
            unpack_groups_u32(&packed, &mut got, bit_width);
            assert_eq!(got, expected, "u32 bw={bit_width} groups={groups}");

            let mut got_bytes = vec![0xA5_u8; count * 4];
            unpack_groups_le_bytes_u32(&packed, &mut got_bytes, bit_width);
            let expected_bytes: Vec<u8> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
            assert_eq!(
                got_bytes, expected_bytes,
                "u32 le bytes bw={bit_width} groups={groups}"
            );

            if groups >= 1 {
                assert_eq!(
                    unpack_group_padded::<u32>(&packed[..usize::from(bit_width)], bit_width),
                    expected[..8],
                    "u32 padded full bw={bit_width}"
                );
                if bit_width > 0 {
                    let needed = (3 * usize::from(bit_width)).div_ceil(8);
                    let partial = unpack_group_padded::<u32>(&packed[..needed], bit_width);
                    assert_eq!(&partial[..3], &expected[..3], "u32 partial bw={bit_width}");
                }
            }
        }
    }
}

#[test]
fn unpack_u64_all_bit_widths_and_group_counts() {
    for bit_width in 0_u8..=64 {
        for &groups in GROUP_COUNTS {
            let count = groups * 8;
            let expected = pattern_values(count, bit_width);
            let packed = pack_lsb_u64(&expected, bit_width);
            let mut got = vec![0xDEAD_BEEF_u64; count];
            unpack_groups_u64(&packed, &mut got, bit_width);
            assert_eq!(got, expected, "u64 bw={bit_width} groups={groups}");

            if groups >= 1 {
                assert_eq!(
                    unpack_group_padded::<u64>(&packed[..usize::from(bit_width)], bit_width),
                    expected[..8],
                    "u64 padded full bw={bit_width}"
                );
                if bit_width > 0 {
                    let needed = (3 * usize::from(bit_width)).div_ceil(8);
                    let partial = unpack_group_padded::<u64>(&packed[..needed], bit_width);
                    assert_eq!(&partial[..3], &expected[..3], "u64 partial bw={bit_width}");
                }
            }
        }
    }
}

#[test]
fn unpack_checked_u8_boundaries_and_first_offender() {
    for bit_width in 0_u8..=8 {
        assert_eq!(unpack_groups_checked_u8(&[], &mut [], bit_width, 0), Ok(()));
    }
    let mut zeros = [0xFF_u8; 16];
    assert_eq!(unpack_groups_checked_u8(&[], &mut zeros, 0, 0), Err(0));
    assert_eq!(unpack_groups_checked_u8(&[], &mut zeros, 0, 1), Ok(()));
    assert_eq!(zeros, [0; 16]);

    for bit_width in 1_u8..=8 {
        let max_val = ((1_u32 << bit_width) - 1) as u8;
        let count = 32 * 8; // 32 groups exercises SIMD body + scalar tail across all widths.
        let mut base = vec![0_u8; count];
        for (i, slot) in base.iter_mut().enumerate() {
            *slot = if max_val <= 1 { 0 } else { (i as u8) % max_val };
        }
        let max_present = base.iter().copied().max().unwrap_or(0);
        let limit = u32::from(max_present) + 1;

        let packed_ok = pack_lsb(&base, bit_width);
        let mut dst = vec![0xAA_u8; count];
        assert_eq!(
            unpack_groups_checked_u8(&packed_ok, &mut dst, bit_width, limit),
            Ok(()),
            "u8 checked pass bw={bit_width}"
        );
        assert_eq!(dst, base);

        // Failing value at lane 0, middle SIMD lane, and final scalar-tail lane.
        for bad_pos in [0_usize, 67, count - 1] {
            let mut vals = base.clone();
            vals[bad_pos] = max_val;
            // Place an equal-or-larger offender later only when there's room to check
            // that the FIRST offending lane is returned.
            if max_val > 1 && bad_pos + 3 < count {
                vals[bad_pos] = max_val - 1;
                vals[bad_pos + 3] = max_val;
                let strict_limit = u32::from(max_val - 1);
                let packed_bad = pack_lsb(&vals, bit_width);
                let mut out = vec![0_u8; count];
                assert_eq!(
                    unpack_groups_checked_u8(&packed_bad, &mut out, bit_width, strict_limit),
                    Err(u32::from(max_val - 1)),
                    "u8 first offender bw={bit_width} pos={bad_pos}"
                );
            } else {
                let packed_bad = pack_lsb(&vals, bit_width);
                let mut out = vec![0_u8; count];
                assert_eq!(
                    unpack_groups_checked_u8(&packed_bad, &mut out, bit_width, u32::from(max_val)),
                    Err(u32::from(max_val)),
                    "u8 offender bw={bit_width} pos={bad_pos}"
                );
            }
        }
    }
}

#[test]
fn unpack_checked_u16_boundaries_and_first_offender() {
    for bit_width in 0_u8..=16 {
        assert_eq!(
            unpack_groups_checked_u16(&[], &mut [], bit_width, 0),
            Ok(())
        );
        assert_eq!(
            unpack_groups_checked_le_bytes_u16(&[], &mut [], bit_width, 0),
            Ok(())
        );
    }
    let mut zeros = [0xFFFF_u16; 16];
    assert_eq!(unpack_groups_checked_u16(&[], &mut zeros, 0, 0), Err(0));
    assert_eq!(unpack_groups_checked_u16(&[], &mut zeros, 0, 1), Ok(()));
    assert_eq!(zeros, [0; 16]);

    for bit_width in 1_u8..=16 {
        let max_val = ((1_u32 << bit_width) - 1) as u16;
        let count = 24 * 8;
        let base: Vec<u16> = (0..count)
            .map(|i| {
                if max_val <= 1 {
                    0
                } else {
                    (i as u16).wrapping_mul(251) % max_val
                }
            })
            .collect();
        let limit = u32::from(base.iter().copied().max().unwrap_or(0)) + 1;

        let packed_ok = pack_lsb(&base, bit_width);
        let mut dst = vec![0xBEEF_u16; count];
        assert_eq!(
            unpack_groups_checked_u16(&packed_ok, &mut dst, bit_width, limit),
            Ok(()),
            "u16 checked pass bw={bit_width}"
        );
        assert_eq!(dst, base);

        let mut dst_bytes = vec![0xAA_u8; count * 2];
        assert_eq!(
            unpack_groups_checked_le_bytes_u16(&packed_ok, &mut dst_bytes, bit_width, limit),
            Ok(()),
            "u16 le bytes checked pass bw={bit_width}"
        );
        let expected_bytes: Vec<u8> = base.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(dst_bytes, expected_bytes);

        for bad_pos in [0_usize, 59, count - 1] {
            let mut vals = base.clone();
            let (expected_err, strict_limit) = if max_val > 2 && bad_pos + 2 < count {
                vals[bad_pos] = max_val - 1;
                vals[bad_pos + 2] = max_val;
                (u32::from(max_val - 1), u32::from(max_val - 1))
            } else {
                vals[bad_pos] = max_val;
                (u32::from(max_val), u32::from(max_val))
            };
            let packed_bad = pack_lsb(&vals, bit_width);
            let mut out = vec![0_u16; count];
            assert_eq!(
                unpack_groups_checked_u16(&packed_bad, &mut out, bit_width, strict_limit),
                Err(expected_err),
                "u16 offender bw={bit_width} pos={bad_pos}"
            );
            let mut out_bytes = vec![0_u8; count * 2];
            assert_eq!(
                unpack_groups_checked_le_bytes_u16(
                    &packed_bad,
                    &mut out_bytes,
                    bit_width,
                    strict_limit
                ),
                Err(expected_err),
                "u16 le bytes offender bw={bit_width} pos={bad_pos}"
            );
        }
    }
}

#[test]
fn unpack_checked_u32_boundaries_and_first_offender() {
    for bit_width in 0_u8..=32 {
        assert_eq!(
            unpack_groups_checked_u32(&[], &mut [], bit_width, 0),
            Ok(())
        );
        assert_eq!(
            unpack_groups_checked_le_bytes_u32(&[], &mut [], bit_width, 0),
            Ok(())
        );
    }
    let mut zeros = [0xDEAD_BEEF_u32; 16];
    assert_eq!(unpack_groups_checked_u32(&[], &mut zeros, 0, 0), Err(0));
    assert_eq!(unpack_groups_checked_u32(&[], &mut zeros, 0, 1), Ok(()));
    assert_eq!(zeros, [0; 16]);

    for bit_width in 1_u8..=32 {
        let max_val = max_value_for_width(bit_width) as u32;
        let count = 24 * 8;
        let base: Vec<u32> = (0..count)
            .map(|i| {
                if max_val <= 1 {
                    0
                } else {
                    (i as u32).wrapping_mul(0x9E37_79B9) % max_val
                }
            })
            .collect();
        let max_present = base.iter().copied().max().unwrap_or(0);
        let limit = max_present.saturating_add(1);

        let packed_ok = pack_lsb_u32(&base, bit_width);
        let mut dst = vec![0xDEAD_BEEF_u32; count];
        assert_eq!(
            unpack_groups_checked_u32(&packed_ok, &mut dst, bit_width, limit),
            Ok(()),
            "u32 checked pass bw={bit_width}"
        );
        assert_eq!(dst, base);

        let mut dst_bytes = vec![0xAA_u8; count * 4];
        assert_eq!(
            unpack_groups_checked_le_bytes_u32(&packed_ok, &mut dst_bytes, bit_width, limit),
            Ok(()),
            "u32 le bytes checked pass bw={bit_width}"
        );
        let expected_bytes: Vec<u8> = base.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(dst_bytes, expected_bytes);

        for bad_pos in [0_usize, 59, count - 1] {
            let mut vals = base.clone();
            let (expected_err, strict_limit) = if max_val > 2 && bad_pos + 2 < count {
                vals[bad_pos] = max_val - 1;
                vals[bad_pos + 2] = max_val;
                (max_val - 1, max_val - 1)
            } else {
                vals[bad_pos] = max_val;
                (max_val, max_val)
            };
            let packed_bad = pack_lsb_u32(&vals, bit_width);
            let mut out = vec![0_u32; count];
            assert_eq!(
                unpack_groups_checked_u32(&packed_bad, &mut out, bit_width, strict_limit),
                Err(expected_err),
                "u32 offender bw={bit_width} pos={bad_pos}"
            );
            let mut out_bytes = vec![0_u8; count * 4];
            assert_eq!(
                unpack_groups_checked_le_bytes_u32(
                    &packed_bad,
                    &mut out_bytes,
                    bit_width,
                    strict_limit
                ),
                Err(expected_err),
                "u32 le bytes offender bw={bit_width} pos={bad_pos}"
            );
        }
    }
}

proptest! {
    #[test]
    fn proptest_unpack_u8_round_trip(
        bit_width in 0_u8..=8,
        groups in 0_usize..=20,
        seed in any::<u64>(),
    ) {
        let mask = max_value_for_width(bit_width) as u8;
        let count = groups * 8;
        let mut state = seed;
        let values: Vec<u8> = (0..count)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                ((state >> 32) as u8) & mask
            })
            .collect();
        let packed = pack_lsb(&values, bit_width);
        let mut got = vec![0x55_u8; count];
        unpack_groups_u8(&packed, &mut got, bit_width);
        prop_assert_eq!(&got, &values);

        let limit = u32::from((state & 0xFF) as u8);
        let expected_err = values.iter().copied().map(u32::from).find(|&v| v >= limit);
        let mut checked_out = vec![0x55_u8; count];
        let res = unpack_groups_checked_u8(&packed, &mut checked_out, bit_width, limit);
        if let Some(first) = expected_err {
            prop_assert_eq!(res, Err(first));
        } else {
            prop_assert_eq!(res, Ok(()));
            prop_assert_eq!(checked_out, values);
        }
    }

    #[test]
    fn proptest_unpack_u16_round_trip(
        bit_width in 0_u8..=16,
        groups in 0_usize..=20,
        seed in any::<u64>(),
    ) {
        let mask = max_value_for_width(bit_width) as u16;
        let count = groups * 8;
        let mut state = seed;
        let values: Vec<u16> = (0..count)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                ((state >> 32) as u16) & mask
            })
            .collect();
        let packed = pack_lsb(&values, bit_width);
        let mut got = vec![0x5555_u16; count];
        unpack_groups_u16(&packed, &mut got, bit_width);
        prop_assert_eq!(&got, &values);

        let limit = u32::from((state & 0xFFFF) as u16);
        let expected_err = values.iter().copied().map(u32::from).find(|&v| v >= limit);
        let mut checked_out = vec![0x5555_u16; count];
        let res = unpack_groups_checked_u16(&packed, &mut checked_out, bit_width, limit);
        if let Some(first) = expected_err {
            prop_assert_eq!(res, Err(first));
        } else {
            prop_assert_eq!(res, Ok(()));
            prop_assert_eq!(checked_out, values);
        }
    }

    #[test]
    fn proptest_unpack_u32_round_trip(
        bit_width in 0_u8..=32,
        groups in 0_usize..=20,
        seed in any::<u64>(),
    ) {
        let mask = max_value_for_width(bit_width) as u32;
        let count = groups * 8;
        let mut state = seed;
        let values: Vec<u32> = (0..count)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                ((state >> 32) as u32) & mask
            })
            .collect();
        let packed = pack_lsb_u32(&values, bit_width);
        let mut got = vec![0x5555_5555_u32; count];
        unpack_groups_u32(&packed, &mut got, bit_width);
        prop_assert_eq!(&got, &values);

        let limit = (state >> 32) as u32;
        let expected_err = values.iter().copied().find(|&v| v >= limit);
        let mut checked_out = vec![0x5555_5555_u32; count];
        let res = unpack_groups_checked_u32(&packed, &mut checked_out, bit_width, limit);
        if let Some(first) = expected_err {
            prop_assert_eq!(res, Err(first));
        } else {
            prop_assert_eq!(res, Ok(()));
            prop_assert_eq!(checked_out, values);
        }
    }

    #[test]
    fn proptest_unpack_u64_round_trip(
        bit_width in 0_u8..=64,
        groups in 0_usize..=20,
        seed in any::<u64>(),
    ) {
        let mask = max_value_for_width(bit_width);
        let count = groups * 8;
        let mut state = seed;
        let values: Vec<u64> = (0..count)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                state & mask
            })
            .collect();
        let packed = pack_lsb_u64(&values, bit_width);
        let mut got = vec![0x5555_5555_5555_5555_u64; count];
        unpack_groups_u64(&packed, &mut got, bit_width);
        prop_assert_eq!(got, values);
    }

    #[test]
    fn proptest_unpack_delta_prefix_sum_u32(
        bit_width in 0_u8..=32,
        groups in 0_usize..=20,
        min_delta in any::<u32>(),
        prev in any::<u32>(),
        slack in 0_usize..=32,
        seed in any::<u64>(),
    ) {
        let mask = max_value_for_width(bit_width) as u32;
        let count = groups * 8;
        let mut state = seed;
        let deltas: Vec<u32> = (0..count)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                ((state >> 32) as u32) & mask
            })
            .collect();
        let mut packed = pack_lsb_u32(&deltas, bit_width);
        packed.resize(packed.len() + slack, 0xFF);

        let (expected_bytes, expected_last) = scalar_delta_prefix_sum_u32(&deltas, min_delta, prev);
        let mut got = vec![0xA5_u8; count * 4];
        let got_last = unpack_delta_prefix_sum_u32(&packed, &mut got, bit_width, min_delta, prev);
        prop_assert_eq!(got, expected_bytes);
        prop_assert_eq!(got_last, expected_last);
    }

    #[test]
    fn proptest_unpack_delta_prefix_sum_u64(
        bit_width in 0_u8..=64,
        groups in 0_usize..=20,
        min_delta in any::<u64>(),
        prev in any::<u64>(),
        slack in 0_usize..=32,
        seed in any::<u64>(),
    ) {
        let mask = max_value_for_width(bit_width);
        let count = groups * 8;
        let mut state = seed;
        let deltas: Vec<u64> = (0..count)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                state & mask
            })
            .collect();
        let mut packed = pack_lsb_u64(&deltas, bit_width);
        packed.resize(packed.len() + slack, 0xFF);

        let (expected_bytes, expected_last) = scalar_delta_prefix_sum_u64(&deltas, min_delta, prev);
        let mut got = vec![0xA5_u8; count * 8];
        let got_last = unpack_delta_prefix_sum_u64(&packed, &mut got, bit_width, min_delta, prev);
        prop_assert_eq!(got, expected_bytes);
        prop_assert_eq!(got_last, expected_last);
    }
}

fn scalar_delta_prefix_sum_u32(deltas: &[u32], min_delta: u32, prev: u32) -> (Vec<u8>, u32) {
    let mut out = Vec::with_capacity(deltas.len() * 4);
    let mut acc = prev;
    for &d in deltas {
        acc = acc.wrapping_add(min_delta.wrapping_add(d));
        out.extend_from_slice(&acc.to_le_bytes());
    }
    (out, acc)
}

fn scalar_delta_prefix_sum_u64(deltas: &[u64], min_delta: u64, prev: u64) -> (Vec<u8>, u64) {
    let mut out = Vec::with_capacity(deltas.len() * 8);
    let mut acc = prev;
    for &d in deltas {
        acc = acc.wrapping_add(min_delta.wrapping_add(d));
        out.extend_from_slice(&acc.to_le_bytes());
    }
    (out, acc)
}

#[test]
fn unpack_delta_prefix_sum_u32_all_widths_groups_and_wraps() {
    let cases: &[(u32, u32)] = &[
        (0, 0),
        (0, 0xDEAD_BEEF),
        (1, 0),
        (17, 1000),
        (u32::MAX - 5, u32::MAX - 3),
        (i32::MIN.cast_unsigned(), i32::MAX.cast_unsigned()),
    ];

    for bit_width in 0_u8..=32 {
        for &groups in GROUP_COUNTS {
            let count = groups * 8;
            let deltas: Vec<u32> = pattern_values(count, bit_width)
                .into_iter()
                .map(|v| v as u32)
                .collect();
            let packed = pack_lsb_u32(&deltas, bit_width);
            let mut packed_slack = packed.clone();
            packed_slack.extend_from_slice(&[0xFF; 19]);

            for &(min_delta, prev) in cases {
                let (expected_bytes, expected_last) =
                    scalar_delta_prefix_sum_u32(&deltas, min_delta, prev);

                let mut got = vec![0x5A_u8; count * 4];
                let got_last =
                    unpack_delta_prefix_sum_u32(&packed, &mut got, bit_width, min_delta, prev);
                assert_eq!(
                    got, expected_bytes,
                    "u32 delta exact bw={bit_width} groups={groups} min={min_delta:#x} prev={prev:#x}"
                );
                assert_eq!(
                    got_last, expected_last,
                    "u32 delta exact last bw={bit_width} groups={groups}"
                );

                let mut got_slack = vec![0x5A_u8; count * 4];
                let got_slack_last = unpack_delta_prefix_sum_u32(
                    &packed_slack,
                    &mut got_slack,
                    bit_width,
                    min_delta,
                    prev,
                );
                assert_eq!(
                    got_slack, expected_bytes,
                    "u32 delta slack bw={bit_width} groups={groups} min={min_delta:#x} prev={prev:#x}"
                );
                assert_eq!(
                    got_slack_last, expected_last,
                    "u32 delta slack last bw={bit_width} groups={groups}"
                );
            }
        }
    }
}

#[test]
fn unpack_delta_prefix_sum_u64_all_widths_groups_and_wraps() {
    let cases: &[(u64, u64)] = &[
        (0, 0),
        (0, 0x0123_4567_89AB_CDEF),
        (1, 0),
        (17, 1000),
        (u64::MAX - 5, u64::MAX - 3),
        (i64::MIN.cast_unsigned(), i64::MAX.cast_unsigned()),
    ];

    for bit_width in 0_u8..=64 {
        for &groups in GROUP_COUNTS {
            let count = groups * 8;
            let deltas = pattern_values(count, bit_width);
            let packed = pack_lsb_u64(&deltas, bit_width);
            let mut packed_slack = packed.clone();
            packed_slack.extend_from_slice(&[0xFF; 23]);

            for &(min_delta, prev) in cases {
                let (expected_bytes, expected_last) =
                    scalar_delta_prefix_sum_u64(&deltas, min_delta, prev);

                let mut got = vec![0x5A_u8; count * 8];
                let got_last =
                    unpack_delta_prefix_sum_u64(&packed, &mut got, bit_width, min_delta, prev);
                assert_eq!(
                    got, expected_bytes,
                    "u64 delta exact bw={bit_width} groups={groups} min={min_delta:#x} prev={prev:#x}"
                );
                assert_eq!(
                    got_last, expected_last,
                    "u64 delta exact last bw={bit_width} groups={groups}"
                );

                let mut got_slack = vec![0x5A_u8; count * 8];
                let got_slack_last = unpack_delta_prefix_sum_u64(
                    &packed_slack,
                    &mut got_slack,
                    bit_width,
                    min_delta,
                    prev,
                );
                assert_eq!(
                    got_slack, expected_bytes,
                    "u64 delta slack bw={bit_width} groups={groups} min={min_delta:#x} prev={prev:#x}"
                );
                assert_eq!(
                    got_slack_last, expected_last,
                    "u64 delta slack last bw={bit_width} groups={groups}"
                );
            }
        }
    }
}
