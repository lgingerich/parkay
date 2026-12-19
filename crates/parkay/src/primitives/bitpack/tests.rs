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

    #[test]
    fn proptest_unpack_alp_f32(
        bit_width in 0_u8..=32,
        groups in 0_usize..=20,
        base in any::<i32>(),
        exp_idx in 0_usize..=10,
        fac_offset in 0_usize..=10,
        slack in 0_usize..=32,
        seed in any::<u64>(),
    ) {
        let fac_idx = fac_offset % (exp_idx + 1);
        let scale0 = POW10_F32_TEST[fac_idx];
        let scale1 = NEG_POW10_F32_TEST[exp_idx];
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

        let expected = scalar_alp_f32(&deltas, base, scale0, scale1);
        let mut got = vec![0xA5_u8; count * 4];
        unpack_alp_f32(&packed, &mut got, bit_width, base, scale0, scale1);
        prop_assert_eq!(got, expected);
    }

    #[test]
    fn proptest_unpack_alp_f64(
        bit_width in 0_u8..=64,
        groups in 0_usize..=20,
        base in any::<i64>(),
        exp_idx in 0_usize..=18,
        fac_offset in 0_usize..=18,
        slack in 0_usize..=32,
        seed in any::<u64>(),
    ) {
        let fac_idx = fac_offset % (exp_idx + 1);
        let scale0 = POW10_F64_TEST[fac_idx];
        let scale1 = NEG_POW10_F64_TEST[exp_idx];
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

        let expected = scalar_alp_f64(&deltas, base, scale0, scale1);
        let mut got = vec![0xA5_u8; count * 8];
        unpack_alp_f64(&packed, &mut got, bit_width, base, scale0, scale1);
        prop_assert_eq!(got, expected);
    }

    #[test]
    fn proptest_eval_packed_eq_u32(
        bit_width in 0_u8..=32,
        groups in 0_usize..=24,
        bit_offset in 0_usize..=15,
        slack in 0_usize..=24,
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
        let target = if count > 0 && (state & 1) == 0 {
            values[(state as usize >> 8) % count]
        } else {
            (state >> 32) as u32
        };
        let mut packed = pack_lsb_u32(&values, bit_width);
        packed.resize(packed.len() + slack, 0xFF);

        let total_bits = bit_offset + count + 13;
        let initial: Vec<u8> = (0..total_bits.div_ceil(8))
            .map(|i| ((seed.wrapping_add(i as u64 * 0x51)) & 0xFF) as u8)
            .collect();
        let limit = if (state & 2) == 0 {
            values.iter().copied().max().unwrap_or(0).saturating_add(1)
        } else {
            ((state >> 16) as u32) & mask
        };
        let bounded = bit_width < 32 && (1_u64 << bit_width) <= u64::from(limit);

        let expected_err = if bounded {
            None
        } else {
            values.iter().copied().find(|&v| v >= limit)
        };
        let mut sel = initial.clone();
        let res = eval_packed_eq_u32(
            &packed,
            bit_width,
            groups,
            target,
            limit,
            bounded,
            &mut sel,
            bit_offset,
        );
        if let Some(first) = expected_err {
            prop_assert_eq!(res, Err(first));
        } else {
            prop_assert_eq!(res, Ok(()));
            let expected_sel =
                scalar_apply_mask(&initial, bit_offset, &values, |v| v == target);
            prop_assert_eq!(sel, expected_sel);
        }
    }

    #[test]
    fn proptest_eval_packed_bitset128_u32(
        bit_width in 0_u8..=32,
        groups in 0_usize..=24,
        bit_offset in 0_usize..=15,
        words in any::<[u64; 2]>(),
        max_exclusive in 0_u32..=128,
        in_range in any::<bool>(),
        slack in 0_usize..=24,
        seed in any::<u64>(),
    ) {
        let mask = max_value_for_width(bit_width) as u32;
        let count = groups * 8;
        let mut state = seed;
        let values: Vec<u32> = (0..count)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let raw = ((state >> 32) as u32) & mask;
                if in_range && max_exclusive > 0 {
                    raw % max_exclusive
                } else {
                    raw
                }
            })
            .collect();
        let mut packed = pack_lsb_u32(&values, bit_width);
        packed.resize(packed.len() + slack, 0xFF);

        let total_bits = bit_offset + count + 13;
        let initial: Vec<u8> = (0..total_bits.div_ceil(8))
            .map(|i| ((seed.wrapping_add(i as u64 * 0x73)) & 0xFF) as u8)
            .collect();
        let bounded = bit_width < 32 && (1_u64 << bit_width) <= u64::from(max_exclusive);
        let expected_err = if bounded {
            None
        } else {
            values.iter().copied().find(|&v| v >= max_exclusive)
        };
        let mut sel = initial.clone();
        let res = eval_packed_bitset128_u32(
            &packed,
            bit_width,
            groups,
            words,
            max_exclusive,
            bounded,
            &mut sel,
            bit_offset,
        );
        if let Some(first) = expected_err {
            prop_assert_eq!(res, Err(first));
        } else {
            prop_assert_eq!(res, Ok(()));
            let expected_sel = scalar_apply_mask(&initial, bit_offset, &values, |v| {
                v < 128 && ((words[(v as usize) >> 6] >> (v & 63)) & 1) != 0
            });
            prop_assert_eq!(sel, expected_sel);
        }
    }
}

const POW10_F32_TEST: [f32; 11] = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10];
const NEG_POW10_F32_TEST: [f32; 11] = [
    1e0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10,
];
const POW10_F64_TEST: [f64; 19] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18,
];
const NEG_POW10_F64_TEST: [f64; 19] = [
    1e0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-13, 1e-14,
    1e-15, 1e-16, 1e-17, 1e-18,
];

fn scalar_alp_f32(deltas: &[u32], base: i32, scale0: f32, scale1: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(deltas.len() * 4);
    let base_u32 = base.cast_unsigned();
    for &d in deltas {
        let encoded = d.wrapping_add(base_u32).cast_signed();
        #[expect(
            clippy::cast_precision_loss,
            reason = "ALP normative decode converts signed integer to IEEE-754 float"
        )]
        let value = ((encoded as f32) * scale0) * scale1;
        out.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    out
}

fn scalar_alp_f64(deltas: &[u64], base: i64, scale0: f64, scale1: f64) -> Vec<u8> {
    let mut out = Vec::with_capacity(deltas.len() * 8);
    let base_u64 = base.cast_unsigned();
    for &d in deltas {
        let encoded = d.wrapping_add(base_u64).cast_signed();
        #[expect(
            clippy::cast_precision_loss,
            reason = "ALP normative decode converts signed integer to IEEE-754 float"
        )]
        let value = ((encoded as f64) * scale0) * scale1;
        out.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    out
}

fn scalar_apply_mask(
    initial: &[u8],
    bit_offset: usize,
    values: &[u32],
    matches: impl Fn(u32) -> bool,
) -> Vec<u8> {
    let mut out = initial.to_vec();
    for (row, &v) in values.iter().enumerate() {
        if !matches(v) {
            let pos = bit_offset + row;
            out[pos >> 3] &= !(1_u8 << (pos & 7));
        }
    }
    out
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

#[test]
fn unpack_alp_f32_all_widths_groups_bases_and_scales() {
    let bases: &[i32] = &[0, -1000, 1_000_000, i32::MIN, i32::MAX - 5];
    let scales: &[(f32, f32)] = &[
        (1e0, 1e0),
        (1e0, 1e-2),
        (1e0, 1e-10),
        (1e1, 1e-3),
        (1e4, 1e-10),
        (1e10, 1e-10),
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

            for &base in bases {
                for &(scale0, scale1) in scales {
                    let expected = scalar_alp_f32(&deltas, base, scale0, scale1);

                    let mut got = vec![0x5A_u8; count * 4];
                    unpack_alp_f32(&packed, &mut got, bit_width, base, scale0, scale1);
                    assert_eq!(
                        got, expected,
                        "alp f32 exact bw={bit_width} groups={groups} base={base} s=({scale0},{scale1})"
                    );

                    let mut got_slack = vec![0x5A_u8; count * 4];
                    unpack_alp_f32(
                        &packed_slack,
                        &mut got_slack,
                        bit_width,
                        base,
                        scale0,
                        scale1,
                    );
                    assert_eq!(
                        got_slack, expected,
                        "alp f32 slack bw={bit_width} groups={groups} base={base} s=({scale0},{scale1})"
                    );
                }
            }
        }
    }
}

#[test]
fn unpack_alp_f64_all_widths_groups_bases_and_scales() {
    let bases: &[i64] = &[0, -1_000_000_000, 1_000_000_000_000, i64::MIN, i64::MAX - 5];
    let scales: &[(f64, f64)] = &[
        (1e0, 1e0),
        (1e0, 1e-2),
        (1e0, 1e-18),
        (1e3, 1e-6),
        (1e9, 1e-18),
        (1e18, 1e-18),
    ];

    for bit_width in 0_u8..=64 {
        for &groups in GROUP_COUNTS {
            let count = groups * 8;
            let deltas = pattern_values(count, bit_width);
            let packed = pack_lsb_u64(&deltas, bit_width);
            let mut packed_slack = packed.clone();
            packed_slack.extend_from_slice(&[0xFF; 23]);

            for &base in bases {
                for &(scale0, scale1) in scales {
                    let expected = scalar_alp_f64(&deltas, base, scale0, scale1);

                    let mut got = vec![0x5A_u8; count * 8];
                    unpack_alp_f64(&packed, &mut got, bit_width, base, scale0, scale1);
                    assert_eq!(
                        got, expected,
                        "alp f64 exact bw={bit_width} groups={groups} base={base} s=({scale0},{scale1})"
                    );

                    let mut got_slack = vec![0x5A_u8; count * 8];
                    unpack_alp_f64(
                        &packed_slack,
                        &mut got_slack,
                        bit_width,
                        base,
                        scale0,
                        scale1,
                    );
                    assert_eq!(
                        got_slack, expected,
                        "alp f64 slack bw={bit_width} groups={groups} base={base} s=({scale0},{scale1})"
                    );
                }
            }
        }
    }
}

#[test]
fn eval_packed_eq_u32_all_widths_groups_offsets_and_errors() {
    for bit_width in 0_u8..=32 {
        assert_eq!(
            eval_packed_eq_u32(&[], bit_width, 0, 0, 0, false, &mut [], 0),
            Ok(())
        );
    }
    let mut zero_sel = [0xFF_u8; 4];
    assert_eq!(
        eval_packed_eq_u32(&[], 0, 2, 0, 0, false, &mut zero_sel, 0),
        Err(0)
    );

    for bit_width in 0_u8..=32 {
        let max_val = max_value_for_width(bit_width) as u32;
        for &groups in GROUP_COUNTS {
            let count = groups * 8;
            let values: Vec<u32> = pattern_values(count, bit_width)
                .into_iter()
                .map(|v| v as u32)
                .collect();
            let packed = pack_lsb_u32(&values, bit_width);
            let mut packed_slack = packed.clone();
            packed_slack.extend_from_slice(&[0xFF; 19]);

            let targets: Vec<u32> = if count == 0 {
                vec![0]
            } else {
                vec![0, values[count / 2], max_val, max_val.saturating_add(1)]
            };
            let max_present = values.iter().copied().max().unwrap_or(0);
            let exact_limit = max_present.saturating_add(1);
            let can_be_bounded = bit_width < 32 && (1_u64 << bit_width) <= u64::from(exact_limit);

            for &bit_offset in &[0_usize, 3, 8] {
                let total_bytes = (bit_offset + count + 11).div_ceil(8);
                let mut initial = vec![0xFF_u8; total_bytes];
                for row in (0..count).step_by(11) {
                    let pos = bit_offset + row;
                    initial[pos >> 3] &= !(1_u8 << (pos & 7));
                }

                for &target in &targets {
                    let expected =
                        scalar_apply_mask(&initial, bit_offset, &values, |v| v == target);
                    for bounded in [false, true] {
                        if bounded && !can_be_bounded {
                            continue;
                        }
                        if !bounded && max_present == u32::MAX {
                            continue;
                        }
                        for (label, src) in [("exact", &packed[..]), ("slack", &packed_slack[..])] {
                            let mut sel = initial.clone();
                            assert_eq!(
                                eval_packed_eq_u32(
                                    src,
                                    bit_width,
                                    groups,
                                    target,
                                    exact_limit,
                                    bounded,
                                    &mut sel,
                                    bit_offset,
                                ),
                                Ok(()),
                                "eq {label} bw={bit_width} groups={groups} off={bit_offset} target={target} bounded={bounded}"
                            );
                            assert_eq!(
                                sel, expected,
                                "eq mask {label} bw={bit_width} groups={groups} off={bit_offset} target={target} bounded={bounded}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn eval_packed_eq_u32_first_offender_all_widths() {
    for bit_width in 1_u8..=32 {
        let max_val = max_value_for_width(bit_width) as u32;
        let groups = 29_usize;
        let count = groups * 8;
        let base: Vec<u32> = (0..count)
            .map(|i| {
                if max_val <= 1 {
                    0
                } else {
                    (i as u32).wrapping_mul(0x9E37_79B9) % max_val
                }
            })
            .collect();
        for bad_pos in [0_usize, 67, 191, count - 1] {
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
            for &bit_offset in &[0_usize, 3] {
                let mut sel = vec![0xFF_u8; (bit_offset + count).div_ceil(8)];
                assert_eq!(
                    eval_packed_eq_u32(
                        &packed_bad,
                        bit_width,
                        groups,
                        0,
                        strict_limit,
                        false,
                        &mut sel,
                        bit_offset,
                    ),
                    Err(expected_err),
                    "eq offender bw={bit_width} pos={bad_pos} off={bit_offset}"
                );
            }
        }
    }
}

#[test]
fn eval_packed_bitset128_u32_all_widths_groups_offsets_and_errors() {
    let bitsets: &[([u64; 2], u32)] = &[
        ([0xA55A_0F0F_1234_5678, 0], 64),
        ([0x0000_0000_0000_0001, 0x8000_0000_0000_0001], 128),
        ([0xAAAA_5555_CCCC_3333, 0xF00F_5AA5_8765_4321], 100),
    ];

    for bit_width in 0_u8..=32 {
        assert_eq!(
            eval_packed_bitset128_u32(&[], bit_width, 0, [0, 0], 0, false, &mut [], 0),
            Ok(())
        );
    }
    let mut zero_sel = [0xFF_u8; 4];
    assert_eq!(
        eval_packed_bitset128_u32(&[], 0, 2, [1, 0], 0, false, &mut zero_sel, 0),
        Err(0)
    );

    for bit_width in 0_u8..=32 {
        for &(words, max_exclusive) in bitsets {
            let can_be_bounded = bit_width < 32 && (1_u64 << bit_width) <= u64::from(max_exclusive);
            for &groups in GROUP_COUNTS {
                let count = groups * 8;
                let values: Vec<u32> = pattern_values(count, bit_width)
                    .into_iter()
                    .map(|v| (v as u32) % max_exclusive)
                    .collect();
                let packed = pack_lsb_u32(&values, bit_width);
                let mut packed_slack = packed.clone();
                packed_slack.extend_from_slice(&[0xFF; 19]);

                for &bit_offset in &[0_usize, 3, 8] {
                    let total_bytes = (bit_offset + count + 11).div_ceil(8);
                    let mut initial = vec![0xFF_u8; total_bytes];
                    for row in (0..count).step_by(13) {
                        let pos = bit_offset + row;
                        initial[pos >> 3] &= !(1_u8 << (pos & 7));
                    }
                    let expected = scalar_apply_mask(&initial, bit_offset, &values, |v| {
                        ((words[(v as usize) >> 6] >> (v & 63)) & 1) != 0
                    });

                    for bounded in [false, true] {
                        if bounded && !can_be_bounded {
                            continue;
                        }
                        for (label, src) in [("exact", &packed[..]), ("slack", &packed_slack[..])] {
                            let mut sel = initial.clone();
                            assert_eq!(
                                eval_packed_bitset128_u32(
                                    src,
                                    bit_width,
                                    groups,
                                    words,
                                    max_exclusive,
                                    bounded,
                                    &mut sel,
                                    bit_offset,
                                ),
                                Ok(()),
                                "bitset {label} bw={bit_width} groups={groups} off={bit_offset} limit={max_exclusive} bounded={bounded}"
                            );
                            assert_eq!(
                                sel, expected,
                                "bitset mask {label} bw={bit_width} groups={groups} off={bit_offset} limit={max_exclusive} bounded={bounded}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn eval_packed_bitset128_u32_first_offender_all_widths() {
    for bit_width in 1_u8..=32 {
        let max_val = max_value_for_width(bit_width) as u32;
        let groups = 29_usize;
        let count = groups * 8;
        let limit = max_val.clamp(1, 100);
        let base: Vec<u32> = (0..count).map(|i| (i as u32 * 17) % limit).collect();
        let offender_lo = if bit_width >= 9 { 256 } else { limit };
        let offender_hi = max_val.max(offender_lo);
        for bad_pos in [0_usize, 67, 191, count - 1] {
            let mut vals = base.clone();
            vals[bad_pos] = offender_lo;
            if bad_pos + 2 < count {
                vals[bad_pos + 2] = offender_hi;
            }
            let packed_bad = pack_lsb_u32(&vals, bit_width);
            for &bit_offset in &[0_usize, 3] {
                let mut sel = vec![0xFF_u8; (bit_offset + count).div_ceil(8)];
                assert_eq!(
                    eval_packed_bitset128_u32(
                        &packed_bad,
                        bit_width,
                        groups,
                        [u64::MAX, u64::MAX],
                        limit,
                        false,
                        &mut sel,
                        bit_offset,
                    ),
                    Err(offender_lo),
                    "bitset offender bw={bit_width} pos={bad_pos} off={bit_offset}"
                );
            }
        }
    }
}

fn scalar_ge_mask_words(values: &[u8], threshold: u8) -> Vec<u64> {
    let mut out = vec![0_u64; values.len().div_ceil(64)];
    for (i, &v) in values.iter().enumerate() {
        if v >= threshold {
            out[i >> 6] |= 1_u64 << (i & 63);
        }
    }
    out
}

fn scalar_gather_bytes<const W: usize>(dict: &[u8], indices: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(indices.len() * W);
    for &idx in indices {
        let start = usize::from(idx) * W;
        out.extend_from_slice(&dict[start..start + W]);
    }
    out
}

#[test]
fn unpack_u8_ge_mask_all_widths_thresholds_and_groups() {
    for bit_width in 0_u8..=8 {
        let max_val = max_value_for_width(bit_width) as u8;
        for &groups in GROUP_COUNTS {
            let count = groups * 8;
            let values: Vec<u8> = pattern_values(count, bit_width)
                .into_iter()
                .map(|v| v as u8)
                .collect();
            let values_u32: Vec<u32> = values.iter().map(|&v| u32::from(v)).collect();
            let packed = pack_lsb_u32(&values_u32, bit_width);
            let mut packed_slack = packed.clone();
            packed_slack.extend_from_slice(&[0xFF; 19]);

            let thresholds: Vec<u8> = if groups == 17 || groups == 8 || groups == 1 {
                (0_u8..=255).collect()
            } else {
                vec![
                    0,
                    1,
                    2,
                    max_val / 2,
                    max_val.saturating_sub(1),
                    max_val,
                    max_val.saturating_add(1),
                    255,
                ]
            };

            let word_count = groups.div_ceil(8);
            for threshold in thresholds {
                let expected = scalar_ge_mask_words(&values, threshold);
                for (label, src) in [("exact", &packed[..]), ("slack", &packed_slack[..])] {
                    let mut out = vec![0xDEAD_BEEF_CAFE_BABE_u64; word_count];
                    unpack_u8_ge_mask(src, bit_width, groups, threshold, &mut out);
                    assert_eq!(
                        out, expected,
                        "ge_mask {label} bw={bit_width} groups={groups} threshold={threshold}"
                    );

                    let mut out_checked = vec![0xDEAD_BEEF_CAFE_BABE_u64; word_count];
                    assert_eq!(
                        unpack_u8_ge_mask_checked(
                            src,
                            bit_width,
                            groups,
                            threshold,
                            max_val,
                            &mut out_checked,
                        ),
                        Ok(()),
                        "ge_mask_checked ok {label} bw={bit_width} groups={groups} threshold={threshold}"
                    );
                    assert_eq!(out_checked, expected);
                }
            }
        }
    }
}

#[test]
fn unpack_u8_ge_mask_checked_rejects_out_of_range_all_widths() {
    for bit_width in 1_u8..=8 {
        let max_possible = max_value_for_width(bit_width) as u8;
        let max_level = max_possible - 1;
        for &groups in &[1_usize, 7, 8, 9, 17, 25] {
            let count = groups * 8;
            let base: Vec<u8> = (0..count)
                .map(|i| ((i * 5) % (usize::from(max_level) + 1)) as u8)
                .collect();
            for bad_pos in [0_usize, count / 2, count - 1] {
                let mut vals = base.clone();
                vals[bad_pos] = max_possible;
                let vals_u32: Vec<u32> = vals.iter().map(|&v| u32::from(v)).collect();
                let packed = pack_lsb_u32(&vals_u32, bit_width);
                let mut out = vec![0_u64; groups.div_ceil(8)];
                assert_eq!(
                    unpack_u8_ge_mask_checked(
                        &packed, bit_width, groups, max_level, max_level, &mut out,
                    ),
                    Err(max_possible),
                    "ge_mask_checked err bw={bit_width} groups={groups} bad_pos={bad_pos}"
                );
            }
        }
    }
}

fn check_small_dict_gather<const W: usize>() {
    let max_dict_len = 64 / W;
    let dict: Vec<u8> = (0_u8..64)
        .map(|b| b.wrapping_mul(37).wrapping_add(11))
        .collect();
    let group_counts = [0_usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 33];

    for bit_width in 0_u8..=8 {
        let max_for_bw = max_value_for_width(bit_width) as usize;
        for dict_len in 1..=max_dict_len {
            let can_be_bounded = bit_width < 8 && (1_usize << bit_width) <= dict_len;
            for &groups in &group_counts {
                if dict_len > 4 && dict_len < max_dict_len && !matches!(groups, 0 | 2 | 9 | 17) {
                    continue;
                }
                let count = groups * 8;
                let indices: Vec<u8> = pattern_values(count, bit_width)
                    .into_iter()
                    .map(|v| ((v as usize) % dict_len) as u8)
                    .collect();
                let indices_u32: Vec<u32> = indices.iter().map(|&v| u32::from(v)).collect();
                let packed = pack_lsb_u32(&indices_u32, bit_width);
                let mut packed_slack = packed.clone();
                packed_slack.extend_from_slice(&[0xFF; 19]);
                let expected = scalar_gather_bytes::<W>(&dict, &indices);

                for bounded in [false, true] {
                    if bounded && !can_be_bounded {
                        continue;
                    }
                    for (label, src) in [("exact", &packed[..]), ("slack", &packed_slack[..])] {
                        let mut dst = vec![0xA5_u8; count * W];
                        let handled = gather_packed_small_dict::<W>(
                            src,
                            bit_width,
                            &dict,
                            dict_len as u32,
                            bounded,
                            &mut dst,
                        );
                        assert_eq!(
                            handled,
                            Ok(true),
                            "small_dict W={W} bw={bit_width} dict_len={dict_len} groups={groups} bounded={bounded} {label}"
                        );
                        assert_eq!(
                            dst, expected,
                            "small_dict data W={W} bw={bit_width} dict_len={dict_len} groups={groups} bounded={bounded} {label}"
                        );
                    }
                }
            }

            if bit_width > 0 && max_for_bw >= dict_len {
                let groups = 19_usize;
                let count = groups * 8;
                let base: Vec<u8> = (0..count).map(|i| (i % dict_len) as u8).collect();
                let offender_lo = dict_len as u8;
                let offender_hi = max_for_bw as u8;
                for bad_pos in [0_usize, 15, 32, 64, count - 1] {
                    let mut vals = base.clone();
                    vals[bad_pos] = offender_lo;
                    if bad_pos + 1 < count {
                        vals[bad_pos + 1] = offender_hi;
                    }
                    let vals_u32: Vec<u32> = vals.iter().map(|&v| u32::from(v)).collect();
                    let packed = pack_lsb_u32(&vals_u32, bit_width);
                    let mut dst = vec![0_u8; count * W];
                    assert_eq!(
                        gather_packed_small_dict::<W>(
                            &packed,
                            bit_width,
                            &dict,
                            dict_len as u32,
                            false,
                            &mut dst,
                        ),
                        Err(u32::from(offender_lo)),
                        "small_dict err W={W} bw={bit_width} dict_len={dict_len} bad_pos={bad_pos}"
                    );
                }
            }
        }
    }
}

#[test]
fn gather_packed_small_dict_all_widths_and_dict_lens() {
    check_small_dict_gather::<1>();
    check_small_dict_gather::<2>();
    check_small_dict_gather::<4>();
    check_small_dict_gather::<8>();

    let dict = [0_u8; 128];
    let src = [0_u8; 32];
    let mut dst = [0_u8; 128];
    assert_eq!(
        gather_packed_small_dict::<4>(&src, 4, &dict, 0, false, &mut dst),
        Ok(false)
    );
    assert_eq!(
        gather_packed_small_dict::<4>(&src, 4, &dict, 17, false, &mut dst),
        Ok(false)
    );
    assert_eq!(
        gather_packed_small_dict::<4>(&src, 9, &dict, 16, false, &mut dst),
        Ok(false)
    );
    let mut dst12 = [0_u8; 96];
    assert_eq!(
        gather_packed_small_dict::<12>(&src, 4, &dict, 2, false, &mut dst12),
        Ok(false)
    );
}
