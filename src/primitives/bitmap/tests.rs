use super::*;

/// Copies `bit_count` bits through one [`BitCursor`], returning the ones copied.
fn copy_bits_and_count_ones(
    src: &[u8],
    src_bit_offset: usize,
    dst: &mut [u8],
    dst_bit_offset: usize,
    bit_count: usize,
) -> u32 {
    if bit_count == 0 {
        return 0;
    }
    let mut cursor = BitCursor::new(dst, dst_bit_offset);
    let ones = cursor.push_bits::<true>(dst, src, src_bit_offset, bit_count);
    cursor.finish(dst);
    ones
}

fn bit_at(bytes: &[u8], bit_index: usize) -> bool {
    (bytes[bit_index >> 3] >> (bit_index & 7)) & 1 != 0
}

/// Asserts that the bits from `end_bit` to the end of its byte are `0`, as every
/// write through a [`BitCursor`] leaves them.
fn assert_cleared_after(bytes: &[u8], end_bit: usize) {
    for i in end_bit..end_bit.div_ceil(8) * 8 {
        assert!(!bit_at(bytes, i), "bit {i} after the write's end {end_bit}");
    }
}

#[test]
fn bytes_ge_mask_matches_elementwise_comparisons() {
    // Test every possible `u8` level (`0..=255`) against every possible `u8`
    // threshold (`0..=255`), including boundary values around 127/128.
    let blocks: [[u8; 64]; 4] =
        std::array::from_fn(|block| std::array::from_fn(|i| u8::try_from(block * 64 + i).unwrap()));
    for threshold in 0_u8..=255 {
        for levels in &blocks {
            let word = bytes_ge_mask_64(levels, threshold);
            for (i, &level) in levels.iter().enumerate() {
                assert_eq!(
                    (word >> i) & 1 == 1,
                    level >= threshold,
                    "64 threshold={threshold} level={level} i={i}"
                );
            }
        }
        let mixed: [u8; 64] = std::array::from_fn(|i| u8::try_from((i * 37 + 125) & 0xFF).unwrap());
        let word = bytes_ge_mask_64(&mixed, threshold);
        for len in [0_usize, 1, 7, 8, 9, 16, 31, 63, 64] {
            let tail = bytes_ge_mask_tail(&mixed[..len], threshold);
            let expected = if len == 64 {
                word
            } else {
                word & ((1_u64 << len) - 1)
            };
            assert_eq!(tail, expected, "tail threshold={threshold} len={len}");
        }
    }
}

#[test]
fn fill_bits_preserves_prefix_and_sets_range() {
    for start in 0_usize..24 {
        // Counts on either side of every byte and 64-bit word boundary.
        for count in [0_u32, 1, 7, 8, 9, 63, 64, 65, 127, 128, 129, 299] {
            // One byte more than the range needs, to check nothing past it changes.
            let end_byte = (start + count as usize).div_ceil(8);
            let len = end_byte + 1;
            for value in [false, true] {
                let mut dst = vec![0xA5_u8; len];
                let before = dst.clone();
                fill_bits(
                    BitsMut {
                        bytes: &mut dst,
                        bit_offset: start,
                    },
                    count,
                    value,
                );
                assert_eq!(
                    dst[end_byte..],
                    before[end_byte..],
                    "bytes after the range (start={start}, count={count}, value={value})"
                );
                for i in 0..start {
                    assert_eq!(
                        bit_at(&dst, i),
                        bit_at(&before, i),
                        "prefix bit {i} (start={start}, count={count}, value={value})"
                    );
                }
                for i in start..start + count as usize {
                    assert_eq!(
                        bit_at(&dst, i),
                        value,
                        "written bit {i} (start={start}, count={count}, value={value})"
                    );
                }
                if count > 0 {
                    assert_cleared_after(&dst, start + count as usize);
                }
            }
        }
    }
}

#[test]
fn copy_bits_and_count_ones_matches_bit_by_bit_for_all_alignments() {
    let src: Vec<u8> = (0_u8..48)
        .map(|i| i.wrapping_mul(73).wrapping_add(19))
        .collect();
    // Every bit phase of both sides, and one offset past a whole byte.
    for src_off in 0_usize..9 {
        for dst_off in 0_usize..9 {
            for count in [
                0, 1, 2, 3, 7, 8, 9, 15, 16, 56, 57, 63, 64, 65, 127, 128, 129, 137, 256,
            ] {
                let src_len = (src_off + count).div_ceil(8);
                let src_slice = &src[..src_len];
                let dst_len = (dst_off + count).div_ceil(8);
                let mut dst = vec![0x5A_u8; dst_len];
                let before = dst.clone();

                let ones = copy_bits_and_count_ones(src_slice, src_off, &mut dst, dst_off, count);
                let expected_ones = count_ones_bits(src_slice, src_off, count);
                assert_eq!(ones, expected_ones);

                let mut manual_ones = 0_u32;
                for i in 0..dst_off {
                    assert_eq!(
                        bit_at(&dst, i),
                        bit_at(&before, i),
                        "prefix bit {i} (src_off={src_off}, dst_off={dst_off}, count={count})"
                    );
                }
                for i in 0..count {
                    let expected = bit_at(src_slice, src_off + i);
                    if expected {
                        manual_ones += 1;
                    }
                    assert_eq!(
                        bit_at(&dst, dst_off + i),
                        expected,
                        "bit {i} (src_off={src_off}, dst_off={dst_off}, count={count})"
                    );
                }
                // Unused high bits in the final partial byte are cleared when count > 0.
                if count > 0 {
                    for i in (dst_off + count)..(dst_len * 8) {
                        assert!(
                            !bit_at(&dst, i),
                            "tail bit {i} (src_off={src_off}, dst_off={dst_off}, count={count})"
                        );
                    }
                }
                assert_eq!(ones, manual_ones);
            }
        }
    }
}

/// Checks `copy_bits` against a bit-by-bit copy: the bits below `dst_off` and past
/// the copy's last byte are kept, the copy's bits are `src`'s, and the bits after
/// them in their last byte are `0`.
fn verify_copy_bits(src: &[u8], src_off: usize, dst_off: usize, count: usize) {
    let dst_len = (dst_off + count).div_ceil(8) + 1;
    let mut dst = vec![0xA5_u8; dst_len];
    let before = dst.clone();
    copy_bits(
        Bits {
            bytes: src,
            bit_offset: src_off,
        },
        BitsMut {
            bytes: &mut dst,
            bit_offset: dst_off,
        },
        count,
    );
    for i in 0..dst_off {
        assert_eq!(bit_at(&dst, i), bit_at(&before, i), "prefix bit {i}");
    }
    for i in 0..count {
        assert_eq!(
            bit_at(&dst, dst_off + i),
            bit_at(src, src_off + i),
            "bit {i} (src_off={src_off}, dst_off={dst_off}, count={count})"
        );
    }
    let end_byte = (dst_off + count).div_ceil(8);
    assert_eq!(dst[end_byte..], before[end_byte..], "bytes after the copy");
    if count > 0 {
        assert_cleared_after(&dst, dst_off + count);
    }
}

#[test]
fn copy_bits_matches_bit_by_bit_for_all_alignments() {
    let src: Vec<u8> = (0_u8..80)
        .map(|i| i.wrapping_mul(97).wrapping_add(13))
        .collect();
    for src_off in 0_usize..17 {
        for dst_off in 0_usize..17 {
            for count in [
                0, 1, 2, 7, 8, 9, 55, 56, 57, 63, 64, 65, 120, 127, 128, 129, 300, 500,
            ] {
                // `src` holds exactly the copied bits, so the tail of the copy reads the
                // last bytes of a borrowed slice with no padding.
                let src_len = (src_off + count).div_ceil(8);
                verify_copy_bits(&src[..src_len], src_off, dst_off, count);
            }
        }
    }
}

/// `select_bit` one bit at a time.
fn select_bit_naive(mask: u64, rank: u32) -> u32 {
    let mut seen = 0_u32;
    for position in 0_u32..64 {
        if (mask >> position) & 1 == 1 {
            if seen == rank {
                return position;
            }
            seen += 1;
        }
    }
    64
}

/// `compress_bits` one bit at a time.
fn compress_bits_naive(bits: u64, mask: u64) -> u64 {
    let mut packed = 0_u64;
    let mut packed_count = 0_u32;
    for position in 0_u32..64 {
        if (mask >> position) & 1 == 1 {
            packed |= ((bits >> position) & 1) << packed_count;
            packed_count += 1;
        }
    }
    packed
}

#[test]
fn compress_bits_packs_the_masked_bits_in_order() {
    let bits = 0xF0F0_1234_5678_9ABC_u64;
    assert_eq!(compress_bits(bits, u64::MAX), bits);
    assert_eq!(compress_bits(bits, 0), 0);
    assert_eq!(compress_bits(0b1010, 0b1110), 0b101);
    assert_eq!(compress_bits(u64::MAX, 1 << 63), 1);
    assert_eq!(compress_bits(1 << 63, 1 << 63), 1);
    // A hole at either end, and one in the middle.
    assert_eq!(compress_bits(bits, u64::MAX - 1), bits >> 1);
    assert_eq!(compress_bits(bits, u64::MAX >> 1), bits & (u64::MAX >> 1));
    let holed = !(1_u64 << 20);
    assert_eq!(compress_bits(bits, holed), compress_bits_naive(bits, holed));
    // Every other bit: 32 runs, the most a word has.
    let alternate = 0x5555_5555_5555_5555;
    assert_eq!(
        compress_bits(bits, alternate),
        compress_bits_naive(bits, alternate)
    );
}

proptest::proptest! {
    #[test]
    fn select_bit_matches_a_bit_by_bit_search(
        random in proptest::prelude::any::<u64>(),
        sparse_mask in proptest::prelude::any::<[u64; 3]>(),
        rank in 0_u32..70,
    ) {
        let sparse = sparse_mask[0] & sparse_mask[1] & sparse_mask[2];
        for mask in [random, sparse, !sparse] {
            proptest::prop_assert_eq!(select_bit(mask, rank), select_bit_naive(mask, rank));
        }
    }

    #[test]
    fn compress_bits_matches_a_bit_by_bit_pack(
        bits in proptest::prelude::any::<u64>(),
        random in proptest::prelude::any::<u64>(),
        sparse_mask in proptest::prelude::any::<[u64; 3]>(),
    ) {
        let sparse = sparse_mask[0] & sparse_mask[1] & sparse_mask[2];
        // Random, few set bits, and nearly all ones with a few holes.
        for mask in [random, sparse, !sparse] {
            proptest::prop_assert_eq!(
                compress_bits(bits, mask),
                compress_bits_naive(bits, mask)
            );
        }
    }

    #[test]
    fn copy_bits_matches_bit_by_bit_on_random_bits(
        src in proptest::collection::vec(proptest::prelude::any::<u8>(), 1..200),
        src_off in 0_usize..64,
        dst_off in 0_usize..64,
        count_seed in 0_usize..1600,
    ) {
        let src_bits = src.len() * 8;
        let src_off = src_off.min(src_bits);
        let count = count_seed % (src_bits - src_off + 1);
        verify_copy_bits(&src, src_off, dst_off, count);
    }

    #[test]
    fn select_nth_one_matches_bit_by_bit_search(
        bytes in proptest::collection::vec(proptest::prelude::any::<u8>(), 1..32),
        bit_offset in 0_usize..16,
        bit_count_seed in 0_usize..256,
        rank_seed in 0_usize..260,
    ) {
        let total_bits = bytes.len() * 8;
        let bit_offset = bit_offset.min(total_bits);
        let bit_count = bit_count_seed % (total_bits - bit_offset + 1);
        let rank = rank_seed % (bit_count + 3);
        let expected = (0..bit_count)
            .filter(|&i| bit_at(&bytes, bit_offset + i))
            .nth(rank)
            .unwrap_or(bit_count);
        proptest::prop_assert_eq!(
            select_nth_one(&bytes, bit_offset, bit_count, rank),
            expected
        );
    }
}

#[test]
fn select_nth_one_handles_edges_and_multi_window_spans() {
    // Empty range always returns 0.
    assert_eq!(select_nth_one(&[], 0, 0, 0), 0);
    assert_eq!(select_nth_one(&[0xFF], 3, 0, 0), 0);

    // Multi-window (>56-bit) span with all-zero middle window, unaligned offsets,
    // exact ranks, and out-of-range ranks.
    let mut bytes = vec![0_u8; 32];
    // Set bits at positions 3, 55, 56, 120, 199.
    let set_positions = [3_usize, 55, 56, 120, 199];
    for &pos in &set_positions {
        bytes[pos >> 3] |= 1 << (pos & 7);
    }
    for bit_offset in [0_usize, 1, 3, 4, 7, 8, 13] {
        let bit_count = 220 - bit_offset;
        let expected: Vec<usize> = set_positions
            .iter()
            .copied()
            .filter(|&p| p >= bit_offset && p < bit_offset + bit_count)
            .map(|p| p - bit_offset)
            .collect();
        for (rank, &want) in expected.iter().enumerate() {
            assert_eq!(
                select_nth_one(&bytes, bit_offset, bit_count, rank),
                want,
                "offset={bit_offset} rank={rank}"
            );
        }
        for oob_rank in [expected.len(), expected.len() + 1, bit_count, usize::MAX] {
            assert_eq!(
                select_nth_one(&bytes, bit_offset, bit_count, oob_rank),
                bit_count,
                "offset={bit_offset} oob_rank={oob_rank}"
            );
        }
    }
}

#[test]
fn bit_writer_interleaves_repeated_and_bit_slices_across_word_boundaries() {
    let src: Vec<u8> = (0_u8..40)
        .map(|i| i.wrapping_mul(131).wrapping_add(7))
        .collect();
    // Mix short repeated runs, multi-word repeated runs, small bit slices, and
    // multi-word bit slices across all initial destination bit offsets.
    let ops: &[(bool, usize, usize)] = &[
        (true, 1, 3),    // repeated true, 3 bits
        (false, 5, 67),  // push_bits(src, 5, 67)
        (true, 0, 129),  // repeated false, 129 bits
        (false, 0, 136), // push_bits(src, 0, 136) — 17 bytes
        (true, 1, 64),   // repeated true, 64 bits
        (false, 7, 1),   // push_bits(src, 7, 1)
        (true, 0, 7),    // repeated false, 7 bits
        (false, 3, 57),  // push_bits(src, 3, 57)
    ];
    let total_bits: usize = ops.iter().map(|&(_, _, c)| c).sum();

    for dst_off in 0_usize..16 {
        let dst_len = (dst_off + total_bits).div_ceil(8);
        let mut dst = vec![0xA5_u8; dst_len];
        let before = dst.clone();

        let mut expected = Vec::with_capacity(total_bits);
        let mut cursor = BitCursor::new(&dst, dst_off);
        let mut ones = 0_u32;
        for &(is_rep, a, count) in ops {
            if is_rep {
                let value = a != 0;
                let count_u32 = u32::try_from(count).unwrap();
                cursor.push_repeated(&mut dst, value, count_u32);
                if value {
                    ones += count_u32;
                }
                expected.extend(std::iter::repeat_n(value, count));
            } else {
                ones += cursor.push_bits::<true>(&mut dst, &src, a, count);
                for i in 0..count {
                    expected.push(bit_at(&src, a + i));
                }
            }
        }
        cursor.finish(&mut dst);

        let expected_ones: u32 = expected.iter().map(|&b| u32::from(b)).sum();
        assert_eq!(ones, expected_ones);
        for i in 0..dst_off {
            assert_eq!(bit_at(&dst, i), bit_at(&before, i));
        }
        for (i, &want) in expected.iter().enumerate() {
            assert_eq!(bit_at(&dst, dst_off + i), want, "dst_off={dst_off} i={i}");
        }
        for i in (dst_off + total_bits)..(dst_len * 8) {
            assert!(!bit_at(&dst, i), "dst_off={dst_off} tail i={i}");
        }
    }
}

#[test]
fn bit_cursor_byte_aligned_multi_run_paths() {
    let src: Vec<u8> = (0_u8..128)
        .map(|i| i.wrapping_mul(97).wrapping_add(13))
        .collect();
    // Exercise `acc_bits` = 0, 8, 16, ..., 56 before byte-aligned 63-byte runs
    // (matching Parquet RLE bit-packed runs), both counted and uncounted.
    for prefix_bytes in 0_usize..8 {
        let prefix_bits = prefix_bytes * 8;
        let run_bits = 63 * 8;
        let total_bits = prefix_bits + run_bits * 3;
        let mut expected = vec![0xFF_u8; prefix_bytes];
        expected.extend_from_slice(&src[0..63]);
        expected.extend_from_slice(&src[1..64]);
        expected.extend_from_slice(&src[64..127]);
        let expected_ones: u32 = expected.iter().map(|b| b.count_ones()).sum();

        let mut dst_uncounted = vec![0xA5_u8; total_bits / 8];
        let mut cursor = BitCursor::new(&dst_uncounted, 0);
        if prefix_bits > 0 {
            cursor.push_repeated(
                &mut dst_uncounted,
                true,
                u32::try_from(prefix_bits).unwrap(),
            );
        }
        assert_eq!(
            cursor.push_bits::<false>(&mut dst_uncounted, &src, 0, run_bits),
            0
        );
        assert_eq!(
            cursor.push_bits::<false>(&mut dst_uncounted, &src, 8, run_bits),
            0
        );
        assert_eq!(
            cursor.push_bits::<false>(&mut dst_uncounted, &src, 64 * 8, run_bits),
            0
        );
        cursor.finish(&mut dst_uncounted);
        assert_eq!(dst_uncounted, expected, "uncounted prefix={prefix_bytes}");

        let mut dst_counted = vec![0xA5_u8; total_bits / 8];
        let mut counted_cursor = BitCursor::new(&dst_counted, 0);
        let mut ones = 0_u32;
        if prefix_bits > 0 {
            let bits_u32 = u32::try_from(prefix_bits).unwrap();
            counted_cursor.push_repeated(&mut dst_counted, true, bits_u32);
            ones += bits_u32;
        }
        ones += counted_cursor.push_bits::<true>(&mut dst_counted, &src, 0, run_bits);
        ones += counted_cursor.push_bits::<true>(&mut dst_counted, &src, 8, run_bits);
        ones += counted_cursor.push_bits::<true>(&mut dst_counted, &src, 64 * 8, run_bits);
        counted_cursor.finish(&mut dst_counted);
        assert_eq!(dst_counted, expected, "counted prefix={prefix_bytes}");
        assert_eq!(ones, expected_ones, "ones prefix={prefix_bytes}");
    }
}

/// Bit-by-bit oracle for [`selection_stats`].
fn selection_stats_naive(bitmap: &[u8], bit_offset: u32, bit_count: u32) -> SelectionStats {
    let mut selected_count = 0_u32;
    let mut run_count = 0_u32;
    let mut prev = false;
    for i in 0..bit_count as usize {
        let cur = bit_at(bitmap, bit_offset as usize + i);
        if cur {
            selected_count += 1;
            if !prev {
                run_count += 1;
            }
        }
        prev = cur;
    }
    SelectionStats {
        selected_count,
        run_count,
    }
}

/// Bit-by-bit oracle for [`next_bit_run`].
fn next_bit_run_naive(bitmap: &[u8], bit_offset: u32, bit_count: u32) -> (bool, u32) {
    if bit_count == 0 {
        return (false, 0);
    }
    let first = bit_at(bitmap, bit_offset as usize);
    let mut len = 1_u32;
    while len < bit_count && bit_at(bitmap, bit_offset as usize + len as usize) == first {
        len += 1;
    }
    (first, len)
}

#[test]
fn selection_stats_and_next_bit_run_handle_edges_patterns_and_word_boundaries() {
    assert_eq!(selection_stats(&[], 0, 0), SelectionStats::default());
    assert_eq!(selection_stats(&[0xFF], 3, 0), SelectionStats::default());
    assert_eq!(next_bit_run(&[], 0, 0), (false, 0));
    assert_eq!(next_bit_run(&[0xFF], 3, 0), (false, 0));
    assert!(!any_bit_set(&[], 0, 0));
    assert!(!any_bit_set(&[0xFF], 3, 0));

    let patterns: [Vec<u8>; 6] = [
        vec![0x00; 32],
        vec![0xFF; 32],
        vec![0x55; 32],
        vec![0xAA; 32],
        // Single bit set at 63 and 64 (straddling a 64-bit word boundary).
        {
            let mut v = vec![0x00; 32];
            v[7] = 0x80;
            v[8] = 0x01;
            v
        },
        (0_u8..32)
            .map(|i| i.wrapping_mul(53).wrapping_add(11))
            .collect(),
    ];

    for bitmap in &patterns {
        for offset in 0_u32..16 {
            for count in [0_u32, 1, 2, 7, 8, 9, 63, 64, 65, 127, 128, 129, 200] {
                let exact_len = (offset as usize + count as usize).div_ceil(8);
                let slice = &bitmap[..exact_len];
                let expected_stats = selection_stats_naive(slice, offset, count);
                assert_eq!(
                    selection_stats(slice, offset, count),
                    expected_stats,
                    "stats offset={offset} count={count}"
                );
                assert_eq!(
                    any_bit_set(slice, offset, count),
                    expected_stats.selected_count > 0,
                    "any_bit_set offset={offset} count={count}"
                );
                assert_eq!(
                    next_bit_run(slice, offset, count),
                    next_bit_run_naive(slice, offset, count),
                    "next_bit_run offset={offset} count={count}"
                );
            }
        }
    }
}

fn verify_compact_bits(
    src: &[u8],
    src_offset: u32,
    mask: &[u8],
    mask_offset: u32,
    bit_count: u32,
    dst_offset: u32,
) {
    let mut expected = Vec::new();
    for i in 0..bit_count as usize {
        if bit_at(mask, mask_offset as usize + i) {
            expected.push(bit_at(src, src_offset as usize + i));
        }
    }
    let expected_written = u32::try_from(expected.len()).unwrap();
    let expected_ones = u32::try_from(expected.iter().filter(|&&b| b).count()).unwrap();
    let end_bit = dst_offset as usize + expected.len();
    let end_byte = end_bit.div_ceil(8);
    let mut dst = vec![0xA5_u8; end_byte + 1];
    let before = dst.clone();

    let (written, ones) = compact_bits(
        Bits {
            bytes: src,
            bit_offset: src_offset as usize,
        },
        Bits {
            bytes: mask,
            bit_offset: mask_offset as usize,
        },
        BitsMut {
            bytes: &mut dst,
            bit_offset: dst_offset as usize,
        },
        bit_count,
    );
    assert_eq!(written, expected_written);
    assert_eq!(ones, expected_ones);

    if written == 0 {
        assert_eq!(dst, before);
        return;
    }
    for i in 0..dst_offset as usize {
        assert_eq!(bit_at(&dst, i), bit_at(&before, i), "prefix bit {i}");
    }
    for (i, &want) in expected.iter().enumerate() {
        assert_eq!(
            bit_at(&dst, dst_offset as usize + i),
            want,
            "compacted bit {i} (src_off={src_offset}, mask_off={mask_offset}, dst_off={dst_offset}, count={bit_count})"
        );
    }
    assert_cleared_after(&dst, end_bit);
    assert_eq!(dst[end_byte..], before[end_byte..], "bytes after compact");
}

#[test]
fn compact_bits_matches_oracle_for_edges_and_alignments() {
    // Empty and all-zero mask with empty dst slice.
    assert_eq!(
        compact_bits(
            Bits {
                bytes: &[],
                bit_offset: 0,
            },
            Bits {
                bytes: &[],
                bit_offset: 0,
            },
            BitsMut {
                bytes: &mut [],
                bit_offset: 0,
            },
            0,
        ),
        (0, 0)
    );
    assert_eq!(
        compact_bits(
            Bits {
                bytes: &[0xFF; 16],
                bit_offset: 0,
            },
            Bits {
                bytes: &[0x00; 16],
                bit_offset: 0,
            },
            BitsMut {
                bytes: &mut [],
                bit_offset: 0,
            },
            128,
        ),
        (0, 0)
    );

    let src: Vec<u8> = (0_u8..32)
        .map(|i| i.wrapping_mul(73).wrapping_add(19))
        .collect();
    let masks: [Vec<u8>; 4] = [
        vec![0x00; 32],
        vec![0xFF; 32],
        vec![0x55; 32],
        (0_u8..32)
            .map(|i| i.wrapping_mul(41).wrapping_add(7))
            .collect(),
    ];

    for mask in &masks {
        for src_off in [0_u32, 1, 7, 8, 13] {
            for mask_off in [0_u32, 1, 7, 8, 11] {
                for dst_off in [0_u32, 3, 8, 15] {
                    for count in [0_u32, 1, 7, 8, 9, 56, 63, 64, 65, 127, 128, 129] {
                        let src_len = (src_off as usize + count as usize).div_ceil(8);
                        let mask_len = (mask_off as usize + count as usize).div_ceil(8);
                        verify_compact_bits(
                            &src[..src_len],
                            src_off,
                            &mask[..mask_len],
                            mask_off,
                            count,
                            dst_off,
                        );
                    }
                }
            }
        }
    }
}

fn verify_and_bits_in_place(
    initial_dst: &[u8],
    dst_offset: u32,
    rhs: &[u8],
    rhs_offset: u32,
    bit_count: u32,
) {
    let mut dst = initial_dst.to_vec();
    and_bits_in_place(
        BitsMut {
            bytes: &mut dst,
            bit_offset: dst_offset as usize,
        },
        Bits {
            bytes: rhs,
            bit_offset: rhs_offset as usize,
        },
        bit_count,
    );

    let total_bits = dst.len() * 8;
    let start = dst_offset as usize;
    let end = start + bit_count as usize;
    for i in 0..total_bits {
        let expected = if (start..end).contains(&i) {
            bit_at(initial_dst, i) && bit_at(rhs, rhs_offset as usize + (i - start))
        } else {
            bit_at(initial_dst, i)
        };
        assert_eq!(
            bit_at(&dst, i),
            expected,
            "bit {i} (dst_off={dst_offset}, rhs_off={rhs_offset}, count={bit_count})"
        );
    }
}

#[test]
fn and_bits_in_place_preserves_surrounding_bits_across_alignments() {
    let initial: Vec<u8> = (0_u8..32)
        .map(|i| i.wrapping_mul(67).wrapping_add(0xA5))
        .collect();
    let rhs: Vec<u8> = (0_u8..32)
        .map(|i| i.wrapping_mul(31).wrapping_add(0x3C))
        .collect();

    for dst_off in 0_u32..16 {
        for rhs_off in [0_u32, 1, 3, 7, 8, 13] {
            for count in [0_u32, 1, 2, 7, 8, 9, 63, 64, 65, 127, 128, 129, 175] {
                let rhs_len = (rhs_off as usize + count as usize).div_ceil(8);
                verify_and_bits_in_place(&initial, dst_off, &rhs[..rhs_len], rhs_off, count);
            }
        }
    }
}

fn verify_or_bits_in_place(
    initial_dst: &[u8],
    dst_offset: u32,
    rhs: &[u8],
    rhs_offset: u32,
    bit_count: u32,
) {
    let mut dst = initial_dst.to_vec();
    or_bits_in_place(
        BitsMut {
            bytes: &mut dst,
            bit_offset: dst_offset as usize,
        },
        Bits {
            bytes: rhs,
            bit_offset: rhs_offset as usize,
        },
        bit_count,
    );

    let total_bits = dst.len() * 8;
    let start = dst_offset as usize;
    let end = start + bit_count as usize;
    for i in 0..total_bits {
        let expected = if (start..end).contains(&i) {
            bit_at(initial_dst, i) || bit_at(rhs, rhs_offset as usize + (i - start))
        } else {
            bit_at(initial_dst, i)
        };
        assert_eq!(
            bit_at(&dst, i),
            expected,
            "or bit {i} (dst_off={dst_offset}, rhs_off={rhs_offset}, count={bit_count})"
        );
    }
}

#[test]
fn or_bits_in_place_preserves_surrounding_bits_across_alignments() {
    let initial: Vec<u8> = (0_u8..32)
        .map(|i| i.wrapping_mul(67).wrapping_add(0xA5))
        .collect();
    let rhs: Vec<u8> = (0_u8..32)
        .map(|i| i.wrapping_mul(31).wrapping_add(0x3C))
        .collect();

    for dst_off in 0_u32..16 {
        for rhs_off in [0_u32, 1, 3, 7, 8, 13] {
            for count in [0_u32, 1, 2, 7, 8, 9, 63, 64, 65, 127, 128, 129, 175] {
                let rhs_len = (rhs_off as usize + count as usize).div_ceil(8);
                verify_or_bits_in_place(&initial, dst_off, &rhs[..rhs_len], rhs_off, count);
            }
        }
    }
}

fn verify_not_bits_in_place(initial_dst: &[u8], dst_offset: u32, bit_count: u32) {
    let mut dst = initial_dst.to_vec();
    not_bits_in_place(
        BitsMut {
            bytes: &mut dst,
            bit_offset: dst_offset as usize,
        },
        bit_count,
    );

    let total_bits = dst.len() * 8;
    let start = dst_offset as usize;
    let end = start + bit_count as usize;
    for i in 0..total_bits {
        let expected = if (start..end).contains(&i) {
            !bit_at(initial_dst, i)
        } else {
            bit_at(initial_dst, i)
        };
        assert_eq!(
            bit_at(&dst, i),
            expected,
            "not bit {i} (dst_off={dst_offset}, count={bit_count})"
        );
    }
}

#[test]
fn not_bits_in_place_preserves_surrounding_bits_across_alignments() {
    let initial: Vec<u8> = (0_u8..32)
        .map(|i| i.wrapping_mul(83).wrapping_add(0x5A))
        .collect();

    for dst_off in 0_u32..16 {
        for count in [0_u32, 1, 2, 7, 8, 9, 63, 64, 65, 127, 128, 129, 175] {
            verify_not_bits_in_place(&initial, dst_off, count);
        }
    }
}

fn verify_clear_first_n_ones(initial_dst: &[u8], dst_offset: u32, bit_count: u32, skip: u32) {
    let mut dst = initial_dst.to_vec();
    clear_first_n_ones(
        BitsMut {
            bytes: &mut dst,
            bit_offset: dst_offset as usize,
        },
        bit_count,
        skip,
    );

    let total_bits = dst.len() * 8;
    let start = dst_offset as usize;
    let end = start + bit_count as usize;
    let mut cleared = 0_u32;
    for i in 0..total_bits {
        let orig = bit_at(initial_dst, i);
        let expected = if (start..end).contains(&i) && orig && cleared < skip {
            cleared += 1;
            false
        } else {
            orig
        };
        assert_eq!(
            bit_at(&dst, i),
            expected,
            "clear_first_n_ones bit {i} (dst_off={dst_offset}, count={bit_count}, skip={skip})"
        );
    }
}

fn verify_keep_first_n_ones(initial_dst: &[u8], dst_offset: u32, bit_count: u32, limit: u32) {
    let mut dst = initial_dst.to_vec();
    keep_first_n_ones(
        BitsMut {
            bytes: &mut dst,
            bit_offset: dst_offset as usize,
        },
        bit_count,
        limit,
    );

    let total_bits = dst.len() * 8;
    let start = dst_offset as usize;
    let end = start + bit_count as usize;
    let mut kept = 0_u32;
    for i in 0..total_bits {
        let orig = bit_at(initial_dst, i);
        let expected = if (start..end).contains(&i) {
            if orig && kept < limit {
                kept += 1;
                true
            } else {
                false
            }
        } else {
            orig
        };
        assert_eq!(
            bit_at(&dst, i),
            expected,
            "keep_first_n_ones bit {i} (dst_off={dst_offset}, count={bit_count}, limit={limit})"
        );
    }
}

#[test]
fn clear_and_keep_first_n_ones_preserve_surrounding_bits_across_alignments() {
    let patterns: [Vec<u8>; 4] = [
        vec![0x00; 32],
        vec![0xFF; 32],
        vec![0x55; 32],
        (0_u8..32)
            .map(|i| i.wrapping_mul(59).wrapping_add(0x2D))
            .collect(),
    ];

    for pattern in &patterns {
        for dst_off in [0_u32, 1, 3, 7, 8, 13] {
            for count in [0_u32, 1, 3, 7, 8, 9, 63, 64, 65, 127, 128, 129, 175] {
                for n in [0_u32, 1, 2, 7, 8, 32, 63, 64, 65, count, count + 5] {
                    verify_clear_first_n_ones(pattern, dst_off, count, n);
                    verify_keep_first_n_ones(pattern, dst_off, count, n);
                }
            }
        }
    }
}

proptest::proptest! {
    #[test]
    fn selection_stats_and_next_bit_run_match_oracles(
        bytes in proptest::collection::vec(proptest::prelude::any::<u8>(), 1..40),
        offset_seed in 0_u32..32,
        count_seed in 0_u32..320,
    ) {
        let total_bits = u32::try_from(bytes.len() * 8).unwrap();
        let offset = offset_seed.min(total_bits);
        let count = count_seed % (total_bits - offset + 1);
        let expected_stats = selection_stats_naive(&bytes, offset, count);
        proptest::prop_assert_eq!(
            selection_stats(&bytes, offset, count),
            expected_stats
        );
        proptest::prop_assert_eq!(
            any_bit_set(&bytes, offset, count),
            expected_stats.selected_count > 0
        );
        proptest::prop_assert_eq!(
            next_bit_run(&bytes, offset, count),
            next_bit_run_naive(&bytes, offset, count)
        );
    }

    #[test]
    fn compact_bits_matches_oracle_on_random_inputs(
        src in proptest::collection::vec(proptest::prelude::any::<u8>(), 1..40),
        mask in proptest::collection::vec(proptest::prelude::any::<u8>(), 1..40),
        src_off_seed in 0_u32..24,
        mask_off_seed in 0_u32..24,
        dst_off in 0_u32..24,
        count_seed in 0_u32..320,
    ) {
        let src_bits = u32::try_from(src.len() * 8).unwrap();
        let mask_bits = u32::try_from(mask.len() * 8).unwrap();
        let src_off = src_off_seed.min(src_bits);
        let mask_off = mask_off_seed.min(mask_bits);
        let max_count = (src_bits - src_off).min(mask_bits - mask_off);
        let count = count_seed % (max_count + 1);
        verify_compact_bits(&src, src_off, &mask, mask_off, count, dst_off);
    }

    #[test]
    fn and_bits_in_place_matches_oracle_on_random_inputs(
        dst in proptest::collection::vec(proptest::prelude::any::<u8>(), 1..40),
        rhs in proptest::collection::vec(proptest::prelude::any::<u8>(), 1..40),
        dst_off_seed in 0_u32..24,
        rhs_off_seed in 0_u32..24,
        count_seed in 0_u32..320,
    ) {
        let dst_bits = u32::try_from(dst.len() * 8).unwrap();
        let rhs_bits = u32::try_from(rhs.len() * 8).unwrap();
        let dst_off = dst_off_seed.min(dst_bits);
        let rhs_off = rhs_off_seed.min(rhs_bits);
        let max_count = (dst_bits - dst_off).min(rhs_bits - rhs_off);
        let count = count_seed % (max_count + 1);
        verify_and_bits_in_place(&dst, dst_off, &rhs, rhs_off, count);
    }

    #[test]
    fn or_bits_in_place_matches_oracle_on_random_inputs(
        dst in proptest::collection::vec(proptest::prelude::any::<u8>(), 1..40),
        rhs in proptest::collection::vec(proptest::prelude::any::<u8>(), 1..40),
        dst_off_seed in 0_u32..24,
        rhs_off_seed in 0_u32..24,
        count_seed in 0_u32..320,
    ) {
        let dst_bits = u32::try_from(dst.len() * 8).unwrap();
        let rhs_bits = u32::try_from(rhs.len() * 8).unwrap();
        let dst_off = dst_off_seed.min(dst_bits);
        let rhs_off = rhs_off_seed.min(rhs_bits);
        let max_count = (dst_bits - dst_off).min(rhs_bits - rhs_off);
        let count = count_seed % (max_count + 1);
        verify_or_bits_in_place(&dst, dst_off, &rhs, rhs_off, count);
    }

    #[test]
    fn not_clear_keep_bits_match_oracles_on_random_inputs(
        dst in proptest::collection::vec(proptest::prelude::any::<u8>(), 1..40),
        dst_off_seed in 0_u32..24,
        count_seed in 0_u32..320,
        n_seed in 0_u32..325,
    ) {
        let dst_bits = u32::try_from(dst.len() * 8).unwrap();
        let dst_off = dst_off_seed.min(dst_bits);
        let count = count_seed % (dst_bits - dst_off + 1);
        let n = n_seed % (count + 3);
        verify_not_bits_in_place(&dst, dst_off, count);
        verify_clear_first_n_ones(&dst, dst_off, count, n);
        verify_keep_first_n_ones(&dst, dst_off, count, n);
    }
}
