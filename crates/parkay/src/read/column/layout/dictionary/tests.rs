//! Unit tests for dictionary storage, gather kernels, and dictionary step decoding.

use super::buffer::{DICT_VALUE_PAD, LoadedDictionary, SHORT_DICT_SLOT_SIZE};
use super::gather::{
    ByteArrayGatherResult, fill_codes, fill_fixed_width, fill_repeated_byte_array,
    gather_byte_arrays, gather_byte_arrays_short_slots, gather_fixed_width,
    power_of_two_entry_count, spread_codes, spread_gather_fixed_width, write_codes,
};
use super::*;
use crate::primitives::BitMaskSlice;
use crate::read::column::layout::blocks::DENSE_BLOCK_SIZE;
use crate::read::column::options::BinaryLayout;

/// A power-of-two dictionary of `entry_count` distinct `width`-byte entries.
fn dictionary(entry_count: usize, width: usize) -> Vec<u8> {
    (0..entry_count * width)
        .map(|i| u8::try_from(i.wrapping_mul(13).wrapping_add(i / width) & 0xFF).unwrap())
        .collect()
}

fn entry(dict: &[u8], width: usize, index: u32) -> &[u8] {
    &dict[index as usize * width..(index as usize + 1) * width]
}

fn verify_fixed_width_kernels(width: usize, indices: &[u32], validity: &[u8], bit_offset: usize) {
    let dict = dictionary(8, width);
    let mask = power_of_two_entry_count(&dict, width) - 1;
    let gathered_expected: Vec<u8> = indices
        .iter()
        .flat_map(|&index| entry(&dict, width, index).to_vec())
        .collect();
    let mut gathered = vec![0_u8; indices.len() * width];
    gather_fixed_width(&dict, width, mask, indices, &mut gathered);
    assert_eq!(gathered, gathered_expected, "gather, width {width}");

    for rows in [0, 1, 2, 3, 9, 100] {
        let mut filled = vec![0_u8; rows * width];
        fill_fixed_width(&dict, width, mask, 5, &mut filled);
        assert_eq!(
            filled,
            entry(&dict, width, 5).repeat(rows),
            "fill, width {width}"
        );
    }

    let row_count = validity.len() * 8 - bit_offset;
    let valid_count = count_ones_bits(validity, bit_offset, row_count) as usize;
    let valid_indices: Vec<u32> = indices.iter().copied().cycle().take(valid_count).collect();
    let mut expected = vec![0xEE_u8; row_count * width];
    let mut dense = valid_indices.iter();
    for (row, out) in expected.chunks_exact_mut(width).enumerate() {
        let bit = bit_offset + row;
        if (validity[bit >> 3] >> (bit & 7)) & 1 != 0 {
            out.copy_from_slice(entry(&dict, width, *dense.next().unwrap()));
        }
    }
    let mut spread = vec![0xEE_u8; row_count * width];
    let gather = FixedGatherWidth::new(&dict, width);
    spread_gather_fixed_width(
        &gather,
        &valid_indices,
        validity,
        bit_offset,
        &mut spread,
        row_count,
    );
    // Null rows' bytes are unspecified, so only valid rows are compared.
    for (row, (got, want)) in spread
        .chunks_exact(width)
        .zip(expected.chunks_exact(width))
        .enumerate()
    {
        let bit = bit_offset + row;
        if (validity[bit >> 3] >> (bit & 7)) & 1 != 0 {
            assert_eq!(got, want, "spread gather, width {width}, row {row}");
        }
    }
}

#[test]
fn fixed_width_kernels_match_a_gather_one_entry_at_a_time() {
    let indices = [0_u32, 7, 3, 3, 1, 6, 2, 5, 4, 0, 7];
    let all_masks: Vec<u8> = (0_u8..=255).collect();
    for width in [1, 2, 3, 12, 16, 20, 33] {
        for bit_offset in [0, 3, 7] {
            verify_fixed_width_kernels(width, &indices, &all_masks, bit_offset);
            verify_fixed_width_kernels(width, &indices, &[0xFF; 9], bit_offset);
            verify_fixed_width_kernels(width, &indices, &[0; 9], bit_offset);
        }
    }
}

proptest::proptest! {
    #[test]
    fn fixed_width_kernels_match_on_random_input(
        indices in proptest::collection::vec(0_u32..8, 1..100),
        validity in proptest::collection::vec(proptest::prelude::any::<u8>(), 1..40),
        width in 1_usize..40,
        bit_offset in 0_usize..8,
    ) {
        verify_fixed_width_kernels(width, &indices, &validity, bit_offset);
    }
}

#[test]
fn write_and_fill_narrow_codes() {
    let indices = [0_u32, 1, 255, 42];
    let mut u8_out = [0_u8; 4];
    write_codes::<1>(&indices, &mut u8_out);
    assert_eq!(u8_out, [0, 1, 255, 42]);
    fill_codes::<1>(200, &mut u8_out);
    assert_eq!(u8_out, [200; 4]);

    let indices16 = [0_u32, 300, 65535];
    let mut u16_out = [0_u8; 6];
    write_codes::<2>(&indices16, &mut u16_out);
    assert_eq!(u16_out, [0, 0, 0x2C, 0x01, 0xFF, 0xFF]);
    fill_codes::<2>(300, &mut u16_out);
    assert_eq!(u16_out, [0x2C, 0x01, 0x2C, 0x01, 0x2C, 0x01]);

    // Two codes spread over rows 1 and 3 of four.
    let mut spread_out = [0xAA_u8; 8];
    spread_codes::<2>(&[300, 7], &[0b1010], 0, &mut spread_out, 4);
    assert_eq!(spread_out[2..4], [0x2C, 0x01]);
    assert_eq!(spread_out[6..8], [7, 0]);

    let mut u32_out = [0_u8; 8];
    write_codes::<4>(&[100_000, 7], &mut u32_out);
    assert_eq!(
        u32::from_le_bytes(u32_out[0..4].try_into().unwrap()),
        100_000
    );
    assert_eq!(u32::from_le_bytes(u32_out[4..8].try_into().unwrap()), 7);
}

#[test]
fn byte_array_dict_gather_and_output_full() {
    let mut values = Vec::new();
    let mut entries = Vec::new();
    for s in ["", "alpha", "hello world!", "café"] {
        let start = u32::try_from(values.len()).unwrap();
        entries.push([start, u32::try_from(s.len()).unwrap()]);
        values.extend_from_slice(s.as_bytes());
    }
    values.resize(values.len() + DICT_VALUE_PAD, 0);

    let indices = [1_u32, 0, 3, 2];
    let mut dst_values = vec![0_u8; 64];
    let mut dst_offsets = vec![0_u8; indices.len() * 4];
    let res = gather_byte_arrays(
        &values,
        &entries,
        &indices,
        ByteArrayOutput {
            values: &mut dst_values,
            offsets: &mut dst_offsets,
            base_offset: 0,
        },
    );
    assert_eq!(res.next_value_size, None);
    assert_eq!(res.count, 4);
    assert_eq!(
        &dst_values[..res.dst_written as usize],
        "alphacaféhello world!".as_bytes()
    );

    // OutputFull midway through gather.
    let mut small_values = vec![0_u8; 10];
    let mut small_offsets = vec![0_u8; indices.len() * 4];
    let partial = gather_byte_arrays(
        &values,
        &entries,
        &indices,
        ByteArrayOutput {
            values: &mut small_values,
            offsets: &mut small_offsets,
            base_offset: 0,
        },
    );
    // "alpha" (5) + "" (0) + "café" (5) = 10 bytes fit; "hello world!" (12) overflows.
    assert_eq!(partial.count, 3);
    assert_eq!(partial.dst_written, 10);
    assert_eq!(partial.next_value_size, Some(12));

    // Repeated gather hitting OutputFull.
    let mut rep_values = vec![0_u8; 12];
    let mut rep_offsets = vec![0_u8; 4 * 4];
    let rep = fill_repeated_byte_array(
        b"alpha",
        ByteArrayOutput {
            values: &mut rep_values,
            offsets: &mut rep_offsets,
            base_offset: 0,
        },
    );
    assert_eq!(rep.count, 2);
    assert_eq!(rep.dst_written, 10);
    assert_eq!(rep.next_value_size, Some(5));
    assert_eq!(&rep_values[..10], b"alphaalpha");
}

#[test]
fn short_slot_gather_matches_general_including_output_full() {
    let mut slots = vec![[0_u8; SHORT_DICT_SLOT_SIZE]; 4];
    let mut lens = vec![0_u8; 4];
    for (i, s) in ["", "alpha", "hello world!", "café"].iter().enumerate() {
        let bytes = s.as_bytes();
        slots[i][..bytes.len()].copy_from_slice(bytes);
        lens[i] = u8::try_from(bytes.len()).unwrap();
    }
    let indices = [1_u32, 0, 3, 2];
    let mut dst_values = vec![0_u8; 64];
    let mut dst_offsets = vec![0_u8; indices.len() * 4];
    let res = gather_byte_arrays_short_slots(
        &slots,
        &lens,
        &indices,
        ByteArrayOutput {
            values: &mut dst_values,
            offsets: &mut dst_offsets,
            base_offset: 0,
        },
    );
    assert_eq!(res.next_value_size, None);
    assert_eq!(res.count, 4);
    assert_eq!(
        &dst_values[..res.dst_written as usize],
        "alphacaféhello world!".as_bytes()
    );

    let mut small_values = vec![0_u8; 10];
    let mut small_offsets = vec![0_u8; indices.len() * 4];
    let partial = gather_byte_arrays_short_slots(
        &slots,
        &lens,
        &indices,
        ByteArrayOutput {
            values: &mut small_values,
            offsets: &mut small_offsets,
            base_offset: 0,
        },
    );
    assert_eq!(partial.count, 3);
    assert_eq!(partial.dst_written, 10);
    assert_eq!(partial.next_value_size, Some(12));
}

#[test]
fn fill_repeated_byte_array_short_patterns() {
    for pat in [
        &b"A"[..],
        &b"AB"[..],
        &b"ABC"[..],
        &b"MAIL"[..],
        &b"ABCDEFGH"[..],
    ] {
        let count = 19_usize;
        let mut vals = vec![0_u8; pat.len() * count];
        let mut rep_offs = vec![0_u8; count * 4];
        let res = fill_repeated_byte_array(
            pat,
            ByteArrayOutput {
                values: &mut vals,
                offsets: &mut rep_offs,
                base_offset: 0,
            },
        );
        assert_eq!(res.count, count as u32);
        assert_eq!(res.dst_written, (pat.len() * count) as u32);
        assert_eq!(res.next_value_size, None);
        assert_eq!(vals, pat.repeat(count));
    }
}

#[test]
fn width_two_dict_slots_round_trip_dense_nullable_and_empty_all_null() {
    let mut dict_buf = DictionaryBuffer::default();
    let entries: [[u8; 2]; 4] = [[0x01, 0x3C], [0x00, 0x40], [0xFF, 0x7B], [0x42, 0xC0]];
    dict_buf
        .load_fixed(4, 2, u64::MAX, |raw| {
            for (slot, entry_bytes) in raw.as_chunks_mut::<2>().0.iter_mut().zip(entries) {
                *slot = entry_bytes;
            }
            Ok::<(), ()>(())
        })
        .unwrap()
        .unwrap();

    // 2-bit RLE stream:
    // - bit-packed group of 8 values: [0, 1, 2, 3, 3, 2, 1, 0]
    // - repeated run of 4 copies of index 2
    let packed_0: u8 = (1 << 2) | (2 << 4) | (3 << 6);
    let packed_1: u8 = 3 | (2 << 2) | (1 << 4);
    let rle_data = [(1_u8 << 1) | 1, packed_0, packed_1, 4_u8 << 1, 2_u8];
    let expected_indices = [0_usize, 1, 2, 3, 3, 2, 1, 0, 2, 2, 2, 2];
    let width_two = ValueWidth::new(2).unwrap();

    // Dense (`AllValid`): allocates 2 KiB-aligned `index_buf`, leaves `dense_staging` empty.
    let mut index_buf = None;
    let mut dense_staging = Vec::new();
    let mut dense_rle = IntRleDecoder::new(2).unwrap();
    let mut dense_dst = vec![0xAA_u8; expected_indices.len() * 2];
    let mut dense_ctx = DictDecodeCtx {
        rle: &mut dense_rle,
        rle_data: &rle_data,
        dict_len: dict_buf.entry_count(),
        index_buf: &mut index_buf,
        dense_staging: &mut dense_staging,
    };
    decode_dict_fixed_slots(
        &mut dense_ctx,
        &dict_buf,
        width_two,
        SlotValidity::AllValid,
        &mut dense_dst,
        expected_indices.len(),
    )
    .unwrap();
    let index_ptr = std::ptr::from_ref(index_buf.as_deref().unwrap()) as usize;
    assert_eq!(index_ptr % 2048, 0);
    assert_eq!(dense_staging.len(), 0);
    for (row, &idx) in expected_indices.iter().enumerate() {
        assert_eq!(&dense_dst[row * 2..row * 2 + 2], &entries[idx], "row {row}");
    }

    // Nullable (`Mixed`): 16 rows with 12 valid. Reuses `index_buf` and grows `dense_staging`.
    let validity = [0b1110_1101_u8, 0b1101_1110_u8];
    let valid_count = count_ones_bits(&validity, 0, 16);
    assert_eq!(valid_count as usize, expected_indices.len());
    let window = BitMaskSlice {
        bytes: &validity,
        bit_offset: 0,
        ones_count: valid_count,
    };
    let mut mixed_dst = vec![0xAA_u8; 16 * 2];
    let mut mixed_rle = IntRleDecoder::new(2).unwrap();
    let mut mixed_ctx = DictDecodeCtx {
        rle: &mut mixed_rle,
        rle_data: &rle_data,
        dict_len: dict_buf.entry_count(),
        index_buf: &mut index_buf,
        dense_staging: &mut dense_staging,
    };
    decode_dict_fixed_slots(
        &mut mixed_ctx,
        &dict_buf,
        width_two,
        SlotValidity::Mixed(window),
        &mut mixed_dst,
        16,
    )
    .unwrap();
    assert_eq!(
        std::ptr::from_ref(index_buf.as_deref().unwrap()) as usize,
        index_ptr
    );
    assert_eq!(dense_staging.len(), DENSE_BLOCK_SIZE);
    let staging_ptr = dense_staging.as_ptr();
    let mut mixed_rle_2 = IntRleDecoder::new(2).unwrap();
    let mut mixed_ctx_2 = DictDecodeCtx {
        rle: &mut mixed_rle_2,
        rle_data: &rle_data,
        dict_len: dict_buf.entry_count(),
        index_buf: &mut index_buf,
        dense_staging: &mut dense_staging,
    };
    decode_dict_fixed_slots(
        &mut mixed_ctx_2,
        &dict_buf,
        width_two,
        SlotValidity::Mixed(window),
        &mut mixed_dst,
        16,
    )
    .unwrap();
    assert_eq!(dense_staging.as_ptr(), staging_ptr);
    let mut dense_i = 0_usize;
    for (row, got) in mixed_dst.as_chunks::<2>().0.iter().enumerate() {
        if (validity[row >> 3] >> (row & 7)) & 1 != 0 {
            assert_eq!(*got, entries[expected_indices[dense_i]], "mixed row {row}");
            dense_i += 1;
        }
    }
    assert_eq!(dense_i, expected_indices.len());
}

#[test]
fn all_null_dict_step_does_not_allocate_staging_buffers() {
    let mut index_buf = None;
    let mut dense_staging = Vec::new();
    for width in [2_u32, 3_u32] {
        let mut empty_dict = DictionaryBuffer::default();
        empty_dict
            .load_fixed(0, width, u64::MAX, |dst| {
                assert_eq!(dst, [0_u8; 0]);
                Ok::<(), ()>(())
            })
            .unwrap()
            .unwrap();
        let mut null_rle = IntRleDecoder::new(1).unwrap();
        let mut dst = vec![0_u8; 8 * width as usize];
        let mut ctx = DictDecodeCtx {
            rle: &mut null_rle,
            rle_data: &[],
            dict_len: empty_dict.entry_count(),
            index_buf: &mut index_buf,
            dense_staging: &mut dense_staging,
        };
        decode_dict_fixed_slots(
            &mut ctx,
            &empty_dict,
            ValueWidth::new(width).unwrap(),
            SlotValidity::AllNull,
            &mut dst,
            8,
        )
        .unwrap();
    }
    assert!(index_buf.is_none());
    assert_eq!(dense_staging.len(), 0);
}

fn encode_plain_dict(strings: &[&[u8]]) -> Vec<u8> {
    let mut out = Vec::new();
    for s in strings {
        out.extend_from_slice(&u32::try_from(s.len()).unwrap().to_le_bytes());
        out.extend_from_slice(s);
    }
    out
}

#[test]
fn dictionary_buffer_high_water_reuse_across_byte_array_and_empty_loads() {
    let mut buf = DictionaryBuffer::default();
    assert_eq!(buf.loaded(), LoadedDictionary::Empty);

    // Empty loads allocate nothing.
    buf.load_fixed(0, 1024, u64::MAX, |raw| {
        assert_eq!(raw.len(), 0);
        Ok::<(), ()>(())
    })
    .unwrap()
    .unwrap();
    let layout = BinaryLayout::Offsets32;
    assert_eq!(buf.loaded(), LoadedDictionary::Empty);
    assert_eq!(buf.values_capacity(), 0);
    buf.load_byte_arrays(&[], 0, true, layout, u64::MAX)
        .unwrap();
    assert_eq!(
        (
            buf.values_capacity(),
            buf.entries_capacity(),
            buf.short_slots_capacity(),
            buf.has_short_slots(),
            buf.loaded(),
        ),
        (0, 0, 0, false, LoadedDictionary::Empty)
    );

    // Load 6 short strings (power-of-two capacity 8).
    let six = encode_plain_dict(&[b"one", b"two", b"three", b"four", b"five", b"six"]);
    buf.load_byte_arrays(&six, 6, true, layout, u64::MAX)
        .unwrap();
    let values_ptr = buf.values_buf().as_ptr();
    let high_water = (
        buf.values_buf().len(),
        buf.entries_buf().len(),
        buf.short_slots_buf().len(),
    );
    assert_eq!(
        (
            buf.entry_count(),
            buf.has_short_slots(),
            high_water.1,
            high_water.2
        ),
        (6, true, 8, 8)
    );

    // Load 3 smaller short strings: reuses allocations and keeps high-water lengths.
    let three = encode_plain_dict(&[b"a", b"bb", b"ccc"]);
    buf.load_byte_arrays(&three, 3, true, layout, u64::MAX)
        .unwrap();
    assert_eq!(buf.values_buf().as_ptr(), values_ptr);
    assert_eq!(
        (
            buf.values_buf().len(),
            buf.entries_buf().len(),
            buf.short_slots_buf().len()
        ),
        high_water
    );
    assert_eq!(
        (
            buf.entry_count(),
            buf.has_short_slots(),
            buf.entries_buf()[3],
            buf.short_lens_buf()[3]
        ),
        (3, true, [0, 0], 0)
    );

    let (res, dst_values) = gather_bytes_test(&buf, &[2, 0, 1], 32);
    assert_eq!(
        (res.count, &dst_values[..res.dst_written as usize]),
        (3, b"cccabb".as_slice())
    );

    let long_str = [b'L'; 40];
    let with_long = encode_plain_dict(&[b"hi", &long_str]);
    buf.load_byte_arrays(&with_long, 2, true, layout, u64::MAX)
        .unwrap();
    assert_eq!(
        (
            buf.entry_count(),
            buf.has_short_slots(),
            buf.short_slots_buf().len()
        ),
        (2, false, high_water.2)
    );
    let (long_res, long_dst) = gather_bytes_test(&buf, &[1, 0], 64);
    assert_eq!(
        (long_res.count, &long_dst[..40], &long_dst[40..42]),
        (2, long_str.as_slice(), b"hi".as_slice())
    );
}

fn gather_bytes_test(
    buf: &DictionaryBuffer,
    indices: &[u32],
    values_cap: usize,
) -> (ByteArrayGatherResult, Vec<u8>) {
    let mut dst_values = vec![0_u8; values_cap];
    let mut dst_offsets = vec![0_u8; indices.len() * 4];
    let res = buf.gather_byte_arrays(
        indices,
        ByteArrayOutput {
            values: &mut dst_values,
            offsets: &mut dst_offsets,
            base_offset: 0,
        },
    );
    (res, dst_values)
}

#[test]
fn dictionary_buffer_reuses_high_water_for_fixed_and_clears_on_errors() {
    let mut buf = DictionaryBuffer::default();
    let long_str = [b'L'; 40];
    buf.load_byte_arrays(
        &encode_plain_dict(&[b"hi", &long_str]),
        2,
        true,
        BinaryLayout::Offsets32,
        u64::MAX,
    )
    .unwrap();
    let fixed_hw = buf.values_buf().len();

    // Reuse the larger byte-array buffer for a 3-entry fixed-width dictionary.
    buf.load_fixed(3, 4, u64::MAX, |raw| {
        assert_eq!(raw.len(), 12);
        raw[0..4].copy_from_slice(&10_u32.to_le_bytes());
        raw[4..8].copy_from_slice(&20_u32.to_le_bytes());
        raw[8..12].copy_from_slice(&30_u32.to_le_bytes());
        Ok::<(), ()>(())
    })
    .unwrap()
    .unwrap();
    assert_eq!(
        (buf.values_buf().len(), buf.has_short_slots(), buf.loaded()),
        (fixed_hw, false, LoadedDictionary::Fixed { entry_count: 3 })
    );
    assert_eq!(&buf.values_buf()[12..16], &[0, 0, 0, 0]);

    let mut index_buf = None;
    let mut dense_staging = Vec::new();
    let mut rle = IntRleDecoder::new(2).unwrap();
    let mut fixed_out = [0_u8; 16];
    let mut ctx = DictDecodeCtx {
        rle: &mut rle,
        rle_data: &[4_u8 << 1, 2_u8],
        dict_len: buf.entry_count(),
        index_buf: &mut index_buf,
        dense_staging: &mut dense_staging,
    };
    decode_dict_fixed_slots(
        &mut ctx,
        &buf,
        ValueWidth::new(4).unwrap(),
        SlotValidity::AllValid,
        &mut fixed_out,
        4,
    )
    .unwrap();
    for chunk in fixed_out.as_chunks::<4>().0 {
        assert_eq!(u32::from_le_bytes(*chunk), 30);
    }

    // Failed loads (empty trailing, invalid UTF-8, truncated, trailing bytes) reset state.
    assert_eq!(
        buf.load_byte_arrays(&[0xAA], 0, false, BinaryLayout::Offsets32, u64::MAX),
        Err(PageReadError::ValuesSize {
            values: 0,
            expected: 0,
            found: 1,
        })
    );
    assert_eq!(buf.loaded(), LoadedDictionary::Empty);

    let bad_utf8 = encode_plain_dict(&[b"ok", &[0xC2], &[0xA2]]);
    assert_eq!(
        buf.load_byte_arrays(&bad_utf8, 3, true, BinaryLayout::Offsets32, u64::MAX),
        Err(PageReadError::InvalidUtf8)
    );
    assert_eq!(buf.entry_count(), 0);
    assert_eq!(buf.loaded(), LoadedDictionary::Empty);

    let mut truncated = 6_u32.to_le_bytes().to_vec();
    truncated.extend_from_slice(b"abcdef");
    assert_eq!(
        buf.load_byte_arrays(&truncated, 2, false, BinaryLayout::Offsets32, u64::MAX),
        Err(PageReadError::ValuesSize {
            values: 2,
            expected: 11,
            found: 10,
        })
    );
    assert_eq!(buf.entry_count(), 0);
    assert_eq!(buf.loaded(), LoadedDictionary::Empty);

    let mut trailing = encode_plain_dict(&[b"x"]);
    trailing.push(0xFF);
    assert_eq!(
        buf.load_byte_arrays(&trailing, 1, false, BinaryLayout::Offsets32, u64::MAX),
        Err(PageReadError::ValuesSize {
            values: 1,
            expected: 5,
            found: 6,
        })
    );
    assert_eq!(buf.entry_count(), 0);
    assert_eq!(buf.loaded(), LoadedDictionary::Empty);
}

fn verify_repeated_gather_cases(buf: &DictionaryBuffer) {
    let run = |index, values: &mut [u8], offsets: &mut [u8], base_offset| {
        buf.gather_byte_arrays_repeated(
            index,
            ByteArrayOutput {
                values,
                offsets,
                base_offset,
            },
        )
    };
    // `len == 0` with empty `values` buffer and > 8 rows.
    let mut empty_offsets = vec![0_u8; 11 * 4];
    assert_eq!(
        run(0, &mut [], &mut empty_offsets, 23),
        ByteArrayGatherResult {
            count: 11,
            dst_written: 0,
            next_value_size: None,
        }
    );
    for slot in empty_offsets.as_chunks::<4>().0 {
        assert_eq!(u32::from_le_bytes(*slot), 23);
    }

    // `fit == 0` (`dst_values` smaller than entry length "alpha" = 5).
    let (mut tiny_values, mut tiny_offsets) = ([0xAA_u8; 4], [0xBB_u8; 5 * 4]);
    assert_eq!(
        run(1, &mut tiny_values, &mut tiny_offsets, 10),
        ByteArrayGatherResult {
            count: 0,
            dst_written: 0,
            next_value_size: Some(5),
        }
    );

    // `fit == 1` with `OutputFull`.
    let (mut one_values, mut one_offsets) = ([0_u8; 7], [0_u8; 4 * 4]);
    assert_eq!(
        run(1, &mut one_values, &mut one_offsets, 10),
        ByteArrayGatherResult {
            count: 1,
            dst_written: 5,
            next_value_size: Some(5),
        }
    );
    assert_eq!(&one_values[..5], b"alpha");
    assert_eq!(
        u32::from_le_bytes(one_offsets[0..4].try_into().unwrap()),
        15
    );

    // `fit > 8` full fill (19 copies) and partial fill (11 of 19 copies).
    let (mut many_values, mut many_offsets) = (vec![0_u8; 19 * 5], vec![0_u8; 19 * 4]);
    assert_eq!(
        run(1, &mut many_values, &mut many_offsets, 17),
        ByteArrayGatherResult {
            count: 19,
            dst_written: 95,
            next_value_size: None,
        }
    );
    assert_eq!(many_values, b"alpha".repeat(19));
    for (i, slot) in many_offsets.as_chunks::<4>().0.iter().enumerate() {
        assert_eq!(u32::from_le_bytes(*slot), 17 + (i as u32 + 1) * 5);
    }

    let (mut part_values, mut part_offsets) = (vec![0_u8; 11 * 5 + 3], vec![0_u8; 19 * 4]);
    assert_eq!(
        run(1, &mut part_values, &mut part_offsets, 17),
        ByteArrayGatherResult {
            count: 11,
            dst_written: 55,
            next_value_size: Some(5),
        }
    );
    assert_eq!(&part_values[..55], b"alpha".repeat(11).as_slice());
    for (i, slot) in part_offsets.as_chunks::<4>().0[..11].iter().enumerate() {
        assert_eq!(u32::from_le_bytes(*slot), 17 + (i as u32 + 1) * 5);
    }
}

#[test]
fn gather_byte_arrays_repeated_edges_and_short_slots_vs_general() {
    let mut short_buf = DictionaryBuffer::default();
    short_buf
        .load_byte_arrays(
            &encode_plain_dict(&[b"", b"alpha", b"xy"]),
            3,
            true,
            BinaryLayout::Offsets32,
            u64::MAX,
        )
        .unwrap();
    assert!(short_buf.has_short_slots());

    let long_str = [b'z'; 40];
    let mut long_buf = DictionaryBuffer::default();
    long_buf
        .load_byte_arrays(
            &encode_plain_dict(&[b"", b"alpha", &long_str]),
            3,
            true,
            BinaryLayout::Offsets32,
            u64::MAX,
        )
        .unwrap();
    assert!(!long_buf.has_short_slots());

    verify_repeated_gather_cases(&short_buf);
    verify_repeated_gather_cases(&long_buf);
}

#[test]
fn load_fixed_is_atomic_on_error_and_enforces_size_bounds() {
    let mut buf = DictionaryBuffer::default();
    buf.load_fixed(3, 4, 1024, |dst| {
        dst.fill(0xAA);
        Ok::<(), &str>(())
    })
    .unwrap()
    .unwrap();
    assert_eq!(buf.entry_count(), 3);
    assert_eq!(buf.loaded(), LoadedDictionary::Fixed { entry_count: 3 });

    // Closure error leaves the dictionary `Empty`.
    let err = buf
        .load_fixed(2, 4, 1024, |dst| {
            dst.fill(0xBB);
            Err::<(), &str>("decode failed")
        })
        .unwrap();
    assert_eq!(err, Err("decode failed"));
    assert_eq!(buf.entry_count(), 0);
    assert_eq!(buf.loaded(), LoadedDictionary::Empty);

    // Amplification cap: `FLBA(1) -> Decimal256` (32 B/entry) rounded to 128 entries
    // needs 4096 bytes, which exceeds `dictionary_size_max(64) = 320`.
    let mut fresh = DictionaryBuffer::default();
    let limit = dictionary_size_max(64);
    assert_eq!(
        fresh.load_fixed(65, 32, limit, |_| Ok::<(), ()>(())),
        Err(PageReadError::DictionaryTooLarge {
            size: 128 * 32,
            limit,
        })
    );
    assert_eq!(fresh.entry_count(), 0);
    assert_eq!(fresh.values_capacity(), 0);

    // Overflow in `entry_capacity * value_size` returns `DictionaryTooLarge` without
    // allocating or panicking.
    assert_eq!(
        fresh.load_fixed(u32::MAX, u32::MAX, u64::MAX, |_| Ok::<(), ()>(())),
        Err(PageReadError::DictionaryTooLarge {
            size: if usize::BITS == 32 {
                u64::MAX
            } else {
                (1_u64 << 32) * u64::from(u32::MAX)
            },
            limit: isize::MAX as u64,
        })
    );
    assert_eq!(fresh.values_capacity(), 0);
}

#[test]
fn load_byte_arrays_guards_short_input_and_size_bounds_before_allocating() {
    let mut buf = DictionaryBuffer::default();
    // Huge `entry_count` against tiny `src`: rejected before allocating `self.entries`.
    assert_eq!(
        buf.load_byte_arrays(
            &[0_u8; 4],
            1_000_000,
            false,
            BinaryLayout::Offsets32,
            u64::MAX
        ),
        Err(PageReadError::ValuesSize {
            values: 1_000_000,
            expected: 5,
            found: 4,
        })
    );
    assert_eq!(buf.entries_capacity(), 0);
    assert_eq!(buf.values_capacity(), 0);

    // `count * 4` overflow on 32-bit or huge `entry_count`: also rejected without allocating.
    assert_eq!(
        buf.load_byte_arrays(&[], u32::MAX, false, BinaryLayout::Offsets32, u64::MAX),
        Err(PageReadError::ValuesSize {
            values: u32::MAX,
            expected: 1,
            found: 0,
        })
    );
    assert_eq!(buf.entries_capacity(), 0);

    // Decoded storage exceeding `max_bytes` is rejected before allocating.
    let src = encode_plain_dict(&[b"", b"", b"", b"", b""]);
    assert_eq!(
        buf.load_byte_arrays(&src, 5, false, BinaryLayout::Offsets32, 64),
        Err(PageReadError::DictionaryTooLarge {
            size: 8 * 8 + DICT_VALUE_PAD as u64,
            limit: 64,
        })
    );
    assert_eq!(buf.entries_capacity(), 0);
    assert_eq!(buf.values_capacity(), 0);
}

#[test]
fn clear_resets_loaded_state_while_preserving_capacity() {
    let mut buf = DictionaryBuffer::default();
    buf.load_byte_arrays(
        &encode_plain_dict(&[b"alpha", b"beta"]),
        2,
        true,
        BinaryLayout::Offsets32,
        u64::MAX,
    )
    .unwrap();
    let values_cap = buf.values_capacity();
    let entries_cap = buf.entries_capacity();
    assert!(values_cap > 0);
    assert!(entries_cap > 0);

    buf.clear();
    assert_eq!(buf.loaded(), LoadedDictionary::Empty);
    assert_eq!(buf.entry_count(), 0);
    assert_eq!(buf.values_capacity(), values_cap);
    assert_eq!(buf.entries_capacity(), entries_cap);
    assert_eq!(buf.fixed_values(ValueWidth::new(4).unwrap()), &[0_u8; 0]);
    assert_eq!(buf.byte_array_values(), (&[][..], &[][..]));
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "fixed_values called on a BYTE_ARRAY dictionary")]
fn fixed_values_panics_in_debug_on_byte_array_dictionary() {
    let mut buf = DictionaryBuffer::default();
    buf.load_byte_arrays(
        &encode_plain_dict(&[b"alpha"]),
        1,
        true,
        BinaryLayout::Offsets32,
        u64::MAX,
    )
    .unwrap();
    let _ = buf.fixed_values(ValueWidth::new(4).unwrap());
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "byte_array_values called on a fixed-width dictionary")]
fn byte_array_values_panics_in_debug_on_fixed_dictionary() {
    let mut buf = DictionaryBuffer::default();
    buf.load_fixed(1, 4, u64::MAX, |dst| {
        dst.copy_from_slice(&42_u32.to_le_bytes());
        Ok::<(), ()>(())
    })
    .unwrap()
    .unwrap();
    let _ = buf.byte_array_values();
}

#[test]
fn byte_array_dict_accel_side_tables_respect_dictionary_size_max() {
    // Worst-case `2^k + 1` empty-string dictionaries fill up to `page_size_max` on the
    // wire, rounding `capacity` up to nearly `page_size_max / 2`: both `short_slots`
    // (`capacity * 33`) and `view_templates` (`capacity * 16`) would breach
    // `dictionary_size_max(page_size_max)` if allocated unconditionally.
    for (page_size_max, entry_count) in [(1024_u32, 129_u32), (256 * 1024_u32, 32_769_u32)] {
        let limit = dictionary_size_max(page_size_max);
        let src = vec![0_u8; entry_count as usize * 4];
        assert!(src.len() <= page_size_max as usize);

        for layout in [BinaryLayout::Offsets32, BinaryLayout::Offsets64] {
            let mut buf = DictionaryBuffer::default();
            buf.load_byte_arrays(&src, entry_count, true, layout, limit)
                .unwrap();
            assert_eq!(buf.entry_count(), entry_count);
            assert!(!buf.has_short_slots());
            assert_eq!(buf.short_slots_capacity(), 0);
            assert_eq!(buf.short_lens_capacity(), 0);
            assert_eq!(buf.view_templates_capacity(), 0);
            assert!(
                buf.allocated_bytes() <= limit,
                "allocated {} bytes > limit {limit} for {layout:?} (entries={entry_count})",
                buf.allocated_bytes()
            );

            let (res, dst_values) = gather_bytes_test(&buf, &[0, entry_count - 1, 1], 16);
            assert_eq!(res.count, 3);
            assert_eq!(res.dst_written, 0);
            assert_eq!(res.next_value_size, None);
            assert_eq!(&dst_values[..0], b"");
        }

        let mut view_buf = DictionaryBuffer::default();
        view_buf
            .load_byte_arrays(&src, entry_count, true, BinaryLayout::View, limit)
            .unwrap();
        assert_eq!(view_buf.entry_count(), entry_count);
        assert!(!view_buf.has_view_templates());
        assert!(view_buf.byte_array_view_backing().is_none());
        assert_eq!(view_buf.view_templates_capacity(), 0);
        assert_eq!(view_buf.short_slots_capacity(), 0);
        assert_eq!(view_buf.short_lens_capacity(), 0);
        assert!(
            view_buf.allocated_bytes() <= limit,
            "allocated {} bytes > limit {limit} for View (entries={entry_count})",
            view_buf.allocated_bytes()
        );
    }
}

#[test]
fn byte_array_dict_short_slots_budget_fallback_gathers_exact_values() {
    // 17 entries (power-of-two capacity = 32), mix of empty, inline (`<= 12` B), and
    // out-of-line (`> 12` B) strings all `<= 32` B.
    let mut strings: Vec<&[u8]> = vec![b"", b"short", b"longer_than_twelve_bytes!"];
    strings.resize(17, b"x");
    let src = encode_plain_dict(&strings);
    let capacity = 32_u64;
    let max_values_bytes = (src.len() - strings.len() * 4) as u64;
    let base_bytes = capacity * 8 + max_values_bytes + DICT_VALUE_PAD as u64;

    // Budget too tight for `short_slots` (`32 * 33 = 1056` extra bytes): skips
    // `short_slots`, stays within `tight_limit`, and gathers exact strings.
    let tight_limit = base_bytes + capacity * 8;
    let mut offsets_fallback = DictionaryBuffer::default();
    offsets_fallback
        .load_byte_arrays(&src, 17, true, BinaryLayout::Offsets32, tight_limit)
        .unwrap();
    assert!(!offsets_fallback.has_short_slots());
    assert_eq!(offsets_fallback.short_slots_capacity(), 0);
    assert_eq!(offsets_fallback.short_lens_capacity(), 0);
    assert!(offsets_fallback.allocated_bytes() <= tight_limit);
    let (res, gathered) = gather_bytes_test(&offsets_fallback, &[2, 0, 1, 16], 64);
    assert_eq!(res.count, 4);
    assert_eq!(
        &gathered[..res.dst_written as usize],
        b"longer_than_twelve_bytes!shortx"
    );

    // Budget that fits `short_slots` enables it and produces identical output.
    let short_limit = base_bytes + capacity * (SHORT_DICT_SLOT_SIZE as u64 + 1);
    let mut offsets_fast = DictionaryBuffer::default();
    offsets_fast
        .load_byte_arrays(&src, 17, true, BinaryLayout::Offsets32, short_limit)
        .unwrap();
    assert!(offsets_fast.has_short_slots());
    assert!(offsets_fast.allocated_bytes() <= short_limit);
    let (fast_res, fast_gathered) = gather_bytes_test(&offsets_fast, &[2, 0, 1, 16], 64);
    assert_eq!(fast_res, res);
    assert_eq!(
        &fast_gathered[..fast_res.dst_written as usize],
        &gathered[..res.dst_written as usize]
    );
}

#[test]
fn byte_array_dict_view_templates_budget_fallback_decodes_exact_views() {
    let mut strings: Vec<&[u8]> = vec![b"", b"short", b"longer_than_twelve_bytes!"];
    strings.resize(17, b"x");
    let src = encode_plain_dict(&strings);
    let capacity = 32_u64;
    let max_values_bytes = (src.len() - strings.len() * 4) as u64;
    let base_bytes = capacity * 8 + max_values_bytes + DICT_VALUE_PAD as u64;

    // Budget too tight for `view_templates` (`32 * 16 = 512` extra bytes): skips
    // `view_templates` and decodes exact 16-byte Arrow `ByteView`s via fallback.
    let tight_limit = base_bytes + capacity * 8;
    let mut view_fallback = DictionaryBuffer::default();
    view_fallback
        .load_byte_arrays(&src, 17, true, BinaryLayout::View, tight_limit)
        .unwrap();
    assert!(!view_fallback.has_view_templates());
    assert!(view_fallback.byte_array_view_backing().is_none());
    assert_eq!(view_fallback.view_templates_capacity(), 0);
    assert!(view_fallback.allocated_bytes() <= tight_limit);

    // 5-bit RLE stream: repeated runs of 1 value each for [2, 0, 1, 2].
    let rle_data = [
        1_u8 << 1,
        2, // index 2 ("longer_than_twelve_bytes!")
        1_u8 << 1,
        0, // index 0 ("")
        1_u8 << 1,
        1, // index 1 ("short")
        1_u8 << 1,
        2, // index 2 ("longer_than_twelve_bytes!")
    ];
    let mut rle = IntRleDecoder::new(5).unwrap();
    let mut dst_values = vec![0_u8; 128];
    let mut dst_views = vec![0_u8; 4 * 16];
    let mut index_buf = None;
    let mut dense_staging = Vec::new();
    let mut step_buffers = DictStepBuffers {
        dictionary: &view_fallback,
        index_buf: &mut index_buf,
        dense_staging: &mut dense_staging,
    };
    let step = decode_dictionary_step(
        &mut rle,
        &rle_data,
        DictionaryOutput::Values(DictionaryValues::ByteArray),
        SlotValidity::AllValid,
        ValuesTarget {
            values: &mut dst_values,
            offsets: &mut dst_views,
            bit_offset: 0,
            base_offset: 0,
            binary_layout: BinaryLayout::View,
            view_buffer_index: 7,
            borrowed_view_buffer_index: None,
            slot_count: 4,
        },
        &mut step_buffers,
    )
    .unwrap();
    assert_eq!(step.slots, 4);
    assert_eq!(step.values, 4);

    let decode_view = |slot: usize, data_buf: &[u8]| -> Vec<u8> {
        let v = &dst_views[slot * 16..(slot + 1) * 16];
        let len = u32::from_le_bytes(v[0..4].try_into().unwrap()) as usize;
        if len <= 12 {
            v[4..4 + len].to_vec()
        } else {
            let buf_idx = u32::from_le_bytes(v[8..12].try_into().unwrap());
            let off = u32::from_le_bytes(v[12..16].try_into().unwrap()) as usize;
            assert_eq!(buf_idx, 7);
            assert_eq!(&v[4..8], &data_buf[off..off + 4]);
            data_buf[off..off + len].to_vec()
        }
    };
    assert_eq!(decode_view(0, &dst_values), b"longer_than_twelve_bytes!");
    assert_eq!(decode_view(1, &dst_values), b"");
    assert_eq!(decode_view(2, &dst_values), b"short");
    assert_eq!(decode_view(3, &dst_values), b"longer_than_twelve_bytes!");

    // Budget that fits `view_templates` enables them and stays within budget.
    let view_limit = base_bytes + capacity * 16;
    let mut view_fast = DictionaryBuffer::default();
    view_fast
        .load_byte_arrays(&src, 17, true, BinaryLayout::View, view_limit)
        .unwrap();
    assert!(view_fast.has_view_templates());
    assert!(view_fast.byte_array_view_backing().is_some());
    assert!(view_fast.allocated_bytes() <= view_limit);
}

/// Composed reference oracle using `decode_next_run` + `index_buf` (no `next_raw_chunk`
/// or `try_emit_packed`).
fn decode_dense_composed_oracle<E: DenseEmit>(
    rle: &mut IntRleDecoder,
    rle_data: &[u8],
    dict_len: u32,
    dst: &mut [u8],
    count: usize,
    emit: &E,
) -> Result<(), PageReadError> {
    let w = emit.width();
    let mut index_buf = [0_u32; INDEX_BLOCK_LEN];
    let mut done = 0_usize;
    while done < count {
        let remaining = (count - done) as u32;
        match rle.decode_next_run(rle_data, &mut index_buf, remaining, dict_len)? {
            RleChunk::Repeated { value, count: n } => {
                let n = n as usize;
                emit.emit_repeated(value, &mut dst[done * w..(done + n) * w]);
                done += n;
            }
            RleChunk::Values { count: n } => {
                let n = n as usize;
                emit.emit_values(&index_buf[..n], &mut dst[done * w..(done + n) * w]);
                done += n;
            }
        }
    }
    Ok(())
}

fn assert_emit_matches_oracle<E: DenseEmit>(
    bit_width: u8,
    encoded: &[u8],
    dict_len: u32,
    steps: &[usize],
    emit: &E,
) {
    let w = emit.width();
    let mut rle_ref = IntRleDecoder::new(bit_width).unwrap();
    let mut rle_fused = IntRleDecoder::new(bit_width).unwrap();
    let mut index_buf = [0_u32; INDEX_BLOCK_LEN];
    for &step in steps {
        let mut ref_dst = vec![0xAA_u8; step * w];
        let mut fused_dst = vec![0xAA_u8; step * w];
        decode_dense_composed_oracle(&mut rle_ref, encoded, dict_len, &mut ref_dst, step, emit)
            .unwrap();
        decode_dense(
            &mut rle_fused,
            encoded,
            dict_len,
            &mut fused_dst,
            step,
            emit,
            &mut index_buf,
        )
        .unwrap();
        assert_eq!(fused_dst, ref_dst, "bw={bit_width} dict_len={dict_len}");
        assert_eq!(rle_fused, rle_ref);
    }
}

#[test]
fn fused_dict_packed_emit_matches_composed_oracle() {
    use crate::encoding::rle::tests::{GeneralTestRun, serialize_general_runs};

    for (bit_width, dict_len, cap) in [
        (0_u8, 1_u32, 1_usize),
        (5, 20, 32),
        (7, 100, 128),
        (8, 256, 256),
        (8, 200, 256),
        (12, 3000, 4096),
        (16, 65_536, 65_536),
        (16, 50_000, 65_536),
    ] {
        let runs = vec![
            GeneralTestRun::Repeated {
                value: dict_len - 1,
                count: 13,
            },
            GeneralTestRun::BitPacked {
                values: (0..72).map(|i| (i * 17 + 3) % dict_len).collect(),
            },
            GeneralTestRun::Repeated { value: 0, count: 5 },
            GeneralTestRun::BitPacked {
                values: (0..24).map(|i| (i * 31 + 1) % dict_len).collect(),
            },
        ];
        let (encoded, values) = serialize_general_runs(&runs, bit_width);
        let total = values.len();
        let steps = [7_usize, 19, 1, 33, total - 60];

        let dict4 = dictionary(cap, 4);
        let emit4 = FixedGather::<4>(&dict4);
        assert_emit_matches_oracle(bit_width, &encoded, dict_len, &steps, &emit4);
        if dict_len <= 256 {
            assert_emit_matches_oracle(bit_width, &encoded, dict_len, &steps, &Codes::<1>);
        }
        if dict_len <= 65_536 {
            assert_emit_matches_oracle(bit_width, &encoded, dict_len, &steps, &Codes::<2>);
        }

        // Out-of-range index must error on both paths (for non-pow2).
        if bit_width > 0 && dict_len < (1_u32 << bit_width) {
            let bad_runs = vec![GeneralTestRun::BitPacked {
                values: vec![0, 1, 2, dict_len, 0, 1, 2, 3],
            }];
            let (bad_enc, _) = serialize_general_runs(&bad_runs, bit_width);
            let mut bad_ref = IntRleDecoder::new(bit_width).unwrap();
            let mut bad_fused = IntRleDecoder::new(bit_width).unwrap();
            let mut index_buf = [0_u32; INDEX_BLOCK_LEN];
            let mut ref_dst = vec![0_u8; 8 * 4];
            let mut fused_dst = vec![0_u8; 8 * 4];
            assert!(
                decode_dense_composed_oracle(
                    &mut bad_ref,
                    &bad_enc,
                    dict_len,
                    &mut ref_dst,
                    8,
                    &emit4
                )
                .is_err()
            );
            assert!(
                decode_dense(
                    &mut bad_fused,
                    &bad_enc,
                    dict_len,
                    &mut fused_dst,
                    8,
                    &emit4,
                    &mut index_buf
                )
                .is_err()
            );
        }
    }
}

proptest::proptest! {
    #[test]
    fn fused_dict_packed_emit_matches_composed_proptest(
        bit_width in proptest::sample::select(vec![1_u8, 3, 5, 7, 8, 9, 12, 16]),
        non_pow2 in proptest::bool::ANY,
        split_frac in 0_usize..100,
    ) {
        use crate::encoding::rle::tests::{GeneralTestRun, serialize_general_runs};

        let cap = 1_usize << bit_width;
        let dict_len = if non_pow2 && cap > 2 {
            u32::try_from(cap - (cap / 5).max(1)).unwrap()
        } else {
            u32::try_from(cap).unwrap()
        };
        let runs = vec![
            GeneralTestRun::Repeated { value: 0, count: 5 },
            GeneralTestRun::BitPacked {
                values: (0..40).map(|i| (i * 19 + 7) % dict_len).collect(),
            },
            GeneralTestRun::Repeated { value: dict_len - 1, count: 9 },
            GeneralTestRun::BitPacked {
                values: (0..24).map(|i| (i * 11 + 3) % dict_len).collect(),
            },
        ];
        let (encoded, values) = serialize_general_runs(&runs, bit_width);
        let total = values.len();
        let first = (split_frac % total).max(1);
        let steps = if first == total { vec![total] } else { vec![first, total - first] };

        let dict4 = dictionary(cap, 4);
        assert_emit_matches_oracle(bit_width, &encoded, dict_len, &steps, &FixedGather::<4>(&dict4));
        if dict_len <= 256 {
            assert_emit_matches_oracle(bit_width, &encoded, dict_len, &steps, &Codes::<1>);
        }
        assert_emit_matches_oracle(bit_width, &encoded, dict_len, &steps, &Codes::<2>);
    }
}
