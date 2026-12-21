//! Decoding and encoded predicate pushdown over `BYTE_STREAM_SPLIT` streams: a section of
//! `N` values of `W` bytes stores them as `W` streams of `N` bytes, stream `j` holding
//! byte `j` of every value, so byte `j` of value `i` is at `j * N + i`. There is no
//! header.
//!
//! Widths 4 and 8 (`INT32` and `FLOAT`, `INT64` and `DOUBLE`), and 2 and 16 (float16,
//! UUIDs and decimals) share one const-generic kernel ([`decode_byte_stream_split`]) that
//! LLVM turns into interleaving stores; any other width (`FIXED_LEN_BYTE_ARRAY`) uses the
//! run-time-width kernel ([`decode_byte_stream_split_width`]) and valid-run scatter
//! ([`spread_byte_stream_split_width`]). Scalar comparisons ([`NumericCompareOp`]) evaluate
//! directly on MSB-first byte planes via [`eval_byte_stream_split`] using `fearless_simd`
//! `u8x16` without interleaving values.

use std::cmp::Ordering;

use fearless_simd::{Level, dispatch, mask8x16, prelude::*, u8x16};

use super::{NumericCompareOp, ScalarCompareOp};
use crate::primitives::{BitMaskSlice, BitsMut, fill_bits_preserving, for_each_set_run};

/// Values a run-time-width kernel decodes at a time: each of a block's streams is read in
/// one pass, and the block's output stays in L1 for every pass at the widths a writer
/// uses (64 values of 16 bytes are 1 KiB).
const WIDTH_BLOCK_VALUE_COUNT: usize = 64;

/// Values a constant width of more than 8 bytes decodes at a time through its 4-byte
/// words on the stack (1 KiB of words at 16 bytes).
const WORD_BLOCK_VALUE_COUNT: usize = 64;

/// The most 4-byte words a value of a constant width has (16 bytes).
const WORD_COUNT_MAX: usize = 4;

/// 1 KiB word staging block aligned to a 64-byte cache line so Stage 1 byte-interleave
/// stores and Stage 2 32-bit word loads on `W == 16` align cleanly without forcing
/// 1 KiB dynamic stack realignment.
#[repr(align(64))]
struct WordBlock([[[u8; 4]; WORD_BLOCK_VALUE_COUNT]; WORD_COUNT_MAX]);

const _: () = assert!(size_of::<WordBlock>() == 1024);

/// Decodes the `dst.len()` values from value `start` of `streams`, `W` streams of
/// `streams.len() / W` bytes, into `dst`.
///
/// One byte store a stream, which LLVM turns into interleaving stores on aarch64: `st2`
/// and `st4` for `W` of 2 and 4, and table shuffles with `trn2` for 8. For 16 the same
/// loop stays scalar, so it is decoded in two stages in an out-of-line helper with a
/// cache-line-aligned staging block ([`WordBlock`]): its 4-byte words a block at a time
/// (`st4` of bytes), then the words interleaved (`st4` of 32-bit lanes). Measured on
/// `flba16_split`: -73.8% against the run-time-width kernel. The same two stages for 8
/// (`st2` of 32-bit lanes) were +118.9% slower than the shuffles on `double_split`, so 8
/// keeps the plain loop.
///
/// # Panics
///
/// Panics if `W` is above 16, or wider than 8 bytes and not a multiple of 4, if
/// `streams` is not a whole number of values, or if the values asked for run past the end
/// of the streams.
pub(crate) fn decode_byte_stream_split<const W: usize>(
    streams: &[u8],
    start: usize,
    dst: &mut [[u8; W]],
) {
    const {
        assert!(W > 0 && W <= 16 && (W <= 8 || W.is_multiple_of(4)));
    }
    assert!(streams.len().is_multiple_of(W));
    let stream_size = streams.len() / W;
    let count = dst.len();
    assert!(start <= stream_size);
    assert!(count <= stream_size - start);
    let lanes: [&[u8]; W] =
        std::array::from_fn(|byte| &streams[byte * stream_size + start..][..count]);
    if W <= 8 {
        for (index, value) in dst.iter_mut().enumerate() {
            for byte in 0..W {
                value[byte] = lanes[byte][index];
            }
        }
        return;
    }
    decode_byte_stream_split_words(&lanes, dst);
}

/// Decodes constant widths wider than 8 bytes in two stages through a cache-line-aligned
/// [`WordBlock`] on the stack.
///
/// Kept out of line (`#[inline(never)]`) so the 1 KiB staging buffer stays isolated to
/// this helper and cannot inflate stack frames in `W <= 8` decoders, `decode_split_slots`,
/// or `ActivePage::read`.
#[inline(never)]
fn decode_byte_stream_split_words<const W: usize>(lanes: &[&[u8]; W], dst: &mut [[u8; W]]) {
    assert!(W.is_multiple_of(4));
    let word_count = W / 4;
    assert!(word_count <= WORD_COUNT_MAX);
    let count = dst.len();
    // Pre-slice every stream to `count` once so LLVM sees identical lengths across the
    // `#[inline(never)]` boundary and eliminates per-block bounds checks.
    let lanes: [&[u8]; W] = std::array::from_fn(|byte| &lanes[byte][..count]);
    let (full_blocks, tail) = dst.as_chunks_mut::<WORD_BLOCK_VALUE_COUNT>();
    let full_block_count = full_blocks.len();
    let full_count = full_block_count * WORD_BLOCK_VALUE_COUNT;
    if full_block_count > 0 {
        let full_lanes: [&[[u8; WORD_BLOCK_VALUE_COUNT]]; W] = std::array::from_fn(|byte| {
            let (chunks, _) = lanes[byte][..full_count].as_chunks::<WORD_BLOCK_VALUE_COUNT>();
            chunks
        });
        assert!(full_lanes.iter().all(|lane| lane.len() == full_block_count));
        for (block_index, block) in full_blocks.iter_mut().enumerate() {
            // Scoping `words` to each full 64-value block lets LLVM prove every read byte
            // is overwritten in Stage 1 and eliminate the zero-init `memset`.
            let mut words = WordBlock([[[0_u8; 4]; WORD_BLOCK_VALUE_COUNT]; WORD_COUNT_MAX]);
            for (word_index, block_words) in words.0[..word_count].iter_mut().enumerate() {
                let byte0 = &full_lanes[word_index * 4][block_index];
                let byte1 = &full_lanes[word_index * 4 + 1][block_index];
                let byte2 = &full_lanes[word_index * 4 + 2][block_index];
                let byte3 = &full_lanes[word_index * 4 + 3][block_index];
                for (index, word) in block_words.iter_mut().enumerate() {
                    word[0] = byte0[index];
                    word[1] = byte1[index];
                    word[2] = byte2[index];
                    word[3] = byte3[index];
                }
            }
            for (index, value) in block.iter_mut().enumerate() {
                for (word_index, block_words) in words.0[..word_count].iter().enumerate() {
                    value[word_index * 4..word_index * 4 + 4].copy_from_slice(&block_words[index]);
                }
            }
        }
    }
    if !tail.is_empty() {
        let tail_lanes: [&[u8]; W] = std::array::from_fn(|byte| &lanes[byte][full_count..]);
        for (index, value) in tail.iter_mut().enumerate() {
            for byte in 0..W {
                value[byte] = tail_lanes[byte][index];
            }
        }
    }
}

/// Encodes `values` (`N` fixed-width values of `width` bytes back to back) into
/// `BYTE_STREAM_SPLIT` layout (`width` contiguous streams of `N` bytes) appended to `out`.
///
/// Uses register-blocked byte-matrix transposes for `width == 4` and `width == 8` and
/// blocked stack transposes (`64` values per block) for widths `2, 16`.
pub(crate) fn encode_byte_stream_split(values: &[u8], width: usize, out: &mut Vec<u8>) {
    debug_assert!(width > 0);
    debug_assert!(values.len().is_multiple_of(width));
    if values.is_empty() {
        return;
    }
    match width {
        1 => out.extend_from_slice(values),
        2 => encode_byte_stream_split_const::<2>(values, out),
        4 => encode_byte_stream_split_4(values, out),
        8 => encode_byte_stream_split_8(values, out),
        16 => encode_byte_stream_split_const::<16>(values, out),
        _ => encode_byte_stream_split_width(values, width, out),
    }
}

/// 4×4 register-blocked byte transpose for `INT32`/`FLOAT`/`FLBA(4)`.
fn encode_byte_stream_split_4(values: &[u8], out: &mut Vec<u8>) {
    let count = values.len() / 4;
    let start = out.len();
    out.resize(start + values.len(), 0);
    let dst = &mut out[start..];
    let (p0, rest) = dst.split_at_mut(count);
    let (p1, rest) = rest.split_at_mut(count);
    let (p2, p3) = rest.split_at_mut(count);

    let (items, _) = values.as_chunks::<4>();
    let (quads, tail) = items.as_chunks::<4>();
    for (idx, quad) in quads.iter().enumerate() {
        let r0 = u32::from_le_bytes(quad[0]);
        let r1 = u32::from_le_bytes(quad[1]);
        let r2 = u32::from_le_bytes(quad[2]);
        let r3 = u32::from_le_bytes(quad[3]);

        let s0 = (r0 & 0x00FF_00FF) | ((r1 & 0x00FF_00FF) << 8);
        let s1 = ((r0 >> 8) & 0x00FF_00FF) | (r1 & 0xFF00_FF00);
        let s2 = (r2 & 0x00FF_00FF) | ((r3 & 0x00FF_00FF) << 8);
        let s3 = ((r2 >> 8) & 0x00FF_00FF) | (r3 & 0xFF00_FF00);

        let o0 = (s0 & 0x0000_FFFF) | (s2 << 16);
        let o2 = (s0 >> 16) | (s2 & 0xFFFF_0000);
        let o1 = (s1 & 0x0000_FFFF) | (s3 << 16);
        let o3 = (s1 >> 16) | (s3 & 0xFFFF_0000);

        let off = idx * 4;
        p0[off..off + 4].copy_from_slice(&o0.to_le_bytes());
        p1[off..off + 4].copy_from_slice(&o1.to_le_bytes());
        p2[off..off + 4].copy_from_slice(&o2.to_le_bytes());
        p3[off..off + 4].copy_from_slice(&o3.to_le_bytes());
    }
    let tail_base = quads.len() * 4;
    for (i, item) in tail.iter().enumerate() {
        let off = tail_base + i;
        p0[off] = item[0];
        p1[off] = item[1];
        p2[off] = item[2];
        p3[off] = item[3];
    }
}

/// 8×8 register-blocked byte transpose for `INT64`/`DOUBLE`/`FLBA(8)`.
fn encode_byte_stream_split_8(values: &[u8], out: &mut Vec<u8>) {
    const M8: u64 = 0x00FF_00FF_00FF_00FF;
    const M8H: u64 = 0xFF00_FF00_FF00_FF00;
    const M16: u64 = 0x0000_FFFF_0000_FFFF;
    const M16H: u64 = 0xFFFF_0000_FFFF_0000;
    const M32: u64 = 0x0000_0000_FFFF_FFFF;
    const M32H: u64 = 0xFFFF_FFFF_0000_0000;

    let count = values.len() / 8;
    let start = out.len();
    out.resize(start + values.len(), 0);
    let dst = &mut out[start..];
    let (p0, rest) = dst.split_at_mut(count);
    let (p1, rest) = rest.split_at_mut(count);
    let (p2, rest) = rest.split_at_mut(count);
    let (p3, rest) = rest.split_at_mut(count);
    let (p4, rest) = rest.split_at_mut(count);
    let (p5, rest) = rest.split_at_mut(count);
    let (p6, p7) = rest.split_at_mut(count);

    let (items, _) = values.as_chunks::<8>();
    let (octets, tail) = items.as_chunks::<8>();
    for (idx, oct) in octets.iter().enumerate() {
        let r0 = u64::from_le_bytes(oct[0]);
        let r1 = u64::from_le_bytes(oct[1]);
        let r2 = u64::from_le_bytes(oct[2]);
        let r3 = u64::from_le_bytes(oct[3]);
        let r4 = u64::from_le_bytes(oct[4]);
        let r5 = u64::from_le_bytes(oct[5]);
        let r6 = u64::from_le_bytes(oct[6]);
        let r7 = u64::from_le_bytes(oct[7]);

        let s0 = (r0 & M8) | ((r1 & M8) << 8);
        let s1 = ((r0 >> 8) & M8) | (r1 & M8H);
        let s2 = (r2 & M8) | ((r3 & M8) << 8);
        let s3 = ((r2 >> 8) & M8) | (r3 & M8H);
        let s4 = (r4 & M8) | ((r5 & M8) << 8);
        let s5 = ((r4 >> 8) & M8) | (r5 & M8H);
        let s6 = (r6 & M8) | ((r7 & M8) << 8);
        let s7 = ((r6 >> 8) & M8) | (r7 & M8H);

        let t0 = (s0 & M16) | ((s2 & M16) << 16);
        let t2 = ((s0 >> 16) & M16) | (s2 & M16H);
        let t1 = (s1 & M16) | ((s3 & M16) << 16);
        let t3 = ((s1 >> 16) & M16) | (s3 & M16H);
        let t4 = (s4 & M16) | ((s6 & M16) << 16);
        let t6 = ((s4 >> 16) & M16) | (s6 & M16H);
        let t5 = (s5 & M16) | ((s7 & M16) << 16);
        let t7 = ((s5 >> 16) & M16) | (s7 & M16H);

        let o0 = (t0 & M32) | (t4 << 32);
        let o4 = (t0 >> 32) | (t4 & M32H);
        let o1 = (t1 & M32) | (t5 << 32);
        let o5 = (t1 >> 32) | (t5 & M32H);
        let o2 = (t2 & M32) | (t6 << 32);
        let o6 = (t2 >> 32) | (t6 & M32H);
        let o3 = (t3 & M32) | (t7 << 32);
        let o7 = (t3 >> 32) | (t7 & M32H);

        let off = idx * 8;
        p0[off..off + 8].copy_from_slice(&o0.to_le_bytes());
        p1[off..off + 8].copy_from_slice(&o1.to_le_bytes());
        p2[off..off + 8].copy_from_slice(&o2.to_le_bytes());
        p3[off..off + 8].copy_from_slice(&o3.to_le_bytes());
        p4[off..off + 8].copy_from_slice(&o4.to_le_bytes());
        p5[off..off + 8].copy_from_slice(&o5.to_le_bytes());
        p6[off..off + 8].copy_from_slice(&o6.to_le_bytes());
        p7[off..off + 8].copy_from_slice(&o7.to_le_bytes());
    }
    let tail_base = octets.len() * 8;
    for (i, item) in tail.iter().enumerate() {
        let off = tail_base + i;
        p0[off] = item[0];
        p1[off] = item[1];
        p2[off] = item[2];
        p3[off] = item[3];
        p4[off] = item[4];
        p5[off] = item[5];
        p6[off] = item[6];
        p7[off] = item[7];
    }
}

/// Const-generic blocked stack transpose for `BYTE_STREAM_SPLIT` widths `2, 16`.
fn encode_byte_stream_split_const<const W: usize>(values: &[u8], out: &mut Vec<u8>) {
    const BLOCK: usize = 64;
    let count = values.len() / W;
    let start = out.len();
    out.resize(start + values.len(), 0);
    let dst = &mut out[start..];

    let (items, _) = values.as_chunks::<W>();
    let mut offset = 0_usize;
    let mut tile = [[0_u8; BLOCK]; W];
    while offset < count {
        let take = (count - offset).min(BLOCK);
        let chunk = &items[offset..offset + take];
        for (i, item) in chunk.iter().enumerate() {
            for plane in 0..W {
                tile[plane][i] = item[plane];
            }
        }
        for (plane, lane) in tile.iter().enumerate() {
            let dst_off = plane * count + offset;
            dst[dst_off..dst_off + take].copy_from_slice(&lane[..take]);
        }
        offset += take;
    }
}

/// Runtime-width `BYTE_STREAM_SPLIT` encoder for arbitrary `FIXED_LEN_BYTE_ARRAY` widths.
fn encode_byte_stream_split_width(values: &[u8], width: usize, out: &mut Vec<u8>) {
    let count = values.len() / width;
    let start = out.len();
    out.resize(start + values.len(), 0);
    let dst = &mut out[start..];
    for (i, item) in values.chunks_exact(width).enumerate() {
        for (plane, &byte) in item.iter().enumerate() {
            dst[plane * count + i] = byte;
        }
    }
}

/// Decodes the `dst.len() / width` values from value `start` of `streams`, `width`
/// streams of `streams.len() / width` bytes, into `dst`: the counterpart of
/// [`decode_byte_stream_split`] for a width known only at run time.
///
/// # Panics
///
/// Panics if `width` is `0`, if `streams` or `dst` is not a whole number of values, or if
/// the values asked for run past the end of the streams.
pub(crate) fn decode_byte_stream_split_width(
    streams: &[u8],
    width: usize,
    start: usize,
    dst: &mut [u8],
) {
    assert_ne!(width, 0);
    assert!(dst.len().is_multiple_of(width));
    let stream_size = check_width_streams(streams, width, start, dst.len() / width);
    decode_width_values(streams, stream_size, width, start, dst);
}

/// Decodes `validity.ones_count` values from value `start` of `streams` (as
/// [`decode_byte_stream_split_width`] reads them) into the rows of `dst`, `width` bytes
/// each, whose bit in `validity` is `1`: each run of valid rows straight from the
/// streams. Null rows' bytes in `dst` are left as they are.
///
/// # Panics
///
/// Panics if `width` is `0`, if `streams` or `dst` is not a whole number of values, if
/// the valid values run past the end of the streams, or if `validity` is shorter than the
/// rows.
pub(crate) fn spread_byte_stream_split_width(
    streams: &[u8],
    width: usize,
    start: usize,
    validity: BitMaskSlice<'_>,
    dst: &mut [u8],
) {
    let valid_count = validity.ones_count as usize;
    let stream_size = check_width_streams(streams, width, start, valid_count);
    assert!(dst.len().is_multiple_of(width));
    let row_count = dst.len() / width;
    assert!((validity.bit_offset + row_count).div_ceil(8) <= validity.bytes.len());
    let decoded = for_each_set_run(
        validity.bytes,
        validity.bit_offset,
        row_count,
        |dense, row, count| {
            let rows = &mut dst[row * width..(row + count) * width];
            decode_width_values(streams, stream_size, width, start + dense, rows);
        },
    );
    debug_assert_eq!(decoded, valid_count);
}

/// Checks that `streams` holds `width`-byte values and that `value_count` values from
/// value `start` are in it, and returns the size of each stream.
fn check_width_streams(streams: &[u8], width: usize, start: usize, value_count: usize) -> usize {
    assert_ne!(width, 0);
    assert!(streams.len().is_multiple_of(width));
    let stream_size = streams.len() / width;
    assert!(start <= stream_size);
    assert!(value_count <= stream_size - start);
    stream_size
}

/// Number of `width`-byte values decoded per block such that `values_per_block * width`
/// fits within `max_bytes`, preventing `usize` overflow on 32-bit targets for widths
/// `>= 1 << 26` (64 MiB) or on 64-bit targets for widths `>= 1 << 58`.
#[inline]
const fn width_block_value_count(width: usize, max_bytes: usize) -> usize {
    debug_assert!(width > 0);
    debug_assert!(width <= max_bytes);
    let fit = max_bytes / width;
    if fit < WIDTH_BLOCK_VALUE_COUNT {
        fit
    } else {
        WIDTH_BLOCK_VALUE_COUNT
    }
}

/// Decodes the `dst.len() / width` values from value `start` of `streams`, each stream
/// `stream_size` bytes, into `dst`, a block of values at a time and one stream at a time
/// within a block: a contiguous read and a strided write per stream.
///
/// Width `12` (12-byte `FIXED_LEN_BYTE_ARRAY` / `INTERVAL` / `DECIMAL`) routes through
/// the vectorized two-stage word-interleaving kernel [`decode_byte_stream_split`].
fn decode_width_values(
    streams: &[u8],
    stream_size: usize,
    width: usize,
    start: usize,
    dst: &mut [u8],
) {
    if width == 12 {
        debug_assert_eq!(dst.len() % 12, 0);
        let (values, _) = dst.as_chunks_mut::<12>();
        decode_byte_stream_split::<12>(streams, start, values);
        return;
    }
    let values_per_block = width_block_value_count(width, usize::MAX);
    decode_width_values_blocked(streams, stream_size, width, start, values_per_block, dst);
}

/// Core blocked decode loop parameterized by `values_per_block` so the block byte size
/// and value stride stay in lockstep when `values_per_block < WIDTH_BLOCK_VALUE_COUNT`.
#[inline]
fn decode_width_values_blocked(
    streams: &[u8],
    stream_size: usize,
    width: usize,
    start: usize,
    values_per_block: usize,
    dst: &mut [u8],
) {
    debug_assert!(width > 0);
    debug_assert!(values_per_block > 0);
    let block_size = values_per_block * width;
    // Bounded: every pass decodes at least one value (`values_per_block >= 1`, `width >= 1`).
    for (block_index, block) in dst.chunks_mut(block_size).enumerate() {
        let block_start = start + block_index * values_per_block;
        let count = block.len() / width;
        for byte in 0..width {
            let stream = &streams[byte * stream_size + block_start..][..count];
            let outputs = block[byte..].iter_mut().step_by(width);
            for (output, &input) in outputs.zip(stream) {
                *output = input;
            }
        }
    }
}

/// Evaluates `op` directly over `count` values starting at `start` of `streams`,
/// combining the result into `selection` in place with bitwise AND.
///
/// Compares byte planes from MSB to LSB in 64-value (one cache-line per plane) blocks,
/// skipping all-zero selection blocks in `O(1)` and short-circuiting as soon as every
/// active lane is decided without touching lower byte streams.
///
/// # Panics
///
/// Panics if `streams` is not a whole number of values of `op`'s width, or if
/// `start + count` exceeds the stream length.
pub(crate) fn eval_byte_stream_split(
    streams: &[u8],
    start: usize,
    op: NumericCompareOp,
    selection: BitsMut<'_>,
    count: u32,
) {
    if count == 0 {
        return;
    }
    match op {
        NumericCompareOp::Int32(op) => eval_split::<4, i32, SignedPlane>(
            streams,
            start,
            op,
            int_key_outcome(op, |v| (v.cast_unsigned() ^ 0x8000_0000).to_le_bytes()),
            selection,
            count,
        ),
        NumericCompareOp::UInt32(op) => eval_split::<4, u32, UnsignedPlane>(
            streams,
            start,
            op,
            int_key_outcome(op, u32::to_le_bytes),
            selection,
            count,
        ),
        NumericCompareOp::Int64(op) => eval_split::<8, i64, SignedPlane>(
            streams,
            start,
            op,
            int_key_outcome(op, |v| {
                (v.cast_unsigned() ^ 0x8000_0000_0000_0000).to_le_bytes()
            }),
            selection,
            count,
        ),
        NumericCompareOp::UInt64(op) => eval_split::<8, u64, UnsignedPlane>(
            streams,
            start,
            op,
            int_key_outcome(op, u64::to_le_bytes),
            selection,
            count,
        ),
        NumericCompareOp::Float(op) => {
            eval_split::<4, f32, FloatPlane>(
                streams,
                start,
                op,
                float_key_outcome(op),
                selection,
                count,
            );
        }
        NumericCompareOp::Double(op) => {
            eval_split::<8, f64, FloatPlane>(
                streams,
                start,
                op,
                float_key_outcome(op),
                selection,
                count,
            );
        }
        NumericCompareOp::FloatTotal(op) => {
            let op = op.map(TotalF32);
            eval_split::<4, TotalF32, FloatTotalPlane>(
                streams,
                start,
                op,
                int_key_outcome(op, |v| v.0.order_key()),
                selection,
                count,
            );
        }
        NumericCompareOp::DoubleTotal(op) => {
            let op = op.map(TotalF64);
            eval_split::<8, TotalF64, FloatTotalPlane>(
                streams,
                start,
                op,
                int_key_outcome(op, |v| v.0.order_key()),
                selection,
                count,
            );
        }
    }
}

/// Top-level outcome of planning a `BYTE_STREAM_SPLIT` comparison: degenerate `AllTrue` /
/// `AllFalse` short-circuits are handled before entering SIMD loops so [`KeyPlan`] only
/// carries active byte-plane comparisons.
#[derive(Clone, Copy)]
enum KeyOutcome<const W: usize> {
    AllTrue,
    AllFalse,
    Active(KeyPlan<W>),
}

/// Active order-preserving byte-plane comparison plan for `W`-byte values (`le_bytes`,
/// MSB at `W - 1`).
#[derive(Clone, Copy)]
enum KeyPlan<const W: usize> {
    Eq([u8; W]),
    NotEq([u8; W]),
    Lt([u8; W]),
    LtEq([u8; W]),
    Gt([u8; W]),
    GtEq([u8; W]),
    Between { low: [u8; W], high: [u8; W] },
    NotBetween { low: [u8; W], high: [u8; W] },
}

fn int_key_outcome<const W: usize, T: Copy + Ord>(
    op: ScalarCompareOp<T>,
    to_key: impl Fn(T) -> [u8; W],
) -> KeyOutcome<W> {
    match op {
        ScalarCompareOp::Eq(v) => KeyOutcome::Active(KeyPlan::Eq(to_key(v))),
        ScalarCompareOp::NotEq(v) => KeyOutcome::Active(KeyPlan::NotEq(to_key(v))),
        ScalarCompareOp::Lt(v) => KeyOutcome::Active(KeyPlan::Lt(to_key(v))),
        ScalarCompareOp::LtEq(v) => KeyOutcome::Active(KeyPlan::LtEq(to_key(v))),
        ScalarCompareOp::Gt(v) => KeyOutcome::Active(KeyPlan::Gt(to_key(v))),
        ScalarCompareOp::GtEq(v) => KeyOutcome::Active(KeyPlan::GtEq(to_key(v))),
        ScalarCompareOp::Between { low, high } => {
            if low > high {
                KeyOutcome::AllFalse
            } else {
                KeyOutcome::Active(KeyPlan::Between {
                    low: to_key(low),
                    high: to_key(high),
                })
            }
        }
    }
}

trait SplitFloat<const W: usize>: SplitScalar<W> {
    fn is_nan_val(self) -> bool;
    fn is_zero_val(self) -> bool;
    fn order_key(self) -> [u8; W];
    fn neg_zero_key() -> [u8; W];
    fn pos_zero_key() -> [u8; W];
}

impl SplitFloat<4> for f32 {
    #[inline]
    fn is_nan_val(self) -> bool {
        self.is_nan()
    }

    #[inline]
    fn is_zero_val(self) -> bool {
        self == 0.0
    }

    #[inline]
    fn order_key(self) -> [u8; 4] {
        let bits = self.to_bits();
        let mask = (bits.cast_signed() >> 31).cast_unsigned() | 0x8000_0000;
        (bits ^ mask).to_le_bytes()
    }

    #[inline]
    fn neg_zero_key() -> [u8; 4] {
        (-0.0_f32).order_key()
    }

    #[inline]
    fn pos_zero_key() -> [u8; 4] {
        0.0_f32.order_key()
    }
}

impl SplitFloat<8> for f64 {
    #[inline]
    fn is_nan_val(self) -> bool {
        self.is_nan()
    }

    #[inline]
    fn is_zero_val(self) -> bool {
        self == 0.0
    }

    #[inline]
    fn order_key(self) -> [u8; 8] {
        let bits = self.to_bits();
        let mask = (bits.cast_signed() >> 63).cast_unsigned() | 0x8000_0000_0000_0000;
        (bits ^ mask).to_le_bytes()
    }

    #[inline]
    fn neg_zero_key() -> [u8; 8] {
        (-0.0_f64).order_key()
    }

    #[inline]
    fn pos_zero_key() -> [u8; 8] {
        0.0_f64.order_key()
    }
}

fn float_key_outcome<const W: usize, T: SplitFloat<W>>(op: ScalarCompareOp<T>) -> KeyOutcome<W> {
    let neg_zero = T::neg_zero_key();
    let pos_zero = T::pos_zero_key();
    match op {
        ScalarCompareOp::Eq(v) if v.is_nan_val() => KeyOutcome::AllFalse,
        ScalarCompareOp::NotEq(v) if v.is_nan_val() => KeyOutcome::AllTrue,
        ScalarCompareOp::Lt(v)
        | ScalarCompareOp::LtEq(v)
        | ScalarCompareOp::Gt(v)
        | ScalarCompareOp::GtEq(v)
            if v.is_nan_val() =>
        {
            KeyOutcome::AllFalse
        }
        ScalarCompareOp::Eq(v) if v.is_zero_val() => KeyOutcome::Active(KeyPlan::Between {
            low: neg_zero,
            high: pos_zero,
        }),
        ScalarCompareOp::NotEq(v) if v.is_zero_val() => KeyOutcome::Active(KeyPlan::NotBetween {
            low: neg_zero,
            high: pos_zero,
        }),
        ScalarCompareOp::Eq(v) => KeyOutcome::Active(KeyPlan::Eq(v.order_key())),
        ScalarCompareOp::NotEq(v) => KeyOutcome::Active(KeyPlan::NotEq(v.order_key())),
        ScalarCompareOp::Lt(v) => KeyOutcome::Active(KeyPlan::Lt(if v.is_zero_val() {
            neg_zero
        } else {
            v.order_key()
        })),
        ScalarCompareOp::LtEq(v) => KeyOutcome::Active(KeyPlan::LtEq(if v.is_zero_val() {
            pos_zero
        } else {
            v.order_key()
        })),
        ScalarCompareOp::Gt(v) => KeyOutcome::Active(KeyPlan::Gt(if v.is_zero_val() {
            pos_zero
        } else {
            v.order_key()
        })),
        ScalarCompareOp::GtEq(v) => KeyOutcome::Active(KeyPlan::GtEq(if v.is_zero_val() {
            neg_zero
        } else {
            v.order_key()
        })),
        ScalarCompareOp::Between { low, high } => {
            if low.is_nan_val() || high.is_nan_val() || low > high {
                KeyOutcome::AllFalse
            } else {
                KeyOutcome::Active(KeyPlan::Between {
                    low: if low.is_zero_val() {
                        neg_zero
                    } else {
                        low.order_key()
                    },
                    high: if high.is_zero_val() {
                        pos_zero
                    } else {
                        high.order_key()
                    },
                })
            }
        }
    }
}

/// Scalar type reconstructible from `W` little-endian split bytes.
trait SplitScalar<const W: usize>: Copy + PartialOrd {
    fn from_le_bytes(bytes: [u8; W]) -> Self;
}

impl SplitScalar<4> for i32 {
    #[inline(always)]
    fn from_le_bytes(bytes: [u8; 4]) -> Self {
        Self::from_le_bytes(bytes)
    }
}

impl SplitScalar<4> for u32 {
    #[inline(always)]
    fn from_le_bytes(bytes: [u8; 4]) -> Self {
        Self::from_le_bytes(bytes)
    }
}

impl SplitScalar<8> for i64 {
    #[inline(always)]
    fn from_le_bytes(bytes: [u8; 8]) -> Self {
        Self::from_le_bytes(bytes)
    }
}

impl SplitScalar<8> for u64 {
    #[inline(always)]
    fn from_le_bytes(bytes: [u8; 8]) -> Self {
        Self::from_le_bytes(bytes)
    }
}

impl SplitScalar<4> for f32 {
    #[inline(always)]
    fn from_le_bytes(bytes: [u8; 4]) -> Self {
        Self::from_le_bytes(bytes)
    }
}

impl SplitScalar<8> for f64 {
    #[inline(always)]
    fn from_le_bytes(bytes: [u8; 8]) -> Self {
        Self::from_le_bytes(bytes)
    }
}

/// `f32` wrapper ordered by exact IEEE 754 `totalOrder` (`f32::total_cmp`) for
/// `BYTE_STREAM_SPLIT` scalar prefix/tail evaluation and `int_key_outcome` planning.
#[derive(Clone, Copy)]
struct TotalF32(f32);

impl PartialEq for TotalF32 {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for TotalF32 {}

impl PartialOrd for TotalF32 {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TotalF32 {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl SplitScalar<4> for TotalF32 {
    #[inline(always)]
    fn from_le_bytes(bytes: [u8; 4]) -> Self {
        Self(f32::from_le_bytes(bytes))
    }
}

/// `f64` wrapper ordered by exact IEEE 754 `totalOrder` (`f64::total_cmp`) for
/// `BYTE_STREAM_SPLIT` scalar prefix/tail evaluation and `int_key_outcome` planning.
#[derive(Clone, Copy)]
struct TotalF64(f64);

impl PartialEq for TotalF64 {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for TotalF64 {}

impl PartialOrd for TotalF64 {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TotalF64 {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl SplitScalar<8> for TotalF64 {
    #[inline(always)]
    fn from_le_bytes(bytes: [u8; 8]) -> Self {
        Self(f64::from_le_bytes(bytes))
    }
}

/// Compile-time MSB and lower-plane byte transformation for `BYTE_STREAM_SPLIT` pushdown
/// (`UnsignedPlane`, `SignedPlane`, `FloatPlane`).
trait SplitPlane {
    type Context<S: Simd, B: PlaneBatch<S>>: Copy;
    const IS_FLOAT: bool;

    /// Loads plane `W - 1` (MSB) and returns `(raw_msb, key_msb, context)` where
    /// `context` is carried into [`Self::load_lower`] for tied lanes.
    fn load_msb<S: Simd, B: PlaneBatch<S>>(
        simd: S,
        block: &B::Block,
    ) -> (B, B, Self::Context<S, B>);

    /// Loads a lower byte plane (`0..W - 1`) and maps it into order-key space using
    /// `context` from [`Self::load_msb`].
    fn load_lower<S: Simd, B: PlaneBatch<S>>(
        simd: S,
        block: &B::Block,
        context: Self::Context<S, B>,
    ) -> B;
}

struct UnsignedPlane;

impl SplitPlane for UnsignedPlane {
    type Context<S: Simd, B: PlaneBatch<S>> = ();
    const IS_FLOAT: bool = false;

    #[inline(always)]
    fn load_msb<S: Simd, B: PlaneBatch<S>>(simd: S, block: &B::Block) -> (B, B, ()) {
        let raw = B::load(simd, block);
        (raw, raw, ())
    }

    #[inline(always)]
    fn load_lower<S: Simd, B: PlaneBatch<S>>(simd: S, block: &B::Block, (): ()) -> B {
        B::load(simd, block)
    }
}

struct SignedPlane;

impl SplitPlane for SignedPlane {
    type Context<S: Simd, B: PlaneBatch<S>> = ();
    const IS_FLOAT: bool = false;

    #[inline(always)]
    fn load_msb<S: Simd, B: PlaneBatch<S>>(simd: S, block: &B::Block) -> (B, B, ()) {
        let raw = B::load(simd, block);
        (raw, raw.xor_splat(simd, 0x80), ())
    }

    #[inline(always)]
    fn load_lower<S: Simd, B: PlaneBatch<S>>(simd: S, block: &B::Block, (): ()) -> B {
        B::load(simd, block)
    }
}

struct FloatPlane;

impl SplitPlane for FloatPlane {
    type Context<S: Simd, B: PlaneBatch<S>> = B;
    const IS_FLOAT: bool = true;

    #[inline(always)]
    fn load_msb<S: Simd, B: PlaneBatch<S>>(simd: S, block: &B::Block) -> (B, B, B) {
        let raw = B::load(simd, block);
        let sign_mask = raw.float_sign_mask(simd);
        let key_msb = raw.xor(sign_mask.or_splat(simd, 0x80));
        (raw, key_msb, sign_mask)
    }

    #[inline(always)]
    fn load_lower<S: Simd, B: PlaneBatch<S>>(simd: S, block: &B::Block, context: B) -> B {
        B::load(simd, block).xor(context)
    }
}

/// Float byte-plane transform under IEEE 754 `totalOrder`: uses the exact same bijective
/// MSB/lower-plane order-key mapping as [`FloatPlane`], with `IS_FLOAT = false` so
/// `find_nan_lanes` is skipped completely.
struct FloatTotalPlane;

impl SplitPlane for FloatTotalPlane {
    type Context<S: Simd, B: PlaneBatch<S>> = B;
    const IS_FLOAT: bool = false;

    #[inline(always)]
    fn load_msb<S: Simd, B: PlaneBatch<S>>(simd: S, block: &B::Block) -> (B, B, B) {
        FloatPlane::load_msb(simd, block)
    }

    #[inline(always)]
    fn load_lower<S: Simd, B: PlaneBatch<S>>(simd: S, block: &B::Block, context: B) -> B {
        FloatPlane::load_lower(simd, block, context)
    }
}

/// Evaluates `outcome` over `count` values of `streams` for one `(W, T, P)` specialization.
///
/// Kept out of line (`#[inline(never)]`) so [`eval_byte_stream_split`] stays a tiny
/// 6-way dispatcher rather than inlining all six typed kernels into one function.
#[inline(never)]
fn eval_split<const W: usize, T: SplitScalar<W>, P: SplitPlane>(
    streams: &[u8],
    start: usize,
    op: ScalarCompareOp<T>,
    outcome: KeyOutcome<W>,
    selection: BitsMut<'_>,
    count: u32,
) {
    let total = count as usize;
    let stream_size = check_width_streams(streams, W, start, total);
    assert!((selection.bit_offset + total).div_ceil(8) <= selection.bytes.len());
    let plan = match outcome {
        KeyOutcome::AllTrue => return,
        KeyOutcome::AllFalse => {
            fill_bits_preserving(selection, count, false);
            return;
        }
        KeyOutcome::Active(plan) => plan,
    };
    let lanes: [&[u8]; W] =
        std::array::from_fn(|byte| &streams[byte * stream_size + start..][..total]);
    let BitsMut {
        bytes: sel_bytes,
        bit_offset,
    } = selection;
    let mut done = 0_usize;

    // Align to a byte boundary in `sel_bytes` once so full 64- and 16-value blocks
    // load/store aligned selection words directly.
    let rem_align = bit_offset & 7;
    if rem_align != 0 {
        let align = (8 - rem_align).min(total);
        eval_scalar_span(&lanes, done, align, op, sel_bytes, bit_offset + done);
        done += align;
    }

    let blocks_64 = (total - done) / 64;
    if blocks_64 > 0 {
        let byte_pos = (bit_offset + done) >> 3;
        let aligned_lanes: [&[u8]; W] = std::array::from_fn(|byte| &lanes[byte][done..]);
        let (sel_words, _) = sel_bytes[byte_pos..byte_pos + blocks_64 * 8].as_chunks_mut::<8>();
        match plan {
            KeyPlan::Eq(target) => {
                eval_split_64_eq::<W, P>(&aligned_lanes, target, false, sel_words);
            }
            KeyPlan::NotEq(target) => {
                eval_split_64_eq::<W, P>(&aligned_lanes, target, true, sel_words);
            }
            KeyPlan::Lt(target) => {
                eval_split_64_lt::<W, P>(&aligned_lanes, target, false, sel_words);
            }
            KeyPlan::LtEq(target) => {
                eval_split_64_lt::<W, P>(&aligned_lanes, target, true, sel_words);
            }
            KeyPlan::Gt(target) => {
                eval_split_64_gt::<W, P>(&aligned_lanes, target, false, sel_words);
            }
            KeyPlan::GtEq(target) => {
                eval_split_64_gt::<W, P>(&aligned_lanes, target, true, sel_words);
            }
            KeyPlan::Between { low, high } => {
                eval_split_64_between::<W, P>(&aligned_lanes, low, high, false, sel_words);
            }
            KeyPlan::NotBetween { low, high } => {
                eval_split_64_between::<W, P>(&aligned_lanes, low, high, true, sel_words);
            }
        }
        done += blocks_64 * 64;
    }

    let blocks_16 = (total - done) / 16;
    if blocks_16 > 0 {
        let byte_pos = (bit_offset + done) >> 3;
        let tail_lanes: [&[u8]; W] = std::array::from_fn(|byte| &lanes[byte][done..]);
        let (sel_pairs, _) = sel_bytes[byte_pos..byte_pos + blocks_16 * 2].as_chunks_mut::<2>();
        eval_split_16::<W, P>(&tail_lanes, plan, sel_pairs);
        done += blocks_16 * 16;
    }

    if done < total {
        eval_scalar_span(&lanes, done, total - done, op, sel_bytes, bit_offset + done);
    }
}

#[inline(never)]
fn eval_split_64_eq<const W: usize, P: SplitPlane>(
    lanes: &[&[u8]; W],
    target: [u8; W],
    negate: bool,
    sel_words: &mut [[u8; 8]],
) {
    let block_count = sel_words.len();
    let block_values = block_count * 64;
    let lane_blocks: [&[[u8; 64]]; W] = std::array::from_fn(|byte| {
        let (chunks, _) = lanes[byte][..block_values].as_chunks::<64>();
        chunks
    });
    assert!(lane_blocks.iter().all(|lane| lane.len() == block_count));
    dispatch!(Level::new(), simd => {
        for (block_index, word_bytes) in sel_words.iter_mut().enumerate() {
            let active = u64::from_le_bytes(*word_bytes);
            if active != 0 {
                let matched = eval_batch_eq::<_, W, [u8x16<_>; 4], P>(
                    simd,
                    &lane_blocks,
                    block_index,
                    target,
                    negate,
                    active,
                );
                *word_bytes = (active & matched).to_le_bytes();
            }
        }
    });
}

#[inline(never)]
fn eval_split_64_lt<const W: usize, P: SplitPlane>(
    lanes: &[&[u8]; W],
    target: [u8; W],
    inclusive: bool,
    sel_words: &mut [[u8; 8]],
) {
    let block_count = sel_words.len();
    let block_values = block_count * 64;
    let lane_blocks: [&[[u8; 64]]; W] = std::array::from_fn(|byte| {
        let (chunks, _) = lanes[byte][..block_values].as_chunks::<64>();
        chunks
    });
    assert!(lane_blocks.iter().all(|lane| lane.len() == block_count));
    dispatch!(Level::new(), simd => {
        for (block_index, word_bytes) in sel_words.iter_mut().enumerate() {
            let active = u64::from_le_bytes(*word_bytes);
            if active != 0 {
                let matched = eval_batch_lt::<_, W, [u8x16<_>; 4], P>(
                    simd,
                    lanes,
                    &lane_blocks,
                    block_index,
                    target,
                    inclusive,
                    active,
                );
                *word_bytes = (active & matched).to_le_bytes();
            }
        }
    });
}

#[inline(never)]
fn eval_split_64_gt<const W: usize, P: SplitPlane>(
    lanes: &[&[u8]; W],
    target: [u8; W],
    inclusive: bool,
    sel_words: &mut [[u8; 8]],
) {
    let block_count = sel_words.len();
    let block_values = block_count * 64;
    let lane_blocks: [&[[u8; 64]]; W] = std::array::from_fn(|byte| {
        let (chunks, _) = lanes[byte][..block_values].as_chunks::<64>();
        chunks
    });
    assert!(lane_blocks.iter().all(|lane| lane.len() == block_count));
    dispatch!(Level::new(), simd => {
        for (block_index, word_bytes) in sel_words.iter_mut().enumerate() {
            let active = u64::from_le_bytes(*word_bytes);
            if active != 0 {
                let matched = eval_batch_gt::<_, W, [u8x16<_>; 4], P>(
                    simd,
                    lanes,
                    &lane_blocks,
                    block_index,
                    target,
                    inclusive,
                    active,
                );
                *word_bytes = (active & matched).to_le_bytes();
            }
        }
    });
}

#[inline(never)]
fn eval_split_64_between<const W: usize, P: SplitPlane>(
    lanes: &[&[u8]; W],
    low: [u8; W],
    high: [u8; W],
    negate: bool,
    sel_words: &mut [[u8; 8]],
) {
    let block_count = sel_words.len();
    let block_values = block_count * 64;
    let lane_blocks: [&[[u8; 64]]; W] = std::array::from_fn(|byte| {
        let (chunks, _) = lanes[byte][..block_values].as_chunks::<64>();
        chunks
    });
    assert!(lane_blocks.iter().all(|lane| lane.len() == block_count));
    dispatch!(Level::new(), simd => {
        for (block_index, word_bytes) in sel_words.iter_mut().enumerate() {
            let active = u64::from_le_bytes(*word_bytes);
            if active != 0 {
                let matched = eval_batch_between::<_, W, [u8x16<_>; 4], P>(
                    simd,
                    &lane_blocks,
                    block_index,
                    low,
                    high,
                    negate,
                    active,
                );
                *word_bytes = (active & matched).to_le_bytes();
            }
        }
    });
}

/// Evaluates up to three trailing 16-value SIMD blocks (`< 64` values) out of line so the
/// 16-lane tail never inflates register pressure or code size in the 64-lane hot loops.
#[inline(never)]
fn eval_split_16<const W: usize, P: SplitPlane>(
    lanes: &[&[u8]; W],
    plan: KeyPlan<W>,
    sel_pairs: &mut [[u8; 2]],
) {
    let block_count = sel_pairs.len();
    let block_values = block_count * 16;
    let lane_blocks: [&[[u8; 16]]; W] = std::array::from_fn(|byte| {
        let (chunks, _) = lanes[byte][..block_values].as_chunks::<16>();
        chunks
    });
    assert!(lane_blocks.iter().all(|lane| lane.len() == block_count));
    dispatch!(Level::new(), simd => {
        for (block_index, pair_bytes) in sel_pairs.iter_mut().enumerate() {
            let active = u16::from_le_bytes(*pair_bytes);
            if active != 0 {
                let active_u64 = u64::from(active);
                let matched = match plan {
                    KeyPlan::Eq(target) => eval_batch_eq::<_, W, u8x16<_>, P>(
                        simd,
                        &lane_blocks,
                        block_index,
                        target,
                        false,
                        active_u64,
                    ),
                    KeyPlan::NotEq(target) => eval_batch_eq::<_, W, u8x16<_>, P>(
                        simd,
                        &lane_blocks,
                        block_index,
                        target,
                        true,
                        active_u64,
                    ),
                    KeyPlan::Lt(target) => eval_batch_lt::<_, W, u8x16<_>, P>(
                        simd,
                        lanes,
                        &lane_blocks,
                        block_index,
                        target,
                        false,
                        active_u64,
                    ),
                    KeyPlan::LtEq(target) => eval_batch_lt::<_, W, u8x16<_>, P>(
                        simd,
                        lanes,
                        &lane_blocks,
                        block_index,
                        target,
                        true,
                        active_u64,
                    ),
                    KeyPlan::Gt(target) => eval_batch_gt::<_, W, u8x16<_>, P>(
                        simd,
                        lanes,
                        &lane_blocks,
                        block_index,
                        target,
                        false,
                        active_u64,
                    ),
                    KeyPlan::GtEq(target) => eval_batch_gt::<_, W, u8x16<_>, P>(
                        simd,
                        lanes,
                        &lane_blocks,
                        block_index,
                        target,
                        true,
                        active_u64,
                    ),
                    KeyPlan::Between { low, high } => eval_batch_between::<_, W, u8x16<_>, P>(
                        simd,
                        &lane_blocks,
                        block_index,
                        low,
                        high,
                        false,
                        active_u64,
                    ),
                    KeyPlan::NotBetween { low, high } => eval_batch_between::<_, W, u8x16<_>, P>(
                        simd,
                        &lane_blocks,
                        block_index,
                        low,
                        high,
                        true,
                        active_u64,
                    ),
                };
                *pair_bytes = (active & matched as u16).to_le_bytes();
            }
        }
    });
}

/// Checks each candidate lane in `suspect` (whose raw MSB byte is already known to be
/// `0x7F` for `+NaN` or `0xFF` for `-NaN`, so its top 7 exponent bits are all `1`) and
/// returns a bitmask of lanes that are true IEEE-754 `NaN`s (`exp == all 1s && mantissa != 0`).
///
/// Finite values with `exp` in `0x7F0..=0x7FE` (`f64`) or `0xFE` (`f32`) and `±Inf`
/// return `0` here. Checking `lanes[W - 2]` first resolves finite candidates and quiet
/// `NaN`s in a single byte load without touching lower byte streams.
#[cold]
#[inline(never)]
fn find_nan_lanes<const W: usize>(lanes: &[&[u8]; W], offset: usize, mut suspect: u64) -> u64 {
    const {
        assert!(W == 4 || W == 8);
    }
    // Remaining exponent bits in plane `W - 2`: 4 high bits (`0xF0`) for `f64`,
    // 1 high bit (`0x80`) for `f32`.
    let exp_lo_mask: u8 = if W == 8 { 0xF0 } else { 0x80 };
    let mantissa_hi_mask: u8 = !exp_lo_mask;
    let mut nan_mask = 0_u64;
    while suspect != 0 {
        let lane = suspect.trailing_zeros() as usize;
        let idx = offset + lane;
        let second_msb = lanes[W - 2][idx];
        let is_nan = if (second_msb & exp_lo_mask) != exp_lo_mask {
            false
        } else if (second_msb & mantissa_hi_mask) != 0 {
            true
        } else {
            let mut lower_or = 0_u8;
            for plane in &lanes[..W - 2] {
                lower_or |= plane[idx];
            }
            lower_or != 0
        };
        if is_nan {
            nan_mask |= 1_u64 << lane;
        }
        suspect &= suspect - 1;
    }
    nan_mask
}

/// Evaluates `count` values at `offset` directly against `op`, only reconstructing lanes
/// whose incoming selection bit is `1`. Used for unaligned prefixes and trailing `< 16`
/// tails.
#[inline(never)]
fn eval_scalar_span<const W: usize, T: SplitScalar<W>>(
    lanes: &[&[u8]; W],
    offset: usize,
    count: usize,
    op: ScalarCompareOp<T>,
    sel_bytes: &mut [u8],
    sel_bit_start: usize,
) {
    for i in 0..count {
        let bit = sel_bit_start + i;
        let byte_idx = bit >> 3;
        let mask = 1_u8 << (bit & 7);
        if sel_bytes[byte_idx] & mask == 0 {
            continue;
        }
        let raw: [u8; W] = std::array::from_fn(|plane| lanes[plane][offset + i]);
        if !op.eval(T::from_le_bytes(raw)) {
            sel_bytes[byte_idx] &= !mask;
        }
    }
}

#[inline(always)]
fn load_4_u8x16<S: Simd>(simd: S, block: &[u8; 64]) -> [u8x16<S>; 4] {
    [
        u8x16::from_slice(simd, &block[0..16]),
        u8x16::from_slice(simd, &block[16..32]),
        u8x16::from_slice(simd, &block[32..48]),
        u8x16::from_slice(simd, &block[48..64]),
    ]
}

#[inline(always)]
fn pack_4_masks<S: Simd>(
    m0: mask8x16<S>,
    m1: mask8x16<S>,
    m2: mask8x16<S>,
    m3: mask8x16<S>,
) -> u64 {
    m0.to_bitmask() | (m1.to_bitmask() << 16) | (m2.to_bitmask() << 32) | (m3.to_bitmask() << 48)
}

/// A batch of 64 (`[u8x16<S>; 4]`) or 16 (`u8x16<S>`) byte-plane lanes supporting
/// SIMD byte operations and comparisons into a `u64` bitmask (upper 48 bits zeroed for
/// 16-lane batches).
trait PlaneBatch<S: Simd>: Copy {
    const LANES: usize;
    type Block;
    fn load(simd: S, block: &Self::Block) -> Self;
    fn xor(self, other: Self) -> Self;
    fn xor_splat(self, simd: S, byte: u8) -> Self;
    fn or_splat(self, simd: S, byte: u8) -> Self;
    fn float_sign_mask(self, simd: S) -> Self;
    fn cmp_eq(self, simd: S, target: u8) -> u64;
    fn cmp_lt_eq(self, simd: S, target: u8) -> (u64, u64);
    fn cmp_gt_eq(self, simd: S, target: u8) -> (u64, u64);
}

impl<S: Simd> PlaneBatch<S> for [u8x16<S>; 4] {
    const LANES: usize = 64;
    type Block = [u8; 64];

    #[inline(always)]
    fn load(simd: S, block: &[u8; 64]) -> Self {
        load_4_u8x16(simd, block)
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        [
            self[0] ^ other[0],
            self[1] ^ other[1],
            self[2] ^ other[2],
            self[3] ^ other[3],
        ]
    }

    #[inline(always)]
    fn xor_splat(self, simd: S, byte: u8) -> Self {
        let mask = u8x16::splat(simd, byte);
        self.map(|v| v ^ mask)
    }

    #[inline(always)]
    fn or_splat(self, simd: S, byte: u8) -> Self {
        let mask = u8x16::splat(simd, byte);
        self.map(|v| v | mask)
    }

    #[inline(always)]
    fn float_sign_mask(self, simd: S) -> Self {
        let sign_bit = u8x16::splat(simd, 0x80);
        let all = u8x16::splat(simd, 0xFF);
        let zero = u8x16::splat(simd, 0x00);
        self.map(|v| v.simd_ge(sign_bit).select(all, zero))
    }

    #[inline(always)]
    fn cmp_eq(self, simd: S, target: u8) -> u64 {
        let t = u8x16::splat(simd, target);
        pack_4_masks(
            self[0].simd_eq(t),
            self[1].simd_eq(t),
            self[2].simd_eq(t),
            self[3].simd_eq(t),
        )
    }

    #[inline(always)]
    fn cmp_lt_eq(self, simd: S, target: u8) -> (u64, u64) {
        let t = u8x16::splat(simd, target);
        let lt = pack_4_masks(
            self[0].simd_lt(t),
            self[1].simd_lt(t),
            self[2].simd_lt(t),
            self[3].simd_lt(t),
        );
        let eq = pack_4_masks(
            self[0].simd_eq(t),
            self[1].simd_eq(t),
            self[2].simd_eq(t),
            self[3].simd_eq(t),
        );
        (lt, eq)
    }

    #[inline(always)]
    fn cmp_gt_eq(self, simd: S, target: u8) -> (u64, u64) {
        let t = u8x16::splat(simd, target);
        let gt = pack_4_masks(
            self[0].simd_gt(t),
            self[1].simd_gt(t),
            self[2].simd_gt(t),
            self[3].simd_gt(t),
        );
        let eq = pack_4_masks(
            self[0].simd_eq(t),
            self[1].simd_eq(t),
            self[2].simd_eq(t),
            self[3].simd_eq(t),
        );
        (gt, eq)
    }
}

impl<S: Simd> PlaneBatch<S> for u8x16<S> {
    const LANES: usize = 16;
    type Block = [u8; 16];

    #[inline(always)]
    fn load(simd: S, block: &[u8; 16]) -> Self {
        Self::from_slice(simd, block)
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        self ^ other
    }

    #[inline(always)]
    fn xor_splat(self, simd: S, byte: u8) -> Self {
        self ^ Self::splat(simd, byte)
    }

    #[inline(always)]
    fn or_splat(self, simd: S, byte: u8) -> Self {
        self | Self::splat(simd, byte)
    }

    #[inline(always)]
    fn float_sign_mask(self, simd: S) -> Self {
        self.simd_ge(Self::splat(simd, 0x80))
            .select(Self::splat(simd, 0xFF), Self::splat(simd, 0x00))
    }

    #[inline(always)]
    fn cmp_eq(self, simd: S, target: u8) -> u64 {
        self.simd_eq(Self::splat(simd, target)).to_bitmask()
    }

    #[inline(always)]
    fn cmp_lt_eq(self, simd: S, target: u8) -> (u64, u64) {
        let t = Self::splat(simd, target);
        (self.simd_lt(t).to_bitmask(), self.simd_eq(t).to_bitmask())
    }

    #[inline(always)]
    fn cmp_gt_eq(self, simd: S, target: u8) -> (u64, u64) {
        let t = Self::splat(simd, target);
        (self.simd_gt(t).to_bitmask(), self.simd_eq(t).to_bitmask())
    }
}

/// Evaluates `Eq` (`negate = false`) or `NotEq` (`negate = true`) over a 64- or 16-lane
/// batch of order-preserving key bytes.
///
/// For floats, `float_key_outcome` guarantees `target` is non-NaN and routes `±0.0` through
/// `Between`/`NotBetween`, so every `NaN` key disagrees with `target` and already produces
/// the exact IEEE-754 result without a NaN slow path.
#[inline(always)]
fn eval_batch_eq<S: Simd, const W: usize, B: PlaneBatch<S>, P: SplitPlane>(
    simd: S,
    lane_blocks: &[&[B::Block]; W],
    block_index: usize,
    target: [u8; W],
    negate: bool,
    active: u64,
) -> u64 {
    let (_raw_msb, key_msb, context) = P::load_msb::<S, B>(simd, &lane_blocks[W - 1][block_index]);
    let mut undecided = active & key_msb.cmp_eq(simd, target[W - 1]);
    if undecided != 0 {
        for plane in (0..W - 1).rev() {
            let key = P::load_lower::<S, B>(simd, &lane_blocks[plane][block_index], context);
            undecided &= key.cmp_eq(simd, target[plane]);
            if undecided == 0 {
                break;
            }
        }
    }
    if negate {
        active & !undecided
    } else {
        undecided
    }
}

/// Evaluates `Lt` (`inclusive = false`) or `LtEq` (`inclusive = true`) over a 64- or
/// 16-lane batch of order-preserving key bytes.
///
/// For floats, every finite value (including `±0.0` and subnormals), `±Inf`, and `+NaN`
/// produces the exact IEEE-754 result directly; only `-NaN` (raw MSB `0xFF`, which sorts
/// below `-Inf`) can falsely match and is cleared via [`find_nan_lanes`].
#[inline(always)]
fn eval_batch_lt<S: Simd, const W: usize, B: PlaneBatch<S>, P: SplitPlane>(
    simd: S,
    lanes: &[&[u8]; W],
    lane_blocks: &[&[B::Block]; W],
    block_index: usize,
    target: [u8; W],
    inclusive: bool,
    active: u64,
) -> u64 {
    let (raw_msb, key_msb, context) = P::load_msb::<S, B>(simd, &lane_blocks[W - 1][block_index]);
    // Compute the 64-bit `-NaN` candidate mask while `raw_msb` is live so `raw_msb` frees
    // its SIMD registers before the lower-plane loop.
    let nan_cand = if P::IS_FLOAT {
        raw_msb.cmp_eq(simd, 0xFF)
    } else {
        0
    };
    let (msb_lt, msb_eq) = key_msb.cmp_lt_eq(simd, target[W - 1]);
    let mut matched = active & msb_lt;
    let mut undecided = active & msb_eq;
    if undecided != 0 {
        for plane in (0..W - 1).rev() {
            let key = P::load_lower::<S, B>(simd, &lane_blocks[plane][block_index], context);
            let (plane_lt, plane_eq) = key.cmp_lt_eq(simd, target[plane]);
            matched |= undecided & plane_lt;
            undecided &= plane_eq;
            if undecided == 0 {
                break;
            }
        }
        if inclusive {
            matched |= undecided;
        }
    }
    if P::IS_FLOAT {
        let suspect = matched & nan_cand;
        if suspect != 0 {
            matched &= !find_nan_lanes::<W>(lanes, block_index * B::LANES, suspect);
        }
    }
    matched
}

/// Evaluates `Gt` (`inclusive = false`) or `GtEq` (`inclusive = true`) over a 64- or
/// 16-lane batch of order-preserving key bytes.
///
/// For floats, every finite value (including `±0.0` and subnormals), `±Inf`, and `-NaN`
/// produces the exact IEEE-754 result directly; only `+NaN` (raw MSB `0x7F`, which sorts
/// above `+Inf`) can falsely match and is cleared via [`find_nan_lanes`].
#[inline(always)]
fn eval_batch_gt<S: Simd, const W: usize, B: PlaneBatch<S>, P: SplitPlane>(
    simd: S,
    lanes: &[&[u8]; W],
    lane_blocks: &[&[B::Block]; W],
    block_index: usize,
    target: [u8; W],
    inclusive: bool,
    active: u64,
) -> u64 {
    let (raw_msb, key_msb, context) = P::load_msb::<S, B>(simd, &lane_blocks[W - 1][block_index]);
    // Compute the 64-bit `+NaN` candidate mask while `raw_msb` is live so `raw_msb` frees
    // its SIMD registers before the lower-plane loop.
    let nan_cand = if P::IS_FLOAT {
        raw_msb.cmp_eq(simd, 0x7F)
    } else {
        0
    };
    let (msb_gt, msb_eq) = key_msb.cmp_gt_eq(simd, target[W - 1]);
    let mut matched = active & msb_gt;
    let mut undecided = active & msb_eq;
    if undecided != 0 {
        for plane in (0..W - 1).rev() {
            let key = P::load_lower::<S, B>(simd, &lane_blocks[plane][block_index], context);
            let (plane_gt, plane_eq) = key.cmp_gt_eq(simd, target[plane]);
            matched |= undecided & plane_gt;
            undecided &= plane_eq;
            if undecided == 0 {
                break;
            }
        }
        if inclusive {
            matched |= undecided;
        }
    }
    if P::IS_FLOAT {
        let suspect = matched & nan_cand;
        if suspect != 0 {
            matched &= !find_nan_lanes::<W>(lanes, block_index * B::LANES, suspect);
        }
    }
    matched
}

/// Evaluates `Between` (`negate = false`) or `NotBetween` (`negate = true`) over a 64- or
/// 16-lane batch of order-preserving key bytes.
///
/// For floats, `float_key_outcome` guarantees `low` and `high` are non-NaN in `[-Inf, +Inf]`,
/// so `-NaN < key(-Inf) <= low` and `+NaN > key(+Inf) >= high` always fall outside the
/// range and already produce the exact IEEE-754 result without a NaN slow path.
#[inline(always)]
fn eval_batch_between<S: Simd, const W: usize, B: PlaneBatch<S>, P: SplitPlane>(
    simd: S,
    lane_blocks: &[&[B::Block]; W],
    block_index: usize,
    low: [u8; W],
    high: [u8; W],
    negate: bool,
    active: u64,
) -> u64 {
    let (_raw_msb, key_msb, context) = P::load_msb::<S, B>(simd, &lane_blocks[W - 1][block_index]);
    let mut alive = active;
    let (msb_lt_lo, msb_eq_lo) = key_msb.cmp_lt_eq(simd, low[W - 1]);
    alive &= !(active & msb_lt_lo);
    let mut tie_lo = active & msb_eq_lo;
    let (msb_gt_hi, msb_eq_hi) = key_msb.cmp_gt_eq(simd, high[W - 1]);
    alive &= !(active & msb_gt_hi);
    let mut tie_hi = active & msb_eq_hi;
    tie_lo &= alive;
    tie_hi &= alive;
    if (tie_lo | tie_hi) != 0 {
        for plane in (0..W - 1).rev() {
            let vals = P::load_lower::<S, B>(simd, &lane_blocks[plane][block_index], context);
            if tie_lo != 0 {
                let (plane_lt_lo, plane_eq_lo) = vals.cmp_lt_eq(simd, low[plane]);
                alive &= !(tie_lo & plane_lt_lo);
                tie_lo &= plane_eq_lo;
            }
            if tie_hi != 0 {
                let (plane_gt_hi, plane_eq_hi) = vals.cmp_gt_eq(simd, high[plane]);
                alive &= !(tie_hi & plane_gt_hi);
                tie_hi &= plane_eq_hi;
            }
            tie_lo &= alive;
            tie_hi &= alive;
            if (tie_lo | tie_hi) == 0 {
                break;
            }
        }
    }
    if negate { active & !alive } else { alive }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::count_ones_bits;

    /// `count` values of `width` bytes split into streams, from a seed.
    fn split(values: &[u8], width: usize) -> Vec<u8> {
        let count = values.len() / width;
        let mut streams = vec![0_u8; values.len()];
        for (index, value) in values.chunks_exact(width).enumerate() {
            for (byte, &input) in value.iter().enumerate() {
                streams[byte * count + index] = input;
            }
        }
        streams
    }

    /// What decoding value after value, byte after byte, gives.
    fn reference(streams: &[u8], width: usize, start: usize, count: usize) -> Vec<u8> {
        let stream_size = streams.len() / width;
        (start..start + count)
            .flat_map(|index| (0..width).map(move |byte| streams[byte * stream_size + index]))
            .collect()
    }

    fn values(count: usize, width: usize, seed: u8) -> Vec<u8> {
        (0..count * width)
            .map(|index| u8::try_from(index % 251).unwrap().wrapping_mul(seed) ^ 0x5A)
            .collect()
    }

    fn decode_with(width: usize, streams: &[u8], start: usize, dst: &mut [u8]) {
        match width {
            2 => decode_byte_stream_split::<2>(streams, start, dst.as_chunks_mut().0),
            4 => decode_byte_stream_split::<4>(streams, start, dst.as_chunks_mut().0),
            8 => decode_byte_stream_split::<8>(streams, start, dst.as_chunks_mut().0),
            12 => decode_byte_stream_split::<12>(streams, start, dst.as_chunks_mut().0),
            16 => decode_byte_stream_split::<16>(streams, start, dst.as_chunks_mut().0),
            _ => decode_byte_stream_split_width(streams, width, start, dst),
        }
    }

    fn check(width: usize, value_count: usize, start: usize, count: usize) {
        let written = values(value_count, width, 37);
        let streams = split(&written, width);
        let expected = reference(&streams, width, start, count);
        assert_eq!(expected, written[start * width..(start + count) * width]);
        let mut dst = vec![0xCC_u8; count * width];
        decode_with(width, &streams, start, &mut dst);
        assert_eq!(
            dst, expected,
            "width {width}, {value_count} values, {start}+{count}"
        );
        // The run-time-width kernel agrees at the constant widths too.
        let mut dst_width = vec![0xCC_u8; count * width];
        decode_byte_stream_split_width(&streams, width, start, &mut dst_width);
        assert_eq!(dst_width, expected, "width {width} at run time");
    }

    #[test]
    fn decoding_matches_a_value_by_value_reference_at_every_alignment() {
        for width in 1..=33 {
            for value_count in [0, 1, 7, 64, 65, 200] {
                for start in [0, 1, 3, 63, 64, value_count / 2, value_count] {
                    if start > value_count {
                        continue;
                    }
                    for count in [0, 1, 2, 9, 63, 64, 65, value_count - start] {
                        if count <= value_count - start {
                            check(width, value_count, start, count);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn width_block_value_count_prevents_large_width_overflow() {
        // Simulate a 32-bit `usize::MAX`: `64 * (1 << 26) == 2^32`, which would overflow
        // `u32` (wrapping to `0` and panicking in `chunks_mut(0)`).
        let max_32 = u32::MAX as usize;
        assert_eq!(width_block_value_count(1, max_32), WIDTH_BLOCK_VALUE_COUNT);
        assert_eq!(
            width_block_value_count((1 << 26) - 1, max_32),
            WIDTH_BLOCK_VALUE_COUNT
        );
        for width in [
            1_usize << 26,
            (1_usize << 26) + 1,
            1_usize << 27,
            1_usize << 31,
            max_32,
        ] {
            let values_per_block = width_block_value_count(width, max_32);
            assert!(values_per_block >= 1);
            assert!(values_per_block < WIDTH_BLOCK_VALUE_COUNT);
            let block_size = values_per_block
                .checked_mul(width)
                .expect("block size must fit in usize");
            assert!(block_size <= max_32);
        }
        assert_eq!(width_block_value_count(1_usize << 26, max_32), 63);
        assert_eq!(width_block_value_count(max_32, max_32), 1);

        // Native `usize::MAX` boundary: `1 << (usize::BITS - 6)` wraps `64 * width` to 0.
        let wrap_boundary = 1_usize << (usize::BITS - 6);
        assert_eq!(width_block_value_count(wrap_boundary, usize::MAX), 63);
        assert_eq!(width_block_value_count(usize::MAX, usize::MAX), 1);

        // End-to-end zero-value decode with overflow-inducing widths must not panic.
        let mut empty_dst = [];
        decode_byte_stream_split_width(&[], wrap_boundary, 0, &mut empty_dst);
        decode_byte_stream_split_width(&[], usize::MAX, 0, &mut empty_dst);

        // Multi-block decode with `values_per_block < WIDTH_BLOCK_VALUE_COUNT` must
        // advance `block_start` by `values_per_block`, not `WIDTH_BLOCK_VALUE_COUNT`.
        let width = 5;
        let value_count = 15;
        let start = 2;
        let count = 10;
        let written = values(value_count, width, 53);
        let streams = split(&written, width);
        let expected = reference(&streams, width, start, count);
        for values_per_block in [1, 2, 3, 7] {
            let mut dst = vec![0xCC_u8; count * width];
            decode_width_values_blocked(
                &streams,
                value_count,
                width,
                start,
                values_per_block,
                &mut dst,
            );
            assert_eq!(dst, expected, "values_per_block={values_per_block}");
        }
    }

    fn check_spread(
        width: usize,
        validity: &[u8],
        bit_offset: usize,
        row_count: usize,
        start: usize,
    ) {
        let valid_count = count_ones_bits(validity, bit_offset, row_count) as usize;
        let value_count = start + valid_count + 3;
        let streams = split(&values(value_count, width, 11), width);
        let dense = reference(&streams, width, start, valid_count);
        let mut dst = vec![0xCC_u8; row_count * width];
        let window = BitMaskSlice {
            bytes: validity,
            bit_offset,
            ones_count: u32::try_from(valid_count).unwrap(),
        };
        spread_byte_stream_split_width(&streams, width, start, window, &mut dst);
        let mut dense_values = dense.chunks_exact(width);
        for (row, got) in dst.chunks_exact(width).enumerate() {
            let bit = bit_offset + row;
            if (validity[bit >> 3] >> (bit & 7)) & 1 == 1 {
                assert_eq!(Some(got), dense_values.next(), "width {width}, row {row}");
            } else {
                assert!(
                    got.iter().all(|&byte| byte == 0xCC),
                    "null row {row} written"
                );
            }
        }
        assert!(dense_values.next().is_none());
    }

    #[test]
    fn spreading_matches_a_row_by_row_reference() {
        let mut empty_dst = [];
        let empty_validity = BitMaskSlice {
            bytes: &[],
            bit_offset: 0,
            ones_count: 0,
        };
        spread_byte_stream_split_width(&[], 3, 0, empty_validity, &mut empty_dst);

        let all_masks: Vec<u8> = (0_u8..=255).collect();
        let all_ones = vec![0xFF_u8; 40];
        let all_zeros = vec![0x00_u8; 40];
        for validity in [&all_masks, &all_ones, &all_zeros] {
            for width in [1, 2, 3, 12, 16, 33] {
                for bit_offset in [0, 1, 7, 8, 13] {
                    for row_count in [0, 1, 7, 56, 57, 130, 300] {
                        for start in [0, 5] {
                            check_spread(width, validity, bit_offset, row_count, start);
                        }
                    }
                }
            }
        }
    }

    fn eval_reference<const W: usize, T: SplitScalar<W>>(
        values: &[T],
        to_bytes: impl Fn(T) -> [u8; W],
        op: ScalarCompareOp<T>,
        split_op: NumericCompareOp,
        bit_offset: usize,
        start: usize,
        count: usize,
    ) {
        let mut raw = Vec::with_capacity(values.len() * W);
        for &v in values {
            raw.extend_from_slice(&to_bytes(v));
        }
        let streams = split(&raw, W);
        let total_bits = bit_offset + count + 9;
        let mut expected = vec![0xAA_u8; total_bits.div_ceil(8)];
        // Alternate incoming selection bits to exercise sparse and dense lanes.
        for i in 0..count {
            let bit = bit_offset + i;
            if i % 5 == 0 {
                expected[bit >> 3] &= !(1_u8 << (bit & 7));
            } else {
                expected[bit >> 3] |= 1_u8 << (bit & 7);
            }
        }
        let mut got = expected.clone();
        for i in 0..count {
            let bit = bit_offset + i;
            let mask = 1_u8 << (bit & 7);
            if expected[bit >> 3] & mask != 0 && !op.eval(values[start + i]) {
                expected[bit >> 3] &= !mask;
            }
        }
        eval_byte_stream_split(
            &streams,
            start,
            split_op,
            BitsMut {
                bytes: &mut got,
                bit_offset,
            },
            u32::try_from(count).unwrap(),
        );
        assert_eq!(
            got, expected,
            "mismatch at bit_offset={bit_offset} start={start} count={count}"
        );
    }

    #[test]
    fn eval_integers_matches_scalar_reference() {
        let i32_vals: Vec<i32> = (0..150_i32)
            .map(|i| match i % 11 {
                0 => i32::MIN,
                1 => i32::MAX,
                2 => 0,
                3 => -1,
                _ => (i - 75).wrapping_mul(1_000_003),
            })
            .collect();
        for op in [
            ScalarCompareOp::Eq(0),
            ScalarCompareOp::NotEq(i32::MIN),
            ScalarCompareOp::Lt(0),
            ScalarCompareOp::LtEq(-1),
            ScalarCompareOp::Gt(100),
            ScalarCompareOp::GtEq(i32::MAX),
            ScalarCompareOp::Between {
                low: -10_000_000,
                high: 10_000_000,
            },
            ScalarCompareOp::Between { low: 10, high: -10 },
        ] {
            for bit_offset in [0, 3, 8] {
                eval_reference(
                    &i32_vals,
                    i32::to_le_bytes,
                    op,
                    NumericCompareOp::Int32(op),
                    bit_offset,
                    5,
                    140,
                );
            }
        }

        let u32_vals: Vec<u32> = i32_vals.iter().map(|&v| v.cast_unsigned()).collect();
        for op in [
            ScalarCompareOp::Eq(0x8000_0000),
            ScalarCompareOp::Lt(0x8000_0000),
            ScalarCompareOp::GtEq(0x7FFF_FFFF),
            ScalarCompareOp::Between {
                low: 0x7FFF_0000,
                high: 0x8000_FFFF,
            },
        ] {
            eval_reference(
                &u32_vals,
                u32::to_le_bytes,
                op,
                NumericCompareOp::UInt32(op),
                1,
                0,
                150,
            );
        }

        let i64_vals: Vec<i64> = i32_vals.iter().map(|&v| i64::from(v) * 1_000_000).collect();
        let op64 = ScalarCompareOp::Between {
            low: -5_000_000_000,
            high: 5_000_000_000,
        };
        eval_reference(
            &i64_vals,
            i64::to_le_bytes,
            op64,
            NumericCompareOp::Int64(op64),
            0,
            3,
            135,
        );
        let u64_vals: Vec<u64> = i64_vals.iter().map(|&v| v.cast_unsigned()).collect();
        let unsigned_64_op = ScalarCompareOp::Gt(0x8000_0000_0000_0000);
        eval_reference(
            &u64_vals,
            u64::to_le_bytes,
            unsigned_64_op,
            NumericCompareOp::UInt64(unsigned_64_op),
            5,
            2,
            141,
        );
    }

    #[test]
    fn eval_floats_handles_signed_zero_nan_inf_and_subnormals() {
        let mut f32_vals: Vec<f32> = (0..140_i16)
            .map(|i| match i {
                0 => -0.0,
                1 => 0.0,
                2 => f32::from_bits(1),           // +min subnormal
                3 => f32::from_bits(0x8000_0001), // -min subnormal
                4 => -1.5,
                5 => 1.5,
                65 => f32::NAN,
                66 => f32::INFINITY,
                67 => f32::NEG_INFINITY,
                _ => (f32::from(i) - 70.0) * 0.25,
            })
            .collect();
        for op in [
            ScalarCompareOp::Eq(0.0),
            ScalarCompareOp::Eq(-0.0),
            ScalarCompareOp::NotEq(0.0),
            ScalarCompareOp::Lt(0.0),
            ScalarCompareOp::LtEq(0.0),
            ScalarCompareOp::Gt(0.0),
            ScalarCompareOp::GtEq(0.0),
            ScalarCompareOp::Eq(f32::NAN),
            ScalarCompareOp::NotEq(f32::NAN),
            ScalarCompareOp::Lt(f32::NAN),
            ScalarCompareOp::Between {
                low: -0.0,
                high: 0.0,
            },
            ScalarCompareOp::Between {
                low: -1.5,
                high: 1.5,
            },
            ScalarCompareOp::Between {
                low: 2.0,
                high: -2.0,
            },
        ] {
            for bit_offset in [0, 3] {
                eval_reference(
                    &f32_vals,
                    f32::to_le_bytes,
                    op,
                    NumericCompareOp::Float(op),
                    bit_offset,
                    0,
                    f32_vals.len(),
                );
            }
        }

        // Also test finite-only float blocks (no NaN/Inf fallback triggered) with -0.0/+0.0.
        f32_vals[65] = 0.0;
        f32_vals[66] = -0.0;
        f32_vals[67] = 42.0;
        for op in [
            ScalarCompareOp::Eq(0.0),
            ScalarCompareOp::NotEq(0.0),
            ScalarCompareOp::Lt(0.0),
            ScalarCompareOp::LtEq(0.0),
            ScalarCompareOp::Gt(0.0),
            ScalarCompareOp::GtEq(0.0),
            ScalarCompareOp::Between {
                low: -0.0,
                high: 0.0,
            },
        ] {
            eval_reference(
                &f32_vals,
                f32::to_le_bytes,
                op,
                NumericCompareOp::Float(op),
                0,
                0,
                f32_vals.len(),
            );
        }

        let f64_vals: Vec<f64> = f32_vals.iter().map(|&v| f64::from(v)).collect();
        for op in [
            ScalarCompareOp::Eq(0.0),
            ScalarCompareOp::GtEq(0.0),
            ScalarCompareOp::Lt(0.0),
            ScalarCompareOp::Between {
                low: -1.5,
                high: 1.5,
            },
        ] {
            eval_reference(
                &f64_vals,
                f64::to_le_bytes,
                op,
                NumericCompareOp::Double(op),
                2,
                1,
                f64_vals.len() - 1,
            );
        }
    }

    const F32_IEEE754_EDGES: [f32; 22] = [
        f32::from_bits(0xFFFF_FFFF), // -NaN (max payload)
        f32::from_bits(0xFFC0_0000), // -NaN (quiet)
        f32::from_bits(0xFF80_0001), // -NaN (min signaling payload in plane 0)
        f32::NEG_INFINITY,
        -f32::MAX,
        f32::from_bits(0xFF00_0000), // negative finite with MSB == 0xFF
        -1.0,
        -f32::MIN_POSITIVE,
        f32::from_bits(0x807F_FFFF), // -max subnormal
        f32::from_bits(0x8000_0001), // -min subnormal
        -0.0,
        0.0,
        f32::from_bits(0x0000_0001), // +min subnormal
        f32::from_bits(0x007F_FFFF), // +max subnormal
        f32::MIN_POSITIVE,
        1.0,
        f32::from_bits(0x7F00_0000), // positive finite with MSB == 0x7F
        f32::MAX,
        f32::INFINITY,
        f32::from_bits(0x7F80_0001), // +NaN (min signaling payload in plane 0)
        f32::from_bits(0x7FC0_0000), // +NaN (quiet)
        f32::from_bits(0x7FFF_FFFF), // +NaN (max payload)
    ];

    const F64_IEEE754_EDGES: [f64; 22] = [
        f64::from_bits(0xFFFF_FFFF_FFFF_FFFF), // -NaN (max payload)
        f64::from_bits(0xFFF8_0000_0000_0000), // -NaN (quiet)
        f64::from_bits(0xFFF0_0000_0000_0001), // -NaN (min signaling payload in plane 0)
        f64::NEG_INFINITY,
        -f64::MAX,
        f64::from_bits(0xFF00_0000_0000_0000), // negative finite with MSB == 0xFF
        -1.0,
        -f64::MIN_POSITIVE,
        f64::from_bits(0x800F_FFFF_FFFF_FFFF), // -max subnormal
        f64::from_bits(0x8000_0000_0000_0001), // -min subnormal
        -0.0,
        0.0,
        f64::from_bits(0x0000_0000_0000_0001), // +min subnormal
        f64::from_bits(0x000F_FFFF_FFFF_FFFF), // +max subnormal
        f64::MIN_POSITIVE,
        1.0,
        f64::from_bits(0x7F00_0000_0000_0000), // positive finite with MSB == 0x7F
        f64::MAX,
        f64::INFINITY,
        f64::from_bits(0x7FF0_0000_0000_0001), // +NaN (min signaling payload in plane 0)
        f64::from_bits(0x7FF8_0000_0000_0000), // +NaN (quiet)
        f64::from_bits(0x7FFF_FFFF_FFFF_FFFF), // +NaN (max payload)
    ];

    #[test]
    fn eval_f32_exhaustive_ieee754_edge_cases() {
        // Repeat edges across unaligned prefix, 64-lane blocks, 16-lane blocks, and scalar tail.
        let f32_vals: Vec<f32> = (0..155)
            .map(|i| F32_IEEE754_EDGES[i % F32_IEEE754_EDGES.len()])
            .collect();
        let f32_targets = [
            f32::NEG_INFINITY,
            -f32::MAX,
            -f32::MIN_POSITIVE,
            f32::from_bits(0x8000_0001),
            -0.0,
            0.0,
            f32::from_bits(0x0000_0001),
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::INFINITY,
            f32::NAN,
            f32::from_bits(0xFFC0_0000),
        ];
        for &target in &f32_targets {
            for op in [
                ScalarCompareOp::Eq(target),
                ScalarCompareOp::NotEq(target),
                ScalarCompareOp::Lt(target),
                ScalarCompareOp::LtEq(target),
                ScalarCompareOp::Gt(target),
                ScalarCompareOp::GtEq(target),
            ] {
                for bit_offset in [0, 5] {
                    eval_reference(
                        &f32_vals,
                        f32::to_le_bytes,
                        op,
                        NumericCompareOp::Float(op),
                        bit_offset,
                        0,
                        f32_vals.len(),
                    );
                }
            }
        }
        for (low, high) in [
            (f32::NEG_INFINITY, f32::INFINITY),
            (f32::NEG_INFINITY, f32::NEG_INFINITY),
            (f32::INFINITY, f32::INFINITY),
            (-0.0, 0.0),
            (0.0, -0.0),
            (-f32::MIN_POSITIVE, f32::MIN_POSITIVE),
            (-f32::MAX, f32::MAX),
            (f32::NAN, 0.0),
            (0.0, f32::NAN),
        ] {
            let op = ScalarCompareOp::Between { low, high };
            for bit_offset in [0, 3] {
                eval_reference(
                    &f32_vals,
                    f32::to_le_bytes,
                    op,
                    NumericCompareOp::Float(op),
                    bit_offset,
                    0,
                    f32_vals.len(),
                );
            }
        }
    }

    #[test]
    fn eval_f64_exhaustive_ieee754_edge_cases() {
        let f64_vals: Vec<f64> = (0..155)
            .map(|i| F64_IEEE754_EDGES[i % F64_IEEE754_EDGES.len()])
            .collect();
        let f64_targets = [
            f64::NEG_INFINITY,
            -f64::MAX,
            -f64::MIN_POSITIVE,
            f64::from_bits(0x8000_0000_0000_0001),
            -0.0,
            0.0,
            f64::from_bits(0x0000_0000_0000_0001),
            f64::MIN_POSITIVE,
            f64::MAX,
            f64::INFINITY,
            f64::NAN,
            f64::from_bits(0xFFF8_0000_0000_0000),
        ];
        for &target in &f64_targets {
            for op in [
                ScalarCompareOp::Eq(target),
                ScalarCompareOp::NotEq(target),
                ScalarCompareOp::Lt(target),
                ScalarCompareOp::LtEq(target),
                ScalarCompareOp::Gt(target),
                ScalarCompareOp::GtEq(target),
            ] {
                for bit_offset in [0, 5] {
                    eval_reference(
                        &f64_vals,
                        f64::to_le_bytes,
                        op,
                        NumericCompareOp::Double(op),
                        bit_offset,
                        0,
                        f64_vals.len(),
                    );
                }
            }
        }
        for (low, high) in [
            (f64::NEG_INFINITY, f64::INFINITY),
            (f64::NEG_INFINITY, f64::NEG_INFINITY),
            (f64::INFINITY, f64::INFINITY),
            (-0.0, 0.0),
            (0.0, -0.0),
            (-f64::MIN_POSITIVE, f64::MIN_POSITIVE),
            (-f64::MAX, f64::MAX),
            (f64::NAN, 0.0),
            (0.0, f64::NAN),
        ] {
            let op = ScalarCompareOp::Between { low, high };
            for bit_offset in [0, 3] {
                eval_reference(
                    &f64_vals,
                    f64::to_le_bytes,
                    op,
                    NumericCompareOp::Double(op),
                    bit_offset,
                    0,
                    f64_vals.len(),
                );
            }
        }
    }

    #[test]
    fn find_nan_lanes_distinguishes_nan_from_finite_and_inf() {
        // Verify `find_nan_lanes` directly on candidates whose raw MSB is `0x7F` or `0xFF`:
        // finite `0x7F0..=0x7FE` / `0xFE` values and `±Inf` must not be flagged as NaN.
        let mut raw64 = Vec::with_capacity(F64_IEEE754_EDGES.len() * 8);
        for &v in &F64_IEEE754_EDGES {
            raw64.extend_from_slice(&v.to_le_bytes());
        }
        let streams64 = split(&raw64, 8);
        let lanes64: [&[u8]; 8] = std::array::from_fn(|p| {
            &streams64[p * F64_IEEE754_EDGES.len()..(p + 1) * F64_IEEE754_EDGES.len()]
        });
        let mut suspect64 = 0_u64;
        let mut expected_nan64 = 0_u64;
        for (i, &v) in F64_IEEE754_EDGES.iter().enumerate() {
            if (v.to_le_bytes()[7] & 0x7F) == 0x7F {
                suspect64 |= 1_u64 << i;
            }
            if v.is_nan() {
                expected_nan64 |= 1_u64 << i;
            }
        }
        assert_eq!(find_nan_lanes::<8>(&lanes64, 0, suspect64), expected_nan64);

        let mut raw32 = Vec::with_capacity(F32_IEEE754_EDGES.len() * 4);
        for &v in &F32_IEEE754_EDGES {
            raw32.extend_from_slice(&v.to_le_bytes());
        }
        let streams32 = split(&raw32, 4);
        let lanes32: [&[u8]; 4] = std::array::from_fn(|p| {
            &streams32[p * F32_IEEE754_EDGES.len()..(p + 1) * F32_IEEE754_EDGES.len()]
        });
        let mut suspect32 = 0_u64;
        let mut expected_nan32 = 0_u64;
        for (i, &v) in F32_IEEE754_EDGES.iter().enumerate() {
            if (v.to_le_bytes()[3] & 0x7F) == 0x7F {
                suspect32 |= 1_u64 << i;
            }
            if v.is_nan() {
                expected_nan32 |= 1_u64 << i;
            }
        }
        assert_eq!(find_nan_lanes::<4>(&lanes32, 0, suspect32), expected_nan32);
    }

    #[test]
    fn eval_float_total_order_matches_total_cmp() {
        let f32_vals: Vec<f32> = (0..153)
            .map(|i| F32_IEEE754_EDGES[i % F32_IEEE754_EDGES.len()])
            .collect();
        let f32_targets = [
            f32::from_bits(0xFFFF_FFFF),
            -f32::NAN,
            f32::NEG_INFINITY,
            -0.0_f32,
            0.0_f32,
            1.0_f32,
            f32::INFINITY,
            f32::NAN,
        ];
        for &target in &f32_targets {
            for op in [
                ScalarCompareOp::Eq(target),
                ScalarCompareOp::NotEq(target),
                ScalarCompareOp::Lt(target),
                ScalarCompareOp::LtEq(target),
                ScalarCompareOp::Gt(target),
                ScalarCompareOp::GtEq(target),
            ] {
                for bit_offset in [0, 5] {
                    eval_reference(
                        &f32_vals.iter().copied().map(TotalF32).collect::<Vec<_>>(),
                        |v| v.0.to_le_bytes(),
                        op.map(TotalF32),
                        NumericCompareOp::FloatTotal(op),
                        bit_offset,
                        0,
                        f32_vals.len(),
                    );
                }
            }
        }
        for &(low, high) in &[
            (-f32::NAN, f32::NAN),
            (f32::NAN, -f32::NAN),
            (-0.0_f32, -0.0_f32),
            (-0.0_f32, 0.0_f32),
            (0.0_f32, -0.0_f32),
        ] {
            let op = ScalarCompareOp::Between { low, high };
            eval_reference(
                &f32_vals.iter().copied().map(TotalF32).collect::<Vec<_>>(),
                |v| v.0.to_le_bytes(),
                op.map(TotalF32),
                NumericCompareOp::FloatTotal(op),
                3,
                0,
                f32_vals.len(),
            );
        }

        let f64_vals: Vec<f64> = (0..153)
            .map(|i| F64_IEEE754_EDGES[i % F64_IEEE754_EDGES.len()])
            .collect();
        for &target in &[-f64::NAN, -0.0_f64, 0.0_f64, f64::NAN] {
            for op in [
                ScalarCompareOp::Eq(target),
                ScalarCompareOp::NotEq(target),
                ScalarCompareOp::Lt(target),
                ScalarCompareOp::LtEq(target),
                ScalarCompareOp::Gt(target),
                ScalarCompareOp::GtEq(target),
            ] {
                eval_reference(
                    &f64_vals.iter().copied().map(TotalF64).collect::<Vec<_>>(),
                    |v| v.0.to_le_bytes(),
                    op.map(TotalF64),
                    NumericCompareOp::DoubleTotal(op),
                    5,
                    0,
                    f64_vals.len(),
                );
            }
        }
    }
}
