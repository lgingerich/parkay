//! Fused zero-`unsafe` SIMD bit-unpacking kernels:
//! - `DELTA_BINARY_PACKED` 32-bit and 64-bit integer streams (unpack + `min_delta` +
//!   Kogge-Stone prefix sum)
//! - `ALP` `FLOAT` and `DOUBLE` streams (unpack + FOR base addition + signed int-to-float
//!   conversion + exact two-step IEEE-754 scaling)
//! - `RLE_DICTIONARY` predicate evaluation (unpack + optional bounds check + equality or
//!   128-bit bitset membership directly into an LSB-first selection bitmap)
//! - Multi-bit `u8` level validity bitmaps (unpack `0..=8`-bit groups + `>= threshold`
//!   comparison + optional upper-bound check directly into `u64` words)
//! - Small-dictionary in-register gather (`W ∈ {1, 2, 4, 8}`, `dict_len * W <= 64`,
//!   `bit_width ∈ 0..=8`) via `u8x16::swizzle_dyn` / `u8x64::swizzle_dyn`

use fearless_simd::{
    Level, dispatch, f32x4, f64x2, i32x4, i64x2, mask8x16, prelude::*, u8x16, u8x64, u16x8, u32x4,
    u64x2,
};

use super::super::bitmap::{BitsMut, and_bits_word, fill_bits_preserving};
use super::scalar::{unpack_group_u8_scalar, unpack_group_u32_scalar, unpack_group_u64_scalar};
use super::tables::{DUP_1BIT_SHUFFLES, PLANS_U32, PLANS_U64, UnpackPlanU32, UnpackPlanU64};
use super::unpack::{
    PlanU32Regs, U32GroupSink, bounded_by_bit_width, decode_u32_lanes, decode_u64_pairs,
    has_simd_bitpack, unpack_plan_u32_loop, unpack_plan_u64_loop,
};

// ---------------------------------------------------------------------------------------
// Register-only SIMD Kogge-Stone prefix-sum primitives

/// Broadcasts lane 3 of `v` across all 4 lanes purely in SIMD registers (`dup.4s` on
/// `AArch64` NEON, `vpshufd $0xff` on AVX2) with zero GP register crossing.
#[inline(always)]
fn broadcast_lane3_u32x4<S: Simd>(v: u32x4<S>) -> u32x4<S> {
    let hi = v.zip_high(v);
    hi.zip_high(hi)
}

/// Computes the 4-lane local inclusive prefix sum of `deltas + min_v` in 2 shift-and-add
/// Kogge-Stone stages, completely independent of the incoming carry.
#[inline(always)]
fn local_prefix_sum_u32x4<S: Simd>(
    simd: S,
    deltas: u32x4<S>,
    min_v: u32x4<S>,
    zero: u32x4<S>,
) -> u32x4<S> {
    let v = deltas + min_v;
    let v = v + simd.slide_u32x4::<3>(zero, v);
    v + simd.slide_u32x4::<2>(zero, v)
}

/// Computes the 8-value inclusive prefix sum for `(lo, hi)` starting from broadcast
/// `carry`, returning `(out_lo, out_hi, next_carry)`.
///
/// Both 4-lane local prefix sums and the broadcast 8-value total `group_sum` are
/// independent of `carry`, so the loop-carried dependency chain is a single `add.4s`
/// (`carry + group_sum`) per 8 values with zero `dup` on the carry chain.
#[inline(always)]
fn prefix_sum_u32_group<S: Simd>(
    simd: S,
    lo: u32x4<S>,
    hi: u32x4<S>,
    min_v: u32x4<S>,
    zero: u32x4<S>,
    carry: u32x4<S>,
) -> (u32x4<S>, u32x4<S>, u32x4<S>) {
    let p_lo = local_prefix_sum_u32x4(simd, lo, min_v, zero);
    let p_hi = local_prefix_sum_u32x4(simd, hi, min_v, zero);
    let lo_sum = broadcast_lane3_u32x4(p_lo);
    let hi_sum = broadcast_lane3_u32x4(p_hi);
    let group_sum = lo_sum + hi_sum;
    let out_lo = p_lo + carry;
    let out_hi = p_hi + (carry + lo_sum);
    let next_carry = carry + group_sum;
    (out_lo, out_hi, next_carry)
}

/// Computes the 2-lane local inclusive prefix sum of `deltas + min_v` in 1 shift-and-add
/// stage, independent of the incoming carry.
#[inline(always)]
fn local_prefix_sum_u64x2<S: Simd>(
    simd: S,
    deltas: u64x2<S>,
    min_v: u64x2<S>,
    zero: u64x2<S>,
) -> u64x2<S> {
    let v = deltas + min_v;
    v + simd.slide_u64x2::<1>(zero, v)
}

/// Stores four `u64x2` vectors directly into one 64-byte little-endian output group.
#[inline(always)]
fn store_u64x2_quad<S: Simd>(
    dst: &mut [u8; 64],
    p0: u64x2<S>,
    p1: u64x2<S>,
    p2: u64x2<S>,
    p3: u64x2<S>,
) {
    p0.bitcast::<u8x16<S>>().store_slice(&mut dst[0..16]);
    p1.bitcast::<u8x16<S>>().store_slice(&mut dst[16..32]);
    p2.bitcast::<u8x16<S>>().store_slice(&mut dst[32..48]);
    p3.bitcast::<u8x16<S>>().store_slice(&mut dst[48..64]);
}

/// Computes the 8-value `u64` inclusive prefix sum for `(p0, p1, p2, p3)` starting from
/// broadcast `carry`, stores the 64 little-endian bytes into `dst`, and returns the
/// updated broadcast `carry`.
///
/// The entire intra-group tree and broadcast 8-value total `group_sum` are independent of
/// `carry`, so the loop-carried chain is a single `add.2d` (`carry + group_sum`) per 8
/// values with zero `dup` on the carry chain.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "keeps all 4 decoded u64x2 pairs and SIMD prefix-sum constants in registers"
)]
fn prefix_sum_and_store_u64_group<S: Simd>(
    simd: S,
    dst: &mut [u8; 64],
    p0: u64x2<S>,
    p1: u64x2<S>,
    p2: u64x2<S>,
    p3: u64x2<S>,
    min_v: u64x2<S>,
    zero: u64x2<S>,
    carry: u64x2<S>,
) -> u64x2<S> {
    let s0 = local_prefix_sum_u64x2(simd, p0, min_v, zero);
    let s1 = local_prefix_sum_u64x2(simd, p1, min_v, zero);
    let s2 = local_prefix_sum_u64x2(simd, p2, min_v, zero);
    let s3 = local_prefix_sum_u64x2(simd, p3, min_v, zero);
    let t1 = s1 + s0.zip_high(s0);
    let t3 = s3 + s2.zip_high(s2);
    let lo_sum = t1.zip_high(t1);
    let hi_sum = t3.zip_high(t3);
    let group_sum = lo_sum + hi_sum;
    let carry_hi = carry + lo_sum;
    let out0 = s0 + carry;
    let out1 = t1 + carry;
    let out2 = s2 + carry_hi;
    let out3 = t3 + carry_hi;
    store_u64x2_quad(dst, out0, out1, out2, out3);
    carry + group_sum
}

// ---------------------------------------------------------------------------------------
// Fused SIMD kernels: u32 (bit_width 0..=32)

#[inline]
fn fill_delta_const_u32(
    level: Level,
    dst_groups: &mut [[u8; 32]],
    min_delta: u32,
    prev: u32,
) -> u32 {
    #[inline(always)]
    fn run<S: Simd>(simd: S, dst_groups: &mut [[u8; 32]], min_delta: u32, prev: u32) {
        if min_delta == 0 {
            let v = u32x4::splat(simd, prev).bitcast::<u8x16<S>>();
            for dst_group in dst_groups {
                v.store_slice(&mut dst_group[0..16]);
                v.store_slice(&mut dst_group[16..32]);
            }
            return;
        }
        let step4 = u32x4::splat(simd, min_delta.wrapping_mul(4));
        let step8 = u32x4::splat(simd, min_delta.wrapping_mul(8));
        let mut v0 = u32x4::load_array_ref(
            simd,
            &[
                prev.wrapping_add(min_delta),
                prev.wrapping_add(min_delta.wrapping_mul(2)),
                prev.wrapping_add(min_delta.wrapping_mul(3)),
                prev.wrapping_add(min_delta.wrapping_mul(4)),
            ],
        );
        let mut v1 = v0 + step4;
        for dst_group in dst_groups {
            dst_group.store_u32x4_pair(v0, v1);
            v0 += step8;
            v1 += step8;
        }
    }

    dispatch!(level, simd => run(simd, dst_groups, min_delta, prev));
    prev.wrapping_add(min_delta.wrapping_mul((dst_groups.len() as u32).wrapping_mul(8)))
}

#[inline(never)]
fn delta_u32_w4(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u8; 32]],
    min_delta: u32,
    prev: u32,
) -> (usize, u32) {
    #[inline(always)]
    fn run<S: Simd>(
        simd: S,
        src: &[u8],
        dst_groups: &mut [[u8; 32]],
        min_delta: u32,
        prev: u32,
    ) -> (usize, u32) {
        let (dst_quads, _) = dst_groups.as_chunks_mut::<4>();
        let (src_16, _) = src[..dst_quads.len() * 16].as_chunks::<16>();
        let mask = u8x16::splat(simd, 0x0F);
        let min_v = u32x4::splat(simd, min_delta);
        let zero = u32x4::splat(simd, 0);
        let mut carry = u32x4::splat(simd, prev);

        for (in_chunk, out_quad) in src_16.iter().zip(dst_quads.iter_mut()) {
            let raw = u8x16::load_array_ref(simd, in_chunk);
            let lo_nib = raw & mask;
            let hi_nib = raw >> 4;
            let b0 = lo_nib.zip_low(hi_nib);
            let b1 = lo_nib.zip_high(hi_nib);
            let (h0, h1) = b0.widen();
            let (h2, h3) = b1.widen();
            let (q0, q1) = h0.widen();
            let (q2, q3) = h1.widen();
            let (q4, q5) = h2.widen();
            let (q6, q7) = h3.widen();
            let (o0, o1, c) = prefix_sum_u32_group(simd, q0, q1, min_v, zero, carry);
            out_quad[0].store_u32x4_pair(o0, o1);
            let (o2, o3, c) = prefix_sum_u32_group(simd, q2, q3, min_v, zero, c);
            out_quad[1].store_u32x4_pair(o2, o3);
            let (o4, o5, c) = prefix_sum_u32_group(simd, q4, q5, min_v, zero, c);
            out_quad[2].store_u32x4_pair(o4, o5);
            let (o6, o7, c) = prefix_sum_u32_group(simd, q6, q7, min_v, zero, c);
            out_quad[3].store_u32x4_pair(o6, o7);
            carry = c;
        }
        (dst_quads.len() * 4, carry[0])
    }

    dispatch!(level, simd => run(simd, src, dst_groups, min_delta, prev))
}

#[inline(never)]
fn delta_u32_w8(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u8; 32]],
    min_delta: u32,
    prev: u32,
) -> u32 {
    #[inline(always)]
    fn run<S: Simd>(
        simd: S,
        src: &[u8],
        dst_groups: &mut [[u8; 32]],
        min_delta: u32,
        prev: u32,
    ) -> u32 {
        let total_groups = dst_groups.len();
        let (dst_pairs, dst_rem) = dst_groups.as_chunks_mut::<2>();
        let (src_16, _) = src[..dst_pairs.len() * 16].as_chunks::<16>();
        let min_v = u32x4::splat(simd, min_delta);
        let zero = u32x4::splat(simd, 0);
        let mut carry = u32x4::splat(simd, prev);

        for (in_chunk, out_pair) in src_16.iter().zip(dst_pairs.iter_mut()) {
            let raw = u8x16::load_array_ref(simd, in_chunk);
            let (w0, w1) = raw.widen();
            let (q0, q1) = w0.widen();
            let (q2, q3) = w1.widen();
            let (o0, o1, c) = prefix_sum_u32_group(simd, q0, q1, min_v, zero, carry);
            out_pair[0].store_u32x4_pair(o0, o1);
            let (o2, o3, c) = prefix_sum_u32_group(simd, q2, q3, min_v, zero, c);
            out_pair[1].store_u32x4_pair(o2, o3);
            carry = c;
        }

        let mut last = carry[0];
        if let Some(last_dst) = dst_rem.first_mut() {
            let tail_src = &src[(total_groups - 1) * 8..total_groups * 8];
            let (lanes, _) = last_dst.as_chunks_mut::<4>();
            for (slot, &b) in lanes.iter_mut().zip(tail_src) {
                last = last.wrapping_add(min_delta.wrapping_add(u32::from(b)));
                *slot = last.to_le_bytes();
            }
        }
        last
    }

    dispatch!(level, simd => run(simd, src, dst_groups, min_delta, prev))
}

#[inline(never)]
fn delta_u32_w16(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u8; 32]],
    min_delta: u32,
    prev: u32,
) -> u32 {
    #[inline(always)]
    fn run<S: Simd>(
        simd: S,
        src: &[u8],
        dst_groups: &mut [[u8; 32]],
        min_delta: u32,
        prev: u32,
    ) -> u32 {
        let (src_16, _) = src[..dst_groups.len() * 16].as_chunks::<16>();
        let min_v = u32x4::splat(simd, min_delta);
        let zero = u32x4::splat(simd, 0);
        let mut carry = u32x4::splat(simd, prev);

        for (in_chunk, out_group) in src_16.iter().zip(dst_groups.iter_mut()) {
            let raw: u16x8<S> = u8x16::load_array_ref(simd, in_chunk).bitcast();
            let (lo, hi) = raw.widen();
            let (out_lo, out_hi, next_carry) =
                prefix_sum_u32_group(simd, lo, hi, min_v, zero, carry);
            out_group.store_u32x4_pair(out_lo, out_hi);
            carry = next_carry;
        }
        carry[0]
    }

    dispatch!(level, simd => run(simd, src, dst_groups, min_delta, prev))
}

#[inline(never)]
fn delta_u32_w32(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u8; 32]],
    min_delta: u32,
    prev: u32,
) -> u32 {
    #[inline(always)]
    fn run<S: Simd>(
        simd: S,
        src: &[u8],
        dst_groups: &mut [[u8; 32]],
        min_delta: u32,
        prev: u32,
    ) -> u32 {
        let (src_32, _) = src[..dst_groups.len() * 32].as_chunks::<32>();
        let min_v = u32x4::splat(simd, min_delta);
        let zero = u32x4::splat(simd, 0);
        let mut carry = u32x4::splat(simd, prev);

        for (in_chunk, out_group) in src_32.iter().zip(dst_groups.iter_mut()) {
            let lo: u32x4<S> = u8x16::from_slice(simd, &in_chunk[0..16]).bitcast();
            let hi: u32x4<S> = u8x16::from_slice(simd, &in_chunk[16..32]).bitcast();
            let (out_lo, out_hi, next_carry) =
                prefix_sum_u32_group(simd, lo, hi, min_v, zero, carry);
            out_group.store_u32x4_pair(out_lo, out_hi);
            carry = next_carry;
        }
        carry[0]
    }

    dispatch!(level, simd => run(simd, src, dst_groups, min_delta, prev))
}

#[inline(never)]
fn delta_table_u32(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u8; 32]],
    plan: &UnpackPlanU32,
    min_delta: u32,
    prev: u32,
) -> (usize, u32) {
    #[inline(always)]
    fn run<S: Simd>(
        simd: S,
        src: &[u8],
        dst_groups: &mut [[u8; 32]],
        plan: &UnpackPlanU32,
        min_delta: u32,
        prev: u32,
    ) -> (usize, u32) {
        let min_v = u32x4::splat(simd, min_delta);
        let zero = u32x4::splat(simd, 0);
        let mut carry = u32x4::splat(simd, prev);
        let done = unpack_plan_u32_loop(simd, src, dst_groups, plan, |dst_group, lo, hi| {
            let (out_lo, out_hi, next_carry) =
                prefix_sum_u32_group(simd, lo, hi, min_v, zero, carry);
            dst_group.store_u32x4_pair(out_lo, out_hi);
            carry = next_carry;
        });
        (done, carry[0])
    }

    dispatch!(level, simd => run(simd, src, dst_groups, plan, min_delta, prev))
}

#[inline(never)]
fn delta_table_u32_wide(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u8; 32]],
    plan: &UnpackPlanU64,
    min_delta: u32,
    prev: u32,
) -> (usize, u32) {
    #[inline(always)]
    fn run<S: Simd>(
        simd: S,
        src: &[u8],
        dst_groups: &mut [[u8; 32]],
        plan: &UnpackPlanU64,
        min_delta: u32,
        prev: u32,
    ) -> (usize, u32) {
        let min_v = u32x4::splat(simd, min_delta);
        let zero = u32x4::splat(simd, 0);
        let mut carry = u32x4::splat(simd, prev);
        let done =
            unpack_plan_u64_loop(simd, src, dst_groups, plan, |dst_group, p0, p1, p2, p3| {
                let lo = p0.narrow(p1);
                let hi = p2.narrow(p3);
                let (out_lo, out_hi, next_carry) =
                    prefix_sum_u32_group(simd, lo, hi, min_v, zero, carry);
                dst_group.store_u32x4_pair(out_lo, out_hi);
                carry = next_carry;
            });
        (done, carry[0])
    }

    dispatch!(level, simd => run(simd, src, dst_groups, plan, min_delta, prev))
}

// ---------------------------------------------------------------------------------------
// Fused SIMD kernels: u64 (bit_width 0..=57 and 64)

#[inline]
fn fill_delta_const_u64(
    level: Level,
    dst_groups: &mut [[u8; 64]],
    min_delta: u64,
    prev: u64,
) -> u64 {
    #[inline(always)]
    fn run<S: Simd>(simd: S, dst_groups: &mut [[u8; 64]], min_delta: u64, prev: u64) {
        if min_delta == 0 {
            let v = u64x2::splat(simd, prev).bitcast::<u8x16<S>>();
            for dst_group in dst_groups {
                v.store_slice(&mut dst_group[0..16]);
                v.store_slice(&mut dst_group[16..32]);
                v.store_slice(&mut dst_group[32..48]);
                v.store_slice(&mut dst_group[48..64]);
            }
            return;
        }
        let step2 = u64x2::splat(simd, min_delta.wrapping_mul(2));
        let step8 = u64x2::splat(simd, min_delta.wrapping_mul(8));
        let mut v0 = u64x2::load_array_ref(
            simd,
            &[
                prev.wrapping_add(min_delta),
                prev.wrapping_add(min_delta.wrapping_mul(2)),
            ],
        );
        let mut v1 = v0 + step2;
        let mut v2 = v1 + step2;
        let mut v3 = v2 + step2;
        for dst_group in dst_groups {
            store_u64x2_quad(dst_group, v0, v1, v2, v3);
            v0 += step8;
            v1 += step8;
            v2 += step8;
            v3 += step8;
        }
    }

    dispatch!(level, simd => run(simd, dst_groups, min_delta, prev));
    prev.wrapping_add(min_delta.wrapping_mul((dst_groups.len() as u64).wrapping_mul(8)))
}

#[inline(never)]
fn delta_u64_w32(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u8; 64]],
    min_delta: u64,
    prev: u64,
) -> u64 {
    #[inline(always)]
    fn run<S: Simd>(
        simd: S,
        src: &[u8],
        dst_groups: &mut [[u8; 64]],
        min_delta: u64,
        prev: u64,
    ) -> u64 {
        let (src_32, _) = src[..dst_groups.len() * 32].as_chunks::<32>();
        let min_v = u64x2::splat(simd, min_delta);
        let zero = u64x2::splat(simd, 0);
        let mut carry = u64x2::splat(simd, prev);

        for (in_chunk, out_group) in src_32.iter().zip(dst_groups.iter_mut()) {
            let lo: u32x4<S> = u8x16::from_slice(simd, &in_chunk[0..16]).bitcast();
            let hi: u32x4<S> = u8x16::from_slice(simd, &in_chunk[16..32]).bitcast();
            let (p0, p1) = lo.widen();
            let (p2, p3) = hi.widen();
            carry =
                prefix_sum_and_store_u64_group(simd, out_group, p0, p1, p2, p3, min_v, zero, carry);
        }
        carry[0]
    }

    dispatch!(level, simd => run(simd, src, dst_groups, min_delta, prev))
}

#[inline(never)]
fn delta_u64_w64(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u8; 64]],
    min_delta: u64,
    prev: u64,
) -> u64 {
    #[inline(always)]
    fn run<S: Simd>(
        simd: S,
        src: &[u8],
        dst_groups: &mut [[u8; 64]],
        min_delta: u64,
        prev: u64,
    ) -> u64 {
        let (src_64, _) = src[..dst_groups.len() * 64].as_chunks::<64>();
        let min_v = u64x2::splat(simd, min_delta);
        let zero = u64x2::splat(simd, 0);
        let mut carry = u64x2::splat(simd, prev);

        for (in_chunk, out_group) in src_64.iter().zip(dst_groups.iter_mut()) {
            let p0: u64x2<S> = u8x16::from_slice(simd, &in_chunk[0..16]).bitcast();
            let p1: u64x2<S> = u8x16::from_slice(simd, &in_chunk[16..32]).bitcast();
            let p2: u64x2<S> = u8x16::from_slice(simd, &in_chunk[32..48]).bitcast();
            let p3: u64x2<S> = u8x16::from_slice(simd, &in_chunk[48..64]).bitcast();
            carry =
                prefix_sum_and_store_u64_group(simd, out_group, p0, p1, p2, p3, min_v, zero, carry);
        }
        carry[0]
    }

    dispatch!(level, simd => run(simd, src, dst_groups, min_delta, prev))
}

#[inline(never)]
fn delta_table_u64_narrow(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u8; 64]],
    plan: &UnpackPlanU32,
    min_delta: u64,
    prev: u64,
) -> (usize, u64) {
    #[inline(always)]
    fn run<S: Simd>(
        simd: S,
        src: &[u8],
        dst_groups: &mut [[u8; 64]],
        plan: &UnpackPlanU32,
        min_delta: u64,
        prev: u64,
    ) -> (usize, u64) {
        let min_v = u64x2::splat(simd, min_delta);
        let zero = u64x2::splat(simd, 0);
        let mut carry = u64x2::splat(simd, prev);
        let done = unpack_plan_u32_loop(simd, src, dst_groups, plan, |dst_group, lo, hi| {
            let (p0, p1) = lo.widen();
            let (p2, p3) = hi.widen();
            carry =
                prefix_sum_and_store_u64_group(simd, dst_group, p0, p1, p2, p3, min_v, zero, carry);
        });
        (done, carry[0])
    }

    dispatch!(level, simd => run(simd, src, dst_groups, plan, min_delta, prev))
}

#[inline(never)]
fn delta_table_u64_wide(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u8; 64]],
    plan: &UnpackPlanU64,
    min_delta: u64,
    prev: u64,
) -> (usize, u64) {
    #[inline(always)]
    fn run<S: Simd>(
        simd: S,
        src: &[u8],
        dst_groups: &mut [[u8; 64]],
        plan: &UnpackPlanU64,
        min_delta: u64,
        prev: u64,
    ) -> (usize, u64) {
        let min_v = u64x2::splat(simd, min_delta);
        let zero = u64x2::splat(simd, 0);
        let mut carry = u64x2::splat(simd, prev);
        let done =
            unpack_plan_u64_loop(simd, src, dst_groups, plan, |dst_group, p0, p1, p2, p3| {
                carry = prefix_sum_and_store_u64_group(
                    simd, dst_group, p0, p1, p2, p3, min_v, zero, carry,
                );
            });
        (done, carry[0])
    }

    dispatch!(level, simd => run(simd, src, dst_groups, plan, min_delta, prev))
}

// ---------------------------------------------------------------------------------------
// Scalar tails and non-SIMD fallbacks

fn delta_tail_u32(
    src: &[u8],
    dst_groups: &mut [[u8; 32]],
    bit_width: u8,
    min_delta: u32,
    mut last: u32,
) -> u32 {
    let w = usize::from(bit_width);
    debug_assert!((1..=31).contains(&w));
    let needed = dst_groups.len() * w;
    assert!(src.len() >= needed);
    for (src_group, dst_group) in src[..needed].chunks_exact(w).zip(dst_groups.iter_mut()) {
        let deltas = unpack_group_u32_scalar(src_group, bit_width);
        let (lanes, _) = dst_group.as_chunks_mut::<4>();
        for (slot, delta) in lanes.iter_mut().zip(deltas) {
            last = last.wrapping_add(min_delta.wrapping_add(delta));
            *slot = last.to_le_bytes();
        }
    }
    last
}

fn delta_scalar_u32_special(
    src: &[u8],
    dst_groups: &mut [[u8; 32]],
    bit_width: u8,
    min_delta: u32,
    mut last: u32,
) -> u32 {
    let (lanes, _) = dst_groups.as_flattened_mut().as_chunks_mut::<4>();
    match bit_width {
        0 => {
            for slot in lanes {
                last = last.wrapping_add(min_delta);
                *slot = last.to_le_bytes();
            }
        }
        32 => {
            let (raw_lanes, _) = src[..lanes.len() * 4].as_chunks::<4>();
            for (slot, &raw) in lanes.iter_mut().zip(raw_lanes) {
                last = last.wrapping_add(min_delta.wrapping_add(u32::from_le_bytes(raw)));
                *slot = last.to_le_bytes();
            }
        }
        _ => return delta_tail_u32(src, dst_groups, bit_width, min_delta, last),
    }
    last
}

fn delta_tail_u64(
    src: &[u8],
    dst_groups: &mut [[u8; 64]],
    bit_width: u8,
    min_delta: u64,
    mut last: u64,
) -> u64 {
    let w = usize::from(bit_width);
    debug_assert!((1..=63).contains(&w));
    let needed = dst_groups.len() * w;
    assert!(src.len() >= needed);
    for (src_group, dst_group) in src[..needed].chunks_exact(w).zip(dst_groups.iter_mut()) {
        let deltas = unpack_group_u64_scalar(src_group, bit_width);
        let (lanes, _) = dst_group.as_chunks_mut::<8>();
        for (slot, delta) in lanes.iter_mut().zip(deltas) {
            last = last.wrapping_add(min_delta.wrapping_add(delta));
            *slot = last.to_le_bytes();
        }
    }
    last
}

fn delta_scalar_u64_special(
    src: &[u8],
    dst_groups: &mut [[u8; 64]],
    bit_width: u8,
    min_delta: u64,
    mut last: u64,
) -> u64 {
    let (lanes, _) = dst_groups.as_flattened_mut().as_chunks_mut::<8>();
    match bit_width {
        0 => {
            for slot in lanes {
                last = last.wrapping_add(min_delta);
                *slot = last.to_le_bytes();
            }
        }
        64 => {
            let (raw_lanes, _) = src[..lanes.len() * 8].as_chunks::<8>();
            for (slot, &raw) in lanes.iter_mut().zip(raw_lanes) {
                last = last.wrapping_add(min_delta.wrapping_add(u64::from_le_bytes(raw)));
                *slot = last.to_le_bytes();
            }
        }
        _ => return delta_tail_u64(src, dst_groups, bit_width, min_delta, last),
    }
    last
}

// ---------------------------------------------------------------------------------------
// Dispatch entry points

#[inline]
pub(super) fn unpack_delta_prefix_sum_u32_impl(
    src: &[u8],
    dst: &mut [u8],
    bit_width: u8,
    min_delta: u32,
    prev: u32,
) -> u32 {
    assert!(dst.len().is_multiple_of(32));
    assert!(bit_width <= 32, "bit_width {bit_width} exceeds 32");
    let total_groups = dst.len() / 32;
    let width = usize::from(bit_width);
    assert!(src.len() >= total_groups * width);
    if total_groups == 0 {
        return prev;
    }

    let level = Level::new();
    let use_simd = has_simd_bitpack(level);
    let (dst_groups, _) = dst.as_chunks_mut::<32>();

    if !use_simd {
        return delta_scalar_u32_special(src, dst_groups, bit_width, min_delta, prev);
    }

    match bit_width {
        0 => return fill_delta_const_u32(level, dst_groups, min_delta, prev),
        8 => return delta_u32_w8(level, src, dst_groups, min_delta, prev),
        16 => return delta_u32_w16(level, src, dst_groups, min_delta, prev),
        32 => return delta_u32_w32(level, src, dst_groups, min_delta, prev),
        _ => {}
    }

    let (done_groups, last) = if bit_width == 4 && total_groups >= 4 {
        delta_u32_w4(level, src, dst_groups, min_delta, prev)
    } else if bit_width <= 25 {
        delta_table_u32(
            level,
            src,
            dst_groups,
            &PLANS_U32[width - 1],
            min_delta,
            prev,
        )
    } else {
        delta_table_u32_wide(
            level,
            src,
            dst_groups,
            &PLANS_U64[width - 26],
            min_delta,
            prev,
        )
    };

    if done_groups < total_groups {
        delta_tail_u32(
            &src[done_groups * width..],
            &mut dst_groups[done_groups..],
            bit_width,
            min_delta,
            last,
        )
    } else {
        last
    }
}

#[inline]
pub(super) fn unpack_delta_prefix_sum_u64_impl(
    src: &[u8],
    dst: &mut [u8],
    bit_width: u8,
    min_delta: u64,
    prev: u64,
) -> u64 {
    assert!(dst.len().is_multiple_of(64));
    assert!(bit_width <= 64, "bit_width {bit_width} exceeds 64");
    let total_groups = dst.len() / 64;
    let width = usize::from(bit_width);
    assert!(src.len() >= total_groups * width);
    if total_groups == 0 {
        return prev;
    }

    let level = Level::new();
    let use_simd = has_simd_bitpack(level);
    let (dst_groups, _) = dst.as_chunks_mut::<64>();

    if !use_simd {
        return delta_scalar_u64_special(src, dst_groups, bit_width, min_delta, prev);
    }

    match bit_width {
        0 => return fill_delta_const_u64(level, dst_groups, min_delta, prev),
        32 => return delta_u64_w32(level, src, dst_groups, min_delta, prev),
        64 => return delta_u64_w64(level, src, dst_groups, min_delta, prev),
        _ => {}
    }

    let (done_groups, last) = if bit_width >= 58 {
        (0, prev)
    } else if bit_width <= 25 {
        delta_table_u64_narrow(
            level,
            src,
            dst_groups,
            &PLANS_U32[width - 1],
            min_delta,
            prev,
        )
    } else {
        delta_table_u64_wide(
            level,
            src,
            dst_groups,
            &PLANS_U64[width - 26],
            min_delta,
            prev,
        )
    };

    if done_groups < total_groups {
        delta_tail_u64(
            &src[done_groups * width..],
            &mut dst_groups[done_groups..],
            bit_width,
            min_delta,
            last,
        )
    } else {
        last
    }
}

// ---------------------------------------------------------------------------------------
// Fused ALP SIMD kernels: f32 (bit_width 0..=32) and f64 (bit_width 0..=64)

#[inline(always)]
fn alp_scalar_f32(
    delta: u32,
    base_u32: u32,
    scale0: f32,
    scale1: f32,
    has_factor: bool,
) -> [u8; 4] {
    let encoded = delta.wrapping_add(base_u32).cast_signed();
    #[expect(
        clippy::cast_precision_loss,
        reason = "ALP normative decode converts signed integer to IEEE-754 float"
    )]
    let value = if has_factor {
        ((encoded as f32) * scale0) * scale1
    } else {
        (encoded as f32) * scale1
    };
    value.to_le_bytes()
}

#[inline(always)]
fn alp_scalar_f64(
    delta: u64,
    base_u64: u64,
    scale0: f64,
    scale1: f64,
    has_factor: bool,
) -> [u8; 8] {
    let encoded = delta.wrapping_add(base_u64).cast_signed();
    #[expect(
        clippy::cast_precision_loss,
        reason = "ALP normative decode converts signed integer to IEEE-754 float"
    )]
    let value = if has_factor {
        ((encoded as f64) * scale0) * scale1
    } else {
        (encoded as f64) * scale1
    };
    value.to_le_bytes()
}

/// Converts 8 unpacked `u32` ALP deltas (`lo`, `hi`) to IEEE-754 `f32` via wrapping FOR
/// addition, signed `i32 -> f32` conversion, and exact two-step scaling, storing 32 LE bytes.
#[inline(always)]
fn alp_convert_and_store_f32_group<S: Simd, const HAS_FACTOR: bool>(
    simd: S,
    dst: &mut [u8; 32],
    lo: u32x4<S>,
    hi: u32x4<S>,
    base_v: u32x4<S>,
    scale0_v: f32x4<S>,
    scale1_v: f32x4<S>,
) {
    let f_lo = simd.cvt_f32_i32x4((lo + base_v).bitcast::<i32x4<S>>());
    let f_hi = simd.cvt_f32_i32x4((hi + base_v).bitcast::<i32x4<S>>());
    let (out_lo, out_hi) = if HAS_FACTOR {
        ((f_lo * scale0_v) * scale1_v, (f_hi * scale0_v) * scale1_v)
    } else {
        (f_lo * scale1_v, f_hi * scale1_v)
    };
    out_lo.bitcast::<u8x16<S>>().store_slice(&mut dst[0..16]);
    out_hi.bitcast::<u8x16<S>>().store_slice(&mut dst[16..32]);
}

/// Converts 8 unpacked `u64` ALP deltas (`p0..p3`) to IEEE-754 `f64` via wrapping FOR
/// addition, signed `i64 -> f64` conversion, and exact two-step scaling, storing 64 LE bytes.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "keeps all 4 decoded u64x2 pairs and ALP SIMD scale constants in registers"
)]
fn alp_convert_and_store_f64_group<S: Simd, const HAS_FACTOR: bool>(
    simd: S,
    dst: &mut [u8; 64],
    p0: u64x2<S>,
    p1: u64x2<S>,
    p2: u64x2<S>,
    p3: u64x2<S>,
    base_v: u64x2<S>,
    scale0_v: f64x2<S>,
    scale1_v: f64x2<S>,
) {
    let f0 = simd.cvt_f64_i64x2((p0 + base_v).bitcast::<i64x2<S>>());
    let f1 = simd.cvt_f64_i64x2((p1 + base_v).bitcast::<i64x2<S>>());
    let f2 = simd.cvt_f64_i64x2((p2 + base_v).bitcast::<i64x2<S>>());
    let f3 = simd.cvt_f64_i64x2((p3 + base_v).bitcast::<i64x2<S>>());
    let (o0, o1, o2, o3) = if HAS_FACTOR {
        (
            (f0 * scale0_v) * scale1_v,
            (f1 * scale0_v) * scale1_v,
            (f2 * scale0_v) * scale1_v,
            (f3 * scale0_v) * scale1_v,
        )
    } else {
        (f0 * scale1_v, f1 * scale1_v, f2 * scale1_v, f3 * scale1_v)
    };
    o0.bitcast::<u8x16<S>>().store_slice(&mut dst[0..16]);
    o1.bitcast::<u8x16<S>>().store_slice(&mut dst[16..32]);
    o2.bitcast::<u8x16<S>>().store_slice(&mut dst[32..48]);
    o3.bitcast::<u8x16<S>>().store_slice(&mut dst[48..64]);
}

#[inline]
fn fill_alp_const_f32<const HAS_FACTOR: bool>(
    level: Level,
    dst_groups: &mut [[u8; 32]],
    base: i32,
    scale0: f32,
    scale1: f32,
) {
    #[inline(always)]
    fn run<S: Simd>(simd: S, dst_groups: &mut [[u8; 32]], bits: u32) {
        let v = u32x4::splat(simd, bits).bitcast::<u8x16<S>>();
        for dst_group in dst_groups {
            v.store_slice(&mut dst_group[0..16]);
            v.store_slice(&mut dst_group[16..32]);
        }
    }

    let bits = u32::from_le_bytes(alp_scalar_f32(
        0,
        base.cast_unsigned(),
        scale0,
        scale1,
        HAS_FACTOR,
    ));
    dispatch!(level, simd => run(simd, dst_groups, bits));
}

#[inline(never)]
fn alp_f32_w4<const HAS_FACTOR: bool>(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u8; 32]],
    base: i32,
    scale0: f32,
    scale1: f32,
) -> usize {
    #[inline(always)]
    fn run<S: Simd, const HAS_FACTOR: bool>(
        simd: S,
        src: &[u8],
        dst_groups: &mut [[u8; 32]],
        base: i32,
        scale0: f32,
        scale1: f32,
    ) -> usize {
        let (dst_quads, _) = dst_groups.as_chunks_mut::<4>();
        let (src_16, _) = src[..dst_quads.len() * 16].as_chunks::<16>();
        let mask = u8x16::splat(simd, 0x0F);
        let base_v = u32x4::splat(simd, base.cast_unsigned());
        let scale0_v = f32x4::splat(simd, scale0);
        let scale1_v = f32x4::splat(simd, scale1);

        for (in_chunk, out_quad) in src_16.iter().zip(dst_quads.iter_mut()) {
            let raw = u8x16::load_array_ref(simd, in_chunk);
            let lo_nib = raw & mask;
            let hi_nib = raw >> 4;
            let (h0, h1) = lo_nib.zip_low(hi_nib).widen();
            let (h2, h3) = lo_nib.zip_high(hi_nib).widen();
            let (q0, q1) = h0.widen();
            let (q2, q3) = h1.widen();
            let (q4, q5) = h2.widen();
            let (q6, q7) = h3.widen();
            alp_convert_and_store_f32_group::<_, HAS_FACTOR>(
                simd,
                &mut out_quad[0],
                q0,
                q1,
                base_v,
                scale0_v,
                scale1_v,
            );
            alp_convert_and_store_f32_group::<_, HAS_FACTOR>(
                simd,
                &mut out_quad[1],
                q2,
                q3,
                base_v,
                scale0_v,
                scale1_v,
            );
            alp_convert_and_store_f32_group::<_, HAS_FACTOR>(
                simd,
                &mut out_quad[2],
                q4,
                q5,
                base_v,
                scale0_v,
                scale1_v,
            );
            alp_convert_and_store_f32_group::<_, HAS_FACTOR>(
                simd,
                &mut out_quad[3],
                q6,
                q7,
                base_v,
                scale0_v,
                scale1_v,
            );
        }
        dst_quads.len() * 4
    }

    dispatch!(level, simd => run::<_, HAS_FACTOR>(simd, src, dst_groups, base, scale0, scale1))
}

#[inline(never)]
fn alp_f32_w8<const HAS_FACTOR: bool>(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u8; 32]],
    base: i32,
    scale0: f32,
    scale1: f32,
) {
    #[inline(always)]
    fn run<S: Simd, const HAS_FACTOR: bool>(
        simd: S,
        src: &[u8],
        dst_groups: &mut [[u8; 32]],
        base: i32,
        scale0: f32,
        scale1: f32,
    ) {
        let total_groups = dst_groups.len();
        let (dst_pairs, dst_rem) = dst_groups.as_chunks_mut::<2>();
        let (src_16, _) = src[..dst_pairs.len() * 16].as_chunks::<16>();
        let base_v = u32x4::splat(simd, base.cast_unsigned());
        let scale0_v = f32x4::splat(simd, scale0);
        let scale1_v = f32x4::splat(simd, scale1);

        for (in_chunk, out_pair) in src_16.iter().zip(dst_pairs.iter_mut()) {
            let raw = u8x16::load_array_ref(simd, in_chunk);
            let (w0, w1) = raw.widen();
            let (q0, q1) = w0.widen();
            let (q2, q3) = w1.widen();
            alp_convert_and_store_f32_group::<_, HAS_FACTOR>(
                simd,
                &mut out_pair[0],
                q0,
                q1,
                base_v,
                scale0_v,
                scale1_v,
            );
            alp_convert_and_store_f32_group::<_, HAS_FACTOR>(
                simd,
                &mut out_pair[1],
                q2,
                q3,
                base_v,
                scale0_v,
                scale1_v,
            );
        }

        if let Some(last_dst) = dst_rem.first_mut() {
            let tail_src = &src[(total_groups - 1) * 8..total_groups * 8];
            let (lanes, _) = last_dst.as_chunks_mut::<4>();
            let base_u32 = base.cast_unsigned();
            for (slot, &b) in lanes.iter_mut().zip(tail_src) {
                *slot = alp_scalar_f32(u32::from(b), base_u32, scale0, scale1, HAS_FACTOR);
            }
        }
    }

    dispatch!(level, simd => run::<_, HAS_FACTOR>(simd, src, dst_groups, base, scale0, scale1));
}

#[inline(never)]
fn alp_f32_w16<const HAS_FACTOR: bool>(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u8; 32]],
    base: i32,
    scale0: f32,
    scale1: f32,
) {
    #[inline(always)]
    fn run<S: Simd, const HAS_FACTOR: bool>(
        simd: S,
        src: &[u8],
        dst_groups: &mut [[u8; 32]],
        base: i32,
        scale0: f32,
        scale1: f32,
    ) {
        let (src_16, _) = src[..dst_groups.len() * 16].as_chunks::<16>();
        let base_v = u32x4::splat(simd, base.cast_unsigned());
        let scale0_v = f32x4::splat(simd, scale0);
        let scale1_v = f32x4::splat(simd, scale1);

        for (in_chunk, out_group) in src_16.iter().zip(dst_groups.iter_mut()) {
            let raw: u16x8<S> = u8x16::load_array_ref(simd, in_chunk).bitcast();
            let (lo, hi) = raw.widen();
            alp_convert_and_store_f32_group::<_, HAS_FACTOR>(
                simd, out_group, lo, hi, base_v, scale0_v, scale1_v,
            );
        }
    }

    dispatch!(level, simd => run::<_, HAS_FACTOR>(simd, src, dst_groups, base, scale0, scale1));
}

#[inline(never)]
fn alp_f32_w32<const HAS_FACTOR: bool>(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u8; 32]],
    base: i32,
    scale0: f32,
    scale1: f32,
) {
    #[inline(always)]
    fn run<S: Simd, const HAS_FACTOR: bool>(
        simd: S,
        src: &[u8],
        dst_groups: &mut [[u8; 32]],
        base: i32,
        scale0: f32,
        scale1: f32,
    ) {
        let (src_32, _) = src[..dst_groups.len() * 32].as_chunks::<32>();
        let base_v = u32x4::splat(simd, base.cast_unsigned());
        let scale0_v = f32x4::splat(simd, scale0);
        let scale1_v = f32x4::splat(simd, scale1);

        for (in_chunk, out_group) in src_32.iter().zip(dst_groups.iter_mut()) {
            let lo: u32x4<S> = u8x16::from_slice(simd, &in_chunk[0..16]).bitcast();
            let hi: u32x4<S> = u8x16::from_slice(simd, &in_chunk[16..32]).bitcast();
            alp_convert_and_store_f32_group::<_, HAS_FACTOR>(
                simd, out_group, lo, hi, base_v, scale0_v, scale1_v,
            );
        }
    }

    dispatch!(level, simd => run::<_, HAS_FACTOR>(simd, src, dst_groups, base, scale0, scale1));
}

#[inline(never)]
fn alp_table_f32<const HAS_FACTOR: bool>(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u8; 32]],
    plan: &UnpackPlanU32,
    base: i32,
    scale0: f32,
    scale1: f32,
) -> usize {
    #[inline(always)]
    fn run<S: Simd, const HAS_FACTOR: bool>(
        simd: S,
        src: &[u8],
        dst_groups: &mut [[u8; 32]],
        plan: &UnpackPlanU32,
        base: i32,
        scale0: f32,
        scale1: f32,
    ) -> usize {
        let base_v = u32x4::splat(simd, base.cast_unsigned());
        let scale0_v = f32x4::splat(simd, scale0);
        let scale1_v = f32x4::splat(simd, scale1);
        unpack_plan_u32_loop(simd, src, dst_groups, plan, |dst_group, lo, hi| {
            alp_convert_and_store_f32_group::<_, HAS_FACTOR>(
                simd, dst_group, lo, hi, base_v, scale0_v, scale1_v,
            );
        })
    }

    dispatch!(level, simd => run::<_, HAS_FACTOR>(simd, src, dst_groups, plan, base, scale0, scale1))
}

#[inline(never)]
fn alp_table_f32_wide<const HAS_FACTOR: bool>(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u8; 32]],
    plan: &UnpackPlanU64,
    base: i32,
    scale0: f32,
    scale1: f32,
) -> usize {
    #[inline(always)]
    fn run<S: Simd, const HAS_FACTOR: bool>(
        simd: S,
        src: &[u8],
        dst_groups: &mut [[u8; 32]],
        plan: &UnpackPlanU64,
        base: i32,
        scale0: f32,
        scale1: f32,
    ) -> usize {
        let base_v = u32x4::splat(simd, base.cast_unsigned());
        let scale0_v = f32x4::splat(simd, scale0);
        let scale1_v = f32x4::splat(simd, scale1);
        unpack_plan_u64_loop(simd, src, dst_groups, plan, |dst_group, p0, p1, p2, p3| {
            let lo = p0.narrow(p1);
            let hi = p2.narrow(p3);
            alp_convert_and_store_f32_group::<_, HAS_FACTOR>(
                simd, dst_group, lo, hi, base_v, scale0_v, scale1_v,
            );
        })
    }

    dispatch!(level, simd => run::<_, HAS_FACTOR>(simd, src, dst_groups, plan, base, scale0, scale1))
}

fn alp_tail_f32<const HAS_FACTOR: bool>(
    src: &[u8],
    dst_groups: &mut [[u8; 32]],
    bit_width: u8,
    base: i32,
    scale0: f32,
    scale1: f32,
) {
    let w = usize::from(bit_width);
    debug_assert!((1..=31).contains(&w));
    let needed = dst_groups.len() * w;
    assert!(src.len() >= needed);
    let base_u32 = base.cast_unsigned();
    for (src_group, dst_group) in src[..needed].chunks_exact(w).zip(dst_groups.iter_mut()) {
        let deltas = unpack_group_u32_scalar(src_group, bit_width);
        let (lanes, _) = dst_group.as_chunks_mut::<4>();
        for (slot, delta) in lanes.iter_mut().zip(deltas) {
            *slot = alp_scalar_f32(delta, base_u32, scale0, scale1, HAS_FACTOR);
        }
    }
}

fn alp_scalar_f32_special<const HAS_FACTOR: bool>(
    src: &[u8],
    dst_groups: &mut [[u8; 32]],
    bit_width: u8,
    base: i32,
    scale0: f32,
    scale1: f32,
) {
    let base_u32 = base.cast_unsigned();
    let (lanes, _) = dst_groups.as_flattened_mut().as_chunks_mut::<4>();
    match bit_width {
        0 => {
            let val = alp_scalar_f32(0, base_u32, scale0, scale1, HAS_FACTOR);
            lanes.fill(val);
        }
        32 => {
            let (raw_lanes, _) = src[..lanes.len() * 4].as_chunks::<4>();
            for (slot, &raw) in lanes.iter_mut().zip(raw_lanes) {
                *slot = alp_scalar_f32(
                    u32::from_le_bytes(raw),
                    base_u32,
                    scale0,
                    scale1,
                    HAS_FACTOR,
                );
            }
        }
        _ => alp_tail_f32::<HAS_FACTOR>(src, dst_groups, bit_width, base, scale0, scale1),
    }
}

#[inline]
fn unpack_alp_f32_dispatch<const HAS_FACTOR: bool>(
    src: &[u8],
    dst: &mut [u8],
    bit_width: u8,
    base: i32,
    scale0: f32,
    scale1: f32,
) {
    assert!(dst.len().is_multiple_of(32));
    assert!(bit_width <= 32, "bit_width {bit_width} exceeds 32");
    let total_groups = dst.len() / 32;
    let width = usize::from(bit_width);
    assert!(src.len() >= total_groups * width);
    if total_groups == 0 {
        return;
    }

    let level = Level::new();
    let use_simd = has_simd_bitpack(level);
    let (dst_groups, _) = dst.as_chunks_mut::<32>();

    if !use_simd {
        alp_scalar_f32_special::<HAS_FACTOR>(src, dst_groups, bit_width, base, scale0, scale1);
        return;
    }

    match bit_width {
        0 => {
            fill_alp_const_f32::<HAS_FACTOR>(level, dst_groups, base, scale0, scale1);
            return;
        }
        8 => {
            alp_f32_w8::<HAS_FACTOR>(level, src, dst_groups, base, scale0, scale1);
            return;
        }
        16 => {
            alp_f32_w16::<HAS_FACTOR>(level, src, dst_groups, base, scale0, scale1);
            return;
        }
        32 => {
            alp_f32_w32::<HAS_FACTOR>(level, src, dst_groups, base, scale0, scale1);
            return;
        }
        _ => {}
    }

    let done_groups = if bit_width == 4 && total_groups >= 4 {
        alp_f32_w4::<HAS_FACTOR>(level, src, dst_groups, base, scale0, scale1)
    } else if bit_width <= 25 {
        alp_table_f32::<HAS_FACTOR>(
            level,
            src,
            dst_groups,
            &PLANS_U32[width - 1],
            base,
            scale0,
            scale1,
        )
    } else {
        alp_table_f32_wide::<HAS_FACTOR>(
            level,
            src,
            dst_groups,
            &PLANS_U64[width - 26],
            base,
            scale0,
            scale1,
        )
    };

    if done_groups < total_groups {
        alp_tail_f32::<HAS_FACTOR>(
            &src[done_groups * width..],
            &mut dst_groups[done_groups..],
            bit_width,
            base,
            scale0,
            scale1,
        );
    }
}

#[inline]
pub(super) fn unpack_alp_f32_impl(
    src: &[u8],
    dst: &mut [u8],
    bit_width: u8,
    base: i32,
    scale0: f32,
    scale1: f32,
) {
    if scale0.to_bits() == 1.0_f32.to_bits() {
        unpack_alp_f32_dispatch::<false>(src, dst, bit_width, base, scale0, scale1);
    } else {
        unpack_alp_f32_dispatch::<true>(src, dst, bit_width, base, scale0, scale1);
    }
}

#[inline]
fn fill_alp_const_f64<const HAS_FACTOR: bool>(
    level: Level,
    dst_groups: &mut [[u8; 64]],
    base: i64,
    scale0: f64,
    scale1: f64,
) {
    #[inline(always)]
    fn run<S: Simd>(simd: S, dst_groups: &mut [[u8; 64]], bits: u64) {
        let v = u64x2::splat(simd, bits).bitcast::<u8x16<S>>();
        for dst_group in dst_groups {
            v.store_slice(&mut dst_group[0..16]);
            v.store_slice(&mut dst_group[16..32]);
            v.store_slice(&mut dst_group[32..48]);
            v.store_slice(&mut dst_group[48..64]);
        }
    }

    let bits = u64::from_le_bytes(alp_scalar_f64(
        0,
        base.cast_unsigned(),
        scale0,
        scale1,
        HAS_FACTOR,
    ));
    dispatch!(level, simd => run(simd, dst_groups, bits));
}

#[inline(never)]
fn alp_f64_w8<const HAS_FACTOR: bool>(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u8; 64]],
    base: i64,
    scale0: f64,
    scale1: f64,
) {
    #[inline(always)]
    fn run<S: Simd, const HAS_FACTOR: bool>(
        simd: S,
        src: &[u8],
        dst_groups: &mut [[u8; 64]],
        base: i64,
        scale0: f64,
        scale1: f64,
    ) {
        let total_groups = dst_groups.len();
        let (dst_pairs, dst_rem) = dst_groups.as_chunks_mut::<2>();
        let (src_16, _) = src[..dst_pairs.len() * 16].as_chunks::<16>();
        let base_v = u64x2::splat(simd, base.cast_unsigned());
        let scale0_v = f64x2::splat(simd, scale0);
        let scale1_v = f64x2::splat(simd, scale1);

        for (in_chunk, out_pair) in src_16.iter().zip(dst_pairs.iter_mut()) {
            let raw = u8x16::load_array_ref(simd, in_chunk);
            let (w0, w1) = raw.widen();
            let (q0, q1) = w0.widen();
            let (p0, p1) = q0.widen();
            let (p2, p3) = q1.widen();
            alp_convert_and_store_f64_group::<_, HAS_FACTOR>(
                simd,
                &mut out_pair[0],
                p0,
                p1,
                p2,
                p3,
                base_v,
                scale0_v,
                scale1_v,
            );
            let (q2, q3) = w1.widen();
            let (p4, p5) = q2.widen();
            let (p6, p7) = q3.widen();
            alp_convert_and_store_f64_group::<_, HAS_FACTOR>(
                simd,
                &mut out_pair[1],
                p4,
                p5,
                p6,
                p7,
                base_v,
                scale0_v,
                scale1_v,
            );
        }

        if let Some(last_dst) = dst_rem.first_mut() {
            let tail_src = &src[(total_groups - 1) * 8..total_groups * 8];
            let (lanes, _) = last_dst.as_chunks_mut::<8>();
            let base_u64 = base.cast_unsigned();
            for (slot, &b) in lanes.iter_mut().zip(tail_src) {
                *slot = alp_scalar_f64(u64::from(b), base_u64, scale0, scale1, HAS_FACTOR);
            }
        }
    }

    dispatch!(level, simd => run::<_, HAS_FACTOR>(simd, src, dst_groups, base, scale0, scale1));
}

#[inline(never)]
fn alp_f64_w16<const HAS_FACTOR: bool>(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u8; 64]],
    base: i64,
    scale0: f64,
    scale1: f64,
) {
    #[inline(always)]
    fn run<S: Simd, const HAS_FACTOR: bool>(
        simd: S,
        src: &[u8],
        dst_groups: &mut [[u8; 64]],
        base: i64,
        scale0: f64,
        scale1: f64,
    ) {
        let (src_16, _) = src[..dst_groups.len() * 16].as_chunks::<16>();
        let base_v = u64x2::splat(simd, base.cast_unsigned());
        let scale0_v = f64x2::splat(simd, scale0);
        let scale1_v = f64x2::splat(simd, scale1);

        for (in_chunk, out_group) in src_16.iter().zip(dst_groups.iter_mut()) {
            let raw: u16x8<S> = u8x16::load_array_ref(simd, in_chunk).bitcast();
            let (lo, hi) = raw.widen();
            let (p0, p1) = lo.widen();
            let (p2, p3) = hi.widen();
            alp_convert_and_store_f64_group::<_, HAS_FACTOR>(
                simd, out_group, p0, p1, p2, p3, base_v, scale0_v, scale1_v,
            );
        }
    }

    dispatch!(level, simd => run::<_, HAS_FACTOR>(simd, src, dst_groups, base, scale0, scale1));
}

#[inline(never)]
fn alp_f64_w32<const HAS_FACTOR: bool>(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u8; 64]],
    base: i64,
    scale0: f64,
    scale1: f64,
) {
    #[inline(always)]
    fn run<S: Simd, const HAS_FACTOR: bool>(
        simd: S,
        src: &[u8],
        dst_groups: &mut [[u8; 64]],
        base: i64,
        scale0: f64,
        scale1: f64,
    ) {
        let (src_32, _) = src[..dst_groups.len() * 32].as_chunks::<32>();
        let base_v = u64x2::splat(simd, base.cast_unsigned());
        let scale0_v = f64x2::splat(simd, scale0);
        let scale1_v = f64x2::splat(simd, scale1);

        for (in_chunk, out_group) in src_32.iter().zip(dst_groups.iter_mut()) {
            let lo: u32x4<S> = u8x16::from_slice(simd, &in_chunk[0..16]).bitcast();
            let hi: u32x4<S> = u8x16::from_slice(simd, &in_chunk[16..32]).bitcast();
            let (p0, p1) = lo.widen();
            let (p2, p3) = hi.widen();
            alp_convert_and_store_f64_group::<_, HAS_FACTOR>(
                simd, out_group, p0, p1, p2, p3, base_v, scale0_v, scale1_v,
            );
        }
    }

    dispatch!(level, simd => run::<_, HAS_FACTOR>(simd, src, dst_groups, base, scale0, scale1));
}

#[inline(never)]
fn alp_f64_w64<const HAS_FACTOR: bool>(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u8; 64]],
    base: i64,
    scale0: f64,
    scale1: f64,
) {
    #[inline(always)]
    fn run<S: Simd, const HAS_FACTOR: bool>(
        simd: S,
        src: &[u8],
        dst_groups: &mut [[u8; 64]],
        base: i64,
        scale0: f64,
        scale1: f64,
    ) {
        let (src_64, _) = src[..dst_groups.len() * 64].as_chunks::<64>();
        let base_v = u64x2::splat(simd, base.cast_unsigned());
        let scale0_v = f64x2::splat(simd, scale0);
        let scale1_v = f64x2::splat(simd, scale1);

        for (in_chunk, out_group) in src_64.iter().zip(dst_groups.iter_mut()) {
            let p0: u64x2<S> = u8x16::from_slice(simd, &in_chunk[0..16]).bitcast();
            let p1: u64x2<S> = u8x16::from_slice(simd, &in_chunk[16..32]).bitcast();
            let p2: u64x2<S> = u8x16::from_slice(simd, &in_chunk[32..48]).bitcast();
            let p3: u64x2<S> = u8x16::from_slice(simd, &in_chunk[48..64]).bitcast();
            alp_convert_and_store_f64_group::<_, HAS_FACTOR>(
                simd, out_group, p0, p1, p2, p3, base_v, scale0_v, scale1_v,
            );
        }
    }

    dispatch!(level, simd => run::<_, HAS_FACTOR>(simd, src, dst_groups, base, scale0, scale1));
}

#[inline(never)]
fn alp_table_f64_narrow<const HAS_FACTOR: bool>(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u8; 64]],
    plan: &UnpackPlanU32,
    base: i64,
    scale0: f64,
    scale1: f64,
) -> usize {
    #[inline(always)]
    fn run<S: Simd, const HAS_FACTOR: bool>(
        simd: S,
        src: &[u8],
        dst_groups: &mut [[u8; 64]],
        plan: &UnpackPlanU32,
        base: i64,
        scale0: f64,
        scale1: f64,
    ) -> usize {
        let base_v = u64x2::splat(simd, base.cast_unsigned());
        let scale0_v = f64x2::splat(simd, scale0);
        let scale1_v = f64x2::splat(simd, scale1);
        unpack_plan_u32_loop(simd, src, dst_groups, plan, |dst_group, lo, hi| {
            let (p0, p1) = lo.widen();
            let (p2, p3) = hi.widen();
            alp_convert_and_store_f64_group::<_, HAS_FACTOR>(
                simd, dst_group, p0, p1, p2, p3, base_v, scale0_v, scale1_v,
            );
        })
    }

    dispatch!(level, simd => run::<_, HAS_FACTOR>(simd, src, dst_groups, plan, base, scale0, scale1))
}

#[inline(never)]
fn alp_table_f64_wide<const HAS_FACTOR: bool>(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u8; 64]],
    plan: &UnpackPlanU64,
    base: i64,
    scale0: f64,
    scale1: f64,
) -> usize {
    #[inline(always)]
    fn run<S: Simd, const HAS_FACTOR: bool>(
        simd: S,
        src: &[u8],
        dst_groups: &mut [[u8; 64]],
        plan: &UnpackPlanU64,
        base: i64,
        scale0: f64,
        scale1: f64,
    ) -> usize {
        let base_v = u64x2::splat(simd, base.cast_unsigned());
        let scale0_v = f64x2::splat(simd, scale0);
        let scale1_v = f64x2::splat(simd, scale1);
        unpack_plan_u64_loop(simd, src, dst_groups, plan, |dst_group, p0, p1, p2, p3| {
            alp_convert_and_store_f64_group::<_, HAS_FACTOR>(
                simd, dst_group, p0, p1, p2, p3, base_v, scale0_v, scale1_v,
            );
        })
    }

    dispatch!(level, simd => run::<_, HAS_FACTOR>(simd, src, dst_groups, plan, base, scale0, scale1))
}

fn alp_tail_f64<const HAS_FACTOR: bool>(
    src: &[u8],
    dst_groups: &mut [[u8; 64]],
    bit_width: u8,
    base: i64,
    scale0: f64,
    scale1: f64,
) {
    let w = usize::from(bit_width);
    debug_assert!((1..=63).contains(&w));
    let needed = dst_groups.len() * w;
    assert!(src.len() >= needed);
    let base_u64 = base.cast_unsigned();
    for (src_group, dst_group) in src[..needed].chunks_exact(w).zip(dst_groups.iter_mut()) {
        let deltas = unpack_group_u64_scalar(src_group, bit_width);
        let (lanes, _) = dst_group.as_chunks_mut::<8>();
        for (slot, delta) in lanes.iter_mut().zip(deltas) {
            *slot = alp_scalar_f64(delta, base_u64, scale0, scale1, HAS_FACTOR);
        }
    }
}

fn alp_scalar_f64_special<const HAS_FACTOR: bool>(
    src: &[u8],
    dst_groups: &mut [[u8; 64]],
    bit_width: u8,
    base: i64,
    scale0: f64,
    scale1: f64,
) {
    let base_u64 = base.cast_unsigned();
    let (lanes, _) = dst_groups.as_flattened_mut().as_chunks_mut::<8>();
    match bit_width {
        0 => {
            let val = alp_scalar_f64(0, base_u64, scale0, scale1, HAS_FACTOR);
            lanes.fill(val);
        }
        64 => {
            let (raw_lanes, _) = src[..lanes.len() * 8].as_chunks::<8>();
            for (slot, &raw) in lanes.iter_mut().zip(raw_lanes) {
                *slot = alp_scalar_f64(
                    u64::from_le_bytes(raw),
                    base_u64,
                    scale0,
                    scale1,
                    HAS_FACTOR,
                );
            }
        }
        _ => alp_tail_f64::<HAS_FACTOR>(src, dst_groups, bit_width, base, scale0, scale1),
    }
}

#[inline]
fn unpack_alp_f64_dispatch<const HAS_FACTOR: bool>(
    src: &[u8],
    dst: &mut [u8],
    bit_width: u8,
    base: i64,
    scale0: f64,
    scale1: f64,
) {
    assert!(dst.len().is_multiple_of(64));
    assert!(bit_width <= 64, "bit_width {bit_width} exceeds 64");
    let total_groups = dst.len() / 64;
    let width = usize::from(bit_width);
    assert!(src.len() >= total_groups * width);
    if total_groups == 0 {
        return;
    }

    let level = Level::new();
    let use_simd = has_simd_bitpack(level);
    let (dst_groups, _) = dst.as_chunks_mut::<64>();

    if !use_simd {
        alp_scalar_f64_special::<HAS_FACTOR>(src, dst_groups, bit_width, base, scale0, scale1);
        return;
    }

    match bit_width {
        0 => {
            fill_alp_const_f64::<HAS_FACTOR>(level, dst_groups, base, scale0, scale1);
            return;
        }
        8 => {
            alp_f64_w8::<HAS_FACTOR>(level, src, dst_groups, base, scale0, scale1);
            return;
        }
        16 => {
            alp_f64_w16::<HAS_FACTOR>(level, src, dst_groups, base, scale0, scale1);
            return;
        }
        32 => {
            alp_f64_w32::<HAS_FACTOR>(level, src, dst_groups, base, scale0, scale1);
            return;
        }
        64 => {
            alp_f64_w64::<HAS_FACTOR>(level, src, dst_groups, base, scale0, scale1);
            return;
        }
        _ => {}
    }

    let done_groups = if bit_width >= 58 {
        0
    } else if bit_width <= 25 {
        alp_table_f64_narrow::<HAS_FACTOR>(
            level,
            src,
            dst_groups,
            &PLANS_U32[width - 1],
            base,
            scale0,
            scale1,
        )
    } else {
        alp_table_f64_wide::<HAS_FACTOR>(
            level,
            src,
            dst_groups,
            &PLANS_U64[width - 26],
            base,
            scale0,
            scale1,
        )
    };

    if done_groups < total_groups {
        alp_tail_f64::<HAS_FACTOR>(
            &src[done_groups * width..],
            &mut dst_groups[done_groups..],
            bit_width,
            base,
            scale0,
            scale1,
        );
    }
}

#[inline]
pub(super) fn unpack_alp_f64_impl(
    src: &[u8],
    dst: &mut [u8],
    bit_width: u8,
    base: i64,
    scale0: f64,
    scale1: f64,
) {
    if scale0.to_bits() == 1.0_f64.to_bits() {
        unpack_alp_f64_dispatch::<false>(src, dst, bit_width, base, scale0, scale1);
    } else {
        unpack_alp_f64_dispatch::<true>(src, dst, bit_width, base, scale0, scale1);
    }
}

// ---------------------------------------------------------------------------------------
// Fused RLE dictionary filter kernels: equality and <= 128-entry bitset membership

/// Evaluates 16 unpacked dictionary indices into a 16-lane SIMD mask without staging to memory.
trait PackedMaskEval<S: Simd> {
    fn eval_u8x16(&self, simd: S, v: u8x16<S>) -> mask8x16<S>;
    fn eval_u16x8_pair(&self, simd: S, a: u16x8<S>, b: u16x8<S>) -> mask8x16<S>;
    fn eval_u32x4_quad(
        &self,
        simd: S,
        lo0: u32x4<S>,
        hi0: u32x4<S>,
        lo1: u32x4<S>,
        hi1: u32x4<S>,
    ) -> mask8x16<S>;
}

/// Evaluates `index == target`. Callers guarantee `target <= max_possible_for_width` so
/// narrowing `target` to `u8` / `u16` on `W = 4, 8, 16` is exact.
struct EqEval<S: Simd> {
    bytes: u8x16<S>,
    halves: u16x8<S>,
    words: u32x4<S>,
}

impl<S: Simd> EqEval<S> {
    #[inline(always)]
    fn new(simd: S, target: u32) -> Self {
        Self {
            bytes: u8x16::splat(simd, (target & 0xFF) as u8),
            halves: u16x8::splat(simd, (target & 0xFFFF) as u16),
            words: u32x4::splat(simd, target),
        }
    }
}

impl<S: Simd> PackedMaskEval<S> for EqEval<S> {
    #[inline(always)]
    fn eval_u8x16(&self, _simd: S, v: u8x16<S>) -> mask8x16<S> {
        v.simd_eq(self.bytes)
    }

    #[inline(always)]
    fn eval_u16x8_pair(&self, _simd: S, a: u16x8<S>, b: u16x8<S>) -> mask8x16<S> {
        a.simd_eq(self.halves).narrow(b.simd_eq(self.halves))
    }

    #[inline(always)]
    fn eval_u32x4_quad(
        &self,
        _simd: S,
        lo0: u32x4<S>,
        hi0: u32x4<S>,
        lo1: u32x4<S>,
        hi1: u32x4<S>,
    ) -> mask8x16<S> {
        let m01 = lo0.simd_eq(self.words).narrow(hi0.simd_eq(self.words));
        let m23 = lo1.simd_eq(self.words).narrow(hi1.simd_eq(self.words));
        m01.narrow(m23)
    }
}

/// Evaluates membership of `< 128` indices in a 128-bit bitset via two 16-byte shuffles.
/// When `CHECKED`, callers update `max` on the unnarrowed integer lanes before narrowing so
/// out-of-range values `>= max_exclusive` are always detected.
struct Bitset128Eval<S: Simd> {
    byte_table: u8x16<S>,
    bit_mask_table: u8x16<S>,
    seven: u8x16<S>,
    zero: u8x16<S>,
}

impl<S: Simd> Bitset128Eval<S> {
    #[inline(always)]
    fn new(simd: S, words: [u64; 2]) -> Self {
        let words_le = [words[0].to_le(), words[1].to_le()];
        Self {
            byte_table: u64x2::from_slice(simd, &words_le).bitcast(),
            bit_mask_table: u8x16::load_array_ref(
                simd,
                &[1, 2, 4, 8, 16, 32, 64, 128, 0, 0, 0, 0, 0, 0, 0, 0],
            ),
            seven: u8x16::splat(simd, 7),
            zero: u8x16::splat(simd, 0),
        }
    }
}

impl<S: Simd> PackedMaskEval<S> for Bitset128Eval<S> {
    #[inline(always)]
    fn eval_u8x16(&self, _simd: S, v: u8x16<S>) -> mask8x16<S> {
        let byte_val = self.byte_table.swizzle_dyn(v >> 3);
        let bit_mask = self.bit_mask_table.swizzle_dyn(v & self.seven);
        (byte_val & bit_mask).simd_ne(self.zero)
    }

    #[inline(always)]
    fn eval_u16x8_pair(&self, simd: S, a: u16x8<S>, b: u16x8<S>) -> mask8x16<S> {
        self.eval_u8x16(simd, a.narrow(b))
    }

    #[inline(always)]
    fn eval_u32x4_quad(
        &self,
        simd: S,
        lo0: u32x4<S>,
        hi0: u32x4<S>,
        lo1: u32x4<S>,
        hi1: u32x4<S>,
    ) -> mask8x16<S> {
        let idx = lo0.narrow(hi0).narrow(lo1.narrow(hi1));
        self.eval_u8x16(simd, idx)
    }
}

#[inline(always)]
fn pack_mask8x16_quad<S: Simd>(
    simd: S,
    q0: mask8x16<S>,
    q1: mask8x16<S>,
    q2: mask8x16<S>,
    q3: mask8x16<S>,
) -> u64 {
    simd.combine_mask8x32(simd.combine_mask8x16(q0, q1), simd.combine_mask8x16(q2, q3))
        .to_bitmask()
}

#[inline(always)]
fn and_word_slot(dst_word: &mut [u8; 8], word: u64) {
    *dst_word = (u64::from_le_bytes(*dst_word) & word).to_le_bytes();
}

#[inline(always)]
fn eval_w4_core<S: Simd, E: PackedMaskEval<S>, const CHECKED: bool>(
    simd: S,
    src: &[u8],
    dst_words: &mut [[u8; 8]],
    eval: &E,
) -> (usize, u32) {
    let (src_32, _) = src[..dst_words.len() * 32].as_chunks::<32>();
    let mask = u8x16::splat(simd, 0x0F);
    let mut max_v = u8x16::splat(simd, 0);

    for (in_chunk, dst_word) in src_32.iter().zip(dst_words.iter_mut()) {
        let r0 = u8x16::from_slice(simd, &in_chunk[0..16]);
        let r1 = u8x16::from_slice(simd, &in_chunk[16..32]);
        let lo0 = r0 & mask;
        let hi0 = r0 >> 4;
        let b0 = lo0.zip_low(hi0);
        let b1 = lo0.zip_high(hi0);
        let lo1 = r1 & mask;
        let hi1 = r1 >> 4;
        let b2 = lo1.zip_low(hi1);
        let b3 = lo1.zip_high(hi1);
        if CHECKED {
            max_v = max_v.max(b0).max(b1).max(b2).max(b3);
        }
        let q0 = eval.eval_u8x16(simd, b0);
        let q1 = eval.eval_u8x16(simd, b1);
        let q2 = eval.eval_u8x16(simd, b2);
        let q3 = eval.eval_u8x16(simd, b3);
        and_word_slot(dst_word, pack_mask8x16_quad(simd, q0, q1, q2, q3));
    }

    let observed_max = if CHECKED {
        u32::from(max_v.reduce_max())
    } else {
        0
    };
    (dst_words.len(), observed_max)
}

#[inline(always)]
fn eval_w8_core<S: Simd, E: PackedMaskEval<S>, const CHECKED: bool>(
    simd: S,
    src: &[u8],
    dst_words: &mut [[u8; 8]],
    eval: &E,
) -> (usize, u32) {
    let (src_64, _) = src[..dst_words.len() * 64].as_chunks::<64>();
    let mut max_v = u8x16::splat(simd, 0);

    for (in_chunk, dst_word) in src_64.iter().zip(dst_words.iter_mut()) {
        let b0 = u8x16::from_slice(simd, &in_chunk[0..16]);
        let b1 = u8x16::from_slice(simd, &in_chunk[16..32]);
        let b2 = u8x16::from_slice(simd, &in_chunk[32..48]);
        let b3 = u8x16::from_slice(simd, &in_chunk[48..64]);
        if CHECKED {
            max_v = max_v.max(b0).max(b1).max(b2).max(b3);
        }
        let q0 = eval.eval_u8x16(simd, b0);
        let q1 = eval.eval_u8x16(simd, b1);
        let q2 = eval.eval_u8x16(simd, b2);
        let q3 = eval.eval_u8x16(simd, b3);
        and_word_slot(dst_word, pack_mask8x16_quad(simd, q0, q1, q2, q3));
    }

    let observed_max = if CHECKED {
        u32::from(max_v.reduce_max())
    } else {
        0
    };
    (dst_words.len(), observed_max)
}

#[inline(always)]
fn eval_w16_core<S: Simd, E: PackedMaskEval<S>, const CHECKED: bool>(
    simd: S,
    src: &[u8],
    dst_words: &mut [[u8; 8]],
    eval: &E,
) -> (usize, u32) {
    let (src_128, _) = src[..dst_words.len() * 128].as_chunks::<128>();
    let mut max_v = u16x8::splat(simd, 0);

    for (in_chunk, dst_word) in src_128.iter().zip(dst_words.iter_mut()) {
        let (lanes, _) = in_chunk.as_chunks::<16>();
        let mut load_pair = |idx: usize| -> mask8x16<S> {
            let a: u16x8<S> = u8x16::load_array_ref(simd, &lanes[idx]).bitcast();
            let b: u16x8<S> = u8x16::load_array_ref(simd, &lanes[idx + 1]).bitcast();
            if CHECKED {
                max_v = max_v.max(a).max(b);
            }
            eval.eval_u16x8_pair(simd, a, b)
        };
        let q0 = load_pair(0);
        let q1 = load_pair(2);
        let q2 = load_pair(4);
        let q3 = load_pair(6);
        and_word_slot(dst_word, pack_mask8x16_quad(simd, q0, q1, q2, q3));
    }

    let observed_max = if CHECKED {
        u32::from(max_v.reduce_max())
    } else {
        0
    };
    (dst_words.len(), observed_max)
}

#[inline(always)]
fn eval_w32_core<S: Simd, E: PackedMaskEval<S>, const CHECKED: bool>(
    simd: S,
    src: &[u8],
    dst_words: &mut [[u8; 8]],
    eval: &E,
) -> (usize, u32) {
    let (src_256, _) = src[..dst_words.len() * 256].as_chunks::<256>();
    let mut max_lo = u32x4::splat(simd, 0);
    let mut max_hi = u32x4::splat(simd, 0);

    for (in_chunk, dst_word) in src_256.iter().zip(dst_words.iter_mut()) {
        let (lanes, _) = in_chunk.as_chunks::<16>();
        let mut load_quad = |idx: usize| -> mask8x16<S> {
            let lo0: u32x4<S> = u8x16::load_array_ref(simd, &lanes[idx]).bitcast();
            let hi0: u32x4<S> = u8x16::load_array_ref(simd, &lanes[idx + 1]).bitcast();
            let lo1: u32x4<S> = u8x16::load_array_ref(simd, &lanes[idx + 2]).bitcast();
            let hi1: u32x4<S> = u8x16::load_array_ref(simd, &lanes[idx + 3]).bitcast();
            if CHECKED {
                max_lo = max_lo.max(lo0).max(lo1);
                max_hi = max_hi.max(hi0).max(hi1);
            }
            eval.eval_u32x4_quad(simd, lo0, hi0, lo1, hi1)
        };
        let q0 = load_quad(0);
        let q1 = load_quad(4);
        let q2 = load_quad(8);
        let q3 = load_quad(12);
        and_word_slot(dst_word, pack_mask8x16_quad(simd, q0, q1, q2, q3));
    }

    let observed_max = if CHECKED {
        max_lo.max(max_hi).reduce_max()
    } else {
        0
    };
    (dst_words.len(), observed_max)
}

/// Decodes 8 groups (64 values) per iteration for widths `1..=14` (`mid_byte == 0`) with
/// one bounds check per 64 values plus an end-aligned SIMD tail when `src.len() >= 16`.
#[inline(always)]
fn eval_table_u32_one_load<S: Simd, E: PackedMaskEval<S>, const CHECKED: bool>(
    simd: S,
    src: &[u8],
    dst_words: &mut [[u8; 8]],
    plan: &UnpackPlanU32,
    regs: PlanU32Regs<S>,
    eval: &E,
) -> (usize, u32) {
    let width = usize::from(plan.width);
    assert!((1..=14).contains(&width));
    let step = width * 8;
    let window = width * 7 + 16;
    assert!(step <= window);

    let mut max_lo = u32x4::splat(simd, 0);
    let mut max_hi = u32x4::splat(simd, 0);
    let mut s = src;
    let mut done = 0_usize;

    for dst_word in &mut *dst_words {
        if s.len() < window {
            break;
        }
        let mut decode_pair = |base: usize| -> mask8x16<S> {
            let r0 = u8x16::from_slice(simd, &s[base..base + 16]);
            let r1 = u8x16::from_slice(simd, &s[base + width..base + width + 16]);
            let (lo0, hi0) = regs.decode(r0, r0);
            let (lo1, hi1) = regs.decode(r1, r1);
            if CHECKED {
                max_lo = max_lo.max(lo0).max(lo1);
                max_hi = max_hi.max(hi0).max(hi1);
            }
            eval.eval_u32x4_quad(simd, lo0, hi0, lo1, hi1)
        };
        let q0 = decode_pair(0);
        let q1 = decode_pair(width * 2);
        let q2 = decode_pair(width * 4);
        let q3 = decode_pair(width * 6);
        and_word_slot(dst_word, pack_mask8x16_quad(simd, q0, q1, q2, q3));
        s = &s[step..];
        done += 1;
    }

    if done < dst_words.len()
        && let Some(end_bytes) = src.last_chunk::<16>()
    {
        let end_raw = u8x16::load_array_ref(simd, end_bytes);
        for dst_word in &mut dst_words[done..] {
            let mut decode_tail = |g: usize| -> (u32x4<S>, u32x4<S>) {
                let off = g * width;
                let (lo, hi) = if let Some(chunk) = s.get(off..off + 16) {
                    let raw = u8x16::from_slice(simd, chunk);
                    regs.decode(raw, raw)
                } else {
                    let delta = u8x16::splat(simd, (off + 16 - s.len()) as u8);
                    decode_u32_lanes(
                        end_raw,
                        end_raw,
                        regs.shuf_lo + delta,
                        regs.shift_lo,
                        regs.shuf_hi + delta,
                        regs.shift_hi,
                        regs.mask,
                    )
                };
                if CHECKED {
                    max_lo = max_lo.max(lo);
                    max_hi = max_hi.max(hi);
                }
                (lo, hi)
            };
            let (lo0, hi0) = decode_tail(0);
            let (lo1, hi1) = decode_tail(1);
            let q0 = eval.eval_u32x4_quad(simd, lo0, hi0, lo1, hi1);
            let (lo2, hi2) = decode_tail(2);
            let (lo3, hi3) = decode_tail(3);
            let q1 = eval.eval_u32x4_quad(simd, lo2, hi2, lo3, hi3);
            let (lo4, hi4) = decode_tail(4);
            let (lo5, hi5) = decode_tail(5);
            let q2 = eval.eval_u32x4_quad(simd, lo4, hi4, lo5, hi5);
            let (lo6, hi6) = decode_tail(6);
            let (lo7, hi7) = decode_tail(7);
            let q3 = eval.eval_u32x4_quad(simd, lo6, hi6, lo7, hi7);
            and_word_slot(dst_word, pack_mask8x16_quad(simd, q0, q1, q2, q3));
            s = &s[step..];
        }
        done = dst_words.len();
    }

    let observed_max = if CHECKED {
        max_lo.max(max_hi).reduce_max()
    } else {
        0
    };
    (done, observed_max)
}

/// Decodes 8 groups (64 values) per iteration for widths `15..=25` (`mid_byte > 0`) with
/// one bounds check per 64 values plus an end-aligned SIMD tail for the final chunk.
#[inline(always)]
fn eval_table_u32_two_loads<S: Simd, E: PackedMaskEval<S>, const CHECKED: bool>(
    simd: S,
    src: &[u8],
    dst_words: &mut [[u8; 8]],
    plan: &UnpackPlanU32,
    regs: PlanU32Regs<S>,
    eval: &E,
) -> (usize, u32) {
    let width = usize::from(plan.width);
    let mid_byte = usize::from(plan.mid_byte);
    assert!((15..=25).contains(&width));
    assert!((1..=12).contains(&mid_byte));
    let step = width * 8;
    let window = width * 7 + mid_byte + 16;
    assert!(step <= window);

    let mut max_lo = u32x4::splat(simd, 0);
    let mut max_hi = u32x4::splat(simd, 0);
    let mut s = src;
    let mut done = 0_usize;

    for dst_word in &mut *dst_words {
        if s.len() < window {
            break;
        }
        let mut decode_group = |base: usize| -> (u32x4<S>, u32x4<S>) {
            let raw_lo = u8x16::from_slice(simd, &s[base..base + 16]);
            let raw_hi = u8x16::from_slice(simd, &s[base + mid_byte..base + mid_byte + 16]);
            let (lo, hi) = regs.decode(raw_lo, raw_hi);
            if CHECKED {
                max_lo = max_lo.max(lo);
                max_hi = max_hi.max(hi);
            }
            (lo, hi)
        };
        let (lo0, hi0) = decode_group(0);
        let (lo1, hi1) = decode_group(width);
        let q0 = eval.eval_u32x4_quad(simd, lo0, hi0, lo1, hi1);
        let (lo2, hi2) = decode_group(width * 2);
        let (lo3, hi3) = decode_group(width * 3);
        let q1 = eval.eval_u32x4_quad(simd, lo2, hi2, lo3, hi3);
        let (lo4, hi4) = decode_group(width * 4);
        let (lo5, hi5) = decode_group(width * 5);
        let q2 = eval.eval_u32x4_quad(simd, lo4, hi4, lo5, hi5);
        let (lo6, hi6) = decode_group(width * 6);
        let (lo7, hi7) = decode_group(width * 7);
        let q3 = eval.eval_u32x4_quad(simd, lo6, hi6, lo7, hi7);
        and_word_slot(dst_word, pack_mask8x16_quad(simd, q0, q1, q2, q3));
        s = &s[step..];
        done += 1;
    }

    if done + 1 == dst_words.len()
        && let Some(end_bytes) = src.last_chunk::<16>()
    {
        let end_raw = u8x16::load_array_ref(simd, end_bytes);
        let mut decode_tail = |g: usize| -> (u32x4<S>, u32x4<S>) {
            let off_lo = g * width;
            let off_hi = off_lo + mid_byte;
            let (raw_lo, cur_lo) = if let Some(chunk) = s.get(off_lo..off_lo + 16) {
                (u8x16::from_slice(simd, chunk), regs.shuf_lo)
            } else {
                let delta = u8x16::splat(simd, (off_lo + 16 - s.len()) as u8);
                (end_raw, regs.shuf_lo + delta)
            };
            let (raw_hi, cur_hi) = if let Some(chunk) = s.get(off_hi..off_hi + 16) {
                (u8x16::from_slice(simd, chunk), regs.shuf_hi)
            } else {
                let delta = u8x16::splat(simd, (off_hi + 16 - s.len()) as u8);
                (end_raw, regs.shuf_hi + delta)
            };
            let (lo, hi) = decode_u32_lanes(
                raw_lo,
                raw_hi,
                cur_lo,
                regs.shift_lo,
                cur_hi,
                regs.shift_hi,
                regs.mask,
            );
            if CHECKED {
                max_lo = max_lo.max(lo);
                max_hi = max_hi.max(hi);
            }
            (lo, hi)
        };
        let (lo0, hi0) = decode_tail(0);
        let (lo1, hi1) = decode_tail(1);
        let q0 = eval.eval_u32x4_quad(simd, lo0, hi0, lo1, hi1);
        let (lo2, hi2) = decode_tail(2);
        let (lo3, hi3) = decode_tail(3);
        let q1 = eval.eval_u32x4_quad(simd, lo2, hi2, lo3, hi3);
        let (lo4, hi4) = decode_tail(4);
        let (lo5, hi5) = decode_tail(5);
        let q2 = eval.eval_u32x4_quad(simd, lo4, hi4, lo5, hi5);
        let (lo6, hi6) = decode_tail(6);
        let (lo7, hi7) = decode_tail(7);
        let q3 = eval.eval_u32x4_quad(simd, lo6, hi6, lo7, hi7);
        and_word_slot(
            &mut dst_words[done],
            pack_mask8x16_quad(simd, q0, q1, q2, q3),
        );
        done += 1;
    }

    let observed_max = if CHECKED {
        max_lo.max(max_hi).reduce_max()
    } else {
        0
    };
    (done, observed_max)
}

#[inline(always)]
fn eval_table_u32_core<S: Simd, E: PackedMaskEval<S>, const CHECKED: bool>(
    simd: S,
    src: &[u8],
    dst_words: &mut [[u8; 8]],
    plan: &UnpackPlanU32,
    eval: &E,
) -> (usize, u32) {
    let regs = PlanU32Regs::load(simd, plan);
    if plan.mid_byte == 0 {
        eval_table_u32_one_load::<S, E, CHECKED>(simd, src, dst_words, plan, regs, eval)
    } else {
        eval_table_u32_two_loads::<S, E, CHECKED>(simd, src, dst_words, plan, regs, eval)
    }
}

/// Decodes 8 groups (64 values) per iteration for wide `u32` widths `26..=31`.
#[inline(always)]
fn eval_table_u32_wide_core<S: Simd, E: PackedMaskEval<S>, const CHECKED: bool>(
    simd: S,
    src: &[u8],
    dst_words: &mut [[u8; 8]],
    plan: &UnpackPlanU64,
    eval: &E,
) -> (usize, u32) {
    let width = usize::from(plan.width);
    let max_base = usize::from(plan.max_base_byte);
    assert!((26..=31).contains(&width));
    assert!(max_base <= 42);
    let step = width * 8;
    let window = width * 7 + max_base + 16;
    assert!(step <= window);

    let [pp0, pp1, pp2, pp3] = plan.pairs;
    let (b0, b1, b2, b3) = (
        usize::from(pp0.base_byte),
        usize::from(pp1.base_byte),
        usize::from(pp2.base_byte),
        usize::from(pp3.base_byte),
    );
    assert!(b0 <= max_base && b1 <= max_base && b2 <= max_base && b3 <= max_base);
    let shuf0 = u8x16::load_array_ref(simd, &pp0.shuf);
    let shift0 = u64x2::load_array_ref(simd, &pp0.shift);
    let shuf1 = u8x16::load_array_ref(simd, &pp1.shuf);
    let shift1 = u64x2::load_array_ref(simd, &pp1.shift);
    let shuf2 = u8x16::load_array_ref(simd, &pp2.shuf);
    let shift2 = u64x2::load_array_ref(simd, &pp2.shift);
    let shuf3 = u8x16::load_array_ref(simd, &pp3.shuf);
    let shift3 = u64x2::load_array_ref(simd, &pp3.shift);
    let mask = u64x2::splat(simd, plan.mask);

    let mut max_lo = u32x4::splat(simd, 0);
    let mut max_hi = u32x4::splat(simd, 0);
    let mut s = src;
    let mut done = 0_usize;

    for dst_word in dst_words {
        if s.len() < window {
            break;
        }
        let mut decode_group = |base: usize| -> (u32x4<S>, u32x4<S>) {
            let (p0, p1, p2, p3) = decode_u64_pairs(
                simd,
                &s[base..],
                b0,
                b1,
                b2,
                b3,
                shuf0,
                shift0,
                shuf1,
                shift1,
                shuf2,
                shift2,
                shuf3,
                shift3,
                mask,
            );
            let lo = p0.narrow(p1);
            let hi = p2.narrow(p3);
            if CHECKED {
                max_lo = max_lo.max(lo);
                max_hi = max_hi.max(hi);
            }
            (lo, hi)
        };
        let (lo0, hi0) = decode_group(0);
        let (lo1, hi1) = decode_group(width);
        let q0 = eval.eval_u32x4_quad(simd, lo0, hi0, lo1, hi1);
        let (lo2, hi2) = decode_group(width * 2);
        let (lo3, hi3) = decode_group(width * 3);
        let q1 = eval.eval_u32x4_quad(simd, lo2, hi2, lo3, hi3);
        let (lo4, hi4) = decode_group(width * 4);
        let (lo5, hi5) = decode_group(width * 5);
        let q2 = eval.eval_u32x4_quad(simd, lo4, hi4, lo5, hi5);
        let (lo6, hi6) = decode_group(width * 6);
        let (lo7, hi7) = decode_group(width * 7);
        let q3 = eval.eval_u32x4_quad(simd, lo6, hi6, lo7, hi7);
        and_word_slot(dst_word, pack_mask8x16_quad(simd, q0, q1, q2, q3));
        s = &s[step..];
        done += 1;
    }

    let observed_max = if CHECKED {
        max_lo.max(max_hi).reduce_max()
    } else {
        0
    };
    (done, observed_max)
}

#[inline(never)]
fn eval_eq_w4<const CHECKED: bool>(
    level: Level,
    src: &[u8],
    dst_words: &mut [[u8; 8]],
    target: u32,
) -> (usize, u32) {
    dispatch!(level, simd => eval_w4_core::<_, _, CHECKED>(simd, src, dst_words, &EqEval::new(simd, target)))
}

#[inline(never)]
fn eval_eq_w8<const CHECKED: bool>(
    level: Level,
    src: &[u8],
    dst_words: &mut [[u8; 8]],
    target: u32,
) -> (usize, u32) {
    dispatch!(level, simd => eval_w8_core::<_, _, CHECKED>(simd, src, dst_words, &EqEval::new(simd, target)))
}

#[inline(never)]
fn eval_eq_w16<const CHECKED: bool>(
    level: Level,
    src: &[u8],
    dst_words: &mut [[u8; 8]],
    target: u32,
) -> (usize, u32) {
    dispatch!(level, simd => eval_w16_core::<_, _, CHECKED>(simd, src, dst_words, &EqEval::new(simd, target)))
}

#[inline(never)]
fn eval_eq_w32<const CHECKED: bool>(
    level: Level,
    src: &[u8],
    dst_words: &mut [[u8; 8]],
    target: u32,
) -> (usize, u32) {
    dispatch!(level, simd => eval_w32_core::<_, _, CHECKED>(simd, src, dst_words, &EqEval::new(simd, target)))
}

#[inline(never)]
fn eval_eq_table<const CHECKED: bool>(
    level: Level,
    src: &[u8],
    dst_words: &mut [[u8; 8]],
    plan: &UnpackPlanU32,
    target: u32,
) -> (usize, u32) {
    dispatch!(level, simd => eval_table_u32_core::<_, _, CHECKED>(simd, src, dst_words, plan, &EqEval::new(simd, target)))
}

#[inline(never)]
fn eval_eq_table_wide<const CHECKED: bool>(
    level: Level,
    src: &[u8],
    dst_words: &mut [[u8; 8]],
    plan: &UnpackPlanU64,
    target: u32,
) -> (usize, u32) {
    dispatch!(level, simd => eval_table_u32_wide_core::<_, _, CHECKED>(simd, src, dst_words, plan, &EqEval::new(simd, target)))
}

#[inline(never)]
fn eval_bitset128_w4<const CHECKED: bool>(
    level: Level,
    src: &[u8],
    dst_words: &mut [[u8; 8]],
    words: [u64; 2],
) -> (usize, u32) {
    dispatch!(level, simd => eval_w4_core::<_, _, CHECKED>(simd, src, dst_words, &Bitset128Eval::new(simd, words)))
}

#[inline(never)]
fn eval_bitset128_w8<const CHECKED: bool>(
    level: Level,
    src: &[u8],
    dst_words: &mut [[u8; 8]],
    words: [u64; 2],
) -> (usize, u32) {
    dispatch!(level, simd => eval_w8_core::<_, _, CHECKED>(simd, src, dst_words, &Bitset128Eval::new(simd, words)))
}

#[inline(never)]
fn eval_bitset128_w16<const CHECKED: bool>(
    level: Level,
    src: &[u8],
    dst_words: &mut [[u8; 8]],
    words: [u64; 2],
) -> (usize, u32) {
    dispatch!(level, simd => eval_w16_core::<_, _, CHECKED>(simd, src, dst_words, &Bitset128Eval::new(simd, words)))
}

#[inline(never)]
fn eval_bitset128_w32<const CHECKED: bool>(
    level: Level,
    src: &[u8],
    dst_words: &mut [[u8; 8]],
    words: [u64; 2],
) -> (usize, u32) {
    dispatch!(level, simd => eval_w32_core::<_, _, CHECKED>(simd, src, dst_words, &Bitset128Eval::new(simd, words)))
}

#[inline(never)]
fn eval_bitset128_table<const CHECKED: bool>(
    level: Level,
    src: &[u8],
    dst_words: &mut [[u8; 8]],
    plan: &UnpackPlanU32,
    words: [u64; 2],
) -> (usize, u32) {
    dispatch!(level, simd => eval_table_u32_core::<_, _, CHECKED>(simd, src, dst_words, plan, &Bitset128Eval::new(simd, words)))
}

#[inline(never)]
fn eval_bitset128_table_wide<const CHECKED: bool>(
    level: Level,
    src: &[u8],
    dst_words: &mut [[u8; 8]],
    plan: &UnpackPlanU64,
    words: [u64; 2],
) -> (usize, u32) {
    dispatch!(level, simd => eval_table_u32_wide_core::<_, _, CHECKED>(simd, src, dst_words, plan, &Bitset128Eval::new(simd, words)))
}

/// Runs an aligned 64-row SIMD evaluator directly over `sel_bytes` when `sel_bit_offset` is
/// byte-aligned, or through a small stack word buffer + [`and_bits_word`] when unaligned.
#[inline]
fn apply_eval_chunks_simd(
    src: &[u8],
    bit_width: u8,
    num_chunks: usize,
    sel_bytes: &mut [u8],
    sel_bit_offset: usize,
    mut run_aligned: impl FnMut(&[u8], &mut [[u8; 8]]) -> (usize, u32),
) -> (usize, u32) {
    if sel_bit_offset.is_multiple_of(8) {
        let byte_start = sel_bit_offset >> 3;
        let (dst_words, _) =
            sel_bytes[byte_start..byte_start + num_chunks * 8].as_chunks_mut::<8>();
        return run_aligned(src, dst_words);
    }

    let step = usize::from(bit_width) * 8;
    let mut done_total = 0_usize;
    let mut observed_max = 0_u32;
    let mut scratch = [[0xFF_u8; 8]; 64];
    while done_total < num_chunks {
        let block = (num_chunks - done_total).min(scratch.len());
        scratch[..block].fill([0xFF_u8; 8]);
        let (done, block_max) = run_aligned(&src[done_total * step..], &mut scratch[..block]);
        observed_max = observed_max.max(block_max);
        for (i, w) in scratch[..done].iter().enumerate() {
            and_bits_word(
                sel_bytes,
                sel_bit_offset + (done_total + i) * 64,
                u64::from_le_bytes(*w),
                64,
            );
        }
        done_total += done;
        if done < block {
            break;
        }
    }
    (done_total, observed_max)
}

/// Scalar tail evaluating `group_count` full 8-value groups (`bit_width ∈ 1..=32`) into
/// `sel_bytes` at `sel_bit_offset`, returning the observed maximum unpacked value.
fn eval_packed_tail_u32(
    src: &[u8],
    bit_width: u8,
    group_count: usize,
    sel_bytes: &mut [u8],
    sel_bit_offset: usize,
    mut matches: impl FnMut(u32) -> bool,
) -> u32 {
    let w = usize::from(bit_width);
    debug_assert!((1..=32).contains(&w));
    let needed = group_count * w;
    assert!(src.len() >= needed);
    let mut max_val = 0_u32;
    let mut bit_pos = sel_bit_offset;

    for src_group in src[..needed].chunks_exact(w) {
        let vals = if bit_width == 32 {
            let (quads, _) = src_group.as_chunks::<4>();
            std::array::from_fn(|i| u32::from_le_bytes(quads[i]))
        } else {
            unpack_group_u32_scalar(src_group, bit_width)
        };
        let mut mask = 0_u64;
        for (bit, v) in vals.into_iter().enumerate() {
            max_val = max_val.max(v);
            mask |= u64::from(matches(v)) << bit;
        }
        and_bits_word(sel_bytes, bit_pos, mask, 8);
        bit_pos += 8;
    }
    max_val
}

/// Cold diagnostic scanner: returns the first unpacked value `>= max_exclusive` in `src`.
#[cold]
#[inline(never)]
fn find_first_ge_packed_u32(
    src: &[u8],
    bit_width: u8,
    group_count: usize,
    max_exclusive: u32,
) -> u32 {
    if bit_width == 0 {
        return 0;
    }
    let w = usize::from(bit_width);
    let needed = group_count * w;
    if bit_width == 32 {
        let (quads, _) = src[..needed].as_chunks::<4>();
        for &quad in quads {
            let v = u32::from_le_bytes(quad);
            if v >= max_exclusive {
                return v;
            }
        }
    } else {
        for src_group in src[..needed].chunks_exact(w) {
            for v in unpack_group_u32_scalar(src_group, bit_width) {
                if v >= max_exclusive {
                    return v;
                }
            }
        }
    }
    unreachable!("observed max >= max_exclusive guarantees an offending lane")
}

/// Clears `bit_count` bits in `sel_bytes` starting at `sel_bit_offset`, preserving all
/// surrounding bits.
fn clear_selection_bits(sel_bytes: &mut [u8], sel_bit_offset: usize, mut bit_count: usize) {
    let mut offset = sel_bit_offset;
    while bit_count > 0 {
        let chunk = bit_count.min(u32::MAX as usize) as u32;
        fill_bits_preserving(
            BitsMut {
                bytes: sel_bytes,
                bit_offset: offset,
            },
            chunk,
            false,
        );
        offset += chunk as usize;
        bit_count -= chunk as usize;
    }
}

/// Validates all `group_count * 8` packed values are `< max_exclusive` without updating a
/// selection mask (used when `target > max_possible_for_width` and `!bounded`).
#[cold]
#[inline(never)]
fn validate_packed_range_u32(
    src: &[u8],
    bit_width: u8,
    group_count: usize,
    max_exclusive: u32,
) -> Result<(), u32> {
    if bit_width == 0 {
        return if max_exclusive == 0 { Err(0) } else { Ok(()) };
    }
    let w = usize::from(bit_width);
    let needed = group_count * w;
    for src_group in src[..needed].chunks_exact(w) {
        let vals = if bit_width == 32 {
            let (quads, _) = src_group.as_chunks::<4>();
            std::array::from_fn(|i| u32::from_le_bytes(quads[i]))
        } else {
            unpack_group_u32_scalar(src_group, bit_width)
        };
        for v in vals {
            if v >= max_exclusive {
                return Err(v);
            }
        }
    }
    Ok(())
}

fn eval_packed_eq_dispatch<const CHECKED: bool>(
    src: &[u8],
    bit_width: u8,
    group_count: usize,
    target: u32,
    max_exclusive: u32,
    sel_bytes: &mut [u8],
    sel_bit_offset: usize,
) -> Result<(), u32> {
    let level = Level::new();
    let width = usize::from(bit_width);
    let num_chunks = group_count / 8;

    let (done_chunks, mut observed_max) = if !has_simd_bitpack(level) || num_chunks == 0 {
        (0, 0)
    } else {
        apply_eval_chunks_simd(
            src,
            bit_width,
            num_chunks,
            sel_bytes,
            sel_bit_offset,
            |chunk_src, dst_words| match bit_width {
                4 => eval_eq_w4::<CHECKED>(level, chunk_src, dst_words, target),
                8 => eval_eq_w8::<CHECKED>(level, chunk_src, dst_words, target),
                16 => eval_eq_w16::<CHECKED>(level, chunk_src, dst_words, target),
                32 => eval_eq_w32::<CHECKED>(level, chunk_src, dst_words, target),
                1..=25 => eval_eq_table::<CHECKED>(
                    level,
                    chunk_src,
                    dst_words,
                    &PLANS_U32[width - 1],
                    target,
                ),
                26..=31 => eval_eq_table_wide::<CHECKED>(
                    level,
                    chunk_src,
                    dst_words,
                    &PLANS_U64[width - 26],
                    target,
                ),
                _ => unreachable!("bit_width validated in 1..=32"),
            },
        )
    };

    let done_groups = done_chunks * 8;
    if done_groups < group_count {
        let tail_max = eval_packed_tail_u32(
            &src[done_groups * width..],
            bit_width,
            group_count - done_groups,
            sel_bytes,
            sel_bit_offset + done_groups * 8,
            |v| v == target,
        );
        if CHECKED {
            observed_max = observed_max.max(tail_max);
        }
    }

    if CHECKED && observed_max >= max_exclusive {
        return Err(find_first_ge_packed_u32(
            src,
            bit_width,
            group_count,
            max_exclusive,
        ));
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "public-facing Layer 1 kernel taking packed slice, width, group count, predicate, bounds, and selection"
)]
pub(super) fn eval_packed_eq_u32_impl(
    src: &[u8],
    bit_width: u8,
    group_count: usize,
    target: u32,
    max_exclusive: u32,
    bounded: bool,
    sel_bytes: &mut [u8],
    sel_bit_offset: usize,
) -> Result<(), u32> {
    assert!(bit_width <= 32, "bit_width {bit_width} exceeds 32");
    let width = usize::from(bit_width);
    assert!(src.len() >= group_count * width);
    assert!((sel_bit_offset + group_count * 8).div_ceil(8) <= sel_bytes.len());
    debug_assert!(!bounded || bounded_by_bit_width(bit_width, max_exclusive));
    if group_count == 0 {
        return Ok(());
    }

    if bit_width == 0 {
        if !bounded && max_exclusive == 0 {
            return Err(0);
        }
        if target != 0 {
            clear_selection_bits(sel_bytes, sel_bit_offset, group_count * 8);
        }
        return Ok(());
    }

    let max_possible = if bit_width == 32 {
        u32::MAX
    } else {
        (1_u32 << bit_width) - 1
    };
    if target > max_possible {
        if !bounded {
            validate_packed_range_u32(src, bit_width, group_count, max_exclusive)?;
        }
        clear_selection_bits(sel_bytes, sel_bit_offset, group_count * 8);
        return Ok(());
    }

    if bounded {
        eval_packed_eq_dispatch::<false>(
            src,
            bit_width,
            group_count,
            target,
            max_exclusive,
            sel_bytes,
            sel_bit_offset,
        )
    } else {
        eval_packed_eq_dispatch::<true>(
            src,
            bit_width,
            group_count,
            target,
            max_exclusive,
            sel_bytes,
            sel_bit_offset,
        )
    }
}

fn eval_packed_bitset128_dispatch<const CHECKED: bool>(
    src: &[u8],
    bit_width: u8,
    group_count: usize,
    words: [u64; 2],
    max_exclusive: u32,
    sel_bytes: &mut [u8],
    sel_bit_offset: usize,
) -> Result<(), u32> {
    let level = Level::new();
    let width = usize::from(bit_width);
    let num_chunks = group_count / 8;

    let (done_chunks, mut observed_max) = if !has_simd_bitpack(level) || num_chunks == 0 {
        (0, 0)
    } else {
        apply_eval_chunks_simd(
            src,
            bit_width,
            num_chunks,
            sel_bytes,
            sel_bit_offset,
            |chunk_src, dst_words| match bit_width {
                4 => eval_bitset128_w4::<CHECKED>(level, chunk_src, dst_words, words),
                8 => eval_bitset128_w8::<CHECKED>(level, chunk_src, dst_words, words),
                16 => eval_bitset128_w16::<CHECKED>(level, chunk_src, dst_words, words),
                32 => eval_bitset128_w32::<CHECKED>(level, chunk_src, dst_words, words),
                1..=25 => eval_bitset128_table::<CHECKED>(
                    level,
                    chunk_src,
                    dst_words,
                    &PLANS_U32[width - 1],
                    words,
                ),
                26..=31 => eval_bitset128_table_wide::<CHECKED>(
                    level,
                    chunk_src,
                    dst_words,
                    &PLANS_U64[width - 26],
                    words,
                ),
                _ => unreachable!("bit_width validated in 1..=32"),
            },
        )
    };

    let done_groups = done_chunks * 8;
    if done_groups < group_count {
        let tail_max = eval_packed_tail_u32(
            &src[done_groups * width..],
            bit_width,
            group_count - done_groups,
            sel_bytes,
            sel_bit_offset + done_groups * 8,
            |v| v < 128 && ((words[(v as usize) >> 6] >> (v & 63)) & 1) != 0,
        );
        if CHECKED {
            observed_max = observed_max.max(tail_max);
        }
    }

    if CHECKED && observed_max >= max_exclusive {
        return Err(find_first_ge_packed_u32(
            src,
            bit_width,
            group_count,
            max_exclusive,
        ));
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "public-facing Layer 1 kernel taking packed slice, width, group count, 128-bit bitset, bounds, and selection"
)]
pub(super) fn eval_packed_bitset128_u32_impl(
    src: &[u8],
    bit_width: u8,
    group_count: usize,
    words: [u64; 2],
    max_exclusive: u32,
    bounded: bool,
    sel_bytes: &mut [u8],
    sel_bit_offset: usize,
) -> Result<(), u32> {
    assert!(bit_width <= 32, "bit_width {bit_width} exceeds 32");
    assert!(
        max_exclusive <= 128,
        "max_exclusive {max_exclusive} exceeds 128"
    );
    let width = usize::from(bit_width);
    assert!(src.len() >= group_count * width);
    assert!((sel_bit_offset + group_count * 8).div_ceil(8) <= sel_bytes.len());
    debug_assert!(!bounded || bounded_by_bit_width(bit_width, max_exclusive));
    if group_count == 0 {
        return Ok(());
    }

    if bit_width == 0 {
        if !bounded && max_exclusive == 0 {
            return Err(0);
        }
        if (words[0] & 1) == 0 {
            clear_selection_bits(sel_bytes, sel_bit_offset, group_count * 8);
        }
        return Ok(());
    }

    if bounded {
        eval_packed_bitset128_dispatch::<false>(
            src,
            bit_width,
            group_count,
            words,
            max_exclusive,
            sel_bytes,
            sel_bit_offset,
        )
    } else {
        eval_packed_bitset128_dispatch::<true>(
            src,
            bit_width,
            group_count,
            words,
            max_exclusive,
            sel_bytes,
            sel_bit_offset,
        )
    }
}

// ---------------------------------------------------------------------------------------
// Fused multi-bit u8 level validity bitmap kernels (`bit_width ∈ 0..=8`)

#[inline(always)]
fn ge_mask_w2_core<S: Simd, const CHECKED: bool>(
    simd: S,
    src: &[u8],
    out_words: &mut [u64],
    threshold: u8,
) -> u8 {
    let (src_16, _) = src[..out_words.len() * 16].as_chunks::<16>();
    let mask = u8x16::splat(simd, 0x03);
    let thresh_v = u8x16::splat(simd, threshold);
    let mut max_v = u8x16::splat(simd, 0);

    for (in_chunk, dst_word) in src_16.iter().zip(out_words.iter_mut()) {
        let raw = u8x16::load_array_ref(simd, in_chunk);
        let b0 = raw & mask;
        let b1 = (raw >> 2) & mask;
        let b2 = (raw >> 4) & mask;
        let b3 = raw >> 6;
        let z02_lo = b0.zip_low(b2);
        let z13_lo = b1.zip_low(b3);
        let z02_hi = b0.zip_high(b2);
        let z13_hi = b1.zip_high(b3);
        let o0 = z02_lo.zip_low(z13_lo);
        let o1 = z02_lo.zip_high(z13_lo);
        let o2 = z02_hi.zip_low(z13_hi);
        let o3 = z02_hi.zip_high(z13_hi);
        if CHECKED {
            max_v = max_v.max(o0).max(o1).max(o2).max(o3);
        }
        *dst_word = pack_mask8x16_quad(
            simd,
            o0.simd_ge(thresh_v),
            o1.simd_ge(thresh_v),
            o2.simd_ge(thresh_v),
            o3.simd_ge(thresh_v),
        );
    }

    if CHECKED { max_v.reduce_max() } else { 0 }
}

#[inline(always)]
fn ge_mask_w4_core<S: Simd, const CHECKED: bool>(
    simd: S,
    src: &[u8],
    out_words: &mut [u64],
    threshold: u8,
) -> u8 {
    let (src_32, _) = src[..out_words.len() * 32].as_chunks::<32>();
    let mask = u8x16::splat(simd, 0x0F);
    let thresh_v = u8x16::splat(simd, threshold);
    let mut max_v = u8x16::splat(simd, 0);

    for (in_chunk, dst_word) in src_32.iter().zip(out_words.iter_mut()) {
        let r0 = u8x16::from_slice(simd, &in_chunk[0..16]);
        let r1 = u8x16::from_slice(simd, &in_chunk[16..32]);
        let lo0 = r0 & mask;
        let hi0 = r0 >> 4;
        let b0 = lo0.zip_low(hi0);
        let b1 = lo0.zip_high(hi0);
        let lo1 = r1 & mask;
        let hi1 = r1 >> 4;
        let b2 = lo1.zip_low(hi1);
        let b3 = lo1.zip_high(hi1);
        if CHECKED {
            max_v = max_v.max(b0).max(b1).max(b2).max(b3);
        }
        *dst_word = pack_mask8x16_quad(
            simd,
            b0.simd_ge(thresh_v),
            b1.simd_ge(thresh_v),
            b2.simd_ge(thresh_v),
            b3.simd_ge(thresh_v),
        );
    }

    if CHECKED { max_v.reduce_max() } else { 0 }
}

#[inline(always)]
fn ge_mask_w8_core<S: Simd, const CHECKED: bool>(
    simd: S,
    src: &[u8],
    out_words: &mut [u64],
    threshold: u8,
) -> u8 {
    let (src_64, _) = src[..out_words.len() * 64].as_chunks::<64>();
    let thresh_v = u8x16::splat(simd, threshold);
    let mut max_v = u8x16::splat(simd, 0);

    for (in_chunk, dst_word) in src_64.iter().zip(out_words.iter_mut()) {
        let b0 = u8x16::from_slice(simd, &in_chunk[0..16]);
        let b1 = u8x16::from_slice(simd, &in_chunk[16..32]);
        let b2 = u8x16::from_slice(simd, &in_chunk[32..48]);
        let b3 = u8x16::from_slice(simd, &in_chunk[48..64]);
        if CHECKED {
            max_v = max_v.max(b0).max(b1).max(b2).max(b3);
        }
        *dst_word = pack_mask8x16_quad(
            simd,
            b0.simd_ge(thresh_v),
            b1.simd_ge(thresh_v),
            b2.simd_ge(thresh_v),
            b3.simd_ge(thresh_v),
        );
    }

    if CHECKED { max_v.reduce_max() } else { 0 }
}

/// Decodes 8 groups (64 `u8` values) per iteration for `bit_width ∈ {3, 5, 6, 7}` directly
/// into `u64` validity words (`value >= threshold`) with zero intermediate RAM staging, plus
/// an end-aligned SIMD tail when `src.len() >= 16`.
#[inline(always)]
fn ge_mask_table_u8_core<S: Simd, const CHECKED: bool>(
    simd: S,
    src: &[u8],
    out_words: &mut [u64],
    plan: &UnpackPlanU32,
    threshold: u8,
) -> (usize, u8) {
    let width = usize::from(plan.width);
    assert!((1..=7).contains(&width));
    debug_assert_eq!(plan.mid_byte, 0);
    let step = width * 8;
    let window = width * 7 + 16;
    assert!(step <= window);

    let regs = PlanU32Regs::load(simd, plan);
    let thresh_v = u8x16::splat(simd, threshold);
    let mut max_v = u8x16::splat(simd, 0);
    let mut s = src;
    let mut done = 0_usize;

    for dst_word in &mut *out_words {
        if s.len() < window {
            break;
        }
        let mut decode_pair = |base: usize| -> mask8x16<S> {
            let r0 = u8x16::from_slice(simd, &s[base..base + 16]);
            let r1 = u8x16::from_slice(simd, &s[base + width..base + width + 16]);
            let (lo0, hi0) = regs.decode(r0, r0);
            let (lo1, hi1) = regs.decode(r1, r1);
            let b = lo0.narrow(hi0).narrow(lo1.narrow(hi1));
            if CHECKED {
                max_v = max_v.max(b);
            }
            b.simd_ge(thresh_v)
        };
        let q0 = decode_pair(0);
        let q1 = decode_pair(width * 2);
        let q2 = decode_pair(width * 4);
        let q3 = decode_pair(width * 6);
        *dst_word = pack_mask8x16_quad(simd, q0, q1, q2, q3);
        s = &s[step..];
        done += 1;
    }

    if done < out_words.len()
        && let Some(end_bytes) = src.last_chunk::<16>()
    {
        let end_raw = u8x16::load_array_ref(simd, end_bytes);
        for dst_word in &mut out_words[done..] {
            let decode_group = |g: usize| -> (u32x4<S>, u32x4<S>) {
                let off = g * width;
                if let Some(chunk) = s.get(off..off + 16) {
                    let raw = u8x16::from_slice(simd, chunk);
                    regs.decode(raw, raw)
                } else {
                    let delta = u8x16::splat(simd, (off + 16 - s.len()) as u8);
                    decode_u32_lanes(
                        end_raw,
                        end_raw,
                        regs.shuf_lo + delta,
                        regs.shift_lo,
                        regs.shuf_hi + delta,
                        regs.shift_hi,
                        regs.mask,
                    )
                }
            };
            let mut decode_tail_pair = |g: usize| -> mask8x16<S> {
                let (lo0, hi0) = decode_group(g);
                let (lo1, hi1) = decode_group(g + 1);
                let b = lo0.narrow(hi0).narrow(lo1.narrow(hi1));
                if CHECKED {
                    max_v = max_v.max(b);
                }
                b.simd_ge(thresh_v)
            };
            let q0 = decode_tail_pair(0);
            let q1 = decode_tail_pair(2);
            let q2 = decode_tail_pair(4);
            let q3 = decode_tail_pair(6);
            *dst_word = pack_mask8x16_quad(simd, q0, q1, q2, q3);
            s = &s[step..];
        }
        done = out_words.len();
    }

    let observed_max = if CHECKED { max_v.reduce_max() } else { 0 };
    (done, observed_max)
}

#[inline(never)]
fn ge_mask_w2<const CHECKED: bool>(
    level: Level,
    src: &[u8],
    out_words: &mut [u64],
    threshold: u8,
) -> u8 {
    dispatch!(level, simd => ge_mask_w2_core::<_, CHECKED>(simd, src, out_words, threshold))
}

#[inline(never)]
fn ge_mask_w4<const CHECKED: bool>(
    level: Level,
    src: &[u8],
    out_words: &mut [u64],
    threshold: u8,
) -> u8 {
    dispatch!(level, simd => ge_mask_w4_core::<_, CHECKED>(simd, src, out_words, threshold))
}

#[inline(never)]
fn ge_mask_w8<const CHECKED: bool>(
    level: Level,
    src: &[u8],
    out_words: &mut [u64],
    threshold: u8,
) -> u8 {
    dispatch!(level, simd => ge_mask_w8_core::<_, CHECKED>(simd, src, out_words, threshold))
}

#[inline(never)]
fn ge_mask_table_u8<const CHECKED: bool>(
    level: Level,
    src: &[u8],
    out_words: &mut [u64],
    plan: &UnpackPlanU32,
    threshold: u8,
) -> (usize, u8) {
    dispatch!(level, simd => ge_mask_table_u8_core::<_, CHECKED>(simd, src, out_words, plan, threshold))
}

/// Fast path for 1-bit packed levels (`bit_width == 1`): the packed bytes are already the
/// `threshold == 1` bitmask.
fn ge_mask_w1<const CHECKED: bool>(
    src: &[u8],
    group_count: usize,
    threshold: u8,
    out_words: &mut [u64],
) -> u8 {
    let bytes = &src[..group_count];
    let (full_8, rem) = bytes.as_chunks::<8>();
    if threshold == 1 {
        let mut any = 0_u64;
        for (in_chunk, out_w) in full_8.iter().zip(out_words.iter_mut()) {
            let w = u64::from_le_bytes(*in_chunk);
            *out_w = w;
            any |= w;
        }
        if !rem.is_empty() {
            let mut tail = [0_u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            let w = u64::from_le_bytes(tail);
            out_words[full_8.len()] = w;
            any |= w;
        }
        return u8::from(CHECKED && any != 0);
    }

    let fill = if threshold == 0 { u64::MAX } else { 0 };
    out_words[..full_8.len()].fill(fill);
    if !rem.is_empty() {
        out_words[full_8.len()] = fill & ((1_u64 << (rem.len() * 8)) - 1);
    }
    if CHECKED {
        u8::from(bytes.iter().any(|&b| b != 0))
    } else {
        0
    }
}

/// Scalar tail for `unpack_u8_ge_mask`: handles `< 8` remaining groups, `src.len() < 16`,
/// and non-SIMD targets, returning the observed maximum `u8` value.
fn ge_mask_tail_u8(
    src: &[u8],
    bit_width: u8,
    group_count: usize,
    threshold: u8,
    out_words: &mut [u64],
) -> u8 {
    let w = usize::from(bit_width);
    debug_assert!((1..=8).contains(&w));
    let needed = group_count * w;
    assert!(src.len() >= needed);
    let mut max_val = 0_u8;
    let mut groups_left = group_count;
    let mut src_pos = 0_usize;

    for dst_word in out_words.iter_mut().take(group_count.div_ceil(8)) {
        let chunk_groups = groups_left.min(8);
        let mut word = 0_u64;
        for g in 0..chunk_groups {
            let group_src = &src[src_pos..src_pos + w];
            src_pos += w;
            let vals: [u8; 8] = if bit_width == 8 {
                std::array::from_fn(|i| group_src[i])
            } else {
                unpack_group_u8_scalar(group_src, bit_width)
            };
            let base_bit = g * 8;
            for (lane, v) in vals.into_iter().enumerate() {
                max_val = max_val.max(v);
                word |= u64::from(v >= threshold) << (base_bit + lane);
            }
        }
        *dst_word = word;
        groups_left -= chunk_groups;
    }
    max_val
}

fn unpack_u8_ge_mask_dispatch<const CHECKED: bool>(
    src: &[u8],
    bit_width: u8,
    group_count: usize,
    threshold: u8,
    out_words: &mut [u64],
) -> u8 {
    assert!(bit_width <= 8, "bit_width {bit_width} exceeds 8");
    let width = usize::from(bit_width);
    assert!(src.len() >= group_count * width);
    let total_words = group_count.div_ceil(8);
    assert!(out_words.len() >= total_words);
    if group_count == 0 {
        return 0;
    }

    if bit_width == 0 {
        let full_words = group_count / 8;
        let rem_groups = group_count % 8;
        let fill = if threshold == 0 { u64::MAX } else { 0 };
        out_words[..full_words].fill(fill);
        if rem_groups > 0 {
            out_words[full_words] = fill & ((1_u64 << (rem_groups * 8)) - 1);
        }
        return 0;
    }
    if bit_width == 1 {
        return ge_mask_w1::<CHECKED>(src, group_count, threshold, out_words);
    }

    let level = Level::new();
    let full_words = group_count / 8;
    let (done_words, mut observed_max) = if !has_simd_bitpack(level) || full_words == 0 {
        (0, 0)
    } else {
        let full_out = &mut out_words[..full_words];
        match bit_width {
            2 => (
                full_words,
                ge_mask_w2::<CHECKED>(level, src, full_out, threshold),
            ),
            4 => (
                full_words,
                ge_mask_w4::<CHECKED>(level, src, full_out, threshold),
            ),
            8 => (
                full_words,
                ge_mask_w8::<CHECKED>(level, src, full_out, threshold),
            ),
            3 | 5 | 6 | 7 => {
                ge_mask_table_u8::<CHECKED>(level, src, full_out, &PLANS_U32[width - 1], threshold)
            }
            _ => unreachable!("bit_width validated in 2..=8"),
        }
    };

    let done_groups = done_words * 8;
    if done_groups < group_count {
        let tail_max = ge_mask_tail_u8(
            &src[done_groups * width..],
            bit_width,
            group_count - done_groups,
            threshold,
            &mut out_words[done_words..total_words],
        );
        if CHECKED {
            observed_max = observed_max.max(tail_max);
        }
    }
    observed_max
}

#[inline]
pub(super) fn unpack_u8_ge_mask_impl(
    src: &[u8],
    bit_width: u8,
    group_count: usize,
    threshold: u8,
    out_words: &mut [u64],
) {
    let _ = unpack_u8_ge_mask_dispatch::<false>(src, bit_width, group_count, threshold, out_words);
}

#[inline]
pub(super) fn unpack_u8_ge_mask_checked_impl(
    src: &[u8],
    bit_width: u8,
    group_count: usize,
    threshold: u8,
    max_level: u8,
    out_words: &mut [u64],
) -> Result<(), u8> {
    if max_level == u8::MAX || bounded_by_bit_width(bit_width, u32::from(max_level) + 1) {
        unpack_u8_ge_mask_impl(src, bit_width, group_count, threshold, out_words);
        return Ok(());
    }
    let observed_max =
        unpack_u8_ge_mask_dispatch::<true>(src, bit_width, group_count, threshold, out_words);
    if observed_max > max_level {
        return Err(observed_max);
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------
// Small-dictionary in-register gather via `u8x16::swizzle_dyn` / `u8x64::swizzle_dyn`

/// In-register lookup table holding `<= 16` or `<= 64` dictionary bytes.
trait SmallDictTable<S: Simd>: Copy {
    fn load(simd: S, buf: &[u8; 64]) -> Self;
    fn lookup_quad_store(
        self,
        simd: S,
        i0: u8x16<S>,
        i1: u8x16<S>,
        i2: u8x16<S>,
        i3: u8x16<S>,
        dst: &mut [u8; 64],
    );
}

#[derive(Clone, Copy)]
struct Table16<S: Simd>(u8x16<S>);

impl<S: Simd> SmallDictTable<S> for Table16<S> {
    #[inline(always)]
    fn load(simd: S, buf: &[u8; 64]) -> Self {
        Self(u8x16::from_slice(simd, &buf[..16]))
    }

    #[inline(always)]
    fn lookup_quad_store(
        self,
        _simd: S,
        i0: u8x16<S>,
        i1: u8x16<S>,
        i2: u8x16<S>,
        i3: u8x16<S>,
        dst: &mut [u8; 64],
    ) {
        self.0.swizzle_dyn(i0).store_slice(&mut dst[0..16]);
        self.0.swizzle_dyn(i1).store_slice(&mut dst[16..32]);
        self.0.swizzle_dyn(i2).store_slice(&mut dst[32..48]);
        self.0.swizzle_dyn(i3).store_slice(&mut dst[48..64]);
    }
}

#[derive(Clone, Copy)]
struct Table64<S: Simd>(u8x64<S>);

impl<S: Simd> SmallDictTable<S> for Table64<S> {
    #[inline(always)]
    fn load(simd: S, buf: &[u8; 64]) -> Self {
        Self(u8x64::load_array_ref(simd, buf))
    }

    #[inline(always)]
    fn lookup_quad_store(
        self,
        simd: S,
        i0: u8x16<S>,
        i1: u8x16<S>,
        i2: u8x16<S>,
        i3: u8x16<S>,
        dst: &mut [u8; 64],
    ) {
        let idx = simd.combine_u8x32(simd.combine_u8x16(i0, i1), simd.combine_u8x16(i2, i3));
        self.0.swizzle_dyn(idx).store_slice(dst);
    }
}

/// Loads the single byte-offset constant register for `W` (`1` for `W=2`, `[0,1,2,3]×4`
/// for `W=4`, `[0..8]×2` for `W=8`, unused for `W=1`).
#[inline(always)]
fn small_dict_lane_offs<S: Simd, const W: usize>(simd: S) -> u8x16<S> {
    match W {
        2 => u8x16::splat(simd, 1),
        4 => u8x16::load_array_ref(simd, &[0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]),
        8 => u8x16::load_array_ref(simd, &[0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7]),
        _ => u8x16::splat(simd, 0),
    }
}

/// Gathers 32 two-byte entries (`64` output bytes) from `table` for `(b0, b1)`.
#[inline(always)]
fn emit_small_dict_32_w2<S: Simd, T: SmallDictTable<S>>(
    simd: S,
    table: T,
    one: u8x16<S>,
    b0: u8x16<S>,
    b1: u8x16<S>,
    dst: &mut [u8; 64],
) {
    let base0 = b0 + b0;
    let i0 = base0.zip_low(base0 | one);
    let i1 = base0.zip_high(base0 | one);
    let base1 = b1 + b1;
    let i2 = base1.zip_low(base1 | one);
    let i3 = base1.zip_high(base1 | one);
    table.lookup_quad_store(simd, i0, i1, i2, i3, dst);
}

/// Gathers 16 four-byte entries (`64` output bytes) from `table` for `idx`.
#[inline(always)]
fn emit_small_dict_16_w4<S: Simd, T: SmallDictTable<S>>(
    simd: S,
    table: T,
    offs4: u8x16<S>,
    idx: u8x16<S>,
    dst: &mut [u8; 64],
) {
    let base = idx << 2;
    let d0 = base.zip_low(base);
    let d1 = base.zip_high(base);
    table.lookup_quad_store(
        simd,
        d0.zip_low(d0) | offs4,
        d0.zip_high(d0) | offs4,
        d1.zip_low(d1) | offs4,
        d1.zip_high(d1) | offs4,
        dst,
    );
}

/// Gathers 16 eight-byte entries (`128` output bytes) from `table` for `idx`.
#[inline(always)]
fn emit_small_dict_16_w8<S: Simd, T: SmallDictTable<S>>(
    simd: S,
    table: T,
    offs8: u8x16<S>,
    idx: u8x16<S>,
    dst: &mut [u8; 128],
) {
    let base = idx << 3;
    let (halves, _) = dst.as_chunks_mut::<64>();
    let d0 = base.zip_low(base);
    let q0 = d0.zip_low(d0);
    let q1 = d0.zip_high(d0);
    table.lookup_quad_store(
        simd,
        q0.zip_low(q0) | offs8,
        q0.zip_high(q0) | offs8,
        q1.zip_low(q1) | offs8,
        q1.zip_high(q1) | offs8,
        &mut halves[0],
    );
    let d1 = base.zip_high(base);
    let q2 = d1.zip_low(d1);
    let q3 = d1.zip_high(d1);
    table.lookup_quad_store(
        simd,
        q2.zip_low(q2) | offs8,
        q2.zip_high(q2) | offs8,
        q3.zip_low(q3) | offs8,
        q3.zip_high(q3) | offs8,
        &mut halves[1],
    );
}

/// Gathers 64 `W`-byte entries (`64 * W` output bytes) from `table` for `(b0, b1, b2, b3)`.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "keeps all 4 unpacked u8x16 index vectors and table constants in SIMD registers"
)]
fn emit_small_dict_64<S: Simd, T: SmallDictTable<S>, const W: usize>(
    simd: S,
    table: T,
    offs: u8x16<S>,
    b0: u8x16<S>,
    b1: u8x16<S>,
    b2: u8x16<S>,
    b3: u8x16<S>,
    dst: &mut [u8],
) {
    match W {
        1 => {
            let (chunks, _) = dst.as_chunks_mut::<64>();
            table.lookup_quad_store(simd, b0, b1, b2, b3, &mut chunks[0]);
        }
        2 => {
            let (chunks, _) = dst.as_chunks_mut::<64>();
            emit_small_dict_32_w2(simd, table, offs, b0, b1, &mut chunks[0]);
            emit_small_dict_32_w2(simd, table, offs, b2, b3, &mut chunks[1]);
        }
        4 => {
            let (chunks, _) = dst.as_chunks_mut::<64>();
            emit_small_dict_16_w4(simd, table, offs, b0, &mut chunks[0]);
            emit_small_dict_16_w4(simd, table, offs, b1, &mut chunks[1]);
            emit_small_dict_16_w4(simd, table, offs, b2, &mut chunks[2]);
            emit_small_dict_16_w4(simd, table, offs, b3, &mut chunks[3]);
        }
        8 => {
            let (chunks, _) = dst.as_chunks_mut::<128>();
            emit_small_dict_16_w8(simd, table, offs, b0, &mut chunks[0]);
            emit_small_dict_16_w8(simd, table, offs, b1, &mut chunks[1]);
            emit_small_dict_16_w8(simd, table, offs, b2, &mut chunks[2]);
            emit_small_dict_16_w8(simd, table, offs, b3, &mut chunks[3]);
        }
        _ => unreachable!("W validated in {{1, 2, 4, 8}}"),
    }
}

#[inline(always)]
fn gather_small_w1_core<S: Simd, T: SmallDictTable<S>, const W: usize, const CHECKED: bool>(
    simd: S,
    src: &[u8],
    table: T,
    dst: &mut [u8],
) -> (usize, u8) {
    let out_stride = 128 * W;
    let chunks = dst.len() / out_stride;
    let (src_16, _) = src[..chunks * 16].as_chunks::<16>();
    let bit_masks = u8x16::load_array_ref(
        simd,
        &[1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128],
    );
    let one = u8x16::splat(simd, 1);
    let offs = small_dict_lane_offs::<S, W>(simd);
    let mut max_v = u8x16::splat(simd, 0);

    for (chunk_idx, in_chunk) in src_16.iter().enumerate() {
        let raw = u8x16::load_array_ref(simd, in_chunk);
        let mut unpack_16 = |k: usize| -> u8x16<S> {
            let idx = u8x16::load_array_ref(simd, &DUP_1BIT_SHUFFLES[k]);
            let vals = (raw.swizzle_dyn(idx) & bit_masks).min(one);
            if CHECKED {
                max_v = max_v.max(vals);
            }
            vals
        };
        let base = chunk_idx * out_stride;
        let (a0, a1, a2, a3) = (unpack_16(0), unpack_16(1), unpack_16(2), unpack_16(3));
        emit_small_dict_64::<S, T, W>(
            simd,
            table,
            offs,
            a0,
            a1,
            a2,
            a3,
            &mut dst[base..base + 64 * W],
        );
        let (b0, b1, b2, b3) = (unpack_16(4), unpack_16(5), unpack_16(6), unpack_16(7));
        emit_small_dict_64::<S, T, W>(
            simd,
            table,
            offs,
            b0,
            b1,
            b2,
            b3,
            &mut dst[base + 64 * W..base + out_stride],
        );
    }

    (chunks * 16, if CHECKED { max_v.reduce_max() } else { 0 })
}

#[inline(always)]
fn gather_small_w2_core<S: Simd, T: SmallDictTable<S>, const W: usize, const CHECKED: bool>(
    simd: S,
    src: &[u8],
    table: T,
    dst: &mut [u8],
) -> (usize, u8) {
    let out_stride = 64 * W;
    let chunks = dst.len() / out_stride;
    let (src_16, _) = src[..chunks * 16].as_chunks::<16>();
    let mask = u8x16::splat(simd, 0x03);
    let offs = small_dict_lane_offs::<S, W>(simd);
    let mut max_v = u8x16::splat(simd, 0);

    for (chunk_idx, in_chunk) in src_16.iter().enumerate() {
        let raw = u8x16::load_array_ref(simd, in_chunk);
        let b0 = raw & mask;
        let b1 = (raw >> 2) & mask;
        let b2 = (raw >> 4) & mask;
        let b3 = raw >> 6;
        let z02_lo = b0.zip_low(b2);
        let z13_lo = b1.zip_low(b3);
        let z02_hi = b0.zip_high(b2);
        let z13_hi = b1.zip_high(b3);
        let o0 = z02_lo.zip_low(z13_lo);
        let o1 = z02_lo.zip_high(z13_lo);
        let o2 = z02_hi.zip_low(z13_hi);
        let o3 = z02_hi.zip_high(z13_hi);
        if CHECKED {
            max_v = max_v.max(o0).max(o1).max(o2).max(o3);
        }
        let base = chunk_idx * out_stride;
        emit_small_dict_64::<S, T, W>(
            simd,
            table,
            offs,
            o0,
            o1,
            o2,
            o3,
            &mut dst[base..base + out_stride],
        );
    }

    (chunks * 8, if CHECKED { max_v.reduce_max() } else { 0 })
}

#[inline(always)]
fn gather_small_w4_core<S: Simd, T: SmallDictTable<S>, const W: usize, const CHECKED: bool>(
    simd: S,
    src: &[u8],
    table: T,
    dst: &mut [u8],
) -> (usize, u8) {
    let mask = u8x16::splat(simd, 0x0F);
    let offs = small_dict_lane_offs::<S, W>(simd);
    let mut max_v = u8x16::splat(simd, 0);

    if W == 1 {
        let chunks = dst.len() / 64;
        let (src_32, _) = src[..chunks * 32].as_chunks::<32>();
        let (dst_64, _) = dst[..chunks * 64].as_chunks_mut::<64>();
        for (in_chunk, out_chunk) in src_32.iter().zip(dst_64.iter_mut()) {
            let r0 = u8x16::from_slice(simd, &in_chunk[0..16]);
            let r1 = u8x16::from_slice(simd, &in_chunk[16..32]);
            let (lo0, hi0) = (r0 & mask, r0 >> 4);
            let (b0, b1) = (lo0.zip_low(hi0), lo0.zip_high(hi0));
            let (lo1, hi1) = (r1 & mask, r1 >> 4);
            let (b2, b3) = (lo1.zip_low(hi1), lo1.zip_high(hi1));
            if CHECKED {
                max_v = max_v.max(b0).max(b1).max(b2).max(b3);
            }
            table.lookup_quad_store(simd, b0, b1, b2, b3, out_chunk);
        }
        return (chunks * 8, if CHECKED { max_v.reduce_max() } else { 0 });
    }

    let out_stride = 32 * W;
    let chunks = dst.len() / out_stride;
    let (src_16, _) = src[..chunks * 16].as_chunks::<16>();
    for (chunk_idx, in_chunk) in src_16.iter().enumerate() {
        let raw = u8x16::load_array_ref(simd, in_chunk);
        let lo = raw & mask;
        let hi = raw >> 4;
        let b0 = lo.zip_low(hi);
        let b1 = lo.zip_high(hi);
        if CHECKED {
            max_v = max_v.max(b0).max(b1);
        }
        let out = &mut dst[chunk_idx * out_stride..(chunk_idx + 1) * out_stride];
        match W {
            2 => {
                let (out_64, _) = out.as_chunks_mut::<64>();
                emit_small_dict_32_w2(simd, table, offs, b0, b1, &mut out_64[0]);
            }
            4 => {
                let (out_64, _) = out.as_chunks_mut::<64>();
                emit_small_dict_16_w4(simd, table, offs, b0, &mut out_64[0]);
                emit_small_dict_16_w4(simd, table, offs, b1, &mut out_64[1]);
            }
            8 => {
                let (out_128, _) = out.as_chunks_mut::<128>();
                emit_small_dict_16_w8(simd, table, offs, b0, &mut out_128[0]);
                emit_small_dict_16_w8(simd, table, offs, b1, &mut out_128[1]);
            }
            _ => unreachable!("W validated in {{2, 4, 8}}"),
        }
    }
    (chunks * 4, if CHECKED { max_v.reduce_max() } else { 0 })
}

#[inline(always)]
fn gather_small_w8_core<S: Simd, T: SmallDictTable<S>, const W: usize, const CHECKED: bool>(
    simd: S,
    src: &[u8],
    table: T,
    dst: &mut [u8],
) -> (usize, u8) {
    let offs = small_dict_lane_offs::<S, W>(simd);
    let mut max_v = u8x16::splat(simd, 0);

    match W {
        1 => {
            let chunks = dst.len() / 64;
            let (src_64, _) = src[..chunks * 64].as_chunks::<64>();
            let (dst_64, _) = dst[..chunks * 64].as_chunks_mut::<64>();
            for (in_chunk, out_chunk) in src_64.iter().zip(dst_64.iter_mut()) {
                let b0 = u8x16::from_slice(simd, &in_chunk[0..16]);
                let b1 = u8x16::from_slice(simd, &in_chunk[16..32]);
                let b2 = u8x16::from_slice(simd, &in_chunk[32..48]);
                let b3 = u8x16::from_slice(simd, &in_chunk[48..64]);
                if CHECKED {
                    max_v = max_v.max(b0).max(b1).max(b2).max(b3);
                }
                table.lookup_quad_store(simd, b0, b1, b2, b3, out_chunk);
            }
            (chunks * 8, if CHECKED { max_v.reduce_max() } else { 0 })
        }
        2 => {
            let chunks = dst.len() / 64;
            let (src_32, _) = src[..chunks * 32].as_chunks::<32>();
            let (dst_64, _) = dst[..chunks * 64].as_chunks_mut::<64>();
            for (in_chunk, out_chunk) in src_32.iter().zip(dst_64.iter_mut()) {
                let b0 = u8x16::from_slice(simd, &in_chunk[0..16]);
                let b1 = u8x16::from_slice(simd, &in_chunk[16..32]);
                if CHECKED {
                    max_v = max_v.max(b0).max(b1);
                }
                emit_small_dict_32_w2(simd, table, offs, b0, b1, out_chunk);
            }
            (chunks * 4, if CHECKED { max_v.reduce_max() } else { 0 })
        }
        4 => {
            let chunks = dst.len() / 64;
            let (src_16, _) = src[..chunks * 16].as_chunks::<16>();
            let (dst_64, _) = dst[..chunks * 64].as_chunks_mut::<64>();
            for (in_chunk, out_chunk) in src_16.iter().zip(dst_64.iter_mut()) {
                let b0 = u8x16::load_array_ref(simd, in_chunk);
                if CHECKED {
                    max_v = max_v.max(b0);
                }
                emit_small_dict_16_w4(simd, table, offs, b0, out_chunk);
            }
            (chunks * 2, if CHECKED { max_v.reduce_max() } else { 0 })
        }
        8 => {
            let chunks = dst.len() / 128;
            let (src_16, _) = src[..chunks * 16].as_chunks::<16>();
            let (dst_128, _) = dst[..chunks * 128].as_chunks_mut::<128>();
            for (in_chunk, out_chunk) in src_16.iter().zip(dst_128.iter_mut()) {
                let b0 = u8x16::load_array_ref(simd, in_chunk);
                if CHECKED {
                    max_v = max_v.max(b0);
                }
                emit_small_dict_16_w8(simd, table, offs, b0, out_chunk);
            }
            (chunks * 2, if CHECKED { max_v.reduce_max() } else { 0 })
        }
        _ => unreachable!("W validated in {{1, 2, 4, 8}}"),
    }
}

/// Decodes 16 indices (2 groups of `width ∈ {3, 5, 6, 7}`) from `s[base..base + width + 16]`.
#[inline(always)]
fn decode_u8x16_pair<S: Simd>(
    simd: S,
    s: &[u8],
    base: usize,
    width: usize,
    regs: PlanU32Regs<S>,
) -> u8x16<S> {
    let r0 = u8x16::from_slice(simd, &s[base..base + 16]);
    let r1 = u8x16::from_slice(simd, &s[base + width..base + width + 16]);
    let (lo0, hi0) = regs.decode(r0, r0);
    let (lo1, hi1) = regs.decode(r1, r1);
    lo0.narrow(hi0).narrow(lo1.narrow(hi1))
}

#[inline(always)]
fn gather_small_table_w4_w8<S: Simd, T: SmallDictTable<S>, const W: usize, const CHECKED: bool>(
    simd: S,
    src: &[u8],
    table: T,
    dst: &mut [u8],
    plan: &UnpackPlanU32,
) -> (usize, u8) {
    let width = usize::from(plan.width);
    let step = width * 2;
    let window = width + 16;
    assert!(step <= window);

    let regs = PlanU32Regs::load(simd, plan);
    let offs = small_dict_lane_offs::<S, W>(simd);
    let mut max_v = u8x16::splat(simd, 0);
    let out_stride = 16 * W;
    let total_pairs = dst.len() / out_stride;
    let mut s = src;
    let mut done_pairs = 0_usize;

    while done_pairs < total_pairs && s.len() >= window {
        let idx = decode_u8x16_pair(simd, s, 0, width, regs);
        if CHECKED {
            max_v = max_v.max(idx);
        }
        let out = &mut dst[done_pairs * out_stride..(done_pairs + 1) * out_stride];
        if W == 4 {
            let (chunks, _) = out.as_chunks_mut::<64>();
            emit_small_dict_16_w4(simd, table, offs, idx, &mut chunks[0]);
        } else {
            let (chunks, _) = out.as_chunks_mut::<128>();
            emit_small_dict_16_w8(simd, table, offs, idx, &mut chunks[0]);
        }
        s = &s[step..];
        done_pairs += 1;
    }

    (done_pairs * 2, if CHECKED { max_v.reduce_max() } else { 0 })
}

#[inline(always)]
fn gather_small_table_w1_w2<S: Simd, T: SmallDictTable<S>, const W: usize, const CHECKED: bool>(
    simd: S,
    src: &[u8],
    table: T,
    dst: &mut [u8],
    plan: &UnpackPlanU32,
) -> (usize, u8) {
    let width = usize::from(plan.width);
    let groups_per_iter = if W == 1 { 8 } else { 4 };
    let step = width * groups_per_iter;
    let window = width * (groups_per_iter - 1) + 16;
    assert!(step <= window);

    let regs = PlanU32Regs::load(simd, plan);
    let offs = small_dict_lane_offs::<S, W>(simd);
    let mut max_v = u8x16::splat(simd, 0);
    let (dst_64, _) = dst.as_chunks_mut::<64>();
    let mut s = src;
    let mut done_chunks = 0_usize;

    for out_chunk in dst_64 {
        if s.len() < window {
            break;
        }
        if W == 1 {
            let b0 = decode_u8x16_pair(simd, s, 0, width, regs);
            let b1 = decode_u8x16_pair(simd, s, width * 2, width, regs);
            let b2 = decode_u8x16_pair(simd, s, width * 4, width, regs);
            let b3 = decode_u8x16_pair(simd, s, width * 6, width, regs);
            if CHECKED {
                max_v = max_v.max(b0).max(b1).max(b2).max(b3);
            }
            table.lookup_quad_store(simd, b0, b1, b2, b3, out_chunk);
        } else {
            let b0 = decode_u8x16_pair(simd, s, 0, width, regs);
            let b1 = decode_u8x16_pair(simd, s, width * 2, width, regs);
            if CHECKED {
                max_v = max_v.max(b0).max(b1);
            }
            emit_small_dict_32_w2(simd, table, offs, b0, b1, out_chunk);
        }
        s = &s[step..];
        done_chunks += 1;
    }

    (
        done_chunks * groups_per_iter,
        if CHECKED { max_v.reduce_max() } else { 0 },
    )
}

#[inline(always)]
fn gather_small_dispatch_inner<
    S: Simd,
    T: SmallDictTable<S>,
    const W: usize,
    const CHECKED: bool,
>(
    simd: S,
    src: &[u8],
    bit_width: u8,
    table_buf: &[u8; 64],
    dst: &mut [u8],
) -> (usize, u8) {
    let table = T::load(simd, table_buf);
    match bit_width {
        1 => gather_small_w1_core::<S, T, W, CHECKED>(simd, src, table, dst),
        2 => gather_small_w2_core::<S, T, W, CHECKED>(simd, src, table, dst),
        4 => gather_small_w4_core::<S, T, W, CHECKED>(simd, src, table, dst),
        8 => gather_small_w8_core::<S, T, W, CHECKED>(simd, src, table, dst),
        3 | 5 | 6 | 7 => {
            let plan = &PLANS_U32[usize::from(bit_width) - 1];
            if W <= 2 {
                gather_small_table_w1_w2::<S, T, W, CHECKED>(simd, src, table, dst, plan)
            } else {
                gather_small_table_w4_w8::<S, T, W, CHECKED>(simd, src, table, dst, plan)
            }
        }
        _ => unreachable!("bit_width validated in 1..=8"),
    }
}

#[inline(never)]
fn gather_small_t16<const W: usize, const CHECKED: bool>(
    level: Level,
    src: &[u8],
    bit_width: u8,
    table_buf: &[u8; 64],
    dst: &mut [u8],
) -> (usize, u8) {
    dispatch!(level, simd => gather_small_dispatch_inner::<_, Table16<_>, W, CHECKED>(simd, src, bit_width, table_buf, dst))
}

#[inline(never)]
fn gather_small_t64<const W: usize, const CHECKED: bool>(
    level: Level,
    src: &[u8],
    bit_width: u8,
    table_buf: &[u8; 64],
    dst: &mut [u8],
) -> (usize, u8) {
    dispatch!(level, simd => gather_small_dispatch_inner::<_, Table64<_>, W, CHECKED>(simd, src, bit_width, table_buf, dst))
}

/// Scalar tail for `gather_packed_small_dict`, clamping out-of-range indices to `max_valid`
/// so untrusted input never panics before the checked error return.
fn gather_small_tail<const W: usize>(
    src: &[u8],
    bit_width: u8,
    table_buf: &[u8; 64],
    dict_len: u32,
    dst: &mut [u8],
) -> u8 {
    let w = usize::from(bit_width);
    let max_valid = (dict_len as usize) - 1;
    let (table_entries, _) = table_buf.as_chunks::<W>();
    let (dst_vals, _) = dst.as_chunks_mut::<W>();
    let (dst_groups, _) = dst_vals.as_chunks_mut::<8>();
    let needed = dst_groups.len() * w;
    assert!(src.len() >= needed);

    let mut max_val = 0_u8;
    for (src_group, dst_group) in src[..needed].chunks_exact(w).zip(dst_groups.iter_mut()) {
        let vals: [u8; 8] = if bit_width == 8 {
            std::array::from_fn(|i| src_group[i])
        } else {
            unpack_group_u8_scalar(src_group, bit_width)
        };
        for (slot, v) in dst_group.iter_mut().zip(vals) {
            max_val = max_val.max(v);
            *slot = table_entries[usize::from(v).min(max_valid)];
        }
    }
    max_val
}

/// Cold diagnostic scanner: returns the first unpacked `u8` index `>= max_exclusive` in `src`.
#[cold]
#[inline(never)]
fn find_first_ge_packed_u8(
    src: &[u8],
    bit_width: u8,
    group_count: usize,
    max_exclusive: u32,
) -> u32 {
    let w = usize::from(bit_width);
    let needed = group_count * w;
    if bit_width == 8 {
        for &v in &src[..needed] {
            if u32::from(v) >= max_exclusive {
                return u32::from(v);
            }
        }
    } else {
        for src_group in src[..needed].chunks_exact(w) {
            for v in unpack_group_u8_scalar(src_group, bit_width) {
                if u32::from(v) >= max_exclusive {
                    return u32::from(v);
                }
            }
        }
    }
    unreachable!("observed max >= max_exclusive guarantees an offending lane")
}

pub(super) fn gather_packed_small_dict_impl<const W: usize>(
    src: &[u8],
    bit_width: u8,
    dict: &[u8],
    dict_len: u32,
    bounded: bool,
    dst: &mut [u8],
) -> Result<bool, u32> {
    if !matches!(W, 1 | 2 | 4 | 8) || bit_width > 8 || dict_len == 0 {
        return Ok(false);
    }
    let dict_bytes = (dict_len as usize).saturating_mul(W);
    if dict_bytes > 64 {
        return Ok(false);
    }
    assert!(dst.len().is_multiple_of(8 * W));
    let total_groups = dst.len() / (8 * W);
    let width = usize::from(bit_width);
    assert!(src.len() >= total_groups * width);
    assert!(dict.len() >= dict_bytes);
    if total_groups == 0 {
        return Ok(true);
    }
    if bit_width == 0 {
        let entry: [u8; W] = std::array::from_fn(|i| dict[i]);
        let (dst_vals, _) = dst.as_chunks_mut::<W>();
        dst_vals.fill(entry);
        return Ok(true);
    }

    let level = Level::new();
    if !has_simd_bitpack(level) {
        return Ok(false);
    }

    let mut table_buf = [0_u8; 64];
    table_buf[..dict_bytes].copy_from_slice(&dict[..dict_bytes]);
    let effective_bytes = dict_bytes.min((1_usize << width) * W);
    let use_t16 = effective_bytes <= 16;
    let checked = !bounded && !bounded_by_bit_width(bit_width, dict_len);

    let (done_groups, mut observed_max) = match (use_t16, checked) {
        (true, false) => gather_small_t16::<W, false>(level, src, bit_width, &table_buf, dst),
        (true, true) => gather_small_t16::<W, true>(level, src, bit_width, &table_buf, dst),
        (false, false) => gather_small_t64::<W, false>(level, src, bit_width, &table_buf, dst),
        (false, true) => gather_small_t64::<W, true>(level, src, bit_width, &table_buf, dst),
    };

    if done_groups < total_groups {
        let tail_max = gather_small_tail::<W>(
            &src[done_groups * width..],
            bit_width,
            &table_buf,
            dict_len,
            &mut dst[done_groups * 8 * W..],
        );
        if checked {
            observed_max = observed_max.max(tail_max);
        }
    }

    if checked && u32::from(observed_max) >= dict_len {
        return Err(find_first_ge_packed_u8(
            src,
            bit_width,
            total_groups,
            dict_len,
        ));
    }
    Ok(true)
}
