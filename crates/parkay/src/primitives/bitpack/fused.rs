//! Fused zero-`unsafe` SIMD bit-unpacking + `min_delta` addition + Kogge-Stone prefix sum
//! for `DELTA_BINARY_PACKED` 32-bit and 64-bit integer streams.
//!
//! Each Parquet bit-packed group holds 8 deltas packed into `bit_width` bytes. Rather than
//! staging unpacked deltas onto the stack and running a second scalar accumulation pass,
//! these kernels add `min_delta` and compute the inclusive prefix sum directly in SIMD
//! registers, writing little-endian output bytes straight into `dst`.

use fearless_simd::{Level, dispatch, prelude::*, u8x16, u16x8, u32x4, u64x2};

use super::scalar::{unpack_group_u32_scalar, unpack_group_u64_scalar};
use super::tables::{PLANS_U32, PLANS_U64, UnpackPlanU32, UnpackPlanU64};
use super::unpack::{U32GroupSink, has_simd_bitpack, unpack_plan_u32_loop, unpack_plan_u64_loop};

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
