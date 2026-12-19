//! Zero-`unsafe` `fearless_simd` bit-unpacking kernels for `u8`, `u16`, `u32`, and `u64`
//! lanes, with fused register-level bounds validation (`unpack_groups_checked_*`).

use fearless_simd::{Level, dispatch, prelude::*, u8x16, u16x8, u32x4, u64x2};

use super::scalar::{
    unpack_tail_le_bytes_u16, unpack_tail_le_bytes_u32, unpack_tail_u8, unpack_tail_u16,
    unpack_tail_u32, unpack_tail_u64,
};
use super::tables::{DUP_1BIT_SHUFFLES, PLANS_U32, PLANS_U64, UnpackPlanU32, UnpackPlanU64};

/// Returns `true` when the runtime target is little-endian and supports both hardware
/// 16-byte shuffles (`tbl` / `vpshufb`) and per-lane variable shifts (`ushl` / `vpsrlvd`
/// / `vpsrlvq`).
#[inline]
pub(super) fn has_simd_bitpack(level: Level) -> bool {
    if !cfg!(target_endian = "little") {
        return false;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        level.as_avx2().is_some() || level.as_avx512().is_some()
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        !level.is_fallback()
    }
}

/// Returns `true` when every `bit_width`-bit unsigned integer is strictly less than
/// `max_exclusive`, making per-value bounds validation unnecessary.
#[inline]
pub(super) const fn bounded_by_bit_width(bit_width: u8, max_exclusive: u32) -> bool {
    bit_width < 32 && (1_u64 << bit_width) <= (max_exclusive as u64)
}

/// Sink for one unpacked 8-value `u16` group (either `[u16; 8]` or little-endian `[u8; 16]`).
trait U16GroupSink {
    fn store_u16x8<S: Simd>(&mut self, values: u16x8<S>);
}

impl U16GroupSink for [u16; 8] {
    #[inline(always)]
    fn store_u16x8<S: Simd>(&mut self, values: u16x8<S>) {
        values.store_slice(self);
    }
}

impl U16GroupSink for [u8; 16] {
    #[inline(always)]
    fn store_u16x8<S: Simd>(&mut self, values: u16x8<S>) {
        values.bitcast::<u8x16<S>>().store_slice(self);
    }
}

/// Sink for one unpacked 8-value `u32` group (either `[u32; 8]` or little-endian `[u8; 32]`).
pub(super) trait U32GroupSink {
    fn store_u32x4_pair<S: Simd>(&mut self, lo: u32x4<S>, hi: u32x4<S>);
}

impl U32GroupSink for [u32; 8] {
    #[inline(always)]
    fn store_u32x4_pair<S: Simd>(&mut self, lo: u32x4<S>, hi: u32x4<S>) {
        lo.store_slice(&mut self[0..4]);
        hi.store_slice(&mut self[4..8]);
    }
}

impl U32GroupSink for [u8; 32] {
    #[inline(always)]
    fn store_u32x4_pair<S: Simd>(&mut self, lo: u32x4<S>, hi: u32x4<S>) {
        lo.bitcast::<u8x16<S>>().store_slice(&mut self[0..16]);
        hi.bitcast::<u8x16<S>>().store_slice(&mut self[16..32]);
    }
}

/// Decodes 8 `u32` lanes from one or two 16-byte loads via [`UnpackPlanU32`].
#[inline(always)]
pub(super) fn decode_u32_lanes<S: Simd>(
    raw_lo: u8x16<S>,
    raw_hi: u8x16<S>,
    shuf_lo: u8x16<S>,
    shift_lo: u32x4<S>,
    shuf_hi: u8x16<S>,
    shift_hi: u32x4<S>,
    mask: u32x4<S>,
) -> (u32x4<S>, u32x4<S>) {
    let lo = (raw_lo.swizzle_dyn(shuf_lo).bitcast::<u32x4<S>>() >> shift_lo) & mask;
    let hi = (raw_hi.swizzle_dyn(shuf_hi).bitcast::<u32x4<S>>() >> shift_hi) & mask;
    (lo, hi)
}

// ---------------------------------------------------------------------------------------
// Universal table-driven kernels: u32 (widths 1..=25 and 26..=31)

/// Live NEON/AVX2 register set for [`UnpackPlanU32`] (`1..=25` bits).
#[derive(Clone, Copy)]
pub(super) struct PlanU32Regs<S: Simd> {
    pub(super) shuf_lo: u8x16<S>,
    pub(super) shift_lo: u32x4<S>,
    pub(super) shuf_hi: u8x16<S>,
    pub(super) shift_hi: u32x4<S>,
    pub(super) mask: u32x4<S>,
}

impl<S: Simd> PlanU32Regs<S> {
    #[inline(always)]
    pub(super) fn load(simd: S, plan: &UnpackPlanU32) -> Self {
        Self {
            shuf_lo: u8x16::load_array_ref(simd, &plan.shuf_lo),
            shift_lo: u32x4::load_array_ref(simd, &plan.shift_lo),
            shuf_hi: u8x16::load_array_ref(simd, &plan.shuf_hi),
            shift_hi: u32x4::load_array_ref(simd, &plan.shift_hi),
            mask: u32x4::splat(simd, plan.mask),
        }
    }

    #[inline(always)]
    pub(super) fn decode(self, raw_lo: u8x16<S>, raw_hi: u8x16<S>) -> (u32x4<S>, u32x4<S>) {
        decode_u32_lanes(
            raw_lo,
            raw_hi,
            self.shuf_lo,
            self.shift_lo,
            self.shuf_hi,
            self.shift_hi,
            self.mask,
        )
    }
}

/// Unpacks groups of width `1..=14` (`mid_byte == 0`) with 2× unrolling plus an
/// end-aligned SIMD tail when `src.len() >= 16` (zero scalar fallback for `>= 16`-byte
/// inputs, including 4-group `DELTA_BINARY_PACKED` miniblocks at `W >= 4`).
#[inline(always)]
fn unpack_plan_u32_one_load<S: Simd, G>(
    simd: S,
    src: &[u8],
    dst_groups: &mut [G],
    plan: &UnpackPlanU32,
    regs: PlanU32Regs<S>,
    mut emit: impl FnMut(&mut G, u32x4<S>, u32x4<S>),
) -> usize {
    let width = usize::from(plan.width);
    assert!((1..=14).contains(&width));
    let window2 = width + 16;
    assert!(width * 2 <= window2);
    let mut s = src;
    let mut done = 0_usize;

    let (dst_pairs, _) = dst_groups.as_chunks_mut::<2>();
    for dst_pair in dst_pairs {
        if s.len() < window2 {
            break;
        }
        let raw0 = u8x16::from_slice(simd, &s[..16]);
        let raw1 = u8x16::from_slice(simd, &s[width..window2]);
        let (lo0, hi0) = regs.decode(raw0, raw0);
        let (lo1, hi1) = regs.decode(raw1, raw1);
        emit(&mut dst_pair[0], lo0, hi0);
        emit(&mut dst_pair[1], lo1, hi1);
        s = &s[width * 2..];
        done += 2;
    }

    if done < dst_groups.len() && s.len() > 16 {
        let raw = u8x16::from_slice(simd, &s[..16]);
        let (lo, hi) = regs.decode(raw, raw);
        emit(&mut dst_groups[done], lo, hi);
        s = &s[width..];
        done += 1;
    }

    // End-aligned SIMD tail: when `src.len() >= 16` and `s.len() <= 16`, every remaining
    // group sits inside `src[src.len() - 16..]`, shifted by `16 - s.len()`. Any shuffle
    // byte `>= 16` lies past `W` bytes and is masked out by `& mask`.
    if done < dst_groups.len()
        && let Some(end_bytes) = src.last_chunk::<16>()
        && s.len() <= 16
    {
        let end_raw = u8x16::load_array_ref(simd, end_bytes);
        let delta = u8x16::splat(simd, (16 - s.len()) as u8);
        let step = u8x16::splat(simd, plan.width);
        let mut cur_lo = regs.shuf_lo + delta;
        let mut cur_hi = regs.shuf_hi + delta;
        for dst_group in &mut dst_groups[done..] {
            let (lo, hi) = decode_u32_lanes(
                end_raw,
                end_raw,
                cur_lo,
                regs.shift_lo,
                cur_hi,
                regs.shift_hi,
                regs.mask,
            );
            emit(dst_group, lo, hi);
            cur_lo += step;
            cur_hi += step;
        }
        done = dst_groups.len();
    }

    done
}

/// Unpacks groups of width `15..=25` (`mid_byte > 0`) with two 16-byte loads per group
/// plus an end-aligned SIMD tail for the final group when `src.len() >= 16`.
#[inline(always)]
fn unpack_plan_u32_two_loads<S: Simd, G>(
    simd: S,
    src: &[u8],
    dst_groups: &mut [G],
    plan: &UnpackPlanU32,
    regs: PlanU32Regs<S>,
    mut emit: impl FnMut(&mut G, u32x4<S>, u32x4<S>),
) -> usize {
    let width = usize::from(plan.width);
    let mid_byte = usize::from(plan.mid_byte);
    assert!((15..=25).contains(&width));
    assert!((1..=12).contains(&mid_byte));
    let window = mid_byte + 16;
    assert!(width <= window);

    let mut s = src;
    let mut done = 0_usize;
    for dst_group in &mut *dst_groups {
        if s.len() < window {
            break;
        }
        let raw_lo = u8x16::from_slice(simd, &s[..16]);
        let raw_hi = u8x16::from_slice(simd, &s[mid_byte..window]);
        let (lo, hi) = regs.decode(raw_lo, raw_hi);
        emit(dst_group, lo, hi);
        s = &s[width..];
        done += 1;
    }

    if done + 1 == dst_groups.len()
        && let Some(end_bytes) = src.last_chunk::<16>()
        && s.len() < window
    {
        let end_raw = u8x16::load_array_ref(simd, end_bytes);
        let (raw_lo, cur_lo) = if let Some(lo_bytes) = s.first_chunk::<16>() {
            (u8x16::load_array_ref(simd, lo_bytes), regs.shuf_lo)
        } else {
            (
                end_raw,
                regs.shuf_lo + u8x16::splat(simd, (16 - s.len()) as u8),
            )
        };
        let delta_hi = u8x16::splat(simd, (window - s.len()) as u8);
        let (lo, hi) = decode_u32_lanes(
            raw_lo,
            end_raw,
            cur_lo,
            regs.shift_lo,
            regs.shuf_hi + delta_hi,
            regs.shift_hi,
            regs.mask,
        );
        emit(&mut dst_groups[done], lo, hi);
        done += 1;
    }

    done
}

#[inline(always)]
pub(super) fn unpack_plan_u32_loop<S: Simd, G>(
    simd: S,
    src: &[u8],
    dst_groups: &mut [G],
    plan: &UnpackPlanU32,
    emit: impl FnMut(&mut G, u32x4<S>, u32x4<S>),
) -> usize {
    let regs = PlanU32Regs::load(simd, plan);
    if plan.mid_byte == 0 {
        unpack_plan_u32_one_load(simd, src, dst_groups, plan, regs, emit)
    } else {
        unpack_plan_u32_two_loads(simd, src, dst_groups, plan, regs, emit)
    }
}

#[inline(always)]
fn unpack_table_u32_core<S: Simd, G: U32GroupSink, const CHECKED: bool>(
    simd: S,
    src: &[u8],
    dst_groups: &mut [G],
    plan: &UnpackPlanU32,
) -> (usize, u32) {
    let mut max_lo = u32x4::splat(simd, 0);
    let mut max_hi = u32x4::splat(simd, 0);
    let done = unpack_plan_u32_loop(simd, src, dst_groups, plan, |dst_group, lo, hi| {
        if CHECKED {
            max_lo = max_lo.max(lo);
            max_hi = max_hi.max(hi);
        }
        dst_group.store_u32x4_pair(lo, hi);
    });
    let observed_max = if CHECKED {
        max_lo.max(max_hi).reduce_max()
    } else {
        0
    };
    (done, observed_max)
}

#[inline(never)]
fn unpack_table_u32(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u32; 8]],
    plan: &UnpackPlanU32,
) -> usize {
    dispatch!(level, simd => unpack_table_u32_core::<_, _, false>(simd, src, dst_groups, plan).0)
}

#[inline(never)]
fn unpack_table_checked_u32(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u32; 8]],
    plan: &UnpackPlanU32,
) -> (usize, u32) {
    dispatch!(level, simd => unpack_table_u32_core::<_, _, true>(simd, src, dst_groups, plan))
}

#[inline(never)]
fn unpack_table_le_bytes_u32(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u8; 32]],
    plan: &UnpackPlanU32,
) -> usize {
    dispatch!(level, simd => unpack_table_u32_core::<_, _, false>(simd, src, dst_groups, plan).0)
}

#[inline(never)]
fn unpack_table_checked_le_bytes_u32(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u8; 32]],
    plan: &UnpackPlanU32,
) -> (usize, u32) {
    dispatch!(level, simd => unpack_table_u32_core::<_, _, true>(simd, src, dst_groups, plan))
}

/// Decodes 8 lanes at width `26..=57` into four `u64x2` vectors via [`UnpackPlanU64`].
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "keeps all 4 pair shuffle/shift constants live in SIMD registers across the hot loop"
)]
pub(super) fn decode_u64_pairs<S: Simd>(
    simd: S,
    win: &[u8],
    b0: usize,
    b1: usize,
    b2: usize,
    b3: usize,
    shuf0: u8x16<S>,
    shift0: u64x2<S>,
    shuf1: u8x16<S>,
    shift1: u64x2<S>,
    shuf2: u8x16<S>,
    shift2: u64x2<S>,
    shuf3: u8x16<S>,
    shift3: u64x2<S>,
    mask: u64x2<S>,
) -> (u64x2<S>, u64x2<S>, u64x2<S>, u64x2<S>) {
    let p0 = (u8x16::from_slice(simd, &win[b0..b0 + 16])
        .swizzle_dyn(shuf0)
        .bitcast::<u64x2<S>>()
        >> shift0)
        & mask;
    let p1 = (u8x16::from_slice(simd, &win[b1..b1 + 16])
        .swizzle_dyn(shuf1)
        .bitcast::<u64x2<S>>()
        >> shift1)
        & mask;
    let p2 = (u8x16::from_slice(simd, &win[b2..b2 + 16])
        .swizzle_dyn(shuf2)
        .bitcast::<u64x2<S>>()
        >> shift2)
        & mask;
    let p3 = (u8x16::from_slice(simd, &win[b3..b3 + 16])
        .swizzle_dyn(shuf3)
        .bitcast::<u64x2<S>>()
        >> shift3)
        & mask;
    (p0, p1, p2, p3)
}

/// Unpacks groups of width `26..=57` into four `u64x2` pairs per group via
/// [`UnpackPlanU64`], plus an end-aligned SIMD tail for the final group when
/// `s.len() >= 16` (always true for `width >= 26` and `dst_groups.len() >= 1`).
#[inline(always)]
pub(super) fn unpack_plan_u64_loop<S: Simd, G>(
    simd: S,
    src: &[u8],
    dst_groups: &mut [G],
    plan: &UnpackPlanU64,
    mut emit: impl FnMut(&mut G, u64x2<S>, u64x2<S>, u64x2<S>, u64x2<S>),
) -> usize {
    let width = usize::from(plan.width);
    let max_base = usize::from(plan.max_base_byte);
    assert!((26..=57).contains(&width));
    assert!(max_base <= 42);
    let window = max_base + 16;
    assert!(width <= window);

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

    let mut s = src;
    let mut done = 0_usize;
    for dst_group in &mut *dst_groups {
        if s.len() < window {
            break;
        }
        let (p0, p1, p2, p3) = decode_u64_pairs(
            simd, s, b0, b1, b2, b3, shuf0, shift0, shuf1, shift1, shuf2, shift2, shuf3, shift3,
            mask,
        );
        emit(dst_group, p0, p1, p2, p3);
        s = &s[width..];
        done += 1;
    }

    if done + 1 == dst_groups.len()
        && let Some(end_bytes) = s.last_chunk::<16>()
        && s.len() < window
    {
        let end_raw = u8x16::load_array_ref(simd, end_bytes);
        let decode_tail_pair = |base: usize, shuf: u8x16<S>, shift: u64x2<S>| -> u64x2<S> {
            let (raw, cur_shuf) = if let Some(chunk) = s.get(base..base + 16) {
                (u8x16::from_slice(simd, chunk), shuf)
            } else {
                let delta = u8x16::splat(simd, (base + 16 - s.len()) as u8);
                (end_raw, shuf + delta)
            };
            (raw.swizzle_dyn(cur_shuf).bitcast::<u64x2<S>>() >> shift) & mask
        };
        let p0 = decode_tail_pair(b0, shuf0, shift0);
        let p1 = decode_tail_pair(b1, shuf1, shift1);
        let p2 = decode_tail_pair(b2, shuf2, shift2);
        let p3 = decode_tail_pair(b3, shuf3, shift3);
        emit(&mut dst_groups[done], p0, p1, p2, p3);
        done += 1;
    }

    done
}

#[inline(always)]
fn unpack_table_u32_wide_core<S: Simd, G: U32GroupSink, const CHECKED: bool>(
    simd: S,
    src: &[u8],
    dst_groups: &mut [G],
    plan: &UnpackPlanU64,
) -> (usize, u32) {
    let mut max_lo = u32x4::splat(simd, 0);
    let mut max_hi = u32x4::splat(simd, 0);
    let done = unpack_plan_u64_loop(simd, src, dst_groups, plan, |dst_group, p0, p1, p2, p3| {
        let lo = p0.narrow(p1);
        let hi = p2.narrow(p3);
        if CHECKED {
            max_lo = max_lo.max(lo);
            max_hi = max_hi.max(hi);
        }
        dst_group.store_u32x4_pair(lo, hi);
    });
    let observed_max = if CHECKED {
        max_lo.max(max_hi).reduce_max()
    } else {
        0
    };
    (done, observed_max)
}

#[inline(never)]
fn unpack_table_u32_wide(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u32; 8]],
    plan: &UnpackPlanU64,
) -> usize {
    dispatch!(level, simd => unpack_table_u32_wide_core::<_, _, false>(simd, src, dst_groups, plan).0)
}

#[inline(never)]
fn unpack_table_checked_u32_wide(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u32; 8]],
    plan: &UnpackPlanU64,
) -> (usize, u32) {
    dispatch!(level, simd => unpack_table_u32_wide_core::<_, _, true>(simd, src, dst_groups, plan))
}

#[inline(never)]
fn unpack_table_le_bytes_u32_wide(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u8; 32]],
    plan: &UnpackPlanU64,
) -> usize {
    dispatch!(level, simd => unpack_table_u32_wide_core::<_, _, false>(simd, src, dst_groups, plan).0)
}

#[inline(never)]
fn unpack_table_checked_le_bytes_u32_wide(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u8; 32]],
    plan: &UnpackPlanU64,
) -> (usize, u32) {
    dispatch!(level, simd => unpack_table_u32_wide_core::<_, _, true>(simd, src, dst_groups, plan))
}

// ---------------------------------------------------------------------------------------
// Universal table-driven kernels: u16 (widths 1..=15)

#[inline(always)]
fn unpack_table_u16_core<S: Simd, G: U16GroupSink, const CHECKED: bool>(
    simd: S,
    src: &[u8],
    dst_groups: &mut [G],
    plan: &UnpackPlanU32,
) -> (usize, u32) {
    let mut max_v = u16x8::splat(simd, 0);
    let done = unpack_plan_u32_loop(simd, src, dst_groups, plan, |dst_group, lo, hi| {
        let out = lo.narrow(hi);
        if CHECKED {
            max_v = max_v.max(out);
        }
        dst_group.store_u16x8(out);
    });
    let observed_max = if CHECKED {
        u32::from(max_v.reduce_max())
    } else {
        0
    };
    (done, observed_max)
}

#[inline(never)]
fn unpack_table_u16(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u16; 8]],
    plan: &UnpackPlanU32,
) -> usize {
    dispatch!(level, simd => unpack_table_u16_core::<_, _, false>(simd, src, dst_groups, plan).0)
}

#[inline(never)]
fn unpack_table_checked_u16(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u16; 8]],
    plan: &UnpackPlanU32,
) -> (usize, u32) {
    dispatch!(level, simd => unpack_table_u16_core::<_, _, true>(simd, src, dst_groups, plan))
}

#[inline(never)]
fn unpack_table_le_bytes_u16(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u8; 16]],
    plan: &UnpackPlanU32,
) -> usize {
    dispatch!(level, simd => unpack_table_u16_core::<_, _, false>(simd, src, dst_groups, plan).0)
}

#[inline(never)]
fn unpack_table_checked_le_bytes_u16(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u8; 16]],
    plan: &UnpackPlanU32,
) -> (usize, u32) {
    dispatch!(level, simd => unpack_table_u16_core::<_, _, true>(simd, src, dst_groups, plan))
}

// ---------------------------------------------------------------------------------------
// Direct register and table-driven kernels: u8 (widths 1..=8)

#[inline(always)]
fn unpack_u8_w1_core<S: Simd, const CHECKED: bool>(
    simd: S,
    src_16: &[[u8; 16]],
    dst_128: &mut [[u8; 128]],
) -> u32 {
    let bit_masks = u8x16::load_array_ref(
        simd,
        &[1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128],
    );
    let one = u8x16::splat(simd, 1);
    let mut max_v = u8x16::splat(simd, 0);

    for (in_chunk, out_chunk) in src_16.iter().zip(dst_128.iter_mut()) {
        let raw = u8x16::load_array_ref(simd, in_chunk);
        let (out_blocks, _) = out_chunk.as_chunks_mut::<16>();
        for (dup, out_block) in DUP_1BIT_SHUFFLES.iter().zip(out_blocks.iter_mut()) {
            let idx = u8x16::load_array_ref(simd, dup);
            let vals = (raw.swizzle_dyn(idx) & bit_masks).min(one);
            if CHECKED {
                max_v = max_v.max(vals);
            }
            vals.store_slice(out_block);
        }
    }

    if CHECKED {
        u32::from(max_v.reduce_max())
    } else {
        0
    }
}

#[inline(always)]
fn unpack_u8_w2_core<S: Simd, const CHECKED: bool>(
    simd: S,
    src_16: &[[u8; 16]],
    dst_64: &mut [[u8; 64]],
) -> u32 {
    let mask = u8x16::splat(simd, 0x03);
    let mut max_v = u8x16::splat(simd, 0);

    for (in_chunk, out_chunk) in src_16.iter().zip(dst_64.iter_mut()) {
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
        o0.store_slice(&mut out_chunk[0..16]);
        o1.store_slice(&mut out_chunk[16..32]);
        o2.store_slice(&mut out_chunk[32..48]);
        o3.store_slice(&mut out_chunk[48..64]);
    }

    if CHECKED {
        u32::from(max_v.reduce_max())
    } else {
        0
    }
}

#[inline(always)]
fn unpack_u8_w4_core<S: Simd, const CHECKED: bool>(
    simd: S,
    src_16: &[[u8; 16]],
    dst_32: &mut [[u8; 32]],
) -> u32 {
    let mask = u8x16::splat(simd, 0x0F);
    let mut max_v = u8x16::splat(simd, 0);

    for (in_chunk, out_chunk) in src_16.iter().zip(dst_32.iter_mut()) {
        let raw = u8x16::load_array_ref(simd, in_chunk);
        let lo_nib = raw & mask;
        let hi_nib = raw >> 4;
        let o0 = lo_nib.zip_low(hi_nib);
        let o1 = lo_nib.zip_high(hi_nib);
        if CHECKED {
            max_v = max_v.max(o0).max(o1);
        }
        o0.store_slice(&mut out_chunk[0..16]);
        o1.store_slice(&mut out_chunk[16..32]);
    }

    if CHECKED {
        u32::from(max_v.reduce_max())
    } else {
        0
    }
}

#[inline(always)]
fn unpack_table_u8_core<S: Simd, const CHECKED: bool>(
    simd: S,
    src: &[u8],
    dst_pairs: &mut [[u8; 16]],
    plan: &UnpackPlanU32,
) -> (usize, u32) {
    let width = usize::from(plan.width);
    assert!((1..=7).contains(&width));
    debug_assert_eq!(plan.mid_byte, 0);
    // Each iteration unpacks 2 groups (`2 * width < width + 16`), so one length check
    // proves both 16-byte loads and advancing `s` by `2 * width`.
    let window = width + 16;

    let shuf_lo = u8x16::load_array_ref(simd, &plan.shuf_lo);
    let shift_lo = u32x4::load_array_ref(simd, &plan.shift_lo);
    let shuf_hi = u8x16::load_array_ref(simd, &plan.shuf_hi);
    let shift_hi = u32x4::load_array_ref(simd, &plan.shift_hi);
    let mask = u32x4::splat(simd, plan.mask);
    let mut max_v = u8x16::splat(simd, 0);

    let mut s = src;
    let mut done_pairs = 0_usize;
    for dst_pair in dst_pairs {
        if s.len() < window {
            break;
        }
        let raw0 = u8x16::from_slice(simd, &s[..16]);
        let raw1 = u8x16::from_slice(simd, &s[width..window]);
        let (lo0, hi0) = decode_u32_lanes(raw0, raw0, shuf_lo, shift_lo, shuf_hi, shift_hi, mask);
        let (lo1, hi1) = decode_u32_lanes(raw1, raw1, shuf_lo, shift_lo, shuf_hi, shift_hi, mask);
        let out = lo0.narrow(hi0).narrow(lo1.narrow(hi1));
        if CHECKED {
            max_v = max_v.max(out);
        }
        out.store_slice(dst_pair);
        s = &s[width * 2..];
        done_pairs += 1;
    }

    let observed_max = if CHECKED {
        u32::from(max_v.reduce_max())
    } else {
        0
    };
    (done_pairs * 2, observed_max)
}

#[inline(never)]
fn unpack_u8_pow2<const W: usize, const CHECKED: bool>(
    level: Level,
    src: &[u8],
    dst: &mut [u8],
) -> (usize, u32) {
    match W {
        1 => {
            let (dst_128, _) = dst.as_chunks_mut::<128>();
            let chunks = dst_128.len();
            let (src_16, _) = src[..chunks * 16].as_chunks::<16>();
            let max =
                dispatch!(level, simd => unpack_u8_w1_core::<_, CHECKED>(simd, src_16, dst_128));
            (chunks * 16, max)
        }
        2 => {
            let (dst_64, _) = dst.as_chunks_mut::<64>();
            let chunks = dst_64.len();
            let (src_16, _) = src[..chunks * 16].as_chunks::<16>();
            let max =
                dispatch!(level, simd => unpack_u8_w2_core::<_, CHECKED>(simd, src_16, dst_64));
            (chunks * 8, max)
        }
        4 => {
            let (dst_32, _) = dst.as_chunks_mut::<32>();
            let chunks = dst_32.len();
            let (src_16, _) = src[..chunks * 16].as_chunks::<16>();
            let max =
                dispatch!(level, simd => unpack_u8_w4_core::<_, CHECKED>(simd, src_16, dst_32));
            (chunks * 4, max)
        }
        _ => (0, 0),
    }
}

#[inline(never)]
fn unpack_table_u8(
    level: Level,
    src: &[u8],
    dst_pairs: &mut [[u8; 16]],
    plan: &UnpackPlanU32,
) -> usize {
    dispatch!(level, simd => unpack_table_u8_core::<_, false>(simd, src, dst_pairs, plan).0)
}

#[inline(never)]
fn unpack_table_checked_u8(
    level: Level,
    src: &[u8],
    dst_pairs: &mut [[u8; 16]],
    plan: &UnpackPlanU32,
) -> (usize, u32) {
    dispatch!(level, simd => unpack_table_u8_core::<_, true>(simd, src, dst_pairs, plan))
}

#[inline(never)]
fn copy_checked_u8_simd(level: Level, src: &[u8], dst: &mut [u8]) -> u32 {
    #[inline(always)]
    fn run<S: Simd>(simd: S, src: &[u8], dst: &mut [u8]) -> u32 {
        let (src_16, src_tail) = src[..dst.len()].as_chunks::<16>();
        let (dst_16, dst_tail) = dst.as_chunks_mut::<16>();
        let mut max_v = u8x16::splat(simd, 0);
        for (in_chunk, out_chunk) in src_16.iter().zip(dst_16.iter_mut()) {
            let v = u8x16::load_array_ref(simd, in_chunk);
            max_v = max_v.max(v);
            v.store_slice(out_chunk);
        }
        let mut max_val = max_v.reduce_max();
        for (&b, out) in src_tail.iter().zip(dst_tail.iter_mut()) {
            *out = b;
            max_val = max_val.max(b);
        }
        u32::from(max_val)
    }

    dispatch!(level, simd => run(simd, src, dst))
}

// ---------------------------------------------------------------------------------------
// Byte-aligned direct widening / checked copy kernels (W = 8, 16, 32)

#[inline(always)]
fn widen_u8_to_u16_core<S: Simd, G: U16GroupSink, const CHECKED: bool>(
    simd: S,
    src: &[u8],
    dst_groups: &mut [G],
) -> u32 {
    let total_groups = dst_groups.len();
    let (dst_pairs, dst_rem) = dst_groups.as_chunks_mut::<2>();
    let (src_16, _) = src[..dst_pairs.len() * 16].as_chunks::<16>();
    let mut max_v = u8x16::splat(simd, 0);

    for (in_chunk, out_pair) in src_16.iter().zip(dst_pairs.iter_mut()) {
        let raw = u8x16::load_array_ref(simd, in_chunk);
        if CHECKED {
            max_v = max_v.max(raw);
        }
        let (lo, hi) = raw.widen();
        out_pair[0].store_u16x8(lo);
        out_pair[1].store_u16x8(hi);
    }

    let mut max_val = if CHECKED { max_v.reduce_max() } else { 0 };
    if let Some(last_dst) = dst_rem.first_mut() {
        let tail_src = &src[(total_groups - 1) * 8..total_groups * 8];
        let mut lanes = [0_u16; 8];
        for (slot, &b) in lanes.iter_mut().zip(tail_src) {
            *slot = u16::from(b);
            if CHECKED {
                max_val = max_val.max(b);
            }
        }
        last_dst.store_u16x8(u16x8::load_array_ref(simd, &lanes));
    }
    u32::from(max_val)
}

#[inline(never)]
fn widen_u8_to_u16<G: U16GroupSink, const CHECKED: bool>(
    level: Level,
    src: &[u8],
    dst_groups: &mut [G],
) -> u32 {
    dispatch!(level, simd => widen_u8_to_u16_core::<_, G, CHECKED>(simd, src, dst_groups))
}

#[inline(never)]
fn copy_checked_u16_sink<G: U16GroupSink>(level: Level, src: &[u8], dst_groups: &mut [G]) -> u32 {
    #[inline(always)]
    fn run<S: Simd, G: U16GroupSink>(simd: S, src: &[u8], dst_groups: &mut [G]) -> u32 {
        let (src_16, _) = src[..dst_groups.len() * 16].as_chunks::<16>();
        let mut max_v = u16x8::splat(simd, 0);
        for (in_chunk, out_group) in src_16.iter().zip(dst_groups.iter_mut()) {
            let v: u16x8<S> = u8x16::load_array_ref(simd, in_chunk).bitcast();
            max_v = max_v.max(v);
            out_group.store_u16x8(v);
        }
        u32::from(max_v.reduce_max())
    }

    dispatch!(level, simd => run(simd, src, dst_groups))
}

#[inline(always)]
fn unpack_u32_w4_core<S: Simd, G: U32GroupSink, const CHECKED: bool>(
    simd: S,
    src: &[u8],
    dst_groups: &mut [G],
) -> (usize, u32) {
    let (dst_quads, _) = dst_groups.as_chunks_mut::<4>();
    let (src_16, _) = src[..dst_quads.len() * 16].as_chunks::<16>();
    let mask = u8x16::splat(simd, 0x0F);
    let mut max_v = u8x16::splat(simd, 0);

    for (in_chunk, out_quad) in src_16.iter().zip(dst_quads.iter_mut()) {
        let raw = u8x16::load_array_ref(simd, in_chunk);
        let lo_nib = raw & mask;
        let hi_nib = raw >> 4;
        let b0 = lo_nib.zip_low(hi_nib);
        let b1 = lo_nib.zip_high(hi_nib);
        if CHECKED {
            max_v = max_v.max(b0).max(b1);
        }
        let (h0, h1) = b0.widen();
        let (h2, h3) = b1.widen();
        let (q0, q1) = h0.widen();
        let (q2, q3) = h1.widen();
        let (q4, q5) = h2.widen();
        let (q6, q7) = h3.widen();
        out_quad[0].store_u32x4_pair(q0, q1);
        out_quad[1].store_u32x4_pair(q2, q3);
        out_quad[2].store_u32x4_pair(q4, q5);
        out_quad[3].store_u32x4_pair(q6, q7);
    }

    let observed_max = if CHECKED {
        u32::from(max_v.reduce_max())
    } else {
        0
    };
    (dst_quads.len() * 4, observed_max)
}

#[inline(never)]
fn unpack_u32_w4<G: U32GroupSink, const CHECKED: bool>(
    level: Level,
    src: &[u8],
    dst_groups: &mut [G],
) -> (usize, u32) {
    dispatch!(level, simd => unpack_u32_w4_core::<_, G, CHECKED>(simd, src, dst_groups))
}

#[inline(always)]
fn widen_u8_to_u32_core<S: Simd, G: U32GroupSink, const CHECKED: bool>(
    simd: S,
    src: &[u8],
    dst_groups: &mut [G],
) -> u32 {
    let total_groups = dst_groups.len();
    let (dst_pairs, dst_rem) = dst_groups.as_chunks_mut::<2>();
    let (src_16, _) = src[..dst_pairs.len() * 16].as_chunks::<16>();
    let mut max_v = u8x16::splat(simd, 0);

    for (in_chunk, out_pair) in src_16.iter().zip(dst_pairs.iter_mut()) {
        let raw = u8x16::load_array_ref(simd, in_chunk);
        if CHECKED {
            max_v = max_v.max(raw);
        }
        let (w0, w1) = raw.widen();
        let (q0, q1) = w0.widen();
        let (q2, q3) = w1.widen();
        out_pair[0].store_u32x4_pair(q0, q1);
        out_pair[1].store_u32x4_pair(q2, q3);
    }

    let mut max_val = if CHECKED { max_v.reduce_max() } else { 0 };
    if let Some(last_dst) = dst_rem.first_mut() {
        let tail_src = &src[(total_groups - 1) * 8..total_groups * 8];
        let mut lanes = [0_u32; 8];
        for (slot, &b) in lanes.iter_mut().zip(tail_src) {
            *slot = u32::from(b);
            if CHECKED {
                max_val = max_val.max(b);
            }
        }
        last_dst.store_u32x4_pair(
            u32x4::from_slice(simd, &lanes[0..4]),
            u32x4::from_slice(simd, &lanes[4..8]),
        );
    }
    u32::from(max_val)
}

#[inline(never)]
fn widen_u8_to_u32<G: U32GroupSink, const CHECKED: bool>(
    level: Level,
    src: &[u8],
    dst_groups: &mut [G],
) -> u32 {
    dispatch!(level, simd => widen_u8_to_u32_core::<_, G, CHECKED>(simd, src, dst_groups))
}

#[inline(always)]
fn widen_u16_to_u32_core<S: Simd, G: U32GroupSink, const CHECKED: bool>(
    simd: S,
    src: &[u8],
    dst_groups: &mut [G],
) -> u32 {
    let (src_16, _) = src[..dst_groups.len() * 16].as_chunks::<16>();
    let mut max_v = u16x8::splat(simd, 0);
    for (in_chunk, out_group) in src_16.iter().zip(dst_groups.iter_mut()) {
        let raw: u16x8<S> = u8x16::load_array_ref(simd, in_chunk).bitcast();
        if CHECKED {
            max_v = max_v.max(raw);
        }
        let (lo, hi) = raw.widen();
        out_group.store_u32x4_pair(lo, hi);
    }
    if CHECKED {
        u32::from(max_v.reduce_max())
    } else {
        0
    }
}

#[inline(never)]
fn widen_u16_to_u32<G: U32GroupSink, const CHECKED: bool>(
    level: Level,
    src: &[u8],
    dst_groups: &mut [G],
) -> u32 {
    dispatch!(level, simd => widen_u16_to_u32_core::<_, G, CHECKED>(simd, src, dst_groups))
}

#[inline(never)]
fn copy_checked_u32_sink<G: U32GroupSink>(level: Level, src: &[u8], dst_groups: &mut [G]) -> u32 {
    #[inline(always)]
    fn run<S: Simd, G: U32GroupSink>(simd: S, src: &[u8], dst_groups: &mut [G]) -> u32 {
        let (src_32, _) = src[..dst_groups.len() * 32].as_chunks::<32>();
        let mut max_lo = u32x4::splat(simd, 0);
        let mut max_hi = u32x4::splat(simd, 0);
        for (in_chunk, out_group) in src_32.iter().zip(dst_groups.iter_mut()) {
            let lo: u32x4<S> = u8x16::from_slice(simd, &in_chunk[0..16]).bitcast();
            let hi: u32x4<S> = u8x16::from_slice(simd, &in_chunk[16..32]).bitcast();
            max_lo = max_lo.max(lo);
            max_hi = max_hi.max(hi);
            out_group.store_u32x4_pair(lo, hi);
        }
        max_lo.max(max_hi).reduce_max()
    }

    dispatch!(level, simd => run(simd, src, dst_groups))
}

// ---------------------------------------------------------------------------------------
// Universal table-driven & widening kernels: u64 (widths 1..=57)

#[inline(always)]
fn store_widened_u64_group<S: Simd>(dst_group: &mut [u64; 8], lo: u32x4<S>, hi: u32x4<S>) {
    let (p0, p1) = lo.widen();
    let (p2, p3) = hi.widen();
    p0.store_slice(&mut dst_group[0..2]);
    p1.store_slice(&mut dst_group[2..4]);
    p2.store_slice(&mut dst_group[4..6]);
    p3.store_slice(&mut dst_group[6..8]);
}

#[inline(never)]
fn unpack_table_u64_narrow(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u64; 8]],
    plan: &UnpackPlanU32,
) -> usize {
    #[inline(always)]
    fn run<S: Simd>(
        simd: S,
        src: &[u8],
        dst_groups: &mut [[u64; 8]],
        plan: &UnpackPlanU32,
    ) -> usize {
        unpack_plan_u32_loop(simd, src, dst_groups, plan, store_widened_u64_group)
    }

    dispatch!(level, simd => run(simd, src, dst_groups, plan))
}

#[inline(never)]
fn unpack_table_u64_wide(
    level: Level,
    src: &[u8],
    dst_groups: &mut [[u64; 8]],
    plan: &UnpackPlanU64,
) -> usize {
    #[inline(always)]
    fn run<S: Simd>(
        simd: S,
        src: &[u8],
        dst_groups: &mut [[u64; 8]],
        plan: &UnpackPlanU64,
    ) -> usize {
        unpack_plan_u64_loop(simd, src, dst_groups, plan, |dst_group, p0, p1, p2, p3| {
            p0.store_slice(&mut dst_group[0..2]);
            p1.store_slice(&mut dst_group[2..4]);
            p2.store_slice(&mut dst_group[4..6]);
            p3.store_slice(&mut dst_group[6..8]);
        })
    }

    dispatch!(level, simd => run(simd, src, dst_groups, plan))
}

#[inline(never)]
fn widen_u32_to_u64_simd(level: Level, src: &[u8], dst_groups: &mut [[u64; 8]]) {
    #[inline(always)]
    fn run<S: Simd>(simd: S, src: &[u8], dst_groups: &mut [[u64; 8]]) {
        let (src_32, _) = src[..dst_groups.len() * 32].as_chunks::<32>();
        for (in_chunk, out_group) in src_32.iter().zip(dst_groups.iter_mut()) {
            let lo: u32x4<S> = u8x16::from_slice(simd, &in_chunk[0..16]).bitcast();
            let hi: u32x4<S> = u8x16::from_slice(simd, &in_chunk[16..32]).bitcast();
            let (p0, p1) = lo.widen();
            let (p2, p3) = hi.widen();
            p0.store_slice(&mut out_group[0..2]);
            p1.store_slice(&mut out_group[2..4]);
            p2.store_slice(&mut out_group[4..6]);
            p3.store_slice(&mut out_group[6..8]);
        }
    }

    dispatch!(level, simd => run(simd, src, dst_groups));
}

// ---------------------------------------------------------------------------------------
// Cold first-offending-value scanners for checked entry points

#[cold]
#[inline(never)]
fn find_first_ge_u8(dst: &[u8], max_exclusive: u32) -> u32 {
    for &v in dst {
        if u32::from(v) >= max_exclusive {
            return u32::from(v);
        }
    }
    unreachable!("observed max >= max_exclusive guarantees an offending lane")
}

#[cold]
#[inline(never)]
fn find_first_ge_u16(dst: &[u16], max_exclusive: u32) -> u32 {
    for &v in dst {
        if u32::from(v) >= max_exclusive {
            return u32::from(v);
        }
    }
    unreachable!("observed max >= max_exclusive guarantees an offending lane")
}

#[cold]
#[inline(never)]
fn find_first_ge_le_bytes_u16(dst: &[u8], max_exclusive: u32) -> u32 {
    let (pairs, _) = dst.as_chunks::<2>();
    for &pair in pairs {
        let v = u32::from(u16::from_le_bytes(pair));
        if v >= max_exclusive {
            return v;
        }
    }
    unreachable!("observed max >= max_exclusive guarantees an offending lane")
}

#[cold]
#[inline(never)]
fn find_first_ge_u32(dst: &[u32], max_exclusive: u32) -> u32 {
    for &v in dst {
        if v >= max_exclusive {
            return v;
        }
    }
    unreachable!("observed max >= max_exclusive guarantees an offending lane")
}

#[cold]
#[inline(never)]
fn find_first_ge_le_bytes_u32(dst: &[u8], max_exclusive: u32) -> u32 {
    let (quads, _) = dst.as_chunks::<4>();
    for &quad in quads {
        let v = u32::from_le_bytes(quad);
        if v >= max_exclusive {
            return v;
        }
    }
    unreachable!("observed max >= max_exclusive guarantees an offending lane")
}

// ---------------------------------------------------------------------------------------
// Dispatch entry points

/// Unpacks `dst.len()` (`% 8 == 0`) values at `bit_width` (`0..=8`) into `u8`, optionally
/// returning the observed maximum when `CHECKED` is `true`.
fn dispatch_u8<const CHECKED: bool>(src: &[u8], dst: &mut [u8], bit_width: u8) -> u32 {
    assert!(dst.len().is_multiple_of(8));
    assert!(bit_width <= 8, "bit_width {bit_width} exceeds 8");
    let total_groups = dst.len() / 8;
    let width = usize::from(bit_width);
    assert!(src.len() >= total_groups * width);
    if total_groups == 0 {
        return 0;
    }
    if bit_width == 0 {
        dst.fill(0);
        return 0;
    }

    let level = Level::new();
    let use_simd = has_simd_bitpack(level);
    if bit_width == 8 {
        if CHECKED {
            return if use_simd {
                copy_checked_u8_simd(level, src, dst)
            } else {
                let mut max_val = 0_u8;
                for (&b, out) in src[..dst.len()].iter().zip(dst.iter_mut()) {
                    *out = b;
                    max_val = max_val.max(b);
                }
                u32::from(max_val)
            };
        }
        dst.copy_from_slice(&src[..dst.len()]);
        return 0;
    }

    let (done_groups, mut observed_max) = if use_simd {
        match bit_width {
            1 => unpack_u8_pow2::<1, CHECKED>(level, src, dst),
            2 => unpack_u8_pow2::<2, CHECKED>(level, src, dst),
            4 => unpack_u8_pow2::<4, CHECKED>(level, src, dst),
            3 | 5 | 6 | 7 => {
                let plan = &PLANS_U32[width - 1];
                let (dst_pairs, _) = dst.as_chunks_mut::<16>();
                if CHECKED {
                    unpack_table_checked_u8(level, src, dst_pairs, plan)
                } else {
                    (unpack_table_u8(level, src, dst_pairs, plan), 0)
                }
            }
            _ => unreachable!("bit_width validated in 1..=7"),
        }
    } else {
        (0, 0)
    };

    if done_groups < total_groups {
        let tail_max = unpack_tail_u8(
            &src[done_groups * width..],
            &mut dst[done_groups * 8..],
            bit_width,
        );
        if CHECKED {
            observed_max = observed_max.max(tail_max);
        }
    }
    observed_max
}

pub(super) fn unpack_u8_impl(src: &[u8], dst: &mut [u8], bit_width: u8) {
    let _ = dispatch_u8::<false>(src, dst, bit_width);
}

pub(super) fn unpack_checked_u8_impl(
    src: &[u8],
    dst: &mut [u8],
    bit_width: u8,
    max_exclusive: u32,
) -> Result<(), u32> {
    if bounded_by_bit_width(bit_width, max_exclusive) {
        let _ = dispatch_u8::<false>(src, dst, bit_width);
        return Ok(());
    }
    let observed_max = dispatch_u8::<true>(src, dst, bit_width);
    if !dst.is_empty() && observed_max >= max_exclusive {
        return Err(find_first_ge_u8(dst, max_exclusive));
    }
    Ok(())
}

fn dispatch_u16<const CHECKED: bool>(src: &[u8], dst: &mut [u16], bit_width: u8) -> u32 {
    assert!(dst.len().is_multiple_of(8));
    assert!(bit_width <= 16, "bit_width {bit_width} exceeds 16");
    let total_groups = dst.len() / 8;
    let width = usize::from(bit_width);
    assert!(src.len() >= total_groups * width);
    if total_groups == 0 {
        return 0;
    }
    if bit_width == 0 {
        dst.fill(0);
        return 0;
    }

    let (dst_groups, _) = dst.as_chunks_mut::<8>();
    if bit_width == 16 && !CHECKED {
        let (src_groups, _) = src[..total_groups * 16].as_chunks::<16>();
        for (src_group, dst_group) in src_groups.iter().zip(dst_groups.iter_mut()) {
            let (pairs, _) = src_group.as_chunks::<2>();
            *dst_group = std::array::from_fn(|i| u16::from_le_bytes(pairs[i]));
        }
        return 0;
    }

    let level = Level::new();
    let use_simd = has_simd_bitpack(level);

    if bit_width == 8 {
        if use_simd {
            return widen_u8_to_u16::<[u16; 8], CHECKED>(level, src, dst_groups);
        }
        let mut max_val = 0_u8;
        for (&b, out) in src[..dst.len()].iter().zip(dst.iter_mut()) {
            *out = u16::from(b);
            if CHECKED {
                max_val = max_val.max(b);
            }
        }
        return u32::from(max_val);
    }

    if bit_width == 16 {
        if use_simd {
            return copy_checked_u16_sink(level, src, dst_groups);
        }
        let (pairs, _) = src[..dst.len() * 2].as_chunks::<2>();
        let mut max_val = 0_u16;
        for (&pair, out) in pairs.iter().zip(dst.iter_mut()) {
            let v = u16::from_le_bytes(pair);
            *out = v;
            max_val = max_val.max(v);
        }
        return u32::from(max_val);
    }

    let (done_groups, mut observed_max) = if use_simd {
        let plan = &PLANS_U32[width - 1];
        if CHECKED {
            unpack_table_checked_u16(level, src, dst_groups, plan)
        } else {
            (unpack_table_u16(level, src, dst_groups, plan), 0)
        }
    } else {
        (0, 0)
    };

    if done_groups < total_groups {
        let tail_max = unpack_tail_u16(
            &src[done_groups * width..],
            &mut dst[done_groups * 8..],
            bit_width,
        );
        if CHECKED {
            observed_max = observed_max.max(tail_max);
        }
    }
    observed_max
}

pub(super) fn unpack_u16_impl(src: &[u8], dst: &mut [u16], bit_width: u8) {
    let _ = dispatch_u16::<false>(src, dst, bit_width);
}

pub(super) fn unpack_checked_u16_impl(
    src: &[u8],
    dst: &mut [u16],
    bit_width: u8,
    max_exclusive: u32,
) -> Result<(), u32> {
    if bounded_by_bit_width(bit_width, max_exclusive) {
        let _ = dispatch_u16::<false>(src, dst, bit_width);
        return Ok(());
    }
    let observed_max = dispatch_u16::<true>(src, dst, bit_width);
    if !dst.is_empty() && observed_max >= max_exclusive {
        return Err(find_first_ge_u16(dst, max_exclusive));
    }
    Ok(())
}

fn dispatch_le_bytes_u16<const CHECKED: bool>(src: &[u8], dst: &mut [u8], bit_width: u8) -> u32 {
    assert!(dst.len().is_multiple_of(16));
    assert!(bit_width <= 16, "bit_width {bit_width} exceeds 16");
    let total_groups = dst.len() / 16;
    let width = usize::from(bit_width);
    assert!(src.len() >= total_groups * width);
    if total_groups == 0 {
        return 0;
    }
    if bit_width == 0 {
        dst.fill(0);
        return 0;
    }

    let level = Level::new();
    let use_simd = has_simd_bitpack(level);
    let (dst_groups, _) = dst.as_chunks_mut::<16>();

    if bit_width == 8 {
        if use_simd {
            return widen_u8_to_u16::<[u8; 16], CHECKED>(level, src, dst_groups);
        }
        let (lanes, _) = dst.as_chunks_mut::<2>();
        let mut max_val = 0_u8;
        for (&b, out) in src[..lanes.len()].iter().zip(lanes.iter_mut()) {
            *out = [b, 0];
            if CHECKED {
                max_val = max_val.max(b);
            }
        }
        return u32::from(max_val);
    }

    if bit_width == 16 {
        if CHECKED {
            if use_simd {
                return copy_checked_u16_sink(level, src, dst_groups);
            }
            let (pairs, _) = src[..dst.len()].as_chunks::<2>();
            let (dst_pairs, _) = dst.as_chunks_mut::<2>();
            let mut max_val = 0_u16;
            for (&pair, out) in pairs.iter().zip(dst_pairs.iter_mut()) {
                *out = pair;
                max_val = max_val.max(u16::from_le_bytes(pair));
            }
            return u32::from(max_val);
        }
        dst.copy_from_slice(&src[..dst.len()]);
        return 0;
    }

    let (done_groups, mut observed_max) = if use_simd {
        let plan = &PLANS_U32[width - 1];
        if CHECKED {
            unpack_table_checked_le_bytes_u16(level, src, dst_groups, plan)
        } else {
            (unpack_table_le_bytes_u16(level, src, dst_groups, plan), 0)
        }
    } else {
        (0, 0)
    };

    if done_groups < total_groups {
        let tail_max = unpack_tail_le_bytes_u16(
            &src[done_groups * width..],
            &mut dst[done_groups * 16..],
            bit_width,
        );
        if CHECKED {
            observed_max = observed_max.max(tail_max);
        }
    }
    observed_max
}

pub(super) fn unpack_le_bytes_u16_impl(src: &[u8], dst: &mut [u8], bit_width: u8) {
    let _ = dispatch_le_bytes_u16::<false>(src, dst, bit_width);
}

pub(super) fn unpack_checked_le_bytes_u16_impl(
    src: &[u8],
    dst: &mut [u8],
    bit_width: u8,
    max_exclusive: u32,
) -> Result<(), u32> {
    if bounded_by_bit_width(bit_width, max_exclusive) {
        let _ = dispatch_le_bytes_u16::<false>(src, dst, bit_width);
        return Ok(());
    }
    let observed_max = dispatch_le_bytes_u16::<true>(src, dst, bit_width);
    if !dst.is_empty() && observed_max >= max_exclusive {
        return Err(find_first_ge_le_bytes_u16(dst, max_exclusive));
    }
    Ok(())
}

fn dispatch_u32<const CHECKED: bool>(src: &[u8], dst: &mut [u32], bit_width: u8) -> u32 {
    assert!(dst.len().is_multiple_of(8));
    assert!(bit_width <= 32, "bit_width {bit_width} exceeds 32");
    let total_groups = dst.len() / 8;
    let width = usize::from(bit_width);
    assert!(src.len() >= total_groups * width);
    if total_groups == 0 {
        return 0;
    }
    if bit_width == 0 {
        dst.fill(0);
        return 0;
    }

    let (dst_groups, _) = dst.as_chunks_mut::<8>();
    if bit_width == 32 && !CHECKED {
        let (src_groups, _) = src[..total_groups * 32].as_chunks::<32>();
        for (src_group, dst_group) in src_groups.iter().zip(dst_groups.iter_mut()) {
            let (quads, _) = src_group.as_chunks::<4>();
            *dst_group = std::array::from_fn(|i| u32::from_le_bytes(quads[i]));
        }
        return 0;
    }

    let level = Level::new();
    let use_simd = has_simd_bitpack(level);

    if bit_width == 8 {
        if use_simd {
            return widen_u8_to_u32::<[u32; 8], CHECKED>(level, src, dst_groups);
        }
        let mut max_val = 0_u8;
        for (&b, out) in src[..dst.len()].iter().zip(dst.iter_mut()) {
            *out = u32::from(b);
            if CHECKED {
                max_val = max_val.max(b);
            }
        }
        return u32::from(max_val);
    }

    if bit_width == 16 {
        if use_simd {
            return widen_u16_to_u32::<[u32; 8], CHECKED>(level, src, dst_groups);
        }
        let (pairs, _) = src[..dst.len() * 2].as_chunks::<2>();
        let mut max_val = 0_u16;
        for (&pair, out) in pairs.iter().zip(dst.iter_mut()) {
            let v = u16::from_le_bytes(pair);
            *out = u32::from(v);
            if CHECKED {
                max_val = max_val.max(v);
            }
        }
        return u32::from(max_val);
    }

    if bit_width == 32 {
        if use_simd {
            return copy_checked_u32_sink(level, src, dst_groups);
        }
        let (quads, _) = src[..dst.len() * 4].as_chunks::<4>();
        let mut max_val = 0_u32;
        for (&quad, out) in quads.iter().zip(dst.iter_mut()) {
            let v = u32::from_le_bytes(quad);
            *out = v;
            max_val = max_val.max(v);
        }
        return max_val;
    }

    let (done_groups, mut observed_max) = if !use_simd {
        (0, 0)
    } else if bit_width == 4 {
        unpack_u32_w4::<[u32; 8], CHECKED>(level, src, dst_groups)
    } else if bit_width <= 25 {
        let plan = &PLANS_U32[width - 1];
        if CHECKED {
            unpack_table_checked_u32(level, src, dst_groups, plan)
        } else {
            (unpack_table_u32(level, src, dst_groups, plan), 0)
        }
    } else {
        let plan = &PLANS_U64[width - 26];
        if CHECKED {
            unpack_table_checked_u32_wide(level, src, dst_groups, plan)
        } else {
            (unpack_table_u32_wide(level, src, dst_groups, plan), 0)
        }
    };

    if done_groups < total_groups {
        let tail_max = unpack_tail_u32(
            &src[done_groups * width..],
            &mut dst[done_groups * 8..],
            bit_width,
        );
        if CHECKED {
            observed_max = observed_max.max(tail_max);
        }
    }
    observed_max
}

pub(super) fn unpack_u32_impl(src: &[u8], dst: &mut [u32], bit_width: u8) {
    let _ = dispatch_u32::<false>(src, dst, bit_width);
}

pub(super) fn unpack_checked_u32_impl(
    src: &[u8],
    dst: &mut [u32],
    bit_width: u8,
    max_exclusive: u32,
) -> Result<(), u32> {
    if bounded_by_bit_width(bit_width, max_exclusive) {
        let _ = dispatch_u32::<false>(src, dst, bit_width);
        return Ok(());
    }
    let observed_max = dispatch_u32::<true>(src, dst, bit_width);
    if !dst.is_empty() && observed_max >= max_exclusive {
        return Err(find_first_ge_u32(dst, max_exclusive));
    }
    Ok(())
}

fn dispatch_le_bytes_u32<const CHECKED: bool>(src: &[u8], dst: &mut [u8], bit_width: u8) -> u32 {
    assert!(dst.len().is_multiple_of(32));
    assert!(bit_width <= 32, "bit_width {bit_width} exceeds 32");
    let total_groups = dst.len() / 32;
    let width = usize::from(bit_width);
    assert!(src.len() >= total_groups * width);
    if total_groups == 0 {
        return 0;
    }
    if bit_width == 0 {
        dst.fill(0);
        return 0;
    }

    let level = Level::new();
    let use_simd = has_simd_bitpack(level);
    let (dst_groups, _) = dst.as_chunks_mut::<32>();

    if bit_width == 8 {
        if use_simd {
            return widen_u8_to_u32::<[u8; 32], CHECKED>(level, src, dst_groups);
        }
        let (lanes, _) = dst.as_chunks_mut::<4>();
        let mut max_val = 0_u8;
        for (&b, out) in src[..lanes.len()].iter().zip(lanes.iter_mut()) {
            *out = [b, 0, 0, 0];
            if CHECKED {
                max_val = max_val.max(b);
            }
        }
        return u32::from(max_val);
    }

    if bit_width == 16 {
        if use_simd {
            return widen_u16_to_u32::<[u8; 32], CHECKED>(level, src, dst_groups);
        }
        let (pairs, _) = src[..total_groups * 16].as_chunks::<2>();
        let (lanes, _) = dst.as_chunks_mut::<4>();
        let mut max_val = 0_u16;
        for (&pair, out) in pairs.iter().zip(lanes.iter_mut()) {
            *out = [pair[0], pair[1], 0, 0];
            if CHECKED {
                max_val = max_val.max(u16::from_le_bytes(pair));
            }
        }
        return u32::from(max_val);
    }

    if bit_width == 32 {
        if CHECKED {
            if use_simd {
                return copy_checked_u32_sink(level, src, dst_groups);
            }
            let (quads, _) = src[..dst.len()].as_chunks::<4>();
            let (lanes, _) = dst.as_chunks_mut::<4>();
            let mut max_val = 0_u32;
            for (&quad, out) in quads.iter().zip(lanes.iter_mut()) {
                *out = quad;
                max_val = max_val.max(u32::from_le_bytes(quad));
            }
            return max_val;
        }
        dst.copy_from_slice(&src[..dst.len()]);
        return 0;
    }

    let (done_groups, mut observed_max) = if !use_simd {
        (0, 0)
    } else if bit_width == 4 {
        unpack_u32_w4::<[u8; 32], CHECKED>(level, src, dst_groups)
    } else if bit_width <= 25 {
        let plan = &PLANS_U32[width - 1];
        if CHECKED {
            unpack_table_checked_le_bytes_u32(level, src, dst_groups, plan)
        } else {
            (unpack_table_le_bytes_u32(level, src, dst_groups, plan), 0)
        }
    } else {
        let plan = &PLANS_U64[width - 26];
        if CHECKED {
            unpack_table_checked_le_bytes_u32_wide(level, src, dst_groups, plan)
        } else {
            (
                unpack_table_le_bytes_u32_wide(level, src, dst_groups, plan),
                0,
            )
        }
    };

    if done_groups < total_groups {
        let tail_max = unpack_tail_le_bytes_u32(
            &src[done_groups * width..],
            &mut dst[done_groups * 32..],
            bit_width,
        );
        if CHECKED {
            observed_max = observed_max.max(tail_max);
        }
    }
    observed_max
}

pub(super) fn unpack_le_bytes_u32_impl(src: &[u8], dst: &mut [u8], bit_width: u8) {
    let _ = dispatch_le_bytes_u32::<false>(src, dst, bit_width);
}

pub(super) fn unpack_checked_le_bytes_u32_impl(
    src: &[u8],
    dst: &mut [u8],
    bit_width: u8,
    max_exclusive: u32,
) -> Result<(), u32> {
    if bounded_by_bit_width(bit_width, max_exclusive) {
        let _ = dispatch_le_bytes_u32::<false>(src, dst, bit_width);
        return Ok(());
    }
    let observed_max = dispatch_le_bytes_u32::<true>(src, dst, bit_width);
    if !dst.is_empty() && observed_max >= max_exclusive {
        return Err(find_first_ge_le_bytes_u32(dst, max_exclusive));
    }
    Ok(())
}

pub(super) fn unpack_u64_impl(src: &[u8], dst: &mut [u64], bit_width: u8) {
    assert!(dst.len().is_multiple_of(8));
    assert!(bit_width <= 64, "bit_width {bit_width} exceeds 64");
    let total_groups = dst.len() / 8;
    let width = usize::from(bit_width);
    assert!(src.len() >= total_groups * width);
    if total_groups == 0 {
        return;
    }
    if bit_width == 0 {
        dst.fill(0);
        return;
    }
    if bit_width == 64 {
        let (src_groups, _) = src[..total_groups * 64].as_chunks::<64>();
        let (dst_groups, _) = dst.as_chunks_mut::<8>();
        for (src_group, dst_group) in src_groups.iter().zip(dst_groups.iter_mut()) {
            let (words, _) = src_group.as_chunks::<8>();
            *dst_group = std::array::from_fn(|i| u64::from_le_bytes(words[i]));
        }
        return;
    }

    let level = Level::new();
    let use_simd = has_simd_bitpack(level);
    let (dst_groups, _) = dst.as_chunks_mut::<8>();

    if bit_width == 32 && use_simd {
        widen_u32_to_u64_simd(level, src, dst_groups);
        return;
    }

    let done_groups = if !use_simd || bit_width >= 58 {
        0
    } else if bit_width <= 25 {
        unpack_table_u64_narrow(level, src, dst_groups, &PLANS_U32[width - 1])
    } else {
        unpack_table_u64_wide(level, src, dst_groups, &PLANS_U64[width - 26])
    };

    if done_groups < total_groups {
        unpack_tail_u64(
            &src[done_groups * width..],
            &mut dst[done_groups * 8..],
            bit_width,
        );
    }
}
