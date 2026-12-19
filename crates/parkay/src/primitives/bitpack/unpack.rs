//! Zero-`unsafe` `fearless_simd` bit-unpacking drivers (`u32`, `u64`) and slice unpackers
//! (`u8`, LE-byte `u16`, `u32`, LE-byte `u32`, `u64`) with fused register-level bounds
//! validation (`unpack_groups_checked_*`).

use fearless_simd::{Level, dispatch, prelude::*, u8x16, u16x8, u32x4, u64x2};

use super::scalar::{unpack_group_u32_scalar, unpack_group_u64_scalar, unpack_tail_u8};
use super::tables::{DUP_1BIT_SHUFFLES, PLANS_U32, PLANS_U64, UnpackPlanU32, UnpackPlanU64};

/// Returns `true` when the runtime target is little-endian and supports both hardware
/// 16-byte shuffles (`tbl` / `vpshufb`) and per-lane variable shifts (`ushl` / `vpsrlvd`
/// / `vpsrlvq`).
#[inline]
fn has_simd_bitpack(level: Level) -> bool {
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
const fn bounded_by_bit_width(bit_width: u8, max_exclusive: u32) -> bool {
    bit_width < 32 && (1_u64 << bit_width) <= (max_exclusive as u64)
}

// ---------------------------------------------------------------------------------------
// Format-agnostic Layer 1 register-yielding SIMD drivers (`u32` and `u64`)

/// Register-level consumer of 8-value bit-packed `u32` groups produced by
/// [`drive_packed_u32`].
pub(crate) trait PackedU32Sink<S: Simd> {
    /// Output slot for one 8-value decoded group.
    type Group;
    /// Summary state returned by [`finish_simd`](Self::finish_simd) (for example, a
    /// running carry or observed maximum).
    type State;

    /// Consumes one 8-value group decoded as two `u32x4` vectors into `dst`.
    fn emit_u32x4_pair(&mut self, simd: S, dst: &mut Self::Group, lo: u32x4<S>, hi: u32x4<S>);

    /// Consumes two consecutive 8-value groups (16 values) decoded as four `u32x4`
    /// vectors into `dst`. Defaults to two [`emit_u32x4_pair`](Self::emit_u32x4_pair) calls.
    #[inline(always)]
    fn emit_u32x4_quad(
        &mut self,
        simd: S,
        dst: &mut [Self::Group; 2],
        lo0: u32x4<S>,
        hi0: u32x4<S>,
        lo1: u32x4<S>,
        hi1: u32x4<S>,
    ) {
        self.emit_u32x4_pair(simd, &mut dst[0], lo0, hi0);
        self.emit_u32x4_pair(simd, &mut dst[1], lo1, hi1);
    }

    /// Consumes one 8-value group decoded as a `u16x8` vector (`bit_width == 16`).
    /// Defaults to widening to `(u32x4, u32x4)`.
    #[inline(always)]
    fn emit_u16x8(&mut self, simd: S, dst: &mut Self::Group, v: u16x8<S>) {
        let (lo, hi) = v.widen();
        self.emit_u32x4_pair(simd, dst, lo, hi);
    }

    /// Consumes two consecutive 8-value groups (16 values) decoded as a `u8x16` vector
    /// (`bit_width` in `{4, 8}`). Defaults to widening to two `u16x8` calls.
    #[inline(always)]
    fn emit_u8x16(&mut self, simd: S, dst: &mut [Self::Group; 2], v: u8x16<S>) {
        let (w0, w1) = v.widen();
        self.emit_u16x8(simd, &mut dst[0], w0);
        self.emit_u16x8(simd, &mut dst[1], w1);
    }

    /// Finalizes SIMD state after the driver loop completes.
    fn finish_simd(self, simd: S) -> Self::State;
}

/// Factory that constructs a [`PackedU32Sink`] inside `fearless_simd::dispatch!` and
/// consumes any remaining scalar groups outside SIMD.
pub(crate) trait PackedU32SinkFactory {
    /// Highest bit width (`<= 32`) handled by the SIMD driver. Widths above this are
    /// pruned at compile time from the SIMD kernel and fall through to scalar.
    const MAX_BIT_WIDTH: u8 = 32;
    type Group;
    type State;
    type Sink<S: Simd>: PackedU32Sink<S, Group = Self::Group, State = Self::State>;
    type Output;

    fn create<S: Simd>(&self, simd: S) -> Self::Sink<S>;
    fn apply_simd(&mut self, state: Self::State);
    fn emit_scalar_group(&mut self, dst: &mut Self::Group, values: [u32; 8]);
    fn finish(self) -> Self::Output;
}

/// Register-level consumer of 8-value bit-packed `u64` groups produced by
/// [`drive_packed_u64`].
pub(crate) trait PackedU64Sink<S: Simd> {
    /// Output slot for one 8-value decoded group.
    type Group;
    /// Summary state returned by [`finish_simd`](Self::finish_simd).
    type State;

    /// Consumes one 8-value group decoded as four `u64x2` vectors into `dst`.
    fn emit_u64x2_quad(
        &mut self,
        simd: S,
        dst: &mut Self::Group,
        p0: u64x2<S>,
        p1: u64x2<S>,
        p2: u64x2<S>,
        p3: u64x2<S>,
    );

    /// Consumes one 8-value group decoded as two `u32x4` vectors (`bit_width` in `1..=25`
    /// or `32`). Defaults to widening `(lo, hi)` into four `u64x2` vectors.
    #[inline(always)]
    fn emit_u32x4_pair(&mut self, simd: S, dst: &mut Self::Group, lo: u32x4<S>, hi: u32x4<S>) {
        let (p0, p1) = lo.widen();
        let (p2, p3) = hi.widen();
        self.emit_u64x2_quad(simd, dst, p0, p1, p2, p3);
    }

    /// Finalizes SIMD state after the driver loop completes.
    fn finish_simd(self, simd: S) -> Self::State;
}

/// Factory that constructs a [`PackedU64Sink`] inside `fearless_simd::dispatch!` and
/// consumes any remaining scalar groups outside SIMD.
pub(crate) trait PackedU64SinkFactory {
    /// Highest bit width (`<= 64`) handled by the SIMD driver. Widths above this are
    /// pruned at compile time from the SIMD kernel and fall through to scalar.
    const MAX_BIT_WIDTH: u8 = 64;
    type Group;
    type State;
    type Sink<S: Simd>: PackedU64Sink<S, Group = Self::Group, State = Self::State>;
    type Output;

    fn create<S: Simd>(&self, simd: S) -> Self::Sink<S>;
    fn apply_simd(&mut self, state: Self::State);
    fn emit_scalar_group(&mut self, dst: &mut Self::Group, values: [u64; 8]);
    fn finish(self) -> Self::Output;
}

// ---------------------------------------------------------------------------------------
// Shared horizontal table-driven decode loops (`1..=25` via u32x4, `26..=57` via u64x2)

#[inline(always)]
fn decode_u32_lanes<S: Simd>(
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

#[derive(Clone, Copy)]
struct PlanU32Regs<S: Simd> {
    shuf_lo: u8x16<S>,
    shift_lo: u32x4<S>,
    shuf_hi: u8x16<S>,
    shift_hi: u32x4<S>,
    mask: u32x4<S>,
}

impl<S: Simd> PlanU32Regs<S> {
    #[inline(always)]
    fn load(simd: S, plan: &UnpackPlanU32) -> Self {
        Self {
            shuf_lo: u8x16::load_array_ref(simd, &plan.shuf_lo),
            shift_lo: u32x4::load_array_ref(simd, &plan.shift_lo),
            shuf_hi: u8x16::load_array_ref(simd, &plan.shuf_hi),
            shift_hi: u32x4::load_array_ref(simd, &plan.shift_hi),
            mask: u32x4::splat(simd, plan.mask),
        }
    }

    #[inline(always)]
    fn decode(self, raw_lo: u8x16<S>, raw_hi: u8x16<S>) -> (u32x4<S>, u32x4<S>) {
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

/// Drives groups of width `1..=14` (`mid_byte == 0`) with 2× unrolling plus an
/// end-aligned SIMD tail when `src.len() >= 16`.
#[inline(always)]
fn drive_plan_u32_one_load<S: Simd, K: PackedU32Sink<S>>(
    simd: S,
    src: &[u8],
    dst: &mut [K::Group],
    plan: &UnpackPlanU32,
    mut sink: K,
) -> (usize, K) {
    let width = usize::from(plan.width);
    assert!((1..=14).contains(&width));
    let window2 = width + 16;
    assert!(width * 2 <= window2);
    let regs = PlanU32Regs::load(simd, plan);

    let mut s = src;
    let mut done = 0_usize;
    let (dst_pairs, _) = dst.as_chunks_mut::<2>();
    for dst_pair in dst_pairs {
        if s.len() < window2 {
            break;
        }
        let raw0 = u8x16::from_slice(simd, &s[..16]);
        let raw1 = u8x16::from_slice(simd, &s[width..window2]);
        let (lo0, hi0) = regs.decode(raw0, raw0);
        let (lo1, hi1) = regs.decode(raw1, raw1);
        sink.emit_u32x4_quad(simd, dst_pair, lo0, hi0, lo1, hi1);
        s = &s[width * 2..];
        done += 2;
    }

    if done < dst.len() && s.len() > 16 {
        let raw = u8x16::from_slice(simd, &s[..16]);
        let (lo, hi) = regs.decode(raw, raw);
        sink.emit_u32x4_pair(simd, &mut dst[done], lo, hi);
        s = &s[width..];
        done += 1;
    }

    // End-aligned SIMD tail: when `src.len() >= 16` and `s.len() <= 16`, every remaining
    // group sits inside `src[src.len() - 16..]`, shifted by `16 - s.len()`. Any shuffle
    // byte `>= 16` lies past `W` bytes and is masked out by `& mask`.
    if done < dst.len()
        && let Some(end_bytes) = src.last_chunk::<16>()
        && s.len() <= 16
    {
        let end_raw = u8x16::load_array_ref(simd, end_bytes);
        let delta = u8x16::splat(simd, (16 - s.len()) as u8);
        let step = u8x16::splat(simd, plan.width);
        let mut cur_lo = regs.shuf_lo + delta;
        let mut cur_hi = regs.shuf_hi + delta;
        for dst_group in &mut dst[done..] {
            let (lo, hi) = decode_u32_lanes(
                end_raw,
                end_raw,
                cur_lo,
                regs.shift_lo,
                cur_hi,
                regs.shift_hi,
                regs.mask,
            );
            sink.emit_u32x4_pair(simd, dst_group, lo, hi);
            cur_lo += step;
            cur_hi += step;
        }
        done = dst.len();
    }

    (done, sink)
}

/// Drives groups of width `15..=25` (`mid_byte > 0`) with two 16-byte loads per group
/// plus an end-aligned SIMD tail for the final group when `src.len() >= 16`.
#[inline(always)]
fn drive_plan_u32_two_loads<S: Simd, K: PackedU32Sink<S>>(
    simd: S,
    src: &[u8],
    dst: &mut [K::Group],
    plan: &UnpackPlanU32,
    mut sink: K,
) -> (usize, K) {
    let width = usize::from(plan.width);
    let mid_byte = usize::from(plan.mid_byte);
    assert!((15..=25).contains(&width));
    assert!((1..=12).contains(&mid_byte));
    let window = mid_byte + 16;
    assert!(width <= window);
    let regs = PlanU32Regs::load(simd, plan);

    let mut s = src;
    let mut done = 0_usize;
    for dst_group in &mut *dst {
        if s.len() < window {
            break;
        }
        let raw_lo = u8x16::from_slice(simd, &s[..16]);
        let raw_hi = u8x16::from_slice(simd, &s[mid_byte..window]);
        let (lo, hi) = regs.decode(raw_lo, raw_hi);
        sink.emit_u32x4_pair(simd, dst_group, lo, hi);
        s = &s[width..];
        done += 1;
    }

    if done + 1 == dst.len()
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
        sink.emit_u32x4_pair(simd, &mut dst[done], lo, hi);
        done += 1;
    }

    (done, sink)
}

/// Drives groups of width `26..=57` into four `u64x2` pairs per group via
/// [`UnpackPlanU64`], plus an end-aligned SIMD tail for the final group.
#[inline(always)]
fn drive_plan_u64<S: Simd, K: PackedU64Sink<S>>(
    simd: S,
    src: &[u8],
    dst: &mut [K::Group],
    plan: &UnpackPlanU64,
    mut sink: K,
) -> (usize, K) {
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
    for dst_group in &mut *dst {
        if s.len() < window {
            break;
        }
        let p0 = (u8x16::from_slice(simd, &s[b0..b0 + 16])
            .swizzle_dyn(shuf0)
            .bitcast::<u64x2<S>>()
            >> shift0)
            & mask;
        let p1 = (u8x16::from_slice(simd, &s[b1..b1 + 16])
            .swizzle_dyn(shuf1)
            .bitcast::<u64x2<S>>()
            >> shift1)
            & mask;
        let p2 = (u8x16::from_slice(simd, &s[b2..b2 + 16])
            .swizzle_dyn(shuf2)
            .bitcast::<u64x2<S>>()
            >> shift2)
            & mask;
        let p3 = (u8x16::from_slice(simd, &s[b3..b3 + 16])
            .swizzle_dyn(shuf3)
            .bitcast::<u64x2<S>>()
            >> shift3)
            & mask;
        sink.emit_u64x2_quad(simd, dst_group, p0, p1, p2, p3);
        s = &s[width..];
        done += 1;
    }

    if done + 1 == dst.len()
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
        sink.emit_u64x2_quad(simd, &mut dst[done], p0, p1, p2, p3);
        done += 1;
    }

    (done, sink)
}

/// Adapts a [`PackedU32Sink`] into a [`PackedU64Sink`] for wide `26..=31`-bit decoding
/// without taking a `&mut` reference to the sink across a closure boundary.
struct NarrowToU32<T>(T);

impl<S: Simd, T: PackedU32Sink<S>> PackedU64Sink<S> for NarrowToU32<T> {
    type Group = T::Group;
    type State = T::State;

    #[inline(always)]
    fn emit_u64x2_quad(
        &mut self,
        simd: S,
        dst: &mut Self::Group,
        p0: u64x2<S>,
        p1: u64x2<S>,
        p2: u64x2<S>,
        p3: u64x2<S>,
    ) {
        self.0
            .emit_u32x4_pair(simd, dst, p0.narrow(p1), p2.narrow(p3));
    }

    #[inline(always)]
    fn finish_simd(self, simd: S) -> Self::State {
        self.0.finish_simd(simd)
    }
}

// ---------------------------------------------------------------------------------------
// Single-entry SIMD driver entry points (`drive_packed_u32` and `drive_packed_u64`)

#[inline(always)]
fn run_packed_u32_simd<S: Simd, F: PackedU32SinkFactory>(
    simd: S,
    src: &[u8],
    dst: &mut [F::Group],
    bit_width: u8,
    factory: &F,
) -> (usize, F::State) {
    let max_w = F::MAX_BIT_WIDTH;
    if bit_width == 4 && max_w >= 4 {
        let mut sink = factory.create(simd);
        let (dst_quads, _) = dst.as_chunks_mut::<4>();
        let (src_16, _) = src[..dst_quads.len() * 16].as_chunks::<16>();
        let mask = u8x16::splat(simd, 0x0F);
        for (in_chunk, out_quad) in src_16.iter().zip(dst_quads.iter_mut()) {
            let raw = u8x16::load_array_ref(simd, in_chunk);
            let lo_nib = raw & mask;
            let hi_nib = raw >> 4;
            let (out_pairs, _) = out_quad.as_chunks_mut::<2>();
            sink.emit_u8x16(simd, &mut out_pairs[0], lo_nib.zip_low(hi_nib));
            sink.emit_u8x16(simd, &mut out_pairs[1], lo_nib.zip_high(hi_nib));
        }
        return (dst_quads.len() * 4, sink.finish_simd(simd));
    }
    if bit_width == 8 && max_w >= 8 {
        let mut sink = factory.create(simd);
        let (dst_pairs, _) = dst.as_chunks_mut::<2>();
        let (src_16, _) = src[..dst_pairs.len() * 16].as_chunks::<16>();
        for (in_chunk, out_pair) in src_16.iter().zip(dst_pairs.iter_mut()) {
            sink.emit_u8x16(simd, out_pair, u8x16::load_array_ref(simd, in_chunk));
        }
        return (dst_pairs.len() * 2, sink.finish_simd(simd));
    }
    if bit_width == 16 && max_w >= 16 {
        let mut sink = factory.create(simd);
        let (src_16, _) = src[..dst.len() * 16].as_chunks::<16>();
        for (in_chunk, out) in src_16.iter().zip(dst.iter_mut()) {
            sink.emit_u16x8(simd, out, u8x16::load_array_ref(simd, in_chunk).bitcast());
        }
        return (dst.len(), sink.finish_simd(simd));
    }
    if bit_width == 32 && max_w >= 32 {
        let mut sink = factory.create(simd);
        let (src_32, _) = src[..dst.len() * 32].as_chunks::<32>();
        for (in_chunk, out) in src_32.iter().zip(dst.iter_mut()) {
            let lo: u32x4<S> = u8x16::from_slice(simd, &in_chunk[0..16]).bitcast();
            let hi: u32x4<S> = u8x16::from_slice(simd, &in_chunk[16..32]).bitcast();
            sink.emit_u32x4_pair(simd, out, lo, hi);
        }
        return (dst.len(), sink.finish_simd(simd));
    }
    if bit_width <= 14 {
        let sink = factory.create(simd);
        let plan = &PLANS_U32[usize::from(bit_width) - 1];
        let (done, sink) = drive_plan_u32_one_load(simd, src, dst, plan, sink);
        return (done, sink.finish_simd(simd));
    }
    if bit_width <= 25 && max_w >= 15 {
        let sink = factory.create(simd);
        let plan = &PLANS_U32[usize::from(bit_width) - 1];
        let (done, sink) = drive_plan_u32_two_loads(simd, src, dst, plan, sink);
        return (done, sink.finish_simd(simd));
    }
    if bit_width <= 31 && max_w >= 26 {
        let sink = factory.create(simd);
        let plan = &PLANS_U64[usize::from(bit_width) - 26];
        let (done, wrapped) = drive_plan_u64(simd, src, dst, plan, NarrowToU32(sink));
        return (done, wrapped.0.finish_simd(simd));
    }
    (0, factory.create(simd).finish_simd(simd))
}

#[inline(never)]
fn drive_packed_u32_simd<F: PackedU32SinkFactory>(
    level: Level,
    src: &[u8],
    dst: &mut [F::Group],
    bit_width: u8,
    mut factory: F,
) -> (usize, F) {
    let (done, state) = dispatch!(level, simd => {
        run_packed_u32_simd(simd, src, dst, bit_width, &factory)
    });
    factory.apply_simd(state);
    (done, factory)
}

/// Unpacks `dst.len()` 8-value bit-packed `u32` groups (`bit_width` in `0..=32`) from
/// `src` directly into `dst` via `factory`, running hardware SIMD where supported and
/// finishing any remaining tail groups via scalar extraction.
///
/// # Panics
///
/// Panics if `bit_width > 32` or `src.len() < dst.len() * usize::from(bit_width)`.
pub(crate) fn drive_packed_u32<F: PackedU32SinkFactory>(
    src: &[u8],
    dst: &mut [F::Group],
    bit_width: u8,
    mut factory: F,
) -> F::Output {
    assert!(bit_width <= 32, "bit_width {bit_width} exceeds 32");
    let group_count = dst.len();
    let width = usize::from(bit_width);
    assert!(src.len() >= group_count * width);
    if group_count == 0 {
        return factory.finish();
    }
    if bit_width == 0 {
        for out in dst {
            factory.emit_scalar_group(out, [0; 8]);
        }
        return factory.finish();
    }

    let level = Level::new();
    let done_groups = if bit_width <= F::MAX_BIT_WIDTH && has_simd_bitpack(level) {
        let (done, updated) = drive_packed_u32_simd(level, src, dst, bit_width, factory);
        factory = updated;
        done
    } else {
        0
    };

    if done_groups < group_count {
        for (src_group, out) in src[done_groups * width..group_count * width]
            .chunks_exact(width)
            .zip(&mut dst[done_groups..])
        {
            let vals = if bit_width == 32 {
                let (quads, _) = src_group.as_chunks::<4>();
                std::array::from_fn(|i| u32::from_le_bytes(quads[i]))
            } else {
                unpack_group_u32_scalar(src_group, bit_width)
            };
            factory.emit_scalar_group(out, vals);
        }
    }
    factory.finish()
}

/// Adapts a [`PackedU64Sink`] into a [`PackedU32Sink`] so `drive_packed_u64` reuses the
/// `1..=25`-bit horizontal `u32x4` decode loops verbatim.
struct WidenToU64<T>(T);

impl<S: Simd, T: PackedU64Sink<S>> PackedU32Sink<S> for WidenToU64<T> {
    type Group = T::Group;
    type State = T::State;

    #[inline(always)]
    fn emit_u32x4_pair(&mut self, simd: S, dst: &mut Self::Group, lo: u32x4<S>, hi: u32x4<S>) {
        self.0.emit_u32x4_pair(simd, dst, lo, hi);
    }

    #[inline(always)]
    fn finish_simd(self, simd: S) -> Self::State {
        self.0.finish_simd(simd)
    }
}

#[inline(always)]
fn run_packed_u64_simd<S: Simd, F: PackedU64SinkFactory>(
    simd: S,
    src: &[u8],
    dst: &mut [F::Group],
    bit_width: u8,
    factory: &F,
) -> (usize, F::State) {
    let max_w = F::MAX_BIT_WIDTH;
    if bit_width == 8 && max_w >= 8 {
        let mut sink = factory.create(simd);
        let (dst_pairs, _) = dst.as_chunks_mut::<2>();
        let (src_16, _) = src[..dst_pairs.len() * 16].as_chunks::<16>();
        for (in_chunk, out_pair) in src_16.iter().zip(dst_pairs.iter_mut()) {
            let (w0, w1) = u8x16::load_array_ref(simd, in_chunk).widen();
            let (q0, q1) = w0.widen();
            let (q2, q3) = w1.widen();
            sink.emit_u32x4_pair(simd, &mut out_pair[0], q0, q1);
            sink.emit_u32x4_pair(simd, &mut out_pair[1], q2, q3);
        }
        return (dst_pairs.len() * 2, sink.finish_simd(simd));
    }
    if bit_width == 16 && max_w >= 16 {
        let mut sink = factory.create(simd);
        let (src_16, _) = src[..dst.len() * 16].as_chunks::<16>();
        for (in_chunk, out) in src_16.iter().zip(dst.iter_mut()) {
            let raw: u16x8<S> = u8x16::load_array_ref(simd, in_chunk).bitcast();
            let (lo, hi) = raw.widen();
            sink.emit_u32x4_pair(simd, out, lo, hi);
        }
        return (dst.len(), sink.finish_simd(simd));
    }
    if bit_width == 32 && max_w >= 32 {
        let mut sink = factory.create(simd);
        let (src_32, _) = src[..dst.len() * 32].as_chunks::<32>();
        for (in_chunk, out) in src_32.iter().zip(dst.iter_mut()) {
            let lo: u32x4<S> = u8x16::from_slice(simd, &in_chunk[0..16]).bitcast();
            let hi: u32x4<S> = u8x16::from_slice(simd, &in_chunk[16..32]).bitcast();
            sink.emit_u32x4_pair(simd, out, lo, hi);
        }
        return (dst.len(), sink.finish_simd(simd));
    }
    if bit_width == 64 && max_w >= 64 {
        let mut sink = factory.create(simd);
        let (src_64, _) = src[..dst.len() * 64].as_chunks::<64>();
        for (in_chunk, out) in src_64.iter().zip(dst.iter_mut()) {
            let p0: u64x2<S> = u8x16::from_slice(simd, &in_chunk[0..16]).bitcast();
            let p1: u64x2<S> = u8x16::from_slice(simd, &in_chunk[16..32]).bitcast();
            let p2: u64x2<S> = u8x16::from_slice(simd, &in_chunk[32..48]).bitcast();
            let p3: u64x2<S> = u8x16::from_slice(simd, &in_chunk[48..64]).bitcast();
            sink.emit_u64x2_quad(simd, out, p0, p1, p2, p3);
        }
        return (dst.len(), sink.finish_simd(simd));
    }
    if bit_width <= 14 {
        let sink = factory.create(simd);
        let plan = &PLANS_U32[usize::from(bit_width) - 1];
        let (done, wrapped) = drive_plan_u32_one_load(simd, src, dst, plan, WidenToU64(sink));
        return (done, wrapped.0.finish_simd(simd));
    }
    if bit_width <= 25 && max_w >= 15 {
        let sink = factory.create(simd);
        let plan = &PLANS_U32[usize::from(bit_width) - 1];
        let (done, wrapped) = drive_plan_u32_two_loads(simd, src, dst, plan, WidenToU64(sink));
        return (done, wrapped.0.finish_simd(simd));
    }
    if bit_width <= 57 && max_w >= 26 {
        let sink = factory.create(simd);
        let plan = &PLANS_U64[usize::from(bit_width) - 26];
        let (done, sink) = drive_plan_u64(simd, src, dst, plan, sink);
        return (done, sink.finish_simd(simd));
    }
    (0, factory.create(simd).finish_simd(simd))
}

#[inline(never)]
fn drive_packed_u64_simd<F: PackedU64SinkFactory>(
    level: Level,
    src: &[u8],
    dst: &mut [F::Group],
    bit_width: u8,
    mut factory: F,
) -> (usize, F) {
    let (done, state) = dispatch!(level, simd => {
        run_packed_u64_simd(simd, src, dst, bit_width, &factory)
    });
    factory.apply_simd(state);
    (done, factory)
}

/// Unpacks `dst.len()` 8-value bit-packed `u64` groups (`bit_width` in `0..=64`) from
/// `src` directly into `dst` via `factory`, running hardware SIMD where supported and
/// finishing any remaining tail groups (including widths `58..=63`) via scalar extraction.
///
/// # Panics
///
/// Panics if `bit_width > 64` or `src.len() < dst.len() * usize::from(bit_width)`.
pub(crate) fn drive_packed_u64<F: PackedU64SinkFactory>(
    src: &[u8],
    dst: &mut [F::Group],
    bit_width: u8,
    mut factory: F,
) -> F::Output {
    assert!(bit_width <= 64, "bit_width {bit_width} exceeds 64");
    let group_count = dst.len();
    let width = usize::from(bit_width);
    assert!(src.len() >= group_count * width);
    if group_count == 0 {
        return factory.finish();
    }
    if bit_width == 0 {
        for out in dst {
            factory.emit_scalar_group(out, [0; 8]);
        }
        return factory.finish();
    }

    let level = Level::new();
    let done_groups = if bit_width <= F::MAX_BIT_WIDTH && has_simd_bitpack(level) {
        let (done, updated) = drive_packed_u64_simd(level, src, dst, bit_width, factory);
        factory = updated;
        done
    } else {
        0
    };

    if done_groups < group_count {
        for (src_group, out) in src[done_groups * width..group_count * width]
            .chunks_exact(width)
            .zip(&mut dst[done_groups..])
        {
            let vals = if bit_width == 64 {
                let (words, _) = src_group.as_chunks::<8>();
                std::array::from_fn(|i| u64::from_le_bytes(words[i]))
            } else {
                unpack_group_u64_scalar(src_group, bit_width)
            };
            factory.emit_scalar_group(out, vals);
        }
    }
    factory.finish()
}

// ---------------------------------------------------------------------------------------
// Slice unpacker: `u8` (widths `0..=8`, single `#[inline(never)]` per `CHECKED`)

#[inline(always)]
fn unpack_u8_w1_core<S: Simd, const CHECKED: bool>(
    simd: S,
    src: &[u8],
    dst: &mut [u8],
    max_v: &mut u8x16<S>,
) -> usize {
    let (dst_128, _) = dst.as_chunks_mut::<128>();
    let (src_16, _) = src[..dst_128.len() * 16].as_chunks::<16>();
    let bit_masks = u8x16::load_array_ref(
        simd,
        &[1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128],
    );
    let one = u8x16::splat(simd, 1);
    for (in_chunk, out_chunk) in src_16.iter().zip(dst_128.iter_mut()) {
        let raw = u8x16::load_array_ref(simd, in_chunk);
        let (out_blocks, _) = out_chunk.as_chunks_mut::<16>();
        for (dup, out_block) in DUP_1BIT_SHUFFLES.iter().zip(out_blocks.iter_mut()) {
            let idx = u8x16::load_array_ref(simd, dup);
            let vals = (raw.swizzle_dyn(idx) & bit_masks).min(one);
            if CHECKED {
                *max_v = max_v.max(vals);
            }
            vals.store_slice(out_block);
        }
    }
    dst_128.len() * 16
}

#[inline(always)]
fn unpack_u8_w2_core<S: Simd, const CHECKED: bool>(
    simd: S,
    src: &[u8],
    dst: &mut [u8],
    max_v: &mut u8x16<S>,
) -> usize {
    let (dst_64, _) = dst.as_chunks_mut::<64>();
    let (src_16, _) = src[..dst_64.len() * 16].as_chunks::<16>();
    let mask = u8x16::splat(simd, 0x03);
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
            *max_v = max_v.max(o0).max(o1).max(o2).max(o3);
        }
        o0.store_slice(&mut out_chunk[0..16]);
        o1.store_slice(&mut out_chunk[16..32]);
        o2.store_slice(&mut out_chunk[32..48]);
        o3.store_slice(&mut out_chunk[48..64]);
    }
    dst_64.len() * 8
}

#[inline(always)]
fn unpack_u8_table_core<S: Simd, const CHECKED: bool>(
    simd: S,
    src: &[u8],
    dst: &mut [u8],
    bit_width: u8,
    max_v: &mut u8x16<S>,
) -> usize {
    let plan = &PLANS_U32[usize::from(bit_width) - 1];
    let width = usize::from(plan.width);
    let window = width + 16;
    let regs = PlanU32Regs::load(simd, plan);
    let (dst_pairs, _) = dst.as_chunks_mut::<16>();
    let mut s = src;
    let mut done_pairs = 0_usize;
    for dst_pair in dst_pairs {
        if s.len() < window {
            break;
        }
        let raw0 = u8x16::from_slice(simd, &s[..16]);
        let raw1 = u8x16::from_slice(simd, &s[width..window]);
        let (lo0, hi0) = regs.decode(raw0, raw0);
        let (lo1, hi1) = regs.decode(raw1, raw1);
        let out = lo0.narrow(hi0).narrow(lo1.narrow(hi1));
        if CHECKED {
            *max_v = max_v.max(out);
        }
        out.store_slice(dst_pair);
        s = &s[width * 2..];
        done_pairs += 1;
    }
    done_pairs * 2
}

#[inline(never)]
fn unpack_u8_simd<const CHECKED: bool>(
    level: Level,
    src: &[u8],
    dst: &mut [u8],
    bit_width: u8,
) -> (usize, u32) {
    #[inline(always)]
    fn run<S: Simd, const CHECKED: bool>(
        simd: S,
        src: &[u8],
        dst: &mut [u8],
        bit_width: u8,
    ) -> (usize, u32) {
        let mut max_v = u8x16::splat(simd, 0);
        let done_groups = match bit_width {
            1 => unpack_u8_w1_core::<_, CHECKED>(simd, src, dst, &mut max_v),
            2 => unpack_u8_w2_core::<_, CHECKED>(simd, src, dst, &mut max_v),
            4 => {
                let (dst_32, _) = dst.as_chunks_mut::<32>();
                let (src_16, _) = src[..dst_32.len() * 16].as_chunks::<16>();
                let mask = u8x16::splat(simd, 0x0F);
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
                dst_32.len() * 4
            }
            8 => {
                let (src_16, src_tail) = src[..dst.len()].as_chunks::<16>();
                let (dst_16, dst_tail) = dst.as_chunks_mut::<16>();
                for (in_chunk, out_chunk) in src_16.iter().zip(dst_16.iter_mut()) {
                    let v = u8x16::load_array_ref(simd, in_chunk);
                    if CHECKED {
                        max_v = max_v.max(v);
                    }
                    v.store_slice(out_chunk);
                }
                let mut tail_max = if CHECKED { max_v.reduce_max() } else { 0 };
                for (&b, out) in src_tail.iter().zip(dst_tail.iter_mut()) {
                    *out = b;
                    if CHECKED {
                        tail_max = tail_max.max(b);
                    }
                }
                return (dst.len() / 8, u32::from(tail_max));
            }
            3 | 5 | 6 | 7 => {
                unpack_u8_table_core::<_, CHECKED>(simd, src, dst, bit_width, &mut max_v)
            }
            _ => 0,
        };
        let observed_max = if CHECKED {
            u32::from(max_v.reduce_max())
        } else {
            0
        };
        (done_groups, observed_max)
    }

    dispatch!(level, simd => run::<_, CHECKED>(simd, src, dst, bit_width))
}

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
    if bit_width == 8 && !CHECKED {
        dst.copy_from_slice(&src[..dst.len()]);
        return 0;
    }

    let level = Level::new();
    let (done_groups, mut observed_max) = if has_simd_bitpack(level) {
        unpack_u8_simd::<CHECKED>(level, src, dst, bit_width)
    } else if bit_width == 8 {
        let mut max_val = 0_u8;
        for (&b, out) in src[..dst.len()].iter().zip(dst.iter_mut()) {
            *out = b;
            max_val = max_val.max(b);
        }
        return u32::from(max_val);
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

// ---------------------------------------------------------------------------------------
// Slice unpacker: LE-byte `u16` (`bit_width` in `0..=16`, built on `drive_packed_u32`)

struct LeBytesU16Factory<const CHECKED: bool> {
    observed_max: u32,
}

struct LeBytesU16Sink<S: Simd, const CHECKED: bool> {
    max_v: u16x8<S>,
}

impl<S: Simd, const CHECKED: bool> PackedU32Sink<S> for LeBytesU16Sink<S, CHECKED> {
    type Group = [u8; 16];
    type State = u32;

    #[inline(always)]
    fn emit_u16x8(&mut self, _simd: S, dst: &mut [u8; 16], v: u16x8<S>) {
        if CHECKED {
            self.max_v = self.max_v.max(v);
        }
        v.bitcast::<u8x16<S>>().store_slice(dst);
    }

    #[inline(always)]
    fn emit_u32x4_pair(&mut self, simd: S, dst: &mut [u8; 16], lo: u32x4<S>, hi: u32x4<S>) {
        self.emit_u16x8(simd, dst, lo.narrow(hi));
    }

    #[inline(always)]
    fn finish_simd(self, _simd: S) -> u32 {
        if CHECKED {
            u32::from(self.max_v.reduce_max())
        } else {
            0
        }
    }
}

impl<const CHECKED: bool> PackedU32SinkFactory for LeBytesU16Factory<CHECKED> {
    const MAX_BIT_WIDTH: u8 = 16;
    type Group = [u8; 16];
    type State = u32;
    type Sink<S: Simd> = LeBytesU16Sink<S, CHECKED>;
    type Output = u32;

    #[inline(always)]
    fn create<S: Simd>(&self, simd: S) -> Self::Sink<S> {
        LeBytesU16Sink {
            max_v: u16x8::splat(simd, 0),
        }
    }

    #[inline(always)]
    fn apply_simd(&mut self, state: u32) {
        if CHECKED {
            self.observed_max = self.observed_max.max(state);
        }
    }

    #[inline(always)]
    fn emit_scalar_group(&mut self, dst: &mut [u8; 16], values: [u32; 8]) {
        let (lanes, _) = dst.as_chunks_mut::<2>();
        for (slot, v) in lanes.iter_mut().zip(values) {
            *slot = (v as u16).to_le_bytes();
            if CHECKED {
                self.observed_max = self.observed_max.max(v);
            }
        }
    }

    #[inline(always)]
    fn finish(self) -> u32 {
        self.observed_max
    }
}

fn dispatch_le_bytes_u16<const CHECKED: bool>(src: &[u8], dst: &mut [u8], bit_width: u8) -> u32 {
    assert!(dst.len().is_multiple_of(16));
    assert!(bit_width <= 16, "bit_width {bit_width} exceeds 16");
    let total_groups = dst.len() / 16;
    assert!(src.len() >= total_groups * usize::from(bit_width));
    if total_groups == 0 {
        return 0;
    }
    if bit_width == 0 {
        dst.fill(0);
        return 0;
    }
    if bit_width == 16 && !CHECKED {
        dst.copy_from_slice(&src[..dst.len()]);
        return 0;
    }
    let (dst_groups, _) = dst.as_chunks_mut::<16>();
    drive_packed_u32(
        src,
        dst_groups,
        bit_width,
        LeBytesU16Factory::<CHECKED> { observed_max: 0 },
    )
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

// ---------------------------------------------------------------------------------------
// Unified slice unpacker: `u32` and LE-byte `u32` (`bit_width` in `0..=32`)

trait U32GroupSlot: Sized {
    fn fill_zero(groups: &mut [Self]);
    fn copy_w32_unchecked(src: &[u8], groups: &mut [Self]);
    fn store_u32x4_pair<S: Simd>(&mut self, lo: u32x4<S>, hi: u32x4<S>);
    fn store_scalar(&mut self, values: [u32; 8]);
    fn find_first_ge(groups: &[Self], max_exclusive: u32) -> u32;
}

impl U32GroupSlot for [u32; 8] {
    #[inline]
    fn fill_zero(groups: &mut [Self]) {
        groups.as_flattened_mut().fill(0);
    }

    #[inline]
    fn copy_w32_unchecked(src: &[u8], groups: &mut [Self]) {
        let (src_groups, _) = src[..groups.len() * 32].as_chunks::<32>();
        for (src_group, dst_group) in src_groups.iter().zip(groups.iter_mut()) {
            let (quads, _) = src_group.as_chunks::<4>();
            *dst_group = std::array::from_fn(|i| u32::from_le_bytes(quads[i]));
        }
    }

    #[inline(always)]
    fn store_u32x4_pair<S: Simd>(&mut self, lo: u32x4<S>, hi: u32x4<S>) {
        lo.store_slice(&mut self[0..4]);
        hi.store_slice(&mut self[4..8]);
    }

    #[inline(always)]
    fn store_scalar(&mut self, values: [u32; 8]) {
        *self = values;
    }

    #[cold]
    #[inline(never)]
    fn find_first_ge(groups: &[Self], max_exclusive: u32) -> u32 {
        for &v in groups.as_flattened() {
            if v >= max_exclusive {
                return v;
            }
        }
        unreachable!("observed max >= max_exclusive guarantees an offending lane")
    }
}

impl U32GroupSlot for [u8; 32] {
    #[inline]
    fn fill_zero(groups: &mut [Self]) {
        groups.as_flattened_mut().fill(0);
    }

    #[inline]
    fn copy_w32_unchecked(src: &[u8], groups: &mut [Self]) {
        let flat = groups.as_flattened_mut();
        flat.copy_from_slice(&src[..flat.len()]);
    }

    #[inline(always)]
    fn store_u32x4_pair<S: Simd>(&mut self, lo: u32x4<S>, hi: u32x4<S>) {
        lo.bitcast::<u8x16<S>>().store_slice(&mut self[0..16]);
        hi.bitcast::<u8x16<S>>().store_slice(&mut self[16..32]);
    }

    #[inline(always)]
    fn store_scalar(&mut self, values: [u32; 8]) {
        let (lanes, _) = self.as_chunks_mut::<4>();
        for (slot, v) in lanes.iter_mut().zip(values) {
            *slot = v.to_le_bytes();
        }
    }

    #[cold]
    #[inline(never)]
    fn find_first_ge(groups: &[Self], max_exclusive: u32) -> u32 {
        let (quads, _) = groups.as_flattened().as_chunks::<4>();
        for &quad in quads {
            let v = u32::from_le_bytes(quad);
            if v >= max_exclusive {
                return v;
            }
        }
        unreachable!("observed max >= max_exclusive guarantees an offending lane")
    }
}

struct U32StoreFactory<G, const CHECKED: bool> {
    observed_max: u32,
    _marker: std::marker::PhantomData<G>,
}

struct U32StoreSink<S: Simd, G, const CHECKED: bool> {
    max_lo: u32x4<S>,
    max_hi: u32x4<S>,
    _marker: std::marker::PhantomData<G>,
}

impl<S: Simd, G: U32GroupSlot, const CHECKED: bool> PackedU32Sink<S>
    for U32StoreSink<S, G, CHECKED>
{
    type Group = G;
    type State = u32;

    #[inline(always)]
    fn emit_u32x4_pair(&mut self, _simd: S, dst: &mut G, lo: u32x4<S>, hi: u32x4<S>) {
        if CHECKED {
            self.max_lo = self.max_lo.max(lo);
            self.max_hi = self.max_hi.max(hi);
        }
        dst.store_u32x4_pair(lo, hi);
    }

    #[inline(always)]
    fn finish_simd(self, _simd: S) -> u32 {
        if CHECKED {
            self.max_lo.max(self.max_hi).reduce_max()
        } else {
            0
        }
    }
}

impl<G: U32GroupSlot, const CHECKED: bool> PackedU32SinkFactory for U32StoreFactory<G, CHECKED> {
    type Group = G;
    type State = u32;
    type Sink<S: Simd> = U32StoreSink<S, G, CHECKED>;
    type Output = u32;

    #[inline(always)]
    fn create<S: Simd>(&self, simd: S) -> Self::Sink<S> {
        U32StoreSink {
            max_lo: u32x4::splat(simd, 0),
            max_hi: u32x4::splat(simd, 0),
            _marker: std::marker::PhantomData,
        }
    }

    #[inline(always)]
    fn apply_simd(&mut self, state: u32) {
        if CHECKED {
            self.observed_max = self.observed_max.max(state);
        }
    }

    #[inline(always)]
    fn emit_scalar_group(&mut self, dst: &mut G, values: [u32; 8]) {
        dst.store_scalar(values);
        if CHECKED {
            for v in values {
                self.observed_max = self.observed_max.max(v);
            }
        }
    }

    #[inline(always)]
    fn finish(self) -> u32 {
        self.observed_max
    }
}

fn dispatch_u32_slot<G: U32GroupSlot, const CHECKED: bool>(
    src: &[u8],
    dst_groups: &mut [G],
    bit_width: u8,
) -> u32 {
    assert!(bit_width <= 32, "bit_width {bit_width} exceeds 32");
    let total_groups = dst_groups.len();
    assert!(src.len() >= total_groups * usize::from(bit_width));
    if total_groups == 0 {
        return 0;
    }
    if bit_width == 0 {
        G::fill_zero(dst_groups);
        return 0;
    }
    if bit_width == 32 && !CHECKED {
        G::copy_w32_unchecked(src, dst_groups);
        return 0;
    }
    drive_packed_u32(
        src,
        dst_groups,
        bit_width,
        U32StoreFactory::<G, CHECKED> {
            observed_max: 0,
            _marker: std::marker::PhantomData,
        },
    )
}

fn unpack_checked_u32_slot<G: U32GroupSlot>(
    src: &[u8],
    dst_groups: &mut [G],
    bit_width: u8,
    max_exclusive: u32,
) -> Result<(), u32> {
    if bounded_by_bit_width(bit_width, max_exclusive) {
        let _ = dispatch_u32_slot::<G, false>(src, dst_groups, bit_width);
        return Ok(());
    }
    let observed_max = dispatch_u32_slot::<G, true>(src, dst_groups, bit_width);
    if !dst_groups.is_empty() && observed_max >= max_exclusive {
        return Err(G::find_first_ge(dst_groups, max_exclusive));
    }
    Ok(())
}

pub(super) fn unpack_u32_impl(src: &[u8], dst: &mut [u32], bit_width: u8) {
    assert!(dst.len().is_multiple_of(8));
    let (dst_groups, _) = dst.as_chunks_mut::<8>();
    let _ = dispatch_u32_slot::<[u32; 8], false>(src, dst_groups, bit_width);
}

pub(super) fn unpack_checked_u32_impl(
    src: &[u8],
    dst: &mut [u32],
    bit_width: u8,
    max_exclusive: u32,
) -> Result<(), u32> {
    assert!(dst.len().is_multiple_of(8));
    let (dst_groups, _) = dst.as_chunks_mut::<8>();
    unpack_checked_u32_slot(src, dst_groups, bit_width, max_exclusive)
}

pub(super) fn unpack_le_bytes_u32_impl(src: &[u8], dst: &mut [u8], bit_width: u8) {
    assert!(dst.len().is_multiple_of(32));
    let (dst_groups, _) = dst.as_chunks_mut::<32>();
    let _ = dispatch_u32_slot::<[u8; 32], false>(src, dst_groups, bit_width);
}

pub(super) fn unpack_checked_le_bytes_u32_impl(
    src: &[u8],
    dst: &mut [u8],
    bit_width: u8,
    max_exclusive: u32,
) -> Result<(), u32> {
    assert!(dst.len().is_multiple_of(32));
    let (dst_groups, _) = dst.as_chunks_mut::<32>();
    unpack_checked_u32_slot(src, dst_groups, bit_width, max_exclusive)
}

// ---------------------------------------------------------------------------------------
// Slice unpacker: `u64` (`bit_width` in `0..=64`, built on `drive_packed_u64`)

struct U64StoreFactory;

struct U64StoreSink;

impl<S: Simd> PackedU64Sink<S> for U64StoreSink {
    type Group = [u64; 8];
    type State = ();

    #[inline(always)]
    fn emit_u64x2_quad(
        &mut self,
        _simd: S,
        dst: &mut [u64; 8],
        p0: u64x2<S>,
        p1: u64x2<S>,
        p2: u64x2<S>,
        p3: u64x2<S>,
    ) {
        p0.store_slice(&mut dst[0..2]);
        p1.store_slice(&mut dst[2..4]);
        p2.store_slice(&mut dst[4..6]);
        p3.store_slice(&mut dst[6..8]);
    }

    #[inline(always)]
    fn finish_simd(self, _simd: S) {}
}

impl PackedU64SinkFactory for U64StoreFactory {
    const MAX_BIT_WIDTH: u8 = 57;
    type Group = [u64; 8];
    type State = ();
    type Sink<S: Simd> = U64StoreSink;
    type Output = ();

    #[inline(always)]
    fn create<S: Simd>(&self, _simd: S) -> Self::Sink<S> {
        U64StoreSink
    }

    #[inline(always)]
    fn apply_simd(&mut self, (): ()) {}

    #[inline(always)]
    fn emit_scalar_group(&mut self, dst: &mut [u64; 8], values: [u64; 8]) {
        *dst = values;
    }

    #[inline(always)]
    fn finish(self) {}
}

pub(super) fn unpack_u64_impl(src: &[u8], dst: &mut [u64], bit_width: u8) {
    assert!(dst.len().is_multiple_of(8));
    assert!(bit_width <= 64, "bit_width {bit_width} exceeds 64");
    let total_groups = dst.len() / 8;
    assert!(src.len() >= total_groups * usize::from(bit_width));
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
    let (dst_groups, _) = dst.as_chunks_mut::<8>();
    drive_packed_u64(src, dst_groups, bit_width, U64StoreFactory);
}
