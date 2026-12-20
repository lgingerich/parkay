//! Compile-time shuffle and shift tables for horizontal Parquet LSB-first bit-unpacking.
//!
//! Each Parquet bit-packed group stores 8 little-endian `W`-bit unsigned integers tightly
//! across `W` bytes (`8 * W` bits).
//!
//! - **Widths `1..=25` ([`UnpackPlanU32`]):** every lane starts at a bit offset `s in 0..8`
//!   and spans `s + W <= 32` bits, so 4 lanes fit inside one `u8x16::swizzle_dyn` followed
//!   by `u32x4` variable right-shift and bitmask. For `W <= 14`, all 8 lanes fall inside a
//!   single 16-byte window (`mid_byte == 0`), requiring only one 16-byte load per 8 values.
//! - **Widths `26..=57` ([`UnpackPlanU64`]):** 2 lanes per `u64x2` pair start at relative
//!   bit offset `s in 0..8` and span `s + W <= 64` bits inside a single 16-byte window
//!   (`rb1 + 7 <= 15`), so 4 pairs cover all 8 lanes via `u8x16::swizzle_dyn` + `u64x2`
//!   variable right-shift and bitmask.

/// Horizontal SIMD unpack plan for one 8-value bit-packed group at width `1..=25`.
#[derive(Clone, Copy)]
#[repr(align(16))]
pub(super) struct UnpackPlanU32 {
    /// Byte shuffle indices into `src[base..base + 16]` for lanes `0..4`.
    pub(super) shuf_lo: [u8; 16],
    /// Per-lane right shift counts (`0..8`) for lanes `0..4`.
    pub(super) shift_lo: [u32; 4],
    /// Byte shuffle indices into `src[base + mid_byte..base + mid_byte + 16]` for lanes `4..8`.
    pub(super) shuf_hi: [u8; 16],
    /// Per-lane right shift counts (`0..8`) for lanes `4..8`.
    pub(super) shift_hi: [u32; 4],
    /// Byte offset of the high 16-byte load relative to `base` (`0` for `W <= 14`).
    pub(super) mid_byte: u8,
    /// Bit width (`1..=25`), equal to the packed byte length of one 8-value group.
    pub(super) width: u8,
    /// Low-bit mask `(1 << width) - 1`.
    pub(super) mask: u32,
}

/// Horizontal SIMD unpack plan for one 2-value `u64x2` pair within an 8-value group.
#[derive(Clone, Copy)]
#[repr(align(16))]
pub(super) struct UnpackPairU64 {
    /// Byte shuffle indices into `src[base + base_byte..base + base_byte + 16]`.
    pub(super) shuf: [u8; 16],
    /// Per-lane right shift counts (`0..8`) for the 2 lanes in this pair.
    pub(super) shift: [u64; 2],
    /// Byte offset of this pair's 16-byte load relative to the group start.
    pub(super) base_byte: u8,
}

/// Horizontal SIMD unpack plan for one 8-value bit-packed group at width `26..=57`.
#[derive(Clone, Copy)]
pub(super) struct UnpackPlanU64 {
    /// Four consecutive 2-lane plans covering lanes `0..8`.
    pub(super) pairs: [UnpackPairU64; 4],
    /// Maximum `base_byte` across `pairs` (`pairs[3].base_byte`), giving window size
    /// `max_base_byte + 16`.
    pub(super) max_base_byte: u8,
    /// Bit width (`26..=57`), equal to the packed byte length of one 8-value group.
    pub(super) width: u8,
    /// Low-bit mask `(1 << width) - 1`.
    pub(super) mask: u64,
}

/// Shuffle tables duplicating consecutive pairs of bytes from a 16-byte load (`k = 0..8`
/// selects bytes `2*k` and `2*k + 1` into 8 lanes each) for 1-bit `u8` unpacking.
pub(super) const DUP_1BIT_SHUFFLES: [[u8; 16]; 8] = {
    let mut table = [[0_u8; 16]; 8];
    let mut k = 0_usize;
    while k < 8 {
        let b0 = (k * 2) as u8;
        let b1 = (k * 2 + 1) as u8;
        let mut lane = 0_usize;
        while lane < 8 {
            table[k][lane] = b0;
            table[k][lane + 8] = b1;
            lane += 1;
        }
        k += 1;
    }
    table
};

/// Precomputed [`UnpackPlanU32`] entries for bit widths `1..=25` (index `width - 1`).
pub(super) const PLANS_U32: [UnpackPlanU32; 25] = {
    let mut plans = [build_plan_u32(1); 25];
    let mut w = 1_u8;
    while w <= 25 {
        plans[(w - 1) as usize] = build_plan_u32(w);
        w += 1;
    }
    plans
};

/// Precomputed [`UnpackPlanU64`] entries for bit widths `26..=57` (index `width - 26`).
pub(super) const PLANS_U64: [UnpackPlanU64; 32] = {
    let mut plans = [build_plan_u64(26); 32];
    let mut w = 26_u8;
    while w <= 57 {
        plans[(w - 26) as usize] = build_plan_u64(w);
        w += 1;
    }
    plans
};

const fn build_plan_u32(width: u8) -> UnpackPlanU32 {
    assert!(width >= 1 && width <= 25);
    let w = width as usize;
    let mask = (1_u32 << width) - 1;

    let mut shuf_lo = [0_u8; 16];
    let mut shift_lo = [0_u32; 4];
    let mut lane = 0_usize;
    while lane < 4 {
        let bit = lane * w;
        let byte = bit / 8;
        let shift = bit % 8;
        assert!(shift + w <= 32);
        assert!(byte + 3 < 16);
        let mut j = 0_usize;
        while j < 4 {
            shuf_lo[lane * 4 + j] = (byte + j) as u8;
            j += 1;
        }
        shift_lo[lane] = shift as u32;
        lane += 1;
    }

    // For `w <= 14`, lane 7 starts at byte `(7 * w) / 8 <= 12`, so bytes `12..=15` still
    // sit inside the first 16-byte load (`mid_byte == 0`).
    let (mid_byte, mid_bit) = if w <= 14 {
        (0_usize, 4 * w)
    } else {
        ((4 * w) / 8, (4 * w) % 8)
    };

    let mut shuf_hi = [0_u8; 16];
    let mut shift_hi = [0_u32; 4];
    lane = 0;
    while lane < 4 {
        let rel_bit = mid_bit + lane * w;
        let rel_byte = rel_bit / 8;
        let rel_shift = rel_bit % 8;
        assert!(rel_shift + w <= 32);
        assert!(rel_byte + 3 < 16);
        let mut j = 0_usize;
        while j < 4 {
            shuf_hi[lane * 4 + j] = (rel_byte + j) as u8;
            j += 1;
        }
        shift_hi[lane] = rel_shift as u32;
        lane += 1;
    }

    UnpackPlanU32 {
        shuf_lo,
        shift_lo,
        shuf_hi,
        shift_hi,
        mid_byte: mid_byte as u8,
        width,
        mask,
    }
}

const fn build_plan_u64(width: u8) -> UnpackPlanU64 {
    assert!(width >= 26 && width <= 57);
    let w = width as usize;
    let mask = (1_u64 << width) - 1;

    let mut pairs = [UnpackPairU64 {
        shuf: [0; 16],
        shift: [0; 2],
        base_byte: 0,
    }; 4];

    let mut pair = 0_usize;
    while pair < 4 {
        let pair_bit = (pair * 2) * w;
        let base_byte = pair_bit / 8;
        let bit0 = pair_bit % 8;
        assert!(bit0 + w <= 64);

        let rel_bit1 = bit0 + w;
        let rel_byte1 = rel_bit1 / 8;
        let rel_shift1 = rel_bit1 % 8;
        assert!(rel_shift1 + w <= 64);
        assert!(rel_byte1 + 7 < 16);

        let mut shuf = [0_u8; 16];
        let mut j = 0_usize;
        while j < 8 {
            shuf[j] = j as u8;
            shuf[8 + j] = (rel_byte1 + j) as u8;
            j += 1;
        }

        pairs[pair] = UnpackPairU64 {
            shuf,
            shift: [bit0 as u64, rel_shift1 as u64],
            base_byte: base_byte as u8,
        };
        pair += 1;
    }

    let max_base_byte = pairs[3].base_byte;
    UnpackPlanU64 {
        pairs,
        max_base_byte,
        width,
        mask,
    }
}

// Compile-time verification that every lane of every plan addresses the exact bit span
// `[lane * W .. (lane + 1) * W)` within its 16-byte shuffle window.
const _: () = {
    let mut idx = 0_usize;
    while idx < PLANS_U32.len() {
        let p = PLANS_U32[idx];
        let w = p.width as usize;
        assert!(w == idx + 1);
        assert!(p.mask == (1_u32 << p.width) - 1);
        assert!((w <= 14) == (p.mid_byte == 0));

        let mut lane = 0_usize;
        while lane < 4 {
            let start_bit_lo = (p.shuf_lo[lane * 4] as usize) * 8 + (p.shift_lo[lane] as usize);
            assert!(start_bit_lo == lane * w);
            assert!((p.shift_lo[lane] as usize) + w <= 32);
            assert!(p.shuf_lo[lane * 4 + 3] < 16);

            let start_bit_hi = (p.mid_byte as usize + p.shuf_hi[lane * 4] as usize) * 8
                + (p.shift_hi[lane] as usize);
            assert!(start_bit_hi == (lane + 4) * w);
            assert!((p.shift_hi[lane] as usize) + w <= 32);
            assert!(p.shuf_hi[lane * 4 + 3] < 16);
            lane += 1;
        }
        idx += 1;
    }

    idx = 0;
    while idx < PLANS_U64.len() {
        let p = PLANS_U64[idx];
        let w = p.width as usize;
        assert!(w == idx + 26);
        assert!(p.mask == (1_u64 << p.width) - 1);

        let mut pair = 0_usize;
        while pair < 4 {
            let pp = p.pairs[pair];
            assert!(pp.base_byte <= p.max_base_byte);
            let start0 = (pp.base_byte as usize + pp.shuf[0] as usize) * 8 + pp.shift[0] as usize;
            let start1 = (pp.base_byte as usize + pp.shuf[8] as usize) * 8 + pp.shift[1] as usize;
            assert!(start0 == (pair * 2) * w);
            assert!(start1 == (pair * 2 + 1) * w);
            assert!(pp.shift[0] as usize + w <= 64);
            assert!(pp.shift[1] as usize + w <= 64);
            assert!(pp.shuf[7] < 16);
            assert!(pp.shuf[15] < 16);
            pair += 1;
        }
        idx += 1;
    }
};
