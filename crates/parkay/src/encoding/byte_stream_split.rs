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

/// 1 KiB word staging block aligned to its own size so it never straddles an OS page
/// boundary (4 KiB or 16 KiB), avoiding store-forwarding stalls between Stage 1
/// byte-interleave stores and Stage 2 32-bit word loads on `W == 16`.
#[repr(align(1024))]
struct WordBlock([[[u8; 4]; WORD_BLOCK_VALUE_COUNT]; WORD_COUNT_MAX]);

const _: () = assert!(size_of::<WordBlock>() == 1024);

/// Decodes the `dst.len()` values from value `start` of `streams`, `W` streams of
/// `streams.len() / W` bytes, into `dst`.
///
/// One byte store a stream, which LLVM turns into interleaving stores on aarch64: `st2`
/// and `st4` for `W` of 2 and 4, and table shuffles with `trn2` for 8. For 16 the same
/// loop stays scalar, so it is decoded in two stages in an out-of-line helper with a
/// 1 KiB-aligned staging block ([`WordBlock`]): its 4-byte words a block at a time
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

/// Decodes constant widths wider than 8 bytes in two stages through a page-aligned
/// [`WordBlock`] on the stack.
///
/// Kept out of line (`#[inline(never)]`) so stack realignment to 1,024 bytes stays isolated
/// to this helper and cannot spill into `W <= 8` decoders, `decode_split_slots`, or
/// `ActivePage::read`.
#[inline(never)]
fn decode_byte_stream_split_words<const W: usize>(lanes: &[&[u8]; W], dst: &mut [[u8; W]]) {
    assert!(W.is_multiple_of(4));
    let word_count = W / 4;
    assert!(word_count <= WORD_COUNT_MAX);
    let mut words = WordBlock([[[0_u8; 4]; WORD_BLOCK_VALUE_COUNT]; WORD_COUNT_MAX]);
    for (block_index, block) in dst.chunks_mut(WORD_BLOCK_VALUE_COUNT).enumerate() {
        let block_start = block_index * WORD_BLOCK_VALUE_COUNT;
        let block_count = block.len();
        for (word_index, block_words) in words.0[..word_count].iter_mut().enumerate() {
            let word_lanes: [&[u8]; 4] = std::array::from_fn(|byte| {
                &lanes[word_index * 4 + byte][block_start..block_start + block_count]
            });
            for (index, word) in block_words[..block_count].iter_mut().enumerate() {
                for byte in 0..4 {
                    word[byte] = word_lanes[byte][index];
                }
            }
        }
        for (index, value) in block.iter_mut().enumerate() {
            for (word_index, block_words) in words.0[..word_count].iter().enumerate() {
                value[word_index * 4..word_index * 4 + 4].copy_from_slice(&block_words[index]);
            }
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
fn decode_width_values(
    streams: &[u8],
    stream_size: usize,
    width: usize,
    start: usize,
    dst: &mut [u8],
) {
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

/// Compile-time 64-lane and 16-lane byte-plane block evaluation kernel for
/// `BYTE_STREAM_SPLIT` pushdown (`UnsignedPlane`, `SignedPlane`, `FloatPlane`).
trait SplitBlockKernel<const W: usize, T: SplitScalar<W>> {
    fn eval_batch<S: Simd, B: PlaneBatch<S>>(
        simd: S,
        lanes: &[&[u8]; W],
        offset: usize,
        op: ScalarCompareOp<T>,
        plan: KeyPlan<W>,
        active: u64,
    ) -> u64;
}

struct UnsignedPlane;

impl<const W: usize, T: SplitScalar<W>> SplitBlockKernel<W, T> for UnsignedPlane {
    #[inline(always)]
    fn eval_batch<S: Simd, B: PlaneBatch<S>>(
        simd: S,
        lanes: &[&[u8]; W],
        offset: usize,
        _op: ScalarCompareOp<T>,
        plan: KeyPlan<W>,
        active: u64,
    ) -> u64 {
        eval_block_planes(simd, plan, active, |plane| {
            B::load(simd, &lanes[plane][offset..offset + B::LANES])
        })
    }
}

struct SignedPlane;

impl<const W: usize, T: SplitScalar<W>> SplitBlockKernel<W, T> for SignedPlane {
    #[inline(always)]
    fn eval_batch<S: Simd, B: PlaneBatch<S>>(
        simd: S,
        lanes: &[&[u8]; W],
        offset: usize,
        _op: ScalarCompareOp<T>,
        plan: KeyPlan<W>,
        active: u64,
    ) -> u64 {
        eval_block_planes(simd, plan, active, |plane| {
            let raw = B::load(simd, &lanes[plane][offset..offset + B::LANES]);
            if plane == W - 1 {
                raw.xor_splat(simd, 0x80)
            } else {
                raw
            }
        })
    }
}

struct FloatPlane;

impl<const W: usize, T: SplitScalar<W>> SplitBlockKernel<W, T> for FloatPlane {
    #[inline(always)]
    fn eval_batch<S: Simd, B: PlaneBatch<S>>(
        simd: S,
        lanes: &[&[u8]; W],
        offset: usize,
        op: ScalarCompareOp<T>,
        plan: KeyPlan<W>,
        active: u64,
    ) -> u64 {
        let msb = B::load(simd, &lanes[W - 1][offset..offset + B::LANES]);
        // Any IEEE-754 `NaN` or `±Inf` has all 7 exponent bits in the MSB byte set.
        // Evaluate finite lanes on MSB-first byte planes and patch only the rare
        // `NaN`/`±Inf` lanes individually.
        let special = msb.float_special_mask(simd) & active;
        let finite_active = active & !special;
        let mut matched = if finite_active != 0 {
            let sign_mask = msb.float_sign_mask(simd);
            eval_block_planes(simd, plan, finite_active, |plane| {
                if plane == W - 1 {
                    msb.xor(sign_mask.or_splat(simd, 0x80))
                } else {
                    B::load(simd, &lanes[plane][offset..offset + B::LANES]).xor(sign_mask)
                }
            })
        } else {
            0
        };
        if special != 0 {
            matched |= eval_special_lanes(lanes, offset, op, special);
        }
        matched
    }
}

fn eval_split<const W: usize, T: SplitScalar<W>, K: SplitBlockKernel<W, T>>(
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
    dispatch!(Level::new(), simd => eval_split_simd::<_, W, T, K>(simd, &lanes, op, plan, sel_bytes, bit_offset, total));
}

#[inline(always)]
fn eval_split_simd<S: Simd, const W: usize, T: SplitScalar<W>, K: SplitBlockKernel<W, T>>(
    simd: S,
    lanes: &[&[u8]; W],
    op: ScalarCompareOp<T>,
    plan: KeyPlan<W>,
    sel_bytes: &mut [u8],
    bit_offset: usize,
    total: usize,
) {
    let mut done = 0_usize;

    // Align to a byte boundary in `sel_bytes` once so full 64- and 16-value blocks
    // load/store aligned selection words directly.
    let rem_align = bit_offset & 7;
    if rem_align != 0 {
        let align = (8 - rem_align).min(total);
        eval_scalar_span(lanes, done, align, op, sel_bytes, bit_offset + done);
        done += align;
    }

    while total - done >= 64 {
        let byte_pos = (bit_offset + done) >> 3;
        let active = load_sel_word(sel_bytes, byte_pos);
        if active != 0 {
            let matched = K::eval_batch::<S, [u8x16<S>; 4]>(simd, lanes, done, op, plan, active);
            let out = (active & matched).to_le_bytes();
            sel_bytes[byte_pos..byte_pos + 8].copy_from_slice(&out);
        }
        done += 64;
    }

    while total - done >= 16 {
        let byte_pos = (bit_offset + done) >> 3;
        let active = u16::from_le_bytes([sel_bytes[byte_pos], sel_bytes[byte_pos + 1]]);
        if active != 0 {
            let matched =
                K::eval_batch::<S, u8x16<S>>(simd, lanes, done, op, plan, u64::from(active)) as u16;
            let out = (active & matched).to_le_bytes();
            sel_bytes[byte_pos..byte_pos + 2].copy_from_slice(&out);
        }
        done += 16;
    }

    if done < total {
        eval_scalar_span(lanes, done, total - done, op, sel_bytes, bit_offset + done);
    }
}

/// Evaluates only the lanes marked in `special` (where `(msb & 0x7F) == 0x7F`, i.e.,
/// `NaN` or `±Inf`) via exact IEEE-754 `op.eval`.
#[inline]
fn eval_special_lanes<const W: usize, T: SplitScalar<W>>(
    lanes: &[&[u8]; W],
    offset: usize,
    op: ScalarCompareOp<T>,
    mut special: u64,
) -> u64 {
    let mut matched = 0_u64;
    while special != 0 {
        let lane = special.trailing_zeros() as usize;
        let raw: [u8; W] = std::array::from_fn(|plane| lanes[plane][offset + lane]);
        if op.eval(T::from_le_bytes(raw)) {
            matched |= 1_u64 << lane;
        }
        special &= special - 1;
    }
    matched
}

/// Evaluates `count` values at `offset` directly against `op`, only reconstructing lanes
/// whose incoming selection bit is `1`. Used for unaligned prefixes and trailing `< 16`
/// tails.
#[inline]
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
fn load_sel_word(sel_bytes: &[u8], byte_pos: usize) -> u64 {
    u64::from_le_bytes([
        sel_bytes[byte_pos],
        sel_bytes[byte_pos + 1],
        sel_bytes[byte_pos + 2],
        sel_bytes[byte_pos + 3],
        sel_bytes[byte_pos + 4],
        sel_bytes[byte_pos + 5],
        sel_bytes[byte_pos + 6],
        sel_bytes[byte_pos + 7],
    ])
}

#[inline(always)]
fn load_4_u8x16<S: Simd>(simd: S, slice: &[u8]) -> [u8x16<S>; 4] {
    [
        u8x16::from_slice(simd, &slice[0..16]),
        u8x16::from_slice(simd, &slice[16..32]),
        u8x16::from_slice(simd, &slice[32..48]),
        u8x16::from_slice(simd, &slice[48..64]),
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
    fn load(simd: S, slice: &[u8]) -> Self;
    fn xor(self, other: Self) -> Self;
    fn xor_splat(self, simd: S, byte: u8) -> Self;
    fn or_splat(self, simd: S, byte: u8) -> Self;
    fn float_special_mask(self, simd: S) -> u64;
    fn float_sign_mask(self, simd: S) -> Self;
    fn cmp_eq(self, simd: S, target: u8) -> u64;
    fn cmp_lt_eq(self, simd: S, target: u8) -> (u64, u64);
    fn cmp_gt_eq(self, simd: S, target: u8) -> (u64, u64);
}

impl<S: Simd> PlaneBatch<S> for [u8x16<S>; 4] {
    const LANES: usize = 64;

    #[inline(always)]
    fn load(simd: S, slice: &[u8]) -> Self {
        load_4_u8x16(simd, slice)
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
    fn float_special_mask(self, simd: S) -> u64 {
        let mask_7f = u8x16::splat(simd, 0x7F);
        pack_4_masks(
            (self[0] & mask_7f).simd_eq(mask_7f),
            (self[1] & mask_7f).simd_eq(mask_7f),
            (self[2] & mask_7f).simd_eq(mask_7f),
            (self[3] & mask_7f).simd_eq(mask_7f),
        )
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

    #[inline(always)]
    fn load(simd: S, slice: &[u8]) -> Self {
        Self::from_slice(simd, slice)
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
    fn float_special_mask(self, simd: S) -> u64 {
        let mask_7f = Self::splat(simd, 0x7F);
        (self & mask_7f).simd_eq(mask_7f).to_bitmask()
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

/// Evaluates `plan` over a 64- or 16-lane batch of order-preserving key bytes, calling
/// `load_plane(plane)` from MSB (`W - 1`) down to LSB (`0`) and returning as soon as no
/// active lane remains tied.
#[inline(always)]
fn eval_block_planes<S: Simd, const W: usize, B: PlaneBatch<S>>(
    simd: S,
    plan: KeyPlan<W>,
    active: u64,
    mut load_plane: impl FnMut(usize) -> B,
) -> u64 {
    match plan {
        KeyPlan::Eq(target) => {
            let mut undecided = active;
            for plane in (0..W).rev() {
                undecided &= load_plane(plane).cmp_eq(simd, target[plane]);
                if undecided == 0 {
                    return 0;
                }
            }
            undecided
        }
        KeyPlan::NotEq(target) => {
            let mut undecided = active;
            for plane in (0..W).rev() {
                undecided &= load_plane(plane).cmp_eq(simd, target[plane]);
                if undecided == 0 {
                    return active;
                }
            }
            active & !undecided
        }
        KeyPlan::Lt(target) | KeyPlan::LtEq(target) => {
            let inclusive = matches!(plan, KeyPlan::LtEq(_));
            let mut matched = 0_u64;
            let mut undecided = active;
            for plane in (0..W).rev() {
                let (lt, eq) = load_plane(plane).cmp_lt_eq(simd, target[plane]);
                matched |= undecided & lt;
                undecided &= eq;
                if undecided == 0 {
                    return matched;
                }
            }
            if inclusive {
                matched | undecided
            } else {
                matched
            }
        }
        KeyPlan::Gt(target) | KeyPlan::GtEq(target) => {
            let inclusive = matches!(plan, KeyPlan::GtEq(_));
            let mut matched = 0_u64;
            let mut undecided = active;
            for plane in (0..W).rev() {
                let (gt, eq) = load_plane(plane).cmp_gt_eq(simd, target[plane]);
                matched |= undecided & gt;
                undecided &= eq;
                if undecided == 0 {
                    return matched;
                }
            }
            if inclusive {
                matched | undecided
            } else {
                matched
            }
        }
        KeyPlan::Between { low, high } | KeyPlan::NotBetween { low, high } => {
            let negate = matches!(plan, KeyPlan::NotBetween { .. });
            let mut alive = active;
            let mut tie_lo = active;
            let mut tie_hi = active;
            for plane in (0..W).rev() {
                let vals = load_plane(plane);
                if tie_lo != 0 {
                    let (lt_lo, eq_lo) = vals.cmp_lt_eq(simd, low[plane]);
                    alive &= !(tie_lo & lt_lo);
                    tie_lo &= eq_lo;
                }
                if tie_hi != 0 {
                    let (gt_hi, eq_hi) = vals.cmp_gt_eq(simd, high[plane]);
                    alive &= !(tie_hi & gt_hi);
                    tie_hi &= eq_hi;
                }
                tie_lo &= alive;
                tie_hi &= alive;
                if (tie_lo | tie_hi) == 0 {
                    break;
                }
            }
            if negate { active & !alive } else { alive }
        }
    }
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
}
