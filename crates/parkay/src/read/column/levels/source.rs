//! Shared level-stream primitives: [`ByteRunStream`], [`LevelBlock`], [`LevelSource`],
//! and canonical range/2-bit-plane helpers used by both `levels` and `repeated`.
//!
//! This leaf module imports nothing from sibling `column` modules, keeping the dependency
//! graph strictly acyclic: `levels::source` <- `levels` <- `repeated`.

use crate::encoding::rle::{
    BitPackedMsb, BitPackedRun, BitRleDecoder, ByteRleDecoder, ByteRun, ByteRunSink, RepeatedRun,
    compact_plane,
};
use crate::errors::RleError;
use crate::primitives::bytes_ge_mask_64;

/// Entries in a full level block: one bit each in a `u64` mask.
pub(in super::super) const BLOCK_ENTRY_COUNT_MAX: u32 = 64;

/// Ancestor validity bitmaps kept in inline stack [`BitCursor`](crate::primitives::BitCursor)s
/// during a nested or repeated level decode step; schemas nested deeper than 8 optional
/// ancestors fall back to direct bit writes for the remaining ancestors.
pub(in super::super) const INLINE_ANCESTOR_CURSORS: usize = 8;

/// The low `count` (`0..=64`) bits set: the entries of a block below entry `count`.
#[inline]
pub(in super::super) fn below(count: u32) -> u64 {
    debug_assert!(count <= BLOCK_ENTRY_COUNT_MAX);
    u64::MAX
        .checked_shr(BLOCK_ENTRY_COUNT_MAX - count)
        .unwrap_or(0)
}

/// A stream of nested levels walked as [`ByteRun`]s: hybrid, or deprecated MSB-first.
pub(super) trait ByteRunStream: Copy {
    /// Bits per level.
    fn bit_width(&self) -> u8;

    /// Walks the next `count` levels of `input`, passing each stretch to `sink`.
    fn walk(
        &mut self,
        input: &[u8],
        count: u32,
        sink: &mut impl ByteRunSink,
    ) -> Result<(), RleError>;
}

impl ByteRunStream for ByteRleDecoder {
    fn bit_width(&self) -> u8 {
        Self::bit_width(self)
    }

    #[inline(always)]
    fn walk(
        &mut self,
        input: &[u8],
        count: u32,
        sink: &mut impl ByteRunSink,
    ) -> Result<(), RleError> {
        self.walk_runs(input, count, sink)
    }
}

impl ByteRunStream for BitPackedMsb {
    fn bit_width(&self) -> u8 {
        Self::bit_width(self)
    }

    fn walk(
        &mut self,
        input: &[u8],
        count: u32,
        sink: &mut impl ByteRunSink,
    ) -> Result<(), RleError> {
        self.walk_runs(input, count, sink)
    }
}

/// Checks a level is at most `max_level`.
#[inline]
pub(in super::super) fn check_level(level: u8, max_level: u8) -> Result<(), RleError> {
    if level > max_level {
        return Err(RleError::ValueOutOfRange {
            value: u32::from(level),
            max: u32::from(max_level),
        });
    }
    Ok(())
}

/// Checks every level in `levels` is at most `max_level`, folding the maximum so the
/// loop auto-vectorizes and branches once per chunk.
#[inline]
fn check_levels(levels: &[u8], max_level: u8) -> Result<(), RleError> {
    check_level(levels.iter().copied().fold(0_u8, u8::max), max_level)
}

/// True when every value of `bit_width` bits is at most `max_level`.
pub(in super::super) const fn levels_bounded(bit_width: u8, max_level: u8) -> bool {
    (1_u16 << bit_width) == (max_level as u16) + 1
}

/// Compacts 2-bit unpacked planes `(bit0, bit1)` into a 64-bit mask where bit `i` is set
/// when entry `i`'s 2-bit level is `>= threshold` (`1..=3`; `0` for `threshold > 3`).
///
/// Callers pass `threshold >= 1`; planes' bits at and above `count` are zero.
#[inline(always)]
pub(in super::super) fn bit_planes2_ge_mask(bit0: [u64; 2], bit1: [u64; 2], threshold: u8) -> u64 {
    match threshold {
        1 => compact_plane([bit0[0] | bit1[0], bit0[1] | bit1[1]]),
        2 => compact_plane(bit1),
        3 => compact_plane([bit0[0] & bit1[0], bit0[1] & bit1[1]]),
        _ => 0,
    }
}

/// Checks that every 2-bit level in unpacked planes `(bit0, bit1)` is at most `max_level`.
#[inline(always)]
fn check_bit_planes2(bit0: [u64; 2], bit1: [u64; 2], max_level: u8) -> Result<(), RleError> {
    // Planes' bits at and above `count` are zero.
    let above_max = match max_level {
        0 => [bit0[0] | bit1[0], bit0[1] | bit1[1]],
        1 => bit1,
        2 => [bit0[0] & bit1[0], bit0[1] & bit1[1]],
        _ => return Ok(()),
    };
    if above_max[0] | above_max[1] != 0 {
        let value = if max_level == 2 {
            3
        } else {
            let b0 = compact_plane(bit0);
            let b1 = compact_plane(bit1);
            let mask = if max_level == 0 { b0 | b1 } else { b1 };
            let index = mask.trailing_zeros();
            (((b0 >> index) & 1) | (((b1 >> index) & 1) << 1)) as u8
        };
        return Err(RleError::ValueOutOfRange {
            value: u32::from(value),
            max: u32::from(max_level),
        });
    }
    Ok(())
}

/// Checks that every 2-bit level in compacted planes `(bit0, bit1)` is at most `max_level`.
#[inline]
fn check_bit_planes2_compacted(bit0: u64, bit1: u64, max_level: u8) -> Result<(), RleError> {
    // Planes' bits at and above `count` are zero.
    let above_max = match max_level {
        0 => bit0 | bit1,
        1 => bit1,
        2 => bit0 & bit1,
        _ => return Ok(()),
    };
    if above_max != 0 {
        let value = if max_level == 2 {
            3
        } else {
            let index = above_max.trailing_zeros();
            (((bit0 >> index) & 1) | (((bit1 >> index) & 1) << 1)) as u8
        };
        return Err(RleError::ValueOutOfRange {
            value: u32::from(value),
            max: u32::from(max_level),
        });
    }
    Ok(())
}

/// Checks that every level in `run` is at most `max_level`.
///
/// `bounded`: every value of the stream's bit width is at most `max_level`, so unpacked
/// runs (`BitPlanes2` and `Symbols`) need no range check. `Repeated` runs are always
/// checked because their value is decoded as a full `u8`.
#[inline(always)]
pub(in super::super) fn check_byte_run(
    run: ByteRun<'_>,
    max_level: u8,
    bounded: bool,
) -> Result<(), RleError> {
    match run {
        ByteRun::Repeated { value, .. } => check_level(value, max_level),
        ByteRun::BitPlanes2 { bit0, bit1, .. } => {
            if !bounded {
                check_bit_planes2(bit0, bit1, max_level)?;
            }
            Ok(())
        }
        ByteRun::Symbols(levels) => {
            if !bounded {
                check_levels(levels, max_level)?;
            }
            Ok(())
        }
    }
}

/// How a [`LevelBlock`] holds its levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LevelForm {
    /// Every entry has this level.
    Repeated(u8),
    /// One-bit levels (`0` or `1`): entry `i`'s level is bit `i` of `bits` (bits at and
    /// above `count` are zero).
    Bits1(u64),
    /// Two-bit levels (`0..=3`): entry `i`'s level is bit `i` of `bit0` plus twice bit
    /// `i` of `bit1` (bits at and above `count` are zero).
    BitPlanes2 { bit0: u64, bit1: u64 },
    /// Entry `i`'s level is `bytes[i]`.
    Bytes,
}

/// Up to 64 levels of one stream, in a form that answers [`Self::ge_mask`].
#[derive(Debug, Clone)]
pub(in super::super) struct LevelBlock {
    form: LevelForm,
    /// Entries in the block (`0..=64`).
    count: u32,
    /// The levels in the [`LevelForm::Bytes`] form; bytes at and above `count` are stale.
    /// Kept in every form so a block reused across a walk is not zeroed each time.
    bytes: [u8; 64],
}

impl Default for LevelBlock {
    fn default() -> Self {
        Self {
            form: LevelForm::Repeated(0),
            count: 0,
            bytes: [0; 64],
        }
    }
}

/// Number of thresholds (`1..=8`) cached for [`LevelForm::Bytes`] blocks.
const BYTE_MASK_CACHE_LEN: usize = 8;

/// Stack cache for [`LevelForm::Bytes`] threshold masks within a single 64-entry block.
///
/// Only touched inside the out-of-line [`LevelBlock::ge_mask_bytes_cached`] path so
/// 1-bit, 2-bit, and repeated blocks pay zero cache overhead or register pressure.
#[derive(Debug, Clone, Default)]
pub(in super::super) struct ByteMaskCache {
    valid: u8,
    masks: [u64; BYTE_MASK_CACHE_LEN],
}

impl ByteMaskCache {
    #[inline]
    pub(in super::super) fn reset(&mut self) {
        self.valid = 0;
    }
}

impl LevelBlock {
    /// Entries in the block (`0..=64`).
    pub(in super::super) const fn count(&self) -> u32 {
        self.count
    }

    /// Bit `i` set when entry `i`'s level is `>= threshold`; bits at and above
    /// [`Self::count`] are zero.
    #[inline(always)]
    pub(in super::super) fn ge_mask(&self, threshold: u8) -> u64 {
        self.ge_mask_with_cache(threshold, None)
    }

    /// Bit `i` set when entry `i`'s level is `>= threshold`; bits at and above
    /// [`Self::count`] are zero. Caches results in `cache` only for [`LevelForm::Bytes`].
    #[inline(always)]
    pub(in super::super) fn ge_mask_cached(&self, threshold: u8, cache: &mut ByteMaskCache) -> u64 {
        self.ge_mask_with_cache(threshold, Some(cache))
    }

    #[inline(always)]
    fn ge_mask_with_cache(&self, threshold: u8, cache: Option<&mut ByteMaskCache>) -> u64 {
        if threshold == 0 {
            return below(self.count);
        }
        match self.form {
            LevelForm::Repeated(level) => {
                if level >= threshold {
                    below(self.count)
                } else {
                    0
                }
            }
            LevelForm::Bits1(bits) => {
                if threshold == 1 {
                    bits
                } else {
                    0
                }
            }
            LevelForm::BitPlanes2 { bit0, bit1 } => match threshold {
                1 => bit0 | bit1,
                2 => bit1,
                3 => bit0 & bit1,
                _ => 0,
            },
            LevelForm::Bytes => match cache {
                Some(cache) => self.ge_mask_bytes_cached(threshold, cache),
                None => self.ge_mask_bytes(threshold),
            },
        }
    }

    /// Out-of-line threshold mask for 3..=8-bit unpacked byte blocks.
    #[inline(never)]
    fn ge_mask_bytes(&self, threshold: u8) -> u64 {
        bytes_ge_mask_64(&self.bytes, threshold) & below(self.count)
    }

    /// Out-of-line threshold mask for 3..=8-bit unpacked byte blocks, caching thresholds
    /// `1..=8` so deep schemas compute each NEON comparison at most once per block.
    #[inline(never)]
    fn ge_mask_bytes_cached(&self, threshold: u8, cache: &mut ByteMaskCache) -> u64 {
        let index = usize::from(threshold - 1);
        if index < BYTE_MASK_CACHE_LEN {
            let bit = 1_u8 << index;
            if cache.valid & bit == 0 {
                cache.masks[index] = bytes_ge_mask_64(&self.bytes, threshold) & below(self.count);
                cache.valid |= bit;
            }
            cache.masks[index]
        } else {
            bytes_ge_mask_64(&self.bytes, threshold) & below(self.count)
        }
    }

    /// Empties the block for the next fill.
    #[inline]
    fn clear(&mut self) {
        self.form = LevelForm::Repeated(0);
        self.count = 0;
    }

    /// Replaces the block with `count` (`<= 64`) entries all at `level`.
    #[inline]
    pub(in super::super) fn set_repeated(&mut self, level: u8, count: u32) {
        debug_assert!(count <= BLOCK_ENTRY_COUNT_MAX);
        self.form = LevelForm::Repeated(level);
        self.count = count;
    }

    /// Replaces the block with `count` (`<= 64`) two-bit levels in compacted bit-plane
    /// form (bits at and above `count` must be zero).
    #[inline]
    fn set_bit_planes2(&mut self, bit0: u64, bit1: u64, count: u32) {
        debug_assert!(count <= BLOCK_ENTRY_COUNT_MAX);
        self.form = LevelForm::BitPlanes2 { bit0, bit1 };
        self.count = count;
    }

    /// Moves a compact block into the byte form, so a stretch of other levels can follow
    /// it.
    fn unpack_to_bytes(&mut self) {
        let count = self.count as usize;
        match self.form {
            LevelForm::Bytes => return,
            LevelForm::Repeated(level) => {
                self.bytes[..count].fill(level);
            }
            LevelForm::Bits1(bits) => {
                for (index, level) in self.bytes[..count].iter_mut().enumerate() {
                    *level = ((bits >> index) & 1) as u8;
                }
            }
            LevelForm::BitPlanes2 { bit0, bit1 } => {
                for (index, level) in self.bytes[..count].iter_mut().enumerate() {
                    *level = (((bit0 >> index) & 1) | (((bit1 >> index) & 1) << 1)) as u8;
                }
            }
        }
        self.form = LevelForm::Bytes;
    }

    /// Appends `count` entries of `level`.
    #[inline]
    fn push_repeated(&mut self, level: u8, count: u32) {
        debug_assert!(self.count + count <= BLOCK_ENTRY_COUNT_MAX);
        // A block that is one repeated run (most of a page of long lists, or of null
        // lists) stays a constant and answers `ge_mask` with a compare.
        if self.count == 0 {
            self.form = LevelForm::Repeated(level);
            self.count = count;
            return;
        }
        if self.form == LevelForm::Repeated(level) {
            self.count += count;
            return;
        }
        if level <= 3
            && matches!(
                self.form,
                LevelForm::BitPlanes2 { .. } | LevelForm::Repeated(0..=3)
            )
        {
            let mask = below(count);
            let add0 = if level & 1 != 0 { mask } else { 0 };
            let add1 = if level & 2 != 0 { mask } else { 0 };
            self.push_bit_pair(add0, add1, count);
            return;
        }
        self.unpack_to_bytes();
        let start = self.count as usize;
        self.bytes[start..start + count as usize].fill(level);
        self.count += count;
    }

    /// Appends one level a byte.
    #[inline]
    fn push_symbols(&mut self, levels: &[u8]) {
        debug_assert!(self.count as usize + levels.len() <= BLOCK_ENTRY_COUNT_MAX as usize);
        if levels.len() <= 8
            && matches!(
                self.form,
                LevelForm::BitPlanes2 { .. } | LevelForm::Repeated(0..=3)
            )
            && levels.iter().all(|&l| l <= 3)
        {
            let mut add0 = 0_u64;
            let mut add1 = 0_u64;
            for (i, &l) in levels.iter().enumerate() {
                add0 |= u64::from(l & 1) << i;
                add1 |= u64::from((l >> 1) & 1) << i;
            }
            self.push_bit_pair(add0, add1, levels.len() as u32);
            return;
        }
        self.unpack_to_bytes();
        let start = self.count as usize;
        self.bytes[start..start + levels.len()].copy_from_slice(levels);
        // At most 64 levels.
        self.count += levels.len() as u32;
    }

    /// Appends `count` two-bit levels given as their two bits' masks: entry `i`'s level
    /// is bit `i` of `bit0` plus twice bit `i` of `bit1`.
    #[inline]
    fn push_bit_pair(&mut self, bit0: u64, bit1: u64, count: u32) {
        debug_assert!(self.count + count <= BLOCK_ENTRY_COUNT_MAX);
        if self.count == 0 {
            self.form = LevelForm::BitPlanes2 { bit0, bit1 };
            self.count = count;
            return;
        }
        if let LevelForm::BitPlanes2 {
            bit0: cur0,
            bit1: cur1,
        } = self.form
        {
            let shift = self.count;
            self.form = LevelForm::BitPlanes2 {
                bit0: cur0 | (bit0 << shift),
                bit1: cur1 | (bit1 << shift),
            };
            self.count += count;
            return;
        }
        if let LevelForm::Repeated(level) = self.form
            && level <= 3
        {
            let mask = below(self.count);
            let cur0 = if level & 1 != 0 { mask } else { 0 };
            let cur1 = if level & 2 != 0 { mask } else { 0 };
            let shift = self.count;
            self.form = LevelForm::BitPlanes2 {
                bit0: cur0 | (bit0 << shift),
                bit1: cur1 | (bit1 << shift),
            };
            self.count += count;
            return;
        }
        self.unpack_to_bytes();
        let start = self.count as usize;
        // Bounded: at most 64 entries.
        for (index, level) in self.bytes[start..start + count as usize]
            .iter_mut()
            .enumerate()
        {
            *level = (((bit0 >> index) & 1) | (((bit1 >> index) & 1) << 1)) as u8;
        }
        self.count += count;
    }

    /// Replaces the block with `count` one-bit levels, entry `i`'s being bit `i` of
    /// `bits` (bits at and above `count` are zero).
    #[inline]
    fn set_bits(&mut self, bits: u64, count: u32) {
        debug_assert!(count <= BLOCK_ENTRY_COUNT_MAX);
        self.count = count;
        let masked = bits & below(count);
        if masked == 0 {
            self.form = LevelForm::Repeated(0);
        } else if masked == below(count) {
            self.form = LevelForm::Repeated(1);
        } else {
            self.form = LevelForm::Bits1(masked);
        }
    }
}

/// Fills a [`LevelBlock`] from the [`ByteRun`]s of a decoder's walk, checking every level.
struct BlockSink<'a> {
    block: &'a mut LevelBlock,
    level_max: u8,
    /// Every value of the stream's bit width is at most `level_max`, so unpacked levels
    /// need no range check.
    bounded: bool,
}

impl ByteRunSink for BlockSink<'_> {
    #[inline(always)]
    fn run(&mut self, run: ByteRun<'_>) -> Result<(), RleError> {
        check_byte_run(run, self.level_max, self.bounded)?;
        match run {
            ByteRun::Repeated { value, count } => {
                self.block.push_repeated(value, count);
            }
            ByteRun::BitPlanes2 { bit0, bit1, count } => {
                self.block
                    .push_bit_pair(compact_plane(bit0), compact_plane(bit1), count);
            }
            ByteRun::Symbols(levels) => {
                self.block.push_symbols(levels);
            }
        }
        Ok(())
    }
}

/// A level decoder that hands its next levels a block at a time. `Copy`, so a walk can
/// save one before a block and go back to it when the block is cut short.
pub(in super::super) trait LevelSource: Copy {
    /// Replaces `block` with the next `count` (`<= 64`) levels of `input`, each checked to
    /// be at most `level_max`.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if `input` is malformed or truncated, or
    /// [`RleError::ValueOutOfRange`] for a level above `level_max`.
    fn fill_block(
        &mut self,
        input: &[u8],
        count: u32,
        level_max: u8,
        block: &mut LevelBlock,
    ) -> Result<(), RleError>;

    /// True when the stream is currently inside a non-empty bit-packed run (so
    /// [`Self::peek_repeated_run`] would return `Ok(None)` without reading a header).
    #[inline]
    fn is_in_bit_packed_run(&self) -> bool {
        false
    }

    /// True when the stream is group-aligned (`lane == 0`) inside a non-empty multi-bit
    /// bit-packed run.
    #[inline]
    fn is_in_group_aligned_bit_packed_run(&self) -> bool {
        false
    }

    /// Remaining lanes (`1..=7`) to finish the current 8-symbol bit-packed group, or `0`
    /// when already group-aligned (or not in a bit-packed run).
    #[inline]
    fn bit_packed_align_hint(&self) -> u32 {
        0
    }

    /// If the current (or next non-empty) run is a repeated run, returns a scoped
    /// [`RepeatedRun`] handle (with `value` validated `<= level_max`) without consuming any
    /// entries. Returns `None` for bit-packed runs or non-RLE streams.
    #[inline]
    fn peek_repeated_run(
        &mut self,
        _input: &[u8],
        _level_max: u8,
    ) -> Result<Option<RepeatedRun<'_, u8>>, RleError> {
        Ok(None)
    }
}

/// Fills `block` with the next `count` (`<= 64`) levels from a [`ByteRunStream`],
/// checking each level against `level_max`.
#[inline]
fn fill_byte_run_block(
    stream: &mut impl ByteRunStream,
    input: &[u8],
    count: u32,
    level_max: u8,
    block: &mut LevelBlock,
) -> Result<(), RleError> {
    debug_assert!(count <= BLOCK_ENTRY_COUNT_MAX);
    block.clear();
    let bounded = levels_bounded(stream.bit_width(), level_max);
    stream.walk(
        input,
        count,
        &mut BlockSink {
            block,
            level_max,
            bounded,
        },
    )
}

/// Out-of-line `bit_width >= 3` block fill for [`ByteRleDecoder`], keeping the `bit_width == 2`
/// fast path in [`ByteRleDecoder::fill_block`] small and free of extra code-size pressure.
#[inline(never)]
fn fill_byte_run_block_rle(
    decoder: &mut ByteRleDecoder,
    input: &[u8],
    count: u32,
    level_max: u8,
    block: &mut LevelBlock,
) -> Result<(), RleError> {
    if count == BLOCK_ENTRY_COUNT_MAX
        && decoder.try_decode_full_block_bytes(input, &mut block.bytes, level_max)?
    {
        block.form = LevelForm::Bytes;
        block.count = BLOCK_ENTRY_COUNT_MAX;
        return Ok(());
    }
    fill_byte_run_block(decoder, input, count, level_max, block)
}

impl LevelSource for ByteRleDecoder {
    #[inline]
    fn fill_block(
        &mut self,
        input: &[u8],
        count: u32,
        level_max: u8,
        block: &mut LevelBlock,
    ) -> Result<(), RleError> {
        if self.bit_width() == 2 {
            debug_assert!(count <= BLOCK_ENTRY_COUNT_MAX);
            if count == 0 {
                block.clear();
                return Ok(());
            }
            let (bit0, bit1, written) = match self.decode_word_2bit(input, count) {
                Ok(decoded) => decoded,
                Err(RleError::ValueOutOfRange { value, .. }) => {
                    return Err(RleError::ValueOutOfRange {
                        value,
                        max: u32::from(level_max),
                    });
                }
                Err(err) => return Err(err),
            };
            if !levels_bounded(2, level_max) {
                check_bit_planes2_compacted(bit0, bit1, level_max)?;
            }
            block.set_bit_planes2(bit0, bit1, written);
            Ok(())
        } else {
            fill_byte_run_block_rle(self, input, count, level_max, block)
        }
    }

    #[inline]
    fn is_in_bit_packed_run(&self) -> bool {
        self.bit_packed_run().is_some()
    }

    #[inline]
    fn is_in_group_aligned_bit_packed_run(&self) -> bool {
        matches!(self.bit_packed_run(), Some(BitPackedRun { lane: 0, .. }))
    }

    #[inline]
    fn bit_packed_align_hint(&self) -> u32 {
        let Some(BitPackedRun { lane, remaining }) = self.bit_packed_run() else {
            return 0;
        };
        if lane == 0 {
            return 0;
        }
        let lanes_left = u32::from(8 - lane);
        if remaining >= lanes_left + BLOCK_ENTRY_COUNT_MAX {
            lanes_left
        } else {
            0
        }
    }

    #[inline]
    fn peek_repeated_run(
        &mut self,
        input: &[u8],
        level_max: u8,
    ) -> Result<Option<RepeatedRun<'_, u8>>, RleError> {
        if let Some(run) = Self::peek_repeated_run(self, input)? {
            check_level(run.value(), level_max)?;
            Ok(Some(run))
        } else {
            Ok(None)
        }
    }
}

impl LevelSource for BitPackedMsb {
    #[inline]
    fn fill_block(
        &mut self,
        input: &[u8],
        count: u32,
        level_max: u8,
        block: &mut LevelBlock,
    ) -> Result<(), RleError> {
        fill_byte_run_block(self, input, count, level_max, block)
    }

    #[inline]
    fn is_in_bit_packed_run(&self) -> bool {
        true
    }
}

impl LevelSource for BitRleDecoder {
    #[inline]
    fn fill_block(
        &mut self,
        input: &[u8],
        count: u32,
        level_max: u8,
        block: &mut LevelBlock,
    ) -> Result<(), RleError> {
        debug_assert!(count <= BLOCK_ENTRY_COUNT_MAX);
        // One-bit levels are 0 or 1, which the decoder checks of a repeated run; every
        // one-bit stream has a maximum of at least 1.
        debug_assert!(level_max >= 1);
        block.clear();
        if count == 0 {
            return Ok(());
        }
        let word = self.decode_word(input, count)?;
        block.set_bits(word, count);
        Ok(())
    }

    #[inline]
    fn is_in_bit_packed_run(&self) -> bool {
        Self::is_in_bit_packed_run(self)
    }

    #[inline]
    fn peek_repeated_run(
        &mut self,
        input: &[u8],
        level_max: u8,
    ) -> Result<Option<RepeatedRun<'_, u8>>, RleError> {
        debug_assert!(level_max >= 1);
        Ok(self
            .peek_repeated_run(input)?
            .map(|run| run.map_value(u8::from)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_blocks_answer_ge_mask_in_every_form() {
        // One repeated level: a compare.
        let mut block = LevelBlock::default();
        block.push_repeated(2, 40);
        assert_eq!(block.form, LevelForm::Repeated(2));
        assert_eq!(block.ge_mask(0), below(40));
        assert_eq!(block.ge_mask(2), below(40));
        assert_eq!(block.ge_mask(3), 0);
        // The same level again stays one repeated level; another level `<= 3` moves it
        // to `BitPlanes2`.
        block.push_repeated(2, 4);
        assert_eq!(block.form, LevelForm::Repeated(2));
        block.push_repeated(1, 4);
        assert!(matches!(block.form, LevelForm::BitPlanes2 { .. }));
        assert_eq!(block.ge_mask(2), below(44));
        assert_eq!(block.ge_mask(1), below(48));
        // Symbols and bit pairs after it, up to a full block.
        block.push_symbols(&[0, 3, 1, 2]);
        block.push_bit_pair(0b1010, 0b1100, 12);
        assert_eq!(block.count(), 64);
        let mut expected_ge_2 = below(44);
        expected_ge_2 |= 0b1010 << 48;
        expected_ge_2 |= 0b1100 << 52;
        assert_eq!(block.ge_mask(2), expected_ge_2);
        assert_eq!(block.ge_mask(3), (1 << 49) | (1 << 55));
        // A short block masks the stale bytes past its count.
        block.clear();
        block.push_symbols(&[1, 0, 1]);
        assert_eq!(block.ge_mask(0), 0b111);
        assert_eq!(block.ge_mask(1), 0b101);
        // One-bit levels: all ones and all zeros stay repeated.
        block.set_bits(below(10), 10);
        assert_eq!(block.form, LevelForm::Repeated(1));
        block.set_bits(0, 10);
        assert_eq!(block.form, LevelForm::Repeated(0));
        block.set_bits(0b1001, 5);
        assert_eq!(block.form, LevelForm::Bits1(0b1001));
        assert_eq!(block.ge_mask(1), 0b1001);
        assert_eq!(block.ge_mask(0), below(5));
        // An empty block answers zero.
        block.clear();
        assert_eq!(block.ge_mask(0), 0);
    }

    #[test]
    fn byte_rle_align_hint_requires_full_block_after_alignment() {
        let packed: u32 =
            (1 << 3) | (2 << 6) | (3 << 9) | (4 << 12) | (5 << 15) | (6 << 18) | (7 << 21);
        let packed_bytes = packed.to_le_bytes();
        let mut block = LevelBlock::default();

        // Short bit-packed run (1 group = 8 symbols): < 64 remaining after aligning.
        let short_stream = [
            (1 << 1) | 1,
            packed_bytes[0],
            packed_bytes[1],
            packed_bytes[2],
        ];
        let mut short_decoder = ByteRleDecoder::new(3);
        assert_eq!(short_decoder.bit_packed_align_hint(), 0);
        short_decoder
            .fill_block(&short_stream, 3, 7, &mut block)
            .unwrap();
        assert_eq!(short_decoder.bit_packed_align_hint(), 0);
        short_decoder
            .fill_block(&short_stream, 2, 7, &mut block)
            .unwrap();
        assert_eq!(short_decoder.bit_packed_align_hint(), 0);

        // Long bit-packed run (10 groups = 80 symbols): >= 64 remaining after aligning.
        let mut long_stream = vec![(10 << 1) | 1];
        for _ in 0..10 {
            long_stream.extend_from_slice(&packed_bytes[..3]);
        }
        let mut long_decoder = ByteRleDecoder::new(3);
        assert_eq!(long_decoder.bit_packed_align_hint(), 0);
        long_decoder
            .fill_block(&long_stream, 3, 7, &mut block)
            .unwrap();
        assert_eq!(long_decoder.bit_packed_align_hint(), 5);
        long_decoder
            .fill_block(&long_stream, 2, 7, &mut block)
            .unwrap();
        assert_eq!(long_decoder.bit_packed_align_hint(), 3);
        long_decoder
            .fill_block(&long_stream, 3, 7, &mut block)
            .unwrap();
        assert_eq!(long_decoder.bit_packed_align_hint(), 0);
        assert!(long_decoder.is_in_group_aligned_bit_packed_run());
    }
}
