//! The `2..=8`-bit front end: runs of byte-sized symbols, such as a nested column's
//! definition levels.

use super::core::{HybridCore, RunKind};
use crate::errors::RleError;
use crate::primitives::{unpack_group_padded, unpack_groups_u8};

/// One stretch of symbols from [`ByteRleDecoder::walk_runs`], exactly as the stream holds
/// them: nothing is checked against a maximum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ByteRun<'a> {
    /// `count` copies of `value`.
    Repeated { value: u8, count: u32 },
    /// `count` (`1..=64`) 2-bit symbols as bit-planes left spread over even bits: bit 0
    /// of symbol `i` is bit `2 * (i % 32)` of `bit0[i / 32]`, its bit 1 the same bit of
    /// `bit1`, and every other bit is zero. Bitwise operations combine the planes in this
    /// form, and [`compact_plane`] packs the one result a caller needs into a mask.
    BitPlanes2 {
        bit0: [u64; 2],
        bit1: [u64; 2],
        count: u32,
    },
    /// `1..=64` symbols unpacked one a byte.
    Symbols(&'a [u8]),
}

/// Where [`ByteRleDecoder::walk_runs`] and
/// [`BitPackedMsb::walk_runs`](super::BitPackedMsb::walk_runs) hand each stretch of
/// symbols, in order; an error stops the walk and is returned.
///
/// A trait rather than a closure so the caller marks its handler `#[inline(always)]`:
/// called from several places in the walk, a closure is left out of line, a call per run.
pub(crate) trait ByteRunSink {
    /// Takes the next stretch of symbols.
    fn run(&mut self, run: ByteRun<'_>) -> Result<(), RleError>;
}

impl<F: FnMut(ByteRun<'_>) -> Result<(), RleError>> ByteRunSink for F {
    #[inline(always)]
    fn run(&mut self, run: ByteRun<'_>) -> Result<(), RleError> {
        self(run)
    }
}

/// Stateful, borrow-free RLE/bit-packed hybrid decoder for `bit_width` in `2..=8`.
///
/// Keeps only positions and the current run (12 bytes, `Copy`), never an unpacked group,
/// so a page's state stays small and rewinding is a plain copy. In a bit-packed run, `pos`
/// is the start of the current 8-value group and the core's `offset` the next lane in it
/// (`0..8`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ByteRleDecoder {
    core: HybridCore<u8>,
}

const _: () = assert!(size_of::<ByteRleDecoder>() == 12);

/// Compacts the 32 even-indexed bits (`0, 2, ..., 62`) of `x` (odd bits must be zero)
/// into a `u32`, preserving order (`bit i` of output = `bit 2 * i` of `x`).
#[inline(always)]
const fn compact_even_bits(mut x: u64) -> u32 {
    x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
    x = (x | (x >> 2)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x >> 4)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x >> 8)) & 0x0000_FFFF_0000_FFFF;
    x = (x | (x >> 16)) & 0x0000_0000_FFFF_FFFF;
    let bytes = x.to_le_bytes();
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Packs a bit-plane of [`ByteRun::BitPlanes2`], spread over even bits, into a mask of
/// up to 64 symbols: bit `i` of the result is symbol `i`'s bit.
#[inline(always)]
#[must_use]
pub(crate) const fn compact_plane(plane: [u64; 2]) -> u64 {
    compact_even_bits(plane[0]) as u64 | ((compact_even_bits(plane[1]) as u64) << 32)
}

/// Splits up to 64 LSB-first 2-bit symbols packed in `lo` then `hi` into their
/// `(bit0, bit1)` planes, left spread over even bits.
#[inline(always)]
const fn split_2bit_words(lo: u64, hi: u64) -> ([u64; 2], [u64; 2]) {
    const EVEN: u64 = 0x5555_5555_5555_5555;
    ([lo & EVEN, hi & EVEN], [(lo >> 1) & EVEN, (hi >> 1) & EVEN])
}

impl ByteRleDecoder {
    /// A decoder at the start of a hybrid stream of `bit_width`-bit symbols.
    #[must_use]
    pub(crate) fn new(bit_width: u8) -> Self {
        debug_assert!((2..=8).contains(&bit_width));
        Self {
            core: HybridCore::new(bit_width),
        }
    }

    /// Bits per symbol (`2..=8`).
    #[must_use]
    pub(crate) const fn bit_width(&self) -> u8 {
        self.core.bit_width
    }

    /// Remaining lanes (`1..=7`) to finish the current 8-symbol bit-packed group, or `0`
    /// when already group-aligned (or not in a bit-packed run).
    #[inline]
    #[must_use]
    pub(crate) const fn bit_packed_align_hint(&self) -> u32 {
        if matches!(self.core.kind, RunKind::BitPacked)
            && self.core.run_remaining > 0
            && self.core.offset > 0
        {
            let lanes_left = (8 - self.core.offset) as u32;
            if lanes_left < self.core.run_remaining {
                lanes_left
            } else {
                self.core.run_remaining
            }
        } else {
            0
        }
    }

    /// If the current (or next non-empty) run is a repeated run, returns
    /// `Some((value, remaining))` without consuming any symbols.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if the run header is malformed or truncated.
    #[inline]
    pub(crate) fn peek_repeated_run(
        &mut self,
        input: &[u8],
    ) -> Result<Option<(u8, u32)>, RleError> {
        if self.core.run_remaining == 0 {
            self.core.next_non_empty_run(input)?;
        }
        Ok(match self.core.kind {
            RunKind::Repeated => Some((self.core.run_value, self.core.run_remaining)),
            RunKind::BitPacked => None,
        })
    }

    /// Consumes `count` (`<= run_remaining`) symbols from the current repeated run.
    #[inline]
    pub(crate) fn consume_repeated(&mut self, count: u32) {
        debug_assert_eq!(self.core.kind, RunKind::Repeated);
        debug_assert!(count <= self.core.run_remaining);
        self.core.run_remaining -= count;
    }

    /// Reads up to the first run with values left and returns its `(value, count)` if it
    /// repeats one symbol, so a caller can tell a page whose first run covers it.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if the run header is malformed or truncated.
    pub(crate) fn first_repeated_run(
        &mut self,
        input: &[u8],
    ) -> Result<Option<(u8, u32)>, RleError> {
        self.peek_repeated_run(input)
    }

    /// The bytes `input[pos..pos + size]` of a bit-packed span of `size` bytes.
    fn packed_span<'a>(&self, input: &'a [u8], size: u64) -> Result<&'a [u8], RleError> {
        let Ok(start) = usize::try_from(self.core.pos) else {
            return Err(RleError::UnexpectedEof);
        };
        let Ok(size) = usize::try_from(size) else {
            return Err(RleError::UnexpectedEof);
        };
        let Some(end) = start.checked_add(size) else {
            return Err(RleError::UnexpectedEof);
        };
        input.get(start..end).ok_or(RleError::UnexpectedEof)
    }

    /// Moves `pos` past `size` bytes of whole groups.
    fn advance_groups(&mut self, size: u64) -> Result<(), RleError> {
        // `size` is the span `packed_span` just returned, so it fits the input.
        self.core.pos = u32::try_from(size)
            .ok()
            .and_then(|size| self.core.pos.checked_add(size))
            .ok_or(RleError::HeaderOverflow)?;
        Ok(())
    }

    /// Emits `full_groups` whole 2-bit groups (`lane == 0`) as bit-planes, 64 symbols at
    /// a time, straight from the packed words without unpacking a byte per symbol.
    #[inline(always)]
    fn walk_full_groups_2bit(
        &mut self,
        input: &[u8],
        full_groups: u32,
        emit: &mut impl ByteRunSink,
    ) -> Result<(), RleError> {
        debug_assert_eq!(self.core.bit_width, 2);
        let packed_size = u64::from(full_groups) * 2;
        let packed = self.packed_span(input, packed_size)?;
        let (blocks, rest) = packed.as_chunks::<16>();
        for block in blocks {
            let (lo, hi) = block.split_at(8);
            let lo = u64::from_le_bytes(lo.try_into().unwrap_or_default());
            let hi = u64::from_le_bytes(hi.try_into().unwrap_or_default());
            let (bit0, bit1) = split_2bit_words(lo, hi);
            emit.run(ByteRun::BitPlanes2 {
                bit0,
                bit1,
                count: 64,
            })?;
        }
        if !rest.is_empty() {
            // `rest` holds `1..=7` whole 2-byte groups (`8..=56` symbols). Short bit-packed
            // runs between repeated ones end here, so one group and one word are loaded
            // without a variable-length copy.
            let (lo, hi) = match rest {
                [b0, b1] => (u64::from(u16::from_le_bytes([*b0, *b1])), 0),
                _ if rest.len() <= 8 => {
                    let mut word = [0_u8; 8];
                    word[..rest.len()].copy_from_slice(rest);
                    (u64::from_le_bytes(word), 0)
                }
                _ => {
                    let (lo, hi_bytes) = rest.split_at(8);
                    let mut hi = [0_u8; 8];
                    hi[..hi_bytes.len()].copy_from_slice(hi_bytes);
                    let lo = u64::from_le_bytes(lo.try_into().unwrap_or_default());
                    (lo, u64::from_le_bytes(hi))
                }
            };
            let (bit0, bit1) = split_2bit_words(lo, hi);
            // The groups past the last whole 16-byte block, 8 symbols each.
            let count = (full_groups % 8) * 8;
            debug_assert_eq!(count as usize, rest.len() * 4);
            emit.run(ByteRun::BitPlanes2 { bit0, bit1, count })?;
        }
        self.advance_groups(packed_size)?;
        self.core.run_remaining -= full_groups * 8;
        Ok(())
    }

    /// Emits `full_groups` whole groups (`lane == 0`) unpacked a byte per symbol, up to 64
    /// symbols at a time.
    #[inline(always)]
    fn walk_full_groups(
        &mut self,
        input: &[u8],
        full_groups: u32,
        emit: &mut impl ByteRunSink,
    ) -> Result<(), RleError> {
        let bit_width = self.core.bit_width;
        if bit_width == 2 {
            return self.walk_full_groups_2bit(input, full_groups, emit);
        }
        let group_size = usize::from(bit_width);
        let packed_size = u64::from(full_groups) * u64::from(bit_width);
        let packed = self.packed_span(input, packed_size)?;
        let mut symbols = [0_u8; 64];
        for block in packed.chunks(8 * group_size) {
            let count = block.len() / group_size * 8;
            unpack_groups_u8(block, &mut symbols[..count], bit_width);
            emit.run(ByteRun::Symbols(&symbols[..count]))?;
        }
        self.advance_groups(packed_size)?;
        self.core.run_remaining -= full_groups * 8;
        Ok(())
    }

    /// Emits up to `take` symbols from the current group, from its lane `offset`: the
    /// rest of a group begun before, or fewer than 8 of a new one, including a final
    /// group the stream cut short. Returns how many it emitted.
    #[inline]
    fn walk_partial_group(
        &mut self,
        input: &[u8],
        take: u32,
        emit: &mut impl ByteRunSink,
    ) -> Result<u32, RleError> {
        let bit_width = self.core.bit_width;
        let group_size = usize::from(bit_width);
        let lanes_left = 8 - self.core.offset;
        // A `take` past a `u8` takes the rest of the group.
        let step = u8::try_from(take).map_or(lanes_left, |take| take.min(lanes_left));
        let end_lane = self.core.offset + step;
        let lane_index = usize::from(self.core.offset);
        let end_lane_index = usize::from(end_lane);
        let needed = (end_lane_index * group_size).div_ceil(8);
        let Some(available) = input.get(self.core.pos as usize..) else {
            return Err(RleError::UnexpectedEof);
        };
        if available.len() < needed {
            return Err(RleError::UnexpectedEof);
        }
        let packed = &available[..available.len().min(group_size)];
        let group = unpack_group_padded::<u8>(packed, bit_width);
        emit.run(ByteRun::Symbols(&group[lane_index..end_lane_index]))?;
        if end_lane == 8 {
            self.core.pos = self
                .core
                .pos
                .checked_add(u32::from(bit_width))
                .ok_or(RleError::HeaderOverflow)?;
            self.core.offset = 0;
        } else {
            self.core.offset = end_lane;
        }
        self.core.run_remaining -= u32::from(step);
        Ok(u32::from(step))
    }

    /// Walks the next `count` symbols of `input` across runs, passing each stretch to
    /// `emit` in order; an error from `emit` stops the walk and is returned.
    ///
    /// Generic over `emit` so a caller's handling of each stretch is inlined into the
    /// walk: the decoder stays one loop, with what the symbols mean kept out of it.
    ///
    /// # Errors
    ///
    /// Returns [`RleError`] if `input` is truncated or overflows a run header, or the
    /// first error `emit` returns.
    #[inline(always)]
    pub(crate) fn walk_runs(
        &mut self,
        input: &[u8],
        count: u32,
        emit: &mut impl ByteRunSink,
    ) -> Result<(), RleError> {
        let mut done = 0_u32;
        // Bounded: every iteration advances `done` by >= 1 up to `count`, and
        // `next_non_empty_run` consumes >= 1 byte per run header.
        while done < count {
            if self.core.run_remaining == 0 {
                debug_assert_eq!(self.core.offset, 0);
                self.core.next_non_empty_run(input)?;
            }
            let take = (count - done).min(self.core.run_remaining);
            match self.core.kind {
                RunKind::Repeated => {
                    emit.run(ByteRun::Repeated {
                        value: self.core.run_value,
                        count: take,
                    })?;
                    self.core.run_remaining -= take;
                    done += take;
                }
                RunKind::BitPacked if self.core.offset == 0 && take >= 8 => {
                    let full_groups = take / 8;
                    self.walk_full_groups(input, full_groups, emit)?;
                    done += full_groups * 8;
                }
                RunKind::BitPacked => {
                    done += self.walk_partial_group(input, take, emit)?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_even_bits_keeps_order() {
        for bit in 0_u32..32 {
            assert_eq!(compact_even_bits(1_u64 << (bit * 2)), 1_u32 << bit);
        }
        assert_eq!(compact_even_bits(0x5555_5555_5555_5555), u32::MAX);
        assert_eq!(compact_even_bits(0), 0);
    }
}
