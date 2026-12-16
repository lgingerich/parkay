//! The one run-header parser behind every RLE/bit-packed hybrid front end, and the run
//! state of the byte and general front ends.

use crate::errors::RleError;
use crate::primitives::varint::{VarintError, read_uleb128};

/// Proof that a hybrid RLE decoder (or constant level source) is positioned on a
/// repeated run of `value`, allowing the caller to consume up to `remaining()` symbols
/// without risking an out-of-state consumption on a bit-packed run.
#[derive(Debug)]
pub(crate) struct RepeatedRun<'a, T: Copy> {
    value: T,
    remaining: Option<&'a mut u32>,
}

impl<'a, T: Copy> RepeatedRun<'a, T> {
    #[inline(always)]
    pub(super) const fn new(value: T, remaining: &'a mut u32) -> Self {
        Self {
            value,
            remaining: Some(remaining),
        }
    }

    /// A virtual constant run with unbounded remaining length (`u32::MAX`) and a no-op
    /// `consume` (used by `PageLevels::AllValid` / `AllNull`).
    #[inline(always)]
    pub(crate) const fn constant(value: T) -> Self {
        Self {
            value,
            remaining: None,
        }
    }

    #[inline(always)]
    pub(crate) const fn value(&self) -> T {
        self.value
    }

    #[inline(always)]
    pub(crate) const fn remaining(&self) -> u32 {
        match &self.remaining {
            Some(rem) => **rem,
            None => u32::MAX,
        }
    }

    #[inline(always)]
    pub(crate) fn map_value<U: Copy>(self, f: impl FnOnce(T) -> U) -> RepeatedRun<'a, U> {
        RepeatedRun {
            value: f(self.value),
            remaining: self.remaining,
        }
    }

    /// Consumes `count` (`<= self.remaining()`) symbols from this repeated run.
    #[inline(always)]
    pub(crate) fn consume(self, count: u32) {
        if let Some(rem) = self.remaining {
            debug_assert!(count <= *rem);
            *rem -= count;
        }
    }
}

/// A repeated run's value as the hybrid stream stores it: `bit_width.div_ceil(8)`
/// little-endian bytes.
pub(super) trait RunValue: Copy + Default {
    /// Reads the value at `input[start..]` for a stream of `bit_width` bits per value,
    /// returning it and the bytes it takes, or `None` if `input` ends first.
    fn read(input: &[u8], start: usize, bit_width: u8) -> Option<(Self, u32)>;
}

impl RunValue for u8 {
    /// One byte: the 1-bit and `2..=8`-bit front ends use this.
    #[inline]
    fn read(input: &[u8], start: usize, bit_width: u8) -> Option<(Self, u32)> {
        debug_assert!((1..=8).contains(&bit_width));
        input.get(start).map(|&value| (value, 1))
    }
}

impl RunValue for u32 {
    /// Zero to four bytes, for bit widths `0..=32`.
    #[inline]
    fn read(input: &[u8], start: usize, bit_width: u8) -> Option<(Self, u32)> {
        debug_assert!(bit_width <= 32);
        let byte_width = bit_width.div_ceil(8);
        let end = start.checked_add(usize::from(byte_width))?;
        let bytes = input.get(start..end)?;
        let mut padded = [0_u8; 4];
        padded[..bytes.len()].copy_from_slice(bytes);
        Some((Self::from_le_bytes(padded), Self::from(byte_width)))
    }
}

/// One run header, with a repeated run's value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RunHeader<V> {
    /// `count` copies of `value`.
    Repeated { value: V, count: u32 },
    /// `count` values bit-packed in groups of 8 (a multiple of 8).
    BitPacked { count: u32 },
}

/// Reads the run header (and a repeated run's value) at `*pos` of a stream of
/// `bit_width`-bit values, advancing `*pos` past them: the one run-header parser of every
/// front end.
///
/// # Errors
///
/// Returns [`RleError::UnexpectedEof`] if `input` ends first or holds a zero header, and
/// [`RleError::HeaderOverflow`] if a header exceeds 32 bits or its count of values `u32`.
#[inline]
fn read_run_header<V: RunValue>(
    input: &[u8],
    pos: &mut u32,
    bit_width: u8,
) -> Result<RunHeader<V>, RleError> {
    let (header, header_size) = match read_uleb128::<u32>(input, *pos as usize) {
        Ok((header, size)) => (header, u32::from(size)),
        Err(VarintError::UnexpectedEof) => return Err(RleError::UnexpectedEof),
        Err(VarintError::Overflow) => return Err(RleError::HeaderOverflow),
    };
    // A header of zero is a repeated run of no values. No writer puts one inside a
    // stream, but fastparquet pads the end of a page with zero bytes, so arrow-rs and
    // Arrow C++ both read a zero header as the end of the values. It is the end here too:
    // a value asked for past it is missing, where reading on would decode padding.
    if header == 0 {
        return Err(RleError::UnexpectedEof);
    }
    let after_header = pos
        .checked_add(header_size)
        .ok_or(RleError::HeaderOverflow)?;
    if header & 1 == 0 {
        let Some((value, value_size)) = V::read(input, after_header as usize, bit_width) else {
            return Err(RleError::UnexpectedEof);
        };
        *pos = after_header
            .checked_add(value_size)
            .ok_or(RleError::HeaderOverflow)?;
        Ok(RunHeader::Repeated {
            value,
            count: header >> 1,
        })
    } else {
        *pos = after_header;
        let count = (header >> 1)
            .checked_mul(8)
            .ok_or(RleError::HeaderOverflow)?;
        Ok(RunHeader::BitPacked { count })
    }
}

/// Reads run headers at `*pos` until a run with `count > 0` values: bit-packed runs of no
/// groups are passed over.
///
/// Bounded: every header read consumes at least one byte of `input`.
///
/// # Errors
///
/// Returns [`RleError::UnexpectedEof`] if `input` ends, or holds a zero header, before
/// such a run, and [`RleError::HeaderOverflow`] if a header exceeds 32 bits or its count
/// of values `u32`.
#[inline]
pub(super) fn next_non_empty_run<V: RunValue>(
    input: &[u8],
    pos: &mut u32,
    bit_width: u8,
) -> Result<RunHeader<V>, RleError> {
    loop {
        let header = read_run_header::<V>(input, pos, bit_width)?;
        let count = match header {
            RunHeader::Repeated { count, .. } | RunHeader::BitPacked { count } => count,
        };
        if count > 0 {
            return Ok(header);
        }
    }
}

/// Which kind of run a byte or integer RLE decoder is in.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum RunKind {
    /// `run_remaining` copies of `run_value`.
    #[default]
    Repeated,
    /// `run_remaining` values bit-packed in groups of 8 (`bit_width` bytes a group).
    BitPacked,
}

/// Returns `input[pos..pos + size]`, or [`RleError::UnexpectedEof`] if `pos` or
/// `pos + size` overflows `usize` or extends past `input`.
#[inline]
pub(super) fn checked_span(input: &[u8], pos: u32, size: u64) -> Result<&[u8], RleError> {
    let Ok(start) = usize::try_from(pos) else {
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

/// Advances `pos` by `delta` bytes, returning [`RleError::HeaderOverflow`] if `delta`
/// or `pos + delta` overflows `u32`.
#[inline]
pub(super) fn advance_pos(pos: &mut u32, delta: u64) -> Result<(), RleError> {
    *pos = u32::try_from(delta)
        .ok()
        .and_then(|delta| pos.checked_add(delta))
        .ok_or(RleError::HeaderOverflow)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_span_validates_bounds_and_overflow() {
        let data = [10_u8, 20, 30, 40];
        assert_eq!(checked_span(&data, 1, 2), Ok(&[20, 30][..]));
        assert_eq!(checked_span(&data, 4, 0), Ok(&[][..]));
        assert_eq!(checked_span(&data, 3, 2), Err(RleError::UnexpectedEof));
        assert_eq!(checked_span(&data, 5, 0), Err(RleError::UnexpectedEof));
        assert_eq!(
            checked_span(&data, 1, u64::MAX),
            Err(RleError::UnexpectedEof)
        );
    }

    #[test]
    fn advance_pos_checks_u32_overflow() {
        let mut pos = u32::MAX - 2;
        assert_eq!(advance_pos(&mut pos, 2), Ok(()));
        assert_eq!(pos, u32::MAX);
        assert_eq!(advance_pos(&mut pos, 1), Err(RleError::HeaderOverflow));
        assert_eq!(pos, u32::MAX);
        assert_eq!(
            advance_pos(&mut pos, u64::from(u32::MAX) + 1),
            Err(RleError::HeaderOverflow)
        );
    }
}
