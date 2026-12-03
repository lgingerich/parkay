//! The one run-header parser behind every RLE/bit-packed hybrid front end, and the run
//! state of the byte and general front ends.

use crate::errors::RleError;
use crate::primitives::varint::{VarintError, read_uleb128};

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
pub(super) fn read_run_header<V: RunValue>(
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

/// Which kind of run a [`HybridCore`] is in.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum RunKind {
    /// `run_remaining` copies of `run_value`.
    #[default]
    Repeated,
    /// `run_remaining` values bit-packed in groups of 8 (`bit_width` bytes a group).
    BitPacked,
}

/// Position and run state of an RLE/bit-packed hybrid stream, without the stream: a
/// decoder holds it in a page's state and is handed the stream on every call.
///
/// The byte and general front ends read run headers through
/// [`next_non_empty_run`](Self::next_non_empty_run) and keep `offset` their own way inside
/// a bit-packed run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct HybridCore<V> {
    /// Byte position in the stream: the next run header in a repeated run, and in a
    /// bit-packed run where the front end's `offset` counts from.
    pub(super) pos: u32,
    /// Values left in the current run.
    pub(super) run_remaining: u32,
    /// The value of a repeated run.
    pub(super) run_value: V,
    /// The front end's place inside a bit-packed run, reset to `0` by every header: a lane
    /// of the group for the `2..=8`-bit decoder, and the count of buffered values for the
    /// general one.
    pub(super) offset: u8,
    /// Bits per value.
    pub(super) bit_width: u8,
    /// Kind of the current run.
    pub(super) kind: RunKind,
}

const _: () = assert!(size_of::<HybridCore<u8>>() == 12);
const _: () = assert!(size_of::<HybridCore<u32>>() == 16);

impl<V: RunValue> HybridCore<V> {
    /// A core before the first run header of a stream of `bit_width`-bit values.
    pub(super) fn new(bit_width: u8) -> Self {
        Self {
            bit_width,
            ..Self::default()
        }
    }

    /// Reads run headers until a run with values left: bit-packed runs of no groups are
    /// passed over.
    ///
    /// Bounded: every header read consumes at least one byte of `input`.
    ///
    /// # Errors
    ///
    /// Returns [`RleError::UnexpectedEof`] if `input` ends, or holds a zero header, before
    /// such a run, and [`RleError::HeaderOverflow`] if a header exceeds 32 bits or its
    /// count of values `u32`.
    #[inline]
    pub(super) fn next_non_empty_run(&mut self, input: &[u8]) -> Result<(), RleError> {
        while self.run_remaining == 0 {
            self.next_run(input)?;
        }
        Ok(())
    }

    /// Reads the run header (and a repeated run's value) at `self.pos`.
    #[inline]
    fn next_run(&mut self, input: &[u8]) -> Result<(), RleError> {
        debug_assert_eq!(self.run_remaining, 0);
        match read_run_header::<V>(input, &mut self.pos, self.bit_width)? {
            RunHeader::Repeated { value, count } => {
                self.kind = RunKind::Repeated;
                self.run_value = value;
                self.run_remaining = count;
            }
            RunHeader::BitPacked { count } => {
                self.kind = RunKind::BitPacked;
                self.run_remaining = count;
            }
        }
        self.offset = 0;
        Ok(())
    }
}
