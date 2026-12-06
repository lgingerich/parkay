//! Deprecated V1 `BIT_PACKED` symbols: one MSB-first bit stream with no run headers.

use super::byte::{ByteRun, ByteRunSink};
use crate::errors::RleError;

/// Stateful, borrow-free decoder of a deprecated `BIT_PACKED` stream of `bit_width`-bit
/// symbols (`2..=8`), most significant bit first.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct BitPackedMsb {
    /// Byte holding the next unread bit.
    pos: u32,
    /// Symbols left in the stream.
    remaining: u32,
    /// Bit offset of the next symbol in the byte at `pos`, counted from its most
    /// significant bit (`0..8`).
    bit_offset: u8,
    /// Bits per symbol (`2..=8`).
    bit_width: u8,
}

const _: () = assert!(size_of::<BitPackedMsb>() == 12);

impl BitPackedMsb {
    /// A decoder at the first of the `value_count` symbols in `input`.
    ///
    /// # Errors
    ///
    /// Returns [`RleError::UnexpectedEof`] if `input` holds fewer than
    /// `value_count * bit_width` bits.
    pub(crate) fn new(input: &[u8], value_count: u32, bit_width: u8) -> Result<Self, RleError> {
        debug_assert!((2..=8).contains(&bit_width));
        let needed_size = (u64::from(value_count) * u64::from(bit_width)).div_ceil(8);
        if (input.len() as u64) < needed_size {
            return Err(RleError::UnexpectedEof);
        }
        Ok(Self {
            pos: 0,
            remaining: value_count,
            bit_offset: 0,
            bit_width,
        })
    }

    /// Bits per symbol (`2..=8`).
    #[must_use]
    pub(crate) const fn bit_width(&self) -> u8 {
        self.bit_width
    }

    /// Walks the next `count` symbols of `input`, passing them to `emit` as
    /// [`ByteRun::Symbols`] of up to 64; an error from `emit` stops the walk and is
    /// returned.
    ///
    /// Kept cold and out of line: deprecated V1 encoding, rarely seen in modern files.
    ///
    /// # Errors
    ///
    /// Returns [`RleError::UnexpectedEof`] if `input` is truncated or fewer than `count`
    /// symbols are left, or the first error `emit` returns.
    #[cold]
    #[inline(never)]
    pub(crate) fn walk_runs(
        &mut self,
        input: &[u8],
        count: u32,
        emit: &mut impl ByteRunSink,
    ) -> Result<(), RleError> {
        // The symbols that are there are emitted before a count past them is an error, so
        // a bad symbol among them is the error reported.
        let take = count.min(self.remaining);
        self.walk_symbols(input, take, emit)?;
        if take < count {
            return Err(RleError::UnexpectedEof);
        }
        Ok(())
    }

    /// Emits the next `count` (`<= remaining`) symbols of `input`.
    fn walk_symbols(
        &mut self,
        input: &[u8],
        count: u32,
        emit: &mut impl ByteRunSink,
    ) -> Result<(), RleError> {
        debug_assert!(count <= self.remaining);
        let bit_width = u16::from(self.bit_width);
        let needed_bits = u64::from(self.bit_offset) + u64::from(count) * u64::from(bit_width);
        let Ok(start) = usize::try_from(self.pos) else {
            return Err(RleError::UnexpectedEof);
        };
        let Ok(needed_size) = usize::try_from(needed_bits.div_ceil(8)) else {
            return Err(RleError::UnexpectedEof);
        };
        let Some(end) = start.checked_add(needed_size) else {
            return Err(RleError::UnexpectedEof);
        };
        if end > input.len() {
            return Err(RleError::UnexpectedEof);
        }
        // `bit_width` is `2..=8` (`new`), so a value is the low bits of a byte.
        let value_mask = u8::MAX >> (8 - self.bit_width);
        let mut symbols = [0_u8; 64];
        let mut byte_index = start;
        let mut bit_offset = u16::from(self.bit_offset);
        let mut done = 0_u32;
        while done < count {
            let chunk = (count - done).min(64);
            for slot in &mut symbols[..chunk as usize] {
                let first_byte = input[byte_index];
                let second_byte = input.get(byte_index + 1).copied().unwrap_or(0);
                let word = u16::from_be_bytes([first_byte, second_byte]);
                let shift = 16 - bit_offset - bit_width;
                *slot = ((word >> shift) & 0xFF) as u8 & value_mask;
                bit_offset += bit_width;
                if bit_offset >= 8 {
                    byte_index += 1;
                    bit_offset -= 8;
                }
            }
            emit.run(ByteRun::Symbols(&symbols[..chunk as usize]))?;
            done += chunk;
        }
        self.pos = u32::try_from(byte_index)
            .ok()
            .ok_or(RleError::HeaderOverflow)?;
        debug_assert_eq!(u64::from(bit_offset), needed_bits % 8);
        self.bit_offset = (needed_bits % 8) as u8;
        self.remaining -= count;
        Ok(())
    }
}
