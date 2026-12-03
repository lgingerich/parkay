//! Varint, zigzag-encoded integer, and container-size reading for the Thrift compact
//! protocol, over the shared LEB128 decoder in `primitives::varint`.

use super::errors::{ThriftError, VarintTarget};
use super::reader::{CompactReader, SIZE_MAX, eof, saturate_u32};
use crate::primitives::varint::{Uleb128, VarintError, read_uleb128};

/// Builds a varint-overflow error. Cold, to keep it out of hot loops.
#[cold]
fn varint_overflow(start: usize, target: VarintTarget) -> ThriftError {
    ThriftError::VarintOverflow {
        offset: saturate_u32(start),
        target,
    }
}

/// Builds the error for a varint at `start` of `input` that failed to read. Cold, to keep
/// it out of hot loops.
#[cold]
fn varint_error(
    input: &[u8],
    start: usize,
    target: VarintTarget,
    error: VarintError,
) -> ThriftError {
    match error {
        // Bytes are read in order, so the first one missing is the input's end (or
        // `start` itself, when the varint starts past it).
        VarintError::UnexpectedEof => eof(input.len().max(start), 1),
        VarintError::Overflow => varint_overflow(start, target),
    }
}

/// Builds a size-overflow error. Cold, to keep it out of hot loops.
#[cold]
fn size_overflow(header_start: usize, size: u32) -> ThriftError {
    ThriftError::SizeOverflow {
        offset: saturate_u32(header_start),
        size,
    }
}

impl CompactReader<'_> {
    /// Reads a non-zigzag varint holding a container size or binary length.
    /// `header_start` is the offset of the header carrying this size (used for
    /// `SizeOverflow`).
    #[inline]
    pub(super) fn read_size(&mut self, header_start: usize) -> Result<u32, ThriftError> {
        let size = self.read_varint::<u32>(VarintTarget::U32)?;
        if size > SIZE_MAX {
            return Err(size_overflow(header_start, size));
        }
        Ok(size)
    }

    /// Reads an unsigned LEB128 varint whose value must fit in `T::BITS` bits (see
    /// [`read_uleb128`] for what it accepts).
    pub(super) fn read_varint<T: Uleb128>(
        &mut self,
        target: VarintTarget,
    ) -> Result<T, ThriftError> {
        let start = self.position;
        match read_uleb128::<T>(self.input, start) {
            Ok((value, length)) => {
                self.position = start + usize::from(length);
                Ok(value)
            }
            Err(error) => Err(varint_error(self.input, start, target, error)),
        }
    }
}

/// Decodes a multi-byte zigzag `i64` varint from `input[start..]`, returning
/// `(value, byte_len)` in registers, or `(0, 0)` on EOF or overflow.
///
/// A specialization of [`read_uleb128`] for the multi-byte `i64`s that fill footers
/// (offsets and sizes): it reads eight bytes as one word. Out of line so multi-field
/// decoders stay compact and keep their reader in registers (benchmarked: ~25–35%
/// faster on metadata `open_all`). Callers handle single-byte varints (`byte < 0x80`)
/// inline before calling here.
#[inline(never)]
pub(super) fn decode_i64(input: &[u8], start: usize) -> (i64, u8) {
    let Some(rest) = input.get(start..) else {
        return (0, 0);
    };
    if let Some(&bytes) = rest.first_chunk::<8>() {
        let word = u64::from_le_bytes(bytes);
        debug_assert!(word & 0x80 != 0);
        let mut raw = word & 0x7F;
        for byte_index in 1..8_u8 {
            let bit = u32::from(byte_index) * 8;
            raw |= ((word >> bit) & 0x7F) << (u32::from(byte_index) * 7);
            if word & (0x80_u64 << bit) == 0 {
                return (raw.zigzag_decode(), byte_index + 1);
            }
        }
    }
    decode_i64_tail(rest)
}

/// Cold fallback for [`decode_i64`] when fewer than 8 bytes remain or a varint spans
/// 9 or 10 bytes. Kept out of line so [`decode_i64`] stays leaf/stackless.
#[cold]
#[inline(never)]
fn decode_i64_tail(rest: &[u8]) -> (i64, u8) {
    match read_uleb128::<u64>(rest, 0) {
        Ok((raw, length)) => (raw.zigzag_decode(), length),
        Err(_) => (0, 0),
    }
}

/// Diagnoses why [`decode_i64`] failed at `start`. Kept cold so the hot varint path
/// never builds a 16-byte `Result`.
#[cold]
#[inline(never)]
pub(super) fn varint_i64_error(input: &[u8], start: usize) -> ThriftError {
    if let Err(error) = read_uleb128::<u64>(input, start) {
        return varint_error(input, start, VarintTarget::I64, error);
    }
    debug_assert!(false, "varint_i64_error called on valid varint");
    varint_overflow(start, VarintTarget::I64)
}
