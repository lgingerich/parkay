//! [`CompactReader`] and [`FieldCursor`]: value-reading methods for the Thrift compact
//! protocol.

use super::errors::{ThriftError, VarintTarget};
use super::types::{ElementType, Field, FieldType, ListHeader};
use crate::primitives::varint::{Uleb128, VarintError, decode_zigzag_i64, read_uleb128};

/// Largest container size or binary length the protocol allows (the maximum `i32`).
const SIZE_MAX: u32 = i32::MAX.cast_unsigned();

/// The largest minimum length `check_fits` is ever given: one map entry whose key and
/// value are both UUIDs.
const ELEMENT_LEN_MIN_MAX: u64 = 32;

// `check_fits` multiplies a size by an element length; the product must fit in a `u64`.
const _: () = assert!(ElementType::Uuid.encoded_len_min() * 2 == ELEMENT_LEN_MIN_MAX);
const _: () = assert!((SIZE_MAX as u64).checked_mul(ELEMENT_LEN_MIN_MAX).is_some());

/// Walks the fields of one struct.
///
/// The caller holds the cursor, so nested structs need no stack inside the reader:
/// decoding a nested struct uses a fresh cursor.
#[derive(Debug, Default)]
pub struct FieldCursor {
    last_id: i16,
}

impl FieldCursor {
    /// A cursor that continues a struct after the field with id `last_id`.
    ///
    /// Field ids are written as deltas from the previous one, so resuming part of the
    /// way through a struct needs the id that came last. [`FieldCursor::default`]
    /// starts a struct from its first field.
    #[must_use]
    pub const fn after(last_id: i16) -> Self {
        Self { last_id }
    }

    /// Reads the next field header, or returns `None` at the struct's stop marker.
    ///
    /// After `None`, the struct is finished and the cursor must not be used again.
    ///
    /// # Errors
    ///
    /// Returns an error if the input ends, the type code is invalid, or the field id
    /// overflows `i16`.
    // Inlined into the decoders, with `read_i32`, `read_i64`, `read_binary`, and
    // `skip_field`: as calls they made extraction a quarter to a third slower
    // (`docs/perf/open.md`).
    #[inline]
    pub fn next(&mut self, reader: &mut CompactReader<'_>) -> Result<Option<Field>, ThriftError> {
        let start = reader.position;
        let byte = reader.read_byte()?;
        // Like the reference implementations, only the low nibble decides the stop code.
        let code = byte & 0x0F;
        if code == 0 {
            return Ok(None);
        }
        let field_type = FieldType::from_code(code, start)?;
        let delta = byte >> 4;
        let id = if delta == 0 {
            reader.read_i16()?
        } else {
            self.last_id
                .checked_add(i16::from(delta))
                .ok_or_else(|| field_id_overflow(start))?
        };
        self.last_id = id;
        Ok(Some(Field { id, field_type }))
    }
}

/// Reads Thrift compact-protocol values from a borrowed buffer.
#[derive(Debug, Clone)]
pub struct CompactReader<'a> {
    pub(super) input: &'a [u8],
    /// Offset of the next unread byte. Invariant: `position <= input.len()`.
    pub(super) position: usize,
}

impl<'a> CompactReader<'a> {
    /// Creates a reader over `input` whose next unread byte is at `position`.
    ///
    /// Every error offset is relative to the start of `input`, wherever reading begins,
    /// so a caller that decodes one structure out of a larger buffer passes the whole
    /// buffer and the structure's position, not a slice.
    ///
    /// # Panics
    ///
    /// Panics if `position > input.len()`.
    #[must_use]
    pub const fn new(input: &'a [u8], position: usize) -> Self {
        assert!(position <= input.len());
        Self { input, position }
    }

    /// Offset of the next unread byte within the input.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.position
    }

    /// The number of bytes not yet read.
    #[must_use]
    pub(crate) const fn remaining_size(&self) -> usize {
        self.input.len() - self.position
    }

    /// Reads an `i8`, stored as one raw byte.
    ///
    /// # Errors
    ///
    /// Returns an error if the input has ended.
    pub fn read_i8(&mut self) -> Result<i8, ThriftError> {
        Ok(self.read_byte()?.cast_signed())
    }

    /// Reads an `i16`, stored as a zigzag varint.
    ///
    /// # Errors
    ///
    /// Returns an error if the input ends or the varint overflows `i16`.
    pub fn read_i16(&mut self) -> Result<i16, ThriftError> {
        Ok(self.read_varint::<u16>(VarintTarget::I16)?.zigzag_decode())
    }

    /// Reads an `i32`, stored as a zigzag varint.
    ///
    /// # Errors
    ///
    /// Returns an error if the input ends or the varint overflows `i32`.
    #[inline]
    pub fn read_i32(&mut self) -> Result<i32, ThriftError> {
        Ok(self.read_varint::<u32>(VarintTarget::I32)?.zigzag_decode())
    }

    /// Reads an `i64`, stored as a zigzag varint.
    ///
    /// # Errors
    ///
    /// Returns an error if the input ends or the varint overflows `i64`.
    #[inline]
    pub fn read_i64(&mut self) -> Result<i64, ThriftError> {
        let start = self.position;
        if let Some(&first) = self.input.get(start)
            && first < 0x80
        {
            self.position = start + 1;
            return Ok(u64::from(first).zigzag_decode());
        }
        match decode_zigzag_i64(self.input, start) {
            Ok((value, len)) => {
                self.position = start + usize::from(len.get());
                Ok(value)
            }
            Err(error) => Err(varint_error(self.input, start, VarintTarget::I64, error)),
        }
    }

    /// Reads a double, stored as 8 little-endian bytes.
    ///
    /// # Errors
    ///
    /// Returns an error if the input has fewer than 8 bytes left.
    #[cfg_attr(
        not(any(test, feature = "internals")),
        expect(
            dead_code,
            reason = "the only doubles in the format are geospatial bounds, which are not decoded yet"
        )
    )]
    pub fn read_double(&mut self) -> Result<f64, ThriftError> {
        Ok(f64::from_le_bytes(*self.take_array::<8>()?))
    }

    /// Reads a binary or string value, borrowing it from the input.
    ///
    /// Strings are not checked for valid UTF-8 here; that is the caller's job.
    ///
    /// # Errors
    ///
    /// Returns an error if the length varint is malformed, exceeds `i32::MAX`, or
    /// claims more bytes than the input holds.
    #[inline]
    pub fn read_binary(&mut self) -> Result<&'a [u8], ThriftError> {
        let start = self.position;
        if let Some(&first) = self.input.get(start)
            && first < 0x80
        {
            let data_start = start + 1;
            let end = data_start + usize::from(first);
            if let Some(bytes) = self.input.get(data_start..end) {
                self.position = end;
                return Ok(bytes);
            }
        }
        self.read_binary_slow()
    }

    /// Cold fallback for [`Self::read_binary`] handling multi-byte lengths (`>= 128` bytes),
    /// EOF, and truncated payloads.
    #[cold]
    #[inline(never)]
    fn read_binary_slow(&mut self) -> Result<&'a [u8], ThriftError> {
        let (_, bytes) = self.advance_binary()?;
        Ok(bytes)
    }

    /// Reads a binary length prefix, checks that its payload fits in the remaining input,
    /// advances past it, and returns `(header_len, payload)`.
    #[inline(always)]
    pub(super) fn advance_binary(&mut self) -> Result<(usize, &'a [u8]), ThriftError> {
        let start = self.position;
        let size = self.read_size(start)?;
        let data_start = self.position;
        let header_len = data_start - start;
        let Some(bytes) = usize::try_from(size)
            .ok()
            .and_then(|len| self.input.get(data_start..)?.get(..len))
        else {
            return Err(size_exceeds_input(
                start,
                size,
                self.input.len() - data_start,
            ));
        };
        self.position = data_start + bytes.len();
        debug_assert!(self.position <= self.input.len());
        Ok((header_len, bytes))
    }

    /// Reads one bool list element: `1` is true, and both `0` and `2` are false.
    ///
    /// The specification says `2` for false; older versions of it said `0`, and some
    /// writers still emit that, so both are accepted.
    ///
    /// # Errors
    ///
    /// Returns an error if the input has ended or the byte is any other value.
    pub fn read_bool_element(&mut self) -> Result<bool, ThriftError> {
        let offset = self.offset();
        match self.read_byte()? {
            1 => Ok(true),
            0 | 2 => Ok(false),
            byte => Err(ThriftError::InvalidBool { offset, byte }),
        }
    }

    /// Reads a list or set header.
    ///
    /// A header byte of `0x00` (size 0, element type 0) is accepted as an empty list
    /// (`element_type() == None`, `size() == 0`). Type 0 is not a valid element type in
    /// the specification, but fastparquet writes empty lists this way and other readers
    /// tolerate it. See arrow-rs <https://github.com/apache/arrow-rs/issues/8826> and
    /// its fix,
    /// <https://github.com/apache/arrow-rs/blob/6fc14b60d76cd18e0c89c26a8643e2c5b370c185/parquet/src/parquet_thrift.rs#L305-L312>.
    /// A non-zero size with type 0 is still an error.
    ///
    /// # Errors
    ///
    /// Returns an error if the input ends, the element type is invalid, or the size
    /// exceeds `i32::MAX` or cannot fit in the remaining input.
    // Benchmarked: kept inline for hot metadata decoders (`encodings_decode`, etc.).
    #[inline(always)]
    pub fn read_list_header(&mut self) -> Result<ListHeader, ThriftError> {
        let start = self.position;
        let byte = self.read_byte()?;
        if byte == 0 {
            return Ok(ListHeader::EMPTY);
        }
        let element_type = ElementType::from_code(byte & 0x0F, start)?;
        let short_size = byte >> 4;
        let size = if short_size == 0x0F {
            self.read_size(start)?
        } else {
            u32::from(short_size)
        };
        self.check_fits(size, element_type.encoded_len_min(), start)?;
        // Every size this reader returns fits in the input that is left.
        debug_assert!(
            u64::from(size) * element_type.encoded_len_min()
                <= u64::try_from(self.input.len() - self.position).unwrap_or(u64::MAX)
        );
        Ok(ListHeader::new(element_type, size))
    }

    /// Checks that `size` values of at least `element_len_min` bytes each fit in the
    /// rest of the input. `header_start` is where the header holding `size` starts.
    pub(super) fn check_fits(
        &self,
        size: u32,
        element_len_min: u64,
        header_start: usize,
    ) -> Result<(), ThriftError> {
        // Within these bounds the product below cannot overflow; see the constants.
        debug_assert!(element_len_min >= 1);
        debug_assert!(element_len_min <= ELEMENT_LEN_MIN_MAX);
        debug_assert!(size <= SIZE_MAX);
        let remaining = self.input.len() - self.position;
        let needed = u64::from(size) * element_len_min;
        if needed > u64::try_from(remaining).unwrap_or(u64::MAX) {
            return Err(size_exceeds_input(header_start, size, remaining));
        }
        Ok(())
    }

    pub(super) fn read_byte(&mut self) -> Result<u8, ThriftError> {
        let byte = *self
            .input
            .get(self.position)
            .ok_or_else(|| eof(self.position, 1))?;
        self.position += 1;
        Ok(byte)
    }

    pub(super) fn take_array<const N: usize>(&mut self) -> Result<&'a [u8; N], ThriftError> {
        let bytes = self
            .input
            .get(self.position..)
            .and_then(|rest| rest.first_chunk::<N>())
            .ok_or_else(|| eof(self.position, N))?;
        self.position += N;
        Ok(bytes)
    }

    /// The current position as a `u32` error offset, saturating at `u32::MAX`.
    ///
    /// Strictly for diagnostics; never use for control flow or length calculations.
    #[must_use]
    #[inline]
    pub(crate) fn offset(&self) -> u32 {
        saturate_u32(self.position)
    }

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

/// Builds an end-of-input error. Cold, to keep it out of hot loops (benchmarked).
#[cold]
pub(super) fn eof(offset: usize, needed: usize) -> ThriftError {
    ThriftError::UnexpectedEof {
        offset: saturate_u32(offset),
        needed: saturate_u32(needed),
    }
}

/// Builds an invalid-type error. Cold, to keep it out of hot loops (benchmarked).
#[cold]
pub(super) fn invalid_type(offset: usize, code: u8) -> ThriftError {
    ThriftError::InvalidType {
        offset: saturate_u32(offset),
        code,
    }
}

/// Builds a field-id-overflow error. Cold, to keep it out of hot loops (benchmarked).
#[cold]
fn field_id_overflow(offset: usize) -> ThriftError {
    ThriftError::FieldIdOverflow {
        offset: saturate_u32(offset),
    }
}

/// Builds a size-exceeds-input error. Cold; see [`eof`].
#[cold]
fn size_exceeds_input(header_start: usize, size: u32, remaining: usize) -> ThriftError {
    ThriftError::SizeExceedsInput {
        offset: saturate_u32(header_start),
        size,
        remaining: saturate_u32(remaining),
    }
}

/// Converts an offset or length to `u32` for an error, saturating at `u32::MAX`.
///
/// Errors store `u32` offsets to stay 16 bytes. Ceiling: an offset is exact only below
/// 4 GiB into the reader's input. A footer can never reach that (its length field is a
/// `u32`), and page headers are small; only a caller handing one reader more than
/// 4 GiB could see a saturated offset. Offsets are diagnostics, never control flow.
pub(super) fn saturate_u32(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}
