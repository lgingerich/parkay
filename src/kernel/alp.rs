//! Decoding Parquet `ALP` (`ALP = 10`, Adaptive Lossless floating-Point) values sections
//! of `FLOAT` and `DOUBLE` values.
//!
//! An ALP values section consists of a 7-byte header (`compression_mode`,
//! `integer_encoding`, `log_vector_size`, `num_elements`), a `u32` little-endian vector
//! offset table (`num_vectors * 4` bytes, offsets relative to the start of the offset
//! table), and contiguous self-describing vectors of up to `1 << log_vector_size` values
//! each. Every vector stores `AlpInfo` (`exponent`, `factor`, `num_exceptions`),
//! `ForInfo` (`frame_of_reference`, `bit_width`), LSB-first bit-packed unsigned deltas,
//! `u16` exception positions, and raw IEEE-754 exception values (preserving NaN payloads
//! bit-for-bit).
//!
//! [`AlpDecoder`] is a `Copy`, borrow-free cursor holding only byte offsets and the
//! active vector's parsed metadata. Vectors are parsed and validated on demand; skips
//! jump across whole vectors in O(1) via the offset table and seek within a vector in
//! O(1) without unpacking.

#[cfg(test)]
pub(crate) mod test_support;
#[cfg(test)]
mod tests;

use super::bitpack::{unpack_groups_u32, unpack_groups_u64};
use super::errors::AlpError;

/// Byte length of the ALP page-level header.
const ALP_HEADER_SIZE: usize = 7;
/// Only compression mode defined in Parquet 2.14.0 (0 = ALP).
const ALP_COMPRESSION_MODE: u8 = 0;
/// Only integer encoding defined in Parquet 2.14.0 (0 = FOR + bit-packing).
const ALP_INTEGER_ENCODING: u8 = 0;
/// Minimum legal `log_vector_size` (vector size 8).
const ALP_LOG_VECTOR_SIZE_MIN: u8 = 3;
/// Maximum legal `log_vector_size` (vector size 32,768).
const ALP_LOG_VECTOR_SIZE_MAX: u8 = 15;
/// Maximum legal decimal exponent for `FLOAT`.
const ALP_EXPONENT_MAX_F32: u8 = 10;
/// Maximum legal decimal exponent for `DOUBLE`.
const ALP_EXPONENT_MAX_F64: u8 = 18;
/// Byte length of per-vector `AlpInfo` (`exponent`, `factor`, `num_exceptions`).
const ALP_INFO_SIZE: usize = 4;
/// Byte length of a `FLOAT` vector header (`AlpInfo` + `i32` FOR + `bit_width`).
const FLOAT_VECTOR_HEADER_SIZE: usize = ALP_INFO_SIZE + 4 + 1;
/// Byte length of a `DOUBLE` vector header (`AlpInfo` + `i64` FOR + `bit_width`).
const DOUBLE_VECTOR_HEADER_SIZE: usize = ALP_INFO_SIZE + 8 + 1;
/// Values in one bit-packed group: 8, so every full group ends on a byte boundary.
const GROUP_VALUE_COUNT: usize = 8;
/// Values unpacked onto the stack per tile in the staged decode path (512 B for `FLOAT`,
/// 1 KiB for `DOUBLE`, L1-resident).
const TILE_VALUE_COUNT: usize = 128;

const _: () = assert!(TILE_VALUE_COUNT.is_multiple_of(GROUP_VALUE_COUNT));
const _: () = assert!((1_usize << ALP_LOG_VECTOR_SIZE_MIN).is_multiple_of(GROUP_VALUE_COUNT));

/// Correctly-rounded IEEE-754 `10^0..=10^10` for `FLOAT` ALP decoding.
const POW10_F32: [f32; 11] = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10];

/// Correctly-rounded IEEE-754 `10^0..=10^-10` for `FLOAT` ALP decoding.
const NEG_POW10_F32: [f32; 11] = [
    1e0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10,
];

/// Correctly-rounded IEEE-754 `10^0..=10^18` for `DOUBLE` ALP decoding.
const POW10_F64: [f64; 19] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18,
];

/// Correctly-rounded IEEE-754 `10^0..=10^-18` for `DOUBLE` ALP decoding.
const NEG_POW10_F64: [f64; 19] = [
    1e0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-13, 1e-14,
    1e-15, 1e-16, 1e-17, 1e-18,
];

/// The values of an `ALP` values section: the physical types that allow the encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlpValueType {
    /// `FLOAT`: 4-byte IEEE-754 single-precision values (`exponent <= 10`, `bit_width <= 32`).
    Float,
    /// `DOUBLE`: 8-byte IEEE-754 double-precision values (`exponent <= 18`, `bit_width <= 64`).
    Double,
}

impl AlpValueType {
    /// Bytes in one value as written out: 4 or 8.
    #[must_use]
    pub const fn value_size(self) -> usize {
        match self {
            Self::Float => 4,
            Self::Double => 8,
        }
    }

    const fn vector_header_size(self) -> usize {
        match self {
            Self::Float => FLOAT_VECTOR_HEADER_SIZE,
            Self::Double => DOUBLE_VECTOR_HEADER_SIZE,
        }
    }

    const fn exponent_max(self) -> u8 {
        match self {
            Self::Float => ALP_EXPONENT_MAX_F32,
            Self::Double => ALP_EXPONENT_MAX_F64,
        }
    }

    const fn bit_width_max(self) -> u8 {
        match self {
            Self::Float => 32,
            Self::Double => 64,
        }
    }
}

/// Stateful, borrow-free decoder of one Parquet `ALP` values section.
///
/// Keeps only offsets and the currently active vector's metadata, so it is `Copy` and
/// allocates nothing. Vectors are parsed and validated lazily when reached; multi-vector
/// skips jump straight to the landing vector via the page's offset table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AlpDecoder {
    /// Total non-null elements declared in the ALP page header.
    num_elements: u32,
    /// Elements decoded or skipped so far (`0..=num_elements`).
    elements_read: u32,
    /// Number of vectors in the page (`ceil(num_elements / vector_size)`).
    vector_count: u32,
    /// Expected byte offset (relative to `stream[ALP_HEADER_SIZE..]`) of the next vector
    /// to parse.
    expected_vector_offset: u32,
    /// Absolute byte offset in `stream` of the current vector's `PackedValues`.
    packed_start: u32,
    /// Absolute byte offset in `stream` of the current vector's `ExceptionPositions`.
    exceptions_pos_start: u32,
    /// Absolute byte offset in `stream` of the current vector's `ExceptionValues`.
    exceptions_val_start: u32,
    /// Current vector's frame of reference as unsigned bits (zero-extended for `FLOAT`).
    frame_of_reference: u64,
    /// Elements remaining in the currently loaded vector (`0` means no vector is loaded).
    vector_left: u16,
    /// Exception count of the currently loaded vector.
    num_exceptions: u16,
    /// Next exception index to inspect when `exceptions_sorted` is true (`u16::MAX` means
    /// invalidated by an intra-vector skip and must be re-located via binary search).
    exception_cursor: u16,
    /// `log2(vector_size)` from the header (`3..=15`, or `0` for an empty section).
    log_vector_size: u8,
    /// Current vector's decimal exponent.
    exponent: u8,
    /// Current vector's decimal factor (`<= exponent`).
    factor: u8,
    /// Current vector's delta bit width (`0..=32` or `0..=64`).
    bit_width: u8,
    /// Physical float type of the section.
    value_type: AlpValueType,
    /// Whether the section carried the 7-byte ALP header (false only for 0-byte all-null
    /// sections).
    has_header: bool,
    /// Whether the currently loaded vector's exception positions are non-decreasing.
    exceptions_sorted: bool,
}

const _: () = assert!(size_of::<AlpDecoder>() <= 56);

impl AlpDecoder {
    /// A decoder for an empty (0-byte) values section holding no elements.
    #[must_use]
    pub const fn empty(value_type: AlpValueType) -> Self {
        Self {
            num_elements: 0,
            elements_read: 0,
            vector_count: 0,
            expected_vector_offset: 0,
            packed_start: 0,
            exceptions_pos_start: 0,
            exceptions_val_start: 0,
            frame_of_reference: 0,
            vector_left: 0,
            num_exceptions: 0,
            exception_cursor: 0,
            log_vector_size: 0,
            exponent: 0,
            factor: 0,
            bit_width: 0,
            value_type,
            has_header: false,
            exceptions_sorted: false,
        }
    }

    /// Creates a decoder at the first value of `stream`, checking the 7-byte ALP header
    /// and that the offset table fits in `stream`.
    ///
    /// An empty `stream` holds no values (an all-null page may omit the values section).
    ///
    /// # Errors
    ///
    /// Returns [`AlpError`] if the header is truncated, names an unsupported compression
    /// mode or integer encoding, has a `log_vector_size` outside `3..=15`, has a negative
    /// element count, or if the offset table extends past `stream`.
    pub fn new(stream: &[u8], value_type: AlpValueType) -> Result<Self, AlpError> {
        if stream.is_empty() {
            return Ok(Self::empty(value_type));
        }
        // Every byte offset in the section must fit in `u32`.
        if u32::try_from(stream.len()).is_err() {
            return Err(AlpError::UnexpectedEof);
        }
        let Some((header, body)) = stream.split_first_chunk::<ALP_HEADER_SIZE>() else {
            return Err(AlpError::UnexpectedEof);
        };
        let compression_mode = header[0];
        if compression_mode != ALP_COMPRESSION_MODE {
            return Err(AlpError::UnsupportedCompressionMode {
                mode: compression_mode,
            });
        }
        let integer_encoding = header[1];
        if integer_encoding != ALP_INTEGER_ENCODING {
            return Err(AlpError::UnsupportedIntegerEncoding {
                encoding: integer_encoding,
            });
        }
        let log_vector_size = header[2];
        if !(ALP_LOG_VECTOR_SIZE_MIN..=ALP_LOG_VECTOR_SIZE_MAX).contains(&log_vector_size) {
            return Err(AlpError::InvalidLogVectorSize { log_vector_size });
        }
        let num_elements_i32 = i32::from_le_bytes([header[3], header[4], header[5], header[6]]);
        if num_elements_i32 < 0 {
            return Err(AlpError::NegativeElementCount {
                count: num_elements_i32,
            });
        }
        let num_elements = num_elements_i32.cast_unsigned();
        let vector_count = if num_elements == 0 {
            0
        } else {
            ((num_elements - 1) >> log_vector_size) + 1
        };
        let offsets_size = u64::from(vector_count) * 4;
        if offsets_size > body.len() as u64 {
            return Err(AlpError::UnexpectedEof);
        }
        // `offsets_size <= body.len() < stream.len() <= u32::MAX`.
        #[expect(
            clippy::cast_possible_truncation,
            reason = "checked <= body.len() which fits in u32"
        )]
        let expected_vector_offset = offsets_size as u32;
        Ok(Self {
            num_elements,
            elements_read: 0,
            vector_count,
            expected_vector_offset,
            packed_start: 0,
            exceptions_pos_start: 0,
            exceptions_val_start: 0,
            frame_of_reference: 0,
            vector_left: 0,
            num_exceptions: 0,
            exception_cursor: 0,
            log_vector_size,
            exponent: 0,
            factor: 0,
            bit_width: 0,
            value_type,
            has_header: true,
            exceptions_sorted: false,
        })
    }

    /// Physical type of the values this section holds.
    #[must_use]
    pub const fn value_type(&self) -> AlpValueType {
        self.value_type
    }

    /// Number of non-null values declared by the ALP header (0 for an empty section).
    #[must_use]
    pub const fn value_count(&self) -> u32 {
        self.num_elements
    }

    /// Bytes of `stream` consumed once all elements have been read or skipped.
    ///
    /// For an empty 0-byte section this is `0`; for a header-only section (`num_elements ==
    /// 0`) this is `7`; otherwise it is the end of the last vector parsed (or `stream.len()`
    /// if a skip jumped straight to the end).
    #[must_use]
    pub const fn size_read(&self) -> u64 {
        if self.has_header {
            ALP_HEADER_SIZE as u64 + self.expected_vector_offset as u64
        } else {
            0
        }
    }

    /// Checks, at the page's last row, that every value declared in the ALP header was
    /// consumed.
    ///
    /// # Errors
    ///
    /// Returns [`AlpError::ValueCount`] if values remain unread.
    pub const fn check_values_read(&self) -> Result<(), AlpError> {
        if self.elements_read != self.num_elements {
            return Err(AlpError::ValueCount {
                value_count: self.num_elements,
                read: self.elements_read,
            });
        }
        Ok(())
    }

    /// Decodes `dst.len() / value_size` values from `stream` into `dst` as little-endian
    /// IEEE-754 bytes.
    ///
    /// # Panics
    ///
    /// Panics if `dst.len()` is not a multiple of [`AlpValueType::value_size`].
    ///
    /// # Errors
    ///
    /// Returns [`AlpError`] if fewer values remain than `dst` asks for, or if a vector
    /// reached by this call is malformed.
    pub fn decode(&mut self, stream: &[u8], dst: &mut [u8]) -> Result<(), AlpError> {
        let value_size = self.value_type.value_size();
        assert!(dst.len().is_multiple_of(value_size));
        let count_usize = dst.len() / value_size;
        if count_usize == 0 {
            return Ok(());
        }
        let Ok(count) = u32::try_from(count_usize) else {
            return Err(AlpError::ValueCount {
                value_count: self.num_elements,
                read: u32::MAX,
            });
        };
        let remaining = self.num_elements - self.elements_read;
        if count > remaining {
            return Err(AlpError::ValueCount {
                value_count: self.num_elements,
                read: self.elements_read.saturating_add(count),
            });
        }

        let mut written_values = 0_u32;
        // Bounded: every iteration decodes at least 1 value and advances `written_values`.
        while written_values < count {
            if self.vector_left == 0 {
                self.load_current_vector(stream)?;
            }
            let take = (count - written_values).min(u32::from(self.vector_left));
            let in_vector = self.current_in_vector();
            let dst_start = written_values as usize * value_size;
            let dst_end = dst_start + take as usize * value_size;
            let out = &mut dst[dst_start..dst_end];
            self.decode_from_current_vector(stream, in_vector, take as usize, out)?;

            self.elements_read += take;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "take <= u32::from(self.vector_left) <= u16::MAX"
            )]
            let take_u16 = take as u16;
            self.vector_left -= take_u16;
            written_values += take;
        }
        Ok(())
    }

    /// Passes over `count` values of `stream` without decoding them.
    ///
    /// Multi-vector skips jump directly via the page's offset table in O(1); intra-vector
    /// skips advance the cursor in O(1) without unpacking.
    ///
    /// # Errors
    ///
    /// Returns [`AlpError`] if fewer than `count` values remain, or if the landing
    /// vector's offset in the offset table is out of bounds.
    pub fn skip(&mut self, stream: &[u8], count: u32) -> Result<(), AlpError> {
        if count == 0 {
            return Ok(());
        }
        let remaining = self.num_elements - self.elements_read;
        if count > remaining {
            return Err(AlpError::ValueCount {
                value_count: self.num_elements,
                read: self.elements_read.saturating_add(count),
            });
        }
        if count <= u32::from(self.vector_left) {
            self.elements_read += count;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "count <= u32::from(self.vector_left) <= u16::MAX"
            )]
            let count_u16 = count as u16;
            self.vector_left -= count_u16;
            self.exception_cursor = u16::MAX;
            return Ok(());
        }

        let Some(body) = stream.get(ALP_HEADER_SIZE..) else {
            return Err(AlpError::UnexpectedEof);
        };
        let target = self.elements_read + count;
        if target == self.num_elements {
            let Ok(body_len) = u32::try_from(body.len()) else {
                return Err(AlpError::UnexpectedEof);
            };
            self.elements_read = target;
            self.vector_left = 0;
            self.expected_vector_offset = body_len;
            return Ok(());
        }

        let next_unparsed_vector =
            (self.elements_read >> self.log_vector_size) + u32::from(self.vector_left > 0);
        let landing_vector = target >> self.log_vector_size;
        let landing_offset = read_vector_offset(body, landing_vector)?;
        let offsets_size = self.vector_count * 4;
        if landing_offset < offsets_size || landing_offset as usize > body.len() {
            return Err(AlpError::InvalidVectorOffset {
                vector_index: landing_vector,
                offset: landing_offset,
            });
        }
        if landing_vector == next_unparsed_vector && landing_offset != self.expected_vector_offset {
            return Err(AlpError::InvalidVectorOffset {
                vector_index: landing_vector,
                offset: landing_offset,
            });
        }
        self.elements_read = target;
        self.vector_left = 0;
        self.expected_vector_offset = landing_offset;
        Ok(())
    }

    /// Vector-local index (`0..vector_size`) of the next element to read.
    #[inline]
    const fn current_in_vector(&self) -> usize {
        let mask = (1_u32 << self.log_vector_size) - 1;
        (self.elements_read & mask) as usize
    }

    /// Parses and validates the vector containing `self.elements_read`, caching its
    /// offsets and metadata in `self`.
    fn load_current_vector(&mut self, stream: &[u8]) -> Result<(), AlpError> {
        let Some(body) = stream.get(ALP_HEADER_SIZE..) else {
            return Err(AlpError::UnexpectedEof);
        };
        let Ok(body_len) = u32::try_from(body.len()) else {
            return Err(AlpError::UnexpectedEof);
        };
        let vector_index = self.elements_read >> self.log_vector_size;
        debug_assert!(vector_index < self.vector_count);

        let start = read_vector_offset(body, vector_index)?;
        if start != self.expected_vector_offset {
            return Err(AlpError::InvalidVectorOffset {
                vector_index,
                offset: start,
            });
        }
        let end = if vector_index + 1 < self.vector_count {
            read_vector_offset(body, vector_index + 1)?
        } else {
            body_len
        };
        if end < start || end > body_len {
            return Err(AlpError::InvalidVectorOffset {
                vector_index: vector_index + 1,
                offset: end,
            });
        }

        let vector_size = 1_u32 << self.log_vector_size;
        let vector_start_elem = vector_index << self.log_vector_size;
        let vector_len_u32 = (self.num_elements - vector_start_elem).min(vector_size);
        debug_assert!((1..=1 << ALP_LOG_VECTOR_SIZE_MAX).contains(&vector_len_u32));
        #[expect(
            clippy::cast_possible_truncation,
            reason = "vector_size <= 32768 <= u16::MAX"
        )]
        let vector_len = vector_len_u32 as u16;

        let vector_bytes = &body[start as usize..end as usize];
        let parsed = parse_vector_header(vector_bytes, self.value_type, vector_len)?;

        #[expect(
            clippy::cast_possible_truncation,
            reason = "all offsets are within stream.len() <= u32::MAX"
        )]
        let packed_start = ALP_HEADER_SIZE as u32 + start + parsed.header_size;
        let exceptions_pos_start = packed_start + parsed.packed_size;
        let exceptions_val_start = exceptions_pos_start + parsed.positions_size;

        let in_vector = self.current_in_vector();
        debug_assert!(in_vector < usize::from(vector_len));
        #[expect(
            clippy::cast_possible_truncation,
            reason = "in_vector < vector_len <= u16::MAX"
        )]
        let vector_left = vector_len - in_vector as u16;

        self.expected_vector_offset = end;
        self.packed_start = packed_start;
        self.exceptions_pos_start = exceptions_pos_start;
        self.exceptions_val_start = exceptions_val_start;
        self.frame_of_reference = parsed.frame_of_reference;
        self.vector_left = vector_left;
        self.num_exceptions = parsed.num_exceptions;
        self.exception_cursor = if in_vector == 0 { 0 } else { u16::MAX };
        self.exceptions_sorted = parsed.exceptions_sorted;
        self.exponent = parsed.exponent;
        self.factor = parsed.factor;
        self.bit_width = parsed.bit_width;
        Ok(())
    }

    /// Decodes `count` values starting at vector-local index `in_vector` from the active
    /// vector in `stream` into `out`, then patches any exceptions landing in
    /// `in_vector..in_vector + count`.
    fn decode_from_current_vector(
        &mut self,
        stream: &[u8],
        in_vector: usize,
        count: usize,
        out: &mut [u8],
    ) -> Result<(), AlpError> {
        let packed_start = self.packed_start as usize;
        let pos_start = self.exceptions_pos_start as usize;
        let val_start = self.exceptions_val_start as usize;
        let val_end = val_start + usize::from(self.num_exceptions) * self.value_type.value_size();
        // Guard against a caller passing a shorter slice than `new` / `load_current_vector`
        // validated.
        if val_end > stream.len() || packed_start > pos_start || pos_start > val_start {
            return Err(AlpError::UnexpectedEof);
        }
        let packed = &stream[packed_start..pos_start];
        let exc_positions = &stream[pos_start..val_start];
        let exc_values = &stream[val_start..val_end];

        match self.value_type {
            AlpValueType::Float => {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "frame_of_reference was zero-extended from u32 for FLOAT"
                )]
                let for_bits = self.frame_of_reference as u32;
                let scale0 = POW10_F32[usize::from(self.factor)];
                let scale1 = NEG_POW10_F32[usize::from(self.exponent)];
                let (dst, _) = out.as_chunks_mut::<4>();
                debug_assert_eq!(dst.len(), count);
                decode_f32_range(
                    packed,
                    self.bit_width,
                    for_bits,
                    scale0,
                    scale1,
                    self.factor == 0,
                    in_vector,
                    dst,
                );
                if self.num_exceptions > 0 {
                    let full_vector = in_vector == 0 && count == usize::from(self.vector_left);
                    patch_exceptions::<4>(
                        exc_positions,
                        exc_values,
                        in_vector,
                        full_vector,
                        self.exceptions_sorted,
                        &mut self.exception_cursor,
                        dst,
                    );
                }
            }
            AlpValueType::Double => {
                let for_bits = self.frame_of_reference;
                let scale0 = POW10_F64[usize::from(self.factor)];
                let scale1 = NEG_POW10_F64[usize::from(self.exponent)];
                let (dst, _) = out.as_chunks_mut::<8>();
                debug_assert_eq!(dst.len(), count);
                decode_f64_range(
                    packed,
                    self.bit_width,
                    for_bits,
                    scale0,
                    scale1,
                    self.factor == 0,
                    in_vector,
                    dst,
                );
                if self.num_exceptions > 0 {
                    let full_vector = in_vector == 0 && count == usize::from(self.vector_left);
                    patch_exceptions::<8>(
                        exc_positions,
                        exc_values,
                        in_vector,
                        full_vector,
                        self.exceptions_sorted,
                        &mut self.exception_cursor,
                        dst,
                    );
                }
            }
        }
        Ok(())
    }
}

/// Validated metadata and section sizes for one ALP vector.
struct ParsedVectorHeader {
    frame_of_reference: u64,
    header_size: u32,
    packed_size: u32,
    positions_size: u32,
    num_exceptions: u16,
    exponent: u8,
    factor: u8,
    bit_width: u8,
    exceptions_sorted: bool,
}

/// Parses and validates a single ALP vector's `AlpInfo`, `ForInfo`, exact byte length,
/// and exception positions against `vector_len`.
fn parse_vector_header(
    vector_bytes: &[u8],
    value_type: AlpValueType,
    vector_len: u16,
) -> Result<ParsedVectorHeader, AlpError> {
    let header_size = value_type.vector_header_size();
    if vector_bytes.len() < header_size {
        return Err(AlpError::UnexpectedEof);
    }

    let exponent = vector_bytes[0];
    let exponent_max = value_type.exponent_max();
    if exponent > exponent_max {
        return Err(AlpError::InvalidExponent {
            exponent,
            exponent_max,
        });
    }
    let factor = vector_bytes[1];
    if factor > exponent {
        return Err(AlpError::InvalidFactor { factor, exponent });
    }
    let num_exceptions = u16::from_le_bytes([vector_bytes[2], vector_bytes[3]]);
    if num_exceptions > vector_len {
        return Err(AlpError::TooManyExceptions {
            exception_count: num_exceptions,
            vector_len,
        });
    }

    let (frame_of_reference, bit_width) = match value_type {
        AlpValueType::Float => {
            let for_bits = u32::from_le_bytes([
                vector_bytes[4],
                vector_bytes[5],
                vector_bytes[6],
                vector_bytes[7],
            ]);
            (u64::from(for_bits), vector_bytes[8])
        }
        AlpValueType::Double => {
            let for_bits = u64::from_le_bytes([
                vector_bytes[4],
                vector_bytes[5],
                vector_bytes[6],
                vector_bytes[7],
                vector_bytes[8],
                vector_bytes[9],
                vector_bytes[10],
                vector_bytes[11],
            ]);
            (for_bits, vector_bytes[12])
        }
    };
    let bit_width_max = value_type.bit_width_max();
    if bit_width > bit_width_max {
        return Err(AlpError::InvalidBitWidth {
            bit_width,
            bit_width_max,
        });
    }

    // Bounded: `vector_len <= 32768`, `bit_width <= 64`, `num_exceptions <= 32768`,
    // so none of these products or sums can overflow even `u32`.
    let packed_size = (usize::from(vector_len) * usize::from(bit_width)).div_ceil(8);
    let positions_size = usize::from(num_exceptions) * 2;
    let values_size = usize::from(num_exceptions) * value_type.value_size();
    let expected_size = header_size + packed_size + positions_size + values_size;
    if vector_bytes.len() != expected_size {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "expected_size <= 600 KiB and vector_bytes.len() <= u32::MAX"
        )]
        return Err(AlpError::VectorSizeMismatch {
            expected: expected_size as u32,
            found: vector_bytes.len() as u32,
        });
    }

    let positions_offset = header_size + packed_size;
    let positions_bytes = &vector_bytes[positions_offset..positions_offset + positions_size];
    let (pos_chunks, _) = positions_bytes.as_chunks::<2>();
    let exceptions_sorted = validate_exception_positions(pos_chunks, vector_len)?;

    #[expect(
        clippy::cast_possible_truncation,
        reason = "header_size <= 13, packed_size <= 256 KiB, positions_size <= 64 KiB"
    )]
    Ok(ParsedVectorHeader {
        frame_of_reference,
        header_size: header_size as u32,
        packed_size: packed_size as u32,
        positions_size: positions_size as u32,
        num_exceptions,
        exponent,
        factor,
        bit_width,
        exceptions_sorted,
    })
}

/// Reads the `u32` little-endian vector offset at `vector_index` from `body` (the section
/// bytes immediately following the 7-byte ALP header).
#[inline]
fn read_vector_offset(body: &[u8], vector_index: u32) -> Result<u32, AlpError> {
    let start = vector_index as usize * 4;
    let Some(bytes) = body.get(start..start + 4) else {
        return Err(AlpError::UnexpectedEof);
    };
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// Normative ALP decode of one `FLOAT` integer: two separate IEEE-754 multiplications.
#[inline]
fn decode_f32_scalar(delta: u32, for_bits: u32, scale0: f32, scale1: f32) -> [u8; 4] {
    let encoded = delta.wrapping_add(for_bits).cast_signed();
    #[expect(
        clippy::cast_precision_loss,
        reason = "ALP normative decode converts i32 to f32"
    )]
    let value = ((encoded as f32) * scale0) * scale1;
    value.to_le_bytes()
}

/// Normative ALP decode of one `DOUBLE` integer: two separate IEEE-754 multiplications.
#[inline]
fn decode_f64_scalar(delta: u64, for_bits: u64, scale0: f64, scale1: f64) -> [u8; 8] {
    let encoded = delta.wrapping_add(for_bits).cast_signed();
    #[expect(
        clippy::cast_precision_loss,
        reason = "ALP normative decode converts i64 to f64"
    )]
    let value = ((encoded as f64) * scale0) * scale1;
    value.to_le_bytes()
}

/// Unpacks one 8-value `u32` group starting at `group_index` in `packed`, padding with
/// zeros on the stack if the group is the short tail of the page's final vector.
#[inline]
fn unpack_single_group_u32(packed: &[u8], group_index: usize, bit_width: u8) -> [u32; 8] {
    let bw = usize::from(bit_width);
    let byte_start = group_index * bw;
    let available = packed.len().saturating_sub(byte_start).min(bw);
    let mut padded = [0_u8; 32];
    padded[..available].copy_from_slice(&packed[byte_start..byte_start + available]);
    let mut group = [0_u32; 8];
    unpack_groups_u32(&padded[..bw], &mut group, bit_width);
    group
}

/// Unpacks one 8-value `u64` group starting at `group_index` in `packed`, padding with
/// zeros on the stack if the group is the short tail of the page's final vector.
#[inline]
fn unpack_single_group_u64(packed: &[u8], group_index: usize, bit_width: u8) -> [u64; 8] {
    let bw = usize::from(bit_width);
    let byte_start = group_index * bw;
    let available = packed.len().saturating_sub(byte_start).min(bw);
    let mut padded = [0_u8; 64];
    padded[..available].copy_from_slice(&packed[byte_start..byte_start + available]);
    let mut group = [0_u64; 8];
    unpack_groups_u64(&padded[..bw], &mut group, bit_width);
    group
}

/// Decodes `dst.len()` `FLOAT` values starting at vector-local index `in_vector` from
/// `packed` into `dst`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal vector-range decode helper"
)]
fn decode_f32_range(
    packed: &[u8],
    bit_width: u8,
    for_bits: u32,
    scale0: f32,
    scale1: f32,
    factor_is_zero: bool,
    in_vector: usize,
    dst: &mut [[u8; 4]],
) {
    if bit_width == 0 {
        let constant = decode_f32_scalar(0, for_bits, scale0, scale1);
        dst.fill(constant);
        return;
    }

    let bw = usize::from(bit_width);
    let mut idx = in_vector;
    let mut written = 0_usize;
    let count = dst.len();

    // Leading partial 8-value group when starting inside a group.
    let lane_start = idx & 7;
    if lane_start != 0 {
        let group = unpack_single_group_u32(packed, idx / 8, bit_width);
        let take = (GROUP_VALUE_COUNT - lane_start).min(count);
        for lane in 0..take {
            dst[lane] = decode_f32_scalar(group[lane_start + lane], for_bits, scale0, scale1);
        }
        idx += take;
        written += take;
    }

    // Aligned full 8-value groups, unpacked in L1-resident stack tiles.
    let full_count = (count - written) & !7;
    if full_count > 0 {
        let mut tile = [0_u32; TILE_VALUE_COUNT];
        let mut done = 0_usize;
        // Bounded: every iteration decodes at least 8 values.
        while done < full_count {
            let chunk_len = (full_count - done).min(TILE_VALUE_COUNT);
            let byte_start = ((idx + done) / 8) * bw;
            let byte_len = (chunk_len / 8) * bw;
            let deltas = &mut tile[..chunk_len];
            unpack_groups_u32(
                &packed[byte_start..byte_start + byte_len],
                deltas,
                bit_width,
            );
            let out_slice = &mut dst[written + done..written + done + chunk_len];
            if factor_is_zero {
                for (slot, &delta) in out_slice.iter_mut().zip(deltas.iter()) {
                    let encoded = delta.wrapping_add(for_bits).cast_signed();
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "ALP normative decode converts i32 to f32"
                    )]
                    let value = (encoded as f32) * scale1;
                    *slot = value.to_le_bytes();
                }
            } else {
                for (slot, &delta) in out_slice.iter_mut().zip(deltas.iter()) {
                    *slot = decode_f32_scalar(delta, for_bits, scale0, scale1);
                }
            }
            done += chunk_len;
        }
        idx += full_count;
        written += full_count;
    }

    // Trailing partial 8-value group (1..=7 values).
    if written < count {
        let rem = count - written;
        let group = unpack_single_group_u32(packed, idx / 8, bit_width);
        for lane in 0..rem {
            dst[written + lane] = decode_f32_scalar(group[lane], for_bits, scale0, scale1);
        }
    }
}

/// Decodes `dst.len()` `DOUBLE` values starting at vector-local index `in_vector` from
/// `packed` into `dst`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal vector-range decode helper"
)]
fn decode_f64_range(
    packed: &[u8],
    bit_width: u8,
    for_bits: u64,
    scale0: f64,
    scale1: f64,
    factor_is_zero: bool,
    in_vector: usize,
    dst: &mut [[u8; 8]],
) {
    if bit_width == 0 {
        let constant = decode_f64_scalar(0, for_bits, scale0, scale1);
        dst.fill(constant);
        return;
    }

    let bw = usize::from(bit_width);
    let mut idx = in_vector;
    let mut written = 0_usize;
    let count = dst.len();

    // Leading partial 8-value group when starting inside a group.
    let lane_start = idx & 7;
    if lane_start != 0 {
        let group = unpack_single_group_u64(packed, idx / 8, bit_width);
        let take = (GROUP_VALUE_COUNT - lane_start).min(count);
        for lane in 0..take {
            dst[lane] = decode_f64_scalar(group[lane_start + lane], for_bits, scale0, scale1);
        }
        idx += take;
        written += take;
    }

    // Aligned full 8-value groups, unpacked in L1-resident stack tiles.
    let full_count = (count - written) & !7;
    if full_count > 0 {
        let mut tile = [0_u64; TILE_VALUE_COUNT];
        let mut done = 0_usize;
        // Bounded: every iteration decodes at least 8 values.
        while done < full_count {
            let chunk_len = (full_count - done).min(TILE_VALUE_COUNT);
            let byte_start = ((idx + done) / 8) * bw;
            let byte_len = (chunk_len / 8) * bw;
            let deltas = &mut tile[..chunk_len];
            unpack_groups_u64(
                &packed[byte_start..byte_start + byte_len],
                deltas,
                bit_width,
            );
            let out_slice = &mut dst[written + done..written + done + chunk_len];
            if factor_is_zero {
                for (slot, &delta) in out_slice.iter_mut().zip(deltas.iter()) {
                    let encoded = delta.wrapping_add(for_bits).cast_signed();
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "ALP normative decode converts i64 to f64"
                    )]
                    let value = (encoded as f64) * scale1;
                    *slot = value.to_le_bytes();
                }
            } else {
                for (slot, &delta) in out_slice.iter_mut().zip(deltas.iter()) {
                    *slot = decode_f64_scalar(delta, for_bits, scale0, scale1);
                }
            }
            done += chunk_len;
        }
        idx += full_count;
        written += full_count;
    }

    // Trailing partial 8-value group (1..=7 values).
    if written < count {
        let rem = count - written;
        let group = unpack_single_group_u64(packed, idx / 8, bit_width);
        for lane in 0..rem {
            dst[written + lane] = decode_f64_scalar(group[lane], for_bits, scale0, scale1);
        }
    }
}

/// Validates that every exception position is `< vector_len` using a branchless reduction
/// and reports whether the positions are non-decreasing (enabling early-exit patching on
/// partial-vector reads).
#[inline]
fn validate_exception_positions(pos_chunks: &[[u8; 2]], vector_len: u16) -> Result<bool, AlpError> {
    if pos_chunks.is_empty() {
        return Ok(true);
    }
    let unsorted = pos_chunks[..pos_chunks.len() - 1]
        .iter()
        .zip(&pos_chunks[1..])
        .fold(false, |acc, (&a, &b)| {
            acc | (u16::from_le_bytes(a) > u16::from_le_bytes(b))
        });
    let max_pos = if unsorted {
        pos_chunks
            .iter()
            .fold(0_u16, |acc, &chunk| acc.max(u16::from_le_bytes(chunk)))
    } else {
        u16::from_le_bytes(pos_chunks[pos_chunks.len() - 1])
    };
    if max_pos >= vector_len {
        return Err(first_oob_exception(pos_chunks, vector_len));
    }
    Ok(!unsorted)
}

/// Cold diagnostic path: returns the first exception position `>= vector_len`.
#[cold]
fn first_oob_exception(pos_chunks: &[[u8; 2]], vector_len: u16) -> AlpError {
    for &chunk in pos_chunks {
        let position = u16::from_le_bytes(chunk);
        if position >= vector_len {
            return AlpError::ExceptionOutOfBounds {
                position,
                vector_len,
            };
        }
    }
    unreachable!("caller verified max_pos >= vector_len")
}

/// Overwrites decoded slots in `dst` (covering vector-local indices `lo..lo + dst.len()`)
/// with the exact raw IEEE-754 bytes of any exceptions landing in that range.
///
/// Full-vector decodes scatter directly over zipped slices with no range test; partial
/// sorted decodes resume from `*cursor` (binary-searching only after an intra-vector skip)
/// and stop once positions reach `lo + dst.len()`.
fn patch_exceptions<const W: usize>(
    exc_positions: &[u8],
    exc_values: &[u8],
    lo: usize,
    full_vector: bool,
    exceptions_sorted: bool,
    cursor: &mut u16,
    dst: &mut [[u8; W]],
) {
    let (pos_chunks, _) = exc_positions.as_chunks::<2>();
    let (val_chunks, _) = exc_values.as_chunks::<W>();
    debug_assert_eq!(pos_chunks.len(), val_chunks.len());

    if full_vector {
        for (&pos_bytes, &val_bytes) in pos_chunks.iter().zip(val_chunks.iter()) {
            let pos = usize::from(u16::from_le_bytes(pos_bytes));
            if let Some(slot) = dst.get_mut(pos) {
                *slot = val_bytes;
            }
        }
        return;
    }

    let len = dst.len();
    if exceptions_sorted {
        let start = if *cursor == u16::MAX {
            pos_chunks.partition_point(|&bytes| usize::from(u16::from_le_bytes(bytes)) < lo)
        } else {
            usize::from(*cursor)
        };
        let hi = lo + len;
        let mut advanced = 0_usize;
        for (&pos_bytes, &val_bytes) in pos_chunks[start..].iter().zip(&val_chunks[start..]) {
            let pos = usize::from(u16::from_le_bytes(pos_bytes));
            if pos >= hi {
                break;
            }
            if let Some(slot) = dst.get_mut(pos - lo) {
                *slot = val_bytes;
            }
            advanced += 1;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "start + advanced <= pos_chunks.len() <= 32768 < u16::MAX"
        )]
        {
            *cursor = (start + advanced) as u16;
        }
        return;
    }

    for (&pos_bytes, &val_bytes) in pos_chunks.iter().zip(val_chunks.iter()) {
        let pos = usize::from(u16::from_le_bytes(pos_bytes));
        let rel = pos.wrapping_sub(lo);
        if rel < len {
            dst[rel] = val_bytes;
        }
    }
}
