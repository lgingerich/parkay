//! Decoding Parquet `ALP` (`ALP = 10`, Adaptive Lossless floating-Point) values sections
//! and pages of `FLOAT` and `DOUBLE` values.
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

use super::rle::PageLevels;
use super::{RowValidity, Step, Target, check_header_value_count, values_size_error};
use crate::errors::{AlpError, DecodeError};
use crate::primitives::{
    ValidityWindow, decode_dense_blocks, unpack_group_padded_u32, unpack_group_padded_u64,
    unpack_groups_u32, unpack_groups_u64,
};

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
pub(crate) enum AlpValueType {
    /// `FLOAT`: 4-byte IEEE-754 single-precision values (`exponent <= 10`, `bit_width <= 32`).
    Float,
    /// `DOUBLE`: 8-byte IEEE-754 double-precision values (`exponent <= 18`, `bit_width <= 64`).
    Double,
}

impl AlpValueType {
    /// Bytes in one value as written out: 4 or 8.
    #[must_use]
    pub(crate) const fn value_size(self) -> usize {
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
pub(crate) struct AlpDecoder {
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
    pub(crate) const fn empty(value_type: AlpValueType) -> Self {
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
    pub(crate) fn new(stream: &[u8], value_type: AlpValueType) -> Result<Self, AlpError> {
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
    pub(crate) const fn value_type(&self) -> AlpValueType {
        self.value_type
    }

    /// Number of non-null values declared by the ALP header (0 for an empty section).
    #[must_use]
    pub(crate) const fn value_count(&self) -> u32 {
        self.num_elements
    }

    /// Bytes of `stream` consumed once all elements have been read or skipped.
    ///
    /// For an empty 0-byte section this is `0`; for a header-only section (`num_elements ==
    /// 0`) this is `7`; otherwise it is the end of the last vector parsed (or `stream.len()`
    /// if a skip jumped straight to the end).
    #[must_use]
    pub(crate) const fn size_read(&self) -> u64 {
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
    pub(crate) const fn check_values_read(&self) -> Result<(), AlpError> {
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
    pub(crate) fn decode(&mut self, stream: &[u8], dst: &mut [u8]) -> Result<(), AlpError> {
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
    pub(crate) fn skip(&mut self, stream: &[u8], count: u32) -> Result<(), AlpError> {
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
                self.decode_vector_typed::<f32, 4>(
                    packed,
                    exc_positions,
                    exc_values,
                    in_vector,
                    count,
                    out,
                );
            }
            AlpValueType::Double => {
                self.decode_vector_typed::<f64, 8>(
                    packed,
                    exc_positions,
                    exc_values,
                    in_vector,
                    count,
                    out,
                );
            }
        }
        Ok(())
    }

    /// Type-specialized vector decode and exception patching for `f32` (`W = 4`) or `f64`
    /// (`W = 8`).
    fn decode_vector_typed<T: AlpFloat<W>, const W: usize>(
        &mut self,
        packed: &[u8],
        exc_positions: &[u8],
        exc_values: &[u8],
        in_vector: usize,
        count: usize,
        out: &mut [u8],
    ) {
        let for_bits = T::for_bits_from_u64(self.frame_of_reference);
        let scale0 = T::scale0(self.factor);
        let scale1 = T::scale1(self.exponent);
        let (dst, _) = out.as_chunks_mut::<W>();
        debug_assert_eq!(dst.len(), count);
        decode_range::<T, W>(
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
            patch_exceptions::<W>(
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

/// Where an `ALP` page's reads are in its values section: the section's decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AlpCursor {
    decoder: AlpDecoder,
}

impl AlpCursor {
    /// A cursor at the first value of `stream`, the values section of a page of
    /// `page_value_count` rows with `levels`, whose header is checked here, and its
    /// element count against what the levels tell of the page's values.
    ///
    /// An all-null page holds no values and may store either an empty values section or
    /// the 7-byte header with `num_elements == 0`.
    pub(crate) fn begin(
        stream: &[u8],
        value_type: AlpValueType,
        levels: &PageLevels,
        page_value_count: u32,
    ) -> Result<Self, DecodeError> {
        let decoder = AlpDecoder::new(stream, value_type)?;
        check_header_value_count(
            decoder.value_count(),
            levels,
            page_value_count,
            |value_count, read| DecodeError::Alp(AlpError::ValueCount { value_count, read }),
        )?;
        Ok(Self { decoder })
    }

    /// Passes over `valid_count` values of `stream`, the page's values section.
    pub(crate) fn skip(&mut self, stream: &[u8], valid_count: u32) -> Result<(), DecodeError> {
        self.decoder.skip(stream, valid_count)?;
        Ok(())
    }

    /// Checks, at the page's last row, that its rows read every value of `stream`, the
    /// values section of a page of `page_value_count` rows, and that no bytes follow the
    /// section.
    pub(crate) fn check_page_end(
        self,
        stream: &[u8],
        page_value_count: u32,
    ) -> Result<(), DecodeError> {
        self.decoder.check_values_read()?;
        let size_read = self.decoder.size_read();
        if size_read < stream.len() as u64 {
            return Err(values_size_error(page_value_count, size_read, stream));
        }
        Ok(())
    }

    /// Decodes one step's rows from `stream`, the page's values section, into `target`,
    /// whose values hold exactly the step's rows as little-endian floats, and moves past
    /// the step's values.
    pub(crate) fn decode_step(
        &mut self,
        stream: &[u8],
        row_validity: RowValidity<'_>,
        target: Target<'_>,
    ) -> Result<Step, DecodeError> {
        let row_count = target.row_count;
        let dst = target.values;
        debug_assert_eq!(
            dst.len(),
            row_count as usize * self.decoder.value_type().value_size()
        );
        match row_validity {
            RowValidity::AllValid => self.decoder.decode(stream, dst)?,
            RowValidity::AllNull => {}
            RowValidity::Mixed(window) => match self.decoder.value_type() {
                AlpValueType::Float => {
                    decode_alp_blocks::<4>(&mut self.decoder, stream, window, dst)?;
                }
                AlpValueType::Double => {
                    decode_alp_blocks::<8>(&mut self.decoder, stream, window, dst)?;
                }
            },
        }
        let valid_count = row_validity.valid_count(row_count);
        Ok(Step::whole(row_count, valid_count, dst.len()))
    }
}

/// Decodes the valid rows of `window` from `stream` into `dst`, `W` bytes a row, a block
/// at a time: onto the stack, then spread over the block's rows.
///
/// Kept out of line: the block is on the stack, and inlined into the per-step page read
/// that frame would be carried by every other step too.
#[inline(never)]
fn decode_alp_blocks<const W: usize>(
    decoder: &mut AlpDecoder,
    stream: &[u8],
    window: ValidityWindow<'_>,
    dst: &mut [u8],
) -> Result<(), AlpError> {
    decode_dense_blocks::<W, AlpError>(window, dst, |dense| decoder.decode(stream, dense))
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

/// IEEE-754 float type supported by Parquet `ALP`: `f32` (`FLOAT`) or `f64` (`DOUBLE`).
trait AlpFloat<const W: usize>: Copy {
    type Int: Copy + Default;

    fn for_bits_from_u64(bits: u64) -> Self::Int;
    fn scale0(factor: u8) -> Self;
    fn scale1(exponent: u8) -> Self;
    fn decode_scalar(delta: Self::Int, for_bits: Self::Int, scale0: Self, scale1: Self) -> [u8; W];
    fn decode_scalar_no_factor(delta: Self::Int, for_bits: Self::Int, scale1: Self) -> [u8; W];
    fn unpack_groups(src: &[u8], dst: &mut [Self::Int], bit_width: u8);
    fn unpack_group_padded(src: &[u8], bit_width: u8) -> [Self::Int; GROUP_VALUE_COUNT];
}

impl AlpFloat<4> for f32 {
    type Int = u32;

    #[inline]
    fn for_bits_from_u64(bits: u64) -> u32 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "frame_of_reference was zero-extended from u32 for FLOAT"
        )]
        {
            bits as u32
        }
    }

    #[inline]
    fn scale0(factor: u8) -> Self {
        POW10_F32[usize::from(factor)]
    }

    #[inline]
    fn scale1(exponent: u8) -> Self {
        NEG_POW10_F32[usize::from(exponent)]
    }

    #[inline]
    fn decode_scalar(delta: u32, for_bits: u32, scale0: Self, scale1: Self) -> [u8; 4] {
        let encoded = delta.wrapping_add(for_bits).cast_signed();
        #[expect(
            clippy::cast_precision_loss,
            reason = "ALP normative decode converts i32 to f32"
        )]
        let value = ((encoded as Self) * scale0) * scale1;
        value.to_le_bytes()
    }

    #[inline]
    fn decode_scalar_no_factor(delta: u32, for_bits: u32, scale1: Self) -> [u8; 4] {
        let encoded = delta.wrapping_add(for_bits).cast_signed();
        #[expect(
            clippy::cast_precision_loss,
            reason = "ALP normative decode converts i32 to f32"
        )]
        let value = (encoded as Self) * scale1;
        value.to_le_bytes()
    }

    #[inline]
    fn unpack_groups(src: &[u8], dst: &mut [u32], bit_width: u8) {
        unpack_groups_u32(src, dst, bit_width);
    }

    #[inline]
    fn unpack_group_padded(src: &[u8], bit_width: u8) -> [u32; GROUP_VALUE_COUNT] {
        unpack_group_padded_u32(src, bit_width)
    }
}

impl AlpFloat<8> for f64 {
    type Int = u64;

    #[inline]
    fn for_bits_from_u64(bits: u64) -> u64 {
        bits
    }

    #[inline]
    fn scale0(factor: u8) -> Self {
        POW10_F64[usize::from(factor)]
    }

    #[inline]
    fn scale1(exponent: u8) -> Self {
        NEG_POW10_F64[usize::from(exponent)]
    }

    #[inline]
    fn decode_scalar(delta: u64, for_bits: u64, scale0: Self, scale1: Self) -> [u8; 8] {
        let encoded = delta.wrapping_add(for_bits).cast_signed();
        #[expect(
            clippy::cast_precision_loss,
            reason = "ALP normative decode converts i64 to f64"
        )]
        let value = ((encoded as Self) * scale0) * scale1;
        value.to_le_bytes()
    }

    #[inline]
    fn decode_scalar_no_factor(delta: u64, for_bits: u64, scale1: Self) -> [u8; 8] {
        let encoded = delta.wrapping_add(for_bits).cast_signed();
        #[expect(
            clippy::cast_precision_loss,
            reason = "ALP normative decode converts i64 to f64"
        )]
        let value = (encoded as Self) * scale1;
        value.to_le_bytes()
    }

    #[inline]
    fn unpack_groups(src: &[u8], dst: &mut [u64], bit_width: u8) {
        unpack_groups_u64(src, dst, bit_width);
    }

    #[inline]
    fn unpack_group_padded(src: &[u8], bit_width: u8) -> [u64; GROUP_VALUE_COUNT] {
        unpack_group_padded_u64(src, bit_width)
    }
}

/// Decodes `dst.len()` values of type `T` starting at vector-local index `in_vector` from
/// `packed` into `dst`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal vector-range decode helper"
)]
fn decode_range<T: AlpFloat<W>, const W: usize>(
    packed: &[u8],
    bit_width: u8,
    for_bits: T::Int,
    scale0: T,
    scale1: T,
    factor_is_zero: bool,
    in_vector: usize,
    dst: &mut [[u8; W]],
) {
    if bit_width == 0 {
        let constant = T::decode_scalar(T::Int::default(), for_bits, scale0, scale1);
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
        let byte_start = (idx / 8) * bw;
        let group = T::unpack_group_padded(packed.get(byte_start..).unwrap_or_default(), bit_width);
        let take = (GROUP_VALUE_COUNT - lane_start).min(count);
        for lane in 0..take {
            dst[lane] = T::decode_scalar(group[lane_start + lane], for_bits, scale0, scale1);
        }
        idx += take;
        written += take;
    }

    // Aligned full 8-value groups, unpacked in L1-resident stack tiles.
    let full_count = (count - written) & !7;
    if full_count > 0 {
        let mut tile = [T::Int::default(); TILE_VALUE_COUNT];
        let mut done = 0_usize;
        // Bounded: every iteration decodes at least 8 values.
        while done < full_count {
            let chunk_len = (full_count - done).min(TILE_VALUE_COUNT);
            let byte_start = ((idx + done) / 8) * bw;
            let byte_len = (chunk_len / 8) * bw;
            let deltas = &mut tile[..chunk_len];
            T::unpack_groups(
                &packed[byte_start..byte_start + byte_len],
                deltas,
                bit_width,
            );
            let out_slice = &mut dst[written + done..written + done + chunk_len];
            if factor_is_zero {
                for (slot, &delta) in out_slice.iter_mut().zip(deltas.iter()) {
                    *slot = T::decode_scalar_no_factor(delta, for_bits, scale1);
                }
            } else {
                for (slot, &delta) in out_slice.iter_mut().zip(deltas.iter()) {
                    *slot = T::decode_scalar(delta, for_bits, scale0, scale1);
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
        let byte_start = (idx / 8) * bw;
        let group = T::unpack_group_padded(packed.get(byte_start..).unwrap_or_default(), bit_width);
        for lane in 0..rem {
            dst[written + lane] = T::decode_scalar(group[lane], for_bits, scale0, scale1);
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

/// Overwrites decoded slots in `dst` (covering vector-local indices `lo..lo + dst.len()`),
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
            if let Some(slot) = dst.get_mut(pos.wrapping_sub(lo)) {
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

#[cfg(test)]
mod test_support {
    //! Hand-built `ALP` stream builder and independent scalar reference decoder for unit
    //! tests.

    use super::{
        ALP_COMPRESSION_MODE, ALP_INTEGER_ENCODING, AlpValueType, NEG_POW10_F32, NEG_POW10_F64,
        POW10_F32, POW10_F64,
    };
    use crate::primitives::pack_lsb_u64;

    /// One ALP vector specification, holding raw unsigned deltas, FOR bits, decimal scaling
    /// parameters, and raw IEEE-754 exception bits.
    #[derive(Debug, Clone)]
    pub(super) struct AlpVectorSpec {
        pub(super) exponent: u8,
        pub(super) factor: u8,
        /// Raw FOR bits (low 32 bits for `FLOAT`, full 64 bits for `DOUBLE`).
        pub(super) frame_of_reference: u64,
        pub(super) bit_width: u8,
        /// Unsigned bit-packed deltas (each must fit in `bit_width` bits; when `bit_width == 0`,
        /// every delta must be `0`).
        pub(super) deltas: Vec<u64>,
        /// `(vector_local_position, raw_ieee754_bits)` patches (may be in any order, including
        /// unsorted or duplicate positions).
        pub(super) exceptions: Vec<(u16, u64)>,
    }

    impl AlpVectorSpec {
        /// Serializes this vector according to the Parquet 2.14.0 ALP specification.
        pub(super) fn encode(&self, value_type: AlpValueType) -> Vec<u8> {
            let mut out = Vec::new();
            out.push(self.exponent);
            out.push(self.factor);
            let num_exceptions = u16::try_from(self.exceptions.len()).unwrap();
            out.extend_from_slice(&num_exceptions.to_le_bytes());
            match value_type {
                AlpValueType::Float => {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "test spec stores 32-bit FOR in low 32 bits"
                    )]
                    let for_u32 = self.frame_of_reference as u32;
                    out.extend_from_slice(&for_u32.to_le_bytes());
                }
                AlpValueType::Double => {
                    out.extend_from_slice(&self.frame_of_reference.to_le_bytes());
                }
            }
            out.push(self.bit_width);
            out.extend_from_slice(&pack_lsb_u64(&self.deltas, self.bit_width));
            for &(pos, _) in &self.exceptions {
                out.extend_from_slice(&pos.to_le_bytes());
            }
            for &(_, bits) in &self.exceptions {
                match value_type {
                    AlpValueType::Float => {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "test spec stores f32 raw bits in low 32 bits"
                        )]
                        let bits_u32 = bits as u32;
                        out.extend_from_slice(&bits_u32.to_le_bytes());
                    }
                    AlpValueType::Double => {
                        out.extend_from_slice(&bits.to_le_bytes());
                    }
                }
            }
            out
        }

        /// Independent reference decode of this vector into exact little-endian IEEE-754 bytes.
        pub(super) fn expected_bytes(&self, value_type: AlpValueType) -> Vec<u8> {
            let value_size = value_type.value_size();
            let mut out = Vec::with_capacity(self.deltas.len() * value_size);
            match value_type {
                AlpValueType::Float => {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "test spec stores 32-bit FOR in low 32 bits"
                    )]
                    let for_u32 = self.frame_of_reference as u32;
                    let p = POW10_F32[usize::from(self.factor)];
                    let np = NEG_POW10_F32[usize::from(self.exponent)];
                    for &delta in &self.deltas {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "FLOAT deltas are 32-bit"
                        )]
                        let encoded = (delta as u32).wrapping_add(for_u32).cast_signed();
                        #[expect(
                            clippy::cast_precision_loss,
                            reason = "ALP normative decode converts i32 to f32"
                        )]
                        let value = ((encoded as f32) * p) * np;
                        out.extend_from_slice(&value.to_le_bytes());
                    }
                    for &(pos, bits) in &self.exceptions {
                        let start = usize::from(pos) * 4;
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "FLOAT raw bits fit in u32"
                        )]
                        let raw = (bits as u32).to_le_bytes();
                        out[start..start + 4].copy_from_slice(&raw);
                    }
                }
                AlpValueType::Double => {
                    let for_u64 = self.frame_of_reference;
                    let p = POW10_F64[usize::from(self.factor)];
                    let np = NEG_POW10_F64[usize::from(self.exponent)];
                    for &delta in &self.deltas {
                        let encoded = delta.wrapping_add(for_u64).cast_signed();
                        #[expect(
                            clippy::cast_precision_loss,
                            reason = "ALP normative decode converts i64 to f64"
                        )]
                        let value = ((encoded as f64) * p) * np;
                        out.extend_from_slice(&value.to_le_bytes());
                    }
                    for &(pos, bits) in &self.exceptions {
                        let start = usize::from(pos) * 8;
                        out[start..start + 8].copy_from_slice(&bits.to_le_bytes());
                    }
                }
            }
            out
        }
    }

    /// One ALP values section made of zero or more vectors.
    #[derive(Debug, Clone)]
    pub(super) struct AlpPageSpec {
        pub(super) value_type: AlpValueType,
        pub(super) log_vector_size: u8,
        pub(super) vectors: Vec<AlpVectorSpec>,
    }

    impl AlpPageSpec {
        /// Total number of elements across all vectors.
        pub(super) fn num_elements(&self) -> u32 {
            let total: usize = self.vectors.iter().map(|v| v.deltas.len()).sum();
            u32::try_from(total).unwrap()
        }

        /// Serializes the full ALP values section (7-byte header + offset table + vectors).
        pub(super) fn encode(&self) -> Vec<u8> {
            let num_elements = self.num_elements();
            let encoded_vectors: Vec<Vec<u8>> = self
                .vectors
                .iter()
                .map(|v| v.encode(self.value_type))
                .collect();
            let offsets_size = u32::try_from(encoded_vectors.len() * 4).unwrap();

            let mut out = Vec::new();
            out.push(ALP_COMPRESSION_MODE);
            out.push(ALP_INTEGER_ENCODING);
            out.push(self.log_vector_size);
            out.extend_from_slice(&i32::try_from(num_elements).unwrap().to_le_bytes());

            let mut cursor = offsets_size;
            for vec_bytes in &encoded_vectors {
                out.extend_from_slice(&cursor.to_le_bytes());
                cursor += u32::try_from(vec_bytes.len()).unwrap();
            }
            for vec_bytes in &encoded_vectors {
                out.extend_from_slice(vec_bytes);
            }
            out
        }

        /// Reference-decoded little-endian bytes for all vectors in this section.
        pub(super) fn expected_bytes(&self) -> Vec<u8> {
            let mut out = Vec::new();
            for vec_spec in &self.vectors {
                out.extend_from_slice(&vec_spec.expected_bytes(self.value_type));
            }
            out
        }
    }

    /// Builds a 7-byte ALP header with `num_elements == 0`.
    pub(super) fn empty_header(log_vector_size: u8) -> Vec<u8> {
        vec![
            ALP_COMPRESSION_MODE,
            ALP_INTEGER_ENCODING,
            log_vector_size,
            0,
            0,
            0,
            0,
        ]
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::test_support::{AlpPageSpec, AlpVectorSpec, empty_header};
    use super::{ALP_HEADER_SIZE, AlpDecoder, AlpValueType};
    use crate::errors::AlpError;

    fn decode_in_batches(
        stream: &[u8],
        value_type: AlpValueType,
        skip: u32,
        batch_values: usize,
    ) -> Result<(Vec<u8>, AlpDecoder), AlpError> {
        let mut decoder = AlpDecoder::new(stream, value_type)?;
        decoder.skip(stream, skip)?;
        let value_size = value_type.value_size();
        let remaining = (decoder.value_count() - skip) as usize;
        let mut out = Vec::with_capacity(remaining * value_size);
        let mut done = 0;
        while done < remaining {
            let take = batch_values.min(remaining - done);
            let mut buf = vec![0xA5_u8; take * value_size];
            decoder.decode(stream, &mut buf)?;
            out.extend_from_slice(&buf);
            done += take;
        }
        decoder.check_values_read()?;
        Ok((out, decoder))
    }

    #[test]
    fn empty_and_zero_element_sections() {
        for value_type in [AlpValueType::Float, AlpValueType::Double] {
            // 0-byte empty section.
            let mut dec = AlpDecoder::new(&[], value_type).unwrap();
            assert_eq!(dec.value_count(), 0);
            assert_eq!(dec.size_read(), 0);
            assert_eq!(dec.check_values_read(), Ok(()));
            assert_eq!(dec.decode(&[], &mut []), Ok(()));
            assert_eq!(dec.skip(&[], 0), Ok(()));
            assert_eq!(
                dec.decode(&[], &mut vec![0_u8; value_type.value_size()]),
                Err(AlpError::ValueCount {
                    value_count: 0,
                    read: 1,
                })
            );
            assert_eq!(
                dec.skip(&[], 1),
                Err(AlpError::ValueCount {
                    value_count: 0,
                    read: 1,
                })
            );

            // 7-byte header with num_elements == 0.
            let header = empty_header(10);
            let mut hdr_dec = AlpDecoder::new(&header, value_type).unwrap();
            assert_eq!(hdr_dec.value_count(), 0);
            assert_eq!(hdr_dec.size_read(), ALP_HEADER_SIZE as u64);
            assert_eq!(hdr_dec.check_values_read(), Ok(()));
            assert_eq!(hdr_dec.decode(&header, &mut []), Ok(()));
            assert_eq!(hdr_dec.skip(&header, 0), Ok(()));
        }
    }

    #[test]
    fn header_error_paths() {
        for value_type in [AlpValueType::Float, AlpValueType::Double] {
            // Truncated header (1..7 bytes).
            for len in 1..ALP_HEADER_SIZE {
                assert_eq!(
                    AlpDecoder::new(&vec![0_u8; len], value_type),
                    Err(AlpError::UnexpectedEof),
                    "len {len}"
                );
            }
            // Unsupported compression_mode != 0.
            let mut bad_mode = empty_header(10);
            bad_mode[0] = 1;
            assert_eq!(
                AlpDecoder::new(&bad_mode, value_type),
                Err(AlpError::UnsupportedCompressionMode { mode: 1 })
            );
            // Unsupported integer_encoding != 0.
            let mut bad_int = empty_header(10);
            bad_int[1] = 2;
            assert_eq!(
                AlpDecoder::new(&bad_int, value_type),
                Err(AlpError::UnsupportedIntegerEncoding { encoding: 2 })
            );
            // Invalid log_vector_size outside 3..=15.
            for bad_log in [0_u8, 1, 2, 16, 31, 255] {
                let mut bad = empty_header(bad_log);
                bad[2] = bad_log;
                assert_eq!(
                    AlpDecoder::new(&bad, value_type),
                    Err(AlpError::InvalidLogVectorSize {
                        log_vector_size: bad_log,
                    })
                );
            }
            // Negative num_elements.
            for neg in [-1_i32, -100, i32::MIN] {
                let mut bad = empty_header(10);
                bad[3..7].copy_from_slice(&neg.to_le_bytes());
                assert_eq!(
                    AlpDecoder::new(&bad, value_type),
                    Err(AlpError::NegativeElementCount { count: neg })
                );
            }
            // Offset table truncated: 1 element needs 1 offset (4 bytes), only 3 bytes present.
            let mut short_offsets = empty_header(10);
            short_offsets[3..7].copy_from_slice(&1_i32.to_le_bytes());
            short_offsets.extend_from_slice(&[0_u8; 3]);
            assert_eq!(
                AlpDecoder::new(&short_offsets, value_type),
                Err(AlpError::UnexpectedEof)
            );
        }
    }

    fn decode_first(stream: &[u8], value_type: AlpValueType) -> Result<(), AlpError> {
        let mut dec = AlpDecoder::new(stream, value_type)?;
        dec.decode(stream, &mut vec![0_u8; value_type.value_size()])
    }

    fn sample_valid_spec() -> AlpVectorSpec {
        AlpVectorSpec {
            exponent: 2,
            factor: 1,
            frame_of_reference: 10,
            bit_width: 4,
            deltas: vec![0, 1, 2, 3, 4, 5, 6, 7],
            exceptions: vec![(3, 0x3F80_0000)],
        }
    }

    #[test]
    fn vector_offset_and_truncation_errors() {
        for value_type in [AlpValueType::Float, AlpValueType::Double] {
            let valid_spec = sample_valid_spec();
            let valid_stream = AlpPageSpec {
                value_type,
                log_vector_size: 3,
                vectors: vec![valid_spec.clone()],
            }
            .encode();

            // 1. Offset[0] != offsets_size (4).
            let mut bad_off0 = valid_stream.clone();
            bad_off0[7..11].copy_from_slice(&5_u32.to_le_bytes());
            assert_eq!(
                decode_first(&bad_off0, value_type),
                Err(AlpError::InvalidVectorOffset {
                    vector_index: 0,
                    offset: 5,
                })
            );

            // 2. Non-monotonic offset[1] < offset[0] in a 2-vector page.
            let two_vec = AlpPageSpec {
                value_type,
                log_vector_size: 3,
                vectors: vec![valid_spec.clone(), valid_spec],
            }
            .encode();
            let mut non_mono = two_vec.clone();
            non_mono[11..15].copy_from_slice(&7_u32.to_le_bytes());
            assert_eq!(
                decode_first(&non_mono, value_type),
                Err(AlpError::InvalidVectorOffset {
                    vector_index: 1,
                    offset: 7,
                })
            );

            // 3. offset[1] > body.len().
            let mut oob_off = two_vec;
            oob_off[11..15].copy_from_slice(&999_999_u32.to_le_bytes());
            assert_eq!(
                decode_first(&oob_off, value_type),
                Err(AlpError::InvalidVectorOffset {
                    vector_index: 1,
                    offset: 999_999,
                })
            );

            // 4. Truncated vector header.
            let mut short_vec = valid_stream[..ALP_HEADER_SIZE + 4 + 3].to_vec();
            assert_eq!(
                decode_first(&short_vec, value_type),
                Err(AlpError::UnexpectedEof)
            );
            short_vec.truncate(ALP_HEADER_SIZE + 4);
            assert_eq!(
                decode_first(&short_vec, value_type),
                Err(AlpError::UnexpectedEof)
            );
        }
    }

    #[test]
    fn vector_field_and_bounds_errors() {
        for value_type in [AlpValueType::Float, AlpValueType::Double] {
            let value_size = value_type.value_size();
            let valid_stream = AlpPageSpec {
                value_type,
                log_vector_size: 3,
                vectors: vec![sample_valid_spec()],
            }
            .encode();

            // 5. InvalidExponent (> 10 for FLOAT, > 18 for DOUBLE).
            let exp_max = match value_type {
                AlpValueType::Float => 10,
                AlpValueType::Double => 18,
            };
            let mut bad_exp = valid_stream.clone();
            bad_exp[ALP_HEADER_SIZE + 4] = exp_max + 1;
            assert_eq!(
                decode_first(&bad_exp, value_type),
                Err(AlpError::InvalidExponent {
                    exponent: exp_max + 1,
                    exponent_max: exp_max,
                })
            );

            // 6. InvalidFactor (> exponent).
            let mut bad_fac = valid_stream.clone();
            bad_fac[ALP_HEADER_SIZE + 4] = 2;
            bad_fac[ALP_HEADER_SIZE + 5] = 3;
            assert_eq!(
                decode_first(&bad_fac, value_type),
                Err(AlpError::InvalidFactor {
                    factor: 3,
                    exponent: 2,
                })
            );

            // 7. TooManyExceptions (> vector_len = 8).
            let mut bad_exc_count = valid_stream.clone();
            bad_exc_count[ALP_HEADER_SIZE + 6..ALP_HEADER_SIZE + 8]
                .copy_from_slice(&9_u16.to_le_bytes());
            assert_eq!(
                decode_first(&bad_exc_count, value_type),
                Err(AlpError::TooManyExceptions {
                    exception_count: 9,
                    vector_len: 8,
                })
            );

            // 8. InvalidBitWidth (> 32 for FLOAT, > 64 for DOUBLE).
            let bw_max = match value_type {
                AlpValueType::Float => 32,
                AlpValueType::Double => 64,
            };
            let bw_offset = ALP_HEADER_SIZE + 4 + 4 + value_size;
            let mut bad_bw = valid_stream;
            bad_bw[bw_offset] = bw_max + 1;
            assert_eq!(
                decode_first(&bad_bw, value_type),
                Err(AlpError::InvalidBitWidth {
                    bit_width: bw_max + 1,
                    bit_width_max: bw_max,
                })
            );
        }
    }

    #[test]
    fn vector_size_and_value_count_errors() {
        for value_type in [AlpValueType::Float, AlpValueType::Double] {
            let value_size = value_type.value_size();
            let valid_stream = AlpPageSpec {
                value_type,
                log_vector_size: 3,
                vectors: vec![sample_valid_spec()],
            }
            .encode();

            // 9. VectorSizeMismatch (trailing byte or missing byte).
            let expected_vec_len = u32::try_from(valid_stream.len() - ALP_HEADER_SIZE - 4).unwrap();
            let mut extra_byte = valid_stream.clone();
            extra_byte.push(0);
            assert_eq!(
                decode_first(&extra_byte, value_type),
                Err(AlpError::VectorSizeMismatch {
                    expected: expected_vec_len,
                    found: expected_vec_len + 1,
                })
            );
            let short_by_one = &valid_stream[..valid_stream.len() - 1];
            assert_eq!(
                decode_first(short_by_one, value_type),
                Err(AlpError::VectorSizeMismatch {
                    expected: expected_vec_len,
                    found: expected_vec_len - 1,
                })
            );

            // 10. ExceptionOutOfBounds (position >= vector_len).
            let oob_exc = AlpPageSpec {
                value_type,
                log_vector_size: 3,
                vectors: vec![AlpVectorSpec {
                    exponent: 0,
                    factor: 0,
                    frame_of_reference: 0,
                    bit_width: 0,
                    deltas: vec![0; 5],
                    exceptions: vec![(5, 0)],
                }],
            }
            .encode();
            assert_eq!(
                decode_first(&oob_exc, value_type),
                Err(AlpError::ExceptionOutOfBounds {
                    position: 5,
                    vector_len: 5,
                })
            );

            // 11. ValueCount when asking for more values than remain.
            let mut dec = AlpDecoder::new(&valid_stream, value_type).unwrap();
            assert_eq!(
                dec.decode(&valid_stream, &mut vec![0_u8; 9 * value_size]),
                Err(AlpError::ValueCount {
                    value_count: 8,
                    read: 9,
                })
            );
            assert_eq!(
                dec.skip(&valid_stream, 9),
                Err(AlpError::ValueCount {
                    value_count: 8,
                    read: 9,
                })
            );
        }
    }

    #[test]
    fn two_step_decimal_multiplication_is_exact() {
        // Demonstrate a case where `((n as f64) * 10^f) * 10^-e` differs by 1 ULP from
        // `(n as f64) * 10^(f - e)` when `f > 0` and `e > f`.
        let mut found_diff_f64 = false;
        for e in 2_u8..=18 {
            for f in 1_u8..e {
                for n in [1_i64, 3, 7, 19, 123_456_789] {
                    #[expect(clippy::cast_precision_loss, reason = "testing exact ALP formula")]
                    let two_step = ((n as f64) * super::POW10_F64[usize::from(f)])
                        * super::NEG_POW10_F64[usize::from(e)];
                    #[expect(clippy::cast_precision_loss, reason = "testing exact ALP formula")]
                    let collapsed = (n as f64) * super::NEG_POW10_F64[usize::from(e - f)];
                    if two_step.to_bits() != collapsed.to_bits() {
                        found_diff_f64 = true;
                        let page = AlpPageSpec {
                            value_type: AlpValueType::Double,
                            log_vector_size: 3,
                            vectors: vec![AlpVectorSpec {
                                exponent: e,
                                factor: f,
                                frame_of_reference: n.cast_unsigned(),
                                bit_width: 0,
                                deltas: vec![0; 8],
                                exceptions: vec![],
                            }],
                        };
                        let stream = page.encode();
                        let (decoded, _) =
                            decode_in_batches(&stream, AlpValueType::Double, 0, 8).unwrap();
                        assert_eq!(decoded, page.expected_bytes());
                        assert_eq!(&decoded[..8], &two_step.to_le_bytes());
                        break;
                    }
                }
                if found_diff_f64 {
                    break;
                }
            }
            if found_diff_f64 {
                break;
            }
        }
        assert!(
            found_diff_f64,
            "expected to find at least one f64 case where 2-step != 1-step"
        );

        // Same check for f32.
        let mut found_diff_f32 = false;
        for e in 2_u8..=10 {
            for f in 1_u8..e {
                for n in [1_i32, 3, 7, 19, 123_456] {
                    #[expect(clippy::cast_precision_loss, reason = "testing exact ALP formula")]
                    let two_step = ((n as f32) * super::POW10_F32[usize::from(f)])
                        * super::NEG_POW10_F32[usize::from(e)];
                    #[expect(clippy::cast_precision_loss, reason = "testing exact ALP formula")]
                    let collapsed = (n as f32) * super::NEG_POW10_F32[usize::from(e - f)];
                    if two_step.to_bits() != collapsed.to_bits() {
                        found_diff_f32 = true;
                        let page = AlpPageSpec {
                            value_type: AlpValueType::Float,
                            log_vector_size: 3,
                            vectors: vec![AlpVectorSpec {
                                exponent: e,
                                factor: f,
                                frame_of_reference: u64::from(n.cast_unsigned()),
                                bit_width: 0,
                                deltas: vec![0; 8],
                                exceptions: vec![],
                            }],
                        };
                        let stream = page.encode();
                        let (decoded, _) =
                            decode_in_batches(&stream, AlpValueType::Float, 0, 8).unwrap();
                        assert_eq!(decoded, page.expected_bytes());
                        assert_eq!(&decoded[..4], &two_step.to_le_bytes());
                        break;
                    }
                }
                if found_diff_f32 {
                    break;
                }
            }
            if found_diff_f32 {
                break;
            }
        }
        assert!(
            found_diff_f32,
            "expected to find at least one f32 case where 2-step != 1-step"
        );
    }

    #[test]
    fn special_ieee754_bits_and_unsorted_exceptions_are_preserved() {
        let f32_specials: [u32; 8] = [
            0x7FC0_0000, // quiet NaN
            0x7FC0_DEAD, // custom NaN payload
            0xFFC0_0001, // negative NaN with payload
            0x7F80_0001, // signaling NaN
            0x7F80_0000, // +Inf
            0xFF80_0000, // -Inf
            0x8000_0000, // -0.0
            0x0000_0001, // smallest positive subnormal
        ];
        // Place exceptions in unsorted order across a 16-element vector.
        let f32_exceptions: Vec<(u16, u64)> = vec![
            (15, u64::from(f32_specials[0])),
            (0, u64::from(f32_specials[1])),
            (9, u64::from(f32_specials[2])),
            (2, u64::from(f32_specials[3])),
            (14, u64::from(f32_specials[4])),
            (7, u64::from(f32_specials[5])),
            (8, u64::from(f32_specials[6])),
            (5, u64::from(f32_specials[7])),
        ];
        let page_f32 = AlpPageSpec {
            value_type: AlpValueType::Float,
            log_vector_size: 4, // 16
            vectors: vec![AlpVectorSpec {
                exponent: 3,
                factor: 1,
                frame_of_reference: u64::from((-500_i32).cast_unsigned()),
                bit_width: 5,
                deltas: (0..16).collect(),
                exceptions: f32_exceptions,
            }],
        };
        let stream = page_f32.encode();
        let expected = page_f32.expected_bytes();
        for skip in [0, 1, 5, 7, 8, 9, 15] {
            for batch in [1, 3, 7, 8, 16] {
                let (got, _) =
                    decode_in_batches(&stream, AlpValueType::Float, skip, batch).unwrap();
                assert_eq!(
                    got,
                    expected[skip as usize * 4..],
                    "f32 skip={skip} batch={batch}"
                );
            }
        }

        let f64_specials: [u64; 8] = [
            0x7FF8_0000_0000_0000, // quiet NaN
            0x7FF8_00DE_ADBE_EF00, // custom NaN payload
            0xFFF8_0000_0000_0001, // negative NaN with payload
            0x7FF0_0000_0000_0001, // signaling NaN
            0x7FF0_0000_0000_0000, // +Inf
            0xFFF0_0000_0000_0000, // -Inf
            0x8000_0000_0000_0000, // -0.0
            0x0000_0000_0000_0001, // smallest positive subnormal
        ];
        let f64_exceptions: Vec<(u16, u64)> = vec![
            (11, f64_specials[0]),
            (1, f64_specials[1]),
            (10, f64_specials[2]),
            (0, f64_specials[3]),
            (6, f64_specials[4]),
            (9, f64_specials[5]),
            (4, f64_specials[6]),
            (12, f64_specials[7]),
        ];
        let page_f64 = AlpPageSpec {
            value_type: AlpValueType::Double,
            log_vector_size: 4, // 16, partial tail of 13
            vectors: vec![AlpVectorSpec {
                exponent: 18,
                factor: 6,
                frame_of_reference: (-1_000_000_000_000_i64).cast_unsigned(),
                bit_width: 64,
                deltas: (0_u64..13)
                    .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    .collect(),
                exceptions: f64_exceptions,
            }],
        };
        let f64_stream = page_f64.encode();
        let f64_expected = page_f64.expected_bytes();
        for skip in [0, 1, 4, 7, 8, 12] {
            for batch in [1, 3, 7, 8, 13] {
                let (got, _) =
                    decode_in_batches(&f64_stream, AlpValueType::Double, skip, batch).unwrap();
                assert_eq!(
                    got,
                    f64_expected[skip as usize * 8..],
                    "f64 skip={skip} batch={batch}"
                );
            }
        }
    }

    #[test]
    fn multi_vector_skips_and_size_read() {
        // 3 vectors of size 16 + 1 partial tail of 5 = 53 elements, spanning bit widths 0, 7, 32, 13.
        let page = AlpPageSpec {
            value_type: AlpValueType::Float,
            log_vector_size: 4,
            vectors: vec![
                AlpVectorSpec {
                    exponent: 0,
                    factor: 0,
                    frame_of_reference: 42,
                    bit_width: 0,
                    deltas: vec![0; 16],
                    exceptions: vec![(3, 0x7FC0_1234)],
                },
                AlpVectorSpec {
                    exponent: 4,
                    factor: 2,
                    frame_of_reference: u64::from((i32::MAX - 5).cast_unsigned()),
                    bit_width: 7,
                    deltas: (0..16).map(|i| (i * 7) & 0x7F).collect(),
                    exceptions: vec![],
                },
                AlpVectorSpec {
                    exponent: 10,
                    factor: 0,
                    frame_of_reference: u64::from(i32::MIN.cast_unsigned()),
                    bit_width: 32,
                    deltas: (0..16)
                        .map(|i| u64::from(0xFFFF_FFF0_u32.wrapping_add(i)))
                        .collect(),
                    exceptions: vec![(0, 0x8000_0000), (15, 0xFF80_0000)],
                },
                AlpVectorSpec {
                    exponent: 1,
                    factor: 1,
                    frame_of_reference: 0,
                    bit_width: 13,
                    deltas: vec![1, 17, 4095, 8191, 2],
                    exceptions: vec![(4, 0x3F80_0000)],
                },
            ],
        };
        let stream = page.encode();
        let expected = page.expected_bytes();

        // Skipping across every single possible start index, including jumping directly to the end.
        for skip in 0..=53_u32 {
            for batch in [1, 5, 16, 53] {
                let (got, dec) =
                    decode_in_batches(&stream, AlpValueType::Float, skip, batch).unwrap();
                assert_eq!(
                    got,
                    expected[skip as usize * 4..],
                    "skip={skip} batch={batch}"
                );
                assert_eq!(
                    dec.size_read(),
                    stream.len() as u64,
                    "skip={skip} batch={batch}"
                );
            }
        }

        // Skipping to the immediately next vector still detects a gap in the offset table.
        let mut bad_next = stream.clone();
        // Corrupt vector 1's offset by +1 while keeping it in bounds.
        let off1 = u32::from_le_bytes(bad_next[11..15].try_into().unwrap());
        bad_next[11..15].copy_from_slice(&(off1 + 1).to_le_bytes());
        let mut dec = AlpDecoder::new(&bad_next, AlpValueType::Float).unwrap();
        // Vector 0 hasn't been parsed yet; skipping into vector 0 catches nothing wrong with off1,
        // then reading 1 element loads vector 0 whose `end` is `off1 + 1` -> VectorSizeMismatch.
        assert!(matches!(
            dec.decode(&bad_next, &mut [0_u8; 4]),
            Err(AlpError::VectorSizeMismatch { .. })
        ));

        // If vector 0's offset itself is shifted by +1, skipping 3 elements within vector 0
        // catches InvalidVectorOffset immediately on skip.
        let mut bad_off0 = stream;
        let off0 = u32::from_le_bytes(bad_off0[7..11].try_into().unwrap());
        bad_off0[7..11].copy_from_slice(&(off0 + 1).to_le_bytes());
        let mut off0_dec = AlpDecoder::new(&bad_off0, AlpValueType::Float).unwrap();
        assert_eq!(
            off0_dec.skip(&bad_off0, 3),
            Err(AlpError::InvalidVectorOffset {
                vector_index: 0,
                offset: off0 + 1,
            })
        );
    }

    #[test]
    fn all_bit_widths_round_trip() {
        // Test every legal bit width for FLOAT (0..=32) and DOUBLE (0..=64) across both
        // aligned (> 128 elements) and partial-tail lengths.
        for bw in 0_u8..=32 {
            let mask = if bw == 0 {
                0
            } else if bw == 32 {
                u64::from(u32::MAX)
            } else {
                (1_u64 << bw) - 1
            };
            let len = 141_usize; // crosses 128-element tile + partial tail
            let deltas: Vec<u64> = (0..len)
                .map(|i| ((i as u64).wrapping_mul(0x9E37_79B9) ^ 0xA5A5_5A5A) & mask)
                .collect();
            let page = AlpPageSpec {
                value_type: AlpValueType::Float,
                log_vector_size: 8, // 256
                vectors: vec![AlpVectorSpec {
                    exponent: bw % 11,
                    factor: (bw % 11) / 2,
                    frame_of_reference: u64::from(0x1234_5678_u32.wrapping_mul(u32::from(bw) + 1)),
                    bit_width: bw,
                    deltas,
                    exceptions: vec![(0, 0x7FC0_0001), (140, 0x8000_0000)],
                }],
            };
            let stream = page.encode();
            let expected = page.expected_bytes();
            let (got, dec) = decode_in_batches(&stream, AlpValueType::Float, 0, len).unwrap();
            assert_eq!(got, expected, "f32 bw={bw}");
            assert_eq!(dec.size_read(), stream.len() as u64);
            // Also test unaligned start (skip 3) + unaligned batch (19).
            let (got_unaligned, _) =
                decode_in_batches(&stream, AlpValueType::Float, 3, 19).unwrap();
            assert_eq!(got_unaligned, expected[12..], "f32 unaligned bw={bw}");
        }

        for bw in 0_u8..=64 {
            let mask = if bw == 0 {
                0
            } else if bw == 64 {
                u64::MAX
            } else {
                (1_u64 << bw) - 1
            };
            let len = 141_usize;
            let deltas: Vec<u64> = (0..len)
                .map(|i| {
                    ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_A5A5_5A5A) & mask
                })
                .collect();
            let page = AlpPageSpec {
                value_type: AlpValueType::Double,
                log_vector_size: 8, // 256
                vectors: vec![AlpVectorSpec {
                    exponent: bw % 19,
                    factor: (bw % 19) / 2,
                    frame_of_reference: 0x1234_5678_9ABC_DEF0_u64.wrapping_mul(u64::from(bw) + 1),
                    bit_width: bw,
                    deltas,
                    exceptions: vec![(0, 0x7FF8_0000_0000_0001), (140, 0x8000_0000_0000_0000)],
                }],
            };
            let stream = page.encode();
            let expected = page.expected_bytes();
            let (got, dec) = decode_in_batches(&stream, AlpValueType::Double, 0, len).unwrap();
            assert_eq!(got, expected, "f64 bw={bw}");
            assert_eq!(dec.size_read(), stream.len() as u64);
            let (got_unaligned, _) =
                decode_in_batches(&stream, AlpValueType::Double, 3, 19).unwrap();
            assert_eq!(got_unaligned, expected[24..], "f64 unaligned bw={bw}");
        }
    }

    fn arb_vector(value_type: AlpValueType, len: usize) -> impl Strategy<Value = AlpVectorSpec> {
        let exp_max = match value_type {
            AlpValueType::Float => 10_u8,
            AlpValueType::Double => 18_u8,
        };
        let bw_max = match value_type {
            AlpValueType::Float => 32_u8,
            AlpValueType::Double => 64_u8,
        };
        (0..=exp_max, 0..=bw_max, any::<u64>()).prop_flat_map(
            move |(exponent, bit_width, for_val)| {
                let mask = if bit_width == 0 {
                    0
                } else if bit_width == 64 {
                    u64::MAX
                } else {
                    (1_u64 << bit_width) - 1
                };
                let max_exc = len.min(8);
                (
                    0..=exponent,
                    proptest::collection::vec(any::<u64>().prop_map(move |v| v & mask), len),
                    proptest::collection::vec(
                        (0..u16::try_from(len).unwrap(), any::<u64>()),
                        0..=max_exc,
                    ),
                )
                    .prop_map(move |(factor, deltas, exceptions)| AlpVectorSpec {
                        exponent,
                        factor,
                        frame_of_reference: for_val,
                        bit_width,
                        deltas,
                        exceptions,
                    })
            },
        )
    }

    fn arb_page(value_type: AlpValueType) -> impl Strategy<Value = AlpPageSpec> {
        (3_u8..=6, 0_usize..=200).prop_flat_map(move |(log_vector_size, total_elems)| {
            let vector_size = 1_usize << log_vector_size;
            let mut lengths = Vec::new();
            let mut rem = total_elems;
            while rem > 0 {
                let take = rem.min(vector_size);
                lengths.push(take);
                rem -= take;
            }
            let vec_strats: Vec<_> = lengths
                .into_iter()
                .map(|len| arb_vector(value_type, len))
                .collect();
            vec_strats.prop_map(move |vectors| AlpPageSpec {
                value_type,
                log_vector_size,
                vectors,
            })
        })
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn prop_alp_f32_round_trip_arbitrary_ops(
            page in arb_page(AlpValueType::Float),
            ops in proptest::collection::vec((any::<bool>(), 0_u32..40), 1..20),
        ) {
            let stream = page.encode();
            let expected = page.expected_bytes();
            let total = page.num_elements();
            let mut dec = AlpDecoder::new(&stream, AlpValueType::Float).unwrap();
            let mut pos = 0_u32;
            for (is_skip, step) in ops {
                let take = step.min(total - pos);
                if is_skip {
                    dec.skip(&stream, take).unwrap();
                } else {
                    let mut buf = vec![0_u8; take as usize * 4];
                    dec.decode(&stream, &mut buf).unwrap();
                    let start = pos as usize * 4;
                    prop_assert_eq!(&buf[..], &expected[start..start + take as usize * 4]);
                }
                pos += take;
                if pos == total {
                    break;
                }
            }
            if pos < total {
                let rem = total - pos;
                let mut buf = vec![0_u8; rem as usize * 4];
                dec.decode(&stream, &mut buf).unwrap();
                prop_assert_eq!(&buf[..], &expected[pos as usize * 4..]);
            }
            prop_assert_eq!(dec.check_values_read(), Ok(()));
            prop_assert_eq!(dec.size_read(), stream.len() as u64);
        }

        #[test]
        fn prop_alp_f64_round_trip_arbitrary_ops(
            page in arb_page(AlpValueType::Double),
            ops in proptest::collection::vec((any::<bool>(), 0_u32..40), 1..20),
        ) {
            let stream = page.encode();
            let expected = page.expected_bytes();
            let total = page.num_elements();
            let mut dec = AlpDecoder::new(&stream, AlpValueType::Double).unwrap();
            let mut pos = 0_u32;
            for (is_skip, step) in ops {
                let take = step.min(total - pos);
                if is_skip {
                    dec.skip(&stream, take).unwrap();
                } else {
                    let mut buf = vec![0_u8; take as usize * 8];
                    dec.decode(&stream, &mut buf).unwrap();
                    let start = pos as usize * 8;
                    prop_assert_eq!(&buf[..], &expected[start..start + take as usize * 8]);
                }
                pos += take;
                if pos == total {
                    break;
                }
            }
            if pos < total {
                let rem = total - pos;
                let mut buf = vec![0_u8; rem as usize * 8];
                dec.decode(&stream, &mut buf).unwrap();
                prop_assert_eq!(&buf[..], &expected[pos as usize * 8..]);
            }
            prop_assert_eq!(dec.check_values_read(), Ok(()));
            prop_assert_eq!(dec.size_read(), stream.len() as u64);
        }
    }
}
