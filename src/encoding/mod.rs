//! Layer 2 pure Parquet wire-level value and level encodings.
//!
//! Nothing in this module knows about Arrow physical layouts (32-bit offsets, UTF-8
//! validation, decimal/INT96 conversions, dictionary buffers, nullable staging, or
//! per-page cursors), Parquet page headers, Thrift, metadata, or `ColumnReader`.
//! Submodules depend only on Layer 0 (`crate::errors::{RleError, DeltaError,
//! DeltaByteArrayError, AlpError}`) and Layer 1 (`crate::primitives`).

pub(crate) mod alp;
pub(crate) mod byte_stream_split;
pub(crate) mod delta_binary_packed;
pub(crate) mod delta_byte_array;
pub(crate) mod delta_length_byte_array;
pub(crate) mod plain;
pub(crate) mod rle;

use std::num::NonZeroU32;

use thiserror::Error;

use crate::errors::{DeltaByteArrayError, DeltaError};

/// The byte width of one fixed-width value, stored or written: 4 for `INT32` and `FLOAT`,
/// 8 for `INT64` and `DOUBLE`, 12 for a stored `INT96`, the column's `type_length` for
/// `FIXED_LEN_BYTE_ARRAY`, and 8, 16, or 32 for a converted value.
///
/// Never zero, so a run of values always advances through its bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ValueWidth(NonZeroU32);

impl ValueWidth {
    /// The width of `bytes` bytes, or `None` for zero.
    pub(crate) const fn new(bytes: u32) -> Option<Self> {
        match NonZeroU32::new(bytes) {
            Some(bytes) => Some(Self(bytes)),
            None => None,
        }
    }

    /// Width in bytes as a `u32`.
    pub(crate) const fn bytes(self) -> u32 {
        self.0.get()
    }

    /// Width in bytes as a `usize`, for slice indexing.
    pub(crate) const fn bytes_usize(self) -> usize {
        self.0.get() as usize
    }
}

/// The width of `INT32` and `FLOAT` values.
pub(crate) const WIDTH_FOUR: ValueWidth = ValueWidth(NonZeroU32::MIN.saturating_add(3));
/// The width of `INT64` and `DOUBLE` values, and of `INT96` timestamps once converted.
pub(crate) const WIDTH_EIGHT: ValueWidth = ValueWidth(NonZeroU32::MIN.saturating_add(7));
/// The width of a stored `INT96` value.
pub(crate) const WIDTH_TWELVE: ValueWidth = ValueWidth(NonZeroU32::MIN.saturating_add(11));
/// The width of a decimal converted to Arrow's `Decimal128`.
pub(crate) const WIDTH_SIXTEEN: ValueWidth = ValueWidth(NonZeroU32::MIN.saturating_add(15));
/// The width of a decimal converted to Arrow's `Decimal256`.
pub(crate) const WIDTH_THIRTY_TWO: ValueWidth = ValueWidth(NonZeroU32::MIN.saturating_add(31));

const _: () = assert!(WIDTH_FOUR.bytes() == 4);
const _: () = assert!(WIDTH_EIGHT.bytes() == 8);
const _: () = assert!(WIDTH_TWELVE.bytes() == 12);
const _: () = assert!(WIDTH_SIXTEEN.bytes() == 16);
const _: () = assert!(WIDTH_THIRTY_TWO.bytes() == 32);

/// The PLAIN `BYTE_ARRAY` input ended inside a 4-byte length prefix or before a value
/// held as many bytes as its length prefix declared.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("the PLAIN byte arrays end inside a value")]
pub(crate) struct ByteArrayTruncated;

/// Error from decoding or skipping a `DELTA_LENGTH_BYTE_ARRAY` or `DELTA_BYTE_ARRAY`
/// values section: either a malformed `DELTA_BINARY_PACKED` length stream or invalid
/// length/value bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DeltaValuesError {
    /// A `DELTA_BINARY_PACKED` length stream error.
    Delta(DeltaError),
    /// A delta byte-array length or truncation error.
    ByteArray(DeltaByteArrayError),
}

impl From<DeltaError> for DeltaValuesError {
    fn from(error: DeltaError) -> Self {
        Self::Delta(error)
    }
}

impl From<DeltaByteArrayError> for DeltaValuesError {
    fn from(error: DeltaByteArrayError) -> Self {
        Self::ByteArray(error)
    }
}

/// The lengths of `block`, OR-ed together, whose sign is set when any is negative, and
/// their sum, each taken as unsigned.
#[inline]
pub(crate) fn sum_lengths(block: &[[u8; 4]]) -> (i32, u64) {
    let mut sign_bits = 0_i32;
    let mut size = 0_u64;
    for slot in block {
        let length = i32::from_le_bytes(*slot);
        sign_bits |= length;
        size += u64::from(length.cast_unsigned());
    }
    (sign_bits, size)
}

/// The error for the first negative length of `block`, which [`sum_lengths`] found has
/// one.
#[cold]
pub(crate) fn first_negative_length(block: &[[u8; 4]]) -> DeltaByteArrayError {
    let length = block
        .iter()
        .map(|slot| i32::from_le_bytes(*slot))
        .find(|&length| length < 0)
        .unwrap_or(i32::MIN);
    DeltaByteArrayError::NegativeLength { length }
}
