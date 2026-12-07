//! Internal error types for column-chunk page preparation and decoding.
//!
//! Public error types live in [`crate::errors`] (Layer 0). This module holds the
//! internal-only types used inside `column` before attaching a page's file offset to form
//! a public [`ReadError`].

use thiserror::Error;

use crate::encoding::DeltaValuesError;
use crate::errors::{AlpError, DeltaByteArrayError, DeltaError, PageError, ReadError, RleError};

/// What went wrong converting PLAIN `BYTE_ARRAY` decimals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub(super) enum DecimalByteArrayError {
    /// The input ended inside a length prefix, or before a value held as many bytes as
    /// its length prefix declared.
    #[error("the PLAIN byte arrays end inside a value")]
    Truncated,
    /// A value is longer than the integer it converts to.
    #[error("a decimal of {value_size} bytes is wider than its output")]
    TooWide {
        /// The value's length in bytes.
        value_size: u32,
    },
}

/// Internal error from decoding or preparing a data page, before attaching the page's
/// file offset to form a [`ReadError`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DecodeError {
    /// Page framing, checksum, or decompression failure.
    Page(PageError),
    /// A page's values do not take the bytes their count and type call for.
    ValuesSize {
        /// Values the page's header gives.
        values: u32,
        /// Bytes those values take.
        expected: u64,
        /// Bytes the page holds for them.
        found: u32,
    },
    /// A data page's level byte lengths, null count, or row count do not fit the page.
    LevelsInvalid,
    /// Malformed RLE/bit-packed hybrid definition levels, dictionary indices, or `RLE`
    /// `BOOLEAN` values.
    Rle(RleError),
    /// A malformed `DELTA_BINARY_PACKED` stream: of values, or of a delta byte-array
    /// encoding's lengths.
    Delta(DeltaError),
    /// `DELTA_LENGTH_BYTE_ARRAY` or `DELTA_BYTE_ARRAY` values that disagree with their
    /// lengths.
    DeltaByteArray(DeltaByteArrayError),
    /// A malformed `ALP` values section, or one whose element count disagrees with its
    /// page.
    Alp(AlpError),
    /// Invalid UTF-8 in a decoded `BYTE_ARRAY` value.
    InvalidUtf8,
    /// A `BYTE_ARRAY` decimal longer than its output integer.
    DecimalTooWide {
        /// The value's length in bytes.
        value_size: u32,
        /// The output integer's size: 16 or 32 bytes.
        value_size_max: u32,
    },
    /// A page has nulls and the output has no validity buffer for them.
    ValidityMissing,
    /// A 32-bit Arrow offsets buffer reached `i32::MAX` while decoding a repeated step.
    OffsetsBeyondLimit,
}

impl From<PageError> for DecodeError {
    fn from(error: PageError) -> Self {
        Self::Page(error)
    }
}

impl From<RleError> for DecodeError {
    fn from(error: RleError) -> Self {
        Self::Rle(error)
    }
}

impl From<DeltaError> for DecodeError {
    fn from(error: DeltaError) -> Self {
        Self::Delta(error)
    }
}

impl From<DeltaByteArrayError> for DecodeError {
    fn from(error: DeltaByteArrayError) -> Self {
        Self::DeltaByteArray(error)
    }
}

impl From<DeltaValuesError> for DecodeError {
    fn from(error: DeltaValuesError) -> Self {
        match error {
            DeltaValuesError::Delta(error) => Self::Delta(error),
            DeltaValuesError::ByteArray(error) => Self::DeltaByteArray(error),
        }
    }
}

impl From<AlpError> for DecodeError {
    fn from(error: AlpError) -> Self {
        Self::Alp(error)
    }
}

impl DecodeError {
    /// Attaches the page's file `offset` to turn this internal error into a public
    /// [`ReadError`].
    pub(super) const fn into_read_error(self, offset: u64) -> ReadError {
        match self {
            Self::Page(source) => ReadError::Page { offset, source },
            Self::ValuesSize {
                values,
                expected,
                found,
            } => ReadError::ValuesSize {
                offset,
                values,
                expected,
                found,
            },
            Self::LevelsInvalid => ReadError::LevelsInvalid { offset },
            Self::Rle(source) => ReadError::Rle { offset, source },
            Self::Delta(source) => ReadError::Delta { offset, source },
            Self::DeltaByteArray(source) => ReadError::DeltaByteArray { offset, source },
            Self::Alp(source) => ReadError::Alp { offset, source },
            Self::InvalidUtf8 => ReadError::InvalidUtf8 { offset },
            Self::DecimalTooWide {
                value_size,
                value_size_max,
            } => ReadError::DecimalTooWide {
                offset,
                value_size,
                value_size_max,
            },
            Self::ValidityMissing => ReadError::ValidityMissing,
            Self::OffsetsBeyondLimit => ReadError::OffsetsBeyondLimit,
        }
    }
}

// Returned along page decode paths; keep it no larger than `PageError`.
const _: () = assert!(size_of::<DecodeError>() <= 24);
