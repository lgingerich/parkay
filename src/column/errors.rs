//! Errors of reading a column chunk.

use std::fmt;

use thiserror::Error;

use crate::kernel::{AlpError, DeltaByteArrayError, DeltaError, RleError};
use crate::metadata::{CompressionCodec, Encoding, LogicalType, PhysicalType};
use crate::page::PageError;

/// Something a column chunk uses that Parkay does not read yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Unsupported {
    /// A column inside a repeated or nested optional group.
    Nested,
    /// A physical type.
    PhysicalType(PhysicalType),
    /// A logical type of a physical type that is read, whose values need a conversion
    /// Parkay does not make: a decimal whose precision is outside `1..=76`, which no
    /// Arrow decimal holds, or one in a `FIXED_LEN_BYTE_ARRAY` wider than the integer its
    /// precision converts it to.
    LogicalType(LogicalType),
    /// A compression codec.
    Codec(CompressionCodec),
    /// An encoding of a page's values or levels.
    Encoding(Encoding),
}

impl fmt::Display for Unsupported {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Nested => f.write_str("a nested column"),
            Self::PhysicalType(physical_type) => write!(f, "the physical type {physical_type:?}"),
            Self::LogicalType(logical_type) => write!(f, "the logical type {logical_type:?}"),
            Self::Codec(codec) => write!(f, "the codec {codec:?}"),
            Self::Encoding(encoding) => write!(f, "the encoding {encoding:?}"),
        }
    }
}

/// Why a column chunk cannot be read at all, known before any of its bytes are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum ChunkError {
    /// The schema node given is a group, which has no column chunks.
    #[error("the schema node is a group, not a column")]
    NotAColumn,
    /// The column or the chunk uses something Parkay does not read yet.
    #[error("{0} is not supported")]
    Unsupported(Unsupported),
}

/// What went wrong reading a column chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum ReadError {
    /// A page is malformed, or its header claims something its chunk does not allow.
    #[error("the page at byte {offset} of the file: {source}")]
    Page {
        /// Offset in the file of the page's header.
        offset: u64,
        /// What is wrong with the page.
        source: PageError,
    },
    /// A page's RLE/bit-packed hybrid stream is malformed: its levels, its dictionary
    /// indices, or its `RLE` `BOOLEAN` values.
    #[error("the page at byte {offset} of the file: {source}")]
    Rle {
        /// Offset in the file of the page's header.
        offset: u64,
        /// What is wrong with the RLE stream.
        source: RleError,
    },
    /// A page's `DELTA_BINARY_PACKED` stream is malformed, or its count of values
    /// disagrees with the page's: its values', or the lengths of its
    /// `DELTA_LENGTH_BYTE_ARRAY` or `DELTA_BYTE_ARRAY` values.
    #[error("the page at byte {offset} of the file: {source}")]
    Delta {
        /// Offset in the file of the page's header.
        offset: u64,
        /// What is wrong with the stream.
        source: DeltaError,
    },
    /// A page's `DELTA_LENGTH_BYTE_ARRAY` or `DELTA_BYTE_ARRAY` values disagree with
    /// their lengths: a length is negative or out of range, or the values end before
    /// their lengths do.
    #[error("the page at byte {offset} of the file: {source}")]
    DeltaByteArray {
        /// Offset in the file of the page's header.
        offset: u64,
        /// What is wrong with the values.
        source: DeltaByteArrayError,
    },
    /// A page's `ALP` values section is malformed, or its element count disagrees with
    /// the page's.
    #[error("the page at byte {offset} of the file: {source}")]
    Alp {
        /// Offset in the file of the page's header.
        offset: u64,
        /// What is wrong with the ALP values section.
        source: AlpError,
    },
    /// A `BYTE_ARRAY` page contains invalid UTF-8 when
    /// [`ReadOptions::validate_utf8`](super::ReadOptions::validate_utf8) is enabled.
    #[error("the page at byte {offset} of the file contains invalid UTF-8")]
    InvalidUtf8 {
        /// Offset in the file of the page's header.
        offset: u64,
    },
    /// A `BYTE_ARRAY` decimal is longer than the integer its column's precision converts
    /// it to (16 bytes up to 38 digits, 32 up to 76), so it does not fit.
    #[error(
        "the page at byte {offset} of the file holds a decimal of {value_size} bytes, \
         wider than its {value_size_max}-byte integer"
    )]
    DecimalTooWide {
        /// Offset in the file of the page's header.
        offset: u64,
        /// The value's length in bytes.
        value_size: u32,
        /// The longest value the column's integer holds.
        value_size_max: u32,
    },
    /// A page uses something Parkay does not read yet.
    #[error("the page at byte {offset} of the file uses {feature}, which is not supported")]
    Unsupported {
        /// Offset in the file of the page's header.
        offset: u64,
        /// What is not supported.
        feature: Unsupported,
    },
    /// The chunk's pages end before they have held every value its footer counts.
    #[error("the column chunk ends with {left} of its values missing")]
    ValuesMissing {
        /// Values the chunk still owed.
        left: u64,
    },
    /// The output's values buffer cannot hold the rows asked for.
    #[error("the values buffer holds {found} bytes, and the rows asked for need {needed}")]
    OutputTooSmall {
        /// Bytes the buffer must hold for the rows already in it and the rows asked for.
        needed: u64,
        /// Bytes the buffer holds.
        found: u64,
    },
    /// The column's values are variable-width
    /// ([`ValuesLayout::Variable`](super::ValuesLayout::Variable)) and no offsets buffer
    /// was passed in [`ColumnOutput`](super::ColumnOutput).
    #[error("a variable-width column requires an offsets buffer")]
    OffsetsMissing,
    /// The output's offsets buffer cannot hold the rows asked for.
    #[error("the offsets buffer holds {found} bytes, and the rows asked for need {needed}")]
    OffsetsTooSmall {
        /// Bytes the offsets buffer must hold for the rows already in it and the rows
        /// asked for (`(rows + 1) * 4`).
        needed: u64,
        /// Bytes the offsets buffer holds.
        found: u64,
    },
    /// The column is nullable and no validity buffer was passed in
    /// [`ColumnOutput`](super::ColumnOutput).
    #[error("a nullable column requires a validity buffer")]
    ValidityMissing,
    /// The output's validity buffer cannot hold the rows asked for.
    #[error("the validity buffer holds {found} bytes, and the rows asked for need {needed}")]
    ValidityTooSmall {
        /// Bytes the validity buffer must hold for the rows already in it and the rows
        /// asked for (`rows.div_ceil(8)`).
        needed: u64,
        /// Bytes the validity buffer holds.
        found: u64,
    },
    /// [`ColumnReader::read_dictionary`](super::ColumnReader::read_dictionary) was called
    /// on a chunk that is not being read as dictionary codes.
    #[error("dictionary codes are not active for this column chunk")]
    DictionaryCodesNotActive,
    /// [`ColumnReader::read`](super::ColumnReader::read) was called in dictionary-codes
    /// mode before [`ColumnReader::read_dictionary`](super::ColumnReader::read_dictionary)
    /// finished reading the dictionary page.
    #[error("the chunk's dictionary must be read with read_dictionary before reading codes")]
    DictionaryNotRead,
}

/// Internal error from decoding or preparing a data page, before attaching the page's
/// file offset to form a [`ReadError`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PageDecodeError {
    /// Page framing, decompression, or value-size mismatch.
    Page(PageError),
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
        value_size: u32,
        value_size_max: u32,
    },
    /// A page has nulls and the output has no validity buffer for them.
    ValidityMissing,
}

impl From<PageError> for PageDecodeError {
    fn from(error: PageError) -> Self {
        Self::Page(error)
    }
}

impl From<RleError> for PageDecodeError {
    fn from(error: RleError) -> Self {
        Self::Rle(error)
    }
}

impl From<DeltaError> for PageDecodeError {
    fn from(error: DeltaError) -> Self {
        Self::Delta(error)
    }
}

impl From<AlpError> for PageDecodeError {
    fn from(error: AlpError) -> Self {
        Self::Alp(error)
    }
}

impl From<DeltaByteArrayError> for PageDecodeError {
    /// A malformed length stream is reported as any `DELTA_BINARY_PACKED` stream is, and
    /// a decimal too wide as a PLAIN one is.
    fn from(error: DeltaByteArrayError) -> Self {
        match error {
            DeltaByteArrayError::Lengths(source) => Self::Delta(source),
            DeltaByteArrayError::DecimalTooWide {
                value_size,
                value_size_max,
            } => Self::DecimalTooWide {
                value_size,
                value_size_max,
            },
            DeltaByteArrayError::LengthCounts { .. }
            | DeltaByteArrayError::NegativeLength { .. }
            | DeltaByteArrayError::PrefixTooLong { .. }
            | DeltaByteArrayError::FixedValueSize { .. }
            | DeltaByteArrayError::Truncated => Self::DeltaByteArray(error),
        }
    }
}

impl PageDecodeError {
    /// Attaches the page's file `offset` to turn this internal error into a public
    /// [`ReadError`].
    pub(super) const fn into_read_error(self, offset: u64) -> ReadError {
        match self {
            Self::Page(source) => ReadError::Page { offset, source },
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
        }
    }
}

// Returned along page decode paths; keep it no larger than `PageError`.
const _: () = assert!(size_of::<PageDecodeError>() <= 24);
