//! Page index and Bloom filter decoding errors.

use std::fmt;

use thiserror::Error;

#[cfg(feature = "encryption")]
use super::CryptoError;
use crate::thrift::ThriftError;

/// The page index or Bloom filter structure an error concerns, named as in
/// `parquet.thrift`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexStructure {
    /// An `OffsetIndex` listing page locations for a column chunk.
    OffsetIndex,
    /// A `PageLocation` entry inside an `OffsetIndex`.
    PageLocation,
    /// A `ColumnIndex` listing per-page null flags and min/max bounds.
    ColumnIndex,
    /// A `BloomFilterHeader` preceding a Bloom filter bitset.
    BloomFilterHeader,
}

impl fmt::Display for IndexStructure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::OffsetIndex => "OffsetIndex",
            Self::PageLocation => "PageLocation",
            Self::ColumnIndex => "ColumnIndex",
            Self::BloomFilterHeader => "BloomFilterHeader",
        })
    }
}

/// What is wrong with a serialized `OffsetIndex`, `ColumnIndex`, or Bloom filter.
///
/// Every offset is a byte offset from the start of the decoded payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum IndexError {
    /// The payload is not well-formed Thrift.
    #[error(transparent)]
    Thrift(#[from] ThriftError),
    /// The payload exceeds the configured size limit in [`Limits`](crate::Limits).
    #[error("index payload of {size} bytes exceeds the limit of {limit}")]
    TooLarge {
        /// Size of the input payload in bytes.
        size: u64,
        /// The limit that was exceeded.
        limit: u32,
    },
    /// A required field is absent, or is present with a wire type it cannot have.
    #[error("{structure} has no field {field}, which is required")]
    MissingField {
        /// The structure that lacks the field.
        structure: IndexStructure,
        /// The field's id in `parquet.thrift`.
        field: u8,
    },
    /// A field id appears twice in one structure.
    #[error("{structure} repeats field {field} at byte {offset}")]
    DuplicateField {
        /// The structure holding the field.
        structure: IndexStructure,
        /// The field's id in `parquet.thrift`.
        field: u8,
        /// Offset of the second occurrence's value.
        offset: u32,
    },
    /// A field holds a value the format does not allow, such as a negative count,
    /// non-monotonic offset or row index, or an unrecognized enumeration value.
    #[error("{structure} field {field} holds an invalid value at byte {offset}")]
    InvalidValue {
        /// The structure holding the field.
        structure: IndexStructure,
        /// The field's id in `parquet.thrift`.
        field: u8,
        /// Offset of the invalid value.
        offset: u32,
    },
    /// A parallel list field has a different length than the primary list in the same
    /// structure.
    #[error("{structure} field {field} has {found} entries, expected {expected}")]
    LengthMismatch {
        /// The structure holding the field.
        structure: IndexStructure,
        /// The field's id in `parquet.thrift`.
        field: u8,
        /// Expected number of entries.
        expected: u32,
        /// Actual number of entries decoded.
        found: u32,
    },
    /// A field holds a valid format value that Parkay does not support.
    #[error("{structure} field {field} holds an unsupported value at byte {offset}")]
    Unsupported {
        /// The structure holding the field.
        structure: IndexStructure,
        /// The field's id in `parquet.thrift`.
        field: u8,
        /// Offset of the unsupported value.
        offset: u32,
    },
    /// The payload ended before the full structure or bitset could be read.
    #[error("index payload truncated: expected {expected} bytes, found {found}")]
    Truncated {
        /// Total byte length required.
        expected: u32,
        /// Actual byte length available.
        found: u32,
    },
    /// A `ColumnIndex` and `OffsetIndex` passed together describe different page counts.
    #[error(
        "page count mismatch: ColumnIndex has {column_index} pages, OffsetIndex has {offset_index}"
    )]
    PageCountMismatch {
        /// Number of pages reported by `ColumnIndex`.
        column_index: u32,
        /// Number of pages reported by `OffsetIndex`.
        offset_index: u32,
    },
    /// Decrypting an encrypted page index or Bloom filter failed.
    #[cfg(feature = "encryption")]
    #[error(transparent)]
    Crypto(#[from] CryptoError),
}

// Returned once per index payload. Keep it from growing unnoticed.
const _: () = assert!(size_of::<IndexError>() <= 24);
