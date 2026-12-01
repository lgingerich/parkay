//! Errors of page framing.

use std::fmt;

use thiserror::Error;

use crate::metadata::{CompressionCodec, Encoding};
use crate::thrift::ThriftError;

/// The page header structure an error concerns, named as in `parquet.thrift`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageStructure {
    /// The `PageHeader` in front of every page.
    PageHeader,
    /// The `DataPageHeader` of a version 1 data page.
    DataPageHeader,
    /// The `DataPageHeaderV2` of a version 2 data page.
    DataPageHeaderV2,
    /// The `DictionaryPageHeader` of a dictionary page.
    DictionaryPageHeader,
}

impl fmt::Display for PageStructure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::PageHeader => "PageHeader",
            Self::DataPageHeader => "DataPageHeader",
            Self::DataPageHeaderV2 => "DataPageHeaderV2",
            Self::DictionaryPageHeader => "DictionaryPageHeader",
        })
    }
}

/// What is wrong with a page.
///
/// Every offset is a byte offset from the start of the page's header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum PageError {
    /// The page header is not well-formed Thrift.
    #[error(transparent)]
    Thrift(#[from] ThriftError),
    /// A required field is absent, or is present with a wire type it cannot have.
    #[error("{structure} has no field {field}, which is required")]
    MissingField {
        /// The structure that lacks the field.
        structure: PageStructure,
        /// The field's id in `parquet.thrift`.
        field: u8,
    },
    /// A field id appears twice in one structure.
    #[error("{structure} repeats field {field} at byte {offset}")]
    DuplicateField {
        /// The structure holding the field.
        structure: PageStructure,
        /// The field's id in `parquet.thrift`.
        field: u8,
        /// Offset of the second occurrence's value.
        offset: u32,
    },
    /// A field holds a value the format does not allow, such as a negative size or an
    /// enumeration value that does not exist.
    #[error("{structure} field {field} holds an invalid value at byte {offset}")]
    InvalidValue {
        /// The structure holding the field.
        structure: PageStructure,
        /// The field's id in `parquet.thrift`.
        field: u8,
        /// Offset of the value.
        offset: u32,
    },
    /// The header names a page type but does not hold that type's own header.
    #[error("the page header has no {structure} for its page type")]
    MissingTypeHeader {
        /// The header the page type calls for.
        structure: PageStructure,
    },
    /// The page's bytes, as its header sizes them, run past the end of the column
    /// chunk.
    #[error("a page of {size} bytes runs past the end of its column chunk")]
    PastChunkEnd {
        /// The size the header gives for the page's bytes in the file.
        size: u32,
    },
    /// The column chunk ends inside a page header.
    #[error("the column chunk ends inside a page header")]
    HeaderTruncated,
    /// The page is larger than [`Limits::page_size_max`](crate::Limits::page_size_max).
    #[error("a page of {size} bytes once decompressed exceeds the limit of {limit}")]
    PageTooLarge {
        /// The decompressed size the header gives.
        size: u32,
        /// The limit that was exceeded.
        limit: u32,
    },
    /// The page's CRC-32 checksum does not match the one in its header.
    #[error("the page's checksum is {found:#010x}, and its header gives {expected:#010x}")]
    Checksum {
        /// The checksum the header gives.
        expected: u32,
        /// The checksum computed from the page's stored bytes.
        found: u32,
    },
    /// The page holds more values than its column chunk has left.
    #[error("a page of {found} values follows a column chunk with {left} left")]
    ValueCount {
        /// Values the page's header gives.
        found: u32,
        /// Values the chunk had left before the page.
        left: u64,
    },
    /// The page's values do not take the bytes their count and type call for.
    #[error("{values} values take {expected} bytes, and the page holds {found}")]
    ValuesSize {
        /// Values the page's header gives.
        values: u32,
        /// Bytes those values take.
        expected: u64,
        /// Bytes the page holds for them.
        found: u32,
    },
    /// The page's two sizes differ although the column chunk is not compressed.
    #[error("an uncompressed page gives {compressed} bytes stored and {uncompressed} decompressed")]
    SizesDiffer {
        /// The size in the file.
        compressed: u32,
        /// The size once decompressed.
        uncompressed: u32,
    },
    /// The page's bytes are not well-formed for the chunk's codec.
    #[error("the page's bytes do not decompress as {codec:?}")]
    Decompression {
        /// The codec the chunk's pages are compressed with.
        codec: CompressionCodec,
    },
    /// The page decompresses to another size than its header gives.
    #[error("the page decompresses to {found} bytes, and its header gives {expected}")]
    DecompressedSize {
        /// The decompressed size the header gives.
        expected: u32,
        /// The size the compressed bytes state for themselves.
        found: u64,
    },
    /// A data page's level byte lengths, null count, or row count do not fit the page or
    /// the column.
    #[error("a data page's levels or counts do not fit the page")]
    LevelsInvalid,
    /// A dictionary-encoded data page (or `read_dictionary`) appeared without a preceding
    /// dictionary page.
    #[error("a dictionary-encoded data page appeared without a dictionary page")]
    DictionaryMissing,
    /// A dictionary page appeared after a dictionary or data page in the same chunk, or
    /// in a chunk of values that have no dictionary (`BOOLEAN`).
    #[error("a dictionary page appeared where the column chunk allows none")]
    UnexpectedDictionary,
    /// A data page that is not dictionary-encoded appeared in a chunk being read as
    /// dictionary codes.
    #[error(
        "a data page that is not dictionary-encoded appeared in a chunk read as dictionary \
         codes"
    )]
    DictionaryFallback,
    /// A data page's values are in an encoding the format does not allow for the column's
    /// physical type, such as `BYTE_STREAM_SPLIT` values in a `BOOLEAN` column.
    #[error(
        "a data page's values are in the encoding {encoding:?}, which the column's physical \
         type does not allow"
    )]
    EncodingNotAllowed {
        /// The encoding the page's header gives.
        encoding: Encoding,
    },
}

// Returned once per page. Keep it from growing unnoticed.
const _: () = assert!(size_of::<PageError>() <= 24);
