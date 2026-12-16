//! Page framing, header validation, checksum, and decompression errors.

use std::fmt;

use thiserror::Error;

#[cfg(feature = "encryption")]
use super::CryptoError;
use crate::thrift::ThriftError;
use crate::types::CompressionCodec;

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

/// What is wrong with a page's framing, header, checksum, or compression.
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
    /// The page header exceeds [`Limits::page_header_size_max`](crate::Limits::page_header_size_max).
    #[error("the page header exceeds the limit of {limit} bytes")]
    HeaderTooLarge {
        /// The limit that was exceeded.
        limit: u32,
    },
    /// The page is larger than [`Limits::page_size_max`](crate::Limits::page_size_max).
    #[error("a page of {size} bytes once decompressed exceeds the limit of {limit}")]
    PageTooLarge {
        /// The decompressed size the header gives (or the body slice length).
        size: u64,
        /// The limit that was exceeded.
        limit: u32,
    },
    /// The page's compressed bytes exceed
    /// [`Limits::compressed_page_size_max`](crate::Limits::compressed_page_size_max).
    #[error("a compressed page of {size} bytes exceeds the limit of {limit}")]
    CompressedPageTooLarge {
        /// The compressed size the header gives.
        size: u32,
        /// The limit that was exceeded.
        limit: u32,
    },
    /// An uncompressed page gives different stored and decompressed sizes.
    #[error("an uncompressed page gives {compressed} bytes stored and {uncompressed} decompressed")]
    SizesDiffer {
        /// The size in the file.
        compressed: u32,
        /// The size once decompressed.
        uncompressed: u32,
    },
    /// A version 2 data page's value, null, or row counts are inconsistent (more nulls or
    /// rows than values, or values with zero rows).
    #[error(
        "a version 2 data page has inconsistent counts ({value_count} values, \
         {null_count} nulls, {row_count} rows)"
    )]
    InvalidCounts {
        /// Values the header gives.
        value_count: u32,
        /// Nulls the header gives.
        null_count: u32,
        /// Rows the header gives.
        row_count: u32,
    },
    /// The page's CRC-32 checksum does not match the one in its header.
    #[error("the page's checksum is {found:#010x}, and its header gives {expected:#010x}")]
    Checksum {
        /// The checksum the header gives.
        expected: u32,
        /// The checksum computed from the page's stored bytes.
        found: u32,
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
    /// A version 1 data page's definition-levels section (its 4-byte length prefix or its
    /// `BIT_PACKED` level bytes) does not fit inside the decompressed page body.
    #[error("the page's levels section needs {needed} bytes, and the page body holds {found}")]
    LevelsTruncated {
        /// Bytes the levels section needs (including any 4-byte length prefix).
        needed: u64,
        /// Bytes the decompressed page body holds.
        found: u32,
    },
    /// Decrypting an encrypted page header or body failed.
    #[cfg(feature = "encryption")]
    #[error(transparent)]
    Crypto(#[from] CryptoError),
}

// Returned once per page. Keep it from growing unnoticed.
const _: () = assert!(size_of::<PageError>() <= 24);
