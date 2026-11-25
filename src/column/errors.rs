//! Errors of reading a column chunk.

use std::fmt;

use thiserror::Error;

use crate::metadata::{CompressionCodec, Encoding, PhysicalType};
use crate::page::PageError;

/// Something a column chunk uses that Parkay does not read yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Unsupported {
    /// A column inside a repeated field.
    Nested,
    /// A column that can hold nulls.
    Nullable,
    /// A physical type.
    PhysicalType(PhysicalType),
    /// A compression codec.
    Codec(CompressionCodec),
    /// An encoding of a page's values.
    Encoding(Encoding),
    /// A dictionary page.
    DictionaryPage,
}

impl fmt::Display for Unsupported {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Nested => f.write_str("a column inside a repeated field"),
            Self::Nullable => f.write_str("a column that can hold nulls"),
            Self::PhysicalType(physical_type) => write!(f, "the physical type {physical_type:?}"),
            Self::Codec(codec) => write!(f, "the codec {codec:?}"),
            Self::Encoding(encoding) => write!(f, "the encoding {encoding:?}"),
            Self::DictionaryPage => f.write_str("a dictionary page"),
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
}
