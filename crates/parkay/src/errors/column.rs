//! Column chunk and page reading errors.

use std::fmt;

use thiserror::Error;

use super::encoding::{AlpError, DeltaByteArrayError, DeltaError, FrseError, RleError};
use super::page::PageError;
use crate::types::{CompressionCodec, Encoding, LogicalType, PhysicalType};

/// Something a column chunk uses that Parkay does not read yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ColumnUnsupported {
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
    /// Predicate filtering on a repeated column (`repetition_level_max > 0`).
    RepeatedFilter,
    /// Predicate filtering on a column read in dictionary-codes mode.
    DictionaryCodesFilter,
}

impl fmt::Display for ColumnUnsupported {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PhysicalType(physical_type) => write!(f, "the physical type {physical_type:?}"),
            Self::LogicalType(logical_type) => write!(f, "the logical type {logical_type:?}"),
            Self::Codec(codec) => write!(f, "the codec {codec:?}"),
            Self::Encoding(encoding) => write!(f, "the encoding {encoding:?}"),
            Self::RepeatedFilter => write!(f, "predicate filtering on a repeated column"),
            Self::DictionaryCodesFilter => {
                write!(f, "predicate filtering in dictionary-codes mode")
            }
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
    Unsupported(ColumnUnsupported),
}

/// What went wrong framing, validating, or decoding one page of a column chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum PageReadError {
    /// A page's framing, header, checksum, or decompression failed.
    #[error(transparent)]
    Framing(#[from] PageError),
    /// A page holds more values than its column chunk has left.
    #[error("a page of {found} values follows a column chunk with {left} left")]
    ValueCount {
        /// Values the page's header gives.
        found: u32,
        /// Values the chunk had left before the page.
        left: u64,
    },
    /// A page's values do not take the bytes their count and type call for.
    #[error("{values} values take {expected} bytes, and the page holds {found}")]
    ValuesSize {
        /// Values the page's header gives.
        values: u32,
        /// Bytes those values take.
        expected: u64,
        /// Bytes the page holds for them.
        found: u32,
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
        "a data page that is not dictionary-encoded appeared in a chunk read as dictionary codes"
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
    /// A page's RLE/bit-packed hybrid stream is malformed: its levels, its dictionary
    /// indices, or its `RLE` `BOOLEAN` values.
    #[error(transparent)]
    Rle(#[from] RleError),
    /// A page's `DELTA_BINARY_PACKED` stream is malformed, or its count of values
    /// disagrees with the page's: its values', or the lengths of its
    /// `DELTA_LENGTH_BYTE_ARRAY` or `DELTA_BYTE_ARRAY` values.
    #[error(transparent)]
    Delta(#[from] DeltaError),
    /// A page's `DELTA_LENGTH_BYTE_ARRAY` or `DELTA_BYTE_ARRAY` values disagree with
    /// their lengths: a length is negative or out of range, or the values end before
    /// their lengths do.
    #[error(transparent)]
    DeltaByteArray(#[from] DeltaByteArrayError),
    /// A page's `ALP` values section is malformed, or its element count disagrees with
    /// the page's.
    #[error(transparent)]
    Alp(#[from] AlpError),
    /// A page's `FRSE` values section is malformed, or its row count disagrees with the
    /// page's.
    #[error(transparent)]
    Frse(#[from] FrseError),
    /// A `BYTE_ARRAY` page contains invalid UTF-8 when
    /// [`ReadOptions::validate_utf8`](crate::read::column::ReadOptions::validate_utf8) is enabled.
    #[error("contains invalid UTF-8")]
    InvalidUtf8,
    /// A `BYTE_ARRAY` decimal is longer than the integer its column's precision converts
    /// it to (16 bytes up to 38 digits, 32 up to 76), so it does not fit.
    #[error("holds a decimal of {value_size} bytes, wider than its {value_size_max}-byte integer")]
    DecimalTooWide {
        /// The value's length in bytes.
        value_size: u32,
        /// The longest value the column's integer holds.
        value_size_max: u32,
    },
    /// A dictionary page's decoded storage exceeds the limit derived from
    /// [`Limits::page_size_max`](crate::Limits::page_size_max) or overflows addressable
    /// memory.
    #[error("a dictionary of {size} decoded bytes exceeds the limit of {limit}")]
    DictionaryTooLarge {
        /// The decoded dictionary storage size in bytes (or `u64::MAX` on overflow).
        size: u64,
        /// The limit that was exceeded.
        limit: u64,
    },
    /// A page uses something Parkay does not read yet.
    #[error("uses {0}, which is not supported")]
    Unsupported(ColumnUnsupported),
}

// Returned along page decode paths; keep it compact so `Result<T, PageReadError>` stays
// in registers.
const _: () = assert!(size_of::<PageReadError>() <= 24);

/// What went wrong reading a column chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum ReadError {
    /// A page failed to frame, validate, or decode.
    #[error("the page at byte {offset} of the file: {source}")]
    Page {
        /// Offset in the file of the page's header.
        offset: u64,
        /// What is wrong with the page.
        source: PageReadError,
    },
    /// The chunk's pages end before they have held every value its footer counts.
    #[error("the column chunk ends with {left} of its values missing")]
    ValuesMissing {
        /// Values the chunk still owed.
        left: u64,
    },
    /// The output would hold more rows than [`ColumnOutput::row_count`](crate::read::column::ColumnOutput::row_count),
    /// a `u32`, counts.
    #[error("the output would hold {rows} rows, past the {} it counts", u32::MAX)]
    RowsBeyondLimit {
        /// The rows already in the output and the rows asked for.
        rows: u64,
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
    /// ([`ValuesLayout::Variable`](crate::read::column::ValuesLayout::Variable)) and no offsets
    /// buffer was passed in [`ColumnOutput`](crate::read::column::ColumnOutput).
    #[error("a variable-width column requires an offsets buffer")]
    OffsetsMissing,
    /// The output already holds more value bytes than an Arrow offset (`i32`) reaches, so
    /// a variable-width column's rows cannot be added to it: it was filled by reads of a
    /// fixed-width column.
    #[error(
        "the output holds {values_size} value bytes, past the {} an offset reaches",
        i32::MAX
    )]
    ValuesBeyondOffsets {
        /// Value bytes the output holds.
        values_size: u64,
    },
    /// A 32-bit Arrow offsets buffer reached `i32::MAX` (an ancestor list's child count,
    /// or a repeated variable-width column's value bytes inside an open row).
    #[error("a 32-bit offsets buffer reached the {} limit", i32::MAX)]
    OffsetsBeyondLimit,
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
    /// [`ColumnOutput`](crate::read::column::ColumnOutput).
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
    /// An [`AncestorOutput`](crate::read::column::AncestorOutput) buffer indexed by rows cannot
    /// hold the rows asked for.
    #[error("ancestor buffer {index} holds {found} bytes, and the rows asked for need {needed}")]
    AncestorTooSmall {
        /// Index of the entry in the caller's ancestor slice, which has no bound.
        index: u64,
        /// Bytes the buffer must hold for the rows already in it and the rows asked for
        /// (`rows.div_ceil(8)` for a bitmap).
        needed: u64,
        /// Bytes the buffer holds.
        found: u64,
    },
    /// An [`AncestorOutput`](crate::read::column::AncestorOutput)'s levels are outside the
    /// chunk's: its node's depth is above the chunk's
    /// [`repetition_level_max`](crate::read::column::Chunk::repetition_level_max) (or, for
    /// offsets, is not that of a repeated field at all), or its threshold is `0` or above
    /// the chunk's [`definition_level_max`](crate::read::column::Chunk::definition_level_max).
    /// The node is not an ancestor of the column read.
    #[error(
        "ancestor buffer {index} (depth {depth}, threshold {threshold}) is outside the \
         column chunk's levels"
    )]
    InvalidAncestor {
        /// Index of the entry in the caller's ancestor slice, which has no bound.
        index: u64,
        /// The repeated fields on the node's path, itself included; `0` for an offsets
        /// buffer of a node that is not repeated.
        depth: u8,
        /// The node's definition level.
        threshold: u8,
    },
    /// [`ColumnReader::read_dictionary`](crate::read::column::ColumnReader::read_dictionary) was
    /// called on a chunk that is not being read as dictionary codes.
    #[error("dictionary codes are not active for this column chunk")]
    DictionaryCodesNotActive,
    /// [`ColumnReader::read`](crate::read::column::ColumnReader::read) was called in
    /// dictionary-codes mode before
    /// [`ColumnReader::read_dictionary`](crate::read::column::ColumnReader::read_dictionary)
    /// finished reading the dictionary page.
    #[error("the chunk's dictionary must be read with read_dictionary before reading codes")]
    DictionaryNotRead,
    /// A [`RowSelection`](crate::read::column::RowSelection) or
    /// [`RowSelectionMut`](crate::read::column::RowSelectionMut) buffer cannot hold the row
    /// count asked for.
    #[error("the selection buffer holds {found} bytes, and the rows asked for need {needed}")]
    SelectionTooSmall {
        /// Bytes the selection buffer must hold (`row_count.div_ceil(8)`).
        needed: u64,
        /// Bytes the selection buffer holds.
        found: u64,
    },
    /// Two row selections combined with
    /// [`RowSelectionMut::and_in_place`](crate::read::column::RowSelectionMut::and_in_place)
    /// cover different numbers of rows.
    #[error("selection row counts do not match: left has {left}, right has {right}")]
    SelectionLengthMismatch {
        /// Rows in the destination selection.
        left: u32,
        /// Rows in the other selection.
        right: u32,
    },
    /// A [`Predicate`](crate::read::pruning::Predicate) literal does not match the column's
    /// physical type or `FIXED_LEN_BYTE_ARRAY` byte length.
    #[error("predicate literal of type {found:?} does not match column type {expected:?}")]
    PredicateTypeMismatch {
        /// The column's Parquet physical type.
        expected: PhysicalType,
        /// The predicate literal's Parquet physical type.
        found: PhysicalType,
    },
    /// An [`OffsetIndex`](crate::index::OffsetIndex) page location falls outside the
    /// column chunk's byte range.
    #[error(
        "offset index page {page} at byte {offset} ({size} bytes) falls outside the column chunk"
    )]
    OffsetIndexOutOfChunk {
        /// Zero-based page index in the `OffsetIndex`.
        page: u32,
        /// Byte offset of the page in the file.
        offset: u64,
        /// Serialized size of the page in bytes.
        size: u32,
    },
    /// An [`OffsetIndex`](crate::index::OffsetIndex) disagrees with the column chunk or
    /// a decoded page header's row count.
    #[error("offset index page {page} expects {expected_rows} rows, but found {found_rows}")]
    OffsetIndexMismatch {
        /// Zero-based page index in the `OffsetIndex`.
        page: u32,
        /// Row count stated by the `OffsetIndex`.
        expected_rows: u64,
        /// Row count found in the page header or column chunk.
        found_rows: u64,
    },
    /// The operation uses something Parkay does not support yet.
    #[error("{0} is not supported")]
    Unsupported(ColumnUnsupported),
}

impl ReadError {
    /// Attaches a page's file `offset` to a [`PageReadError`].
    #[inline]
    pub(crate) fn page(offset: u64, source: impl Into<PageReadError>) -> Self {
        Self::Page {
            offset,
            source: source.into(),
        }
    }
}
