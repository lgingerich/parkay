//! Layered error types across Parkay: Thrift wire, footer metadata, page framing,
//! encoding decoders, and column chunk reading.
//!
//! Every error type on a hot path is `Copy` and size-asserted so `Result<T, E>` stays in
//! registers. Subsystem modules re-export the errors relevant to their public APIs.

use std::fmt;

use thiserror::Error;

pub use crate::thrift::{ThriftError, VarintTarget};
use crate::types::{CompressionCodec, Encoding, LogicalType, PhysicalType};

// ---------------------------------------------------------------------------
// Metadata / footer errors
// ---------------------------------------------------------------------------

/// The footer structure an error concerns, named as in `parquet.thrift`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Structure {
    /// The top-level `FileMetaData`.
    FileMetaData,
    /// One `SchemaElement` of the schema.
    SchemaElement,
    /// A `LogicalType` annotation, or one of the structures inside it.
    LogicalType,
    /// One `RowGroup`.
    RowGroup,
    /// One `ColumnChunk`.
    ColumnChunk,
    /// The `ColumnMetaData` of a column chunk.
    ColumnMetaData,
    /// The `Statistics` of a column chunk.
    Statistics,
    /// One `PageEncodingStats` of a column chunk.
    PageEncodingStats,
    /// One `ColumnOrder`.
    ColumnOrder,
    /// One `KeyValue` pair.
    KeyValue,
}

impl fmt::Display for Structure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::FileMetaData => "FileMetaData",
            Self::SchemaElement => "SchemaElement",
            Self::LogicalType => "LogicalType",
            Self::RowGroup => "RowGroup",
            Self::ColumnChunk => "ColumnChunk",
            Self::ColumnMetaData => "ColumnMetaData",
            Self::Statistics => "Statistics",
            Self::PageEncodingStats => "PageEncodingStats",
            Self::ColumnOrder => "ColumnOrder",
            Self::KeyValue => "KeyValue",
        })
    }
}

/// Something a file's footer uses that Parkay does not support yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum FooterUnsupported {
    /// Encrypted columns, signalled by the footer or by a column chunk.
    Encryption,
    /// A column chunk whose data is in another file.
    ExternalFile,
}

impl fmt::Display for FooterUnsupported {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Encryption => "encryption",
            Self::ExternalFile => "a column chunk stored in another file",
        })
    }
}

/// Why a schema's list of elements does not form one tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchemaProblem {
    /// The schema has no elements, so it has no root.
    Empty,
    /// An element follows the end of the root's subtree.
    ExtraRoot,
    /// The list ends before a group has all the children it declares.
    ChildrenMissing,
    /// A field other than the root has no repetition.
    RepetitionMissing,
    /// A fixed-length byte array column has no length.
    LengthMissing,
}

impl fmt::Display for SchemaProblem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Empty => "it has no elements",
            Self::ExtraRoot => "an element follows the end of the root's subtree",
            Self::ChildrenMissing => "it ends before a group has all its children",
            Self::RepetitionMissing => "a field has no repetition",
            Self::LengthMissing => "a fixed-length column has no length",
        })
    }
}

/// What is wrong inside a footer.
///
/// Every offset is a byte offset within the footer. Add the footer's position in the
/// file, which [`OpenError::Footer`] and
/// [`Metadata::footer_offset`](crate::metadata::Metadata::footer_offset) give, for a
/// position in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum FooterError {
    /// The footer is not well-formed Thrift.
    #[error(transparent)]
    Thrift(#[from] ThriftError),
    /// A required field is absent, or is present with a wire type it cannot have.
    #[error("{structure} has no field {field}, which is required")]
    MissingField {
        /// The structure that lacks the field.
        structure: Structure,
        /// The field's id in `parquet.thrift`.
        field: u8,
    },
    /// A field id appears twice in one structure.
    #[error("{structure} repeats field {field} at byte {offset}")]
    DuplicateField {
        /// The structure holding the field.
        structure: Structure,
        /// The field's id in `parquet.thrift`.
        field: u8,
        /// Offset of the second occurrence's value.
        offset: u32,
    },
    /// A field holds a value the format does not allow, such as a negative count or an
    /// enumeration value that does not exist.
    #[error("{structure} field {field} holds an invalid value at byte {offset}")]
    InvalidValue {
        /// The structure holding the field.
        structure: Structure,
        /// The field's id in `parquet.thrift`.
        field: u8,
        /// Offset of the value.
        offset: u32,
    },
    /// A string is not valid UTF-8.
    #[error("{structure} field {field} is not valid UTF-8 at byte {offset}")]
    InvalidUtf8 {
        /// The structure holding the field.
        structure: Structure,
        /// The field's id in `parquet.thrift`.
        field: u8,
        /// Offset of the string's length prefix.
        offset: u32,
    },
    /// The file uses something Parkay does not support.
    #[error("{feature} is not supported (byte {offset})")]
    Unsupported {
        /// What is not supported.
        feature: FooterUnsupported,
        /// Offset of the field that signals it.
        offset: u32,
    },
    /// The schema nests deeper than [`Limits::schema_depth_max`](crate::Limits).
    #[error("the schema nests deeper than the limit of {limit} levels at element {element}")]
    SchemaTooDeep {
        /// Index of the first element past the limit.
        element: u32,
        /// The limit that was exceeded.
        limit: u8,
    },
    /// The schema's elements do not form one tree.
    #[error("the schema is not a tree: {problem} (element {element})")]
    Schema {
        /// What is wrong.
        problem: SchemaProblem,
        /// Index of the element where it was found.
        element: u32,
    },
    /// A row group does not have one column chunk per leaf column of the schema.
    #[error("row group {row_group} has {found} column chunks, not {expected}")]
    ColumnCount {
        /// Index of the row group.
        row_group: u32,
        /// Column chunks the row group lists.
        found: u32,
        /// Column chunks it must list: the schema's leaf columns, or what the first row
        /// group lists.
        expected: u32,
    },
    /// The footer does not list one column order per leaf column of the schema.
    #[error("the footer lists {found} column orders for {expected} columns")]
    ColumnOrderCount {
        /// Column orders the footer lists.
        found: u32,
        /// Leaf columns in the schema.
        expected: u32,
    },
}

// The decoders that return this run once per column chunk. Keep it from growing
// unnoticed, as the Thrift error is kept.
const _: () = assert!(size_of::<FooterError>() == 16);
const _: () = assert!(size_of::<Result<(), FooterError>>() == 16);

/// Why a file could not be opened.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum OpenError {
    /// The file is smaller than the eight bytes every Parquet file ends with.
    #[error("a file of {file_size} bytes is too small to be a Parquet file")]
    FileTooSmall {
        /// The file's size as the caller gave it.
        file_size: u64,
    },
    /// The caller supplied more bytes than it says the file has. This is what a file
    /// replaced between two requests looks like.
    #[error("the tail holds {tail_size} bytes, more than the file's {file_size}")]
    TailLongerThanFile {
        /// Bytes in the supplied tail.
        tail_size: u64,
        /// The file's size as the caller gave it.
        file_size: u64,
    },
    /// The file does not end with the Parquet magic bytes.
    #[error("the file does not end with the Parquet magic bytes; it ends with {found:?}")]
    NotParquet {
        /// The file's last four bytes.
        found: [u8; 4],
    },
    /// The footer itself is encrypted, which Parkay does not support yet.
    #[error("the footer is encrypted, which is not supported")]
    EncryptedFooter,
    /// The footer is larger than [`Limits::footer_size_max`](crate::Limits).
    #[error("the footer is {footer_size} bytes, more than the limit of {limit}")]
    FooterTooLarge {
        /// The footer's size as the file states it.
        footer_size: u32,
        /// The limit that was exceeded.
        limit: u32,
    },
    /// The footer's stated size does not fit in the file.
    #[error("a footer of {footer_size} bytes does not fit in a file of {file_size} bytes")]
    FooterLongerThanFile {
        /// The footer's size as the file states it.
        footer_size: u32,
        /// The file's size as the caller gave it.
        file_size: u64,
    },
    /// The footer's contents are wrong.
    #[error("in the footer, which starts at byte {footer_offset} of the file: {source}")]
    Footer {
        /// Where the footer starts in the file.
        footer_offset: u64,
        /// What is wrong, by byte offset within the footer.
        #[source]
        source: FooterError,
    },
}

/// Why column-chunk facts could not be extracted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum ExtractError {
    /// The request names row groups the file does not have.
    #[error("row groups {start}..{end} are not all among the file's {count}")]
    RowGroups {
        /// First row group requested.
        start: u32,
        /// One past the last row group requested.
        end: u32,
        /// Row groups in the file.
        count: u32,
    },
    /// The request names a column the file does not have.
    #[error("column {column} is not among the file's {count}")]
    Column {
        /// The column requested.
        column: u32,
        /// Leaf columns in the file.
        count: u32,
    },
    /// One column chunk's metadata is wrong. Chunks that were not requested are not
    /// looked at, so they cannot cause this.
    #[error("row group {row_group}, column {column}: {source}")]
    ColumnChunk {
        /// Index of the row group in the file.
        row_group: u32,
        /// Index of the leaf column in the file.
        column: u32,
        /// What is wrong, by byte offset within the footer.
        #[source]
        source: FooterError,
    },
}

// ---------------------------------------------------------------------------
// Page framing, checksum, and decompression errors
// ---------------------------------------------------------------------------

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
}

// Returned once per page. Keep it from growing unnoticed.
const _: () = assert!(size_of::<PageError>() <= 24);

// ---------------------------------------------------------------------------
// Encoding decoder errors
// ---------------------------------------------------------------------------

/// What went wrong decoding a Parquet RLE/bit-packed hybrid stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum RleError {
    /// The stream ended inside a run header or before a run held enough bytes.
    #[error("the RLE/bit-packed stream ends before its runs finish")]
    UnexpectedEof,
    /// A run header varint exceeded 32 bits, or a bit-packed run's value count overflowed.
    #[error("an RLE/bit-packed run header overflows 32 bits")]
    HeaderOverflow,
    /// A stream declared a bit width greater than 32.
    #[error("RLE/bit-packed bit width {bit_width} exceeds 32")]
    InvalidBitWidth {
        /// The invalid bit width declared by the stream.
        bit_width: u8,
    },
    /// A decoded value exceeded the maximum allowed by the column or stream.
    #[error("decoded RLE value {value} exceeds maximum {max}")]
    ValueOutOfRange {
        /// The invalid value decoded from the stream.
        value: u32,
        /// The highest value allowed.
        max: u32,
    },
}

const _: () = assert!(size_of::<RleError>() <= 12);

/// What went wrong decoding a Parquet `DELTA_BINARY_PACKED` stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum DeltaError {
    /// The stream ends inside its header, a block's header, or the packed deltas of a
    /// value asked for.
    #[error("the DELTA_BINARY_PACKED stream ends before its values do")]
    UnexpectedEof,
    /// A varint is longer than 10 bytes or holds more than 64 bits, or the header's block
    /// size, miniblock count, or value count holds more than 32.
    #[error("a DELTA_BINARY_PACKED header field overflows")]
    HeaderOverflow,
    /// The header's block size is not a positive multiple of 128, split into miniblocks
    /// of a multiple of 32 values each.
    #[error(
        "a DELTA_BINARY_PACKED block of {block_size} values in {miniblock_count} miniblocks \
         is not a positive multiple of 128 values in miniblocks of a multiple of 32"
    )]
    InvalidBlockShape {
        /// The block size the header gives.
        block_size: u32,
        /// The miniblocks per block the header gives.
        miniblock_count: u32,
    },
    /// A miniblock's deltas are packed wider than the values they add up to.
    #[error("a DELTA_BINARY_PACKED miniblock's bit width {bit_width} exceeds {bit_width_max}")]
    InvalidBitWidth {
        /// The miniblock's bit width.
        bit_width: u8,
        /// The width of the values: 32 or 64.
        bit_width_max: u8,
    },
    /// The first value or a block's minimum delta of a stream of 32-bit values is outside
    /// the 32-bit range.
    #[error("a DELTA_BINARY_PACKED first value or minimum delta does not fit in 32 bits")]
    ValueOverflow,
    /// The stream holds another count of values than its page reads.
    #[error("the DELTA_BINARY_PACKED stream holds {value_count} values, and its page reads {read}")]
    ValueCount {
        /// The value count the stream's header gives.
        value_count: u32,
        /// The values the page reads from it: at least this many when a read runs past
        /// the stream's end, and at most when a page of nulls has fewer rows than it.
        read: u32,
    },
}

const _: () = assert!(size_of::<DeltaError>() <= 12);

/// What went wrong decoding a Parquet `DELTA_LENGTH_BYTE_ARRAY` or `DELTA_BYTE_ARRAY`
/// values section beyond its `DELTA_BINARY_PACKED` length streams (which report
/// [`DeltaError`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum DeltaByteArrayError {
    /// A `DELTA_BYTE_ARRAY` section's prefix and suffix length streams hold different
    /// counts of values.
    #[error(
        "the DELTA_BYTE_ARRAY prefix lengths hold {prefix_count} values, and its suffix \
         lengths {suffix_count}"
    )]
    LengthCounts {
        /// The value count of the prefix lengths stream's header.
        prefix_count: u32,
        /// The value count of the suffix lengths stream's header.
        suffix_count: u32,
    },
    /// A value length, or a prefix or suffix length, is negative.
    #[error("a delta byte-array length {length} is negative")]
    NegativeLength {
        /// The negative length decoded from the stream.
        length: i32,
    },
    /// A `DELTA_BYTE_ARRAY` prefix is longer than the value before it.
    #[error(
        "a DELTA_BYTE_ARRAY prefix of {prefix_size} bytes is longer than the {previous_size} \
         bytes of the value before it"
    )]
    PrefixTooLong {
        /// The prefix length decoded from the stream.
        prefix_size: u32,
        /// The byte length of the value before it (0 before the first value).
        previous_size: u32,
    },
    /// A `DELTA_BYTE_ARRAY` value of a `FIXED_LEN_BYTE_ARRAY` is not the type's length.
    #[error("a DELTA_BYTE_ARRAY fixed-length value has {found} bytes, expected {expected}")]
    FixedValueSize {
        /// The type's length.
        expected: u32,
        /// The value's length (`prefix + suffix`).
        found: u32,
    },
    /// The section ends before the value bytes its lengths add up to.
    #[error("the delta byte-array values end before the bytes their lengths add up to")]
    Truncated,
}

const _: () = assert!(size_of::<DeltaByteArrayError>() <= 12);

/// What went wrong decoding a Parquet `ALP` values section of `FLOAT` or `DOUBLE` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum AlpError {
    /// The section ends inside its header, offset table, or a vector's metadata.
    #[error("the ALP values section ends before its header or vectors finish")]
    UnexpectedEof,
    /// The header names a compression mode other than `0` (ALP).
    #[error("ALP compression mode {mode} is not supported (expected 0)")]
    UnsupportedCompressionMode {
        /// The compression mode byte in the header.
        mode: u8,
    },
    /// The header names an integer encoding other than `0` (FOR + bit-packing).
    #[error("ALP integer encoding {encoding} is not supported (expected 0)")]
    UnsupportedIntegerEncoding {
        /// The integer encoding byte in the header.
        encoding: u8,
    },
    /// The header's `log_vector_size` is outside the inclusive range `3..=15`.
    #[error("ALP log_vector_size {log_vector_size} is outside 3..=15")]
    InvalidLogVectorSize {
        /// The `log_vector_size` byte in the header.
        log_vector_size: u8,
    },
    /// The header's signed element count is negative.
    #[error("ALP element count {count} is negative")]
    NegativeElementCount {
        /// The negative element count in the header.
        count: i32,
    },
    /// A vector offset is out of bounds, non-monotonic, or not contiguous with the
    /// preceding vector.
    #[error("ALP vector {vector_index} offset {offset} is out of bounds or not contiguous")]
    InvalidVectorOffset {
        /// Index of the vector in the offset table.
        vector_index: u32,
        /// The invalid byte offset relative to the offset table.
        offset: u32,
    },
    /// A vector's decimal exponent exceeds the maximum for its floating-point type (`10`
    /// for `FLOAT`, `18` for `DOUBLE`).
    #[error("ALP exponent {exponent} exceeds maximum {exponent_max}")]
    InvalidExponent {
        /// The exponent byte in the vector's `AlpInfo`.
        exponent: u8,
        /// The highest exponent allowed for the type: `10` or `18`.
        exponent_max: u8,
    },
    /// A vector's decimal factor exceeds its exponent.
    #[error("ALP factor {factor} exceeds exponent {exponent}")]
    InvalidFactor {
        /// The factor byte in the vector's `AlpInfo`.
        factor: u8,
        /// The exponent byte in the vector's `AlpInfo`.
        exponent: u8,
    },
    /// A vector declares more exceptions than it holds elements.
    #[error("ALP vector declares {exception_count} exceptions for {vector_len} elements")]
    TooManyExceptions {
        /// The exception count in the vector's `AlpInfo`.
        exception_count: u16,
        /// The number of elements in the vector.
        vector_len: u16,
    },
    /// A vector's packed delta bit width exceeds the width of its type (`32` for `FLOAT`,
    /// `64` for `DOUBLE`).
    #[error("ALP bit width {bit_width} exceeds {bit_width_max}")]
    InvalidBitWidth {
        /// The bit width byte in the vector's `ForInfo`.
        bit_width: u8,
        /// The width of the values: `32` or `64`.
        bit_width_max: u8,
    },
    /// A vector's byte span in the section does not match the size its metadata declares.
    #[error("ALP vector has {found} bytes, expected {expected}")]
    VectorSizeMismatch {
        /// Expected stored byte size of the vector.
        expected: u32,
        /// Actual byte span given by the offset table (or end of section).
        found: u32,
    },
    /// An exception position is outside the vector's element range.
    #[error("ALP exception position {position} is out of bounds for vector length {vector_len}")]
    ExceptionOutOfBounds {
        /// The out-of-bounds exception index.
        position: u16,
        /// The number of elements in the vector.
        vector_len: u16,
    },
    /// The section holds another count of values than its page reads.
    #[error("the ALP values section holds {value_count} values, and its page reads {read}")]
    ValueCount {
        /// The element count the ALP header gives.
        value_count: u32,
        /// The values the page reads from it.
        read: u32,
    },
}

const _: () = assert!(size_of::<AlpError>() <= 12);

/// The PLAIN `BYTE_ARRAY` input ended inside a 4-byte length prefix or before a value
/// held as many bytes as its length prefix declared.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("the PLAIN byte arrays end inside a value")]
pub(crate) struct ByteArrayTruncated;

/// What went wrong converting PLAIN `BYTE_ARRAY` decimals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub(crate) enum DecimalByteArrayError {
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

// ---------------------------------------------------------------------------
// Column chunk reading errors
// ---------------------------------------------------------------------------

/// Something a column chunk uses that Parkay does not read yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Unsupported {
    /// A column inside a repeated group.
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
    /// A page's framing, header, checksum, or decompression failed.
    #[error("the page at byte {offset} of the file: {source}")]
    Page {
        /// Offset in the file of the page's header.
        offset: u64,
        /// What is wrong with the page.
        source: PageError,
    },
    /// A page holds more values than its column chunk has left.
    #[error(
        "the page at byte {offset} of the file: a page of {found} values follows a column chunk \
         with {left} left"
    )]
    ValueCount {
        /// Offset in the file of the page's header.
        offset: u64,
        /// Values the page's header gives.
        found: u32,
        /// Values the chunk had left before the page.
        left: u64,
    },
    /// A page's values do not take the bytes their count and type call for.
    #[error(
        "the page at byte {offset} of the file: {values} values take {expected} bytes, and the \
         page holds {found}"
    )]
    ValuesSize {
        /// Offset in the file of the page's header.
        offset: u64,
        /// Values the page's header gives.
        values: u32,
        /// Bytes those values take.
        expected: u64,
        /// Bytes the page holds for them.
        found: u32,
    },
    /// A page's two sizes differ although the column chunk is not compressed.
    #[error(
        "the page at byte {offset} of the file: an uncompressed page gives {compressed} bytes \
         stored and {uncompressed} decompressed"
    )]
    SizesDiffer {
        /// Offset in the file of the page's header.
        offset: u64,
        /// The size in the file.
        compressed: u32,
        /// The size once decompressed.
        uncompressed: u32,
    },
    /// A data page's level byte lengths, null count, or row count do not fit the page or
    /// the column.
    #[error(
        "the page at byte {offset} of the file: a data page's levels or counts do not fit the page"
    )]
    LevelsInvalid {
        /// Offset in the file of the page's header.
        offset: u64,
    },
    /// A dictionary-encoded data page (or `read_dictionary`) appeared without a preceding
    /// dictionary page.
    #[error(
        "the page at byte {offset} of the file: a dictionary-encoded data page appeared without a \
         dictionary page"
    )]
    DictionaryMissing {
        /// Offset in the file of the page's header.
        offset: u64,
    },
    /// A dictionary page appeared after a dictionary or data page in the same chunk, or
    /// in a chunk of values that have no dictionary (`BOOLEAN`).
    #[error(
        "the page at byte {offset} of the file: a dictionary page appeared where the column chunk \
         allows none"
    )]
    UnexpectedDictionary {
        /// Offset in the file of the page's header.
        offset: u64,
    },
    /// A data page that is not dictionary-encoded appeared in a chunk being read as
    /// dictionary codes.
    #[error(
        "the page at byte {offset} of the file: a data page that is not dictionary-encoded \
         appeared in a chunk read as dictionary codes"
    )]
    DictionaryFallback {
        /// Offset in the file of the page's header.
        offset: u64,
    },
    /// A data page's values are in an encoding the format does not allow for the column's
    /// physical type, such as `BYTE_STREAM_SPLIT` values in a `BOOLEAN` column.
    #[error(
        "the page at byte {offset} of the file: a data page's values are in the encoding \
         {encoding:?}, which the column's physical type does not allow"
    )]
    EncodingNotAllowed {
        /// Offset in the file of the page's header.
        offset: u64,
        /// The encoding the page's header gives.
        encoding: Encoding,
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
    /// [`ReadOptions::validate_utf8`](crate::column::ReadOptions::validate_utf8) is enabled.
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
    /// ([`ValuesLayout::Variable`](crate::column::ValuesLayout::Variable)) and no offsets
    /// buffer was passed in [`ColumnOutput`](crate::column::ColumnOutput).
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
    /// [`ColumnOutput`](crate::column::ColumnOutput).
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
    /// An [`AncestorValidity`](crate::column::AncestorValidity) bitmap cannot hold the
    /// rows asked for.
    #[error(
        "ancestor validity buffer {index} (threshold {threshold}) holds {found} bytes, \
         and the rows asked for need {needed}"
    )]
    AncestorValidityTooSmall {
        /// Index of the undersized entry in the caller's ancestor slice.
        index: u32,
        /// The ancestor entry's definition-level threshold.
        threshold: u8,
        /// Bytes the bitmap must hold for the rows already in it and the rows asked for
        /// (`rows.div_ceil(8)`).
        needed: u64,
        /// Bytes the bitmap holds.
        found: u64,
    },
    /// An [`AncestorValidity`](crate::column::AncestorValidity) threshold is `0` or
    /// exceeds the chunk's maximum definition level.
    #[error(
        "ancestor validity entry {index} has threshold {threshold}, invalid for definition \
         level maximum {max}"
    )]
    InvalidAncestorThreshold {
        /// Index of the invalid entry in the caller's ancestor slice.
        index: u32,
        /// The invalid threshold supplied by the caller.
        threshold: u8,
        /// The chunk's maximum definition level.
        max: u8,
    },
    /// [`ColumnReader::read_dictionary`](crate::column::ColumnReader::read_dictionary) was
    /// called on a chunk that is not being read as dictionary codes.
    #[error("dictionary codes are not active for this column chunk")]
    DictionaryCodesNotActive,
    /// [`ColumnReader::read`](crate::column::ColumnReader::read) was called in
    /// dictionary-codes mode before
    /// [`ColumnReader::read_dictionary`](crate::column::ColumnReader::read_dictionary)
    /// finished reading the dictionary page.
    #[error("the chunk's dictionary must be read with read_dictionary before reading codes")]
    DictionaryNotRead,
}

/// Internal error from decoding or preparing a data page, before attaching the page's
/// file offset to form a [`ReadError`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DecodeError {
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

impl From<AlpError> for DecodeError {
    fn from(error: AlpError) -> Self {
        Self::Alp(error)
    }
}

impl DecodeError {
    /// Attaches the page's file `offset` to turn this internal error into a public
    /// [`ReadError`].
    pub(crate) const fn into_read_error(self, offset: u64) -> ReadError {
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
        }
    }
}

// Returned along page decode paths; keep it no larger than `PageError`.
const _: () = assert!(size_of::<DecodeError>() <= 24);
