//! Error types for schema construction and Parquet writing.

use thiserror::Error;

use crate::types::{CompressionCodec, Encoding, LogicalType, PhysicalType};

/// Why a schema could not be built with [`crate::schema::SchemaBuilder`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum SchemaBuildError {
    /// The root schema has no children.
    #[error("schema root must have at least one child")]
    EmptyRoot,
    /// A group node has no children.
    #[error("group `{name}` must have at least one child")]
    EmptyGroup {
        /// Name of the empty group.
        name: String,
    },
    /// Two sibling nodes inside the same parent share a name.
    #[error("duplicate sibling field name `{name}`")]
    DuplicateFieldName {
        /// Colliding field name.
        name: String,
    },
    /// A `FIXED_LEN_BYTE_ARRAY` leaf did not specify a positive byte length.
    #[error("fixed-length byte array column `{name}` requires a positive type length")]
    MissingFixedLen {
        /// Column name.
        name: String,
    },
    /// A `FIXED_LEN_BYTE_ARRAY` leaf specified a `type_length` exceeding `i32::MAX`.
    #[error("fixed-length byte array column `{name}` type length {length} exceeds i32::MAX")]
    InvalidFixedLen {
        /// Column name.
        name: String,
        /// Invalid byte length.
        length: u32,
    },
    /// A non-`FIXED_LEN_BYTE_ARRAY` leaf specified a `type_length`.
    #[error("column `{name}` with physical type {physical_type:?} may not specify a type length")]
    UnexpectedFixedLen {
        /// Column name.
        name: String,
        /// The leaf's physical type.
        physical_type: PhysicalType,
    },
    /// A `LogicalType` is incompatible with the node's `PhysicalType`, `type_length`, or
    /// `Repetition`.
    #[error("invalid logical type {logical_type:?} on field `{name}` ({detail})")]
    InvalidLogicalType {
        /// Field name.
        name: String,
        /// The incompatible logical type.
        logical_type: LogicalType,
        /// Reason the combination is invalid.
        detail: &'static str,
    },
    /// A `Decimal` logical type has invalid `precision` or `scale` for its physical type.
    #[error(
        "invalid decimal({precision}, {scale}) on column `{name}` with physical type {physical_type:?}"
    )]
    InvalidDecimal {
        /// Column name.
        name: String,
        /// Requested precision.
        precision: i32,
        /// Requested scale.
        scale: i32,
        /// Leaf physical type.
        physical_type: PhysicalType,
    },
    /// Schema nesting depth exceeded the configured or hard (`255`) limit.
    #[error("schema depth {depth} exceeds limit {limit}")]
    DepthExceeded {
        /// Observed depth.
        depth: u32,
        /// Maximum allowed depth.
        limit: u32,
    },
    /// Definition or repetition level exceeded `u8::MAX` (`255`).
    #[error("schema level depth exceeds u8::MAX on field `{name}`")]
    LevelOverflow {
        /// Field name where the level overflowed.
        name: String,
    },
    /// Schema node count or leaf column count exceeded `u32::MAX` / `i32::MAX`.
    #[error("schema node count exceeds Parquet wire limits")]
    TooManyNodes,
    /// A custom `crs` string was supplied on a field whose logical type is not `Geometry`
    /// or `Geography`.
    #[error("field `{name}` specifies a CRS without a Geometry or Geography logical type")]
    UnexpectedCrs {
        /// Field name.
        name: String,
    },
    /// A `LogicalType::Unrecognized` may not be written.
    #[error("field `{name}` uses LogicalType::Unrecognized, which cannot be written")]
    UnrecognizedLogicalType {
        /// Field name.
        name: String,
    },
}

/// Why writing a Parquet page, column chunk, row group, or file failed.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum WriteError {
    /// A column index was out of range for the schema.
    #[error("column index {column_index} out of range for schema with {column_count} columns")]
    ColumnOutOfRange {
        /// Supplied leaf column index.
        column_index: u32,
        /// Number of leaf columns in the schema.
        column_count: u32,
    },
    /// The input values layout does not match the column's physical type or `type_length`.
    #[error("input values layout does not match column physical type {expected:?}: {detail}")]
    InputTypeMismatch {
        /// Column's physical type.
        expected: PhysicalType,
        /// Description of the mismatch.
        detail: &'static str,
    },
    /// Input byte or slot length did not match the batch's row/level slot count.
    #[error("input length mismatch: expected {expected}, found {found}")]
    InputLengthMismatch {
        /// Expected byte or slot count.
        expected: usize,
        /// Actual byte or slot count supplied.
        found: usize,
    },
    /// A nullable flat column batch omitted `validity`.
    #[error("nullable column batch requires a validity specification")]
    MissingValidity,
    /// A required column received nulls or a validity bitmap where none is allowed.
    #[error("required column cannot accept null values or a validity bitmap")]
    UnexpectedValidity,
    /// A nested or repeated column batch omitted required definition or repetition levels.
    #[error("nested column requires explicit {level_kind} levels")]
    MissingLevels {
        /// `"definition"` or `"repetition"`.
        level_kind: &'static str,
    },
    /// A flat or non-repeated column received unexpected definition/repetition levels.
    #[error("column does not accept {level_kind} levels")]
    UnexpectedLevels {
        /// `"definition"` or `"repetition"`.
        level_kind: &'static str,
    },
    /// A supplied definition or repetition level exceeded the column's maximum.
    #[error("{level_kind} level {found} exceeds column maximum {max}")]
    LevelOutOfRange {
        /// `"definition"` or `"repetition"`.
        level_kind: &'static str,
        /// Offending level value.
        found: u8,
        /// Column maximum level.
        max: u8,
    },
    /// Definition/repetition levels violated Dremel structural invariants.
    #[error("invalid Dremel levels: {detail}")]
    InvalidLevels {
        /// Description of the violated invariant.
        detail: &'static str,
    },
    /// Byte-array offsets were malformed (negative, non-monotonic, out of bounds, or item
    /// exceeds `i32::MAX`).
    #[error("invalid byte-array offsets: {detail}")]
    InvalidOffsets {
        /// Description of the offset violation.
        detail: &'static str,
    },
    /// A 16-byte `ByteView` entry was out of bounds, referenced an invalid buffer, or had
    /// a mismatched inline/prefix layout.
    #[error("invalid byte view: {detail}")]
    InvalidView {
        /// Description of the view violation.
        detail: &'static str,
    },
    /// A `String`/`Enum`/`Json` column received non-UTF-8 bytes while UTF-8 validation was
    /// enabled.
    #[error("invalid UTF-8 in string column at slot {slot}")]
    InvalidUtf8 {
        /// Zero-based leaf slot index of the invalid string.
        slot: usize,
    },
    /// A `Decimal` input value did not fit in the target physical byte width.
    #[error("decimal value at slot {slot} overflows target byte width {target_bytes}")]
    DecimalOutOfRange {
        /// Zero-based leaf slot index.
        slot: usize,
        /// Target physical width in bytes.
        target_bytes: u32,
    },
    /// A pre-dictionary key was negative or exceeded `dictionary.len()`.
    #[error("dictionary key {key} out of range for dictionary of length {dictionary_len}")]
    DictionaryIndexOutOfRange {
        /// Offending key value.
        key: i64,
        /// Number of entries in the input dictionary.
        dictionary_len: u32,
    },
    /// The requested compression codec is not compiled into this build.
    #[error("compression codec {codec:?} is not enabled in this build")]
    UnsupportedCodec {
        /// Unavailable codec.
        codec: CompressionCodec,
    },
    /// Compressing a page body failed in the underlying codec.
    #[error("compression failed for codec {codec:?}: {detail}")]
    CompressionFailed {
        /// Failing codec.
        codec: CompressionCodec,
        /// Brief failure cause.
        detail: &'static str,
    },
    /// An encoding cannot be used for this column's physical type or page version.
    #[error("encoding {encoding:?} is not supported for {physical_type:?}: {detail}")]
    UnsupportedEncoding {
        /// Requested encoding.
        encoding: Encoding,
        /// Column physical type.
        physical_type: PhysicalType,
        /// Reason the encoding is disallowed.
        detail: &'static str,
    },
    /// A writer option value was invalid (e.g. compression level or FPP out of range).
    #[error("invalid writer option: {detail}")]
    InvalidOption {
        /// Description of the invalid option.
        detail: &'static str,
    },
    /// A page exceeded `Limits::page_size_max` or Parquet's `i32::MAX` wire limit.
    #[error("page size {size} exceeds limit {limit}")]
    PageTooLarge {
        /// Computed page size in bytes.
        size: u64,
        /// Maximum allowed size.
        limit: u64,
    },
    /// The serialized footer exceeded `Limits::footer_size_max` or `u32::MAX`.
    #[error("footer size {size} exceeds limit {limit}")]
    FooterTooLarge {
        /// Computed footer size in bytes.
        size: u64,
        /// Maximum allowed size.
        limit: u64,
    },
    /// A row group's value count or byte size overflowed `i64::MAX`.
    #[error("row group size or count overflowed Parquet wire limits")]
    RowGroupTooLarge,
    /// A file byte offset overflowed `i64::MAX`.
    #[error("file byte offset overflowed i64::MAX")]
    OffsetOverflow,
    /// Attempted to write a row group with 0 rows.
    #[error("row group must contain at least one row")]
    EmptyRowGroup,
    /// Row group finished with fewer or more column chunks than the schema defines.
    #[error("row group expected {expected} columns, received {found}")]
    ColumnCountMismatch {
        /// Expected leaf column count.
        expected: u32,
        /// Actual column chunks added.
        found: u32,
    },
    /// Column chunks were added to a row group out of schema order.
    #[error("expected column index {expected}, received {found}")]
    ColumnOrderMismatch {
        /// Next expected leaf column index.
        expected: u32,
        /// Column index provided by the caller.
        found: u32,
    },
    /// A column chunk's top-level row count disagreed with the row group's declared row count.
    #[error("column {column_index} wrote {found} rows, but row group expects {expected}")]
    RowCountMismatch {
        /// Leaf column index.
        column_index: u32,
        /// Row count declared for the row group.
        expected: u64,
        /// Row count recorded by the column chunk.
        found: u64,
    },
    /// Attempted to begin a chunk while a previous chunk is still active.
    #[error("column chunk is already started; call finish_chunk or abort_chunk first")]
    ChunkAlreadyStarted,
    /// Attempted to write or finish without an active chunk (or after a write error).
    #[error("no active column chunk; call begin_chunk first")]
    ChunkNotStarted,
    /// Attempted to start a row group or finish a file that has already been finalized.
    #[error("file writer has already been finished")]
    FileAlreadyFinished,
    /// A Parquet Modular Encryption operation failed.
    #[cfg(feature = "encryption")]
    #[error(transparent)]
    Crypto(#[from] super::CryptoError),
}
