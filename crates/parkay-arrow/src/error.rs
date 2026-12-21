//! Error types for the `parkay-arrow` crate.

use arrow_schema::DataType;
use thiserror::Error;

/// Errors produced while resolving schemas, decoding Parquet chunks into Arrow arrays,
/// or reading files through `parkay-arrow`.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ArrowError {
    /// Failed to open a Parquet file footer.
    #[error(transparent)]
    Open(#[from] parkay::errors::OpenError),

    /// Failed to decode Parquet file metadata.
    #[error(transparent)]
    Footer(#[from] parkay::errors::FooterError),

    /// Failed to extract column chunk facts from the Parquet footer.
    #[error(transparent)]
    Extract(#[from] parkay::errors::ExtractError),

    /// Failed to construct a column chunk read plan.
    #[error(transparent)]
    Chunk(#[from] parkay::errors::ChunkError),

    /// Failed while decoding a Parquet column chunk.
    #[error(transparent)]
    Read(#[from] parkay::errors::ReadError),

    /// Failed while decoding a Parquet page index or Bloom filter.
    #[error(transparent)]
    Index(#[from] parkay::errors::IndexError),

    /// Failed while decoding, validating, or unshredding a Parquet Variant.
    #[error(transparent)]
    Variant(#[from] parkay::variant::VariantError),

    /// A shredded Parquet Variant Arrow array violated a shredding schema or row invariant.
    #[error("invalid shredded variant: {reason}")]
    InvalidVariantShredding {
        /// Description of the shredding invariant that failed.
        reason: String,
    },

    /// An Arrow schema or array error returned by `arrow-*`.
    #[error(transparent)]
    Arrow(#[from] arrow_schema::ArrowError),

    /// An I/O error while reading file bytes.
    #[error(transparent)]
    Io(#[from] std::io::Error),

    /// The embedded `ARROW:schema` key-value metadata could not be decoded.
    #[error("invalid embedded ARROW:schema metadata: {reason}")]
    InvalidArrowSchema {
        /// Why the embedded Arrow schema could not be decoded.
        reason: String,
    },

    /// The requested Arrow schema is incompatible with the file's Parquet schema.
    #[error("incompatible Arrow type {arrow_type} for Parquet field `{field}`: {reason}")]
    IncompatibleSchema {
        /// Dot-separated path or name of the Parquet field.
        field: String,
        /// The requested Arrow data type.
        arrow_type: DataType,
        /// Why the mapping is invalid.
        reason: String,
    },

    /// A caller-supplied projection references an out-of-range or unknown field.
    #[error("invalid projection: {reason}")]
    InvalidProjection {
        /// Description of the bad projection.
        reason: String,
    },

    /// A Parquet or Arrow type is not supported by `parkay-arrow`.
    #[error("unsupported type for field `{field}`: {reason}")]
    UnsupportedType {
        /// Dot-separated path or name of the field.
        field: String,
        /// Description of the unsupported type or combination.
        reason: String,
    },

    /// A `FixedSizeList` element count in the file did not match the declared list size.
    #[error("fixed-size list field `{field}` row {row} has length {found}, expected {expected}")]
    InvalidFixedSizeListLength {
        /// Field name.
        field: String,
        /// Zero-based list slot index within the batch.
        row: usize,
        /// Actual non-null element count in the Parquet list.
        found: usize,
        /// Declared `FixedSizeList` length.
        expected: usize,
    },

    /// A caller-supplied row selection did not match the row group's row count.
    #[error("invalid row selection: {reason}")]
    InvalidRowSelection {
        /// Description of the row selection mismatch.
        reason: String,
    },

    /// A sans-I/O chunk data source returned fewer bytes than the requested chunk range.
    #[error("missing bytes for column {column}: requested {start}..{end}")]
    MissingBytes {
        /// Zero-based Parquet leaf column index.
        column: u32,
        /// Start byte offset in the file.
        start: u64,
        /// Exclusive end byte offset in the file.
        end: u64,
    },

    /// A caller-supplied row filter is invalid for the file's schema.
    #[error("invalid row filter: {reason}")]
    InvalidFilter {
        /// Description of the bad filter.
        reason: String,
    },

    /// A row group index was out of range for the file.
    #[error("row group index {index} out of range for file with {row_group_count} row groups")]
    InvalidRowGroup {
        /// Requested row group index.
        index: u32,
        /// Total row groups in the file.
        row_group_count: u32,
    },

    /// A caller-supplied batch size was invalid (for example, `0`).
    #[error("invalid batch size {batch_size}: must be at least 1")]
    InvalidBatchSize {
        /// The invalid batch size provided by the caller.
        batch_size: usize,
    },

    /// Failed while building a Parquet schema from an Arrow schema.
    #[error(transparent)]
    SchemaBuild(#[from] parkay::errors::SchemaBuildError),

    /// Failed while writing a Parquet column chunk or file.
    #[error(transparent)]
    Write(#[from] parkay::errors::WriteError),

    /// A sans-I/O push decoder method was called in an invalid state or with mismatched
    /// byte buffers.
    #[error("invalid push decoder state: {reason}")]
    InvalidPushState {
        /// Description of the state-machine or buffer mismatch.
        reason: String,
    },

    /// A writer method was called in an invalid state (for example, writing after `finish`).
    #[error("invalid writer state: {reason}")]
    InvalidWriteState {
        /// Description of the state-machine violation.
        reason: String,
    },

    /// An input `RecordBatch` schema did not match the writer's declared Arrow schema.
    #[error("input batch schema mismatch: {reason}")]
    SchemaMismatch {
        /// Description of the schema mismatch.
        reason: String,
    },
}

impl From<ArrowError> for arrow_schema::ArrowError {
    fn from(error: ArrowError) -> Self {
        match error {
            ArrowError::Arrow(inner) => inner,
            ArrowError::Io(io_err) => Self::IoError(io_err.to_string(), io_err),
            other => Self::ExternalError(Box::new(other)),
        }
    }
}
