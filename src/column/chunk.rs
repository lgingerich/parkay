//! [`Chunk`]: what a reader needs to know about one column chunk before reading it.

use std::ops::Range;

use super::errors::{ChunkError, Unsupported};
use crate::metadata::{CompressionCodec, Location, Node, PhysicalType};

/// One column chunk to read: where its bytes are and what they hold.
///
/// Built from the column's schema node and the chunk's [`Location`], and holding copies
/// of what it needs from both, so it borrows neither.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chunk {
    start: u64,
    size: u64,
    value_count: u64,
    value_size: u32,
}

impl Chunk {
    /// Describes the chunk at `location` of the column `column`.
    ///
    /// `location` must have been extracted for `column` from the file being read; with
    /// any other, reading fails or returns unrelated values.
    ///
    /// # Errors
    ///
    /// Returns an error if `column` is a group, or if the column or the chunk uses
    /// something Parkay does not read yet.
    pub fn new(column: Node<'_>, location: &Location) -> Result<Self, ChunkError> {
        let Some(physical_type) = column.physical_type() else {
            return Err(ChunkError::NotAColumn);
        };
        if column.repetition_level_max() > 0 {
            return Err(ChunkError::Unsupported(Unsupported::Nested));
        }
        if column.definition_level_max() > 0 {
            return Err(ChunkError::Unsupported(Unsupported::Nullable));
        }
        let value_size = match physical_type {
            PhysicalType::Int32 | PhysicalType::Float => 4,
            PhysicalType::Int64 | PhysicalType::Double => 8,
            PhysicalType::Boolean
            | PhysicalType::Int96
            | PhysicalType::ByteArray
            | PhysicalType::FixedLenByteArray => {
                return Err(ChunkError::Unsupported(Unsupported::PhysicalType(
                    physical_type,
                )));
            }
        };
        let codec = location.codec();
        match codec {
            CompressionCodec::Uncompressed => {}
            CompressionCodec::Snappy
            | CompressionCodec::Gzip
            | CompressionCodec::Lzo
            | CompressionCodec::Brotli
            | CompressionCodec::Lz4
            | CompressionCodec::Zstd
            | CompressionCodec::Lz4Raw => {
                return Err(ChunkError::Unsupported(Unsupported::Codec(codec)));
            }
        }
        Ok(Self {
            start: location.start(),
            size: location.compressed_size(),
            value_count: location.value_count(),
            value_size,
        })
    }

    /// The chunk's bytes in the file: the range a caller fetches to read it.
    // Note: chunks of parquet-mr before PARQUET-816 can run up to 100 bytes past this
    // range. Padding it for those writers arrives with the rest of page framing
    // (`docs/subsystems/columns.md`, "Writer quirks").
    #[must_use]
    pub const fn byte_range(&self) -> Range<u64> {
        // Extraction checked that the chunk ends inside the file, so this cannot wrap.
        self.start..self.start + self.size
    }

    /// The number of values in the chunk, which for a flat column is its number of rows.
    #[must_use]
    pub const fn value_count(&self) -> u64 {
        self.value_count
    }

    /// The bytes one value takes in the output.
    #[must_use]
    pub const fn value_size(&self) -> u32 {
        self.value_size
    }
}
