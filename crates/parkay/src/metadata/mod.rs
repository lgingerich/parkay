//! Sans-I/O file metadata: opening a file from its tail, its schema, and per-chunk facts.
//!
//! [`open`] parses the footer from a caller-supplied tail (or returns the missing byte
//! range) into [`Metadata`] and [`Schema`]; [`Metadata::extract`] lazily decodes requested
//! column-chunk locations and statistics into caller-owned [`ChunkFacts`].
//!
//! - `open.rs`: [`open`], tail validation, and footer extraction.
//! - `file.rs` / `schema.rs`: retained [`Metadata`] accessors and [`Schema`].
//! - `extract.rs`: batched [`Metadata::extract`], [`Request`], and [`ChunkFacts`].
//! - `types.rs` / `utils.rs`: metadata values ([`Location`], [`Statistics`], [`KeyValue`])
//!   and footer Thrift helpers. Format enums and errors live in `crate::types` /
//!   `crate::errors` (re-exported below).
//! - `wire/` / `template/`: Thrift struct decoders and structural chunk-skipping templates.
//!
//! Top-level files hold no Thrift; see `docs/subsystems/metadata.md`.

#[cfg(feature = "encryption")]
mod crypto;
mod extract;
mod file;
mod open;
mod schema;
mod template;
#[cfg(test)]
mod tests;
mod types;
mod utils;
mod wire;

pub use extract::{ChunkFacts, ChunkSlot, Columns, Request};
pub use file::{ColumnOrders, KeyValues, Metadata, SortingColumns};
#[cfg(feature = "encryption")]
pub use open::open_encrypted;
pub use open::{Opened, open};
pub use schema::{Node, Schema};
pub use types::{
    BloomFilterLocation, BoundingBox, ByteRange, GeospatialStatistics, KeyValue, Location,
    PageIndexLocations, SizeStatistics, SortingColumn, Statistics,
};

pub use crate::errors::{
    ExtractError, FooterError, FooterUnsupported as Unsupported, OpenError, SchemaProblem,
    Structure, ThriftError, VarintTarget,
};
pub use crate::types::{
    ColumnOrder, CompressionCodec, EdgeInterpolationAlgorithm, Encoding, Encodings, LogicalType,
    PhysicalType, Repetition, TimeUnit,
};
