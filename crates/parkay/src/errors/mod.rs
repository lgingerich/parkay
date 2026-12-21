//! Public layered error types across Parkay: Thrift wire, footer metadata, page framing,
//! encoding decoders, column chunk reading, and page index / Bloom filter pruning.
//!
//! Every item re-exported here is part of the public Layer 0 API; internal-only wire
//! decode errors live in `src/encoding/mod.rs`. Every error type on a hot path is `Copy`
//! and size-asserted so `Result<T, E>` stays in registers. Subsystem modules re-export
//! the errors relevant to their public APIs.
//!
//! - `metadata.rs`: footer and file-open errors ([`FooterError`], [`OpenError`],
//!   [`ExtractError`], [`Structure`], [`SchemaProblem`], [`FooterUnsupported`]).
//! - `page.rs`: page framing, checksum, and codec errors ([`PageError`],
//!   [`PageStructure`]).
//! - `encoding.rs`: wire-level encoding decoder errors ([`RleError`], [`DeltaError`],
//!   [`DeltaByteArrayError`], [`AlpError`], [`FrseError`]).
//! - `column.rs`: column chunk and page read errors ([`ChunkError`], [`PageReadError`],
//!   [`ReadError`], [`ColumnUnsupported`]).
//! - `pruning.rs`: page index and Bloom filter errors ([`IndexError`],
//!   [`IndexStructure`]).

mod column;
#[cfg(feature = "encryption")]
mod crypto;
mod encoding;
mod metadata;
mod page;
mod pruning;
mod variant;
mod writer;

pub use crate::thrift::{ThriftError, VarintTarget};
pub use column::{ChunkError, ColumnUnsupported, PageReadError, ReadError};
#[cfg(feature = "encryption")]
pub use crypto::CryptoError;
pub use encoding::{AlpError, DeltaByteArrayError, DeltaError, FrseError, RleError};
pub use metadata::{
    ExtractError, FooterError, FooterUnsupported, OpenError, SchemaProblem, Structure,
};
pub use page::{PageError, PageStructure};
pub use pruning::{IndexError, IndexStructure};
pub use variant::VariantError;
pub use writer::{SchemaBuildError, WriteError};
