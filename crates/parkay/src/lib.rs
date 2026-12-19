//! A high-performance, sans-I/O Parquet reader (with writer planned).
//!
//! Parkay decodes Parquet footers and metadata lazily (see [`metadata`]), reads column
//! chunks—flat, inside optional structs, and repeated lists/maps—directly into
//! caller-owned Arrow-layout buffers (see [`mod@column`]), evaluates single-column
//! predicates against statistics, page indexes, Bloom filters, and encoded pages (see
//! [`pruning`]), decodes binary Parquet `VARIANT` values (see [`variant`]), and supports
//! Parquet Modular Encryption behind the `encryption` feature.
//!
//! # Quick Start (Sans-I/O)
//!
//! ```no_run
//! use parkay::Limits;
//! use parkay::metadata::{ChunkFacts, Columns, Opened, Request, open};
//!
//! # fn example(tail: &[u8], file_size: u64) -> Result<(), Box<dyn std::error::Error>> {
//! let Opened::File { metadata, schema: Some(schema) } =
//!     open(tail, file_size, &Limits::new(), None)?
//! else {
//!     return Ok(()); // fetch the requested byte range and retry
//! };
//!
//! let mut facts = ChunkFacts::new();
//! let request = Request::new(Columns::All, 0..metadata.row_group_count())
//!     .with_location()
//!     .with_data_page_encodings();
//! metadata.extract(&request, &mut facts)?;
//! # let _ = (schema, facts);
//! # Ok(())
//! # }
//! ```
//!
//! See `docs/design.md` for the design and `ARCHITECTURE.md` for module boundaries.

#![warn(
    missing_debug_implementations,
    missing_docs,
    unnameable_types,
    unreachable_pub,
    clippy::cognitive_complexity,
    clippy::print_stderr,
    clippy::print_stdout
)]

pub mod column;
#[cfg(feature = "encryption")]
pub mod crypto;
mod encoding;
pub mod errors;
mod limits;
pub mod metadata;
mod primitives;
pub mod pruning;
pub mod types;
pub mod variant;

pub use limits::{
    BLOOM_FILTER_SIZE_MAX_DEFAULT, FOOTER_SIZE_MAX_DEFAULT, Limits, PAGE_HEADER_SIZE_MAX_DEFAULT,
    PAGE_INDEX_SIZE_MAX_DEFAULT, PAGE_SIZE_MAX_DEFAULT, SCHEMA_DEPTH_MAX_DEFAULT,
};

// Internal modules are public only under the `internals` feature, so the fuzz targets
// and benchmarks (separate crates) can reach them. Not a stable API.
#[cfg(feature = "internals")]
#[doc(hidden)]
pub mod page;
#[cfg(not(feature = "internals"))]
#[expect(
    unreachable_pub,
    reason = "items are public only under the `internals` feature"
)]
mod page;

#[cfg(feature = "internals")]
#[doc(hidden)]
pub mod thrift;
#[cfg(not(feature = "internals"))]
#[expect(
    unreachable_pub,
    reason = "items are public only under the `internals` feature"
)]
mod thrift;

// Nothing a caller holds while reading shares state or is tied to a thread, so a
// scanner can hand each file or column chunk to any thread without the core changing.
// These fail to compile if a public type stops being movable or shareable between threads.
const _: () = {
    const fn movable_and_shareable<T: Send + Sync>() {}
    movable_and_shareable::<Limits>();
    movable_and_shareable::<metadata::Metadata>();
    movable_and_shareable::<metadata::Schema>();
    movable_and_shareable::<metadata::ChunkFacts>();
    movable_and_shareable::<metadata::ByteRange>();
    movable_and_shareable::<metadata::PageIndexLocations>();
    movable_and_shareable::<metadata::BloomFilterLocation>();
    movable_and_shareable::<metadata::SortingColumn>();
    movable_and_shareable::<metadata::SizeStatistics>();
    movable_and_shareable::<column::Chunk>();
    movable_and_shareable::<column::BinaryLayout>();
    movable_and_shareable::<column::DictionaryCodeWidth>();
    movable_and_shareable::<column::OwnedViewBuffer>();
    movable_and_shareable::<column::ViewBuffer>();
    movable_and_shareable::<column::ReadOptions>();
    movable_and_shareable::<column::ColumnReader>();
    movable_and_shareable::<column::Codecs>();
    movable_and_shareable::<column::Progress>();
    movable_and_shareable::<column::SelectionProgress>();
    movable_and_shareable::<column::FilterProgress>();
    movable_and_shareable::<column::RowSelection<'static>>();
    movable_and_shareable::<column::RowSelectionMut<'static>>();
    movable_and_shareable::<pruning::OffsetIndex>();
    movable_and_shareable::<pruning::PageLocation>();
    movable_and_shareable::<pruning::ColumnIndex>();
    movable_and_shareable::<pruning::BloomFilterHeader>();
    movable_and_shareable::<pruning::BloomFilter<'static>>();
    movable_and_shareable::<pruning::Value<'static>>();
    movable_and_shareable::<pruning::FloatOrder>();
    movable_and_shareable::<pruning::Predicate<'static>>();
    movable_and_shareable::<pruning::PruneResult>();
    movable_and_shareable::<pruning::ColumnPruner>();
    movable_and_shareable::<pruning::PageSelection>();
    movable_and_shareable::<types::BoundaryOrder>();
    movable_and_shareable::<errors::ThriftError>();
    movable_and_shareable::<errors::FooterError>();
    movable_and_shareable::<variant::VariantError>();
    movable_and_shareable::<variant::VariantMetadata<'static>>();
    movable_and_shareable::<variant::Variant<'static>>();
    movable_and_shareable::<variant::OwnedVariant>();
    movable_and_shareable::<variant::VariantBuilder>();
    movable_and_shareable::<errors::OpenError>();
    movable_and_shareable::<errors::ExtractError>();
    movable_and_shareable::<errors::PageError>();
    movable_and_shareable::<errors::IndexError>();
    movable_and_shareable::<errors::IndexStructure>();
    movable_and_shareable::<errors::RleError>();
    movable_and_shareable::<errors::DeltaError>();
    movable_and_shareable::<errors::DeltaByteArrayError>();
    movable_and_shareable::<errors::AlpError>();
    movable_and_shareable::<errors::ChunkError>();
    movable_and_shareable::<errors::PageReadError>();
    movable_and_shareable::<errors::ReadError>();
    movable_and_shareable::<errors::ColumnUnsupported>();
    #[cfg(feature = "encryption")]
    {
        movable_and_shareable::<crypto::AesKey>();
        movable_and_shareable::<crypto::CipherMode>();
        movable_and_shareable::<crypto::ModuleType>();
        movable_and_shareable::<crypto::FileAad>();
        movable_and_shareable::<crypto::ColumnDecryptor>();
        movable_and_shareable::<crypto::FileDecryptionProperties>();
        movable_and_shareable::<errors::CryptoError>();
    }
};
