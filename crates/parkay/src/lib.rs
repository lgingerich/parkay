//! A high-performance, sans-I/O Parquet reader and writer.
//!
//! Parkay separates shared format layers from reading and writing:
//!
//! - **Common format layers:** [`types`], [`Limits`], [`errors`], [`schema`] (`Schema`,
//!   `Node`, `SchemaBuilder`), [`index`] (`OffsetIndex`, `ColumnIndex`, `BloomFilter`),
//!   [`variant`] (Parquet binary Variant v1), and [`crypto`] (Parquet Modular Encryption
//!   behind the `encryption` feature).
//! - **Reading ([`read`]):** [`read::metadata`] (lazy footer opening and batched
//!   chunk-fact extraction), [`read::pruning`] (single-column row-group, page-index, and
//!   Bloom-filter pruning), and [`read::column`] (sans-I/O column chunk reading directly
//!   into caller-owned Arrow-layout buffers).
//! - **Writing ([`mod@write`]):** [`write::ColumnWriter`] (sans-I/O column chunk encoding into
//!   reusable [`write::ChunkBuffer`]s with dictionary/ALP/delta/BSS/Auto encoding, statistics,
//!   page indexes, Bloom filters, nested Dremel levels, all 8 codecs, and Modular Encryption),
//!   [`write::Compressors`], and [`write::FileWriter`] / [`write::RowGroupWriter`].
//!
//! # Quick Start (Sans-I/O)
//!
//! ```no_run
//! use parkay::Limits;
//! use parkay::read::metadata::{ChunkFacts, Columns, Opened, Request, open};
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

mod convert;
#[cfg(feature = "encryption")]
pub mod crypto;
mod encoding;
pub mod errors;
pub mod index;
mod limits;
mod order;
mod primitives;
pub mod read;
pub mod schema;
pub mod types;
pub mod variant;
pub mod write;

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
    movable_and_shareable::<schema::Schema>();
    movable_and_shareable::<read::metadata::Metadata>();
    movable_and_shareable::<read::metadata::ChunkFacts>();
    movable_and_shareable::<read::metadata::ByteRange>();
    movable_and_shareable::<read::metadata::PageIndexLocations>();
    movable_and_shareable::<read::metadata::BloomFilterLocation>();
    movable_and_shareable::<read::metadata::SortingColumn>();
    movable_and_shareable::<read::metadata::SizeStatistics>();
    movable_and_shareable::<read::column::Chunk>();
    movable_and_shareable::<read::column::BinaryLayout>();
    movable_and_shareable::<read::column::DictionaryCodeWidth>();
    movable_and_shareable::<read::column::OwnedViewBuffer>();
    movable_and_shareable::<read::column::ViewBuffer>();
    movable_and_shareable::<read::column::ReadOptions>();
    movable_and_shareable::<read::column::ColumnReader>();
    movable_and_shareable::<read::column::Codecs>();
    movable_and_shareable::<read::column::Progress>();
    movable_and_shareable::<read::column::SelectionProgress>();
    movable_and_shareable::<read::column::FilterProgress>();
    movable_and_shareable::<read::column::RowSelection<'static>>();
    movable_and_shareable::<read::column::RowSelectionMut<'static>>();
    movable_and_shareable::<index::OffsetIndex>();
    movable_and_shareable::<index::PageLocation>();
    movable_and_shareable::<index::ColumnIndex>();
    movable_and_shareable::<index::BloomFilterHeader>();
    movable_and_shareable::<index::BloomFilter<'static>>();
    movable_and_shareable::<read::pruning::Value<'static>>();
    movable_and_shareable::<read::pruning::FloatOrder>();
    movable_and_shareable::<read::pruning::Predicate<'static>>();
    movable_and_shareable::<read::pruning::PruneResult>();
    movable_and_shareable::<read::pruning::ColumnPruner>();
    movable_and_shareable::<read::pruning::PageSelection>();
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
    movable_and_shareable::<errors::SchemaBuildError>();
    movable_and_shareable::<errors::WriteError>();
    movable_and_shareable::<schema::SchemaBuilder>();
    movable_and_shareable::<schema::LeafSpec>();
    movable_and_shareable::<schema::GroupSpec>();
    movable_and_shareable::<write::Compressors>();
    movable_and_shareable::<write::Compression>();
    movable_and_shareable::<write::WriterOptions>();
    movable_and_shareable::<write::ColumnWriterOptions>();
    movable_and_shareable::<write::ChunkBuffer>();
    movable_and_shareable::<write::ColumnWriter>();
    movable_and_shareable::<write::FinishedChunk>();
    movable_and_shareable::<write::FinishedChunkMeta>();
    movable_and_shareable::<write::FileWriter>();
    movable_and_shareable::<write::ColumnInput<'static>>();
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
        movable_and_shareable::<crypto::ColumnEncryptor>();
        movable_and_shareable::<crypto::ColumnEncryptionProperties>();
        movable_and_shareable::<crypto::FileDecryptionProperties>();
        movable_and_shareable::<crypto::FileEncryptionProperties>();
        movable_and_shareable::<errors::CryptoError>();
    }
};
