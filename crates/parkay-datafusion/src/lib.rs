//! Apache `DataFusion` integration for [`parkay`] and [`parkay_arrow`].
//!
//! `parkay-datafusion` plugs Parkay's zero-copy asynchronous Parquet reader and writer into
//! `DataFusion`'s [`FileFormat`](datafusion_datasource::file_format::FileFormat),
//! [`FileSource`](datafusion_datasource::file::FileSource),
//! [`FileSink`](datafusion_datasource::file_sink_config::FileSink), and
//! [`TableProvider`](datafusion_catalog::TableProvider) traits with zero runtime
//! dependency on `arrow-rs`'s `parquet` crate.
//!
//! # Main Entry Points
//!
//! - [`ParkayTable`][]: High-level [`TableProvider`](datafusion_catalog::TableProvider)
//!   wrapping `DataFusion`'s [`ListingTable`](datafusion_catalog_listing::ListingTable) for
//!   single files, directories, and object-store prefixes.
//! - [`ParkayFormat`][] / [`ParkayFormatFactory`][]:
//!   [`FileFormat`](datafusion_datasource::file_format::FileFormat) and
//!   [`FileFormatFactory`](datafusion_datasource::file_format::FileFormatFactory)
//!   implementations for schema/statistics inference, SQL `CREATE EXTERNAL TABLE`, `COPY TO`,
//!   `INSERT INTO`, and physical plan construction.
//! - [`ParkaySource`][]: [`FileSource`](datafusion_datasource::file::FileSource)
//!   implementation supporting native `Morselizer` I/O, nested struct projection pruning,
//!   virtual `file_row_index()` columns, static & dynamic filter pushdown, reverse
//!   row-group sort pushdown, byte-range repartitioning, and two-phase lazy column fetching.
//! - [`ParkaySink`][] / [`ObjectStoreWriter`][]:
//!   [`FileSink`](datafusion_datasource::file_sink_config::FileSink) and pipelined multipart
//!   [`AsyncFileWriter`](parkay_arrow::AsyncFileWriter) adapter for writing Parquet files to
//!   [`object_store::ObjectStore`].
//! - [`ParkayAccessPlan`][] / [`RowGroupAccess`][]: External row-group and row-range
//!   selection plans attachable to `PartitionedFile::extensions`.
//! - [`ParkayFileReaderFactory`][] / [`DefaultParkayFileReaderFactory`][] /
//!   [`ParkayFileSchemaProvider`][]: Low-level I/O and schema-derivation extension hooks.
//! - [`ParkayFileMetrics`][]: Standard `DataFusion` 56 per-file execution metrics.
//! - [`ObjectStoreReader`][]: [`AsyncFileReader`](parkay_arrow::AsyncFileReader) adapter
//!   backed by [`object_store::ObjectStore`].
//! - [`ParkayOptions`][]: Reader, schema, pruning, and I/O coalescing options.
//!
//! # Quick Start
//!
//! ```no_run
//! use std::sync::Arc;
//! use datafusion::prelude::SessionContext;
//! use parkay_datafusion::{ParkayOptions, ParkayTable};
//!
//! # async fn example() -> Result<(), Box<dyn std::error::Error>> {
//! let ctx = SessionContext::new();
//! let options = ParkayOptions::new().with_force_view_types(true);
//! let table = ParkayTable::try_from_path_with_options(&ctx.state(), "data.parquet", options).await?;
//! ctx.register_table("events", Arc::new(table))?;
//! let batches = ctx.sql("SELECT COUNT(*) FROM events").await?.collect().await?;
//! # let _ = batches;
//! # Ok(())
//! # }
//! ```

#![warn(
    missing_debug_implementations,
    missing_docs,
    unnameable_types,
    unreachable_pub,
    clippy::cognitive_complexity,
    clippy::print_stderr,
    clippy::print_stdout
)]

mod format;
mod options;
pub mod read;
mod table;
pub mod write;

pub use format::{ParkayFormat, ParkayFormatFactory};
pub use options::ParkayOptions;
#[cfg(feature = "encryption")]
pub use parkay_arrow::{
    AesKey, CipherMode, CryptoError, FileDecryptionProperties, FileEncryptionProperties,
    KeyRetriever,
};
#[cfg(feature = "encryption")]
pub use read::ParkayEncryptionFactory;
pub use read::{
    DefaultParkayFileReaderFactory, ObjectStoreReader, ParkayAccessPlan, ParkayFileMetrics,
    ParkayFileReaderFactory, ParkayFileSchemaProvider, ParkaySource, ParkayVirtualColumn,
    ROW_GROUP_INDEX_EXTENSION_NAME, ROW_NUMBER_EXTENSION_NAME, RowGroupAccess,
};
pub use table::ParkayTable;
pub use write::{
    OBJECT_STORE_WRITER_CHUNK_SIZE_DEFAULT, OBJECT_STORE_WRITER_MAX_CONCURRENCY_DEFAULT,
    ObjectStoreWriter, ParkaySink, lex_requirement_to_sorting_columns,
};

// Keep public types Send + Sync so DataFusion can share them across execution partitions.
const _: () = {
    const fn movable_and_shareable<T: Send + Sync>() {}
    const fn movable<T: Send>() {}
    movable_and_shareable::<DefaultParkayFileReaderFactory>();
    movable_and_shareable::<ObjectStoreReader>();
    movable_and_shareable::<ParkayAccessPlan>();
    movable_and_shareable::<ParkayFileMetrics>();
    movable_and_shareable::<ParkayFormat>();
    movable_and_shareable::<ParkayFormatFactory>();
    movable_and_shareable::<ParkayOptions>();
    movable_and_shareable::<ParkaySource>();
    movable_and_shareable::<ParkayTable>();
    movable_and_shareable::<ParkayVirtualColumn>();
    movable_and_shareable::<RowGroupAccess>();
    movable_and_shareable::<ParkaySink>();
    movable::<ObjectStoreWriter>();
};
