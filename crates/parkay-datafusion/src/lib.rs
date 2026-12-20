//! Apache `DataFusion` integration for [`parkay`] and [`parkay_arrow`].
//!
//! `parkay-datafusion` plugs Parkay's zero-copy asynchronous Parquet reader into
//! `DataFusion`'s [`FileFormat`](datafusion_datasource::file_format::FileFormat),
//! [`FileSource`](datafusion_datasource::file::FileSource), and
//! [`TableProvider`](datafusion_catalog::TableProvider) traits with zero runtime
//! dependency on `arrow-rs`'s `parquet` crate.
//!
//! # Main Entry Points
//!
//! - [`ParkayTable`][]: High-level [`TableProvider`](datafusion_catalog::TableProvider)
//!   wrapping `DataFusion`'s [`ListingTable`](datafusion_catalog_listing::ListingTable) for
//!   single files, directories, and object-store prefixes.
//! - [`ParkayFormat`][]: [`FileFormat`](datafusion_datasource::file_format::FileFormat)
//!   implementation for schema/statistics inference and physical plan construction.
//! - [`ParkaySource`][]: [`FileSource`](datafusion_datasource::file::FileSource)
//!   implementation supporting projection pushdown, static & dynamic filter pushdown,
//!   byte-range repartitioning, and two-phase lazy column fetching.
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

mod coercion;
mod filter;
mod format;
mod morsel;
mod options;
mod projection;
mod pruning;
mod reader;
mod source;
mod stats;
mod table;

pub use format::{ParkayFormat, ParkayFormatFactory};
pub use options::ParkayOptions;
#[cfg(feature = "encryption")]
pub use parkay_arrow::{AesKey, CryptoError, FileDecryptionProperties, KeyRetriever};
pub use reader::ObjectStoreReader;
pub use source::ParkaySource;
pub use table::ParkayTable;

// Keep public types Send + Sync so DataFusion can share them across execution partitions.
const _: () = {
    const fn movable_and_shareable<T: Send + Sync>() {}
    movable_and_shareable::<ObjectStoreReader>();
    movable_and_shareable::<ParkayFormat>();
    movable_and_shareable::<ParkayFormatFactory>();
    movable_and_shareable::<ParkayOptions>();
    movable_and_shareable::<ParkaySource>();
    movable_and_shareable::<ParkayTable>();
};
