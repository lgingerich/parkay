//! A high-performance Parquet reader and writer.
//!
//! So far Parkay opens files and reads their metadata (see [`metadata`]) and reads flat
//! column chunks (see [`mod@column`]). See `docs/design.md` for the design and
//! `ARCHITECTURE.md` for module boundaries.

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
mod limits;
pub mod metadata;

pub use limits::{
    FOOTER_SIZE_MAX_DEFAULT, Limits, PAGE_SIZE_MAX_DEFAULT, SCHEMA_DEPTH_MAX_DEFAULT,
};

// Internal modules are public only under the `internals` feature, so the fuzz targets
// and benchmarks (separate crates) can reach them. Not a stable API.
#[cfg(feature = "internals")]
#[doc(hidden)]
pub mod kernel;
#[cfg(not(feature = "internals"))]
#[expect(
    unreachable_pub,
    reason = "items are public only under the `internals` feature"
)]
mod kernel;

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
