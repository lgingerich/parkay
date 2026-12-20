//! Apache Arrow Parquet writer built on [`parkay::write`].
//!
//! Provides three writer surfaces mirroring `parkay_arrow::read`:
//! - [`ArrowPushEncoder`]: sans-I/O push encoder yielding owned [`bytes::Bytes`] chunks.
//! - [`ArrowWriter`]: synchronous writer over any [`std::io::Write`].
//! - `AsyncArrowWriter` (behind the `async` feature): runtime-agnostic async writer over
//!   any `AsyncFileWriter`.
//!
//! This entire module forbids `unsafe` code and never imports `parkay_arrow::read`.

#![deny(unsafe_code)]

mod array;
#[cfg(feature = "async")]
mod async_writer;
mod metrics;
mod options;
mod push;
mod writer;

#[cfg(feature = "async")]
pub use async_writer::{AsyncArrowWriter, AsyncFileWriter, WriteBoxFuture};
pub use metrics::ArrowWriterMetrics;
pub use options::{ArrowWriterOptions, ROOT_SCHEMA_NAME_DEFAULT, WRITE_BATCH_SIZE_DEFAULT};
pub use push::{ArrowPushEncoder, FinishedFileMeta};
pub use writer::ArrowWriter;
