//! Reading column chunks: from the bytes of one chunk to values in buffers the caller
//! owns.
//!
//! A caller opens a file and extracts a chunk's [`Location`](crate::metadata::Location)
//! with [`metadata`](crate::metadata), builds a [`Chunk`] from it, fetches the bytes of
//! [`Chunk::byte_range`], and reads them with a [`ColumnReader`] into a
//! [`ColumnOutput`]. Nothing here performs I/O or starts a thread.
//!
//! So far this reads required `INT32`, `INT64`, `FLOAT`, and `DOUBLE` columns stored
//! PLAIN and uncompressed; everything else is reported as [`Unsupported`].
//!
//! # How to read this module
//!
//! - `chunk.rs`: [`Chunk`], what is known about a chunk before reading it.
//! - `output.rs`: [`ChunkBytes`], [`ColumnOutput`], and [`Progress`].
//! - `reader.rs`: [`ColumnReader`], which holds all the branching.
//! - `errors.rs`: the errors.
//!
//! Page framing is in `crate::page`. The design is in `docs/subsystems/columns.md`.

mod chunk;
mod errors;
mod output;
mod reader;

pub use chunk::Chunk;
pub use errors::{ChunkError, ReadError, Unsupported};
pub use output::{ChunkBytes, ColumnOutput, Progress, Stopped};
pub use reader::ColumnReader;

// A read error can hold a page error, so the page error types are part of this module's
// API even though page framing is not.
pub use crate::page::{PageError, PageStructure};
