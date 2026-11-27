//! Reading column chunks: from the bytes of one chunk to values in buffers the caller
//! owns.
//!
//! A caller opens a file and extracts a chunk's [`Location`](crate::metadata::Location)
//! with [`metadata`](crate::metadata), builds a [`Chunk`] from it, fetches the bytes of
//! [`Chunk::byte_range`], and reads them with a [`ColumnReader`] and a [`Codecs`] into
//! a [`ColumnOutput`]. Nothing here performs I/O or starts a thread.
//!
//! So far this reads required `INT32`, `INT64`, `FLOAT`, and `DOUBLE` columns stored
//! PLAIN, uncompressed or compressed with Snappy, Zstd, LZ4 raw, or LZ4 in Hadoop
//! framing, with CRC-32 page checksum verification on by default; everything else is
//! reported as [`Unsupported`].
//!
//! # How to read this module
//!
//! - `chunk.rs`: [`Chunk`], what is known about a chunk before reading it.
//! - `options.rs`: [`ReadOptions`], explicit choices per chunk.
//! - `output.rs`: [`ChunkBytes`], [`ColumnOutput`], and [`Progress`].
//! - `reader.rs`: [`ColumnReader`], which holds all the branching.
//! - `errors.rs`: the errors.
//!
//! Page framing is in `crate::page`. The design is in `docs/subsystems/columns.md`.

mod chunk;
mod errors;
mod options;
mod output;
mod reader;

pub use chunk::Chunk;
pub use errors::{ChunkError, ReadError, Unsupported};
pub use options::ReadOptions;
pub use output::{ChunkBytes, ColumnOutput, Progress, Stopped};
pub use reader::ColumnReader;

// A read takes the decompressors and can fail with a page error, so those types are
// part of this module's API even though page framing is not.
pub use crate::page::{Codecs, PageError, PageStructure};

// Nothing a caller holds while reading shares state or is tied to a thread, so a
// scanner can hand each column chunk to any thread without the core changing. These
// fail to compile if a type stops being movable or shareable between threads.
const _: () = {
    const fn movable_and_shareable<T: Send + Sync>() {}
    movable_and_shareable::<Chunk>();
    movable_and_shareable::<ReadOptions>();
    movable_and_shareable::<ColumnReader>();
    movable_and_shareable::<Codecs>();
    movable_and_shareable::<Progress>();
    movable_and_shareable::<crate::Limits>();
    movable_and_shareable::<crate::metadata::Metadata>();
    movable_and_shareable::<crate::metadata::Schema>();
    movable_and_shareable::<crate::metadata::ChunkFacts>();
};
