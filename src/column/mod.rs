//! Reading column chunks: from the bytes of one chunk to values in buffers the caller
//! owns.
//!
//! A caller opens a file and extracts a chunk's [`Location`](crate::metadata::Location)
//! with [`metadata`](crate::metadata), builds a [`Chunk`] from it, fetches the bytes of
//! [`Chunk::byte_range`], and reads them with a [`ColumnReader`] and a [`Codecs`] into
//! a [`ColumnOutput`]. Nothing here performs I/O or starts a thread.
//!
//! Reads required and nullable flat `INT32`, `INT64`, `FLOAT`, `DOUBLE`,
//! `FIXED_LEN_BYTE_ARRAY` (as stored, of any `type_length` above 0), and `BYTE_ARRAY`
//! columns encoded with `PLAIN`, `RLE_DICTIONARY`, or `PLAIN_DICTIONARY` (with RLE
//! definition levels); `INT96` columns, converted to nanoseconds since the Unix epoch;
//! decimals in `FIXED_LEN_BYTE_ARRAY` and `BYTE_ARRAY`, converted to 16- or 32-byte
//! little-endian integers; and `BOOLEAN` columns encoded with `PLAIN` (into an Arrow
//! bitmap). Pages may be uncompressed or compressed with Snappy, Gzip, Brotli, Zstd, LZ4
//! raw, or LZ4 in Hadoop framing, with CRC-32 page checksum verification on by default,
//! optional UTF-8 validation (`simdutf8`), and optional zero-materialization
//! dictionary-codes output (`ReadOptions::with_dictionary_codes`); everything else is
//! reported as [`Unsupported`]. [`Chunk::values_layout`] says how a chunk's rows are laid
//! out in the output: Arrow's physical layout for the column.
//!
//! # How to read this module
//!
//! - `chunk.rs`: [`Chunk`], what is known about a chunk before reading it, and
//!   [`ValuesLayout`]. A chunk's value form is the one fact the read path branches on:
//!   its stored form (how its PLAIN pages hold a value, which page sizes and skips go by)
//!   and the output form a read writes, the same or a conversion of it chosen once in
//!   [`Chunk::new`].
//! - `conversion.rs`: PLAIN values converted to an output form other than their stored
//!   one as they are decoded (`INT96` timestamps and decimals). A dictionary is converted
//!   once as it is loaded, so its pages are gathered as any fixed-width dictionary's.
//! - `options.rs`: [`ReadOptions`], explicit choices per chunk.
//! - `output.rs`: [`ChunkBytes`], [`ColumnOutput`], and [`Progress`].
//! - `reader.rs`: [`ColumnReader`], chunk-level orchestration across pages.
//! - `framing.rs`: page-header validation, V1 body framing, and level classification.
//! - `dictionary.rs`: reader-owned power-of-two dictionary storage and dictionary
//!   data-page decoding (fixed-width, `BYTE_ARRAY`, and narrow codes).
//! - `page.rs`: one data page: preparing it once, the one place levels become validity,
//!   dispatching each step's rows to their decoder, and passing over rows a skip counted.
//! - `plain.rs`: PLAIN values decoded as they are stored (fixed-width, bits, and byte
//!   arrays), and the PLAIN cursor a skip moves.
//! - `errors.rs`: the errors.
//!
//! Page framing is in `crate::page`, and decoding kernels are in `crate::kernel`. The
//! design is in `docs/subsystems/columns.md`.

mod chunk;
mod conversion;
mod dictionary;
mod errors;
mod framing;
mod options;
mod output;
mod page;
mod plain;
mod reader;

pub use chunk::{Chunk, ValuesLayout};
pub use errors::{ChunkError, ReadError, Unsupported};
pub use options::ReadOptions;
pub use output::{ChunkBytes, ColumnOutput, Progress, Stopped};
pub use reader::ColumnReader;

// A read takes the decompressors and can fail with a page or RLE error, so those types
// are part of this module's API even though page framing and kernels are not.
pub use crate::kernel::RleError;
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
    movable_and_shareable::<RleError>();
    movable_and_shareable::<crate::Limits>();
    movable_and_shareable::<crate::metadata::Metadata>();
    movable_and_shareable::<crate::metadata::Schema>();
    movable_and_shareable::<crate::metadata::ChunkFacts>();
};
