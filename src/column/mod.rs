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
//! columns encoded with `PLAIN`, `RLE_DICTIONARY`, or `PLAIN_DICTIONARY`, the
//! fixed-width ones with `BYTE_STREAM_SPLIT`, `INT32` and `INT64` with
//! `DELTA_BINARY_PACKED`, `FLOAT` and `DOUBLE` with `ALP`, `BYTE_ARRAY` with
//! `DELTA_LENGTH_BYTE_ARRAY`, and `BYTE_ARRAY` and `FIXED_LEN_BYTE_ARRAY` with
//! `DELTA_BYTE_ARRAY`; `INT96` columns, converted to nanoseconds since the Unix epoch;
//! decimals in `FIXED_LEN_BYTE_ARRAY` and `BYTE_ARRAY`, converted to 16- or 32-byte
//! little-endian integers; and `BOOLEAN` columns encoded with `PLAIN` or `RLE` (into an
//! Arrow bitmap). Definition levels are `RLE`, or the deprecated `BIT_PACKED` in version
//! 1 pages. Pages may be uncompressed or compressed with Snappy, Gzip, Brotli, Zstd, LZ4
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
//!   [`Chunk::new`]. It also says which type-specific encoding (`DELTA_BINARY_PACKED`,
//!   `ALP`, or `DELTA_BYTE_ARRAY`) its physical type allows beyond what its value form
//!   settles.
//! - `conversion.rs`: values converted to an output form other than their stored one as
//!   they are decoded (`INT96` timestamps and decimals). A dictionary is converted once
//!   as it is loaded, so its pages are gathered as any fixed-width dictionary's.
//! - `dense_blocks.rs`: the block-and-spread drivers for rows with nulls whose values
//!   are decoded rather than copied, one for fixed-width values and one for bits.
//! - `byte_stream_split.rs`: `BYTE_STREAM_SPLIT` pages, as stored or converted, sharing
//!   the PLAIN cursor and checks.
//! - `delta_binary_packed.rs`: `DELTA_BINARY_PACKED` pages of `INT32` and `INT64`: the
//!   stream's header checked against the page's levels, its values decoded or skipped,
//!   and its end checked at the page's last row.
//! - `alp.rs`: `ALP` pages of `FLOAT` and `DOUBLE`: the ALP header checked against the
//!   page's levels, its vectors decoded or skipped, and its end checked at the page's
//!   last row.
//! - `delta_length_byte_array.rs`: `DELTA_LENGTH_BYTE_ARRAY` pages of `BYTE_ARRAY`
//!   values (as stored or decimal): the lengths header checked against the page's levels,
//!   its values decoded or skipped, and the section's end checked at the page's last row.
//! - `delta_byte_array.rs`: `DELTA_BYTE_ARRAY` (prefix-encoded) pages of `BYTE_ARRAY`
//!   and `FIXED_LEN_BYTE_ARRAY` values (as stored or decimal), alike; the section's
//!   decoder and the value before its next, which a step or skip ends on and the next
//!   begins from, are the [`ColumnReader`]'s, reused from page to page.
//! - `rle_boolean.rs`: `RLE` `BOOLEAN` pages: the length prefix checked, the hybrid
//!   stream decoded into the values bitmap or skipped, and its end checked at the page's
//!   last row.
//! - `options.rs`: [`ReadOptions`], explicit choices per chunk.
//! - `output.rs`: [`ChunkBytes`], [`ColumnOutput`], and [`Progress`].
//! - `reader.rs`: [`ColumnReader`], chunk-level orchestration across pages.
//! - `framing.rs`: page-header validation, where a page's encoding is held to the
//!   chunk's values and resolved into what the page decodes to, V1 body framing (`RLE`
//!   levels behind their length, or `BIT_PACKED` ones), and level classification.
//! - `dictionary.rs`: reader-owned power-of-two dictionary storage and the
//!   dictionary-encoded step (fixed-width, `BYTE_ARRAY`, and narrow codes).
//! - `prepare.rs`: preparing one data page once: its body fetched, checksummed, and
//!   decompressed (into the reader's scratch, or straight into the caller's values), and
//!   its levels framed and classified.
//! - `page.rs`: one prepared data page: the one place levels become validity, the one
//!   `match` a step on the page's encoding, and passing over rows a skip counted.
//! - `plain.rs`: the PLAIN step (fixed-width values, converted ones, bits, and byte
//!   arrays), and the PLAIN cursor a skip moves.
//! - `errors.rs`: the errors.
//!
//! Page framing is in `crate::page`, and decoding kernels are in `crate::kernel`. The
//! design is in `docs/subsystems/columns.md`.

mod alp;
mod byte_stream_split;
mod chunk;
mod conversion;
mod delta_binary_packed;
mod delta_byte_array;
mod delta_length_byte_array;
mod dense_blocks;
mod dictionary;
mod errors;
mod framing;
mod options;
mod output;
mod page;
mod plain;
mod prepare;
mod reader;
mod rle_boolean;

pub use chunk::{Chunk, ValuesLayout};
pub use errors::{ChunkError, ReadError, Unsupported};
pub use options::ReadOptions;
pub use output::{ChunkBytes, ColumnOutput, Progress, Stopped};
pub use reader::ColumnReader;

// A read takes the decompressors and can fail with a page, RLE, delta, or ALP error, so
// those types are part of this module's API even though page framing and kernels are not.
pub use crate::kernel::{AlpError, DeltaByteArrayError, DeltaError, RleError};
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
    movable_and_shareable::<DeltaError>();
    movable_and_shareable::<DeltaByteArrayError>();
    movable_and_shareable::<AlpError>();
    movable_and_shareable::<crate::Limits>();
    movable_and_shareable::<crate::metadata::Metadata>();
    movable_and_shareable::<crate::metadata::Schema>();
    movable_and_shareable::<crate::metadata::ChunkFacts>();
};
