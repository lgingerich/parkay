//! Sans-I/O reading of one Parquet column chunk into caller-owned Arrow-layout buffers.
//!
//! Build a [`Chunk`] from [`metadata`](crate::read::metadata), fetch [`Chunk::byte_range`], and
//! read it with [`ColumnReader`] and [`Codecs`] into a [`ColumnOutput`]. Nothing here
//! performs I/O or starts threads; [`Chunk::values_layout`] describes the output buffer
//! layout, and unsupported format features return [`Unsupported`].
//!
//! - `batch.rs`: `BatchTarget`, caller-buffer validation, per-step slicing, and commit
//!   for one read call.
//! - `chunk.rs`: [`Chunk`], [`ValuesLayout`], `ChunkPlan`, and once-per-chunk
//!   stored/output form selection.
//! - `layout/`: Arrow physical-layout adapters (`ValuesTarget`, `Step`, byte-array
//!   offsets + UTF-8 validation, INT96/decimal conversions, dictionary buffers/gather,
//!   nullable block staging).
//! - `levels/`: page definition-level classification, leaf/ancestor validity bitmaps,
//!   `OutputFull` level rewind, and shared level-stream primitives (`source.rs`).
//! - `options.rs`: [`ReadOptions`] (checksums, UTF-8 validation, dictionary codes).
//! - `output.rs`: [`AncestorOutput`], [`ChunkBytes`], [`ColumnOutput`], [`Progress`], and
//!   [`Stopped`].
//! - `page/`: one page read a step at a time: header validation against the chunk
//!   (`header.rs`), body preparation (`prepare.rs`), the per-encoding values cursors and
//!   step dispatch (`values/`), and the active page with lazy dictionary loading (`mod.rs`).
//! - `predicate.rs`: `PreparedPredicate` validation and evaluation over dictionary entries
//!   and staged blocks.
//! - `reader/`: [`ColumnReader`], chunk-level orchestration across pages (`mod.rs`),
//!   `OffsetIndex`-indexed page skipping (`indexed.rs`), selection-aware decoding
//!   (`selected.rs`), and predicate filtering (`filter.rs`).
//! - `repeated/`: bulk 64-entry repeated-column level-to-offset/validity walk (`block.rs`,
//!   `walk.rs`).
//! - `selection.rs`: [`RowSelection`], [`RowSelectionMut`], and per-page selection
//!   strategy heuristics.
//!
//! Public errors live in [`crate::errors`] (re-exported below). Lower layers live in `page`,
//! `encoding`, and `primitives`; see `docs/subsystems/columns.md`.

mod batch;
mod chunk;
mod layout;
mod levels;
mod options;
mod output;
mod page;
mod predicate;
mod reader;
mod repeated;
mod selection;

pub use chunk::{Chunk, ValuesLayout};
pub use layout::DictionaryCodeWidth;
pub use options::{BinaryLayout, ReadOptions};
pub use output::{
    AncestorOutput, AncestorState, ChunkBytes, ColumnOutput, FilterProgress, OutputBuffer,
    OutputState, OwnedViewBuffer, Progress, SelectionProgress, Stopped, ViewBuffer,
};
pub use reader::ColumnReader;
pub use selection::{RowSelection, RowSelectionMut};

// A read takes the decompressors and can fail with chunk, read, page, RLE, delta, or ALP
// errors, so those types are part of this module's API.
pub use crate::errors::{
    AlpError, ChunkError, ColumnUnsupported as Unsupported, DeltaByteArrayError, DeltaError,
    PageError, PageReadError, PageStructure, ReadError, RleError,
};
pub use crate::page::Codecs;

impl From<crate::encoding::DeltaValuesError> for PageReadError {
    fn from(error: crate::encoding::DeltaValuesError) -> Self {
        match error {
            crate::encoding::DeltaValuesError::Delta(error) => Self::Delta(error),
            crate::encoding::DeltaValuesError::ByteArray(error) => Self::DeltaByteArray(error),
        }
    }
}
