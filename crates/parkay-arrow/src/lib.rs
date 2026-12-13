//! Zero-copy Apache Arrow adapter for [`parkay`].
//!
//! `parkay-arrow` builds Apache Arrow [`RecordBatch`](arrow_array::RecordBatch) values
//! directly on top of [`parkay`]'s sans-I/O column reader without copying decoded value,
//! offset, view, or validity buffers.

#![warn(
    missing_debug_implementations,
    missing_docs,
    unnameable_types,
    unreachable_pub,
    clippy::cognitive_complexity,
    clippy::print_stderr,
    clippy::print_stdout
)]

mod array;
pub mod decoder;
pub mod error;
pub mod reader;
pub mod schema;
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "nested and dictionary wrappers wired in Increments 3.4-3.5"
    )
)]
pub(crate) mod unchecked;

pub use decoder::{ChunkDataSource, RowGroupDecoder};
pub use error::ArrowError;
pub use reader::{
    ChunkReader, FileChunkReader, ParquetRecordBatchReader, ParquetRecordBatchReaderBuilder,
};
pub use schema::{ArrowSchemaOptions, ArrowSchemaPlan, DictionaryPolicy, Projection};

// Keep public types Send + Sync so callers can move readers/errors freely across threads.
const _: () = {
    const fn movable_and_shareable<T: Send + Sync>() {}
    movable_and_shareable::<ArrowError>();
    movable_and_shareable::<ArrowSchemaOptions>();
    movable_and_shareable::<ArrowSchemaPlan>();
    movable_and_shareable::<DictionaryPolicy>();
    movable_and_shareable::<Projection>();
    movable_and_shareable::<RowGroupDecoder>();
    movable_and_shareable::<FileChunkReader>();
    movable_and_shareable::<ParquetRecordBatchReaderBuilder<bytes::Bytes>>();
    movable_and_shareable::<ParquetRecordBatchReader<bytes::Bytes>>();
};
