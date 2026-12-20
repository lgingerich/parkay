//! Zero-copy Apache Arrow adapter for [`parkay`].
//!
//! `parkay-arrow` builds Apache Arrow [`RecordBatch`](arrow_array::RecordBatch) values
//! directly on top of [`parkay`]'s sans-I/O column reader without copying decoded value,
//! offset, view, or validity buffers.
//!
//! # Quick Start
//!
//! ```no_run
//! use parkay_arrow::{
//!     ArrowReaderOptions, ColumnFilter, ParquetRecordBatchReaderBuilder, Projection, RowFilter,
//! };
//!
//! # fn example(path: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
//! let filter = RowFilter::single(ColumnFilter::gt("id", 100_i64));
//! let reader = ParquetRecordBatchReaderBuilder::from_path_with_options(
//!     path,
//!     ArrowReaderOptions::new(),
//! )?
//! .with_projection(&Projection::names(["id", "name"]))?
//! .with_filter(&filter)?
//! .with_batch_size(8192)
//! .with_limit(1000)
//! .build()?;
//!
//! for batch in reader {
//!     let batch = batch?;
//!     let _rows = batch.num_rows();
//! }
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

mod array;
#[cfg(feature = "async")]
mod async_reader;
mod decoder;
mod error;
mod filter;
mod metrics;
mod reader;
mod schema;
mod selection;
pub(crate) mod unchecked;
mod variant;

#[cfg(feature = "async")]
pub use async_reader::{
    AsyncFileReader, BoxFuture, CoalesceConfig, ParquetRecordBatchStream,
    ParquetRecordBatchStreamBuilder,
};
pub use decoder::{ChunkDataSource, RowGroupDecoder};
pub use error::ArrowError;
pub use filter::{
    BatchPredicate, ColumnFilter, DynamicRowFilter, FilterPredicate, FilterValue, FloatOrder,
    RowFilter,
};
pub use metrics::ArrowReaderMetrics;
#[cfg(feature = "encryption")]
pub use parkay::crypto::{AesKey, CryptoError, FileDecryptionProperties, KeyRetriever};
pub use reader::{
    ArrowReaderOptions, ChunkReader, FileChunkReader, ParquetFile, ParquetPushDecoder,
    ParquetPushDecoderBuilder, ParquetRecordBatchReader, ParquetRecordBatchReaderBuilder, ReadStep,
    plan_row_group_morsels,
};
pub use schema::{ArrowSchemaOptions, ArrowSchemaPlan, DictionaryPolicy, Projection};
pub use selection::RowGroupMorsel;
pub use variant::unshred_variant_array;

// Keep public types Send + Sync so callers can move readers/errors freely across threads.
const _: () = {
    const fn movable_and_shareable<T: Send + Sync>() {}
    movable_and_shareable::<ArrowError>();
    movable_and_shareable::<ArrowReaderMetrics>();
    movable_and_shareable::<ArrowReaderOptions>();
    movable_and_shareable::<ArrowSchemaOptions>();
    movable_and_shareable::<ArrowSchemaPlan>();
    movable_and_shareable::<ColumnFilter>();
    movable_and_shareable::<DictionaryPolicy>();
    movable_and_shareable::<FilterPredicate>();
    movable_and_shareable::<FilterValue>();
    movable_and_shareable::<FloatOrder>();
    movable_and_shareable::<Projection>();
    movable_and_shareable::<RowFilter>();
    movable_and_shareable::<RowGroupMorsel>();
    movable_and_shareable::<RowGroupDecoder>();
    movable_and_shareable::<FileChunkReader>();
    movable_and_shareable::<ParquetFile>();
    movable_and_shareable::<ParquetPushDecoderBuilder>();
    movable_and_shareable::<ParquetPushDecoder>();
    movable_and_shareable::<ReadStep>();
    movable_and_shareable::<ParquetRecordBatchReaderBuilder<bytes::Bytes>>();
    movable_and_shareable::<ParquetRecordBatchReader<bytes::Bytes>>();
};

#[cfg(feature = "async")]
const _: () = {
    const fn movable<T: Send>() {}
    const fn unpin_stream<T: Send + Unpin>() {}
    movable::<CoalesceConfig>();
    movable::<ParquetRecordBatchStreamBuilder<bytes::Bytes>>();
    unpin_stream::<ParquetRecordBatchStream<bytes::Bytes>>();
};
