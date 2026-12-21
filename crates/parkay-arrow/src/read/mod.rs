//! Zero-copy Apache Arrow Parquet reader subsystems.

pub(crate) mod array;
#[cfg(feature = "async")]
pub(crate) mod async_reader;
pub(crate) mod decoder;
pub(crate) mod filter;
pub(crate) mod metrics;
pub(crate) mod reader;
pub(crate) mod schema;
pub(crate) mod selection;
pub(crate) mod unchecked;

#[cfg(feature = "async")]
pub use async_reader::{
    AsyncFileReader, BoxFuture, CoalesceConfig, ParquetRecordBatchStream,
    ParquetRecordBatchStreamBuilder,
};
pub use decoder::{ChunkDataSource, RowGroupDecoder};
pub use filter::{
    BatchPredicate, ColumnFilter, DynamicRowFilter, FilterPredicate, FilterValue, FloatOrder,
    RowFilter,
};
pub use metrics::ArrowReaderMetrics;
pub use reader::{
    ArrowReaderOptions, ChunkReader, FileChunkReader, ParquetFile, ParquetPushDecoder,
    ParquetPushDecoderBuilder, ParquetRecordBatchReader, ParquetRecordBatchReaderBuilder, ReadStep,
    plan_row_group_morsels,
};
pub use schema::{ArrowSchemaOptions, ArrowSchemaPlan, DictionaryPolicy, Projection};
pub use selection::RowGroupMorsel;
