//! Sans-I/O Parquet writer: zero hidden I/O, zero internal threads, caller-owned
//! reusable buffers, and `Send + Sync` types throughout.
//!
//! - [`ColumnWriter`]: encodes batches for one leaf column into a caller-supplied
//!   [`ChunkBuffer`], producing [`FinishedChunk`] (`dictionary_page_bytes` +
//!   `data_page_bytes`).
//! - [`Compressors`]: reusable codec contexts and shared scratch buffers shared across
//!   columns on one worker thread.
//! - [`FileWriter`] / [`RowGroupWriter`]: tracks file byte offsets, validates chunk order
//!   and row counts, and emits the contiguous Parquet tail.

mod column;
mod dictionary;
mod file;
mod input;
mod levels;
mod options;
mod selector;
mod stats;

pub use crate::errors::WriteError;
pub use crate::page::{BrotliLevel, Compression, Compressors, GzipLevel, ZstdLevel};
pub use column::{ChunkBuffer, ColumnWriter, FinishedChunk, FinishedChunkMeta};
#[cfg(feature = "encryption")]
pub use file::PARQUET_ENCRYPTED_MAGIC;
pub use file::{FileWriter, PARQUET_MAGIC, RowGroupWriter};
pub use input::{
    BitSlice, ColumnInput, DecimalInputWidth, DictionaryKeyWidth, DictionaryValuesInput,
    NarrowIntInput, ValidityInput, ValuesInput,
};
pub use options::{
    BLOOM_FILTER_FPP_DEFAULT, BLOOM_FILTER_MAX_BYTES_DEFAULT, BloomFilterOptions,
    ColumnWriterOptions, CompatibilityProfile, DATA_PAGE_ROW_COUNT_LIMIT_DEFAULT,
    DATA_PAGE_SIZE_TARGET_DEFAULT, DICTIONARY_ENTRY_COUNT_LIMIT_DEFAULT,
    DICTIONARY_PAGE_SIZE_LIMIT_DEFAULT, EncodingPolicy, PageVersion,
    ROW_GROUP_ROW_COUNT_LIMIT_DEFAULT, ROW_GROUP_SIZE_TARGET_DEFAULT,
    STATISTICS_TRUNCATE_LENGTH_DEFAULT, SortingColumn, StatisticsLevel, WriterOptions,
};
