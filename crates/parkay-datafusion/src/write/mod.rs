//! `DataFusion` Parquet writing subsystem (`ParkaySink` and `ObjectStoreWriter`).
//!
//! Strictly isolated from `parkay_datafusion::read` (enforced by `xtask/src/layers.rs`).

mod sink;
mod writer;

pub use sink::{ParkaySink, lex_requirement_to_sorting_columns};
pub use writer::{
    OBJECT_STORE_WRITER_CHUNK_SIZE_DEFAULT, OBJECT_STORE_WRITER_MAX_CONCURRENCY_DEFAULT,
    ObjectStoreWriter,
};
