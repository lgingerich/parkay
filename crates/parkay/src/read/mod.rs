//! Sans-I/O Parquet reading subsystems.
//!
//! - [`metadata`]: lazy footer opening, schema validation, and batched chunk-fact extraction.
//! - [`pruning`]: single-column row-group, page-index, and Bloom-filter predicate pruning.
//! - [`mod@column`]: sans-I/O column chunk reading, selection-aware decoding, and predicate filtering.

pub mod column;
pub mod metadata;
pub mod pruning;
