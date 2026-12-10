//! Sans-I/O decoders for Parquet page indexes ([`OffsetIndex`], [`ColumnIndex`]) and
//! Bloom filters ([`BloomFilterHeader`], [`BloomFilter`]), plus single-column row-group,
//! page, and Bloom filter pruning ([`ColumnPruner`], [`Predicate`], [`Value`],
//! [`PruneResult`], [`PageSelection`]).
//!
//! Page-index decoders and [`PageSelection`] own reusable flat buffers so a caller can
//! decode and prune across many column chunks without per-page or steady-state heap
//! allocations; [`BloomFilter`] borrows its bitset directly from the caller's byte slice.

mod bloom;
mod column_index;
mod offset_index;
mod predicate;
mod stats;
mod trust;

pub use crate::errors::{IndexError, IndexStructure};
pub use crate::types::BoundaryOrder;
pub use bloom::{BloomFilter, BloomFilterHeader};
pub use column_index::ColumnIndex;
pub use offset_index::{OffsetIndex, PageLocation};
pub use predicate::{Predicate, PruneResult, Value};
pub use stats::PageSelection;
pub use trust::ColumnPruner;
