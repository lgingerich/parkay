//! Sans-I/O decoders for Parquet page indexes ([`OffsetIndex`], [`ColumnIndex`]) and
//! Bloom filters ([`BloomFilterHeader`], [`BloomFilter`]).
//!
//! Page-index decoders own reusable flat buffers so a caller can decode indexes across
//! many column chunks without per-page or steady-state heap allocations; [`BloomFilter`]
//! borrows its bitset directly from the caller's byte slice.

mod bloom;
mod column_index;
mod offset_index;

pub use crate::errors::{IndexError, IndexStructure};
pub use crate::types::BoundaryOrder;
pub use bloom::{BloomFilter, BloomFilterHeader};
pub use column_index::ColumnIndex;
pub use offset_index::{OffsetIndex, PageLocation};
