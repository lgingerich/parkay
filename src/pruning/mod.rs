//! Sans-I/O decoders for Parquet page indexes ([`OffsetIndex`], [`ColumnIndex`]) and
//! pruning structures.
//!
//! Each decoder owns reusable flat buffers so a caller can decode indexes across many
//! column chunks without per-page or steady-state heap allocations.

mod column_index;
mod offset_index;

pub use crate::errors::{IndexError, IndexStructure};
pub use crate::types::BoundaryOrder;
pub use column_index::ColumnIndex;
pub use offset_index::{OffsetIndex, PageLocation};
