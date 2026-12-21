//! Single-column row-group, page-index, and Bloom-filter predicate pruning.
//!
//! Consumes [`crate::read::metadata`], [`crate::schema`], and [`crate::index`] through
//! their public APIs and evaluates closed single-column [`Predicate`]s under Parquet's
//! fail-closed statistics trust rules.

mod predicate;
mod stats;
mod trust;

pub use predicate::{FloatOrder, Predicate, PruneResult, Value, bytes_contains, bytes_like_match};
pub use stats::{ColumnPruner, PageSelection};
pub use trust::can_trust_statistics_bounds;
