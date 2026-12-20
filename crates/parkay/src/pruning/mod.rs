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
use crate::limits::Limits;
use crate::thrift::{CompactReader, ElementType, read_list_len, read_non_negative_i64};
pub use crate::types::BoundaryOrder;
pub use bloom::{BloomFilter, BloomFilterHeader};
pub use column_index::ColumnIndex;
pub use offset_index::{OffsetIndex, PageLocation};
pub use predicate::{FloatOrder, Predicate, PruneResult, Value, bytes_contains, bytes_like_match};
pub use stats::{ColumnPruner, PageSelection};
pub use trust::can_trust_statistics_bounds;

/// Ceiling on upfront element reservations before decoding a Thrift list.
///
/// Caps initial capacity so a bogus list header in a large page-index buffer fails on the
/// first invalid element after reserving at most ~96 KiB (`4096 * size_of::<PageLocation>()`),
/// while real column chunks with up to 4,096 data pages remain reallocation-free and larger
/// valid indexes grow geometrically as entries decode.
const INITIAL_LIST_RESERVE_MAX: usize = 4096;

/// Computes a bounded upfront reservation count for a Thrift list of `count` elements,
/// where each valid encoded element occupies at least `min_encoded_size` bytes on the wire.
fn bounded_list_reserve(count: u32, remaining_size: usize, min_encoded_size: usize) -> usize {
    debug_assert!(min_encoded_size > 0);
    (count as usize)
        .min(remaining_size / min_encoded_size)
        .min(INITIAL_LIST_RESERVE_MAX)
}

/// Checks that a serialized page-index payload fits within [`Limits::page_index_size_max`].
fn check_page_index_size(bytes: &[u8], limits: &Limits) -> Result<(), IndexError> {
    let limit = limits.page_index_size_max();
    if bytes.len() > limit as usize {
        return Err(IndexError::TooLarge {
            size: bytes.len() as u64,
            limit,
        });
    }
    Ok(())
}

/// Decodes a Thrift `list<i64>` whose entries must all be non-negative.
fn decode_non_negative_i64_list(
    reader: &mut CompactReader<'_>,
    structure: IndexStructure,
    field: u8,
    out: &mut Vec<u64>,
) -> Result<(), IndexError> {
    let count = read_list_len(reader, ElementType::I64, |offset| {
        IndexError::InvalidValue {
            structure,
            field,
            offset,
        }
    })?;
    out.reserve(bounded_list_reserve(count, reader.remaining_size(), 1));
    for _ in 0..count {
        let value = read_non_negative_i64(reader, |pos| IndexError::InvalidValue {
            structure,
            field,
            offset: pos,
        })?;
        out.push(value);
    }
    Ok(())
}
