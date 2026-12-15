//! Shared sans-I/O row-group preparation helpers used by both synchronous
//! [`ParquetRecordBatchReader`](super::ParquetRecordBatchReader) and asynchronous
//! `ParquetRecordBatchStream`.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use parkay::Limits;
use parkay::column::ChunkBytes;
use parkay::metadata::{
    ChunkFacts, ChunkSlot, Columns, Metadata, PageIndexLocations, Request, Schema as ParquetSchema,
};
use parkay::pruning::OffsetIndex;

use crate::ArrowError;
use crate::decoder::{CompiledBatchPredicate, RowGroupDecoder};
use crate::filter::FilterPredicate;
use crate::filter::pipeline::check_page_index_limit;
use crate::schema::ArrowSchemaPlan;

/// Plans `OffsetIndex` byte-range fetches for `cols` in `rg_idx` that are not already
/// cached in `offset_indexes`, enforcing `limits.page_index_size_max()`.
pub(crate) fn plan_offset_index_fetches(
    metadata: &Metadata,
    cols: &[u32],
    rg_idx: u32,
    limits: &Limits,
    offset_indexes: &HashMap<u32, OffsetIndex>,
) -> Result<Vec<(u32, Range<u64>)>, ArrowError> {
    let missing_cols: Vec<u32> = cols
        .iter()
        .copied()
        .filter(|col| !offset_indexes.contains_key(col))
        .collect();
    if missing_cols.is_empty() {
        return Ok(Vec::new());
    }
    let mut facts = ChunkFacts::new();
    let request = Request::new(Columns::Indices(&missing_cols), rg_idx..rg_idx + 1)
        .with_page_index_locations();
    metadata.extract(&request, &mut facts)?;

    let mut to_fetch: Vec<(u32, Range<u64>)> = Vec::new();
    for (pos, &col_idx) in missing_cols.iter().enumerate() {
        let slot = ChunkSlot {
            row_group: 0,
            column: pos as u32,
        };
        if let Some(oi_range) = facts
            .page_index_locations(slot)
            .and_then(PageIndexLocations::offset_index)
        {
            check_page_index_limit(oi_range.size(), limits)?;
            to_fetch.push((col_idx, oi_range.offset()..oi_range.end()));
        }
    }
    Ok(to_fetch)
}

/// Decodes fetched `OffsetIndex` buffers for `cols` and inserts them into `offset_indexes`.
pub(crate) fn decode_projected_offset_indexes(
    cols: &[u32],
    fetched: Vec<Bytes>,
    rg_rows: u64,
    limits: &Limits,
    offset_indexes: &mut HashMap<u32, OffsetIndex>,
) -> Result<(), ArrowError> {
    debug_assert_eq!(cols.len(), fetched.len());
    for (&col_idx, bytes) in cols.iter().zip(fetched) {
        let mut oi = OffsetIndex::new();
        oi.decode(&bytes, rg_rows, limits)?;
        offset_indexes.insert(col_idx, oi);
    }
    Ok(())
}

/// Validates caller-supplied row group indices against `rg_count`, defaulting to all
/// row groups `0..rg_count` when `row_groups` is `None`.
pub(crate) fn resolve_row_groups(
    row_groups: Option<Vec<u32>>,
    rg_count: u32,
) -> Result<Vec<u32>, ArrowError> {
    match row_groups {
        Some(rgs) => {
            for &idx in &rgs {
                if idx >= rg_count {
                    return Err(ArrowError::InvalidRowGroup {
                        index: idx,
                        row_group_count: rg_count,
                    });
                }
            }
            Ok(rgs)
        }
        None => Ok((0..rg_count).collect()),
    }
}

/// Filter and selection configuration attached to a [`RowGroupDecoder`].
pub(crate) struct RowGroupDecodeConfig<'a> {
    pub(crate) selection: Option<Vec<u8>>,
    pub(crate) deferred_filters: Vec<(u32, Vec<FilterPredicate>)>,
    pub(crate) batch_predicates: &'a [CompiledBatchPredicate],
}

/// Constructs a [`RowGroupDecoder`] for `rg_idx` and attaches any Stage 4a selection
/// bitmask, Stage 4b deferred filters, and precompiled [`CompiledBatchPredicate`]s.
pub(crate) fn prepare_row_group_decoder(
    plan: Arc<ArrowSchemaPlan>,
    parquet_schema: Arc<ParquetSchema>,
    metadata: &Metadata,
    rg_idx: u32,
    limits: &Limits,
    config: RowGroupDecodeConfig<'_>,
) -> Result<RowGroupDecoder, ArrowError> {
    let mut decoder = RowGroupDecoder::try_new(plan, parquet_schema, metadata, rg_idx, limits)?;
    if let Some(bitmask) = config.selection {
        decoder = decoder.with_row_selection(bitmask)?;
    }
    if !config.deferred_filters.is_empty() {
        decoder = decoder.with_deferred_filters(config.deferred_filters);
    }
    if !config.batch_predicates.is_empty() {
        decoder = decoder.with_compiled_batch_predicates(config.batch_predicates);
    }
    Ok(decoder)
}

/// Partitions `ranges` into already-prefetched column chunks and remaining
/// `(column_index, byte_range)` pairs to fetch from I/O.
pub(crate) fn partition_required_ranges(
    ranges: Vec<(u32, Range<u64>)>,
    prefetched_chunks: &HashMap<u32, (u64, Bytes)>,
) -> (HashMap<u32, Vec<(u64, Bytes)>>, Vec<(u32, Range<u64>)>) {
    let mut chunks: HashMap<u32, Vec<(u64, Bytes)>> = HashMap::new();
    let mut to_fetch: Vec<(u32, Range<u64>)> = Vec::new();

    for (col, range) in ranges {
        if let Some(existing) = prefetched_chunks.get(&col) {
            chunks
                .entry(col)
                .or_insert_with(|| vec![(existing.0, existing.1.clone())]);
        } else {
            to_fetch.push((col, range));
        }
    }

    (chunks, to_fetch)
}

#[inline]
pub(crate) fn slice_first(slices: &[(u64, Bytes)]) -> Option<ChunkBytes<'_>> {
    let (offset, bytes) = slices.first()?;
    Some(ChunkBytes::new(bytes.as_ref(), *offset))
}

#[inline]
pub(crate) fn slice_at(slices: &[(u64, Bytes)], offset: u64) -> Option<ChunkBytes<'_>> {
    let idx = slices.partition_point(|(start, _)| *start <= offset);
    let (start, bytes) = slices.get(idx.checked_sub(1)?)?;
    let end = start.saturating_add(bytes.len() as u64);
    (offset < end).then(|| ChunkBytes::new(bytes.as_ref(), *start))
}

#[inline]
pub(crate) fn slice_owned_at(slices: &[(u64, Bytes)], offset: u64, len: usize) -> Option<Bytes> {
    let idx = slices.partition_point(|(start, _)| *start <= offset);
    let (start, bytes) = slices.get(idx.checked_sub(1)?)?;
    let rel_start = usize::try_from(offset.checked_sub(*start)?).ok()?;
    let rel_end = rel_start.checked_add(len)?;
    (rel_end <= bytes.len()).then(|| bytes.slice(rel_start..rel_end))
}
