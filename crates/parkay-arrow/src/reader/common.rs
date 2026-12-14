//! Shared sans-I/O row-group preparation helpers used by both synchronous
//! [`ParquetRecordBatchReader`](super::ParquetRecordBatchReader) and asynchronous
//! `ParquetRecordBatchStream`.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use parkay::Limits;
use parkay::metadata::{
    ChunkFacts, ChunkSlot, Columns, Metadata, PageIndexLocations, Request, Schema as ParquetSchema,
};
use parkay::pruning::OffsetIndex;

use crate::ArrowError;
use crate::decoder::RowGroupDecoder;
use crate::filter::pipeline::check_page_index_limit;
use crate::filter::{BatchPredicate, FilterPredicate};
use crate::schema::{ArrowSchemaPlan, FieldPlan};

/// Plans `OffsetIndex` byte-range fetches for projected leaf columns in `rg_idx` that are
/// not already cached in `offset_indexes`, enforcing `limits.page_index_size_max()`.
pub(crate) fn plan_projected_offset_index_fetches(
    metadata: &Metadata,
    plan: &ArrowSchemaPlan,
    rg_idx: u32,
    limits: &Limits,
    offset_indexes: &HashMap<u32, OffsetIndex>,
) -> Result<Vec<(u32, Range<u64>)>, ArrowError> {
    let missing_cols: Vec<u32> = plan
        .leaf_columns()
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

/// Validates that a [`BatchPredicate`] references at least one projected field and that
/// every referenced field is a flat, non-repeated leaf column in `plan`.
pub(crate) fn validate_batch_predicate(
    plan: &ArrowSchemaPlan,
    parquet_schema: &ParquetSchema,
    predicate: &dyn BatchPredicate,
) -> Result<(), ArrowError> {
    let indices = predicate.projected_field_indices();
    if indices.is_empty() {
        return Err(ArrowError::InvalidFilter {
            reason: "batch predicate must reference at least one projected field".to_string(),
        });
    }
    let fields = plan.fields();
    let leaves = plan.leaves();
    for &field_idx in indices {
        let Some(field_plan) = fields.get(field_idx) else {
            return Err(ArrowError::InvalidFilter {
                reason: format!(
                    "batch predicate field index {field_idx} out of range \
                     (projected schema has {} fields)",
                    fields.len()
                ),
            });
        };
        let FieldPlan::Leaf { field, leaf_id } = field_plan else {
            return Err(ArrowError::InvalidFilter {
                reason: format!(
                    "batch predicate field index {field_idx} is not a flat leaf column"
                ),
            });
        };
        let leaf_plan = &leaves[*leaf_id];
        let is_repeated = parquet_schema
            .column(leaf_plan.column_index)
            .is_none_or(|node| node.repetition_level_max() > 0);
        if !leaf_plan.ancestors.is_empty() || is_repeated {
            return Err(ArrowError::InvalidFilter {
                reason: format!(
                    "batch predicate field `{}` (index {field_idx}) cannot be nested or repeated",
                    field.name()
                ),
            });
        }
    }
    Ok(())
}

/// Filter and selection configuration attached to a [`RowGroupDecoder`].
pub(crate) struct RowGroupDecodeConfig<'a> {
    pub(crate) selection: Option<Vec<u8>>,
    pub(crate) deferred_filters: Vec<(u32, Vec<FilterPredicate>)>,
    pub(crate) batch_predicates: &'a [Arc<dyn BatchPredicate>],
}

/// Constructs a [`RowGroupDecoder`] for `rg_idx` and attaches any Stage 4a selection
/// bitmask, Stage 4b deferred filters, and arbitrary [`BatchPredicate`]s.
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
        decoder = decoder.with_batch_predicates(config.batch_predicates.to_vec())?;
    }
    Ok(decoder)
}

/// Partitions `decoder.required_byte_ranges()` into already-prefetched column chunks and
/// remaining `(column_index, byte_range)` pairs to fetch from I/O.
pub(crate) fn partition_required_ranges(
    decoder: &RowGroupDecoder,
    prefetched_chunks: &HashMap<u32, (u64, Bytes)>,
) -> Result<(HashMap<u32, Vec<(u64, Bytes)>>, Vec<(u32, Range<u64>)>), ArrowError> {
    let mut chunks: HashMap<u32, Vec<(u64, Bytes)>> = HashMap::new();
    let mut to_fetch: Vec<(u32, Range<u64>)> = Vec::new();

    for (col, range) in decoder.required_byte_ranges()? {
        if let Some(existing) = prefetched_chunks.get(&col) {
            chunks
                .entry(col)
                .or_insert_with(|| vec![(existing.0, existing.1.clone())]);
        } else {
            to_fetch.push((col, range));
        }
    }

    Ok((chunks, to_fetch))
}
