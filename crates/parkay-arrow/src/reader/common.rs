//! Shared sans-I/O row-group preparation helpers used by both synchronous
//! [`ParquetRecordBatchReader`](super::ParquetRecordBatchReader) and asynchronous
//! `ParquetRecordBatchStream`.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use parkay::Limits;
use parkay::column::{ChunkBytes, RowSelectionMut};
use parkay::metadata::{
    ChunkFacts, ChunkSlot, Columns, Metadata, PageIndexLocations, Request, Schema as ParquetSchema,
};
use parkay::pruning::OffsetIndex;

use super::morsel::RowGroupMorsel;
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

/// Moves any preloaded [`OffsetIndex`] entries for `rg_idx` from `preloaded` into
/// `offset_indexes` without overwriting entries already populated by filter evaluation.
pub(crate) fn seed_preloaded_offset_indexes(
    preloaded: &mut HashMap<(u32, u32), OffsetIndex>,
    rg_idx: u32,
    offset_indexes: &mut HashMap<u32, OffsetIndex>,
) {
    if preloaded.is_empty() {
        return;
    }
    let cols: Vec<u32> = preloaded
        .keys()
        .filter_map(|&(rg, col)| (rg == rg_idx).then_some(col))
        .collect();
    for col in cols {
        if let Some(oi) = preloaded.remove(&(rg_idx, col)) {
            offset_indexes.entry(col).or_insert(oi);
        }
    }
}

/// Caller-configured selection of row groups or sub-row-group morsels.
#[derive(Debug, Clone, Default)]
pub(crate) enum RowGroupSelection {
    #[default]
    All,
    RowGroups(Vec<u32>),
    Morsels(Vec<RowGroupMorsel>),
}

/// Validated row-group work unit with an optional sub-row-group row range.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResolvedMorsel {
    pub(crate) row_group: u32,
    pub(crate) sub_range: Option<Range<u32>>,
}

/// Validates and resolves caller-supplied row-group or morsel selection against `metadata`.
pub(crate) fn resolve_morsels(
    selection: RowGroupSelection,
    metadata: &Metadata,
) -> Result<Vec<ResolvedMorsel>, ArrowError> {
    let rg_count = metadata.row_group_count();
    match selection {
        RowGroupSelection::All => Ok((0..rg_count)
            .map(|row_group| ResolvedMorsel {
                row_group,
                sub_range: None,
            })
            .collect()),
        RowGroupSelection::RowGroups(rgs) => {
            let mut out = Vec::with_capacity(rgs.len());
            for idx in rgs {
                if idx >= rg_count {
                    return Err(ArrowError::InvalidRowGroup {
                        index: idx,
                        row_group_count: rg_count,
                    });
                }
                out.push(ResolvedMorsel {
                    row_group: idx,
                    sub_range: None,
                });
            }
            Ok(out)
        }
        RowGroupSelection::Morsels(morsels) => {
            let mut out = Vec::with_capacity(morsels.len());
            for morsel in morsels {
                let row_group = morsel.row_group();
                let Some(rg_rows) = metadata.row_group_row_count(row_group) else {
                    return Err(ArrowError::InvalidRowGroup {
                        index: row_group,
                        row_group_count: rg_count,
                    });
                };
                let rows = morsel.rows();
                if rows.start > rows.end {
                    return Err(ArrowError::InvalidRowSelection {
                        reason: format!(
                            "morsel row range {}..{} is inverted for row group {row_group}",
                            rows.start, rows.end
                        ),
                    });
                }
                if rows.end > rg_rows {
                    return Err(ArrowError::InvalidRowSelection {
                        reason: format!(
                            "morsel row range {}..{} exceeds row group {row_group} row count {rg_rows}",
                            rows.start, rows.end
                        ),
                    });
                }
                if rows.start == rows.end {
                    continue;
                }
                if rows.start == 0 && rows.end == rg_rows {
                    out.push(ResolvedMorsel {
                        row_group,
                        sub_range: None,
                    });
                } else {
                    if u32::try_from(rg_rows).is_err() {
                        return Err(ArrowError::InvalidRowSelection {
                            reason: format!(
                                "row group {row_group} row count {rg_rows} exceeds u32::MAX"
                            ),
                        });
                    }
                    out.push(ResolvedMorsel {
                        row_group,
                        sub_range: Some((rows.start as u32)..(rows.end as u32)),
                    });
                }
            }
            Ok(out)
        }
    }
}

/// Builds an LSB-first row-selection bitmask for a row group of `rg_rows_u32` rows with
/// only bits in `range` (`start..end`) set to `1`.
pub(crate) fn build_range_bitmask(
    rg_rows_u32: u32,
    range: Range<u32>,
) -> Result<Vec<u8>, ArrowError> {
    if range.start > range.end || range.end > rg_rows_u32 {
        return Err(ArrowError::InvalidRowSelection {
            reason: format!(
                "morsel row range {}..{} out of bounds for row group with {rg_rows_u32} rows",
                range.start, range.end
            ),
        });
    }
    let byte_len = (rg_rows_u32 as usize).div_ceil(8);
    let mut bitmask = vec![0_u8; byte_len];
    {
        let mut sel = RowSelectionMut::new(&mut bitmask, rg_rows_u32)?;
        if let Some(mut slice) = sel.slice_mut(range.start, range.end - range.start) {
            slice.fill(true);
        }
    }
    Ok(bitmask)
}

/// Builds an optional row-selection bitmask for an unfiltered morsel `sub_range`.
pub(crate) fn selection_for_sub_range(
    metadata: &Metadata,
    rg_idx: u32,
    sub_range: Option<Range<u32>>,
) -> Result<Option<Vec<u8>>, ArrowError> {
    let Some(range) = sub_range else {
        return Ok(None);
    };
    let rg_rows = metadata.row_group_row_count(rg_idx).unwrap_or(0);
    let Ok(rg_rows_u32) = u32::try_from(rg_rows) else {
        return Err(ArrowError::InvalidRowSelection {
            reason: format!("row group {rg_idx} row count {rg_rows} exceeds u32::MAX"),
        });
    };
    build_range_bitmask(rg_rows_u32, range).map(Some)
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
