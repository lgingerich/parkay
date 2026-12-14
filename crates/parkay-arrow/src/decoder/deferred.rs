//! Batch-synchronous Stage 4b deferred filtering for projected filter columns.

use std::sync::Arc;

use arrow_array::{Array, ArrayRef, RecordBatch};
use parkay::column::{Codecs, RowSelection, Stopped};

use super::mask::{
    append_window_bits, append_zero_bits, apply_eval_to_window_mask, build_relative_filter_mask,
    extract_window_mask, find_selection_window,
};
use super::{
    ChunkDataSource, LeafRuntime, RowGroupDecoder, chunk_bytes_or_err, decode_one_leaf,
    ensure_dictionary_loaded,
};
use crate::ArrowError;
use crate::array::assemble::assemble_columns;
use crate::array::eval::eval_predicates_on_array;
use crate::array::leaf::{DecodedLeaf, resolve_missing_bytes};
use crate::schema::LeafPlan;
use crate::unchecked;

/// Cap raw coalesced span length at 4M rows (512 KiB bitmask) on ultra-sparse filters.
const MAX_DEFERRED_SPAN_ROWS: u32 = 1 << 22;

/// Outcome of evaluating all deferred filters across one raw/selected window.
enum EvaluatedWindow {
    Empty {
        rows: u32,
    },
    Matched {
        start: u64,
        rows: u32,
        selected: usize,
        mask: Vec<u8>,
        filter_arrays: Vec<ArrayRef>,
    },
}

/// Coalesced span of one or more non-empty deferred windows awaiting payload decode.
struct DeferredSpan {
    start: u64,
    rows: u32,
    selected: usize,
    mask: Vec<u8>,
    filter_chunks: Vec<Vec<ArrayRef>>,
}

impl DeferredSpan {
    fn from_first(
        start: u64,
        rows: u32,
        selected: usize,
        mask: Vec<u8>,
        filter_arrays: Vec<ArrayRef>,
    ) -> Self {
        let filter_chunks = filter_arrays.into_iter().map(|arr| vec![arr]).collect();
        Self {
            start,
            rows,
            selected,
            mask,
            filter_chunks,
        }
    }

    fn append_empty(&mut self, rows: u32) {
        append_zero_bits(&mut self.mask, self.rows, rows);
        self.rows += rows;
    }

    fn append_matched(
        &mut self,
        rows: u32,
        selected: usize,
        mask: &[u8],
        filter_arrays: Vec<ArrayRef>,
    ) {
        append_window_bits(&mut self.mask, self.rows, mask, rows);
        self.rows += rows;
        self.selected += selected;
        for (chunks, array) in self.filter_chunks.iter_mut().zip(filter_arrays) {
            chunks.push(array);
        }
    }
}

impl RowGroupDecoder {
    /// Batch-synchronous decode + filter loop for row groups with projected filter
    /// columns: decodes each projected filter column once per window, refines the window
    /// selection mask in place, coalesces sparse windows to avoid tiny batches, lazily
    /// skips empty windows on payload columns, and decodes payload columns once per span.
    pub(super) fn next_batch_deferred(
        &mut self,
        source: &impl ChunkDataSource,
        batch_cap: usize,
    ) -> Result<Option<RecordBatch>, ArrowError> {
        let target_min = batch_cap.div_ceil(2);
        let mut eval_buf = Vec::new();
        let mut span: Option<DeferredSpan> = None;

        while self.remaining_rows() > 0 {
            let remaining_cap = batch_cap - span.as_ref().map_or(0, |s| s.selected);
            let Some(window) = self.eval_deferred_window(source, remaining_cap, &mut eval_buf)?
            else {
                self.rows_read = self.row_group_rows;
                break;
            };

            match window {
                EvaluatedWindow::Empty { rows } => {
                    if let Some(active) = span.as_mut() {
                        active.append_empty(rows);
                        if active.rows >= MAX_DEFERRED_SPAN_ROWS {
                            break;
                        }
                    }
                }
                EvaluatedWindow::Matched {
                    start,
                    rows,
                    selected,
                    mask,
                    filter_arrays,
                } => {
                    let active = if let Some(existing) = span.as_mut() {
                        existing.append_matched(rows, selected, &mask, filter_arrays);
                        existing
                    } else {
                        span.insert(DeferredSpan::from_first(
                            start,
                            rows,
                            selected,
                            mask,
                            filter_arrays,
                        ))
                    };
                    if active.selected >= target_min || active.rows >= MAX_DEFERRED_SPAN_ROWS {
                        break;
                    }
                }
            }
        }

        let Some(span) = span else {
            return Ok(None);
        };
        self.finish_deferred_span(source, span).map(Some)
    }

    fn eval_deferred_window(
        &mut self,
        source: &impl ChunkDataSource,
        window_cap: usize,
        eval_buf: &mut Vec<bool>,
    ) -> Result<Option<EvaluatedWindow>, ArrowError> {
        let window_start = self.rows_read;
        let Some((window_rows, mut current_selected, mut window_mask)) =
            self.init_deferred_window(window_cap)
        else {
            return Ok(None);
        };

        let mut decoded_filters: Vec<(ArrayRef, Option<Vec<u8>>)> =
            Vec::with_capacity(self.deferred_filters.len());

        for filter_idx in 0..self.deferred_filters.len() {
            if current_selected == 0 {
                break;
            }
            let leaf_pos = self.deferred_filters[filter_idx].leaf_pos;
            let conversion = self.plan.leaves()[leaf_pos].conversion;
            let decoded_mask = if current_selected == window_rows as usize {
                None
            } else {
                Some(window_mask.clone())
            };
            let decoded = self.decode_leaf_at_window(
                leaf_pos,
                source,
                window_start,
                window_rows,
                current_selected,
                &window_mask,
            )?;

            eval_buf.resize(decoded.array.len(), true);
            eval_predicates_on_array(
                decoded.array.as_ref(),
                conversion,
                &self.deferred_filters[filter_idx].predicates,
                eval_buf,
            )?;
            current_selected = apply_eval_to_window_mask(
                decoded_mask.as_deref(),
                eval_buf,
                window_rows,
                &mut window_mask,
            );
            decoded_filters.push((decoded.array, decoded_mask));
        }

        self.rows_read = window_start + u64::from(window_rows);
        if current_selected == 0 {
            return Ok(Some(EvaluatedWindow::Empty { rows: window_rows }));
        }

        let mut filter_arrays = Vec::with_capacity(decoded_filters.len());
        for (array, decoded_mask) in decoded_filters {
            let compacted = if array.len() > current_selected {
                let rel = build_relative_filter_mask(
                    decoded_mask.as_deref(),
                    &window_mask,
                    window_rows,
                    array.len(),
                );
                arrow_select::filter::filter(array.as_ref(), &rel)?
            } else {
                array
            };
            filter_arrays.push(compacted);
        }

        Ok(Some(EvaluatedWindow::Matched {
            start: window_start,
            rows: window_rows,
            selected: current_selected,
            mask: window_mask,
            filter_arrays,
        }))
    }

    fn finish_deferred_span(
        &mut self,
        source: &impl ChunkDataSource,
        span: DeferredSpan,
    ) -> Result<RecordBatch, ArrowError> {
        let mut pre_decoded: Vec<Option<DecodedLeaf>> =
            (0..self.leaves.len()).map(|_| None).collect();

        for (filter_idx, mut chunks) in span.filter_chunks.into_iter().enumerate() {
            let leaf_pos = self.deferred_filters[filter_idx].leaf_pos;
            let array = if chunks.len() == 1 {
                chunks.remove(0)
            } else {
                let refs: Vec<&dyn Array> = chunks.iter().map(Arc::as_ref).collect();
                arrow_select::concat::concat(&refs)?
            };
            pre_decoded[leaf_pos] = Some(DecodedLeaf {
                array,
                row_count: span.selected,
                ancestors: Vec::new(),
                var_bytes_written: 0,
            });
        }

        let mut decoded_leaves = Vec::with_capacity(self.leaves.len());
        for (leaf_pos, slot) in pre_decoded.into_iter().enumerate() {
            let decoded = match slot {
                Some(already) => already,
                None => self.decode_leaf_at_window(
                    leaf_pos,
                    source,
                    span.start,
                    span.rows,
                    span.selected,
                    &span.mask,
                )?,
            };
            decoded_leaves.push(decoded);
        }

        let columns = assemble_columns(
            self.plan.fields(),
            decoded_leaves,
            self.plan.ancestor_count(),
            span.selected,
        )?;
        Ok(unchecked::record_batch(
            Arc::clone(self.plan.arrow_schema()),
            columns,
            span.selected,
        )?)
    }

    fn init_deferred_window(&self, batch_cap: usize) -> Option<(u32, usize, Vec<u8>)> {
        if let Some(ref sel) = self.selection {
            let start_u32 = self.rows_read as u32;
            let max_selected = batch_cap.min(u32::MAX as usize) as u32;
            let (window_rows, selected_count) =
                find_selection_window(&sel.bitmask, start_u32, sel.total_rows, max_selected);
            if selected_count == 0 {
                return None;
            }
            let mask = extract_window_mask(&sel.bitmask, start_u32, window_rows);
            Some((window_rows, selected_count as usize, mask))
        } else {
            let step = self
                .remaining_rows()
                .min(batch_cap as u64)
                .min(u64::from(u32::MAX)) as u32;
            let byte_len = (step as usize).div_ceil(8);
            let mut mask = vec![0xFF_u8; byte_len];
            let rem = (step as usize) % 8;
            if rem != 0 {
                mask[byte_len - 1] = (1_u8 << rem) - 1;
            }
            Some((step, step as usize, mask))
        }
    }

    fn decode_leaf_at_window(
        &mut self,
        leaf_pos: usize,
        source: &impl ChunkDataSource,
        window_start: u64,
        window_rows: u32,
        selected_count: usize,
        window_mask: &[u8],
    ) -> Result<DecodedLeaf, ArrowError> {
        let rt = &mut self.leaves[leaf_pos];
        let leaf_plan = &self.plan.leaves()[leaf_pos];
        let offset_index = self
            .offset_indexes
            .get(&rt.column_index)
            .map(|oi| (oi, self.row_group_rows));
        let gap = window_start.saturating_sub(rt.rows_consumed);
        if gap > 0 {
            skip_leaf_gap(
                rt,
                leaf_plan,
                source,
                &mut self.codecs,
                &self.parquet_schema,
                offset_index,
                gap,
            )?;
            rt.rows_consumed = window_start;
        }
        let batch_selection = if selected_count == window_rows as usize {
            None
        } else {
            Some(RowSelection::new(window_mask, window_rows)?)
        };
        let decoded = decode_one_leaf(
            rt,
            leaf_plan,
            source,
            &mut self.codecs,
            &self.parquet_schema,
            offset_index,
            window_rows,
            selected_count,
            batch_selection,
        )?;
        rt.rows_consumed = window_start + u64::from(window_rows);
        Ok(decoded)
    }
}

fn skip_leaf_gap(
    rt: &mut LeafRuntime,
    leaf_plan: &LeafPlan,
    source: &impl ChunkDataSource,
    codecs: &mut Codecs,
    parquet_schema: &parkay::metadata::Schema,
    offset_index: Option<(&parkay::pruning::OffsetIndex, u64)>,
    mut gap: u64,
) -> Result<(), ArrowError> {
    if offset_index.is_some() {
        // When an `OffsetIndex` is attached, skip via `read_selected_indexed` with an
        // all-zero mask so pruned pages that were never fetched are jumped over without
        // reading their headers.
        const MAX_SKIP_STEP: u64 = 1 << 20;
        let zero_len = (gap.min(MAX_SKIP_STEP) as usize).div_ceil(8);
        let zero_mask = vec![0_u8; zero_len];
        while gap > 0 {
            let step = gap.min(MAX_SKIP_STEP) as u32;
            let sel = RowSelection::new(&zero_mask, step)?;
            drop(decode_one_leaf(
                rt,
                leaf_plan,
                source,
                codecs,
                parquet_schema,
                offset_index,
                step,
                0,
                Some(sel),
            )?);
            gap -= u64::from(step);
        }
        return Ok(());
    }
    let mut bytes = chunk_bytes_or_err(rt, source)?;
    ensure_dictionary_loaded(rt, leaf_plan, bytes, source, codecs)?;
    let mut last_missing = None;
    while gap > 0 {
        let step = gap.min(u64::from(u32::MAX)) as u32;
        let progress = rt.reader.skip(bytes, codecs, step)?;
        gap -= u64::from(progress.row_count());
        if let Stopped::MissingBytes { start, end } = progress.stopped() {
            bytes = resolve_missing_bytes(source, rt.column_index, start, end, &mut last_missing)?;
            continue;
        }
        if progress.row_count() < step {
            break;
        }
    }
    Ok(())
}
