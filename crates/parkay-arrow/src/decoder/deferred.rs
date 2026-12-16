//! Batch-synchronous Stage 4b deferred filtering for projected filter columns.

#[cfg(feature = "async")]
use std::ops::Range;
use std::sync::Arc;

use arrow_array::{Array, ArrayRef, RecordBatch};
use parkay::column::{Codecs, RowSelection, Stopped};

#[cfg(feature = "async")]
use super::collect_selected_page_ranges;
use super::mask::{
    all_ones_mask, append_window_bits, append_zero_bits, apply_boolean_array_to_subset_mask,
    apply_eval_to_subset_mask, build_mask_from_boolean_array, build_mask_from_eval,
    build_relative_filter_mask, extract_window_mask, find_selection_window, first_set_bit,
    last_set_bit,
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

/// Maximum raw rows coalesced per deferred batch as a multiple of `batch_cap`, capped at
/// [`MAX_DEFERRED_SPAN_ROWS_MAX`] (512 KiB bitmask). At the default `batch_size = 8_192`,
/// this caps spans at 64K rows (8 KiB bitmask) so selective `LIMIT`/`TopK` queries stream
/// early batches to downstream operators while still coalescing sparse windows across any
/// caller-configured `batch_size`.
const MAX_DEFERRED_SPAN_MULTIPLIER: usize = 8;
const MAX_DEFERRED_SPAN_ROWS_MAX: usize = 1 << 22;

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

/// Mask under which a [`WindowLeaf`] was decoded relative to the current window.
enum DecodedMask {
    /// All rows in the window were decoded.
    All,
    /// Only rows with set bits in this LSB-first bitmask were decoded.
    Subset(Vec<u8>),
}

impl DecodedMask {
    fn as_slice(&self) -> Option<&[u8]> {
        match self {
            Self::All => None,
            Self::Subset(bits) => Some(bits.as_slice()),
        }
    }
}

/// Cached leaf array for one filter slot in the active window.
struct WindowLeaf {
    array: ArrayRef,
    mask: DecodedMask,
}

/// Explicit selection state for the active deferred filter window.
enum WindowSelection {
    /// Every row in `0..rows` is currently selected (no bitmask allocated).
    All,
    /// A strict non-empty subset (`0 < selected < rows`) is selected in `mask`.
    Subset { selected: usize, mask: Vec<u8> },
    /// Zero rows survive.
    Empty,
}

impl WindowSelection {
    const fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    const fn selected_count(&self, window_rows: u32) -> usize {
        match self {
            Self::All => window_rows as usize,
            Self::Subset { selected, .. } => *selected,
            Self::Empty => 0,
        }
    }

    fn to_decoded_mask(&self) -> DecodedMask {
        match self {
            Self::All | Self::Empty => DecodedMask::All,
            Self::Subset { mask, .. } => DecodedMask::Subset(mask.clone()),
        }
    }

    fn apply_eval(&mut self, eval_results: &[bool], window_rows: u32) {
        let rows = window_rows as usize;
        match self {
            Self::All => {
                let (surviving, mask) = build_mask_from_eval(eval_results, window_rows);
                *self = if surviving == 0 {
                    Self::Empty
                } else if surviving == rows {
                    Self::All
                } else {
                    Self::Subset {
                        selected: surviving,
                        mask,
                    }
                };
            }
            Self::Subset { selected, mask } => {
                let surviving = apply_eval_to_subset_mask(eval_results, window_rows, mask);
                if surviving == 0 {
                    *self = Self::Empty;
                } else {
                    *selected = surviving;
                }
            }
            Self::Empty => {}
        }
    }

    fn apply_boolean_array(&mut self, mask_arr: &arrow_array::BooleanArray, window_rows: u32) {
        let rows = window_rows as usize;
        match self {
            Self::All => {
                let (surviving, mask) = build_mask_from_boolean_array(mask_arr, window_rows);
                *self = if surviving == 0 {
                    Self::Empty
                } else if surviving == rows {
                    Self::All
                } else {
                    Self::Subset {
                        selected: surviving,
                        mask,
                    }
                };
            }
            Self::Subset { selected, mask } => {
                let surviving = apply_boolean_array_to_subset_mask(mask_arr, window_rows, mask);
                if surviving == 0 {
                    *self = Self::Empty;
                } else {
                    *selected = surviving;
                }
            }
            Self::Empty => {}
        }
    }
}

/// Mutable per-window decode and filter state shared across built-in deferred filters and
/// arbitrary [`BatchPredicate`](crate::BatchPredicate)s.
struct WindowState {
    start: u64,
    rows: u32,
    selection: WindowSelection,
    slots: Vec<Option<WindowLeaf>>,
}

/// Coalesced span of one or more non-empty deferred windows awaiting payload decode.
#[derive(Debug)]
pub(crate) struct DeferredSpan {
    start: u64,
    rows: u32,
    selected: usize,
    mask: Vec<u8>,
    filter_chunks: Vec<Vec<ArrayRef>>,
}

impl DeferredSpan {
    /// Exclusive row index at the end of this span (`start + rows`).
    #[cfg(feature = "async")]
    const fn end(&self) -> u64 {
        self.start + self.rows as u64
    }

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
    /// Evaluates Stage 4b deferred filters and [`BatchPredicate`](crate::BatchPredicate)s
    /// over the next coalesced span of up to `batch_size` selected rows from `source`.
    ///
    /// Only filter columns are read from `source`. Returns `Ok(None)` when every row in the
    /// row group has been evaluated. Pair with [`Self::required_payload_byte_ranges`] and
    /// [`Self::finish_deferred_span`] for two-phase lazy payload I/O.
    ///
    /// # Errors
    ///
    /// Returns an error if `source` is missing bytes for a filter column, if Parquet decoding
    /// fails, or if a deferred filter or [`BatchPredicate`](crate::BatchPredicate) fails.
    pub(crate) fn next_deferred_span(
        &mut self,
        source: &impl ChunkDataSource,
        batch_size: usize,
    ) -> Result<Option<DeferredSpan>, ArrowError> {
        let batch_cap = batch_size.max(1);
        let target_min = batch_cap.div_ceil(2);
        let max_span_rows = batch_cap
            .saturating_mul(MAX_DEFERRED_SPAN_MULTIPLIER)
            .min(MAX_DEFERRED_SPAN_ROWS_MAX) as u32;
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
                        if active.rows >= max_span_rows {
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
                    if active.selected >= target_min || active.rows >= max_span_rows {
                        break;
                    }
                }
            }
        }

        Ok(span)
    }

    /// Computes exact file byte ranges needed to decode payload (non-filter) columns for
    /// `spans`, ordered as returned by [`Self::next_deferred_span`].
    ///
    /// For each payload column with an attached [`OffsetIndex`](parkay::pruning::OffsetIndex),
    /// emits the dictionary page prefix (if present) plus only data pages containing at least
    /// one selected row in `spans`, coalescing adjacent surviving pages. Falls back to the
    /// full column chunk range when no `OffsetIndex` is attached. Returns an empty `Vec` when
    /// `spans` is empty.
    ///
    /// # Errors
    ///
    /// Returns an error if an attached [`OffsetIndex`](parkay::pruning::OffsetIndex)
    /// references bytes outside the column chunk or a span selection bitmask fails validation.
    #[cfg(feature = "async")]
    pub(crate) fn required_payload_byte_ranges(
        &self,
        spans: &[DeferredSpan],
    ) -> Result<Vec<(u32, Range<u64>)>, ArrowError> {
        if spans.is_empty() {
            return Ok(Vec::new());
        }
        debug_assert!(
            spans.windows(2).all(|w| w[0].end() <= w[1].start),
            "DeferredSpan slice must be sorted and non-overlapping"
        );

        let mut is_filter_leaf = vec![false; self.leaves.len()];
        for &leaf_pos in &self.deferred_plan.filter_leaf_positions {
            is_filter_leaf[leaf_pos] = true;
        }

        let mut ranges = Vec::with_capacity(self.leaves.len());
        for (leaf_pos, leaf) in self.leaves.iter().enumerate() {
            if is_filter_leaf[leaf_pos] {
                continue;
            }
            let mut span_idx = 0_usize;
            collect_selected_page_ranges(
                leaf,
                self.offset_indexes.get(&leaf.column_index),
                self.row_group_rows,
                &mut ranges,
                |page_rows| {
                    while span_idx < spans.len() && spans[span_idx].end() <= page_rows.start {
                        span_idx += 1;
                    }
                    let mut scan = span_idx;
                    while scan < spans.len() && spans[scan].start < page_rows.end {
                        let s = &spans[scan];
                        let overlap_start = page_rows.start.max(s.start);
                        let overlap_end = page_rows.end.min(s.end());
                        if overlap_start < overlap_end {
                            let rel_start = (overlap_start - s.start) as u32;
                            let rel_count = (overlap_end - overlap_start) as u32;
                            let sel = RowSelection::new(&s.mask, s.rows)?;
                            if sel
                                .slice(rel_start, rel_count)
                                .is_some_and(|sub| sub.any_selected())
                            {
                                return Ok(true);
                            }
                        }
                        scan += 1;
                    }
                    Ok(false)
                },
            )?;
        }
        Ok(ranges)
    }

    /// Batch-synchronous decode + filter loop for row groups with projected filter
    /// columns: decodes each projected filter column once per window, refines the window
    /// selection mask in place, coalesces sparse windows to avoid tiny batches, lazily
    /// skips empty windows on payload columns, and decodes payload columns once per span.
    pub(super) fn next_batch_deferred(
        &mut self,
        source: &impl ChunkDataSource,
        batch_cap: usize,
    ) -> Result<Option<RecordBatch>, ArrowError> {
        let Some(span) = self.next_deferred_span(source, batch_cap)? else {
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
        let Some((window_rows, selection)) = self.init_deferred_window(window_cap) else {
            return Ok(None);
        };

        let mut state = WindowState {
            start: window_start,
            rows: window_rows,
            selection,
            slots: (0..self.deferred_plan.filter_leaf_positions.len())
                .map(|_| None)
                .collect(),
        };

        self.eval_typed_deferred_filters(source, &mut state, eval_buf)?;
        self.eval_batch_predicates(source, &mut state)?;

        self.rows_read = state.start + u64::from(state.rows);
        let (selected, mask) = match state.selection {
            WindowSelection::Empty => {
                return Ok(Some(EvaluatedWindow::Empty { rows: state.rows }));
            }
            WindowSelection::All => (state.rows as usize, all_ones_mask(state.rows)),
            WindowSelection::Subset { selected, mask } => (selected, mask),
        };

        let mut filter_arrays = Vec::with_capacity(state.slots.len());
        for slot in state.slots {
            let Some(leaf) = slot else {
                return Err(ArrowError::InvalidFilter {
                    reason: "internal error: filter leaf missing for non-empty window".to_string(),
                });
            };
            let compacted = if leaf.array.len() > selected {
                compact_window_array(leaf.array.as_ref(), leaf.mask.as_slice(), &mask, state.rows)?
            } else {
                leaf.array
            };
            filter_arrays.push(compacted);
        }

        Ok(Some(EvaluatedWindow::Matched {
            start: state.start,
            rows: state.rows,
            selected,
            mask,
            filter_arrays,
        }))
    }

    fn eval_typed_deferred_filters(
        &mut self,
        source: &impl ChunkDataSource,
        state: &mut WindowState,
        eval_buf: &mut Vec<bool>,
    ) -> Result<(), ArrowError> {
        for filter_idx in 0..self.deferred_plan.deferred_filters.len() {
            if state.selection.is_empty() {
                break;
            }
            let leaf_pos = self.deferred_plan.deferred_filters[filter_idx].leaf_pos;
            let slot_idx = self.deferred_plan.deferred_filters[filter_idx].slot_idx;
            let conversion = self.plan.leaves()[leaf_pos].conversion;
            let array = self.ensure_window_leaf(source, state, leaf_pos, slot_idx)?;
            eval_buf.resize(array.len(), true);
            eval_predicates_on_array(
                array.as_ref(),
                conversion,
                &self.deferred_plan.deferred_filters[filter_idx].predicates,
                eval_buf,
            )?;
            state.selection.apply_eval(eval_buf, state.rows);
        }
        Ok(())
    }

    fn eval_batch_predicates(
        &mut self,
        source: &impl ChunkDataSource,
        state: &mut WindowState,
    ) -> Result<(), ArrowError> {
        for pred_idx in 0..self.deferred_plan.batch_predicates.len() {
            if state.selection.is_empty() {
                break;
            }
            let leaf_count = self.deferred_plan.batch_predicates[pred_idx]
                .compiled
                .leaf_positions
                .len();
            let mut cols = Vec::with_capacity(leaf_count);
            for col_idx in 0..leaf_count {
                let leaf_pos = self.deferred_plan.batch_predicates[pred_idx]
                    .compiled
                    .leaf_positions[col_idx];
                let slot_idx = self.deferred_plan.batch_predicates[pred_idx].slot_indices[col_idx];
                let array = self.ensure_window_leaf(source, state, leaf_pos, slot_idx)?;
                cols.push(Arc::clone(array));
            }

            let selected = state.selection.selected_count(state.rows);
            let bp = &self.deferred_plan.batch_predicates[pred_idx].compiled;
            let mini_batch = unchecked::record_batch(Arc::clone(&bp.schema), cols, selected)?;
            let mask_arr = bp.predicate.evaluate(&mini_batch)?;
            if mask_arr.len() != selected {
                return Err(ArrowError::InvalidFilter {
                    reason: format!(
                        "batch predicate returned BooleanArray of length {}, expected {selected}",
                        mask_arr.len(),
                    ),
                });
            }

            state.selection.apply_boolean_array(&mask_arr, state.rows);
        }
        Ok(())
    }

    fn ensure_window_leaf<'a>(
        &mut self,
        source: &impl ChunkDataSource,
        state: &'a mut WindowState,
        leaf_pos: usize,
        slot_idx: usize,
    ) -> Result<&'a ArrayRef, ArrowError> {
        let selected = state.selection.selected_count(state.rows);
        let leaf = match &mut state.slots[slot_idx] {
            Some(leaf) => {
                if leaf.array.len() > selected
                    && let WindowSelection::Subset { mask, .. } = &state.selection
                {
                    leaf.array = compact_window_array(
                        leaf.array.as_ref(),
                        leaf.mask.as_slice(),
                        mask,
                        state.rows,
                    )?;
                    leaf.mask = state.selection.to_decoded_mask();
                }
                leaf
            }
            slot @ None => {
                let decoded_mask = state.selection.to_decoded_mask();
                let subset = match &state.selection {
                    WindowSelection::Subset {
                        selected: sub_selected,
                        mask: sub_mask,
                    } => Some((*sub_selected, sub_mask.as_slice())),
                    WindowSelection::All | WindowSelection::Empty => None,
                };
                let decoded =
                    self.decode_leaf_at_window(leaf_pos, source, state.start, state.rows, subset)?;
                slot.insert(WindowLeaf {
                    array: decoded.array,
                    mask: decoded_mask,
                })
            }
        };
        Ok(&leaf.array)
    }

    /// Finishes decoding payload columns for a [`DeferredSpan`] produced by
    /// [`Self::next_deferred_span`] and assembles the resulting [`RecordBatch`].
    ///
    /// Spans must be passed in the exact order returned by [`Self::next_deferred_span`].
    /// Only payload columns are read from `source`.
    ///
    /// # Errors
    ///
    /// Returns an error if `source` is missing bytes for a payload column, if Parquet
    /// decoding fails, or if Arrow batch assembly fails.
    pub(crate) fn finish_deferred_span(
        &mut self,
        source: &impl ChunkDataSource,
        span: DeferredSpan,
    ) -> Result<RecordBatch, ArrowError> {
        let mut pre_decoded: Vec<Option<DecodedLeaf>> =
            (0..self.leaves.len()).map(|_| None).collect();

        for (slot_idx, mut chunks) in span.filter_chunks.into_iter().enumerate() {
            let leaf_pos = self.deferred_plan.filter_leaf_positions[slot_idx];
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
            let decoded = if let Some(already) = slot {
                already
            } else {
                let subset = (span.selected < span.rows as usize)
                    .then_some((span.selected, span.mask.as_slice()));
                self.decode_leaf_at_window(leaf_pos, source, span.start, span.rows, subset)?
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

    fn init_deferred_window(&self, batch_cap: usize) -> Option<(u32, WindowSelection)> {
        if let Some(ref sel) = self.selection {
            let start_u32 = self.rows_read as u32;
            let max_selected = batch_cap.min(u32::MAX as usize) as u32;
            let (window_rows, selected_count) =
                find_selection_window(&sel.bitmask, start_u32, sel.total_rows, max_selected);
            if selected_count == 0 {
                return None;
            }
            let selection = if selected_count == window_rows {
                WindowSelection::All
            } else {
                let mask = extract_window_mask(&sel.bitmask, start_u32, window_rows);
                WindowSelection::Subset {
                    selected: selected_count as usize,
                    mask,
                }
            };
            Some((window_rows, selection))
        } else {
            let step = self
                .remaining_rows()
                .min(batch_cap as u64)
                .min(u64::from(u32::MAX)) as u32;
            Some((step, WindowSelection::All))
        }
    }

    fn decode_leaf_at_window(
        &mut self,
        leaf_pos: usize,
        source: &impl ChunkDataSource,
        window_start: u64,
        window_rows: u32,
        subset: Option<(usize, &[u8])>,
    ) -> Result<DecodedLeaf, ArrowError> {
        // Trim leading and trailing unselected rows so `skip_leaf_gap` and `decode_one_leaf`
        // only ever pause inside pages that contain at least one selected row, avoiding
        // touches to pruned pages that were never fetched under sparse `OffsetIndex` I/O.
        let trimmed_mask: Vec<u8>;
        let (effective_start, effective_rows, selected_count, effective_mask) =
            if let Some((selected, window_mask)) = subset {
                if selected == window_rows as usize || selected == 0 {
                    (window_start, window_rows, selected, None)
                } else if let (Some(first_set), Some(last_set)) = (
                    first_set_bit(window_mask, window_rows),
                    last_set_bit(window_mask, window_rows),
                ) {
                    let eff_rows = last_set - first_set + 1;
                    if first_set == 0 && eff_rows == window_rows {
                        (window_start, window_rows, selected, Some(window_mask))
                    } else {
                        trimmed_mask = extract_window_mask(window_mask, first_set, eff_rows);
                        (
                            window_start + u64::from(first_set),
                            eff_rows,
                            selected,
                            Some(trimmed_mask.as_slice()),
                        )
                    }
                } else {
                    (window_start, window_rows, selected, Some(window_mask))
                }
            } else {
                (window_start, window_rows, window_rows as usize, None)
            };

        let rt = &mut self.leaves[leaf_pos];
        let leaf_plan = &self.plan.leaves()[leaf_pos];
        let offset_index = self
            .offset_indexes
            .get(&rt.column_index)
            .map(|oi| (oi, self.row_group_rows));
        debug_assert!(
            effective_start >= rt.rows_consumed,
            "DeferredSpan must be passed in order"
        );
        let gap = effective_start - rt.rows_consumed;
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
            rt.rows_consumed = effective_start;
        }
        let batch_selection = match effective_mask {
            Some(mask) if selected_count < effective_rows as usize => {
                Some(RowSelection::new(mask, effective_rows)?)
            }
            _ => None,
        };
        let decoded = decode_one_leaf(
            rt,
            leaf_plan,
            source,
            &mut self.codecs,
            &self.parquet_schema,
            offset_index,
            effective_rows,
            selected_count,
            batch_selection,
        )?;
        rt.rows_consumed = effective_start + u64::from(effective_rows);
        Ok(decoded)
    }
}

fn compact_window_array(
    array: &dyn Array,
    decoded_mask: Option<&[u8]>,
    window_mask: &[u8],
    window_rows: u32,
) -> Result<ArrayRef, ArrowError> {
    let rel = build_relative_filter_mask(decoded_mask, window_mask, window_rows, array.len());
    Ok(arrow_select::filter::filter(array, &rel)?)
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
