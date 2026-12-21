//! Batch-synchronous Stage 4b deferred filtering for projected filter columns.

use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::{Array, ArrayRef, BinaryViewArray, RecordBatch, StringViewArray};
use parkay::read::column::{Codecs, RowSelection, Stopped};

use super::collect_selected_page_ranges;
use super::mask::{
    all_ones_mask, append_window_bits, append_zero_bits, apply_boolean_array_to_subset_mask,
    apply_eval_to_subset_mask, build_mask_from_boolean_array, build_mask_from_eval,
    build_relative_filter_mask, extract_window_mask, find_selection_window, first_set_bit,
    last_set_bit,
};
use super::{
    ChunkDataSource, CompiledBatchPredicate, LeafRuntime, RowGroupDecoder, chunk_bytes_or_err,
    decode_one_leaf, ensure_dictionary_loaded,
};
use crate::ArrowError;
use crate::read::array::eval::CompiledLeafFilter;
use crate::read::array::leaf::{DecodedLeaf, resolve_missing_bytes};
use crate::read::schema::{LeafConversion, LeafPlan};
use crate::read::unchecked;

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
    const fn end(&self) -> u64 {
        self.start + self.rows as u64
    }

    /// Number of surviving rows in this span.
    pub(crate) const fn selected(&self) -> usize {
        self.selected
    }

    #[inline(never)]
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

    #[inline(never)]
    fn append_empty(&mut self, rows: u32) {
        append_zero_bits(&mut self.mask, self.rows, rows);
        self.rows += rows;
    }

    #[inline(never)]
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
    #[inline(never)]
    pub(crate) fn next_deferred_span(
        &mut self,
        source: &impl ChunkDataSource,
        batch_size: usize,
        row_limit: Option<usize>,
    ) -> Result<Option<DeferredSpan>, ArrowError> {
        const LIMIT_WINDOW_FLOOR: usize = 1024;
        let batch_cap = batch_size.max(1);
        let (target_min, window_cap) = match row_limit {
            Some(limit) => {
                let effective = limit.max(1);
                let target = batch_cap.div_ceil(2).min(effective);
                let cap = batch_cap.min(effective.max(LIMIT_WINDOW_FLOOR.min(batch_cap)));
                (target, cap)
            }
            None => (batch_cap.div_ceil(2), batch_cap),
        };
        let max_span_rows = batch_cap
            .saturating_mul(MAX_DEFERRED_SPAN_MULTIPLIER)
            .min(MAX_DEFERRED_SPAN_ROWS_MAX) as u32;
        let mut eval_buf = Vec::new();
        let mut span: Option<DeferredSpan> = None;

        while self.remaining_rows() > 0 {
            let remaining_cap = window_cap.min(batch_cap - span.as_ref().map_or(0, |s| s.selected));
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
    /// For each payload column with an attached [`OffsetIndex`](parkay::index::OffsetIndex),
    /// emits the dictionary page prefix (if present) plus only data pages containing at least
    /// one selected row in `spans`, coalescing adjacent surviving pages. Falls back to the
    /// full column chunk range when no `OffsetIndex` is attached. Returns an empty `Vec` when
    /// `spans` is empty.
    ///
    /// # Errors
    ///
    /// Returns an error if an attached [`OffsetIndex`](parkay::index::OffsetIndex)
    /// references bytes outside the column chunk or a span selection bitmask fails validation.
    #[inline(never)]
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
    #[inline(never)]
    pub(super) fn next_batch_deferred(
        &mut self,
        source: &impl ChunkDataSource,
        batch_cap: usize,
    ) -> Result<Option<RecordBatch>, ArrowError> {
        let Some(span) = self.next_deferred_span(source, batch_cap, None)? else {
            return Ok(None);
        };
        self.finish_deferred_span(source, span).map(Some)
    }

    #[inline(never)]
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

        let initial_selected = state.selection.selected_count(state.rows) as u64;
        if !self.deferred_plan.deferred_filters.is_empty() {
            self.eval_typed_deferred_filters(source, &mut state, eval_buf)?;
        }
        if !self.deferred_plan.batch_predicates.is_empty() {
            self.eval_batch_predicates(source, &mut state)?;
        }
        if let Some(ref metrics) = self.metrics {
            let surviving = state.selection.selected_count(state.rows) as u64;
            metrics.record_rows_pushdown(surviving, initial_selected.saturating_sub(surviving));
        }

        // Any filter leaf skipped by a currently-noop `BatchPredicate` still belongs to
        // `filter_leaf_positions`, so decode only the surviving rows before finishing the window.
        if !state.selection.is_empty() {
            for slot_idx in 0..self.deferred_plan.filter_leaf_positions.len() {
                if state.slots[slot_idx].is_none() {
                    let leaf_pos = self.deferred_plan.filter_leaf_positions[slot_idx];
                    self.ensure_window_leaf(source, &mut state, leaf_pos, slot_idx)?;
                }
            }
        }

        self.rows_read = state.start + u64::from(state.rows);
        finish_evaluated_window(state).map(Some)
    }

    #[inline(never)]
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
            let array = Arc::clone(array);
            apply_typed_filter(
                array.as_ref(),
                conversion,
                &mut self.deferred_plan.deferred_filters[filter_idx].filter,
                eval_buf,
                &mut state.selection,
                state.rows,
            )?;
        }
        Ok(())
    }

    #[inline(never)]
    fn eval_batch_predicates(
        &mut self,
        source: &impl ChunkDataSource,
        state: &mut WindowState,
    ) -> Result<(), ArrowError> {
        for pred_idx in 0..self.deferred_plan.batch_predicates.len() {
            if state.selection.is_empty() {
                break;
            }
            if self.deferred_plan.batch_predicates[pred_idx]
                .compiled
                .predicate
                .is_noop()
            {
                continue;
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

            let bp = &self.deferred_plan.batch_predicates[pred_idx].compiled;
            run_batch_predicate(bp, cols, &mut state.selection, state.rows)?;
        }
        Ok(())
    }

    #[inline(never)]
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
    #[inline(never)]
    pub(crate) fn finish_deferred_span(
        &mut self,
        source: &impl ChunkDataSource,
        span: DeferredSpan,
    ) -> Result<RecordBatch, ArrowError> {
        let pre_decoded = materialize_span_filter_leaves(
            self.leaves.len(),
            &self.deferred_plan.filter_leaf_positions,
            span.filter_chunks,
            span.selected,
        )?;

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

        let batch_selection = if span.selected < span.rows as usize {
            Some(RowSelection::new(&span.mask, span.rows)?)
        } else {
            None
        };
        self.assemble_batch(decoded_leaves, span.selected, span.start, batch_selection)
    }

    #[inline(never)]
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

    #[inline(never)]
    fn decode_leaf_at_window(
        &mut self,
        leaf_pos: usize,
        source: &impl ChunkDataSource,
        window_start: u64,
        window_rows: u32,
        subset: Option<(usize, &[u8])>,
    ) -> Result<DecodedLeaf, ArrowError> {
        let (effective_start, effective_rows, selected_count, effective_mask) =
            if let Some((selected, window_mask)) = subset {
                trim_window_subset(window_start, window_rows, selected, window_mask)
            } else {
                (window_start, window_rows, window_rows as usize, None)
            };

        let rt = &mut self.leaves[leaf_pos];
        let leaf_plan = &self.plan.leaves()[leaf_pos];
        let offset_index = if self.offset_indexes.is_empty() {
            None
        } else {
            self.offset_indexes
                .get(&rt.column_index)
                .map(|oi| (oi, self.row_group_rows))
        };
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
        let batch_selection = match effective_mask.as_deref() {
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

/// Evaluates typed deferred predicates on `array` and updates `selection` in place.
/// Non-generic and outlined so `eval_predicates_on_array` and mask packing are not
/// monomorphized per [`ChunkDataSource`] or inlined into `eval_typed_deferred_filters`.
#[inline(never)]
fn apply_typed_filter(
    array: &dyn Array,
    conversion: LeafConversion,
    filter: &mut CompiledLeafFilter,
    eval_buf: &mut Vec<bool>,
    selection: &mut WindowSelection,
    window_rows: u32,
) -> Result<(), ArrowError> {
    eval_buf.resize(array.len(), true);
    filter.eval(array, conversion, eval_buf)?;
    selection.apply_eval(eval_buf, window_rows);
    Ok(())
}

#[cold]
#[inline(never)]
fn batch_predicate_len_error(actual: usize, expected: usize) -> ArrowError {
    ArrowError::InvalidFilter {
        reason: format!(
            "batch predicate returned BooleanArray of length {actual}, expected {expected}"
        ),
    }
}

/// Evaluates one compiled [`BatchPredicate`](crate::BatchPredicate) over `cols` and refines
/// `selection`. Non-generic and outlined so `RecordBatch` construction and callback error
/// paths stay out of generic deferred filter loops.
#[inline(never)]
fn run_batch_predicate(
    bp: &CompiledBatchPredicate,
    cols: Vec<ArrayRef>,
    selection: &mut WindowSelection,
    window_rows: u32,
) -> Result<(), ArrowError> {
    let selected = selection.selected_count(window_rows);
    let mini_batch = unchecked::record_batch(Arc::clone(&bp.schema), cols, selected)?;
    let mask_arr = bp.predicate.evaluate(&mini_batch)?;
    if mask_arr.len() != selected {
        return Err(batch_predicate_len_error(mask_arr.len(), selected));
    }
    selection.apply_boolean_array(&mask_arr, window_rows);
    Ok(())
}

#[cold]
#[inline(never)]
fn missing_filter_leaf_error() -> ArrowError {
    ArrowError::InvalidFilter {
        reason: "internal error: filter leaf missing for non-empty window".to_string(),
    }
}

/// Finalizes a completed [`WindowState`] into an [`EvaluatedWindow`], compacting filter leaf
/// arrays whose decoded mask was wider than the final surviving mask. Non-generic and outlined.
#[inline(never)]
fn finish_evaluated_window(state: WindowState) -> Result<EvaluatedWindow, ArrowError> {
    let (selected, mask) = match state.selection {
        WindowSelection::Empty => {
            return Ok(EvaluatedWindow::Empty { rows: state.rows });
        }
        WindowSelection::All => (state.rows as usize, all_ones_mask(state.rows)),
        WindowSelection::Subset { selected, mask } => (selected, mask),
    };

    let mut filter_arrays = Vec::with_capacity(state.slots.len());
    for slot in state.slots {
        let Some(leaf) = slot else {
            return Err(missing_filter_leaf_error());
        };
        let compacted = if leaf.array.len() > selected {
            compact_window_array(leaf.array.as_ref(), leaf.mask.as_slice(), &mask, state.rows)?
        } else {
            leaf.array
        };
        filter_arrays.push(compacted);
    }

    Ok(EvaluatedWindow::Matched {
        start: state.start,
        rows: state.rows,
        selected,
        mask,
        filter_arrays,
    })
}

#[inline(never)]
fn concat_filter_chunks(chunks: &[ArrayRef]) -> Result<ArrayRef, ArrowError> {
    let refs: Vec<&dyn Array> = chunks.iter().map(Arc::as_ref).collect();
    Ok(arrow_select::concat::concat(&refs)?)
}

/// Converts pre-decoded filter chunks for a [`DeferredSpan`] into a leaf-indexed slot table.
/// Non-generic and outlined so filter-chunk concatenation is not monomorphized per source.
#[inline(never)]
fn materialize_span_filter_leaves(
    leaf_count: usize,
    filter_leaf_positions: &[usize],
    filter_chunks: Vec<Vec<ArrayRef>>,
    selected: usize,
) -> Result<Vec<Option<DecodedLeaf>>, ArrowError> {
    let mut pre_decoded: Vec<Option<DecodedLeaf>> = (0..leaf_count).map(|_| None).collect();
    for (slot_idx, mut chunks) in filter_chunks.into_iter().enumerate() {
        let leaf_pos = filter_leaf_positions[slot_idx];
        let array = if chunks.len() == 1 {
            chunks.remove(0)
        } else {
            concat_filter_chunks(&chunks)?
        };
        pre_decoded[leaf_pos] = Some(DecodedLeaf {
            array,
            row_count: selected,
            ancestors: Vec::new(),
            var_bytes_written: 0,
        });
    }
    Ok(pre_decoded)
}

/// Trims leading and trailing unselected rows from a window subset mask so `skip_leaf_gap`
/// and `decode_one_leaf` only ever pause inside pages that contain at least one selected row,
/// avoiding touches to pruned pages that were never fetched under sparse `OffsetIndex` I/O.
#[inline(never)]
fn trim_window_subset(
    window_start: u64,
    window_rows: u32,
    selected: usize,
    window_mask: &[u8],
) -> (u64, u32, usize, Option<Cow<'_, [u8]>>) {
    if selected == window_rows as usize || selected == 0 {
        return (window_start, window_rows, selected, None);
    }
    if let (Some(first_set), Some(last_set)) = (
        first_set_bit(window_mask, window_rows),
        last_set_bit(window_mask, window_rows),
    ) {
        let eff_rows = last_set - first_set + 1;
        if first_set == 0 && eff_rows == window_rows {
            (
                window_start,
                window_rows,
                selected,
                Some(Cow::Borrowed(window_mask)),
            )
        } else {
            let trimmed = extract_window_mask(window_mask, first_set, eff_rows);
            (
                window_start + u64::from(first_set),
                eff_rows,
                selected,
                Some(Cow::Owned(trimmed)),
            )
        }
    } else {
        (
            window_start,
            window_rows,
            selected,
            Some(Cow::Borrowed(window_mask)),
        )
    }
}

#[inline(never)]
fn compact_window_array(
    array: &dyn Array,
    decoded_mask: Option<&[u8]>,
    window_mask: &[u8],
    window_rows: u32,
) -> Result<ArrayRef, ArrowError> {
    let rel = build_relative_filter_mask(decoded_mask, window_mask, window_rows, array.len());
    let filtered = arrow_select::filter::filter(array, &rel)?;
    // When a selective filter keeps <= 25% of rows from a `StringViewArray` /
    // `BinaryViewArray`, release references to the large zero-copy decompressed Parquet
    // page buffers immediately via `gc()` so `PageScratch` can reuse its buffers in place
    // instead of allocating and zero-filling a fresh page buffer on every subsequent page.
    if filtered.len().saturating_mul(4) <= array.len() {
        if let Some(sv) = filtered.as_any().downcast_ref::<StringViewArray>()
            && !sv.data_buffers().is_empty()
        {
            return Ok(Arc::new(sv.gc()));
        }
        if let Some(bv) = filtered.as_any().downcast_ref::<BinaryViewArray>()
            && !bv.data_buffers().is_empty()
        {
            return Ok(Arc::new(bv.gc()));
        }
    }
    Ok(filtered)
}

/// Computes the next skip step when jumping across `gap` unselected rows with an
/// `OffsetIndex` attached.
///
/// Keeps steps bounded by `max_step` (so `zero_mask` stays small) while ensuring the
/// intermediate stop never lands strictly inside an unfetched data page. If a single
/// completely-skipped page exceeds `max_step`, advances across that whole page in one
/// step so `ColumnReader::advance_to_page_or_skip` jumps over it without opening its
/// header.
fn next_indexed_skip_step(
    locations: &[parkay::index::PageLocation],
    rg_rows: u64,
    current_row: u64,
    gap: u64,
    max_step: u64,
) -> u32 {
    if gap <= max_step {
        return gap as u32;
    }
    let target_end = current_row.saturating_add(gap);
    let desired_end = current_row.saturating_add(max_step);
    let idx = locations.partition_point(|loc| loc.first_row_index() <= desired_end);
    if idx == 0 {
        return max_step as u32;
    }
    let page_idx = idx - 1;
    let page_start = locations[page_idx].first_row_index();
    let page_end = locations
        .get(page_idx + 1)
        .map_or(rg_rows, parkay::index::PageLocation::first_row_index);

    if page_start < desired_end && desired_end < page_end {
        if page_start > current_row {
            // Stop cleanly on `page_idx`'s boundary so `advance_to_page_or_skip` never
            // tries to open an unfetched page mid-way.
            return (page_start - current_row) as u32;
        }
        if page_start == current_row
            && page_end <= target_end
            && let Ok(full_page) = u32::try_from(page_end - current_row)
        {
            // A single entirely-skipped page is larger than `max_step`: jump the whole
            // page in one call so its bytes never need to be fetched.
            return full_page;
        }
        // Either `current_row` is already mid-page (so the page is already open) or
        // `target_end < page_end` (so this page contains the selected target row and was
        // fetched); stepping by `max_step` inside it is safe.
    }
    max_step as u32
}

#[inline(never)]
fn skip_leaf_gap_indexed(
    rt: &mut LeafRuntime,
    leaf_plan: &LeafPlan,
    source: &impl ChunkDataSource,
    codecs: &mut Codecs,
    parquet_schema: &parkay::schema::Schema,
    offset_index: (&parkay::index::OffsetIndex, u64),
    mut gap: u64,
) -> Result<(), ArrowError> {
    // When an `OffsetIndex` is attached, skip via `read_selected_indexed` with an
    // all-zero mask so pruned pages that were never fetched are jumped over without
    // reading their headers. Align intermediate steps to page boundaries so a large
    // gap never pauses inside an unfetched page.
    const MAX_SKIP_STEP: u64 = 1 << 20;
    let (oi, rg_rows) = offset_index;
    let locations = oi.locations();
    let mut current_row = rt.rows_consumed;
    let mut zero_mask: Vec<u8> = Vec::new();
    while gap > 0 {
        let step = next_indexed_skip_step(locations, rg_rows, current_row, gap, MAX_SKIP_STEP);
        let needed_len = (step as usize).div_ceil(8);
        if zero_mask.len() < needed_len {
            zero_mask.resize(needed_len, 0);
        }
        let sel = RowSelection::new(&zero_mask[..needed_len], step)?;
        drop(decode_one_leaf(
            rt,
            leaf_plan,
            source,
            codecs,
            parquet_schema,
            Some(offset_index),
            step,
            0,
            Some(sel),
        )?);
        let step_u64 = u64::from(step);
        current_row += step_u64;
        gap -= step_u64;
    }
    Ok(())
}

#[inline(never)]
fn skip_leaf_gap_unindexed(
    rt: &mut LeafRuntime,
    leaf_plan: &LeafPlan,
    source: &impl ChunkDataSource,
    codecs: &mut Codecs,
    mut gap: u64,
) -> Result<(), ArrowError> {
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

#[inline(never)]
fn skip_leaf_gap(
    rt: &mut LeafRuntime,
    leaf_plan: &LeafPlan,
    source: &impl ChunkDataSource,
    codecs: &mut Codecs,
    parquet_schema: &parkay::schema::Schema,
    offset_index: Option<(&parkay::index::OffsetIndex, u64)>,
    gap: u64,
) -> Result<(), ArrowError> {
    if let Some(oi_info) = offset_index {
        skip_leaf_gap_indexed(rt, leaf_plan, source, codecs, parquet_schema, oi_info, gap)
    } else {
        skip_leaf_gap_unindexed(rt, leaf_plan, source, codecs, gap)
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::{Array, StringViewArray};
    use parkay::Limits;
    use parkay::index::OffsetIndex;

    use super::{compact_window_array, next_indexed_skip_step};

    fn build_offset_index(first_rows: &[u64], rg_rows: u64) -> OffsetIndex {
        fn write_varint(buf: &mut Vec<u8>, mut v: u64) {
            while v >= 0x80 {
                buf.push((v as u8 & 0x7F) | 0x80);
                v >>= 7;
            }
            buf.push(v as u8);
        }
        fn write_zigzag_i32(buf: &mut Vec<u8>, v: i32) {
            let z = ((v << 1) ^ (v >> 31)).cast_unsigned();
            write_varint(buf, u64::from(z));
        }
        fn write_zigzag_i64(buf: &mut Vec<u8>, v: i64) {
            let z = ((v << 1) ^ (v >> 63)).cast_unsigned();
            write_varint(buf, z);
        }

        // OffsetIndex { 1: list<PageLocation> }
        // PageLocation { 1: i64 offset, 2: i32 compressed_page_size, 3: i64 first_row_index }
        let mut buf = Vec::new();
        buf.push((1 << 4) | 0x09); // field 1, LIST
        let count = first_rows.len();
        if count < 15 {
            buf.push(((count as u8) << 4) | 0x0C);
        } else {
            buf.push(0xF0 | 0x0C);
            write_varint(&mut buf, count as u64);
        }
        for (i, &first_row) in first_rows.iter().enumerate() {
            let offset = 4_i64 + i64::try_from(i).unwrap() * 100;
            buf.push((1 << 4) | 0x06); // field 1: offset (i64)
            write_zigzag_i64(&mut buf, offset);
            buf.push((1 << 4) | 0x05); // field 2: compressed_page_size (i32)
            write_zigzag_i32(&mut buf, 100);
            buf.push((1 << 4) | 0x06); // field 3: first_row_index (i64)
            write_zigzag_i64(&mut buf, i64::try_from(first_row).unwrap());
            buf.push(0); // end PageLocation
        }
        buf.push(0); // end OffsetIndex

        let mut oi = OffsetIndex::new();
        oi.decode(&buf, rg_rows, &Limits::new()).unwrap();
        oi
    }

    #[test]
    fn next_indexed_skip_step_aligns_down_to_page_boundary() {
        let starts: Vec<u64> = (0..110).map(|i| i * 10_000).collect();
        let oi = build_offset_index(&starts, 1_100_000);
        let max_step = 1 << 20;

        // `0 + 1_048_576` falls mid-page inside [1_040_000, 1_050_000); must align down.
        let step1 = next_indexed_skip_step(oi.locations(), 1_100_000, 0, 1_095_000, max_step);
        assert_eq!(step1, 1_040_000);

        // Remaining gap fits within `max_step`.
        let step2 = next_indexed_skip_step(oi.locations(), 1_100_000, 1_040_000, 55_000, max_step);
        assert_eq!(step2, 55_000);
    }

    #[test]
    fn next_indexed_skip_step_jumps_single_pruned_page_larger_than_max_step() {
        let oi = build_offset_index(&[0, 1_500_000], 1_510_000);
        let max_step = 1 << 20;

        // Entire page 0 [0, 1_500_000) is inside the gap: jump it in one step.
        let step1 = next_indexed_skip_step(oi.locations(), 1_510_000, 0, 1_505_000, max_step);
        assert_eq!(step1, 1_500_000);
        let step2 = next_indexed_skip_step(oi.locations(), 1_510_000, 1_500_000, 5_000, max_step);
        assert_eq!(step2, 5_000);
    }

    #[test]
    fn next_indexed_skip_step_handles_mid_page_start_and_huge_target_page() {
        // Mid-page in p0 [0, 100), followed by huge pruned p1 [100, 1_500_100).
        let oi = build_offset_index(&[0, 100, 1_500_100], 1_510_000);
        let max_step = 1 << 20;
        let step1 = next_indexed_skip_step(oi.locations(), 1_510_000, 50, 1_505_050, max_step);
        assert_eq!(step1, 50);
        let step2 = next_indexed_skip_step(oi.locations(), 1_510_000, 100, 1_505_000, max_step);
        assert_eq!(step2, 1_500_000);

        // Target lands inside a huge fetched page [0, 1_500_000): step by `max_step`.
        let oi_huge = build_offset_index(&[0, 1_500_000], 1_510_000);
        let step_in_target =
            next_indexed_skip_step(oi_huge.locations(), 1_510_000, 0, 1_400_000, max_step);
        assert_eq!(step_in_target, max_step as u32);
    }

    #[test]
    fn next_indexed_skip_step_keeps_exact_page_boundary() {
        let max_step = 1_u64 << 20;
        let oi = build_offset_index(&[0, max_step], max_step + 10_000);
        let step = next_indexed_skip_step(
            oi.locations(),
            max_step + 10_000,
            0,
            max_step + 5_000,
            max_step,
        );
        assert_eq!(step, max_step as u32);
    }

    #[test]
    fn compact_window_array_gcs_sparse_string_view() {
        let values: Vec<String> = (0..100)
            .map(|i| format!("long-out-of-line-log-body-entry-{i:04}-payload"))
            .collect();
        let sv = StringViewArray::from(values);
        let orig_bytes: usize = sv
            .data_buffers()
            .iter()
            .map(arrow_buffer::Buffer::len)
            .sum();
        assert!(orig_bytes > 2000);

        let mut window_mask = vec![0_u8; 13];
        window_mask[0] = 1;
        let compacted = compact_window_array(&sv, None, &window_mask, 100).unwrap();
        let out_sv = compacted
            .as_any()
            .downcast_ref::<StringViewArray>()
            .expect("StringViewArray");
        assert_eq!(out_sv.len(), 1);
        assert_eq!(
            out_sv.value(0),
            "long-out-of-line-log-body-entry-0000-payload"
        );
        let new_bytes: usize = out_sv
            .data_buffers()
            .iter()
            .map(arrow_buffer::Buffer::len)
            .sum();
        assert!(
            new_bytes < orig_bytes / 10,
            "expected GC to release oversized page buffer: new={new_bytes}, orig={orig_bytes}"
        );
    }
}
