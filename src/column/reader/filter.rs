//! Single-column predicate filtering (`filter` and `filter_indexed`).

use super::indexed::{IndexedPages, PageAdvance};
use super::{
    BlockBudget, COMPACT_BITMAP_BYTES, COMPACT_BLOCK_ROWS, COMPACT_VARIABLE_BYTES_MAX,
    ColumnReader, DictionaryUse,
};
use crate::column::chunk::{ChunkPlan, ValuesLayout};
use crate::column::output::{ChunkBytes, FilterProgress, Stopped};
use crate::column::page::ActivePage;
use crate::column::predicate::{DictMatchSummary, FilterKind, PreparedPredicate};
use crate::column::selection::RowSelectionMut;
use crate::errors::{ReadError, Unsupported};
use crate::page::Codecs;
use crate::pruning::{OffsetIndex, Predicate};

impl ColumnReader {
    /// Evaluates `predicate` over the rows currently selected (`1`) in `selection`,
    /// combining the result into `selection` in place with bitwise AND.
    ///
    /// Supports multi-column filter chaining: pages whose incoming selection bits are all
    /// `0` are skipped without fetching, checksumming, or decompressing their bodies.
    /// `IsNull` / `IsNotNull` predicates evaluate from definition levels without decoding
    /// values; dictionary-encoded pages evaluate the predicate once per dictionary into a
    /// reusable bitset and evaluate repeated RLE runs once per run; `RLE` `BOOLEAN` pages
    /// evaluate repeated runs once per run.
    ///
    /// If `bytes` does not hold the next page header or body, this returns
    /// [`FilterProgress::stopped`] as `Some(Stopped::MissingBytes { .. })`. Resume with
    /// `selection.slice_mut(progress.rows_consumed(), remaining)` after fetching the
    /// requested byte range.
    ///
    /// # Errors
    ///
    /// Returns [`ReadError::Unsupported`] with [`Unsupported::RepeatedFilter`] if called on
    /// a repeated column, [`ReadError::Unsupported`] with
    /// [`Unsupported::DictionaryCodesFilter`] if called in dictionary-codes mode,
    /// [`ReadError::PredicateTypeMismatch`] if a literal in `predicate` does not match the
    /// column's physical type or `FIXED_LEN_BYTE_ARRAY` width, or page decode / checksum
    /// errors if a touched page is malformed.
    pub fn filter(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        predicate: &Predicate<'_>,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<FilterProgress, ReadError> {
        self.filter_inner(bytes, codecs, predicate, selection, None)
    }

    /// Evaluates `predicate` over the rows currently selected (`1`) in `selection`,
    /// combining the result into `selection` in place with bitwise AND, and using
    /// `offset_index` to jump directly over whole all-zero data pages without reading
    /// their page headers or bodies.
    ///
    /// # Errors
    ///
    /// Returns [`ReadError::OffsetIndexOutOfChunk`] if any [`PageLocation`](crate::pruning::PageLocation)
    /// in `offset_index` lies outside the column chunk's byte range,
    /// [`ReadError::OffsetIndexMismatch`] if `offset_index` disagrees with
    /// `row_group_row_count` or any decoded page's row count, or any error returned by
    /// [`filter`](Self::filter).
    pub fn filter_indexed(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        offset_index: &OffsetIndex,
        row_group_row_count: u64,
        predicate: &Predicate<'_>,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<FilterProgress, ReadError> {
        let Some(plan) = self.chunk else {
            return Ok(FilterProgress::stopped_at(if selection.is_empty() {
                None
            } else {
                Some(Stopped::ChunkEnd)
            }));
        };
        let indexed = self.indexed_pages(offset_index, row_group_row_count, plan)?;
        self.filter_inner(bytes, codecs, predicate, selection, Some(indexed))
    }

    /// Canonical implementation shared by [`filter`](Self::filter) and
    /// [`filter_indexed`](Self::filter_indexed).
    fn filter_inner(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        predicate: &Predicate<'_>,
        selection: &mut RowSelectionMut<'_>,
        mut offset_index: Option<IndexedPages<'_>>,
    ) -> Result<FilterProgress, ReadError> {
        let Some(plan) = self.chunk else {
            return Ok(FilterProgress::stopped_at(if selection.is_empty() {
                None
            } else {
                Some(Stopped::ChunkEnd)
            }));
        };
        if plan.repeated() {
            return Err(ReadError::Unsupported(Unsupported::RepeatedFilter));
        }
        if self.dictionary_codes {
            return Err(ReadError::Unsupported(Unsupported::DictionaryCodesFilter));
        }
        let prepared = PreparedPredicate::new(
            predicate,
            plan.compare_order,
            plan.stored_form,
            plan.leaf_nullable(),
            &mut self.storage.in_scratch,
        )?;

        let total_rows = selection.row_count();
        let mut consumed = 0_u32;
        let mut dict_summary: Option<DictMatchSummary> = None;

        // Bounded: every pass consumes at least one row, starts a page, or leaves the loop.
        let stopped = loop {
            let selection_left = total_rows - consumed;
            if selection_left == 0 {
                break None;
            }
            if self.page.is_none() {
                match self.advance_to_page_or_skip(
                    bytes,
                    plan,
                    offset_index.as_mut(),
                    selection_left,
                    |n| !selection.any_selected(consumed, n),
                )? {
                    PageAdvance::Loaded => {}
                    PageAdvance::Skipped(rows) => {
                        consumed += rows;
                        continue;
                    }
                    PageAdvance::Stop(stop) => break Some(stop),
                }
            }
            let page_rows = self
                .page
                .as_ref()
                .map_or(0, ActivePage::entries_left)
                .min(selection_left);
            let Some(mut page_sel) = selection.slice_mut(consumed, page_rows) else {
                debug_assert!(false, "page_rows within selection bounds");
                break None;
            };
            let (done, stop) = self.filter_active_page(
                bytes,
                codecs,
                plan,
                &prepared,
                &mut dict_summary,
                &mut page_sel,
            )?;
            consumed += done;
            if let Some(stop) = stop {
                break Some(stop);
            }
        };

        let rows_matched = selection.count_ones_range(0, consumed);
        Ok(FilterProgress {
            rows_consumed: consumed,
            rows_matched,
            stopped,
        })
    }

    /// Dispatches predicate filtering for `selection.row_count()` rows of `self.page`
    /// across the fast paths (all-zero skip, constant/nullness, dictionary bitset,
    /// `RLE` `BOOLEAN`, and canonical 256-row block-staged decode). Returns
    /// `(rows_consumed, stop)`.
    fn filter_active_page(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        plan: ChunkPlan,
        prepared: &PreparedPredicate<'_>,
        dict_summary: &mut Option<DictMatchSummary>,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(u32, Option<Stopped>), ReadError> {
        let page_rows = selection.row_count();
        // 1. All-zero incoming selection page: skip without touching body bytes.
        if !selection.any_selected(0, page_rows) {
            self.skip_active_page_rows(page_rows);
            return Ok((page_rows, None));
        }

        // 2. Constant-false or nullness predicates.
        match prepared.kind() {
            FilterKind::AlwaysFalse => {
                selection.fill(false);
                self.skip_active_page_rows(page_rows);
                return Ok((page_rows, None));
            }
            FilterKind::IsNull => {
                let stop = self.filter_page_nullness(bytes, codecs, plan, true, selection)?;
                let done = if stop.is_none() { page_rows } else { 0 };
                return Ok((done, stop));
            }
            FilterKind::IsNotNull => {
                if !plan.leaf_nullable() {
                    self.skip_active_page_rows(page_rows);
                    return Ok((page_rows, None));
                }
                let stop = self.filter_page_nullness(bytes, codecs, plan, false, selection)?;
                let done = if stop.is_none() { page_rows } else { 0 };
                return Ok((done, stop));
            }
            FilterKind::Boolean(target)
                if self.page.as_ref().is_some_and(ActivePage::is_rle_boolean) =>
            {
                let Some(page) = &mut self.page else {
                    return Ok((0, None));
                };
                let (mut buffers, compact) = self.storage.buffers_and_compact(codecs);
                let stop = page.filter_rle_boolean(
                    bytes,
                    plan,
                    &mut buffers,
                    target,
                    selection,
                    &mut compact.validity,
                )?;
                if page.entries_left() == 0 {
                    self.clear_page();
                }
                let done = if stop.is_none() { page_rows } else { 0 };
                return Ok((done, stop));
            }
            FilterKind::Boolean(_) | FilterKind::Values => {}
        }

        // 3. Dictionary-encoded page: evaluate once per dictionary into reusable bitset.
        if self.page.as_ref().is_some_and(ActivePage::uses_dictionary) {
            return self.filter_page_dictionary(
                bytes,
                codecs,
                plan,
                prepared,
                dict_summary,
                selection,
            );
        }

        // 4. All other encodings: canonical 256-row block-staged decode + compare.
        self.filter_page_staged(bytes, codecs, plan, prepared, selection)
    }

    /// Evaluates a value predicate over `selection.row_count()` rows of a
    /// dictionary-encoded page, lazily evaluating the dictionary once per `filter()` call
    /// into `dict_match_bits`.
    fn filter_page_dictionary(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        plan: ChunkPlan,
        prepared: &PreparedPredicate<'_>,
        dict_summary: &mut Option<DictMatchSummary>,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(u32, Option<Stopped>), ReadError> {
        let page_rows = selection.row_count();
        if let Some(stop) =
            self.ensure_dictionary_ready(bytes, codecs, plan, DictionaryUse::Read)?
        {
            return Ok((0, Some(stop)));
        }
        let summary = *dict_summary.get_or_insert_with(|| {
            prepared.eval_dictionary(
                &self.storage.dictionary,
                plan.stored_form,
                &self.storage.in_scratch,
                &mut self.storage.dict_match_bits,
            )
        });
        match summary {
            DictMatchSummary::AllFalse => {
                selection.fill(false);
                self.skip_active_page_rows(page_rows);
                Ok((page_rows, None))
            }
            DictMatchSummary::AllTrue => {
                if !plan.leaf_nullable() {
                    self.skip_active_page_rows(page_rows);
                    return Ok((page_rows, None));
                }
                let stop = self.filter_page_nullness(bytes, codecs, plan, false, selection)?;
                let done = if stop.is_none() { page_rows } else { 0 };
                Ok((done, stop))
            }
            DictMatchSummary::Mixed => {
                let Some(page) = &mut self.page else {
                    return Ok((0, None));
                };
                let (mut buffers, compact, dict_bits) = self.storage.buffers_and_filter(codecs);
                let stop = page.filter_dictionary(
                    bytes,
                    plan,
                    &mut buffers,
                    dict_bits,
                    selection,
                    &mut compact.validity,
                )?;
                if page.entries_left() == 0 {
                    self.clear_page();
                }
                let done = if stop.is_none() { page_rows } else { 0 };
                Ok((done, stop))
            }
        }
    }

    /// Evaluates `IsNull` / `IsNotNull` over `selection.row_count()` rows of `self.page`
    /// from definition levels alone, dropping `self.page` when exhausted.
    fn filter_page_nullness(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        plan: ChunkPlan,
        is_null: bool,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<Option<Stopped>, ReadError> {
        // Whole-page nullness filtering finishes and drops `self.page`, so `scratch` is
        // never held past this call and the dictionary never needs to be loaded. Only a
        // partial-page nullness filter that leaves `self.page` prepared in `scratch`
        // needs any pending dictionary loaded first to preserve `load_dictionary`'s
        // scratch invariant.
        let partial_page = self
            .page
            .as_ref()
            .is_some_and(|p| selection.row_count() < p.entries_left());
        if partial_page
            && let Some(stop) =
                self.ensure_dictionary_ready(bytes, codecs, plan, DictionaryUse::Read)?
        {
            return Ok(Some(stop));
        }
        let Some(page) = &mut self.page else {
            return Ok(None);
        };
        let (mut buffers, compact) = self.storage.buffers_and_compact(codecs);
        let stop = page.filter_nullness(
            bytes,
            plan,
            &mut buffers,
            is_null,
            selection,
            &mut compact.validity,
        )?;
        if page.entries_left() == 0 {
            self.clear_page();
        }
        Ok(stop)
    }

    /// Canonical 256-row block-staged predicate evaluation for non-dictionary,
    /// non-RLE-boolean pages (`PLAIN`, `DELTA_*`, `BYTE_STREAM_SPLIT`, `ALP`).
    fn filter_page_staged(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        plan: ChunkPlan,
        prepared: &PreparedPredicate<'_>,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(u32, Option<Stopped>), ReadError> {
        let max_block_rows = match plan.values_layout() {
            ValuesLayout::Fixed { value_size } => {
                COMPACT_BLOCK_ROWS.min((COMPACT_VARIABLE_BYTES_MAX as u32 / value_size).max(1))
            }
            ValuesLayout::Bitmap | ValuesLayout::Variable => COMPACT_BLOCK_ROWS,
        };
        let page_rows = selection.row_count();
        let mut done = 0_u32;
        while done < page_rows {
            let block_rows = (page_rows - done).min(max_block_rows);
            if !selection.any_selected(done, block_rows) {
                self.skip_active_page_rows(block_rows);
                done += block_rows;
                continue;
            }
            let Some(page) = &mut self.page else {
                return Ok((done, None));
            };
            let budget = BlockBudget {
                rows: block_rows,
                variable_values_room: COMPACT_VARIABLE_BYTES_MAX,
            };
            let mut step =
                match self
                    .storage
                    .stage_compact_block(page, bytes, plan, codecs, &[], budget)?
                {
                    Ok(step) => step,
                    Err(stop) => return Ok((done, Some(stop))),
                };
            if step.slots == 0
                && let Some(full) = step.output_full
            {
                let next_size = full.next_value_size;
                let limit = self.limits.page_size_max().min(i32::MAX.cast_unsigned());
                if next_size > limit {
                    return Err(ReadError::OffsetsBeyondLimit);
                }
                // A single variable-width value exceeded the default 64 KiB staging cap:
                // grow the staging buffer only for that single string and decode one row.
                let single = BlockBudget {
                    rows: 1,
                    variable_values_room: next_size as usize,
                };
                step = match self.storage.stage_compact_block(
                    page,
                    bytes,
                    plan,
                    codecs,
                    &[],
                    single,
                )? {
                    Ok(decoded) => decoded,
                    Err(stopped) => return Ok((done, Some(stopped))),
                };
            }
            if step.slots == 0 {
                return Err(ReadError::OffsetsBeyondLimit);
            }
            if step.values == 0 {
                selection.fill_range(done, step.slots, false);
            } else {
                let mut match_mask = [0_u8; COMPACT_BITMAP_BYTES];
                prepared.eval_staged_block(
                    &self.storage.compact_scratch.values,
                    &self.storage.compact_scratch.offsets,
                    step.slots,
                    plan.stored_form,
                    &self.storage.in_scratch,
                    &mut match_mask,
                );
                if step.values < step.slots {
                    let byte_count = (step.slots as usize).div_ceil(8);
                    for i in 0..byte_count {
                        match_mask[i] &= self.storage.compact_scratch.validity[i];
                    }
                }
                selection.and_range(done, &match_mask, 0, step.slots);
            }
            done += step.slots;
            if page.entries_left() == 0 {
                self.clear_page();
            }
        }
        Ok((done, None))
    }
}
