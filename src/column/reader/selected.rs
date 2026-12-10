//! Selection-aware column decoding (`read_selected` and `read_selected_indexed`).

use super::indexed::{IndexedPages, PageAdvance};
use super::{
    BlockBudget, COMPACT_BLOCK_ROWS, COMPACT_VARIABLE_BYTES_MAX, ColumnReader, DictionaryUse,
    read_step,
};
use crate::column::batch::BatchTarget;
use crate::column::chunk::{ChunkPlan, ValuesLayout};
use crate::column::layout::{CodeWidth, CodesDecode};
use crate::column::output::{ChunkBytes, ColumnOutput, SelectionProgress, Stopped};
use crate::column::page::{ActivePage, DictionaryState};
use crate::column::selection::{PageStrategy, RowSelection, choose_page_strategy};
use crate::errors::ReadError;
use crate::page::Codecs;
use crate::pruning::OffsetIndex;

impl ColumnReader {
    /// Decodes only the rows marked `1` in `selection` into `output`, skipping unselected
    /// rows and whole unselected pages without decompressing their bodies.
    ///
    /// `output` only needs room for the selected rows (not `selection.row_count()`). If
    /// `output` fills before all rows of `selection` are processed, this returns
    /// [`SelectionProgress::stopped`] as `Some(Stopped::OutputFull { .. })`; flush or
    /// grow `output` and resume with
    /// `selection.slice(progress.rows_consumed(), selection.row_count() - progress.rows_consumed())`.
    ///
    /// # Errors
    ///
    /// Returns the same validation and page-decode errors as [`read`](Self::read).
    pub fn read_selected(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        selection: RowSelection<'_>,
        output: &mut ColumnOutput<'_, '_>,
    ) -> Result<SelectionProgress, ReadError> {
        self.read_selected_inner(bytes, codecs, selection, output, None)
    }

    /// Decodes only the rows marked `1` in `selection` into `output`, using
    /// `offset_index` to jump directly over whole all-zero data pages without reading
    /// their page headers or bodies.
    ///
    /// # Errors
    ///
    /// Returns [`ReadError::OffsetIndexOutOfChunk`] if any [`PageLocation`](crate::pruning::PageLocation)
    /// in `offset_index` lies outside the column chunk's byte range,
    /// [`ReadError::OffsetIndexMismatch`] if `offset_index` disagrees with
    /// `row_group_row_count` or any decoded page's row count, or any error returned by
    /// [`read_selected`](Self::read_selected).
    pub fn read_selected_indexed(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        offset_index: &OffsetIndex,
        row_group_row_count: u64,
        selection: RowSelection<'_>,
        output: &mut ColumnOutput<'_, '_>,
    ) -> Result<SelectionProgress, ReadError> {
        let Some(plan) = self.chunk else {
            return Ok(SelectionProgress::stopped_at(if selection.is_empty() {
                None
            } else {
                Some(Stopped::ChunkEnd)
            }));
        };
        let indexed = self.indexed_pages(offset_index, row_group_row_count, plan)?;
        self.read_selected_inner(bytes, codecs, selection, output, Some(indexed))
    }

    /// Canonical implementation shared by [`read_selected`](Self::read_selected) and
    /// [`read_selected_indexed`](Self::read_selected_indexed).
    fn read_selected_inner(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        selection: RowSelection<'_>,
        output: &mut ColumnOutput<'_, '_>,
        offset_index: Option<IndexedPages<'_>>,
    ) -> Result<SelectionProgress, ReadError> {
        let Some(mut plan) = self.chunk else {
            return Ok(SelectionProgress::stopped_at(if selection.is_empty() {
                None
            } else {
                Some(Stopped::ChunkEnd)
            }));
        };
        if self.dictionary_codes {
            let DictionaryState::Ready { entry_count } = self.dict_state else {
                return Err(ReadError::DictionaryNotRead);
            };
            plan = plan.with_codes(CodesDecode {
                dictionary_value_count: entry_count,
                code_width: CodeWidth::for_dict_len(entry_count),
            });
        }
        let selected_count = selection.selected_count();
        if plan.repeated() {
            return self.read_selected_repeated(
                bytes,
                codecs,
                plan,
                selection,
                output,
                offset_index,
            );
        }
        let mut batch = BatchTarget::reserve_selected(output, plan, selected_count)?;
        let (consumed, stopped) =
            self.read_selected_pages(bytes, codecs, plan, selection, &mut batch, offset_index)?;
        let progress = batch.commit(stopped);
        Ok(SelectionProgress {
            rows_consumed: consumed,
            rows_written: progress.row_count(),
            null_count: progress.null_count(),
            stopped: match progress.stopped() {
                Stopped::Done => None,
                other => Some(other),
            },
        })
    }

    /// Run-by-run selection loop for repeated columns (`repetition_level_max > 0`).
    ///
    /// Alternates between [`Self::read_repeated_pages`] on selected runs and
    /// [`Self::skip_repeated_pages`] on unselected runs. Whole untouched V2 pages covered
    /// by an unselected run are skipped by header row count without fetching or
    /// decompressing their body. When a selected row pauses mid-row (`Stopped::OutputFull`
    /// or `Stopped::MissingBytes`), `self.row_state` remains [`super::RowState::OpenRead`]
    /// and that open row is not counted in `rows_consumed` or `rows_written`, so resuming
    /// with `selection.slice(progress.rows_consumed(), ...)` starts on the same `1` bit
    /// and finishes draining the open row before advancing. When an unselected V1 run ends
    /// on a page boundary mid-row, `self.row_state` becomes [`super::RowState::OpenSkip`],
    /// which [`Self::read_repeated_pages`] and [`Self::skip_repeated_pages`] drain before
    /// starting the next row.
    fn read_selected_repeated(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        plan: ChunkPlan,
        selection: RowSelection<'_>,
        output: &mut ColumnOutput<'_, '_>,
        mut offset_index: Option<IndexedPages<'_>>,
    ) -> Result<SelectionProgress, ReadError> {
        let selected_count = selection.selected_count();
        let _ = BatchTarget::reserve(output, plan, selected_count)?;
        let total = selection.row_count();
        let mut consumed = 0_u32;
        let mut rows_written = 0_u32;
        let mut null_count = 0_u32;
        while consumed < total {
            let (is_selected, run_len) = selection.next_run(consumed, total - consumed);
            if is_selected {
                let mut batch = BatchTarget::reserve(output, plan, run_len)?;
                let stop = self.read_repeated_pages(
                    bytes,
                    codecs,
                    plan,
                    &mut batch,
                    offset_index.as_mut(),
                )?;
                let progress = batch.commit(stop);
                consumed += progress.row_count();
                rows_written += progress.row_count();
                null_count += progress.null_count();
                if stop != Stopped::Done {
                    return Ok(SelectionProgress {
                        rows_consumed: consumed,
                        rows_written,
                        null_count,
                        stopped: Some(stop),
                    });
                }
            } else {
                let progress =
                    self.skip_repeated_pages(bytes, codecs, plan, run_len, offset_index.as_mut())?;
                consumed += progress.row_count();
                if progress.stopped() != Stopped::Done {
                    return Ok(SelectionProgress {
                        rows_consumed: consumed,
                        rows_written,
                        null_count,
                        stopped: Some(progress.stopped()),
                    });
                }
            }
        }
        Ok(SelectionProgress {
            rows_consumed: consumed,
            rows_written,
            null_count,
            stopped: None,
        })
    }

    /// Per-page selection dispatch loop for non-repeated columns. Returns
    /// `(rows_consumed, stopped)`.
    fn read_selected_pages(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        plan: ChunkPlan,
        selection: RowSelection<'_>,
        batch: &mut BatchTarget<'_, '_>,
        mut offset_index: Option<IndexedPages<'_>>,
    ) -> Result<(u32, Stopped), ReadError> {
        let total_rows = selection.row_count();
        let mut consumed = 0_u32;
        // Bounded: every pass consumes at least one row, starts a page, or leaves the loop.
        loop {
            let selection_left = total_rows - consumed;
            if selection_left == 0 {
                return Ok((consumed, Stopped::Done));
            }
            if self.page.is_none() {
                match self.advance_to_page_or_skip(
                    bytes,
                    plan,
                    offset_index.as_mut(),
                    selection_left,
                    |n| selection.stats(consumed, n).selected_count == 0,
                )? {
                    PageAdvance::Loaded => {}
                    PageAdvance::Skipped(rows) => {
                        consumed += rows;
                        continue;
                    }
                    PageAdvance::Stop(stop) => return Ok((consumed, stop)),
                }
            }
            let page_entries_left = self.page.as_ref().map_or(0, ActivePage::entries_left);
            let page_rows = page_entries_left.min(selection_left);
            let Some(page_sel) = selection.slice(consumed, page_rows) else {
                debug_assert!(false, "page_rows within selection bounds");
                return Ok((consumed, Stopped::Done));
            };
            let stats = page_sel.stats(0, page_rows);
            let supports_compact = match plan.values_layout() {
                ValuesLayout::Fixed { .. } | ValuesLayout::Bitmap => true,
                ValuesLayout::Variable => batch.variable_values_room() > 0,
            };
            let (done, stop) = match choose_page_strategy(stats, page_rows, supports_compact) {
                PageStrategy::SkipAll => {
                    self.skip_active_page_rows(page_rows);
                    (page_rows, None)
                }
                PageStrategy::ReadAll => {
                    self.read_selected_all(bytes, codecs, plan, batch, page_rows)?
                }
                PageStrategy::SkipRuns => {
                    self.read_selected_skip_runs(bytes, codecs, plan, page_sel, batch)?
                }
                PageStrategy::DecodeThenCompact => {
                    self.read_selected_decode_compact(bytes, codecs, plan, page_sel, batch)?
                }
            };
            consumed += done;
            if let Some(stop) = stop {
                return Ok((consumed, stop));
            }
        }
    }

    /// Decodes `count` contiguous selected rows directly from `self.page` into `batch`.
    /// Returns `(rows_consumed, stop)`.
    fn read_selected_all(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        plan: ChunkPlan,
        batch: &mut BatchTarget<'_, '_>,
        count: u32,
    ) -> Result<(u32, Option<Stopped>), ReadError> {
        let mut done = 0_u32;
        while done < count {
            let remaining = count - done;
            if batch.slots_left() == 0 {
                let stop = batch.output_full_for(batch.limiting_buffer(), remaining);
                return Ok((done, Some(stop)));
            }
            if let Some(stop) =
                self.ensure_dictionary_ready(bytes, codecs, plan, DictionaryUse::Read)?
            {
                return Ok((done, Some(stop)));
            }
            let Some(page) = &mut self.page else {
                return Ok((done, None));
            };
            let slot_count = remaining
                .min(batch.slots_left())
                .min(batch.variable_step_slot_cap());
            let before = batch.slots_written();
            let mut buffers = self.storage.buffers(codecs);
            let step_stop = read_step(page, bytes, plan, &mut buffers, batch, slot_count)?;
            let written = batch.slots_written() - before;
            done += written;
            if page.entries_left() == 0 {
                self.clear_page();
            }
            if let Some(stop) = step_stop {
                return Ok((done, Some(stop)));
            }
        }
        Ok((done, None))
    }

    /// Processes `page_selection` of `self.page` by alternating skips on `false` runs and
    /// direct `read_step` calls on `true` runs. Returns `(rows_consumed, stop)`.
    fn read_selected_skip_runs(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        plan: ChunkPlan,
        page_selection: RowSelection<'_>,
        batch: &mut BatchTarget<'_, '_>,
    ) -> Result<(u32, Option<Stopped>), ReadError> {
        let page_rows = page_selection.row_count();
        let mut done = 0_u32;
        while done < page_rows {
            let (is_selected, run_len) = page_selection.next_run(done, page_rows - done);
            if !is_selected {
                self.skip_active_page_rows(run_len);
                done += run_len;
                continue;
            }
            let (written, stop) = self.read_selected_all(bytes, codecs, plan, batch, run_len)?;
            done += written;
            if let Some(stop) = stop {
                return Ok((done, Some(stop)));
            }
        }
        Ok((done, None))
    }

    /// Processes `page_selection` of `self.page` in L1-resident staging blocks, compacting
    /// selected rows into `batch` and falling back to [`Self::read_selected_skip_runs`]
    /// whenever `batch` cannot hold the block's selected rows.
    fn read_selected_decode_compact(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        plan: ChunkPlan,
        page_selection: RowSelection<'_>,
        batch: &mut BatchTarget<'_, '_>,
    ) -> Result<(u32, Option<Stopped>), ReadError> {
        if let Some(stop) =
            self.ensure_dictionary_ready(bytes, codecs, plan, DictionaryUse::Read)?
        {
            return Ok((0, Some(stop)));
        }
        let max_block_rows = match plan.values_layout() {
            ValuesLayout::Fixed { value_size } => {
                COMPACT_BLOCK_ROWS.min((COMPACT_VARIABLE_BYTES_MAX as u32 / value_size).max(1))
            }
            ValuesLayout::Bitmap | ValuesLayout::Variable => COMPACT_BLOCK_ROWS,
        };
        let page_rows = page_selection.row_count();
        let mut done = 0_u32;
        while done < page_rows {
            let block_rows = (page_rows - done).min(max_block_rows);
            let block_selected = page_selection.stats(done, block_rows).selected_count;
            if block_selected == 0 {
                self.skip_active_page_rows(block_rows);
                done += block_rows;
                continue;
            }
            if block_selected == block_rows {
                let (written, stop) =
                    self.read_selected_all(bytes, codecs, plan, batch, block_rows)?;
                done += written;
                if stop.is_some() {
                    return Ok((done, stop));
                }
                continue;
            }
            let variable_full = matches!(plan.values_layout(), ValuesLayout::Variable)
                && batch.variable_values_room() == 0;
            if block_selected > batch.slots_left() || variable_full {
                break;
            }
            let Some(page) = &mut self.page else {
                return Ok((done, None));
            };
            let budget = BlockBudget {
                rows: block_rows,
                variable_values_room: batch.variable_values_room().min(COMPACT_VARIABLE_BYTES_MAX),
            };
            let step = match self.storage.stage_compact_block(
                page,
                bytes,
                plan,
                codecs,
                batch.ancestors(),
                budget,
            )? {
                Ok(step) => step,
                Err(stop) => return Ok((done, Some(stop))),
            };
            if step.slots == 0 {
                break;
            }
            if let Some(block_sel) = page_selection.slice(done, step.slots) {
                batch.compact_block(&self.storage.compact_scratch, block_sel);
            } else {
                debug_assert!(false, "step.slots within page_selection bounds");
            }
            done += step.slots;
            if page.entries_left() == 0 {
                self.clear_page();
            }
            if step.output_full_needed.is_some()
                && batch.variable_values_room() < COMPACT_VARIABLE_BYTES_MAX
            {
                break;
            }
        }
        if done < page_rows
            && let Some(tail) = page_selection.slice(done, page_rows - done)
        {
            let (tail_done, stop) =
                self.read_selected_skip_runs(bytes, codecs, plan, tail, batch)?;
            return Ok((done + tail_done, stop));
        }
        Ok((done, None))
    }
}
