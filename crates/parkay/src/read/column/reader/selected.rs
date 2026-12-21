//! Selection-aware column decoding (`read_selected` and `read_selected_indexed`).

use super::indexed::{IndexedPages, PageAdvance};
use super::{
    ActiveChunk, BlockBudget, COMPACT_VARIABLE_BYTES_MAX, ColumnReader, DecodeContext,
    DictionaryUse, read_step, staged_block_rows,
};
use crate::errors::ReadError;
use crate::index::OffsetIndex;
use crate::page::Codecs;
use crate::read::column::batch::BatchTarget;
use crate::read::column::chunk::{ChunkPlan, ValuesLayout};
use crate::read::column::output::{
    ChunkBytes, ColumnOutput, OutputBuffer, SelectionProgress, Stopped,
};
#[cfg(feature = "frse")]
use crate::read::column::page::PageEncoding;
use crate::read::column::selection::{PageStrategy, RowSelection, choose_page_strategy};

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
    /// Returns [`ReadError::OffsetIndexOutOfChunk`] if any [`PageLocation`](crate::index::PageLocation)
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
        self.read_selected_inner(
            bytes,
            codecs,
            selection,
            output,
            Some((offset_index, row_group_row_count)),
        )
    }

    /// Canonical implementation shared by [`read_selected`](Self::read_selected) and
    /// [`read_selected_indexed`](Self::read_selected_indexed).
    fn read_selected_inner(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        selection: RowSelection<'_>,
        output: &mut ColumnOutput<'_, '_>,
        offset_index: Option<(&OffsetIndex, u64)>,
    ) -> Result<SelectionProgress, ReadError> {
        let Some(active) = &mut self.active else {
            return Ok(SelectionProgress::stopped_at(if selection.is_empty() {
                None
            } else {
                Some(Stopped::ChunkEnd)
            }));
        };
        let indexed = offset_index
            .map(|(index, row_group_row_count)| active.indexed_pages(index, row_group_row_count))
            .transpose()?;
        let plan = active.read_plan()?;
        let selected_count = selection.selected_count();
        let mut ctx = DecodeContext {
            bytes,
            codecs,
            storage: &mut self.storage,
        };
        if plan.repeated() {
            let batch = BatchTarget::reserve(output, plan, selected_count)?;
            return active.read_selected_repeated(&mut ctx, plan, selection, batch, indexed);
        }
        let mut batch = BatchTarget::reserve_selected(output, plan, selected_count)?;
        let (consumed, stopped) =
            active.read_selected_pages(&mut ctx, plan, selection, &mut batch, indexed)?;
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
}

impl ActiveChunk {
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
        ctx: &mut DecodeContext<'_>,
        plan: ChunkPlan,
        selection: RowSelection<'_>,
        mut batch: BatchTarget<'_, '_>,
        mut offset_index: Option<IndexedPages<'_>>,
    ) -> Result<SelectionProgress, ReadError> {
        let total = selection.row_count();
        let mut consumed = 0_u32;
        let mut stopped = Stopped::Done;
        while consumed < total {
            let (is_selected, run_len) = selection.next_run(consumed, total - consumed);
            if is_selected {
                let before_rows = batch.rows_written();
                let stop = self.read_repeated_pages(
                    ctx,
                    plan,
                    &mut batch,
                    run_len,
                    offset_index.as_mut(),
                )?;
                consumed += batch.rows_written() - before_rows;
                if stop != Stopped::Done {
                    stopped = stop;
                    break;
                }
            } else {
                let progress =
                    self.skip_repeated_pages(ctx, plan, run_len, offset_index.as_mut())?;
                consumed += progress.row_count();
                if progress.stopped() != Stopped::Done {
                    stopped = progress.stopped();
                    break;
                }
            }
        }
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

    /// Per-page selection dispatch loop for non-repeated columns. Returns
    /// `(rows_consumed, stopped)`.
    fn read_selected_pages(
        &mut self,
        ctx: &mut DecodeContext<'_>,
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
                    ctx.bytes,
                    plan,
                    &mut ctx.storage.page,
                    offset_index.as_mut(),
                    selection_left,
                    |n| !selection.any_selected_in(consumed, n),
                )? {
                    PageAdvance::Loaded => {}
                    PageAdvance::Skipped(rows) => {
                        consumed += rows;
                        continue;
                    }
                    PageAdvance::Stop(stop) => return Ok((consumed, stop)),
                }
            }
            let page_entries_left = self.page.as_ref().map_or(0, |c| c.page.entries_left());
            let page_rows = page_entries_left.min(selection_left);
            let Some(page_sel) = selection.slice(consumed, page_rows) else {
                debug_assert!(false, "page_rows within selection bounds");
                return Ok((consumed, Stopped::Done));
            };
            let stats = page_sel.stats(0, page_rows);
            #[cfg(feature = "frse")]
            if stats.selected_count > 0
                && stats.selected_count < page_rows
                && batch.ancestors().is_empty()
                && batch.slots_left() >= stats.selected_count
                && (!matches!(plan.values_layout(), ValuesLayout::View)
                    || batch.has_view_page_sink())
                && self
                    .page
                    .as_ref()
                    .is_some_and(|c| matches!(c.page.encoding(), PageEncoding::Frse { .. }))
            {
                let (done, stop) =
                    self.read_selected_frse(ctx, plan, page_sel, batch, stats.selected_count)?;
                consumed += done;
                if let Some(stop) = stop {
                    return Ok((consumed, stop));
                }
                continue;
            }
            let supports_compact = match plan.values_layout() {
                ValuesLayout::Fixed { .. } | ValuesLayout::Bitmap => true,
                ValuesLayout::Variable | ValuesLayout::LargeVariable | ValuesLayout::View => {
                    batch.variable_values_room() > 0
                }
            };
            let dense_enough = u64::from(stats.selected_count) * 2 >= u64::from(page_rows);
            let (done, stop) = match choose_page_strategy(stats, page_rows, supports_compact) {
                PageStrategy::SkipAll => {
                    self.skip_active_page_rows(page_rows);
                    (page_rows, None)
                }
                PageStrategy::ReadAll => {
                    self.read_selected_all(ctx, plan, batch, page_rows, true)?
                }
                PageStrategy::SkipRuns => {
                    self.read_selected_skip_runs(ctx, plan, page_sel, batch, dense_enough)?
                }
                PageStrategy::DecodeThenCompact => {
                    self.read_selected_decode_compact(ctx, plan, page_sel, batch)?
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
        ctx: &mut DecodeContext<'_>,
        plan: ChunkPlan,
        batch: &mut BatchTarget<'_, '_>,
        count: u32,
        allow_borrowed_view: bool,
    ) -> Result<(u32, Option<Stopped>), ReadError> {
        let mut done = 0_u32;
        while done < count {
            let remaining = count - done;
            if batch.slots_left() == 0 {
                let stop = batch.output_full_for(batch.limiting_buffer(), remaining);
                return Ok((done, Some(stop)));
            }
            if let Some(stop) = self.ensure_dictionary_ready(ctx, plan, DictionaryUse::Read)? {
                return Ok((done, Some(stop)));
            }
            let Some(current) = &mut self.page else {
                return Ok((done, None));
            };
            let page = &mut current.page;
            let slot_count = remaining
                .min(batch.slots_left())
                .min(batch.variable_step_slot_cap());
            let before = batch.slots_written();
            let mut buffers = ctx.storage.page.buffers(ctx.codecs);
            let step_stop = read_step(
                page,
                ctx.bytes,
                plan,
                &mut buffers,
                batch,
                slot_count,
                allow_borrowed_view,
            )?;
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
    /// direct decode steps on `true` runs, hoisting dictionary and page-body resolution
    /// once per page. Returns `(rows_consumed, stop)`.
    fn read_selected_skip_runs(
        &mut self,
        ctx: &mut DecodeContext<'_>,
        plan: ChunkPlan,
        page_selection: RowSelection<'_>,
        batch: &mut BatchTarget<'_, '_>,
        allow_borrowed_view: bool,
    ) -> Result<(u32, Option<Stopped>), ReadError> {
        let page_rows = page_selection.row_count();
        if page_rows == 0 {
            return Ok((0, None));
        }
        let mut done = 0_u32;
        let (first_selected, mut run_len) = page_selection.next_run(0, page_rows);
        if !first_selected {
            self.skip_active_page_rows(run_len);
            done += run_len;
            if done == page_rows {
                return Ok((done, None));
            }
            let (next_selected, next_len) = page_selection.next_run(done, page_rows - done);
            debug_assert!(next_selected);
            run_len = next_len;
        }
        if batch.slots_left() == 0 {
            let stop = batch.output_full_for(batch.limiting_buffer(), run_len);
            return Ok((done, Some(stop)));
        }
        if let Some(stop) = self.ensure_dictionary_ready(ctx, plan, DictionaryUse::Read)? {
            return Ok((done, Some(stop)));
        }
        let Some(current) = &mut self.page else {
            return Ok((done, None));
        };
        let page = &mut current.page;
        let mut buffers = ctx.storage.page.buffers(ctx.codecs);
        let mut run = match page.prepare_run(ctx.bytes, plan, &mut buffers)? {
            Ok(run) => run,
            Err(stop) => return Ok((done, Some(stop))),
        };
        let is_variable = matches!(
            plan.values_layout(),
            ValuesLayout::Variable | ValuesLayout::LargeVariable | ValuesLayout::View
        );
        let mut stop = None;
        // Bounded: every pass decodes a non-empty selected run (or stops on `OutputFull`)
        // and advances past any following unselected run.
        loop {
            let mut run_done = 0_u32;
            while run_done < run_len {
                let remaining = run_len - run_done;
                let slots_left = batch.slots_left();
                if slots_left == 0 {
                    stop = Some(batch.output_full_for(batch.limiting_buffer(), remaining));
                    break;
                }
                let mut slot_count = remaining.min(slots_left);
                if is_variable {
                    slot_count = slot_count.min(batch.variable_step_slot_cap());
                }
                let decoded = run.read_step(plan, batch.step(slot_count, allow_borrowed_view))?;
                batch.advance(&decoded);
                run_done += decoded.slots;
                done += decoded.slots;
                if let Some(full) = decoded.output_full {
                    stop = Some(Stopped::OutputFull {
                        buffer: OutputBuffer::Values,
                        needed: full.needed,
                    });
                    break;
                }
            }
            if stop.is_some() || done == page_rows {
                break;
            }
            let (is_selected, next_len) = page_selection.next_run(done, page_rows - done);
            if is_selected {
                run_len = next_len;
            } else {
                run.skip(next_len);
                done += next_len;
                if done == page_rows {
                    break;
                }
                let (sel, sel_len) = page_selection.next_run(done, page_rows - done);
                debug_assert!(sel);
                run_len = sel_len;
            }
        }
        let _ = run;
        if page.entries_left() == 0 {
            self.clear_page();
        }
        Ok((done, stop))
    }

    /// Processes `page_selection` of `self.page` in L1-resident staging blocks, compacting
    /// selected rows into `batch` and falling back to [`Self::read_selected_skip_runs`]
    /// whenever `batch` cannot hold the block's selected rows.
    fn read_selected_decode_compact(
        &mut self,
        ctx: &mut DecodeContext<'_>,
        plan: ChunkPlan,
        page_selection: RowSelection<'_>,
        batch: &mut BatchTarget<'_, '_>,
    ) -> Result<(u32, Option<Stopped>), ReadError> {
        if let Some(stop) = self.ensure_dictionary_ready(ctx, plan, DictionaryUse::Read)? {
            return Ok((0, Some(stop)));
        }
        let max_block_rows = staged_block_rows(plan.values_layout());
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
                    self.read_selected_all(ctx, plan, batch, block_rows, false)?;
                done += written;
                if stop.is_some() {
                    return Ok((done, stop));
                }
                continue;
            }
            let variable_full = matches!(
                plan.values_layout(),
                ValuesLayout::Variable | ValuesLayout::LargeVariable | ValuesLayout::View
            ) && batch.variable_values_room() == 0;
            if block_selected > batch.slots_left() || variable_full {
                break;
            }
            let Some(current) = &mut self.page else {
                return Ok((done, None));
            };
            let page = &mut current.page;
            let budget = BlockBudget {
                rows: block_rows,
                variable_values_room: batch.variable_values_room().min(COMPACT_VARIABLE_BYTES_MAX),
            };
            let step = match ctx.storage.stage_compact_block(
                page,
                ctx.bytes,
                plan,
                ctx.codecs,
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
                batch.compact_block(&ctx.storage.compact_scratch, block_sel);
            } else {
                debug_assert!(false, "step.slots within page_selection bounds");
            }
            done += step.slots;
            if page.entries_left() == 0 {
                self.clear_page();
            }
            if step.output_full.is_some()
                && batch.variable_values_room() < COMPACT_VARIABLE_BYTES_MAX
            {
                break;
            }
        }
        if done < page_rows
            && let Some(tail) = page_selection.slice(done, page_rows - done)
        {
            let (tail_done, stop) = self.read_selected_skip_runs(ctx, plan, tail, batch, false)?;
            return Ok((done + tail_done, stop));
        }
        Ok((done, None))
    }

    /// Gather-decodes only the selected rows of an `FRSE` page in one hoisted pass via
    /// `frse`'s native masked decoder, skipping unselected rows without decompressing them
    /// and avoiding both `DecodeThenCompact` full-page decompression and per-run restarts.
    #[cfg(feature = "frse")]
    fn read_selected_frse(
        &mut self,
        ctx: &mut DecodeContext<'_>,
        plan: ChunkPlan,
        page_selection: RowSelection<'_>,
        batch: &mut BatchTarget<'_, '_>,
        selected_count: u32,
    ) -> Result<(u32, Option<Stopped>), ReadError> {
        let Some(current) = &mut self.page else {
            return Ok((0, None));
        };
        let page = &mut current.page;
        let mut buffers = ctx.storage.page.buffers(ctx.codecs);
        let mut run = match page.prepare_run(ctx.bytes, plan, &mut buffers)? {
            Ok(run) => run,
            Err(stop) => return Ok((0, Some(stop))),
        };
        let step = run.read_selected_frse(
            plan,
            page_selection,
            selected_count,
            batch.step(selected_count, true),
        )?;
        let _ = run;
        if let Some(full) = step.output_full {
            return Ok((
                0,
                Some(Stopped::OutputFull {
                    buffer: OutputBuffer::Values,
                    needed: full.needed,
                }),
            ));
        }
        batch.advance(&step);
        if page.entries_left() == 0 {
            self.clear_page();
        }
        Ok((page_selection.row_count(), None))
    }
}
