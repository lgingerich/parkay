//! [`OffsetIndex`]-indexed page skipping and per-page row-count validation for
//! [`ColumnReader`].

use super::{ColumnReader, RemainingEntries};
use crate::column::chunk::ChunkPlan;
use crate::column::output::{ChunkBytes, Stopped};
use crate::errors::ReadError;
use crate::pruning::{OffsetIndex, PageLocation};

/// Outcome of advancing from `self.page == None` when a selection mask is active.
pub(super) enum PageAdvance {
    /// A non-empty data page is now loaded in `self.page`.
    Loaded,
    /// Skipped `rows` all-zero rows via [`OffsetIndex`] without touching page bytes.
    Skipped(u32),
    /// Must stop (`ChunkEnd` or `MissingBytes`).
    Stop(Stopped),
}

/// Running row-count check for an active V1 repeated page opened through an
/// [`OffsetIndex`], persisted on [`ColumnReader`] across `OutputFull`, `MissingBytes`,
/// and sliced-selection resumes until the page finishes or is dropped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct V1RowCountCheck {
    page: u32,
    expected_rows: u64,
    seen_rows: u64,
}

/// Validated cursor over an [`OffsetIndex`] for one column chunk.
pub(super) struct IndexedPages<'a> {
    index: &'a OffsetIndex,
    row_group_row_count: u64,
    chunk_start: u64,
    chunk_end: u64,
    next_page: u32,
}

impl<'a> IndexedPages<'a> {
    /// Validates `index` bounds against `chunk_start..chunk_end` and
    /// `row_group_row_count`, and positions the cursor at the first page at or after
    /// `position`.
    fn new(
        index: &'a OffsetIndex,
        row_group_row_count: u64,
        chunk_start: u64,
        chunk_end: u64,
        position: u64,
    ) -> Result<Self, ReadError> {
        let locations = index.locations();
        if locations.is_empty() {
            if row_group_row_count > 0 {
                return Err(ReadError::OffsetIndexMismatch {
                    page: 0,
                    expected_rows: row_group_row_count,
                    found_rows: 0,
                });
            }
            return Ok(Self {
                index,
                row_group_row_count,
                chunk_start,
                chunk_end,
                next_page: 0,
            });
        }
        // `OffsetIndex::decode` enforces non-overlapping monotonic offsets and strictly
        // increasing `first_row_index`, so checking the first and last entries bounds
        // every page location in O(1).
        let first = locations[0];
        if first.offset() < chunk_start {
            return Err(ReadError::OffsetIndexOutOfChunk {
                page: 0,
                offset: first.offset(),
                size: first.compressed_size(),
            });
        }
        if first.first_row_index() != 0 {
            return Err(ReadError::OffsetIndexMismatch {
                page: 0,
                expected_rows: row_group_row_count,
                found_rows: row_group_row_count.saturating_sub(first.first_row_index()),
            });
        }
        let last_idx = (locations.len() - 1) as u32;
        let last = locations[last_idx as usize];
        let last_in_chunk = last
            .offset()
            .checked_add(u64::from(last.compressed_size()))
            .is_some_and(|end| end <= chunk_end);
        if !last_in_chunk {
            return Err(ReadError::OffsetIndexOutOfChunk {
                page: last_idx,
                offset: last.offset(),
                size: last.compressed_size(),
            });
        }
        if last.first_row_index() >= row_group_row_count {
            return Err(ReadError::OffsetIndexMismatch {
                page: last_idx,
                expected_rows: row_group_row_count,
                found_rows: last.first_row_index(),
            });
        }
        let next_page = locations.partition_point(|loc| loc.offset() < position) as u32;
        Ok(Self {
            index,
            row_group_row_count,
            chunk_start,
            chunk_end,
            next_page,
        })
    }

    /// If `position == chunk_start` and a dictionary page precedes `locations[0]`,
    /// returns `Some((total_rows, chunk_end))` so an all-zero selection covering the
    /// whole chunk can skip even the dictionary page header.
    fn whole_chunk_before_first_page(&self, position: u64) -> Option<(u32, u64)> {
        let first = self.index.locations().first()?;
        if position != self.chunk_start || self.chunk_start >= first.offset() {
            return None;
        }
        let total_rows = u32::try_from(self.row_group_row_count).ok()?;
        Some((total_rows, self.chunk_end))
    }

    /// If `position` matches a data page in `self.index`, returns
    /// `Ok(Some((page_idx, page_rows, next_offset)))`.
    fn page_at_position(&mut self, position: u64) -> Result<Option<(u32, u32, u64)>, ReadError> {
        let locations = self.index.locations();
        while let Some(&loc) = locations.get(self.next_page as usize) {
            if loc.offset() < position {
                self.next_page += 1;
                continue;
            }
            if loc.offset() > position {
                return Ok(None);
            }
            let page_idx = self.next_page;
            let Some(range) = self
                .index
                .page_row_range(page_idx, self.row_group_row_count)
            else {
                return Err(ReadError::OffsetIndexMismatch {
                    page: page_idx,
                    expected_rows: self.row_group_row_count,
                    found_rows: loc.first_row_index(),
                });
            };
            let page_rows_u64 = range.end - range.start;
            let Ok(page_rows) = u32::try_from(page_rows_u64) else {
                return Err(ReadError::OffsetIndexMismatch {
                    page: page_idx,
                    expected_rows: page_rows_u64,
                    found_rows: u64::from(u32::MAX),
                });
            };
            let next_offset = locations
                .get((page_idx + 1) as usize)
                .map_or(self.chunk_end, PageLocation::offset);
            return Ok(Some((page_idx, page_rows, next_offset)));
        }
        Ok(None)
    }
}

impl ColumnReader {
    /// Validates `offset_index` and `row_group_row_count` against the begun chunk and
    /// returns an [`IndexedPages`] cursor positioned at `self.position`.
    pub(super) fn indexed_pages<'a>(
        &self,
        index: &'a OffsetIndex,
        row_group_row_count: u64,
        plan: ChunkPlan,
    ) -> Result<IndexedPages<'a>, ReadError> {
        if (!plan.repeated() && row_group_row_count != self.chunk_value_count)
            || (plan.repeated() && row_group_row_count > self.chunk_value_count)
        {
            return Err(ReadError::OffsetIndexMismatch {
                page: 0,
                expected_rows: row_group_row_count,
                found_rows: self.chunk_value_count,
            });
        }
        IndexedPages::new(
            index,
            row_group_row_count,
            self.chunk_start,
            self.chunk_end,
            self.position,
        )
    }

    /// Advances from `self.page == None` to the next data page, using `offset_index`
    /// (when present) to jump directly over whole all-zero pages without reading their
    /// headers or bodies, and validating every opened page's row count against the index.
    pub(super) fn advance_to_page_or_skip(
        &mut self,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
        offset_index: Option<&mut IndexedPages<'_>>,
        rows_left: u32,
        is_range_all_zero: impl Fn(u32) -> bool,
    ) -> Result<PageAdvance, ReadError> {
        let Some(indexed) = offset_index else {
            return match self.next_page(bytes, plan)? {
                Some(stop) => Ok(PageAdvance::Stop(stop)),
                None => Ok(PageAdvance::Loaded),
            };
        };
        // Bounded: every pass either loads a data page, skips a page, parses a non-data
        // page header (dictionary/index/empty), or stops.
        while self.page.is_none() {
            if self.remaining_entries.is_empty() {
                return Ok(PageAdvance::Stop(Stopped::ChunkEnd));
            }
            if let Some((total_rows, chunk_end)) =
                indexed.whole_chunk_before_first_page(self.position)
                && total_rows <= rows_left
                && is_range_all_zero(total_rows)
            {
                self.jump_whole_chunk(plan, total_rows, chunk_end, indexed)?;
                return Ok(PageAdvance::Skipped(total_rows));
            }
            if let Some((page_idx, page_rows, next_offset)) =
                indexed.page_at_position(self.position)?
            {
                if page_rows <= rows_left && is_range_all_zero(page_rows) {
                    self.jump_indexed_page(plan, page_idx, page_rows, next_offset, indexed)?;
                    return Ok(PageAdvance::Skipped(page_rows));
                }
                if let Some(stop) =
                    self.open_indexed_page(bytes, plan, page_idx, page_rows, indexed)?
                {
                    return Ok(PageAdvance::Stop(stop));
                }
                return Ok(PageAdvance::Loaded);
            }
            if let Some(stop) = self.page_begin(bytes, plan)? {
                return Ok(PageAdvance::Stop(stop));
            }
        }
        Ok(PageAdvance::Loaded)
    }

    /// Jumps past the entire chunk (including any leading dictionary page) when an
    /// all-zero selection covers every row of the chunk.
    fn jump_whole_chunk(
        &mut self,
        plan: ChunkPlan,
        total_rows: u32,
        chunk_end: u64,
        indexed: &mut IndexedPages<'_>,
    ) -> Result<(), ReadError> {
        let rows = u64::from(total_rows);
        let left = self.remaining_entries.count();
        if rows > left {
            return Err(ReadError::OffsetIndexMismatch {
                page: 0,
                expected_rows: rows,
                found_rows: left,
            });
        }
        self.position = chunk_end;
        self.seen_data_page = true;
        if plan.repeated() {
            self.remaining_entries = RemainingEntries::AtMost(0);
        } else {
            self.remaining_entries.consume(rows);
        }
        indexed.next_page = indexed.index.page_count();
        Ok(())
    }

    /// Jumps `self.position` over one whole all-zero data page listed in `indexed`
    /// without reading its header or body.
    fn jump_indexed_page(
        &mut self,
        plan: ChunkPlan,
        page_idx: u32,
        page_rows: u32,
        next_offset: u64,
        indexed: &mut IndexedPages<'_>,
    ) -> Result<(), ReadError> {
        let rows = u64::from(page_rows);
        let left = self.remaining_entries.count();
        if rows > left {
            return Err(ReadError::OffsetIndexMismatch {
                page: page_idx,
                expected_rows: rows,
                found_rows: left,
            });
        }
        self.position = next_offset;
        self.seen_data_page = true;
        if plan.repeated() {
            self.remaining_entries = RemainingEntries::AtMost(left - rows);
        } else {
            self.remaining_entries.consume(rows);
        }
        indexed.next_page = page_idx + 1;
        Ok(())
    }

    /// Opens the data page at `self.position` (listed as `page_idx` in `indexed`) and
    /// validates that its header row count matches `page_rows`.
    fn open_indexed_page(
        &mut self,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
        page_idx: u32,
        page_rows: u32,
        indexed: &mut IndexedPages<'_>,
    ) -> Result<Option<Stopped>, ReadError> {
        if let Some(stop) = self.page_begin(bytes, plan)? {
            return Ok(Some(stop));
        }
        let expected_rows = u64::from(page_rows);
        let Some(page) = self.page.as_ref() else {
            return Err(ReadError::OffsetIndexMismatch {
                page: page_idx,
                expected_rows,
                found_rows: 0,
            });
        };
        if !plan.repeated() {
            let found_rows = u64::from(page.entry_count());
            if found_rows != expected_rows {
                self.clear_page();
                return Err(ReadError::OffsetIndexMismatch {
                    page: page_idx,
                    expected_rows,
                    found_rows,
                });
            }
        } else if let Some(v2_rows) = page.v2_whole_row_count() {
            let found_rows = u64::from(v2_rows);
            if found_rows != expected_rows {
                self.clear_page();
                return Err(ReadError::OffsetIndexMismatch {
                    page: page_idx,
                    expected_rows,
                    found_rows,
                });
            }
        } else {
            // V1 repeated page headers carry `num_values` (entries), not `num_rows`.
            // Every row has at least one entry; exact row count is verified across any
            // mid-page pauses until the page finishes via `self.v1_row_check`.
            let entry_count = u64::from(page.entry_count());
            if entry_count < expected_rows {
                self.clear_page();
                return Err(ReadError::OffsetIndexMismatch {
                    page: page_idx,
                    expected_rows,
                    found_rows: entry_count,
                });
            }
            self.v1_row_check = Some(V1RowCountCheck {
                page: page_idx,
                expected_rows,
                seen_rows: 0,
            });
        }
        indexed.next_page = page_idx + 1;
        Ok(None)
    }

    /// Records `row_starts` decoded or skipped in an active V1 repeated page opened
    /// through an [`OffsetIndex`] and verifies the total when the page finishes.
    pub(super) fn record_v1_repeated_rows(
        &mut self,
        row_starts: u32,
        page_finished: bool,
    ) -> Result<(), ReadError> {
        let Some(check) = &mut self.v1_row_check else {
            return Ok(());
        };
        let seen = check.seen_rows.saturating_add(u64::from(row_starts));
        let page = check.page;
        let expected_rows = check.expected_rows;
        if seen > expected_rows {
            self.v1_row_check = None;
            return Err(ReadError::OffsetIndexMismatch {
                page,
                expected_rows,
                found_rows: seen,
            });
        }
        if page_finished {
            self.v1_row_check = None;
            if seen != expected_rows {
                return Err(ReadError::OffsetIndexMismatch {
                    page,
                    expected_rows,
                    found_rows: seen,
                });
            }
        } else {
            check.seen_rows = seen;
        }
        Ok(())
    }
}
