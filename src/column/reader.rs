//! [`ColumnReader`]: decoding one column chunk into the caller's buffers.

use super::batch::{BatchTarget, LeafSlotLimit};
use super::chunk::{Chunk, ChunkPlan, ValuesLayout};
use super::layout::dictionary::{DictionaryBuffer, IndexBuf};
use super::layout::{CodeWidth, CodesDecode, Step, ValuesTarget};
use super::levels::LevelsTarget;
use super::options::ReadOptions;
use super::output::{
    AncestorKind, AncestorOutput, AncestorState, ChunkBytes, ColumnOutput, FilterProgress,
    OutputBuffer, Progress, SelectionProgress, Stopped,
};
use super::page::{
    ActivePage, DeltaByteArrayState, DictionaryState, PageEncoding, ParsedHeader,
    PendingDictionary, ReaderBuffers, StepTarget, StoredBody, ValuesBuffers, parse_page_header,
};
use super::predicate::{DictMatchSummary, FilterKind, PreparedPredicate};
use super::repeated::WalkStop;
use super::selection::{PageStrategy, RowSelection, RowSelectionMut, choose_page_strategy};
use crate::errors::{PageReadError, ReadError, Unsupported};
use crate::limits::Limits;
use crate::page::{Codecs, page_frame};
use crate::pruning::Predicate;

/// The fewest bytes asked for when a page header is not in the bytes passed. Each
/// further request for the same header doubles what was passed.
const HEADER_FETCH_SIZE_MIN: u64 = 256;

/// Rows staged per block in [`PageStrategy::DecodeThenCompact`]. Kept small so staged
/// values, offsets, and validity bitmaps stay hot in L1 cache.
const COMPACT_BLOCK_ROWS: u32 = 256;

/// Bytes in one staging validity bitmap for [`COMPACT_BLOCK_ROWS`] rows.
const COMPACT_BITMAP_BYTES: usize = (COMPACT_BLOCK_ROWS as usize).div_ceil(8);

/// Maximum staging value buffer size in bytes for `DecodeThenCompact` blocks.
const COMPACT_VARIABLE_BYTES_MAX: usize = 64 * 1024;

/// Whether a top-level row of a repeated column is open across pages or calls.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum RowState {
    /// No row is open: the next entry in the chunk starts a new row (`rep == 0`).
    #[default]
    Closed,
    /// A row was started by an earlier `read` (or earlier V1 page) and is not yet
    /// closed. Its partial slots are already in `ColumnOutput` and not yet counted in
    /// `row_count`.
    OpenRead,
    /// A row was started by an earlier `skip` that ended at a V1 page boundary; its
    /// continuation entries (`rep > 0`) must be skipped before any new row begins.
    OpenSkip,
}

impl RowState {
    /// Transitions an open row started by `read` into `OpenSkip` so a non-zero `skip`
    /// discards its remaining continuation entries (`rep > 0`) before counting skipped
    /// rows. Leaves `Closed` and `OpenSkip` unchanged.
    const fn abandon_open_read(&mut self) {
        if matches!(*self, Self::OpenRead) {
            *self = Self::OpenSkip;
        }
    }
}

/// Whether a page loop is about to decode values from `self.page` or only walk its
/// repetition levels for a repeated skip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DictionaryUse {
    /// Reading values: any dictionary-encoded data page needs the dictionary ready.
    Read,
    /// Skipping a repeated page: V2 partial skips walk uncompressed repetition levels
    /// without touching `scratch`, so only V1 dictionary-encoded pages need the
    /// dictionary ready beforehand.
    Skip,
}

/// Reads one column, chunk after chunk, into buffers the caller owns.
///
/// Keep one per column and reuse it across column chunks and files: call
/// [`begin`](Self::begin) for each chunk, then [`read`](Self::read) or
/// [`skip`](Self::skip) until the chunk ends. When
/// [`ReadOptions::with_dictionary_codes`] is active for an all-dictionary chunk
/// ([`is_dictionary_codes`](Self::is_dictionary_codes) returns `true`), call
/// [`read_dictionary`](Self::read_dictionary) once first, then [`read`](Self::read) to
/// receive narrow unsigned integer codes (`u8`, `u16`, or `u32`). To also build validity
/// bitmaps for optional ancestor structs in the same pass over definition levels, attach
/// them with [`ColumnOutput::with_ancestors`].
///
/// A reader holds positions and counts, and no reference to the chunk's bytes, so the
/// same bytes are passed to every call. It performs no I/O, starts no threads, and shares
/// nothing: each call runs to its end on the thread that made it. It allocates only to
/// grow its scratch or dictionary storage for a page larger than any it has seen before,
/// or the buffer of a `DELTA_BYTE_ARRAY` page's previous value for a value longer than
/// any before.
#[derive(Debug, Default)]
pub struct ColumnReader {
    /// Byte offset in the file of the next page header.
    position: u64,
    /// Byte offset in the file of the byte after the chunk's last.
    chunk_end: u64,
    /// Entries of the chunk in pages not yet started.
    entry_count_left: u64,
    /// What [`begin`](Self::begin) recorded of the current chunk, or `None` before it is
    /// called.
    chunk: Option<ChunkPlan>,
    /// Whether dictionary-codes mode is active for the current chunk.
    dictionary_codes: bool,
    /// Whether at least one data page header has been consumed in this chunk.
    seen_data_page: bool,
    /// Whether a top-level row is open across pages or calls (repeated columns only).
    row_state: RowState,
    /// Caller options for checksum verification and UTF-8 validation.
    options: ReadOptions,
    /// The limit a page's decompressed size is checked against.
    limits: Limits,
    /// Lifecycle state of the chunk's dictionary page, if any.
    dict_state: DictionaryState,
    /// Current non-empty data page being read or skipped, if any.
    page: Option<ActivePage>,
    /// What outlives a page: the scratch, the dictionary, and a `DELTA_BYTE_ARRAY`
    /// page's state, lent to the page being read on each call.
    storage: ReaderStorage,
}

/// Reusable staging buffers for [`PageStrategy::DecodeThenCompact`], kept in
/// [`ReaderStorage`] so steady-state selection reads perform zero allocations.
#[derive(Debug, Default)]
struct CompactScratch {
    /// Staged fixed-width, bitmap, or variable-width value bytes for one block.
    values: Vec<u8>,
    /// Staged 32-bit offsets (`(COMPACT_BLOCK_ROWS + 1) * 4` bytes) for variable-width
    /// blocks.
    offsets: Vec<u8>,
    /// Staged leaf validity bitmap (`COMPACT_BITMAP_BYTES` bytes).
    validity: [u8; COMPACT_BITMAP_BYTES],
    /// Staged ancestor validity bitmaps (`ancestors.len() * COMPACT_BITMAP_BYTES` bytes).
    ancestor_bitmaps: Vec<u8>,
}

/// The reader's reusable storage that outlives a page, kept apart from its positions so a
/// call can lend all of it to the page it reads while holding that page in `page`.
#[derive(Debug, Default)]
struct ReaderStorage {
    /// A decompressed page. Kept at its high-water length so pages after the first do
    /// not reallocate or zero-fill.
    scratch: Vec<u8>,
    /// Reusable storage for the decoded entries of a materialized dictionary.
    dictionary: DictionaryBuffer,
    /// The decoder of a `DELTA_BYTE_ARRAY` page, and reusable storage for the value before
    /// its next, which a page's reads and skips carry from one call to the next.
    delta_byte_array: DeltaByteArrayState,
    /// Reusable 16 KiB staging buffer for nullable mixed fixed-width decoding, lazily
    /// grown once on first use and never cleared or re-zeroed.
    dense_staging: Vec<u8>,
    /// Reusable 2 KiB-aligned index buffer for dictionary decoding, lazily allocated once
    /// on first dictionary decode.
    index_buf: Option<Box<IndexBuf>>,
    /// Reusable block-staging buffers for `DecodeThenCompact` selection reads.
    compact_scratch: CompactScratch,
    /// Reusable per-entry match bitset for dictionary-encoded predicate evaluation.
    dict_match_bits: Vec<u64>,
}

impl ReaderStorage {
    /// Lends the storage, with the caller's `codecs`, to a page for one call.
    fn buffers<'a>(&'a mut self, codecs: &'a mut Codecs) -> ReaderBuffers<'a> {
        ReaderBuffers {
            codecs,
            scratch: &mut self.scratch,
            values: ValuesBuffers {
                dictionary: &self.dictionary,
                delta_byte_array: &mut self.delta_byte_array,
                dense_staging: &mut self.dense_staging,
                index_buf: &mut self.index_buf,
            },
        }
    }

    /// Lends both page buffers and compaction staging buffers simultaneously.
    fn buffers_and_compact<'a>(
        &'a mut self,
        codecs: &'a mut Codecs,
    ) -> (ReaderBuffers<'a>, &'a mut CompactScratch) {
        (
            ReaderBuffers {
                codecs,
                scratch: &mut self.scratch,
                values: ValuesBuffers {
                    dictionary: &self.dictionary,
                    delta_byte_array: &mut self.delta_byte_array,
                    dense_staging: &mut self.dense_staging,
                    index_buf: &mut self.index_buf,
                },
            },
            &mut self.compact_scratch,
        )
    }

    /// Lends page buffers, compaction staging buffers, and the dictionary match bitset
    /// simultaneously for dictionary predicate evaluation.
    fn buffers_and_filter<'a>(
        &'a mut self,
        codecs: &'a mut Codecs,
    ) -> (ReaderBuffers<'a>, &'a mut CompactScratch, &'a [u64]) {
        (
            ReaderBuffers {
                codecs,
                scratch: &mut self.scratch,
                values: ValuesBuffers {
                    dictionary: &self.dictionary,
                    delta_byte_array: &mut self.delta_byte_array,
                    dense_staging: &mut self.dense_staging,
                    index_buf: &mut self.index_buf,
                },
            },
            &mut self.compact_scratch,
            &self.dict_match_bits,
        )
    }
}

impl ColumnReader {
    /// A reader with no chunk begun. Reading from it finds the end of a chunk at once.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Starts reading `chunk`, dropping whatever was left of the chunk before it.
    pub fn begin(&mut self, chunk: &Chunk, limits: &Limits, options: ReadOptions) {
        let range = chunk.byte_range();
        self.position = range.start;
        self.chunk_end = range.end;
        self.entry_count_left = chunk.value_count();
        self.chunk = Some(chunk.plan(options.validate_utf8()));
        self.dictionary_codes = options.dictionary_codes() && chunk.is_dictionary_encoded();
        self.seen_data_page = false;
        self.row_state = RowState::Closed;
        self.options = options;
        self.limits = *limits;
        self.dict_state = DictionaryState::None;
        self.page = None;
    }

    /// Whether the current chunk is being read as compact dictionary codes (`true` when
    /// [`ReadOptions::dictionary_codes`] was enabled and
    /// [`Chunk::is_dictionary_encoded`] is `true`).
    #[must_use]
    pub const fn is_dictionary_codes(&self) -> bool {
        self.dictionary_codes
    }

    /// Width in bytes (`1`, `2`, or `4`) of each unsigned integer code written by
    /// [`read`](Self::read) in dictionary-codes mode once
    /// [`read_dictionary`](Self::read_dictionary) has completed, or `None` otherwise.
    #[must_use]
    pub const fn dictionary_code_size(&self) -> Option<u32> {
        match self.dict_state {
            DictionaryState::Ready { entry_count } if self.dictionary_codes => {
                Some(CodeWidth::for_dict_len(entry_count).bytes())
            }
            _ => None,
        }
    }

    /// Number of entries in the current chunk's dictionary once its header has been read,
    /// or `None` if no dictionary has been seen yet.
    #[must_use]
    pub const fn dictionary_value_count(&self) -> Option<u32> {
        self.dict_state.entry_count()
    }

    /// Decodes the chunk's dictionary page into `output` when dictionary-codes mode is
    /// active ([`is_dictionary_codes`](Self::is_dictionary_codes)).
    ///
    /// The entries are written in the chunk's [`Chunk::values_layout`], as a read writes
    /// rows: fixed-width values in `output.values` (`INT96` and decimals converted, as
    /// rows are), or variable-width `BYTE_ARRAY` values in `output.values` +
    /// `output.offsets`. For a fixed-width layout ([`ValuesLayout::Fixed`](super::ValuesLayout::Fixed),
    /// which a `BYTE_ARRAY` decimal has too), if `output.values` is too small this
    /// returns [`ReadError::OutputTooSmall`] with the exact required byte length without
    /// consuming the dictionary body, so the caller can resize and call again. For a
    /// variable-width layout ([`ValuesLayout::Variable`](super::ValuesLayout::Variable)),
    /// `output.offsets` must hold `(entries + 1) * 4` bytes and `output.values` streams
    /// cleanly via [`Stopped::OutputFull`].
    ///
    /// Once this returns [`Stopped::Done`], [`dictionary_code_size`](Self::dictionary_code_size)
    /// reports the narrowest unsigned integer code width (`1`, `2`, or `4` bytes) and
    /// [`read`](Self::read) emits codes into `output.values`.
    ///
    /// # Errors
    ///
    /// Returns [`ReadError::DictionaryCodesNotActive`] if dictionary-codes mode is not
    /// active, buffer-sizing errors if `output` is too small,
    /// [`ReadError::InvalidAncestor`] if `output` carries ancestor buffers,
    /// [`PageReadError::InvalidUtf8`] for invalid UTF-8 when
    /// [`ReadOptions::validate_utf8`] is enabled, [`PageReadError::DecimalTooWide`] for a
    /// `BYTE_ARRAY` decimal entry too long for its integer, or page/checksum errors if
    /// the dictionary page is missing or malformed.
    pub fn read_dictionary(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        output: &mut ColumnOutput<'_, '_>,
    ) -> Result<Progress, ReadError> {
        let Some(plan) = self.chunk else {
            return Err(ReadError::DictionaryCodesNotActive);
        };
        if !self.dictionary_codes {
            return Err(ReadError::DictionaryCodesNotActive);
        }
        // Bounded: every pass consumes a page header or leaves. A data page ahead of the
        // dictionary is an error in a chunk read as codes, so only index pages are passed.
        let mut dict = loop {
            match self.dict_state {
                DictionaryState::None => {
                    if self.position == self.chunk_end {
                        return Err(ReadError::page(
                            self.position,
                            PageReadError::DictionaryMissing,
                        ));
                    }
                    if let Some(stop) = self.page_begin(bytes, plan)? {
                        return Ok(Progress::stopped_at(stop));
                    }
                }
                DictionaryState::Pending(dict) => break dict,
                DictionaryState::Ready { .. } => {
                    return Ok(Progress::stopped_at(Stopped::ChunkEnd));
                }
            }
        };
        debug_assert!(!self.page.as_ref().is_some_and(ActivePage::uses_scratch));
        // A dictionary page is a required PLAIN page of the column's values, so it is
        // read out as one, converted as any PLAIN page is.
        let dictionary_plan = plan.dictionary_page();
        let entry_count = dict.entries_left();
        // A dictionary has no levels, so `BatchTarget::reserve` turns away every ancestor.
        let mut batch = BatchTarget::reserve(output, dictionary_plan, entry_count)?;
        let mut stopped = Stopped::Done;
        if entry_count > 0 {
            let mut buffers = self.storage.buffers(codecs);
            let step_stop = match dict.read(
                bytes,
                dictionary_plan,
                &mut buffers,
                batch.step(entry_count).values,
            )? {
                Ok(step) => {
                    batch.advance(&step);
                    step.output_full_needed.map(|needed| Stopped::OutputFull {
                        buffer: OutputBuffer::Values,
                        needed,
                    })
                }
                Err(stop) => Some(stop),
            };
            if let Some(stop) = step_stop {
                stopped = stop;
            }
        }
        // The dictionary stays pending until its last entry is read out. Until then no
        // data page is prepared into `scratch`, so a compressed dictionary's decompressed
        // bytes stay in `scratch` between calls.
        self.dict_state = if dict.entries_left() == 0 {
            DictionaryState::Ready {
                entry_count: dict.entry_count(),
            }
        } else {
            DictionaryState::Pending(dict)
        };
        Ok(batch.commit(stopped))
    }

    /// Decodes up to `row_count` rows into `output`, after the rows already in it,
    /// crossing from page to page as needed.
    ///
    /// `bytes` must hold the same bytes of the file on every call for one chunk. The
    /// call stops early, and says why, at the end of the chunk, when `bytes` does not
    /// hold what comes next, or (for variable-width `BYTE_ARRAY` columns) when `output`'s
    /// values buffer does not have room for the next string; the rows it wrote stay
    /// written.
    ///
    /// When [`is_dictionary_codes`](Self::is_dictionary_codes) is `true`,
    /// [`read_dictionary`](Self::read_dictionary) must finish first; `read` then writes
    /// compact unsigned integer codes (`1`, `2`, or `4` bytes per row) into
    /// `output.values` without requiring `output.offsets`.
    ///
    /// When ancestors' buffers are attached via [`ColumnOutput::with_ancestors`], every
    /// ancestor bitmap is filled in the same pass over the levels, appending at
    /// `output.row_count()` and accumulating each ancestor's
    /// [`slot_count`](super::AncestorOutput::slot_count) and
    /// [`null_count`](super::AncestorOutput::null_count). Every ancestor's levels must be
    /// within the chunk's, and every bitmap must hold `output.row_count() + row_count`
    /// bits.
    ///
    /// # Errors
    ///
    /// Returns an error if [`read_dictionary`](Self::read_dictionary) has not finished in
    /// dictionary-codes mode, if `output` lacks required offsets or validity buffers or
    /// cannot hold the rows asked for, in its buffers or past a `u32` of rows
    /// ([`ReadError::RowsBeyondLimit`]), or if a variable-width column is read into an
    /// output already holding more value bytes than an offset reaches
    /// ([`ReadError::ValuesBeyondOffsets`]) (in each case nothing is read), if an attached
    /// [`AncestorOutput`](super::AncestorOutput) has levels outside the chunk's
    /// ([`ReadError::InvalidAncestor`]) or an undersized buffer
    /// ([`ReadError::AncestorTooSmall`]), if a `BYTE_ARRAY` value contains
    /// invalid UTF-8 when [`ReadOptions::validate_utf8`] is enabled, if a `BYTE_ARRAY`
    /// decimal is too long for its integer ([`PageReadError::DecimalTooWide`]), or if a page
    /// is malformed, fails its checksum, or uses something Parkay does not read yet.
    /// After a page error the chunk cannot be read further.
    pub fn read(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        output: &mut ColumnOutput<'_, '_>,
        row_count: u32,
    ) -> Result<Progress, ReadError> {
        let Some(mut plan) = self.chunk else {
            return Ok(empty_reader_progress(row_count));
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
        let mut batch = BatchTarget::reserve(output, plan, row_count)?;
        let stopped = if plan.repeated() {
            self.read_repeated_pages(bytes, codecs, plan, &mut batch)?
        } else {
            self.read_pages(bytes, codecs, plan, &mut batch)?
        };
        Ok(batch.commit(stopped))
    }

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
            return self.read_selected_repeated(bytes, codecs, plan, selection, output);
        }
        let (mut batch, limiting_buffer) =
            BatchTarget::reserve_selected(output, plan, selected_count)?;
        let mut consumed = 0_u32;
        let stopped = self.read_selected_pages(
            bytes,
            codecs,
            plan,
            selection,
            &mut batch,
            limiting_buffer,
            &mut consumed,
        )?;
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
    /// a repeated column, [`ReadError::PredicateTypeMismatch`] if a literal in `predicate`
    /// does not match the column's physical type or `FIXED_LEN_BYTE_ARRAY` width, or page
    /// decode / checksum errors if a touched page is malformed.
    pub fn filter(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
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
        if plan.repeated() {
            return Err(ReadError::Unsupported(Unsupported::RepeatedFilter));
        }
        let prepared = PreparedPredicate::new(
            predicate,
            plan.compare_order,
            plan.stored_form,
            plan.leaf_nullable(),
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
                if let Some(stop) = self.next_page(bytes, plan)? {
                    break Some(stop);
                }
                continue;
            }
            let page_rows = self
                .page
                .as_ref()
                .map_or(0, ActivePage::entries_left)
                .min(selection_left);
            if let Some(stop) = self.filter_active_page(
                bytes,
                codecs,
                plan,
                &prepared,
                &mut dict_summary,
                selection,
                &mut consumed,
                page_rows,
            )? {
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

    /// Dispatches predicate filtering for `page_rows` of `self.page` across the fast
    /// paths (all-zero skip, constant/nullness, dictionary bitset, `RLE` `BOOLEAN`, and
    /// canonical 256-row block-staged decode).
    #[expect(
        clippy::too_many_arguments,
        reason = "internal page filter dispatch carrying page context, predicate, dictionary cache, and selection"
    )]
    fn filter_active_page(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        plan: ChunkPlan,
        prepared: &PreparedPredicate<'_>,
        dict_summary: &mut Option<DictMatchSummary>,
        selection: &mut RowSelectionMut<'_>,
        consumed: &mut u32,
        page_rows: u32,
    ) -> Result<Option<Stopped>, ReadError> {
        // 1. All-zero incoming selection page: skip without touching body bytes.
        if selection.stats(*consumed, page_rows).selected_count == 0 {
            self.skip_active_page_rows(page_rows);
            *consumed += page_rows;
            return Ok(None);
        }

        // 2. Constant-false or nullness predicates.
        match prepared.kind() {
            FilterKind::AlwaysFalse => {
                selection.fill_range(*consumed, page_rows, false);
                self.skip_active_page_rows(page_rows);
                *consumed += page_rows;
                return Ok(None);
            }
            FilterKind::IsNull => {
                let stop = self.filter_page_nullness(
                    bytes, codecs, plan, true, selection, *consumed, page_rows,
                )?;
                if stop.is_none() {
                    *consumed += page_rows;
                }
                return Ok(stop);
            }
            FilterKind::IsNotNull => {
                if !plan.leaf_nullable() {
                    self.skip_active_page_rows(page_rows);
                    *consumed += page_rows;
                    return Ok(None);
                }
                let stop = self.filter_page_nullness(
                    bytes, codecs, plan, false, selection, *consumed, page_rows,
                )?;
                if stop.is_none() {
                    *consumed += page_rows;
                }
                return Ok(stop);
            }
            FilterKind::Boolean(target)
                if self.page.as_ref().is_some_and(ActivePage::is_rle_boolean) =>
            {
                let Some(page) = &mut self.page else {
                    return Ok(None);
                };
                let (mut buffers, compact) = self.storage.buffers_and_compact(codecs);
                let stop = page.filter_rle_boolean(
                    bytes,
                    plan,
                    &mut buffers,
                    target,
                    selection,
                    *consumed,
                    page_rows,
                    &mut compact.validity,
                )?;
                if page.entries_left() == 0 {
                    self.page = None;
                }
                if stop.is_none() {
                    *consumed += page_rows;
                }
                return Ok(stop);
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
                consumed,
                page_rows,
            );
        }

        // 4. All other encodings: canonical 256-row block-staged decode + compare.
        self.filter_page_staged(
            bytes, codecs, plan, prepared, selection, consumed, page_rows,
        )
    }

    /// Evaluates a value predicate over `page_rows` of a dictionary-encoded page,
    /// lazily evaluating the dictionary once per `filter()` call into `dict_match_bits`.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal dictionary filter helper carrying page context, predicate, summary cache, and selection"
    )]
    fn filter_page_dictionary(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        plan: ChunkPlan,
        prepared: &PreparedPredicate<'_>,
        dict_summary: &mut Option<DictMatchSummary>,
        selection: &mut RowSelectionMut<'_>,
        consumed: &mut u32,
        page_rows: u32,
    ) -> Result<Option<Stopped>, ReadError> {
        if let Some(stop) =
            self.ensure_dictionary_ready(bytes, codecs, plan, DictionaryUse::Read)?
        {
            return Ok(Some(stop));
        }
        let summary = *dict_summary.get_or_insert_with(|| {
            prepared.eval_dictionary(
                &self.storage.dictionary,
                plan.stored_form,
                &mut self.storage.dict_match_bits,
            )
        });
        match summary {
            DictMatchSummary::AllFalse => {
                selection.fill_range(*consumed, page_rows, false);
                self.skip_active_page_rows(page_rows);
                *consumed += page_rows;
                Ok(None)
            }
            DictMatchSummary::AllTrue => {
                if !plan.leaf_nullable() {
                    self.skip_active_page_rows(page_rows);
                    *consumed += page_rows;
                    return Ok(None);
                }
                let stop = self.filter_page_nullness(
                    bytes, codecs, plan, false, selection, *consumed, page_rows,
                )?;
                if stop.is_none() {
                    *consumed += page_rows;
                }
                Ok(stop)
            }
            DictMatchSummary::Mixed => {
                let Some(page) = &mut self.page else {
                    return Ok(None);
                };
                let (mut buffers, compact, dict_bits) = self.storage.buffers_and_filter(codecs);
                let stop = page.filter_dictionary(
                    bytes,
                    plan,
                    &mut buffers,
                    dict_bits,
                    selection,
                    *consumed,
                    page_rows,
                    &mut compact.validity,
                )?;
                if page.entries_left() == 0 {
                    self.page = None;
                }
                if stop.is_none() {
                    *consumed += page_rows;
                }
                Ok(stop)
            }
        }
    }

    /// Evaluates `IsNull` / `IsNotNull` over `page_rows` of `self.page` from definition
    /// levels alone, dropping `self.page` when exhausted.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal nullness filter helper carrying page context, selection, offset, and count"
    )]
    fn filter_page_nullness(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        plan: ChunkPlan,
        is_null: bool,
        selection: &mut RowSelectionMut<'_>,
        sel_offset: u32,
        page_rows: u32,
    ) -> Result<Option<Stopped>, ReadError> {
        // Ensure a pending dictionary is loaded before preparing a dictionary-encoded
        // page into `scratch`, preserving `load_dictionary`'s scratch invariant.
        if let Some(stop) =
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
            sel_offset,
            page_rows,
            &mut compact.validity,
        )?;
        if page.entries_left() == 0 {
            self.page = None;
        }
        Ok(stop)
    }

    /// Canonical 256-row block-staged predicate evaluation for non-dictionary,
    /// non-RLE-boolean pages (`PLAIN`, `DELTA_*`, `BYTE_STREAM_SPLIT`, `ALP`).
    #[expect(
        clippy::too_many_arguments,
        reason = "internal staged filter helper carrying page context, predicate, selection, and cursor"
    )]
    fn filter_page_staged(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        plan: ChunkPlan,
        prepared: &PreparedPredicate<'_>,
        selection: &mut RowSelectionMut<'_>,
        consumed: &mut u32,
        mut page_left: u32,
    ) -> Result<Option<Stopped>, ReadError> {
        let max_block_rows = match plan.values_layout() {
            ValuesLayout::Fixed { value_size } => {
                COMPACT_BLOCK_ROWS.min((COMPACT_VARIABLE_BYTES_MAX as u32 / value_size).max(1))
            }
            ValuesLayout::Bitmap | ValuesLayout::Variable => COMPACT_BLOCK_ROWS,
        };
        while page_left > 0 {
            let block_rows = page_left.min(max_block_rows);
            if selection.stats(*consumed, block_rows).selected_count == 0 {
                self.skip_active_page_rows(block_rows);
                *consumed += block_rows;
                page_left -= block_rows;
                continue;
            }
            let Some(page) = &mut self.page else {
                return Ok(None);
            };
            let mut step = match stage_compact_block(
                page,
                bytes,
                plan,
                &mut self.storage,
                codecs,
                &[],
                block_rows,
                COMPACT_VARIABLE_BYTES_MAX,
            )? {
                Ok(step) => step,
                Err(stop) => return Ok(Some(stop)),
            };
            if step.slots == 0
                && let Some(needed) = step.output_full_needed
            {
                // A single variable-width value exceeded the default 64 KiB staging cap:
                // grow the staging buffer to fit that value and decode one row.
                step = match stage_compact_block(
                    page,
                    bytes,
                    plan,
                    &mut self.storage,
                    codecs,
                    &[],
                    1,
                    needed as usize,
                )? {
                    Ok(decoded) => decoded,
                    Err(stopped) => return Ok(Some(stopped)),
                };
            }
            debug_assert!(step.slots > 0);
            if step.values == 0 {
                selection.fill_range(*consumed, step.slots, false);
            } else {
                let mut match_mask = [0_u8; COMPACT_BITMAP_BYTES];
                prepared.eval_staged_block(
                    &self.storage.compact_scratch.values,
                    &self.storage.compact_scratch.offsets,
                    step.slots,
                    plan.stored_form,
                    &mut match_mask,
                );
                if step.values < step.slots {
                    let byte_count = (step.slots as usize).div_ceil(8);
                    for i in 0..byte_count {
                        match_mask[i] &= self.storage.compact_scratch.validity[i];
                    }
                }
                selection.and_range(*consumed, &match_mask, 0, step.slots);
            }
            *consumed += step.slots;
            page_left -= step.slots;
            if page.entries_left() == 0 {
                self.page = None;
            }
        }
        Ok(None)
    }

    /// Run-by-run selection loop for repeated columns (`repetition_level_max > 0`).
    ///
    /// Alternates between [`Self::read_repeated_pages`] on selected runs and
    /// [`Self::skip_repeated_pages`] on unselected runs. Whole untouched V2 pages covered
    /// by an unselected run are skipped by header row count without fetching or
    /// decompressing their body. When a selected row pauses mid-row (`Stopped::OutputFull`
    /// or `Stopped::MissingBytes`), `self.row_state` remains [`RowState::OpenRead`] and
    /// that open row is not counted in `rows_consumed` or `rows_written`, so resuming with
    /// `selection.slice(progress.rows_consumed(), ...)` starts on the same `1` bit and
    /// finishes draining the open row before advancing. When an unselected V1 run ends on
    /// a page boundary mid-row, `self.row_state` becomes [`RowState::OpenSkip`], which
    /// [`Self::read_repeated_pages`] and [`Self::skip_repeated_pages`] drain before
    /// starting the next row.
    fn read_selected_repeated(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        plan: ChunkPlan,
        selection: RowSelection<'_>,
        output: &mut ColumnOutput<'_, '_>,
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
                let stop = self.read_repeated_pages(bytes, codecs, plan, &mut batch)?;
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
                let progress = self.skip_repeated_pages(bytes, codecs, plan, run_len)?;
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

    /// Per-page selection dispatch loop for non-repeated columns.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal page loop carrying selection, batch, limiting buffer, and consumed cursor"
    )]
    fn read_selected_pages(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        plan: ChunkPlan,
        selection: RowSelection<'_>,
        batch: &mut BatchTarget<'_, '_>,
        limiting_buffer: Option<OutputBuffer>,
        consumed: &mut u32,
    ) -> Result<Stopped, ReadError> {
        let total_rows = selection.row_count();
        // Bounded: every pass consumes at least one row, starts a page, or leaves the loop.
        loop {
            let selection_left = total_rows - *consumed;
            if selection_left == 0 {
                return Ok(Stopped::Done);
            }
            if self.page.is_none() {
                if let Some(stop) = self.next_page(bytes, plan)? {
                    return Ok(stop);
                }
                continue;
            }
            let page_entries_left = self.page.as_ref().map_or(0, ActivePage::entries_left);
            let page_rows = page_entries_left.min(selection_left);
            let stats = selection.stats(*consumed, page_rows);
            let supports_compact = match plan.values_layout() {
                ValuesLayout::Fixed { .. } | ValuesLayout::Bitmap => true,
                ValuesLayout::Variable => batch.variable_values_room() > 0,
            };
            let strategy = choose_page_strategy(stats, page_rows, supports_compact);
            let stop = match strategy {
                PageStrategy::SkipAll => {
                    self.skip_active_page_rows(page_rows);
                    *consumed += page_rows;
                    None
                }
                PageStrategy::ReadAll => self.read_selected_all(
                    bytes,
                    codecs,
                    plan,
                    batch,
                    limiting_buffer,
                    consumed,
                    page_rows,
                )?,
                PageStrategy::SkipRuns => self.read_selected_skip_runs(
                    bytes,
                    codecs,
                    plan,
                    selection,
                    batch,
                    limiting_buffer,
                    consumed,
                    page_rows,
                )?,
                PageStrategy::DecodeThenCompact => self.read_selected_decode_compact(
                    bytes,
                    codecs,
                    plan,
                    selection,
                    batch,
                    limiting_buffer,
                    consumed,
                    page_rows,
                )?,
            };
            if let Some(stop) = stop {
                return Ok(stop);
            }
        }
    }

    /// Skips `count` entries on `self.page` without touching its body, dropping the page
    /// when all of its remaining entries are skipped.
    #[inline]
    fn skip_active_page_rows(&mut self, count: u32) {
        if let Some(page) = &mut self.page {
            if count == page.entries_left() {
                self.page = None;
            } else {
                page.skip(count);
            }
        }
    }

    /// Decodes `count` contiguous selected rows directly from `self.page` into `batch`.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal page step helper carrying batch, limiting buffer, and consumed cursor"
    )]
    fn read_selected_all(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        plan: ChunkPlan,
        batch: &mut BatchTarget<'_, '_>,
        limiting_buffer: Option<OutputBuffer>,
        consumed: &mut u32,
        count: u32,
    ) -> Result<Option<Stopped>, ReadError> {
        let mut remaining = count;
        while remaining > 0 {
            if batch.slots_left() == 0 {
                let buffer = limiting_buffer.unwrap_or(OutputBuffer::Values);
                return Ok(Some(batch.output_full_for(buffer, remaining)));
            }
            if let Some(stop) =
                self.ensure_dictionary_ready(bytes, codecs, plan, DictionaryUse::Read)?
            {
                return Ok(Some(stop));
            }
            let Some(page) = &mut self.page else {
                return Ok(None);
            };
            let slot_count = remaining
                .min(batch.slots_left())
                .min(batch.variable_step_slot_cap());
            let before = batch.slots_written();
            let mut buffers = self.storage.buffers(codecs);
            let step_stop = read_step(page, bytes, plan, &mut buffers, batch, slot_count)?;
            let written = batch.slots_written() - before;
            *consumed += written;
            remaining -= written;
            if page.entries_left() == 0 {
                self.page = None;
            }
            if let Some(stop) = step_stop {
                return Ok(Some(stop));
            }
        }
        Ok(None)
    }

    /// Processes `page_rows` of `self.page` by alternating skips on `false` runs and
    /// direct `read_step` calls on `true` runs.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal page step helper carrying selection, batch, limiting buffer, and consumed cursor"
    )]
    fn read_selected_skip_runs(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        plan: ChunkPlan,
        selection: RowSelection<'_>,
        batch: &mut BatchTarget<'_, '_>,
        limiting_buffer: Option<OutputBuffer>,
        consumed: &mut u32,
        mut page_left: u32,
    ) -> Result<Option<Stopped>, ReadError> {
        while page_left > 0 {
            let (is_selected, run_len) = selection.next_run(*consumed, page_left);
            if !is_selected {
                self.skip_active_page_rows(run_len);
                *consumed += run_len;
                page_left -= run_len;
                continue;
            }
            let before = *consumed;
            let stop = self.read_selected_all(
                bytes,
                codecs,
                plan,
                batch,
                limiting_buffer,
                consumed,
                run_len,
            )?;
            page_left -= *consumed - before;
            if let Some(stop) = stop {
                return Ok(Some(stop));
            }
        }
        Ok(None)
    }

    /// Processes `page_rows` of `self.page` in L1-resident staging blocks, compacting
    /// selected rows into `batch` and falling back to [`Self::read_selected_skip_runs`]
    /// whenever `batch` cannot hold the block's selected rows.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal page step helper carrying selection, batch, limiting buffer, and consumed cursor"
    )]
    fn read_selected_decode_compact(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        plan: ChunkPlan,
        selection: RowSelection<'_>,
        batch: &mut BatchTarget<'_, '_>,
        limiting_buffer: Option<OutputBuffer>,
        consumed: &mut u32,
        mut page_left: u32,
    ) -> Result<Option<Stopped>, ReadError> {
        if let Some(stop) =
            self.ensure_dictionary_ready(bytes, codecs, plan, DictionaryUse::Read)?
        {
            return Ok(Some(stop));
        }
        let max_block_rows = match plan.values_layout() {
            ValuesLayout::Fixed { value_size } => {
                COMPACT_BLOCK_ROWS.min((COMPACT_VARIABLE_BYTES_MAX as u32 / value_size).max(1))
            }
            ValuesLayout::Bitmap | ValuesLayout::Variable => COMPACT_BLOCK_ROWS,
        };
        while page_left > 0 {
            let block_rows = page_left.min(max_block_rows);
            let block_selected = selection.stats(*consumed, block_rows).selected_count;
            if block_selected == 0 {
                self.skip_active_page_rows(block_rows);
                *consumed += block_rows;
                page_left -= block_rows;
                continue;
            }
            if block_selected == block_rows {
                let before = *consumed;
                let stop = self.read_selected_all(
                    bytes,
                    codecs,
                    plan,
                    batch,
                    limiting_buffer,
                    consumed,
                    block_rows,
                )?;
                page_left -= *consumed - before;
                if stop.is_some() {
                    return Ok(stop);
                }
                continue;
            }
            let variable_full = matches!(plan.values_layout(), ValuesLayout::Variable)
                && batch.variable_values_room() == 0;
            if block_selected > batch.slots_left() || variable_full {
                break;
            }
            let Some(page) = &mut self.page else {
                return Ok(None);
            };
            let step = match stage_compact_block(
                page,
                bytes,
                plan,
                &mut self.storage,
                codecs,
                batch.ancestors(),
                block_rows,
                batch.variable_values_room().min(COMPACT_VARIABLE_BYTES_MAX),
            )? {
                Ok(step) => step,
                Err(stop) => return Ok(Some(stop)),
            };
            if step.slots == 0 {
                break;
            }
            compact_staged_into_batch(
                &self.storage.compact_scratch,
                plan,
                selection,
                *consumed,
                step.slots,
                batch,
            );
            *consumed += step.slots;
            page_left -= step.slots;
            if page.entries_left() == 0 {
                self.page = None;
            }
            if step.output_full_needed.is_some()
                && batch.variable_values_room() < COMPACT_VARIABLE_BYTES_MAX
            {
                break;
            }
        }
        if page_left > 0 {
            return self.read_selected_skip_runs(
                bytes,
                codecs,
                plan,
                selection,
                batch,
                limiting_buffer,
                consumed,
                page_left,
            );
        }
        Ok(None)
    }

    /// Page loop for repeated columns: walks both level streams per page, tracks rows
    /// across V1/V2 page boundaries and `OutputFull`/`MissingBytes` pauses, and decodes
    /// leaf values through the same `page/values/` and `layout/` path.
    fn read_repeated_pages(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        plan: ChunkPlan,
        batch: &mut BatchTarget<'_, '_>,
    ) -> Result<Stopped, ReadError> {
        // Bounded: every pass consumes at least one entry, closes an open row, loads the
        // dictionary or starts a page, or leaves the loop.
        loop {
            let rows_owed = batch.rows_left();
            if rows_owed == 0 {
                return Ok(Stopped::Done);
            }
            if self.row_state == RowState::OpenSkip {
                if let Some(stop) = self.drain_open_skip(bytes, codecs, plan)? {
                    return Ok(stop);
                }
                continue;
            }
            if self.page.is_none() {
                if let Some(stop) = self.next_page(bytes, plan)? {
                    if stop == Stopped::ChunkEnd && self.row_state == RowState::OpenRead {
                        self.row_state = RowState::Closed;
                        batch.add_rows(1);
                        if batch.rows_left() == 0 {
                            return Ok(Stopped::Done);
                        }
                    }
                    return Ok(stop);
                }
                if self.row_state == RowState::OpenRead
                    && self.page.as_ref().is_some_and(ActivePage::is_v2)
                {
                    self.row_state = RowState::Closed;
                    batch.add_rows(1);
                }
                continue;
            }
            if let Some(stop) =
                self.ensure_dictionary_ready(bytes, codecs, plan, DictionaryUse::Read)?
            {
                return Ok(stop);
            }
            let Some(page) = &mut self.page else {
                continue;
            };
            let was_open = self.row_state == RowState::OpenRead;
            let row_start_budget = rows_owed - u32::from(was_open);
            if let Some(stop) = batch.check_slot_offsets_room(page.entries_left()) {
                return Ok(stop);
            }
            let slot_limit = batch.repeated_step_limit();
            let was_v2 = page.is_v2();
            let must_start_row = self.row_state == RowState::Closed && page.is_at_start();
            let mut buffers = self.storage.buffers(codecs);
            let repeated = match page.read_repeated(
                bytes,
                plan,
                &mut buffers,
                batch.step(slot_limit.slot_count()),
                row_start_budget,
                must_start_row,
            )? {
                Ok(repeated) => repeated,
                Err(stop) => return Ok(stop),
            };
            batch.advance(&repeated.step);
            let entries_left = page.entries_left();
            let total_open = u32::from(was_open) + repeated.row_starts;
            let closed_by_budget = repeated.walk_stop == WalkStop::RowBudget
                && repeated.step.output_full_needed.is_none();
            let closed_by_v2_end =
                was_v2 && entries_left == 0 && repeated.step.output_full_needed.is_none();
            if closed_by_budget || closed_by_v2_end {
                batch.add_rows(total_open);
                self.row_state = RowState::Closed;
            } else if total_open > 0 {
                batch.add_rows(total_open - 1);
                self.row_state = RowState::OpenRead;
            } else {
                self.row_state = RowState::Closed;
            }
            if entries_left == 0 {
                self.page = None;
            }
            if let Some(needed) = repeated.step.output_full_needed {
                if batch.is_variable_at_offset_limit() && self.row_state == RowState::OpenRead {
                    return Err(ReadError::OffsetsBeyondLimit);
                }
                return Ok(Stopped::OutputFull {
                    buffer: OutputBuffer::Values,
                    needed,
                });
            }
            match (repeated.walk_stop, slot_limit) {
                (WalkStop::EntriesExhausted | WalkStop::RowBudget, _)
                | (WalkStop::LeafSlotsFull, LeafSlotLimit::StepCap(_)) => {}
                (WalkStop::LeafSlotsFull, LeafSlotLimit::Buffer { buffer, .. }) => {
                    return Ok(batch.output_full_for(buffer, entries_left));
                }
                (WalkStop::BufferFull { index }, _) => {
                    return Ok(
                        batch.output_full_for(OutputBuffer::Ancestor { index }, entries_left)
                    );
                }
                (WalkStop::OffsetsLimit { .. }, _) => return Err(ReadError::OffsetsBeyondLimit),
            }
        }
    }

    /// The one page loop of `read`, for every value kind and encoding: it finds pages and
    /// hands each the part of `batch` its slots go to. What differs between kinds is in
    /// `plan`, which the page branches on once per step.
    fn read_pages(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        plan: ChunkPlan,
        batch: &mut BatchTarget<'_, '_>,
    ) -> Result<Stopped, ReadError> {
        // Bounded: every pass reads at least one entry, loads the dictionary or starts a
        // page (after which the next pass reads from it), or leaves the loop.
        loop {
            let slots_left = batch.slots_left();
            if slots_left == 0 {
                return Ok(Stopped::Done);
            }
            if self.page.is_none() {
                if let Some(stop) = self.next_page(bytes, plan)? {
                    return Ok(stop);
                }
                continue;
            }
            if let Some(stop) =
                self.ensure_dictionary_ready(bytes, codecs, plan, DictionaryUse::Read)?
            {
                return Ok(stop);
            }
            // The page is used in place: copying it out of `self.page` and back each
            // batch cost about 1% of `int32` reads.
            let Some(page) = &mut self.page else {
                continue;
            };
            // Every entry of a column without repetition fills one slot.
            let slot_count = slots_left
                .min(page.entries_left())
                .min(batch.variable_step_slot_cap());
            let mut buffers = self.storage.buffers(codecs);
            let step_stop = read_step(page, bytes, plan, &mut buffers, batch, slot_count)?;
            if page.entries_left() == 0 {
                self.page = None;
            }
            if let Some(stop) = step_stop {
                return Ok(stop);
            }
        }
    }

    /// Passes over up to `row_count` rows without decoding them.
    ///
    /// For a column without repetition, a skip
    /// reads page headers and nothing else: no page body is fetched, checksummed, or
    /// decompressed, the dictionary page is passed over, and `codecs` is not touched, so
    /// `bytes` need only hold the headers. Rows skipped partway into a page are counted,
    /// and the page's decoders catch up when a later `read` needs that page. A page that
    /// is malformed past its header, or fails its checksum, is therefore reported by that
    /// `read`, and never if the rest of the page is skipped too.
    ///
    /// A repeated column's rows end where its repetition levels say, which in a version 1
    /// page are inside the compressed body: skipping part of such a page will fetch,
    /// checksum, and decompress it with `codecs` to walk them. If a previous `read` on a
    /// repeated column paused mid-row (on [`Stopped::OutputFull`] or
    /// [`Stopped::MissingBytes`]), a non-zero `skip` discards that open row's remaining
    /// continuation entries before counting `row_count` skipped rows.
    ///
    /// # Errors
    ///
    /// Returns [`ReadError::DictionaryNotRead`] in dictionary-codes mode when skipping a
    /// version 1 repeated page before [`read_dictionary`](Self::read_dictionary) has
    /// finished, or an error if a page header or body is malformed or uses something
    /// Parkay does not read yet. After a page error the chunk cannot be read further.
    pub fn skip(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        row_count: u32,
    ) -> Result<Progress, ReadError> {
        let Some(plan) = self.chunk else {
            return Ok(empty_reader_progress(row_count));
        };
        if plan.repeated() {
            return self.skip_repeated_pages(bytes, codecs, plan, row_count);
        }
        let mut rows = 0_u32;
        // Bounded: every pass skips at least one row, starts a page, or leaves the loop.
        let stopped = loop {
            if rows == row_count {
                break Stopped::Done;
            }
            let Some(page) = &mut self.page else {
                if let Some(stop) = self.next_page(bytes, plan)? {
                    break stop;
                }
                continue;
            };
            let count = (row_count - rows).min(page.entries_left());
            if count == page.entries_left() {
                self.page = None;
            } else {
                page.skip(count);
            }
            rows += count;
        };
        Ok(Progress {
            row_count: rows,
            null_count: 0,
            stopped,
        })
    }

    /// Passes over continuation entries (`rep > 0`) of a row left open by an earlier
    /// `skip` that ended at a V1 page boundary.
    ///
    /// Returns `Ok(Some(stop))` if `ChunkEnd` or `MissingBytes` is hit before the row
    /// closes; otherwise sets `self.row_state = RowState::Closed` and returns `Ok(None)`.
    fn drain_open_skip(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        plan: ChunkPlan,
    ) -> Result<Option<Stopped>, ReadError> {
        debug_assert_eq!(self.row_state, RowState::OpenSkip);
        loop {
            if self.page.is_none() {
                if let Some(stop) = self.next_page(bytes, plan)? {
                    if stop == Stopped::ChunkEnd {
                        self.row_state = RowState::Closed;
                    }
                    return Ok(Some(stop));
                }
                if self.page.as_ref().is_some_and(ActivePage::is_v2) {
                    self.row_state = RowState::Closed;
                    return Ok(None);
                }
                continue;
            }
            if let Some(stop) =
                self.ensure_dictionary_ready(bytes, codecs, plan, DictionaryUse::Skip)?
            {
                return Ok(Some(stop));
            }
            let Some(page) = &mut self.page else {
                continue;
            };
            let was_v2 = page.is_v2();
            let mut buffers = self.storage.buffers(codecs);
            let skip = match page.skip_repeated(bytes, plan, &mut buffers, 0, false)? {
                Ok(res) => res,
                Err(stop) => return Ok(Some(stop)),
            };
            let page_finished = page.entries_left() == 0;
            if page_finished {
                self.page = None;
            }
            if skip.hit_budget || (was_v2 && page_finished) {
                self.row_state = RowState::Closed;
                return Ok(None);
            }
        }
    }

    /// Skips up to `row_count` top-level rows of a repeated column. Whole untouched V2
    /// pages are skipped by their header's `row_count` without touching `codecs`; V1 and
    /// partial V2 pages walk repetition levels only.
    fn skip_repeated_pages(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        plan: ChunkPlan,
        row_count: u32,
    ) -> Result<Progress, ReadError> {
        if row_count == 0 {
            return Ok(Progress::stopped_at(Stopped::Done));
        }
        self.row_state.abandon_open_read();
        let mut rows_skipped = 0_u32;
        let stopped = loop {
            if rows_skipped == row_count {
                break Stopped::Done;
            }
            if self.row_state == RowState::OpenSkip {
                if let Some(stop) = self.drain_open_skip(bytes, codecs, plan)? {
                    break stop;
                }
                continue;
            }
            if self.page.is_none() {
                if let Some(stop) = self.next_page(bytes, plan)? {
                    break stop;
                }
                continue;
            }
            let rows_left = row_count - rows_skipped;
            if let Some(v2_rows) = self.page.as_ref().and_then(ActivePage::v2_whole_row_count)
                && v2_rows <= rows_left
            {
                self.page = None;
                rows_skipped += v2_rows;
                continue;
            }
            if let Some(stop) =
                self.ensure_dictionary_ready(bytes, codecs, plan, DictionaryUse::Skip)?
            {
                break stop;
            }
            let Some(page) = &mut self.page else {
                continue;
            };
            let was_v2 = page.is_v2();
            let must_start_row = self.row_state == RowState::Closed && page.is_at_start();
            let mut buffers = self.storage.buffers(codecs);
            let skip =
                match page.skip_repeated(bytes, plan, &mut buffers, rows_left, must_start_row)? {
                    Ok(res) => res,
                    Err(stop) => break stop,
                };
            rows_skipped += skip.row_starts;
            if page.entries_left() == 0 {
                self.page = None;
            }
            if skip.hit_budget {
                self.row_state = RowState::Closed;
            } else if !was_v2 && skip.row_starts > 0 {
                // Reached the end of a V1 page inside a skipped row: defer checking
                // whether the next page continues it until the next `read` or `skip`.
                self.row_state = RowState::OpenSkip;
            }
        };
        Ok(Progress {
            row_count: rows_skipped,
            null_count: 0,
            stopped,
        })
    }

    /// Ensures a pending dictionary is ready before preparing `self.page` into
    /// `self.storage.scratch` or reading dictionary-encoded values from it.
    ///
    /// In dictionary-codes mode, a pending dictionary must be read by the caller via
    /// [`read_dictionary`](Self::read_dictionary) before any V1 page is prepared into
    /// `scratch`, or this returns [`ReadError::DictionaryNotRead`].
    #[inline]
    fn ensure_dictionary_ready(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        plan: ChunkPlan,
        usage: DictionaryUse,
    ) -> Result<Option<Stopped>, ReadError> {
        let DictionaryState::Pending(dict) = self.dict_state else {
            return Ok(None);
        };
        let Some(page) = &self.page else {
            return Ok(None);
        };
        if usage == DictionaryUse::Skip && page.is_v2() {
            return Ok(None);
        }
        if self.dictionary_codes {
            return Err(ReadError::DictionaryNotRead);
        }
        if !page.uses_dictionary() {
            return Ok(None);
        }
        self.load_dictionary(dict, bytes, codecs, plan)
    }

    /// Loads the chunk's dictionary page for materialized reads.
    ///
    /// Kept out of line: it runs once per chunk, inside the per-batch loop of `read`.
    #[inline(never)]
    fn load_dictionary(
        &mut self,
        dict: PendingDictionary,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        plan: ChunkPlan,
    ) -> Result<Option<Stopped>, ReadError> {
        debug_assert!(!self.page.as_ref().is_some_and(ActivePage::uses_scratch));
        // The dictionary is read as a PLAIN page is, so converted entries are stored in
        // their output form and gathered as they are. It is taken out of the reader while
        // it loads, and its page, which looks nothing up, is handed the empty one left.
        let mut dictionary = std::mem::take(&mut self.storage.dictionary);
        let mut buffers = self.storage.buffers(codecs);
        let loaded = dict.load_dictionary(
            &mut dictionary,
            bytes,
            plan.dictionary_page(),
            &mut buffers,
            self.limits.page_size_max(),
        );
        self.storage.dictionary = dictionary;
        let stop = loaded?;
        if stop.is_none() {
            self.dict_state = DictionaryState::Ready {
                entry_count: dict.entry_count(),
            };
        }
        Ok(stop)
    }

    /// Starts the next non-empty data page into `self.page`, passing over empty, index,
    /// and dictionary pages, or returns why progress must stop.
    ///
    /// Kept out of line so header decoding stays out of the per-batch loops of `read`
    /// and `skip`.
    #[inline(never)]
    fn next_page(
        &mut self,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
    ) -> Result<Option<Stopped>, ReadError> {
        // Bounded: every pass consumes a page header or leaves.
        while self.page.is_none() {
            if self.entry_count_left == 0 {
                return Ok(Some(Stopped::ChunkEnd));
            }
            if let Some(stop) = self.page_begin(bytes, plan)? {
                return Ok(Some(stop));
            }
        }
        Ok(None)
    }

    /// Decodes the header at `self.position` and moves past its page: a non-empty data
    /// page becomes `self.page`, a dictionary page is recorded as pending, and index and
    /// empty pages are passed over. No page body is touched.
    ///
    /// Leaves `self.position` unchanged when header bytes are missing.
    fn page_begin(
        &mut self,
        bytes: ChunkBytes<'_>,
        plan: ChunkPlan,
    ) -> Result<Option<Stopped>, ReadError> {
        debug_assert!(self.page.is_none());
        debug_assert!(self.position <= self.chunk_end);
        let offset = self.position;
        let chunk_size_left = self.chunk_end - self.position;
        if chunk_size_left == 0 {
            return Err(ReadError::ValuesMissing {
                left: self.entry_count_left,
            });
        }
        let input = bytes.from(self.position);
        let Some(frame) = page_frame(input, chunk_size_left, &self.limits)
            .map_err(|source| ReadError::page(offset, source))?
        else {
            let fetch_size = HEADER_FETCH_SIZE_MIN.max((input.len() as u64).saturating_mul(2));
            return Ok(Some(Stopped::MissingBytes {
                start: self.position,
                end: self.position + fetch_size.min(chunk_size_left),
            }));
        };
        let header = frame.header;
        let body = StoredBody {
            page_offset: offset,
            offset: offset + u64::from(frame.header_size),
            size: header.compressed_size,
            crc: if self.options.verify_checksums() {
                header.crc
            } else {
                None
            },
        };
        let next_page_offset = body.offset + u64::from(body.size);
        debug_assert!(next_page_offset <= self.chunk_end);

        match parse_page_header(&header, body, plan)
            .map_err(|source| ReadError::page(offset, source))?
        {
            ParsedHeader::Index => {}
            ParsedHeader::Dictionary(dict) => {
                if !matches!(self.dict_state, DictionaryState::None) || self.seen_data_page {
                    return Err(ReadError::page(offset, PageReadError::UnexpectedDictionary));
                }
                self.dict_state = DictionaryState::Pending(dict);
            }
            ParsedHeader::Data {
                entry_count,
                v2_row_count,
                page,
            } => {
                let is_dictionary_encoded = matches!(page.encoding, PageEncoding::Dictionary(_));
                let needs_dictionary = self.dictionary_codes || is_dictionary_encoded;
                if needs_dictionary && matches!(self.dict_state, DictionaryState::None) {
                    return Err(ReadError::page(offset, PageReadError::DictionaryMissing));
                }
                if self.dictionary_codes && !is_dictionary_encoded {
                    return Err(ReadError::page(offset, PageReadError::DictionaryFallback));
                }
                if u64::from(entry_count) > self.entry_count_left {
                    return Err(ReadError::page(
                        offset,
                        PageReadError::ValueCount {
                            found: entry_count,
                            left: self.entry_count_left,
                        },
                    ));
                }
                self.seen_data_page = true;
                self.entry_count_left -= u64::from(entry_count);
                if entry_count > 0 {
                    self.page = Some(ActivePage::new(entry_count, v2_row_count, page));
                }
            }
        }
        self.position = next_page_offset;
        Ok(None)
    }
}

/// Decodes up to `block_rows` entries of `page` into `storage.compact_scratch`.
///
/// For variable-width (`BYTE_ARRAY`) columns, the staging values slice is capped at
/// `variable_values_room.min(COMPACT_VARIABLE_BYTES_MAX)` so any decoded rows are
/// guaranteed to fit when compacted into the caller's `ColumnOutput`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal staging helper borrowing page, storage, codecs, and ancestor metadata"
)]
fn stage_compact_block(
    page: &mut ActivePage,
    bytes: ChunkBytes<'_>,
    plan: ChunkPlan,
    storage: &mut ReaderStorage,
    codecs: &mut Codecs,
    ancestors: &[AncestorOutput<'_>],
    block_rows: u32,
    variable_values_room: usize,
) -> Result<Result<Step, Stopped>, ReadError> {
    let (mut buffers, compact) = storage.buffers_and_compact(codecs);
    let (values_len, offsets_len) = match plan.values_layout() {
        ValuesLayout::Fixed { value_size } => (block_rows as usize * value_size as usize, 0),
        ValuesLayout::Bitmap => ((block_rows as usize).div_ceil(8), 0),
        ValuesLayout::Variable => (variable_values_room, (block_rows as usize + 1) * 4),
    };
    if compact.values.len() < values_len {
        compact.values.resize(values_len, 0);
    }
    if compact.offsets.len() < offsets_len {
        compact.offsets.resize(offsets_len, 0);
    }
    let offsets = if offsets_len > 0 {
        compact.offsets[..4].copy_from_slice(&0_i32.to_le_bytes());
        &mut compact.offsets[4..offsets_len]
    } else {
        &mut [][..]
    };
    let values_target = ValuesTarget {
        values: &mut compact.values[..values_len],
        offsets,
        bit_offset: 0,
        base_offset: 0,
        slot_count: block_rows,
    };
    let leaf = plan.leaf_nullable().then_some(&mut compact.validity[..]);
    if ancestors.is_empty() {
        let target = StepTarget {
            levels: LevelsTarget {
                leaf,
                ancestors: &mut [],
            },
            values: values_target,
        };
        return page.read(bytes, plan, &mut buffers, target);
    }
    let anc_bytes = ancestors.len() * COMPACT_BITMAP_BYTES;
    if compact.ancestor_bitmaps.len() < anc_bytes {
        compact.ancestor_bitmaps.resize(anc_bytes, 0);
    }
    let (anc_chunks, _) = compact
        .ancestor_bitmaps
        .as_chunks_mut::<COMPACT_BITMAP_BYTES>();
    if ancestors.len() <= 8 {
        let mut staging: [AncestorOutput<'_>; 8] = std::array::from_fn(|_| AncestorOutput {
            buffer: &mut [][..],
            kind: AncestorKind::InvalidOffsets { threshold: 0 },
            state: AncestorState::default(),
        });
        for ((dst, src), buf) in staging.iter_mut().zip(ancestors).zip(anc_chunks.iter_mut()) {
            dst.buffer = buf.as_mut_slice();
            dst.kind = src.kind;
            dst.state = AncestorState::default();
        }
        let target = StepTarget {
            levels: LevelsTarget {
                leaf,
                ancestors: &mut staging[..ancestors.len()],
            },
            values: values_target,
        };
        page.read(bytes, plan, &mut buffers, target)
    } else {
        let mut staging: Vec<AncestorOutput<'_>> = ancestors
            .iter()
            .zip(anc_chunks.iter_mut())
            .map(|(src, buf)| AncestorOutput {
                buffer: buf.as_mut_slice(),
                kind: src.kind,
                state: AncestorState::default(),
            })
            .collect();
        let target = StepTarget {
            levels: LevelsTarget {
                leaf,
                ancestors: &mut staging,
            },
            values: values_target,
        };
        page.read(bytes, plan, &mut buffers, target)
    }
}

/// Compacts `staged_rows` rows from `compact` into `batch` according to `selection`
/// starting at `consumed`.
#[inline]
fn compact_staged_into_batch(
    compact: &CompactScratch,
    plan: ChunkPlan,
    selection: RowSelection<'_>,
    consumed: u32,
    staged_rows: u32,
    batch: &mut BatchTarget<'_, '_>,
) {
    let src_offsets = if matches!(plan.values_layout(), ValuesLayout::Variable) {
        &compact.offsets[..(staged_rows as usize + 1) * 4]
    } else {
        &[]
    };
    batch.compact_block(
        &compact.values,
        src_offsets,
        &compact.validity,
        &compact.ancestor_bitmaps,
        COMPACT_BITMAP_BYTES,
        selection.bytes(),
        selection.bit_offset() + consumed,
        staged_rows,
    );
}

/// Reads `slot_count` entries of `page` into the next slots of `batch`: the one step of
/// `read`. Returns why the call must stop, if it must: `bytes` does not hold the page's
/// body, or byte arrays filled the values buffer.
#[inline]
fn read_step(
    page: &mut ActivePage,
    bytes: ChunkBytes<'_>,
    plan: ChunkPlan,
    buffers: &mut ReaderBuffers<'_>,
    batch: &mut BatchTarget<'_, '_>,
    slot_count: u32,
) -> Result<Option<Stopped>, ReadError> {
    let step = match page.read(bytes, plan, buffers, batch.step(slot_count))? {
        Ok(step) => step,
        Err(stop) => return Ok(Some(stop)),
    };
    batch.advance(&step);
    Ok(step.output_full_needed.map(|needed| Stopped::OutputFull {
        buffer: OutputBuffer::Values,
        needed,
    }))
}

/// Progress returned by `read` or `skip` before [`ColumnReader::begin`] has been called.
const fn empty_reader_progress(row_count: u32) -> Progress {
    Progress::stopped_at(if row_count == 0 {
        Stopped::Done
    } else {
        Stopped::ChunkEnd
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::column::chunk::TypeEncodings;
    use crate::column::layout::{Conversion, DecimalWidth, StoredForm, ValuesDecode};
    use crate::encoding::ValueWidth;
    use crate::encoding::delta_binary_packed::DeltaValueType;
    use crate::errors::RleError;
    use crate::page::Codec;
    use crate::thrift::test_support::{Value, encoded};

    struct V2HeaderSpec {
        value_count: i32,
        null_count: i32,
        def_levels_size: i32,
        encoding: i32,
        uncompressed_size: i32,
        compressed_size: i32,
        is_compressed: bool,
        crc: Option<u32>,
    }

    fn v2_page_header(
        value_count: i32,
        uncompressed_size: i32,
        compressed_size: i32,
        is_compressed: bool,
        crc: Option<u32>,
    ) -> Vec<u8> {
        v2_encoded_page_header(&V2HeaderSpec {
            value_count,
            null_count: 0,
            def_levels_size: 0,
            encoding: 0, // PLAIN
            uncompressed_size,
            compressed_size,
            is_compressed,
            crc,
        })
    }

    fn v2_nullable_page_header(
        value_count: i32,
        null_count: i32,
        def_levels_size: i32,
        uncompressed_size: i32,
        compressed_size: i32,
        is_compressed: bool,
        crc: Option<u32>,
    ) -> Vec<u8> {
        v2_encoded_page_header(&V2HeaderSpec {
            value_count,
            null_count,
            def_levels_size,
            encoding: 0, // PLAIN
            uncompressed_size,
            compressed_size,
            is_compressed,
            crc,
        })
    }

    fn v2_encoded_page_header(spec: &V2HeaderSpec) -> Vec<u8> {
        let data_v2 = vec![
            (1, Value::I32(spec.value_count)),
            (2, Value::I32(spec.null_count)),
            (3, Value::I32(spec.value_count)),
            (4, Value::I32(spec.encoding)),
            (5, Value::I32(spec.def_levels_size)),
            (6, Value::I32(0)),
            (7, Value::Bool(spec.is_compressed)),
        ];
        let mut fields = vec![
            (1, Value::I32(3)), // DATA_PAGE_V2
            (2, Value::I32(spec.uncompressed_size)),
            (3, Value::I32(spec.compressed_size)),
        ];
        if let Some(crc) = spec.crc {
            fields.push((4, Value::I32(crc.cast_signed())));
        }
        fields.push((8, Value::Struct(data_v2)));
        encoded(&Value::Struct(fields))
    }

    fn dict_page_header(
        value_count: i32,
        uncompressed_size: i32,
        compressed_size: i32,
        encoding: i32,
        crc: Option<u32>,
    ) -> Vec<u8> {
        let dict_hdr = vec![(1, Value::I32(value_count)), (2, Value::I32(encoding))];
        let mut fields = vec![
            (1, Value::I32(2)), // DICTIONARY_PAGE
            (2, Value::I32(uncompressed_size)),
            (3, Value::I32(compressed_size)),
        ];
        if let Some(crc) = crc {
            fields.push((4, Value::I32(crc.cast_signed())));
        }
        fields.push((7, Value::Struct(dict_hdr)));
        encoded(&Value::Struct(fields))
    }

    impl ColumnReader {
        fn plan_mut(&mut self) -> &mut ChunkPlan {
            self.chunk.as_mut().unwrap()
        }

        fn set_values_decode(&mut self, values_decode: ValuesDecode) {
            let plan = self.plan_mut();
            plan.stored_form = match values_decode {
                ValuesDecode::Fixed(width) => StoredForm::Fixed(width),
                ValuesDecode::Bits => StoredForm::Bits,
                ValuesDecode::ByteArray { .. } => StoredForm::ByteArray,
                ValuesDecode::Converted(conversion) => match conversion.stored_width() {
                    Some(width) => StoredForm::Fixed(width),
                    None => StoredForm::ByteArray,
                },
            };
            plan.values_decode = values_decode;
            plan.type_encodings = match values_decode {
                ValuesDecode::ByteArray { .. }
                | ValuesDecode::Converted(
                    Conversion::DecimalFromByteArray { .. } | Conversion::DecimalFromFixed { .. },
                ) => TypeEncodings::DeltaByteArray,
                ValuesDecode::Bits
                | ValuesDecode::Fixed(_)
                | ValuesDecode::Converted(Conversion::Int96ToNanoseconds) => TypeEncodings::None,
            };
        }
    }

    fn reader_for_raw_chunk(
        chunk_len: usize,
        value_count: u64,
        codec: Option<Codec>,
    ) -> ColumnReader {
        ColumnReader {
            position: 0,
            chunk_end: chunk_len as u64,
            entry_count_left: value_count,
            chunk: Some(ChunkPlan {
                stored_form: StoredForm::Fixed(ValueWidth::new(4).unwrap()),
                values_decode: ValuesDecode::Fixed(ValueWidth::new(4).unwrap()),
                codes: None,
                type_encodings: TypeEncodings::DeltaBinaryPacked(DeltaValueType::Int32),
                compare_order: crate::column::chunk::CompareOrder::SignedInt32,
                definition_level_max: 0,
                repetition_level_max: 0,
                leaf_slot_definition_level: 0,
                codec,
            }),
            dictionary_codes: false,
            seen_data_page: false,
            row_state: RowState::Closed,
            options: ReadOptions::new(),
            limits: Limits::new(),
            dict_state: DictionaryState::None,
            page: None,
            storage: ReaderStorage::default(),
        }
    }

    #[test]
    fn v2_page_with_is_compressed_false_in_snappy_chunk_is_read_in_place() {
        let values = [10_i32, -20, 30, 40];
        let body: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let mut chunk = v2_page_header(4, 16, 16, false, None);
        chunk.extend_from_slice(&body);

        let mut reader = reader_for_raw_chunk(chunk.len(), 4, Some(Codec::Snappy));
        let mut codecs = Codecs::new();
        let mut batch = [0_u8; 16];
        let mut output = ColumnOutput::new(&mut batch);
        let progress = reader
            .read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output, 4)
            .unwrap();
        assert_eq!(
            (
                progress.row_count(),
                progress.null_count(),
                progress.stopped()
            ),
            (4, 0, Stopped::Done)
        );
        assert_eq!(batch, body.as_slice());
        assert_eq!(reader.storage.scratch, [0_u8; 0]);
    }

    #[test]
    fn row_count_overflowing_u32_is_rejected_without_panicking() {
        let mut reader = reader_for_raw_chunk(0, 0, None);
        let mut codecs = Codecs::new();
        let mut batch = [0_u8; 16];
        let mut output = ColumnOutput {
            values: &mut batch,
            offsets: None,
            validity: None,
            ancestors: &mut [],
            row_count: u32::MAX - 1,
            slot_count: u32::MAX - 1,
            null_count: 0,
            values_size: 0,
        };
        assert_eq!(
            reader.read(ChunkBytes::new(&[], 0), &mut codecs, &mut output, 2),
            Err(ReadError::RowsBeyondLimit {
                rows: u64::from(u32::MAX) + 1,
            })
        );
    }

    #[test]
    fn v2_all_valid_compressed_nested_page_decompresses_direct_and_fills_ancestors() {
        let values: Vec<u8> = [11_i32, 22, 33, 44]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let compressed = snap::raw::Encoder::new().compress_vec(&values).unwrap();
        // Repeated run of 4 copies of definition level 3 (`definition_level_max == 3`, `bit_width == 2`).
        let def_levels = [8_u8, 3];
        let uncompressed_size = i32::try_from(def_levels.len() + values.len()).unwrap();
        let compressed_size = i32::try_from(def_levels.len() + compressed.len()).unwrap();
        let mut body = Vec::new();
        body.extend_from_slice(&def_levels);
        body.extend_from_slice(&compressed);

        let mut chunk =
            v2_nullable_page_header(4, 0, 2, uncompressed_size, compressed_size, true, None);
        chunk.extend_from_slice(&body);

        let mut reader = reader_for_raw_chunk(chunk.len(), 4, Some(Codec::Snappy));
        reader.plan_mut().definition_level_max = 3;
        let mut codecs = Codecs::new();
        let mut batch = [0_u8; 16];
        let mut validity = [0_u8; 1];
        let mut ancestor_1_bitmap = [0_u8; 1];
        let mut ancestor_2_bitmap = [0_u8; 1];
        let mut ancestors = [
            AncestorOutput::validity_at(1, &mut ancestor_1_bitmap),
            AncestorOutput::validity_at(2, &mut ancestor_2_bitmap),
        ];
        {
            let mut output = ColumnOutput::new(&mut batch)
                .with_validity(&mut validity)
                .with_ancestors(&mut ancestors);
            let progress = reader
                .read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output, 4)
                .unwrap();
            assert_eq!(
                (
                    progress.row_count(),
                    progress.null_count(),
                    progress.stopped()
                ),
                (4, 0, Stopped::Done)
            );
            assert_eq!(output.ancestors()[0].null_count(), 0);
            assert_eq!(output.ancestors()[1].null_count(), 0);
        }
        assert_eq!(ancestors[0].null_count(), 0);
        assert_eq!(ancestors[1].null_count(), 0);
        assert_eq!(batch, values.as_slice());
        assert_eq!(validity, [0b0000_1111]);
        assert_eq!(ancestor_1_bitmap, [0b0000_1111]);
        assert_eq!(ancestor_2_bitmap, [0b0000_1111]);
        assert!(
            reader.storage.scratch.is_empty(),
            "direct path must not grow scratch"
        );
    }

    #[test]
    fn byte_array_32_bit_offset_cap_triggers_output_full() {
        let mut body = Vec::new();
        body.extend_from_slice(&4_u32.to_le_bytes());
        body.extend_from_slice(b"abcd");
        let mut chunk = v2_page_header(1, 8, 8, false, None);
        chunk.extend_from_slice(&body);

        let mut reader = reader_for_raw_chunk(chunk.len(), 1, None);
        reader.set_values_decode(ValuesDecode::ByteArray {
            validate_utf8: false,
        });
        let mut codecs = Codecs::new();
        let mut values = [0_u8; 16];
        let mut offsets = [0_u8; 12];
        let mut output = ColumnOutput {
            values: &mut values,
            offsets: Some(&mut offsets),
            validity: None,
            ancestors: &mut [],
            row_count: 1,
            slot_count: 1,
            null_count: 0,
            values_size: (i32::MAX as u64) - 2,
        };
        let progress = reader
            .read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output, 1)
            .unwrap();
        assert_eq!(
            progress,
            Progress {
                row_count: 0,
                null_count: 0,
                stopped: Stopped::OutputFull {
                    buffer: OutputBuffer::Values,
                    needed: 4,
                },
            }
        );
    }

    #[test]
    fn skipping_through_a_page_in_pieces_never_touches_its_body() {
        // A compressed page whose body is not valid Snappy and does not match its
        // checksum, followed by a good page.
        let garbage = [0xFF_u8; 6];
        let mut chunk = v2_page_header(4, 16, 6, true, Some(1));
        let header_size = chunk.len();
        chunk.extend_from_slice(&garbage);
        let good: Vec<u8> = [5_i32, 6]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        chunk.extend_from_slice(&v2_page_header(2, 8, 8, false, None));
        chunk.extend_from_slice(&good);

        let mut codecs = Codecs::new();
        for pieces in [&[4_u32][..], &[1, 3], &[1, 1, 2], &[3, 1]] {
            let mut reader = reader_for_raw_chunk(chunk.len(), 6, Some(Codec::Snappy));
            for &count in pieces {
                // Only the header of the page being skipped is passed.
                let skipped = reader
                    .skip(
                        ChunkBytes::new(&chunk[..header_size], 0),
                        &mut codecs,
                        count,
                    )
                    .unwrap();
                assert_eq!(
                    (skipped.row_count(), skipped.stopped()),
                    (count, Stopped::Done)
                );
            }
            assert_eq!(reader.storage.scratch, [0_u8; 0]);
            let mut batch = [0_u8; 8];
            let mut output = ColumnOutput::new(&mut batch);
            let progress = reader
                .read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output, 2)
                .unwrap();
            assert_eq!(
                (progress.row_count(), progress.stopped()),
                (2, Stopped::Done)
            );
            assert_eq!(batch, good.as_slice());
        }
    }

    #[test]
    fn an_empty_dictionary_of_very_wide_values_allocates_nothing() {
        // A `FIXED_LEN_BYTE_ARRAY` whose schema says 1 MiB a value (as it could say 4 GiB),
        // with a dictionary of no entries and a page that looks one up.
        let width = 1 << 20;
        let mut chunk = dict_page_header(0, 0, 0, 0, None);
        let data_page_offset = chunk.len() as u64;
        chunk.extend_from_slice(&v2_encoded_page_header(&V2HeaderSpec {
            value_count: 1,
            null_count: 0,
            def_levels_size: 0,
            encoding: 8, // RLE_DICTIONARY
            uncompressed_size: 1,
            compressed_size: 1,
            is_compressed: false,
            crc: None,
        }));
        chunk.push(0); // An index bit width of 0: every index is 0.
        let mut reader = reader_for_raw_chunk(chunk.len(), 1, None);
        reader.set_values_decode(ValuesDecode::Fixed(ValueWidth::new(width).unwrap()));
        let mut values = vec![0_u8; width as usize];
        let mut output = ColumnOutput::new(&mut values);
        assert_eq!(
            reader.read(
                ChunkBytes::new(&chunk, 0),
                &mut Codecs::new(),
                &mut output,
                1
            ),
            Err(ReadError::page(
                data_page_offset,
                RleError::ValueOutOfRange { value: 0, max: 0 },
            ))
        );
        assert_eq!(reader.storage.dictionary.values_capacity(), 0);
    }

    #[test]
    fn a_compressed_converted_dictionary_is_allocated_only_once_it_decompresses() {
        // A compressed dictionary of 1-byte decimals whose header claims a million
        // entries, 16 MiB once converted, over four stored bytes that are no Snappy
        // block: the read fails before the entries are allocated.
        let entry_count = 1 << 20;
        let mut chunk = dict_page_header(entry_count, entry_count, 4, 0, None);
        chunk.extend_from_slice(&[0xFF; 4]);
        // The dictionary is loaded when a data page is found after it.
        chunk.extend_from_slice(&v2_encoded_page_header(&V2HeaderSpec {
            value_count: 1,
            null_count: 0,
            def_levels_size: 0,
            encoding: 8, // RLE_DICTIONARY
            uncompressed_size: 4,
            compressed_size: 4,
            is_compressed: false,
            crc: None,
        }));
        chunk.extend_from_slice(&[12, 2, 5, 0]);
        let mut reader = reader_for_raw_chunk(chunk.len(), 1, Some(Codec::Snappy));
        reader.set_values_decode(ValuesDecode::Converted(Conversion::DecimalFromFixed {
            stored_width: ValueWidth::new(1).unwrap(),
            output: DecimalWidth::Sixteen,
        }));
        let mut values = [0_u8; 16];
        let mut output = ColumnOutput::new(&mut values);
        let read = reader.read(
            ChunkBytes::new(&chunk, 0),
            &mut Codecs::new(),
            &mut output,
            1,
        );
        assert!(
            matches!(read, Err(ReadError::Page { offset: 0, .. })),
            "{read:?}"
        );
        assert_eq!(reader.storage.dictionary.values_capacity(), 0);
    }

    #[test]
    fn a_converted_dictionary_is_allocated_only_once_its_bytes_are_at_hand() {
        // A dictionary of 1-byte decimals, each 16 bytes once converted: 4,096 entries
        // the header claims and the bytes passed do not hold.
        let entry_count = 4096;
        let header = dict_page_header(entry_count, entry_count, entry_count, 0, None);
        let mut chunk = header.clone();
        chunk.extend((0..entry_count).map(|index| u8::try_from(index % 128).unwrap()));
        chunk.extend_from_slice(&v2_encoded_page_header(&V2HeaderSpec {
            value_count: 1,
            null_count: 0,
            def_levels_size: 0,
            encoding: 8, // RLE_DICTIONARY
            uncompressed_size: 4,
            compressed_size: 4,
            is_compressed: false,
            crc: None,
        }));
        // Bit width 12, then a run of one index 5 in two bytes.
        chunk.extend_from_slice(&[12, 2, 5, 0]);
        let mut reader = reader_for_raw_chunk(chunk.len(), 1, None);
        reader.set_values_decode(ValuesDecode::Converted(Conversion::DecimalFromFixed {
            stored_width: ValueWidth::new(1).unwrap(),
            output: DecimalWidth::Sixteen,
        }));
        let mut values = [0_u8; 16];
        let mut output = ColumnOutput::new(&mut values);
        let progress = reader
            .read(
                ChunkBytes::new(&header, 0),
                &mut Codecs::new(),
                &mut output,
                1,
            )
            .unwrap();
        assert!(matches!(progress.stopped(), Stopped::MissingBytes { .. }));
        assert_eq!(reader.storage.dictionary.values_capacity(), 0);
        // Given the bytes, the entry is read converted: 5 sign-extended.
        let read = reader
            .read(
                ChunkBytes::new(&chunk, 0),
                &mut Codecs::new(),
                &mut output,
                1,
            )
            .unwrap();
        assert_eq!(read.row_count(), 1);
        assert_eq!(i128::from_le_bytes(values), 5);
    }

    #[test]
    fn lazy_load_dictionary_skips_corrupt_dictionary_when_only_plain_pages_are_read() {
        // A compressed dictionary page with garbage body and invalid CRC-32, followed by a
        // dictionary-encoded page that is skipped, followed by a PLAIN fallback page that is read.
        let mut chunk = dict_page_header(4, 16, 6, 0, Some(0xDEAD_BEEF));
        chunk.extend_from_slice(&[0xFF; 6]);
        // Dictionary-encoded page of 2 rows (will be skipped).
        chunk.extend_from_slice(&v2_encoded_page_header(&V2HeaderSpec {
            value_count: 2,
            null_count: 0,
            def_levels_size: 0,
            encoding: 8, // RLE_DICTIONARY
            uncompressed_size: 3,
            compressed_size: 3,
            is_compressed: false,
            crc: None,
        }));
        chunk.extend_from_slice(&[1, 4, 0]);
        // PLAIN fallback page of 4 i32 values.
        let expected: Vec<u8> = [10_i32, 20, 30, 40]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        chunk.extend_from_slice(&v2_page_header(4, 16, 16, false, None));
        chunk.extend_from_slice(&expected);

        let mut reader = reader_for_raw_chunk(chunk.len(), 6, Some(Codec::Snappy));
        reader.options = ReadOptions::new().with_verify_checksums(true);
        let mut codecs = Codecs::new();

        // Skip the dictionary-encoded page, then read the PLAIN fallback page.
        let skipped = reader
            .skip(ChunkBytes::new(&chunk, 0), &mut codecs, 2)
            .unwrap();
        assert_eq!((skipped.row_count(), skipped.stopped()), (2, Stopped::Done));

        let mut batch = [0_u8; 16];
        let mut output = ColumnOutput::new(&mut batch);
        let progress = reader
            .read(ChunkBytes::new(&chunk, 0), &mut codecs, &mut output, 4)
            .unwrap();
        assert_eq!(
            (progress.row_count(), progress.stopped()),
            (4, Stopped::Done)
        );
        assert_eq!(batch, expected.as_slice());
        assert_eq!(reader.storage.dictionary.values_capacity(), 0);
        assert_eq!(reader.storage.scratch, [0_u8; 0]);
        assert!(matches!(reader.dict_state, DictionaryState::Pending(_)));
    }
}
