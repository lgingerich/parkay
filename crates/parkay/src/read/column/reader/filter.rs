//! Single-column predicate filtering (`filter` and `filter_indexed`) driven by the
//! two-level [`ChunkFilter`] → [`PageFilterAction`] state machine.

use super::indexed::PageAdvance;
use super::{
    ActiveChunk, BlockBudget, COMPACT_BITMAP_BYTES, COMPACT_VARIABLE_BYTES_MAX, ColumnReader,
    DecodeContext, DictionaryUse, staged_block_rows_capped,
};
use crate::encoding::alp::AlpValueType;
use crate::encoding::delta_binary_packed::DeltaCompareOp;
use crate::encoding::{NumericCompareOp, WIDTH_EIGHT, WIDTH_FOUR};
use crate::errors::{ColumnUnsupported as Unsupported, PageError, ReadError};
use crate::index::OffsetIndex;
use crate::page::Codecs;
use crate::read::column::chunk::{ChunkPlan, ValuesLayout};
use crate::read::column::layout::ValuesDecode;
use crate::read::column::options::ReadOptions;
use crate::read::column::output::{ChunkBytes, FilterProgress, Stopped};
use crate::read::column::page::{
    DeltaByteArrayValues, DeltaLengthValues, DeltaValues, EncodedFilter, FilterContext,
    PageEncoding, SplitValues,
};
use crate::read::column::predicate::{DictionaryMatchSummary, FilterKind, PreparedPredicate};
use crate::read::column::selection::RowSelectionMut;
use crate::read::pruning::Predicate;

/// Chunk-level filter execution plan, resolved once at [`ColumnReader::filter`] start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChunkFilter {
    /// Predicate is decided without reading any encoded values.
    LevelsOnly(LevelsFilter),
    /// Predicate requires inspecting column values.
    Values(ValuesFilter),
}

/// Level-only filter modes that never inspect encoded values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LevelsFilter {
    /// Zero rows can match (e.g., `col = NaN`, `IN ()`, `IS NULL` on required column).
    AlwaysFalse,
    /// Every row matches (`IS NOT NULL` on required column); keep selection and skip pages.
    AlwaysTrue,
    /// Match null rows only via definition levels.
    IsNull,
    /// Match non-null rows only via definition levels.
    IsNotNull,
}

/// Value-level filter modes for chunks whose predicates depend on column values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ValuesFilter {
    /// Decode 256-row blocks into Arrow layout, then evaluate [`PreparedPredicate`].
    /// Used when `ReadOptions::encoded_pushdown() == false`.
    Materialized,
    /// Use encoding-native pushdown whenever the page encoding and predicate admit one,
    /// falling back to materialized block evaluation otherwise.
    Pushdown {
        /// Lazily evaluated dictionary summary shared across all dictionary pages in the
        /// chunk (`None` until the first dictionary page is reached).
        dictionary: Option<DictionaryMatchSummary>,
    },
}

/// Per-page filter action, resolved once when a data page begins.
#[derive(Debug, Clone, Copy)]
enum PageFilterAction<'a> {
    /// Skip the page without fetching, checksumming, or decompressing its body.
    Skip { clear_selection: bool },
    /// Evaluate definition levels only (V2 raw-level fast path when unprepared).
    LevelsOnly { is_null: bool },
    /// Evaluate directly on the page's values cursor via encoded pushdown.
    EncodedPushdown(EncodedFilter<'a>),
    /// Decode 256-row blocks into Arrow layout, then evaluate [`PreparedPredicate`].
    Materialized,
}

impl ChunkFilter {
    /// Resolves the chunk-level filter plan once from `(prepared, plan, options)`.
    #[inline]
    const fn new(prepared: &PreparedPredicate<'_>, plan: ChunkPlan, options: ReadOptions) -> Self {
        match prepared.kind() {
            FilterKind::AlwaysFalse => Self::LevelsOnly(LevelsFilter::AlwaysFalse),
            FilterKind::IsNull => Self::LevelsOnly(LevelsFilter::IsNull),
            FilterKind::IsNotNull => {
                if plan.leaf_nullable() {
                    Self::LevelsOnly(LevelsFilter::IsNotNull)
                } else {
                    Self::LevelsOnly(LevelsFilter::AlwaysTrue)
                }
            }
            FilterKind::Boolean(_) | FilterKind::Values => {
                if options.encoded_pushdown() {
                    Self::Values(ValuesFilter::Pushdown { dictionary: None })
                } else {
                    Self::Values(ValuesFilter::Materialized)
                }
            }
        }
    }
}

impl ColumnReader {
    /// Evaluates `predicate` over the rows currently selected (`1`) in `selection`,
    /// combining the result into `selection` in place with bitwise AND.
    ///
    /// Supports multi-column filter chaining: pages whose incoming selection bits are all
    /// `0` are skipped without fetching, checksumming, or decompressing their bodies.
    /// `IsNull` / `IsNotNull` predicates evaluate from definition levels without decoding
    /// values; when [`ReadOptions::encoded_pushdown`] is enabled (the default), encodings
    /// whose static capabilities cover `predicate` evaluate directly on encoded data
    /// (dictionary bitsets/single-code checks, `RLE` `BOOLEAN` runs, `ALP` vectors,
    /// zero-copy `PLAIN` values, `DELTA_BINARY_PACKED` miniblocks, `BYTE_STREAM_SPLIT`
    /// byte planes, zero-copy `DELTA_LENGTH_BYTE_ARRAY` slices, and in-place
    /// `DELTA_BYTE_ARRAY` prefix-rebuilt values).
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
    /// Returns [`ReadError::OffsetIndexOutOfChunk`] if any [`PageLocation`](crate::index::PageLocation)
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
        self.filter_inner(
            bytes,
            codecs,
            predicate,
            selection,
            Some((offset_index, row_group_row_count)),
        )
    }

    /// Canonical implementation shared by [`filter`](Self::filter) and
    /// [`filter_indexed`](Self::filter_indexed).
    fn filter_inner(
        &mut self,
        bytes: ChunkBytes<'_>,
        codecs: &mut Codecs,
        predicate: &Predicate<'_>,
        selection: &mut RowSelectionMut<'_>,
        offset_index: Option<(&OffsetIndex, u64)>,
    ) -> Result<FilterProgress, ReadError> {
        let Some(active) = &mut self.active else {
            return Ok(FilterProgress::stopped_at(if selection.is_empty() {
                None
            } else {
                Some(Stopped::ChunkEnd)
            }));
        };
        let mut indexed = offset_index
            .map(|(index, row_group_row_count)| active.indexed_pages(index, row_group_row_count))
            .transpose()?;
        let plan = active.chunk;
        if plan.repeated() {
            return Err(ReadError::Unsupported(Unsupported::RepeatedFilter));
        }
        if active.dictionary.is_codes() {
            return Err(ReadError::Unsupported(Unsupported::DictionaryCodesFilter));
        }
        let prepared = PreparedPredicate::new(
            predicate,
            plan.compare_order,
            plan.stored_form,
            plan.leaf_nullable(),
            active.options.float_order(),
            &mut self.storage.in_scratch,
        )?;
        let mut chunk_filter = ChunkFilter::new(&prepared, plan, active.options);
        let mut ctx = DecodeContext {
            bytes,
            codecs,
            storage: &mut self.storage,
        };

        let total_rows = selection.row_count();
        let mut consumed = 0_u32;

        // Bounded: every pass consumes at least one row, starts a page, or leaves the loop.
        let stopped = loop {
            let selection_left = total_rows - consumed;
            if selection_left == 0 {
                break None;
            }
            if active.page.is_none() {
                match active.advance_to_page_or_skip(
                    ctx.bytes,
                    plan,
                    &mut ctx.storage.page,
                    indexed.as_mut(),
                    selection_left,
                    |n| !selection.any_selected_in(consumed, n),
                )? {
                    PageAdvance::Loaded => {}
                    PageAdvance::Skipped(rows) => {
                        consumed += rows;
                        continue;
                    }
                    PageAdvance::Stop(stop) => break Some(stop),
                }
            }
            let page_rows = active
                .page
                .as_ref()
                .map_or(0, |c| c.page.entries_left())
                .min(selection_left);
            let Some(mut page_sel) = selection.slice_mut(consumed, page_rows) else {
                debug_assert!(false, "page_rows within selection bounds");
                break None;
            };
            let (done, stop) =
                active.eval_active_page(&mut ctx, &prepared, &mut chunk_filter, &mut page_sel)?;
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
}

impl ActiveChunk {
    /// Resolves the [`PageFilterAction`] for `self.page` once and executes it, returning
    /// `(rows_consumed, stop)`.
    fn eval_active_page(
        &mut self,
        ctx: &mut DecodeContext<'_>,
        prepared: &PreparedPredicate<'_>,
        chunk_filter: &mut ChunkFilter,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(u32, Option<Stopped>), ReadError> {
        let plan = self.chunk.for_filter();
        let page_rows = selection.row_count();
        let has_selected_rows = selection.any_selected_in(0, page_rows);
        let Some(page_encoding) = self.page.as_ref().map(|c| c.page.encoding()) else {
            return Ok((0, None));
        };

        let action = match self.resolve_page_filter_action(
            ctx,
            plan,
            prepared,
            chunk_filter,
            page_encoding,
            has_selected_rows,
        )? {
            Ok(action) => action,
            Err(stop) => return Ok((0, Some(stop))),
        };

        match action {
            PageFilterAction::Skip { clear_selection } => {
                if clear_selection {
                    selection.fill(false);
                }
                self.skip_active_page_rows(page_rows);
                Ok((page_rows, None))
            }
            PageFilterAction::LevelsOnly { is_null } => {
                let stop = self.eval_page_nullness(ctx, is_null, selection)?;
                let done = if stop.is_none() { page_rows } else { 0 };
                Ok((done, stop))
            }
            PageFilterAction::EncodedPushdown(filter) => {
                let Some(current) = &mut self.page else {
                    return Ok((0, None));
                };
                let page = &mut current.page;
                let context = FilterContext {
                    filter,
                    dict_match_bits: &ctx.storage.dict_match_bits,
                    predicate: prepared,
                    in_scratch: &ctx.storage.in_scratch,
                    #[cfg(feature = "frse")]
                    frse_in_needles: &[],
                };
                let mut buffers = ctx.storage.page.buffers(ctx.codecs);
                let stop = page.eval_encoded(
                    ctx.bytes,
                    plan,
                    &mut buffers,
                    context,
                    selection,
                    &mut ctx.storage.compact_scratch.validity,
                )?;
                if page.entries_left() == 0 {
                    self.clear_page();
                }
                let done = if stop.is_none() { page_rows } else { 0 };
                Ok((done, stop))
            }
            PageFilterAction::Materialized => self.eval_page_materialized(ctx, prepared, selection),
        }
    }

    /// Resolves the [`PageFilterAction`] for the current page, lazily loading and
    /// evaluating the chunk dictionary once if needed for a dictionary-encoded page.
    fn resolve_page_filter_action<'a>(
        &mut self,
        ctx: &mut DecodeContext<'_>,
        plan: ChunkPlan,
        prepared: &PreparedPredicate<'a>,
        chunk_filter: &mut ChunkFilter,
        page_encoding: PageEncoding,
        has_selected_rows: bool,
    ) -> Result<Result<PageFilterAction<'a>, Stopped>, ReadError> {
        if !has_selected_rows {
            return Ok(Ok(PageFilterAction::Skip {
                clear_selection: false,
            }));
        }
        match chunk_filter {
            ChunkFilter::LevelsOnly(LevelsFilter::AlwaysFalse) => Ok(Ok(PageFilterAction::Skip {
                clear_selection: true,
            })),
            ChunkFilter::LevelsOnly(LevelsFilter::AlwaysTrue) => Ok(Ok(PageFilterAction::Skip {
                clear_selection: false,
            })),
            ChunkFilter::LevelsOnly(LevelsFilter::IsNull) => {
                Ok(Ok(PageFilterAction::LevelsOnly { is_null: true }))
            }
            ChunkFilter::LevelsOnly(LevelsFilter::IsNotNull) => {
                Ok(Ok(PageFilterAction::LevelsOnly { is_null: false }))
            }
            ChunkFilter::Values(ValuesFilter::Materialized) => {
                Ok(Ok(PageFilterAction::Materialized))
            }
            ChunkFilter::Values(ValuesFilter::Pushdown { dictionary }) => match page_encoding {
                PageEncoding::Dictionary(_) => {
                    self.resolve_dictionary_page_action(ctx, plan, prepared, dictionary)
                }
                other => Ok(Ok(resolve_non_dictionary_filter(other, plan, prepared)
                    .map_or(
                        PageFilterAction::Materialized,
                        PageFilterAction::EncodedPushdown,
                    ))),
            },
        }
    }

    /// Lazily loads and evaluates the chunk dictionary once, returning the per-page action
    /// for a dictionary-encoded data page.
    fn resolve_dictionary_page_action<'a>(
        &mut self,
        ctx: &mut DecodeContext<'_>,
        plan: ChunkPlan,
        prepared: &PreparedPredicate<'a>,
        dictionary: &mut Option<DictionaryMatchSummary>,
    ) -> Result<Result<PageFilterAction<'a>, Stopped>, ReadError> {
        let summary = if let Some(summary) = *dictionary {
            summary
        } else {
            if let Some(stop) = self.ensure_dictionary_ready(ctx, plan, DictionaryUse::Read)? {
                return Ok(Err(stop));
            }
            let summary = prepared.eval_dictionary(
                &ctx.storage.page.dictionary,
                plan.stored_form,
                &ctx.storage.in_scratch,
                &mut ctx.storage.dict_match_bits,
            );
            *dictionary = Some(summary);
            summary
        };
        Ok(Ok(match summary {
            DictionaryMatchSummary::AllFalse => PageFilterAction::Skip {
                clear_selection: true,
            },
            DictionaryMatchSummary::AllTrue => {
                if plan.leaf_nullable() {
                    PageFilterAction::LevelsOnly { is_null: false }
                } else {
                    PageFilterAction::Skip {
                        clear_selection: false,
                    }
                }
            }
            DictionaryMatchSummary::SingleCode { code } => {
                PageFilterAction::EncodedPushdown(EncodedFilter::DictionarySingleCode { code })
            }
            DictionaryMatchSummary::Bitset => {
                PageFilterAction::EncodedPushdown(EncodedFilter::DictionaryBitset)
            }
        }))
    }

    /// Evaluates `IsNull` / `IsNotNull` over `selection.row_count()` rows of `self.page`
    /// from definition levels alone, dropping `self.page` when exhausted.
    fn eval_page_nullness(
        &mut self,
        ctx: &mut DecodeContext<'_>,
        is_null: bool,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<Option<Stopped>, ReadError> {
        let plan = self.chunk.for_filter();
        // Whole-page nullness filtering finishes and drops `self.page`, so `scratch` is
        // never held past this call and the dictionary never needs to be loaded. Only a
        // partial-page nullness filter that leaves `self.page` prepared in `scratch`
        // needs any pending dictionary loaded first to preserve `load_dictionary`'s
        // scratch invariant.
        let partial_page = self
            .page
            .as_ref()
            .is_some_and(|c| selection.row_count() < c.page.entries_left());
        if partial_page
            && let Some(stop) = self.ensure_dictionary_ready(ctx, plan, DictionaryUse::Read)?
        {
            return Ok(Some(stop));
        }
        let Some(current) = &mut self.page else {
            return Ok(None);
        };
        let page = &mut current.page;
        let mut buffers = ctx.storage.page.buffers(ctx.codecs);
        let stop = page.eval_nullness(
            ctx.bytes,
            plan,
            &mut buffers,
            is_null,
            selection,
            &mut ctx.storage.compact_scratch.validity,
        )?;
        if page.entries_left() == 0 {
            self.clear_page();
        }
        Ok(stop)
    }

    /// Canonical 256-row materialized block decode + predicate evaluation.
    fn eval_page_materialized(
        &mut self,
        ctx: &mut DecodeContext<'_>,
        prepared: &PreparedPredicate<'_>,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(u32, Option<Stopped>), ReadError> {
        let plan = self.chunk.for_filter();
        if self.page.as_ref().is_some_and(|c| c.page.uses_dictionary())
            && let Some(stop) = self.ensure_dictionary_ready(ctx, plan, DictionaryUse::Read)?
        {
            return Ok((0, Some(stop)));
        }
        let page_size_max = self.limits.page_size_max();
        let max_block_rows = staged_block_rows_capped(plan.values_layout(), page_size_max);
        let page_rows = selection.row_count();
        let mut done = 0_u32;
        while done < page_rows {
            let block_rows = (page_rows - done).min(max_block_rows);
            if !selection.any_selected_in(done, block_rows) {
                self.skip_active_page_rows(block_rows);
                done += block_rows;
                continue;
            }
            let Some(current) = &mut self.page else {
                return Ok((done, None));
            };
            let page = &mut current.page;
            check_staged_fixed_limit(plan, block_rows, page_size_max, page.page_offset())?;
            let budget = BlockBudget {
                rows: block_rows,
                variable_values_room: COMPACT_VARIABLE_BYTES_MAX.min(page_size_max as usize),
            };
            let mut step = match ctx.storage.stage_compact_block(
                page,
                ctx.bytes,
                plan,
                ctx.codecs,
                &[],
                budget,
            )? {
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
                step = match ctx.storage.stage_compact_block(
                    page,
                    ctx.bytes,
                    plan,
                    ctx.codecs,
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
                    &ctx.storage.compact_scratch.values,
                    &ctx.storage.compact_scratch.offsets,
                    step.slots,
                    plan.stored_form,
                    &ctx.storage.in_scratch,
                    &mut match_mask,
                );
                if step.values < step.slots {
                    let byte_count = (step.slots as usize).div_ceil(8);
                    for i in 0..byte_count {
                        match_mask[i] &= ctx.storage.compact_scratch.validity[i];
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

/// Rejects a fixed-width materialized filter staging block whose byte size exceeds
/// `page_size_max` before any scratch buffer is resized.
#[inline]
fn check_staged_fixed_limit(
    plan: ChunkPlan,
    block_rows: u32,
    page_size_max: u32,
    page_offset: u64,
) -> Result<(), ReadError> {
    if let ValuesLayout::Fixed { value_size } = plan.values_layout() {
        let staged_bytes = u64::from(block_rows) * u64::from(value_size);
        if staged_bytes > u64::from(page_size_max) {
            return Err(ReadError::page(
                page_offset,
                PageError::PageTooLarge {
                    size: staged_bytes,
                    limit: page_size_max,
                },
            ));
        }
    }
    Ok(())
}

/// Resolves a typed [`EncodedFilter`] for a non-dictionary data page, or `None` when the
/// page should route to [`PageFilterAction::Materialized`].
fn resolve_non_dictionary_filter<'a>(
    page_encoding: PageEncoding,
    plan: ChunkPlan,
    prepared: &PreparedPredicate<'a>,
) -> Option<EncodedFilter<'a>> {
    match page_encoding {
        PageEncoding::RleBoolean => match prepared.kind() {
            FilterKind::Boolean(target) => Some(EncodedFilter::RleBoolean(target)),
            _ => None,
        },
        PageEncoding::Alp(AlpValueType::Float) => match prepared.as_numeric_compare_op() {
            Some(NumericCompareOp::Float(op)) => Some(EncodedFilter::AlpFloat {
                op,
                total_order: false,
            }),
            Some(NumericCompareOp::FloatTotal(op)) => Some(EncodedFilter::AlpFloat {
                op,
                total_order: true,
            }),
            _ => None,
        },
        PageEncoding::Alp(AlpValueType::Double) => match prepared.as_numeric_compare_op() {
            Some(NumericCompareOp::Double(op)) => Some(EncodedFilter::AlpDouble {
                op,
                total_order: false,
            }),
            Some(NumericCompareOp::DoubleTotal(op)) => Some(EncodedFilter::AlpDouble {
                op,
                total_order: true,
            }),
            _ => None,
        },
        PageEncoding::Plain => match plan.values_decode {
            ValuesDecode::Fixed(value_width) => Some(EncodedFilter::PlainFixed(value_width)),
            ValuesDecode::Bits => match prepared.kind() {
                FilterKind::Boolean(target) => Some(EncodedFilter::PlainBits(target)),
                _ => None,
            },
            ValuesDecode::ByteArray {
                validate_utf8: false,
                ..
            } => prepared.as_bytes_predicate().map(EncodedFilter::Bytes),
            ValuesDecode::Converted(_)
            | ValuesDecode::ByteArray {
                validate_utf8: true,
                ..
            } => None,
        },
        PageEncoding::DeltaBinaryPacked(values) => match (values, prepared.as_numeric_compare_op())
        {
            (DeltaValues::Int32, Some(NumericCompareOp::Int32(op))) => {
                Some(EncodedFilter::Delta(DeltaCompareOp::Int32(op)))
            }
            (DeltaValues::Int32, Some(NumericCompareOp::UInt32(op))) => {
                Some(EncodedFilter::Delta(DeltaCompareOp::UInt32(op)))
            }
            (DeltaValues::Int64, Some(NumericCompareOp::Int64(op))) => {
                Some(EncodedFilter::Delta(DeltaCompareOp::Int64(op)))
            }
            (DeltaValues::Int64, Some(NumericCompareOp::UInt64(op))) => {
                Some(EncodedFilter::Delta(DeltaCompareOp::UInt64(op)))
            }
            _ => None,
        },
        PageEncoding::ByteStreamSplit(values) => match (values, prepared.as_numeric_compare_op()) {
            (
                SplitValues::AsStored(WIDTH_FOUR),
                Some(
                    op @ (NumericCompareOp::Float(_)
                    | NumericCompareOp::FloatTotal(_)
                    | NumericCompareOp::Int32(_)
                    | NumericCompareOp::UInt32(_)),
                ),
            )
            | (
                SplitValues::AsStored(WIDTH_EIGHT),
                Some(
                    op @ (NumericCompareOp::Double(_)
                    | NumericCompareOp::DoubleTotal(_)
                    | NumericCompareOp::Int64(_)
                    | NumericCompareOp::UInt64(_)),
                ),
            ) => Some(EncodedFilter::ByteStreamSplit(op)),
            _ => None,
        },
        PageEncoding::DeltaLengthByteArray(DeltaLengthValues::ByteArray {
            validate_utf8: false,
        })
        | PageEncoding::DeltaByteArray(
            DeltaByteArrayValues::ByteArray {
                validate_utf8: false,
            }
            | DeltaByteArrayValues::Fixed(_),
        ) => prepared.as_bytes_predicate().map(EncodedFilter::Bytes),
        #[cfg(feature = "frse")]
        PageEncoding::Frse { validate_utf8 } if !validate_utf8 => prepared
            .as_bytes_predicate()
            .filter(|pred| pred.supports_frse_pushdown())
            .map(EncodedFilter::Bytes),
        #[cfg(feature = "frse")]
        PageEncoding::Frse { .. } => None,
        PageEncoding::Dictionary(_)
        | PageEncoding::DeltaLengthByteArray(_)
        | PageEncoding::DeltaByteArray(_) => None,
    }
}
