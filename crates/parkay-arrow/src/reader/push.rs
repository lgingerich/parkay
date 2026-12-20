//! Sans-I/O push-driven Parquet-to-Arrow decoder ([`ParquetPushDecoder`]).
//!
//! [`ParquetPushDecoderBuilder`] and [`ParquetPushDecoder`] expose the full `parkay-arrow`
//! read pipeline—4-stage predicate pushdown (statistics, Bloom filters, page indexes,
//! late materialization), bounded streaming two-phase deferred filtering, cross-row-group
//! buffer reuse, virtual row/row-group index columns, and [`ArrowReaderMetrics`]—without
//! owning any I/O trait, async runtime, or scheduler.
//!
//! Callers drive execution by alternating [`ParquetPushDecoder::step`] and
//! [`ParquetPushDecoder::feed`]:
//! - [`ReadStep::NeedBytes(ranges)`] asks the caller to fetch exact byte ranges in order
//!   (using any sync reader, async object store, `io_uring`, or morsel scheduler) and
//!   deliver the matching [`Bytes`] via [`ParquetPushDecoder::feed`].
//! - [`ReadStep::Batch(batch)`] delivers the next Arrow [`RecordBatch`].
//! - [`ReadStep::Finished`] indicates all selected rows have been emitted.

use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use bytes::Bytes;
use parkay::metadata::{Metadata, Schema as ParquetSchema};
use parkay::pruning::OffsetIndex;

use super::{ArrowReaderMetrics, ParquetFile, RowGroupMorsel, common};
use crate::ArrowError;
use crate::decoder::{DeferredSpan, RowGroupDecoder};
use crate::filter::pipeline::{FilterStep, PendingFilter, RowGroupFilterPlan};
use crate::filter::{BatchPredicate, DynamicRowFilter, RowFilter};
use crate::schema::{ArrowSchemaPlan, Projection};

/// Outcome of advancing a [`ParquetPushDecoder`] by one step.
#[derive(Debug)]
pub enum ReadStep {
    /// The decoder requires these non-empty byte ranges (`start..end`) to continue.
    ///
    /// Fetch the exact ranges in order and pass the resulting [`Bytes`] buffers to
    /// [`ParquetPushDecoder::feed`] before calling [`ParquetPushDecoder::step`] again.
    NeedBytes(Vec<Range<u64>>),
    /// A decoded Arrow [`RecordBatch`] ready for consumption.
    Batch(RecordBatch),
    /// All selected row groups and rows have been exhausted.
    Finished,
}

/// Builder configuring a sans-I/O [`ParquetPushDecoder`].
pub struct ParquetPushDecoderBuilder {
    file_len: u64,
    state: common::ReaderBuilderState,
}

impl std::fmt::Debug for ParquetPushDecoderBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut ds = f.debug_struct("ParquetPushDecoderBuilder");
        ds.field("file_len", &self.file_len);
        self.state.fmt_debug_fields(&mut ds);
        ds.finish_non_exhaustive()
    }
}

impl ParquetPushDecoderBuilder {
    /// Creates a sans-I/O decoder builder from an already-opened [`ParquetFile`] and its
    /// total length in bytes (`file_len`).
    #[must_use]
    pub fn from_file(file: ParquetFile, file_len: u64) -> Self {
        Self {
            file_len,
            state: common::ReaderBuilderState::from_file(file),
        }
    }

    /// Sets the maximum number of rows per emitted [`RecordBatch`] (default: `8192`).
    ///
    /// Must be at least `1`; [`Self::build`] returns [`ArrowError::InvalidBatchSize`] if
    /// set to `0`.
    #[must_use]
    pub const fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.state.batch_size = batch_size;
        self
    }

    /// Overrides whether Parquet page CRC-32 checksums are verified when present.
    #[must_use]
    pub const fn with_verify_checksums(mut self, verify: bool) -> Self {
        self.state.read_options = self.state.read_options.with_verify_checksums(verify);
        self
    }

    /// Overrides whether encoded pushdown is enabled during filtering and selective reads.
    #[must_use]
    pub const fn with_encoded_pushdown(mut self, encoded_pushdown: bool) -> Self {
        self.state.read_options = self
            .state
            .read_options
            .with_encoded_pushdown(encoded_pushdown);
        self
    }

    /// Skips the first `offset` output rows (after any attached filters).
    #[must_use]
    pub const fn with_offset(mut self, offset: usize) -> Self {
        self.state.offset = offset;
        self
    }

    /// Stops after emitting at most `limit` output rows (after any [`Self::with_offset`]
    /// and attached filters).
    #[must_use]
    pub const fn with_limit(mut self, limit: usize) -> Self {
        self.state.limit = Some(limit);
        self
    }

    /// Applies a column [`Projection`], updating [`Self::arrow_schema`] immediately.
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::InvalidProjection`] if the projection is invalid.
    pub fn with_projection(mut self, projection: &Projection) -> Result<Self, ArrowError> {
        self.state.apply_projection(projection)?;
        Ok(self)
    }

    /// Restricts reading to the specified row group indices (in the given order).
    ///
    /// Supersedes any previous [`Self::with_row_groups`] or [`Self::with_morsels`] call.
    #[must_use]
    pub fn with_row_groups(mut self, row_groups: impl IntoIterator<Item = u32>) -> Self {
        self.state.set_row_groups(row_groups);
        self
    }

    /// Restricts reading to the specified sub-row-group [`RowGroupMorsel`]s (in the given
    /// order).
    ///
    /// Supersedes any previous [`Self::with_row_groups`] or [`Self::with_morsels`] call.
    #[must_use]
    pub fn with_morsels(mut self, morsels: impl IntoIterator<Item = RowGroupMorsel>) -> Self {
        self.state.set_morsels(morsels);
        self
    }

    /// Attaches a [`RowFilter`] enabling row-group statistics pruning, Bloom-filter
    /// pruning, page-index pruning, and late-materialization row-level filtering.
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::InvalidFilter`] if any filter references an unknown or
    /// repeated column.
    pub fn with_filter(mut self, filter: &RowFilter) -> Result<Self, ArrowError> {
        self.state.set_filter(filter)?;
        Ok(self)
    }

    /// Attaches a [`DynamicRowFilter`] queried before each row group.
    #[must_use]
    pub fn with_dynamic_filter(mut self, filter: Arc<dyn DynamicRowFilter>) -> Self {
        self.state.dynamic_filter = Some(filter);
        self
    }

    /// Appends an arbitrary [`BatchPredicate`] evaluated during late-materialization
    /// filtering on the active projected [`Self::arrow_schema`].
    #[must_use]
    pub fn add_batch_predicate(mut self, predicate: Arc<dyn BatchPredicate>) -> Self {
        self.state.batch_predicates.push(predicate);
        self
    }

    /// Attaches a shared [`ArrowReaderMetrics`] collector to record row-group/page pruning,
    /// pushdown row counts, and bytes fed.
    #[must_use]
    pub fn with_metrics(mut self, metrics: Arc<ArrowReaderMetrics>) -> Self {
        self.state.set_metrics(metrics);
        self
    }

    /// Appends a virtual non-null `Int64` column reporting each surviving row's 0-based
    /// file-wide row index (`0..file_rows`).
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::InvalidProjection`] if `name` collides with an existing field.
    pub fn with_row_index_column(mut self, name: impl Into<String>) -> Result<Self, ArrowError> {
        self.state.apply_row_index_column(name)?;
        Ok(self)
    }

    /// Appends a virtual non-null `Int32` column reporting each surviving row's 0-based
    /// Parquet row group index (`0..row_group_count`).
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::InvalidProjection`] if `name` collides with an existing field.
    pub fn with_row_group_index_column(
        mut self,
        name: impl Into<String>,
    ) -> Result<Self, ArrowError> {
        self.state.apply_row_group_index_column(name)?;
        Ok(self)
    }

    /// The resolved Arrow [`SchemaRef`] (reflecting any projection already applied).
    #[must_use]
    pub fn arrow_schema(&self) -> &SchemaRef {
        self.state.arrow_schema()
    }

    /// The opened Parquet [`Metadata`].
    #[must_use]
    pub fn metadata(&self) -> &Metadata {
        &self.state.metadata
    }

    /// The opened Parquet [`ParquetSchema`].
    #[must_use]
    pub fn parquet_schema(&self) -> &ParquetSchema {
        &self.state.parquet_schema
    }

    /// Shared [`Arc`] handle to the opened Parquet [`ParquetSchema`].
    #[must_use]
    pub const fn parquet_schema_arc(&self) -> &Arc<ParquetSchema> {
        &self.state.parquet_schema
    }

    /// The compiled [`ArrowSchemaPlan`].
    #[must_use]
    pub fn plan(&self) -> &ArrowSchemaPlan {
        self.state.resolved_plan()
    }

    /// Returns the top-level Arrow field index matching `arrow_field_name`.
    #[must_use]
    pub fn field_index(&self, arrow_field_name: &str) -> Option<usize> {
        self.state.field_index(arrow_field_name)
    }

    /// Returns the Parquet leaf column index for a top-level scalar Arrow field named
    /// `arrow_field_name`.
    #[must_use]
    pub fn flat_leaf_column(&self, arrow_field_name: &str) -> Option<u32> {
        self.state.plan.flat_leaf_column(arrow_field_name)
    }

    /// Returns the underlying value [`arrow_schema::DataType`] for a top-level scalar
    /// Arrow field named `arrow_field_name`.
    #[must_use]
    pub fn flat_leaf_value_type(&self, arrow_field_name: &str) -> Option<&arrow_schema::DataType> {
        self.state.flat_leaf_value_type(arrow_field_name)
    }

    /// Builds a sans-I/O [`ParquetPushDecoder`].
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::InvalidBatchSize`] if `batch_size` is `0`,
    /// [`ArrowError::InvalidRowGroup`] if any requested row group index is out of range,
    /// [`ArrowError::InvalidRowSelection`] if any [`RowGroupMorsel`] row range is invalid,
    /// or [`ArrowError::InvalidFilter`] if any attached [`BatchPredicate`] is invalid for
    /// the final projection.
    pub fn build(self) -> Result<ParquetPushDecoder, ArrowError> {
        let scan = self.state.into_scan_state()?;
        let window = scan.window;
        let state = if window.is_exhausted() {
            PushState::Done
        } else {
            PushState::Idle
        };
        Ok(ParquetPushDecoder {
            file_len: self.file_len,
            scan,
            window,
            state,
        })
    }
}

struct DeferredContinuation {
    filter_fetched: common::FetchedChunks,
    prefetched_chunks: HashMap<u32, Vec<(u64, Bytes)>>,
}

/// Maps non-empty byte ranges emitted to the caller back onto the original range slots
/// (zero-length slots are satisfied locally with empty [`Bytes`] without requesting I/O).
struct RangeSlots {
    total_slots: usize,
    non_empty_indices: Vec<usize>,
    expected_ranges: Vec<Range<u64>>,
}

impl RangeSlots {
    fn from_ranges(ranges: &[Range<u64>]) -> Self {
        let mut non_empty_indices = Vec::with_capacity(ranges.len());
        let mut expected_ranges = Vec::with_capacity(ranges.len());
        for (idx, range) in ranges.iter().enumerate() {
            if range.start < range.end {
                non_empty_indices.push(idx);
                expected_ranges.push(range.clone());
            }
        }
        Self {
            total_slots: ranges.len(),
            non_empty_indices,
            expected_ranges,
        }
    }

    fn expand(&self, buffers: Vec<Bytes>) -> Vec<Bytes> {
        debug_assert_eq!(buffers.len(), self.non_empty_indices.len());
        if self.non_empty_indices.len() == self.total_slots {
            return buffers;
        }
        let mut out = vec![Bytes::new(); self.total_slots];
        for (orig_idx, bytes) in self.non_empty_indices.iter().copied().zip(buffers) {
            out[orig_idx] = bytes;
        }
        out
    }
}

struct PendingIo {
    slots: RangeSlots,
    kind: PendingIoKind,
}

enum PendingIoKind {
    Filter {
        rg_idx: u32,
        pending: PendingFilter,
    },
    DirectOffsetIndexes {
        rg_idx: u32,
        decoder: RowGroupDecoder,
        offset_indexes: HashMap<u32, OffsetIndex>,
        prefetched_chunks: HashMap<u32, Vec<(u64, Bytes)>>,
        fetch_cols: Vec<u32>,
    },
    DirectChunks {
        decoder: RowGroupDecoder,
        chunks: HashMap<u32, Vec<(u64, Bytes)>>,
        to_fetch: Vec<(u32, Range<u64>)>,
    },
    DeferredFilterOffsetIndexes {
        rg_idx: u32,
        decoder: RowGroupDecoder,
        filter_cols: Vec<u32>,
        offset_indexes: HashMap<u32, OffsetIndex>,
        prefetched_chunks: HashMap<u32, Vec<(u64, Bytes)>>,
        fetch_cols: Vec<u32>,
    },
    DeferredFilterChunks {
        rg_idx: u32,
        decoder: RowGroupDecoder,
        offset_indexes: HashMap<u32, OffsetIndex>,
        prefetched_chunks: HashMap<u32, Vec<(u64, Bytes)>>,
        chunks: HashMap<u32, Vec<(u64, Bytes)>>,
        to_fetch: Vec<(u32, Range<u64>)>,
    },
    DeferredPayloadOffsetIndexes {
        rg_idx: u32,
        decoder: RowGroupDecoder,
        filter_fetched: common::FetchedChunks,
        prefetched_chunks: HashMap<u32, Vec<(u64, Bytes)>>,
        offset_indexes: HashMap<u32, OffsetIndex>,
        spans: Vec<DeferredSpan>,
        exhausted: bool,
        fetch_cols: Vec<u32>,
    },
    DeferredPayloadChunks {
        rg_idx: u32,
        decoder: RowGroupDecoder,
        filter_fetched: common::FetchedChunks,
        prefetched_chunks: HashMap<u32, Vec<(u64, Bytes)>>,
        spans: Vec<DeferredSpan>,
        exhausted: bool,
        chunks: HashMap<u32, Vec<(u64, Bytes)>>,
        to_fetch: Vec<(u32, Range<u64>)>,
    },
}

enum PushState {
    Idle,
    EmitFilterStep {
        rg_idx: u32,
        step: FilterStep,
    },
    FilterReady {
        rg_idx: u32,
        filter_plan: RowGroupFilterPlan,
    },
    PrepareDirectChunks {
        decoder: RowGroupDecoder,
        prefetched_chunks: HashMap<u32, Vec<(u64, Bytes)>>,
    },
    PrepareDeferredFilterChunks {
        rg_idx: u32,
        decoder: RowGroupDecoder,
        filter_cols: Vec<u32>,
        offset_indexes: HashMap<u32, OffsetIndex>,
        prefetched_chunks: HashMap<u32, Vec<(u64, Bytes)>>,
    },
    CollectDeferredChunk {
        rg_idx: u32,
        decoder: RowGroupDecoder,
        filter_fetched: common::FetchedChunks,
        prefetched_chunks: HashMap<u32, Vec<(u64, Bytes)>>,
        offset_indexes: Option<HashMap<u32, OffsetIndex>>,
        prev_payload: Option<common::FetchedChunks>,
    },
    PrepareDeferredPayloadChunks {
        rg_idx: u32,
        decoder: RowGroupDecoder,
        filter_fetched: common::FetchedChunks,
        prefetched_chunks: HashMap<u32, Vec<(u64, Bytes)>>,
        prev_payload: Option<common::FetchedChunks>,
        spans: Vec<DeferredSpan>,
        exhausted: bool,
    },
    DecodingDirect {
        decoder: RowGroupDecoder,
        fetched: common::FetchedChunks,
    },
    DecodingDeferred {
        rg_idx: u32,
        decoder: RowGroupDecoder,
        fetched: common::FetchedChunks,
        spans: VecDeque<DeferredSpan>,
        continuation: Option<DeferredContinuation>,
    },
    AwaitingBytes(Box<PendingIo>),
    Done,
}

impl PushState {
    const fn label(&self) -> &'static str {
        match self {
            Self::Idle => "Idle",
            Self::EmitFilterStep { .. } => "EmitFilterStep",
            Self::FilterReady { .. } => "FilterReady",
            Self::PrepareDirectChunks { .. } => "PrepareDirectChunks",
            Self::PrepareDeferredFilterChunks { .. } => "PrepareDeferredFilterChunks",
            Self::CollectDeferredChunk { .. } => "CollectDeferredChunk",
            Self::PrepareDeferredPayloadChunks { .. } => "PrepareDeferredPayloadChunks",
            Self::DecodingDirect { .. } => "DecodingDirect",
            Self::DecodingDeferred { .. } => "DecodingDeferred",
            Self::AwaitingBytes(_) => "AwaitingBytes",
            Self::Done => "Done",
        }
    }
}

/// Sans-I/O push-driven Parquet-to-Arrow decoder.
///
/// Drive execution in a loop by calling [`Self::step`], fetching any requested byte
/// ranges on [`ReadStep::NeedBytes`], delivering them via [`Self::feed`], and consuming
/// emitted batches on [`ReadStep::Batch`] until [`ReadStep::Finished`].
pub struct ParquetPushDecoder {
    file_len: u64,
    scan: common::RowGroupScanState,
    window: common::RowWindow,
    state: PushState,
}

impl std::fmt::Debug for ParquetPushDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParquetPushDecoder")
            .field("file_len", &self.file_len)
            .field("batch_size", &self.scan.batch_size)
            .field("state", &self.state.label())
            .finish_non_exhaustive()
    }
}

impl ParquetPushDecoder {
    /// The Arrow [`SchemaRef`] of every [`RecordBatch`] produced by this decoder.
    #[must_use]
    pub fn arrow_schema(&self) -> &SchemaRef {
        self.scan.plan.arrow_schema()
    }

    /// Advances the decoder until it either needs external bytes ([`ReadStep::NeedBytes`]),
    /// produces a decoded Arrow [`RecordBatch`] ([`ReadStep::Batch`]), or finishes
    /// ([`ReadStep::Finished`]).
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::InvalidPushState`] if called while a previous
    /// [`ReadStep::NeedBytes`] request has not yet been satisfied via [`Self::feed`], or
    /// any decoding/filter/limit error encountered while advancing.
    pub fn step(&mut self) -> Result<ReadStep, ArrowError> {
        if let PushState::AwaitingBytes(ref pending) = self.state {
            return Err(ArrowError::InvalidPushState {
                reason: format!(
                    "step() called while waiting for {} byte range(s) via feed()",
                    pending.slots.expected_ranges.len()
                ),
            });
        }
        loop {
            match self.advance_once() {
                Ok(Some(output)) => return Ok(output),
                Ok(None) => {}
                Err(err) => {
                    self.state = PushState::Done;
                    return Err(err);
                }
            }
        }
    }

    /// Supplies the exact byte buffers requested by the most recent [`ReadStep::NeedBytes`].
    ///
    /// Buffers must match the requested ranges in count, order, and exact byte length.
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::InvalidPushState`] if the decoder is not awaiting bytes or if
    /// buffer count/lengths do not match the pending request (leaving the decoder waiting
    /// for the same ranges), or a decoding/filter error if processing the fed buffers fails.
    pub fn feed(&mut self, buffers: Vec<Bytes>) -> Result<(), ArrowError> {
        let expected_ranges = match &self.state {
            PushState::AwaitingBytes(pending) => &pending.slots.expected_ranges,
            other => {
                return Err(ArrowError::InvalidPushState {
                    reason: format!(
                        "feed() called while decoder is in state {}, not awaiting bytes",
                        other.label()
                    ),
                });
            }
        };
        validate_fed_buffers(expected_ranges, &buffers)?;

        if let Some(ref metrics) = self.scan.metrics {
            let bytes_fed: u64 = buffers
                .iter()
                .fold(0_u64, |acc, buf| acc.saturating_add(buf.len() as u64));
            metrics.record_bytes_scanned(bytes_fed);
        }

        let PushState::AwaitingBytes(pending) = std::mem::replace(&mut self.state, PushState::Done)
        else {
            debug_assert!(false, "validated AwaitingBytes above");
            return Ok(());
        };
        let expanded = pending.slots.expand(buffers);
        match self.apply_pending_io(pending.kind, expanded) {
            Ok(next_state) => {
                self.state = next_state;
                Ok(())
            }
            Err(err) => {
                self.state = PushState::Done;
                Err(err)
            }
        }
    }

    fn advance_once(&mut self) -> Result<Option<ReadStep>, ArrowError> {
        let state = std::mem::replace(&mut self.state, PushState::Done);
        match state {
            PushState::Done => Ok(Some(ReadStep::Finished)),
            PushState::Idle => self.step_idle(),
            PushState::EmitFilterStep { rg_idx, step } => self.step_filter(rg_idx, step),
            PushState::FilterReady {
                rg_idx,
                filter_plan,
            } => self.step_filter_ready(rg_idx, filter_plan),
            PushState::PrepareDirectChunks {
                decoder,
                prefetched_chunks,
            } => self.step_prepare_direct_chunks(decoder, &prefetched_chunks),
            PushState::PrepareDeferredFilterChunks {
                rg_idx,
                decoder,
                filter_cols,
                offset_indexes,
                prefetched_chunks,
            } => self.step_prepare_deferred_filter_chunks(
                rg_idx,
                decoder,
                &filter_cols,
                offset_indexes,
                prefetched_chunks,
            ),
            PushState::CollectDeferredChunk {
                rg_idx,
                decoder,
                filter_fetched,
                prefetched_chunks,
                offset_indexes,
                prev_payload,
            } => self.step_collect_deferred_chunk(
                rg_idx,
                decoder,
                filter_fetched,
                prefetched_chunks,
                offset_indexes,
                prev_payload,
            ),
            PushState::PrepareDeferredPayloadChunks {
                rg_idx,
                decoder,
                filter_fetched,
                prefetched_chunks,
                prev_payload,
                spans,
                exhausted,
            } => self.step_prepare_deferred_payload_chunks(
                rg_idx,
                decoder,
                filter_fetched,
                prefetched_chunks,
                prev_payload,
                spans,
                exhausted,
            ),
            PushState::DecodingDirect { decoder, fetched } => {
                self.step_decoding_direct(decoder, fetched)
            }
            PushState::DecodingDeferred {
                rg_idx,
                decoder,
                fetched,
                spans,
                continuation,
            } => self.step_decoding_deferred(rg_idx, decoder, fetched, spans, continuation),
            PushState::AwaitingBytes(pending) => {
                self.state = PushState::AwaitingBytes(pending);
                Err(ArrowError::InvalidPushState {
                    reason: "step() called while waiting for feed()".to_owned(),
                })
            }
        }
    }

    fn step_idle(&mut self) -> Result<Option<ReadStep>, ArrowError> {
        if self.window.is_exhausted() {
            self.state = PushState::Done;
            return Ok(Some(ReadStep::Finished));
        }
        let Some(morsel) = self.scan.next_morsel() else {
            self.state = PushState::Done;
            return Ok(Some(ReadStep::Finished));
        };
        let rg_idx = morsel.row_group;
        if self.scan.metadata.row_group_row_count(rg_idx) == Some(0)
            || morsel.sub_selection.is_empty()
        {
            self.state = PushState::Idle;
            return Ok(None);
        }
        let step = self
            .scan
            .start_filter(rg_idx, &morsel.sub_selection, self.file_len)?;
        self.step_filter(rg_idx, step)
    }

    fn step_filter(
        &mut self,
        rg_idx: u32,
        step: FilterStep,
    ) -> Result<Option<ReadStep>, ArrowError> {
        match step {
            FilterStep::Skip => {
                self.state = PushState::Idle;
                Ok(None)
            }
            FilterStep::Done(filter_plan) => {
                self.state = PushState::FilterReady {
                    rg_idx,
                    filter_plan,
                };
                Ok(None)
            }
            FilterStep::NeedBytes(pending) => {
                let slots = RangeSlots::from_ranges(pending.ranges());
                if slots.expected_ranges.is_empty() {
                    let empty = vec![Bytes::new(); slots.total_slots];
                    let next_step = self.scan.feed_filter(pending, empty)?;
                    self.state = PushState::EmitFilterStep {
                        rg_idx,
                        step: next_step,
                    };
                    return Ok(None);
                }
                let need = slots.expected_ranges.clone();
                self.state = PushState::AwaitingBytes(Box::new(PendingIo {
                    slots,
                    kind: PendingIoKind::Filter { rg_idx, pending },
                }));
                Ok(Some(ReadStep::NeedBytes(need)))
            }
        }
    }

    fn step_filter_ready(
        &mut self,
        rg_idx: u32,
        filter_plan: RowGroupFilterPlan,
    ) -> Result<Option<ReadStep>, ArrowError> {
        let RowGroupFilterPlan {
            selection,
            prefetched_chunks,
            mut offset_indexes,
            deferred_filters,
        } = filter_plan;
        let mut decoder =
            self.scan
                .prepare_decoder(rg_idx, selection, deferred_filters, &mut offset_indexes)?;
        if decoder.has_deferred_filters() {
            return self.begin_deferred_row_group(
                rg_idx,
                decoder,
                offset_indexes,
                prefetched_chunks,
            );
        }
        if decoder.has_selection() {
            let to_fetch = common::plan_offset_index_fetches(
                &self.scan.metadata,
                self.scan.plan.leaf_columns(),
                rg_idx,
                &self.scan.limits,
                &offset_indexes,
            )?;
            if !to_fetch.is_empty() {
                let (fetch_cols, fetch_ranges): (Vec<u32>, Vec<Range<u64>>) =
                    to_fetch.into_iter().unzip();
                let slots = RangeSlots::from_ranges(&fetch_ranges);
                if !slots.expected_ranges.is_empty() {
                    let need = slots.expected_ranges.clone();
                    self.state = PushState::AwaitingBytes(Box::new(PendingIo {
                        slots,
                        kind: PendingIoKind::DirectOffsetIndexes {
                            rg_idx,
                            decoder,
                            offset_indexes,
                            prefetched_chunks,
                            fetch_cols,
                        },
                    }));
                    return Ok(Some(ReadStep::NeedBytes(need)));
                }
            }
            if !offset_indexes.is_empty() {
                decoder = decoder.with_offset_indexes(offset_indexes);
            }
        }
        self.state = PushState::PrepareDirectChunks {
            decoder,
            prefetched_chunks,
        };
        Ok(None)
    }

    fn begin_deferred_row_group(
        &mut self,
        rg_idx: u32,
        mut decoder: RowGroupDecoder,
        mut offset_indexes: HashMap<u32, OffsetIndex>,
        prefetched_chunks: HashMap<u32, Vec<(u64, Bytes)>>,
    ) -> Result<Option<ReadStep>, ArrowError> {
        let filter_cols = decoder.filter_columns();
        if decoder.has_selection() {
            let to_fetch = common::plan_offset_index_fetches(
                &self.scan.metadata,
                &filter_cols,
                rg_idx,
                &self.scan.limits,
                &offset_indexes,
            )?;
            if !to_fetch.is_empty() {
                let (fetch_cols, fetch_ranges): (Vec<u32>, Vec<Range<u64>>) =
                    to_fetch.into_iter().unzip();
                let slots = RangeSlots::from_ranges(&fetch_ranges);
                if !slots.expected_ranges.is_empty() {
                    let need = slots.expected_ranges.clone();
                    self.state = PushState::AwaitingBytes(Box::new(PendingIo {
                        slots,
                        kind: PendingIoKind::DeferredFilterOffsetIndexes {
                            rg_idx,
                            decoder,
                            filter_cols,
                            offset_indexes,
                            prefetched_chunks,
                            fetch_cols,
                        },
                    }));
                    return Ok(Some(ReadStep::NeedBytes(need)));
                }
            }
        }
        attach_filter_offset_indexes(&mut decoder, &filter_cols, &mut offset_indexes);
        self.state = PushState::PrepareDeferredFilterChunks {
            rg_idx,
            decoder,
            filter_cols,
            offset_indexes,
            prefetched_chunks,
        };
        Ok(None)
    }

    fn step_prepare_direct_chunks(
        &mut self,
        decoder: RowGroupDecoder,
        prefetched_chunks: &HashMap<u32, Vec<(u64, Bytes)>>,
    ) -> Result<Option<ReadStep>, ArrowError> {
        let ranges = decoder.required_byte_ranges()?;
        let (mut chunks, to_fetch) =
            common::partition_required_ranges_with_cache(ranges, prefetched_chunks, None);
        let fetch_ranges: Vec<Range<u64>> =
            to_fetch.iter().map(|(_, range)| range.clone()).collect();
        let slots = RangeSlots::from_ranges(&fetch_ranges);
        if slots.expected_ranges.is_empty() {
            let empty = vec![Bytes::new(); slots.total_slots];
            insert_fetched_chunks(&mut chunks, to_fetch, empty);
            self.state = PushState::DecodingDirect {
                decoder,
                fetched: common::FetchedChunks::new(chunks),
            };
            return Ok(None);
        }
        let need = slots.expected_ranges.clone();
        self.state = PushState::AwaitingBytes(Box::new(PendingIo {
            slots,
            kind: PendingIoKind::DirectChunks {
                decoder,
                chunks,
                to_fetch,
            },
        }));
        Ok(Some(ReadStep::NeedBytes(need)))
    }

    fn step_prepare_deferred_filter_chunks(
        &mut self,
        rg_idx: u32,
        decoder: RowGroupDecoder,
        filter_cols: &[u32],
        offset_indexes: HashMap<u32, OffsetIndex>,
        prefetched_chunks: HashMap<u32, Vec<(u64, Bytes)>>,
    ) -> Result<Option<ReadStep>, ArrowError> {
        let filter_ranges = decoder.required_byte_ranges_for_columns(filter_cols)?;
        let (mut chunks, to_fetch) =
            common::partition_required_ranges_with_cache(filter_ranges, &prefetched_chunks, None);
        let fetch_ranges: Vec<Range<u64>> =
            to_fetch.iter().map(|(_, range)| range.clone()).collect();
        let slots = RangeSlots::from_ranges(&fetch_ranges);
        if slots.expected_ranges.is_empty() {
            let empty = vec![Bytes::new(); slots.total_slots];
            insert_fetched_chunks(&mut chunks, to_fetch, empty);
            self.state = PushState::CollectDeferredChunk {
                rg_idx,
                decoder,
                filter_fetched: common::FetchedChunks::new(chunks),
                prefetched_chunks,
                offset_indexes: Some(offset_indexes),
                prev_payload: None,
            };
            return Ok(None);
        }
        let need = slots.expected_ranges.clone();
        self.state = PushState::AwaitingBytes(Box::new(PendingIo {
            slots,
            kind: PendingIoKind::DeferredFilterChunks {
                rg_idx,
                decoder,
                offset_indexes,
                prefetched_chunks,
                chunks,
                to_fetch,
            },
        }));
        Ok(Some(ReadStep::NeedBytes(need)))
    }

    fn step_collect_deferred_chunk(
        &mut self,
        rg_idx: u32,
        mut decoder: RowGroupDecoder,
        filter_fetched: common::FetchedChunks,
        prefetched_chunks: HashMap<u32, Vec<(u64, Bytes)>>,
        offset_indexes: Option<HashMap<u32, OffsetIndex>>,
        prev_payload: Option<common::FetchedChunks>,
    ) -> Result<Option<ReadStep>, ArrowError> {
        let chunk = common::collect_deferred_chunk(
            &mut decoder,
            &filter_fetched,
            self.scan.batch_size,
            self.window.remaining_rows_needed(),
        )?;
        if chunk.spans.is_empty() {
            drop(prev_payload);
            drop(filter_fetched);
            drop(prefetched_chunks);
            self.scan.recycle_decoder(decoder);
            self.state = PushState::Idle;
            return Ok(None);
        }
        if let Some(offset_indexes) = offset_indexes {
            let payload_cols = decoder.payload_columns();
            let to_fetch = common::plan_offset_index_fetches(
                &self.scan.metadata,
                &payload_cols,
                rg_idx,
                &self.scan.limits,
                &offset_indexes,
            )?;
            if !to_fetch.is_empty() {
                let (fetch_cols, fetch_ranges): (Vec<u32>, Vec<Range<u64>>) =
                    to_fetch.into_iter().unzip();
                let slots = RangeSlots::from_ranges(&fetch_ranges);
                if !slots.expected_ranges.is_empty() {
                    let need = slots.expected_ranges.clone();
                    self.state = PushState::AwaitingBytes(Box::new(PendingIo {
                        slots,
                        kind: PendingIoKind::DeferredPayloadOffsetIndexes {
                            rg_idx,
                            decoder,
                            filter_fetched,
                            prefetched_chunks,
                            offset_indexes,
                            spans: chunk.spans,
                            exhausted: chunk.exhausted,
                            fetch_cols,
                        },
                    }));
                    return Ok(Some(ReadStep::NeedBytes(need)));
                }
            }
            if !offset_indexes.is_empty() {
                decoder.extend_offset_indexes(offset_indexes);
            }
        }
        self.state = PushState::PrepareDeferredPayloadChunks {
            rg_idx,
            decoder,
            filter_fetched,
            prefetched_chunks,
            prev_payload,
            spans: chunk.spans,
            exhausted: chunk.exhausted,
        };
        Ok(None)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal state transition passes owned state fields without boxing"
    )]
    fn step_prepare_deferred_payload_chunks(
        &mut self,
        rg_idx: u32,
        decoder: RowGroupDecoder,
        filter_fetched: common::FetchedChunks,
        prefetched_chunks: HashMap<u32, Vec<(u64, Bytes)>>,
        prev_payload: Option<common::FetchedChunks>,
        spans: Vec<DeferredSpan>,
        exhausted: bool,
    ) -> Result<Option<ReadStep>, ArrowError> {
        let payload_ranges = decoder.required_payload_byte_ranges(&spans)?;
        let (mut chunks, to_fetch) = common::partition_required_ranges_with_cache(
            payload_ranges,
            &prefetched_chunks,
            prev_payload.as_ref().map(|prev| &prev.chunks),
        );
        drop(prev_payload);

        let fetch_ranges: Vec<Range<u64>> =
            to_fetch.iter().map(|(_, range)| range.clone()).collect();
        let slots = RangeSlots::from_ranges(&fetch_ranges);
        if slots.expected_ranges.is_empty() {
            let empty = vec![Bytes::new(); slots.total_slots];
            insert_fetched_chunks(&mut chunks, to_fetch, empty);
            let continuation = (!exhausted).then_some(DeferredContinuation {
                filter_fetched,
                prefetched_chunks,
            });
            self.state = PushState::DecodingDeferred {
                rg_idx,
                decoder,
                fetched: common::FetchedChunks::new(chunks),
                spans: VecDeque::from(spans),
                continuation,
            };
            return Ok(None);
        }
        let need = slots.expected_ranges.clone();
        self.state = PushState::AwaitingBytes(Box::new(PendingIo {
            slots,
            kind: PendingIoKind::DeferredPayloadChunks {
                rg_idx,
                decoder,
                filter_fetched,
                prefetched_chunks,
                spans,
                exhausted,
                chunks,
                to_fetch,
            },
        }));
        Ok(Some(ReadStep::NeedBytes(need)))
    }

    fn step_decoding_direct(
        &mut self,
        mut decoder: RowGroupDecoder,
        fetched: common::FetchedChunks,
    ) -> Result<Option<ReadStep>, ArrowError> {
        let limit = self.window.next_batch_size(self.scan.batch_size);
        if let Some(batch) = decoder.next_batch(&fetched, limit)? {
            let emitted = self.window.apply(batch);
            if self.window.is_exhausted() {
                self.state = PushState::Done;
            } else {
                self.state = PushState::DecodingDirect { decoder, fetched };
            }
            Ok(emitted.map(ReadStep::Batch))
        } else {
            drop(fetched);
            self.scan.recycle_decoder(decoder);
            self.state = PushState::Idle;
            Ok(None)
        }
    }

    fn step_decoding_deferred(
        &mut self,
        rg_idx: u32,
        mut decoder: RowGroupDecoder,
        fetched: common::FetchedChunks,
        mut spans: VecDeque<DeferredSpan>,
        continuation: Option<DeferredContinuation>,
    ) -> Result<Option<ReadStep>, ArrowError> {
        if let Some(span) = spans.pop_front() {
            let batch = decoder.finish_deferred_span(&fetched, span)?;
            let emitted = self.window.apply(batch);
            if self.window.is_exhausted() {
                self.state = PushState::Done;
            } else {
                self.state = PushState::DecodingDeferred {
                    rg_idx,
                    decoder,
                    fetched,
                    spans,
                    continuation,
                };
            }
            return Ok(emitted.map(ReadStep::Batch));
        }

        if self.window.is_exhausted() {
            self.state = PushState::Done;
            return Ok(Some(ReadStep::Finished));
        }
        if let Some(cont) = continuation {
            self.state = PushState::CollectDeferredChunk {
                rg_idx,
                decoder,
                filter_fetched: cont.filter_fetched,
                prefetched_chunks: cont.prefetched_chunks,
                offset_indexes: None,
                prev_payload: Some(fetched),
            };
        } else {
            drop(fetched);
            self.scan.recycle_decoder(decoder);
            self.state = PushState::Idle;
        }
        Ok(None)
    }

    fn decode_offset_indexes(
        &self,
        fetch_cols: &[u32],
        buffers: Vec<Bytes>,
        rg_idx: u32,
        row_group_rows: u64,
        offset_indexes: &mut HashMap<u32, OffsetIndex>,
    ) -> Result<(), ArrowError> {
        common::decode_projected_offset_indexes(
            fetch_cols,
            buffers,
            rg_idx,
            row_group_rows,
            &self.scan.limits,
            &self.scan.metadata,
            offset_indexes,
        )
    }

    fn apply_pending_io(
        &mut self,
        kind: PendingIoKind,
        buffers: Vec<Bytes>,
    ) -> Result<PushState, ArrowError> {
        match kind {
            PendingIoKind::Filter { rg_idx, pending } => {
                let step = self.scan.feed_filter(pending, buffers)?;
                Ok(PushState::EmitFilterStep { rg_idx, step })
            }
            PendingIoKind::DirectChunks {
                decoder,
                mut chunks,
                to_fetch,
            } => {
                insert_fetched_chunks(&mut chunks, to_fetch, buffers);
                Ok(PushState::DecodingDirect {
                    decoder,
                    fetched: common::FetchedChunks::new(chunks),
                })
            }
            PendingIoKind::DeferredFilterChunks {
                rg_idx,
                decoder,
                offset_indexes,
                prefetched_chunks,
                mut chunks,
                to_fetch,
            } => {
                insert_fetched_chunks(&mut chunks, to_fetch, buffers);
                Ok(PushState::CollectDeferredChunk {
                    rg_idx,
                    decoder,
                    filter_fetched: common::FetchedChunks::new(chunks),
                    prefetched_chunks,
                    offset_indexes: Some(offset_indexes),
                    prev_payload: None,
                })
            }
            PendingIoKind::DeferredPayloadChunks {
                rg_idx,
                decoder,
                filter_fetched,
                prefetched_chunks,
                spans,
                exhausted,
                mut chunks,
                to_fetch,
            } => {
                insert_fetched_chunks(&mut chunks, to_fetch, buffers);
                let continuation = (!exhausted).then_some(DeferredContinuation {
                    filter_fetched,
                    prefetched_chunks,
                });
                Ok(PushState::DecodingDeferred {
                    rg_idx,
                    decoder,
                    fetched: common::FetchedChunks::new(chunks),
                    spans: VecDeque::from(spans),
                    continuation,
                })
            }
            other => self.apply_offset_index_io(other, buffers),
        }
    }

    fn apply_offset_index_io(
        &self,
        kind: PendingIoKind,
        buffers: Vec<Bytes>,
    ) -> Result<PushState, ArrowError> {
        match kind {
            PendingIoKind::DirectOffsetIndexes {
                rg_idx,
                mut decoder,
                mut offset_indexes,
                prefetched_chunks,
                fetch_cols,
            } => {
                self.decode_offset_indexes(
                    &fetch_cols,
                    buffers,
                    rg_idx,
                    decoder.row_group_rows(),
                    &mut offset_indexes,
                )?;
                if !offset_indexes.is_empty() {
                    decoder = decoder.with_offset_indexes(offset_indexes);
                }
                Ok(PushState::PrepareDirectChunks {
                    decoder,
                    prefetched_chunks,
                })
            }
            PendingIoKind::DeferredFilterOffsetIndexes {
                rg_idx,
                mut decoder,
                filter_cols,
                mut offset_indexes,
                prefetched_chunks,
                fetch_cols,
            } => {
                self.decode_offset_indexes(
                    &fetch_cols,
                    buffers,
                    rg_idx,
                    decoder.row_group_rows(),
                    &mut offset_indexes,
                )?;
                attach_filter_offset_indexes(&mut decoder, &filter_cols, &mut offset_indexes);
                Ok(PushState::PrepareDeferredFilterChunks {
                    rg_idx,
                    decoder,
                    filter_cols,
                    offset_indexes,
                    prefetched_chunks,
                })
            }
            PendingIoKind::DeferredPayloadOffsetIndexes {
                rg_idx,
                mut decoder,
                filter_fetched,
                prefetched_chunks,
                mut offset_indexes,
                spans,
                exhausted,
                fetch_cols,
            } => {
                self.decode_offset_indexes(
                    &fetch_cols,
                    buffers,
                    rg_idx,
                    decoder.row_group_rows(),
                    &mut offset_indexes,
                )?;
                if !offset_indexes.is_empty() {
                    decoder.extend_offset_indexes(offset_indexes);
                }
                Ok(PushState::PrepareDeferredPayloadChunks {
                    rg_idx,
                    decoder,
                    filter_fetched,
                    prefetched_chunks,
                    prev_payload: None,
                    spans,
                    exhausted,
                })
            }
            PendingIoKind::Filter { .. }
            | PendingIoKind::DirectChunks { .. }
            | PendingIoKind::DeferredFilterChunks { .. }
            | PendingIoKind::DeferredPayloadChunks { .. } => {
                debug_assert!(
                    false,
                    "only offset index PendingIoKind variants routed here"
                );
                Ok(PushState::Done)
            }
        }
    }
}

fn attach_filter_offset_indexes(
    decoder: &mut RowGroupDecoder,
    filter_cols: &[u32],
    offset_indexes: &mut HashMap<u32, OffsetIndex>,
) {
    let mut filter_ois = HashMap::new();
    for &col in filter_cols {
        if let Some(oi) = offset_indexes.remove(&col) {
            filter_ois.insert(col, oi);
        }
    }
    if !filter_ois.is_empty() {
        decoder.extend_offset_indexes(filter_ois);
    }
}

fn insert_fetched_chunks(
    chunks: &mut HashMap<u32, Vec<(u64, Bytes)>>,
    to_fetch: Vec<(u32, Range<u64>)>,
    buffers: Vec<Bytes>,
) {
    debug_assert_eq!(to_fetch.len(), buffers.len());
    for ((col, range), bytes) in to_fetch.into_iter().zip(buffers) {
        chunks.entry(col).or_default().push((range.start, bytes));
    }
    for slices in chunks.values_mut() {
        slices.sort_by_key(|(start, _)| *start);
    }
}

fn validate_fed_buffers(
    expected_ranges: &[Range<u64>],
    buffers: &[Bytes],
) -> Result<(), ArrowError> {
    if buffers.len() != expected_ranges.len() {
        return Err(ArrowError::InvalidPushState {
            reason: format!(
                "feed() received {} buffer(s), expected {}",
                buffers.len(),
                expected_ranges.len()
            ),
        });
    }
    for (idx, (range, buf)) in expected_ranges.iter().zip(buffers).enumerate() {
        let expected_len = range.end.saturating_sub(range.start);
        let found_len = buf.len() as u64;
        if found_len != expected_len {
            return Err(ArrowError::InvalidPushState {
                reason: format!(
                    "feed() buffer {idx} for range {}..{} has length {found_len}, expected {expected_len}",
                    range.start, range.end
                ),
            });
        }
    }
    Ok(())
}
