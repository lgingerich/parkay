//! Sans-I/O push-driven Parquet-to-Arrow decoder ([`ParquetPushDecoder`]) and canonical
//! sans-I/O row-group fetch machine ([`RowGroupFetchMachine`]) shared with
//! `ParquetRecordBatchStream`.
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

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use bytes::Bytes;
use parkay::pruning::OffsetIndex;

use super::{ParquetFile, common};
use crate::ArrowError;
#[cfg(feature = "async")]
use crate::decoder::DecoderReuse;
use crate::decoder::{DeferredSpan, RowGroupDecoder};
use crate::filter::pipeline::{FilterStep, PendingFilter, RowGroupFilterPlan};
#[cfg(feature = "async")]
use crate::metrics::ArrowReaderMetrics;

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

    common::impl_reader_builder_common!();

    /// Builds a sans-I/O [`ParquetPushDecoder`].
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::InvalidBatchSize`] if `batch_size` is `0`,
    /// [`ArrowError::InvalidRowGroup`] if any requested row group index is out of range,
    /// [`ArrowError::InvalidRowSelection`] if any [`crate::RowGroupMorsel`] row range is
    /// invalid, or [`ArrowError::InvalidFilter`] if any attached [`crate::BatchPredicate`]
    /// is invalid for the final projection.
    pub fn build(self) -> Result<ParquetPushDecoder, ArrowError> {
        let (scan, window) = self.state.into_scan_state()?;
        let active = if window.is_exhausted() {
            PushActive::Done
        } else {
            PushActive::Idle
        };
        Ok(ParquetPushDecoder {
            machine: RowGroupFetchMachine::new(scan, self.file_len),
            active,
            window,
        })
    }
}

/// Filter bytes and Stage 4a prefetched chunks retained while a large deferred row group
/// streams across multiple bounded payload chunks.
pub(crate) struct DeferredContinuation {
    rg_idx: u32,
    filter_fetched: common::FetchedChunks,
    prefetched_chunks: HashMap<u32, Vec<(u64, Bytes)>>,
}

/// Active row-group decoder paired with its fetched column chunk bytes.
pub(crate) enum ActiveRowGroup {
    Direct {
        decoder: RowGroupDecoder,
        fetched: common::FetchedChunks,
    },
    Deferred {
        decoder: RowGroupDecoder,
        fetched: common::FetchedChunks,
        spans: VecDeque<DeferredSpan>,
        continuation: Option<DeferredContinuation>,
    },
}

impl ActiveRowGroup {
    pub(crate) fn into_decoder(self) -> RowGroupDecoder {
        match self {
            Self::Direct { decoder, .. } | Self::Deferred { decoder, .. } => decoder,
        }
    }

    pub(crate) fn next_batch(
        &mut self,
        batch_size: usize,
    ) -> Result<Option<RecordBatch>, ArrowError> {
        match self {
            Self::Direct { decoder, fetched } => decoder.next_batch(fetched, batch_size),
            Self::Deferred {
                decoder,
                fetched,
                spans,
                ..
            } => {
                let Some(span) = spans.pop_front() else {
                    return Ok(None);
                };
                decoder.finish_deferred_span(fetched, span).map(Some)
            }
        }
    }
}

/// Outcome of stepping [`RowGroupFetchMachine`].
pub(crate) enum FetchStep {
    NeedBytes(Vec<Range<u64>>),
    Ready(Box<ActiveRowGroup>),
    Finished,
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

/// Explicit two-phase lifecycle for Stage 4b deferred chunk collection:
/// - `First` carries pre-existing `OffsetIndex`es and loads payload `OffsetIndex`es once.
/// - `Next` carries the previous chunk's payload bytes for boundary-page reuse.
enum DeferredChunkPhase {
    First {
        offset_indexes: HashMap<u32, OffsetIndex>,
    },
    Next {
        prev_payload: common::FetchedChunks,
    },
}

enum OffsetIndexIo {
    Direct {
        rg_idx: u32,
        decoder: RowGroupDecoder,
        offset_indexes: HashMap<u32, OffsetIndex>,
        prefetched_chunks: HashMap<u32, Vec<(u64, Bytes)>>,
        fetch_cols: Vec<u32>,
    },
    DeferredFilter {
        rg_idx: u32,
        decoder: RowGroupDecoder,
        filter_cols: Vec<u32>,
        offset_indexes: HashMap<u32, OffsetIndex>,
        prefetched_chunks: HashMap<u32, Vec<(u64, Bytes)>>,
        fetch_cols: Vec<u32>,
    },
    DeferredPayload {
        rg_idx: u32,
        decoder: RowGroupDecoder,
        filter_fetched: common::FetchedChunks,
        prefetched_chunks: HashMap<u32, Vec<(u64, Bytes)>>,
        offset_indexes: HashMap<u32, OffsetIndex>,
        spans: Vec<DeferredSpan>,
        exhausted: bool,
        fetch_cols: Vec<u32>,
    },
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
    OffsetIndexes(OffsetIndexIo),
    DirectChunks {
        decoder: RowGroupDecoder,
        chunks: HashMap<u32, Vec<(u64, Bytes)>>,
        to_fetch: Vec<(u32, Range<u64>)>,
    },
    DeferredFilterChunks {
        rg_idx: u32,
        decoder: RowGroupDecoder,
        offset_indexes: HashMap<u32, OffsetIndex>,
        prefetched_chunks: HashMap<u32, Vec<(u64, Bytes)>>,
        chunks: HashMap<u32, Vec<(u64, Bytes)>>,
        to_fetch: Vec<(u32, Range<u64>)>,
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

enum MachineState {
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
        phase: DeferredChunkPhase,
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
    Ready(Box<ActiveRowGroup>),
    AwaitingBytes(Box<PendingIo>),
    Done,
}

impl MachineState {
    const fn label(&self) -> &'static str {
        match self {
            Self::Idle => "Idle",
            Self::EmitFilterStep { .. } => "EmitFilterStep",
            Self::FilterReady { .. } => "FilterReady",
            Self::PrepareDirectChunks { .. } => "PrepareDirectChunks",
            Self::PrepareDeferredFilterChunks { .. } => "PrepareDeferredFilterChunks",
            Self::CollectDeferredChunk { .. } => "CollectDeferredChunk",
            Self::PrepareDeferredPayloadChunks { .. } => "PrepareDeferredPayloadChunks",
            Self::Ready(_) => "Ready",
            Self::AwaitingBytes(_) => "AwaitingBytes",
            Self::Done => "Done",
        }
    }
}

/// Canonical sans-I/O state machine preparing [`ActiveRowGroup`]s across all 4 filter
/// stages and two-phase streaming deferred chunks.
pub(crate) struct RowGroupFetchMachine {
    file_len: u64,
    scan: common::RowGroupScanState,
    state: MachineState,
}

impl RowGroupFetchMachine {
    pub(crate) const fn new(scan: common::RowGroupScanState, file_len: u64) -> Self {
        Self {
            file_len,
            scan,
            state: MachineState::Idle,
        }
    }

    pub(crate) fn arrow_schema(&self) -> &SchemaRef {
        self.scan.plan.arrow_schema()
    }

    pub(crate) const fn batch_size(&self) -> usize {
        self.scan.batch_size
    }

    #[cfg(feature = "async")]
    pub(crate) fn has_more_morsels(&self) -> bool {
        self.scan.has_more_morsels()
    }

    #[cfg(feature = "async")]
    pub(crate) fn metrics(&self) -> Option<&ArrowReaderMetrics> {
        self.scan.metrics.as_deref()
    }

    #[cfg(feature = "async")]
    pub(crate) fn give_decoder_reuse(&mut self, reuse: DecoderReuse) {
        self.scan.give_decoder_reuse(reuse);
    }

    pub(crate) fn recycle_decoder(&mut self, decoder: RowGroupDecoder) {
        self.scan.recycle_decoder(decoder);
    }

    pub(crate) fn start_deferred_continuation(
        &mut self,
        decoder: RowGroupDecoder,
        prev_payload: common::FetchedChunks,
        cont: DeferredContinuation,
    ) {
        debug_assert!(
            matches!(self.state, MachineState::Idle),
            "deferred continuation requires Idle machine state"
        );
        self.state = MachineState::CollectDeferredChunk {
            rg_idx: cont.rg_idx,
            decoder,
            filter_fetched: cont.filter_fetched,
            prefetched_chunks: cont.prefetched_chunks,
            phase: DeferredChunkPhase::Next { prev_payload },
        };
    }

    pub(crate) fn step(&mut self, row_budget: Option<usize>) -> Result<FetchStep, ArrowError> {
        if let MachineState::AwaitingBytes(ref pending) = self.state {
            return Err(ArrowError::InvalidPushState {
                reason: format!(
                    "step() called while waiting for {} byte range(s) via feed()",
                    pending.slots.expected_ranges.len()
                ),
            });
        }
        loop {
            match self.advance_once(row_budget) {
                Ok(Some(output)) => return Ok(output),
                Ok(None) => {}
                Err(err) => {
                    self.state = MachineState::Done;
                    return Err(err);
                }
            }
        }
    }

    pub(crate) fn feed(
        &mut self,
        buffers: Vec<Bytes>,
        record_metrics: bool,
    ) -> Result<(), ArrowError> {
        let state = std::mem::replace(&mut self.state, MachineState::Done);
        let MachineState::AwaitingBytes(pending) = state else {
            let label = state.label();
            self.state = state;
            return Err(ArrowError::InvalidPushState {
                reason: format!(
                    "feed() called while decoder is in state {label}, not awaiting bytes"
                ),
            });
        };
        if let Err(err) = validate_fed_buffers(&pending.slots.expected_ranges, &buffers) {
            self.state = MachineState::AwaitingBytes(pending);
            return Err(err);
        }
        if record_metrics && let Some(ref metrics) = self.scan.metrics {
            let bytes_fed: u64 = buffers
                .iter()
                .fold(0_u64, |acc, buf| acc.saturating_add(buf.len() as u64));
            metrics.record_bytes_scanned(bytes_fed);
        }

        let expanded = pending.slots.expand(buffers);
        match self.apply_pending_io(pending.kind, expanded) {
            Ok(next_state) => {
                self.state = next_state;
                Ok(())
            }
            Err(err) => {
                self.state = MachineState::Done;
                Err(err)
            }
        }
    }

    fn advance_once(&mut self, row_budget: Option<usize>) -> Result<Option<FetchStep>, ArrowError> {
        let state = std::mem::replace(&mut self.state, MachineState::Done);
        match state {
            MachineState::Done => Ok(Some(FetchStep::Finished)),
            MachineState::Idle => self.step_idle(),
            MachineState::EmitFilterStep { rg_idx, step } => self.step_filter(rg_idx, step),
            MachineState::FilterReady {
                rg_idx,
                filter_plan,
            } => self.step_filter_ready(rg_idx, filter_plan),
            MachineState::PrepareDirectChunks {
                decoder,
                prefetched_chunks,
            } => self.step_prepare_direct_chunks(decoder, &prefetched_chunks),
            MachineState::PrepareDeferredFilterChunks {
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
            MachineState::CollectDeferredChunk {
                rg_idx,
                decoder,
                filter_fetched,
                prefetched_chunks,
                phase,
            } => self.step_collect_deferred_chunk(
                rg_idx,
                decoder,
                filter_fetched,
                prefetched_chunks,
                phase,
                row_budget,
            ),
            MachineState::PrepareDeferredPayloadChunks {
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
            MachineState::Ready(active) => {
                self.state = MachineState::Idle;
                Ok(Some(FetchStep::Ready(active)))
            }
            MachineState::AwaitingBytes(pending) => {
                self.state = MachineState::AwaitingBytes(pending);
                Err(ArrowError::InvalidPushState {
                    reason: "step() called while waiting for feed()".to_owned(),
                })
            }
        }
    }

    fn step_idle(&mut self) -> Result<Option<FetchStep>, ArrowError> {
        let Some(morsel) = self.scan.next_morsel() else {
            self.state = MachineState::Done;
            return Ok(Some(FetchStep::Finished));
        };
        let rg_idx = morsel.row_group;
        let step = self
            .scan
            .start_filter(rg_idx, &morsel.sub_selection, self.file_len)?;
        self.step_filter(rg_idx, step)
    }

    fn step_filter(
        &mut self,
        rg_idx: u32,
        step: FilterStep,
    ) -> Result<Option<FetchStep>, ArrowError> {
        match step {
            FilterStep::Skip => {
                self.state = MachineState::Idle;
                Ok(None)
            }
            FilterStep::Done(filter_plan) => {
                self.state = MachineState::FilterReady {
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
                    self.state = MachineState::EmitFilterStep {
                        rg_idx,
                        step: next_step,
                    };
                    return Ok(None);
                }
                let need = slots.expected_ranges.clone();
                self.state = MachineState::AwaitingBytes(Box::new(PendingIo {
                    slots,
                    kind: PendingIoKind::Filter { rg_idx, pending },
                }));
                Ok(Some(FetchStep::NeedBytes(need)))
            }
        }
    }

    fn step_filter_ready(
        &mut self,
        rg_idx: u32,
        filter_plan: RowGroupFilterPlan,
    ) -> Result<Option<FetchStep>, ArrowError> {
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
                    self.state = MachineState::AwaitingBytes(Box::new(PendingIo {
                        slots,
                        kind: PendingIoKind::OffsetIndexes(OffsetIndexIo::Direct {
                            rg_idx,
                            decoder,
                            offset_indexes,
                            prefetched_chunks,
                            fetch_cols,
                        }),
                    }));
                    return Ok(Some(FetchStep::NeedBytes(need)));
                }
            }
            if !offset_indexes.is_empty() {
                decoder = decoder.with_offset_indexes(offset_indexes);
            }
        }
        self.state = MachineState::PrepareDirectChunks {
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
    ) -> Result<Option<FetchStep>, ArrowError> {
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
                    self.state = MachineState::AwaitingBytes(Box::new(PendingIo {
                        slots,
                        kind: PendingIoKind::OffsetIndexes(OffsetIndexIo::DeferredFilter {
                            rg_idx,
                            decoder,
                            filter_cols,
                            offset_indexes,
                            prefetched_chunks,
                            fetch_cols,
                        }),
                    }));
                    return Ok(Some(FetchStep::NeedBytes(need)));
                }
            }
        }
        attach_filter_offset_indexes(&mut decoder, &filter_cols, &mut offset_indexes);
        self.state = MachineState::PrepareDeferredFilterChunks {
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
    ) -> Result<Option<FetchStep>, ArrowError> {
        let ranges = decoder.required_byte_ranges()?;
        let (mut chunks, to_fetch) =
            common::partition_required_ranges_with_cache(ranges, prefetched_chunks, None);
        let fetch_ranges: Vec<Range<u64>> =
            to_fetch.iter().map(|(_, range)| range.clone()).collect();
        let slots = RangeSlots::from_ranges(&fetch_ranges);
        if slots.expected_ranges.is_empty() {
            let empty = vec![Bytes::new(); slots.total_slots];
            insert_fetched_chunks(&mut chunks, to_fetch, empty);
            self.state = MachineState::Idle;
            return Ok(Some(FetchStep::Ready(Box::new(ActiveRowGroup::Direct {
                decoder,
                fetched: common::FetchedChunks::new(chunks),
            }))));
        }
        let need = slots.expected_ranges.clone();
        self.state = MachineState::AwaitingBytes(Box::new(PendingIo {
            slots,
            kind: PendingIoKind::DirectChunks {
                decoder,
                chunks,
                to_fetch,
            },
        }));
        Ok(Some(FetchStep::NeedBytes(need)))
    }

    fn step_prepare_deferred_filter_chunks(
        &mut self,
        rg_idx: u32,
        decoder: RowGroupDecoder,
        filter_cols: &[u32],
        offset_indexes: HashMap<u32, OffsetIndex>,
        prefetched_chunks: HashMap<u32, Vec<(u64, Bytes)>>,
    ) -> Result<Option<FetchStep>, ArrowError> {
        let filter_ranges = decoder.required_byte_ranges_for_columns(filter_cols)?;
        let (mut chunks, to_fetch) =
            common::partition_required_ranges_with_cache(filter_ranges, &prefetched_chunks, None);
        let fetch_ranges: Vec<Range<u64>> =
            to_fetch.iter().map(|(_, range)| range.clone()).collect();
        let slots = RangeSlots::from_ranges(&fetch_ranges);
        if slots.expected_ranges.is_empty() {
            let empty = vec![Bytes::new(); slots.total_slots];
            insert_fetched_chunks(&mut chunks, to_fetch, empty);
            self.state = MachineState::CollectDeferredChunk {
                rg_idx,
                decoder,
                filter_fetched: common::FetchedChunks::new(chunks),
                prefetched_chunks,
                phase: DeferredChunkPhase::First { offset_indexes },
            };
            return Ok(None);
        }
        let need = slots.expected_ranges.clone();
        self.state = MachineState::AwaitingBytes(Box::new(PendingIo {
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
        Ok(Some(FetchStep::NeedBytes(need)))
    }

    fn step_collect_deferred_chunk(
        &mut self,
        rg_idx: u32,
        mut decoder: RowGroupDecoder,
        filter_fetched: common::FetchedChunks,
        prefetched_chunks: HashMap<u32, Vec<(u64, Bytes)>>,
        phase: DeferredChunkPhase,
        row_budget: Option<usize>,
    ) -> Result<Option<FetchStep>, ArrowError> {
        let chunk = common::collect_deferred_chunk(
            &mut decoder,
            &filter_fetched,
            self.scan.batch_size,
            row_budget,
        )?;
        if chunk.spans.is_empty() {
            drop(phase);
            drop(filter_fetched);
            drop(prefetched_chunks);
            self.scan.recycle_decoder(decoder);
            self.state = MachineState::Idle;
            return Ok(None);
        }
        let prev_payload = match phase {
            DeferredChunkPhase::First { offset_indexes } => {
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
                        self.state = MachineState::AwaitingBytes(Box::new(PendingIo {
                            slots,
                            kind: PendingIoKind::OffsetIndexes(OffsetIndexIo::DeferredPayload {
                                rg_idx,
                                decoder,
                                filter_fetched,
                                prefetched_chunks,
                                offset_indexes,
                                spans: chunk.spans,
                                exhausted: chunk.exhausted,
                                fetch_cols,
                            }),
                        }));
                        return Ok(Some(FetchStep::NeedBytes(need)));
                    }
                }
                if !offset_indexes.is_empty() {
                    decoder.extend_offset_indexes(offset_indexes);
                }
                None
            }
            DeferredChunkPhase::Next { prev_payload } => Some(prev_payload),
        };
        self.state = MachineState::PrepareDeferredPayloadChunks {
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
    ) -> Result<Option<FetchStep>, ArrowError> {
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
                rg_idx,
                filter_fetched,
                prefetched_chunks,
            });
            self.state = MachineState::Idle;
            return Ok(Some(FetchStep::Ready(Box::new(ActiveRowGroup::Deferred {
                decoder,
                fetched: common::FetchedChunks::new(chunks),
                spans: VecDeque::from(spans),
                continuation,
            }))));
        }
        let need = slots.expected_ranges.clone();
        self.state = MachineState::AwaitingBytes(Box::new(PendingIo {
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
        Ok(Some(FetchStep::NeedBytes(need)))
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
    ) -> Result<MachineState, ArrowError> {
        match kind {
            PendingIoKind::Filter { rg_idx, pending } => {
                let step = self.scan.feed_filter(pending, buffers)?;
                Ok(MachineState::EmitFilterStep { rg_idx, step })
            }
            PendingIoKind::OffsetIndexes(oi) => self.apply_offset_index_io(oi, buffers),
            PendingIoKind::DirectChunks {
                decoder,
                mut chunks,
                to_fetch,
            } => {
                insert_fetched_chunks(&mut chunks, to_fetch, buffers);
                Ok(MachineState::Ready(Box::new(ActiveRowGroup::Direct {
                    decoder,
                    fetched: common::FetchedChunks::new(chunks),
                })))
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
                Ok(MachineState::CollectDeferredChunk {
                    rg_idx,
                    decoder,
                    filter_fetched: common::FetchedChunks::new(chunks),
                    prefetched_chunks,
                    phase: DeferredChunkPhase::First { offset_indexes },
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
                    rg_idx,
                    filter_fetched,
                    prefetched_chunks,
                });
                Ok(MachineState::Ready(Box::new(ActiveRowGroup::Deferred {
                    decoder,
                    fetched: common::FetchedChunks::new(chunks),
                    spans: VecDeque::from(spans),
                    continuation,
                })))
            }
        }
    }

    fn apply_offset_index_io(
        &self,
        kind: OffsetIndexIo,
        buffers: Vec<Bytes>,
    ) -> Result<MachineState, ArrowError> {
        match kind {
            OffsetIndexIo::Direct {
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
                Ok(MachineState::PrepareDirectChunks {
                    decoder,
                    prefetched_chunks,
                })
            }
            OffsetIndexIo::DeferredFilter {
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
                Ok(MachineState::PrepareDeferredFilterChunks {
                    rg_idx,
                    decoder,
                    filter_cols,
                    offset_indexes,
                    prefetched_chunks,
                })
            }
            OffsetIndexIo::DeferredPayload {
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
                Ok(MachineState::PrepareDeferredPayloadChunks {
                    rg_idx,
                    decoder,
                    filter_fetched,
                    prefetched_chunks,
                    prev_payload: None,
                    spans,
                    exhausted,
                })
            }
        }
    }
}

enum PushActive {
    Idle,
    Decoding(Box<ActiveRowGroup>),
    Done,
}

/// Sans-I/O push-driven Parquet-to-Arrow decoder.
///
/// Drive execution in a loop by calling [`Self::step`], fetching any requested byte
/// ranges on [`ReadStep::NeedBytes`], delivering them via [`Self::feed`], and consuming
/// emitted batches on [`ReadStep::Batch`] until [`ReadStep::Finished`].
pub struct ParquetPushDecoder {
    machine: RowGroupFetchMachine,
    active: PushActive,
    window: common::RowWindow,
}

impl std::fmt::Debug for ParquetPushDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let active_label = match &self.active {
            PushActive::Idle => "Idle",
            PushActive::Decoding(_) => "Decoding",
            PushActive::Done => "Done",
        };
        f.debug_struct("ParquetPushDecoder")
            .field("file_len", &self.machine.file_len)
            .field("batch_size", &self.machine.batch_size())
            .field("active", &active_label)
            .field("fetch_state", &self.machine.state.label())
            .finish_non_exhaustive()
    }
}

impl ParquetPushDecoder {
    /// The Arrow [`SchemaRef`] of every [`RecordBatch`] produced by this decoder.
    #[must_use]
    pub fn arrow_schema(&self) -> &SchemaRef {
        self.machine.arrow_schema()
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
        loop {
            match &mut self.active {
                PushActive::Done => return Ok(ReadStep::Finished),
                PushActive::Decoding(active) => {
                    let limit = self.window.next_batch_size(self.machine.batch_size());
                    match active.next_batch(limit) {
                        Ok(Some(batch)) => {
                            let emitted = self.window.apply(batch);
                            if self.window.is_exhausted() {
                                self.active = PushActive::Done;
                            }
                            if let Some(out) = emitted {
                                return Ok(ReadStep::Batch(out));
                            }
                        }
                        Ok(None) => {
                            let PushActive::Decoding(finished) =
                                std::mem::replace(&mut self.active, PushActive::Idle)
                            else {
                                continue;
                            };
                            if self.window.is_exhausted() {
                                self.active = PushActive::Done;
                                return Ok(ReadStep::Finished);
                            }
                            match *finished {
                                ActiveRowGroup::Deferred {
                                    decoder,
                                    fetched,
                                    continuation: Some(cont),
                                    ..
                                } => {
                                    self.machine
                                        .start_deferred_continuation(decoder, fetched, cont);
                                }
                                other => {
                                    self.machine.recycle_decoder(other.into_decoder());
                                }
                            }
                        }
                        Err(err) => {
                            self.active = PushActive::Done;
                            return Err(err);
                        }
                    }
                }
                PushActive::Idle => {
                    if self.window.is_exhausted() {
                        self.active = PushActive::Done;
                        return Ok(ReadStep::Finished);
                    }
                    match self.machine.step(self.window.remaining_rows_needed()) {
                        Ok(FetchStep::NeedBytes(ranges)) => return Ok(ReadStep::NeedBytes(ranges)),
                        Ok(FetchStep::Ready(active)) => {
                            self.active = PushActive::Decoding(active);
                        }
                        Ok(FetchStep::Finished) => {
                            self.active = PushActive::Done;
                            return Ok(ReadStep::Finished);
                        }
                        Err(err) => {
                            if !matches!(err, ArrowError::InvalidPushState { .. }) {
                                self.active = PushActive::Done;
                            }
                            return Err(err);
                        }
                    }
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
        if let Err(err) = self.machine.feed(buffers, true) {
            if !matches!(err, ArrowError::InvalidPushState { .. }) {
                self.active = PushActive::Done;
            }
            return Err(err);
        }
        Ok(())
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
        common::compact_sorted_slices(slices);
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
