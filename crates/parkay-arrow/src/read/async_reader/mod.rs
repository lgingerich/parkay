//! Runtime-agnostic asynchronous Parquet reader layered over [`RowGroupDecoder`].
//!
//! [`ParquetRecordBatchStreamBuilder`] and [`ParquetRecordBatchStream`] work with any
//! async runtime (`tokio`, `smol`, `async-std`, custom executors) by depending only on
//! [`std::future::Future`] and [`futures_core::Stream`]. Nearby byte ranges within each
//! row group are coalesced via [`CoalesceConfig`], and row group `i + 1` can be
//! prefetched concurrently while row group `i` is decoded into Arrow [`RecordBatch`]es.

mod coalesce;

use std::cmp::Ordering;
use std::collections::{HashMap, VecDeque};
use std::io;
use std::ops::Range;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use bytes::Bytes;
use futures_core::Stream;

pub use self::coalesce::CoalesceConfig;
use self::coalesce::coalesce_ranges;
use crate::ArrowError;
use crate::read::decoder::{DecoderReuse, DeferredSpan, RowGroupDecoder};
use crate::read::metrics::ArrowReaderMetrics;
use crate::read::reader::push::{
    ActiveRowGroup, DeferredContinuation, FetchStep, RowGroupFetchMachine,
};
use crate::read::reader::{ArrowReaderOptions, ChunkReader, ParquetFile, common, morsel};
use crate::read::schema::ArrowSchemaPlan;
use crate::read::selection::RowGroupMorsel;

/// Heap-allocated, `Send` future returned by [`AsyncFileReader`] methods.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Asynchronous random-access byte source for [`ParquetRecordBatchStreamBuilder`].
///
/// Implementors supply positioned byte reads over any async I/O backend (object storage,
/// HTTP range requests, async files, or in-memory [`Bytes`]). Override
/// [`Self::get_byte_ranges`] to execute coalesced multi-range requests concurrently.
pub trait AsyncFileReader: Send {
    /// Total length of the Parquet file in bytes.
    fn len(&self) -> u64;

    /// Returns `true` if the file has length 0.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Reads the exact byte range `range` (`start..end`).
    ///
    /// # Errors
    ///
    /// The returned future resolves to an error if `range` is out of bounds or reading
    /// fails.
    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, Result<Bytes, ArrowError>>;

    /// Reads multiple byte ranges, returning buffers in the same order as `ranges`.
    ///
    /// The default implementation fetches each range sequentially via [`Self::get_bytes`].
    /// Backends that support concurrent or batched range reads should override this method.
    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, Result<Vec<Bytes>, ArrowError>> {
        Box::pin(async move {
            let mut out = Vec::with_capacity(ranges.len());
            for range in ranges {
                out.push(self.get_bytes(range).await?);
            }
            Ok(out)
        })
    }
}

impl AsyncFileReader for Box<dyn AsyncFileReader> {
    #[inline]
    fn len(&self) -> u64 {
        (**self).len()
    }

    #[inline]
    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, Result<Bytes, ArrowError>> {
        (**self).get_bytes(range)
    }

    #[inline]
    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, Result<Vec<Bytes>, ArrowError>> {
        (**self).get_byte_ranges(ranges)
    }
}

fn ready_get_bytes<R: ChunkReader>(
    reader: &R,
    range: Range<u64>,
) -> BoxFuture<'_, Result<Bytes, ArrowError>> {
    Box::pin(std::future::ready(reader.get_bytes(range)))
}

fn ready_get_byte_ranges<R: ChunkReader>(
    reader: &R,
    ranges: Vec<Range<u64>>,
) -> BoxFuture<'_, Result<Vec<Bytes>, ArrowError>> {
    let res = ranges
        .into_iter()
        .map(|range| reader.get_bytes(range))
        .collect();
    Box::pin(std::future::ready(res))
}

macro_rules! impl_async_reader_from_chunk_reader {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl AsyncFileReader for $ty {
                #[inline]
                fn len(&self) -> u64 {
                    <Self as ChunkReader>::len(self)
                }

                fn get_bytes(
                    &mut self,
                    range: Range<u64>,
                ) -> BoxFuture<'_, Result<Bytes, ArrowError>> {
                    ready_get_bytes(self, range)
                }

                fn get_byte_ranges(
                    &mut self,
                    ranges: Vec<Range<u64>>,
                ) -> BoxFuture<'_, Result<Vec<Bytes>, ArrowError>> {
                    ready_get_byte_ranges(self, ranges)
                }
            }
        )+
    };
}

impl_async_reader_from_chunk_reader!(Bytes, Vec<u8>, Arc<[u8]>);

/// Builder configuring an asynchronous [`ParquetRecordBatchStream`].
///
/// Mirrors [`ParquetRecordBatchReaderBuilder`](crate::ParquetRecordBatchReaderBuilder):
/// opens the footer once with a speculative tail read, exposes the resolved Arrow schema
/// and Parquet metadata before reading any data pages, and lets callers configure batch
/// size, column projection, row-group selection, [`RowFilter`](crate::RowFilter) pushdown, byte-range
/// coalescing, and pipelined row-group prefetching.
pub struct ParquetRecordBatchStreamBuilder<R> {
    reader: R,
    state: common::ReaderBuilderState,
    coalesce: CoalesceConfig,
    prefetch_row_groups: bool,
}

impl<R> std::fmt::Debug for ParquetRecordBatchStreamBuilder<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut ds = f.debug_struct("ParquetRecordBatchStreamBuilder");
        self.state.fmt_debug_fields(&mut ds);
        ds.field("coalesce", &self.coalesce)
            .field("prefetch_row_groups", &self.prefetch_row_groups)
            .finish_non_exhaustive()
    }
}

impl<R: AsyncFileReader> ParquetRecordBatchStreamBuilder<R> {
    /// Opens a Parquet file from `reader` with default [`ArrowReaderOptions`].
    ///
    /// # Errors
    ///
    /// Returns an error if reading the footer fails or the schema is invalid.
    pub async fn try_new(reader: R) -> Result<Self, ArrowError> {
        Self::try_new_with_options(reader, ArrowReaderOptions::new()).await
    }

    /// Opens a Parquet file from `reader` with explicit [`ArrowReaderOptions`].
    ///
    /// # Errors
    ///
    /// Returns an error if reading or decrypting the footer fails or the schema is invalid.
    pub async fn try_new_with_options(
        mut reader: R,
        options: ArrowReaderOptions,
    ) -> Result<Self, ArrowError> {
        let file = ParquetFile::open_async(&mut reader, &options).await?;
        Ok(Self::from_file(reader, file))
    }

    /// Creates a stream builder from an already-opened [`ParquetFile`] without performing
    /// any footer I/O, Thrift parsing, or schema compilation.
    #[must_use]
    pub fn from_file(reader: R, file: ParquetFile) -> Self {
        Self {
            reader,
            state: common::ReaderBuilderState::from_file(file),
            coalesce: CoalesceConfig::default(),
            prefetch_row_groups: true,
        }
    }

    common::impl_reader_builder_common!();

    /// Plans page-aligned [`RowGroupMorsel`]s targeting approximately `target_rows` rows
    /// each across the currently selected row groups.
    ///
    /// Fetches all required driving `OffsetIndex`es in a single batched, coalesced
    /// [`AsyncFileReader::get_byte_ranges`] call, falling back to uniform row splits when
    /// no `OffsetIndex` is present.
    ///
    /// # Errors
    ///
    /// Returns an error if a selected row group index is out of range, reading an
    /// `OffsetIndex` fails, or decoding an `OffsetIndex` fails.
    pub async fn plan_morsels(
        &mut self,
        target_rows: u64,
    ) -> Result<Vec<RowGroupMorsel>, ArrowError> {
        let (groups, pending_ranges) = morsel::prepare_morsel_plan(
            &self.state.metadata,
            &self.state.row_selection,
            self.state.leaf_columns(),
            target_rows,
            self.reader.len(),
            &self.state.limits,
        )?;
        let fetched = fetch_coalesced(&mut self.reader, &pending_ranges, self.coalesce).await?;
        morsel::finish_morsel_plan(
            groups,
            fetched,
            target_rows,
            &self.state.limits,
            &self.state.metadata,
        )
    }

    /// Restricts reading to the deterministic, non-overlapping sub-row-group morsels whose
    /// byte positions fall inside `range` (`start..end`).
    ///
    /// Row groups disjoint from or fully contained in `range` incur zero `OffsetIndex`
    /// I/O. For partially overlapping row groups, fetches all driving `OffsetIndex`es in a
    /// single batched, coalesced [`AsyncFileReader::get_byte_ranges`] call, splits on page
    /// boundaries, and caches the decoded `OffsetIndex`es so the subsequent scan does not
    /// re-fetch them.
    ///
    /// Supersedes any previous [`Self::with_row_groups`], [`Self::with_morsels`], or
    /// [`Self::with_byte_range`] call.
    ///
    /// # Errors
    ///
    /// Returns an error if metadata extraction, reading an `OffsetIndex`, or decoding an
    /// `OffsetIndex` fails.
    pub async fn with_byte_range(mut self, range: Range<u64>) -> Result<Self, ArrowError> {
        if range.end <= range.start {
            self.state
                .set_byte_range_morsels(Vec::new(), HashMap::new(), 0, 0);
            return Ok(self);
        }
        let classified = morsel::classify_row_groups_in_range(
            &self.state.metadata,
            self.state.leaf_columns(),
            range.start,
            range.end,
            self.reader.len(),
            &self.state.limits,
            self.state.filter.as_ref().map(|(_, compiled)| compiled),
        )?;
        let fetched =
            fetch_coalesced(&mut self.reader, &classified.pending_ranges, self.coalesce).await?;
        let oi_bytes: u64 = fetched
            .iter()
            .fold(0_u64, |acc, buf| acc.saturating_add(buf.len() as u64));
        let (morsels, preloaded_offset_indexes) = morsel::finish_byte_range_plan(
            classified.planned,
            fetched,
            range.start,
            range.end,
            &self.state.limits,
            &self.state.metadata,
        )?;
        self.state.set_byte_range_morsels(
            morsels,
            preloaded_offset_indexes,
            classified.pruned_row_groups_statistics,
            oi_bytes,
        );
        Ok(self)
    }

    /// Configures how nearby byte ranges are coalesced before calling
    /// [`AsyncFileReader::get_byte_ranges`].
    #[must_use]
    pub const fn with_coalesce_config(mut self, coalesce: CoalesceConfig) -> Self {
        self.coalesce = coalesce;
        self
    }

    /// Enables or disables pipelined prefetching of the next row group while the current
    /// row group is being decoded (default: `true`).
    #[must_use]
    pub const fn with_prefetch_row_groups(mut self, prefetch: bool) -> Self {
        self.prefetch_row_groups = prefetch;
        self
    }

    /// Builds an asynchronous [`ParquetRecordBatchStream`].
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::InvalidBatchSize`] if `batch_size` is `0`,
    /// [`ArrowError::InvalidRowGroup`] if any requested row group index is out of range,
    /// [`ArrowError::InvalidRowSelection`] if any [`RowGroupMorsel`] row range is inverted
    /// or out of bounds, or [`ArrowError::InvalidFilter`] if any attached
    /// [`BatchPredicate`](crate::BatchPredicate) is invalid for the final projection.
    pub fn build(self) -> Result<ParquetRecordBatchStream<R>, ArrowError>
    where
        R: 'static,
    {
        let (scan, window) = self.state.into_scan_state()?;
        let plan = Arc::clone(&scan.plan);
        let batch_size = scan.batch_size;
        let state = if window.is_exhausted() {
            StreamState::Done
        } else {
            let file_len = self.reader.len();
            StreamState::Fetching(FetchState::Idle(Box::new(RgFetcher {
                reader: self.reader,
                machine: RowGroupFetchMachine::new(scan, file_len),
                coalesce: self.coalesce,
            })))
        };
        Ok(ParquetRecordBatchStream {
            plan,
            batch_size,
            window,
            prefetch_row_groups: self.prefetch_row_groups,
            recycled_decoder: None,
            state,
        })
    }
}

/// Owned state moved into the async row-group fetch future so I/O for row group `i + 1`
/// can overlap with CPU decoding of row group `i`.
struct RgFetcher<R> {
    reader: R,
    machine: RowGroupFetchMachine,
    coalesce: CoalesceConfig,
}

type FetchOutput<R> = Result<(Box<RgFetcher<R>>, Option<Box<ActiveRowGroup>>), ArrowError>;
type FetchFuture<R> = Pin<Box<dyn Future<Output = FetchOutput<R>> + Send>>;

enum FetchState<R> {
    /// Fetcher is idle and ready to start the next row group.
    Idle(Box<RgFetcher<R>>),
    /// Row group fetch is currently in flight.
    InFlight(FetchFuture<R>),
    /// Prefetched row group (or EOF / error) completed while decoding the current row group.
    Prefetched(FetchOutput<R>),
}

struct DeferredStreamingState<R> {
    decoder: RowGroupDecoder,
    fetched: common::FetchedChunks,
    spans: VecDeque<DeferredSpan>,
    continuation: DeferredContinuation,
    fetcher: Box<RgFetcher<R>>,
}

/// Explicit lifecycle state of [`ParquetRecordBatchStream`].
///
/// Encoding mid-chunk deferred streaming as [`Self::DecodingDeferredStreaming`] (owning
/// `fetcher` directly) makes overlapping row-group `i + 1` prefetch during a deferred
/// continuation unrepresentable at compile time.
enum StreamState<R> {
    /// Fetching or ready to fetch the next row group / deferred continuation chunk.
    Fetching(FetchState<R>),
    /// Decoding a complete row group (direct or final deferred chunk) while optionally
    /// prefetching row group `i + 1` in `fetch`.
    DecodingPipelined {
        active: Box<ActiveRowGroup>,
        fetch: FetchState<R>,
    },
    /// Decoding an intermediate chunk of a streaming deferred row group; owns `fetcher`
    /// directly so the next chunk resumes immediately when `spans` drains.
    DecodingDeferredStreaming(Box<DeferredStreamingState<R>>),
    /// Stream has reached EOF or terminated after an error.
    Done,
}

impl<R> StreamState<R> {
    const fn label(&self) -> &'static str {
        match self {
            Self::Fetching(FetchState::Idle(_)) => "Fetching(Idle)",
            Self::Fetching(FetchState::InFlight(_)) => "Fetching(InFlight)",
            Self::Fetching(FetchState::Prefetched(_)) => "Fetching(Prefetched)",
            Self::DecodingPipelined { .. } => "DecodingPipelined",
            Self::DecodingDeferredStreaming(_) => "DecodingDeferredStreaming",
            Self::Done => "Done",
        }
    }
}

/// Runtime-agnostic asynchronous Parquet reader implementing [`futures_core::Stream`].
pub struct ParquetRecordBatchStream<R: AsyncFileReader + 'static> {
    plan: Arc<ArrowSchemaPlan>,
    batch_size: usize,
    window: common::RowWindow,
    prefetch_row_groups: bool,
    recycled_decoder: Option<DecoderReuse>,
    state: StreamState<R>,
}

impl<R: AsyncFileReader + 'static> std::fmt::Debug for ParquetRecordBatchStream<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParquetRecordBatchStream")
            .field("batch_size", &self.batch_size)
            .field("prefetch_row_groups", &self.prefetch_row_groups)
            .field("state", &self.state.label())
            .finish_non_exhaustive()
    }
}

impl<R: AsyncFileReader + 'static> ParquetRecordBatchStream<R> {
    /// The Arrow [`SchemaRef`] of every [`RecordBatch`] produced by this stream.
    #[must_use]
    pub fn arrow_schema(&self) -> &SchemaRef {
        self.plan.arrow_schema()
    }

    /// Starts and non-blockingly polls the next row-group fetch while `active` is still
    /// yielding batches, overlapping I/O for row group `i + 1` with CPU decoding of `i`.
    fn drive_prefetch_nonblocking(
        recycled_decoder: &mut Option<DecoderReuse>,
        fetch: FetchState<R>,
        cx: &mut Context<'_>,
    ) -> FetchState<R> {
        let mut fut = match fetch {
            FetchState::Idle(mut fetcher) => {
                if !fetcher.machine.has_more_morsels() {
                    return FetchState::Idle(fetcher);
                }
                if let Some(reuse) = recycled_decoder.take() {
                    fetcher.machine.give_decoder_reuse(reuse);
                }
                Box::pin(drive_fetch_machine(fetcher, None))
            }
            FetchState::InFlight(fut) => fut,
            prefetched @ FetchState::Prefetched(_) => return prefetched,
        };
        match fut.as_mut().poll(cx) {
            Poll::Ready(output) => FetchState::Prefetched(output),
            Poll::Pending => FetchState::InFlight(fut),
        }
    }

    fn finish(&mut self) {
        self.recycled_decoder = None;
        self.state = StreamState::Done;
    }

    /// Applies a completed row-group fetch output into the next [`StreamState`].
    fn apply_fetch_output(
        &mut self,
        output: FetchOutput<R>,
    ) -> Option<Poll<Option<Result<RecordBatch, arrow_schema::ArrowError>>>> {
        match output {
            Ok((fetcher, Some(next_active))) => {
                self.state = match *next_active {
                    ActiveRowGroup::Deferred {
                        decoder,
                        fetched,
                        spans,
                        continuation: Some(continuation),
                    } => StreamState::DecodingDeferredStreaming(Box::new(DeferredStreamingState {
                        decoder,
                        fetched,
                        spans,
                        continuation,
                        fetcher,
                    })),
                    other => StreamState::DecodingPipelined {
                        active: Box::new(other),
                        fetch: FetchState::Idle(fetcher),
                    },
                };
                None
            }
            Ok((_fetcher, None)) => {
                self.finish();
                Some(Poll::Ready(None))
            }
            Err(err) => {
                self.finish();
                Some(Poll::Ready(Some(Err(err.into()))))
            }
        }
    }
    fn poll_deferred_streaming(
        &mut self,
        mut streaming: Box<DeferredStreamingState<R>>,
        row_budget: Option<usize>,
    ) -> Option<Poll<Option<Result<RecordBatch, arrow_schema::ArrowError>>>> {
        if let Some(span) = streaming.spans.pop_front() {
            match streaming
                .decoder
                .finish_deferred_span(&streaming.fetched, span)
            {
                Ok(batch) => {
                    let emitted = self.window.apply(batch);
                    if self.window.is_exhausted() {
                        self.finish();
                    } else {
                        self.state = StreamState::DecodingDeferredStreaming(streaming);
                    }
                    return emitted.map(|out| Poll::Ready(Some(Ok(out))));
                }
                Err(err) => {
                    self.finish();
                    return Some(Poll::Ready(Some(Err(err.into()))));
                }
            }
        }
        streaming.fetcher.machine.start_deferred_continuation(
            streaming.decoder,
            streaming.fetched,
            streaming.continuation,
        );
        self.state = StreamState::Fetching(FetchState::InFlight(Box::pin(drive_fetch_machine(
            streaming.fetcher,
            row_budget,
        ))));
        None
    }
}

impl<R: AsyncFileReader + 'static> Stream for ParquetRecordBatchStream<R> {
    type Item = Result<RecordBatch, arrow_schema::ArrowError>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        loop {
            if this.window.is_exhausted() {
                this.finish();
                return Poll::Ready(None);
            }
            let row_budget = this.window.remaining_rows_needed();
            match std::mem::replace(&mut this.state, StreamState::Done) {
                StreamState::Done => return Poll::Ready(None),
                StreamState::DecodingPipelined { mut active, fetch } => {
                    let fetch = if this.prefetch_row_groups && row_budget.is_none() {
                        Self::drive_prefetch_nonblocking(&mut this.recycled_decoder, fetch, cx)
                    } else {
                        fetch
                    };
                    let max_rows = this.window.next_batch_size(this.batch_size);
                    match active.next_batch(max_rows) {
                        Ok(Some(batch)) => {
                            let emitted = this.window.apply(batch);
                            if this.window.is_exhausted() {
                                this.finish();
                            } else {
                                this.state = StreamState::DecodingPipelined { active, fetch };
                            }
                            if let Some(out) = emitted {
                                return Poll::Ready(Some(Ok(out)));
                            }
                        }
                        Ok(None) => {
                            this.recycled_decoder = Some(active.into_decoder().into_reuse());
                            this.state = StreamState::Fetching(fetch);
                        }
                        Err(err) => {
                            this.finish();
                            return Poll::Ready(Some(Err(err.into())));
                        }
                    }
                }
                StreamState::DecodingDeferredStreaming(streaming) => {
                    if let Some(poll) = this.poll_deferred_streaming(streaming, row_budget) {
                        return poll;
                    }
                }
                StreamState::Fetching(fetch) => match fetch {
                    FetchState::Idle(mut fetcher) => {
                        if let Some(reuse) = this.recycled_decoder.take() {
                            fetcher.machine.give_decoder_reuse(reuse);
                        }
                        this.state = StreamState::Fetching(FetchState::InFlight(Box::pin(
                            drive_fetch_machine(fetcher, row_budget),
                        )));
                    }
                    FetchState::Prefetched(output) => {
                        if let Some(poll) = this.apply_fetch_output(output) {
                            return poll;
                        }
                    }
                    FetchState::InFlight(mut fut) => match fut.as_mut().poll(cx) {
                        Poll::Pending => {
                            this.state = StreamState::Fetching(FetchState::InFlight(fut));
                            return Poll::Pending;
                        }
                        Poll::Ready(output) => {
                            if let Some(poll) = this.apply_fetch_output(output) {
                                return poll;
                            }
                        }
                    },
                },
            }
        }
    }
}

async fn fetch_coalesced<R: AsyncFileReader>(
    reader: &mut R,
    ranges: &[Range<u64>],
    config: CoalesceConfig,
) -> Result<Vec<Bytes>, ArrowError> {
    fetch_coalesced_metered(reader, ranges, config, None).await
}

async fn fetch_coalesced_metered<R: AsyncFileReader>(
    reader: &mut R,
    ranges: &[Range<u64>],
    config: CoalesceConfig,
    metrics: Option<&ArrowReaderMetrics>,
) -> Result<Vec<Bytes>, ArrowError> {
    if ranges.is_empty() {
        return Ok(Vec::new());
    }
    if ranges.iter().all(|range| range.start < range.end) {
        let coalesced = coalesce_ranges(ranges, config);
        let fetch_ranges = coalesced.fetch_ranges();
        debug_assert!(
            fetch_ranges.iter().all(|range| range.start < range.end),
            "coalesced fetch ranges must be non-empty"
        );
        let fetched = reader.get_byte_ranges(fetch_ranges).await?;
        if let Some(metrics) = metrics {
            let total: u64 = fetched.iter().map(|b| b.len() as u64).sum();
            metrics.record_bytes_scanned(total);
        }
        return coalesced.scatter(&fetched);
    }

    // Defensively filter out zero-length (`start == end`) ranges before coalescing or
    // calling `AsyncFileReader::get_byte_ranges`, returning empty `Bytes` for them so
    // HTTP/object-store backends never receive invalid empty range requests and zero-length
    // ranges cannot pull unrelated neighbors into a coalesced read.
    let mut non_empty_indices = Vec::with_capacity(ranges.len());
    let mut non_empty_ranges = Vec::with_capacity(ranges.len());
    for (idx, range) in ranges.iter().enumerate() {
        match range.start.cmp(&range.end) {
            Ordering::Less => {
                non_empty_indices.push(idx);
                non_empty_ranges.push(range.clone());
            }
            Ordering::Equal => {
                // Zero-length range: left as `Bytes::new()` in `out` with no I/O.
            }
            Ordering::Greater => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!("byte range {}..{} is inverted", range.start, range.end),
                )
                .into());
            }
        }
    }

    let mut out = vec![Bytes::new(); ranges.len()];
    if non_empty_ranges.is_empty() {
        return Ok(out);
    }
    let coalesced = coalesce_ranges(&non_empty_ranges, config);
    let fetch_ranges = coalesced.fetch_ranges();
    debug_assert!(
        fetch_ranges.iter().all(|range| range.start < range.end),
        "coalesced fetch ranges must be non-empty"
    );
    let fetched = reader.get_byte_ranges(fetch_ranges).await?;
    if let Some(metrics) = metrics {
        let total: u64 = fetched.iter().map(|b| b.len() as u64).sum();
        metrics.record_bytes_scanned(total);
    }
    let scattered = coalesced.scatter(&fetched)?;
    for (orig_idx, bytes) in non_empty_indices.into_iter().zip(scattered) {
        out[orig_idx] = bytes;
    }
    Ok(out)
}

async fn drive_fetch_machine<R: AsyncFileReader>(
    mut fetcher: Box<RgFetcher<R>>,
    row_budget: Option<usize>,
) -> FetchOutput<R> {
    loop {
        match fetcher.machine.step(row_budget)? {
            FetchStep::NeedBytes(ranges) => {
                let buffers = fetch_coalesced_metered(
                    &mut fetcher.reader,
                    &ranges,
                    fetcher.coalesce,
                    fetcher.machine.metrics(),
                )
                .await?;
                fetcher.machine.feed(buffers, false)?;
            }
            FetchStep::Ready(active) => return Ok((fetcher, Some(active))),
            FetchStep::Finished => return Ok((fetcher, None)),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::task::Waker;

    use super::*;

    struct StrictMockReader {
        data: Bytes,
        calls: Vec<Vec<Range<u64>>>,
    }

    impl StrictMockReader {
        fn new(len: usize) -> Self {
            let data: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            Self {
                data: Bytes::from(data),
                calls: Vec::new(),
            }
        }
    }

    impl AsyncFileReader for StrictMockReader {
        fn len(&self) -> u64 {
            self.data.len() as u64
        }

        fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, Result<Bytes, ArrowError>> {
            assert!(
                range.start < range.end,
                "get_bytes called with empty or inverted range: {range:?}"
            );
            ready_get_bytes(&self.data, range)
        }

        fn get_byte_ranges(
            &mut self,
            ranges: Vec<Range<u64>>,
        ) -> BoxFuture<'_, Result<Vec<Bytes>, ArrowError>> {
            assert!(
                !ranges.is_empty(),
                "get_byte_ranges called with empty range list"
            );
            for range in &ranges {
                assert!(
                    range.start < range.end,
                    "get_byte_ranges called with empty or inverted range: {range:?}"
                );
            }
            self.calls.push(ranges.clone());
            ready_get_byte_ranges(&self.data, ranges)
        }
    }

    fn poll_now<F: Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let mut cx = Context::from_waker(Waker::noop());
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(output) => output,
            Poll::Pending => panic!("in-memory future unexpectedly returned Poll::Pending"),
        }
    }

    #[test]
    fn fetch_coalesced_skips_zero_length_ranges_without_io() -> Result<(), ArrowError> {
        let mut reader = StrictMockReader::new(256);

        let all_empty = poll_now(fetch_coalesced(
            &mut reader,
            &[0..0, 64..64],
            CoalesceConfig::default(),
        ))?;
        assert_eq!(all_empty, vec![Bytes::new(), Bytes::new()]);
        assert!(
            reader.calls.is_empty(),
            "zero-length ranges must not invoke get_byte_ranges"
        );

        // Mixed zero-length and non-empty ranges: `0..0` must not be coalesced with `100..120`.
        let mixed = poll_now(fetch_coalesced(
            &mut reader,
            &[0..0, 100..120, 120..120, 140..150],
            CoalesceConfig::new().with_max_gap_bytes(16),
        ))?;
        assert_eq!(mixed.len(), 4);
        assert!(mixed[0].is_empty());
        assert_eq!(mixed[1].as_ref(), &reader.data[100..120]);
        assert!(mixed[2].is_empty());
        assert_eq!(mixed[3].as_ref(), &reader.data[140..150]);
        assert_eq!(reader.calls, vec![vec![100..120, 140..150]]);

        // Inverted range returns an error without invoking `get_byte_ranges`.
        let prev_calls = reader.calls.len();
        let inverted = poll_now(fetch_coalesced(
            &mut reader,
            &[Range { start: 20, end: 10 }],
            CoalesceConfig::default(),
        ));
        assert!(
            matches!(inverted, Err(ArrowError::Io(_))),
            "expected IO error for inverted range, got {inverted:?}"
        );
        assert_eq!(reader.calls.len(), prev_calls);
        Ok(())
    }
}
