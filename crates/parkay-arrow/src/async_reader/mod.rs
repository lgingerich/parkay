//! Runtime-agnostic asynchronous Parquet reader layered over [`RowGroupDecoder`].
//!
//! [`ParquetRecordBatchStreamBuilder`] and [`ParquetRecordBatchStream`] work with any
//! async runtime (`tokio`, `smol`, `async-std`, custom executors) by depending only on
//! [`std::future::Future`] and [`futures_core::Stream`]. Nearby byte ranges within each
//! row group are coalesced via [`CoalesceConfig`], and row group `i + 1` can be
//! prefetched concurrently while row group `i` is decoded into Arrow [`RecordBatch`]es.

mod coalesce;

use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use bytes::Bytes;
use futures_core::Stream;
use parkay::Limits;
use parkay::column::ChunkBytes;
use parkay::metadata::{Metadata, Schema as ParquetSchema};
use parkay::pruning::OffsetIndex;

pub use self::coalesce::CoalesceConfig;
use self::coalesce::coalesce_ranges;
use crate::ArrowError;
use crate::decoder::{ChunkDataSource, CompiledBatchPredicate, DeferredSpan, RowGroupDecoder};
use crate::filter::pipeline::{FilterStep, RowGroupFilterController, RowGroupFilterPlan};
use crate::filter::{BatchPredicate, CompiledFilter, DynamicRowFilter, RowFilter};
use crate::reader::{DEFAULT_BATCH_SIZE, ParquetFile, RowGroupMorsel, common, morsel, slice_range};
use crate::schema::{ArrowSchemaOptions, ArrowSchemaPlan, Projection};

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

impl AsyncFileReader for Bytes {
    #[inline]
    fn len(&self) -> u64 {
        self.len() as u64
    }

    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, Result<Bytes, ArrowError>> {
        let res = slice_range(self.len(), range).map(|bounds| self.slice(bounds));
        Box::pin(std::future::ready(res))
    }

    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, Result<Vec<Bytes>, ArrowError>> {
        let res = ranges
            .into_iter()
            .map(|range| slice_range(self.len(), range).map(|bounds| self.slice(bounds)))
            .collect();
        Box::pin(std::future::ready(res))
    }
}

impl AsyncFileReader for Vec<u8> {
    #[inline]
    fn len(&self) -> u64 {
        self.len() as u64
    }

    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, Result<Bytes, ArrowError>> {
        let res =
            slice_range(self.len(), range).map(|bounds| Bytes::copy_from_slice(&self[bounds]));
        Box::pin(std::future::ready(res))
    }

    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, Result<Vec<Bytes>, ArrowError>> {
        let res = ranges
            .into_iter()
            .map(|range| {
                slice_range(self.len(), range).map(|bounds| Bytes::copy_from_slice(&self[bounds]))
            })
            .collect();
        Box::pin(std::future::ready(res))
    }
}

impl AsyncFileReader for Arc<[u8]> {
    #[inline]
    fn len(&self) -> u64 {
        <[u8]>::len(self) as u64
    }

    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, Result<Bytes, ArrowError>> {
        let res = slice_range(<[u8]>::len(self), range)
            .map(|bounds| Bytes::copy_from_slice(&self[bounds]));
        Box::pin(std::future::ready(res))
    }

    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, Result<Vec<Bytes>, ArrowError>> {
        let res = ranges
            .into_iter()
            .map(|range| {
                slice_range(<[u8]>::len(self), range)
                    .map(|bounds| Bytes::copy_from_slice(&self[bounds]))
            })
            .collect();
        Box::pin(std::future::ready(res))
    }
}

/// Builder configuring an asynchronous [`ParquetRecordBatchStream`].
///
/// Mirrors [`ParquetRecordBatchReaderBuilder`](crate::ParquetRecordBatchReaderBuilder):
/// opens the footer once with a speculative tail read, exposes the resolved Arrow schema
/// and Parquet metadata before reading any data pages, and lets callers configure batch
/// size, column projection, row-group selection, [`RowFilter`] pushdown, byte-range
/// coalescing, and pipelined row-group prefetching.
pub struct ParquetRecordBatchStreamBuilder<R> {
    reader: R,
    metadata: Arc<Metadata>,
    parquet_schema: Arc<ParquetSchema>,
    plan: Arc<ArrowSchemaPlan>,
    limits: Limits,
    batch_size: usize,
    row_selection: common::RowGroupSelection,
    preloaded_offset_indexes: HashMap<(u32, u32), OffsetIndex>,
    filter: Option<(RowFilter, CompiledFilter)>,
    dynamic_filter: Option<Arc<dyn DynamicRowFilter>>,
    batch_predicates: Vec<Arc<dyn BatchPredicate>>,
    verify_checksums: bool,
    coalesce: CoalesceConfig,
    prefetch_row_groups: bool,
}

impl<R> std::fmt::Debug for ParquetRecordBatchStreamBuilder<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParquetRecordBatchStreamBuilder")
            .field("batch_size", &self.batch_size)
            .field("row_selection", &self.row_selection)
            .field("has_filter", &self.filter.is_some())
            .field("has_dynamic_filter", &self.dynamic_filter.is_some())
            .field("batch_predicates_count", &self.batch_predicates.len())
            .field("verify_checksums", &self.verify_checksums)
            .field("coalesce", &self.coalesce)
            .field("prefetch_row_groups", &self.prefetch_row_groups)
            .finish_non_exhaustive()
    }
}

impl<R: AsyncFileReader> ParquetRecordBatchStreamBuilder<R> {
    /// Opens a Parquet file from `reader` with default [`Limits`] and
    /// [`ArrowSchemaOptions`].
    ///
    /// # Errors
    ///
    /// Returns an error if reading the footer fails or the schema is invalid.
    pub async fn try_new(reader: R) -> Result<Self, ArrowError> {
        Self::try_new_with_options(reader, Limits::new(), ArrowSchemaOptions::new()).await
    }

    /// Opens a Parquet file from `reader` with explicit `limits` and `options`.
    ///
    /// # Errors
    ///
    /// Returns an error if reading the footer fails or the schema is invalid.
    pub async fn try_new_with_options(
        mut reader: R,
        limits: Limits,
        options: ArrowSchemaOptions,
    ) -> Result<Self, ArrowError> {
        let file = ParquetFile::open_async(&mut reader, limits, options).await?;
        Ok(Self::from_file(reader, file))
    }

    /// Creates a stream builder from an already-opened [`ParquetFile`] without performing
    /// any footer I/O, Thrift parsing, or schema compilation.
    #[must_use]
    pub fn from_file(reader: R, file: ParquetFile) -> Self {
        let (metadata, parquet_schema, plan, limits, verify_checksums) = file.into_parts();
        Self {
            reader,
            metadata,
            parquet_schema,
            plan,
            limits,
            batch_size: DEFAULT_BATCH_SIZE,
            row_selection: common::RowGroupSelection::All,
            preloaded_offset_indexes: HashMap::new(),
            filter: None,
            dynamic_filter: None,
            batch_predicates: Vec::new(),
            verify_checksums,
            coalesce: CoalesceConfig::default(),
            prefetch_row_groups: true,
        }
    }

    /// Sets the maximum number of rows per emitted [`RecordBatch`] (default: `8192`).
    ///
    /// Must be at least `1`; [`Self::build`] returns [`ArrowError::InvalidBatchSize`] if
    /// set to `0`.
    #[must_use]
    pub const fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }

    /// Applies a column [`Projection`], updating [`Self::arrow_schema`] immediately.
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::InvalidProjection`] if the projection is invalid.
    pub fn with_projection(mut self, projection: &Projection) -> Result<Self, ArrowError> {
        self.plan = Arc::new(self.plan.project(projection)?);
        Ok(self)
    }

    /// Restricts reading to the specified row group indices (in the given order).
    ///
    /// Supersedes any previous [`Self::with_row_groups`], [`Self::with_morsels`], or
    /// [`Self::with_byte_range`] call.
    #[must_use]
    pub fn with_row_groups(mut self, row_groups: impl IntoIterator<Item = u32>) -> Self {
        self.row_selection = common::RowGroupSelection::RowGroups(row_groups.into_iter().collect());
        self.preloaded_offset_indexes.clear();
        self
    }

    /// Restricts reading to the specified sub-row-group [`RowGroupMorsel`]s (in the given
    /// order).
    ///
    /// Supersedes any previous [`Self::with_row_groups`], [`Self::with_morsels`], or
    /// [`Self::with_byte_range`] call.
    #[must_use]
    pub fn with_morsels(mut self, morsels: impl IntoIterator<Item = RowGroupMorsel>) -> Self {
        self.row_selection = common::RowGroupSelection::Morsels(morsels.into_iter().collect());
        self.preloaded_offset_indexes.clear();
        self
    }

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
            &self.metadata,
            &self.row_selection,
            self.plan.leaf_columns(),
            target_rows,
            self.reader.len(),
            &self.limits,
        )?;
        let fetched = fetch_coalesced(&mut self.reader, &pending_ranges, self.coalesce).await?;
        morsel::finish_morsel_plan(groups, fetched, target_rows, &self.limits)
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
        self.preloaded_offset_indexes.clear();
        if range.end <= range.start {
            self.row_selection = common::RowGroupSelection::Morsels(Vec::new());
            return Ok(self);
        }
        let (planned, pending_ranges) = morsel::classify_row_groups_in_range(
            &self.metadata,
            self.plan.leaf_columns(),
            range.start,
            range.end,
            self.reader.len(),
            &self.limits,
        )?;
        let fetched = fetch_coalesced(&mut self.reader, &pending_ranges, self.coalesce).await?;
        let (morsels, preloaded) =
            morsel::finish_byte_range_plan(planned, fetched, range.start, range.end, &self.limits)?;
        self.row_selection = common::RowGroupSelection::Morsels(morsels);
        self.preloaded_offset_indexes = preloaded;
        Ok(self)
    }

    /// Attaches a [`RowFilter`] enabling row-group statistics pruning, Bloom-filter
    /// pruning, page-index pruning, and late-materialization row-level filtering.
    ///
    /// Filter columns do not need to be included in the active [`Projection`].
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::InvalidFilter`] if any filter references an unknown or
    /// repeated column.
    pub fn with_filter(mut self, filter: &RowFilter) -> Result<Self, ArrowError> {
        if filter.is_empty() {
            self.filter = None;
        } else {
            let compiled = CompiledFilter::try_new(filter, &self.parquet_schema, &self.metadata)?;
            self.filter = Some((filter.clone(), compiled));
        }
        Ok(self)
    }

    /// Attaches a [`DynamicRowFilter`] queried before each row group to tighten
    /// row-group statistics, Bloom-filter, page-index, and late-materialization
    /// predicates as execution progresses (for example, `DataFusion` `TopK` or hash-join
    /// dynamic filter pushdown).
    ///
    /// Combined conjunctively (`AND`) with any static [`RowFilter`] attached via
    /// [`Self::with_filter`].
    ///
    /// Note: when [`Self::with_prefetch_row_groups`] is enabled (the default), row group
    /// `i + 1` snapshots this filter as soon as prefetching starts while row group `i` is
    /// still yielding batches, delaying filter tightening by up to one row group. Pass
    /// `with_prefetch_row_groups(false)` if immediate per-row-group tightening is
    /// preferred over I/O-compute overlap.
    #[must_use]
    pub fn with_dynamic_filter(mut self, filter: Arc<dyn DynamicRowFilter>) -> Self {
        self.dynamic_filter = Some(filter);
        self
    }

    /// Appends an arbitrary [`BatchPredicate`] evaluated during late-materialization
    /// filtering on the active projected [`Self::arrow_schema`].
    ///
    /// Multiple calls accumulate conjunctive (`AND`) predicates in registration order.
    /// Predicates are validated against the final projection when [`Self::build`] is called,
    /// so [`Self::add_batch_predicate`] and [`Self::with_projection`] may be called in any
    /// order.
    #[must_use]
    pub fn add_batch_predicate(mut self, predicate: Arc<dyn BatchPredicate>) -> Self {
        self.batch_predicates.push(predicate);
        self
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

    /// The resolved Arrow [`SchemaRef`] (reflecting any projection already applied).
    #[must_use]
    pub fn arrow_schema(&self) -> &SchemaRef {
        self.plan.arrow_schema()
    }

    /// The opened Parquet [`Metadata`].
    #[must_use]
    pub fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    /// The opened Parquet [`ParquetSchema`].
    #[must_use]
    pub fn parquet_schema(&self) -> &ParquetSchema {
        &self.parquet_schema
    }

    /// The compiled [`ArrowSchemaPlan`].
    #[must_use]
    pub fn plan(&self) -> &ArrowSchemaPlan {
        &self.plan
    }

    /// Builds an asynchronous [`ParquetRecordBatchStream`].
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::InvalidBatchSize`] if `batch_size` is `0`,
    /// [`ArrowError::InvalidRowGroup`] if any requested row group index is out of range,
    /// [`ArrowError::InvalidRowSelection`] if any [`RowGroupMorsel`] row range is inverted
    /// or out of bounds, or [`ArrowError::InvalidFilter`] if any attached [`BatchPredicate`]
    /// is invalid for the final projection.
    pub fn build(self) -> Result<ParquetRecordBatchStream<R>, ArrowError>
    where
        R: 'static,
    {
        if self.batch_size == 0 {
            return Err(ArrowError::InvalidBatchSize {
                batch_size: self.batch_size,
            });
        }
        let batch_predicates = self
            .batch_predicates
            .into_iter()
            .map(|predicate| {
                CompiledBatchPredicate::try_new(&self.plan, &self.parquet_schema, predicate)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let morsels = common::resolve_morsels(self.row_selection, &self.metadata)?;
        let filter = RowGroupFilterController::new(
            self.filter,
            self.dynamic_filter,
            &self.plan,
            &self.parquet_schema,
            self.verify_checksums,
        );
        let plan = self.plan;
        let batch_size = self.batch_size;
        let fetcher = Box::new(RgFetcher {
            reader: self.reader,
            metadata: self.metadata,
            parquet_schema: self.parquet_schema,
            plan: Arc::clone(&plan),
            limits: self.limits,
            batch_size,
            morsels,
            next_morsel_pos: 0,
            preloaded_offset_indexes: self.preloaded_offset_indexes,
            filter,
            batch_predicates,
            coalesce: self.coalesce,
        });
        Ok(ParquetRecordBatchStream {
            plan,
            batch_size,
            prefetch_row_groups: self.prefetch_row_groups,
            active: None,
            fetch_state: FetchState::Idle(fetcher),
        })
    }
}

/// Fetched column chunks (contiguous or sparse page ranges) for a single row group,
/// backed by [`Bytes`] slices sorted by starting file offset per column.
struct FetchedRowGroup {
    chunks: HashMap<u32, Vec<(u64, Bytes)>>,
}

impl FetchedRowGroup {
    fn new(chunks: HashMap<u32, Vec<(u64, Bytes)>>) -> Self {
        debug_assert!(
            chunks
                .values()
                .all(|slices| slices.windows(2).all(|w| w[0].0 <= w[1].0)),
            "FetchedRowGroup column slices must be sorted by ascending start offset"
        );
        Self { chunks }
    }
}

impl ChunkDataSource for FetchedRowGroup {
    #[inline]
    fn chunk_bytes(&self, column: u32) -> Option<ChunkBytes<'_>> {
        common::slice_first(self.chunks.get(&column)?)
    }

    #[inline]
    fn chunk_bytes_at(&self, column: u32, offset: u64) -> Option<ChunkBytes<'_>> {
        common::slice_at(self.chunks.get(&column)?, offset)
    }

    #[inline]
    fn chunk_bytes_owned_at(&self, column: u32, offset: u64, len: usize) -> Option<Bytes> {
        common::slice_owned_at(self.chunks.get(&column)?, offset, len)
    }
}

/// Active row-group decoder paired with its fetched column chunk bytes.
enum ActiveRowGroup {
    Direct {
        decoder: RowGroupDecoder,
        fetched: FetchedRowGroup,
    },
    Deferred {
        decoder: RowGroupDecoder,
        fetched: FetchedRowGroup,
        spans: VecDeque<DeferredSpan>,
    },
}

impl ActiveRowGroup {
    fn next_batch(&mut self, batch_size: usize) -> Result<Option<RecordBatch>, ArrowError> {
        match self {
            Self::Direct { decoder, fetched } => decoder.next_batch(fetched, batch_size),
            Self::Deferred {
                decoder,
                fetched,
                spans,
            } => {
                let Some(span) = spans.pop_front() else {
                    return Ok(None);
                };
                decoder.finish_deferred_span(fetched, span).map(Some)
            }
        }
    }
}

/// Owned state moved into the async row-group fetch future so I/O for row group `i + 1`
/// can overlap with CPU decoding of row group `i`.
struct RgFetcher<R> {
    reader: R,
    metadata: Arc<Metadata>,
    parquet_schema: Arc<ParquetSchema>,
    plan: Arc<ArrowSchemaPlan>,
    limits: Limits,
    batch_size: usize,
    morsels: Vec<common::ResolvedMorsel>,
    next_morsel_pos: usize,
    preloaded_offset_indexes: HashMap<(u32, u32), OffsetIndex>,
    filter: RowGroupFilterController,
    batch_predicates: Vec<CompiledBatchPredicate>,
    coalesce: CoalesceConfig,
}

type FetchOutput<R> = Result<(Box<RgFetcher<R>>, Option<Box<ActiveRowGroup>>), ArrowError>;
type FetchFuture<R> = Pin<Box<dyn Future<Output = FetchOutput<R>> + Send>>;

enum FetchState<R> {
    /// Fetcher is idle and ready to start the next row group.
    Idle(Box<RgFetcher<R>>),
    /// Row group fetch is currently in flight.
    InFlight(FetchFuture<R>),
    /// Prefetched row group (or EOF / error) completed while `active` was still yielding.
    Prefetched(FetchOutput<R>),
    /// Stream has reached EOF or terminated after an error.
    Done,
}

/// Runtime-agnostic asynchronous Parquet reader implementing [`futures_core::Stream`].
pub struct ParquetRecordBatchStream<R: AsyncFileReader + 'static> {
    plan: Arc<ArrowSchemaPlan>,
    batch_size: usize,
    prefetch_row_groups: bool,
    active: Option<Box<ActiveRowGroup>>,
    fetch_state: FetchState<R>,
}

impl<R: AsyncFileReader + 'static> std::fmt::Debug for ParquetRecordBatchStream<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = match &self.fetch_state {
            FetchState::Idle(_) => "Idle",
            FetchState::InFlight(_) => "InFlight",
            FetchState::Prefetched(_) => "Prefetched",
            FetchState::Done => "Done",
        };
        f.debug_struct("ParquetRecordBatchStream")
            .field("batch_size", &self.batch_size)
            .field("prefetch_row_groups", &self.prefetch_row_groups)
            .field("has_active_row_group", &self.active.is_some())
            .field("fetch_state", &state)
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
    fn drive_prefetch_nonblocking(&mut self, cx: &mut Context<'_>) {
        let mut fut = match std::mem::replace(&mut self.fetch_state, FetchState::Done) {
            FetchState::Idle(fetcher) => {
                if fetcher.next_morsel_pos >= fetcher.morsels.len() {
                    return;
                }
                Box::pin(fetch_next_row_group(fetcher))
            }
            FetchState::InFlight(fut) => fut,
            other @ (FetchState::Prefetched(_) | FetchState::Done) => {
                self.fetch_state = other;
                return;
            }
        };
        match fut.as_mut().poll(cx) {
            Poll::Ready(output) => {
                self.fetch_state = FetchState::Prefetched(output);
            }
            Poll::Pending => {
                self.fetch_state = FetchState::InFlight(fut);
            }
        }
    }

    /// Transitions the stream to a permanently stopped state after an error.
    fn fail(&mut self) {
        self.active = None;
        self.fetch_state = FetchState::Done;
    }

    /// Applies a completed row-group fetch output when `self.active` is `None`.
    fn apply_fetch_output(
        &mut self,
        output: FetchOutput<R>,
    ) -> Option<Poll<Option<Result<RecordBatch, arrow_schema::ArrowError>>>> {
        match output {
            Ok((fetcher, Some(next_active))) => {
                self.active = Some(next_active);
                self.fetch_state = FetchState::Idle(fetcher);
                None
            }
            Ok((_fetcher, None)) => {
                self.fetch_state = FetchState::Done;
                Some(Poll::Ready(None))
            }
            Err(err) => {
                self.fail();
                Some(Poll::Ready(Some(Err(err.into()))))
            }
        }
    }
}

impl<R: AsyncFileReader + 'static> Stream for ParquetRecordBatchStream<R> {
    type Item = Result<RecordBatch, arrow_schema::ArrowError>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        loop {
            if this.active.is_some() && this.prefetch_row_groups {
                this.drive_prefetch_nonblocking(cx);
            }

            if let Some(ref mut active) = this.active {
                match active.next_batch(this.batch_size) {
                    Ok(Some(batch)) => return Poll::Ready(Some(Ok(batch))),
                    Ok(None) => {
                        this.active = None;
                    }
                    Err(err) => {
                        this.fail();
                        return Poll::Ready(Some(Err(err.into())));
                    }
                }
            }

            match std::mem::replace(&mut this.fetch_state, FetchState::Done) {
                FetchState::Done => return Poll::Ready(None),
                FetchState::Idle(fetcher) => {
                    this.fetch_state =
                        FetchState::InFlight(Box::pin(fetch_next_row_group(fetcher)));
                }
                FetchState::Prefetched(output) => {
                    if let Some(poll) = this.apply_fetch_output(output) {
                        return poll;
                    }
                }
                FetchState::InFlight(mut fut) => match fut.as_mut().poll(cx) {
                    Poll::Pending => {
                        this.fetch_state = FetchState::InFlight(fut);
                        return Poll::Pending;
                    }
                    Poll::Ready(output) => {
                        if let Some(poll) = this.apply_fetch_output(output) {
                            return poll;
                        }
                    }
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
    if ranges.is_empty() {
        return Ok(Vec::new());
    }
    let coalesced = coalesce_ranges(ranges, config);
    let fetched = reader.get_byte_ranges(coalesced.fetch_ranges()).await?;
    coalesced.scatter(&fetched)
}

async fn fetch_next_row_group<R: AsyncFileReader>(
    mut fetcher: Box<RgFetcher<R>>,
) -> FetchOutput<R> {
    'rg: loop {
        let Some(morsel) = fetcher.morsels.get(fetcher.next_morsel_pos).cloned() else {
            return Ok((fetcher, None));
        };
        fetcher.next_morsel_pos += 1;
        let rg_idx = morsel.row_group;

        let Some(filter_plan) = run_filter_machine(&mut fetcher, rg_idx, morsel.sub_range).await?
        else {
            continue 'rg;
        };
        let RowGroupFilterPlan {
            selection,
            prefetched_chunks,
            mut offset_indexes,
            deferred_filters,
        } = filter_plan;
        common::seed_preloaded_offset_indexes(
            &mut fetcher.preloaded_offset_indexes,
            rg_idx,
            &mut offset_indexes,
        );

        let mut decoder = common::prepare_row_group_decoder(
            Arc::clone(&fetcher.plan),
            Arc::clone(&fetcher.parquet_schema),
            &fetcher.metadata,
            rg_idx,
            &fetcher.limits,
            common::RowGroupDecodeConfig {
                selection,
                deferred_filters,
                batch_predicates: &fetcher.batch_predicates,
            },
        )?;
        if decoder.has_deferred_filters() {
            if let Some(active) = fetch_two_phase_deferred_row_group(
                &mut fetcher,
                rg_idx,
                decoder,
                offset_indexes,
                &prefetched_chunks,
            )
            .await?
            {
                return Ok((fetcher, Some(active)));
            }
            continue 'rg;
        }

        if decoder.has_selection() {
            let plan = Arc::clone(&fetcher.plan);
            load_offset_indexes_async(
                &mut fetcher,
                plan.leaf_columns(),
                rg_idx,
                decoder.row_group_rows(),
                &mut offset_indexes,
            )
            .await?;
            if !offset_indexes.is_empty() {
                decoder = decoder.with_offset_indexes(offset_indexes);
            }
        }

        let ranges = decoder.required_byte_ranges()?;
        let chunk_data = fetch_ranges_async(&mut fetcher, ranges, &prefetched_chunks).await?;
        return Ok((
            fetcher,
            Some(Box::new(ActiveRowGroup::Direct {
                decoder,
                fetched: chunk_data,
            })),
        ));
    }
}

async fn fetch_two_phase_deferred_row_group<R: AsyncFileReader>(
    fetcher: &mut RgFetcher<R>,
    rg_idx: u32,
    mut decoder: RowGroupDecoder,
    mut offset_indexes: HashMap<u32, OffsetIndex>,
    prefetched_chunks: &HashMap<u32, (u64, Bytes)>,
) -> Result<Option<Box<ActiveRowGroup>>, ArrowError> {
    // Phase 1: fetch Stage 4b filter columns only (and their OffsetIndexes if Stage 4a
    // produced a selection bitmask), evaluate deferred windows, and drop filter buffers.
    let filter_cols = decoder.filter_columns();
    if decoder.has_selection() {
        load_offset_indexes_async(
            fetcher,
            &filter_cols,
            rg_idx,
            decoder.row_group_rows(),
            &mut offset_indexes,
        )
        .await?;
    }
    let mut filter_ois = HashMap::new();
    for &col in &filter_cols {
        if let Some(oi) = offset_indexes.remove(&col) {
            filter_ois.insert(col, oi);
        }
    }
    if !filter_ois.is_empty() {
        decoder.extend_offset_indexes(filter_ois);
    }

    let filter_ranges = decoder.required_byte_ranges_for_columns(&filter_cols)?;
    let filter_fetched = fetch_ranges_async(fetcher, filter_ranges, prefetched_chunks).await?;

    let mut spans = Vec::new();
    while let Some(span) = decoder.next_deferred_span(&filter_fetched, fetcher.batch_size)? {
        spans.push(span);
    }
    drop(filter_fetched);

    if spans.is_empty() {
        return Ok(None);
    }

    // Phase 2: fetch payload OffsetIndexes and only the surviving payload pages in one
    // coalesced `get_byte_ranges` call.
    let payload_cols = decoder.payload_columns();
    load_offset_indexes_async(
        fetcher,
        &payload_cols,
        rg_idx,
        decoder.row_group_rows(),
        &mut offset_indexes,
    )
    .await?;
    if !offset_indexes.is_empty() {
        decoder.extend_offset_indexes(offset_indexes);
    }

    let payload_ranges = decoder.required_payload_byte_ranges(&spans)?;
    let payload_fetched = fetch_ranges_async(fetcher, payload_ranges, prefetched_chunks).await?;
    Ok(Some(Box::new(ActiveRowGroup::Deferred {
        decoder,
        fetched: payload_fetched,
        spans: VecDeque::from(spans),
    })))
}

async fn run_filter_machine<R: AsyncFileReader>(
    fetcher: &mut RgFetcher<R>,
    rg_idx: u32,
    sub_range: Option<Range<u32>>,
) -> Result<Option<RowGroupFilterPlan>, ArrowError> {
    let Some(filter) = fetcher.filter.prepare_for_row_group(
        &fetcher.metadata,
        &fetcher.parquet_schema,
        &fetcher.plan,
    )?
    else {
        let selection = common::selection_for_sub_range(&fetcher.metadata, rg_idx, sub_range)?;
        return Ok(Some(RowGroupFilterPlan {
            selection,
            ..RowGroupFilterPlan::default()
        }));
    };
    let file_len = fetcher.reader.len();
    let mut step = filter.start(
        &fetcher.metadata,
        &fetcher.parquet_schema,
        rg_idx,
        sub_range,
        file_len,
        &fetcher.limits,
    )?;
    loop {
        match step {
            FilterStep::NeedBytes(ranges) => {
                let buffers =
                    fetch_coalesced(&mut fetcher.reader, &ranges, fetcher.coalesce).await?;
                step = filter.feed(buffers, &fetcher.parquet_schema, &fetcher.limits)?;
            }
            FilterStep::Skip => return Ok(None),
            FilterStep::Done(plan) => return Ok(Some(plan)),
        }
    }
}

async fn load_offset_indexes_async<R: AsyncFileReader>(
    fetcher: &mut RgFetcher<R>,
    cols: &[u32],
    row_group_index: u32,
    row_group_rows: u64,
    offset_indexes: &mut HashMap<u32, OffsetIndex>,
) -> Result<(), ArrowError> {
    let to_fetch = common::plan_offset_index_fetches(
        &fetcher.metadata,
        cols,
        row_group_index,
        &fetcher.limits,
        offset_indexes,
    )?;
    if to_fetch.is_empty() {
        return Ok(());
    }
    let (fetch_cols, fetch_ranges): (Vec<u32>, Vec<Range<u64>>) = to_fetch.into_iter().unzip();
    let buffers = fetch_coalesced(&mut fetcher.reader, &fetch_ranges, fetcher.coalesce).await?;
    common::decode_projected_offset_indexes(
        &fetch_cols,
        buffers,
        row_group_rows,
        &fetcher.limits,
        offset_indexes,
    )
}

async fn fetch_ranges_async<R: AsyncFileReader>(
    fetcher: &mut RgFetcher<R>,
    ranges: Vec<(u32, Range<u64>)>,
    prefetched_chunks: &HashMap<u32, (u64, Bytes)>,
) -> Result<FetchedRowGroup, ArrowError> {
    let (mut chunks, to_fetch) = common::partition_required_ranges(ranges, prefetched_chunks);

    if !to_fetch.is_empty() {
        let fetch_ranges: Vec<Range<u64>> =
            to_fetch.iter().map(|(_, range)| range.clone()).collect();
        let buffers = fetch_coalesced(&mut fetcher.reader, &fetch_ranges, fetcher.coalesce).await?;
        for ((col, range), bytes) in to_fetch.into_iter().zip(buffers) {
            chunks.entry(col).or_default().push((range.start, bytes));
        }
    }

    Ok(FetchedRowGroup::new(chunks))
}
