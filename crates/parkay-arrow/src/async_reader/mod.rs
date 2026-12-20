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
use parkay::column::ChunkBytes;
use parkay::metadata::{Metadata, Schema as ParquetSchema};
use parkay::pruning::OffsetIndex;

pub use self::coalesce::CoalesceConfig;
use self::coalesce::coalesce_ranges;
use crate::ArrowError;
use crate::decoder::{ChunkDataSource, DecoderReuse, DeferredSpan, RowGroupDecoder};
use crate::filter::pipeline::{FilterStep, RowGroupFilterPlan};
use crate::filter::{BatchPredicate, DynamicRowFilter, RowFilter};
use crate::reader::{
    ArrowReaderMetrics, ArrowReaderOptions, ChunkReader, ParquetFile, RowGroupMorsel, common,
    morsel,
};
use crate::schema::{ArrowSchemaPlan, Projection};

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
/// size, column projection, row-group selection, [`RowFilter`] pushdown, byte-range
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
    ///
    /// For unfiltered scans, leading row groups and pages before `offset` are skipped
    /// without reading or decoding their column chunks.
    #[must_use]
    pub const fn with_offset(mut self, offset: usize) -> Self {
        self.state.offset = offset;
        self
    }

    /// Stops after emitting at most `limit` output rows (after any [`Self::with_offset`]
    /// and attached filters).
    ///
    /// Trailing row groups past `limit` are never fetched or decoded. Passing `0` yields
    /// an empty stream without performing any row-group I/O.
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
    /// Supersedes any previous [`Self::with_row_groups`], [`Self::with_morsels`], or
    /// [`Self::with_byte_range`] call.
    #[must_use]
    pub fn with_row_groups(mut self, row_groups: impl IntoIterator<Item = u32>) -> Self {
        self.state.set_row_groups(row_groups);
        self
    }

    /// Restricts reading to the specified sub-row-group [`RowGroupMorsel`]s (in the given
    /// order).
    ///
    /// Supersedes any previous [`Self::with_row_groups`], [`Self::with_morsels`], or
    /// [`Self::with_byte_range`] call.
    #[must_use]
    pub fn with_morsels(mut self, morsels: impl IntoIterator<Item = RowGroupMorsel>) -> Self {
        self.state.set_morsels(morsels);
        self
    }

    /// Reorders the currently selected row groups (or sub-row-group morsels) according to
    /// `cmp` (for example, ordering row groups by a sort column's min/max statistics to
    /// accelerate `TopK` dynamic filter convergence).
    #[must_use]
    pub fn reorder_row_groups_by(mut self, cmp: impl FnMut(u32, u32) -> Ordering) -> Self {
        self.state.reorder_row_groups_by(cmp);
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
            &self.state.metadata,
            &self.state.row_selection,
            self.state.plan.leaf_columns(),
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
            self.state.row_selection = common::RowGroupSelection::Morsels {
                morsels: Vec::new(),
                preloaded_offset_indexes: HashMap::new(),
            };
            return Ok(self);
        }
        let (planned, pending_ranges) = morsel::classify_row_groups_in_range(
            &self.state.metadata,
            self.state.plan.leaf_columns(),
            range.start,
            range.end,
            self.reader.len(),
            &self.state.limits,
            self.state.filter.as_ref().map(|(_, compiled)| compiled),
        )?;
        let fetched = fetch_coalesced(&mut self.reader, &pending_ranges, self.coalesce).await?;
        let (morsels, preloaded_offset_indexes) = morsel::finish_byte_range_plan(
            planned,
            fetched,
            range.start,
            range.end,
            &self.state.limits,
            &self.state.metadata,
        )?;
        self.state.row_selection = common::RowGroupSelection::Morsels {
            morsels,
            preloaded_offset_indexes,
        };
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
        self.state.set_filter(filter)?;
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
        self.state.dynamic_filter = Some(filter);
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
        self.state.batch_predicates.push(predicate);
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

    /// Attaches a shared [`ArrowReaderMetrics`] collector to record row-group/page pruning,
    /// pushdown row counts, and bytes scanned.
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

    /// Returns the top-level Arrow field index matching `arrow_field_name`, without
    /// triggering full-schema dictionary inspection.
    #[must_use]
    pub fn field_index(&self, arrow_field_name: &str) -> Option<usize> {
        self.state.field_index(arrow_field_name)
    }

    /// Returns the Parquet leaf column index for a top-level scalar Arrow field named
    /// `arrow_field_name`, without triggering full-schema dictionary inspection.
    #[must_use]
    pub fn flat_leaf_column(&self, arrow_field_name: &str) -> Option<u32> {
        self.state.plan.flat_leaf_column(arrow_field_name)
    }

    /// Returns the underlying value [`arrow_schema::DataType`] (unwrapping any
    /// `Dictionary(_, V)`) for a top-level scalar Arrow field named `arrow_field_name`,
    /// without triggering full-schema dictionary inspection.
    #[must_use]
    pub fn flat_leaf_value_type(&self, arrow_field_name: &str) -> Option<&arrow_schema::DataType> {
        self.state.flat_leaf_value_type(arrow_field_name)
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
        let scan = self.state.into_scan_state()?;
        let plan = Arc::clone(&scan.plan);
        let batch_size = scan.batch_size;
        let window = scan.window;
        let fetch_state = if window.is_exhausted() {
            FetchState::Done
        } else {
            FetchState::Idle(Box::new(RgFetcher {
                reader: self.reader,
                scan,
                coalesce: self.coalesce,
            }))
        };
        Ok(ParquetRecordBatchStream {
            plan,
            batch_size,
            window,
            prefetch_row_groups: self.prefetch_row_groups,
            active: None,
            recycled_decoder: None,
            fetch_state,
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

/// Target number of batches evaluated per streaming chunk in async two-phase deferred
/// filtering. Caps peak in-flight filter arrays and payload page buffers per chunk while
/// still coalescing multiple batches of surviving payload pages into a single I/O round trip.
const DEFERRED_CHUNK_BATCHES: usize = 4;

/// Hard upper bound on selected rows buffered per streaming chunk in async two-phase
/// deferred filtering.
const DEFERRED_CHUNK_ROWS_MAX: usize = 65_536;

fn deferred_chunk_row_budget(batch_size: usize, row_budget: Option<usize>) -> usize {
    let default_chunk = batch_size
        .max(1)
        .saturating_mul(DEFERRED_CHUNK_BATCHES)
        .min(DEFERRED_CHUNK_ROWS_MAX);
    match row_budget {
        Some(limit) => limit.max(1).min(default_chunk),
        None => default_chunk,
    }
}

/// Filter bytes and Stage 4a prefetched chunks retained while a large deferred row group
/// streams across multiple bounded payload chunks.
struct DeferredContinuation {
    filter_fetched: FetchedRowGroup,
    prefetched_chunks: HashMap<u32, Vec<(u64, Bytes)>>,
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
        continuation: Option<DeferredContinuation>,
    },
}

impl ActiveRowGroup {
    const fn has_continuation(&self) -> bool {
        matches!(
            self,
            Self::Deferred {
                continuation: Some(_),
                ..
            }
        )
    }

    fn into_decoder(self) -> RowGroupDecoder {
        match self {
            Self::Direct { decoder, .. } | Self::Deferred { decoder, .. } => decoder,
        }
    }

    fn next_batch(&mut self, batch_size: usize) -> Result<Option<RecordBatch>, ArrowError> {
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

/// Owned state moved into the async row-group fetch future so I/O for row group `i + 1`
/// can overlap with CPU decoding of row group `i`.
struct RgFetcher<R> {
    reader: R,
    scan: common::RowGroupScanState,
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
    window: common::RowWindow,
    prefetch_row_groups: bool,
    active: Option<Box<ActiveRowGroup>>,
    recycled_decoder: Option<DecoderReuse>,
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
            FetchState::Idle(mut fetcher) => {
                if fetcher.scan.next_morsel_pos >= fetcher.scan.morsels.len() {
                    return;
                }
                if let Some(reuse) = self.recycled_decoder.take() {
                    fetcher.scan.give_decoder_reuse(reuse);
                }
                Box::pin(fetch_next_row_group(fetcher, None))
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
        self.recycled_decoder = None;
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
            if this.window.is_exhausted() {
                this.fail();
                return Poll::Ready(None);
            }
            let row_budget = this.window.remaining_rows_needed();
            if this
                .active
                .as_ref()
                .is_some_and(|active| !active.has_continuation())
                && this.prefetch_row_groups
                && row_budget.is_none()
            {
                this.drive_prefetch_nonblocking(cx);
            }

            if let Some(ref mut active) = this.active {
                let max_rows = this.window.next_batch_size(this.batch_size);
                match active.next_batch(max_rows) {
                    Ok(Some(batch)) => {
                        if let Some(out) = this.window.apply(batch) {
                            if this.window.is_exhausted() {
                                this.fail();
                            }
                            return Poll::Ready(Some(Ok(out)));
                        }
                        continue;
                    }
                    Ok(None) => {
                        if let Some(finished) = this.active.take() {
                            match *finished {
                                ActiveRowGroup::Deferred {
                                    decoder,
                                    fetched,
                                    continuation: Some(cont),
                                    ..
                                } => {
                                    match std::mem::replace(&mut this.fetch_state, FetchState::Done)
                                    {
                                        FetchState::Idle(fetcher) => {
                                            this.fetch_state = FetchState::InFlight(Box::pin(
                                                continue_deferred_row_group(
                                                    fetcher, decoder, fetched, cont, row_budget,
                                                ),
                                            ));
                                        }
                                        other => {
                                            debug_assert!(
                                                false,
                                                "deferred continuation requires Idle fetch_state"
                                            );
                                            this.fetch_state = other;
                                        }
                                    }
                                }
                                other => {
                                    this.recycled_decoder = Some(other.into_decoder().into_reuse());
                                }
                            }
                        }
                    }
                    Err(err) => {
                        this.fail();
                        return Poll::Ready(Some(Err(err.into())));
                    }
                }
            }

            match std::mem::replace(&mut this.fetch_state, FetchState::Done) {
                FetchState::Done => return Poll::Ready(None),
                FetchState::Idle(mut fetcher) => {
                    if let Some(reuse) = this.recycled_decoder.take() {
                        fetcher.scan.give_decoder_reuse(reuse);
                    }
                    this.fetch_state =
                        FetchState::InFlight(Box::pin(fetch_next_row_group(fetcher, row_budget)));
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

async fn fetch_next_row_group<R: AsyncFileReader>(
    mut fetcher: Box<RgFetcher<R>>,
    row_budget: Option<usize>,
) -> FetchOutput<R> {
    'rg: loop {
        let Some(morsel) = fetcher.scan.next_morsel() else {
            return Ok((fetcher, None));
        };
        let rg_idx = morsel.row_group;
        if fetcher.scan.metadata.row_group_row_count(rg_idx) == Some(0) {
            // Empty row groups have zero rows to emit and may carry zero-length column
            // chunks; skip them before running filters or issuing any I/O.
            continue 'rg;
        }
        if morsel.sub_selection.is_empty() {
            continue 'rg;
        }

        let Some(RowGroupFilterPlan {
            selection,
            prefetched_chunks,
            mut offset_indexes,
            deferred_filters,
        }) = run_filter_machine(&mut fetcher, rg_idx, &morsel.sub_selection).await?
        else {
            continue 'rg;
        };

        let mut decoder = fetcher.scan.prepare_decoder(
            rg_idx,
            selection,
            deferred_filters,
            &mut offset_indexes,
        )?;
        if decoder.has_deferred_filters() {
            if let Some(active) = fetch_two_phase_deferred_row_group(
                &mut fetcher,
                rg_idx,
                decoder,
                offset_indexes,
                prefetched_chunks,
                row_budget,
            )
            .await?
            {
                return Ok((fetcher, Some(active)));
            }
            continue 'rg;
        }

        if decoder.has_selection() {
            let plan = Arc::clone(&fetcher.scan.plan);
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

struct DeferredChunk {
    spans: Vec<DeferredSpan>,
    exhausted: bool,
}

fn collect_deferred_chunk(
    decoder: &mut RowGroupDecoder,
    filter_fetched: &FetchedRowGroup,
    batch_size: usize,
    row_budget: Option<usize>,
) -> Result<DeferredChunk, ArrowError> {
    let chunk_budget = deferred_chunk_row_budget(batch_size, row_budget);
    let mut spans = Vec::new();
    let mut total_selected = 0_usize;
    let mut exhausted = false;
    while total_selected < chunk_budget {
        let remaining_limit = row_budget.map(|budget| budget.saturating_sub(total_selected));
        if remaining_limit == Some(0) {
            break;
        }
        let Some(span) = decoder.next_deferred_span(filter_fetched, batch_size, remaining_limit)?
        else {
            exhausted = true;
            break;
        };
        total_selected = total_selected.saturating_add(span.selected());
        spans.push(span);
    }
    if decoder.remaining_rows() == 0 {
        exhausted = true;
    }
    Ok(DeferredChunk { spans, exhausted })
}

async fn fetch_two_phase_deferred_row_group<R: AsyncFileReader>(
    fetcher: &mut RgFetcher<R>,
    rg_idx: u32,
    mut decoder: RowGroupDecoder,
    mut offset_indexes: HashMap<u32, OffsetIndex>,
    prefetched_chunks: HashMap<u32, Vec<(u64, Bytes)>>,
    row_budget: Option<usize>,
) -> Result<Option<Box<ActiveRowGroup>>, ArrowError> {
    // Phase 1: fetch Stage 4b filter columns only (and their OffsetIndexes if Stage 4a
    // produced a selection bitmask), then evaluate the first bounded chunk of deferred
    // windows so large row groups start yielding batches without buffering the full RG.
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
    let filter_fetched = fetch_ranges_async(fetcher, filter_ranges, &prefetched_chunks).await?;

    let chunk = collect_deferred_chunk(
        &mut decoder,
        &filter_fetched,
        fetcher.scan.batch_size,
        row_budget,
    )?;

    if chunk.spans.is_empty() {
        fetcher.scan.recycle_decoder(decoder);
        return Ok(None);
    }

    // Phase 2: fetch payload OffsetIndexes once per row group and only the payload pages
    // needed by this chunk in one coalesced `get_byte_ranges` call.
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

    let payload_ranges = decoder.required_payload_byte_ranges(&chunk.spans)?;
    let payload_fetched = fetch_ranges_async(fetcher, payload_ranges, &prefetched_chunks).await?;
    let continuation = (!chunk.exhausted).then_some(DeferredContinuation {
        filter_fetched,
        prefetched_chunks,
    });
    Ok(Some(Box::new(ActiveRowGroup::Deferred {
        decoder,
        fetched: payload_fetched,
        spans: VecDeque::from(chunk.spans),
        continuation,
    })))
}

async fn continue_deferred_row_group<R: AsyncFileReader>(
    mut fetcher: Box<RgFetcher<R>>,
    mut decoder: RowGroupDecoder,
    prev_payload: FetchedRowGroup,
    cont: DeferredContinuation,
    row_budget: Option<usize>,
) -> FetchOutput<R> {
    let chunk = collect_deferred_chunk(
        &mut decoder,
        &cont.filter_fetched,
        fetcher.scan.batch_size,
        row_budget,
    )?;
    if chunk.spans.is_empty() {
        drop(prev_payload);
        drop(cont);
        fetcher.scan.recycle_decoder(decoder);
        return fetch_next_row_group(fetcher, row_budget).await;
    }

    let payload_ranges = decoder.required_payload_byte_ranges(&chunk.spans)?;
    let payload_fetched = fetch_ranges_with_cache_async(
        &mut fetcher,
        payload_ranges,
        &cont.prefetched_chunks,
        Some(&prev_payload),
    )
    .await?;
    drop(prev_payload);
    let continuation = (!chunk.exhausted).then_some(cont);
    Ok((
        fetcher,
        Some(Box::new(ActiveRowGroup::Deferred {
            decoder,
            fetched: payload_fetched,
            spans: VecDeque::from(chunk.spans),
            continuation,
        })),
    ))
}

async fn run_filter_machine<R: AsyncFileReader>(
    fetcher: &mut RgFetcher<R>,
    rg_idx: u32,
    sub_selection: &common::MorselSelection,
) -> Result<Option<RowGroupFilterPlan>, ArrowError> {
    let file_len = fetcher.reader.len();
    let metrics = fetcher.scan.metrics.clone();
    let (parquet_schema, limits, codecs, mut step) =
        match fetcher.scan.start_filter(rg_idx, sub_selection, file_len)? {
            common::FilterStart::Unfiltered(plan) => return Ok(Some(plan)),
            common::FilterStart::Active {
                parquet_schema,
                limits,
                codecs,
                step,
            } => (parquet_schema, limits, codecs, step),
        };
    loop {
        match step {
            FilterStep::NeedBytes(pending) => {
                let buffers = fetch_coalesced_metered(
                    &mut fetcher.reader,
                    pending.ranges(),
                    fetcher.coalesce,
                    metrics.as_deref(),
                )
                .await?;
                step = pending.feed(buffers, parquet_schema, limits, codecs)?;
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
        &fetcher.scan.metadata,
        cols,
        row_group_index,
        &fetcher.scan.limits,
        offset_indexes,
    )?;
    if to_fetch.is_empty() {
        return Ok(());
    }
    let (fetch_cols, fetch_ranges): (Vec<u32>, Vec<Range<u64>>) = to_fetch.into_iter().unzip();
    let buffers = fetch_coalesced_metered(
        &mut fetcher.reader,
        &fetch_ranges,
        fetcher.coalesce,
        fetcher.scan.metrics.as_deref(),
    )
    .await?;
    common::decode_projected_offset_indexes(
        &fetch_cols,
        buffers,
        row_group_index,
        row_group_rows,
        &fetcher.scan.limits,
        &fetcher.scan.metadata,
        offset_indexes,
    )
}

async fn fetch_ranges_async<R: AsyncFileReader>(
    fetcher: &mut RgFetcher<R>,
    ranges: Vec<(u32, Range<u64>)>,
    prefetched_chunks: &HashMap<u32, Vec<(u64, Bytes)>>,
) -> Result<FetchedRowGroup, ArrowError> {
    fetch_ranges_with_cache_async(fetcher, ranges, prefetched_chunks, None).await
}

async fn fetch_ranges_with_cache_async<R: AsyncFileReader>(
    fetcher: &mut RgFetcher<R>,
    ranges: Vec<(u32, Range<u64>)>,
    prefetched_chunks: &HashMap<u32, Vec<(u64, Bytes)>>,
    prev_payload: Option<&FetchedRowGroup>,
) -> Result<FetchedRowGroup, ArrowError> {
    let (mut chunks, to_fetch) = common::partition_required_ranges_with_cache(
        ranges,
        prefetched_chunks,
        prev_payload.map(|prev| &prev.chunks),
    );

    if !to_fetch.is_empty() {
        let fetch_ranges: Vec<Range<u64>> =
            to_fetch.iter().map(|(_, range)| range.clone()).collect();
        let buffers = fetch_coalesced_metered(
            &mut fetcher.reader,
            &fetch_ranges,
            fetcher.coalesce,
            fetcher.scan.metrics.as_deref(),
        )
        .await?;
        for ((col, range), bytes) in to_fetch.into_iter().zip(buffers) {
            chunks.entry(col).or_default().push((range.start, bytes));
        }
        for slices in chunks.values_mut() {
            slices.sort_by_key(|(start, _)| *start);
        }
    }

    Ok(FetchedRowGroup::new(chunks))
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
