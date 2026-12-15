//! Ergonomic synchronous [`ParquetRecordBatchReaderBuilder`] and
//! [`ParquetRecordBatchReader`] layered cleanly over [`RowGroupDecoder`].

pub(crate) mod common;

use std::cell::Cell;
use std::collections::HashMap;
#[cfg(feature = "async")]
use std::collections::VecDeque;
use std::fs::File;
use std::io;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

use arrow_array::{RecordBatch, RecordBatchReader};
use arrow_schema::SchemaRef;
use bytes::Bytes;
use parkay::Limits;
use parkay::column::ChunkBytes;
use parkay::metadata::{Metadata, Opened, Schema as ParquetSchema, open};

use crate::ArrowError;
#[cfg(feature = "async")]
use crate::decoder::DeferredSpan;
use crate::decoder::{ChunkDataSource, CompiledBatchPredicate, RowGroupDecoder};
use crate::filter::pipeline::{FilterStep, RowGroupFilterController, RowGroupFilterPlan};
use crate::filter::{BatchPredicate, CompiledFilter, DynamicRowFilter, RowFilter};
use crate::schema::{ArrowSchemaOptions, ArrowSchemaPlan, Projection};

/// Default rows per emitted [`RecordBatch`] (matches `arrow-rs`).
pub(crate) const DEFAULT_BATCH_SIZE: usize = 8192;

/// Initial speculative tail read when opening a Parquet footer (64 KiB).
pub(crate) const SPECULATIVE_TAIL_BYTES: u64 = 64 * 1024;

/// Synchronous random-access byte source for [`ParquetRecordBatchReaderBuilder`].
///
/// Built-in implementations cover zero-copy in-memory buffers ([`Bytes`], `Arc<[u8]>`,
/// `Vec<u8>`) and positioned file reads ([`FileChunkReader`]).
pub trait ChunkReader: Send + Sync {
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
    /// Returns an I/O error if `range` is out of bounds or reading fails.
    fn get_bytes(&self, range: Range<u64>) -> Result<Bytes, ArrowError>;
}

pub(crate) fn slice_range(len: usize, range: Range<u64>) -> Result<Range<usize>, ArrowError> {
    let start = usize::try_from(range.start)
        .map_err(|err| io::Error::new(io::ErrorKind::UnexpectedEof, err))?;
    let end = usize::try_from(range.end)
        .map_err(|err| io::Error::new(io::ErrorKind::UnexpectedEof, err))?;
    if start > end || end > len {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!("byte range {start}..{end} out of bounds for length {len}"),
        )
        .into());
    }
    Ok(start..end)
}

impl ChunkReader for Bytes {
    #[inline]
    fn len(&self) -> u64 {
        self.len() as u64
    }

    #[inline]
    fn get_bytes(&self, range: Range<u64>) -> Result<Bytes, ArrowError> {
        let bounds = slice_range(self.len(), range)?;
        Ok(self.slice(bounds))
    }
}

impl ChunkReader for Vec<u8> {
    #[inline]
    fn len(&self) -> u64 {
        self.len() as u64
    }

    #[inline]
    fn get_bytes(&self, range: Range<u64>) -> Result<Bytes, ArrowError> {
        let bounds = slice_range(self.len(), range)?;
        Ok(Bytes::copy_from_slice(&self[bounds]))
    }
}

impl ChunkReader for Arc<[u8]> {
    #[inline]
    fn len(&self) -> u64 {
        <[u8]>::len(self) as u64
    }

    #[inline]
    fn get_bytes(&self, range: Range<u64>) -> Result<Bytes, ArrowError> {
        let bounds = slice_range(<[u8]>::len(self), range)?;
        Ok(Bytes::copy_from_slice(&self[bounds]))
    }
}

/// Wrapper around [`File`] with cached file length for lock-free positioned reads.
#[derive(Debug)]
pub struct FileChunkReader {
    file: File,
    len: u64,
}

impl FileChunkReader {
    /// Opens a [`FileChunkReader`] by querying `file`'s metadata length once.
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::Io`] if `file.metadata()` fails.
    pub fn try_new(file: File) -> Result<Self, ArrowError> {
        let len = file.metadata()?.len();
        Ok(Self { file, len })
    }
}

impl ChunkReader for FileChunkReader {
    #[inline]
    fn len(&self) -> u64 {
        self.len
    }

    fn get_bytes(&self, range: Range<u64>) -> Result<Bytes, ArrowError> {
        if range.start > range.end || range.end > self.len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "byte range {}..{} out of bounds for file length {}",
                    range.start, range.end, self.len
                ),
            )
            .into());
        }
        let size = usize::try_from(range.end - range.start)
            .map_err(|err| io::Error::new(io::ErrorKind::OutOfMemory, err))?;
        let mut buf = vec![0_u8; size];
        read_exact_at_platform(&self.file, &mut buf, range.start)?;
        Ok(Bytes::from(buf))
    }
}

#[cfg(unix)]
fn read_exact_at_platform(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    use std::os::unix::fs::FileExt as _;
    file.read_exact_at(buf, offset)
}

#[cfg(not(unix))]
fn read_exact_at_platform(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    use std::io::{Read as _, Seek as _, SeekFrom};
    let mut handle = file.try_clone()?;
    handle.seek(SeekFrom::Start(offset))?;
    handle.read_exact(buf)
}

#[inline]
fn slice_first(slices: &[(u64, Bytes)]) -> Option<ChunkBytes<'_>> {
    let (offset, bytes) = slices.first()?;
    Some(ChunkBytes::new(bytes.as_ref(), *offset))
}

#[inline]
fn slice_at(slices: &[(u64, Bytes)], offset: u64) -> Option<ChunkBytes<'_>> {
    let idx = slices.partition_point(|(start, _)| *start <= offset);
    let (start, bytes) = slices.get(idx.checked_sub(1)?)?;
    let end = start.saturating_add(bytes.len() as u64);
    (offset < end).then(|| ChunkBytes::new(bytes.as_ref(), *start))
}

#[inline]
fn slice_owned_at(slices: &[(u64, Bytes)], offset: u64, len: usize) -> Option<Bytes> {
    let idx = slices.partition_point(|(start, _)| *start <= offset);
    let (start, bytes) = slices.get(idx.checked_sub(1)?)?;
    let rel_start = usize::try_from(offset.checked_sub(*start)?).ok()?;
    let rel_end = rel_start.checked_add(len)?;
    (rel_end <= bytes.len()).then(|| bytes.slice(rel_start..rel_end))
}

/// Fetched column chunks (contiguous or sparse page ranges) for a single row group,
/// backed by [`Bytes`] slices sorted by starting file offset per column.
#[cfg(feature = "async")]
pub(crate) struct FetchedRowGroup {
    chunks: HashMap<u32, Vec<(u64, Bytes)>>,
}

#[cfg(feature = "async")]
impl FetchedRowGroup {
    pub(crate) fn new(chunks: HashMap<u32, Vec<(u64, Bytes)>>) -> Self {
        debug_assert!(
            chunks
                .values()
                .all(|slices| slices.windows(2).all(|w| w[0].0 <= w[1].0)),
            "FetchedRowGroup column slices must be sorted by ascending start offset"
        );
        Self { chunks }
    }
}

#[cfg(feature = "async")]
impl ChunkDataSource for FetchedRowGroup {
    #[inline]
    fn chunk_bytes(&self, column: u32) -> Option<ChunkBytes<'_>> {
        slice_first(self.chunks.get(&column)?)
    }

    #[inline]
    fn chunk_bytes_at(&self, column: u32, offset: u64) -> Option<ChunkBytes<'_>> {
        slice_at(self.chunks.get(&column)?, offset)
    }

    #[inline]
    fn chunk_bytes_owned_at(&self, column: u32, offset: u64, len: usize) -> Option<Bytes> {
        slice_owned_at(self.chunks.get(&column)?, offset, len)
    }
}

/// Builder configuring a synchronous [`ParquetRecordBatchReader`].
///
/// Mirrors the ergonomics of `arrow-rs`'s `ParquetRecordBatchReaderBuilder`: opens the
/// footer once with a speculative tail read, exposes the resolved Arrow schema and
/// Parquet metadata before reading any data pages, and lets callers configure batch size,
/// column projection, row-group selection, and [`RowFilter`] predicate pushdown.
pub struct ParquetRecordBatchReaderBuilder<R> {
    reader: R,
    metadata: Metadata,
    parquet_schema: Arc<ParquetSchema>,
    plan: ArrowSchemaPlan,
    limits: Limits,
    batch_size: usize,
    row_groups: Option<Vec<u32>>,
    filter: Option<(RowFilter, CompiledFilter)>,
    dynamic_filter: Option<Arc<dyn DynamicRowFilter>>,
    batch_predicates: Vec<CompiledBatchPredicate>,
    verify_checksums: bool,
}

impl<R> std::fmt::Debug for ParquetRecordBatchReaderBuilder<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParquetRecordBatchReaderBuilder")
            .field("batch_size", &self.batch_size)
            .field("row_groups", &self.row_groups)
            .field("has_filter", &self.filter.is_some())
            .field("has_dynamic_filter", &self.dynamic_filter.is_some())
            .field("batch_predicates_count", &self.batch_predicates.len())
            .field("verify_checksums", &self.verify_checksums)
            .finish_non_exhaustive()
    }
}

impl<R: ChunkReader> ParquetRecordBatchReaderBuilder<R> {
    /// Opens a Parquet file from `reader` with default [`Limits`] and
    /// [`ArrowSchemaOptions`].
    ///
    /// # Errors
    ///
    /// Returns an error if reading the footer fails or the schema is invalid.
    pub fn try_new(reader: R) -> Result<Self, ArrowError> {
        Self::try_new_with_options(reader, Limits::new(), ArrowSchemaOptions::new())
    }

    /// Opens a Parquet file from `reader` with explicit `limits` and `schema_options`.
    ///
    /// # Errors
    ///
    /// Returns an error if reading the footer fails or the schema is invalid.
    pub fn try_new_with_options(
        reader: R,
        limits: Limits,
        schema_options: ArrowSchemaOptions,
    ) -> Result<Self, ArrowError> {
        let file_size = reader.len();
        let mut tail_start = file_size - file_size.min(SPECULATIVE_TAIL_BYTES);
        let mut opened = None;
        for attempt in 0..2 {
            let tail = reader.get_bytes(tail_start..file_size)?;
            match open(&tail, file_size, &limits, None)? {
                Opened::File {
                    metadata,
                    schema: Some(schema),
                } => {
                    opened = Some((metadata, schema));
                    break;
                }
                Opened::File { schema: None, .. } => {
                    unreachable!("passing schema = None always yields Some(schema)")
                }
                Opened::MissingBytes { start, .. } if attempt == 0 => {
                    tail_start = start;
                }
                Opened::MissingBytes { .. } => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "footer remained incomplete after fetching requested tail",
                    )
                    .into());
                }
            }
        }
        let Some((metadata, parquet_schema)) = opened else {
            unreachable!("loop either returns Err or sets `opened`")
        };

        let plan = ArrowSchemaPlan::try_new(&metadata, &parquet_schema, schema_options)?;
        Ok(Self {
            reader,
            metadata,
            parquet_schema: Arc::new(parquet_schema),
            plan,
            limits,
            batch_size: DEFAULT_BATCH_SIZE,
            row_groups: None,
            filter: None,
            dynamic_filter: None,
            batch_predicates: Vec::new(),
            verify_checksums: schema_options.verify_checksums(),
        })
    }

    /// Sets the maximum number of rows per emitted [`RecordBatch`] (default: `8192`).
    #[must_use]
    pub const fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }

    /// Applies a column [`Projection`], updating [`Self::arrow_schema`] immediately.
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::InvalidProjection`] if the projection is invalid or if a
    /// [`BatchPredicate`] has already been registered on this builder.
    pub fn with_projection(mut self, projection: &Projection) -> Result<Self, ArrowError> {
        if !self.batch_predicates.is_empty() {
            return Err(ArrowError::InvalidProjection {
                reason: "cannot change projection after registering a BatchPredicate \
                         (call with_projection before with_batch_predicate)"
                    .to_owned(),
            });
        }
        self.plan = self.plan.project(projection)?;
        Ok(self)
    }

    /// Restricts reading to the specified row group indices (in the given order).
    #[must_use]
    pub fn with_row_groups(mut self, row_groups: Vec<u32>) -> Self {
        self.row_groups = Some(row_groups);
        self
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
    #[must_use]
    pub fn with_dynamic_filter(mut self, filter: Arc<dyn DynamicRowFilter>) -> Self {
        self.dynamic_filter = Some(filter);
        self
    }

    /// Attaches an arbitrary [`BatchPredicate`] evaluated during late-materialization
    /// filtering on the active projected [`Self::arrow_schema`].
    ///
    /// Multiple calls accumulate conjunctive (`AND`) predicates in registration order.
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::InvalidFilter`] if the predicate references no fields, an
    /// out-of-range projected field index, or a nested / repeated field.
    pub fn with_batch_predicate(
        mut self,
        predicate: Arc<dyn BatchPredicate>,
    ) -> Result<Self, ArrowError> {
        let compiled =
            CompiledBatchPredicate::try_new(&self.plan, &self.parquet_schema, predicate)?;
        self.batch_predicates.push(compiled);
        Ok(self)
    }

    /// The resolved Arrow [`SchemaRef`] (reflecting any projection already applied).
    #[must_use]
    pub fn arrow_schema(&self) -> &SchemaRef {
        self.plan.arrow_schema()
    }

    /// The opened Parquet [`Metadata`].
    #[must_use]
    pub const fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    /// The opened Parquet [`ParquetSchema`].
    #[must_use]
    pub fn parquet_schema(&self) -> &ParquetSchema {
        &self.parquet_schema
    }

    /// The compiled [`ArrowSchemaPlan`].
    #[must_use]
    pub const fn plan(&self) -> &ArrowSchemaPlan {
        &self.plan
    }

    /// Builds a synchronous [`ParquetRecordBatchReader`].
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::InvalidRowGroup`] if any requested row group index is out of
    /// range.
    pub fn build(self) -> Result<ParquetRecordBatchReader<R>, ArrowError> {
        let row_groups =
            common::resolve_row_groups(self.row_groups, self.metadata.row_group_count())?;
        let filter = RowGroupFilterController::new(
            self.filter,
            self.dynamic_filter,
            &self.plan,
            &self.parquet_schema,
            self.verify_checksums,
        );
        Ok(ParquetRecordBatchReader {
            reader: self.reader,
            metadata: self.metadata,
            parquet_schema: self.parquet_schema,
            plan: Arc::new(self.plan),
            limits: self.limits,
            batch_size: self.batch_size.max(1),
            row_groups,
            next_rg_pos: 0,
            filter,
            batch_predicates: self.batch_predicates,
            active: None,
        })
    }
}

/// Active row-group decoder paired with its fetched column chunk bytes (used by async
/// readers that prefetch full row groups asynchronously).
#[cfg(feature = "async")]
pub(crate) struct ActiveRowGroup {
    decoder: RowGroupDecoder,
    fetched: FetchedRowGroup,
    pending_spans: Option<VecDeque<DeferredSpan>>,
}

#[cfg(feature = "async")]
impl ActiveRowGroup {
    pub(crate) const fn new(decoder: RowGroupDecoder, fetched: FetchedRowGroup) -> Self {
        Self {
            decoder,
            fetched,
            pending_spans: None,
        }
    }

    pub(crate) const fn with_deferred_spans(
        decoder: RowGroupDecoder,
        fetched: FetchedRowGroup,
        spans: VecDeque<DeferredSpan>,
    ) -> Self {
        Self {
            decoder,
            fetched,
            pending_spans: Some(spans),
        }
    }

    pub(crate) fn next_batch(
        &mut self,
        batch_size: usize,
    ) -> Result<Option<RecordBatch>, ArrowError> {
        if let Some(spans) = self.pending_spans.as_mut() {
            let Some(span) = spans.pop_front() else {
                return Ok(None);
            };
            self.decoder
                .finish_deferred_span(&self.fetched, span)
                .map(Some)
        } else {
            self.decoder.next_batch(&self.fetched, batch_size)
        }
    }
}

/// Lazily fetched column chunk ranges for a synchronous row group.
///
/// Columns already fetched during Stage 4a start initialized; remaining columns are read
/// from [`ChunkReader`] on first access so Stage 4b deferred filters and dynamic `TopK`
/// predicates skip I/O entirely for unreferenced filter and payload columns.
struct LazyColumn {
    ranges: Vec<Range<u64>>,
    loaded: OnceLock<Vec<(u64, Bytes)>>,
}

impl LazyColumn {
    fn from_prefetched(slices: Vec<(u64, Bytes)>) -> Self {
        debug_assert!(
            slices.windows(2).all(|w| w[0].0 <= w[1].0),
            "LazyColumn prefetched slices must be sorted by ascending start offset"
        );
        let loaded = OnceLock::new();
        drop(loaded.set(slices));
        Self {
            ranges: Vec::new(),
            loaded,
        }
    }

    fn from_ranges(ranges: Vec<Range<u64>>) -> Self {
        debug_assert!(
            ranges.windows(2).all(|w| w[0].start <= w[1].start),
            "LazyColumn ranges must be sorted by ascending start offset"
        );
        Self {
            ranges,
            loaded: OnceLock::new(),
        }
    }

    fn get_or_load<R: ChunkReader>(
        &self,
        reader: &R,
        error_slot: &Cell<Option<ArrowError>>,
    ) -> Option<&[(u64, Bytes)]> {
        if let Some(slices) = self.loaded.get() {
            return Some(slices.as_slice());
        }
        let mut slices = Vec::with_capacity(self.ranges.len());
        for range in &self.ranges {
            match reader.get_bytes(range.clone()) {
                Ok(bytes) => slices.push((range.start, bytes)),
                Err(err) => {
                    let prev = error_slot.take();
                    error_slot.set(prev.or(Some(err)));
                    return None;
                }
            }
        }
        drop(self.loaded.set(slices));
        self.loaded.get().map(Vec::as_slice)
    }
}

struct SyncActiveRowGroup {
    decoder: RowGroupDecoder,
    columns: HashMap<u32, LazyColumn>,
}

struct LazyRowGroupSource<'a, R> {
    reader: &'a R,
    columns: &'a HashMap<u32, LazyColumn>,
    error: Cell<Option<ArrowError>>,
}

impl<R: ChunkReader> ChunkDataSource for LazyRowGroupSource<'_, R> {
    #[inline]
    fn chunk_bytes(&self, column: u32) -> Option<ChunkBytes<'_>> {
        let col = self.columns.get(&column)?;
        slice_first(col.get_or_load(self.reader, &self.error)?)
    }

    #[inline]
    fn chunk_bytes_at(&self, column: u32, offset: u64) -> Option<ChunkBytes<'_>> {
        let col = self.columns.get(&column)?;
        slice_at(col.get_or_load(self.reader, &self.error)?, offset)
    }

    #[inline]
    fn chunk_bytes_owned_at(&self, column: u32, offset: u64, len: usize) -> Option<Bytes> {
        let col = self.columns.get(&column)?;
        slice_owned_at(col.get_or_load(self.reader, &self.error)?, offset, len)
    }
}

/// Synchronous streaming Parquet reader yielding Apache Arrow [`RecordBatch`]es.
pub struct ParquetRecordBatchReader<R> {
    reader: R,
    metadata: Metadata,
    parquet_schema: Arc<ParquetSchema>,
    plan: Arc<ArrowSchemaPlan>,
    limits: Limits,
    batch_size: usize,
    row_groups: Vec<u32>,
    next_rg_pos: usize,
    filter: RowGroupFilterController,
    batch_predicates: Vec<CompiledBatchPredicate>,
    active: Option<SyncActiveRowGroup>,
}

impl<R> std::fmt::Debug for ParquetRecordBatchReader<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParquetRecordBatchReader")
            .field("batch_size", &self.batch_size)
            .field("row_groups", &self.row_groups)
            .field("next_rg_pos", &self.next_rg_pos)
            .finish_non_exhaustive()
    }
}

impl<R: ChunkReader> ParquetRecordBatchReader<R> {
    /// The Arrow [`SchemaRef`] of every [`RecordBatch`] produced by this reader.
    #[must_use]
    pub fn arrow_schema(&self) -> &SchemaRef {
        self.plan.arrow_schema()
    }

    fn advance_row_group(&mut self) -> Result<bool, ArrowError> {
        'rg: loop {
            let Some(&rg_idx) = self.row_groups.get(self.next_rg_pos) else {
                self.active = None;
                return Ok(false);
            };
            self.next_rg_pos += 1;

            let RowGroupFilterPlan {
                selection,
                prefetched_chunks,
                mut offset_indexes,
                deferred_filters,
            } = if let Some(filter) = self.filter.prepare_for_row_group(
                &self.metadata,
                &self.parquet_schema,
                &self.plan,
            )? {
                let mut step = filter.start(
                    &self.metadata,
                    &self.parquet_schema,
                    rg_idx,
                    self.reader.len(),
                    &self.limits,
                )?;
                loop {
                    match step {
                        FilterStep::NeedBytes(ranges) => {
                            let mut fetched = Vec::with_capacity(ranges.len());
                            for range in ranges {
                                fetched.push(self.reader.get_bytes(range)?);
                            }
                            step = filter.feed(fetched, &self.parquet_schema, &self.limits)?;
                        }
                        FilterStep::Skip => continue 'rg,
                        FilterStep::Done(plan) => break plan,
                    }
                }
            } else {
                RowGroupFilterPlan::default()
            };

            let mut decoder = common::prepare_row_group_decoder(
                Arc::clone(&self.plan),
                Arc::clone(&self.parquet_schema),
                &self.metadata,
                rg_idx,
                &self.limits,
                common::RowGroupDecodeConfig {
                    selection,
                    deferred_filters,
                    batch_predicates: &self.batch_predicates,
                },
            )?;
            if decoder.has_selection_or_deferred() {
                let to_fetch = common::plan_offset_index_fetches(
                    &self.metadata,
                    self.plan.leaf_columns(),
                    rg_idx,
                    &self.limits,
                    &offset_indexes,
                )?;
                if !to_fetch.is_empty() {
                    let mut cols = Vec::with_capacity(to_fetch.len());
                    let mut fetched = Vec::with_capacity(to_fetch.len());
                    for (col_idx, range) in to_fetch {
                        cols.push(col_idx);
                        fetched.push(self.reader.get_bytes(range)?);
                    }
                    common::decode_projected_offset_indexes(
                        &cols,
                        fetched,
                        decoder.row_group_rows(),
                        &self.limits,
                        &mut offset_indexes,
                    )?;
                }
                if !offset_indexes.is_empty() {
                    decoder = decoder.with_offset_indexes(offset_indexes);
                }
            }

            let (prefetched, to_fetch) = common::partition_required_ranges(
                decoder.required_byte_ranges()?,
                &prefetched_chunks,
            );
            let mut columns: HashMap<u32, LazyColumn> = prefetched
                .into_iter()
                .map(|(col, slices)| (col, LazyColumn::from_prefetched(slices)))
                .collect();
            let mut pending: HashMap<u32, Vec<Range<u64>>> = HashMap::new();
            for (col, range) in to_fetch {
                pending.entry(col).or_default().push(range);
            }
            for (col, ranges) in pending {
                columns.insert(col, LazyColumn::from_ranges(ranges));
            }
            self.active = Some(SyncActiveRowGroup { decoder, columns });
            return Ok(true);
        }
    }

    fn next_batch_inner(&mut self) -> Result<Option<RecordBatch>, ArrowError> {
        loop {
            if let Some(ref mut active) = self.active {
                let source = LazyRowGroupSource {
                    reader: &self.reader,
                    columns: &active.columns,
                    error: Cell::new(None),
                };
                let result = active.decoder.next_batch(&source, self.batch_size);
                if let Some(io_err) = source.error.take() {
                    return Err(io_err);
                }
                if let Some(batch) = result? {
                    return Ok(Some(batch));
                }
                self.active = None;
            }
            if !self.advance_row_group()? {
                return Ok(None);
            }
        }
    }
}

impl<R: ChunkReader> Iterator for ParquetRecordBatchReader<R> {
    type Item = Result<RecordBatch, arrow_schema::ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        match self.next_batch_inner() {
            Ok(Some(batch)) => Some(Ok(batch)),
            Ok(None) => None,
            Err(err) => {
                // Stop iteration on error so callers don't spin on a broken reader.
                self.active = None;
                self.next_rg_pos = self.row_groups.len();
                Some(Err(err.into()))
            }
        }
    }
}

impl<R: ChunkReader> RecordBatchReader for ParquetRecordBatchReader<R> {
    fn schema(&self) -> SchemaRef {
        Arc::clone(self.plan.arrow_schema())
    }
}
