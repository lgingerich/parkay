//! Ergonomic synchronous [`ParquetRecordBatchReaderBuilder`] and
//! [`ParquetRecordBatchReader`] layered cleanly over [`RowGroupDecoder`].

pub(crate) mod common;
mod file;
pub(crate) mod morsel;

pub use self::file::ParquetFile;
pub use self::morsel::{RowGroupMorsel, plan_row_group_morsels};

use std::cell::Cell;
use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use arrow_array::{RecordBatch, RecordBatchReader};
use arrow_schema::SchemaRef;
use bytes::Bytes;
use parkay::Limits;
use parkay::column::ChunkBytes;
use parkay::metadata::{Metadata, Schema as ParquetSchema};
use parkay::pruning::OffsetIndex;

use crate::ArrowError;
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

    /// Opens the file at `path` and queries its metadata length once.
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::Io`] if opening the file or querying its metadata fails.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, ArrowError> {
        Self::try_new(File::open(path)?)
    }
}

impl TryFrom<File> for FileChunkReader {
    type Error = ArrowError;

    fn try_from(file: File) -> Result<Self, Self::Error> {
        Self::try_new(file)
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

/// Builder configuring a synchronous [`ParquetRecordBatchReader`].
///
/// Mirrors the ergonomics of `arrow-rs`'s `ParquetRecordBatchReaderBuilder`: opens the
/// footer once with a speculative tail read, exposes the resolved Arrow schema and
/// Parquet metadata before reading any data pages, and lets callers configure batch size,
/// column projection, row-group selection, and [`RowFilter`] predicate pushdown.
pub struct ParquetRecordBatchReaderBuilder<R> {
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
}

impl<R> std::fmt::Debug for ParquetRecordBatchReaderBuilder<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParquetRecordBatchReaderBuilder")
            .field("batch_size", &self.batch_size)
            .field("row_selection", &self.row_selection)
            .field("has_filter", &self.filter.is_some())
            .field("has_dynamic_filter", &self.dynamic_filter.is_some())
            .field("batch_predicates_count", &self.batch_predicates.len())
            .field("verify_checksums", &self.verify_checksums)
            .finish_non_exhaustive()
    }
}

impl ParquetRecordBatchReaderBuilder<FileChunkReader> {
    /// Opens a Parquet file at `path` with default [`Limits`] and
    /// [`ArrowSchemaOptions`].
    ///
    /// # Errors
    ///
    /// Returns an error if opening the file, reading the footer, or resolving the schema
    /// fails.
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, ArrowError> {
        Self::try_new(FileChunkReader::open(path)?)
    }

    /// Opens a Parquet file at `path` with explicit `limits` and `options`.
    ///
    /// # Errors
    ///
    /// Returns an error if opening the file, reading the footer, or resolving the schema
    /// fails.
    pub fn from_path_with_options(
        path: impl AsRef<Path>,
        limits: Limits,
        options: ArrowSchemaOptions,
    ) -> Result<Self, ArrowError> {
        Self::try_new_with_options(FileChunkReader::open(path)?, limits, options)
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

    /// Opens a Parquet file from `reader` with explicit `limits` and `options`.
    ///
    /// # Errors
    ///
    /// Returns an error if reading the footer fails or the schema is invalid.
    pub fn try_new_with_options(
        reader: R,
        limits: Limits,
        options: ArrowSchemaOptions,
    ) -> Result<Self, ArrowError> {
        let file = ParquetFile::open(&reader, limits, options)?;
        Ok(Self::from_file(reader, file))
    }

    /// Creates a builder from an already-opened [`ParquetFile`] without performing any
    /// footer I/O, Thrift parsing, or schema compilation.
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
    /// Fetches only the driving column's `OffsetIndex` for row groups larger than
    /// `target_rows`, falling back to uniform row splits when no `OffsetIndex` is present.
    ///
    /// # Errors
    ///
    /// Returns an error if a selected row group index is out of range, reading an
    /// `OffsetIndex` fails, or decoding an `OffsetIndex` fails.
    pub fn plan_morsels(&self, target_rows: u64) -> Result<Vec<RowGroupMorsel>, ArrowError> {
        let (groups, pending_ranges) = morsel::prepare_morsel_plan(
            &self.metadata,
            &self.row_selection,
            self.plan.leaf_columns(),
            target_rows,
            self.reader.len(),
            &self.limits,
        )?;
        let mut fetched = Vec::with_capacity(pending_ranges.len());
        for range in pending_ranges {
            fetched.push(self.reader.get_bytes(range)?);
        }
        morsel::finish_morsel_plan(groups, fetched, target_rows, &self.limits)
    }

    /// Restricts reading to the deterministic, non-overlapping sub-row-group morsels whose
    /// byte positions fall inside `range` (`start..end`).
    ///
    /// Row groups disjoint from or fully contained in `range` incur zero `OffsetIndex`
    /// I/O. For partially overlapping row groups, fetches the driving column's
    /// `OffsetIndex`, splits on page boundaries, and caches the decoded `OffsetIndex` so
    /// the subsequent scan does not re-fetch it.
    ///
    /// Supersedes any previous [`Self::with_row_groups`], [`Self::with_morsels`], or
    /// [`Self::with_byte_range`] call.
    ///
    /// # Errors
    ///
    /// Returns an error if metadata extraction, reading an `OffsetIndex`, or decoding an
    /// `OffsetIndex` fails.
    pub fn with_byte_range(mut self, range: Range<u64>) -> Result<Self, ArrowError> {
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
        let mut fetched = Vec::with_capacity(pending_ranges.len());
        for oi_range in pending_ranges {
            fetched.push(self.reader.get_bytes(oi_range)?);
        }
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

    /// Builds a synchronous [`ParquetRecordBatchReader`].
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::InvalidBatchSize`] if `batch_size` is `0`,
    /// [`ArrowError::InvalidRowGroup`] if any requested row group index is out of range,
    /// [`ArrowError::InvalidRowSelection`] if any [`RowGroupMorsel`] row range is inverted
    /// or out of bounds, or [`ArrowError::InvalidFilter`] if any attached [`BatchPredicate`]
    /// is invalid for the final projection.
    pub fn build(self) -> Result<ParquetRecordBatchReader<R>, ArrowError> {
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
        Ok(ParquetRecordBatchReader {
            reader: self.reader,
            metadata: self.metadata,
            parquet_schema: self.parquet_schema,
            plan: self.plan,
            limits: self.limits,
            batch_size: self.batch_size,
            morsels,
            next_morsel_pos: 0,
            preloaded_offset_indexes: self.preloaded_offset_indexes,
            filter,
            batch_predicates,
            active: None,
        })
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
        common::slice_first(col.get_or_load(self.reader, &self.error)?)
    }

    #[inline]
    fn chunk_bytes_at(&self, column: u32, offset: u64) -> Option<ChunkBytes<'_>> {
        let col = self.columns.get(&column)?;
        common::slice_at(col.get_or_load(self.reader, &self.error)?, offset)
    }

    #[inline]
    fn chunk_bytes_owned_at(&self, column: u32, offset: u64, len: usize) -> Option<Bytes> {
        let col = self.columns.get(&column)?;
        common::slice_owned_at(col.get_or_load(self.reader, &self.error)?, offset, len)
    }
}

/// Synchronous streaming Parquet reader yielding Apache Arrow [`RecordBatch`]es.
pub struct ParquetRecordBatchReader<R> {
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
    active: Option<SyncActiveRowGroup>,
}

impl<R> std::fmt::Debug for ParquetRecordBatchReader<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParquetRecordBatchReader")
            .field("batch_size", &self.batch_size)
            .field("morsels", &self.morsels)
            .field("next_morsel_pos", &self.next_morsel_pos)
            .finish_non_exhaustive()
    }
}

impl<R: ChunkReader> ParquetRecordBatchReader<R> {
    /// The Arrow [`SchemaRef`] of every [`RecordBatch`] produced by this reader.
    #[must_use]
    pub fn arrow_schema(&self) -> &SchemaRef {
        self.plan.arrow_schema()
    }

    fn run_filter_machine(
        &mut self,
        rg_idx: u32,
        sub_range: Option<Range<u32>>,
    ) -> Result<Option<RowGroupFilterPlan>, ArrowError> {
        let Some(filter) =
            self.filter
                .prepare_for_row_group(&self.metadata, &self.parquet_schema, &self.plan)?
        else {
            let selection = common::selection_for_sub_range(&self.metadata, rg_idx, sub_range)?;
            return Ok(Some(RowGroupFilterPlan {
                selection,
                ..RowGroupFilterPlan::default()
            }));
        };
        let mut step = filter.start(
            &self.metadata,
            &self.parquet_schema,
            rg_idx,
            sub_range,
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
                FilterStep::Skip => return Ok(None),
                FilterStep::Done(plan) => return Ok(Some(plan)),
            }
        }
    }

    fn advance_row_group(&mut self) -> Result<bool, ArrowError> {
        'rg: loop {
            let Some(morsel) = self.morsels.get(self.next_morsel_pos).cloned() else {
                self.active = None;
                return Ok(false);
            };
            self.next_morsel_pos += 1;
            let rg_idx = morsel.row_group;

            let Some(RowGroupFilterPlan {
                selection,
                prefetched_chunks,
                mut offset_indexes,
                deferred_filters,
            }) = self.run_filter_machine(rg_idx, morsel.sub_range)?
            else {
                continue 'rg;
            };
            common::seed_preloaded_offset_indexes(
                &mut self.preloaded_offset_indexes,
                rg_idx,
                &mut offset_indexes,
            );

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
                self.next_morsel_pos = self.morsels.len();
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
