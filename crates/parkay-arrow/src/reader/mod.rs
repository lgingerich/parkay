//! Ergonomic synchronous [`ParquetRecordBatchReaderBuilder`] and
//! [`ParquetRecordBatchReader`] layered cleanly over [`RowGroupDecoder`].

pub(crate) mod common;
mod file;
mod metrics;
pub(crate) mod morsel;
mod options;

pub use self::file::ParquetFile;
pub use self::metrics::ArrowReaderMetrics;
pub use self::morsel::{RowGroupMorsel, plan_row_group_morsels};
pub use self::options::ArrowReaderOptions;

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
use parkay::column::ChunkBytes;
use parkay::metadata::{Metadata, Schema as ParquetSchema};
use parkay::pruning::OffsetIndex;

use crate::ArrowError;
use crate::decoder::{ChunkDataSource, RowGroupDecoder};
use crate::filter::pipeline::{FilterStep, RowGroupFilterPlan};
use crate::filter::{BatchPredicate, DeferredPredicate, DynamicRowFilter, RowFilter};
use crate::schema::{ArrowSchemaPlan, Projection};

/// Default rows per emitted [`RecordBatch`] (matches `arrow-rs`).
pub(crate) const DEFAULT_BATCH_SIZE: usize = 8192;

/// Default speculative tail read when opening a Parquet footer (512 KiB, matching
/// `DataFusion` 56's default so wide and multi-row-group footers open in a single RTT).
pub(crate) const SPECULATIVE_TAIL_BYTES: u64 = 512 * 1024;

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

/// Wrapper around [`File`] with cached file length for thread-safe positioned reads.
#[derive(Debug)]
pub struct FileChunkReader {
    #[cfg(any(unix, windows))]
    file: File,
    #[cfg(not(any(unix, windows)))]
    file: std::sync::Mutex<File>,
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
        #[cfg(not(any(unix, windows)))]
        let file = std::sync::Mutex::new(file);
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

#[cfg(windows)]
fn read_exact_at_platform(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt as _;
    while !buf.is_empty() {
        match file.seek_read(buf, offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "failed to fill whole buffer",
                ));
            }
            Ok(n) => {
                buf = &mut buf[n..];
                offset = offset.checked_add(n as u64).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "file read offset overflow")
                })?;
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn read_exact_at_platform(
    file: &std::sync::Mutex<File>,
    buf: &mut [u8],
    offset: u64,
) -> io::Result<()> {
    use std::io::{Read as _, Seek as _, SeekFrom};
    // Serialize seek + read on platforms without positioned-read syscalls so
    // concurrent `get_bytes(&self, ...)` calls cannot race on the shared file cursor.
    let mut guard = file
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.seek(SeekFrom::Start(offset))?;
    guard.read_exact(buf)
}

/// Builder configuring a synchronous [`ParquetRecordBatchReader`].
///
/// Mirrors the ergonomics of `arrow-rs`'s `ParquetRecordBatchReaderBuilder`: opens the
/// footer once with a speculative tail read, exposes the resolved Arrow schema and
/// Parquet metadata before reading any data pages, and lets callers configure batch size,
/// column projection, row-group selection, and [`RowFilter`] predicate pushdown.
pub struct ParquetRecordBatchReaderBuilder<R> {
    reader: R,
    state: common::ReaderBuilderState,
}

impl<R> std::fmt::Debug for ParquetRecordBatchReaderBuilder<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut ds = f.debug_struct("ParquetRecordBatchReaderBuilder");
        self.state.fmt_debug_fields(&mut ds);
        ds.finish_non_exhaustive()
    }
}

impl ParquetRecordBatchReaderBuilder<FileChunkReader> {
    /// Opens a Parquet file at `path` with default [`ArrowReaderOptions`].
    ///
    /// # Errors
    ///
    /// Returns an error if opening the file, reading the footer, or resolving the schema
    /// fails.
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, ArrowError> {
        Self::try_new(FileChunkReader::open(path)?)
    }

    /// Opens a Parquet file at `path` with explicit [`ArrowReaderOptions`].
    ///
    /// # Errors
    ///
    /// Returns an error if opening the file, reading or decrypting the footer, or resolving
    /// the schema fails.
    pub fn from_path_with_options(
        path: impl AsRef<Path>,
        options: ArrowReaderOptions,
    ) -> Result<Self, ArrowError> {
        Self::try_new_with_options(FileChunkReader::open(path)?, options)
    }
}

impl<R: ChunkReader> ParquetRecordBatchReaderBuilder<R> {
    /// Opens a Parquet file from `reader` with default [`ArrowReaderOptions`].
    ///
    /// # Errors
    ///
    /// Returns an error if reading the footer fails or the schema is invalid.
    pub fn try_new(reader: R) -> Result<Self, ArrowError> {
        Self::try_new_with_options(reader, ArrowReaderOptions::new())
    }

    /// Opens a Parquet file from `reader` with explicit [`ArrowReaderOptions`].
    ///
    /// # Errors
    ///
    /// Returns an error if reading or decrypting the footer fails or the schema is invalid.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "builder constructor takes ArrowReaderOptions by value for inline ergonomics"
    )]
    pub fn try_new_with_options(
        reader: R,
        options: ArrowReaderOptions,
    ) -> Result<Self, ArrowError> {
        let file = ParquetFile::open(&reader, &options)?;
        Ok(Self::from_file(reader, file))
    }

    /// Creates a builder from an already-opened [`ParquetFile`] without performing any
    /// footer I/O, Thrift parsing, or schema compilation.
    #[must_use]
    pub fn from_file(reader: R, file: ParquetFile) -> Self {
        Self {
            reader,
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
    /// an empty iterator without performing any row-group I/O.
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
            &self.state.metadata,
            &self.state.row_selection,
            self.state.plan.leaf_columns(),
            target_rows,
            self.reader.len(),
            &self.state.limits,
        )?;
        let mut fetched = Vec::with_capacity(pending_ranges.len());
        for range in pending_ranges {
            fetched.push(self.reader.get_bytes(range)?);
        }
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
        let mut fetched = Vec::with_capacity(pending_ranges.len());
        for oi_range in pending_ranges {
            fetched.push(self.reader.get_bytes(oi_range)?);
        }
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
        let scan = self.state.into_scan_state()?;
        Ok(ParquetRecordBatchReader {
            reader: self.reader,
            scan,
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
    prefetched: Vec<(u64, Bytes)>,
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
            prefetched: Vec::new(),
            ranges: Vec::new(),
            loaded,
        }
    }

    fn from_parts(prefetched: Vec<(u64, Bytes)>, ranges: Vec<Range<u64>>) -> Self {
        debug_assert!(
            ranges.windows(2).all(|w| w[0].start <= w[1].start),
            "LazyColumn ranges must be sorted by ascending start offset"
        );
        Self {
            prefetched,
            ranges,
            loaded: OnceLock::new(),
        }
    }

    #[inline]
    fn get_or_load<R: ChunkReader>(
        &self,
        reader: &R,
        error_slot: &Cell<Option<ArrowError>>,
        metrics: Option<&ArrowReaderMetrics>,
    ) -> Option<&[(u64, Bytes)]> {
        if let Some(slices) = self.loaded.get() {
            return Some(slices.as_slice());
        }
        self.load_slow(reader, error_slot, metrics)
    }

    #[cold]
    #[inline(never)]
    fn load_slow<R: ChunkReader>(
        &self,
        reader: &R,
        error_slot: &Cell<Option<ArrowError>>,
        metrics: Option<&ArrowReaderMetrics>,
    ) -> Option<&[(u64, Bytes)]> {
        let mut slices = Vec::with_capacity(self.prefetched.len() + self.ranges.len());
        slices.extend(self.prefetched.iter().cloned());
        let mut fetched_bytes = 0_u64;
        for range in &self.ranges {
            match reader.get_bytes(range.clone()) {
                Ok(bytes) => {
                    fetched_bytes = fetched_bytes.saturating_add(bytes.len() as u64);
                    slices.push((range.start, bytes));
                }
                Err(err) => {
                    let prev = error_slot.take();
                    error_slot.set(prev.or(Some(err)));
                    return None;
                }
            }
        }
        if let Some(metrics) = metrics {
            metrics.record_bytes_scanned(fetched_bytes);
        }
        if !self.prefetched.is_empty() {
            slices.sort_by_key(|(start, _)| *start);
        }
        drop(self.loaded.set(slices));
        self.loaded.get().map(Vec::as_slice)
    }
}

/// Non-generic outlined wrapper around [`common::RowGroupScanState::prepare_decoder`] so
/// row-group decoder setup is not monomorphized per [`ChunkReader`] or inlined into
/// [`ParquetRecordBatchReader::advance_row_group`].
#[inline(never)]
fn prepare_row_group_decoder(
    scan: &mut common::RowGroupScanState,
    rg_idx: u32,
    selection: Option<Vec<u8>>,
    deferred_filters: Vec<(u32, Vec<DeferredPredicate>)>,
    offset_indexes: &mut HashMap<u32, OffsetIndex>,
) -> Result<RowGroupDecoder, ArrowError> {
    scan.prepare_decoder(rg_idx, selection, deferred_filters, offset_indexes)
}

/// Partitions `decoder`'s required byte ranges against already-prefetched chunks into a
/// per-column [`LazyColumn`] map. Non-generic and outlined so row-group setup stays out
/// of the per-batch hot path.
#[inline(never)]
fn build_lazy_columns(
    decoder: &RowGroupDecoder,
    prefetched_chunks: &HashMap<u32, Vec<(u64, Bytes)>>,
) -> Result<HashMap<u32, LazyColumn>, ArrowError> {
    let (mut prefetched, to_fetch) =
        common::partition_required_ranges(decoder.required_byte_ranges()?, prefetched_chunks);
    let mut pending: HashMap<u32, Vec<Range<u64>>> = HashMap::new();
    for (col, range) in to_fetch {
        pending.entry(col).or_default().push(range);
    }
    let mut columns: HashMap<u32, LazyColumn> =
        HashMap::with_capacity(prefetched.len() + pending.len());
    for (col, ranges) in pending {
        let pre = prefetched.remove(&col).unwrap_or_default();
        columns.insert(col, LazyColumn::from_parts(pre, ranges));
    }
    for (col, slices) in prefetched {
        columns.insert(col, LazyColumn::from_prefetched(slices));
    }
    Ok(columns)
}

struct SyncActiveRowGroup {
    decoder: RowGroupDecoder,
    columns: HashMap<u32, LazyColumn>,
}

struct LazyRowGroupSource<'a, R> {
    reader: &'a R,
    columns: &'a HashMap<u32, LazyColumn>,
    error: Cell<Option<ArrowError>>,
    metrics: Option<&'a ArrowReaderMetrics>,
}

impl<R: ChunkReader> ChunkDataSource for LazyRowGroupSource<'_, R> {
    #[inline]
    fn chunk_bytes(&self, column: u32) -> Option<ChunkBytes<'_>> {
        let col = self.columns.get(&column)?;
        common::slice_first(col.get_or_load(self.reader, &self.error, self.metrics)?)
    }

    #[inline]
    fn chunk_bytes_at(&self, column: u32, offset: u64) -> Option<ChunkBytes<'_>> {
        let col = self.columns.get(&column)?;
        common::slice_at(
            col.get_or_load(self.reader, &self.error, self.metrics)?,
            offset,
        )
    }

    #[inline]
    fn chunk_bytes_owned_at(&self, column: u32, offset: u64, len: usize) -> Option<Bytes> {
        let col = self.columns.get(&column)?;
        common::slice_owned_at(
            col.get_or_load(self.reader, &self.error, self.metrics)?,
            offset,
            len,
        )
    }
}

/// Synchronous streaming Parquet reader yielding Apache Arrow [`RecordBatch`]es.
pub struct ParquetRecordBatchReader<R> {
    reader: R,
    scan: common::RowGroupScanState,
    active: Option<SyncActiveRowGroup>,
}

impl<R> std::fmt::Debug for ParquetRecordBatchReader<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParquetRecordBatchReader")
            .field("batch_size", &self.scan.batch_size)
            .field("morsels", &self.scan.morsels)
            .field("next_morsel_pos", &self.scan.next_morsel_pos)
            .finish_non_exhaustive()
    }
}

impl<R: ChunkReader> ParquetRecordBatchReader<R> {
    /// The Arrow [`SchemaRef`] of every [`RecordBatch`] produced by this reader.
    #[must_use]
    pub fn arrow_schema(&self) -> &SchemaRef {
        self.scan.plan.arrow_schema()
    }

    #[inline(never)]
    fn run_filter_machine(
        &mut self,
        rg_idx: u32,
        sub_selection: &common::MorselSelection,
    ) -> Result<Option<RowGroupFilterPlan>, ArrowError> {
        let metrics = self.scan.metrics.clone();
        let (parquet_schema, limits, codecs, mut step) =
            match self
                .scan
                .start_filter(rg_idx, sub_selection, self.reader.len())?
            {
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
                    let mut fetched = Vec::with_capacity(pending.ranges().len());
                    let mut fetched_bytes = 0_u64;
                    for range in pending.ranges() {
                        let bytes = self.reader.get_bytes(range.clone())?;
                        fetched_bytes = fetched_bytes.saturating_add(bytes.len() as u64);
                        fetched.push(bytes);
                    }
                    if let Some(ref metrics) = metrics {
                        metrics.record_bytes_scanned(fetched_bytes);
                    }
                    step = pending.feed(fetched, parquet_schema, limits, codecs)?;
                }
                FilterStep::Skip => return Ok(None),
                FilterStep::Done(plan) => return Ok(Some(plan)),
            }
        }
    }

    #[inline(never)]
    fn load_projected_offset_indexes(
        &self,
        rg_idx: u32,
        mut decoder: RowGroupDecoder,
        mut offset_indexes: HashMap<u32, OffsetIndex>,
    ) -> Result<RowGroupDecoder, ArrowError> {
        let to_fetch = common::plan_offset_index_fetches(
            &self.scan.metadata,
            self.scan.plan.leaf_columns(),
            rg_idx,
            &self.scan.limits,
            &offset_indexes,
        )?;
        if !to_fetch.is_empty() {
            let mut cols = Vec::with_capacity(to_fetch.len());
            let mut fetched = Vec::with_capacity(to_fetch.len());
            let mut fetched_bytes = 0_u64;
            for (col_idx, range) in to_fetch {
                cols.push(col_idx);
                let bytes = self.reader.get_bytes(range)?;
                fetched_bytes = fetched_bytes.saturating_add(bytes.len() as u64);
                fetched.push(bytes);
            }
            self.scan.record_bytes_scanned(fetched_bytes);
            common::decode_projected_offset_indexes(
                &cols,
                fetched,
                rg_idx,
                decoder.row_group_rows(),
                &self.scan.limits,
                &self.scan.metadata,
                &mut offset_indexes,
            )?;
        }
        if !offset_indexes.is_empty() {
            decoder = decoder.with_offset_indexes(offset_indexes);
        }
        Ok(decoder)
    }

    #[inline(never)]
    fn advance_row_group(&mut self) -> Result<bool, ArrowError> {
        'rg: loop {
            let Some(morsel) = self.scan.next_morsel() else {
                self.active = None;
                return Ok(false);
            };
            let rg_idx = morsel.row_group;

            let Some(RowGroupFilterPlan {
                selection,
                prefetched_chunks,
                mut offset_indexes,
                deferred_filters,
            }) = self.run_filter_machine(rg_idx, &morsel.sub_selection)?
            else {
                continue 'rg;
            };

            let mut decoder = prepare_row_group_decoder(
                &mut self.scan,
                rg_idx,
                selection,
                deferred_filters,
                &mut offset_indexes,
            )?;
            if decoder.has_selection_or_deferred() {
                decoder = self.load_projected_offset_indexes(rg_idx, decoder, offset_indexes)?;
            }

            let columns = build_lazy_columns(&decoder, &prefetched_chunks)?;
            self.active = Some(SyncActiveRowGroup { decoder, columns });
            return Ok(true);
        }
    }

    #[cold]
    #[inline(never)]
    fn finish_scan(&mut self) {
        self.active = None;
        self.scan.exhaust();
    }

    #[inline(never)]
    fn clear_active(&mut self) {
        if let Some(finished) = self.active.take() {
            self.scan.recycle_decoder(finished.decoder);
        }
    }

    #[inline(never)]
    fn next_batch_inner(&mut self) -> Result<Option<RecordBatch>, ArrowError> {
        loop {
            if self.scan.window.is_exhausted() {
                self.finish_scan();
                return Ok(None);
            }
            if let Some(ref mut active) = self.active {
                let source = LazyRowGroupSource {
                    reader: &self.reader,
                    columns: &active.columns,
                    error: Cell::new(None),
                    metrics: self.scan.metrics.as_deref(),
                };
                let max_rows = self.scan.window.next_batch_size(self.scan.batch_size);
                let result = active.decoder.next_batch(&source, max_rows);
                if let Some(io_err) = source.error.take() {
                    return Err(io_err);
                }
                if let Some(batch) = result? {
                    if let Some(out) = self.scan.window.apply(batch) {
                        if self.scan.window.is_exhausted() {
                            self.finish_scan();
                        }
                        return Ok(Some(out));
                    }
                    continue;
                }
                self.clear_active();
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
                self.finish_scan();
                Some(Err(err.into()))
            }
        }
    }
}

impl<R: ChunkReader> RecordBatchReader for ParquetRecordBatchReader<R> {
    fn schema(&self) -> SchemaRef {
        Arc::clone(self.scan.plan.arrow_schema())
    }
}
