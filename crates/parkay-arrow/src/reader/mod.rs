//! Ergonomic synchronous [`ParquetRecordBatchReaderBuilder`] and
//! [`ParquetRecordBatchReader`] layered cleanly over [`RowGroupDecoder`].

use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::{RecordBatch, RecordBatchReader};
use arrow_schema::SchemaRef;
use bytes::Bytes;
use parkay::Limits;
use parkay::column::ChunkBytes;
use parkay::metadata::{
    ChunkFacts, ChunkSlot, Columns, Metadata, Opened, PageIndexLocations, Request,
    Schema as ParquetSchema, open,
};
use parkay::pruning::OffsetIndex;

use crate::ArrowError;
use crate::decoder::{ChunkDataSource, RowGroupDecoder};
use crate::filter::pipeline::{
    FilterStep, RowGroupFilterMachine, RowGroupFilterPlan, check_page_index_limit,
};
use crate::filter::{CompiledFilter, RowFilter};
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

/// Fetched column chunks (contiguous or sparse page ranges) for a single row group,
/// backed by [`Bytes`] slices sorted by starting file offset per column.
pub(crate) struct FetchedRowGroup {
    chunks: HashMap<u32, Vec<(u64, Bytes)>>,
}

impl FetchedRowGroup {
    pub(crate) const fn new(chunks: HashMap<u32, Vec<(u64, Bytes)>>) -> Self {
        Self { chunks }
    }
}

impl ChunkDataSource for FetchedRowGroup {
    #[inline]
    fn chunk_bytes(&self, column: u32) -> Option<ChunkBytes<'_>> {
        let (offset, bytes) = self.chunks.get(&column)?.first()?;
        Some(ChunkBytes::new(bytes.as_ref(), *offset))
    }

    #[inline]
    fn chunk_bytes_at(&self, column: u32, offset: u64) -> Option<ChunkBytes<'_>> {
        let slices = self.chunks.get(&column)?;
        let idx = slices.partition_point(|(start, _)| *start <= offset);
        let (start, bytes) = slices.get(idx.checked_sub(1)?)?;
        let end = start.saturating_add(bytes.len() as u64);
        (offset < end).then(|| ChunkBytes::new(bytes.as_ref(), *start))
    }
}

/// Builder configuring a synchronous [`ParquetRecordBatchReader`].
///
/// Mirrors the ergonomics of `arrow-rs`'s `ParquetRecordBatchReaderBuilder`: opens the
/// footer once with a speculative tail read, exposes the resolved Arrow schema and
/// Parquet metadata before reading any data pages, and lets callers configure batch size,
/// column projection, row-group selection, and [`RowFilter`] predicate pushdown.
#[derive(Debug)]
pub struct ParquetRecordBatchReaderBuilder<R> {
    reader: R,
    metadata: Metadata,
    parquet_schema: Arc<ParquetSchema>,
    plan: ArrowSchemaPlan,
    limits: Limits,
    batch_size: usize,
    row_groups: Option<Vec<u32>>,
    filter: Option<CompiledFilter>,
    verify_checksums: bool,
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
    /// Returns [`ArrowError::InvalidProjection`] if the projection is invalid.
    pub fn with_projection(mut self, projection: &Projection) -> Result<Self, ArrowError> {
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
            self.filter = Some(CompiledFilter::try_new(
                filter,
                &self.parquet_schema,
                &self.metadata,
            )?);
        }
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
        let rg_count = self.metadata.row_group_count();
        let row_groups = match self.row_groups {
            Some(rgs) => {
                for &idx in &rgs {
                    if idx >= rg_count {
                        return Err(ArrowError::InvalidRowGroup {
                            index: idx,
                            row_group_count: rg_count,
                        });
                    }
                }
                rgs
            }
            None => (0..rg_count).collect(),
        };
        let filter = self.filter.map(|compiled| {
            RowGroupFilterMachine::new(
                compiled,
                &self.plan,
                &self.parquet_schema,
                self.verify_checksums,
            )
        });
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
            active: None,
        })
    }
}

/// Active row-group decoder paired with its fetched column chunk bytes.
pub(crate) struct ActiveRowGroup {
    pub(crate) decoder: RowGroupDecoder,
    pub(crate) fetched: FetchedRowGroup,
}

impl ActiveRowGroup {
    pub(crate) const fn new(decoder: RowGroupDecoder, fetched: FetchedRowGroup) -> Self {
        Self { decoder, fetched }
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
    filter: Option<RowGroupFilterMachine>,
    active: Option<ActiveRowGroup>,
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
            } = if let Some(ref mut filter) = self.filter {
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

            let mut decoder = RowGroupDecoder::try_new(
                Arc::clone(&self.plan),
                Arc::clone(&self.parquet_schema),
                &self.metadata,
                rg_idx,
                &self.limits,
            )?;

            let has_selection_or_deferred = selection.is_some() || !deferred_filters.is_empty();
            if let Some(bitmask) = selection {
                decoder = decoder.with_row_selection(bitmask)?;
            }
            if !deferred_filters.is_empty() {
                decoder = decoder.with_deferred_filters(deferred_filters);
            }
            if has_selection_or_deferred {
                load_projected_offset_indexes(
                    &self.reader,
                    &self.metadata,
                    &self.plan,
                    rg_idx,
                    decoder.row_group_rows(),
                    &self.limits,
                    &mut offset_indexes,
                )?;
                if !offset_indexes.is_empty() {
                    decoder = decoder.with_offset_indexes(offset_indexes);
                }
            }

            let mut chunks: HashMap<u32, Vec<(u64, Bytes)>> = HashMap::new();
            for (col, range) in decoder.required_byte_ranges()? {
                if let Some(existing) = prefetched_chunks.get(&col) {
                    chunks
                        .entry(col)
                        .or_insert_with(|| vec![(existing.0, existing.1.clone())]);
                } else {
                    let start = range.start;
                    let bytes = self.reader.get_bytes(range)?;
                    chunks.entry(col).or_default().push((start, bytes));
                }
            }
            self.active = Some(ActiveRowGroup::new(decoder, FetchedRowGroup::new(chunks)));
            return Ok(true);
        }
    }

    fn next_batch_inner(&mut self) -> Result<Option<RecordBatch>, ArrowError> {
        loop {
            if let Some(ref mut active) = self.active {
                if let Some(batch) = active
                    .decoder
                    .next_batch(&active.fetched, self.batch_size)?
                {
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

/// Loads `OffsetIndex`es for projected leaf columns not already present in `offset_indexes`
/// so sparse selection decoding skips all-zero pages via `read_selected_indexed`.
fn load_projected_offset_indexes<R: ChunkReader>(
    reader: &R,
    metadata: &Metadata,
    plan: &ArrowSchemaPlan,
    row_group_index: u32,
    row_group_rows: u64,
    limits: &Limits,
    offset_indexes: &mut HashMap<u32, OffsetIndex>,
) -> Result<(), ArrowError> {
    let missing_cols: Vec<u32> = plan
        .leaf_columns()
        .iter()
        .copied()
        .filter(|col| !offset_indexes.contains_key(col))
        .collect();
    if missing_cols.is_empty() {
        return Ok(());
    }
    let mut facts = ChunkFacts::new();
    let request = Request::new(
        Columns::Indices(&missing_cols),
        row_group_index..row_group_index + 1,
    )
    .with_page_index_locations();
    metadata.extract(&request, &mut facts)?;
    for (pos, &col_idx) in missing_cols.iter().enumerate() {
        let slot = ChunkSlot {
            row_group: 0,
            column: pos as u32,
        };
        if let Some(oi_range) = facts
            .page_index_locations(slot)
            .and_then(PageIndexLocations::offset_index)
        {
            let oi = fetch_offset_index(reader, oi_range, row_group_rows, limits)?;
            offset_indexes.insert(col_idx, oi);
        }
    }
    Ok(())
}

/// Fetches and decodes one column chunk's [`OffsetIndex`] while enforcing
/// `limits.page_index_size_max()`.
pub(super) fn fetch_offset_index<R: ChunkReader>(
    reader: &R,
    range: parkay::metadata::ByteRange,
    row_group_rows: u64,
    limits: &Limits,
) -> Result<OffsetIndex, ArrowError> {
    check_page_index_limit(range.size(), limits)?;
    let bytes = reader.get_bytes(range.offset()..range.end())?;
    let mut oi = OffsetIndex::new();
    oi.decode(&bytes, row_group_rows, limits)?;
    Ok(oi)
}
