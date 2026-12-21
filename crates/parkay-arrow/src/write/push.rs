//! Sans-I/O push-driven Arrow-to-Parquet encoder ([`ArrowPushEncoder`]).
//!
//! Mirrors [`ParquetPushDecoder`](crate::ParquetPushDecoder): owns zero I/O traits, zero
//! async runtimes, and zero background threads. Callers push Arrow [`RecordBatch`]es via
//! [`ArrowPushEncoder::write`], drain serialized [`Bytes`] chunks via
//! [`ArrowPushEncoder::take_bytes`] (or [`ArrowPushEncoder::drain_bytes`]), and finalize the
//! file footer via [`ArrowPushEncoder::finish`].

use std::collections::VecDeque;
use std::io::Write;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use bytes::{Bytes, BytesMut};
use parkay::schema::Schema as ParquetSchema;
use parkay::write::{ChunkBuffer, ColumnWriter, Compressors, FileWriter};

use super::array::{WriteScratch, write_leaf_from_batch};
use super::options::ArrowWriterOptions;
use crate::ArrowError;
use crate::schema::ipc::{ARROW_SCHEMA_KEY, encode_arrow_schema_base64};
use crate::schema::write::{LeafWritePlan, arrow_to_parquet_schema_plan};

/// Metadata summary returned after finalizing a Parquet file in `parkay-arrow`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FinishedFileMeta {
    num_rows: u64,
    row_group_count: usize,
    file_size: u64,
}

impl FinishedFileMeta {
    /// Total rows written across all row groups in the file.
    #[must_use]
    pub const fn num_rows(self) -> u64 {
        self.num_rows
    }

    /// Number of row groups written to the file.
    #[must_use]
    pub const fn row_group_count(self) -> usize {
        self.row_group_count
    }

    /// Total serialized Parquet file length in bytes (header + row groups + indexes + footer).
    #[must_use]
    pub const fn file_size(self) -> u64 {
        self.file_size
    }
}

/// Explicit lifecycle state of an [`ArrowPushEncoder`].
#[derive(Debug)]
enum EncoderState {
    /// Ready to accept batches; no row group is currently open.
    Ready(FileWriter),
    /// A row group is currently open with `rows` buffered across all column writers.
    RowGroupOpen { file_writer: FileWriter, rows: u64 },
    /// [`ArrowPushEncoder::finish`] has been called; no further writes are allowed.
    Finished,
}

impl EncoderState {
    const fn is_finished(&self) -> bool {
        matches!(self, Self::Finished)
    }

    const fn open_rows(&self) -> u64 {
        match self {
            Self::RowGroupOpen { rows, .. } => *rows,
            Self::Ready(_) | Self::Finished => 0,
        }
    }
}

/// Sans-I/O Parquet encoder accepting Arrow [`RecordBatch`]es and yielding serialized
/// [`Bytes`] buffers ready for any synchronous, asynchronous, or object-store sink.
#[derive(Debug)]
pub struct ArrowPushEncoder {
    arrow_schema: SchemaRef,
    parquet_schema: ParquetSchema,
    options: ArrowWriterOptions,
    state: EncoderState,
    column_writers: Vec<ColumnWriter>,
    chunk_buffers: Vec<ChunkBuffer>,
    compressors: Compressors,
    leaf_plans: Vec<LeafWritePlan>,
    all_flat: bool,
    scratch: WriteScratch,
    bloom_scratch: Vec<u8>,
    pending_output: VecDeque<Bytes>,
    pending_output_bytes: usize,
}

impl ArrowPushEncoder {
    /// Creates a new sans-I/O [`ArrowPushEncoder`] for `schema` and `options`.
    ///
    /// Immediately queues the 4-byte Parquet header magic (`PAR1`) into the pending output
    /// queue.
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::InvalidBatchSize`] if `options.write_batch_size() == 0`,
    /// [`ArrowError::UnsupportedType`] / [`ArrowError::IncompatibleSchema`] /
    /// [`ArrowError::SchemaBuild`] if `schema` cannot be converted to Parquet, or
    /// [`ArrowError::Write`] if writer options are invalid.
    pub fn try_new(schema: SchemaRef, options: ArrowWriterOptions) -> Result<Self, ArrowError> {
        if options.write_batch_size() == 0 {
            return Err(ArrowError::InvalidBatchSize { batch_size: 0 });
        }
        let limits = options.writer_options().limits();
        let (parquet_schema, leaf_plans) =
            arrow_to_parquet_schema_plan(schema.as_ref(), options.root_schema_name(), limits)?;

        // Arrow string arrays (`Utf8`, `LargeUtf8`, `Utf8View`) already uphold UTF-8 validity.
        let mut core_options = options.writer_options().clone().with_validate_utf8(false);
        if !options.skip_arrow_metadata() {
            let has_arrow_key = core_options
                .key_value_metadata()
                .iter()
                .any(|(k, _)| k == ARROW_SCHEMA_KEY);
            if !has_arrow_key {
                let encoded = encode_arrow_schema_base64(schema.as_ref())?;
                core_options =
                    core_options.with_key_value_metadata(ARROW_SCHEMA_KEY, Some(encoded));
            }
        }

        let mut column_writers = Vec::with_capacity(leaf_plans.len());
        let mut chunk_buffers = Vec::with_capacity(leaf_plans.len());
        for col in 0..parquet_schema.column_count() {
            column_writers.push(ColumnWriter::new(&parquet_schema, col, &core_options)?);
            chunk_buffers.push(ChunkBuffer::new());
        }

        let file_writer = FileWriter::new(parquet_schema.clone(), core_options)?;
        let header = Bytes::copy_from_slice(file_writer.magic_bytes());
        let header_len = header.len();
        if let Some(metrics) = options.metrics() {
            metrics.record_bytes(header_len as u64);
        }
        let mut pending_output = VecDeque::with_capacity(4);
        pending_output.push_back(header);

        let all_flat = leaf_plans.iter().all(|p| p.steps.is_empty());

        Ok(Self {
            arrow_schema: schema,
            parquet_schema,
            options,
            state: EncoderState::Ready(file_writer),
            column_writers,
            chunk_buffers,
            compressors: Compressors::new(),
            leaf_plans,
            all_flat,
            scratch: WriteScratch::default(),
            bloom_scratch: Vec::new(),
            pending_output,
            pending_output_bytes: header_len,
        })
    }

    /// The Arrow schema configured on this encoder.
    #[must_use]
    pub const fn arrow_schema(&self) -> &SchemaRef {
        &self.arrow_schema
    }

    /// The Parquet schema produced for this file.
    #[must_use]
    pub const fn parquet_schema(&self) -> &ParquetSchema {
        &self.parquet_schema
    }

    /// Rows currently buffered in the open (unflushed) row group.
    #[must_use]
    pub const fn open_row_group_rows(&self) -> u64 {
        self.state.open_rows()
    }

    /// Estimated memory currently held by the encoder (buffered column chunks + pending
    /// output bytes).
    #[must_use]
    pub fn memory_usage_bytes(&self) -> usize {
        let open_cols: u64 = self
            .column_writers
            .iter()
            .map(ColumnWriter::estimated_uncompressed_bytes)
            .sum();
        let recycled_bufs: usize = self
            .chunk_buffers
            .iter()
            .map(ChunkBuffer::capacity_bytes)
            .sum();
        usize::try_from(open_cols)
            .unwrap_or(usize::MAX)
            .saturating_add(recycled_bufs)
            .saturating_add(self.pending_output_bytes)
    }

    /// Returns `true` if serialized output bytes are waiting to be drained.
    #[must_use]
    pub fn has_pending_bytes(&self) -> bool {
        !self.pending_output.is_empty()
    }

    /// Removes and returns the next serialized [`Bytes`] chunk ready to be written to the
    /// underlying sink.
    pub fn take_bytes(&mut self) -> Option<Bytes> {
        let bytes = self.pending_output.pop_front()?;
        self.pending_output_bytes = self.pending_output_bytes.saturating_sub(bytes.len());
        Some(bytes)
    }

    /// Drains all currently queued serialized [`Bytes`] chunks in file order.
    pub fn drain_bytes(&mut self) -> impl Iterator<Item = Bytes> + '_ {
        self.pending_output_bytes = 0;
        self.pending_output.drain(..)
    }

    /// Encodes `batch` into the active row group, flushing one or more completed row groups
    /// whenever the row-count or byte target is reached.
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::InvalidWriteState`] if [`Self::finish`] was already called,
    /// [`ArrowError::SchemaMismatch`] if `batch`'s schema does not match [`Self::arrow_schema`],
    /// or [`ArrowError::Write`] if encoding fails.
    pub fn write(&mut self, batch: &RecordBatch) -> Result<(), ArrowError> {
        self.write_with_flush(batch, Self::flush_row_group)
    }

    /// Encodes `batch` and streams any completed row groups directly into `writer`, bypassing
    /// the intermediate `BytesMut` row-group copy.
    pub(crate) fn write_to<W: Write>(
        &mut self,
        batch: &RecordBatch,
        writer: &mut W,
    ) -> Result<(), ArrowError> {
        self.write_with_flush(batch, |enc| enc.flush_row_group_to(writer))
    }

    fn write_with_flush(
        &mut self,
        batch: &RecordBatch,
        mut on_flush: impl FnMut(&mut Self) -> Result<(), ArrowError>,
    ) -> Result<(), ArrowError> {
        if self.state.is_finished() {
            return Err(ArrowError::InvalidWriteState {
                reason: "cannot write batch after finish()".to_owned(),
            });
        }
        if !Arc::ptr_eq(&self.arrow_schema, batch.schema_ref()) {
            validate_batch_schema(self.arrow_schema.as_ref(), batch.schema().as_ref())?;
        }
        let total_rows = batch.num_rows();
        if total_rows == 0 {
            return Ok(());
        }
        if let Some(metrics) = self.options.metrics() {
            metrics.record_batch();
        }

        let rg_row_limit = self
            .options
            .writer_options()
            .row_group_row_count_limit()
            .max(1);
        let rg_byte_target = self.options.row_group_size_target();
        // Flat schemas without a byte-budget flush target do not need 8,192-row slicing:
        // `ColumnWriter` already slices internally at page boundaries.
        let max_slice = if self.all_flat && rg_byte_target.is_none() {
            usize::MAX
        } else {
            self.options.write_batch_size()
        };

        let mut offset = 0_usize;
        while offset < total_rows {
            let remaining_in_rg = rg_row_limit.saturating_sub(self.state.open_rows());
            if remaining_in_rg == 0 {
                on_flush(self)?;
                continue;
            }
            let take_rows = (total_rows - offset)
                .min(max_slice)
                .min(usize::try_from(remaining_in_rg).unwrap_or(usize::MAX));
            let sliced_batch;
            let batch_view = if offset == 0 && take_rows == total_rows {
                batch
            } else {
                sliced_batch = batch.slice(offset, take_rows);
                &sliced_batch
            };

            self.ensure_row_group_open()?;
            for (leaf_idx, plan) in self.leaf_plans.iter().enumerate() {
                if let Err(err) = write_leaf_from_batch(
                    batch_view,
                    plan,
                    &mut self.column_writers[leaf_idx],
                    &mut self.compressors,
                    &mut self.scratch,
                ) {
                    self.abort_open_row_group();
                    return Err(err);
                }
            }
            if let EncoderState::RowGroupOpen { rows, .. } = &mut self.state {
                *rows += take_rows as u64;
            }
            offset += take_rows;

            let hit_row_limit = self.state.open_rows() >= rg_row_limit;
            let hit_byte_target = rg_byte_target.is_some_and(|target| {
                let est: u64 = self
                    .column_writers
                    .iter()
                    .map(ColumnWriter::estimated_uncompressed_bytes)
                    .sum();
                est >= target
            });
            if hit_row_limit || hit_byte_target {
                on_flush(self)?;
            }
        }
        Ok(())
    }

    /// Flushes the currently open row group (if any) into serialized [`Bytes`] chunks.
    ///
    /// No-op if no rows are currently buffered.
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::Write`] if finishing any column chunk or row group fails.
    pub fn flush_row_group(&mut self) -> Result<(), ArrowError> {
        let mut rg_buf = BytesMut::new();
        let Some((num_rows, emitted_len)) = self.flush_row_group_into(&mut rg_buf)? else {
            return Ok(());
        };
        let emitted = rg_buf.freeze();
        debug_assert_eq!(emitted.len(), emitted_len);
        if emitted_len > 0 {
            self.pending_output_bytes = self.pending_output_bytes.saturating_add(emitted_len);
            self.pending_output.push_back(emitted);
        }
        if let Some(metrics) = self.options.metrics() {
            metrics.record_row_group(num_rows);
            metrics.record_bytes(emitted_len as u64);
        }
        Ok(())
    }

    /// Flushes the currently open row group directly into `writer` without allocating an
    /// intermediate row-group `BytesMut`.
    pub(crate) fn flush_row_group_to<W: Write>(
        &mut self,
        writer: &mut W,
    ) -> Result<(), ArrowError> {
        let mut sink = IoWriteSink(writer);
        let Some((num_rows, emitted_len)) = self.flush_row_group_into(&mut sink)? else {
            return Ok(());
        };
        if let Some(metrics) = self.options.metrics() {
            metrics.record_row_group(num_rows);
            metrics.record_bytes(emitted_len as u64);
        }
        Ok(())
    }

    fn flush_row_group_into(
        &mut self,
        sink: &mut impl RowGroupSink,
    ) -> Result<Option<(u64, usize)>, ArrowError> {
        let num_rows = match self.state {
            EncoderState::RowGroupOpen { rows, .. } if rows > 0 => rows,
            EncoderState::Ready(_) | EncoderState::RowGroupOpen { .. } | EncoderState::Finished => {
                return Ok(None);
            }
        };
        let col_count = self.column_writers.len();

        let mut finished_chunks = Vec::with_capacity(col_count);
        for cw in &mut self.column_writers {
            match cw.finish_chunk(&mut self.compressors) {
                Ok(chunk) => finished_chunks.push(chunk),
                Err(err) => {
                    for ch in finished_chunks {
                        let (_, buf) = ch.into_parts();
                        self.chunk_buffers.push(buf);
                    }
                    self.abort_open_row_group();
                    return Err(ArrowError::Write(err));
                }
            }
        }
        let prev = std::mem::replace(&mut self.state, EncoderState::Finished);
        let EncoderState::RowGroupOpen {
            file_writer: open_fw,
            ..
        } = prev
        else {
            unreachable!("validated RowGroupOpen above");
        };
        self.state = EncoderState::Ready(open_fw);

        let mut total_rg_bytes = 0_usize;
        for chunk in &finished_chunks {
            if let Some(dict) = chunk.dictionary_page_bytes() {
                total_rg_bytes = total_rg_bytes.saturating_add(dict.len());
            }
            total_rg_bytes = total_rg_bytes.saturating_add(chunk.data_page_bytes().len());
        }
        sink.reserve(total_rg_bytes);

        let EncoderState::Ready(file_writer) = &mut self.state else {
            unreachable!("just set state to Ready");
        };
        let mut rg = file_writer.begin_row_group(num_rows)?;
        let mut emitted_len = 0_usize;
        let mut first_err: Option<ArrowError> = None;
        for chunk in finished_chunks {
            if first_err.is_none() {
                if let Some(dict) = chunk.dictionary_page_bytes() {
                    if let Err(err) = sink.write_slice(dict) {
                        first_err = Some(err);
                    } else {
                        emitted_len = emitted_len.saturating_add(dict.len());
                    }
                }
                if first_err.is_none() {
                    let data = chunk.data_page_bytes();
                    if let Err(err) = sink.write_slice(data) {
                        first_err = Some(err);
                    } else {
                        emitted_len = emitted_len.saturating_add(data.len());
                    }
                }
            }
            let (meta, buf) = chunk.into_parts();
            self.chunk_buffers.push(buf);
            if first_err.is_none()
                && let Err(err) = rg.add_column_chunk(meta)
            {
                first_err = Some(ArrowError::Write(err));
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }

        self.bloom_scratch.clear();
        rg.finish(&mut self.bloom_scratch)?;
        if !self.bloom_scratch.is_empty() {
            sink.write_slice(&self.bloom_scratch)?;
            emitted_len = emitted_len.saturating_add(self.bloom_scratch.len());
        }
        Ok(Some((num_rows, emitted_len)))
    }

    /// Flushes any open row group, encodes the Parquet page indexes and `FileMetaData` tail,
    /// and queues the final [`Bytes`] chunk.
    ///
    /// Callers should drain all remaining bytes via [`Self::take_bytes`] or
    /// [`Self::drain_bytes`] after calling `finish`.
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::InvalidWriteState`] if already finished, or [`ArrowError::Write`]
    /// if finalization fails.
    pub fn finish(&mut self) -> Result<FinishedFileMeta, ArrowError> {
        if self.state.is_finished() {
            return Err(ArrowError::InvalidWriteState {
                reason: "finish() was already called".to_owned(),
            });
        }
        self.flush_row_group()?;
        let (meta, tail_bytes) = self.finalize_tail()?;
        let tail = Bytes::from(tail_bytes);
        let tail_len = tail.len();
        self.pending_output_bytes = self.pending_output_bytes.saturating_add(tail_len);
        self.pending_output.push_back(tail);
        Ok(meta)
    }

    /// Flushes any open row group and writes the trailing page indexes and footer directly
    /// into `writer`.
    pub(crate) fn finish_to<W: Write>(
        &mut self,
        writer: &mut W,
    ) -> Result<FinishedFileMeta, ArrowError> {
        if self.state.is_finished() {
            return Err(ArrowError::InvalidWriteState {
                reason: "finish() was already called".to_owned(),
            });
        }
        self.flush_row_group_to(writer)?;
        let (meta, tail_bytes) = self.finalize_tail()?;
        writer.write_all(&tail_bytes)?;
        Ok(meta)
    }

    fn finalize_tail(&mut self) -> Result<(FinishedFileMeta, Vec<u8>), ArrowError> {
        let prev = std::mem::replace(&mut self.state, EncoderState::Finished);
        let EncoderState::Ready(file_writer) = prev else {
            return Err(ArrowError::InvalidWriteState {
                reason: "finish() was already called".to_owned(),
            });
        };
        let pre_tail_offset = file_writer.file_offset();
        let num_rows = file_writer.total_rows();
        let row_group_count = file_writer.row_group_count();
        let tail_bytes = file_writer.finish()?;
        let tail_len = tail_bytes.len();
        if let Some(metrics) = self.options.metrics() {
            metrics.record_bytes(tail_len as u64);
        }
        Ok((
            FinishedFileMeta {
                num_rows,
                row_group_count,
                file_size: pre_tail_offset.saturating_add(tail_len as u64),
            },
            tail_bytes,
        ))
    }

    fn ensure_row_group_open(&mut self) -> Result<(), ArrowError> {
        match &self.state {
            EncoderState::RowGroupOpen { .. } => return Ok(()),
            EncoderState::Finished => {
                return Err(ArrowError::InvalidWriteState {
                    reason: "cannot open row group after finish()".to_owned(),
                });
            }
            EncoderState::Ready(_) => {}
        }
        #[cfg(feature = "encryption")]
        let next_rg_ordinal = match &self.state {
            EncoderState::Ready(fw) => u32::try_from(fw.row_group_count()).unwrap_or(u32::MAX),
            EncoderState::RowGroupOpen { .. } | EncoderState::Finished => 0,
        };
        for idx in 0..self.column_writers.len() {
            let buf = self.chunk_buffers.pop().unwrap_or_default();
            #[cfg(feature = "encryption")]
            let res = self.column_writers[idx].begin_chunk_for_row_group(buf, next_rg_ordinal);
            #[cfg(not(feature = "encryption"))]
            let res = self.column_writers[idx].begin_chunk(buf);
            if let Err(err) = res {
                for prev in &mut self.column_writers[..idx] {
                    if let Some(b) = prev.abort_chunk() {
                        self.chunk_buffers.push(b);
                    }
                }
                return Err(ArrowError::Write(err));
            }
        }
        let prev = std::mem::replace(&mut self.state, EncoderState::Finished);
        if let EncoderState::Ready(file_writer) = prev {
            self.state = EncoderState::RowGroupOpen {
                file_writer,
                rows: 0,
            };
        }
        Ok(())
    }

    fn abort_open_row_group(&mut self) {
        if !matches!(self.state, EncoderState::RowGroupOpen { .. }) {
            return;
        }
        for cw in &mut self.column_writers {
            if let Some(buf) = cw.abort_chunk() {
                self.chunk_buffers.push(buf);
            }
        }
        let prev = std::mem::replace(&mut self.state, EncoderState::Finished);
        if let EncoderState::RowGroupOpen { file_writer, .. } = prev {
            self.state = EncoderState::Ready(file_writer);
        }
    }
}

trait RowGroupSink {
    fn reserve(&mut self, bytes: usize);
    fn write_slice(&mut self, bytes: &[u8]) -> Result<(), ArrowError>;
}

impl RowGroupSink for BytesMut {
    fn reserve(&mut self, bytes: usize) {
        Self::reserve(self, bytes);
    }

    fn write_slice(&mut self, bytes: &[u8]) -> Result<(), ArrowError> {
        self.extend_from_slice(bytes);
        Ok(())
    }
}

struct IoWriteSink<'a, W>(&'a mut W);

impl<W: Write> RowGroupSink for IoWriteSink<'_, W> {
    fn reserve(&mut self, _bytes: usize) {}

    fn write_slice(&mut self, bytes: &[u8]) -> Result<(), ArrowError> {
        self.0.write_all(bytes)?;
        Ok(())
    }
}

fn validate_batch_schema(
    expected: &arrow_schema::Schema,
    actual: &arrow_schema::Schema,
) -> Result<(), ArrowError> {
    if expected.fields().len() != actual.fields().len() {
        return Err(ArrowError::SchemaMismatch {
            reason: format!(
                "expected {} columns, got {}",
                expected.fields().len(),
                actual.fields().len()
            ),
        });
    }
    for (idx, (exp_f, act_f)) in expected
        .fields()
        .iter()
        .zip(actual.fields().iter())
        .enumerate()
    {
        if exp_f.data_type() != act_f.data_type() {
            return Err(ArrowError::SchemaMismatch {
                reason: format!(
                    "column {idx} (`{}`): expected type {}, got {}",
                    exp_f.name(),
                    exp_f.data_type(),
                    act_f.data_type()
                ),
            });
        }
        // Nullable batch fields for a REQUIRED writer schema field are validated at runtime
        // by `write_flat_leaf` / `write_nested_leaf`, rejecting any actual nulls.
    }
    Ok(())
}
