//! Synchronous Arrow-to-Parquet writer ([`ArrowWriter`]) wrapping [`ArrowPushEncoder`]
//! and any [`std::io::Write`].

use std::io::Write;

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use parkay::schema::Schema as ParquetSchema;

use super::options::ArrowWriterOptions;
use super::push::{ArrowPushEncoder, FinishedFileMeta};
use crate::ArrowError;

/// Synchronous Parquet writer accepting Arrow [`RecordBatch`]es and streaming encoded bytes
/// into any [`std::io::Write`] sink.
#[derive(Debug)]
pub struct ArrowWriter<W> {
    writer: W,
    encoder: ArrowPushEncoder,
}

impl<W: Write> ArrowWriter<W> {
    /// Creates a new [`ArrowWriter`] writing to `writer` with `schema` and `options`.
    ///
    /// # Errors
    ///
    /// Returns an error if `schema` or `options` are invalid, or if writing the 4-byte
    /// Parquet header fails.
    pub fn try_new(
        mut writer: W,
        schema: SchemaRef,
        options: ArrowWriterOptions,
    ) -> Result<Self, ArrowError> {
        let mut encoder = ArrowPushEncoder::try_new(schema, options)?;
        drain_to_sync_writer(&mut encoder, &mut writer)?;
        Ok(Self { writer, encoder })
    }

    /// The Arrow schema configured on this writer.
    #[must_use]
    pub const fn arrow_schema(&self) -> &SchemaRef {
        self.encoder.arrow_schema()
    }

    /// The Parquet schema produced for this file.
    #[must_use]
    pub const fn parquet_schema(&self) -> &ParquetSchema {
        self.encoder.parquet_schema()
    }

    /// Estimated memory currently buffered by the writer in bytes.
    #[must_use]
    pub fn in_progress_size(&self) -> usize {
        self.encoder.memory_usage_bytes()
    }

    /// Writes `batch` to the file, flushing any completed row groups to the underlying sink.
    ///
    /// # Errors
    ///
    /// Returns an error if `batch` violates the schema or encoding/I/O fails.
    pub fn write(&mut self, batch: &RecordBatch) -> Result<(), ArrowError> {
        self.encoder.write(batch)?;
        drain_to_sync_writer(&mut self.encoder, &mut self.writer)
    }

    /// Flushes the currently open row group (if any) and flushes the underlying [`Write`].
    ///
    /// # Errors
    ///
    /// Returns an error if encoding or I/O fails.
    pub fn flush(&mut self) -> Result<(), ArrowError> {
        self.encoder.flush_row_group()?;
        drain_to_sync_writer(&mut self.encoder, &mut self.writer)?;
        self.writer.flush()?;
        Ok(())
    }

    /// Finalizes the Parquet file, writes the page indexes and footer, flushes the
    /// underlying sink, and returns the completed [`FinishedFileMeta`].
    ///
    /// # Errors
    ///
    /// Returns an error if finalization or I/O fails.
    pub fn close(self) -> Result<FinishedFileMeta, ArrowError> {
        let (_, meta) = self.into_inner()?;
        Ok(meta)
    }

    /// Finalizes the Parquet file and returns both the underlying sink `W` and
    /// [`FinishedFileMeta`].
    ///
    /// # Errors
    ///
    /// Returns an error if finalization or I/O fails.
    pub fn into_inner(mut self) -> Result<(W, FinishedFileMeta), ArrowError> {
        let meta = self.encoder.finish()?;
        drain_to_sync_writer(&mut self.encoder, &mut self.writer)?;
        self.writer.flush()?;
        Ok((self.writer, meta))
    }
}

fn drain_to_sync_writer<W: Write>(
    encoder: &mut ArrowPushEncoder,
    writer: &mut W,
) -> Result<(), ArrowError> {
    while let Some(chunk) = encoder.take_bytes() {
        writer.write_all(&chunk)?;
    }
    Ok(())
}
