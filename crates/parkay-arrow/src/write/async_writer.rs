//! Runtime-agnostic asynchronous Parquet writer ([`AsyncFileWriter`] and
//! [`AsyncArrowWriter`]) layered over [`ArrowPushEncoder`].
//!
//! Mirrors [`AsyncFileReader`](crate::AsyncFileReader): depends only on
//! [`std::future::Future`] and [`bytes::Bytes`] with zero `tokio` or `futures-io`
//! dependencies.

use std::pin::Pin;

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use bytes::Bytes;
use parkay::schema::Schema as ParquetSchema;

use super::options::ArrowWriterOptions;
use super::push::{ArrowPushEncoder, FinishedFileMeta};
use crate::ArrowError;

/// Heap-allocated, `Send` future returned by [`AsyncFileWriter`] methods.
pub type WriteBoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Asynchronous streaming byte sink for [`AsyncArrowWriter`].
///
/// Implementors stream sequential [`Bytes`] buffers to any async storage backend (multipart
/// object-store uploads, async files, network streams, or in-memory `Vec<u8>`).
pub trait AsyncFileWriter: Send {
    /// Appends `data` sequentially to the output stream.
    fn write(&mut self, data: Bytes) -> WriteBoxFuture<'_, Result<(), ArrowError>>;

    /// Commits and closes the output stream after the final Parquet footer has been written.
    fn complete(&mut self) -> WriteBoxFuture<'_, Result<(), ArrowError>>;

    /// Aborts an incomplete write (for example, cancelling an in-progress multipart upload).
    fn abort(&mut self) -> WriteBoxFuture<'_, Result<(), ArrowError>> {
        Box::pin(std::future::ready(Ok(())))
    }
}

impl AsyncFileWriter for Box<dyn AsyncFileWriter> {
    #[inline]
    fn write(&mut self, data: Bytes) -> WriteBoxFuture<'_, Result<(), ArrowError>> {
        (**self).write(data)
    }

    #[inline]
    fn complete(&mut self) -> WriteBoxFuture<'_, Result<(), ArrowError>> {
        (**self).complete()
    }

    #[inline]
    fn abort(&mut self) -> WriteBoxFuture<'_, Result<(), ArrowError>> {
        (**self).abort()
    }
}

impl AsyncFileWriter for Vec<u8> {
    fn write(&mut self, data: Bytes) -> WriteBoxFuture<'_, Result<(), ArrowError>> {
        self.extend_from_slice(&data);
        Box::pin(std::future::ready(Ok(())))
    }

    fn complete(&mut self) -> WriteBoxFuture<'_, Result<(), ArrowError>> {
        Box::pin(std::future::ready(Ok(())))
    }
}

/// Runtime-agnostic asynchronous Parquet writer accepting Arrow [`RecordBatch`]es and
/// streaming encoded [`Bytes`] to any [`AsyncFileWriter`].
#[derive(Debug)]
pub struct AsyncArrowWriter<W> {
    writer: W,
    encoder: ArrowPushEncoder,
}

impl<W: AsyncFileWriter> AsyncArrowWriter<W> {
    /// Creates a new [`AsyncArrowWriter`] writing to `writer` with `schema` and `options`.
    ///
    /// Note that the 4-byte `PAR1` header is queued inside the encoder and flushed on the
    /// first [`Self::write`], [`Self::flush`], or [`Self::close`] call so construction stays
    /// synchronous.
    ///
    /// # Errors
    ///
    /// Returns an error if `schema` or `options` are invalid.
    pub fn try_new(
        writer: W,
        schema: SchemaRef,
        options: ArrowWriterOptions,
    ) -> Result<Self, ArrowError> {
        let encoder = ArrowPushEncoder::try_new(schema, options)?;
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

    /// Encodes `batch` and streams any newly emitted [`Bytes`] chunks to `W`.
    ///
    /// # Errors
    ///
    /// Returns an error if encoding or writing to `W` fails.
    pub async fn write(&mut self, batch: &RecordBatch) -> Result<(), ArrowError> {
        self.encoder.write(batch)?;
        drain_to_async_writer(&mut self.encoder, &mut self.writer).await
    }

    /// Flushes the currently open row group (if any) and streams its bytes to `W`.
    ///
    /// # Errors
    ///
    /// Returns an error if encoding or writing to `W` fails.
    pub async fn flush(&mut self) -> Result<(), ArrowError> {
        self.encoder.flush_row_group()?;
        drain_to_async_writer(&mut self.encoder, &mut self.writer).await
    }

    /// Finalizes the Parquet file, writes all remaining bytes, calls
    /// [`AsyncFileWriter::complete`], and returns [`FinishedFileMeta`].
    ///
    /// If writing or completing fails, attempts a best-effort [`AsyncFileWriter::abort`]
    /// before returning the original error.
    ///
    /// # Errors
    ///
    /// Returns an error if finalization or committing the sink fails.
    pub async fn close(self) -> Result<FinishedFileMeta, ArrowError> {
        let (_, meta) = self.into_inner().await?;
        Ok(meta)
    }

    /// Finalizes the Parquet file and returns both the underlying sink `W` and
    /// [`FinishedFileMeta`].
    ///
    /// # Errors
    ///
    /// Returns an error if finalization or committing the sink fails.
    pub async fn into_inner(mut self) -> Result<(W, FinishedFileMeta), ArrowError> {
        let meta = match self.encoder.finish() {
            Ok(meta) => meta,
            Err(err) => {
                drop(self.writer.abort().await);
                return Err(err);
            }
        };
        if let Err(err) = drain_to_async_writer(&mut self.encoder, &mut self.writer).await {
            drop(self.writer.abort().await);
            return Err(err);
        }
        if let Err(err) = self.writer.complete().await {
            drop(self.writer.abort().await);
            return Err(err);
        }
        Ok((self.writer, meta))
    }

    /// Aborts the underlying [`AsyncFileWriter`] without finalizing the Parquet file.
    ///
    /// # Errors
    ///
    /// Returns any error reported by [`AsyncFileWriter::abort`].
    pub async fn abort(mut self) -> Result<(), ArrowError> {
        self.writer.abort().await
    }
}

async fn drain_to_async_writer<W: AsyncFileWriter>(
    encoder: &mut ArrowPushEncoder,
    writer: &mut W,
) -> Result<(), ArrowError> {
    while let Some(chunk) = encoder.take_bytes() {
        writer.write(chunk).await?;
    }
    Ok(())
}
