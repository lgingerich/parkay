//! [`AsyncFileWriter`] adapter streaming Parquet [`Bytes`] to [`object_store::ObjectStore`].
//!
//! Uses zero-copy [`PutPayloadMut`] buffering with a single-PUT fast path for files smaller
//! than `chunk_size` and streaming multipart uploads (`ObjectStore::put_multipart`) for
//! larger files.

use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use object_store::path::Path as ObjectPath;
use object_store::{MultipartUpload, ObjectStore, ObjectStoreExt, PutPayload, PutPayloadMut};
use parkay_arrow::{ArrowError, AsyncFileWriter, WriteBoxFuture};

/// Default multipart upload part size (`10 MiB`, exceeding S3's 5 MiB minimum part size).
pub const OBJECT_STORE_WRITER_CHUNK_SIZE_DEFAULT: usize = 10 * 1024 * 1024;

/// [`AsyncFileWriter`] implementation streaming Parquet output to an [`ObjectStore`].
#[derive(Debug)]
pub struct ObjectStoreWriter {
    store: Arc<dyn ObjectStore>,
    location: ObjectPath,
    chunk_size: usize,
    buffer: PutPayloadMut,
    upload: Option<Box<dyn MultipartUpload>>,
    bytes_written: Option<Arc<AtomicU64>>,
}

impl ObjectStoreWriter {
    /// Creates a new [`ObjectStoreWriter`] targeting `location` in `store` with the default
    /// `10 MiB` part buffer.
    #[must_use]
    pub fn new(store: Arc<dyn ObjectStore>, location: ObjectPath) -> Self {
        Self {
            store,
            location,
            chunk_size: OBJECT_STORE_WRITER_CHUNK_SIZE_DEFAULT,
            buffer: PutPayloadMut::new(),
            upload: None,
            bytes_written: None,
        }
    }

    /// Overrides the multipart chunk size in bytes (clamped to at least 1 byte).
    #[must_use]
    pub fn with_buffer_size(mut self, chunk_size: usize) -> Self {
        self.chunk_size = chunk_size.max(1);
        self
    }

    /// Attaches an atomic byte counter updated on every accepted [`Self::write`] buffer.
    #[must_use]
    pub fn with_bytes_written_counter(mut self, counter: Arc<AtomicU64>) -> Self {
        self.bytes_written = Some(counter);
        self
    }

    /// The backing [`ObjectStore`].
    #[must_use]
    pub const fn store(&self) -> &Arc<dyn ObjectStore> {
        &self.store
    }

    /// The target object path within [`Self::store`].
    #[must_use]
    pub const fn location(&self) -> &ObjectPath {
        &self.location
    }
}

fn object_store_err_to_arrow(err: object_store::Error) -> ArrowError {
    ArrowError::Io(io::Error::other(err))
}

impl AsyncFileWriter for ObjectStoreWriter {
    fn write(&mut self, mut data: Bytes) -> WriteBoxFuture<'_, Result<(), ArrowError>> {
        Box::pin(async move {
            if data.is_empty() {
                return Ok(());
            }
            if let Some(counter) = &self.bytes_written {
                counter.fetch_add(data.len() as u64, Ordering::Relaxed);
            }
            while !data.is_empty() {
                let remaining = self.chunk_size.saturating_sub(self.buffer.content_length());
                if data.len() < remaining {
                    self.buffer.push(data);
                    return Ok(());
                }
                let head = data.split_to(remaining);
                self.buffer.push(head);
                let payload: PutPayload = std::mem::take(&mut self.buffer).into();
                if self.upload.is_none() {
                    let upload = self
                        .store
                        .put_multipart(&self.location)
                        .await
                        .map_err(object_store_err_to_arrow)?;
                    self.upload = Some(upload);
                }
                if let Some(upload) = self.upload.as_mut() {
                    upload
                        .put_part(payload)
                        .await
                        .map_err(object_store_err_to_arrow)?;
                }
            }
            Ok(())
        })
    }

    fn complete(&mut self) -> WriteBoxFuture<'_, Result<(), ArrowError>> {
        Box::pin(async move {
            let remaining: PutPayload = std::mem::take(&mut self.buffer).into();
            if let Some(mut upload) = self.upload.take() {
                if remaining.content_length() > 0
                    && let Err(err) = upload.put_part(remaining).await
                {
                    drop(upload.abort().await);
                    return Err(object_store_err_to_arrow(err));
                }
                if let Err(err) = upload.complete().await {
                    drop(upload.abort().await);
                    return Err(object_store_err_to_arrow(err));
                }
            } else {
                drop(
                    self.store
                        .put(&self.location, remaining)
                        .await
                        .map_err(object_store_err_to_arrow)?,
                );
            }
            Ok(())
        })
    }

    fn abort(&mut self) -> WriteBoxFuture<'_, Result<(), ArrowError>> {
        Box::pin(async move {
            drop(std::mem::take(&mut self.buffer));
            if let Some(mut upload) = self.upload.take() {
                upload.abort().await.map_err(object_store_err_to_arrow)?;
            }
            Ok(())
        })
    }
}
