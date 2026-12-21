//! [`AsyncFileWriter`] adapter streaming Parquet [`Bytes`] to [`object_store::ObjectStore`].
//!
//! Uses zero-copy [`PutPayloadMut`] buffering with a single-PUT fast path for files smaller
//! than `chunk_size` and pipelined multipart uploads (`ObjectStore::put_multipart`) with
//! bounded part concurrency for larger files.

use std::fmt;
use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::stream::FuturesUnordered;
use object_store::path::Path as ObjectPath;
use object_store::{
    MultipartUpload, ObjectStore, ObjectStoreExt, PutPayload, PutPayloadMut, UploadPart,
};
use parkay_arrow::{ArrowError, AsyncFileWriter, WriteBoxFuture};

/// Default multipart upload part size (`10 MiB`, exceeding S3's 5 MiB minimum part size).
pub const OBJECT_STORE_WRITER_CHUNK_SIZE_DEFAULT: usize = 10 * 1024 * 1024;

/// Default maximum number of multipart `put_part` requests pipelined concurrently.
pub const OBJECT_STORE_WRITER_MAX_CONCURRENCY_DEFAULT: usize = 4;

/// [`AsyncFileWriter`] implementation streaming Parquet output to an [`ObjectStore`].
pub struct ObjectStoreWriter {
    store: Arc<dyn ObjectStore>,
    location: ObjectPath,
    chunk_size: usize,
    max_concurrency: usize,
    buffer: PutPayloadMut,
    upload: Option<Box<dyn MultipartUpload>>,
    in_flight: FuturesUnordered<UploadPart>,
    bytes_written: Option<Arc<AtomicU64>>,
}

impl fmt::Debug for ObjectStoreWriter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ObjectStoreWriter")
            .field("location", &self.location)
            .field("chunk_size", &self.chunk_size)
            .field("max_concurrency", &self.max_concurrency)
            .field("buffered_bytes", &self.buffer.content_length())
            .field("multipart_active", &self.upload.is_some())
            .field("in_flight_parts", &self.in_flight.len())
            .finish_non_exhaustive()
    }
}

impl ObjectStoreWriter {
    /// Creates a new [`ObjectStoreWriter`] targeting `location` in `store` with the default
    /// `10 MiB` part buffer and up to `4` concurrent in-flight parts.
    #[must_use]
    pub fn new(store: Arc<dyn ObjectStore>, location: ObjectPath) -> Self {
        Self {
            store,
            location,
            chunk_size: OBJECT_STORE_WRITER_CHUNK_SIZE_DEFAULT,
            max_concurrency: OBJECT_STORE_WRITER_MAX_CONCURRENCY_DEFAULT,
            buffer: PutPayloadMut::new(),
            upload: None,
            in_flight: FuturesUnordered::new(),
            bytes_written: None,
        }
    }

    /// Overrides the multipart chunk size in bytes (clamped to at least 1 byte).
    #[must_use]
    pub fn with_buffer_size(mut self, chunk_size: usize) -> Self {
        self.chunk_size = chunk_size.max(1);
        self
    }

    /// Overrides the maximum number of concurrent in-flight multipart `put_part` requests
    /// (clamped to at least 1).
    #[must_use]
    pub fn with_max_concurrency(mut self, max_concurrency: usize) -> Self {
        self.max_concurrency = max_concurrency.max(1);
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

    async fn abort_active_upload(&mut self) {
        self.in_flight.clear();
        drop(std::mem::take(&mut self.buffer));
        if let Some(mut upload) = self.upload.take() {
            drop(upload.abort().await);
        }
    }

    async fn drain_one_in_flight(&mut self) -> Result<(), ArrowError> {
        if let Some(res) = self.in_flight.next().await
            && let Err(err) = res
        {
            self.abort_active_upload().await;
            return Err(object_store_err_to_arrow(err));
        }
        Ok(())
    }

    async fn drain_all_in_flight(&mut self) -> Result<(), ArrowError> {
        while let Some(res) = self.in_flight.next().await {
            if let Err(err) = res {
                self.abort_active_upload().await;
                return Err(object_store_err_to_arrow(err));
            }
        }
        Ok(())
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
                while self.in_flight.len() >= self.max_concurrency {
                    self.drain_one_in_flight().await?;
                }
                if let Some(upload) = self.upload.as_mut() {
                    self.in_flight.push(upload.put_part(payload));
                }
            }
            Ok(())
        })
    }

    fn complete(&mut self) -> WriteBoxFuture<'_, Result<(), ArrowError>> {
        Box::pin(async move {
            let remaining: PutPayload = std::mem::take(&mut self.buffer).into();
            if self.upload.is_some() {
                if remaining.content_length() > 0 {
                    while self.in_flight.len() >= self.max_concurrency {
                        self.drain_one_in_flight().await?;
                    }
                    if let Some(upload) = self.upload.as_mut() {
                        self.in_flight.push(upload.put_part(remaining));
                    }
                }
                self.drain_all_in_flight().await?;
                if let Some(mut upload) = self.upload.take()
                    && let Err(err) = upload.complete().await
                {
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
            self.in_flight.clear();
            drop(std::mem::take(&mut self.buffer));
            if let Some(mut upload) = self.upload.take() {
                upload.abort().await.map_err(object_store_err_to_arrow)?;
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use bytes::Bytes;
    use object_store::ObjectStoreExt;
    use object_store::memory::InMemory;
    use object_store::path::Path as ObjectPath;
    use parkay_arrow::AsyncFileWriter;

    use super::ObjectStoreWriter;

    #[tokio::test]
    async fn pipelined_multipart_upload_writes_exact_bytes() {
        let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
        let loc = ObjectPath::from("nested/pipelined.parquet");
        let mut writer = ObjectStoreWriter::new(Arc::clone(&store), loc.clone())
            .with_buffer_size(64)
            .with_max_concurrency(3);

        let expected: Vec<u8> = (0..1_000_usize).map(|i| (i % 251) as u8).collect();
        for chunk in expected.chunks(37) {
            writer
                .write(Bytes::copy_from_slice(chunk))
                .await
                .expect("write chunk");
        }
        writer.complete().await.expect("complete upload");

        let got = store
            .get(&loc)
            .await
            .expect("get object")
            .bytes()
            .await
            .expect("read bytes");
        assert_eq!(got.as_ref(), expected.as_slice());

        // Sanity check single-PUT fast path still works for payloads < chunk_size.
        let small_loc = ObjectPath::from("small.parquet");
        let mut small =
            ObjectStoreWriter::new(Arc::clone(&store), small_loc.clone()).with_buffer_size(1024);
        small
            .write(Bytes::from_static(b"PAR1testPAR1"))
            .await
            .expect("write small");
        small.complete().await.expect("complete small");
        let got_small = store
            .get(&small_loc)
            .await
            .expect("get small")
            .bytes()
            .await
            .expect("read small");
        assert_eq!(got_small.as_ref(), b"PAR1testPAR1");
    }
}
