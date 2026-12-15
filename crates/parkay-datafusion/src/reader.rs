//! [`AsyncFileReader`] adapter backed by [`object_store::ObjectStore`].

use std::io;
use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use object_store::path::Path as ObjectPath;
use object_store::{ObjectMeta, ObjectStore, ObjectStoreExt};
use parkay_arrow::{ArrowError, AsyncFileReader, BoxFuture};

/// [`AsyncFileReader`] implementation reading positioned byte ranges from an
/// [`ObjectStore`].
#[derive(Debug, Clone)]
pub struct ObjectStoreReader {
    store: Arc<dyn ObjectStore>,
    location: ObjectPath,
    size: u64,
}

impl ObjectStoreReader {
    /// Creates a new reader for `location` of known byte length `size` in `store`.
    #[must_use]
    pub fn new(store: Arc<dyn ObjectStore>, location: ObjectPath, size: u64) -> Self {
        Self {
            store,
            location,
            size,
        }
    }

    /// Creates a new reader from an [`ObjectMeta`] entry in `store`.
    #[must_use]
    pub fn from_meta(store: Arc<dyn ObjectStore>, meta: &ObjectMeta) -> Self {
        Self::new(store, meta.location.clone(), meta.size)
    }

    /// The backing [`ObjectStore`].
    #[must_use]
    pub const fn store(&self) -> &Arc<dyn ObjectStore> {
        &self.store
    }

    /// The object path within the store.
    #[must_use]
    pub const fn location(&self) -> &ObjectPath {
        &self.location
    }

    /// Total length of the object in bytes.
    #[must_use]
    pub const fn size(&self) -> u64 {
        self.size
    }

    /// Total length of the object in bytes.
    #[must_use]
    pub const fn len(&self) -> u64 {
        self.size
    }

    /// Returns `true` if the object has zero bytes.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.size == 0
    }
}

impl AsyncFileReader for ObjectStoreReader {
    fn len(&self) -> u64 {
        self.size
    }

    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, Result<Bytes, ArrowError>> {
        Box::pin(async move {
            self.store
                .get_range(&self.location, range)
                .await
                .map_err(|err| ArrowError::Io(io::Error::other(err)))
        })
    }

    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, Result<Vec<Bytes>, ArrowError>> {
        Box::pin(async move {
            if ranges.is_empty() {
                return Ok(Vec::new());
            }
            self.store
                .get_ranges(&self.location, &ranges)
                .await
                .map_err(|err| ArrowError::Io(io::Error::other(err)))
        })
    }
}
