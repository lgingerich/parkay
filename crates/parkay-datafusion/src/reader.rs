//! [`AsyncFileReader`] adapter backed by [`object_store::ObjectStore`], plus
//! low-level extensibility hooks ([`ParkayFileReaderFactory`],
//! [`DefaultParkayFileReaderFactory`], [`ParkayFileSchemaProvider`], and
//! `ParkayEncryptionFactory`).

use std::fmt::Debug;
use std::io;
use std::ops::Range;
use std::sync::Arc;

use arrow_schema::SchemaRef;
#[cfg(feature = "encryption")]
use async_trait::async_trait;
use bytes::Bytes;
use datafusion_common::Result as DFResult;
use datafusion_datasource::PartitionedFile;
use datafusion_physical_plan::metrics::ExecutionPlanMetricsSet;
use object_store::path::Path as ObjectPath;
use object_store::{ObjectMeta, ObjectStore, ObjectStoreExt};
use parkay::metadata::Schema as ParquetSchema;
#[cfg(feature = "encryption")]
use parkay_arrow::FileDecryptionProperties;
use parkay_arrow::{ArrowError, AsyncFileReader, BoxFuture};

/// Factory creating per-file [`AsyncFileReader`] instances during Parquet scan execution.
///
/// Implement this trait and install it via
/// [`ParkaySource::with_file_reader_factory`](crate::ParkaySource::with_file_reader_factory)
/// to customize storage I/O (custom caching, prefetching, instrumentation, or non-`ObjectStore`
/// backends) without depending on `arrow-rs`'s `parquet` crate.
pub trait ParkayFileReaderFactory: Debug + Send + Sync + 'static {
    /// Creates an [`AsyncFileReader`] for `partitioned_file` in `partition_index`.
    ///
    /// # Errors
    ///
    /// Returns a `DataFusion` error if the reader cannot be constructed for `partitioned_file`.
    fn create_reader(
        &self,
        partition_index: usize,
        partitioned_file: &PartitionedFile,
        metadata_size_hint: Option<usize>,
        metrics: &ExecutionPlanMetricsSet,
    ) -> DFResult<Box<dyn AsyncFileReader>>;
}

/// Default [`ParkayFileReaderFactory`] creating [`ObjectStoreReader`] instances backed by
/// an [`ObjectStore`].
#[derive(Debug, Clone)]
pub struct DefaultParkayFileReaderFactory {
    store: Arc<dyn ObjectStore>,
}

impl DefaultParkayFileReaderFactory {
    /// Creates a new [`DefaultParkayFileReaderFactory`] backed by `store`.
    #[must_use]
    pub const fn new(store: Arc<dyn ObjectStore>) -> Self {
        Self { store }
    }

    /// Returns the backing [`ObjectStore`].
    #[must_use]
    pub const fn store(&self) -> &Arc<dyn ObjectStore> {
        &self.store
    }
}

impl ParkayFileReaderFactory for DefaultParkayFileReaderFactory {
    fn create_reader(
        &self,
        _partition_index: usize,
        partitioned_file: &PartitionedFile,
        _metadata_size_hint: Option<usize>,
        _metrics: &ExecutionPlanMetricsSet,
    ) -> DFResult<Box<dyn AsyncFileReader>> {
        Ok(Box::new(ObjectStoreReader::from_meta(
            Arc::clone(&self.store),
            &partitioned_file.object_meta,
        )))
    }
}

/// Custom policy deriving a file's Arrow [`SchemaRef`] from its physical Parquet
/// [`ParquetSchema`] during lazy file opening.
///
/// Install with
/// [`ParkaySource::with_schema_provider`](crate::ParkaySource::with_schema_provider).
/// Runs after footer loading and before decode-time coercions and expression adaptation,
/// allowing custom field-ID mapping or schema evolution without loading footers at planning
/// time.
pub trait ParkayFileSchemaProvider: Debug + Send + Sync + 'static {
    /// Returns the complete Arrow schema for the physical file (excluding partition and
    /// virtual columns).
    ///
    /// # Errors
    ///
    /// Returns a `DataFusion` error if the schema cannot be derived for `parquet_schema`.
    fn schema(&self, parquet_schema: &ParquetSchema) -> DFResult<SchemaRef>;
}

/// Asynchronous factory providing per-file [`FileDecryptionProperties`] for Parquet Modular
/// Encryption (PME) scans.
///
/// Install with
/// [`ParkaySource::with_encryption_factory`](crate::ParkaySource::with_encryption_factory)
/// or [`ParkayFormat::with_encryption_factory`](crate::ParkayFormat::with_encryption_factory).
#[cfg(feature = "encryption")]
#[async_trait]
pub trait ParkayEncryptionFactory: Debug + Send + Sync + 'static {
    /// Returns decryption properties for the file at `file_location`, or `Ok(None)` if the
    /// file is unencrypted.
    async fn get_file_decryption_properties(
        &self,
        file_location: &ObjectPath,
    ) -> DFResult<Option<FileDecryptionProperties>>;
}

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
