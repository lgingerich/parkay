//! Shared opened Parquet file handle ([`ParquetFile`]) amortizing footer I/O, Thrift
//! metadata parsing, and Arrow schema planning across multiple readers or worker tasks.

use std::io;
use std::path::Path;
use std::sync::Arc;

use arrow_schema::{DataType, SchemaRef};
use parkay::Limits;
use parkay::read::column::ReadOptions;
#[cfg(feature = "encryption")]
use parkay::read::metadata::open_encrypted;
use parkay::read::metadata::{Metadata, Opened, open};
use parkay::schema::Schema as ParquetSchema;

use super::options::FilterFlags;
use super::{ArrowReaderOptions, ChunkReader, FileChunkReader};
use crate::ArrowError;
#[cfg(feature = "async")]
use crate::read::async_reader::AsyncFileReader;
use crate::read::schema::{ArrowSchemaPlan, LazySchemaPlan};

/// Minimum valid Parquet file size: 4-byte footer length plus 4-byte magic.
const TRAILER_SIZE: u64 = 8;

/// Shared, cheaply cloneable handle to an opened Parquet file's footer, schema, and Arrow
/// read plan.
///
/// Opening a file once via [`Self::open`], [`Self::open_path`], or [`Self::open_async`]
/// amortizes footer I/O, Thrift parsing, and Arrow schema compilation across multiple
/// [`ParquetRecordBatchReaderBuilder::from_file`](super::ParquetRecordBatchReaderBuilder::from_file)
/// or `ParquetRecordBatchStreamBuilder::from_file` instances (for example, parallel workers
/// reading disjoint [`RowGroupMorsel`](super::RowGroupMorsel)s).
#[derive(Debug, Clone)]
pub struct ParquetFile {
    metadata: Arc<Metadata>,
    parquet_schema: Arc<ParquetSchema>,
    plan: LazySchemaPlan,
    limits: Limits,
    read_options: ReadOptions,
    filter_flags: FilterFlags,
}

impl ParquetFile {
    /// Opens a Parquet file from a synchronous [`ChunkReader`] using a speculative tail
    /// read, decoding its footer and compiling the Arrow schema plan once.
    ///
    /// # Errors
    ///
    /// Returns an error if reading the footer fails or the schema is invalid.
    pub fn open(
        reader: &impl ChunkReader,
        options: &ArrowReaderOptions,
    ) -> Result<Self, ArrowError> {
        let file_size = reader.len();
        if file_size < TRAILER_SIZE {
            return Err(ArrowError::Open(parkay::errors::OpenError::FileTooSmall {
                file_size,
            }));
        }
        let tail_start = file_size - file_size.min(options.initial_tail_size());
        let tail = reader.get_bytes(tail_start..file_size)?;
        match step_open_tail(&tail, file_size, options)? {
            TailStep::Opened(file) => Ok(file),
            TailStep::RetryFrom(start) => {
                if start >= tail_start {
                    return Err(incomplete_footer_error());
                }
                let prefix = reader.get_bytes(start..tail_start)?;
                let full_tail = concat_footer_prefix_and_tail(&prefix, &tail, file_size - start)?;
                match step_open_tail(&full_tail, file_size, options)? {
                    TailStep::Opened(file) => Ok(file),
                    TailStep::RetryFrom(_) => Err(incomplete_footer_error()),
                }
            }
        }
    }

    /// Opens a Parquet file at `path` with explicit `options`.
    ///
    /// # Errors
    ///
    /// Returns an error if opening the file, reading the footer, or resolving the schema
    /// fails.
    pub fn open_path(
        path: impl AsRef<Path>,
        options: &ArrowReaderOptions,
    ) -> Result<Self, ArrowError> {
        let reader = FileChunkReader::open(path)?;
        Self::open(&reader, options)
    }

    /// Opens a Parquet file from an asynchronous [`AsyncFileReader`] using a speculative
    /// tail read, decoding its footer and compiling the Arrow schema plan once.
    ///
    /// # Errors
    ///
    /// Returns an error if reading the footer fails or the schema is invalid.
    #[cfg(feature = "async")]
    pub async fn open_async(
        reader: &mut impl AsyncFileReader,
        options: &ArrowReaderOptions,
    ) -> Result<Self, ArrowError> {
        let file_size = reader.len();
        if file_size < TRAILER_SIZE {
            return Err(ArrowError::Open(parkay::errors::OpenError::FileTooSmall {
                file_size,
            }));
        }
        let tail_start = file_size - file_size.min(options.initial_tail_size());
        let tail = reader.get_bytes(tail_start..file_size).await?;
        match step_open_tail(&tail, file_size, options)? {
            TailStep::Opened(file) => Ok(file),
            TailStep::RetryFrom(start) => {
                if start >= tail_start {
                    return Err(incomplete_footer_error());
                }
                let prefix = reader.get_bytes(start..tail_start).await?;
                let full_tail = concat_footer_prefix_and_tail(&prefix, &tail, file_size - start)?;
                match step_open_tail(&full_tail, file_size, options)? {
                    TailStep::Opened(file) => Ok(file),
                    TailStep::RetryFrom(_) => Err(incomplete_footer_error()),
                }
            }
        }
    }

    /// Constructs a [`ParquetFile`] from already-decoded [`Metadata`] and
    /// [`ParquetSchema`] handles without performing any I/O.
    ///
    /// # Errors
    ///
    /// Returns an error if the Arrow schema plan cannot be built from `metadata` and
    /// `parquet_schema`.
    pub fn from_parts(
        metadata: Arc<Metadata>,
        parquet_schema: Arc<ParquetSchema>,
        options: &ArrowReaderOptions,
    ) -> Result<Self, ArrowError> {
        let plan = ArrowSchemaPlan::try_new_deferred(
            &metadata,
            &parquet_schema,
            options.schema_options().clone(),
        )?;
        Ok(Self {
            metadata,
            parquet_schema,
            plan: LazySchemaPlan::new(Arc::new(plan)),
            limits: options.limits(),
            read_options: options.read_options(),
            filter_flags: options.filter_flags(),
        })
    }

    /// The opened Parquet [`Metadata`].
    #[must_use]
    pub fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    /// Shared [`Arc`] handle to the opened Parquet [`Metadata`].
    #[must_use]
    pub const fn metadata_arc(&self) -> &Arc<Metadata> {
        &self.metadata
    }

    /// The opened Parquet [`ParquetSchema`].
    #[must_use]
    pub fn parquet_schema(&self) -> &ParquetSchema {
        &self.parquet_schema
    }

    /// Shared [`Arc`] handle to the opened Parquet [`ParquetSchema`].
    #[must_use]
    pub const fn parquet_schema_arc(&self) -> &Arc<ParquetSchema> {
        &self.parquet_schema
    }

    /// The resolved Arrow [`SchemaRef`] for all columns in the file.
    ///
    /// When opened with [`DictionaryPolicy::Preserve`](crate::DictionaryPolicy::Preserve),
    /// inspecting the unprojected schema lazily resolves per-column dictionary preservation
    /// across all columns. Prefer [`Self::field_index`] or [`Self::flat_leaf_column`] (or
    /// project a builder first) to stay `O(projected)` on wide tables.
    #[must_use]
    pub fn arrow_schema(&self) -> &SchemaRef {
        self.plan().arrow_schema()
    }

    /// The compiled [`ArrowSchemaPlan`] for all columns in the file.
    #[must_use]
    pub fn plan(&self) -> &ArrowSchemaPlan {
        self.plan.resolve(&self.metadata, &self.parquet_schema)
    }

    /// Returns the top-level Arrow field index matching `arrow_field_name`, without
    /// triggering full-schema dictionary inspection.
    #[must_use]
    pub fn field_index(&self, arrow_field_name: &str) -> Option<usize> {
        self.plan.base().field_index(arrow_field_name)
    }

    /// Returns the Parquet leaf column index for a top-level scalar Arrow field named
    /// `arrow_field_name`, without triggering full-schema dictionary inspection.
    #[must_use]
    pub fn flat_leaf_column(&self, arrow_field_name: &str) -> Option<u32> {
        self.plan.base().flat_leaf_column(arrow_field_name)
    }

    /// Returns the underlying value [`DataType`] (unwrapping any `Dictionary(_, V)`) for a
    /// top-level scalar Arrow field named `arrow_field_name`, without triggering
    /// full-schema dictionary inspection.
    #[must_use]
    pub fn flat_leaf_value_type(&self, arrow_field_name: &str) -> Option<&DataType> {
        self.plan.base().flat_leaf_value_type(arrow_field_name)
    }

    /// Returns all Parquet leaf column indices under top-level Arrow field `field_index`,
    /// without triggering full-schema dictionary inspection.
    #[must_use]
    pub fn field_leaf_columns(&self, field_index: usize) -> Option<Vec<u32>> {
        self.plan.base().field_leaf_columns(field_index)
    }

    /// Resolves a nested struct field path beneath top-level Arrow field `field_index` to
    /// its Parquet leaf column indices, without triggering full-schema dictionary inspection.
    #[must_use]
    pub fn field_path_leaf_columns(
        &self,
        field_index: usize,
        struct_path: &[&str],
    ) -> Option<Vec<u32>> {
        self.plan
            .base()
            .field_path_leaf_columns(field_index, struct_path)
    }

    /// Computes the pruned Parquet leaf column indices under top-level Arrow field
    /// `field_index` when cast to a narrower nested `target_type`, without triggering
    /// full-schema dictionary inspection.
    #[must_use]
    pub fn field_clipped_leaf_columns(
        &self,
        field_index: usize,
        target_type: &DataType,
    ) -> Option<Vec<u32>> {
        self.plan
            .base()
            .field_clipped_leaf_columns(field_index, target_type)
    }

    /// Number of row groups in this file.
    #[must_use]
    pub fn row_group_count(&self) -> u32 {
        self.metadata.row_group_count()
    }

    /// Configured resource [`Limits`].
    #[must_use]
    pub const fn limits(&self) -> &Limits {
        &self.limits
    }

    /// Whether page CRC32 checksums are verified on read.
    #[must_use]
    pub const fn verify_checksums(&self) -> bool {
        self.read_options.verify_checksums()
    }

    /// Whether encoded pushdown is enabled on read.
    #[must_use]
    pub const fn encoded_pushdown(&self) -> bool {
        self.read_options.encoded_pushdown()
    }

    pub(crate) fn into_parts(
        self,
    ) -> (
        Arc<Metadata>,
        Arc<ParquetSchema>,
        LazySchemaPlan,
        Limits,
        ReadOptions,
        FilterFlags,
    ) {
        (
            self.metadata,
            self.parquet_schema,
            self.plan,
            self.limits,
            self.read_options,
            self.filter_flags,
        )
    }
}

enum TailStep {
    Opened(ParquetFile),
    RetryFrom(u64),
}

fn step_open_tail(
    tail: &[u8],
    file_size: u64,
    options: &ArrowReaderOptions,
) -> Result<TailStep, ArrowError> {
    let limits = options.limits();
    #[cfg(feature = "encryption")]
    let opened = if let Some(decryption) = options.decryption_properties() {
        open_encrypted(tail, file_size, &limits, None, decryption)?
    } else {
        open(tail, file_size, &limits, None)?
    };
    #[cfg(not(feature = "encryption"))]
    let opened = open(tail, file_size, &limits, None)?;

    match opened {
        Opened::File {
            metadata,
            schema: Some(schema),
        } => ParquetFile::from_parts(Arc::new(metadata), Arc::new(schema), options)
            .map(TailStep::Opened),
        Opened::File { schema: None, .. } => Err(incomplete_footer_error()),
        Opened::MissingBytes { start, .. } => Ok(TailStep::RetryFrom(start)),
    }
}

fn concat_footer_prefix_and_tail(
    prefix: &[u8],
    tail: &[u8],
    expected_len: u64,
) -> Result<Vec<u8>, ArrowError> {
    let total = prefix.len().saturating_add(tail.len());
    if total as u64 != expected_len {
        return Err(incomplete_footer_error());
    }
    let mut combined = Vec::with_capacity(total);
    combined.extend_from_slice(prefix);
    combined.extend_from_slice(tail);
    Ok(combined)
}

fn incomplete_footer_error() -> ArrowError {
    io::Error::new(
        io::ErrorKind::UnexpectedEof,
        "footer remained incomplete after fetching requested tail",
    )
    .into()
}

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use bytes::Bytes;
    use parkay::errors::OpenError;

    use super::{ArrowReaderOptions, ParquetFile};
    use crate::ArrowError;
    use crate::read::reader::ChunkReader;

    /// Reader that panics if `get_bytes` is ever invoked, asserting short files fail
    /// before issuing a `0..0` (or `< 8`-byte) read.
    struct PanicOnReadReader {
        len: u64,
    }

    impl ChunkReader for PanicOnReadReader {
        fn len(&self) -> u64 {
            self.len
        }

        fn get_bytes(&self, range: Range<u64>) -> Result<Bytes, ArrowError> {
            panic!("unexpected get_bytes({range:?}) on {}-byte file", self.len);
        }
    }

    #[cfg(feature = "async")]
    impl crate::read::async_reader::AsyncFileReader for PanicOnReadReader {
        fn len(&self) -> u64 {
            self.len
        }

        fn get_bytes(
            &mut self,
            range: Range<u64>,
        ) -> crate::read::async_reader::BoxFuture<'_, Result<Bytes, ArrowError>> {
            panic!(
                "unexpected async get_bytes({range:?}) on {}-byte file",
                self.len
            );
        }
    }

    #[test]
    fn open_sync_rejects_short_files_without_issuing_read() {
        for len in [0_u64, 1, 7] {
            let reader = PanicOnReadReader { len };
            let err = ParquetFile::open(&reader, &ArrowReaderOptions::new()).unwrap_err();
            assert!(
                matches!(err, ArrowError::Open(OpenError::FileTooSmall { file_size }) if file_size == len),
                "expected FileTooSmall({len}), got {err:?}"
            );
        }
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn open_async_rejects_short_files_without_issuing_read() {
        for len in [0_u64, 1, 7] {
            let mut reader = PanicOnReadReader { len };
            let err = ParquetFile::open_async(&mut reader, &ArrowReaderOptions::new())
                .await
                .unwrap_err();
            assert!(
                matches!(err, ArrowError::Open(OpenError::FileTooSmall { file_size }) if file_size == len),
                "expected FileTooSmall({len}), got {err:?}"
            );
        }
    }
}
