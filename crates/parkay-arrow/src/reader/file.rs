//! Shared opened Parquet file handle ([`ParquetFile`]) amortizing footer I/O, Thrift
//! metadata parsing, and Arrow schema planning across multiple readers or worker tasks.

use std::io;
use std::path::Path;
use std::sync::Arc;

use arrow_schema::SchemaRef;
use parkay::Limits;
use parkay::column::ReadOptions;
#[cfg(feature = "encryption")]
use parkay::crypto::FileDecryptionProperties;
#[cfg(feature = "encryption")]
use parkay::metadata::open_encrypted;
use parkay::metadata::{Metadata, Opened, Schema as ParquetSchema, open};

use super::{ChunkReader, FileChunkReader, SPECULATIVE_TAIL_BYTES};
use crate::ArrowError;
#[cfg(feature = "async")]
use crate::async_reader::AsyncFileReader;
use crate::schema::{ArrowSchemaOptions, ArrowSchemaPlan};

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
    plan: Arc<ArrowSchemaPlan>,
    limits: Limits,
    read_options: ReadOptions,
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
        limits: Limits,
        options: ArrowSchemaOptions,
    ) -> Result<Self, ArrowError> {
        Self::open_sync_inner(
            reader,
            limits,
            options,
            #[cfg(feature = "encryption")]
            None,
        )
    }

    /// Opens a Parquet file at `path` with explicit `limits` and `options`.
    ///
    /// # Errors
    ///
    /// Returns an error if opening the file, reading the footer, or resolving the schema
    /// fails.
    pub fn open_path(
        path: impl AsRef<Path>,
        limits: Limits,
        options: ArrowSchemaOptions,
    ) -> Result<Self, ArrowError> {
        let reader = FileChunkReader::open(path)?;
        Self::open(&reader, limits, options)
    }

    /// Opens an encrypted Parquet file from a synchronous [`ChunkReader`] using
    /// `decryption` properties, decoding its footer and compiling the Arrow schema plan.
    ///
    /// # Errors
    ///
    /// Returns an error if reading or decrypting the footer fails or the schema is invalid.
    #[cfg(feature = "encryption")]
    pub fn open_encrypted(
        reader: &impl ChunkReader,
        limits: Limits,
        options: ArrowSchemaOptions,
        decryption: &FileDecryptionProperties,
    ) -> Result<Self, ArrowError> {
        Self::open_sync_inner(reader, limits, options, Some(decryption))
    }

    /// Opens an encrypted Parquet file at `path` with explicit `limits`, `options`, and
    /// `decryption` properties.
    ///
    /// # Errors
    ///
    /// Returns an error if opening the file, reading or decrypting the footer, or
    /// resolving the schema fails.
    #[cfg(feature = "encryption")]
    pub fn open_path_encrypted(
        path: impl AsRef<Path>,
        limits: Limits,
        options: ArrowSchemaOptions,
        decryption: &FileDecryptionProperties,
    ) -> Result<Self, ArrowError> {
        let reader = FileChunkReader::open(path)?;
        Self::open_encrypted(&reader, limits, options, decryption)
    }

    /// Opens an encrypted Parquet file from an asynchronous [`AsyncFileReader`] using
    /// `decryption` properties, decoding its footer and compiling the Arrow schema plan.
    ///
    /// # Errors
    ///
    /// Returns an error if reading or decrypting the footer fails or the schema is invalid.
    #[cfg(all(feature = "async", feature = "encryption"))]
    pub async fn open_async_encrypted(
        reader: &mut impl AsyncFileReader,
        limits: Limits,
        options: ArrowSchemaOptions,
        decryption: &FileDecryptionProperties,
    ) -> Result<Self, ArrowError> {
        Self::open_async_inner(reader, limits, options, Some(decryption)).await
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
        limits: Limits,
        options: ArrowSchemaOptions,
    ) -> Result<Self, ArrowError> {
        Self::open_async_inner(
            reader,
            limits,
            options,
            #[cfg(feature = "encryption")]
            None,
        )
        .await
    }

    fn open_sync_inner(
        reader: &impl ChunkReader,
        limits: Limits,
        options: ArrowSchemaOptions,
        #[cfg(feature = "encryption")] decryption: Option<&FileDecryptionProperties>,
    ) -> Result<Self, ArrowError> {
        let file_size = reader.len();
        if file_size < TRAILER_SIZE {
            return Err(ArrowError::Open(parkay::errors::OpenError::FileTooSmall {
                file_size,
            }));
        }
        let tail_start = file_size - file_size.min(SPECULATIVE_TAIL_BYTES);
        let tail = reader.get_bytes(tail_start..file_size)?;
        match step_open_tail(
            &tail,
            file_size,
            &limits,
            options,
            #[cfg(feature = "encryption")]
            decryption,
        )? {
            TailStep::Opened(file) => Ok(file),
            TailStep::RetryFrom(start) => {
                let full_tail = reader.get_bytes(start..file_size)?;
                match step_open_tail(
                    &full_tail,
                    file_size,
                    &limits,
                    options,
                    #[cfg(feature = "encryption")]
                    decryption,
                )? {
                    TailStep::Opened(file) => Ok(file),
                    TailStep::RetryFrom(_) => Err(incomplete_footer_error()),
                }
            }
        }
    }

    #[cfg(feature = "async")]
    async fn open_async_inner(
        reader: &mut impl AsyncFileReader,
        limits: Limits,
        options: ArrowSchemaOptions,
        #[cfg(feature = "encryption")] decryption: Option<&FileDecryptionProperties>,
    ) -> Result<Self, ArrowError> {
        let file_size = reader.len();
        if file_size < TRAILER_SIZE {
            return Err(ArrowError::Open(parkay::errors::OpenError::FileTooSmall {
                file_size,
            }));
        }
        let tail_start = file_size - file_size.min(SPECULATIVE_TAIL_BYTES);
        let tail = reader.get_bytes(tail_start..file_size).await?;
        match step_open_tail(
            &tail,
            file_size,
            &limits,
            options,
            #[cfg(feature = "encryption")]
            decryption,
        )? {
            TailStep::Opened(file) => Ok(file),
            TailStep::RetryFrom(start) => {
                let full_tail = reader.get_bytes(start..file_size).await?;
                match step_open_tail(
                    &full_tail,
                    file_size,
                    &limits,
                    options,
                    #[cfg(feature = "encryption")]
                    decryption,
                )? {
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
        limits: Limits,
        options: ArrowSchemaOptions,
    ) -> Result<Self, ArrowError> {
        let plan = ArrowSchemaPlan::try_new(&metadata, &parquet_schema, options)?;
        Ok(Self {
            metadata,
            parquet_schema,
            plan: Arc::new(plan),
            limits,
            read_options: ReadOptions::new()
                .with_verify_checksums(options.verify_checksums())
                .with_encoded_pushdown(options.encoded_pushdown()),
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
    #[must_use]
    pub fn arrow_schema(&self) -> &SchemaRef {
        self.plan.arrow_schema()
    }

    /// The compiled [`ArrowSchemaPlan`] for all columns in the file.
    #[must_use]
    pub fn plan(&self) -> &ArrowSchemaPlan {
        &self.plan
    }

    /// Returns the Parquet leaf column index for a top-level scalar Arrow field named
    /// `arrow_field_name`, resolved through [`Self::plan`].
    #[must_use]
    pub fn flat_leaf_column(&self, arrow_field_name: &str) -> Option<u32> {
        self.plan.flat_leaf_column(arrow_field_name)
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
        Arc<ArrowSchemaPlan>,
        Limits,
        ReadOptions,
    ) {
        (
            self.metadata,
            self.parquet_schema,
            self.plan,
            self.limits,
            self.read_options,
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
    limits: &Limits,
    options: ArrowSchemaOptions,
    #[cfg(feature = "encryption")] decryption: Option<&FileDecryptionProperties>,
) -> Result<TailStep, ArrowError> {
    #[cfg(feature = "encryption")]
    let opened = if let Some(decryption) = decryption {
        open_encrypted(tail, file_size, limits, None, decryption)?
    } else {
        open(tail, file_size, limits, None)?
    };
    #[cfg(not(feature = "encryption"))]
    let opened = open(tail, file_size, limits, None)?;

    match opened {
        Opened::File {
            metadata,
            schema: Some(schema),
        } => ParquetFile::from_parts(Arc::new(metadata), Arc::new(schema), *limits, options)
            .map(TailStep::Opened),
        Opened::File { schema: None, .. } => Err(incomplete_footer_error()),
        Opened::MissingBytes { start, .. } => Ok(TailStep::RetryFrom(start)),
    }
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
    use parkay::Limits;
    use parkay::errors::OpenError;

    use super::ParquetFile;
    use crate::reader::ChunkReader;
    use crate::{ArrowError, ArrowSchemaOptions};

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
    impl crate::async_reader::AsyncFileReader for PanicOnReadReader {
        fn len(&self) -> u64 {
            self.len
        }

        fn get_bytes(
            &mut self,
            range: Range<u64>,
        ) -> crate::async_reader::BoxFuture<'_, Result<Bytes, ArrowError>> {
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
            let err =
                ParquetFile::open(&reader, Limits::new(), ArrowSchemaOptions::new()).unwrap_err();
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
            let err =
                ParquetFile::open_async(&mut reader, Limits::new(), ArrowSchemaOptions::new())
                    .await
                    .unwrap_err();
            assert!(
                matches!(err, ArrowError::Open(OpenError::FileTooSmall { file_size }) if file_size == len),
                "expected FileTooSmall({len}), got {err:?}"
            );
        }
    }
}
