//! Shared opened Parquet file handle ([`ParquetFile`]) amortizing footer I/O, Thrift
//! metadata parsing, and Arrow schema planning across multiple readers or worker tasks.

use std::io;
use std::path::Path;
use std::sync::Arc;

use arrow_schema::SchemaRef;
use parkay::Limits;
use parkay::column::ReadOptions;
use parkay::metadata::{Metadata, Opened, Schema as ParquetSchema, open};

use super::{ChunkReader, FileChunkReader, SPECULATIVE_TAIL_BYTES};
use crate::ArrowError;
#[cfg(feature = "async")]
use crate::async_reader::AsyncFileReader;
use crate::schema::{ArrowSchemaOptions, ArrowSchemaPlan};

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
        let file_size = reader.len();
        let mut tail_start = file_size - file_size.min(SPECULATIVE_TAIL_BYTES);
        for attempt in 0..2 {
            let tail = reader.get_bytes(tail_start..file_size)?;
            match open(&tail, file_size, &limits, None)? {
                Opened::File {
                    metadata,
                    schema: Some(schema),
                } => {
                    return Self::from_parts(Arc::new(metadata), Arc::new(schema), limits, options);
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
        unreachable!("loop either returns Ok/Err on attempt 0 or 1")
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
        let file_size = reader.len();
        let mut tail_start = file_size - file_size.min(SPECULATIVE_TAIL_BYTES);
        for attempt in 0..2 {
            let tail = reader.get_bytes(tail_start..file_size).await?;
            match open(&tail, file_size, &limits, None)? {
                Opened::File {
                    metadata,
                    schema: Some(schema),
                } => {
                    return Self::from_parts(Arc::new(metadata), Arc::new(schema), limits, options);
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
        unreachable!("loop either returns Ok/Err on attempt 0 or 1")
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
