//! Configuration options for [`ArrowPushEncoder`](crate::ArrowPushEncoder),
//! [`ArrowWriter`](crate::ArrowWriter), and `AsyncArrowWriter`.

use std::sync::Arc;

use parkay::Limits;
#[cfg(feature = "encryption")]
use parkay::crypto::FileEncryptionProperties;
use parkay::write::{
    BloomFilterOptions, ColumnWriterOptions, CompatibilityProfile, Compression, EncodingPolicy,
    PageVersion, SortingColumn, StatisticsLevel, WriterOptions,
};

use super::metrics::ArrowWriterMetrics;

/// Default maximum rows sliced per internal write step (`8,192`) to bound nested staging
/// buffers on oversized input batches.
pub const WRITE_BATCH_SIZE_DEFAULT: usize = 8_192;

/// Default root Parquet message name matching `arrow-rs` (`"arrow_schema"`).
pub const ROOT_SCHEMA_NAME_DEFAULT: &str = "arrow_schema";

/// Configuration controlling Arrow-to-Parquet schema conversion, batch slicing, row-group
/// sizing, encoding, compression, statistics, Bloom filters, and file metadata.
///
/// Defaults to [`CompatibilityProfile::Portable`] (mirroring `arrow-rs`
/// `WriterProperties::default()`), embeds `"ARROW:schema"` IPC metadata, slices batches at
/// `8,192` rows, and flushes row groups at `1,000,000` rows.
#[derive(Debug, Clone)]
pub struct ArrowWriterOptions {
    writer_options: WriterOptions,
    skip_arrow_metadata: bool,
    write_batch_size: usize,
    row_group_size_target_enabled: bool,
    root_schema_name: String,
    metrics: Option<Arc<ArrowWriterMetrics>>,
}

impl Default for ArrowWriterOptions {
    fn default() -> Self {
        Self::from_profile(CompatibilityProfile::Portable)
    }
}

impl ArrowWriterOptions {
    /// Creates default Arrow writer options using [`CompatibilityProfile::Portable`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates Arrow writer options initialized from `profile`.
    #[must_use]
    pub fn from_profile(profile: CompatibilityProfile) -> Self {
        Self {
            writer_options: WriterOptions::from_profile(profile),
            skip_arrow_metadata: false,
            write_batch_size: WRITE_BATCH_SIZE_DEFAULT,
            row_group_size_target_enabled: false,
            root_schema_name: ROOT_SCHEMA_NAME_DEFAULT.to_owned(),
            metrics: None,
        }
    }

    /// Replaces the underlying core [`WriterOptions`].
    #[must_use]
    pub fn with_writer_options(mut self, options: WriterOptions) -> Self {
        self.writer_options = options;
        self
    }

    /// Returns the underlying core [`WriterOptions`].
    #[must_use]
    pub const fn writer_options(&self) -> &WriterOptions {
        &self.writer_options
    }

    /// When `true`, omits the Base64-encoded `"ARROW:schema"` key-value metadata entry.
    #[must_use]
    pub const fn with_skip_arrow_metadata(mut self, skip: bool) -> Self {
        self.skip_arrow_metadata = skip;
        self
    }

    /// Whether `"ARROW:schema"` metadata embedding is skipped.
    #[must_use]
    pub const fn skip_arrow_metadata(&self) -> bool {
        self.skip_arrow_metadata
    }

    /// Sets the maximum number of rows processed per internal slice of an input
    /// `RecordBatch` (default `8,192`). Passing `0` fails writer construction.
    #[must_use]
    pub const fn with_write_batch_size(mut self, batch_size: usize) -> Self {
        self.write_batch_size = batch_size;
        self
    }

    /// Maximum rows processed per internal batch slice.
    #[must_use]
    pub const fn write_batch_size(&self) -> usize {
        self.write_batch_size
    }

    /// Sets the root Parquet schema message name (default `"arrow_schema"`).
    #[must_use]
    pub fn with_root_schema_name(mut self, name: impl Into<String>) -> Self {
        self.root_schema_name = name.into();
        self
    }

    /// Configured root Parquet schema message name.
    #[must_use]
    pub fn root_schema_name(&self) -> &str {
        &self.root_schema_name
    }

    /// Attaches an [`ArrowWriterMetrics`] collector.
    #[must_use]
    pub fn with_metrics(mut self, metrics: Arc<ArrowWriterMetrics>) -> Self {
        self.metrics = Some(metrics);
        self
    }

    /// Returns the attached [`ArrowWriterMetrics`] collector, if any.
    #[must_use]
    pub const fn metrics(&self) -> Option<&Arc<ArrowWriterMetrics>> {
        self.metrics.as_ref()
    }

    /// Overrides the data page format version (`V1` or `V2`).
    #[must_use]
    pub fn with_page_version(mut self, version: PageVersion) -> Self {
        self.writer_options = self.writer_options.with_page_version(version);
        self
    }

    /// Overrides the default page compression codec and level.
    #[must_use]
    pub fn with_compression(mut self, compression: Compression) -> Self {
        self.writer_options = self.writer_options.with_compression(compression);
        self
    }

    /// Overrides the default encoding policy.
    #[must_use]
    pub fn with_encoding(mut self, encoding: EncodingPolicy) -> Self {
        self.writer_options = self.writer_options.with_encoding(encoding);
        self
    }

    /// Enables or disables dictionary encoding globally.
    #[must_use]
    pub fn with_dictionary_enabled(mut self, enabled: bool) -> Self {
        self.writer_options = self.writer_options.with_dictionary_enabled(enabled);
        self
    }

    /// Sets the dictionary page byte cap.
    #[must_use]
    pub fn with_dictionary_page_size_limit(mut self, limit: u32) -> Self {
        self.writer_options = self.writer_options.with_dictionary_page_size_limit(limit);
        self
    }

    /// Sets the target uncompressed data page size in bytes.
    #[must_use]
    pub fn with_data_page_size_target(mut self, target: u32) -> Self {
        self.writer_options = self.writer_options.with_data_page_size_target(target);
        self
    }

    /// Sets the maximum rows per data page.
    #[must_use]
    pub fn with_data_page_row_count_limit(mut self, limit: u32) -> Self {
        self.writer_options = self.writer_options.with_data_page_row_count_limit(limit);
        self
    }

    /// Sets the target maximum rows per row group.
    #[must_use]
    pub fn with_row_group_row_count_limit(mut self, limit: u64) -> Self {
        self.writer_options = self.writer_options.with_row_group_row_count_limit(limit);
        self
    }

    /// Enables an optional uncompressed-byte target per row group; when `Some(bytes)`,
    /// a row group flushes as soon as either this byte budget or
    /// `row_group_row_count_limit` is reached.
    #[must_use]
    pub fn with_row_group_size_target(mut self, target: Option<u64>) -> Self {
        match target {
            Some(bytes) => {
                self.writer_options = self.writer_options.with_row_group_size_target(bytes);
                self.row_group_size_target_enabled = true;
            }
            None => {
                self.row_group_size_target_enabled = false;
            }
        }
        self
    }

    /// Optional active row-group byte target.
    #[must_use]
    pub const fn row_group_size_target(&self) -> Option<u64> {
        if self.row_group_size_target_enabled {
            Some(self.writer_options.row_group_size_target())
        } else {
            None
        }
    }

    /// Enables or disables CRC-32 page checksums.
    #[must_use]
    pub fn with_checksums(mut self, write_checksums: bool) -> Self {
        self.writer_options = self.writer_options.with_checksums(write_checksums);
        self
    }

    /// Sets the default statistics/page-index level.
    #[must_use]
    pub fn with_statistics_level(mut self, level: StatisticsLevel) -> Self {
        self.writer_options = self.writer_options.with_statistics_level(level);
        self
    }

    /// Sets the default row-group statistics min/max truncation length.
    #[must_use]
    pub fn with_statistics_truncate_length(mut self, len: Option<u32>) -> Self {
        self.writer_options = self.writer_options.with_statistics_truncate_length(len);
        self
    }

    /// Sets the default `ColumnIndex` min/max truncation length.
    #[must_use]
    pub fn with_column_index_truncate_length(mut self, len: Option<u32>) -> Self {
        self.writer_options = self.writer_options.with_column_index_truncate_length(len);
        self
    }

    /// Enables or disables Bloom filter generation globally.
    #[must_use]
    pub fn with_bloom_filter(mut self, bloom: Option<BloomFilterOptions>) -> Self {
        self.writer_options = self.writer_options.with_bloom_filter(bloom);
        self
    }

    /// Sets the `FileMetaData.created_by` string (`None` omits it).
    #[must_use]
    pub fn with_created_by(mut self, created_by: Option<impl Into<String>>) -> Self {
        self.writer_options = self.writer_options.with_created_by(created_by);
        self
    }

    /// Appends a file-level `KeyValue` metadata entry.
    #[must_use]
    pub fn with_key_value_metadata(
        mut self,
        key: impl Into<String>,
        value: Option<impl Into<String>>,
    ) -> Self {
        self.writer_options = self.writer_options.with_key_value_metadata(key, value);
        self
    }

    /// Sets `RowGroup.sorting_columns` metadata emitted on every row group.
    #[must_use]
    pub fn with_sorting_columns(mut self, sorting_columns: Vec<SortingColumn>) -> Self {
        self.writer_options = self.writer_options.with_sorting_columns(sorting_columns);
        self
    }

    /// Overrides the [`Limits`] enforced while writing pages and footers.
    #[must_use]
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.writer_options = self.writer_options.with_limits(limits);
        self
    }

    /// Registers per-column overrides for leaf `column_index`.
    #[must_use]
    pub fn with_column_options(mut self, column_index: u32, options: ColumnWriterOptions) -> Self {
        self.writer_options = self
            .writer_options
            .with_column_options(column_index, options);
        self
    }

    /// Registers per-column overrides for the leaf at structured `path`.
    #[must_use]
    pub fn with_column_path_options(mut self, path: &[&str], options: ColumnWriterOptions) -> Self {
        self.writer_options = self.writer_options.with_column_path_options(path, options);
        self
    }

    /// Configures Parquet Modular Encryption properties for writing an encrypted Parquet
    /// file (`PARE` encrypted footer or signed `PAR1` plaintext footer).
    #[cfg(feature = "encryption")]
    #[must_use]
    pub fn with_encryption_properties(mut self, properties: FileEncryptionProperties) -> Self {
        self.writer_options = self.writer_options.with_encryption_properties(properties);
        self
    }

    /// Returns the configured Parquet Modular Encryption properties, if any.
    #[cfg(feature = "encryption")]
    #[must_use]
    pub const fn encryption_properties(&self) -> Option<&FileEncryptionProperties> {
        self.writer_options.encryption_properties()
    }
}
