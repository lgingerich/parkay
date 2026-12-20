//! Configuration options for [`ParkayFormat`](crate::ParkayFormat),
//! [`ParkaySource`](crate::ParkaySource), and [`ParkayTable`](crate::ParkayTable).

use parkay::Limits;
#[cfg(feature = "encryption")]
use parkay_arrow::FileDecryptionProperties;
use parkay_arrow::{ArrowReaderOptions, ArrowSchemaOptions, CoalesceConfig, DictionaryPolicy};

/// Configuration controlling schema resolution, filter pushdown, I/O coalescing,
/// and safety bounds for `DataFusion` Parquet scans backed by Parkay.
#[derive(Debug, Clone)]
pub struct ParkayOptions {
    reader_options: ArrowReaderOptions,
    pushdown_filters: bool,
    prefetch_row_groups: bool,
    coalesce_config: CoalesceConfig,
    batch_size: Option<usize>,
}

impl ParkayOptions {
    /// Creates default options:
    /// - `reader_options`: [`ArrowReaderOptions::new()`] (`DictionaryPolicy::FollowSchema`,
    ///   `force_view_types = false`, `verify_checksums = true`, `encoded_pushdown = true`,
    ///   `Limits::new()`)
    /// - `pushdown_filters`: `true`
    /// - `prefetch_row_groups`: `true`
    /// - `coalesce_config`: [`CoalesceConfig::new()`]
    /// - `batch_size`: `None` (uses `DataFusion`'s configured batch size)
    #[must_use]
    pub const fn new() -> Self {
        Self {
            reader_options: ArrowReaderOptions::new(),
            pushdown_filters: true,
            prefetch_row_groups: true,
            coalesce_config: CoalesceConfig::new(),
            batch_size: None,
        }
    }

    /// Replaces the underlying [`ArrowReaderOptions`].
    #[must_use]
    pub fn with_reader_options(mut self, reader_options: ArrowReaderOptions) -> Self {
        self.reader_options = reader_options;
        self
    }

    /// Returns the underlying [`ArrowReaderOptions`].
    #[must_use]
    pub const fn reader_options(&self) -> &ArrowReaderOptions {
        &self.reader_options
    }

    /// Replaces the [`ArrowSchemaOptions`] controlling Parquet-to-Arrow schema resolution.
    #[must_use]
    pub fn with_schema_options(mut self, schema_options: ArrowSchemaOptions) -> Self {
        self.reader_options = self.reader_options.with_schema_options(schema_options);
        self
    }

    /// Returns the configured [`ArrowSchemaOptions`].
    #[must_use]
    pub const fn schema_options(&self) -> &ArrowSchemaOptions {
        self.reader_options.schema_options()
    }

    /// When `true`, preserves dictionary encoding as Arrow `DataType::Dictionary` for any
    /// column chunk whose footer proves all data pages are dictionary-encoded.
    ///
    /// Shorthand for updating [`ArrowSchemaOptions::with_dictionary_policy`] on
    /// [`Self::schema_options`].
    #[must_use]
    pub fn with_preserve_dictionary(mut self, preserve: bool) -> Self {
        let policy = if preserve {
            DictionaryPolicy::Preserve
        } else {
            DictionaryPolicy::FollowSchema
        };
        let schema_options = self
            .reader_options
            .schema_options()
            .clone()
            .with_dictionary_policy(policy);
        self.reader_options = self.reader_options.with_schema_options(schema_options);
        self
    }

    /// Whether dictionary-encoded column chunks are preserved as `DataType::Dictionary`.
    #[must_use]
    pub const fn preserve_dictionary(&self) -> bool {
        matches!(
            self.reader_options.schema_options().dictionary_policy(),
            DictionaryPolicy::Preserve
        )
    }

    /// When `true`, maps string and binary columns to `Utf8View` / `BinaryView` even when
    /// embedded `"ARROW:schema"` metadata is present.
    ///
    /// Shorthand for updating [`ArrowSchemaOptions::with_force_view_types`] on
    /// [`Self::schema_options`].
    #[must_use]
    pub fn with_force_view_types(mut self, force: bool) -> Self {
        let schema_options = self
            .reader_options
            .schema_options()
            .clone()
            .with_force_view_types(force);
        self.reader_options = self.reader_options.with_schema_options(schema_options);
        self
    }

    /// Whether string and binary columns are forced to `Utf8View` / `BinaryView`.
    #[must_use]
    pub const fn force_view_types(&self) -> bool {
        self.reader_options.schema_options().force_view_types()
    }

    /// Sets whether Parquet page CRC-32 checksums are verified when present.
    #[must_use]
    pub fn with_verify_checksums(mut self, verify: bool) -> Self {
        self.reader_options = self.reader_options.with_verify_checksums(verify);
        self
    }

    /// Whether Parquet page CRC-32 checksums are verified when present.
    #[must_use]
    pub const fn verify_checksums(&self) -> bool {
        self.reader_options.verify_checksums()
    }

    /// Sets whether encoded pushdown is enabled during Parquet filtering and selective reads.
    #[must_use]
    pub fn with_encoded_pushdown(mut self, encoded_pushdown: bool) -> Self {
        self.reader_options = self.reader_options.with_encoded_pushdown(encoded_pushdown);
        self
    }

    /// Whether encoded pushdown is enabled during Parquet filtering and selective reads.
    #[must_use]
    pub const fn encoded_pushdown(&self) -> bool {
        self.reader_options.encoded_pushdown()
    }

    /// Sets whether `DataFusion` filters are pushed down into Parkay's pruning and
    /// late-materialization pipeline.
    #[must_use]
    pub const fn with_pushdown_filters(mut self, pushdown: bool) -> Self {
        self.pushdown_filters = pushdown;
        self
    }

    /// Whether `DataFusion` filters are pushed down into Parkay.
    #[must_use]
    pub const fn pushdown_filters(&self) -> bool {
        self.pushdown_filters
    }

    /// Enables or disables pipelined prefetching of the next row group while decoding.
    ///
    /// Note: when dynamic filters (such as `TopK` or hash-join dynamic filters) are active
    /// on a scan, row-group prefetching is automatically disabled so per-row-group filter
    /// tightening takes effect immediately.
    #[must_use]
    pub const fn with_prefetch_row_groups(mut self, prefetch: bool) -> Self {
        self.prefetch_row_groups = prefetch;
        self
    }

    /// Whether pipelined row-group prefetching is enabled when no dynamic filters are active.
    #[must_use]
    pub const fn prefetch_row_groups(&self) -> bool {
        self.prefetch_row_groups
    }

    /// Sets the byte-range coalescing configuration for object-store reads.
    #[must_use]
    pub const fn with_coalesce_config(mut self, coalesce_config: CoalesceConfig) -> Self {
        self.coalesce_config = coalesce_config;
        self
    }

    /// The byte-range coalescing configuration for object-store reads.
    #[must_use]
    pub const fn coalesce_config(&self) -> CoalesceConfig {
        self.coalesce_config
    }

    /// Sets Parquet footer, page, and index size [`Limits`].
    #[must_use]
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.reader_options = self.reader_options.with_limits(limits);
        self
    }

    /// The Parquet footer, page, and index size [`Limits`].
    #[must_use]
    pub const fn limits(&self) -> Limits {
        self.reader_options.limits()
    }

    /// Overrides the maximum number of rows per emitted Arrow `RecordBatch`.
    ///
    /// Accepts either a positive row count (`4096`) or `Option<usize>` (`None` to inherit
    /// `DataFusion`'s configured batch size). Passing `Some(0)` or `0` causes file opening
    /// to fail with an invalid batch-size error.
    #[must_use]
    pub fn with_batch_size(mut self, batch_size: impl Into<Option<usize>>) -> Self {
        self.batch_size = batch_size.into();
        self
    }

    /// The optional batch-size override, or `None` to inherit `DataFusion`'s batch size.
    #[must_use]
    pub const fn batch_size(&self) -> Option<usize> {
        self.batch_size
    }

    /// Configures Parquet Modular Encryption decryption properties for reading encrypted
    /// Parquet files.
    #[cfg(feature = "encryption")]
    #[must_use]
    pub fn with_decryption_properties(mut self, properties: FileDecryptionProperties) -> Self {
        self.reader_options = self.reader_options.with_decryption_properties(properties);
        self
    }

    /// Returns the configured Parquet Modular Encryption decryption properties, if any.
    #[cfg(feature = "encryption")]
    #[must_use]
    pub fn decryption_properties(&self) -> Option<&FileDecryptionProperties> {
        self.reader_options.decryption_properties()
    }
}

impl Default for ParkayOptions {
    fn default() -> Self {
        Self::new()
    }
}
