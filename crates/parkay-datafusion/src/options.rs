//! Configuration options for [`ParkayFormat`](crate::ParkayFormat),
//! [`ParkaySource`](crate::ParkaySource), and [`ParkayTable`](crate::ParkayTable).

use parkay::Limits;
use parkay_arrow::{ArrowSchemaOptions, CoalesceConfig, DictionaryPolicy};

/// Configuration controlling schema resolution, filter pushdown, I/O coalescing,
/// and safety bounds for `DataFusion` Parquet scans backed by Parkay.
#[expect(
    clippy::struct_excessive_bools,
    reason = "public options bag with independent boolean flags"
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParkayOptions {
    preserve_dictionary: bool,
    force_view_types: bool,
    verify_checksums: bool,
    pushdown_filters: bool,
    prefetch_row_groups: bool,
    coalesce_config: CoalesceConfig,
    limits: Limits,
    batch_size: Option<usize>,
}

impl ParkayOptions {
    /// Creates default options:
    /// - `preserve_dictionary`: `false` (`DictionaryPolicy::FollowSchema`)
    /// - `force_view_types`: `false`
    /// - `verify_checksums`: `true`
    /// - `pushdown_filters`: `true`
    /// - `prefetch_row_groups`: `true`
    /// - `coalesce_config`: [`CoalesceConfig::default()`]
    /// - `limits`: [`Limits::new()`]
    /// - `batch_size`: `None` (uses `DataFusion`'s configured batch size)
    #[must_use]
    pub const fn new() -> Self {
        Self {
            preserve_dictionary: false,
            force_view_types: false,
            verify_checksums: true,
            pushdown_filters: true,
            prefetch_row_groups: true,
            coalesce_config: CoalesceConfig::new(),
            limits: Limits::new(),
            batch_size: None,
        }
    }

    /// When `true`, preserves dictionary encoding as Arrow `DataType::Dictionary` for any
    /// column chunk whose footer proves all data pages are dictionary-encoded.
    #[must_use]
    pub const fn with_preserve_dictionary(mut self, preserve: bool) -> Self {
        self.preserve_dictionary = preserve;
        self
    }

    /// Whether dictionary-encoded column chunks are preserved as `DataType::Dictionary`.
    #[must_use]
    pub const fn preserve_dictionary(&self) -> bool {
        self.preserve_dictionary
    }

    /// When `true`, maps string and binary columns to `Utf8View` / `BinaryView` even when
    /// embedded `"ARROW:schema"` metadata is present.
    #[must_use]
    pub const fn with_force_view_types(mut self, force: bool) -> Self {
        self.force_view_types = force;
        self
    }

    /// Whether string and binary columns are forced to `Utf8View` / `BinaryView`.
    #[must_use]
    pub const fn force_view_types(&self) -> bool {
        self.force_view_types
    }

    /// Sets whether Parquet page CRC-32 checksums are verified when present.
    #[must_use]
    pub const fn with_verify_checksums(mut self, verify: bool) -> Self {
        self.verify_checksums = verify;
        self
    }

    /// Whether Parquet page CRC-32 checksums are verified when present.
    #[must_use]
    pub const fn verify_checksums(&self) -> bool {
        self.verify_checksums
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
    pub const fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    /// The Parquet footer, page, and index size [`Limits`].
    #[must_use]
    pub const fn limits(&self) -> Limits {
        self.limits
    }

    /// Overrides the maximum number of rows per emitted Arrow `RecordBatch`.
    ///
    /// When `None`, the batch size configured by `DataFusion`'s execution context is used.
    #[must_use]
    pub const fn with_batch_size(mut self, batch_size: Option<usize>) -> Self {
        self.batch_size = batch_size;
        self
    }

    /// The optional batch-size override, or `None` to inherit `DataFusion`'s batch size.
    #[must_use]
    pub const fn batch_size(&self) -> Option<usize> {
        self.batch_size
    }

    /// Builds the [`ArrowSchemaOptions`] derived from these options.
    #[must_use]
    pub const fn schema_options(&self) -> ArrowSchemaOptions {
        let dictionary_policy = if self.preserve_dictionary {
            DictionaryPolicy::Preserve
        } else {
            DictionaryPolicy::FollowSchema
        };
        ArrowSchemaOptions::new()
            .with_force_view_types(self.force_view_types)
            .with_verify_checksums(self.verify_checksums)
            .with_dictionary_policy(dictionary_policy)
    }
}

impl Default for ParkayOptions {
    fn default() -> Self {
        Self::new()
    }
}
