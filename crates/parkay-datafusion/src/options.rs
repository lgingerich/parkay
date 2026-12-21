//! Configuration options for [`ParkayFormat`](crate::ParkayFormat),
//! [`ParkayFormatFactory`](crate::ParkayFormatFactory),
//! [`ParkaySource`](crate::ParkaySource), and [`ParkayTable`](crate::ParkayTable).

use std::sync::Arc;

use arrow_schema::TimeUnit;
use datafusion_common::config::TableParquetOptions;
use datafusion_common::parquet_config::{
    DFParquetCompression, DFParquetEncoding, DFParquetStatistics, DFParquetWriterVersion,
};
use parkay::Limits;
use parkay::types::Encoding;
use parkay::write::{
    BloomFilterOptions, BrotliLevel, ColumnWriterOptions, CompatibilityProfile, Compression,
    EncodingPolicy, GzipLevel, PageVersion, StatisticsLevel, ZstdLevel,
};
use parkay_arrow::{
    ArrowReaderOptions, ArrowSchemaOptions, ArrowWriterOptions, CoalesceConfig, DictionaryPolicy,
};
#[cfg(feature = "encryption")]
use parkay_arrow::{FileDecryptionProperties, FileEncryptionProperties};

/// Configuration controlling schema resolution, filter pushdown, pruning, I/O coalescing,
/// write encoding/compression, and safety bounds for `DataFusion` Parquet scans and sinks
/// backed by Parkay.
#[derive(Debug, Clone)]
pub struct ParkayOptions {
    reader_options: ArrowReaderOptions,
    writer_options: ArrowWriterOptions,
    write_option_error: Option<String>,
    skip_metadata: bool,
    pruning: bool,
    prefetch_row_groups: bool,
    coalesce_config: CoalesceConfig,
    batch_size: Option<usize>,
}

impl ParkayOptions {
    /// Creates default options aligned with `DataFusion` 56 best practices:
    /// - `reader_options`: [`ArrowReaderOptions::new()`] with `force_view_types = true`,
    ///   `DictionaryPolicy::FollowSchema`, `binary_as_string = false`,
    ///   `metadata_size_hint = 512 KiB`, `verify_checksums = true`,
    ///   `encoded_pushdown = true`, `Limits::new()`
    /// - `writer_options`: [`ArrowWriterOptions::new()`] honoring `DataFusion` 56's default
    ///   `Zstd(3)` compression (when the `zstd` feature is enabled), `DataPageV1`,
    ///   `write_batch_size = 1024`, `row_group_row_count_limit = 1_048_576`, and `Page`
    ///   statistics
    /// - `skip_metadata`: `true` (strips non-extension Arrow metadata during schema
    ///   inference to avoid multi-file merge conflicts)
    /// - `pushdown_filters`: `true`
    /// - `pruning`: `true`
    /// - `enable_page_index`: `true`
    /// - `bloom_filter_on_read`: `true`
    /// - `reorder_filters`: `true`
    /// - `prefetch_row_groups`: `true`
    /// - `coalesce_config`: [`CoalesceConfig::object_store()`]
    /// - `batch_size`: `None` (uses `DataFusion`'s configured batch size)
    #[must_use]
    pub fn new() -> Self {
        let schema_options = ArrowSchemaOptions::new().with_force_view_types(true);
        let reader_options = ArrowReaderOptions::new().with_schema_options(schema_options);
        let writer_options = ArrowWriterOptions::from_profile(CompatibilityProfile::Portable)
            .with_write_batch_size(1024)
            .with_row_group_row_count_limit(1024 * 1024)
            .with_created_by(Some(format!(
                "parkay-datafusion version {}",
                env!("CARGO_PKG_VERSION")
            )));
        #[cfg(feature = "zstd")]
        let writer_options = writer_options.with_compression(Compression::Zstd(ZstdLevel::DEFAULT));
        Self {
            reader_options,
            writer_options,
            write_option_error: None,
            skip_metadata: true,
            pruning: true,
            prefetch_row_groups: true,
            coalesce_config: CoalesceConfig::object_store(),
            batch_size: None,
        }
    }

    /// Builds [`ParkayOptions`] from `DataFusion`'s [`TableParquetOptions`].
    #[must_use]
    pub fn from_table_parquet_options(options: &TableParquetOptions) -> Self {
        Self::new().with_table_parquet_options(options)
    }

    /// Applies every supported read and write setting from `DataFusion`'s
    /// [`TableParquetOptions`] onto `self`.
    #[must_use]
    pub fn with_table_parquet_options(mut self, options: &TableParquetOptions) -> Self {
        let global = &options.global;
        let mut schema_options = self
            .reader_options
            .schema_options()
            .clone()
            .with_force_view_types(global.schema_force_view_types)
            .with_binary_as_string(global.binary_as_string)
            .with_dictionary_policy(if global.enable_rle_to_dictionary {
                DictionaryPolicy::Preserve
            } else {
                DictionaryPolicy::FollowSchema
            });
        if let Some(unit) = global.coerce_int96 {
            schema_options = schema_options.with_int96_time_unit(TimeUnit::from(unit));
            let tz = global
                .coerce_int96_tz
                .as_ref()
                .map(|tz| Arc::<str>::from(tz.as_str()));
            schema_options = schema_options.with_int96_timezone(tz);
        }
        let mut reader_options = self
            .reader_options
            .with_schema_options(schema_options)
            .with_row_level_filtering(global.pushdown_filters)
            .with_page_index_pruning(global.enable_page_index)
            .with_bloom_filter_on_read(global.bloom_filter_on_read)
            .with_reorder_filters(global.reorder_filters);
        if let Some(hint) = global.metadata_size_hint {
            reader_options = reader_options.with_metadata_size_hint(Some(hint as u64));
        }
        self.reader_options = reader_options;
        self.skip_metadata = global.skip_metadata;
        self.pruning = global.pruning;

        match apply_table_write_options(self.writer_options.clone(), options) {
            Ok(writer_options) => {
                self.writer_options = writer_options;
                self.write_option_error = None;
            }
            Err(err) => {
                self.write_option_error = Some(err);
            }
        }
        self
    }

    /// Replaces the underlying [`ArrowWriterOptions`].
    #[must_use]
    pub fn with_writer_options(mut self, writer_options: ArrowWriterOptions) -> Self {
        self.writer_options = writer_options;
        self.write_option_error = None;
        self
    }

    /// Returns the underlying [`ArrowWriterOptions`].
    #[must_use]
    pub const fn writer_options(&self) -> &ArrowWriterOptions {
        &self.writer_options
    }

    /// Returns any deferred configuration parse error from [`TableParquetOptions`].
    pub(crate) fn write_option_error(&self) -> Option<&str> {
        self.write_option_error.as_deref()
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

    /// When `true`, strips non-extension schema and field metadata during multi-file
    /// schema inference while preserving Arrow extension type metadata
    /// (`ARROW:extension:name` and `ARROW:extension:metadata`).
    #[must_use]
    pub const fn with_skip_metadata(mut self, skip_metadata: bool) -> Self {
        self.skip_metadata = skip_metadata;
        self
    }

    /// Whether non-extension Arrow metadata is stripped during schema inference.
    #[must_use]
    pub const fn skip_metadata(&self) -> bool {
        self.skip_metadata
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

    /// When `true`, maps unannotated Parquet `BYTE_ARRAY` columns to UTF-8 strings instead
    /// of binary.
    #[must_use]
    pub fn with_binary_as_string(mut self, binary_as_string: bool) -> Self {
        let schema_options = self
            .reader_options
            .schema_options()
            .clone()
            .with_binary_as_string(binary_as_string);
        self.reader_options = self.reader_options.with_schema_options(schema_options);
        self
    }

    /// Whether unannotated `BYTE_ARRAY` columns map to UTF-8 strings.
    #[must_use]
    pub const fn binary_as_string(&self) -> bool {
        self.reader_options.schema_options().binary_as_string()
    }

    /// Sets the target Arrow [`TimeUnit`] for legacy Parquet `INT96` timestamps.
    #[must_use]
    pub fn with_coerce_int96(mut self, time_unit: TimeUnit) -> Self {
        let schema_options = self
            .reader_options
            .schema_options()
            .clone()
            .with_int96_time_unit(time_unit);
        self.reader_options = self.reader_options.with_schema_options(schema_options);
        self
    }

    /// The configured Arrow [`TimeUnit`] for legacy `INT96` timestamps.
    #[must_use]
    pub const fn coerce_int96(&self) -> TimeUnit {
        self.reader_options.schema_options().int96_time_unit()
    }

    /// Sets the optional timezone applied to legacy Parquet `INT96` timestamps.
    #[must_use]
    pub fn with_coerce_int96_tz(mut self, timezone: Option<Arc<str>>) -> Self {
        let schema_options = self
            .reader_options
            .schema_options()
            .clone()
            .with_int96_timezone(timezone);
        self.reader_options = self.reader_options.with_schema_options(schema_options);
        self
    }

    /// The optional timezone applied to legacy `INT96` timestamps.
    #[must_use]
    pub fn coerce_int96_tz(&self) -> Option<&str> {
        self.reader_options.schema_options().int96_timezone()
    }

    /// Sets the speculative footer tail read size hint in bytes.
    #[must_use]
    pub fn with_metadata_size_hint(mut self, size_hint: usize) -> Self {
        self.reader_options = self
            .reader_options
            .with_metadata_size_hint(Some(size_hint as u64));
        self
    }

    /// The configured speculative footer tail read size hint in bytes, if overridden.
    #[must_use]
    pub fn metadata_size_hint(&self) -> Option<usize> {
        self.reader_options
            .metadata_size_hint()
            .and_then(|v| usize::try_from(v).ok())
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
    /// late-materialization pipeline (eliminating `FilterExec` for exact filters).
    #[must_use]
    pub fn with_pushdown_filters(mut self, pushdown: bool) -> Self {
        self.reader_options = self.reader_options.with_row_level_filtering(pushdown);
        self
    }

    /// Whether `DataFusion` filters are pushed down into Parkay.
    #[must_use]
    pub const fn pushdown_filters(&self) -> bool {
        self.reader_options.row_level_filtering()
    }

    /// Sets whether Parquet statistics pruning (file and row-group level) is enabled.
    #[must_use]
    pub const fn with_pruning(mut self, pruning: bool) -> Self {
        self.pruning = pruning;
        self
    }

    /// Whether Parquet statistics pruning is enabled.
    #[must_use]
    pub const fn pruning(&self) -> bool {
        self.pruning
    }

    /// Sets whether Parquet page-index (`ColumnIndex` / `OffsetIndex`) pruning is enabled.
    #[must_use]
    pub fn with_enable_page_index(mut self, enable: bool) -> Self {
        self.reader_options = self.reader_options.with_page_index_pruning(enable);
        self
    }

    /// Whether Parquet page-index pruning is enabled.
    #[must_use]
    pub const fn enable_page_index(&self) -> bool {
        self.reader_options.page_index_pruning()
    }

    /// Sets whether Parquet Bloom-filter row-group pruning is enabled.
    #[must_use]
    pub fn with_bloom_filter_on_read(mut self, enable: bool) -> Self {
        self.reader_options = self.reader_options.with_bloom_filter_on_read(enable);
        self
    }

    /// Whether Parquet Bloom-filter row-group pruning is enabled.
    #[must_use]
    pub const fn bloom_filter_on_read(&self) -> bool {
        self.reader_options.bloom_filter_on_read()
    }

    /// Sets whether pushed-down predicates are heuristically reordered by cost.
    #[must_use]
    pub fn with_reorder_filters(mut self, reorder: bool) -> Self {
        self.reader_options = self.reader_options.with_reorder_filters(reorder);
        self
    }

    /// Whether pushed-down predicates are heuristically reordered by cost.
    #[must_use]
    pub const fn reorder_filters(&self) -> bool {
        self.reader_options.reorder_filters()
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
        self.writer_options = self.writer_options.with_limits(limits);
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

    /// Configures Parquet Modular Encryption properties for writing encrypted Parquet files.
    #[cfg(feature = "encryption")]
    #[must_use]
    pub fn with_encryption_properties(mut self, properties: FileEncryptionProperties) -> Self {
        self.writer_options = self.writer_options.with_encryption_properties(properties);
        self
    }

    /// Returns the configured Parquet Modular Encryption write properties, if any.
    #[cfg(feature = "encryption")]
    #[must_use]
    pub const fn encryption_properties(&self) -> Option<&FileEncryptionProperties> {
        self.writer_options.encryption_properties()
    }
}

impl Default for ParkayOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl From<&TableParquetOptions> for ParkayOptions {
    fn from(options: &TableParquetOptions) -> Self {
        Self::from_table_parquet_options(options)
    }
}

fn map_df_compression(codec: DFParquetCompression) -> Result<Compression, String> {
    match codec {
        DFParquetCompression::Uncompressed => Ok(Compression::Uncompressed),
        DFParquetCompression::Snappy => Ok(Compression::Snappy),
        DFParquetCompression::Gzip(level) => {
            let lvl = GzipLevel::new(level).map_err(|err| err.to_string())?;
            Ok(Compression::Gzip(lvl))
        }
        DFParquetCompression::Brotli(level) => {
            let lvl = BrotliLevel::new(level).map_err(|err| err.to_string())?;
            Ok(Compression::Brotli(lvl))
        }
        DFParquetCompression::Lz4 => Ok(Compression::Lz4),
        DFParquetCompression::Lz4Raw => Ok(Compression::Lz4Raw),
        DFParquetCompression::Zstd(level) => {
            let level_i32 =
                i32::try_from(level).map_err(|_err| format!("invalid Zstd level {level}"))?;
            let lvl = ZstdLevel::new(level_i32).map_err(|err| err.to_string())?;
            Ok(Compression::Zstd(lvl))
        }
    }
}

const fn map_df_statistics(stats: DFParquetStatistics) -> StatisticsLevel {
    match stats {
        DFParquetStatistics::None => StatisticsLevel::None,
        DFParquetStatistics::Chunk => StatisticsLevel::Chunk,
        DFParquetStatistics::Page => StatisticsLevel::Page,
    }
}

fn map_df_encoding(enc: DFParquetEncoding) -> Result<EncodingPolicy, String> {
    let mapped = match enc {
        DFParquetEncoding::Plain => Encoding::Plain,
        DFParquetEncoding::Rle => Encoding::Rle,
        DFParquetEncoding::DeltaBinaryPacked => Encoding::DeltaBinaryPacked,
        DFParquetEncoding::DeltaLengthByteArray => Encoding::DeltaLengthByteArray,
        DFParquetEncoding::DeltaByteArray => Encoding::DeltaByteArray,
        DFParquetEncoding::ByteStreamSplit => Encoding::ByteStreamSplit,
        DFParquetEncoding::Alp => Encoding::Alp,
        DFParquetEncoding::PlainDictionary
        | DFParquetEncoding::RleDictionary
        | DFParquetEncoding::BitPacked => {
            return Err(format!(
                "encoding {enc:?} cannot be set as an explicit fallback encoding; use dictionary_enabled instead"
            ));
        }
    };
    Ok(EncodingPolicy::Explicit(mapped))
}

fn build_bloom_options(fpp: Option<f64>, ndv: Option<u64>) -> Result<BloomFilterOptions, String> {
    let mut bloom = BloomFilterOptions::new();
    if let Some(p) = fpp {
        bloom = bloom.with_fpp(p).map_err(|err| err.to_string())?;
    }
    if let Some(n) = ndv {
        bloom = bloom.with_ndv(n);
    }
    Ok(bloom)
}

fn apply_table_write_options(
    mut writer: ArrowWriterOptions,
    options: &TableParquetOptions,
) -> Result<ArrowWriterOptions, String> {
    let global = &options.global;

    writer = writer
        .with_page_version(match global.writer_version {
            DFParquetWriterVersion::V1_0 => PageVersion::V1,
            DFParquetWriterVersion::V2_0 => PageVersion::V2,
        })
        .with_skip_arrow_metadata(global.skip_arrow_metadata)
        .with_write_batch_size(global.write_batch_size.max(1))
        .with_data_page_size_target(u32::try_from(global.data_pagesize_limit).unwrap_or(u32::MAX))
        .with_data_page_row_count_limit(
            u32::try_from(global.data_page_row_count_limit)
                .unwrap_or(i32::MAX as u32)
                .min(i32::MAX as u32),
        )
        .with_dictionary_page_size_limit(
            u32::try_from(global.dictionary_page_size_limit).unwrap_or(u32::MAX),
        )
        .with_row_group_row_count_limit(global.max_row_group_size as u64)
        .with_row_group_size_target(global.max_row_group_bytes.map(|b| b.get() as u64))
        .with_created_by(Some(global.created_by.clone()))
        .with_statistics_truncate_length(
            global
                .statistics_truncate_length
                .map(|v| u32::try_from(v).unwrap_or(u32::MAX)),
        )
        .with_column_index_truncate_length(
            global
                .column_index_truncate_length
                .map(|v| u32::try_from(v).unwrap_or(u32::MAX)),
        );

    if let Some(compression) = global.compression {
        writer = writer.with_compression(map_df_compression(compression)?);
    }
    if let Some(dict_enabled) = global.dictionary_enabled {
        writer = writer.with_dictionary_enabled(dict_enabled);
    }
    if let Some(stats) = global.statistics_enabled {
        writer = writer.with_statistics_level(map_df_statistics(stats));
    }
    if let Some(enc) = global.encoding {
        writer = writer.with_encoding(map_df_encoding(enc)?);
    }
    if global.bloom_filter_on_write {
        let bloom = build_bloom_options(global.bloom_filter_fpp, global.bloom_filter_ndv)?;
        writer = writer.with_bloom_filter(Some(bloom));
    } else {
        writer = writer.with_bloom_filter(None);
    }

    for (key, value) in &options.key_value_metadata {
        writer = writer.with_key_value_metadata(key.clone(), value.clone());
    }

    for (col_path, col_opts) in &options.column_specific_options {
        let mut ov = ColumnWriterOptions::new();
        if let Some(comp_str) = &col_opts.compression {
            let parsed = comp_str
                .parse::<DFParquetCompression>()
                .map_err(|err| err.to_string())?;
            ov = ov.with_compression(map_df_compression(parsed)?);
        }
        if let Some(enc_str) = &col_opts.encoding {
            let parsed = enc_str
                .parse::<DFParquetEncoding>()
                .map_err(|err| err.to_string())?;
            ov = ov.with_encoding(map_df_encoding(parsed)?);
        }
        if let Some(dict) = col_opts.dictionary_enabled {
            ov = ov.with_dictionary_enabled(dict);
        }
        if let Some(stats_str) = &col_opts.statistics_enabled {
            let parsed = stats_str
                .parse::<DFParquetStatistics>()
                .map_err(|err| err.to_string())?;
            ov = ov.with_statistics_level(map_df_statistics(parsed));
        }
        if let Some(bloom_enabled) = col_opts.bloom_filter_enabled {
            if bloom_enabled {
                let fpp = col_opts.bloom_filter_fpp.or(global.bloom_filter_fpp);
                let ndv = col_opts.bloom_filter_ndv.or(global.bloom_filter_ndv);
                ov = ov.with_bloom_filter(Some(build_bloom_options(fpp, ndv)?));
            } else {
                ov = ov.with_bloom_filter(None);
            }
        } else if col_opts.bloom_filter_fpp.is_some() || col_opts.bloom_filter_ndv.is_some() {
            let fpp = col_opts.bloom_filter_fpp.or(global.bloom_filter_fpp);
            let ndv = col_opts.bloom_filter_ndv.or(global.bloom_filter_ndv);
            ov = ov.with_bloom_filter(Some(build_bloom_options(fpp, ndv)?));
        }

        let segments: Vec<&str> = col_path.split('.').collect();
        writer = writer.with_column_path_options(&segments, ov);
    }

    Ok(writer)
}
