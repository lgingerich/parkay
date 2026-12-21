//! Configuration options for [`super::ColumnWriter`] and [`super::FileWriter`].

use std::collections::HashMap;

#[cfg(feature = "encryption")]
use crate::crypto::FileEncryptionProperties;
use crate::errors::WriteError;
use crate::limits::Limits;
use crate::page::{Compression, ZstdLevel};
use crate::schema::Schema;
use crate::types::{Encoding, PhysicalType};

/// Default target uncompressed data page size (`1 MiB`).
pub const DATA_PAGE_SIZE_TARGET_DEFAULT: u32 = 1024 * 1024;
/// Default maximum rows per data page (`20,000`).
pub const DATA_PAGE_ROW_COUNT_LIMIT_DEFAULT: u32 = 20_000;
/// Default dictionary page size cap (`1 MiB`).
pub const DICTIONARY_PAGE_SIZE_LIMIT_DEFAULT: u32 = 1024 * 1024;
/// Default maximum distinct dictionary entries (`65,536`, 16-bit codes).
pub const DICTIONARY_ENTRY_COUNT_LIMIT_DEFAULT: u32 = 65_536;
/// Default target maximum rows per row group (`1,000,000`).
pub const ROW_GROUP_ROW_COUNT_LIMIT_DEFAULT: u64 = 1_000_000;
/// Default target encoded uncompressed bytes per row group (`128 MiB`).
pub const ROW_GROUP_SIZE_TARGET_DEFAULT: u64 = 128 * 1024 * 1024;
/// Default statistics min/max truncation length in bytes (`64`).
pub const STATISTICS_TRUNCATE_LENGTH_DEFAULT: u32 = 64;
/// Default Bloom filter target false-positive probability (`0.05`).
pub const BLOOM_FILTER_FPP_DEFAULT: f64 = 0.05;
/// Default maximum Bloom filter bitset size in bytes (`1 MiB`).
pub const BLOOM_FILTER_MAX_BYTES_DEFAULT: u32 = 1024 * 1024;

/// Preset configuration controlling page format, default compression, and allowed
/// encodings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum CompatibilityProfile {
    /// Maximum cross-engine compatibility, mirroring `arrow-rs` `WriterProperties::default()`:
    /// `DataPageV1`, `Uncompressed`, `PLAIN_DICTIONARY` + `PLAIN`, `Page` statistics, 64 B
    /// truncation.
    #[default]
    Portable,
    /// Modern analytical defaults: `DataPageV2`, `Zstd(3)`, `RLE_DICTIONARY`, and all
    /// Parquet 2.x encodings (`DELTA_*`, `BYTE_STREAM_SPLIT`, `RLE` booleans) via `Auto`.
    Modern,
    /// Everything in [`Self::Modern`] plus Parquet 2.14 `ALP` for `FLOAT`/`DOUBLE`.
    Compact,
}

/// Parquet data-page header format version.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PageVersion {
    /// `DATA_PAGE` (V1): levels and values compressed together.
    #[default]
    V1,
    /// `DATA_PAGE_V2` (V2): levels stored uncompressed in front of compressed values.
    V2,
}

/// Encoding selection policy for non-dictionary (or dictionary-fallback) values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum EncodingPolicy {
    /// Choose the best allowed encoding per chunk based on the active profile.
    #[default]
    Auto,
    /// Force a specific value encoding (dictionary encoding is still used first unless
    /// disabled on the column).
    Explicit(Encoding),
}

/// Granularity of column statistics and page indexes written to the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum StatisticsLevel {
    /// Omit chunk statistics, `ColumnIndex`, and `OffsetIndex`.
    None,
    /// Write row-group `ColumnMetaData.statistics` only (omit page indexes).
    Chunk,
    /// Write row-group `Statistics` plus contiguous tail `ColumnIndex` and `OffsetIndex`.
    #[default]
    Page,
}

/// Bloom filter configuration for a column.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BloomFilterOptions {
    fpp: f64,
    max_bytes: u32,
    ndv: Option<u64>,
}

impl Default for BloomFilterOptions {
    fn default() -> Self {
        Self {
            fpp: BLOOM_FILTER_FPP_DEFAULT,
            max_bytes: BLOOM_FILTER_MAX_BYTES_DEFAULT,
            ndv: None,
        }
    }
}

impl BloomFilterOptions {
    /// Creates default Bloom filter options (`fpp = 0.05`, `max_bytes = 1 MiB`, auto NDV).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the target false-positive probability (`0.0 < fpp < 1.0`).
    ///
    /// # Errors
    ///
    /// Returns [`WriteError::InvalidOption`] if `fpp` is not strictly between `0.0` and `1.0`.
    pub fn with_fpp(mut self, fpp: f64) -> Result<Self, WriteError> {
        if !fpp.is_finite() || fpp <= 0.0 || fpp >= 1.0 {
            return Err(WriteError::InvalidOption {
                detail: "bloom filter FPP must be strictly between 0.0 and 1.0",
            });
        }
        self.fpp = fpp;
        Ok(self)
    }

    /// Sets the maximum bitset size in bytes (clamped to `[32, 1 GiB]`, must be `>= 32`).
    ///
    /// # Errors
    ///
    /// Returns [`WriteError::InvalidOption`] if `max_bytes < 32` or `> 1_073_741_824`.
    pub const fn with_max_bytes(mut self, max_bytes: u32) -> Result<Self, WriteError> {
        if max_bytes < 32 || max_bytes > 1_073_741_824 {
            return Err(WriteError::InvalidOption {
                detail: "bloom filter max_bytes must be in 32..=1_073_741_824",
            });
        }
        self.max_bytes = max_bytes;
        Ok(self)
    }

    /// Supplies an expected number of distinct values (`ndv`) for direct bitset sizing.
    #[must_use]
    pub const fn with_ndv(mut self, ndv: u64) -> Self {
        self.ndv = Some(ndv);
        self
    }

    /// Target false-positive probability.
    #[must_use]
    pub const fn fpp(self) -> f64 {
        self.fpp
    }

    /// Maximum bitset size in bytes.
    #[must_use]
    pub const fn max_bytes(self) -> u32 {
        self.max_bytes
    }

    /// Optional explicit distinct-value estimate.
    #[must_use]
    pub const fn ndv(self) -> Option<u64> {
        self.ndv
    }
}

/// One column in a row group's `RowGroup.sorting_columns` metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SortingColumn {
    /// Zero-based leaf column index.
    pub column_idx: u32,
    /// `true` if sorted descending, `false` if ascending.
    pub descending: bool,
    /// `true` if nulls sort before non-null values.
    pub nulls_first: bool,
}

/// Optional override for a nullable setting in [`ColumnWriterOptions`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
enum OptionalOverride<T> {
    #[default]
    Inherit,
    Set(Option<T>),
}

/// Per-column overrides applied on top of [`WriterOptions`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ColumnWriterOptions {
    compression: Option<Compression>,
    encoding: Option<EncodingPolicy>,
    dictionary_enabled: Option<bool>,
    dictionary_page_size_limit: Option<u32>,
    dictionary_entry_count_limit: Option<u32>,
    statistics_level: Option<StatisticsLevel>,
    statistics_truncate_length: OptionalOverride<u32>,
    column_index_truncate_length: OptionalOverride<u32>,
    bloom_filter: OptionalOverride<BloomFilterOptions>,
}

impl ColumnWriterOptions {
    /// Creates an empty per-column override set (inherits everything from [`WriterOptions`]).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Overrides the compression codec and level for this column.
    #[must_use]
    pub const fn with_compression(mut self, compression: Compression) -> Self {
        self.compression = Some(compression);
        self
    }

    /// Overrides the fallback/non-dictionary encoding policy for this column.
    #[must_use]
    pub const fn with_encoding(mut self, encoding: EncodingPolicy) -> Self {
        self.encoding = Some(encoding);
        self
    }

    /// Overrides whether dictionary encoding is enabled for this column.
    #[must_use]
    pub const fn with_dictionary_enabled(mut self, enabled: bool) -> Self {
        self.dictionary_enabled = Some(enabled);
        self
    }

    /// Overrides the dictionary page size cap in bytes for this column.
    #[must_use]
    pub const fn with_dictionary_page_size_limit(mut self, limit: u32) -> Self {
        self.dictionary_page_size_limit = Some(limit);
        self
    }

    /// Overrides the maximum distinct dictionary entry count for this column.
    #[must_use]
    pub const fn with_dictionary_entry_count_limit(mut self, limit: u32) -> Self {
        self.dictionary_entry_count_limit = Some(limit);
        self
    }

    /// Overrides statistics/page-index granularity for this column.
    #[must_use]
    pub const fn with_statistics_level(mut self, level: StatisticsLevel) -> Self {
        self.statistics_level = Some(level);
        self
    }

    /// Overrides row-group statistics min/max truncation length (`None` disables truncation).
    #[must_use]
    pub const fn with_statistics_truncate_length(mut self, len: Option<u32>) -> Self {
        self.statistics_truncate_length = OptionalOverride::Set(len);
        self
    }

    /// Overrides `ColumnIndex` min/max truncation length (`None` disables truncation).
    #[must_use]
    pub const fn with_column_index_truncate_length(mut self, len: Option<u32>) -> Self {
        self.column_index_truncate_length = OptionalOverride::Set(len);
        self
    }

    /// Enables or disables Bloom filter generation for this column.
    #[must_use]
    pub const fn with_bloom_filter(mut self, bloom: Option<BloomFilterOptions>) -> Self {
        self.bloom_filter = OptionalOverride::Set(bloom);
        self
    }
}

/// Fully resolved configuration for a single leaf column.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ResolvedColumnOptions {
    pub(crate) profile: CompatibilityProfile,
    pub(crate) page_version: PageVersion,
    pub(crate) compression: Compression,
    pub(crate) encoding: EncodingPolicy,
    pub(crate) dictionary_enabled: bool,
    pub(crate) dictionary_page_size_limit: u32,
    pub(crate) dictionary_entry_count_limit: u32,
    pub(crate) data_page_size_target: u32,
    pub(crate) data_page_row_count_limit: u32,
    pub(crate) write_checksums: bool,
    pub(crate) statistics_level: StatisticsLevel,
    pub(crate) statistics_truncate_length: Option<u32>,
    pub(crate) column_index_truncate_length: Option<u32>,
    pub(crate) bloom_filter: Option<BloomFilterOptions>,
    pub(crate) validate_utf8: bool,
    pub(crate) limits: Limits,
}

impl ResolvedColumnOptions {
    /// Encoding code emitted in `DictionaryPageHeader.encoding`.
    pub(crate) const fn dictionary_page_encoding(&self) -> Encoding {
        match self.page_version {
            PageVersion::V1 => Encoding::PlainDictionary,
            PageVersion::V2 => Encoding::Plain,
        }
    }

    /// Encoding code emitted in `DataPageHeader` / `DataPageHeaderV2` for dictionary-coded
    /// pages.
    pub(crate) const fn dictionary_data_encoding(&self) -> Encoding {
        match self.page_version {
            PageVersion::V1 => Encoding::PlainDictionary,
            PageVersion::V2 => Encoding::RleDictionary,
        }
    }

    /// Validates this resolved configuration against the column's physical type.
    pub(crate) fn validate_for_column(
        &self,
        physical_type: PhysicalType,
    ) -> Result<(), WriteError> {
        self.compression.check_supported()?;
        if self.data_page_size_target == 0 {
            return Err(WriteError::InvalidOption {
                detail: "data_page_size_target must be > 0",
            });
        }
        if self.data_page_row_count_limit == 0 || self.data_page_row_count_limit > i32::MAX as u32 {
            return Err(WriteError::InvalidOption {
                detail: "data_page_row_count_limit must be in 1..=i32::MAX",
            });
        }
        if self.dictionary_entry_count_limit > i32::MAX as u32 {
            return Err(WriteError::InvalidOption {
                detail: "dictionary_entry_count_limit must be <= i32::MAX",
            });
        }
        if let EncodingPolicy::Explicit(enc) = self.encoding {
            match enc {
                Encoding::Plain => {}
                Encoding::PlainDictionary | Encoding::RleDictionary => {
                    return Err(WriteError::UnsupportedEncoding {
                        encoding: enc,
                        physical_type,
                        detail: "dictionary encoding is controlled via dictionary_enabled",
                    });
                }
                Encoding::BitPacked => {
                    return Err(WriteError::UnsupportedEncoding {
                        encoding: enc,
                        physical_type,
                        detail: "deprecated BIT_PACKED encoding is not written",
                    });
                }
                Encoding::Rle => {
                    if physical_type != PhysicalType::Boolean {
                        return Err(WriteError::UnsupportedEncoding {
                            encoding: enc,
                            physical_type,
                            detail: "RLE value encoding is only valid for BOOLEAN",
                        });
                    }
                }
                Encoding::DeltaBinaryPacked => {
                    if !matches!(physical_type, PhysicalType::Int32 | PhysicalType::Int64) {
                        return Err(WriteError::UnsupportedEncoding {
                            encoding: enc,
                            physical_type,
                            detail: "DELTA_BINARY_PACKED is only valid for INT32 and INT64",
                        });
                    }
                }
                Encoding::DeltaLengthByteArray => {
                    if physical_type != PhysicalType::ByteArray {
                        return Err(WriteError::UnsupportedEncoding {
                            encoding: enc,
                            physical_type,
                            detail: "DELTA_LENGTH_BYTE_ARRAY is only valid for BYTE_ARRAY",
                        });
                    }
                }
                Encoding::DeltaByteArray => {
                    if !matches!(
                        physical_type,
                        PhysicalType::ByteArray | PhysicalType::FixedLenByteArray
                    ) {
                        return Err(WriteError::UnsupportedEncoding {
                            encoding: enc,
                            physical_type,
                            detail: "DELTA_BYTE_ARRAY is only valid for BYTE_ARRAY and FIXED_LEN_BYTE_ARRAY",
                        });
                    }
                }
                Encoding::ByteStreamSplit => {
                    if !matches!(
                        physical_type,
                        PhysicalType::Int32
                            | PhysicalType::Int64
                            | PhysicalType::Float
                            | PhysicalType::Double
                            | PhysicalType::FixedLenByteArray
                    ) {
                        return Err(WriteError::UnsupportedEncoding {
                            encoding: enc,
                            physical_type,
                            detail: "BYTE_STREAM_SPLIT is not valid for BOOLEAN, INT96, or BYTE_ARRAY",
                        });
                    }
                }
                Encoding::Alp => {
                    if !matches!(physical_type, PhysicalType::Float | PhysicalType::Double) {
                        return Err(WriteError::UnsupportedEncoding {
                            encoding: enc,
                            physical_type,
                            detail: "ALP is only valid for FLOAT and DOUBLE",
                        });
                    }
                }
            }
        }
        Ok(())
    }
}

/// Top-level configuration for [`super::FileWriter`] and [`super::ColumnWriter`].
///
/// [`WriterOptions::new`] defaults to [`CompatibilityProfile::Portable`] (mirroring
/// `arrow-rs` `WriterProperties::default()`). Use [`WriterOptions::from_profile`] to start
/// from [`CompatibilityProfile::Modern`] or [`CompatibilityProfile::Compact`].
#[derive(Debug, Clone, PartialEq)]
pub struct WriterOptions {
    profile: CompatibilityProfile,
    page_version: PageVersion,
    compression: Compression,
    encoding: EncodingPolicy,
    dictionary_enabled: bool,
    dictionary_page_size_limit: u32,
    dictionary_entry_count_limit: u32,
    data_page_size_target: u32,
    data_page_row_count_limit: u32,
    row_group_row_count_limit: u64,
    row_group_size_target: u64,
    write_checksums: bool,
    statistics_level: StatisticsLevel,
    statistics_truncate_length: Option<u32>,
    column_index_truncate_length: Option<u32>,
    bloom_filter: Option<BloomFilterOptions>,
    validate_utf8: bool,
    created_by: Option<String>,
    key_value_metadata: Vec<(String, Option<String>)>,
    sorting_columns: Vec<SortingColumn>,
    limits: Limits,
    column_overrides_by_index: HashMap<u32, ColumnWriterOptions>,
    column_overrides_by_path: HashMap<Vec<String>, ColumnWriterOptions>,
    #[cfg(feature = "encryption")]
    encryption: Option<FileEncryptionProperties>,
}

impl Default for WriterOptions {
    fn default() -> Self {
        Self::from_profile(CompatibilityProfile::Portable)
    }
}

impl WriterOptions {
    /// Creates writer options with the default [`CompatibilityProfile::Portable`] profile.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates writer options initialized from `profile`.
    #[must_use]
    pub fn from_profile(profile: CompatibilityProfile) -> Self {
        let (page_version, compression) = match profile {
            CompatibilityProfile::Portable => (PageVersion::V1, Compression::Uncompressed),
            CompatibilityProfile::Modern | CompatibilityProfile::Compact => {
                (PageVersion::V2, Compression::Zstd(ZstdLevel::DEFAULT))
            }
        };
        Self {
            profile,
            page_version,
            compression,
            encoding: EncodingPolicy::Auto,
            dictionary_enabled: true,
            dictionary_page_size_limit: DICTIONARY_PAGE_SIZE_LIMIT_DEFAULT,
            dictionary_entry_count_limit: DICTIONARY_ENTRY_COUNT_LIMIT_DEFAULT,
            data_page_size_target: DATA_PAGE_SIZE_TARGET_DEFAULT,
            data_page_row_count_limit: DATA_PAGE_ROW_COUNT_LIMIT_DEFAULT,
            row_group_row_count_limit: ROW_GROUP_ROW_COUNT_LIMIT_DEFAULT,
            row_group_size_target: ROW_GROUP_SIZE_TARGET_DEFAULT,
            write_checksums: true,
            statistics_level: StatisticsLevel::Page,
            statistics_truncate_length: Some(STATISTICS_TRUNCATE_LENGTH_DEFAULT),
            column_index_truncate_length: Some(STATISTICS_TRUNCATE_LENGTH_DEFAULT),
            bloom_filter: None,
            validate_utf8: true,
            created_by: Some(format!("parkay version {}", env!("CARGO_PKG_VERSION"))),
            key_value_metadata: Vec::new(),
            sorting_columns: Vec::new(),
            limits: Limits::new(),
            column_overrides_by_index: HashMap::new(),
            column_overrides_by_path: HashMap::new(),
            #[cfg(feature = "encryption")]
            encryption: None,
        }
    }

    /// The active [`CompatibilityProfile`].
    #[must_use]
    pub const fn profile(&self) -> CompatibilityProfile {
        self.profile
    }

    /// Overrides the data page format version (`V1` or `V2`).
    #[must_use]
    pub const fn with_page_version(mut self, version: PageVersion) -> Self {
        self.page_version = version;
        self
    }

    /// Overrides the default page compression codec and level.
    #[must_use]
    pub const fn with_compression(mut self, compression: Compression) -> Self {
        self.compression = compression;
        self
    }

    /// Overrides the default encoding policy.
    #[must_use]
    pub const fn with_encoding(mut self, encoding: EncodingPolicy) -> Self {
        self.encoding = encoding;
        self
    }

    /// Enables or disables dictionary encoding globally.
    #[must_use]
    pub const fn with_dictionary_enabled(mut self, enabled: bool) -> Self {
        self.dictionary_enabled = enabled;
        self
    }

    /// Sets the dictionary page byte cap (default `1 MiB`).
    #[must_use]
    pub const fn with_dictionary_page_size_limit(mut self, limit: u32) -> Self {
        self.dictionary_page_size_limit = limit;
        self
    }

    /// Sets the maximum distinct entries per dictionary (default `65,536`).
    #[must_use]
    pub const fn with_dictionary_entry_count_limit(mut self, limit: u32) -> Self {
        self.dictionary_entry_count_limit = limit;
        self
    }

    /// Sets the target uncompressed data page size in bytes (default `1 MiB`).
    #[must_use]
    pub const fn with_data_page_size_target(mut self, target: u32) -> Self {
        self.data_page_size_target = target;
        self
    }

    /// Sets the maximum rows per data page (default `20,000`).
    #[must_use]
    pub const fn with_data_page_row_count_limit(mut self, limit: u32) -> Self {
        self.data_page_row_count_limit = limit;
        self
    }

    /// Sets the target maximum rows per row group (default `1,000,000`).
    #[must_use]
    pub const fn with_row_group_row_count_limit(mut self, limit: u64) -> Self {
        self.row_group_row_count_limit = limit;
        self
    }

    /// Sets the target encoded uncompressed bytes per row group (default `128 MiB`).
    #[must_use]
    pub const fn with_row_group_size_target(mut self, target: u64) -> Self {
        self.row_group_size_target = target;
        self
    }

    /// Enables or disables CRC-32 page checksums (default `true`).
    #[must_use]
    pub const fn with_checksums(mut self, write_checksums: bool) -> Self {
        self.write_checksums = write_checksums;
        self
    }

    /// Sets the default statistics/page-index level (default [`StatisticsLevel::Page`]).
    #[must_use]
    pub const fn with_statistics_level(mut self, level: StatisticsLevel) -> Self {
        self.statistics_level = level;
        self
    }

    /// Sets the default row-group statistics min/max truncation length (default `Some(64)`).
    #[must_use]
    pub const fn with_statistics_truncate_length(mut self, len: Option<u32>) -> Self {
        self.statistics_truncate_length = len;
        self
    }

    /// Sets the default `ColumnIndex` min/max truncation length (default `Some(64)`).
    #[must_use]
    pub const fn with_column_index_truncate_length(mut self, len: Option<u32>) -> Self {
        self.column_index_truncate_length = len;
        self
    }

    /// Enables or disables Bloom filter generation globally.
    #[must_use]
    pub const fn with_bloom_filter(mut self, bloom: Option<BloomFilterOptions>) -> Self {
        self.bloom_filter = bloom;
        self
    }

    /// Controls UTF-8 validation on `String`/`Enum`/`Json` columns (default `true`).
    #[must_use]
    pub const fn with_validate_utf8(mut self, validate: bool) -> Self {
        self.validate_utf8 = validate;
        self
    }

    /// Sets the `FileMetaData.created_by` string (`None` omits it).
    #[must_use]
    pub fn with_created_by(mut self, created_by: Option<impl Into<String>>) -> Self {
        self.created_by = created_by.map(Into::into);
        self
    }

    /// Appends a file-level `KeyValue` metadata entry.
    #[must_use]
    pub fn with_key_value_metadata(
        mut self,
        key: impl Into<String>,
        value: Option<impl Into<String>>,
    ) -> Self {
        self.key_value_metadata
            .push((key.into(), value.map(Into::into)));
        self
    }

    /// Sets `RowGroup.sorting_columns` metadata emitted on every row group.
    #[must_use]
    pub fn with_sorting_columns(mut self, sorting_columns: Vec<SortingColumn>) -> Self {
        self.sorting_columns = sorting_columns;
        self
    }

    /// Overrides the [`Limits`] enforced while writing pages and footers.
    #[must_use]
    pub const fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    /// Registers per-column overrides for leaf `column_index`.
    #[must_use]
    pub fn with_column_options(mut self, column_index: u32, options: ColumnWriterOptions) -> Self {
        self.column_overrides_by_index.insert(column_index, options);
        self
    }

    /// Registers per-column overrides for the leaf at structured `path` (e.g. `&["user", "id"]`).
    #[must_use]
    pub fn with_column_path_options(mut self, path: &[&str], options: ColumnWriterOptions) -> Self {
        self.column_overrides_by_path
            .insert(path.iter().map(|s| (*s).to_owned()).collect(), options);
        self
    }

    /// Configures Parquet Modular Encryption properties for writing an encrypted file.
    #[cfg(feature = "encryption")]
    #[must_use]
    pub fn with_encryption_properties(mut self, properties: FileEncryptionProperties) -> Self {
        self.encryption = Some(properties);
        self
    }

    /// Configured Parquet Modular Encryption properties, if any.
    #[cfg(feature = "encryption")]
    #[must_use]
    pub const fn encryption_properties(&self) -> Option<&FileEncryptionProperties> {
        self.encryption.as_ref()
    }

    /// Configured target maximum rows per row group.
    #[must_use]
    pub const fn row_group_row_count_limit(&self) -> u64 {
        self.row_group_row_count_limit
    }

    /// Configured target uncompressed bytes per row group.
    #[must_use]
    pub const fn row_group_size_target(&self) -> u64 {
        self.row_group_size_target
    }

    /// Configured [`Limits`].
    #[must_use]
    pub const fn limits(&self) -> Limits {
        self.limits
    }

    /// Configured `created_by` string.
    #[must_use]
    pub fn created_by(&self) -> Option<&str> {
        self.created_by.as_deref()
    }

    /// Configured file-level key/value metadata pairs.
    #[must_use]
    pub fn key_value_metadata(&self) -> &[(String, Option<String>)] {
        &self.key_value_metadata
    }

    /// Configured row-group sorting columns.
    #[must_use]
    pub fn sorting_columns(&self) -> &[SortingColumn] {
        &self.sorting_columns
    }

    /// Resolves effective options for leaf `column_index` in `schema`.
    ///
    /// Path-based overrides apply first; explicit index overrides take highest precedence.
    pub(crate) fn resolve_column(
        &self,
        schema: &Schema,
        column_index: u32,
    ) -> ResolvedColumnOptions {
        let mut out = ResolvedColumnOptions {
            profile: self.profile,
            page_version: self.page_version,
            compression: self.compression,
            encoding: self.encoding,
            dictionary_enabled: self.dictionary_enabled,
            dictionary_page_size_limit: self.dictionary_page_size_limit,
            dictionary_entry_count_limit: self.dictionary_entry_count_limit,
            data_page_size_target: self.data_page_size_target,
            data_page_row_count_limit: self.data_page_row_count_limit,
            write_checksums: self.write_checksums,
            statistics_level: self.statistics_level,
            statistics_truncate_length: self.statistics_truncate_length,
            column_index_truncate_length: self.column_index_truncate_length,
            bloom_filter: self.bloom_filter,
            validate_utf8: self.validate_utf8,
            limits: self.limits,
        };

        if !self.column_overrides_by_path.is_empty()
            && let Some(node) = schema.column(column_index)
        {
            let mut path = Vec::new();
            let mut cur = node;
            while let Some(parent) = cur.parent() {
                path.push(cur.name().to_owned());
                cur = parent;
            }
            path.reverse();
            if let Some(ov) = self.column_overrides_by_path.get(&path) {
                apply_override(&mut out, ov);
            }
        }
        if let Some(ov) = self.column_overrides_by_index.get(&column_index) {
            apply_override(&mut out, ov);
        }
        out
    }
}

fn apply_override(dst: &mut ResolvedColumnOptions, ov: &ColumnWriterOptions) {
    if let Some(v) = ov.compression {
        dst.compression = v;
    }
    if let Some(v) = ov.encoding {
        dst.encoding = v;
    }
    if let Some(v) = ov.dictionary_enabled {
        dst.dictionary_enabled = v;
    }
    if let Some(v) = ov.dictionary_page_size_limit {
        dst.dictionary_page_size_limit = v;
    }
    if let Some(v) = ov.dictionary_entry_count_limit {
        dst.dictionary_entry_count_limit = v;
    }
    if let Some(v) = ov.statistics_level {
        dst.statistics_level = v;
    }
    if let OptionalOverride::Set(v) = ov.statistics_truncate_length {
        dst.statistics_truncate_length = v;
    }
    if let OptionalOverride::Set(v) = ov.column_index_truncate_length {
        dst.column_index_truncate_length = v;
    }
    if let OptionalOverride::Set(v) = ov.bloom_filter {
        dst.bloom_filter = v;
    }
}
