//! Reader-level configuration ([`ArrowReaderOptions`]) for opening Parquet files into
//! Apache Arrow readers and streams.

#[cfg(feature = "encryption")]
use std::sync::Arc;

use arrow_schema::SchemaRef;
use parkay::Limits;
use parkay::column::ReadOptions;
#[cfg(feature = "encryption")]
use parkay::crypto::FileDecryptionProperties;

use crate::schema::ArrowSchemaOptions;

/// Configuration for opening a Parquet file with [`ParquetFile`](super::ParquetFile),
/// [`ParquetRecordBatchReaderBuilder`](super::ParquetRecordBatchReaderBuilder), or
/// `ParquetRecordBatchStreamBuilder`.
///
/// Bundles safety [`Limits`], Parquet-to-Arrow [`ArrowSchemaOptions`], runtime read flags
/// (`verify_checksums`, `encoded_pushdown`), and (when the `encryption` feature is enabled)
/// optional [`FileDecryptionProperties`] into a single options bag.
#[derive(Debug, Clone)]
pub struct ArrowReaderOptions {
    limits: Limits,
    schema_options: ArrowSchemaOptions,
    verify_checksums: bool,
    encoded_pushdown: bool,
    metadata_size_hint: Option<u64>,
    #[cfg(feature = "encryption")]
    decryption_properties: Option<Arc<FileDecryptionProperties>>,
}

impl ArrowReaderOptions {
    /// Creates default reader options:
    /// - `limits`: [`Limits::new()`]
    /// - `schema_options`: [`ArrowSchemaOptions::new()`]
    /// - `verify_checksums`: `true`
    /// - `encoded_pushdown`: `true`
    /// - `metadata_size_hint`: `None` (uses the 512 KiB default speculative tail read)
    /// - `decryption_properties` (`encryption` feature): `None`
    #[must_use]
    pub const fn new() -> Self {
        Self {
            limits: Limits::new(),
            schema_options: ArrowSchemaOptions::new(),
            verify_checksums: true,
            encoded_pushdown: true,
            metadata_size_hint: None,
            #[cfg(feature = "encryption")]
            decryption_properties: None,
        }
    }

    /// Sets the safety [`Limits`] enforced while decoding footers, pages, page indexes,
    /// and Bloom filters.
    #[must_use]
    pub const fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    /// Returns the configured safety [`Limits`].
    #[must_use]
    pub const fn limits(&self) -> Limits {
        self.limits
    }

    /// Sets the [`ArrowSchemaOptions`] governing Parquet-to-Arrow schema resolution.
    #[must_use]
    pub fn with_schema_options(mut self, schema_options: ArrowSchemaOptions) -> Self {
        self.schema_options = schema_options;
        self
    }

    /// Returns the configured [`ArrowSchemaOptions`].
    #[must_use]
    pub const fn schema_options(&self) -> &ArrowSchemaOptions {
        &self.schema_options
    }

    /// Supplies an explicit target Arrow [`SchemaRef`], bypassing embedded `"ARROW:schema"`
    /// metadata decoding and reconciling the supplied fields directly against the Parquet
    /// schema.
    ///
    /// Shorthand for [`ArrowSchemaOptions::with_schema`] on [`Self::schema_options`].
    #[must_use]
    pub fn with_schema(mut self, schema: SchemaRef) -> Self {
        self.schema_options = self.schema_options.with_schema(schema);
        self
    }

    /// Returns the caller-supplied target Arrow [`SchemaRef`], if any.
    #[must_use]
    pub const fn schema(&self) -> Option<&SchemaRef> {
        self.schema_options.schema()
    }

    /// Sets whether Parquet page CRC-32 checksums are verified when present (default: `true`).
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

    /// Sets whether encoded pushdown is enabled during filtering and selective reads
    /// (default: `true`).
    ///
    /// When `false`, value predicates bypass encoding-native pushdown kernels and evaluate
    /// through the canonical materialized block path instead.
    #[must_use]
    pub const fn with_encoded_pushdown(mut self, encoded_pushdown: bool) -> Self {
        self.encoded_pushdown = encoded_pushdown;
        self
    }

    /// Whether encoded pushdown is enabled during filtering and selective reads.
    #[must_use]
    pub const fn encoded_pushdown(&self) -> bool {
        self.encoded_pushdown
    }

    /// Sets the speculative initial tail size (in bytes) fetched when opening a Parquet
    /// footer.
    ///
    /// When `None` (the default), opening fetches up to 512 KiB from the end of the file.
    /// If the footer exceeds the initial tail read, only the missing prefix bytes before
    /// the initial read are fetched on retry.
    #[must_use]
    pub const fn with_metadata_size_hint(mut self, hint_bytes: Option<u64>) -> Self {
        self.metadata_size_hint = hint_bytes;
        self
    }

    /// Returns the configured speculative footer tail size hint in bytes, if any.
    #[must_use]
    pub const fn metadata_size_hint(&self) -> Option<u64> {
        self.metadata_size_hint
    }

    /// Returns the effective speculative tail read size in bytes (at least the 8-byte
    /// Parquet trailer).
    pub(crate) const fn initial_tail_size(&self) -> u64 {
        match self.metadata_size_hint {
            Some(hint) if hint >= 8 => hint,
            Some(_) => 8,
            None => super::SPECULATIVE_TAIL_BYTES,
        }
    }

    /// Sets the [`FileDecryptionProperties`] used to decrypt Parquet Modular Encryption
    /// footers, column chunks, page indexes, and Bloom filters.
    #[cfg(feature = "encryption")]
    #[must_use]
    pub fn with_decryption_properties(
        mut self,
        properties: impl Into<Arc<FileDecryptionProperties>>,
    ) -> Self {
        self.decryption_properties = Some(properties.into());
        self
    }

    /// Returns the configured [`FileDecryptionProperties`], if any.
    #[cfg(feature = "encryption")]
    #[must_use]
    pub fn decryption_properties(&self) -> Option<&FileDecryptionProperties> {
        self.decryption_properties.as_deref()
    }

    /// Builds the base core [`ReadOptions`] carrying runtime read flags.
    pub(crate) const fn read_options(&self) -> ReadOptions {
        ReadOptions::new()
            .with_verify_checksums(self.verify_checksums)
            .with_encoded_pushdown(self.encoded_pushdown)
    }
}

impl Default for ArrowReaderOptions {
    fn default() -> Self {
        Self::new()
    }
}
