//! Caller-supplied decryption properties and key retriever trait for Parquet Modular
//! Encryption.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use super::aad::FileAad;
use super::cipher::{AesKey, CipherMode, random_bytes};
use crate::errors::CryptoError;

/// Callback trait for resolving AES keys dynamically from Parquet `key_metadata` bytes
/// (for example, via a KMS or key-id lookup table).
pub trait KeyRetriever: Send + Sync + fmt::Debug {
    /// Resolves the [`AesKey`] for the given `key_metadata` bytes from the Parquet file.
    ///
    /// # Errors
    ///
    /// Returns [`CryptoError`] if the key cannot be found or decoded.
    fn retrieve_key(&self, key_metadata: &[u8]) -> Result<AesKey, CryptoError>;
}

/// Caller-supplied keys, AAD prefix, and verification policy for reading an encrypted
/// Parquet file.
#[derive(Clone)]
pub struct FileDecryptionProperties {
    footer_key: Option<AesKey>,
    column_keys: HashMap<String, AesKey>,
    key_retriever: Option<Arc<dyn KeyRetriever>>,
    aad_prefix: Option<Box<[u8]>>,
    check_plaintext_footer_integrity: bool,
}

impl Default for FileDecryptionProperties {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for FileDecryptionProperties {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FileDecryptionProperties")
            .field("footer_key", &self.footer_key)
            .field("column_key_count", &self.column_keys.len())
            .field("has_key_retriever", &self.key_retriever.is_some())
            .field("has_aad_prefix", &self.aad_prefix.is_some())
            .field(
                "check_plaintext_footer_integrity",
                &self.check_plaintext_footer_integrity,
            )
            .finish()
    }
}

impl FileDecryptionProperties {
    /// Creates empty decryption properties with plaintext-footer integrity checking
    /// enabled by default.
    #[must_use]
    pub fn new() -> Self {
        Self {
            footer_key: None,
            column_keys: HashMap::new(),
            key_retriever: None,
            aad_prefix: None,
            check_plaintext_footer_integrity: true,
        }
    }

    /// Sets the explicit footer decryption / signature-verification key.
    #[must_use]
    pub fn with_footer_key(mut self, key: AesKey) -> Self {
        self.footer_key = Some(key);
        self
    }

    /// Sets the explicit decryption key for a column identified by its dotted schema path
    /// (for example, `"double_field"` or `"user.ssn"`).
    #[must_use]
    pub fn with_column_key(mut self, column_path: impl Into<String>, key: AesKey) -> Self {
        self.column_keys.insert(column_path.into(), key);
        self
    }

    /// Sets a dynamic [`KeyRetriever`] invoked whenever an explicit footer or column key
    /// was not provided and the file carries `key_metadata`.
    #[must_use]
    pub fn with_key_retriever(mut self, retriever: Arc<dyn KeyRetriever>) -> Self {
        self.key_retriever = Some(retriever);
        self
    }

    /// Supplies an external AAD prefix (required for files encrypted with
    /// `supply_aad_prefix = true`, or verified against the stored `aad_prefix` when
    /// present).
    #[must_use]
    pub fn with_aad_prefix(mut self, aad_prefix: impl Into<Box<[u8]>>) -> Self {
        self.aad_prefix = Some(aad_prefix.into());
        self
    }

    /// Controls whether plaintext footers in encrypted files have their trailing 28-byte
    /// GCM signature verified against the footer key (default: `true`).
    #[must_use]
    pub const fn with_plaintext_footer_integrity_check(mut self, check: bool) -> Self {
        self.check_plaintext_footer_integrity = check;
        self
    }

    /// Returns the caller-supplied AAD prefix, if any.
    #[must_use]
    pub fn aad_prefix(&self) -> Option<&[u8]> {
        self.aad_prefix.as_deref()
    }

    /// Whether plaintext-footer signature verification is enabled.
    #[must_use]
    pub const fn check_plaintext_footer_integrity(&self) -> bool {
        self.check_plaintext_footer_integrity
    }

    /// Resolves the footer key, checking the explicit footer key first and falling back
    /// to the [`KeyRetriever`] with `key_metadata` if present.
    ///
    /// # Errors
    ///
    /// Returns [`CryptoError::MissingFooterKey`] if no key is configured or retrievable,
    /// or propagates any error from the [`KeyRetriever`].
    pub fn resolve_footer_key(&self, key_metadata: Option<&[u8]>) -> Result<AesKey, CryptoError> {
        if let Some(ref key) = self.footer_key {
            return Ok(key.clone());
        }
        if let (Some(retriever), Some(meta)) = (&self.key_retriever, key_metadata) {
            return retriever.retrieve_key(meta);
        }
        Err(CryptoError::MissingFooterKey)
    }

    /// Resolves a column's decryption key by dotted schema path, falling back to the
    /// [`KeyRetriever`] with `key_metadata` if present.
    ///
    /// # Errors
    ///
    /// Returns [`CryptoError::MissingColumnKey`] if no key is configured or retrievable,
    /// or propagates any error from the [`KeyRetriever`].
    pub fn resolve_column_key(
        &self,
        column_path: &str,
        key_metadata: Option<&[u8]>,
    ) -> Result<AesKey, CryptoError> {
        if let Some(key) = self.column_keys.get(column_path) {
            return Ok(key.clone());
        }
        if let (Some(retriever), Some(meta)) = (&self.key_retriever, key_metadata) {
            return retriever.retrieve_key(meta);
        }
        Err(CryptoError::MissingColumnKey)
    }
}

/// Per-column encryption key and optional key metadata inside [`FileEncryptionProperties`].
#[derive(Clone, PartialEq, Eq)]
pub struct ColumnEncryptionProperties {
    key: Option<AesKey>,
    key_metadata: Option<Box<[u8]>>,
}

impl fmt::Debug for ColumnEncryptionProperties {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ColumnEncryptionProperties")
            .field("uses_footer_key", &self.key.is_none())
            .field("key", &self.key)
            .field("has_key_metadata", &self.key_metadata.is_some())
            .finish()
    }
}

impl ColumnEncryptionProperties {
    /// Encrypts the column with a dedicated column-specific [`AesKey`].
    #[must_use]
    pub const fn with_key(key: AesKey) -> Self {
        Self {
            key: Some(key),
            key_metadata: None,
        }
    }

    /// Encrypts the column with the file's footer key (`ENCRYPTION_WITH_FOOTER_KEY`).
    #[must_use]
    pub const fn with_footer_key() -> Self {
        Self {
            key: None,
            key_metadata: None,
        }
    }

    /// Attaches opaque `key_metadata` bytes stored in `EncryptionWithColumnKey.key_metadata`.
    #[must_use]
    pub fn with_key_metadata(mut self, metadata: impl Into<Box<[u8]>>) -> Self {
        self.key_metadata = Some(metadata.into());
        self
    }

    /// Explicit column key, or `None` when encrypted with the footer key.
    #[must_use]
    pub const fn key(&self) -> Option<&AesKey> {
        self.key.as_ref()
    }

    /// Optional opaque `key_metadata` bytes for this column.
    #[must_use]
    pub fn key_metadata(&self) -> Option<&[u8]> {
        self.key_metadata.as_deref()
    }
}

/// Caller-supplied encryption keys, cipher mode, footer mode, and AAD configuration for
/// writing an encrypted Parquet file.
///
/// By default ([`Self::new`]), uses **uniform encryption** with an encrypted footer
/// (`PARE`) and `AES_GCM_V1` across all columns. Calling [`Self::with_column_key`],
/// [`Self::with_column_key_and_metadata`], or [`Self::with_column_encrypted_with_footer_key`]
/// switches to **column-specific encryption**, where only listed columns are encrypted and
/// unlisted columns remain plaintext.
#[derive(Clone, PartialEq, Eq)]
pub struct FileEncryptionProperties {
    footer_key: AesKey,
    footer_key_metadata: Option<Box<[u8]>>,
    encrypt_footer: bool,
    cipher_mode: CipherMode,
    aad_prefix: Option<Box<[u8]>>,
    store_aad_prefix_in_file: bool,
    aad_file_unique: [u8; 8],
    column_properties: HashMap<String, ColumnEncryptionProperties>,
}

impl fmt::Debug for FileEncryptionProperties {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FileEncryptionProperties")
            .field("footer_key", &self.footer_key)
            .field(
                "has_footer_key_metadata",
                &self.footer_key_metadata.is_some(),
            )
            .field("encrypt_footer", &self.encrypt_footer)
            .field("cipher_mode", &self.cipher_mode)
            .field("has_aad_prefix", &self.aad_prefix.is_some())
            .field("store_aad_prefix_in_file", &self.store_aad_prefix_in_file)
            .field("aad_file_unique", &self.aad_file_unique)
            .field("column_key_count", &self.column_properties.len())
            .finish()
    }
}

impl FileEncryptionProperties {
    /// Creates uniform encryption properties encrypting the footer (`PARE`) and every column
    /// with `footer_key` under [`CipherMode::AesGcmV1`] and a fresh random 8-byte
    /// `aad_file_unique`.
    #[must_use]
    pub fn new(footer_key: AesKey) -> Self {
        Self {
            footer_key,
            footer_key_metadata: None,
            encrypt_footer: true,
            cipher_mode: CipherMode::AesGcmV1,
            aad_prefix: None,
            store_aad_prefix_in_file: false,
            aad_file_unique: random_bytes::<8>(),
            column_properties: HashMap::new(),
        }
    }

    /// Attaches opaque key metadata for the footer key (`FileCryptoMetaData.key_metadata`
    /// or `FileMetaData.footer_signing_key_metadata`).
    #[must_use]
    pub fn with_footer_key_metadata(mut self, metadata: impl Into<Box<[u8]>>) -> Self {
        self.footer_key_metadata = Some(metadata.into());
        self
    }

    /// Switches to plaintext-footer mode (`PAR1` with a 28-byte trailing AES-GCM signature).
    #[must_use]
    pub const fn with_plaintext_footer(mut self) -> Self {
        self.encrypt_footer = false;
        self
    }

    /// Controls whether the footer is encrypted (`true` -> `PARE`, `false` -> signed `PAR1`).
    #[must_use]
    pub const fn with_encrypt_footer(mut self, encrypt_footer: bool) -> Self {
        self.encrypt_footer = encrypt_footer;
        self
    }

    /// Selects the Parquet encryption cipher mode (`AesGcmV1` or `AesGcmCtrV1`).
    #[must_use]
    pub const fn with_cipher_mode(mut self, mode: CipherMode) -> Self {
        self.cipher_mode = mode;
        self
    }

    /// Sets an AAD prefix for the file.
    ///
    /// When `store_in_file` is `true`, the prefix is written to `EncryptionAlgorithm.aad_prefix`;
    /// when `false`, `supply_aad_prefix` is set to `true` and readers must supply the prefix
    /// out-of-band.
    #[must_use]
    pub fn with_aad_prefix(mut self, prefix: impl Into<Box<[u8]>>, store_in_file: bool) -> Self {
        self.aad_prefix = Some(prefix.into());
        self.store_aad_prefix_in_file = store_in_file;
        self
    }

    /// Overrides the 8-byte `aad_file_unique` nonce (primarily for deterministic testing).
    #[must_use]
    pub const fn with_aad_file_unique(mut self, aad_file_unique: [u8; 8]) -> Self {
        self.aad_file_unique = aad_file_unique;
        self
    }

    /// Returns a clone with a freshly generated random 8-byte `aad_file_unique` nonce,
    /// ensuring distinct file AADs when one configuration is reused across multiple output
    /// files.
    #[must_use]
    pub fn with_fresh_aad_file_unique(&self) -> Self {
        let mut cloned = self.clone();
        cloned.aad_file_unique = random_bytes::<8>();
        cloned
    }

    /// Encrypts the column at `dotted_path` (e.g. `"id"` or `"user.ssn"`) with `key`.
    ///
    /// Adding any column entry switches the file from uniform encryption to column-specific
    /// encryption.
    #[must_use]
    pub fn with_column_key(mut self, dotted_path: impl Into<String>, key: AesKey) -> Self {
        self.column_properties.insert(
            dotted_path.into(),
            ColumnEncryptionProperties::with_key(key),
        );
        self
    }

    /// Encrypts the column at `dotted_path` with `key` and attaches `key_metadata`.
    #[must_use]
    pub fn with_column_key_and_metadata(
        mut self,
        dotted_path: impl Into<String>,
        key: AesKey,
        key_metadata: impl Into<Box<[u8]>>,
    ) -> Self {
        self.column_properties.insert(
            dotted_path.into(),
            ColumnEncryptionProperties::with_key(key).with_key_metadata(key_metadata),
        );
        self
    }

    /// Encrypts the column at `dotted_path` using the file's footer key
    /// (`ENCRYPTION_WITH_FOOTER_KEY`) while leaving unlisted columns plaintext.
    #[must_use]
    pub fn with_column_encrypted_with_footer_key(mut self, dotted_path: impl Into<String>) -> Self {
        self.column_properties.insert(
            dotted_path.into(),
            ColumnEncryptionProperties::with_footer_key(),
        );
        self
    }

    /// The footer encryption / signing key.
    #[must_use]
    pub const fn footer_key(&self) -> &AesKey {
        &self.footer_key
    }

    /// Optional opaque footer key metadata bytes.
    #[must_use]
    pub fn footer_key_metadata(&self) -> Option<&[u8]> {
        self.footer_key_metadata.as_deref()
    }

    /// Whether the Parquet footer is encrypted (`PARE`) or plaintext-signed (`PAR1`).
    #[must_use]
    pub const fn encrypt_footer(&self) -> bool {
        self.encrypt_footer
    }

    /// Configured cipher mode (`AesGcmV1` or `AesGcmCtrV1`).
    #[must_use]
    pub const fn cipher_mode(&self) -> CipherMode {
        self.cipher_mode
    }

    /// Configured AAD prefix, if any.
    #[must_use]
    pub fn aad_prefix(&self) -> Option<&[u8]> {
        self.aad_prefix.as_deref()
    }

    /// Whether `aad_prefix` is stored inside the file metadata (`true`) or must be supplied
    /// externally by readers (`false`).
    #[must_use]
    pub const fn store_aad_prefix_in_file(&self) -> bool {
        self.store_aad_prefix_in_file
    }

    /// The 8-byte per-file `aad_file_unique` value.
    #[must_use]
    pub const fn aad_file_unique(&self) -> &[u8; 8] {
        &self.aad_file_unique
    }

    /// Computes the reusable [`FileAad`] (`aad_prefix || aad_file_unique`).
    #[must_use]
    pub fn file_aad(&self) -> FileAad {
        FileAad::new(self.aad_prefix.as_deref(), &self.aad_file_unique)
    }

    /// Returns `true` if uniform encryption is active (all columns encrypted with the footer
    /// key).
    #[must_use]
    pub fn is_uniform(&self) -> bool {
        self.column_properties.is_empty()
    }

    /// Resolves encryption settings for the column at `dotted_path`:
    /// returns `Some((key, key_metadata, uses_footer_key))` if encrypted, or `None` if this
    /// column is written in plaintext.
    #[must_use]
    pub fn column_key_for(&self, dotted_path: &str) -> Option<(&AesKey, Option<&[u8]>, bool)> {
        if self.column_properties.is_empty() {
            return Some((&self.footer_key, None, true));
        }
        let col = self.column_properties.get(dotted_path)?;
        match col.key() {
            Some(key) => Some((key, col.key_metadata(), false)),
            None => Some((&self.footer_key, None, true)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct StaticRetriever;

    impl KeyRetriever for StaticRetriever {
        fn retrieve_key(&self, key_metadata: &[u8]) -> Result<AesKey, CryptoError> {
            match key_metadata {
                b"kf" => AesKey::try_from(&b"0123456789012345"[..]),
                b"kc1" => AesKey::try_from(&b"1234567890123450"[..]),
                _ => Err(CryptoError::KeyRetrievalFailed),
            }
        }
    }

    #[test]
    fn explicit_keys_and_retriever_fallback() {
        let footer_key = AesKey::try_from(&b"0123456789012345"[..]).unwrap();
        let col_key = AesKey::try_from(&b"1234567890123450"[..]).unwrap();

        let explicit = FileDecryptionProperties::new()
            .with_footer_key(footer_key.clone())
            .with_column_key("double_field", col_key.clone())
            .with_aad_prefix(b"tester".as_slice());
        assert_eq!(explicit.resolve_footer_key(None).unwrap(), footer_key);
        assert_eq!(
            explicit.resolve_column_key("double_field", None).unwrap(),
            col_key
        );
        assert_eq!(explicit.aad_prefix(), Some(b"tester".as_slice()));
        assert_eq!(
            explicit.resolve_column_key("other", None),
            Err(CryptoError::MissingColumnKey)
        );

        let dynamic = FileDecryptionProperties::new().with_key_retriever(Arc::new(StaticRetriever));
        assert_eq!(dynamic.resolve_footer_key(Some(b"kf")).unwrap(), footer_key);
        assert_eq!(
            dynamic
                .resolve_column_key("double_field", Some(b"kc1"))
                .unwrap(),
            col_key
        );
        assert!(matches!(
            dynamic.resolve_footer_key(None),
            Err(CryptoError::MissingFooterKey)
        ));
    }
}
