//! Caller-supplied decryption properties and key retriever trait for Parquet Modular
//! Encryption.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use super::cipher::AesKey;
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
        Err(CryptoError::MissingColumnKey {
            column: column_path.to_owned(),
        })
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
                _ => Err(CryptoError::KeyRetrieval {
                    message: "unknown key id".to_owned(),
                }),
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
        assert!(matches!(
            explicit.resolve_column_key("other", None),
            Err(CryptoError::MissingColumnKey { .. })
        ));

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
