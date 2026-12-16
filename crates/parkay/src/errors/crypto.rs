//! Errors for Parquet Modular Encryption decryption and key resolution.

use thiserror::Error;

/// Errors returned while decrypting or verifying Parquet Modular Encryption modules.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum CryptoError {
    /// An AES key did not have a valid Parquet key length (16, 24, or 32 bytes).
    #[error("invalid AES key length {len} (expected 16, 24, or 32 bytes)")]
    InvalidKeyLength {
        /// The rejected key length in bytes.
        len: usize,
    },
    /// Encrypted module framing is truncated or its declared length exceeds the input.
    #[error("truncated encrypted payload: expected at least {needed} bytes, found {available}")]
    TruncatedPayload {
        /// Minimum bytes required.
        needed: usize,
        /// Bytes actually available.
        available: usize,
    },
    /// AES-GCM authentication tag verification failed (wrong key, wrong AAD, or tampered bytes).
    #[error("AES-GCM authentication failed (wrong key, AAD, or corrupted ciphertext)")]
    AuthenticationFailed,
    /// Footer decryption or plaintext-footer signature verification required a footer key,
    /// and none was provided or resolved.
    #[error("missing footer decryption key")]
    MissingFooterKey,
    /// Column decryption required a key for the column, and none was provided or resolved.
    #[error("missing column decryption key for `{column}`")]
    MissingColumnKey {
        /// Dotted column path in the Parquet schema.
        column: String,
    },
    /// The file requires a caller-supplied AAD prefix (`supply_aad_prefix = true`), and
    /// none was provided.
    #[error("file requires a caller-supplied AAD prefix")]
    MissingAadPrefix,
    /// A caller-supplied AAD prefix did not match the prefix stored in the file.
    #[error("AAD prefix mismatch")]
    AadPrefixMismatch,
    /// A caller-supplied key retriever failed to resolve a key from `key_metadata`.
    #[error("key retrieval failed: {message}")]
    KeyRetrieval {
        /// Human-readable error message from the key retriever.
        message: String,
    },
}
