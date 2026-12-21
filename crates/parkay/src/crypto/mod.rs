//! Parquet Modular Encryption primitives (Layer 1, behind the `encryption` feature).
//!
//! Provides AES-GCM-V1 and AES-GCM-CTR-V1 decryption and encryption across 128-, 192-, and
//! 256-bit keys, Parquet AAD construction, plaintext-footer signing and verification, and
//! caller-supplied [`FileDecryptionProperties`] / [`FileEncryptionProperties`]. Imports
//! nothing above Layer 0.

mod aad;
mod cipher;
mod column;
mod properties;

pub use aad::{FileAad, ModuleType};
pub use cipher::{
    AesKey, CipherMode, NONCE_SIZE, PLAINTEXT_FOOTER_SIGNATURE_SIZE, SIZE_PREFIX_LEN, TAG_SIZE,
    decrypt_ctr_framed, decrypt_gcm_framed, decrypt_gcm_raw, encrypt_gcm_framed, random_bytes,
    sign_plaintext_footer, verify_plaintext_footer_signature,
};
pub use column::{ColumnDecryptor, ColumnEncryptor, GCM_FRAME_OVERHEAD, PageAad};
pub use properties::{FileDecryptionProperties, FileEncryptionProperties, KeyRetriever};

pub use crate::errors::CryptoError;
