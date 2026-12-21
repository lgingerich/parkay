//! Per-column-chunk decryption context for pages, page indexes, and Bloom filters.

use std::sync::Arc;

use super::aad::{FileAad, ModuleType};
use super::cipher::{
    AesCtrCipher, AesGcmCipher, AesKey, CipherMode, NONCE_SIZE, SIZE_PREFIX_LEN, TAG_SIZE,
};
use crate::errors::CryptoError;

/// AES-GCM per-module framing overhead in bytes (`4`-byte length prefix + `12`-byte nonce
/// + `16`-byte authentication tag).
pub const GCM_FRAME_OVERHEAD: usize = SIZE_PREFIX_LEN + NONCE_SIZE + TAG_SIZE;

/// Identifies whether an encrypted page module is a dictionary page or a data page with
/// its 0-based data-page ordinal inside the column chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageAad {
    /// Dictionary page (no page ordinal in AAD).
    Dictionary,
    /// Data page at zero-based `ordinal` (`0..=i16::MAX`).
    Data {
        /// Zero-based data-page ordinal within the column chunk.
        ordinal: i16,
    },
}

/// Pre-expanded cipher schedule(s) for one column chunk, stored behind [`Arc`] inside
/// [`ColumnDecryptor`] so stack structs stay compact and clones avoid re-expanding keys.
#[derive(Debug)]
struct ColumnCiphers {
    gcm: AesGcmCipher,
    ctr: Option<Box<AesCtrCipher>>,
}

/// Decryption context for one encrypted column chunk in a Parquet file.
///
/// Obtained from [`Metadata::column_decryptor`](crate::read::metadata::Metadata::column_decryptor)
/// and passed to [`ColumnReader::begin_encrypted`](crate::read::column::ColumnReader::begin_encrypted)
/// and the encrypted decoders in [`crate::index`].
#[derive(Debug, Clone)]
pub struct ColumnDecryptor {
    ciphers: Arc<ColumnCiphers>,
    cipher_mode: CipherMode,
    file_aad: FileAad,
    row_group_ordinal: i16,
    column_ordinal: i16,
}

impl ColumnDecryptor {
    /// Creates a decryption context for one column chunk, expanding the AES key schedule
    /// and GHASH table once for reuse across all page headers and bodies in the chunk.
    #[must_use]
    pub fn new(
        key: AesKey,
        cipher_mode: CipherMode,
        file_aad: FileAad,
        row_group_ordinal: i16,
        column_ordinal: i16,
    ) -> Self {
        let ctr = match cipher_mode {
            CipherMode::AesGcmV1 => None,
            CipherMode::AesGcmCtrV1 => Some(Box::new(AesCtrCipher::new(&key))),
        };
        let gcm = AesGcmCipher::from(key);
        Self {
            ciphers: Arc::new(ColumnCiphers { gcm, ctr }),
            cipher_mode,
            file_aad,
            row_group_ordinal,
            column_ordinal,
        }
    }

    /// Returns the cipher mode (`AesGcmV1` or `AesGcmCtrV1`).
    #[must_use]
    pub const fn cipher_mode(&self) -> CipherMode {
        self.cipher_mode
    }

    /// Returns the per-page encryption framing overhead in bytes (`32` for `AES_GCM_V1`,
    /// `16` for `AES_GCM_CTR_V1`).
    #[must_use]
    pub const fn body_overhead(&self) -> u32 {
        let overhead = match self.cipher_mode {
            CipherMode::AesGcmV1 => SIZE_PREFIX_LEN + NONCE_SIZE + TAG_SIZE,
            CipherMode::AesGcmCtrV1 => SIZE_PREFIX_LEN + NONCE_SIZE,
        };
        overhead as u32
    }

    /// Decrypts a length-prefixed AES-GCM `PageHeader` at the start of `input` into `out`,
    /// returning the total bytes consumed from `input`.
    ///
    /// # Errors
    ///
    /// Returns [`CryptoError`] if the frame is truncated or authentication fails.
    pub fn decrypt_page_header(
        &self,
        page: PageAad,
        input: &[u8],
        aad_buf: &mut Vec<u8>,
        out: &mut Vec<u8>,
    ) -> Result<usize, CryptoError> {
        match page {
            PageAad::Dictionary => {
                self.file_aad.write_column_module_aad(
                    ModuleType::DictionaryPageHeader,
                    self.row_group_ordinal,
                    self.column_ordinal,
                    aad_buf,
                );
            }
            PageAad::Data { ordinal } => {
                self.file_aad.write_data_page_aad(
                    ModuleType::DataPageHeader,
                    self.row_group_ordinal,
                    self.column_ordinal,
                    ordinal,
                    aad_buf,
                );
            }
        }
        self.ciphers.gcm.decrypt_framed(aad_buf, input, out)
    }

    /// Decrypts a length-prefixed page payload (GCM under `AesGcmV1`, CTR under
    /// `AesGcmCtrV1`) into `out`, verifying that the frame spans all of `input`.
    ///
    /// # Errors
    ///
    /// Returns [`CryptoError`] if the frame is truncated, does not match `input.len()`,
    /// or authentication fails.
    pub fn decrypt_page_body(
        &self,
        page: PageAad,
        input: &[u8],
        aad_buf: &mut Vec<u8>,
        out: &mut Vec<u8>,
    ) -> Result<(), CryptoError> {
        let consumed = if let Some(ctr) = self.ciphers.ctr.as_deref() {
            ctr.decrypt_framed(input, out)?
        } else {
            match page {
                PageAad::Dictionary => {
                    self.file_aad.write_column_module_aad(
                        ModuleType::DictionaryPage,
                        self.row_group_ordinal,
                        self.column_ordinal,
                        aad_buf,
                    );
                }
                PageAad::Data { ordinal } => {
                    self.file_aad.write_data_page_aad(
                        ModuleType::DataPage,
                        self.row_group_ordinal,
                        self.column_ordinal,
                        ordinal,
                        aad_buf,
                    );
                }
            }
            self.ciphers.gcm.decrypt_framed(aad_buf, input, out)?
        };
        if consumed != input.len() {
            return Err(CryptoError::FrameLengthMismatch);
        }
        Ok(())
    }

    /// Decrypts a length-prefixed AES-GCM `ColumnIndex` payload into `out`, verifying
    /// that the frame spans all of `input`.
    ///
    /// # Errors
    ///
    /// Returns [`CryptoError`] if the frame is truncated, does not match `input.len()`,
    /// or authentication fails.
    pub fn decrypt_column_index(
        &self,
        input: &[u8],
        aad_buf: &mut Vec<u8>,
        out: &mut Vec<u8>,
    ) -> Result<(), CryptoError> {
        self.decrypt_exact_column_module(ModuleType::ColumnIndex, input, aad_buf, out)
    }

    /// Decrypts a length-prefixed AES-GCM `OffsetIndex` payload into `out`, verifying
    /// that the frame spans all of `input`.
    ///
    /// # Errors
    ///
    /// Returns [`CryptoError`] if the frame is truncated, does not match `input.len()`,
    /// or authentication fails.
    pub fn decrypt_offset_index(
        &self,
        input: &[u8],
        aad_buf: &mut Vec<u8>,
        out: &mut Vec<u8>,
    ) -> Result<(), CryptoError> {
        self.decrypt_exact_column_module(ModuleType::OffsetIndex, input, aad_buf, out)
    }

    /// Decrypts a length-prefixed AES-GCM `BloomFilterHeader` at the start of `input` into
    /// `out`, returning the total bytes consumed from `input`.
    ///
    /// # Errors
    ///
    /// Returns [`CryptoError`] if the frame is truncated or authentication fails.
    pub fn decrypt_bloom_filter_header(
        &self,
        input: &[u8],
        aad_buf: &mut Vec<u8>,
        out: &mut Vec<u8>,
    ) -> Result<usize, CryptoError> {
        self.decrypt_column_module(ModuleType::BloomFilterHeader, input, aad_buf, out)
    }

    /// Decrypts a length-prefixed AES-GCM Bloom filter bitset payload into `out`,
    /// verifying that the frame spans all of `input`.
    ///
    /// # Errors
    ///
    /// Returns [`CryptoError`] if the frame is truncated, does not match `input.len()`,
    /// or authentication fails.
    pub fn decrypt_bloom_filter_bitset(
        &self,
        input: &[u8],
        aad_buf: &mut Vec<u8>,
        out: &mut Vec<u8>,
    ) -> Result<(), CryptoError> {
        self.decrypt_exact_column_module(ModuleType::BloomFilterBitset, input, aad_buf, out)
    }

    fn decrypt_exact_column_module(
        &self,
        module_type: ModuleType,
        input: &[u8],
        aad_buf: &mut Vec<u8>,
        out: &mut Vec<u8>,
    ) -> Result<(), CryptoError> {
        let consumed = self.decrypt_column_module(module_type, input, aad_buf, out)?;
        if consumed != input.len() {
            return Err(CryptoError::FrameLengthMismatch);
        }
        Ok(())
    }

    fn decrypt_column_module(
        &self,
        module_type: ModuleType,
        input: &[u8],
        aad_buf: &mut Vec<u8>,
        out: &mut Vec<u8>,
    ) -> Result<usize, CryptoError> {
        self.file_aad.write_column_module_aad(
            module_type,
            self.row_group_ordinal,
            self.column_ordinal,
            aad_buf,
        );
        self.ciphers.gcm.decrypt_framed(aad_buf, input, out)
    }
}

/// Encryption context for one encrypted column chunk in a Parquet file.
///
/// Mirrors [`ColumnDecryptor`]: pre-expands the AES key schedule once per column chunk so
/// page headers, page bodies, column metadata, page indexes, and Bloom filters encrypt with
/// zero per-page key-schedule work.
#[derive(Debug, Clone)]
pub struct ColumnEncryptor {
    ciphers: Arc<ColumnCiphers>,
    cipher_mode: CipherMode,
    file_aad: FileAad,
    row_group_ordinal: i16,
    column_ordinal: i16,
}

impl ColumnEncryptor {
    /// Creates an encryption context for `(row_group_ordinal, column_ordinal)`.
    #[must_use]
    pub fn new(
        key: AesKey,
        cipher_mode: CipherMode,
        file_aad: FileAad,
        row_group_ordinal: i16,
        column_ordinal: i16,
    ) -> Self {
        let ctr = match cipher_mode {
            CipherMode::AesGcmV1 => None,
            CipherMode::AesGcmCtrV1 => Some(Box::new(AesCtrCipher::new(&key))),
        };
        let gcm = AesGcmCipher::from(key);
        Self {
            ciphers: Arc::new(ColumnCiphers { gcm, ctr }),
            cipher_mode,
            file_aad,
            row_group_ordinal,
            column_ordinal,
        }
    }

    /// Returns the cipher mode (`AesGcmV1` or `AesGcmCtrV1`).
    #[must_use]
    pub const fn cipher_mode(&self) -> CipherMode {
        self.cipher_mode
    }

    /// Appends an AES-GCM length-prefixed encrypted `PageHeader` frame to `out`.
    ///
    /// # Errors
    ///
    /// Returns [`CryptoError`] if the framed header exceeds `u32::MAX` or encryption fails.
    pub fn encrypt_page_header_append(
        &self,
        page: PageAad,
        plaintext_header: &[u8],
        aad_buf: &mut Vec<u8>,
        out: &mut Vec<u8>,
    ) -> Result<(), CryptoError> {
        match page {
            PageAad::Dictionary => {
                self.file_aad.write_column_module_aad(
                    ModuleType::DictionaryPageHeader,
                    self.row_group_ordinal,
                    self.column_ordinal,
                    aad_buf,
                );
            }
            PageAad::Data { ordinal } => {
                self.file_aad.write_data_page_aad(
                    ModuleType::DataPageHeader,
                    self.row_group_ordinal,
                    self.column_ordinal,
                    ordinal,
                    aad_buf,
                );
            }
        }
        self.ciphers
            .gcm
            .encrypt_framed_append(aad_buf, plaintext_header, out)
    }

    /// Encrypts `plaintext_body` into `out` (clearing `out` first) as a length-prefixed
    /// AES-GCM (`AesGcmV1`) or AES-CTR (`AesGcmCtrV1`) frame.
    ///
    /// # Errors
    ///
    /// Returns [`CryptoError`] if the framed payload exceeds `u32::MAX` or encryption fails.
    pub fn encrypt_page_body(
        &self,
        page: PageAad,
        plaintext_body: &[u8],
        aad_buf: &mut Vec<u8>,
        out: &mut Vec<u8>,
    ) -> Result<(), CryptoError> {
        out.clear();
        if let Some(ctr) = self.ciphers.ctr.as_deref() {
            return ctr.encrypt_framed_append(plaintext_body, out);
        }
        match page {
            PageAad::Dictionary => {
                self.file_aad.write_column_module_aad(
                    ModuleType::DictionaryPage,
                    self.row_group_ordinal,
                    self.column_ordinal,
                    aad_buf,
                );
            }
            PageAad::Data { ordinal } => {
                self.file_aad.write_data_page_aad(
                    ModuleType::DataPage,
                    self.row_group_ordinal,
                    self.column_ordinal,
                    ordinal,
                    aad_buf,
                );
            }
        }
        self.ciphers
            .gcm
            .encrypt_framed_append(aad_buf, plaintext_body, out)
    }

    /// Encrypts a Thrift-encoded `ColumnMetaData` module into `out` (clearing `out`).
    ///
    /// # Errors
    ///
    /// Returns [`CryptoError`] if encryption fails.
    pub fn encrypt_column_metadata(
        &self,
        plaintext: &[u8],
        aad_buf: &mut Vec<u8>,
        out: &mut Vec<u8>,
    ) -> Result<(), CryptoError> {
        out.clear();
        self.encrypt_column_module_append(ModuleType::ColumnMetaData, plaintext, aad_buf, out)
    }

    /// Encrypts a Thrift-encoded `ColumnIndex` module and appends it to `out`.
    ///
    /// # Errors
    ///
    /// Returns [`CryptoError`] if encryption fails.
    pub fn encrypt_column_index_append(
        &self,
        plaintext: &[u8],
        aad_buf: &mut Vec<u8>,
        out: &mut Vec<u8>,
    ) -> Result<(), CryptoError> {
        self.encrypt_column_module_append(ModuleType::ColumnIndex, plaintext, aad_buf, out)
    }

    /// Encrypts a Thrift-encoded `OffsetIndex` module and appends it to `out`.
    ///
    /// # Errors
    ///
    /// Returns [`CryptoError`] if encryption fails.
    pub fn encrypt_offset_index_append(
        &self,
        plaintext: &[u8],
        aad_buf: &mut Vec<u8>,
        out: &mut Vec<u8>,
    ) -> Result<(), CryptoError> {
        self.encrypt_column_module_append(ModuleType::OffsetIndex, plaintext, aad_buf, out)
    }

    /// Encrypts a Thrift-encoded `BloomFilterHeader` module and appends it to `out`.
    ///
    /// # Errors
    ///
    /// Returns [`CryptoError`] if encryption fails.
    pub fn encrypt_bloom_filter_header_append(
        &self,
        plaintext: &[u8],
        aad_buf: &mut Vec<u8>,
        out: &mut Vec<u8>,
    ) -> Result<(), CryptoError> {
        self.encrypt_column_module_append(ModuleType::BloomFilterHeader, plaintext, aad_buf, out)
    }

    /// Encrypts a Bloom filter bitset payload and appends it to `out`.
    ///
    /// # Errors
    ///
    /// Returns [`CryptoError`] if encryption fails.
    pub fn encrypt_bloom_filter_bitset_append(
        &self,
        plaintext: &[u8],
        aad_buf: &mut Vec<u8>,
        out: &mut Vec<u8>,
    ) -> Result<(), CryptoError> {
        self.encrypt_column_module_append(ModuleType::BloomFilterBitset, plaintext, aad_buf, out)
    }

    fn encrypt_column_module_append(
        &self,
        module_type: ModuleType,
        plaintext: &[u8],
        aad_buf: &mut Vec<u8>,
        out: &mut Vec<u8>,
    ) -> Result<(), CryptoError> {
        self.file_aad.write_column_module_aad(
            module_type,
            self.row_group_ordinal,
            self.column_ordinal,
            aad_buf,
        );
        self.ciphers
            .gcm
            .encrypt_framed_append(aad_buf, plaintext, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn column_decryptor_stays_compact_and_redacts_debug() {
        // Pre-expanded cipher schedules live behind `Arc` so `Option<ColumnDecryptor>`
        // does not bloat `ColumnReader` on the stack.
        assert!(size_of::<ColumnDecryptor>() <= 64);

        let key = AesKey::try_from(&b"0123456789012345"[..]).unwrap();
        let dec = ColumnDecryptor::new(
            key,
            CipherMode::AesGcmCtrV1,
            FileAad::new(Some(b"prefix"), b"unique"),
            0,
            0,
        );
        let dbg = format!("{dec:?}");
        assert!(dbg.contains("REDACTED"));
        assert!(!dbg.contains("0123"));
    }
}
