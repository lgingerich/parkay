//! Per-column-chunk decryption context for pages, page indexes, and Bloom filters.

use super::aad::{FileAad, ModuleType};
use super::cipher::{
    AesKey, CipherMode, NONCE_SIZE, SIZE_PREFIX_LEN, TAG_SIZE, decrypt_ctr_framed,
    decrypt_gcm_framed,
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

/// Decryption context for one encrypted column chunk in a Parquet file.
///
/// Obtained from [`Metadata::column_decryptor`](crate::metadata::Metadata::column_decryptor)
/// and passed to [`ColumnReader::begin_encrypted`](crate::column::ColumnReader::begin_encrypted)
/// and the encrypted decoders in [`crate::pruning`].
#[derive(Debug, Clone)]
pub struct ColumnDecryptor {
    key: AesKey,
    cipher_mode: CipherMode,
    file_aad: FileAad,
    row_group_ordinal: i16,
    column_ordinal: i16,
}

impl ColumnDecryptor {
    /// Creates a decryption context for one column chunk.
    #[must_use]
    pub const fn new(
        key: AesKey,
        cipher_mode: CipherMode,
        file_aad: FileAad,
        row_group_ordinal: i16,
        column_ordinal: i16,
    ) -> Self {
        Self {
            key,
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
        decrypt_gcm_framed(&self.key, aad_buf, input, out)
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
        let consumed = match self.cipher_mode {
            CipherMode::AesGcmV1 => {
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
                decrypt_gcm_framed(&self.key, aad_buf, input, out)?
            }
            CipherMode::AesGcmCtrV1 => decrypt_ctr_framed(&self.key, input, out)?,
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
        decrypt_gcm_framed(&self.key, aad_buf, input, out)
    }
}
