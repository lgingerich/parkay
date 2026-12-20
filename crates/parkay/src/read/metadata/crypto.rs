//! Parquet Modular Encryption metadata decoding and file-level decryption context.

use crate::crypto::{AesKey, CipherMode, FileAad, FileDecryptionProperties};
use crate::errors::{CryptoError, FooterError, Structure};
use crate::read::metadata::utils::{
    duplicate_field, invalid_value, missing_field, read_list_len, read_str,
};
use crate::thrift::{CompactReader, ElementType, FieldCursor, FieldType, Seen, decode_struct};

/// Decoded `EncryptionAlgorithm` union (`AES_GCM_V1` or `AES_GCM_CTR_V1`).
#[derive(Debug, Clone)]
pub(in crate::read::metadata) struct EncryptionAlgorithmInfo {
    pub(in crate::read::metadata) cipher_mode: CipherMode,
    pub(in crate::read::metadata) aad_prefix: Option<Box<[u8]>>,
    pub(in crate::read::metadata) aad_file_unique: Box<[u8]>,
    pub(in crate::read::metadata) supply_aad_prefix: bool,
}

/// Decoded `ColumnCryptoMetaData` union on one encrypted `ColumnChunk`.
#[derive(Debug, Clone)]
pub(in crate::read::metadata) enum ColumnCryptoKeyInfo {
    /// Column is encrypted with the file's footer key (`ENCRYPTION_WITH_FOOTER_KEY`).
    FooterKey,
    /// Column is encrypted with its own column key (`ENCRYPTION_WITH_COLUMN_KEY`).
    ColumnKey {
        /// Dotted schema path joined with `.` (matching `FileDecryptionProperties::with_column_key`).
        dotted_path: String,
        /// Optional `key_metadata` passed to `KeyRetriever`.
        key_metadata: Option<Box<[u8]>>,
    },
}

/// File-level encryption context retained on [`Metadata`](super::Metadata) when an
/// encrypted file is opened via [`open_encrypted`](super::open_encrypted).
#[derive(Debug, Clone)]
pub(crate) struct FileEncryption {
    cipher_mode: CipherMode,
    file_aad: FileAad,
    properties: FileDecryptionProperties,
    footer_key_metadata: Option<Box<[u8]>>,
    footer_key: Option<AesKey>,
}

impl FileEncryption {
    /// Resolves `FileAad` (enforcing `supply_aad_prefix` and stored/supplied prefix
    /// agreement) and optionally resolves the footer key immediately.
    pub(in crate::read::metadata) fn from_algorithm(
        algo: &EncryptionAlgorithmInfo,
        footer_key_metadata: Option<Box<[u8]>>,
        properties: &FileDecryptionProperties,
        need_footer_key: bool,
    ) -> Result<Self, CryptoError> {
        let supplied = properties.aad_prefix();
        if algo.supply_aad_prefix && supplied.is_none() {
            return Err(CryptoError::MissingAadPrefix);
        }
        if let (Some(stored), Some(caller)) = (algo.aad_prefix.as_deref(), supplied)
            && stored != caller
        {
            return Err(CryptoError::AadPrefixMismatch);
        }
        let effective_prefix = supplied.or(algo.aad_prefix.as_deref());
        let file_aad = FileAad::new(effective_prefix, &algo.aad_file_unique);
        let footer_key = if need_footer_key {
            Some(properties.resolve_footer_key(footer_key_metadata.as_deref())?)
        } else {
            None
        };
        Ok(Self {
            cipher_mode: algo.cipher_mode,
            file_aad,
            properties: properties.clone(),
            footer_key_metadata,
            footer_key,
        })
    }

    /// Returns the file's [`CipherMode`] (`AesGcmV1` or `AesGcmCtrV1`).
    #[must_use]
    pub(crate) const fn cipher_mode(&self) -> CipherMode {
        self.cipher_mode
    }

    /// Returns the file's resolved [`FileAad`].
    #[must_use]
    pub(crate) const fn file_aad(&self) -> &FileAad {
        &self.file_aad
    }

    /// Returns the resolved footer key, resolving it lazily if needed.
    pub(crate) fn footer_key(&self) -> Result<AesKey, CryptoError> {
        if let Some(ref key) = self.footer_key {
            return Ok(key.clone());
        }
        self.properties
            .resolve_footer_key(self.footer_key_metadata.as_deref())
    }

    /// Resolves the [`AesKey`] for a column chunk described by `info`.
    pub(in crate::read::metadata) fn resolve_column_key(
        &self,
        info: &ColumnCryptoKeyInfo,
    ) -> Result<AesKey, CryptoError> {
        match info {
            ColumnCryptoKeyInfo::FooterKey => self.footer_key(),
            ColumnCryptoKeyInfo::ColumnKey {
                dotted_path,
                key_metadata,
            } => self
                .properties
                .resolve_column_key(dotted_path, key_metadata.as_deref()),
        }
    }
}

/// Decodes `FileCryptoMetaData` from the start of a `PARE` footer.
pub(in crate::read::metadata) fn file_crypto_metadata_decode(
    reader: &mut CompactReader<'_>,
) -> Result<(EncryptionAlgorithmInfo, Option<Box<[u8]>>), FooterError> {
    const STRUCTURE: Structure = Structure::FileCryptoMetaData;
    let mut algorithm = None;
    let mut key_metadata = None;
    let mut seen = Seen::new();
    decode_struct!(
        reader,
        seen,
        |field, off| duplicate_field(STRUCTURE, field, off),
        {
            1: FieldType::Struct => algorithm = Some(encryption_algorithm_decode(reader)?),
            2: FieldType::Binary => key_metadata = Some(Box::from(reader.read_binary()?)),
        }
    );
    seen.require(&[1], |field| missing_field(STRUCTURE, field))?;
    let Some(algo) = algorithm else {
        return Err(missing_field(STRUCTURE, 1));
    };
    Ok((algo, key_metadata))
}

/// Decodes an `EncryptionAlgorithm` union (`1: AES_GCM_V1`, `2: AES_GCM_CTR_V1`).
pub(in crate::read::metadata) fn encryption_algorithm_decode(
    reader: &mut CompactReader<'_>,
) -> Result<EncryptionAlgorithmInfo, FooterError> {
    const STRUCTURE: Structure = Structure::EncryptionAlgorithm;
    let union_offset = reader.offset();
    let mut cursor = FieldCursor::default();
    let Some(member) = cursor.next(reader)? else {
        return Err(invalid_value(STRUCTURE, 1, union_offset));
    };
    let cipher_mode = match (member.id(), member.field_type()) {
        (1, FieldType::Struct) => CipherMode::AesGcmV1,
        (2, FieldType::Struct) => CipherMode::AesGcmCtrV1,
        _ => return Err(invalid_value(STRUCTURE, 1, union_offset)),
    };
    let info = aes_gcm_algo_fields_decode(reader, cipher_mode)?;
    if cursor.next(reader)?.is_some() {
        return Err(invalid_value(STRUCTURE, 1, union_offset));
    }
    Ok(info)
}

/// Decodes the identical field set shared by `AesGcmV1` and `AesGcmCtrV1`.
fn aes_gcm_algo_fields_decode(
    reader: &mut CompactReader<'_>,
    cipher_mode: CipherMode,
) -> Result<EncryptionAlgorithmInfo, FooterError> {
    const STRUCTURE: Structure = Structure::EncryptionAlgorithm;
    let mut aad_prefix = None;
    let mut aad_file_unique = Box::<[u8]>::default();
    let mut supply_aad_prefix = false;
    let mut seen = Seen::new();
    decode_struct!(
        reader,
        seen,
        |field, off| duplicate_field(STRUCTURE, field, off),
        {
            1: FieldType::Binary => aad_prefix = Some(Box::from(reader.read_binary()?)),
            2: FieldType::Binary => aad_file_unique = Box::from(reader.read_binary()?),
            3: FieldType::Bool(v) => supply_aad_prefix = v,
        }
    );
    Ok(EncryptionAlgorithmInfo {
        cipher_mode,
        aad_prefix,
        aad_file_unique,
        supply_aad_prefix,
    })
}

/// Decodes a `ColumnCryptoMetaData` union (`1: ENCRYPTION_WITH_FOOTER_KEY`,
/// `2: ENCRYPTION_WITH_COLUMN_KEY`).
pub(in crate::read::metadata) fn column_crypto_metadata_decode(
    reader: &mut CompactReader<'_>,
) -> Result<ColumnCryptoKeyInfo, FooterError> {
    const STRUCTURE: Structure = Structure::ColumnCryptoMetaData;
    let union_offset = reader.offset();
    let mut cursor = FieldCursor::default();
    let Some(member) = cursor.next(reader)? else {
        return Err(invalid_value(STRUCTURE, 1, union_offset));
    };
    let info = match (member.id(), member.field_type()) {
        (1, FieldType::Struct) => {
            reader.skip(ElementType::Struct)?;
            ColumnCryptoKeyInfo::FooterKey
        }
        (2, FieldType::Struct) => encryption_with_column_key_decode(reader)?,
        _ => return Err(invalid_value(STRUCTURE, 1, union_offset)),
    };
    if cursor.next(reader)?.is_some() {
        return Err(invalid_value(STRUCTURE, 1, union_offset));
    }
    Ok(info)
}

/// Decodes `EncryptionWithColumnKey { 1: required list<string> path_in_schema, 2: optional binary key_metadata }`.
fn encryption_with_column_key_decode(
    reader: &mut CompactReader<'_>,
) -> Result<ColumnCryptoKeyInfo, FooterError> {
    const STRUCTURE: Structure = Structure::ColumnCryptoMetaData;
    let mut dotted_path = String::new();
    let mut key_metadata = None;
    let mut seen = Seen::new();
    decode_struct!(
        reader,
        seen,
        |field, off| duplicate_field(STRUCTURE, field, off),
        {
            1: FieldType::List => {
                let count = read_list_len(reader, ElementType::Binary, STRUCTURE, 1)?;
                for i in 0..count {
                    if i > 0 {
                        dotted_path.push('.');
                    }
                    dotted_path.push_str(read_str(reader, STRUCTURE, 1)?);
                }
            },
            2: FieldType::Binary => key_metadata = Some(Box::from(reader.read_binary()?)),
        }
    );
    seen.require(&[1], |field| missing_field(STRUCTURE, field))?;
    Ok(ColumnCryptoKeyInfo::ColumnKey {
        dotted_path,
        key_metadata,
    })
}
