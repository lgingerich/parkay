//! Opening a file: from the bytes at its end to its [`Metadata`].

#[cfg(feature = "encryption")]
use super::crypto::{FileEncryption, file_crypto_metadata_decode};
use super::file::Metadata;
use super::schema::Schema;
use super::wire::file_metadata;
#[cfg(feature = "encryption")]
use crate::crypto::{
    FileDecryptionProperties, PLAINTEXT_FOOTER_SIGNATURE_SIZE, decrypt_gcm_framed,
    verify_plaintext_footer_signature,
};
#[cfg(feature = "encryption")]
use crate::errors::CryptoError;
use crate::errors::OpenError;
use crate::limits::Limits;
#[cfg(feature = "encryption")]
use crate::thrift::CompactReader;

/// The bytes every Parquet file ends with: the footer's length, then the magic.
const TRAILER_SIZE: u64 = 8;
/// The magic of a file whose footer is not encrypted.
const MAGIC: [u8; 4] = *b"PAR1";
/// The magic of a file whose footer is encrypted.
const MAGIC_ENCRYPTED_FOOTER: [u8; 4] = *b"PARE";

/// What [`open`] found.
#[derive(Debug)]
pub enum Opened {
    /// The tail held the whole footer.
    File {
        /// The file's metadata.
        metadata: Metadata,
        /// The file's schema. `None` when the footer began with the bytes of the schema
        /// passed to [`open`], which is then this file's schema too.
        schema: Option<Schema>,
    },
    /// The tail does not hold the whole footer. Fetch the bytes of the file from
    /// `start` up to, but not including, `end`, and call [`open`] again with them in
    /// front of the tail. Nothing is kept from this call.
    MissingBytes {
        /// Offset in the file of the first byte needed.
        start: u64,
        /// Offset in the file of the first byte already supplied.
        end: u64,
    },
}

/// Opens a file from the bytes at its end.
///
/// `tail` is any number of bytes from the end of the file, and `file_size` is the
/// size of the whole file, which places the tail and bounds every offset the footer
/// holds. Opening performs no I/O and keeps nothing between calls. It copies the footer
/// out of `tail`, so the caller can reuse the buffer.
///
/// `schema_shared` is the schema of an earlier file from the same dataset. If this
/// file's footer begins with the bytes that schema was decoded from, the schema is not
/// decoded again.
///
/// How long a tail to read is the caller's guess: a footer's length is known only from
/// the last eight bytes of its file. Nothing here fixes that guess.
///
/// Opening reads what belongs to the file as a whole and records where each column
/// chunk's metadata begins. It does not decode the column chunks, so a file can open
/// and a column chunk still fail when [`Metadata::extract`] decodes it.
///
/// # Errors
///
/// Returns an error if the tail and size cannot belong to a Parquet file, if the footer
/// exceeds a limit, is encrypted, or is malformed outside its column chunks.
pub fn open(
    tail: &[u8],
    file_size: u64,
    limits: &Limits,
    schema_shared: Option<&Schema>,
) -> Result<Opened, OpenError> {
    let tail_size = tail.len() as u64;
    if tail_size > file_size {
        return Err(OpenError::TailLongerThanFile {
            tail_size,
            file_size,
        });
    }
    if file_size < TRAILER_SIZE {
        return Err(OpenError::FileTooSmall { file_size });
    }
    let Some((before_trailer, trailer)) = tail.split_last_chunk::<8>() else {
        return Ok(Opened::MissingBytes {
            start: file_size - TRAILER_SIZE,
            end: file_size - tail_size,
        });
    };
    let footer_size = trailer_check(*trailer, file_size, *limits)?;
    let footer_and_trailer_size = u64::from(footer_size) + TRAILER_SIZE;
    let footer_offset = file_size - footer_and_trailer_size;
    let Some(footer_start) = before_trailer.len().checked_sub(footer_size as usize) else {
        return Ok(Opened::MissingBytes {
            start: footer_offset,
            end: file_size - tail_size,
        });
    };
    let footer = &before_trailer[footer_start..];
    match file_metadata::decode(footer, *limits, schema_shared) {
        Ok(mut decoded) => Ok(Opened::File {
            schema: decoded.schema.take(),
            metadata: Metadata::new(footer, decoded, file_size, footer_offset),
        }),
        Err(source) => Err(OpenError::Footer {
            footer_offset,
            source,
        }),
    }
}

/// Opens a Parquet file that may use Parquet Modular Encryption (encrypted footer `PARE`
/// or plaintext footer `PAR1` with encrypted columns), decrypting or verifying the footer
/// with `decryption`.
///
/// Unencrypted `PAR1` files also open cleanly through this function.
///
/// # Errors
///
/// Returns an error if the tail and size cannot belong to a Parquet file, if the footer
/// exceeds a limit or is malformed, or if decryption, AAD verification, or plaintext-footer
/// signature verification fails.
#[cfg(feature = "encryption")]
pub fn open_encrypted(
    tail: &[u8],
    file_size: u64,
    limits: &Limits,
    schema_shared: Option<&Schema>,
    decryption: &FileDecryptionProperties,
) -> Result<Opened, OpenError> {
    let tail_size = tail.len() as u64;
    if tail_size > file_size {
        return Err(OpenError::TailLongerThanFile {
            tail_size,
            file_size,
        });
    }
    if file_size < TRAILER_SIZE {
        return Err(OpenError::FileTooSmall { file_size });
    }
    let Some((before_trailer, trailer)) = tail.split_last_chunk::<8>() else {
        return Ok(Opened::MissingBytes {
            start: file_size - TRAILER_SIZE,
            end: file_size - tail_size,
        });
    };
    let (footer_size, is_encrypted_footer) =
        trailer_check_with_mode(*trailer, file_size, *limits, true)?;
    let footer_and_trailer_size = u64::from(footer_size) + TRAILER_SIZE;
    let footer_offset = file_size - footer_and_trailer_size;
    let Some(footer_start) = before_trailer.len().checked_sub(footer_size as usize) else {
        return Ok(Opened::MissingBytes {
            start: footer_offset,
            end: file_size - tail_size,
        });
    };
    let footer = &before_trailer[footer_start..];
    if is_encrypted_footer {
        open_pare_footer(
            footer,
            file_size,
            footer_offset,
            *limits,
            schema_shared,
            decryption,
        )
    } else {
        open_par1_encrypted(
            footer,
            file_size,
            footer_offset,
            *limits,
            schema_shared,
            decryption,
        )
    }
}

#[cfg(feature = "encryption")]
fn open_pare_footer(
    footer: &[u8],
    file_size: u64,
    footer_offset: u64,
    limits: Limits,
    schema_shared: Option<&Schema>,
    decryption: &FileDecryptionProperties,
) -> Result<Opened, OpenError> {
    let mut reader = CompactReader::new(footer, 0);
    let (algo, key_metadata) =
        file_crypto_metadata_decode(&mut reader).map_err(|source| OpenError::Footer {
            footer_offset,
            source,
        })?;
    let file_encryption = FileEncryption::from_algorithm(&algo, key_metadata, decryption, true)?;
    let footer_key = file_encryption.footer_key()?;
    let mut footer_aad = Vec::new();
    file_encryption.file_aad().write_footer_aad(&mut footer_aad);
    let encrypted_fmd = &footer[reader.position()..];
    let mut decrypted_fmd = Vec::new();
    decrypt_gcm_framed(&footer_key, &footer_aad, encrypted_fmd, &mut decrypted_fmd)?;
    match file_metadata::decode_allowing_encryption(&decrypted_fmd, limits, schema_shared) {
        Ok(mut decoded) => Ok(Opened::File {
            schema: decoded.schema.take(),
            metadata: Metadata::new(&decrypted_fmd, decoded, file_size, footer_offset)
                .with_encryption(Some(file_encryption)),
        }),
        Err(source) => Err(OpenError::Footer {
            footer_offset,
            source,
        }),
    }
}

#[cfg(feature = "encryption")]
fn open_par1_encrypted(
    footer: &[u8],
    file_size: u64,
    footer_offset: u64,
    limits: Limits,
    schema_shared: Option<&Schema>,
    decryption: &FileDecryptionProperties,
) -> Result<Opened, OpenError> {
    let mut decoded = file_metadata::decode_allowing_encryption(footer, limits, schema_shared)
        .map_err(|source| OpenError::Footer {
            footer_offset,
            source,
        })?;
    let file_encryption = if let Some(ref algo) = decoded.encryption_algorithm {
        let verify_sig = decryption.check_plaintext_footer_integrity();
        let file_enc = FileEncryption::from_algorithm(
            algo,
            decoded.signing_key_metadata.take(),
            decryption,
            verify_sig,
        )?;
        if verify_sig {
            let fmd_end = decoded.end_position;
            let trailing = &footer[fmd_end..];
            let Some(sig_slice) = trailing.get(..PLAINTEXT_FOOTER_SIGNATURE_SIZE) else {
                return Err(OpenError::Crypto(CryptoError::TruncatedPayload {
                    needed: u32::try_from(PLAINTEXT_FOOTER_SIGNATURE_SIZE).unwrap_or(u32::MAX),
                    available: u32::try_from(trailing.len()).unwrap_or(u32::MAX),
                }));
            };
            let mut signature = [0_u8; PLAINTEXT_FOOTER_SIGNATURE_SIZE];
            signature.copy_from_slice(sig_slice);
            let footer_key = file_enc.footer_key()?;
            let mut footer_aad = Vec::new();
            file_enc.file_aad().write_footer_aad(&mut footer_aad);
            let mut scratch = Vec::new();
            verify_plaintext_footer_signature(
                &footer_key,
                &footer_aad,
                &footer[..fmd_end],
                &signature,
                &mut scratch,
            )?;
        }
        Some(file_enc)
    } else {
        None
    };
    Ok(Opened::File {
        schema: decoded.schema.take(),
        metadata: Metadata::new(footer, decoded, file_size, footer_offset)
            .with_encryption(file_encryption),
    })
}

/// Checks the last eight bytes of a file and returns the footer's size.
fn trailer_check(trailer: [u8; 8], file_size: u64, limits: Limits) -> Result<u32, OpenError> {
    trailer_check_with_mode(trailer, file_size, limits, false).map(|(size, _)| size)
}

fn trailer_check_with_mode(
    trailer: [u8; 8],
    file_size: u64,
    limits: Limits,
    allow_encrypted_footer: bool,
) -> Result<(u32, bool), OpenError> {
    let (size, magic) = trailer.split_at(4);
    let is_encrypted_footer = if magic == MAGIC_ENCRYPTED_FOOTER {
        if !allow_encrypted_footer {
            return Err(OpenError::EncryptedFooter);
        }
        true
    } else if magic == MAGIC {
        false
    } else {
        return Err(OpenError::NotParquet {
            found: [magic[0], magic[1], magic[2], magic[3]],
        });
    };
    let footer_size = u32::from_le_bytes([size[0], size[1], size[2], size[3]]);
    if footer_size > limits.footer_size_max() {
        return Err(OpenError::FooterTooLarge {
            footer_size,
            limit: limits.footer_size_max(),
        });
    }
    if u64::from(footer_size) + TRAILER_SIZE > file_size {
        return Err(OpenError::FooterLongerThanFile {
            footer_size,
            file_size,
        });
    }
    Ok((footer_size, is_encrypted_footer))
}
