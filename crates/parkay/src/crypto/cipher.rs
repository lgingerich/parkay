//! AES-GCM-V1 and AES-GCM-CTR-V1 decryption and plaintext-footer signature verification.
//!
//! All decryptors write into caller-owned `Vec<u8>` buffers for steady-state zero-alloc
//! reuse across pages and modules.

use std::fmt;

use aes::{Aes128, Aes192, Aes256};
use aes_gcm::aead::consts::U12;
use aes_gcm::aead::rand_core::RngCore as _;
use aes_gcm::aead::{AeadInPlace, KeyInit, OsRng};
use aes_gcm::{Aes128Gcm, Aes256Gcm, AesGcm, Nonce, Tag};
use ctr::cipher::{InnerIvInit, StreamCipher};

use crate::errors::CryptoError;

/// Generates `N` cryptographically secure random bytes using the OS CSPRNG.
#[must_use]
pub fn random_bytes<const N: usize>() -> [u8; N] {
    let mut out = [0_u8; N];
    OsRng.fill_bytes(&mut out);
    out
}

/// Length of the 4-byte little-endian ciphertext frame length prefix.
pub const SIZE_PREFIX_LEN: usize = 4;
/// Length of the AES-GCM / AES-CTR nonce in bytes (96 bits).
pub const NONCE_SIZE: usize = 12;
/// Length of the AES-GCM authentication tag in bytes (128 bits).
pub const TAG_SIZE: usize = 16;
/// Length of a plaintext-footer GCM signature (`nonce || tag`).
pub const PLAINTEXT_FOOTER_SIGNATURE_SIZE: usize = NONCE_SIZE + TAG_SIZE;

type Aes192Gcm = AesGcm<Aes192, U12>;
type Aes128Ctr32Be = ctr::Ctr32BE<Aes128>;
type Aes192Ctr32Be = ctr::Ctr32BE<Aes192>;
type Aes256Ctr32Be = ctr::Ctr32BE<Aes256>;

/// Parquet Modular Encryption cipher mode (`EncryptionAlgorithm` in `parquet.thrift`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CipherMode {
    /// `AES_GCM_V1`: AES-GCM for all metadata, page headers, and page payloads.
    AesGcmV1,
    /// `AES_GCM_CTR_V1`: AES-GCM for metadata/headers and AES-CTR for page payloads.
    AesGcmCtrV1,
}

/// An AES-128, AES-192, or AES-256 key.
///
/// [`fmt::Debug`] is redacted so key material never appears in logs or error displays.
#[derive(Clone, PartialEq, Eq)]
pub enum AesKey {
    /// 128-bit (16-byte) AES key.
    Aes128([u8; 16]),
    /// 192-bit (24-byte) AES key.
    Aes192([u8; 24]),
    /// 256-bit (32-byte) AES key.
    Aes256([u8; 32]),
}

impl AesKey {
    /// Returns the raw key bytes.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Aes128(k) => k.as_slice(),
            Self::Aes192(k) => k.as_slice(),
            Self::Aes256(k) => k.as_slice(),
        }
    }

    /// Returns the key size in bits (`128`, `192`, or `256`).
    #[must_use]
    pub const fn bit_len(&self) -> u16 {
        match self {
            Self::Aes128(_) => 128,
            Self::Aes192(_) => 192,
            Self::Aes256(_) => 256,
        }
    }
}

impl fmt::Debug for AesKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "AesKey({}-bit, [REDACTED])", self.bit_len())
    }
}

impl TryFrom<&[u8]> for AesKey {
    type Error = CryptoError;

    fn try_from(bytes: &[u8]) -> Result<Self, Self::Error> {
        match bytes.len() {
            16 => {
                let mut key = [0_u8; 16];
                key.copy_from_slice(bytes);
                Ok(Self::Aes128(key))
            }
            24 => {
                let mut key = [0_u8; 24];
                key.copy_from_slice(bytes);
                Ok(Self::Aes192(key))
            }
            32 => {
                let mut key = [0_u8; 32];
                key.copy_from_slice(bytes);
                Ok(Self::Aes256(key))
            }
            len => Err(CryptoError::InvalidKeyLength {
                len: u32::try_from(len).unwrap_or(u32::MAX),
            }),
        }
    }
}

/// Pre-expanded AES-GCM cipher (round-key schedule and GHASH table) reusable across
/// modules in a column chunk.
///
/// [`fmt::Debug`] is redacted so expanded key material never appears in logs.
pub(crate) enum AesGcmCipher {
    Aes128(Aes128Gcm),
    Aes192(Aes192Gcm),
    Aes256(Aes256Gcm),
}

impl fmt::Debug for AesGcmCipher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let bits = match self {
            Self::Aes128(_) => 128,
            Self::Aes192(_) => 192,
            Self::Aes256(_) => 256,
        };
        write!(f, "AesGcmCipher({bits}-bit, [REDACTED])")
    }
}

impl From<AesKey> for AesGcmCipher {
    fn from(key: AesKey) -> Self {
        Self::new(&key)
    }
}

impl AesGcmCipher {
    /// Expands `key` into a reusable AES-GCM cipher schedule.
    #[must_use]
    pub(crate) fn new(key: &AesKey) -> Self {
        match key {
            AesKey::Aes128(k) => Self::Aes128(Aes128Gcm::new(k.into())),
            AesKey::Aes192(k) => Self::Aes192(Aes192Gcm::new(k.into())),
            AesKey::Aes256(k) => Self::Aes256(Aes256Gcm::new(k.into())),
        }
    }

    /// Decrypts an unframed AES-GCM buffer (`nonce(12) || ciphertext || tag(16)`) into `out`.
    pub(crate) fn decrypt_raw(
        &self,
        aad: &[u8],
        nonce_ciphertext_tag: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<(), CryptoError> {
        let min_len = NONCE_SIZE + TAG_SIZE;
        if nonce_ciphertext_tag.len() < min_len {
            out.clear();
            return Err(CryptoError::TruncatedPayload {
                needed: u32::try_from(min_len).unwrap_or(u32::MAX),
                available: u32::try_from(nonce_ciphertext_tag.len()).unwrap_or(u32::MAX),
            });
        }
        let nonce = Nonce::from_slice(&nonce_ciphertext_tag[..NONCE_SIZE]);
        let tag_start = nonce_ciphertext_tag.len() - TAG_SIZE;
        let ciphertext = &nonce_ciphertext_tag[NONCE_SIZE..tag_start];
        let tag = Tag::from_slice(&nonce_ciphertext_tag[tag_start..]);

        out.clear();
        out.extend_from_slice(ciphertext);
        let result = match self {
            Self::Aes128(cipher) => cipher.decrypt_in_place_detached(nonce, aad, out, tag),
            Self::Aes192(cipher) => cipher.decrypt_in_place_detached(nonce, aad, out, tag),
            Self::Aes256(cipher) => cipher.decrypt_in_place_detached(nonce, aad, out, tag),
        };
        if result.is_err() {
            out.clear();
            return Err(CryptoError::AuthenticationFailed);
        }
        Ok(())
    }

    /// Decrypts a length-prefixed AES-GCM module from the start of `input` into `out`,
    /// returning the total bytes consumed from `input`.
    pub(crate) fn decrypt_framed(
        &self,
        aad: &[u8],
        input: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<usize, CryptoError> {
        let (body, consumed) = split_framed_payload(input, NONCE_SIZE + TAG_SIZE)?;
        self.decrypt_raw(aad, body, out)?;
        Ok(consumed)
    }

    /// Appends a length-prefixed AES-GCM module
    /// (`len(u32 LE) || nonce(12) || ciphertext || tag(16)`) to `out`.
    pub(crate) fn encrypt_framed_append(
        &self,
        aad: &[u8],
        plaintext: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<(), CryptoError> {
        let frame_len = NONCE_SIZE
            .checked_add(plaintext.len())
            .and_then(|n| n.checked_add(TAG_SIZE))
            .and_then(|n| u32::try_from(n).ok())
            .ok_or(CryptoError::FrameLengthMismatch)?;
        let nonce_bytes = random_bytes::<NONCE_SIZE>();
        let nonce = Nonce::from_slice(&nonce_bytes);

        out.reserve(SIZE_PREFIX_LEN + frame_len as usize);
        out.extend_from_slice(&frame_len.to_le_bytes());
        out.extend_from_slice(&nonce_bytes);
        let ct_start = out.len();
        out.extend_from_slice(plaintext);
        let ct_slice = &mut out[ct_start..];
        let tag = match self {
            Self::Aes128(cipher) => cipher.encrypt_in_place_detached(nonce, aad, ct_slice),
            Self::Aes192(cipher) => cipher.encrypt_in_place_detached(nonce, aad, ct_slice),
            Self::Aes256(cipher) => cipher.encrypt_in_place_detached(nonce, aad, ct_slice),
        }
        .map_err(|_err| CryptoError::AuthenticationFailed)?;
        out.extend_from_slice(tag.as_slice());
        Ok(())
    }

    /// Computes the 28-byte AES-GCM signature (`nonce(12) || tag(16)`) for a plaintext
    /// Parquet footer (`PAR1` with `FileMetaData.encryption_algorithm`).
    pub(crate) fn sign_plaintext_footer(
        &self,
        footer_aad: &[u8],
        footer_bytes: &[u8],
        scratch: &mut Vec<u8>,
    ) -> Result<[u8; PLAINTEXT_FOOTER_SIGNATURE_SIZE], CryptoError> {
        let nonce_bytes = random_bytes::<NONCE_SIZE>();
        let nonce = Nonce::from_slice(&nonce_bytes);
        scratch.clear();
        scratch.extend_from_slice(footer_bytes);
        let tag = match self {
            Self::Aes128(cipher) => cipher.encrypt_in_place_detached(nonce, footer_aad, scratch),
            Self::Aes192(cipher) => cipher.encrypt_in_place_detached(nonce, footer_aad, scratch),
            Self::Aes256(cipher) => cipher.encrypt_in_place_detached(nonce, footer_aad, scratch),
        }
        .map_err(|_err| CryptoError::AuthenticationFailed)?;
        let mut sig = [0_u8; PLAINTEXT_FOOTER_SIGNATURE_SIZE];
        sig[..NONCE_SIZE].copy_from_slice(&nonce_bytes);
        sig[NONCE_SIZE..].copy_from_slice(tag.as_slice());
        Ok(sig)
    }
}

/// Pre-expanded AES block cipher reusable across AES-CTR page payloads in a column chunk.
///
/// [`fmt::Debug`] is redacted so expanded key material never appears in logs.
pub(crate) enum AesCtrCipher {
    Aes128(Aes128),
    Aes192(Aes192),
    Aes256(Aes256),
}

impl fmt::Debug for AesCtrCipher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let bits = match self {
            Self::Aes128(_) => 128,
            Self::Aes192(_) => 192,
            Self::Aes256(_) => 256,
        };
        write!(f, "AesCtrCipher({bits}-bit, [REDACTED])")
    }
}

impl AesCtrCipher {
    /// Expands `key` into a reusable AES block cipher for CTR mode.
    #[must_use]
    pub(crate) fn new(key: &AesKey) -> Self {
        match key {
            AesKey::Aes128(k) => Self::Aes128(Aes128::new(k.into())),
            AesKey::Aes192(k) => Self::Aes192(Aes192::new(k.into())),
            AesKey::Aes256(k) => Self::Aes256(Aes256::new(k.into())),
        }
    }

    /// Decrypts a length-prefixed AES-CTR payload from the start of `input` into `out`,
    /// returning the total bytes consumed from `input`.
    pub(crate) fn decrypt_framed(
        &self,
        input: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<usize, CryptoError> {
        let (body, consumed) = split_framed_payload(input, NONCE_SIZE)?;
        let mut iv = [0_u8; 16];
        iv[..NONCE_SIZE].copy_from_slice(&body[..NONCE_SIZE]);
        iv[15] = 1;
        let ciphertext = &body[NONCE_SIZE..];

        out.clear();
        out.extend_from_slice(ciphertext);
        match self {
            Self::Aes128(cipher) => {
                Aes128Ctr32Be::from_core(ctr::CtrCore::inner_iv_init(cipher.clone(), &iv.into()))
                    .apply_keystream(out);
            }
            Self::Aes192(cipher) => {
                Aes192Ctr32Be::from_core(ctr::CtrCore::inner_iv_init(cipher.clone(), &iv.into()))
                    .apply_keystream(out);
            }
            Self::Aes256(cipher) => {
                Aes256Ctr32Be::from_core(ctr::CtrCore::inner_iv_init(cipher.clone(), &iv.into()))
                    .apply_keystream(out);
            }
        }
        Ok(consumed)
    }

    /// Appends a length-prefixed AES-CTR payload (`len(u32 LE) || nonce(12) || ciphertext`)
    /// to `out`.
    pub(crate) fn encrypt_framed_append(
        &self,
        plaintext: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<(), CryptoError> {
        let frame_len = NONCE_SIZE
            .checked_add(plaintext.len())
            .and_then(|n| u32::try_from(n).ok())
            .ok_or(CryptoError::FrameLengthMismatch)?;
        let nonce_bytes = random_bytes::<NONCE_SIZE>();
        let mut iv = [0_u8; 16];
        iv[..NONCE_SIZE].copy_from_slice(&nonce_bytes);
        iv[15] = 1;

        out.reserve(SIZE_PREFIX_LEN + frame_len as usize);
        out.extend_from_slice(&frame_len.to_le_bytes());
        out.extend_from_slice(&nonce_bytes);
        let ct_start = out.len();
        out.extend_from_slice(plaintext);
        let ct_slice = &mut out[ct_start..];
        match self {
            Self::Aes128(cipher) => {
                Aes128Ctr32Be::from_core(ctr::CtrCore::inner_iv_init(cipher.clone(), &iv.into()))
                    .apply_keystream(ct_slice);
            }
            Self::Aes192(cipher) => {
                Aes192Ctr32Be::from_core(ctr::CtrCore::inner_iv_init(cipher.clone(), &iv.into()))
                    .apply_keystream(ct_slice);
            }
            Self::Aes256(cipher) => {
                Aes256Ctr32Be::from_core(ctr::CtrCore::inner_iv_init(cipher.clone(), &iv.into()))
                    .apply_keystream(ct_slice);
            }
        }
        Ok(())
    }
}

/// Decrypts an unframed AES-GCM buffer (`nonce(12) || ciphertext || tag(16)`) into `out`.
///
/// Clears `out` before writing. On error, `out` is cleared so partial plaintext is never
/// exposed to callers.
///
/// # Errors
///
/// Returns [`CryptoError::TruncatedPayload`] if `nonce_ciphertext_tag` is shorter than
/// `NONCE_SIZE + TAG_SIZE`, or [`CryptoError::AuthenticationFailed`] if the tag does not
/// verify.
pub fn decrypt_gcm_raw(
    key: &AesKey,
    aad: &[u8],
    nonce_ciphertext_tag: &[u8],
    out: &mut Vec<u8>,
) -> Result<(), CryptoError> {
    AesGcmCipher::new(key).decrypt_raw(aad, nonce_ciphertext_tag, out)
}

/// Decrypts a length-prefixed AES-GCM module (`len(u32 LE) || nonce(12) || ciphertext || tag(16)`)
/// from the start of `input` into `out`, returning the total bytes consumed from `input`
/// (`4 + len`).
///
/// # Errors
///
/// Returns [`CryptoError::TruncatedPayload`] if `input` is shorter than the frame header
/// or declared length, or [`CryptoError::AuthenticationFailed`] if authentication fails.
pub fn decrypt_gcm_framed(
    key: &AesKey,
    aad: &[u8],
    input: &[u8],
    out: &mut Vec<u8>,
) -> Result<usize, CryptoError> {
    let (body, consumed) = split_framed_payload(input, NONCE_SIZE + TAG_SIZE)?;
    decrypt_gcm_raw(key, aad, body, out)?;
    Ok(consumed)
}

/// Decrypts a length-prefixed AES-CTR payload (`len(u32 LE) || nonce(12) || ciphertext`)
/// from the start of `input` into `out`, returning the total bytes consumed from `input`
/// (`4 + len`).
///
/// Per `Encryption.md` §4.1.2, the 16-byte CTR IV is `nonce(12) || [0, 0, 0, 1]`
/// (big-endian 32-bit counter starting at 1).
///
/// # Errors
///
/// Returns [`CryptoError::TruncatedPayload`] if `input` is shorter than the frame header
/// or declared length.
pub fn decrypt_ctr_framed(
    key: &AesKey,
    input: &[u8],
    out: &mut Vec<u8>,
) -> Result<usize, CryptoError> {
    AesCtrCipher::new(key).decrypt_framed(input, out)
}

/// Encrypts `plaintext` as a length-prefixed AES-GCM module
/// (`len(u32 LE) || nonce(12) || ciphertext || tag(16)`), clearing and writing into `out`.
///
/// # Errors
///
/// Returns [`CryptoError::FrameLengthMismatch`] if the framed payload exceeds `u32::MAX`
/// bytes, or [`CryptoError::AuthenticationFailed`] if AES-GCM encryption fails.
pub fn encrypt_gcm_framed(
    key: &AesKey,
    aad: &[u8],
    plaintext: &[u8],
    out: &mut Vec<u8>,
) -> Result<(), CryptoError> {
    out.clear();
    AesGcmCipher::new(key).encrypt_framed_append(aad, plaintext, out)
}

/// Computes the 28-byte AES-GCM signature (`nonce(12) || tag(16)`) appended to a plaintext
/// Parquet footer (`PAR1` with `FileMetaData.encryption_algorithm`).
///
/// # Errors
///
/// Returns [`CryptoError::AuthenticationFailed`] if AES-GCM tag computation fails.
pub fn sign_plaintext_footer(
    key: &AesKey,
    footer_aad: &[u8],
    footer_bytes: &[u8],
    scratch: &mut Vec<u8>,
) -> Result<[u8; PLAINTEXT_FOOTER_SIGNATURE_SIZE], CryptoError> {
    AesGcmCipher::new(key).sign_plaintext_footer(footer_aad, footer_bytes, scratch)
}

/// Verifies the 28-byte AES-GCM signature (`nonce(12) || tag(16)`) trailing a plaintext
/// Parquet footer (`PAR1` with `FileMetaData.encryption_algorithm`).
///
/// Per `Encryption.md`, the signature tag is the AES-GCM tag computed by encrypting
/// `footer_bytes` under `key` with `nonce = signature[..12]` and `aad = footer_aad`.
///
/// # Errors
///
/// Returns [`CryptoError::AuthenticationFailed`] if the computed tag does not match
/// `signature[12..28]`.
pub fn verify_plaintext_footer_signature(
    key: &AesKey,
    footer_aad: &[u8],
    footer_bytes: &[u8],
    signature: &[u8; PLAINTEXT_FOOTER_SIGNATURE_SIZE],
    scratch: &mut Vec<u8>,
) -> Result<(), CryptoError> {
    let nonce = Nonce::from_slice(&signature[..NONCE_SIZE]);
    let expected_tag = &signature[NONCE_SIZE..];

    scratch.clear();
    scratch.extend_from_slice(footer_bytes);
    let computed_tag = match key {
        AesKey::Aes128(k) => {
            Aes128Gcm::new(k.into()).encrypt_in_place_detached(nonce, footer_aad, scratch)
        }
        AesKey::Aes192(k) => {
            Aes192Gcm::new(k.into()).encrypt_in_place_detached(nonce, footer_aad, scratch)
        }
        AesKey::Aes256(k) => {
            Aes256Gcm::new(k.into()).encrypt_in_place_detached(nonce, footer_aad, scratch)
        }
    }
    .map_err(|_err| CryptoError::AuthenticationFailed)?;

    // Constant-time 16-byte tag comparison.
    let mut diff = 0_u8;
    for (&a, &b) in computed_tag.as_slice().iter().zip(expected_tag) {
        diff |= a ^ b;
    }
    if diff != 0 {
        return Err(CryptoError::AuthenticationFailed);
    }
    Ok(())
}

/// Splits a 4-byte LE length-prefixed payload from `input`, validating that the declared
/// length is at least `min_body_len` and fits within `input`.
fn split_framed_payload(input: &[u8], min_body_len: usize) -> Result<(&[u8], usize), CryptoError> {
    let available = u32::try_from(input.len()).unwrap_or(u32::MAX);
    if input.len() < SIZE_PREFIX_LEN {
        return Err(CryptoError::TruncatedPayload {
            needed: u32::try_from(SIZE_PREFIX_LEN).unwrap_or(u32::MAX),
            available,
        });
    }
    let frame_len = u32::from_le_bytes([input[0], input[1], input[2], input[3]]) as usize;
    if frame_len < min_body_len {
        return Err(CryptoError::TruncatedPayload {
            needed: u32::try_from(min_body_len).unwrap_or(u32::MAX),
            available: u32::try_from(frame_len).unwrap_or(u32::MAX),
        });
    }
    let Some(total) = SIZE_PREFIX_LEN.checked_add(frame_len) else {
        return Err(CryptoError::TruncatedPayload {
            needed: u32::MAX,
            available,
        });
    };
    if total > input.len() {
        return Err(CryptoError::TruncatedPayload {
            needed: u32::try_from(total).unwrap_or(u32::MAX),
            available,
        });
    }
    Ok((&input[SIZE_PREFIX_LEN..total], total))
}

#[cfg(test)]
mod tests {
    use ctr::cipher::KeyIvInit;

    use super::*;
    use crate::crypto::aad::{FileAad, ModuleType};

    fn encrypt_gcm_framed(key: &AesKey, aad: &[u8], nonce: &[u8; 12], plaintext: &[u8]) -> Vec<u8> {
        let mut buf = plaintext.to_vec();
        let nonce_ref = Nonce::from_slice(nonce);
        let tag = match key {
            AesKey::Aes128(k) => Aes128Gcm::new(k.into())
                .encrypt_in_place_detached(nonce_ref, aad, &mut buf)
                .unwrap(),
            AesKey::Aes192(k) => Aes192Gcm::new(k.into())
                .encrypt_in_place_detached(nonce_ref, aad, &mut buf)
                .unwrap(),
            AesKey::Aes256(k) => Aes256Gcm::new(k.into())
                .encrypt_in_place_detached(nonce_ref, aad, &mut buf)
                .unwrap(),
        };
        let frame_len = u32::try_from(NONCE_SIZE + buf.len() + TAG_SIZE).unwrap();
        let mut out = Vec::with_capacity(SIZE_PREFIX_LEN + frame_len as usize);
        out.extend_from_slice(&frame_len.to_le_bytes());
        out.extend_from_slice(nonce);
        out.extend_from_slice(&buf);
        out.extend_from_slice(tag.as_slice());
        out
    }

    fn encrypt_ctr_framed(key: &AesKey, nonce: &[u8; 12], plaintext: &[u8]) -> Vec<u8> {
        let mut iv = [0_u8; 16];
        iv[..NONCE_SIZE].copy_from_slice(nonce);
        iv[15] = 1;
        let mut buf = plaintext.to_vec();
        match key {
            AesKey::Aes128(k) => Aes128Ctr32Be::new(k.into(), &iv.into()).apply_keystream(&mut buf),
            AesKey::Aes192(k) => Aes192Ctr32Be::new(k.into(), &iv.into()).apply_keystream(&mut buf),
            AesKey::Aes256(k) => Aes256Ctr32Be::new(k.into(), &iv.into()).apply_keystream(&mut buf),
        }
        let frame_len = u32::try_from(NONCE_SIZE + buf.len()).unwrap();
        let mut out = Vec::with_capacity(SIZE_PREFIX_LEN + frame_len as usize);
        out.extend_from_slice(&frame_len.to_le_bytes());
        out.extend_from_slice(nonce);
        out.extend_from_slice(&buf);
        out
    }

    #[test]
    fn aes_key_validates_lengths_and_redacts_debug() {
        assert_eq!(AesKey::try_from(&[1_u8; 16][..]).unwrap().bit_len(), 128);
        assert_eq!(AesKey::try_from(&[2_u8; 24][..]).unwrap().bit_len(), 192);
        assert_eq!(AesKey::try_from(&[3_u8; 32][..]).unwrap().bit_len(), 256);
        assert_eq!(
            AesKey::try_from(&[0_u8; 15][..]),
            Err(CryptoError::InvalidKeyLength { len: 15 })
        );
        let key = AesKey::try_from(&b"0123456789012345"[..]).unwrap();
        let dbg = format!("{key:?}");
        assert!(dbg.contains("REDACTED"));
        assert!(!dbg.contains("0123"));
    }

    #[test]
    fn gcm_and_ctr_round_trip_across_all_key_sizes() {
        let keys = [
            AesKey::try_from(&[0x11_u8; 16][..]).unwrap(),
            AesKey::try_from(&[0x22_u8; 24][..]).unwrap(),
            AesKey::try_from(&[0x33_u8; 32][..]).unwrap(),
        ];
        let nonce = [0xA5_u8; 12];
        let aad = b"tester-file-aad\x02\x00\x00\x01\x00\x00\x00";
        let plaintext = b"hello parquet modular encryption payload";
        let mut out = Vec::new();

        for key in &keys {
            let mut framed = encrypt_gcm_framed(key, aad, &nonce, plaintext);
            let expected_consumed = framed.len();
            framed.extend_from_slice(b"trailing");
            let consumed = decrypt_gcm_framed(key, aad, &framed, &mut out).unwrap();
            assert_eq!(consumed, expected_consumed);
            assert_eq!(out, plaintext);

            // Tampered ciphertext, tag, or wrong AAD must fail and clear `out`.
            let mut tampered = framed.clone();
            tampered[SIZE_PREFIX_LEN + NONCE_SIZE] ^= 0x01;
            assert_eq!(
                decrypt_gcm_framed(key, aad, &tampered, &mut out),
                Err(CryptoError::AuthenticationFailed)
            );
            assert_eq!(out, b"");
            assert_eq!(
                decrypt_gcm_framed(key, b"wrong-aad", &framed, &mut out),
                Err(CryptoError::AuthenticationFailed)
            );

            // CTR round-trip.
            let mut ctr_framed = encrypt_ctr_framed(key, &nonce, plaintext);
            let ctr_expected = ctr_framed.len();
            ctr_framed.extend_from_slice(b"extra");
            let ctr_consumed = decrypt_ctr_framed(key, &ctr_framed, &mut out).unwrap();
            assert_eq!(ctr_consumed, ctr_expected);
            assert_eq!(out, plaintext);
        }
    }

    #[test]
    fn plaintext_footer_signature_verifies_and_rejects_tamper() {
        let key = AesKey::try_from(&b"0123456789012345"[..]).unwrap();
        let file_aad = FileAad::new(Some(b"tester"), b"unique");
        let mut footer_aad = Vec::new();
        file_aad.write_footer_aad(&mut footer_aad);
        let footer = b"serialized-thrift-footer-bytes";
        let nonce = [0x42_u8; 12];

        let framed = encrypt_gcm_framed(&key, &footer_aad, &nonce, footer);
        let mut sig = [0_u8; PLAINTEXT_FOOTER_SIGNATURE_SIZE];
        sig[..NONCE_SIZE].copy_from_slice(&nonce);
        sig[NONCE_SIZE..].copy_from_slice(&framed[framed.len() - TAG_SIZE..]);

        let mut scratch = Vec::new();
        verify_plaintext_footer_signature(&key, &footer_aad, footer, &sig, &mut scratch).unwrap();

        let mut bad_sig = sig;
        bad_sig[PLAINTEXT_FOOTER_SIGNATURE_SIZE - 1] ^= 0x80;
        assert_eq!(
            verify_plaintext_footer_signature(&key, &footer_aad, footer, &bad_sig, &mut scratch),
            Err(CryptoError::AuthenticationFailed)
        );
    }

    #[test]
    fn module_aad_layout_matches_parquet_spec() {
        let file_aad = FileAad::new(Some(b"pre"), b"uniq");
        let mut buf = Vec::new();

        file_aad.write_footer_aad(&mut buf);
        assert_eq!(buf, b"preuniq\x00");

        file_aad.write_column_module_aad(ModuleType::ColumnIndex, 2, 5, &mut buf);
        assert_eq!(buf, b"preuniq\x06\x02\x00\x05\x00");

        file_aad.write_data_page_aad(ModuleType::DataPage, 1, 3, 7, &mut buf);
        assert_eq!(buf, b"preuniq\x02\x01\x00\x03\x00\x07\x00");
    }

    #[test]
    fn truncated_frames_return_error() {
        let key = AesKey::try_from(&[0_u8; 16][..]).unwrap();
        let mut out = Vec::new();
        assert!(matches!(
            decrypt_gcm_framed(&key, b"", &[0, 0], &mut out),
            Err(CryptoError::TruncatedPayload { .. })
        ));
        // Frame claims 100 bytes, only 10 available.
        let mut short = vec![0_u8; 14];
        short[..4].copy_from_slice(&100_u32.to_le_bytes());
        assert!(matches!(
            decrypt_gcm_framed(&key, b"", &short, &mut out),
            Err(CryptoError::TruncatedPayload { .. })
        ));
        assert!(matches!(
            decrypt_ctr_framed(&key, &short, &mut out),
            Err(CryptoError::TruncatedPayload { .. })
        ));
    }
}
