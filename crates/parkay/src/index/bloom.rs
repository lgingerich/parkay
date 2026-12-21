//! Split-Block Bloom Filter (`BloomFilterHeader` + SBBF) decoder and prober.
//!
//! Decodes the Thrift `BloomFilterHeader` and provides a zero-copy, zero-allocation
//! borrowed view ([`BloomFilter`]) over the validated 256-bit Split-Block Bloom Filter
//! (SBBF) bitset using `XXH64` (seed 0), as defined by the Parquet specification.

use xxhash_rust::xxh64::xxh64;

#[cfg(feature = "encryption")]
use crate::crypto::{ColumnDecryptor, ColumnEncryptor, GCM_FRAME_OVERHEAD, SIZE_PREFIX_LEN};
#[cfg(feature = "encryption")]
use crate::errors::CryptoError;
use crate::errors::{IndexError, IndexStructure};
use crate::limits::Limits;
use crate::thrift::{CompactReader, CompactWriter, FieldCursor, FieldType, Seen, decode_struct};

/// Size of one SBBF block in bytes (eight 32-bit words = 256 bits).
const BLOCK_SIZE: usize = 32;
/// Minimum valid SBBF bitset size in bytes (1 block).
const BLOOM_MIN_BYTES: u32 = 32;
/// Maximum valid SBBF bitset size in bytes (`1 GiB`).
const BLOOM_MAX_BYTES: u32 = 1 << 30;
/// Maximum `XXH64` hashes buffered before promoting an unknown-NDV builder to a foldable
/// bitset (`4,096 * 8 B = 32 KiB`).
const BLOOM_BUFFER_HASH_LIMIT: usize = 4_096;

/// Parquet SBBF hash salts for the eight 32-bit words of a block.
const SALT: [u32; 8] = [
    0x47b6_137b,
    0x4497_4d91,
    0x8824_ad5b,
    0xa2b7_289d,
    0x7054_95c7,
    0x2df1_424b,
    0x9efc_4947,
    0x5c6b_fb31,
];

/// Decoded Thrift `BloomFilterHeader` preceding a column chunk's SBBF bitset.
///
/// For Parquet files written before 2.10 that omit `bloom_filter_length` in column
/// metadata, callers can read a small prefix starting at `bloom_filter_offset`, call
/// [`BloomFilterHeader::decode`] to learn [`header_size`](Self::header_size) and
/// [`bitset_size`](Self::bitset_size), fetch the remaining bitset bytes, and construct a
/// [`BloomFilter`] directly via [`into_filter`](Self::into_filter) without re-decoding
/// the Thrift header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BloomFilterHeader {
    header_size: u32,
    bitset_size: u32,
}

impl BloomFilterHeader {
    /// Decodes and validates a Thrift `BloomFilterHeader` from the start of `bytes`.
    ///
    /// Trailing bytes after the Thrift header (such as the bitset itself) are ignored.
    ///
    /// # Errors
    ///
    /// Returns [`IndexError`] if `bytes` is not valid Thrift, lacks a required field,
    /// repeats a field, has an invalid `numBytes` (`< 32` or not a multiple of 32),
    /// exceeds [`Limits::bloom_filter_size_max`], or specifies an unsupported algorithm,
    /// hash function, or compression.
    pub fn decode(bytes: &[u8], limits: &Limits) -> Result<Self, IndexError> {
        let mut reader = CompactReader::new(bytes, 0);
        let mut seen = Seen::new();
        let mut bitset_size = 0_u32;

        decode_struct!(
            &mut reader,
            seen,
            |field, offset| IndexError::DuplicateField {
                structure: IndexStructure::BloomFilterHeader,
                field,
                offset,
            },
            {
                1: FieldType::I32 => {
                    let value_offset = reader.offset();
                    let raw = reader.read_i32()?;
                    if raw < 32 || raw % 32 != 0 {
                        return Err(IndexError::InvalidValue {
                            structure: IndexStructure::BloomFilterHeader,
                            field: 1,
                            offset: value_offset,
                        });
                    }
                    let size = raw.cast_unsigned();
                    let limit = limits.bloom_filter_size_max();
                    if size > limit {
                        return Err(IndexError::TooLarge {
                            size: u64::from(size),
                            limit,
                        });
                    }
                    bitset_size = size;
                },
                2: FieldType::Struct => {
                    decode_unit_union(&mut reader, 2)?;
                },
                3: FieldType::Struct => {
                    decode_unit_union(&mut reader, 3)?;
                },
                4: FieldType::Struct => {
                    decode_unit_union(&mut reader, 4)?;
                },
            }
        );

        seen.require(&[1, 2, 3, 4], |field| IndexError::MissingField {
            structure: IndexStructure::BloomFilterHeader,
            field,
        })?;

        let limit = limits.bloom_filter_size_max();
        let Ok(header_size) = u32::try_from(reader.position()) else {
            return Err(IndexError::TooLarge {
                size: reader.position() as u64,
                limit,
            });
        };

        let total = u64::from(header_size) + u64::from(bitset_size);
        if total > u64::from(limit) {
            return Err(IndexError::TooLarge { size: total, limit });
        }

        Ok(Self {
            header_size,
            bitset_size,
        })
    }

    /// Decrypts a length-prefixed AES-GCM `BloomFilterHeader` at the start of `bytes`,
    /// returning the decoded header and the number of encrypted bytes consumed from
    /// `bytes` (so the encrypted bitset begins at `&bytes[consumed..]`).
    ///
    /// # Errors
    ///
    /// Returns [`IndexError`] if decryption or authentication fails, or if the decrypted
    /// header is invalid Thrift or violates [`Limits::bloom_filter_size_max`].
    #[cfg(feature = "encryption")]
    pub fn decode_encrypted(
        bytes: &[u8],
        limits: &Limits,
        decryptor: &ColumnDecryptor,
    ) -> Result<(Self, usize), IndexError> {
        let limit = limits.bloom_filter_size_max();
        if let Some(prefix) = bytes.get(..SIZE_PREFIX_LEN) {
            let frame_len = u32::from_le_bytes([prefix[0], prefix[1], prefix[2], prefix[3]]);
            let total = u64::from(SIZE_PREFIX_LEN as u32) + u64::from(frame_len);
            if total > u64::from(limit) + GCM_FRAME_OVERHEAD as u64 {
                return Err(IndexError::TooLarge { size: total, limit });
            }
        }
        let mut aad_buf = Vec::new();
        let mut plaintext = Vec::new();
        let consumed =
            decryptor.decrypt_bloom_filter_header(bytes, &mut aad_buf, &mut plaintext)?;
        let header = Self::decode(&plaintext, limits)?;
        Ok((header, consumed))
    }

    /// Serialized byte length of the Thrift `BloomFilterHeader`.
    #[must_use]
    pub const fn header_size(&self) -> u32 {
        self.header_size
    }

    /// Byte length of the SBBF bitset (`numBytes`), guaranteed to be a non-zero multiple
    /// of 32.
    #[must_use]
    pub const fn bitset_size(&self) -> u32 {
        self.bitset_size
    }

    /// Total byte length of the serialized header followed by the bitset.
    #[must_use]
    pub const fn total_size(&self) -> u64 {
        self.header_size as u64 + self.bitset_size as u64
    }

    /// Total on-disk byte length of an encrypted Bloom filter (the encrypted header frame
    /// of `encrypted_header_size` bytes followed by the encrypted AES-GCM bitset frame).
    #[cfg(feature = "encryption")]
    #[must_use]
    pub const fn encrypted_total_size(&self, encrypted_header_size: usize) -> u64 {
        encrypted_header_size as u64 + self.bitset_size as u64 + GCM_FRAME_OVERHEAD as u64
    }

    /// Constructs a zero-copy [`BloomFilter`] from the SBBF `bitset` bytes immediately
    /// following this decoded header.
    ///
    /// Trailing bytes beyond [`bitset_size`](Self::bitset_size) are ignored; truncated
    /// bitsets are rejected.
    ///
    /// # Errors
    ///
    /// Returns [`IndexError::Truncated`] if `bitset` is shorter than
    /// [`bitset_size`](Self::bitset_size).
    pub fn into_filter(self, bitset: &[u8]) -> Result<BloomFilter<'_>, IndexError> {
        let bitset_len = self.bitset_size as usize;
        let Some(bitset) = bitset.get(..bitset_len) else {
            return Err(IndexError::Truncated {
                expected: self.bitset_size,
                found: u32::try_from(bitset.len()).unwrap_or(u32::MAX),
            });
        };
        let (blocks, remainder) = bitset.as_chunks::<BLOCK_SIZE>();
        debug_assert_eq!(remainder.len(), 0);
        debug_assert_ne!(blocks.len(), 0);
        Ok(BloomFilter { blocks })
    }

    /// Decrypts a length-prefixed AES-GCM Bloom filter bitset into `out` and constructs
    /// a [`BloomFilter`] borrowing from `out`.
    ///
    /// # Errors
    ///
    /// Returns [`IndexError`] if decryption or authentication fails, or if the decrypted
    /// bitset is shorter than [`bitset_size`](Self::bitset_size).
    #[cfg(feature = "encryption")]
    pub fn into_filter_encrypted<'a>(
        self,
        bitset: &[u8],
        decryptor: &ColumnDecryptor,
        out: &'a mut Vec<u8>,
    ) -> Result<BloomFilter<'a>, IndexError> {
        let expected_encrypted = self.bitset_size as usize + GCM_FRAME_OVERHEAD;
        if bitset.len() < expected_encrypted {
            return Err(IndexError::Truncated {
                expected: u32::try_from(expected_encrypted).unwrap_or(u32::MAX),
                found: u32::try_from(bitset.len()).unwrap_or(u32::MAX),
            });
        }
        let mut aad_buf = Vec::new();
        decryptor.decrypt_bloom_filter_bitset(&bitset[..expected_encrypted], &mut aad_buf, out)?;
        self.into_filter(out.as_slice())
    }
}

/// Zero-copy Split-Block Bloom Filter (SBBF) prober borrowing a validated bitset slice.
#[derive(Debug, Clone, Copy)]
pub struct BloomFilter<'a> {
    blocks: &'a [[u8; BLOCK_SIZE]],
}

impl<'a> BloomFilter<'a> {
    /// Decodes the [`BloomFilterHeader`] from the start of `bytes` and returns a
    /// zero-copy [`BloomFilter`] borrowing the following bitset slice.
    ///
    /// Trailing bytes beyond [`BloomFilterHeader::total_size`] are ignored; truncated
    /// bitsets are rejected.
    ///
    /// # Errors
    ///
    /// Returns [`IndexError`] if the header is invalid, unsupported, or exceeds
    /// [`Limits::bloom_filter_size_max`], or if `bytes` is shorter than
    /// [`BloomFilterHeader::total_size`].
    pub fn decode(bytes: &'a [u8], limits: &Limits) -> Result<Self, IndexError> {
        let header = BloomFilterHeader::decode(bytes, limits)?;
        let start = header.header_size as usize;
        let bitset = bytes.get(start..).unwrap_or(&[]);
        header.into_filter(bitset).map_err(|err| match err {
            IndexError::Truncated { .. } => {
                debug_assert!(u32::try_from(header.total_size()).is_ok());
                IndexError::Truncated {
                    expected: header.total_size() as u32,
                    found: bytes.len() as u32,
                }
            }
            other => other,
        })
    }

    /// Byte length of the SBBF bitset.
    #[must_use]
    pub const fn bitset_size(&self) -> u32 {
        (self.blocks.len() * BLOCK_SIZE) as u32
    }

    /// Number of 256-bit (32-byte) blocks in the filter.
    #[must_use]
    pub const fn block_count(&self) -> u32 {
        self.blocks.len() as u32
    }

    /// Returns `true` if `hash` (an `XXH64` seed-0 digest) might be present in the filter,
    /// or `false` if it is definitely absent.
    #[must_use]
    #[inline]
    pub fn might_contain_hash(&self, hash: u64) -> bool {
        let block_count = self.blocks.len() as u64;
        // `hash >> 32 < 2^32`, so `((hash >> 32) * block_count) >> 32 < block_count`.
        let block_index = (((hash >> 32) * block_count) >> 32) as usize;
        let block = &self.blocks[block_index];
        let (words, _) = block.as_chunks::<4>();
        let key = hash as u32;
        let mut missing = 0_u32;
        for (&word_bytes, &salt) in words.iter().zip(&SALT) {
            let word = u32::from_le_bytes(word_bytes);
            let bit = 1_u32 << (key.wrapping_mul(salt) >> 27);
            missing |= (!word) & bit;
        }
        missing == 0
    }

    /// Returns `true` if `value` (for `BYTE_ARRAY` or `FIXED_LEN_BYTE_ARRAY`) might be
    /// present in the filter, or `false` if it is definitely absent.
    #[must_use]
    #[inline]
    pub fn might_contain_bytes(&self, value: &[u8]) -> bool {
        self.might_contain_hash(xxh64(value, 0))
    }

    /// Returns `true` if `value` (`INT32`) might be present in the filter.
    #[must_use]
    #[inline]
    pub fn might_contain_i32(&self, value: i32) -> bool {
        self.might_contain_bytes(&value.to_le_bytes())
    }

    /// Returns `true` if `value` (`INT64`) might be present in the filter.
    #[must_use]
    #[inline]
    pub fn might_contain_i64(&self, value: i64) -> bool {
        self.might_contain_bytes(&value.to_le_bytes())
    }

    /// Returns `true` if `value` (`FLOAT`) might be present in the filter.
    #[must_use]
    #[inline]
    pub fn might_contain_f32(&self, value: f32) -> bool {
        self.might_contain_bytes(&value.to_le_bytes())
    }

    /// Returns `true` if `value` (`DOUBLE`) might be present in the filter.
    #[must_use]
    #[inline]
    pub fn might_contain_f64(&self, value: f64) -> bool {
        self.might_contain_bytes(&value.to_le_bytes())
    }
}

/// Decodes one of `BloomFilterAlgorithm`, `BloomFilterHash`, or `BloomFilterCompression`:
/// a Thrift union whose only supported variant is field `1` (an empty struct).
fn decode_unit_union(reader: &mut CompactReader<'_>, parent_field: u8) -> Result<(), IndexError> {
    let union_start = reader.offset();
    let invalid = |offset| IndexError::InvalidValue {
        structure: IndexStructure::BloomFilterHeader,
        field: parent_field,
        offset,
    };
    let mut cursor = FieldCursor::default();
    let mut saw_supported = false;
    let mut field_count = 0_u32;

    while let Some(field) = cursor.next(reader)? {
        field_count += 1;
        if field_count > 1 {
            return Err(invalid(reader.offset()));
        }
        match (field.id(), field.field_type()) {
            (1, FieldType::Struct) => {
                reader.skip_field(FieldType::Struct)?;
                saw_supported = true;
            }
            (1, _) => return Err(invalid(reader.offset())),
            (_, field_type) => {
                let value_offset = reader.offset();
                reader.skip_field(field_type)?;
                return Err(IndexError::Unsupported {
                    structure: IndexStructure::BloomFilterHeader,
                    field: parent_field,
                    offset: value_offset,
                });
            }
        }
    }

    if !saw_supported {
        return Err(invalid(union_start));
    }

    Ok(())
}

/// Computes the optimal power-of-two SBBF bitset size in bytes for `ndv` distinct values
/// and target false-positive probability `fpp`, clamped to `[32, max_bytes]` (and `<= 1 GiB`).
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "SBBF sizing formula converts bounded NDV and positive byte estimate via f64"
)]
pub(crate) fn optimal_sbbf_bytes(ndv: u64, fpp: f64, max_bytes: u32) -> u32 {
    let clamped_max = max_bytes.clamp(BLOOM_MIN_BYTES, BLOOM_MAX_BYTES);
    let max_pow2 = 1_u32 << clamped_max.ilog2();
    if ndv == 0 {
        return BLOOM_MIN_BYTES;
    }
    let denom = (1.0 - fpp.powf(1.0 / 8.0)).ln();
    if !denom.is_finite() || denom >= 0.0 {
        return max_pow2;
    }
    let m_bits = -8.0 * (ndv as f64) / denom;
    if !m_bits.is_finite() || m_bits <= 0.0 {
        return max_pow2;
    }
    let raw_bytes = (m_bits / 8.0).ceil();
    if raw_bytes >= f64::from(max_pow2) {
        return max_pow2;
    }
    let bytes = (raw_bytes as u32).max(BLOOM_MIN_BYTES);
    bytes
        .checked_next_power_of_two()
        .map_or(max_pow2, |p| p.min(max_pow2))
}

/// Inserts one `XXH64` seed-0 hash into an SBBF block slice (length must be a non-zero
/// power of two).
#[inline]
fn insert_hash_into_blocks(blocks: &mut [[u8; BLOCK_SIZE]], hash: u64) {
    let block_count = blocks.len() as u64;
    let block_index = (((hash >> 32) * block_count) >> 32) as usize;
    let block = &mut blocks[block_index];
    let (words, _) = block.as_chunks_mut::<4>();
    let key = hash as u32;
    for (word_bytes, &salt) in words.iter_mut().zip(&SALT) {
        let bit = 1_u32 << (key.wrapping_mul(salt) >> 27);
        let updated = u32::from_le_bytes(*word_bytes) | bit;
        *word_bytes = updated.to_le_bytes();
    }
}

/// Folds adjacent pairs of SBBF blocks in place (`new[i] = old[2*i] | old[2*i + 1]`) until
/// `blocks.len() == target_blocks`.
///
/// Exact with zero false negatives because for any power-of-two `N = 2^p`,
/// `((h >> 32) * (N / 2)) >> 32 == (((h >> 32) * N) >> 32) / 2` and the 8 within-block
/// bit positions depend only on `h as u32`.
fn fold_blocks_in_place(blocks: &mut Vec<[u8; BLOCK_SIZE]>, target_blocks: usize) {
    debug_assert!(blocks.len().is_power_of_two());
    debug_assert!(target_blocks.is_power_of_two());
    debug_assert!(target_blocks <= blocks.len());
    while blocks.len() > target_blocks {
        let half = blocks.len() / 2;
        for i in 0..half {
            let left = blocks[2 * i];
            let right = blocks[2 * i + 1];
            let dst = &mut blocks[i];
            for j in 0..BLOCK_SIZE {
                dst[j] = left[j] | right[j];
            }
        }
        blocks.truncate(half);
    }
}

/// Estimates the number of distinct values inserted into `blocks` from its bit popcount.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Bloom occupancy estimator evaluates -M/8 * ln(1 - X/M) in f64 with clamped output"
)]
fn estimate_ndv_from_blocks(blocks: &[[u8; BLOCK_SIZE]]) -> u64 {
    let mut set_bits = 0_u64;
    for block in blocks {
        let (words, _) = block.as_chunks::<8>();
        for &word in words {
            set_bits += u64::from(u64::from_le_bytes(word).count_ones());
        }
    }
    if set_bits == 0 {
        return 0;
    }
    let total_bits = (blocks.len() as u64) * 256;
    if set_bits >= total_bits {
        return u64::MAX;
    }
    let fill = (set_bits as f64) / (total_bits as f64);
    let est = -(total_bits as f64 / 8.0) * (1.0 - fill).ln();
    if !est.is_finite() || est >= (u64::MAX as f64) {
        return u64::MAX;
    }
    (est.ceil() as u64).max(1)
}

/// Serializes the Thrift `BloomFilterHeader` for a bitset of `bitset_bytes` bytes into `out`.
fn encode_bloom_filter_header(bitset_bytes: usize, out: &mut Vec<u8>) {
    debug_assert!(bitset_bytes >= BLOOM_MIN_BYTES as usize);
    debug_assert!(i32::try_from(bitset_bytes).is_ok());
    let bitset_bytes_i32 = i32::try_from(bitset_bytes).unwrap_or(i32::MAX);
    CompactWriter::new(out).write_struct(|s| {
        // Field 1: numBytes (i32).
        s.field_i32(1, bitset_bytes_i32);
        // Field 2: algorithm = SplitBlockAlgorithm (union member 1: empty struct).
        s.field_struct(2, |u| {
            u.field_struct(1, |_| {});
        });
        // Field 3: hash = XxHash (union member 1: empty struct).
        s.field_struct(3, |u| {
            u.field_struct(1, |_| {});
        });
        // Field 4: compression = Uncompressed (union member 1: empty struct).
        s.field_struct(4, |u| {
            u.field_struct(1, |_| {});
        });
    });
}

/// Serializes `[BloomFilterHeader][bitset]` into `out`.
pub(crate) fn encode_bloom_filter(blocks: &[[u8; BLOCK_SIZE]], out: &mut Vec<u8>) {
    let bitset_bytes = blocks.len() * BLOCK_SIZE;
    out.reserve(bitset_bytes + 32);
    encode_bloom_filter_header(bitset_bytes, out);
    for block in blocks {
        out.extend_from_slice(block);
    }
}

/// Serializes an encrypted Parquet Bloom filter
/// (`[GCM(BloomFilterHeader)][GCM(bitset)]`) into `out`.
#[cfg(feature = "encryption")]
pub(crate) fn encode_bloom_filter_encrypted(
    blocks: &[[u8; BLOCK_SIZE]],
    encryptor: &ColumnEncryptor,
    aad_buf: &mut Vec<u8>,
    out: &mut Vec<u8>,
) -> Result<(), CryptoError> {
    let bitset_bytes = blocks.len() * BLOCK_SIZE;
    let mut header_plain = Vec::with_capacity(32);
    encode_bloom_filter_header(bitset_bytes, &mut header_plain);
    let mut bitset_plain = Vec::with_capacity(bitset_bytes);
    for block in blocks {
        bitset_plain.extend_from_slice(block);
    }
    out.reserve(header_plain.len() + bitset_bytes + 2 * GCM_FRAME_OVERHEAD);
    encryptor.encrypt_bloom_filter_header_append(&header_plain, aad_buf, out)?;
    encryptor.encrypt_bloom_filter_bitset_append(&bitset_plain, aad_buf, out)?;
    Ok(())
}

/// Active ingestion strategy for [`BloomFilterBuilder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BuilderMode {
    /// Dictionary-active chunk: 0 bytes allocated until dictionary finishes or falls back.
    Deferred,
    /// Explicit NDV configured: fixed-size bitset allocated lazily on first insert.
    Direct,
    /// Unknown NDV: buffering up to `BLOOM_BUFFER_HASH_LIMIT` `XXH64` hashes (32 KiB).
    BufferedHashes,
    /// Unknown NDV promoted past `BLOOM_BUFFER_HASH_LIMIT`: folding bitset sized at cap.
    Foldable,
}

/// Reusable memory-bounded Split-Block Bloom Filter builder for one leaf column.
#[derive(Debug)]
pub(crate) struct BloomFilterBuilder {
    fpp: f64,
    max_bytes: u32,
    configured_ndv: Option<u64>,
    mode: BuilderMode,
    has_any: bool,
    hashes: Vec<u64>,
    blocks: Vec<[u8; BLOCK_SIZE]>,
}

impl BloomFilterBuilder {
    /// Creates a reusable Bloom filter builder with the given FPP, byte cap, and optional
    /// explicit distinct-value estimate.
    #[must_use]
    pub(crate) fn new(fpp: f64, max_bytes: u32, configured_ndv: Option<u64>) -> Self {
        Self {
            fpp,
            max_bytes,
            configured_ndv,
            mode: BuilderMode::Deferred,
            has_any: false,
            hashes: Vec::new(),
            blocks: Vec::new(),
        }
    }

    /// Resets the builder for a new column chunk while retaining allocated capacities.
    ///
    /// Pass `deferred = true` when the column starts with dictionary encoding active so
    /// zero Bloom bytes are touched unless dictionary encoding falls back.
    pub(crate) fn reset(&mut self, deferred: bool) {
        self.has_any = false;
        self.hashes.clear();
        self.blocks.clear();
        self.mode = if deferred {
            BuilderMode::Deferred
        } else if self.configured_ndv.is_some() {
            BuilderMode::Direct
        } else {
            BuilderMode::BufferedHashes
        };
    }

    /// Returns `true` while deferring hashing to the column's dictionary table.
    #[must_use]
    #[inline]
    pub(crate) const fn is_deferred(&self) -> bool {
        matches!(self.mode, BuilderMode::Deferred)
    }

    /// Transitions out of `Deferred` mode (called on dictionary abandonment/fallback before
    /// seeding the builder with existing dictionary entries).
    pub(crate) fn activate_from_deferred(&mut self) {
        if !matches!(self.mode, BuilderMode::Deferred) {
            return;
        }
        self.mode = if self.configured_ndv.is_some() {
            BuilderMode::Direct
        } else {
            BuilderMode::BufferedHashes
        };
    }

    /// Inserts one pre-computed `XXH64` seed-0 hash into the active builder.
    #[inline]
    pub(crate) fn insert_hash(&mut self, hash: u64) {
        debug_assert!(!matches!(self.mode, BuilderMode::Deferred));
        self.has_any = true;
        match self.mode {
            BuilderMode::Deferred => {}
            BuilderMode::Direct => {
                if self.blocks.is_empty() {
                    let ndv = self.configured_ndv.unwrap_or(1).max(1);
                    let bytes = optimal_sbbf_bytes(ndv, self.fpp, self.max_bytes);
                    self.blocks
                        .resize((bytes as usize) / BLOCK_SIZE, [0; BLOCK_SIZE]);
                }
                insert_hash_into_blocks(&mut self.blocks, hash);
            }
            BuilderMode::BufferedHashes => {
                if self.hashes.len() < BLOOM_BUFFER_HASH_LIMIT {
                    self.hashes.push(hash);
                } else {
                    self.promote_to_foldable(hash);
                }
            }
            BuilderMode::Foldable => {
                insert_hash_into_blocks(&mut self.blocks, hash);
            }
        }
    }

    /// Inserts a raw byte slice (`XXH64` seed 0).
    #[inline]
    pub(crate) fn insert_bytes(&mut self, bytes: &[u8]) {
        self.insert_hash(xxh64(bytes, 0));
    }

    /// Inserts a `FLOAT` value using its raw IEEE-754 LE bytes (never replacing `-0.0` with
    /// `+0.0`; when `-0.0` is seen, also inserts `+0.0` so SQL readers probing `+0.0` never
    /// get a false negative).
    #[inline]
    pub(crate) fn insert_f32(&mut self, value: f32) {
        self.insert_bytes(&value.to_le_bytes());
        if value.to_bits() == (-0.0_f32).to_bits() {
            self.insert_bytes(&0.0_f32.to_le_bytes());
        }
    }

    /// Inserts a `DOUBLE` value using its raw IEEE-754 LE bytes (also inserting `+0.0` when
    /// `-0.0` is seen).
    #[inline]
    pub(crate) fn insert_f64(&mut self, value: f64) {
        self.insert_bytes(&value.to_le_bytes());
        if value.to_bits() == (-0.0_f64).to_bits() {
            self.insert_bytes(&0.0_f64.to_le_bytes());
        }
    }

    /// Inserts a `FLOAT16` value using its raw 2-byte IEEE-754 LE bytes (also inserting
    /// `+0.0` when `-0.0` is seen).
    #[inline]
    pub(crate) fn insert_f16(&mut self, bits: u16) {
        self.insert_bytes(&bits.to_le_bytes());
        if bits == 0x8000 {
            self.insert_bytes(&0x0000_u16.to_le_bytes());
        }
    }

    /// Promotes `BufferedHashes` into a `Foldable` bitset capped at `max_bytes`.
    fn promote_to_foldable(&mut self, next_hash: u64) {
        let clamped_max = self.max_bytes.clamp(BLOOM_MIN_BYTES, BLOOM_MAX_BYTES);
        let max_pow2 = 1_u32 << clamped_max.ilog2();
        let num_blocks = (max_pow2 as usize) / BLOCK_SIZE;
        self.blocks.clear();
        self.blocks.resize(num_blocks, [0; BLOCK_SIZE]);
        for &h in &self.hashes {
            insert_hash_into_blocks(&mut self.blocks, h);
        }
        insert_hash_into_blocks(&mut self.blocks, next_hash);
        self.hashes.clear();
        self.mode = BuilderMode::Foldable;
    }

    /// Finalizes a `Deferred` (dictionary-only) Bloom filter using the exact dictionary
    /// cardinality `ndv`, calling `populate` to insert each unique entry once.
    ///
    /// Returns `None` when `ndv == 0` (all-null chunk).
    pub(crate) fn finish_deferred(
        &mut self,
        ndv: u64,
        populate: impl FnOnce(&mut Self),
    ) -> Option<Vec<u8>> {
        debug_assert!(matches!(self.mode, BuilderMode::Deferred));
        if ndv == 0 {
            return None;
        }
        let target_bytes = optimal_sbbf_bytes(ndv, self.fpp, self.max_bytes);
        self.blocks.clear();
        self.blocks
            .resize((target_bytes as usize) / BLOCK_SIZE, [0; BLOCK_SIZE]);
        self.mode = BuilderMode::Direct;
        self.has_any = false;
        populate(self);
        if !self.has_any {
            return None;
        }
        let mut out = Vec::new();
        encode_bloom_filter(&self.blocks, &mut out);
        Some(out)
    }

    /// Finalizes a non-deferred Bloom filter, folding down to the target FPP if needed, and
    /// returns the serialized `[BloomFilterHeader][bitset]` bytes (or `None` if all-null).
    pub(crate) fn finish(&mut self) -> Option<Vec<u8>> {
        if !self.finalize_blocks() {
            return None;
        }
        let mut out = Vec::new();
        encode_bloom_filter(&self.blocks, &mut out);
        Some(out)
    }

    /// Finalizes a deferred dictionary Bloom filter as encrypted
    /// `[GCM(BloomFilterHeader)][GCM(bitset)]`.
    #[cfg(feature = "encryption")]
    pub(crate) fn finish_from_dictionary_encrypted(
        &mut self,
        ndv: u64,
        populate: impl FnOnce(&mut Self),
        encryptor: &ColumnEncryptor,
        aad_buf: &mut Vec<u8>,
    ) -> Result<Option<Vec<u8>>, CryptoError> {
        if ndv == 0 {
            return Ok(None);
        }
        let target_bytes = optimal_sbbf_bytes(ndv, self.fpp, self.max_bytes);
        self.blocks.clear();
        self.blocks
            .resize((target_bytes as usize) / BLOCK_SIZE, [0; BLOCK_SIZE]);
        self.mode = BuilderMode::Direct;
        self.has_any = false;
        populate(self);
        if !self.has_any {
            return Ok(None);
        }
        let mut out = Vec::new();
        encode_bloom_filter_encrypted(&self.blocks, encryptor, aad_buf, &mut out)?;
        Ok(Some(out))
    }

    /// Finalizes a non-deferred Bloom filter as encrypted
    /// `[GCM(BloomFilterHeader)][GCM(bitset)]`.
    #[cfg(feature = "encryption")]
    pub(crate) fn finish_encrypted(
        &mut self,
        encryptor: &ColumnEncryptor,
        aad_buf: &mut Vec<u8>,
    ) -> Result<Option<Vec<u8>>, CryptoError> {
        if !self.finalize_blocks() {
            return Ok(None);
        }
        let mut out = Vec::new();
        encode_bloom_filter_encrypted(&self.blocks, encryptor, aad_buf, &mut out)?;
        Ok(Some(out))
    }

    fn finalize_blocks(&mut self) -> bool {
        if !self.has_any {
            return false;
        }
        match self.mode {
            BuilderMode::Deferred => false,
            BuilderMode::Direct => !self.blocks.is_empty(),
            BuilderMode::BufferedHashes => {
                self.hashes.sort_unstable();
                self.hashes.dedup();
                let ndv = self.hashes.len() as u64;
                if ndv == 0 {
                    return false;
                }
                let target_bytes = optimal_sbbf_bytes(ndv, self.fpp, self.max_bytes);
                self.blocks.clear();
                self.blocks
                    .resize((target_bytes as usize) / BLOCK_SIZE, [0; BLOCK_SIZE]);
                for &h in &self.hashes {
                    insert_hash_into_blocks(&mut self.blocks, h);
                }
                true
            }
            BuilderMode::Foldable => {
                let est_ndv = estimate_ndv_from_blocks(&self.blocks);
                if est_ndv == 0 {
                    return false;
                }
                let target_bytes = optimal_sbbf_bytes(est_ndv, self.fpp, self.max_bytes);
                let target_blocks = ((target_bytes as usize) / BLOCK_SIZE).min(self.blocks.len());
                fold_blocks_in_place(&mut self.blocks, target_blocks);
                true
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn builder_buffered_and_deferred_and_float_signed_zero_roundtrip() {
        let mut builder = BloomFilterBuilder::new(0.05, 1024 * 1024, None);
        builder.reset(false);
        builder.insert_bytes(b"hello");
        builder.insert_bytes(b"world");
        builder.insert_f32(-0.0_f32);
        builder.insert_f64(-0.0_f64);
        builder.insert_f16(0x8000);
        let bytes = builder.finish().expect("non-empty bloom filter");

        let filter = BloomFilter::decode(&bytes, &Limits::default()).expect("valid bloom");
        assert!(filter.might_contain_bytes(b"hello"));
        assert!(filter.might_contain_bytes(b"world"));
        assert!(filter.might_contain_f32(-0.0_f32));
        assert!(filter.might_contain_f32(0.0_f32));
        assert!(filter.might_contain_f64(-0.0_f64));
        assert!(filter.might_contain_f64(0.0_f64));
        assert!(filter.might_contain_bytes(&0x8000_u16.to_le_bytes()));
        assert!(filter.might_contain_bytes(&0x0000_u16.to_le_bytes()));

        // All-null chunk omits Bloom filter.
        builder.reset(false);
        assert!(builder.finish().is_none());
        builder.reset(true);
        assert!(builder.finish_deferred(0, |_| {}).is_none());
    }

    #[test]
    fn builder_promotes_and_folds_above_buffer_limit() {
        let mut builder = BloomFilterBuilder::new(0.05, 1024 * 1024, None);
        builder.reset(false);
        // Insert 5,000 values with only 500 distinct values -> promotes to 1 MiB Foldable,
        // then popcount estimates ~500 NDV and folds down to 512..1024 B!
        for i in 0..5_000_i32 {
            let v = i % 500;
            builder.insert_bytes(&v.to_le_bytes());
        }
        let bytes = builder.finish().expect("folded bloom");
        let filter = BloomFilter::decode(&bytes, &Limits::default()).expect("valid folded bloom");
        assert!(
            filter.bitset_size() <= 4096,
            "expected folding from 1 MiB down to <= 4 KiB, got {}",
            filter.bitset_size()
        );
        for v in 0..500_i32 {
            assert!(filter.might_contain_i32(v), "false negative for {v}");
        }
    }

    proptest! {
        #[test]
        fn proptest_adjacent_pair_folding_is_bit_exact(
            hashes in prop::collection::vec(any::<u64>(), 1..128),
            start_pow in 1_u32..7,
            fold_steps in 0_u32..6,
        ) {
            let start_blocks = 1_usize << start_pow;
            let target_pow = start_pow.saturating_sub(fold_steps);
            let target_blocks = 1_usize << target_pow;

            let mut folded = vec![[0_u8; BLOCK_SIZE]; start_blocks];
            let mut direct = vec![[0_u8; BLOCK_SIZE]; target_blocks];
            for &h in &hashes {
                insert_hash_into_blocks(&mut folded, h);
                insert_hash_into_blocks(&mut direct, h);
            }
            fold_blocks_in_place(&mut folded, target_blocks);
            prop_assert_eq!(&folded, &direct);

            let mut encoded = Vec::new();
            encode_bloom_filter(&folded, &mut encoded);
            let decoded = BloomFilter::decode(&encoded, &Limits::default()).unwrap();
            for &h in &hashes {
                prop_assert!(decoded.might_contain_hash(h));
            }
        }
    }
}
