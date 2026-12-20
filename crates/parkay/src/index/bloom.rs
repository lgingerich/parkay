//! Split-Block Bloom Filter (`BloomFilterHeader` + SBBF) decoder and prober.
//!
//! Decodes the Thrift `BloomFilterHeader` and provides a zero-copy, zero-allocation
//! borrowed view ([`BloomFilter`]) over the validated 256-bit Split-Block Bloom Filter
//! (SBBF) bitset using `XXH64` (seed 0), as defined by the Parquet specification.

use xxhash_rust::xxh64::xxh64;

#[cfg(feature = "encryption")]
use crate::crypto::{ColumnDecryptor, GCM_FRAME_OVERHEAD, SIZE_PREFIX_LEN};
use crate::errors::{IndexError, IndexStructure};
use crate::limits::Limits;
use crate::thrift::{CompactReader, FieldCursor, FieldType, Seen, decode_struct};

/// Size of one SBBF block in bytes (eight 32-bit words = 256 bits).
const BLOCK_SIZE: usize = 32;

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
