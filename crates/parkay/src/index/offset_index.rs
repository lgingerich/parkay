//! `OffsetIndex` and `PageLocation` Thrift wire decoder.

use std::ops::Range;

#[cfg(feature = "encryption")]
use crate::crypto::ColumnDecryptor;
use crate::errors::{IndexError, IndexStructure};
use crate::limits::Limits;
use crate::thrift::{
    CompactReader, CompactWriter, ElementType, FieldType, Seen, decode_struct, read_list_len,
    read_non_negative_i64,
};

/// Minimum Thrift compact-protocol byte length of a valid `PageLocation` struct:
/// three required fields (tag + 1-byte varint each = 6 bytes) plus the stop byte.
const PAGE_LOCATION_ENCODED_SIZE_MIN: usize = 7;

/// File location and starting row of one data page inside a column chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageLocation {
    offset: u64,
    compressed_size: u32,
    first_row_index: u64,
}

impl PageLocation {
    /// Creates a new [`PageLocation`] for serialization into an `OffsetIndex`.
    #[must_use]
    pub(crate) const fn new(offset: u64, compressed_size: u32, first_row_index: u64) -> Self {
        Self {
            offset,
            compressed_size,
            first_row_index,
        }
    }

    /// Byte offset of the page header in the file.
    #[must_use]
    pub const fn offset(&self) -> u64 {
        self.offset
    }

    /// Serialized size of the page in bytes, including its `PageHeader`.
    #[must_use]
    pub const fn compressed_size(&self) -> u32 {
        self.compressed_size
    }

    /// Zero-based index within the row group of the page's first row.
    #[must_use]
    pub const fn first_row_index(&self) -> u64 {
        self.first_row_index
    }
}

/// Decoded `OffsetIndex` for one column chunk, backed by caller-owned reusable buffers.
#[derive(Debug, Default)]
pub struct OffsetIndex {
    locations: Vec<PageLocation>,
    unencoded_byte_array_data_bytes: Vec<u64>,
    has_unencoded_byte_array_data_bytes: bool,
}

impl OffsetIndex {
    /// Creates an empty, reusable `OffsetIndex` buffer.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            locations: Vec::new(),
            unencoded_byte_array_data_bytes: Vec::new(),
            has_unencoded_byte_array_data_bytes: false,
        }
    }

    /// Clears the buffer and decodes a serialized Thrift `OffsetIndex` from `bytes`.
    ///
    /// Validates page-location offsets, sizes, non-overlapping monotonicity, non-empty
    /// coverage starting at row 0 for non-empty row groups, strictly increasing row
    /// indices below `row_group_row_count`, and optional
    /// `unencoded_byte_array_data_bytes` length and non-negativity. On error, leaves
    /// `self` empty while preserving allocated capacity.
    ///
    /// # Errors
    ///
    /// Returns [`IndexError`] if `bytes` exceeds [`Limits::page_index_size_max`], is not
    /// valid Thrift, lacks a required field, repeats a field, or violates any format
    /// invariant.
    pub fn decode(
        &mut self,
        bytes: &[u8],
        row_group_row_count: u64,
        limits: &Limits,
    ) -> Result<(), IndexError> {
        self.clear();
        if let Err(error) = self.decode_inner(bytes, row_group_row_count, limits) {
            self.clear();
            return Err(error);
        }
        Ok(())
    }

    /// Clears the buffer, decrypts an AES-GCM `OffsetIndex` module from `bytes`, and
    /// decodes the resulting Thrift `OffsetIndex`.
    ///
    /// On error, leaves `self` empty while preserving allocated capacity.
    ///
    /// # Errors
    ///
    /// Returns [`IndexError`] if `bytes` exceeds [`Limits::page_index_size_max`],
    /// decryption or authentication fails, or the decrypted payload is invalid Thrift.
    #[cfg(feature = "encryption")]
    pub fn decode_encrypted(
        &mut self,
        bytes: &[u8],
        row_group_row_count: u64,
        limits: &Limits,
        decryptor: &ColumnDecryptor,
    ) -> Result<(), IndexError> {
        self.clear();
        super::check_page_index_size(bytes, limits)?;
        let mut aad_buf = Vec::new();
        let mut plaintext = Vec::new();
        decryptor.decrypt_offset_index(bytes, &mut aad_buf, &mut plaintext)?;
        self.decode(&plaintext, row_group_row_count, limits)
    }

    /// Number of data pages in this `OffsetIndex`.
    #[must_use]
    pub fn page_count(&self) -> u32 {
        debug_assert!(u32::try_from(self.locations.len()).is_ok());
        self.locations.len() as u32
    }

    /// The decoded page locations, ordered by increasing file offset and row index.
    #[must_use]
    pub fn locations(&self) -> &[PageLocation] {
        &self.locations
    }

    /// Row range `[first_row_index, next_first_row_index)` for `page` within a row group
    /// of `row_group_row_count` rows, or `None` if `page` is out of bounds (or
    /// `row_group_row_count` precedes the page's starting row).
    #[must_use]
    pub fn page_row_range(&self, page: u32, row_group_row_count: u64) -> Option<Range<u64>> {
        let page = page as usize;
        let start = self.locations.get(page)?.first_row_index;
        let end = self
            .locations
            .get(page + 1)
            .map_or(row_group_row_count, |next| next.first_row_index);
        if start <= end { Some(start..end) } else { None }
    }

    /// Per-page unencoded byte-array payload sizes, if present in the `OffsetIndex`.
    #[must_use]
    pub fn unencoded_byte_array_data_bytes(&self) -> Option<&[u64]> {
        self.has_unencoded_byte_array_data_bytes
            .then_some(self.unencoded_byte_array_data_bytes.as_slice())
    }

    fn clear(&mut self) {
        self.locations.clear();
        self.unencoded_byte_array_data_bytes.clear();
        self.has_unencoded_byte_array_data_bytes = false;
    }

    fn decode_inner(
        &mut self,
        bytes: &[u8],
        row_group_row_count: u64,
        limits: &Limits,
    ) -> Result<(), IndexError> {
        super::check_page_index_size(bytes, limits)?;

        let mut reader = CompactReader::new(bytes, 0);
        let mut seen = Seen::new();
        let mut page_locations_offset = 0_u32;
        decode_struct!(
            &mut reader,
            seen,
            |field, offset| IndexError::DuplicateField {
                structure: IndexStructure::OffsetIndex,
                field,
                offset,
            },
            {
                1: FieldType::List => {
                    page_locations_offset = reader.offset();
                    decode_page_locations(&mut reader, row_group_row_count, &mut self.locations)?;
                },
                2: FieldType::List => {
                    self.has_unencoded_byte_array_data_bytes = true;
                    super::decode_non_negative_i64_list(
                        &mut reader,
                        IndexStructure::OffsetIndex,
                        2,
                        &mut self.unencoded_byte_array_data_bytes,
                    )?;
                },
            }
        );

        seen.require(&[1], |field| IndexError::MissingField {
            structure: IndexStructure::OffsetIndex,
            field,
        })?;

        if row_group_row_count > 0 && self.locations.is_empty() {
            return Err(IndexError::InvalidValue {
                structure: IndexStructure::OffsetIndex,
                field: 1,
                offset: page_locations_offset,
            });
        }

        if self.has_unencoded_byte_array_data_bytes
            && self.unencoded_byte_array_data_bytes.len() != self.locations.len()
        {
            return Err(IndexError::LengthMismatch {
                structure: IndexStructure::OffsetIndex,
                field: 2,
                expected: self.locations.len() as u32,
                found: self.unencoded_byte_array_data_bytes.len() as u32,
            });
        }

        Ok(())
    }
}

fn decode_page_locations(
    reader: &mut CompactReader<'_>,
    row_group_row_count: u64,
    out: &mut Vec<PageLocation>,
) -> Result<(), IndexError> {
    let count = read_list_len(reader, ElementType::Struct, |offset| {
        IndexError::InvalidValue {
            structure: IndexStructure::OffsetIndex,
            field: 1,
            offset,
        }
    })?;

    out.reserve(super::bounded_list_reserve(
        count,
        reader.remaining_size(),
        PAGE_LOCATION_ENCODED_SIZE_MIN,
    ));
    let mut prev_end: Option<u64> = None;
    let mut prev_first_row: Option<u64> = None;

    for _ in 0..count {
        let entry_offset = reader.offset();
        let invalid = |field| IndexError::InvalidValue {
            structure: IndexStructure::PageLocation,
            field,
            offset: entry_offset,
        };
        let location = decode_page_location(reader)?;

        let Some(end) = location
            .offset
            .checked_add(u64::from(location.compressed_size))
        else {
            return Err(invalid(2));
        };

        if let Some(previous_end) = prev_end
            && location.offset < previous_end
        {
            return Err(invalid(1));
        }

        if location.first_row_index >= row_group_row_count {
            return Err(invalid(3));
        }

        if let Some(previous_row) = prev_first_row {
            if location.first_row_index <= previous_row {
                return Err(invalid(3));
            }
        } else if location.first_row_index != 0 {
            return Err(invalid(3));
        }

        prev_end = Some(end);
        prev_first_row = Some(location.first_row_index);
        out.push(location);
    }

    Ok(())
}

fn decode_page_location(reader: &mut CompactReader<'_>) -> Result<PageLocation, IndexError> {
    let mut seen = Seen::new();
    let mut offset = 0_u64;
    let mut compressed_size = 0_u32;
    let mut first_row_index = 0_u64;

    decode_struct!(
        reader,
        seen,
        |field, pos| IndexError::DuplicateField {
            structure: IndexStructure::PageLocation,
            field,
            offset: pos,
        },
        {
            1: FieldType::I64 => {
                offset = read_non_negative_i64(reader, |pos| IndexError::InvalidValue {
                    structure: IndexStructure::PageLocation,
                    field: 1,
                    offset: pos,
                })?;
            },
            2: FieldType::I32 => {
                let start = reader.offset();
                let raw = reader.read_i32()?;
                if raw <= 0 {
                    return Err(IndexError::InvalidValue {
                        structure: IndexStructure::PageLocation,
                        field: 2,
                        offset: start,
                    });
                }
                compressed_size = raw.cast_unsigned();
            },
            3: FieldType::I64 => {
                first_row_index = read_non_negative_i64(reader, |pos| IndexError::InvalidValue {
                    structure: IndexStructure::PageLocation,
                    field: 3,
                    offset: pos,
                })?;
            },
        }
    );

    seen.require(&[1, 2, 3], |field| IndexError::MissingField {
        structure: IndexStructure::PageLocation,
        field,
    })?;

    Ok(PageLocation {
        offset,
        compressed_size,
        first_row_index,
    })
}

/// Encodes an `OffsetIndex` Thrift struct into `out`.
///
/// Each [`PageLocation`] must satisfy `offset <= i64::MAX`, `1 <= compressed_size <= i32::MAX`,
/// and `first_row_index <= i64::MAX`. If `unencoded_byte_array_data_bytes` is `Some`, its
/// length must equal `locations.len()`.
pub(crate) fn encode_offset_index(
    locations: &[PageLocation],
    unencoded_byte_array_data_bytes: Option<&[u64]>,
    out: &mut Vec<u8>,
) {
    if let Some(sizes) = unencoded_byte_array_data_bytes {
        debug_assert_eq!(sizes.len(), locations.len());
    }
    CompactWriter::new(out).write_struct(|s| {
        s.field_list(1, ElementType::Struct, locations.len(), |w| {
            for loc in locations {
                debug_assert!(i64::try_from(loc.offset).is_ok());
                debug_assert!(
                    loc.compressed_size > 0 && i32::try_from(loc.compressed_size).is_ok()
                );
                debug_assert!(i64::try_from(loc.first_row_index).is_ok());
                w.write_struct(|p| {
                    p.field_i64(1, loc.offset.cast_signed());
                    p.field_i32(2, loc.compressed_size.cast_signed());
                    p.field_i64(3, loc.first_row_index.cast_signed());
                });
            }
        });
        if let Some(sizes) = unencoded_byte_array_data_bytes {
            s.field_list(2, ElementType::I64, sizes.len(), |w| {
                for &sz in sizes {
                    debug_assert!(i64::try_from(sz).is_ok());
                    w.write_i64(sz.cast_signed());
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::thrift::test_support::{Value as ThriftValue, encode};

    fn encode_offset_index(pages: &[(i64, i32, i64)]) -> Vec<u8> {
        let locations = pages
            .iter()
            .map(|&(offset, compressed_size, first_row_index)| {
                ThriftValue::Struct(vec![
                    (1, ThriftValue::I64(offset)),
                    (2, ThriftValue::I32(compressed_size)),
                    (3, ThriftValue::I64(first_row_index)),
                ])
            })
            .collect();
        let mut out = Vec::new();
        encode(
            &ThriftValue::Struct(vec![(1, ThriftValue::List(ElementType::Struct, locations))]),
            &mut out,
        );
        out
    }

    #[test]
    fn empty_page_locations_rejected_on_non_empty_row_group() {
        let empty = encode_offset_index(&[]);
        let mut index = OffsetIndex::new();

        // Empty row group with empty page_locations remains valid.
        assert_eq!(index.decode(&empty, 0, &Limits::default()), Ok(()));
        assert_eq!(index.page_count(), 0);

        // Non-empty row group with empty page_locations must be rejected.
        assert!(matches!(
            index.decode(&empty, 1, &Limits::default()),
            Err(IndexError::InvalidValue {
                structure: IndexStructure::OffsetIndex,
                field: 1,
                ..
            })
        ));
        assert_eq!(index.page_count(), 0);
    }

    #[test]
    fn nonzero_first_page_row_index_rejected() {
        let single_gap = encode_offset_index(&[(100, 50, 1)]);
        let multi_gap = encode_offset_index(&[(100, 50, 5), (150, 50, 10)]);
        let mut index = OffsetIndex::new();

        for bytes in [&single_gap, &multi_gap] {
            assert!(matches!(
                index.decode(bytes, 20, &Limits::default()),
                Err(IndexError::InvalidValue {
                    structure: IndexStructure::PageLocation,
                    field: 3,
                    ..
                })
            ));
            assert_eq!(index.page_count(), 0);
        }
    }

    #[test]
    fn encode_offset_index_roundtrips() {
        let locs = [
            PageLocation::new(4, 120, 0),
            PageLocation::new(124, 240, 100),
            PageLocation::new(364, 80, 250),
        ];
        let sizes = [512_u64, 1024, 256];
        let mut buf = Vec::new();
        super::encode_offset_index(&locs, Some(&sizes), &mut buf);

        let mut decoded = OffsetIndex::new();
        assert_eq!(decoded.decode(&buf, 300, &Limits::default()), Ok(()));
        assert_eq!(decoded.locations(), &locs);
        assert_eq!(
            decoded.unencoded_byte_array_data_bytes(),
            Some(sizes.as_slice())
        );

        buf.clear();
        super::encode_offset_index(&locs, None, &mut buf);
        assert_eq!(decoded.decode(&buf, 300, &Limits::default()), Ok(()));
        assert_eq!(decoded.locations(), &locs);
        assert_eq!(decoded.unencoded_byte_array_data_bytes(), None);
    }

    #[test]
    fn bogus_ten_million_page_location_header_does_not_amplify_allocation() {
        // Craft a 10 MiB payload (well within the default 128 MiB `page_index_size_max`)
        // whose `page_locations` list header claims 10,000,000 structs followed by `0x00`
        // stop bytes. Without a reservation cap, `out.reserve(10_000_000)` would allocate
        // 240 MiB before entry 0 even fails with `MissingField`.
        let claimed = 10_000_000_usize;
        let mut payload = Vec::with_capacity(claimed + 16);
        // Field 1: List<Struct> with large size >= 15 (`0xFC` + varint).
        payload.push(0x19);
        payload.push(0xFC);
        let mut n = claimed as u64;
        loop {
            let mut byte = (n & 0x7F) as u8;
            n >>= 7;
            if n != 0 {
                byte |= 0x80;
            }
            payload.push(byte);
            if n == 0 {
                break;
            }
        }
        payload.resize(payload.len() + claimed, 0x00);

        let mut index = OffsetIndex::new();
        assert_eq!(
            index.decode(&payload, 100, &Limits::default()),
            Err(IndexError::MissingField {
                structure: IndexStructure::PageLocation,
                field: 1,
            })
        );
        assert!(
            index.locations.capacity() <= super::super::INITIAL_LIST_RESERVE_MAX,
            "locations capacity {} exceeded cap",
            index.locations.capacity()
        );
    }
}
