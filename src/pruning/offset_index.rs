//! `OffsetIndex` and `PageLocation` Thrift wire decoder.

use std::ops::Range;

use crate::errors::{IndexError, IndexStructure};
use crate::limits::Limits;
use crate::thrift::{
    CompactReader, ElementType, FieldType, Seen, decode_struct, read_non_negative_i64,
};

/// File location and starting row of one data page inside a column chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageLocation {
    offset: u64,
    compressed_size: u32,
    first_row_index: u64,
}

impl PageLocation {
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
    /// Validates page-location offsets, sizes, non-overlapping monotonicity, strictly
    /// increasing row indices below `row_group_row_count`, and optional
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

    /// Number of data pages in this `OffsetIndex`.
    #[must_use]
    pub fn page_count(&self) -> usize {
        self.locations.len()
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
    pub fn page_row_range(&self, page: usize, row_group_row_count: u64) -> Option<Range<u64>> {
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
        let limit = limits.page_index_size_max();
        if bytes.len() > limit as usize {
            return Err(IndexError::TooLarge {
                size: bytes.len() as u64,
                limit,
            });
        }

        let mut reader = CompactReader::new(bytes, 0);
        let mut seen = Seen::new();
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
                    decode_page_locations(&mut reader, row_group_row_count, &mut self.locations)?;
                },
                2: FieldType::List => {
                    self.has_unencoded_byte_array_data_bytes = true;
                    decode_non_negative_i64_list(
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
    let list_offset = reader.offset();
    let header = reader.read_list_header()?;
    if header.size() > 0 && header.element_type() != ElementType::Struct {
        return Err(IndexError::InvalidValue {
            structure: IndexStructure::OffsetIndex,
            field: 1,
            offset: list_offset,
        });
    }

    out.reserve(header.size() as usize);
    let mut prev_end: Option<u64> = None;
    let mut prev_first_row: Option<u64> = None;

    for _ in 0..header.size() {
        let entry_offset = reader.offset();
        let location = decode_page_location(reader)?;

        let Some(end) = location
            .offset
            .checked_add(u64::from(location.compressed_size))
        else {
            return Err(IndexError::InvalidValue {
                structure: IndexStructure::PageLocation,
                field: 2,
                offset: entry_offset,
            });
        };

        if let Some(previous_end) = prev_end
            && location.offset < previous_end
        {
            return Err(IndexError::InvalidValue {
                structure: IndexStructure::PageLocation,
                field: 1,
                offset: entry_offset,
            });
        }

        if location.first_row_index >= row_group_row_count {
            return Err(IndexError::InvalidValue {
                structure: IndexStructure::PageLocation,
                field: 3,
                offset: entry_offset,
            });
        }

        if let Some(previous_row) = prev_first_row
            && location.first_row_index <= previous_row
        {
            return Err(IndexError::InvalidValue {
                structure: IndexStructure::PageLocation,
                field: 3,
                offset: entry_offset,
            });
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

pub(super) fn decode_non_negative_i64_list(
    reader: &mut CompactReader<'_>,
    structure: IndexStructure,
    field: u8,
    out: &mut Vec<u64>,
) -> Result<(), IndexError> {
    let list_offset = reader.offset();
    let header = reader.read_list_header()?;
    if header.size() > 0 && header.element_type() != ElementType::I64 {
        return Err(IndexError::InvalidValue {
            structure,
            field,
            offset: list_offset,
        });
    }
    out.reserve(header.size() as usize);
    for _ in 0..header.size() {
        let value = read_non_negative_i64(reader, |pos| IndexError::InvalidValue {
            structure,
            field,
            offset: pos,
        })?;
        out.push(value);
    }
    Ok(())
}
