//! `ColumnIndex` Thrift wire decoder with flat-slab min/max storage.

use crate::errors::{IndexError, IndexStructure};
use crate::limits::Limits;
use crate::pruning::offset_index::decode_non_negative_i64_list;
use crate::thrift::{CompactReader, ElementType, FieldType, Seen, decode_struct, read_enum};
use crate::types::BoundaryOrder;

/// Flat contiguous byte slab holding one `list<binary>` without per-element allocations.
///
/// `offsets` has length `count + 1` when populated (`offsets[0] == 0`), and entry `i`
/// occupies `data[offsets[i]..offsets[i + 1]]`.
#[derive(Debug, Default)]
struct ValueSlab {
    data: Vec<u8>,
    offsets: Vec<u32>,
}

impl ValueSlab {
    const fn new() -> Self {
        Self {
            data: Vec::new(),
            offsets: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.data.clear();
        self.offsets.clear();
    }

    fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    fn get(&self, index: usize) -> Option<&[u8]> {
        let start = *self.offsets.get(index)? as usize;
        let end = *self.offsets.get(index + 1)? as usize;
        self.data.get(start..end)
    }

    fn decode(&mut self, reader: &mut CompactReader<'_>, field: u8) -> Result<(), IndexError> {
        let list_offset = reader.offset();
        let header = reader.read_list_header()?;
        if header.size() > 0 && header.element_type() != ElementType::Binary {
            return Err(IndexError::InvalidValue {
                structure: IndexStructure::ColumnIndex,
                field,
                offset: list_offset,
            });
        }
        self.offsets.reserve(header.size() as usize + 1);
        self.offsets.push(0);
        for _ in 0..header.size() {
            let value = reader.read_binary()?;
            self.data.extend_from_slice(value);
            debug_assert!(u32::try_from(self.data.len()).is_ok());
            self.offsets.push(self.data.len() as u32);
        }
        Ok(())
    }
}

/// Decoded `ColumnIndex` for one column chunk, backed by caller-owned reusable flat
/// buffers.
#[derive(Debug)]
pub struct ColumnIndex {
    null_pages: Vec<bool>,
    min_values: ValueSlab,
    max_values: ValueSlab,
    boundary_order: BoundaryOrder,
    null_counts: Vec<u64>,
    has_null_counts: bool,
    nan_counts: Vec<u64>,
    has_nan_counts: bool,
}

impl ColumnIndex {
    /// Creates an empty, reusable `ColumnIndex` buffer.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            null_pages: Vec::new(),
            min_values: ValueSlab::new(),
            max_values: ValueSlab::new(),
            boundary_order: BoundaryOrder::Unordered,
            null_counts: Vec::new(),
            has_null_counts: false,
            nan_counts: Vec::new(),
            has_nan_counts: false,
        }
    }

    /// Clears the buffer and decodes a serialized Thrift `ColumnIndex` from `bytes`.
    ///
    /// Validates required fields, `BoundaryOrder`, matching list lengths, and non-negative
    /// optional `null_counts` / `nan_counts`. Histogram fields (6–7) and unknown fields
    /// are skipped cleanly. On error, leaves `self` empty while preserving allocated
    /// capacity.
    ///
    /// # Errors
    ///
    /// Returns [`IndexError`] if `bytes` exceeds [`Limits::page_index_size_max`], is not
    /// valid Thrift, lacks a required field, repeats a field, or violates any format
    /// invariant.
    pub fn decode(&mut self, bytes: &[u8], limits: &Limits) -> Result<(), IndexError> {
        self.clear();
        if let Err(error) = self.decode_inner(bytes, limits) {
            self.clear();
            return Err(error);
        }
        Ok(())
    }

    /// Number of data pages described by this `ColumnIndex`.
    #[must_use]
    pub fn page_count(&self) -> usize {
        self.null_pages.len()
    }

    /// Whether the page min/max bounds are ordered, and in which direction.
    #[must_use]
    pub const fn boundary_order(&self) -> BoundaryOrder {
        self.boundary_order
    }

    /// Whether `page` contains only null values. Returns `false` if `page` is out of
    /// bounds.
    #[must_use]
    pub fn is_null_page(&self, page: usize) -> bool {
        self.null_pages.get(page).copied().unwrap_or(false)
    }

    /// Encoded lower bound for `page`, or `None` if `page` is out of bounds or all-null.
    #[must_use]
    pub fn min_value(&self, page: usize) -> Option<&[u8]> {
        if *self.null_pages.get(page)? {
            return None;
        }
        self.min_values.get(page)
    }

    /// Encoded upper bound for `page`, or `None` if `page` is out of bounds or all-null.
    #[must_use]
    pub fn max_value(&self, page: usize) -> Option<&[u8]> {
        if *self.null_pages.get(page)? {
            return None;
        }
        self.max_values.get(page)
    }

    /// Number of null values in `page`, if `null_counts` was present and `page` is in
    /// bounds.
    #[must_use]
    pub fn null_count(&self, page: usize) -> Option<u64> {
        if !self.has_null_counts {
            return None;
        }
        self.null_counts.get(page).copied()
    }

    /// Number of NaN values in `page`, if `nan_counts` was present and `page` is in
    /// bounds.
    #[must_use]
    pub fn nan_count(&self, page: usize) -> Option<u64> {
        if !self.has_nan_counts {
            return None;
        }
        self.nan_counts.get(page).copied()
    }

    fn clear(&mut self) {
        self.null_pages.clear();
        self.min_values.clear();
        self.max_values.clear();
        self.boundary_order = BoundaryOrder::Unordered;
        self.null_counts.clear();
        self.has_null_counts = false;
        self.nan_counts.clear();
        self.has_nan_counts = false;
    }

    fn decode_inner(&mut self, bytes: &[u8], limits: &Limits) -> Result<(), IndexError> {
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
                structure: IndexStructure::ColumnIndex,
                field,
                offset,
            },
            {
                1: FieldType::List => {
                    decode_bool_list(&mut reader, &mut self.null_pages)?;
                },
                2: FieldType::List => {
                    self.min_values.decode(&mut reader, 2)?;
                },
                3: FieldType::List => {
                    self.max_values.decode(&mut reader, 3)?;
                },
                4: FieldType::I32 => {
                    self.boundary_order = read_enum(
                        &mut reader,
                        BoundaryOrder::from_code,
                        |offset| IndexError::InvalidValue {
                            structure: IndexStructure::ColumnIndex,
                            field: 4,
                            offset,
                        },
                    )?;
                },
                5: FieldType::List => {
                    self.has_null_counts = true;
                    decode_non_negative_i64_list(
                        &mut reader,
                        IndexStructure::ColumnIndex,
                        5,
                        &mut self.null_counts,
                    )?;
                },
                8: FieldType::List => {
                    self.has_nan_counts = true;
                    decode_non_negative_i64_list(
                        &mut reader,
                        IndexStructure::ColumnIndex,
                        8,
                        &mut self.nan_counts,
                    )?;
                },
            }
        );

        seen.require(&[1, 2, 3, 4], |field| IndexError::MissingField {
            structure: IndexStructure::ColumnIndex,
            field,
        })?;

        let page_count = self.null_pages.len();
        check_list_len(2, page_count, self.min_values.len())?;
        check_list_len(3, page_count, self.max_values.len())?;
        if self.has_null_counts {
            check_list_len(5, page_count, self.null_counts.len())?;
        }
        if self.has_nan_counts {
            check_list_len(8, page_count, self.nan_counts.len())?;
        }

        Ok(())
    }
}

impl Default for ColumnIndex {
    fn default() -> Self {
        Self::new()
    }
}

fn decode_bool_list(reader: &mut CompactReader<'_>, out: &mut Vec<bool>) -> Result<(), IndexError> {
    let list_offset = reader.offset();
    let header = reader.read_list_header()?;
    if header.size() > 0 && header.element_type() != ElementType::Bool {
        return Err(IndexError::InvalidValue {
            structure: IndexStructure::ColumnIndex,
            field: 1,
            offset: list_offset,
        });
    }
    out.reserve(header.size() as usize);
    for _ in 0..header.size() {
        out.push(reader.read_bool_element()?);
    }
    Ok(())
}

fn check_list_len(field: u8, expected: usize, found: usize) -> Result<(), IndexError> {
    if found != expected {
        return Err(IndexError::LengthMismatch {
            structure: IndexStructure::ColumnIndex,
            field,
            expected: expected as u32,
            found: found as u32,
        });
    }
    Ok(())
}
