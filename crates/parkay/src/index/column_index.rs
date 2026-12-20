//! `ColumnIndex` Thrift wire decoder with flat-slab min/max storage.

#[cfg(feature = "encryption")]
use crate::crypto::ColumnDecryptor;
use crate::errors::{IndexError, IndexStructure};
use crate::limits::Limits;
use crate::thrift::{
    CompactReader, CompactWriter, ElementType, FieldType, Seen, decode_struct, read_enum,
    read_list_len,
};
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
        let count = read_list_len(reader, ElementType::Binary, |offset| {
            IndexError::InvalidValue {
                structure: IndexStructure::ColumnIndex,
                field,
                offset,
            }
        })?;
        self.offsets.reserve(
            super::bounded_list_reserve(count, reader.remaining_size(), 1).saturating_add(1),
        );
        self.offsets.push(0);
        for _ in 0..count {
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
    has_null_pages: bool,
    min_values: ValueSlab,
    max_values: ValueSlab,
    boundary_order: BoundaryOrder,
    null_counts: Vec<u64>,
    nan_counts: Vec<u64>,
    repetition_level_histograms: Vec<u64>,
    repetition_level_histogram_stride: u32,
    definition_level_histograms: Vec<u64>,
    definition_level_histogram_stride: u32,
}

impl ColumnIndex {
    /// Creates an empty, reusable `ColumnIndex` buffer.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            null_pages: Vec::new(),
            has_null_pages: false,
            min_values: ValueSlab::new(),
            max_values: ValueSlab::new(),
            boundary_order: BoundaryOrder::Unordered,
            null_counts: Vec::new(),
            nan_counts: Vec::new(),
            repetition_level_histograms: Vec::new(),
            repetition_level_histogram_stride: 0,
            definition_level_histograms: Vec::new(),
            definition_level_histogram_stride: 0,
        }
    }

    /// Clears the buffer and decodes a serialized Thrift `ColumnIndex` from `bytes`.
    ///
    /// Validates required fields, `BoundaryOrder`, matching list lengths, non-negative
    /// optional `null_counts` / `nan_counts`, and level-histogram strides (fields 6–7).
    /// Unknown fields are skipped cleanly. On error, leaves `self` empty while preserving
    /// allocated capacity.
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

    /// Clears the buffer, decrypts an AES-GCM `ColumnIndex` module from `bytes`, and
    /// decodes the resulting Thrift `ColumnIndex`.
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
        limits: &Limits,
        decryptor: &ColumnDecryptor,
    ) -> Result<(), IndexError> {
        self.clear();
        super::check_page_index_size(bytes, limits)?;
        let mut aad_buf = Vec::new();
        let mut plaintext = Vec::new();
        decryptor.decrypt_column_index(bytes, &mut aad_buf, &mut plaintext)?;
        self.decode(&plaintext, limits)
    }

    /// Number of data pages described by this `ColumnIndex`.
    #[must_use]
    pub fn page_count(&self) -> u32 {
        debug_assert!(u32::try_from(self.null_pages.len()).is_ok());
        self.null_pages.len() as u32
    }

    /// Whether the page min/max bounds are ordered, and in which direction.
    #[must_use]
    pub const fn boundary_order(&self) -> BoundaryOrder {
        self.boundary_order
    }

    /// Whether `page` contains only null values. Returns `false` if `page` is out of
    /// bounds.
    #[must_use]
    pub fn is_null_page(&self, page: u32) -> bool {
        self.null_pages.get(page as usize).copied().unwrap_or(false)
    }

    /// Encoded lower bound for `page`, or `None` if `page` is out of bounds or all-null.
    #[must_use]
    pub fn min_value(&self, page: u32) -> Option<&[u8]> {
        let page = page as usize;
        if *self.null_pages.get(page)? {
            return None;
        }
        self.min_values.get(page)
    }

    /// Encoded upper bound for `page`, or `None` if `page` is out of bounds or all-null.
    #[must_use]
    pub fn max_value(&self, page: u32) -> Option<&[u8]> {
        let page = page as usize;
        if *self.null_pages.get(page)? {
            return None;
        }
        self.max_values.get(page)
    }

    /// Number of null values in `page`, if `null_counts` was present and `page` is in
    /// bounds.
    #[must_use]
    pub fn null_count(&self, page: u32) -> Option<u64> {
        self.null_counts.get(page as usize).copied()
    }

    /// Number of NaN values in `page`, if `nan_counts` was present and `page` is in
    /// bounds.
    #[must_use]
    pub fn nan_count(&self, page: u32) -> Option<u64> {
        self.nan_counts.get(page as usize).copied()
    }

    /// Returns `true` when `nan_counts` is present for every page and every count is zero.
    #[must_use]
    pub fn all_pages_nan_free(&self) -> bool {
        !self.null_pages.is_empty()
            && self.nan_counts.len() == self.null_pages.len()
            && self.nan_counts.iter().all(|&count| count == 0)
    }

    /// Repetition level histogram for `page` (`max_repetition_level + 1` buckets), if
    /// `repetition_level_histograms` was present, non-empty, and `page` is in bounds.
    #[must_use]
    pub fn repetition_level_histogram(&self, page: u32) -> Option<&[u64]> {
        histogram_slice(
            &self.repetition_level_histograms,
            self.repetition_level_histogram_stride,
            page,
        )
    }

    /// Definition level histogram for `page` (`max_definition_level + 1` buckets), if
    /// `definition_level_histograms` was present, non-empty, and `page` is in bounds.
    #[must_use]
    pub fn definition_level_histogram(&self, page: u32) -> Option<&[u64]> {
        histogram_slice(
            &self.definition_level_histograms,
            self.definition_level_histogram_stride,
            page,
        )
    }

    /// Returns `true` if any page in this `ColumnIndex` is marked all-null.
    #[must_use]
    pub const fn has_null_pages(&self) -> bool {
        self.has_null_pages
    }

    fn clear(&mut self) {
        self.null_pages.clear();
        self.has_null_pages = false;
        self.min_values.clear();
        self.max_values.clear();
        self.boundary_order = BoundaryOrder::Unordered;
        self.null_counts.clear();
        self.nan_counts.clear();
        self.repetition_level_histograms.clear();
        self.repetition_level_histogram_stride = 0;
        self.definition_level_histograms.clear();
        self.definition_level_histogram_stride = 0;
    }

    fn decode_inner(&mut self, bytes: &[u8], limits: &Limits) -> Result<(), IndexError> {
        super::check_page_index_size(bytes, limits)?;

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
                    self.has_null_pages = decode_bool_list(&mut reader, &mut self.null_pages)?;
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
                    super::decode_non_negative_i64_list(
                        &mut reader,
                        IndexStructure::ColumnIndex,
                        5,
                        &mut self.null_counts,
                    )?;
                },
                6: FieldType::List => {
                    super::decode_non_negative_i64_list(
                        &mut reader,
                        IndexStructure::ColumnIndex,
                        6,
                        &mut self.repetition_level_histograms,
                    )?;
                },
                7: FieldType::List => {
                    super::decode_non_negative_i64_list(
                        &mut reader,
                        IndexStructure::ColumnIndex,
                        7,
                        &mut self.definition_level_histograms,
                    )?;
                },
                8: FieldType::List => {
                    super::decode_non_negative_i64_list(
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
        if seen.contains(5) {
            check_list_len(5, page_count, self.null_counts.len())?;
        }
        if seen.contains(6) {
            self.repetition_level_histogram_stride =
                check_histogram_stride(6, page_count, self.repetition_level_histograms.len())?;
        }
        if seen.contains(7) {
            self.definition_level_histogram_stride =
                check_histogram_stride(7, page_count, self.definition_level_histograms.len())?;
        }
        if seen.contains(8) {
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

fn decode_bool_list(
    reader: &mut CompactReader<'_>,
    out: &mut Vec<bool>,
) -> Result<bool, IndexError> {
    let count = read_list_len(reader, ElementType::Bool, |offset| {
        IndexError::InvalidValue {
            structure: IndexStructure::ColumnIndex,
            field: 1,
            offset,
        }
    })?;
    out.reserve(super::bounded_list_reserve(
        count,
        reader.remaining_size(),
        1,
    ));
    let mut any_true = false;
    for _ in 0..count {
        let is_null = reader.read_bool_element()?;
        any_true |= is_null;
        out.push(is_null);
    }
    Ok(any_true)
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

fn check_histogram_stride(field: u8, page_count: usize, found: usize) -> Result<u32, IndexError> {
    if found == 0 {
        return Ok(0);
    }
    if page_count == 0 {
        return Err(IndexError::LengthMismatch {
            structure: IndexStructure::ColumnIndex,
            field,
            expected: 0,
            found: found as u32,
        });
    }
    if !found.is_multiple_of(page_count) {
        return Err(IndexError::LengthMismatch {
            structure: IndexStructure::ColumnIndex,
            field,
            expected: page_count as u32,
            found: found as u32,
        });
    }
    let stride = found / page_count;
    debug_assert!(u32::try_from(stride).is_ok());
    Ok(stride as u32)
}

fn histogram_slice(values: &[u64], stride: u32, page: u32) -> Option<&[u64]> {
    if stride == 0 {
        return None;
    }
    let stride = stride as usize;
    let start = (page as usize).checked_mul(stride)?;
    let end = start.checked_add(stride)?;
    values.get(start..end)
}

/// Borrowed inputs for encoding a Parquet `ColumnIndex` Thrift struct.
pub(crate) struct ColumnIndexInput<'a> {
    pub(crate) null_pages: &'a [bool],
    pub(crate) min_values: &'a [&'a [u8]],
    pub(crate) max_values: &'a [&'a [u8]],
    pub(crate) boundary_order: BoundaryOrder,
    pub(crate) null_counts: Option<&'a [u64]>,
    pub(crate) repetition_level_histograms: Option<&'a [u64]>,
    pub(crate) definition_level_histograms: Option<&'a [u64]>,
    pub(crate) nan_counts: Option<&'a [u64]>,
}

/// Encodes a `ColumnIndex` Thrift struct into `out`.
pub(crate) fn encode_column_index(input: &ColumnIndexInput<'_>, out: &mut Vec<u8>) {
    let page_count = input.null_pages.len();
    debug_assert_eq!(input.min_values.len(), page_count);
    debug_assert_eq!(input.max_values.len(), page_count);
    if let Some(nc) = input.null_counts {
        debug_assert_eq!(nc.len(), page_count);
    }
    if let Some(nans) = input.nan_counts {
        debug_assert_eq!(nans.len(), page_count);
    }

    CompactWriter::new(out).write_struct(|s| {
        s.field_list(1, ElementType::Bool, page_count, |w| {
            for &is_null in input.null_pages {
                w.write_bool_element(is_null);
            }
        });
        s.field_list(2, ElementType::Binary, page_count, |w| {
            for &min in input.min_values {
                w.write_binary(min);
            }
        });
        s.field_list(3, ElementType::Binary, page_count, |w| {
            for &max in input.max_values {
                w.write_binary(max);
            }
        });
        s.field_i32(4, input.boundary_order.to_code());
        if let Some(null_counts) = input.null_counts {
            s.field_list(5, ElementType::I64, null_counts.len(), |w| {
                for &count in null_counts {
                    debug_assert!(i64::try_from(count).is_ok());
                    w.write_i64(count.cast_signed());
                }
            });
        }
        if let Some(hist) = input.repetition_level_histograms {
            s.field_list(6, ElementType::I64, hist.len(), |w| {
                for &count in hist {
                    debug_assert!(i64::try_from(count).is_ok());
                    w.write_i64(count.cast_signed());
                }
            });
        }
        if let Some(hist) = input.definition_level_histograms {
            s.field_list(7, ElementType::I64, hist.len(), |w| {
                for &count in hist {
                    debug_assert!(i64::try_from(count).is_ok());
                    w.write_i64(count.cast_signed());
                }
            });
        }
        if let Some(nan_counts) = input.nan_counts {
            s.field_list(8, ElementType::I64, nan_counts.len(), |w| {
                for &count in nan_counts {
                    debug_assert!(i64::try_from(count).is_ok());
                    w.write_i64(count.cast_signed());
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::thrift::test_support::{Value as ThriftValue, encode};

    fn encode_column_index(
        null_pages: &[bool],
        mins: &[&[u8]],
        maxs: &[&[u8]],
        boundary_order: i32,
        rep_hist: Option<&[i64]>,
        def_hist: Option<&[i64]>,
    ) -> Vec<u8> {
        let mut fields = vec![
            (
                1,
                ThriftValue::List(
                    ElementType::Bool,
                    null_pages.iter().copied().map(ThriftValue::Bool).collect(),
                ),
            ),
            (
                2,
                ThriftValue::List(
                    ElementType::Binary,
                    mins.iter()
                        .map(|b| ThriftValue::Binary(b.to_vec()))
                        .collect(),
                ),
            ),
            (
                3,
                ThriftValue::List(
                    ElementType::Binary,
                    maxs.iter()
                        .map(|b| ThriftValue::Binary(b.to_vec()))
                        .collect(),
                ),
            ),
            (4, ThriftValue::I32(boundary_order)),
        ];
        if let Some(hist) = rep_hist {
            fields.push((
                6,
                ThriftValue::List(
                    ElementType::I64,
                    hist.iter().copied().map(ThriftValue::I64).collect(),
                ),
            ));
        }
        if let Some(hist) = def_hist {
            fields.push((
                7,
                ThriftValue::List(
                    ElementType::I64,
                    hist.iter().copied().map(ThriftValue::I64).collect(),
                ),
            ));
        }
        let mut out = Vec::new();
        encode(&ThriftValue::Struct(fields), &mut out);
        out
    }

    #[test]
    fn multi_page_histograms_and_has_null_pages() {
        let lo0 = 1_i32.to_le_bytes();
        let hi0 = 5_i32.to_le_bytes();
        let lo1 = 6_i32.to_le_bytes();
        let hi1 = 10_i32.to_le_bytes();
        let bytes = encode_column_index(
            &[false, false],
            &[&lo0, &lo1],
            &[&hi0, &hi1],
            1,
            Some(&[10, 2, 0, 8, 4, 1]),
            Some(&[1, 11, 0, 13]),
        );

        let mut index = ColumnIndex::new();
        assert_eq!(index.decode(&bytes, &Limits::default()), Ok(()));
        assert_eq!(index.page_count(), 2);
        assert!(!index.has_null_pages());
        assert_eq!(
            index.repetition_level_histogram(0),
            Some([10, 2, 0].as_slice())
        );
        assert_eq!(
            index.repetition_level_histogram(1),
            Some([8, 4, 1].as_slice())
        );
        assert_eq!(index.repetition_level_histogram(2), None);
        assert_eq!(
            index.definition_level_histogram(0),
            Some([1, 11].as_slice())
        );
        assert_eq!(
            index.definition_level_histogram(1),
            Some([0, 13].as_slice())
        );
        assert_eq!(index.definition_level_histogram(2), None);

        let with_null =
            encode_column_index(&[false, true], &[&lo0, &[]], &[&hi0, &[]], 0, None, None);
        assert_eq!(index.decode(&with_null, &Limits::default()), Ok(()));
        assert!(index.has_null_pages());
    }

    #[test]
    fn absent_and_empty_histograms_return_none() {
        let lo = 1_i32.to_le_bytes();
        let hi = 2_i32.to_le_bytes();
        let absent = encode_column_index(&[false], &[&lo], &[&hi], 1, None, None);
        let mut index = ColumnIndex::new();
        assert_eq!(index.decode(&absent, &Limits::default()), Ok(()));
        assert_eq!(index.repetition_level_histogram(0), None);
        assert_eq!(index.definition_level_histogram(0), None);

        let empty = encode_column_index(&[false], &[&lo], &[&hi], 1, Some(&[]), Some(&[]));
        assert_eq!(index.decode(&empty, &Limits::default()), Ok(()));
        assert_eq!(index.repetition_level_histogram(0), None);
        assert_eq!(index.definition_level_histogram(0), None);
    }

    #[test]
    fn non_multiple_and_zero_page_histograms_rejected() {
        let lo = 1_i32.to_le_bytes();
        let hi = 2_i32.to_le_bytes();
        let bad_rep = encode_column_index(
            &[false, false],
            &[&lo, &lo],
            &[&hi, &hi],
            1,
            Some(&[1, 2, 3]),
            None,
        );
        let mut index = ColumnIndex::new();
        assert_eq!(
            index.decode(&bad_rep, &Limits::default()),
            Err(IndexError::LengthMismatch {
                structure: IndexStructure::ColumnIndex,
                field: 6,
                expected: 2,
                found: 3,
            })
        );

        let bad_def = encode_column_index(
            &[false, false],
            &[&lo, &lo],
            &[&hi, &hi],
            1,
            None,
            Some(&[1, 2, 3, 4, 5]),
        );
        assert_eq!(
            index.decode(&bad_def, &Limits::default()),
            Err(IndexError::LengthMismatch {
                structure: IndexStructure::ColumnIndex,
                field: 7,
                expected: 2,
                found: 5,
            })
        );

        let zero_pages_non_empty = encode_column_index(&[], &[], &[], 0, Some(&[1]), None);
        assert_eq!(
            index.decode(&zero_pages_non_empty, &Limits::default()),
            Err(IndexError::LengthMismatch {
                structure: IndexStructure::ColumnIndex,
                field: 6,
                expected: 0,
                found: 1,
            })
        );
    }

    #[test]
    fn buffer_reuse_clears_and_updates_histograms() {
        let lo0 = 1_i32.to_le_bytes();
        let hi0 = 2_i32.to_le_bytes();
        let lo1 = 3_i32.to_le_bytes();
        let hi1 = 4_i32.to_le_bytes();

        let first = encode_column_index(
            &[false, false],
            &[&lo0, &lo1],
            &[&hi0, &hi1],
            1,
            Some(&[1, 2, 3, 4]),
            Some(&[5, 6, 7, 8, 9, 10]),
        );
        let second = encode_column_index(&[false], &[&lo0], &[&hi0], 1, None, None);
        let third = encode_column_index(&[false], &[&lo0], &[&hi0], 1, Some(&[42]), Some(&[7, 8]));

        let mut index = ColumnIndex::new();
        assert_eq!(index.decode(&first, &Limits::default()), Ok(()));
        assert_eq!(index.repetition_level_histogram(1), Some([3, 4].as_slice()));
        assert_eq!(
            index.definition_level_histogram(1),
            Some([8, 9, 10].as_slice())
        );
        let rep_cap = index.repetition_level_histograms.capacity();
        let def_cap = index.definition_level_histograms.capacity();

        assert_eq!(index.decode(&second, &Limits::default()), Ok(()));
        assert_eq!(index.repetition_level_histogram(0), None);
        assert_eq!(index.definition_level_histogram(0), None);
        assert!(index.repetition_level_histograms.capacity() >= rep_cap);
        assert!(index.definition_level_histograms.capacity() >= def_cap);

        assert_eq!(index.decode(&third, &Limits::default()), Ok(()));
        assert_eq!(index.repetition_level_histogram(0), Some([42].as_slice()));
        assert_eq!(index.definition_level_histogram(0), Some([7, 8].as_slice()));
    }

    #[test]
    fn encode_column_index_roundtrips() {
        let min0 = 1.5_f64.to_le_bytes();
        let max0 = 3.5_f64.to_le_bytes();
        let min2 = 4.0_f64.to_le_bytes();
        let max2 = 9.0_f64.to_le_bytes();
        let null_pages = [false, true, false];
        let min_values: [&[u8]; 3] = [&min0, &[], &min2];
        let max_values: [&[u8]; 3] = [&max0, &[], &max2];
        let null_counts = [2_u64, 50, 0];
        let nan_counts = [1_u64, 0, 0];

        let mut buf = Vec::new();
        super::encode_column_index(
            &ColumnIndexInput {
                null_pages: &null_pages,
                min_values: &min_values,
                max_values: &max_values,
                boundary_order: BoundaryOrder::Ascending,
                null_counts: Some(&null_counts),
                repetition_level_histograms: None,
                definition_level_histograms: None,
                nan_counts: Some(&nan_counts),
            },
            &mut buf,
        );

        let mut decoded = ColumnIndex::new();
        assert_eq!(decoded.decode(&buf, &Limits::default()), Ok(()));
        assert_eq!(decoded.page_count(), 3);
        assert_eq!(decoded.boundary_order(), BoundaryOrder::Ascending);
        assert!(!decoded.is_null_page(0));
        assert!(decoded.is_null_page(1));
        assert!(!decoded.is_null_page(2));
        assert_eq!(decoded.min_value(0), Some(min0.as_slice()));
        assert_eq!(decoded.max_value(0), Some(max0.as_slice()));
        assert_eq!(decoded.min_value(1), None);
        assert_eq!(decoded.max_value(1), None);
        assert_eq!(decoded.min_value(2), Some(min2.as_slice()));
        assert_eq!(decoded.max_value(2), Some(max2.as_slice()));
        assert_eq!(decoded.null_count(0), Some(2));
        assert_eq!(decoded.null_count(1), Some(50));
        assert_eq!(decoded.null_count(2), Some(0));
        assert_eq!(decoded.nan_count(0), Some(1));
        assert_eq!(decoded.nan_count(1), Some(0));
        assert_eq!(decoded.nan_count(2), Some(0));
    }

    #[test]
    fn bogus_large_list_headers_cap_upfront_reservation() {
        // Craft payloads inside `page_index_size_max` where a list header claims 100,000
        // elements followed by 100,000 invalid/truncated bytes so upfront `reserve` would
        // amplify without the cap.
        let claimed = 100_000_usize;

        // Helper writing a Thrift compact list header with `len >= 15`.
        let write_large_list_header = |buf: &mut Vec<u8>, field_delta: u8, elem_type: u8| {
            buf.push((field_delta << 4) | 0x09); // List field
            buf.push(0xF0 | elem_type);
            let mut n = claimed as u64;
            loop {
                let mut byte = (n & 0x7F) as u8;
                n >>= 7;
                if n != 0 {
                    byte |= 0x80;
                }
                buf.push(byte);
                if n == 0 {
                    break;
                }
            }
        };

        // 1. `min_values` (field 2, Binary): first binary element claims length 200_000
        //    (varint `0x80 0x9A 0x0C`) which exceeds remaining bytes and fails immediately.
        let mut bad_bins = Vec::with_capacity(claimed + 32);
        write_large_list_header(&mut bad_bins, 2, 0x08); // Binary
        bad_bins.extend_from_slice(&[0x80, 0x9A, 0x0C]);
        bad_bins.resize(bad_bins.len() + claimed, 0x00);

        let mut index = ColumnIndex::new();
        assert!(index.decode(&bad_bins, &Limits::default()).is_err());
        assert!(
            index.min_values.offsets.capacity() <= super::super::INITIAL_LIST_RESERVE_MAX + 1,
            "offsets capacity {} exceeded cap",
            index.min_values.offsets.capacity()
        );

        // 2. `null_counts` (field 5, I64): first entry is negative (`-1` zigzag = `0x01`),
        //    failing immediately on element 0.
        let mut bad_i64s = Vec::with_capacity(claimed + 32);
        write_large_list_header(&mut bad_i64s, 5, 0x06); // I64
        bad_i64s.push(0x01); // zigzag(-1)
        bad_i64s.resize(bad_i64s.len() + claimed, 0x00);

        let mut i64_index = ColumnIndex::new();
        assert!(i64_index.decode(&bad_i64s, &Limits::default()).is_err());
        assert!(
            i64_index.null_counts.capacity() <= super::super::INITIAL_LIST_RESERVE_MAX,
            "null_counts capacity {} exceeded cap",
            i64_index.null_counts.capacity()
        );
    }
}
