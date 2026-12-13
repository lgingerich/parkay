//! Shared wire-decoding helpers built on [`CompactReader`]: field-presence bitsets and
//! offset/checked-integer helpers reused by the footer and page-header decoders.

use super::{CompactReader, ElementType, ThriftError};

/// Decodes the fields of one Thrift struct from `$reader`, marking each matched field id
/// in `$seen` (calling `$on_duplicate(field_id, offset)` on a repeated field) and
/// skipping any unknown or mismatched-type field.
macro_rules! decode_struct {
    (
        $reader:expr,
        $seen:expr,
        $on_duplicate:expr,
        {
            $( $id:literal : $ty:pat => $body:expr ),* $(,)?
        }
    ) => {{
        let on_duplicate = $on_duplicate;
        let mut cursor = $crate::thrift::FieldCursor::default();
        while let Some(field) = cursor.next($reader)? {
            match (field.id(), field.field_type()) {
                $(
                    ($id, $ty) => {
                        $seen.mark($id, $reader, |offset| on_duplicate($id, offset))?;
                        $body
                    }
                )*
                (_, field_type) => $reader.skip_field(field_type)?,
            }
        }
    }};
}

pub(crate) use decode_struct;

/// The highest field id [`Seen`] can record. Every Parquet Thrift struct Parkay decodes
/// has fewer fields than this.
const FIELD_ID_MAX: u8 = 31;

/// Bitset of which fields (`1..=31`) of one Thrift struct have been decoded, so repeated
/// fields and missing required fields can both be caught in O(1) without allocation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Seen(u32);

impl Seen {
    /// Nothing decoded yet.
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self(0)
    }

    /// The given fields marked as decoded, for a struct whose first fields were already
    /// read elsewhere.
    #[must_use]
    pub(crate) fn of(fields: &[u8]) -> Self {
        let mut seen = Self::new();
        for &field in fields {
            debug_assert!(field >= 1);
            debug_assert!(field <= FIELD_ID_MAX);
            seen.0 |= 1 << field;
        }
        seen
    }

    /// Marks `field` as decoded, returning `true` if it was not already present and
    /// `false` if it is a duplicate.
    #[inline]
    const fn insert(&mut self, field: u8) -> bool {
        debug_assert!(field >= 1);
        debug_assert!(field <= FIELD_ID_MAX);
        let bit = 1_u32 << field;
        if self.0 & bit != 0 {
            return false;
        }
        self.0 |= bit;
        true
    }

    /// Whether `field` was decoded.
    #[must_use]
    #[inline]
    pub(crate) const fn contains(self, field: u8) -> bool {
        debug_assert!(field <= FIELD_ID_MAX);
        self.0 & (1 << field) != 0
    }

    /// Whether every field in `mask` (a set of bits numbered by field id) was decoded.
    #[must_use]
    #[inline]
    pub(crate) const fn contains_all(self, mask: u32) -> bool {
        self.0 & mask == mask
    }

    /// Returns the first field id in `fields` that was not decoded, or `None` if all
    /// were decoded.
    #[must_use]
    #[inline]
    fn first_missing(self, fields: &[u8]) -> Option<u8> {
        fields.iter().copied().find(|&field| !self.contains(field))
    }

    /// Marks `field` as decoded, calling `on_duplicate` with `reader.offset()` if it was
    /// already present.
    ///
    /// # Errors
    ///
    /// Returns the error produced by `on_duplicate` if `field` was already marked.
    #[inline]
    pub(crate) fn mark<E>(
        &mut self,
        field: u8,
        reader: &CompactReader<'_>,
        on_duplicate: impl FnOnce(u32) -> E,
    ) -> Result<(), E> {
        if !self.insert(field) {
            return Err(on_duplicate(reader.offset()));
        }
        Ok(())
    }

    /// Checks that every field in `fields` was decoded, calling `on_missing` with the
    /// first missing field id otherwise.
    ///
    /// # Errors
    ///
    /// Returns the error produced by `on_missing` if any field in `fields` was not marked.
    #[inline]
    pub(crate) fn require<E>(
        self,
        fields: &[u8],
        on_missing: impl FnOnce(u8) -> E,
    ) -> Result<(), E> {
        if let Some(field) = self.first_missing(fields) {
            return Err(on_missing(field));
        }
        Ok(())
    }
}

/// Reads an `i32` field that must be non-negative, calling `on_negative` with the field's
/// starting offset if the decoded value is negative.
///
/// # Errors
///
/// Returns `E` if reading the Thrift `i32` fails or if the decoded value is negative.
#[inline]
pub(crate) fn read_non_negative_i32<E>(
    reader: &mut CompactReader<'_>,
    on_negative: impl FnOnce(u32) -> E,
) -> Result<u32, E>
where
    E: From<ThriftError>,
{
    let start = reader.offset();
    let value = reader.read_i32()?;
    if value < 0 {
        return Err(on_negative(start));
    }
    Ok(value.cast_unsigned())
}

/// Reads an `i64` field that must be non-negative, calling `on_negative` with the field's
/// starting offset if the decoded value is negative.
///
/// # Errors
///
/// Returns `E` if reading the Thrift `i64` fails or if the decoded value is negative.
#[inline]
pub(crate) fn read_non_negative_i64<E>(
    reader: &mut CompactReader<'_>,
    on_negative: impl FnOnce(u32) -> E,
) -> Result<u64, E>
where
    E: From<ThriftError>,
{
    let start = reader.offset();
    let value = reader.read_i64()?;
    if value < 0 {
        return Err(on_negative(start));
    }
    Ok(value.cast_unsigned())
}

/// Reads an `i32` enum field and maps it with `from_code`, calling `on_invalid` with the
/// field's starting offset if the code is unrecognized.
///
/// # Errors
///
/// Returns `E` if reading the Thrift `i32` fails or if `from_code` returns `None`.
#[inline]
pub(crate) fn read_enum<T, E>(
    reader: &mut CompactReader<'_>,
    from_code: impl FnOnce(i32) -> Option<T>,
    on_invalid: impl FnOnce(u32) -> E,
) -> Result<T, E>
where
    E: From<ThriftError>,
{
    let start = reader.offset();
    let code = reader.read_i32()?;
    from_code(code).ok_or_else(|| on_invalid(start))
}

/// Reads a Thrift list header and checks that any non-empty list holds `expected`
/// elements, calling `on_invalid` with the header's starting offset otherwise. Empty
/// lists may state any element type (some writers leave it zero).
///
/// # Errors
///
/// Returns `E` if reading the Thrift list header fails or if a non-empty list has an
/// element type other than `expected`.
#[inline]
pub(crate) fn read_list_len<E>(
    reader: &mut CompactReader<'_>,
    expected: ElementType,
    on_invalid: impl FnOnce(u32) -> E,
) -> Result<u32, E>
where
    E: From<ThriftError>,
{
    let list_offset = reader.offset();
    let header = reader.read_list_header()?;
    if let Some(element_type) = header.element_type()
        && element_type != expected
    {
        return Err(on_invalid(list_offset));
    }
    Ok(header.size())
}

#[cfg(test)]
mod tests {
    use super::{CompactReader, Seen, ThriftError};
    use crate::thrift::FieldType;
    use crate::thrift::test_support::{Value, encoded};

    #[derive(Debug, PartialEq, Eq)]
    enum TestError {
        Thrift(ThriftError),
        Duplicate(u8, u32),
        Missing(u8),
    }

    impl From<ThriftError> for TestError {
        fn from(err: ThriftError) -> Self {
            Self::Thrift(err)
        }
    }

    fn decode_pair(bytes: &[u8]) -> Result<(i32, Option<bool>), TestError> {
        let mut reader = CompactReader::new(bytes, 0);
        let mut seen = Seen::new();
        let mut a = 0;
        let mut b = None;
        decode_struct!(&mut reader, seen, TestError::Duplicate, {
            1: FieldType::I32 => a = reader.read_i32()?,
            2: FieldType::Bool(v) => b = Some(v),
        });
        seen.require(&[1], TestError::Missing)?;
        Ok((a, b))
    }

    #[test]
    fn decode_struct_handles_valid_unknown_duplicate_and_missing_fields() {
        let ok = encoded(&Value::Struct(vec![
            (1, Value::I32(42)),
            (2, Value::Bool(true)),
            (9, Value::Binary(b"ignored".to_vec())),
        ]));
        assert_eq!(decode_pair(&ok), Ok((42, Some(true))));

        let missing = encoded(&Value::Struct(vec![(2, Value::Bool(false))]));
        assert_eq!(decode_pair(&missing), Err(TestError::Missing(1)));

        let dup = encoded(&Value::Struct(vec![(1, Value::I32(1)), (1, Value::I32(2))]));
        assert!(matches!(decode_pair(&dup), Err(TestError::Duplicate(1, _))));
    }
}
