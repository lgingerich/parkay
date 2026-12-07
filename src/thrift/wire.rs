//! Shared wire-decoding helpers built on [`CompactReader`]: field-presence bitsets and
//! offset/checked-integer helpers reused by the footer and page-header decoders.

use super::{CompactReader, ThriftError};

/// Decodes the fields of one Thrift struct from `$reader`, marking each matched field id
/// in `$seen` and skipping any unknown or mismatched-type field.
macro_rules! decode_struct {
    (
        $reader:expr,
        $seen:expr,
        {
            $( $id:literal : $ty:pat => $body:expr ),* $(,)?
        }
    ) => {{
        let mut cursor = $crate::thrift::FieldCursor::default();
        while let Some(field) = cursor.next($reader)? {
            match (field.id(), field.field_type()) {
                $(
                    ($id, $ty) => {
                        $seen.mark($id, $reader)?;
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
pub struct Seen(u32);

impl Seen {
    /// Nothing decoded yet.
    #[must_use]
    pub const fn new() -> Self {
        Self(0)
    }

    /// The given fields marked as decoded, for a struct whose first fields were already
    /// read elsewhere.
    #[must_use]
    pub fn of(fields: &[u8]) -> Self {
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
    pub const fn insert(&mut self, field: u8) -> bool {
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
    pub const fn contains(self, field: u8) -> bool {
        debug_assert!(field <= FIELD_ID_MAX);
        self.0 & (1 << field) != 0
    }

    /// Whether every field in `mask` (a set of bits numbered by field id) was decoded.
    #[must_use]
    #[inline]
    pub const fn contains_all(self, mask: u32) -> bool {
        self.0 & mask == mask
    }

    /// Returns the first field id in `fields` that was not decoded, or `None` if all
    /// were decoded.
    #[must_use]
    #[inline]
    pub fn first_missing(self, fields: &[u8]) -> Option<u8> {
        fields.iter().copied().find(|&field| !self.contains(field))
    }
}

/// The reader's byte position as a `u32` offset for error reporting, saturating at
/// `u32::MAX`.
#[must_use]
#[inline]
pub fn reader_offset(reader: &CompactReader<'_>) -> u32 {
    debug_assert!(u32::try_from(reader.position()).is_ok());
    u32::try_from(reader.position()).unwrap_or(u32::MAX)
}

/// Reads an `i32` field that must be non-negative, calling `on_negative` with the field's
/// starting offset if the decoded value is negative.
///
/// # Errors
///
/// Returns `E` if reading the Thrift `i32` fails or if the decoded value is negative.
#[inline]
pub fn read_non_negative_i32<E>(
    reader: &mut CompactReader<'_>,
    on_negative: impl FnOnce(u32) -> E,
) -> Result<u32, E>
where
    E: From<ThriftError>,
{
    let start = reader_offset(reader);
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
pub fn read_non_negative_i64<E>(
    reader: &mut CompactReader<'_>,
    on_negative: impl FnOnce(u32) -> E,
) -> Result<u64, E>
where
    E: From<ThriftError>,
{
    let start = reader_offset(reader);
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
pub fn read_enum<T, E>(
    reader: &mut CompactReader<'_>,
    from_code: impl FnOnce(i32) -> Option<T>,
    on_invalid: impl FnOnce(u32) -> E,
) -> Result<T, E>
where
    E: From<ThriftError>,
{
    let start = reader_offset(reader);
    let code = reader.read_i32()?;
    from_code(code).ok_or_else(|| on_invalid(start))
}
