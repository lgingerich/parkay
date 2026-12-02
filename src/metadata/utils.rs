//! Helpers shared by the footer decoders: thin `FooterError` wrappers over the
//! error-agnostic wire helpers in `crate::thrift`.

use crate::errors::{FooterError, Structure};
use crate::thrift::{
    CompactReader, Seen as RawSeen, read_enum as thrift_read_enum, read_non_negative_i32,
    read_non_negative_i64, reader_offset,
};

/// Records which fields of one footer structure have been decoded, turning duplicate or
/// missing required fields into [`FooterError`].
#[derive(Debug, Clone, Copy)]
pub(super) struct Seen(RawSeen);

impl Seen {
    /// Nothing decoded yet.
    pub(super) const fn new() -> Self {
        Self(RawSeen::new())
    }

    /// The given fields decoded, for a structure whose first fields were taken from
    /// somewhere else.
    pub(super) fn of(fields: &[u8]) -> Self {
        Self(RawSeen::of(fields))
    }

    /// Records that `field` is being decoded.
    ///
    /// A field id that appears twice in one structure is an error: no known writer
    /// produces one, and readers disagree on which copy to keep.
    #[inline]
    pub(super) fn mark(
        &mut self,
        structure: Structure,
        field: u8,
        reader: &CompactReader<'_>,
    ) -> Result<(), FooterError> {
        if !self.0.insert(field) {
            return Err(duplicate_field(structure, field, offset(reader)));
        }
        Ok(())
    }

    /// Whether `field` was decoded.
    #[inline]
    pub(super) const fn contains(self, field: u8) -> bool {
        self.0.contains(field)
    }

    /// Whether every field in `mask`, a set of bits numbered by field id, was decoded.
    #[inline]
    pub(super) const fn contains_all(self, mask: u32) -> bool {
        self.0.contains_all(mask)
    }

    /// Reports `field` as missing unless it was decoded.
    #[inline]
    pub(super) const fn require(self, structure: Structure, field: u8) -> Result<(), FooterError> {
        if self.contains(field) {
            Ok(())
        } else {
            Err(missing_field(structure, field))
        }
    }
}

#[cold]
pub(super) const fn duplicate_field(structure: Structure, field: u8, offset: u32) -> FooterError {
    FooterError::DuplicateField {
        structure,
        field,
        offset,
    }
}

#[cold]
pub(super) const fn missing_field(structure: Structure, field: u8) -> FooterError {
    FooterError::MissingField { structure, field }
}

#[cold]
pub(super) const fn invalid_value(structure: Structure, field: u8, offset: u32) -> FooterError {
    FooterError::InvalidValue {
        structure,
        field,
        offset,
    }
}

#[cold]
const fn invalid_utf8(structure: Structure, field: u8, offset: u32) -> FooterError {
    FooterError::InvalidUtf8 {
        structure,
        field,
        offset,
    }
}

/// The reader's position as an offset for an error.
#[inline]
pub(super) fn offset(reader: &CompactReader<'_>) -> u32 {
    reader_offset(reader)
}

/// A position or a size within a footer, or a count of things that each took at least
/// a byte of one, as a `u32`. A footer's length is a `u32` in the file, so it fits.
#[inline]
pub(super) fn footer_u32(value: usize) -> u32 {
    debug_assert!(u32::try_from(value).is_ok());
    u32::try_from(value).unwrap_or(u32::MAX)
}

/// Reads an `i64` field that holds a count, a size, or an offset, none of which can be
/// negative.
#[inline]
pub(super) fn read_u64(
    reader: &mut CompactReader<'_>,
    structure: Structure,
    field: u8,
) -> Result<u64, FooterError> {
    read_non_negative_i64(reader, |off| invalid_value(structure, field, off))
}

/// Reads an `i32` field that holds a count or a length, which cannot be negative.
#[inline]
pub(super) fn read_u32(
    reader: &mut CompactReader<'_>,
    structure: Structure,
    field: u8,
) -> Result<u32, FooterError> {
    read_non_negative_i32(reader, |off| invalid_value(structure, field, off))
}

/// Reads a string field and checks that it is valid UTF-8.
pub(super) fn read_str<'a>(
    reader: &mut CompactReader<'a>,
    structure: Structure,
    field: u8,
) -> Result<&'a str, FooterError> {
    let start = offset(reader);
    let bytes = reader.read_binary()?;
    let Ok(text) = str::from_utf8(bytes) else {
        return Err(invalid_utf8(structure, field, start));
    };
    Ok(text)
}

/// Reads an `i32` field that holds a value of one of the format's enumerations, and
/// converts it with `from_code`. A value the enumeration does not have is an error.
#[inline]
pub(super) fn read_enum<T>(
    reader: &mut CompactReader<'_>,
    structure: Structure,
    field: u8,
    from_code: impl FnOnce(i32) -> Option<T>,
) -> Result<T, FooterError> {
    thrift_read_enum(reader, from_code, |off| {
        invalid_value(structure, field, off)
    })
}
