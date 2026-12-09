//! Helpers shared by the footer decoders: thin `FooterError` wrappers over the
//! error-agnostic wire helpers in `crate::thrift`.

use crate::errors::{FooterError, Structure};
use crate::thrift::{
    CompactReader, ElementType, read_enum as thrift_read_enum, read_non_negative_i32,
    read_non_negative_i64,
};

/// Retained footer bytes after trimming any canonical leading version+schema prefix,
/// paired with `prefix_len` so offsets and [`FooterError`] diagnostics stay relative
/// to the full footer.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct FooterBuffer {
    bytes: Box<[u8]>,
    prefix_len: u32,
}

impl FooterBuffer {
    /// Copies the retained tail of `footer`, trimming `prefix_len` leading bytes.
    pub(super) fn new(footer: &[u8], prefix_len: u32) -> Self {
        debug_assert!(prefix_len as usize <= footer.len());
        Self {
            bytes: footer[prefix_len as usize..].into(),
            prefix_len,
        }
    }

    /// Retained byte length (excluding the trimmed prefix).
    #[inline]
    pub(super) fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Bytes trimmed from the front of the raw footer.
    #[inline]
    pub(super) const fn prefix_len(&self) -> u32 {
        self.prefix_len
    }

    /// Converts a raw footer offset (at or after `prefix_len`) to a position within the
    /// retained bytes.
    #[inline]
    pub(super) fn relative_offset(&self, raw_offset: u32) -> u32 {
        debug_assert!(raw_offset >= self.prefix_len);
        raw_offset - self.prefix_len
    }

    /// Returns a slice at `offset` (already relative to this buffer), `size` bytes long.
    #[inline]
    pub(super) fn get(&self, offset: u32, size: u32) -> Option<&[u8]> {
        let start = offset as usize;
        let end = start.checked_add(size as usize)?;
        self.bytes.get(start..end)
    }

    /// Opens a [`CompactReader`] at `position` (already relative to this buffer).
    #[inline]
    pub(super) fn reader_at(&self, position: u32) -> CompactReader<'_> {
        CompactReader::new(&self.bytes, position as usize)
    }

    /// Shifts any byte offset in `error` back into full-footer coordinates.
    #[inline]
    pub(super) const fn shift_error(&self, error: FooterError) -> FooterError {
        error.shift_offset(self.prefix_len)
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
    reader.offset()
}

/// A position or a size within a footer, or a count of things that each took at least
/// a byte of one, as a `u32`. A footer's length is a `u32` in the file, so it fits.
#[inline]
pub(super) fn footer_u32(value: usize) -> u32 {
    debug_assert!(u32::try_from(value).is_ok());
    value as u32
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

/// Reads a Thrift list header and checks that any non-empty list holds `expected`
/// elements. Empty lists may state any element type (some writers leave it zero).
#[inline]
pub(super) fn read_list_len(
    reader: &mut CompactReader<'_>,
    expected: ElementType,
    structure: Structure,
    field: u8,
) -> Result<u32, FooterError> {
    let list_offset = offset(reader);
    let header = reader.read_list_header()?;
    if header.size() > 0 && header.element_type() != expected {
        return Err(invalid_value(structure, field, list_offset));
    }
    Ok(header.size())
}
