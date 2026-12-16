//! Zero-copy Parquet Variant metadata dictionary decoder.

use crate::errors::VariantError;

/// Supported Variant specification version.
pub const VARIANT_VERSION: u8 = 1;

/// Empty v1 Variant metadata (`version=1`, `sorted=0`, `offset_size=1`, `dict_size=0`,
/// `offsets=[0]`).
pub const EMPTY_VARIANT_METADATA: &[u8] = &[0x01, 0x00, 0x00];

/// Zero-copy view over a validated Parquet Variant v1 metadata dictionary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VariantMetadata<'a> {
    bytes: &'a [u8],
    sorted_strings: bool,
    offset_size: u8,
    dict_size: u32,
    offsets_start: usize,
    strings_start: usize,
    strings_end: usize,
}

impl<'a> VariantMetadata<'a> {
    /// Parses and validates a Variant metadata dictionary from `bytes`, rejecting trailing
    /// bytes.
    ///
    /// # Errors
    ///
    /// Returns [`VariantError`] if `bytes` is truncated, has trailing bytes, declares an
    /// unsupported version, has invalid or non-monotonic offsets, violates `sorted_strings`,
    /// or contains invalid UTF-8 keys.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, VariantError> {
        let (metadata, consumed) = Self::parse_prefix(bytes)?;
        if consumed != bytes.len() {
            return Err(VariantError::TrailingBytes);
        }
        Ok(metadata)
    }

    /// Parses and validates a Variant metadata dictionary at the start of `bytes`,
    /// returning `(metadata, consumed_bytes)`.
    ///
    /// Useful when reading concatenated `metadata || value` buffers (such as `.variant.bin`
    /// fixtures).
    ///
    /// # Errors
    ///
    /// Returns [`VariantError`] if `bytes` is truncated, declares an unsupported version,
    /// has invalid or non-monotonic offsets, or contains invalid UTF-8 keys.
    pub fn parse_prefix(bytes: &'a [u8]) -> Result<(Self, usize), VariantError> {
        let Some(&header) = bytes.first() else {
            return Err(VariantError::Truncated {
                needed: 1,
                available: 0,
            });
        };
        let version = header & 0x0F;
        if version != VARIANT_VERSION {
            return Err(VariantError::UnsupportedVersion { version });
        }
        if ((header >> 5) & 0x01) != 0 {
            return Err(VariantError::UnsupportedVersion { version: header });
        }
        let sorted_strings = ((header >> 4) & 0x01) != 0;
        let offset_size = ((header >> 6) & 0x03) + 1;
        let width = offset_size as usize;

        let dict_size = read_uint(bytes, 1, offset_size)?;
        let offsets_start = 1 + width;
        let offset_count = (dict_size as usize)
            .checked_add(1)
            .ok_or(VariantError::InvalidOffsets)?;
        let offsets_bytes = offset_count
            .checked_mul(width)
            .ok_or(VariantError::InvalidOffsets)?;
        let strings_start = offsets_start
            .checked_add(offsets_bytes)
            .ok_or(VariantError::InvalidOffsets)?;
        if bytes.len() < strings_start {
            return Err(VariantError::Truncated {
                needed: u32::try_from(strings_start).unwrap_or(u32::MAX),
                available: u32::try_from(bytes.len()).unwrap_or(u32::MAX),
            });
        }

        // Validate monotonic offsets, UTF-8, and (when declared) strictly sorted keys.
        let mut prev_off = read_uint(bytes, offsets_start, offset_size)? as usize;
        if prev_off != 0 {
            return Err(VariantError::InvalidOffsets);
        }
        let string_table_len = bytes.len() - strings_start;
        let mut prev_key: Option<&str> = None;
        for i in 1..offset_count {
            let off = read_uint(bytes, offsets_start + i * width, offset_size)? as usize;
            if off < prev_off || off > string_table_len {
                return Err(VariantError::InvalidOffsets);
            }
            let entry = &bytes[strings_start + prev_off..strings_start + off];
            let key = std::str::from_utf8(entry).map_err(|_err| VariantError::InvalidUtf8)?;
            if sorted_strings && let Some(prev) = prev_key {
                match prev.cmp(key) {
                    std::cmp::Ordering::Less => {}
                    std::cmp::Ordering::Equal => return Err(VariantError::DuplicateFieldName),
                    std::cmp::Ordering::Greater => return Err(VariantError::UnsortedKeys),
                }
            }
            prev_key = Some(key);
            prev_off = off;
        }
        let strings_end = strings_start + prev_off;

        Ok((
            Self {
                bytes: &bytes[..strings_end],
                sorted_strings,
                offset_size,
                dict_size,
                offsets_start,
                strings_start,
                strings_end,
            },
            strings_end,
        ))
    }

    /// Raw validated metadata bytes.
    #[must_use]
    pub const fn as_bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Whether the metadata header declares that dictionary keys are sorted and unique.
    #[must_use]
    pub const fn is_sorted(&self) -> bool {
        self.sorted_strings
    }

    /// Number of field names in the metadata dictionary.
    #[must_use]
    pub const fn len(&self) -> u32 {
        self.dict_size
    }

    /// Whether the metadata dictionary has zero entries.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.dict_size == 0
    }

    /// Looks up the UTF-8 field name for `field_id`.
    ///
    /// # Errors
    ///
    /// Returns [`VariantError::FieldIdOutOfBounds`] if `field_id >= self.len()`.
    pub fn get(&self, field_id: u32) -> Result<&'a str, VariantError> {
        if field_id >= self.dict_size {
            return Err(VariantError::FieldIdOutOfBounds {
                field_id,
                dict_size: self.dict_size,
            });
        }
        let width = self.offset_size as usize;
        let idx = field_id as usize;
        let start = read_uint(
            self.bytes,
            self.offsets_start + idx * width,
            self.offset_size,
        )? as usize;
        let end = read_uint(
            self.bytes,
            self.offsets_start + (idx + 1) * width,
            self.offset_size,
        )? as usize;
        let slice = &self.bytes[self.strings_start + start..self.strings_start + end];
        debug_assert!(self.strings_start + end <= self.strings_end);
        std::str::from_utf8(slice).map_err(|_err| VariantError::InvalidUtf8)
    }

    /// Finds the `field_id` of `name`, using binary search when [`Self::is_sorted`] is
    /// `true` and linear scan otherwise.
    #[must_use]
    pub fn find(&self, name: &str) -> Option<u32> {
        if self.sorted_strings {
            let mut low = 0_u32;
            let mut high = self.dict_size;
            while low < high {
                let mid = low + (high - low) / 2;
                let entry = self.get(mid).ok()?;
                match entry.cmp(name) {
                    std::cmp::Ordering::Less => low = mid + 1,
                    std::cmp::Ordering::Greater => high = mid,
                    std::cmp::Ordering::Equal => return Some(mid),
                }
            }
            None
        } else {
            for id in 0..self.dict_size {
                if self.get(id).ok()? == name {
                    return Some(id);
                }
            }
            None
        }
    }
}

/// Reads an unsigned little-endian integer of `width` bytes (`1..=4`) starting at
/// `bytes[offset..]`.
#[inline]
pub(super) fn read_uint(bytes: &[u8], offset: usize, width: u8) -> Result<u32, VariantError> {
    debug_assert!((1..=4).contains(&width));
    let w = width as usize;
    let end = offset.checked_add(w).ok_or(VariantError::InvalidOffsets)?;
    let Some(slice) = bytes.get(offset..end) else {
        return Err(VariantError::Truncated {
            needed: u32::try_from(end).unwrap_or(u32::MAX),
            available: u32::try_from(bytes.len()).unwrap_or(u32::MAX),
        });
    };
    let mut buf = [0_u8; 4];
    buf[..w].copy_from_slice(slice);
    Ok(u32::from_le_bytes(buf))
}
