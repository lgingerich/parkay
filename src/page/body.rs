//! Page-body framing, checksum verification, and section decompression for V1 and V2
//! Parquet pages.

use crate::errors::{DecodeError, PageError};
use crate::page::codec::{Codec, Codecs};

/// Byte offsets of the definition levels (`levels_start..values_start`) and values
/// (`values_start..values_end`) inside a prepared page buffer (either the file bytes or
/// the reader's scratch buffer).
///
/// For dictionary data pages with non-null values, `values_start` points to the byte
/// immediately after the 1-byte `bit_width` prefix, so `slices(buf).1` is the RLE
/// indices payload directly; likewise past the 4-byte length of `RLE` boolean values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PageLayout {
    pub(crate) levels_start: u32,
    pub(crate) values_start: u32,
    pub(crate) values_end: u32,
}

impl PageLayout {
    /// Slices `(levels, values)` out of `buf`.
    pub(crate) fn slices(self, buf: &[u8]) -> (&[u8], &[u8]) {
        (
            &buf[self.levels_start as usize..self.values_start as usize],
            &buf[self.values_start as usize..self.values_end as usize],
        )
    }

    /// Byte length of the values section.
    pub(crate) const fn values_bytes(self) -> u32 {
        self.values_end - self.values_start
    }
}

/// Checks a page's stored bytes against the IEEE CRC-32 checksum recorded in its header.
///
/// # Errors
///
/// Returns [`PageError::Checksum`] if the computed CRC-32 differs from `expected`.
pub(crate) fn verify_checksum(body: &[u8], expected: u32) -> Result<(), PageError> {
    // `crc32fast::hash` takes a plain byte slice and handles any length and alignment
    // internally, so no caller-side length or alignment guard is needed.
    let found = crc32fast::hash(body);
    if found != expected {
        return Err(PageError::Checksum { expected, found });
    }
    Ok(())
}

/// Decompresses `src` into exactly `dst`.
///
/// A section with no bytes on either side is left alone: codecs reject empty input, and a
/// page of nothing but nulls stores no values.
pub(crate) fn decompress_section(
    codecs: &mut Codecs,
    codec: Codec,
    src: &[u8],
    dst: &mut [u8],
) -> Result<(), PageError> {
    if src.is_empty() && dst.is_empty() {
        return Ok(());
    }
    codecs.decompress(codec, src, dst)
}

/// Ensures `scratch` is at least `size` bytes long and returns `&mut scratch[..size]`.
pub(crate) fn ensure_scratch(scratch: &mut Vec<u8>, size: usize) -> &mut [u8] {
    if scratch.len() < size {
        scratch.resize(size, 0);
    }
    &mut scratch[..size]
}

/// Parses the 4-byte little-endian definition-levels length prefix at the front of a
/// decompressed V1 nullable data page.
pub(crate) fn frame_v1_nullable_body(body: &[u8]) -> Result<PageLayout, DecodeError> {
    let Some((len_bytes, rest)) = body.split_first_chunk::<4>() else {
        return Err(DecodeError::LevelsInvalid);
    };
    let levels_len = u32::from_le_bytes(*len_bytes);
    if levels_len as usize > rest.len() {
        return Err(DecodeError::LevelsInvalid);
    }
    let body_len = u32::try_from(body.len())
        .ok()
        .ok_or(DecodeError::LevelsInvalid)?;
    let values_start = 4_u32
        .checked_add(levels_len)
        .ok_or(DecodeError::LevelsInvalid)?;
    Ok(PageLayout {
        levels_start: 4,
        values_start,
        values_end: body_len,
    })
}

/// Frames the decompressed body of a V1 nullable page of `value_count` rows whose
/// definition levels are `BIT_PACKED`: `bit_width` bits a row in whole bytes, with no
/// length prefix, then the values.
pub(crate) fn frame_v1_bit_packed_body(
    body: &[u8],
    value_count: u32,
    bit_width: u8,
) -> Result<PageLayout, DecodeError> {
    let levels_bits = u64::from(value_count) * u64::from(bit_width);
    let levels_size = u32::try_from(levels_bits.div_ceil(8))
        .ok()
        .ok_or(DecodeError::LevelsInvalid)?;
    let body_len = u32::try_from(body.len())
        .ok()
        .ok_or(DecodeError::LevelsInvalid)?;
    if levels_size > body_len {
        return Err(DecodeError::LevelsInvalid);
    }
    Ok(PageLayout {
        levels_start: 0,
        values_start: levels_size,
        values_end: body_len,
    })
}
