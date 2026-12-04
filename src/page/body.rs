//! Page-body framing, checksum verification, and section decompression for V1 and V2
//! Parquet pages.

use crate::errors::PageError;
use crate::page::codec::{Codec, Codecs};

/// Byte offsets of the definition levels (`levels_start..values_start`) and raw values
/// (`values_start..values_end`) inside a prepared page buffer (either the file bytes or
/// the reader's scratch buffer).
///
/// Encoding-specific sub-headers inside the values section (such as a dictionary page's
/// 1-byte `bit_width` or an `RLE` `BOOLEAN` page's 4-byte length prefix) remain inside
/// `values_start..values_end` and are handled by the values decoder.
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
///
/// # Errors
///
/// Returns [`PageError::LevelsTruncated`] if `body` ends before the 4-byte length prefix
/// or holds fewer bytes than the prefix declares, or [`PageError::PageTooLarge`] if
/// `body` exceeds `u32::MAX` bytes.
pub(crate) fn frame_v1_nullable_body(body: &[u8]) -> Result<PageLayout, PageError> {
    let Ok(body_len) = u32::try_from(body.len()) else {
        return Err(PageError::PageTooLarge {
            size: u32::MAX,
            limit: u32::MAX,
        });
    };
    let Some((len_bytes, rest)) = body.split_first_chunk::<4>() else {
        return Err(PageError::LevelsTruncated {
            needed: 4,
            found: body_len,
        });
    };
    let levels_len = u32::from_le_bytes(*len_bytes);
    if u64::from(levels_len) > rest.len() as u64 {
        return Err(PageError::LevelsTruncated {
            needed: 4 + u64::from(levels_len),
            found: body_len,
        });
    }
    // `levels_len <= rest.len() == body_len - 4`, so `4 + levels_len <= body_len`.
    let values_start = 4 + levels_len;
    debug_assert!(values_start <= body_len);
    Ok(PageLayout {
        levels_start: 4,
        values_start,
        values_end: body_len,
    })
}

/// Frames the decompressed body of a V1 nullable page of `value_count` rows whose
/// definition levels are `BIT_PACKED`: `bit_width` bits a row in whole bytes, with no
/// length prefix, then the values.
///
/// # Errors
///
/// Returns [`PageError::LevelsTruncated`] if `body` holds fewer bytes than the
/// `BIT_PACKED` levels require, or [`PageError::PageTooLarge`] if `body` exceeds
/// `u32::MAX` bytes.
pub(crate) fn frame_v1_bit_packed_body(
    body: &[u8],
    value_count: u32,
    bit_width: u8,
) -> Result<PageLayout, PageError> {
    let Ok(body_len) = u32::try_from(body.len()) else {
        return Err(PageError::PageTooLarge {
            size: u32::MAX,
            limit: u32::MAX,
        });
    };
    let levels_bits = u64::from(value_count) * u64::from(bit_width);
    let needed = levels_bits.div_ceil(8);
    if needed > u64::from(body_len) {
        return Err(PageError::LevelsTruncated {
            needed,
            found: body_len,
        });
    }
    // `needed <= body_len <= u32::MAX`.
    let values_start = u32::try_from(needed).unwrap_or(body_len);
    Ok(PageLayout {
        levels_start: 0,
        values_start,
        values_end: body_len,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_v1_nullable_body_splits_length_prefixed_levels_and_rejects_short_bodies() {
        let body = [2_u8, 0, 0, 0, 0x03, 0x05, 0xAA, 0xBB];
        let layout = frame_v1_nullable_body(&body).unwrap();
        assert_eq!(
            layout,
            PageLayout {
                levels_start: 4,
                values_start: 6,
                values_end: 8,
            }
        );
        assert_eq!(layout.slices(&body), (&[0x03, 0x05][..], &[0xAA, 0xBB][..]));
        assert_eq!(layout.values_bytes(), 2);

        // Fewer than 4 bytes for the length prefix.
        assert_eq!(
            frame_v1_nullable_body(&[1, 2, 3]),
            Err(PageError::LevelsTruncated {
                needed: 4,
                found: 3,
            })
        );
        // Prefix declares more bytes than follow it, including `u32::MAX` overflow check.
        assert_eq!(
            frame_v1_nullable_body(&[5, 0, 0, 0, 1, 2, 3, 4]),
            Err(PageError::LevelsTruncated {
                needed: 9,
                found: 8,
            })
        );
        assert_eq!(
            frame_v1_nullable_body(&[0xFF, 0xFF, 0xFF, 0xFF]),
            Err(PageError::LevelsTruncated {
                needed: 4 + u64::from(u32::MAX),
                found: 4,
            })
        );
    }

    #[test]
    fn frame_v1_bit_packed_body_splits_exact_bytes_and_rejects_short_bodies() {
        // 13 rows at 1 bit = 2 level bytes; 2 bytes of values follow.
        let body = [0xAA, 0xBB, 1, 2];
        let layout = frame_v1_bit_packed_body(&body, 13, 1).unwrap();
        assert_eq!(
            layout,
            PageLayout {
                levels_start: 0,
                values_start: 2,
                values_end: 4,
            }
        );
        assert_eq!(layout.slices(&body), (&[0xAA, 0xBB][..], &[1, 2][..]));

        // 5 rows at 3 bits = 15 bits -> 2 bytes; body of 1 byte is too short.
        assert_eq!(
            frame_v1_bit_packed_body(&[0xFF], 5, 3),
            Err(PageError::LevelsTruncated {
                needed: 2,
                found: 1,
            })
        );
        // 20 rows at 1 bit = 3 bytes; body of 2 bytes is too short.
        assert_eq!(
            frame_v1_bit_packed_body(&[0xFF, 0xFF], 20, 1),
            Err(PageError::LevelsTruncated {
                needed: 3,
                found: 2,
            })
        );
    }
}
