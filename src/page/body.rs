//! Page-body framing, checksum verification, and section decompression for V1 and V2
//! Parquet pages.

use std::ops::Range;

use crate::errors::PageError;
use crate::page::codec::{Codec, Codecs};

/// The sections of a page's body as byte ranges of the buffer it is read from (the
/// stored body, or the reader's scratch once decompressed): its definition levels, then
/// its values.
///
/// Three offsets, as the values start where the levels end: a page being read holds one,
/// and its size is held to a bound (`ActivePage` in `column/page/`). An encoding's own
/// sub-header (a dictionary-encoded page's 1-byte bit width, an `RLE` `BOOLEAN` page's
/// 4-byte length) stays inside the values, for the values decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PageLayout {
    definition_levels_start: u32,
    values_start: u32,
    values_end: u32,
}

impl PageLayout {
    /// A body of `size` bytes of values and no levels.
    pub(crate) const fn values_only(size: u32) -> Self {
        Self {
            definition_levels_start: 0,
            values_start: 0,
            values_end: size,
        }
    }

    /// A body whose `values` follow its `definition_levels`.
    pub(crate) fn new(definition_levels: Range<u32>, values: Range<u32>) -> Self {
        debug_assert!(definition_levels.start <= definition_levels.end);
        debug_assert_eq!(definition_levels.end, values.start);
        debug_assert!(values.start <= values.end);
        Self {
            definition_levels_start: definition_levels.start,
            values_start: values.start,
            values_end: values.end,
        }
    }

    /// Bytes of the values section.
    pub(crate) const fn values_size(self) -> u32 {
        self.values_end - self.values_start
    }

    /// Slices the definition levels out of `buf`, which may end where they do.
    pub(crate) fn definition_levels(self, buf: &[u8]) -> &[u8] {
        &buf[self.definition_levels_start as usize..self.values_start as usize]
    }

    /// Slices `(definition_levels, values)` out of `buf`.
    #[inline]
    pub(crate) fn slices(self, buf: &[u8]) -> (&[u8], &[u8]) {
        (
            self.definition_levels(buf),
            &buf[self.values_start as usize..self.values_end as usize],
        )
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

/// How a V1 data page stores its definition levels ahead of its values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LevelsEncoding {
    /// A 4-byte little-endian length, then an RLE/bit-packed hybrid stream. A V2 page's
    /// levels are this stream alone, its header giving their length.
    Rle,
    /// Deprecated `BIT_PACKED`: a fixed number of bits an entry, most significant bit
    /// first, in whole bytes and with no length.
    BitPacked,
}

/// Frames the decompressed body of a V1 page whose `entry_count` definition levels, of
/// `bit_width` bits, are stored as `encoding` ahead of its values. Hybrid levels give
/// their own length; `BIT_PACKED` levels take the whole bytes their bits need.
///
/// # Errors
///
/// Returns [`PageError::LevelsTruncated`] if `body` holds fewer bytes than its level
/// section requires, or [`PageError::PageTooLarge`] if `body` exceeds `u32::MAX` bytes.
pub(crate) fn frame_v1_body(
    body: &[u8],
    encoding: LevelsEncoding,
    entry_count: u32,
    bit_width: u8,
) -> Result<PageLayout, PageError> {
    let Ok(body_size) = u32::try_from(body.len()) else {
        return Err(PageError::PageTooLarge {
            size: u32::MAX,
            limit: u32::MAX,
        });
    };
    let (definition_levels_start, levels_size) = match encoding {
        LevelsEncoding::Rle => {
            let Some(levels_size) = body.first_chunk::<4>() else {
                return Err(PageError::LevelsTruncated {
                    needed: 4,
                    found: body_size,
                });
            };
            (4, u64::from(u32::from_le_bytes(*levels_size)))
        }
        LevelsEncoding::BitPacked => {
            let levels_bits = u64::from(entry_count) * u64::from(bit_width);
            (0, levels_bits.div_ceil(8))
        }
    };
    let needed = u64::from(definition_levels_start) + levels_size;
    if needed > u64::from(body_size) {
        return Err(PageError::LevelsTruncated {
            needed,
            found: body_size,
        });
    }
    // At most `body_size`, just checked.
    let values_start = needed as u32;
    Ok(PageLayout::new(
        definition_levels_start..values_start,
        values_start..body_size,
    ))
}

/// The byte lengths a V2 page's header gives its level sections, stored as they are
/// ahead of its values.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct V2LevelsSizes {
    pub(crate) repetition_levels_size: u32,
    pub(crate) definition_levels_size: u32,
}

/// Frames a V2 page of `uncompressed_size` bytes whose levels take `levels_sizes`: its
/// repetition levels, passed over, then its definition levels, then its values.
///
/// The caller found both level sections to fit the page when it parsed the header.
pub(crate) fn frame_v2_body(levels_sizes: V2LevelsSizes, uncompressed_size: u32) -> PageLayout {
    let values_start = levels_sizes.repetition_levels_size + levels_sizes.definition_levels_size;
    debug_assert!(values_start <= uncompressed_size);
    PageLayout::new(
        levels_sizes.repetition_levels_size..values_start,
        values_start..uncompressed_size,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_v1_body_splits_rle_levels_and_rejects_short_bodies() {
        let frame = |body| frame_v1_body(body, LevelsEncoding::Rle, 2, 1);
        let body = [2_u8, 0, 0, 0, 0x03, 0x05, 0xAA, 0xBB];
        let layout = frame(&body).unwrap();
        assert_eq!(layout, PageLayout::new(4..6, 6..8));
        assert_eq!(layout.slices(&body), (&[0x03, 0x05][..], &[0xAA, 0xBB][..]));
        assert_eq!(layout.values_size(), 2);

        // Fewer than 4 bytes for the length prefix.
        assert_eq!(
            frame(&[1, 2, 3]),
            Err(PageError::LevelsTruncated {
                needed: 4,
                found: 3,
            })
        );
        // Prefix declares more bytes than follow it, including `u32::MAX` overflow check.
        assert_eq!(
            frame(&[5, 0, 0, 0, 1, 2, 3, 4]),
            Err(PageError::LevelsTruncated {
                needed: 9,
                found: 8,
            })
        );
        assert_eq!(
            frame(&[0xFF, 0xFF, 0xFF, 0xFF]),
            Err(PageError::LevelsTruncated {
                needed: 4 + u64::from(u32::MAX),
                found: 4,
            })
        );
    }

    #[test]
    fn frame_v1_body_splits_bit_packed_levels_and_rejects_short_bodies() {
        let frame = |body, entry_count, bit_width| {
            frame_v1_body(body, LevelsEncoding::BitPacked, entry_count, bit_width)
        };
        // 13 entries at 1 bit = 2 level bytes; 2 bytes of values follow.
        let body = [0xAA, 0xBB, 1, 2];
        let layout = frame(&body, 13, 1).unwrap();
        assert_eq!(layout, PageLayout::new(0..2, 2..4));
        assert_eq!(layout.slices(&body), (&[0xAA, 0xBB][..], &[1, 2][..]));

        // 5 entries at 3 bits = 15 bits -> 2 bytes; body of 1 byte is too short.
        assert_eq!(
            frame(&[0xFF], 5, 3),
            Err(PageError::LevelsTruncated {
                needed: 2,
                found: 1,
            })
        );
        // 20 entries at 1 bit = 3 bytes; body of 2 bytes is too short.
        assert_eq!(
            frame(&[0xFF, 0xFF], 20, 1),
            Err(PageError::LevelsTruncated {
                needed: 3,
                found: 2,
            })
        );
    }

    #[test]
    fn frame_v2_body_skips_repetition_levels_and_frames_definition_levels() {
        let body = [0_u8, 0, 0x03, 0x05, 0xAA, 0xBB];
        let sizes = |repetition_levels_size, definition_levels_size| V2LevelsSizes {
            repetition_levels_size,
            definition_levels_size,
        };
        let layout = frame_v2_body(sizes(2, 2), 6);
        assert_eq!(layout, PageLayout::new(2..4, 4..6));
        assert_eq!(layout.slices(&body), (&[0x03, 0x05][..], &[0xAA, 0xBB][..]));
        assert_eq!(frame_v2_body(sizes(0, 0), 6), PageLayout::values_only(6));
    }
}
