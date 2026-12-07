//! Page-body framing, checksum verification, and section decompression for V1 and V2
//! Parquet pages.

use std::ops::Range;

use crate::errors::PageError;
use crate::page::codec::{Codec, Codecs};

/// The sections of a page's body as byte ranges of the buffer it is read from (the
/// stored body, or the reader's scratch once decompressed): its repetition levels, its
/// definition levels, then its values. A section the page does not store is empty.
///
/// Five offsets: the values start where the definition levels end, but in a V1 page the
/// definition levels' 4-byte length sits between them and the repetition levels. A page
/// being read holds one, and its size is held to a bound (`ActivePage` in
/// `column/page/`). An encoding's own sub-header (a dictionary-encoded page's 1-byte bit
/// width, an `RLE` `BOOLEAN` page's 4-byte length) stays inside the values, for the
/// values decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PageLayout {
    repetition_levels_start: u32,
    repetition_levels_end: u32,
    definition_levels_start: u32,
    values_start: u32,
    values_end: u32,
}

impl PageLayout {
    /// A body of `size` bytes of values and no levels.
    pub(crate) const fn values_only(size: u32) -> Self {
        Self {
            repetition_levels_start: 0,
            repetition_levels_end: 0,
            definition_levels_start: 0,
            values_start: 0,
            values_end: size,
        }
    }

    /// A body whose `definition_levels` follow its `repetition_levels`, and whose `values`
    /// follow its definition levels.
    pub(crate) fn new(
        repetition_levels: Range<u32>,
        definition_levels: Range<u32>,
        values: Range<u32>,
    ) -> Self {
        debug_assert!(repetition_levels.start <= repetition_levels.end);
        debug_assert!(repetition_levels.end <= definition_levels.start);
        debug_assert!(definition_levels.start <= definition_levels.end);
        debug_assert_eq!(definition_levels.end, values.start);
        debug_assert!(values.start <= values.end);
        Self {
            repetition_levels_start: repetition_levels.start,
            repetition_levels_end: repetition_levels.end,
            definition_levels_start: definition_levels.start,
            values_start: values.start,
            values_end: values.end,
        }
    }

    /// Bytes of the values section.
    pub(crate) const fn values_size(self) -> u32 {
        self.values_end - self.values_start
    }

    /// Slices the repetition levels out of `buf`, which may end where they do.
    pub(crate) fn repetition_levels(self, buf: &[u8]) -> &[u8] {
        &buf[self.repetition_levels_start as usize..self.repetition_levels_end as usize]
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

/// How a V1 data page stores a level section ahead of its values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LevelsEncoding {
    /// A 4-byte little-endian length, then an RLE/bit-packed hybrid stream. A V2 page's
    /// levels are this stream alone, its header giving their length.
    Rle,
    /// Deprecated `BIT_PACKED`: a fixed number of bits an entry, most significant bit
    /// first, in whole bytes and with no length.
    BitPacked,
}

/// How one level section of a V1 page is stored: its encoding, and the bits an entry
/// takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct V1LevelsFormat {
    pub(crate) encoding: LevelsEncoding,
    pub(crate) bit_width: u8,
}

/// The level sections a V1 page stores ahead of its values, each `None` when the page
/// has none of that kind (a column whose maximum level of that kind is 0).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct V1Levels {
    pub(crate) repetition_levels: Option<V1LevelsFormat>,
    pub(crate) definition_levels: Option<V1LevelsFormat>,
}

/// Frames the decompressed body of a V1 page of `entry_count` entries whose `levels` are
/// stored ahead of its values: its repetition levels, then its definition levels. Hybrid
/// levels give their own length; `BIT_PACKED` levels take the whole bytes their bits
/// need.
///
/// # Errors
///
/// Returns [`PageError::LevelsTruncated`] if `body` holds fewer bytes than a level
/// section requires, or [`PageError::PageTooLarge`] if `body` exceeds `u32::MAX` bytes.
pub(crate) fn frame_v1_body(
    body: &[u8],
    entry_count: u32,
    levels: V1Levels,
) -> Result<PageLayout, PageError> {
    let Ok(body_size) = u32::try_from(body.len()) else {
        return Err(PageError::PageTooLarge {
            size: u32::MAX,
            limit: u32::MAX,
        });
    };
    let repetition_levels = match levels.repetition_levels {
        Some(format) => frame_v1_levels(body, 0, entry_count, format)?,
        None => 0..0,
    };
    let definition_levels = match levels.definition_levels {
        Some(format) => frame_v1_levels(body, repetition_levels.end, entry_count, format)?,
        None => repetition_levels.end..repetition_levels.end,
    };
    let values_start = definition_levels.end;
    Ok(PageLayout::new(
        repetition_levels,
        definition_levels,
        values_start..body_size,
    ))
}

/// Frames one level section of a V1 page's `body` that starts at `start` (`<=
/// body.len()`), stored as `format`, and returns its stream's bytes: after the length,
/// for hybrid levels.
fn frame_v1_levels(
    body: &[u8],
    start: u32,
    entry_count: u32,
    format: V1LevelsFormat,
) -> Result<Range<u32>, PageError> {
    // The caller checked that `body` fits a `u32`.
    let body_size = body.len() as u32;
    debug_assert!(start <= body_size);
    let (stream_start, stream_size) = match format.encoding {
        LevelsEncoding::Rle => {
            let Some(stream_size) = body[start as usize..].first_chunk::<4>() else {
                return Err(PageError::LevelsTruncated {
                    needed: u64::from(start) + 4,
                    found: body_size,
                });
            };
            // At most `body_size`, just checked.
            (start + 4, u64::from(u32::from_le_bytes(*stream_size)))
        }
        LevelsEncoding::BitPacked => {
            let stream_bits = u64::from(entry_count) * u64::from(format.bit_width);
            (start, stream_bits.div_ceil(8))
        }
    };
    let needed = u64::from(stream_start) + stream_size;
    if needed > u64::from(body_size) {
        return Err(PageError::LevelsTruncated {
            needed,
            found: body_size,
        });
    }
    // At most `body_size`, just checked.
    Ok(stream_start..needed as u32)
}

/// The byte lengths a V2 page's header gives its level sections, stored as they are
/// ahead of its values.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct V2LevelsSizes {
    pub(crate) repetition_levels_size: u32,
    pub(crate) definition_levels_size: u32,
}

/// Frames a V2 page of `uncompressed_size` bytes whose levels take `levels_sizes`: its
/// repetition levels, then its definition levels, then its values.
///
/// The caller found both level sections to fit the page when it parsed the header.
pub(crate) fn frame_v2_body(levels_sizes: V2LevelsSizes, uncompressed_size: u32) -> PageLayout {
    let repetition_levels_end = levels_sizes.repetition_levels_size;
    let values_start = repetition_levels_end + levels_sizes.definition_levels_size;
    debug_assert!(values_start <= uncompressed_size);
    PageLayout::new(
        0..repetition_levels_end,
        repetition_levels_end..values_start,
        values_start..uncompressed_size,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const RLE_1: V1LevelsFormat = V1LevelsFormat {
        encoding: LevelsEncoding::Rle,
        bit_width: 1,
    };

    /// V1 level sections of `definition_levels` alone.
    const fn definition_only(definition_levels: V1LevelsFormat) -> V1Levels {
        V1Levels {
            repetition_levels: None,
            definition_levels: Some(definition_levels),
        }
    }

    const fn bit_packed(bit_width: u8) -> V1LevelsFormat {
        V1LevelsFormat {
            encoding: LevelsEncoding::BitPacked,
            bit_width,
        }
    }

    #[test]
    fn frame_v1_body_splits_rle_levels_and_rejects_short_bodies() {
        let frame = |body| frame_v1_body(body, 2, definition_only(RLE_1));
        let body = [2_u8, 0, 0, 0, 0x03, 0x05, 0xAA, 0xBB];
        let layout = frame(&body).unwrap();
        assert_eq!(layout, PageLayout::new(0..0, 4..6, 6..8));
        assert_eq!(layout.slices(&body), (&[0x03, 0x05][..], &[0xAA, 0xBB][..]));
        assert_eq!(layout.repetition_levels(&body), &[0_u8; 0]);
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
            frame_v1_body(body, entry_count, definition_only(bit_packed(bit_width)))
        };
        // 13 entries at 1 bit = 2 level bytes; 2 bytes of values follow.
        let body = [0xAA, 0xBB, 1, 2];
        let layout = frame(&body, 13, 1).unwrap();
        assert_eq!(layout, PageLayout::new(0..0, 0..2, 2..4));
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
    fn frame_v1_body_puts_repetition_levels_ahead_of_definition_levels() {
        let levels = |repetition_levels, definition_levels| V1Levels {
            repetition_levels: Some(repetition_levels),
            definition_levels: Some(definition_levels),
        };
        // Hybrid repetition levels, then hybrid definition levels, each with its length.
        let body = [2_u8, 0, 0, 0, 0x11, 0x22, 1, 0, 0, 0, 0x33, 0xAA, 0xBB];
        let layout = frame_v1_body(&body, 2, levels(RLE_1, RLE_1)).unwrap();
        assert_eq!(layout, PageLayout::new(4..6, 10..11, 11..13));
        assert_eq!(layout.repetition_levels(&body), &[0x11, 0x22]);
        assert_eq!(layout.slices(&body), (&[0x33][..], &[0xAA, 0xBB][..]));

        // `BIT_PACKED` repetition levels take the bytes their bits need, with no length:
        // 5 entries at 2 bits are 2 bytes, then 5 at 1 bit 1 byte.
        let packed_body = [0x11, 0x22, 0x33, 0xAA];
        let packed_layout =
            frame_v1_body(&packed_body, 5, levels(bit_packed(2), bit_packed(1))).unwrap();
        assert_eq!(packed_layout, PageLayout::new(0..2, 2..3, 3..4));
        assert_eq!(packed_layout.repetition_levels(&packed_body), &[0x11, 0x22]);
        let truncated = frame_v1_body(&packed_body, 5, levels(bit_packed(2), RLE_1));
        assert_eq!(
            truncated,
            Err(PageError::LevelsTruncated {
                needed: 6,
                found: 4,
            })
        );

        // Repetition levels alone.
        let repetition_only = V1Levels {
            repetition_levels: Some(RLE_1),
            definition_levels: None,
        };
        let rep_only_body = [1_u8, 0, 0, 0, 0x11, 0xAA];
        let rep_only_layout = frame_v1_body(&rep_only_body, 2, repetition_only).unwrap();
        assert_eq!(rep_only_layout, PageLayout::new(4..5, 5..5, 5..6));

        // A repetition-level length prefix cut short, and one past the body.
        let both = levels(RLE_1, RLE_1);
        assert_eq!(
            frame_v1_body(&[2, 0, 0], 2, both),
            Err(PageError::LevelsTruncated {
                needed: 4,
                found: 3,
            })
        );
        assert_eq!(
            frame_v1_body(&[9, 0, 0, 0, 0x11, 0x22], 2, both),
            Err(PageError::LevelsTruncated {
                needed: 13,
                found: 6,
            })
        );
        // Definition levels whose length prefix is cut short after whole repetition levels.
        assert_eq!(
            frame_v1_body(&[1, 0, 0, 0, 0x11, 3, 0], 2, both),
            Err(PageError::LevelsTruncated {
                needed: 9,
                found: 7,
            })
        );
    }
}
