//! Page-body framing, checksum verification, and section decompression for V1 and V2
//! Parquet pages.

use std::ops::Range;
use std::sync::Arc;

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

    /// Byte offset of the values section within the uncompressed page body.
    pub(crate) const fn values_start(self) -> u32 {
        self.values_start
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

    /// Slices the values out of `buf`.
    #[inline]
    pub(crate) fn values(self, buf: &[u8]) -> &[u8] {
        &buf[self.values_start as usize..self.values_end as usize]
    }

    /// Slices the values out of `buf` when `buf` holds only the values section starting
    /// at offset 0 (a compressed V2 page whose levels stay in the stored body).
    #[inline]
    pub(crate) fn values_unshifted(self, buf: &[u8]) -> &[u8] {
        &buf[..self.values_size() as usize]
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
fn ensure_scratch(scratch: &mut Vec<u8>, size: usize) -> &mut [u8] {
    if scratch.len() < size {
        scratch.resize(size, 0);
    }
    &mut scratch[..size]
}

/// Ensures `scratch` is uniquely owned and at least `size` bytes long, returning
/// `&mut scratch[..size]`.
///
/// When `scratch` is uniquely owned (`strong_count == 1`), reuses the existing `Vec<u8>`
/// in place via [`ensure_scratch`] with zero allocations and zero zero-fill. When a live
/// `ViewBuffer` still shares the previous page (`strong_count > 1`), allocates a fresh
/// `Arc<Vec<u8>>` of `size` bytes.
pub(crate) fn ensure_scratch_arc(scratch: &mut Arc<Vec<u8>>, size: usize) -> &mut [u8] {
    if Arc::strong_count(scratch) != 1 || Arc::weak_count(scratch) != 0 {
        *scratch = Arc::new(vec![0_u8; size]);
    }
    if let Some(vec) = Arc::get_mut(scratch) {
        ensure_scratch(vec, size)
    } else {
        debug_assert!(false, "freshly allocated Arc has strong_count == 1");
        &mut []
    }
}

/// Rotates a 2-slot alternating `Arc<Vec<u8>>` pair when `primary` is still shared by a
/// live `ViewBuffer` (`strong_count > 1`).
///
/// If `spare` is already uniquely owned (`strong_count == 1`), swaps `primary` and `spare`
/// so the next page reuses `spare`'s capacity in place with zero allocations. Otherwise
/// stashes `primary` in `spare` and replaces `primary` with an empty `Arc` ready to grow.
#[inline]
pub(crate) fn rotate_scratch_arc(primary: &mut Arc<Vec<u8>>, spare: &mut Option<Arc<Vec<u8>>>) {
    if Arc::strong_count(primary) <= 1 {
        return;
    }
    if let Some(spare_arc) = spare.as_mut()
        && Arc::strong_count(spare_arc) == 1
    {
        std::mem::swap(primary, spare_arc);
    } else {
        let prev = std::mem::replace(primary, Arc::new(Vec::new()));
        *spare = Some(prev);
    }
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

/// How one level section of a V1 page is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum V1LevelsFormat {
    /// A 4-byte little-endian length, then an RLE/bit-packed hybrid stream.
    Rle,
    /// Deprecated `BIT_PACKED`: `bit_width` bits per entry, MSB first, in whole bytes.
    BitPacked { bit_width: u8 },
}

impl V1LevelsFormat {
    /// Builds a V1 level format from its encoding and `bit_width` (ignored for `Rle`).
    #[inline]
    pub(crate) const fn new(encoding: LevelsEncoding, bit_width: u8) -> Self {
        match encoding {
            LevelsEncoding::Rle => Self::Rle,
            LevelsEncoding::BitPacked => Self::BitPacked { bit_width },
        }
    }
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
            size: body.len() as u64,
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
    let (stream_start, stream_size) = match format {
        V1LevelsFormat::Rle => {
            let Some(stream_size) = body[start as usize..].first_chunk::<4>() else {
                return Err(PageError::LevelsTruncated {
                    needed: u64::from(start) + 4,
                    found: body_size,
                });
            };
            // At most `body_size`, just checked.
            (start + 4, u64::from(u32::from_le_bytes(*stream_size)))
        }
        V1LevelsFormat::BitPacked { bit_width } => {
            let stream_bits = u64::from(entry_count) * u64::from(bit_width);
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
/// # Errors
///
/// Returns [`PageError::LevelsTruncated`] if `levels_sizes` exceed `uncompressed_size`.
pub(crate) fn frame_v2_body(
    levels_sizes: V2LevelsSizes,
    uncompressed_size: u32,
) -> Result<PageLayout, PageError> {
    let repetition_levels_end = levels_sizes.repetition_levels_size;
    let needed = u64::from(repetition_levels_end) + u64::from(levels_sizes.definition_levels_size);
    let Some(values_start) = repetition_levels_end
        .checked_add(levels_sizes.definition_levels_size)
        .filter(|&end| end <= uncompressed_size)
    else {
        return Err(PageError::LevelsTruncated {
            needed,
            found: uncompressed_size,
        });
    };
    Ok(PageLayout::new(
        0..repetition_levels_end,
        repetition_levels_end..values_start,
        values_start..uncompressed_size,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_v2_body_rejects_levels_exceeding_uncompressed_size_or_overflowing() {
        assert_eq!(
            frame_v2_body(
                V2LevelsSizes {
                    repetition_levels_size: 6,
                    definition_levels_size: 5,
                },
                10,
            ),
            Err(PageError::LevelsTruncated {
                needed: 11,
                found: 10,
            })
        );
        assert_eq!(
            frame_v2_body(
                V2LevelsSizes {
                    repetition_levels_size: u32::MAX,
                    definition_levels_size: 1,
                },
                u32::MAX,
            ),
            Err(PageError::LevelsTruncated {
                needed: u64::from(u32::MAX) + 1,
                found: u32::MAX,
            })
        );
        let layout = frame_v2_body(
            V2LevelsSizes {
                repetition_levels_size: 2,
                definition_levels_size: 3,
            },
            10,
        )
        .unwrap();
        assert_eq!(layout.values_size(), 5);
    }

    #[test]
    fn rotate_scratch_arc_reuses_two_slots_without_reallocating() {
        let mut primary = Arc::new(Vec::new());
        let mut spare: Option<Arc<Vec<u8>>> = None;

        // Unshared primary stays in place and never populates `spare`.
        let buf1 = ensure_scratch_arc(&mut primary, 64);
        buf1.fill(1);
        let ptr1 = primary.as_ptr();
        rotate_scratch_arc(&mut primary, &mut spare);
        assert!(spare.is_none());
        assert_eq!(primary.as_ptr(), ptr1);

        // Page 1 is shared with a live `ViewBuffer`: rotation stashes it in `spare`.
        let held_page1 = Arc::clone(&primary);
        rotate_scratch_arc(&mut primary, &mut spare);
        assert!(spare.is_some());
        let buf2 = ensure_scratch_arc(&mut primary, 64);
        buf2.fill(2);
        let ptr2 = primary.as_ptr();
        assert_ne!(ptr2, ptr1);

        // Once page 1's `ViewBuffer` drops while page 2 is held, rotation reuses page 1's
        // exact backing allocation (`ptr1`) with zero reallocation.
        drop(held_page1);
        let held_page2 = Arc::clone(&primary);
        rotate_scratch_arc(&mut primary, &mut spare);
        let buf3 = ensure_scratch_arc(&mut primary, 64);
        buf3.fill(3);
        assert_eq!(primary.as_ptr(), ptr1);
        assert_eq!(held_page2.as_slice(), &[2; 64]);
        drop(held_page2);
    }
}
