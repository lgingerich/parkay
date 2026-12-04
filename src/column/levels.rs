//! A page's definition levels: what its first run tells of the whole page
//! ([`PageLevels`]), and turning levels into the leaf validity bitmap and any optional
//! ancestors' bitmaps, one step of rows at a time.
//!
//! The RLE decoders return the symbols a stream holds; what a level means (its maximum,
//! the threshold each ancestor is valid at) is decided here.

use super::errors::DecodeError;
use super::layout::{PageValues, RowValidity};
use super::output::AncestorValidity;
use crate::encoding::rle::{
    BitPackedMsb, BitRleDecoder, ByteRleDecoder, ByteRun, ByteRunSink, bit_width_for_max,
    compact_plane,
};
use crate::errors::RleError;
use crate::primitives::{
    BitCursor, BitMaskSlice, Bits, BitsMut, bytes_ge_mask_64, bytes_ge_mask_tail, copy_bits,
    count_ones_bits, fill_bits, write_word_bits,
};

/// How a nullable page's definition levels are encoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LevelsEncoding {
    /// An RLE/bit-packed hybrid stream.
    Rle,
    /// `BIT_PACKED` 1-bit levels already reversed into LSB-first order.
    BitPackedReversed,
    /// Deprecated V1 `BIT_PACKED` multi-bit (`2..=8`) levels in MSB-first order.
    BitPackedMsb,
}

/// Classification of a page's definition levels after inspecting the first run, and
/// where their decoding is.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum PageLevels {
    /// Every row is valid for the leaf and every optional ancestor: a required page, or
    /// a first run of `definition_level_max` covering every row.
    #[default]
    AllValid,
    /// The first run alone is a repeated run of `level < definition_level_max` covering
    /// every row: every leaf row is null, while an ancestor with `threshold <= level` is
    /// valid for every row.
    AllNull { level: u8 },
    /// Flat nullable page (`definition_level_max == 1`) with bit-packed levels or several
    /// runs: decoded straight into the leaf validity bitmap.
    Flat(BitRleDecoder),
    /// Nested nullable page (`definition_level_max >= 2`) with bit-packed levels or
    /// several runs.
    Nested {
        decoder: ByteRleDecoder,
        max_level: u8,
    },
    /// Nested nullable page whose levels are deprecated V1 `BIT_PACKED`.
    NestedMsb {
        decoder: BitPackedMsb,
        max_level: u8,
    },
}

// `PageLevels` sits in every page's state; keep it as small as one decoder.
const _: () = assert!(size_of::<PageLevels>() == 16);

impl PageLevels {
    /// Classifies the definition levels `levels` of a nullable page of `value_count`
    /// (`> 0`) rows.
    ///
    /// A page whose levels begin with one repeated run covering every row is proven
    /// all-valid or all-null without decoding further; otherwise the decoder comes back
    /// with its first run loaded.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::LevelsInvalid`] if `levels_encoding` cannot hold levels of
    /// `definition_level_max`, and [`RleError`] if the first run is malformed, truncated,
    /// or holds a level above `definition_level_max`.
    pub(super) fn classify(
        levels: &[u8],
        levels_encoding: LevelsEncoding,
        definition_level_max: u8,
        value_count: u32,
    ) -> Result<Self, DecodeError> {
        debug_assert!(value_count > 0);
        Ok(match levels_encoding {
            LevelsEncoding::Rle => match definition_level_max {
                0 => return Err(DecodeError::LevelsInvalid),
                1 => classify_flat(levels, value_count)?,
                2..=u8::MAX => classify_nested(levels, value_count, definition_level_max)?,
            },
            LevelsEncoding::BitPackedReversed => match definition_level_max {
                1 => {
                    let decoder = BitRleDecoder::headerless(levels, value_count)?;
                    match count_ones_bits(levels, 0, value_count as usize) {
                        0 => Self::AllNull { level: 0 },
                        ones if ones == value_count => Self::AllValid,
                        _ => Self::Flat(decoder),
                    }
                }
                0 | 2..=u8::MAX => return Err(DecodeError::LevelsInvalid),
            },
            LevelsEncoding::BitPackedMsb => match definition_level_max {
                0 | 1 => return Err(DecodeError::LevelsInvalid),
                2..=u8::MAX => Self::NestedMsb {
                    decoder: BitPackedMsb::new(
                        levels,
                        value_count,
                        bit_width_for_max(definition_level_max),
                    )?,
                    max_level: definition_level_max,
                },
            },
        })
    }

    /// What the levels tell of the page's values before any is decoded.
    pub(super) const fn values(&self) -> PageValues {
        match self {
            Self::AllValid => PageValues::All,
            Self::AllNull { .. } => PageValues::None,
            Self::Flat(_) => PageValues::Some,
            Self::Nested { .. } | Self::NestedMsb { .. } => PageValues::SomeOrNone,
        }
    }

    /// Decodes the levels of the next `row_count` rows into `validity`, if there is one,
    /// and fills any requested `ancestors` validity bitmaps in the same pass.
    ///
    /// This is the one place levels become validity bits, for every value kind and
    /// encoding.
    pub(super) fn decode<'a>(
        &mut self,
        levels: &[u8],
        validity: Option<&'a mut [u8]>,
        ancestors: &mut [AncestorValidity<'_>],
        bit_offset: usize,
        row_count: u32,
    ) -> Result<RowValidity<'a>, DecodeError> {
        match self {
            Self::AllValid => {
                if let Some(validity) = validity {
                    fill_bits(validity, bit_offset, row_count, true);
                }
                for ancestor in ancestors {
                    fill_bits(ancestor.bitmap, bit_offset, row_count, true);
                }
                Ok(RowValidity::AllValid)
            }
            Self::AllNull { level } => {
                if let Some(validity) = validity {
                    fill_bits(validity, bit_offset, row_count, false);
                }
                for ancestor in ancestors {
                    let is_valid = *level >= ancestor.threshold;
                    fill_bits(ancestor.bitmap, bit_offset, row_count, is_valid);
                    if !is_valid {
                        ancestor.null_count += row_count;
                    }
                }
                Ok(RowValidity::AllNull)
            }
            Self::Flat(decoder) => {
                // Only a nullable column's page has levels, and `read` hands every
                // nullable column a bitmap, so this is not reached; it is an error, not a
                // panic.
                let Some(validity) = validity else {
                    return Err(DecodeError::ValidityMissing);
                };
                let valid_count = decoder.decode_bits(levels, validity, bit_offset, row_count)?;
                if !ancestors.is_empty() {
                    // `definition_level_max == 1`, so every validated ancestor has
                    // `threshold == 1`, matching the leaf validity bits identically.
                    let null_count = row_count - valid_count;
                    for ancestor in ancestors {
                        copy_bits(
                            Bits {
                                bytes: validity,
                                bit_offset,
                            },
                            BitsMut {
                                bytes: ancestor.bitmap,
                                bit_offset,
                            },
                            row_count as usize,
                        );
                        ancestor.null_count += null_count;
                    }
                }
                Ok(RowValidity::Mixed(BitMaskSlice {
                    bytes: validity,
                    bit_offset,
                    ones_count: valid_count,
                }))
            }
            Self::Nested { decoder, max_level } => decode_nested(
                decoder, *max_level, levels, validity, ancestors, bit_offset, row_count,
            ),
            Self::NestedMsb { decoder, max_level } => decode_nested(
                decoder, *max_level, levels, validity, ancestors, bit_offset, row_count,
            ),
        }
    }

    /// Passes over the levels of the next `row_count` rows, returning how many are not
    /// null.
    pub(super) fn skip(&mut self, levels: &[u8], row_count: u32) -> Result<u32, DecodeError> {
        match self {
            Self::AllValid => Ok(row_count),
            Self::AllNull { .. } => Ok(0),
            Self::Flat(decoder) => Ok(decoder.skip_bits(levels, row_count)?),
            Self::Nested { decoder, max_level } => {
                Ok(skip_nested(decoder, *max_level, levels, row_count)?)
            }
            Self::NestedMsb { decoder, max_level } => {
                Ok(skip_nested(decoder, *max_level, levels, row_count)?)
            }
        }
    }
}

/// Classifies the RLE/bit-packed hybrid levels of a flat page by their first run.
fn classify_flat(levels: &[u8], value_count: u32) -> Result<PageLevels, RleError> {
    let mut decoder = BitRleDecoder::new();
    Ok(match decoder.first_repeated_run(levels)? {
        Some((true, count)) if count >= value_count => PageLevels::AllValid,
        Some((false, count)) if count >= value_count => PageLevels::AllNull { level: 0 },
        Some(_) | None => PageLevels::Flat(decoder),
    })
}

/// Classifies the RLE/bit-packed hybrid levels of a nested page, of levels up to
/// `max_level` (`>= 2`), by their first run.
fn classify_nested(levels: &[u8], value_count: u32, max_level: u8) -> Result<PageLevels, RleError> {
    let mut decoder = ByteRleDecoder::new(bit_width_for_max(max_level));
    if let Some((level, count)) = decoder.first_repeated_run(levels)? {
        check_level(level, max_level)?;
        if count >= value_count {
            if level == max_level {
                return Ok(PageLevels::AllValid);
            }
            return Ok(PageLevels::AllNull { level });
        }
    }
    Ok(PageLevels::Nested { decoder, max_level })
}

/// A stream of nested levels walked as [`ByteRun`]s: hybrid, or deprecated MSB-first.
trait LevelStream {
    /// Bits per level.
    fn bit_width(&self) -> u8;

    /// Walks the next `count` levels of `input`, passing each stretch to `sink`.
    fn walk(
        &mut self,
        input: &[u8],
        count: u32,
        sink: &mut impl ByteRunSink,
    ) -> Result<(), RleError>;
}

impl LevelStream for ByteRleDecoder {
    fn bit_width(&self) -> u8 {
        Self::bit_width(self)
    }

    #[inline(always)]
    fn walk(
        &mut self,
        input: &[u8],
        count: u32,
        sink: &mut impl ByteRunSink,
    ) -> Result<(), RleError> {
        self.walk_runs(input, count, sink)
    }
}

impl LevelStream for BitPackedMsb {
    fn bit_width(&self) -> u8 {
        Self::bit_width(self)
    }

    fn walk(
        &mut self,
        input: &[u8],
        count: u32,
        sink: &mut impl ByteRunSink,
    ) -> Result<(), RleError> {
        self.walk_runs(input, count, sink)
    }
}

/// Checks a level is at most `max_level`.
#[inline]
fn check_level(level: u8, max_level: u8) -> Result<(), RleError> {
    if level > max_level {
        return Err(RleError::ValueOutOfRange {
            value: u32::from(level),
            max: u32::from(max_level),
        });
    }
    Ok(())
}

/// Checks every level in `levels` is at most `max_level`, folding the maximum so the
/// loop auto-vectorizes and branches once per chunk.
#[inline]
fn check_levels(levels: &[u8], max_level: u8) -> Result<(), RleError> {
    check_level(levels.iter().copied().fold(0_u8, u8::max), max_level)
}

/// The leaf validity of one stretch of levels: `level == max_level`.
#[derive(Clone, Copy)]
enum LeafBits {
    /// `count` rows, all valid or all null.
    Repeated { valid: bool, count: u32 },
    /// `count` (`1..=64`) rows, row `i` valid when bit `i` of `mask` is set (bits at and
    /// above `count` are zero).
    Word { mask: u64, count: u32 },
}

/// Checks one stretch of levels against `max_level` and returns its leaf validity.
///
/// `bounded`: every value of the levels' bit width is at most `max_level`, so unpacked
/// levels need no check.
#[inline(always)]
fn leaf_bits(run: ByteRun<'_>, max_level: u8, bounded: bool) -> Result<LeafBits, RleError> {
    match run {
        ByteRun::Repeated { value, count } => {
            check_level(value, max_level)?;
            Ok(LeafBits::Repeated {
                valid: value == max_level,
                count,
            })
        }
        ByteRun::BitPlanes2 { bit0, bit1, count } => {
            // Two-bit levels have `max_level` 2 or 3; a 3 is out of range only for 2. One
            // plane is compacted either way.
            let threes = [bit0[0] & bit1[0], bit0[1] & bit1[1]];
            let mask = if max_level == 2 {
                if threes[0] | threes[1] != 0 {
                    return Err(RleError::ValueOutOfRange { value: 3, max: 2 });
                }
                compact_plane(bit1)
            } else {
                compact_plane(threes)
            };
            Ok(LeafBits::Word { mask, count })
        }
        ByteRun::Symbols(levels) => {
            if !bounded {
                check_levels(levels, max_level)?;
            }
            // At most 64 levels.
            let count = u32::try_from(levels.len()).unwrap_or(64);
            let mask = match <&[u8; 64]>::try_from(levels) {
                Ok(full) => bytes_ge_mask_64(full, max_level),
                Err(_) => bytes_ge_mask_tail(levels, max_level),
            };
            Ok(LeafBits::Word { mask, count })
        }
    }
}

/// True when every value of `bit_width` bits is at most `max_level`.
const fn levels_bounded(bit_width: u8, max_level: u8) -> bool {
    (1_u16 << bit_width) == (max_level as u16) + 1
}

/// Ancestor validity bitmaps kept in inline stack [`BitCursor`]s during a nested level
/// decode step; schemas nested deeper than 8 optional structs fall back to direct bit
/// writes for the remaining ancestors.
const INLINE_ANCESTOR_CURSORS: usize = 8;

/// Writes the leaf validity of nested levels: `level == max_level`.
struct LeafSink<'a> {
    validity: &'a mut [u8],
    cursor: BitCursor,
    max_level: u8,
    /// Every value of the levels' bit width is at most `max_level`, so unpacked levels
    /// need no check.
    bounded: bool,
    valid_count: u32,
}

impl LeafSink<'_> {
    /// Checks one stretch of levels and writes its leaf validity, returning the
    /// stretch's row count.
    #[inline(always)]
    fn push(&mut self, run: ByteRun<'_>) -> Result<u32, RleError> {
        Ok(match leaf_bits(run, self.max_level, self.bounded)? {
            // A constant `value` keeps the inlined fill free of a branch on it.
            LeafBits::Repeated { valid: true, count } => {
                self.cursor.push_repeated(self.validity, true, count);
                self.valid_count += count;
                count
            }
            LeafBits::Repeated {
                valid: false,
                count,
            } => {
                self.cursor.push_repeated(self.validity, false, count);
                count
            }
            LeafBits::Word { mask, count } => {
                self.cursor.push_word(self.validity, mask, count);
                self.valid_count += mask.count_ones();
                count
            }
        })
    }
}

impl ByteRunSink for LeafSink<'_> {
    #[inline(always)]
    fn run(&mut self, run: ByteRun<'_>) -> Result<(), RleError> {
        self.push(run)?;
        Ok(())
    }
}

/// Writes the leaf validity of nested levels, and each ancestor's (`level >= threshold`).
struct AncestorSink<'a, 'b, 'c> {
    leaf: LeafSink<'a>,
    ancestors: &'b mut [AncestorValidity<'c>],
    /// Cursors of the first `INLINE_ANCESTOR_CURSORS` ancestors.
    cursors: &'b mut [BitCursor],
    /// Bit of the next row in every bitmap.
    bit_offset: usize,
}

impl ByteRunSink for AncestorSink<'_, '_, '_> {
    #[inline(always)]
    fn run(&mut self, run: ByteRun<'_>) -> Result<(), RleError> {
        let count = self.leaf.push(run)?;
        apply_run_to_ancestors(self.ancestors, self.cursors, self.bit_offset, run);
        self.bit_offset += count as usize;
        Ok(())
    }
}

/// Counts the valid rows of nested levels, checking them, without writing.
struct CountSink {
    max_level: u8,
    bounded: bool,
    valid_count: u32,
}

impl ByteRunSink for CountSink {
    #[inline(always)]
    fn run(&mut self, run: ByteRun<'_>) -> Result<(), RleError> {
        self.valid_count += match leaf_bits(run, self.max_level, self.bounded)? {
            LeafBits::Repeated { valid: true, count } => count,
            LeafBits::Repeated { valid: false, .. } => 0,
            LeafBits::Word { mask, .. } => mask.count_ones(),
        };
        Ok(())
    }
}

/// Decodes nested levels (`max_level >= 2`) for `row_count` rows into `validity` and any
/// requested `ancestors`.
///
/// Kept out of line so the 64-byte unpack buffer and nested-level loops do not inflate
/// the per-step page read for flat columns.
#[inline(never)]
fn decode_nested<'a>(
    decoder: &mut impl LevelStream,
    max_level: u8,
    levels: &[u8],
    validity: Option<&'a mut [u8]>,
    ancestors: &mut [AncestorValidity<'_>],
    bit_offset: usize,
    row_count: u32,
) -> Result<RowValidity<'a>, DecodeError> {
    let Some(validity) = validity else {
        return Err(DecodeError::ValidityMissing);
    };
    assert!((bit_offset + row_count as usize).div_ceil(8) <= validity.len());
    let mut leaf = LeafSink {
        cursor: BitCursor::new(validity, bit_offset),
        validity,
        max_level,
        bounded: levels_bounded(decoder.bit_width(), max_level),
        valid_count: 0,
    };
    if ancestors.is_empty() {
        decoder.walk(levels, row_count, &mut leaf)?;
    } else {
        let inline_count = ancestors.len().min(INLINE_ANCESTOR_CURSORS);
        let mut cursors = [BitCursor::default(); INLINE_ANCESTOR_CURSORS];
        for (cursor, ancestor) in cursors[..inline_count].iter_mut().zip(ancestors.iter()) {
            *cursor = BitCursor::new(ancestor.bitmap, bit_offset);
        }
        let mut sink = AncestorSink {
            leaf,
            ancestors: &mut *ancestors,
            cursors: &mut cursors[..inline_count],
            bit_offset,
        };
        decoder.walk(levels, row_count, &mut sink)?;
        leaf = sink.leaf;
        for (cursor, ancestor) in cursors[..inline_count].iter().zip(ancestors.iter_mut()) {
            cursor.finish(ancestor.bitmap);
        }
    }
    let LeafSink {
        validity: leaf_validity,
        cursor,
        valid_count,
        ..
    } = leaf;
    cursor.finish(leaf_validity);
    Ok(RowValidity::Mixed(BitMaskSlice {
        bytes: leaf_validity,
        bit_offset,
        ones_count: valid_count,
    }))
}

/// Passes over the next `row_count` nested levels, checking them, and returns how many
/// rows are valid.
fn skip_nested(
    decoder: &mut impl LevelStream,
    max_level: u8,
    levels: &[u8],
    row_count: u32,
) -> Result<u32, RleError> {
    let mut sink = CountSink {
        max_level,
        bounded: levels_bounded(decoder.bit_width(), max_level),
        valid_count: 0,
    };
    decoder.walk(levels, row_count, &mut sink)?;
    Ok(sink.valid_count)
}

/// Applies one checked stretch of levels to `ancestors` from bit `bit_offset`, streaming
/// the first `cursors.len()` ancestors through persistent [`BitCursor`]s and falling back
/// to direct bit writes for any beyond [`INLINE_ANCESTOR_CURSORS`]. Returns the
/// stretch's row count.
#[inline]
fn apply_run_to_ancestors(
    ancestors: &mut [AncestorValidity<'_>],
    cursors: &mut [BitCursor],
    bit_offset: usize,
    run: ByteRun<'_>,
) -> u32 {
    let (inline, overflow) = ancestors.split_at_mut(cursors.len());
    match run {
        ByteRun::Repeated { value, count } => {
            for (ancestor, cursor) in inline.iter_mut().zip(cursors.iter_mut()) {
                let is_valid = value >= ancestor.threshold;
                cursor.push_repeated(ancestor.bitmap, is_valid, count);
                if !is_valid {
                    ancestor.null_count += count;
                }
            }
            for ancestor in overflow {
                let is_valid = value >= ancestor.threshold;
                fill_bits(ancestor.bitmap, bit_offset, count, is_valid);
                if !is_valid {
                    ancestor.null_count += count;
                }
            }
            count
        }
        ByteRun::BitPlanes2 { bit0, bit1, count } => {
            // `validate_ancestors` enforces `1 <= threshold <= max_level <= 3` for 2-bit
            // levels, and bits at and above `count` in `bit0` and `bit1` are zero.
            let mask_for = |threshold: u8| match threshold {
                1 => compact_plane([bit0[0] | bit1[0], bit0[1] | bit1[1]]),
                2 => compact_plane(bit1),
                3 => compact_plane([bit0[0] & bit1[0], bit0[1] & bit1[1]]),
                _ => 0,
            };
            for (ancestor, cursor) in inline.iter_mut().zip(cursors.iter_mut()) {
                let mask = mask_for(ancestor.threshold);
                cursor.push_word(ancestor.bitmap, mask, count);
                ancestor.null_count += count - mask.count_ones();
            }
            for ancestor in overflow {
                let mask = mask_for(ancestor.threshold);
                write_word_bits(ancestor.bitmap, bit_offset, mask, count);
                ancestor.null_count += count - mask.count_ones();
            }
            count
        }
        ByteRun::Symbols(levels) => {
            debug_assert!((1..=64).contains(&levels.len()));
            // At most 64 levels.
            let count = u32::try_from(levels.len()).unwrap_or(64);
            let full = <&[u8; 64]>::try_from(levels).ok();
            let mask_for = |threshold: u8| match full {
                Some(full) => bytes_ge_mask_64(full, threshold),
                None => bytes_ge_mask_tail(levels, threshold),
            };
            for (ancestor, cursor) in inline.iter_mut().zip(cursors.iter_mut()) {
                let mask = mask_for(ancestor.threshold);
                cursor.push_word(ancestor.bitmap, mask, count);
                ancestor.null_count += count - mask.count_ones();
            }
            for ancestor in overflow {
                let mask = mask_for(ancestor.threshold);
                write_word_bits(ancestor.bitmap, bit_offset, mask, count);
                ancestor.null_count += count - mask.count_ones();
            }
            count
        }
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::encoding::rle::tests::{
        GeneralTestRun, pack_msb_u8, push_byte_run, serialize_general_runs,
    };
    use crate::primitives::pack_lsb_u32;

    fn bit_at(bytes: &[u8], index: usize) -> bool {
        (bytes[index >> 3] >> (index & 7)) & 1 != 0
    }

    fn count_eq(levels: &[u8], target: u8) -> u32 {
        levels.iter().map(|&level| u32::from(level == target)).sum()
    }

    fn rle(
        levels: &[u8],
        definition_level_max: u8,
        value_count: u32,
    ) -> Result<PageLevels, DecodeError> {
        PageLevels::classify(
            levels,
            LevelsEncoding::Rle,
            definition_level_max,
            value_count,
        )
    }

    /// Decodes `row_count` rows of `page` into a fresh leaf bitmap, returning it and the
    /// valid count.
    fn decode_leaf(
        page: &mut PageLevels,
        levels: &[u8],
        row_count: u32,
    ) -> Result<(Vec<u8>, u32), DecodeError> {
        let mut validity = vec![0_u8; (row_count as usize).div_ceil(8)];
        let valid = match page.decode(levels, Some(&mut validity), &mut [], 0, row_count)? {
            RowValidity::AllValid => row_count,
            RowValidity::AllNull => 0,
            RowValidity::Mixed(mask) => mask.ones_count,
        };
        Ok((validity, valid))
    }

    #[test]
    fn flat_levels_classify_by_their_first_run() {
        let all_valid = [200_u8, 1, 1];
        assert_eq!(rle(&all_valid, 1, 100), Ok(PageLevels::AllValid));
        // An oversized first run still covers the whole page.
        assert_eq!(rle(&all_valid, 1, 50), Ok(PageLevels::AllValid));
        assert_eq!(
            rle(&[200, 1, 0], 1, 100),
            Ok(PageLevels::AllNull { level: 0 })
        );
        // A run shorter than the page, then another, is mixed.
        assert!(matches!(
            rle(&[20, 1, 10, 0], 1, 15),
            Ok(PageLevels::Flat(_))
        ));
        assert_eq!(
            rle(&[0x80], 1, 1),
            Err(DecodeError::Rle(RleError::UnexpectedEof))
        );
        assert_eq!(rle(&[], 0, 1), Err(DecodeError::LevelsInvalid));
    }

    #[test]
    fn headerless_flat_levels_classify_by_counting_them() {
        let headerless =
            |levels: &[u8]| PageLevels::classify(levels, LevelsEncoding::BitPackedReversed, 1, 13);
        // The last three bits of the second byte are padding that must not count.
        assert_eq!(headerless(&[0xFF, 0x1F]), Ok(PageLevels::AllValid));
        assert_eq!(headerless(&[0xFF, 0xFF]), Ok(PageLevels::AllValid));
        assert_eq!(headerless(&[0, 0xE0]), Ok(PageLevels::AllNull { level: 0 }));
        assert_eq!(
            headerless(&[0xFF]),
            Err(DecodeError::Rle(RleError::UnexpectedEof))
        );
        assert!(matches!(
            headerless(&[0b1010_0101, 0b0001_0110]),
            Ok(PageLevels::Flat(_))
        ));
        assert_eq!(
            PageLevels::classify(&[0xFF, 0xFF], LevelsEncoding::BitPackedReversed, 2, 13),
            Err(DecodeError::LevelsInvalid)
        );
    }

    #[test]
    fn nested_levels_classify_by_their_first_run() {
        let repeated = |level, count| {
            serialize_general_runs(
                &[GeneralTestRun::Repeated {
                    value: level,
                    count,
                }],
                2,
            )
            .0
        };
        assert_eq!(rle(&repeated(3, 50), 3, 50), Ok(PageLevels::AllValid));
        assert_eq!(
            rle(&repeated(2, 50), 3, 50),
            Ok(PageLevels::AllNull { level: 2 })
        );
        // A level above the maximum is an error even in a run shorter than the page.
        let out_of_range = Err(DecodeError::Rle(RleError::ValueOutOfRange {
            value: 3,
            max: 2,
        }));
        assert_eq!(rle(&repeated(3, 10), 2, 10), out_of_range);
        assert_eq!(rle(&repeated(3, 5), 2, 10), out_of_range);
        assert!(matches!(
            rle(&repeated(1, 5), 3, 10),
            Ok(PageLevels::Nested { max_level: 3, .. })
        ));
        assert_eq!(
            PageLevels::classify(&[0], LevelsEncoding::BitPackedMsb, 1, 1),
            Err(DecodeError::LevelsInvalid)
        );
    }

    #[test]
    fn nested_levels_out_of_range_are_errors_in_every_form() {
        let out_of_range = Err(DecodeError::Rle(RleError::ValueOutOfRange {
            value: 3,
            max: 2,
        }));
        // A 3 in 2-bit bit-planes when `max_level == 2`, at every lane of a 15-group run.
        for bad_lane in [0_usize, 3, 7, 31, 32, 63, 64, 95, 96, 119] {
            let mut values = vec![1_u32; 120];
            values[bad_lane] = 3;
            let (encoded, _) = serialize_general_runs(&[GeneralTestRun::BitPacked { values }], 2);
            let mut page = rle(&encoded, 2, 120).unwrap();
            assert_eq!(
                decode_leaf(&mut page.clone(), &encoded, 120).map(|_| ()),
                out_of_range,
                "lane {bad_lane}"
            );
            assert_eq!(
                page.skip(&encoded, 120),
                out_of_range.map(|()| 0),
                "lane {bad_lane}"
            );
        }
        // A level of a wider bit width above the maximum.
        let (wide, _) = serialize_general_runs(
            &[GeneralTestRun::BitPacked {
                values: vec![0, 1, 2, 5, 0, 1, 2, 0],
            }],
            3,
        );
        assert_eq!(
            decode_leaf(&mut rle(&wide, 4, 8).unwrap(), &wide, 8).map(|_| ()),
            Err(DecodeError::Rle(RleError::ValueOutOfRange {
                value: 5,
                max: 4
            }))
        );
        // Deprecated MSB-first `BIT_PACKED`.
        let msb = pack_msb_u8(&[0, 1, 2, 3, 2], 2);
        let mut msb_page = PageLevels::classify(&msb, LevelsEncoding::BitPackedMsb, 2, 5).unwrap();
        assert_eq!(
            decode_leaf(&mut msb_page, &msb, 5).map(|_| ()),
            out_of_range
        );
        // Levels before the bad one read fine.
        let (bad_fourth, _) = serialize_general_runs(
            &[GeneralTestRun::BitPacked {
                values: vec![0, 1, 2, 3, 0, 1, 2, 0],
            }],
            2,
        );
        let mut prefix_page = rle(&bad_fourth, 2, 3).unwrap();
        assert_eq!(
            decode_leaf(&mut prefix_page, &bad_fourth, 3).map(|(_, valid)| valid),
            Ok(1)
        );
    }

    #[test]
    fn truncated_final_groups_decode_and_reading_past_them_is_an_error() {
        for max_level in [2_u8, 3, 5, 7, 10, 15, 20, 40, 100, 200, 255] {
            let bit_width = bit_width_for_max(max_level);
            let values: Vec<u32> = (0_u32..20)
                .map(|i| (i * 7 + 1) % (u32::from(max_level) + 1))
                .collect();
            let packed = pack_lsb_u32(&values, bit_width);
            let backed_count = (packed.len() * 8 / usize::from(bit_width)).min(24);
            let mut encoded = vec![(3_u8 << 1) | 1];
            encoded.extend_from_slice(&packed);
            let levels: Vec<u8> = values.iter().map(|&v| u8::try_from(v).unwrap()).collect();

            let mut page = rle(&encoded, max_level, 20).unwrap();
            let mut validity = [0_u8; 4];
            let mut valid = 0;
            for (start, count) in [(0, 17), (17, 3)] {
                let RowValidity::Mixed(mask) = page
                    .decode(&encoded, Some(&mut validity), &mut [], start, count)
                    .unwrap()
                else {
                    panic!("mixed levels");
                };
                valid += mask.ones_count;
            }
            assert_eq!(valid, count_eq(&levels, max_level), "max_level {max_level}");
            for (i, &level) in levels.iter().enumerate() {
                assert_eq!(
                    bit_at(&validity, i),
                    level == max_level,
                    "max_level {max_level}"
                );
            }
            let past_end = u32::try_from(backed_count + 1).unwrap();
            assert_eq!(
                decode_leaf(
                    &mut rle(&encoded, max_level, 20).unwrap(),
                    &encoded,
                    past_end
                )
                .map(|_| ()),
                Err(DecodeError::Rle(RleError::UnexpectedEof)),
                "max_level {max_level}"
            );
        }
    }

    #[test]
    fn msb_levels_decode_for_every_bit_width_and_end_with_the_page() {
        for max_level in [2_u8, 3, 5, 7, 12, 15, 25, 63, 100, 128, 255] {
            let levels: Vec<u8> = (0_usize..137)
                .map(|i| u8::try_from((i * 11 + 3) % (usize::from(max_level) + 1)).unwrap())
                .collect();
            let packed = pack_msb_u8(&levels, bit_width_for_max(max_level));
            let count = u32::try_from(levels.len()).unwrap();
            let mut page =
                PageLevels::classify(&packed, LevelsEncoding::BitPackedMsb, max_level, count)
                    .unwrap();
            let (validity, valid) = decode_leaf(&mut page, &packed, count).unwrap();
            assert_eq!(valid, count_eq(&levels, max_level), "max_level {max_level}");
            for (i, &level) in levels.iter().enumerate() {
                assert_eq!(bit_at(&validity, i), level == max_level);
            }
            assert_eq!(
                page.skip(&packed, 1),
                Err(DecodeError::Rle(RleError::UnexpectedEof))
            );
        }
    }

    fn arb_level_run(max_level: u8) -> impl Strategy<Value = GeneralTestRun> {
        let max_u32 = u32::from(max_level);
        prop_oneof![
            (0_u32..=max_u32, 1_u32..160)
                .prop_map(|(value, count)| GeneralTestRun::Repeated { value, count }),
            prop::collection::vec(0_u32..=max_u32, 0..160).prop_map(|mut values| {
                values.truncate((values.len() / 8) * 8);
                GeneralTestRun::BitPacked { values }
            }),
        ]
    }

    proptest! {
        #[test]
        fn random_nested_levels_decode_skip_and_threshold(
            (max_level, runs) in (2_u8..=255).prop_flat_map(|max_level| {
                (Just(max_level), prop::collection::vec(arb_level_run(max_level), 1..12))
            }),
            trim in 0_usize..7,
            batch_sizes in prop::collection::vec(1_u32..140, 1..20),
            init_offset in 0_usize..8,
            ancestor_count in 1_usize..=10,
        ) {
            let (encoded, full_values) = serialize_general_runs(&runs, bit_width_for_max(max_level));
            if full_values.is_empty() {
                return Ok(());
            }
            let total = full_values.len().saturating_sub(trim).max(1);
            let levels: Vec<u8> =
                full_values[..total].iter().map(|&v| u8::try_from(v).unwrap()).collect();
            let total_u32 = u32::try_from(total).unwrap();
            // Thresholds spread over `1..=max_level`, more ancestors than inline cursors
            // at the top of the range.
            let thresholds: Vec<u8> = (0..ancestor_count)
                .map(|i| {
                    let step = usize::from(max_level) * (i + 1) / ancestor_count;
                    u8::try_from(step.max(1)).unwrap()
                })
                .collect();
            let bitmap_size = (init_offset + total).div_ceil(8);
            let mut leaf = vec![0x55_u8; bitmap_size];
            let mut ancestor_bitmaps = vec![vec![0xAA_u8; bitmap_size]; ancestor_count];

            let mut page = rle(&encoded, max_level, total_u32).unwrap();
            let mut skipper = page;
            let mut valid = 0_u32;
            let mut nulls = vec![0_u32; ancestor_count];
            let mut done = 0_usize;
            let mut step_index = 0_usize;
            while done < total {
                let take = (total - done).min(batch_sizes[step_index % batch_sizes.len()] as usize);
                step_index += 1;
                let take_u32 = u32::try_from(take).unwrap();
                let want = count_eq(&levels[done..done + take], max_level);
                prop_assert_eq!(skipper.skip(&encoded, take_u32).unwrap(), want);
                let mut ancestors: Vec<AncestorValidity<'_>> = ancestor_bitmaps
                    .iter_mut()
                    .zip(&thresholds)
                    .map(|(bitmap, &threshold)| AncestorValidity::new(threshold, bitmap))
                    .collect();
                valid += match page
                    .decode(&encoded, Some(&mut leaf), &mut ancestors, init_offset + done, take_u32)
                    .unwrap()
                {
                    RowValidity::AllValid => take_u32,
                    RowValidity::AllNull => 0,
                    RowValidity::Mixed(mask) => mask.ones_count,
                };
                for (null_count, ancestor) in nulls.iter_mut().zip(&ancestors) {
                    *null_count += ancestor.null_count;
                }
                done += take;
            }
            prop_assert_eq!(valid, count_eq(&levels, max_level));
            for (i, &level) in levels.iter().enumerate() {
                prop_assert_eq!(bit_at(&leaf, init_offset + i), level == max_level);
            }
            for ((bitmap, &threshold), &null_count) in
                ancestor_bitmaps.iter().zip(&thresholds).zip(&nulls)
            {
                let mut expected_nulls = 0;
                for (i, &level) in levels.iter().enumerate() {
                    prop_assert_eq!(bit_at(bitmap, init_offset + i), level >= threshold);
                    expected_nulls += u32::from(level < threshold);
                }
                prop_assert_eq!(null_count, expected_nulls);
            }
        }

        #[test]
        fn arbitrary_level_bytes_never_panic(
            input in prop::collection::vec(any::<u8>(), 0..128),
            count in 1_u32..256,
            max_level in 1_u8..=255,
        ) {
            for encoding in [LevelsEncoding::Rle, LevelsEncoding::BitPackedReversed, LevelsEncoding::BitPackedMsb] {
                if let Ok(page) = PageLevels::classify(&input, encoding, max_level, count) {
                    let _ = page.clone().skip(&input, count);
                    let mut validity = vec![0_u8; (count as usize).div_ceil(8)];
                    let mut bitmap = vec![0_u8; validity.len()];
                    let mut ancestors = [AncestorValidity::new(1, &mut bitmap)];
                    let _ = page.clone().decode(&input, Some(&mut validity), &mut ancestors, 0, count);
                }
            }
        }
    }

    #[test]
    fn byte_runs_expand_like_the_levels_they_hold() {
        // A sanity check of the shared helper this module's reference relies on.
        let mut out = Vec::new();
        push_byte_run(&mut out, ByteRun::Repeated { value: 2, count: 3 });
        push_byte_run(
            &mut out,
            ByteRun::BitPlanes2 {
                bit0: [0b0001, 0],
                bit1: [0b0100, 0],
                count: 2,
            },
        );
        assert_eq!(out, [2, 2, 2, 1, 2]);
    }

    #[test]
    fn all_null_levels_fill_each_ancestor_by_its_threshold() {
        // Rows 3..13 of bitmaps whose other bits are set, so a fill that strays ahead of
        // the rows shows. The rest of the last row's byte is cleared, as every bitmap
        // write leaves it (`BitCursor`).
        let mut validity = [0xFF_u8; 2];
        let mut bitmaps = [[0xFF_u8; 2]; 3];
        let [first, second, third] = &mut bitmaps;
        let mut ancestors = [
            AncestorValidity::new(1, first),
            AncestorValidity::new(2, second),
            AncestorValidity::new(3, third),
        ];
        let mut page = PageLevels::AllNull { level: 2 };
        assert_eq!(page.values(), PageValues::None);
        let row_validity = page.decode(&[], Some(&mut validity), &mut ancestors, 3, 10);
        assert!(matches!(row_validity, Ok(RowValidity::AllNull)));
        let nulls: Vec<u32> = ancestors.iter().map(AncestorValidity::null_count).collect();
        // An ancestor whose threshold the page's one level reaches is valid throughout.
        assert_eq!(nulls, [0, 0, 10]);
        assert_eq!(validity, [0b0000_0111, 0]);
        assert_eq!(bitmaps[..2], [[0xFF, 0b0001_1111]; 2]);
        assert_eq!(bitmaps[2], [0b0000_0111, 0]);
        assert_eq!(page.skip(&[], 4), Ok(0));
    }

    #[test]
    fn all_valid_levels_fill_the_leaf_and_every_ancestor() {
        let mut validity = [0_u8; 2];
        let mut bitmap = [0_u8; 2];
        let mut ancestors = [AncestorValidity::new(1, &mut bitmap)];
        let mut page = PageLevels::AllValid;
        assert_eq!(page.values(), PageValues::All);
        let row_validity = page.decode(&[], Some(&mut validity), &mut ancestors, 3, 10);
        assert!(matches!(row_validity, Ok(RowValidity::AllValid)));
        assert_eq!(ancestors[0].null_count(), 0);
        assert_eq!(validity, [0b1111_1000, 0b0001_1111]);
        assert_eq!(bitmap, validity);
        assert_eq!(page.skip(&[], 4), Ok(4));
        // A required column's page fills no validity of its own.
        assert!(matches!(
            page.decode(&[], None, &mut [], 0, 10),
            Ok(RowValidity::AllValid)
        ));
    }

    #[test]
    fn flat_levels_are_every_ancestor_s_validity_too() {
        // One bit-packed group: rows 0, 2, 4, and 5 valid.
        let levels = [0x03, 0b0011_0101];
        let mut page = rle(&levels, 1, 8).unwrap();
        assert_eq!(page.values(), PageValues::Some);
        let mut validity = [0_u8; 1];
        let mut bitmaps = [[0_u8; 1]; 2];
        let [first, second] = &mut bitmaps;
        let mut ancestors = [
            AncestorValidity::new(1, first),
            AncestorValidity::new(1, second),
        ];
        let row_validity = page
            .decode(&levels, Some(&mut validity), &mut ancestors, 0, 8)
            .unwrap();
        let RowValidity::Mixed(mask) = row_validity else {
            panic!("mixed levels");
        };
        assert_eq!(mask.ones_count, 4);
        assert_eq!(ancestors[0].null_count(), 4);
        assert_eq!(ancestors[1].null_count(), 4);
        assert_eq!(validity, [0b0011_0101]);
        assert_eq!(bitmaps, [[0b0011_0101]; 2]);
        // Mixed levels need a bitmap to decode into.
        let mut unread_page = rle(&levels, 1, 8).unwrap();
        assert!(matches!(
            unread_page.decode(&levels, None, &mut [], 0, 8),
            Err(DecodeError::ValidityMissing)
        ));
    }
}
