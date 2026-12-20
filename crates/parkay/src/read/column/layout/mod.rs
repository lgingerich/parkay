//! Layer 3 Arrow physical-layout materialization.
//!
//! All Arrow-specific layout concerns live here rather than in Layer 1 (`primitives/`) or
//! Layer 2 (`encoding/`):
//! - Output forms, stored forms, narrow dictionary code widths, and step targets (`mod.rs`).
//! - Single canonical nullable dense-block staging drivers (`blocks.rs`).
//! - Arrow 32-bit offsets, nullable offset spreading, and `simdutf8` validation
//!   (`byte_array.rs`).
//! - `INT96` and big-endian decimal conversions to Arrow `Timestamp(Nanosecond)`,
//!   `Decimal128`, and `Decimal256` (`convert.rs`).
//! - Power-of-two Arrow-ready dictionary storage, short-string slots, gather, and narrow
//!   codes (`dictionary.rs`).
//!
//! The per-encoding page cursors that drive these, a step at a time, are in
//! `column/page/values/`.

pub(super) mod blocks;
pub(super) mod byte_array;
pub(super) mod compact;
pub(super) mod convert;
pub(super) mod dictionary;

use std::ops::Range;

use byte_array::ByteArrayDecoded;

use crate::encoding::delta_binary_packed::DeltaDecoder;
use crate::encoding::plain::{plain_bits_start, plain_fixed_range};
use crate::encoding::{
    ValueWidth, WIDTH_EIGHT, WIDTH_FOUR, WIDTH_ONE, WIDTH_SIXTEEN, WIDTH_THIRTY_TWO, WIDTH_TWELVE,
    WIDTH_TWO,
};
use crate::errors::DeltaError;
use crate::errors::PageReadError;
use crate::primitives::BitMaskSlice;

/// Narrow unsigned integer width for dictionary codes (`u8`, `u16`, or `u32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DictionaryCodeWidth {
    /// 1-byte unsigned code (`u8`), for dictionaries with at most 256 entries.
    U8 = 1,
    /// 2-byte little-endian unsigned code (`u16`), for dictionaries with up to 65,536 entries.
    U16 = 2,
    /// 4-byte little-endian unsigned code (`u32`), for larger dictionaries.
    U32 = 4,
}

impl DictionaryCodeWidth {
    /// Narrowest code width that represents every index `0..dict_len`.
    pub(super) const fn for_dict_len(dict_len: u32) -> Self {
        if dict_len <= 256 {
            Self::U8
        } else if dict_len <= 65_536 {
            Self::U16
        } else {
            Self::U32
        }
    }

    /// Narrowest code width at least as wide as `min_width` that represents every index
    /// `0..dict_len` (never truncating when `dict_len` requires a wider code).
    pub(super) const fn for_dict_len_with_min(dict_len: u32, min_width: Self) -> Self {
        let natural = Self::for_dict_len(dict_len);
        if (natural as u32) >= (min_width as u32) {
            natural
        } else {
            min_width
        }
    }

    /// Width in bytes (`1`, `2`, or `4`).
    #[must_use]
    pub const fn bytes(self) -> u32 {
        self as u32
    }
}

/// How a chunk stores one value in a PLAIN page, which is also how its dictionary page
/// stores an entry.
///
/// This is the stored form. Page sizes are checked, and skipped values passed over, in
/// it. What a read writes is the output form, which [`ValuesDecode`] says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StoredForm {
    /// Fixed-width values back to back (`INT32`, `FLOAT`, `INT64`, `DOUBLE`, `INT96`, and
    /// `FIXED_LEN_BYTE_ARRAY`).
    Fixed(ValueWidth),
    /// One bit a value, least significant bit first (`BOOLEAN`): the bit order of an
    /// Arrow bitmap.
    Bits,
    /// Variable-width byte arrays (`BYTE_ARRAY`, 4-byte length prefix per PLAIN value).
    ByteArray,
}

impl StoredForm {
    /// Whether a chunk of these values may have a dictionary. The format gives `BOOLEAN`
    /// none: a dictionary of two values would never be smaller than the bits.
    pub(super) const fn allows_dictionary(self) -> bool {
        match self {
            Self::Fixed(_) | Self::ByteArray => true,
            Self::Bits => false,
        }
    }

    /// The bytes of a PLAIN page's values that a cursor at `cursor` has read: the cursor
    /// counts values for a fixed width, bits for bits (packed into whole bytes), and
    /// bytes for byte arrays.
    pub(super) const fn plain_size_read(self, cursor: u32) -> u64 {
        match self {
            Self::Fixed(width) => cursor as u64 * width.bytes() as u64,
            Self::Bits => (cursor as u64).div_ceil(8),
            Self::ByteArray => cursor as u64,
        }
    }
}

/// The width of a decimal once converted: Arrow's `Decimal128` for a precision of up to
/// 38 digits, and `Decimal256` for up to 76.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DecimalWidth {
    /// A 16-byte little-endian two's-complement integer.
    Sixteen,
    /// A 32-byte little-endian two's-complement integer.
    ThirtyTwo,
}

impl DecimalWidth {
    /// The width Arrow gives a decimal of `precision` digits, or `None` when no Arrow
    /// decimal has that many (or the precision is not positive).
    pub(super) const fn for_precision(precision: i32) -> Option<Self> {
        match precision {
            1..=38 => Some(Self::Sixteen),
            39..=76 => Some(Self::ThirtyTwo),
            _ => None,
        }
    }

    /// The width as a value width.
    pub(super) const fn value_width(self) -> ValueWidth {
        match self {
            Self::Sixteen => WIDTH_SIXTEEN,
            Self::ThirtyTwo => WIDTH_THIRTY_TWO,
        }
    }
}

/// Narrowed Arrow byte width for `INT32` columns with 8-bit or 16-bit integer logical types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::read::column) enum NarrowIntWidth {
    /// 1-byte `INT_8` or `UINT_8`.
    One,
    /// 2-byte `INT_16` or `UINT_16`.
    Two,
}

impl NarrowIntWidth {
    /// Output width in bytes.
    pub(in crate::read::column) const fn value_width(self) -> ValueWidth {
        match self {
            Self::One => WIDTH_ONE,
            Self::Two => WIDTH_TWO,
        }
    }
}

/// How a read turns a stored value into an output form that differs from it.
///
/// Every output form a conversion makes is fixed-width. A PLAIN page's values are
/// converted as they are decoded, each written once to its slot; a dictionary is converted
/// once as it is loaded, so its data pages gather converted entries as any fixed-width
/// dictionary's do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Conversion {
    /// A 4-byte little-endian `INT32` narrowed to its low 1 byte (`INT_8` / `UINT_8`) or
    /// low 2 bytes (`INT_16` / `UINT_16`).
    Int32ToNarrow(NarrowIntWidth),
    /// An `INT96` timestamp (12 bytes: little-endian nanoseconds within the day, then the
    /// little-endian Julian day) to 8-byte little-endian signed nanoseconds since the
    /// Unix epoch, wrapping outside the years 1677 to 2262 as arrow-rs does.
    // Note: nanoseconds are the one unit built, arrow-rs's default for `INT96`. A caller
    // that needs dates outside the nanosecond range would choose a coarser unit here.
    Int96ToNanoseconds,
    /// A decimal in a `FIXED_LEN_BYTE_ARRAY` of `stored_width` bytes, big-endian two's
    /// complement, to a little-endian integer of `output` bytes.
    DecimalFromFixed {
        stored_width: ValueWidth,
        output: DecimalWidth,
    },
    /// A decimal in a `BYTE_ARRAY` (big-endian two's complement of any length up to
    /// `output`, an empty value being `0`) to a little-endian integer of `output` bytes.
    DecimalFromByteArray { output: DecimalWidth },
}

impl Conversion {
    /// The width of each value as stored, or `None` for byte arrays.
    pub(super) const fn stored_width(self) -> Option<ValueWidth> {
        match self {
            Self::Int32ToNarrow(_) => Some(WIDTH_FOUR),
            Self::Int96ToNanoseconds => Some(WIDTH_TWELVE),
            Self::DecimalFromFixed { stored_width, .. } => Some(stored_width),
            Self::DecimalFromByteArray { .. } => None,
        }
    }

    /// The width of each value once converted.
    pub(super) const fn output_width(self) -> ValueWidth {
        match self {
            Self::Int32ToNarrow(width) => width.value_width(),
            Self::Int96ToNanoseconds => WIDTH_EIGHT,
            Self::DecimalFromFixed { output, .. } | Self::DecimalFromByteArray { output } => {
                output.value_width()
            }
        }
    }
}

/// What a materialized read writes for a chunk's values, chosen once when the chunk
/// begins: its PLAIN pages, the dictionary page among them, are decoded by it, and the
/// header of every other page is resolved against it, so a decode step is never handed an
/// encoding the chunk's values do not allow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ValuesDecode {
    /// Fixed-width values written as they are stored.
    Fixed(ValueWidth),
    /// Fixed-width values that stored values are converted to. A dictionary is a PLAIN
    /// page read once, so it holds its entries converted, and a dictionary-encoded page
    /// gathers them as it would stored ones.
    Converted(Conversion),
    /// One-bit values (`BOOLEAN`), as an Arrow bitmap.
    Bits,
    /// Byte arrays, as Arrow offsets and bytes or German-style 16-byte views.
    ByteArray {
        validate_utf8: bool,
        layout: super::options::BinaryLayout,
    },
}

/// The dictionary indices a read writes in place of values, as narrow unsigned codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CodesDecode {
    /// Entries in the chunk's dictionary: every code must be below it.
    pub(super) dictionary_value_count: u32,
    pub(super) code_width: DictionaryCodeWidth,
}

/// The caller's value buffers for the slots of one decode step.
///
/// Used by `page/values/` and `layout/` only; validity and ancestor bitmaps live in
/// [`LevelsTarget`](super::levels::LevelsTarget).
pub(super) struct ValuesTarget<'a> {
    /// For fixed-width values and codes, exactly the step's slots. For bits, whose slots
    /// share bytes, the whole bitmap through the step's last slot, its slots from bit
    /// `bit_offset`. For byte arrays, all the room left for string bytes.
    pub(super) values: &'a mut [u8],
    /// For byte arrays, four bytes (32-bit offsets), eight bytes (64-bit offsets), or
    /// sixteen bytes (German-style views) per slot of the step. Empty otherwise.
    pub(super) offsets: &'a mut [u8],
    /// The bit of the step's first slot in every bitmap the step writes: bitmap
    /// `values`, and the validity and ancestor bitmaps its levels write.
    pub(super) bit_offset: usize,
    /// For byte arrays, the offset the first byte of `values` has.
    pub(super) base_offset: u64,
    /// Output layout for byte arrays (`Offsets32`, `Offsets64`, or `View`).
    pub(super) binary_layout: super::options::BinaryLayout,
    /// For [`BinaryLayout::View`](super::BinaryLayout::View), the buffer index written into
    /// out-of-line 16-byte views.
    pub(super) view_buffer_index: u32,
    /// When `Some(buf_idx)`, PLAIN `BYTE_ARRAY` decoding with [`BinaryLayout::View`] writes
    /// out-of-line views referencing `(buf_idx, page_offset)` directly without copying
    /// string bytes into `values`.
    pub(in crate::read::column) borrowed_view_buffer_index: Option<u32>,
    pub(super) slot_count: u32,
}

/// Details reported when a variable-width decode step fills the caller's values buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::read::column) struct OutputFull {
    /// Hint for `Stopped::OutputFull` (remaining page bytes, clamped to `i32::MAX`).
    pub(in crate::read::column) needed: u32,
    /// Exact byte length of the single next value that did not fit.
    pub(in crate::read::column) next_value_size: u32,
}

/// How far one decode step got.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Step {
    /// Output slots written, fewer than asked for only when byte arrays filled the values
    /// buffer.
    pub(super) slots: u32,
    /// How many of `slots` are non-null values stored in the page.
    pub(super) values: u32,
    /// Bytes written at the front of the step's values, which the next step's values
    /// start after. A bitmap is handed whole to every step, so its steps write none
    /// here.
    pub(super) bytes_written: usize,
    /// Present when the values buffer filled before every requested slot could be decoded.
    pub(super) output_full: Option<OutputFull>,
}

impl Step {
    /// A step that wrote every one of its `slot_count` slots, `value_count` of them
    /// non-null values, in `bytes_written` bytes of its values.
    pub(super) const fn whole(slot_count: u32, value_count: u32, bytes_written: usize) -> Self {
        Self {
            slots: slot_count,
            values: value_count,
            bytes_written,
            output_full: None,
        }
    }
}

/// The dense (non-null) byte arrays one step decoded, with their ending offsets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DenseByteArrays {
    /// Values decoded, fewer than asked for only when the values buffer filled.
    count: u32,
    /// String bytes written.
    bytes_written: u32,
    /// Present when the values buffer filled before every requested value could be decoded.
    output_full: Option<OutputFull>,
}

impl DenseByteArrays {
    /// Builds a [`DenseByteArrays`] directly from decoded counts and optional overflow
    /// details, computing the `OutputFull::needed` hint only when `next_value_size` is
    /// `Some`.
    pub(super) fn from_counts(
        count: u32,
        bytes_written: u32,
        next_value_size: Option<u32>,
        value_size_left: impl FnOnce() -> Result<u64, PageReadError>,
    ) -> Result<Self, PageReadError> {
        let output_full = match next_value_size {
            Some(next_value_size) => {
                let needed = value_size_left()?
                    .max(u64::from(next_value_size))
                    .min(u64::from(i32::MAX.cast_unsigned()));
                // At most `i32::MAX`.
                let needed = u32::try_from(needed).unwrap_or(u32::MAX);
                Some(OutputFull {
                    needed,
                    next_value_size,
                })
            }
            None => None,
        };
        Ok(Self {
            count,
            bytes_written,
            output_full,
        })
    }

    /// What a decoder `decoded`, with the hint for a values buffer it filled: the value
    /// bytes the page's unread values need, `value_size_left`, which is found only then,
    /// at least the next value's and at most an Arrow offset's reach.
    pub(super) fn new(
        decoded: ByteArrayDecoded,
        value_size_left: impl FnOnce() -> Result<u64, PageReadError>,
    ) -> Result<Self, PageReadError> {
        Self::from_counts(
            decoded.value_count,
            decoded.dst_written,
            decoded.next_value_size,
            value_size_left,
        )
    }
}

/// The validity of the slots of one decode step, after their levels were decoded into the
/// caller's bitmap.
#[derive(Debug, Clone, Copy)]
pub(super) enum SlotValidity<'a> {
    /// Every slot of the step is valid.
    AllValid,
    /// Every slot of the step is null.
    AllNull,
    /// The step mixes valid and null slots.
    Mixed(BitMaskSlice<'a>),
}

impl<'a> SlotValidity<'a> {
    /// Classifies `slot_count` slots from their non-null `value_count` and leaf validity
    /// `bitmap` starting at `bit_offset`.
    #[inline]
    pub(super) const fn from_counts(
        slot_count: u32,
        value_count: u32,
        bitmap: &'a [u8],
        bit_offset: usize,
    ) -> Self {
        if value_count == slot_count {
            Self::AllValid
        } else if value_count == 0 {
            Self::AllNull
        } else {
            Self::Mixed(BitMaskSlice {
                bytes: bitmap,
                bit_offset,
                ones_count: value_count,
            })
        }
    }
}

impl SlotValidity<'_> {
    /// How many of a step's `slot_count` slots are non-null values.
    pub(super) const fn value_count(&self, slot_count: u32) -> u32 {
        match self {
            Self::AllValid => slot_count,
            Self::AllNull => 0,
            Self::Mixed(window) => window.ones_count,
        }
    }
}

/// The entries of the page a step decodes from.
#[derive(Debug, Clone, Copy)]
pub(super) struct PageEntries {
    /// Entries in the page.
    pub(super) count: u32,
    /// Entries not yet read or skipped, the step's included.
    pub(super) left: u32,
    /// Whether every remaining entry in the page is known to be valid (non-null).
    pub(super) all_valid_page: bool,
}

/// What a page's definition levels tell of its values before any is decoded: the
/// page cursors hold a header's value count or a length prefix to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PageValues {
    /// Every entry has a value.
    All,
    /// No entry has a value.
    None,
    /// A flat column's mixed levels: some entries have a value, at most every entry.
    Some,
    /// A nested column's mixed levels: levels below the maximum may be all there is, so
    /// the page may hold no value.
    SomeOrNone,
}

/// Checks, at a page's last entry, that its entries read exactly `values`, the values
/// section of a page of `page_entry_count` entries, when they read `size_read` bytes of
/// it.
pub(super) fn check_values_read(
    size_read: u64,
    values: &[u8],
    page_entry_count: u32,
) -> Result<(), PageReadError> {
    if size_read != values.len() as u64 {
        return Err(values_size_error(page_entry_count, size_read, values));
    }
    Ok(())
}

/// The decode error for a values section that is not `expected` bytes long.
pub(super) fn values_size_error(
    page_entry_count: u32,
    expected: u64,
    values: &[u8],
) -> PageReadError {
    PageReadError::ValuesSize {
        values: page_entry_count,
        expected,
        // A page's bytes fit a `u32`: its header counts them in one.
        found: u32::try_from(values.len()).unwrap_or(u32::MAX),
    }
}

/// Advances `cursor` past `value_count` one-bit values and returns the bit of `values`,
/// the page's dense bits, that the first of them is at.
#[inline]
pub(super) fn advance_plain_bits(
    cursor: &mut u32,
    values: &[u8],
    value_count: u32,
    page_entry_count: u32,
) -> Result<usize, PageReadError> {
    plain_bits_start(cursor, values, value_count)
        .map_err(|size| values_size_error(page_entry_count, size, values))
}

/// Advances `cursor` past `value_count` fixed-width values and returns the bytes they
/// take in `values`, the page's dense values.
#[inline]
pub(super) fn advance_plain_fixed_values(
    cursor: &mut u32,
    values: &[u8],
    value_count: u32,
    value_width: ValueWidth,
    page_entry_count: u32,
) -> Result<Range<usize>, PageReadError> {
    plain_fixed_range(cursor, values, value_count, value_width)
        .map_err(|end| values_size_error(page_entry_count, end, values))
}

/// The decode error for PLAIN byte arrays that end inside a value.
pub(super) const fn truncated_byte_arrays(
    page_entry_count: u32,
    values_size: u32,
) -> PageReadError {
    PageReadError::ValuesSize {
        values: page_entry_count,
        expected: values_size as u64 + 1,
        found: values_size,
    }
}

/// Checks a stream header's `value_count` (used by `DELTA_BINARY_PACKED`,
/// `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`, and `ALP`) against what `page_values`
/// tells before decoding: every entry, none, or at most the page's entries.
pub(super) fn check_header_value_count(
    value_count: u32,
    page_values: PageValues,
    page_entry_count: u32,
    make_err: impl FnOnce(u32, u64) -> PageReadError,
) -> Result<(), PageReadError> {
    let read = match page_values {
        PageValues::All => Some(page_entry_count),
        PageValues::None => Some(0),
        PageValues::Some | PageValues::SomeOrNone => {
            (value_count > page_entry_count).then_some(page_entry_count)
        }
    };
    if let Some(read) = read
        && read != value_count
    {
        return Err(make_err(value_count, u64::from(read)));
    }
    Ok(())
}

/// Checks the value count of `stream`'s header, the stream of a page's values or of its
/// values' lengths, against what `page_values` tells of a page of `page_entry_count`
/// entries before they are read.
pub(super) fn check_delta_header_value_count(
    stream: &DeltaDecoder,
    page_values: PageValues,
    page_entry_count: u32,
) -> Result<(), PageReadError> {
    check_header_value_count(
        stream.value_count(),
        page_values,
        page_entry_count,
        |value_count, read| PageReadError::Delta(DeltaError::ValueCount { value_count, read }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dictionary_codes_take_the_narrowest_width_that_holds_every_index() {
        for (dict_len, code_width) in [
            (0, DictionaryCodeWidth::U8),
            (256, DictionaryCodeWidth::U8),
            (257, DictionaryCodeWidth::U16),
            (65_536, DictionaryCodeWidth::U16),
            (65_537, DictionaryCodeWidth::U32),
            (u32::MAX, DictionaryCodeWidth::U32),
        ] {
            assert_eq!(
                DictionaryCodeWidth::for_dict_len(dict_len),
                code_width,
                "{dict_len}"
            );
        }
        assert_eq!(DictionaryCodeWidth::U16.bytes(), 2);

        // `for_dict_len_with_min` respects minimum width without ever truncating.
        for (dict_len, min_width, expected) in [
            (0, DictionaryCodeWidth::U8, DictionaryCodeWidth::U8),
            (0, DictionaryCodeWidth::U16, DictionaryCodeWidth::U16),
            (0, DictionaryCodeWidth::U32, DictionaryCodeWidth::U32),
            (256, DictionaryCodeWidth::U8, DictionaryCodeWidth::U8),
            (256, DictionaryCodeWidth::U16, DictionaryCodeWidth::U16),
            (256, DictionaryCodeWidth::U32, DictionaryCodeWidth::U32),
            (257, DictionaryCodeWidth::U8, DictionaryCodeWidth::U16),
            (257, DictionaryCodeWidth::U16, DictionaryCodeWidth::U16),
            (257, DictionaryCodeWidth::U32, DictionaryCodeWidth::U32),
            (65_536, DictionaryCodeWidth::U8, DictionaryCodeWidth::U16),
            (65_536, DictionaryCodeWidth::U16, DictionaryCodeWidth::U16),
            (65_536, DictionaryCodeWidth::U32, DictionaryCodeWidth::U32),
            (65_537, DictionaryCodeWidth::U8, DictionaryCodeWidth::U32),
            (65_537, DictionaryCodeWidth::U16, DictionaryCodeWidth::U32),
            (65_537, DictionaryCodeWidth::U32, DictionaryCodeWidth::U32),
            (u32::MAX, DictionaryCodeWidth::U8, DictionaryCodeWidth::U32),
        ] {
            assert_eq!(
                DictionaryCodeWidth::for_dict_len_with_min(dict_len, min_width),
                expected,
                "dict_len={dict_len} min={min_width:?}"
            );
        }
    }

    #[test]
    fn a_stream_header_s_value_count_is_held_to_the_page_s_levels() {
        let check = |value_count, page_values| {
            check_header_value_count(value_count, page_values, 8, |value_count, read| {
                PageReadError::ValuesSize {
                    values: value_count,
                    expected: read,
                    found: 0,
                }
            })
        };
        let error = |value_count, read| {
            Err(PageReadError::ValuesSize {
                values: value_count,
                expected: read,
                found: 0,
            })
        };
        assert_eq!(check(8, PageValues::All), Ok(()));
        assert_eq!(check(7, PageValues::All), error(7, 8));
        assert_eq!(check(0, PageValues::None), Ok(()));
        assert_eq!(check(1, PageValues::None), error(1, 0));
        // Mixed levels give a count of values only once they are read: at most one an
        // entry.
        for page_values in [PageValues::Some, PageValues::SomeOrNone] {
            assert_eq!(check(0, page_values), Ok(()));
            assert_eq!(check(8, page_values), Ok(()));
            assert_eq!(check(9, page_values), error(9, 8));
        }
    }

    #[test]
    fn a_full_values_buffer_asks_for_what_the_page_has_left() {
        let decoded = |next_value_size| ByteArrayDecoded {
            value_count: 3,
            src_consumed: 20,
            dst_written: 10,
            next_value_size,
        };
        let dense = DenseByteArrays::new(decoded(None), || panic!("not full")).unwrap();
        assert_eq!(
            dense,
            DenseByteArrays {
                count: 3,
                bytes_written: 10,
                output_full: None,
            }
        );
        let needed = |next_value_size, value_size_left| {
            DenseByteArrays::new(decoded(Some(next_value_size)), || Ok(value_size_left))
                .map(|full| full.output_full)
        };
        assert_eq!(
            needed(5, 100),
            Ok(Some(OutputFull {
                needed: 100,
                next_value_size: 5,
            }))
        );
        // At least the value that did not fit, at most an Arrow offset's reach.
        assert_eq!(
            needed(500, 100),
            Ok(Some(OutputFull {
                needed: 500,
                next_value_size: 500,
            }))
        );
        let offset_max = i32::MAX.cast_unsigned();
        assert_eq!(
            needed(5, u64::MAX),
            Ok(Some(OutputFull {
                needed: offset_max,
                next_value_size: 5,
            }))
        );
        assert_eq!(
            needed(u32::MAX, 0),
            Ok(Some(OutputFull {
                needed: offset_max,
                next_value_size: u32::MAX,
            }))
        );
        assert_eq!(
            DenseByteArrays::new(decoded(Some(5)), || Err(PageReadError::InvalidUtf8)),
            Err(PageReadError::InvalidUtf8)
        );
    }
}
