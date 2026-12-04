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
//! - Per-page encoding step cursors wiring Layer 2 wire decoders to Arrow buffers
//!   (`cursors.rs`).

pub(super) mod blocks;
pub(super) mod byte_array;
pub(super) mod convert;
pub(super) mod cursors;
pub(super) mod dictionary;

use byte_array::ByteArrayDecoded;

use crate::encoding::delta_binary_packed::DeltaDecoder;
use crate::encoding::{
    DeltaValuesError, ValueWidth, WIDTH_EIGHT, WIDTH_SIXTEEN, WIDTH_THIRTY_TWO, WIDTH_TWELVE,
};
use crate::errors::{DecodeError, DeltaError};
use crate::primitives::BitMaskSlice;

impl From<DeltaValuesError> for DecodeError {
    fn from(error: DeltaValuesError) -> Self {
        match error {
            DeltaValuesError::Delta(error) => Self::Delta(error),
            DeltaValuesError::ByteArray(error) => Self::DeltaByteArray(error),
        }
    }
}

/// Narrow unsigned integer width for dictionary codes (`u8`, `u16`, or `u32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CodeWidth {
    /// 1-byte unsigned code (`u8`), for dictionaries with at most 256 entries.
    One = 1,
    /// 2-byte little-endian unsigned code (`u16`), for dictionaries with up to 65,536 entries.
    Two = 2,
    /// 4-byte little-endian unsigned code (`u32`), for larger dictionaries.
    Four = 4,
}

impl CodeWidth {
    /// Narrowest code width that represents every index `0..dict_len`.
    pub(super) const fn for_dict_len(dict_len: u32) -> Self {
        if dict_len <= 256 {
            Self::One
        } else if dict_len <= 65_536 {
            Self::Two
        } else {
            Self::Four
        }
    }

    /// Width in bytes as a `u32`.
    pub(super) const fn bytes(self) -> u32 {
        self as u32
    }
}

/// How a chunk stores one value in a PLAIN page, which is also how its dictionary page
/// stores an entry.
///
/// This is the stored form. Page sizes are checked, and skipped values passed over, in
/// it. What a read writes is the output form, which [`ValueForm`] says.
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

/// How a read turns a stored value into an output form that differs from it.
///
/// Every output form a conversion makes is fixed-width. A PLAIN page's values are
/// converted as they are decoded, each written once to its row; a dictionary is converted
/// once as it is loaded, so its data pages gather converted entries as any fixed-width
/// dictionary's do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Conversion {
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
            Self::Int96ToNanoseconds => Some(WIDTH_TWELVE),
            Self::DecimalFromFixed { stored_width, .. } => Some(stored_width),
            Self::DecimalFromByteArray { .. } => None,
        }
    }

    /// The width of each value once converted.
    pub(super) const fn output_width(self) -> ValueWidth {
        match self {
            Self::Int96ToNanoseconds => WIDTH_EIGHT,
            Self::DecimalFromFixed { output, .. } | Self::DecimalFromByteArray { output } => {
                output.value_width()
            }
        }
    }
}

/// What a read writes for a chunk's values: the stored form as it is, or a conversion of
/// it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ValueForm {
    /// The output form is the stored form, byte for byte.
    AsStored(StoredForm),
    /// The output form is fixed-width values that the conversion makes from the stored
    /// ones.
    Converted(Conversion),
}

impl ValueForm {
    /// How the chunk's PLAIN and dictionary pages store a value.
    pub(super) const fn stored_form(self) -> StoredForm {
        match self {
            Self::AsStored(stored_form) => stored_form,
            Self::Converted(conversion) => match conversion.stored_width() {
                Some(width) => StoredForm::Fixed(width),
                None => StoredForm::ByteArray,
            },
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
    /// Byte arrays, as Arrow offsets and bytes.
    ByteArray { validate_utf8: bool },
}

impl ValuesDecode {
    /// The output form `value_form` says.
    pub(super) const fn new(value_form: ValueForm, validate_utf8: bool) -> Self {
        match value_form {
            ValueForm::AsStored(StoredForm::Fixed(value_width)) => Self::Fixed(value_width),
            ValueForm::AsStored(StoredForm::Bits) => Self::Bits,
            ValueForm::AsStored(StoredForm::ByteArray) => Self::ByteArray { validate_utf8 },
            // Every conversion's output is fixed-width, and never text, so UTF-8
            // validation does not apply to a `BYTE_ARRAY` decimal.
            ValueForm::Converted(conversion) => Self::Converted(conversion),
        }
    }
}

/// The dictionary indices a read writes in place of values, as narrow unsigned codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CodesDecode {
    /// Entries in the chunk's dictionary: every code must be below it.
    pub(super) dictionary_value_count: u32,
    pub(super) code_width: CodeWidth,
}

/// The caller's buffers for the rows of one decode step.
pub(super) struct Target<'a> {
    /// For fixed-width values and codes, exactly the step's rows. For bits, whose rows
    /// share bytes, the whole bitmap through the step's last row, its rows from bit
    /// `bit_offset`. For byte arrays, all the room left for string bytes.
    pub(super) values: &'a mut [u8],
    /// For byte arrays, four bytes per row of the step. Empty otherwise.
    pub(super) offsets: &'a mut [u8],
    /// The validity bitmap of a nullable column.
    pub(super) validity: Option<&'a mut [u8]>,
    /// The step's first row in the batch: the bit of `validity`, and for bits of
    /// `values`, that holds it.
    pub(super) bit_offset: usize,
    /// For byte arrays, the offset the first byte of `values` has.
    pub(super) base_offset: u32,
    pub(super) row_count: u32,
}

/// How far one decode step got.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Step {
    /// Rows written, fewer than asked for only when byte arrays filled the values buffer.
    pub(super) rows: u32,
    /// How many of `rows` are not null.
    pub(super) valid: u32,
    /// Bytes written at the front of the step's values, which the next step's values
    /// start after. A bitmap is handed whole to every step, so its steps write none
    /// here.
    pub(super) bytes_written: usize,
    /// When the values buffer filled, the `Stopped::OutputFull` hint.
    pub(super) output_full_needed: Option<u32>,
}

impl Step {
    /// A step that wrote every one of its `row_count` rows, `valid_count` of them not
    /// null, in `bytes_written` bytes of its values.
    pub(super) const fn whole(row_count: u32, valid_count: u32, bytes_written: usize) -> Self {
        Self {
            rows: row_count,
            valid: valid_count,
            bytes_written,
            output_full_needed: None,
        }
    }
}

/// The dense (non-null) byte arrays one step decoded, with their ending offsets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DenseByteArrays {
    /// Values decoded, fewer than asked for only when the values buffer filled.
    count: u32,
    /// String bytes written.
    bytes_written: u32,
    /// When the values buffer filled, the `Stopped::OutputFull` hint.
    output_full_needed: Option<u32>,
}

impl DenseByteArrays {
    /// What a decoder `decoded`, with the hint for a values buffer it filled: the value
    /// bytes the page's unread values need, `value_size_left`, which is found only then,
    /// at least the next value's and at most an Arrow offset's reach.
    fn new(
        decoded: ByteArrayDecoded,
        value_size_left: impl FnOnce() -> Result<u64, DecodeError>,
    ) -> Result<Self, DecodeError> {
        let output_full_needed = match decoded.next_value_size {
            Some(next_value_size) => {
                let needed = value_size_left()?
                    .max(u64::from(next_value_size))
                    .min(u64::from(i32::MAX.cast_unsigned()));
                // At most `i32::MAX`.
                Some(u32::try_from(needed).unwrap_or(u32::MAX))
            }
            None => None,
        };
        Ok(Self {
            count: decoded.rows,
            bytes_written: decoded.dst_written,
            output_full_needed,
        })
    }
}

/// The validity of the rows of one decode step, after their levels were decoded into the
/// caller's bitmap.
#[derive(Debug, Clone, Copy)]
pub(super) enum RowValidity<'a> {
    /// The page has no nulls.
    AllValid,
    /// The page has nothing but nulls.
    AllNull,
    /// The page mixes both; the step's rows may still be all of one kind.
    Mixed(BitMaskSlice<'a>),
}

impl RowValidity<'_> {
    /// How many of a step's `row_count` rows are not null.
    pub(super) const fn valid_count(&self, row_count: u32) -> u32 {
        match self {
            Self::AllValid => row_count,
            Self::AllNull => 0,
            Self::Mixed(window) => window.ones_count,
        }
    }
}

/// The rows of the page a step decodes from.
#[derive(Debug, Clone, Copy)]
pub(super) struct PageRows {
    /// Rows in the page.
    pub(super) count: u32,
    /// Rows not yet read or skipped, the step's included.
    pub(super) left: u32,
}

/// What a page's definition levels tell of its values before any is decoded: the
/// page cursors hold a header's value count or a length prefix to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PageValues {
    /// Every row has a value.
    All,
    /// No row has a value.
    None,
    /// A flat column's mixed levels: some rows have a value, at most every row.
    Some,
    /// A nested column's mixed levels: levels below the maximum may be all there is, so
    /// the page may hold no value.
    SomeOrNone,
}

/// Checks, at a page's last row, that its rows read exactly `values`, the values section
/// of a page of `page_value_count` rows, when they read `size_read` bytes of it.
pub(super) fn check_values_read(
    size_read: u64,
    values: &[u8],
    page_value_count: u32,
) -> Result<(), DecodeError> {
    if size_read != values.len() as u64 {
        return Err(values_size_error(page_value_count, size_read, values));
    }
    Ok(())
}

/// The decode error for a values section that is not `expected` bytes long.
pub(super) fn values_size_error(
    page_value_count: u32,
    expected: u64,
    values: &[u8],
) -> DecodeError {
    DecodeError::ValuesSize {
        values: page_value_count,
        expected,
        // A page's bytes fit a `u32`: its header counts them in one.
        found: u32::try_from(values.len()).unwrap_or(u32::MAX),
    }
}

/// The decode error for PLAIN byte arrays that end inside a value.
pub(super) const fn truncated_byte_arrays(page_value_count: u32, values_size: u32) -> DecodeError {
    DecodeError::ValuesSize {
        values: page_value_count,
        expected: values_size as u64 + 1,
        found: values_size,
    }
}

/// Checks a stream header's `value_count` (used by `DELTA_BINARY_PACKED`,
/// `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`, and `ALP`) against what `page_values`
/// tells before decoding: every row, none, or at most the page's rows.
pub(super) fn check_header_value_count(
    value_count: u32,
    page_values: PageValues,
    page_value_count: u32,
    make_err: impl FnOnce(u32, u32) -> DecodeError,
) -> Result<(), DecodeError> {
    let read = match page_values {
        PageValues::All => Some(page_value_count),
        PageValues::None => Some(0),
        PageValues::Some | PageValues::SomeOrNone => {
            (value_count > page_value_count).then_some(page_value_count)
        }
    };
    if let Some(read) = read
        && read != value_count
    {
        return Err(make_err(value_count, read));
    }
    Ok(())
}

/// Checks the value count of `stream`'s header, the stream of a page's values or of its
/// values' lengths, against what `page_values` tells of a page of `page_value_count`
/// rows before they are read.
pub(super) fn check_delta_header_value_count(
    stream: &DeltaDecoder,
    page_values: PageValues,
    page_value_count: u32,
) -> Result<(), DecodeError> {
    check_header_value_count(
        stream.value_count(),
        page_values,
        page_value_count,
        |value_count, read| DecodeError::Delta(DeltaError::ValueCount { value_count, read }),
    )
}
