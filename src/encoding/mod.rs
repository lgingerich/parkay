//! Layer 2 Parquet value and level encodings.
//!
//! Each encoding submodule is self-contained: it owns both its low-level decode/skip
//! kernels and its per-page cursor/step adapter. Nothing in this module knows about
//! Parquet page headers, Thrift, metadata, or `ColumnReader`; it depends only on Layer 0
//! (`crate::errors`) and Layer 1 (`crate::primitives`).

pub(crate) mod alp;
pub(crate) mod byte_stream_split;
pub(crate) mod convert;
pub(crate) mod delta_binary_packed;
pub(crate) mod delta_byte_array;
pub(crate) mod delta_length_byte_array;
pub(crate) mod dictionary;
pub(crate) mod plain;
pub(crate) mod rle;

use std::num::NonZeroU32;

use crate::encoding::plain::{
    ByteArrayDecoded, ByteArrayOutput, fill_offsets, spread_offsets_in_place,
    validate_utf8_byte_arrays,
};
use crate::errors::DecodeError;
use crate::primitives::BitMaskSlice;

/// The byte width of one fixed-width value, stored or written: 4 for `INT32` and `FLOAT`,
/// 8 for `INT64` and `DOUBLE`, 12 for a stored `INT96`, the column's `type_length` for
/// `FIXED_LEN_BYTE_ARRAY`, and 8, 16, or 32 for a converted value.
///
/// Never zero, so a run of values always advances through its bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ValueWidth(NonZeroU32);

impl ValueWidth {
    /// The width of `bytes` bytes, or `None` for zero.
    pub(crate) const fn new(bytes: u32) -> Option<Self> {
        match NonZeroU32::new(bytes) {
            Some(bytes) => Some(Self(bytes)),
            None => None,
        }
    }

    /// Width in bytes as a `u32`.
    pub(crate) const fn bytes(self) -> u32 {
        self.0.get()
    }

    /// Width in bytes as a `usize`, for slice indexing.
    pub(crate) const fn bytes_usize(self) -> usize {
        self.0.get() as usize
    }
}

/// The width of `INT32` and `FLOAT` values.
pub(crate) const WIDTH_FOUR: ValueWidth = ValueWidth(NonZeroU32::MIN.saturating_add(3));
/// The width of `INT64` and `DOUBLE` values, and of `INT96` timestamps once converted.
pub(crate) const WIDTH_EIGHT: ValueWidth = ValueWidth(NonZeroU32::MIN.saturating_add(7));
/// The width of a stored `INT96` value.
pub(crate) const WIDTH_TWELVE: ValueWidth = ValueWidth(NonZeroU32::MIN.saturating_add(11));
/// The width of a decimal converted to Arrow's `Decimal128`.
pub(crate) const WIDTH_SIXTEEN: ValueWidth = ValueWidth(NonZeroU32::MIN.saturating_add(15));
/// The width of a decimal converted to Arrow's `Decimal256`.
pub(crate) const WIDTH_THIRTY_TWO: ValueWidth = ValueWidth(NonZeroU32::MIN.saturating_add(31));

const _: () = assert!(WIDTH_FOUR.bytes() == 4);
const _: () = assert!(WIDTH_EIGHT.bytes() == 8);
const _: () = assert!(WIDTH_TWELVE.bytes_usize() == convert::INT96_SIZE);
const _: () = assert!(WIDTH_SIXTEEN.bytes() == 16);
const _: () = assert!(WIDTH_THIRTY_TWO.bytes() == 32);

/// Narrow unsigned integer width for dictionary codes (`u8`, `u16`, or `u32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CodeWidth {
    /// 1-byte unsigned code (`u8`), for dictionaries with at most 256 entries.
    One = 1,
    /// 2-byte little-endian unsigned code (`u16`), for dictionaries with up to 65,536 entries.
    Two = 2,
    /// 4-byte little-endian unsigned code (`u32`), for larger dictionaries.
    Four = 4,
}

impl CodeWidth {
    /// Narrowest code width that represents every index `0..dict_len`.
    pub(crate) const fn for_dict_len(dict_len: u32) -> Self {
        if dict_len <= 256 {
            Self::One
        } else if dict_len <= 65_536 {
            Self::Two
        } else {
            Self::Four
        }
    }

    /// Width in bytes as a `u32`.
    pub(crate) const fn bytes(self) -> u32 {
        self as u32
    }
}

/// How a chunk stores one value in a PLAIN page, which is also how its dictionary page
/// stores an entry.
///
/// This is the stored form. Page sizes are checked, and skipped values passed over, in
/// it. What a read writes is the output form, which [`ValueForm`] says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StoredForm {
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
    pub(crate) const fn allows_dictionary(self) -> bool {
        match self {
            Self::Fixed(_) | Self::ByteArray => true,
            Self::Bits => false,
        }
    }

    /// The bytes of a PLAIN page's values that a cursor at `cursor` has read: the cursor
    /// counts values for a fixed width, bits for bits (packed into whole bytes), and
    /// bytes for byte arrays.
    pub(crate) const fn plain_size_read(self, cursor: u32) -> u64 {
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
pub(crate) enum DecimalWidth {
    /// A 16-byte little-endian two's-complement integer.
    Sixteen,
    /// A 32-byte little-endian two's-complement integer.
    ThirtyTwo,
}

impl DecimalWidth {
    /// The width Arrow gives a decimal of `precision` digits, or `None` when no Arrow
    /// decimal has that many (or the precision is not positive).
    pub(crate) const fn for_precision(precision: i32) -> Option<Self> {
        match precision {
            1..=38 => Some(Self::Sixteen),
            39..=76 => Some(Self::ThirtyTwo),
            _ => None,
        }
    }

    /// The width as a value width.
    pub(crate) const fn value_width(self) -> ValueWidth {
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
pub(crate) enum Conversion {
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
    pub(crate) const fn stored_width(self) -> Option<ValueWidth> {
        match self {
            Self::Int96ToNanoseconds => Some(WIDTH_TWELVE),
            Self::DecimalFromFixed { stored_width, .. } => Some(stored_width),
            Self::DecimalFromByteArray { .. } => None,
        }
    }

    /// The width of each value once converted.
    pub(crate) const fn output_width(self) -> ValueWidth {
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
pub(crate) enum ValueForm {
    /// The output form is the stored form, byte for byte.
    AsStored(StoredForm),
    /// The output form is fixed-width values that the conversion makes from the stored
    /// ones.
    Converted(Conversion),
}

impl ValueForm {
    /// How the chunk's PLAIN and dictionary pages store a value.
    pub(crate) const fn stored_form(self) -> StoredForm {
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
pub(crate) enum ValuesDecode {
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
    pub(crate) const fn new(value_form: ValueForm, validate_utf8: bool) -> Self {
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
pub(crate) struct CodesDecode {
    /// Entries in the chunk's dictionary: every code must be below it.
    pub(crate) dictionary_value_count: u32,
    pub(crate) code_width: CodeWidth,
}

/// The caller's buffers for the rows of one decode step.
pub(crate) struct Target<'a> {
    /// For fixed-width values and codes, exactly the step's rows. For bits, whose rows
    /// share bytes, the whole bitmap through the step's last row, its rows from bit
    /// `bit_offset`. For byte arrays, all the room left for string bytes.
    pub(crate) values: &'a mut [u8],
    /// For byte arrays, four bytes per row of the step. Empty otherwise.
    pub(crate) offsets: &'a mut [u8],
    /// The validity bitmap of a nullable column.
    pub(crate) validity: Option<&'a mut [u8]>,
    /// The step's first row in the batch: the bit of `validity`, and for bits of
    /// `values`, that holds it.
    pub(crate) bit_offset: usize,
    /// For byte arrays, the offset the first byte of `values` has.
    pub(crate) base_offset: u32,
    pub(crate) row_count: u32,
}

/// How far one decode step got.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Step {
    /// Rows written, fewer than asked for only when byte arrays filled the values buffer.
    pub(crate) rows: u32,
    /// How many of `rows` are not null.
    pub(crate) valid: u32,
    /// Bytes written at the front of the step's values, which the next step's values
    /// start after. A bitmap is handed whole to every step, so its steps write none
    /// here.
    pub(crate) bytes_written: usize,
    /// When the values buffer filled, the `Stopped::OutputFull` hint.
    pub(crate) output_full_needed: Option<u32>,
}

impl Step {
    /// A step that wrote every one of its `row_count` rows, `valid_count` of them not
    /// null, in `bytes_written` bytes of its values.
    pub(crate) const fn whole(row_count: u32, valid_count: u32, bytes_written: usize) -> Self {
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
pub(crate) struct DenseByteArrays {
    /// Values decoded, fewer than asked for only when the values buffer filled.
    pub(crate) count: u32,
    /// String bytes written.
    pub(crate) bytes_written: u32,
    /// When the values buffer filled, the `Stopped::OutputFull` hint.
    pub(crate) output_full_needed: Option<u32>,
}

impl DenseByteArrays {
    /// What a decoder `decoded`, with the hint for a values buffer it filled: the value
    /// bytes the page's unread values need, `value_size_left`, which is found only then,
    /// at least the next value's and at most an Arrow offset's reach.
    pub(crate) fn new(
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
pub(crate) enum RowValidity<'a> {
    /// The page has no nulls.
    AllValid,
    /// The page has nothing but nulls.
    AllNull,
    /// The page mixes both; the step's rows may still be all of one kind.
    Mixed(BitMaskSlice<'a>),
}

impl RowValidity<'_> {
    /// How many of a step's `row_count` rows are not null.
    pub(crate) const fn valid_count(&self, row_count: u32) -> u32 {
        match self {
            Self::AllValid => row_count,
            Self::AllNull => 0,
            Self::Mixed(window) => window.ones_count,
        }
    }
}

/// The rows of the page a step decodes from.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PageRows {
    /// Rows in the page.
    pub(crate) count: u32,
    /// Rows not yet read or skipped, the step's included.
    pub(crate) left: u32,
}

/// Decodes one step's byte arrays into `target`, stopping at the row whose bytes do not
/// fit in its values.
///
/// The dense (non-null) values are decoded first, by `decode_dense` (PLAIN, a delta
/// encoding, or looked up in the dictionary): it is handed the room for string bytes and
/// the tail of the step's offsets, four bytes a dense value. Their bytes are validated as
/// UTF-8 when `validate_utf8` asks, for every encoding here (a dictionary's entries are
/// validated once, when it is loaded). The offsets are then spread over the null rows in
/// place.
pub(crate) fn decode_byte_array_rows(
    row_validity: RowValidity<'_>,
    target: Target<'_>,
    validate_utf8: bool,
    decode_dense: impl FnOnce(ByteArrayOutput<'_>) -> Result<DenseByteArrays, DecodeError>,
) -> Result<Step, DecodeError> {
    let Target {
        values: dst_values,
        offsets: dst_offsets,
        base_offset,
        row_count,
        ..
    } = target;
    debug_assert_eq!(dst_offsets.len(), row_count as usize * 4);
    let valid_count = row_validity.valid_count(row_count);
    let dense_start = (row_count - valid_count) as usize * 4;
    let dense = decode_dense(ByteArrayOutput {
        values: &mut *dst_values,
        offsets: &mut dst_offsets[dense_start..],
        base_offset,
    })?;
    if validate_utf8 {
        let dense_end = dense_start + dense.count as usize * 4;
        let values = &dst_values[..dense.bytes_written as usize];
        if !validate_utf8_byte_arrays(values, &dst_offsets[dense_start..dense_end], base_offset) {
            return Err(DecodeError::InvalidUtf8);
        }
    }
    let rows = match row_validity {
        RowValidity::AllValid => dense.count,
        RowValidity::AllNull => {
            fill_offsets(dst_offsets, base_offset);
            row_count
        }
        RowValidity::Mixed(window) => {
            spread_offsets_in_place(dst_offsets, window, dense.count, base_offset)
        }
    };
    Ok(Step {
        rows,
        valid: dense.count,
        bytes_written: dense.bytes_written as usize,
        output_full_needed: dense.output_full_needed,
    })
}

/// Checks, at a page's last row, that its rows read exactly `values`, the values section
/// of a page of `page_value_count` rows, when they read `size_read` bytes of it.
pub(crate) fn check_values_read(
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
pub(crate) fn values_size_error(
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
pub(crate) const fn truncated_byte_arrays(page_value_count: u32, values_size: u32) -> DecodeError {
    DecodeError::ValuesSize {
        values: page_value_count,
        expected: values_size as u64 + 1,
        found: values_size,
    }
}

/// What a page's definition levels tell of its values before any is decoded: the
/// encodings hold a header's value count or a length prefix to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PageValues {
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

/// Checks a stream header's `value_count` (used by `DELTA_BINARY_PACKED`,
/// `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`, and `ALP`) against what `page_values`
/// tells before decoding: every row, none, or at most the page's rows.
pub(crate) fn check_header_value_count(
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
