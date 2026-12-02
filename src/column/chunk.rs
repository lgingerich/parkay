//! [`Chunk`]: what a reader needs to know about one column chunk before reading it.

use std::num::NonZeroU32;
use std::ops::Range;

use super::errors::{ChunkError, Unsupported};
use crate::kernel::{AlpValueType, DeltaValueType};
use crate::metadata::{Encodings, Location, LogicalType, Node, PhysicalType};
use crate::page::Codec;

/// The byte width of one fixed-width value, stored or written: 4 for `INT32` and `FLOAT`,
/// 8 for `INT64` and `DOUBLE`, 12 for a stored `INT96`, the column's `type_length` for
/// `FIXED_LEN_BYTE_ARRAY`, and 8, 16, or 32 for a converted value.
///
/// Never zero, so a run of values always advances through its bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ValueWidth(NonZeroU32);

impl ValueWidth {
    /// The width of `bytes` bytes, or `None` for zero.
    pub(super) const fn new(bytes: u32) -> Option<Self> {
        match NonZeroU32::new(bytes) {
            Some(bytes) => Some(Self(bytes)),
            None => None,
        }
    }

    /// Width in bytes as a `u32`.
    pub(super) const fn bytes(self) -> u32 {
        self.0.get()
    }

    /// Width in bytes as a `usize`, for slice indexing.
    pub(super) const fn bytes_usize(self) -> usize {
        self.0.get() as usize
    }
}

/// The width of `INT32` and `FLOAT` values.
const WIDTH_FOUR: ValueWidth = ValueWidth(NonZeroU32::MIN.saturating_add(3));
/// The width of `INT64` and `DOUBLE` values, and of `INT96` timestamps once converted.
const WIDTH_EIGHT: ValueWidth = ValueWidth(NonZeroU32::MIN.saturating_add(7));
/// The width of a stored `INT96` value.
pub(super) const WIDTH_TWELVE: ValueWidth = ValueWidth(NonZeroU32::MIN.saturating_add(11));
/// The width of a decimal converted to Arrow's `Decimal128`.
const WIDTH_SIXTEEN: ValueWidth = ValueWidth(NonZeroU32::MIN.saturating_add(15));
/// The width of a decimal converted to Arrow's `Decimal256`.
const WIDTH_THIRTY_TWO: ValueWidth = ValueWidth(NonZeroU32::MIN.saturating_add(31));

const _: () = assert!(WIDTH_FOUR.bytes() == 4);
const _: () = assert!(WIDTH_EIGHT.bytes() == 8);
const _: () = assert!(WIDTH_TWELVE.bytes_usize() == crate::kernel::INT96_SIZE);
const _: () = assert!(WIDTH_SIXTEEN.bytes() == 16);
const _: () = assert!(WIDTH_THIRTY_TWO.bytes() == 32);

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
    const fn for_precision(precision: i32) -> Option<Self> {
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

/// How a read turns a stored value into an output form that differs from it, chosen once
/// for a chunk by [`Chunk::new`].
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
///
/// The output form callers see is [`Chunk::values_layout`]; inside a read it is
/// `ValuesDecode` (in `page.rs`), whose layout the reader slices buffers by. Both are
/// derived from this alone.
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

/// The type-specific encodings a chunk's physical type allows beyond what its value form
/// settles ([`Chunk::type_encodings`]).
///
/// A stored width of 4 bytes is an `INT32` (`DELTA_BINARY_PACKED`), a `FLOAT` (`ALP`),
/// or a `FIXED_LEN_BYTE_ARRAY(4)` (`DELTA_BYTE_ARRAY`), and 8 bytes analogously. These
/// three families are pairwise disjoint, so one enum settles all of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TypeEncodings {
    /// `INT32` or `INT64`: `DELTA_BINARY_PACKED` pages of these values.
    DeltaBinaryPacked(DeltaValueType),
    /// `FLOAT` or `DOUBLE`: `ALP` pages of these values.
    Alp(AlpValueType),
    /// `BYTE_ARRAY` or `FIXED_LEN_BYTE_ARRAY`: `DELTA_BYTE_ARRAY` pages.
    DeltaByteArray,
    /// `BOOLEAN` or `INT96`: none of the above.
    None,
}

/// How a read lays out the rows of a chunk in [`ColumnOutput::values`](super::ColumnOutput):
/// Arrow's physical layout for the column's values.
///
/// When reading dictionary codes, this is the layout of the dictionary
/// ([`ColumnReader::read_dictionary`](super::ColumnReader::read_dictionary)), and the rows
/// are codes of [`ColumnReader::dictionary_code_size`](super::ColumnReader::dictionary_code_size)
/// bytes instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ValuesLayout {
    /// Every row takes `value_size` bytes, back to back. A null row's bytes are
    /// unspecified. The bytes are little-endian:
    /// - `INT32`, `FLOAT`, `INT64`, and `DOUBLE`: as stored (a decimal in `INT32` or
    ///   `INT64` is Arrow's `Decimal32` or `Decimal64` as it is).
    /// - `INT96`: 8-byte signed nanoseconds since the Unix epoch (Arrow's
    ///   `Timestamp(Nanosecond)`), wrapping for dates outside the years 1677 to 2262 as
    ///   arrow-rs does.
    /// - A decimal in `FIXED_LEN_BYTE_ARRAY` or `BYTE_ARRAY`: a two's-complement integer of
    ///   16 bytes for a precision of up to 38 digits (Arrow's `Decimal128`) and 32 bytes
    ///   for up to 76 (`Decimal256`).
    /// - Any other `FIXED_LEN_BYTE_ARRAY`: `type_length` bytes as stored (Arrow's
    ///   `FixedSizeBinary`).
    Fixed {
        /// Bytes each row takes.
        value_size: u32,
    },
    /// One bit a row, least significant bit first, from bit 0 of the batch's first byte
    /// (`BOOLEAN`, Arrow's `Boolean`): `row_count.div_ceil(8)` bytes for a batch. A null
    /// row's bit is unspecified.
    Bitmap,
    /// Every row's bytes back to back, with `rows + 1` 32-bit offsets in
    /// [`ColumnOutput::with_offsets`](super::ColumnOutput::with_offsets) (`BYTE_ARRAY`
    /// other than decimals, Arrow's `Binary` and `Utf8`).
    Variable,
}

/// One column chunk to read: where its bytes are and what they hold.
///
/// Built from the column's schema node and the chunk's [`Location`], and holding copies
/// of what it needs from both, so it borrows neither. What a read writes for the chunk's
/// values, and any conversion from how they are stored, is chosen here once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chunk {
    start: u64,
    size: u64,
    value_count: u64,
    physical_type: PhysicalType,
    value_form: ValueForm,
    nullable: bool,
    all_dictionary: bool,
    codec: Option<Codec>,
}

impl Chunk {
    /// Describes the chunk at `location` of the column `column`.
    ///
    /// `location` must have been extracted for `column` from the file being read; with
    /// any other, reading fails or returns unrelated values.
    ///
    /// # Errors
    ///
    /// Returns an error if `column` is a group, or if the column or the chunk uses
    /// something Parkay does not read yet: among them a decimal whose precision is
    /// outside `1..=76`, and a decimal in a `FIXED_LEN_BYTE_ARRAY` wider than the integer
    /// its precision converts it to.
    pub fn new(column: Node<'_>, location: &Location) -> Result<Self, ChunkError> {
        let Some(physical_type) = column.physical_type() else {
            return Err(ChunkError::NotAColumn);
        };
        if column.repetition_level_max() > 0 || column.definition_level_max() > 1 {
            return Err(ChunkError::Unsupported(Unsupported::Nested));
        }
        let value_form = value_form(column, physical_type)?;
        let codec = Codec::of(location.codec())
            .map_err(|codec| ChunkError::Unsupported(Unsupported::Codec(codec)))?;
        // A footer that claims dictionary pages for values that cannot have them is not
        // believed: such a chunk is read as values, and a dictionary page in it is an
        // error.
        let all_dictionary = value_form.stored_form().allows_dictionary()
            && location
                .data_page_encodings()
                .is_some_and(Encodings::is_all_dictionary);
        Ok(Self {
            start: location.start(),
            size: location.compressed_size(),
            value_count: location.value_count(),
            physical_type,
            value_form,
            nullable: column.definition_level_max() > 0,
            all_dictionary,
            codec,
        })
    }

    /// How the chunk's pages are compressed, or `None` when they are stored as they are.
    pub(super) const fn codec(&self) -> Option<Codec> {
        self.codec
    }

    /// How this chunk's values are stored, and what a read writes for them.
    pub(super) const fn value_form(&self) -> ValueForm {
        self.value_form
    }

    /// Which of the type-specific encodings whose types the chunk's value form does not
    /// settle its physical type allows.
    ///
    /// Chosen here once from the physical type, so nothing past the chunk inspects a
    /// physical type again.
    pub(super) const fn type_encodings(&self) -> TypeEncodings {
        match self.physical_type {
            PhysicalType::Int32 => TypeEncodings::DeltaBinaryPacked(DeltaValueType::Int32),
            PhysicalType::Int64 => TypeEncodings::DeltaBinaryPacked(DeltaValueType::Int64),
            PhysicalType::Float => TypeEncodings::Alp(AlpValueType::Float),
            PhysicalType::Double => TypeEncodings::Alp(AlpValueType::Double),
            PhysicalType::ByteArray | PhysicalType::FixedLenByteArray => {
                TypeEncodings::DeltaByteArray
            }
            PhysicalType::Boolean | PhysicalType::Int96 => TypeEncodings::None,
        }
    }

    /// Whether this chunk is optional (`definition_level_max == 1`).
    pub(super) const fn nullable(&self) -> bool {
        self.nullable
    }

    /// The chunk's bytes in the file: the range a caller fetches to read it.
    #[must_use]
    pub const fn byte_range(&self) -> Range<u64> {
        // Extraction checked that the chunk ends inside the file, so this cannot wrap.
        self.start..self.start + self.size
    }

    /// The number of values in the chunk, which for a flat column is its number of rows.
    #[must_use]
    pub const fn value_count(&self) -> u64 {
        self.value_count
    }

    /// The column's Parquet physical type.
    #[must_use]
    pub const fn physical_type(&self) -> PhysicalType {
        self.physical_type
    }

    /// How a read lays out this chunk's values: the size of a row's bytes, a bit a row, or
    /// bytes with offsets. Size the buffers of a [`ColumnOutput`](super::ColumnOutput) by
    /// it.
    #[must_use]
    pub const fn values_layout(&self) -> ValuesLayout {
        match self.value_form {
            ValueForm::AsStored(StoredForm::Fixed(width)) => ValuesLayout::Fixed {
                value_size: width.bytes(),
            },
            ValueForm::AsStored(StoredForm::Bits) => ValuesLayout::Bitmap,
            ValueForm::AsStored(StoredForm::ByteArray) => ValuesLayout::Variable,
            ValueForm::Converted(conversion) => ValuesLayout::Fixed {
                value_size: conversion.output_width().bytes(),
            },
        }
    }

    /// The column's maximum definition level: `0` for a required flat column, `1` for an
    /// optional (nullable) flat column.
    #[must_use]
    pub const fn definition_level_max(&self) -> u8 {
        if self.nullable { 1 } else { 0 }
    }

    /// Whether the footer's `encoding_stats` prove every data page in this chunk is
    /// dictionary-encoded.
    ///
    /// When `true`, enabling [`ReadOptions::with_dictionary_codes`](super::ReadOptions::with_dictionary_codes)
    /// lets the caller decode the dictionary once with
    /// [`ColumnReader::read_dictionary`](super::ColumnReader::read_dictionary) and read
    /// compact integer codes from [`ColumnReader::read`](super::ColumnReader::read).
    /// Requires extracting the chunk's [`Location`] with
    /// [`Request::with_data_page_encodings`](crate::metadata::Request::with_data_page_encodings).
    #[must_use]
    pub const fn is_dictionary_encoded(&self) -> bool {
        self.all_dictionary
    }
}

/// How the leaf `column`, of `physical_type`, stores its values, and what a read writes
/// for them: Arrow's physical layout for the column's physical and logical types.
fn value_form(column: Node<'_>, physical_type: PhysicalType) -> Result<ValueForm, ChunkError> {
    Ok(match physical_type {
        PhysicalType::Int32 | PhysicalType::Float => {
            ValueForm::AsStored(StoredForm::Fixed(WIDTH_FOUR))
        }
        PhysicalType::Int64 | PhysicalType::Double => {
            ValueForm::AsStored(StoredForm::Fixed(WIDTH_EIGHT))
        }
        PhysicalType::Boolean => ValueForm::AsStored(StoredForm::Bits),
        PhysicalType::Int96 => ValueForm::Converted(Conversion::Int96ToNanoseconds),
        PhysicalType::ByteArray => match decimal_output(column)? {
            None => ValueForm::AsStored(StoredForm::ByteArray),
            Some((_, output)) => ValueForm::Converted(Conversion::DecimalFromByteArray { output }),
        },
        PhysicalType::FixedLenByteArray => {
            // Note: a `type_length` of 0 is a ceiling, not a format rule. No writer emits
            // one, and a zero stride would need special cases in every size check and
            // kernel, so it is turned away here. The schema already requires a
            // `type_length` for this type; `None` cannot reach this.
            let Some(stored_width) = column.type_length().and_then(ValueWidth::new) else {
                return Err(ChunkError::Unsupported(Unsupported::PhysicalType(
                    physical_type,
                )));
            };
            match decimal_output(column)? {
                None => ValueForm::AsStored(StoredForm::Fixed(stored_width)),
                Some((decimal, output)) => {
                    // Note: a decimal stored wider than its precision's integer is a
                    // ceiling. The format allows one (arrow-rs reads a width over 16 as
                    // `Decimal256` whatever the precision), but no writer pads a decimal
                    // past the bytes its precision needs. Reading one means checking that
                    // its high bytes are only the sign extended, and erroring on a value
                    // that does not fit.
                    if stored_width.bytes() > output.value_width().bytes() {
                        return Err(ChunkError::Unsupported(Unsupported::LogicalType(decimal)));
                    }
                    ValueForm::Converted(Conversion::DecimalFromFixed {
                        stored_width,
                        output,
                    })
                }
            }
        }
    })
}

/// The decimal logical type of the byte-array `column` and the width its values convert
/// to, or `None` when the column is not a decimal.
fn decimal_output(column: Node<'_>) -> Result<Option<(LogicalType, DecimalWidth)>, ChunkError> {
    let Some(decimal @ LogicalType::Decimal { precision, .. }) = column.logical_type() else {
        return Ok(None);
    };
    match DecimalWidth::for_precision(precision) {
        Some(output) => Ok(Some((decimal, output))),
        None => Err(ChunkError::Unsupported(Unsupported::LogicalType(decimal))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Limits;
    use crate::metadata::{
        ChunkFacts, ChunkSlot, Columns, CompressionCodec, Opened, Request, open,
    };
    use crate::thrift::ElementType;
    use crate::thrift::test_support::{Value, encoded};

    fn minimal_file_with_codec(codec_code: i32) -> Vec<u8> {
        minimal_file(1, codec_code, &[]) // INT32
    }

    /// A file of one required column of the physical type `type_code`, with one chunk
    /// whose footer gives `encoding_stats` as `(encoding, page count)` pairs of data
    /// pages.
    fn minimal_file(type_code: i32, codec_code: i32, encoding_stats: &[(i32, i32)]) -> Vec<u8> {
        minimal_file_of_leaf(type_code, codec_code, encoding_stats, Vec::new())
    }

    /// [`minimal_file`] with `leaf_fields` added to the column's schema element.
    fn minimal_file_of_leaf(
        type_code: i32,
        codec_code: i32,
        encoding_stats: &[(i32, i32)],
        leaf_fields: Vec<(i16, Value)>,
    ) -> Vec<u8> {
        let root = Value::Struct(vec![
            (4, Value::Binary(b"schema".to_vec())),
            (5, Value::I32(1)),
        ]);
        let mut leaf = vec![
            (1, Value::I32(type_code)),
            (3, Value::I32(0)), // REQUIRED
            (4, Value::Binary(b"a".to_vec())),
        ];
        leaf.extend(leaf_fields);
        leaf.sort_by_key(|(field, _)| *field);
        let leaf = Value::Struct(leaf);
        let mut column_meta = vec![
            (1, Value::I32(type_code)),
            (2, Value::List(ElementType::I32, vec![Value::I32(0)])),
            (
                3,
                Value::List(ElementType::Binary, vec![Value::Binary(b"a".to_vec())]),
            ),
            (4, Value::I32(codec_code)),
            (5, Value::I64(10)),
            (6, Value::I64(40)),
            (7, Value::I64(40)),
            (9, Value::I64(4)),
        ];
        if !encoding_stats.is_empty() {
            let stats = encoding_stats
                .iter()
                .map(|&(encoding, count)| {
                    Value::Struct(vec![
                        (1, Value::I32(0)), // DATA_PAGE
                        (2, Value::I32(encoding)),
                        (3, Value::I32(count)),
                    ])
                })
                .collect();
            column_meta.push((13, Value::List(ElementType::Struct, stats)));
        }
        let column_meta = Value::Struct(column_meta);
        let column_chunk = Value::Struct(vec![(2, Value::I64(0)), (3, column_meta)]);
        let row_group = Value::Struct(vec![
            (1, Value::List(ElementType::Struct, vec![column_chunk])),
            (2, Value::I64(40)),
            (3, Value::I64(10)),
        ]);
        let footer = encoded(&Value::Struct(vec![
            (1, Value::I32(2)),
            (2, Value::List(ElementType::Struct, vec![root, leaf])),
            (3, Value::I64(10)),
            (4, Value::List(ElementType::Struct, vec![row_group])),
        ]));
        let mut file = Vec::new();
        file.extend_from_slice(b"PAR1");
        file.extend_from_slice(&[0_u8; 40]);
        file.extend_from_slice(&footer);
        file.extend_from_slice(&u32::try_from(footer.len()).unwrap().to_le_bytes());
        file.extend_from_slice(b"PAR1");
        file
    }

    /// The chunk of the one column of `file`, extracted with its data page encodings.
    fn only_chunk(file: &[u8]) -> Chunk {
        only_chunk_result(file).unwrap()
    }

    /// [`only_chunk`], or why it cannot be read.
    fn only_chunk_result(file: &[u8]) -> Result<Chunk, ChunkError> {
        let Opened::File { metadata, schema } =
            open(file, file.len() as u64, &Limits::new(), None).unwrap()
        else {
            panic!("the whole file was given");
        };
        let schema = schema.unwrap();
        let mut facts = ChunkFacts::new();
        let request = Request::new(Columns::All, 0..1)
            .with_location()
            .with_data_page_encodings();
        metadata.extract(&request, &mut facts).unwrap();
        let slot = ChunkSlot {
            row_group: 0,
            column: 0,
        };
        Chunk::new(schema.column(0).unwrap(), facts.location(slot).unwrap())
    }

    #[test]
    fn values_are_converted_by_physical_and_logical_type() {
        let int96 = only_chunk(&minimal_file(3, 0, &[]));
        assert_eq!(int96.values_layout(), ValuesLayout::Fixed { value_size: 8 });
        assert_eq!(
            int96.value_form().stored_form(),
            StoredForm::Fixed(WIDTH_TWELVE)
        );
        // A `DECIMAL` converted type, with a precision and without one.
        let decimal = |type_code, precision: Option<i32>| {
            let mut fields = vec![(2, Value::I32(5)), (6, Value::I32(5)), (7, Value::I32(0))];
            fields.extend(precision.map(|precision| (8, Value::I32(precision))));
            only_chunk_result(&minimal_file_of_leaf(type_code, 0, &[], fields))
        };
        let byte_array = 6;
        let fixed = 7;
        for (type_code, precision, value_size) in [
            (byte_array, 38, 16),
            (byte_array, 39, 32),
            (fixed, 11, 16),
            (fixed, 76, 32),
        ] {
            let chunk = decimal(type_code, Some(precision)).unwrap();
            assert_eq!(chunk.values_layout(), ValuesLayout::Fixed { value_size });
        }
        for (type_code, precision) in [(byte_array, None), (fixed, Some(0)), (byte_array, Some(77))]
        {
            assert_eq!(
                decimal(type_code, precision),
                Err(ChunkError::Unsupported(Unsupported::LogicalType(
                    LogicalType::Decimal {
                        scale: 0,
                        precision: precision.unwrap_or(0),
                    }
                ))),
                "{type_code} {precision:?}"
            );
        }
    }

    #[test]
    fn a_footer_claiming_a_boolean_dictionary_is_not_believed() {
        let rle_dictionary = 8;
        let int32 = only_chunk(&minimal_file(1, 0, &[(rle_dictionary, 1)]));
        assert!(int32.is_dictionary_encoded());
        let boolean = only_chunk(&minimal_file(0, 0, &[(rle_dictionary, 1)]));
        assert_eq!(boolean.physical_type(), PhysicalType::Boolean);
        assert_eq!(boolean.values_layout(), ValuesLayout::Bitmap);
        assert!(!boolean.is_dictionary_encoded());
    }

    #[test]
    fn unsupported_codecs_and_group_nodes_are_rejected() {
        // LZO is the one codec of the format that is not read.
        let cases = [(3, CompressionCodec::Lzo)];
        for (code, codec) in cases {
            let file = minimal_file_with_codec(code);
            let Opened::File { metadata, schema } =
                open(&file, file.len() as u64, &Limits::new(), None).unwrap()
            else {
                panic!("the whole file was given");
            };
            let schema = schema.unwrap();
            let mut facts = ChunkFacts::new();
            let request = Request::new(Columns::All, 0..1).with_location();
            metadata.extract(&request, &mut facts).unwrap();
            let location = facts
                .location(ChunkSlot {
                    row_group: 0,
                    column: 0,
                })
                .unwrap();
            assert_eq!(
                Chunk::new(schema.column(0).unwrap(), location),
                Err(ChunkError::Unsupported(Unsupported::Codec(codec))),
                "{codec:?}"
            );
            assert_eq!(
                Chunk::new(schema.node(0).unwrap(), location),
                Err(ChunkError::NotAColumn)
            );
        }
    }
}
