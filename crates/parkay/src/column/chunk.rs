//! [`Chunk`]: what a reader needs to know about one column chunk before reading it.

use std::ops::Range;

use super::layout::{
    CodesDecode, Conversion, DecimalWidth, NarrowIntWidth, StoredForm, ValuesDecode,
};
use super::options::BinaryLayout;
use crate::encoding::alp::AlpValueType;
use crate::encoding::delta_binary_packed::DeltaValueType;
use crate::encoding::{ValueWidth, WIDTH_EIGHT, WIDTH_FOUR};
use crate::errors::{ChunkError, ColumnUnsupported as Unsupported};
use crate::metadata::{Encodings, Location, Node};
use crate::page::Codec;
use crate::types::{LogicalType, PhysicalType, Repetition};

/// What a read writes for a chunk's values: the stored form as it is, or a conversion of
/// it. Kept private to `chunk.rs`; downstream code uses [`ChunkPlan`]'s `stored_form` and
/// `values_decode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ValueForm {
    /// The output form is the stored form, byte for byte.
    AsStored(StoredForm),
    /// The output form is fixed-width values that the conversion makes from the stored
    /// ones.
    Converted(Conversion),
}

impl ValueForm {
    /// How the chunk's PLAIN and dictionary pages store a value.
    const fn stored_form(self) -> StoredForm {
        match self {
            Self::AsStored(stored_form) => stored_form,
            Self::Converted(conversion) => match conversion.stored_width() {
                Some(width) => StoredForm::Fixed(width),
                None => StoredForm::ByteArray,
            },
        }
    }

    /// The materialized output form for this chunk.
    const fn values_decode(self, validate_utf8: bool, binary_layout: BinaryLayout) -> ValuesDecode {
        match self {
            Self::AsStored(StoredForm::Fixed(value_width)) => ValuesDecode::Fixed(value_width),
            Self::AsStored(StoredForm::Bits) => ValuesDecode::Bits,
            Self::AsStored(StoredForm::ByteArray) => ValuesDecode::ByteArray {
                validate_utf8,
                layout: binary_layout,
            },
            // Every conversion's output is fixed-width, and never text, so UTF-8
            // validation does not apply to a `BYTE_ARRAY` decimal.
            Self::Converted(conversion) => ValuesDecode::Converted(conversion),
        }
    }
}

/// How a column's decoded values are ordered and compared during predicate evaluation.
///
/// Chosen once in [`Chunk::new`] from the column's physical and logical types, so
/// [`ColumnReader::filter`](super::ColumnReader::filter) never re-inspects schema metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CompareOrder {
    /// `BOOLEAN`: `false < true`.
    Boolean,
    /// Signed 8-bit integer (`INT32` with `INT_8`, narrowed to 1 byte).
    SignedInt8,
    /// Unsigned 8-bit integer (`INT32` with `UINT_8`, narrowed to 1 byte).
    UnsignedInt8,
    /// Signed 16-bit integer (`INT32` with `INT_16`, narrowed to 2 bytes).
    SignedInt16,
    /// Unsigned 16-bit integer (`INT32` with `UINT_16`, narrowed to 2 bytes).
    UnsignedInt16,
    /// Signed 32-bit integer (`INT32`, `DATE`, `TIME_MILLIS`, `DECIMAL` on `INT32`, etc.).
    SignedInt32,
    /// Unsigned 32-bit integer (`INT32` with `UINT_32`).
    UnsignedInt32,
    /// Signed 64-bit integer (`INT64`, `TIMESTAMP`, `TIME_MICROS`, `DECIMAL` on `INT64`, etc.).
    SignedInt64,
    /// Unsigned 64-bit integer (`INT64` with `UINT_64`).
    UnsignedInt64,
    /// 32-bit IEEE 754 `FLOAT`.
    Float,
    /// 64-bit IEEE 754 `DOUBLE`.
    Double,
    /// 16-bit IEEE 754 `FLOAT16` (`FIXED_LEN_BYTE_ARRAY(2)`).
    Float16,
    /// Unsigned lexicographical byte order (`BYTE_ARRAY` or `FIXED_LEN_BYTE_ARRAY`).
    Bytes,
    /// 16-byte little-endian two's-complement `Decimal128` (precision `1..=38`).
    Decimal128,
    /// 32-byte little-endian two's-complement `Decimal256` (precision `39..=76`).
    Decimal256,
    /// Decoded 8-byte signed nanoseconds since the Unix epoch (`INT96`).
    Int96Nanos,
}

/// What every page of a chunk shares, plus whether a read writes dictionary codes in
/// place of values. Built once in [`ColumnReader::begin`](super::ColumnReader::begin) and
/// passed by value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ChunkPlan {
    /// How the chunk's PLAIN and dictionary pages store a value. A page's sizes are its
    /// stored values', whatever a read converts them to.
    pub(super) stored_form: StoredForm,
    /// What a materialized read writes for the chunk's values. Which encodings a page of
    /// the chunk may use, and what each decodes to, follow from it.
    pub(super) values_decode: ValuesDecode,
    /// The codes a dictionary-encoded page's slots are written as, when the read asked
    /// for them. The reader's `page_begin` turns away every other data page of such a
    /// chunk. `None` for materialized reads and dictionary pages.
    pub(super) codes: Option<CodesDecode>,
    /// Which type-specific encoding the chunk's physical type allows that the values
    /// alone do not settle: 4 stored bytes are an `INT32`, a `FLOAT`, or a
    /// `FIXED_LEN_BYTE_ARRAY(4)`.
    pub(super) type_encodings: TypeEncodings,
    /// How decoded values are ordered and compared during predicate evaluation.
    pub(super) compare_order: CompareOrder,
    /// Maximum definition level (`0` for required or dictionary pages, `1` for flat
    /// optional, `>= 2` inside optional structs or under a repeated field).
    pub(super) definition_level_max: u8,
    /// Maximum repetition level, `R`: the repeated fields on the leaf's path, the leaf
    /// included. `0` for a column without repetition and for dictionary pages.
    pub(super) repetition_level_max: u8,
    /// The definition level at which an entry opens a leaf slot, `D_R`: that of the
    /// leaf's innermost repeated field, the leaf included. `0` when `R` is.
    pub(super) leaf_slot_definition_level: u8,
    /// How the chunk's pages are compressed, or `None` when they are stored as they are.
    pub(super) codec: Option<Codec>,
}

impl ChunkPlan {
    /// Whether the chunk has definition levels (`definition_level_max > 0`).
    pub(super) const fn nullable(self) -> bool {
        self.definition_level_max > 0
    }

    /// Whether the leaf itself can hold null slots (`definition_level_max > D_R`).
    ///
    /// For a column without repetition `D_R == 0`, so this matches [`Self::nullable`].
    /// For a repeated column whose leaf element is required (e.g. `list<required int32>`
    /// or a bare `repeated int32`), every leaf slot is non-null even though the page has
    /// definition levels.
    pub(super) const fn leaf_nullable(self) -> bool {
        self.definition_level_max > self.leaf_slot_definition_level
    }

    /// Whether the chunk has repetition levels (`repetition_level_max > 0`).
    pub(super) const fn repeated(self) -> bool {
        self.repetition_level_max > 0
    }

    /// How the slots take up the values buffer, which decides the part of it each decode
    /// step is handed.
    pub(super) const fn values_layout(self) -> ValuesLayout {
        match self.codes {
            Some(codes) => ValuesLayout::Fixed {
                value_size: codes.code_width.bytes(),
            },
            None => match self.values_decode {
                ValuesDecode::Fixed(value_width) => ValuesLayout::Fixed {
                    value_size: value_width.bytes(),
                },
                ValuesDecode::Converted(conversion) => ValuesLayout::Fixed {
                    value_size: conversion.output_width().bytes(),
                },
                ValuesDecode::Bits => ValuesLayout::Bitmap,
                ValuesDecode::ByteArray { layout, .. } => ValuesLayout::from_binary_layout(layout),
            },
        }
    }

    /// This plan emitting dictionary `codes` instead of materialized values.
    pub(super) const fn with_codes(self, codes: CodesDecode) -> Self {
        Self {
            codes: Some(codes),
            ..self
        }
    }

    /// This plan for reading the chunk's dictionary page: required PLAIN values with no
    /// levels and no code substitution.
    pub(super) const fn dictionary_page(self) -> Self {
        Self {
            codes: None,
            definition_level_max: 0,
            repetition_level_max: 0,
            leaf_slot_definition_level: 0,
            ..self
        }
    }

    /// This plan normalized for internal predicate staging (`filter_page_staged`), where
    /// `PreparedPredicate::eval_staged_block` always reads 32-bit offsets.
    pub(super) const fn for_filter(self) -> Self {
        let values_decode = match self.values_decode {
            ValuesDecode::ByteArray { validate_utf8, .. } => ValuesDecode::ByteArray {
                validate_utf8,
                layout: BinaryLayout::Offsets32,
            },
            other => other,
        };
        Self {
            values_decode,
            ..self
        }
    }

    /// The `BYTE_ARRAY` output layout for this plan (`Offsets32` for non-`BYTE_ARRAY` plans).
    pub(super) const fn binary_layout(&self) -> BinaryLayout {
        match self.values_decode {
            ValuesDecode::ByteArray { layout, .. } => layout,
            _ => BinaryLayout::Offsets32,
        }
    }
}

/// The type-specific encodings a chunk's physical type allows beyond what its value form
/// settles.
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
    /// - `INT32` with `INT_8`/`UINT_8`: narrowed to 1 byte; with `INT_16`/`UINT_16`:
    ///   narrowed to 2 bytes; other `INT32`, `FLOAT`, `INT64`, and `DOUBLE`: as stored (a
    ///   decimal in `INT32` or `INT64` is Arrow's `Decimal32` or `Decimal64` as it is).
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
    /// Every row's bytes back to back, with `rows + 1` 64-bit offsets in
    /// [`ColumnOutput::with_offsets`](super::ColumnOutput::with_offsets) (`BYTE_ARRAY`
    /// with [`BinaryLayout::Offsets64`](super::BinaryLayout::Offsets64), Arrow's
    /// `LargeBinary` and `LargeUtf8`).
    LargeVariable,
    /// German-style 16-byte views (`rows * 16` bytes) in
    /// [`ColumnOutput::with_views`](super::ColumnOutput::with_views), with out-of-line
    /// bytes (`len > 12`) appended to `values` (`BYTE_ARRAY` with
    /// [`BinaryLayout::View`](super::BinaryLayout::View), Arrow's `BinaryView` and
    /// `Utf8View`).
    View,
}

impl ValuesLayout {
    /// Returns the `ValuesLayout` corresponding to `layout`.
    pub(super) const fn from_binary_layout(layout: BinaryLayout) -> Self {
        match layout {
            BinaryLayout::Offsets32 => Self::Variable,
            BinaryLayout::Offsets64 => Self::LargeVariable,
            BinaryLayout::View => Self::View,
        }
    }

    /// Returns the [`BinaryLayout`] for variable-width layouts, or `None` for fixed/bitmap.
    pub(super) const fn binary_layout(self) -> Option<BinaryLayout> {
        match self {
            Self::Variable => Some(BinaryLayout::Offsets32),
            Self::LargeVariable => Some(BinaryLayout::Offsets64),
            Self::View => Some(BinaryLayout::View),
            Self::Fixed { .. } | Self::Bitmap => None,
        }
    }
}

/// One column chunk to read: where its bytes are and what they hold.
///
/// Built from the column's schema node and the chunk's [`Location`], and holding copies
/// of what it needs from both, so it borrows neither. What a read writes for the chunk's
/// values, and any conversion from how they are stored, is chosen here once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chunk {
    start: u64,
    #[cfg(feature = "encryption")]
    data_page_offset: u64,
    size: u64,
    value_count: u64,
    physical_type: PhysicalType,
    value_form: ValueForm,
    compare_order: CompareOrder,
    definition_level_max: u8,
    repetition_level_max: u8,
    leaf_slot_definition_level: u8,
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
    /// something Parkay does not read yet: among them an unsupported compression codec,
    /// a decimal whose precision is outside `1..=76`, and a decimal in a
    /// `FIXED_LEN_BYTE_ARRAY` wider than the integer its precision converts it to.
    pub fn new(column: Node<'_>, location: &Location) -> Result<Self, ChunkError> {
        let Some(physical_type) = column.physical_type() else {
            return Err(ChunkError::NotAColumn);
        };
        let value_form = value_form(column, physical_type)?;
        let compare_order = compare_order(column, physical_type, value_form);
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
            #[cfg(feature = "encryption")]
            data_page_offset: location.data_page_offset(),
            size: location.compressed_size(),
            value_count: location.value_count(),
            physical_type,
            value_form,
            compare_order,
            definition_level_max: column.definition_level_max(),
            repetition_level_max: column.repetition_level_max(),
            leaf_slot_definition_level: repeated_definition_level(column),
            all_dictionary,
            codec,
        })
    }

    /// Builds the chunk's decoding plan once when a read begins.
    pub(super) const fn plan(&self, validate_utf8: bool, binary_layout: BinaryLayout) -> ChunkPlan {
        ChunkPlan {
            stored_form: self.value_form.stored_form(),
            values_decode: self.value_form.values_decode(validate_utf8, binary_layout),
            codes: None,
            type_encodings: self.type_encodings(),
            compare_order: self.compare_order,
            definition_level_max: self.definition_level_max,
            repetition_level_max: self.repetition_level_max,
            leaf_slot_definition_level: self.leaf_slot_definition_level,
            codec: self.codec,
        }
    }

    /// Which of the type-specific encodings whose types the chunk's value form does not
    /// settle its physical type allows.
    ///
    /// Chosen here once from the physical type, so nothing past the chunk inspects a
    /// physical type again.
    const fn type_encodings(&self) -> TypeEncodings {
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

    /// The chunk's bytes in the file: the range a caller fetches to read it.
    #[must_use]
    pub const fn byte_range(&self) -> Range<u64> {
        // Extraction checked that the chunk ends inside the file, so this cannot wrap.
        self.start..self.start + self.size
    }

    /// File offset where the first data page starts (any page before this is a
    /// dictionary page).
    #[cfg(feature = "encryption")]
    pub(super) const fn data_page_offset(&self) -> u64 {
        self.data_page_offset
    }

    /// The number of values in the chunk, which for a non-repeated column is its number
    /// of rows.
    #[must_use]
    pub const fn value_count(&self) -> u64 {
        self.value_count
    }

    /// The column's Parquet physical type.
    #[must_use]
    pub const fn physical_type(&self) -> PhysicalType {
        self.physical_type
    }

    /// How a read lays out this chunk's values with default
    /// [`ReadOptions`](super::ReadOptions): the size of a row's bytes, a bit a row, or bytes
    /// with 32-bit offsets. Size the buffers of a [`ColumnOutput`](super::ColumnOutput) by it
    /// (or use [`values_layout_for`](Self::values_layout_for) when passing a non-default
    /// [`BinaryLayout`]).
    #[must_use]
    pub const fn values_layout(&self) -> ValuesLayout {
        self.plan(false, BinaryLayout::Offsets32).values_layout()
    }

    /// How a read lays out this chunk's values under `options` (reflecting
    /// [`ReadOptions::binary_layout`](super::ReadOptions::binary_layout) for `BYTE_ARRAY`
    /// columns).
    #[must_use]
    pub const fn values_layout_for(&self, options: super::ReadOptions) -> ValuesLayout {
        self.plan(false, options.binary_layout()).values_layout()
    }

    /// The column's maximum definition level: `0` for a required column with no optional
    /// ancestors, `1` for a flat optional column (or a required leaf inside one optional
    /// struct), and `> 1` for a column nested inside optional structs.
    #[must_use]
    pub const fn definition_level_max(&self) -> u8 {
        self.definition_level_max
    }

    /// The column's maximum repetition level: the number of repeated fields on its path,
    /// itself included. `0` for a column without repetition.
    #[must_use]
    pub const fn repetition_level_max(&self) -> u8 {
        self.repetition_level_max
    }

    /// Whether the column's leaf slots can be null (`definition_level_max > D_R`), which
    /// requires passing a validity bitmap via
    /// [`ColumnOutput::with_validity`](super::ColumnOutput::with_validity).
    ///
    /// For a non-repeated column this is `definition_level_max > 0` (including required
    /// leaves inside an optional struct). For a repeated column whose innermost element is
    /// required (e.g. `list<required int32>`), this is `false`.
    #[must_use]
    pub const fn is_leaf_nullable(&self) -> bool {
        self.definition_level_max > self.leaf_slot_definition_level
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

/// The definition level of the nearest repeated field at or above `node`, `node`
/// included, or `0` when no field on its path is repeated: the level at which an entry
/// opens a slot at `node`'s depth (`D_j` for `j = node.repetition_level_max()`).
pub(super) fn repeated_definition_level(node: Node<'_>) -> u8 {
    let mut current = Some(node);
    // Bounded: a parent's index is below its child's, so the walk ends at the root.
    while let Some(field) = current {
        if field.repetition() == Some(Repetition::Repeated) {
            return field.definition_level_max();
        }
        current = field.parent();
    }
    0
}

/// How the leaf `column`, of `physical_type`, stores its values, and what a read writes
/// for them: Arrow's physical layout for the column's physical and logical types.
fn value_form(column: Node<'_>, physical_type: PhysicalType) -> Result<ValueForm, ChunkError> {
    Ok(match physical_type {
        PhysicalType::Int32 => match column.logical_type() {
            Some(LogicalType::Integer { bit_width: 8, .. }) => {
                ValueForm::Converted(Conversion::Int32ToNarrow(NarrowIntWidth::One))
            }
            Some(LogicalType::Integer { bit_width: 16, .. }) => {
                ValueForm::Converted(Conversion::Int32ToNarrow(NarrowIntWidth::Two))
            }
            _ => ValueForm::AsStored(StoredForm::Fixed(WIDTH_FOUR)),
        },
        PhysicalType::Float => ValueForm::AsStored(StoredForm::Fixed(WIDTH_FOUR)),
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

/// Derives the column's [`CompareOrder`] once from its physical type, logical type, and
/// chosen [`ValueForm`].
fn compare_order(
    column: Node<'_>,
    physical_type: PhysicalType,
    value_form: ValueForm,
) -> CompareOrder {
    match physical_type {
        PhysicalType::Boolean => CompareOrder::Boolean,
        PhysicalType::Int32 => match column.logical_type() {
            Some(LogicalType::Integer {
                bit_width: 8,
                signed: true,
            }) => CompareOrder::SignedInt8,
            Some(LogicalType::Integer {
                bit_width: 8,
                signed: false,
            }) => CompareOrder::UnsignedInt8,
            Some(LogicalType::Integer {
                bit_width: 16,
                signed: true,
            }) => CompareOrder::SignedInt16,
            Some(LogicalType::Integer {
                bit_width: 16,
                signed: false,
            }) => CompareOrder::UnsignedInt16,
            Some(LogicalType::Integer { signed: false, .. }) => CompareOrder::UnsignedInt32,
            _ => CompareOrder::SignedInt32,
        },
        PhysicalType::Int64 => match column.logical_type() {
            Some(LogicalType::Integer { signed: false, .. }) => CompareOrder::UnsignedInt64,
            _ => CompareOrder::SignedInt64,
        },
        PhysicalType::Float => CompareOrder::Float,
        PhysicalType::Double => CompareOrder::Double,
        PhysicalType::Int96 => CompareOrder::Int96Nanos,
        PhysicalType::ByteArray => match value_form {
            ValueForm::Converted(Conversion::DecimalFromByteArray {
                output: DecimalWidth::Sixteen,
            }) => CompareOrder::Decimal128,
            ValueForm::Converted(Conversion::DecimalFromByteArray {
                output: DecimalWidth::ThirtyTwo,
            }) => CompareOrder::Decimal256,
            ValueForm::AsStored(
                StoredForm::ByteArray | StoredForm::Fixed(_) | StoredForm::Bits,
            )
            | ValueForm::Converted(
                Conversion::Int32ToNarrow(_)
                | Conversion::Int96ToNanoseconds
                | Conversion::DecimalFromFixed { .. },
            ) => CompareOrder::Bytes,
        },
        PhysicalType::FixedLenByteArray => match value_form {
            ValueForm::Converted(Conversion::DecimalFromFixed {
                output: DecimalWidth::Sixteen,
                ..
            }) => CompareOrder::Decimal128,
            ValueForm::Converted(Conversion::DecimalFromFixed {
                output: DecimalWidth::ThirtyTwo,
                ..
            }) => CompareOrder::Decimal256,
            ValueForm::AsStored(StoredForm::Fixed(width))
                if column.logical_type() == Some(LogicalType::Float16) && width.bytes() == 2 =>
            {
                CompareOrder::Float16
            }
            ValueForm::AsStored(
                StoredForm::Fixed(_) | StoredForm::ByteArray | StoredForm::Bits,
            )
            | ValueForm::Converted(
                Conversion::Int32ToNarrow(_)
                | Conversion::Int96ToNanoseconds
                | Conversion::DecimalFromByteArray { .. },
            ) => CompareOrder::Bytes,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Limits;
    use crate::column::output::{AncestorKind, AncestorOutput};
    use crate::encoding::WIDTH_TWELVE;
    use crate::metadata::{ChunkFacts, ChunkSlot, Columns, Opened, Request, open};
    use crate::thrift::ElementType;
    use crate::thrift::test_support::{Value, encoded};
    use crate::types::CompressionCodec;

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
            int96.plan(false, BinaryLayout::Offsets32).stored_form,
            StoredForm::Fixed(WIDTH_TWELVE)
        );
        // Every conversion's output is fixed-width, and never text.
        assert_eq!(
            int96.plan(true, BinaryLayout::Offsets32).values_decode,
            ValuesDecode::Converted(Conversion::Int96ToNanoseconds)
        );
        // Byte arrays as stored are validated as UTF-8 when a read asks.
        for validate_utf8 in [false, true] {
            for layout in [
                BinaryLayout::Offsets32,
                BinaryLayout::Offsets64,
                BinaryLayout::View,
            ] {
                assert_eq!(
                    ValueForm::AsStored(StoredForm::ByteArray).values_decode(validate_utf8, layout),
                    ValuesDecode::ByteArray {
                        validate_utf8,
                        layout,
                    }
                );
            }
        }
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

    /// A schema of an optional `INT32` beside an optional group holding a list of
    /// optional structs, each with a repeated `INT32` and an optional `INT32`:
    ///
    /// ```text
    /// 0 schema
    /// 1   optional int32 flat                  D 1, R 0
    /// 2   optional group outer                 D 1, R 0
    /// 3     repeated group list                D 2, R 1
    /// 4       optional group element           D 3, R 1
    /// 5         repeated int32 values          D 4, R 2
    /// 6         optional int32 item            D 4, R 1
    /// ```
    fn nested_schema_file() -> Vec<u8> {
        let element = |repetition: i32, name: &[u8], children: Option<i32>| {
            let mut fields = Vec::new();
            if children.is_none() {
                fields.push((1, Value::I32(1))); // INT32
            }
            fields.push((3, Value::I32(repetition)));
            fields.push((4, Value::Binary(name.to_vec())));
            fields.extend(children.map(|count| (5, Value::I32(count))));
            Value::Struct(fields)
        };
        let (optional, repeated) = (1, 2);
        let root = Value::Struct(vec![
            (4, Value::Binary(b"schema".to_vec())),
            (5, Value::I32(2)),
        ]);
        let schema = vec![
            root,
            element(optional, b"flat", None),
            element(optional, b"outer", Some(1)),
            element(repeated, b"list", Some(1)),
            element(optional, b"element", Some(2)),
            element(repeated, b"values", None),
            element(optional, b"item", None),
        ];
        let footer = encoded(&Value::Struct(vec![
            (1, Value::I32(2)),
            (2, Value::List(ElementType::Struct, schema)),
            (3, Value::I64(0)),
            (4, Value::List(ElementType::Struct, Vec::new())),
        ]));
        let mut file = Vec::new();
        file.extend_from_slice(b"PAR1");
        file.extend_from_slice(&footer);
        file.extend_from_slice(&u32::try_from(footer.len()).unwrap().to_le_bytes());
        file.extend_from_slice(b"PAR1");
        file
    }

    #[test]
    fn a_slot_opens_at_the_definition_level_of_the_innermost_repeated_field() {
        let file = nested_schema_file();
        let Opened::File { schema, .. } =
            open(&file, file.len() as u64, &Limits::new(), None).unwrap()
        else {
            panic!("the whole file was given");
        };
        let schema = schema.unwrap();
        let node = |index| schema.node(index).unwrap();
        // The leaf's own repetition counts: `values` is its innermost repeated field.
        let levels: Vec<(u8, u8, u8)> = (0..7)
            .map(|index| {
                let field = node(index);
                (
                    field.definition_level_max(),
                    field.repetition_level_max(),
                    repeated_definition_level(field),
                )
            })
            .collect();
        assert_eq!(
            levels,
            [
                (0, 0, 0),
                (1, 0, 0),
                (1, 0, 0),
                (2, 1, 2),
                (3, 1, 2),
                (4, 2, 4),
                (4, 1, 2)
            ]
        );

        // A validity buffer's slots are at its group's depth; an offsets buffer's at the
        // depth above its repeated field, opened by the repeated field above that.
        let mut buffer = [0_u8; 4];
        let outer = AncestorOutput::validity(node(2), &mut buffer);
        assert_eq!(
            outer.kind,
            AncestorKind::Validity {
                depth: 0,
                slot_definition_level: 0,
                threshold: 1,
            }
        );
        let element = AncestorOutput::validity(node(4), &mut buffer);
        assert_eq!(
            element.kind,
            AncestorKind::Validity {
                depth: 1,
                slot_definition_level: 2,
                threshold: 3,
            }
        );
        let list = AncestorOutput::offsets(node(3), &mut buffer).unwrap();
        assert_eq!(
            list.kind,
            AncestorKind::Offsets {
                parent_depth: 0,
                parent_definition_level: 0,
                child_definition_level: 2,
                large: false,
            }
        );
        let values = AncestorOutput::offsets(node(5), &mut buffer).unwrap();
        assert_eq!(
            values.kind,
            AncestorKind::Offsets {
                parent_depth: 1,
                parent_definition_level: 2,
                child_definition_level: 4,
                large: false,
            }
        );
        // A field that is not repeated has no depth offsets are indexed by.
        assert_eq!(
            AncestorOutput::offsets(node(4), &mut buffer).unwrap_err(),
            crate::errors::ReadError::InvalidAncestor {
                index: 0,
                depth: 0,
                threshold: 3,
            }
        );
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
