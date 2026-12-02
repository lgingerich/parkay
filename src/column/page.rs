//! One data page: decoding or passing over its rows once it is prepared (`prepare.rs`),
//! and the page a reader is in.

use super::alp::AlpCursor;
use super::byte_stream_split::SplitCursor;
use super::chunk::{CodeWidth, Conversion, StoredForm, ValueForm, ValueWidth, ValuesLayout};
use super::delta_binary_packed::DeltaCursor;
use super::delta_byte_array::{DeltaByteArrayState, DeltaByteArrayValues};
use super::delta_length_byte_array::DeltaLengthCursor;
use super::dictionary::{
    DictionaryBuffer, DictionaryOutput, DictionaryValues, begin_dictionary_indices,
    decode_dictionary_step,
};
use super::errors::{PageDecodeError, ReadError};
use super::framing::{PageEncoding, PageFormat, PageLayout};
use super::output::{ChunkBytes, Stopped};
use super::plain::{
    advance_plain_bits, advance_plain_fixed_values, check_plain_page_end, decode_plain_step,
    truncated_byte_arrays,
};
use super::prepare::{PendingPage, PrepareContext, Prepared};
use super::rle_boolean::RleBooleanCursor;
use crate::kernel::{
    ByteArrayDecoded, ByteArrayOutput, ByteArrayTruncated, PageLevels, RleDecoder, ValidityWindow,
    fill_bits, fill_offsets, skip_plain_byte_arrays, spread_offsets_in_place,
    validate_utf8_byte_arrays,
};

/// What a materialized read writes for a chunk's values, chosen once when the chunk
/// begins: its PLAIN pages, the dictionary page among them, are decoded by it, and the
/// header of every other page is resolved against it (`parse_page_header`), so a decode
/// step is never handed an encoding the chunk's values do not allow.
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
    /// The output form `value_form` says, matching [`Chunk::values_layout`].
    ///
    /// [`Chunk::values_layout`]: super::Chunk::values_layout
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

    /// How the values' rows take up the values buffer.
    const fn values_layout(self) -> ValuesLayout {
        match self {
            Self::Fixed(value_width) => ValuesLayout::Fixed {
                value_size: value_width.bytes(),
            },
            Self::Converted(conversion) => ValuesLayout::Fixed {
                value_size: conversion.output_width().bytes(),
            },
            Self::Bits => ValuesLayout::Bitmap,
            Self::ByteArray { .. } => ValuesLayout::Variable,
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

/// What a read writes: the chunk's values, or the dictionary indices of a chunk read as
/// codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Decode {
    /// How the chunk's values are decoded. Even a read of codes decodes values: the
    /// dictionary page's.
    pub(super) values: ValuesDecode,
    /// The codes a dictionary-encoded page's rows are written as, when the read asked for
    /// them. The reader's `page_begin` turns away every other data page of such a chunk.
    pub(super) codes: Option<CodesDecode>,
}

impl Decode {
    /// How the rows take up the values buffer, which decides the part of it each decode
    /// step is handed ([`Target::values`]).
    pub(super) const fn values_layout(self) -> ValuesLayout {
        match self.codes {
            Some(codes) => ValuesLayout::Fixed {
                value_size: codes.code_width.bytes(),
            },
            None => self.values.values_layout(),
        }
    }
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
    /// When the values buffer filled, the [`Stopped::OutputFull`] hint.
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
pub(super) struct DenseByteArrays {
    /// Values decoded, fewer than asked for only when the values buffer filled.
    pub(super) count: u32,
    /// String bytes written.
    pub(super) bytes_written: u32,
    /// When the values buffer filled, the [`Stopped::OutputFull`] hint.
    pub(super) output_full_needed: Option<u32>,
}

impl DenseByteArrays {
    /// What a decoder `decoded`, with the hint for a values buffer it filled: the value
    /// bytes the page's unread values need, `value_size_left`, which is found only then,
    /// at least the next value's and at most an Arrow offset's reach.
    pub(super) fn new(
        decoded: ByteArrayDecoded,
        value_size_left: impl FnOnce() -> Result<u64, PageDecodeError>,
    ) -> Result<Self, PageDecodeError> {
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
    Mixed(ValidityWindow<'a>),
}

impl RowValidity<'_> {
    /// How many of a step's `row_count` rows are not null.
    pub(super) const fn valid_count(&self, row_count: u32) -> u32 {
        match self {
            Self::AllValid => row_count,
            Self::AllNull => 0,
            Self::Mixed(window) => window.valid_count,
        }
    }
}

/// Decodes the levels of the next `row_count` rows into `validity`, if there is one.
///
/// This is the one place levels become validity bits, for every value kind and encoding.
fn decode_levels<'a>(
    levels_state: &mut PageLevels,
    levels: &[u8],
    validity: Option<&'a mut [u8]>,
    bit_offset: usize,
    row_count: u32,
) -> Result<RowValidity<'a>, PageDecodeError> {
    match levels_state {
        PageLevels::AllValid => {
            if let Some(validity) = validity {
                fill_bits(validity, bit_offset, row_count as usize, true);
            }
            Ok(RowValidity::AllValid)
        }
        PageLevels::AllNull => {
            if let Some(validity) = validity {
                fill_bits(validity, bit_offset, row_count as usize, false);
            }
            Ok(RowValidity::AllNull)
        }
        PageLevels::Mixed(decoder) => {
            // Only a nullable column's page has levels, and `read` hands every nullable
            // column a bitmap, so this is not reached; it is an error, not a panic.
            let Some(validity) = validity else {
                return Err(PageDecodeError::ValidityMissing);
            };
            let valid_count = decoder.decode_bits(levels, validity, bit_offset, row_count)?;
            Ok(RowValidity::Mixed(ValidityWindow {
                bytes: validity,
                bit_offset,
                valid_count,
            }))
        }
    }
}

/// Passes over the levels of the next `row_count` rows, returning how many are not null.
fn skip_levels(
    levels_state: &mut PageLevels,
    levels: &[u8],
    row_count: u32,
) -> Result<u32, PageDecodeError> {
    match levels_state {
        PageLevels::AllValid => Ok(row_count),
        PageLevels::AllNull => Ok(0),
        PageLevels::Mixed(decoder) => Ok(decoder.skip_bits(levels, row_count)?),
    }
}

/// Values-section decoding cursor for a [`ReadyPage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ValuesState {
    /// PLAIN encoding: dense values consumed (fixed-width values and bits) or bytes
    /// consumed (`BYTE_ARRAY`).
    Plain { cursor: u32 },
    /// Dictionary-encoded indices (`RLE_DICTIONARY` / `PLAIN_DICTIONARY`), and what a
    /// materialized read looks up for them.
    Dictionary {
        rle: RleDecoder,
        values: DictionaryValues,
    },
    /// `BYTE_STREAM_SPLIT` values: dense values consumed.
    ByteStreamSplit(SplitCursor),
    /// `DELTA_BINARY_PACKED` values: the stream's decoder.
    DeltaBinaryPacked(DeltaCursor),
    /// `DELTA_LENGTH_BYTE_ARRAY` values: the section's decoder.
    DeltaLengthByteArray(DeltaLengthCursor),
    /// `DELTA_BYTE_ARRAY` values, what they decode to: the section's decoder and the
    /// value before the next are the reader's ([`DeltaByteArrayState`]).
    DeltaByteArray(DeltaByteArrayValues),
    /// `ALP` `FLOAT` or `DOUBLE` values: the section's decoder.
    Alp(AlpCursor),
    /// `RLE` `BOOLEAN` values: the stream's decoder.
    RleBoolean(RleBooleanCursor),
}

impl ValuesState {
    /// The state at the first value of `values`, the values section of a page of
    /// `page_value_count` rows with `levels`, and the bytes at the front of `values`
    /// that are not values (a dictionary-encoded page's bit width, the length of an `RLE`
    /// stream), which the page's layout then leaves out.
    ///
    /// What each encoding can check of its values before any is read is checked here.
    fn begin(
        encoding: PageEncoding,
        values: &[u8],
        levels: &PageLevels,
        page_value_count: u32,
        delta_byte_array: &mut DeltaByteArrayState,
    ) -> Result<(Self, u32), PageDecodeError> {
        match encoding {
            PageEncoding::Plain => Ok((Self::Plain { cursor: 0 }, 0)),
            PageEncoding::Dictionary(dictionary_values) => {
                let (rle, prefix_size) = begin_dictionary_indices(values, levels)?;
                let state = Self::Dictionary {
                    rle,
                    values: dictionary_values,
                };
                Ok((state, prefix_size))
            }
            PageEncoding::ByteStreamSplit(split_values) => {
                Ok((Self::ByteStreamSplit(SplitCursor::new(split_values)), 0))
            }
            PageEncoding::DeltaBinaryPacked(value_type) => {
                let delta = DeltaCursor::begin(values, value_type, levels, page_value_count)?;
                Ok((Self::DeltaBinaryPacked(delta), 0))
            }
            PageEncoding::DeltaLengthByteArray(delta_length_values) => {
                let cursor = DeltaLengthCursor::begin(
                    values,
                    delta_length_values,
                    levels,
                    page_value_count,
                )?;
                Ok((Self::DeltaLengthByteArray(cursor), 0))
            }
            PageEncoding::DeltaByteArray(delta_byte_array_values) => {
                delta_byte_array.begin(values, levels, page_value_count)?;
                Ok((Self::DeltaByteArray(delta_byte_array_values), 0))
            }
            PageEncoding::Alp(value_type) => {
                let alp = AlpCursor::begin(values, value_type, levels, page_value_count)?;
                Ok((Self::Alp(alp), 0))
            }
            PageEncoding::RleBoolean => {
                let (rle, prefix_size) = RleBooleanCursor::begin(values, levels, page_value_count)?;
                Ok((Self::RleBoolean(rle), prefix_size))
            }
        }
    }

    /// Checks, at a page's last row, that its rows read all of `values`, the values
    /// section of a page of `page_value_count` rows: each encoding holds its values to
    /// the section's end in its own way. Dictionary indices are not held to it.
    fn check_page_end(
        self,
        stored_form: StoredForm,
        values: &[u8],
        page_value_count: u32,
        delta_byte_array: &DeltaByteArrayState,
    ) -> Result<(), PageDecodeError> {
        match self {
            Self::Plain { cursor } => {
                check_plain_page_end(cursor, stored_form, values, page_value_count)
            }
            Self::Dictionary { .. } => Ok(()),
            Self::ByteStreamSplit(split) => split.check_page_end(values, page_value_count),
            Self::DeltaBinaryPacked(delta) => delta.check_page_end(values, page_value_count),
            Self::DeltaLengthByteArray(delta_length) => {
                delta_length.check_page_end(values, page_value_count)
            }
            Self::DeltaByteArray(_) => delta_byte_array.check_page_end(values, page_value_count),
            Self::Alp(alp) => alp.check_page_end(values, page_value_count),
            Self::RleBoolean(rle) => rle.check_page_end(values, page_value_count),
        }
    }
}

/// The reader's buffers a data page's values are decoded with, beside the page's own
/// state: what outlives the page.
pub(super) struct ValuesBuffers<'a> {
    /// A dictionary-encoded page's entries.
    pub(super) dictionary: &'a DictionaryBuffer,
    /// A `DELTA_BYTE_ARRAY` page's decoder and the value before its next.
    pub(super) delta_byte_array: &'a mut DeltaByteArrayState,
}

/// The rows of the page a step decodes from.
#[derive(Debug, Clone, Copy)]
pub(super) struct PageRows {
    /// Rows in the page.
    pub(super) count: u32,
    /// Rows not yet read or skipped, the step's included.
    pub(super) left: u32,
}

/// A data page whose checksum is verified, levels classified, and bytes ready to decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ReadyPage {
    /// Whether the page was decompressed into the reader's scratch. Otherwise it is read
    /// where it is stored, in the caller's bytes.
    in_scratch: bool,
    layout: PageLayout,
    levels: PageLevels,
    values: ValuesState,
}

impl ReadyPage {
    /// A ready PLAIN page, none of it read yet.
    const fn plain(in_scratch: bool, layout: PageLayout, levels: PageLevels) -> Self {
        Self {
            in_scratch,
            layout,
            levels,
            values: ValuesState::Plain { cursor: 0 },
        }
    }

    /// A ready page of `page_value_count` rows over `buf`, its decompressed body.
    pub(super) fn new(
        in_scratch: bool,
        mut layout: PageLayout,
        levels: PageLevels,
        encoding: PageEncoding,
        buf: &[u8],
        page_value_count: u32,
        delta_byte_array: &mut DeltaByteArrayState,
    ) -> Result<Self, PageDecodeError> {
        let (values, prefix_size) = ValuesState::begin(
            encoding,
            layout.slices(buf).1,
            &levels,
            page_value_count,
            delta_byte_array,
        )?;
        layout.values_start += prefix_size;
        Ok(Self {
            in_scratch,
            layout,
            levels,
            values,
        })
    }

    /// Decodes `target.row_count` rows from `buf` into `target`, fewer only when byte
    /// arrays fill its values.
    fn decode_rows(
        &mut self,
        buf: &[u8],
        decode: Decode,
        stored_form: StoredForm,
        mut target: Target<'_>,
        buffers: &mut ValuesBuffers<'_>,
        page: PageRows,
    ) -> Result<Step, PageDecodeError> {
        let (levels, values) = self.layout.slices(buf);
        let row_count = target.row_count;
        let levels_before = self.levels;
        let row_validity = decode_levels(
            &mut self.levels,
            levels,
            target.validity.take(),
            target.bit_offset,
            row_count,
        )?;
        let step = decode_step_values(
            &mut self.values,
            values,
            decode,
            row_validity,
            target,
            buffers,
            page,
        )?;
        if step.rows < row_count {
            // Byte arrays filled the values buffer: the levels go back to the row that
            // did not fit, where the next read resumes.
            self.levels = levels_before;
            let valid_before = skip_levels(&mut self.levels, levels, step.rows)?;
            debug_assert_eq!(valid_before, step.valid);
        }
        // The page's last row ends its values: bytes or delta values left over are an
        // error, and for split values, levels that disagree with the streams' length. This
        // is the one place that is checked, for every stored form and encoding.
        if step.rows == page.left {
            self.values.check_page_end(
                stored_form,
                values,
                page.count,
                buffers.delta_byte_array,
            )?;
        }
        Ok(step)
    }

    /// Passes over `count` rows, fewer than the page has left, advancing the levels and
    /// values cursors without writing anything.
    fn skip_rows(
        &mut self,
        buf: &[u8],
        count: u32,
        stored_form: StoredForm,
        page_value_count: u32,
        delta_byte_array: &mut DeltaByteArrayState,
    ) -> Result<(), PageDecodeError> {
        let (levels, values) = self.layout.slices(buf);
        let values_size = self.layout.values_bytes();
        let valid = skip_levels(&mut self.levels, levels, count)?;
        match (&mut self.values, stored_form) {
            (ValuesState::Plain { cursor }, StoredForm::Fixed(value_width)) => {
                advance_plain_fixed_values(cursor, values, valid, value_width, page_value_count)?;
            }
            (ValuesState::Plain { cursor }, StoredForm::Bits) => {
                advance_plain_bits(cursor, values, valid, page_value_count)?;
            }
            (ValuesState::Plain { cursor }, StoredForm::ByteArray) => {
                let skipped = skip_plain_byte_arrays(&values[*cursor as usize..], valid).map_err(
                    |ByteArrayTruncated| truncated_byte_arrays(page_value_count, values_size),
                )?;
                *cursor += u32::try_from(skipped).unwrap_or(values_size - *cursor);
            }
            (ValuesState::Dictionary { rle, .. }, _) => rle.skip(values, valid)?,
            (ValuesState::ByteStreamSplit(split), _) => {
                split.skip(values, valid, page_value_count)?;
            }
            (ValuesState::DeltaBinaryPacked(delta), _) => delta.skip(values, valid)?,
            (ValuesState::DeltaLengthByteArray(delta_length), _) => {
                delta_length.skip(values, valid)?;
            }
            (ValuesState::DeltaByteArray(delta_byte_array_values), _) => {
                delta_byte_array.skip(values, *delta_byte_array_values, valid)?;
            }
            (ValuesState::Alp(alp), _) => alp.skip(values, valid)?,
            (ValuesState::RleBoolean(rle), _) => rle.skip(values, valid)?,
        }
        Ok(())
    }
}

/// Decodes the values of one step's rows, whose validity is `row_validity`, from
/// `values`, the page's values section, into `target`: the one `match` a step on how the
/// page encodes its values. What each encoding writes was settled when the page's header
/// was parsed, against the chunk's values, so no arm here can be handed values it does
/// not hold.
fn decode_step_values(
    values_state: &mut ValuesState,
    values: &[u8],
    decode: Decode,
    row_validity: RowValidity<'_>,
    target: Target<'_>,
    buffers: &mut ValuesBuffers<'_>,
    page: PageRows,
) -> Result<Step, PageDecodeError> {
    // Only a dictionary-encoded page is read as codes: the reader's `page_begin` turns
    // away every other data page of a chunk read as them.
    debug_assert!(decode.codes.is_none() || matches!(values_state, ValuesState::Dictionary { .. }));
    match values_state {
        ValuesState::Plain { cursor } => {
            decode_plain_step(cursor, values, decode.values, row_validity, target, page)
        }
        ValuesState::Dictionary {
            rle,
            values: dictionary_values,
        } => {
            let output = DictionaryOutput::new(*dictionary_values, decode.codes);
            let dictionary = buffers.dictionary;
            decode_dictionary_step(rle, values, dictionary, output, row_validity, target)
        }
        ValuesState::ByteStreamSplit(split) => {
            split.decode_step(values, row_validity, target, page.count)
        }
        ValuesState::DeltaBinaryPacked(delta) => delta.decode_step(values, row_validity, target),
        ValuesState::DeltaLengthByteArray(delta_length) => {
            delta_length.decode_step(values, row_validity, target)
        }
        ValuesState::DeltaByteArray(delta_byte_array_values) => buffers
            .delta_byte_array
            .decode_step(values, *delta_byte_array_values, row_validity, target),
        ValuesState::Alp(alp) => alp.decode_step(values, row_validity, target),
        ValuesState::RleBoolean(rle) => rle.decode_step(values, row_validity, target),
    }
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
pub(super) fn decode_byte_array_rows(
    row_validity: RowValidity<'_>,
    target: Target<'_>,
    validate_utf8: bool,
    decode_dense: impl FnOnce(ByteArrayOutput<'_>) -> Result<DenseByteArrays, PageDecodeError>,
) -> Result<Step, PageDecodeError> {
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
            return Err(PageDecodeError::InvalidUtf8);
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

/// A non-empty data page being read or skipped.
///
/// The reader updates its active page in place, batch after batch. The ready state is
/// an `Option` beside the header's facts, not a variant replacing them, so the read loop
/// can prepare a page and keep a reference to it without copying the page out of the
/// reader and back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ActivePage {
    /// Rows in the page (`> 0`).
    value_count: u32,
    /// Rows not yet read or skipped (`1..=value_count` between calls).
    value_count_left: u32,
    /// Rows skipped that `ready`'s cursors have not been moved past yet.
    ///
    /// A skip only counts. The page is prepared, and its cursors catch up, when a read
    /// next needs it, so a page that is skipped through in pieces is never fetched,
    /// checksummed, or decompressed.
    skip_pending: u32,
    /// What the page header says about the body.
    pending: PendingPage,
    /// `None` until a read needs the body: then it is fetched, checksummed, and prepared
    /// once.
    ready: Option<ReadyPage>,
}

// The reader starts one of these a page, in place: its size is the cost of that. The
// largest values state is a `DELTA_LENGTH_BYTE_ARRAY` section's decoder, a delta stream's
// and the offset of its next value, which took it from 176 bytes to 184. A
// `DELTA_BYTE_ARRAY` section's two streams would take it past 240, so that decoder is the
// reader's (`DeltaByteArrayState`).
const _: () = assert!(size_of::<ActivePage>() <= 184);

impl ActivePage {
    /// A page of `value_count` rows, none read yet. Only a dictionary page may have none.
    pub(super) const fn new(value_count: u32, pending: PendingPage) -> Self {
        // A required PLAIN page with nothing to verify or decompress is its values as
        // stored, so it starts ready without a call to prepare it (measured at 12–17% of
        // `int32_small_pages` reads; `docs/perf/column-read.md`).
        let is_stored_values = matches!(pending.format, PageFormat::Required)
            && matches!(pending.encoding, PageEncoding::Plain)
            && pending.codec.is_none()
            && pending.body.crc.is_none();
        let ready = if is_stored_values {
            let layout = PageLayout {
                levels_start: 0,
                values_start: 0,
                values_end: pending.body.size,
            };
            Some(ReadyPage::plain(false, layout, PageLevels::AllValid))
        } else {
            None
        };
        Self {
            value_count,
            value_count_left: value_count,
            skip_pending: 0,
            pending,
            ready,
        }
    }

    /// Rows in the page.
    pub(super) const fn value_count(&self) -> u32 {
        self.value_count
    }

    /// What the page header says about the body.
    pub(super) const fn pending(&self) -> PendingPage {
        self.pending
    }

    /// Rows not yet read or skipped.
    pub(super) const fn rows_left(&self) -> u32 {
        self.value_count_left
    }

    /// Passes over `count` rows (`<= rows_left`) without touching the page's body.
    pub(super) const fn skip(&mut self, count: u32) {
        debug_assert!(count <= self.value_count_left);
        self.value_count_left -= count;
        self.skip_pending += count;
    }

    /// Prepares the page ahead of its first read: its body fetched, checksummed, and
    /// decompressed, so that what its header claims is proven before a caller sizes
    /// anything by it.
    ///
    /// Returns `Ok(Some(stop))` when `bytes` does not hold the page's body.
    pub(super) fn prepare(
        &mut self,
        bytes: ChunkBytes<'_>,
        context: &mut PrepareContext<'_>,
    ) -> Result<Option<Stopped>, ReadError> {
        if self.ready.is_some() {
            return Ok(None);
        }
        match self
            .pending
            .prepare(bytes, self.value_count, context, None)?
        {
            Prepared::Ready(ready) => self.ready = Some(ready),
            // Only a page handed a target to decompress into is written, and this one is
            // handed none: it stays unprepared, and its first read prepares it.
            Prepared::Written => {}
            Prepared::Missing(stop) => return Ok(Some(stop)),
        }
        Ok(None)
    }

    /// Decodes `target.row_count` rows (`1..=rows_left`) into `target`, preparing the page
    /// first if no read has needed it yet. Fewer rows are decoded only when byte arrays
    /// fill the target's values.
    ///
    /// Returns `Ok(Err(stop))` when `bytes` does not hold the page's body.
    pub(super) fn read(
        &mut self,
        bytes: ChunkBytes<'_>,
        context: &mut PrepareContext<'_>,
        decode: Decode,
        mut target: Target<'_>,
        dictionary: &DictionaryBuffer,
    ) -> Result<Result<Step, Stopped>, ReadError> {
        debug_assert!(target.row_count > 0);
        debug_assert!(target.row_count <= self.value_count_left);
        let page_offset = self.pending.body.page_offset;
        let ready = if let Some(ready) = &mut self.ready {
            ready
        } else {
            // A fixed-width batch that takes the page whole can be decompressed into, when
            // its rows are the stored values as they are.
            let is_stored_values =
                decode.codes.is_none() && matches!(decode.values, ValuesDecode::Fixed(_));
            let is_whole_page = target.row_count == self.value_count && is_stored_values;
            let direct = is_whole_page.then_some(&mut target);
            match self
                .pending
                .prepare(bytes, self.value_count, context, direct)?
            {
                Prepared::Ready(ready) => self.ready.insert(ready),
                Prepared::Written => {
                    self.value_count_left = 0;
                    return Ok(Ok(Step {
                        rows: self.value_count,
                        valid: self.value_count,
                        bytes_written: target.values.len(),
                        output_full_needed: None,
                    }));
                }
                Prepared::Missing(stop) => return Ok(Err(stop)),
            }
        };
        let buf = if ready.in_scratch {
            context.scratch.as_slice()
        } else {
            match self.pending.body.fetch(bytes) {
                Some(body) => body,
                None => return Ok(Err(self.pending.body.missing_bytes())),
            }
        };
        if self.skip_pending > 0 {
            ready
                .skip_rows(
                    buf,
                    self.skip_pending,
                    context.stored_form,
                    self.value_count,
                    context.delta_byte_array,
                )
                .map_err(|err| err.into_read_error(page_offset))?;
            self.skip_pending = 0;
        }
        let page = PageRows {
            count: self.value_count,
            left: self.value_count_left,
        };
        let mut buffers = ValuesBuffers {
            dictionary,
            delta_byte_array: context.delta_byte_array,
        };
        let step = ready
            .decode_rows(buf, decode, context.stored_form, target, &mut buffers, page)
            .map_err(|err| err.into_read_error(page_offset))?;
        self.value_count_left -= step.rows;
        Ok(Ok(step))
    }
}
