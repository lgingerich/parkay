//! Per-page encoding cursors wiring Layer 2 wire decoders (`crate::encoding`) to Layer 3
//! Arrow-layout output buffers (`Target`, `RowValidity`, `Step`).
//!
//! Each cursor owns the per-page position/decoder state for one Parquet value encoding,
//! validates page header counts and page-end byte consumption against `PageValues` and
//! `page_value_count`, and delegates dense wire decoding to `crate::encoding::*` while
//! delegating nullable staging, spreading, Arrow offsets, UTF-8 validation, and value
//! conversions to sibling modules in `column::layout`.

use std::convert::Infallible;
use std::ops::Range;

use super::blocks::{decode_nullable_bit_blocks, decode_nullable_fixed_blocks};
use super::byte_array::{
    ByteArrayOutput, decode_byte_array_rows, decode_delta_byte_arrays,
    decode_delta_length_byte_arrays, decode_plain_byte_arrays,
};
use super::convert::{
    convert_split_decimals, decode_converted_rows, decode_delta_byte_array_decimals_128,
    decode_delta_byte_array_decimals_256, decode_delta_length_decimals_128,
    decode_delta_length_decimals_256, decode_plain_converted_rows,
};
use super::{
    DecimalWidth, DenseByteArrays, PageRows, PageValues, RowValidity, Step, StoredForm, Target,
    ValuesDecode, check_delta_header_value_count, check_header_value_count, check_values_read,
    truncated_byte_arrays, values_size_error,
};
use crate::encoding::alp::{AlpDecoder, AlpValueType};
use crate::encoding::byte_stream_split::{
    decode_byte_stream_split, decode_byte_stream_split_width, spread_byte_stream_split_width,
};
use crate::encoding::delta_binary_packed::{DeltaDecoder, DeltaValueType};
use crate::encoding::delta_byte_array::DeltaByteArrayDecoder;
use crate::encoding::delta_length_byte_array::DeltaLengthByteArrayDecoder;
use crate::encoding::plain::{plain_bits_start, plain_fixed_range};
use crate::encoding::rle::BitRleDecoder;
use crate::encoding::{ByteArrayTruncated, DeltaValuesError, ValueWidth};
use crate::errors::{AlpError, DecodeError, DeltaError, RleError};
use crate::primitives::{
    Bits, BitsMut, copy_bits, spread_bits, spread_values, spread_values_width,
    spread_values_width_in_place,
};

// ---------------------------------------------------------------------------
// PLAIN
// ---------------------------------------------------------------------------

/// Decodes one step's PLAIN rows from `values`, the page's values section, into `target`:
/// the one `match` a PLAIN step on what the chunk's values are.
#[inline]
pub(in crate::column) fn decode_plain_step(
    cursor: &mut u32,
    values: &[u8],
    decode: ValuesDecode,
    row_validity: RowValidity<'_>,
    target: Target<'_>,
    page: PageRows,
) -> Result<Step, DecodeError> {
    let row_count = target.row_count;
    let valid_count = row_validity.valid_count(row_count);
    match decode {
        ValuesDecode::Fixed(value_width) => {
            let dst = target.values;
            let page_value_count = page.count;
            decode_plain_fixed_rows(
                cursor,
                values,
                value_width,
                row_validity,
                dst,
                page_value_count,
                row_count,
            )?;
            Ok(Step::whole(row_count, valid_count, dst.len()))
        }
        ValuesDecode::Converted(conversion) => {
            let dst = target.values;
            decode_plain_converted_rows(cursor, values, conversion, row_validity, dst, page.count)?;
            Ok(Step::whole(row_count, valid_count, dst.len()))
        }
        ValuesDecode::Bits => {
            let dst = BitsMut {
                bytes: target.values,
                bit_offset: target.bit_offset,
            };
            decode_plain_bit_rows(cursor, values, row_validity, dst, page.count, row_count)?;
            // A bitmap is handed whole to every step, so a step moves no values start.
            Ok(Step::whole(row_count, valid_count, 0))
        }
        ValuesDecode::ByteArray { validate_utf8 } => {
            decode_byte_array_rows(row_validity, target, validate_utf8, |output| {
                decode_plain_dense_byte_arrays(cursor, values, output, row_validity, page)
            })
        }
    }
}

/// Checks, at a page's last row, that its rows read every byte of `values`, the PLAIN
/// values section of a page of `page_value_count` rows whose values are stored as
/// `stored_form`.
pub(in crate::column) fn check_plain_page_end(
    cursor: u32,
    stored_form: StoredForm,
    values: &[u8],
    page_value_count: u32,
) -> Result<(), DecodeError> {
    check_values_read(
        stored_form.plain_size_read(cursor),
        values,
        page_value_count,
    )
}

/// Decodes one step's PLAIN fixed-width rows from `values`, the page's dense values, into
/// `dst`, which holds exactly the step's `row_count` rows as they are stored: a copy when
/// the rows have no nulls, a spread over the null rows otherwise.
///
/// The row count is passed rather than found from `dst`: with a width known only at run
/// time that would be a division every step.
fn decode_plain_fixed_rows(
    cursor: &mut u32,
    values: &[u8],
    value_width: ValueWidth,
    row_validity: RowValidity<'_>,
    dst: &mut [u8],
    page_value_count: u32,
    row_count: u32,
) -> Result<(), DecodeError> {
    debug_assert_eq!(dst.len(), row_count as usize * value_width.bytes_usize());
    let valid_count = row_validity.valid_count(row_count);
    let dense_range =
        advance_plain_fixed_values(cursor, values, valid_count, value_width, page_value_count)?;
    let dense = &values[dense_range];
    match row_validity {
        RowValidity::AllValid => dst.copy_from_slice(dense),
        RowValidity::AllNull => {}
        // The widths of `INT32`/`FLOAT`, `INT64`/`DOUBLE`, float16, and UUIDs take the
        // branch-free 8-row table; every other width copies runs of valid rows.
        RowValidity::Mixed(window) => match value_width.bytes() {
            2 => spread_values::<2>(dense, window, dst),
            4 => spread_values::<4>(dense, window, dst),
            8 => spread_values::<8>(dense, window, dst),
            16 => spread_values::<16>(dense, window, dst),
            _ => spread_values_width(dense, window, dst, value_width.bytes_usize()),
        },
    }
    Ok(())
}

/// Decodes one step's PLAIN `BOOLEAN` rows from `values`, the page's dense bits, into
/// `dst`, the bitmap from the step's first row: a shifted copy when the rows have no
/// nulls, a bit-level deposit over the null rows otherwise.
///
/// A row that is null is left alone when the whole step is, and gets a `0` bit when the
/// deposit writes it, for free.
fn decode_plain_bit_rows(
    cursor: &mut u32,
    values: &[u8],
    row_validity: RowValidity<'_>,
    dst: BitsMut<'_>,
    page_value_count: u32,
    row_count: u32,
) -> Result<(), DecodeError> {
    let valid_count = row_validity.valid_count(row_count);
    let dense_bit_offset = advance_plain_bits(cursor, values, valid_count, page_value_count)?;
    let dense = Bits {
        bytes: values,
        bit_offset: dense_bit_offset,
    };
    match row_validity {
        RowValidity::AllValid => copy_bits(dense, dst, row_count as usize),
        RowValidity::AllNull => {}
        RowValidity::Mixed(window) => spread_bits(dense, window, dst, row_count as usize),
    }
    Ok(())
}

/// Decodes dense PLAIN byte arrays from `values`, the page's values section, at `cursor`,
/// into `output`, one for each of its offsets, stopping at the first value that does not
/// fit in `output.values`.
fn decode_plain_dense_byte_arrays(
    cursor: &mut u32,
    values: &[u8],
    output: ByteArrayOutput<'_>,
    row_validity: RowValidity<'_>,
    page: PageRows,
) -> Result<DenseByteArrays, DecodeError> {
    let valid_count = u32::try_from(output.offsets.len() / 4).unwrap_or(u32::MAX);
    let values_size = u32::try_from(values.len()).unwrap_or(u32::MAX);
    let decoded = decode_plain_byte_arrays(&values[*cursor as usize..], output)
        .map_err(|ByteArrayTruncated| truncated_byte_arrays(page.count, values_size))?;
    *cursor += decoded.src_consumed;
    // The values still to come in the page, as far as this step knows: the hint for a
    // full buffer takes their length prefixes off the bytes left.
    let values_left_min = match row_validity {
        RowValidity::AllValid => page.left,
        RowValidity::AllNull | RowValidity::Mixed(_) => valid_count,
    };
    DenseByteArrays::new(decoded, || {
        let value_size_left = (values_size - *cursor)
            .saturating_sub((values_left_min - decoded.rows).saturating_mul(4));
        Ok(u64::from(value_size_left))
    })
}

/// Advances `cursor` past `valid` one-bit values and returns the bit of `values`, the
/// page's dense bits, that the first of them is at.
#[inline]
pub(in crate::column) fn advance_plain_bits(
    cursor: &mut u32,
    values: &[u8],
    valid: u32,
    page_value_count: u32,
) -> Result<usize, DecodeError> {
    plain_bits_start(cursor, values, valid)
        .map_err(|size| values_size_error(page_value_count, size, values))
}

/// Advances `cursor` past `valid` fixed-width values and returns the bytes they take in
/// `values`, the page's dense values.
#[inline]
pub(in crate::column) fn advance_plain_fixed_values(
    cursor: &mut u32,
    values: &[u8],
    valid: u32,
    value_width: ValueWidth,
    page_value_count: u32,
) -> Result<Range<usize>, DecodeError> {
    plain_fixed_range(cursor, values, valid, value_width)
        .map_err(|end| values_size_error(page_value_count, end, values))
}

// ---------------------------------------------------------------------------
// BYTE_STREAM_SPLIT
// ---------------------------------------------------------------------------

/// What a read writes for a `BYTE_STREAM_SPLIT` page's values, settled from the chunk's
/// values when the page's header is parsed: only fixed-width values are stored split.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::column) enum SplitValues {
    /// Values of this width, written as they are stored.
    AsStored(ValueWidth),
    /// Decimals in a `FIXED_LEN_BYTE_ARRAY` of `stored_width` bytes, converted to a
    /// little-endian integer of `output` bytes.
    Decimal {
        stored_width: ValueWidth,
        output: DecimalWidth,
    },
}

impl SplitValues {
    /// The width of each value as stored, which is the count of streams.
    const fn stored_width(self) -> ValueWidth {
        match self {
            Self::AsStored(stored_width) | Self::Decimal { stored_width, .. } => stored_width,
        }
    }
}

/// Where a `BYTE_STREAM_SPLIT` page's reads are in its values: the dense values consumed.
///
/// The values section is one stream per byte of a value, each `values_size /
/// stored_width` bytes, a whole number the page's size checks proved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::column) struct SplitCursor {
    /// Dense values read or skipped.
    cursor: u32,
    values: SplitValues,
}

impl SplitCursor {
    /// A cursor at the first of a page's `values`.
    pub(in crate::column) const fn new(values: SplitValues) -> Self {
        Self { cursor: 0, values }
    }

    /// Passes over `valid_count` values of `streams`, the values section of a page of
    /// `page_value_count` rows: a cursor advance, checked as a PLAIN one is.
    pub(in crate::column) fn skip(
        &mut self,
        streams: &[u8],
        valid_count: u32,
        page_value_count: u32,
    ) -> Result<(), DecodeError> {
        let stored_width = self.values.stored_width();
        let cursor = &mut self.cursor;
        advance_plain_fixed_values(cursor, streams, valid_count, stored_width, page_value_count)?;
        Ok(())
    }

    /// Checks, at the page's last row, that its rows read every value of `streams`, the
    /// values section of a page of `page_value_count` rows. A mixed page's streams gave
    /// its count of values before its levels were read, so this is where levels that
    /// disagree with them are found.
    // Note: until then such a page's rows are read from streams of the wrong length, each
    // value from the wrong bytes, and the error never comes if the page's last rows are
    // skipped. Only a malformed page does this. Finding it at once would take a count of
    // the page's valid rows when it is prepared, a pass over its levels that every
    // well-formed page would pay for.
    pub(in crate::column) fn check_page_end(
        self,
        streams: &[u8],
        page_value_count: u32,
    ) -> Result<(), DecodeError> {
        let size_read = u64::from(self.cursor) * u64::from(self.values.stored_width().bytes());
        if size_read != streams.len() as u64 {
            return Err(values_size_error(page_value_count, size_read, streams));
        }
        Ok(())
    }

    /// Decodes one step's rows from `streams`, the values section of a page of
    /// `page_value_count` rows, into `target`, and moves past the step's values.
    pub(in crate::column) fn decode_step(
        &mut self,
        streams: &[u8],
        row_validity: RowValidity<'_>,
        target: Target<'_>,
        page_value_count: u32,
    ) -> Result<Step, DecodeError> {
        let row_count = target.row_count;
        let valid_count = row_validity.valid_count(row_count);
        let dst = target.values;
        let cursor = &mut self.cursor;
        match self.values {
            SplitValues::AsStored(value_width) => {
                let start = *cursor as usize;
                // Checks that the step's values are in the streams, so the kernels'
                // checks hold.
                advance_plain_fixed_values(
                    cursor,
                    streams,
                    valid_count,
                    value_width,
                    page_value_count,
                )?;
                decode_split_rows(streams, start, value_width, row_validity, dst);
            }
            SplitValues::Decimal {
                stored_width,
                output,
            } => {
                decode_converted_rows(output.value_width(), row_validity, dst, |dense| {
                    // The output widths are 16 and 32 bytes: a shift, not a division.
                    let count = dense.len() >> output.value_width().bytes().trailing_zeros();
                    let start = *cursor as usize;
                    let count = u32::try_from(count).unwrap_or(u32::MAX);
                    advance_plain_fixed_values(
                        cursor,
                        streams,
                        count,
                        stored_width,
                        page_value_count,
                    )?;
                    convert_split_decimals(streams, stored_width, start, output, dense);
                    Ok(())
                })?;
            }
        }
        Ok(Step::whole(row_count, valid_count, dst.len()))
    }
}

/// Decodes one step's rows from value `start` of `streams` into `dst`, which holds exactly
/// the step's rows of `value_width` bytes as they are stored. The caller checked that the
/// step's values are in the streams.
fn decode_split_rows(
    streams: &[u8],
    start: usize,
    value_width: ValueWidth,
    row_validity: RowValidity<'_>,
    dst: &mut [u8],
) {
    let width = value_width.bytes_usize();
    match width {
        2 => decode_split_const_width::<2>(streams, start, row_validity, dst),
        4 => decode_split_const_width::<4>(streams, start, row_validity, dst),
        8 => decode_split_const_width::<8>(streams, start, row_validity, dst),
        16 => decode_split_const_width::<16>(streams, start, row_validity, dst),
        _ => match row_validity {
            RowValidity::AllValid => decode_byte_stream_split_width(streams, width, start, dst),
            RowValidity::AllNull => {}
            RowValidity::Mixed(window) => {
                spread_byte_stream_split_width(streams, width, start, window, dst);
            }
        },
    }
}

/// Decodes `W`-byte `BYTE_STREAM_SPLIT` rows via [`decode_nullable_fixed_blocks`].
#[inline]
fn decode_split_const_width<const W: usize>(
    streams: &[u8],
    start: usize,
    row_validity: RowValidity<'_>,
    dst: &mut [u8],
) {
    let mut next = start;
    let decoded = decode_nullable_fixed_blocks::<W, Infallible>(row_validity, dst, |dense| {
        let (values, rest) = dense.as_chunks_mut::<W>();
        debug_assert_eq!(rest.len(), 0);
        decode_byte_stream_split::<W>(streams, next, values);
        next += values.len();
        Ok(())
    });
    match decoded {
        Ok(()) => {}
        Err(never) => match never {},
    }
}

// ---------------------------------------------------------------------------
// DELTA_BINARY_PACKED
// ---------------------------------------------------------------------------

/// Where a `DELTA_BINARY_PACKED` page's reads are in its values section: the stream's
/// decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::column) struct DeltaCursor {
    decoder: DeltaDecoder,
}

impl DeltaCursor {
    /// A cursor at the first value of `stream`, the values section of a page of
    /// `page_value_count` rows holding `page_values`, whose header is checked here, and its
    /// value count against what the levels tell of the page's values.
    ///
    /// The stream of a page of nothing but nulls holds no values, and may be empty.
    pub(in crate::column) fn begin(
        stream: &[u8],
        value_type: DeltaValueType,
        page_values: PageValues,
        page_value_count: u32,
    ) -> Result<Self, DecodeError> {
        let decoder = DeltaDecoder::new(stream, value_type)?;
        check_delta_header_value_count(&decoder, page_values, page_value_count)?;
        Ok(Self { decoder })
    }

    /// Passes over `valid_count` values of `stream`, the page's values section.
    pub(in crate::column) fn skip(
        &mut self,
        stream: &[u8],
        valid_count: u32,
    ) -> Result<(), DecodeError> {
        self.decoder.skip(stream, valid_count)?;
        Ok(())
    }

    /// Checks, at the page's last row, that its rows read every value of `stream`, the
    /// values section of a page of `page_value_count` rows, and that no bytes follow the
    /// stream's last miniblock.
    ///
    /// A stream whose last miniblock is cut short at the section's end is accepted, as
    /// arrow-rs and Arrow C++ accept it, once every value's bits were found in it.
    pub(in crate::column) fn check_page_end(
        self,
        stream: &[u8],
        page_value_count: u32,
    ) -> Result<(), DecodeError> {
        self.decoder.check_values_read()?;
        let size_read = self.decoder.size_read();
        if size_read < stream.len() as u64 {
            return Err(values_size_error(page_value_count, size_read, stream));
        }
        Ok(())
    }

    /// Decodes one step's rows from `stream`, the page's values section, into `target`,
    /// whose values hold exactly the step's rows as they are stored, and moves past the
    /// step's values.
    pub(in crate::column) fn decode_step(
        &mut self,
        stream: &[u8],
        row_validity: RowValidity<'_>,
        target: Target<'_>,
    ) -> Result<Step, DecodeError> {
        let row_count = target.row_count;
        let dst = target.values;
        debug_assert_eq!(
            dst.len(),
            row_count as usize * self.decoder.value_type().value_size()
        );
        match self.decoder.value_type() {
            DeltaValueType::Int32 => {
                decode_nullable_fixed_blocks::<4, DeltaError>(row_validity, dst, |dense| {
                    self.decoder.decode(stream, dense)
                })?;
            }
            DeltaValueType::Int64 => {
                decode_nullable_fixed_blocks::<8, DeltaError>(row_validity, dst, |dense| {
                    self.decoder.decode(stream, dense)
                })?;
            }
        }
        let valid_count = row_validity.valid_count(row_count);
        Ok(Step::whole(row_count, valid_count, dst.len()))
    }
}

// ---------------------------------------------------------------------------
// DELTA_LENGTH_BYTE_ARRAY
// ---------------------------------------------------------------------------

/// What a `DELTA_LENGTH_BYTE_ARRAY` page decodes to, settled when its header is parsed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::column) enum DeltaLengthValues {
    /// Variable-width byte arrays (Arrow `Binary` or `Utf8`).
    ByteArray { validate_utf8: bool },
    /// Big-endian two's-complement decimals in a `BYTE_ARRAY`, converted to 16- or
    /// 32-byte little-endian integers.
    Decimal(DecimalWidth),
}

/// Where a `DELTA_LENGTH_BYTE_ARRAY` page's reads are in its values section, and what
/// they decode to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::column) struct DeltaLengthCursor {
    decoder: DeltaLengthByteArrayDecoder,
    values: DeltaLengthValues,
}

impl DeltaLengthCursor {
    /// A cursor at the first value of `section`, the values section of a page of
    /// `page_value_count` rows holding `page_values`, that decodes to `values`. The lengths
    /// header's value count is checked against what the levels tell of the page's values.
    ///
    /// The section of a page of nothing but nulls holds no values, and may be empty.
    pub(in crate::column) fn begin(
        section: &[u8],
        values: DeltaLengthValues,
        page_values: PageValues,
        page_value_count: u32,
    ) -> Result<Self, DecodeError> {
        let decoder = DeltaLengthByteArrayDecoder::new(section)?;
        check_delta_header_value_count(decoder.lengths(), page_values, page_value_count)?;
        Ok(Self { decoder, values })
    }

    /// Passes over `valid_count` values of `section` without reading their bytes.
    pub(in crate::column) fn skip(
        &mut self,
        section: &[u8],
        valid_count: u32,
    ) -> Result<(), DecodeError> {
        self.decoder.skip(section, valid_count)?;
        Ok(())
    }

    /// Checks, at the page's last row, that its rows read every length and every value
    /// byte of `section`, the values section of a page of `page_value_count` rows.
    pub(in crate::column) fn check_page_end(
        self,
        section: &[u8],
        page_value_count: u32,
    ) -> Result<(), DecodeError> {
        self.decoder.lengths().check_values_read()?;
        let size_read = u64::from(self.decoder.size_read());
        check_values_read(size_read, section, page_value_count)
    }

    /// Decodes one step's rows from `section` into `target`, and moves past their values.
    pub(in crate::column) fn decode_step(
        &mut self,
        section: &[u8],
        row_validity: RowValidity<'_>,
        target: Target<'_>,
    ) -> Result<Step, DecodeError> {
        match self.values {
            DeltaLengthValues::ByteArray { validate_utf8 } => {
                decode_byte_array_rows(row_validity, target, validate_utf8, |output| {
                    let decoded =
                        decode_delta_length_byte_arrays(&mut self.decoder, section, output)?;
                    // Every value's bytes are in the section, back to back.
                    DenseByteArrays::new(decoded, || Ok(self.decoder.value_size_left(section)))
                })
            }
            DeltaLengthValues::Decimal(output) => {
                let row_count = target.row_count;
                let dst = target.values;
                decode_converted_rows(
                    output.value_width(),
                    row_validity,
                    dst,
                    |dense| match output {
                        DecimalWidth::Sixteen => {
                            decode_delta_length_decimals_128(&mut self.decoder, section, dense)
                        }
                        DecimalWidth::ThirtyTwo => {
                            decode_delta_length_decimals_256(&mut self.decoder, section, dense)
                        }
                    },
                )?;
                let valid_count = row_validity.valid_count(row_count);
                Ok(Step::whole(row_count, valid_count, dst.len()))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// DELTA_BYTE_ARRAY
// ---------------------------------------------------------------------------

/// What a `DELTA_BYTE_ARRAY` page decodes to, settled when its header is parsed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::column) enum DeltaByteArrayValues {
    /// Variable-width byte arrays (Arrow `Binary` or `Utf8`).
    ByteArray { validate_utf8: bool },
    /// Fixed-width byte arrays (`FIXED_LEN_BYTE_ARRAY(W)`), written as stored.
    Fixed(ValueWidth),
    /// Big-endian two's-complement decimals in a `BYTE_ARRAY`, converted to 16- or
    /// 32-byte little-endian integers.
    DecimalFromByteArray(DecimalWidth),
    /// Big-endian two's-complement decimals in a `FIXED_LEN_BYTE_ARRAY(stored_width)`,
    /// converted to 16- or 32-byte little-endian integers.
    DecimalFromFixed {
        stored_width: ValueWidth,
        output: DecimalWidth,
    },
}

impl DeltaByteArrayValues {
    /// The width every value must have, or `None` for a `BYTE_ARRAY`'s.
    const fn fixed_width(self) -> Option<u32> {
        match self {
            Self::Fixed(width)
            | Self::DecimalFromFixed {
                stored_width: width,
                ..
            } => Some(width.bytes()),
            Self::ByteArray { .. } | Self::DecimalFromByteArray(_) => None,
        }
    }
}

/// The reader's state for its `DELTA_BYTE_ARRAY` pages: the decoder of the page it is in,
/// and the value before its next.
#[derive(Debug, Default)]
pub(in crate::column) struct DeltaByteArrayState {
    decoder: DeltaByteArrayDecoder,
    /// The last value read or skipped in the page, empty before its first. Reused from
    /// page to page, so it allocates only for a value longer than any before.
    previous: Vec<u8>,
}

impl DeltaByteArrayState {
    /// Starts a page at the first value of `section`, the values section of a page of
    /// `page_value_count` rows holding `page_values`. Both length headers' value counts are
    /// checked: against each other, and against what the levels tell of the page's
    /// values.
    ///
    /// The section of a page of nothing but nulls holds no values, and may be empty.
    pub(in crate::column) fn begin(
        &mut self,
        section: &[u8],
        page_values: PageValues,
        page_value_count: u32,
    ) -> Result<(), DecodeError> {
        let decoder = DeltaByteArrayDecoder::new(section)?;
        check_delta_header_value_count(decoder.prefix_lengths(), page_values, page_value_count)?;
        self.decoder = decoder;
        self.previous.clear();
        Ok(())
    }

    /// Passes over `valid_count` values of `section`, which decode to `values`, without
    /// writing them.
    pub(in crate::column) fn skip(
        &mut self,
        section: &[u8],
        values: DeltaByteArrayValues,
        valid_count: u32,
    ) -> Result<(), DecodeError> {
        let fixed_width = values.fixed_width();
        self.decoder
            .skip(section, &mut self.previous, fixed_width, valid_count)?;
        Ok(())
    }

    /// Checks, at the page's last row, that its rows read every length and every suffix
    /// byte of `section`, the values section of a page of `page_value_count` rows.
    pub(in crate::column) fn check_page_end(
        &self,
        section: &[u8],
        page_value_count: u32,
    ) -> Result<(), DecodeError> {
        // The suffix lengths are read with the prefix lengths, a value at a time, and
        // their counts are the same.
        self.decoder.prefix_lengths().check_values_read()?;
        let size_read = u64::from(self.decoder.size_read());
        check_values_read(size_read, section, page_value_count)
    }

    /// Decodes one step's rows from `section`, whose values decode to `values`, into
    /// `target`, and moves past their values.
    pub(in crate::column) fn decode_step(
        &mut self,
        section: &[u8],
        values: DeltaByteArrayValues,
        row_validity: RowValidity<'_>,
        target: Target<'_>,
    ) -> Result<Step, DecodeError> {
        match values {
            DeltaByteArrayValues::ByteArray { validate_utf8 } => {
                decode_byte_array_rows(row_validity, target, validate_utf8, |output| {
                    let decoded = decode_delta_byte_arrays(
                        &mut self.decoder,
                        section,
                        &mut self.previous,
                        output,
                    )?;
                    // A value's prefix is not among the bytes left in the section, so a
                    // full buffer decodes the prefix lengths left to say what the page
                    // needs.
                    DenseByteArrays::new(decoded, || Ok(self.decoder.value_size_left(section)?))
                })
            }
            DeltaByteArrayValues::Fixed(value_width) => {
                let row_count = target.row_count;
                let dst = target.values;
                self.decode_fixed_rows(section, value_width, row_validity, dst)?;
                let valid_count = row_validity.valid_count(row_count);
                Ok(Step::whole(row_count, valid_count, dst.len()))
            }
            DeltaByteArrayValues::DecimalFromByteArray(output) => {
                self.decode_decimal_step(section, output, None, row_validity, target)
            }
            DeltaByteArrayValues::DecimalFromFixed {
                stored_width,
                output,
            } => {
                let fixed_width = Some(stored_width.bytes());
                self.decode_decimal_step(section, output, fixed_width, row_validity, target)
            }
        }
    }

    /// Decodes one step of `FIXED_LEN_BYTE_ARRAY(value_width)` rows into `dst`. Rows with
    /// nulls have their values decoded at the tail of `dst`, then spread forward over the
    /// rows in place, a copy per run of valid rows; 16-byte rows (UUIDs, decimals) a block
    /// at a time onto the stack and spread a row at a time from a table. Spreading them in
    /// place, with the kernel's 16-byte blend also taken out, measured 56.5% slower on
    /// `flba16_delta_prefix_nullable_half` (`docs/perf/column-read.md`). No other width
    /// was measured.
    fn decode_fixed_rows(
        &mut self,
        section: &[u8],
        value_width: ValueWidth,
        row_validity: RowValidity<'_>,
        dst: &mut [u8],
    ) -> Result<(), DecodeError> {
        let width = value_width.bytes_usize();
        if width == 16 {
            decode_nullable_fixed_blocks::<16, DeltaValuesError>(row_validity, dst, |dense| {
                self.decoder
                    .decode_fixed(section, &mut self.previous, 16, dense)
            })?;
            return Ok(());
        }
        match row_validity {
            RowValidity::AllValid => {
                self.decoder
                    .decode_fixed(section, &mut self.previous, width, dst)?;
            }
            RowValidity::AllNull => {}
            RowValidity::Mixed(window) => {
                let dense_start = dst.len() - window.ones_count as usize * width;
                let dense = &mut dst[dense_start..];
                self.decoder
                    .decode_fixed(section, &mut self.previous, width, dense)?;
                spread_values_width_in_place(dst, window, width);
            }
        }
        Ok(())
    }

    /// Decodes one step of decimals, of a `BYTE_ARRAY` (`fixed_width` `None`) or a
    /// `FIXED_LEN_BYTE_ARRAY` of `fixed_width` bytes, into `target` as `output` integers.
    fn decode_decimal_step(
        &mut self,
        section: &[u8],
        output: DecimalWidth,
        fixed_width: Option<u32>,
        row_validity: RowValidity<'_>,
        target: Target<'_>,
    ) -> Result<Step, DecodeError> {
        let row_count = target.row_count;
        let dst = target.values;
        let previous = &mut self.previous;
        decode_converted_rows(
            output.value_width(),
            row_validity,
            dst,
            |dense| match output {
                DecimalWidth::Sixteen => decode_delta_byte_array_decimals_128(
                    &mut self.decoder,
                    section,
                    previous,
                    fixed_width,
                    dense,
                ),
                DecimalWidth::ThirtyTwo => decode_delta_byte_array_decimals_256(
                    &mut self.decoder,
                    section,
                    previous,
                    fixed_width,
                    dense,
                ),
            },
        )?;
        let valid_count = row_validity.valid_count(row_count);
        Ok(Step::whole(row_count, valid_count, dst.len()))
    }
}

// ---------------------------------------------------------------------------
// ALP
// ---------------------------------------------------------------------------

/// Where an `ALP` page's reads are in its values section: the section's decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::column) struct AlpCursor {
    decoder: AlpDecoder,
}

impl AlpCursor {
    /// A cursor at the first value of `stream`, the values section of a page of
    /// `page_value_count` rows holding `page_values`, whose header is checked here, and its
    /// element count against what the levels tell of the page's values.
    ///
    /// An all-null page holds no values and may store either an empty values section or
    /// the 7-byte header with `num_elements == 0`.
    pub(in crate::column) fn begin(
        stream: &[u8],
        value_type: AlpValueType,
        page_values: PageValues,
        page_value_count: u32,
    ) -> Result<Self, DecodeError> {
        let decoder = AlpDecoder::new(stream, value_type)?;
        check_header_value_count(
            decoder.value_count(),
            page_values,
            page_value_count,
            |value_count, read| DecodeError::Alp(AlpError::ValueCount { value_count, read }),
        )?;
        Ok(Self { decoder })
    }

    /// Passes over `valid_count` values of `stream`, the page's values section.
    pub(in crate::column) fn skip(
        &mut self,
        stream: &[u8],
        valid_count: u32,
    ) -> Result<(), DecodeError> {
        self.decoder.skip(stream, valid_count)?;
        Ok(())
    }

    /// Checks, at the page's last row, that its rows read every value of `stream`, the
    /// values section of a page of `page_value_count` rows, and that no bytes follow the
    /// section.
    pub(in crate::column) fn check_page_end(
        self,
        stream: &[u8],
        page_value_count: u32,
    ) -> Result<(), DecodeError> {
        self.decoder.check_values_read()?;
        let size_read = self.decoder.size_read();
        if size_read < stream.len() as u64 {
            return Err(values_size_error(page_value_count, size_read, stream));
        }
        Ok(())
    }

    /// Decodes one step's rows from `stream`, the page's values section, into `target`,
    /// whose values hold exactly the step's rows as little-endian floats, and moves past
    /// the step's values.
    pub(in crate::column) fn decode_step(
        &mut self,
        stream: &[u8],
        row_validity: RowValidity<'_>,
        target: Target<'_>,
    ) -> Result<Step, DecodeError> {
        let row_count = target.row_count;
        let dst = target.values;
        debug_assert_eq!(
            dst.len(),
            row_count as usize * self.decoder.value_type().value_size()
        );
        match self.decoder.value_type() {
            AlpValueType::Float => {
                decode_nullable_fixed_blocks::<4, AlpError>(row_validity, dst, |dense| {
                    self.decoder.decode(stream, dense)
                })?;
            }
            AlpValueType::Double => {
                decode_nullable_fixed_blocks::<8, AlpError>(row_validity, dst, |dense| {
                    self.decoder.decode(stream, dense)
                })?;
            }
        }
        let valid_count = row_validity.valid_count(row_count);
        Ok(Step::whole(row_count, valid_count, dst.len()))
    }
}

// ---------------------------------------------------------------------------
// RLE BOOLEAN
// ---------------------------------------------------------------------------

/// Bytes of the length prefix ahead of an `RLE` `BOOLEAN` page's stream.
const RLE_BOOLEAN_LENGTH_PREFIX_SIZE: u32 = 4;

/// Where an `RLE` `BOOLEAN` page's reads are in its stream: the stream's decoder.
///
/// The stream carries no value count, so its end is held to its page at the page's last
/// row: the run holding the last value must end the stream, its own values left over
/// accepted. A bit-packed run is padded to a group of 8 by every writer (arrow-rs and
/// parquet-java), and a repeated run longer than the page needs is accepted alike, as
/// arrow-rs accepts it; any byte after that run is an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::column) struct RleBooleanCursor {
    decoder: BitRleDecoder,
}

impl RleBooleanCursor {
    /// A cursor at the first value of the stream in `values`, the values section of a
    /// page of `page_value_count` rows holding `page_values`, and the size of the length
    /// prefix ahead of the stream, which is checked here.
    ///
    /// The length must be the rest of the section exactly: a writer gives the stream's
    /// length, and nothing follows it. A page of nothing but nulls holds no values, and
    /// its writer may store nothing at all (no prefix) or an empty stream; in nested
    /// columns a page with mixed definition levels all below `definition_level_max` also
    /// holds no values.
    pub(in crate::column) fn begin(
        values: &[u8],
        page_values: PageValues,
        page_value_count: u32,
    ) -> Result<(Self, u32), DecodeError> {
        let cursor = Self {
            decoder: BitRleDecoder::new(),
        };
        if values.is_empty() && matches!(page_values, PageValues::None | PageValues::SomeOrNone) {
            return Ok((cursor, 0));
        }
        let Some((length, stream)) = values.split_first_chunk::<4>() else {
            let expected = u64::from(RLE_BOOLEAN_LENGTH_PREFIX_SIZE);
            return Err(values_size_error(page_value_count, expected, values));
        };
        let length = u32::from_le_bytes(*length);
        if u64::from(length) != stream.len() as u64 {
            let expected = u64::from(length) + u64::from(RLE_BOOLEAN_LENGTH_PREFIX_SIZE);
            return Err(values_size_error(page_value_count, expected, values));
        }
        Ok((cursor, RLE_BOOLEAN_LENGTH_PREFIX_SIZE))
    }

    /// Passes over `valid_count` values of `stream`.
    pub(in crate::column) fn skip(
        &mut self,
        stream: &[u8],
        valid_count: u32,
    ) -> Result<(), DecodeError> {
        self.decoder.skip_bits(stream, valid_count)?;
        Ok(())
    }

    /// Checks, at the page's last row, that the run holding its last value ends `stream`,
    /// the stream of a page of `page_value_count` rows.
    pub(in crate::column) fn check_page_end(
        self,
        stream: &[u8],
        page_value_count: u32,
    ) -> Result<(), DecodeError> {
        let size_read = self.decoder.size_read();
        if size_read != stream.len() as u64 {
            // The sizes are the section's, prefix included: a stream that was read has
            // one.
            let prefix = u64::from(RLE_BOOLEAN_LENGTH_PREFIX_SIZE);
            return Err(DecodeError::ValuesSize {
                values: page_value_count,
                expected: size_read + prefix,
                found: u32::try_from(stream.len() as u64 + prefix).unwrap_or(u32::MAX),
            });
        }
        Ok(())
    }

    /// Decodes one step's rows from `stream` into `target`, whose values are the bitmap
    /// through the step's last row, and moves past the step's values. A row that is null
    /// is left alone when the whole step is, and gets a `0` bit otherwise.
    pub(in crate::column) fn decode_step(
        &mut self,
        stream: &[u8],
        row_validity: RowValidity<'_>,
        target: Target<'_>,
    ) -> Result<Step, DecodeError> {
        let Target {
            values: bytes,
            bit_offset,
            row_count,
            ..
        } = target;
        let dst = BitsMut { bytes, bit_offset };
        decode_nullable_bit_blocks::<RleError>(row_validity, dst, row_count, |dense, count| {
            self.decoder
                .decode_bits(stream, dense.bytes, dense.bit_offset, count)?;
            Ok(())
        })?;
        // A bitmap is handed whole to every step, so a step moves no values start.
        Ok(Step::whole(
            row_count,
            row_validity.valid_count(row_count),
            0,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_length_prefix_is_the_rest_of_the_section() {
        let prefix_size = |values: &[u8], page_values: PageValues| {
            RleBooleanCursor::begin(values, page_values, 8).map(|(_, size)| size)
        };
        assert_eq!(prefix_size(&[2, 0, 0, 0, 16, 1], PageValues::All), Ok(4));
        let size_error = |expected, found| DecodeError::ValuesSize {
            values: 8,
            expected,
            found,
        };
        for (values, expected) in [
            (&[3_u8, 0, 0, 0, 16, 1][..], 7),
            (&[1, 0, 0, 0, 16, 1], 5),
            (&[0xFF, 0xFF, 0xFF, 0xFF, 16, 1], u64::from(u32::MAX) + 4),
            (&[2, 0, 0], 4),
            (&[], 4),
        ] {
            let found = u32::try_from(values.len()).unwrap();
            assert_eq!(
                prefix_size(values, PageValues::All),
                Err(size_error(expected, found)),
                "{values:?}"
            );
        }
        // A page of nulls (or mixed nested levels with zero valid values) may store no
        // stream, or an empty one.
        assert_eq!(prefix_size(&[], PageValues::None), Ok(0));
        assert_eq!(prefix_size(&[0, 0, 0, 0], PageValues::None), Ok(4));
        assert_eq!(prefix_size(&[], PageValues::SomeOrNone), Ok(0));
        // A flat page with mixed levels has values, so its prefix must be there.
        assert_eq!(prefix_size(&[], PageValues::Some), Err(size_error(4, 0)));
    }
}
