//! Converting dense Parquet values to Arrow's physical layout: `INT96` timestamps to
//! 8-byte nanoseconds since the Unix epoch, and big-endian two's-complement decimals to
//! little-endian integers of 16 or 32 bytes (Arrow's `Decimal128` and `Decimal256`).
//!
//! Each kernel converts every value of a borrowed slice into an output sized exactly for
//! them, with no branch on a value's bytes. A decimal is read with one fixed-size load
//! from its first byte and sign-extended with one arithmetic shift, whatever its stored
//! width: the bytes the load takes past the value are shifted out. Only the last values
//! of the input, where that load would pass its end, are copied into a stack word first,
//! so no input needs padding.
//!
//! Rows with nulls are converted a block at a time into the reader's reusable
//! `dense_staging` buffer and spread via [`super::blocks::decode_nullable_fixed_blocks`].
//! The dictionary of such a chunk is a PLAIN page read through here once, so its data
//! pages gather converted entries in [`super::dictionary`] and never come here.

use super::blocks::decode_nullable_fixed_blocks;
use super::{
    Conversion, DecimalWidth, NarrowIntWidth, SlotValidity, advance_plain_fixed_values,
    truncated_byte_arrays,
};
use crate::encoding::delta_byte_array::{
    DeltaByteArrayDecoder, LengthBlocks, check_fixed_size, check_pair,
};
use crate::encoding::delta_length_byte_array::DeltaLengthByteArrayDecoder;
use crate::encoding::plain::next_plain_value;
use crate::encoding::{
    ByteArrayTruncated, LENGTH_BLOCK_COUNT as DELTA_BYTE_ARRAY_LENGTH_BLOCK_COUNT, ValueWidth,
    WIDTH_FOUR, WIDTH_TWELVE,
};
use crate::errors::{DeltaByteArrayError, PageReadError};

/// Output byte width of a conversion: 1 or 2 bytes (narrowed `INT32`), 8 bytes (`INT96`
/// nanoseconds), or a decimal width (16 or 32 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConvertedWidth {
    Narrow(NarrowIntWidth),
    Eight,
    Decimal(DecimalWidth),
}

impl ConvertedWidth {
    const fn for_conversion(conversion: Conversion) -> Self {
        match conversion {
            Conversion::Int32ToNarrow(width) => Self::Narrow(width),
            Conversion::Int96ToNanoseconds => Self::Eight,
            Conversion::DecimalFromFixed { output, .. }
            | Conversion::DecimalFromByteArray { output } => Self::Decimal(output),
        }
    }
}

/// Decodes one dense block of `SIZE`-byte decimals using `convert`.
trait DenseDecimalDecode {
    fn decode_block<const SIZE: usize>(
        &mut self,
        dense: &mut [u8],
        convert: impl Fn(&[u8], usize, usize) -> [u8; SIZE],
    ) -> Result<(), PageReadError>;
}

/// Bytes of an `INT96` value: 8 of nanoseconds within the day, then 4 of Julian day.
const INT96_SIZE: usize = 12;

const _: () = assert!(WIDTH_TWELVE.bytes_usize() == INT96_SIZE);

/// The Julian day number of 1970-01-01, the Unix epoch.
const JULIAN_DAY_OF_UNIX_EPOCH: i64 = 2_440_588;

/// Nanoseconds in a day.
const NANOSECONDS_PER_DAY: i64 = 86_400 * 1_000_000_000;

/// Bytes of a decimal converted to Arrow's `Decimal128`.
const DECIMAL128_SIZE: usize = 16;

/// Bytes of a decimal converted to Arrow's `Decimal256`.
const DECIMAL256_SIZE: usize = 32;

/// `BYTE_STREAM_SPLIT` decimals converted per L1-resident output block directly in `dst`
/// (1 KiB for `Decimal128`, 2 KiB for `Decimal256`, zero stack staging).
const SPLIT_DECIMAL_BLOCK_VALUE_COUNT: usize = 64;

/// Lengths decoded onto the stack at a time when converting `DELTA_LENGTH_BYTE_ARRAY`
/// decimals: 2 KiB.
const DELTA_LENGTH_DECIMAL_BLOCK_COUNT: usize = 512;

/// Decodes one step's PLAIN slots from `values`, the page's dense stored values, into
/// `dst`, which holds exactly the step's slots of `conversion`'s output.
pub(in crate::column) fn decode_plain_converted_slots(
    cursor: &mut u32,
    values: &[u8],
    conversion: Conversion,
    slot_validity: SlotValidity<'_>,
    dst: &mut [u8],
    page_entry_count: u32,
    dense_staging: &mut Vec<u8>,
) -> Result<(), PageReadError> {
    decode_converted_slots(
        ConvertedWidth::for_conversion(conversion),
        slot_validity,
        dst,
        dense_staging,
        |dense| convert_plain_values(cursor, values, conversion, dense, page_entry_count),
    )
}

/// Decodes one step's rows of a conversion's output into `dst`, which holds exactly them,
/// from the dense values `convert_next` converts, as many as the slice it is given holds:
/// straight into the rows when they have no nulls, and through blocks in `dense_staging`
/// spread over the null rows otherwise.
///
/// Kept out of line so the conversion paths stay out of `ActivePage::read`'s per-step
/// frame.
#[inline(never)]
fn decode_converted_slots(
    output_width: ConvertedWidth,
    slot_validity: SlotValidity<'_>,
    dst: &mut [u8],
    dense_staging: &mut Vec<u8>,
    convert_next: impl FnMut(&mut [u8]) -> Result<(), PageReadError>,
) -> Result<(), PageReadError> {
    // One `match` a step on the output width, which the spread needs as a constant.
    // Spreading while converting (`spread_mapped` over `[u8; 12]`) was measured 62%
    // slower for `INT96`: its branch-free table converts every row, nulls too.
    match output_width {
        ConvertedWidth::Narrow(width) => {
            decode_narrow_int_slots_inner(width, slot_validity, dst, dense_staging, convert_next)
        }
        ConvertedWidth::Eight => {
            decode_nullable_fixed_blocks::<8, _>(slot_validity, dst, dense_staging, convert_next)
        }
        ConvertedWidth::Decimal(width) => {
            decode_decimal_slots_inner(width, slot_validity, dst, dense_staging, convert_next)
        }
    }
}

/// Decodes one step's narrowed `INT32` rows (`1` or `2` bytes) into `dst`, from the dense
/// values `convert_next` writes: straight into `dst` when non-null, and through blocks in
/// `dense_staging` spread over null slots otherwise.
#[inline(never)]
pub(in crate::column) fn decode_narrow_int_slots<E>(
    output: NarrowIntWidth,
    slot_validity: SlotValidity<'_>,
    dst: &mut [u8],
    dense_staging: &mut Vec<u8>,
    convert_next: impl FnMut(&mut [u8]) -> Result<(), E>,
) -> Result<(), E> {
    decode_narrow_int_slots_inner(output, slot_validity, dst, dense_staging, convert_next)
}

#[inline]
fn decode_narrow_int_slots_inner<E>(
    output: NarrowIntWidth,
    slot_validity: SlotValidity<'_>,
    dst: &mut [u8],
    dense_staging: &mut Vec<u8>,
    convert_next: impl FnMut(&mut [u8]) -> Result<(), E>,
) -> Result<(), E> {
    match output {
        NarrowIntWidth::One => {
            decode_nullable_fixed_blocks::<1, _>(slot_validity, dst, dense_staging, convert_next)
        }
        NarrowIntWidth::Two => {
            decode_nullable_fixed_blocks::<2, _>(slot_validity, dst, dense_staging, convert_next)
        }
    }
}

/// Decodes one step's decimal rows of `output` width (`Decimal128` or `Decimal256`) into
/// `dst`, from the dense values `convert_next` converts: straight into the rows when they
/// have no nulls, and through blocks in `dense_staging` spread over the null rows
/// otherwise.
///
/// Kept out of line so the conversion paths stay out of `ActivePage::read`'s per-step
/// frame, and separate from [`decode_converted_slots`] so decimal-only callers (such as
/// `BYTE_STREAM_SPLIT`) do not instantiate an unused 8-byte monomorphization.
#[inline(never)]
pub(in crate::column) fn decode_decimal_slots(
    output: DecimalWidth,
    slot_validity: SlotValidity<'_>,
    dst: &mut [u8],
    dense_staging: &mut Vec<u8>,
    convert_next: impl FnMut(&mut [u8]) -> Result<(), PageReadError>,
) -> Result<(), PageReadError> {
    decode_decimal_slots_inner(output, slot_validity, dst, dense_staging, convert_next)
}

#[inline]
fn decode_decimal_slots_inner(
    output: DecimalWidth,
    slot_validity: SlotValidity<'_>,
    dst: &mut [u8],
    dense_staging: &mut Vec<u8>,
    convert_next: impl FnMut(&mut [u8]) -> Result<(), PageReadError>,
) -> Result<(), PageReadError> {
    match output {
        DecimalWidth::Sixteen => {
            decode_nullable_fixed_blocks::<16, _>(slot_validity, dst, dense_staging, convert_next)
        }
        DecimalWidth::ThirtyTwo => {
            decode_nullable_fixed_blocks::<32, _>(slot_validity, dst, dense_staging, convert_next)
        }
    }
}

/// Converts the next stored values at `cursor` in `values` into `dst`, as many as it
/// holds of `conversion`'s output, and moves `cursor` past them.
fn convert_plain_values(
    cursor: &mut u32,
    values: &[u8],
    conversion: Conversion,
    dst: &mut [u8],
    page_entry_count: u32,
) -> Result<(), PageReadError> {
    let output_width = conversion.output_width();
    // The output widths are 1, 2, 8, 16, and 32 bytes: a shift, not a division.
    let count = dst.len() >> output_width.bytes().trailing_zeros();
    debug_assert_eq!(count * output_width.bytes_usize(), dst.len());
    let count = u32::try_from(count).unwrap_or(u32::MAX);
    match conversion {
        Conversion::Int32ToNarrow(width) => {
            let range =
                advance_plain_fixed_values(cursor, values, count, WIDTH_FOUR, page_entry_count)?;
            convert_int32_to_narrow(&values[range], width, dst);
        }
        Conversion::Int96ToNanoseconds => {
            let range =
                advance_plain_fixed_values(cursor, values, count, WIDTH_TWELVE, page_entry_count)?;
            convert_int96_to_nanoseconds(&values[range], dst);
        }
        Conversion::DecimalFromFixed {
            stored_width,
            output,
        } => {
            let range =
                advance_plain_fixed_values(cursor, values, count, stored_width, page_entry_count)?;
            convert_fixed_decimals(&values[range], stored_width, output, dst);
        }
        Conversion::DecimalFromByteArray { output } => {
            let values_size = u32::try_from(values.len()).unwrap_or(u32::MAX);
            let stored = &values[*cursor as usize..];
            let size_read = match output {
                DecimalWidth::Sixteen => {
                    convert_byte_array_decimals_to_128(stored, dst, page_entry_count, values_size)?
                }
                DecimalWidth::ThirtyTwo => {
                    convert_byte_array_decimals_to_256(stored, dst, page_entry_count, values_size)?
                }
            };
            // At most the bytes left in the page, which fit a `u32`.
            *cursor += u32::try_from(size_read).unwrap_or(values_size - *cursor);
        }
    }
    Ok(())
}

/// Narrows 4-byte little-endian `INT32` values in `src` to their low 1 byte (`INT_8` /
/// `UINT_8`) or low 2 bytes (`INT_16` / `UINT_16`) into `dst`.
pub(in crate::column) fn convert_int32_to_narrow(
    src: &[u8],
    output: NarrowIntWidth,
    dst: &mut [u8],
) {
    debug_assert!(src.len().is_multiple_of(4));
    let (src_words, _) = src.as_chunks::<4>();
    match output {
        NarrowIntWidth::One => {
            debug_assert_eq!(dst.len(), src_words.len());
            for (dst_byte, src_4) in dst.iter_mut().zip(src_words) {
                *dst_byte = src_4[0];
            }
        }
        NarrowIntWidth::Two => {
            debug_assert!(dst.len().is_multiple_of(2));
            let (dst_pairs, _) = dst.as_chunks_mut::<2>();
            debug_assert_eq!(dst_pairs.len(), src_words.len());
            for (dst_2, src_4) in dst_pairs.iter_mut().zip(src_words) {
                dst_2[0] = src_4[0];
                dst_2[1] = src_4[1];
            }
        }
    }
}

/// Decodes `BYTE_STREAM_SPLIT` `INT32` values from `start` of `streams` directly into
/// narrowed 1-byte or 2-byte little-endian integers in `dst`, touching only the low 1 or 2
/// byte streams.
pub(in crate::column) fn convert_split_int32_to_narrow(
    streams: &[u8],
    start: usize,
    output: NarrowIntWidth,
    dst: &mut [u8],
) {
    debug_assert!(streams.len().is_multiple_of(4));
    let total = streams.len() / 4;
    match output {
        NarrowIntWidth::One => {
            let count = dst.len();
            dst.copy_from_slice(&streams[start..start + count]);
        }
        NarrowIntWidth::Two => {
            debug_assert!(dst.len().is_multiple_of(2));
            let (dst_pairs, _) = dst.as_chunks_mut::<2>();
            let count = dst_pairs.len();
            let low_stream = &streams[start..start + count];
            let high_stream = &streams[total + start..total + start + count];
            for (dst_2, (&low, &high)) in
                dst_pairs.iter_mut().zip(low_stream.iter().zip(high_stream))
            {
                dst_2[0] = low;
                dst_2[1] = high;
            }
        }
    }
}

/// Decodes `BYTE_STREAM_SPLIT` decimals from value `start` of `streams`, `stored_width`
/// bytes each, directly into `dst` as `output`-byte little-endian integers in a single
/// pass without a staging buffer.
///
/// # Panics
///
/// Panics if `stored_width` is wider than `output`, if `streams` or `dst` is not a whole
/// number of values, or if the values asked for run past the end of the streams.
pub(in crate::column) fn convert_split_decimals(
    streams: &[u8],
    stored_width: ValueWidth,
    start: usize,
    output: DecimalWidth,
    dst: &mut [u8],
) {
    let width = stored_width.bytes_usize();
    match output {
        DecimalWidth::Sixteen => {
            convert_split_decimals_to::<DECIMAL128_SIZE>(streams, width, start, dst);
        }
        DecimalWidth::ThirtyTwo => {
            convert_split_decimals_to::<DECIMAL256_SIZE>(streams, width, start, dst);
        }
    }
}

/// Single-pass `BYTE_STREAM_SPLIT` big-endian decimal conversion into `SIZE`-byte
/// little-endian integers in `dst`.
fn convert_split_decimals_to<const SIZE: usize>(
    streams: &[u8],
    stored_width: usize,
    start: usize,
    dst: &mut [u8],
) {
    let (outputs, dst_rest) = dst.as_chunks_mut::<SIZE>();
    assert_ne!(stored_width, 0);
    assert!(stored_width <= SIZE);
    assert_eq!(dst_rest.len(), 0);
    assert!(streams.len().is_multiple_of(stored_width));
    let stream_size = streams.len() / stored_width;
    let count = outputs.len();
    assert!(start <= stream_size);
    assert!(count <= stream_size - start);
    if count == 0 {
        return;
    }

    let msb_pos = stored_width - 1;
    // Bounded: every pass converts `1..=SPLIT_DECIMAL_BLOCK_VALUE_COUNT` values directly
    // into `dst` so each block stays L1-resident across all `stored_width` streams.
    for (block_index, block) in outputs
        .chunks_mut(SPLIT_DECIMAL_BLOCK_VALUE_COUNT)
        .enumerate()
    {
        let block_start = start + block_index * SPLIT_DECIMAL_BLOCK_VALUE_COUNT;
        let block_count = block.len();
        // Stream 0 holds the big-endian MSB of every value: sign-extend into `SIZE` bytes
        // and place the MSB at `msb_pos` in one pass.
        let msb_stream = &streams[block_start..block_start + block_count];
        for (out, &msb) in block.iter_mut().zip(msb_stream) {
            let fill = (msb.cast_signed() >> 7).cast_unsigned();
            *out = [fill; SIZE];
            out[msb_pos] = msb;
        }
        // Remaining streams `1..stored_width` fill the lower big-endian bytes in reverse
        // order (`stored_width - 1 - j`).
        for j in 1..stored_width {
            let stream = &streams[j * stream_size + block_start..][..block_count];
            let byte_pos = msb_pos - j;
            for (out, &byte) in block.iter_mut().zip(stream) {
                out[byte_pos] = byte;
            }
        }
    }
}

/// Shared `SlotValidity::AllNull` guard and `DecimalWidth` dispatch for delta-encoded
/// decimal slots; `make_decoder` initializes the step's stack scratch only when non-null
/// values exist.
#[inline]
fn decode_delta_decimal_slots<D: DenseDecimalDecode>(
    output: DecimalWidth,
    slot_validity: SlotValidity<'_>,
    dst: &mut [u8],
    dense_staging: &mut Vec<u8>,
    make_decoder: impl FnOnce() -> D,
) -> Result<(), PageReadError> {
    if matches!(slot_validity, SlotValidity::AllNull) {
        return Ok(());
    }
    let mut decoder = make_decoder();
    match output {
        DecimalWidth::Sixteen => decode_nullable_fixed_blocks::<16, PageReadError>(
            slot_validity,
            dst,
            dense_staging,
            |dense| decoder.decode_block::<16>(dense, convert_decimal_at_128),
        ),
        DecimalWidth::ThirtyTwo => decode_nullable_fixed_blocks::<32, PageReadError>(
            slot_validity,
            dst,
            dense_staging,
            |dense| decoder.decode_block::<32>(dense, convert_decimal_at_256),
        ),
    }
}

/// Decodes one step's `DELTA_LENGTH_BYTE_ARRAY` slots of `section`, big-endian
/// two's-complement decimals, into `dst` as `output` little-endian integers (`Decimal128`
/// or `Decimal256`).
///
/// Kept out of line so the 2 KiB lengths buffer stays off `ActivePage::read`'s stack and
/// is zeroed once per step rather than once per 16 KiB nullable staging block.
#[inline(never)]
pub(in crate::column) fn decode_delta_length_decimal_slots(
    decoder: &mut DeltaLengthByteArrayDecoder,
    section: &[u8],
    output: DecimalWidth,
    slot_validity: SlotValidity<'_>,
    dst: &mut [u8],
    dense_staging: &mut Vec<u8>,
) -> Result<(), PageReadError> {
    struct DeltaLengthStep<'a> {
        decoder: &'a mut DeltaLengthByteArrayDecoder,
        section: &'a [u8],
        lengths: [[u8; 4]; DELTA_LENGTH_DECIMAL_BLOCK_COUNT],
    }

    impl DenseDecimalDecode for DeltaLengthStep<'_> {
        #[inline]
        fn decode_block<const SIZE: usize>(
            &mut self,
            dense: &mut [u8],
            convert: impl Fn(&[u8], usize, usize) -> [u8; SIZE],
        ) -> Result<(), PageReadError> {
            decode_delta_length_decimals::<SIZE>(
                self.decoder,
                self.section,
                dense,
                &mut self.lengths,
                convert,
            )
        }
    }

    decode_delta_decimal_slots(output, slot_validity, dst, dense_staging, || {
        DeltaLengthStep {
            decoder,
            section,
            lengths: [[0_u8; 4]; DELTA_LENGTH_DECIMAL_BLOCK_COUNT],
        }
    })
}

#[inline]
fn decode_delta_length_decimals<const SIZE: usize>(
    decoder: &mut DeltaLengthByteArrayDecoder,
    section: &[u8],
    dst: &mut [u8],
    lengths: &mut [[u8; 4]; DELTA_LENGTH_DECIMAL_BLOCK_COUNT],
    convert: impl Fn(&[u8], usize, usize) -> [u8; SIZE],
) -> Result<(), PageReadError> {
    let (outputs, rest) = dst.as_chunks_mut::<SIZE>();
    assert_eq!(rest.len(), 0);
    let start_position = decoder.values_offset() as usize;
    let mut position = start_position;
    if position > section.len() {
        return Err(DeltaByteArrayError::Truncated.into());
    }
    // Bounded: one pass per block of `outputs`.
    for output_block in outputs.chunks_mut(DELTA_LENGTH_DECIMAL_BLOCK_COUNT) {
        let block = &mut lengths[..output_block.len()];
        decoder.decode_lengths(section, block)?;
        for (slot, output) in block.iter().zip(output_block) {
            let length = i32::from_le_bytes(*slot);
            let Ok(size) = usize::try_from(length) else {
                return Err(DeltaByteArrayError::NegativeLength { length }.into());
            };
            if size > SIZE {
                return Err(PageReadError::DecimalTooWide {
                    value_size: length.cast_unsigned(),
                    value_size_max: SIZE as u32,
                });
            }
            if size > section.len() - position {
                return Err(DeltaByteArrayError::Truncated.into());
            }
            *output = convert(section, position, size);
            position += size;
        }
    }
    decoder.advance_values((position - start_position) as u32);
    Ok(())
}

/// Decodes one step's `DELTA_BYTE_ARRAY` slots of `section`, big-endian two's-complement
/// decimals of a `BYTE_ARRAY` (`fixed_width` `None`) or a `FIXED_LEN_BYTE_ARRAY` of
/// `fixed_width` bytes, into `dst` as `output` little-endian integers (`Decimal128` or
/// `Decimal256`), and leaves `previous` holding the last.
///
/// Kept out of line so the 4 KiB [`LengthBlocks`] scratch stays off `ActivePage::read`'s
/// stack and is zeroed once per step rather than once per 16 KiB nullable staging block.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal delta byte-array decimal decode passing reusable dense staging buffer"
)]
pub(in crate::column) fn decode_delta_byte_array_decimal_slots(
    decoder: &mut DeltaByteArrayDecoder,
    section: &[u8],
    previous: &mut Vec<u8>,
    fixed_width: Option<u32>,
    output: DecimalWidth,
    slot_validity: SlotValidity<'_>,
    dst: &mut [u8],
    dense_staging: &mut Vec<u8>,
) -> Result<(), PageReadError> {
    struct DeltaByteArrayStep<'a> {
        decoder: &'a mut DeltaByteArrayDecoder,
        section: &'a [u8],
        previous: &'a mut Vec<u8>,
        fixed_width: Option<u32>,
        lengths: LengthBlocks,
    }

    impl DenseDecimalDecode for DeltaByteArrayStep<'_> {
        #[inline]
        fn decode_block<const SIZE: usize>(
            &mut self,
            dense: &mut [u8],
            convert: impl Fn(&[u8], usize, usize) -> [u8; SIZE],
        ) -> Result<(), PageReadError> {
            decode_delta_byte_array_decimals::<SIZE>(
                self.decoder,
                self.section,
                self.previous,
                self.fixed_width,
                dense,
                &mut self.lengths,
                convert,
            )
        }
    }

    decode_delta_decimal_slots(output, slot_validity, dst, dense_staging, || {
        DeltaByteArrayStep {
            decoder,
            section,
            previous,
            fixed_width,
            lengths: LengthBlocks::new(),
        }
    })
}

#[inline]
fn decode_delta_byte_array_decimals<const SIZE: usize>(
    decoder: &mut DeltaByteArrayDecoder,
    section: &[u8],
    previous: &mut Vec<u8>,
    fixed_width: Option<u32>,
    dst: &mut [u8],
    lengths: &mut LengthBlocks,
    convert: impl Fn(&[u8], usize, usize) -> [u8; SIZE],
) -> Result<(), PageReadError> {
    const { assert!(SIZE <= 32) };
    if let Some(expected) = fixed_width {
        assert!(expected <= SIZE as u32);
    }
    let (outputs, rest) = dst.as_chunks_mut::<SIZE>();
    assert_eq!(rest.len(), 0);
    if outputs.is_empty() {
        return Ok(());
    }
    // Note: each value is rebuilt in a 32-byte stack buffer rather than in `previous`,
    // so it is converted with one fixed-size load. A decimal longer than its output is
    // an error, so no value rebuilt here is longer than 32 bytes; only the value before
    // the first may be, after a skip, and no more than 32 bytes of it can be a prefix.
    let mut value = [0_u8; 32];
    let mut value_size = previous.len();
    let carried_size = value_size.min(value.len());
    value[..carried_size].copy_from_slice(&previous[..carried_size]);
    let suffixes = decoder.remaining_suffixes(section)?;
    let mut suffix_position = 0_usize;
    // Bounded: one pass per block of `outputs`.
    for output_block in outputs.chunks_mut(DELTA_BYTE_ARRAY_LENGTH_BLOCK_COUNT) {
        let pairs = decoder.decode_lengths(section, lengths, output_block.len())?;
        for (pair, output) in pairs.iter().zip(output_block) {
            let (prefix_size, suffix_size) = check_pair(pair, value_size)?;
            let size = prefix_size + suffix_size;
            if let Some(expected) = fixed_width {
                check_fixed_size(size, expected)?;
            } else if size > SIZE {
                return Err(PageReadError::DecimalTooWide {
                    value_size: u32::try_from(size).unwrap_or(u32::MAX),
                    value_size_max: SIZE as u32,
                });
            } else {
                // At most the output's size, which every value of a decimal's
                // `FIXED_LEN_BYTE_ARRAY` is too: a wider one is unsupported.
            }
            debug_assert!(size <= SIZE);
            if suffix_size > suffixes.len() - suffix_position {
                return Err(DeltaByteArrayError::Truncated.into());
            }
            value[prefix_size..size]
                .copy_from_slice(&suffixes[suffix_position..suffix_position + suffix_size]);
            value_size = size;
            suffix_position += suffix_size;
            *output = convert(&value, 0, size);
        }
    }
    previous.clear();
    previous.extend_from_slice(&value[..value_size]);
    decoder.advance_suffixes(suffix_position as u32);
    Ok(())
}

/// Converts `stored`, back-to-back big-endian decimals of `stored_width` bytes, into
/// `dst`, `output` bytes each.
fn convert_fixed_decimals(
    stored: &[u8],
    stored_width: ValueWidth,
    output: DecimalWidth,
    dst: &mut [u8],
) {
    match output {
        DecimalWidth::Sixteen => convert_decimals_to_128(stored, stored_width.bytes_usize(), dst),
        DecimalWidth::ThirtyTwo => {
            convert_decimals_to_256(stored, stored_width.bytes_usize(), dst);
        }
    }
}

/// Converts the `INT96` values of `src` into 8-byte little-endian signed nanoseconds since
/// the Unix epoch in `dst`.
///
/// The arithmetic wraps, as arrow-rs's `Int96::to_nanos` does: a timestamp outside the
/// years 1677 to 2262 does not fit 64 bits of nanoseconds, and reads as another one.
///
/// # Panics
///
/// Panics if `src` is not a whole number of `INT96` values, or `dst` does not hold 8 bytes
/// for each.
fn convert_int96_to_nanoseconds(src: &[u8], dst: &mut [u8]) {
    let (values, src_rest) = src.as_chunks::<INT96_SIZE>();
    let (outputs, dst_rest) = dst.as_chunks_mut::<8>();
    assert_eq!(src_rest.len(), 0);
    assert_eq!(dst_rest.len(), 0);
    assert_eq!(values.len(), outputs.len());
    for (value, output) in values.iter().zip(outputs) {
        *output = int96_nanoseconds(value).to_le_bytes();
    }
}

/// The nanoseconds since the Unix epoch of one `INT96` timestamp, wrapping.
#[inline]
pub(in crate::column) fn int96_nanoseconds(value: &[u8; INT96_SIZE]) -> i64 {
    let (nanoseconds_of_day, julian_day) = value.split_at(8);
    let nanoseconds_of_day: [u8; 8] = std::array::from_fn(|index| nanoseconds_of_day[index]);
    let julian_day: [u8; 4] = std::array::from_fn(|index| julian_day[index]);
    // Both halves are read as signed, as arrow-rs reads them, so a day number past
    // `i32::MAX` is a date before the epoch rather than after it. The subtraction cannot
    // overflow: both operands are within 32 bits.
    let days_since_epoch = i64::from(i32::from_le_bytes(julian_day)) - JULIAN_DAY_OF_UNIX_EPOCH;
    days_since_epoch
        .wrapping_mul(NANOSECONDS_PER_DAY)
        .wrapping_add(i64::from_le_bytes(nanoseconds_of_day))
}

/// Converts the big-endian two's-complement decimals of `src`, `value_size` bytes each
/// (`1..=16`), into 16-byte little-endian integers in `dst` (Arrow's `Decimal128`).
///
/// # Panics
///
/// Panics if `value_size` is not in `1..=16`, or `src` and `dst` do not hold the same
/// number of values.
fn convert_decimals_to_128(src: &[u8], value_size: usize, dst: &mut [u8]) {
    assert!((1..=DECIMAL128_SIZE).contains(&value_size));
    match value_size {
        4 => convert_decimals_fixed::<4, DECIMAL128_SIZE>(src, dst, |bytes| {
            let val = i64::from(i32::from_be_bytes(*bytes));
            pack_decimal128(val.cast_unsigned(), val >> 63)
        }),
        8 => convert_decimals_fixed::<8, DECIMAL128_SIZE>(src, dst, |bytes| {
            let val = i64::from_be_bytes(*bytes);
            pack_decimal128(val.cast_unsigned(), val >> 63)
        }),
        12 => convert_decimals_fixed::<12, DECIMAL128_SIZE>(src, dst, |bytes| {
            let hi = i64::from_be_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
            let lo = u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
            pack_decimal128((hi.cast_unsigned() << 32) | u64::from(lo), hi >> 32)
        }),
        16 => convert_decimals_fixed::<16, DECIMAL128_SIZE>(src, dst, |bytes| {
            u128::from_be_bytes(*bytes).to_le_bytes()
        }),
        _ if value_size <= 8 => {
            let shift = ((8 - value_size) * 8) as u32;
            convert_decimals::<DECIMAL128_SIZE>(src, value_size, dst, |word| {
                decimal128_small_from_word(word, shift)
            });
        }
        _ => {
            let shift = ((DECIMAL128_SIZE - value_size) * 8) as u32;
            convert_decimals::<DECIMAL128_SIZE>(src, value_size, dst, |word| {
                decimal128_large_from_word(word, shift)
            });
        }
    }
}

/// Converts the big-endian two's-complement decimals of `src`, `value_size` bytes each
/// (`1..=32`), into 32-byte little-endian integers in `dst` (Arrow's `Decimal256`).
///
/// # Panics
///
/// Panics if `value_size` is not in `1..=32`, or `src` and `dst` do not hold the same
/// number of values.
fn convert_decimals_to_256(src: &[u8], value_size: usize, dst: &mut [u8]) {
    assert!((1..=DECIMAL256_SIZE).contains(&value_size));
    match value_size {
        4 => convert_decimals_fixed::<4, DECIMAL256_SIZE>(src, dst, |bytes| {
            let val = i64::from(i32::from_be_bytes(*bytes));
            let sign = (val >> 63).cast_unsigned();
            pack_decimal256_limbs(val.cast_unsigned(), sign, sign, sign)
        }),
        8 => convert_decimals_fixed::<8, DECIMAL256_SIZE>(src, dst, |bytes| {
            let val = i64::from_be_bytes(*bytes);
            let sign = (val >> 63).cast_unsigned();
            pack_decimal256_limbs(val.cast_unsigned(), sign, sign, sign)
        }),
        12 => convert_decimals_fixed::<12, DECIMAL256_SIZE>(src, dst, |bytes| {
            let hi = i64::from_be_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
            let lo = u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
            let sign = (hi >> 63).cast_unsigned();
            pack_decimal256_limbs(
                (hi.cast_unsigned() << 32) | u64::from(lo),
                (hi >> 32).cast_unsigned(),
                sign,
                sign,
            )
        }),
        16 => convert_decimals_fixed::<16, DECIMAL256_SIZE>(src, dst, |bytes| {
            let hi = i64::from_be_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
            let lo = u64::from_be_bytes([
                bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14],
                bytes[15],
            ]);
            let sign = (hi >> 63).cast_unsigned();
            pack_decimal256_limbs(lo, hi.cast_unsigned(), sign, sign)
        }),
        32 => convert_decimals_fixed::<32, DECIMAL256_SIZE>(src, dst, |bytes| {
            let (words, _) = bytes.as_chunks::<8>();
            pack_decimal256_limbs(
                u64::from_be_bytes(words[3]),
                u64::from_be_bytes(words[2]),
                u64::from_be_bytes(words[1]),
                u64::from_be_bytes(words[0]),
            )
        }),
        _ if value_size <= 16 => {
            let shift = ((16 - value_size) * 8) as u32;
            convert_decimals::<DECIMAL256_SIZE>(src, value_size, dst, |word| {
                decimal256_small_from_word(word, shift)
            });
        }
        _ => {
            let shift = ((DECIMAL256_SIZE - value_size) * 8) as u32;
            convert_decimals::<DECIMAL256_SIZE>(src, value_size, dst, |word| {
                decimal256_large_from_word(word, shift)
            });
        }
    }
}

/// Converts the next `dst.len() / 16` PLAIN `BYTE_ARRAY` decimals at the front of `src`
/// (each a 4-byte little-endian length and that many big-endian two's-complement bytes)
/// into 16-byte little-endian integers in `dst`, and returns the bytes of `src` they took.
///
/// An empty value is `0`, as arrow-rs reads one.
///
/// # Errors
///
/// Returns an error if `src` ends inside a value, or a value is longer than 16 bytes.
///
/// # Panics
///
/// Panics if `dst` is not a whole number of 16-byte values.
#[inline(never)]
fn convert_byte_array_decimals_to_128(
    src: &[u8],
    dst: &mut [u8],
    page_entry_count: u32,
    values_size: u32,
) -> Result<usize, PageReadError> {
    convert_byte_array_decimals::<DECIMAL128_SIZE>(
        src,
        dst,
        page_entry_count,
        values_size,
        decimal128_from_word,
    )
}

/// [`convert_byte_array_decimals_to_128`] into 32-byte integers (Arrow's `Decimal256`),
/// for values of up to 32 bytes.
///
/// # Errors
///
/// Returns an error if `src` ends inside a value, or a value is longer than 32 bytes.
///
/// # Panics
///
/// Panics if `dst` is not a whole number of 32-byte values.
#[inline(never)]
fn convert_byte_array_decimals_to_256(
    src: &[u8],
    dst: &mut [u8],
    page_entry_count: u32,
    values_size: u32,
) -> Result<usize, PageReadError> {
    convert_byte_array_decimals::<DECIMAL256_SIZE>(
        src,
        dst,
        page_entry_count,
        values_size,
        decimal256_from_word,
    )
}

/// Converts the big-endian two's-complement decimal at `src[start..start + value_size]`
/// (`value_size <= 16`) into a 16-byte little-endian integer. An empty slice is `0`.
#[inline]
pub(in crate::column) fn convert_decimal_at_128(
    src: &[u8],
    start: usize,
    value_size: usize,
) -> [u8; 16] {
    convert_decimal_at::<DECIMAL128_SIZE>(src, start, value_size, decimal128_from_word)
}

/// Converts the big-endian two's-complement decimal at `src[start..start + value_size]`
/// (`value_size <= 32`) into a 32-byte little-endian integer. An empty slice is `0`.
#[inline]
pub(in crate::column) fn convert_decimal_at_256(
    src: &[u8],
    start: usize,
    value_size: usize,
) -> [u8; 32] {
    convert_decimal_at::<DECIMAL256_SIZE>(src, start, value_size, decimal256_from_word)
}

/// Converts one big-endian two's-complement decimal at `src[start..start + value_size]`
/// (`value_size <= SIZE`) into a `SIZE`-byte little-endian integer with `from_word`.
#[inline]
fn convert_decimal_at<const SIZE: usize>(
    src: &[u8],
    start: usize,
    value_size: usize,
    from_word: impl Fn(&[u8; SIZE], usize) -> [u8; SIZE],
) -> [u8; SIZE] {
    debug_assert!(value_size <= SIZE);
    // A shift by the whole word is not defined, so an empty value is the one case set
    // apart.
    if value_size == 0 {
        [0; SIZE]
    } else if let Some(word) = src.get(start..).and_then(<[u8]>::first_chunk::<SIZE>) {
        from_word(word, value_size)
    } else {
        from_word(
            &decimal_tail_word(&src[start..start + value_size]),
            value_size,
        )
    }
}

/// Converts back-to-back `W`-byte big-endian decimals in `src` into `SIZE`-byte
/// little-endian integers in `dst`, with compile-time stride so LLVM drops per-element
/// bounds checks and auto-vectorizes.
#[inline]
fn convert_decimals_fixed<const W: usize, const SIZE: usize>(
    src: &[u8],
    dst: &mut [u8],
    convert: impl Fn(&[u8; W]) -> [u8; SIZE],
) {
    let (inputs, src_rest) = src.as_chunks::<W>();
    let (outputs, dst_rest) = dst.as_chunks_mut::<SIZE>();
    assert_eq!(src_rest.len(), 0);
    assert_eq!(dst_rest.len(), 0);
    assert_eq!(inputs.len(), outputs.len());
    for (input, output) in inputs.iter().zip(outputs) {
        *output = convert(input);
    }
}

/// Converts the `value_size`-byte decimals of `src` into `SIZE`-byte integers in `dst`
/// with `from_word`, splitting the outputs into a bulk prefix where a `SIZE`-byte load
/// stays in bounds and a short tail copied into a stack word.
#[inline]
fn convert_decimals<const SIZE: usize>(
    src: &[u8],
    value_size: usize,
    dst: &mut [u8],
    from_word: impl Fn(&[u8; SIZE]) -> [u8; SIZE],
) {
    let (outputs, dst_rest) = dst.as_chunks_mut::<SIZE>();
    assert_ne!(value_size, 0);
    assert!(value_size <= SIZE);
    assert_eq!(dst_rest.len(), 0);
    assert_eq!(src.len(), outputs.len() * value_size);
    let bulk_count = if src.len() >= SIZE {
        (src.len() - SIZE) / value_size + 1
    } else {
        0
    };
    let (bulk, tail) = outputs.split_at_mut(bulk_count);
    let mut start = 0_usize;
    for output in bulk {
        let mut word = [0_u8; SIZE];
        word.copy_from_slice(&src[start..start + SIZE]);
        *output = from_word(&word);
        start += value_size;
    }
    for output in tail {
        *output = from_word(&decimal_tail_word(&src[start..start + value_size]));
        start += value_size;
    }
}

/// [`convert_byte_array_decimals_to_128`] for `SIZE`-byte integers, converted with
/// `from_word`.
#[inline]
fn convert_byte_array_decimals<const SIZE: usize>(
    src: &[u8],
    dst: &mut [u8],
    page_entry_count: u32,
    section_size: u32,
    from_word: impl Fn(&[u8; SIZE], usize) -> [u8; SIZE],
) -> Result<usize, PageReadError> {
    let (outputs, dst_rest) = dst.as_chunks_mut::<SIZE>();
    assert_eq!(dst_rest.len(), 0);
    let mut position = 0_usize;
    for output in outputs {
        let (value_size, value_start, value_end) = next_plain_value(src, position)
            .map_err(|ByteArrayTruncated| truncated_byte_arrays(page_entry_count, section_size))?;
        position = value_end;
        let size = value_size as usize;
        if size > SIZE {
            return Err(PageReadError::DecimalTooWide {
                value_size,
                value_size_max: SIZE as u32,
            });
        }
        *output = convert_decimal_at(src, value_start, size, &from_word);
    }
    Ok(position)
}

/// A value too near the end of its input for a whole word to be loaded at it, copied to
/// the front of a word of zeros.
///
/// Kept out of line: it runs for the last few values of an input only, and its copy of a
/// run-time length would otherwise be inlined into every loop.
#[cold]
#[inline(never)]
fn decimal_tail_word<const SIZE: usize>(value: &[u8]) -> [u8; SIZE] {
    let mut word = [0; SIZE];
    word[..value.len()].copy_from_slice(value);
    word
}

/// Packs `(out_lo, out_hi)` into a 16-byte little-endian `Decimal128`.
#[inline(always)]
fn pack_decimal128(out_lo: u64, out_hi: i64) -> [u8; 16] {
    let mut out = [0_u8; 16];
    out[..8].copy_from_slice(&out_lo.to_le_bytes());
    out[8..].copy_from_slice(&out_hi.to_le_bytes());
    out
}

/// Fixed-width `Decimal128` conversion for `value_size <= 8`, with `shift = (8 - value_size) * 8`.
#[inline(always)]
fn decimal128_small_from_word(word: &[u8; DECIMAL128_SIZE], shift: u32) -> [u8; 16] {
    let hi = i64::from_be_bytes([
        word[0], word[1], word[2], word[3], word[4], word[5], word[6], word[7],
    ]);
    let out_lo = (hi >> shift).cast_unsigned();
    let out_hi = hi >> 63;
    pack_decimal128(out_lo, out_hi)
}

/// Fixed-width `Decimal128` conversion for `9..=16`, with `shift = (16 - value_size) * 8`.
#[inline(always)]
fn decimal128_large_from_word(word: &[u8; DECIMAL128_SIZE], shift: u32) -> [u8; 16] {
    let hi = i64::from_be_bytes([
        word[0], word[1], word[2], word[3], word[4], word[5], word[6], word[7],
    ]);
    let lo = u64::from_be_bytes([
        word[8], word[9], word[10], word[11], word[12], word[13], word[14], word[15],
    ]);
    let out_hi = hi >> shift;
    let out_lo = (lo >> shift) | ((hi.cast_unsigned() << 1) << (63 - shift));
    pack_decimal128(out_lo, out_hi)
}

/// The 16-byte little-endian integer whose big-endian two's complement is the first
/// `value_size` (`1..=16`) bytes of `word`.
#[inline(always)]
fn decimal128_from_word(word: &[u8; DECIMAL128_SIZE], value_size: usize) -> [u8; 16] {
    debug_assert!((1..=DECIMAL128_SIZE).contains(&value_size));
    // The value is the word's high bytes: shifting the rest out, arithmetically,
    // extends its sign over them. Written branchlessly over two 64-bit halves so the
    // variable-width byte-array loop keeps a single `ldp` load and `csel` without a
    // mispredicted split on `value_size <= 8`.
    let hi = i64::from_be_bytes([
        word[0], word[1], word[2], word[3], word[4], word[5], word[6], word[7],
    ]);
    let lo = u64::from_be_bytes([
        word[8], word[9], word[10], word[11], word[12], word[13], word[14], word[15],
    ]);
    let shift = u32::from(16_u8.wrapping_sub(value_size.to_le_bytes()[0])) << 3;
    let hi_shifted = hi.wrapping_shr(shift);
    let lo_shifted = lo.wrapping_shr(shift) | (hi.cast_unsigned() << 1).wrapping_shl(!shift);
    let sign = hi >> 63;
    let small = value_size <= 8;
    let out_lo = std::hint::select_unpredictable(small, hi_shifted.cast_unsigned(), lo_shifted);
    let out_hi = std::hint::select_unpredictable(small, sign, hi_shifted);
    pack_decimal128(out_lo, out_hi)
}

/// Packs four little-endian 64-bit limbs into a 32-byte `Decimal256`, letting LLVM emit
/// two paired 64-bit stores instead of scalar byte-by-byte lane inserts.
#[inline(always)]
fn pack_decimal256_limbs(l0: u64, l1: u64, l2: u64, l3: u64) -> [u8; 32] {
    let mut out = [0_u8; 32];
    out[0..8].copy_from_slice(&l0.to_le_bytes());
    out[8..16].copy_from_slice(&l1.to_le_bytes());
    out[16..24].copy_from_slice(&l2.to_le_bytes());
    out[24..32].copy_from_slice(&l3.to_le_bytes());
    out
}

/// Packs `(low, high)` into a 32-byte little-endian `Decimal256`.
#[inline(always)]
fn pack_decimal256(low: u128, high: i128) -> [u8; 32] {
    let mut out = [0_u8; 32];
    out[..16].copy_from_slice(&low.to_le_bytes());
    out[16..].copy_from_slice(&high.to_le_bytes());
    out
}

/// Fixed-width `Decimal256` conversion for `value_size <= 16`, with
/// `shift = (16 - value_size) * 8`.
#[inline(always)]
fn decimal256_small_from_word(word: &[u8; DECIMAL256_SIZE], shift: u32) -> [u8; 32] {
    let mut hi_bytes = [0_u8; 16];
    hi_bytes.copy_from_slice(&word[..16]);
    let high = i128::from_be_bytes(hi_bytes);
    pack_decimal256((high >> shift).cast_unsigned(), high >> 127)
}

/// Fixed-width `Decimal256` conversion for `17..=32`, with
/// `shift = (32 - value_size) * 8`.
#[inline(always)]
fn decimal256_large_from_word(word: &[u8; DECIMAL256_SIZE], shift: u32) -> [u8; 32] {
    let mut hi_bytes = [0_u8; 16];
    let mut lo_bytes = [0_u8; 16];
    hi_bytes.copy_from_slice(&word[..16]);
    lo_bytes.copy_from_slice(&word[16..]);
    let high = i128::from_be_bytes(hi_bytes);
    let low = u128::from_be_bytes(lo_bytes);
    let carried = (high.cast_unsigned() << 1) << (127 - shift);
    pack_decimal256((low >> shift) | carried, high >> shift)
}

/// The 32-byte little-endian integer whose big-endian two's complement is the first
/// `value_size` (`1..=32`) bytes of `word`: [`decimal128_from_word`] over two 128-bit
/// halves.
#[inline(always)]
fn decimal256_from_word(word: &[u8; DECIMAL256_SIZE], value_size: usize) -> [u8; 32] {
    debug_assert!((1..=DECIMAL256_SIZE).contains(&value_size));
    if value_size <= 16 {
        decimal256_small_from_word(word, ((16 - value_size) * 8) as u32)
    } else {
        decimal256_large_from_word(word, ((DECIMAL256_SIZE - value_size) * 8) as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `value` (big-endian, `1..=N` bytes) sign-extended to `N` bytes, the reference.
    fn sign_extended<const N: usize>(value: &[u8]) -> [u8; N] {
        let fill = if value[0] & 0x80 == 0 { 0 } else { u8::MAX };
        let mut extended = [fill; N];
        extended[N - value.len()..].copy_from_slice(value);
        extended
    }

    /// What arrow-rs converts `value` to as a `Decimal128`, as little-endian bytes.
    fn reference_128(value: &[u8]) -> [u8; 16] {
        if value.is_empty() {
            return [0; 16];
        }
        i128::from_be_bytes(sign_extended::<16>(value)).to_le_bytes()
    }

    /// What arrow-rs converts `value` to as a `Decimal256`, as little-endian bytes.
    fn reference_256(value: &[u8]) -> [u8; 32] {
        if value.is_empty() {
            return [0; 32];
        }
        let mut bytes = sign_extended::<32>(value);
        bytes.reverse();
        bytes
    }

    /// Repeatable bytes that cover every byte value.
    fn bytes(count: usize, seed: u64) -> Vec<u8> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 56).to_le_bytes()[0]
            })
            .collect()
    }

    fn check_fixed(src: &[u8], value_size: usize) {
        let count = src.len() / value_size;
        let mut dst_128 = vec![0xA5_u8; count * 16];
        if value_size <= 16 {
            convert_decimals_to_128(src, value_size, &mut dst_128);
        }
        let mut dst_256 = vec![0xA5_u8; count * 32];
        convert_decimals_to_256(src, value_size, &mut dst_256);
        for (index, value) in src.chunks_exact(value_size).enumerate() {
            if value_size <= 16 {
                assert_eq!(
                    dst_128[index * 16..][..16],
                    reference_128(value),
                    "{value_size} bytes, value {index}"
                );
            }
            assert_eq!(
                dst_256[index * 32..][..32],
                reference_256(value),
                "{value_size} bytes, value {index}"
            );
        }
    }

    #[test]
    fn decimals_of_every_width_match_a_sign_extended_copy() {
        for value_size in 1..=32 {
            for count in [0, 1, 2, 3, 17, 40] {
                check_fixed(&bytes(count * value_size, value_size as u64), value_size);
            }
            let mut extremes = Vec::new();
            for first in [0x00, 0xFF, 0x80, 0x7F] {
                let rest = if first == 0x80 || first == 0x00 {
                    0x00
                } else {
                    0xFF
                };
                extremes.push(first);
                extremes.extend(std::iter::repeat_n(rest, value_size - 1));
            }
            check_fixed(&extremes, value_size);
        }
    }

    fn plain(values: &[&[u8]]) -> Vec<u8> {
        let mut out = Vec::new();
        for value in values {
            out.extend_from_slice(&u32::try_from(value.len()).unwrap().to_le_bytes());
            out.extend_from_slice(value);
        }
        out
    }

    #[test]
    fn byte_array_decimals_of_mixed_lengths_match_a_sign_extended_copy() {
        let source = bytes(40 * 32, 7);
        let values: Vec<&[u8]> = (0..40)
            .map(|index| &source[index * 32..][..index % 33])
            .collect();
        let short: Vec<&[u8]> = values.iter().copied().filter(|v| v.len() <= 16).collect();
        let src = plain(&short);
        let mut dst = vec![0xA5_u8; short.len() * 16];
        assert_eq!(
            convert_byte_array_decimals_to_128(
                &src,
                &mut dst,
                u32::try_from(short.len()).unwrap(),
                u32::try_from(src.len()).unwrap(),
            ),
            Ok(src.len())
        );
        for (index, value) in short.iter().enumerate() {
            assert_eq!(
                dst[index * 16..][..16],
                reference_128(value),
                "value {index}"
            );
        }
        let src_all = plain(&values);
        let mut more = src_all.clone();
        more.extend_from_slice(&[9, 9, 9]);
        let mut dst_all = vec![0xA5_u8; values.len() * 32];
        assert_eq!(
            convert_byte_array_decimals_to_256(
                &more,
                &mut dst_all,
                u32::try_from(values.len()).unwrap(),
                u32::try_from(more.len()).unwrap(),
            ),
            Ok(src_all.len())
        );
        for (index, value) in values.iter().enumerate() {
            assert_eq!(
                dst_all[index * 32..][..32],
                reference_256(value),
                "value {index}"
            );
        }
    }

    #[test]
    fn byte_array_decimals_that_are_too_wide_or_truncated_are_errors() {
        let wide = plain(&[&[1], &[0x80; 17]]);
        let mut dst = [0_u8; 32];
        assert_eq!(
            convert_byte_array_decimals_to_128(
                &wide,
                &mut dst,
                2,
                u32::try_from(wide.len()).unwrap()
            ),
            Err(PageReadError::DecimalTooWide {
                value_size: 17,
                value_size_max: 16,
            })
        );
        let wider = plain(&[&[0x80; 33]]);
        assert_eq!(
            convert_byte_array_decimals_to_256(
                &wider,
                &mut dst,
                1,
                u32::try_from(wider.len()).unwrap(),
            ),
            Err(PageReadError::DecimalTooWide {
                value_size: 33,
                value_size_max: 32,
            })
        );
        let truncated = plain(&[&[1, 2, 3]]);
        for end in 0..truncated.len() {
            let found = u32::try_from(end).unwrap();
            assert_eq!(
                convert_byte_array_decimals_to_128(&truncated[..end], &mut dst[..16], 1, found),
                Err(PageReadError::ValuesSize {
                    values: 1,
                    expected: u64::from(found) + 1,
                    found,
                })
            );
        }
        let huge = u32::MAX.to_le_bytes();
        assert_eq!(
            convert_byte_array_decimals_to_256(&huge, &mut dst, 1, 4),
            Err(PageReadError::ValuesSize {
                values: 1,
                expected: 5,
                found: 4,
            })
        );
    }

    /// Splits `values` (`count` back-to-back `width`-byte values) into `BYTE_STREAM_SPLIT`
    /// streams.
    fn split_bytes(values: &[u8], width: usize) -> Vec<u8> {
        let count = values.len() / width;
        let mut streams = vec![0_u8; values.len()];
        for (index, value) in values.chunks_exact(width).enumerate() {
            for (byte, &input) in value.iter().enumerate() {
                streams[byte * count + index] = input;
            }
        }
        streams
    }

    fn split_decimal_fixture(width: usize) -> (Vec<u8>, Vec<u8>) {
        // Values spanning zero, positive, negative (`0x80` MSB boundary), `-1`,
        // and pseudorandom bytes, with > 64 entries so multiple L1 blocks run.
        let mut raw = Vec::new();
        for first in [0x00_u8, 0x7F, 0x80, 0xFF] {
            let rest = if first == 0x80 || first == 0x00 {
                0x00
            } else {
                0xFF
            };
            raw.push(first);
            raw.extend(std::iter::repeat_n(rest, width - 1));
        }
        raw.extend_from_slice(&bytes(135 * width, (width as u64) * 31 + 7));
        let streams = split_bytes(&raw, width);
        (raw, streams)
    }

    #[test]
    fn split_decimals_cover_all_widths_signs_and_offsets() {
        for width in 1_usize..=32 {
            let stored_width = ValueWidth::new(u32::try_from(width).unwrap()).unwrap();
            let (raw, streams) = split_decimal_fixture(width);
            let total = raw.len() / width;

            for (start, count) in [(0, 0), (0, 1), (0, total), (1, 64), (5, 70), (total, 0)] {
                if width <= 16 {
                    let mut dst = vec![0xA5_u8; count * 16];
                    convert_split_decimals(
                        &streams,
                        stored_width,
                        start,
                        DecimalWidth::Sixteen,
                        &mut dst,
                    );
                    for i in 0..count {
                        let expected = reference_128(&raw[(start + i) * width..][..width]);
                        assert_eq!(
                            dst[i * 16..][..16],
                            expected,
                            "split d128 width={width} start={start} i={i}"
                        );
                    }
                }
                let mut dst = vec![0xA5_u8; count * 32];
                convert_split_decimals(
                    &streams,
                    stored_width,
                    start,
                    DecimalWidth::ThirtyTwo,
                    &mut dst,
                );
                for i in 0..count {
                    let expected = reference_256(&raw[(start + i) * width..][..width]);
                    assert_eq!(
                        dst[i * 32..][..32],
                        expected,
                        "split d256 width={width} start={start} i={i}"
                    );
                }
            }
        }
    }

    #[test]
    fn split_decimals_nullable_mixed_steps() {
        use crate::primitives::{BitMaskSlice, count_ones_bits};

        let validity_bytes = [0b1011_0101_u8, 0b0110_1001, 0b1111_0000, 0b0000_1111];
        let bit_offset = 3_usize;
        let row_count = 25_usize;
        let ones_count = count_ones_bits(&validity_bytes, bit_offset, row_count);
        let window = BitMaskSlice {
            bytes: &validity_bytes,
            bit_offset,
            ones_count,
        };

        for width in 1_usize..=32 {
            let stored_width = ValueWidth::new(u32::try_from(width).unwrap()).unwrap();
            let (raw, streams) = split_decimal_fixture(width);
            let output = if width <= 16 {
                DecimalWidth::Sixteen
            } else {
                DecimalWidth::ThirtyTwo
            };
            let out_size = output.value_width().bytes_usize();
            let mut dst = vec![0xCC_u8; row_count * out_size];
            let mut staging = Vec::new();
            let mut cursor = 7_usize;
            decode_decimal_slots(
                output,
                SlotValidity::Mixed(window),
                &mut dst,
                &mut staging,
                |dense| {
                    let take = dense.len() / out_size;
                    convert_split_decimals(&streams, stored_width, cursor, output, dense);
                    cursor += take;
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(cursor, 7 + ones_count as usize);
            let mut dense_idx = 7_usize;
            for row in 0..row_count {
                let bit = bit_offset + row;
                let is_valid = (validity_bytes[bit >> 3] >> (bit & 7)) & 1 != 0;
                if is_valid {
                    let val = &raw[dense_idx * width..][..width];
                    dense_idx += 1;
                    match output {
                        DecimalWidth::Sixteen => {
                            assert_eq!(dst[row * 16..][..16], reference_128(val));
                        }
                        DecimalWidth::ThirtyTwo => {
                            assert_eq!(dst[row * 32..][..32], reference_256(val));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn convert_decimals_bulk_and_tail_boundaries() {
        for value_size in [1_usize, 8, 9, 16, 17, 32] {
            // Counts specifically hitting `count == 0`, `1`, `src.len() < SIZE`,
            // `src.len() == SIZE`, and just above `SIZE` for both 16 and 32 byte outputs.
            let mut counts = vec![0_usize, 1, 2];
            for size in [16_usize, 32] {
                let exact = size.div_ceil(value_size);
                counts.extend([exact.saturating_sub(1), exact, exact + 1, exact + 2]);
            }
            for count in counts {
                check_fixed(
                    &bytes(count * value_size, (value_size * 97 + count) as u64),
                    value_size,
                );
            }
        }
    }

    #[test]
    fn delta_byte_array_decimal_too_wide_does_not_truncate_size() {
        use crate::encoding::delta_binary_packed::test_support::encode_i32_stream;

        // Construct a 1-value DELTA_BYTE_ARRAY section with prefix=1, suffix=i32::MAX
        // (total size = i32::MAX + 1 = 0x8000_0000), carried from a 1-byte `previous`.
        let mut section = encode_i32_stream(&[1]);
        section.extend_from_slice(&encode_i32_stream(&[i32::MAX]));
        let mut decoder = DeltaByteArrayDecoder::new(&section).unwrap();
        let mut previous = vec![0x01_u8];
        let mut dst = [0_u8; 16];
        let mut lengths = LengthBlocks::new();
        assert_eq!(
            decode_delta_byte_array_decimals::<16>(
                &mut decoder,
                &section,
                &mut previous,
                None,
                &mut dst,
                &mut lengths,
                convert_decimal_at_128,
            ),
            Err(PageReadError::DecimalTooWide {
                value_size: i32::MAX.cast_unsigned() + 1,
                value_size_max: 16,
            })
        );
    }
}
