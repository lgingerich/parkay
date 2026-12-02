//! Decoding `BYTE_STREAM_SPLIT` pages and streams: a page of `N` values of `W` bytes
//! stores them as `W` streams of `N` bytes, stream `j` holding byte `j` of every value,
//! so byte `j` of value `i` is at `j * N + i`. There is no header.
//!
//! Widths 4 and 8 (`INT32` and `FLOAT`, `INT64` and `DOUBLE`), and 2 and 16 (float16,
//! UUIDs and decimals) share one const-generic kernel ([`decode_byte_stream_split`]) that
//! LLVM turns into interleaving stores; any other width (`FIXED_LEN_BYTE_ARRAY`) uses the
//! run-time-width kernel ([`decode_byte_stream_split_width`]) and valid-run scatter
//! ([`spread_byte_stream_split_width`]).

use std::convert::Infallible;

use super::convert::{convert_fixed_decimals, decode_converted_rows};
use super::plain::advance_plain_fixed_values;
use super::{DecimalWidth, RowValidity, Step, Target, ValueWidth, values_size_error};
use crate::errors::DecodeError;
use crate::primitives::{ValidityWindow, decode_dense_blocks, for_each_valid_run};

/// Values a run-time-width kernel decodes at a time: each of a block's streams is read in
/// one pass, and the block's output stays in L1 for every pass at the widths a writer
/// uses (64 values of 16 bytes are 1 KiB).
const WIDTH_BLOCK_VALUE_COUNT: usize = 64;

/// Values a constant width of more than 8 bytes decodes at a time through its 4-byte
/// words on the stack (1 KiB of words at 16 bytes).
const WORD_BLOCK_VALUE_COUNT: usize = 64;

/// The most 4-byte words a value of a constant width has (16 bytes).
const WORD_COUNT_MAX: usize = 4;

/// Stored values a converted step decodes onto the stack at a time before converting
/// them: 4 KiB at the widest stored decimal, 32 bytes.
const CONVERT_BLOCK_VALUE_COUNT: usize = 128;

/// What a read writes for a `BYTE_STREAM_SPLIT` page's values, settled from the chunk's
/// values when the page's header is parsed: only fixed-width values are stored split.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SplitValues {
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
pub(crate) struct SplitCursor {
    /// Dense values read or skipped.
    cursor: u32,
    values: SplitValues,
}

impl SplitCursor {
    /// A cursor at the first of a page's `values`.
    pub(crate) const fn new(values: SplitValues) -> Self {
        Self { cursor: 0, values }
    }

    /// Passes over `valid_count` values of `streams`, the values section of a page of
    /// `page_value_count` rows: a cursor advance, checked as a PLAIN one is.
    pub(crate) fn skip(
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
    pub(crate) fn check_page_end(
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
    pub(crate) fn decode_step(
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
    match row_validity {
        RowValidity::AllValid => match width {
            2 => _ = decode_split_values::<2>(streams, start, dst),
            4 => _ = decode_split_values::<4>(streams, start, dst),
            8 => _ = decode_split_values::<8>(streams, start, dst),
            16 => _ = decode_split_values::<16>(streams, start, dst),
            _ => decode_byte_stream_split_width(streams, width, start, dst),
        },
        RowValidity::AllNull => {}
        RowValidity::Mixed(window) => match width {
            2 => decode_split_blocks::<2>(streams, start, window, dst),
            4 => decode_split_blocks::<4>(streams, start, window, dst),
            8 => decode_split_blocks::<8>(streams, start, window, dst),
            16 => decode_split_blocks::<16>(streams, start, window, dst),
            _ => spread_byte_stream_split_width(streams, width, start, window, dst),
        },
    }
}

/// Decodes the valid rows of `window` from value `start` of `streams` into `dst`, `W`
/// bytes a row, a block at a time: onto the stack, then spread over the block's rows.
///
/// Kept out of line: the block is on the stack, and inlined into the per-step page read
/// that frame would be carried by every other step too.
#[inline(never)]
fn decode_split_blocks<const W: usize>(
    streams: &[u8],
    start: usize,
    window: ValidityWindow<'_>,
    dst: &mut [u8],
) {
    let mut next = start;
    let decoded = decode_dense_blocks::<W, Infallible>(window, dst, |dense| {
        next += decode_split_values::<W>(streams, next, dense);
        Ok(())
    });
    match decoded {
        Ok(()) => {}
        Err(never) => match never {},
    }
}

/// Decodes as many values from value `start` of `streams` as `dst` holds, `W` bytes
/// each, and returns how many.
fn decode_split_values<const W: usize>(streams: &[u8], start: usize, dst: &mut [u8]) -> usize {
    let (values, rest) = dst.as_chunks_mut::<W>();
    debug_assert_eq!(rest.len(), 0);
    decode_byte_stream_split::<W>(streams, start, values);
    values.len()
}

/// Decodes the decimals from value `start` of `streams`, `stored_width` bytes each, onto
/// the stack a block at a time, and converts each block into `dst`, `output` bytes a
/// value.
fn convert_split_decimals(
    streams: &[u8],
    stored_width: ValueWidth,
    start: usize,
    output: DecimalWidth,
    dst: &mut [u8],
) {
    let width = stored_width.bytes_usize();
    let output_size = output.value_width().bytes_usize();
    // A stored decimal is no wider than its output (`Chunk::new`), at most 32 bytes.
    let mut block = [0_u8; CONVERT_BLOCK_VALUE_COUNT * 32];
    let mut next = start;
    for outputs in dst.chunks_mut(CONVERT_BLOCK_VALUE_COUNT * output_size) {
        let count = outputs.len() / output_size;
        let stored = &mut block[..count * width];
        decode_byte_stream_split_width(streams, width, next, stored);
        convert_fixed_decimals(stored, stored_width, output, outputs);
        next += count;
    }
}

/// Decodes the `dst.len()` values from value `start` of `streams`, `W` streams of
/// `streams.len() / W` bytes, into `dst`.
///
/// One byte store a stream, which LLVM turns into interleaving stores on aarch64: `st2`
/// and `st4` for `W` of 2 and 4, and table shuffles with `trn2` for 8. For 16 the same
/// loop stays scalar, so it is decoded in two stages: its 4-byte words a block at a time
/// (`st4` of bytes), then the words interleaved (`st4` of 32-bit lanes). Measured on
/// `flba16_split`: -73.8% against the run-time-width kernel. The same two stages for 8
/// (`st2` of 32-bit lanes) were +118.9% slower than the shuffles on `double_split`, so 8
/// keeps the plain loop.
///
/// # Panics
///
/// Panics if `W` is above 16, or wider than 8 bytes and not a multiple of 4, if
/// `streams` is not a whole number of values, or if the values asked for run past the end
/// of the streams.
pub(crate) fn decode_byte_stream_split<const W: usize>(
    streams: &[u8],
    start: usize,
    dst: &mut [[u8; W]],
) {
    assert!(streams.len().is_multiple_of(W));
    let stream_size = streams.len() / W;
    let count = dst.len();
    assert!(start <= stream_size);
    assert!(count <= stream_size - start);
    let lanes: [&[u8]; W] =
        std::array::from_fn(|byte| &streams[byte * stream_size + start..][..count]);
    if W <= 8 {
        for (index, value) in dst.iter_mut().enumerate() {
            for byte in 0..W {
                value[byte] = lanes[byte][index];
            }
        }
        return;
    }
    assert!(W.is_multiple_of(4));
    let word_count = W / 4;
    assert!(word_count <= WORD_COUNT_MAX);
    let mut words = [[[0_u8; 4]; WORD_BLOCK_VALUE_COUNT]; WORD_COUNT_MAX];
    for (block_index, block) in dst.chunks_mut(WORD_BLOCK_VALUE_COUNT).enumerate() {
        let block_start = block_index * WORD_BLOCK_VALUE_COUNT;
        let block_count = block.len();
        for (word_index, block_words) in words[..word_count].iter_mut().enumerate() {
            let word_lanes: [&[u8]; 4] = std::array::from_fn(|byte| {
                &lanes[word_index * 4 + byte][block_start..block_start + block_count]
            });
            for (index, word) in block_words[..block_count].iter_mut().enumerate() {
                for byte in 0..4 {
                    word[byte] = word_lanes[byte][index];
                }
            }
        }
        for (index, value) in block.iter_mut().enumerate() {
            for (word_index, block_words) in words[..word_count].iter().enumerate() {
                value[word_index * 4..word_index * 4 + 4].copy_from_slice(&block_words[index]);
            }
        }
    }
}

/// Decodes the `dst.len() / width` values from value `start` of `streams`, `width`
/// streams of `streams.len() / width` bytes, into `dst`: the counterpart of
/// [`decode_byte_stream_split`] for a width known only at run time.
///
/// # Panics
///
/// Panics if `width` is `0`, if `streams` or `dst` is not a whole number of values, or if
/// the values asked for run past the end of the streams.
pub(crate) fn decode_byte_stream_split_width(
    streams: &[u8],
    width: usize,
    start: usize,
    dst: &mut [u8],
) {
    let stream_size = check_width_streams(streams, width, start, dst.len());
    decode_width_values(streams, stream_size, width, start, dst);
}

/// Decodes `validity.valid_count` values from value `start` of `streams` (as
/// [`decode_byte_stream_split_width`] reads them) into the rows of `dst`, `width` bytes
/// each, whose bit in `validity` is `1`: each run of valid rows straight from the
/// streams. Null rows' bytes in `dst` are left as they are.
///
/// # Panics
///
/// Panics if `width` is `0`, if `streams` or `dst` is not a whole number of values, if
/// the valid values run past the end of the streams, or if `validity` is shorter than the
/// rows.
pub(crate) fn spread_byte_stream_split_width(
    streams: &[u8],
    width: usize,
    start: usize,
    validity: ValidityWindow<'_>,
    dst: &mut [u8],
) {
    let valid_count = validity.valid_count as usize;
    let stream_size = check_width_streams(streams, width, start, valid_count * width);
    assert!(dst.len().is_multiple_of(width));
    let row_count = dst.len() / width;
    assert!((validity.bit_offset + row_count).div_ceil(8) <= validity.bytes.len());
    let decoded = for_each_valid_run(
        validity.bytes,
        validity.bit_offset,
        row_count,
        |dense, row, count| {
            let rows = &mut dst[row * width..(row + count) * width];
            decode_width_values(streams, stream_size, width, start + dense, rows);
        },
    );
    debug_assert_eq!(decoded, valid_count);
}

/// Checks that `streams` holds `width`-byte values and that the values of `dst_size`
/// bytes from value `start` are in it, and returns the size of each stream.
fn check_width_streams(streams: &[u8], width: usize, start: usize, dst_size: usize) -> usize {
    assert_ne!(width, 0);
    assert!(streams.len().is_multiple_of(width));
    assert!(dst_size.is_multiple_of(width));
    let stream_size = streams.len() / width;
    assert!(start <= stream_size);
    assert!(dst_size / width <= stream_size - start);
    stream_size
}

/// Decodes the `dst.len() / width` values from value `start` of `streams`, each stream
/// `stream_size` bytes, into `dst`, a block of values at a time and one stream at a time
/// within a block: a contiguous read and a strided write per stream.
fn decode_width_values(
    streams: &[u8],
    stream_size: usize,
    width: usize,
    start: usize,
    dst: &mut [u8],
) {
    let block_size = WIDTH_BLOCK_VALUE_COUNT * width;
    // Bounded: every pass decodes at least one value.
    for (block_index, block) in dst.chunks_mut(block_size).enumerate() {
        let block_start = start + block_index * WIDTH_BLOCK_VALUE_COUNT;
        let count = block.len() / width;
        for byte in 0..width {
            let stream = &streams[byte * stream_size + block_start..][..count];
            let outputs = block[byte..].iter_mut().step_by(width);
            for (output, &input) in outputs.zip(stream) {
                *output = input;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::count_ones_bits;

    /// `count` values of `width` bytes split into streams, from a seed.
    fn split(values: &[u8], width: usize) -> Vec<u8> {
        let count = values.len() / width;
        let mut streams = vec![0_u8; values.len()];
        for (index, value) in values.chunks_exact(width).enumerate() {
            for (byte, &input) in value.iter().enumerate() {
                streams[byte * count + index] = input;
            }
        }
        streams
    }

    /// What decoding value after value, byte after byte, gives.
    fn reference(streams: &[u8], width: usize, start: usize, count: usize) -> Vec<u8> {
        let stream_size = streams.len() / width;
        (start..start + count)
            .flat_map(|index| (0..width).map(move |byte| streams[byte * stream_size + index]))
            .collect()
    }

    fn values(count: usize, width: usize, seed: u8) -> Vec<u8> {
        (0..count * width)
            .map(|index| u8::try_from(index % 251).unwrap().wrapping_mul(seed) ^ 0x5A)
            .collect()
    }

    fn decode_with(width: usize, streams: &[u8], start: usize, dst: &mut [u8]) {
        match width {
            2 => decode_byte_stream_split::<2>(streams, start, dst.as_chunks_mut().0),
            4 => decode_byte_stream_split::<4>(streams, start, dst.as_chunks_mut().0),
            8 => decode_byte_stream_split::<8>(streams, start, dst.as_chunks_mut().0),
            16 => decode_byte_stream_split::<16>(streams, start, dst.as_chunks_mut().0),
            _ => decode_byte_stream_split_width(streams, width, start, dst),
        }
    }

    fn check(width: usize, value_count: usize, start: usize, count: usize) {
        let written = values(value_count, width, 37);
        let streams = split(&written, width);
        let expected = reference(&streams, width, start, count);
        assert_eq!(expected, written[start * width..(start + count) * width]);
        let mut dst = vec![0xCC_u8; count * width];
        decode_with(width, &streams, start, &mut dst);
        assert_eq!(
            dst, expected,
            "width {width}, {value_count} values, {start}+{count}"
        );
        // The run-time-width kernel agrees at the constant widths too.
        let mut dst_width = vec![0xCC_u8; count * width];
        decode_byte_stream_split_width(&streams, width, start, &mut dst_width);
        assert_eq!(dst_width, expected, "width {width} at run time");
    }

    #[test]
    fn decoding_matches_a_value_by_value_reference_at_every_alignment() {
        for width in (1..=33).chain([4, 8]) {
            for value_count in [0, 1, 7, 64, 65, 200] {
                for start in [0, 1, 3, 63, 64, value_count / 2, value_count] {
                    if start > value_count {
                        continue;
                    }
                    for count in [0, 1, 2, 9, 63, 64, 65, value_count - start] {
                        if count <= value_count - start {
                            check(width, value_count, start, count);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn decoding_nothing_from_no_streams_writes_nothing() {
        for width in [1, 2, 4, 8, 16] {
            check(width, 0, 0, 0);
        }
        let mut dst = [];
        let validity = ValidityWindow {
            bytes: &[],
            bit_offset: 0,
            valid_count: 0,
        };
        spread_byte_stream_split_width(&[], 3, 0, validity, &mut dst);
    }

    #[test]
    #[should_panic(expected = "assertion failed")]
    fn decoding_past_the_streams_panics() {
        let streams = [0_u8; 16];
        let mut dst = [[0_u8; 4]; 2];
        decode_byte_stream_split::<4>(&streams, 3, &mut dst);
    }

    #[test]
    #[should_panic(expected = "assertion failed")]
    fn decoding_past_the_streams_at_a_run_time_width_panics() {
        let streams = [0_u8; 18];
        let mut dst = [0_u8; 6];
        decode_byte_stream_split_width(&streams, 3, 5, &mut dst);
    }

    fn check_spread(
        width: usize,
        validity: &[u8],
        bit_offset: usize,
        row_count: usize,
        start: usize,
    ) {
        let valid_count = count_ones_bits(validity, bit_offset, row_count) as usize;
        let value_count = start + valid_count + 3;
        let streams = split(&values(value_count, width, 11), width);
        let dense = reference(&streams, width, start, valid_count);
        let mut dst = vec![0xCC_u8; row_count * width];
        let window = ValidityWindow {
            bytes: validity,
            bit_offset,
            valid_count: u32::try_from(valid_count).unwrap(),
        };
        spread_byte_stream_split_width(&streams, width, start, window, &mut dst);
        let mut dense_values = dense.chunks_exact(width);
        for (row, got) in dst.chunks_exact(width).enumerate() {
            let bit = bit_offset + row;
            if (validity[bit >> 3] >> (bit & 7)) & 1 == 1 {
                assert_eq!(Some(got), dense_values.next(), "width {width}, row {row}");
            } else {
                assert!(
                    got.iter().all(|&byte| byte == 0xCC),
                    "null row {row} written"
                );
            }
        }
        assert!(dense_values.next().is_none());
    }

    #[test]
    fn spreading_matches_a_row_by_row_reference() {
        let all_masks: Vec<u8> = (0_u8..=255).collect();
        let all_ones = vec![0xFF_u8; 40];
        let all_zeros = vec![0x00_u8; 40];
        for validity in [&all_masks, &all_ones, &all_zeros] {
            for width in [1, 2, 3, 12, 16, 33] {
                for bit_offset in [0, 1, 7, 8, 13] {
                    for row_count in [0, 1, 7, 56, 57, 130, 300] {
                        for start in [0, 5] {
                            check_spread(width, validity, bit_offset, row_count, start);
                        }
                    }
                }
            }
        }
    }

    proptest::proptest! {
        #[test]
        fn decoding_matches_a_value_by_value_reference(
            width in 1_usize..=33,
            value_count in 0_usize..300,
            start in proptest::prelude::any::<proptest::sample::Index>(),
            count in proptest::prelude::any::<proptest::sample::Index>(),
        ) {
            let start = start.index(value_count + 1);
            let count = count.index(value_count - start + 1);
            check(width, value_count, start, count);
        }

        #[test]
        fn spreading_matches_a_row_by_row_reference_on_random_validity(
            validity in proptest::collection::vec(proptest::prelude::any::<u8>(), 1..60),
            width in 1_usize..=33,
            bit_offset in 0_usize..8,
            start in 0_usize..9,
        ) {
            let row_count = validity.len() * 8 - bit_offset;
            check_spread(width, &validity, bit_offset, row_count, start);
        }
    }
}
