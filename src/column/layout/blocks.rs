//! Single canonical nullable dense-block staging drivers for Arrow layout materialization.
//!
//! Every encoding or conversion that decodes dense fixed-width values (`ALP`,
//! `DELTA_BINARY_PACKED`, `BYTE_STREAM_SPLIT`, 16-byte `DELTA_BYTE_ARRAY`, `INT96` and
//! decimal conversions) or dense one-bit values (`RLE` `BOOLEAN`) shares these two
//! drivers:
//! - [`decode_nullable_fixed_blocks`]
//! - [`decode_nullable_bit_blocks`]
//!
//! On `RowValidity::AllValid`, values decode straight into the caller's output with zero
//! staging; on `RowValidity::AllNull`, nothing is decoded; on `RowValidity::Mixed`, an
//! out-of-line (`#[inline(never)]`) block loop stages dense values onto an L1-sized stack
//! block and spreads them over the block's rows via `crate::primitives::{spread_values,
//! spread_bits}`. Keeping the mixed-block loops out of line isolates the 16 KiB / 256 B
//! stack frames so `ActivePage::read` does not carry them on required or PLAIN steps.

use super::RowValidity;
use crate::primitives::{BitMaskSlice, Bits, BitsMut, count_ones_bits, spread_bits, spread_values};

/// Bytes of fixed-width output a step with nulls decodes at a time. The block is sized in
/// bytes, so each width's rows amortize the per-block cost alike, and it stays in L1.
const DENSE_BLOCK_SIZE: usize = 16 << 10;

/// Bytes of one-bit values a step with nulls decodes at a time: the bits of 2,048 rows.
/// The block is zeroed once a step, so it is kept small.
const DENSE_BIT_BLOCK_SIZE: usize = 256;

/// Decodes one step's `W`-byte fixed-width rows into `dst` according to `row_validity`:
/// straight into `dst` when all valid, a no-op when all null, and staged in L1-sized
/// dense blocks spread over null rows when mixed.
#[inline]
pub(super) fn decode_nullable_fixed_blocks<const W: usize, E>(
    row_validity: RowValidity<'_>,
    dst: &mut [u8],
    mut decode_dense: impl FnMut(&mut [u8]) -> Result<(), E>,
) -> Result<(), E> {
    match row_validity {
        RowValidity::AllValid => decode_dense(dst),
        RowValidity::AllNull => Ok(()),
        RowValidity::Mixed(window) => {
            decode_mixed_fixed_blocks::<W, E, _>(window, dst, decode_dense)
        }
    }
}

/// Writes the valid rows of `window` into `dst`, `W` bytes a row, a block of rows at a
/// time: `decode_dense` decodes as many of the next dense values as the slice it is given
/// holds, straight into a block's rows when the block has no nulls, and otherwise onto
/// the stack, which is then spread over the block's rows.
///
/// Kept out of line so the 16 KiB staging block stays off `ActivePage::read`'s stack on
/// non-nullable and PLAIN steps.
#[inline(never)]
fn decode_mixed_fixed_blocks<const W: usize, E, F>(
    window: BitMaskSlice<'_>,
    dst: &mut [u8],
    mut decode_dense: F,
) -> Result<(), E>
where
    F: FnMut(&mut [u8]) -> Result<(), E>,
{
    let row_count = dst.len() / W;
    let block_row_count = const { DENSE_BLOCK_SIZE / W };
    // Note: the block is zeroed once a step, 16 KiB whatever the step's rows take: about
    // twice the output of a 1,024-row `INT96` batch, and four times that of a 1,024-row
    // batch of `BYTE_STREAM_SPLIT` floats; in 8,192-row batches the zeroing was 8.4% of
    // `float_split_nullable_half`. A 4 KiB block, zeroing a quarter of that, measured
    // slower on all but that entry (more blocks a step: `docs/perf/column-read.md`). If
    // the zeroing matters, stage in a reader-owned buffer instead, or spread forward in
    // place from the tail of `dst`.
    let mut block = [0_u8; DENSE_BLOCK_SIZE];
    // Bounded: every pass moves `block_start` forward by a block of rows.
    for block_start in (0..row_count).step_by(block_row_count) {
        let block_rows = (row_count - block_start).min(block_row_count);
        let bit_offset = window.bit_offset + block_start;
        let block_window = BitMaskSlice {
            bytes: window.bytes,
            bit_offset,
            ones_count: count_ones_bits(window.bytes, bit_offset, block_rows),
        };
        let valid_count = block_window.ones_count as usize;
        let block_dst = &mut dst[block_start * W..(block_start + block_rows) * W];
        if valid_count == block_rows {
            decode_dense(block_dst)?;
        } else if valid_count > 0 {
            let dense = &mut block[..valid_count * W];
            decode_dense(dense)?;
            spread_values::<W>(dense, block_window, block_dst);
        } else {
            // Every row of the block is null: nothing to decode.
        }
    }
    Ok(())
}

/// Decodes one step's `row_count` one-bit rows into the bitmap `dst` according to
/// `row_validity`: straight into `dst` when all valid, a no-op when all null, and staged
/// in 256-byte dense bit blocks deposited over null rows (which get `0` bits) when mixed.
#[inline]
pub(super) fn decode_nullable_bit_blocks<E>(
    row_validity: RowValidity<'_>,
    mut dst: BitsMut<'_>,
    row_count: u32,
    mut decode_dense: impl FnMut(BitsMut<'_>, u32) -> Result<(), E>,
) -> Result<(), E> {
    match row_validity {
        RowValidity::AllValid => decode_dense(dst, row_count),
        RowValidity::AllNull => Ok(()),
        RowValidity::Mixed(window) => {
            decode_mixed_bit_blocks(window, &mut dst, row_count as usize, decode_dense)
        }
    }
}

/// Writes the valid rows of `window`, of `row_count` rows, into the bitmap `dst`, a block
/// of rows at a time: `decode_dense` decodes the next dense bits, as many as it is asked
/// for, into the bitmap it is given, straight into a block's rows when the block has no
/// nulls, and otherwise onto the stack, which is then deposited among the block's rows (a
/// null row gets a `0` bit).
///
/// Kept out of line so the 256-byte staging block stays off `ActivePage::read`'s stack.
#[inline(never)]
fn decode_mixed_bit_blocks<E, F>(
    window: BitMaskSlice<'_>,
    dst: &mut BitsMut<'_>,
    row_count: usize,
    mut decode_dense: F,
) -> Result<(), E>
where
    F: FnMut(BitsMut<'_>, u32) -> Result<(), E>,
{
    let block_row_count = DENSE_BIT_BLOCK_SIZE * 8;
    let mut block = [0_u8; DENSE_BIT_BLOCK_SIZE];
    // Bounded: every pass moves `block_start` forward by a block of rows.
    for block_start in (0..row_count).step_by(block_row_count) {
        let block_rows = (row_count - block_start).min(block_row_count);
        let bit_offset = window.bit_offset + block_start;
        let block_window = BitMaskSlice {
            bytes: window.bytes,
            bit_offset,
            ones_count: count_ones_bits(window.bytes, bit_offset, block_rows),
        };
        let valid_count = block_window.ones_count;
        let block_dst = BitsMut {
            bytes: &mut *dst.bytes,
            bit_offset: dst.bit_offset + block_start,
        };
        if valid_count as usize == block_rows {
            decode_dense(block_dst, valid_count)?;
        } else {
            // A block of nothing but nulls decodes no bits, and its rows get `0` bits.
            let block_bits = BitsMut {
                bytes: &mut block,
                bit_offset: 0,
            };
            decode_dense(block_bits, valid_count)?;
            let dense = Bits {
                bytes: &block,
                bit_offset: 0,
            };
            spread_bits(dense, block_window, block_dst, block_rows);
        }
    }
    Ok(())
}
