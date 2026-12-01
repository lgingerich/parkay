//! The drivers for rows with nulls whose values are decoded rather than copied: a block
//! of dense (non-null) values is decoded onto the stack, then spread over the block's
//! rows. One driver for fixed-width values, used by converted values, `BYTE_STREAM_SPLIT`,
//! and `DELTA_BINARY_PACKED`, and one for one-bit values, used by `RLE` booleans.
//!
//! PLAIN values with nulls are spread straight from the page (`plain.rs`), and
//! dictionary indices are gathered while spreading (`dictionary.rs`); neither comes here.

use crate::kernel::{Bits, BitsMut, ValidityWindow, count_ones_bits, spread_bits, spread_values};

/// Bytes of fixed-width output a step with nulls decodes at a time. The block is sized in
/// bytes, so each width's rows amortize the per-block cost alike, and it stays in L1.
const DENSE_BLOCK_SIZE: usize = 16 << 10;

/// Bytes of one-bit values a step with nulls decodes at a time: the bits of 2,048 rows.
/// The block is zeroed once a step, so it is kept small.
const DENSE_BIT_BLOCK_SIZE: usize = 256;

/// Writes the valid rows of `window` into `dst`, `W` bytes a row, a block of rows at a
/// time: `decode_next` decodes as many of the next dense values as the slice it is given
/// holds, straight into a block's rows when the block has no nulls, and otherwise onto
/// the stack, which is then spread over the block's rows.
pub(super) fn decode_dense_blocks<const W: usize, E>(
    window: ValidityWindow<'_>,
    dst: &mut [u8],
    mut decode_next: impl FnMut(&mut [u8]) -> Result<(), E>,
) -> Result<(), E> {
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
        let block_window = ValidityWindow {
            bytes: window.bytes,
            bit_offset,
            valid_count: count_ones_bits(window.bytes, bit_offset, block_rows),
        };
        let valid_count = block_window.valid_count as usize;
        let block_dst = &mut dst[block_start * W..(block_start + block_rows) * W];
        if valid_count == block_rows {
            decode_next(block_dst)?;
        } else if valid_count > 0 {
            let dense = &mut block[..valid_count * W];
            decode_next(dense)?;
            spread_values::<W>(dense, block_window, block_dst);
        } else {
            // Every row of the block is null: nothing to decode.
        }
    }
    Ok(())
}

/// Writes the valid rows of `window`, of `row_count` rows, into the bitmap `dst`, a block
/// of rows at a time: `decode_next` decodes the next dense bits, as many as it is asked
/// for, into the bitmap it is given, straight into a block's rows when the block has no
/// nulls, and otherwise onto the stack, which is then deposited among the block's rows (a
/// null row gets a `0` bit).
pub(super) fn decode_dense_bit_blocks<E>(
    window: ValidityWindow<'_>,
    dst: &mut BitsMut<'_>,
    row_count: usize,
    mut decode_next: impl FnMut(BitsMut<'_>, u32) -> Result<(), E>,
) -> Result<(), E> {
    let block_row_count = DENSE_BIT_BLOCK_SIZE * 8;
    let mut block = [0_u8; DENSE_BIT_BLOCK_SIZE];
    // Bounded: every pass moves `block_start` forward by a block of rows.
    for block_start in (0..row_count).step_by(block_row_count) {
        let block_rows = (row_count - block_start).min(block_row_count);
        let bit_offset = window.bit_offset + block_start;
        let block_window = ValidityWindow {
            bytes: window.bytes,
            bit_offset,
            valid_count: count_ones_bits(window.bytes, bit_offset, block_rows),
        };
        let valid_count = block_window.valid_count;
        let block_dst = BitsMut {
            bytes: &mut *dst.bytes,
            bit_offset: dst.bit_offset + block_start,
        };
        if valid_count as usize == block_rows {
            decode_next(block_dst, valid_count)?;
        } else {
            // A block of nothing but nulls decodes no bits, and its rows get `0` bits.
            let block_bits = BitsMut {
                bytes: &mut block,
                bit_offset: 0,
            };
            decode_next(block_bits, valid_count)?;
            let dense = Bits {
                bytes: &block,
                bit_offset: 0,
            };
            spread_bits(dense, block_window, block_dst, block_rows);
        }
    }
    Ok(())
}
