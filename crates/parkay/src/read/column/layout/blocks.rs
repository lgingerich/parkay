//! Single canonical nullable dense-block staging drivers for Arrow layout materialization.
//!
//! Every encoding or conversion that decodes dense fixed-width values (`ALP`,
//! `DELTA_BINARY_PACKED`, `BYTE_STREAM_SPLIT`, 16-byte `DELTA_BYTE_ARRAY`, `INT96` and
//! decimal conversions) or dense one-bit values (`RLE` `BOOLEAN`) shares these two
//! drivers:
//! - [`decode_nullable_fixed_blocks`]
//! - [`decode_nullable_bit_blocks`]
//!
//! On `SlotValidity::AllValid`, values decode straight into the caller's output with zero
//! staging; on `SlotValidity::AllNull`, nothing is decoded; on `SlotValidity::Mixed`, an
//! out-of-line (`#[inline(never)]`) block loop stages dense values in a reusable
//! reader-owned 16 KiB buffer (fixed-width) or a 256 B stack block (bits) and spreads
//! them over the block's rows via `crate::primitives::{spread_values, spread_bits}`.
//! Keeping the mixed-block loops out of line isolates the mixed staging paths so
//! `ActivePage::read` does not carry them on required or PLAIN steps.

use super::SlotValidity;
use crate::primitives::{
    BitMaskSlice, Bits, BitsMut, count_ones_bits, fill_bits, spread_bits, spread_values,
};

/// Bytes of fixed-width output a step with nulls decodes at a time. The block is sized in
/// bytes, so each width's rows amortize the per-block cost alike, and it stays in L1.
pub(super) const DENSE_BLOCK_SIZE: usize = 16 << 10;

/// Returns a mutable slice of `size` bytes from `staging`, lazily growing it once on
/// first use and never clearing or re-zeroing it on subsequent steps.
#[inline]
pub(super) fn ensure_dense_staging(staging: &mut Vec<u8>, size: usize) -> &mut [u8] {
    if staging.len() < size {
        grow_dense_staging(staging, size);
    }
    &mut staging[..size]
}

#[cold]
#[inline(never)]
fn grow_dense_staging(staging: &mut Vec<u8>, size: usize) {
    staging.resize(size, 0);
}

/// Bytes of one-bit values a step with nulls decodes at a time: the bits of 2,048 rows.
/// The block is zeroed once a step, so it is kept small.
const DENSE_BIT_BLOCK_SIZE: usize = 256;

/// Decodes one step's `W`-byte fixed-width rows into `dst` according to `slot_validity`:
/// straight into `dst` when all valid, a no-op when all null, and staged in L1-sized
/// dense blocks in `dense_staging` spread over null rows when mixed.
#[inline]
pub(in crate::read::column) fn decode_nullable_fixed_blocks<const W: usize, E>(
    slot_validity: SlotValidity<'_>,
    dst: &mut [u8],
    dense_staging: &mut Vec<u8>,
    mut decode_dense: impl FnMut(&mut [u8]) -> Result<(), E>,
) -> Result<(), E> {
    match slot_validity {
        SlotValidity::AllValid => decode_dense(dst),
        SlotValidity::AllNull => Ok(()),
        SlotValidity::Mixed(window) => {
            decode_mixed_fixed_blocks::<W, E, _>(window, dst, dense_staging, decode_dense)
        }
    }
}

/// Writes the valid rows of `window` into `dst`, `W` bytes a row, a block of rows at a
/// time: `decode_dense` decodes as many of the next dense values as the slice it is given
/// holds, straight into a block's rows when the block has no nulls, and otherwise into
/// `dense_staging`, which is then spread over the block's rows.
///
/// Kept out of line so the mixed staging loop stays out of `ActivePage::read` on
/// non-nullable and PLAIN steps.
#[inline(never)]
fn decode_mixed_fixed_blocks<const W: usize, E, F>(
    window: BitMaskSlice<'_>,
    dst: &mut [u8],
    dense_staging: &mut Vec<u8>,
    mut decode_dense: F,
) -> Result<(), E>
where
    F: FnMut(&mut [u8]) -> Result<(), E>,
{
    let row_count = dst.len() / W;
    let block_row_count = const { DENSE_BLOCK_SIZE / W };
    let block = ensure_dense_staging(dense_staging, DENSE_BLOCK_SIZE);
    // Bounded: every pass moves `block_start` forward by a block of rows.
    for block_start in (0..row_count).step_by(block_row_count) {
        let block_rows = (row_count - block_start).min(block_row_count);
        let bit_offset = window.bit_offset + block_start;
        let ones_count = if block_rows == row_count {
            window.ones_count
        } else {
            count_ones_bits(window.bytes, bit_offset, block_rows)
        };
        let block_window = BitMaskSlice {
            bytes: window.bytes,
            bit_offset,
            ones_count,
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
/// `slot_validity`: straight into `dst` when all valid, a no-op when all null, and staged
/// in 256-byte dense bit blocks deposited over null rows (which get `0` bits) when mixed.
#[inline]
pub(in crate::read::column) fn decode_nullable_bit_blocks<E>(
    slot_validity: SlotValidity<'_>,
    mut dst: BitsMut<'_>,
    row_count: u32,
    mut decode_dense: impl FnMut(BitsMut<'_>, u32) -> Result<(), E>,
) -> Result<(), E> {
    match slot_validity {
        SlotValidity::AllValid => decode_dense(dst, row_count),
        SlotValidity::AllNull => Ok(()),
        SlotValidity::Mixed(window) => {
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
    if window.ones_count == 0
        && let Ok(count) = u32::try_from(row_count)
    {
        fill_bits(
            BitsMut {
                bytes: &mut *dst.bytes,
                bit_offset: dst.bit_offset,
            },
            count,
            false,
        );
        return Ok(());
    }
    if window.ones_count as usize == row_count {
        let whole_dst = BitsMut {
            bytes: &mut *dst.bytes,
            bit_offset: dst.bit_offset,
        };
        return decode_dense(whole_dst, window.ones_count);
    }
    let block_row_count = DENSE_BIT_BLOCK_SIZE * 8;
    let mut block = [0_u8; DENSE_BIT_BLOCK_SIZE];
    // Bounded: every pass moves `block_start` forward by a block of rows.
    for block_start in (0..row_count).step_by(block_row_count) {
        let block_rows = (row_count - block_start).min(block_row_count);
        let bit_offset = window.bit_offset + block_start;
        let ones_count = if block_rows == row_count {
            window.ones_count
        } else {
            count_ones_bits(window.bytes, bit_offset, block_rows)
        };
        let block_window = BitMaskSlice {
            bytes: window.bytes,
            bit_offset,
            ones_count,
        };
        let valid_count = block_window.ones_count;
        let block_dst = BitsMut {
            bytes: &mut *dst.bytes,
            bit_offset: dst.bit_offset + block_start,
        };
        if valid_count as usize == block_rows {
            decode_dense(block_dst, valid_count)?;
        } else if valid_count == 0 {
            // `block_rows <= DENSE_BIT_BLOCK_SIZE * 8 == 2048`.
            fill_bits(block_dst, u32::try_from(block_rows).unwrap_or(0), false);
        } else {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn bit_at(bytes: &[u8], index: usize) -> bool {
        (bytes[index >> 3] >> (index & 7)) & 1 != 0
    }

    /// A validity mask of `row_count` rows from bit `bit_offset`, row `row` valid when
    /// `is_valid(row)`.
    fn mask(bit_offset: usize, row_count: usize, is_valid: impl Fn(usize) -> bool) -> Vec<u8> {
        let mut bytes = vec![0_u8; (bit_offset + row_count).div_ceil(8)];
        for row in (0..row_count).filter(|&row| is_valid(row)) {
            let index = bit_offset + row;
            bytes[index >> 3] |= 1 << (index & 7);
        }
        bytes
    }

    fn window(bytes: &[u8], bit_offset: usize, row_count: usize) -> BitMaskSlice<'_> {
        BitMaskSlice {
            bytes,
            bit_offset,
            ones_count: count_ones_bits(bytes, bit_offset, row_count),
        }
    }

    #[test]
    fn fixed_rows_with_nulls_are_staged_a_block_at_a_time() {
        const W: usize = 4;
        let block_row_count = DENSE_BLOCK_SIZE / W;
        // A block of mixed rows, a block of valid rows, and a part block of nulls.
        let row_count = block_row_count * 2 + 100;
        let is_valid = |row: usize| match row / block_row_count {
            0 => !row.is_multiple_of(3),
            1 => true,
            _ => false,
        };
        let bit_offset = 3;
        let mask_bytes = mask(bit_offset, row_count, is_valid);
        let slot_validity = SlotValidity::Mixed(window(&mask_bytes, bit_offset, row_count));
        let mut dst = vec![0xEE_u8; row_count * W];
        let mut dense_staging = Vec::new();
        let mut calls = Vec::new();
        let mut next = 0_u32;
        let decoded = decode_nullable_fixed_blocks::<W, ()>(
            slot_validity,
            &mut dst,
            &mut dense_staging,
            |dense| {
                calls.push(dense.len() / W);
                for value in dense.as_chunks_mut::<W>().0 {
                    *value = next.to_le_bytes();
                    next += 1;
                }
                Ok(())
            },
        );
        assert_eq!(decoded, Ok(()));
        assert_eq!(dense_staging.len(), DENSE_BLOCK_SIZE);
        // The mixed block is staged, the valid one decoded in place, the null one skipped.
        let first_valid = (0..block_row_count).filter(|&row| is_valid(row)).count();
        assert_eq!(calls, [first_valid, block_row_count]);
        let mut dense_index = 0_u32;
        for (row, value) in dst.as_chunks::<W>().0.iter().enumerate() {
            if is_valid(row) {
                assert_eq!(*value, dense_index.to_le_bytes(), "row {row}");
                dense_index += 1;
            } else if row >= block_row_count * 2 {
                assert_eq!(*value, [0xEE; W], "row {row}");
            } else {
                // A null row among valid ones is unspecified.
            }
        }
    }

    #[test]
    fn whole_steps_of_fixed_rows_decode_in_place_or_not_at_all() {
        let mut dst = [0_u8; 8];
        let mut dense_staging = Vec::new();
        let mut calls = 0;
        let mut decode = |dense: &mut [u8]| {
            calls += 1;
            dense.fill(7);
            Ok::<(), ()>(())
        };
        assert_eq!(
            decode_nullable_fixed_blocks::<4, ()>(
                SlotValidity::AllNull,
                &mut dst,
                &mut dense_staging,
                &mut decode
            ),
            Ok(())
        );
        assert_eq!(dst, [0; 8]);
        assert_eq!(dense_staging.len(), 0);
        assert_eq!(
            decode_nullable_fixed_blocks::<4, ()>(
                SlotValidity::AllValid,
                &mut dst,
                &mut dense_staging,
                &mut decode
            ),
            Ok(())
        );
        assert_eq!(dst, [7; 8]);
        assert_eq!(calls, 1);
        assert_eq!(dense_staging.len(), 0);
        // A decoder's error ends the step.
        let mask_bytes = [0b0000_0001];
        let slot_validity = SlotValidity::Mixed(window(&mask_bytes, 0, 2));
        let decoded = decode_nullable_fixed_blocks::<4, u8>(
            slot_validity,
            &mut dst,
            &mut dense_staging,
            |_| Err(9),
        );
        assert_eq!(decoded, Err(9));
        // Subsequent mixed step reuses the exact same staging allocation without re-growing.
        let ptr_before = dense_staging.as_ptr();
        let cap_before = dense_staging.capacity();
        assert_eq!(
            decode_nullable_fixed_blocks::<4, ()>(
                slot_validity,
                &mut dst,
                &mut dense_staging,
                |dense| {
                    dense.fill(7);
                    Ok(())
                }
            ),
            Ok(())
        );
        assert_eq!(dense_staging.as_ptr(), ptr_before);
        assert_eq!(dense_staging.capacity(), cap_before);
    }

    #[test]
    fn bit_rows_with_nulls_are_staged_a_block_at_a_time() {
        let block_row_count = DENSE_BIT_BLOCK_SIZE * 8;
        let row_count = block_row_count * 2 + 50;
        let is_valid = |row: usize| match row / block_row_count {
            0 => row % 5 != 1,
            1 => true,
            _ => false,
        };
        let mask_offset = 6;
        let mask_bytes = mask(mask_offset, row_count, is_valid);
        let slot_validity = SlotValidity::Mixed(window(&mask_bytes, mask_offset, row_count));
        // Every bit set, so a bit written outside the step's rows shows.
        let dst_offset = 5;
        let mut dst = vec![0xFF_u8; (dst_offset + row_count).div_ceil(8) + 1];
        let mut calls = Vec::new();
        let mut next = 0_usize;
        let bits = BitsMut {
            bytes: &mut dst,
            bit_offset: dst_offset,
        };
        let row_count_u32 = u32::try_from(row_count).unwrap();
        let decoded =
            decode_nullable_bit_blocks::<()>(slot_validity, bits, row_count_u32, |dense, count| {
                calls.push(count);
                // Dense value `i` is `1` when `i` is even.
                for index in 0..count as usize {
                    let bit = dense.bit_offset + index;
                    let byte = &mut dense.bytes[bit >> 3];
                    if (next + index).is_multiple_of(2) {
                        *byte |= 1 << (bit & 7);
                    } else {
                        *byte &= !(1 << (bit & 7));
                    }
                }
                next += count as usize;
                Ok(())
            });
        assert_eq!(decoded, Ok(()));
        // A block of nulls skips `decode_dense` and fills its rows with `0` bits.
        let first_valid = (0..block_row_count).filter(|&row| is_valid(row)).count();
        let first_valid = u32::try_from(first_valid).unwrap();
        let block_rows = u32::try_from(block_row_count).unwrap();
        assert_eq!(calls, [first_valid, block_rows]);
        let mut dense_index = 0_usize;
        for row in 0..row_count {
            let expected = if is_valid(row) {
                dense_index += 1;
                (dense_index - 1).is_multiple_of(2)
            } else {
                false
            };
            assert_eq!(bit_at(&dst, dst_offset + row), expected, "row {row}");
        }
        // Bits ahead of the rows and bytes after their last byte are kept. The rest of
        // that byte is cleared, as every bitmap write leaves it (`BitCursor`).
        let end_bit = dst_offset + row_count;
        let end_byte = end_bit.div_ceil(8);
        for index in (0..dst_offset).chain(end_byte * 8..dst.len() * 8) {
            assert!(bit_at(&dst, index), "bit {index} outside the rows");
        }
        for index in end_bit..end_byte * 8 {
            assert!(!bit_at(&dst, index), "bit {index} after the rows");
        }
    }

    #[test]
    fn whole_steps_of_bit_rows_decode_in_place_or_not_at_all() {
        fn bits(bytes: &mut [u8]) -> BitsMut<'_> {
            BitsMut {
                bytes,
                bit_offset: 3,
            }
        }
        let mut dst = [0_u8; 2];
        let mut calls = Vec::new();
        let mut decode = |dense: BitsMut<'_>, count: u32| {
            calls.push((dense.bit_offset, count));
            Ok::<(), ()>(())
        };
        assert_eq!(
            decode_nullable_bit_blocks(SlotValidity::AllNull, bits(&mut dst), 10, &mut decode),
            Ok(())
        );
        assert_eq!(
            decode_nullable_bit_blocks(SlotValidity::AllValid, bits(&mut dst), 10, &mut decode),
            Ok(())
        );
        assert_eq!(calls, [(3, 10)]);
        let mask_bytes = [0b0000_0001, 0];
        let slot_validity = SlotValidity::Mixed(window(&mask_bytes, 0, 10));
        let decoded =
            decode_nullable_bit_blocks(slot_validity, bits(&mut dst), 10, |_, _| Err(9_u8));
        assert_eq!(decoded, Err(9));
    }
}
