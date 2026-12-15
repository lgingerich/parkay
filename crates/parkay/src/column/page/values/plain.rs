//! PLAIN values: fixed-width values and bits back to back, or length-prefixed byte arrays.

use crate::column::layout::byte_array::{
    ByteArrayOutput, decode_byte_array_slots, decode_plain_byte_arrays,
    decode_plain_byte_views_zero_copy,
};
use crate::column::layout::convert::decode_plain_converted_slots;
use crate::column::layout::{
    DenseByteArrays, PageEntries, SlotValidity, Step, StoredForm, ValuesDecode, ValuesTarget,
    advance_plain_bits, advance_plain_fixed_values, check_values_read, truncated_byte_arrays,
};
use crate::column::predicate::{FilterKind, InScratch, PreparedPredicate};
use crate::column::selection::RowSelectionMut;
use crate::encoding::plain::{next_plain_value, skip_plain_byte_arrays};
use crate::encoding::{ByteArrayTruncated, ValueWidth};
use crate::errors::PageReadError;
use crate::primitives::{
    BITS_AT_WINDOW, Bits, BitsMut, and_bits_in_place, bits_at, copy_bits, spread_bits,
    spread_values, spread_values_width,
};

/// Where a PLAIN page's reads are in its values section.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::column::page) struct PlainCursor {
    /// Dense values read or skipped for fixed-width values and bits, bytes for byte
    /// arrays.
    cursor: u32,
}

impl PlainCursor {
    /// A cursor at the first of a page's values.
    pub(in crate::column::page) const fn new() -> Self {
        Self { cursor: 0 }
    }

    /// Decodes one step's slots from `values`, the page's values section, into `target`:
    /// the one `match` a PLAIN step on what the chunk's values are.
    #[inline]
    pub(in crate::column::page) fn decode_step(
        &mut self,
        values: &[u8],
        decode: ValuesDecode,
        slot_validity: SlotValidity<'_>,
        target: ValuesTarget<'_>,
        page: PageEntries,
        dense_staging: &mut Vec<u8>,
    ) -> Result<Step, PageReadError> {
        let cursor = &mut self.cursor;
        let slot_count = target.slot_count;
        let value_count = slot_validity.value_count(slot_count);
        match decode {
            ValuesDecode::Fixed(value_width) => {
                let dst = target.values;
                let page_entry_count = page.count;
                decode_plain_fixed_slots(
                    cursor,
                    values,
                    value_width,
                    slot_validity,
                    dst,
                    page_entry_count,
                    slot_count,
                )?;
                Ok(Step::whole(slot_count, value_count, dst.len()))
            }
            ValuesDecode::Converted(conversion) => {
                let dst = target.values;
                decode_plain_converted_slots(
                    cursor,
                    values,
                    conversion,
                    slot_validity,
                    dst,
                    page.count,
                    dense_staging,
                )?;
                Ok(Step::whole(slot_count, value_count, dst.len()))
            }
            ValuesDecode::Bits => {
                let dst = BitsMut {
                    bytes: target.values,
                    bit_offset: target.bit_offset,
                };
                decode_plain_bit_slots(cursor, values, slot_validity, dst, page.count, slot_count)?;
                // A bitmap is handed whole to every step, so a step moves no values start.
                Ok(Step::whole(slot_count, value_count, 0))
            }
            ValuesDecode::ByteArray { validate_utf8, .. } => {
                if let Some(buf_idx) = target.borrowed_view_buffer_index {
                    decode_plain_byte_views_zero_copy(
                        cursor,
                        values,
                        slot_validity,
                        target.offsets,
                        slot_count,
                        buf_idx,
                        validate_utf8,
                        page.count,
                    )
                } else {
                    decode_byte_array_slots(slot_validity, target, validate_utf8, |output| {
                        decode_plain_dense_byte_arrays(cursor, values, output, page)
                    })
                }
            }
        }
    }

    /// Passes over `value_count` values, stored as `stored_form`, of `values`, the values
    /// section of a page of `page_entry_count` entries.
    pub(super) fn skip(
        &mut self,
        values: &[u8],
        value_count: u32,
        stored_form: StoredForm,
        page_entry_count: u32,
    ) -> Result<(), PageReadError> {
        let cursor = &mut self.cursor;
        match stored_form {
            StoredForm::Fixed(value_width) => {
                advance_plain_fixed_values(
                    cursor,
                    values,
                    value_count,
                    value_width,
                    page_entry_count,
                )?;
            }
            StoredForm::Bits => {
                advance_plain_bits(cursor, values, value_count, page_entry_count)?;
            }
            StoredForm::ByteArray => {
                // A page's bytes fit a `u32`: its header counts them in one.
                let values_size = u32::try_from(values.len()).unwrap_or(u32::MAX);
                let skipped = skip_plain_byte_arrays(&values[*cursor as usize..], value_count)
                    .map_err(|ByteArrayTruncated| {
                        truncated_byte_arrays(page_entry_count, values_size)
                    })?;
                *cursor += u32::try_from(skipped).unwrap_or(values_size - *cursor);
            }
        }
        Ok(())
    }

    /// Checks, at a page's last entry, that its entries read every byte of `values`, the
    /// PLAIN values section of a page of `page_entry_count` entries whose values are
    /// stored as `stored_form`.
    pub(in crate::column::page) fn check_page_end(
        self,
        stored_form: StoredForm,
        values: &[u8],
        page_entry_count: u32,
    ) -> Result<(), PageReadError> {
        check_values_read(
            stored_form.plain_size_read(self.cursor),
            values,
            page_entry_count,
        )
    }

    /// Evaluates `predicate` directly on raw PLAIN bytes in `values` over
    /// `selection.row_count()` dense (non-null) values without copying into staging
    /// buffers, combining the result into `selection` with bitwise AND.
    pub(super) fn eval_predicate(
        &mut self,
        values: &[u8],
        stored_form: StoredForm,
        page_entry_count: u32,
        predicate: &PreparedPredicate<'_>,
        in_scratch: &InScratch,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(), PageReadError> {
        match stored_form {
            StoredForm::Fixed(value_width) => self.eval_plain_fixed(
                values,
                stored_form,
                value_width,
                page_entry_count,
                predicate,
                in_scratch,
                selection,
            ),
            StoredForm::Bits => {
                self.eval_plain_bits(values, page_entry_count, predicate, selection)
            }
            StoredForm::ByteArray => self.eval_plain_byte_arrays(
                values,
                page_entry_count,
                predicate,
                in_scratch,
                selection,
            ),
        }
    }

    /// Evaluates a fixed-width PLAIN slice directly in 256-row blocks without copying into
    /// staging buffers, skipping unselected blocks in `O(1)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "zero-copy PLAIN fixed-width evaluator forwarding page cursor context"
    )]
    fn eval_plain_fixed(
        &mut self,
        values: &[u8],
        stored_form: StoredForm,
        value_width: ValueWidth,
        page_entry_count: u32,
        predicate: &PreparedPredicate<'_>,
        in_scratch: &InScratch,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(), PageReadError> {
        let row_count = selection.row_count();
        let mut done = 0_u32;
        while done < row_count {
            let block = (row_count - done).min(256);
            let range = advance_plain_fixed_values(
                &mut self.cursor,
                values,
                block,
                value_width,
                page_entry_count,
            )?;
            if selection.any_selected_in(done, block) {
                let mut match_mask = [0_u8; 32];
                predicate.eval_staged_block(
                    &values[range],
                    &[],
                    block,
                    stored_form,
                    in_scratch,
                    &mut match_mask,
                );
                selection.and_range(done, &match_mask, 0, block);
            }
            done += block;
        }
        Ok(())
    }

    /// Evaluates a PLAIN `BOOLEAN` bit stream directly against `selection` without staging.
    fn eval_plain_bits(
        &mut self,
        values: &[u8],
        page_entry_count: u32,
        predicate: &PreparedPredicate<'_>,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(), PageReadError> {
        let FilterKind::Boolean(target) = predicate.kind() else {
            debug_assert!(false, "PLAIN bit pushdown requires boolean predicate");
            return Ok(());
        };
        let row_count = selection.row_count();
        let start_bit = advance_plain_bits(&mut self.cursor, values, row_count, page_entry_count)?;
        if target {
            and_bits_in_place(
                selection.bits_mut(),
                Bits {
                    bytes: values,
                    bit_offset: start_bit,
                },
                row_count,
            );
        } else {
            let BitsMut {
                bytes: sel_bytes,
                bit_offset: sel_bit_offset,
            } = selection.bits_mut();
            let mut done = 0_u32;
            while done < row_count {
                let take = (row_count - done).min(BITS_AT_WINDOW as u32);
                let inverted = !bits_at(values, start_bit + done as usize);
                and_bits_in_place(
                    BitsMut {
                        bytes: sel_bytes,
                        bit_offset: sel_bit_offset + done as usize,
                    },
                    Bits {
                        bytes: &inverted.to_le_bytes(),
                        bit_offset: 0,
                    },
                    take,
                );
                done += take;
            }
        }
        Ok(())
    }

    /// Evaluates a PLAIN `BYTE_ARRAY` stream directly on borrowed slices without copying
    /// bytes or building offsets, skipping predicate evaluation on unselected rows.
    fn eval_plain_byte_arrays(
        &mut self,
        values: &[u8],
        page_entry_count: u32,
        predicate: &PreparedPredicate<'_>,
        in_scratch: &InScratch,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(), PageReadError> {
        let row_count = selection.row_count();
        let values_size = u32::try_from(values.len()).unwrap_or(u32::MAX);
        let mut pos = self.cursor as usize;
        let BitsMut {
            bytes: sel_bytes,
            bit_offset: sel_bit_offset,
        } = selection.bits_mut();
        let mut done = 0_u32;
        while done < row_count {
            let take = (row_count - done).min(BITS_AT_WINDOW as u32);
            let window_mask = (1_u64 << take) - 1;
            let sel_word = bits_at(sel_bytes, sel_bit_offset + done as usize) & window_mask;
            if sel_word == 0 {
                let skipped =
                    skip_plain_byte_arrays(&values[pos..], take).map_err(|ByteArrayTruncated| {
                        truncated_byte_arrays(page_entry_count, values_size)
                    })?;
                pos += skipped;
            } else {
                let mut out_word = 0_u64;
                for bit in 0..take {
                    let (_, data_start, data_end) =
                        next_plain_value(values, pos).map_err(|ByteArrayTruncated| {
                            truncated_byte_arrays(page_entry_count, values_size)
                        })?;
                    pos = data_end;
                    if (sel_word >> bit) & 1 != 0
                        && predicate.eval_byte_slice(&values[data_start..data_end], in_scratch)
                    {
                        out_word |= 1_u64 << bit;
                    }
                }
                and_bits_in_place(
                    BitsMut {
                        bytes: sel_bytes,
                        bit_offset: sel_bit_offset + done as usize,
                    },
                    Bits {
                        bytes: &out_word.to_le_bytes(),
                        bit_offset: 0,
                    },
                    take,
                );
            }
            done += take;
        }
        self.cursor = u32::try_from(pos).unwrap_or(values_size);
        Ok(())
    }
}

/// Decodes one step's PLAIN fixed-width slots from `values`, the page's dense values,
/// into `dst`, which holds exactly the step's `slot_count` slots as they are stored: a
/// copy when the slots have no nulls, a spread over the null slots otherwise.
///
/// The slot count is passed rather than found from `dst`: with a width known only at run
/// time that would be a division every step.
fn decode_plain_fixed_slots(
    cursor: &mut u32,
    values: &[u8],
    value_width: ValueWidth,
    slot_validity: SlotValidity<'_>,
    dst: &mut [u8],
    page_entry_count: u32,
    slot_count: u32,
) -> Result<(), PageReadError> {
    debug_assert_eq!(dst.len(), slot_count as usize * value_width.bytes_usize());
    let value_count = slot_validity.value_count(slot_count);
    let dense_range =
        advance_plain_fixed_values(cursor, values, value_count, value_width, page_entry_count)?;
    let dense = &values[dense_range];
    match slot_validity {
        SlotValidity::AllValid => dst.copy_from_slice(dense),
        SlotValidity::AllNull => {}
        // The widths of `INT32`/`FLOAT`, `INT64`/`DOUBLE`, float16, and UUIDs take the
        // branch-free 8-slot table; every other width copies runs of valid slots.
        SlotValidity::Mixed(window) => match value_width.bytes() {
            2 => spread_values::<2>(dense, window, dst),
            4 => spread_values::<4>(dense, window, dst),
            8 => spread_values::<8>(dense, window, dst),
            16 => spread_values::<16>(dense, window, dst),
            _ => spread_values_width(dense, window, dst, value_width.bytes_usize()),
        },
    }
    Ok(())
}

/// Decodes one step's PLAIN `BOOLEAN` slots from `values`, the page's dense bits, into
/// `dst`, the bitmap from the step's first slot: a shifted copy when the slots have no
/// nulls, a bit-level deposit over the null slots otherwise.
///
/// A slot that is null is left alone when the whole step is, and gets a `0` bit when the
/// deposit writes it, for free.
fn decode_plain_bit_slots(
    cursor: &mut u32,
    values: &[u8],
    slot_validity: SlotValidity<'_>,
    dst: BitsMut<'_>,
    page_entry_count: u32,
    slot_count: u32,
) -> Result<(), PageReadError> {
    let value_count = slot_validity.value_count(slot_count);
    let dense_bit_offset = advance_plain_bits(cursor, values, value_count, page_entry_count)?;
    let dense = Bits {
        bytes: values,
        bit_offset: dense_bit_offset,
    };
    match slot_validity {
        SlotValidity::AllValid => copy_bits(dense, dst, slot_count as usize),
        SlotValidity::AllNull => {}
        SlotValidity::Mixed(window) => spread_bits(dense, window, dst, slot_count as usize),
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
    page: PageEntries,
) -> Result<DenseByteArrays, PageReadError> {
    let value_count = u32::try_from(output.offsets.len() / 4).unwrap_or(u32::MAX);
    let values_size = u32::try_from(values.len()).unwrap_or(u32::MAX);
    let decoded = decode_plain_byte_arrays(&values[*cursor as usize..], output)
        .map_err(|ByteArrayTruncated| truncated_byte_arrays(page.count, values_size))?;
    *cursor += decoded.src_consumed;
    // The values still to come in the page, as far as this step knows: the hint for a
    // full buffer takes their length prefixes off the bytes left. Only use `page.left`
    // when the entire page is all-valid; on a mixed page with an all-valid step, later
    // entries may be null and carry no length prefix.
    let values_left_min = if page.all_valid_page {
        page.left
    } else {
        value_count
    };
    DenseByteArrays::new(decoded, || {
        let value_size_left = (values_size - *cursor)
            .saturating_sub((values_left_min - decoded.value_count).saturating_mul(4));
        Ok(u64::from(value_size_left))
    })
}
