//! The delta encodings: `DELTA_BINARY_PACKED` integers, `DELTA_LENGTH_BYTE_ARRAY` byte
//! arrays after a stream of their lengths, and `DELTA_BYTE_ARRAY` prefix-encoded byte
//! arrays.

use crate::encoding::delta_binary_packed::{DeltaCompareOp, DeltaDecoder, DeltaValueType};
use crate::encoding::delta_byte_array::DeltaByteArrayDecoder;
use crate::encoding::delta_length_byte_array::DeltaLengthByteArrayDecoder;
use crate::encoding::{DeltaValuesError, ValueWidth, WIDTH_SIXTEEN};
use crate::errors::DeltaError;
use crate::errors::PageReadError;
use crate::primitives::spread_values_width_in_place;
use crate::read::column::layout::blocks::decode_nullable_fixed_blocks;
use crate::read::column::layout::byte_array::{
    decode_byte_array_slots, decode_delta_byte_arrays, decode_delta_length_byte_arrays,
};
use crate::read::column::layout::convert::{
    decode_delta_byte_array_decimal_slots, decode_delta_length_decimal_slots,
    decode_narrow_int_slots,
};
use crate::read::column::layout::{
    DecimalWidth, DenseByteArrays, NarrowIntWidth, PageValues, SlotValidity, Step, ValuesTarget,
    check_delta_header_value_count, check_values_read, values_size_error,
};
use crate::read::column::predicate::{BytesPredicate, InScratch};
use crate::read::column::selection::RowSelectionMut;

/// What a `DELTA_BINARY_PACKED` page decodes to, settled when its header is parsed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::read::column) enum DeltaValues {
    /// 4-byte `INT32` values written as stored.
    Int32,
    /// 4-byte `INT32` values narrowed to 1-byte (`INT_8`/`UINT_8`) or 2-byte (`INT_16`/`UINT_16`).
    Int32Narrow(NarrowIntWidth),
    /// 8-byte `INT64` values written as stored.
    Int64,
}

/// Where a `DELTA_BINARY_PACKED` page's reads are in its values section: the stream's
/// decoder and optional narrowing width for `INT_8`/`UINT_8`/`INT_16`/`UINT_16`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::read::column::page) struct DeltaCursor {
    decoder: DeltaDecoder,
    narrow: Option<NarrowIntWidth>,
}

impl DeltaCursor {
    /// A cursor at the first value of `stream`, the values section of a page of
    /// `page_entry_count` entries holding `page_values`, whose header is checked here,
    /// and its value count against what the levels tell of the page's values.
    ///
    /// The stream of a page of nothing but nulls holds no values, and may be empty.
    pub(super) fn begin(
        stream: &[u8],
        values: DeltaValues,
        page_values: PageValues,
        page_entry_count: u32,
    ) -> Result<Self, PageReadError> {
        let (value_type, narrow) = match values {
            DeltaValues::Int32 => (DeltaValueType::Int32, None),
            DeltaValues::Int32Narrow(width) => (DeltaValueType::Int32, Some(width)),
            DeltaValues::Int64 => (DeltaValueType::Int64, None),
        };
        let decoder = DeltaDecoder::new(stream, value_type)?;
        check_delta_header_value_count(&decoder, page_values, page_entry_count)?;
        Ok(Self { decoder, narrow })
    }

    /// Passes over `value_count` values of `stream`, the page's values section.
    pub(super) fn skip(&mut self, stream: &[u8], value_count: u32) -> Result<(), PageReadError> {
        self.decoder.skip(stream, value_count)?;
        Ok(())
    }

    /// Checks, at the page's last entry, that its entries read every value of `stream`,
    /// the values section of a page of `page_entry_count` entries, and that no bytes
    /// follow the stream's last miniblock.
    ///
    /// A stream whose last miniblock is cut short at the section's end is accepted, as
    /// arrow-rs and Arrow C++ accept it, once every value's bits were found in it.
    pub(super) fn check_page_end(
        self,
        stream: &[u8],
        page_entry_count: u32,
    ) -> Result<(), PageReadError> {
        self.decoder.check_values_read()?;
        let size_read = self.decoder.size_read();
        if size_read < stream.len() as u64 {
            return Err(values_size_error(page_entry_count, size_read, stream));
        }
        Ok(())
    }

    /// Evaluates `op` directly on `DELTA_BINARY_PACKED` miniblocks.
    pub(super) fn eval(
        &mut self,
        stream: &[u8],
        op: DeltaCompareOp,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(), PageReadError> {
        let count = selection.row_count();
        self.decoder.eval(stream, op, selection.bits_mut(), count)?;
        Ok(())
    }

    /// Decodes one step's slots from `stream`, the page's values section, into `target`,
    /// whose values hold exactly the step's slots as they are stored, and moves past the
    /// step's values.
    pub(super) fn decode_step(
        &mut self,
        stream: &[u8],
        slot_validity: SlotValidity<'_>,
        target: ValuesTarget<'_>,
        dense_staging: &mut Vec<u8>,
    ) -> Result<Step, PageReadError> {
        let slot_count = target.slot_count;
        let dst = target.values;
        if let Some(output) = self.narrow {
            debug_assert_eq!(
                dst.len(),
                slot_count as usize * output.value_width().bytes_usize()
            );
            decode_narrow_int_slots(output, slot_validity, dst, dense_staging, |dense| {
                decode_delta_int32_narrow(&mut self.decoder, stream, output, dense)
            })?;
        } else {
            debug_assert_eq!(
                dst.len(),
                slot_count as usize * self.decoder.value_type().value_size()
            );
            match self.decoder.value_type() {
                DeltaValueType::Int32 => {
                    decode_nullable_fixed_blocks::<4, DeltaError>(
                        slot_validity,
                        dst,
                        dense_staging,
                        |dense| self.decoder.decode(stream, dense),
                    )?;
                }
                DeltaValueType::Int64 => {
                    decode_nullable_fixed_blocks::<8, DeltaError>(
                        slot_validity,
                        dst,
                        dense_staging,
                        |dense| self.decoder.decode(stream, dense),
                    )?;
                }
            }
        }
        let value_count = slot_validity.value_count(slot_count);
        Ok(Step::whole(slot_count, value_count, dst.len()))
    }
}

/// Decodes dense `DELTA_BINARY_PACKED` `INT32` values directly into narrowed 1-byte or
/// 2-byte output in `dst`.
fn decode_delta_int32_narrow(
    decoder: &mut DeltaDecoder,
    stream: &[u8],
    output: NarrowIntWidth,
    dst: &mut [u8],
) -> Result<(), DeltaError> {
    match output {
        NarrowIntWidth::One => decoder.decode_narrow_1(stream, dst),
        NarrowIntWidth::Two => decoder.decode_narrow_2(stream, dst),
    }
}

/// What a `DELTA_LENGTH_BYTE_ARRAY` page decodes to, settled when its header is parsed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::read::column) enum DeltaLengthValues {
    /// Variable-width byte arrays (Arrow `Binary` or `Utf8`).
    ByteArray { validate_utf8: bool },
    /// Big-endian two's-complement decimals in a `BYTE_ARRAY`, converted to 16- or
    /// 32-byte little-endian integers.
    Decimal(DecimalWidth),
}

/// Where a `DELTA_LENGTH_BYTE_ARRAY` page's reads are in its values section, and what
/// they decode to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::read::column::page) struct DeltaLengthCursor {
    decoder: DeltaLengthByteArrayDecoder,
    values: DeltaLengthValues,
}

impl DeltaLengthCursor {
    /// A cursor at the first value of `section`, the values section of a page of
    /// `page_entry_count` entries holding `page_values`, that decodes to `values`. The
    /// lengths header's value count is checked against what the levels tell of the page's
    /// values.
    ///
    /// The section of a page of nothing but nulls holds no values, and may be empty.
    pub(super) fn begin(
        section: &[u8],
        values: DeltaLengthValues,
        page_values: PageValues,
        page_entry_count: u32,
    ) -> Result<Self, PageReadError> {
        let decoder = DeltaLengthByteArrayDecoder::new(section)?;
        check_delta_header_value_count(decoder.lengths(), page_values, page_entry_count)?;
        Ok(Self { decoder, values })
    }

    /// Passes over `value_count` values of `section` without reading their bytes.
    pub(super) fn skip(&mut self, section: &[u8], value_count: u32) -> Result<(), PageReadError> {
        self.decoder.skip(section, value_count)?;
        Ok(())
    }

    /// Evaluates `bytes_pred` directly on borrowed `DELTA_LENGTH_BYTE_ARRAY` slices without
    /// staging into Arrow buffers.
    pub(super) fn eval_byte_arrays(
        &mut self,
        section: &[u8],
        bytes_pred: BytesPredicate<'_>,
        in_scratch: &InScratch,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(), PageReadError> {
        let count = selection.row_count();
        self.decoder
            .eval(section, selection.bits_mut(), count, |slice| {
                bytes_pred.eval(slice, in_scratch)
            })?;
        Ok(())
    }

    /// Checks, at the page's last entry, that its entries read every length and every
    /// value byte of `section`, the values section of a page of `page_entry_count`
    /// entries.
    pub(super) fn check_page_end(
        self,
        section: &[u8],
        page_entry_count: u32,
    ) -> Result<(), PageReadError> {
        self.decoder.lengths().check_values_read()?;
        let size_read = self.decoder.size_read();
        check_values_read(size_read, section, page_entry_count)
    }

    /// Decodes one step's slots from `section` into `target`, and moves past their values.
    pub(super) fn decode_step(
        &mut self,
        section: &[u8],
        slot_validity: SlotValidity<'_>,
        target: ValuesTarget<'_>,
        dense_staging: &mut Vec<u8>,
    ) -> Result<Step, PageReadError> {
        match self.values {
            DeltaLengthValues::ByteArray { validate_utf8 } => {
                decode_byte_array_slots(slot_validity, target, validate_utf8, |output| {
                    let decoded =
                        decode_delta_length_byte_arrays(&mut self.decoder, section, output)?;
                    // Every value's bytes are in the section, back to back.
                    DenseByteArrays::new(decoded, || Ok(self.decoder.value_size_left(section)))
                })
            }
            DeltaLengthValues::Decimal(output) => {
                let slot_count = target.slot_count;
                let dst = target.values;
                decode_delta_length_decimal_slots(
                    &mut self.decoder,
                    section,
                    output,
                    slot_validity,
                    dst,
                    dense_staging,
                )?;
                let value_count = slot_validity.value_count(slot_count);
                Ok(Step::whole(slot_count, value_count, dst.len()))
            }
        }
    }
}

/// What a `DELTA_BYTE_ARRAY` page decodes to, settled when its header is parsed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::read::column) enum DeltaByteArrayValues {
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
///
/// Held by the reader, not the page: a page's two length streams would take `ActivePage`
/// past its size budget.
#[derive(Debug, Default)]
pub(in crate::read::column) struct DeltaByteArrayState {
    decoder: DeltaByteArrayDecoder,
    /// The last value read or skipped in the page, empty before its first. Reused from
    /// page to page, so it allocates only for a value longer than any before.
    previous: Vec<u8>,
    /// Remaining decoded value bytes in the current page, computed lazily on the first
    /// `OutputFull` and decremented on subsequent steps so repeated flushes stay O(1).
    value_size_left: Option<u64>,
}

impl DeltaByteArrayState {
    /// Starts a page at the first value of `section`, the values section of a page of
    /// `page_entry_count` entries holding `page_values`. Both length headers' value
    /// counts are checked: against each other, and against what the levels tell of the
    /// page's values.
    ///
    /// The section of a page of nothing but nulls holds no values, and may be empty.
    pub(super) fn begin(
        &mut self,
        section: &[u8],
        page_values: PageValues,
        page_entry_count: u32,
    ) -> Result<(), PageReadError> {
        let decoder = DeltaByteArrayDecoder::new(section)?;
        check_delta_header_value_count(decoder.prefix_lengths(), page_values, page_entry_count)?;
        self.decoder = decoder;
        self.previous.clear();
        self.value_size_left = None;
        Ok(())
    }

    /// Passes over `value_count` values of `section`, which decode to `values`, without
    /// writing them.
    pub(super) fn skip(
        &mut self,
        section: &[u8],
        values: DeltaByteArrayValues,
        value_count: u32,
    ) -> Result<(), PageReadError> {
        let fixed_width = values.fixed_width();
        self.decoder
            .skip(section, &mut self.previous, fixed_width, value_count)?;
        self.value_size_left = None;
        Ok(())
    }

    /// Evaluates `bytes_pred` directly on `DELTA_BYTE_ARRAY` values rebuilt in place in
    /// `self.previous` without staging into Arrow buffers.
    pub(super) fn eval_byte_arrays(
        &mut self,
        section: &[u8],
        values: DeltaByteArrayValues,
        bytes_pred: BytesPredicate<'_>,
        in_scratch: &InScratch,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(), PageReadError> {
        let count = selection.row_count();
        let fixed_width = values.fixed_width();
        self.decoder.eval(
            section,
            &mut self.previous,
            fixed_width,
            selection.bits_mut(),
            count,
            |slice| bytes_pred.eval(slice, in_scratch),
        )?;
        self.value_size_left = None;
        Ok(())
    }

    /// Checks, at the page's last entry, that its entries read every length and every
    /// suffix byte of `section`, the values section of a page of `page_entry_count`
    /// entries.
    pub(super) fn check_page_end(
        &self,
        section: &[u8],
        page_entry_count: u32,
    ) -> Result<(), PageReadError> {
        // The suffix lengths are read with the prefix lengths, a value at a time, and
        // their counts are the same.
        self.decoder.prefix_lengths().check_values_read()?;
        let size_read = self.decoder.size_read();
        check_values_read(size_read, section, page_entry_count)
    }

    /// Decodes one step's slots from `section`, whose values decode to `values`, into
    /// `target`, and moves past their values.
    pub(super) fn decode_step(
        &mut self,
        section: &[u8],
        values: DeltaByteArrayValues,
        slot_validity: SlotValidity<'_>,
        target: ValuesTarget<'_>,
        dense_staging: &mut Vec<u8>,
    ) -> Result<Step, PageReadError> {
        match values {
            DeltaByteArrayValues::ByteArray { validate_utf8 } => {
                decode_byte_array_slots(slot_validity, target, validate_utf8, |output| {
                    let decoded = decode_delta_byte_arrays(
                        &mut self.decoder,
                        section,
                        &mut self.previous,
                        output,
                    )?;
                    if let Some(left) = &mut self.value_size_left {
                        *left = left.saturating_sub(u64::from(decoded.dst_written));
                    }
                    // A value's prefix is not among the bytes left in the section, so the
                    // first full buffer decodes the prefix lengths left once and caches
                    // the result; subsequent flushes return the decremented count in O(1).
                    DenseByteArrays::new(decoded, || {
                        if let Some(left) = self.value_size_left {
                            return Ok(left);
                        }
                        let left = self.decoder.value_size_left(section)?;
                        self.value_size_left = Some(left);
                        Ok(left)
                    })
                })
            }
            DeltaByteArrayValues::Fixed(value_width) => {
                let slot_count = target.slot_count;
                let dst = target.values;
                self.decode_fixed_slots(section, value_width, slot_validity, dst, dense_staging)?;
                let value_count = slot_validity.value_count(slot_count);
                Ok(Step::whole(slot_count, value_count, dst.len()))
            }
            DeltaByteArrayValues::DecimalFromByteArray(output) => self.decode_decimal_step(
                section,
                output,
                None,
                slot_validity,
                target,
                dense_staging,
            ),
            DeltaByteArrayValues::DecimalFromFixed {
                stored_width,
                output,
            } => {
                let fixed_width = Some(stored_width.bytes());
                self.decode_decimal_step(
                    section,
                    output,
                    fixed_width,
                    slot_validity,
                    target,
                    dense_staging,
                )
            }
        }
    }

    /// Decodes one step of `FIXED_LEN_BYTE_ARRAY(value_width)` rows into `dst`. Rows with
    /// nulls have their values decoded at the tail of `dst`, then spread forward over the
    /// rows in place, a copy per run of valid rows; 16-byte rows (UUIDs, decimals) a block
    /// at a time into `dense_staging` and spread a row at a time from a table. Spreading
    /// them in place, with the kernel's 16-byte blend also taken out, measured 56.5%
    /// slower on `flba16_delta_prefix_nullable_half` (`docs/perf/column-read.md`). No other
    /// width was measured.
    fn decode_fixed_slots(
        &mut self,
        section: &[u8],
        value_width: ValueWidth,
        slot_validity: SlotValidity<'_>,
        dst: &mut [u8],
        dense_staging: &mut Vec<u8>,
    ) -> Result<(), PageReadError> {
        let width = value_width.bytes_usize();
        if width == 16 {
            decode_nullable_fixed_blocks::<16, DeltaValuesError>(
                slot_validity,
                dst,
                dense_staging,
                |dense| {
                    self.decoder
                        .decode_fixed(section, &mut self.previous, WIDTH_SIXTEEN, dense)
                },
            )?;
            return Ok(());
        }
        match slot_validity {
            SlotValidity::AllValid => {
                self.decoder
                    .decode_fixed(section, &mut self.previous, value_width, dst)?;
            }
            SlotValidity::AllNull => {}
            SlotValidity::Mixed(window) => {
                let dense_start = dst.len() - window.ones_count as usize * width;
                let dense = &mut dst[dense_start..];
                self.decoder
                    .decode_fixed(section, &mut self.previous, value_width, dense)?;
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
        slot_validity: SlotValidity<'_>,
        target: ValuesTarget<'_>,
        dense_staging: &mut Vec<u8>,
    ) -> Result<Step, PageReadError> {
        let slot_count = target.slot_count;
        let dst = target.values;
        decode_delta_byte_array_decimal_slots(
            &mut self.decoder,
            section,
            &mut self.previous,
            fixed_width,
            output,
            slot_validity,
            dst,
            dense_staging,
        )?;
        let value_count = slot_validity.value_count(slot_count);
        Ok(Step::whole(slot_count, value_count, dst.len()))
    }
}
