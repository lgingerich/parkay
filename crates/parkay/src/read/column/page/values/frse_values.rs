//! `FRSE` `BYTE_ARRAY` page cursor: header checks, O(1) skipping, range decoding into
//! Arrow offset/view buffers, and compressed-domain predicate pushdown via
//! [`FrseDecoder`].

use std::sync::Arc;

use crate::encoding::frse_codec::{FrseDecoder, FrseScratch, FrseViewDecoded};
use crate::errors::{FrseError, PageReadError};
use crate::primitives::Bits;
use crate::read::column::layout::byte_array::{
    ByteArrayDecoded, decode_byte_array_slots, spread_views_in_place, validate_utf8_byte_views,
    validate_utf8_u32_offsets,
};
use crate::read::column::layout::{
    DenseByteArrays, OutputFull, PageValues, SlotValidity, Step, ValuesTarget,
    check_header_value_count,
};
use crate::read::column::options::BinaryLayout;
use crate::read::column::output::{ViewBuffer, ViewPageSink};
use crate::read::column::predicate::BytesPredicate;
use crate::read::column::selection::RowSelectionMut;

/// Layer 3 reusable scratch bitmaps for compacting Parquet definition levels and row
/// selections on nullable `FRSE` pages, kept disjoint from Layer 2's [`FrseScratch`].
#[derive(Debug, Default)]
pub(in crate::read::column) struct FrseSelectionScratch {
    pub(in crate::read::column::page) validity: Vec<u8>,
    pub(in crate::read::column::page) dense_sel: Vec<u8>,
    pub(in crate::read::column::page) out_validity: Vec<u8>,
}

impl FrseSelectionScratch {
    /// Shrinks oversized scratch bitmaps back to `cap_bytes` when starting a new chunk.
    pub(in crate::read::column) fn trim(&mut self, cap_bytes: usize) {
        for vec in [
            &mut self.validity,
            &mut self.dense_sel,
            &mut self.out_validity,
        ] {
            if vec.capacity() > cap_bytes.saturating_mul(2) {
                vec.truncate(cap_bytes);
                vec.shrink_to(cap_bytes);
            }
        }
    }
}

/// Where an `FRSE` page's reads are in its values section, and whether UTF-8 validation
/// applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::read::column::page) struct FrseCursor {
    decoder: FrseDecoder,
    validate_utf8: bool,
}

impl FrseCursor {
    /// A cursor at the first value of `section`, the values section of a page of
    /// `page_entry_count` entries holding `page_values`. Validates the compact FRSE
    /// header and checks its row count against what the levels tell of the page's values.
    pub(super) fn begin(
        section: &[u8],
        validate_utf8: bool,
        page_values: PageValues,
        page_entry_count: u32,
    ) -> Result<Self, PageReadError> {
        let decoder = FrseDecoder::new(section)?;
        check_header_value_count(
            decoder.value_count(),
            page_values,
            page_entry_count,
            |value_count, read| PageReadError::Frse(FrseError::ValueCount { value_count, read }),
        )?;
        Ok(Self {
            decoder,
            validate_utf8,
        })
    }

    /// Passes over `value_count` values in O(1) time without decoding or decompressing.
    pub(super) const fn skip(&mut self, value_count: u32) -> Result<(), PageReadError> {
        match self.decoder.skip(value_count) {
            Ok(()) => Ok(()),
            Err(err) => Err(PageReadError::Frse(err)),
        }
    }

    /// Evaluates `bytes_pred` directly on the FRSE compressed block without materializing
    /// strings into Arrow buffers.
    pub(super) fn eval_byte_arrays(
        &mut self,
        section: &[u8],
        bytes_pred: BytesPredicate<'_>,
        precollected_in: &[&[u8]],
        scratch: &mut FrseScratch,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(), PageReadError> {
        let count = selection.row_count();
        bytes_pred.with_frse_filter_op(precollected_in, |op| {
            self.decoder
                .eval(section, op, selection.bits_mut(), count, scratch)
        })?;
        Ok(())
    }

    /// Checks, at the page's last entry, that its entries consumed every value in the
    /// FRSE block.
    pub(super) const fn check_page_end(self) -> Result<(), PageReadError> {
        match self.decoder.check_values_read() {
            Ok(()) => Ok(()),
            Err(err) => Err(PageReadError::Frse(err)),
        }
    }

    /// Decodes one step's slots from `section` into `target` (supporting `Offsets32`,
    /// `Offsets64`, and `View` layouts, nullable and non-nullable), and moves past them.
    pub(super) fn decode_step(
        &mut self,
        section: &[u8],
        slot_validity: SlotValidity<'_>,
        target: ValuesTarget<'_>,
        scratch: &mut FrseScratch,
        view_page_sink: Option<ViewPageSink<'_>>,
    ) -> Result<Step, PageReadError> {
        if matches!(target.binary_layout, BinaryLayout::View)
            && let Some(mut sink) = view_page_sink
        {
            let value_count = slot_validity.value_count(target.slot_count);
            return decode_views_step(
                self.validate_utf8,
                slot_validity,
                value_count,
                target,
                scratch,
                &mut sink,
                |dst_views, next_buf_idx, resolve_dict_buf, scratch| {
                    self.decoder.decode_range_views(
                        section,
                        dst_views,
                        next_buf_idx,
                        resolve_dict_buf,
                        scratch,
                    )
                },
            );
        }
        decode_byte_array_slots(slot_validity, target, self.validate_utf8, |output| {
            let decoded = self.decoder.decode_range(
                section,
                output.values,
                output.offsets,
                output.base_offset,
                scratch,
            )?;
            let byte_decoded = ByteArrayDecoded {
                value_count: decoded.value_count,
                src_consumed: 0,
                dst_written: decoded.dst_written,
                next_value_size: decoded.next_value_size,
            };
            DenseByteArrays::new(byte_decoded, || {
                self.decoder
                    .value_size_left(section, scratch)
                    .map_err(PageReadError::Frse)
            })
        })
    }

    /// Gather-decodes only the selected dense values within the next `dense_range_len`
    /// values of `section` (marked by `dense_selection`) into `target`, advancing past all
    /// `dense_range_len` values on success or returning `Step { slots: 0, output_full: Some(..) }`
    /// without advancing when `target.values` is too small for `Offsets32`/`Offsets64`.
    #[expect(
        clippy::too_many_arguments,
        reason = "masked page step forwarding section, dense mask, slot validity, target, scratch, and view sink"
    )]
    pub(in crate::read::column::page) fn decode_masked_step(
        &mut self,
        section: &[u8],
        dense_range_len: u32,
        dense_selection: Bits<'_>,
        slot_validity: SlotValidity<'_>,
        target: ValuesTarget<'_>,
        scratch: &mut FrseScratch,
        view_page_sink: Option<ViewPageSink<'_>>,
    ) -> Result<Step, PageReadError> {
        let slot_count = target.slot_count;
        let selected_valid = slot_validity.value_count(slot_count);
        if selected_valid == 0 {
            self.decoder.skip(dense_range_len)?;
            return decode_byte_array_slots(slot_validity, target, false, |_| {
                unreachable!("value_count == 0 returns before decode_dense")
            });
        }

        if matches!(target.binary_layout, BinaryLayout::View)
            && let Some(mut sink) = view_page_sink
        {
            return decode_views_step(
                self.validate_utf8,
                slot_validity,
                selected_valid,
                target,
                scratch,
                &mut sink,
                |dst_views, next_buf_idx, resolve_dict_buf, scratch| {
                    self.decoder.decode_masked_views(
                        section,
                        dense_range_len,
                        dense_selection,
                        selected_valid,
                        dst_views,
                        next_buf_idx,
                        resolve_dict_buf,
                        scratch,
                    )
                },
            );
        }

        // `Offsets32` / `Offsets64`: if the caller's `values` buffer is smaller than the
        // gathered selected bytes, bail out cleanly with `slots = 0` before spreading nulls
        // so the caller can grow and retry.
        let mut overflow_needed: Option<u32> = None;
        let step =
            decode_byte_array_slots(
                slot_validity,
                target,
                self.validate_utf8,
                |output| match self.decoder.decode_masked_offsets(
                    section,
                    dense_range_len,
                    dense_selection,
                    selected_valid,
                    output.values,
                    output.offsets,
                    output.base_offset,
                    scratch,
                )? {
                    Ok(written) => DenseByteArrays::new(
                        ByteArrayDecoded {
                            value_count: selected_valid,
                            src_consumed: 0,
                            dst_written: written,
                            next_value_size: None,
                        },
                        || Ok(0),
                    ),
                    Err(needed) => {
                        overflow_needed = Some(needed);
                        DenseByteArrays::new(
                            ByteArrayDecoded {
                                value_count: 0,
                                src_consumed: 0,
                                dst_written: 0,
                                next_value_size: Some(needed),
                            },
                            || Ok(u64::from(needed)),
                        )
                    }
                },
            )?;
        if let Some(needed) = overflow_needed {
            return Ok(Step {
                slots: 0,
                values: 0,
                bytes_written: 0,
                output_full: Some(OutputFull {
                    needed,
                    next_value_size: needed,
                }),
            });
        }
        Ok(step)
    }
}

/// Shared single-pass `BinaryLayout::View` step for both contiguous (`decode_range_views`)
/// and masked (`decode_masked_views`) FRSE decoding, backed by `sink` (`ViewBuffer::owned`).
fn decode_views_step<F>(
    validate_utf8: bool,
    slot_validity: SlotValidity<'_>,
    value_count: u32,
    target: ValuesTarget<'_>,
    scratch: &mut FrseScratch,
    sink: &mut ViewPageSink<'_>,
    decode_dense: F,
) -> Result<Step, PageReadError>
where
    F: FnOnce(
        &mut [u8],
        u32,
        &mut dyn FnMut(&Arc<Vec<u8>>, u32) -> Option<u32>,
        &mut FrseScratch,
    ) -> Result<FrseViewDecoded, FrseError>,
{
    let slot_count = target.slot_count;
    let dst_views = target.offsets;
    debug_assert_eq!(dst_views.len(), slot_count as usize * 16);
    if value_count == 0 {
        dst_views.fill(0);
        return Ok(Step::whole(slot_count, 0, 0));
    }

    let Some(next_buf_idx) = u32::try_from(sink.buffers.len())
        .ok()
        .and_then(|n| sink.base_index.checked_add(n))
    else {
        return Err(PageReadError::Frse(FrseError::CorruptBlock));
    };

    let dense_bytes = value_count as usize * 16;
    let mut resolve_dict = |dict_arc: &Arc<Vec<u8>>, dict_len: u32| {
        register_shared_view_buffer(sink.buffers, sink.base_index, dict_arc, dict_len)
    };
    let decoded = decode_dense(
        &mut dst_views[..dense_bytes],
        next_buf_idx,
        &mut resolve_dict,
        scratch,
    )?;

    if validate_utf8 {
        if decoded.from_cached_dict {
            if !scratch.is_whole_dict_utf8_validated() {
                let (dict_bytes, dict_offsets) = scratch.whole_dict_bytes_and_offsets();
                if !validate_utf8_u32_offsets(dict_bytes, dict_offsets) {
                    return Err(PageReadError::InvalidUtf8);
                }
                scratch.mark_whole_dict_utf8_validated();
            }
        } else {
            let ool = decoded.out_buffer.as_deref().unwrap_or(&[]);
            if !validate_utf8_byte_views(ool, &dst_views[..dense_bytes]) {
                return Err(PageReadError::InvalidUtf8);
            }
        }
    }

    if let Some(out_buf) = decoded.out_buffer {
        let len = i32::try_from(out_buf.len())
            .map_err(|_err| PageReadError::Frse(FrseError::CorruptBlock))?
            .cast_unsigned();
        sink.buffers
            .push(ViewBuffer::owned(Arc::new(out_buf), 0, len));
    }

    if let SlotValidity::Mixed(window) = slot_validity {
        let covered = spread_views_in_place(dst_views, window, value_count);
        debug_assert_eq!(covered, slot_count);
    }
    Ok(Step::whole(slot_count, value_count, 0))
}

/// Registers a shared `Arc<Vec<u8>>` (such as a cached `WholeDictionary` buffer) into
/// `buffers`, deduplicating against the most recent entry so consecutive steps in one
/// batch reuse the same Arrow view buffer index.
fn register_shared_view_buffer(
    buffers: &mut Vec<ViewBuffer>,
    base_index: u32,
    arc: &Arc<Vec<u8>>,
    len: u32,
) -> Option<u32> {
    if let Some(last) = buffers.last()
        && last.matches_scratch(arc, 0, len)
    {
        return u32::try_from(buffers.len() - 1)
            .ok()
            .and_then(|n| base_index.checked_add(n));
    }
    let idx = u32::try_from(buffers.len())
        .ok()
        .and_then(|n| base_index.checked_add(n))?;
    buffers.push(ViewBuffer::owned(Arc::clone(arc), 0, len));
    Some(idx)
}
