//! Arrow-ready dictionary storage, gather/narrow-code kernels, and dictionary data-page
//! decoding for fixed-width values, `BYTE_ARRAY` strings, and narrow dictionary codes.
//!
//! Reader-owned dictionary storage is rounded up to a power-of-two entry count, so
//! indexing by `(index as usize) & (capacity - 1)` after block-level validation proves
//! every access in bounds to the compiler and drops per-element bounds checks in safe
//! Rust.

mod buffer;
mod gather;
#[cfg(test)]
mod tests;

pub(in crate::read::column) use buffer::{DictViewBacking, DictionaryBuffer, dictionary_size_max};

use gather::{Codes, DenseEmit, FixedGather, FixedGatherWidth};

use super::byte_array::{
    ByteArrayOutput, byte_array_output_value_count, decode_byte_array_slots, spread_views_in_place,
};
use super::{
    CodesDecode, DenseByteArrays, DictionaryCodeWidth, PageValues, SlotValidity, Step, ValuesTarget,
};
use crate::encoding::ValueWidth;
use crate::encoding::rle::{IntRleDecoder, RleChunk, RleRawChunk};
use crate::errors::{PageReadError, RleError};
use crate::primitives::{count_ones_bits, unpack_groups_checked_u32, unpack_groups_u32};

/// Number of indices unpacked per block during fused RLE + gather loops.
pub(in crate::read::column) const INDEX_BLOCK_LEN: usize = 512;

/// Reusable buffer of [`INDEX_BLOCK_LEN`] decoded dictionary indices (2 KiB), aligned to
/// its own size so it never straddles a 4 KiB or 16 KiB OS page boundary (crossing a
/// 16 KiB page boundary inside the hot unpack + narrow-code loop costs ~300–450 µs on
/// Apple M3 Max).
#[derive(Debug)]
#[repr(align(2048))]
pub(in crate::read::column) struct IndexBuf([u32; INDEX_BLOCK_LEN]);

impl IndexBuf {
    /// Returns the reader's reusable 2 KiB-aligned index buffer, allocating it once on
    /// first dictionary decode.
    #[inline]
    pub(in crate::read::column) fn get_or_init(
        slot: &mut Option<Box<Self>>,
    ) -> &mut [u32; INDEX_BLOCK_LEN] {
        let buf = match slot {
            Some(buf) => buf,
            None => Self::init_cold(slot),
        };
        &mut buf.0
    }

    #[cold]
    #[inline(never)]
    fn init_cold(slot: &mut Option<Box<Self>>) -> &mut Box<Self> {
        slot.insert(Box::new(Self([0_u32; INDEX_BLOCK_LEN])))
    }
}

/// Decodes `count` dense dictionary indices from `rle` via `emit`, using
/// [`IntRleDecoder::next_raw_chunk`] to bypass `index_buf` when `emit.try_emit_packed`
/// handles the packed bit-width directly.
fn decode_dense<E: DenseEmit>(
    rle: &mut IntRleDecoder,
    rle_data: &[u8],
    dict_len: u32,
    dst: &mut [u8],
    count: usize,
    emit: &E,
    index_buf: &mut [u32; INDEX_BLOCK_LEN],
) -> Result<(), PageReadError> {
    let w = emit.width();
    debug_assert_eq!(dst.len(), count * w);
    let mut done = 0_usize;
    while done < count {
        let remaining = (count - done) as u32;
        match rle.next_raw_chunk(rle_data, remaining, dict_len)? {
            RleRawChunk::Repeated { value, count: n } => {
                let n = n as usize;
                emit.emit_repeated(value, &mut dst[done * w..(done + n) * w]);
                done += n;
            }
            RleRawChunk::Buffered { values, len } => {
                let n = usize::from(len);
                emit.emit_values(&values[..n], &mut dst[done * w..(done + n) * w]);
                done += n;
            }
            RleRawChunk::PackedGroups {
                bytes,
                bit_width,
                group_count,
                bounded,
            } => {
                let n = group_count as usize * 8;
                let out_slice = &mut dst[done * w..(done + n) * w];
                if emit.try_emit_packed(bytes, bit_width, bounded, dict_len, out_slice)? {
                    done += n;
                } else {
                    // Fallback for bit widths without a direct fused emitter: unpack in
                    // `INDEX_BLOCK_LEN` chunks through `index_buf`.
                    let bw = usize::from(bit_width);
                    let mut group_done = 0_usize;
                    let total_groups = group_count as usize;
                    let max_groups_per_chunk = INDEX_BLOCK_LEN / 8;
                    while group_done < total_groups {
                        let chunk_groups = (total_groups - group_done).min(max_groups_per_chunk);
                        let chunk_vals = chunk_groups * 8;
                        let packed_slice =
                            &bytes[group_done * bw..(group_done + chunk_groups) * bw];
                        if bounded {
                            unpack_groups_u32(
                                packed_slice,
                                &mut index_buf[..chunk_vals],
                                bit_width,
                            );
                        } else {
                            unpack_groups_checked_u32(
                                packed_slice,
                                &mut index_buf[..chunk_vals],
                                bit_width,
                                dict_len,
                            )
                            .map_err(|value| {
                                RleError::ValueOutOfRange {
                                    value,
                                    max: dict_len.saturating_sub(1),
                                }
                            })?;
                        }
                        let dst_start = (done + group_done * 8) * w;
                        emit.emit_values(
                            &index_buf[..chunk_vals],
                            &mut dst[dst_start..dst_start + chunk_vals * w],
                        );
                        group_done += chunk_groups;
                    }
                    done += n;
                }
            }
        }
    }
    Ok(())
}

/// Decodes `dst.len()` dictionary indices into `dst`. Returns `Ok(Some(value))` if a
/// single repeated RLE run covers the entire slice without touching `dst`, or `Ok(None)`
/// once `dst` holds the decoded indices.
pub(in crate::read::column) fn decode_indices_into(
    rle: &mut IntRleDecoder,
    rle_data: &[u8],
    dict_len: u32,
    dst: &mut [u32],
) -> Result<Option<u32>, PageReadError> {
    let count = dst.len();
    let mut done = 0_usize;
    while done < count {
        let remaining = (count - done) as u32;
        match rle.decode_next_run(rle_data, &mut dst[done..], remaining, dict_len)? {
            RleChunk::Repeated { value, count: n } => {
                let n = n as usize;
                if done == 0 && n == count {
                    return Ok(Some(value));
                }
                dst[done..done + n].fill(value);
                done += n;
            }
            RleChunk::Values { count: n } => {
                done += n as usize;
            }
        }
    }
    Ok(None)
}

/// What a materialized read looks up for a dictionary-encoded page's indices, settled
/// from the chunk's values when the page's header is parsed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::read::column) enum DictionaryValues {
    /// Entries of this width, as the dictionary holds them: stored values as they are,
    /// or converted ones at the width the conversion made them.
    Fixed(ValueWidth),
    /// Byte arrays, as Arrow offsets and bytes.
    ByteArray,
}

/// What one step writes for a dictionary-encoded page's indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::read::column) enum DictionaryOutput {
    /// The entries the indices name.
    Values(DictionaryValues),
    /// The indices themselves, as narrow unsigned codes.
    Codes(CodesDecode),
}

impl DictionaryOutput {
    /// The codes a read asked for, or else the page's values.
    pub(in crate::read::column) const fn new(
        values: DictionaryValues,
        codes: Option<CodesDecode>,
    ) -> Self {
        match codes {
            Some(codes) => Self::Codes(codes),
            None => Self::Values(values),
        }
    }
}

/// The decoder at the first index of `values`, the raw values section of a
/// dictionary-encoded page holding `page_values` (whose leading 1-byte bit width is sliced
/// off before passing the RLE stream to the decoder).
pub(in crate::read::column) fn begin_dictionary_indices(
    values: &[u8],
    page_values: PageValues,
) -> Result<IntRleDecoder, PageReadError> {
    let bit_width = match (page_values, values.first()) {
        // A page of nothing but nulls reads no index, and may or may not store a bit
        // width. A page with no values section has no index to read either, which its
        // levels may yet contradict: this decoder then reports the end of its input at
        // the first index asked for.
        (PageValues::None, _) | (_, None) => 1,
        (PageValues::All | PageValues::Some | PageValues::SomeOrNone, Some(&bit_width)) => {
            bit_width
        }
    };
    Ok(IntRleDecoder::new(bit_width)?)
}

/// Reader-owned dictionary and scratch buffers borrowed for one dictionary decode step.
pub(in crate::read::column) struct DictStepBuffers<'a> {
    pub(in crate::read::column) dictionary: &'a DictionaryBuffer,
    pub(in crate::read::column) index_buf: &'a mut Option<Box<IndexBuf>>,
    pub(in crate::read::column) dense_staging: &'a mut Vec<u8>,
}

/// Mutable RLE cursor, dictionary bound, and reusable scratch buffers threaded through
/// fixed-width and narrow-code dictionary decoding.
struct DictDecodeCtx<'a> {
    rle: &'a mut IntRleDecoder,
    rle_data: &'a [u8],
    dict_len: u32,
    index_buf: &'a mut Option<Box<IndexBuf>>,
    dense_staging: &'a mut Vec<u8>,
}

/// Decodes one step's slots from `indices`, a dictionary-encoded page's indices, into
/// `target`: the one `match` a dictionary step on what it writes.
pub(in crate::read::column) fn decode_dictionary_step(
    rle: &mut IntRleDecoder,
    indices: &[u8],
    output: DictionaryOutput,
    slot_validity: SlotValidity<'_>,
    target: ValuesTarget<'_>,
    buffers: &mut DictStepBuffers<'_>,
) -> Result<Step, PageReadError> {
    let slot_count = target.slot_count;
    let value_count = slot_validity.value_count(slot_count);
    match output {
        DictionaryOutput::Values(DictionaryValues::Fixed(value_width)) => {
            let dst = target.values;
            let mut ctx = DictDecodeCtx {
                rle,
                rle_data: indices,
                dict_len: buffers.dictionary.entry_count(),
                index_buf: buffers.index_buf,
                dense_staging: buffers.dense_staging,
            };
            decode_dict_fixed_slots(
                &mut ctx,
                buffers.dictionary,
                value_width,
                slot_validity,
                dst,
                slot_count as usize,
            )?;
            Ok(Step::whole(slot_count, value_count, dst.len()))
        }
        // A dictionary's entries were validated as UTF-8, if asked, when it was loaded.
        DictionaryOutput::Values(DictionaryValues::ByteArray) => {
            if let Some(buf_idx) = target.borrowed_view_buffer_index {
                decode_dict_byte_views_zero_copy(
                    rle,
                    indices,
                    buffers.dictionary,
                    slot_validity,
                    target.offsets,
                    slot_count,
                    buf_idx,
                    buffers.index_buf,
                )
            } else {
                decode_byte_array_slots(slot_validity, target, false, |dense| {
                    decode_dict_byte_arrays(
                        rle,
                        indices,
                        buffers.dictionary,
                        dense,
                        buffers.index_buf,
                    )
                })
            }
        }
        DictionaryOutput::Codes(codes) => {
            let dst = target.values;
            let mut ctx = DictDecodeCtx {
                rle,
                rle_data: indices,
                dict_len: codes.dictionary_value_count,
                index_buf: buffers.index_buf,
                dense_staging: buffers.dense_staging,
            };
            decode_dict_code_slots(
                &mut ctx,
                codes.code_width,
                slot_validity,
                dst,
                slot_count as usize,
            )?;
            Ok(Step::whole(slot_count, value_count, dst.len()))
        }
    }
}

/// Decodes one step's fixed-width dictionary-encoded rows into `dst`, which holds exactly
/// `row_count` rows.
///
/// Kept out of line so the dictionary decode paths stay out of `ActivePage::read`'s
/// per-step frame on PLAIN steps.
#[inline(never)]
fn decode_dict_fixed_slots(
    ctx: &mut DictDecodeCtx<'_>,
    dictionary: &DictionaryBuffer,
    value_width: ValueWidth,
    slot_validity: SlotValidity<'_>,
    dst: &mut [u8],
    row_count: usize,
) -> Result<(), PageReadError> {
    let values = dictionary.fixed_padded_values(value_width);
    match value_width.bytes() {
        // Narrowed `INT_8`/`UINT_8` and 1-byte `FIXED_LEN_BYTE_ARRAY`.
        1 => {
            let emit = FixedGather::<1>(values);
            decode_dict_emit(ctx, slot_validity, dst, row_count, &emit)
        }
        // Narrowed `INT_16`/`UINT_16`, `FLOAT16`, and 2-byte `FIXED_LEN_BYTE_ARRAY`.
        2 => {
            let emit = FixedGather::<2>(values);
            decode_dict_emit(ctx, slot_validity, dst, row_count, &emit)
        }
        4 => {
            let emit = FixedGather::<4>(values);
            decode_dict_emit(ctx, slot_validity, dst, row_count, &emit)
        }
        8 => {
            let emit = FixedGather::<8>(values);
            decode_dict_emit(ctx, slot_validity, dst, row_count, &emit)
        }
        // `INTERVAL` (12-byte `FIXED_LEN_BYTE_ARRAY`) and `INT96`: avoids the run-time
        // width path's per-row `memcpy` call.
        12 => {
            let emit = FixedGather::<12>(values);
            decode_dict_emit(ctx, slot_validity, dst, row_count, &emit)
        }
        // UUIDs, and decimals of up to 38 digits once converted: a constant width makes
        // each row two 8-byte moves instead of a copy of a run-time length.
        // Note: 32-byte decimals (39 to 76 digits) take the run-time width, whose 32-byte
        // block copy needs no call; a constant 32 is added if a benchmark shows it pays.
        16 => {
            let emit = FixedGather::<16>(values);
            decode_dict_emit(ctx, slot_validity, dst, row_count, &emit)
        }
        _ => {
            let emit = FixedGatherWidth::new(values, value_width.bytes_usize());
            decode_dict_emit(ctx, slot_validity, dst, row_count, &emit)
        }
    }
}

/// Decodes one step's dictionary indices as narrow codes (`u8`/`u16`/`u32`) into `dst`,
/// which holds exactly `row_count` rows.
fn decode_dict_code_slots(
    ctx: &mut DictDecodeCtx<'_>,
    code_width: DictionaryCodeWidth,
    slot_validity: SlotValidity<'_>,
    dst: &mut [u8],
    row_count: usize,
) -> Result<(), PageReadError> {
    match code_width {
        DictionaryCodeWidth::U8 => {
            decode_dict_emit(ctx, slot_validity, dst, row_count, &Codes::<1>)
        }
        DictionaryCodeWidth::U16 => {
            decode_dict_emit(ctx, slot_validity, dst, row_count, &Codes::<2>)
        }
        DictionaryCodeWidth::U32 => {
            decode_dict_emit(ctx, slot_validity, dst, row_count, &Codes::<4>)
        }
    }
}

/// Decodes one step's dictionary indices into `dst` through `emit`, by the validity of
/// the step's `row_count` rows.
///
/// Rows with nulls go in blocks of [`INDEX_BLOCK_LEN`], reusing the reader's `index_buf`
/// and `dense_staging`: a block of only valid rows is decoded as dense, a block whose
/// valid rows are one repeated run is filled, and any other block has its valid rows'
/// indices decoded and spread over its rows.
fn decode_dict_emit<E: DenseEmit>(
    ctx: &mut DictDecodeCtx<'_>,
    slot_validity: SlotValidity<'_>,
    dst: &mut [u8],
    row_count: usize,
    emit: &E,
) -> Result<(), PageReadError> {
    let w = emit.width();
    debug_assert_eq!(dst.len(), row_count * w);
    let window = match slot_validity {
        SlotValidity::AllNull => return Ok(()),
        SlotValidity::AllValid => {
            let index_buf = IndexBuf::get_or_init(ctx.index_buf);
            return decode_dense(
                ctx.rle,
                ctx.rle_data,
                ctx.dict_len,
                dst,
                row_count,
                emit,
                index_buf,
            );
        }
        SlotValidity::Mixed(window) => window,
    };
    let index_buf = IndexBuf::get_or_init(ctx.index_buf);
    for block_start in (0..row_count).step_by(INDEX_BLOCK_LEN) {
        let block_rows = (row_count - block_start).min(INDEX_BLOCK_LEN);
        let block_bit_offset = window.bit_offset + block_start;
        let block_valid = if block_rows == row_count {
            window.ones_count as usize
        } else {
            count_ones_bits(window.bytes, block_bit_offset, block_rows) as usize
        };
        let block_dst = &mut dst[block_start * w..(block_start + block_rows) * w];
        if block_valid == block_rows {
            decode_dense(
                ctx.rle,
                ctx.rle_data,
                ctx.dict_len,
                block_dst,
                block_rows,
                emit,
                index_buf,
            )?;
        } else if block_valid > 0 {
            let indices = &mut index_buf[..block_valid];
            if let Some(repeated) =
                decode_indices_into(ctx.rle, ctx.rle_data, ctx.dict_len, indices)?
            {
                emit.emit_repeated(repeated, block_dst);
            } else {
                emit.spread_indices(
                    indices,
                    window.bytes,
                    block_bit_offset,
                    block_dst,
                    block_rows,
                    ctx.dense_staging,
                );
            }
        } else {
            // Every row of the block is null: nothing to decode.
        }
    }
    Ok(())
}

/// Gathers dense `BYTE_ARRAY` dictionary entries into `output`, one for each of its
/// offsets, leaving `rle` at the first value that did not fit if `output.values` runs out
/// of room.
///
/// UTF-8 was validated once when the dictionary page was loaded, so none is checked here.
///
/// Kept out of line: inlining this and its gather loops into `decode_step_values` spills
/// the short-slot base pointers and mask onto the stack inside the per-string loop
/// (+14% on `column_byte_array_dict_short/read`).
#[inline(never)]
fn decode_dict_byte_arrays(
    rle: &mut IntRleDecoder,
    rle_data: &[u8],
    dictionary: &DictionaryBuffer,
    output: ByteArrayOutput<'_>,
    index_buf: &mut Option<Box<IndexBuf>>,
) -> Result<DenseByteArrays, PageReadError> {
    // Validate `output` invariants once per step rather than on every RLE run.
    let count = byte_array_output_value_count(&output) as u32;
    let ByteArrayOutput {
        values: mut dst_values,
        offsets: mut dst_offsets,
        base_offset,
    } = output;
    let dict_len = dictionary.entry_count();
    let index_buf = IndexBuf::get_or_init(index_buf);
    let mut done = 0_u32;
    let mut bytes_written = 0_u32;
    let mut cur_offset = base_offset;

    while done < count {
        let rle_before = *rle;
        let remaining = count - done;
        let chunk = rle.decode_next_run(rle_data, index_buf, remaining, dict_len)?;
        let gathered = match chunk {
            RleChunk::Repeated { value, count: n } => dictionary.gather_byte_arrays_repeated(
                value,
                ByteArrayOutput {
                    values: dst_values,
                    offsets: &mut dst_offsets[..n as usize * 4],
                    base_offset: cur_offset,
                },
            ),
            RleChunk::Values { count: n } => {
                let n = n as usize;
                dictionary.gather_byte_arrays(
                    &index_buf[..n],
                    ByteArrayOutput {
                        values: dst_values,
                        offsets: &mut dst_offsets[..n * 4],
                        base_offset: cur_offset,
                    },
                )
            }
        };
        done += gathered.count;
        bytes_written += gathered.dst_written;
        cur_offset += gathered.dst_written;
        if let Some(next_value_size) = gathered.next_value_size {
            // The run was taken whole and only part of it fit: go back and pass over
            // that part alone, reporting the bytes remaining in the already-decoded
            // chunk so callers can size past the current run instead of one string.
            *rle = rle_before;
            rle.skip(rle_data, gathered.count)?;
            let chunk_remaining_bytes = match chunk {
                RleChunk::Repeated { value, count: n } => {
                    u64::from(dictionary.byte_array_entry_len(value))
                        * u64::from(n - gathered.count)
                }
                RleChunk::Values { count: n } => dictionary
                    .sum_byte_array_entry_lens(&index_buf[gathered.count as usize..n as usize]),
            };
            return DenseByteArrays::from_counts(
                done,
                bytes_written,
                Some(next_value_size),
                || Ok(chunk_remaining_bytes),
            );
        }
        dst_values = &mut dst_values[gathered.dst_written as usize..];
        dst_offsets = &mut dst_offsets[gathered.count as usize * 4..];
    }

    Ok(DenseByteArrays {
        count: done,
        bytes_written,
        output_full: None,
    })
}

/// Decodes one step's `BYTE_ARRAY` dictionary-encoded slots directly into 16-byte Arrow
/// `ByteView`s (`dst_views`) referencing the shared dictionary buffer at `buf_idx`, with
/// zero string-byte copies.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors decode_plain_byte_views_zero_copy target buffers and dictionary state"
)]
#[inline(never)]
fn decode_dict_byte_views_zero_copy(
    rle: &mut IntRleDecoder,
    rle_data: &[u8],
    dictionary: &DictionaryBuffer,
    slot_validity: SlotValidity<'_>,
    dst_views: &mut [u8],
    slot_count: u32,
    buf_idx: u32,
    index_buf: &mut Option<Box<IndexBuf>>,
) -> Result<Step, PageReadError> {
    debug_assert_eq!(dst_views.len(), slot_count as usize * 16);
    let value_count = slot_validity.value_count(slot_count);
    if value_count == 0 {
        dst_views.fill(0);
        return Ok(Step::whole(slot_count, 0, 0));
    }

    let dict_len = dictionary.entry_count();
    let index_buf = IndexBuf::get_or_init(index_buf);
    let mut done = 0_usize;
    let total = value_count as usize;
    while done < total {
        let remaining = (total - done) as u32;
        match rle.decode_next_run(rle_data, index_buf, remaining, dict_len)? {
            RleChunk::Repeated { value, count: n } => {
                let n = n as usize;
                dictionary.fill_repeated_byte_view(
                    value,
                    buf_idx,
                    &mut dst_views[done * 16..(done + n) * 16],
                );
                done += n;
            }
            RleChunk::Values { count: n } => {
                let n = n as usize;
                dictionary.gather_byte_views(
                    &index_buf[..n],
                    buf_idx,
                    &mut dst_views[done * 16..(done + n) * 16],
                );
                done += n;
            }
        }
    }

    if let SlotValidity::Mixed(window) = slot_validity {
        let covered = spread_views_in_place(dst_views, window, value_count);
        debug_assert_eq!(covered, slot_count);
    }
    Ok(Step::whole(slot_count, value_count, 0))
}
