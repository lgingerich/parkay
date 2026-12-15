//! A data page's values section: the cursor each encoding keeps across a page's steps
//! ([`ValuesState`]), and the one `match` a step on how the page encodes its values.
//!
//! Each encoding's cursor holds its Layer 2 decoder (`crate::encoding`), checks what its
//! header or length prefix says when the page begins and its end at the page's last
//! entry, and decodes a step's slots into the caller's buffers through `column/layout/`
//! (nullable block staging, Arrow offsets and UTF-8, conversions, and dictionary gathers).

mod alp;
mod delta;
mod plain;
mod rle_boolean;
mod split;

pub(in crate::column) use delta::{
    DeltaByteArrayState, DeltaByteArrayValues, DeltaLengthValues, DeltaValues,
};
pub(super) use plain::PlainCursor;
pub(in crate::column) use split::SplitValues;

use super::filter::{DictionaryMatch, EncodedFilterContext};
use super::header::PageEncoding;
use crate::column::chunk::ChunkPlan;
use crate::column::layout::dictionary::{
    DictStepBuffers, DictionaryBuffer, DictionaryOutput, DictionaryValues, INDEX_BLOCK_LEN,
    IndexBuf, begin_dictionary_indices, decode_dictionary_step,
};
use crate::column::layout::{
    PageEntries, PageValues, SlotValidity, Step, StoredForm, ValuesTarget,
};
use crate::column::predicate::{FilterKind, dict_match_bit};
use crate::column::selection::RowSelectionMut;
use crate::encoding::rle::{IntRleDecoder, RleChunk};
use crate::errors::PageReadError;
use alp::AlpCursor;
use delta::{DeltaCursor, DeltaLengthCursor};
use rle_boolean::RleBooleanCursor;
use split::SplitCursor;

/// Slices the RLE dictionary indices payload off the raw `values` section, past its
/// 1-byte `bit_width` prefix (or empty if the section is empty).
#[inline]
pub(super) fn dictionary_indices(values: &[u8]) -> &[u8] {
    values.get(1..).unwrap_or(&[])
}

/// Values-section decoding cursor for a ready page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ValuesState {
    /// PLAIN encoding: dense values consumed (fixed-width values and bits) or bytes
    /// consumed (`BYTE_ARRAY`).
    Plain(PlainCursor),
    /// Dictionary-encoded indices (`RLE_DICTIONARY` / `PLAIN_DICTIONARY`), and what a
    /// materialized read looks up for them.
    Dictionary {
        rle: IntRleDecoder,
        values: DictionaryValues,
    },
    /// `BYTE_STREAM_SPLIT` values: dense values consumed.
    ByteStreamSplit(SplitCursor),
    /// `DELTA_BINARY_PACKED` values: the stream's decoder.
    DeltaBinaryPacked(DeltaCursor),
    /// `DELTA_LENGTH_BYTE_ARRAY` values: the section's decoder.
    DeltaLengthByteArray(DeltaLengthCursor),
    /// `DELTA_BYTE_ARRAY` values, what they decode to: the section's decoder and the
    /// value before its next are the reader's ([`DeltaByteArrayState`]).
    DeltaByteArray(DeltaByteArrayValues),
    /// `ALP` `FLOAT` or `DOUBLE` values: the section's decoder.
    Alp(AlpCursor),
    /// `RLE` `BOOLEAN` values: the stream's decoder.
    RleBoolean(RleBooleanCursor),
}

/// The reader's buffers a data page's values are decoded with, beside the page's own
/// state: what outlives the page.
pub(in crate::column) struct ValuesBuffers<'a> {
    /// A dictionary-encoded page's entries.
    pub(in crate::column) dictionary: &'a DictionaryBuffer,
    /// A `DELTA_BYTE_ARRAY` page's decoder and the value before its next, which a page
    /// that begins sets.
    pub(in crate::column) delta_byte_array: &'a mut DeltaByteArrayState,
    /// Reusable 16 KiB staging buffer for nullable mixed fixed-width decoding.
    pub(in crate::column) dense_staging: &'a mut Vec<u8>,
    /// Reusable 2 KiB-aligned index buffer for dictionary decoding.
    pub(in crate::column) index_buf: &'a mut Option<Box<IndexBuf>>,
    /// Reusable scratch buffer for sorting unsorted ALP exception positions.
    pub(in crate::column) alp_unsorted_scratch: &'a mut Vec<u32>,
}

impl ValuesState {
    /// The state at the first value of a PLAIN page.
    pub(super) const fn plain() -> Self {
        Self::Plain(PlainCursor::new())
    }

    /// The state at the first value of `values`, the raw values section of a page of
    /// `page_entry_count` entries holding `page_values`.
    ///
    /// What each encoding can check of its values (including encoding-specific sub-headers
    /// such as a dictionary `bit_width` or an `RLE` boolean length prefix) before any
    /// entry is read is checked here.
    pub(super) fn begin(
        encoding: PageEncoding,
        values: &[u8],
        page_values: PageValues,
        page_entry_count: u32,
        delta_byte_array: &mut DeltaByteArrayState,
    ) -> Result<Self, PageReadError> {
        match encoding {
            PageEncoding::Plain => Ok(Self::plain()),
            PageEncoding::Dictionary(dictionary_values) => {
                let rle = begin_dictionary_indices(values, page_values)?;
                Ok(Self::Dictionary {
                    rle,
                    values: dictionary_values,
                })
            }
            PageEncoding::ByteStreamSplit(split_values) => {
                Ok(Self::ByteStreamSplit(SplitCursor::new(split_values)))
            }
            PageEncoding::DeltaBinaryPacked(value_type) => {
                let delta = DeltaCursor::begin(values, value_type, page_values, page_entry_count)?;
                Ok(Self::DeltaBinaryPacked(delta))
            }
            PageEncoding::DeltaLengthByteArray(delta_length_values) => {
                let cursor = DeltaLengthCursor::begin(
                    values,
                    delta_length_values,
                    page_values,
                    page_entry_count,
                )?;
                Ok(Self::DeltaLengthByteArray(cursor))
            }
            PageEncoding::DeltaByteArray(delta_byte_array_values) => {
                delta_byte_array.begin(values, page_values, page_entry_count)?;
                Ok(Self::DeltaByteArray(delta_byte_array_values))
            }
            PageEncoding::Alp(value_type) => {
                let alp = AlpCursor::begin(values, value_type, page_values, page_entry_count)?;
                Ok(Self::Alp(alp))
            }
            PageEncoding::RleBoolean => {
                let rle = RleBooleanCursor::begin(values, page_values, page_entry_count)?;
                Ok(Self::RleBoolean(rle))
            }
        }
    }

    /// Decodes the values of one step's slots, whose validity is `slot_validity`, from
    /// `values`, the page's values section, into `target`: the one `match` a step on how
    /// the page encodes its values. What each encoding writes was settled when the page's
    /// header was parsed, against the chunk's values, so no arm here can be handed values
    /// it does not hold.
    ///
    /// Inlined into the page's read, as it was when both were in one module: out of line,
    /// every step pays a call and the PLAIN arm's kernels are inlined here instead.
    #[inline]
    pub(super) fn decode_step(
        &mut self,
        values: &[u8],
        plan: ChunkPlan,
        slot_validity: SlotValidity<'_>,
        target: ValuesTarget<'_>,
        buffers: &mut ValuesBuffers<'_>,
        page: PageEntries,
    ) -> Result<Step, PageReadError> {
        // Only a dictionary-encoded page is read as codes: the reader's `page_begin` turns
        // away every other data page of a chunk read as them.
        debug_assert!(plan.codes.is_none() || matches!(self, Self::Dictionary { .. }));
        match self {
            Self::Plain(cursor) => cursor.decode_step(
                values,
                plan.values_decode,
                slot_validity,
                target,
                page,
                buffers.dense_staging,
            ),
            Self::Dictionary {
                rle,
                values: dictionary_values,
            } => {
                let output = DictionaryOutput::new(*dictionary_values, plan.codes);
                let indices = dictionary_indices(values);
                decode_dictionary_step(
                    rle,
                    indices,
                    output,
                    slot_validity,
                    target,
                    &mut DictStepBuffers {
                        dictionary: buffers.dictionary,
                        index_buf: buffers.index_buf,
                        dense_staging: buffers.dense_staging,
                    },
                )
            }
            Self::ByteStreamSplit(split) => split.decode_step(
                values,
                slot_validity,
                target,
                page.count,
                buffers.dense_staging,
            ),
            Self::DeltaBinaryPacked(delta) => {
                delta.decode_step(values, slot_validity, target, buffers.dense_staging)
            }
            Self::DeltaLengthByteArray(delta_length) => {
                delta_length.decode_step(values, slot_validity, target, buffers.dense_staging)
            }
            Self::DeltaByteArray(delta_byte_array_values) => buffers.delta_byte_array.decode_step(
                values,
                *delta_byte_array_values,
                slot_validity,
                target,
                buffers.dense_staging,
            ),
            Self::Alp(alp) => alp.decode_step(
                values,
                slot_validity,
                target,
                buffers.dense_staging,
                buffers.alp_unsorted_scratch,
            ),
            Self::RleBoolean(rle) => rle.decode_step(values, slot_validity, target),
        }
    }

    /// Evaluates `context` directly on `values` over `selection.row_count()` dense
    /// (non-null) values, combining the result into `selection` with bitwise AND.
    #[inline]
    pub(super) fn eval_predicate(
        &mut self,
        values: &[u8],
        buffers: &mut ValuesBuffers<'_>,
        context: EncodedFilterContext<'_>,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(), PageReadError> {
        match self {
            Self::Dictionary { rle, .. } => eval_dictionary_predicate(
                rle,
                dictionary_indices(values),
                buffers.dictionary.entry_count(),
                context.dictionary_match,
                buffers.index_buf,
                selection,
            ),
            Self::RleBoolean(rle) => {
                let FilterKind::Boolean(target) = context.predicate.kind() else {
                    debug_assert!(false, "RLE boolean pushdown requires boolean predicate");
                    return Ok(());
                };
                rle.eval_predicate(values, target, selection)
            }
            Self::Alp(alp) => alp.eval_predicate(
                values,
                context.predicate,
                buffers.alp_unsorted_scratch,
                selection,
            ),
            Self::Plain(_)
            | Self::ByteStreamSplit(_)
            | Self::DeltaBinaryPacked(_)
            | Self::DeltaLengthByteArray(_)
            | Self::DeltaByteArray(_) => {
                debug_assert!(
                    false,
                    "eval_predicate called on encoding without encoded pushdown support"
                );
                Ok(())
            }
        }
    }

    /// Passes over `value_count` values of `values`, the values section of a page of
    /// `page_entry_count` entries whose PLAIN values are stored as `stored_form`, without
    /// writing them.
    pub(super) fn skip(
        &mut self,
        values: &[u8],
        value_count: u32,
        stored_form: StoredForm,
        page_entry_count: u32,
        delta_byte_array: &mut DeltaByteArrayState,
    ) -> Result<(), PageReadError> {
        match self {
            Self::Plain(plain) => plain.skip(values, value_count, stored_form, page_entry_count),
            Self::Dictionary { rle, .. } => Ok(rle.skip(dictionary_indices(values), value_count)?),
            Self::ByteStreamSplit(split) => split.skip(values, value_count, page_entry_count),
            Self::DeltaBinaryPacked(delta) => delta.skip(values, value_count),
            Self::DeltaLengthByteArray(delta_length) => delta_length.skip(values, value_count),
            Self::DeltaByteArray(delta_byte_array_values) => {
                delta_byte_array.skip(values, *delta_byte_array_values, value_count)
            }
            Self::Alp(alp) => alp.skip(values, value_count),
            Self::RleBoolean(rle) => rle.skip(values, value_count),
        }
    }

    /// Checks, at a page's last entry, that its entries read all of `values`, the values
    /// section of a page of `page_entry_count` entries: each encoding holds its values to
    /// the section's end in its own way. Dictionary indices are not held to it.
    pub(super) fn check_page_end(
        self,
        stored_form: StoredForm,
        values: &[u8],
        page_entry_count: u32,
        delta_byte_array: &DeltaByteArrayState,
    ) -> Result<(), PageReadError> {
        match self {
            Self::Plain(plain) => plain.check_page_end(stored_form, values, page_entry_count),
            Self::Dictionary { .. } => Ok(()),
            Self::ByteStreamSplit(split) => split.check_page_end(values, page_entry_count),
            Self::DeltaBinaryPacked(delta) => delta.check_page_end(values, page_entry_count),
            Self::DeltaLengthByteArray(delta_length) => {
                delta_length.check_page_end(values, page_entry_count)
            }
            Self::DeltaByteArray(_) => delta_byte_array.check_page_end(values, page_entry_count),
            Self::Alp(alp) => alp.check_page_end(values, page_entry_count),
            Self::RleBoolean(rle) => rle.check_page_end(values, page_entry_count),
        }
    }
}

/// Evaluates `dictionary_match` over `selection.row_count()` dense (non-null)
/// dictionary-encoded indices directly from `rle`, evaluating `RleChunk::Repeated` once
/// per run and `RleChunk::Values` via single-code comparison or bitset lookup.
fn eval_dictionary_predicate(
    rle: &mut IntRleDecoder,
    indices: &[u8],
    dictionary_len: u32,
    dictionary_match: DictionaryMatch<'_>,
    index_buf: &mut Option<Box<IndexBuf>>,
    selection: &mut RowSelectionMut<'_>,
) -> Result<(), PageReadError> {
    let count = selection.row_count();
    let buf = IndexBuf::get_or_init(index_buf);
    let mut done = 0_u32;
    while done < count {
        let remaining = count - done;
        match rle.decode_next_run(indices, buf, remaining, dictionary_len)? {
            RleChunk::Repeated { value, count: n } => {
                if !dictionary_match.matches(value) {
                    selection.fill_range(done, n, false);
                }
                done += n;
            }
            RleChunk::Values { count: n } => {
                let mut mask = [0_u8; INDEX_BLOCK_LEN / 8];
                let mut offset = 0_usize;
                let n_usize = n as usize;
                match dictionary_match {
                    DictionaryMatch::SingleCode { code } => {
                        while offset < n_usize {
                            let take = (n_usize - offset).min(64);
                            let mut word = 0_u64;
                            for bit in 0..take {
                                if buf[offset + bit] == code {
                                    word |= 1_u64 << bit;
                                }
                            }
                            let byte_pos = offset >> 3;
                            mask[byte_pos..byte_pos + 8].copy_from_slice(&word.to_le_bytes());
                            offset += take;
                        }
                    }
                    DictionaryMatch::Bitset(match_bits) => {
                        while offset < n_usize {
                            let take = (n_usize - offset).min(64);
                            let mut word = 0_u64;
                            for bit in 0..take {
                                if dict_match_bit(match_bits, buf[offset + bit]) {
                                    word |= 1_u64 << bit;
                                }
                            }
                            let byte_pos = offset >> 3;
                            mask[byte_pos..byte_pos + 8].copy_from_slice(&word.to_le_bytes());
                            offset += take;
                        }
                    }
                    DictionaryMatch::None => {
                        selection.fill_range(done, n, false);
                        done += n;
                        continue;
                    }
                }
                selection.and_range(done, &mask, 0, n);
                done += n;
            }
        }
    }
    Ok(())
}
