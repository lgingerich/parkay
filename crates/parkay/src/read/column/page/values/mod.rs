//! A data page's values section: the cursor each encoding keeps across a page's steps
//! ([`ValuesState`]), and the one `match` a step on how the page encodes its values.
//!
//! Each encoding's cursor holds its Layer 2 decoder (`crate::encoding`), checks what its
//! header or length prefix says when the page begins and its end at the page's last
//! entry, and decodes a step's slots into the caller's buffers through `column/layout/`
//! (nullable block staging, Arrow offsets and UTF-8, conversions, and dictionary gathers).

mod alp;
mod delta;
#[cfg(feature = "frse")]
mod frse_values;
mod plain;
mod rle_boolean;
mod split;

#[cfg(feature = "frse")]
pub(in crate::read::column) use crate::encoding::frse_codec::FrseScratch;
pub(in crate::read::column) use delta::{
    DeltaByteArrayState, DeltaByteArrayValues, DeltaLengthValues, DeltaValues,
};
#[cfg(feature = "frse")]
pub(in crate::read::column) use frse_values::FrseSelectionScratch;
pub(super) use plain::PlainCursor;
pub(in crate::read::column) use split::SplitValues;

use super::filter::{EncodedFilter, FilterContext};
use super::header::PageEncoding;
use crate::encoding::rle::IntRleDecoder;
use crate::errors::PageReadError;
use crate::read::column::chunk::ChunkPlan;
use crate::read::column::layout::dictionary::{
    DictStepBuffers, DictionaryBuffer, DictionaryOutput, DictionaryValues, IndexBuf,
    begin_dictionary_indices, decode_dictionary_step,
};
use crate::read::column::layout::{
    PageEntries, PageValues, SlotValidity, Step, StoredForm, ValuesTarget,
};
use crate::read::column::output::ViewPageSink;
use crate::read::column::selection::RowSelectionMut;
use alp::AlpCursor;
use delta::{DeltaCursor, DeltaLengthCursor};
#[cfg(feature = "frse")]
pub(super) use frse_values::FrseCursor;
use rle_boolean::RleBooleanCursor;
use split::SplitCursor;

/// Slices the RLE dictionary indices payload off the raw `values` section, past its
/// 1-byte `bit_width` prefix (or empty if the section is empty).
#[inline]
fn dictionary_indices(values: &[u8]) -> &[u8] {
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
    /// `FRSE` `BYTE_ARRAY` values: the block's cursor.
    #[cfg(feature = "frse")]
    Frse(FrseCursor),
}

/// Page-invariant value-section metadata passed alongside [`ValuesState`] during
/// encoded predicate evaluation.
#[derive(Clone, Copy)]
pub(super) struct ValuesPage<'a> {
    pub(super) bytes: &'a [u8],
    pub(super) stored_form: StoredForm,
    pub(super) entry_count: u32,
}

/// The reader's buffers a data page's values are decoded with, beside the page's own
/// state: what outlives the page.
pub(in crate::read::column) struct ValuesBuffers<'a> {
    /// A dictionary-encoded page's entries.
    pub(in crate::read::column) dictionary: &'a DictionaryBuffer,
    /// A `DELTA_BYTE_ARRAY` page's decoder and the value before its next, which a page
    /// that begins sets.
    pub(in crate::read::column) delta_byte_array: &'a mut DeltaByteArrayState,
    /// Reusable 16 KiB staging buffer for nullable mixed fixed-width decoding.
    pub(in crate::read::column) dense_staging: &'a mut Vec<u8>,
    /// Reusable 2 KiB-aligned index buffer for dictionary decoding.
    pub(in crate::read::column) index_buf: &'a mut Option<Box<IndexBuf>>,
    /// Reusable scratch buffer for sorting unsorted ALP exception positions.
    pub(in crate::read::column) alp_unsorted_scratch: &'a mut Vec<u32>,
    /// Reusable scratch buffers for FRSE decoding and compressed-domain filtering.
    #[cfg(feature = "frse")]
    pub(in crate::read::column) frse_scratch: &'a mut FrseScratch,
    /// Reusable Layer 3 scratch bitmaps for nullable FRSE selection compaction.
    #[cfg(feature = "frse")]
    pub(in crate::read::column) frse_selection_scratch: &'a mut FrseSelectionScratch,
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
        #[cfg(feature = "frse")] frse_scratch: &mut FrseScratch,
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
            #[cfg(feature = "frse")]
            PageEncoding::Frse { validate_utf8 } => {
                frse_scratch.reset_page();
                let cursor =
                    FrseCursor::begin(values, validate_utf8, page_values, page_entry_count)?;
                Ok(Self::Frse(cursor))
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
    #[expect(
        clippy::too_many_arguments,
        reason = "internal page step forwarding values, plan, validity, target, buffers, page, and optional view sink"
    )]
    pub(super) fn decode_step(
        &mut self,
        values: &[u8],
        plan: ChunkPlan,
        slot_validity: SlotValidity<'_>,
        target: ValuesTarget<'_>,
        buffers: &mut ValuesBuffers<'_>,
        page: PageEntries,
        #[cfg(feature = "frse")] view_page_sink: Option<ViewPageSink<'_>>,
        #[cfg(not(feature = "frse"))] _view_page_sink: Option<ViewPageSink<'_>>,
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
            #[cfg(feature = "frse")]
            Self::Frse(cursor) => cursor.decode_step(
                values,
                slot_validity,
                target,
                buffers.frse_scratch,
                view_page_sink,
            ),
        }
    }

    /// Evaluates `context.filter` directly on `page` over `selection.row_count()` dense
    /// (non-null) values, combining the result into `selection` with bitwise AND.
    #[inline]
    pub(super) fn eval_predicate(
        &mut self,
        page: ValuesPage<'_>,
        buffers: &mut ValuesBuffers<'_>,
        context: FilterContext<'_>,
        selection: &mut RowSelectionMut<'_>,
    ) -> Result<(), PageReadError> {
        match (self, context.filter) {
            (Self::Dictionary { rle, .. }, EncodedFilter::DictionarySingleCode { code }) => {
                let count = selection.row_count();
                let buf = IndexBuf::get_or_init(buffers.index_buf);
                rle.eval_single_code(
                    dictionary_indices(page.bytes),
                    buf,
                    count,
                    buffers.dictionary.entry_count(),
                    code,
                    selection.bits_mut(),
                )?;
                Ok(())
            }
            (Self::Dictionary { rle, .. }, EncodedFilter::DictionaryBitset) => {
                let count = selection.row_count();
                let buf = IndexBuf::get_or_init(buffers.index_buf);
                rle.eval_bitset(
                    dictionary_indices(page.bytes),
                    buf,
                    count,
                    buffers.dictionary.entry_count(),
                    context.dict_match_bits,
                    selection.bits_mut(),
                )?;
                Ok(())
            }
            (Self::RleBoolean(rle), EncodedFilter::RleBoolean(target)) => {
                rle.eval_predicate(page.bytes, target, selection)
            }
            (Self::Alp(alp), EncodedFilter::AlpFloat { op, total_order }) => alp.eval_f32(
                page.bytes,
                op,
                total_order,
                buffers.alp_unsorted_scratch,
                selection,
            ),
            (Self::Alp(alp), EncodedFilter::AlpDouble { op, total_order }) => alp.eval_f64(
                page.bytes,
                op,
                total_order,
                buffers.alp_unsorted_scratch,
                selection,
            ),
            (Self::Plain(plain), EncodedFilter::PlainFixed(value_width)) => plain.eval_fixed(
                page.bytes,
                value_width,
                page.entry_count,
                context.predicate,
                context.in_scratch,
                selection,
            ),
            (Self::Plain(plain), EncodedFilter::PlainBits(target)) => {
                plain.eval_bits(page.bytes, page.entry_count, target, selection)
            }
            (Self::Plain(plain), EncodedFilter::Bytes(bytes_pred)) => plain.eval_byte_arrays(
                page.bytes,
                page.entry_count,
                bytes_pred,
                context.in_scratch,
                selection,
            ),
            (Self::DeltaBinaryPacked(delta), EncodedFilter::Delta(op)) => {
                delta.eval(page.bytes, op, selection)
            }
            (Self::ByteStreamSplit(split), EncodedFilter::ByteStreamSplit(op)) => {
                split.eval(page.bytes, page.entry_count, op, selection)
            }
            (Self::DeltaLengthByteArray(delta), EncodedFilter::Bytes(bytes_pred)) => {
                delta.eval_byte_arrays(page.bytes, bytes_pred, context.in_scratch, selection)
            }
            (Self::DeltaByteArray(values), EncodedFilter::Bytes(bytes_pred)) => {
                buffers.delta_byte_array.eval_byte_arrays(
                    page.bytes,
                    *values,
                    bytes_pred,
                    context.in_scratch,
                    selection,
                )
            }
            #[cfg(feature = "frse")]
            (Self::Frse(cursor), EncodedFilter::Bytes(bytes_pred)) => cursor.eval_byte_arrays(
                page.bytes,
                bytes_pred,
                context.frse_in_needles,
                buffers.frse_scratch,
                selection,
            ),
            _ => {
                debug_assert!(
                    false,
                    "eval_predicate called with unsupported (ValuesState, EncodedFilter) pair"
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
            #[cfg(feature = "frse")]
            Self::Frse(cursor) => cursor.skip(value_count),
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
            #[cfg(feature = "frse")]
            Self::Frse(cursor) => cursor.check_page_end(),
        }
    }
}
