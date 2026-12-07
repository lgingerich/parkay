//! Arrow-ready dictionary storage, gather/narrow-code kernels, and dictionary data-page
//! decoding for fixed-width values, `BYTE_ARRAY` strings, and narrow dictionary codes.
//!
//! Reader-owned dictionary storage is rounded up to a power-of-two entry count, so
//! indexing by `(index as usize) & (capacity - 1)` after block-level validation proves
//! every access in bounds to the compiler and drops per-element bounds checks in safe
//! Rust.

use super::byte_array::{ByteArrayOutput, byte_array_output_value_count, decode_byte_array_slots};
use super::{
    CodeWidth, CodesDecode, DenseByteArrays, PageValues, SlotValidity, Step, ValuesTarget,
};
use crate::encoding::ValueWidth;
use crate::encoding::rle::{IntRleDecoder, RleChunk};
use crate::errors::PageReadError;
use crate::primitives::{
    BitMaskSlice, copy_bytes_slack, count_ones_bits, for_each_set_run, spread_mapped, spread_values,
};

/// Trailing zero padding appended to `BYTE_ARRAY` dictionary value buffers so 32-byte
/// fixed-block copies for short strings never read past the end of the buffer.
const DICT_VALUE_PAD: usize = 32;

/// Fixed slot size (in bytes) for short-string dictionary entries.
const SHORT_DICT_SLOT_SIZE: usize = 32;

/// Maximum dictionary entry count that builds fixed 32-byte short-string slots (caps
/// slot storage at 2 MiB, where a dictionary would already be cache-miss bound).
const SHORT_DICT_MAX_ENTRIES: usize = 65_536;

/// Number of indices unpacked per stack block during fused RLE + gather loops.
const INDEX_BLOCK_LEN: usize = 512;

/// Stack buffer of [`INDEX_BLOCK_LEN`] decoded dictionary indices (2 KiB), aligned to its
/// own size so it never straddles a 4 KiB or 16 KiB OS page boundary regardless of caller
/// stack depth (crossing a 16 KiB page boundary inside the hot unpack + narrow-code loop
/// costs ~300–450 µs on Apple M3 Max).
#[repr(align(2048))]
struct IndexBuf([u32; INDEX_BLOCK_LEN]);

/// Reusable reader-owned storage for the current chunk's decoded dictionary entries,
/// for materialized reads.
///
/// Both fixed-width values and `BYTE_ARRAY` entry tables are padded up to a power-of-two
/// entry count so gather kernels index via `index & (capacity - 1)` without per-element
/// bounds checks after block-level validation.
#[derive(Debug, Default)]
pub(in crate::column) struct DictionaryBuffer {
    /// Number of entries in the loaded dictionary.
    entry_count: u32,
    /// For fixed-width columns: power-of-two `entry_count * W` bytes.
    /// For `BYTE_ARRAY` columns: concatenated UTF-8/binary bytes plus `DICT_VALUE_PAD`
    /// trailing zero bytes.
    values: Vec<u8>,
    /// For `BYTE_ARRAY` columns: power-of-two `[start, len]` pairs into `values`.
    entries: Vec<[u32; 2]>,
    /// Fixed 32-byte slots for short-string `BYTE_ARRAY` dictionaries (non-empty iff all
    /// entries are `<= 32` bytes and `entry_count <= SHORT_DICT_MAX_ENTRIES`). Gathering
    /// from them skips the `[start, len]` indirection (measured at 19–29% of short-string
    /// dictionary reads; `docs/perf/column-read.md`).
    short_slots: Vec<[u8; SHORT_DICT_SLOT_SIZE]>,
    /// Lengths matching `short_slots` (same power-of-two length).
    short_lens: Vec<u8>,
    /// For `BYTE_ARRAY` columns: the strings' ending offsets as a PLAIN read writes them,
    /// kept to reuse its allocation from chunk to chunk.
    offsets: Vec<u8>,
}

impl DictionaryBuffer {
    /// Clears any previously loaded dictionary, resetting `entry_count` to `0` while
    /// keeping allocated capacities for reuse.
    pub(in crate::column) fn clear(&mut self) {
        self.entry_count = 0;
        self.short_slots.clear();
        self.short_lens.clear();
        self.values.clear();
        self.offsets.clear();
    }

    /// Prepares storage for `entry_count` fixed-width entries of `value_size` bytes each,
    /// padded with zeros up to a power-of-two entry count, and returns the slice to decode
    /// `entry_count` entries into.
    pub(in crate::column) fn prepare_fixed(
        &mut self,
        entry_count: u32,
        value_size: u32,
    ) -> &mut [u8] {
        self.clear();
        let capacity = (entry_count as usize).max(1).next_power_of_two();
        // Fixed-width entries are padded with zeros to the power-of-two capacity.
        // A dictionary of no entries holds nothing, and no index can be looked up
        // in it: padding it to one entry would allocate a whole value, which for a
        // `FIXED_LEN_BYTE_ARRAY` the schema alone may make gigabytes wide.
        let entry_capacity = if entry_count == 0 { 0 } else { capacity };
        self.values.resize(entry_capacity * value_size as usize, 0);
        let entries_size = entry_count as usize * value_size as usize;
        &mut self.values[..entries_size]
    }

    /// Marks `entry_count` fixed-width entries as loaded.
    pub(in crate::column) const fn finish_fixed(&mut self, entry_count: u32) {
        self.entry_count = entry_count;
    }

    /// Prepares storage for `entry_count` variable-width byte-array entries from a page of
    /// `uncompressed_size` bytes, returning `(values_buf, offsets_buf)` to decode into.
    pub(in crate::column) fn prepare_byte_arrays(
        &mut self,
        uncompressed_size: u32,
        entry_count: u32,
    ) -> (&mut [u8], &mut [u8]) {
        self.clear();
        // A dictionary's strings take no more than the page's decompressed bytes.
        self.values.resize(uncompressed_size as usize, 0);
        self.offsets.resize(entry_count as usize * 4, 0);
        (&mut self.values, &mut self.offsets)
    }

    /// Finalizes `entry_count` variable-width entries after `bytes_written` string bytes
    /// and their ending offsets were decoded into the slices returned by
    /// [`prepare_byte_arrays`](Self::prepare_byte_arrays).
    pub(in crate::column) fn finish_byte_arrays(&mut self, entry_count: u32, bytes_written: usize) {
        let capacity = (entry_count as usize).max(1).next_power_of_two();
        self.byte_array_entries_build(bytes_written, capacity);
        self.entry_count = entry_count;
    }

    /// Bytes allocated for the entries' values.
    #[cfg(test)]
    pub(in crate::column) fn values_capacity(&self) -> usize {
        self.values.capacity()
    }

    /// Turns the ending offsets of the dictionary's strings, read into `self.offsets`, into
    /// `[start, len]` entries padded to `capacity`, pads the strings, and builds the short
    /// slots when every string fits one.
    fn byte_array_entries_build(&mut self, bytes_written: usize, capacity: usize) {
        // Pad `values` so 32-byte block copies of short strings stay in bounds.
        self.values.truncate(bytes_written);
        self.values.resize(bytes_written + DICT_VALUE_PAD, 0);
        self.entries.clear();
        self.entries.reserve(capacity);
        let mut start = 0_u32;
        let mut len_max = 0_u32;
        for end in self.offsets.as_chunks::<4>().0 {
            let end = u32::from_le_bytes(*end);
            self.entries.push([start, end - start]);
            len_max = len_max.max(end - start);
            start = end;
        }
        let entry_count = self.entries.len();
        self.entries.resize(capacity, [0, 0]);
        if (len_max as usize) <= SHORT_DICT_SLOT_SIZE && entry_count <= SHORT_DICT_MAX_ENTRIES {
            self.short_slots
                .resize(capacity, [0_u8; SHORT_DICT_SLOT_SIZE]);
            self.short_lens.resize(capacity, 0);
            for (index, &[entry_start, len]) in self.entries[..entry_count].iter().enumerate() {
                let range = entry_start as usize..(entry_start + len) as usize;
                self.short_slots[index][..range.len()].copy_from_slice(&self.values[range]);
                self.short_lens[index] = u8::try_from(len).unwrap_or(0);
            }
        }
    }

    /// Gathers the strings at validated `indices` into `output`, from the short slots when
    /// the dictionary has them.
    fn gather_byte_arrays(
        &self,
        indices: &[u32],
        output: ByteArrayOutput<'_>,
    ) -> ByteArrayGatherResult {
        if self.short_slots.is_empty() {
            gather_byte_arrays(&self.values, &self.entries, indices, output)
        } else {
            gather_byte_arrays_short_slots(&self.short_slots, &self.short_lens, indices, output)
        }
    }

    /// Repeats the string at validated `index` once per entry of `output.offsets`.
    fn gather_byte_arrays_repeated(
        &self,
        index: u32,
        output: ByteArrayOutput<'_>,
    ) -> ByteArrayGatherResult {
        gather_byte_arrays_repeated(&self.values, &self.entries, index, output)
    }
}

/// What decoded dictionary indices are written out as: the fixed-width values they index
/// (of any width), or the indices themselves as narrow unsigned codes (`1 | 2 | 4` bytes).
trait DenseEmit {
    /// Where [`spread_indices`](Self::spread_indices) stages a block of dense values, made
    /// once per decode step: sized to the emitter's width, or `()` for one that stages
    /// nothing.
    type DenseScratch;
    /// Bytes each row takes in the output. A constant for every emitter but
    /// [`FixedGatherWidth`].
    fn width(&self) -> usize;
    fn dense_scratch(&self) -> Self::DenseScratch;
    fn emit_repeated(&self, value: u32, dst: &mut [u8]);
    fn emit_values(&self, indices: &[u32], dst: &mut [u8]);
    /// Spreads `indices` (length = valid count in `row_count`, at most
    /// [`INDEX_BLOCK_LEN`]) into `dst` according to `validity`, staging in
    /// `dense_scratch` where that avoids gathering dictionary values for null rows.
    fn spread_indices(
        &self,
        indices: &[u32],
        validity: &[u8],
        bit_offset: usize,
        dst: &mut [u8],
        row_count: usize,
        dense_scratch: &mut Self::DenseScratch,
    );
}

/// Emits the `W`-byte values of a power-of-two fixed-width dictionary.
struct FixedGather<'a, const W: usize>(&'a [u8]);

impl<const W: usize> DenseEmit for FixedGather<'_, W> {
    /// One block of dense values, gathered before they are spread over the block's rows.
    type DenseScratch = [[u8; W]; INDEX_BLOCK_LEN];
    fn width(&self) -> usize {
        W
    }
    fn dense_scratch(&self) -> Self::DenseScratch {
        [[0; W]; INDEX_BLOCK_LEN]
    }
    fn emit_repeated(&self, value: u32, dst: &mut [u8]) {
        fill_fixed::<W>(self.0, value, dst);
    }
    fn emit_values(&self, indices: &[u32], dst: &mut [u8]) {
        gather_fixed::<W>(self.0, indices, dst);
    }
    fn spread_indices(
        &self,
        indices: &[u32],
        validity: &[u8],
        bit_offset: usize,
        dst: &mut [u8],
        row_count: usize,
        dense_scratch: &mut Self::DenseScratch,
    ) {
        let dense = &mut dense_scratch.as_flattened_mut()[..indices.len() * W];
        gather_fixed::<W>(self.0, indices, dense);
        debug_assert_eq!(dst.len(), row_count * W);
        let window = BitMaskSlice {
            bytes: validity,
            bit_offset,
            // A step's rows are a `u32`, and its indices no more.
            ones_count: u32::try_from(indices.len()).unwrap_or(u32::MAX),
        };
        spread_values::<W>(dense, window, dst);
    }
}

/// Emits the values of a power-of-two fixed-width dictionary whose width is known only at
/// run time.
struct FixedGatherWidth<'a> {
    dictionary: &'a [u8],
    width: usize,
}

impl DenseEmit for FixedGatherWidth<'_> {
    /// A run-time width does not bound a block of dense values, so they are gathered
    /// straight into their rows instead.
    type DenseScratch = ();
    fn width(&self) -> usize {
        self.width
    }
    fn dense_scratch(&self) -> Self::DenseScratch {}
    fn emit_repeated(&self, value: u32, dst: &mut [u8]) {
        fill_fixed_width(self.dictionary, self.width, value, dst);
    }
    fn emit_values(&self, indices: &[u32], dst: &mut [u8]) {
        gather_fixed_width(self.dictionary, self.width, indices, dst);
    }
    fn spread_indices(
        &self,
        indices: &[u32],
        validity: &[u8],
        bit_offset: usize,
        dst: &mut [u8],
        _row_count: usize,
        (): &mut Self::DenseScratch,
    ) {
        spread_gather_fixed_width(
            self.dictionary,
            self.width,
            indices,
            validity,
            bit_offset,
            dst,
        );
    }
}

/// Emits the indices themselves as `W`-byte unsigned codes.
struct Codes<const W: usize>;

impl<const W: usize> DenseEmit for Codes<W> {
    /// Codes are written as they are spread, so nothing is staged.
    type DenseScratch = ();
    fn width(&self) -> usize {
        W
    }
    fn dense_scratch(&self) -> Self::DenseScratch {}
    fn emit_repeated(&self, value: u32, dst: &mut [u8]) {
        fill_codes::<W>(value, dst);
    }
    fn emit_values(&self, indices: &[u32], dst: &mut [u8]) {
        write_codes::<W>(indices, dst);
    }
    fn spread_indices(
        &self,
        indices: &[u32],
        validity: &[u8],
        bit_offset: usize,
        dst: &mut [u8],
        row_count: usize,
        (): &mut Self::DenseScratch,
    ) {
        spread_codes::<W>(indices, validity, bit_offset, dst, row_count);
    }
}

/// Decodes `dst.len() / emit.width()` dense dictionary indices from `rle` via `emit`,
/// reusing `index_buf`.
fn decode_dense<E: DenseEmit>(
    rle: &mut IntRleDecoder,
    rle_data: &[u8],
    dict_len: u32,
    dst: &mut [u8],
    emit: &E,
    index_buf: &mut [u32; INDEX_BLOCK_LEN],
) -> Result<(), PageReadError> {
    let w = emit.width();
    let count = dst.len() / w;
    let mut done = 0_usize;
    while done < count {
        let remaining = (count - done) as u32;
        match rle.decode_next_run(rle_data, index_buf, remaining, dict_len)? {
            RleChunk::Repeated { value, count: n } => {
                let n = n as usize;
                emit.emit_repeated(value, &mut dst[done * w..(done + n) * w]);
                done += n;
            }
            RleChunk::Values { count: n } => {
                let n = n as usize;
                emit.emit_values(&index_buf[..n], &mut dst[done * w..(done + n) * w]);
                done += n;
            }
        }
    }
    Ok(())
}

/// Decodes `dst.len()` dictionary indices into `dst`. Returns `Ok(Some(value))` if a
/// single repeated RLE run covers the entire slice without touching `dst`, or `Ok(None)`
/// once `dst` holds the decoded indices.
fn decode_indices_into(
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
pub(in crate::column) enum DictionaryValues {
    /// Entries of this width, as the dictionary holds them: stored values as they are,
    /// or converted ones at the width the conversion made them.
    Fixed(ValueWidth),
    /// Byte arrays, as Arrow offsets and bytes.
    ByteArray,
}

/// What one step writes for a dictionary-encoded page's indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::column) enum DictionaryOutput {
    /// The entries the indices name.
    Values(DictionaryValues),
    /// The indices themselves, as narrow unsigned codes.
    Codes(CodesDecode),
}

impl DictionaryOutput {
    /// The codes a read asked for, or else the page's values.
    pub(in crate::column) const fn new(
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
pub(in crate::column) fn begin_dictionary_indices(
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

/// Decodes one step's slots from `indices`, a dictionary-encoded page's indices, into
/// `target`: the one `match` a dictionary step on what it writes.
pub(in crate::column) fn decode_dictionary_step(
    rle: &mut IntRleDecoder,
    indices: &[u8],
    dictionary: &DictionaryBuffer,
    output: DictionaryOutput,
    slot_validity: SlotValidity<'_>,
    target: ValuesTarget<'_>,
) -> Result<Step, PageReadError> {
    let slot_count = target.slot_count;
    let value_count = slot_validity.value_count(slot_count);
    match output {
        DictionaryOutput::Values(DictionaryValues::Fixed(value_width)) => {
            let dst = target.values;
            decode_dict_fixed_slots(rle, indices, dictionary, value_width, slot_validity, dst)?;
            Ok(Step::whole(slot_count, value_count, dst.len()))
        }
        // A dictionary's entries were validated as UTF-8, if asked, when it was loaded.
        DictionaryOutput::Values(DictionaryValues::ByteArray) => {
            decode_byte_array_slots(slot_validity, target, false, |dense| {
                decode_dict_byte_arrays(rle, indices, dictionary, dense)
            })
        }
        DictionaryOutput::Codes(codes) => {
            let dst = target.values;
            decode_dict_code_slots(
                rle,
                indices,
                codes.dictionary_value_count,
                codes.code_width,
                slot_validity,
                dst,
            )?;
            Ok(Step::whole(slot_count, value_count, dst.len()))
        }
    }
}

/// Decodes one step's fixed-width dictionary-encoded rows into `dst`, which holds exactly
/// those rows.
///
/// Kept out of line: each width's emitter stages a block of dense values on the stack
/// (8 KiB for 16-byte values), and inlined into the per-step page read that frame is
/// carried by PLAIN steps too (`ActivePage::read` took 10.8 KiB of stack inlined, 2.6 KiB
/// not; dictionary reads measured unchanged).
#[inline(never)]
fn decode_dict_fixed_slots(
    rle: &mut IntRleDecoder,
    rle_data: &[u8],
    dictionary: &DictionaryBuffer,
    value_width: ValueWidth,
    slot_validity: SlotValidity<'_>,
    dst: &mut [u8],
) -> Result<(), PageReadError> {
    let dict_len = dictionary.entry_count;
    let values = dictionary.values.as_slice();
    match value_width.bytes() {
        4 => {
            let emit = FixedGather::<4>(values);
            decode_dict_emit(rle, rle_data, dict_len, slot_validity, dst, &emit)
        }
        8 => {
            let emit = FixedGather::<8>(values);
            decode_dict_emit(rle, rle_data, dict_len, slot_validity, dst, &emit)
        }
        // UUIDs, and decimals of up to 38 digits once converted: a constant width makes
        // each row two 8-byte moves instead of a copy of a run-time length.
        // Note: 32-byte decimals (39 to 76 digits) take the run-time width, whose 32-byte
        // block copy needs no call; a constant 32 is added if a benchmark shows it pays.
        16 => {
            let emit = FixedGather::<16>(values);
            decode_dict_emit(rle, rle_data, dict_len, slot_validity, dst, &emit)
        }
        _ => {
            let emit = FixedGatherWidth {
                dictionary: values,
                width: value_width.bytes_usize(),
            };
            decode_dict_emit(rle, rle_data, dict_len, slot_validity, dst, &emit)
        }
    }
}

/// Decodes one step's dictionary indices as narrow codes (`u8`/`u16`/`u32`) into `dst`,
/// which holds exactly those rows.
fn decode_dict_code_slots(
    rle: &mut IntRleDecoder,
    rle_data: &[u8],
    dict_len: u32,
    code_width: CodeWidth,
    slot_validity: SlotValidity<'_>,
    dst: &mut [u8],
) -> Result<(), PageReadError> {
    match code_width {
        CodeWidth::One => {
            decode_dict_emit(rle, rle_data, dict_len, slot_validity, dst, &Codes::<1>)
        }
        CodeWidth::Two => {
            decode_dict_emit(rle, rle_data, dict_len, slot_validity, dst, &Codes::<2>)
        }
        CodeWidth::Four => {
            decode_dict_emit(rle, rle_data, dict_len, slot_validity, dst, &Codes::<4>)
        }
    }
}

/// Decodes one step's dictionary indices into `dst` through `emit`, by the validity of
/// the step's rows.
///
/// Rows with nulls go in blocks of [`INDEX_BLOCK_LEN`], with one `index_buf` and one
/// `dense_scratch` for the whole step: a block of only valid rows is decoded as dense, a
/// block whose valid rows are one repeated run is filled, and any other block has its
/// valid rows' indices decoded and spread over its rows.
fn decode_dict_emit<E: DenseEmit>(
    rle: &mut IntRleDecoder,
    rle_data: &[u8],
    dict_len: u32,
    slot_validity: SlotValidity<'_>,
    dst: &mut [u8],
    emit: &E,
) -> Result<(), PageReadError> {
    let mut index_buf = IndexBuf([0_u32; INDEX_BLOCK_LEN]);
    let window = match slot_validity {
        SlotValidity::AllValid => {
            return decode_dense(rle, rle_data, dict_len, dst, emit, &mut index_buf.0);
        }
        SlotValidity::AllNull => return Ok(()),
        SlotValidity::Mixed(window) => window,
    };
    let w = emit.width();
    let row_count = dst.len() / w;
    let mut dense_scratch = emit.dense_scratch();
    for block_start in (0..row_count).step_by(INDEX_BLOCK_LEN) {
        let block_rows = (row_count - block_start).min(INDEX_BLOCK_LEN);
        let block_bit_offset = window.bit_offset + block_start;
        let block_valid = count_ones_bits(window.bytes, block_bit_offset, block_rows) as usize;
        let block_dst = &mut dst[block_start * w..(block_start + block_rows) * w];
        if block_valid == block_rows {
            decode_dense(rle, rle_data, dict_len, block_dst, emit, &mut index_buf.0)?;
        } else if block_valid > 0 {
            let indices = &mut index_buf.0[..block_valid];
            if let Some(repeated) = decode_indices_into(rle, rle_data, dict_len, indices)? {
                emit.emit_repeated(repeated, block_dst);
            } else {
                emit.spread_indices(
                    indices,
                    window.bytes,
                    block_bit_offset,
                    block_dst,
                    block_rows,
                    &mut dense_scratch,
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
) -> Result<DenseByteArrays, PageReadError> {
    let ByteArrayOutput {
        values: mut dst_values,
        offsets: mut dst_offsets,
        base_offset,
    } = output;
    // A step's rows fit a `u32`.
    let count = (dst_offsets.len() / 4) as u32;
    let dict_len = dictionary.entry_count;
    let mut index_buf = IndexBuf([0_u32; INDEX_BLOCK_LEN]);
    let mut done = 0_u32;
    let mut bytes_written = 0_u32;
    let mut cur_offset = base_offset;

    while done < count {
        let rle_before = *rle;
        let remaining = count - done;
        let gathered = match rle.decode_next_run(rle_data, &mut index_buf.0, remaining, dict_len)? {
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
                    &index_buf.0[..n],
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
        if gathered.next_value_size.is_some() {
            // The run was taken whole and only part of it fit: go back and pass over
            // that part alone.
            *rle = rle_before;
            rle.skip(rle_data, gathered.count)?;
            return Ok(DenseByteArrays {
                count: done,
                bytes_written,
                output_full_needed: gathered.next_value_size,
            });
        }
        dst_values = &mut dst_values[gathered.dst_written as usize..];
        dst_offsets = &mut dst_offsets[gathered.count as usize * 4..];
    }

    Ok(DenseByteArrays {
        count: done,
        bytes_written,
        output_full_needed: None,
    })
}

/// Gathers `indices.len()` fixed-width `W`-byte values from a power-of-two `dict` buffer
/// into `dst`.
///
/// Callers must have already validated every index `< dict_len <= dict.len() / W`.
///
/// # Panics
///
/// Panics if `dict` does not hold a power-of-two number of `W`-byte entries or if
/// `dst.len() != indices.len() * W`.
fn gather_fixed<const W: usize>(dict: &[u8], indices: &[u32], dst: &mut [u8]) {
    let (dict_vals, dict_rem) = dict.as_chunks::<W>();
    assert_eq!(dict_rem.len(), 0);
    assert!(dict_vals.len().is_power_of_two());
    assert_eq!(dst.len(), indices.len() * W);

    let mask = dict_vals.len() - 1;
    let (dst_vals, _) = dst.as_chunks_mut::<W>();
    let (idx_chunks, idx_tail) = indices.as_chunks::<8>();
    let (dst_chunks, dst_tail) = dst_vals.as_chunks_mut::<8>();

    for (idxs, out) in idx_chunks.iter().zip(dst_chunks.iter_mut()) {
        *out = std::array::from_fn(|lane| dict_vals[(idxs[lane] as usize) & mask]);
    }
    for (&idx, out) in idx_tail.iter().zip(dst_tail.iter_mut()) {
        *out = dict_vals[(idx as usize) & mask];
    }
}

/// Fills `dst` with copies of the single `W`-byte dictionary entry at `index`.
///
/// # Panics
///
/// Panics if `dict` does not hold a power-of-two number of `W`-byte entries or if
/// `dst.len()` is not a multiple of `W`.
fn fill_fixed<const W: usize>(dict: &[u8], index: u32, dst: &mut [u8]) {
    let (dict_vals, dict_rem) = dict.as_chunks::<W>();
    assert_eq!(dict_rem.len(), 0);
    assert!(dict_vals.len().is_power_of_two());
    let (dst_vals, dst_rem) = dst.as_chunks_mut::<W>();
    assert_eq!(dst_rem.len(), 0);

    let value = dict_vals[(index as usize) & (dict_vals.len() - 1)];
    dst_vals.fill(value);
}

/// The number of `width`-byte entries in `dict`, checked to be a power of two.
fn power_of_two_entry_count(dict: &[u8], width: usize) -> usize {
    assert_ne!(width, 0);
    assert!(dict.len().is_multiple_of(width));
    let entry_count = dict.len() / width;
    assert!(entry_count.is_power_of_two());
    entry_count
}

/// Copies the `width`-byte entries of `dict` at `indices`, masked by `mask`, into `dst`.
///
/// An entry of at most 32 bytes is copied as a fixed 32-byte block where both sides have
/// room, as short strings are: the bytes past the entry land on rows written next, and a
/// copy of a length known only at run time would otherwise be a `memcpy` call per row.
#[inline]
fn gather_entries(dict: &[u8], width: usize, mask: usize, indices: &[u32], dst: &mut [u8]) {
    debug_assert_eq!(dst.len(), indices.len() * width);
    for (row, &index) in indices.iter().enumerate() {
        let start = (index as usize & mask) * width;
        copy_bytes_slack(dict, start, dst, row * width, width);
    }
}

/// Gathers the `width`-byte entries of a power-of-two `dict` at validated `indices` into
/// `dst`: the counterpart of [`gather_fixed`] for a width known only at run time.
///
/// # Panics
///
/// Panics if `width` is `0`, if `dict` does not hold a power-of-two number of entries, or
/// if `dst.len() != indices.len() * width`.
fn gather_fixed_width(dict: &[u8], width: usize, indices: &[u32], dst: &mut [u8]) {
    let entry_count = power_of_two_entry_count(dict, width);
    assert_eq!(dst.len(), indices.len() * width);
    gather_entries(dict, width, entry_count - 1, indices, dst);
}

/// Fills `dst` with copies of the `width`-byte entry of a power-of-two `dict` at `index`:
/// the counterpart of [`fill_fixed`] for a width known only at run time.
///
/// The filled part is copied onto the rest, doubling each time, so a fill is a few large
/// copies however narrow the entry is.
///
/// # Panics
///
/// Panics if `width` is `0`, if `dict` does not hold a power-of-two number of entries, or
/// if `dst.len()` is not a multiple of `width`.
fn fill_fixed_width(dict: &[u8], width: usize, index: u32, dst: &mut [u8]) {
    let entry_count = power_of_two_entry_count(dict, width);
    assert!(dst.len().is_multiple_of(width));
    if dst.is_empty() {
        return;
    }
    let start = (index as usize & (entry_count - 1)) * width;
    dst[..width].copy_from_slice(&dict[start..start + width]);
    let mut filled = width;
    // Bounded: `filled` at least doubles every pass, up to `dst.len()`.
    while filled < dst.len() {
        let count = filled.min(dst.len() - filled);
        dst.copy_within(..count, filled);
        filled += count;
    }
}

/// Gathers the `width`-byte entries of a power-of-two `dict` at validated `indices` into
/// the rows of `dst` whose bit in `validity` (from `bit_offset`) is `1`, one gather per
/// run of valid rows. `dst` holds `dst.len() / width` rows, and `indices` one index per
/// valid row. Null rows' bytes are unspecified.
///
/// Unlike [`spread_values`] after [`gather_fixed`], this needs no staging buffer for the
/// dense values, whose size a run-time width does not bound.
///
/// # Panics
///
/// Panics if `width` is `0`, if `dict` does not hold a power-of-two number of entries, if
/// `dst` is not a whole number of rows, or if `validity` is shorter than the rows.
fn spread_gather_fixed_width(
    dict: &[u8],
    width: usize,
    indices: &[u32],
    validity: &[u8],
    bit_offset: usize,
    dst: &mut [u8],
) {
    let mask = power_of_two_entry_count(dict, width) - 1;
    assert!(dst.len().is_multiple_of(width));
    let row_count = dst.len() / width;
    assert!((bit_offset + row_count).div_ceil(8) <= validity.len());
    let valid_count = for_each_set_run(validity, bit_offset, row_count, |dense, row, count| {
        gather_entries(
            dict,
            width,
            mask,
            &indices[dense..dense + count],
            &mut dst[row * width..(row + count) * width],
        );
    });
    debug_assert_eq!(valid_count, indices.len());
}

/// The low `W` bytes (`1`, `2`, or `4`) of a validated dictionary index: its `W`-byte
/// little-endian unsigned code.
#[inline]
fn code_bytes<const W: usize>(index: u32) -> [u8; W] {
    const { assert!(W <= 4) };
    let bytes = index.to_le_bytes();
    std::array::from_fn(|lane| bytes[lane])
}

/// Writes validated `indices` (`< 256^W`) as `W`-byte little-endian unsigned codes into
/// `dst`.
///
/// # Panics
///
/// Panics if `dst.len() != indices.len() * W`.
fn write_codes<const W: usize>(indices: &[u32], dst: &mut [u8]) {
    assert_eq!(dst.len(), indices.len() * W);
    let (dst_chunks, _) = dst.as_chunks_mut::<W>();
    for (&index, out) in indices.iter().zip(dst_chunks.iter_mut()) {
        *out = code_bytes(index);
    }
}

/// Fused `W`-byte code write + spread into `row_count` rows of `dst` according to
/// `validity`.
///
/// # Panics
///
/// Panics if slice lengths do not match `row_count`, `indices.len()`, and `bit_offset`.
fn spread_codes<const W: usize>(
    indices: &[u32],
    validity: &[u8],
    bit_offset: usize,
    dst: &mut [u8],
    row_count: usize,
) {
    spread_mapped::<W, u32, _>(
        indices,
        validity,
        bit_offset,
        dst,
        row_count,
        code_bytes::<W>,
    );
}

/// Fills `dst` with `W`-byte little-endian unsigned codes equal to `value`.
///
/// # Panics
///
/// Panics if `dst.len()` is not a multiple of `W`.
fn fill_codes<const W: usize>(value: u32, dst: &mut [u8]) {
    let (dst_chunks, rem) = dst.as_chunks_mut::<W>();
    assert_eq!(rem.len(), 0);
    dst_chunks.fill(code_bytes(value));
}

/// Outcome of gathering `BYTE_ARRAY` values from a dictionary into a [`ByteArrayOutput`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ByteArrayGatherResult {
    /// Number of values successfully written into `output.values` and `output.offsets`.
    count: u32,
    /// Number of value bytes written into `output.values`.
    dst_written: u32,
    /// If `output.values` lacked room for the next string, its byte length; otherwise `None`.
    next_value_size: Option<u32>,
}

/// Gathers `BYTE_ARRAY` strings for validated `indices` from a power-of-two `dict_entries`
/// table (`[start, len]` pairs) and 32-byte-padded `dict_values` into `output`.
///
/// Stops before the first value whose bytes do not fit in `output.values`, reporting its
/// length in [`ByteArrayGatherResult::next_value_size`].
///
/// # Panics
///
/// Panics if `dict_entries.len()` is not a power of two, if `output` fails
/// `byte_array_output_value_count` invariants (including `base_offset + values.len() <= i32::MAX`),
/// or if `output.offsets.len() != indices.len() * 4`.
#[must_use]
#[inline(never)]
fn gather_byte_arrays(
    dict_values: &[u8],
    dict_entries: &[[u32; 2]],
    indices: &[u32],
    output: ByteArrayOutput<'_>,
) -> ByteArrayGatherResult {
    assert!(dict_entries.len().is_power_of_two());
    let row_count = byte_array_output_value_count(&output);
    assert_eq!(row_count, indices.len());

    let ByteArrayOutput {
        values: dst_values,
        offsets: dst_offsets,
        base_offset,
    } = output;
    let mask = dict_entries.len() - 1;
    let (offset_chunks, _) = dst_offsets.as_chunks_mut::<4>();
    let mut dst_pos = 0_usize;
    let mut cur_offset = base_offset;

    for (i, (&idx, off_slot)) in indices.iter().zip(offset_chunks.iter_mut()).enumerate() {
        let [start_u32, len_u32] = dict_entries[(idx as usize) & mask];
        let len = len_u32 as usize;
        if len > dst_values.len() - dst_pos {
            return ByteArrayGatherResult {
                count: i as u32,
                dst_written: dst_pos as u32,
                next_value_size: Some(len_u32),
            };
        }
        copy_bytes_slack(dict_values, start_u32 as usize, dst_values, dst_pos, len);
        dst_pos += len;
        cur_offset += len_u32;
        *off_slot = cur_offset.to_le_bytes();
    }

    ByteArrayGatherResult {
        count: row_count as u32,
        dst_written: dst_pos as u32,
        next_value_size: None,
    }
}

/// Repeats the single `BYTE_ARRAY` dictionary entry at `index` once per offset slot in
/// `output`, stopping cleanly if `output.values` fills up.
///
/// # Panics
///
/// Panics if `dict_entries.len()` is not a power of two or if `output` fails
/// `byte_array_output_value_count` invariants (including `base_offset + values.len() <= i32::MAX`).
#[must_use]
#[inline(never)]
fn gather_byte_arrays_repeated(
    dict_values: &[u8],
    dict_entries: &[[u32; 2]],
    index: u32,
    output: ByteArrayOutput<'_>,
) -> ByteArrayGatherResult {
    assert!(dict_entries.len().is_power_of_two());
    let count = byte_array_output_value_count(&output);

    let ByteArrayOutput {
        values: dst_values,
        offsets: dst_offsets,
        base_offset,
    } = output;
    let [start_u32, len_u32] = dict_entries[(index as usize) & (dict_entries.len() - 1)];
    let (offset_chunks, _) = dst_offsets.as_chunks_mut::<4>();
    if len_u32 == 0 {
        offset_chunks.fill(base_offset.to_le_bytes());
        return ByteArrayGatherResult {
            count: count as u32,
            dst_written: 0,
            next_value_size: None,
        };
    }

    let start = start_u32 as usize;
    let len = len_u32 as usize;
    let fit = (dst_values.len() / len).min(count);
    let mut dst_pos = 0_usize;
    let mut cur_offset = base_offset;

    for off_slot in &mut offset_chunks[..fit] {
        copy_bytes_slack(dict_values, start, dst_values, dst_pos, len);
        dst_pos += len;
        cur_offset += len_u32;
        *off_slot = cur_offset.to_le_bytes();
    }

    ByteArrayGatherResult {
        count: fit as u32,
        dst_written: dst_pos as u32,
        next_value_size: (fit < count).then_some(len_u32),
    }
}

/// Gathers `BYTE_ARRAY` strings for validated `indices` from power-of-two fixed 32-byte
/// slots (`short_slots`) and lengths (`short_lens`, each `<= 32`) into `output`,
/// eliminating the `[start, len]` indirection and per-entry length branch of
/// [`gather_byte_arrays`].
///
/// # Panics
///
/// Panics if `short_slots.len()` is not a power of two, `short_slots.len() != short_lens.len()`,
/// `output` fails `byte_array_output_value_count` invariants (including
/// `base_offset + values.len() <= i32::MAX`), or `output.offsets.len() != indices.len() * 4`.
#[must_use]
#[inline(never)]
fn gather_byte_arrays_short_slots(
    short_slots: &[[u8; SHORT_DICT_SLOT_SIZE]],
    short_lens: &[u8],
    indices: &[u32],
    output: ByteArrayOutput<'_>,
) -> ByteArrayGatherResult {
    assert!(short_slots.len().is_power_of_two());
    assert_eq!(short_slots.len(), short_lens.len());
    let row_count = byte_array_output_value_count(&output);
    assert_eq!(row_count, indices.len());

    let ByteArrayOutput {
        values: dst_values,
        offsets: dst_offsets,
        base_offset,
    } = output;
    let mask = short_slots.len() - 1;
    let (offset_chunks, _) = dst_offsets.as_chunks_mut::<4>();
    let mut dst_pos = 0_usize;
    let mut cur_offset = base_offset;

    for (i, (&idx, off_slot)) in indices.iter().zip(offset_chunks.iter_mut()).enumerate() {
        let slot_idx = (idx as usize) & mask;
        let len_u8 = short_lens[slot_idx];
        let len = usize::from(len_u8);
        if let Some(dst_slot) = dst_values.get_mut(dst_pos..dst_pos + SHORT_DICT_SLOT_SIZE) {
            dst_slot.copy_from_slice(&short_slots[slot_idx]);
        } else {
            if len > dst_values.len() - dst_pos {
                return ByteArrayGatherResult {
                    count: i as u32,
                    dst_written: dst_pos as u32,
                    next_value_size: Some(u32::from(len_u8)),
                };
            }
            dst_values[dst_pos..dst_pos + len].copy_from_slice(&short_slots[slot_idx][..len]);
        }
        dst_pos += len;
        cur_offset += u32::from(len_u8);
        *off_slot = cur_offset.to_le_bytes();
    }

    ByteArrayGatherResult {
        count: row_count as u32,
        dst_written: dst_pos as u32,
        next_value_size: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A power-of-two dictionary of `entry_count` distinct `width`-byte entries.
    fn dictionary(entry_count: usize, width: usize) -> Vec<u8> {
        (0..entry_count * width)
            .map(|i| u8::try_from(i.wrapping_mul(13).wrapping_add(i / width) & 0xFF).unwrap())
            .collect()
    }

    fn entry(dict: &[u8], width: usize, index: u32) -> &[u8] {
        &dict[index as usize * width..(index as usize + 1) * width]
    }

    fn verify_fixed_width_kernels(
        width: usize,
        indices: &[u32],
        validity: &[u8],
        bit_offset: usize,
    ) {
        let dict = dictionary(8, width);
        let gathered_expected: Vec<u8> = indices
            .iter()
            .flat_map(|&index| entry(&dict, width, index).to_vec())
            .collect();
        let mut gathered = vec![0_u8; indices.len() * width];
        gather_fixed_width(&dict, width, indices, &mut gathered);
        assert_eq!(gathered, gathered_expected, "gather, width {width}");

        for rows in [0, 1, 2, 3, 9, 100] {
            let mut filled = vec![0_u8; rows * width];
            fill_fixed_width(&dict, width, 5, &mut filled);
            assert_eq!(
                filled,
                entry(&dict, width, 5).repeat(rows),
                "fill, width {width}"
            );
        }

        let row_count = validity.len() * 8 - bit_offset;
        let valid_count = count_ones_bits(validity, bit_offset, row_count) as usize;
        let valid_indices: Vec<u32> = indices.iter().copied().cycle().take(valid_count).collect();
        let mut expected = vec![0xEE_u8; row_count * width];
        let mut dense = valid_indices.iter();
        for (row, out) in expected.chunks_exact_mut(width).enumerate() {
            let bit = bit_offset + row;
            if (validity[bit >> 3] >> (bit & 7)) & 1 != 0 {
                out.copy_from_slice(entry(&dict, width, *dense.next().unwrap()));
            }
        }
        let mut spread = vec![0xEE_u8; row_count * width];
        spread_gather_fixed_width(
            &dict,
            width,
            &valid_indices,
            validity,
            bit_offset,
            &mut spread,
        );
        // Null rows' bytes are unspecified, so only valid rows are compared.
        for (row, (got, want)) in spread
            .chunks_exact(width)
            .zip(expected.chunks_exact(width))
            .enumerate()
        {
            let bit = bit_offset + row;
            if (validity[bit >> 3] >> (bit & 7)) & 1 != 0 {
                assert_eq!(got, want, "spread gather, width {width}, row {row}");
            }
        }
    }

    #[test]
    fn fixed_width_kernels_match_a_gather_one_entry_at_a_time() {
        let indices = [0_u32, 7, 3, 3, 1, 6, 2, 5, 4, 0, 7];
        let all_masks: Vec<u8> = (0_u8..=255).collect();
        for width in [1, 2, 3, 12, 16, 20, 33] {
            for bit_offset in [0, 3, 7] {
                verify_fixed_width_kernels(width, &indices, &all_masks, bit_offset);
                verify_fixed_width_kernels(width, &indices, &[0xFF; 9], bit_offset);
                verify_fixed_width_kernels(width, &indices, &[0; 9], bit_offset);
            }
        }
    }

    proptest::proptest! {
        #[test]
        fn fixed_width_kernels_match_on_random_input(
            indices in proptest::collection::vec(0_u32..8, 1..100),
            validity in proptest::collection::vec(proptest::prelude::any::<u8>(), 1..40),
            width in 1_usize..40,
            bit_offset in 0_usize..8,
        ) {
            verify_fixed_width_kernels(width, &indices, &validity, bit_offset);
        }
    }

    #[test]
    fn write_and_fill_narrow_codes() {
        let indices = [0_u32, 1, 255, 42];
        let mut u8_out = [0_u8; 4];
        write_codes::<1>(&indices, &mut u8_out);
        assert_eq!(u8_out, [0, 1, 255, 42]);
        fill_codes::<1>(200, &mut u8_out);
        assert_eq!(u8_out, [200; 4]);

        let indices16 = [0_u32, 300, 65535];
        let mut u16_out = [0_u8; 6];
        write_codes::<2>(&indices16, &mut u16_out);
        assert_eq!(u16_out, [0, 0, 0x2C, 0x01, 0xFF, 0xFF]);
        fill_codes::<2>(300, &mut u16_out);
        assert_eq!(u16_out, [0x2C, 0x01, 0x2C, 0x01, 0x2C, 0x01]);

        // Two codes spread over rows 1 and 3 of four.
        let mut spread_out = [0xAA_u8; 8];
        spread_codes::<2>(&[300, 7], &[0b1010], 0, &mut spread_out, 4);
        assert_eq!(spread_out[2..4], [0x2C, 0x01]);
        assert_eq!(spread_out[6..8], [7, 0]);

        let mut u32_out = [0_u8; 8];
        write_codes::<4>(&[100_000, 7], &mut u32_out);
        assert_eq!(
            u32::from_le_bytes(u32_out[0..4].try_into().unwrap()),
            100_000
        );
        assert_eq!(u32::from_le_bytes(u32_out[4..8].try_into().unwrap()), 7);
    }

    #[test]
    fn byte_array_dict_gather_and_output_full() {
        let mut values = Vec::new();
        let mut entries = Vec::new();
        for s in ["", "alpha", "hello world!", "café"] {
            let start = u32::try_from(values.len()).unwrap();
            entries.push([start, u32::try_from(s.len()).unwrap()]);
            values.extend_from_slice(s.as_bytes());
        }
        values.resize(values.len() + DICT_VALUE_PAD, 0);

        let indices = [1_u32, 0, 3, 2];
        let mut dst_values = vec![0_u8; 64];
        let mut dst_offsets = vec![0_u8; indices.len() * 4];
        let res = gather_byte_arrays(
            &values,
            &entries,
            &indices,
            ByteArrayOutput {
                values: &mut dst_values,
                offsets: &mut dst_offsets,
                base_offset: 0,
            },
        );
        assert_eq!(res.next_value_size, None);
        assert_eq!(res.count, 4);
        assert_eq!(
            &dst_values[..res.dst_written as usize],
            "alphacaféhello world!".as_bytes()
        );

        // OutputFull midway through gather.
        let mut small_values = vec![0_u8; 10];
        let mut small_offsets = vec![0_u8; indices.len() * 4];
        let partial = gather_byte_arrays(
            &values,
            &entries,
            &indices,
            ByteArrayOutput {
                values: &mut small_values,
                offsets: &mut small_offsets,
                base_offset: 0,
            },
        );
        // "alpha" (5) + "" (0) + "café" (5) = 10 bytes fit; "hello world!" (12) overflows.
        assert_eq!(partial.count, 3);
        assert_eq!(partial.dst_written, 10);
        assert_eq!(partial.next_value_size, Some(12));

        // Repeated gather hitting OutputFull.
        let mut rep_values = vec![0_u8; 12];
        let mut rep_offsets = vec![0_u8; 4 * 4];
        let rep = gather_byte_arrays_repeated(
            &values,
            &entries,
            1,
            ByteArrayOutput {
                values: &mut rep_values,
                offsets: &mut rep_offsets,
                base_offset: 0,
            },
        );
        assert_eq!(rep.count, 2);
        assert_eq!(rep.dst_written, 10);
        assert_eq!(rep.next_value_size, Some(5));
        assert_eq!(&rep_values[..10], b"alphaalpha");
    }

    #[test]
    fn short_slot_gather_matches_general_including_output_full() {
        let mut slots = vec![[0_u8; SHORT_DICT_SLOT_SIZE]; 4];
        let mut lens = vec![0_u8; 4];
        for (i, s) in ["", "alpha", "hello world!", "café"].iter().enumerate() {
            let bytes = s.as_bytes();
            slots[i][..bytes.len()].copy_from_slice(bytes);
            lens[i] = u8::try_from(bytes.len()).unwrap();
        }
        let indices = [1_u32, 0, 3, 2];
        let mut dst_values = vec![0_u8; 64];
        let mut dst_offsets = vec![0_u8; indices.len() * 4];
        let res = gather_byte_arrays_short_slots(
            &slots,
            &lens,
            &indices,
            ByteArrayOutput {
                values: &mut dst_values,
                offsets: &mut dst_offsets,
                base_offset: 0,
            },
        );
        assert_eq!(res.next_value_size, None);
        assert_eq!(res.count, 4);
        assert_eq!(
            &dst_values[..res.dst_written as usize],
            "alphacaféhello world!".as_bytes()
        );

        let mut small_values = vec![0_u8; 10];
        let mut small_offsets = vec![0_u8; indices.len() * 4];
        let partial = gather_byte_arrays_short_slots(
            &slots,
            &lens,
            &indices,
            ByteArrayOutput {
                values: &mut small_values,
                offsets: &mut small_offsets,
                base_offset: 0,
            },
        );
        assert_eq!(partial.count, 3);
        assert_eq!(partial.dst_written, 10);
        assert_eq!(partial.next_value_size, Some(12));
    }
}
