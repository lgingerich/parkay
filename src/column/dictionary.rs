//! Reader-owned dictionary storage, lazy dictionary loading, and dictionary data-page
//! decoding for fixed-width values, `BYTE_ARRAY` strings, and narrow dictionary codes.

use super::chunk::{CodeWidth, ValueWidth, ValuesLayout};
use super::errors::{PageDecodeError, ReadError};
use super::output::{ChunkBytes, Stopped};
use super::page::{
    ActivePage, CodesDecode, Decode, DenseByteArrays, RowValidity, Step, Target, ValuesDecode,
    decode_byte_array_rows,
};
use super::prepare::PrepareContext;
use crate::kernel::{
    ByteArrayGatherResult, DICT_VALUE_PAD, INDEX_BLOCK_LEN, PageLevels, RleChunk, RleDecoder,
    SHORT_DICT_MAX_ENTRIES, SHORT_DICT_SLOT_SIZE, ValidityWindow, count_ones_bits, fill_codes,
    fill_fixed, fill_fixed_width, gather_byte_arrays, gather_byte_arrays_repeated,
    gather_byte_arrays_short_slots, gather_fixed, gather_fixed_width, spread_codes,
    spread_gather_fixed_width, spread_values, write_codes,
};
use crate::page::PageError;

/// Reusable reader-owned storage for the current chunk's decoded dictionary entries,
/// for materialized reads.
///
/// Both fixed-width values and `BYTE_ARRAY` entry tables are padded up to a power-of-two
/// entry count so gather kernels index via `index & (capacity - 1)` without per-element
/// bounds checks after block-level validation.
#[derive(Debug, Default)]
pub(super) struct DictionaryBuffer {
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
    /// Reads the dictionary page `page` into this storage, as the required PLAIN page it
    /// is, through the same [`ActivePage::read`] as a data page.
    ///
    /// Returns `Ok(Some(stop))` if `bytes` does not hold the page's body. The storage
    /// holds every entry, so the read never stops for room. A compressed page decompresses
    /// through `context.scratch`, which no page is using: a page is prepared only by a
    /// read, and a read loads the dictionary first.
    pub(super) fn load(
        &mut self,
        mut page: ActivePage,
        bytes: ChunkBytes<'_>,
        values_decode: ValuesDecode,
        context: &mut PrepareContext<'_>,
    ) -> Result<Option<Stopped>, ReadError> {
        // The entries are the chunk's values, whatever a read of its rows writes.
        let decode = Decode {
            values: values_decode,
            codes: None,
        };
        let entry_count = page.value_count();
        // The entry count comes from the header, so the header alone must not size an
        // allocation larger than the page it describes.
        if entry_count > 0 {
            let stop = match decode.values {
                // A converted entry can be 32 times as wide as its stored bytes (a decimal
                // stored in 1 byte), and a compressed page's stored bytes say nothing of
                // how many entries it holds. The page is prepared first, so the entries
                // are allocated only for bytes that were really decompressed.
                ValuesDecode::Converted(_) => page.prepare(bytes, context)?,
                // Entries as wide as they are stored take no more than the page's
                // decompressed size, which the scratch is sized by too.
                ValuesDecode::Fixed(_) | ValuesDecode::Bits | ValuesDecode::ByteArray { .. } => {
                    match page.pending().body.fetch(bytes) {
                        Some(_) => None,
                        None => Some(page.pending().body.missing_bytes()),
                    }
                }
            };
            if let Some(stop) = stop {
                return Ok(Some(stop));
            }
        }
        let capacity = (entry_count as usize).max(1).next_power_of_two();
        self.entry_count = 0;
        self.short_slots.clear();
        self.short_lens.clear();
        self.values.clear();
        self.offsets.clear();
        let values_layout = decode.values_layout();
        let values_size = match values_layout {
            ValuesLayout::Fixed {
                value_size: row_size,
            } => {
                // Fixed-width entries are padded with zeros to the power-of-two capacity.
                // A dictionary of no entries holds nothing, and no index can be looked up
                // in it: padding it to one entry would allocate a whole value, which for a
                // `FIXED_LEN_BYTE_ARRAY` the schema alone may make gigabytes wide.
                let entry_capacity = if entry_count == 0 { 0 } else { capacity };
                self.values.resize(entry_capacity * row_size as usize, 0);
                entry_count as usize * row_size as usize
            }
            ValuesLayout::Variable => {
                // A dictionary's strings take no more than the page's decompressed bytes.
                self.values
                    .resize(page.pending().uncompressed_size as usize, 0);
                self.offsets.resize(entry_count as usize * 4, 0);
                self.values.len()
            }
            // `parse_page_header` turns away a dictionary page in a chunk of bits, so this
            // is not reached; it is the same error, not a panic.
            ValuesLayout::Bitmap => {
                return Err(ReadError::Page {
                    offset: page.pending().body.page_offset,
                    source: PageError::UnexpectedDictionary,
                });
            }
        };
        let bytes_written = if entry_count > 0 {
            let target = Target {
                values: &mut self.values[..values_size],
                offsets: &mut self.offsets,
                validity: None,
                bit_offset: 0,
                base_offset: 0,
                row_count: entry_count,
            };
            // A PLAIN page looks nothing up, so it is handed an empty dictionary.
            let step = match page.read(bytes, context, decode, target, &Self::default())? {
                Ok(step) => step,
                Err(stop) => return Ok(Some(stop)),
            };
            debug_assert_eq!(step.rows, entry_count);
            debug_assert!(step.output_full_needed.is_none());
            step.bytes_written
        } else {
            0
        };
        if values_layout == ValuesLayout::Variable {
            self.byte_array_entries_build(bytes_written, capacity);
        }
        self.entry_count = entry_count;
        Ok(None)
    }

    /// Bytes allocated for the entries' values.
    #[cfg(test)]
    pub(super) fn values_capacity(&self) -> usize {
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

    /// Gathers the strings at validated `indices` into `dst_values` and `dst_offsets`,
    /// from the short slots when the dictionary has them.
    fn gather_byte_arrays(
        &self,
        indices: &[u32],
        dst_values: &mut [u8],
        dst_offsets: &mut [u8],
        base_offset: u32,
    ) -> ByteArrayGatherResult {
        if self.short_slots.is_empty() {
            gather_byte_arrays(
                &self.values,
                &self.entries,
                indices,
                dst_values,
                dst_offsets,
                base_offset,
            )
        } else {
            gather_byte_arrays_short_slots(
                &self.short_slots,
                &self.short_lens,
                indices,
                dst_values,
                dst_offsets,
                base_offset,
            )
        }
    }

    /// Repeats the string at validated `index` once per entry of `dst_offsets`.
    fn gather_byte_arrays_repeated(
        &self,
        index: u32,
        dst_values: &mut [u8],
        dst_offsets: &mut [u8],
        base_offset: u32,
    ) -> ByteArrayGatherResult {
        gather_byte_arrays_repeated(
            &self.values,
            &self.entries,
            index,
            dst_offsets.len() / 4,
            dst_values,
            dst_offsets,
            base_offset,
        )
    }
}

/// Lifecycle state of the chunk's dictionary page on [`ColumnReader`](super::ColumnReader).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum DictionaryState {
    /// No dictionary page has been seen in this chunk yet.
    #[default]
    None,
    /// The dictionary page's header was read: a read loads the page before it prepares a
    /// data page, and `read_dictionary` reads its entries out, as a required PLAIN page,
    /// across calls.
    Pending(ActivePage),
    /// The dictionary is loaded into `ColumnReader::dictionary`, or in dictionary-codes
    /// mode was read out by `read_dictionary`.
    Ready { entry_count: u32 },
}

impl DictionaryState {
    /// Number of entries in the chunk's dictionary once its header has been read.
    pub(super) const fn entry_count(self) -> Option<u32> {
        match self {
            Self::None => None,
            Self::Pending(page) => Some(page.value_count()),
            Self::Ready { entry_count } => Some(entry_count),
        }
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
        let window = ValidityWindow {
            bytes: validity,
            bit_offset,
            // A step's rows are a `u32`, and its indices no more.
            valid_count: u32::try_from(indices.len()).unwrap_or(u32::MAX),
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
    rle: &mut RleDecoder,
    rle_data: &[u8],
    dict_len: u32,
    dst: &mut [u8],
    emit: &E,
    index_buf: &mut [u32; INDEX_BLOCK_LEN],
) -> Result<(), PageDecodeError> {
    let w = emit.width();
    let count = dst.len() / w;
    let mut done = 0_usize;
    while done < count {
        let remaining = count - done;
        match rle.decode_next_run(rle_data, index_buf, remaining, dict_len)? {
            RleChunk::Repeated { value, count: n } => {
                emit.emit_repeated(value, &mut dst[done * w..(done + n) * w]);
                done += n;
            }
            RleChunk::Values { count: n } => {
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
    rle: &mut RleDecoder,
    rle_data: &[u8],
    dict_len: u32,
    dst: &mut [u32],
) -> Result<Option<u32>, PageDecodeError> {
    let count = dst.len();
    let mut done = 0_usize;
    while done < count {
        let remaining = count - done;
        match rle.decode_next_run(rle_data, &mut dst[done..], remaining, dict_len)? {
            RleChunk::Repeated { value, count: n } => {
                if done == 0 && n == count {
                    return Ok(Some(value));
                }
                dst[done..done + n].fill(value);
                done += n;
            }
            RleChunk::Values { count: n } => {
                done += n;
            }
        }
    }
    Ok(None)
}

/// What a materialized read looks up for a dictionary-encoded page's indices, settled
/// from the chunk's values when the page's header is parsed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DictionaryValues {
    /// Entries of this width, as the dictionary holds them: stored values as they are,
    /// or converted ones at the width the conversion made them.
    Fixed(ValueWidth),
    /// Byte arrays, as Arrow offsets and bytes.
    ByteArray,
}

/// What one step writes for a dictionary-encoded page's indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DictionaryOutput {
    /// The entries the indices name.
    Values(DictionaryValues),
    /// The indices themselves, as narrow unsigned codes.
    Codes(CodesDecode),
}

impl DictionaryOutput {
    /// The codes a read asked for, or else the page's values.
    pub(super) const fn new(values: DictionaryValues, codes: Option<CodesDecode>) -> Self {
        match codes {
            Some(codes) => Self::Codes(codes),
            None => Self::Values(values),
        }
    }
}

/// The decoder at the first index of `values`, the values section of a dictionary-encoded
/// page with `levels`, and the size of the bit width ahead of the indices: one byte, or
/// none when the page stores none.
pub(super) fn begin_dictionary_indices(
    values: &[u8],
    levels: &PageLevels,
) -> Result<(RleDecoder, u32), PageDecodeError> {
    let (bit_width, prefix_size) = match (levels, values.first()) {
        // A page of nothing but nulls reads no index, and may or may not store a bit
        // width. A page with no values section has no index to read either, which its
        // levels may yet contradict: this decoder then reports the end of its input at
        // the first index asked for.
        (PageLevels::AllNull, _) | (_, None) => (1, 0),
        (PageLevels::AllValid | PageLevels::Mixed(_), Some(&bit_width)) => (bit_width, 1),
    };
    Ok((RleDecoder::new(bit_width)?, prefix_size))
}

/// Decodes one step's rows from `indices`, a dictionary-encoded page's indices, into
/// `target`: the one `match` a dictionary step on what it writes.
pub(super) fn decode_dictionary_step(
    rle: &mut RleDecoder,
    indices: &[u8],
    dictionary: &DictionaryBuffer,
    output: DictionaryOutput,
    row_validity: RowValidity<'_>,
    target: Target<'_>,
) -> Result<Step, PageDecodeError> {
    let row_count = target.row_count;
    let valid_count = row_validity.valid_count(row_count);
    match output {
        DictionaryOutput::Values(DictionaryValues::Fixed(value_width)) => {
            let dst = target.values;
            decode_dict_fixed_rows(rle, indices, dictionary, value_width, row_validity, dst)?;
            Ok(Step::whole(row_count, valid_count, dst.len()))
        }
        DictionaryOutput::Values(DictionaryValues::ByteArray) => {
            let base_offset = target.base_offset;
            decode_byte_array_rows(
                row_validity,
                target,
                |dst_values, dense_offsets, dense_count| {
                    decode_dict_byte_arrays(
                        rle,
                        indices,
                        dictionary,
                        dst_values,
                        dense_offsets,
                        base_offset,
                        dense_count,
                    )
                },
            )
        }
        DictionaryOutput::Codes(codes) => {
            let dst = target.values;
            decode_dict_code_rows(
                rle,
                indices,
                codes.dictionary_value_count,
                codes.code_width,
                row_validity,
                dst,
            )?;
            Ok(Step::whole(row_count, valid_count, dst.len()))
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
fn decode_dict_fixed_rows(
    rle: &mut RleDecoder,
    rle_data: &[u8],
    dictionary: &DictionaryBuffer,
    value_width: ValueWidth,
    row_validity: RowValidity<'_>,
    dst: &mut [u8],
) -> Result<(), PageDecodeError> {
    let dict_len = dictionary.entry_count;
    let values = dictionary.values.as_slice();
    match value_width.bytes() {
        4 => {
            let emit = FixedGather::<4>(values);
            decode_dict_emit(rle, rle_data, dict_len, row_validity, dst, &emit)
        }
        8 => {
            let emit = FixedGather::<8>(values);
            decode_dict_emit(rle, rle_data, dict_len, row_validity, dst, &emit)
        }
        // UUIDs, and decimals of up to 38 digits once converted: a constant width makes
        // each row two 8-byte moves instead of a copy of a run-time length.
        // Note: 32-byte decimals (39 to 76 digits) take the run-time width, whose 32-byte
        // block copy needs no call; a constant 32 is added if a benchmark shows it pays.
        16 => {
            let emit = FixedGather::<16>(values);
            decode_dict_emit(rle, rle_data, dict_len, row_validity, dst, &emit)
        }
        _ => {
            let emit = FixedGatherWidth {
                dictionary: values,
                width: value_width.bytes_usize(),
            };
            decode_dict_emit(rle, rle_data, dict_len, row_validity, dst, &emit)
        }
    }
}

/// Decodes one step's dictionary indices as narrow codes (`u8`/`u16`/`u32`) into `dst`,
/// which holds exactly those rows.
fn decode_dict_code_rows(
    rle: &mut RleDecoder,
    rle_data: &[u8],
    dict_len: u32,
    code_width: CodeWidth,
    row_validity: RowValidity<'_>,
    dst: &mut [u8],
) -> Result<(), PageDecodeError> {
    match code_width {
        CodeWidth::One => decode_dict_emit(rle, rle_data, dict_len, row_validity, dst, &Codes::<1>),
        CodeWidth::Two => decode_dict_emit(rle, rle_data, dict_len, row_validity, dst, &Codes::<2>),
        CodeWidth::Four => {
            decode_dict_emit(rle, rle_data, dict_len, row_validity, dst, &Codes::<4>)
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
    rle: &mut RleDecoder,
    rle_data: &[u8],
    dict_len: u32,
    row_validity: RowValidity<'_>,
    dst: &mut [u8],
    emit: &E,
) -> Result<(), PageDecodeError> {
    let mut index_buf = [0_u32; INDEX_BLOCK_LEN];
    let window = match row_validity {
        RowValidity::AllValid => {
            return decode_dense(rle, rle_data, dict_len, dst, emit, &mut index_buf);
        }
        RowValidity::AllNull => return Ok(()),
        RowValidity::Mixed(window) => window,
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
            decode_dense(rle, rle_data, dict_len, block_dst, emit, &mut index_buf)?;
        } else if block_valid > 0 {
            let indices = &mut index_buf[..block_valid];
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

/// Gathers up to `count` dense `BYTE_ARRAY` dictionary entries into `dst_values`, with
/// their ending offsets in `dst_offsets` (`count * 4` bytes), leaving `rle` at the first
/// value that did not fit if `dst_values` runs out of room.
///
/// UTF-8 was validated once when the dictionary page was loaded, so none is checked here.
fn decode_dict_byte_arrays(
    rle: &mut RleDecoder,
    rle_data: &[u8],
    dictionary: &DictionaryBuffer,
    mut dst_values: &mut [u8],
    mut dst_offsets: &mut [u8],
    base_offset: u32,
    count: u32,
) -> Result<DenseByteArrays, PageDecodeError> {
    let dict_len = dictionary.entry_count;
    let mut index_buf = [0_u32; INDEX_BLOCK_LEN];
    let mut done = 0_u32;
    let mut bytes_written = 0_usize;
    let mut cur_offset = base_offset;

    while done < count {
        let rle_before = *rle;
        let remaining = (count - done) as usize;
        let gathered = match rle.decode_next_run(rle_data, &mut index_buf, remaining, dict_len)? {
            RleChunk::Repeated { value, count: n } => dictionary.gather_byte_arrays_repeated(
                value,
                dst_values,
                &mut dst_offsets[..n * 4],
                cur_offset,
            ),
            RleChunk::Values { count: n } => dictionary.gather_byte_arrays(
                &index_buf[..n],
                dst_values,
                &mut dst_offsets[..n * 4],
                cur_offset,
            ),
        };
        let gathered_count = u32::try_from(gathered.count).unwrap_or(count - done);
        done += gathered_count;
        bytes_written += gathered.dst_written;
        cur_offset += u32::try_from(gathered.dst_written).unwrap_or(0);
        if gathered.next_value_size.is_some() {
            // The run was taken whole and only part of it fit: go back and pass over
            // that part alone.
            *rle = rle_before;
            rle.skip(rle_data, gathered_count)?;
            return Ok(DenseByteArrays {
                count: done,
                bytes_written,
                output_full_needed: gathered.next_value_size,
            });
        }
        dst_values = &mut dst_values[gathered.dst_written..];
        dst_offsets = &mut dst_offsets[gathered.count * 4..];
    }

    Ok(DenseByteArrays {
        count: done,
        bytes_written,
        output_full_needed: None,
    })
}
