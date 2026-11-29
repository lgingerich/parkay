//! Reader-owned dictionary storage, lazy dictionary loading, and dictionary data-page
//! decoding for fixed-width values, `BYTE_ARRAY` strings, and narrow dictionary codes.

use super::chunk::{CodeWidth, ValueKind, ValueWidth};
use super::errors::{PageDecodeError, ReadError};
use super::output::{ChunkBytes, Stopped};
use super::page::{
    ActivePage, DenseByteArrays, PendingPage, PrepareContext, RowValidity, decompress_section,
    ensure_scratch,
};
use crate::kernel::{
    ByteArrayDictError, ByteArrayGatherResult, INDEX_BLOCK_LEN, RleChunk, RleDecoder,
    SHORT_DICT_MAX_ENTRIES, SHORT_DICT_SLOT_SIZE, count_ones_bits, decode_byte_array_dict,
    fill_codes, fill_fixed, gather_byte_arrays, gather_byte_arrays_repeated,
    gather_byte_arrays_short_slots, gather_fixed, spread_codes, spread_values, write_codes,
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
}

impl DictionaryBuffer {
    /// Decodes the dictionary page `page` into this storage.
    ///
    /// Returns `Ok(Some(stop))` if `bytes` does not hold the page's body. Fixed-width
    /// compressed dictionaries decompress straight into the storage; compressed
    /// `BYTE_ARRAY` dictionaries pass through `context.scratch`, which no page is using:
    /// a page is prepared only by a read, and a read loads the dictionary first.
    pub(super) fn load(
        &mut self,
        page: &ActivePage,
        bytes: ChunkBytes<'_>,
        validate_utf8: bool,
        context: &mut PrepareContext<'_>,
    ) -> Result<Option<Stopped>, ReadError> {
        let pending = page.pending();
        let Some(body) = pending.body.fetch_and_verify(bytes)? else {
            return Ok(Some(pending.body.missing_bytes()));
        };
        self.load_body(pending, body, page.value_count(), validate_utf8, context)
            .map_err(|err| err.into_read_error(pending.body.page_offset))?;
        Ok(None)
    }

    /// [`Self::load`] after the body is fetched and verified.
    fn load_body(
        &mut self,
        pending: PendingPage,
        body: &[u8],
        entry_count: u32,
        validate_utf8: bool,
        context: &mut PrepareContext<'_>,
    ) -> Result<(), PageDecodeError> {
        match context.value_kind {
            ValueKind::Fixed(width) => {
                self.load_fixed(pending, body, entry_count, width, context)?;
                Ok(())
            }
            ValueKind::ByteArray => {
                let src: &[u8] = if let Some(codec) = pending.codec {
                    let scratch =
                        ensure_scratch(context.scratch, pending.uncompressed_size as usize);
                    decompress_section(context.codecs, codec, body, scratch)?;
                    scratch
                } else {
                    body
                };
                self.load_byte_array(src, entry_count, validate_utf8)
            }
        }
    }

    /// Loads `entry_count` fixed-width values of `width` bytes from a dictionary page's
    /// stored `body`, decompressing straight into the dictionary when it is compressed,
    /// and padding with zeros up to a power-of-two entry count.
    fn load_fixed(
        &mut self,
        pending: PendingPage,
        body: &[u8],
        entry_count: u32,
        width: ValueWidth,
        context: &mut PrepareContext<'_>,
    ) -> Result<(), PageError> {
        let used_size = entry_count as usize * width.bytes_usize();
        let padded_size = (entry_count as usize).max(1).next_power_of_two() * width.bytes_usize();
        self.values.clear();
        self.values.resize(padded_size, 0);
        if let Some(codec) = pending.codec {
            decompress_section(context.codecs, codec, body, &mut self.values[..used_size])?;
        } else {
            // The header's sizes were checked against the entry count.
            debug_assert_eq!(body.len(), used_size);
            self.values[..used_size].copy_from_slice(body);
        }
        self.short_slots.clear();
        self.short_lens.clear();
        self.entry_count = entry_count;
        Ok(())
    }

    /// Decodes `entry_count` PLAIN `BYTE_ARRAY` values from `src` into reusable storage,
    /// validating UTF-8 once for the whole dictionary when `validate_utf8` is enabled.
    fn load_byte_array(
        &mut self,
        src: &[u8],
        entry_count: u32,
        validate_utf8: bool,
    ) -> Result<(), PageDecodeError> {
        let max_len = decode_byte_array_dict(
            src,
            entry_count,
            validate_utf8,
            &mut self.values,
            &mut self.entries,
        )
        .map_err(|err| match err {
            ByteArrayDictError::TruncatedOrTrailing { expected } => {
                PageDecodeError::Page(PageError::ValuesSize {
                    values: entry_count,
                    expected,
                    found: u32::try_from(src.len()).unwrap_or(u32::MAX),
                })
            }
            ByteArrayDictError::InvalidUtf8 => PageDecodeError::InvalidUtf8,
        })?;
        self.short_slots.clear();
        self.short_lens.clear();
        if (max_len as usize) <= SHORT_DICT_SLOT_SIZE
            && (entry_count as usize) <= SHORT_DICT_MAX_ENTRIES
        {
            let capacity = self.entries.len();
            self.short_slots
                .resize(capacity, [0_u8; SHORT_DICT_SLOT_SIZE]);
            self.short_lens.resize(capacity, 0);
            for (i, &[start_u32, len_u32]) in
                self.entries[..entry_count as usize].iter().enumerate()
            {
                let start = start_u32 as usize;
                let len = len_u32 as usize;
                self.short_slots[i][..len].copy_from_slice(&self.values[start..start + len]);
                self.short_lens[i] = u8::try_from(len_u32).unwrap_or(0);
            }
        }
        self.entry_count = entry_count;
        Ok(())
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
/// (`W = 4 | 8`), or the indices themselves as narrow unsigned codes (`W = 1 | 2 | 4`).
trait DenseEmit {
    const WIDTH: usize;
    fn emit_repeated(&self, value: u32, dst: &mut [u8]);
    fn emit_values(&self, indices: &[u32], dst: &mut [u8]);
    /// Spreads `indices` (length = valid count in `row_count`) into `dst` according to
    /// `validity`, optionally reusing `dense_scratch` (`len >= indices.len() * WIDTH`) to
    /// avoid gathering dictionary values for null rows.
    fn spread_indices(
        &self,
        indices: &[u32],
        validity: &[u8],
        bit_offset: usize,
        dst: &mut [u8],
        row_count: usize,
        dense_scratch: &mut [u8],
    );
}

/// Emits the `W`-byte values of a power-of-two fixed-width dictionary.
struct FixedGather<'a, const W: usize>(&'a [u8]);

impl<const W: usize> DenseEmit for FixedGather<'_, W> {
    const WIDTH: usize = W;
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
        dense_scratch: &mut [u8],
    ) {
        let dense = &mut dense_scratch[..indices.len() * W];
        gather_fixed::<W>(self.0, indices, dense);
        spread_values::<W>(dense, validity, bit_offset, dst, row_count, indices.len());
    }
}

/// Emits the indices themselves as `W`-byte unsigned codes.
struct Codes<const W: usize>;

impl<const W: usize> DenseEmit for Codes<W> {
    const WIDTH: usize = W;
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
        _dense_scratch: &mut [u8],
    ) {
        spread_codes::<W>(indices, validity, bit_offset, dst, row_count);
    }
}

/// Decodes `dst.len() / E::WIDTH` dense dictionary indices from `rle` via `emit`, reusing
/// `index_buf`.
fn decode_dense<E: DenseEmit>(
    rle: &mut RleDecoder,
    rle_data: &[u8],
    dict_len: u32,
    dst: &mut [u8],
    emit: &E,
    index_buf: &mut [u32; INDEX_BLOCK_LEN],
) -> Result<(), PageDecodeError> {
    let w = E::WIDTH;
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

/// Decodes one step's fixed-width dictionary-encoded rows into `dst`, which holds exactly
/// those rows.
pub(super) fn decode_dict_fixed_rows(
    rle: &mut RleDecoder,
    rle_data: &[u8],
    dictionary: &DictionaryBuffer,
    value_width: ValueWidth,
    row_validity: RowValidity<'_>,
    dst: &mut [u8],
) -> Result<(), PageDecodeError> {
    let dict_len = dictionary.entry_count;
    let values = dictionary.values.as_slice();
    match value_width {
        ValueWidth::Four => {
            let emit = FixedGather::<4>(values);
            decode_dict_emit(rle, rle_data, dict_len, row_validity, dst, &emit)
        }
        ValueWidth::Eight => {
            let emit = FixedGather::<8>(values);
            decode_dict_emit(rle, rle_data, dict_len, row_validity, dst, &emit)
        }
    }
}

/// Decodes one step's dictionary indices as narrow codes (`u8`/`u16`/`u32`) into `dst`,
/// which holds exactly those rows.
pub(super) fn decode_dict_code_rows(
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
    let w = E::WIDTH;
    let row_count = dst.len() / w;
    let mut dense_scratch = [0_u8; INDEX_BLOCK_LEN * 8];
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
pub(super) fn decode_dict_byte_arrays(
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
