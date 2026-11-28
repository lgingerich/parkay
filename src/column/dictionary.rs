//! Reader-owned dictionary storage, lazy dictionary loading, and dictionary data-page
//! decoding for fixed-width values, `BYTE_ARRAY` strings, and narrow dictionary codes.

use super::chunk::{CodeWidth, ValueKind, ValueWidth};
use super::errors::{PageDecodeError, ReadError};
use super::output::{ChunkBytes, Stopped};
use super::page::{ByteArrayStep, ByteArrayTarget, PrepareContext, RowTarget};
use crate::kernel::{
    BitRleDecoder, ByteArrayDictError, ByteArrayGatherResult, INDEX_BLOCK_LEN, PageLevels,
    RleChunk, RleDecoder, SHORT_DICT_MAX_ENTRIES, SHORT_DICT_SLOT_SIZE, ValidityWindow,
    count_ones_bits, decode_byte_array_dict, fill_bits, fill_codes_u8, fill_codes_u16,
    fill_codes_u32, fill_fixed, fill_offsets, find_nth_valid_row, gather_byte_arrays,
    gather_byte_arrays_repeated, gather_byte_arrays_short_slots,
    gather_byte_arrays_short_slots_repeated, gather_fixed, spread_codes_u8, spread_codes_u16,
    spread_codes_u32, spread_offsets_in_place, spread_values, write_codes_u8, write_codes_u16,
    write_codes_u32,
};
use crate::page::{Codec, Codecs, PageError, verify_checksum};

/// Reusable reader-owned storage for the current chunk's dictionary page: the decoded
/// entries in materialized mode, and the decompressed page body in dictionary-codes mode.
///
/// Both fixed-width values and `BYTE_ARRAY` entry tables are padded up to a power-of-two
/// entry count so gather kernels index via `index & (capacity - 1)` without per-element
/// bounds checks after block-level validation.
#[derive(Debug, Default)]
pub(super) struct DictionaryBuffer {
    /// The decompressed body of a compressed `BYTE_ARRAY` dictionary page in
    /// dictionary-codes mode, which `read_dictionary` decodes from across
    /// `Stopped::OutputFull` calls. It cannot live in `ColumnReader::scratch`: a partial
    /// `skip` before or between those calls decompresses a data page there. Kept at its
    /// high-water length.
    page_body: Vec<u8>,
    /// Number of entries in the loaded dictionary.
    entry_count: u32,
    /// For fixed-width columns: power-of-two `entry_count * W` bytes.
    /// For `BYTE_ARRAY` columns: concatenated UTF-8/binary bytes plus `DICT_VALUE_PAD`
    /// trailing zero bytes.
    values: Vec<u8>,
    /// For `BYTE_ARRAY` columns: power-of-two `[start, len]` pairs into `values`.
    entries: Vec<[u32; 2]>,
    /// Fixed 32-byte slots for short-string `BYTE_ARRAY` dictionaries (non-empty iff all
    /// entries are `<= 32` bytes and `entry_count <= SHORT_DICT_MAX_ENTRIES`).
    short_slots: Vec<[u8; SHORT_DICT_SLOT_SIZE]>,
    /// Lengths matching `short_slots` (same power-of-two length).
    short_lens: Vec<u8>,
}

impl DictionaryBuffer {
    /// Number of actual entries in the currently loaded dictionary.
    pub(super) const fn entry_count(&self) -> u32 {
        self.entry_count
    }

    /// Power-of-two fixed-width dictionary bytes.
    pub(super) fn fixed_bytes(&self) -> &[u8] {
        &self.values
    }

    /// Padded string bytes and power-of-two `[start, len]` entry table.
    pub(super) fn byte_array_data(&self) -> (&[u8], &[[u32; 2]]) {
        (&self.values, &self.entries)
    }

    /// Fixed 32-byte slots and lengths when every dictionary entry fits in 32 bytes.
    pub(super) fn short_slot_data(&self) -> Option<(&[[u8; SHORT_DICT_SLOT_SIZE]], &[u8])> {
        if self.short_slots.is_empty() {
            None
        } else {
            Some((&self.short_slots, &self.short_lens))
        }
    }

    /// Decompresses a dictionary page body into [`page_body`](Self::page_body), growing it
    /// only past its high-water length.
    pub(super) fn decompress_page_body(
        &mut self,
        compressed_body: &[u8],
        uncompressed_size: u32,
        codec: Codec,
        codecs: &mut Codecs,
    ) -> Result<(), PageError> {
        let size = uncompressed_size as usize;
        if self.page_body.len() < size {
            self.page_body.resize(size, 0);
        }
        if size > 0 || !compressed_body.is_empty() {
            codecs.decompress(codec, compressed_body, &mut self.page_body[..size])?;
        }
        Ok(())
    }

    /// The first `uncompressed_size` bytes of the page body last decompressed by
    /// [`decompress_page_body`](Self::decompress_page_body).
    pub(super) fn page_body(&self, uncompressed_size: u32) -> &[u8] {
        &self.page_body[..uncompressed_size as usize]
    }

    /// Loads `entry_count` fixed-width values of `width` bytes from `src`, rounding up to
    /// a power-of-two entry count.
    pub(super) fn load_fixed(&mut self, src: &[u8], entry_count: u32, width: ValueWidth) {
        let w = width.bytes_usize();
        let used = entry_count as usize * w;
        debug_assert_eq!(src.len(), used);
        let padded = (entry_count as usize).max(1).next_power_of_two() * w;
        self.values.clear();
        self.values.reserve(padded);
        self.values.extend_from_slice(src);
        self.values.resize(padded, 0);
        self.short_slots.clear();
        self.short_lens.clear();
        self.entry_count = entry_count;
    }

    /// Decompresses a compressed fixed-width dictionary directly into `self.values`
    /// (without touching `ColumnReader::scratch`), then pads to a power-of-two capacity.
    pub(super) fn load_fixed_compressed(
        &mut self,
        compressed_body: &[u8],
        entry_count: u32,
        width: ValueWidth,
        codec: Codec,
        codecs: &mut Codecs,
    ) -> Result<(), PageError> {
        let w = width.bytes_usize();
        let used = entry_count as usize * w;
        let padded = (entry_count as usize).max(1).next_power_of_two() * w;
        if self.values.len() < padded {
            self.values.resize(padded, 0);
        } else {
            self.values.truncate(padded);
        }
        if used > 0 || !compressed_body.is_empty() {
            codecs.decompress(codec, compressed_body, &mut self.values[..used])?;
        }
        self.values[used..padded].fill(0);
        self.short_slots.clear();
        self.short_lens.clear();
        self.entry_count = entry_count;
        Ok(())
    }

    /// Decodes `entry_count` PLAIN `BYTE_ARRAY` values from `src` into reusable storage,
    /// validating UTF-8 once for the whole dictionary when `validate_utf8` is enabled.
    pub(super) fn load_byte_array(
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
}

/// Validated metadata for a dictionary page whose body has not yet been decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PendingDictionary {
    /// File offset of the dictionary page header, for error reporting.
    pub(super) offset: u64,
    /// File offset of the dictionary page body.
    pub(super) body_offset: u64,
    /// Stored byte length of the dictionary page body.
    pub(super) stored_size: u32,
    /// Uncompressed byte length of the dictionary page body.
    pub(super) uncompressed_size: u32,
    /// Number of entries in the dictionary.
    pub(super) value_count: u32,
    /// Expected CRC-32 checksum of the stored body, if verification is enabled.
    pub(super) crc: Option<u32>,
    /// Whether the body is compressed.
    pub(super) compressed: bool,
}

impl PendingDictionary {
    /// The [`Stopped::MissingBytes`] range needed for this dictionary page body.
    pub(super) const fn missing_bytes(self) -> Stopped {
        Stopped::MissingBytes {
            start: self.body_offset,
            end: self.body_offset + self.stored_size as u64,
        }
    }

    /// Slices and optionally CRC-verifies the dictionary page's stored body.
    pub(super) fn fetch_and_verify(
        self,
        bytes: ChunkBytes<'_>,
    ) -> Result<Option<&[u8]>, ReadError> {
        let Some(body) = bytes
            .from(self.body_offset)
            .get(..self.stored_size as usize)
        else {
            return Ok(None);
        };
        if let Some(expected) = self.crc {
            verify_checksum(body, expected).map_err(|source| ReadError::Page {
                offset: self.offset,
                source,
            })?;
        }
        Ok(Some(body))
    }

    /// Decodes this dictionary page into `dict` (materialized mode).
    ///
    /// Returns `Ok(Some(stop))` if `bytes` does not hold the dictionary body. Fixed-width
    /// compressed dictionaries decompress straight into `dict` without touching `scratch`;
    /// compressed `BYTE_ARRAY` dictionaries use `scratch` transiently.
    pub(super) fn load_into_buffer(
        self,
        bytes: ChunkBytes<'_>,
        validate_utf8: bool,
        context: &mut PrepareContext<'_>,
        dict: &mut DictionaryBuffer,
    ) -> Result<Option<Stopped>, ReadError> {
        let Some(body) = self.fetch_and_verify(bytes)? else {
            return Ok(Some(self.missing_bytes()));
        };
        match context.value_kind {
            ValueKind::Fixed(width) => {
                if self.compressed {
                    dict.load_fixed_compressed(
                        body,
                        self.value_count,
                        width,
                        context.codec,
                        context.codecs,
                    )
                    .map_err(|source| ReadError::Page {
                        offset: self.offset,
                        source,
                    })?;
                } else {
                    dict.load_fixed(body, self.value_count, width);
                }
            }
            ValueKind::ByteArray => {
                // Note: decompressing into `DictionaryBuffer::page_body` here as codes mode
                // does would retire `ActivePage::restore_scratch` and its callers' checks,
                // at the cost of keeping a dictionary-page-sized buffer per reader.
                let raw = if self.compressed {
                    let size = self.uncompressed_size as usize;
                    if context.scratch.len() < size {
                        context.scratch.resize(size, 0);
                    }
                    if size > 0 || !body.is_empty() {
                        context
                            .codecs
                            .decompress(context.codec, body, &mut context.scratch[..size])
                            .map_err(|source| ReadError::Page {
                                offset: self.offset,
                                source,
                            })?;
                    }
                    &context.scratch[..size]
                } else {
                    body
                };
                dict.load_byte_array(raw, self.value_count, validate_utf8)
                    .map_err(|err| err.into_read_error(self.offset))?;
            }
        }
        Ok(None)
    }
}

/// Lifecycle state of the chunk's dictionary page on [`ColumnReader`](super::ColumnReader).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum DictionaryState {
    /// No dictionary page has been seen in this chunk yet.
    #[default]
    None,
    /// Dictionary header was parsed (deferred during `skip` or awaiting `read_dictionary`),
    /// body not yet decoded.
    Pending(PendingDictionary),
    /// Dictionary decoded into `ColumnReader::dictionary` (materialized mode).
    Loaded,
    /// Dictionary-codes mode: dictionary is mid-stream in `read_dictionary` (resuming after
    /// `Stopped::OutputFull` on a `BYTE_ARRAY` dictionary).
    Reading {
        pending: PendingDictionary,
        /// `true` once the dictionary body was CRC-verified and (if compressed)
        /// decompressed into [`DictionaryBuffer::page_body`].
        prepared: bool,
        /// Dictionary entries already emitted.
        rows_read: u32,
        /// Byte offset consumed in the dictionary's PLAIN `BYTE_ARRAY` payload.
        values_cursor: u32,
    },
    /// Dictionary-codes mode: `read_dictionary` finished; `read` may emit narrow codes.
    CodesReady {
        entry_count: u32,
        code_width: CodeWidth,
    },
}

impl DictionaryState {
    /// Number of entries in the chunk's dictionary once known.
    pub(super) const fn entry_count(self, loaded_count: u32) -> Option<u32> {
        match self {
            Self::None => None,
            Self::Pending(pending) | Self::Reading { pending, .. } => Some(pending.value_count),
            Self::Loaded => Some(loaded_count),
            Self::CodesReady { entry_count, .. } => Some(entry_count),
        }
    }
}

/// Zero-overhead strategy for emitting decoded dictionary indices as either materialized
/// fixed-width values (`W = 4 | 8`) or narrow unsigned codes (`W = 1 | 2 | 4`).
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

struct CodesU8;
impl DenseEmit for CodesU8 {
    const WIDTH: usize = 1;
    fn emit_repeated(&self, value: u32, dst: &mut [u8]) {
        fill_codes_u8(value, dst);
    }
    fn emit_values(&self, indices: &[u32], dst: &mut [u8]) {
        write_codes_u8(indices, dst);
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
        spread_codes_u8(indices, validity, bit_offset, dst, row_count);
    }
}

struct CodesU16;
impl DenseEmit for CodesU16 {
    const WIDTH: usize = 2;
    fn emit_repeated(&self, value: u32, dst: &mut [u8]) {
        fill_codes_u16(value, dst);
    }
    fn emit_values(&self, indices: &[u32], dst: &mut [u8]) {
        write_codes_u16(indices, dst);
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
        spread_codes_u16(indices, validity, bit_offset, dst, row_count);
    }
}

struct CodesU32;
impl DenseEmit for CodesU32 {
    const WIDTH: usize = 4;
    fn emit_repeated(&self, value: u32, dst: &mut [u8]) {
        fill_codes_u32(value, dst);
    }
    fn emit_values(&self, indices: &[u32], dst: &mut [u8]) {
        write_codes_u32(indices, dst);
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
        spread_codes_u32(indices, validity, bit_offset, dst, row_count);
    }
}

/// Decodes `count` dense dictionary indices from `rle` via `emit`, reusing `index_buf`.
fn decode_dense_with_buf<E: DenseEmit>(
    rle: &mut RleDecoder,
    rle_data: &[u8],
    dict_len: u32,
    dst: &mut [u8],
    count: usize,
    emit: &E,
    index_buf: &mut [u32; INDEX_BLOCK_LEN],
) -> Result<(), PageDecodeError> {
    let w = E::WIDTH;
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

/// Decodes `row_count` nullable rows (`validity.valid_count` valid) in 512-row blocks,
/// reusing a single hoisted `index_buf` and `dense_scratch` across the entire batch.
fn decode_nullable<E: DenseEmit>(
    rle: &mut RleDecoder,
    rle_data: &[u8],
    dict_len: u32,
    validity: ValidityWindow<'_>,
    dst: &mut [u8],
    row_count: usize,
    emit: &E,
) -> Result<(), PageDecodeError> {
    let present_count = validity.valid_count as usize;
    if present_count == 0 {
        return Ok(());
    }
    let mut index_buf = [0_u32; INDEX_BLOCK_LEN];
    if present_count == row_count {
        return decode_dense_with_buf(
            rle,
            rle_data,
            dict_len,
            dst,
            row_count,
            emit,
            &mut index_buf,
        );
    }
    let w = E::WIDTH;
    let mut dense_scratch = [0_u8; INDEX_BLOCK_LEN * 8];
    let mut row = 0_usize;
    while row < row_count {
        let chunk_rows = (row_count - row).min(INDEX_BLOCK_LEN);
        let chunk_bit_offset = validity.bit_offset + row;
        let chunk_valid = count_ones_bits(validity.bytes, chunk_bit_offset, chunk_rows) as usize;
        if chunk_valid > 0 {
            let chunk_dst = &mut dst[row * w..(row + chunk_rows) * w];
            if chunk_valid == chunk_rows {
                decode_dense_with_buf(
                    rle,
                    rle_data,
                    dict_len,
                    chunk_dst,
                    chunk_rows,
                    emit,
                    &mut index_buf,
                )?;
            } else if let Some(repeated) =
                decode_indices_into(rle, rle_data, dict_len, &mut index_buf[..chunk_valid])?
            {
                emit.emit_repeated(repeated, chunk_dst);
            } else {
                emit.spread_indices(
                    &index_buf[..chunk_valid],
                    validity.bytes,
                    chunk_bit_offset,
                    chunk_dst,
                    chunk_rows,
                    &mut dense_scratch,
                );
            }
        }
        row += chunk_rows;
    }
    Ok(())
}

/// Decodes `target.row_count` fixed-width dictionary-encoded rows (required or nullable)
/// into `target` and returns the number of valid rows decoded.
pub(super) fn decode_dict_fixed_rows(
    levels_state: &mut PageLevels,
    rle: &mut Option<RleDecoder>,
    levels: &[u8],
    rle_data: &[u8],
    dict: &DictionaryBuffer,
    value_width: ValueWidth,
    target: RowTarget<'_>,
) -> Result<u32, PageDecodeError> {
    let dict_bytes = dict.fixed_bytes();
    let dict_len = dict.entry_count();
    match value_width {
        ValueWidth::Four => decode_dict_emit(
            levels_state,
            rle,
            levels,
            rle_data,
            dict_len,
            target,
            &FixedGather::<4>(dict_bytes),
        ),
        ValueWidth::Eight => decode_dict_emit(
            levels_state,
            rle,
            levels,
            rle_data,
            dict_len,
            target,
            &FixedGather::<8>(dict_bytes),
        ),
    }
}

/// Decodes `target.row_count` narrow dictionary codes (`u8`/`u16`/`u32`) into `target`
/// and returns the number of valid rows decoded.
pub(super) fn decode_dict_code_rows(
    levels_state: &mut PageLevels,
    rle: &mut Option<RleDecoder>,
    levels: &[u8],
    rle_data: &[u8],
    dict_len: u32,
    code_width: CodeWidth,
    target: RowTarget<'_>,
) -> Result<u32, PageDecodeError> {
    match code_width {
        CodeWidth::One => decode_dict_emit(
            levels_state,
            rle,
            levels,
            rle_data,
            dict_len,
            target,
            &CodesU8,
        ),
        CodeWidth::Two => decode_dict_emit(
            levels_state,
            rle,
            levels,
            rle_data,
            dict_len,
            target,
            &CodesU16,
        ),
        CodeWidth::Four => decode_dict_emit(
            levels_state,
            rle,
            levels,
            rle_data,
            dict_len,
            target,
            &CodesU32,
        ),
    }
}

/// Shared level-dispatching wrapper for [`decode_dict_fixed_rows`] and
/// [`decode_dict_code_rows`].
fn decode_dict_emit<E: DenseEmit>(
    levels_state: &mut PageLevels,
    rle: &mut Option<RleDecoder>,
    levels: &[u8],
    rle_data: &[u8],
    dict_len: u32,
    target: RowTarget<'_>,
    emit: &E,
) -> Result<u32, PageDecodeError> {
    match levels_state {
        PageLevels::AllValid => {
            if let Some(validity) = target.validity {
                fill_bits(validity, target.bit_offset, target.row_count as usize, true);
            }
            let Some(rle) = rle.as_mut() else {
                unreachable!("non-empty AllValid dictionary page always initializes RleDecoder");
            };
            let mut index_buf = [0_u32; INDEX_BLOCK_LEN];
            decode_dense_with_buf(
                rle,
                rle_data,
                dict_len,
                target.values,
                target.row_count as usize,
                emit,
                &mut index_buf,
            )?;
            Ok(target.row_count)
        }
        PageLevels::AllNull => {
            if let Some(validity) = target.validity {
                fill_bits(
                    validity,
                    target.bit_offset,
                    target.row_count as usize,
                    false,
                );
            }
            Ok(0)
        }
        PageLevels::Mixed(decoder) => {
            let Some(validity) = target.validity else {
                unreachable!("mixed definition levels require a validity buffer");
            };
            let valid =
                decoder.decode_validity(levels, validity, target.bit_offset, target.row_count)?;
            if valid > 0 {
                let Some(rle) = rle.as_mut() else {
                    return Err(PageDecodeError::Page(PageError::ValuesSize {
                        values: valid,
                        expected: 1,
                        found: 0,
                    }));
                };
                decode_nullable(
                    rle,
                    rle_data,
                    dict_len,
                    ValidityWindow {
                        bytes: validity,
                        bit_offset: target.bit_offset,
                        valid_count: valid,
                    },
                    target.values,
                    target.row_count as usize,
                    emit,
                )?;
            }
            Ok(valid)
        }
    }
}

/// Monomorphized strategy for gathering `BYTE_ARRAY` dictionary strings from either
/// general `[start, len]` storage or fixed 32-byte short-string slots.
trait ByteArrayGather {
    fn entry_count(&self) -> u32;

    fn gather_repeated(
        &self,
        index: u32,
        count: usize,
        dst_values: &mut [u8],
        dst_offsets: &mut [u8],
        base_offset: u32,
    ) -> ByteArrayGatherResult;

    fn gather_values(
        &self,
        indices: &[u32],
        dst_values: &mut [u8],
        dst_offsets: &mut [u8],
        base_offset: u32,
    ) -> ByteArrayGatherResult;
}

struct GeneralByteArrayDict<'a>(&'a [u8], &'a [[u32; 2]], u32);

impl ByteArrayGather for GeneralByteArrayDict<'_> {
    fn entry_count(&self) -> u32 {
        self.2
    }

    fn gather_repeated(
        &self,
        index: u32,
        count: usize,
        dst_values: &mut [u8],
        dst_offsets: &mut [u8],
        base_offset: u32,
    ) -> ByteArrayGatherResult {
        gather_byte_arrays_repeated(
            self.0,
            self.1,
            index,
            count,
            dst_values,
            dst_offsets,
            base_offset,
        )
    }

    fn gather_values(
        &self,
        indices: &[u32],
        dst_values: &mut [u8],
        dst_offsets: &mut [u8],
        base_offset: u32,
    ) -> ByteArrayGatherResult {
        gather_byte_arrays(
            self.0,
            self.1,
            indices,
            dst_values,
            dst_offsets,
            base_offset,
        )
    }
}

struct ShortSlotByteArrayDict<'a>(&'a [[u8; SHORT_DICT_SLOT_SIZE]], &'a [u8], u32);

impl ByteArrayGather for ShortSlotByteArrayDict<'_> {
    fn entry_count(&self) -> u32 {
        self.2
    }

    fn gather_repeated(
        &self,
        index: u32,
        count: usize,
        dst_values: &mut [u8],
        dst_offsets: &mut [u8],
        base_offset: u32,
    ) -> ByteArrayGatherResult {
        gather_byte_arrays_short_slots_repeated(
            self.0,
            self.1,
            index,
            count,
            dst_values,
            dst_offsets,
            base_offset,
        )
    }

    fn gather_values(
        &self,
        indices: &[u32],
        dst_values: &mut [u8],
        dst_offsets: &mut [u8],
        base_offset: u32,
    ) -> ByteArrayGatherResult {
        gather_byte_arrays_short_slots(
            self.0,
            self.1,
            indices,
            dst_values,
            dst_offsets,
            base_offset,
        )
    }
}

/// Result of gathering dense `BYTE_ARRAY` dictionary strings.
struct DenseByteArrayGather {
    count: u32,
    bytes_written: usize,
    next_value_size: Option<u32>,
}

/// Gathers up to `count` dense `BYTE_ARRAY` dictionary entries via `strategy`, rewinding
/// `rle` cleanly if `dst_values` runs out of space.
fn decode_dict_byte_arrays_dense_with<G: ByteArrayGather>(
    rle: &mut RleDecoder,
    rle_data: &[u8],
    mut dst_values: &mut [u8],
    mut dst_offsets: &mut [u8],
    mut cur_offset: u32,
    count: u32,
    strategy: &G,
) -> Result<DenseByteArrayGather, PageDecodeError> {
    let dict_len = strategy.entry_count();
    let mut index_buf = [0_u32; INDEX_BLOCK_LEN];
    let mut done = 0_u32;
    let mut bytes_written = 0_usize;

    while done < count {
        let saved_rle = *rle;
        let remaining = (count - done) as usize;
        let res = match rle.decode_next_run(rle_data, &mut index_buf, remaining, dict_len)? {
            RleChunk::Repeated { value, count: n } => strategy.gather_repeated(
                value,
                n,
                dst_values,
                &mut dst_offsets[..n * 4],
                cur_offset,
            ),
            RleChunk::Values { count: n } => strategy.gather_values(
                &index_buf[..n],
                dst_values,
                &mut dst_offsets[..n * 4],
                cur_offset,
            ),
        };
        let written_rows = u32::try_from(res.count).unwrap_or(count - done);
        done += written_rows;
        bytes_written += res.dst_written;
        cur_offset += u32::try_from(res.dst_written).unwrap_or(0);
        if let Some(next_len) = res.next_value_size {
            *rle = saved_rle;
            if written_rows > 0 {
                rle.skip(rle_data, written_rows)?;
            }
            return Ok(DenseByteArrayGather {
                count: done,
                bytes_written,
                next_value_size: Some(next_len),
            });
        }
        dst_values = &mut dst_values[res.dst_written..];
        dst_offsets = &mut dst_offsets[res.count * 4..];
    }

    Ok(DenseByteArrayGather {
        count: done,
        bytes_written,
        next_value_size: None,
    })
}

/// Dispatches dense `BYTE_ARRAY` dictionary gather to either fixed 32-byte short slots
/// or general `[start, len]` storage.
fn decode_dict_byte_arrays_dense(
    rle: &mut RleDecoder,
    rle_data: &[u8],
    dict: &DictionaryBuffer,
    dst_values: &mut [u8],
    dst_offsets: &mut [u8],
    cur_offset: u32,
    count: u32,
) -> Result<DenseByteArrayGather, PageDecodeError> {
    let dict_len = dict.entry_count();
    if let Some((slots, lens)) = dict.short_slot_data() {
        decode_dict_byte_arrays_dense_with(
            rle,
            rle_data,
            dst_values,
            dst_offsets,
            cur_offset,
            count,
            &ShortSlotByteArrayDict(slots, lens, dict_len),
        )
    } else {
        let (values, entries) = dict.byte_array_data();
        decode_dict_byte_arrays_dense_with(
            rle,
            rle_data,
            dst_values,
            dst_offsets,
            cur_offset,
            count,
            &GeneralByteArrayDict(values, entries, dict_len),
        )
    }
}

/// Decodes a mixed-nullability `BYTE_ARRAY` dictionary batch, rewinding both the RLE and
/// validity decoders cleanly if `target.values` fills partway through.
fn decode_dict_byte_arrays_mixed(
    decoder: &mut BitRleDecoder,
    rle: &mut Option<RleDecoder>,
    levels: &[u8],
    rle_data: &[u8],
    dict: &DictionaryBuffer,
    mut target: ByteArrayTarget<'_>,
) -> Result<ByteArrayStep, PageDecodeError> {
    let Some(validity) = target.validity.as_deref_mut() else {
        unreachable!("mixed definition levels require a validity buffer");
    };
    let saved_levels = *decoder;
    let present_count =
        decoder.decode_validity(levels, validity, target.bit_offset, target.row_count)?;
    if present_count == 0 {
        fill_offsets(target.offsets, target.base_offset);
        return Ok(ByteArrayStep {
            rows: target.row_count,
            valid: 0,
            bytes_written: 0,
            output_full_needed: None,
        });
    }
    let Some(rle) = rle.as_mut() else {
        return Err(PageDecodeError::Page(PageError::ValuesSize {
            values: present_count,
            expected: 1,
            found: 0,
        }));
    };
    let tail_start = (target.row_count - present_count) as usize * 4;
    let gather = decode_dict_byte_arrays_dense(
        rle,
        rle_data,
        dict,
        target.values,
        &mut target.offsets[tail_start..],
        target.base_offset,
        present_count,
    )?;
    if let Some(next_len) = gather.next_value_size {
        let stop_row = find_nth_valid_row(
            validity,
            target.bit_offset,
            target.row_count as usize,
            gather.count as usize,
        );
        if stop_row > 0 {
            let done_valid = gather.count as usize;
            let dst_tail = (stop_row - done_valid) * 4;
            target
                .offsets
                .copy_within(tail_start..tail_start + done_valid * 4, dst_tail);
            spread_offsets_in_place(
                &mut target.offsets[..stop_row * 4],
                ValidityWindow {
                    bytes: validity,
                    bit_offset: target.bit_offset,
                    valid_count: gather.count,
                },
                target.base_offset,
                stop_row,
            );
        }
        *decoder = saved_levels;
        if stop_row > 0 {
            let rewound = decoder.skip_validity(levels, u32::try_from(stop_row).unwrap_or(0))?;
            debug_assert_eq!(rewound, gather.count);
        }
        return Ok(ByteArrayStep {
            rows: u32::try_from(stop_row).unwrap_or(0),
            valid: gather.count,
            bytes_written: gather.bytes_written,
            output_full_needed: Some(next_len),
        });
    }
    if present_count < target.row_count {
        spread_offsets_in_place(
            target.offsets,
            ValidityWindow {
                bytes: validity,
                bit_offset: target.bit_offset,
                valid_count: present_count,
            },
            target.base_offset,
            target.row_count as usize,
        );
    }
    Ok(ByteArrayStep {
        rows: target.row_count,
        valid: present_count,
        bytes_written: gather.bytes_written,
        output_full_needed: None,
    })
}

/// Decodes up to `target.row_count` materialized `BYTE_ARRAY` dictionary rows (required
/// or nullable), stopping cleanly with `output_full_needed` when `target.values` fills.
///
/// UTF-8 was already validated once when the dictionary page was loaded, so zero per-row
/// UTF-8 work happens here.
pub(super) fn decode_dict_byte_array_rows(
    levels_state: &mut PageLevels,
    rle: &mut Option<RleDecoder>,
    levels: &[u8],
    rle_data: &[u8],
    dict: &DictionaryBuffer,
    target: ByteArrayTarget<'_>,
) -> Result<ByteArrayStep, PageDecodeError> {
    match levels_state {
        PageLevels::AllNull => {
            fill_offsets(target.offsets, target.base_offset);
            if let Some(validity) = target.validity {
                fill_bits(
                    validity,
                    target.bit_offset,
                    target.row_count as usize,
                    false,
                );
            }
            Ok(ByteArrayStep {
                rows: target.row_count,
                valid: 0,
                bytes_written: 0,
                output_full_needed: None,
            })
        }
        PageLevels::AllValid => {
            let Some(rle) = rle.as_mut() else {
                unreachable!("non-empty AllValid dictionary page always initializes RleDecoder");
            };
            let gather = decode_dict_byte_arrays_dense(
                rle,
                rle_data,
                dict,
                target.values,
                target.offsets,
                target.base_offset,
                target.row_count,
            )?;
            if let Some(validity) = target.validity {
                fill_bits(validity, target.bit_offset, gather.count as usize, true);
            }
            Ok(ByteArrayStep {
                rows: gather.count,
                valid: gather.count,
                bytes_written: gather.bytes_written,
                output_full_needed: gather.next_value_size,
            })
        }
        PageLevels::Mixed(decoder) => {
            decode_dict_byte_arrays_mixed(decoder, rle, levels, rle_data, dict, target)
        }
    }
}
