//! Arrow-ready dictionary storage, gather/narrow-code kernels, and dictionary data-page
//! decoding for fixed-width values, `BYTE_ARRAY` strings, and narrow dictionary codes.
//!
//! Reader-owned dictionary storage is rounded up to a power-of-two entry count, so
//! indexing by `(index as usize) & (capacity - 1)` after block-level validation proves
//! every access in bounds to the compiler and drops per-element bounds checks in safe
//! Rust.

use super::blocks::{DENSE_BLOCK_SIZE, ensure_dense_staging};
use super::byte_array::{
    ByteArrayDecoded, ByteArrayOutput, byte_array_output_value_count, decode_byte_array_slots,
    validate_utf8_dict_entries,
};
use super::{
    CodeWidth, CodesDecode, DenseByteArrays, PageValues, SlotValidity, Step, ValuesTarget,
    check_values_read, truncated_byte_arrays,
};
use crate::encoding::plain::next_plain_value;
use crate::encoding::rle::{IntRleDecoder, RleChunk};
use crate::encoding::{ByteArrayTruncated, ValueWidth};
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

/// Number of indices unpacked per block during fused RLE + gather loops.
pub(in crate::column) const INDEX_BLOCK_LEN: usize = 512;

/// Reusable buffer of [`INDEX_BLOCK_LEN`] decoded dictionary indices (2 KiB), aligned to
/// its own size so it never straddles a 4 KiB or 16 KiB OS page boundary (crossing a
/// 16 KiB page boundary inside the hot unpack + narrow-code loop costs ~300–450 µs on
/// Apple M3 Max).
#[derive(Debug)]
#[repr(align(2048))]
pub(in crate::column) struct IndexBuf([u32; INDEX_BLOCK_LEN]);

impl IndexBuf {
    /// Returns the reader's reusable 2 KiB-aligned index buffer, allocating it once on
    /// first dictionary decode.
    #[inline]
    pub(in crate::column) fn get_or_init(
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

/// Ensures `buf` is at least `len` elements long, only initializing any growth delta so
/// reused dictionary buffers keep their high-water length without per-chunk full `memset`.
#[inline]
fn ensure_len<T: Clone>(buf: &mut Vec<T>, len: usize, fill: T) {
    if buf.len() < len {
        buf.resize(len, fill);
    }
}

/// Reusable reader-owned storage for the current chunk's decoded dictionary entries,
/// for materialized reads.
///
/// Both fixed-width values and `BYTE_ARRAY` entry tables are padded up to a power-of-two
/// entry count so gather kernels index via `index & (capacity - 1)` without per-element
/// bounds checks after block-level validation.
///
/// Backing vectors keep their high-water length across chunks; only growth deltas and the
/// small power-of-two/slack padding tails are zeroed on each load.
#[derive(Debug, Default)]
pub(in crate::column) struct DictionaryBuffer {
    /// Number of entries in the loaded dictionary.
    entry_count: u32,
    /// Active byte length in `values` for `BYTE_ARRAY` dictionaries (`bytes_written +
    /// DICT_VALUE_PAD`), or `0` when empty.
    values_len: usize,
    /// Whether `short_slots` and `short_lens` hold the current dictionary's entries (true
    /// iff all entries are `<= SHORT_DICT_SLOT_SIZE` bytes and `entry_count <=
    /// SHORT_DICT_MAX_ENTRIES`).
    has_short_slots: bool,
    /// For fixed-width columns: power-of-two `entry_capacity * W` active bytes.
    /// For `BYTE_ARRAY` columns: concatenated UTF-8/binary bytes plus `DICT_VALUE_PAD`
    /// trailing zero bytes (active length `values_len`).
    values: Vec<u8>,
    /// For `BYTE_ARRAY` columns: power-of-two `[start, len]` pairs into `values`.
    entries: Vec<[u32; 2]>,
    /// Fixed 32-byte slots for short-string `BYTE_ARRAY` dictionaries (active when
    /// `has_short_slots` is true). Gathering from them skips the `[start, len]`
    /// indirection (measured at 19–29% of short-string dictionary reads;
    /// `docs/perf/column-read.md`).
    short_slots: Vec<[u8; SHORT_DICT_SLOT_SIZE]>,
    /// Lengths matching `short_slots` (same active power-of-two length).
    short_lens: Vec<u8>,
}

/// Maximum decoded byte capacity of a dictionary for a given `page_size_max`.
///
/// Allows up to 4× `page_size_max` plus 64 bytes of slack headroom, which covers
/// power-of-two rounding on unconverted fixed-width dictionaries (< 2×),
/// `FLBA(8) -> Decimal128` (< 4×), and `BYTE_ARRAY` entry tables (< 4× + 32 B pad),
/// while capping worst-case `FLBA(1) -> Decimal256` amplification (64×) to 4×.
pub(in crate::column) const fn dictionary_size_max(page_size_max: u32) -> u64 {
    (page_size_max as u64).saturating_mul(4).saturating_add(64)
}

/// Validates `entry_count` and `value_size` for a non-empty fixed-width dictionary,
/// returning `(entries_size, total_size)` in bytes where `total_size` is rounded up to a
/// power-of-two entry count and bounded by `max_bytes` and `isize::MAX`.
fn fixed_dictionary_sizes(
    entry_count: u32,
    value_size: u32,
    max_bytes: u64,
) -> Result<(usize, usize), PageReadError> {
    let limit = max_bytes.min(isize::MAX as u64);
    let Some(entry_capacity) = (entry_count as usize).checked_next_power_of_two() else {
        return Err(PageReadError::DictionaryTooLarge {
            size: u64::MAX,
            limit,
        });
    };
    let Some(total_size_u64) = u64::try_from(entry_capacity)
        .ok()
        .and_then(|cap| cap.checked_mul(u64::from(value_size)))
    else {
        return Err(PageReadError::DictionaryTooLarge {
            size: u64::MAX,
            limit,
        });
    };
    if total_size_u64 > limit {
        return Err(PageReadError::DictionaryTooLarge {
            size: total_size_u64,
            limit,
        });
    }
    // `total_size_u64 <= limit <= isize::MAX as u64`, so both fit in `usize`.
    let total_size = usize::try_from(total_size_u64).unwrap_or(usize::MAX);
    let entries_size = entry_count as usize * value_size as usize;
    Ok((entries_size, total_size))
}

impl DictionaryBuffer {
    /// Number of entries in the currently loaded dictionary.
    #[inline]
    pub(in crate::column) const fn entry_count(&self) -> u32 {
        self.entry_count
    }

    /// Raw bytes of the loaded fixed-width dictionary (`entry_count * value_width` bytes).
    #[inline]
    pub(in crate::column) fn fixed_values(&self, value_width: ValueWidth) -> &[u8] {
        &self.values[..self.entry_count as usize * value_width.bytes_usize()]
    }

    /// Raw concatenated bytes and `[start, len]` entry table of the loaded `BYTE_ARRAY`
    /// dictionary.
    #[inline]
    pub(in crate::column) fn byte_array_values(&self) -> (&[u8], &[[u32; 2]]) {
        (
            &self.values[..self.values_len],
            &self.entries[..self.entry_count as usize],
        )
    }

    /// Power-of-two entry capacity of the currently loaded dictionary (`0` when empty).
    ///
    /// `self.entry_count` is committed only after `checked_next_power_of_two` succeeded,
    /// so `next_power_of_two()` here cannot overflow.
    #[inline]
    const fn entry_capacity(&self) -> usize {
        if self.entry_count == 0 {
            0
        } else {
            (self.entry_count as usize).next_power_of_two()
        }
    }

    /// Reserves storage for `entry_count` fixed-width entries of `value_size` bytes each
    /// (up to `max_bytes` including power-of-two padding), passes the active
    /// `entry_count * value_size` byte slice to `decode`, and commits `self.entry_count`
    /// and the power-of-two tail padding only if `decode` returns `Ok`.
    ///
    /// On any sizing failure or `decode` error, `self.entry_count` remains `0`.
    pub(in crate::column) fn load_fixed<E>(
        &mut self,
        entry_count: u32,
        value_size: u32,
        max_bytes: u64,
        decode: impl FnOnce(&mut [u8]) -> Result<(), E>,
    ) -> Result<Result<(), E>, PageReadError> {
        self.entry_count = 0;
        self.values_len = 0;
        self.has_short_slots = false;
        // A dictionary of no entries holds nothing, and no index can be looked up
        // in it: padding it to one entry would allocate a whole value, which for a
        // `FIXED_LEN_BYTE_ARRAY` the schema alone may make gigabytes wide.
        if entry_count == 0 {
            return Ok(decode(&mut []));
        }
        let (entries_size, total_size) =
            fixed_dictionary_sizes(entry_count, value_size, max_bytes)?;
        ensure_len(&mut self.values, total_size, 0);
        if let Err(error) = decode(&mut self.values[..entries_size]) {
            return Ok(Err(error));
        }
        self.values[entries_size..total_size].fill(0);
        self.entry_count = entry_count;
        Ok(Ok(()))
    }

    /// Decodes `entry_count` PLAIN `BYTE_ARRAY` dictionary entries directly from `src`
    /// into `self.values` and `self.entries`, validating UTF-8 when `validate_utf8` is
    /// true, verifying no trailing bytes remain, and populating `short_slots` when every
    /// entry fits.
    pub(in crate::column) fn load_byte_arrays(
        &mut self,
        src: &[u8],
        entry_count: u32,
        validate_utf8: bool,
        max_bytes: u64,
    ) -> Result<(), PageReadError> {
        self.entry_count = 0;
        self.values_len = 0;
        self.has_short_slots = false;
        if entry_count == 0 {
            check_values_read(0, src, 0)?;
            return Ok(());
        }

        let count = entry_count as usize;
        let values_size = u32::try_from(src.len()).unwrap_or(u32::MAX);
        // Each entry has a 4-byte length prefix; reject short input before allocating
        // `self.entries`.
        let Some(min_src_bytes) = count.checked_mul(4) else {
            return Err(truncated_byte_arrays(entry_count, values_size));
        };
        if src.len() < min_src_bytes {
            return Err(truncated_byte_arrays(entry_count, values_size));
        }

        let limit = max_bytes.min(isize::MAX as u64);
        let Some(capacity) = count.checked_next_power_of_two() else {
            return Err(PageReadError::DictionaryTooLarge {
                size: u64::MAX,
                limit,
            });
        };
        let max_values_bytes = src.len() - min_src_bytes;
        let entries_bytes = u64::try_from(capacity)
            .ok()
            .and_then(|cap| cap.checked_mul(size_of::<[u32; 2]>() as u64));
        let values_bytes = u64::try_from(max_values_bytes)
            .ok()
            .and_then(|bytes| bytes.checked_add(DICT_VALUE_PAD as u64));
        let total_bytes = entries_bytes
            .zip(values_bytes)
            .and_then(|(e, v)| e.checked_add(v));
        match total_bytes {
            Some(total) if total <= limit => {}
            Some(total) => {
                return Err(PageReadError::DictionaryTooLarge { size: total, limit });
            }
            None => {
                return Err(PageReadError::DictionaryTooLarge {
                    size: u64::MAX,
                    limit,
                });
            }
        }
        // Each entry has a 4-byte length prefix, so the concatenated string bytes cannot
        // exceed `src.len() - 4 * count`. Sizing once with `+ DICT_VALUE_PAD` avoids both
        // the `4 * entry_count` over-allocation and a second resize for slack padding.
        ensure_len(&mut self.values, max_values_bytes + DICT_VALUE_PAD, 0);
        ensure_len(&mut self.entries, capacity, [0, 0]);
        let mut src_pos = 0_usize;
        let mut dst_pos = 0_usize;
        let mut len_max = 0_u32;
        for entry in &mut self.entries[..count] {
            let (len_u32, data_start, data_end) = next_plain_value(src, src_pos)
                .map_err(|ByteArrayTruncated| truncated_byte_arrays(entry_count, values_size))?;
            let len = len_u32 as usize;
            if len > max_values_bytes - dst_pos {
                // More string bytes than `src.len() - 4 * count` means the remaining
                // entries cannot even fit their 4-byte length prefixes in `src`.
                return Err(truncated_byte_arrays(entry_count, values_size));
            }
            copy_bytes_slack(src, data_start, &mut self.values, dst_pos, len);
            *entry = [dst_pos as u32, len_u32];
            len_max = len_max.max(len_u32);
            src_pos = data_end;
            dst_pos += len;
        }

        if validate_utf8
            && !validate_utf8_dict_entries(&self.values[..dst_pos], &self.entries[..count])
        {
            return Err(PageReadError::InvalidUtf8);
        }
        check_values_read(src_pos as u64, src, entry_count)?;

        self.values[dst_pos..dst_pos + DICT_VALUE_PAD].fill(0);
        self.values_len = dst_pos + DICT_VALUE_PAD;
        self.entries[count..capacity].fill([0, 0]);

        if (len_max as usize) <= SHORT_DICT_SLOT_SIZE && count <= SHORT_DICT_MAX_ENTRIES {
            ensure_len(
                &mut self.short_slots,
                capacity,
                [0_u8; SHORT_DICT_SLOT_SIZE],
            );
            ensure_len(&mut self.short_lens, capacity, 0);
            for (index, &[entry_start, len]) in self.entries[..count].iter().enumerate() {
                let len_usize = len as usize;
                let start = entry_start as usize;
                let mut slot = [0_u8; SHORT_DICT_SLOT_SIZE];
                slot[..len_usize].copy_from_slice(&self.values[start..start + len_usize]);
                self.short_slots[index] = slot;
                self.short_lens[index] = u8::try_from(len).unwrap_or(0);
            }
            self.short_slots[count..capacity].fill([0_u8; SHORT_DICT_SLOT_SIZE]);
            self.short_lens[count..capacity].fill(0);
            self.has_short_slots = true;
        }

        self.entry_count = entry_count;
        Ok(())
    }

    /// Bytes allocated for the entries' values.
    #[cfg(test)]
    pub(in crate::column) fn values_capacity(&self) -> usize {
        self.values.capacity()
    }

    /// Gathers the strings at validated `indices` into `output`, from the short slots when
    /// the dictionary has them.
    fn gather_byte_arrays(
        &self,
        indices: &[u32],
        output: ByteArrayOutput<'_>,
    ) -> ByteArrayGatherResult {
        let capacity = self.entry_capacity();
        if self.has_short_slots {
            gather_byte_arrays_short_slots(
                &self.short_slots[..capacity],
                &self.short_lens[..capacity],
                indices,
                output,
            )
        } else {
            gather_byte_arrays(
                &self.values[..self.values_len],
                &self.entries[..capacity],
                indices,
                output,
            )
        }
    }

    /// Repeats the string at validated `index` once per entry of `output.offsets`.
    fn gather_byte_arrays_repeated(
        &self,
        index: u32,
        output: ByteArrayOutput<'_>,
    ) -> ByteArrayGatherResult {
        let capacity = self.entry_capacity();
        let slot_idx = (index as usize) & (capacity - 1);
        let [start, len] = self.entries[slot_idx];
        let entry = &self.values[start as usize..(start + len) as usize];
        fill_repeated_byte_array(entry, output)
    }

    /// Byte length of the `BYTE_ARRAY` entry at validated `index`.
    #[inline]
    fn byte_array_entry_len(&self, index: u32) -> u32 {
        let capacity = self.entry_capacity();
        let slot_idx = (index as usize) & (capacity - 1);
        self.entries[slot_idx][1]
    }

    /// Total byte length of the `BYTE_ARRAY` entries at validated `indices`.
    #[cold]
    fn sum_byte_array_entry_lens(&self, indices: &[u32]) -> u64 {
        let capacity = self.entry_capacity();
        let mask = capacity - 1;
        let entries = &self.entries[..capacity];
        let mut total = 0_u64;
        for &idx in indices {
            total += u64::from(entries[(idx as usize) & mask][1]);
        }
        total
    }
}

/// What decoded dictionary indices are written out as: the fixed-width values they index
/// (of any width), or the indices themselves as narrow unsigned codes (`1 | 2 | 4` bytes).
trait DenseEmit {
    /// Bytes each row takes in the output. A constant for every emitter but
    /// [`FixedGatherWidth`].
    fn width(&self) -> usize;
    fn emit_repeated(&self, value: u32, dst: &mut [u8]);
    fn emit_values(&self, indices: &[u32], dst: &mut [u8]);
    /// Spreads `indices` (length = valid count in `row_count`, at most
    /// [`INDEX_BLOCK_LEN`]) into `dst` according to `validity`, staging in
    /// `dense_staging` where that avoids gathering dictionary values for null rows.
    fn spread_indices(
        &self,
        indices: &[u32],
        validity: &[u8],
        bit_offset: usize,
        dst: &mut [u8],
        row_count: usize,
        dense_staging: &mut Vec<u8>,
    );
}

/// Emits the `W`-byte values of a power-of-two fixed-width dictionary.
struct FixedGather<'a, const W: usize>(&'a [u8]);

impl<const W: usize> DenseEmit for FixedGather<'_, W> {
    fn width(&self) -> usize {
        W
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
        dense_staging: &mut Vec<u8>,
    ) {
        const { assert!(INDEX_BLOCK_LEN * W <= DENSE_BLOCK_SIZE) };
        let dense = &mut ensure_dense_staging(dense_staging, DENSE_BLOCK_SIZE)[..indices.len() * W];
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
    mask: usize,
}

impl<'a> FixedGatherWidth<'a> {
    /// Builds a run-time-width gather emitter, validating the power-of-two dictionary
    /// entry count once so per-run / per-block gather kernels avoid `%` and `/`.
    ///
    /// An empty dictionary (permitted when every row in the page is null) gets `mask = 0`;
    /// the RLE decoder rejects any index lookup against `dict_len = 0` before emitting.
    fn new(dictionary: &'a [u8], width: usize) -> Self {
        assert_ne!(width, 0);
        let mask = if dictionary.is_empty() {
            0
        } else {
            power_of_two_entry_count(dictionary, width) - 1
        };
        Self {
            dictionary,
            width,
            mask,
        }
    }
}

impl DenseEmit for FixedGatherWidth<'_> {
    fn width(&self) -> usize {
        self.width
    }
    fn emit_repeated(&self, value: u32, dst: &mut [u8]) {
        fill_fixed_width(self.dictionary, self.width, self.mask, value, dst);
    }
    fn emit_values(&self, indices: &[u32], dst: &mut [u8]) {
        gather_fixed_width(self.dictionary, self.width, self.mask, indices, dst);
    }
    fn spread_indices(
        &self,
        indices: &[u32],
        validity: &[u8],
        bit_offset: usize,
        dst: &mut [u8],
        row_count: usize,
        _dense_staging: &mut Vec<u8>,
    ) {
        spread_gather_fixed_width(self, indices, validity, bit_offset, dst, row_count);
    }
}

/// Emits the indices themselves as `W`-byte unsigned codes.
struct Codes<const W: usize>;

impl<const W: usize> DenseEmit for Codes<W> {
    fn width(&self) -> usize {
        W
    }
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
        _dense_staging: &mut Vec<u8>,
    ) {
        spread_codes::<W>(indices, validity, bit_offset, dst, row_count);
    }
}

/// Decodes `count` dense dictionary indices from `rle` via `emit`, reusing `index_buf`.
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
pub(in crate::column) fn decode_indices_into(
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

/// Reader-owned dictionary and scratch buffers borrowed for one dictionary decode step.
pub(in crate::column) struct DictStepBuffers<'a> {
    pub(in crate::column) dictionary: &'a DictionaryBuffer,
    pub(in crate::column) index_buf: &'a mut Option<Box<IndexBuf>>,
    pub(in crate::column) dense_staging: &'a mut Vec<u8>,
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
pub(in crate::column) fn decode_dictionary_step(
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
                dict_len: buffers.dictionary.entry_count,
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
            decode_byte_array_slots(slot_validity, target, false, |dense| {
                decode_dict_byte_arrays(rle, indices, buffers.dictionary, dense, buffers.index_buf)
            })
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
    let active_size = dictionary.entry_capacity() * value_width.bytes_usize();
    let values = &dictionary.values[..active_size];
    match value_width.bytes() {
        // Float16 and 2-byte `FIXED_LEN_BYTE_ARRAY`.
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
    code_width: CodeWidth,
    slot_validity: SlotValidity<'_>,
    dst: &mut [u8],
    row_count: usize,
) -> Result<(), PageReadError> {
    match code_width {
        CodeWidth::One => decode_dict_emit(ctx, slot_validity, dst, row_count, &Codes::<1>),
        CodeWidth::Two => decode_dict_emit(ctx, slot_validity, dst, row_count, &Codes::<2>),
        CodeWidth::Four => decode_dict_emit(ctx, slot_validity, dst, row_count, &Codes::<4>),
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
    let dict_len = dictionary.entry_count;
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
            return DenseByteArrays::new(
                ByteArrayDecoded {
                    value_count: done,
                    src_consumed: 0,
                    dst_written: bytes_written,
                    next_value_size: Some(next_value_size),
                },
                || Ok(chunk_remaining_bytes),
            );
        }
        dst_values = &mut dst_values[gathered.dst_written as usize..];
        dst_offsets = &mut dst_offsets[gathered.count as usize * 4..];
    }

    Ok(DenseByteArrays {
        count: done,
        bytes_written,
        output_full_needed: None,
        next_value_size: None,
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

/// Gathers the `width`-byte entries of a power-of-two `dict` (pre-validated `mask =
/// entry_count - 1`) at validated `indices` into `dst`: the counterpart of
/// [`gather_fixed`] for a width known only at run time.
///
/// # Panics
///
/// Panics if `dst.len() != indices.len() * width`.
fn gather_fixed_width(dict: &[u8], width: usize, mask: usize, indices: &[u32], dst: &mut [u8]) {
    debug_assert_ne!(width, 0);
    debug_assert!(dict.is_empty() || (mask + 1).is_power_of_two());
    debug_assert!(dict.is_empty() || dict.len() == (mask + 1) * width);
    assert_eq!(dst.len(), indices.len() * width);
    gather_entries(dict, width, mask, indices, dst);
}

/// Fills `dst` with repeated copies of `pattern` by exponential doubling (`copy_within`),
/// so a fill is a few large copies however narrow `pattern` is.
#[inline]
fn fill_repeated_bytes(dst: &mut [u8], pattern: &[u8]) {
    let len = pattern.len();
    debug_assert_ne!(len, 0);
    debug_assert!(dst.len().is_multiple_of(len));
    if dst.is_empty() {
        return;
    }
    dst[..len].copy_from_slice(pattern);
    let mut filled = len;
    // Bounded: `filled` at least doubles every pass, up to `dst.len()`.
    while filled < dst.len() {
        let count = filled.min(dst.len() - filled);
        dst.copy_within(..count, filled);
        filled += count;
    }
}

/// Fills `dst` with copies of the `width`-byte entry of a power-of-two `dict`
/// (pre-validated `mask = entry_count - 1`) at `index`: the counterpart of [`fill_fixed`]
/// for a width known only at run time.
fn fill_fixed_width(dict: &[u8], width: usize, mask: usize, index: u32, dst: &mut [u8]) {
    debug_assert_ne!(width, 0);
    debug_assert!(dict.is_empty() || (mask + 1).is_power_of_two());
    debug_assert!(dict.is_empty() || dict.len() == (mask + 1) * width);
    debug_assert!(dst.len().is_multiple_of(width));
    if dst.is_empty() {
        return;
    }
    let start = (index as usize & mask) * width;
    fill_repeated_bytes(dst, &dict[start..start + width]);
}

/// Gathers the `width`-byte entries of `gather`'s power-of-two dictionary at validated
/// `indices` into the rows of `dst` whose bit in `validity` (from `bit_offset`) is `1`,
/// one gather per run of valid rows. `dst` holds `row_count` rows, and `indices` one
/// index per valid row. Null rows' bytes are unspecified.
///
/// Unlike [`spread_values`] after [`gather_fixed`], this needs no staging buffer for the
/// dense values, whose size a run-time width does not bound.
///
/// # Panics
///
/// Panics if `dst.len() != row_count * gather.width` or if `validity` is shorter than the
/// rows.
fn spread_gather_fixed_width(
    gather: &FixedGatherWidth<'_>,
    indices: &[u32],
    validity: &[u8],
    bit_offset: usize,
    dst: &mut [u8],
    row_count: usize,
) {
    let width = gather.width;
    debug_assert_ne!(width, 0);
    debug_assert!(gather.dictionary.is_empty() || (gather.mask + 1).is_power_of_two());
    debug_assert!(
        gather.dictionary.is_empty() || gather.dictionary.len() == (gather.mask + 1) * width
    );
    assert_eq!(dst.len(), row_count * width);
    assert!((bit_offset + row_count).div_ceil(8) <= validity.len());
    let valid_count = for_each_set_run(validity, bit_offset, row_count, |dense, row, count| {
        gather_entries(
            gather.dictionary,
            width,
            gather.mask,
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
/// Callers must validate `output` via `byte_array_output_value_count`, pass a non-empty
/// power-of-two `dict_entries`, and size `output.offsets` to `indices.len() * 4`.
#[must_use]
#[inline(never)]
fn gather_byte_arrays(
    dict_values: &[u8],
    dict_entries: &[[u32; 2]],
    indices: &[u32],
    output: ByteArrayOutput<'_>,
) -> ByteArrayGatherResult {
    debug_assert!(dict_entries.len().is_power_of_two());
    debug_assert_eq!(byte_array_output_value_count(&output), indices.len());
    let Some(mask) = dict_entries.len().checked_sub(1) else {
        return ByteArrayGatherResult {
            count: 0,
            dst_written: 0,
            next_value_size: None,
        };
    };

    let ByteArrayOutput {
        values: dst_values,
        offsets: dst_offsets,
        base_offset,
    } = output;
    let row_count = indices.len();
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

/// Repeats the single `entry` byte slice once per offset slot in `output`, filling
/// `output.values` by exponential doubling (`copy_within`, matching [`fill_fixed_width`])
/// and `output.offsets` in 8-lane blocks, stopping cleanly if `output.values` fills up.
///
/// Callers must validate `output` via `byte_array_output_value_count`.
#[must_use]
#[inline(never)]
fn fill_repeated_byte_array(entry: &[u8], output: ByteArrayOutput<'_>) -> ByteArrayGatherResult {
    debug_assert_eq!(
        byte_array_output_value_count(&output),
        output.offsets.len() / 4
    );
    let count = output.offsets.len() / 4;

    let ByteArrayOutput {
        values: dst_values,
        offsets: dst_offsets,
        base_offset,
    } = output;
    let (offset_chunks, _) = dst_offsets.as_chunks_mut::<4>();
    let len = entry.len();
    let len_u32 = u32::try_from(len).unwrap_or(u32::MAX);
    if len == 0 {
        offset_chunks.fill(base_offset.to_le_bytes());
        return ByteArrayGatherResult {
            count: count as u32,
            dst_written: 0,
            next_value_size: None,
        };
    }

    let fit = (dst_values.len() / len).min(count);
    let total_bytes = fit * len;
    if fit > 0 {
        fill_repeated_bytes(&mut dst_values[..total_bytes], entry);

        let mut cur = base_offset;
        let (groups, tail) = offset_chunks[..fit].as_chunks_mut::<8>();
        for group in groups {
            *group = std::array::from_fn(|lane| {
                let n = u32::try_from(lane + 1).unwrap_or(0);
                (cur + n * len_u32).to_le_bytes()
            });
            cur += 8 * len_u32;
        }
        for off_slot in tail {
            cur += len_u32;
            *off_slot = cur.to_le_bytes();
        }
    }

    ByteArrayGatherResult {
        count: fit as u32,
        dst_written: total_bytes as u32,
        next_value_size: (fit < count).then_some(len_u32),
    }
}

/// Gathers `BYTE_ARRAY` strings for validated `indices` from power-of-two fixed 32-byte
/// slots (`short_slots`) and lengths (`short_lens`, each `<= 32`) into `output`,
/// eliminating the `[start, len]` indirection and per-entry length branch of
/// [`gather_byte_arrays`].
///
/// Callers must validate `output` via `byte_array_output_value_count`, pass matching
/// non-empty power-of-two `short_slots` and `short_lens`, and size `output.offsets` to
/// `indices.len() * 4`.
#[must_use]
#[inline(never)]
fn gather_byte_arrays_short_slots(
    short_slots: &[[u8; SHORT_DICT_SLOT_SIZE]],
    short_lens: &[u8],
    indices: &[u32],
    output: ByteArrayOutput<'_>,
) -> ByteArrayGatherResult {
    debug_assert!(short_slots.len().is_power_of_two());
    debug_assert_eq!(short_slots.len(), short_lens.len());
    debug_assert_eq!(byte_array_output_value_count(&output), indices.len());
    let Some(mask) = short_slots.len().min(short_lens.len()).checked_sub(1) else {
        return ByteArrayGatherResult {
            count: 0,
            dst_written: 0,
            next_value_size: None,
        };
    };

    let ByteArrayOutput {
        values: dst_values,
        offsets: dst_offsets,
        base_offset,
    } = output;
    let row_count = indices.len();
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
        let mask = power_of_two_entry_count(&dict, width) - 1;
        let gathered_expected: Vec<u8> = indices
            .iter()
            .flat_map(|&index| entry(&dict, width, index).to_vec())
            .collect();
        let mut gathered = vec![0_u8; indices.len() * width];
        gather_fixed_width(&dict, width, mask, indices, &mut gathered);
        assert_eq!(gathered, gathered_expected, "gather, width {width}");

        for rows in [0, 1, 2, 3, 9, 100] {
            let mut filled = vec![0_u8; rows * width];
            fill_fixed_width(&dict, width, mask, 5, &mut filled);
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
        let gather = FixedGatherWidth::new(&dict, width);
        spread_gather_fixed_width(
            &gather,
            &valid_indices,
            validity,
            bit_offset,
            &mut spread,
            row_count,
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
        let rep = fill_repeated_byte_array(
            b"alpha",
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

    #[test]
    fn width_two_dict_slots_round_trip_dense_nullable_and_empty_all_null() {
        let mut dict_buf = DictionaryBuffer::default();
        let entries: [[u8; 2]; 4] = [[0x01, 0x3C], [0x00, 0x40], [0xFF, 0x7B], [0x42, 0xC0]];
        dict_buf
            .load_fixed(4, 2, u64::MAX, |raw| {
                for (slot, entry_bytes) in raw.as_chunks_mut::<2>().0.iter_mut().zip(entries) {
                    *slot = entry_bytes;
                }
                Ok::<(), ()>(())
            })
            .unwrap()
            .unwrap();

        // 2-bit RLE stream:
        // - bit-packed group of 8 values: [0, 1, 2, 3, 3, 2, 1, 0]
        // - repeated run of 4 copies of index 2
        let packed_0: u8 = (1 << 2) | (2 << 4) | (3 << 6);
        let packed_1: u8 = 3 | (2 << 2) | (1 << 4);
        let rle_data = [(1_u8 << 1) | 1, packed_0, packed_1, 4_u8 << 1, 2_u8];
        let expected_indices = [0_usize, 1, 2, 3, 3, 2, 1, 0, 2, 2, 2, 2];
        let width_two = ValueWidth::new(2).unwrap();

        // Dense (`AllValid`): allocates 2 KiB-aligned `index_buf`, leaves `dense_staging` empty.
        let mut index_buf = None;
        let mut dense_staging = Vec::new();
        let mut dense_rle = IntRleDecoder::new(2).unwrap();
        let mut dense_dst = vec![0xAA_u8; expected_indices.len() * 2];
        let mut dense_ctx = DictDecodeCtx {
            rle: &mut dense_rle,
            rle_data: &rle_data,
            dict_len: dict_buf.entry_count,
            index_buf: &mut index_buf,
            dense_staging: &mut dense_staging,
        };
        decode_dict_fixed_slots(
            &mut dense_ctx,
            &dict_buf,
            width_two,
            SlotValidity::AllValid,
            &mut dense_dst,
            expected_indices.len(),
        )
        .unwrap();
        let index_ptr = std::ptr::from_ref(index_buf.as_deref().unwrap()) as usize;
        assert_eq!(index_ptr % 2048, 0);
        assert_eq!(dense_staging.len(), 0);
        for (row, &idx) in expected_indices.iter().enumerate() {
            assert_eq!(&dense_dst[row * 2..row * 2 + 2], &entries[idx], "row {row}");
        }

        // Nullable (`Mixed`): 16 rows with 12 valid. Reuses `index_buf` and grows `dense_staging`.
        let validity = [0b1110_1101_u8, 0b1101_1110_u8];
        let valid_count = count_ones_bits(&validity, 0, 16);
        assert_eq!(valid_count as usize, expected_indices.len());
        let window = BitMaskSlice {
            bytes: &validity,
            bit_offset: 0,
            ones_count: valid_count,
        };
        let mut mixed_dst = vec![0xAA_u8; 16 * 2];
        let mut mixed_rle = IntRleDecoder::new(2).unwrap();
        let mut mixed_ctx = DictDecodeCtx {
            rle: &mut mixed_rle,
            rle_data: &rle_data,
            dict_len: dict_buf.entry_count,
            index_buf: &mut index_buf,
            dense_staging: &mut dense_staging,
        };
        decode_dict_fixed_slots(
            &mut mixed_ctx,
            &dict_buf,
            width_two,
            SlotValidity::Mixed(window),
            &mut mixed_dst,
            16,
        )
        .unwrap();
        assert_eq!(
            std::ptr::from_ref(index_buf.as_deref().unwrap()) as usize,
            index_ptr
        );
        assert_eq!(dense_staging.len(), DENSE_BLOCK_SIZE);
        let staging_ptr = dense_staging.as_ptr();
        let mut mixed_rle_2 = IntRleDecoder::new(2).unwrap();
        let mut mixed_ctx_2 = DictDecodeCtx {
            rle: &mut mixed_rle_2,
            rle_data: &rle_data,
            dict_len: dict_buf.entry_count,
            index_buf: &mut index_buf,
            dense_staging: &mut dense_staging,
        };
        decode_dict_fixed_slots(
            &mut mixed_ctx_2,
            &dict_buf,
            width_two,
            SlotValidity::Mixed(window),
            &mut mixed_dst,
            16,
        )
        .unwrap();
        assert_eq!(dense_staging.as_ptr(), staging_ptr);
        let mut dense_i = 0_usize;
        for (row, got) in mixed_dst.as_chunks::<2>().0.iter().enumerate() {
            if (validity[row >> 3] >> (row & 7)) & 1 != 0 {
                assert_eq!(*got, entries[expected_indices[dense_i]], "mixed row {row}");
                dense_i += 1;
            }
        }
        assert_eq!(dense_i, expected_indices.len());
    }

    #[test]
    fn all_null_dict_step_does_not_allocate_staging_buffers() {
        let mut index_buf = None;
        let mut dense_staging = Vec::new();
        for width in [2_u32, 3_u32] {
            let mut empty_dict = DictionaryBuffer::default();
            empty_dict
                .load_fixed(0, width, u64::MAX, |dst| {
                    assert_eq!(dst, []);
                    Ok::<(), ()>(())
                })
                .unwrap()
                .unwrap();
            let mut null_rle = IntRleDecoder::new(1).unwrap();
            let mut dst = vec![0_u8; 8 * width as usize];
            let mut ctx = DictDecodeCtx {
                rle: &mut null_rle,
                rle_data: &[],
                dict_len: empty_dict.entry_count,
                index_buf: &mut index_buf,
                dense_staging: &mut dense_staging,
            };
            decode_dict_fixed_slots(
                &mut ctx,
                &empty_dict,
                ValueWidth::new(width).unwrap(),
                SlotValidity::AllNull,
                &mut dst,
                8,
            )
            .unwrap();
        }
        assert!(index_buf.is_none());
        assert_eq!(dense_staging.len(), 0);
    }

    fn encode_plain_dict(strings: &[&[u8]]) -> Vec<u8> {
        let mut out = Vec::new();
        for s in strings {
            out.extend_from_slice(&u32::try_from(s.len()).unwrap().to_le_bytes());
            out.extend_from_slice(s);
        }
        out
    }

    #[test]
    fn dictionary_buffer_high_water_reuse_across_byte_array_and_empty_loads() {
        let mut buf = DictionaryBuffer::default();

        // Empty loads allocate nothing.
        buf.load_fixed(0, 1024, u64::MAX, |raw| {
            assert_eq!(raw.len(), 0);
            Ok::<(), ()>(())
        })
        .unwrap()
        .unwrap();
        assert_eq!(buf.values_capacity(), 0);
        buf.load_byte_arrays(&[], 0, true, u64::MAX).unwrap();
        assert_eq!(
            (
                buf.values_capacity(),
                buf.entries.capacity(),
                buf.short_slots.capacity(),
                buf.has_short_slots,
            ),
            (0, 0, 0, false)
        );

        // Load 6 short strings (power-of-two capacity 8).
        let six = encode_plain_dict(&[b"one", b"two", b"three", b"four", b"five", b"six"]);
        buf.load_byte_arrays(&six, 6, true, u64::MAX).unwrap();
        let values_ptr = buf.values.as_ptr();
        let high_water = (buf.values.len(), buf.entries.len(), buf.short_slots.len());
        assert_eq!(
            (
                buf.entry_count,
                buf.has_short_slots,
                high_water.1,
                high_water.2
            ),
            (6, true, 8, 8)
        );

        // Load 3 smaller short strings: reuses allocations and keeps high-water lengths.
        let three = encode_plain_dict(&[b"a", b"bb", b"ccc"]);
        buf.load_byte_arrays(&three, 3, true, u64::MAX).unwrap();
        assert_eq!(buf.values.as_ptr(), values_ptr);
        assert_eq!(
            (buf.values.len(), buf.entries.len(), buf.short_slots.len()),
            high_water
        );
        assert_eq!(
            (
                buf.entry_count,
                buf.has_short_slots,
                buf.entries[3],
                buf.short_lens[3]
            ),
            (3, true, [0, 0], 0)
        );

        let mut dst_values = vec![0_u8; 32];
        let mut dst_offsets = vec![0_u8; 3 * 4];
        let res = buf.gather_byte_arrays(
            &[2, 0, 1],
            ByteArrayOutput {
                values: &mut dst_values,
                offsets: &mut dst_offsets,
                base_offset: 0,
            },
        );
        assert_eq!(
            (res.count, &dst_values[..res.dst_written as usize]),
            (3, b"cccabb".as_slice())
        );

        // Load a >32-byte entry: disables `has_short_slots` while keeping backing storage.
        let long_str = [b'L'; 40];
        let with_long = encode_plain_dict(&[b"hi", &long_str]);
        buf.load_byte_arrays(&with_long, 2, true, u64::MAX).unwrap();
        assert_eq!(
            (buf.entry_count, buf.has_short_slots, buf.short_slots.len()),
            (2, false, high_water.2)
        );
        let mut long_dst = vec![0_u8; 64];
        let mut long_offs = vec![0_u8; 2 * 4];
        let long_res = buf.gather_byte_arrays(
            &[1, 0],
            ByteArrayOutput {
                values: &mut long_dst,
                offsets: &mut long_offs,
                base_offset: 0,
            },
        );
        assert_eq!(
            (long_res.count, &long_dst[..40], &long_dst[40..42]),
            (2, long_str.as_slice(), b"hi".as_slice())
        );
    }

    #[test]
    fn dictionary_buffer_reuses_high_water_for_fixed_and_clears_on_errors() {
        let mut buf = DictionaryBuffer::default();
        let long_str = [b'L'; 40];
        buf.load_byte_arrays(&encode_plain_dict(&[b"hi", &long_str]), 2, true, u64::MAX)
            .unwrap();
        let fixed_hw = buf.values.len();

        // Reuse the larger byte-array buffer for a 3-entry fixed-width dictionary.
        buf.load_fixed(3, 4, u64::MAX, |raw| {
            assert_eq!(raw.len(), 12);
            raw[0..4].copy_from_slice(&10_u32.to_le_bytes());
            raw[4..8].copy_from_slice(&20_u32.to_le_bytes());
            raw[8..12].copy_from_slice(&30_u32.to_le_bytes());
            Ok::<(), ()>(())
        })
        .unwrap()
        .unwrap();
        assert_eq!((buf.values.len(), buf.has_short_slots), (fixed_hw, false));
        assert_eq!(&buf.values[12..16], &[0, 0, 0, 0]);

        let mut index_buf = None;
        let mut dense_staging = Vec::new();
        let mut rle = IntRleDecoder::new(2).unwrap();
        let mut fixed_out = [0_u8; 16];
        let mut ctx = DictDecodeCtx {
            rle: &mut rle,
            rle_data: &[4_u8 << 1, 2_u8],
            dict_len: buf.entry_count,
            index_buf: &mut index_buf,
            dense_staging: &mut dense_staging,
        };
        decode_dict_fixed_slots(
            &mut ctx,
            &buf,
            ValueWidth::new(4).unwrap(),
            SlotValidity::AllValid,
            &mut fixed_out,
            4,
        )
        .unwrap();
        for chunk in fixed_out.as_chunks::<4>().0 {
            assert_eq!(u32::from_le_bytes(*chunk), 30);
        }

        // Failed loads (empty trailing, invalid UTF-8, truncated, trailing bytes) reset `entry_count`.
        assert_eq!(
            buf.load_byte_arrays(&[0xAA], 0, false, u64::MAX),
            Err(PageReadError::ValuesSize {
                values: 0,
                expected: 0,
                found: 1,
            })
        );
        let bad_utf8 = encode_plain_dict(&[b"ok", &[0xC2], &[0xA2]]);
        assert_eq!(
            buf.load_byte_arrays(&bad_utf8, 3, true, u64::MAX),
            Err(PageReadError::InvalidUtf8)
        );
        assert_eq!(buf.entry_count, 0);

        let mut truncated = 6_u32.to_le_bytes().to_vec();
        truncated.extend_from_slice(b"abcdef");
        assert_eq!(
            buf.load_byte_arrays(&truncated, 2, false, u64::MAX),
            Err(PageReadError::ValuesSize {
                values: 2,
                expected: 11,
                found: 10,
            })
        );
        assert_eq!(buf.entry_count, 0);

        let mut trailing = encode_plain_dict(&[b"x"]);
        trailing.push(0xFF);
        assert_eq!(
            buf.load_byte_arrays(&trailing, 1, false, u64::MAX),
            Err(PageReadError::ValuesSize {
                values: 1,
                expected: 5,
                found: 6,
            })
        );
        assert_eq!(buf.entry_count, 0);
    }

    fn verify_repeated_gather_cases(buf: &DictionaryBuffer) {
        let run = |index, values: &mut [u8], offsets: &mut [u8], base_offset| {
            buf.gather_byte_arrays_repeated(
                index,
                ByteArrayOutput {
                    values,
                    offsets,
                    base_offset,
                },
            )
        };
        // `len == 0` with empty `values` buffer and > 8 rows.
        let mut empty_offsets = vec![0_u8; 11 * 4];
        assert_eq!(
            run(0, &mut [], &mut empty_offsets, 23),
            ByteArrayGatherResult {
                count: 11,
                dst_written: 0,
                next_value_size: None,
            }
        );
        for slot in empty_offsets.as_chunks::<4>().0 {
            assert_eq!(u32::from_le_bytes(*slot), 23);
        }

        // `fit == 0` (`dst_values` smaller than entry length "alpha" = 5).
        let (mut tiny_values, mut tiny_offsets) = ([0xAA_u8; 4], [0xBB_u8; 5 * 4]);
        assert_eq!(
            run(1, &mut tiny_values, &mut tiny_offsets, 10),
            ByteArrayGatherResult {
                count: 0,
                dst_written: 0,
                next_value_size: Some(5),
            }
        );

        // `fit == 1` with `OutputFull`.
        let (mut one_values, mut one_offsets) = ([0_u8; 7], [0_u8; 4 * 4]);
        assert_eq!(
            run(1, &mut one_values, &mut one_offsets, 10),
            ByteArrayGatherResult {
                count: 1,
                dst_written: 5,
                next_value_size: Some(5),
            }
        );
        assert_eq!(&one_values[..5], b"alpha");
        assert_eq!(
            u32::from_le_bytes(one_offsets[0..4].try_into().unwrap()),
            15
        );

        // `fit > 8` full fill (19 copies) and partial fill (11 of 19 copies).
        let (mut many_values, mut many_offsets) = (vec![0_u8; 19 * 5], vec![0_u8; 19 * 4]);
        assert_eq!(
            run(1, &mut many_values, &mut many_offsets, 17),
            ByteArrayGatherResult {
                count: 19,
                dst_written: 95,
                next_value_size: None,
            }
        );
        assert_eq!(many_values, b"alpha".repeat(19));
        for (i, slot) in many_offsets.as_chunks::<4>().0.iter().enumerate() {
            assert_eq!(u32::from_le_bytes(*slot), 17 + (i as u32 + 1) * 5);
        }

        let (mut part_values, mut part_offsets) = (vec![0_u8; 11 * 5 + 3], vec![0_u8; 19 * 4]);
        assert_eq!(
            run(1, &mut part_values, &mut part_offsets, 17),
            ByteArrayGatherResult {
                count: 11,
                dst_written: 55,
                next_value_size: Some(5),
            }
        );
        assert_eq!(&part_values[..55], b"alpha".repeat(11).as_slice());
        for (i, slot) in part_offsets.as_chunks::<4>().0[..11].iter().enumerate() {
            assert_eq!(u32::from_le_bytes(*slot), 17 + (i as u32 + 1) * 5);
        }
    }

    #[test]
    fn gather_byte_arrays_repeated_edges_and_short_slots_vs_general() {
        let mut short_buf = DictionaryBuffer::default();
        short_buf
            .load_byte_arrays(
                &encode_plain_dict(&[b"", b"alpha", b"xy"]),
                3,
                true,
                u64::MAX,
            )
            .unwrap();
        assert!(short_buf.has_short_slots);

        let long_str = [b'z'; 40];
        let mut long_buf = DictionaryBuffer::default();
        long_buf
            .load_byte_arrays(
                &encode_plain_dict(&[b"", b"alpha", &long_str]),
                3,
                true,
                u64::MAX,
            )
            .unwrap();
        assert!(!long_buf.has_short_slots);

        verify_repeated_gather_cases(&short_buf);
        verify_repeated_gather_cases(&long_buf);
    }

    #[test]
    fn load_fixed_is_atomic_on_error_and_enforces_size_bounds() {
        let mut buf = DictionaryBuffer::default();
        buf.load_fixed(3, 4, 1024, |dst| {
            dst.fill(0xAA);
            Ok::<(), &str>(())
        })
        .unwrap()
        .unwrap();
        assert_eq!(buf.entry_count, 3);

        // Closure error leaves `entry_count == 0`.
        let err = buf
            .load_fixed(2, 4, 1024, |dst| {
                dst.fill(0xBB);
                Err::<(), &str>("decode failed")
            })
            .unwrap();
        assert_eq!(err, Err("decode failed"));
        assert_eq!(buf.entry_count, 0);

        // Amplification cap: `FLBA(1) -> Decimal256` (32 B/entry) rounded to 128 entries
        // needs 4096 bytes, which exceeds `dictionary_size_max(64) = 320`.
        let mut fresh = DictionaryBuffer::default();
        let limit = dictionary_size_max(64);
        assert_eq!(
            fresh.load_fixed(65, 32, limit, |_| Ok::<(), ()>(())),
            Err(PageReadError::DictionaryTooLarge {
                size: 128 * 32,
                limit,
            })
        );
        assert_eq!(fresh.entry_count, 0);
        assert_eq!(fresh.values_capacity(), 0);

        // Overflow in `entry_capacity * value_size` returns `DictionaryTooLarge` without
        // allocating or panicking.
        assert_eq!(
            fresh.load_fixed(u32::MAX, u32::MAX, u64::MAX, |_| Ok::<(), ()>(())),
            Err(PageReadError::DictionaryTooLarge {
                size: if usize::BITS == 32 {
                    u64::MAX
                } else {
                    (1_u64 << 32) * u64::from(u32::MAX)
                },
                limit: isize::MAX as u64,
            })
        );
        assert_eq!(fresh.values_capacity(), 0);
    }

    #[test]
    fn load_byte_arrays_guards_short_input_and_size_bounds_before_allocating() {
        let mut buf = DictionaryBuffer::default();
        // Huge `entry_count` against tiny `src`: rejected before allocating `self.entries`.
        assert_eq!(
            buf.load_byte_arrays(&[0_u8; 4], 1_000_000, false, u64::MAX),
            Err(PageReadError::ValuesSize {
                values: 1_000_000,
                expected: 5,
                found: 4,
            })
        );
        assert_eq!(buf.entries.capacity(), 0);
        assert_eq!(buf.values_capacity(), 0);

        // `count * 4` overflow on 32-bit or huge `entry_count`: also rejected without allocating.
        assert_eq!(
            buf.load_byte_arrays(&[], u32::MAX, false, u64::MAX),
            Err(PageReadError::ValuesSize {
                values: u32::MAX,
                expected: 1,
                found: 0,
            })
        );
        assert_eq!(buf.entries.capacity(), 0);

        // Decoded storage exceeding `max_bytes` is rejected before allocating.
        let src = encode_plain_dict(&[b"", b"", b"", b"", b""]);
        assert_eq!(
            buf.load_byte_arrays(&src, 5, false, 64),
            Err(PageReadError::DictionaryTooLarge {
                size: 8 * 8 + DICT_VALUE_PAD as u64,
                limit: 64,
            })
        );
        assert_eq!(buf.entries.capacity(), 0);
        assert_eq!(buf.values_capacity(), 0);
    }
}
