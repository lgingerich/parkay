//! Decoding and compressed-domain predicate evaluation for Parquet `FRSE`
//! (`Encoding::Frse = 11`) `BYTE_ARRAY` pages.
//!
//! Wraps the `frse` crate's zero-copy [`frse::FrsePage`] view behind Parkay's Layer 2
//! boundary so higher layers never depend directly on `frse` wire internals.

use std::ops::{Bound, ControlFlow};
use std::sync::Arc;

use frse::{FrseError as WireFrseError, FrsePage, WholeDictView};

use crate::errors::FrseError;
use crate::primitives::{Bits, BitsMut, and_bits_word, bits_at};

/// Minimum number of rows requested in a single decode step to eagerly materialize and
/// cache a `WholeDictionary` page's dictionary across batches of the same page.
const WHOLE_DICT_CACHE_MIN_ROWS: u32 = 64;

/// View-table build status of a materialized [`CachedWholeDict`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum WholeDictViews {
    #[default]
    NotBuilt,
    Ready {
        has_outlined: bool,
    },
}

/// Explicit monotonic per-page lifecycle of [`CachedWholeDict`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum WholeDictState {
    #[default]
    Empty,
    Materialized {
        utf8_validated: bool,
        views: WholeDictViews,
    },
}

/// Per-page cached `WholeDictionary` state held inside [`FrseScratch`] so multi-batch
/// sequential scans (e.g., 8,192-row `DataFusion` batches over a 65,536-row FRSE page)
/// decode the embedded dictionary once per page instead of once per batch (or falling
/// back to scalar per-row `row_into` when `batch_rows < dict_count / 2`).
#[derive(Debug, Default)]
struct CachedWholeDict {
    /// Explicit lifecycle state, reset via [`FrseScratch::reset_page`] whenever a new FRSE
    /// page begins.
    state: WholeDictState,
    /// Flat decoded dictionary bytes wrapped in `Arc<Vec<u8>>` for zero-copy
    /// `ViewBuffer::owned` sharing across batches.
    data: Arc<Vec<u8>>,
    /// Cumulative byte offsets (`dict_count + 1`) into `data`.
    offsets: Vec<u32>,
    /// 16-byte German-string views with `buffer_id = 0` for every dictionary entry
    /// (populated lazily when `BinaryLayout::View` is requested).
    views: Vec<u128>,
}

impl CachedWholeDict {
    const fn is_populated(&self) -> bool {
        matches!(self.state, WholeDictState::Materialized { .. })
    }

    fn reset(&mut self) {
        self.state = WholeDictState::Empty;
        self.offsets.clear();
        self.views.clear();
    }

    fn trim(&mut self, data_cap_bytes: usize, staging_cap_bytes: usize) {
        self.reset();
        if let Some(vec) = Arc::get_mut(&mut self.data) {
            trim_vec_cap(vec, data_cap_bytes);
        } else if self.data.capacity() > data_cap_bytes.saturating_mul(2) {
            self.data = Arc::new(Vec::new());
        }
        trim_vec_cap(&mut self.offsets, staging_cap_bytes);
        trim_vec_cap(&mut self.views, staging_cap_bytes);
    }

    /// Materializes `wd`'s dictionary once if not already populated for the active page.
    fn ensure_populated(&mut self, wd: &WholeDictView<'_>) {
        if self.is_populated() {
            return;
        }
        // Reuse the `Arc<Vec<u8>>` allocation in place when no live `ViewBuffer` shares it;
        // otherwise allocate a fresh buffer so previous batches' Arrow arrays stay immutable.
        if let Some(vec) = Arc::get_mut(&mut self.data) {
            wd.materialize_dict(vec, &mut self.offsets);
        } else {
            let mut fresh = Vec::new();
            wd.materialize_dict(&mut fresh, &mut self.offsets);
            self.data = Arc::new(fresh);
        }
        self.views.clear();
        self.state = WholeDictState::Materialized {
            utf8_validated: false,
            views: WholeDictViews::NotBuilt,
        };
    }

    /// Ensures `self.data`, `self.offsets`, and `self.views` are populated for `wd`, and
    /// registers `self.data` via `resolve_dict_buf` when any dictionary entry is out-of-line,
    /// returning `(dict_views, buf_idx)`.
    fn prepare_views(
        &mut self,
        wd: &WholeDictView<'_>,
        mut resolve_dict_buf: impl FnMut(&Arc<Vec<u8>>, u32) -> Option<u32>,
    ) -> Result<(&[u128], u32), FrseError> {
        self.ensure_populated(wd);
        let has_outlined = match self.state {
            WholeDictState::Materialized {
                views: WholeDictViews::Ready { has_outlined },
                ..
            } => has_outlined,
            WholeDictState::Materialized { ref mut views, .. } => {
                let outlined =
                    build_dict_views(self.data.as_slice(), &self.offsets, &mut self.views)?;
                *views = WholeDictViews::Ready {
                    has_outlined: outlined,
                };
                outlined
            }
            WholeDictState::Empty => {
                debug_assert!(false, "ensure_populated transitions to Materialized");
                return Err(FrseError::CorruptBlock);
            }
        };
        let buf_idx = if has_outlined {
            let len = i32::try_from(self.data.len())
                .map_err(|_err| FrseError::CorruptBlock)?
                .cast_unsigned();
            let Some(idx) = resolve_dict_buf(&self.data, len) else {
                return Err(FrseError::CorruptBlock);
            };
            idx
        } else {
            0
        };
        Ok((&self.views, buf_idx))
    }
}

/// Builds 16-byte German-string views with `buffer_id = 0` for every entry in
/// `(data, offsets)`, returning `true` iff any entry has `len > 12`.
fn build_dict_views(
    data: &[u8],
    offsets: &[u32],
    out_views: &mut Vec<u128>,
) -> Result<bool, FrseError> {
    out_views.clear();
    if offsets.len() <= 1 {
        return Ok(false);
    }
    let dict_count = offsets.len() - 1;
    out_views.reserve(dict_count);
    let mut has_outlined = false;
    for i in 0..dict_count {
        let start = offsets[i] as usize;
        let end = offsets[i + 1] as usize;
        let Some(slice) = data.get(start..end) else {
            return Err(FrseError::CorruptBlock);
        };
        let len = slice.len();
        let len_u32 = i32::try_from(len)
            .map_err(|_err| FrseError::CorruptBlock)?
            .cast_unsigned();
        let view = if len <= 12 {
            let mut bytes = [0_u8; 16];
            bytes[..4].copy_from_slice(&len_u32.to_le_bytes());
            bytes[4..4 + len].copy_from_slice(slice);
            u128::from_le_bytes(bytes)
        } else {
            has_outlined = true;
            let start_u32 = i32::try_from(start)
                .map_err(|_err| FrseError::CorruptBlock)?
                .cast_unsigned();
            let mut bytes = [0_u8; 16];
            bytes[..4].copy_from_slice(&len_u32.to_le_bytes());
            bytes[4..8].copy_from_slice(&slice[..4]);
            bytes[12..16].copy_from_slice(&start_u32.to_le_bytes());
            u128::from_le_bytes(bytes)
        };
        out_views.push(view);
    }
    Ok(has_outlined)
}

/// Reusable per-reader scratch buffers for FRSE decoding and compressed-domain filtering
/// so steady-state page reads perform zero heap allocations.
#[derive(Debug, Default)]
pub(crate) struct FrseScratch {
    data: Vec<u8>,
    offsets: Vec<u32>,
    views: Vec<u128>,
    sel_words: Vec<u64>,
    out_words: Vec<u64>,
    whole_dict: CachedWholeDict,
}

impl FrseScratch {
    /// Clears per-page cached dictionary state when starting a new FRSE page.
    pub(crate) fn reset_page(&mut self) {
        self.whole_dict.reset();
    }

    /// Shrinks oversized scratch buffers back to their retention caps when starting a new
    /// column chunk.
    pub(crate) fn trim(&mut self, data_cap_bytes: usize, staging_cap_bytes: usize) {
        trim_vec_cap(&mut self.data, data_cap_bytes);
        trim_vec_cap(&mut self.offsets, staging_cap_bytes);
        trim_vec_cap(&mut self.views, staging_cap_bytes);
        trim_vec_cap(&mut self.sel_words, staging_cap_bytes);
        trim_vec_cap(&mut self.out_words, staging_cap_bytes);
        self.whole_dict.trim(data_cap_bytes, staging_cap_bytes);
    }

    /// Whether the cached `WholeDictionary` for the current page has already been validated
    /// as UTF-8.
    pub(crate) const fn is_whole_dict_utf8_validated(&self) -> bool {
        matches!(
            self.whole_dict.state,
            WholeDictState::Materialized {
                utf8_validated: true,
                ..
            }
        )
    }

    /// Marks the cached `WholeDictionary` as UTF-8-validated so subsequent batches on the
    /// same page skip redundant UTF-8 scanning.
    pub(crate) const fn mark_whole_dict_utf8_validated(&mut self) {
        if let WholeDictState::Materialized { utf8_validated, .. } = &mut self.whole_dict.state {
            *utf8_validated = true;
        }
    }

    /// Borrowed flat bytes and cumulative ending offsets (`dict_count + 1`) of the cached
    /// `WholeDictionary` for one-time UTF-8 validation.
    pub(crate) fn whole_dict_bytes_and_offsets(&self) -> (&[u8], &[u32]) {
        (self.whole_dict.data.as_slice(), &self.whole_dict.offsets)
    }
}

/// Outcome of decoding a range or masked selection of FRSE values directly into 16-byte
/// German-style views.
pub(crate) struct FrseViewDecoded {
    /// Newly decoded out-of-line data buffer for `Framed` pages (`None` when all values
    /// are `<= 12` bytes inline, or when a cached `WholeDictionary` buffer was registered
    /// via `resolve_dict_buf`).
    pub(crate) out_buffer: Option<Vec<u8>>,
    /// `true` when decoded from the page's cached `WholeDictionary` (UTF-8 can be validated
    /// once per dictionary instead of per batch).
    pub(crate) from_cached_dict: bool,
}

/// Packs `count` LSB-first bits from `selection` into `out_words`, returning `true` iff
/// at least one bit is set.
fn pack_selection_words(selection: Bits<'_>, count: u32, out_words: &mut Vec<u64>) -> bool {
    let count_usize = count as usize;
    let word_count = count_usize.div_ceil(64);
    out_words.clear();
    out_words.reserve(word_count);
    let mut any_selected = false;
    let mut bit = 0_usize;
    while bit < count_usize {
        let take = (count_usize - bit).min(64);
        let bit_pos = selection.bit_offset + bit;
        let mut raw = bits_at(selection.bytes, bit_pos);
        let shift = bit_pos & 7;
        if shift != 0 && take > 64 - shift {
            let next_byte = selection
                .bytes
                .get((bit_pos >> 3) + 8)
                .copied()
                .unwrap_or(0);
            raw |= u64::from(next_byte) << (64 - shift);
        }
        let mask = if take == 64 {
            u64::MAX
        } else {
            (1_u64 << take) - 1
        };
        let word = raw & mask;
        any_selected |= word != 0;
        out_words.push(word);
        bit += 64;
    }
    any_selected
}

#[inline]
fn trim_vec_cap<T>(vec: &mut Vec<T>, cap_bytes: usize) {
    let cap_elems = cap_bytes / size_of::<T>();
    if vec.capacity() > cap_elems.saturating_mul(2) {
        vec.truncate(cap_elems);
        vec.shrink_to(cap_elems);
    }
}

/// Outcome of decoding a range of FRSE values into a caller's Arrow-layout byte and offset
/// buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FrseDecoded {
    /// Number of values written into `dst_offsets`.
    pub(crate) value_count: u32,
    /// Number of value bytes written into `dst_values`.
    pub(crate) dst_written: u32,
    /// When decoding stopped early because the next value did not fit in `dst_values`,
    /// that value's byte length. `None` when every requested value was decoded.
    pub(crate) next_value_size: Option<u32>,
}

/// Layer 2 byte-slice predicate for compressed-domain [`FrseDecoder::eval`].
#[derive(Debug, Clone, Copy)]
pub(crate) enum FrseFilterOp<'a> {
    Eq(&'a [u8]),
    NotEq(&'a [u8]),
    Lt(&'a [u8]),
    LtEq(&'a [u8]),
    Gt(&'a [u8]),
    GtEq(&'a [u8]),
    Between {
        low: &'a [u8],
        high: &'a [u8],
    },
    In(&'a [&'a [u8]]),
    StartsWith {
        prefix: &'a [u8],
        ignore_ascii_case: bool,
    },
    EndsWith {
        suffix: &'a [u8],
        ignore_ascii_case: bool,
    },
    Contains {
        needle: &'a [u8],
        ignore_ascii_case: bool,
    },
    Like {
        pattern: &'a [u8],
        ignore_ascii_case: bool,
    },
    EqIgnoreAsciiCase(&'a [u8]),
    NotEqIgnoreAsciiCase(&'a [u8]),
    InIgnoreAsciiCase(&'a [&'a [u8]]),
}

/// Maps a wire [`frse::FrseError`] into Parkay's compact Layer 0 [`FrseError`].
#[cold]
const fn map_frse_error(err: WireFrseError) -> FrseError {
    match err {
        WireFrseError::Truncated { .. } => FrseError::Truncated,
        WireFrseError::InvalidHeader => FrseError::InvalidHeader,
        _ => FrseError::CorruptBlock,
    }
}

/// Stateful, borrow-free, `Copy` cursor over one `FRSE` values section.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FrseDecoder {
    /// Row count declared in the FRSE block header (0 for an empty all-null section).
    value_count: u32,
    /// Next dense value index to decode, skip, or filter.
    offset: u32,
    /// Total uncompressed bytes of all values in this FRSE block.
    total_raw_bytes: u64,
}

const _: () = assert!(size_of::<FrseDecoder>() <= 16);

impl FrseDecoder {
    /// Opens an `FRSE` values section in strict `O(1)` time, validating its compact header
    /// and section directory without scanning or decompressing inner row payloads.
    ///
    /// An empty `section` holds zero values (an all-null page may store an empty values
    /// section).
    ///
    /// # Errors
    ///
    /// Returns [`FrseError`] if the FRSE block is malformed or contains internal FRSE
    /// nulls (Parquet encodes nulls in definition levels, never inside the FRSE payload).
    pub(crate) fn new(section: &[u8]) -> Result<Self, FrseError> {
        if section.is_empty() {
            return Ok(Self {
                value_count: 0,
                offset: 0,
                total_raw_bytes: 0,
            });
        }
        let page = FrsePage::open_trusted(section).map_err(map_frse_error)?;
        if page.has_nulls() || page.total_raw_bytes() > i32::MAX.cast_unsigned() {
            return Err(FrseError::CorruptBlock);
        }
        Ok(Self {
            value_count: page.row_count(),
            offset: 0,
            total_raw_bytes: u64::from(page.total_raw_bytes()),
        })
    }

    /// Total non-null values stored in this FRSE block.
    #[must_use]
    pub(crate) const fn value_count(&self) -> u32 {
        self.value_count
    }

    /// Values not yet decoded, skipped, or filtered.
    #[must_use]
    pub(crate) const fn value_count_left(&self) -> u32 {
        self.value_count - self.offset
    }

    /// Checks at the page's last entry that every value in the FRSE block was consumed.
    ///
    /// # Errors
    ///
    /// Returns [`FrseError::ValueCount`] if unconsumed values remain.
    pub(crate) const fn check_values_read(&self) -> Result<(), FrseError> {
        if self.offset != self.value_count {
            return Err(FrseError::ValueCount {
                value_count: self.value_count,
                read: self.offset as u64,
            });
        }
        Ok(())
    }

    /// Skips `count` values in O(1) time without decoding or decompressing.
    ///
    /// # Errors
    ///
    /// Returns [`FrseError::ValueCount`] if fewer than `count` values remain.
    pub(crate) const fn skip(&mut self, count: u32) -> Result<(), FrseError> {
        let remaining = self.value_count_left();
        if count > remaining {
            return Err(FrseError::ValueCount {
                value_count: self.value_count,
                read: self.offset as u64 + count as u64,
            });
        }
        self.offset += count;
        Ok(())
    }

    /// Exact uncompressed byte length of all remaining values in `section`.
    ///
    /// # Errors
    ///
    /// Returns [`FrseError`] if `section` is corrupt.
    pub(crate) fn value_size_left(
        &self,
        section: &[u8],
        scratch: &mut FrseScratch,
    ) -> Result<u64, FrseError> {
        if self.offset == self.value_count {
            return Ok(0);
        }
        if self.offset == 0 {
            return Ok(self.total_raw_bytes);
        }
        let page = FrsePage::open_trusted(section).map_err(map_frse_error)?;
        let rem = (self.value_count - self.offset) as usize;
        scratch.offsets.resize(rem, 0);
        page.rows()
            .byte_lengths_range(self.offset..self.value_count, &mut scratch.offsets[..rem])
            .map_err(map_frse_error)?;
        let total = scratch.offsets[..rem]
            .iter()
            .fold(0_u64, |acc, &len| acc + u64::from(len));
        Ok(total)
    }

    /// Decodes up to `dst_offsets.len() / 4` values from `section` into `dst_values` and
    /// 32-bit little-endian ending offsets `dst_offsets` (shifted by `base_offset`),
    /// stopping before the first value that does not fit in `dst_values`.
    ///
    /// # Panics
    ///
    /// Panics if `dst_offsets.len()` is not a multiple of 4.
    ///
    /// # Errors
    ///
    /// Returns [`FrseError`] if fewer values remain than requested or `section` is corrupt.
    pub(crate) fn decode_range(
        &mut self,
        section: &[u8],
        dst_values: &mut [u8],
        dst_offsets: &mut [u8],
        base_offset: u32,
        scratch: &mut FrseScratch,
    ) -> Result<FrseDecoded, FrseError> {
        let (offset_slots, rest) = dst_offsets.as_chunks_mut::<4>();
        assert_eq!(rest.len(), 0);
        let requested = offset_slots.len();
        if requested == 0 {
            return Ok(FrseDecoded {
                value_count: 0,
                dst_written: 0,
                next_value_size: None,
            });
        }
        let Ok(requested_u32) = u32::try_from(requested) else {
            return Err(FrseError::ValueCount {
                value_count: self.value_count,
                read: u64::from(self.offset) + requested as u64,
            });
        };
        if requested_u32 > self.value_count_left() {
            return Err(FrseError::ValueCount {
                value_count: self.value_count,
                read: u64::from(self.offset) + requested as u64,
            });
        }

        let page = FrsePage::open_trusted(section).map_err(map_frse_error)?;

        // Fast path: full-page decode directly into `dst_values` with zero extra copy.
        if self.offset == 0
            && requested_u32 == self.value_count
            && self.total_raw_bytes <= dst_values.len() as u64
        {
            let needed_offsets = requested + 1;
            scratch.offsets.resize(needed_offsets, 0);
            let written = page
                .decode()
                .all_into(dst_values, &mut scratch.offsets[..needed_offsets])
                .map_err(map_frse_error)?;
            for (slot, &end_off) in offset_slots.iter_mut().zip(&scratch.offsets[1..=requested]) {
                *slot = (base_offset + end_off).to_le_bytes();
            }
            self.offset = self.value_count;
            return Ok(FrseDecoded {
                value_count: requested_u32,
                dst_written: written,
                next_value_size: None,
            });
        }

        let start = self.offset;
        let end = start + requested_u32;

        // Cached `WholeDictionary` direct gather into `dst_values` + `dst_offsets`: avoids
        // re-decoding the dictionary (or falling back to scalar `row_into`) across batches,
        // and avoids both `byte_lengths_range` and the extra `scratch.data` copy.
        if let Some(wd) = page.whole_dictionary()
            && (scratch.whole_dict.is_populated()
                || requested_u32 >= WHOLE_DICT_CACHE_MIN_ROWS
                || requested_u32 >= wd.dictionary_count() / 4)
        {
            return self.decode_whole_dict_range(
                &wd,
                start..end,
                dst_values,
                offset_slots,
                base_offset,
                scratch,
            );
        }

        // Fast partial-range path: when all remaining bytes in the page are guaranteed to
        // fit in `dst_values`, skip the extra `byte_lengths_range` pre-scan.
        if self.total_raw_bytes <= dst_values.len() as u64 {
            page.decode()
                .range(start..end, &mut scratch.data, &mut scratch.offsets)
                .map_err(map_frse_error)?;
            let written = scratch.data.len();
            if written > dst_values.len() {
                return Err(FrseError::CorruptBlock);
            }
            dst_values[..written].copy_from_slice(&scratch.data);
            for (slot, &end_off) in offset_slots.iter_mut().zip(&scratch.offsets[1..=requested]) {
                *slot = (base_offset + end_off).to_le_bytes();
            }
            self.offset = end;
            return Ok(FrseDecoded {
                value_count: requested_u32,
                dst_written: written as u32,
                next_value_size: None,
            });
        }

        self.decode_bounded_range(
            &page,
            start..end,
            dst_values,
            offset_slots,
            base_offset,
            scratch,
        )
    }

    /// Bounded partial-range decode: checks how many rows in `range` fit in `dst_values`
    /// via `byte_lengths_range`, decodes the fitting prefix, and reports `next_value_size`
    /// if the next row overflows `dst_values`.
    fn decode_bounded_range(
        &mut self,
        page: &FrsePage<'_>,
        range: std::ops::Range<u32>,
        dst_values: &mut [u8],
        offset_slots: &mut [[u8; 4]],
        base_offset: u32,
        scratch: &mut FrseScratch,
    ) -> Result<FrseDecoded, FrseError> {
        let start = range.start;
        let requested = (range.end - start) as usize;
        scratch.offsets.resize(requested, 0);
        page.rows()
            .byte_lengths_range(range, &mut scratch.offsets[..requested])
            .map_err(map_frse_error)?;

        let room = dst_values.len() as u64;
        let mut fit_count = 0_usize;
        let mut total_bytes = 0_u64;
        let mut next_value_size = None;
        for &len in &scratch.offsets[..requested] {
            let len_u64 = u64::from(len);
            if total_bytes + len_u64 > room {
                next_value_size = Some(len);
                break;
            }
            total_bytes += len_u64;
            fit_count += 1;
        }

        if fit_count == 0 {
            return Ok(FrseDecoded {
                value_count: 0,
                dst_written: 0,
                next_value_size,
            });
        }

        let fit_u32 = fit_count as u32;
        page.decode()
            .range(
                start..start + fit_u32,
                &mut scratch.data,
                &mut scratch.offsets,
            )
            .map_err(map_frse_error)?;

        let written = scratch.data.len();
        if written > dst_values.len() {
            return Err(FrseError::CorruptBlock);
        }
        debug_assert_eq!(written as u64, total_bytes);
        dst_values[..written].copy_from_slice(&scratch.data);
        for (slot, &end_off) in offset_slots[..fit_count]
            .iter_mut()
            .zip(&scratch.offsets[1..=fit_count])
        {
            *slot = (base_offset + end_off).to_le_bytes();
        }
        self.offset = start + fit_u32;
        Ok(FrseDecoded {
            value_count: fit_u32,
            dst_written: written as u32,
            next_value_size,
        })
    }

    /// Gathers `range` from a cached `WholeDictionary` directly into `dst_values` and
    /// `offset_slots`, stopping before the first entry that would overflow `dst_values`.
    fn decode_whole_dict_range(
        &mut self,
        wd: &WholeDictView<'_>,
        range: std::ops::Range<u32>,
        dst_values: &mut [u8],
        offset_slots: &mut [[u8; 4]],
        base_offset: u32,
        scratch: &mut FrseScratch,
    ) -> Result<FrseDecoded, FrseError> {
        let start = range.start;
        scratch.whole_dict.ensure_populated(wd);
        let dict_data = scratch.whole_dict.data.as_slice();
        let dict_offsets = &scratch.whole_dict.offsets;
        let room = dst_values.len();
        let mut dst_pos = 0_usize;
        let mut out_idx = 0_usize;
        let mut next_value_size = None;
        let flow = wd
            .try_for_each_id_chunk(range, |ids| {
                for &id in ids {
                    let i = id as usize;
                    let (Some(&s_u32), Some(&e_u32)) =
                        (dict_offsets.get(i), dict_offsets.get(i + 1))
                    else {
                        return ControlFlow::Break(Err(FrseError::CorruptBlock));
                    };
                    let (s, e) = (s_u32 as usize, e_u32 as usize);
                    let Some(entry) = dict_data.get(s..e) else {
                        return ControlFlow::Break(Err(FrseError::CorruptBlock));
                    };
                    let len = entry.len();
                    if dst_pos + len > room {
                        next_value_size = Some(len as u32);
                        return ControlFlow::Break(Ok(()));
                    }
                    if len > 0 {
                        dst_values[dst_pos..dst_pos + len].copy_from_slice(entry);
                        dst_pos += len;
                    }
                    offset_slots[out_idx] = (base_offset + dst_pos as u32).to_le_bytes();
                    out_idx += 1;
                }
                ControlFlow::Continue(())
            })
            .map_err(map_frse_error)?;
        if let ControlFlow::Break(Err(err)) = flow {
            return Err(err);
        }
        self.offset = start + out_idx as u32;
        Ok(FrseDecoded {
            value_count: out_idx as u32,
            dst_written: dst_pos as u32,
            next_value_size,
        })
    }

    /// Decodes `dst_views.len() / 16` dense FRSE values directly into 16-byte German-style
    /// Arrow views (`dst_views`) using `frse`'s single-pass `range_views` or cached
    /// `WholeDictionary` view gather, avoiding intermediate offsets, extra byte copies, and
    /// `pack_views_in_place`.
    ///
    /// # Panics
    ///
    /// Panics if `dst_views.len()` is not a multiple of 16.
    ///
    /// # Errors
    ///
    /// Returns [`FrseError`] if fewer values remain than requested or `section` is corrupt.
    pub(crate) fn decode_range_views(
        &mut self,
        section: &[u8],
        dst_views: &mut [u8],
        next_buf_idx: u32,
        resolve_dict_buf: impl FnMut(&Arc<Vec<u8>>, u32) -> Option<u32>,
        scratch: &mut FrseScratch,
    ) -> Result<FrseViewDecoded, FrseError> {
        let (view_slots, rest) = dst_views.as_chunks_mut::<16>();
        assert_eq!(rest.len(), 0);
        let requested = view_slots.len();
        if requested == 0 {
            return Ok(FrseViewDecoded {
                out_buffer: None,
                from_cached_dict: false,
            });
        }
        let Ok(requested_u32) = u32::try_from(requested) else {
            return Err(FrseError::ValueCount {
                value_count: self.value_count,
                read: u64::from(self.offset) + requested as u64,
            });
        };
        if requested_u32 > self.value_count_left() {
            return Err(FrseError::ValueCount {
                value_count: self.value_count,
                read: u64::from(self.offset) + requested as u64,
            });
        }

        let page = FrsePage::open_trusted(section).map_err(map_frse_error)?;
        let start = self.offset;
        let end = start + requested_u32;

        if let Some(wd) = page.whole_dictionary()
            && (scratch.whole_dict.is_populated()
                || requested_u32 >= WHOLE_DICT_CACHE_MIN_ROWS
                || requested_u32 >= wd.dictionary_count() / 4)
        {
            let (dict_views, buf_idx) = scratch.whole_dict.prepare_views(&wd, resolve_dict_buf)?;
            scratch.views.clear();
            wd.gather_views_range(start..end, dict_views, buf_idx, &mut scratch.views)
                .map_err(map_frse_error)?;
            for (dst, &view) in view_slots.iter_mut().zip(&scratch.views) {
                *dst = view.to_le_bytes();
            }
            self.offset = end;
            return Ok(FrseViewDecoded {
                out_buffer: None,
                from_cached_dict: true,
            });
        }

        let mut out_data = Vec::new();
        scratch.views.clear();
        let has_outlined = page
            .decode()
            .range_views(start..end, next_buf_idx, &mut out_data, &mut scratch.views)
            .map_err(map_frse_error)?;
        for (dst, &view) in view_slots.iter_mut().zip(&scratch.views) {
            *dst = view.to_le_bytes();
        }
        self.offset = end;
        Ok(FrseViewDecoded {
            out_buffer: has_outlined.then_some(out_data),
            from_cached_dict: false,
        })
    }

    /// Gather-decodes only the dense values selected by `selection` (covering `range_len`
    /// dense values, with `selected_count` set bits) directly into 16-byte German-style
    /// Arrow views (`dst_views`), skipping unselected values without decompressing them.
    ///
    /// # Panics
    ///
    /// Panics if `dst_views.len() != selected_count as usize * 16`.
    ///
    /// # Errors
    ///
    /// Returns [`FrseError`] if fewer than `range_len` values remain or `section` is corrupt.
    #[expect(
        clippy::too_many_arguments,
        reason = "layer 2 masked view gather taking section, range, mask, output, and scratch"
    )]
    pub(crate) fn decode_masked_views(
        &mut self,
        section: &[u8],
        range_len: u32,
        selection: Bits<'_>,
        selected_count: u32,
        dst_views: &mut [u8],
        next_buf_idx: u32,
        resolve_dict_buf: impl FnMut(&Arc<Vec<u8>>, u32) -> Option<u32>,
        scratch: &mut FrseScratch,
    ) -> Result<FrseViewDecoded, FrseError> {
        let (view_slots, rest) = dst_views.as_chunks_mut::<16>();
        assert_eq!(rest.len(), 0);
        assert_eq!(view_slots.len(), selected_count as usize);
        if range_len > self.value_count_left() {
            return Err(FrseError::ValueCount {
                value_count: self.value_count,
                read: u64::from(self.offset) + u64::from(range_len),
            });
        }
        let start = self.offset;
        let end = start + range_len;
        if selected_count == 0 {
            self.offset = end;
            return Ok(FrseViewDecoded {
                out_buffer: None,
                from_cached_dict: false,
            });
        }

        let any_selected = pack_selection_words(selection, range_len, &mut scratch.sel_words);
        debug_assert!(any_selected);
        let page = FrsePage::open_trusted(section).map_err(map_frse_error)?;

        // When the page is `WholeDictionary` and either the dictionary is already cached
        // or the selection is dense enough to amortize materializing it once, gather
        // directly from `dict_views` with zero string byte copies.
        if let Some(wd) = page.whole_dictionary()
            && (scratch.whole_dict.is_populated()
                || selected_count >= (wd.dictionary_count() / 4).max(WHOLE_DICT_CACHE_MIN_ROWS))
        {
            let (dict_views, buf_idx) = scratch.whole_dict.prepare_views(&wd, resolve_dict_buf)?;
            let buf_patch = u128::from(buf_idx) << 64;
            let mut out_idx = 0_usize;
            for (word_idx, &word_raw) in scratch.sel_words.iter().enumerate() {
                let mut word = word_raw;
                let base_bit = (word_idx as u32) * 64;
                while word != 0 {
                    let tz = word.trailing_zeros();
                    word &= word - 1;
                    let row_id = start + base_bit + tz;
                    let dict_id = wd.id_at(row_id).map_err(map_frse_error)?;
                    let Some(&raw_view) = dict_views.get(dict_id as usize) else {
                        return Err(FrseError::CorruptBlock);
                    };
                    let mut view = raw_view;
                    if buf_idx != 0 && (view & 0xffff_ffff) > 12 {
                        view |= buf_patch;
                    }
                    view_slots[out_idx] = view.to_le_bytes();
                    out_idx += 1;
                }
            }
            debug_assert_eq!(out_idx, selected_count as usize);
            self.offset = end;
            return Ok(FrseViewDecoded {
                out_buffer: None,
                from_cached_dict: true,
            });
        }

        let mut out_data = Vec::new();
        scratch.views.clear();
        let has_outlined = page
            .decode()
            .mask_range_views(
                start..end,
                &scratch.sel_words,
                next_buf_idx,
                &mut out_data,
                &mut scratch.views,
            )
            .map_err(map_frse_error)?;
        for (dst, &view) in view_slots.iter_mut().zip(&scratch.views) {
            *dst = view.to_le_bytes();
        }
        self.offset = end;
        Ok(FrseViewDecoded {
            out_buffer: has_outlined.then_some(out_data),
            from_cached_dict: false,
        })
    }

    /// Gather-decodes only the dense values selected by `selection` (covering `range_len`
    /// dense values, with `selected_count` set bits) into `dst_values` and 32-bit LE ending
    /// offsets `dst_offsets` (shifted by `base_offset`).
    ///
    /// Returns `Ok(Ok(bytes_written))` when all selected values fit in `dst_values` (and
    /// advances `self.offset` by `range_len`), or `Ok(Err(needed_bytes))` when `dst_values`
    /// is too small (leaving `self.offset` unchanged so the caller can grow and retry).
    ///
    /// # Panics
    ///
    /// Panics if `dst_offsets.len() != selected_count as usize * 4`.
    ///
    /// # Errors
    ///
    /// Returns [`FrseError`] if fewer than `range_len` values remain or `section` is corrupt.
    #[expect(
        clippy::too_many_arguments,
        reason = "layer 2 masked offsets gather taking section, range, mask, outputs, and scratch"
    )]
    pub(crate) fn decode_masked_offsets(
        &mut self,
        section: &[u8],
        range_len: u32,
        selection: Bits<'_>,
        selected_count: u32,
        dst_values: &mut [u8],
        dst_offsets: &mut [u8],
        base_offset: u32,
        scratch: &mut FrseScratch,
    ) -> Result<Result<u32, u32>, FrseError> {
        let (offset_slots, rest) = dst_offsets.as_chunks_mut::<4>();
        assert_eq!(rest.len(), 0);
        assert_eq!(offset_slots.len(), selected_count as usize);
        if range_len > self.value_count_left() {
            return Err(FrseError::ValueCount {
                value_count: self.value_count,
                read: u64::from(self.offset) + u64::from(range_len),
            });
        }
        let start = self.offset;
        let end = start + range_len;
        if selected_count == 0 {
            self.offset = end;
            return Ok(Ok(0));
        }

        let any_selected = pack_selection_words(selection, range_len, &mut scratch.sel_words);
        debug_assert!(any_selected);
        let page = FrsePage::open_trusted(section).map_err(map_frse_error)?;
        page.decode()
            .mask_range(
                start..end,
                &scratch.sel_words,
                &mut scratch.data,
                &mut scratch.offsets,
            )
            .map_err(map_frse_error)?;

        let written = scratch.data.len();
        let written_u32 = i32::try_from(written)
            .map_err(|_err| FrseError::CorruptBlock)?
            .cast_unsigned();
        if written > dst_values.len() {
            return Ok(Err(written_u32));
        }
        dst_values[..written].copy_from_slice(&scratch.data);
        for (slot, &end_off) in offset_slots
            .iter_mut()
            .zip(&scratch.offsets[1..=selected_count as usize])
        {
            *slot = (base_offset + end_off).to_le_bytes();
        }
        self.offset = end;
        Ok(Ok(written as u32))
    }

    /// Evaluates `op` directly on the FRSE compressed block over the next `count` dense
    /// values, combining the result into `selection` in place with bitwise AND.
    ///
    /// # Errors
    ///
    /// Returns [`FrseError`] if fewer than `count` values remain or `section` is corrupt.
    pub(crate) fn eval(
        &mut self,
        section: &[u8],
        op: FrseFilterOp<'_>,
        selection: BitsMut<'_>,
        count: u32,
        scratch: &mut FrseScratch,
    ) -> Result<(), FrseError> {
        let BitsMut {
            bytes: sel_bytes,
            bit_offset: sel_bit_offset,
        } = selection;
        if count == 0 {
            return Ok(());
        }
        if count > self.value_count_left() {
            return Err(FrseError::ValueCount {
                value_count: self.value_count,
                read: u64::from(self.offset) + u64::from(count),
            });
        }

        let any_selected = pack_selection_words(
            Bits {
                bytes: sel_bytes,
                bit_offset: sel_bit_offset,
            },
            count,
            &mut scratch.sel_words,
        );
        let count_usize = count as usize;
        let word_count = count_usize.div_ceil(64);

        let start = self.offset;
        let end = start + count;
        if !any_selected {
            self.offset = end;
            return Ok(());
        }

        let page = FrsePage::open_trusted(section).map_err(map_frse_error)?;
        let base_filter = page
            .filter()
            .with_row_range(start..end)
            .with_selection_mask(&scratch.sel_words);
        run_frse_filter(base_filter, op, &mut scratch.out_words).map_err(map_frse_error)?;

        let mut out_bit = 0_usize;
        for &word in scratch.out_words.iter().take(word_count) {
            let take = (count_usize - out_bit).min(64) as u32;
            and_bits_word(sel_bytes, sel_bit_offset + out_bit, word, take);
            out_bit += 64;
        }
        // If `out_words` was shorter than `word_count` (e.g., all-zero fast return),
        // clear any remaining bits in `selection`.
        while out_bit < count_usize {
            let take = (count_usize - out_bit).min(64) as u32;
            and_bits_word(sel_bytes, sel_bit_offset + out_bit, 0, take);
            out_bit += 64;
        }

        self.offset = end;
        Ok(())
    }
}

fn run_frse_filter(
    base_filter: frse::PageFilter<'_>,
    op: FrseFilterOp<'_>,
    out_words: &mut Vec<u64>,
) -> Result<(), WireFrseError> {
    match op {
        FrseFilterOp::Eq(v) => base_filter.eq(v, out_words),
        FrseFilterOp::NotEq(v) => base_filter.ne(v, out_words),
        FrseFilterOp::Lt(v) => base_filter.lt(v, out_words),
        FrseFilterOp::LtEq(v) => base_filter.le(v, out_words),
        FrseFilterOp::Gt(v) => base_filter.gt(v, out_words),
        FrseFilterOp::GtEq(v) => base_filter.ge(v, out_words),
        FrseFilterOp::Between { low, high } => {
            base_filter.between(Bound::Included(low), Bound::Included(high), out_words)
        }
        FrseFilterOp::In(needles) => base_filter.in_values(needles, out_words),
        FrseFilterOp::StartsWith {
            prefix,
            ignore_ascii_case,
        } => {
            if ignore_ascii_case {
                base_filter
                    .ignore_ascii_case()
                    .starts_with(prefix, out_words)
            } else {
                base_filter.starts_with(prefix, out_words)
            }
        }
        FrseFilterOp::EndsWith {
            suffix,
            ignore_ascii_case,
        } => {
            if ignore_ascii_case {
                base_filter.ignore_ascii_case().ends_with(suffix, out_words)
            } else {
                base_filter.ends_with(suffix, out_words)
            }
        }
        FrseFilterOp::Contains {
            needle,
            ignore_ascii_case,
        } => {
            if ignore_ascii_case {
                base_filter.ignore_ascii_case().contains(needle, out_words)
            } else {
                base_filter.contains(needle, out_words)
            }
        }
        FrseFilterOp::Like {
            pattern,
            ignore_ascii_case,
        } => {
            if ignore_ascii_case {
                base_filter.ignore_ascii_case().like(pattern, out_words)
            } else {
                base_filter.like(pattern, out_words)
            }
        }
        FrseFilterOp::EqIgnoreAsciiCase(v) => base_filter.ignore_ascii_case().eq(v, out_words),
        FrseFilterOp::NotEqIgnoreAsciiCase(v) => base_filter.ignore_ascii_case().ne(v, out_words),
        FrseFilterOp::InIgnoreAsciiCase(needles) => base_filter
            .ignore_ascii_case()
            .in_values(needles, out_words),
    }
}
