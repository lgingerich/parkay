//! Decoding and compressed-domain predicate evaluation for Parquet `FRSE`
//! (`Encoding::Frse = 11`) `BYTE_ARRAY` pages.
//!
//! Wraps the `frse` crate's zero-copy [`frse::FrsePage`] view behind Parkay's Layer 2
//! boundary so higher layers never depend directly on `frse` wire internals.

use std::ops::Bound;

use frse::{FrseError as WireFrseError, FrsePage};

use crate::errors::FrseError;
use crate::primitives::{BitsMut, and_bits_word, bits_at};

/// Reusable per-reader scratch buffers for FRSE decoding and compressed-domain filtering
/// so steady-state page reads perform zero heap allocations.
#[derive(Debug, Default)]
pub(crate) struct FrseScratch {
    data: Vec<u8>,
    offsets: Vec<u32>,
    sel_words: Vec<u64>,
    out_words: Vec<u64>,
}

impl FrseScratch {
    /// Shrinks oversized scratch buffers back to their retention caps when starting a new
    /// column chunk.
    pub(crate) fn trim(&mut self, data_cap_bytes: usize, staging_cap_bytes: usize) {
        trim_vec_cap(&mut self.data, data_cap_bytes);
        trim_vec_cap(&mut self.offsets, staging_cap_bytes);
        trim_vec_cap(&mut self.sel_words, staging_cap_bytes);
        trim_vec_cap(&mut self.out_words, staging_cap_bytes);
    }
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
    /// Opens an `FRSE` values section and validates its header, section directory, and
    /// internal invariants against untrusted input.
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
        let page =
            FrsePage::open(section, &frse::DecodeOptions::default()).map_err(map_frse_error)?;
        if page.has_nulls() {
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

        // General / partial-range path: check how many requested rows fit in `dst_values`.
        let start = self.offset;
        let end = start + requested_u32;
        scratch.offsets.resize(requested, 0);
        page.rows()
            .byte_lengths_range(start..end, &mut scratch.offsets[..requested])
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

        let count_usize = count as usize;
        let word_count = count_usize.div_ceil(64);
        scratch.sel_words.clear();
        scratch.sel_words.reserve(word_count);
        let mut any_selected = false;
        let mut bit = 0_usize;
        while bit < count_usize {
            let take = (count_usize - bit).min(64);
            let bit_pos = sel_bit_offset + bit;
            let mut raw = bits_at(sel_bytes, bit_pos);
            let shift = bit_pos & 7;
            if shift != 0 && take > 64 - shift {
                let next_byte = sel_bytes.get((bit_pos >> 3) + 8).copied().unwrap_or(0);
                raw |= u64::from(next_byte) << (64 - shift);
            }
            let mask = if take == 64 {
                u64::MAX
            } else {
                (1_u64 << take) - 1
            };
            let word = raw & mask;
            any_selected |= word != 0;
            scratch.sel_words.push(word);
            bit += 64;
        }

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
