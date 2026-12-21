//! Reusable reader-owned dictionary storage with explicit loaded-shape state.

use std::sync::Arc;

use super::gather::{
    ByteArrayGatherResult, fill_repeated_byte_array, fill_repeated_byte_view, gather_byte_arrays,
    gather_byte_arrays_short_slots, gather_byte_views,
};
use crate::encoding::plain::next_plain_value;
use crate::encoding::{ByteArrayTruncated, ValueWidth};
use crate::errors::PageReadError;
use crate::page::ensure_scratch_arc;
use crate::primitives::copy_bytes_slack;
use crate::read::column::layout::byte_array::{
    ByteArrayOutput, pack_byte_view, validate_utf8_dict_entries,
};
use crate::read::column::layout::{check_values_read, truncated_byte_arrays};
use crate::read::column::options::BinaryLayout;

/// Trailing zero padding appended to `BYTE_ARRAY` dictionary value buffers so 32-byte
/// fixed-block copies for short strings never read past the end of the buffer.
pub(super) const DICT_VALUE_PAD: usize = 32;

/// Fixed slot size (in bytes) for short-string dictionary entries.
pub(super) const SHORT_DICT_SLOT_SIZE: usize = 32;

/// Maximum dictionary entry count that builds fixed 32-byte short-string slots (caps
/// slot storage at 2 MiB, where a dictionary would already be cache-miss bound).
const SHORT_DICT_MAX_ENTRIES: usize = 65_536;

/// Bytes per power-of-two capacity slot for `BinaryLayout::View` templates.
const VIEW_TEMPLATE_BYTES: usize = size_of::<[u8; 16]>();

/// Bytes per power-of-two capacity slot for short-string slots and lengths.
const SHORT_SLOT_BYTES: usize = size_of::<[u8; SHORT_DICT_SLOT_SIZE]>() + size_of::<u8>();

/// High-water retention cap (in bytes) per backing buffer in [`DictionaryBuffer`].
///
/// Backing allocations exceeding `2 * DICT_RETENTION_CAP_BYTES` are shrunk back to the
/// cap on [`DictionaryBuffer::clear`] so an oversized dictionary chunk cannot permanently
/// pin memory across wide tables, while steady-state chunks stay allocation-free.
const DICT_RETENTION_CAP_BYTES: usize = 2 * 1024 * 1024;

/// Shrinks `vec` back to `cap_bytes` only when its capacity exceeds `2 * cap_bytes`.
#[inline]
fn shrink_vec_bytes<T>(vec: &mut Vec<T>, cap_bytes: usize) {
    let cap_elems = cap_bytes / size_of::<T>();
    if vec.capacity() > cap_elems.saturating_mul(2) {
        vec.truncate(cap_elems);
        vec.shrink_to(cap_elems);
    }
}

/// Populates power-of-two fixed 32-byte short-string slots from decoded dictionary
/// `entries` and concatenated `values_buf`.
fn populate_short_slots(
    short_slots: &mut Vec<[u8; SHORT_DICT_SLOT_SIZE]>,
    short_lens: &mut Vec<u8>,
    values_buf: &[u8],
    entries: &[[u32; 2]],
    capacity: usize,
) {
    ensure_len(short_slots, capacity, [0_u8; SHORT_DICT_SLOT_SIZE]);
    ensure_len(short_lens, capacity, 0);
    for (index, &[entry_start, len]) in entries.iter().enumerate() {
        let len_usize = len as usize;
        let start = entry_start as usize;
        let mut slot = [0_u8; SHORT_DICT_SLOT_SIZE];
        slot[..len_usize].copy_from_slice(&values_buf[start..start + len_usize]);
        short_slots[index] = slot;
        short_lens[index] = u8::try_from(len).unwrap_or(0);
    }
    short_slots[entries.len()..capacity].fill([0_u8; SHORT_DICT_SLOT_SIZE]);
    short_lens[entries.len()..capacity].fill(0);
}

/// Ensures `buf` is at least `len` elements long, only initializing any growth delta so
/// reused dictionary buffers keep their high-water length without per-chunk full `memset`.
#[inline]
fn ensure_len<T: Clone>(buf: &mut Vec<T>, len: usize, fill: T) {
    if buf.len() < len {
        buf.resize(len, fill);
    }
}

/// Power-of-two entry capacity for a committed non-zero `entry_count`.
///
/// `entry_count` is committed only after `checked_next_power_of_two` succeeded,
/// so `next_power_of_two()` here cannot overflow.
#[inline]
const fn capacity_for_entry_count(entry_count: u32) -> usize {
    debug_assert!(entry_count > 0);
    (entry_count as usize).next_power_of_two()
}

/// Active shape and metadata of a [`DictionaryBuffer`].
///
/// Keeping these fields in one enum makes resetting on load or error a single assignment
/// and lets shape-specific accessors assert the active dictionary kind rather than
/// silently reading stale high-water backing vectors from a previous chunk.
/// Acceleration side-table built for a loaded `BYTE_ARRAY` dictionary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ByteArrayDictAccel {
    /// Standard `[start, len]` entries only.
    Standard,
    /// Fixed-stride `short_slots` / `short_lens` for short-string dictionary gathers.
    ShortSlots,
    /// Precomputed 16-byte Arrow `ByteView` templates for zero-copy `BinaryLayout::View`
    /// gathers.
    ViewTemplates {
        /// Whether any entry exceeds 12 bytes (requiring an out-of-line buffer reference).
        has_out_of_line: bool,
    },
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) enum LoadedDictionary {
    /// No dictionary is loaded (or a 0-entry dictionary was loaded).
    #[default]
    Empty,
    /// A non-empty fixed-width dictionary is loaded in `values`.
    Fixed {
        /// Number of active entries.
        entry_count: u32,
    },
    /// A non-empty `BYTE_ARRAY` dictionary is loaded in `values` and `entries` (plus any
    /// acceleration side-table named by `accel`).
    ByteArray {
        /// Number of active entries.
        entry_count: u32,
        /// Active byte length in `values` (`values_data_len + DICT_VALUE_PAD`).
        values_len: usize,
        /// Exact concatenated string bytes in `values` (excluding `DICT_VALUE_PAD`).
        values_data_len: u32,
        /// Acceleration side-table built for this dictionary.
        accel: ByteArrayDictAccel,
    },
}

/// Backing buffer requirement for zero-copy `BinaryLayout::View` dictionary gathers.
pub(in crate::read::column) enum DictViewBacking<'a> {
    /// Every entry in the dictionary is `<= 12` bytes (inlined directly in each view);
    /// no data buffer needs to be pushed.
    InlineOnly,
    /// At least one entry exceeds 12 bytes; views reference `(buf_idx, offset)` into this
    /// shared `Arc<Vec<u8>>` slice `0..len`.
    Buffer(&'a Arc<Vec<u8>>, u32),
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
pub(in crate::read::column) struct DictionaryBuffer {
    /// Active dictionary shape and metadata.
    loaded: LoadedDictionary,
    /// For fixed-width columns: power-of-two `entry_capacity * W` active bytes.
    /// For `BYTE_ARRAY` columns: concatenated UTF-8/binary bytes plus `DICT_VALUE_PAD`
    /// trailing zero bytes (active length `values_len`). Wrapped in `Arc` so zero-copy
    /// `BinaryLayout::View` batches can share the dictionary bytes without copying; when
    /// `strong_count == 1`, `ensure_scratch_arc` reuses the allocation in place.
    values: Arc<Vec<u8>>,
    /// For `BYTE_ARRAY` columns: power-of-two `[start, len]` pairs into `values`.
    entries: Vec<[u32; 2]>,
    /// Fixed 32-byte slots for short-string `BYTE_ARRAY` dictionaries (active when
    /// `has_short_slots` is true). Gathering from them skips the `[start, len]`
    /// indirection (measured at 19–29% of short-string dictionary reads;
    /// `docs/perf/column-read.md`).
    short_slots: Vec<[u8; SHORT_DICT_SLOT_SIZE]>,
    /// Lengths matching `short_slots` (same active power-of-two length).
    short_lens: Vec<u8>,
    /// Precomputed power-of-two 16-byte Arrow `ByteView` templates (active when
    /// `has_view_templates` is true). Inline entries (`len <= 12`) are complete views;
    /// out-of-line entries (`len > 12`) store `[len, prefix4, 0, start]` and only patch
    /// `buf_idx` during gather.
    view_templates: Vec<[u8; 16]>,
}

/// Maximum decoded byte capacity of a dictionary for a given `page_size_max`.
///
/// Allows up to 4× `page_size_max` plus 64 bytes of slack headroom, which covers
/// power-of-two rounding on unconverted fixed-width dictionaries (< 2×),
/// `FLBA(8) -> Decimal128` (< 4×), and `BYTE_ARRAY` entry tables (< 4× + 32 B pad),
/// while capping worst-case `FLBA(1) -> Decimal256` amplification (64×) to 4×.
pub(in crate::read::column) const fn dictionary_size_max(page_size_max: u32) -> u64 {
    (page_size_max as u64).saturating_mul(4).saturating_add(64)
}

/// Validated base dimensions for a non-empty `BYTE_ARRAY` dictionary.
struct ByteArrayDictionarySizes {
    /// Power-of-two entry table capacity (`>= entry_count`).
    capacity: usize,
    /// Upper bound on concatenated string bytes (`src.len() - 4 * entry_count`).
    max_values_bytes: usize,
    /// Base allocation bytes (`capacity * 8 + max_values_bytes + DICT_VALUE_PAD`).
    base_bytes: u64,
    /// Effective byte budget (`max_bytes.min(isize::MAX as u64)`).
    limit: u64,
}

const _: () = assert!(usize::BITS <= 64);

/// Whether an optional per-slot acceleration side-table of `bytes_per_slot` bytes per
/// power-of-two entry fits within `sizes.limit` on top of `sizes.base_bytes`.
const fn side_table_fits(sizes: &ByteArrayDictionarySizes, bytes_per_slot: usize) -> bool {
    let Some(side_bytes) = (sizes.capacity as u64).checked_mul(bytes_per_slot as u64) else {
        return false;
    };
    let Some(total) = sizes.base_bytes.checked_add(side_bytes) else {
        return false;
    };
    total <= sizes.limit
}

/// Validates `entry_count` and `src.len()` for a non-empty `BYTE_ARRAY` dictionary,
/// returning its power-of-two `capacity`, `max_values_bytes`, `base_bytes`, and effective
/// `limit` bounded by `max_bytes` and `isize::MAX`.
fn byte_array_dictionary_sizes(
    entry_count: u32,
    src_len: usize,
    max_bytes: u64,
) -> Result<ByteArrayDictionarySizes, PageReadError> {
    let count = entry_count as usize;
    let values_size = u32::try_from(src_len).unwrap_or(u32::MAX);
    let Some(min_src_bytes) = count.checked_mul(4) else {
        return Err(truncated_byte_arrays(entry_count, values_size));
    };
    if src_len < min_src_bytes {
        return Err(truncated_byte_arrays(entry_count, values_size));
    }
    let limit = max_bytes.min(isize::MAX as u64);
    let Some(capacity) = count.checked_next_power_of_two() else {
        return Err(PageReadError::DictionaryTooLarge {
            size: u64::MAX,
            limit,
        });
    };
    let max_values_bytes = src_len - min_src_bytes;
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
        Some(base_bytes) if base_bytes <= limit => Ok(ByteArrayDictionarySizes {
            capacity,
            max_values_bytes,
            base_bytes,
            limit,
        }),
        Some(total) => Err(PageReadError::DictionaryTooLarge { size: total, limit }),
        None => Err(PageReadError::DictionaryTooLarge {
            size: u64::MAX,
            limit,
        }),
    }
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
    /// Resets the active dictionary state to empty while retaining backing allocations
    /// up to [`DICT_RETENTION_CAP_BYTES`] for high-water reuse across chunks.
    #[inline]
    pub(in crate::read::column) fn clear(&mut self) {
        self.loaded = LoadedDictionary::Empty;
        if let Some(values) = Arc::get_mut(&mut self.values) {
            shrink_vec_bytes(values, DICT_RETENTION_CAP_BYTES);
        } else if self.values.capacity() > DICT_RETENTION_CAP_BYTES.saturating_mul(2) {
            self.values = Arc::new(Vec::new());
        }
        shrink_vec_bytes(&mut self.entries, DICT_RETENTION_CAP_BYTES);
        shrink_vec_bytes(&mut self.short_slots, DICT_RETENTION_CAP_BYTES);
        shrink_vec_bytes(&mut self.short_lens, DICT_RETENTION_CAP_BYTES);
        shrink_vec_bytes(&mut self.view_templates, DICT_RETENTION_CAP_BYTES);
    }

    /// Number of entries in the currently loaded dictionary.
    #[inline]
    pub(in crate::read::column) const fn entry_count(&self) -> u32 {
        match self.loaded {
            LoadedDictionary::Empty => 0,
            LoadedDictionary::Fixed { entry_count }
            | LoadedDictionary::ByteArray { entry_count, .. } => entry_count,
        }
    }

    /// Raw bytes of the loaded fixed-width dictionary (`entry_count * value_width` bytes).
    #[inline]
    pub(in crate::read::column) fn fixed_values(&self, value_width: ValueWidth) -> &[u8] {
        match self.loaded {
            LoadedDictionary::Empty => &[],
            LoadedDictionary::Fixed { entry_count } => {
                &self.values[..entry_count as usize * value_width.bytes_usize()]
            }
            LoadedDictionary::ByteArray { .. } => {
                debug_assert!(false, "fixed_values called on a BYTE_ARRAY dictionary");
                &[]
            }
        }
    }

    /// Power-of-two padded raw bytes of the loaded fixed-width dictionary
    /// (`entry_capacity * value_width` bytes), or `&[]` when empty.
    #[inline]
    pub(super) fn fixed_padded_values(&self, value_width: ValueWidth) -> &[u8] {
        match self.loaded {
            LoadedDictionary::Empty => &[],
            LoadedDictionary::Fixed { entry_count } => {
                let active_size = capacity_for_entry_count(entry_count) * value_width.bytes_usize();
                &self.values[..active_size]
            }
            LoadedDictionary::ByteArray { .. } => {
                debug_assert!(
                    false,
                    "fixed_padded_values called on a BYTE_ARRAY dictionary"
                );
                &[]
            }
        }
    }

    /// Raw concatenated bytes and `[start, len]` entry table of the loaded `BYTE_ARRAY`
    /// dictionary.
    #[inline]
    pub(in crate::read::column) fn byte_array_values(&self) -> (&[u8], &[[u32; 2]]) {
        match self.loaded {
            LoadedDictionary::Empty => (&[], &[]),
            LoadedDictionary::ByteArray {
                entry_count,
                values_len,
                ..
            } => (
                &self.values[..values_len],
                &self.entries[..entry_count as usize],
            ),
            LoadedDictionary::Fixed { .. } => {
                debug_assert!(
                    false,
                    "byte_array_values called on a fixed-width dictionary"
                );
                (&[], &[])
            }
        }
    }

    /// Reserves storage for `entry_count` fixed-width entries of `value_size` bytes each
    /// (up to `max_bytes` including power-of-two padding), passes the active
    /// `entry_count * value_size` byte slice to `decode`, and commits
    /// [`LoadedDictionary::Fixed`] and the power-of-two tail padding only if `decode`
    /// returns `Ok`.
    ///
    /// On any sizing failure or `decode` error, the dictionary remains
    /// [`LoadedDictionary::Empty`].
    pub(in crate::read::column) fn load_fixed<E>(
        &mut self,
        entry_count: u32,
        value_size: u32,
        max_bytes: u64,
        decode: impl FnOnce(&mut [u8]) -> Result<(), E>,
    ) -> Result<Result<(), E>, PageReadError> {
        self.clear();
        // A dictionary of no entries holds nothing, and no index can be looked up
        // in it: padding it to one entry would allocate a whole value, which for a
        // `FIXED_LEN_BYTE_ARRAY` the schema alone may make gigabytes wide.
        if entry_count == 0 {
            return Ok(decode(&mut []));
        }
        let (entries_size, total_size) =
            fixed_dictionary_sizes(entry_count, value_size, max_bytes)?;
        let values = ensure_scratch_arc(&mut self.values, total_size);
        if let Err(error) = decode(&mut values[..entries_size]) {
            return Ok(Err(error));
        }
        values[entries_size..total_size].fill(0);
        self.loaded = LoadedDictionary::Fixed { entry_count };
        Ok(Ok(()))
    }

    /// Decodes `entry_count` PLAIN `BYTE_ARRAY` dictionary entries directly from `src`
    /// into `self.values` and `self.entries`, validating UTF-8 when `validate_utf8` is
    /// true, verifying no trailing bytes remain, and populating `view_templates` (for
    /// [`BinaryLayout::View`]) or `short_slots` (when every entry fits) whenever the
    /// acceleration side-table fits within `max_bytes`.
    pub(in crate::read::column) fn load_byte_arrays(
        &mut self,
        src: &[u8],
        entry_count: u32,
        validate_utf8: bool,
        layout: BinaryLayout,
        max_bytes: u64,
    ) -> Result<(), PageReadError> {
        self.clear();
        if entry_count == 0 {
            check_values_read(0, src, 0)?;
            return Ok(());
        }

        let count = entry_count as usize;
        let values_size = u32::try_from(src.len()).unwrap_or(u32::MAX);
        let sizes = byte_array_dictionary_sizes(entry_count, src.len(), max_bytes)?;
        let capacity = sizes.capacity;
        let max_values_bytes = sizes.max_values_bytes;
        // Each entry has a 4-byte length prefix, so the concatenated string bytes cannot
        // exceed `src.len() - 4 * count`. Sizing once with `+ DICT_VALUE_PAD` avoids both
        // the `4 * entry_count` over-allocation and a second resize for slack padding.
        let values_buf = ensure_scratch_arc(&mut self.values, max_values_bytes + DICT_VALUE_PAD);
        ensure_len(&mut self.entries, capacity, [0, 0]);
        let build_view_templates =
            matches!(layout, BinaryLayout::View) && side_table_fits(&sizes, VIEW_TEMPLATE_BYTES);
        if build_view_templates {
            ensure_len(&mut self.view_templates, capacity, [0_u8; 16]);
        }
        let mut src_pos = 0_usize;
        let mut dst_pos = 0_usize;
        let mut len_max = 0_u32;
        if build_view_templates {
            for (entry, view_dst) in self.entries[..count]
                .iter_mut()
                .zip(&mut self.view_templates[..count])
            {
                let (len_u32, data_start, data_end) =
                    next_plain_value(src, src_pos).map_err(|ByteArrayTruncated| {
                        truncated_byte_arrays(entry_count, values_size)
                    })?;
                let len = len_u32 as usize;
                if len > max_values_bytes - dst_pos {
                    return Err(truncated_byte_arrays(entry_count, values_size));
                }
                copy_bytes_slack(src, data_start, values_buf, dst_pos, len);
                *entry = [dst_pos as u32, len_u32];
                *view_dst = pack_byte_view(values_buf, dst_pos, len_u32, 0, dst_pos as u32);
                len_max = len_max.max(len_u32);
                src_pos = data_end;
                dst_pos += len;
            }
        } else {
            for entry in &mut self.entries[..count] {
                let (len_u32, data_start, data_end) =
                    next_plain_value(src, src_pos).map_err(|ByteArrayTruncated| {
                        truncated_byte_arrays(entry_count, values_size)
                    })?;
                let len = len_u32 as usize;
                if len > max_values_bytes - dst_pos {
                    // More string bytes than `src.len() - 4 * count` means the remaining
                    // entries cannot even fit their 4-byte length prefixes in `src`.
                    return Err(truncated_byte_arrays(entry_count, values_size));
                }
                copy_bytes_slack(src, data_start, values_buf, dst_pos, len);
                *entry = [dst_pos as u32, len_u32];
                len_max = len_max.max(len_u32);
                src_pos = data_end;
                dst_pos += len;
            }
        }

        if validate_utf8
            && !validate_utf8_dict_entries(&values_buf[..dst_pos], &self.entries[..count])
        {
            return Err(PageReadError::InvalidUtf8);
        }
        check_values_read(src_pos as u64, src, entry_count)?;

        values_buf[dst_pos..dst_pos + DICT_VALUE_PAD].fill(0);
        let values_len = dst_pos + DICT_VALUE_PAD;
        let values_data_len = u32::try_from(dst_pos).unwrap_or(u32::MAX);
        self.entries[count..capacity].fill([0, 0]);

        let accel = if build_view_templates {
            self.view_templates[count..capacity].fill([0_u8; 16]);
            ByteArrayDictAccel::ViewTemplates {
                has_out_of_line: len_max > 12,
            }
        } else if matches!(layout, BinaryLayout::View) {
            // Skip optional view templates when they would push total dictionary
            // storage past `max_bytes`; `BinaryLayout::View` falls back to gathering
            // from `entries` and `values`.
            ByteArrayDictAccel::Standard
        } else if (len_max as usize) <= SHORT_DICT_SLOT_SIZE
            && count <= SHORT_DICT_MAX_ENTRIES
            && side_table_fits(&sizes, SHORT_SLOT_BYTES)
        {
            populate_short_slots(
                &mut self.short_slots,
                &mut self.short_lens,
                values_buf,
                &self.entries[..count],
                capacity,
            );
            ByteArrayDictAccel::ShortSlots
        } else {
            ByteArrayDictAccel::Standard
        };

        self.loaded = LoadedDictionary::ByteArray {
            entry_count,
            values_len,
            values_data_len,
            accel,
        };
        Ok(())
    }

    /// Returns the shared backing buffer required for zero-copy `BinaryLayout::View`
    /// dictionary gathers, or `None` if no view templates are loaded.
    #[inline]
    pub(in crate::read::column) const fn byte_array_view_backing(
        &self,
    ) -> Option<DictViewBacking<'_>> {
        match self.loaded {
            LoadedDictionary::ByteArray {
                accel:
                    ByteArrayDictAccel::ViewTemplates {
                        has_out_of_line: false,
                    },
                ..
            } => Some(DictViewBacking::InlineOnly),
            LoadedDictionary::ByteArray {
                accel:
                    ByteArrayDictAccel::ViewTemplates {
                        has_out_of_line: true,
                    },
                values_data_len,
                ..
            } => Some(DictViewBacking::Buffer(&self.values, values_data_len)),
            _ => None,
        }
    }

    /// Gathers 16-byte Arrow `ByteView`s for validated `indices` directly from
    /// `self.view_templates`, patching out-of-line entries with `buf_idx`.
    pub(super) fn gather_byte_views(&self, indices: &[u32], buf_idx: u32, dst_views: &mut [u8]) {
        let LoadedDictionary::ByteArray {
            entry_count,
            accel: ByteArrayDictAccel::ViewTemplates { .. },
            ..
        } = self.loaded
        else {
            debug_assert!(
                false,
                "gather_byte_views called without loaded BYTE_ARRAY view templates"
            );
            return;
        };
        let capacity = capacity_for_entry_count(entry_count);
        gather_byte_views(
            &self.view_templates[..capacity],
            indices,
            buf_idx,
            dst_views,
        );
    }

    /// Fills `dst_views` with repeated copies of the 16-byte Arrow `ByteView` at
    /// validated `index`, patching `buf_idx` when out-of-line.
    pub(super) fn fill_repeated_byte_view(&self, index: u32, buf_idx: u32, dst_views: &mut [u8]) {
        let LoadedDictionary::ByteArray {
            entry_count,
            accel: ByteArrayDictAccel::ViewTemplates { .. },
            ..
        } = self.loaded
        else {
            debug_assert!(
                false,
                "fill_repeated_byte_view called without loaded BYTE_ARRAY view templates"
            );
            return;
        };
        let capacity = capacity_for_entry_count(entry_count);
        fill_repeated_byte_view(&self.view_templates[..capacity], index, buf_idx, dst_views);
    }

    /// Gathers the strings at validated `indices` into `output`, from the short slots when
    /// the dictionary has them.
    pub(super) fn gather_byte_arrays(
        &self,
        indices: &[u32],
        output: ByteArrayOutput<'_>,
    ) -> ByteArrayGatherResult {
        let LoadedDictionary::ByteArray {
            entry_count,
            values_len,
            accel,
            ..
        } = self.loaded
        else {
            debug_assert!(
                false,
                "gather_byte_arrays called without a loaded BYTE_ARRAY dictionary"
            );
            return ByteArrayGatherResult {
                count: 0,
                dst_written: 0,
                next_value_size: None,
            };
        };
        let capacity = capacity_for_entry_count(entry_count);
        if matches!(accel, ByteArrayDictAccel::ShortSlots) {
            gather_byte_arrays_short_slots(
                &self.short_slots[..capacity],
                &self.short_lens[..capacity],
                indices,
                output,
            )
        } else {
            gather_byte_arrays(
                &self.values[..values_len],
                &self.entries[..capacity],
                indices,
                output,
            )
        }
    }

    /// Repeats the string at validated `index` once per entry of `output.offsets`.
    pub(super) fn gather_byte_arrays_repeated(
        &self,
        index: u32,
        output: ByteArrayOutput<'_>,
    ) -> ByteArrayGatherResult {
        let LoadedDictionary::ByteArray {
            entry_count,
            values_len,
            ..
        } = self.loaded
        else {
            debug_assert!(
                false,
                "gather_byte_arrays_repeated called without a loaded BYTE_ARRAY dictionary"
            );
            return ByteArrayGatherResult {
                count: 0,
                dst_written: 0,
                next_value_size: None,
            };
        };
        let capacity = capacity_for_entry_count(entry_count);
        let slot_idx = (index as usize) & (capacity - 1);
        let [start, len] = self.entries[slot_idx];
        let entry = &self.values[..values_len][start as usize..(start + len) as usize];
        fill_repeated_byte_array(entry, output)
    }

    /// Byte length of the `BYTE_ARRAY` entry at validated `index`.
    #[inline]
    pub(super) fn byte_array_entry_len(&self, index: u32) -> u32 {
        let LoadedDictionary::ByteArray { entry_count, .. } = self.loaded else {
            debug_assert!(
                false,
                "byte_array_entry_len called without a loaded BYTE_ARRAY dictionary"
            );
            return 0;
        };
        let capacity = capacity_for_entry_count(entry_count);
        let slot_idx = (index as usize) & (capacity - 1);
        self.entries[slot_idx][1]
    }

    /// Total byte length of the `BYTE_ARRAY` entries at validated `indices`.
    #[cold]
    pub(super) fn sum_byte_array_entry_lens(&self, indices: &[u32]) -> u64 {
        let LoadedDictionary::ByteArray { entry_count, .. } = self.loaded else {
            debug_assert!(
                false,
                "sum_byte_array_entry_lens called without a loaded BYTE_ARRAY dictionary"
            );
            return 0;
        };
        let capacity = capacity_for_entry_count(entry_count);
        let mask = capacity - 1;
        let entries = &self.entries[..capacity];
        let mut total = 0_u64;
        for &idx in indices {
            total += u64::from(entries[(idx as usize) & mask][1]);
        }
        total
    }

    /// Bytes allocated for the entries' values.
    #[cfg(test)]
    pub(in crate::read::column) fn values_capacity(&self) -> usize {
        self.values.capacity()
    }

    #[cfg(test)]
    pub(super) const fn loaded(&self) -> LoadedDictionary {
        self.loaded
    }

    #[cfg(test)]
    pub(super) const fn has_short_slots(&self) -> bool {
        matches!(
            self.loaded,
            LoadedDictionary::ByteArray {
                accel: ByteArrayDictAccel::ShortSlots,
                ..
            }
        )
    }

    #[cfg(test)]
    pub(super) fn values_buf(&self) -> &[u8] {
        &self.values
    }

    #[cfg(test)]
    pub(super) fn entries_buf(&self) -> &[[u32; 2]] {
        &self.entries
    }

    #[cfg(test)]
    pub(super) fn entries_capacity(&self) -> usize {
        self.entries.capacity()
    }

    #[cfg(test)]
    pub(super) fn short_slots_buf(&self) -> &[[u8; SHORT_DICT_SLOT_SIZE]] {
        &self.short_slots
    }

    #[cfg(test)]
    pub(super) fn short_slots_capacity(&self) -> usize {
        self.short_slots.capacity()
    }

    #[cfg(test)]
    pub(super) const fn has_view_templates(&self) -> bool {
        matches!(
            self.loaded,
            LoadedDictionary::ByteArray {
                accel: ByteArrayDictAccel::ViewTemplates { .. },
                ..
            }
        )
    }

    #[cfg(test)]
    pub(super) fn view_templates_capacity(&self) -> usize {
        self.view_templates.capacity()
    }

    #[cfg(test)]
    pub(super) fn short_lens_buf(&self) -> &[u8] {
        &self.short_lens
    }

    #[cfg(test)]
    pub(super) fn short_lens_capacity(&self) -> usize {
        self.short_lens.capacity()
    }

    #[cfg(test)]
    pub(super) fn allocated_bytes(&self) -> u64 {
        (self.values.capacity()
            + self.entries.capacity() * size_of::<[u32; 2]>()
            + self.view_templates.capacity() * size_of::<[u8; 16]>()
            + self.short_slots.capacity() * size_of::<[u8; SHORT_DICT_SLOT_SIZE]>()
            + self.short_lens.capacity() * size_of::<u8>()) as u64
    }
}
