//! Row-group `Statistics`, `GeospatialStatistics`, and `ColumnIndex` accumulator.
//!
//! Shares canonical value ordering with `read::pruning` via [`crate::order`] so written
//! bounds, float `±0.0`/NaN handling, UTF-8/binary truncation, post-truncation
//! `BoundaryOrder`, and WKB `GEOMETRY` bounding boxes are sound by construction.

mod geospatial;
mod truncate;

use std::cmp::Ordering;

use crate::order::{
    ValueOrder, cmp_encoded_bounds, resolve_deprecated_order, resolve_modern_order,
};
use crate::primitives::float16::Float16;
use crate::types::{BoundaryOrder, ColumnOrder, LogicalType, PhysicalType};

use super::dictionary::DictionaryTable;
use super::options::{CompatibilityProfile, StatisticsLevel};
use geospatial::GeoAccumulator;
use truncate::{compute_boundary_order, truncate_max, truncate_min};

pub(crate) use geospatial::GeospatialStatsData;

/// Finalized chunk-level `Statistics` ready for `ColumnMetaData.statistics` (field 12).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ChunkStatistics {
    pub(crate) null_count: u64,
    pub(crate) distinct_count: Option<u64>,
    pub(crate) min_value: Option<Vec<u8>>,
    pub(crate) max_value: Option<Vec<u8>>,
    pub(crate) is_min_value_exact: bool,
    pub(crate) is_max_value_exact: bool,
    pub(crate) nan_count: Option<u64>,
    /// Whether deprecated `min`/`max` (fields 2/1) should also be emitted (`Portable` +
    /// signed-order types + exact bounds only).
    pub(crate) emit_deprecated_min_max: bool,
}

/// Finalized per-page `ColumnIndex` data for one column chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ColumnIndexData {
    pub(crate) null_pages: Vec<bool>,
    pub(crate) min_values: Vec<Vec<u8>>,
    pub(crate) max_values: Vec<Vec<u8>>,
    pub(crate) boundary_order: BoundaryOrder,
    pub(crate) null_counts: Vec<u64>,
    pub(crate) repetition_level_histograms: Option<Vec<u64>>,
    pub(crate) definition_level_histograms: Option<Vec<u64>>,
    pub(crate) nan_counts: Option<Vec<u64>>,
}

/// Byte span `(offset, len)` inside [`StatsAccumulator::page_bounds_slab`].
#[derive(Debug, Clone, Copy, Default)]
struct BoundSpan {
    offset: usize,
    len: usize,
}

/// Per-page statistics snapshot recorded when flushing a data page (zero heap allocations
/// per page; bound bytes live in `StatsAccumulator::page_bounds_slab`).
#[derive(Debug, Clone, Copy)]
struct RecordedPageStats {
    is_null_page: bool,
    min_span: BoundSpan,
    max_span: BoundSpan,
    null_count: u64,
    nan_count: u64,
}

/// Reusable page- and chunk-level statistics accumulator for one leaf column.
#[derive(Debug)]
pub(crate) struct StatsAccumulator {
    physical_type: PhysicalType,
    logical_type: Option<LogicalType>,
    order: Option<ValueOrder>,
    flags: u16,
    level: StatisticsLevel,
    stats_truncate_len: Option<u32>,
    col_index_truncate_len: Option<u32>,
    page_index_size_max: u32,

    // Active-page accumulators.
    page_non_null_count: u64,
    page_nan_count: u64,
    page_has_bounds: bool,
    page_min_bytes: Vec<u8>,
    page_max_bytes: Vec<u8>,

    // Dictionary `page_seen` bitset fast path (stores dict IDs without copying bytes per row).
    page_seen: Vec<u64>,
    page_seen_max_word: Option<usize>,
    page_min_dict_id: Option<u32>,
    page_max_dict_id: Option<u32>,

    // Chunk-level accumulators.
    chunk_null_count: u64,
    chunk_non_null_count: u64,
    chunk_nan_count: u64,
    chunk_has_bounds: bool,
    chunk_min_bytes: Vec<u8>,
    chunk_max_bytes: Vec<u8>,
    suppress_column_index: bool,
    page_bounds_slab: Vec<u8>,
    pages: Vec<RecordedPageStats>,

    // Geospatial accumulators (active only for `GEOMETRY` / `GEOGRAPHY`).
    geo: GeoAccumulator,
}

impl StatsAccumulator {
    const FLAG_FLOAT: u16 = 1 << 0;
    const FLAG_FLOAT_IEEE_TOTAL: u16 = 1 << 1;
    const FLAG_UTF8: u16 = 1 << 2;
    const FLAG_TRUNCATABLE_BYTES: u16 = 1 << 3;
    const FLAG_GEOMETRY: u16 = 1 << 4;
    const FLAG_GEOGRAPHY: u16 = 1 << 5;
    const FLAG_ALLOW_DEPRECATED: u16 = 1 << 6;

    /// Creates a reusable statistics accumulator for one leaf column.
    #[must_use]
    #[expect(
        clippy::too_many_arguments,
        reason = "internal constructor from resolved column schema and options"
    )]
    pub(crate) fn new(
        physical_type: PhysicalType,
        logical_type: Option<LogicalType>,
        type_length: Option<u32>,
        column_order: ColumnOrder,
        profile: CompatibilityProfile,
        level: StatisticsLevel,
        stats_truncate_len: Option<u32>,
        col_index_truncate_len: Option<u32>,
        page_index_size_max: u32,
    ) -> Self {
        let order =
            resolve_modern_order(physical_type, logical_type, type_length, Some(column_order));
        let mut flags = 0_u16;
        if matches!(
            order,
            Some(ValueOrder::Float { .. } | ValueOrder::Double { .. } | ValueOrder::Float16 { .. })
        ) || matches!(physical_type, PhysicalType::Float | PhysicalType::Double)
            || (physical_type == PhysicalType::FixedLenByteArray
                && logical_type == Some(LogicalType::Float16)
                && type_length == Some(2))
        {
            flags |= Self::FLAG_FLOAT;
        }
        if matches!(
            order,
            Some(
                ValueOrder::Float { ieee_total: true }
                    | ValueOrder::Double { ieee_total: true }
                    | ValueOrder::Float16 { ieee_total: true }
            )
        ) {
            flags |= Self::FLAG_FLOAT_IEEE_TOTAL;
        }
        if physical_type == PhysicalType::ByteArray
            && matches!(
                logical_type,
                Some(LogicalType::String | LogicalType::Enum | LogicalType::Json)
            )
        {
            flags |= Self::FLAG_UTF8;
        }
        // Only variable-length `BYTE_ARRAY` (excluding `Decimal`) may be truncated;
        // `FIXED_LEN_BYTE_ARRAY` bounds must always keep their exact `type_length` bytes.
        let truncatable = physical_type == PhysicalType::ByteArray
            && !matches!(logical_type, Some(LogicalType::Decimal { .. }));
        if truncatable {
            flags |= Self::FLAG_TRUNCATABLE_BYTES;
        }
        if physical_type == PhysicalType::ByteArray {
            match logical_type {
                Some(LogicalType::Geometry) => flags |= Self::FLAG_GEOMETRY,
                Some(LogicalType::Geography { .. }) => flags |= Self::FLAG_GEOGRAPHY,
                _ => {}
            }
        }
        if profile == CompatibilityProfile::Portable
            && resolve_deprecated_order(physical_type, logical_type).is_some()
        {
            flags |= Self::FLAG_ALLOW_DEPRECATED;
        }

        Self {
            physical_type,
            logical_type,
            order,
            flags,
            level,
            stats_truncate_len,
            col_index_truncate_len,
            page_index_size_max,
            page_non_null_count: 0,
            page_nan_count: 0,
            page_has_bounds: false,
            page_min_bytes: Vec::new(),
            page_max_bytes: Vec::new(),
            page_seen: Vec::new(),
            page_seen_max_word: None,
            page_min_dict_id: None,
            page_max_dict_id: None,
            chunk_null_count: 0,
            chunk_non_null_count: 0,
            chunk_nan_count: 0,
            chunk_has_bounds: false,
            chunk_min_bytes: Vec::new(),
            chunk_max_bytes: Vec::new(),
            suppress_column_index: false,
            page_bounds_slab: Vec::new(),
            pages: Vec::new(),
            geo: GeoAccumulator::default(),
        }
    }

    #[inline]
    const fn is_float(&self) -> bool {
        (self.flags & Self::FLAG_FLOAT) != 0
    }

    #[inline]
    const fn is_float_ieee_total(&self) -> bool {
        (self.flags & Self::FLAG_FLOAT_IEEE_TOTAL) != 0
    }

    #[inline]
    const fn is_utf8(&self) -> bool {
        (self.flags & Self::FLAG_UTF8) != 0
    }

    #[inline]
    const fn is_truncatable_bytes(&self) -> bool {
        (self.flags & Self::FLAG_TRUNCATABLE_BYTES) != 0
    }

    #[inline]
    const fn is_geometry(&self) -> bool {
        (self.flags & Self::FLAG_GEOMETRY) != 0
    }

    #[inline]
    const fn is_geography(&self) -> bool {
        (self.flags & Self::FLAG_GEOGRAPHY) != 0
    }

    #[inline]
    const fn allow_deprecated_min_max(&self) -> bool {
        (self.flags & Self::FLAG_ALLOW_DEPRECATED) != 0
    }

    /// Returns `true` when chunk or page statistics are enabled.
    #[must_use]
    #[inline]
    pub(crate) const fn is_enabled(&self) -> bool {
        !matches!(self.level, StatisticsLevel::None)
    }

    /// Resets all page and chunk accumulators for a new row group, preserving capacities.
    pub(crate) fn reset_chunk(&mut self) {
        self.reset_page();
        self.chunk_null_count = 0;
        self.chunk_non_null_count = 0;
        self.chunk_nan_count = 0;
        self.chunk_has_bounds = false;
        self.chunk_min_bytes.clear();
        self.chunk_max_bytes.clear();
        self.suppress_column_index = false;
        self.page_bounds_slab.clear();
        self.pages.clear();
        self.geo.reset();
    }

    /// Resets only active-page accumulators after flushing a page.
    fn reset_page(&mut self) {
        self.page_non_null_count = 0;
        self.page_nan_count = 0;
        self.page_has_bounds = false;
        self.page_min_bytes.clear();
        self.page_max_bytes.clear();
        if let Some(max_word) = self.page_seen_max_word.take() {
            let end = (max_word + 1).min(self.page_seen.len());
            self.page_seen[..end].fill(0);
        }
        self.page_min_dict_id = None;
        self.page_max_dict_id = None;
    }

    /// Updates active-page statistics with one non-null `BOOLEAN` value.
    #[inline]
    pub(crate) fn update_bool(&mut self, value: bool) {
        if !self.is_enabled() {
            return;
        }
        let byte = u8::from(value);
        self.update_bytes(&[byte]);
    }

    /// Updates active-page statistics from a pre-aggregated chunk of `non_null` booleans.
    #[inline]
    pub(crate) fn update_bool_summary(&mut self, non_null: u64, saw_false: bool, saw_true: bool) {
        if !self.is_enabled() || non_null == 0 {
            return;
        }
        self.page_non_null_count += non_null;
        let prev_false = self.page_has_bounds && self.page_min_bytes.as_slice() == [0];
        let prev_true = self.page_has_bounds && self.page_max_bytes.as_slice() == [1];
        let has_false = prev_false || saw_false;
        let has_true = prev_true || saw_true;
        self.page_min_bytes.clear();
        self.page_min_bytes.push(u8::from(!has_false));
        self.page_max_bytes.clear();
        self.page_max_bytes.push(u8::from(has_true));
        self.page_has_bounds = true;
    }

    /// Updates active-page statistics with `len` packed LSB-first non-null `BOOLEAN` bits.
    pub(crate) fn update_bool_bits(&mut self, bytes: &[u8], bit_offset: usize, len: usize) {
        if !self.is_enabled() || len == 0 {
            return;
        }
        // Once both `false` and `true` have been observed on this page, just count values.
        if self.page_has_bounds
            && self.page_min_bytes.as_slice() == [0]
            && self.page_max_bytes.as_slice() == [1]
        {
            self.page_non_null_count += len as u64;
            return;
        }
        let mut saw_false = self.page_has_bounds && self.page_min_bytes.as_slice() == [0];
        let mut saw_true = self.page_has_bounds && self.page_max_bytes.as_slice() == [1];
        for i in 0..len {
            let bit = bit_offset + i;
            let set = (bytes[bit >> 3] & (1_u8 << (bit & 7))) != 0;
            saw_true |= set;
            saw_false |= !set;
            if saw_false && saw_true {
                break;
            }
        }
        self.page_non_null_count += len as u64;
        let lo = u8::from(!saw_false);
        let hi = u8::from(saw_true);
        self.page_min_bytes.clear();
        self.page_min_bytes.push(lo);
        self.page_max_bytes.clear();
        self.page_max_bytes.push(hi);
        self.page_has_bounds = true;
    }

    /// Updates active-page statistics with a non-null dictionary ID using the `page_seen`
    /// bitset fast path so repeated dictionary values incur zero comparisons and zero copies.
    #[inline]
    pub(crate) fn update_dict_id(&mut self, id: u32, dict: &DictionaryTable) {
        if !self.is_enabled() {
            return;
        }
        self.page_non_null_count += 1;

        // Float NaNs must be counted per occurrence (even if deduplicated in the dictionary).
        if self.is_float() {
            let mut scratch = [0_u8; 8];
            let raw = dict.entry_bytes(id, &mut scratch);
            if self.is_nan_bytes(raw) {
                self.page_nan_count += 1;
                if !self.is_float_ieee_total() {
                    return;
                }
            }
        }

        let word = (id as usize) >> 6;
        let bit = 1_u64 << (id & 63);
        if word >= self.page_seen.len() {
            self.page_seen.resize(word + 1, 0);
        }
        if (self.page_seen[word] & bit) != 0 {
            return;
        }
        self.page_seen[word] |= bit;
        self.page_seen_max_word = Some(self.page_seen_max_word.map_or(word, |m| m.max(word)));

        let mut scratch_val = [0_u8; 8];
        let raw = dict.entry_bytes(id, &mut scratch_val);

        if self.is_geometry() || self.is_geography() {
            self.geo.update_wkb(raw, self.is_geometry());
            return;
        }
        let Some(order) = self.order else {
            return;
        };

        let mut scratch_cur = [0_u8; 8];
        match self.page_min_dict_id {
            None => {
                self.page_min_dict_id = Some(id);
                self.page_max_dict_id = Some(id);
            }
            Some(min_id) => {
                let cur_min = dict.entry_bytes(min_id, &mut scratch_cur);
                if cmp_encoded_bounds(order, raw, cur_min) == Some(Ordering::Less) {
                    self.page_min_dict_id = Some(id);
                }
                if let Some(max_id) = self.page_max_dict_id {
                    let cur_max = dict.entry_bytes(max_id, &mut scratch_cur);
                    if cmp_encoded_bounds(order, raw, cur_max) == Some(Ordering::Greater) {
                        self.page_max_dict_id = Some(id);
                    }
                }
            }
        }
    }

    /// Materializes any deferred `page_min_dict_id` / `page_max_dict_id` into
    /// `page_min_bytes` / `page_max_bytes` before a dictionary is released on page-0
    /// abandonment.
    pub(crate) fn materialize_page_dict_bounds(&mut self, dict: &DictionaryTable) {
        if !self.is_enabled() {
            return;
        }
        let Some(order) = self.order else {
            self.page_min_dict_id = None;
            self.page_max_dict_id = None;
            return;
        };
        let mut scratch = [0_u8; 8];
        if let Some(min_id) = self.page_min_dict_id.take() {
            let bytes = dict.entry_bytes(min_id, &mut scratch);
            self.merge_page_bound_min(order, bytes);
        }
        if let Some(max_id) = self.page_max_dict_id.take() {
            let bytes = dict.entry_bytes(max_id, &mut scratch);
            self.merge_page_bound_max(order, bytes);
        }
        if let Some(max_word) = self.page_seen_max_word.take() {
            let end = (max_word + 1).min(self.page_seen.len());
            self.page_seen[..end].fill(0);
        }
    }

    /// Updates active-page statistics with one non-null physical value slice.
    #[inline]
    pub(crate) fn update_bytes(&mut self, raw: &[u8]) {
        if !self.is_enabled() {
            return;
        }
        self.page_non_null_count += 1;

        if self.is_geometry() || self.is_geography() {
            self.geo.update_wkb(raw, self.is_geometry());
            return;
        }
        if self.is_float() && self.is_nan_bytes(raw) {
            self.page_nan_count += 1;
            if !self.is_float_ieee_total() {
                return;
            }
        }
        let Some(order) = self.order else {
            return;
        };
        if self.page_has_bounds {
            if cmp_encoded_bounds(order, raw, &self.page_min_bytes) == Some(Ordering::Less) {
                self.page_min_bytes.clear();
                self.page_min_bytes.extend_from_slice(raw);
            }
            if cmp_encoded_bounds(order, raw, &self.page_max_bytes) == Some(Ordering::Greater) {
                self.page_max_bytes.clear();
                self.page_max_bytes.extend_from_slice(raw);
            }
        } else {
            self.page_min_bytes.clear();
            self.page_min_bytes.extend_from_slice(raw);
            self.page_max_bytes.clear();
            self.page_max_bytes.extend_from_slice(raw);
            self.page_has_bounds = true;
        }
    }

    /// Bulk-updates statistics for a contiguous slice of non-null fixed-width physical values.
    pub(crate) fn update_fixed_slice(&mut self, values: &[u8], value_size: usize) {
        if !self.is_enabled() || values.is_empty() {
            return;
        }
        debug_assert_eq!(values.len() % value_size, 0);
        match self.order {
            Some(ValueOrder::SignedInt32) if value_size == 4 => {
                self.update_slice_i32(values);
                return;
            }
            Some(ValueOrder::UnsignedInt32) if value_size == 4 => {
                self.update_slice_u32(values);
                return;
            }
            Some(ValueOrder::SignedInt64) if value_size == 8 => {
                self.update_slice_i64(values);
                return;
            }
            Some(ValueOrder::UnsignedInt64) if value_size == 8 => {
                self.update_slice_u64(values);
                return;
            }
            Some(ValueOrder::Float { ieee_total: false }) if value_size == 4 => {
                self.update_slice_f32_type_defined(values);
                return;
            }
            Some(ValueOrder::Double { ieee_total: false }) if value_size == 8 => {
                self.update_slice_f64_type_defined(values);
                return;
            }
            _ => {}
        }
        for chunk in values.chunks_exact(value_size) {
            self.update_bytes(chunk);
        }
    }

    fn update_slice_i32(&mut self, values: &[u8]) {
        let (chunks, _) = values.as_chunks::<4>();
        let mut lo = i32::MAX;
        let mut hi = i32::MIN;
        for &c in chunks {
            let v = i32::from_le_bytes(c);
            lo = lo.min(v);
            hi = hi.max(v);
        }
        self.page_non_null_count += chunks.len() as u64;
        self.merge_page_bound_min(ValueOrder::SignedInt32, &lo.to_le_bytes());
        self.merge_page_bound_max(ValueOrder::SignedInt32, &hi.to_le_bytes());
    }

    fn update_slice_u32(&mut self, values: &[u8]) {
        let (chunks, _) = values.as_chunks::<4>();
        let mut lo = u32::MAX;
        let mut hi = u32::MIN;
        for &c in chunks {
            let v = u32::from_le_bytes(c);
            lo = lo.min(v);
            hi = hi.max(v);
        }
        self.page_non_null_count += chunks.len() as u64;
        self.merge_page_bound_min(ValueOrder::UnsignedInt32, &lo.to_le_bytes());
        self.merge_page_bound_max(ValueOrder::UnsignedInt32, &hi.to_le_bytes());
    }

    fn update_slice_i64(&mut self, values: &[u8]) {
        let (chunks, _) = values.as_chunks::<8>();
        let mut lo = i64::MAX;
        let mut hi = i64::MIN;
        for &c in chunks {
            let v = i64::from_le_bytes(c);
            lo = lo.min(v);
            hi = hi.max(v);
        }
        self.page_non_null_count += chunks.len() as u64;
        self.merge_page_bound_min(ValueOrder::SignedInt64, &lo.to_le_bytes());
        self.merge_page_bound_max(ValueOrder::SignedInt64, &hi.to_le_bytes());
    }

    fn update_slice_u64(&mut self, values: &[u8]) {
        let (chunks, _) = values.as_chunks::<8>();
        let mut lo = u64::MAX;
        let mut hi = u64::MIN;
        for &c in chunks {
            let v = u64::from_le_bytes(c);
            lo = lo.min(v);
            hi = hi.max(v);
        }
        self.page_non_null_count += chunks.len() as u64;
        self.merge_page_bound_min(ValueOrder::UnsignedInt64, &lo.to_le_bytes());
        self.merge_page_bound_max(ValueOrder::UnsignedInt64, &hi.to_le_bytes());
    }

    fn update_slice_f32_type_defined(&mut self, values: &[u8]) {
        let (chunks, _) = values.as_chunks::<4>();
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        let mut has_non_nan = false;
        let mut nans = 0_u64;
        for &c in chunks {
            let v = f32::from_le_bytes(c);
            if v.is_nan() {
                nans += 1;
            } else {
                if !has_non_nan || v < lo {
                    lo = v;
                }
                if !has_non_nan || v > hi {
                    hi = v;
                }
                has_non_nan = true;
            }
        }
        self.page_non_null_count += chunks.len() as u64;
        self.page_nan_count += nans;
        if has_non_nan {
            let order = ValueOrder::Float { ieee_total: false };
            self.merge_page_bound_min(order, &lo.to_le_bytes());
            self.merge_page_bound_max(order, &hi.to_le_bytes());
        }
    }

    fn update_slice_f64_type_defined(&mut self, values: &[u8]) {
        let (chunks, _) = values.as_chunks::<8>();
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        let mut has_non_nan = false;
        let mut nans = 0_u64;
        for &c in chunks {
            let v = f64::from_le_bytes(c);
            if v.is_nan() {
                nans += 1;
            } else {
                if !has_non_nan || v < lo {
                    lo = v;
                }
                if !has_non_nan || v > hi {
                    hi = v;
                }
                has_non_nan = true;
            }
        }
        self.page_non_null_count += chunks.len() as u64;
        self.page_nan_count += nans;
        if has_non_nan {
            let order = ValueOrder::Double { ieee_total: false };
            self.merge_page_bound_min(order, &lo.to_le_bytes());
            self.merge_page_bound_max(order, &hi.to_le_bytes());
        }
    }

    #[inline]
    fn bound_slice(&self, span: BoundSpan) -> &[u8] {
        &self.page_bounds_slab[span.offset..span.offset + span.len]
    }

    /// Commits the open page's statistics into chunk accumulators and records the per-page
    /// `ColumnIndex` entry (when `StatisticsLevel::Page` is active).
    pub(crate) fn finish_page(&mut self, page_null_count: u64, dict: Option<&DictionaryTable>) {
        if !self.is_enabled() {
            return;
        }
        if let Some(d) = dict {
            self.materialize_page_dict_bounds(d);
        }

        self.chunk_null_count += page_null_count;
        self.chunk_non_null_count += self.page_non_null_count;
        self.chunk_nan_count += self.page_nan_count;

        let is_null_page = self.page_non_null_count == 0;
        let is_all_nan_page = !is_null_page
            && self.is_float()
            && !self.is_float_ieee_total()
            && self.page_nan_count == self.page_non_null_count;

        if is_all_nan_page {
            // Under `TypeDefined`, an all-NaN non-null page has no valid min/max bound;
            // suppress `ColumnIndex` so readers never misread empty bounds or `null_pages`.
            self.suppress_column_index = true;
        }

        if self.page_has_bounds
            && let Some(order) = self.order
        {
            if !self.is_float_ieee_total() {
                canonicalize_float_zero(
                    self.physical_type,
                    self.logical_type,
                    true,
                    &mut self.page_min_bytes,
                );
                canonicalize_float_zero(
                    self.physical_type,
                    self.logical_type,
                    false,
                    &mut self.page_max_bytes,
                );
            }
            let min_span = if self.level == StatisticsLevel::Page && !self.suppress_column_index {
                let offset = self.page_bounds_slab.len();
                self.page_bounds_slab
                    .extend_from_slice(&self.page_min_bytes);
                BoundSpan {
                    offset,
                    len: self.page_min_bytes.len(),
                }
            } else {
                BoundSpan::default()
            };
            let max_span = if self.level == StatisticsLevel::Page && !self.suppress_column_index {
                let offset = self.page_bounds_slab.len();
                self.page_bounds_slab
                    .extend_from_slice(&self.page_max_bytes);
                BoundSpan {
                    offset,
                    len: self.page_max_bytes.len(),
                }
            } else {
                BoundSpan::default()
            };
            self.merge_chunk_bounds_from_page(order);
            if self.level == StatisticsLevel::Page && !self.suppress_column_index {
                self.pages.push(RecordedPageStats {
                    is_null_page: false,
                    min_span,
                    max_span,
                    null_count: page_null_count,
                    nan_count: self.page_nan_count,
                });
            }
        } else if self.level == StatisticsLevel::Page && !self.suppress_column_index {
            self.pages.push(RecordedPageStats {
                is_null_page,
                min_span: BoundSpan::default(),
                max_span: BoundSpan::default(),
                null_count: page_null_count,
                nan_count: self.page_nan_count,
            });
        }

        self.reset_page();
    }

    /// Finalizes chunk-level [`ChunkStatistics`], optional [`ColumnIndexData`], and optional
    /// [`GeospatialStatsData`].
    pub(crate) fn finish_chunk(
        &self,
        all_dictionary: bool,
        dict_len: u64,
    ) -> (
        Option<ChunkStatistics>,
        Option<ColumnIndexData>,
        Option<GeospatialStatsData>,
    ) {
        if !self.is_enabled() {
            return (None, None, None);
        }

        let chunk_stats = self.build_chunk_statistics(all_dictionary, dict_len);
        let column_index = self.build_column_index();
        let geo_stats = if self.is_geometry() || self.is_geography() {
            self.geo.build(self.is_geometry())
        } else {
            None
        };
        (Some(chunk_stats), column_index, geo_stats)
    }

    fn build_chunk_statistics(&self, all_dictionary: bool, dict_len: u64) -> ChunkStatistics {
        let distinct_count = if self.chunk_non_null_count == 0 {
            Some(0)
        } else if all_dictionary && !self.is_float() {
            Some(dict_len)
        } else {
            None
        };

        let (min_value, is_min_value_exact, max_value, is_max_value_exact) = if self
            .chunk_has_bounds
            && self.order.is_some()
        {
            let mut min_raw = self.chunk_min_bytes.clone();
            let mut max_raw = self.chunk_max_bytes.clone();
            if !self.is_float_ieee_total() {
                canonicalize_float_zero(self.physical_type, self.logical_type, true, &mut min_raw);
                canonicalize_float_zero(self.physical_type, self.logical_type, false, &mut max_raw);
            }
            if self.is_truncatable_bytes()
                && let Some(trunc_len) = self.stats_truncate_len
            {
                let max_len = trunc_len as usize;
                let (min_out, min_exact) = truncate_min(&min_raw, max_len, self.is_utf8());
                let (max_out, max_exact) = match truncate_max(&max_raw, max_len, self.is_utf8()) {
                    Some((hi, exact)) => (Some(hi), exact),
                    None => (None, false),
                };
                (Some(min_out), min_exact, max_out, max_exact)
            } else {
                (Some(min_raw), true, Some(max_raw), true)
            }
        } else {
            (None, false, None, false)
        };

        let emit_deprecated_min_max = self.allow_deprecated_min_max()
            && min_value.is_some()
            && max_value.is_some()
            && is_min_value_exact
            && is_max_value_exact;

        ChunkStatistics {
            null_count: self.chunk_null_count,
            distinct_count,
            min_value,
            max_value,
            is_min_value_exact,
            is_max_value_exact,
            nan_count: self.is_float().then_some(self.chunk_nan_count),
            emit_deprecated_min_max,
        }
    }

    fn build_column_index(&self) -> Option<ColumnIndexData> {
        if self.level != StatisticsLevel::Page || self.suppress_column_index {
            return None;
        }
        let order = self.order?;
        if self.pages.is_empty() {
            return None;
        }

        let page_count = self.pages.len();
        let mut null_pages = Vec::with_capacity(page_count);
        let mut min_values = Vec::with_capacity(page_count);
        let mut max_values = Vec::with_capacity(page_count);
        let mut null_counts = Vec::with_capacity(page_count);
        let mut nan_counts = self.is_float().then(|| Vec::with_capacity(page_count));
        let mut approx_bytes = 0_u64;

        for p in &self.pages {
            null_pages.push(p.is_null_page);
            null_counts.push(p.null_count);
            if let Some(ref mut nans) = nan_counts {
                nans.push(p.nan_count);
            }
            if p.is_null_page {
                min_values.push(Vec::new());
                max_values.push(Vec::new());
                continue;
            }
            let min_raw = self.bound_slice(p.min_span);
            let max_raw = self.bound_slice(p.max_span);
            let (min_v, max_v) = if self.is_truncatable_bytes()
                && let Some(trunc_len) = self.col_index_truncate_len
            {
                let max_len = trunc_len as usize;
                let (lo, _) = truncate_min(min_raw, max_len, self.is_utf8());
                // If `max_value` is unincrementable, keep the exact untruncated value
                // (never `b""` on a non-null page).
                let hi = match truncate_max(max_raw, max_len, self.is_utf8()) {
                    Some((v, _)) => v,
                    None => max_raw.to_vec(),
                };
                (lo, hi)
            } else {
                (min_raw.to_vec(), max_raw.to_vec())
            };
            approx_bytes = approx_bytes
                .saturating_add(min_v.len() as u64)
                .saturating_add(max_v.len() as u64)
                .saturating_add(32);
            if approx_bytes > u64::from(self.page_index_size_max) {
                return None;
            }
            min_values.push(min_v);
            max_values.push(max_v);
        }

        // Compute `BoundaryOrder` strictly AFTER truncation so truncation can never invert
        // claimed monotonicity.
        let boundary_order = compute_boundary_order(order, &null_pages, &min_values, &max_values);

        Some(ColumnIndexData {
            null_pages,
            min_values,
            max_values,
            boundary_order,
            null_counts,
            repetition_level_histograms: None,
            definition_level_histograms: None,
            nan_counts,
        })
    }

    #[inline]
    fn is_nan_bytes(&self, raw: &[u8]) -> bool {
        match self.physical_type {
            PhysicalType::Float => raw
                .try_into()
                .is_ok_and(|b: [u8; 4]| f32::from_le_bytes(b).is_nan()),
            PhysicalType::Double => raw
                .try_into()
                .is_ok_and(|b: [u8; 8]| f64::from_le_bytes(b).is_nan()),
            PhysicalType::FixedLenByteArray if self.logical_type == Some(LogicalType::Float16) => {
                raw.try_into()
                    .is_ok_and(|b: [u8; 2]| Float16::from_le_bytes(b).is_nan())
            }
            _ => false,
        }
    }

    #[inline]
    fn merge_page_bound_min(&mut self, order: ValueOrder, candidate: &[u8]) {
        if !self.page_has_bounds {
            self.page_min_bytes.clear();
            self.page_min_bytes.extend_from_slice(candidate);
            self.page_max_bytes.clear();
            self.page_max_bytes.extend_from_slice(candidate);
            self.page_has_bounds = true;
        } else if cmp_encoded_bounds(order, candidate, &self.page_min_bytes) == Some(Ordering::Less)
        {
            self.page_min_bytes.clear();
            self.page_min_bytes.extend_from_slice(candidate);
        }
    }

    #[inline]
    fn merge_page_bound_max(&mut self, order: ValueOrder, candidate: &[u8]) {
        if !self.page_has_bounds {
            self.page_min_bytes.clear();
            self.page_min_bytes.extend_from_slice(candidate);
            self.page_max_bytes.clear();
            self.page_max_bytes.extend_from_slice(candidate);
            self.page_has_bounds = true;
        } else if cmp_encoded_bounds(order, candidate, &self.page_max_bytes)
            == Some(Ordering::Greater)
        {
            self.page_max_bytes.clear();
            self.page_max_bytes.extend_from_slice(candidate);
        }
    }

    #[inline]
    fn merge_chunk_bounds_from_page(&mut self, order: ValueOrder) {
        if self.chunk_has_bounds {
            if cmp_encoded_bounds(order, &self.page_min_bytes, &self.chunk_min_bytes)
                == Some(Ordering::Less)
            {
                self.chunk_min_bytes.clear();
                self.chunk_min_bytes.extend_from_slice(&self.page_min_bytes);
            }
            if cmp_encoded_bounds(order, &self.page_max_bytes, &self.chunk_max_bytes)
                == Some(Ordering::Greater)
            {
                self.chunk_max_bytes.clear();
                self.chunk_max_bytes.extend_from_slice(&self.page_max_bytes);
            }
        } else {
            self.chunk_min_bytes.clear();
            self.chunk_min_bytes.extend_from_slice(&self.page_min_bytes);
            self.chunk_max_bytes.clear();
            self.chunk_max_bytes.extend_from_slice(&self.page_max_bytes);
            self.chunk_has_bounds = true;
        }
    }
}

/// Canonicalizes float zero for lower (`-0.0`) or upper (`+0.0`) bounds under
/// `ColumnOrder::TypeDefined`.
#[inline]
fn canonicalize_float_zero(
    physical_type: PhysicalType,
    logical_type: Option<LogicalType>,
    is_min: bool,
    buf: &mut [u8],
) {
    match physical_type {
        PhysicalType::Float => {
            if let Ok(arr) = <[u8; 4]>::try_from(&*buf)
                && f32::from_le_bytes(arr) == 0.0_f32
            {
                let z = if is_min { -0.0_f32 } else { 0.0_f32 };
                buf.copy_from_slice(&z.to_le_bytes());
            }
        }
        PhysicalType::Double => {
            if let Ok(arr) = <[u8; 8]>::try_from(&*buf)
                && f64::from_le_bytes(arr) == 0.0_f64
            {
                let z = if is_min { -0.0_f64 } else { 0.0_f64 };
                buf.copy_from_slice(&z.to_le_bytes());
            }
        }
        PhysicalType::FixedLenByteArray if logical_type == Some(LogicalType::Float16) => {
            if let Ok(arr) = <[u8; 2]>::try_from(&*buf)
                && Float16::from_le_bytes(arr).is_zero()
            {
                let bits = if is_min { 0x8000_u16 } else { 0x0000_u16 };
                buf.copy_from_slice(&bits.to_le_bytes());
            }
        }
        _ => {}
    }
}
