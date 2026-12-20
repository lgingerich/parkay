//! Row-group `Statistics`, `GeospatialStatistics`, and `ColumnIndex` accumulator.
//!
//! Shares canonical value ordering with `read::pruning` via [`crate::order`] so written
//! bounds, float `±0.0`/NaN handling, UTF-8/binary truncation, post-truncation
//! `BoundaryOrder`, and WKB `GEOMETRY` bounding boxes are sound by construction.

use std::cmp::Ordering;

use crate::order::{
    ValueOrder, cmp_encoded_bounds, resolve_deprecated_order, resolve_modern_order,
};
use crate::primitives::float16::Float16;
use crate::types::{BoundaryOrder, ColumnOrder, LogicalType, PhysicalType};

use super::dictionary::DictionaryTable;
use super::options::{CompatibilityProfile, StatisticsLevel};

/// Maximum nesting depth permitted when parsing ISO WKB geometry collections.
const WKB_MAX_DEPTH: usize = 64;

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

/// Planar bounding box emitted inside `GeospatialStatistics.bbox` (field 1) for `GEOMETRY`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GeospatialBbox {
    pub(crate) xmin: f64,
    pub(crate) xmax: f64,
    pub(crate) ymin: f64,
    pub(crate) ymax: f64,
    pub(crate) z_range: Option<(f64, f64)>,
    pub(crate) m_range: Option<(f64, f64)>,
}

/// Finalized `GeospatialStatistics` ready for `ColumnMetaData.geospatial_statistics` (field 17).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GeospatialStatsData {
    pub(crate) bbox: Option<GeospatialBbox>,
    pub(crate) geospatial_types: Vec<i32>,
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

/// Per-page statistics snapshot recorded when flushing a data page.
#[derive(Debug, Clone)]
struct RecordedPageStats {
    is_null_page: bool,
    min_value: Vec<u8>,
    max_value: Vec<u8>,
    null_count: u64,
    nan_count: u64,
}

/// Running `(min, max)` accumulator for one geospatial coordinate axis.
#[derive(Debug, Default)]
struct AxisRange {
    bounds: Option<(f64, f64)>,
}

impl AxisRange {
    #[inline]
    fn update(&mut self, value: f64) {
        if let Some((min_v, max_v)) = &mut self.bounds {
            if value < *min_v {
                *min_v = value;
            }
            if value > *max_v {
                *max_v = value;
            }
        } else {
            self.bounds = Some((value, value));
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.bounds = None;
    }
}

/// Geospatial WKB accumulator for `GEOMETRY` and `GEOGRAPHY` columns.
#[derive(Debug, Default)]
struct GeoAccumulator {
    malformed: bool,
    types: Vec<i32>,
    x: AxisRange,
    y: AxisRange,
    z: AxisRange,
    m: AxisRange,
}

impl GeoAccumulator {
    fn reset(&mut self) {
        self.malformed = false;
        self.types.clear();
        self.x.reset();
        self.y.reset();
        self.z.reset();
        self.m.reset();
    }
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
        let truncatable = match physical_type {
            PhysicalType::ByteArray => !matches!(logical_type, Some(LogicalType::Decimal { .. })),
            PhysicalType::FixedLenByteArray => !matches!(
                logical_type,
                Some(LogicalType::Decimal { .. } | LogicalType::Float16)
            ),
            _ => false,
        };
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
            self.update_geospatial_wkb(raw);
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
            self.update_geospatial_wkb(raw);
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
        // Specialized tight loops for hot fixed-width primitive types.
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
            let mut min_b = std::mem::take(&mut self.page_min_bytes);
            let mut max_b = std::mem::take(&mut self.page_max_bytes);
            if !self.is_float_ieee_total() {
                canonicalize_min_zero(self.physical_type, self.logical_type, &mut min_b);
                canonicalize_max_zero(self.physical_type, self.logical_type, &mut max_b);
            }
            self.merge_chunk_bounds(order, &min_b, &max_b);
            if self.level == StatisticsLevel::Page && !self.suppress_column_index {
                self.pages.push(RecordedPageStats {
                    is_null_page: false,
                    min_value: min_b,
                    max_value: max_b,
                    null_count: page_null_count,
                    nan_count: self.page_nan_count,
                });
            }
        } else if self.level == StatisticsLevel::Page && !self.suppress_column_index {
            self.pages.push(RecordedPageStats {
                is_null_page,
                min_value: Vec::new(),
                max_value: Vec::new(),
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
        let geo_stats = self.build_geospatial_statistics();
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

        let (min_value, is_min_value_exact, max_value, is_max_value_exact) =
            if self.chunk_has_bounds && self.order.is_some() {
                let mut min_raw = self.chunk_min_bytes.clone();
                let mut max_raw = self.chunk_max_bytes.clone();
                if !self.is_float_ieee_total() {
                    canonicalize_min_zero(self.physical_type, self.logical_type, &mut min_raw);
                    canonicalize_max_zero(self.physical_type, self.logical_type, &mut max_raw);
                }
                if self.is_truncatable_bytes()
                    && let Some(trunc_len) = self.stats_truncate_len
                {
                    let max_len = trunc_len as usize;
                    let (min_out, min_exact) = truncate_min(&min_raw, max_len, self.is_utf8());
                    let (max_out, max_exact) = match truncate_max(&max_raw, max_len, self.is_utf8())
                    {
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
            let (min_v, max_v) = if self.is_truncatable_bytes()
                && let Some(trunc_len) = self.col_index_truncate_len
            {
                let max_len = trunc_len as usize;
                let (lo, _) = truncate_min(&p.min_value, max_len, self.is_utf8());
                // If `max_value` is unincrementable, keep the exact untruncated value
                // (never `b""` on a non-null page!).
                let hi = match truncate_max(&p.max_value, max_len, self.is_utf8()) {
                    Some((v, _)) => v,
                    None => p.max_value.clone(),
                };
                (lo, hi)
            } else {
                (p.min_value.clone(), p.max_value.clone())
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

    fn build_geospatial_statistics(&self) -> Option<GeospatialStatsData> {
        if !(self.is_geometry() || self.is_geography())
            || self.geo.malformed
            || self.geo.types.is_empty()
        {
            return None;
        }
        let mut types = self.geo.types.clone();
        types.sort_unstable();
        types.dedup();
        // Planar bbox is sound for `GEOMETRY` only; omit for `GEOGRAPHY` (spherical/antimeridian).
        let bbox = if self.is_geometry()
            && let (Some((xmin, xmax)), Some((ymin, ymax))) = (self.geo.x.bounds, self.geo.y.bounds)
        {
            Some(GeospatialBbox {
                xmin,
                xmax,
                ymin,
                ymax,
                z_range: self.geo.z.bounds,
                m_range: self.geo.m.bounds,
            })
        } else {
            None
        };
        Some(GeospatialStatsData {
            bbox,
            geospatial_types: types,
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
    fn merge_chunk_bounds(&mut self, order: ValueOrder, min_b: &[u8], max_b: &[u8]) {
        if self.chunk_has_bounds {
            if cmp_encoded_bounds(order, min_b, &self.chunk_min_bytes) == Some(Ordering::Less) {
                self.chunk_min_bytes.clear();
                self.chunk_min_bytes.extend_from_slice(min_b);
            }
            if cmp_encoded_bounds(order, max_b, &self.chunk_max_bytes) == Some(Ordering::Greater) {
                self.chunk_max_bytes.clear();
                self.chunk_max_bytes.extend_from_slice(max_b);
            }
        } else {
            self.chunk_min_bytes.clear();
            self.chunk_min_bytes.extend_from_slice(min_b);
            self.chunk_max_bytes.clear();
            self.chunk_max_bytes.extend_from_slice(max_b);
            self.chunk_has_bounds = true;
        }
    }

    /// Parses one ISO WKB geometry value iteratively, updating `geo.types` and (for
    /// `GEOMETRY`) planar bounding-box coordinates. Fails closed (`geo.malformed = true`)
    /// on any invalid WKB payload.
    fn update_geospatial_wkb(&mut self, wkb: &[u8]) {
        if self.geo.malformed {
            return;
        }
        if !self.parse_wkb_inner(wkb) {
            self.geo.malformed = true;
        }
    }

    fn parse_wkb_inner(&mut self, wkb: &[u8]) -> bool {
        let mut cursor = WkbCursor { bytes: wkb, pos: 0 };
        let mut stack: Vec<u32> = Vec::with_capacity(8);
        stack.push(1);
        let mut saw_root = false;

        while let Some(remaining) = stack.last_mut() {
            if *remaining == 0 {
                stack.pop();
                continue;
            }
            *remaining -= 1;

            let Some(le) = cursor.read_byte_order() else {
                return false;
            };
            let Some(raw_type) = cursor.read_u32(le) else {
                return false;
            };
            let base = raw_type % 1000;
            let dim_mod = raw_type / 1000;
            if base == 0 || base > 7 || dim_mod > 3 {
                return false;
            }
            let has_z = dim_mod == 1 || dim_mod == 3;
            let has_m = dim_mod == 2 || dim_mod == 3;
            let coord_dims = 2 + usize::from(has_z) + usize::from(has_m);

            if !saw_root {
                saw_root = true;
                let code = raw_type.cast_signed();
                if !self.geo.types.contains(&code) {
                    self.geo.types.push(code);
                }
            }

            let ok = match base {
                1 => self.read_wkb_coords(&mut cursor, le, 1, coord_dims, has_z, has_m),
                2 => cursor.read_u32(le).is_some_and(|n| {
                    self.read_wkb_coords(&mut cursor, le, n as usize, coord_dims, has_z, has_m)
                }),
                3 => self.read_wkb_polygon(&mut cursor, le, coord_dims, has_z, has_m),
                4..=7 => match cursor.read_u32(le) {
                    Some(n)
                        if (n as usize).saturating_mul(5) <= cursor.remaining()
                            && stack.len() < WKB_MAX_DEPTH =>
                    {
                        stack.push(n);
                        true
                    }
                    _ => false,
                },
                _ => false,
            };
            if !ok {
                return false;
            }
        }
        cursor.remaining() == 0
    }

    fn read_wkb_polygon(
        &mut self,
        cursor: &mut WkbCursor<'_>,
        le: bool,
        coord_dims: usize,
        has_z: bool,
        has_m: bool,
    ) -> bool {
        let Some(num_rings) = cursor.read_u32(le) else {
            return false;
        };
        if (num_rings as usize).saturating_mul(4) > cursor.remaining() {
            return false;
        }
        for _ in 0..num_rings {
            let Some(num_pts) = cursor.read_u32(le) else {
                return false;
            };
            if !self.read_wkb_coords(cursor, le, num_pts as usize, coord_dims, has_z, has_m) {
                return false;
            }
        }
        true
    }

    fn read_wkb_coords(
        &mut self,
        cursor: &mut WkbCursor<'_>,
        le: bool,
        count: usize,
        coord_dims: usize,
        has_z: bool,
        has_m: bool,
    ) -> bool {
        let Some(needed_bytes) = count.checked_mul(coord_dims).and_then(|n| n.checked_mul(8))
        else {
            return false;
        };
        if needed_bytes > cursor.remaining() {
            return false;
        }
        if !self.is_geometry() {
            cursor.pos += needed_bytes;
            return true;
        }
        for _ in 0..count {
            let (Some(x), Some(y)) = (cursor.read_f64(le), cursor.read_f64(le)) else {
                return false;
            };
            if !x.is_nan() && !y.is_nan() {
                self.geo.x.update(x);
                self.geo.y.update(y);
            }
            if has_z {
                let Some(z) = cursor.read_f64(le) else {
                    return false;
                };
                if !z.is_nan() {
                    self.geo.z.update(z);
                }
            }
            if has_m {
                let Some(m) = cursor.read_f64(le) else {
                    return false;
                };
                if !m.is_nan() {
                    self.geo.m.update(m);
                }
            }
        }
        true
    }
}

struct WkbCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl WkbCursor<'_> {
    #[inline]
    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    #[inline]
    fn read_byte_order(&mut self) -> Option<bool> {
        let &b = self.bytes.get(self.pos)?;
        self.pos += 1;
        match b {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }

    #[inline]
    fn read_u32(&mut self, le: bool) -> Option<u32> {
        let slice: [u8; 4] = self.bytes.get(self.pos..self.pos + 4)?.try_into().ok()?;
        self.pos += 4;
        Some(if le {
            u32::from_le_bytes(slice)
        } else {
            u32::from_be_bytes(slice)
        })
    }

    #[inline]
    fn read_f64(&mut self, le: bool) -> Option<f64> {
        let slice: [u8; 8] = self.bytes.get(self.pos..self.pos + 8)?.try_into().ok()?;
        self.pos += 8;
        Some(if le {
            f64::from_le_bytes(slice)
        } else {
            f64::from_be_bytes(slice)
        })
    }
}

/// Canonicalizes `+0.0` to `-0.0` for lower bounds under `ColumnOrder::TypeDefined`.
#[inline]
fn canonicalize_min_zero(
    physical_type: PhysicalType,
    logical_type: Option<LogicalType>,
    buf: &mut [u8],
) {
    match physical_type {
        PhysicalType::Float => {
            if let Ok(arr) = <[u8; 4]>::try_from(&*buf)
                && f32::from_le_bytes(arr) == 0.0_f32
            {
                buf.copy_from_slice(&(-0.0_f32).to_le_bytes());
            }
        }
        PhysicalType::Double => {
            if let Ok(arr) = <[u8; 8]>::try_from(&*buf)
                && f64::from_le_bytes(arr) == 0.0_f64
            {
                buf.copy_from_slice(&(-0.0_f64).to_le_bytes());
            }
        }
        PhysicalType::FixedLenByteArray if logical_type == Some(LogicalType::Float16) => {
            if let Ok(arr) = <[u8; 2]>::try_from(&*buf)
                && Float16::from_le_bytes(arr).is_zero()
            {
                buf.copy_from_slice(&0x8000_u16.to_le_bytes());
            }
        }
        _ => {}
    }
}

/// Canonicalizes `-0.0` to `+0.0` for upper bounds under `ColumnOrder::TypeDefined`.
#[inline]
fn canonicalize_max_zero(
    physical_type: PhysicalType,
    logical_type: Option<LogicalType>,
    buf: &mut [u8],
) {
    match physical_type {
        PhysicalType::Float => {
            if let Ok(arr) = <[u8; 4]>::try_from(&*buf)
                && f32::from_le_bytes(arr) == 0.0_f32
            {
                buf.copy_from_slice(&0.0_f32.to_le_bytes());
            }
        }
        PhysicalType::Double => {
            if let Ok(arr) = <[u8; 8]>::try_from(&*buf)
                && f64::from_le_bytes(arr) == 0.0_f64
            {
                buf.copy_from_slice(&0.0_f64.to_le_bytes());
            }
        }
        PhysicalType::FixedLenByteArray if logical_type == Some(LogicalType::Float16) => {
            if let Ok(arr) = <[u8; 2]>::try_from(&*buf)
                && Float16::from_le_bytes(arr).is_zero()
            {
                buf.copy_from_slice(&0x0000_u16.to_le_bytes());
            }
        }
        _ => {}
    }
}

/// Truncates a lower bound `bytes` to at most `max_len` bytes, returning `(bound, is_exact)`.
///
/// Guarantees `bound <= bytes` in unsigned byte order, `bound.len() <= max_len`, and valid
/// UTF-8 when `is_utf8` is `true` and `bytes` is valid UTF-8.
pub(crate) fn truncate_min(bytes: &[u8], max_len: usize, is_utf8: bool) -> (Vec<u8>, bool) {
    if bytes.len() <= max_len {
        return (bytes.to_vec(), true);
    }
    if max_len == 0 {
        return (Vec::new(), false);
    }
    if !is_utf8 {
        return (bytes[..max_len].to_vec(), false);
    }
    let Ok(s) = std::str::from_utf8(bytes) else {
        return (bytes[..max_len].to_vec(), false);
    };
    let mut end = max_len;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    (s.as_bytes()[..end].to_vec(), false)
}

/// Truncates an upper bound `bytes` to at most `max_len` bytes, returning
/// `Some((bound, is_exact))` or `None` if no valid upper bound `> bytes` fits in `max_len`.
///
/// Guarantees `bound >= bytes` (strictly `>` when `!is_exact`), `bound.len() <= max_len`,
/// and valid UTF-8 when `is_utf8` is `true` and `bytes` is valid UTF-8 (skipping UTF-16
/// surrogates `U+D800..=U+DFFF` and backtracking when `U+10FFFF` or byte-length expansion
/// exceeds `max_len`).
pub(crate) fn truncate_max(bytes: &[u8], max_len: usize, is_utf8: bool) -> Option<(Vec<u8>, bool)> {
    if bytes.len() <= max_len {
        return Some((bytes.to_vec(), true));
    }
    if max_len == 0 {
        return None;
    }
    if !is_utf8 {
        return truncate_max_binary(bytes, max_len);
    }
    let Ok(s) = std::str::from_utf8(bytes) else {
        return truncate_max_binary(bytes, max_len);
    };
    let mut end = max_len;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    let prefix = &s[..end];
    let mut enc = [0_u8; 4];
    for (char_start, ch) in prefix.char_indices().rev() {
        let next_cp = match ch as u32 {
            0xD7FF => Some(0xE000_u32),
            0x10_FFFF => None,
            cp => Some(cp + 1),
        };
        if let Some(cp) = next_cp
            && let Some(next_ch) = char::from_u32(cp)
        {
            let encoded = next_ch.encode_utf8(&mut enc).as_bytes();
            if char_start + encoded.len() <= max_len {
                let mut out = Vec::with_capacity(char_start + encoded.len());
                out.extend_from_slice(&prefix.as_bytes()[..char_start]);
                out.extend_from_slice(encoded);
                return Some((out, false));
            }
        }
    }
    None
}

fn truncate_max_binary(bytes: &[u8], max_len: usize) -> Option<(Vec<u8>, bool)> {
    let mut out = bytes[..max_len].to_vec();
    for i in (0..out.len()).rev() {
        if out[i] < 0xFF {
            out[i] += 1;
            out.truncate(i + 1);
            return Some((out, false));
        }
    }
    None
}

/// Computes `ColumnIndex.boundary_order` strictly **after** page bound truncation.
///
/// All-null chunks return [`BoundaryOrder::Unordered`].
pub(crate) fn compute_boundary_order(
    order: ValueOrder,
    null_pages: &[bool],
    min_values: &[Vec<u8>],
    max_values: &[Vec<u8>],
) -> BoundaryOrder {
    let mut prev: Option<usize> = None;
    let mut is_ascending = true;
    let mut is_descending = true;

    for i in 0..null_pages.len() {
        if null_pages[i] {
            continue;
        }
        if let Some(p) = prev {
            let Some(min_cmp) = cmp_encoded_bounds(order, &min_values[p], &min_values[i]) else {
                return BoundaryOrder::Unordered;
            };
            let Some(max_cmp) = cmp_encoded_bounds(order, &max_values[p], &max_values[i]) else {
                return BoundaryOrder::Unordered;
            };
            if min_cmp == Ordering::Greater || max_cmp == Ordering::Greater {
                is_ascending = false;
            }
            if min_cmp == Ordering::Less || max_cmp == Ordering::Less {
                is_descending = false;
            }
            if !is_ascending && !is_descending {
                return BoundaryOrder::Unordered;
            }
        }
        prev = Some(i);
    }

    if prev.is_none() {
        return BoundaryOrder::Unordered;
    }
    if is_ascending {
        BoundaryOrder::Ascending
    } else if is_descending {
        BoundaryOrder::Descending
    } else {
        BoundaryOrder::Unordered
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn utf8_truncation_edge_cases() {
        // U+D7FF -> skips surrogates to U+E000 (both 3 bytes in UTF-8).
        let s = format!("a{}\u{D7FF}tail", "");
        let (hi, exact) = truncate_max(s.as_bytes(), 4, true).expect("incrementable");
        assert!(!exact);
        assert_eq!(std::str::from_utf8(&hi).unwrap(), "a\u{E000}");
        assert!(hi.as_slice() > s.as_bytes());

        // U+007F -> U+0080 expands 1 byte -> 2 bytes; if at end of budget, backtracks!
        let s_expand = "ab\x7fxyz";
        let (hi2, exact2) = truncate_max(s_expand.as_bytes(), 3, true).expect("backtracks to b->c");
        assert!(!exact2);
        assert_eq!(std::str::from_utf8(&hi2).unwrap(), "ac");
        assert!(hi2.as_slice() > s_expand.as_bytes());

        // Single U+007F at budget 1 -> cannot expand, unincrementable -> None.
        assert_eq!(truncate_max(b"\x7fxyz", 1, true), None);

        // U+10FFFF unincrementable -> None when no earlier char.
        let max_cp = "\u{10FFFF}tail";
        assert_eq!(truncate_max(max_cp.as_bytes(), 4, true), None);

        // Binary all-0xFF prefix -> unincrementable -> None.
        assert_eq!(truncate_max(&[0xFF, 0xFF, 0x01], 2, false), None);
        // Binary carry across trailing 0xFF.
        assert_eq!(
            truncate_max(&[0x01, 0xFF, 0x02], 2, false),
            Some((vec![0x02], false))
        );
    }

    #[test]
    fn post_truncation_boundary_order_catches_inversion() {
        // Page 0: ["aa_lo", "aa_zz"] -> truncated max (len 2) = "ab"
        // Page 1: ["aa_zz", "ab"]    -> max fits = "ab", wait:
        // Better: Page 0 max = "aaa1" (trunc len 2 -> "ab"), Page 1 max = "aa9" (trunc len 3? no, len 2 -> "ab").
        // Direct inversion case:
        // Page 0: min="a", max="aa1" -> trunc(2) max = "ab"
        // Page 1: min="aa2", max="aa" -> impossible, max >= min.
        // True inversion case:
        // Page 0: min="a", max="aa1" (len 3 -> trunc(2) = "ab")
        // Page 1: min="aa2", max="aa3" -> both trunc(2) max = "ab" (still <=).
        // True inversion when Page 1's max is unincrementable or shorter:
        // Page 0: min="a", max="aa1" -> trunc(2) max = "ab"
        // Page 1: min="aa2", max="aa\x7f" (len 3 -> trunc(2) = "ab")
        // Wait: Page 0 max="aa\x01" (trunc(2)="ab"), Page 1 min="aa\x02", max="aa\x7f"... still "ab".
        // What about Page 0 max="a\x001" (trunc(2)="a\x01") vs Page 1 max="a\x00" (impossible since Page 1 >= Page 0)?
        // Suppose Page 0: ["a", "a\x7f1"] (trunc(2) -> "b" because \x7f can't expand!)
        // Page 1: ["a\x7f2", "a\x7f3"] -> if Page 1 max is "a\x7f" (impossible), OR if Page 1 is ["a\x7f", "a\x7f"] (len 2, exact! "a\x7f" < "b"!)
        // YES! Untruncated: Page 0 ["a", "a\x7f1"] has max "a\x7f1", Page 1 ["a\x7f2", "a\x7f2"]... wait:
        // Page 0: min="a", max="a\x7f1" -> trunc(2) max = "b"!
        // Page 1: min="a\x7f2", max="a\x7f\x7f"? No, "a\x7f2" > "a\x7f1", so Page 1's max must be >= "a\x7f2".
        // What about Page 0: min="a", max="a\x7f1" (trunc(2)="b"), Page 1: min="a\x7f2", max="a\u{0080}" (len 3 -> trunc(2) = "b").
        // What about Page 0: min="a", max="a\x00\x01" (trunc(2)="a\x01"), Page 1: min="a\x00\x02", max="a\x00\x03"...
        // Actually: Page 0: ["a", "a\x7f1"] (trunc(2) max = "b"), Page 1: ["a\x7f1", "a\x7f1"] (same),
        // Page 0: ["a", "a\x7f1"] (trunc(2) max = "b"), Page 1: ["a\x80", "a\x80"]? Wait: in UTF-8, "a\u{0080}" is 3 bytes.
        // Look at binary: Page 0 max = [0x01, 0xFF, 0x01] (trunc(2) = [0x02]), Page 1 max = [0x01, 0xFF, 0x02] (trunc(2) = [0x02]).
        // Inversion happens when Page 0 truncates UP past Page 1's EXACT (untruncated) max!
        // Example: Page 0 max = [0x01, 0x00, 0x01] (len 3 -> trunc(2) = [0x01, 0x01]);
        //          Page 1 max = [0x01, 0x00, 0xFF] (len 3 -> trunc(2) = [0x01, 0x01]).
        // And when Page 0 max = [0x01, 0x01] (exact!) vs Page 1 max = [0x01, 0x00, 0x01] (wait, Page 0 > Page 1 -> Descending!).
        // Descending example!
        // Page 0: min=[0x01, 0x01], max=[0x01, 0x01] (exact, len 2)
        // Page 1: min=[0x01, 0x00, 0x01], max=[0x01, 0x00, 0x01] -> trunc(2) max = [0x01, 0x01], min = [0x01, 0x00] (still Descending).
        // Now Descending inversion!
        // Page 0: min=[0x01, 0x01], max=[0x01, 0x02] (exact)
        // Page 1: min=[0x01, 0x00], max=[0x01, 0x01, 0x01] -> untruncated: Page 0 max [0x01,0x02] > Page 1 max [0x01,0x01,0x01],
        //         trunc(2): Page 1 max becomes [0x01, 0x02] (equal).
        // Now make Page 1 max = [0x01, 0xFF, 0x01] and Page 0 max = [0x01, 0xFF, 0x02]? Both [0x02].
        // Make Page 1 max = [0x01, 0xFF, 0x01] (trunc(2)=[0x02]) and Page 0 max = [0x01, 0xFF] -> wait [0x01, 0xFF] < [0x01, 0xFF, 0x01].
        // Make Page 0 max = [0x02, 0x00] (exact), Page 1 max = [0x01, 0xFF, 0x01] (trunc(2)=[0x02] < [0x02, 0x00]).
        // Make Page 0 max = [0x02] (exact), Page 1 max = [0x01, 0xFF, 0x01] (trunc(2)=[0x02], equal).
        // Make Page 0: min=[0x01, 0x00, 0x01] (trunc(2)=[0x01, 0x00]), Page 1: min=[0x01, 0x00, 0x02] (trunc(2)=[0x01, 0x00]).
        // What about UTF-8 Descending inversion?
        // Page 0: min="a\x7f", max="a\x7f" (exact, len 2)
        // Page 1: min="a", max="a\x7e1" -> trunc(2) max="a\x7f".
        // Now Page 0: min="aa", max="a~" (exact, "a\x7e", len 2)
        // Page 1: min="a", max="a\x7d1" -> trunc(2) max="a\x7e".
        // Now Page 0: min="b", max="b" (len 1), Page 1: min="a", max="a\x7f1" -> trunc(2) max="b"!
        // Now Page 0: min="a\u{0080}", max="a\u{0080}" (len 3 -> trunc(2) min="a", max="b"!)
        // Wait: "a\x7f1" < "a\u{0080}"!
        // Look at UTF-8: Page 0 = ["a\x7f1", "a\x7f1"] (trunc(2) min="a\x7f", max="b");
        //               Page 1 = ["a\u{0080}", "a\u{0080}"] (trunc(2) min="a" < "a\x7f"!!).
        // BINGO!! Page 0 min="a\x7f1" < Page 1 min="a\u{0080}" (ASCENDING before truncation!),
        // but after truncating to 2 bytes:
        // Page 0 min = "a\x7f" (2 bytes), Page 1 min = "a" (1 byte, backed off multi-byte char!)
        // "a\x7f" > "a" -> INVERTED!!
        let mut acc = StatsAccumulator::new(
            PhysicalType::ByteArray,
            Some(LogicalType::String),
            None,
            ColumnOrder::TypeDefined,
            CompatibilityProfile::Modern,
            StatisticsLevel::Page,
            Some(2),
            Some(2),
            1024 * 1024,
        );
        acc.update_bytes("a\x7f1".as_bytes());
        acc.finish_page(0, None);
        acc.update_bytes("a\u{0080}".as_bytes());
        acc.finish_page(0, None);
        acc.update_bytes(b"cc");
        acc.finish_page(0, None);
        let (_, col_idx, _) = acc.finish_chunk(false, 0);
        let ci = col_idx.expect("column index emitted");
        assert_eq!(ci.min_values[0], b"a\x7f");
        assert_eq!(ci.min_values[1], b"a");
        assert_eq!(ci.min_values[2], b"cc");
        assert_eq!(ci.boundary_order, BoundaryOrder::Unordered);
    }

    proptest! {
        #[test]
        fn proptest_utf8_truncation_soundness(
            s in "\\PC{0,80}",
            max_len in 0_usize..32,
        ) {
            let bytes = s.as_bytes();
            let (lo, lo_exact) = truncate_min(bytes, max_len, true);
            prop_assert!(lo.len() <= max_len);
            prop_assert!(std::str::from_utf8(&lo).is_ok());
            prop_assert!(lo.as_slice() <= bytes);
            if lo_exact {
                prop_assert_eq!(lo.as_slice(), bytes);
            }
            if let Some((hi, hi_exact)) = truncate_max(bytes, max_len, true) {
                prop_assert!(hi.len() <= max_len);
                prop_assert!(std::str::from_utf8(&hi).is_ok());
                prop_assert!(hi.as_slice() >= bytes);
                if hi_exact {
                    prop_assert_eq!(hi.as_slice(), bytes);
                } else {
                    prop_assert!(hi.as_slice() > bytes);
                }
            }
        }

        #[test]
        fn proptest_binary_truncation_soundness(
            bytes in prop::collection::vec(any::<u8>(), 0..80),
            max_len in 0_usize..32,
        ) {
            let (lo, lo_exact) = truncate_min(&bytes, max_len, false);
            prop_assert!(lo.len() <= max_len);
            prop_assert!(lo.as_slice() <= bytes.as_slice());
            if lo_exact {
                prop_assert_eq!(lo.as_slice(), bytes.as_slice());
            }
            if let Some((hi, hi_exact)) = truncate_max(&bytes, max_len, false) {
                prop_assert!(hi.len() <= max_len);
                prop_assert!(hi.as_slice() >= bytes.as_slice());
                if hi_exact {
                    prop_assert_eq!(hi.as_slice(), bytes.as_slice());
                } else {
                    prop_assert!(hi.as_slice() > bytes.as_slice());
                }
            }
        }
    }
}
