//! Row-group statistics, Bloom filter, and page-index pruning.

use std::cmp::Ordering;
use std::ops::Range;

use super::bloom::BloomFilter;
use super::column_index::ColumnIndex;
use super::offset_index::OffsetIndex;
use super::predicate::{FloatOrder, Predicate, PruneResult, Value};
use super::trust::{
    ValueOrder, is_buggy_deprecated_writer, resolve_deprecated_order, resolve_modern_order,
};
use crate::errors::IndexError;
use crate::metadata::{BoundingBox, GeospatialStatistics, Metadata, Node, Statistics};
use crate::primitives::float16::Float16;
use crate::types::{BoundaryOrder, ColumnOrder, LogicalType, PhysicalType};

/// Maximum `Predicate::In` cardinality probed against a Bloom filter before short-
/// circuiting to [`PruneResult::MayMatch`].
const BLOOM_IN_SET_MAX: usize = 100;

/// Caller-owned reusable buffer of per-page [`PruneResult`] values populated by
/// [`ColumnPruner::prune_pages`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PageSelection {
    results: Vec<PruneResult>,
    excluded_count: u32,
    all_match_count: u32,
}

impl PageSelection {
    /// Creates an empty, reusable `PageSelection` buffer.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            results: Vec::new(),
            excluded_count: 0,
            all_match_count: 0,
        }
    }

    /// Number of pages in the current selection.
    #[must_use]
    pub fn page_count(&self) -> u32 {
        debug_assert!(u32::try_from(self.results.len()).is_ok());
        self.results.len() as u32
    }

    /// Per-page pruning outcomes in page order.
    #[must_use]
    pub fn results(&self) -> &[PruneResult] {
        &self.results
    }

    /// Number of pages whose outcome is [`PruneResult::Exclude`].
    #[must_use]
    pub const fn excluded_count(&self) -> u32 {
        self.excluded_count
    }

    /// Returns `true` when zero pages were excluded (`excluded_count() == 0`), allowing
    /// a scanner to skip per-page selection overhead and read the chunk sequentially.
    #[must_use]
    pub const fn all_kept(&self) -> bool {
        self.excluded_count == 0
    }

    /// Returns `true` when every page in the selection is [`PruneResult::Exclude`].
    #[must_use]
    pub fn all_excluded(&self) -> bool {
        self.excluded_count == self.page_count()
    }

    /// Returns `true` when every page in the selection is [`PruneResult::AllMatch`].
    #[must_use]
    pub fn all_match(&self) -> bool {
        self.all_match_count == self.page_count()
    }

    fn clear(&mut self) {
        self.results.clear();
        self.excluded_count = 0;
        self.all_match_count = 0;
    }

    fn push(&mut self, result: PruneResult) {
        match result {
            PruneResult::Exclude => self.excluded_count += 1,
            PruneResult::AllMatch => self.all_match_count += 1,
            PruneResult::MayMatch => {}
        }
        self.results.push(result);
    }

    fn push_n(&mut self, count: u32, result: PruneResult) {
        if count == 0 {
            return;
        }
        match result {
            PruneResult::Exclude => self.excluded_count += count,
            PruneResult::AllMatch => self.all_match_count += count,
            PruneResult::MayMatch => {}
        }
        self.results
            .resize(self.results.len() + count as usize, result);
    }
}

/// Borrowed page-index inputs passed through internal page-pruning helpers.
struct PageIndexView<'a> {
    column_index: &'a ColumnIndex,
    offset_index: &'a OffsetIndex,
    row_group_row_count: u64,
}

/// Statistics view of one prunable unit (a row group or a single data page).
struct UnitStats<'a> {
    row_count: u64,
    is_all_null: bool,
    null_count: Option<u64>,
    nan_count: Option<u64>,
    min_bytes: Option<&'a [u8]>,
    max_bytes: Option<&'a [u8]>,
    min_is_exact: Option<bool>,
    max_is_exact: Option<bool>,
    order: Option<ValueOrder>,
}

/// Precomputed statistics trust policy and ordering for one leaf column.
///
/// Construct once per column from its schema [`Node`], file [`ColumnOrder`], and
/// `created_by` string, then reuse across every row group, page index, and Bloom filter
/// for that column.
#[derive(Debug, Clone, Copy)]
pub struct ColumnPruner {
    physical_type: Option<PhysicalType>,
    type_length: Option<u32>,
    flags: u8,
    float_order: FloatOrder,
    modern_order: Option<ValueOrder>,
    deprecated_order: Option<ValueOrder>,
}

impl ColumnPruner {
    const FLAG_REPEATED: u8 = 1 << 0;
    const FLAG_NON_NULLABLE: u8 = 1 << 1;
    const FLAG_FLOAT16: u8 = 1 << 2;
    const FLAG_BYTE_ARRAY_DECIMAL: u8 = 1 << 3;
    const FLAG_GEOMETRY: u8 = 1 << 4;
    const FLAG_GEOGRAPHY: u8 = 1 << 5;

    /// Builds a pruner for `node` using the file's `column_order` for that leaf column
    /// and the file's `created_by` writer string.
    #[must_use]
    pub fn new(
        node: Node<'_>,
        column_order: Option<ColumnOrder>,
        created_by: Option<&str>,
    ) -> Self {
        let physical_type = node.physical_type();
        let logical_type = node.logical_type();
        let type_length = node.type_length();
        let mut flags = 0_u8;
        if node.repetition_level_max() > 0 {
            flags |= Self::FLAG_REPEATED;
        }
        if node.definition_level_max() == 0 {
            flags |= Self::FLAG_NON_NULLABLE;
        }
        if physical_type == Some(PhysicalType::FixedLenByteArray)
            && logical_type == Some(LogicalType::Float16)
            && type_length == Some(2)
        {
            flags |= Self::FLAG_FLOAT16;
        }
        if physical_type == Some(PhysicalType::ByteArray)
            && matches!(logical_type, Some(LogicalType::Decimal { .. }))
        {
            flags |= Self::FLAG_BYTE_ARRAY_DECIMAL;
        }
        if physical_type == Some(PhysicalType::ByteArray) {
            match logical_type {
                Some(LogicalType::Geometry) => flags |= Self::FLAG_GEOMETRY,
                Some(LogicalType::Geography { .. }) => flags |= Self::FLAG_GEOGRAPHY,
                _ => {}
            }
        }

        let modern_order = physical_type
            .and_then(|phys| resolve_modern_order(phys, logical_type, type_length, column_order));
        let deprecated_order = if is_buggy_deprecated_writer(created_by) {
            None
        } else {
            physical_type.and_then(|phys| resolve_deprecated_order(phys, logical_type))
        };

        Self {
            physical_type,
            type_length,
            flags,
            float_order: FloatOrder::Sql,
            modern_order,
            deprecated_order,
        }
    }

    /// Configures floating-point comparison semantics (`FLOAT`, `DOUBLE`, `FLOAT16`) for
    /// statistics, page-index, and Bloom-filter pruning.
    ///
    /// Defaults to [`FloatOrder::Sql`]. Set to [`FloatOrder::Total`] for exact IEEE 754
    /// `totalOrder` semantics (`-NaN < -∞ < ... < -0.0 < +0.0 < ... < +∞ < +NaN`).
    #[must_use]
    pub const fn with_float_order(mut self, float_order: FloatOrder) -> Self {
        self.float_order = float_order;
        self
    }

    /// Floating-point comparison semantics active on this pruner.
    #[must_use]
    pub const fn float_order(&self) -> FloatOrder {
        self.float_order
    }

    const fn is_repeated(&self) -> bool {
        self.flags & Self::FLAG_REPEATED != 0
    }

    const fn is_non_nullable(&self) -> bool {
        self.flags & Self::FLAG_NON_NULLABLE != 0
    }

    const fn is_float16(&self) -> bool {
        self.flags & Self::FLAG_FLOAT16 != 0
    }

    const fn is_byte_array_decimal(&self) -> bool {
        self.flags & Self::FLAG_BYTE_ARRAY_DECIMAL != 0
    }

    const fn is_geospatial(&self) -> bool {
        self.flags & (Self::FLAG_GEOMETRY | Self::FLAG_GEOGRAPHY) != 0
    }

    const fn is_geography(&self) -> bool {
        self.flags & Self::FLAG_GEOGRAPHY != 0
    }

    /// Evaluates `predicate` against a row group's column chunk [`Statistics`].
    ///
    /// Returns [`PruneResult::Exclude`] only when zero rows can match and
    /// [`PruneResult::AllMatch`] only when every row is guaranteed to match; otherwise
    /// returns [`PruneResult::MayMatch`].
    #[must_use]
    pub fn prune_row_group(
        &self,
        stats: &Statistics,
        metadata: &Metadata,
        facts: &crate::metadata::ChunkFacts,
        row_group_row_count: u64,
        predicate: &Predicate<'_>,
    ) -> PruneResult {
        let order = if stats.bounds_are_deprecated() {
            self.deprecated_order
        } else {
            self.modern_order
        };
        let unit = UnitStats {
            row_count: row_group_row_count,
            is_all_null: false,
            null_count: stats.null_count(),
            nan_count: stats.nan_count(),
            min_bytes: stats.min(metadata, facts),
            max_bytes: stats.max(metadata, facts),
            min_is_exact: stats.min_is_exact(),
            max_is_exact: stats.max_is_exact(),
            order,
        };
        self.prune_unit(&unit, predicate, false)
    }

    /// Evaluates a bounding-box intersection query against a geospatial column chunk's
    /// [`GeospatialStatistics`].
    ///
    /// Returns [`PruneResult::Exclude`] only when zero geometries in the row group can
    /// intersect `query` (supporting antimeridian wraparound `xmin > xmax` and
    /// `±180°` seam touching on [`LogicalType::Geography`] columns); otherwise returns
    /// [`PruneResult::MayMatch`]. Because bounding boxes over-approximate geometries,
    /// this method never returns [`PruneResult::AllMatch`]. Any `NaN` bound, inverted
    /// axis (including `xmin > xmax` on planar [`LogicalType::Geometry`]), non-finite
    /// wraparound bound, missing bounding box, or non-geospatial column fails closed to
    /// [`PruneResult::MayMatch`].
    #[must_use]
    pub fn prune_row_group_bbox(
        &self,
        geo_stats: &GeospatialStatistics,
        stats: Option<&Statistics>,
        row_group_row_count: u64,
        query: &BoundingBox,
    ) -> PruneResult {
        if !self.is_geospatial() {
            return PruneResult::MayMatch;
        }
        if row_group_row_count == 0 {
            return PruneResult::Exclude;
        }
        if !self.is_repeated()
            && stats.and_then(Statistics::null_count) == Some(row_group_row_count)
        {
            return PruneResult::Exclude;
        }
        let Some(bbox) = geo_stats.bbox() else {
            return PruneResult::MayMatch;
        };
        let is_geography = self.is_geography();
        if !bbox_is_valid(&bbox, is_geography) || !bbox_is_valid(query, is_geography) {
            return PruneResult::MayMatch;
        }
        if bbox_disjoint_1d(bbox.ymin(), bbox.ymax(), query.ymin(), query.ymax()) {
            return PruneResult::Exclude;
        }
        let x_disjoint = if is_geography {
            bbox_disjoint_x_geography(bbox.xmin(), bbox.xmax(), query.xmin(), query.xmax())
        } else {
            bbox_disjoint_1d(bbox.xmin(), bbox.xmax(), query.xmin(), query.xmax())
        };
        if x_disjoint {
            return PruneResult::Exclude;
        }
        if let (Some(s_zmin), Some(s_zmax), Some(q_zmin), Some(q_zmax)) =
            (bbox.zmin(), bbox.zmax(), query.zmin(), query.zmax())
            && bbox_disjoint_1d(s_zmin, s_zmax, q_zmin, q_zmax)
        {
            return PruneResult::Exclude;
        }
        if let (Some(s_mmin), Some(s_mmax), Some(q_mmin), Some(q_mmax)) =
            (bbox.mmin(), bbox.mmax(), query.mmin(), query.mmax())
            && bbox_disjoint_1d(s_mmin, s_mmax, q_mmin, q_mmax)
        {
            return PruneResult::Exclude;
        }
        PruneResult::MayMatch
    }

    /// Evaluates `predicate` against a column chunk's [`BloomFilter`].
    ///
    /// Supports [`Predicate::Eq`] and [`Predicate::In`] (short-circuiting `In` sets
    /// larger than 100 values to [`PruneResult::MayMatch`]). Never returns
    /// [`PruneResult::AllMatch`].
    #[must_use]
    pub fn prune_bloom(&self, bloom: &BloomFilter<'_>, predicate: &Predicate<'_>) -> PruneResult {
        match predicate {
            Predicate::Eq(value) => match self.bloom_might_contain(bloom, *value) {
                Some(false) => PruneResult::Exclude,
                Some(true) | None => PruneResult::MayMatch,
            },
            Predicate::In(values) => {
                if values.is_empty() {
                    return PruneResult::Exclude;
                }
                if values.len() > BLOOM_IN_SET_MAX {
                    return PruneResult::MayMatch;
                }
                for &value in *values {
                    match self.bloom_might_contain(bloom, value) {
                        Some(false) => {}
                        Some(true) | None => return PruneResult::MayMatch,
                    }
                }
                PruneResult::Exclude
            }
            _ => PruneResult::MayMatch,
        }
    }

    /// Evaluates `predicate` against every page described by `column_index` and
    /// `offset_index`, writing per-page outcomes into the caller-owned `out` buffer.
    ///
    /// # Errors
    ///
    /// Returns [`IndexError::PageCountMismatch`] if `column_index` and `offset_index`
    /// report different page counts.
    pub fn prune_pages(
        &self,
        column_index: &ColumnIndex,
        offset_index: &OffsetIndex,
        row_group_row_count: u64,
        predicate: &Predicate<'_>,
        out: &mut PageSelection,
    ) -> Result<(), IndexError> {
        out.clear();
        let ci_pages = column_index.page_count();
        let oi_pages = offset_index.page_count();
        if ci_pages != oi_pages {
            return Err(IndexError::PageCountMismatch {
                column_index: ci_pages,
                offset_index: oi_pages,
            });
        }

        out.results.reserve(ci_pages as usize);
        let order = self.modern_order;
        let literals_valid = match predicate {
            Predicate::IsNull | Predicate::IsNotNull => true,
            _ => self.physical_type.is_some_and(|physical_type| {
                predicate_matches_physical_type(predicate, physical_type)
            }),
        };
        let view = PageIndexView {
            column_index,
            offset_index,
            row_group_row_count,
        };
        if ci_pages > 0
            && literals_valid
            && !column_index.has_null_pages()
            && matches!(
                column_index.boundary_order(),
                BoundaryOrder::Ascending | BoundaryOrder::Descending
            )
            && let Some(resolved_order) = order
            && self.try_prune_pages_sorted(&view, predicate, resolved_order, out)
        {
            return Ok(());
        }

        out.clear();
        self.prune_page_range_linear(&view, 0..ci_pages, predicate, order, literals_valid, out);
        Ok(())
    }

    fn prune_page_range_linear(
        &self,
        view: &PageIndexView<'_>,
        range: Range<u32>,
        predicate: &Predicate<'_>,
        order: Option<ValueOrder>,
        literals_valid: bool,
        out: &mut PageSelection,
    ) {
        let effective_order = if literals_valid { order } else { None };
        for page in range {
            let Some(row_range) = view
                .offset_index
                .page_row_range(page, view.row_group_row_count)
            else {
                out.push(PruneResult::MayMatch);
                continue;
            };
            let unit = UnitStats {
                row_count: row_range.end - row_range.start,
                is_all_null: view.column_index.is_null_page(page),
                null_count: view.column_index.null_count(page),
                nan_count: view.column_index.nan_count(page),
                min_bytes: view.column_index.min_value(page),
                max_bytes: view.column_index.max_value(page),
                min_is_exact: None,
                max_is_exact: None,
                order: effective_order,
            };
            out.push(self.prune_unit(&unit, predicate, literals_valid));
        }
    }

    fn try_prune_pages_sorted(
        &self,
        view: &PageIndexView<'_>,
        predicate: &Predicate<'_>,
        order: ValueOrder,
        out: &mut PageSelection,
    ) -> bool {
        let page_count = view.column_index.page_count();
        let ascending = match view.column_index.boundary_order() {
            BoundaryOrder::Ascending => true,
            BoundaryOrder::Descending => false,
            BoundaryOrder::Unordered => return false,
        };
        if !matches!(
            predicate,
            Predicate::Eq(_)
                | Predicate::Lt(_)
                | Predicate::LtEq(_)
                | Predicate::Gt(_)
                | Predicate::GtEq(_)
                | Predicate::Between { .. }
        ) {
            return false;
        }
        // `OffsetIndex` guarantees strictly increasing `first_row_index`, so verifying the
        // last page in O(1) ensures every page has a valid non-empty row range.
        let Some(last_range) = view
            .offset_index
            .page_row_range(page_count - 1, view.row_group_row_count)
        else {
            return false;
        };
        if last_range.is_empty() {
            return false;
        }

        let Some(plan) = self.plan_sorted_pages(view.column_index, ascending, predicate, order)
        else {
            return false;
        };

        let needs_nan_check = match order {
            ValueOrder::Float { ieee_total }
            | ValueOrder::Double { ieee_total }
            | ValueOrder::Float16 { ieee_total } => {
                !(self.float_order == FloatOrder::Total && ieee_total)
            }
            _ => false,
        };
        out.push_n(plan.excl_prefix_end, PruneResult::Exclude);
        self.prune_page_range_linear(
            view,
            plan.excl_prefix_end..plan.all_start,
            predicate,
            Some(order),
            true,
            out,
        );
        self.fill_all_match_band(view, plan.all_start..plan.all_end, needs_nan_check, out);
        self.prune_page_range_linear(
            view,
            plan.all_end..plan.excl_suffix_start,
            predicate,
            Some(order),
            true,
            out,
        );
        out.push_n(page_count - plan.excl_suffix_start, PruneResult::Exclude);
        debug_assert_eq!(out.page_count(), page_count);
        true
    }

    fn plan_sorted_pages<'a>(
        &self,
        column_index: &'a ColumnIndex,
        ascending: bool,
        predicate: &Predicate<'a>,
        order: ValueOrder,
    ) -> Option<SortedPlan> {
        let type_length = self.type_length;
        dispatch_value_order!(
            'a,
            order,
            type_length,
            ordered: |decode, extract, cmp| plan_sorted_ordered(
                column_index,
                ascending,
                predicate,
                decode,
                extract,
                cmp,
            ),
            unsigned_bytes: |check_len| plan_sorted_ordered(
                column_index,
                ascending,
                predicate,
                check_len,
                |v| extract_bytes(v, type_length),
                Ord::cmp,
            ),
            float: |F, ieee_total| {
                plan_sorted_float::<F>(
                    column_index,
                    ascending,
                    ieee_total,
                    self.float_order,
                    predicate,
                )
            },
        )
    }

    fn fill_all_match_band(
        &self,
        view: &PageIndexView<'_>,
        range: Range<u32>,
        is_float: bool,
        out: &mut PageSelection,
    ) {
        let count = range.end - range.start;
        if count == 0 {
            return;
        }
        let has_null_counts = view.column_index.null_count(0).is_some();
        let has_nan_counts = is_float && view.column_index.nan_count(0).is_some();

        // Bulk-fill when per-page null/NaN counts cannot alter the outcome.
        if !is_float {
            if self.is_non_nullable() && (!has_null_counts || self.is_repeated()) {
                out.push_n(count, PruneResult::AllMatch);
                return;
            }
            if !self.is_non_nullable() && !has_null_counts {
                out.push_n(count, PruneResult::MayMatch);
                return;
            }
        } else if !has_nan_counts && (!has_null_counts || self.is_repeated()) {
            out.push_n(count, PruneResult::MayMatch);
            return;
        }

        // Check per-page null/NaN counts without decoding or comparing min/max bounds.
        for page in range {
            let Some(row_range) = view
                .offset_index
                .page_row_range(page, view.row_group_row_count)
            else {
                out.push(PruneResult::MayMatch);
                continue;
            };
            let row_count = row_range.end - row_range.start;
            let null_count = view.column_index.null_count(page);
            if !self.is_repeated() && null_count == Some(row_count) {
                out.push(PruneResult::Exclude);
                continue;
            }
            let has_no_nulls = self.is_non_nullable() || null_count == Some(0);
            if !is_float {
                out.push(if has_no_nulls {
                    PruneResult::AllMatch
                } else {
                    PruneResult::MayMatch
                });
                continue;
            }
            let nan_count = view.column_index.nan_count(page);
            let non_null_count = if self.is_repeated() {
                None
            } else if self.is_non_nullable() {
                Some(row_count)
            } else {
                null_count.and_then(|n| row_count.checked_sub(n))
            };
            let all_nans =
                nan_count.is_some_and(|nans| non_null_count.is_some_and(|nn| nn > 0 && nans == nn));
            if all_nans {
                out.push(PruneResult::Exclude);
            } else if has_no_nulls && nan_count == Some(0) {
                out.push(PruneResult::AllMatch);
            } else {
                out.push(PruneResult::MayMatch);
            }
        }
    }

    fn bloom_might_contain(&self, bloom: &BloomFilter<'_>, value: Value<'_>) -> Option<bool> {
        let physical_type = self.physical_type?;
        if value.physical_type() != physical_type {
            return None;
        }
        match value {
            // Parquet does not define Bloom filters for BOOLEAN.
            Value::Boolean(_) => Some(true),
            Value::Int32(v) => Some(bloom.might_contain_i32(v)),
            Value::Int64(v) => Some(bloom.might_contain_i64(v)),
            Value::Float(v) => Some(bloom_probe_float(
                bloom,
                self.float_order,
                v.is_nan(),
                v == 0.0,
                &v.to_le_bytes(),
                &0.0_f32.to_le_bytes(),
                &(-0.0_f32).to_le_bytes(),
            )),
            Value::Double(v) => Some(bloom_probe_float(
                bloom,
                self.float_order,
                v.is_nan(),
                v == 0.0,
                &v.to_le_bytes(),
                &0.0_f64.to_le_bytes(),
                &(-0.0_f64).to_le_bytes(),
            )),
            Value::ByteArray(bytes) => {
                // Variable-width decimal bytes are not canonically unique across widths.
                if self.is_byte_array_decimal() {
                    return Some(true);
                }
                Some(bloom.might_contain_bytes(bytes))
            }
            Value::FixedLenByteArray(bytes) => {
                if let Some(expected_len) = self.type_length
                    && bytes.len() != expected_len as usize
                {
                    return None;
                }
                if self.is_float16() {
                    let f16 = decode_le(bytes, Float16::from_le_bytes)?;
                    return Some(bloom_probe_float(
                        bloom,
                        self.float_order,
                        f16.is_nan(),
                        f16.is_zero(),
                        bytes,
                        &0x0000_u16.to_le_bytes(),
                        &0x8000_u16.to_le_bytes(),
                    ));
                }
                Some(bloom.might_contain_bytes(bytes))
            }
            Value::Int96(bytes) => Some(bloom.might_contain_bytes(&bytes)),
        }
    }

    fn prune_unit<'a>(
        &self,
        unit: &UnitStats<'a>,
        predicate: &Predicate<'a>,
        literals_prevalidated: bool,
    ) -> PruneResult {
        let Some(physical_type) = self.physical_type else {
            return PruneResult::MayMatch;
        };
        if unit.row_count == 0 {
            return PruneResult::Exclude;
        }

        // On repeated columns, `null_count` counts leaf slots rather than top-level rows,
        // so never compare `null_count == row_count` on repeated columns.
        let all_null =
            unit.is_all_null || (!self.is_repeated() && unit.null_count == Some(unit.row_count));
        let has_no_nulls = !all_null && (self.is_non_nullable() || unit.null_count == Some(0));

        match predicate {
            Predicate::IsNull => {
                if all_null {
                    PruneResult::AllMatch
                } else if has_no_nulls {
                    PruneResult::Exclude
                } else {
                    PruneResult::MayMatch
                }
            }
            Predicate::IsNotNull => {
                if all_null {
                    PruneResult::Exclude
                } else if has_no_nulls {
                    PruneResult::AllMatch
                } else {
                    PruneResult::MayMatch
                }
            }
            _ => {
                if all_null {
                    return PruneResult::Exclude;
                }
                if matches!(
                    predicate,
                    Predicate::In([]) | Predicate::InIgnoreAsciiCase([])
                ) {
                    return PruneResult::Exclude;
                }
                let non_null_count = if self.is_repeated() {
                    None
                } else if self.is_non_nullable() {
                    Some(unit.row_count)
                } else {
                    unit.null_count.and_then(|n| unit.row_count.checked_sub(n))
                };
                let non_null_result = self.prune_non_null(
                    physical_type,
                    unit,
                    non_null_count,
                    predicate,
                    literals_prevalidated,
                );
                match non_null_result {
                    PruneResult::Exclude => PruneResult::Exclude,
                    PruneResult::AllMatch if has_no_nulls => PruneResult::AllMatch,
                    PruneResult::AllMatch | PruneResult::MayMatch => PruneResult::MayMatch,
                }
            }
        }
    }

    fn prune_non_null<'a>(
        &self,
        physical_type: PhysicalType,
        unit: &UnitStats<'a>,
        non_null_count: Option<u64>,
        predicate: &Predicate<'a>,
        literals_prevalidated: bool,
    ) -> PruneResult {
        let Some(order) = unit.order else {
            return PruneResult::MayMatch;
        };
        if !literals_prevalidated && !predicate_matches_physical_type(predicate, physical_type) {
            return PruneResult::MayMatch;
        }

        let exact = unit.min_is_exact != Some(false) && unit.max_is_exact != Some(false);
        let type_length = self.type_length;
        dispatch_value_order!(
            'a,
            order,
            type_length,
            ordered: |decode, extract, cmp| prune_ordered(
                unit.min_bytes,
                unit.max_bytes,
                exact,
                predicate,
                decode,
                extract,
                cmp,
            ),
            unsigned_bytes: |check_len| {
                if let Some(result) = prune_unsigned_bytes_pattern(unit, predicate, check_len) {
                    result
                } else {
                    prune_ord(unit, exact, predicate, check_len, |v| {
                        extract_bytes(v, type_length)
                    })
                }
            },
            float: |F, ieee_total| {
                prune_float::<F>(
                    unit,
                    non_null_count,
                    exact,
                    ieee_total,
                    self.float_order,
                    predicate,
                )
            },
        )
    }
}

/// Dispatches a [`ValueOrder`] across its canonical byte decoder, literal extractor, and
/// comparator, shared between linear statistics pruning and sorted `ColumnIndex` planning.
macro_rules! dispatch_value_order {
    (
        $lt:lifetime,
        $order:expr,
        $type_length:expr,
        ordered: |$decode:ident, $extract:ident, $cmp:ident| $ordered:expr,
        unsigned_bytes: |$ub_check_len:ident| $unsigned_bytes:expr,
        float: |$float_ty:ident, $ieee_total:ident| $float_arm:expr $(,)?
    ) => {{
        let type_length = $type_length;
        let check_len = |b: &$lt [u8]| match type_length {
            Some(len) if b.len() != len as usize => None,
            _ => Some(b),
        };
        macro_rules! on_ordered {
            ($d:expr, $e:expr, $c:expr) => {{
                let $decode = $d;
                let $extract = $e;
                let $cmp = $c;
                $ordered
            }};
        }
        macro_rules! on_le {
            ($from_le:path, $pat:pat => $val:expr) => {
                on_ordered!(
                    |b: &[u8]| decode_le(b, $from_le),
                    |v| match v {
                        $pat => Some($val),
                        _ => None,
                    },
                    |a, b| Ord::cmp(&a, &b)
                )
            };
        }
        match $order {
            ValueOrder::Boolean => on_ordered!(
                |b: &[u8]| match b {
                    [0] => Some(false),
                    [1] => Some(true),
                    _ => None,
                },
                |v| match v {
                    Value::Boolean(b) => Some(b),
                    _ => None,
                },
                |a, b| Ord::cmp(&a, &b)
            ),
            ValueOrder::SignedInt32 => on_le!(i32::from_le_bytes, Value::Int32(n) => n),
            ValueOrder::UnsignedInt32 => {
                on_le!(u32::from_le_bytes, Value::Int32(n) => n.cast_unsigned())
            }
            ValueOrder::SignedInt64 => on_le!(i64::from_le_bytes, Value::Int64(n) => n),
            ValueOrder::UnsignedInt64 => {
                on_le!(u64::from_le_bytes, Value::Int64(n) => n.cast_unsigned())
            }
            ValueOrder::Float {
                ieee_total: $ieee_total,
            } => {
                type $float_ty = f32;
                $float_arm
            }
            ValueOrder::Double {
                ieee_total: $ieee_total,
            } => {
                type $float_ty = f64;
                $float_arm
            }
            ValueOrder::Float16 {
                ieee_total: $ieee_total,
            } => {
                type $float_ty = Float16;
                $float_arm
            }
            ValueOrder::UnsignedBytes => {
                let $ub_check_len = check_len;
                $unsigned_bytes
            }
            ValueOrder::SignedDecimalBytes => on_ordered!(
                |b: &$lt [u8]| (!b.is_empty()).then_some(b).and_then(check_len),
                |v| extract_bytes(v, type_length).filter(|b| !b.is_empty()),
                |a, b| cmp_signed_be_decimal(a, b).unwrap_or(Ordering::Equal)
            ),
            ValueOrder::Int96Timestamp => on_ordered!(
                |b: &[u8]| b.try_into().ok(),
                |v| match v {
                    Value::Int96(b) => Some(b),
                    _ => None,
                },
                |a, b| cmp_int96_timestamp(&a, &b)
            ),
        }
    }};
}
use dispatch_value_order;

#[inline]
fn decode_le<const N: usize, T>(bytes: &[u8], from_le: fn([u8; N]) -> T) -> Option<T> {
    bytes.try_into().ok().map(from_le)
}

fn bloom_probe_float(
    bloom: &BloomFilter<'_>,
    float_order: FloatOrder,
    is_nan: bool,
    is_zero: bool,
    bytes: &[u8],
    pos_zero: &[u8],
    neg_zero: &[u8],
) -> bool {
    match float_order {
        FloatOrder::Sql => {
            if is_nan {
                false
            } else if is_zero {
                bloom.might_contain_bytes(pos_zero) || bloom.might_contain_bytes(neg_zero)
            } else {
                bloom.might_contain_bytes(bytes)
            }
        }
        FloatOrder::Total => bloom.might_contain_bytes(bytes),
    }
}

fn extract_bytes(v: Value<'_>, type_length: Option<u32>) -> Option<&[u8]> {
    match v {
        Value::ByteArray(b) => Some(b),
        Value::FixedLenByteArray(b) => match type_length {
            Some(len) if b.len() != len as usize => None,
            _ => Some(b),
        },
        _ => None,
    }
}

fn predicate_matches_physical_type(predicate: &Predicate<'_>, physical_type: PhysicalType) -> bool {
    match predicate {
        Predicate::StartsWith { .. }
        | Predicate::EndsWith { .. }
        | Predicate::Contains { .. }
        | Predicate::Like { .. }
        | Predicate::EqIgnoreAsciiCase(_)
        | Predicate::NotEqIgnoreAsciiCase(_)
        | Predicate::InIgnoreAsciiCase(_) => {
            matches!(
                physical_type,
                PhysicalType::ByteArray | PhysicalType::FixedLenByteArray
            )
        }
        _ => predicate_all_values(predicate, |v| v.physical_type() == physical_type),
    }
}

fn predicate_all_values<'a>(
    predicate: &Predicate<'a>,
    mut check: impl FnMut(Value<'a>) -> bool,
) -> bool {
    match predicate {
        Predicate::Eq(v)
        | Predicate::NotEq(v)
        | Predicate::Lt(v)
        | Predicate::LtEq(v)
        | Predicate::Gt(v)
        | Predicate::GtEq(v) => check(*v),
        Predicate::Between { low, high } => check(*low) && check(*high),
        Predicate::In(values) => values.iter().all(|&v| check(v)),
        Predicate::IsNull
        | Predicate::IsNotNull
        | Predicate::StartsWith { .. }
        | Predicate::EndsWith { .. }
        | Predicate::Contains { .. }
        | Predicate::Like { .. }
        | Predicate::EqIgnoreAsciiCase(_)
        | Predicate::NotEqIgnoreAsciiCase(_)
        | Predicate::InIgnoreAsciiCase(_) => true,
    }
}

/// Evaluates string pattern / ASCII case-insensitive predicates against `UnsignedBytes`
/// min/max bounds, returning `None` for standard comparison predicates.
fn prune_unsigned_bytes_pattern<'a>(
    unit: &UnitStats<'a>,
    predicate: &Predicate<'a>,
    check_len: impl Fn(&'a [u8]) -> Option<&'a [u8]>,
) -> Option<PruneResult> {
    match *predicate {
        Predicate::StartsWith {
            prefix,
            ignore_ascii_case,
        } => {
            if prefix.is_empty() {
                return Some(PruneResult::AllMatch);
            }
            if ignore_ascii_case {
                return Some(PruneResult::MayMatch);
            }
            Some(prune_bytes_prefix(unit, prefix, true, &check_len))
        }
        Predicate::EndsWith { suffix, .. } => Some(if suffix.is_empty() {
            PruneResult::AllMatch
        } else {
            PruneResult::MayMatch
        }),
        Predicate::Contains { needle, .. } => Some(if needle.is_empty() {
            PruneResult::AllMatch
        } else {
            PruneResult::MayMatch
        }),
        Predicate::Like {
            pattern,
            ignore_ascii_case,
        } => {
            if ignore_ascii_case {
                return Some(PruneResult::MayMatch);
            }
            // Extract any unescaped leading literal prefix before the first `%` or `_`,
            // borrowing directly from `pattern` when no `\` escape appears in the prefix.
            let mut prefix_buf = Vec::new();
            let mut prefix_end = 0_usize;
            let mut has_escape = false;
            let mut pure_prefix = false;
            let mut saw_any_wildcard = false;
            let mut idx = 0_usize;
            while idx < pattern.len() {
                match pattern[idx] {
                    b'%' => {
                        saw_any_wildcard = true;
                        // Pure `prefix%...%` only if every remaining byte is `%`.
                        pure_prefix = pattern[idx + 1..].iter().all(|&rest| rest == b'%');
                        break;
                    }
                    b'_' => {
                        saw_any_wildcard = true;
                        break;
                    }
                    b'\\' => {
                        if !has_escape {
                            prefix_buf.extend_from_slice(&pattern[..prefix_end]);
                            has_escape = true;
                        }
                        idx += 1;
                        prefix_buf.push(pattern.get(idx).copied().unwrap_or(b'\\'));
                        idx += 1;
                    }
                    b => {
                        if has_escape {
                            prefix_buf.push(b);
                        } else {
                            prefix_end = idx + 1;
                        }
                        idx += 1;
                    }
                }
            }
            let prefix = if has_escape {
                prefix_buf.as_slice()
            } else {
                &pattern[..prefix_end]
            };
            if saw_any_wildcard && pure_prefix && prefix.is_empty() {
                return Some(PruneResult::AllMatch);
            }
            if prefix.is_empty() {
                return Some(PruneResult::MayMatch);
            }
            // Only a pure `prefix%` pattern can prove `AllMatch`; a literal with
            // additional constraints can still prove `Exclude` via its leading prefix.
            Some(prune_bytes_prefix(
                unit,
                prefix,
                saw_any_wildcard && pure_prefix,
                &check_len,
            ))
        }
        Predicate::EqIgnoreAsciiCase(_)
        | Predicate::NotEqIgnoreAsciiCase(_)
        | Predicate::InIgnoreAsciiCase(_) => Some(PruneResult::MayMatch),
        Predicate::Eq(_)
        | Predicate::NotEq(_)
        | Predicate::Lt(_)
        | Predicate::LtEq(_)
        | Predicate::Gt(_)
        | Predicate::GtEq(_)
        | Predicate::Between { .. }
        | Predicate::In(_)
        | Predicate::IsNull
        | Predicate::IsNotNull => None,
    }
}

/// Compares `slice` against the smallest byte string strictly greater than every string
/// starting with `prefix` (`prefix[..idx]` followed by `prefix[idx] + 1`), without
/// allocating.
#[inline]
fn cmp_prefix_upper(slice: &[u8], prefix: &[u8], idx: usize) -> Ordering {
    let head_len = slice.len().min(idx);
    match slice[..head_len].cmp(&prefix[..head_len]) {
        Ordering::Equal => {
            if slice.len() <= idx {
                Ordering::Less
            } else {
                match slice[idx].cmp(&(prefix[idx] + 1)) {
                    Ordering::Equal => {
                        if slice.len() == idx + 1 {
                            Ordering::Equal
                        } else {
                            Ordering::Greater
                        }
                    }
                    ord => ord,
                }
            }
        }
        ord => ord,
    }
}

/// Prunes `UnsignedBytes` min/max bounds against a case-sensitive leading `prefix`
/// (`[prefix, next_prefix_upper_bound(prefix))`).
fn prune_bytes_prefix<'a>(
    unit: &UnitStats<'a>,
    prefix: &[u8],
    can_prove_all_match: bool,
    check_len: &impl Fn(&'a [u8]) -> Option<&'a [u8]>,
) -> PruneResult {
    let Ok(min) = decode_opt_bound(unit.min_bytes, check_len) else {
        return PruneResult::MayMatch;
    };
    let Ok(max) = decode_opt_bound(unit.max_bytes, check_len) else {
        return PruneResult::MayMatch;
    };
    if let (Some(lo), Some(hi)) = (min, max)
        && lo > hi
    {
        return PruneResult::MayMatch;
    }
    if max.is_some_and(|hi| hi < prefix) {
        return PruneResult::Exclude;
    }
    // Rightmost byte < 0xFF defines the exclusive upper bound `prefix[..idx] ++ [prefix[idx] + 1]`.
    let upper_idx = prefix.iter().rposition(|&b| b < u8::MAX);
    if let Some(idx) = upper_idx
        && min.is_some_and(|lo| cmp_prefix_upper(lo, prefix, idx) != Ordering::Less)
    {
        return PruneResult::Exclude;
    }
    if can_prove_all_match
        && min.is_some_and(|lo| lo >= prefix)
        && match upper_idx {
            Some(idx) => max.is_some_and(|hi| cmp_prefix_upper(hi, prefix, idx) == Ordering::Less),
            None => true,
        }
    {
        return PruneResult::AllMatch;
    }
    PruneResult::MayMatch
}

/// Decodes an optional bound slice, returning `Err(())` if a present bound is malformed.
#[inline]
fn decode_opt_bound<'a, T>(
    bytes: Option<&'a [u8]>,
    decode: impl FnOnce(&'a [u8]) -> Option<T>,
) -> Result<Option<T>, ()> {
    match bytes {
        Some(raw) => decode(raw).map(Some).ok_or(()),
        None => Ok(None),
    }
}

const fn invert(result: PruneResult) -> PruneResult {
    match result {
        PruneResult::Exclude => PruneResult::AllMatch,
        PruneResult::AllMatch => PruneResult::Exclude,
        PruneResult::MayMatch => PruneResult::MayMatch,
    }
}

// ---------------------------------------------------------------------------------------
// Non-float total-order interval pruning.

fn prune_ord<'a, T: Copy + Ord>(
    unit: &UnitStats<'a>,
    bounds_can_prove_singleton: bool,
    predicate: &Predicate<'a>,
    decode_bound: impl Fn(&'a [u8]) -> Option<T>,
    extract_value: impl Fn(Value<'a>) -> Option<T>,
) -> PruneResult {
    prune_ordered(
        unit.min_bytes,
        unit.max_bytes,
        bounds_can_prove_singleton,
        predicate,
        decode_bound,
        extract_value,
        |a, b| Ord::cmp(&a, &b),
    )
}

fn prune_ordered<'a, T: Copy>(
    min_bytes: Option<&'a [u8]>,
    max_bytes: Option<&'a [u8]>,
    bounds_can_prove_singleton: bool,
    predicate: &Predicate<'a>,
    decode_bound: impl Fn(&'a [u8]) -> Option<T>,
    extract_value: impl Fn(Value<'a>) -> Option<T>,
    cmp: impl Fn(T, T) -> Ordering,
) -> PruneResult {
    let Ok(min) = decode_opt_bound(min_bytes, &decode_bound) else {
        return PruneResult::MayMatch;
    };
    let Ok(max) = decode_opt_bound(max_bytes, &decode_bound) else {
        return PruneResult::MayMatch;
    };

    if let (Some(lo), Some(hi)) = (min, max)
        && cmp(lo, hi) == Ordering::Greater
    {
        return PruneResult::MayMatch;
    }

    eval_interval_predicate(
        min,
        max,
        bounds_can_prove_singleton,
        predicate,
        &extract_value,
        &|_| false,
        &cmp,
    )
}

fn eval_interval_predicate<'a, T: Copy>(
    min: Option<T>,
    max: Option<T>,
    bounds_can_prove_singleton: bool,
    predicate: &Predicate<'a>,
    extract_value: &impl Fn(Value<'a>) -> Option<T>,
    is_nan: &impl Fn(T) -> bool,
    cmp: &impl Fn(T, T) -> Ordering,
) -> PruneResult {
    match predicate {
        Predicate::Eq(v) => eval_single(v, extract_value, is_nan, PruneResult::Exclude, |x| {
            eval_eq(min, max, bounds_can_prove_singleton, x, cmp)
        }),
        Predicate::NotEq(v) => eval_single(v, extract_value, is_nan, PruneResult::AllMatch, |x| {
            invert(eval_eq(min, max, bounds_can_prove_singleton, x, cmp))
        }),
        Predicate::Lt(v) => eval_single(v, extract_value, is_nan, PruneResult::Exclude, |x| {
            if min.is_some_and(|lo| cmp(x, lo) != Ordering::Greater) {
                PruneResult::Exclude
            } else if max.is_some_and(|hi| cmp(hi, x) == Ordering::Less) {
                PruneResult::AllMatch
            } else {
                PruneResult::MayMatch
            }
        }),
        Predicate::LtEq(v) => eval_single(v, extract_value, is_nan, PruneResult::Exclude, |x| {
            if min.is_some_and(|lo| cmp(x, lo) == Ordering::Less) {
                PruneResult::Exclude
            } else if max.is_some_and(|hi| cmp(hi, x) != Ordering::Greater) {
                PruneResult::AllMatch
            } else {
                PruneResult::MayMatch
            }
        }),
        Predicate::Gt(v) => eval_single(v, extract_value, is_nan, PruneResult::Exclude, |x| {
            if max.is_some_and(|hi| cmp(x, hi) != Ordering::Less) {
                PruneResult::Exclude
            } else if min.is_some_and(|lo| cmp(lo, x) == Ordering::Greater) {
                PruneResult::AllMatch
            } else {
                PruneResult::MayMatch
            }
        }),
        Predicate::GtEq(v) => eval_single(v, extract_value, is_nan, PruneResult::Exclude, |x| {
            if max.is_some_and(|hi| cmp(x, hi) == Ordering::Greater) {
                PruneResult::Exclude
            } else if min.is_some_and(|lo| cmp(lo, x) != Ordering::Less) {
                PruneResult::AllMatch
            } else {
                PruneResult::MayMatch
            }
        }),
        Predicate::Between { low, high } => {
            eval_between(min, max, *low, *high, extract_value, is_nan, cmp)
        }
        Predicate::In(values) => eval_in(
            min,
            max,
            bounds_can_prove_singleton,
            values,
            extract_value,
            is_nan,
            cmp,
        ),
        Predicate::IsNull
        | Predicate::IsNotNull
        | Predicate::StartsWith { .. }
        | Predicate::EndsWith { .. }
        | Predicate::Contains { .. }
        | Predicate::Like { .. }
        | Predicate::EqIgnoreAsciiCase(_)
        | Predicate::NotEqIgnoreAsciiCase(_)
        | Predicate::InIgnoreAsciiCase(_) => PruneResult::MayMatch,
    }
}

fn eval_single<'a, T: Copy>(
    value: &Value<'a>,
    extract_value: &impl Fn(Value<'a>) -> Option<T>,
    is_nan: &impl Fn(T) -> bool,
    on_nan: PruneResult,
    eval: impl FnOnce(T) -> PruneResult,
) -> PruneResult {
    let Some(x) = extract_value(*value) else {
        return PruneResult::MayMatch;
    };
    if is_nan(x) {
        return on_nan;
    }
    eval(x)
}

fn eval_between<'a, T: Copy>(
    min: Option<T>,
    max: Option<T>,
    low: Value<'a>,
    high: Value<'a>,
    extract_value: &impl Fn(Value<'a>) -> Option<T>,
    is_nan: &impl Fn(T) -> bool,
    cmp: &impl Fn(T, T) -> Ordering,
) -> PruneResult {
    let (Some(lo_target), Some(hi_target)) = (extract_value(low), extract_value(high)) else {
        return PruneResult::MayMatch;
    };
    if is_nan(lo_target) || is_nan(hi_target) || cmp(lo_target, hi_target) == Ordering::Greater {
        return PruneResult::Exclude;
    }
    if min.is_some_and(|lo| cmp(hi_target, lo) == Ordering::Less)
        || max.is_some_and(|hi| cmp(lo_target, hi) == Ordering::Greater)
    {
        PruneResult::Exclude
    } else if min.is_some_and(|lo| cmp(lo, lo_target) != Ordering::Less)
        && max.is_some_and(|hi| cmp(hi, hi_target) != Ordering::Greater)
    {
        PruneResult::AllMatch
    } else {
        PruneResult::MayMatch
    }
}

fn eval_in<'a, T: Copy>(
    min: Option<T>,
    max: Option<T>,
    bounds_can_prove_singleton: bool,
    values: &[Value<'a>],
    extract_value: &impl Fn(Value<'a>) -> Option<T>,
    is_nan: &impl Fn(T) -> bool,
    cmp: &impl Fn(T, T) -> Ordering,
) -> PruneResult {
    if values.is_empty() {
        return PruneResult::Exclude;
    }
    let mut all_excluded = true;
    for &v in values {
        let Some(x) = extract_value(v) else {
            return PruneResult::MayMatch;
        };
        if is_nan(x) {
            continue;
        }
        match eval_eq(min, max, bounds_can_prove_singleton, x, cmp) {
            PruneResult::AllMatch => return PruneResult::AllMatch,
            PruneResult::Exclude => {}
            PruneResult::MayMatch => all_excluded = false,
        }
    }
    if all_excluded {
        PruneResult::Exclude
    } else {
        PruneResult::MayMatch
    }
}

fn eval_eq<T: Copy>(
    min: Option<T>,
    max: Option<T>,
    bounds_can_prove_singleton: bool,
    x: T,
    cmp: &impl Fn(T, T) -> Ordering,
) -> PruneResult {
    if min.is_some_and(|lo| cmp(x, lo) == Ordering::Less)
        || max.is_some_and(|hi| cmp(x, hi) == Ordering::Greater)
    {
        return PruneResult::Exclude;
    }
    if bounds_can_prove_singleton
        && let (Some(lo), Some(hi)) = (min, max)
        && cmp(lo, x) == Ordering::Equal
        && cmp(hi, x) == Ordering::Equal
    {
        return PruneResult::AllMatch;
    }
    PruneResult::MayMatch
}

// ---------------------------------------------------------------------------------------
// Floating-point pruning (IEEE 754 / SQL semantics, TypeDefined & IEEE754Total orders).

trait FloatBound: Copy {
    fn decode_bound(bytes: &[u8]) -> Option<Self>;
    fn extract_value(value: Value<'_>) -> Option<Self>;
    fn is_nan(self) -> bool;
    fn is_zero(self) -> bool;
    fn neg_zero() -> Self;
    fn pos_zero() -> Self;
    fn is_sign_negative(self) -> bool;
    fn total_cmp(self, other: Self) -> Ordering;
    fn partial_cmp(self, other: Self) -> Option<Ordering>;
}

macro_rules! impl_std_float_bound {
    ($ty:ty, $variant:ident) => {
        impl FloatBound for $ty {
            #[inline]
            fn decode_bound(bytes: &[u8]) -> Option<Self> {
                decode_le(bytes, Self::from_le_bytes)
            }

            #[inline]
            fn extract_value(value: Value<'_>) -> Option<Self> {
                match value {
                    Value::$variant(f) => Some(f),
                    _ => None,
                }
            }

            #[inline]
            fn is_nan(self) -> bool {
                self.is_nan()
            }

            #[inline]
            fn is_zero(self) -> bool {
                self == 0.0
            }

            #[inline]
            fn neg_zero() -> Self {
                -0.0
            }

            #[inline]
            fn pos_zero() -> Self {
                0.0
            }

            #[inline]
            fn is_sign_negative(self) -> bool {
                self.is_sign_negative()
            }

            #[inline]
            fn total_cmp(self, other: Self) -> Ordering {
                Self::total_cmp(&self, &other)
            }

            #[inline]
            fn partial_cmp(self, other: Self) -> Option<Ordering> {
                PartialOrd::partial_cmp(&self, &other)
            }
        }
    };
}

impl_std_float_bound!(f32, Float);
impl_std_float_bound!(f64, Double);

impl FloatBound for Float16 {
    #[inline]
    fn decode_bound(bytes: &[u8]) -> Option<Self> {
        decode_le(bytes, Self::from_le_bytes)
    }

    #[inline]
    fn extract_value(value: Value<'_>) -> Option<Self> {
        match value {
            Value::FixedLenByteArray(b) => decode_le(b, Self::from_le_bytes),
            _ => None,
        }
    }

    #[inline]
    fn is_nan(self) -> bool {
        self.is_nan()
    }

    #[inline]
    fn is_zero(self) -> bool {
        self.is_zero()
    }

    #[inline]
    fn neg_zero() -> Self {
        Self::from_bits(0x8000)
    }

    #[inline]
    fn pos_zero() -> Self {
        Self::from_bits(0x0000)
    }

    #[inline]
    fn is_sign_negative(self) -> bool {
        self.is_sign_negative()
    }

    #[inline]
    fn total_cmp(self, other: Self) -> Ordering {
        self.total_cmp(other)
    }

    #[inline]
    fn partial_cmp(self, other: Self) -> Option<Ordering> {
        PartialOrd::partial_cmp(&self, &other)
    }
}

fn prune_float<F: FloatBound>(
    unit: &UnitStats<'_>,
    non_null_count: Option<u64>,
    bounds_can_prove_singleton: bool,
    is_ieee_total_order: bool,
    float_order: FloatOrder,
    predicate: &Predicate<'_>,
) -> PruneResult {
    match float_order {
        FloatOrder::Sql => prune_float_sql::<F>(
            unit,
            non_null_count,
            bounds_can_prove_singleton,
            is_ieee_total_order,
            predicate,
        ),
        FloatOrder::Total => prune_float_total::<F>(
            unit,
            non_null_count,
            bounds_can_prove_singleton,
            is_ieee_total_order,
            predicate,
        ),
    }
}

fn prune_float_sql<F: FloatBound>(
    unit: &UnitStats<'_>,
    non_null_count: Option<u64>,
    bounds_can_prove_singleton: bool,
    is_ieee_total_order: bool,
    predicate: &Predicate<'_>,
) -> PruneResult {
    let Ok(min_raw) = decode_opt_bound(unit.min_bytes, F::decode_bound) else {
        return PruneResult::MayMatch;
    };
    let Ok(max_raw) = decode_opt_bound(unit.max_bytes, F::decode_bound) else {
        return PruneResult::MayMatch;
    };

    if is_ieee_total_order
        && let (Some(lo), Some(hi)) = (min_raw, max_raw)
        && lo.total_cmp(hi) == Ordering::Greater
    {
        return PruneResult::MayMatch;
    }

    let min_is_nan = min_raw.is_some_and(F::is_nan);
    let max_is_nan = max_raw.is_some_and(F::is_nan);

    // Contradictory metadata: nan_count == 0 yet a bound is NaN.
    if unit.nan_count == Some(0) && (min_is_nan || max_is_nan) {
        return PruneResult::MayMatch;
    }

    // Under IEEE 754 totalOrder, `-NaN` is below all finite values and `+NaN` is above
    // them. Fail closed on mixed NaN/non-NaN bounds or NaN bounds that contradict
    // `nan_count`.
    if is_ieee_total_order && (min_is_nan || max_is_nan) {
        if min_is_nan != max_is_nan {
            return PruneResult::MayMatch;
        }
        if unit
            .nan_count
            .zip(non_null_count)
            .is_some_and(|(nans, nn)| nans != nn)
        {
            return PruneResult::MayMatch;
        }
    }

    // If every non-null value is guaranteed NaN, SQL semantics fix the outcome immediately
    // (once predicate literals are validated). Under `Ieee754Total`, opposite-sign NaN
    // bounds `[-NaN, +NaN]` span all finite values too, so only same-sign NaN bounds
    // prove all-NaN without `nan_count`.
    let all_nans_by_count = unit
        .nan_count
        .is_some_and(|nans| non_null_count.is_some_and(|nn| nn > 0 && nans == nn));
    let same_sign_nan_bounds = match (min_raw, max_raw) {
        (Some(lo), Some(hi)) => {
            lo.is_nan() && hi.is_nan() && lo.is_sign_negative() == hi.is_sign_negative()
        }
        _ => false,
    };
    let all_nans_by_total_bounds = is_ieee_total_order && same_sign_nan_bounds;
    if all_nans_by_count || all_nans_by_total_bounds {
        if !predicate_all_values(predicate, |v| F::extract_value(v).is_some()) {
            return PruneResult::MayMatch;
        }
        return match predicate {
            Predicate::NotEq(_) => PruneResult::AllMatch,
            Predicate::Eq(_)
            | Predicate::Lt(_)
            | Predicate::LtEq(_)
            | Predicate::Gt(_)
            | Predicate::GtEq(_)
            | Predicate::Between { .. }
            | Predicate::In(_) => PruneResult::Exclude,
            Predicate::IsNull
            | Predicate::IsNotNull
            | Predicate::StartsWith { .. }
            | Predicate::EndsWith { .. }
            | Predicate::Contains { .. }
            | Predicate::Like { .. }
            | Predicate::EqIgnoreAsciiCase(_)
            | Predicate::NotEqIgnoreAsciiCase(_)
            | Predicate::InIgnoreAsciiCase(_) => PruneResult::MayMatch,
        };
    }

    let has_no_nans = unit.nan_count == Some(0);

    // If either bound is NaN, drop both bounds: under `TypeDefined` order a NaN bound
    // proves the writer's min/max tracker did not follow spec NaN rules, so the finite
    // sibling bound cannot be trusted to exclude finite values either.
    let (lo, hi) = if min_is_nan || max_is_nan {
        (None, None)
    } else {
        (min_raw, max_raw)
    };

    if let (Some(a), Some(b)) = (lo, hi)
        && a.partial_cmp(b) == Some(Ordering::Greater)
    {
        return PruneResult::MayMatch;
    }

    // Evaluate predicate on non-NaN values, then account for possible NaNs.
    let cmp_non_nan = |a: F, b: F| {
        debug_assert!(!a.is_nan() && !b.is_nan());
        a.partial_cmp(b).unwrap_or(Ordering::Equal)
    };

    let non_nan_result = eval_interval_predicate(
        lo,
        hi,
        bounds_can_prove_singleton,
        predicate,
        &F::extract_value,
        &F::is_nan,
        &cmp_non_nan,
    );

    if has_no_nans {
        return non_nan_result;
    }

    // NaNs may exist: `NotEq` is true for NaN (so `AllMatch` holds, `Exclude` downgrades);
    // all other value predicates are false for NaN (so `Exclude` holds, `AllMatch` downgrades).
    match predicate {
        Predicate::NotEq(_) => match non_nan_result {
            PruneResult::AllMatch => PruneResult::AllMatch,
            PruneResult::Exclude | PruneResult::MayMatch => PruneResult::MayMatch,
        },
        _ => match non_nan_result {
            PruneResult::Exclude => PruneResult::Exclude,
            PruneResult::AllMatch | PruneResult::MayMatch => PruneResult::MayMatch,
        },
    }
}

fn prune_float_total<F: FloatBound>(
    unit: &UnitStats<'_>,
    non_null_count: Option<u64>,
    bounds_can_prove_singleton: bool,
    is_ieee_total_order: bool,
    predicate: &Predicate<'_>,
) -> PruneResult {
    let Ok(min_raw) = decode_opt_bound(unit.min_bytes, F::decode_bound) else {
        return PruneResult::MayMatch;
    };
    let Ok(max_raw) = decode_opt_bound(unit.max_bytes, F::decode_bound) else {
        return PruneResult::MayMatch;
    };

    let min_is_nan = min_raw.is_some_and(F::is_nan);
    let max_is_nan = max_raw.is_some_and(F::is_nan);
    if unit.nan_count == Some(0) && (min_is_nan || max_is_nan) {
        return PruneResult::MayMatch;
    }

    let all_nans_by_count = unit
        .nan_count
        .is_some_and(|nans| non_null_count.is_some_and(|nn| nn > 0 && nans == nn));

    if is_ieee_total_order {
        if let (Some(lo), Some(hi)) = (min_raw, max_raw) {
            if lo.total_cmp(hi) == Ordering::Greater {
                return PruneResult::MayMatch;
            }
            let same_sign_nan_bounds =
                lo.is_nan() && hi.is_nan() && lo.is_sign_negative() == hi.is_sign_negative();
            if same_sign_nan_bounds
                && unit
                    .nan_count
                    .zip(non_null_count)
                    .is_some_and(|(nans, nn)| nans != nn)
            {
                return PruneResult::MayMatch;
            }
        }
        if all_nans_by_count
            && (min_raw.is_some_and(|v| !v.is_nan()) || max_raw.is_some_and(|v| !v.is_nan()))
        {
            return PruneResult::MayMatch;
        }
        let result = eval_interval_predicate(
            min_raw,
            max_raw,
            bounds_can_prove_singleton,
            predicate,
            &F::extract_value,
            &|_| false,
            &F::total_cmp,
        );
        if all_nans_by_count {
            return if result == PruneResult::MayMatch {
                prune_all_nans_total::<F>(predicate)
            } else {
                result
            };
        }
        // Under PARQUET-2249 (`IEEE_754_TOTAL_ORDER`), writers (including `parquet-rs`)
        // exclude NaN values from `min_value`/`max_value` whenever non-NaN values exist
        // and record them in `nan_count`. Unless `nan_count == Some(0)` proves zero NaNs
        // or a NaN bound itself proves the writer included NaNs in min/max, combine the
        // exact non-NaN `totalOrder` interval with possible `-NaN` / `+NaN` values.
        if unit.nan_count != Some(0) && !min_is_nan && !max_is_nan {
            return combine_with_possible_nans_total::<F>(predicate, result);
        }
        return result;
    }

    if all_nans_by_count {
        return prune_all_nans_total::<F>(predicate);
    }

    // Under `TypeDefined` order, a NaN bound proves the writer did not follow spec NaN
    // exclusion rules, so drop both bounds.
    let (lo, hi) = if min_is_nan || max_is_nan {
        (None, None)
    } else {
        (min_raw, max_raw)
    };

    if let (Some(a), Some(b)) = (lo, hi)
        && a.partial_cmp(b) == Some(Ordering::Greater)
    {
        return PruneResult::MayMatch;
    }

    // Conservatively widen zero bounds under `TypeDefined` order (`min = +0.0` -> `-0.0`,
    // `max = -0.0` -> `+0.0`) so non-normative writers never cause false exclusions or
    // false `AllMatch` under IEEE 754 `totalOrder`.
    let lo_adj = lo.map(|v| if v.is_zero() { F::neg_zero() } else { v });
    let hi_adj = hi.map(|v| if v.is_zero() { F::pos_zero() } else { v });

    let non_nan_result = eval_interval_predicate(
        lo_adj,
        hi_adj,
        bounds_can_prove_singleton,
        predicate,
        &F::extract_value,
        &|_| false,
        &F::total_cmp,
    );

    if unit.nan_count == Some(0) {
        return non_nan_result;
    }

    combine_with_possible_nans_total::<F>(predicate, non_nan_result)
}

/// Evaluates a predicate under [`FloatOrder::Total`] when every non-null value in the
/// unit is known to be `NaN` (with unknown sign/payload).
fn prune_all_nans_total<F: FloatBound>(predicate: &Predicate<'_>) -> PruneResult {
    if !predicate_all_values(predicate, |v| F::extract_value(v).is_some()) {
        return PruneResult::MayMatch;
    }
    match predicate {
        Predicate::Eq(v) => match F::extract_value(*v) {
            Some(x) if !x.is_nan() => PruneResult::Exclude,
            _ => PruneResult::MayMatch,
        },
        Predicate::NotEq(v) => match F::extract_value(*v) {
            Some(x) if !x.is_nan() => PruneResult::AllMatch,
            _ => PruneResult::MayMatch,
        },
        Predicate::Between { low, high } => match (F::extract_value(*low), F::extract_value(*high))
        {
            (Some(lo), Some(hi))
                if lo.total_cmp(hi) == Ordering::Greater || (!lo.is_nan() && !hi.is_nan()) =>
            {
                PruneResult::Exclude
            }
            _ => PruneResult::MayMatch,
        },
        Predicate::In(values) => {
            if values
                .iter()
                .all(|&v| F::extract_value(v).is_some_and(|x| !x.is_nan()))
            {
                PruneResult::Exclude
            } else {
                PruneResult::MayMatch
            }
        }
        Predicate::Lt(_)
        | Predicate::LtEq(_)
        | Predicate::Gt(_)
        | Predicate::GtEq(_)
        | Predicate::IsNull
        | Predicate::IsNotNull
        | Predicate::StartsWith { .. }
        | Predicate::EndsWith { .. }
        | Predicate::Contains { .. }
        | Predicate::Like { .. }
        | Predicate::EqIgnoreAsciiCase(_)
        | Predicate::NotEqIgnoreAsciiCase(_)
        | Predicate::InIgnoreAsciiCase(_) => PruneResult::MayMatch,
    }
}

/// Combines a `TypeDefined` non-NaN interval outcome with the possible presence of `-NaN`
/// (`<` every non-NaN) and `+NaN` (`>` every non-NaN) under [`FloatOrder::Total`].
fn combine_with_possible_nans_total<F: FloatBound>(
    predicate: &Predicate<'_>,
    non_nan_result: PruneResult,
) -> PruneResult {
    match predicate {
        Predicate::Eq(v) => match F::extract_value(*v) {
            Some(x) if !x.is_nan() => match non_nan_result {
                PruneResult::Exclude => PruneResult::Exclude,
                PruneResult::AllMatch | PruneResult::MayMatch => PruneResult::MayMatch,
            },
            _ => PruneResult::MayMatch,
        },
        Predicate::NotEq(v) => match F::extract_value(*v) {
            Some(x) if !x.is_nan() => match non_nan_result {
                PruneResult::AllMatch => PruneResult::AllMatch,
                PruneResult::Exclude | PruneResult::MayMatch => PruneResult::MayMatch,
            },
            _ => PruneResult::MayMatch,
        },
        Predicate::Between { low, high } => {
            let (Some(lo), Some(hi)) = (F::extract_value(*low), F::extract_value(*high)) else {
                return PruneResult::MayMatch;
            };
            if lo.total_cmp(hi) == Ordering::Greater {
                return PruneResult::Exclude;
            }
            if lo.is_nan() || hi.is_nan() {
                return PruneResult::MayMatch;
            }
            match non_nan_result {
                PruneResult::Exclude => PruneResult::Exclude,
                PruneResult::AllMatch | PruneResult::MayMatch => PruneResult::MayMatch,
            }
        }
        Predicate::In(values) => {
            if values.is_empty() {
                return PruneResult::Exclude;
            }
            let mut all_non_nan = true;
            for &v in *values {
                let Some(x) = F::extract_value(v) else {
                    return PruneResult::MayMatch;
                };
                if x.is_nan() {
                    all_non_nan = false;
                }
            }
            if !all_non_nan {
                return PruneResult::MayMatch;
            }
            match non_nan_result {
                PruneResult::Exclude => PruneResult::Exclude,
                PruneResult::AllMatch | PruneResult::MayMatch => PruneResult::MayMatch,
            }
        }
        Predicate::Lt(_)
        | Predicate::LtEq(_)
        | Predicate::Gt(_)
        | Predicate::GtEq(_)
        | Predicate::IsNull
        | Predicate::IsNotNull
        | Predicate::StartsWith { .. }
        | Predicate::EndsWith { .. }
        | Predicate::Contains { .. }
        | Predicate::Like { .. }
        | Predicate::EqIgnoreAsciiCase(_)
        | Predicate::NotEqIgnoreAsciiCase(_)
        | Predicate::InIgnoreAsciiCase(_) => PruneResult::MayMatch,
    }
}

// ---------------------------------------------------------------------------------------
// Physical value comparison helpers (INT96, signed big-endian DECIMAL).

/// Compares two `INT96` timestamps in chronological order: signed 32-bit LE Julian day
/// at bytes `8..12`, then signed 64-bit LE nanoseconds-in-day at bytes `0..8`.
#[inline]
fn cmp_int96_timestamp(a: &[u8; 12], b: &[u8; 12]) -> Ordering {
    let a_days = i32::from_le_bytes([a[8], a[9], a[10], a[11]]);
    let b_days = i32::from_le_bytes([b[8], b[9], b[10], b[11]]);
    a_days.cmp(&b_days).then_with(|| {
        let a_nanos = i64::from_le_bytes([a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]]);
        let b_nanos = i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        a_nanos.cmp(&b_nanos)
    })
}

/// Compares two non-empty big-endian two's-complement signed `DECIMAL` byte slices of
/// possibly different lengths, with zero allocations.
///
/// Returns `None` if either slice is empty.
#[inline]
fn cmp_signed_be_decimal(a: &[u8], b: &[u8]) -> Option<Ordering> {
    let &a_first = a.first()?;
    let &b_first = b.first()?;
    let a_neg = (a_first & 0x80) != 0;
    let b_neg = (b_first & 0x80) != 0;
    if a_neg != b_neg {
        return Some(if a_neg {
            Ordering::Less
        } else {
            Ordering::Greater
        });
    }

    let pad = if a_neg { 0xFF_u8 } else { 0x00_u8 };
    let max_len = a.len().max(b.len());
    let a_pad = max_len - a.len();
    let b_pad = max_len - b.len();

    for i in 0..max_len {
        let a_byte = if i < a_pad { pad } else { a[i - a_pad] };
        let b_byte = if i < b_pad { pad } else { b[i - b_pad] };
        if a_byte != b_byte {
            return Some(a_byte.cmp(&b_byte));
        }
    }
    Some(Ordering::Equal)
}

// ---------------------------------------------------------------------------------------
// O(log P) sorted-page binary search planning.

/// Partition of `0..page_count` into up to five contiguous bands computed in `O(log P)`:
/// `0..excl_prefix_end` (Exclude), `excl_prefix_end..all_start` (linear),
/// `all_start..all_end` (`AllMatch` band), `all_end..excl_suffix_start` (linear),
/// `excl_suffix_start..page_count` (Exclude).
struct SortedPlan {
    excl_prefix_end: u32,
    all_start: u32,
    all_end: u32,
    excl_suffix_start: u32,
}

/// Binary search for the first page index in `0..count` where `pred(page)` is `false`.
///
/// Assumes `pred` is `true` on a prefix `0..k` and `false` on `k..count`. Returns `None`
/// if any probed page fails validation, triggering a fail-closed fallback to linear scan.
fn partition_point_checked(count: u32, mut pred: impl FnMut(u32) -> Option<bool>) -> Option<u32> {
    let mut lo = 0_u32;
    let mut hi = count;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if pred(mid)? {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    Some(lo)
}

fn plan_sorted_ordered<'a, T: Copy>(
    column_index: &'a ColumnIndex,
    ascending: bool,
    predicate: &Predicate<'a>,
    decode_bound: impl Fn(&'a [u8]) -> Option<T>,
    extract_value: impl Fn(Value<'a>) -> Option<T>,
    cmp: impl Fn(T, T) -> Ordering,
) -> Option<SortedPlan> {
    compute_sorted_plan(
        column_index.page_count(),
        ascending,
        predicate,
        |page| {
            let lo = decode_bound(column_index.min_value(page)?)?;
            let hi = decode_bound(column_index.max_value(page)?)?;
            (cmp(lo, hi) != Ordering::Greater).then_some((lo, hi))
        },
        extract_value,
        &cmp,
    )
}

fn plan_sorted_float<F: FloatBound>(
    column_index: &ColumnIndex,
    ascending: bool,
    ieee_total: bool,
    float_order: FloatOrder,
    predicate: &Predicate<'_>,
) -> Option<SortedPlan> {
    if float_order == FloatOrder::Total {
        if !ieee_total || !column_index.all_pages_nan_free() {
            // Under `TypeDefined` order, or under `IEEE_754_TOTAL_ORDER` when `nan_counts`
            // is absent or any page has NaNs (PARQUET-2249 writers exclude NaNs from page
            // `min_values`/`max_values`), an unvisited page can hide `-NaN` or `+NaN`;
            // fall back to linear per-page pruning which checks each page's `nan_count`.
            return None;
        }
        return compute_sorted_plan(
            column_index.page_count(),
            ascending,
            predicate,
            |page| {
                let lo = F::decode_bound(column_index.min_value(page)?)?;
                let hi = F::decode_bound(column_index.max_value(page)?)?;
                if column_index.nan_count(page) == Some(0) && (lo.is_nan() || hi.is_nan()) {
                    return None;
                }
                (lo.total_cmp(hi) != Ordering::Greater).then_some((lo, hi))
            },
            F::extract_value,
            F::total_cmp,
        );
    }
    let cmp_non_nan = |a: F, b: F| {
        debug_assert!(!a.is_nan() && !b.is_nan());
        a.partial_cmp(b).unwrap_or(Ordering::Equal)
    };
    compute_sorted_plan(
        column_index.page_count(),
        ascending,
        predicate,
        |page| {
            let lo = F::decode_bound(column_index.min_value(page)?)?;
            let hi = F::decode_bound(column_index.max_value(page)?)?;
            if lo.is_nan() || hi.is_nan() {
                return None;
            }
            let inverted = if ieee_total {
                lo.total_cmp(hi) == Ordering::Greater
            } else {
                lo.partial_cmp(hi) == Some(Ordering::Greater)
            };
            (!inverted).then_some((lo, hi))
        },
        |v| F::extract_value(v).filter(|x| !x.is_nan()),
        cmp_non_nan,
    )
}

fn compute_sorted_plan<'a, T: Copy>(
    page_count: u32,
    ascending: bool,
    predicate: &Predicate<'a>,
    decode_bounds: impl Fn(u32) -> Option<(T, T)>,
    extract_non_nan: impl Fn(Value<'a>) -> Option<T>,
    cmp: impl Fn(T, T) -> Ordering,
) -> Option<SortedPlan> {
    // Fail closed if either endpoint has missing, malformed, inverted, or NaN bounds.
    // Under IEEE 754 totalOrder, any -NaN/+NaN bound in a sorted index sits at an endpoint.
    let _ = decode_bounds(0)?;
    if page_count > 1 {
        let _ = decode_bounds(page_count - 1)?;
    }

    // Normalize descending indexes to ascending by swapping each page's `(lo, hi)` bounds
    // and reversing `cmp`, so all binary-search planners handle one monotonic direction.
    let norm_bounds = |p: u32| {
        let (lo, hi) = decode_bounds(p)?;
        Some(if ascending { (lo, hi) } else { (hi, lo) })
    };
    let norm_cmp = |a: T, b: T| if ascending { cmp(a, b) } else { cmp(b, a) };

    let plan = match predicate {
        Predicate::Eq(v) => {
            let x = extract_non_nan(*v)?;
            let start = partition_point_checked(page_count, |p| {
                Some(norm_cmp(norm_bounds(p)?.1, x) == Ordering::Less)
            })?;
            let end = partition_point_checked(page_count, |p| {
                Some(norm_cmp(norm_bounds(p)?.0, x) != Ordering::Greater)
            })?;
            SortedPlan {
                excl_prefix_end: start,
                all_start: start,
                all_end: start,
                excl_suffix_start: end,
            }
        }
        Predicate::Lt(_) | Predicate::LtEq(_) | Predicate::Gt(_) | Predicate::GtEq(_) => {
            let (val, is_upper, inclusive) = match predicate {
                Predicate::Lt(v) => (*v, true, false),
                Predicate::LtEq(v) => (*v, true, true),
                Predicate::Gt(v) => (*v, false, false),
                Predicate::GtEq(v) => (*v, false, true),
                _ => return None,
            };
            let x = extract_non_nan(val)?;
            plan_inequality(
                page_count,
                is_upper == ascending,
                inclusive,
                x,
                &norm_bounds,
                &norm_cmp,
            )?
        }
        Predicate::Between { low, high } => {
            let lo = extract_non_nan(*low)?;
            let hi = extract_non_nan(*high)?;
            if cmp(lo, hi) == Ordering::Greater {
                return None;
            }
            let (norm_lo, norm_hi) = if ascending { (lo, hi) } else { (hi, lo) };
            plan_between(page_count, norm_lo, norm_hi, &norm_bounds, &norm_cmp)?
        }
        _ => return None,
    };

    if plan.excl_prefix_end <= plan.all_start
        && plan.all_start <= plan.all_end
        && plan.all_end <= plan.excl_suffix_start
        && plan.excl_suffix_start <= page_count
    {
        Some(plan)
    } else {
        None
    }
}

fn plan_inequality<T: Copy>(
    page_count: u32,
    is_upper: bool,
    inclusive: bool,
    x: T,
    decode_bounds: &impl Fn(u32) -> Option<(T, T)>,
    cmp: &impl Fn(T, T) -> Ordering,
) -> Option<SortedPlan> {
    if is_upper {
        let all_end = partition_point_checked(page_count, |p| {
            let ord = cmp(decode_bounds(p)?.1, x);
            Some(if inclusive {
                ord != Ordering::Greater
            } else {
                ord == Ordering::Less
            })
        })?;
        let excl_start = partition_point_checked(page_count, |p| {
            let ord = cmp(decode_bounds(p)?.0, x);
            Some(if inclusive {
                ord != Ordering::Greater
            } else {
                ord == Ordering::Less
            })
        })?;
        Some(SortedPlan {
            excl_prefix_end: 0,
            all_start: 0,
            all_end,
            excl_suffix_start: excl_start,
        })
    } else {
        let excl_end = partition_point_checked(page_count, |p| {
            let ord = cmp(decode_bounds(p)?.1, x);
            Some(if inclusive {
                ord == Ordering::Less
            } else {
                ord != Ordering::Greater
            })
        })?;
        let all_start = partition_point_checked(page_count, |p| {
            let ord = cmp(decode_bounds(p)?.0, x);
            Some(if inclusive {
                ord == Ordering::Less
            } else {
                ord != Ordering::Greater
            })
        })?;
        Some(SortedPlan {
            excl_prefix_end: excl_end,
            all_start,
            all_end: page_count,
            excl_suffix_start: page_count,
        })
    }
}

fn plan_between<T: Copy>(
    page_count: u32,
    lo: T,
    hi: T,
    decode_bounds: &impl Fn(u32) -> Option<(T, T)>,
    cmp: &impl Fn(T, T) -> Ordering,
) -> Option<SortedPlan> {
    let start = partition_point_checked(page_count, |p| {
        Some(cmp(decode_bounds(p)?.1, lo) == Ordering::Less)
    })?;
    let end = partition_point_checked(page_count, |p| {
        Some(cmp(decode_bounds(p)?.0, hi) != Ordering::Greater)
    })?;
    let all_start = partition_point_checked(page_count, |p| {
        Some(cmp(decode_bounds(p)?.0, lo) == Ordering::Less)
    })?;
    let all_end = partition_point_checked(page_count, |p| {
        Some(cmp(decode_bounds(p)?.1, hi) != Ordering::Greater)
    })?;
    if all_start < all_end {
        Some(SortedPlan {
            excl_prefix_end: start,
            all_start,
            all_end,
            excl_suffix_start: end,
        })
    } else {
        Some(SortedPlan {
            excl_prefix_end: start,
            all_start: start,
            all_end: start,
            excl_suffix_start: end,
        })
    }
}

/// Checks that `bbox` has no `NaN` bounds, no inverted non-X axes, and—when
/// `allow_wrap_x` is false (planar `GEOMETRY`)—no inverted X axis, or—when
/// `allow_wrap_x` is true (`GEOGRAPHY`)—only finite endpoints on a wrapping X interval.
fn bbox_is_valid(bbox: &BoundingBox, allow_wrap_x: bool) -> bool {
    if bbox.xmin().is_nan()
        || bbox.xmax().is_nan()
        || bbox.ymin().is_nan()
        || bbox.ymax().is_nan()
        || bbox.ymin() > bbox.ymax()
    {
        return false;
    }
    if bbox.xmin() > bbox.xmax()
        && (!allow_wrap_x || !bbox.xmin().is_finite() || !bbox.xmax().is_finite())
    {
        return false;
    }
    if let (Some(zmin), Some(zmax)) = (bbox.zmin(), bbox.zmax())
        && (zmin.is_nan() || zmax.is_nan() || zmin > zmax)
    {
        return false;
    }
    if let (Some(mmin), Some(mmax)) = (bbox.mmin(), bbox.mmax())
        && (mmin.is_nan() || mmax.is_nan() || mmin > mmax)
    {
        return false;
    }
    true
}

/// Returns `true` when two standard (non-wrapping) closed intervals `[a_min, a_max]`
/// and `[b_min, b_max]` are provably disjoint. Fails closed (`false`) if any bound is
/// `NaN` or either interval is inverted (`min > max`).
fn bbox_disjoint_1d(a_min: f64, a_max: f64, b_min: f64, b_max: f64) -> bool {
    if a_min.is_nan()
        || a_max.is_nan()
        || b_min.is_nan()
        || b_max.is_nan()
        || a_min > a_max
        || b_min > b_max
    {
        return false;
    }
    a_max < b_min || a_min > b_max
}

/// Returns `true` when two `GEOGRAPHY` X-axis (longitude) intervals are provably
/// disjoint, supporting antimeridian wraparound (`min > max` meaning
/// `[-180, max] ∪ [min, 180]`) and treating `+180.0` and `-180.0` as the same seam.
/// Fails closed (`false`) if any bound is `NaN` or a wrapping bound is non-finite.
fn bbox_disjoint_x_geography(s_min: f64, s_max: f64, q_min: f64, q_max: f64) -> bool {
    if s_min.is_nan() || s_max.is_nan() || q_min.is_nan() || q_max.is_nan() {
        return false;
    }
    match (s_min > s_max, q_min > q_max) {
        (false, false) => {
            if (s_max >= 180.0 && q_min <= -180.0) || (q_max >= 180.0 && s_min <= -180.0) {
                return false;
            }
            s_max < q_min || s_min > q_max
        }
        (true, false) | (false, true) => {
            if (s_min > s_max && (!s_min.is_finite() || !s_max.is_finite()))
                || (q_min > q_max && (!q_min.is_finite() || !q_max.is_finite()))
            {
                return false;
            }
            q_min > s_max && q_max < s_min
        }
        // Both intervals cross the antimeridian (±180°), so they always overlap there.
        (true, true) => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prune_i32_bounds(
        min: Option<&[u8]>,
        max: Option<&[u8]>,
        exact: bool,
        predicate: &Predicate<'_>,
    ) -> PruneResult {
        prune_ordered(
            min,
            max,
            exact,
            predicate,
            |b| decode_le(b, i32::from_le_bytes),
            |v| match v {
                Value::Int32(n) => Some(n),
                _ => None,
            },
            |a, b| Ord::cmp(&a, &b),
        )
    }

    fn float_unit<'a>(
        row_count: u64,
        nan_count: Option<u64>,
        min_bytes: Option<&'a [u8]>,
        max_bytes: Option<&'a [u8]>,
        order: ValueOrder,
    ) -> UnitStats<'a> {
        UnitStats {
            row_count,
            is_all_null: false,
            null_count: Some(0),
            nan_count,
            min_bytes,
            max_bytes,
            min_is_exact: Some(true),
            max_is_exact: Some(true),
            order: Some(order),
        }
    }

    #[test]
    fn signed_be_decimal_comparison_handles_varying_widths() {
        assert_eq!(
            cmp_signed_be_decimal(&[0xFF], &[0xFF, 0xFF]),
            Some(Ordering::Equal)
        );
        assert_eq!(
            cmp_signed_be_decimal(&[0x00, 0x05], &[0x05]),
            Some(Ordering::Equal)
        );
        assert_eq!(
            cmp_signed_be_decimal(&[0xFF], &[0x00]),
            Some(Ordering::Less)
        );
        assert_eq!(
            cmp_signed_be_decimal(&[0x80], &[0xFF, 0x7F]),
            Some(Ordering::Greater) // -128 > -129
        );
        assert_eq!(
            cmp_signed_be_decimal(&[0x00, 0x80], &[0x7F]),
            Some(Ordering::Greater) // +128 > +127
        );
        assert_eq!(cmp_signed_be_decimal(&[], &[0x00]), None);
    }

    #[test]
    fn page_selection_accessors_and_reuse() {
        let mut sel = PageSelection::new();
        assert_eq!(sel.page_count(), 0);
        assert!(sel.all_kept());
        assert!(sel.all_excluded());
        assert!(sel.all_match());

        sel.push(PruneResult::AllMatch);
        sel.push(PruneResult::MayMatch);
        assert_eq!(sel.page_count(), 2);
        assert_eq!(sel.excluded_count(), 0);
        assert!(sel.all_kept());
        assert!(!sel.all_excluded());
        assert!(!sel.all_match());

        sel.clear();
        sel.push(PruneResult::Exclude);
        sel.push(PruneResult::Exclude);
        assert_eq!(sel.page_count(), 2);
        assert_eq!(sel.excluded_count(), 2);
        assert!(!sel.all_kept());
        assert!(sel.all_excluded());
        assert!(!sel.all_match());

        sel.clear();
        sel.push(PruneResult::AllMatch);
        assert_eq!(sel.page_count(), 1);
        assert!(sel.all_kept());
        assert!(!sel.all_excluded());
        assert!(sel.all_match());
    }

    #[test]
    fn inverted_and_wrong_width_bounds_return_may_match() {
        // Inverted i32 bounds: min = 10, max = 5.
        let min_10 = 10_i32.to_le_bytes();
        let max_5 = 5_i32.to_le_bytes();
        assert_eq!(
            prune_i32_bounds(
                Some(&min_10),
                Some(&max_5),
                true,
                &Predicate::Eq(Value::Int32(0)),
            ),
            PruneResult::MayMatch
        );

        // Wrong-width i32 bound (3 bytes instead of 4).
        let bad_width = [1_u8, 2, 3];
        assert_eq!(
            prune_i32_bounds(
                Some(&bad_width),
                Some(&min_10),
                true,
                &Predicate::Eq(Value::Int32(0)),
            ),
            PruneResult::MayMatch
        );

        // Non-0/1 boolean bound is malformed -> MayMatch.
        let bad_bool = [2_u8];
        let good_bool = [1_u8];
        assert_eq!(
            prune_ordered(
                Some(&bad_bool),
                Some(&good_bool),
                true,
                &Predicate::Eq(Value::Boolean(false)),
                |b| match b {
                    [0] => Some(false),
                    [1] => Some(true),
                    _ => None,
                },
                |v| match v {
                    Value::Boolean(b) => Some(b),
                    _ => None,
                },
                |a, b| Ord::cmp(&a, &b),
            ),
            PruneResult::MayMatch
        );

        // Truncated (inexact) singleton bounds do not claim AllMatch for Eq or Exclude for NotEq.
        let ten = 10_i32.to_le_bytes();
        assert_eq!(
            prune_i32_bounds(
                Some(&ten),
                Some(&ten),
                false,
                &Predicate::Eq(Value::Int32(10)),
            ),
            PruneResult::MayMatch
        );
        assert_eq!(
            prune_i32_bounds(
                Some(&ten),
                Some(&ten),
                false,
                &Predicate::NotEq(Value::Int32(10)),
            ),
            PruneResult::MayMatch
        );
        // Out-of-range Eq is still safely Excluded even when bounds are inexact.
        assert_eq!(
            prune_i32_bounds(
                Some(&ten),
                Some(&ten),
                false,
                &Predicate::Eq(Value::Int32(9)),
            ),
            PruneResult::Exclude
        );
    }

    #[test]
    fn inverted_and_contradictory_float_bounds_return_may_match() {
        let pos_zero = 0.0_f32.to_le_bytes();
        let neg_zero = (-0.0_f32).to_le_bytes();
        let nan = f32::NAN.to_le_bytes();
        let one = 1.0_f32.to_le_bytes();

        // Inverted under IEEE 754 total order (+0.0 > -0.0 in total order).
        let inverted_total = float_unit(
            10,
            Some(0),
            Some(&pos_zero),
            Some(&neg_zero),
            ValueOrder::Float { ieee_total: true },
        );
        assert_eq!(
            prune_float::<f32>(
                &inverted_total,
                Some(10),
                true,
                true,
                FloatOrder::Sql,
                &Predicate::Eq(Value::Float(5.0)),
            ),
            PruneResult::MayMatch
        );

        // Contradictory metadata: nan_count == 0 yet max is NaN.
        let contradictory = float_unit(
            10,
            Some(0),
            Some(&one),
            Some(&nan),
            ValueOrder::Float { ieee_total: false },
        );
        assert_eq!(
            prune_float::<f32>(
                &contradictory,
                Some(10),
                true,
                false,
                FloatOrder::Sql,
                &Predicate::Eq(Value::Float(5.0)),
            ),
            PruneResult::MayMatch
        );
    }

    #[test]
    fn ieee_total_order_nan_bounds_fail_closed() {
        let neg_nan = (-f32::NAN).to_le_bytes();
        let pos_nan = f32::NAN.to_le_bytes();
        let one = 1.0_f32.to_le_bytes();
        let total = ValueOrder::Float { ieee_total: true };

        // Contradictory nan_count: min = -NaN, max = +NaN, nan_count = 2, non_null_count = 4.
        let partial_nans = float_unit(4, Some(2), Some(&neg_nan), Some(&pos_nan), total);
        assert_eq!(
            prune_float::<f32>(
                &partial_nans,
                Some(4),
                true,
                true,
                FloatOrder::Sql,
                &Predicate::Eq(Value::Float(1.0)),
            ),
            PruneResult::MayMatch
        );
        assert_eq!(
            prune_float::<f32>(
                &partial_nans,
                Some(4),
                true,
                true,
                FloatOrder::Sql,
                &Predicate::NotEq(Value::Float(1.0)),
            ),
            PruneResult::MayMatch
        );

        // Opposite-sign NaN bounds without nan_count span finite values -> MayMatch.
        let opposite_sign_no_count = float_unit(4, None, Some(&neg_nan), Some(&pos_nan), total);
        assert_eq!(
            prune_float::<f32>(
                &opposite_sign_no_count,
                Some(4),
                true,
                true,
                FloatOrder::Sql,
                &Predicate::Eq(Value::Float(1.0)),
            ),
            PruneResult::MayMatch
        );

        // Mixed NaN / non-NaN bounds: min = -NaN, max = 1.0 -> MayMatch.
        let mixed = float_unit(4, None, Some(&neg_nan), Some(&one), total);
        assert_eq!(
            prune_float::<f32>(
                &mixed,
                Some(4),
                true,
                true,
                FloatOrder::Sql,
                &Predicate::Eq(Value::Float(1.0)),
            ),
            PruneResult::MayMatch
        );
        assert_eq!(
            prune_float::<f32>(
                &mixed,
                Some(4),
                true,
                true,
                FloatOrder::Sql,
                &Predicate::Gt(Value::Float(2.0)),
            ),
            PruneResult::MayMatch
        );
    }

    #[test]
    fn float16_all_nan_wrong_width_literal_returns_may_match() {
        let f16_nan = 0x7E00_u16.to_le_bytes();
        let all_nan_f16 = float_unit(
            4,
            Some(4),
            Some(&f16_nan),
            Some(&f16_nan),
            ValueOrder::Float16 { ieee_total: false },
        );
        assert_eq!(
            prune_float::<Float16>(
                &all_nan_f16,
                Some(4),
                true,
                false,
                FloatOrder::Sql,
                &Predicate::Eq(Value::FixedLenByteArray(&[1, 2, 3])),
            ),
            PruneResult::MayMatch
        );
        assert_eq!(
            prune_float::<Float16>(
                &all_nan_f16,
                Some(4),
                true,
                false,
                FloatOrder::Sql,
                &Predicate::NotEq(Value::FixedLenByteArray(&[1, 2, 3])),
            ),
            PruneResult::MayMatch
        );
    }

    #[test]
    fn type_defined_mixed_nan_and_finite_bound_fails_closed() {
        let one = 1.0_f32.to_le_bytes();
        let pos_nan = f32::NAN.to_le_bytes();
        let type_defined = ValueOrder::Float { ieee_total: false };

        // Buggy writer wrote min = 1.0, max = NaN on [1.0, NaN, -5.0]: must NOT trust
        // min = 1.0 to exclude -5.0.
        let min_finite_max_nan = float_unit(3, None, Some(&one), Some(&pos_nan), type_defined);
        assert_eq!(
            prune_float::<f32>(
                &min_finite_max_nan,
                Some(3),
                true,
                false,
                FloatOrder::Sql,
                &Predicate::Eq(Value::Float(-5.0)),
            ),
            PruneResult::MayMatch
        );
        assert_eq!(
            prune_float::<f32>(
                &min_finite_max_nan,
                Some(3),
                true,
                false,
                FloatOrder::Sql,
                &Predicate::Lt(Value::Float(1.0)),
            ),
            PruneResult::MayMatch
        );

        // Symmetric: min = NaN, max = 1.0 must NOT trust max = 1.0 to exclude 5.0.
        let min_nan_max_finite = float_unit(3, None, Some(&pos_nan), Some(&one), type_defined);
        assert_eq!(
            prune_float::<f32>(
                &min_nan_max_finite,
                Some(3),
                true,
                false,
                FloatOrder::Sql,
                &Predicate::Gt(Value::Float(1.0)),
            ),
            PruneResult::MayMatch
        );
    }

    fn build_page_indexes(
        mins: &[Vec<u8>],
        maxs: &[Vec<u8>],
        ascending: bool,
        null_counts: Option<&[i64]>,
        nan_counts: Option<&[i64]>,
        rows_per_page: u32,
    ) -> (ColumnIndex, OffsetIndex, u64) {
        use crate::limits::Limits;
        use crate::thrift::ElementType;
        use crate::thrift::test_support::{Value as ThriftValue, encode};

        let page_count = mins.len();
        let mut ci_fields = vec![
            (
                1,
                ThriftValue::List(
                    ElementType::Bool,
                    vec![ThriftValue::Bool(false); page_count],
                ),
            ),
            (
                2,
                ThriftValue::List(
                    ElementType::Binary,
                    mins.iter().cloned().map(ThriftValue::Binary).collect(),
                ),
            ),
            (
                3,
                ThriftValue::List(
                    ElementType::Binary,
                    maxs.iter().cloned().map(ThriftValue::Binary).collect(),
                ),
            ),
            (4, ThriftValue::I32(if ascending { 1 } else { 2 })),
        ];
        if let Some(counts) = null_counts {
            ci_fields.push((
                5,
                ThriftValue::List(
                    ElementType::I64,
                    counts.iter().copied().map(ThriftValue::I64).collect(),
                ),
            ));
        }
        if let Some(counts) = nan_counts {
            ci_fields.push((
                8,
                ThriftValue::List(
                    ElementType::I64,
                    counts.iter().copied().map(ThriftValue::I64).collect(),
                ),
            ));
        }
        let mut ci_bytes = Vec::new();
        encode(&ThriftValue::Struct(ci_fields), &mut ci_bytes);

        let mut locations = Vec::with_capacity(page_count);
        for i in 0..page_count as u32 {
            let idx = i64::from(i);
            locations.push(ThriftValue::Struct(vec![
                (1, ThriftValue::I64(idx * 100)),
                (2, ThriftValue::I32(100)),
                (3, ThriftValue::I64(idx * i64::from(rows_per_page))),
            ]));
        }
        let mut oi_bytes = Vec::new();
        encode(
            &ThriftValue::Struct(vec![(1, ThriftValue::List(ElementType::Struct, locations))]),
            &mut oi_bytes,
        );

        let total_rows = page_count as u64 * u64::from(rows_per_page);
        let mut ci = ColumnIndex::new();
        assert_eq!(ci.decode(&ci_bytes, &Limits::default()), Ok(()));
        let mut oi = OffsetIndex::new();
        assert_eq!(oi.decode(&oi_bytes, total_rows, &Limits::default()), Ok(()));
        (ci, oi, total_rows)
    }

    fn test_pruner(
        physical_type: PhysicalType,
        type_length: Option<u32>,
        flags: u8,
        order: ValueOrder,
    ) -> ColumnPruner {
        ColumnPruner {
            physical_type: Some(physical_type),
            type_length,
            flags,
            float_order: FloatOrder::Sql,
            modern_order: Some(order),
            deprecated_order: None,
        }
    }

    fn assert_prune_pages_matches_linear(
        pruner: ColumnPruner,
        column_index: &ColumnIndex,
        offset_index: &OffsetIndex,
        row_group_row_count: u64,
        predicates: &[Predicate<'_>],
    ) {
        let page_count = column_index.page_count();
        let view = PageIndexView {
            column_index,
            offset_index,
            row_group_row_count,
        };
        let mut fast = PageSelection::new();
        let mut linear = PageSelection::new();
        for pred in predicates {
            assert_eq!(
                pruner.prune_pages(
                    column_index,
                    offset_index,
                    row_group_row_count,
                    pred,
                    &mut fast,
                ),
                Ok(())
            );
            linear.clear();
            let literals_valid = match pred {
                Predicate::IsNull | Predicate::IsNotNull => true,
                _ => pruner
                    .physical_type
                    .is_some_and(|pt| predicate_all_values(pred, |v| v.physical_type() == pt)),
            };
            pruner.prune_page_range_linear(
                &view,
                0..page_count,
                pred,
                pruner.modern_order,
                literals_valid,
                &mut linear,
            );
            assert_eq!(fast.results(), linear.results(), "predicate={pred:?}");
            assert_eq!(fast.excluded_count(), linear.excluded_count());
            assert_eq!(fast.all_match(), linear.all_match());
        }
    }

    fn make_sorted_pairs<T: Copy>(
        mut mins: Vec<T>,
        mut maxs: Vec<T>,
        ascending: bool,
        cmp: impl Fn(T, T) -> Ordering,
    ) -> (Vec<T>, Vec<T>) {
        mins.sort_by(|a, b| cmp(*a, *b));
        maxs.sort_by(|a, b| cmp(*a, *b));
        for (lo, hi) in mins.iter_mut().zip(maxs.iter_mut()) {
            if cmp(*lo, *hi) == Ordering::Greater {
                std::mem::swap(lo, hi);
            }
        }
        if !ascending {
            mins.reverse();
            maxs.reverse();
        }
        (mins, maxs)
    }

    fn check_all_predicates<'a>(
        pruner: ColumnPruner,
        mins: &[Vec<u8>],
        maxs: &[Vec<u8>],
        ascending: bool,
        null_counts: Option<&[i64]>,
        nan_counts: Option<&[i64]>,
        values: (Value<'a>, Value<'a>),
    ) {
        let (v1, v2) = values;
        let (ci, oi, total_rows) =
            build_page_indexes(mins, maxs, ascending, null_counts, nan_counts, 10);
        let in_pair = [v1, v2];
        let preds = [
            Predicate::Eq(v1),
            Predicate::NotEq(v1),
            Predicate::Lt(v1),
            Predicate::LtEq(v1),
            Predicate::Gt(v1),
            Predicate::GtEq(v1),
            Predicate::Between { low: v1, high: v2 },
            Predicate::Between { low: v2, high: v1 },
            Predicate::In(&in_pair),
            Predicate::In(&[]),
            Predicate::IsNull,
            Predicate::IsNotNull,
        ];
        assert_prune_pages_matches_linear(pruner, &ci, &oi, total_rows, &preds);
    }

    #[test]
    fn sorted_pages_fail_closed_on_corrupt_bounds_and_signed_zeros() {
        // Signed zeros in sorted float pages: [-1.0, -0.0], [+0.0, 1.0].
        let mins = vec![
            (-1.0_f32).to_le_bytes().to_vec(),
            0.0_f32.to_le_bytes().to_vec(),
        ];
        let maxs = vec![
            (-0.0_f32).to_le_bytes().to_vec(),
            1.0_f32.to_le_bytes().to_vec(),
        ];
        for ieee_total in [false, true] {
            let pruner = test_pruner(
                PhysicalType::Float,
                None,
                ColumnPruner::FLAG_NON_NULLABLE,
                ValueOrder::Float { ieee_total },
            );
            let (ci, oi, total_rows) =
                build_page_indexes(&mins, &maxs, true, None, Some(&[0, 0]), 10);
            let preds = [
                Predicate::Eq(Value::Float(0.0)),
                Predicate::Eq(Value::Float(-0.0)),
                Predicate::Lt(Value::Float(0.0)),
                Predicate::LtEq(Value::Float(-0.0)),
                Predicate::Gt(Value::Float(-0.0)),
                Predicate::GtEq(Value::Float(0.0)),
                Predicate::Eq(Value::Float(f32::NAN)),
            ];
            assert_prune_pages_matches_linear(pruner, &ci, &oi, total_rows, &preds);
        }

        // Corrupt inverted endpoint bound and too-small row_group_row_count fall back safely.
        let bad_mins = vec![10_i32.to_le_bytes().to_vec(), 20_i32.to_le_bytes().to_vec()];
        let bad_maxs = vec![5_i32.to_le_bytes().to_vec(), 25_i32.to_le_bytes().to_vec()];
        let pruner = test_pruner(PhysicalType::Int32, None, 0, ValueOrder::SignedInt32);
        let (ci, oi, total_rows) = build_page_indexes(&bad_mins, &bad_maxs, true, None, None, 10);
        let preds = [
            Predicate::Eq(Value::Int32(15)),
            Predicate::Lt(Value::Int32(20)),
        ];
        assert_prune_pages_matches_linear(pruner, &ci, &oi, total_rows, &preds);
        // Smaller row_group_row_count makes the last page's row range None -> fallback.
        assert_prune_pages_matches_linear(pruner, &ci, &oi, 5, &preds);
    }

    mod sorted_proptests {
        use proptest::prelude::*;

        use super::*;

        fn opt_counts(len: usize, max_val: i64) -> impl Strategy<Value = Option<Vec<i64>>> {
            prop_oneof![
                Just(None),
                proptest::collection::vec(0_i64..=max_val, len).prop_map(Some),
            ]
        }

        fn flags_strategy() -> impl Strategy<Value = u8> {
            prop_oneof![
                Just(0_u8),
                Just(ColumnPruner::FLAG_NON_NULLABLE),
                Just(ColumnPruner::FLAG_REPEATED),
            ]
        }

        proptest! {
            #[test]
            fn sorted_i32_matches_linear(
                (mins, maxs, nulls) in (1_usize..=20).prop_flat_map(|n| (
                    proptest::collection::vec(-50_i32..=50, n),
                    proptest::collection::vec(-50_i32..=50, n),
                    opt_counts(n, 10),
                )),
                ascending in any::<bool>(),
                unsigned in any::<bool>(),
                flags in flags_strategy(),
                v1 in -60_i32..=60,
                v2 in -60_i32..=60,
            ) {
                let (order, cmp): (ValueOrder, fn(i32, i32) -> Ordering) = if unsigned {
                    (ValueOrder::UnsignedInt32, |a, b| a.cast_unsigned().cmp(&b.cast_unsigned()))
                } else {
                    (ValueOrder::SignedInt32, |a, b| Ord::cmp(&a, &b))
                };
                let (mins, maxs) = make_sorted_pairs(mins, maxs, ascending, cmp);
                let min_bytes: Vec<Vec<u8>> = mins.iter().map(|v| v.to_le_bytes().to_vec()).collect();
                let max_bytes: Vec<Vec<u8>> = maxs.iter().map(|v| v.to_le_bytes().to_vec()).collect();
                let pruner = test_pruner(PhysicalType::Int32, None, flags, order);
                check_all_predicates(
                    pruner,
                    &min_bytes,
                    &max_bytes,
                    ascending,
                    nulls.as_deref(),
                    None,
                    (Value::Int32(v1), Value::Int32(v2)),
                );
            }

            #[test]
            fn sorted_i64_matches_linear(
                (mins, maxs, nulls) in (1_usize..=20).prop_flat_map(|n| (
                    proptest::collection::vec(-50_i64..=50, n),
                    proptest::collection::vec(-50_i64..=50, n),
                    opt_counts(n, 10),
                )),
                ascending in any::<bool>(),
                flags in flags_strategy(),
                v1 in -60_i64..=60,
                v2 in -60_i64..=60,
            ) {
                let (mins, maxs) = make_sorted_pairs(mins, maxs, ascending, |a, b| Ord::cmp(&a, &b));
                let min_bytes: Vec<Vec<u8>> = mins.iter().map(|v| v.to_le_bytes().to_vec()).collect();
                let max_bytes: Vec<Vec<u8>> = maxs.iter().map(|v| v.to_le_bytes().to_vec()).collect();
                let pruner = test_pruner(PhysicalType::Int64, None, flags, ValueOrder::SignedInt64);
                check_all_predicates(
                    pruner,
                    &min_bytes,
                    &max_bytes,
                    ascending,
                    nulls.as_deref(),
                    None,
                    (Value::Int64(v1), Value::Int64(v2)),
                );
            }

            #[test]
            fn sorted_f32_matches_linear(
                (mins, maxs, nulls, nans) in (1_usize..=20).prop_flat_map(|n| (
                    proptest::collection::vec(-20_i16..=20, n),
                    proptest::collection::vec(-20_i16..=20, n),
                    opt_counts(n, 10),
                    opt_counts(n, 10),
                )),
                ascending in any::<bool>(),
                ieee_total in any::<bool>(),
                flags in flags_strategy(),
                v1 in -25_i16..=25,
                v2 in -25_i16..=25,
            ) {
                let mins_f: Vec<f32> = mins.into_iter().map(f32::from).collect();
                let maxs_f: Vec<f32> = maxs.into_iter().map(f32::from).collect();
                let (mins_f, maxs_f) =
                    make_sorted_pairs(mins_f, maxs_f, ascending, FloatBound::total_cmp);
                let min_bytes: Vec<Vec<u8>> = mins_f.iter().map(|v| v.to_le_bytes().to_vec()).collect();
                let max_bytes: Vec<Vec<u8>> = maxs_f.iter().map(|v| v.to_le_bytes().to_vec()).collect();
                let pruner = test_pruner(
                    PhysicalType::Float,
                    None,
                    flags,
                    ValueOrder::Float { ieee_total },
                );
                check_all_predicates(
                    pruner,
                    &min_bytes,
                    &max_bytes,
                    ascending,
                    nulls.as_deref(),
                    nans.as_deref(),
                    (Value::Float(f32::from(v1)), Value::Float(f32::from(v2))),
                );
            }

            #[test]
            fn sorted_f64_matches_linear(
                (mins, maxs, nulls, nans) in (1_usize..=20).prop_flat_map(|n| (
                    proptest::collection::vec(-20_i16..=20, n),
                    proptest::collection::vec(-20_i16..=20, n),
                    opt_counts(n, 10),
                    opt_counts(n, 10),
                )),
                ascending in any::<bool>(),
                ieee_total in any::<bool>(),
                flags in flags_strategy(),
                v1 in -25_i16..=25,
                v2 in -25_i16..=25,
            ) {
                let mins_f: Vec<f64> = mins.into_iter().map(f64::from).collect();
                let maxs_f: Vec<f64> = maxs.into_iter().map(f64::from).collect();
                let (mins_f, maxs_f) =
                    make_sorted_pairs(mins_f, maxs_f, ascending, FloatBound::total_cmp);
                let min_bytes: Vec<Vec<u8>> = mins_f.iter().map(|v| v.to_le_bytes().to_vec()).collect();
                let max_bytes: Vec<Vec<u8>> = maxs_f.iter().map(|v| v.to_le_bytes().to_vec()).collect();
                let pruner = test_pruner(
                    PhysicalType::Double,
                    None,
                    flags,
                    ValueOrder::Double { ieee_total },
                );
                check_all_predicates(
                    pruner,
                    &min_bytes,
                    &max_bytes,
                    ascending,
                    nulls.as_deref(),
                    nans.as_deref(),
                    (Value::Double(f64::from(v1)), Value::Double(f64::from(v2))),
                );
            }

            #[test]
            fn sorted_byte_array_matches_linear(
                (mins, maxs, nulls) in (1_usize..=16).prop_flat_map(|n| (
                    proptest::collection::vec(proptest::collection::vec(b'a'..=b'd', 0..=4), n),
                    proptest::collection::vec(proptest::collection::vec(b'a'..=b'd', 0..=4), n),
                    opt_counts(n, 10),
                )),
                ascending in any::<bool>(),
                flags in flags_strategy(),
                v1 in proptest::collection::vec(b'a'..=b'd', 0..=4),
                v2 in proptest::collection::vec(b'a'..=b'd', 0..=4),
            ) {
                let mut mins = mins;
                let mut maxs = maxs;
                mins.sort();
                maxs.sort();
                for (lo, hi) in mins.iter_mut().zip(maxs.iter_mut()) {
                    if *lo > *hi {
                        std::mem::swap(lo, hi);
                    }
                }
                if !ascending {
                    mins.reverse();
                    maxs.reverse();
                }
                let pruner = test_pruner(
                    PhysicalType::ByteArray,
                    None,
                    flags,
                    ValueOrder::UnsignedBytes,
                );
                check_all_predicates(
                    pruner,
                    &mins,
                    &maxs,
                    ascending,
                    nulls.as_deref(),
                    None,
                    (Value::ByteArray(&v1), Value::ByteArray(&v2)),
                );
            }

            #[test]
            fn sorted_fixed_len_byte_array_matches_linear(
                (mins, maxs, nulls) in (1_usize..=16).prop_flat_map(|n| (
                    proptest::collection::vec(any::<[u8; 4]>(), n),
                    proptest::collection::vec(any::<[u8; 4]>(), n),
                    opt_counts(n, 10),
                )),
                ascending in any::<bool>(),
                flags in flags_strategy(),
                v1 in any::<[u8; 4]>(),
                v2 in any::<[u8; 4]>(),
            ) {
                let (mins, maxs) = make_sorted_pairs(mins, maxs, ascending, |a, b| Ord::cmp(&a, &b));
                let min_bytes: Vec<Vec<u8>> = mins.iter().map(|b| b.to_vec()).collect();
                let max_bytes: Vec<Vec<u8>> = maxs.iter().map(|b| b.to_vec()).collect();
                let pruner = test_pruner(
                    PhysicalType::FixedLenByteArray,
                    Some(4),
                    flags,
                    ValueOrder::UnsignedBytes,
                );
                check_all_predicates(
                    pruner,
                    &min_bytes,
                    &max_bytes,
                    ascending,
                    nulls.as_deref(),
                    None,
                    (Value::FixedLenByteArray(&v1), Value::FixedLenByteArray(&v2)),
                );
            }
        }
    }

    #[test]
    fn unsigned_bytes_starts_with_pruning() {
        let pruner = test_pruner(
            PhysicalType::ByteArray,
            None,
            ColumnPruner::FLAG_NON_NULLABLE,
            ValueOrder::UnsignedBytes,
        );
        let unit = UnitStats {
            row_count: 10,
            is_all_null: false,
            null_count: Some(0),
            nan_count: None,
            min_bytes: Some(b"foo_a"),
            max_bytes: Some(b"foo_z"),
            min_is_exact: Some(true),
            max_is_exact: Some(true),
            order: Some(ValueOrder::UnsignedBytes),
        };

        let cases = [
            (b"bar".as_slice(), false, PruneResult::Exclude),
            (b"zzz", false, PruneResult::Exclude),
            (b"foo_", false, PruneResult::AllMatch),
            (b"foo_m", false, PruneResult::MayMatch),
            (b"", false, PruneResult::AllMatch),
            (b"FOO_", true, PruneResult::MayMatch),
        ];
        for (prefix, ignore_ascii_case, expected) in cases {
            assert_eq!(
                pruner.prune_unit(
                    &unit,
                    &Predicate::StartsWith {
                        prefix,
                        ignore_ascii_case,
                    },
                    false,
                ),
                expected
            );
        }

        // All-0xFF prefix has unbounded upper end: min >= [0xFF] proves AllMatch without overflow.
        let ff_unit = UnitStats {
            min_bytes: Some(&[0xFF, 0x01]),
            max_bytes: Some(&[0xFF, 0xFE]),
            ..unit
        };
        assert_eq!(
            pruner.prune_unit(
                &ff_unit,
                &Predicate::StartsWith {
                    prefix: &[0xFF],
                    ignore_ascii_case: false,
                },
                false,
            ),
            PruneResult::AllMatch
        );

        // Nullable column downgrades AllMatch to MayMatch when nulls may exist.
        let nullable_pruner =
            test_pruner(PhysicalType::ByteArray, None, 0, ValueOrder::UnsignedBytes);
        let nullable_unit = UnitStats {
            null_count: Some(2),
            ..unit
        };
        assert_eq!(
            nullable_pruner.prune_unit(
                &nullable_unit,
                &Predicate::StartsWith {
                    prefix: b"foo_",
                    ignore_ascii_case: false,
                },
                false,
            ),
            PruneResult::MayMatch
        );
    }

    #[test]
    fn unsigned_bytes_like_and_pattern_pruning() {
        let pruner = test_pruner(
            PhysicalType::ByteArray,
            None,
            ColumnPruner::FLAG_NON_NULLABLE,
            ValueOrder::UnsignedBytes,
        );
        let unit = UnitStats {
            row_count: 10,
            is_all_null: false,
            null_count: Some(0),
            nan_count: None,
            min_bytes: Some(b"foo_a"),
            max_bytes: Some(b"foo_z"),
            min_is_exact: Some(true),
            max_is_exact: Some(true),
            order: Some(ValueOrder::UnsignedBytes),
        };

        let like_cases = [
            (b"foo%".as_slice(), false, PruneResult::AllMatch),
            (b"foo\\_%bar", false, PruneResult::MayMatch),
            (b"bar%baz", false, PruneResult::Exclude),
            (b"%%", false, PruneResult::AllMatch),
            (b"FOO%", true, PruneResult::MayMatch),
        ];
        for (pattern, ignore_ascii_case, expected) in like_cases {
            assert_eq!(
                pruner.prune_unit(
                    &unit,
                    &Predicate::Like {
                        pattern,
                        ignore_ascii_case,
                    },
                    false,
                ),
                expected
            );
        }

        assert_eq!(
            pruner.prune_unit(&unit, &Predicate::InIgnoreAsciiCase(&[]), false),
            PruneResult::Exclude
        );
        assert_eq!(
            pruner.prune_unit(
                &unit,
                &Predicate::Contains {
                    needle: b"",
                    ignore_ascii_case: false,
                },
                false,
            ),
            PruneResult::AllMatch
        );
    }

    #[test]
    fn bbox_disjoint_handles_standard_wraparound_and_nan() {
        // Standard 1D intervals: disjoint, touching, overlapping, NaN, inverted.
        assert!(bbox_disjoint_1d(0.0, 10.0, 11.0, 20.0));
        assert!(bbox_disjoint_1d(11.0, 20.0, 0.0, 10.0));
        assert!(!bbox_disjoint_1d(0.0, 10.0, 10.0, 20.0));
        assert!(!bbox_disjoint_1d(0.0, 10.0, 5.0, 15.0));
        assert!(!bbox_disjoint_1d(f64::NAN, 10.0, 20.0, 30.0));
        assert!(!bbox_disjoint_1d(0.0, 10.0, 20.0, f64::NAN));
        assert!(!bbox_disjoint_1d(10.0, 0.0, 20.0, 30.0));

        // X-axis antimeridian wraparound: stats crosses ±180° ([170, 180] ∪ [-180, -170]).
        assert!(bbox_disjoint_x_geography(170.0, -170.0, -160.0, 160.0));
        assert!(!bbox_disjoint_x_geography(170.0, -170.0, 160.0, 175.0));
        assert!(!bbox_disjoint_x_geography(170.0, -170.0, -175.0, -160.0));
        assert!(!bbox_disjoint_x_geography(170.0, -170.0, -170.0, 0.0));
        assert!(!bbox_disjoint_x_geography(170.0, -170.0, 0.0, 170.0));

        // Symmetric: query crosses ±180°, stats is normal.
        assert!(bbox_disjoint_x_geography(-10.0, 10.0, 170.0, -170.0));
        assert!(!bbox_disjoint_x_geography(165.0, 175.0, 170.0, -170.0));
        assert!(!bbox_disjoint_x_geography(-175.0, -165.0, 170.0, -170.0));

        // Both cross ±180°: always overlap at the antimeridian.
        assert!(!bbox_disjoint_x_geography(170.0, -170.0, 175.0, -175.0));

        // +180° and -180° are the same antimeridian seam on GEOGRAPHY.
        assert!(!bbox_disjoint_x_geography(170.0, 180.0, -180.0, -170.0));
        assert!(!bbox_disjoint_x_geography(-180.0, -170.0, 170.0, 180.0));
        assert!(!bbox_disjoint_x_geography(180.0, 180.0, -180.0, -170.0));

        // Non-finite wraparound (+inf, -inf) and NaN always fail closed.
        assert!(!bbox_disjoint_x_geography(
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.0,
            10.0
        ));
        assert!(!bbox_disjoint_x_geography(f64::NAN, -170.0, 0.0, 10.0));
        assert!(!bbox_disjoint_x_geography(170.0, -170.0, 0.0, f64::NAN));
    }

    #[test]
    fn bbox_is_valid_rejects_corrupt_bounds() {
        // Rejects (+inf, -inf), inverted Y, Z/M NaN, and inverted X on planar GEOMETRY
        // (allow_wrap_x = false) while allowing finite wraparound on GEOGRAPHY.
        assert!(!bbox_is_valid(
            &BoundingBox::new(
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
            ),
            true,
        ));
        assert!(!bbox_is_valid(
            &BoundingBox::new(0.0, 10.0, 20.0, 10.0),
            true
        ));
        assert!(!bbox_is_valid(
            &BoundingBox::new(0.0, 10.0, 0.0, 10.0).with_z(f64::NAN, 10.0),
            true,
        ));
        assert!(!bbox_is_valid(
            &BoundingBox::new(170.0, -170.0, 0.0, 10.0),
            false,
        ));
        assert!(bbox_is_valid(
            &BoundingBox::new(170.0, -170.0, 0.0, 10.0),
            true,
        ));
    }

    #[test]
    fn float16_all_nan_pattern_predicates_return_may_match() {
        let f16_nan = 0x7E00_u16.to_le_bytes();
        let pattern_preds = [
            Predicate::StartsWith {
                prefix: b"",
                ignore_ascii_case: false,
            },
            Predicate::StartsWith {
                prefix: b"a",
                ignore_ascii_case: true,
            },
            Predicate::EndsWith {
                suffix: b"",
                ignore_ascii_case: false,
            },
            Predicate::Contains {
                needle: b"a",
                ignore_ascii_case: false,
            },
            Predicate::Like {
                pattern: b"%",
                ignore_ascii_case: false,
            },
            Predicate::EqIgnoreAsciiCase(b"ab"),
            Predicate::NotEqIgnoreAsciiCase(b"ab"),
            Predicate::InIgnoreAsciiCase(&[b"ab"]),
        ];

        // 1. Row-group / unit pruning via both `nan_count == non_null_count` (TypeDefined)
        //    and same-sign NaN bounds (`Ieee754Total`).
        for ieee_total in [false, true] {
            let order = ValueOrder::Float16 { ieee_total };
            let pruner = test_pruner(
                PhysicalType::FixedLenByteArray,
                Some(2),
                ColumnPruner::FLAG_NON_NULLABLE | ColumnPruner::FLAG_FLOAT16,
                order,
            );
            let unit = UnitStats {
                row_count: 4,
                is_all_null: false,
                null_count: Some(0),
                nan_count: if ieee_total { None } else { Some(4) },
                min_bytes: Some(&f16_nan),
                max_bytes: Some(&f16_nan),
                min_is_exact: Some(true),
                max_is_exact: Some(true),
                order: Some(order),
            };
            for pred in &pattern_preds {
                assert_eq!(
                    pruner.prune_unit(&unit, pred, false),
                    PruneResult::MayMatch,
                    "unit ieee_total={ieee_total}, pred={pred:?}"
                );
            }

            // 2. Page pruning via `ColumnPruner::prune_pages` on an all-NaN FLOAT16 page.
            let (ci, oi, total_rows) = build_page_indexes(
                &[f16_nan.to_vec()],
                &[f16_nan.to_vec()],
                true,
                Some(&[0]),
                if ieee_total { None } else { Some(&[4]) },
                4,
            );
            let mut selection = PageSelection::new();
            for pred in &pattern_preds {
                assert_eq!(
                    pruner.prune_pages(&ci, &oi, total_rows, pred, &mut selection),
                    Ok(())
                );
                assert_eq!(
                    selection.results(),
                    &[PruneResult::MayMatch],
                    "page ieee_total={ieee_total}, pred={pred:?}"
                );
            }
        }
    }

    fn prune_total<F: FloatBound>(
        unit: &UnitStats<'_>,
        nn: u64,
        ieee_total: bool,
        pred: &Predicate<'_>,
    ) -> PruneResult {
        prune_float::<F>(unit, Some(nn), true, ieee_total, FloatOrder::Total, pred)
    }

    #[test]
    fn float_total_order_ieee_total_prunes_nans_and_signed_zeros() {
        let neg_nan_lo = f32::from_bits(0xFFFF_FFFF).to_le_bytes();
        let neg_nan = (-f32::NAN).to_le_bytes();
        let neg_zero = (-0.0_f32).to_le_bytes();
        let pos_zero = 0.0_f32.to_le_bytes();
        let one = 1.0_f32.to_le_bytes();
        let pos_nan = f32::NAN.to_le_bytes();
        let total = ValueOrder::Float { ieee_total: true };

        // Mixed [-NaN, 1.0] under Ieee754Total: exact totalOrder bounds!
        let mixed = float_unit(4, None, Some(&neg_nan), Some(&one), total);
        assert_eq!(
            prune_total::<f32>(&mixed, 4, true, &Predicate::Gt(Value::Float(1.0))),
            PruneResult::Exclude
        );
        assert_eq!(
            prune_total::<f32>(&mixed, 4, true, &Predicate::LtEq(Value::Float(1.0))),
            PruneResult::AllMatch
        );
        assert_eq!(
            prune_total::<f32>(&mixed, 4, true, &Predicate::Eq(Value::Float(f32::NAN))),
            PruneResult::Exclude
        );
        assert_eq!(
            prune_total::<f32>(&mixed, 4, true, &Predicate::Eq(Value::Float(-f32::NAN))),
            PruneResult::MayMatch
        );
        assert_eq!(
            prune_total::<f32>(
                &mixed,
                4,
                true,
                &Predicate::Eq(Value::Float(f32::from_bits(0xFFFF_FFFF)))
            ),
            PruneResult::Exclude
        );

        // Singleton [-0.0, -0.0]: distinguishes -0.0 from +0.0.
        let only_neg_zero = float_unit(4, Some(0), Some(&neg_zero), Some(&neg_zero), total);
        assert_eq!(
            prune_total::<f32>(&only_neg_zero, 4, true, &Predicate::Eq(Value::Float(-0.0))),
            PruneResult::AllMatch
        );
        assert_eq!(
            prune_total::<f32>(&only_neg_zero, 4, true, &Predicate::Eq(Value::Float(0.0))),
            PruneResult::Exclude
        );
        assert_eq!(
            prune_total::<f32>(&only_neg_zero, 4, true, &Predicate::Lt(Value::Float(0.0))),
            PruneResult::AllMatch
        );

        // Singleton [+NaN, +NaN] and same-sign NaN bounds.
        let only_pos_nan = float_unit(4, Some(4), Some(&pos_nan), Some(&pos_nan), total);
        assert_eq!(
            prune_total::<f32>(
                &only_pos_nan,
                4,
                true,
                &Predicate::Eq(Value::Float(f32::NAN))
            ),
            PruneResult::AllMatch
        );
        assert_eq!(
            prune_total::<f32>(
                &only_pos_nan,
                4,
                true,
                &Predicate::Eq(Value::Float(-f32::NAN))
            ),
            PruneResult::Exclude
        );
        assert_eq!(
            prune_total::<f32>(
                &only_pos_nan,
                4,
                true,
                &Predicate::Gt(Value::Float(f32::INFINITY))
            ),
            PruneResult::AllMatch
        );

        // Contradictory metadata fails closed.
        let contra = float_unit(4, Some(4), Some(&pos_zero), Some(&one), total);
        assert_eq!(
            prune_total::<f32>(&contra, 4, true, &Predicate::Eq(Value::Float(5.0))),
            PruneResult::MayMatch
        );
        let contra_zero = float_unit(4, Some(0), Some(&neg_nan_lo), Some(&one), total);
        assert_eq!(
            prune_total::<f32>(&contra_zero, 4, true, &Predicate::Gt(Value::Float(5.0))),
            PruneResult::MayMatch
        );
    }

    #[test]
    fn float_total_order_type_defined_respects_nan_count_and_zero_widening() {
        let zero_p = 0.0_f64.to_le_bytes();
        let five = 5.0_f64.to_le_bytes();
        let td = ValueOrder::Double { ieee_total: false };

        for nan_count in [None, Some(1)] {
            let unit = float_unit(10, nan_count, Some(&zero_p), Some(&five), td);
            assert_eq!(
                prune_total::<f64>(&unit, 10, false, &Predicate::Eq(Value::Double(10.0))),
                PruneResult::Exclude
            );
            assert_eq!(
                prune_total::<f64>(
                    &unit,
                    10,
                    false,
                    &Predicate::Between {
                        low: Value::Double(6.0),
                        high: Value::Double(9.0)
                    }
                ),
                PruneResult::Exclude
            );
            assert_eq!(
                prune_total::<f64>(
                    &unit,
                    10,
                    false,
                    &Predicate::Between {
                        low: Value::Double(-1.0),
                        high: Value::Double(10.0)
                    }
                ),
                PruneResult::MayMatch
            );
            assert_eq!(
                prune_total::<f64>(
                    &unit,
                    10,
                    false,
                    &Predicate::In(&[Value::Double(7.0), Value::Double(8.0)])
                ),
                PruneResult::Exclude
            );
            assert_eq!(
                prune_total::<f64>(
                    &unit,
                    10,
                    false,
                    &Predicate::In(&[Value::Double(7.0), Value::Double(f64::NAN)])
                ),
                PruneResult::MayMatch
            );
            assert_eq!(
                prune_total::<f64>(&unit, 10, false, &Predicate::Lt(Value::Double(-10.0))),
                PruneResult::MayMatch
            );
            assert_eq!(
                prune_total::<f64>(&unit, 10, false, &Predicate::Gt(Value::Double(10.0))),
                PruneResult::MayMatch
            );
            assert_eq!(
                prune_total::<f64>(&unit, 10, false, &Predicate::NotEq(Value::Double(10.0))),
                PruneResult::AllMatch
            );
            assert_eq!(
                prune_total::<f64>(&unit, 10, false, &Predicate::Eq(Value::Double(-0.0))),
                PruneResult::MayMatch
            );
        }

        let no_nans = float_unit(10, Some(0), Some(&zero_p), Some(&five), td);
        assert_eq!(
            prune_total::<f64>(&no_nans, 10, false, &Predicate::Lt(Value::Double(-0.0))),
            PruneResult::Exclude
        );
        assert_eq!(
            prune_total::<f64>(&no_nans, 10, false, &Predicate::Lt(Value::Double(0.0))),
            PruneResult::MayMatch
        );
        assert_eq!(
            prune_total::<f64>(&no_nans, 10, false, &Predicate::Gt(Value::Double(5.0))),
            PruneResult::Exclude
        );
        assert_eq!(
            prune_total::<f64>(&no_nans, 10, false, &Predicate::Eq(Value::Double(f64::NAN))),
            PruneResult::Exclude
        );
        assert_eq!(
            prune_total::<f64>(&no_nans, 10, false, &Predicate::Lt(Value::Double(f64::NAN))),
            PruneResult::AllMatch
        );
    }

    #[test]
    fn float_total_order_sorted_pages() {
        let bounds: [f32; 8] = [
            -f32::NAN,
            f32::NEG_INFINITY,
            -1.0,
            -0.0,
            0.0,
            1.0,
            f32::INFINITY,
            f32::NAN,
        ];
        let preds = [
            Predicate::Eq(Value::Float(-0.0)),
            Predicate::Eq(Value::Float(0.0)),
            Predicate::Eq(Value::Float(-f32::NAN)),
            Predicate::Eq(Value::Float(f32::NAN)),
            Predicate::Lt(Value::Float(0.0)),
            Predicate::LtEq(Value::Float(-0.0)),
            Predicate::Gt(Value::Float(-0.0)),
            Predicate::GtEq(Value::Float(f32::NAN)),
            Predicate::Between {
                low: Value::Float(-0.0),
                high: Value::Float(0.0),
            },
            Predicate::Between {
                low: Value::Float(-f32::NAN),
                high: Value::Float(1.0),
            },
        ];
        for ascending in [true, false] {
            let mut mins: Vec<Vec<u8>> = bounds.iter().map(|v| v.to_le_bytes().to_vec()).collect();
            let mut maxs = mins.clone();
            if !ascending {
                mins.reverse();
                maxs.reverse();
            }
            let (ci, oi, total_rows) =
                build_page_indexes(&mins, &maxs, ascending, Some(&[0; 8]), None, 4);
            let pruner = test_pruner(
                PhysicalType::Float,
                None,
                ColumnPruner::FLAG_NON_NULLABLE,
                ValueOrder::Float { ieee_total: true },
            )
            .with_float_order(FloatOrder::Total);
            assert_prune_pages_matches_linear(pruner, &ci, &oi, total_rows, &preds);
        }

        let td_mins: Vec<Vec<u8>> = [1.0_f32, 3.0, 5.0]
            .iter()
            .map(|v| v.to_le_bytes().to_vec())
            .collect();
        let td_maxs: Vec<Vec<u8>> = [2.0_f32, 4.0, 6.0]
            .iter()
            .map(|v| v.to_le_bytes().to_vec())
            .collect();
        let (ci, oi, total_rows) =
            build_page_indexes(&td_mins, &td_maxs, true, Some(&[0; 3]), None, 4);
        let td_pruner = test_pruner(
            PhysicalType::Float,
            None,
            ColumnPruner::FLAG_NON_NULLABLE,
            ValueOrder::Float { ieee_total: false },
        )
        .with_float_order(FloatOrder::Total);
        assert_prune_pages_matches_linear(td_pruner, &ci, &oi, total_rows, &preds);
        let mut sel = PageSelection::new();
        td_pruner
            .prune_pages(
                &ci,
                &oi,
                total_rows,
                &Predicate::Lt(Value::Float(0.0)),
                &mut sel,
            )
            .unwrap();
        assert_eq!(sel.results(), &[PruneResult::MayMatch; 3]);
    }

    #[test]
    fn float_total_order_bloom_probe() {
        let mut bloom_bytes = encode_bloom_header(256);
        let bitset_start = bloom_bytes.len();
        bloom_bytes.resize(bitset_start + 256, 0);
        insert_sbbf(&mut bloom_bytes[bitset_start..], &(-0.0_f32).to_le_bytes());
        insert_sbbf(&mut bloom_bytes[bitset_start..], &f32::NAN.to_le_bytes());
        let bloom = BloomFilter::decode(&bloom_bytes, &crate::Limits::default()).unwrap();
        let sql_pruner = test_pruner(
            PhysicalType::Float,
            None,
            0,
            ValueOrder::Float { ieee_total: false },
        );
        let total_pruner = sql_pruner.with_float_order(FloatOrder::Total);
        assert_eq!(
            sql_pruner.prune_bloom(&bloom, &Predicate::Eq(Value::Float(0.0))),
            PruneResult::MayMatch
        );
        assert_eq!(
            total_pruner.prune_bloom(&bloom, &Predicate::Eq(Value::Float(0.0))),
            PruneResult::Exclude
        );
        assert_eq!(
            total_pruner.prune_bloom(&bloom, &Predicate::Eq(Value::Float(-0.0))),
            PruneResult::MayMatch
        );
        assert_eq!(
            sql_pruner.prune_bloom(&bloom, &Predicate::Eq(Value::Float(f32::NAN))),
            PruneResult::Exclude
        );
        assert_eq!(
            total_pruner.prune_bloom(&bloom, &Predicate::Eq(Value::Float(f32::NAN))),
            PruneResult::MayMatch
        );
        assert_eq!(
            total_pruner.prune_bloom(&bloom, &Predicate::Eq(Value::Float(-f32::NAN))),
            PruneResult::Exclude
        );
    }

    /// Minimal Thrift `BloomFilterHeader` encoder (`SPLIT_BLOCK` + `XXHASH` + `UNCOMPRESSED`).
    fn encode_bloom_header(num_bytes: i32) -> Vec<u8> {
        let mut out = Vec::new();
        // Field 1: i32 numBytes (zigzag varint).
        out.push(0x15);
        let mut zz = ((num_bytes << 1) ^ (num_bytes >> 31)).cast_unsigned();
        while zz >= 0x80 {
            out.push((zz as u8) | 0x80);
            zz >>= 7;
        }
        out.push(zz as u8);
        // Fields 2, 3, 4: union structs `{ field 1: empty struct }`.
        for _ in 0..3 {
            out.extend_from_slice(&[0x1C, 0x1C, 0x00, 0x00]);
        }
        out.push(0x00);
        out
    }

    /// Minimal Parquet SBBF insertion helper for unit-testing `BloomFilter` probing.
    fn insert_sbbf(bitset: &mut [u8], value: &[u8]) {
        const SALT: [u32; 8] = [
            0x47b6_137b,
            0x4497_4d91,
            0x8824_ad5b,
            0xa2b7_289d,
            0x7054_95c7,
            0x2df1_424b,
            0x9efc_4947,
            0x5c6b_fb31,
        ];
        let hash = xxhash_rust::xxh64::xxh64(value, 0);
        let num_blocks = (bitset.len() / 32) as u64;
        let block_idx = (((hash >> 32) * num_blocks) >> 32) as usize;
        let key = hash as u32;
        for (word_idx, &salt) in SALT.iter().enumerate() {
            let bit = key.wrapping_mul(salt) >> 27;
            let off = block_idx * 32 + word_idx * 4;
            let mut word = u32::from_le_bytes(bitset[off..off + 4].try_into().unwrap());
            word |= 1_u32 << bit;
            bitset[off..off + 4].copy_from_slice(&word.to_le_bytes());
        }
    }

    #[test]
    fn float16_total_order_pruning_soundness() {
        let neg_nan = 0xFE00_u16.to_le_bytes();
        let neg_zero = 0x8000_u16.to_le_bytes();
        let pos_zero = 0x0000_u16.to_le_bytes();
        let pos_one = 0x3C00_u16.to_le_bytes();
        let pos_nan = 0x7E00_u16.to_le_bytes();

        let total_unit = float_unit(
            4,
            Some(0),
            Some(&neg_zero),
            Some(&neg_zero),
            ValueOrder::Float16 { ieee_total: true },
        );
        assert_eq!(
            prune_total::<Float16>(
                &total_unit,
                4,
                true,
                &Predicate::Eq(Value::FixedLenByteArray(&neg_zero))
            ),
            PruneResult::AllMatch
        );
        assert_eq!(
            prune_total::<Float16>(
                &total_unit,
                4,
                true,
                &Predicate::Eq(Value::FixedLenByteArray(&pos_zero))
            ),
            PruneResult::Exclude
        );

        let td_unit = float_unit(
            4,
            None,
            Some(&pos_zero),
            Some(&pos_one),
            ValueOrder::Float16 { ieee_total: false },
        );
        assert_eq!(
            prune_total::<Float16>(
                &td_unit,
                4,
                false,
                &Predicate::Eq(Value::FixedLenByteArray(&neg_zero))
            ),
            PruneResult::MayMatch
        );
        assert_eq!(
            prune_total::<Float16>(
                &td_unit,
                4,
                false,
                &Predicate::Lt(Value::FixedLenByteArray(&neg_zero))
            ),
            PruneResult::MayMatch
        );

        let all_nan = float_unit(
            4,
            Some(4),
            None,
            None,
            ValueOrder::Float16 { ieee_total: false },
        );
        assert_eq!(
            prune_total::<Float16>(
                &all_nan,
                4,
                false,
                &Predicate::Eq(Value::FixedLenByteArray(&pos_one))
            ),
            PruneResult::Exclude
        );
        assert_eq!(
            prune_total::<Float16>(
                &all_nan,
                4,
                false,
                &Predicate::NotEq(Value::FixedLenByteArray(&pos_one))
            ),
            PruneResult::AllMatch
        );
        assert_eq!(
            prune_total::<Float16>(
                &all_nan,
                4,
                false,
                &Predicate::Eq(Value::FixedLenByteArray(&neg_nan))
            ),
            PruneResult::MayMatch
        );
        assert_eq!(
            prune_total::<Float16>(
                &all_nan,
                4,
                false,
                &Predicate::Lt(Value::FixedLenByteArray(&pos_nan))
            ),
            PruneResult::MayMatch
        );
    }

    #[test]
    fn float_total_order_ieee_total_parquet_2249_nan_excluded_bounds() {
        let neg_2_5 = (-2.5_f64).to_le_bytes();
        let pos_zero = 0.0_f64.to_le_bytes();
        let pos_five = 5.0_f64.to_le_bytes();
        let total = ValueOrder::Double { ieee_total: true };

        // PARQUET-2249 / parquet-rs: `Ieee754Total` excludes NaNs from `min_value`/`max_value`
        // when finite values exist and records them in `nan_count`.
        for nan_count in [Some(1), None] {
            let unit = float_unit(4, nan_count, Some(&neg_2_5), Some(&pos_zero), total);
            // Possible `+NaN` / `-NaN` outside `[-2.5, +0.0]` must prevent false `Exclude`.
            assert_eq!(
                prune_total::<f64>(&unit, 4, true, &Predicate::Gt(Value::Double(1.0))),
                PruneResult::MayMatch
            );
            assert_eq!(
                prune_total::<f64>(&unit, 4, true, &Predicate::Lt(Value::Double(-5.0))),
                PruneResult::MayMatch
            );
            // Non-NaN point/range/in predicates still prune soundly.
            assert_eq!(
                prune_total::<f64>(&unit, 4, true, &Predicate::Eq(Value::Double(1.0))),
                PruneResult::Exclude
            );
            assert_eq!(
                prune_total::<f64>(
                    &unit,
                    4,
                    true,
                    &Predicate::Between {
                        low: Value::Double(1.0),
                        high: Value::Double(5.0),
                    }
                ),
                PruneResult::Exclude
            );
            assert_eq!(
                prune_total::<f64>(
                    &unit,
                    4,
                    true,
                    &Predicate::In(&[Value::Double(1.0), Value::Double(2.0)])
                ),
                PruneResult::Exclude
            );
            assert_eq!(
                prune_total::<f64>(&unit, 4, true, &Predicate::NotEq(Value::Double(1.0))),
                PruneResult::AllMatch
            );

            // Exact `-0.0 < +0.0` still holds under `Ieee754Total` even when NaNs exist.
            let pos_unit = float_unit(4, nan_count, Some(&pos_zero), Some(&pos_five), total);
            assert_eq!(
                prune_total::<f64>(&pos_unit, 4, true, &Predicate::Eq(Value::Double(-0.0))),
                PruneResult::Exclude
            );
        }

        // Sorted `ColumnIndex` under `Ieee754Total`: binary search runs when every page has
        // `nan_count == 0`, and falls back when a page records `nan_count > 0`.
        let (ci_with_nan, oi_with_nan, total_rows) = build_page_indexes(
            &[neg_2_5.to_vec(), pos_zero.to_vec()],
            &[pos_zero.to_vec(), pos_five.to_vec()],
            true,
            Some(&[0, 0]),
            Some(&[1, 0]),
            4,
        );
        let pruner = test_pruner(
            PhysicalType::Double,
            None,
            ColumnPruner::FLAG_NON_NULLABLE,
            total,
        )
        .with_float_order(FloatOrder::Total);
        let mut sel = PageSelection::new();
        pruner
            .prune_pages(
                &ci_with_nan,
                &oi_with_nan,
                total_rows,
                &Predicate::Gt(Value::Double(1.0)),
                &mut sel,
            )
            .unwrap();
        assert_eq!(
            sel.results(),
            &[PruneResult::MayMatch, PruneResult::MayMatch]
        );

        let (ci_clean, oi_clean, total_rows_clean) = build_page_indexes(
            &[neg_2_5.to_vec(), pos_zero.to_vec()],
            &[pos_zero.to_vec(), pos_five.to_vec()],
            true,
            Some(&[0, 0]),
            Some(&[0, 0]),
            4,
        );
        pruner
            .prune_pages(
                &ci_clean,
                &oi_clean,
                total_rows_clean,
                &Predicate::Gt(Value::Double(1.0)),
                &mut sel,
            )
            .unwrap();
        assert_eq!(
            sel.results(),
            &[PruneResult::Exclude, PruneResult::MayMatch]
        );
    }
}
