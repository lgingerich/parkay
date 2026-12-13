//! Row-group, Bloom-filter, page-index, and late-materialization row filtering for
//! `parkay-arrow`.
//!
//! A [`RowFilter`] holds a conjunction (`AND`) of single-column [`ColumnFilter`]
//! predicates. Before decoding any projected column chunk in a row group,
//! [`evaluate_row_group`] runs four stages in increasing I/O cost order:
//!
//! 1. **Row-group statistics pruning** via [`ColumnPruner::prune_row_group`] (zero I/O).
//! 2. **Bloom filter pruning** via [`ColumnPruner::prune_bloom`] for `Eq`/`In` predicates.
//! 3. **Page-index pruning** via [`ColumnPruner::prune_pages`] using `ColumnIndex` +
//!    `OffsetIndex` to mask out excluded pages and bypass row-level evaluation on
//!    `AllMatch` pages.
//! 4. **Late-materialization row-level filtering** via [`ColumnReader::filter`] /
//!    [`ColumnReader::filter_indexed`] on filter columns only, short-circuiting as soon
//!    as zero rows remain so projected columns are never fetched or decoded for empty
//!    row groups.

use std::collections::HashMap;

use bytes::Bytes;
use parkay::Limits;
use parkay::column::{
    Chunk, ChunkBytes, Codecs, ColumnReader, ReadOptions, RowSelectionMut, Stopped,
};
use parkay::metadata::{
    ChunkFacts, ChunkSlot, Columns, Metadata, Request, Schema as ParquetSchema,
};
use parkay::pruning::{
    BloomFilter, BloomFilterHeader, ColumnIndex, ColumnPruner, OffsetIndex, PageSelection,
    Predicate, PruneResult, Value,
};

use crate::ArrowError;
use crate::reader::ChunkReader;

/// Initial prefix bytes fetched when probing a pre-Parquet-2.10 Bloom filter that omits
/// `bloom_filter_length` in column metadata.
const BLOOM_HEADER_PROBE_BYTES: u64 = 64;

/// Owned typed literal value for a [`FilterPredicate`].
#[derive(Debug, Clone, PartialEq)]
pub enum FilterValue {
    /// A `BOOLEAN` literal.
    Boolean(bool),
    /// An `INT32` literal (signed or unsigned bit pattern matching the column's logical type).
    Int32(i32),
    /// An `INT64` literal (signed or unsigned bit pattern matching the column's logical type).
    Int64(i64),
    /// A 32-bit IEEE 754 `FLOAT` literal.
    Float(f32),
    /// A 64-bit IEEE 754 `DOUBLE` literal.
    Double(f64),
    /// A variable-length `BYTE_ARRAY` literal (UTF-8 strings, binary, or byte-array decimals).
    ByteArray(Vec<u8>),
    /// A `FIXED_LEN_BYTE_ARRAY` literal (raw bytes, `FLOAT16`, UUID, or fixed-width decimals).
    FixedLenByteArray(Vec<u8>),
    /// A legacy 12-byte `INT96` timestamp literal.
    Int96([u8; 12]),
}

impl FilterValue {
    /// Borrows this literal as a zero-copy [`parkay::pruning::Value`].
    #[must_use]
    pub fn as_value(&self) -> Value<'_> {
        match self {
            Self::Boolean(v) => Value::Boolean(*v),
            Self::Int32(v) => Value::Int32(*v),
            Self::Int64(v) => Value::Int64(*v),
            Self::Float(v) => Value::Float(*v),
            Self::Double(v) => Value::Double(*v),
            Self::ByteArray(v) => Value::ByteArray(v.as_slice()),
            Self::FixedLenByteArray(v) => Value::FixedLenByteArray(v.as_slice()),
            Self::Int96(v) => Value::Int96(*v),
        }
    }
}

impl From<bool> for FilterValue {
    #[inline]
    fn from(value: bool) -> Self {
        Self::Boolean(value)
    }
}

impl From<i32> for FilterValue {
    #[inline]
    fn from(value: i32) -> Self {
        Self::Int32(value)
    }
}

impl From<i64> for FilterValue {
    #[inline]
    fn from(value: i64) -> Self {
        Self::Int64(value)
    }
}

impl From<f32> for FilterValue {
    #[inline]
    fn from(value: f32) -> Self {
        Self::Float(value)
    }
}

impl From<f64> for FilterValue {
    #[inline]
    fn from(value: f64) -> Self {
        Self::Double(value)
    }
}

impl From<&str> for FilterValue {
    #[inline]
    fn from(value: &str) -> Self {
        Self::ByteArray(value.as_bytes().to_vec())
    }
}

impl From<String> for FilterValue {
    #[inline]
    fn from(value: String) -> Self {
        Self::ByteArray(value.into_bytes())
    }
}

impl From<&[u8]> for FilterValue {
    #[inline]
    fn from(value: &[u8]) -> Self {
        Self::ByteArray(value.to_vec())
    }
}

impl From<Vec<u8>> for FilterValue {
    #[inline]
    fn from(value: Vec<u8>) -> Self {
        Self::ByteArray(value)
    }
}

impl From<[u8; 12]> for FilterValue {
    #[inline]
    fn from(value: [u8; 12]) -> Self {
        Self::Int96(value)
    }
}

/// Owned single-column predicate evaluated during pruning and late-materialization filtering.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum FilterPredicate {
    /// Column value equals the literal (`col = value`).
    Eq(FilterValue),
    /// Column value does not equal the literal (`col != value`).
    NotEq(FilterValue),
    /// Column value is strictly less than the literal (`col < value`).
    Lt(FilterValue),
    /// Column value is less than or equal to the literal (`col <= value`).
    LtEq(FilterValue),
    /// Column value is strictly greater than the literal (`col > value`).
    Gt(FilterValue),
    /// Column value is greater than or equal to the literal (`col >= value`).
    GtEq(FilterValue),
    /// Column value lies in the closed interval `[low, high]` (`low <= col <= high`).
    Between {
        /// Inclusive lower bound.
        low: FilterValue,
        /// Inclusive upper bound.
        high: FilterValue,
    },
    /// Column value equals at least one literal in the list (`col IN (...)`).
    In(Vec<FilterValue>),
    /// Column value is null (`col IS NULL`).
    IsNull,
    /// Column value is not null (`col IS NOT NULL`).
    IsNotNull,
}

impl FilterPredicate {
    fn with_borrowed<R>(&self, f: impl FnOnce(&Predicate<'_>) -> R) -> R {
        match self {
            Self::Eq(v) => f(&Predicate::Eq(v.as_value())),
            Self::NotEq(v) => f(&Predicate::NotEq(v.as_value())),
            Self::Lt(v) => f(&Predicate::Lt(v.as_value())),
            Self::LtEq(v) => f(&Predicate::LtEq(v.as_value())),
            Self::Gt(v) => f(&Predicate::Gt(v.as_value())),
            Self::GtEq(v) => f(&Predicate::GtEq(v.as_value())),
            Self::Between { low, high } => f(&Predicate::Between {
                low: low.as_value(),
                high: high.as_value(),
            }),
            Self::In(values) => {
                let borrowed: Vec<Value<'_>> = values.iter().map(FilterValue::as_value).collect();
                f(&Predicate::In(&borrowed))
            }
            Self::IsNull => f(&Predicate::IsNull),
            Self::IsNotNull => f(&Predicate::IsNotNull),
        }
    }

    const fn supports_bloom(&self) -> bool {
        matches!(self, Self::Eq(_) | Self::In(_))
    }
}

/// Target leaf column of a [`ColumnFilter`].
#[derive(Debug, Clone, PartialEq, Eq)]
enum ColumnTarget {
    /// Column name (or dot-separated Parquet path for nested non-repeated struct fields).
    Name(String),
    /// Zero-based Parquet leaf column index.
    Leaf(u32),
}

/// A single-column filter combining a target column and a [`FilterPredicate`].
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnFilter {
    target: ColumnTarget,
    predicate: FilterPredicate,
}

impl ColumnFilter {
    /// Creates a filter targeting a leaf column by name (or dot-separated path such as
    /// `"user.id"` for fields inside a struct).
    #[must_use]
    pub fn new(column: impl Into<String>, predicate: FilterPredicate) -> Self {
        Self {
            target: ColumnTarget::Name(column.into()),
            predicate,
        }
    }

    /// Creates a filter targeting a Parquet leaf column by zero-based leaf index.
    #[must_use]
    pub const fn by_leaf(column_index: u32, predicate: FilterPredicate) -> Self {
        Self {
            target: ColumnTarget::Leaf(column_index),
            predicate,
        }
    }

    /// Shorthand for `col = value`.
    #[must_use]
    pub fn eq(column: impl Into<String>, value: impl Into<FilterValue>) -> Self {
        Self::new(column, FilterPredicate::Eq(value.into()))
    }

    /// Shorthand for `col != value`.
    #[must_use]
    pub fn not_eq(column: impl Into<String>, value: impl Into<FilterValue>) -> Self {
        Self::new(column, FilterPredicate::NotEq(value.into()))
    }

    /// Shorthand for `col < value`.
    #[must_use]
    pub fn lt(column: impl Into<String>, value: impl Into<FilterValue>) -> Self {
        Self::new(column, FilterPredicate::Lt(value.into()))
    }

    /// Shorthand for `col <= value`.
    #[must_use]
    pub fn lt_eq(column: impl Into<String>, value: impl Into<FilterValue>) -> Self {
        Self::new(column, FilterPredicate::LtEq(value.into()))
    }

    /// Shorthand for `col > value`.
    #[must_use]
    pub fn gt(column: impl Into<String>, value: impl Into<FilterValue>) -> Self {
        Self::new(column, FilterPredicate::Gt(value.into()))
    }

    /// Shorthand for `col >= value`.
    #[must_use]
    pub fn gt_eq(column: impl Into<String>, value: impl Into<FilterValue>) -> Self {
        Self::new(column, FilterPredicate::GtEq(value.into()))
    }

    /// Shorthand for `low <= col <= high`.
    #[must_use]
    pub fn between(
        column: impl Into<String>,
        low: impl Into<FilterValue>,
        high: impl Into<FilterValue>,
    ) -> Self {
        Self::new(
            column,
            FilterPredicate::Between {
                low: low.into(),
                high: high.into(),
            },
        )
    }

    /// Shorthand for `col IN (...)`.
    #[must_use]
    pub fn is_in<I, V>(column: impl Into<String>, values: I) -> Self
    where
        I: IntoIterator<Item = V>,
        V: Into<FilterValue>,
    {
        Self::new(
            column,
            FilterPredicate::In(values.into_iter().map(Into::into).collect()),
        )
    }

    /// Shorthand for `col IS NULL`.
    #[must_use]
    pub fn is_null(column: impl Into<String>) -> Self {
        Self::new(column, FilterPredicate::IsNull)
    }

    /// Shorthand for `col IS NOT NULL`.
    #[must_use]
    pub fn is_not_null(column: impl Into<String>) -> Self {
        Self::new(column, FilterPredicate::IsNotNull)
    }

    /// The predicate applied to the target column.
    #[must_use]
    pub const fn predicate(&self) -> &FilterPredicate {
        &self.predicate
    }
}

/// Conjunction (`AND`) of [`ColumnFilter`] predicates applied during Parquet reading.
///
/// Filter columns do not need to appear in the reader's [`Projection`](crate::Projection):
/// filtering happens before projected columns are fetched or decoded.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RowFilter {
    predicates: Vec<ColumnFilter>,
}

impl RowFilter {
    /// Creates a [`RowFilter`] from a list of conjunctive column predicates.
    #[must_use]
    pub const fn new(predicates: Vec<ColumnFilter>) -> Self {
        Self { predicates }
    }

    /// Creates a [`RowFilter`] containing a single column predicate.
    #[must_use]
    pub fn single(predicate: ColumnFilter) -> Self {
        Self {
            predicates: vec![predicate],
        }
    }

    /// Appends another conjunctive (`AND`) predicate.
    #[must_use]
    pub fn and(mut self, predicate: ColumnFilter) -> Self {
        self.predicates.push(predicate);
        self
    }

    /// Returns `true` if this filter has no predicates.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.predicates.is_empty()
    }

    /// Returns the conjunctive predicates in evaluation order.
    #[must_use]
    pub fn predicates(&self) -> &[ColumnFilter] {
        &self.predicates
    }
}

/// Precompiled per-column pruning metadata for a [`CompiledFilter`].
#[derive(Debug)]
struct CompiledFilterColumn {
    column_index: u32,
    pruner: ColumnPruner,
}

/// One resolved predicate referencing an entry in `CompiledFilter::columns`.
#[derive(Debug)]
struct CompiledPredicate {
    column_pos: usize,
    predicate: FilterPredicate,
}

/// Schema-validated, precomputed filter plan reused across every row group in a file.
#[derive(Debug)]
pub(crate) struct CompiledFilter {
    columns: Vec<CompiledFilterColumn>,
    column_indices: Vec<u32>,
    predicates: Vec<CompiledPredicate>,
}

impl CompiledFilter {
    /// Resolves every [`ColumnFilter`] in `filter` against `parquet_schema` and builds a
    /// reusable [`ColumnPruner`] per distinct filter column.
    pub(crate) fn try_new(
        filter: &RowFilter,
        parquet_schema: &ParquetSchema,
        metadata: &Metadata,
    ) -> Result<Self, ArrowError> {
        let created_by = metadata.created_by()?;
        let column_orders = match metadata.column_orders()? {
            Some(iter) => Some(iter.collect::<Result<Vec<_>, _>>()?),
            None => None,
        };

        let mut col_lookup: HashMap<u32, usize> = HashMap::new();
        let mut columns: Vec<CompiledFilterColumn> = Vec::new();
        let mut column_indices: Vec<u32> = Vec::new();
        let mut predicates: Vec<CompiledPredicate> = Vec::with_capacity(filter.predicates.len());

        for cf in &filter.predicates {
            let col_idx = resolve_filter_column(&cf.target, parquet_schema)?;
            let Some(node) = parquet_schema.column(col_idx) else {
                return Err(ArrowError::InvalidFilter {
                    reason: format!("filter leaf column index {col_idx} out of range"),
                });
            };
            if node.repetition_level_max() > 0 {
                return Err(ArrowError::InvalidFilter {
                    reason: format!(
                        "cannot filter on repeated column `{}` (leaf {col_idx})",
                        node.path().join(".")
                    ),
                });
            }

            let column_pos = if let Some(&pos) = col_lookup.get(&col_idx) {
                pos
            } else {
                let order = column_orders
                    .as_ref()
                    .and_then(|orders| orders.get(col_idx as usize).copied());
                let pruner = ColumnPruner::new(node, order, created_by);
                let pos = columns.len();
                columns.push(CompiledFilterColumn {
                    column_index: col_idx,
                    pruner,
                });
                column_indices.push(col_idx);
                col_lookup.insert(col_idx, pos);
                pos
            };

            predicates.push(CompiledPredicate {
                column_pos,
                predicate: cf.predicate.clone(),
            });
        }

        Ok(Self {
            columns,
            column_indices,
            predicates,
        })
    }

    pub(crate) const fn is_empty(&self) -> bool {
        self.predicates.is_empty()
    }
}

fn resolve_filter_column(
    target: &ColumnTarget,
    parquet_schema: &ParquetSchema,
) -> Result<u32, ArrowError> {
    match target {
        ColumnTarget::Leaf(idx) => {
            if *idx >= parquet_schema.column_count() {
                return Err(ArrowError::InvalidFilter {
                    reason: format!(
                        "filter leaf column index {idx} out of range (schema has {} leaves)",
                        parquet_schema.column_count()
                    ),
                });
            }
            Ok(*idx)
        }
        ColumnTarget::Name(name) => {
            for col_idx in 0..parquet_schema.column_count() {
                if let Some(node) = parquet_schema.column(col_idx)
                    && node.path().join(".") == *name
                {
                    return Ok(col_idx);
                }
            }
            Err(ArrowError::InvalidFilter {
                reason: format!("unknown filter column `{name}`"),
            })
        }
    }
}

/// Reusable scratch buffers for pruning and filtering row groups without per-RG allocations.
pub(crate) struct FilterScratch {
    facts: ChunkFacts,
    column_index: ColumnIndex,
    page_selection: PageSelection,
    codecs: Codecs,
    reader: ColumnReader,
}

impl FilterScratch {
    pub(crate) fn new() -> Self {
        Self {
            facts: ChunkFacts::new(),
            column_index: ColumnIndex::new(),
            page_selection: PageSelection::new(),
            codecs: Codecs::new(),
            reader: ColumnReader::new(),
        }
    }
}

/// Result of running Stages 1–4 filtering on one row group.
pub(crate) enum RowGroupFilterOutcome {
    /// Zero rows in this row group can match; skip fetching projected columns entirely.
    Skip,
    /// Every row in this row group matched; decode without row-selection overhead.
    AllRows {
        prefetched_chunks: HashMap<u32, (u64, Bytes)>,
    },
    /// A strict non-empty subset of rows matched; decode only selected rows.
    Selected {
        bitmask: Vec<u8>,
        prefetched_chunks: HashMap<u32, (u64, Bytes)>,
        offset_indexes: HashMap<u32, OffsetIndex>,
    },
}

/// Per-predicate tracking across Stages 1–4 within one row group.
struct PredicateState {
    needs_row_eval: bool,
    /// When page-index pruning produced both `AllMatch` and `MayMatch` pages for this
    /// predicate, records a bitmask of `MayMatch` rows so Stage 4 skips `AllMatch` pages
    /// without decompressing them.
    may_match_mask: Option<Vec<u8>>,
}

/// Evaluates `filter` against row group `row_group_index` using Stages 1–4 (statistics,
/// Bloom filter, page index, and late-materialization row-level filtering).
pub(crate) fn evaluate_row_group<R: ChunkReader>(
    filter: &CompiledFilter,
    reader: &R,
    metadata: &Metadata,
    parquet_schema: &ParquetSchema,
    row_group_index: usize,
    limits: &Limits,
    scratch: &mut FilterScratch,
) -> Result<RowGroupFilterOutcome, ArrowError> {
    if filter.is_empty() {
        return Ok(RowGroupFilterOutcome::AllRows {
            prefetched_chunks: HashMap::new(),
        });
    }

    let Ok(rg_u32) = u32::try_from(row_group_index) else {
        return Err(ArrowError::InvalidRowGroup {
            index: row_group_index,
            row_group_count: metadata.row_group_count() as usize,
        });
    };
    let Some(rg_rows) = metadata.row_group_row_count(rg_u32) else {
        return Err(ArrowError::InvalidRowGroup {
            index: row_group_index,
            row_group_count: metadata.row_group_count() as usize,
        });
    };
    if rg_rows == 0 {
        return Ok(RowGroupFilterOutcome::Skip);
    }
    let Ok(rg_rows_u32) = u32::try_from(rg_rows) else {
        return Err(ArrowError::InvalidRowSelection {
            reason: format!("row group has {rg_rows} rows, exceeding u32::MAX for filtering"),
        });
    };

    let request = Request::new(Columns::Indices(&filter.column_indices), rg_u32..rg_u32 + 1)
        .with_location()
        .with_statistics()
        .with_page_index_locations()
        .with_bloom_filter_locations();
    metadata.extract(&request, &mut scratch.facts)?;

    // Stage 1: Row-group statistics pruning (zero I/O).
    let Some(mut states) = stage_row_group_stats(filter, metadata, rg_rows, &scratch.facts) else {
        return Ok(RowGroupFilterOutcome::Skip);
    };
    if states.iter().all(|s| !s.needs_row_eval) {
        return Ok(RowGroupFilterOutcome::AllRows {
            prefetched_chunks: HashMap::new(),
        });
    }

    // Stage 2: Bloom filter pruning (tiny I/O, only for remaining Eq / In predicates).
    if !stage_bloom_filters(filter, &states, reader, &scratch.facts, limits)? {
        return Ok(RowGroupFilterOutcome::Skip);
    }

    // Initialize the row-group selection bitmask (all 1s).
    let byte_len = (rg_rows_u32 as usize).div_ceil(8);
    let mut selection_bytes = vec![0_u8; byte_len];
    {
        let mut sel = RowSelectionMut::new(&mut selection_bytes, rg_rows_u32)?;
        sel.fill(true);
    }

    // Stage 3: Page-index pruning (`ColumnIndex` + `OffsetIndex`).
    let mut offset_indexes: HashMap<u32, OffsetIndex> = HashMap::new();
    if !stage_page_indexes(
        filter,
        &mut states,
        reader,
        rg_rows,
        rg_rows_u32,
        limits,
        scratch,
        &mut selection_bytes,
        &mut offset_indexes,
    )? {
        return Ok(RowGroupFilterOutcome::Skip);
    }

    // Stage 4: Late-materialization row-level filtering on filter columns only.
    let mut prefetched_chunks: HashMap<u32, (u64, Bytes)> = HashMap::new();
    if !stage_row_level_filter(
        filter,
        &states,
        reader,
        parquet_schema,
        rg_rows,
        rg_rows_u32,
        limits,
        scratch,
        &offset_indexes,
        &mut selection_bytes,
        &mut prefetched_chunks,
    )? {
        return Ok(RowGroupFilterOutcome::Skip);
    }

    let final_sel = RowSelectionMut::new(&mut selection_bytes, rg_rows_u32)?;
    if final_sel.all_selected() {
        Ok(RowGroupFilterOutcome::AllRows { prefetched_chunks })
    } else {
        Ok(RowGroupFilterOutcome::Selected {
            bitmask: selection_bytes,
            prefetched_chunks,
            offset_indexes,
        })
    }
}

/// Stage 1: evaluates every predicate against row-group statistics; returns `None` if any
/// predicate excludes the entire row group.
fn stage_row_group_stats(
    filter: &CompiledFilter,
    metadata: &Metadata,
    rg_rows: u64,
    facts: &ChunkFacts,
) -> Option<Vec<PredicateState>> {
    let mut states: Vec<PredicateState> = Vec::with_capacity(filter.predicates.len());
    for compiled in &filter.predicates {
        let slot = ChunkSlot {
            row_group: 0,
            column: compiled.column_pos as u32,
        };
        let pruner = &filter.columns[compiled.column_pos].pruner;
        let outcome = if let Some(stats) = facts.statistics(slot) {
            compiled
                .predicate
                .with_borrowed(|pred| pruner.prune_row_group(stats, metadata, rg_rows, pred))
        } else {
            PruneResult::MayMatch
        };
        match outcome {
            PruneResult::Exclude => return None,
            PruneResult::AllMatch => states.push(PredicateState {
                needs_row_eval: false,
                may_match_mask: None,
            }),
            PruneResult::MayMatch => states.push(PredicateState {
                needs_row_eval: true,
                may_match_mask: None,
            }),
        }
    }
    Some(states)
}

/// Stage 2: evaluates remaining `Eq`/`In` predicates against Bloom filters; returns
/// `Ok(false)` if any Bloom filter proves the row group cannot match.
fn stage_bloom_filters<R: ChunkReader>(
    filter: &CompiledFilter,
    states: &[PredicateState],
    reader: &R,
    facts: &ChunkFacts,
    limits: &Limits,
) -> Result<bool, ArrowError> {
    let mut bloom_cache: HashMap<usize, Option<Bytes>> = HashMap::new();
    for (compiled, state) in filter.predicates.iter().zip(states) {
        if !state.needs_row_eval || !compiled.predicate.supports_bloom() {
            continue;
        }
        let col_pos = compiled.column_pos;
        let slot = ChunkSlot {
            row_group: 0,
            column: col_pos as u32,
        };
        let bloom_bytes = if let Some(cached) = bloom_cache.get(&col_pos) {
            cached.as_ref()
        } else {
            let fetched = if let Some(loc) = facts.bloom_filter_location(slot) {
                Some(fetch_bloom_bytes(reader, loc.offset(), loc.size(), limits)?)
            } else {
                None
            };
            bloom_cache.insert(col_pos, fetched);
            bloom_cache.get(&col_pos).and_then(Option::as_ref)
        };
        if let Some(bytes) = bloom_bytes {
            let bloom = BloomFilter::decode(bytes, limits)?;
            let pruner = &filter.columns[col_pos].pruner;
            let outcome = compiled
                .predicate
                .with_borrowed(|pred| pruner.prune_bloom(&bloom, pred));
            if outcome == PruneResult::Exclude {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// Stage 3: evaluates remaining predicates against page indexes (`ColumnIndex` +
/// `OffsetIndex`), clearing excluded page row ranges in `selection_bytes` and recording
/// `MayMatch` masks where `AllMatch` pages can be bypassed. Returns `Ok(false)` if zero
/// rows survive.
#[expect(
    clippy::too_many_arguments,
    reason = "internal pipeline stage threading reusable scratch and selection state"
)]
fn stage_page_indexes<R: ChunkReader>(
    filter: &CompiledFilter,
    states: &mut [PredicateState],
    reader: &R,
    rg_rows: u64,
    rg_rows_u32: u32,
    limits: &Limits,
    scratch: &mut FilterScratch,
    selection_bytes: &mut [u8],
    offset_indexes: &mut HashMap<u32, OffsetIndex>,
) -> Result<bool, ArrowError> {
    let byte_len = selection_bytes.len();
    let mut column_index_bytes: HashMap<u32, Bytes> = HashMap::new();
    for (compiled, state) in filter.predicates.iter().zip(states.iter_mut()) {
        if !state.needs_row_eval {
            continue;
        }
        let col_pos = compiled.column_pos;
        let col_idx = filter.columns[col_pos].column_index;
        let slot = ChunkSlot {
            row_group: 0,
            column: col_pos as u32,
        };
        let Some(locs) = scratch.facts.page_index_locations(slot) else {
            continue;
        };
        let (Some(ci_range), Some(oi_range)) = (locs.column_index(), locs.offset_index()) else {
            continue;
        };

        if let std::collections::hash_map::Entry::Vacant(entry) = offset_indexes.entry(col_idx) {
            let oi_bytes = reader.get_bytes(oi_range.offset()..oi_range.end())?;
            let mut oi = OffsetIndex::new();
            oi.decode(&oi_bytes, rg_rows, limits)?;
            entry.insert(oi);
        }
        let ci_raw = if let Some(cached) = column_index_bytes.get(&col_idx) {
            cached
        } else {
            let fetched = reader.get_bytes(ci_range.offset()..ci_range.end())?;
            column_index_bytes.insert(col_idx, fetched);
            &column_index_bytes[&col_idx]
        };
        scratch.column_index.decode(ci_raw, limits)?;

        let oi = &offset_indexes[&col_idx];
        let pruner = &filter.columns[col_pos].pruner;
        compiled.predicate.with_borrowed(|pred| {
            pruner.prune_pages(
                &scratch.column_index,
                oi,
                rg_rows,
                pred,
                &mut scratch.page_selection,
            )
        })?;

        if scratch.page_selection.all_excluded() {
            return Ok(false);
        }
        if scratch.page_selection.all_match() {
            state.needs_row_eval = false;
            continue;
        }

        let mut has_may_match = false;
        let mut has_all_match = false;
        for (page_idx, &result) in scratch.page_selection.results().iter().enumerate() {
            match result {
                PruneResult::Exclude => {
                    if let Some(range) = oi.page_row_range(page_idx as u32, rg_rows) {
                        clear_bit_range(selection_bytes, range.start as u32, range.end as u32);
                    }
                }
                PruneResult::AllMatch => has_all_match = true,
                PruneResult::MayMatch => has_may_match = true,
            }
        }

        if !has_may_match {
            state.needs_row_eval = false;
        } else if has_all_match {
            let mut may_mask = vec![0_u8; byte_len];
            for (page_idx, &result) in scratch.page_selection.results().iter().enumerate() {
                if result == PruneResult::MayMatch
                    && let Some(range) = oi.page_row_range(page_idx as u32, rg_rows)
                {
                    set_bit_range(&mut may_mask, range.start as u32, range.end as u32);
                }
            }
            state.may_match_mask = Some(may_mask);
        }

        let sel_check = RowSelectionMut::new(selection_bytes, rg_rows_u32)?;
        if !sel_check.any_selected() {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Stage 4: evaluates remaining predicates row-by-row on filter columns only, short-
/// circuiting immediately if zero rows survive.
#[expect(
    clippy::too_many_arguments,
    reason = "internal pipeline stage threading reusable scratch and prefetch map"
)]
fn stage_row_level_filter<R: ChunkReader>(
    filter: &CompiledFilter,
    states: &[PredicateState],
    reader: &R,
    parquet_schema: &ParquetSchema,
    rg_rows: u64,
    rg_rows_u32: u32,
    limits: &Limits,
    scratch: &mut FilterScratch,
    offset_indexes: &HashMap<u32, OffsetIndex>,
    selection_bytes: &mut [u8],
    prefetched_chunks: &mut HashMap<u32, (u64, Bytes)>,
) -> Result<bool, ArrowError> {
    for (compiled, state) in filter.predicates.iter().zip(states) {
        if !state.needs_row_eval {
            continue;
        }
        let col_pos = compiled.column_pos;
        let col_idx = filter.columns[col_pos].column_index;
        let slot = ChunkSlot {
            row_group: 0,
            column: col_pos as u32,
        };
        let Some(location) = scratch.facts.location(slot) else {
            return Err(ArrowError::InvalidFilter {
                reason: format!("missing chunk location for filter column {col_idx}"),
            });
        };
        let Some(col_node) = parquet_schema.column(col_idx) else {
            return Err(ArrowError::InvalidFilter {
                reason: format!("missing schema node for filter column {col_idx}"),
            });
        };
        let chunk = Chunk::new(col_node, location)?;

        let (chunk_offset, chunk_bytes_buf) = if let Some(cached) = prefetched_chunks.get(&col_idx)
        {
            (cached.0, &cached.1)
        } else {
            let range = chunk.byte_range();
            let start = range.start;
            let fetched = reader.get_bytes(range)?;
            prefetched_chunks.insert(col_idx, (start, fetched));
            let entry = &prefetched_chunks[&col_idx];
            (entry.0, &entry.1)
        };
        let chunk_bytes = ChunkBytes::new(chunk_bytes_buf.as_ref(), chunk_offset);

        scratch.reader.begin(&chunk, limits, ReadOptions::new());
        let oi = offset_indexes.get(&col_idx);

        if let Some(may_mask) = &state.may_match_mask {
            let mut eval_bytes: Vec<u8> = selection_bytes
                .iter()
                .zip(may_mask)
                .map(|(&s, &m)| s & m)
                .collect();
            let any_to_eval = {
                let check = RowSelectionMut::new(&mut eval_bytes, rg_rows_u32)?;
                check.any_selected()
            };
            if any_to_eval {
                run_column_filter(
                    &mut scratch.reader,
                    chunk_bytes,
                    &mut scratch.codecs,
                    oi,
                    rg_rows,
                    &compiled.predicate,
                    &mut eval_bytes,
                    rg_rows_u32,
                    col_idx,
                )?;
                for ((sel_byte, &may_byte), &eval_byte) in
                    selection_bytes.iter_mut().zip(may_mask).zip(&eval_bytes)
                {
                    *sel_byte = (*sel_byte & !may_byte) | eval_byte;
                }
            }
        } else {
            run_column_filter(
                &mut scratch.reader,
                chunk_bytes,
                &mut scratch.codecs,
                oi,
                rg_rows,
                &compiled.predicate,
                selection_bytes,
                rg_rows_u32,
                col_idx,
            )?;
        }

        let sel_check = RowSelectionMut::new(selection_bytes, rg_rows_u32)?;
        if !sel_check.any_selected() {
            return Ok(false);
        }
    }
    Ok(true)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal single-column filter loop helper with explicit inputs"
)]
fn run_column_filter(
    reader: &mut ColumnReader,
    bytes: ChunkBytes<'_>,
    codecs: &mut Codecs,
    offset_index: Option<&OffsetIndex>,
    rg_rows: u64,
    predicate: &FilterPredicate,
    selection_bytes: &mut [u8],
    rg_rows_u32: u32,
    column_index: u32,
) -> Result<(), ArrowError> {
    let mut sel = RowSelectionMut::new(selection_bytes, rg_rows_u32)?;
    let progress = predicate.with_borrowed(|pred| {
        if let Some(oi) = offset_index {
            reader.filter_indexed(bytes, codecs, oi, rg_rows, pred, &mut sel)
        } else {
            reader.filter(bytes, codecs, pred, &mut sel)
        }
    })?;
    if let Some(Stopped::MissingBytes { start, end }) = progress.stopped() {
        return Err(ArrowError::MissingBytes {
            column: column_index,
            start,
            end,
        });
    }
    Ok(())
}

fn fetch_bloom_bytes<R: ChunkReader>(
    reader: &R,
    offset: u64,
    size: Option<u32>,
    limits: &Limits,
) -> Result<Bytes, ArrowError> {
    if let Some(sz) = size {
        let end = offset.saturating_add(u64::from(sz));
        return reader.get_bytes(offset..end);
    }
    let file_len = reader.len();
    let probe_end = offset
        .saturating_add(BLOOM_HEADER_PROBE_BYTES)
        .min(file_len);
    let probe = reader.get_bytes(offset..probe_end)?;
    let header = BloomFilterHeader::decode(&probe, limits)?;
    let total = header.total_size();
    let full_end = offset.saturating_add(total);
    if full_end <= probe_end {
        Ok(probe)
    } else {
        reader.get_bytes(offset..full_end)
    }
}

/// Clears bits in `[start, end)` (LSB-first) within `bits`.
fn clear_bit_range(bits: &mut [u8], start: u32, end: u32) {
    if start >= end {
        return;
    }
    let start_byte = (start / 8) as usize;
    let end_byte = ((end - 1) / 8) as usize;
    let start_bit = start % 8;
    let end_bit = ((end - 1) % 8) + 1;
    if start_byte == end_byte {
        let mask = ((1_u16 << end_bit) - (1_u16 << start_bit)) as u8;
        bits[start_byte] &= !mask;
        return;
    }
    let first_mask = (1_u16 << start_bit).wrapping_sub(1) as u8;
    bits[start_byte] &= first_mask;
    if end_byte > start_byte + 1 {
        bits[start_byte + 1..end_byte].fill(0);
    }
    let last_mask = !((1_u16 << end_bit).wrapping_sub(1) as u8);
    bits[end_byte] &= last_mask;
}

/// Sets bits in `[start, end)` (LSB-first) within `bits`.
fn set_bit_range(bits: &mut [u8], start: u32, end: u32) {
    if start >= end {
        return;
    }
    let start_byte = (start / 8) as usize;
    let end_byte = ((end - 1) / 8) as usize;
    let start_bit = start % 8;
    let end_bit = ((end - 1) % 8) + 1;
    if start_byte == end_byte {
        let mask = ((1_u16 << end_bit) - (1_u16 << start_bit)) as u8;
        bits[start_byte] |= mask;
        return;
    }
    let first_mask = !((1_u16 << start_bit).wrapping_sub(1) as u8);
    bits[start_byte] |= first_mask;
    if end_byte > start_byte + 1 {
        bits[start_byte + 1..end_byte].fill(0xFF);
    }
    let last_mask = ((1_u16 << end_bit).wrapping_sub(1)) as u8;
    bits[end_byte] |= last_mask;
}
