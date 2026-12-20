//! Sans-I/O row-filter vocabulary ([`RowFilter`], [`ColumnFilter`], [`FilterPredicate`],
//! [`FilterValue`]) and schema-validated filter compilation.
//!
//! A [`RowFilter`] holds a conjunction (`AND`) of single-column [`ColumnFilter`]
//! predicates evaluated during row-group statistics pruning, Bloom-filter pruning,
//! page-index pruning, and late-materialization row-level filtering.

pub(crate) mod pipeline;

use std::collections::HashMap;

use arrow_array::{BooleanArray, RecordBatch};
use parkay::read::metadata::Metadata;
pub use parkay::read::pruning::FloatOrder;
use parkay::read::pruning::{ColumnPruner, Predicate, Value};
use parkay::schema::Schema as ParquetSchema;

use crate::ArrowError;

/// Arbitrary caller-supplied predicate evaluated during late-materialization filtering.
///
/// Enables query engines to push expressions (such as `URL LIKE '%google%'` or cross-column
/// comparisons like `l_commitdate < l_receiptdate`) into
/// [`RowGroupDecoder`](crate::RowGroupDecoder)'s deferred filter loop without decoding
/// unreferenced payload columns for rejected rows.
pub trait BatchPredicate: Send + Sync {
    /// Top-level Arrow field indices in the reader's projected `arrow_schema()` required to
    /// evaluate this predicate.
    fn projected_field_indices(&self) -> &[usize];

    /// Returns `true` if this predicate is currently a guaranteed no-op (matches every row)
    /// and can be skipped without decoding its columns or constructing a mini-batch.
    ///
    /// Dynamic predicates may override this to return `true` while their snapshot is
    /// `lit(true)` or already enforced losslessly by [`DynamicRowFilter`] for the active
    /// row group.
    fn is_noop(&self) -> bool {
        false
    }

    /// Evaluates this predicate on a [`RecordBatch`] containing only the fields named by
    /// [`Self::projected_field_indices`] (in that exact order).
    ///
    /// Returns a [`BooleanArray`] of length `batch.num_rows()` where `true` keeps the row
    /// and `false` or null drops the row.
    ///
    /// # Errors
    ///
    /// Returns an error if predicate evaluation fails.
    fn evaluate(&self, batch: &RecordBatch) -> Result<BooleanArray, ArrowError>;
}

/// Dynamic per-row-group [`RowFilter`] supplier evaluated before each row group.
///
/// Enables query engines (such as `DataFusion`'s `TopK` and hash-join dynamic filter
/// pushdown) to tighten row-group statistics, Bloom-filter, page-index, and
/// late-materialization predicates as execution progresses.
pub trait DynamicRowFilter: Send + Sync {
    /// Monotonic snapshot generation counter for the current filter.
    ///
    /// Returning the same generation as the previous call lets the reader reuse the
    /// already-compiled filter without recompiling it.
    ///
    /// # Concurrency contract
    ///
    /// Implementations shared across threads must publish updated filter state *before*
    /// advancing `generation()` (for example, storing the new threshold with `Release`
    /// ordering before incrementing the generation counter, and loading `generation()`
    /// with `Acquire` ordering). Advancing `generation()` first can cause a reader to
    /// cache the new generation against a stale snapshot.
    fn generation(&self) -> u64;

    /// Returns the current [`RowFilter`] snapshot (combined conjunctively with any static
    /// [`RowFilter`] attached via `with_filter`), or `None` when no dynamic predicates
    /// are currently active.
    ///
    /// # Errors
    ///
    /// Returns an error if producing the current filter snapshot fails.
    fn current_filter(&self) -> Result<Option<RowFilter>, ArrowError>;
}

/// Owned typed literal value for a [`FilterPredicate`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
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
    /// Borrows this literal as a zero-copy [`parkay::read::pruning::Value`].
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

impl From<i8> for FilterValue {
    #[inline]
    fn from(value: i8) -> Self {
        Self::Int32(i32::from(value))
    }
}

impl From<i16> for FilterValue {
    #[inline]
    fn from(value: i16) -> Self {
        Self::Int32(i32::from(value))
    }
}

impl From<u8> for FilterValue {
    #[inline]
    fn from(value: u8) -> Self {
        Self::Int32(i32::from(value))
    }
}

impl From<u16> for FilterValue {
    #[inline]
    fn from(value: u16) -> Self {
        Self::Int32(i32::from(value))
    }
}

impl From<i32> for FilterValue {
    #[inline]
    fn from(value: i32) -> Self {
        Self::Int32(value)
    }
}

impl From<u32> for FilterValue {
    #[inline]
    fn from(value: u32) -> Self {
        Self::Int32(value.cast_signed())
    }
}

impl From<i64> for FilterValue {
    #[inline]
    fn from(value: i64) -> Self {
        Self::Int64(value)
    }
}

impl From<u64> for FilterValue {
    #[inline]
    fn from(value: u64) -> Self {
        Self::Int64(value.cast_signed())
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
    /// Byte/string column starts with `prefix` (`LIKE 'prefix%'` / `ILIKE 'prefix%'`).
    StartsWith {
        /// Prefix bytes to match.
        prefix: Vec<u8>,
        /// When `true`, compares ASCII letters (`A-Z` / `a-z`) case-insensitively.
        ignore_ascii_case: bool,
    },
    /// Byte/string column ends with `suffix` (`LIKE '%suffix'` / `ILIKE '%suffix'`).
    EndsWith {
        /// Suffix bytes to match.
        suffix: Vec<u8>,
        /// When `true`, compares ASCII letters (`A-Z` / `a-z`) case-insensitively.
        ignore_ascii_case: bool,
    },
    /// Byte/string column contains `needle` (`LIKE '%needle%'` / `ILIKE '%needle%'`).
    Contains {
        /// Substring bytes to match.
        needle: Vec<u8>,
        /// When `true`, compares ASCII letters (`A-Z` / `a-z`) case-insensitively.
        ignore_ascii_case: bool,
    },
    /// Byte/string column matches a SQL `LIKE` / `ILIKE` pattern (`%` matches 0+ bytes,
    /// `_` matches 1 UTF-8 character or 1 invalid byte, `\` escapes the next byte).
    Like {
        /// SQL `LIKE` pattern bytes.
        pattern: Vec<u8>,
        /// When `true`, compares ASCII letters (`A-Z` / `a-z`) case-insensitively.
        ignore_ascii_case: bool,
    },
    /// Byte/string column equals the literal under ASCII case-insensitive comparison.
    EqIgnoreAsciiCase(Vec<u8>),
    /// Byte/string column does not equal the literal under ASCII case-insensitive
    /// comparison.
    NotEqIgnoreAsciiCase(Vec<u8>),
    /// Byte/string column equals at least one literal in the list under ASCII
    /// case-insensitive comparison.
    InIgnoreAsciiCase(Vec<Vec<u8>>),
}

impl FilterPredicate {
    pub(crate) fn with_borrowed<R>(&self, f: impl FnOnce(&Predicate<'_>) -> R) -> R {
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
            Self::StartsWith {
                prefix,
                ignore_ascii_case,
            } => f(&Predicate::StartsWith {
                prefix: prefix.as_slice(),
                ignore_ascii_case: *ignore_ascii_case,
            }),
            Self::EndsWith {
                suffix,
                ignore_ascii_case,
            } => f(&Predicate::EndsWith {
                suffix: suffix.as_slice(),
                ignore_ascii_case: *ignore_ascii_case,
            }),
            Self::Contains {
                needle,
                ignore_ascii_case,
            } => f(&Predicate::Contains {
                needle: needle.as_slice(),
                ignore_ascii_case: *ignore_ascii_case,
            }),
            Self::Like {
                pattern,
                ignore_ascii_case,
            } => f(&Predicate::Like {
                pattern: pattern.as_slice(),
                ignore_ascii_case: *ignore_ascii_case,
            }),
            Self::EqIgnoreAsciiCase(lit) => f(&Predicate::EqIgnoreAsciiCase(lit.as_slice())),
            Self::NotEqIgnoreAsciiCase(lit) => f(&Predicate::NotEqIgnoreAsciiCase(lit.as_slice())),
            Self::InIgnoreAsciiCase(values) => {
                let borrowed: Vec<&[u8]> = values.iter().map(Vec::as_slice).collect();
                f(&Predicate::InIgnoreAsciiCase(&borrowed))
            }
        }
    }

    pub(crate) const fn supports_bloom(&self) -> bool {
        matches!(self, Self::Eq(_) | Self::In(_))
    }

    /// Relative evaluation cost for Stage 4a / Stage 4b predicate reordering: levels-only
    /// checks first, then fixed-width comparisons, then variable-width / `IN` checks, then
    /// pattern matching.
    pub(crate) const fn eval_cost(&self, is_variable: bool) -> u8 {
        match self {
            Self::IsNull | Self::IsNotNull => 0,
            Self::Eq(_)
            | Self::NotEq(_)
            | Self::Lt(_)
            | Self::LtEq(_)
            | Self::Gt(_)
            | Self::GtEq(_)
            | Self::Between { .. } => 1 + is_variable as u8,
            Self::In(list) => {
                if !is_variable && list.len() <= 8 {
                    1
                } else {
                    2
                }
            }
            Self::StartsWith { .. } | Self::EndsWith { .. } => 3,
            Self::Contains { .. }
            | Self::Like { .. }
            | Self::EqIgnoreAsciiCase(_)
            | Self::NotEqIgnoreAsciiCase(_)
            | Self::InIgnoreAsciiCase(_) => 4,
        }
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
    float_order: FloatOrder,
}

impl ColumnFilter {
    /// Creates a filter targeting a leaf column by name (or dot-separated path such as
    /// `"user.id"` for fields inside a struct).
    #[must_use]
    pub fn new(column: impl Into<String>, predicate: FilterPredicate) -> Self {
        Self {
            target: ColumnTarget::Name(column.into()),
            predicate,
            float_order: FloatOrder::Sql,
        }
    }

    /// Creates a filter targeting a Parquet leaf column by zero-based leaf index.
    #[must_use]
    pub const fn by_leaf(column_index: u32, predicate: FilterPredicate) -> Self {
        Self {
            target: ColumnTarget::Leaf(column_index),
            predicate,
            float_order: FloatOrder::Sql,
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

    /// Shorthand for case-sensitive `col LIKE 'prefix%'`.
    #[must_use]
    pub fn starts_with(column: impl Into<String>, prefix: impl Into<Vec<u8>>) -> Self {
        Self::new(
            column,
            FilterPredicate::StartsWith {
                prefix: prefix.into(),
                ignore_ascii_case: false,
            },
        )
    }

    /// Shorthand for case-sensitive `col LIKE '%suffix'`.
    #[must_use]
    pub fn ends_with(column: impl Into<String>, suffix: impl Into<Vec<u8>>) -> Self {
        Self::new(
            column,
            FilterPredicate::EndsWith {
                suffix: suffix.into(),
                ignore_ascii_case: false,
            },
        )
    }

    /// Shorthand for case-sensitive `col LIKE '%needle%'`.
    #[must_use]
    pub fn contains(column: impl Into<String>, needle: impl Into<Vec<u8>>) -> Self {
        Self::new(
            column,
            FilterPredicate::Contains {
                needle: needle.into(),
                ignore_ascii_case: false,
            },
        )
    }

    /// Shorthand for case-sensitive SQL `col LIKE pattern`.
    #[must_use]
    pub fn like(column: impl Into<String>, pattern: impl Into<Vec<u8>>) -> Self {
        Self::new(
            column,
            FilterPredicate::Like {
                pattern: pattern.into(),
                ignore_ascii_case: false,
            },
        )
    }

    /// Shorthand for ASCII case-insensitive SQL `col ILIKE pattern`.
    #[must_use]
    pub fn ilike(column: impl Into<String>, pattern: impl Into<Vec<u8>>) -> Self {
        Self::new(
            column,
            FilterPredicate::Like {
                pattern: pattern.into(),
                ignore_ascii_case: true,
            },
        )
    }

    /// Shorthand for ASCII case-insensitive `col = value`.
    #[must_use]
    pub fn eq_ignore_ascii_case(column: impl Into<String>, value: impl Into<Vec<u8>>) -> Self {
        Self::new(column, FilterPredicate::EqIgnoreAsciiCase(value.into()))
    }

    /// Configures floating-point comparison semantics (`FLOAT`, `DOUBLE`, `FLOAT16`)
    /// for this predicate.
    ///
    /// Defaults to [`FloatOrder::Sql`]. Set to [`FloatOrder::Total`] for exact IEEE 754
    /// `totalOrder` semantics (`-NaN < -∞ < ... < -0.0 < +0.0 < ... < +∞ < +NaN`).
    #[must_use]
    pub const fn with_float_order(mut self, float_order: FloatOrder) -> Self {
        self.float_order = float_order;
        self
    }

    /// Floating-point comparison semantics active on this filter.
    #[must_use]
    pub const fn float_order(&self) -> FloatOrder {
        self.float_order
    }

    /// The predicate applied to the target column.
    #[must_use]
    pub const fn predicate(&self) -> &FilterPredicate {
        &self.predicate
    }

    /// The zero-based Parquet leaf column index when constructed via [`Self::by_leaf`].
    #[must_use]
    pub const fn leaf_index(&self) -> Option<u32> {
        match self.target {
            ColumnTarget::Leaf(idx) => Some(idx),
            ColumnTarget::Name(_) => None,
        }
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

impl From<ColumnFilter> for RowFilter {
    fn from(predicate: ColumnFilter) -> Self {
        Self::single(predicate)
    }
}

impl FromIterator<ColumnFilter> for RowFilter {
    fn from_iter<T: IntoIterator<Item = ColumnFilter>>(iter: T) -> Self {
        Self {
            predicates: iter.into_iter().collect(),
        }
    }
}

impl Extend<ColumnFilter> for RowFilter {
    fn extend<T: IntoIterator<Item = ColumnFilter>>(&mut self, iter: T) {
        self.predicates.extend(iter);
    }
}

/// Precompiled per-column pruning metadata for a [`CompiledFilter`].
#[derive(Debug)]
pub(crate) struct CompiledFilterColumn {
    pub(crate) column_index: u32,
    pub(crate) pruner: ColumnPruner,
}

/// One resolved predicate referencing an entry in `CompiledFilter::columns`.
#[derive(Debug)]
pub(crate) struct CompiledPredicate {
    pub(crate) column_pos: usize,
    pub(crate) predicate: FilterPredicate,
    pub(crate) float_order: FloatOrder,
}

/// A [`FilterPredicate`] paired with its floating-point comparison semantics for
/// batch-synchronous evaluation on already-decoded Arrow arrays.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DeferredPredicate {
    pub(crate) predicate: FilterPredicate,
    pub(crate) float_order: FloatOrder,
}

/// Schema-validated, precomputed filter plan reused across every row group in a file.
#[derive(Debug)]
pub(crate) struct CompiledFilter {
    pub(crate) columns: Vec<CompiledFilterColumn>,
    pub(crate) column_indices: Vec<u32>,
    pub(crate) predicates: Vec<CompiledPredicate>,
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
                float_order: cf.float_order,
            });
        }

        Ok(Self {
            columns,
            column_indices,
            predicates,
        })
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
            for (col_idx, node) in parquet_schema.columns().enumerate() {
                if node.matches_dotted_path(name) {
                    return Ok(col_idx as u32);
                }
            }
            Err(ArrowError::InvalidFilter {
                reason: format!("unknown filter column `{name}`"),
            })
        }
    }
}
