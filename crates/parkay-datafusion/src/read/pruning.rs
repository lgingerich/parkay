//! File-level pruning (`FilePruner` + `EarlyStoppingStream`), constant-column folding, and
//! general `DataFusion` [`PruningPredicate`] row-group statistics pruning.

use std::collections::{HashMap, HashSet};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use arrow_array::{ArrayRef, BooleanArray, RecordBatch, UInt64Array};
use arrow_schema::{DataType, Schema, SchemaRef};
use datafusion_common::pruning::PruningStatistics;
use datafusion_common::stats::Precision;
use datafusion_common::{Column as DFColumn, Result as DFResult, ScalarValue, Statistics};
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_plan::metrics::Count;
use datafusion_pruning::{FilePruner, PruningPredicateBuilder};
use futures_util::{Stream, StreamExt, ready};
use parkay::read::metadata::{ChunkFacts, ChunkSlot, Columns, Request};
use parkay::read::pruning::can_trust_statistics_bounds;
use parkay::types::ColumnOrder;
use parkay_arrow::ParquetFile;

use super::stats::{decode_bound_scalar, unwrap_dictionary_type};

/// Extracts columns whose file-level [`Statistics`] prove every row in the file holds the
/// exact same non-null, non-floating-point constant value (`min == max` and `null_count == 0`).
///
/// Floating-point columns are excluded because `-0.0 == +0.0` in scalar equality while
/// retaining distinct bit patterns.
pub(crate) fn constant_columns_from_stats(
    stats: Option<&Statistics>,
    schema: &Schema,
) -> HashMap<String, ScalarValue> {
    let Some(stats) = stats else {
        return HashMap::new();
    };
    let mut constants = HashMap::new();
    for (field, col_stats) in schema.fields().iter().zip(&stats.column_statistics) {
        if matches!(
            unwrap_dictionary_type(field.data_type()),
            DataType::Float16 | DataType::Float32 | DataType::Float64
        ) {
            continue;
        }
        if col_stats.null_count != Precision::Exact(0) {
            continue;
        }
        if let (Precision::Exact(min_val), Precision::Exact(max_val)) =
            (&col_stats.min_value, &col_stats.max_value)
            && !min_val.is_null()
            && min_val == max_val
        {
            constants.insert(field.name().clone(), min_val.clone());
        }
    }
    constants
}

/// Wraps a `RecordBatch` stream and a [`FilePruner`] to terminate scanning early if a
/// dynamic filter tightens mid-file and proves no more matching rows can exist.
pub(crate) struct EarlyStoppingStream<S> {
    done: bool,
    file_pruner: FilePruner,
    inner: Option<S>,
}

impl<S> EarlyStoppingStream<S> {
    pub(crate) const fn new(stream: S, file_pruner: FilePruner) -> Self {
        Self {
            done: false,
            file_pruner,
            inner: Some(stream),
        }
    }

    fn finish(&mut self) {
        self.done = true;
        self.inner = None;
    }
}

impl<S> Stream for EarlyStoppingStream<S>
where
    S: Stream<Item = DFResult<RecordBatch>> + Unpin,
{
    type Item = DFResult<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.done {
            return Poll::Ready(None);
        }
        let Some(inner) = self.inner.as_mut() else {
            return Poll::Ready(None);
        };
        match ready!(inner.poll_next_unpin(cx)) {
            None => {
                self.finish();
                Poll::Ready(None)
            }
            Some(Err(err)) => {
                self.finish();
                Poll::Ready(Some(Err(err)))
            }
            Some(Ok(batch)) => match self.file_pruner.should_prune() {
                Ok(true) => {
                    self.finish();
                    Poll::Ready(None)
                }
                Ok(false) => Poll::Ready(Some(Ok(batch))),
                Err(err) => {
                    self.finish();
                    Poll::Ready(Some(Err(err)))
                }
            },
        }
    }
}

/// Evaluates `DataFusion`'s general [`PruningPredicate`] against per-row-group Parquet
/// statistics for arbitrary expressions (arithmetic, `OR`, `CAST`, `NOT`, cross-column, etc.).
///
/// Returns `Some(surviving_row_groups)` when at least one row group was pruned (possibly
/// empty when every row group is excluded), or `None` when all row groups survived or
/// pruning is not applicable.
pub(crate) fn prune_row_groups_with_pruning_predicate(
    predicate: &Arc<dyn PhysicalExpr>,
    physical_file_schema: &SchemaRef,
    parquet_file: &ParquetFile,
    error_counter: &Count,
) -> Option<Vec<u32>> {
    let rg_count = parquet_file.row_group_count();
    if rg_count == 0 {
        return None;
    }
    let pruning_pred = PruningPredicateBuilder::new()
        .with_file_schema(Arc::clone(physical_file_schema))
        .with_error_counter(error_counter)
        .build(Arc::clone(predicate))?;
    let stats = ParkayRowGroupPruningStats::new(parquet_file, physical_file_schema);
    let keep = pruning_pred.prune(&stats).ok()?;
    if keep.len() != rg_count as usize || keep.iter().all(|&k| k) {
        return None;
    }
    let surviving: Vec<u32> = keep
        .into_iter()
        .enumerate()
        .filter_map(|(idx, kept)| kept.then(|| u32::try_from(idx).ok()).flatten())
        .collect();
    Some(surviving)
}

/// [`PruningStatistics`] adapter over a [`ParquetFile`]'s per-row-group statistics.
struct ParkayRowGroupPruningStats<'a> {
    file: &'a ParquetFile,
    schema: &'a Schema,
    column_orders: Option<Vec<ColumnOrder>>,
}

impl<'a> ParkayRowGroupPruningStats<'a> {
    fn new(file: &'a ParquetFile, schema: &'a Schema) -> Self {
        let column_orders = file
            .metadata()
            .column_orders()
            .ok()
            .flatten()
            .and_then(|orders| orders.collect::<Result<Vec<_>, _>>().ok());
        Self {
            file,
            schema,
            column_orders,
        }
    }

    fn resolve_flat_column(&self, column: &DFColumn) -> Option<(usize, u32)> {
        let field_idx = self.schema.index_of(column.name()).ok()?;
        let leaf_idx = self.file.flat_leaf_column(column.name())?;
        let node = self.file.parquet_schema().column(leaf_idx)?;
        if node.repetition_level_max() != 0 {
            return None;
        }
        Some((field_idx, leaf_idx))
    }

    fn extract_bounds(&self, column: &DFColumn, is_max: bool) -> Option<ArrayRef> {
        let (field_idx, leaf_idx) = self.resolve_flat_column(column)?;
        let arrow_type = self.schema.field(field_idx).data_type();
        let target_type = unwrap_dictionary_type(arrow_type);
        // `ScalarValue::iter_to_array` handles scalar types cleanly; unwrap dictionary bounds.
        if matches!(arrow_type, DataType::Dictionary(_, _)) {
            return None;
        }
        let null_scalar = ScalarValue::try_from(target_type).ok()?;

        let metadata = self.file.metadata();
        let parquet_schema = self.file.parquet_schema();
        let rg_count = metadata.row_group_count();
        let node = parquet_schema.column(leaf_idx)?;
        let phys = node.physical_type()?;
        let logical = node.logical_type();
        let type_length = node.type_length();
        let col_order = self
            .column_orders
            .as_ref()
            .and_then(|orders| orders.get(leaf_idx as usize).copied());
        let created_by = metadata.created_by().unwrap_or(Some("parquet-mr"));

        let mut facts = ChunkFacts::new();
        let cols = [leaf_idx];
        metadata
            .extract(
                &Request::new(Columns::Indices(&cols), 0..rg_count).with_statistics(),
                &mut facts,
            )
            .ok()?;

        let mut values = Vec::with_capacity(rg_count as usize);
        let mut any_valid = false;
        for rg in 0..rg_count {
            let slot = ChunkSlot {
                row_group: rg,
                column: 0,
            };
            let decoded = facts.statistics(slot).and_then(|stats| {
                if !can_trust_statistics_bounds(
                    phys,
                    logical,
                    type_length,
                    col_order,
                    created_by,
                    stats.bounds_are_deprecated(),
                    stats.nan_count(),
                ) {
                    return None;
                }
                let bytes = if is_max {
                    stats.max(metadata, &facts)?
                } else {
                    stats.min(metadata, &facts)?
                };
                decode_bound_scalar(bytes, phys, logical, type_length, target_type)
            });
            match decoded {
                Some(v) => {
                    any_valid = true;
                    values.push(v);
                }
                None => values.push(null_scalar.clone()),
            }
        }
        if !any_valid {
            return None;
        }
        ScalarValue::iter_to_array(values).ok()
    }
}

impl PruningStatistics for ParkayRowGroupPruningStats<'_> {
    fn min_values(&self, column: &DFColumn) -> Option<ArrayRef> {
        self.extract_bounds(column, false)
    }

    fn max_values(&self, column: &DFColumn) -> Option<ArrayRef> {
        self.extract_bounds(column, true)
    }

    fn num_containers(&self) -> usize {
        self.file.row_group_count() as usize
    }

    fn null_counts(&self, column: &DFColumn) -> Option<ArrayRef> {
        let (_field_idx, leaf_idx) = self.resolve_flat_column(column)?;
        let metadata = self.file.metadata();
        let node = self.file.parquet_schema().column(leaf_idx)?;
        let is_required = node.definition_level_max() == 0;
        let rg_count = metadata.row_group_count();

        let mut facts = ChunkFacts::new();
        let cols = [leaf_idx];
        metadata
            .extract(
                &Request::new(Columns::Indices(&cols), 0..rg_count).with_statistics(),
                &mut facts,
            )
            .ok()?;

        let mut counts: Vec<Option<u64>> = Vec::with_capacity(rg_count as usize);
        let mut any_valid = false;
        for rg in 0..rg_count {
            let nc = if is_required {
                Some(0)
            } else {
                facts
                    .statistics(ChunkSlot {
                        row_group: rg,
                        column: 0,
                    })
                    .and_then(parkay::read::metadata::Statistics::null_count)
            };
            if nc.is_some() {
                any_valid = true;
            }
            counts.push(nc);
        }
        if !any_valid {
            return None;
        }
        Some(Arc::new(UInt64Array::from(counts)))
    }

    fn row_counts(&self) -> Option<ArrayRef> {
        let metadata = self.file.metadata();
        let rg_count = metadata.row_group_count();
        let counts: Vec<Option<u64>> = (0..rg_count)
            .map(|rg| metadata.row_group_row_count(rg))
            .collect();
        Some(Arc::new(UInt64Array::from(counts)))
    }

    fn contained(
        &self,
        _column: &DFColumn,
        _values: &HashSet<ScalarValue>,
    ) -> Option<BooleanArray> {
        None
    }
}
