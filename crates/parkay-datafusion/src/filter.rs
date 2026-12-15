//! Translation of `DataFusion` [`PhysicalExpr`] predicates into Parkay [`RowFilter`],
//! [`DynamicRowFilter`], and [`BatchPredicate`] evaluators.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use arrow_array::{BooleanArray, RecordBatch};
use arrow_schema::Schema;
use datafusion_common::ScalarValue;
use datafusion_common::tree_node::{Transformed, TreeNode};
use datafusion_expr::Operator;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::expressions::{
    BinaryExpr, Column, DynamicFilterPhysicalExpr, InListExpr, IsNotNullExpr, IsNullExpr, LikeExpr,
    Literal,
};
use datafusion_physical_expr::utils::{collect_columns, split_conjunction};
use parkay::metadata::Schema as ParquetSchema;
use parkay::types::{LogicalType, PhysicalType, TimeUnit};
use parkay_arrow::{
    ArrowError, BatchPredicate, ColumnFilter, DynamicRowFilter, FilterPredicate, FilterValue,
    RowFilter,
};

/// Returns `true` if `expr` can be pushed down into Parkay's scan filter pipeline.
///
/// Only filters referencing at least one non-nested file column (no partition or virtual
/// columns) are accepted.
pub(crate) fn can_pushdown_filter(expr: &Arc<dyn PhysicalExpr>, file_schema: &Schema) -> bool {
    let cols = collect_columns(expr);
    if cols.is_empty() {
        return false;
    }
    let file_field_count = file_schema.fields().len();
    cols.iter().all(|col| {
        let idx = col.index();
        idx < file_field_count && !file_schema.field(idx).data_type().is_nested()
    })
}

/// Converts a `DataFusion` [`ScalarValue`] to a Parkay [`FilterValue`] matching the target
/// Parquet leaf column's physical and logical types.
///
/// Returns `None` when the scalar is null or cannot be safely represented without loss of
/// precision or unit mismatch.
fn scalar_to_filter_value(
    mut scalar: &ScalarValue,
    phys: PhysicalType,
    logical: Option<LogicalType>,
) -> Option<FilterValue> {
    while let ScalarValue::Dictionary(_, inner) = scalar {
        scalar = inner.as_ref();
    }

    match phys {
        PhysicalType::Boolean => match scalar {
            ScalarValue::Boolean(Some(value)) => Some(FilterValue::Boolean(*value)),
            _ => None,
        },
        PhysicalType::Int32 => scalar_to_int32(scalar, logical),
        PhysicalType::Int64 => scalar_to_int64(scalar, logical),
        PhysicalType::Float => match scalar {
            ScalarValue::Float32(Some(value)) if !value.is_nan() => {
                Some(FilterValue::Float(*value))
            }
            _ => None,
        },
        PhysicalType::Double => match scalar {
            ScalarValue::Float64(Some(value)) if !value.is_nan() => {
                Some(FilterValue::Double(*value))
            }
            _ => None,
        },
        PhysicalType::ByteArray => match scalar {
            ScalarValue::Utf8(Some(text))
            | ScalarValue::LargeUtf8(Some(text))
            | ScalarValue::Utf8View(Some(text)) => Some(FilterValue::from(text.as_str())),
            ScalarValue::Binary(Some(bytes))
            | ScalarValue::LargeBinary(Some(bytes))
            | ScalarValue::BinaryView(Some(bytes)) => Some(FilterValue::from(bytes.as_slice())),
            _ => None,
        },
        PhysicalType::FixedLenByteArray => match scalar {
            ScalarValue::FixedSizeBinary(_, Some(bytes)) => {
                Some(FilterValue::FixedLenByteArray(bytes.clone()))
            }
            _ => None,
        },
        PhysicalType::Int96 => None,
    }
}

fn scalar_to_int32(scalar: &ScalarValue, logical: Option<LogicalType>) -> Option<FilterValue> {
    let is_unsigned = matches!(logical, Some(LogicalType::Integer { signed: false, .. }));
    match scalar {
        ScalarValue::Int8(Some(v)) if !is_unsigned => Some(FilterValue::Int32(i32::from(*v))),
        ScalarValue::Int16(Some(v)) if !is_unsigned => Some(FilterValue::Int32(i32::from(*v))),
        ScalarValue::Int32(Some(v)) if !is_unsigned => Some(FilterValue::Int32(*v)),
        ScalarValue::Date32(Some(v)) => Some(FilterValue::Int32(*v)),
        ScalarValue::UInt8(Some(v)) => Some(FilterValue::Int32(i32::from(*v))),
        ScalarValue::UInt16(Some(v)) => Some(FilterValue::Int32(i32::from(*v))),
        ScalarValue::UInt32(Some(v)) if is_unsigned => Some(FilterValue::Int32(v.cast_signed())),
        ScalarValue::Time32Millisecond(Some(v))
            if matches!(
                logical,
                Some(LogicalType::Time {
                    unit: TimeUnit::Milliseconds,
                    ..
                }) | None
            ) =>
        {
            Some(FilterValue::Int32(*v))
        }
        ScalarValue::Decimal32(Some(v), _, s) if matches!(logical, Some(LogicalType::Decimal { scale, .. }) if scale == i32::from(*s)) => {
            Some(FilterValue::Int32(*v))
        }
        ScalarValue::Decimal128(Some(v), _, s) if matches!(logical, Some(LogicalType::Decimal { scale, .. }) if scale == i32::from(*s)) => {
            i32::try_from(*v).ok().map(FilterValue::Int32)
        }
        _ => None,
    }
}

fn scalar_to_int64(scalar: &ScalarValue, logical: Option<LogicalType>) -> Option<FilterValue> {
    let is_unsigned = matches!(logical, Some(LogicalType::Integer { signed: false, .. }));
    match scalar {
        ScalarValue::Int64(Some(v)) if !is_unsigned => Some(FilterValue::Int64(*v)),
        ScalarValue::Date64(Some(v)) => Some(FilterValue::Int64(*v)),
        ScalarValue::UInt64(Some(v)) if is_unsigned => Some(FilterValue::Int64(v.cast_signed())),
        ScalarValue::TimestampMillisecond(Some(v), _)
            if matches!(
                logical,
                Some(LogicalType::Timestamp {
                    unit: TimeUnit::Milliseconds,
                    ..
                }) | None
            ) =>
        {
            Some(FilterValue::Int64(*v))
        }
        ScalarValue::TimestampMicrosecond(Some(v), _)
            if matches!(
                logical,
                Some(LogicalType::Timestamp {
                    unit: TimeUnit::Microseconds,
                    ..
                }) | None
            ) =>
        {
            Some(FilterValue::Int64(*v))
        }
        ScalarValue::TimestampNanosecond(Some(v), _)
            if matches!(
                logical,
                Some(LogicalType::Timestamp {
                    unit: TimeUnit::Nanoseconds,
                    ..
                }) | None
            ) =>
        {
            Some(FilterValue::Int64(*v))
        }
        ScalarValue::Time64Microsecond(Some(v))
            if matches!(
                logical,
                Some(LogicalType::Time {
                    unit: TimeUnit::Microseconds,
                    ..
                }) | None
            ) =>
        {
            Some(FilterValue::Int64(*v))
        }
        ScalarValue::Time64Nanosecond(Some(v))
            if matches!(
                logical,
                Some(LogicalType::Time {
                    unit: TimeUnit::Nanoseconds,
                    ..
                }) | None
            ) =>
        {
            Some(FilterValue::Int64(*v))
        }
        ScalarValue::Decimal64(Some(v), _, s) if matches!(logical, Some(LogicalType::Decimal { scale, .. }) if scale == i32::from(*s)) => {
            Some(FilterValue::Int64(*v))
        }
        ScalarValue::Decimal128(Some(v), _, s) if matches!(logical, Some(LogicalType::Decimal { scale, .. }) if scale == i32::from(*s)) => {
            i64::try_from(*v).ok().map(FilterValue::Int64)
        }
        _ => None,
    }
}

/// Finds a non-repeated top-level Parquet leaf column by name.
fn find_leaf(
    parquet_schema: &ParquetSchema,
    col_name: &str,
) -> Option<(u32, PhysicalType, Option<LogicalType>)> {
    for idx in 0..parquet_schema.column_count() {
        let node = parquet_schema.column(idx)?;
        let is_top_level = node
            .parent()
            .is_some_and(|parent| parent.parent().is_none());
        if is_top_level && node.name() == col_name && node.repetition_level_max() == 0 {
            return Some((idx, node.physical_type()?, node.logical_type()));
        }
    }
    None
}

const fn flip_op(op: Operator) -> Option<Operator> {
    match op {
        Operator::Eq => Some(Operator::Eq),
        Operator::NotEq => Some(Operator::NotEq),
        Operator::Lt => Some(Operator::Gt),
        Operator::LtEq => Some(Operator::GtEq),
        Operator::Gt => Some(Operator::Lt),
        Operator::GtEq => Some(Operator::LtEq),
        _ => None,
    }
}

/// Translates a `DataFusion` [`PhysicalExpr`] (iteratively splitting `AND` conjunctions and
/// unwrapping [`DynamicFilterPhysicalExpr`] snapshots) into Parkay [`ColumnFilter`]s.
///
/// Returns `true` when the entire expression was translated losslessly into `out` (meaning
/// no fallback [`BatchPredicate`] is needed to preserve exact semantics).
pub(crate) fn translate_phys_expr_to_column_filters(
    root: &Arc<dyn PhysicalExpr>,
    parquet_schema: &ParquetSchema,
    out: &mut Vec<ColumnFilter>,
) -> bool {
    let mut stack: Vec<Arc<dyn PhysicalExpr>> = vec![Arc::clone(root)];
    let mut all_exact = true;

    while let Some(expr) = stack.pop() {
        if let Some(dyn_expr) = expr.downcast_ref::<DynamicFilterPhysicalExpr>() {
            if let Ok(current) = dyn_expr.current() {
                stack.push(current);
            } else {
                all_exact = false;
            }
            continue;
        }

        if let Some(bin) = expr.downcast_ref::<BinaryExpr>() {
            if *bin.op() == Operator::And {
                stack.push(Arc::clone(bin.right()));
                stack.push(Arc::clone(bin.left()));
                continue;
            }
            if !translate_binary_comparison(bin, parquet_schema, out) {
                all_exact = false;
            }
            continue;
        }

        if let Some(in_list) = expr.downcast_ref::<InListExpr>() {
            if !translate_in_list(in_list, parquet_schema, out) {
                all_exact = false;
            }
            continue;
        }

        if let Some(is_null) = expr.downcast_ref::<IsNullExpr>() {
            if let Some(col) = is_null.arg().downcast_ref::<Column>()
                && let Some((leaf_idx, _, _)) = find_leaf(parquet_schema, col.name())
            {
                out.push(ColumnFilter::by_leaf(leaf_idx, FilterPredicate::IsNull));
            } else {
                all_exact = false;
            }
            continue;
        }

        if let Some(is_not_null) = expr.downcast_ref::<IsNotNullExpr>() {
            if let Some(col) = is_not_null.arg().downcast_ref::<Column>()
                && let Some((leaf_idx, _, _)) = find_leaf(parquet_schema, col.name())
            {
                out.push(ColumnFilter::by_leaf(leaf_idx, FilterPredicate::IsNotNull));
            } else {
                all_exact = false;
            }
            continue;
        }

        if let Some(like) = expr.downcast_ref::<LikeExpr>() {
            if !translate_like(like, parquet_schema, out) {
                all_exact = false;
            }
            continue;
        }

        all_exact = false;
    }

    all_exact
}

fn translate_binary_comparison(
    bin: &BinaryExpr,
    parquet_schema: &ParquetSchema,
    out: &mut Vec<ColumnFilter>,
) -> bool {
    let pair = if let (Some(col), Some(lit)) = (
        bin.left().downcast_ref::<Column>(),
        bin.right().downcast_ref::<Literal>(),
    ) {
        Some((col.name(), *bin.op(), lit.value()))
    } else if let (Some(lit), Some(col)) = (
        bin.left().downcast_ref::<Literal>(),
        bin.right().downcast_ref::<Column>(),
    ) {
        flip_op(*bin.op()).map(|op| (col.name(), op, lit.value()))
    } else {
        None
    };

    let Some((col_name, op, scalar)) = pair else {
        return false;
    };
    let Some((leaf_idx, phys, logical)) = find_leaf(parquet_schema, col_name) else {
        return false;
    };
    // Arrow/DataFusion uses total-order float comparison where `NaN > x` is `true`, whereas
    // Parquet `ColumnFilter` uses IEEE 754 semantics (`NaN > x` is `false`). Fall back to
    // `DataFusionBatchPredicate` for float `Gt`/`GtEq` predicates to preserve exact semantics.
    if matches!(phys, PhysicalType::Float | PhysicalType::Double)
        && matches!(op, Operator::Gt | Operator::GtEq)
    {
        return false;
    }
    let Some(val) = scalar_to_filter_value(scalar, phys, logical) else {
        return false;
    };
    let pred = match op {
        Operator::Eq => FilterPredicate::Eq(val),
        Operator::NotEq => FilterPredicate::NotEq(val),
        Operator::Lt => FilterPredicate::Lt(val),
        Operator::LtEq => FilterPredicate::LtEq(val),
        Operator::Gt => FilterPredicate::Gt(val),
        Operator::GtEq => FilterPredicate::GtEq(val),
        _ => return false,
    };
    out.push(ColumnFilter::by_leaf(leaf_idx, pred));
    true
}

fn translate_in_list(
    in_list: &InListExpr,
    parquet_schema: &ParquetSchema,
    out: &mut Vec<ColumnFilter>,
) -> bool {
    if in_list.negated() || in_list.list().is_empty() {
        return false;
    }
    let Some(col) = in_list.expr().downcast_ref::<Column>() else {
        return false;
    };
    let Some((leaf_idx, phys, logical)) = find_leaf(parquet_schema, col.name()) else {
        return false;
    };
    let mut values = Vec::with_capacity(in_list.list().len());
    for item in in_list.list() {
        let Some(lit) = item.downcast_ref::<Literal>() else {
            return false;
        };
        let Some(val) = scalar_to_filter_value(lit.value(), phys, logical) else {
            return false;
        };
        values.push(val);
    }
    out.push(ColumnFilter::by_leaf(leaf_idx, FilterPredicate::In(values)));
    true
}

fn translate_like(
    like: &LikeExpr,
    parquet_schema: &ParquetSchema,
    out: &mut Vec<ColumnFilter>,
) -> bool {
    // Only translate non-negated, case-sensitive `LIKE`: DataFusion `ILIKE` uses Unicode
    // case folding whereas Parkay `Predicate::Like { ignore_ascii_case: true }` is ASCII-only.
    if like.negated() || like.case_insensitive() {
        return false;
    }
    let Some(col) = like.expr().downcast_ref::<Column>() else {
        return false;
    };
    let Some(lit) = like.pattern().downcast_ref::<Literal>() else {
        return false;
    };
    let Some((leaf_idx, phys, logical)) = find_leaf(parquet_schema, col.name()) else {
        return false;
    };
    if phys != PhysicalType::ByteArray {
        return false;
    }
    let Some(FilterValue::ByteArray(pattern)) = scalar_to_filter_value(lit.value(), phys, logical)
    else {
        return false;
    };
    out.push(ColumnFilter::by_leaf(
        leaf_idx,
        FilterPredicate::Like {
            pattern,
            ignore_ascii_case: false,
        },
    ));
    true
}

/// Evaluates an arbitrary static `DataFusion` [`PhysicalExpr`] during Parkay's
/// late-materialization batch filtering stage.
#[derive(Debug)]
pub(crate) struct DataFusionBatchPredicate {
    field_indices: Vec<usize>,
    expr: Arc<dyn PhysicalExpr>,
}

impl DataFusionBatchPredicate {
    /// Compiles `expr` (whose `Column` indices are relative to the unprojected file schema)
    /// into a [`BatchPredicate`] indexed against `read_file_indices` (the columns projected
    /// by the underlying `ParquetRecordBatchStream`).
    pub(crate) fn try_new(
        expr: &Arc<dyn PhysicalExpr>,
        read_file_indices: &[usize],
        file_schema: &Schema,
    ) -> Option<Arc<dyn BatchPredicate>> {
        let (field_indices, file_to_local) =
            resolve_predicate_columns(expr, read_file_indices, file_schema)?;
        let remapped = remap_expr_columns(Arc::clone(expr), &file_to_local).ok()?;
        Some(Arc::new(Self {
            field_indices,
            expr: remapped,
        }))
    }
}

impl BatchPredicate for DataFusionBatchPredicate {
    fn projected_field_indices(&self) -> &[usize] {
        &self.field_indices
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<BooleanArray, ArrowError> {
        evaluate_boolean_expr(&self.expr, batch)
    }
}

/// Bridges one or more `DataFusion` [`DynamicFilterPhysicalExpr`]s to Parkay's per-row-group
/// [`DynamicRowFilter`] (Stages 1–4a: row-group statistics, Bloom filters, page index, and
/// row-level filtering).
#[derive(Debug)]
pub(crate) struct DataFusionDynamicRowFilter {
    filters: Vec<Arc<DynamicFilterPhysicalExpr>>,
    parquet_schema: Arc<ParquetSchema>,
}

impl DataFusionDynamicRowFilter {
    pub(crate) const fn new(
        filters: Vec<Arc<DynamicFilterPhysicalExpr>>,
        parquet_schema: Arc<ParquetSchema>,
    ) -> Self {
        Self {
            filters,
            parquet_schema,
        }
    }
}

impl DynamicRowFilter for DataFusionDynamicRowFilter {
    fn generation(&self) -> u64 {
        self.filters.iter().fold(0_u64, |acc, filter| {
            acc.wrapping_add(filter.snapshot_generation())
        })
    }

    fn current_filter(&self) -> Result<Option<RowFilter>, ArrowError> {
        let mut cols = Vec::new();
        for filter in &self.filters {
            let current = filter.current().map_err(|err| ArrowError::InvalidFilter {
                reason: format!("dynamic filter current() error: {err}"),
            })?;
            translate_phys_expr_to_column_filters(&current, &self.parquet_schema, &mut cols);
        }
        if cols.is_empty() {
            Ok(None)
        } else {
            Ok(Some(RowFilter::new(cols)))
        }
    }
}

#[derive(Debug)]
enum DynamicExprCache {
    Uninitialized,
    AlwaysTrue {
        generation: u64,
    },
    Expr {
        generation: u64,
        expr: Arc<dyn PhysicalExpr>,
    },
}

/// Bridges a `DataFusion` [`DynamicFilterPhysicalExpr`] to Parkay's [`BatchPredicate`]
/// (Stage 4b), caching remapped expressions by `snapshot_generation()` and short-circuiting
/// `lit(true)`.
#[derive(Debug)]
pub(crate) struct DynamicBatchPredicate {
    field_indices: Vec<usize>,
    file_to_local: HashMap<usize, usize>,
    dyn_expr: Arc<DynamicFilterPhysicalExpr>,
    cached: Mutex<DynamicExprCache>,
}

impl DynamicBatchPredicate {
    pub(crate) fn try_new(
        dyn_expr: Arc<DynamicFilterPhysicalExpr>,
        read_file_indices: &[usize],
        file_schema: &Schema,
    ) -> Option<Arc<dyn BatchPredicate>> {
        let cloned = Arc::clone(&dyn_expr);
        let dyn_as_phys: Arc<dyn PhysicalExpr> = cloned;
        let (field_indices, file_to_local) =
            resolve_predicate_columns(&dyn_as_phys, read_file_indices, file_schema)?;
        Some(Arc::new(Self {
            field_indices,
            file_to_local,
            dyn_expr,
            cached: Mutex::new(DynamicExprCache::Uninitialized),
        }))
    }

    fn remap_current(
        &self,
        expr: Arc<dyn PhysicalExpr>,
    ) -> Result<Option<Arc<dyn PhysicalExpr>>, ArrowError> {
        if let Some(lit) = expr.downcast_ref::<Literal>()
            && matches!(lit.value(), ScalarValue::Boolean(Some(true)))
        {
            return Ok(None);
        }
        remap_expr_columns(expr, &self.file_to_local).map(Some)
    }
}

impl BatchPredicate for DynamicBatchPredicate {
    fn projected_field_indices(&self) -> &[usize] {
        &self.field_indices
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<BooleanArray, ArrowError> {
        let generation = self.dyn_expr.snapshot_generation();
        let active_expr = {
            let mut guard = self
                .cached
                .lock()
                .map_err(|err| ArrowError::InvalidFilter {
                    reason: format!("dynamic batch predicate cache lock poisoned: {err}"),
                })?;
            match &*guard {
                DynamicExprCache::AlwaysTrue {
                    generation: cached_gen,
                } if *cached_gen == generation => None,
                DynamicExprCache::Expr {
                    generation: cached_gen,
                    expr,
                } if *cached_gen == generation => Some(Arc::clone(expr)),
                _ => {
                    let current =
                        self.dyn_expr
                            .current()
                            .map_err(|err| ArrowError::InvalidFilter {
                                reason: format!("dynamic batch predicate current() error: {err}"),
                            })?;
                    let remapped = self.remap_current(current)?;
                    *guard = match &remapped {
                        Some(expr) => DynamicExprCache::Expr {
                            generation,
                            expr: Arc::clone(expr),
                        },
                        None => DynamicExprCache::AlwaysTrue { generation },
                    };
                    remapped
                }
            }
        };

        match active_expr {
            Some(expr) => evaluate_boolean_expr(&expr, batch),
            None => Ok(BooleanArray::new(
                datafusion_common::arrow::buffer::BooleanBuffer::new_set(batch.num_rows()),
                None,
            )),
        }
    }
}

/// Partitions a predicate expression into static conjuncts and dynamic filter conjuncts.
pub(crate) fn split_static_and_dynamic_filters(
    predicate: &Arc<dyn PhysicalExpr>,
) -> (
    Vec<Arc<dyn PhysicalExpr>>,
    Vec<Arc<DynamicFilterPhysicalExpr>>,
) {
    let mut static_exprs = Vec::new();
    let mut dynamic_exprs = Vec::new();

    for conjunct in split_conjunction(predicate) {
        if conjunct
            .downcast_ref::<DynamicFilterPhysicalExpr>()
            .is_some()
        {
            let cloned = Arc::clone(conjunct);
            let any_arc: Arc<dyn std::any::Any + Send + Sync> = cloned;
            if let Ok(arc_dyn) = Arc::downcast::<DynamicFilterPhysicalExpr>(any_arc) {
                dynamic_exprs.push(arc_dyn);
            } else {
                static_exprs.push(Arc::clone(conjunct));
            }
        } else {
            static_exprs.push(Arc::clone(conjunct));
        }
    }

    (static_exprs, dynamic_exprs)
}

/// Maps every file column referenced by `expr` to its projected index in `read_file_indices`
/// and builds the sorted `field_indices` + `file_idx -> mini_batch_local_idx` map.
fn resolve_predicate_columns(
    expr: &Arc<dyn PhysicalExpr>,
    read_file_indices: &[usize],
    file_schema: &Schema,
) -> Option<(Vec<usize>, HashMap<usize, usize>)> {
    let cols = collect_columns(expr);
    if cols.is_empty() {
        return None;
    }

    let mut proj_pairs: Vec<(usize, usize)> = Vec::with_capacity(cols.len());
    for col in cols {
        let file_idx = col.index();
        let field = file_schema.fields().get(file_idx)?;
        if field.data_type().is_nested() {
            return None;
        }
        let proj_pos = read_file_indices.iter().position(|&idx| idx == file_idx)?;
        if !proj_pairs.iter().any(|&(p, _)| p == proj_pos) {
            proj_pairs.push((proj_pos, file_idx));
        }
    }

    proj_pairs.sort_unstable_by_key(|&(proj_pos, _)| proj_pos);
    let mut field_indices = Vec::with_capacity(proj_pairs.len());
    let mut file_to_local = HashMap::with_capacity(proj_pairs.len());
    for (local_idx, (proj_pos, file_idx)) in proj_pairs.into_iter().enumerate() {
        field_indices.push(proj_pos);
        file_to_local.insert(file_idx, local_idx);
    }

    Some((field_indices, file_to_local))
}

fn remap_expr_columns(
    expr: Arc<dyn PhysicalExpr>,
    file_to_local: &HashMap<usize, usize>,
) -> Result<Arc<dyn PhysicalExpr>, ArrowError> {
    let transformed = expr
        .transform_down(|node| {
            if let Some(col) = node.downcast_ref::<Column>()
                && let Some(&local_idx) = file_to_local.get(&col.index())
            {
                return Ok(Transformed::yes(Arc::new(Column::new(
                    col.name(),
                    local_idx,
                ))));
            }
            Ok(Transformed::no(node))
        })
        .map_err(|err| ArrowError::InvalidFilter {
            reason: format!("predicate column remap error: {err}"),
        })?;
    Ok(transformed.data)
}

fn evaluate_boolean_expr(
    expr: &Arc<dyn PhysicalExpr>,
    batch: &RecordBatch,
) -> Result<BooleanArray, ArrowError> {
    let col_val = expr
        .evaluate(batch)
        .map_err(|err| ArrowError::InvalidFilter {
            reason: format!("DataFusion batch predicate evaluation error: {err}"),
        })?;
    let array = col_val
        .into_array(batch.num_rows())
        .map_err(|err| ArrowError::InvalidFilter {
            reason: format!("DataFusion batch predicate array conversion error: {err}"),
        })?;
    array
        .as_any()
        .downcast_ref::<BooleanArray>()
        .cloned()
        .ok_or_else(|| ArrowError::InvalidFilter {
            reason: format!(
                "expected BooleanArray from batch predicate, got {}",
                array.data_type()
            ),
        })
}
