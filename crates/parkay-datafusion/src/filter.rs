//! Translation of `DataFusion` [`PhysicalExpr`] predicates into Parkay [`RowFilter`],
//! [`DynamicRowFilter`], and [`BatchPredicate`] evaluators.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};

use arrow_array::{BooleanArray, RecordBatch};
use arrow_schema::{DataType, Schema};
use datafusion_common::tree_node::{Transformed, TreeNode};
use datafusion_common::{DataFusionError, Result as DFResult, ScalarValue};
use datafusion_expr::Operator;
use datafusion_physical_expr::expressions::{
    BinaryExpr, CastExpr, Column, DynamicFilterPhysicalExpr, InListExpr, IsNotNullExpr, IsNullExpr,
    LikeExpr, Literal,
};
use datafusion_physical_expr::utils::{collect_columns, split_conjunction};
use datafusion_physical_expr::{PhysicalExpr, ScalarFunctionExpr};
use parkay::metadata::Schema as ParquetSchema;
use parkay::types::{LogicalType, PhysicalType, TimeUnit};
#[cfg(test)]
use parkay_arrow::ArrowSchemaPlan;
use parkay_arrow::{
    ArrowError, BatchPredicate, ColumnFilter, DynamicRowFilter, FilterPredicate, FilterValue,
    FloatOrder, RowFilter,
};

use crate::stats::unwrap_dictionary_type;

fn is_pushdown_column_type(data_type: &DataType) -> bool {
    let leaf = unwrap_dictionary_type(data_type);
    !leaf.is_nested() && !matches!(leaf, DataType::Null)
}

/// Returns `true` if `expr` can be pushed down into Parkay's scan filter pipeline.
///
/// Every top-level `AND` conjunct must reference at least one non-nested, non-`Null` file
/// column (no 0-column constants/volatile expressions, partition columns, or virtual
/// columns).
pub(crate) fn can_pushdown_filter(expr: &Arc<dyn PhysicalExpr>, file_schema: &Schema) -> bool {
    let conjuncts = split_conjunction(expr);
    if conjuncts.is_empty() {
        return false;
    }
    let file_field_count = file_schema.fields().len();
    conjuncts.into_iter().all(|conjunct| {
        let cols = collect_columns(conjunct);
        if cols.is_empty() {
            return false;
        }
        cols.iter().all(|col| {
            let idx = col.index();
            idx < file_field_count && is_pushdown_column_type(file_schema.field(idx).data_type())
        })
    })
}

/// Returns `true` when a Parquet leaf uses IEEE 754 floating-point semantics.
///
/// `DataFusion` evaluates floating-point comparisons (`=`, `!=`, `<`, `<=`, `>`, `>=`, `IN`)
/// under IEEE 754 `totalOrder` (`-NaN < -∞ < ... < -0.0 < +0.0 < ... < +∞ < +NaN`), which
/// matches Parkay's [`FloatOrder::Total`].
const fn is_floating_point_leaf(phys: PhysicalType, logical: Option<LogicalType>) -> bool {
    matches!(phys, PhysicalType::Float | PhysicalType::Double)
        || matches!(logical, Some(LogicalType::Float16))
}

const fn float_order_for_leaf(phys: PhysicalType, logical: Option<LogicalType>) -> FloatOrder {
    if is_floating_point_leaf(phys, logical) {
        FloatOrder::Total
    } else {
        FloatOrder::Sql
    }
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
    type_length: Option<u32>,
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
            ScalarValue::Float32(Some(value)) => Some(FilterValue::Float(*value)),
            _ => None,
        },
        PhysicalType::Double => match scalar {
            ScalarValue::Float64(Some(value)) => Some(FilterValue::Double(*value)),
            _ => None,
        },
        PhysicalType::Int96 => None,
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
            ScalarValue::Float16(Some(value))
                if logical == Some(LogicalType::Float16) && type_length == Some(2) =>
            {
                Some(FilterValue::FixedLenByteArray(value.to_le_bytes().to_vec()))
            }
            ScalarValue::FixedSizeBinary(_, Some(bytes))
                if logical != Some(LogicalType::Float16) =>
            {
                Some(FilterValue::FixedLenByteArray(bytes.clone()))
            }
            ScalarValue::Decimal128(Some(value), _, scale)
                if matches!(
                    logical,
                    Some(LogicalType::Decimal { scale: s, .. }) if s == i32::from(*scale)
                ) =>
            {
                let len = usize::try_from(type_length?).ok()?;
                encode_be_signed_i128(*value, len).map(FilterValue::FixedLenByteArray)
            }
            _ => None,
        },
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
        ScalarValue::Time32Second(Some(v)) if logical.is_none() => Some(FilterValue::Int32(*v)),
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
        ScalarValue::TimestampSecond(Some(v), _) if logical.is_none() => {
            Some(FilterValue::Int64(*v))
        }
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
        ScalarValue::DurationSecond(Some(v))
        | ScalarValue::DurationMillisecond(Some(v))
        | ScalarValue::DurationMicrosecond(Some(v))
        | ScalarValue::DurationNanosecond(Some(v))
            if logical.is_none() =>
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

/// Resolves top-level Arrow field names to Parquet leaf column indices and types using
/// [`ArrowSchemaPlan::flat_leaf_column`] (honoring `PARQUET:field_id` mappings from
/// embedded `"ARROW:schema"` metadata rather than matching raw Parquet leaf names).
#[derive(Debug, Clone)]
pub(crate) struct LeafResolver {
    parquet_schema: Arc<ParquetSchema>,
    arrow_name_to_leaf: HashMap<String, (u32, DataType)>,
}

impl LeafResolver {
    #[cfg(test)]
    pub(crate) fn from_plan(parquet_schema: Arc<ParquetSchema>, plan: &ArrowSchemaPlan) -> Self {
        let mut arrow_name_to_leaf = HashMap::new();
        for field in plan.arrow_schema().fields() {
            if let Some(leaf_idx) = plan.flat_leaf_column(field.name()) {
                arrow_name_to_leaf
                    .entry(field.name().clone())
                    .or_insert_with(|| (leaf_idx, field.data_type().clone()));
            }
        }
        Self {
            parquet_schema,
            arrow_name_to_leaf,
        }
    }

    /// Builds a [`LeafResolver`] for only the columns in `column_names` using a zero-cost
    /// lookup that avoids resolving deferred `DictionaryPolicy::Preserve` across unprojected
    /// columns on wide tables.
    pub(crate) fn from_columns<'a>(
        parquet_schema: Arc<ParquetSchema>,
        column_names: impl IntoIterator<Item = &'a str>,
        mut lookup: impl FnMut(&str) -> Option<(u32, DataType)>,
    ) -> Self {
        let mut arrow_name_to_leaf = HashMap::new();
        for name in column_names {
            if arrow_name_to_leaf.contains_key(name) {
                continue;
            }
            if let Some(entry) = lookup(name) {
                arrow_name_to_leaf.insert(name.to_owned(), entry);
            }
        }
        Self {
            parquet_schema,
            arrow_name_to_leaf,
        }
    }

    fn resolve(
        &self,
        col_name: &str,
    ) -> Option<(u32, PhysicalType, Option<LogicalType>, Option<u32>)> {
        let &(leaf_idx, _) = self.arrow_name_to_leaf.get(col_name)?;
        let node = self.parquet_schema.column(leaf_idx)?;
        if node.repetition_level_max() != 0 {
            return None;
        }
        Some((
            leaf_idx,
            node.physical_type()?,
            node.logical_type(),
            node.type_length(),
        ))
    }

    fn arrow_type(&self, col_name: &str) -> Option<&DataType> {
        self.arrow_name_to_leaf
            .get(col_name)
            .map(|(_, data_type)| data_type)
    }
}

const fn is_string_type(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
    )
}

const fn is_binary_type(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView
    )
}

fn is_lossless_representation_cast(from: &DataType, to: &DataType) -> bool {
    if from == to {
        return true;
    }
    if matches!(to, DataType::Dictionary(_, _)) {
        return false;
    }
    let from_leaf = unwrap_dictionary_type(from);
    if from_leaf == to {
        return true;
    }
    (is_string_type(from_leaf) && is_string_type(to))
        || (is_binary_type(from_leaf) && is_binary_type(to))
}

const MAX_CAST_DEPTH: usize = 16;

/// Iteratively unwraps lossless representation-only [`CastExpr`] wrappers (string/binary view
/// or offset-width casts and `Dictionary(_, V) -> V` unwrapping) around a [`Column`].
fn unwrap_lossless_column<'a>(
    expr: &'a Arc<dyn PhysicalExpr>,
    leaf_resolver: &LeafResolver,
) -> Option<&'a Column> {
    if let Some(col) = expr.downcast_ref::<Column>() {
        return Some(col);
    }
    let mut cast_targets: [&DataType; MAX_CAST_DEPTH] = [&DataType::Null; MAX_CAST_DEPTH];
    let mut depth = 0_usize;
    let mut current = expr;
    while let Some(cast) = current.downcast_ref::<CastExpr>() {
        if depth >= MAX_CAST_DEPTH {
            return None;
        }
        cast_targets[depth] = cast.cast_type();
        depth += 1;
        current = cast.expr();
    }
    let col = current.downcast_ref::<Column>()?;
    let mut current_type = leaf_resolver.arrow_type(col.name())?;
    for target in cast_targets[..depth].iter().rev() {
        if !is_lossless_representation_cast(current_type, target) {
            return None;
        }
        current_type = target;
    }
    Some(col)
}

const fn flip_op(op: Operator) -> Option<Operator> {
    match op {
        Operator::Eq => Some(Operator::Eq),
        Operator::NotEq => Some(Operator::NotEq),
        Operator::Lt => Some(Operator::Gt),
        Operator::LtEq => Some(Operator::GtEq),
        Operator::Gt => Some(Operator::Lt),
        Operator::GtEq => Some(Operator::LtEq),
        Operator::IsDistinctFrom => Some(Operator::IsDistinctFrom),
        Operator::IsNotDistinctFrom => Some(Operator::IsNotDistinctFrom),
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
    leaf_resolver: &LeafResolver,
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
            if *bin.op() == Operator::Or {
                if !translate_or_to_in_list(bin, leaf_resolver, out) {
                    all_exact = false;
                }
                continue;
            }
            if !translate_binary_comparison(bin, leaf_resolver, out) {
                all_exact = false;
            }
            continue;
        }

        if let Some(in_list) = expr.downcast_ref::<InListExpr>() {
            if !translate_in_list(in_list, leaf_resolver, out) {
                all_exact = false;
            }
            continue;
        }

        if let Some(is_null) = expr.downcast_ref::<IsNullExpr>() {
            if let Some(col) = unwrap_lossless_column(is_null.arg(), leaf_resolver)
                && let Some((leaf_idx, _, _, _)) = leaf_resolver.resolve(col.name())
            {
                out.push(ColumnFilter::by_leaf(leaf_idx, FilterPredicate::IsNull));
            } else {
                all_exact = false;
            }
            continue;
        }

        if let Some(is_not_null) = expr.downcast_ref::<IsNotNullExpr>() {
            if let Some(col) = unwrap_lossless_column(is_not_null.arg(), leaf_resolver)
                && let Some((leaf_idx, _, _, _)) = leaf_resolver.resolve(col.name())
            {
                out.push(ColumnFilter::by_leaf(leaf_idx, FilterPredicate::IsNotNull));
            } else {
                all_exact = false;
            }
            continue;
        }

        if let Some(like) = expr.downcast_ref::<LikeExpr>() {
            if !translate_like(like, leaf_resolver, out) {
                all_exact = false;
            }
            continue;
        }

        if let Some(func) = expr.downcast_ref::<ScalarFunctionExpr>() {
            if !translate_string_udf(func, leaf_resolver, out) {
                all_exact = false;
            }
            continue;
        }

        all_exact = false;
    }

    all_exact
}

/// If `val` is a floating-point zero (`-0.0` or `+0.0`) for `FLOAT`, `DOUBLE`, or
/// `FLOAT16`, returns `Some((neg_zero, pos_zero))`.
///
/// `DataFusion` (via `arrow-ord`) orders floats under IEEE 754 `totalOrder` except that
/// `-0.0 == +0.0`. Because `-0.0` and `+0.0` are adjacent in IEEE 754 `totalOrder`, every
/// comparison against `±0.0` lowers losslessly into exact [`FloatOrder::Total`] predicates.
fn float_zero_pair(
    val: &FilterValue,
    phys: PhysicalType,
    logical: Option<LogicalType>,
) -> Option<(FilterValue, FilterValue)> {
    match (phys, logical, val) {
        (PhysicalType::Float, _, FilterValue::Float(v)) if *v == 0.0 => {
            Some((FilterValue::Float(-0.0), FilterValue::Float(0.0)))
        }
        (PhysicalType::Double, _, FilterValue::Double(v)) if *v == 0.0 => {
            Some((FilterValue::Double(-0.0), FilterValue::Double(0.0)))
        }
        (
            PhysicalType::FixedLenByteArray,
            Some(LogicalType::Float16),
            FilterValue::FixedLenByteArray(bytes),
        ) if bytes.as_slice() == [0x00, 0x00] || bytes.as_slice() == [0x00, 0x80] => Some((
            FilterValue::FixedLenByteArray(vec![0x00, 0x80]),
            FilterValue::FixedLenByteArray(vec![0x00, 0x00]),
        )),
        _ => None,
    }
}

fn push_float_zero_comparison(
    leaf_idx: u32,
    op: Operator,
    neg_zero: FilterValue,
    pos_zero: FilterValue,
    out: &mut Vec<ColumnFilter>,
) -> bool {
    match op {
        Operator::Eq => out.push(
            ColumnFilter::by_leaf(leaf_idx, FilterPredicate::In(vec![neg_zero, pos_zero]))
                .with_float_order(FloatOrder::Total),
        ),
        Operator::NotEq => {
            out.push(
                ColumnFilter::by_leaf(leaf_idx, FilterPredicate::NotEq(neg_zero))
                    .with_float_order(FloatOrder::Total),
            );
            out.push(
                ColumnFilter::by_leaf(leaf_idx, FilterPredicate::NotEq(pos_zero))
                    .with_float_order(FloatOrder::Total),
            );
        }
        Operator::Lt => out.push(
            ColumnFilter::by_leaf(leaf_idx, FilterPredicate::Lt(neg_zero))
                .with_float_order(FloatOrder::Total),
        ),
        Operator::LtEq => out.push(
            ColumnFilter::by_leaf(leaf_idx, FilterPredicate::LtEq(pos_zero))
                .with_float_order(FloatOrder::Total),
        ),
        Operator::Gt => out.push(
            ColumnFilter::by_leaf(leaf_idx, FilterPredicate::Gt(pos_zero))
                .with_float_order(FloatOrder::Total),
        ),
        Operator::GtEq => out.push(
            ColumnFilter::by_leaf(leaf_idx, FilterPredicate::GtEq(neg_zero))
                .with_float_order(FloatOrder::Total),
        ),
        _ => return false,
    }
    true
}

fn push_literal_filter_value(
    lit: &Literal,
    phys: PhysicalType,
    logical: Option<LogicalType>,
    type_length: Option<u32>,
    values: &mut Vec<FilterValue>,
) -> bool {
    let Some(val) = scalar_to_filter_value(lit.value(), phys, logical, type_length) else {
        return false;
    };
    if let Some((neg_zero, pos_zero)) = float_zero_pair(&val, phys, logical) {
        values.push(neg_zero);
        values.push(pos_zero);
    } else {
        values.push(val);
    }
    true
}

fn translate_binary_comparison(
    bin: &BinaryExpr,
    leaf_resolver: &LeafResolver,
    out: &mut Vec<ColumnFilter>,
) -> bool {
    let pair = if let (Some(col), Some(lit)) = (
        unwrap_lossless_column(bin.left(), leaf_resolver),
        bin.right().downcast_ref::<Literal>(),
    ) {
        Some((col.name(), *bin.op(), lit.value()))
    } else if let (Some(lit), Some(col)) = (
        bin.left().downcast_ref::<Literal>(),
        unwrap_lossless_column(bin.right(), leaf_resolver),
    ) {
        flip_op(*bin.op()).map(|op| (col.name(), op, lit.value()))
    } else {
        None
    };

    let Some((col_name, op, scalar)) = pair else {
        return false;
    };
    let Some((leaf_idx, phys, logical, type_length)) = leaf_resolver.resolve(col_name) else {
        return false;
    };

    let effective_op = match op {
        Operator::IsNotDistinctFrom if scalar.is_null() => {
            out.push(ColumnFilter::by_leaf(leaf_idx, FilterPredicate::IsNull));
            return true;
        }
        Operator::IsDistinctFrom if scalar.is_null() => {
            out.push(ColumnFilter::by_leaf(leaf_idx, FilterPredicate::IsNotNull));
            return true;
        }
        Operator::IsNotDistinctFrom => Operator::Eq,
        Operator::IsDistinctFrom => return false,
        other => other,
    };

    let Some(val) = scalar_to_filter_value(scalar, phys, logical, type_length) else {
        return false;
    };
    let float_order = float_order_for_leaf(phys, logical);

    if let Some((neg_zero, pos_zero)) = float_zero_pair(&val, phys, logical) {
        return push_float_zero_comparison(leaf_idx, effective_op, neg_zero, pos_zero, out);
    }

    let pred = match effective_op {
        Operator::Eq => FilterPredicate::Eq(val),
        Operator::NotEq => FilterPredicate::NotEq(val),
        Operator::Lt => FilterPredicate::Lt(val),
        Operator::LtEq => FilterPredicate::LtEq(val),
        Operator::Gt => FilterPredicate::Gt(val),
        Operator::GtEq => FilterPredicate::GtEq(val),
        _ => return false,
    };
    out.push(ColumnFilter::by_leaf(leaf_idx, pred).with_float_order(float_order));
    true
}

enum OrBranch<'a> {
    Eq(&'a str, &'a Literal),
    InList(&'a str, &'a [Arc<dyn PhysicalExpr>]),
}

fn extract_or_branch<'a>(
    expr: &'a Arc<dyn PhysicalExpr>,
    leaf_resolver: &LeafResolver,
) -> Option<OrBranch<'a>> {
    if let Some(bin) = expr.downcast_ref::<BinaryExpr>() {
        if *bin.op() != Operator::Eq {
            return None;
        }
        if let (Some(col), Some(lit)) = (
            unwrap_lossless_column(bin.left(), leaf_resolver),
            bin.right().downcast_ref::<Literal>(),
        ) {
            return Some(OrBranch::Eq(col.name(), lit));
        }
        if let (Some(lit), Some(col)) = (
            bin.left().downcast_ref::<Literal>(),
            unwrap_lossless_column(bin.right(), leaf_resolver),
        ) {
            return Some(OrBranch::Eq(col.name(), lit));
        }
        return None;
    }
    if let Some(in_list) = expr.downcast_ref::<InListExpr>() {
        if in_list.negated() || in_list.list().is_empty() {
            return None;
        }
        let col = unwrap_lossless_column(in_list.expr(), leaf_resolver)?;
        return Some(OrBranch::InList(col.name(), in_list.list()));
    }
    None
}

const MAX_OR_BRANCHES: usize = 1024;

fn translate_or_to_in_list(
    root: &BinaryExpr,
    leaf_resolver: &LeafResolver,
    out: &mut Vec<ColumnFilter>,
) -> bool {
    let mut stack: Vec<&Arc<dyn PhysicalExpr>> = vec![root.right(), root.left()];
    let mut target: Option<(&str, u32, PhysicalType, Option<LogicalType>, Option<u32>)> = None;
    let mut values: Vec<FilterValue> = Vec::new();
    let mut leaf_count = 0_usize;

    while let Some(expr) = stack.pop() {
        if let Some(bin) = expr.downcast_ref::<BinaryExpr>()
            && *bin.op() == Operator::Or
        {
            if leaf_count + stack.len() + 2 > MAX_OR_BRANCHES {
                return false;
            }
            stack.push(bin.right());
            stack.push(bin.left());
            continue;
        }

        leaf_count += 1;
        if leaf_count > MAX_OR_BRANCHES {
            return false;
        }
        let Some(branch) = extract_or_branch(expr, leaf_resolver) else {
            return false;
        };
        let col_name = match branch {
            OrBranch::Eq(name, _) | OrBranch::InList(name, _) => name,
        };
        let (_, _, phys, logical, type_length) = match target {
            Some(t) if t.0 == col_name => t,
            Some(_) => return false,
            None => {
                let Some((leaf_idx, phys, logical, type_length)) = leaf_resolver.resolve(col_name)
                else {
                    return false;
                };
                let resolved = (col_name, leaf_idx, phys, logical, type_length);
                target = Some(resolved);
                resolved
            }
        };

        match branch {
            OrBranch::Eq(_, lit) => {
                if !push_literal_filter_value(lit, phys, logical, type_length, &mut values) {
                    return false;
                }
            }
            OrBranch::InList(_, items) => {
                for item in items {
                    let Some(lit) = item.downcast_ref::<Literal>() else {
                        return false;
                    };
                    if !push_literal_filter_value(lit, phys, logical, type_length, &mut values) {
                        return false;
                    }
                }
            }
        }
    }

    let Some((_, leaf_idx, phys, logical, _)) = target else {
        return false;
    };
    if values.is_empty() {
        return false;
    }
    out.push(
        ColumnFilter::by_leaf(leaf_idx, FilterPredicate::In(values))
            .with_float_order(float_order_for_leaf(phys, logical)),
    );
    true
}

const MAX_NOT_IN_LIST_LEN: usize = 16;

fn translate_in_list(
    in_list: &InListExpr,
    leaf_resolver: &LeafResolver,
    out: &mut Vec<ColumnFilter>,
) -> bool {
    if in_list.list().is_empty() {
        return false;
    }
    if in_list.negated() && in_list.list().len() > MAX_NOT_IN_LIST_LEN {
        return false;
    }
    let Some(col) = unwrap_lossless_column(in_list.expr(), leaf_resolver) else {
        return false;
    };
    let Some((leaf_idx, phys, logical, type_length)) = leaf_resolver.resolve(col.name()) else {
        return false;
    };
    let mut values = Vec::with_capacity(in_list.list().len());
    for item in in_list.list() {
        let Some(lit) = item.downcast_ref::<Literal>() else {
            return false;
        };
        if !push_literal_filter_value(lit, phys, logical, type_length, &mut values) {
            return false;
        }
    }
    let float_order = float_order_for_leaf(phys, logical);
    if in_list.negated() {
        for val in values {
            out.push(
                ColumnFilter::by_leaf(leaf_idx, FilterPredicate::NotEq(val))
                    .with_float_order(float_order),
            );
        }
    } else {
        out.push(
            ColumnFilter::by_leaf(leaf_idx, FilterPredicate::In(values))
                .with_float_order(float_order),
        );
    }
    true
}

/// Lowers a case-sensitive SQL `LIKE` pattern into the most specific [`FilterPredicate`]:
///
/// - `%` / `%%` -> [`FilterPredicate::IsNotNull`]
/// - `exact` (no unescaped `%` or `_`) -> [`FilterPredicate::Eq`]
/// - `prefix%` -> [`FilterPredicate::StartsWith`] (enables RG/page-index pruning)
/// - `%suffix` -> [`FilterPredicate::EndsWith`]
/// - `%needle%` -> [`FilterPredicate::Contains`]
/// - Anything with `_` or multiple literal segments -> [`FilterPredicate::Like`]
fn simplify_like_pattern(pattern: Vec<u8>) -> FilterPredicate {
    let mut leading_pct = false;
    let mut trailing_pct = false;
    let mut segments: Vec<Vec<u8>> = Vec::new();
    let mut current: Vec<u8> = Vec::new();
    let mut saw_pct = false;

    let mut i = 0_usize;
    while i < pattern.len() {
        match pattern[i] {
            b'_' => {
                return FilterPredicate::Like {
                    pattern,
                    ignore_ascii_case: false,
                };
            }
            b'%' => {
                if !saw_pct && current.is_empty() && segments.is_empty() {
                    leading_pct = true;
                }
                if !current.is_empty() {
                    segments.push(std::mem::take(&mut current));
                }
                saw_pct = true;
                trailing_pct = true;
                i += 1;
            }
            b'\\' => {
                let lit = if i + 1 < pattern.len() {
                    i += 2;
                    pattern[i - 1]
                } else {
                    i += 1;
                    b'\\'
                };
                current.push(lit);
                trailing_pct = false;
            }
            lit => {
                current.push(lit);
                trailing_pct = false;
                i += 1;
            }
        }
    }
    if !current.is_empty() {
        segments.push(current);
    }

    if segments.is_empty() {
        return if saw_pct {
            FilterPredicate::IsNotNull
        } else {
            FilterPredicate::Eq(FilterValue::ByteArray(Vec::new()))
        };
    }

    if segments.len() == 1 {
        let seg = segments.into_iter().next().unwrap_or_default();
        return match (leading_pct, trailing_pct) {
            (false, false) => FilterPredicate::Eq(FilterValue::ByteArray(seg)),
            (false, true) => FilterPredicate::StartsWith {
                prefix: seg,
                ignore_ascii_case: false,
            },
            (true, false) => FilterPredicate::EndsWith {
                suffix: seg,
                ignore_ascii_case: false,
            },
            (true, true) => FilterPredicate::Contains {
                needle: seg,
                ignore_ascii_case: false,
            },
        };
    }

    FilterPredicate::Like {
        pattern,
        ignore_ascii_case: false,
    }
}

fn translate_like(
    like: &LikeExpr,
    leaf_resolver: &LeafResolver,
    out: &mut Vec<ColumnFilter>,
) -> bool {
    // Only translate non-negated, case-sensitive `LIKE`: DataFusion `ILIKE` uses Unicode
    // case folding whereas Parkay `Predicate::Like { ignore_ascii_case: true }` is ASCII-only.
    if like.negated() || like.case_insensitive() {
        return false;
    }
    let Some(col) = unwrap_lossless_column(like.expr(), leaf_resolver) else {
        return false;
    };
    let Some(lit) = like.pattern().downcast_ref::<Literal>() else {
        return false;
    };
    let Some((leaf_idx, phys, logical, type_length)) = leaf_resolver.resolve(col.name()) else {
        return false;
    };
    if phys != PhysicalType::ByteArray {
        return false;
    }
    let Some(FilterValue::ByteArray(pattern)) =
        scalar_to_filter_value(lit.value(), phys, logical, type_length)
    else {
        return false;
    };
    out.push(ColumnFilter::by_leaf(
        leaf_idx,
        simplify_like_pattern(pattern),
    ));
    true
}

fn translate_string_udf(
    func: &ScalarFunctionExpr,
    leaf_resolver: &LeafResolver,
    out: &mut Vec<ColumnFilter>,
) -> bool {
    let args = func.args();
    if args.len() != 2 {
        return false;
    }
    let Some(col) = unwrap_lossless_column(&args[0], leaf_resolver) else {
        return false;
    };
    let Some(lit) = args[1].downcast_ref::<Literal>() else {
        return false;
    };
    let Some((leaf_idx, phys, logical, type_length)) = leaf_resolver.resolve(col.name()) else {
        return false;
    };
    if phys != PhysicalType::ByteArray {
        return false;
    }
    let Some(FilterValue::ByteArray(needle)) =
        scalar_to_filter_value(lit.value(), phys, logical, type_length)
    else {
        return false;
    };
    let pred = match func.name() {
        "starts_with" => FilterPredicate::StartsWith {
            prefix: needle,
            ignore_ascii_case: false,
        },
        "ends_with" => FilterPredicate::EndsWith {
            suffix: needle,
            ignore_ascii_case: false,
        },
        "contains" => FilterPredicate::Contains {
            needle,
            ignore_ascii_case: false,
        },
        _ => return false,
    };
    out.push(ColumnFilter::by_leaf(leaf_idx, pred));
    true
}

fn encode_be_signed_i128(value: i128, len: usize) -> Option<Vec<u8>> {
    if len == 0 || len > 16 {
        return None;
    }
    let be = value.to_be_bytes();
    let start = 16 - len;
    let sign_byte = if value < 0 { 0xFF } else { 0x00 };
    if be[..start].iter().any(|&b| b != sign_byte) {
        return None;
    }
    // Check that the top bit of the truncated slice preserves the sign.
    let top_negative = (be[start] & 0x80) != 0;
    if top_negative != (value < 0) {
        return None;
    }
    Some(be[start..].to_vec())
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

/// Atomic generation tracker recording whether [`DataFusionDynamicRowFilter`] translated a
/// dynamic filter's current snapshot losslessly for the active row group.
#[derive(Debug)]
pub(crate) struct ExactGeneration(AtomicU64);

impl ExactGeneration {
    const NONE: u64 = u64::MAX;

    const fn new() -> Self {
        Self(AtomicU64::new(Self::NONE))
    }

    fn record_exact(&self, generation: u64) {
        let value = if generation == Self::NONE {
            Self::NONE
        } else {
            generation
        };
        self.0.store(value, AtomicOrdering::Release);
    }

    fn clear(&self) {
        self.0.store(Self::NONE, AtomicOrdering::Release);
    }

    fn matches(&self, generation: u64) -> bool {
        generation != Self::NONE && self.0.load(AtomicOrdering::Acquire) == generation
    }
}

/// Bridges one or more `DataFusion` [`DynamicFilterPhysicalExpr`]s to Parkay's per-row-group
/// [`DynamicRowFilter`] (Stages 1–4a: row-group statistics, Bloom filters, page index, and
/// row-level filtering).
///
/// Records each filter's generation in its paired [`ExactGeneration`] whenever its current
/// snapshot translates losslessly into [`ColumnFilter`]s so [`DynamicBatchPredicate`] can
/// report [`BatchPredicate::is_noop`] and skip redundant `DataFusion` expression evaluation.
#[derive(Debug)]
pub(crate) struct DataFusionDynamicRowFilter {
    filters: Vec<(Arc<DynamicFilterPhysicalExpr>, Arc<ExactGeneration>)>,
    leaf_resolver: LeafResolver,
}

impl DataFusionDynamicRowFilter {
    pub(crate) fn new(
        filters: Vec<Arc<DynamicFilterPhysicalExpr>>,
        leaf_resolver: LeafResolver,
    ) -> (
        Self,
        Vec<(Arc<DynamicFilterPhysicalExpr>, Arc<ExactGeneration>)>,
    ) {
        let paired: Vec<(Arc<DynamicFilterPhysicalExpr>, Arc<ExactGeneration>)> = filters
            .into_iter()
            .map(|filter| (filter, Arc::new(ExactGeneration::new())))
            .collect();
        let handles = paired.clone();
        (
            Self {
                filters: paired,
                leaf_resolver,
            },
            handles,
        )
    }
}

impl DynamicRowFilter for DataFusionDynamicRowFilter {
    fn generation(&self) -> u64 {
        self.filters.iter().fold(0_u64, |acc, (filter, _)| {
            acc.wrapping_add(filter.snapshot_generation())
        })
    }

    fn current_filter(&self) -> Result<Option<RowFilter>, ArrowError> {
        let mut cols = Vec::new();
        for (filter, exact_gen) in &self.filters {
            let gen_before = filter.snapshot_generation();
            let current = filter.current().map_err(|err| ArrowError::InvalidFilter {
                reason: format!("dynamic filter current() error: {err}"),
            })?;
            let is_exact = match current.downcast_ref::<Literal>().map(Literal::value) {
                Some(ScalarValue::Boolean(Some(true))) => true,
                Some(ScalarValue::Boolean(Some(false))) => {
                    // Empty hash-join build side: emit an empty `In([])` filter on a
                    // referenced leaf so Stage 1 skips every row group with zero I/O.
                    let cloned = Arc::clone(filter);
                    let dyn_as_phys: Arc<dyn PhysicalExpr> = cloned;
                    if let Some((leaf_idx, _, _, _)) = collect_columns(&dyn_as_phys)
                        .into_iter()
                        .find_map(|c| self.leaf_resolver.resolve(c.name()))
                    {
                        cols.push(ColumnFilter::by_leaf(
                            leaf_idx,
                            FilterPredicate::In(Vec::new()),
                        ));
                        true
                    } else {
                        false
                    }
                }
                _ => {
                    translate_phys_expr_to_column_filters(&current, &self.leaf_resolver, &mut cols)
                }
            };
            let gen_after = filter.snapshot_generation();
            if is_exact && gen_before == gen_after {
                exact_gen.record_exact(gen_before);
            } else {
                exact_gen.clear();
            }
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

/// Resolves and caches the current remapped expression of `dyn_expr` keyed by
/// `snapshot_generation()`, returning `Ok(None)` when the snapshot is `lit(true)`.
fn resolve_dynamic_expr(
    dyn_expr: &Arc<DynamicFilterPhysicalExpr>,
    file_to_local: &HashMap<usize, usize>,
    cached: &Mutex<DynamicExprCache>,
) -> Result<Option<Arc<dyn PhysicalExpr>>, ArrowError> {
    let generation = dyn_expr.snapshot_generation();
    let mut guard = cached.lock().map_err(|err| ArrowError::InvalidFilter {
        reason: format!("dynamic batch predicate cache lock poisoned: {err}"),
    })?;
    match &*guard {
        DynamicExprCache::AlwaysTrue {
            generation: cached_gen,
        } if *cached_gen == generation => Ok(None),
        DynamicExprCache::Expr {
            generation: cached_gen,
            expr,
        } if *cached_gen == generation => Ok(Some(Arc::clone(expr))),
        _ => {
            let current = dyn_expr
                .current()
                .map_err(|err| ArrowError::InvalidFilter {
                    reason: format!("dynamic batch predicate current() error: {err}"),
                })?;
            let remapped = if let Some(lit) = current.downcast_ref::<Literal>()
                && matches!(lit.value(), ScalarValue::Boolean(Some(true)))
            {
                None
            } else {
                Some(remap_expr_columns(current, file_to_local)?)
            };
            *guard = match &remapped {
                Some(expr) => DynamicExprCache::Expr {
                    generation,
                    expr: Arc::clone(expr),
                },
                None => DynamicExprCache::AlwaysTrue { generation },
            };
            Ok(remapped)
        }
    }
}

/// Bridges a `DataFusion` [`DynamicFilterPhysicalExpr`] to Parkay's [`BatchPredicate`]
/// (Stage 4b), caching remapped expressions by `snapshot_generation()` and short-circuiting
/// `lit(true)`.
#[derive(Debug)]
pub(crate) struct DynamicBatchPredicate {
    field_indices: Vec<usize>,
    file_to_local: HashMap<usize, usize>,
    dyn_expr: Arc<DynamicFilterPhysicalExpr>,
    exact_rg_generation: Arc<ExactGeneration>,
    cached: Mutex<DynamicExprCache>,
}

impl DynamicBatchPredicate {
    pub(crate) fn try_new(
        dyn_expr: Arc<DynamicFilterPhysicalExpr>,
        exact_rg_generation: Arc<ExactGeneration>,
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
            exact_rg_generation,
            cached: Mutex::new(DynamicExprCache::Uninitialized),
        }))
    }
}

impl BatchPredicate for DynamicBatchPredicate {
    fn projected_field_indices(&self) -> &[usize] {
        &self.field_indices
    }

    fn is_noop(&self) -> bool {
        let current_gen = self.dyn_expr.snapshot_generation();
        if self.exact_rg_generation.matches(current_gen) {
            return true;
        }
        matches!(
            resolve_dynamic_expr(&self.dyn_expr, &self.file_to_local, &self.cached),
            Ok(None)
        )
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<BooleanArray, ArrowError> {
        let current_gen = self.dyn_expr.snapshot_generation();
        if self.exact_rg_generation.matches(current_gen) {
            return Ok(BooleanArray::new(
                datafusion_common::arrow::buffer::BooleanBuffer::new_set(batch.num_rows()),
                None,
            ));
        }
        match resolve_dynamic_expr(&self.dyn_expr, &self.file_to_local, &self.cached)? {
            Some(expr) => evaluate_boolean_expr(&expr, batch),
            None => Ok(BooleanArray::new(
                datafusion_common::arrow::buffer::BooleanBuffer::new_set(batch.num_rows()),
                None,
            )),
        }
    }
}

#[derive(Debug)]
enum PostFilterKind {
    Static(Arc<dyn PhysicalExpr>),
    Dynamic {
        dyn_expr: Arc<DynamicFilterPhysicalExpr>,
        table_to_eval: HashMap<usize, usize>,
        cached: Mutex<DynamicExprCache>,
    },
}

/// Post-decode filter evaluated on schema-adapted `RecordBatch`es for predicates that
/// cannot run inside Parkay's native filter pipeline (0-column conjuncts, `DataType::Null`
/// or nested predicates passed via `with_predicate`, or predicates touching evolved columns
/// missing from or differently typed in a particular file).
#[derive(Debug)]
pub(crate) struct PostFilter(PostFilterKind);

impl PostFilter {
    pub(crate) fn try_new_static(
        expr: Arc<dyn PhysicalExpr>,
        table_to_eval: &HashMap<usize, usize>,
    ) -> DFResult<Self> {
        let remapped = remap_expr_columns(expr, table_to_eval)
            .map_err(|err| DataFusionError::External(Box::new(err)))?;
        Ok(Self(PostFilterKind::Static(remapped)))
    }

    pub(crate) fn new_dynamic(
        dyn_expr: Arc<DynamicFilterPhysicalExpr>,
        table_to_eval: HashMap<usize, usize>,
    ) -> Self {
        Self(PostFilterKind::Dynamic {
            dyn_expr,
            table_to_eval,
            cached: Mutex::new(DynamicExprCache::Uninitialized),
        })
    }

    /// Evaluates this filter against `batch`, returning `Ok(None)` when a dynamic filter is
    /// currently `lit(true)` (no rows need to be filtered).
    pub(crate) fn evaluate(&self, batch: &RecordBatch) -> DFResult<Option<BooleanArray>> {
        match &self.0 {
            PostFilterKind::Static(expr) => evaluate_boolean_expr(expr, batch)
                .map(Some)
                .map_err(|err| DataFusionError::External(Box::new(err))),
            PostFilterKind::Dynamic {
                dyn_expr,
                table_to_eval,
                cached,
            } => {
                let active = resolve_dynamic_expr(dyn_expr, table_to_eval, cached)
                    .map_err(|err| DataFusionError::External(Box::new(err)))?;
                match active {
                    Some(expr) => evaluate_boolean_expr(&expr, batch)
                        .map(Some)
                        .map_err(|err| DataFusionError::External(Box::new(err))),
                    None => Ok(None),
                }
            }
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
        if !is_pushdown_column_type(field.data_type()) {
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
            if let Some(col) = node.downcast_ref::<Column>() {
                let Some(&local_idx) = file_to_local.get(&col.index()) else {
                    return Err(DataFusionError::Plan(format!(
                        "column `{}` (index {}) missing from remapped batch schema",
                        col.name(),
                        col.index()
                    )));
                };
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

#[cfg(test)]
mod tests {
    use arrow_array::types::{ArrowPrimitiveType, Float16Type};
    use arrow_array::{Float16Array, Float32Array, Float64Array, Int64Array};
    use arrow_schema::Field;
    use bytes::Bytes;
    use datafusion_physical_expr::expressions::in_list;
    use parkay_arrow::{ArrowReaderOptions, ParquetFile};
    use parquet::arrow::ArrowWriter;

    use super::*;

    type F16 = <Float16Type as ArrowPrimitiveType>::Native;

    fn make_test_leaf_resolver() -> (Arc<Schema>, LeafResolver) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("f32", DataType::Float32, true),
            Field::new("f64", DataType::Float64, true),
            Field::new("f16", DataType::Float16, true),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![1])),
                Arc::new(Float32Array::from(vec![Some(1.0_f32)])),
                Arc::new(Float64Array::from(vec![Some(1.0_f64)])),
                Arc::new(Float16Array::from(vec![Some(F16::from_f32(1.0))])),
            ],
        )
        .unwrap();
        let mut buf = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut buf, Arc::clone(&schema), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();

        let bytes = Bytes::from(buf);
        let file = ParquetFile::open(&bytes, &ArrowReaderOptions::new()).unwrap();
        let plan = file.plan().clone();
        let resolver = LeafResolver::from_plan(Arc::clone(file.parquet_schema_arc()), &plan);
        (schema, resolver)
    }

    #[test]
    fn float_binary_and_in_list_translate_exact_with_total_order() {
        let (schema, resolver) = make_test_leaf_resolver();
        let ops = [
            Operator::Eq,
            Operator::NotEq,
            Operator::Lt,
            Operator::LtEq,
            Operator::Gt,
            Operator::GtEq,
        ];
        let float_cols = [
            ("f32", 1, ScalarValue::Float32(Some(1.5))),
            ("f64", 2, ScalarValue::Float64(Some(2.5))),
            ("f16", 3, ScalarValue::Float16(Some(F16::from_f32(3.5)))),
        ];

        for (name, idx, lit) in &float_cols {
            for op in ops {
                let expr: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
                    Arc::new(Column::new(name, *idx)),
                    op,
                    Arc::new(Literal::new(lit.clone())),
                ));
                let mut out = Vec::new();
                assert!(
                    translate_phys_expr_to_column_filters(&expr, &resolver, &mut out),
                    "expected exact pushdown for {name} {op:?}"
                );
                assert_eq!(out.len(), 1);
                assert_eq!(out[0].float_order(), FloatOrder::Total);
            }

            let in_expr = in_list(
                Arc::new(Column::new(name, *idx)),
                vec![Arc::new(Literal::new(lit.clone()))],
                &false,
                &schema,
            )
            .unwrap();
            let mut out = Vec::new();
            assert!(translate_phys_expr_to_column_filters(
                &in_expr, &resolver, &mut out
            ));
            assert_eq!(out.len(), 1);
            assert_eq!(out[0].float_order(), FloatOrder::Total);
        }

        // Dictionary-wrapped float scalar unwraps cleanly.
        let dict_lit = ScalarValue::Dictionary(
            Box::new(DataType::Int32),
            Box::new(ScalarValue::Float64(Some(f64::NAN))),
        );
        let dict_expr: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("f64", 2)),
            Operator::Eq,
            Arc::new(Literal::new(dict_lit)),
        ));
        let mut out = Vec::new();
        assert!(translate_phys_expr_to_column_filters(
            &dict_expr, &resolver, &mut out
        ));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].float_order(), FloatOrder::Total);

        // Non-float column retains default `FloatOrder::Sql`.
        let int_expr: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("id", 0)),
            Operator::Gt,
            Arc::new(Literal::new(ScalarValue::Int64(Some(5)))),
        ));
        let mut int_out = Vec::new();
        assert!(translate_phys_expr_to_column_filters(
            &int_expr,
            &resolver,
            &mut int_out
        ));
        assert_eq!(int_out.len(), 1);
        assert_eq!(int_out[0].float_order(), FloatOrder::Sql);
    }

    #[test]
    fn float_zero_and_dynamic_filter_translation() {
        let (schema, resolver) = make_test_leaf_resolver();

        // `f64 = 0.0` lowers to `In([-0.0, +0.0])` with `FloatOrder::Total`.
        let eq_zero: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("f64", 2)),
            Operator::Eq,
            Arc::new(Literal::new(ScalarValue::Float64(Some(0.0)))),
        ));
        let mut out = Vec::new();
        assert!(translate_phys_expr_to_column_filters(
            &eq_zero, &resolver, &mut out
        ));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].float_order(), FloatOrder::Total);
        assert_eq!(
            out[0].predicate(),
            &FilterPredicate::In(vec![FilterValue::Double(-0.0), FilterValue::Double(0.0)])
        );

        // `f32 != -0.0` lowers to `NotEq(-0.0) AND NotEq(+0.0)`.
        let neq_zero: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("f32", 1)),
            Operator::NotEq,
            Arc::new(Literal::new(ScalarValue::Float32(Some(-0.0)))),
        ));
        out.clear();
        assert!(translate_phys_expr_to_column_filters(
            &neq_zero, &resolver, &mut out
        ));
        assert_eq!(out.len(), 2);
        assert!(out.iter().all(|f| f.float_order() == FloatOrder::Total));

        // `f16 <= -0.0` lowers to `LtEq(+0.0_f16)`.
        let le_zero_f16: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("f16", 3)),
            Operator::LtEq,
            Arc::new(Literal::new(ScalarValue::Float16(Some(F16::from_bits(
                0x8000,
            ))))),
        ));
        out.clear();
        assert!(translate_phys_expr_to_column_filters(
            &le_zero_f16,
            &resolver,
            &mut out
        ));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].float_order(), FloatOrder::Total);
        assert_eq!(
            out[0].predicate(),
            &FilterPredicate::LtEq(FilterValue::FixedLenByteArray(vec![0x00, 0x00]))
        );

        // `f64 IN (0.0, 1.0)` expands zero into both signs.
        let in_zero = in_list(
            Arc::new(Column::new("f64", 2)),
            vec![
                Arc::new(Literal::new(ScalarValue::Float64(Some(0.0)))),
                Arc::new(Literal::new(ScalarValue::Float64(Some(1.0)))),
            ],
            &false,
            &schema,
        )
        .unwrap();
        out.clear();
        assert!(translate_phys_expr_to_column_filters(
            &in_zero, &resolver, &mut out
        ));
        assert_eq!(out.len(), 1);
        assert_eq!(
            out[0].predicate(),
            &FilterPredicate::In(vec![
                FilterValue::Double(-0.0),
                FilterValue::Double(0.0),
                FilterValue::Double(1.0),
            ])
        );

        // Dynamic filter (TopK-style) on a float column translates cleanly with `FloatOrder::Total`.
        let col_expr: Arc<dyn PhysicalExpr> = Arc::new(Column::new("f64", 2));
        let dyn_filter = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::clone(&col_expr)],
            Arc::new(Literal::new(ScalarValue::Boolean(Some(true)))),
        ));
        let tightened: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            col_expr,
            Operator::Lt,
            Arc::new(Literal::new(ScalarValue::Float64(Some(4.25)))),
        ));
        dyn_filter.update(tightened).unwrap();
        let dyn_as_phys: Arc<dyn PhysicalExpr> = dyn_filter;
        out.clear();
        assert!(translate_phys_expr_to_column_filters(
            &dyn_as_phys,
            &resolver,
            &mut out
        ));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].float_order(), FloatOrder::Total);
        assert_eq!(
            out[0].predicate(),
            &FilterPredicate::Lt(FilterValue::Double(4.25))
        );
    }

    #[test]
    fn simplify_like_pattern_lowers_common_wildcards() {
        assert_eq!(
            simplify_like_pattern(b"%google%".to_vec()),
            FilterPredicate::Contains {
                needle: b"google".to_vec(),
                ignore_ascii_case: false,
            }
        );
        assert_eq!(
            simplify_like_pattern(b"https://%".to_vec()),
            FilterPredicate::StartsWith {
                prefix: b"https://".to_vec(),
                ignore_ascii_case: false,
            }
        );
        assert_eq!(
            simplify_like_pattern(b"%.parquet".to_vec()),
            FilterPredicate::EndsWith {
                suffix: b".parquet".to_vec(),
                ignore_ascii_case: false,
            }
        );
        assert_eq!(
            simplify_like_pattern(b"exact".to_vec()),
            FilterPredicate::Eq(FilterValue::ByteArray(b"exact".to_vec()))
        );
        assert_eq!(
            simplify_like_pattern(b"".to_vec()),
            FilterPredicate::Eq(FilterValue::ByteArray(Vec::new()))
        );
        assert_eq!(
            simplify_like_pattern(b"%".to_vec()),
            FilterPredicate::IsNotNull
        );
        assert_eq!(
            simplify_like_pattern(b"%%".to_vec()),
            FilterPredicate::IsNotNull
        );
        assert_eq!(
            simplify_like_pattern(br"a\_b\%c%".to_vec()),
            FilterPredicate::StartsWith {
                prefix: b"a_b%c".to_vec(),
                ignore_ascii_case: false,
            }
        );
        assert_eq!(
            simplify_like_pattern(b"%a%b%".to_vec()),
            FilterPredicate::Like {
                pattern: b"%a%b%".to_vec(),
                ignore_ascii_case: false,
            }
        );
        assert_eq!(
            simplify_like_pattern(b"a_b".to_vec()),
            FilterPredicate::Like {
                pattern: b"a_b".to_vec(),
                ignore_ascii_case: false,
            }
        );
    }

    fn make_extended_test_leaf_resolver() -> (Arc<Schema>, LeafResolver) {
        use arrow_array::{
            BinaryArray, DictionaryArray, DurationMillisecondArray, StringArray, Time32SecondArray,
            TimestampSecondArray, types::Int32Type,
        };
        use arrow_schema::TimeUnit as ArrowTimeUnit;

        let dict_array: DictionaryArray<Int32Type> = vec!["foo"].into_iter().collect();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("f64", DataType::Float64, true),
            Field::new("name", DataType::Utf8, true),
            Field::new("bin", DataType::Binary, true),
            Field::new(
                "dict_str",
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                true,
            ),
            Field::new("t32s", DataType::Time32(ArrowTimeUnit::Second), true),
            Field::new(
                "tss",
                DataType::Timestamp(ArrowTimeUnit::Second, None),
                true,
            ),
            Field::new(
                "dur_ms",
                DataType::Duration(ArrowTimeUnit::Millisecond),
                true,
            ),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![Some(1)])),
                Arc::new(Float64Array::from(vec![Some(1.0)])),
                Arc::new(StringArray::from(vec![Some("alice")])),
                Arc::new(BinaryArray::from(vec![Some(b"\x01\x02".as_slice())])),
                Arc::new(dict_array),
                Arc::new(Time32SecondArray::from(vec![Some(3600)])),
                Arc::new(TimestampSecondArray::from(vec![Some(1_700_000_000)])),
                Arc::new(DurationMillisecondArray::from(vec![Some(500)])),
            ],
        )
        .unwrap();
        let mut buf = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut buf, Arc::clone(&schema), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();

        let bytes = Bytes::from(buf);
        let file = ParquetFile::open(&bytes, &ArrowReaderOptions::new()).unwrap();
        let plan = file.plan().clone();
        let resolver = LeafResolver::from_plan(Arc::clone(file.parquet_schema_arc()), &plan);
        (schema, resolver)
    }

    #[test]
    fn or_of_same_column_eq_and_in_translates_to_in() {
        let (schema, resolver) = make_extended_test_leaf_resolver();

        // Nested `(id = 1 OR 2 = id) OR id IN (3, 4)` -> `In([1, 2, 3, 4])`.
        let eq1: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("id", 0)),
            Operator::Eq,
            Arc::new(Literal::new(ScalarValue::Int64(Some(1)))),
        ));
        let eq2: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Literal::new(ScalarValue::Int64(Some(2)))),
            Operator::Eq,
            Arc::new(Column::new("id", 0)),
        ));
        let in34 = in_list(
            Arc::new(Column::new("id", 0)),
            vec![
                Arc::new(Literal::new(ScalarValue::Int64(Some(3)))),
                Arc::new(Literal::new(ScalarValue::Int64(Some(4)))),
            ],
            &false,
            &schema,
        )
        .unwrap();
        let or_left: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(eq1, Operator::Or, eq2));
        let or_all: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(or_left, Operator::Or, in34));

        let mut out = Vec::new();
        assert!(translate_phys_expr_to_column_filters(
            &or_all, &resolver, &mut out
        ));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].float_order(), FloatOrder::Sql);
        assert_eq!(
            out[0].predicate(),
            &FilterPredicate::In(vec![
                FilterValue::Int64(1),
                FilterValue::Int64(2),
                FilterValue::Int64(3),
                FilterValue::Int64(4),
            ])
        );

        // Float zero expansion in `OR`: `f64 = 0.0 OR f64 = 1.5` -> `In([-0.0, 0.0, 1.5])`.
        let f_or: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(BinaryExpr::new(
                Arc::new(Column::new("f64", 1)),
                Operator::Eq,
                Arc::new(Literal::new(ScalarValue::Float64(Some(0.0)))),
            )),
            Operator::Or,
            Arc::new(BinaryExpr::new(
                Arc::new(Column::new("f64", 1)),
                Operator::Eq,
                Arc::new(Literal::new(ScalarValue::Float64(Some(1.5)))),
            )),
        ));
        out.clear();
        assert!(translate_phys_expr_to_column_filters(
            &f_or, &resolver, &mut out
        ));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].float_order(), FloatOrder::Total);
        assert_eq!(
            out[0].predicate(),
            &FilterPredicate::In(vec![
                FilterValue::Double(-0.0),
                FilterValue::Double(0.0),
                FilterValue::Double(1.5),
            ])
        );

        // Mixed columns stay `false`.
        let mixed_or: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(BinaryExpr::new(
                Arc::new(Column::new("id", 0)),
                Operator::Eq,
                Arc::new(Literal::new(ScalarValue::Int64(Some(1)))),
            )),
            Operator::Or,
            Arc::new(BinaryExpr::new(
                Arc::new(Column::new("f64", 1)),
                Operator::Eq,
                Arc::new(Literal::new(ScalarValue::Float64(Some(2.0)))),
            )),
        ));
        out.clear();
        assert!(!translate_phys_expr_to_column_filters(
            &mixed_or, &resolver, &mut out
        ));
        assert_eq!(out.len(), 0);

        // `OR` with a NULL literal or range comparison stays `false`.
        let null_or: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(BinaryExpr::new(
                Arc::new(Column::new("id", 0)),
                Operator::Eq,
                Arc::new(Literal::new(ScalarValue::Int64(Some(1)))),
            )),
            Operator::Or,
            Arc::new(BinaryExpr::new(
                Arc::new(Column::new("id", 0)),
                Operator::Eq,
                Arc::new(Literal::new(ScalarValue::Int64(None))),
            )),
        ));
        assert!(!translate_phys_expr_to_column_filters(
            &null_or, &resolver, &mut out
        ));
        assert_eq!(out.len(), 0);
    }

    #[test]
    fn small_null_free_not_in_translates_to_not_eq_conjunction() {
        let (schema, resolver) = make_extended_test_leaf_resolver();

        // `id NOT IN (1, 2, 3)` -> 3 `NotEq` filters.
        let not_in = in_list(
            Arc::new(Column::new("id", 0)),
            vec![
                Arc::new(Literal::new(ScalarValue::Int64(Some(1)))),
                Arc::new(Literal::new(ScalarValue::Int64(Some(2)))),
                Arc::new(Literal::new(ScalarValue::Int64(Some(3)))),
            ],
            &true,
            &schema,
        )
        .unwrap();
        let mut out = Vec::new();
        assert!(translate_phys_expr_to_column_filters(
            &not_in, &resolver, &mut out
        ));
        assert_eq!(out.len(), 3);
        assert_eq!(
            out[0].predicate(),
            &FilterPredicate::NotEq(FilterValue::Int64(1))
        );
        assert_eq!(
            out[2].predicate(),
            &FilterPredicate::NotEq(FilterValue::Int64(3))
        );

        // `f64 NOT IN (0.0, 2.5)` expands zero into both `-0.0` and `+0.0`.
        let float_not_in = in_list(
            Arc::new(Column::new("f64", 1)),
            vec![
                Arc::new(Literal::new(ScalarValue::Float64(Some(0.0)))),
                Arc::new(Literal::new(ScalarValue::Float64(Some(2.5)))),
            ],
            &true,
            &schema,
        )
        .unwrap();
        out.clear();
        assert!(translate_phys_expr_to_column_filters(
            &float_not_in,
            &resolver,
            &mut out
        ));
        assert_eq!(out.len(), 3);
        assert!(out.iter().all(|f| f.float_order() == FloatOrder::Total));
        assert_eq!(
            out[0].predicate(),
            &FilterPredicate::NotEq(FilterValue::Double(-0.0))
        );
        assert_eq!(
            out[1].predicate(),
            &FilterPredicate::NotEq(FilterValue::Double(0.0))
        );
        assert_eq!(
            out[2].predicate(),
            &FilterPredicate::NotEq(FilterValue::Double(2.5))
        );

        // `NOT IN` containing NULL MUST stay `false` and emit nothing.
        let not_in_with_null = in_list(
            Arc::new(Column::new("id", 0)),
            vec![
                Arc::new(Literal::new(ScalarValue::Int64(Some(1)))),
                Arc::new(Literal::new(ScalarValue::Int64(None))),
            ],
            &true,
            &schema,
        )
        .unwrap();
        out.clear();
        assert!(!translate_phys_expr_to_column_filters(
            &not_in_with_null,
            &resolver,
            &mut out
        ));
        assert_eq!(out.len(), 0);

        // `NOT IN` exceeding 16 items stays `false`.
        let large_list: Vec<Arc<dyn PhysicalExpr>> = (0..17_i64)
            .map(|v| -> Arc<dyn PhysicalExpr> {
                Arc::new(Literal::new(ScalarValue::Int64(Some(v))))
            })
            .collect();
        let large_not_in =
            in_list(Arc::new(Column::new("id", 0)), large_list, &true, &schema).unwrap();
        out.clear();
        assert!(!translate_phys_expr_to_column_filters(
            &large_not_in,
            &resolver,
            &mut out
        ));
        assert_eq!(out.len(), 0);
    }

    #[test]
    fn is_distinct_from_and_is_not_distinct_from_translation() {
        let (_, resolver) = make_extended_test_leaf_resolver();

        // `id IS NOT DISTINCT FROM NULL` and `NULL IS NOT DISTINCT FROM id` -> `IsNull`.
        let is_null_cases: [Arc<dyn PhysicalExpr>; 2] = [
            Arc::new(BinaryExpr::new(
                Arc::new(Column::new("id", 0)),
                Operator::IsNotDistinctFrom,
                Arc::new(Literal::new(ScalarValue::Int64(None))),
            )),
            Arc::new(BinaryExpr::new(
                Arc::new(Literal::new(ScalarValue::Null)),
                Operator::IsNotDistinctFrom,
                Arc::new(Column::new("id", 0)),
            )),
        ];
        for expr in is_null_cases {
            let mut out = Vec::new();
            assert!(translate_phys_expr_to_column_filters(
                &expr, &resolver, &mut out
            ));
            assert_eq!(out.len(), 1);
            assert_eq!(out[0].predicate(), &FilterPredicate::IsNull);
        }

        // `id IS DISTINCT FROM NULL` and `NULL IS DISTINCT FROM id` -> `IsNotNull`.
        let is_not_null_cases: [Arc<dyn PhysicalExpr>; 2] = [
            Arc::new(BinaryExpr::new(
                Arc::new(Column::new("id", 0)),
                Operator::IsDistinctFrom,
                Arc::new(Literal::new(ScalarValue::Int64(None))),
            )),
            Arc::new(BinaryExpr::new(
                Arc::new(Literal::new(ScalarValue::Null)),
                Operator::IsDistinctFrom,
                Arc::new(Column::new("id", 0)),
            )),
        ];
        for expr in is_not_null_cases {
            let mut out = Vec::new();
            assert!(translate_phys_expr_to_column_filters(
                &expr, &resolver, &mut out
            ));
            assert_eq!(out.len(), 1);
            assert_eq!(out[0].predicate(), &FilterPredicate::IsNotNull);
        }

        // `id IS NOT DISTINCT FROM 42` (and reversed) -> `Eq(42)`.
        let expr: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Literal::new(ScalarValue::Int64(Some(42)))),
            Operator::IsNotDistinctFrom,
            Arc::new(Column::new("id", 0)),
        ));
        let mut out = Vec::new();
        assert!(translate_phys_expr_to_column_filters(
            &expr, &resolver, &mut out
        ));
        assert_eq!(out.len(), 1);
        assert_eq!(
            out[0].predicate(),
            &FilterPredicate::Eq(FilterValue::Int64(42))
        );

        // `id IS DISTINCT FROM 42` MUST stay `false` (matches NULLs, unlike `NotEq`).
        let distinct_non_null: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("id", 0)),
            Operator::IsDistinctFrom,
            Arc::new(Literal::new(ScalarValue::Int64(Some(42)))),
        ));
        out.clear();
        assert!(!translate_phys_expr_to_column_filters(
            &distinct_non_null,
            &resolver,
            &mut out
        ));
        assert_eq!(out.len(), 0);
    }

    #[test]
    fn lossless_cast_expr_unwrapping() {
        let (_, resolver) = make_extended_test_leaf_resolver();
        let cast_utf8_view: Arc<dyn PhysicalExpr> = Arc::new(CastExpr::new(
            Arc::new(Column::new("name", 2)),
            DataType::Utf8View,
            None,
        ));
        let mut out = Vec::new();

        // `CAST(name AS Utf8View) IS NULL` and `IS NOT NULL`.
        let is_null_cast: Arc<dyn PhysicalExpr> =
            Arc::new(IsNullExpr::new(Arc::clone(&cast_utf8_view)));
        out.clear();
        assert!(translate_phys_expr_to_column_filters(
            &is_null_cast,
            &resolver,
            &mut out
        ));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].predicate(), &FilterPredicate::IsNull);

        let is_not_null_cast: Arc<dyn PhysicalExpr> =
            Arc::new(IsNotNullExpr::new(Arc::clone(&cast_utf8_view)));
        out.clear();
        assert!(translate_phys_expr_to_column_filters(
            &is_not_null_cast,
            &resolver,
            &mut out
        ));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].predicate(), &FilterPredicate::IsNotNull);

        // `CAST(name AS LargeUtf8) LIKE 'ali%'` -> `StartsWith("ali")`.
        let like_cast: Arc<dyn PhysicalExpr> = Arc::new(LikeExpr::new(
            false,
            false,
            Arc::new(CastExpr::new(
                Arc::new(Column::new("name", 2)),
                DataType::LargeUtf8,
                None,
            )),
            Arc::new(Literal::new(ScalarValue::LargeUtf8(Some(
                "ali%".to_string(),
            )))),
        ));
        out.clear();
        assert!(translate_phys_expr_to_column_filters(
            &like_cast, &resolver, &mut out
        ));
        assert_eq!(out.len(), 1);
        assert_eq!(
            out[0].predicate(),
            &FilterPredicate::StartsWith {
                prefix: b"ali".to_vec(),
                ignore_ascii_case: false,
            }
        );

        // `CAST(name AS Utf8View) = 'alice'`, `CAST(dict_str AS Utf8View) = 'foo'`,
        // `CAST(bin AS BinaryView) = X'0102'`.
        for (col_name, idx, target, lit, expected) in [
            (
                "name",
                2,
                DataType::Utf8View,
                ScalarValue::Utf8View(Some("alice".to_string())),
                FilterValue::from("alice"),
            ),
            (
                "dict_str",
                4,
                DataType::Utf8View,
                ScalarValue::Utf8View(Some("foo".to_string())),
                FilterValue::from("foo"),
            ),
            (
                "bin",
                3,
                DataType::BinaryView,
                ScalarValue::BinaryView(Some(vec![1, 2])),
                FilterValue::from(&[1_u8, 2_u8][..]),
            ),
        ] {
            let expr: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
                Arc::new(CastExpr::new(
                    Arc::new(Column::new(col_name, idx)),
                    target,
                    None,
                )),
                Operator::Eq,
                Arc::new(Literal::new(lit)),
            ));
            out.clear();
            assert!(translate_phys_expr_to_column_filters(
                &expr, &resolver, &mut out
            ));
            assert_eq!(out.len(), 1);
            assert_eq!(out[0].predicate(), &FilterPredicate::Eq(expected));
        }
    }

    #[test]
    fn lossy_cast_expr_not_unwrapped() {
        let (_, resolver) = make_extended_test_leaf_resolver();

        // Cross-domain / lossy casts MUST NOT unwrap.
        let bad_casts: [Arc<dyn PhysicalExpr>; 2] = [
            Arc::new(BinaryExpr::new(
                Arc::new(CastExpr::new(
                    Arc::new(Column::new("id", 0)),
                    DataType::Utf8,
                    None,
                )),
                Operator::Eq,
                Arc::new(Literal::new(ScalarValue::Utf8(Some("1".to_string())))),
            )),
            Arc::new(BinaryExpr::new(
                Arc::new(CastExpr::new(
                    Arc::new(Column::new("bin", 3)),
                    DataType::Utf8,
                    None,
                )),
                Operator::Eq,
                Arc::new(Literal::new(ScalarValue::Utf8(Some("a".to_string())))),
            )),
        ];
        let mut out = Vec::new();
        for bad in &bad_casts {
            out.clear();
            assert!(!translate_phys_expr_to_column_filters(
                bad, &resolver, &mut out
            ));
            assert_eq!(out.len(), 0);
        }
    }

    #[test]
    fn additional_temporal_and_duration_scalars_translate() {
        let (_, resolver) = make_extended_test_leaf_resolver();

        // Direct unit checks on `scalar_to_int32` / `scalar_to_int64`.
        assert_eq!(
            scalar_to_int32(&ScalarValue::Time32Second(Some(3600)), None),
            Some(FilterValue::Int32(3600))
        );
        assert_eq!(
            scalar_to_int32(
                &ScalarValue::Time32Second(Some(3600)),
                Some(LogicalType::Time {
                    adjusted_to_utc: false,
                    unit: TimeUnit::Milliseconds,
                })
            ),
            None
        );
        assert_eq!(
            scalar_to_int64(
                &ScalarValue::TimestampSecond(Some(1_700_000_000), None),
                None
            ),
            Some(FilterValue::Int64(1_700_000_000))
        );
        assert_eq!(
            scalar_to_int64(
                &ScalarValue::TimestampSecond(Some(1_700_000_000), None),
                Some(LogicalType::Timestamp {
                    adjusted_to_utc: false,
                    unit: TimeUnit::Milliseconds,
                })
            ),
            None
        );
        for (scalar, expected) in [
            (ScalarValue::DurationSecond(Some(10)), 10_i64),
            (ScalarValue::DurationMillisecond(Some(20)), 20_i64),
            (ScalarValue::DurationMicrosecond(Some(30)), 30_i64),
            (ScalarValue::DurationNanosecond(Some(40)), 40_i64),
        ] {
            assert_eq!(
                scalar_to_int64(&scalar, None),
                Some(FilterValue::Int64(expected))
            );
            assert_eq!(
                scalar_to_int64(
                    &scalar,
                    Some(LogicalType::Integer {
                        bit_width: 64,
                        signed: true,
                    })
                ),
                None
            );
        }

        // End-to-end expression translation against Arrow-written Parquet columns.
        for (col_name, idx, lit, expected) in [
            (
                "t32s",
                5,
                ScalarValue::Time32Second(Some(3600)),
                FilterValue::Int32(3600),
            ),
            (
                "tss",
                6,
                ScalarValue::TimestampSecond(Some(1_700_000_000), None),
                FilterValue::Int64(1_700_000_000),
            ),
            (
                "dur_ms",
                7,
                ScalarValue::DurationMillisecond(Some(500)),
                FilterValue::Int64(500),
            ),
        ] {
            let expr: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
                Arc::new(Column::new(col_name, idx)),
                Operator::Eq,
                Arc::new(Literal::new(lit)),
            ));
            let mut out = Vec::new();
            assert!(
                translate_phys_expr_to_column_filters(&expr, &resolver, &mut out),
                "expected pushdown for {col_name}"
            );
            assert_eq!(out.len(), 1);
            assert_eq!(out[0].predicate(), &FilterPredicate::Eq(expected));
        }
    }
}
