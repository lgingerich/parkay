//! Leaf-level Parquet projection planning (including nested struct subfield pruning) and
//! per-batch [`Projector`] wrapping for `parkay-datafusion`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use arrow_array::{RecordBatch, RecordBatchOptions};
use arrow_schema::{DataType, Schema, SchemaRef};
use datafusion_common::nested_struct::requires_nested_struct_cast;
use datafusion_common::tree_node::{TreeNode, TreeNodeRecursion, TreeNodeVisitor};
use datafusion_common::{Result as DFResult, ScalarValue};
use datafusion_physical_expr::expressions::{CastExpr, Column, Literal};
use datafusion_physical_expr::projection::{ProjectionExprs, Projector};
use datafusion_physical_expr::utils::reassign_expr_columns;
use datafusion_physical_expr::{PhysicalExpr, ScalarFunctionExpr};
use parkay_arrow::{ParquetFile, Projection};

/// Name of `DataFusion`'s `get_field` scalar function (`GetFieldFunc::name`).
const GET_FIELD_UDF_NAME: &str = "get_field";

/// Computed Parquet reader [`Projection`].
pub(crate) struct ParquetProjectionPlan {
    pub(crate) projection: Projection,
}

/// Per-file batch projector mapping the Parquet decoder's projected `stream_schema` onto
/// the scan's final `output_schema` (evaluating `get_field`, casts, missing-column literals,
/// and partition-column literals).
pub(crate) struct DecoderProjection {
    projector: Projector,
    output_schema: SchemaRef,
    replace_schema: bool,
}

impl DecoderProjection {
    /// Rebases `adapted_projection` (which references `physical_file_schema`) onto
    /// `stream_schema` (the schema actually emitted by the projected Parquet decoder) and
    /// compiles a [`Projector`] targeting `output_schema`.
    pub(crate) fn try_new(
        adapted_projection: &ProjectionExprs,
        stream_schema: &SchemaRef,
        output_schema: &SchemaRef,
    ) -> DFResult<Self> {
        let rebased = adapted_projection
            .clone()
            .try_map_exprs(|expr| reassign_expr_columns(expr, stream_schema))?;
        let projector = rebased.make_projector(stream_schema)?;
        let replace_schema = projector.output_schema() != output_schema;
        Ok(Self {
            projector,
            output_schema: Arc::clone(output_schema),
            replace_schema,
        })
    }

    /// Projects a decoded Parquet batch onto the scan's `output_schema`.
    pub(crate) fn map(&self, batch: &RecordBatch) -> DFResult<RecordBatch> {
        let projected = self.projector.project_batch(batch)?;
        if !self.replace_schema {
            return Ok(projected);
        }
        let (_schema, arrays, num_rows) = projected.into_parts();
        let options = RecordBatchOptions::new().with_row_count(Some(num_rows));
        Ok(RecordBatch::try_new_with_options(
            Arc::clone(&self.output_schema),
            arrays,
            &options,
        )?)
    }
}

/// Per-root-column access summary collected across projection and filter expressions.
enum RootAccess {
    /// Whole column must be read (all leaves of the column).
    Whole,
    /// Only specific nested Parquet leaves under this root column are needed.
    Leaves(BTreeSet<u32>),
}

/// Analyzes adapted projection expressions and optional pushed-down filter expressions to
/// compute the minimal Parquet [`Projection`] (`Projection::Leaves` when any nested struct
/// column is partially accessed and safe to prune; otherwise `Projection::Columns`).
pub(crate) fn plan_parquet_projection(
    file: &ParquetFile,
    physical_file_schema: &Schema,
    adapted_projection: &ProjectionExprs,
    extra_filter_exprs: &[Arc<dyn PhysicalExpr>],
) -> DFResult<ParquetProjectionPlan> {
    let mut visitor = ColumnAccessVisitor {
        file,
        physical_file_schema,
        accesses: BTreeMap::new(),
    };

    for expr in adapted_projection.expr_iter() {
        let _ = expr.visit(&mut visitor)?;
    }
    for expr in extra_filter_exprs {
        let _ = expr.visit(&mut visitor)?;
    }

    let physical_file_indices: Vec<usize> = visitor.accesses.keys().copied().collect();
    if physical_file_indices.is_empty() {
        return Ok(ParquetProjectionPlan {
            projection: Projection::Columns(Vec::new()),
        });
    }

    // Check whether any root column is genuinely pruned to a strict subset of its leaves AND
    // whether every referenced root column has at least one backing Parquet leaf (zero-leaf
    // columns such as `FieldPlan::Null { leaf_id: None }` require `Projection::Columns`).
    let mut any_partial_nested = false;
    let mut all_have_leaves = true;
    let mut leaf_indices: Vec<u32> = Vec::new();

    for (&col_idx, access) in &visitor.accesses {
        let Some(full_leaves) = file.field_leaf_columns(col_idx) else {
            all_have_leaves = false;
            break;
        };
        if full_leaves.is_empty() {
            all_have_leaves = false;
            break;
        }
        match access {
            RootAccess::Whole => leaf_indices.extend(full_leaves),
            RootAccess::Leaves(subset) => {
                if subset.is_empty() || subset.len() >= full_leaves.len() {
                    leaf_indices.extend(full_leaves);
                } else {
                    any_partial_nested = true;
                    leaf_indices.extend(subset.iter().copied());
                }
            }
        }
    }

    if any_partial_nested && all_have_leaves {
        leaf_indices.sort_unstable();
        leaf_indices.dedup();
        Ok(ParquetProjectionPlan {
            projection: Projection::Leaves(leaf_indices),
        })
    } else {
        Ok(ParquetProjectionPlan {
            projection: Projection::Columns(physical_file_indices),
        })
    }
}

struct ColumnAccessVisitor<'a> {
    file: &'a ParquetFile,
    physical_file_schema: &'a Schema,
    accesses: BTreeMap<usize, RootAccess>,
}

impl ColumnAccessVisitor<'_> {
    fn mark_whole(&mut self, col_idx: usize) {
        self.accesses.insert(col_idx, RootAccess::Whole);
    }

    fn mark_leaves(&mut self, col_idx: usize, leaves: &[u32]) {
        if leaves.is_empty() {
            self.mark_whole(col_idx);
            return;
        }
        match self.accesses.get_mut(&col_idx) {
            Some(RootAccess::Whole) => {}
            Some(RootAccess::Leaves(existing)) => existing.extend(leaves.iter().copied()),
            None => {
                let set: BTreeSet<u32> = leaves.iter().copied().collect();
                self.accesses.insert(col_idx, RootAccess::Leaves(set));
            }
        }
    }
}

impl TreeNodeVisitor<'_> for ColumnAccessVisitor<'_> {
    type Node = Arc<dyn PhysicalExpr>;

    fn f_down(&mut self, node: &Self::Node) -> DFResult<TreeNodeRecursion> {
        // 1. Nested struct field access via `get_field(Column(s), 'a')` or chained
        //    `get_field(get_field(Column(s), 'outer'), 'inner')`.
        if let Some((col_name, field_path)) = extract_get_field_chain(node)
            && let Ok(col_idx) = self.physical_file_schema.index_of(col_name)
            && matches!(
                self.physical_file_schema.field(col_idx).data_type(),
                DataType::Struct(_)
            )
        {
            let path_refs: Vec<&str> = field_path.iter().map(String::as_str).collect();
            if let Some(leaves) = self.file.field_path_leaf_columns(col_idx, &path_refs)
                && !leaves.is_empty()
            {
                self.mark_leaves(col_idx, &leaves);
                return Ok(TreeNodeRecursion::Jump);
            }
        }

        // 2. Whole-column cast to a narrower nested struct/list-of-struct type (e.g.
        //    `CAST(events AS List<Struct<x, y>>)` inserted by `DefaultPhysicalExprAdapter`).
        if let Some(cast) = node.downcast_ref::<CastExpr>()
            && let Some(col) = cast.expr().downcast_ref::<Column>()
            && let Ok(col_idx) = self.physical_file_schema.index_of(col.name())
        {
            let phys_dt = self.physical_file_schema.field(col_idx).data_type();
            let target_dt = cast.cast_type();
            if requires_nested_struct_cast(phys_dt, target_dt)
                && let Some(clipped_leaves) =
                    self.file.field_clipped_leaf_columns(col_idx, target_dt)
            {
                self.mark_leaves(col_idx, &clipped_leaves);
                return Ok(TreeNodeRecursion::Jump);
            }
        }

        // 3. Direct column reference: needs all leaves of this column.
        if let Some(col) = node.downcast_ref::<Column>()
            && let Ok(col_idx) = self.physical_file_schema.index_of(col.name())
        {
            self.mark_whole(col_idx);
            return Ok(TreeNodeRecursion::Jump);
        }

        Ok(TreeNodeRecursion::Continue)
    }
}

/// Extracts `(root_column_name, ["field1", "field2", ...])` from a (possibly nested)
/// `get_field(Column, Literal(str))` chain.
pub(crate) fn extract_get_field_chain(expr: &Arc<dyn PhysicalExpr>) -> Option<(&str, Vec<String>)> {
    let mut path_rev = Vec::new();
    let mut current: &Arc<dyn PhysicalExpr> = expr;
    let mut steps: u16 = 0;

    while let Some(func) = current.downcast_ref::<ScalarFunctionExpr>() {
        if func.name() != GET_FIELD_UDF_NAME || func.args().len() != 2 || steps >= 256 {
            return None;
        }
        let field_name = match func.args()[1].downcast_ref::<Literal>().map(Literal::value) {
            Some(
                ScalarValue::Utf8(Some(s))
                | ScalarValue::LargeUtf8(Some(s))
                | ScalarValue::Utf8View(Some(s)),
            ) => s.clone(),
            _ => return None,
        };
        path_rev.push(field_name);
        current = &func.args()[0];
        steps += 1;
    }

    if path_rev.is_empty() {
        return None;
    }
    let col = current.downcast_ref::<Column>()?;
    path_rev.reverse();
    Some((col.name(), path_rev))
}
