//! Parquet virtual column support (`file_row_index()` / `parquet.virtual.row_number` and
//! `parquet.virtual.row_group_index`) matching `DataFusion` 56's virtual-column contract
//! without depending on `arrow-rs`'s `parquet` crate.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_schema::extension::{EXTENSION_TYPE_METADATA_KEY, EXTENSION_TYPE_NAME_KEY};
use arrow_schema::{DataType, Field, FieldRef, Fields, Schema, SchemaRef};
use datafusion_common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion_common::{DataFusionError, Result as DFResult};
use datafusion_datasource::TableSchema;
use datafusion_physical_expr::expressions::Column;
use datafusion_physical_expr::projection::ProjectionExprs;
use datafusion_physical_expr::utils::collect_columns;
use datafusion_physical_expr::{PhysicalExpr, ScalarFunctionExpr};
use datafusion_physical_expr_adapter::rewrite::{
    rewrite_file_row_index_expr, rewrite_file_row_index_projection,
};

/// Arrow extension type name for 0-based file-wide row numbers (`parquet::arrow::RowNumber`).
pub const ROW_NUMBER_EXTENSION_NAME: &str = "parquet.virtual.row_number";

/// Arrow extension type name for 0-based row group indices (`parquet::arrow::RowGroupIndex`).
pub const ROW_GROUP_INDEX_EXTENSION_NAME: &str = "parquet.virtual.row_group_index";

/// SQL function name for `DataFusion`'s `file_row_index()` scalar UDF.
const FILE_ROW_INDEX_UDF_NAME: &str = "file_row_index";

/// Validated Parquet virtual column requested via [`TableSchema::virtual_columns`].
#[derive(Debug, Clone)]
pub enum ParkayVirtualColumn {
    /// 0-based absolute row index within the Parquet file (`parquet.virtual.row_number`).
    RowNumber(FieldRef),
    /// 0-based Parquet row group index (`parquet.virtual.row_group_index`).
    RowGroupIndex(FieldRef),
}

impl ParkayVirtualColumn {
    /// Returns the Arrow [`FieldRef`] describing this virtual column in the table schema.
    #[must_use]
    pub const fn field(&self) -> &FieldRef {
        match self {
            Self::RowNumber(field) | Self::RowGroupIndex(field) => field,
        }
    }

    /// Returns the physical Arrow [`FieldRef`] emitted by `parkay-arrow` for this virtual
    /// column (`Int64` non-null for row numbers, `Int32` non-null for row group indices).
    #[must_use]
    pub(crate) fn physical_field(&self) -> FieldRef {
        match self {
            Self::RowNumber(field) => Arc::new(Field::new(field.name(), DataType::Int64, false)),
            Self::RowGroupIndex(field) => {
                Arc::new(Field::new(field.name(), DataType::Int32, false))
            }
        }
    }
}

impl TryFrom<&FieldRef> for ParkayVirtualColumn {
    type Error = DataFusionError;

    fn try_from(field: &FieldRef) -> DFResult<Self> {
        let Some(ext_name) = field.extension_type_name() else {
            return Err(DataFusionError::NotImplemented(format!(
                "Virtual column '{}' is missing an Arrow extension type; supported extension types: \
                 [{ROW_NUMBER_EXTENSION_NAME}, {ROW_GROUP_INDEX_EXTENSION_NAME}]",
                field.name()
            )));
        };
        match ext_name {
            ROW_NUMBER_EXTENSION_NAME => Ok(Self::RowNumber(Arc::clone(field))),
            ROW_GROUP_INDEX_EXTENSION_NAME => Ok(Self::RowGroupIndex(Arc::clone(field))),
            other => Err(DataFusionError::NotImplemented(format!(
                "Virtual column '{}' uses unsupported Arrow extension type '{other}'; supported \
                 types: [{ROW_NUMBER_EXTENSION_NAME}, {ROW_GROUP_INDEX_EXTENSION_NAME}]",
                field.name()
            ))),
        }
    }
}

/// Validated per-scan virtual-column metadata shared across all files in a partition.
#[derive(Debug, Clone)]
pub(crate) struct VirtualColumnsState {
    columns: Vec<ParkayVirtualColumn>,
    logical_schema_with_virtual: SchemaRef,
}

impl VirtualColumnsState {
    pub(crate) fn columns(&self) -> &[ParkayVirtualColumn] {
        &self.columns
    }

    pub(crate) const fn logical_schema_with_virtual(&self) -> &SchemaRef {
        &self.logical_schema_with_virtual
    }

    pub(crate) fn physical_schema_with_virtual(
        &self,
        physical_file_schema: &SchemaRef,
    ) -> SchemaRef {
        let extra: Vec<FieldRef> = self
            .columns
            .iter()
            .map(ParkayVirtualColumn::physical_field)
            .collect();
        append_fields(physical_file_schema, &extra)
    }
}

/// Validates virtual columns on `table_schema` and rejects predicates referencing virtual
/// columns when row-level filter pushdown is enabled.
pub(crate) fn build_virtual_columns_state(
    virtual_columns: &[FieldRef],
    logical_file_schema: &SchemaRef,
    predicate: Option<&Arc<dyn PhysicalExpr>>,
    pushdown_filters: bool,
) -> DFResult<Option<Arc<VirtualColumnsState>>> {
    if virtual_columns.is_empty() {
        return Ok(None);
    }
    if pushdown_filters && let Some(pred) = predicate {
        validate_predicate_does_not_reference_virtual_columns(pred, virtual_columns)?;
    }
    let columns: Vec<ParkayVirtualColumn> = virtual_columns
        .iter()
        .map(ParkayVirtualColumn::try_from)
        .collect::<DFResult<Vec<_>>>()?;
    let logical_schema_with_virtual = append_fields(logical_file_schema, virtual_columns);
    Ok(Some(Arc::new(VirtualColumnsState {
        columns,
        logical_schema_with_virtual,
    })))
}

fn validate_predicate_does_not_reference_virtual_columns(
    predicate: &Arc<dyn PhysicalExpr>,
    virtual_columns: &[FieldRef],
) -> DFResult<()> {
    let referenced = collect_columns(predicate);
    for col in referenced {
        if virtual_columns.iter().any(|f| f.name() == col.name()) {
            return Err(DataFusionError::Plan(format!(
                "Predicate references virtual column '{}', which cannot be pushed down into the \
                 Parquet scan",
                col.name()
            )));
        }
    }
    Ok(())
}

fn append_fields(base: &SchemaRef, extra: &[FieldRef]) -> SchemaRef {
    if extra.is_empty() {
        return Arc::clone(base);
    }
    let fields: Fields = base.fields().iter().chain(extra.iter()).cloned().collect();
    Arc::new(Schema::new_with_metadata(fields, base.metadata().clone()))
}

/// Returns `true` if `expr` contains a `ScalarFunctionExpr` named `file_row_index`.
fn expr_may_reference_file_row_index(expr: &Arc<dyn PhysicalExpr>) -> bool {
    let mut found = false;
    drop(expr.apply(|node| {
        if let Some(sf) = node.downcast_ref::<ScalarFunctionExpr>()
            && sf.name() == FILE_ROW_INDEX_UDF_NAME
        {
            found = true;
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    }));
    found
}

/// If `projection` invokes `DataFusion`'s `file_row_index()` UDF, ensures a
/// `parquet.virtual.row_number` virtual column exists in `table_schema` and rewrites
/// `projection` to read from it. Returns `Ok(None)` when `file_row_index()` is not used.
pub(crate) fn try_rewrite_file_row_index_projection(
    table_schema: &TableSchema,
    base_projection: &ProjectionExprs,
    projection: &ProjectionExprs,
) -> DFResult<Option<(TableSchema, ProjectionExprs)>> {
    if !projection
        .iter()
        .any(|p| expr_may_reference_file_row_index(&p.expr))
    {
        return Ok(None);
    }

    // Confirm at least one call is actually DataFusion's `FileRowIndexFunc` (not an
    // unrelated custom UDF sharing the name) before mutating `table_schema`.
    let probe_name = "__parkay_file_row_index_probe";
    let mut matched = false;
    for proj_expr in projection.iter() {
        let rewritten = rewrite_file_row_index_expr(Arc::clone(&proj_expr.expr), probe_name, 0)?;
        if collect_columns(&rewritten)
            .iter()
            .any(|c| c.name() == probe_name)
        {
            matched = true;
            break;
        }
    }
    if !matched {
        return Ok(None);
    }

    let (updated_schema, row_index_col) = table_schema_with_row_index_col(table_schema);
    let merged = rewrite_file_row_index_projection(base_projection, projection, &row_index_col)?;
    Ok(Some((updated_schema, merged)))
}

fn table_schema_with_row_index_col(table_schema: &TableSchema) -> (TableSchema, Column) {
    if let Some((idx, field)) =
        table_schema
            .virtual_columns()
            .iter()
            .enumerate()
            .find(|(_, field)| {
                field
                    .extension_type_name()
                    .is_some_and(|name| name == ROW_NUMBER_EXTENSION_NAME)
            })
    {
        let virtual_offset =
            table_schema.file_schema().fields().len() + table_schema.table_partition_cols().len();
        return (
            table_schema.clone(),
            Column::new(field.name(), virtual_offset + idx),
        );
    }

    let base_name = "__datafusion_file_row_index";
    let mut row_index_name = base_name.to_owned();
    let mut suffix: u32 = 0;
    while table_schema
        .table_schema()
        .field_with_name(&row_index_name)
        .is_ok()
    {
        suffix = suffix.saturating_add(1);
        row_index_name = format!("{base_name}_{suffix}");
    }

    let row_index_table_idx = table_schema.table_schema().fields().len();
    let metadata = HashMap::from([
        (
            EXTENSION_TYPE_NAME_KEY.to_owned(),
            ROW_NUMBER_EXTENSION_NAME.to_owned(),
        ),
        (EXTENSION_TYPE_METADATA_KEY.to_owned(), String::new()),
    ]);
    let row_index_field: FieldRef =
        Arc::new(Field::new(&row_index_name, DataType::Int64, true).with_metadata(metadata));
    let virtual_columns: Fields = table_schema
        .virtual_columns()
        .iter()
        .cloned()
        .chain(std::iter::once(row_index_field))
        .collect();
    let updated = TableSchema::builder(Arc::clone(table_schema.file_schema()))
        .with_table_partition_cols(table_schema.table_partition_cols().clone())
        .with_virtual_columns(virtual_columns)
        .build();
    (updated, Column::new(&row_index_name, row_index_table_idx))
}
