//! `DataFusion` [`FileSource`] implementation backed by Parkay's native [`ParkayMorselizer`].

use std::cmp::Ordering;
use std::fmt::{self, Formatter};
use std::sync::Arc;

use datafusion_common::config::ConfigOptions;
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_common::{DataFusionError, Result as DFResult, ScalarValue};
use datafusion_datasource::file::FileSource;
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_datasource::file_stream::FileOpener;
use datafusion_datasource::morsel::Morselizer;
use datafusion_datasource::{PartitionedFile, TableSchema};
use datafusion_execution::cache::cache_manager::FileMetadataCache;
use datafusion_physical_expr::expressions::{Column, DynamicFilterTracking};
use datafusion_physical_expr::projection::ProjectionExprs;
use datafusion_physical_expr::utils::split_conjunction;
use datafusion_physical_expr::{
    EquivalenceProperties, LexOrdering, PhysicalExpr, PhysicalSortExpr, conjunction,
};
use datafusion_physical_expr_adapter::{
    DefaultPhysicalExprAdapterFactory, PhysicalExprAdapterFactory,
};
use datafusion_physical_plan::filter_pushdown::{FilterPushdownPropagation, PushedDown};
use datafusion_physical_plan::metrics::{Count, ExecutionPlanMetricsSet};
use datafusion_physical_plan::{
    DisplayFormatType, SortOrderPushdownResult, apply_expression_roots,
};
use datafusion_pruning::PruningPredicateBuilder;
use object_store::ObjectStore;
use parkay_arrow::ArrowError;

use super::filter::can_pushdown_filter;
use super::morsel::ParkayMorselizer;
#[cfg(feature = "encryption")]
use super::reader::ParkayEncryptionFactory;
use super::reader::{
    DefaultParkayFileReaderFactory, ParkayFileReaderFactory, ParkayFileSchemaProvider,
};
use super::virtual_column::{build_virtual_columns_state, try_rewrite_file_row_index_projection};
use crate::options::ParkayOptions;

const DEFAULT_BATCH_SIZE: usize = 8192;

/// `DataFusion` [`FileSource`] for scanning Parquet files with Parkay.
///
/// Supports native `DataFusion` 56 morsel-driven I/O ([`FileSource::create_morselizer`]),
/// nested struct subfield projection pruning, decode-time schema coercion, virtual
/// `file_row_index()` / `row_group_index` columns, static & dynamic (`TopK` / hash-join)
/// filter pushdown, reverse row-group sort pushdown, sub-row-group byte-range
/// repartitioning, external [`ParkayAccessPlan`](crate::ParkayAccessPlan)s, custom
/// [`ParkayFileReaderFactory`] / [`ParkayFileSchemaProvider`] hooks, and two-phase lazy
/// column fetching.
#[derive(Debug, Clone)]
pub struct ParkaySource {
    table_schema: TableSchema,
    options: ParkayOptions,
    batch_size: Option<usize>,
    predicate: Option<Arc<dyn PhysicalExpr>>,
    projection: ProjectionExprs,
    sort_order: Option<LexOrdering>,
    reverse_row_groups: bool,
    file_metadata_cache: Option<Arc<FileMetadataCache>>,
    expr_adapter_factory: Option<Arc<dyn PhysicalExprAdapterFactory>>,
    file_reader_factory: Option<Arc<dyn ParkayFileReaderFactory>>,
    schema_provider: Option<Arc<dyn ParkayFileSchemaProvider>>,
    #[cfg(feature = "encryption")]
    encryption_factory: Option<Arc<dyn ParkayEncryptionFactory>>,
    metrics: ExecutionPlanMetricsSet,
}

impl ParkaySource {
    /// Creates a new [`ParkaySource`] for `table_schema` with default [`ParkayOptions`].
    #[must_use]
    pub fn new(table_schema: TableSchema) -> Self {
        let full_schema = table_schema.table_schema();
        let indices: Vec<usize> = (0..full_schema.fields().len()).collect();
        let projection = ProjectionExprs::from_indices(&indices, full_schema);
        Self {
            table_schema,
            options: ParkayOptions::new(),
            batch_size: None,
            predicate: None,
            projection,
            sort_order: None,
            reverse_row_groups: false,
            file_metadata_cache: None,
            expr_adapter_factory: None,
            file_reader_factory: None,
            schema_provider: None,
            #[cfg(feature = "encryption")]
            encryption_factory: None,
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }

    /// Configures [`ParkayOptions`] for this source.
    #[must_use]
    pub fn with_options(mut self, options: ParkayOptions) -> Self {
        self.options = options;
        self
    }

    /// Attaches a shared `DataFusion` [`FileMetadataCache`] for footer reuse across
    /// planning and execution.
    #[must_use]
    pub fn with_file_metadata_cache(mut self, cache: Arc<FileMetadataCache>) -> Self {
        self.file_metadata_cache = Some(cache);
        self
    }

    /// Configures a custom [`PhysicalExprAdapterFactory`] for per-file schema evolution.
    #[must_use]
    pub fn with_expr_adapter_factory(
        mut self,
        factory: Arc<dyn PhysicalExprAdapterFactory>,
    ) -> Self {
        self.expr_adapter_factory = Some(factory);
        self
    }

    /// Configures a custom [`ParkayFileReaderFactory`] for storage I/O customization.
    #[must_use]
    pub fn with_file_reader_factory(mut self, factory: Arc<dyn ParkayFileReaderFactory>) -> Self {
        self.file_reader_factory = Some(factory);
        self
    }

    /// Returns the configured custom [`ParkayFileReaderFactory`], if any.
    #[must_use]
    pub const fn file_reader_factory(&self) -> Option<&Arc<dyn ParkayFileReaderFactory>> {
        self.file_reader_factory.as_ref()
    }

    /// Configures a custom [`ParkayFileSchemaProvider`] deriving each file's Arrow schema
    /// from its physical Parquet schema during lazy opening.
    #[must_use]
    pub fn with_schema_provider(
        mut self,
        schema_provider: Arc<dyn ParkayFileSchemaProvider>,
    ) -> Self {
        self.schema_provider = Some(schema_provider);
        self
    }

    /// Configures a per-file [`ParkayEncryptionFactory`] for Parquet Modular Encryption.
    #[cfg(feature = "encryption")]
    #[must_use]
    pub fn with_encryption_factory(
        mut self,
        encryption_factory: Arc<dyn ParkayEncryptionFactory>,
    ) -> Self {
        self.encryption_factory = Some(encryption_factory);
        self
    }

    pub(crate) const fn has_file_metadata_cache(&self) -> bool {
        self.file_metadata_cache.is_some()
    }

    #[cfg(feature = "encryption")]
    pub(crate) const fn has_encryption_factory(&self) -> bool {
        self.encryption_factory.is_some()
    }

    /// The configured [`ParkayOptions`].
    #[must_use]
    pub const fn options(&self) -> &ParkayOptions {
        &self.options
    }

    /// Whether sort pushdown requested reverse row-group iteration order.
    #[must_use]
    pub const fn reverse_row_groups(&self) -> bool {
        self.reverse_row_groups
    }

    /// Attaches a filter predicate in terms of the unprojected table schema.
    #[must_use]
    pub fn with_predicate(mut self, predicate: Arc<dyn PhysicalExpr>) -> Self {
        self.predicate = Some(predicate);
        self
    }
}

impl FileSource for ParkaySource {
    fn create_file_opener(
        &self,
        _object_store: Arc<dyn ObjectStore>,
        _base_config: &FileScanConfig,
        _partition: usize,
    ) -> DFResult<Arc<dyn FileOpener>> {
        Err(DataFusionError::Internal(
            "ParkaySource implements the native Morselizer API; call create_morselizer instead"
                .to_owned(),
        ))
    }

    fn create_morselizer(
        &self,
        object_store: Arc<dyn ObjectStore>,
        base_config: &FileScanConfig,
        partition: usize,
    ) -> DFResult<Box<dyn Morselizer>> {
        let batch_size = self
            .options
            .batch_size()
            .or(self.batch_size)
            .unwrap_or(DEFAULT_BATCH_SIZE);
        let output_schema = Arc::new(
            self.projection
                .project_schema(self.table_schema.table_schema())?,
        );
        let expr_adapter_factory = self
            .expr_adapter_factory
            .clone()
            .or_else(|| base_config.expr_adapter_factory.clone())
            .unwrap_or_else(|| Arc::new(DefaultPhysicalExprAdapterFactory));
        let file_reader_factory = self.file_reader_factory.clone().unwrap_or_else(|| {
            let default_factory: Arc<dyn ParkayFileReaderFactory> =
                Arc::new(DefaultParkayFileReaderFactory::new(object_store));
            default_factory
        });
        let virtual_state = build_virtual_columns_state(
            self.table_schema.virtual_columns(),
            self.table_schema.file_schema(),
            self.predicate.as_ref(),
            self.options.pushdown_filters(),
        )?;

        Ok(Box::new(ParkayMorselizer {
            partition_index: partition,
            file_reader_factory,
            schema_provider: self.schema_provider.clone(),
            #[cfg(feature = "encryption")]
            encryption_factory: self.encryption_factory.clone(),
            table_schema: self.table_schema.clone(),
            projection: self.projection.clone(),
            output_schema,
            options: self.options.clone(),
            batch_size,
            limit: base_config.limit,
            predicate: self.predicate.clone(),
            sort_order: self.sort_order.clone(),
            reverse_row_groups: self.reverse_row_groups,
            file_metadata_cache: self.file_metadata_cache.clone(),
            expr_adapter_factory,
            virtual_state,
            metrics: self.metrics.clone(),
        }))
    }

    fn table_schema(&self) -> &TableSchema {
        &self.table_schema
    }

    fn with_batch_size(&self, batch_size: usize) -> Arc<dyn FileSource> {
        let mut updated = self.clone();
        updated.batch_size = Some(batch_size);
        Arc::new(updated)
    }

    fn filter(&self) -> Option<Arc<dyn PhysicalExpr>> {
        self.predicate.clone()
    }

    fn exact_filter(&self) -> Option<Arc<dyn PhysicalExpr>> {
        if !self.options.pushdown_filters() {
            return None;
        }
        let predicate = self.predicate.as_ref()?;
        let file_schema = self.table_schema.file_schema();
        let exact: Vec<Arc<dyn PhysicalExpr>> = split_conjunction(predicate)
            .into_iter()
            .filter(|expr| can_pushdown_filter(expr, file_schema))
            .cloned()
            .collect();
        (!exact.is_empty()).then(|| conjunction(exact))
    }

    fn projection(&self) -> Option<&ProjectionExprs> {
        Some(&self.projection)
    }

    fn metrics(&self) -> &ExecutionPlanMetricsSet {
        &self.metrics
    }

    fn file_type(&self) -> &'static str {
        "parquet"
    }

    fn fmt_extra(&self, t: DisplayFormatType, f: &mut Formatter<'_>) -> fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                if let Some(predicate) = &self.predicate {
                    write!(f, ", predicate={predicate}")?;
                }
                if let Some(sort_order) = &self.sort_order {
                    write!(f, ", sort_order=[{sort_order}]")?;
                }
                if self.reverse_row_groups {
                    write!(f, ", reverse_row_groups=true")?;
                }
                if let Some(predicate) = &self.predicate {
                    if DynamicFilterTracking::classify(predicate).contains_dynamic_filter() {
                        write!(f, ", dynamic_rg_pruning=eligible")?;
                    }
                    let error_counter = Count::new();
                    if let Some(pruning_pred) = PruningPredicateBuilder::new()
                        .with_file_schema(Arc::clone(self.table_schema.table_schema()))
                        .with_error_counter(&error_counter)
                        .build(Arc::clone(predicate))
                    {
                        let mut guarantees: Vec<String> = pruning_pred
                            .literal_guarantees()
                            .iter()
                            .map(ToString::to_string)
                            .collect();
                        guarantees.sort();
                        write!(
                            f,
                            ", pruning_predicate={}, required_guarantees=[{}]",
                            pruning_pred.predicate_expr(),
                            guarantees.join(", ")
                        )?;
                    }
                }
                Ok(())
            }
            DisplayFormatType::TreeRender => {
                if let Some(predicate) = &self.predicate {
                    write!(f, "predicate=")?;
                    predicate.fmt_sql(f)?;
                    writeln!(f)?;
                }
                Ok(())
            }
        }
    }

    fn try_pushdown_projection(
        &self,
        projection: &ProjectionExprs,
    ) -> DFResult<Option<Arc<dyn FileSource>>> {
        let mut updated = self.clone();
        if let Some((updated_schema, merged)) =
            try_rewrite_file_row_index_projection(&self.table_schema, &self.projection, projection)?
        {
            updated.table_schema = updated_schema;
            updated.projection = merged;
        } else {
            updated.projection = self.projection.try_merge(projection)?;
        }
        Ok(Some(Arc::new(updated)))
    }

    fn try_pushdown_filters(
        &self,
        filters: Vec<Arc<dyn PhysicalExpr>>,
        _config: &ConfigOptions,
    ) -> DFResult<FilterPushdownPropagation<Arc<dyn FileSource>>> {
        if !self.options.pushdown_filters() && !self.options.pruning() {
            return Ok(FilterPushdownPropagation::with_parent_pushdown_result(
                vec![PushedDown::No; filters.len()],
            ));
        }

        let file_schema = self.table_schema.file_schema();
        let exact_pushdown = self.options.pushdown_filters();
        let mut pushdown_flags = Vec::with_capacity(filters.len());
        let mut accepted = Vec::new();

        for filter in filters {
            if can_pushdown_filter(&filter, file_schema) {
                accepted.push(filter);
                pushdown_flags.push(if exact_pushdown {
                    PushedDown::Yes
                } else {
                    PushedDown::No
                });
            } else {
                pushdown_flags.push(PushedDown::No);
            }
        }

        if accepted.is_empty() {
            return Ok(FilterPushdownPropagation::with_parent_pushdown_result(
                pushdown_flags,
            ));
        }

        let mut updated = self.clone();
        let combined = match updated.predicate {
            Some(existing) => conjunction(std::iter::once(existing).chain(accepted)),
            None => conjunction(accepted),
        };
        updated.predicate = Some(combined);
        let updated: Arc<dyn FileSource> = Arc::new(updated);

        Ok(
            FilterPushdownPropagation::with_parent_pushdown_result(pushdown_flags)
                .with_updated_node(updated),
        )
    }

    fn reorder_files(&self, mut files: Vec<PartitionedFile>) -> Vec<PartitionedFile> {
        let Some(sort_order) = &self.sort_order else {
            return files;
        };
        let first = sort_order.first();
        let Some(col) = first.expr.downcast_ref::<Column>() else {
            return files;
        };
        let Ok(col_idx) = self.table_schema.table_schema().index_of(col.name()) else {
            return files;
        };
        let descending = self.reverse_row_groups;
        files.sort_by(|a, b| {
            let key_a = file_sort_key(a, col_idx, descending);
            let key_b = file_sort_key(b, col_idx, descending);
            compare_optional_scalars(key_a, key_b, descending)
        });
        files
    }

    fn try_pushdown_sort(
        &self,
        order: &[PhysicalSortExpr],
        eq_properties: &EquivalenceProperties,
    ) -> DFResult<SortOrderPushdownResult<Arc<dyn FileSource>>> {
        if order.is_empty() {
            return Ok(SortOrderPushdownResult::Unsupported);
        }
        if eq_properties.ordering_satisfy(order.iter().cloned())? {
            let inner: Arc<dyn FileSource> = Arc::new(self.clone());
            return Ok(SortOrderPushdownResult::Exact { inner });
        }
        // Preserve DataFusion's prefix-aware TopK early termination when a proper prefix
        // of the requested ordering is already satisfied.
        for prefix_len in 1..order.len() {
            if eq_properties.ordering_satisfy(order[..prefix_len].iter().cloned())? {
                return Ok(SortOrderPushdownResult::Unsupported);
            }
        }

        let reversed_satisfies = {
            let mut reversed_eq = eq_properties.clone();
            reversed_eq.clear_orderings();
            let reversed_orderings: Vec<Vec<PhysicalSortExpr>> = eq_properties
                .oeq_class()
                .iter()
                .map(|ordering| ordering.iter().map(PhysicalSortExpr::reverse).collect())
                .collect();
            reversed_eq.add_orderings(reversed_orderings);
            reversed_eq.ordering_satisfy(order.iter().cloned())?
        };

        let sort_order = LexOrdering::new(order.to_vec());
        let column_in_file_schema = sort_order.as_ref().is_some_and(|s| {
            s.first()
                .expr
                .downcast_ref::<Column>()
                .is_some_and(|col| self.table_schema.file_schema().index_of(col.name()).is_ok())
        });

        if !column_in_file_schema && !reversed_satisfies {
            return Ok(SortOrderPushdownResult::Unsupported);
        }

        let is_descending = sort_order
            .as_ref()
            .is_some_and(|s| s.first().options.descending);
        let mut updated = self.clone();
        updated.sort_order = sort_order;
        updated.reverse_row_groups = if column_in_file_schema {
            is_descending
        } else {
            true
        };
        let inner: Arc<dyn FileSource> = Arc::new(updated);
        Ok(SortOrderPushdownResult::Inexact { inner })
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DFResult<TreeNodeRecursion>,
    ) -> DFResult<TreeNodeRecursion> {
        apply_expression_roots(
            self.predicate
                .iter()
                .chain(self.projection.iter().map(|expr| &expr.expr)),
            f,
        )
    }
}

fn file_sort_key(file: &PartitionedFile, col_idx: usize, descending: bool) -> Option<&ScalarValue> {
    let col_stats = file.statistics.as_ref()?.column_statistics.get(col_idx)?;
    let precision = if descending {
        &col_stats.max_value
    } else {
        &col_stats.min_value
    };
    precision.get_value().filter(|v| !v.is_null())
}

pub(crate) fn compare_optional_scalars(
    a: Option<&ScalarValue>,
    b: Option<&ScalarValue>,
    descending: bool,
) -> Ordering {
    match (a, b) {
        (Some(va), Some(vb)) => {
            let ord = va.partial_cmp(vb).unwrap_or(Ordering::Equal);
            if descending { ord.reverse() } else { ord }
        }
        // Files/row groups with missing statistics always sort last.
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

pub(crate) fn parkay_err_to_df(err: ArrowError) -> DataFusionError {
    DataFusionError::External(Box::new(err))
}
