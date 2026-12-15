//! High-level `DataFusion` [`TableProvider`] wrapping [`ListingTable`] backed by
//! [`ParkayFormat`].

use std::path::Path;
use std::sync::Arc;

use arrow_schema::SchemaRef;
use async_trait::async_trait;
use datafusion_catalog::{ScanArgs, ScanResult, Session, TableProvider};
use datafusion_catalog_listing::{ListingOptions, ListingTable, ListingTableConfig};
use datafusion_common::{Constraints, DataFusionError, Result as DFResult};
use datafusion_datasource::ListingTableUrl;
use datafusion_expr::dml::InsertOp;
use datafusion_expr::{Expr, TableProviderFilterPushDown, TableType};
use datafusion_physical_plan::ExecutionPlan;

use crate::format::ParkayFormat;
use crate::options::ParkayOptions;

/// `DataFusion` [`TableProvider`] for reading one or more Parquet files via Parkay.
///
/// Wraps `DataFusion`'s [`ListingTable`] backed by [`ParkayFormat`], supporting single
/// files, directories, object-store prefixes, schema inference, and Hive partitioning.
#[derive(Debug)]
pub struct ParkayTable {
    inner: ListingTable,
    options: ParkayOptions,
}

impl ParkayTable {
    /// Creates a [`ParkayTable`] for `path` (file path, directory, or object-store URL)
    /// using default [`ParkayOptions`].
    ///
    /// # Errors
    ///
    /// Returns an error if `path` cannot be parsed as a [`ListingTableUrl`], schema
    /// inference fails, or the underlying [`ListingTable`] cannot be constructed.
    pub async fn try_new(session: &dyn Session, path: impl AsRef<str>) -> DFResult<Self> {
        Self::try_new_with_options(session, path, ParkayOptions::new()).await
    }

    /// Creates a [`ParkayTable`] for `path` with explicit [`ParkayOptions`].
    ///
    /// # Errors
    ///
    /// Returns an error if `path` cannot be parsed as a [`ListingTableUrl`], schema
    /// inference fails, or the underlying [`ListingTable`] cannot be constructed.
    pub async fn try_new_with_options(
        session: &dyn Session,
        path: impl AsRef<str>,
        options: ParkayOptions,
    ) -> DFResult<Self> {
        let url = ListingTableUrl::parse(path)?;
        Self::try_from_url(session, url, options).await
    }

    /// Creates a [`ParkayTable`] for a local filesystem `path` (file or directory) using
    /// default [`ParkayOptions`].
    ///
    /// # Errors
    ///
    /// Returns an error if `path` is not valid UTF-8, cannot be parsed as a
    /// [`ListingTableUrl`], schema inference fails, or the underlying [`ListingTable`]
    /// cannot be constructed.
    pub async fn try_from_path(session: &dyn Session, path: impl AsRef<Path>) -> DFResult<Self> {
        Self::try_from_path_with_options(session, path, ParkayOptions::new()).await
    }

    /// Creates a [`ParkayTable`] for a local filesystem `path` (file or directory) with
    /// explicit [`ParkayOptions`].
    ///
    /// # Errors
    ///
    /// Returns an error if `path` is not valid UTF-8, cannot be parsed as a
    /// [`ListingTableUrl`], schema inference fails, or the underlying [`ListingTable`]
    /// cannot be constructed.
    pub async fn try_from_path_with_options(
        session: &dyn Session,
        path: impl AsRef<Path>,
        options: ParkayOptions,
    ) -> DFResult<Self> {
        let path = path.as_ref();
        let path_str = path.to_str().ok_or_else(|| {
            DataFusionError::Plan(format!(
                "Parquet table path is not valid UTF-8: {}",
                path.display()
            ))
        })?;
        Self::try_new_with_options(session, path_str, options).await
    }

    /// Creates a [`ParkayTable`] from a pre-parsed [`ListingTableUrl`] and
    /// [`ParkayOptions`].
    ///
    /// # Errors
    ///
    /// Returns an error if schema inference fails or the underlying [`ListingTable`]
    /// cannot be constructed.
    pub async fn try_from_url(
        session: &dyn Session,
        url: ListingTableUrl,
        options: ParkayOptions,
    ) -> DFResult<Self> {
        let format = ParkayFormat::new().with_options(options.clone());
        let listing_options = ListingOptions::new(Arc::new(format)).with_file_extension(".parquet");
        let config = ListingTableConfig::new(url)
            .with_listing_options(listing_options)
            .infer_schema(session)
            .await?;
        let inner = ListingTable::try_new(config)?;
        Ok(Self { inner, options })
    }

    /// The configured [`ParkayOptions`].
    #[must_use]
    pub const fn options(&self) -> &ParkayOptions {
        &self.options
    }

    /// The underlying `DataFusion` [`ListingTable`].
    #[must_use]
    pub const fn listing_table(&self) -> &ListingTable {
        &self.inner
    }
}

#[async_trait]
impl TableProvider for ParkayTable {
    fn schema(&self) -> SchemaRef {
        self.inner.schema()
    }

    fn constraints(&self) -> Option<&Constraints> {
        self.inner.constraints()
    }

    fn table_type(&self) -> TableType {
        self.inner.table_type()
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&[usize]>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        self.inner.scan(state, projection, filters, limit).await
    }

    async fn scan_with_args<'a>(
        &self,
        state: &dyn Session,
        args: ScanArgs<'a>,
    ) -> DFResult<ScanResult> {
        self.inner.scan_with_args(state, args).await
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> DFResult<Vec<TableProviderFilterPushDown>> {
        self.inner.supports_filters_pushdown(filters)
    }

    fn supports_skip_pushdown(&self) -> bool {
        self.inner.supports_skip_pushdown()
    }

    fn get_table_definition(&self) -> Option<&str> {
        self.inner.get_table_definition()
    }

    async fn insert_into(
        &self,
        state: &dyn Session,
        input: Arc<dyn ExecutionPlan>,
        insert_op: InsertOp,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        self.inner.insert_into(state, input, insert_op).await
    }

    fn get_column_default(&self, column: &str) -> Option<&Expr> {
        self.inner.get_column_default(column)
    }
}
