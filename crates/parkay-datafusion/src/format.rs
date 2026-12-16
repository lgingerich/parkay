//! `DataFusion` [`FileFormat`] implementation backed by Parkay.

use std::collections::HashSet;
use std::sync::Arc;

use arrow_schema::{Schema, SchemaRef};
use async_trait::async_trait;
use datafusion_common::stats::Precision;
use datafusion_common::{DataFusionError, Result as DFResult, Statistics};
use datafusion_datasource::TableSchema;
use datafusion_datasource::file::FileSource;
use datafusion_datasource::file_compression_type::FileCompressionType;
use datafusion_datasource::file_format::{FileFormat, ensure_unique_field_names};
use datafusion_datasource::file_scan_config::{FileScanConfig, FileScanConfigBuilder};
use datafusion_datasource::source::DataSourceExec;
use datafusion_physical_plan::ExecutionPlan;
use datafusion_session::Session;
use object_store::{ObjectMeta, ObjectStore};
use parkay_arrow::ParquetFile;

use crate::options::ParkayOptions;
use crate::reader::ObjectStoreReader;
use crate::source::{ParkaySource, parkay_err_to_df};

/// `DataFusion` [`FileFormat`] for reading Parquet files via Parkay.
#[derive(Debug, Clone, Default)]
#[cfg_attr(not(feature = "encryption"), derive(PartialEq, Eq))]
pub struct ParkayFormat {
    options: ParkayOptions,
}

impl ParkayFormat {
    /// Creates a new [`ParkayFormat`] with default [`ParkayOptions`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            options: ParkayOptions::new(),
        }
    }

    /// Creates a new [`ParkayFormat`] with explicit [`ParkayOptions`].
    #[must_use]
    pub fn with_options(mut self, options: ParkayOptions) -> Self {
        self.options = options;
        self
    }

    /// The configured [`ParkayOptions`].
    #[must_use]
    pub const fn options(&self) -> &ParkayOptions {
        &self.options
    }
}

#[async_trait]
impl FileFormat for ParkayFormat {
    fn get_ext(&self) -> String {
        ".parquet".to_owned()
    }

    fn get_ext_with_compression(
        &self,
        file_compression_type: &FileCompressionType,
    ) -> DFResult<String> {
        match *file_compression_type {
            FileCompressionType::UNCOMPRESSED => Ok(self.get_ext()),
            _ => Err(DataFusionError::NotImplemented(
                "Parquet files do not support outer file compression".to_owned(),
            )),
        }
    }

    fn compression_type(&self) -> Option<FileCompressionType> {
        None
    }

    async fn infer_schema(
        &self,
        _state: &dyn Session,
        store: &Arc<dyn ObjectStore>,
        objects: &[ObjectMeta],
    ) -> DFResult<SchemaRef> {
        if objects.is_empty() {
            return Ok(Arc::new(Schema::empty()));
        }

        let mut schemas = Vec::with_capacity(objects.len());
        let mut seen = HashSet::new();

        for object in objects {
            let mut reader = ObjectStoreReader::from_meta(Arc::clone(store), object);
            let file = open_parquet_file(&mut reader, &self.options)
                .await
                .map_err(parkay_err_to_df)?;
            schemas.push(file.arrow_schema().as_ref().clone());
        }

        for schema in &schemas {
            ensure_unique_field_names(schema, &mut seen)?;
        }

        let merged = Schema::try_merge(schemas)?;
        Ok(Arc::new(merged))
    }

    async fn infer_stats(
        &self,
        _state: &dyn Session,
        store: &Arc<dyn ObjectStore>,
        table_schema: SchemaRef,
        object: &ObjectMeta,
    ) -> DFResult<Statistics> {
        let mut reader = ObjectStoreReader::from_meta(Arc::clone(store), object);
        let file = open_parquet_file(&mut reader, &self.options)
            .await
            .map_err(parkay_err_to_df)?;
        let metadata = file.metadata();

        let num_rows =
            usize::try_from(metadata.row_count()).map_or(Precision::Absent, Precision::Exact);

        let mut total_bytes: u64 = 0;
        let mut has_total_bytes = true;
        for rg in 0..metadata.row_group_count() {
            if let Some(size) = metadata.row_group_byte_size(rg) {
                total_bytes = total_bytes.saturating_add(size);
            } else {
                has_total_bytes = false;
                break;
            }
        }
        let total_byte_size = if has_total_bytes {
            usize::try_from(total_bytes).map_or(Precision::Absent, Precision::Inexact)
        } else {
            Precision::Absent
        };

        let mut stats = Statistics::new_unknown(&table_schema);
        stats.num_rows = num_rows;
        stats.total_byte_size = total_byte_size;
        Ok(stats)
    }

    async fn create_physical_plan(
        &self,
        _state: &dyn Session,
        conf: FileScanConfig,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        if conf.file_source().downcast_ref::<ParkaySource>().is_some() {
            return Ok(DataSourceExec::from_data_source(conf));
        }
        let source = ParkaySource::new(conf.file_source().table_schema().clone())
            .with_options(self.options.clone());
        let conf = FileScanConfigBuilder::from(conf)
            .with_source(Arc::new(source))
            .build();
        Ok(DataSourceExec::from_data_source(conf))
    }

    fn file_source(&self, table_schema: TableSchema) -> Arc<dyn FileSource> {
        Arc::new(ParkaySource::new(table_schema).with_options(self.options.clone()))
    }
}

async fn open_parquet_file(
    reader: &mut ObjectStoreReader,
    options: &ParkayOptions,
) -> Result<ParquetFile, parkay_arrow::ArrowError> {
    #[cfg(feature = "encryption")]
    if let Some(decryption) = options.decryption_properties() {
        return ParquetFile::open_async_encrypted(
            reader,
            options.limits(),
            options.schema_options(),
            decryption,
        )
        .await;
    }
    ParquetFile::open_async(reader, options.limits(), options.schema_options()).await
}
