//! `DataFusion` [`FileFormat`] implementation backed by Parkay.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_schema::{DataType, FieldRef, Schema, SchemaRef};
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

        reconcile_schemas_for_merge(&mut schemas);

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

/// Reconciles per-file Arrow schemas before [`Schema::try_merge`]:
///
/// 1. Any column absent from at least one file is marked nullable so scans of files missing
///    that column can synthesize `NULL` arrays without violating schema nullability.
/// 2. Any column whose files disagree only on `DataType::Dictionary` wrapping around the
///    same underlying value type (for example, `Dictionary(Int32, Utf8)` in one file and
///    plain `Utf8` in another under `with_preserve_dictionary(true)`) is unified to the
///    unwrapped value type so `Schema::try_merge` succeeds.
struct FieldSummary {
    count: usize,
    first_type: DataType,
    exact_match: bool,
    unwrapped_value_type: DataType,
    unwrapped_match: bool,
}

fn reconcile_schemas_for_merge(schemas: &mut [Schema]) {
    if schemas.len() <= 1 {
        return;
    }

    let mut summaries: HashMap<String, FieldSummary> = HashMap::new();
    for schema in schemas.iter() {
        for field in schema.fields() {
            let dt = field.data_type();
            let unwrapped = unwrap_dictionary_type(dt);
            summaries
                .entry(field.name().clone())
                .and_modify(|summary| {
                    summary.count += 1;
                    if summary.first_type != *dt {
                        summary.exact_match = false;
                    }
                    if summary.unwrapped_value_type != *unwrapped {
                        summary.unwrapped_match = false;
                    }
                })
                .or_insert_with(|| FieldSummary {
                    count: 1,
                    first_type: dt.clone(),
                    exact_match: true,
                    unwrapped_value_type: unwrapped.clone(),
                    unwrapped_match: true,
                });
        }
    }

    let file_count = schemas.len();
    for schema in schemas.iter_mut() {
        let mut changed = false;
        let new_fields: Vec<FieldRef> = schema
            .fields()
            .iter()
            .map(|field| {
                let Some(summary) = summaries.get(field.name()) else {
                    return Arc::clone(field);
                };
                let needs_nullable = summary.count < file_count && !field.is_nullable();
                let needs_unwrap = !summary.exact_match && summary.unwrapped_match;
                if !needs_nullable && !needs_unwrap {
                    return Arc::clone(field);
                }
                changed = true;
                let mut updated = field.as_ref().clone();
                if needs_nullable {
                    updated = updated.with_nullable(true);
                }
                if needs_unwrap {
                    updated = updated.with_data_type(summary.unwrapped_value_type.clone());
                }
                Arc::new(updated)
            })
            .collect();

        if changed {
            *schema = Schema::new_with_metadata(new_fields, schema.metadata().clone());
        }
    }
}

fn unwrap_dictionary_type(mut dt: &DataType) -> &DataType {
    while let DataType::Dictionary(_, value) = dt {
        dt = value.as_ref();
    }
    dt
}
