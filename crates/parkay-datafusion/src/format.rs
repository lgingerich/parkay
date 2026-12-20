//! `DataFusion` [`FileFormat`] and [`FileFormatFactory`] implementations backed by Parkay.

use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_schema::extension::{EXTENSION_TYPE_METADATA_KEY, EXTENSION_TYPE_NAME_KEY};
use arrow_schema::{DataType, FieldRef, Fields, Schema, SchemaRef};
use async_trait::async_trait;
use datafusion_common::config::{ConfigField, TableParquetOptions};
use datafusion_common::{
    DEFAULT_PARQUET_EXTENSION, DataFusionError, GetExt, HashMap as DFHashMap, Result as DFResult,
    Statistics,
};
use datafusion_datasource::TableSchema;
use datafusion_datasource::file::FileSource;
use datafusion_datasource::file_compression_type::FileCompressionType;
use datafusion_datasource::file_format::{
    FileFormat, FileFormatFactory, FileMeta, ensure_unique_field_names,
};
use datafusion_datasource::file_scan_config::{FileScanConfig, FileScanConfigBuilder};
use datafusion_datasource::source::DataSourceExec;
use datafusion_execution::cache::cache_manager::{
    CachedFileMetadataEntry, FileMetadata, FileMetadataCache,
};
use datafusion_physical_expr::LexOrdering;
use datafusion_physical_plan::ExecutionPlan;
use datafusion_session::Session;
use futures_util::stream::{self, StreamExt, TryStreamExt};
use object_store::{ObjectMeta, ObjectStore};
use parkay::metadata::{Metadata, Schema as ParquetSchema};
use parkay_arrow::{ArrowError, ArrowReaderOptions, ParquetFile};

use crate::options::ParkayOptions;
use crate::reader::ObjectStoreReader;
use crate::source::{ParkaySource, parkay_err_to_df};
use crate::stats::{
    ordering_from_parquet_file, statistics_from_parquet_file, unwrap_dictionary_type,
};

/// Parkay Parquet footer + schema entry stored inside `DataFusion`'s shared
/// [`FileMetadataCache`].
///
/// Caching the parsed `(Metadata, ParquetSchema)` rather than a query-specific
/// [`ArrowSchemaPlan`](parkay_arrow::ArrowSchemaPlan) lets queries with different
/// `ArrowReaderOptions` (such as `force_view_types`, `binary_as_string`, `int96_timezone`,
/// or `with_schema`) share the same cached footer with zero I/O or Thrift re-parsing.
#[derive(Debug, Clone)]
pub(crate) struct CachedParkayMetadata {
    metadata: Arc<Metadata>,
    parquet_schema: Arc<ParquetSchema>,
    memory_size: usize,
}

impl CachedParkayMetadata {
    fn from_file(file: &ParquetFile) -> Self {
        let metadata = Arc::clone(file.metadata_arc());
        let parquet_schema = Arc::clone(file.parquet_schema_arc());
        let bytes = metadata
            .memory_size()
            .saturating_add(parquet_schema.memory_size());
        let memory_size = usize::try_from(bytes).unwrap_or(usize::MAX);
        Self {
            metadata,
            parquet_schema,
            memory_size,
        }
    }
}

impl FileMetadata for CachedParkayMetadata {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn memory_size(&self) -> usize {
        self.memory_size
    }

    fn extra_info(&self) -> DFHashMap<String, String> {
        let mut info = DFHashMap::new();
        info.insert(
            "row_groups".to_owned(),
            self.metadata.row_group_count().to_string(),
        );
        info.insert("rows".to_owned(), self.metadata.row_count().to_string());
        info.insert(
            "columns".to_owned(),
            self.parquet_schema.column_count().to_string(),
        );
        info
    }
}

/// Opens a [`ParquetFile`] using `DataFusion`'s shared [`FileMetadataCache`] when present,
/// returning `(file, cache_hit)`.
pub(crate) async fn open_parquet_file_cached(
    reader: &mut ObjectStoreReader,
    meta: &ObjectMeta,
    options: &ArrowReaderOptions,
    cache: Option<&Arc<FileMetadataCache>>,
) -> Result<(ParquetFile, bool), ArrowError> {
    if let Some(cache) = cache
        && let Some(entry) = cache.get(&meta.location)
        && entry.is_valid_for(meta)
        && (entry.meta.e_tag.is_none() || meta.e_tag.is_none() || entry.meta.e_tag == meta.e_tag)
        && let Some(cached) = entry
            .file_metadata
            .as_any()
            .downcast_ref::<CachedParkayMetadata>()
    {
        let file = ParquetFile::from_parts(
            Arc::clone(&cached.metadata),
            Arc::clone(&cached.parquet_schema),
            options,
        )?;
        return Ok((file, true));
    }

    let file = ParquetFile::open_async(reader, options).await?;
    if let Some(cache) = cache {
        let cached = Arc::new(CachedParkayMetadata::from_file(&file));
        cache.put(
            &meta.location,
            CachedFileMetadataEntry::new(meta.clone(), cached),
        );
    }
    Ok((file, false))
}

/// [`FileFormatFactory`] creating [`ParkayFormat`] instances for SQL `CREATE EXTERNAL TABLE`
/// and `ListingTable` registration under the `"parquet"` extension.
#[derive(Debug, Default, Clone)]
pub struct ParkayFormatFactory {
    options: Option<ParkayOptions>,
    table_options: Option<TableParquetOptions>,
}

impl ParkayFormatFactory {
    /// Creates a new [`ParkayFormatFactory`] inheriting session `TableParquetOptions`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            options: None,
            table_options: None,
        }
    }

    /// Creates a new [`ParkayFormatFactory`] using `options` as the default base options.
    #[must_use]
    pub const fn new_with_options(options: ParkayOptions) -> Self {
        Self {
            options: Some(options),
            table_options: None,
        }
    }

    /// Creates a new [`ParkayFormatFactory`] with customized `DataFusion`
    /// [`TableParquetOptions`].
    #[must_use]
    pub const fn new_with_table_options(options: TableParquetOptions) -> Self {
        Self {
            options: None,
            table_options: Some(options),
        }
    }
}

impl FileFormatFactory for ParkayFormatFactory {
    fn create(
        &self,
        state: &dyn Session,
        format_options: &HashMap<String, String>,
    ) -> DFResult<Arc<dyn FileFormat>> {
        let parquet_options = match &self.table_options {
            None => {
                let mut table_options = state.default_table_options();
                for (k, v) in format_options {
                    if let Some(rem) = k.strip_prefix("format.") {
                        table_options.parquet.set(rem, v)?;
                    } else if k.starts_with("execution.") {
                        // Mirror `TableOptions::set`: ignore execution-scoped options here.
                    } else {
                        table_options.set(k, v)?;
                    }
                }
                table_options.parquet
            }
            Some(base) => {
                let mut parquet_options = base.clone();
                for (k, v) in format_options {
                    let key = k.strip_prefix("format.").unwrap_or(k);
                    parquet_options.set(key, v)?;
                }
                parquet_options
            }
        };
        let options = match &self.options {
            Some(base) => {
                let mut merged = base.clone();
                if !format_options.is_empty() {
                    merged = merged.with_table_parquet_options(&parquet_options);
                }
                merged
            }
            None => ParkayOptions::from_table_parquet_options(&parquet_options),
        };
        Ok(Arc::new(ParkayFormat::new().with_options(options)))
    }

    fn default(&self) -> Arc<dyn FileFormat> {
        let format = match (&self.options, &self.table_options) {
            (Some(opts), _) => ParkayFormat::new().with_options(opts.clone()),
            (None, Some(table_opts)) => ParkayFormat::new()
                .with_options(ParkayOptions::from_table_parquet_options(table_opts)),
            (None, None) => ParkayFormat::new(),
        };
        Arc::new(format)
    }
}

impl GetExt for ParkayFormatFactory {
    fn get_ext(&self) -> String {
        DEFAULT_PARQUET_EXTENSION[1..].to_owned()
    }
}

/// `DataFusion` [`FileFormat`] for reading Parquet files via Parkay.
#[derive(Debug, Clone)]
pub struct ParkayFormat {
    options: ParkayOptions,
}

impl Default for ParkayFormat {
    fn default() -> Self {
        Self::new()
    }
}

impl ParkayFormat {
    /// Creates a new [`ParkayFormat`] with default [`ParkayOptions`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            options: ParkayOptions::new(),
        }
    }

    /// Creates a new [`ParkayFormat`] configured from `DataFusion`'s [`TableParquetOptions`].
    #[must_use]
    pub fn from_table_parquet_options(options: &TableParquetOptions) -> Self {
        Self {
            options: ParkayOptions::from_table_parquet_options(options),
        }
    }

    /// Configures explicit [`ParkayOptions`].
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

/// Strips schema-level and field-level metadata while preserving Arrow extension type
/// metadata (`ARROW:extension:name` and `ARROW:extension:metadata`).
fn clear_non_extension_metadata(schema: &Schema) -> Schema {
    let fields: Fields = schema
        .fields()
        .iter()
        .map(|field| {
            let metadata: HashMap<String, String> = field
                .metadata()
                .iter()
                .filter(|(key, _)| {
                    key.as_str() == EXTENSION_TYPE_NAME_KEY
                        || key.as_str() == EXTENSION_TYPE_METADATA_KEY
                })
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            Arc::new(field.as_ref().clone().with_metadata(metadata))
        })
        .collect();
    Schema::new(fields)
}

#[async_trait]
impl FileFormat for ParkayFormat {
    fn get_ext(&self) -> String {
        DEFAULT_PARQUET_EXTENSION.to_owned()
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
        state: &dyn Session,
        store: &Arc<dyn ObjectStore>,
        objects: &[ObjectMeta],
    ) -> DFResult<SchemaRef> {
        if objects.is_empty() {
            return Ok(Arc::new(Schema::empty()));
        }

        let mut sorted: Vec<ObjectMeta> = objects.to_vec();
        sorted.sort_by(|a, b| a.location.cmp(&b.location));

        let concurrency = usize::from(state.config_options().execution.meta_fetch_concurrency);
        let reader_options = self.options.reader_options().clone();
        let file_metadata_cache = state.runtime_env().cache_manager.get_file_metadata_cache();

        let mut schemas: Vec<Schema> = stream::iter(sorted)
            .map(|object| {
                let store = Arc::clone(store);
                let reader_options = reader_options.clone();
                let cache = Arc::clone(&file_metadata_cache);
                async move {
                    let mut reader = ObjectStoreReader::from_meta(store, &object);
                    let (file, _) = open_parquet_file_cached(
                        &mut reader,
                        &object,
                        &reader_options,
                        Some(&cache),
                    )
                    .await
                    .map_err(parkay_err_to_df)?;
                    Ok::<Schema, DataFusionError>(file.arrow_schema().as_ref().clone())
                }
            })
            .buffered(concurrency)
            .try_collect()
            .await?;

        let mut seen = HashSet::new();
        for schema in &schemas {
            ensure_unique_field_names(schema, &mut seen)?;
        }

        reconcile_schemas_for_merge(&mut schemas);

        let merged = if self.options.skip_metadata() {
            Schema::try_merge(schemas.iter().map(clear_non_extension_metadata))?
        } else {
            Schema::try_merge(schemas)?
        };
        Ok(Arc::new(merged))
    }

    async fn infer_stats(
        &self,
        state: &dyn Session,
        store: &Arc<dyn ObjectStore>,
        table_schema: SchemaRef,
        object: &ObjectMeta,
    ) -> DFResult<Statistics> {
        let mut reader = ObjectStoreReader::from_meta(Arc::clone(store), object);
        let cache = state.runtime_env().cache_manager.get_file_metadata_cache();
        let (file, _) = open_parquet_file_cached(
            &mut reader,
            object,
            self.options.reader_options(),
            Some(&cache),
        )
        .await
        .map_err(parkay_err_to_df)?;
        Ok(statistics_from_parquet_file(&file, &table_schema))
    }

    async fn infer_ordering(
        &self,
        state: &dyn Session,
        store: &Arc<dyn ObjectStore>,
        table_schema: SchemaRef,
        object: &ObjectMeta,
    ) -> DFResult<Option<LexOrdering>> {
        let mut reader = ObjectStoreReader::from_meta(Arc::clone(store), object);
        let cache = state.runtime_env().cache_manager.get_file_metadata_cache();
        let (file, _) = open_parquet_file_cached(
            &mut reader,
            object,
            self.options.reader_options(),
            Some(&cache),
        )
        .await
        .map_err(parkay_err_to_df)?;
        Ok(ordering_from_parquet_file(&file, &table_schema))
    }

    async fn infer_stats_and_ordering(
        &self,
        state: &dyn Session,
        store: &Arc<dyn ObjectStore>,
        table_schema: SchemaRef,
        object: &ObjectMeta,
    ) -> DFResult<FileMeta> {
        let mut reader = ObjectStoreReader::from_meta(Arc::clone(store), object);
        let cache = state.runtime_env().cache_manager.get_file_metadata_cache();
        let (file, _) = open_parquet_file_cached(
            &mut reader,
            object,
            self.options.reader_options(),
            Some(&cache),
        )
        .await
        .map_err(parkay_err_to_df)?;
        let statistics = statistics_from_parquet_file(&file, &table_schema);
        let ordering = ordering_from_parquet_file(&file, &table_schema);
        Ok(FileMeta::new(statistics).with_ordering(ordering))
    }

    async fn create_physical_plan(
        &self,
        state: &dyn Session,
        conf: FileScanConfig,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        let file_metadata_cache = state.runtime_env().cache_manager.get_file_metadata_cache();
        let source = if let Some(existing) = conf.file_source().downcast_ref::<ParkaySource>() {
            let mut updated = existing.clone();
            if !updated.has_file_metadata_cache() {
                updated = updated.with_file_metadata_cache(file_metadata_cache);
            }
            updated
        } else {
            ParkaySource::new(conf.file_source().table_schema().clone())
                .with_options(self.options.clone())
                .with_file_metadata_cache(file_metadata_cache)
        };
        let conf = FileScanConfigBuilder::from(conf)
            .with_source(Arc::new(source))
            .build();
        Ok(DataSourceExec::from_data_source(conf))
    }

    fn file_source(&self, table_schema: TableSchema) -> Arc<dyn FileSource> {
        Arc::new(ParkaySource::new(table_schema).with_options(self.options.clone()))
    }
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
