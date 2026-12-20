//! `DataFusion` [`FileFormat`] implementation backed by Parkay.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use arrow_schema::{DataType, FieldRef, Schema, SchemaRef};
use async_trait::async_trait;
use datafusion_common::{DataFusionError, Result as DFResult, Statistics};
use datafusion_datasource::TableSchema;
use datafusion_datasource::file::FileSource;
use datafusion_datasource::file_compression_type::FileCompressionType;
use datafusion_datasource::file_format::{FileFormat, FileMeta, ensure_unique_field_names};
use datafusion_datasource::file_scan_config::{FileScanConfig, FileScanConfigBuilder};
use datafusion_datasource::source::DataSourceExec;
use datafusion_physical_expr::LexOrdering;
use datafusion_physical_plan::ExecutionPlan;
use datafusion_session::Session;
use futures_util::stream::{self, StreamExt, TryStreamExt};
use object_store::path::Path as ObjectPath;
use object_store::{ObjectMeta, ObjectStore};
use parkay_arrow::{ArrowReaderOptions, ParquetFile};

use crate::options::ParkayOptions;
use crate::reader::ObjectStoreReader;
use crate::source::{ParkaySource, parkay_err_to_df};
use crate::stats::{
    ordering_from_parquet_file, statistics_from_parquet_file, unwrap_dictionary_type,
};

/// Maximum number of opened [`ParquetFile`] handles cached per [`ParkayFormat`] /
/// [`ParkaySource`] instance to amortize footer I/O and Thrift decoding across
/// `infer_schema`, `infer_stats`, parallel byte-range partitions, and repeated queries.
const FILE_CACHE_MAX_ENTRIES: usize = 256;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct FileCacheKey {
    location: ObjectPath,
    size: u64,
    last_modified_nanos: i64,
    e_tag: Option<String>,
    materialize_dictionary: bool,
}

impl FileCacheKey {
    fn from_meta(meta: &ObjectMeta, materialize_dictionary: bool) -> Self {
        Self {
            location: meta.location.clone(),
            size: meta.size,
            last_modified_nanos: meta.last_modified.timestamp_nanos_opt().unwrap_or(0),
            e_tag: meta.e_tag.clone(),
            materialize_dictionary,
        }
    }
}

/// Bounded in-memory cache of opened [`ParquetFile`] handles shared across planning
/// (`infer_schema` / `infer_stats`) and parallel execution (`ParkayOpener::open`).
#[derive(Debug, Default)]
pub(crate) struct ParquetFileCache {
    entries: Mutex<HashMap<FileCacheKey, ParquetFile>>,
}

impl ParquetFileCache {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn get(
        &self,
        meta: &ObjectMeta,
        materialize_dictionary: bool,
    ) -> Option<ParquetFile> {
        let key = FileCacheKey::from_meta(meta, materialize_dictionary);
        self.entries.lock().ok()?.get(&key).cloned()
    }

    pub(crate) fn insert(
        &self,
        meta: &ObjectMeta,
        materialize_dictionary: bool,
        file: ParquetFile,
    ) {
        let Ok(mut guard) = self.entries.lock() else {
            return;
        };
        if guard.len() >= FILE_CACHE_MAX_ENTRIES {
            guard.clear();
        }
        guard.insert(FileCacheKey::from_meta(meta, materialize_dictionary), file);
    }

    pub(crate) async fn get_or_open(
        &self,
        reader: &mut ObjectStoreReader,
        meta: &ObjectMeta,
        options: &ArrowReaderOptions,
        materialize_dictionary: bool,
    ) -> Result<ParquetFile, parkay_arrow::ArrowError> {
        self.get_or_open_with_hit(reader, meta, options, materialize_dictionary)
            .await
            .map(|(file, _)| file)
    }

    pub(crate) async fn get_or_open_with_hit(
        &self,
        reader: &mut ObjectStoreReader,
        meta: &ObjectMeta,
        options: &ArrowReaderOptions,
        materialize_dictionary: bool,
    ) -> Result<(ParquetFile, bool), parkay_arrow::ArrowError> {
        if let Some(cached) = self.get(meta, materialize_dictionary) {
            return Ok((cached, true));
        }
        let file = ParquetFile::open_async(reader, options).await?;
        self.insert(meta, materialize_dictionary, file.clone());
        Ok((file, false))
    }
}

/// `DataFusion` [`FileFormat`] for reading Parquet files via Parkay.
#[derive(Debug, Clone)]
pub struct ParkayFormat {
    options: ParkayOptions,
    file_cache: Arc<ParquetFileCache>,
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
            file_cache: Arc::new(ParquetFileCache::new()),
        }
    }

    /// Creates a new [`ParkayFormat`] with explicit [`ParkayOptions`].
    #[must_use]
    pub fn with_options(mut self, options: ParkayOptions) -> Self {
        self.options = options;
        self.file_cache = Arc::new(ParquetFileCache::new());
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
        let file_cache = Arc::clone(&self.file_cache);

        let mut schemas: Vec<Schema> = stream::iter(sorted)
            .map(|object| {
                let store = Arc::clone(store);
                let reader_options = reader_options.clone();
                let file_cache = Arc::clone(&file_cache);
                async move {
                    let mut reader = ObjectStoreReader::from_meta(store, &object);
                    let file = file_cache
                        .get_or_open(&mut reader, &object, &reader_options, false)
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
        let file = self
            .file_cache
            .get_or_open(&mut reader, object, self.options.reader_options(), false)
            .await
            .map_err(parkay_err_to_df)?;
        Ok(statistics_from_parquet_file(&file, &table_schema))
    }

    async fn infer_ordering(
        &self,
        _state: &dyn Session,
        store: &Arc<dyn ObjectStore>,
        table_schema: SchemaRef,
        object: &ObjectMeta,
    ) -> DFResult<Option<LexOrdering>> {
        let mut reader = ObjectStoreReader::from_meta(Arc::clone(store), object);
        let file = self
            .file_cache
            .get_or_open(&mut reader, object, self.options.reader_options(), false)
            .await
            .map_err(parkay_err_to_df)?;
        Ok(ordering_from_parquet_file(&file, &table_schema))
    }

    async fn infer_stats_and_ordering(
        &self,
        _state: &dyn Session,
        store: &Arc<dyn ObjectStore>,
        table_schema: SchemaRef,
        object: &ObjectMeta,
    ) -> DFResult<FileMeta> {
        let mut reader = ObjectStoreReader::from_meta(Arc::clone(store), object);
        let file = self
            .file_cache
            .get_or_open(&mut reader, object, self.options.reader_options(), false)
            .await
            .map_err(parkay_err_to_df)?;
        let statistics = statistics_from_parquet_file(&file, &table_schema);
        let ordering = ordering_from_parquet_file(&file, &table_schema);
        Ok(FileMeta::new(statistics).with_ordering(ordering))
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
            .with_options(self.options.clone())
            .with_file_cache(Arc::clone(&self.file_cache));
        let conf = FileScanConfigBuilder::from(conf)
            .with_source(Arc::new(source))
            .build();
        Ok(DataSourceExec::from_data_source(conf))
    }

    fn file_source(&self, table_schema: TableSchema) -> Arc<dyn FileSource> {
        Arc::new(
            ParkaySource::new(table_schema)
                .with_options(self.options.clone())
                .with_file_cache(Arc::clone(&self.file_cache)),
        )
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
