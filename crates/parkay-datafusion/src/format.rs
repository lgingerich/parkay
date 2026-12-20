//! `DataFusion` [`FileFormat`] and [`FileFormatFactory`] implementations backed by Parkay.

use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use arrow_schema::extension::{EXTENSION_TYPE_METADATA_KEY, EXTENSION_TYPE_NAME_KEY};
use arrow_schema::{DataType, FieldRef, Fields, Schema, SchemaRef};
use async_trait::async_trait;
use datafusion_common::config::{ConfigField, TableParquetOptions};
use datafusion_common::{
    DEFAULT_PARQUET_EXTENSION, DataFusionError, GetExt, HashMap as DFHashMap, Result as DFResult,
    Statistics,
};
use datafusion_common_runtime::SpawnedTask;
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
use object_store::path::Path as ObjectPath;
use object_store::{ObjectMeta, ObjectStore};
use parkay::metadata::{Metadata, Schema as ParquetSchema};
use parkay_arrow::{ArrowError, ArrowReaderOptions, AsyncFileReader, ParquetFile};

use crate::options::ParkayOptions;
use crate::reader::ObjectStoreReader;
#[cfg(feature = "encryption")]
use crate::reader::ParkayEncryptionFactory;
use crate::source::{ParkaySource, parkay_err_to_df};
use crate::stats::{
    ordering_from_parquet_file, statistics_from_parquet_file, unwrap_dictionary_type,
};

#[derive(Debug, Clone)]
struct CachedFileMeta {
    table_schema: SchemaRef,
    statistics: Statistics,
    ordering: Option<LexOrdering>,
}

/// Parkay Parquet footer + schema entry stored inside `DataFusion`'s shared
/// [`FileMetadataCache`].
///
/// Caching the parsed `(Metadata, ParquetSchema)` rather than a query-specific
/// [`ArrowSchemaPlan`](parkay_arrow::ArrowSchemaPlan) lets queries with different
/// `ArrowReaderOptions` (such as `force_view_types`, `binary_as_string`, `int96_timezone`,
/// or `with_schema`) share the same cached footer with zero I/O or Thrift re-parsing.
///
/// Also caches the derived `(Statistics, Option<LexOrdering>)` for the latest
/// `table_schema` so repeated planning calls (e.g. metadata-only `COUNT(*)` / `MIN`/`MAX`
/// on wide tables) return in O(1) without re-extracting Thrift column-chunk statistics.
#[derive(Debug)]
pub(crate) struct CachedParkayMetadata {
    metadata: Arc<Metadata>,
    parquet_schema: Arc<ParquetSchema>,
    memory_size: usize,
    cached_meta: Mutex<Option<CachedFileMeta>>,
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
            cached_meta: Mutex::new(None),
        }
    }

    fn get_cached_meta(
        &self,
        table_schema: &SchemaRef,
    ) -> Option<(Statistics, Option<LexOrdering>)> {
        let guard = self.cached_meta.lock().ok()?;
        let entry = guard.as_ref()?;
        if Arc::ptr_eq(&entry.table_schema, table_schema) || entry.table_schema == *table_schema {
            Some((entry.statistics.clone(), entry.ordering.clone()))
        } else {
            None
        }
    }

    fn set_cached_meta(
        &self,
        table_schema: SchemaRef,
        statistics: Statistics,
        ordering: Option<LexOrdering>,
    ) {
        if let Ok(mut guard) = self.cached_meta.lock() {
            *guard = Some(CachedFileMeta {
                table_schema,
                statistics,
                ordering,
            });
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

/// Looks up a valid [`CachedParkayMetadata`] entry's cached `(Statistics, LexOrdering)`
/// in `cache` without performing I/O.
fn try_get_cached_meta_entry(
    meta: &ObjectMeta,
    cache: &Arc<FileMetadataCache>,
    table_schema: &SchemaRef,
) -> Option<(Statistics, Option<LexOrdering>)> {
    let entry = cache.get(&meta.location)?;
    if !entry.is_valid_for(meta) {
        return None;
    }
    if !(entry.meta.e_tag.is_none() || meta.e_tag.is_none() || entry.meta.e_tag == meta.e_tag) {
        return None;
    }
    let cached = entry
        .file_metadata
        .as_any()
        .downcast_ref::<CachedParkayMetadata>()?;
    cached.get_cached_meta(table_schema)
}

fn store_cached_file_meta(
    meta: &ObjectMeta,
    cache: &Arc<FileMetadataCache>,
    table_schema: SchemaRef,
    statistics: Statistics,
    ordering: Option<LexOrdering>,
) {
    if let Some(entry) = cache.get(&meta.location)
        && entry.is_valid_for(meta)
        && (entry.meta.e_tag.is_none() || meta.e_tag.is_none() || entry.meta.e_tag == meta.e_tag)
        && let Some(cached) = entry
            .file_metadata
            .as_any()
            .downcast_ref::<CachedParkayMetadata>()
    {
        cached.set_cached_meta(table_schema, statistics, ordering);
    }
}

/// Looks up `meta` in `DataFusion`'s shared [`FileMetadataCache`] without performing any I/O.
pub(crate) fn try_get_cached_parquet_file(
    meta: &ObjectMeta,
    options: &ArrowReaderOptions,
    cache: Option<&Arc<FileMetadataCache>>,
) -> Result<Option<ParquetFile>, ArrowError> {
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
        return Ok(Some(file));
    }
    Ok(None)
}

/// Opens a [`ParquetFile`] using `DataFusion`'s shared [`FileMetadataCache`] when present,
/// returning `(file, cache_hit)`.
pub(crate) async fn open_parquet_file_cached<R: AsyncFileReader>(
    reader: &mut R,
    meta: &ObjectMeta,
    options: &ArrowReaderOptions,
    cache: Option<&Arc<FileMetadataCache>>,
) -> Result<(ParquetFile, bool), ArrowError> {
    if let Some(file) = try_get_cached_parquet_file(meta, options, cache)? {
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
    #[cfg(feature = "encryption")]
    encryption_factory: Option<Arc<dyn ParkayEncryptionFactory>>,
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
            #[cfg(feature = "encryption")]
            encryption_factory: None,
        }
    }

    /// Creates a new [`ParkayFormat`] configured from `DataFusion`'s [`TableParquetOptions`].
    #[must_use]
    pub fn from_table_parquet_options(options: &TableParquetOptions) -> Self {
        Self {
            options: ParkayOptions::from_table_parquet_options(options),
            #[cfg(feature = "encryption")]
            encryption_factory: None,
        }
    }

    /// Configures explicit [`ParkayOptions`].
    #[must_use]
    pub fn with_options(mut self, options: ParkayOptions) -> Self {
        self.options = options;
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

    /// The configured [`ParkayOptions`].
    #[must_use]
    pub const fn options(&self) -> &ParkayOptions {
        &self.options
    }

    #[cfg(feature = "encryption")]
    async fn reader_options_for_file(&self, location: &ObjectPath) -> DFResult<ArrowReaderOptions> {
        let mut opts = self.options.reader_options().clone();
        if let Some(factory) = &self.encryption_factory
            && let Some(props) = factory.get_file_decryption_properties(location).await?
        {
            opts = opts.with_decryption_properties(props);
        }
        Ok(opts)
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

        let concurrency = usize::from(state.config_options().execution.meta_fetch_concurrency);
        let reader_options = self.options.reader_options().clone();
        let file_metadata_cache = state.runtime_env().cache_manager.get_file_metadata_cache();
        #[cfg(feature = "encryption")]
        let encryption_factory = self.encryption_factory.clone();

        let mut located_schemas: Vec<(ObjectPath, Schema)> = stream::iter(objects.iter().cloned())
            .map(|object| {
                let store = Arc::clone(store);
                let reader_options = reader_options.clone();
                let cache = Arc::clone(&file_metadata_cache);
                #[cfg(feature = "encryption")]
                let encryption_factory = encryption_factory.clone();
                async move {
                    #[cfg(feature = "encryption")]
                    let reader_options = if let Some(factory) = &encryption_factory
                        && let Some(props) = factory
                            .get_file_decryption_properties(&object.location)
                            .await?
                    {
                        reader_options.with_decryption_properties(props)
                    } else {
                        reader_options
                    };
                    let mut reader = ObjectStoreReader::from_meta(store, &object);
                    let (file, _) = open_parquet_file_cached(
                        &mut reader,
                        &object,
                        &reader_options,
                        Some(&cache),
                    )
                    .await
                    .map_err(parkay_err_to_df)?;
                    Ok::<(ObjectPath, Schema), DataFusionError>((
                        object.location,
                        file.arrow_schema().as_ref().clone(),
                    ))
                }
            })
            .buffer_unordered(concurrency)
            .try_collect()
            .await?;

        // Sort deterministically by object path so merged field order never depends on
        // unordered network/filesystem completion order.
        located_schemas.sort_unstable_by(|(a, _), (b, _)| a.cmp(b));

        let mut seen = HashSet::new();
        for (location, schema) in &located_schemas {
            ensure_unique_field_names(schema, &mut seen).map_err(|err| {
                DataFusionError::Context(
                    format!("Error when processing Parquet file {location}"),
                    Box::new(err),
                )
            })?;
        }
        drop(seen);

        let mut schemas: Vec<Schema> = located_schemas
            .into_iter()
            .map(|(_, schema)| schema)
            .collect();
        reconcile_dictionary_schemas(&mut schemas);

        let source_schemas = schemas.clone();
        let merged = if self.options.skip_metadata() {
            Schema::try_merge(schemas.iter().map(clear_non_extension_metadata))?
        } else {
            Schema::try_merge(schemas)?
        };
        let widened = mark_partially_present_fields_nullable(merged, &source_schemas);
        Ok(Arc::new(widened))
    }

    async fn infer_stats(
        &self,
        state: &dyn Session,
        store: &Arc<dyn ObjectStore>,
        table_schema: SchemaRef,
        object: &ObjectMeta,
    ) -> DFResult<Statistics> {
        let cache = state.runtime_env().cache_manager.get_file_metadata_cache();
        if let Some((statistics, _)) = try_get_cached_meta_entry(object, &cache, &table_schema) {
            return Ok(statistics);
        }
        let mut reader = ObjectStoreReader::from_meta(Arc::clone(store), object);
        #[cfg(feature = "encryption")]
        let reader_options = self.reader_options_for_file(&object.location).await?;
        #[cfg(not(feature = "encryption"))]
        let reader_options = self.options.reader_options().clone();
        let (file, _) =
            open_parquet_file_cached(&mut reader, object, &reader_options, Some(&cache))
                .await
                .map_err(parkay_err_to_df)?;
        let statistics = statistics_from_parquet_file(&file, &table_schema);
        let ordering = ordering_from_parquet_file(&file, &table_schema);
        store_cached_file_meta(object, &cache, table_schema, statistics.clone(), ordering);
        Ok(statistics)
    }

    async fn infer_ordering(
        &self,
        state: &dyn Session,
        store: &Arc<dyn ObjectStore>,
        table_schema: SchemaRef,
        object: &ObjectMeta,
    ) -> DFResult<Option<LexOrdering>> {
        let cache = state.runtime_env().cache_manager.get_file_metadata_cache();
        if let Some((_, ordering)) = try_get_cached_meta_entry(object, &cache, &table_schema) {
            return Ok(ordering);
        }
        let mut reader = ObjectStoreReader::from_meta(Arc::clone(store), object);
        #[cfg(feature = "encryption")]
        let reader_options = self.reader_options_for_file(&object.location).await?;
        #[cfg(not(feature = "encryption"))]
        let reader_options = self.options.reader_options().clone();
        let (file, _) =
            open_parquet_file_cached(&mut reader, object, &reader_options, Some(&cache))
                .await
                .map_err(parkay_err_to_df)?;
        let statistics = statistics_from_parquet_file(&file, &table_schema);
        let ordering = ordering_from_parquet_file(&file, &table_schema);
        store_cached_file_meta(object, &cache, table_schema, statistics, ordering.clone());
        Ok(ordering)
    }

    async fn infer_stats_and_ordering(
        &self,
        state: &dyn Session,
        store: &Arc<dyn ObjectStore>,
        table_schema: SchemaRef,
        object: &ObjectMeta,
    ) -> DFResult<FileMeta> {
        let cache = state.runtime_env().cache_manager.get_file_metadata_cache();
        if let Some((statistics, ordering)) =
            try_get_cached_meta_entry(object, &cache, &table_schema)
        {
            return Ok(FileMeta::new(statistics).with_ordering(ordering));
        }

        let store = Arc::clone(store);
        let object = object.clone();
        #[cfg(feature = "encryption")]
        let reader_options = self.reader_options_for_file(&object.location).await?;
        #[cfg(not(feature = "encryption"))]
        let reader_options = self.options.reader_options().clone();

        // Offload CPU-bound footer decoding and statistics conversion onto the tokio worker
        // pool when running on a multi-threaded runtime so multi-file planning scales across
        // cores rather than serializing on the planner task.
        let fetch = async move {
            let mut reader = ObjectStoreReader::from_meta(store, &object);
            let (file, _) =
                open_parquet_file_cached(&mut reader, &object, &reader_options, Some(&cache))
                    .await
                    .map_err(parkay_err_to_df)?;
            let statistics = statistics_from_parquet_file(&file, &table_schema);
            let ordering = ordering_from_parquet_file(&file, &table_schema);
            store_cached_file_meta(
                &object,
                &cache,
                table_schema,
                statistics.clone(),
                ordering.clone(),
            );
            Ok(FileMeta::new(statistics).with_ordering(ordering))
        };

        match tokio::runtime::Handle::try_current() {
            Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
                SpawnedTask::spawn(fetch)
                    .join_unwind()
                    .await
                    .map_err(|err| DataFusionError::ExecutionJoin(Box::new(err)))?
            }
            _ => fetch.await,
        }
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
            #[cfg(feature = "encryption")]
            if !updated.has_encryption_factory()
                && let Some(factory) = &self.encryption_factory
            {
                updated = updated.with_encryption_factory(Arc::clone(factory));
            }
            updated
        } else {
            let source = ParkaySource::new(conf.file_source().table_schema().clone())
                .with_options(self.options.clone())
                .with_file_metadata_cache(file_metadata_cache);
            #[cfg(feature = "encryption")]
            let source = if let Some(factory) = &self.encryption_factory {
                source.with_encryption_factory(Arc::clone(factory))
            } else {
                source
            };
            source
        };
        let conf = FileScanConfigBuilder::from(conf)
            .with_source(Arc::new(source))
            .build();
        Ok(DataSourceExec::from_data_source(conf))
    }

    fn file_source(&self, table_schema: TableSchema) -> Arc<dyn FileSource> {
        let source = ParkaySource::new(table_schema).with_options(self.options.clone());
        #[cfg(feature = "encryption")]
        let source = if let Some(factory) = &self.encryption_factory {
            source.with_encryption_factory(Arc::clone(factory))
        } else {
            source
        };
        Arc::new(source)
    }
}

/// Maximum nested Arrow schema depth traversed during recursive nullability widening.
const SCHEMA_WIDEN_DEPTH_MAX: u16 = 256;

struct DictFieldSummary {
    all_dictionary: bool,
    common_key: Option<DataType>,
    first_type: DataType,
    exact_match: bool,
    unwrapped_value_type: DataType,
    unwrapped_match: bool,
}

/// Returns the smallest Arrow dictionary index type that can represent both `a` and `b`.
fn widen_dictionary_key(a: &DataType, b: &DataType) -> Option<DataType> {
    if a == b {
        return Some(a.clone());
    }
    let rank = |dt: &DataType| -> Option<(bool, u8)> {
        match dt {
            DataType::Int8 => Some((true, 8)),
            DataType::Int16 => Some((true, 16)),
            DataType::Int32 => Some((true, 32)),
            DataType::Int64 => Some((true, 64)),
            DataType::UInt8 => Some((false, 8)),
            DataType::UInt16 => Some((false, 16)),
            DataType::UInt32 => Some((false, 32)),
            DataType::UInt64 => Some((false, 64)),
            _ => None,
        }
    };
    let (a_signed, a_bits) = rank(a)?;
    let (b_signed, b_bits) = rank(b)?;
    if a_signed == b_signed {
        let bits = a_bits.max(b_bits);
        return Some(match (a_signed, bits) {
            (true, 8) => DataType::Int8,
            (true, 16) => DataType::Int16,
            (true, 32) => DataType::Int32,
            (true, 64) => DataType::Int64,
            (false, 8) => DataType::UInt8,
            (false, 16) => DataType::UInt16,
            (false, 32) => DataType::UInt32,
            _ => DataType::UInt64,
        });
    }
    let (signed_bits, unsigned_bits) = if a_signed {
        (a_bits, b_bits)
    } else {
        (b_bits, a_bits)
    };
    if signed_bits > unsigned_bits {
        return Some(match signed_bits {
            16 => DataType::Int16,
            32 => DataType::Int32,
            _ => DataType::Int64,
        });
    }
    Some(match unsigned_bits {
        8 => DataType::Int16,
        16 => DataType::Int32,
        32 => DataType::Int64,
        _ => DataType::UInt64,
    })
}

/// Reconciles per-file dictionary types before [`Schema::try_merge`]:
///
/// - When every file carrying a column uses `DataType::Dictionary(k_i, v)` with the same
///   value type `v` but differing key widths, widens all occurrences to the smallest common
///   dictionary key type.
/// - When some files use `Dictionary(_, v)` and others use plain `v`, unwraps the
///   dictionary to `v` so `Schema::try_merge` succeeds without re-encoding plain files.
fn reconcile_dictionary_schemas(schemas: &mut [Schema]) {
    if schemas.len() <= 1 {
        return;
    }

    let mut summaries: HashMap<String, DictFieldSummary> = HashMap::new();
    for schema in schemas.iter() {
        for field in schema.fields() {
            let dt = field.data_type();
            let unwrapped = unwrap_dictionary_type(dt);
            let dict_key = match dt {
                DataType::Dictionary(k, _) => Some(k.as_ref()),
                _ => None,
            };
            summaries
                .entry(field.name().clone())
                .and_modify(|summary| {
                    if summary.first_type != *dt {
                        summary.exact_match = false;
                    }
                    if summary.unwrapped_value_type != *unwrapped {
                        summary.unwrapped_match = false;
                    }
                    if let (true, Some(cur_key), Some(next_key)) =
                        (summary.all_dictionary, &summary.common_key, dict_key)
                    {
                        summary.common_key = widen_dictionary_key(cur_key, next_key);
                        if summary.common_key.is_none() {
                            summary.all_dictionary = false;
                        }
                    } else {
                        summary.all_dictionary = false;
                        summary.common_key = None;
                    }
                })
                .or_insert_with(|| DictFieldSummary {
                    all_dictionary: dict_key.is_some(),
                    common_key: dict_key.cloned(),
                    first_type: dt.clone(),
                    exact_match: true,
                    unwrapped_value_type: unwrapped.clone(),
                    unwrapped_match: true,
                });
        }
    }

    for schema in schemas.iter_mut() {
        let mut changed = false;
        let new_fields: Vec<FieldRef> = schema
            .fields()
            .iter()
            .map(|field| {
                let Some(summary) = summaries.get(field.name()) else {
                    return Arc::clone(field);
                };
                if summary.exact_match || !summary.unwrapped_match {
                    return Arc::clone(field);
                }
                let target_type = if summary.all_dictionary
                    && let Some(ref key_type) = summary.common_key
                {
                    DataType::Dictionary(
                        Box::new(key_type.clone()),
                        Box::new(summary.unwrapped_value_type.clone()),
                    )
                } else {
                    summary.unwrapped_value_type.clone()
                };
                if *field.data_type() == target_type {
                    return Arc::clone(field);
                }
                changed = true;
                Arc::new(field.as_ref().clone().with_data_type(target_type))
            })
            .collect();

        if changed {
            *schema = Schema::new_with_metadata(new_fields, schema.metadata().clone());
        }
    }
}

/// Recursively widens top-level and nested (`Struct`, `List`, `LargeList`) fields that are
/// absent from one or more source schemas to `nullable = true`.
///
/// An absent parent struct produces a null parent rather than null values for every required
/// child, so child fields are compared only across files where their parent struct exists.
fn mark_partially_present_fields_nullable(schema: Schema, sources: &[Schema]) -> Schema {
    if sources.len() <= 1
        || sources[1..]
            .iter()
            .all(|source| source.fields() == sources[0].fields())
    {
        return schema;
    }
    let source_fields: Vec<&Fields> = sources.iter().map(Schema::fields).collect();
    let fields = widen_fields(schema.fields(), &source_fields, 0);
    Schema::new_with_metadata(fields, schema.metadata().clone())
}

fn widen_fields(fields: &Fields, sources: &[&Fields], depth: u16) -> Fields {
    if depth >= SCHEMA_WIDEN_DEPTH_MAX {
        return fields.clone();
    }
    if !sources.is_empty()
        && fields == sources[0]
        && sources[1..].iter().all(|source| *source == sources[0])
    {
        return fields.clone();
    }

    let mut present: HashMap<&str, Vec<&FieldRef>> = HashMap::new();
    for source in sources {
        for field in *source {
            present
                .entry(field.name().as_str())
                .or_default()
                .push(field);
        }
    }
    fields
        .iter()
        .map(|field| {
            let occurrences = present
                .get(field.name().as_str())
                .map_or(&[][..], Vec::as_slice);
            let missing = occurrences.is_empty() || occurrences.len() < sources.len();
            widen_field(field, occurrences, missing, depth)
        })
        .collect()
}

fn widen_field(field: &FieldRef, sources: &[&FieldRef], missing: bool, depth: u16) -> FieldRef {
    let source_types: Vec<&DataType> = sources.iter().map(|f| f.data_type()).collect();
    let data_type = widen_nested_type(field.data_type(), &source_types, depth);
    let nullable = field.is_nullable() || missing;
    if &data_type == field.data_type() && nullable == field.is_nullable() {
        Arc::clone(field)
    } else {
        Arc::new(
            field
                .as_ref()
                .clone()
                .with_data_type(data_type)
                .with_nullable(nullable),
        )
    }
}

fn widen_nested_type(data_type: &DataType, sources: &[&DataType], depth: u16) -> DataType {
    if depth >= SCHEMA_WIDEN_DEPTH_MAX {
        return data_type.clone();
    }
    match data_type {
        DataType::Struct(fields) => {
            let child_sources: Vec<&Fields> = sources
                .iter()
                .filter_map(|dt| match dt {
                    DataType::Struct(child) => Some(child),
                    _ => None,
                })
                .collect();
            DataType::Struct(widen_fields(fields, &child_sources, depth + 1))
        }
        DataType::List(field) | DataType::LargeList(field) => {
            let elem_sources: Vec<&FieldRef> = sources
                .iter()
                .filter_map(|dt| match dt {
                    DataType::List(child) | DataType::LargeList(child) => Some(child),
                    _ => None,
                })
                .collect();
            let widened = widen_field(field, &elem_sources, false, depth + 1);
            if matches!(data_type, DataType::List(_)) {
                DataType::List(widened)
            } else {
                DataType::LargeList(widened)
            }
        }
        _ => data_type.clone(),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_schema::{DataType, Field, Fields, Schema};

    use super::{mark_partially_present_fields_nullable, reconcile_dictionary_schemas};

    #[test]
    fn recursive_nested_schema_widening_marks_partially_present_struct_and_list_fields() {
        let s1 = Schema::new(vec![
            Field::new(
                "user",
                DataType::Struct(Fields::from(vec![
                    Field::new("id", DataType::Int64, false),
                    Field::new("email", DataType::Utf8, false),
                ])),
                false,
            ),
            Field::new(
                "items",
                DataType::List(Arc::new(Field::new(
                    "item",
                    DataType::Struct(Fields::from(vec![Field::new("sku", DataType::Utf8, false)])),
                    false,
                ))),
                false,
            ),
        ]);
        let s2 = Schema::new(vec![
            Field::new(
                "user",
                DataType::Struct(Fields::from(vec![
                    Field::new("id", DataType::Int64, false),
                    Field::new("phone", DataType::Utf8, false),
                ])),
                false,
            ),
            Field::new(
                "items",
                DataType::List(Arc::new(Field::new(
                    "item",
                    DataType::Struct(Fields::from(vec![
                        Field::new("sku", DataType::Utf8, false),
                        Field::new("qty", DataType::Int32, false),
                    ])),
                    false,
                ))),
                false,
            ),
            Field::new(
                "extra_parent",
                DataType::Struct(Fields::from(vec![Field::new(
                    "required_child",
                    DataType::Int32,
                    false,
                )])),
                false,
            ),
        ]);

        let sources = vec![s1.clone(), s2.clone()];
        let merged = Schema::try_merge(vec![s1, s2]).expect("merge nested schemas");
        let widened = mark_partially_present_fields_nullable(merged, &sources);

        // `user.id` is present in both files -> stays non-null; `email` and `phone` are each
        // present in only one file -> marked nullable.
        let DataType::Struct(user_fields) = widened.field_with_name("user").unwrap().data_type()
        else {
            panic!("expected struct user");
        };
        assert!(!user_fields.find("id").unwrap().1.is_nullable());
        assert!(user_fields.find("email").unwrap().1.is_nullable());
        assert!(user_fields.find("phone").unwrap().1.is_nullable());

        // `items[].sku` is present in both -> non-null; `items[].qty` is missing in s1 -> nullable.
        let DataType::List(item_field) = widened.field_with_name("items").unwrap().data_type()
        else {
            panic!("expected list items");
        };
        let DataType::Struct(item_fields) = item_field.data_type() else {
            panic!("expected struct list element");
        };
        assert!(!item_fields.find("sku").unwrap().1.is_nullable());
        assert!(item_fields.find("qty").unwrap().1.is_nullable());

        // Absent parent struct becomes nullable, while its child (present in every file where
        // the parent exists) stays non-null!
        let extra = widened.field_with_name("extra_parent").unwrap();
        assert!(extra.is_nullable());
        let DataType::Struct(extra_fields) = extra.data_type() else {
            panic!("expected struct extra_parent");
        };
        assert!(!extra_fields.find("required_child").unwrap().1.is_nullable());
    }

    #[test]
    fn reconcile_dictionary_schemas_widens_keys_and_unwraps_mixed_plain() {
        let mut schemas = vec![
            Schema::new(vec![
                Field::new(
                    "k",
                    DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
                    false,
                ),
                Field::new(
                    "m",
                    DataType::Dictionary(Box::new(DataType::Int16), Box::new(DataType::Utf8)),
                    false,
                ),
            ]),
            Schema::new(vec![
                Field::new(
                    "k",
                    DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                    false,
                ),
                Field::new("m", DataType::Utf8, false),
            ]),
        ];

        reconcile_dictionary_schemas(&mut schemas);
        let merged = Schema::try_merge(schemas).expect("merge reconciled schemas");
        assert_eq!(
            merged.field_with_name("k").unwrap().data_type(),
            &DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8))
        );
        assert_eq!(
            merged.field_with_name("m").unwrap().data_type(),
            &DataType::Utf8
        );
    }

    #[test]
    fn cached_parkay_metadata_caches_stats_per_schema() {
        use parkay_arrow::{ArrowReaderOptions, ParquetFile};

        use super::CachedParkayMetadata;
        use crate::stats::statistics_from_parquet_file;

        let schema_a = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let schema_b = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("extra", DataType::Int64, true),
        ]));
        let batch = arrow_array::RecordBatch::try_new(
            Arc::clone(&schema_a),
            vec![Arc::new(arrow_array::Int64Array::from(vec![1_i64, 2, 3]))],
        )
        .unwrap();
        let mut buf = Vec::new();
        {
            let mut writer =
                parquet::arrow::ArrowWriter::try_new(&mut buf, Arc::clone(&schema_a), None)
                    .unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
        }
        let file = ParquetFile::open(&bytes::Bytes::from(buf), &ArrowReaderOptions::new()).unwrap();
        let cached = CachedParkayMetadata::from_file(&file);
        assert!(cached.get_cached_meta(&schema_a).is_none());

        let stats_a = statistics_from_parquet_file(&file, &schema_a);
        cached.set_cached_meta(Arc::clone(&schema_a), stats_a.clone(), None);
        let (hit_stats, hit_ord) = cached.get_cached_meta(&schema_a).expect("cache hit");
        assert_eq!(hit_stats, stats_a);
        assert!(hit_ord.is_none());
        // Different schema misses cleanly rather than returning stale column statistics.
        assert!(cached.get_cached_meta(&schema_b).is_none());
    }
}
