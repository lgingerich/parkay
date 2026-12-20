//! Shared `DataFusion` [`FileMetadataCache`] integration for cached Parquet footers and
//! derived per-file statistics/orderings.

use std::any::Any;
use std::sync::{Arc, Mutex};

use arrow_schema::SchemaRef;
use datafusion_common::{HashMap as DFHashMap, Statistics};
use datafusion_execution::cache::cache_manager::{
    CachedFileMetadataEntry, FileMetadata, FileMetadataCache,
};
use datafusion_physical_expr::LexOrdering;
use object_store::ObjectMeta;
use parkay::read::metadata::Metadata;
use parkay::schema::Schema as ParquetSchema;
use parkay_arrow::{ArrowError, ArrowReaderOptions, AsyncFileReader, ParquetFile};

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

/// Looks up a valid [`CachedParkayMetadata`] entry in `cache` without performing I/O.
pub(crate) fn try_get_cached_meta_entry(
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

/// Stores derived file statistics and ordering in the cached entry for `meta`.
pub(crate) fn store_cached_file_meta(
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_schema::{DataType, Field, Schema};
    use parkay_arrow::{ArrowReaderOptions, ParquetFile};

    use super::CachedParkayMetadata;
    use crate::read::stats::statistics_from_parquet_file;

    #[test]
    fn cached_parkay_metadata_caches_stats_per_schema() {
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
