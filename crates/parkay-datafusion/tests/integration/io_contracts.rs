//! Deterministic I/O, caching, and metadata-cost contract tests using a recording
//! [`ObjectStore`] spy.
//!
//! These tests assert exact structural I/O properties (projection skipping, row-group
//! pruning, page-index pruning, zero-column `COUNT(*)`, footer request counts, cache
//! coalescing) without wall-clock flakiness.

use std::fmt;
use std::fs::File;
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use async_trait::async_trait;
use bytes::Bytes;
use datafusion::datasource::object_store::ObjectStoreUrl;
use datafusion::error::{DataFusionError, Result as DFResult};
use datafusion::prelude::SessionContext;
use futures_util::stream::BoxStream;
use object_store::local::LocalFileSystem;
use object_store::path::Path as ObjectPath;
use object_store::{
    CopyOptions, GetOptions, GetRange, GetResult, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore, PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions,
    Result as StoreResult,
};
use parkay_datafusion::{ParkayOptions, ParkayTable};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};
use tempfile::TempDir;

/// Snapshot of I/O activity recorded by [`SpyObjectStore`].
#[derive(Clone, Debug, Default)]
pub(crate) struct IoStats {
    pub get_opts_calls: usize,
    pub get_ranges_calls: usize,
    pub total_bytes_fetched: u64,
    pub ranges: Vec<Range<u64>>,
    pub max_in_flight: usize,
}

impl IoStats {
    pub(crate) fn total_read_calls(&self) -> usize {
        self.get_opts_calls + self.get_ranges_calls
    }
}

/// [`ObjectStore`] wrapper that forwards every call to an inner store while recording exact
/// byte ranges, request counts, bytes transferred, and peak concurrency.
#[derive(Debug)]
pub(crate) struct SpyObjectStore {
    inner: Arc<dyn ObjectStore>,
    stats: Mutex<IoStats>,
    in_flight: AtomicUsize,
}

impl fmt::Display for SpyObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SpyObjectStore({})", self.inner)
    }
}

impl SpyObjectStore {
    pub(crate) fn new(inner: Arc<dyn ObjectStore>) -> Self {
        Self {
            inner,
            stats: Mutex::new(IoStats::default()),
            in_flight: AtomicUsize::new(0),
        }
    }

    pub(crate) fn snapshot(&self) -> IoStats {
        self.stats
            .lock()
            .map_or_else(|_| IoStats::default(), |guard| guard.clone())
    }

    pub(crate) fn reset(&self) {
        if let Ok(mut guard) = self.stats.lock() {
            *guard = IoStats::default();
        }
    }

    fn enter_request(&self) -> usize {
        let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        if let Ok(mut guard) = self.stats.lock() {
            guard.max_in_flight = guard.max_in_flight.max(now);
        }
        now
    }

    fn exit_request(&self) {
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

#[async_trait]
impl ObjectStore for SpyObjectStore {
    async fn put_opts(
        &self,
        location: &ObjectPath,
        payload: PutPayload,
        opts: PutOptions,
    ) -> StoreResult<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &ObjectPath,
        opts: PutMultipartOptions,
    ) -> StoreResult<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(&self, location: &ObjectPath, options: GetOptions) -> StoreResult<GetResult> {
        let is_head = options.head;
        let requested_range = options.range.clone();
        self.enter_request();
        let result = self.inner.get_opts(location, options).await;
        self.exit_request();

        if let Ok(ref res) = result
            && !is_head
        {
            let range = res.range.clone();
            let bytes = match requested_range {
                Some(GetRange::Bounded(r)) => r.end.saturating_sub(r.start),
                _ => range.end.saturating_sub(range.start),
            };
            if let Ok(mut guard) = self.stats.lock() {
                guard.get_opts_calls += 1;
                guard.total_bytes_fetched += bytes;
                guard.ranges.push(range);
            }
        }
        result
    }

    async fn get_ranges(
        &self,
        location: &ObjectPath,
        ranges: &[Range<u64>],
    ) -> StoreResult<Vec<Bytes>> {
        self.enter_request();
        let result = self.inner.get_ranges(location, ranges).await;
        self.exit_request();

        if result.is_ok()
            && let Ok(mut guard) = self.stats.lock()
        {
            guard.get_ranges_calls += 1;
            for range in ranges {
                guard.total_bytes_fetched += range.end.saturating_sub(range.start);
                guard.ranges.push(range.clone());
            }
        }
        result
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, StoreResult<ObjectPath>>,
    ) -> BoxStream<'static, StoreResult<ObjectPath>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&ObjectPath>) -> BoxStream<'static, StoreResult<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&ObjectPath>,
        offset: &ObjectPath,
    ) -> BoxStream<'static, StoreResult<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(&self, prefix: Option<&ObjectPath>) -> StoreResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &ObjectPath,
        to: &ObjectPath,
        options: CopyOptions,
    ) -> StoreResult<()> {
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(
        &self,
        from: &ObjectPath,
        to: &ObjectPath,
        options: RenameOptions,
    ) -> StoreResult<()> {
        self.inner.rename_opts(from, to, options).await
    }
}

fn write_parquet(path: &Path, batch: &RecordBatch, props: WriterProperties) -> DFResult<u64> {
    let file = File::create(path)?;
    let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(props))
        .map_err(|err| DataFusionError::External(Box::new(err)))?;
    writer
        .write(batch)
        .map_err(|err| DataFusionError::External(Box::new(err)))?;
    writer
        .close()
        .map_err(|err| DataFusionError::External(Box::new(err)))?;
    let file_size = std::fs::metadata(path)?.len();
    Ok(file_size)
}

async fn register_spy_table(
    dir: &Path,
    file_name: &str,
    options: ParkayOptions,
) -> DFResult<(SessionContext, Arc<SpyObjectStore>)> {
    let local = LocalFileSystem::new_with_prefix(dir)
        .map_err(|err| DataFusionError::External(Box::new(err)))?;
    let spy = Arc::new(SpyObjectStore::new(Arc::new(local)));
    let ctx = SessionContext::new();
    let store_url = ObjectStoreUrl::parse("spy://bucket")?;
    let spy_store: Arc<dyn ObjectStore> = Arc::<SpyObjectStore>::clone(&spy);
    ctx.register_object_store(store_url.as_ref(), spy_store);

    let table = ParkayTable::try_new_with_options(
        &ctx.state(),
        format!("spy://bucket/{file_name}"),
        options,
    )
    .await?;
    ctx.register_table("t", Arc::new(table))?;
    Ok((ctx, spy))
}

#[tokio::test]
async fn io_projection_skips_unprojected_columns() -> DFResult<()> {
    let dir = TempDir::new()?;
    let file_name = "wide.parquet";
    let path = dir.path().join(file_name);

    let rows = 4_000_usize;
    let mut fields = Vec::with_capacity(20);
    let mut cols: Vec<ArrayRef> = Vec::with_capacity(20);
    fields.push(Field::new("id", DataType::Int64, false));
    cols.push(Arc::new(Int64Array::from_iter_values(
        (0..rows).map(|i| i64::try_from(i).unwrap_or(0)),
    )));
    for c in 1..20 {
        fields.push(Field::new(format!("payload_{c:02}"), DataType::Utf8, false));
        cols.push(Arc::new(StringArray::from_iter_values((0..rows).map(
            |r| {
                format!(
                    "column-{c:02}-row-{r:06}-uncompressible-padding-{:08x}",
                    r * 2_654_435_761 + c
                )
            },
        ))));
    }
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), cols)?;
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_compression(Compression::UNCOMPRESSED)
        .build();
    let file_size = write_parquet(&path, &batch, props)?;

    let (ctx, spy) = register_spy_table(dir.path(), file_name, ParkayOptions::new()).await?;
    spy.reset();

    let batches = ctx.sql("SELECT SUM(id) FROM t").await?.collect().await?;
    assert_eq!(batches.len(), 1);
    let stats = spy.snapshot();
    assert!(
        stats.total_bytes_fetched < file_size / 5,
        "projecting 1 of 20 columns fetched {} bytes out of {} (expected < {})",
        stats.total_bytes_fetched,
        file_size,
        file_size / 5
    );
    Ok(())
}

#[tokio::test]
async fn io_row_group_pruning_skips_pruned_row_groups() -> DFResult<()> {
    let dir = TempDir::new()?;
    let file_name = "rgs.parquet";
    let path = dir.path().join(file_name);

    let rows = 8_000_usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let id = Int64Array::from_iter_values((0..rows).map(|i| i64::try_from(i).unwrap_or(0)));
    let payload = StringArray::from_iter_values((0..rows).map(|r| {
        format!(
            "row-{r:06}-payload-body-padding-{:08x}-{:08x}",
            r * 1_103_515_245,
            r * 12345
        )
    }));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(id), Arc::new(payload)])?;
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(1_000))
        .set_dictionary_enabled(false)
        .set_compression(Compression::UNCOMPRESSED)
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .build();
    let file_size = write_parquet(&path, &batch, props)?;

    let (ctx, spy) = register_spy_table(dir.path(), file_name, ParkayOptions::new()).await?;
    spy.reset();

    let batches = ctx
        .sql("SELECT payload FROM t WHERE id = 7500")
        .await?
        .collect()
        .await?;
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(total_rows, 1);

    let stats = spy.snapshot();
    assert!(
        stats.total_bytes_fetched < file_size / 3,
        "1-of-8 RG lookup fetched {} bytes out of {} (expected < {})",
        stats.total_bytes_fetched,
        file_size,
        file_size / 3
    );
    Ok(())
}

#[tokio::test]
async fn io_page_index_pruning_reduces_bytes_fetched() -> DFResult<()> {
    let dir = TempDir::new()?;
    let file_name = "pages.parquet";
    let path = dir.path().join(file_name);

    let rows = 16_000_usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let id = Int64Array::from_iter_values((0..rows).map(|i| i64::try_from(i).unwrap_or(0)));
    let payload = StringArray::from_iter_values((0..rows).map(|r| {
        format!(
            "page-row-{r:06}-payload-padding-{:08x}-{:08x}",
            r * 2_654_435_761,
            r * 40503
        )
    }));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(id), Arc::new(payload)])?;
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(rows))
        .set_data_page_size_limit(4 * 1024)
        .set_data_page_row_count_limit(500)
        .set_dictionary_enabled(false)
        .set_compression(Compression::UNCOMPRESSED)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .build();
    let file_size = write_parquet(&path, &batch, props)?;

    let (ctx, spy) = register_spy_table(dir.path(), file_name, ParkayOptions::new()).await?;
    spy.reset();

    let batches = ctx
        .sql("SELECT payload FROM t WHERE id = 15500")
        .await?
        .collect()
        .await?;
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(total_rows, 1);

    let stats = spy.snapshot();
    assert!(
        stats.total_bytes_fetched < file_size / 3,
        "page-pruned point lookup fetched {} bytes out of {} (expected < {})",
        stats.total_bytes_fetched,
        file_size,
        file_size / 3
    );
    Ok(())
}

#[tokio::test]
async fn io_zero_column_count_star_reads_metadata_only() -> DFResult<()> {
    let dir = TempDir::new()?;
    let file_name = "count_star.parquet";
    let path = dir.path().join(file_name);

    let rows = 8_000_usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let id = Int64Array::from_iter_values((0..rows).map(|i| i64::try_from(i).unwrap_or(0)));
    let payload =
        StringArray::from_iter_values((0..rows).map(|r| {
            format!("large-payload-entry-{r:06}-padding-0123456789abcdef-0123456789abcdef")
        }));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(id), Arc::new(payload)])?;
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_compression(Compression::UNCOMPRESSED)
        .build();
    let file_size = write_parquet(&path, &batch, props)?;

    let (ctx, spy) = register_spy_table(dir.path(), file_name, ParkayOptions::new()).await?;
    spy.reset();

    let batches = ctx.sql("SELECT COUNT(*) FROM t").await?.collect().await?;
    let count = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .ok_or_else(|| DataFusionError::Internal("expected Int64Array".to_owned()))?
        .value(0);
    assert_eq!(count, i64::try_from(rows).unwrap_or(0));

    let stats = spy.snapshot();
    // AggregateStatistics answers COUNT(*) from exact table stats with 0 scan reads, or at
    // worst a tiny metadata read — never touching the data pages.
    assert!(
        stats.total_bytes_fetched < file_size / 10,
        "COUNT(*) fetched {} bytes out of {} (total calls={})",
        stats.total_bytes_fetched,
        file_size,
        stats.total_read_calls()
    );
    Ok(())
}

#[tokio::test]
async fn io_shared_file_metadata_cache_reuses_footer_across_tables() -> DFResult<()> {
    let dir = TempDir::new()?;
    let file_name = "shared_cache.parquet";
    let path = dir.path().join(file_name);

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("val", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
            Arc::new(StringArray::from(vec!["a", "b", "c", "d"])),
        ],
    )?;
    let props = WriterProperties::builder().build();
    let _file_size = write_parquet(&path, &batch, props)?;

    let (ctx, spy) = register_spy_table(dir.path(), file_name, ParkayOptions::new()).await?;
    let first_open_calls = spy.snapshot().total_read_calls();
    assert_ne!(first_open_calls, 0);
    spy.reset();

    // Opening a SECOND independent `ParkayTable` in the same `SessionContext` must hit
    // `RuntimeEnv::cache_manager.get_file_metadata_cache()` with zero extra footer reads.
    let url = format!("spy://bucket/{file_name}");
    let table2 =
        ParkayTable::try_from_path_with_options(&ctx.state(), &url, ParkayOptions::new()).await?;
    ctx.register_table("t2", Arc::new(table2))?;
    assert_eq!(
        spy.snapshot().total_read_calls(),
        0,
        "second ParkayTable in same session should reuse shared FileMetadataCache"
    );

    // COUNT(*) on the second table should also reuse the cached metadata without I/O.
    let batches = ctx.sql("SELECT COUNT(*) FROM t2").await?.collect().await?;
    let count = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .ok_or_else(|| DataFusionError::Internal("expected Int64Array".to_owned()))?
        .value(0);
    assert_eq!(count, 4);
    assert_eq!(spy.snapshot().total_read_calls(), 0);
    Ok(())
}

#[tokio::test]
async fn io_page_index_toggle_controls_page_pruning_bytes() -> DFResult<()> {
    let dir = TempDir::new()?;
    let file_name = "toggle_pages.parquet";
    let path = dir.path().join(file_name);

    let rows = 16_000_usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let id = Int64Array::from_iter_values((0..rows).map(|i| i64::try_from(i).unwrap_or(0)));
    let payload = StringArray::from_iter_values((0..rows).map(|r| {
        format!(
            "toggle-row-{r:06}-padding-{:08x}-{:08x}",
            r * 2_654_435_761,
            r * 40503
        )
    }));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(id), Arc::new(payload)])?;
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(rows))
        .set_data_page_size_limit(4 * 1024)
        .set_data_page_row_count_limit(500)
        .set_dictionary_enabled(false)
        .set_compression(Compression::UNCOMPRESSED)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .build();
    let _file_size = write_parquet(&path, &batch, props)?;

    let (ctx_on, spy_on) = register_spy_table(
        dir.path(),
        file_name,
        ParkayOptions::new().with_enable_page_index(true),
    )
    .await?;
    spy_on.reset();
    let res_on = ctx_on
        .sql("SELECT payload FROM t WHERE id = 15500")
        .await?
        .collect()
        .await?;
    assert_eq!(res_on.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
    let bytes_on = spy_on.snapshot().total_bytes_fetched;

    let (ctx_off, spy_off) = register_spy_table(
        dir.path(),
        file_name,
        ParkayOptions::new().with_enable_page_index(false),
    )
    .await?;
    spy_off.reset();
    let res_off = ctx_off
        .sql("SELECT payload FROM t WHERE id = 15500")
        .await?
        .collect()
        .await?;
    assert_eq!(res_off.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
    let bytes_off = spy_off.snapshot().total_bytes_fetched;

    assert!(
        bytes_on < bytes_off / 2,
        "expected enable_page_index=true ({bytes_on} bytes) to fetch < half of enable_page_index=false ({bytes_off} bytes)"
    );
    Ok(())
}

#[tokio::test]
async fn io_nested_struct_subfield_pruning_skips_unused_leaves() -> DFResult<()> {
    use arrow_array::StructArray;
    use arrow_schema::Fields;

    let dir = TempDir::new()?;
    let file_name = "wide_struct.parquet";
    let path = dir.path().join(file_name);

    let rows = 4_000_usize;
    let struct_fields = Fields::from(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("pad_a", DataType::Utf8, false),
        Field::new("pad_b", DataType::Utf8, false),
        Field::new("pad_c", DataType::Utf8, false),
    ]);
    let id = Arc::new(Int64Array::from_iter_values(
        (0..rows).map(|i| i64::try_from(i).unwrap_or(0)),
    ));
    let make_pad = |tag: &str| -> ArrayRef {
        Arc::new(StringArray::from_iter_values((0..rows).map(|r| {
            format!("{tag}-{r:06}-padding-0123456789abcdef-0123456789abcdef-0123456789abcdef")
        })))
    };
    let s_arr = StructArray::try_new(
        struct_fields.clone(),
        vec![id, make_pad("aaa"), make_pad("bbb"), make_pad("ccc")],
        None,
    )?;
    let schema = Arc::new(Schema::new(vec![Field::new(
        "s",
        DataType::Struct(struct_fields),
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(s_arr)])?;
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_compression(Compression::UNCOMPRESSED)
        .build();
    let file_size = write_parquet(&path, &batch, props)?;

    let (ctx, spy) = register_spy_table(dir.path(), file_name, ParkayOptions::new()).await?;
    spy.reset();

    let batches = ctx
        .sql("SELECT SUM(s['id']) FROM t")
        .await?
        .collect()
        .await?;
    let sum = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .ok_or_else(|| DataFusionError::Internal("expected Int64Array".to_owned()))?
        .value(0);
    let expected: i64 = (0..i64::try_from(rows).unwrap_or(0)).sum();
    assert_eq!(sum, expected);

    let stats = spy.snapshot();
    assert!(
        stats.total_bytes_fetched < file_size / 4,
        "nested struct subfield query fetched {} bytes out of {} (expected < {})",
        stats.total_bytes_fetched,
        file_size,
        file_size / 4
    );
    Ok(())
}

#[tokio::test]
async fn io_file_pruner_skips_file_with_zero_io() -> DFResult<()> {
    use datafusion::common::stats::Precision;
    use datafusion::common::{ColumnStatistics, ScalarValue, Statistics};
    use datafusion::datasource::file_format::file_compression_type::FileCompressionType;
    use datafusion::datasource::listing::PartitionedFile;
    use datafusion::datasource::physical_plan::FileScanConfigBuilder;
    use datafusion::datasource::source::DataSourceExec;
    use datafusion::datasource::table_schema::TableSchema;
    use datafusion::logical_expr::Operator;
    use datafusion::physical_expr::PhysicalExpr;
    use datafusion::physical_expr::expressions::{BinaryExpr, Column, Literal};
    use datafusion::physical_plan::collect;
    use parkay_datafusion::ParkaySource;

    let dir = TempDir::new()?;
    let file_name = "pruned_file.parquet";
    let path = dir.path().join(file_name);

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("val", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
            Arc::new(StringArray::from(vec!["a", "b", "c", "d"])),
        ],
    )?;
    let file_size = write_parquet(&path, &batch, WriterProperties::builder().build())?;

    let local = Arc::new(LocalFileSystem::new_with_prefix(dir.path())?);
    let spy = Arc::new(SpyObjectStore::new(local));
    let ctx = SessionContext::new();
    let store_url = ObjectStoreUrl::parse("spy://bucket")?;
    let spy_cloned = Arc::clone(&spy);
    let store_arc: Arc<dyn ObjectStore> = spy_cloned;
    ctx.register_object_store(store_url.as_ref(), store_arc);

    let file_stats = Statistics {
        num_rows: Precision::Exact(4),
        total_byte_size: Precision::Inexact(usize::try_from(file_size).unwrap_or(0)),
        column_statistics: vec![
            ColumnStatistics {
                null_count: Precision::Exact(0),
                min_value: Precision::Exact(ScalarValue::Int64(Some(1))),
                max_value: Precision::Exact(ScalarValue::Int64(Some(4))),
                ..ColumnStatistics::new_unknown()
            },
            ColumnStatistics::new_unknown(),
        ],
    };
    let pf = PartitionedFile::new(file_name, file_size).with_statistics(Arc::new(file_stats));
    let pred: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(Column::new("id", 0)),
        Operator::Eq,
        Arc::new(Literal::new(ScalarValue::Int64(Some(999)))),
    ));
    let source = ParkaySource::new(TableSchema::from(schema)).with_predicate(pred);
    let config =
        FileScanConfigBuilder::new(ObjectStoreUrl::parse("spy://bucket")?, Arc::new(source))
            .with_file(pf)
            .with_file_compression_type(FileCompressionType::UNCOMPRESSED)
            .build();

    let batches = collect(DataSourceExec::from_data_source(config), ctx.task_ctx()).await?;
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(total_rows, 0);
    // FilePruner must prune the file before opening the footer: zero I/O requests.
    assert_eq!(spy.snapshot().total_read_calls(), 0);
    Ok(())
}

#[tokio::test]
async fn io_general_pruning_predicate_prunes_arithmetic_row_groups() -> DFResult<()> {
    let dir = TempDir::new()?;
    let file_name = "arith_prune.parquet";
    let path = dir.path().join(file_name);

    let rows = 8_000_usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let id = Int64Array::from_iter_values((0..rows).map(|i| i64::try_from(i).unwrap_or(0)));
    let payload = StringArray::from_iter_values((0..rows).map(|r| {
        format!("arith-row-{r:06}-padding-0123456789abcdef-0123456789abcdef-0123456789abcdef")
    }));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(id), Arc::new(payload)])?;
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(1_000))
        .set_dictionary_enabled(false)
        .set_compression(Compression::UNCOMPRESSED)
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .build();
    let file_size = write_parquet(&path, &batch, props)?;

    let (ctx, spy) = register_spy_table(dir.path(), file_name, ParkayOptions::new()).await?;
    spy.reset();

    // `id + 1000 > 8500` cannot translate to a simple `ColumnFilter`; DataFusion's general
    // `PruningPredicate` + `ParkayRowGroupPruningStats` must prune 7 of the 8 row groups.
    let batches = ctx
        .sql("SELECT payload FROM t WHERE id + 1000 > 8500")
        .await?
        .collect()
        .await?;
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(total_rows, 499);

    let stats = spy.snapshot();
    assert!(
        stats.total_bytes_fetched < file_size / 3,
        "arithmetic PruningPredicate fetched {} bytes out of {} (expected < {})",
        stats.total_bytes_fetched,
        file_size,
        file_size / 3
    );
    Ok(())
}
