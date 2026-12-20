//! Integration tests for the runtime-agnostic asynchronous Parquet reader
//! (`ParquetRecordBatchStreamBuilder` / `ParquetRecordBatchStream`).

use std::future::poll_fn;
use std::io;
use std::ops::Range;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use arrow_array::{Array, BooleanArray, Int32Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use futures_core::Stream;
use parkay::Limits;
use parkay_arrow::{
    ArrowError, ArrowSchemaOptions, AsyncFileReader, BatchPredicate, BoxFuture, ColumnFilter,
    DictionaryPolicy, ParquetFile, ParquetRecordBatchReaderBuilder,
    ParquetRecordBatchStreamBuilder, Projection, RowFilter, RowGroupDecoder, RowGroupMorsel,
    plan_row_group_morsels,
};
use parquet::file::properties::{EnabledStatistics, WriterProperties};

use crate::support::{concat_batches_or_empty as concat_batches, read_arrow_rs, write_batches};

async fn next_item<S: Stream + Unpin>(stream: &mut S) -> Option<S::Item> {
    poll_fn(|cx| Pin::new(&mut *stream).poll_next(cx)).await
}

async fn collect_stream<S>(mut stream: S) -> Result<Vec<RecordBatch>, arrow_schema::ArrowError>
where
    S: Stream<Item = Result<RecordBatch, arrow_schema::ArrowError>> + Unpin,
{
    let mut batches = Vec::new();
    while let Some(item) = next_item(&mut stream).await {
        batches.push(item?);
    }
    Ok(batches)
}

/// `AsyncFileReader` wrapper counting bytes read and `get_byte_ranges` calls.
struct CountingAsyncReader {
    inner: Bytes,
    bytes_read: Arc<AtomicU64>,
    range_calls: Arc<AtomicU64>,
    yield_on_ranges: bool,
}

impl CountingAsyncReader {
    fn new(inner: Bytes, yield_on_ranges: bool) -> (Self, Arc<AtomicU64>, Arc<AtomicU64>) {
        let bytes_read = Arc::new(AtomicU64::new(0));
        let range_calls = Arc::new(AtomicU64::new(0));
        (
            Self {
                inner,
                bytes_read: Arc::clone(&bytes_read),
                range_calls: Arc::clone(&range_calls),
                yield_on_ranges,
            },
            bytes_read,
            range_calls,
        )
    }
}

impl AsyncFileReader for CountingAsyncReader {
    fn len(&self) -> u64 {
        self.inner.len() as u64
    }

    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, Result<Bytes, ArrowError>> {
        self.bytes_read
            .fetch_add(range.end - range.start, Ordering::Relaxed);
        self.inner.get_bytes(range)
    }

    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, Result<Vec<Bytes>, ArrowError>> {
        let total_bytes: u64 = ranges.iter().map(|r| r.end - r.start).sum();
        self.bytes_read.fetch_add(total_bytes, Ordering::Relaxed);
        self.range_calls.fetch_add(1, Ordering::Relaxed);
        let should_yield = self.yield_on_ranges;
        Box::pin(async move {
            if should_yield {
                tokio::task::yield_now().await;
            }
            self.inner.get_byte_ranges(ranges).await
        })
    }
}

/// `AsyncFileReader` that opens the footer cleanly and fails on data range fetches.
struct FailingDataAsyncReader {
    inner: Bytes,
}

impl AsyncFileReader for FailingDataAsyncReader {
    fn len(&self) -> u64 {
        self.inner.len() as u64
    }

    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, Result<Bytes, ArrowError>> {
        self.inner.get_bytes(range)
    }

    fn get_byte_ranges(
        &mut self,
        _ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, Result<Vec<Bytes>, ArrowError>> {
        Box::pin(std::future::ready(Err(ArrowError::Io(io::Error::other(
            "simulated async read failure",
        )))))
    }
}

fn build_multi_rg_fixture(num_rgs: usize, rows_per_rg: usize) -> Bytes {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("opt_val", DataType::Int64, true),
        Field::new("label", DataType::Utf8, false),
        Field::new("category", DataType::Utf8, true),
    ]));
    let categories = ["alpha", "beta", "gamma", "delta"];
    let mut batches = Vec::with_capacity(num_rgs);
    for rg in 0..num_rgs {
        let base = rg * rows_per_rg;
        let ids: Vec<i32> = (0..rows_per_rg)
            .map(|i| i32::try_from(base + i).unwrap())
            .collect();
        let opt_vals: Vec<Option<i64>> = (0..rows_per_rg)
            .map(|i| {
                let idx = base + i;
                (!idx.is_multiple_of(4)).then(|| i64::try_from(idx * 10).unwrap())
            })
            .collect();
        let labels: Vec<String> = (0..rows_per_rg)
            .map(|i| format!("row-{:05}-payload", base + i))
            .collect();
        let cats: Vec<Option<&str>> = (0..rows_per_rg)
            .map(|i| {
                let idx = base + i;
                (!idx.is_multiple_of(7)).then(|| categories[idx % categories.len()])
            })
            .collect();
        batches.push(
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int32Array::from(ids)),
                    Arc::new(Int64Array::from(opt_vals)),
                    Arc::new(StringArray::from(labels)),
                    Arc::new(StringArray::from(cats)),
                ],
            )
            .unwrap(),
        );
    }
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(rows_per_rg))
        .set_dictionary_enabled(true)
        .set_column_dictionary_enabled("id".into(), false)
        .set_column_dictionary_enabled("opt_val".into(), false)
        .set_column_dictionary_enabled("label".into(), false)
        .build();
    write_batches(&batches, props)
}

#[tokio::test]
async fn async_stream_matches_sync_reader_across_row_groups_and_prefetch_modes() {
    let file_bytes = build_multi_rg_fixture(4, 120);
    let opts = parkay_arrow::ArrowReaderOptions::new().with_schema_options(
        ArrowSchemaOptions::new().with_dictionary_policy(DictionaryPolicy::Preserve),
    );
    let projection = Projection::Names(vec!["id".into(), "opt_val".into(), "category".into()]);

    let sync_reader =
        ParquetRecordBatchReaderBuilder::try_new_with_options(file_bytes.clone(), opts.clone())
            .unwrap()
            .with_projection(&projection)
            .unwrap()
            .with_batch_size(47)
            .build()
            .unwrap();
    let expected_schema = Arc::clone(sync_reader.arrow_schema());
    let sync_batches: Vec<RecordBatch> = sync_reader.collect::<Result<_, _>>().unwrap();
    let sync_combined = concat_batches(&expected_schema, &sync_batches);
    assert_eq!(sync_combined.num_rows(), 480);
    assert!(matches!(
        expected_schema.field(2).data_type(),
        DataType::Dictionary(_, _)
    ));

    for prefetch in [true, false] {
        let stream =
            ParquetRecordBatchStreamBuilder::try_new_with_options(file_bytes.clone(), opts.clone())
                .await
                .unwrap()
                .with_projection(&projection)
                .unwrap()
                .with_batch_size(47)
                .with_prefetch_row_groups(prefetch)
                .build()
                .unwrap();
        assert_eq!(stream.arrow_schema(), &expected_schema);

        let async_batches = collect_stream(stream).await.unwrap();
        let async_combined = concat_batches(&expected_schema, &async_batches);
        assert_eq!(
            async_combined, sync_combined,
            "mismatch for prefetch={prefetch}"
        );
    }
}

#[tokio::test]
async fn async_stream_pipelines_next_row_group_prefetch_while_decoding() {
    let file_bytes = build_multi_rg_fixture(3, 100);

    // With prefetch enabled, RG 1's range fetch starts while RG 0 is still yielding.
    let (reader_on, _, calls_on) = CountingAsyncReader::new(file_bytes.clone(), true);
    let mut stream_on = ParquetRecordBatchStreamBuilder::try_new(reader_on)
        .await
        .unwrap()
        .with_batch_size(25)
        .with_prefetch_row_groups(true)
        .build()
        .unwrap();
    calls_on.store(0, Ordering::Relaxed);

    let first_batch = next_item(&mut stream_on).await.unwrap().unwrap();
    assert_eq!(first_batch.num_rows(), 25);
    assert!(
        calls_on.load(Ordering::Relaxed) >= 2,
        "expected RG 1 prefetch to start during RG 0 decoding, saw {} range calls",
        calls_on.load(Ordering::Relaxed)
    );
    let mut rows_on = first_batch.num_rows();
    while let Some(batch) = next_item(&mut stream_on).await {
        rows_on += batch.unwrap().num_rows();
    }
    assert_eq!(rows_on, 300);

    // With prefetch disabled, RG 1 must NOT be fetched until all 4 batches of RG 0 finish.
    let (reader_off, _, calls_off) = CountingAsyncReader::new(file_bytes, true);
    let mut stream_off = ParquetRecordBatchStreamBuilder::try_new(reader_off)
        .await
        .unwrap()
        .with_batch_size(25)
        .with_prefetch_row_groups(false)
        .build()
        .unwrap();
    calls_off.store(0, Ordering::Relaxed);

    let mut rows_off = 0_usize;
    for batch_idx in 0..4_usize {
        let batch = next_item(&mut stream_off).await.unwrap().unwrap();
        rows_off += batch.num_rows();
        assert_eq!(
            calls_off.load(Ordering::Relaxed),
            1,
            "prefetch=false should not fetch RG 1 during RG 0 batch {batch_idx}"
        );
    }
    let rg1_first = next_item(&mut stream_off).await.unwrap().unwrap();
    rows_off += rg1_first.num_rows();
    assert_eq!(calls_off.load(Ordering::Relaxed), 2);

    while let Some(batch) = next_item(&mut stream_off).await {
        rows_off += batch.unwrap().num_rows();
    }
    assert_eq!(rows_off, 300);
}

#[tokio::test]
async fn async_stream_coalesces_ranges_and_skips_pruned_pages_via_offset_index() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("payload", DataType::Utf8, false),
        Field::new("tag", DataType::Utf8, false),
    ]));
    let n = 2_000_usize;
    let ids = Int32Array::from_iter_values((0..n).map(|i| i32::try_from(i).unwrap()));
    let payloads = StringArray::from_iter_values(
        (0..n).map(|i| format!("payload-{i:06}-{}", "x".repeat(192))),
    );
    let tags = ["alpha", "beta", "gamma", "delta"];
    let tag_arr = StringArray::from_iter_values((0..n).map(|i| tags[i % tags.len()]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(ids), Arc::new(payloads), Arc::new(tag_arr)],
    )
    .unwrap();

    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(n))
        .set_write_batch_size(100)
        .set_data_page_row_count_limit(100)
        .set_dictionary_enabled(true)
        .set_column_dictionary_enabled("id".into(), false)
        .set_column_dictionary_enabled("payload".into(), false)
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let file_bytes = write_batches(&[batch], props);

    let filter = RowFilter::single(ColumnFilter::is_in("id", [105_i32, 1855_i32]));
    let (counting, bytes_read, range_calls) = CountingAsyncReader::new(file_bytes.clone(), false);
    let opts = parkay_arrow::ArrowReaderOptions::new().with_schema_options(
        ArrowSchemaOptions::new().with_dictionary_policy(DictionaryPolicy::Preserve),
    );
    let stream = ParquetRecordBatchStreamBuilder::try_new_with_options(counting, opts)
        .await
        .unwrap()
        .with_filter(&filter)
        .unwrap()
        .with_batch_size(64)
        .build()
        .unwrap();
    let out_schema = Arc::clone(stream.arrow_schema());
    bytes_read.store(0, Ordering::Relaxed);
    range_calls.store(0, Ordering::Relaxed);

    let batches = collect_stream(stream).await.unwrap();
    let got = concat_batches(&out_schema, &batches);
    assert_eq!(got.num_rows(), 2);
    let got_ids = got.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    assert_eq!(got_ids.values(), &[105, 1855]);

    let fetched = bytes_read.load(Ordering::Relaxed);
    let file_len = file_bytes.len() as u64;
    assert!(
        fetched * 4 < file_len,
        "expected <25% of file read via OffsetIndex pruning, got {fetched} / {file_len}"
    );
    let calls = range_calls.load(Ordering::Relaxed);
    assert!(
        (1..=6).contains(&calls),
        "expected coalesced multi-range fetches, got {calls} get_byte_ranges calls"
    );
}

#[tokio::test]
async fn async_stream_hybrid_projected_and_non_projected_filters_with_bloom_and_stats() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("rg_key", DataType::Int64, false),
        Field::new("even_id", DataType::Int64, false),
        Field::new("secret_tag", DataType::Utf8, false),
        Field::new("score", DataType::Int32, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let tags = ["keep_a", "drop_x", "keep_b", "drop_y"];
    let mut batches = Vec::new();
    for rg in 0..4_i64 {
        let keys: Vec<i64> = (rg * 200..(rg + 1) * 200).collect();
        let even_ids: Vec<i64> = keys.iter().map(|k| k * 2).collect();
        let secret_tags: Vec<&str> = keys
            .iter()
            .map(|k| tags[usize::try_from(k % 4).unwrap()])
            .collect();
        let scores: Vec<i32> = keys
            .iter()
            .map(|k| i32::try_from(k % 50).unwrap())
            .collect();
        let payloads: Vec<String> = keys
            .iter()
            .map(|k| format!("payload-record-{k:05}"))
            .collect();
        batches.push(
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(keys)),
                    Arc::new(Int64Array::from(even_ids)),
                    Arc::new(StringArray::from(secret_tags)),
                    Arc::new(Int32Array::from(scores)),
                    Arc::new(StringArray::from(payloads)),
                ],
            )
            .unwrap(),
        );
    }
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(200))
        .set_write_batch_size(50)
        .set_data_page_row_count_limit(50)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_bloom_filter_enabled(true)
        .set_bloom_filter_fpp(0.001)
        .set_bloom_filter_max_ndv(256)
        .build();
    let file_bytes = write_batches(&batches, props);

    // Project only `rg_key`, `score`, `payload`:
    // - `rg_key` prunes RG 0 & RG 3 via stats and is projected (Stage 4b)
    // - `score` is projected (Stage 4b)
    // - `secret_tag` is non-projected (Stage 4a)
    let projection = Projection::Names(vec!["rg_key".into(), "score".into(), "payload".into()]);
    let hybrid_filter = RowFilter::single(ColumnFilter::gt_eq("rg_key", 200_i64))
        .and(ColumnFilter::lt("rg_key", 600_i64))
        .and(ColumnFilter::is_in("secret_tag", ["keep_a", "keep_b"]))
        .and(ColumnFilter::between("score", 15_i32, 35_i32));

    let sync_reader = ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone())
        .unwrap()
        .with_projection(&projection)
        .unwrap()
        .with_filter(&hybrid_filter)
        .unwrap()
        .with_batch_size(31)
        .build()
        .unwrap();
    let proj_schema = Arc::clone(sync_reader.arrow_schema());
    let sync_batches: Vec<RecordBatch> = sync_reader.collect::<Result<_, _>>().unwrap();
    let sync_combined = concat_batches(&proj_schema, &sync_batches);

    let async_stream = ParquetRecordBatchStreamBuilder::try_new(file_bytes.clone())
        .await
        .unwrap()
        .with_projection(&projection)
        .unwrap()
        .with_filter(&hybrid_filter)
        .unwrap()
        .with_batch_size(31)
        .build()
        .unwrap();
    let async_batches = collect_stream(async_stream).await.unwrap();
    let async_combined = concat_batches(&proj_schema, &async_batches);

    assert_eq!(async_combined, sync_combined);
    let expected_keys: Vec<i64> = (200..600_i64)
        .filter(|&k| k % 2 == 0 && (15..=35).contains(&(k % 50)))
        .collect();
    let got_keys = async_combined
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(got_keys.values(), expected_keys.as_slice());

    // Bloom filter miss inside [min, max] (odd value on an even-only column) yields 0 rows.
    let bloom_miss = RowFilter::single(ColumnFilter::eq("even_id", 555_i64));
    let miss_stream = ParquetRecordBatchStreamBuilder::try_new(file_bytes)
        .await
        .unwrap()
        .with_projection(&projection)
        .unwrap()
        .with_filter(&bloom_miss)
        .unwrap()
        .build()
        .unwrap();
    let miss_batches = collect_stream(miss_stream).await.unwrap();
    assert_eq!(miss_batches.len(), 0);
}

#[tokio::test]
async fn async_stream_error_terminates_cleanly() {
    let file_bytes = build_multi_rg_fixture(2, 64);
    let failing = FailingDataAsyncReader { inner: file_bytes };
    let mut stream = ParquetRecordBatchStreamBuilder::try_new(failing)
        .await
        .unwrap()
        .build()
        .unwrap();

    let first = next_item(&mut stream).await;
    let err = first
        .expect("stream must yield an error item")
        .expect_err("expected I/O error from failing async reader");
    assert!(
        err.to_string().contains("simulated async read failure"),
        "unexpected error: {err}"
    );

    assert!(
        next_item(&mut stream).await.is_none(),
        "stream must terminate with None after yielding an error"
    );
    assert!(
        next_item(&mut stream).await.is_none(),
        "subsequent polls must keep returning None"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn async_stream_concurrent_row_group_tasks() {
    let file_bytes = build_multi_rg_fixture(4, 150);

    let sync_reader = ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone())
        .unwrap()
        .with_batch_size(40)
        .build()
        .unwrap();
    let schema = Arc::clone(sync_reader.arrow_schema());
    let sync_batches: Vec<RecordBatch> = sync_reader.collect::<Result<_, _>>().unwrap();
    let expected = concat_batches(&schema, &sync_batches);

    let mut handles = Vec::with_capacity(4);
    for rg in 0..4_u32 {
        let bytes = file_bytes.clone();
        handles.push(tokio::spawn(async move {
            let stream = ParquetRecordBatchStreamBuilder::try_new(bytes)
                .await
                .unwrap()
                .with_row_groups(vec![rg])
                .with_batch_size(40)
                .build()
                .unwrap();
            collect_stream(stream).await.unwrap()
        }));
    }

    let mut all_batches = Vec::new();
    for handle in handles {
        all_batches.extend(handle.await.unwrap());
    }
    let actual = concat_batches(&schema, &all_batches);
    assert_eq!(actual, expected);
}

struct AsyncContainsPredicate {
    field_indices: [usize; 1],
    needle: String,
}

impl BatchPredicate for AsyncContainsPredicate {
    fn projected_field_indices(&self) -> &[usize] {
        &self.field_indices
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<BooleanArray, ArrowError> {
        let strings = batch
            .column(0)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        Ok((0..strings.len())
            .map(|i| (!strings.is_null(i)).then(|| strings.value(i).contains(&self.needle)))
            .collect())
    }
}

struct AsyncLessThanPredicate {
    field_indices: [usize; 2],
}

impl BatchPredicate for AsyncLessThanPredicate {
    fn projected_field_indices(&self) -> &[usize] {
        &self.field_indices
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<BooleanArray, ArrowError> {
        let left = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let right = batch
            .column(1)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        Ok((0..batch.num_rows())
            .map(|i| Some(left.value(i) < right.value(i)))
            .collect())
    }
}

struct AsyncBadLengthPredicate {
    field_indices: Vec<usize>,
    extra_rows: usize,
}

impl BatchPredicate for AsyncBadLengthPredicate {
    fn projected_field_indices(&self) -> &[usize] {
        &self.field_indices
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<BooleanArray, ArrowError> {
        Ok(BooleanArray::from(vec![
            true;
            batch.num_rows() + self.extra_rows
        ]))
    }
}

#[tokio::test]
async fn async_batch_predicate_single_column_and_empty_windows() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("url", DataType::Utf8, true),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let n = 900_usize;
    let matches = [7_usize, 444, 888];
    let ids = Int32Array::from_iter_values((0..n).map(|i| i32::try_from(i).unwrap()));
    let urls: StringArray = (0..n)
        .map(|i| {
            if matches.contains(&i) {
                Some(format!("https://maps.google.com/item/{i}"))
            } else if i % 9 == 0 {
                None
            } else {
                Some(format!("https://example.net/item/{i}"))
            }
        })
        .collect();
    let payloads: StringArray = (0..n).map(|i| Some(format!("payload-{i:05}"))).collect();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(ids), Arc::new(urls), Arc::new(payloads)],
    )
    .unwrap();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(300))
        .set_write_batch_size(50)
        .set_data_page_row_count_limit(50)
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let file_bytes = write_batches(&[batch], props);

    let stream = ParquetRecordBatchStreamBuilder::try_new(file_bytes.clone())
        .await
        .unwrap()
        .add_batch_predicate(Arc::new(AsyncContainsPredicate {
            field_indices: [1],
            needle: "google".to_string(),
        }))
        .with_batch_size(64)
        .build()
        .unwrap();
    let out = collect_stream(stream).await.unwrap();
    let got = concat_batches(&schema, &out);
    assert_eq!(got.num_rows(), 3);
    let got_ids = got.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    assert_eq!(got_ids.values(), &[7, 444, 888]);

    let empty_stream = ParquetRecordBatchStreamBuilder::try_new(file_bytes)
        .await
        .unwrap()
        .add_batch_predicate(Arc::new(AsyncContainsPredicate {
            field_indices: [1],
            needle: "missing-host".to_string(),
        }))
        .with_batch_size(64)
        .build()
        .unwrap();
    assert_eq!(collect_stream(empty_stream).await.unwrap().len(), 0);
}

#[tokio::test]
async fn async_batch_predicate_multi_column_combined_with_row_filter() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
        Field::new("c", DataType::Int32, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let n = 400_usize;
    let a_vals: Vec<i32> = (0..n)
        .map(|i| i32::try_from((i * 5) % 40).unwrap())
        .collect();
    let b_vals: Vec<i32> = (0..n)
        .map(|i| i32::try_from((i * 11) % 40).unwrap())
        .collect();
    let c_vals: Vec<i32> = (0..n).map(|i| i32::try_from(i % 20).unwrap()).collect();
    let payloads: Vec<String> = (0..n).map(|i| format!("async-row-{i:04}")).collect();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(a_vals.clone())),
            Arc::new(Int32Array::from(b_vals.clone())),
            Arc::new(Int32Array::from(c_vals.clone())),
            Arc::new(StringArray::from(payloads.clone())),
        ],
    )
    .unwrap();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(200))
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let file_bytes = write_batches(&[batch], props);

    let row_filter = RowFilter::single(ColumnFilter::gt_eq("c", 10_i32));
    let stream = ParquetRecordBatchStreamBuilder::try_new(file_bytes)
        .await
        .unwrap()
        .with_filter(&row_filter)
        .unwrap()
        .add_batch_predicate(Arc::new(AsyncLessThanPredicate {
            field_indices: [0, 1],
        }))
        .with_batch_size(45)
        .build()
        .unwrap();
    let out = collect_stream(stream).await.unwrap();
    let got = concat_batches(&schema, &out);

    let expected: Vec<usize> = (0..n)
        .filter(|&i| c_vals[i] >= 10 && a_vals[i] < b_vals[i])
        .collect();
    assert_eq!(got.num_rows(), expected.len());
    let got_a = got.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    let got_b = got.column(1).as_any().downcast_ref::<Int32Array>().unwrap();
    let got_c = got.column(2).as_any().downcast_ref::<Int32Array>().unwrap();
    let got_p = got
        .column(3)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    for (out_row, &src_row) in expected.iter().enumerate() {
        assert_eq!(got_a.value(out_row), a_vals[src_row]);
        assert_eq!(got_b.value(out_row), b_vals[src_row]);
        assert_eq!(got_c.value(out_row), c_vals[src_row]);
        assert_eq!(got_p.value(out_row), payloads[src_row]);
    }
}

#[tokio::test]
async fn async_batch_predicate_validation_errors() {
    let file_bytes = build_multi_rg_fixture(1, 32);

    let empty_err = ParquetRecordBatchStreamBuilder::try_new(file_bytes.clone())
        .await
        .unwrap()
        .add_batch_predicate(Arc::new(AsyncBadLengthPredicate {
            field_indices: vec![],
            extra_rows: 0,
        }))
        .build()
        .unwrap_err();
    assert!(
        matches!(empty_err, ArrowError::InvalidFilter { .. }),
        "{empty_err}"
    );

    let oob_err = ParquetRecordBatchStreamBuilder::try_new(file_bytes.clone())
        .await
        .unwrap()
        .add_batch_predicate(Arc::new(AsyncBadLengthPredicate {
            field_indices: vec![99],
            extra_rows: 0,
        }))
        .build()
        .unwrap_err();
    assert!(
        matches!(oob_err, ArrowError::InvalidFilter { .. }),
        "{oob_err}"
    );

    let stream = ParquetRecordBatchStreamBuilder::try_new(file_bytes)
        .await
        .unwrap()
        .add_batch_predicate(Arc::new(AsyncBadLengthPredicate {
            field_indices: vec![0],
            extra_rows: 2,
        }))
        .build()
        .unwrap();
    let len_err = collect_stream(stream).await.unwrap_err();
    assert!(
        len_err.to_string().contains("BooleanArray of length"),
        "unexpected error: {len_err}"
    );
}

struct AsyncDynamicThreshold {
    generation: AtomicU64,
    threshold: std::sync::atomic::AtomicI32,
}

impl AsyncDynamicThreshold {
    fn new() -> Self {
        Self {
            generation: AtomicU64::new(0),
            threshold: std::sync::atomic::AtomicI32::new(i32::MAX),
        }
    }

    fn tighten(&self, new_threshold: i32) {
        self.threshold.store(new_threshold, Ordering::Release);
        self.generation.fetch_add(1, Ordering::AcqRel);
    }
}

impl parkay_arrow::DynamicRowFilter for AsyncDynamicThreshold {
    fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    fn current_filter(&self) -> Result<Option<RowFilter>, ArrowError> {
        let threshold = self.threshold.load(Ordering::Acquire);
        if threshold == i32::MAX {
            Ok(None)
        } else {
            Ok(Some(RowFilter::single(ColumnFilter::lt("id", threshold))))
        }
    }
}

#[tokio::test]
async fn async_dynamic_row_filter_tightens_and_prunes_row_groups() {
    // 4 row groups of 64 rows each: ids [0..64), [64..128), [128..192), [192..256).
    let file_bytes = build_multi_rg_fixture(4, 64);
    let dyn_filter = Arc::new(AsyncDynamicThreshold::new());
    let dyn_filter_cloned = Arc::clone(&dyn_filter);
    let dyn_filter_ref: Arc<dyn parkay_arrow::DynamicRowFilter> = dyn_filter_cloned;

    let mut stream = ParquetRecordBatchStreamBuilder::try_new(file_bytes)
        .await
        .unwrap()
        .with_batch_size(64)
        .with_prefetch_row_groups(false)
        .with_dynamic_filter(dyn_filter_ref)
        .build()
        .unwrap();

    let mut ids = Vec::new();
    let mut batch_idx = 0_usize;
    while let Some(batch) = poll_fn(|cx| Pin::new(&mut stream).poll_next(cx)).await {
        let batch = batch.unwrap();
        let col = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        for i in 0..col.len() {
            ids.push(col.value(i));
        }
        if batch_idx == 0 {
            // Tighten so RG 1 yields [64..90) and RG 2..3 are pruned completely.
            dyn_filter.tighten(90);
        }
        batch_idx += 1;
    }

    let expected: Vec<i32> = (0..90).collect();
    assert_eq!(ids, expected);
}

/// `AsyncFileReader` wrapper recording every byte range requested via `get_byte_ranges`.
struct RecordingAsyncReader {
    inner: Bytes,
    recorded_ranges: Arc<Mutex<Vec<Range<u64>>>>,
    bytes_read: Arc<AtomicU64>,
}

impl RecordingAsyncReader {
    fn new(inner: Bytes) -> (Self, Arc<Mutex<Vec<Range<u64>>>>, Arc<AtomicU64>) {
        let recorded_ranges = Arc::new(Mutex::new(Vec::new()));
        let bytes_read = Arc::new(AtomicU64::new(0));
        (
            Self {
                inner,
                recorded_ranges: Arc::clone(&recorded_ranges),
                bytes_read: Arc::clone(&bytes_read),
            },
            recorded_ranges,
            bytes_read,
        )
    }
}

impl AsyncFileReader for RecordingAsyncReader {
    fn len(&self) -> u64 {
        self.inner.len() as u64
    }

    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, Result<Bytes, ArrowError>> {
        self.bytes_read
            .fetch_add(range.end - range.start, Ordering::Relaxed);
        self.inner.get_bytes(range)
    }

    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, Result<Vec<Bytes>, ArrowError>> {
        let total_bytes: u64 = ranges.iter().map(|r| r.end - r.start).sum();
        self.bytes_read.fetch_add(total_bytes, Ordering::Relaxed);
        self.recorded_ranges.lock().unwrap().extend(ranges.clone());
        self.inner.get_byte_ranges(ranges)
    }
}

struct IdRangePredicate {
    field_indices: [usize; 1],
    min_inclusive: i32,
    max_exclusive: i32,
}

impl BatchPredicate for IdRangePredicate {
    fn projected_field_indices(&self) -> &[usize] {
        &self.field_indices
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<BooleanArray, ArrowError> {
        let ids = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        Ok((0..ids.len())
            .map(|i| {
                let v = ids.value(i);
                Some(v >= self.min_inclusive && v < self.max_exclusive)
            })
            .collect())
    }
}

fn ranges_overlap(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

#[tokio::test]
async fn async_two_phase_skips_payload_io_on_empty_batch_predicate() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("payload", DataType::Utf8, false),
        Field::new("extra", DataType::Utf8, false),
    ]));
    let rows_per_rg = 200_usize;
    let mut input_batches = Vec::with_capacity(2);
    for rg in 0..2_usize {
        let base = rg * rows_per_rg;
        let ids = Int32Array::from_iter_values(
            (0..rows_per_rg).map(|i| i32::try_from(base + i).unwrap()),
        );
        let payloads = StringArray::from_iter_values(
            (0..rows_per_rg).map(|i| format!("rg{rg}-row{:04}-{}", base + i, "p".repeat(512))),
        );
        let extras = StringArray::from_iter_values(
            (0..rows_per_rg).map(|i| format!("extra-{:04}-{}", base + i, "e".repeat(256))),
        );
        input_batches.push(
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(ids), Arc::new(payloads), Arc::new(extras)],
            )
            .unwrap(),
        );
    }
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(rows_per_rg))
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let file_bytes = write_batches(&input_batches, props);

    // Inspect RG 1's payload column byte ranges before running the stream.
    let (reader, recorded_ranges, _) = RecordingAsyncReader::new(file_bytes.clone());
    let builder = ParquetRecordBatchStreamBuilder::try_new(reader)
        .await
        .unwrap();
    let rg1_decoder = RowGroupDecoder::try_new(
        Arc::new(builder.plan().clone()),
        Arc::new(builder.parquet_schema().clone()),
        builder.metadata(),
        1,
        &Limits::new(),
    )
    .unwrap();
    let rg1_payload_ranges: Vec<(u32, Range<u64>)> = rg1_decoder
        .chunk_ranges()
        .filter(|(col, _)| *col == 1 || *col == 2)
        .collect();
    assert_eq!(rg1_payload_ranges.len(), 2);

    // Predicate keeps RG 0 (`id < 200`) and rejects every row in RG 1 (`id >= 200`).
    let stream = builder
        .add_batch_predicate(Arc::new(IdRangePredicate {
            field_indices: [0],
            min_inclusive: 0,
            max_exclusive: 200,
        }))
        .with_batch_size(64)
        .build()
        .unwrap();
    recorded_ranges.lock().unwrap().clear();

    let got_batches = collect_stream(stream).await.unwrap();
    let got = concat_batches(&schema, &got_batches);

    // Verify RG 1's payload columns were never fetched.
    let fetched = recorded_ranges.lock().unwrap();
    for (col, payload_range) in &rg1_payload_ranges {
        assert!(
            !fetched.iter().any(|r| ranges_overlap(r, payload_range)),
            "expected RG 1 payload column {col} range {payload_range:?} to never be fetched, \
             but recorded ranges were {fetched:?}"
        );
    }

    // Compare output against `arrow-rs`.
    let arrow_all = read_arrow_rs(file_bytes, 64);
    let ids = arrow_all
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    let mask: BooleanArray = (0..ids.len()).map(|i| Some(ids.value(i) < 200)).collect();
    let expected = arrow_select::filter::filter_record_batch(&arrow_all, &mask).unwrap();
    assert_eq!(got, expected);
}

#[tokio::test]
async fn async_two_phase_fetches_only_surviving_payload_pages() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("payload", DataType::Utf8, false),
        Field::new("tag", DataType::Utf8, false),
    ]));
    let n = 2_000_usize;
    let ids = Int32Array::from_iter_values((0..n).map(|i| i32::try_from(i).unwrap()));
    let payloads = StringArray::from_iter_values(
        (0..n).map(|i| format!("payload-{i:06}-{}", "x".repeat(256))),
    );
    let tags = ["alpha", "beta", "gamma", "delta"];
    let tag_arr = StringArray::from_iter_values((0..n).map(|i| tags[i % tags.len()]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(ids), Arc::new(payloads), Arc::new(tag_arr)],
    )
    .unwrap();

    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(n))
        .set_write_batch_size(100)
        .set_data_page_row_count_limit(100)
        .set_dictionary_enabled(true)
        .set_column_dictionary_enabled("id".into(), false)
        .set_column_dictionary_enabled("payload".into(), false)
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let file_bytes = write_batches(&[batch], props);

    let (reader, _, bytes_read) = RecordingAsyncReader::new(file_bytes.clone());
    let builder = ParquetRecordBatchStreamBuilder::try_new(reader)
        .await
        .unwrap();
    let rg0_decoder = RowGroupDecoder::try_new(
        Arc::new(builder.plan().clone()),
        Arc::new(builder.parquet_schema().clone()),
        builder.metadata(),
        0,
        &Limits::new(),
    )
    .unwrap();
    let full_payload_chunk_size = rg0_decoder
        .chunk_ranges()
        .find(|(col, _)| *col == 1)
        .map(|(_, r)| r.end - r.start)
        .unwrap();

    // Select 10 rows located within a single 100-row page (page 10 of 20).
    let stream = builder
        .add_batch_predicate(Arc::new(IdRangePredicate {
            field_indices: [0],
            min_inclusive: 1010,
            max_exclusive: 1020,
        }))
        .with_batch_size(64)
        .build()
        .unwrap();
    bytes_read.store(0, Ordering::Relaxed);

    let got_batches = collect_stream(stream).await.unwrap();
    let got = concat_batches(&schema, &got_batches);
    assert_eq!(got.num_rows(), 10);

    let fetched = bytes_read.load(Ordering::Relaxed);
    assert!(
        fetched < full_payload_chunk_size,
        "expected two-phase page-pruned fetch ({fetched} bytes) to be strictly less than \
         full payload chunk size ({full_payload_chunk_size} bytes)"
    );

    // Compare output against `arrow-rs` exactly.
    let arrow_all = read_arrow_rs(file_bytes, 64);
    let arrow_ids = arrow_all
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    let mask: BooleanArray = (0..arrow_ids.len())
        .map(|i| {
            let v = arrow_ids.value(i);
            Some((1010..1020).contains(&v))
        })
        .collect();
    let expected = arrow_select::filter::filter_record_batch(&arrow_all, &mask).unwrap();
    assert_eq!(got, expected);
}

#[tokio::test]
async fn async_morsel_partitioning_matches_full_scan_and_prunes_bytes() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("payload", DataType::Utf8, false),
        Field::new("tag", DataType::Utf8, false),
    ]));
    let n = 1_200_usize;
    let ids = Int32Array::from_iter_values((0..n).map(|i| i32::try_from(i).unwrap()));
    let payloads = StringArray::from_iter_values(
        (0..n).map(|i| format!("payload-{i:06}-{}", "x".repeat(256))),
    );
    let tags = ["alpha", "beta", "gamma", "delta"];
    let tag_arr = StringArray::from_iter_values((0..n).map(|i| tags[i % tags.len()]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(ids), Arc::new(payloads), Arc::new(tag_arr)],
    )
    .unwrap();

    for with_page_index in [true, false] {
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(n))
            .set_write_batch_size(100)
            .set_data_page_row_count_limit(100)
            .set_dictionary_enabled(true)
            .set_column_dictionary_enabled("id".into(), false)
            .set_column_dictionary_enabled("payload".into(), false)
            .set_statistics_enabled(if with_page_index {
                EnabledStatistics::Page
            } else {
                EnabledStatistics::Chunk
            })
            .build();
        let file_bytes = write_batches(std::slice::from_ref(&batch), props);
        let expected = read_arrow_rs(file_bytes.clone(), 128);

        let morsels = plan_row_group_morsels(0, n as u64, None, 250);
        let stream = ParquetRecordBatchStreamBuilder::try_new(file_bytes.clone())
            .await
            .unwrap()
            .with_batch_size(97)
            .with_morsels(morsels.clone())
            .build()
            .unwrap();
        let got = concat_batches(&schema, &collect_stream(stream).await.unwrap());
        assert_eq!(got, expected);

        if with_page_index {
            // Single morsel fetches strictly fewer bytes than full row group.
            let (full_reader, full_bytes, _) = CountingAsyncReader::new(file_bytes.clone(), false);
            let full_builder = ParquetRecordBatchStreamBuilder::try_new(full_reader)
                .await
                .unwrap();
            full_bytes.store(0, Ordering::Relaxed);
            drop(collect_stream(full_builder.build().unwrap()).await.unwrap());
            let full_fetched = full_bytes.load(Ordering::Relaxed);

            let (morsel_reader, morsel_bytes, _) =
                CountingAsyncReader::new(file_bytes.clone(), false);
            let morsel_builder = ParquetRecordBatchStreamBuilder::try_new(morsel_reader)
                .await
                .unwrap();
            morsel_bytes.store(0, Ordering::Relaxed);
            let morsel_out = collect_stream(
                morsel_builder
                    .with_morsels(vec![RowGroupMorsel::new(0, 400..500)])
                    .build()
                    .unwrap(),
            )
            .await
            .unwrap();
            let morsel_fetched = morsel_bytes.load(Ordering::Relaxed);
            assert_eq!(concat_batches(&schema, &morsel_out).num_rows(), 100);
            assert!(
                morsel_fetched < full_fetched / 2,
                "expected async morsel ({morsel_fetched} bytes) to fetch strictly fewer bytes \
                 than full RG ({full_fetched} bytes)"
            );
        }
    }
}

#[tokio::test]
async fn async_morsels_with_two_phase_deferred_filter_and_batch_predicate() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("payload", DataType::Utf8, false),
        Field::new("tag", DataType::Utf8, false),
    ]));
    let n = 1_000_usize;
    let ids = Int32Array::from_iter_values((0..n).map(|i| i32::try_from(i).unwrap()));
    let payloads = StringArray::from_iter_values(
        (0..n).map(|i| format!("payload-{i:06}-{}", "y".repeat(128))),
    );
    let tags = ["alpha", "beta", "gamma", "delta"];
    let tag_arr = StringArray::from_iter_values((0..n).map(|i| tags[i % tags.len()]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(ids), Arc::new(payloads), Arc::new(tag_arr)],
    )
    .unwrap();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(n))
        .set_write_batch_size(100)
        .set_data_page_row_count_limit(100)
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let file_bytes = write_batches(&[batch], props);

    // Combine morsels + deferred RowFilter + BatchPredicate in two-phase async mode.
    let filter =
        RowFilter::single(ColumnFilter::gt_eq("id", 150_i32)).and(ColumnFilter::lt("id", 850_i32));
    let stream = ParquetRecordBatchStreamBuilder::try_new(file_bytes.clone())
        .await
        .unwrap()
        .with_batch_size(64)
        .with_morsels(vec![
            RowGroupMorsel::new(0, 0..300),
            RowGroupMorsel::new(0, 300..700),
            RowGroupMorsel::new(0, 700..1000),
        ])
        .with_filter(&filter)
        .unwrap()
        .add_batch_predicate(Arc::new(IdRangePredicate {
            field_indices: [0],
            min_inclusive: 250,
            max_exclusive: 750,
        }))
        .build()
        .unwrap();
    let got = concat_batches(&schema, &collect_stream(stream).await.unwrap());
    let got_ids = got.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    assert_eq!(got_ids.values(), &(250..750_i32).collect::<Vec<_>>());

    // Async validation errors.
    let rg_err = ParquetRecordBatchStreamBuilder::try_new(file_bytes.clone())
        .await
        .unwrap()
        .with_morsels(vec![RowGroupMorsel::new(3, 0..10)])
        .build()
        .unwrap_err();
    assert!(matches!(rg_err, ArrowError::InvalidRowGroup { .. }));

    let inv_err = ParquetRecordBatchStreamBuilder::try_new(file_bytes)
        .await
        .unwrap()
        .with_morsels(vec![RowGroupMorsel::new(
            0,
            Range {
                start: 500,
                end: 400,
            },
        )])
        .build()
        .unwrap_err();
    assert!(matches!(inv_err, ArrowError::InvalidRowSelection { .. }));
}

#[tokio::test]
async fn async_ergonomic_builders_and_sources() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("tag", DataType::Utf8, false),
    ]));
    let n = 100_usize;
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from_iter_values(
                (0..n).map(|i| i32::try_from(i).unwrap()),
            )),
            Arc::new(StringArray::from_iter_values(
                (0..n).map(|i| format!("t-{i}")),
            )),
        ],
    )
    .unwrap();
    let file_bytes = write_batches(&[batch], WriterProperties::builder().build());

    // `batch_size == 0` returns `ArrowError::InvalidBatchSize`.
    let zero_err = ParquetRecordBatchStreamBuilder::try_new(file_bytes.clone())
        .await
        .unwrap()
        .with_batch_size(0)
        .build()
        .unwrap_err();
    assert!(matches!(
        zero_err,
        ArrowError::InvalidBatchSize { batch_size: 0 }
    ));

    // `add_batch_predicate` before `with_projection` succeeds.
    let reordered_stream = ParquetRecordBatchStreamBuilder::try_new(file_bytes.clone())
        .await
        .unwrap()
        .add_batch_predicate(Arc::new(IdRangePredicate {
            field_indices: [0],
            min_inclusive: 10,
            max_exclusive: 20,
        }))
        .with_projection(&Projection::names(["id", "tag"]))
        .unwrap()
        .build()
        .unwrap();
    let reordered_schema = Arc::clone(reordered_stream.arrow_schema());
    let reordered = concat_batches(
        &reordered_schema,
        &collect_stream(reordered_stream).await.unwrap(),
    );
    assert_eq!(reordered.num_rows(), 10);

    // `AsyncFileReader` for `Vec<u8>` and `Arc<[u8]>`.
    let vec_stream = ParquetRecordBatchStreamBuilder::try_new(file_bytes.to_vec())
        .await
        .unwrap()
        .with_row_groups([0_u32])
        .build()
        .unwrap();
    let vec_got = concat_batches(&schema, &collect_stream(vec_stream).await.unwrap());
    assert_eq!(vec_got.num_rows(), n);

    let arc_bytes: Arc<[u8]> = Arc::from(file_bytes.as_ref());
    let arc_stream = ParquetRecordBatchStreamBuilder::try_new(arc_bytes)
        .await
        .unwrap()
        .build()
        .unwrap();
    let arc_got = concat_batches(&schema, &collect_stream(arc_stream).await.unwrap());
    assert_eq!(arc_got, vec_got);
}

struct RangeRecordingAsyncReader {
    inner: Bytes,
    ranges: Arc<Mutex<Vec<Range<u64>>>>,
    batch_calls: Arc<AtomicU64>,
}

impl RangeRecordingAsyncReader {
    fn new(inner: Bytes) -> (Self, Arc<Mutex<Vec<Range<u64>>>>, Arc<AtomicU64>) {
        let ranges = Arc::new(Mutex::new(Vec::new()));
        let batch_calls = Arc::new(AtomicU64::new(0));
        (
            Self {
                inner,
                ranges: Arc::clone(&ranges),
                batch_calls: Arc::clone(&batch_calls),
            },
            ranges,
            batch_calls,
        )
    }
}

impl AsyncFileReader for RangeRecordingAsyncReader {
    fn len(&self) -> u64 {
        self.inner.len() as u64
    }

    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, Result<Bytes, ArrowError>> {
        self.ranges.lock().unwrap().push(range.clone());
        self.inner.get_bytes(range)
    }

    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, Result<Vec<Bytes>, ArrowError>> {
        self.batch_calls.fetch_add(1, Ordering::Relaxed);
        self.ranges.lock().unwrap().extend(ranges.iter().cloned());
        self.inner.get_byte_ranges(ranges)
    }
}

fn build_multi_page_async_fixture() -> (Arc<Schema>, Bytes) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let n = 1200_usize;
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from_iter_values(
                (0..n).map(|i| i32::try_from(i).unwrap()),
            )),
            Arc::new(StringArray::from_iter_values((0..n).map(|i| {
                format!("payload-row-{i:05}-padding-for-multi-page-splits")
            }))),
        ],
    )
    .unwrap();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(n))
        .set_data_page_row_count_limit(100)
        .set_write_batch_size(100)
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    (schema, write_batches(&[batch], props))
}

#[tokio::test]
async fn parquet_file_open_async_and_from_file_avoids_duplicate_footer_reads() {
    let (schema, file_bytes) = build_multi_page_async_fixture();

    // Open footer once via `ParquetFile::open_async`.
    let (mut open_reader, open_bytes, _) = CountingAsyncReader::new(file_bytes.clone(), false);
    let file = ParquetFile::open_async(&mut open_reader, &parkay_arrow::ArrowReaderOptions::new())
        .await
        .unwrap();
    assert!(open_bytes.load(Ordering::Relaxed) > 0);
    assert_eq!(file.row_group_count(), 1);
    assert_eq!(file.arrow_schema(), &schema);

    // Plan morsels using `from_file` with zero extra footer I/O.
    let (plan_reader, plan_bytes, plan_range_calls) =
        CountingAsyncReader::new(file_bytes.clone(), false);
    let mut plan_builder = ParquetRecordBatchStreamBuilder::from_file(plan_reader, file.clone());
    assert_eq!(
        plan_bytes.load(Ordering::Relaxed),
        0,
        "from_file must not perform any footer I/O"
    );
    let morsels = plan_builder.plan_morsels(300).await.unwrap();
    assert!(morsels.len() >= 3, "expected >= 3 morsels, got {morsels:?}");
    assert_eq!(
        plan_range_calls.load(Ordering::Relaxed),
        1,
        "plan_morsels should fetch driving OffsetIndex in a single batched call"
    );

    // Execute each morsel via `from_file` and verify zero footer I/O before `build()`.
    let mut all_batches = Vec::new();
    for morsel in &morsels {
        let (worker_reader, worker_bytes, _) = CountingAsyncReader::new(file_bytes.clone(), true);
        let builder = ParquetRecordBatchStreamBuilder::from_file(worker_reader, file.clone())
            .with_morsels(vec![morsel.clone()]);
        assert_eq!(worker_bytes.load(Ordering::Relaxed), 0);
        let stream = builder.build().unwrap();
        all_batches.extend(collect_stream(stream).await.unwrap());
    }

    let expected = concat_batches(
        &schema,
        &collect_stream(
            ParquetRecordBatchStreamBuilder::from_file(file_bytes, file)
                .build()
                .unwrap(),
        )
        .await
        .unwrap(),
    );
    let got = concat_batches(&schema, &all_batches);
    assert_eq!(got, expected);
}

#[tokio::test]
async fn async_with_byte_range_caches_driving_offset_index_and_partitions_cleanly() {
    let (schema, file_bytes) = build_multi_page_async_fixture();
    let file_size = file_bytes.len() as u64;
    let file = ParquetFile::open(&file_bytes, &parkay_arrow::ArrowReaderOptions::new()).unwrap();

    let expected = concat_batches(
        &schema,
        &collect_stream(
            ParquetRecordBatchStreamBuilder::from_file(file_bytes.clone(), file.clone())
                .build()
                .unwrap(),
        )
        .await
        .unwrap(),
    );

    for partitions in [1_u64, 2, 3, 5, 8] {
        let mut all_batches = Vec::new();
        for part in 0..partitions {
            let start = (part * file_size) / partitions;
            let end = ((part + 1) * file_size) / partitions;

            let (rec_reader, recorded, batch_calls) =
                RangeRecordingAsyncReader::new(file_bytes.clone());
            let builder = ParquetRecordBatchStreamBuilder::from_file(rec_reader, file.clone())
                .with_byte_range(start..end)
                .await
                .unwrap();

            // `with_byte_range` issues at most one batched `get_byte_ranges` call.
            assert!(batch_calls.load(Ordering::Relaxed) <= 1);
            let oi_ranges_fetched: Vec<Range<u64>> = recorded.lock().unwrap().clone();
            recorded.lock().unwrap().clear();

            let stream = builder.build().unwrap();
            let batches = collect_stream(stream).await.unwrap();

            // Verify none of the driving OffsetIndex ranges fetched in `with_byte_range`
            // were re-fetched during the scan.
            let scan_ranges = recorded.lock().unwrap().clone();
            for oi_range in &oi_ranges_fetched {
                assert!(
                    !scan_ranges.contains(oi_range),
                    "driving OffsetIndex range {oi_range:?} was fetched twice \
                     (partitions={partitions}, part={part})"
                );
            }
            all_batches.extend(batches);
        }

        let got = concat_batches(&schema, &all_batches);
        assert_eq!(
            got, expected,
            "async byte-range partition union mismatch for {partitions} partitions"
        );
    }
}

/// `AsyncFileReader` wrapper enforcing strict HTTP/object-store range invariants:
/// every `get_bytes` and `get_byte_ranges` range must satisfy `start < end`, and
/// `get_byte_ranges` must never be invoked with an empty slice.
struct StrictNonEmptyRangeAsyncReader {
    inner: Bytes,
    range_calls: Arc<AtomicU64>,
}

impl StrictNonEmptyRangeAsyncReader {
    fn new(inner: Bytes) -> (Self, Arc<AtomicU64>) {
        let range_calls = Arc::new(AtomicU64::new(0));
        (
            Self {
                inner,
                range_calls: Arc::clone(&range_calls),
            },
            range_calls,
        )
    }
}

impl AsyncFileReader for StrictNonEmptyRangeAsyncReader {
    fn len(&self) -> u64 {
        self.inner.len() as u64
    }

    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, Result<Bytes, ArrowError>> {
        assert!(
            range.start < range.end,
            "get_bytes called with empty or inverted range: {range:?}"
        );
        self.inner.get_bytes(range)
    }

    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, Result<Vec<Bytes>, ArrowError>> {
        assert!(
            !ranges.is_empty(),
            "get_byte_ranges called with empty range list"
        );
        for range in &ranges {
            assert!(
                range.start < range.end,
                "get_byte_ranges called with empty or inverted range: {range:?}"
            );
        }
        self.range_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.get_byte_ranges(ranges)
    }
}

/// Builds a Parquet file with one `INT32` column (`a`) and one row group per slice in
/// `row_groups`; an empty slice produces a genuine `num_rows == 0` row group whose column
/// chunk has `compressed_size == 0`.
fn build_int32_row_groups_fixture(row_groups: &[&[i32]]) -> Bytes {
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;

    let parquet_schema =
        Arc::new(parse_message_type("message root { REQUIRED INT32 a; }").unwrap());
    let mut file = Vec::new();
    let mut writer = SerializedFileWriter::new(
        &mut file,
        parquet_schema,
        Arc::new(WriterProperties::builder().build()),
    )
    .unwrap();
    for values in row_groups {
        let mut rg = writer.next_row_group().unwrap();
        let mut col = rg.next_column().unwrap().unwrap();
        col.typed::<parquet::data_type::Int32Type>()
            .write_batch(values, None, None)
            .unwrap();
        col.close().unwrap();
        rg.close().unwrap();
    }
    writer.close().unwrap();
    Bytes::from(file)
}

#[tokio::test]
async fn async_stream_skips_empty_row_groups_without_empty_byte_ranges() {
    // 1. File containing ONLY a single empty row group (`num_rows == 0`).
    let only_empty_bytes = build_int32_row_groups_fixture(&[&[]]);
    for prefetch in [true, false] {
        let (reader, range_calls) = StrictNonEmptyRangeAsyncReader::new(only_empty_bytes.clone());
        let builder = ParquetRecordBatchStreamBuilder::try_new(reader)
            .await
            .unwrap();
        assert_eq!(builder.metadata().row_group_count(), 1);
        assert_eq!(builder.metadata().row_group_row_count(0), Some(0));

        let stream = builder.with_prefetch_row_groups(prefetch).build().unwrap();
        let batches = collect_stream(stream).await.unwrap();
        assert!(
            batches.is_empty(),
            "expected zero batches for only-empty-RG file (prefetch={prefetch})"
        );
        assert_eq!(
            range_calls.load(Ordering::Relaxed),
            0,
            "expected zero get_byte_ranges calls for only-empty-RG file (prefetch={prefetch})"
        );
    }

    // 2. File containing `[empty RG, non-empty RG, empty RG]`.
    let mixed_bytes = build_int32_row_groups_fixture(&[&[], &[10, 20, 30, 40], &[]]);
    for prefetch in [true, false] {
        let (reader, range_calls) = StrictNonEmptyRangeAsyncReader::new(mixed_bytes.clone());
        let builder = ParquetRecordBatchStreamBuilder::try_new(reader)
            .await
            .unwrap();
        assert_eq!(builder.metadata().row_group_count(), 3);
        assert_eq!(builder.metadata().row_group_row_count(0), Some(0));
        assert_eq!(builder.metadata().row_group_row_count(1), Some(4));
        assert_eq!(builder.metadata().row_group_row_count(2), Some(0));

        let schema = Arc::clone(builder.arrow_schema());
        let stream = builder
            .with_batch_size(2)
            .with_prefetch_row_groups(prefetch)
            .build()
            .unwrap();
        let batches = collect_stream(stream).await.unwrap();
        let got = concat_batches(&schema, &batches);
        assert_eq!(got.num_rows(), 4);
        let got_values = got.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
        assert_eq!(got_values.values(), &[10, 20, 30, 40]);
        assert_eq!(
            range_calls.load(Ordering::Relaxed),
            1,
            "expected exactly 1 get_byte_ranges call for the single non-empty RG (prefetch={prefetch})"
        );
    }
}

#[tokio::test]
async fn async_with_offset_and_limit_matches_sync_and_skips_io_on_zero_limit() {
    let file_bytes = build_multi_rg_fixture(4, 50);
    let filter = RowFilter::single(ColumnFilter::gt_eq("id", 30_i32));

    for (offset, limit, use_filter) in [
        (0, Some(0), false),
        (0, Some(0), true),
        (65, Some(70), false),
        (175, None, false),
        (250, Some(10), false),
        (15, Some(40), true),
        (160, Some(20), true),
    ] {
        let mut sync_builder = ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone())
            .unwrap()
            .with_batch_size(19)
            .with_offset(offset);
        if let Some(lim) = limit {
            sync_builder = sync_builder.with_limit(lim);
        }
        if use_filter {
            sync_builder = sync_builder.with_filter(&filter).unwrap();
        }
        let schema = Arc::clone(sync_builder.arrow_schema());
        let sync_batches: Vec<RecordBatch> = sync_builder
            .build()
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        let expected = concat_batches(&schema, &sync_batches);

        for prefetch in [true, false] {
            let (counting, _bytes_read, range_calls) =
                CountingAsyncReader::new(file_bytes.clone(), false);
            let mut async_builder = ParquetRecordBatchStreamBuilder::try_new(counting)
                .await
                .unwrap()
                .with_batch_size(19)
                .with_prefetch_row_groups(prefetch)
                .with_offset(offset);
            if let Some(lim) = limit {
                async_builder = async_builder.with_limit(lim);
            }
            if use_filter {
                async_builder = async_builder.with_filter(&filter).unwrap();
            }
            range_calls.store(0, Ordering::Relaxed);
            let stream = async_builder.build().unwrap();
            let async_batches = collect_stream(stream).await.unwrap();
            let got = concat_batches(&schema, &async_batches);
            assert_eq!(
                got, expected,
                "async/sync mismatch for offset={offset} limit={limit:?} filter={use_filter} prefetch={prefetch}"
            );
            if limit == Some(0) {
                assert_eq!(range_calls.load(Ordering::Relaxed), 0);
            }
        }
    }
}

fn build_mixed_dict_zstd_fixture() -> (Arc<Schema>, Bytes) {
    use parquet::basic::{Compression, ZstdLevel};

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("tag", DataType::Utf8, true),
        Field::new("gate", DataType::Int32, false),
    ]));
    let mut input_batches = Vec::new();
    for rg in 0_i64..8 {
        let base = rg * 100;
        let ids = Int64Array::from_iter_values(base..base + 100);
        let tags = StringArray::from_iter((0_i64..100).map(|i| {
            if i % 11 == 0 {
                None
            } else if rg % 2 == 0 {
                // Low-cardinality dictionary-encoded RG with per-RG distinct palette.
                Some(format!("rg{rg}-dict-{}", i % 4))
            } else {
                // High-cardinality fallback-to-PLAIN RG.
                Some(format!(
                    "rg{rg}-plain-unique-{i:04}-padding-0123456789abcdef"
                ))
            }
        }));
        let gates = Int32Array::from_iter_values((0_i32..100).map(|i| {
            if rg == 3 || rg == 6 {
                // Completely pruned by `gate >= 10` Stage 4a filter.
                0
            } else {
                i % 20
            }
        }));
        input_batches.push(
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(ids), Arc::new(tags), Arc::new(gates)],
            )
            .unwrap(),
        );
    }
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(100))
        .set_dictionary_page_size_limit(512)
        .set_dictionary_enabled(true)
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    (schema, write_batches(&input_batches, props))
}

#[tokio::test]
async fn multi_rg_zstd_reuse_across_mixed_dict_and_filters() {
    use parkay_arrow::ArrowReaderOptions;

    // 8 row groups mixing dictionary-encoded and fallback-to-plain chunks under Zstd,
    // verifying recycled Codecs, ColumnReaders, and scratch buffers leak no state across RGs
    // in sync, async-non-prefetch, and async-prefetch modes (including Stage 4a & 4b filters
    // that completely prune some row groups).
    let (schema, file_bytes) = build_mixed_dict_zstd_fixture();

    // Unfiltered parity vs arrow-rs under both Materialize and Preserve dictionary policies.
    let arrow_expected = read_arrow_rs(file_bytes.clone(), 37);
    let sync_default: Vec<RecordBatch> =
        ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone())
            .unwrap()
            .with_batch_size(37)
            .build()
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
    assert_eq!(concat_batches(&schema, &sync_default), arrow_expected);

    // Combined Stage 4a (non-projected `gate >= 10`) + Stage 4b (projected `id >= 50`)
    // under both Materialize and Preserve policies, comparing sync vs async (prefetch true/false).
    let filter = RowFilter::single(ColumnFilter::gt_eq("gate", 10_i32))
        .and(ColumnFilter::gt_eq("id", 50_i64));
    let proj = Projection::names(["id", "tag"]);

    for policy in [DictionaryPolicy::Materialize, DictionaryPolicy::Preserve] {
        let opts = ArrowReaderOptions::new()
            .with_schema_options(ArrowSchemaOptions::new().with_dictionary_policy(policy));
        let sync_builder =
            ParquetRecordBatchReaderBuilder::try_new_with_options(file_bytes.clone(), opts.clone())
                .unwrap()
                .with_projection(&proj)
                .unwrap()
                .with_filter(&filter)
                .unwrap()
                .with_batch_size(29);
        let out_schema = Arc::clone(sync_builder.arrow_schema());
        let sync_batches: Vec<RecordBatch> = sync_builder
            .build()
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        let expected = concat_batches(&out_schema, &sync_batches);
        assert!(expected.num_rows() > 0);

        for prefetch in [false, true] {
            let async_batches = collect_stream(
                ParquetRecordBatchStreamBuilder::try_new_with_options(
                    file_bytes.clone(),
                    opts.clone(),
                )
                .await
                .unwrap()
                .with_projection(&proj)
                .unwrap()
                .with_filter(&filter)
                .unwrap()
                .with_batch_size(29)
                .with_prefetch_row_groups(prefetch)
                .build()
                .unwrap(),
            )
            .await
            .unwrap();
            assert_eq!(
                concat_batches(&out_schema, &async_batches),
                expected,
                "mismatch for policy={policy:?} prefetch={prefetch}"
            );
        }
    }
}

#[tokio::test]
async fn stage4a_fetches_page_pruned_ranges_and_reorders_cheaper_filters_first() {
    let rows = 16_000_usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Int64, false),
        Field::new("status", DataType::Utf8, false),
        Field::new("payload", DataType::Int64, false),
    ]));
    let key = Int64Array::from_iter_values((0..rows).map(|i| i64::try_from(i).unwrap()));
    let status = StringArray::from_iter_values((0..rows).map(|i| {
        if i % 4 == 0 {
            format!("hot-status-record-padding-{i:08}-0123456789abcdef")
        } else {
            format!("cold-status-record-padding-{i:08}-0123456789abcdef")
        }
    }));
    let payload = Int64Array::from_iter_values((0..rows).map(|i| i64::try_from(i * 3).unwrap()));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(key), Arc::new(status), Arc::new(payload)],
    )
    .unwrap();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(rows))
        .set_data_page_size_limit(4 * 1024)
        .set_data_page_row_count_limit(500)
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let file_bytes = write_batches(&[batch], props);
    let file = ParquetFile::open(&file_bytes, &parkay_arrow::ArrowReaderOptions::new()).unwrap();

    // Non-projected `status` registered BEFORE `key`; Stage 3 prunes ~97% of pages via `key`,
    // and Stage 4a must fetch only the surviving pages of `status` instead of its full chunk.
    let filter = RowFilter::single(ColumnFilter::starts_with("status", b"hot-".to_vec()))
        .and(ColumnFilter::gt_eq("key", 15_500_i64));
    let proj = Projection::names(["payload"]);

    let (counting, bytes_read, _calls) = CountingAsyncReader::new(file_bytes.clone(), false);
    let builder = ParquetRecordBatchStreamBuilder::from_file(counting, file.clone())
        .with_coalesce_config(parkay_arrow::CoalesceConfig::new().with_max_gap_bytes(0))
        .with_projection(&proj)
        .unwrap()
        .with_filter(&filter)
        .unwrap();
    let out_schema = Arc::clone(builder.arrow_schema());
    let async_batches = collect_stream(builder.build().unwrap()).await.unwrap();
    let async_concat = concat_batches(&out_schema, &async_batches);
    assert_eq!(async_concat.num_rows(), 125); // 500 rows (15500..16000) / 4

    // Sync reader must produce identical results.
    let sync_batches: Vec<RecordBatch> =
        ParquetRecordBatchReaderBuilder::from_file(file_bytes.clone(), file)
            .with_projection(&proj)
            .unwrap()
            .with_filter(&filter)
            .unwrap()
            .build()
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
    assert_eq!(concat_batches(&out_schema, &sync_batches), async_concat);

    let fetched = bytes_read.load(Ordering::Relaxed);
    let total_file = file_bytes.len() as u64;
    assert!(
        fetched < total_file / 4,
        "Stage 4a page-pruned fetch read {fetched} bytes out of {total_file} (expected < {})",
        total_file / 4
    );
}

#[tokio::test]
async fn stage4a_reordering_skips_expensive_string_column_when_cheap_int_eliminates_rg() {
    let rows = 8_000_usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("big_text", DataType::Utf8, false),
        Field::new("gate", DataType::Int64, false),
        Field::new("out", DataType::Int64, false),
    ]));
    let big_text = StringArray::from_iter_values((0..rows).map(|i| {
        format!("large-unprojected-text-row-{i:08}-padding-0123456789abcdef-0123456789abcdef")
    }));
    // All even numbers in 0..16000: `gate == 5001` passes Stage 1 stats (0 <= 5001 <= 15998)
    // but matches zero rows at Stage 4a!
    let gate = Int64Array::from_iter_values((0..rows).map(|i| i64::try_from(i * 2).unwrap()));
    let out = Int64Array::from_iter_values((0..rows).map(|i| i64::try_from(i).unwrap()));
    let batch = RecordBatch::try_new(
        schema,
        vec![Arc::new(big_text), Arc::new(gate), Arc::new(out)],
    )
    .unwrap();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(rows))
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .build();
    let file_bytes = write_batches(&[batch], props);
    let file = ParquetFile::open(&file_bytes, &parkay_arrow::ArrowReaderOptions::new()).unwrap();

    // Register expensive `big_text LIKE` FIRST and cheap `gate = 5001` SECOND.
    let filter = RowFilter::single(ColumnFilter::like("big_text", b"%needle%".to_vec()))
        .and(ColumnFilter::eq("gate", 5_001_i64));
    let proj = Projection::names(["out"]);

    let (counting, bytes_read, _calls) = CountingAsyncReader::new(file_bytes.clone(), false);
    let stream = ParquetRecordBatchStreamBuilder::from_file(counting, file)
        .with_projection(&proj)
        .unwrap()
        .with_filter(&filter)
        .unwrap()
        .build()
        .unwrap();
    let batches = collect_stream(stream).await.unwrap();
    assert_eq!(batches.len(), 0);

    // `big_text` dominates the file size; evaluating `gate` first skips fetching `big_text`.
    let fetched = bytes_read.load(Ordering::Relaxed);
    let total_file = file_bytes.len() as u64;
    assert!(
        fetched < total_file / 4,
        "reordered Stage 4a should skip big_text; fetched {fetched} of {total_file} bytes"
    );
}

#[tokio::test]
async fn with_byte_range_skips_driving_offset_index_on_stage1_pruned_row_group() {
    let (_schema, file_bytes) = build_multi_page_async_fixture();
    let file_size = file_bytes.len() as u64;
    let file = ParquetFile::open(&file_bytes, &parkay_arrow::ArrowReaderOptions::new()).unwrap();

    // Predicate strictly outside the file's `id` (`Int32`) range: Stage 1 stats prune every RG.
    let filter = RowFilter::single(ColumnFilter::gt("id", 999_999_i32));

    let (rec_reader, recorded, batch_calls) = RangeRecordingAsyncReader::new(file_bytes.clone());
    let builder = ParquetRecordBatchStreamBuilder::from_file(rec_reader, file)
        .with_filter(&filter)
        .unwrap()
        .with_byte_range(0..(file_size / 2))
        .await
        .unwrap();

    assert_eq!(
        batch_calls.load(Ordering::Relaxed),
        0,
        "Stage 1 pruned boundary RG must not fetch driving OffsetIndex"
    );
    assert!(
        recorded.lock().unwrap().is_empty(),
        "expected zero ranges recorded during with_byte_range on pruned RG"
    );
    let batches = collect_stream(builder.build().unwrap()).await.unwrap();
    assert_eq!(batches.len(), 0);
    assert!(
        recorded.lock().unwrap().is_empty(),
        "expected zero ranges recorded during scan of pruned RG"
    );
}

#[tokio::test]
async fn stage4a_dict_encoded_page_pruned_fetches_dict_prefix_and_surviving_pages_only() {
    let rows = 16_000_usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Int64, false),
        Field::new("cat", DataType::Utf8, false),
        Field::new("payload", DataType::Int64, false),
    ]));
    let key = Int64Array::from_iter_values((0..rows).map(|i| i64::try_from(i).unwrap()));
    let cats = ["alpha", "beta", "gamma", "delta"];
    let cat = StringArray::from_iter_values((0..rows).map(|i| cats[i % cats.len()]));
    let payload = Int64Array::from_iter_values((0..rows).map(|i| i64::try_from(i).unwrap()));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(key), Arc::new(cat), Arc::new(payload)],
    )
    .unwrap();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(rows))
        .set_data_page_size_limit(512)
        .set_data_page_row_count_limit(256)
        .set_write_batch_size(128)
        .set_dictionary_enabled(false)
        .set_column_dictionary_enabled("cat".into(), true)
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let file_bytes = write_batches(&[batch], props);
    let file = ParquetFile::open(&file_bytes, &parkay_arrow::ArrowReaderOptions::new()).unwrap();

    // Select a narrow tail slice via `key` + dictionary-encoded `cat = 'gamma'` (non-projected).
    let filter = RowFilter::single(ColumnFilter::eq("cat", "gamma"))
        .and(ColumnFilter::gt_eq("key", 15_600_i64));
    let proj = Projection::names(["payload"]);

    let (counting, bytes_read, _calls) = CountingAsyncReader::new(file_bytes.clone(), false);
    let builder = ParquetRecordBatchStreamBuilder::from_file(counting, file.clone())
        .with_coalesce_config(parkay_arrow::CoalesceConfig::new().with_max_gap_bytes(0))
        .with_projection(&proj)
        .unwrap()
        .with_filter(&filter)
        .unwrap();
    let out_schema = Arc::clone(builder.arrow_schema());
    let async_batches = collect_stream(builder.build().unwrap()).await.unwrap();
    let async_concat = concat_batches(&out_schema, &async_batches);
    assert_eq!(async_concat.num_rows(), 100); // 400 rows / 4

    let sync_batches: Vec<RecordBatch> =
        ParquetRecordBatchReaderBuilder::from_file(file_bytes.clone(), file)
            .with_projection(&proj)
            .unwrap()
            .with_filter(&filter)
            .unwrap()
            .build()
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
    assert_eq!(concat_batches(&out_schema, &sync_batches), async_concat);
    assert!(
        bytes_read.load(Ordering::Relaxed) < file_bytes.len() as u64 / 4,
        "bytes_read={} file_len={}",
        bytes_read.load(Ordering::Relaxed),
        file_bytes.len()
    );
}

struct RecordingChunkReader {
    data: Bytes,
    ranges: Mutex<Vec<Range<u64>>>,
}

impl RecordingChunkReader {
    fn new(data: Bytes) -> Self {
        Self {
            data,
            ranges: Mutex::new(Vec::new()),
        }
    }

    fn take_ranges(&self) -> Vec<Range<u64>> {
        std::mem::take(&mut *self.ranges.lock().unwrap())
    }
}

impl parkay_arrow::ChunkReader for RecordingChunkReader {
    fn len(&self) -> u64 {
        self.data.len() as u64
    }

    fn get_bytes(&self, range: Range<u64>) -> Result<Bytes, ArrowError> {
        self.ranges.lock().unwrap().push(range.clone());
        Ok(self.data.slice(range.start as usize..range.end as usize))
    }
}

fn build_large_footer_fixture() -> Bytes {
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from(vec![1, 2, 3, 4]))],
    )
    .unwrap();
    // Embed >64 KiB of key-value metadata so the footer exceeds 64 KiB but fits in 512 KiB.
    let big_value = "x".repeat(96 * 1024);
    let props = WriterProperties::builder()
        .set_key_value_metadata(Some(vec![parquet::file::metadata::KeyValue::new(
            "large_meta".to_string(),
            big_value,
        )]))
        .build();
    write_batches(&[batch], props)
}

#[tokio::test]
async fn footer_prefix_only_retry_has_zero_overlap_and_default_512k_opens_in_one_read() {
    let file_bytes = build_large_footer_fixture();
    let file_len = file_bytes.len() as u64;
    assert!(
        file_len > 96 * 1024 && file_len < 512 * 1024,
        "fixture should be between 96 KiB and 512 KiB, got {file_len}"
    );

    // 1. Default 512 KiB speculative tail opens a >64 KiB footer in a single read (sync + async).
    let sync_default = RecordingChunkReader::new(file_bytes.clone());
    assert_eq!(
        ParquetFile::open(&sync_default, &parkay_arrow::ArrowReaderOptions::new())
            .unwrap()
            .metadata()
            .row_group_count(),
        1
    );
    assert_eq!(sync_default.take_ranges().len(), 1);

    let (mut async_default, async_default_ranges, _) =
        RangeRecordingAsyncReader::new(file_bytes.clone());
    assert_eq!(
        ParquetFile::open_async(&mut async_default, &parkay_arrow::ArrowReaderOptions::new())
            .await
            .unwrap()
            .metadata()
            .row_group_count(),
        1
    );
    assert_eq!(async_default_ranges.lock().unwrap().len(), 1);

    // 2. Small metadata_size_hint triggers exactly 2 reads with zero overlap:
    //    read 1 = (file_len - 16)..file_len, read 2 = footer_start..(file_len - 16).
    let small_opts = parkay_arrow::ArrowReaderOptions::new().with_metadata_size_hint(Some(16));
    assert_eq!(small_opts.metadata_size_hint(), Some(16));

    let sync_small = RecordingChunkReader::new(file_bytes.clone());
    let sync_file = ParquetFile::open(&sync_small, &small_opts).unwrap();
    assert_eq!(sync_file.metadata().row_group_count(), 1);
    let sync_reads = sync_small.take_ranges();
    assert_eq!(sync_reads.len(), 2, "expected 2 reads: {sync_reads:?}");
    assert_eq!(sync_reads[0], (file_len - 16)..file_len);
    assert_eq!(
        sync_reads[1].end, sync_reads[0].start,
        "retry must fetch only the non-overlapping prefix: {sync_reads:?}"
    );

    let (mut async_small, async_small_ranges, _) =
        RangeRecordingAsyncReader::new(file_bytes.clone());
    let async_file = ParquetFile::open_async(&mut async_small, &small_opts)
        .await
        .unwrap();
    assert_eq!(async_file.metadata().row_group_count(), 1);
    let async_reads = async_small_ranges.lock().unwrap().clone();
    assert_eq!(async_reads, sync_reads);
}

fn build_streaming_deferred_fixture(num_rgs: usize, rows_per_rg: usize) -> Bytes {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("payload", DataType::Utf8, false),
        Field::new("dict_payload", DataType::Utf8, false),
    ]));
    let cats = ["alpha-cat", "beta-cat", "gamma-cat", "delta-cat"];
    let mut batches = Vec::with_capacity(num_rgs);
    for rg in 0..num_rgs {
        let base = rg * rows_per_rg;
        let k =
            Int32Array::from_iter_values((0..rows_per_rg).map(|i| i32::try_from(i % 20).unwrap()));
        let payload = StringArray::from_iter_values(
            (0..rows_per_rg).map(|i| format!("rg{rg}-row{:06}-{}", base + i, "p".repeat(64))),
        );
        let dict_payload =
            StringArray::from_iter_values((0..rows_per_rg).map(|i| cats[(base + i) % cats.len()]));
        batches.push(
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(k), Arc::new(payload), Arc::new(dict_payload)],
            )
            .unwrap(),
        );
    }
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(rows_per_rg))
        .set_data_page_size_limit(2048)
        .set_data_page_row_count_limit(128)
        .set_write_batch_size(64)
        .set_dictionary_enabled(false)
        .set_column_dictionary_enabled("dict_payload".into(), true)
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    write_batches(&batches, props)
}

#[tokio::test]
async fn streaming_deferred_async_fetches_bounded_chunks_and_matches_sync() {
    let file_bytes = build_streaming_deferred_fixture(2, 2_000);
    let file = ParquetFile::open(&file_bytes, &parkay_arrow::ArrowReaderOptions::new()).unwrap();
    // Projected filter column `k` has values `0..20` in every page, so `k >= 10` matches 50%
    // of every page, cannot be resolved by RG/page stats, and exercises Stage 4b streaming.
    let filter = RowFilter::single(ColumnFilter::gt_eq("k", 10_i32));
    let batch_size = 64_usize;

    let sync_batches: Vec<RecordBatch> =
        ParquetRecordBatchReaderBuilder::from_file(file_bytes.clone(), file.clone())
            .with_batch_size(batch_size)
            .with_filter(&filter)
            .unwrap()
            .build()
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
    let schema = Arc::clone(file.arrow_schema());
    let expected = concat_batches(&schema, &sync_batches);
    assert_eq!(expected.num_rows(), 2_000);

    // 1. Full stream matches sync for both prefetch=true and prefetch=false, with zero
    //    duplicate byte ranges fetched across streaming chunks.
    let mut full_bytes_read = 0_u64;
    for prefetch in [false, true] {
        let (rec_reader, recorded, _calls) = RangeRecordingAsyncReader::new(file_bytes.clone());
        let stream = ParquetRecordBatchStreamBuilder::from_file(rec_reader, file.clone())
            .with_coalesce_config(parkay_arrow::CoalesceConfig::new().with_max_gap_bytes(0))
            .with_batch_size(batch_size)
            .with_prefetch_row_groups(prefetch)
            .with_filter(&filter)
            .unwrap()
            .build()
            .unwrap();
        let got = concat_batches(&schema, &collect_stream(stream).await.unwrap());
        assert_eq!(got, expected, "mismatch for prefetch={prefetch}");

        let ranges = recorded.lock().unwrap().clone();
        let total: u64 = ranges.iter().map(|r| r.end - r.start).sum();
        if !prefetch {
            full_bytes_read = total;
        }
        // Check no exact range was fetched twice (zero dict or straddling-page re-fetch).
        let mut sorted = ranges;
        sorted.sort_by_key(|r| (r.start, r.end));
        for pair in sorted.windows(2) {
            assert!(
                pair[0].end <= pair[1].start,
                "overlapping re-fetch across deferred chunks (prefetch={prefetch}): {pair:?}"
            );
        }
    }

    // 2. Pulling only the first batch of RG 0 fetches strictly less than half the RG's payload,
    //    proving Chunk 2+ payload pages are NOT fetched until consumed.
    let (counting, first_batch_bytes, _calls) = CountingAsyncReader::new(file_bytes.clone(), false);
    let mut stream = ParquetRecordBatchStreamBuilder::from_file(counting, file)
        .with_coalesce_config(parkay_arrow::CoalesceConfig::new().with_max_gap_bytes(0))
        .with_batch_size(batch_size)
        .with_prefetch_row_groups(false)
        .with_filter(&filter)
        .unwrap()
        .build()
        .unwrap();
    let first = next_item(&mut stream).await.unwrap().unwrap();
    assert!(
        first.num_rows() > 0 && first.num_rows() <= batch_size,
        "unexpected first batch size: {}",
        first.num_rows()
    );
    let bytes_after_first = first_batch_bytes.load(Ordering::Relaxed);
    assert!(
        bytes_after_first < full_bytes_read / 4,
        "expected streaming deferred first batch to fetch < 1/4 of full scan bytes: \
         first={bytes_after_first}, full={full_bytes_read}"
    );
}

fn build_metrics_test_fixture() -> Bytes {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("tag", DataType::Utf8, false),
        Field::new("val", DataType::Int32, false),
    ]));
    // 3 row groups of 600 rows each:
    // - RG 0: id in [0..600), tag in {"a", "b"}
    // - RG 1: id in [1000..1600), tag in {"c", "d"} -> pruned by Bloom on tag="needle"
    // - RG 2: id in [2000..2600), tag="needle" on even rows in tail pages -> page-pruned + pushdown
    let mut batches = Vec::new();
    for (rg, base) in [(0_i64, 0_i64), (1, 1000), (2, 2000)] {
        let ids = Int64Array::from_iter_values(base..base + 600);
        let tags = StringArray::from_iter_values((0_i64..600).map(|i| match rg {
            0 => {
                if i % 2 == 0 {
                    "a"
                } else {
                    "b"
                }
            }
            1 => {
                // min="a" <= "needle" <= "z"=max so Stage 1 RG stats pass, then Stage 2 Bloom prunes.
                if i % 2 == 0 { "a" } else { "z" }
            }
            _ => {
                if i >= 400 && i % 2 == 0 {
                    "needle"
                } else {
                    "hay"
                }
            }
        }));
        let vals = Int32Array::from_iter_values((0_i32..600).map(|i| i * 3));
        batches.push(
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(ids), Arc::new(tags), Arc::new(vals)],
            )
            .unwrap(),
        );
    }
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(600))
        .set_data_page_row_count_limit(100)
        .set_write_batch_size(50)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_bloom_filter_enabled(true)
        .build();
    write_batches(&batches, props)
}

#[tokio::test]
async fn reader_metrics_records_rg_bloom_page_pushdown_and_bytes_in_sync_and_async() {
    use parkay_arrow::ArrowReaderMetrics;

    let file_bytes = build_metrics_test_fixture();
    let filter = RowFilter::single(ColumnFilter::gt_eq("id", 1_500_i64))
        .and(ColumnFilter::eq("tag", "needle"));
    let proj = Projection::names(["id", "val"]);

    // Sync scan with metrics.
    let sync_metrics = Arc::new(ArrowReaderMetrics::new());
    let sync_batches: Vec<RecordBatch> =
        ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone())
            .unwrap()
            .with_projection(&proj)
            .unwrap()
            .with_filter(&filter)
            .unwrap()
            .with_metrics(Arc::clone(&sync_metrics))
            .build()
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
    let sync_rows: usize = sync_batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(sync_rows, 100);

    // Async scan with metrics.
    let async_metrics = Arc::new(ArrowReaderMetrics::new());
    let async_batches = collect_stream(
        ParquetRecordBatchStreamBuilder::try_new(file_bytes)
            .await
            .unwrap()
            .with_projection(&proj)
            .unwrap()
            .with_filter(&filter)
            .unwrap()
            .with_metrics(Arc::clone(&async_metrics))
            .build()
            .unwrap(),
    )
    .await
    .unwrap();
    let async_rows: usize = async_batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(async_rows, 100);

    for (label, m) in [("sync", &sync_metrics), ("async", &async_metrics)] {
        assert_eq!(
            m.row_groups_pruned_statistics(),
            1,
            "{label}: RG 0 pruned by stats"
        );
        assert_eq!(
            m.row_groups_matched_statistics(),
            2,
            "{label}: RG 1 & 2 matched stats"
        );
        assert_eq!(
            m.row_groups_pruned_bloom_filter(),
            1,
            "{label}: RG 1 pruned by bloom"
        );
        assert_eq!(
            m.row_groups_matched_bloom_filter(),
            1,
            "{label}: RG 2 matched bloom"
        );
        assert!(
            m.pages_pruned_statistics() > 0,
            "{label}: pages pruned by PageIndex"
        );
        assert!(
            m.pages_matched_statistics() > 0,
            "{label}: pages matched by PageIndex"
        );
        assert!(
            m.rows_pruned_statistics() > 0,
            "{label}: rows pruned by PageIndex"
        );
        assert_eq!(
            m.rows_matched_pushdown(),
            100,
            "{label}: rows surviving pushdown"
        );
        assert!(
            m.rows_pruned_pushdown() > 0,
            "{label}: rows pruned by pushdown"
        );
        assert!(m.bytes_scanned() > 0, "{label}: bytes_scanned recorded");
    }
}

#[tokio::test]
async fn morsel_from_ranges_selects_disjoint_rows_with_page_pruning_and_offset_limit() {
    use parkay_arrow::ArrowReaderMetrics;

    let rows = 2_000_usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let ids = Int32Array::from_iter_values((0..rows).map(|i| i32::try_from(i).unwrap()));
    let payloads =
        StringArray::from_iter_values((0..rows).map(|i| format!("row-{i:05}-{}", "x".repeat(64))));
    let batch =
        RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ids), Arc::new(payloads)]).unwrap();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(rows))
        .set_data_page_size_limit(2048)
        .set_data_page_row_count_limit(100)
        .set_write_batch_size(50)
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let file_bytes = write_batches(&[batch], props);

    let morsel = RowGroupMorsel::from_ranges(0, [5..15, 500..520, 1990..2000]);
    assert_eq!(morsel.row_count(), 40);
    assert_eq!(morsel.row_ranges(), &[5..15, 500..520, 1990..2000]);
    assert_eq!(morsel.rows(), 5..2000);

    let expected_ids: Vec<i32> = (5..15).chain(500..520).chain(1990..2000).collect();

    // Sync + async full disjoint selection with page pruning check.
    let async_metrics = Arc::new(ArrowReaderMetrics::new());
    let async_batches = collect_stream(
        ParquetRecordBatchStreamBuilder::try_new(file_bytes.clone())
            .await
            .unwrap()
            .with_coalesce_config(parkay_arrow::CoalesceConfig::new().with_max_gap_bytes(0))
            .with_morsels([morsel.clone()])
            .with_metrics(Arc::clone(&async_metrics))
            .build()
            .unwrap(),
    )
    .await
    .unwrap();
    let got_async = concat_batches(&schema, &async_batches);
    let got_ids = got_async
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    assert_eq!(got_ids.values(), expected_ids.as_slice());
    assert!(
        async_metrics.bytes_scanned() < (file_bytes.len() as u64) / 3,
        "disjoint ranges should skip middle pages via OffsetIndex: scanned={} file_len={}",
        async_metrics.bytes_scanned(),
        file_bytes.len()
    );

    // Offset + limit across disjoint ranges (`offset=8, limit=10` -> 13..15 + 500..508).
    let sync_windowed: Vec<RecordBatch> =
        ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone())
            .unwrap()
            .with_morsels([morsel])
            .with_offset(8)
            .with_limit(10)
            .build()
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
    let windowed = concat_batches(&schema, &sync_windowed);
    let windowed_ids = windowed
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    let expected_window: Vec<i32> = (13..15).chain(500..508).collect();
    assert_eq!(windowed_ids.values(), expected_window.as_slice());

    // Overlapping / unsorted ranges are rejected with InvalidRowSelection.
    let bad = RowGroupMorsel::from_ranges(0, [10..20, 15..25]);
    let err = ParquetRecordBatchReaderBuilder::try_new(file_bytes)
        .unwrap()
        .with_morsels([bad])
        .build()
        .unwrap_err();
    assert!(matches!(err, ArrowError::InvalidRowSelection { .. }));
}

fn build_virtual_row_index_fixture() -> Bytes {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("flag", DataType::Int32, false),
    ]));
    // 3 row groups with distinct sizes: 100, 150, 80 -> file offsets 0, 100, 250 (total 330).
    let rg_sizes = [100_usize, 150, 80];
    let mut batches = Vec::new();
    let mut next_id = 0_i32;
    for &size in &rg_sizes {
        let ids = Int32Array::from_iter_values(next_id..next_id + i32::try_from(size).unwrap());
        let flags = Int32Array::from_iter_values((0..size).map(|i| i32::try_from(i % 5).unwrap()));
        next_id += i32::try_from(size).unwrap();
        batches.push(
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ids), Arc::new(flags)])
                .unwrap(),
        );
    }
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(200))
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let mut buf = Vec::new();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut buf, Arc::clone(&schema), Some(props)).unwrap();
    for b in &batches {
        writer.write(b).unwrap();
        writer.flush().unwrap();
    }
    writer.close().unwrap();
    Bytes::from(buf)
}

#[tokio::test]
async fn virtual_file_row_index_and_row_group_index_accurate_across_filters_and_morsels() {
    let file_bytes = build_virtual_row_index_fixture();

    // 1. Stage 4b deferred filter (projected `flag == 0`) + virtual columns (sync & async).
    let filter = RowFilter::single(ColumnFilter::eq("flag", 0_i32));
    let sync_builder = ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone())
        .unwrap()
        .with_filter(&filter)
        .unwrap()
        .with_row_index_column("_row_idx")
        .unwrap()
        .with_row_group_index_column("_rg_idx")
        .unwrap()
        .with_batch_size(17);
    let out_schema = Arc::clone(sync_builder.arrow_schema());
    let sync_out = concat_batches(
        &out_schema,
        &sync_builder
            .build()
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap(),
    );
    let async_out = concat_batches(
        &out_schema,
        &collect_stream(
            ParquetRecordBatchStreamBuilder::try_new(file_bytes.clone())
                .await
                .unwrap()
                .with_filter(&filter)
                .unwrap()
                .with_row_index_column("_row_idx")
                .unwrap()
                .with_row_group_index_column("_rg_idx")
                .unwrap()
                .with_batch_size(17)
                .build()
                .unwrap(),
        )
        .await
        .unwrap(),
    );
    assert_eq!(sync_out, async_out);
    assert_eq!(sync_out.num_rows(), 66); // 20 + 30 + 16
    let ids = sync_out
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    let row_idxs = sync_out
        .column(2)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let rg_idxs = sync_out
        .column(3)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    for r in 0..sync_out.num_rows() {
        let id = i64::from(ids.value(r));
        assert_eq!(
            row_idxs.value(r),
            id,
            "file_row_index must match global row id"
        );
        let expected_rg = if id < 100 {
            0
        } else if id < 250 {
            1
        } else {
            2
        };
        assert_eq!(rg_idxs.value(r), expected_rg);
    }
}

#[test]
fn virtual_row_index_zero_leaf_projection_disjoint_morsels_and_duplicate_name() {
    let file_bytes = build_virtual_row_index_fixture();
    let filter = RowFilter::single(ColumnFilter::eq("flag", 0_i32));

    // Zero-Parquet-column projection with virtual columns + Stage 4a filter + disjoint morsel.
    let morsels = [
        RowGroupMorsel::from_ranges(1, [5..20, 100..115]),
        RowGroupMorsel::new(2, 0..10),
    ];
    let zero_leaf_builder = ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone())
        .unwrap()
        .with_projection(&Projection::Columns(vec![]))
        .unwrap()
        .with_morsels(morsels)
        .with_filter(&filter)
        .unwrap()
        .with_row_index_column("_row_idx")
        .unwrap()
        .with_row_group_index_column("_rg_idx")
        .unwrap();
    let zero_schema = Arc::clone(zero_leaf_builder.arrow_schema());
    let zero_out = concat_batches(
        &zero_schema,
        &zero_leaf_builder
            .build()
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap(),
    );
    let zero_rows = zero_out
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let zero_rgs = zero_out
        .column(1)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    // RG 1 offset=100: [5,10,15] + [100,105,110] -> [105,110,115,200,205,210]; RG 2 offset=250: [0,5] -> [250,255]
    assert_eq!(
        zero_rows.values(),
        &[105, 110, 115, 200, 205, 210, 250, 255]
    );
    assert_eq!(zero_rgs.values(), &[1, 1, 1, 1, 1, 1, 2, 2]);

    // 3. Duplicate column name is rejected.
    let dup_err = ParquetRecordBatchReaderBuilder::try_new(file_bytes)
        .unwrap()
        .with_row_index_column("id")
        .unwrap_err();
    assert!(matches!(dup_err, ArrowError::InvalidProjection { .. }));
}
