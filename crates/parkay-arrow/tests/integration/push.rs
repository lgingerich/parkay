//! Integration tests for the sans-I/O [`ParquetPushDecoder`] API.

use std::collections::HashSet;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_array::{BooleanArray, Int32Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use parkay_arrow::{
    ArrowError, ArrowReaderMetrics, ArrowReaderOptions, BatchPredicate, ColumnFilter,
    DynamicRowFilter, ParquetFile, ParquetPushDecoder, ParquetPushDecoderBuilder,
    ParquetRecordBatchReaderBuilder, Projection, ReadStep, RowFilter, RowGroupMorsel,
};
use parquet::file::properties::{EnabledStatistics, WriterProperties};

use crate::support::{concat_batches_or_empty, write_batches};

struct PushRun {
    batches: Vec<RecordBatch>,
    requests: Vec<Vec<Range<u64>>>,
}

fn drive_push_decoder(mut decoder: ParquetPushDecoder, data: &Bytes) -> PushRun {
    let mut batches = Vec::new();
    let mut requests = Vec::new();
    loop {
        match decoder.step().unwrap() {
            ReadStep::NeedBytes(ranges) => {
                assert!(
                    !ranges.is_empty(),
                    "NeedBytes must never ask for an empty range list"
                );
                let mut buffers = Vec::with_capacity(ranges.len());
                for range in &ranges {
                    assert!(
                        range.start < range.end,
                        "NeedBytes must never emit an empty or inverted range: {range:?}"
                    );
                    let start = usize::try_from(range.start).unwrap();
                    let end = usize::try_from(range.end).unwrap();
                    buffers.push(data.slice(start..end));
                }
                requests.push(ranges);
                decoder.feed(buffers).unwrap();
            }
            ReadStep::Batch(batch) => batches.push(batch),
            ReadStep::Finished => break,
        }
    }
    PushRun { batches, requests }
}

fn multi_rg_fixture() -> Bytes {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("tag", DataType::Utf8, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    // RG 0: id 0..100, tag = "needle" / "other"
    // RG 1: id 100..200, tag = "a" / "z" (spans "needle" min/max so Stage 1 passes, Bloom prunes)
    // RG 2: id 200..300, tag = "needle" on every 10th row
    let rg0 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(0..100)),
            Arc::new(StringArray::from_iter_values(
                (0..100).map(|i| if i % 25 == 0 { "needle" } else { "other" }),
            )),
            Arc::new(StringArray::from_iter_values(
                (0..100).map(|i| format!("payload-{i:04}")),
            )),
        ],
    )
    .unwrap();
    let rg1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(100..200)),
            Arc::new(StringArray::from_iter_values(
                (100..200).map(|i| if i % 2 == 0 { "a" } else { "z" }),
            )),
            Arc::new(StringArray::from_iter_values(
                (100..200).map(|i| format!("payload-{i:04}")),
            )),
        ],
    )
    .unwrap();
    let rg2 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(200..300)),
            Arc::new(StringArray::from_iter_values(
                (200..300).map(|i| if i % 10 == 0 { "needle" } else { "other" }),
            )),
            Arc::new(StringArray::from_iter_values(
                (200..300).map(|i| format!("payload-{i:04}")),
            )),
        ],
    )
    .unwrap();

    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(100))
        .set_write_batch_size(20)
        .set_data_page_row_count_limit(20)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_bloom_filter_enabled(true)
        .build();
    write_batches(&[rg0, rg1, rg2], props)
}

#[test]
fn push_decoder_direct_and_projected_matches_sync_reader() {
    let data = multi_rg_fixture();
    let file = ParquetFile::open(&data, &ArrowReaderOptions::new()).unwrap();
    let projection = Projection::names(["payload", "id"]);

    let expected_batches: Vec<RecordBatch> =
        ParquetRecordBatchReaderBuilder::from_file(data.clone(), file.clone())
            .with_projection(&projection)
            .unwrap()
            .with_batch_size(37)
            .build()
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();

    let decoder = ParquetPushDecoderBuilder::from_file(file, data.len() as u64)
        .with_projection(&projection)
        .unwrap()
        .with_batch_size(37)
        .build()
        .unwrap();
    let schema = Arc::clone(decoder.arrow_schema());
    let run = drive_push_decoder(decoder, &data);

    assert_ne!(run.requests.len(), 0);
    assert_eq!(
        concat_batches_or_empty(&schema, &run.batches),
        concat_batches_or_empty(&schema, &expected_batches)
    );
}

#[test]
fn push_decoder_four_stage_filter_and_metrics_match_sync_reader() {
    let data = multi_rg_fixture();
    let file = ParquetFile::open(&data, &ArrowReaderOptions::new()).unwrap();
    let filter = RowFilter::new(vec![
        ColumnFilter::gt_eq("id", 50_i64),
        ColumnFilter::eq("tag", "needle"),
    ]);

    let expected_batches: Vec<RecordBatch> =
        ParquetRecordBatchReaderBuilder::from_file(data.clone(), file.clone())
            .with_projection(&Projection::names(["id", "payload"]))
            .unwrap()
            .with_filter(&filter)
            .unwrap()
            .with_batch_size(13)
            .build()
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();

    let metrics = Arc::new(ArrowReaderMetrics::new());
    let decoder = ParquetPushDecoderBuilder::from_file(file, data.len() as u64)
        .with_projection(&Projection::names(["id", "payload"]))
        .unwrap()
        .with_filter(&filter)
        .unwrap()
        .with_batch_size(13)
        .with_metrics(Arc::clone(&metrics))
        .build()
        .unwrap();
    let schema = Arc::clone(decoder.arrow_schema());
    let run = drive_push_decoder(decoder, &data);

    assert_eq!(
        concat_batches_or_empty(&schema, &run.batches),
        concat_batches_or_empty(&schema, &expected_batches)
    );
    assert_eq!(metrics.row_groups_pruned_bloom_filter(), 1);
    assert!(metrics.pages_pruned_statistics() > 0);
    assert!(metrics.rows_pruned_pushdown() > 0);
    assert!(metrics.bytes_scanned() > 0);
}

#[derive(Debug)]
struct EvenIdPredicate {
    id_col: usize,
}

impl BatchPredicate for EvenIdPredicate {
    fn projected_field_indices(&self) -> &[usize] {
        std::slice::from_ref(&self.id_col)
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<BooleanArray, ArrowError> {
        let ids = batch.column(0).as_primitive::<Int64Type>();
        Ok(BooleanArray::from_iter(
            ids.values().iter().map(|v| Some(v % 4 == 0)),
        ))
    }
}

#[test]
fn push_decoder_streaming_deferred_chunks_and_no_duplicate_payload_fetches() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let row_count = 600_usize;
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(
                0..i64::try_from(row_count).unwrap(),
            )),
            Arc::new(StringArray::from_iter_values(
                (0..row_count).map(|i| format!("value-payload-{i:05}-padding")),
            )),
        ],
    )
    .unwrap();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(row_count))
        .set_write_batch_size(25)
        .set_data_page_row_count_limit(25)
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let data = write_batches(&[batch], props);
    let file = ParquetFile::open(&data, &ArrowReaderOptions::new()).unwrap();

    // Small batch_size = 16 -> deferred chunk budget is 64 rows, so 150 matching rows
    // stream across 3 deferred payload chunks within a single row group.
    let predicate: Arc<dyn BatchPredicate> = Arc::new(EvenIdPredicate { id_col: 0 });
    let expected_batches: Vec<RecordBatch> =
        ParquetRecordBatchReaderBuilder::from_file(data.clone(), file.clone())
            .with_batch_size(16)
            .add_batch_predicate(Arc::clone(&predicate))
            .build()
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();

    let decoder = ParquetPushDecoderBuilder::from_file(file, data.len() as u64)
        .with_batch_size(16)
        .add_batch_predicate(predicate)
        .build()
        .unwrap();
    let out_schema = Arc::clone(decoder.arrow_schema());
    let run = drive_push_decoder(decoder, &data);

    assert_eq!(
        concat_batches_or_empty(&out_schema, &run.batches),
        concat_batches_or_empty(&out_schema, &expected_batches)
    );
    // Verify streaming produced multiple NeedBytes round trips and never requested the
    // exact same byte range twice across chunk boundaries.
    assert!(
        run.requests.len() >= 3,
        "expected multi-chunk streaming deferred fetches, got {} requests",
        run.requests.len()
    );
    let mut seen: HashSet<Range<u64>> = HashSet::new();
    for req in &run.requests {
        for range in req {
            assert!(
                seen.insert(range.clone()),
                "duplicate byte range requested across streaming deferred chunks: {range:?}"
            );
        }
    }
}

#[derive(Debug)]
struct AtomicMinIdFilter {
    min_id: Arc<AtomicI64>,
}

impl DynamicRowFilter for AtomicMinIdFilter {
    fn generation(&self) -> u64 {
        self.min_id.load(Ordering::Relaxed).cast_unsigned()
    }

    fn current_filter(&self) -> Result<Option<RowFilter>, ArrowError> {
        let bound = self.min_id.load(Ordering::Relaxed);
        Ok((bound > 0).then(|| RowFilter::single(ColumnFilter::gt_eq("id", bound))))
    }
}

#[test]
fn push_decoder_dynamic_filter_tightens_between_row_groups() {
    let data = multi_rg_fixture();
    let file = ParquetFile::open(&data, &ArrowReaderOptions::new()).unwrap();
    let min_id = Arc::new(AtomicI64::new(0));
    let dynamic = Arc::new(AtomicMinIdFilter {
        min_id: Arc::clone(&min_id),
    });

    let mut decoder = ParquetPushDecoderBuilder::from_file(file, data.len() as u64)
        .with_projection(&Projection::names(["id"]))
        .unwrap()
        .with_batch_size(100)
        .with_dynamic_filter(dynamic)
        .build()
        .unwrap();

    let mut ids = Vec::new();
    loop {
        match decoder.step().unwrap() {
            ReadStep::NeedBytes(ranges) => {
                let buffers = ranges
                    .into_iter()
                    .map(|r| {
                        data.slice(
                            usize::try_from(r.start).unwrap()..usize::try_from(r.end).unwrap(),
                        )
                    })
                    .collect();
                decoder.feed(buffers).unwrap();
            }
            ReadStep::Batch(batch) => {
                let col = batch.column(0).as_primitive::<Int64Type>();
                ids.extend(col.values().iter().copied());
                // After RG 0 (ids 0..100), tighten bound to >= 250 so RG 1 is pruned and
                // RG 2 only yields 250..300.
                min_id.store(250, Ordering::Relaxed);
            }
            ReadStep::Finished => break,
        }
    }
    let expected: Vec<i64> = (0..100).chain(250..300).collect();
    assert_eq!(ids, expected);
}

#[test]
fn push_decoder_morsel_ranges_window_and_virtual_columns() {
    let data = multi_rg_fixture();
    let file = ParquetFile::open(&data, &ArrowReaderOptions::new()).unwrap();

    let morsels = vec![
        RowGroupMorsel::from_ranges(0, vec![5..10, 90..95]),
        RowGroupMorsel::new(2, 10..20),
    ];
    let decoder = ParquetPushDecoderBuilder::from_file(file.clone(), data.len() as u64)
        .with_projection(&Projection::names(["id"]))
        .unwrap()
        .with_row_index_column("_row_idx")
        .unwrap()
        .with_row_group_index_column("_rg_idx")
        .unwrap()
        .with_morsels(morsels)
        .with_offset(3)
        .with_limit(10)
        .with_batch_size(4)
        .build()
        .unwrap();
    let schema = Arc::clone(decoder.arrow_schema());
    let run = drive_push_decoder(decoder, &data);
    let combined = concat_batches_or_empty(&schema, &run.batches);

    // Selected rows before offset/limit:
    // RG 0: 5..10 (5 rows), 90..95 (5 rows) -> total 10 rows
    // RG 2: 210..220 (10 rows) -> file indices 210..220
    // After offset=3, limit=10: 8, 9, 90, 91, 92, 93, 94, 210, 211, 212
    let expected_ids = Int64Array::from(vec![8, 9, 90, 91, 92, 93, 94, 210, 211, 212]);
    let expected_rgs = Int32Array::from(vec![0, 0, 0, 0, 0, 0, 0, 2, 2, 2]);
    assert_eq!(combined.column(0).as_ref(), &expected_ids);
    assert_eq!(combined.column(1).as_ref(), &expected_ids);
    assert_eq!(combined.column(2).as_ref(), &expected_rgs);

    // Virtual-only projection (0 Parquet columns) must require ZERO NeedBytes calls.
    let virtual_only = ParquetPushDecoderBuilder::from_file(file, data.len() as u64)
        .with_projection(&Projection::Columns(Vec::new()))
        .unwrap()
        .with_row_index_column("_row_idx")
        .unwrap()
        .with_row_group_index_column("_rg_idx")
        .unwrap()
        .with_offset(98)
        .with_limit(5)
        .build()
        .unwrap();
    let v_schema = Arc::clone(virtual_only.arrow_schema());
    let v_run = drive_push_decoder(virtual_only, &data);
    assert!(
        v_run.requests.is_empty(),
        "virtual-only projection must emit zero NeedBytes requests"
    );
    let v_combined = concat_batches_or_empty(&v_schema, &v_run.batches);
    assert_eq!(
        v_combined.column(0).as_ref(),
        &Int64Array::from(vec![98, 99, 100, 101, 102])
    );
    assert_eq!(
        v_combined.column(1).as_ref(),
        &Int32Array::from(vec![0, 0, 1, 1, 1])
    );
}

#[test]
fn push_decoder_rejects_invalid_state_and_mismatched_feed_buffers() {
    let data = multi_rg_fixture();
    let file = ParquetFile::open(&data, &ArrowReaderOptions::new()).unwrap();
    let mut decoder = ParquetPushDecoderBuilder::from_file(file, data.len() as u64)
        .with_projection(&Projection::names(["id"]))
        .unwrap()
        .with_row_groups([0])
        .build()
        .unwrap();

    // feed() before step() -> InvalidPushState.
    let before_step_err = decoder.feed(Vec::new()).unwrap_err();
    assert!(matches!(
        before_step_err,
        ArrowError::InvalidPushState { .. }
    ));

    // First step requests bytes.
    let ReadStep::NeedBytes(ranges) = decoder.step().unwrap() else {
        panic!("expected NeedBytes on first step");
    };

    // Calling step() again before feed() -> InvalidPushState, leaving decoder waiting.
    let double_step_err = decoder.step().unwrap_err();
    assert!(matches!(
        double_step_err,
        ArrowError::InvalidPushState { .. }
    ));

    // Wrong buffer count -> InvalidPushState, leaving decoder waiting.
    let wrong_count_err = decoder.feed(Vec::new()).unwrap_err();
    assert!(matches!(
        wrong_count_err,
        ArrowError::InvalidPushState { .. }
    ));

    // Wrong buffer length -> InvalidPushState, leaving decoder waiting.
    let wrong_len: Vec<Bytes> = ranges.iter().map(|_| Bytes::from_static(b"x")).collect();
    let wrong_len_err = decoder.feed(wrong_len).unwrap_err();
    assert!(matches!(wrong_len_err, ArrowError::InvalidPushState { .. }));

    // Valid feed recovers cleanly and finishes the scan.
    let valid: Vec<Bytes> = ranges
        .iter()
        .map(|r| data.slice(usize::try_from(r.start).unwrap()..usize::try_from(r.end).unwrap()))
        .collect();
    decoder.feed(valid).unwrap();

    let mut total_rows = 0;
    loop {
        match decoder.step().unwrap() {
            ReadStep::NeedBytes(more) => {
                let bufs = more
                    .into_iter()
                    .map(|r| {
                        data.slice(
                            usize::try_from(r.start).unwrap()..usize::try_from(r.end).unwrap(),
                        )
                    })
                    .collect();
                decoder.feed(bufs).unwrap();
            }
            ReadStep::Batch(batch) => total_rows += batch.num_rows(),
            ReadStep::Finished => break,
        }
    }
    assert_eq!(total_rows, 100);

    // feed() after Finished -> InvalidPushState.
    let after_done_err = decoder.feed(Vec::new()).unwrap_err();
    assert!(matches!(
        after_done_err,
        ArrowError::InvalidPushState { .. }
    ));
}
