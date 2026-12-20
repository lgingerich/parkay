//! Integration tests for Increment 3.6: row-group statistics pruning, Bloom filter
//! pruning, page-index (`ColumnIndex` + `OffsetIndex`) pruning, and late-materialization
//! row-level filtering with non-projected filter columns and nested projections.

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::support::{concat_batches_or_empty as concat_batches, write_batches};
use arrow_array::builder::{Int32Builder, ListBuilder, StringBuilder};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Int32Array, Int64Array, RecordBatch, StringArray,
};
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use parkay_arrow::{
    ArrowError, BatchPredicate, ChunkReader, ColumnFilter, FilterPredicate, FilterValue,
    ParquetFile, ParquetRecordBatchReaderBuilder, Projection, RowFilter, RowGroupDecoder,
    RowGroupMorsel, plan_row_group_morsels,
};
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};

/// `ChunkReader` wrapper counting bytes fetched beyond the initial footer open.
struct CountingReader {
    inner: Bytes,
    bytes_read: Arc<AtomicU64>,
    read_calls: Arc<AtomicU64>,
}

impl CountingReader {
    fn new(inner: Bytes) -> (Self, Arc<AtomicU64>, Arc<AtomicU64>) {
        let bytes_read = Arc::new(AtomicU64::new(0));
        let read_calls = Arc::new(AtomicU64::new(0));
        (
            Self {
                inner,
                bytes_read: Arc::clone(&bytes_read),
                read_calls: Arc::clone(&read_calls),
            },
            bytes_read,
            read_calls,
        )
    }
}

impl ChunkReader for CountingReader {
    fn len(&self) -> u64 {
        self.inner.len() as u64
    }

    fn get_bytes(&self, range: Range<u64>) -> Result<Bytes, ArrowError> {
        self.bytes_read
            .fetch_add(range.end - range.start, Ordering::Relaxed);
        self.read_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.get_bytes(range)
    }
}

#[test]
fn row_group_statistics_pruning_skips_excluded_row_groups_without_io() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("rg_key", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    // 4 disjoint row groups: [0..100), [100..200), [200..300), [300..400).
    let mut batches = Vec::new();
    for rg in 0..4_i64 {
        let keys: Vec<i64> = (rg * 100..(rg + 1) * 100).collect();
        let payloads: Vec<String> = keys
            .iter()
            .map(|k| format!("large-payload-record-number-{k:06}-padding-xxxxxxxx"))
            .collect();
        batches.push(
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(keys)),
                    Arc::new(StringArray::from(payloads)),
                ],
            )
            .unwrap(),
        );
    }
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(100))
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .build();
    let file_bytes = write_batches(&batches, props);

    // Filter matching ONLY row group 2 (`rg_key >= 250 AND rg_key < 260`).
    let filter = RowFilter::single(ColumnFilter::gt_eq("rg_key", 250_i64))
        .and(ColumnFilter::lt("rg_key", 260_i64));
    let (counting, bytes_read, _) = CountingReader::new(file_bytes.clone());
    let builder = ParquetRecordBatchReaderBuilder::try_new(counting)
        .unwrap()
        .with_filter(&filter)
        .unwrap();
    let after_open_bytes = bytes_read.load(Ordering::Relaxed);
    let out: Vec<RecordBatch> = builder.build().unwrap().collect::<Result<_, _>>().unwrap();
    let data_bytes_read = bytes_read.load(Ordering::Relaxed) - after_open_bytes;

    let combined = concat_batches(&schema, &out);
    assert_eq!(combined.num_rows(), 10);
    let keys = combined
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(keys.values(), &(250..260).collect::<Vec<i64>>());

    // Verify we read far less than the total file size (3 of 4 RGs were skipped with 0 I/O).
    assert!(
        data_bytes_read < (file_bytes.len() as u64) / 2,
        "expected <50% of file bytes read due to RG pruning, got {data_bytes_read} / {}",
        file_bytes.len()
    );

    // Filter excluding ALL row groups (`rg_key > 999`) must do 0 data reads after open!
    let empty_filter = RowFilter::single(ColumnFilter::gt("rg_key", 999_i64));
    let (counting_empty, empty_bytes, _) = CountingReader::new(file_bytes);
    let builder_empty = ParquetRecordBatchReaderBuilder::try_new(counting_empty)
        .unwrap()
        .with_filter(&empty_filter)
        .unwrap();
    let open_bytes = empty_bytes.load(Ordering::Relaxed);
    let out_empty: Vec<RecordBatch> = builder_empty
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(out_empty.len(), 0);
    assert_eq!(empty_bytes.load(Ordering::Relaxed) - open_bytes, 0);
}

#[test]
fn bloom_filter_prunes_missing_key_inside_min_max_range() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("even_id", DataType::Int64, false),
        Field::new("blob", DataType::Utf8, false),
    ]));
    // Only EVEN numbers 0, 2, 4, ..., 1998; min=0, max=1998 so stats CANNOT exclude 777!
    let ids: Vec<i64> = (0..1000).map(|i| i * 2).collect();
    let blobs: Vec<String> = (0..1000_u64)
        .map(|i| {
            format!(
                "heavy-uncompressible-payload-{i:08}-{:032x}",
                i * 2_654_435_761
            )
        })
        .collect();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(ids)),
            Arc::new(StringArray::from(blobs)),
        ],
    )
    .unwrap();
    let props = WriterProperties::builder()
        .set_bloom_filter_enabled(true)
        .set_bloom_filter_fpp(0.001)
        .set_bloom_filter_max_ndv(1000)
        .build();
    let file_bytes = write_batches(&[batch], props);

    // Search for an odd number inside [0, 1998] -> Bloom filter excludes the entire RG!
    let filter = RowFilter::single(ColumnFilter::eq("even_id", 777_i64));
    let (counting, bytes_read, _) = CountingReader::new(file_bytes.clone());
    let builder = ParquetRecordBatchReaderBuilder::try_new(counting)
        .unwrap()
        .with_filter(&filter)
        .unwrap();
    let after_open = bytes_read.load(Ordering::Relaxed);
    let out: Vec<RecordBatch> = builder.build().unwrap().collect::<Result<_, _>>().unwrap();
    let post_open_bytes = bytes_read.load(Ordering::Relaxed) - after_open;
    assert_eq!(out.len(), 0);
    // Must only have fetched the Bloom filter (a few KiB), NOT the big `blob` chunk!
    assert!(
        post_open_bytes < (file_bytes.len() as u64) / 3,
        "expected Bloom filter pruning to skip data chunks, read {post_open_bytes} / {}",
        file_bytes.len()
    );

    // Verify an existing even key IS returned accurately.
    let hit_filter = RowFilter::single(ColumnFilter::eq("even_id", 776_i64));
    let hits: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(file_bytes)
        .unwrap()
        .with_filter(&hit_filter)
        .unwrap()
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let combined = concat_batches(&schema, &hits);
    assert_eq!(combined.num_rows(), 1);
    assert_eq!(
        combined
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        776
    );
}

#[test]
fn page_index_pruning_with_all_match_exclude_and_may_match_pages() {
    // Sorted column across many small pages so `ColumnIndex` + `OffsetIndex` have
    // Exclude, MayMatch (boundary), and AllMatch pages!
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int32, false),
        Field::new("val", DataType::Utf8, true),
    ]));
    let rows = 2000_i32;
    let ts: Vec<i32> = (0..rows).collect();
    let vals: Vec<Option<String>> = (0..rows)
        .map(|i| (i % 5 != 0).then(|| format!("row-{i}")))
        .collect();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(ts)),
            Arc::new(StringArray::from(vals)),
        ],
    )
    .unwrap();
    let props = WriterProperties::builder()
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_data_page_size_limit(256)
        .set_write_batch_size(64)
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .build();
    let file_bytes = write_batches(&[batch], props);

    // Filter 1: `ts >= 1234` -> early pages Exclude, boundary page MayMatch, tail AllMatch!
    let filter_ge = RowFilter::single(ColumnFilter::gt_eq("ts", 1234_i32));
    let out_ge: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone())
        .unwrap()
        .with_batch_size(128)
        .with_filter(&filter_ge)
        .unwrap()
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let combined_ge = concat_batches(&schema, &out_ge);
    let expected_ts: Vec<i32> = (1234..rows).collect();
    assert_eq!(
        combined_ge
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values(),
        expected_ts.as_slice()
    );

    // Filter 2: `ts BETWEEN 410 AND 890 AND val IS NOT NULL` -> compound with page index!
    let filter_compound = RowFilter::single(ColumnFilter::between("ts", 410_i32, 890_i32))
        .and(ColumnFilter::is_not_null("val"));
    let out_c: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(file_bytes)
        .unwrap()
        .with_batch_size(64)
        .with_filter(&filter_compound)
        .unwrap()
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let combined_c = concat_batches(&schema, &out_c);
    let expected_c: Vec<i32> = (410..=890).filter(|i| i % 5 != 0).collect();
    assert_eq!(
        combined_c
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values(),
        expected_c.as_slice()
    );
    let out_vals = combined_c
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(out_vals.null_count(), 0);
}

#[test]
fn late_materialization_non_projected_filters_nested_projection_and_zero_col_count() {
    // Filter on dictionary-encoded `category` + nullable `score`, project ONLY `id` +
    // repeated `tags: List<Int32>` (neither filter column is projected!).
    let mut tags_builder = ListBuilder::new(Int32Builder::new());
    let mut cat_builder = StringBuilder::new();
    let cats = ["alpha", "beta", "gamma", "delta"];
    let rows = 500_usize;
    let mut ids = Vec::with_capacity(rows);
    let mut scores: Vec<Option<i32>> = Vec::with_capacity(rows);

    for i in 0..rows {
        ids.push(i32::try_from(i).unwrap());
        cat_builder.append_value(cats[i % cats.len()]);
        scores.push((i % 3 != 0).then(|| i32::try_from(i % 50).unwrap()));
        if i % 7 == 0 {
            tags_builder.append_null();
        } else {
            for k in 0..(i % 3) {
                tags_builder
                    .values()
                    .append_value(i32::try_from(i * 10 + k).unwrap());
            }
            tags_builder.append(true);
        }
    }
    let tags_arr: ArrayRef = Arc::new(tags_builder.finish());
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("category", DataType::Utf8, false),
        Field::new("score", DataType::Int32, true),
        Field::new("tags", tags_arr.data_type().clone(), true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(ids)),
            Arc::new(cat_builder.finish()),
            Arc::new(Int32Array::from(scores)),
            tags_arr,
        ],
    )
    .unwrap();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(125))
        .set_dictionary_enabled(true)
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let file_bytes = write_batches(&[batch], props);

    // Filter: `category IN ("beta", "delta") AND score >= 10 AND score != 25 AND score <= 40`
    // Project: ONLY `id` and `tags`!
    let filter = RowFilter::single(ColumnFilter::is_in("category", ["beta", "delta"]))
        .and(ColumnFilter::gt_eq("score", 10_i32))
        .and(ColumnFilter::not_eq("score", 25_i32))
        .and(ColumnFilter::lt_eq("score", 40_i32));

    let out: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone())
        .unwrap()
        .with_projection(&Projection::Names(vec!["id".into(), "tags".into()]))
        .unwrap()
        .with_filter(&filter)
        .unwrap()
        .with_batch_size(29)
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();

    let expected_ids: Vec<i32> = (0..rows)
        .filter(|&i| {
            let cat = cats[i % cats.len()];
            let score = (i % 3 != 0).then(|| i32::try_from(i % 50).unwrap());
            (cat == "beta" || cat == "delta")
                && score.is_some_and(|s| (10..=40).contains(&s) && s != 25)
        })
        .map(|i| i32::try_from(i).unwrap())
        .collect();

    let proj_schema = out[0].schema();
    assert_eq!(proj_schema.fields().len(), 2);
    let combined = concat_batches(&proj_schema, &out);
    assert_eq!(
        combined
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values(),
        expected_ids.as_slice()
    );

    // Zero-column projection (`SELECT COUNT(*) WHERE ...`) with filter!
    let count_batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(file_bytes)
        .unwrap()
        .with_projection(&Projection::Columns(vec![]))
        .unwrap()
        .with_filter(&filter)
        .unwrap()
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let total_rows: usize = count_batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(total_rows, expected_ids.len());
    assert!(count_batches.iter().all(|b| b.num_columns() == 0));
}

#[test]
fn invalid_filters_are_rejected_eagerly() {
    let mut lb = ListBuilder::new(Int32Builder::new());
    lb.values().append_value(1);
    lb.append(true);
    let list_arr: ArrayRef = Arc::new(lb.finish());
    let schema = Arc::new(Schema::new(vec![
        Field::new("x", DataType::Int32, false),
        Field::new("nums", list_arr.data_type().clone(), true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from(vec![1])), list_arr],
    )
    .unwrap();
    let file_bytes = write_batches(&[batch], WriterProperties::default());

    // Unknown column name.
    let err_unknown = ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone())
        .unwrap()
        .with_filter(&RowFilter::single(ColumnFilter::eq(
            "does_not_exist",
            1_i32,
        )))
        .unwrap_err();
    assert!(matches!(err_unknown, ArrowError::InvalidFilter { .. }));

    // Out-of-bounds leaf index.
    let err_oob = ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone())
        .unwrap()
        .with_filter(&RowFilter::single(ColumnFilter::by_leaf(
            99,
            FilterPredicate::Eq(FilterValue::Int32(1)),
        )))
        .unwrap_err();
    assert!(matches!(err_oob, ArrowError::InvalidFilter { .. }));

    // Repeated column cannot be filtered.
    let err_repeated = ParquetRecordBatchReaderBuilder::try_new(file_bytes)
        .unwrap()
        .with_filter(&RowFilter::single(ColumnFilter::by_leaf(
            1,
            FilterPredicate::Eq(FilterValue::Int32(1)),
        )))
        .unwrap_err();
    assert!(matches!(err_repeated, ArrowError::InvalidFilter { .. }));
}

#[test]
fn row_filter_stage4_honors_verify_checksums_false() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/parquet-testing/data/rle-dict-uncompressed-corrupt-checksum.parquet");
    let file_bytes = Bytes::from(std::fs::read(&path).unwrap());

    // Read the first value with checksums disabled so we pick a value inside [min, max]
    // that forces Stage 4 row-level filtering to decode the corrupt page.
    let unverified: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new_with_options(
        file_bytes.clone(),
        parkay_arrow::ArrowReaderOptions::new().with_verify_checksums(false),
    )
    .unwrap()
    .build()
    .unwrap()
    .collect::<Result<_, _>>()
    .unwrap();
    let first_col = unverified[0].column(0);
    let filter_val = match first_col.data_type() {
        DataType::Int32 => FilterValue::Int32(
            first_col
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .value(0),
        ),
        DataType::Int64 => FilterValue::Int64(
            first_col
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .value(0),
        ),
        other => panic!("unexpected col0 type: {other}"),
    };
    let filter = RowFilter::single(ColumnFilter::by_leaf(0, FilterPredicate::Eq(filter_val)));

    // Default (`verify_checksums = true`) must reject the corrupt page checksum.
    let err = ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone())
        .unwrap()
        .with_filter(&filter)
        .unwrap()
        .build()
        .unwrap()
        .collect::<Result<Vec<RecordBatch>, _>>()
        .unwrap_err();
    assert!(
        err.to_string().contains("checksum"),
        "expected checksum error with verify_checksums=true, got {err}"
    );

    // With `verify_checksums(false)`, Stage 4 filtering must succeed too.
    let batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new_with_options(
        file_bytes,
        parkay_arrow::ArrowReaderOptions::new().with_verify_checksums(false),
    )
    .unwrap()
    .with_filter(&filter)
    .unwrap()
    .build()
    .unwrap()
    .collect::<Result<_, _>>()
    .unwrap();
    assert_ne!(batches.len(), 0);
}

#[test]
fn hybrid_projected_and_non_projected_filters_with_empty_windows_and_dict() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("gate", DataType::Int32, false),
        Field::new("metric", DataType::Int64, true),
        Field::new("tag", DataType::Utf8, true),
        Field::new("payload", DataType::Utf8, true),
    ]));
    let n = 2_500_usize;
    let tags = ["MAIL", "SHIP", "AIR", "RAIL"];
    let row_matches = |i: usize| {
        (i % 5) == 2
            && !i.is_multiple_of(11)
            && !(400..1_200).contains(&i)
            && (100..=300).contains(&(i % 500))
            && !i.is_multiple_of(13)
            && matches!(tags[i % tags.len()], "MAIL" | "SHIP")
    };
    let gate = Int32Array::from_iter_values((0..n).map(|i| i32::try_from(i % 5).unwrap()));
    let metric = Int64Array::from_iter((0..n).map(|i| {
        if i.is_multiple_of(11) {
            None
        } else if (400..1_200).contains(&i) {
            Some(9_999)
        } else {
            Some(i64::try_from(i % 500).unwrap())
        }
    }));
    let tag = StringArray::from_iter(
        (0..n).map(|i| (!i.is_multiple_of(13)).then(|| tags[i % tags.len()])),
    );
    let payload =
        StringArray::from_iter((0..n).map(|i| (!i.is_multiple_of(7)).then(|| format!("row-{i}"))));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(gate),
            Arc::new(metric),
            Arc::new(tag),
            Arc::new(payload),
        ],
    )
    .unwrap();

    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(n))
        .set_data_page_row_count_limit(200)
        .set_dictionary_enabled(true)
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let bytes = write_batches(&[batch], props);

    // `gate` is non-projected (Stage 4a); `metric` (2 predicates!) and `tag` are projected
    // (Stage 4b); `payload` is payload-only (lazily skipped across empty windows).
    let filter = RowFilter::new(vec![
        ColumnFilter::eq("gate", 2_i32),
        ColumnFilter::gt_eq("metric", 100_i64),
        ColumnFilter::lt_eq("metric", 300_i64),
        ColumnFilter::is_in("tag", ["MAIL", "SHIP"]),
    ]);
    let proj = Projection::Names(vec![
        "metric".to_owned(),
        "tag".to_owned(),
        "payload".to_owned(),
    ]);
    let keep_mask = BooleanArray::from_iter((0..n).map(|i| Some(row_matches(i))));

    for preserve_dict in [false, true] {
        let mut schema_opts = parkay_arrow::ArrowSchemaOptions::new();
        if preserve_dict {
            schema_opts =
                schema_opts.with_dictionary_policy(parkay_arrow::DictionaryPolicy::Preserve);
        }
        let opts = parkay_arrow::ArrowReaderOptions::new().with_schema_options(schema_opts);
        let filtered: Vec<RecordBatch> =
            ParquetRecordBatchReaderBuilder::try_new_with_options(bytes.clone(), opts.clone())
                .unwrap()
                .with_projection(&proj)
                .unwrap()
                .with_filter(&filter)
                .unwrap()
                .with_batch_size(128)
                .build()
                .unwrap()
                .collect::<Result<_, _>>()
                .unwrap();
        let full_batches: Vec<RecordBatch> =
            ParquetRecordBatchReaderBuilder::try_new_with_options(bytes.clone(), opts)
                .unwrap()
                .with_batch_size(n)
                .build()
                .unwrap()
                .collect::<Result<_, _>>()
                .unwrap();
        let full = concat_batches(&full_batches[0].schema(), &full_batches);
        let projected_full = full.project(&[1, 2, 3]).unwrap();
        let expected =
            arrow_select::filter::filter_record_batch(&projected_full, &keep_mask).unwrap();
        let got = concat_batches(&filtered[0].schema(), &filtered);
        assert!(got.num_rows() > 0);
        assert_eq!(got, expected, "preserve_dict={preserve_dict}");
    }
}

#[test]
fn deferred_narrow_integers_do_not_truncate_literals() {
    use arrow_array::{Int8Array, Int16Array, UInt8Array, UInt16Array};

    let schema = Arc::new(Schema::new(vec![
        Field::new("i8_col", DataType::Int8, false),
        Field::new("u8_col", DataType::UInt8, false),
        Field::new("i16_col", DataType::Int16, false),
        Field::new("u16_col", DataType::UInt16, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int8Array::from(vec![-100, 0, 100])),
            Arc::new(UInt8Array::from(vec![0, 128, 255])),
            Arc::new(Int16Array::from(vec![-1000, 0, 1000])),
            Arc::new(UInt16Array::from(vec![0, 30_000, 65_535])),
        ],
    )
    .unwrap();
    // Disable statistics so Stage 1 cannot prune and Stage 4b evaluates every predicate.
    let props = WriterProperties::builder()
        .set_statistics_enabled(EnabledStatistics::None)
        .build();
    let bytes = write_batches(&[batch], props);

    let run = |filter: RowFilter| -> usize {
        ParquetRecordBatchReaderBuilder::try_new(bytes.clone())
            .unwrap()
            .with_filter(&filter)
            .unwrap()
            .build()
            .unwrap()
            .collect::<Result<Vec<RecordBatch>, _>>()
            .unwrap()
            .iter()
            .map(RecordBatch::num_rows)
            .sum()
    };

    // 256 as i8 == 0: must NOT match row 0!
    assert_eq!(
        run(RowFilter::single(ColumnFilter::eq("i8_col", 256_i32))),
        0
    );
    // 200 as i8 == -56: must match all 3 rows, not only -100!
    assert_eq!(
        run(RowFilter::single(ColumnFilter::lt("i8_col", 200_i32))),
        3
    );
    // u32::MAX (-1_i32) as u8 == 255: must match all 3 rows including 255!
    assert_eq!(
        run(RowFilter::single(ColumnFilter::lt("u8_col", -1_i32))),
        3
    );
    // 65_536 as i16 == 0: must NOT match row 0!
    assert_eq!(
        run(RowFilter::single(ColumnFilter::eq("i16_col", 65_536_i32))),
        0
    );
    // 70_000 as u16 == 4464: must match all 3 rows!
    assert_eq!(
        run(RowFilter::single(ColumnFilter::lt("u16_col", 70_000_i32))),
        3
    );
}

#[test]
fn deferred_empty_leading_windows_skip_repeated_v1_dict_payload() {
    use arrow_array::builder::{ListBuilder, StringBuilder};
    use parquet::file::properties::WriterVersion;

    let item_field = Arc::new(Field::new("item", DataType::Utf8, true));
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("tags", DataType::List(Arc::clone(&item_field)), true),
    ]));
    let n = 300_usize;
    let ids = Int32Array::from_iter_values((0..n).map(|i| {
        if i < 200 {
            i32::try_from(i).unwrap()
        } else {
            1_000 + i32::try_from(i).unwrap()
        }
    }));
    let dict_vals = ["alpha", "beta", "gamma"];
    let mut list_builder = ListBuilder::new(StringBuilder::new()).with_field(item_field);
    for i in 0..n {
        list_builder.values().append_value(dict_vals[i % 3]);
        list_builder.values().append_value(dict_vals[(i + 1) % 3]);
        list_builder.append(true);
    }
    let tags = list_builder.finish();
    let batch =
        RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ids), Arc::new(tags)]).unwrap();

    let props = WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_1_0)
        .set_dictionary_enabled(true)
        .set_statistics_enabled(EnabledStatistics::None)
        .set_data_page_row_count_limit(100)
        .build();
    let bytes = write_batches(&[batch], props);

    let filter = RowFilter::single(ColumnFilter::gt_eq("id", 1_000_i32));
    let opts = parkay_arrow::ArrowReaderOptions::new().with_schema_options(
        parkay_arrow::ArrowSchemaOptions::new()
            .with_dictionary_policy(parkay_arrow::DictionaryPolicy::Preserve),
    );
    let batches: Vec<RecordBatch> =
        ParquetRecordBatchReaderBuilder::try_new_with_options(bytes, opts)
            .unwrap()
            .with_filter(&filter)
            .unwrap()
            .with_batch_size(64)
            .build()
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(total_rows, 100);
}

#[test]
fn deferred_rejects_mismatched_physical_and_fixed_width_literals() {
    use arrow_array::FixedSizeBinaryArray;

    let schema = Arc::new(Schema::new(vec![
        Field::new("s", DataType::Utf8, false),
        Field::new("flba", DataType::FixedSizeBinary(4), false),
        Field::new("i64_col", DataType::Int64, false),
    ]));
    let flba = FixedSizeBinaryArray::try_from_iter(
        [b"aaaa".as_slice(), b"bbbb".as_slice(), b"cccc".as_slice()].into_iter(),
    )
    .unwrap();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(StringArray::from(vec!["aaaa", "bbbb", "cccc"])),
            Arc::new(flba),
            Arc::new(Int64Array::from(vec![10, 20, 30])),
        ],
    )
    .unwrap();
    let props = WriterProperties::builder()
        .set_statistics_enabled(EnabledStatistics::None)
        .build();
    let bytes = write_batches(&[batch], props);

    let eval_err = |filter: RowFilter| {
        ParquetRecordBatchReaderBuilder::try_new(bytes.clone())
            .unwrap()
            .with_filter(&filter)
            .unwrap()
            .build()
            .unwrap()
            .collect::<Result<Vec<RecordBatch>, _>>()
            .unwrap_err()
    };

    // FixedLenByteArray literal on ByteArray column -> error.
    assert!(
        eval_err(RowFilter::single(ColumnFilter::new(
            "s",
            FilterPredicate::Eq(FilterValue::FixedLenByteArray(b"bbbb".to_vec())),
        )))
        .to_string()
        .contains("filter literal")
    );
    // ByteArray literal on FixedSizeBinary(4) column -> error.
    assert!(
        eval_err(RowFilter::single(ColumnFilter::new(
            "flba",
            FilterPredicate::Eq(FilterValue::ByteArray(b"bbbb".to_vec())),
        )))
        .to_string()
        .contains("filter literal")
    );
    // Wrong-length FixedLenByteArray literal on FixedSizeBinary(4) -> error.
    assert!(
        eval_err(RowFilter::single(ColumnFilter::new(
            "flba",
            FilterPredicate::Eq(FilterValue::FixedLenByteArray(b"bb".to_vec())),
        )))
        .to_string()
        .contains("filter literal")
    );
    // Int32 literal on Int64 column -> error.
    assert!(
        eval_err(RowFilter::single(ColumnFilter::new(
            "i64_col",
            FilterPredicate::Eq(FilterValue::Int32(20)),
        )))
        .to_string()
        .contains("filter literal")
    );
    // Valid FixedLenByteArray(4) literal succeeds and matches exact row.
    let ok_batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(bytes)
        .unwrap()
        .with_filter(&RowFilter::single(ColumnFilter::new(
            "flba",
            FilterPredicate::Eq(FilterValue::FixedLenByteArray(b"bbbb".to_vec())),
        )))
        .unwrap()
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let ok_rows: usize = ok_batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(ok_rows, 1);
}

#[test]
fn sparse_page_range_fetching_skips_pruned_page_io() {
    use std::sync::atomic::{AtomicU64, Ordering};

    struct ByteCountingReader {
        inner: Bytes,
        bytes_read: Arc<AtomicU64>,
    }

    impl ChunkReader for ByteCountingReader {
        fn len(&self) -> u64 {
            self.inner.len() as u64
        }

        fn get_bytes(&self, range: Range<u64>) -> Result<Bytes, ArrowError> {
            self.bytes_read
                .fetch_add(range.end - range.start, Ordering::Relaxed);
            self.inner.get_bytes(range)
        }
    }

    // 20 pages x 100 rows = 2,000 rows in one row group; monotonic `id` with wide `payload`
    // and dictionary-encoded `tag` so middle pages dominate file size.
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("payload", DataType::Utf8, false),
        Field::new("tag", DataType::Utf8, false),
    ]));
    let n = 2_000_usize;
    let ids = Int32Array::from_iter_values((0..n).map(|i| i32::try_from(i).unwrap()));
    let payloads =
        StringArray::from_iter_values((0..n).map(|i| format!("payload-{i:06}-{}", "x".repeat(64))));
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
    let bytes = write_batches(&[batch], props);

    // Filter selects only rows in page 1 (100..110) and page 18 (1850..1860) — leaving a
    // huge pruned gap across pages 2..17 that must NOT be fetched from `ChunkReader`.
    let filter = RowFilter::single(ColumnFilter::is_in("id", [105_i32, 1855_i32]));

    let bytes_read = Arc::new(AtomicU64::new(0));
    let reader = ByteCountingReader {
        inner: bytes.clone(),
        bytes_read: Arc::clone(&bytes_read),
    };
    let opts = parkay_arrow::ArrowReaderOptions::new().with_schema_options(
        parkay_arrow::ArrowSchemaOptions::new()
            .with_dictionary_policy(parkay_arrow::DictionaryPolicy::Preserve),
    );
    let batch_reader = ParquetRecordBatchReaderBuilder::try_new_with_options(reader, opts)
        .unwrap()
        .with_filter(&filter)
        .unwrap()
        .with_batch_size(64)
        .build()
        .unwrap();
    // Reset counter after the 64 KiB speculative footer read to measure row-group I/O only.
    bytes_read.store(0, Ordering::Relaxed);
    let batches: Vec<RecordBatch> = batch_reader.collect::<Result<_, _>>().unwrap();
    let got = concat_batches(&batches[0].schema(), &batches);
    assert_eq!(got.num_rows(), 2);
    let got_ids = got.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    assert_eq!(got_ids.values(), &[105, 1855]);

    // Row-group bytes fetched (page indexes + dictionary + 2 surviving pages out of 20)
    // must be far smaller than the full file size (~175 KiB).
    let fetched = bytes_read.load(Ordering::Relaxed);
    let total = bytes.len() as u64;
    assert!(
        fetched * 4 < total,
        "expected sparse page fetching to read <25% of file ({fetched} bytes vs {total} total)"
    );
}

#[test]
fn sparse_offset_index_fetch_on_projected_null_column() {
    // 20 pages x 100 rows = 2,000 rows in one row group with a `DataType::Null` column so
    // `OffsetIndex` records multiple pages and sparse fetching skips unfetched middle pages.
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("nulls", DataType::Null, true),
    ]));
    let n = 2_000_usize;
    let ids = Int32Array::from_iter_values((0..n).map(|i| i32::try_from(i).unwrap()));
    let nulls = arrow_array::NullArray::new(n);
    let batch =
        RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ids), Arc::new(nulls)]).unwrap();

    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(n))
        .set_write_batch_size(100)
        .set_data_page_row_count_limit(100)
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let bytes = write_batches(&[batch], props);

    // Filter selects rows only in page 1 and page 18, leaving an unfetched gap across pages 2..17.
    let filter = RowFilter::single(ColumnFilter::is_in("id", [105_i32, 1855_i32]));

    // Project only `nulls` (non-projected filter column -> Stage 4a selection + sparse OffsetIndex).
    let batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(bytes.clone())
        .unwrap()
        .with_projection(&Projection::Names(vec!["nulls".into()]))
        .unwrap()
        .with_filter(&filter)
        .unwrap()
        .with_batch_size(64)
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(total_rows, 2);
    for b in &batches {
        assert_eq!(b.num_columns(), 1);
        assert_eq!(b.column(0).data_type(), &DataType::Null);
        assert_eq!(b.column(0).len(), b.num_rows());
        assert_eq!(b.column(0).logical_null_count(), b.num_rows());
    }

    // Also verify projecting both `id` and `nulls` (Stage 4b deferred filter + sparse OffsetIndex).
    let full_batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(bytes)
        .unwrap()
        .with_filter(&filter)
        .unwrap()
        .with_batch_size(64)
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let got = concat_batches(&schema, &full_batches);
    assert_eq!(got.num_rows(), 2);
    assert_eq!(
        got.column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values(),
        &[105, 1855]
    );
    assert_eq!(got.column(1).data_type(), &DataType::Null);
    assert_eq!(got.column(1).len(), 2);
    assert_eq!(got.column(1).logical_null_count(), 2);
}

struct SubstringPredicate {
    field_indices: [usize; 1],
    needle: String,
    null_on_null: bool,
}

impl BatchPredicate for SubstringPredicate {
    fn projected_field_indices(&self) -> &[usize] {
        &self.field_indices
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<BooleanArray, ArrowError> {
        let strings = batch
            .column(0)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let mask: BooleanArray = (0..strings.len())
            .map(|i| {
                if strings.is_null(i) {
                    if self.null_on_null { None } else { Some(false) }
                } else {
                    Some(strings.value(i).contains(&self.needle))
                }
            })
            .collect();
        Ok(mask)
    }
}

struct LessThanColumnsPredicate {
    field_indices: [usize; 2],
}

impl BatchPredicate for LessThanColumnsPredicate {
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
        let mask: BooleanArray = (0..batch.num_rows())
            .map(|i| {
                if left.is_null(i) || right.is_null(i) {
                    None
                } else {
                    Some(left.value(i) < right.value(i))
                }
            })
            .collect();
        Ok(mask)
    }
}

struct BadLengthPredicate {
    field_indices: Vec<usize>,
    extra_rows: usize,
}

impl BatchPredicate for BadLengthPredicate {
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

#[test]
fn batch_predicate_single_column_substring_and_empty_window_skipping() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("url", DataType::Utf8, true),
        Field::new("payload_a", DataType::Utf8, false),
        Field::new("payload_b", DataType::Int64, false),
    ]));
    let n = 1_200_usize;
    let matching_rows = [15_usize, 650, 1_150];
    let ids = Int32Array::from_iter_values((0..n).map(|i| i32::try_from(i).unwrap()));
    let urls: StringArray = (0..n)
        .map(|i| {
            if matching_rows.contains(&i) {
                Some(format!("https://www.google.com/search?q={i}"))
            } else if i % 11 == 0 {
                None
            } else {
                Some(format!("https://example.org/page/{i}"))
            }
        })
        .collect();
    let payload_a: StringArray = (0..n)
        .map(|i| Some(format!("wide-payload-column-a-row-{i:06}-padding")))
        .collect();
    let payload_b = Int64Array::from_iter_values((0..n).map(|i| i64::try_from(i * 100).unwrap()));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(ids),
            Arc::new(urls),
            Arc::new(payload_a),
            Arc::new(payload_b),
        ],
    )
    .unwrap();

    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(n))
        .set_write_batch_size(100)
        .set_data_page_row_count_limit(100)
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let bytes = write_batches(&[batch], props);

    // Small batch size forces many empty windows between rows 15, 650, and 1150.
    let pred = Arc::new(SubstringPredicate {
        field_indices: [1],
        needle: "google".to_string(),
        null_on_null: true,
    });
    let batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(bytes.clone())
        .unwrap()
        .add_batch_predicate(pred)
        .with_batch_size(64)
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let got = concat_batches(&schema, &batches);
    assert_eq!(got.num_rows(), 3);
    let got_ids = got.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    assert_eq!(got_ids.values(), &[15, 650, 1_150]);
    let got_urls = got
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    for (row, &expected_id) in matching_rows.iter().enumerate() {
        assert_eq!(
            got_urls.value(row),
            format!("https://www.google.com/search?q={expected_id}")
        );
    }
    let got_payload_b = got.column(3).as_any().downcast_ref::<Int64Array>().unwrap();
    assert_eq!(got_payload_b.values(), &[1_500, 65_000, 115_000]);

    // All-empty predicate must yield zero batches.
    let never_pred = Arc::new(SubstringPredicate {
        field_indices: [1],
        needle: "no-such-domain".to_string(),
        null_on_null: false,
    });
    let empty_batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(bytes)
        .unwrap()
        .add_batch_predicate(never_pred)
        .with_batch_size(64)
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(empty_batches.len(), 0);
}

#[test]
fn batch_predicate_multi_column_combined_with_row_filter() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
        Field::new("c", DataType::Int32, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let n = 600_usize;
    let a_vals: Vec<i32> = (0..n)
        .map(|i| i32::try_from((i * 7) % 50).unwrap())
        .collect();
    let b_vals: Vec<i32> = (0..n)
        .map(|i| i32::try_from((i * 13) % 50).unwrap())
        .collect();
    let c_vals: Vec<i32> = (0..n).map(|i| i32::try_from(i % 25).unwrap()).collect();
    let payloads: Vec<String> = (0..n).map(|i| format!("row-{i:04}")).collect();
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
    let bytes = write_batches(&[batch], props);

    // Project in reordered layout [b, a, c, payload] so `a < b` references projected indices [1, 0].
    let projection = Projection::Names(vec!["b".into(), "a".into(), "c".into(), "payload".into()]);
    let row_filter = RowFilter::single(ColumnFilter::gt_eq("c", 10_i32));
    let batch_pred = Arc::new(LessThanColumnsPredicate {
        field_indices: [1, 0],
    });

    let reader = ParquetRecordBatchReaderBuilder::try_new(bytes)
        .unwrap()
        .with_projection(&projection)
        .unwrap()
        .with_filter(&row_filter)
        .unwrap()
        .add_batch_predicate(batch_pred)
        .with_batch_size(53)
        .build()
        .unwrap();
    let projected_schema = Arc::clone(reader.arrow_schema());
    let out: Vec<RecordBatch> = reader.collect::<Result<_, _>>().unwrap();
    let got = concat_batches(&projected_schema, &out);

    let expected_indices: Vec<usize> = (0..n)
        .filter(|&i| c_vals[i] >= 10 && a_vals[i] < b_vals[i])
        .collect();
    assert_eq!(got.num_rows(), expected_indices.len());
    let got_b = got.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    let got_a = got.column(1).as_any().downcast_ref::<Int32Array>().unwrap();
    let got_c = got.column(2).as_any().downcast_ref::<Int32Array>().unwrap();
    let got_p = got
        .column(3)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    for (out_row, &src_row) in expected_indices.iter().enumerate() {
        assert_eq!(got_b.value(out_row), b_vals[src_row]);
        assert_eq!(got_a.value(out_row), a_vals[src_row]);
        assert_eq!(got_c.value(out_row), c_vals[src_row]);
        assert_eq!(got_p.value(out_row), payloads[src_row]);
    }
}

#[test]
fn batch_predicate_validation_errors() {
    let mut list_builder = ListBuilder::new(Int32Builder::new());
    for i in 0..10_i32 {
        list_builder.values().append_value(i);
        list_builder.append(true);
    }
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "items",
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
            true,
        ),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from_iter_values(0..10)),
            Arc::new(list_builder.finish()),
        ],
    )
    .unwrap();
    let bytes = write_batches(&[batch], WriterProperties::builder().build());

    // 1. Empty projected_field_indices.
    let empty_err = ParquetRecordBatchReaderBuilder::try_new(bytes.clone())
        .unwrap()
        .add_batch_predicate(Arc::new(BadLengthPredicate {
            field_indices: vec![],
            extra_rows: 0,
        }))
        .build()
        .unwrap_err();
    assert!(
        matches!(empty_err, ArrowError::InvalidFilter { .. }),
        "{empty_err}"
    );

    // 2. Out-of-bounds projected field index.
    let oob_err = ParquetRecordBatchReaderBuilder::try_new(bytes.clone())
        .unwrap()
        .add_batch_predicate(Arc::new(BadLengthPredicate {
            field_indices: vec![5],
            extra_rows: 0,
        }))
        .build()
        .unwrap_err();
    assert!(
        matches!(oob_err, ArrowError::InvalidFilter { .. }),
        "{oob_err}"
    );

    // 3. Non-flat (List) projected field index.
    let nested_err = ParquetRecordBatchReaderBuilder::try_new(bytes.clone())
        .unwrap()
        .add_batch_predicate(Arc::new(BadLengthPredicate {
            field_indices: vec![1],
            extra_rows: 0,
        }))
        .build()
        .unwrap_err();
    assert!(
        matches!(nested_err, ArrowError::InvalidFilter { .. }),
        "{nested_err}"
    );

    // 4. Wrong BooleanArray length returned from evaluate.
    let mut reader = ParquetRecordBatchReaderBuilder::try_new(bytes)
        .unwrap()
        .add_batch_predicate(Arc::new(BadLengthPredicate {
            field_indices: vec![0],
            extra_rows: 1,
        }))
        .build()
        .unwrap();
    let len_err = reader.next().unwrap().unwrap_err();
    assert!(
        len_err.to_string().contains("BooleanArray of length"),
        "unexpected error: {len_err}"
    );
}

#[test]
fn projection_after_batch_predicate_succeeds() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
        Field::new("c", DataType::Int32, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 5, 3])),
            Arc::new(Int32Array::from(vec![4, 2, 6])),
            Arc::new(Int32Array::from(vec![10, 20, 30])),
        ],
    )
    .unwrap();
    let bytes = write_batches(&[batch], WriterProperties::builder().build());

    // Register BatchPredicate BEFORE with_projection: compiled at build() against the
    // final projected schema [a, b].
    let reader = ParquetRecordBatchReaderBuilder::try_new(bytes.clone())
        .unwrap()
        .add_batch_predicate(Arc::new(LessThanColumnsPredicate {
            field_indices: [0, 1],
        }))
        .with_projection(&Projection::names(["a", "b"]))
        .unwrap()
        .build()
        .unwrap();
    let projected_schema = Arc::clone(reader.arrow_schema());
    let batches: Vec<RecordBatch> = reader.collect::<Result<_, _>>().unwrap();
    let got = concat_batches(&projected_schema, &batches);
    assert_eq!(got.num_rows(), 2);
    let got_a = got.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    assert_eq!(got_a.values(), &[1, 3]);

    // If projection narrows out a referenced index, build() reports InvalidFilter.
    let err = ParquetRecordBatchReaderBuilder::try_new(bytes)
        .unwrap()
        .add_batch_predicate(Arc::new(LessThanColumnsPredicate {
            field_indices: [0, 1],
        }))
        .with_projection(&Projection::columns([0]))
        .unwrap()
        .build()
        .unwrap_err();
    assert!(
        matches!(err, ArrowError::InvalidFilter { .. }),
        "expected InvalidFilter, got {err}"
    );
}

struct AtomicThresholdFilter {
    generation: AtomicU64,
    threshold: std::sync::atomic::AtomicI32,
    calls: std::sync::atomic::AtomicUsize,
}

impl AtomicThresholdFilter {
    fn new() -> Self {
        Self {
            generation: AtomicU64::new(0),
            threshold: std::sync::atomic::AtomicI32::new(i32::MAX),
            calls: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    fn tighten(&self, new_threshold: i32) {
        self.threshold.store(new_threshold, Ordering::Release);
        self.generation.fetch_add(1, Ordering::AcqRel);
    }
}

impl parkay_arrow::DynamicRowFilter for AtomicThresholdFilter {
    fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    fn current_filter(&self) -> Result<Option<RowFilter>, ArrowError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let threshold = self.threshold.load(Ordering::Acquire);
        if threshold == i32::MAX {
            Ok(None)
        } else {
            Ok(Some(RowFilter::single(ColumnFilter::lt("ts", threshold))))
        }
    }
}

#[test]
fn dynamic_row_filter_prunes_later_row_groups_and_merges_static_filter() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int32, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    // 4 row groups: [0..100), [100..200), [200..300), [300..400).
    let batches: Vec<RecordBatch> = (0..4)
        .map(|rg| {
            let base = rg * 100;
            let ts: Vec<i32> = (base..base + 100).collect();
            let payload: Vec<String> = ts.iter().map(|v| format!("row-{v:04}")).collect();
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int32Array::from(ts)),
                    Arc::new(StringArray::from(payload)),
                ],
            )
            .unwrap()
        })
        .collect();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(100))
        .build();
    let bytes = write_batches(&batches, props);

    let dyn_filter = Arc::new(AtomicThresholdFilter::new());
    let dyn_filter_cloned = Arc::clone(&dyn_filter);
    let dyn_filter_ref: Arc<dyn parkay_arrow::DynamicRowFilter> = dyn_filter_cloned;
    let static_filter = RowFilter::single(ColumnFilter::gt_eq("ts", 50_i32));

    let reader = ParquetRecordBatchReaderBuilder::try_new(bytes)
        .unwrap()
        .with_batch_size(100)
        .with_filter(&static_filter)
        .unwrap()
        .with_dynamic_filter(dyn_filter_ref)
        .build()
        .unwrap();

    let mut collected_ts = Vec::new();
    for (batch_idx, batch) in reader.enumerate() {
        let batch = batch.unwrap();
        let ts = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        for i in 0..ts.len() {
            collected_ts.push(ts.value(i));
        }
        // After reading RG 0 (ts 50..100), tighten dynamic threshold to ts < 150.
        // RG 1 yields 100..150; RG 2 (200..300) and RG 3 (300..400) are pruned by stats.
        if batch_idx == 0 {
            dyn_filter.tighten(150);
        }
    }

    let expected: Vec<i32> = (50..150).collect();
    assert_eq!(collected_ts, expected);
    // Generation 0 (RG 0) and generation 1 (RG 1); RG 2 and RG 3 reuse generation 1.
    assert_eq!(dyn_filter.calls.load(Ordering::Relaxed), 2);
}

fn decode_rg0_offset_index(
    file_bytes: &Bytes,
    metadata: &parkay::read::metadata::Metadata,
    col_idx: u32,
) -> Option<parkay::index::OffsetIndex> {
    use parkay::read::metadata::{ChunkFacts, ChunkSlot, Columns, PageIndexLocations, Request};
    let mut facts = ChunkFacts::new();
    let cols = [col_idx];
    let req = Request::new(Columns::Indices(&cols), 0..1).with_page_index_locations();
    metadata.extract(&req, &mut facts).unwrap();
    let oi_loc = facts
        .page_index_locations(ChunkSlot {
            row_group: 0,
            column: 0,
        })
        .and_then(PageIndexLocations::offset_index)?;
    let raw = file_bytes.get_bytes(oi_loc.offset()..oi_loc.end()).unwrap();
    let mut oi = parkay::index::OffsetIndex::new();
    oi.decode(
        &raw,
        metadata.row_group_row_count(0).unwrap(),
        &parkay::Limits::new(),
    )
    .unwrap();
    Some(oi)
}

fn build_morsel_rich_fixture(with_page_index: bool) -> (Arc<Schema>, Bytes) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("tag", DataType::Utf8, false),
        Field::new("payload", DataType::Utf8, false),
        Field::new(
            "items",
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
            true,
        ),
    ]));
    let n = 1_200_usize;
    let ids = Int32Array::from_iter_values((0..n).map(|i| i32::try_from(i).unwrap()));
    let tag_values = ["alpha", "beta", "gamma", "delta"];
    let tags = StringArray::from_iter_values((0..n).map(|i| tag_values[i % tag_values.len()]));
    let payloads = StringArray::from_iter_values(
        (0..n).map(|i| format!("payload-{i:06}-{}", "z".repeat(128))),
    );
    let mut list_builder = ListBuilder::new(Int32Builder::new());
    for i in 0..n {
        if i % 7 == 0 {
            list_builder.append_null();
        } else {
            let count = i32::try_from(i % 4).unwrap();
            let base = i32::try_from(i).unwrap() * 10;
            for j in 0..count {
                list_builder.values().append_value(base + j);
            }
            list_builder.append(true);
        }
    }
    let items = list_builder.finish();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(ids),
            Arc::new(tags),
            Arc::new(payloads),
            Arc::new(items),
        ],
    )
    .unwrap();

    let stats = if with_page_index {
        EnabledStatistics::Page
    } else {
        EnabledStatistics::Chunk
    };
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(n))
        .set_write_batch_size(100)
        .set_data_page_row_count_limit(100)
        .set_dictionary_enabled(true)
        .set_column_dictionary_enabled("id".into(), false)
        .set_column_dictionary_enabled("payload".into(), false)
        .set_statistics_enabled(stats)
        .build();
    (schema, write_batches(&[batch], props))
}

#[test]
fn morsel_partitioning_matches_full_scan_with_and_without_offset_index() {
    for with_page_index in [true, false] {
        let (schema, file_bytes) = build_morsel_rich_fixture(with_page_index);
        let full_builder = ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone()).unwrap();
        let rg_rows = full_builder.metadata().row_group_row_count(0).unwrap();
        let oi = if with_page_index {
            decode_rg0_offset_index(&file_bytes, full_builder.metadata(), 0)
        } else {
            None
        };
        if with_page_index {
            assert!(oi.is_some(), "expected OffsetIndex when Page stats enabled");
        }
        let full_batches: Vec<RecordBatch> = full_builder
            .with_batch_size(137)
            .build()
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        let expected = concat_batches(&schema, &full_batches);

        let morsels = plan_row_group_morsels(0, rg_rows, oi.as_ref(), 250);
        assert!(
            morsels.len() >= 4,
            "expected multiple morsels, got {}",
            morsels.len()
        );

        // 1. All morsels passed in one reader.
        let one_reader_batches: Vec<RecordBatch> =
            ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone())
                .unwrap()
                .with_batch_size(97)
                .with_morsels(morsels.clone())
                .build()
                .unwrap()
                .collect::<Result<_, _>>()
                .unwrap();
        assert_eq!(concat_batches(&schema, &one_reader_batches), expected);

        // 2. Each morsel read by an independent reader, then concatenated.
        let mut separate_batches = Vec::new();
        for morsel in &morsels {
            let mut batches: Vec<RecordBatch> =
                ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone())
                    .unwrap()
                    .with_batch_size(97)
                    .with_morsels(vec![morsel.clone()])
                    .build()
                    .unwrap()
                    .collect::<Result<_, _>>()
                    .unwrap();
            separate_batches.append(&mut batches);
        }
        assert_eq!(concat_batches(&schema, &separate_batches), expected);
    }
}

struct EvenIdPredicate;

impl BatchPredicate for EvenIdPredicate {
    fn projected_field_indices(&self) -> &[usize] {
        &[0]
    }
    fn evaluate(&self, batch: &RecordBatch) -> Result<BooleanArray, ArrowError> {
        let ids = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        Ok((0..ids.len())
            .map(|i| Some(ids.value(i) % 2 == 0))
            .collect())
    }
}

struct DynamicIdThreshold {
    generation: AtomicU64,
    max_exclusive: std::sync::atomic::AtomicI32,
}

impl parkay_arrow::DynamicRowFilter for DynamicIdThreshold {
    fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }
    fn current_filter(&self) -> Result<Option<RowFilter>, ArrowError> {
        let limit = self.max_exclusive.load(Ordering::Acquire);
        if limit == i32::MAX {
            Ok(None)
        } else {
            Ok(Some(RowFilter::single(ColumnFilter::lt("id", limit))))
        }
    }
}

#[test]
fn morsels_combine_with_stage1_stage3_and_stage4a_filters() {
    let (schema, file_bytes) = build_morsel_rich_fixture(true);

    // Stage 1 AllMatch: id >= 0 matches every row in the RG; morsel must still restrict rows!
    let all_match_filter = RowFilter::single(ColumnFilter::gt_eq("id", 0_i32));
    let out_stage1: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone())
        .unwrap()
        .with_morsels(vec![RowGroupMorsel::new(0, 300..600)])
        .with_filter(&all_match_filter)
        .unwrap()
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let got_stage1 = concat_batches(&schema, &out_stage1);
    assert_eq!(got_stage1.num_rows(), 300);
    let stage1_ids = got_stage1
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    assert_eq!(stage1_ids.values(), &(300..600_i32).collect::<Vec<_>>());

    // Stage 3 ColumnIndex pruning:
    // Filter id >= 200 AND id < 800:
    // - morsel 0..200 lands purely on Exclude pages -> 0 rows
    // - morsel 300..600 lands purely on AllMatch pages -> 300 rows (resolved in Stage 3!)
    // - morsel 150..250 spans Exclude + AllMatch/MayMatch -> 50 rows (200..250)
    let page_filter =
        RowFilter::single(ColumnFilter::gt_eq("id", 200_i32)).and(ColumnFilter::lt("id", 800_i32));
    for (range, expected_ids) in [
        (0..200_u64, Vec::<i32>::new()),
        (300..600_u64, (300..600_i32).collect()),
        (150..250_u64, (200..250_i32).collect()),
    ] {
        let out: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone())
            .unwrap()
            .with_morsels(vec![RowGroupMorsel::new(0, range)])
            .with_filter(&page_filter)
            .unwrap()
            .build()
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        let got = concat_batches(&schema, &out);
        let ids = got.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
        assert_eq!(ids.values(), expected_ids.as_slice());
    }

    // Stage 4a non-projected filter: project only [payload], filter on non-projected id & tag.
    let proj_payload = Projection::Columns(vec![2]);
    let non_proj_filter = RowFilter::single(ColumnFilter::gt_eq("id", 350_i32))
        .and(ColumnFilter::lt("id", 550_i32))
        .and(ColumnFilter::eq("tag", "alpha"));
    let out_non_proj: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(file_bytes)
        .unwrap()
        .with_projection(&proj_payload)
        .unwrap()
        .with_morsels(vec![RowGroupMorsel::new(0, 300..600)])
        .with_filter(&non_proj_filter)
        .unwrap()
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let got_non_proj = concat_batches(
        &Arc::new(Schema::new(vec![schema.field(2).clone()])),
        &out_non_proj,
    );
    let expected_payloads: Vec<String> = (350..550)
        .filter(|i| i % 4 == 0)
        .map(|i| format!("payload-{i:06}-{}", "z".repeat(128)))
        .collect();
    let payloads_arr = got_non_proj
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let actual_payloads: Vec<String> = (0..payloads_arr.len())
        .map(|i| payloads_arr.value(i).to_owned())
        .collect();
    assert_eq!(actual_payloads, expected_payloads);
}

#[test]
fn morsels_combine_with_deferred_filter_batch_predicate_and_dynamic_filter() {
    let (schema, file_bytes) = build_morsel_rich_fixture(true);
    let open = ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone()).unwrap();
    let rg_rows = open.metadata().row_group_row_count(0).unwrap();
    let oi = decode_rg0_offset_index(&file_bytes, open.metadata(), 0).unwrap();
    let morsels = plan_row_group_morsels(0, rg_rows, Some(&oi), 300);

    // Stage 4b deferred filter + BatchPredicate combined with morsels.
    let deferred_filter =
        RowFilter::single(ColumnFilter::gt_eq("id", 250_i32)).and(ColumnFilter::lt("id", 950_i32));
    let mut deferred_batches = Vec::new();
    for morsel in &morsels {
        let mut batches: Vec<RecordBatch> =
            ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone())
                .unwrap()
                .with_batch_size(64)
                .with_morsels(vec![morsel.clone()])
                .with_filter(&deferred_filter)
                .unwrap()
                .add_batch_predicate(Arc::new(EvenIdPredicate))
                .build()
                .unwrap()
                .collect::<Result<_, _>>()
                .unwrap();
        deferred_batches.append(&mut batches);
    }
    let got_deferred = concat_batches(&schema, &deferred_batches);
    let ids_deferred = got_deferred
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    let expected_ids: Vec<i32> = (250..950_i32).filter(|v| v % 2 == 0).collect();
    assert_eq!(ids_deferred.values(), expected_ids.as_slice());

    // DynamicRowFilter tightening across morsels of the same row group.
    let dyn_filter = Arc::new(DynamicIdThreshold {
        generation: AtomicU64::new(0),
        max_exclusive: std::sync::atomic::AtomicI32::new(i32::MAX),
    });
    let dyn_cloned = Arc::clone(&dyn_filter);
    let dyn_ref: Arc<dyn parkay_arrow::DynamicRowFilter> = dyn_cloned;
    let reader = ParquetRecordBatchReaderBuilder::try_new(file_bytes)
        .unwrap()
        .with_batch_size(300)
        .with_morsels(vec![
            RowGroupMorsel::new(0, 0..300),
            RowGroupMorsel::new(0, 300..600),
            RowGroupMorsel::new(0, 600..900),
            RowGroupMorsel::new(0, 900..1200),
        ])
        .with_dynamic_filter(dyn_ref)
        .build()
        .unwrap();
    let mut collected_ids = Vec::new();
    for (idx, batch) in reader.enumerate() {
        let batch = batch.unwrap();
        let ids = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        collected_ids.extend_from_slice(ids.values());
        if idx == 0 {
            dyn_filter.max_exclusive.store(450, Ordering::Release);
            dyn_filter.generation.fetch_add(1, Ordering::AcqRel);
        }
    }
    assert_eq!(collected_ids, (0..450_i32).collect::<Vec<_>>());
}

#[test]
fn morsel_validation_errors_and_empty_morsel_skipping() {
    let (schema, file_bytes) = build_morsel_rich_fixture(true);

    // Out-of-bounds row group index.
    let rg_err = ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone())
        .unwrap()
        .with_morsels(vec![RowGroupMorsel::new(5, 0..10)])
        .build()
        .unwrap_err();
    assert!(
        matches!(
            rg_err,
            ArrowError::InvalidRowGroup {
                index: 5,
                row_group_count: 1
            }
        ),
        "expected InvalidRowGroup, got {rg_err}"
    );

    // Inverted range (start > end).
    let inv_err = ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone())
        .unwrap()
        .with_morsels(vec![RowGroupMorsel::new(0, Range { start: 50, end: 10 })])
        .build()
        .unwrap_err();
    assert!(
        matches!(inv_err, ArrowError::InvalidRowSelection { .. }),
        "expected InvalidRowSelection for inverted range, got {inv_err}"
    );

    // End exceeds rg_rows.
    let oob_err = ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone())
        .unwrap()
        .with_morsels(vec![RowGroupMorsel::new(0, 100..5000)])
        .build()
        .unwrap_err();
    assert!(
        matches!(oob_err, ArrowError::InvalidRowSelection { .. }),
        "expected InvalidRowSelection for OOB end, got {oob_err}"
    );

    // Empty morsel with start == end > rg_rows must STILL be rejected.
    let empty_oob_err = ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone())
        .unwrap()
        .with_morsels(vec![RowGroupMorsel::new(0, 5000..5000)])
        .build()
        .unwrap_err();
    assert!(
        matches!(empty_oob_err, ArrowError::InvalidRowSelection { .. }),
        "expected InvalidRowSelection for OOB empty range, got {empty_oob_err}"
    );

    // Valid empty morsels are skipped while valid non-empty morsels yield normally.
    let out: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(file_bytes)
        .unwrap()
        .with_morsels(vec![
            RowGroupMorsel::new(0, 0..0),
            RowGroupMorsel::new(0, 10..20),
            RowGroupMorsel::new(0, 1200..1200),
        ])
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let got = concat_batches(&schema, &out);
    assert_eq!(got.num_rows(), 10);
    let ids = got.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    assert_eq!(ids.values(), &(10..20_i32).collect::<Vec<_>>());
}

#[test]
fn single_morsel_with_offset_index_fetches_fewer_bytes_than_full_row_group() {
    let (schema, file_bytes) = build_morsel_rich_fixture(true);

    // Full RG read byte count.
    let (full_reader, full_bytes, _) = CountingReader::new(file_bytes.clone());
    let full_builder = ParquetRecordBatchReaderBuilder::try_new(full_reader).unwrap();
    let after_open_full = full_bytes.load(Ordering::Relaxed);
    drop(
        full_builder
            .build()
            .unwrap()
            .collect::<Result<Vec<RecordBatch>, _>>()
            .unwrap(),
    );
    let full_data_bytes = full_bytes.load(Ordering::Relaxed) - after_open_full;

    // Single 100-row morsel (1 of 12 pages) byte count.
    let (morsel_reader, morsel_bytes, _) = CountingReader::new(file_bytes);
    let morsel_builder = ParquetRecordBatchReaderBuilder::try_new(morsel_reader).unwrap();
    let after_open_morsel = morsel_bytes.load(Ordering::Relaxed);
    let out: Vec<RecordBatch> = morsel_builder
        .with_morsels(vec![RowGroupMorsel::new(0, 200..300)])
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let morsel_data_bytes = morsel_bytes.load(Ordering::Relaxed) - after_open_morsel;

    let got = concat_batches(&schema, &out);
    assert_eq!(got.num_rows(), 100);
    assert!(
        morsel_data_bytes < full_data_bytes / 2,
        "expected single morsel ({morsel_data_bytes} bytes) to fetch strictly fewer bytes \
         than full row group ({full_data_bytes} bytes)"
    );
}

struct RecordingReader {
    inner: Bytes,
    ranges: Arc<std::sync::Mutex<Vec<Range<u64>>>>,
}

impl RecordingReader {
    fn new(inner: Bytes) -> (Self, Arc<std::sync::Mutex<Vec<Range<u64>>>>) {
        let ranges = Arc::new(std::sync::Mutex::new(Vec::new()));
        (
            Self {
                inner,
                ranges: Arc::clone(&ranges),
            },
            ranges,
        )
    }
}

impl ChunkReader for RecordingReader {
    fn len(&self) -> u64 {
        self.inner.len() as u64
    }

    fn get_bytes(&self, range: Range<u64>) -> Result<Bytes, ArrowError> {
        self.ranges.lock().unwrap().push(range.clone());
        self.inner.get_bytes(range)
    }
}

#[test]
fn parquet_file_open_and_from_file_avoids_duplicate_footer_reads() {
    let (schema, file_bytes) = build_morsel_rich_fixture(true);

    // Open footer once via `ParquetFile::open`.
    let (open_reader, open_bytes, open_calls) = CountingReader::new(file_bytes.clone());
    let file = ParquetFile::open(&open_reader, &parkay_arrow::ArrowReaderOptions::new()).unwrap();
    assert_eq!(open_calls.load(Ordering::Relaxed), 1);
    assert!(open_bytes.load(Ordering::Relaxed) > 0);
    assert_eq!(file.row_group_count(), 1);
    assert_eq!(file.arrow_schema(), &schema);
    assert!(file.verify_checksums());

    // Plan morsels using a builder constructed via `from_file` (zero extra footer reads!).
    let (plan_reader, _, plan_calls) = CountingReader::new(file_bytes.clone());
    let plan_builder = ParquetRecordBatchReaderBuilder::from_file(plan_reader, file.clone());
    assert_eq!(
        plan_calls.load(Ordering::Relaxed),
        0,
        "from_file must not perform any footer I/O"
    );
    let morsels = plan_builder.plan_morsels(300).unwrap();
    assert!(morsels.len() >= 3, "expected >= 3 morsels, got {morsels:?}");

    // Read each morsel in a separate worker builder via `from_file` and verify zero footer I/O
    // before `build()` + exact union with full file.
    let mut all_batches = Vec::new();
    for morsel in &morsels {
        let (worker_reader, _, worker_calls) = CountingReader::new(file_bytes.clone());
        let builder = ParquetRecordBatchReaderBuilder::from_file(worker_reader, file.clone())
            .with_morsels(vec![morsel.clone()]);
        assert_eq!(worker_calls.load(Ordering::Relaxed), 0);
        let batches: Vec<RecordBatch> = builder.build().unwrap().collect::<Result<_, _>>().unwrap();
        all_batches.extend(batches);
    }

    let expected = concat_batches(
        &schema,
        &ParquetRecordBatchReaderBuilder::try_new(file_bytes)
            .unwrap()
            .build()
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap(),
    );
    let got = concat_batches(&schema, &all_batches);
    assert_eq!(got, expected);
}

#[test]
fn sync_with_byte_range_caches_driving_offset_index_and_partitions_cleanly() {
    let (schema, file_bytes) = build_morsel_rich_fixture(true);
    let file_size = file_bytes.len() as u64;
    let file = ParquetFile::open(&file_bytes, &parkay_arrow::ArrowReaderOptions::new()).unwrap();

    let expected = concat_batches(
        &schema,
        &ParquetRecordBatchReaderBuilder::from_file(file_bytes.clone(), file.clone())
            .build()
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap(),
    );

    for partitions in [1_u64, 2, 3, 5, 8] {
        let mut all_batches = Vec::new();
        for part in 0..partitions {
            let start = (part * file_size) / partitions;
            let end = ((part + 1) * file_size) / partitions;

            let (rec_reader, recorded) = RecordingReader::new(file_bytes.clone());
            let builder = ParquetRecordBatchReaderBuilder::from_file(rec_reader, file.clone())
                .with_byte_range(start..end)
                .unwrap();

            let oi_ranges_fetched: Vec<Range<u64>> = recorded.lock().unwrap().clone();
            recorded.lock().unwrap().clear();

            let batches: Vec<RecordBatch> =
                builder.build().unwrap().collect::<Result<_, _>>().unwrap();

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
            "byte-range partition union mismatch for {partitions} partitions"
        );
    }
}

#[test]
fn row_group_decoder_try_new_morsel_and_with_row_range() {
    let (schema, file_bytes) = build_morsel_rich_fixture(true);
    let file = ParquetFile::open(&file_bytes, &parkay_arrow::ArrowReaderOptions::new()).unwrap();
    let rg_rows = file.metadata().row_group_row_count(0).unwrap();

    // `with_row_range(0..rg_rows)` is a zero-cost no-op without allocating a selection bitmask.
    let whole_decoder = RowGroupDecoder::try_new(
        Arc::new(file.plan().clone()),
        Arc::clone(file.parquet_schema_arc()),
        file.metadata(),
        0,
        file.limits(),
    )
    .unwrap()
    .with_row_range(0..rg_rows)
    .unwrap();
    assert!(!whole_decoder.has_selection());

    // `try_new_morsel` decodes the exact sub-range.
    let morsel = RowGroupMorsel::new(0, 150..275);
    let mut decoder = RowGroupDecoder::try_new_morsel(
        Arc::new(file.plan().clone()),
        Arc::clone(file.parquet_schema_arc()),
        file.metadata(),
        &morsel,
        file.limits(),
    )
    .unwrap();
    assert!(decoder.has_selection());
    let mut batches = Vec::new();
    while let Some(batch) = decoder.next_batch(&file_bytes, 64).unwrap() {
        batches.push(batch);
    }
    let got = concat_batches(&schema, &batches);
    assert_eq!(got.num_rows(), 125);
    let ids = got.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    assert_eq!(ids.values(), &(150..275_i32).collect::<Vec<_>>());

    // Empty valid range yields zero batches.
    let mut empty_decoder = RowGroupDecoder::try_new_morsel(
        Arc::new(file.plan().clone()),
        Arc::clone(file.parquet_schema_arc()),
        file.metadata(),
        &RowGroupMorsel::new(0, 50..50),
        file.limits(),
    )
    .unwrap();
    assert!(empty_decoder.next_batch(&file_bytes, 64).unwrap().is_none());

    // Inverted range fails with `InvalidRowSelection`.
    let inv_err = RowGroupDecoder::try_new_morsel(
        Arc::new(file.plan().clone()),
        Arc::clone(file.parquet_schema_arc()),
        file.metadata(),
        &RowGroupMorsel::new(0, Range { start: 80, end: 20 }),
        file.limits(),
    )
    .unwrap_err();
    assert!(matches!(inv_err, ArrowError::InvalidRowSelection { .. }));

    // Out-of-bounds range fails with `InvalidRowSelection`.
    let oob_err = RowGroupDecoder::try_new_morsel(
        Arc::new(file.plan().clone()),
        Arc::clone(file.parquet_schema_arc()),
        file.metadata(),
        &RowGroupMorsel::new(0, 0..(rg_rows + 1)),
        file.limits(),
    )
    .unwrap_err();
    assert!(matches!(oob_err, ArrowError::InvalidRowSelection { .. }));
}

#[test]
fn row_filter_string_patterns_and_ascii_case_insensitive() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("url", DataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4, 5])),
            Arc::new(StringArray::from(vec![
                Some("https://shop.example.com/checkout/cart"),
                Some("HTTPS://SHOP.EXAMPLE.COM/CHECKOUT/PAY"),
                Some("https://shop.example.com/products/4410"),
                Some("alpha"),
                Some("ALPHA"),
                None,
            ])),
        ],
    )
    .unwrap();

    for dict_enabled in [false, true] {
        let props = WriterProperties::builder()
            .set_dictionary_enabled(dict_enabled)
            .build();
        let file_bytes = write_batches(std::slice::from_ref(&batch), props);

        let run = |filter: RowFilter| -> Vec<i32> {
            let reader = ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone())
                .unwrap()
                .with_filter(&filter)
                .unwrap()
                .build()
                .unwrap();
            let mut ids = Vec::new();
            for b in reader {
                let b = b.unwrap();
                let col = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
                ids.extend(col.values().iter().copied());
            }
            ids
        };

        assert_eq!(
            run(RowFilter::new(vec![ColumnFilter::starts_with(
                "url",
                "https://shop.example.com/checkout/",
            )])),
            vec![0]
        );
        assert_eq!(
            run(RowFilter::new(vec![ColumnFilter::ends_with(
                "url", "/cart"
            )])),
            vec![0]
        );
        assert_eq!(
            run(RowFilter::new(vec![ColumnFilter::contains("url", "4410")])),
            vec![2]
        );
        assert_eq!(
            run(RowFilter::new(vec![ColumnFilter::like(
                "url",
                "https://%example%/products/____",
            )])),
            vec![2]
        );
        assert_eq!(
            run(RowFilter::new(vec![ColumnFilter::ilike(
                "url",
                "https://shop.example.com/checkout/%",
            )])),
            vec![0, 1]
        );
        assert_eq!(
            run(RowFilter::new(vec![ColumnFilter::eq_ignore_ascii_case(
                "url", "alpha",
            )])),
            vec![3, 4]
        );
    }
}

#[test]
fn row_filter_encoded_pushdown_disabled_matches_enabled() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("url", DataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2, 3])),
            Arc::new(StringArray::from(vec![
                Some("https://shop.example.com/checkout/cart"),
                Some("HTTPS://SHOP.EXAMPLE.COM/CHECKOUT/PAY"),
                Some("https://shop.example.com/products/4410"),
                None,
            ])),
        ],
    )
    .unwrap();
    let props = WriterProperties::builder()
        .set_dictionary_enabled(true)
        .build();
    let file_bytes = write_batches(std::slice::from_ref(&batch), props);

    let file_no_pushdown = ParquetFile::open(
        &file_bytes,
        &parkay_arrow::ArrowReaderOptions::new().with_encoded_pushdown(false),
    )
    .unwrap();
    assert!(!file_no_pushdown.encoded_pushdown());
    let filter = RowFilter::new(vec![ColumnFilter::ilike(
        "url",
        "https://shop.example.com/checkout/%",
    )]);
    let reader_off = ParquetRecordBatchReaderBuilder::from_file(file_bytes, file_no_pushdown)
        .with_filter(&filter)
        .unwrap()
        .build()
        .unwrap();
    let mut ids_off = Vec::new();
    for b in reader_off {
        let b = b.unwrap();
        let col = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
        ids_off.extend(col.values().iter().copied());
    }
    assert_eq!(ids_off, vec![0, 1]);
}

#[test]
fn optional_struct_required_non_driver_leaf_filter_respects_parent_nulls() {
    use arrow_array::StructArray;
    use arrow_buffer::NullBuffer;
    use arrow_schema::Fields;

    let struct_fields = Fields::from(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
        Field::new("c", DataType::Utf8, false),
    ]);
    let schema = Arc::new(Schema::new(vec![Field::new(
        "s",
        DataType::Struct(struct_fields.clone()),
        true,
    )]));

    // Row 0: s = NULL (child placeholders are 0 / ""), Row 1: s = { a: 1, b: 42, c: "hello" }.
    let s_array = StructArray::try_new(
        struct_fields,
        vec![
            Arc::new(Int32Array::from(vec![0, 1])),
            Arc::new(Int32Array::from(vec![0, 42])),
            Arc::new(StringArray::from(vec!["", "hello"])),
        ],
        Some(NullBuffer::from(vec![false, true])),
    )
    .unwrap();
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(s_array)]).unwrap();

    for (stats, dict_enabled) in [
        (EnabledStatistics::None, false),
        (EnabledStatistics::None, true),
        (EnabledStatistics::Page, false),
        (EnabledStatistics::Page, true),
    ] {
        let props = WriterProperties::builder()
            .set_statistics_enabled(stats)
            .set_dictionary_enabled(dict_enabled)
            .build();
        let file_bytes = write_batches(std::slice::from_ref(&batch), props);

        let run = |filter: RowFilter| -> RecordBatch {
            let batches: Vec<RecordBatch> =
                ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone())
                    .unwrap()
                    .with_projection(&Projection::All)
                    .unwrap()
                    .with_filter(&filter)
                    .unwrap()
                    .build()
                    .unwrap()
                    .collect::<Result<_, _>>()
                    .unwrap();
            concat_batches(&schema, &batches)
        };

        // `s.b IS NULL` matches Row 0 (parent `s` is NULL); `IS NOT NULL` matches Row 1 only.
        let is_null_b = run(RowFilter::single(ColumnFilter::is_null("s.b")));
        assert_eq!(
            is_null_b.num_rows(),
            1,
            "stats={stats:?} dict={dict_enabled}"
        );
        assert!(is_null_b.column(0).is_null(0));

        let is_not_null_b = run(RowFilter::single(ColumnFilter::is_not_null("s.b")));
        assert_eq!(
            is_not_null_b.num_rows(),
            1,
            "stats={stats:?} dict={dict_enabled}"
        );
        assert!(is_not_null_b.column(0).is_valid(0));
        let struct_col = is_not_null_b
            .column(0)
            .as_any()
            .downcast_ref::<StructArray>()
            .unwrap();
        let b_col = struct_col
            .column(1)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        assert_eq!(b_col.value(0), 42);

        // Predicates matching Row 0's stripped placeholder (`0`) or `!= 42` must return 0 rows.
        for pred in [
            ColumnFilter::eq("s.b", 0_i32),
            ColumnFilter::lt("s.b", 10_i32),
            ColumnFilter::not_eq("s.b", 42_i32),
            ColumnFilter::eq("s.c", ""),
        ] {
            assert_eq!(
                run(RowFilter::single(pred)).num_rows(),
                0,
                "null struct row matched for stats={stats:?} dict={dict_enabled}"
            );
        }

        // Same checks on non-driver `REQUIRED Utf8` (including dictionary-encoded) leaf `s.c`.
        let is_null_c = run(RowFilter::single(ColumnFilter::is_null("s.c")));
        assert_eq!(is_null_c.num_rows(), 1);
        assert!(is_null_c.column(0).is_null(0));

        let is_not_null_c = run(RowFilter::single(ColumnFilter::is_not_null("s.c")));
        assert_eq!(is_not_null_c.num_rows(), 1);
        assert!(is_not_null_c.column(0).is_valid(0));

        assert_eq!(
            run(RowFilter::single(ColumnFilter::eq("s.c", "hello"))).num_rows(),
            1
        );
    }
}

fn build_large_sparse_offset_index_file() -> (Arc<Schema>, Bytes) {
    const TOTAL_ROWS: usize = 1_100_000;
    const TARGET_ROW: usize = 1_095_000;
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]));
    let mut a_vals = vec![0_i32; TOTAL_ROWS];
    a_vals[TARGET_ROW] = 1;
    let b_vals: Vec<i32> = (0..i32::try_from(TOTAL_ROWS).unwrap()).collect();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(a_vals)),
            Arc::new(Int32Array::from(b_vals)),
        ],
    )
    .unwrap();

    // Small data pages (10,000 rows each -> 110 pages) so `MAX_SKIP_STEP` (1,048,576)
    // lands strictly inside an unfetched page [1_040_000..1_050_000).
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(TOTAL_ROWS))
        .set_data_page_row_count_limit(10_000)
        .set_write_batch_size(10_000)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_dictionary_enabled(false)
        .build();
    let file_bytes = write_batches(&[batch], props);
    (schema, file_bytes)
}

#[test]
fn skip_leaf_gap_exceeding_max_skip_step_with_sparse_offset_index_sync() {
    let (schema, file_bytes) = build_large_sparse_offset_index_file();
    let filter = RowFilter::single(ColumnFilter::eq("a", 1_i32));

    let batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(file_bytes)
        .unwrap()
        .with_projection(&Projection::All)
        .unwrap()
        .with_filter(&filter)
        .unwrap()
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let combined = concat_batches(&schema, &batches);
    assert_eq!(combined.num_rows(), 1);
    let a = combined
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    let b = combined
        .column(1)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    assert_eq!(a.value(0), 1);
    assert_eq!(b.value(0), 1_095_000);
}

#[cfg(feature = "async")]
#[tokio::test]
async fn skip_leaf_gap_exceeding_max_skip_step_with_sparse_offset_index_async() {
    use std::future::poll_fn;
    use std::pin::Pin;

    use futures_core::Stream as _;
    use parkay_arrow::ParquetRecordBatchStreamBuilder;

    let (schema, file_bytes) = build_large_sparse_offset_index_file();
    let filter = RowFilter::single(ColumnFilter::eq("a", 1_i32));

    let mut stream = ParquetRecordBatchStreamBuilder::try_new(file_bytes)
        .await
        .unwrap()
        .with_projection(&Projection::All)
        .unwrap()
        .with_filter(&filter)
        .unwrap()
        .build()
        .unwrap();
    let mut batches = Vec::new();
    while let Some(item) = poll_fn(|cx| Pin::new(&mut stream).poll_next(cx)).await {
        batches.push(item.unwrap());
    }
    let combined = concat_batches(&schema, &batches);
    assert_eq!(combined.num_rows(), 1);
    let a = combined
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    let b = combined
        .column(1)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    assert_eq!(a.value(0), 1);
    assert_eq!(b.value(0), 1_095_000);
}

/// Encodes a minimal valid `PAR1` Parquet file (~90 bytes) declaring one `INT32` column
/// `"a"` and one row group whose `num_rows` is `declared_rg_rows`, with no statistics.
fn craft_minimal_parquet_with_rg_rows(declared_rg_rows: i64) -> Bytes {
    fn write_varint(buf: &mut Vec<u8>, mut v: u64) {
        while v >= 0x80 {
            buf.push((v as u8 & 0x7F) | 0x80);
            v >>= 7;
        }
        buf.push(v as u8);
    }
    fn write_i32(buf: &mut Vec<u8>, last: &mut i16, id: i16, v: i32) {
        write_hdr(buf, last, id, 0x05);
        write_varint(buf, u64::from(((v << 1) ^ (v >> 31)).cast_unsigned()));
    }
    fn write_i64(buf: &mut Vec<u8>, last: &mut i16, id: i16, v: i64) {
        write_hdr(buf, last, id, 0x06);
        write_varint(buf, ((v << 1) ^ (v >> 63)).cast_unsigned());
    }
    fn write_hdr(buf: &mut Vec<u8>, last_id: &mut i16, id: i16, ty: u8) {
        let delta = u8::try_from(id - *last_id).unwrap();
        assert!((1..=15).contains(&delta));
        buf.push((delta << 4) | ty);
        *last_id = id;
    }
    fn write_bin(buf: &mut Vec<u8>, bytes: &[u8]) {
        write_varint(buf, bytes.len() as u64);
        buf.extend_from_slice(bytes);
    }

    let mut footer = Vec::new();
    let mut fm_last = 0_i16;
    write_i32(&mut footer, &mut fm_last, 1, 2); // version = 2
    write_hdr(&mut footer, &mut fm_last, 2, 0x09); // schema: list<SchemaElement>
    footer.push((2 << 4) | 0x0C);
    {
        let mut last = 0;
        write_hdr(&mut footer, &mut last, 4, 0x08);
        write_bin(&mut footer, b"schema");
        write_i32(&mut footer, &mut last, 5, 1);
        footer.push(0);
    }
    {
        let mut last = 0;
        write_i32(&mut footer, &mut last, 1, 1); // INT32
        write_i32(&mut footer, &mut last, 3, 0); // REQUIRED
        write_hdr(&mut footer, &mut last, 4, 0x08);
        write_bin(&mut footer, b"a");
        footer.push(0);
    }
    write_i64(&mut footer, &mut fm_last, 3, declared_rg_rows);
    write_hdr(&mut footer, &mut fm_last, 4, 0x09); // row_groups: list<RowGroup>
    footer.push((1 << 4) | 0x0C);
    {
        let mut rg_last = 0;
        write_hdr(&mut footer, &mut rg_last, 1, 0x09); // columns: list<ColumnChunk>
        footer.push((1 << 4) | 0x0C);
        {
            let mut chunk_last = 0;
            write_i64(&mut footer, &mut chunk_last, 2, 0); // file_offset
            write_hdr(&mut footer, &mut chunk_last, 3, 0x0C); // meta_data
            {
                let mut meta_last = 0;
                write_i32(&mut footer, &mut meta_last, 1, 1); // type = INT32
                write_hdr(&mut footer, &mut meta_last, 2, 0x09); // encodings = [PLAIN]
                footer.push((1 << 4) | 0x05);
                write_varint(&mut footer, 0);
                write_hdr(&mut footer, &mut meta_last, 3, 0x09); // path_in_schema = ["a"]
                footer.push((1 << 4) | 0x08);
                write_bin(&mut footer, b"a");
                write_i32(&mut footer, &mut meta_last, 4, 0); // codec = UNCOMPRESSED
                write_i64(&mut footer, &mut meta_last, 5, declared_rg_rows); // num_values
                write_i64(&mut footer, &mut meta_last, 6, 4); // total_uncompressed_size
                write_i64(&mut footer, &mut meta_last, 7, 4); // total_compressed_size
                write_i64(&mut footer, &mut meta_last, 9, 4); // data_page_offset
                footer.push(0);
            }
            footer.push(0);
        }
        write_i64(&mut footer, &mut rg_last, 2, 4); // total_byte_size
        write_i64(&mut footer, &mut rg_last, 3, declared_rg_rows); // num_rows
        footer.push(0);
    }
    footer.push(0);

    let mut file = Vec::with_capacity(16 + footer.len());
    file.extend_from_slice(b"PAR1");
    file.extend_from_slice(&[0_u8; 4]);
    file.extend_from_slice(&footer);
    file.extend_from_slice(&u32::try_from(footer.len()).unwrap().to_le_bytes());
    file.extend_from_slice(b"PAR1");
    Bytes::from(file)
}

#[test]
fn filter_rejects_huge_declared_row_group_without_bitmask_amplification() {
    let file_bytes = craft_minimal_parquet_with_rg_rows(i64::from(u32::MAX));
    assert!(
        file_bytes.len() < 200,
        "crafted file should be tiny, got {} bytes",
        file_bytes.len()
    );

    let filter = RowFilter::single(ColumnFilter::eq("a", 1_i32));
    let mut reader = ParquetRecordBatchReaderBuilder::try_new(file_bytes)
        .unwrap()
        .with_filter(&filter)
        .unwrap()
        .build()
        .unwrap();
    let is_invalid_row_selection = |err: &arrow_schema::ArrowError| -> bool {
        match err {
            arrow_schema::ArrowError::ExternalError(inner) => matches!(
                inner.downcast_ref::<ArrowError>(),
                Some(ArrowError::InvalidRowSelection { .. })
            ),
            _ => false,
        }
    };

    let err = reader.next().unwrap().unwrap_err();
    assert!(
        is_invalid_row_selection(&err),
        "expected InvalidRowSelection rejecting oversized filter bitmask, got {err:?}"
    );

    // Tighter `Limits::page_size_max` also bounds filter bitmask allocation.
    let smaller_crafted = craft_minimal_parquet_with_rg_rows(2_000_000);
    let tight_limits = parkay::Limits::new().with_page_size_max(64 * 1024);
    let mut tight_reader = ParquetRecordBatchReaderBuilder::try_new_with_options(
        smaller_crafted,
        parkay_arrow::ArrowReaderOptions::new().with_limits(tight_limits),
    )
    .unwrap()
    .with_filter(&filter)
    .unwrap()
    .build()
    .unwrap();
    let tight_err = tight_reader.next().unwrap().unwrap_err();
    assert!(
        is_invalid_row_selection(&tight_err),
        "expected InvalidRowSelection under tight page_size_max, got {tight_err:?}"
    );
}

fn read_matching_ids(
    file_bytes: Bytes,
    filter: &RowFilter,
    projection: &Projection,
    preserve_dict: bool,
) -> Vec<i32> {
    let mut opts = parkay_arrow::ArrowReaderOptions::new();
    if preserve_dict {
        opts = opts.with_schema_options(
            parkay_arrow::ArrowSchemaOptions::new()
                .with_dictionary_policy(parkay_arrow::DictionaryPolicy::Preserve),
        );
    }
    let reader = ParquetRecordBatchReaderBuilder::try_new_with_options(file_bytes, opts)
        .unwrap()
        .with_projection(projection)
        .unwrap()
        .with_filter(filter)
        .unwrap()
        .build()
        .unwrap();
    let mut ids = Vec::new();
    for batch in reader {
        let batch = batch.unwrap();
        let col = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        ids.extend(col.values().iter().copied());
    }
    ids
}

fn make_total_order_float_test_batch() -> RecordBatch {
    use arrow_array::types::{ArrowPrimitiveType, Float16Type};
    use arrow_array::{Float16Array, Float32Array, Float64Array};

    type F16 = <Float16Type as ArrowPrimitiveType>::Native;

    let neg_nan_64 = f64::from_bits(f64::NAN.to_bits() | (1_u64 << 63));
    let pos_nan_64 = f64::from_bits(f64::NAN.to_bits() & !(1_u64 << 63));
    let neg_nan_32 = f32::from_bits(f32::NAN.to_bits() | (1_u32 << 31));
    let pos_nan_32 = f32::from_bits(f32::NAN.to_bits() & !(1_u32 << 31));

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("f64", DataType::Float64, true),
        Field::new("f32", DataType::Float32, true),
        Field::new("f16", DataType::Float16, true),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4, 5, 6, 7, 8])),
            Arc::new(Float64Array::from(vec![
                Some(neg_nan_64),
                Some(f64::NEG_INFINITY),
                Some(-1.0),
                Some(-0.0),
                Some(0.0),
                Some(1.0),
                Some(f64::INFINITY),
                Some(pos_nan_64),
                None,
            ])),
            Arc::new(Float32Array::from(vec![
                Some(neg_nan_32),
                Some(f32::NEG_INFINITY),
                Some(-1.0),
                Some(-0.0),
                Some(0.0),
                Some(1.0),
                Some(f32::INFINITY),
                Some(pos_nan_32),
                None,
            ])),
            Arc::new(Float16Array::from(vec![
                Some(F16::from_bits(0xFE00)),
                Some(F16::from_bits(0xFC00)),
                Some(F16::from_f32(-1.0)),
                Some(F16::from_bits(0x8000)),
                Some(F16::from_bits(0x0000)),
                Some(F16::from_f32(1.0)),
                Some(F16::from_bits(0x7C00)),
                Some(F16::from_bits(0x7E00)),
                None,
            ])),
        ],
    )
    .unwrap()
}

fn total_order_float_filter_cases() -> Vec<(&'static str, ColumnFilter, Vec<i32>)> {
    use parkay_arrow::FloatOrder;

    let neg_nan_64 = f64::from_bits(f64::NAN.to_bits() | (1_u64 << 63));
    let pos_nan_64 = f64::from_bits(f64::NAN.to_bits() & !(1_u64 << 63));
    let neg_nan_32 = f32::from_bits(f32::NAN.to_bits() | (1_u32 << 31));
    let pos_nan_32 = f32::from_bits(f32::NAN.to_bits() & !(1_u32 << 31));
    let tot = |cf: ColumnFilter| cf.with_float_order(FloatOrder::Total);

    let mut cases = vec![
        ("f64", tot(ColumnFilter::eq("f64", -0.0_f64)), vec![3]),
        ("f64", tot(ColumnFilter::eq("f64", 0.0_f64)), vec![4]),
        (
            "f64",
            tot(ColumnFilter::not_eq("f64", 0.0_f64)),
            vec![0, 1, 2, 3, 5, 6, 7],
        ),
        (
            "f64",
            tot(ColumnFilter::lt("f64", 0.0_f64)),
            vec![0, 1, 2, 3],
        ),
        (
            "f64",
            tot(ColumnFilter::lt_eq("f64", -0.0_f64)),
            vec![0, 1, 2, 3],
        ),
        (
            "f64",
            tot(ColumnFilter::gt("f64", -0.0_f64)),
            vec![4, 5, 6, 7],
        ),
        ("f64", tot(ColumnFilter::gt_eq("f64", pos_nan_64)), vec![7]),
        ("f64", tot(ColumnFilter::eq("f64", neg_nan_64)), vec![0]),
        (
            "f64",
            tot(ColumnFilter::between("f64", -0.0_f64, 1.0_f64)),
            vec![3, 4, 5],
        ),
        (
            "f64",
            tot(ColumnFilter::is_in(
                "f64",
                [neg_nan_64, 0.0_f64, pos_nan_64],
            )),
            vec![0, 4, 7],
        ),
        ("f64", ColumnFilter::eq("f64", 0.0_f64), vec![3, 4]),
        ("f32", tot(ColumnFilter::eq("f32", -0.0_f32)), vec![3]),
        (
            "f32",
            tot(ColumnFilter::lt("f32", 0.0_f32)),
            vec![0, 1, 2, 3],
        ),
        ("f32", tot(ColumnFilter::gt("f32", 1.0_f32)), vec![6, 7]),
        (
            "f32",
            tot(ColumnFilter::between("f32", neg_nan_32, -1.0_f32)),
            vec![0, 1, 2],
        ),
        (
            "f32",
            tot(ColumnFilter::is_in("f32", [-0.0_f32, pos_nan_32])),
            vec![3, 7],
        ),
    ];
    cases.extend(total_order_f16_filter_cases());
    cases
}

fn total_order_f16_filter_cases() -> Vec<(&'static str, ColumnFilter, Vec<i32>)> {
    use arrow_array::types::{ArrowPrimitiveType, Float16Type};
    use parkay_arrow::FloatOrder;

    type F16 = <Float16Type as ArrowPrimitiveType>::Native;

    let f16_val = |bits: u16| FilterValue::FixedLenByteArray(bits.to_le_bytes().to_vec());
    let f16_cf = |pred| ColumnFilter::new("f16", pred).with_float_order(FloatOrder::Total);
    let pos_one = F16::from_f32(1.0).to_bits();

    vec![
        ("f16", f16_cf(FilterPredicate::Eq(f16_val(0x8000))), vec![3]),
        ("f16", f16_cf(FilterPredicate::Eq(f16_val(0x0000))), vec![4]),
        (
            "f16",
            f16_cf(FilterPredicate::NotEq(f16_val(0x0000))),
            vec![0, 1, 2, 3, 5, 6, 7],
        ),
        (
            "f16",
            f16_cf(FilterPredicate::Lt(f16_val(0x0000))),
            vec![0, 1, 2, 3],
        ),
        (
            "f16",
            f16_cf(FilterPredicate::Gt(f16_val(pos_one))),
            vec![6, 7],
        ),
        (
            "f16",
            f16_cf(FilterPredicate::Between {
                low: f16_val(0x8000),
                high: f16_val(pos_one),
            }),
            vec![3, 4, 5],
        ),
        (
            "f16",
            f16_cf(FilterPredicate::In(vec![
                f16_val(0xFE00),
                f16_val(0x0000),
                f16_val(0x7E00),
            ])),
            vec![0, 4, 7],
        ),
    ]
}

#[test]
fn float_total_order_eager_and_deferred_pushdown_f32_f64_f16() {
    use parkay_arrow::FloatOrder;

    let batch = make_total_order_float_test_batch();
    let cases = total_order_float_filter_cases();

    for dict_enabled in [false, true] {
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(3))
            .set_dictionary_enabled(dict_enabled)
            .set_column_dictionary_enabled(parquet::schema::types::ColumnPath::from("id"), false)
            .set_statistics_enabled(EnabledStatistics::Page)
            .build();
        let file_bytes = write_batches(std::slice::from_ref(&batch), props);

        for (col_name, cf, expected) in &cases {
            let rf = RowFilter::single(cf.clone());
            let eager =
                read_matching_ids(file_bytes.clone(), &rf, &Projection::names(["id"]), false);
            assert_eq!(
                &eager, expected,
                "eager mismatch dict={dict_enabled} filter={cf:?}"
            );
            let deferred = read_matching_ids(
                file_bytes.clone(),
                &rf,
                &Projection::names(["id", col_name]),
                false,
            );
            assert_eq!(
                &deferred, expected,
                "deferred mismatch dict={dict_enabled} filter={cf:?}"
            );
            if dict_enabled {
                let deferred_dict = read_matching_ids(
                    file_bytes.clone(),
                    &rf,
                    &Projection::names(["id", col_name]),
                    true,
                );
                assert_eq!(
                    &deferred_dict, expected,
                    "deferred dict-preserved mismatch filter={cf:?}"
                );
            }
        }

        // Mixed Sql + Total predicates on the SAME column: `f64 = 0.0 (Sql -> {-0.0, +0.0})`
        // AND `f64 < 0.0 (Total -> {..., -0.0})` must intersect to ONLY row 3 (`-0.0`).
        let mixed = RowFilter::single(ColumnFilter::eq("f64", 0.0_f64))
            .and(ColumnFilter::lt("f64", 0.0_f64).with_float_order(FloatOrder::Total));
        assert_eq!(
            read_matching_ids(
                file_bytes.clone(),
                &mixed,
                &Projection::names(["id"]),
                false
            ),
            vec![3]
        );
        assert_eq!(
            read_matching_ids(file_bytes, &mixed, &Projection::names(["id", "f64"]), false),
            vec![3]
        );
    }
}

#[test]
fn stage4a_overlapping_page_slices_on_same_column_do_not_fail_missing_bytes() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("x", DataType::Int32, false),
    ]));
    // Three distinct pages on `x`:
    // Page 0: [10, 20] (contains 15 in min/max -> EvalMasked for `x != 15`)
    // Page 1: [50, 60] (contains 55 in min/max -> EvalMasked for `x != 55`)
    // Page 2: [80, 90] (all 3 pages match `x IN [10, 20, 50, 60, 80]` -> coalesced wider slice)
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4, 5])),
            Arc::new(Int32Array::from(vec![10, 20, 50, 60, 80, 90])),
        ],
    )
    .unwrap();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(6))
        .set_write_batch_size(2)
        .set_data_page_row_count_limit(2)
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let file_bytes = write_batches(std::slice::from_ref(&batch), props);

    let rf = RowFilter::new(vec![
        ColumnFilter::not_eq("x", 15_i32),
        ColumnFilter::not_eq("x", 55_i32),
        ColumnFilter::new(
            "x",
            FilterPredicate::In(vec![
                FilterValue::Int32(10),
                FilterValue::Int32(20),
                FilterValue::Int32(50),
                FilterValue::Int32(60),
                FilterValue::Int32(80),
            ]),
        ),
    ]);
    let got = read_matching_ids(file_bytes, &rf, &Projection::names(["id"]), false);
    assert_eq!(got, vec![0, 1, 2, 3, 4]);
}

#[test]
fn plan_morsels_preserves_disjoint_ranges_and_validates_middle_ranges() {
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from_iter_values(0..100))],
    )
    .unwrap();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(100))
        .set_write_batch_size(10)
        .set_data_page_row_count_limit(10)
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let file_bytes = write_batches(std::slice::from_ref(&batch), props);

    let planned = ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone())
        .unwrap()
        .with_morsels([RowGroupMorsel::from_ranges(0, vec![0..20, 80..100])])
        .plan_morsels(10)
        .unwrap();
    assert_ne!(planned.len(), 0);
    let mut covered_rows = Vec::new();
    for morsel in &planned {
        for range in morsel.row_ranges() {
            assert!(
                range.end <= 20 || range.start >= 80,
                "planned morsel unexpectedly covers excluded gap 20..80: {range:?}"
            );
            covered_rows.extend(range.start..range.end);
        }
    }
    let expected: Vec<u64> = (0..20).chain(80..100).collect();
    assert_eq!(covered_rows, expected);

    // Invalid middle ranges (inverted, out-of-bounds, out-of-order) must be rejected.
    for bad_ranges in [
        vec![0..10, Range { start: 50, end: 20 }, 60..70],
        vec![0..10, 999..1000, 20..30],
        vec![0..10, 50..60, 20..30, 80..90],
    ] {
        let err = ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone())
            .unwrap()
            .with_morsels([RowGroupMorsel::from_ranges(0, bad_ranges)])
            .plan_morsels(10)
            .unwrap_err();
        assert!(matches!(err, ArrowError::InvalidRowSelection { .. }));
    }
}

#[derive(Debug)]
struct Mod4BatchPredicate {
    col_idx: usize,
}

impl BatchPredicate for Mod4BatchPredicate {
    fn projected_field_indices(&self) -> &[usize] {
        std::slice::from_ref(&self.col_idx)
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<BooleanArray, ArrowError> {
        let vals = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        Ok(BooleanArray::from_iter(
            vals.values().iter().map(|&v| Some(v % 2 == 0)),
        ))
    }
}

#[test]
fn metrics_do_not_double_count_stage4a_plus_batch_predicate_and_byte_range_pruning() {
    use parkay_arrow::ArrowReaderMetrics;

    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, false),
    ]));
    // RG 0: a in 0..100 (50 pass `a >= 50`, then 25 pass `b % 2 == 0`)
    // RG 1: a in -100..0 (pruned at Stage 1 by `a >= 50`)
    let rg0 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from_iter_values(0..100)),
            Arc::new(Int32Array::from_iter_values(0..100)),
        ],
    )
    .unwrap();
    let rg1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from_iter_values(-100..0)),
            Arc::new(Int32Array::from_iter_values(0..100)),
        ],
    )
    .unwrap();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(100))
        .set_write_batch_size(25)
        .set_data_page_row_count_limit(25)
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let file_bytes = write_batches(&[rg0, rg1], props);

    // Stage 4a (`a >= 40` on unprojected `a`, splitting page 1 [25..50] so Stage 4a runs
    // and prunes 15 rows while passing 60 rows) + Stage 4b `BatchPredicate` (`b % 2 == 0`
    // keeping 30 of those 60 and pruning 30):
    let metrics = Arc::new(ArrowReaderMetrics::new());
    let rf = RowFilter::single(ColumnFilter::gt_eq("a", 40_i32));
    let batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone())
        .unwrap()
        .with_projection(&Projection::names(["b"]))
        .unwrap()
        .with_filter(&rf)
        .unwrap()
        .add_batch_predicate(Arc::new(Mod4BatchPredicate { col_idx: 0 }))
        .with_metrics(Arc::clone(&metrics))
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(total_rows, 30);
    assert_eq!(metrics.row_groups_pruned_statistics(), 1);
    assert_eq!(metrics.rows_matched_pushdown(), 30);
    assert_eq!(metrics.rows_pruned_pushdown(), 45);

    // Tiled `with_byte_range` with filter must count the pruned RG exactly once across
    // partitions, regardless of whether `with_metrics` is called before or after `with_byte_range`.
    let mid = file_bytes.len() as u64 / 2;
    let tiled_metrics = Arc::new(ArrowReaderMetrics::new());
    let mut tiled_rows = 0_usize;
    for byte_range in [0..mid, mid..file_bytes.len() as u64] {
        let part_batches: Vec<RecordBatch> =
            ParquetRecordBatchReaderBuilder::try_new(file_bytes.clone())
                .unwrap()
                .with_projection(&Projection::names(["b"]))
                .unwrap()
                .with_filter(&rf)
                .unwrap()
                .with_byte_range(byte_range)
                .unwrap()
                .with_metrics(Arc::clone(&tiled_metrics))
                .build()
                .unwrap()
                .collect::<Result<_, _>>()
                .unwrap();
        tiled_rows += part_batches
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>();
    }
    assert_eq!(tiled_rows, 60);
    assert_eq!(tiled_metrics.row_groups_pruned_statistics(), 1);
    assert!(tiled_metrics.bytes_scanned() > 0);
}
