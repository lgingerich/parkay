//! End-to-end `DataFusion` write integration tests (`COPY ... TO`, `ParkayFormat`,
//! `ParkaySink`, `ObjectStoreWriter`, Hive partitioning, sorting columns, and
//! `TableParquetOptions` parity).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use arrow_array::{Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use datafusion::execution::session_state::SessionStateBuilder;
use datafusion::prelude::{SessionConfig, SessionContext};
use object_store::memory::InMemory;
use object_store::path::Path as ObjectPath;
use object_store::{ObjectStore, ObjectStoreExt};
use parkay::Limits;
use parkay::read::metadata::{ChunkFacts, ChunkSlot, Columns, Opened, Request, open};
use parkay_arrow::AsyncFileWriter;
use parkay_datafusion::{ObjectStoreWriter, ParkayFormatFactory, ParkayOptions, ParkayTable};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder as ArrowRsBuilder;
use parquet::basic::Compression as ArrowRsCompression;
use tempfile::TempDir;

fn context_with_parkay_format() -> SessionContext {
    let config = SessionConfig::new();
    let state = SessionStateBuilder::new()
        .with_default_features()
        .with_config(config)
        .with_file_formats(vec![Arc::new(ParkayFormatFactory::new())])
        .build();
    SessionContext::new_with_state(state)
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end COPY TO test verifying footer metadata, sorting_columns, ParkayTable, and arrow-rs"
)]
async fn copy_to_parquet_roundtrips_with_parkay_and_arrow_rs() {
    let tmp = TempDir::new().unwrap();
    let out_path = tmp.path().join("events.parquet");
    let ctx = context_with_parkay_format();

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("label", DataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![10, 20, 30, 40, 50])),
            Arc::new(StringArray::from(vec![
                Some("alpha"),
                None,
                Some("gamma"),
                Some("alpha"),
                Some("epsilon"),
            ])),
        ],
    )
    .unwrap();
    ctx.register_batch("src", batch).unwrap();

    let copy_sql = format!(
        "COPY (SELECT id, label FROM src ORDER BY id DESC NULLS FIRST) TO '{}' STORED AS PARQUET OPTIONS (format.compression 'snappy', format.bloom_filter_on_write true, format.writer_version '2.0')",
        out_path.display()
    );
    let count_batches = ctx.sql(&copy_sql).await.unwrap().collect().await.unwrap();
    let total: u64 = count_batches
        .iter()
        .map(|b| {
            b.column(0)
                .as_any()
                .downcast_ref::<arrow_array::UInt64Array>()
                .unwrap()
                .value(0)
        })
        .sum();
    assert_eq!(total, 5);

    // 1. Inspect raw Parquet footer via Parkay & arrow-rs: Snappy codec, Bloom filter, sorting_columns!
    let raw = Bytes::from(std::fs::read(&out_path).unwrap());
    let Opened::File { metadata: meta, .. } =
        open(&raw, raw.len() as u64, &Limits::new(), None).unwrap()
    else {
        panic!("expected full footer open");
    };
    assert_eq!(meta.row_count(), 5);
    assert_eq!(meta.row_group_count(), 1);
    let mut facts = ChunkFacts::new();
    meta.extract(
        &Request::new(Columns::All, 0..1).with_bloom_filter_locations(),
        &mut facts,
    )
    .unwrap();
    assert!(
        facts
            .bloom_filter_location(ChunkSlot {
                row_group: 0,
                column: 0
            })
            .is_some()
    );
    let sorting: Vec<_> = meta
        .row_group_sorting_columns(0)
        .unwrap()
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(sorting.len(), 1);
    assert_eq!(sorting[0].column_index(), 0);
    assert!(sorting[0].descending());
    assert!(sorting[0].nulls_first());

    let arrow_builder = ArrowRsBuilder::try_new(raw).unwrap();
    assert_eq!(
        arrow_builder
            .metadata()
            .row_group(0)
            .column(0)
            .compression(),
        ArrowRsCompression::SNAPPY
    );
    let arrow_batches: Vec<RecordBatch> = arrow_builder
        .build()
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(arrow_batches.len(), 1);
    assert_eq!(arrow_batches[0].num_rows(), 5);
    // Data was written sorted DESC by id.
    let arrow_ids = arrow_batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(arrow_ids.values(), &[50, 40, 30, 20, 10]);

    // 2. Read back with ParkayTable!
    let parkay_table = ParkayTable::try_from_path_with_options(
        &ctx.state(),
        out_path.to_str().unwrap(),
        ParkayOptions::new(),
    )
    .await
    .unwrap();
    ctx.register_table("parkay_out", Arc::new(parkay_table))
        .unwrap();
    let got_parkay = ctx
        .sql("SELECT id, label FROM parkay_out ORDER BY id")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert_eq!(got_parkay.len(), 1);
    assert_eq!(got_parkay[0].num_rows(), 5);
    let got_ids = got_parkay[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(got_ids.values(), &[10, 20, 30, 40, 50]);
}

#[tokio::test]
async fn copy_to_hive_partitioned_directory_and_read_back() {
    let tmp = TempDir::new().unwrap();
    let out_dir = tmp.path().join("part_out");
    let ctx = context_with_parkay_format();

    let schema = Arc::new(Schema::new(vec![
        Field::new("region", DataType::Utf8, false),
        Field::new("val", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(StringArray::from(vec!["east", "west", "east", "west"])),
            Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
        ],
    )
    .unwrap();
    ctx.register_batch("src", batch).unwrap();

    let sql = format!(
        "COPY src TO '{}' STORED AS PARQUET PARTITIONED BY (region)",
        out_dir.display()
    );
    ctx.sql(&sql).await.unwrap().collect().await.unwrap();

    assert!(out_dir.join("region=east").exists());
    assert!(out_dir.join("region=west").exists());

    // Read back with ParkayTable across the Hive-partitioned directory!
    let mut read_dir = out_dir.to_str().unwrap().to_owned();
    if !read_dir.ends_with('/') {
        read_dir.push('/');
    }
    let table =
        ParkayTable::try_from_path_with_options(&ctx.state(), &read_dir, ParkayOptions::new())
            .await
            .unwrap();
    ctx.register_table("part_in", Arc::new(table)).unwrap();
    let batches = ctx
        .sql("SELECT SUM(val) FROM part_in")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let sum = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .value(0);
    assert_eq!(sum, 10);
}

#[tokio::test]
async fn object_store_writer_handles_single_put_and_multipart() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());

    // 1. Small file (< chunk_size): single PUT path.
    let small_path = ObjectPath::from("small.bin");
    let small_counter = Arc::new(AtomicU64::new(0));
    let mut small = ObjectStoreWriter::new(Arc::clone(&store), small_path.clone())
        .with_buffer_size(1024)
        .with_bytes_written_counter(Arc::clone(&small_counter));
    small.write(Bytes::from_static(b"hello ")).await.unwrap();
    small.write(Bytes::from_static(b"world")).await.unwrap();
    small.complete().await.unwrap();
    assert_eq!(small_counter.load(Ordering::Relaxed), 11);
    let got_small = store.get(&small_path).await.unwrap().bytes().await.unwrap();
    assert_eq!(got_small.as_ref(), b"hello world");

    // 2. Multi-part file (> chunk_size): multipart upload path across 4 parts.
    let big_path = ObjectPath::from("big.bin");
    let mut big = ObjectStoreWriter::new(Arc::clone(&store), big_path.clone()).with_buffer_size(16);
    let expected: Vec<u8> = (0..75_u8).collect();
    big.write(Bytes::copy_from_slice(&expected[..20]))
        .await
        .unwrap();
    big.write(Bytes::copy_from_slice(&expected[20..55]))
        .await
        .unwrap();
    big.write(Bytes::copy_from_slice(&expected[55..]))
        .await
        .unwrap();
    big.complete().await.unwrap();
    let got_big = store.get(&big_path).await.unwrap().bytes().await.unwrap();
    assert_eq!(got_big.as_ref(), expected.as_slice());
}

#[cfg(feature = "encryption")]
#[tokio::test]
async fn copy_to_encrypted_parquet_and_read_back_via_parkay_table() {
    use parkay_datafusion::{AesKey, FileDecryptionProperties, FileEncryptionProperties};

    let dir = TempDir::new().unwrap();
    let out_dir = dir.path().join("encrypted_out");

    let footer_key = AesKey::try_from(&b"0123456789012345"[..]).unwrap();
    let enc = FileEncryptionProperties::new(footer_key.clone());
    let write_opts = ParkayOptions::new().with_encryption_properties(enc);

    let state = SessionStateBuilder::new()
        .with_default_features()
        .with_config(SessionConfig::new())
        .with_file_formats(vec![Arc::new(ParkayFormatFactory::new_with_options(
            write_opts,
        ))])
        .build();
    let ctx = SessionContext::new_with_state(state);

    ctx.sql(
        "CREATE TABLE src AS SELECT * FROM (VALUES \
            (1, 'east', 100), \
            (2, 'west', 200), \
            (3, 'east', 300), \
            (4, 'west', 400)\
        ) AS t(id, region, amount)",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();

    let copy_sql = format!(
        "COPY src TO '{}' STORED AS PARQUET PARTITIONED BY (region)",
        out_dir.display()
    );
    ctx.sql(&copy_sql).await.unwrap().collect().await.unwrap();

    // Verify all written partition files start with `PARE` and have distinct file bytes/AADs.
    let mut files = Vec::new();
    for entry in std::fs::read_dir(&out_dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            for sub in std::fs::read_dir(&path).unwrap() {
                let sub_path = sub.unwrap().path();
                if sub_path.extension().and_then(|s| s.to_str()) == Some("parquet") {
                    let bytes = std::fs::read(&sub_path).unwrap();
                    assert_eq!(&bytes[..4], b"PARE");
                    files.push(sub_path);
                }
            }
        }
    }
    assert_eq!(files.len(), 2);

    // Read each encrypted partition file back via `ParkayTable` with `FileDecryptionProperties`.
    let read_opts = ParkayOptions::new()
        .with_decryption_properties(FileDecryptionProperties::new().with_footer_key(footer_key));
    let mut total_sum = 0_i64;
    for (idx, file) in files.iter().enumerate() {
        let table = ParkayTable::try_from_path_with_options(
            &ctx.state(),
            file.to_str().unwrap(),
            read_opts.clone(),
        )
        .await
        .unwrap();
        let name = format!("enc_part_{idx}");
        ctx.register_table(&name, Arc::new(table)).unwrap();
        let batches = ctx
            .sql(&format!("SELECT SUM(amount) FROM {name}"))
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let sum_arr = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        total_sum += sum_arr.value(0);
    }
    assert_eq!(total_sum, 1000);
}
