//! End-to-end integration tests for Parquet Modular Encryption in `parkay-arrow`:
//! sync and async readers, `RowFilter` pushdown over encrypted page indexes and Bloom
//! filters, and cross-variant `RecordBatch` parity across all official AES-128 and
//! AES-256 `.parquet.encrypted` fixtures.

use std::path::PathBuf;
use std::sync::Arc;

use arrow_array::RecordBatch;
use bytes::Bytes;
use parkay_arrow::{
    AesKey, ArrowReaderOptions, ColumnFilter, CryptoError, FileDecryptionProperties,
    FilterPredicate, FilterValue, KeyRetriever, ParquetRecordBatchReaderBuilder, RowFilter,
};

fn parquet_testing_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/parquet-testing/data")
        .join(name)
}

fn parquet_testing_bytes(name: &str) -> Bytes {
    let path = parquet_testing_path(name);
    Bytes::from(std::fs::read(&path).unwrap_or_else(|err| panic!("read {}: {err}", path.display())))
}

fn aes128_props() -> FileDecryptionProperties {
    FileDecryptionProperties::new()
        .with_footer_key(AesKey::try_from(&b"0123456789012345"[..]).unwrap())
        .with_column_key(
            "double_field",
            AesKey::try_from(&b"1234567890123450"[..]).unwrap(),
        )
        .with_column_key(
            "float_field",
            AesKey::try_from(&b"1234567890123451"[..]).unwrap(),
        )
}

fn aes256_props() -> FileDecryptionProperties {
    FileDecryptionProperties::new()
        .with_footer_key(AesKey::try_from(&b"01234567890123456789012345678901"[..]).unwrap())
        .with_column_key(
            "double_field",
            AesKey::try_from(&b"12345678901234567890123456789012"[..]).unwrap(),
        )
        .with_column_key(
            "float_field",
            AesKey::try_from(&b"12345678901234567890123456789013"[..]).unwrap(),
        )
        .with_column_key(
            "boolean_field",
            AesKey::try_from(&b"12345678901234567890123456789014"[..]).unwrap(),
        )
        .with_column_key(
            "int32_field",
            AesKey::try_from(&b"12345678901234567890123456789015"[..]).unwrap(),
        )
        .with_column_key(
            "ba_field",
            AesKey::try_from(&b"12345678901234567890123456789016"[..]).unwrap(),
        )
        .with_column_key(
            "flba_field",
            AesKey::try_from(&b"12345678901234567890123456789017"[..]).unwrap(),
        )
        .with_column_key(
            "int64_field.list.element",
            AesKey::try_from(&b"12345678901234567890123456789018"[..]).unwrap(),
        )
        .with_column_key(
            "int96_field",
            AesKey::try_from(&b"12345678901234567890123456789019"[..]).unwrap(),
        )
}

#[derive(Debug)]
struct Aes128Retriever;

impl KeyRetriever for Aes128Retriever {
    fn retrieve_key(&self, key_metadata: &[u8]) -> Result<AesKey, CryptoError> {
        match key_metadata {
            b"kf" => AesKey::try_from(&b"0123456789012345"[..]),
            b"kc1" => AesKey::try_from(&b"1234567890123450"[..]),
            b"kc2" => AesKey::try_from(&b"1234567890123451"[..]),
            _ => Err(CryptoError::KeyRetrievalFailed),
        }
    }
}

fn read_all_batches(name: &str, props: &FileDecryptionProperties) -> Vec<RecordBatch> {
    let bytes = parquet_testing_bytes(name);
    let reader = ParquetRecordBatchReaderBuilder::try_new_with_options(
        bytes,
        ArrowReaderOptions::new().with_decryption_properties(props.clone()),
    )
    .unwrap_or_else(|err| panic!("{name}: try_new_with_options failed: {err}"))
    .build()
    .unwrap_or_else(|err| panic!("{name}: build failed: {err}"));
    reader
        .collect::<Result<Vec<_>, _>>()
        .unwrap_or_else(|err| panic!("{name}: read failed: {err}"))
}

#[test]
fn sync_reads_all_official_aes128_and_aes256_encrypted_fixtures() {
    let p128 = aes128_props();
    let p128_aad = aes128_props().with_aad_prefix(b"tester".as_slice());
    let p128_retriever =
        FileDecryptionProperties::new().with_key_retriever(Arc::new(Aes128Retriever));

    let baseline_128 = read_all_batches("encrypt_columns_and_footer.parquet.encrypted", &p128);
    let total_rows_128: usize = baseline_128.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(total_rows_128, 50);

    // Also verify `from_path_with_options` with decryption properties.
    let from_path: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::from_path_with_options(
        parquet_testing_path("encrypt_columns_and_footer.parquet.encrypted"),
        ArrowReaderOptions::new().with_decryption_properties(p128.clone()),
    )
    .unwrap()
    .build()
    .unwrap()
    .collect::<Result<_, _>>()
    .unwrap();
    assert_eq!(from_path, baseline_128);

    for (name, props) in [
        (
            "encrypt_columns_and_footer.parquet.encrypted",
            &p128_retriever,
        ),
        ("encrypt_columns_and_footer_ctr.parquet.encrypted", &p128),
        ("encrypt_columns_and_footer_aad.parquet.encrypted", &p128),
        (
            "encrypt_columns_and_footer_aad.parquet.encrypted",
            &p128_aad,
        ),
        (
            "encrypt_columns_and_footer_disable_aad_storage.parquet.encrypted",
            &p128_aad,
        ),
        ("encrypt_columns_plaintext_footer.parquet.encrypted", &p128),
        (
            "encrypt_columns_plaintext_footer_ctr.parquet.encrypted",
            &p128,
        ),
        ("uniform_encryption.parquet.encrypted", &p128),
    ] {
        let batches = read_all_batches(name, props);
        assert_eq!(
            batches, baseline_128,
            "{name} diverged from AES-128 baseline"
        );
    }

    let bloom_batches = read_all_batches(
        "encrypt_columns_and_footer_bloom_filter.parquet.encrypted",
        &p128,
    );
    let bloom_rows: usize = bloom_batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(bloom_rows, 2000);

    let p256 = aes256_props();
    let p256_aad = aes256_props().with_aad_prefix(b"tester".as_slice());
    let baseline_256 =
        read_all_batches("aes256/encrypt_columns_and_footer.parquet.encrypted", &p256);
    let total_rows_256: usize = baseline_256.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(total_rows_256, 50);

    for (name, props) in [
        (
            "aes256/encrypt_columns_and_footer_ctr.parquet.encrypted",
            &p256,
        ),
        (
            "aes256/encrypt_columns_and_footer_disable_aad_storage.parquet.encrypted",
            &p256_aad,
        ),
        (
            "aes256/encrypt_columns_plaintext_footer.parquet.encrypted",
            &p256,
        ),
        ("aes256/uniform_encryption.parquet.encrypted", &p256),
    ] {
        let batches = read_all_batches(name, props);
        assert_eq!(
            batches, baseline_256,
            "{name} diverged from AES-256 baseline"
        );
    }
}

#[test]
fn filter_pushdown_over_encrypted_page_indexes_and_bloom_filters() {
    let p128 = aes128_props();

    // 1. Encrypted Bloom filter + equality predicate on `double_field` in the 2000-row fixture.
    let bytes = parquet_testing_bytes("encrypt_columns_and_footer_bloom_filter.parquet.encrypted");
    let full_batches = read_all_batches(
        "encrypt_columns_and_footer_bloom_filter.parquet.encrypted",
        &p128,
    );
    let double_col = full_batches[0]
        .column_by_name("double_field")
        .unwrap()
        .as_any()
        .downcast_ref::<arrow_array::Float64Array>()
        .unwrap();
    let target = double_col.value(10);

    // Matching value: must return the matching row(s).
    let filter_hit = RowFilter::new(vec![ColumnFilter::new(
        "double_field",
        FilterPredicate::Eq(FilterValue::Double(target)),
    )]);
    let hit_batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new_with_options(
        bytes.clone(),
        ArrowReaderOptions::new().with_decryption_properties(p128.clone()),
    )
    .unwrap()
    .with_filter(&filter_hit)
    .unwrap()
    .build()
    .unwrap()
    .collect::<Result<_, _>>()
    .unwrap();
    let hit_rows: usize = hit_batches.iter().map(RecordBatch::num_rows).sum();
    assert!(hit_rows >= 1);

    // Non-existent value: encrypted Bloom filter prunes the entire row group.
    let filter_miss = RowFilter::new(vec![ColumnFilter::new(
        "double_field",
        FilterPredicate::Eq(FilterValue::Double(-999_999.5)),
    )]);
    let miss_batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new_with_options(
        bytes,
        ArrowReaderOptions::new().with_decryption_properties(p128.clone()),
    )
    .unwrap()
    .with_filter(&filter_miss)
    .unwrap()
    .build()
    .unwrap()
    .collect::<Result<_, _>>()
    .unwrap();
    let miss_rows: usize = miss_batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(miss_rows, 0);

    // 2. Range predicate on encrypted `float_field` (exercises encrypted ColumnIndex + OffsetIndex).
    let bytes_50 = parquet_testing_bytes("encrypt_columns_and_footer.parquet.encrypted");
    let filter_range = RowFilter::new(vec![ColumnFilter::new(
        "float_field",
        FilterPredicate::Gt(FilterValue::Float(10.0)),
    )]);
    let filtered: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new_with_options(
        bytes_50,
        ArrowReaderOptions::new().with_decryption_properties(p128),
    )
    .unwrap()
    .with_filter(&filter_range)
    .unwrap()
    .build()
    .unwrap()
    .collect::<Result<_, _>>()
    .unwrap();
    let filtered_rows: usize = filtered.iter().map(RecordBatch::num_rows).sum();
    assert!(filtered_rows > 0 && filtered_rows < 50);
}

#[cfg(feature = "async")]
#[tokio::test]
async fn async_stream_reads_encrypted_fixtures_identically_to_sync() {
    use futures_core::Stream;
    use parkay_arrow::{AsyncFileReader, BoxFuture, ParquetRecordBatchStreamBuilder};

    struct BytesAsyncReader(Bytes);
    impl AsyncFileReader for BytesAsyncReader {
        fn len(&self) -> u64 {
            self.0.len() as u64
        }

        fn get_bytes(
            &mut self,
            range: std::ops::Range<u64>,
        ) -> BoxFuture<'_, Result<Bytes, parkay_arrow::ArrowError>> {
            let slice = self
                .0
                .slice(usize::try_from(range.start).unwrap()..usize::try_from(range.end).unwrap());
            Box::pin(async move { Ok(slice) })
        }
    }

    let p128 = aes128_props();
    for name in [
        "encrypt_columns_and_footer.parquet.encrypted",
        "encrypt_columns_and_footer_ctr.parquet.encrypted",
    ] {
        let sync_batches = read_all_batches(name, &p128);
        let bytes = parquet_testing_bytes(name);
        let mut stream = ParquetRecordBatchStreamBuilder::try_new_with_options(
            BytesAsyncReader(bytes),
            ArrowReaderOptions::new().with_decryption_properties(p128.clone()),
        )
        .await
        .unwrap()
        .build()
        .unwrap();
        let mut async_batches = Vec::new();
        while let Some(batch) =
            std::future::poll_fn(|cx| std::pin::Pin::new(&mut stream).poll_next(cx)).await
        {
            async_batches.push(batch.unwrap());
        }
        assert_eq!(
            async_batches, sync_batches,
            "{name}: async diverged from sync"
        );
    }
}
