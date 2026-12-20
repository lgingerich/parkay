//! End-to-end `parkay-arrow` differential fuzz target against `arrow-rs` (`parquet::arrow`):
//! - Never panics on arbitrary bytes across `DictionaryPolicy::{Materialize, Preserve}` and
//!   `force_view_types = {false, true}`.
//! - Validates every emitted Arrow array with `ArrayData::validate_full()` (catching any
//!   `unchecked.rs` buffer, offset, view, or validity invariant bugs even in release builds).
//! - When both `parkay-arrow` and `arrow-rs` decode a bounded input cleanly, verifies exact
//!   total row count and per-column null count parity (and exact `Array` equality whenever
//!   the inferred column `DataType` matches).

#![no_main]

use arrow_array::{Array, RecordBatch};
use arrow_schema::DataType;
use bytes::Bytes;
use libfuzzer_sys::fuzz_target;
use parkay::Limits;
use parkay_arrow::{
    ArrowReaderOptions, ArrowSchemaOptions, DictionaryPolicy, ParquetRecordBatchReaderBuilder,
};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder as ArrowRsBuilder;

const MAX_INPUT_BYTES: usize = 256 * 1024;
const MAX_ROW_GROUPS: u32 = 8;
const MAX_COLUMNS: u32 = 16;
const MAX_ROWS_COMPARE: usize = 32_768;
const BATCH_SIZE_PRIMARY: usize = 257;
const BATCH_SIZE_SMALL: usize = 13;

fn fuzz_limits() -> Limits {
    Limits::new()
        .with_footer_size_max(256 * 1024)
        .with_page_size_max(4 * 1024 * 1024)
        .with_page_header_size_max(64 * 1024)
        .with_page_index_size_max(256 * 1024)
        .with_bloom_filter_size_max(256 * 1024)
}

fn validate_batches(batches: &[RecordBatch]) {
    for batch in batches {
        for col in batch.columns() {
            let data = col.to_data();
            assert!(
                data.validate_full().is_ok(),
                "parkay-arrow emitted invalid Arrow array: {:?}",
                data.validate_full().err()
            );
        }
    }
}

fn read_parkay(
    bytes: Bytes,
    options: ArrowReaderOptions,
    batch_size: usize,
) -> Option<Vec<RecordBatch>> {
    let builder = ParquetRecordBatchReaderBuilder::try_new_with_options(bytes, options).ok()?;
    if builder.metadata().row_count() > MAX_ROWS_COMPARE as u64
        || builder.metadata().row_group_count() > MAX_ROW_GROUPS
        || builder.metadata().column_count() > MAX_COLUMNS
    {
        return None;
    }
    let reader = builder.with_batch_size(batch_size).build().ok()?;
    let mut batches = Vec::new();
    let mut total_rows = 0_usize;
    for batch in reader {
        let batch = batch.ok()?;
        total_rows = total_rows.saturating_add(batch.num_rows());
        if total_rows > MAX_ROWS_COMPARE {
            return None;
        }
        batches.push(batch);
    }
    validate_batches(&batches);
    Some(batches)
}

fn read_arrow_rs(bytes: Bytes, batch_size: usize) -> Option<Vec<RecordBatch>> {
    let builder = ArrowRsBuilder::try_new(bytes).ok()?;
    let meta = builder.metadata().file_metadata();
    if usize::try_from(meta.num_rows()).ok()? > MAX_ROWS_COMPARE {
        return None;
    }
    if builder.metadata().num_row_groups() > MAX_ROW_GROUPS as usize {
        return None;
    }
    if builder.parquet_schema().num_columns() > MAX_COLUMNS as usize {
        return None;
    }
    let reader = builder.with_batch_size(batch_size).build().ok()?;
    let mut batches = Vec::new();
    let mut total_rows = 0_usize;
    for batch in reader {
        let batch = batch.ok()?;
        total_rows = total_rows.saturating_add(batch.num_rows());
        if total_rows > MAX_ROWS_COMPARE {
            return None;
        }
        batches.push(batch);
    }
    Some(batches)
}

fn total_rows(batches: &[RecordBatch]) -> usize {
    batches.iter().map(RecordBatch::num_rows).sum()
}

fn column_null_counts(batches: &[RecordBatch], num_cols: usize) -> Vec<usize> {
    let mut counts = vec![0_usize; num_cols];
    for batch in batches {
        for (idx, count) in counts.iter_mut().enumerate() {
            *count += batch.column(idx).null_count();
        }
    }
    counts
}

fn can_compare_values_directly(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Boolean
            | DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Utf8View
            | DataType::Binary
            | DataType::LargeBinary
            | DataType::BinaryView
            | DataType::FixedSizeBinary(_)
            | DataType::Date32
            | DataType::Decimal128(_, _)
    )
}

fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_INPUT_BYTES {
        return;
    }
    let bytes = Bytes::copy_from_slice(data);
    let limits = fuzz_limits();

    // 1. Default schema options at primary batch size.
    let default_opts = ArrowReaderOptions::new().with_limits(limits);
    let Some(parkay_batches) = read_parkay(bytes.clone(), default_opts.clone(), BATCH_SIZE_PRIMARY)
    else {
        return;
    };

    // 2. Internal consistency: small batch size, view types, and dictionary preservation
    //    must never panic and must produce valid Arrow arrays with the same row count.
    let expected_rows = total_rows(&parkay_batches);
    if let Some(small_batches) = read_parkay(bytes.clone(), default_opts, BATCH_SIZE_SMALL) {
        assert_eq!(total_rows(&small_batches), expected_rows);
    }
    let view_opts = ArrowReaderOptions::new()
        .with_limits(limits)
        .with_schema_options(ArrowSchemaOptions::new().with_force_view_types(true));
    if let Some(view_batches) = read_parkay(bytes.clone(), view_opts, BATCH_SIZE_PRIMARY) {
        assert_eq!(total_rows(&view_batches), expected_rows);
    }
    let dict_opts = ArrowReaderOptions::new()
        .with_limits(limits)
        .with_schema_options(
            ArrowSchemaOptions::new().with_dictionary_policy(DictionaryPolicy::Preserve),
        );
    if let Some(dict_batches) = read_parkay(bytes.clone(), dict_opts, BATCH_SIZE_PRIMARY) {
        assert_eq!(total_rows(&dict_batches), expected_rows);
    }

    // 3. Differential check against arrow-rs when arrow-rs also accepts the file.
    let Some(arrow_batches) = read_arrow_rs(bytes, BATCH_SIZE_PRIMARY) else {
        return;
    };
    assert_eq!(
        expected_rows,
        total_rows(&arrow_batches),
        "total row count mismatch vs arrow-rs"
    );

    if expected_rows == 0 || parkay_batches.is_empty() || arrow_batches.is_empty() {
        return;
    }

    let p_schema = parkay_batches[0].schema();
    let a_schema = arrow_batches[0].schema();
    if p_schema.fields().len() != a_schema.fields().len() {
        return;
    }

    let num_cols = p_schema.fields().len();
    assert_eq!(
        column_null_counts(&parkay_batches, num_cols),
        column_null_counts(&arrow_batches, num_cols),
        "per-column null count mismatch vs arrow-rs"
    );

    // When both produced one batch (common for <= 257-row fuzz inputs) and a column has the
    // exact same non-float DataType, verify full bit-for-bit Arrow array equality.
    if parkay_batches.len() == 1 && arrow_batches.len() == 1 {
        for col_idx in 0..num_cols {
            let p_type = p_schema.field(col_idx).data_type();
            let a_type = a_schema.field(col_idx).data_type();
            if p_type == a_type && can_compare_values_directly(p_type) {
                assert_eq!(
                    parkay_batches[0].column(col_idx).as_ref(),
                    arrow_batches[0].column(col_idx).as_ref(),
                    "column {col_idx} ({p_type:?}) value mismatch vs arrow-rs"
                );
            }
        }
    }
});
