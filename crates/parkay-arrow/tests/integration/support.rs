//! Shared helpers for `parkay-arrow` integration tests.

use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::Schema;
use bytes::Bytes;
use parkay_arrow::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder as ArrowRsBuilder;
use parquet::file::properties::WriterProperties;

/// Writes one `RecordBatch` to an in-memory Parquet file with `props`.
pub fn write_batch(batch: &RecordBatch, props: Option<WriterProperties>) -> Bytes {
    let mut buf = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut buf, batch.schema(), props).unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
    Bytes::from(buf)
}

/// Writes multiple `RecordBatch`es to an in-memory Parquet file with `props`.
pub fn write_batches(batches: &[RecordBatch], props: WriterProperties) -> Bytes {
    let mut buf = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut buf, batches[0].schema(), Some(props)).unwrap();
    for batch in batches {
        writer.write(batch).unwrap();
    }
    writer.close().unwrap();
    Bytes::from(buf)
}

/// Concatenates a non-empty slice of `RecordBatch`es.
pub fn concat_batches(batches: &[RecordBatch]) -> RecordBatch {
    arrow_select::concat::concat_batches(&batches[0].schema(), batches).unwrap()
}

/// Concatenates a possibly empty slice of `RecordBatch`es using `schema`.
pub fn concat_batches_or_empty(schema: &Arc<Schema>, batches: &[RecordBatch]) -> RecordBatch {
    if batches.is_empty() {
        return RecordBatch::new_empty(Arc::clone(schema));
    }
    arrow_select::concat::concat_batches(schema, batches).unwrap()
}

/// Reads all batches from `bytes` via `arrow-rs` with `batch_size` and concatenates them.
pub fn read_arrow_rs(bytes: Bytes, batch_size: usize) -> RecordBatch {
    let batches: Vec<RecordBatch> = ArrowRsBuilder::try_new(bytes)
        .unwrap()
        .with_batch_size(batch_size)
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    concat_batches(&batches)
}

/// Encodes an Arrow `Schema` as an `"ARROW:schema"` Parquet `KeyValue` metadata entry.
pub fn encode_arrow_schema_kv(schema: &Schema) -> parquet::file::metadata::KeyValue {
    let mut ipc_writer = arrow_ipc::writer::StreamWriter::try_new(Vec::new(), schema).unwrap();
    ipc_writer.finish().unwrap();
    let ipc_bytes = ipc_writer.into_inner().unwrap();
    let encoded = base64::Engine::encode(&base64::engine::general_purpose::STANDARD, &ipc_bytes);
    parquet::file::metadata::KeyValue::new("ARROW:schema".to_owned(), Some(encoded))
}

/// Reads all batches from `bytes` via `parkay-arrow` with `batch_size` and concatenates them.
pub fn read_parkay(bytes: Bytes, batch_size: usize) -> RecordBatch {
    let batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(bytes)
        .unwrap()
        .with_batch_size(batch_size)
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    concat_batches(&batches)
}
