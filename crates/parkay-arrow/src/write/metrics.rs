//! Shared atomic writer metrics ([`ArrowWriterMetrics`]) for observing rows, batches,
//! row groups, and serialized bytes emitted by `parkay-arrow` writers.

use std::sync::atomic::{AtomicU64, Ordering};

/// Atomic counters recording rows, batches, row groups, and bytes written across a Parquet
/// write operation.
///
/// Pass an `Arc<ArrowWriterMetrics>` to
/// [`ArrowWriterOptions::with_metrics`](crate::ArrowWriterOptions::with_metrics). All updates
/// use `Ordering::Relaxed` at batch or row-group granularity (never inside inner value loops).
#[derive(Debug, Default)]
pub struct ArrowWriterMetrics {
    batches: AtomicU64,
    rows: AtomicU64,
    row_groups: AtomicU64,
    bytes: AtomicU64,
}

impl ArrowWriterMetrics {
    /// Creates a new zero-initialized [`ArrowWriterMetrics`] collector.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            batches: AtomicU64::new(0),
            rows: AtomicU64::new(0),
            row_groups: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
        }
    }

    /// Number of non-empty Arrow `RecordBatch` inputs accepted by the writer.
    #[must_use]
    pub fn batches_written(&self) -> u64 {
        self.batches.load(Ordering::Relaxed)
    }

    /// Total rows written across all flushed row groups.
    #[must_use]
    pub fn rows_written(&self) -> u64 {
        self.rows.load(Ordering::Relaxed)
    }

    /// Total row groups flushed to the output stream.
    #[must_use]
    pub fn row_groups_written(&self) -> u64 {
        self.row_groups.load(Ordering::Relaxed)
    }

    /// Total serialized Parquet bytes emitted (header + row groups + Bloom filters + tail).
    #[must_use]
    pub fn bytes_written(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }

    pub(crate) fn record_batch(&self) {
        self.batches.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_row_group(&self, rows: u64) {
        self.row_groups.fetch_add(1, Ordering::Relaxed);
        self.rows.fetch_add(rows, Ordering::Relaxed);
    }

    pub(crate) fn record_bytes(&self, bytes: u64) {
        self.bytes.fetch_add(bytes, Ordering::Relaxed);
    }
}
