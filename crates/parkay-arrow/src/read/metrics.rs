//! Shared atomic reader metrics ([`ArrowReaderMetrics`]) for observing pruning, pushdown,
//! and I/O behavior across synchronous, asynchronous, and sans-I/O push `parkay-arrow` scans.

use std::sync::atomic::{AtomicU64, Ordering};

/// Atomic counters recording row-group pruning, page-index pruning, row-level pushdown
/// filtering, and byte I/O across a Parquet scan.
///
/// Pass an `Arc<ArrowReaderMetrics>` to
/// [`ParquetRecordBatchReaderBuilder::with_metrics`](crate::ParquetRecordBatchReaderBuilder::with_metrics),
/// [`ParquetPushDecoderBuilder::with_metrics`](crate::ParquetPushDecoderBuilder::with_metrics),
/// or `ParquetRecordBatchStreamBuilder::with_metrics`. All updates use `Ordering::Relaxed`
/// at row-group, page-index, batch, or I/O-call granularity (never inside inner value loops).
#[derive(Debug, Default)]
pub struct ArrowReaderMetrics {
    row_groups_matched_statistics: AtomicU64,
    row_groups_pruned_statistics: AtomicU64,
    row_groups_matched_bloom_filter: AtomicU64,
    row_groups_pruned_bloom_filter: AtomicU64,
    pages_matched_statistics: AtomicU64,
    pages_pruned_statistics: AtomicU64,
    rows_matched_statistics: AtomicU64,
    rows_pruned_statistics: AtomicU64,
    rows_matched_pushdown: AtomicU64,
    rows_pruned_pushdown: AtomicU64,
    bytes_scanned: AtomicU64,
}

impl ArrowReaderMetrics {
    /// Creates a new zero-initialized [`ArrowReaderMetrics`] collector.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            row_groups_matched_statistics: AtomicU64::new(0),
            row_groups_pruned_statistics: AtomicU64::new(0),
            row_groups_matched_bloom_filter: AtomicU64::new(0),
            row_groups_pruned_bloom_filter: AtomicU64::new(0),
            pages_matched_statistics: AtomicU64::new(0),
            pages_pruned_statistics: AtomicU64::new(0),
            rows_matched_statistics: AtomicU64::new(0),
            rows_pruned_statistics: AtomicU64::new(0),
            rows_matched_pushdown: AtomicU64::new(0),
            rows_pruned_pushdown: AtomicU64::new(0),
            bytes_scanned: AtomicU64::new(0),
        }
    }

    /// Row groups that survived Stage 1 row-group statistics pruning.
    #[must_use]
    pub fn row_groups_matched_statistics(&self) -> u64 {
        self.row_groups_matched_statistics.load(Ordering::Relaxed)
    }

    /// Row groups eliminated by Stage 1 row-group statistics pruning.
    #[must_use]
    pub fn row_groups_pruned_statistics(&self) -> u64 {
        self.row_groups_pruned_statistics.load(Ordering::Relaxed)
    }

    /// Row groups that survived Stage 2 Bloom filter probing.
    #[must_use]
    pub fn row_groups_matched_bloom_filter(&self) -> u64 {
        self.row_groups_matched_bloom_filter.load(Ordering::Relaxed)
    }

    /// Row groups eliminated by Stage 2 Bloom filter probing.
    #[must_use]
    pub fn row_groups_pruned_bloom_filter(&self) -> u64 {
        self.row_groups_pruned_bloom_filter.load(Ordering::Relaxed)
    }

    /// Data pages that survived Stage 3 `ColumnIndex` statistics pruning.
    #[must_use]
    pub fn pages_matched_statistics(&self) -> u64 {
        self.pages_matched_statistics.load(Ordering::Relaxed)
    }

    /// Data pages eliminated by Stage 3 `ColumnIndex` statistics pruning.
    #[must_use]
    pub fn pages_pruned_statistics(&self) -> u64 {
        self.pages_pruned_statistics.load(Ordering::Relaxed)
    }

    /// Rows that survived Stage 3 `ColumnIndex` statistics pruning.
    #[must_use]
    pub fn rows_matched_statistics(&self) -> u64 {
        self.rows_matched_statistics.load(Ordering::Relaxed)
    }

    /// Rows eliminated by Stage 3 `ColumnIndex` statistics pruning.
    #[must_use]
    pub fn rows_pruned_statistics(&self) -> u64 {
        self.rows_pruned_statistics.load(Ordering::Relaxed)
    }

    /// Rows that survived Stage 4a/4b row-level and deferred pushdown filters.
    #[must_use]
    pub fn rows_matched_pushdown(&self) -> u64 {
        self.rows_matched_pushdown.load(Ordering::Relaxed)
    }

    /// Rows eliminated by Stage 4a/4b row-level and deferred pushdown filters.
    #[must_use]
    pub fn rows_pruned_pushdown(&self) -> u64 {
        self.rows_pruned_pushdown.load(Ordering::Relaxed)
    }

    /// Total column-chunk, page-index, and Bloom-filter bytes fetched during the scan.
    #[must_use]
    pub fn bytes_scanned(&self) -> u64 {
        self.bytes_scanned.load(Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn record_row_group_matched_statistics(&self) {
        self.row_groups_matched_statistics
            .fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn record_row_group_pruned_statistics(&self) {
        self.row_groups_pruned_statistics
            .fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn record_row_groups_pruned_statistics(&self, count: u64) {
        if count > 0 {
            self.row_groups_pruned_statistics
                .fetch_add(count, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(crate) fn record_row_group_matched_bloom_filter(&self) {
        self.row_groups_matched_bloom_filter
            .fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn record_row_group_pruned_bloom_filter(&self) {
        self.row_groups_pruned_bloom_filter
            .fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn record_pages_statistics(&self, matched: u64, pruned: u64) {
        if matched > 0 {
            self.pages_matched_statistics
                .fetch_add(matched, Ordering::Relaxed);
        }
        if pruned > 0 {
            self.pages_pruned_statistics
                .fetch_add(pruned, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(crate) fn record_rows_statistics(&self, matched: u64, pruned: u64) {
        if matched > 0 {
            self.rows_matched_statistics
                .fetch_add(matched, Ordering::Relaxed);
        }
        if pruned > 0 {
            self.rows_pruned_statistics
                .fetch_add(pruned, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(crate) fn record_rows_pushdown(&self, matched: u64, pruned: u64) {
        if matched > 0 {
            self.rows_matched_pushdown
                .fetch_add(matched, Ordering::Relaxed);
        }
        if pruned > 0 {
            self.rows_pruned_pushdown
                .fetch_add(pruned, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(crate) fn record_bytes_scanned(&self, bytes: u64) {
        if bytes > 0 {
            self.bytes_scanned.fetch_add(bytes, Ordering::Relaxed);
        }
    }
}
