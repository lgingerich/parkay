//! Per-file `DataFusion` execution metrics ([`ParkayFileMetrics`]), byte-progress tracking,
//! and streaming bridge from `parkay_arrow`'s [`ArrowReaderMetrics`].

use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use arrow_array::RecordBatch;
use datafusion_common::Result as DFResult;
use datafusion_physical_plan::metrics::{
    Count, ExecutionPlanMetricsSet, Label, MetricBuilder, MetricCategory, MetricType,
    PruningMetrics, RatioMergeStrategy, RatioMetrics, Time,
};
use futures_util::{Stream, StreamExt, ready};
use parkay_arrow::ArrowReaderMetrics;

/// Per-file execution metrics for a Parkay Parquet scan, matching `DataFusion` 56's
/// `ParquetFileMetrics` naming conventions.
#[derive(Debug, Clone)]
pub struct ParkayFileMetrics {
    /// File ranges pruned or matched by partition or file-level statistics.
    pub files_ranges_pruned_statistics: PruningMetrics,
    /// Row groups pruned or matched by statistics (`ColumnFilter` and `PruningPredicate`).
    pub row_groups_pruned_statistics: PruningMetrics,
    /// Row groups pruned or matched by Parquet Bloom filters.
    pub row_groups_pruned_bloom_filter: PruningMetrics,
    /// Data pages pruned or matched by Parquet `ColumnIndex` page indexes.
    pub page_index_pages_pruned: PruningMetrics,
    /// Rows pruned or matched by Parquet `ColumnIndex` page indexes.
    pub page_index_rows_pruned: PruningMetrics,
    /// Rows matched by row-level pushdown filters.
    pub pushdown_rows_matched: Count,
    /// Rows eliminated by row-level pushdown filters.
    pub pushdown_rows_pruned: Count,
    /// Total bytes fetched from the underlying reader during data/index/Bloom reads.
    pub bytes_scanned: Count,
    /// Wall time spent loading and parsing Parquet footer metadata.
    pub metadata_load_time: Time,
    /// Ratio of bytes scanned to total file size (`bytes_scanned / file_size`).
    pub scan_efficiency_ratio: RatioMetrics,
    /// Number of footer lookups satisfied from `DataFusion`'s `FileMetadataCache`.
    pub metadata_cache_hits: Count,
    /// Number of footer lookups that missed `FileMetadataCache` and performed I/O.
    pub metadata_cache_misses: Count,
    /// Number of predicate creation/evaluation errors ignored during pruning.
    pub num_predicate_creation_errors: Count,
}

impl ParkayFileMetrics {
    /// Registers per-file scan metrics for `(partition, filename)` onto `metrics`.
    #[must_use]
    pub fn new(partition: usize, filename: &str, metrics: &ExecutionPlanMetricsSet) -> Self {
        let filename_label = Label::new("filename", Arc::<str>::from(filename));
        let builder = MetricBuilder::new(metrics).with_label(filename_label);

        // Summary-level metrics (visible in `EXPLAIN ANALYZE` default view).
        let files_ranges_pruned_statistics = MetricBuilder::new(metrics)
            .with_type(MetricType::Summary)
            .pruning_metrics("files_ranges_pruned_statistics", partition);

        let row_groups_pruned_statistics = builder
            .clone()
            .with_type(MetricType::Summary)
            .pruning_metrics("row_groups_pruned_statistics", partition);

        let row_groups_pruned_bloom_filter = builder
            .clone()
            .with_type(MetricType::Summary)
            .pruning_metrics("row_groups_pruned_bloom_filter", partition);

        let page_index_pages_pruned = builder
            .clone()
            .with_type(MetricType::Summary)
            .pruning_metrics("page_index_pages_pruned", partition);

        let bytes_scanned = builder
            .clone()
            .with_type(MetricType::Summary)
            .bytes_counter("bytes_scanned", partition);

        let metadata_load_time = builder
            .clone()
            .with_type(MetricType::Summary)
            .subset_time("metadata_load_time", partition);

        let scan_efficiency_ratio = builder
            .clone()
            .with_type(MetricType::Summary)
            .ratio_metrics_with_strategy(
                "scan_efficiency_ratio",
                partition,
                RatioMergeStrategy::AddPartSetTotal,
            );

        // Dev-level metrics.
        let page_index_rows_pruned = builder
            .clone()
            .pruning_metrics("page_index_rows_pruned", partition);

        let pushdown_rows_matched = builder
            .clone()
            .with_category(MetricCategory::Rows)
            .counter("pushdown_rows_matched", partition);

        let pushdown_rows_pruned = builder
            .clone()
            .with_category(MetricCategory::Rows)
            .counter("pushdown_rows_pruned", partition);

        let metadata_cache_hits = builder.clone().counter("metadata_cache_hits", partition);

        let metadata_cache_misses = builder.counter("metadata_cache_misses", partition);

        let num_predicate_creation_errors = MetricBuilder::new(metrics)
            .with_category(MetricCategory::Rows)
            .global_counter("num_predicate_creation_errors");

        Self {
            files_ranges_pruned_statistics,
            row_groups_pruned_statistics,
            row_groups_pruned_bloom_filter,
            page_index_pages_pruned,
            page_index_rows_pruned,
            pushdown_rows_matched,
            pushdown_rows_pruned,
            bytes_scanned,
            metadata_load_time,
            scan_efficiency_ratio,
            metadata_cache_hits,
            metadata_cache_misses,
            num_predicate_creation_errors,
        }
    }

    /// Creates the per-file `bytes_processed` counter matching `DataFusion` 56's scan
    /// completion progress metric.
    pub(crate) fn bytes_processed_counter(
        metrics: &ExecutionPlanMetricsSet,
        partition: usize,
        filename: &str,
    ) -> Count {
        MetricBuilder::new(metrics)
            .with_new_label("filename", filename.to_owned())
            .with_type(MetricType::Summary)
            .bytes_counter("bytes_processed", partition)
    }
}

/// RAII progress guard tracking resolved bytes for one file (or byte range), topping up
/// `bytes_processed` to the full effective size on drop regardless of how the scan ends.
#[derive(Debug)]
pub(crate) struct ByteProgress {
    remaining: usize,
    bytes_processed: Count,
}

impl ByteProgress {
    pub(crate) fn new(total_bytes: u64, bytes_processed: Count) -> Self {
        Self {
            remaining: saturating_usize(total_bytes),
            bytes_processed,
        }
    }

    pub(crate) fn credit(&mut self, bytes: u64) {
        let credited = saturating_usize(bytes).min(self.remaining);
        self.remaining -= credited;
        self.bytes_processed.add(credited);
    }
}

impl Drop for ByteProgress {
    fn drop(&mut self) {
        let remaining = self.remaining;
        self.remaining = 0;
        self.bytes_processed.add(remaining);
    }
}

fn saturating_usize(value: u64) -> usize {
    usize::try_from(value).unwrap_or(usize::MAX)
}

#[derive(Default)]
struct FlushedCounters {
    rg_matched_stats: u64,
    rg_pruned_stats: u64,
    rg_matched_bloom: u64,
    rg_pruned_bloom: u64,
    pages_matched: u64,
    pages_pruned: u64,
    rows_matched_stats: u64,
    rows_pruned_stats: u64,
    rows_matched_pushdown: u64,
    rows_pruned_pushdown: u64,
    bytes_scanned: u64,
}

/// Wraps a `RecordBatch` stream to periodically flush atomic counters from
/// [`ArrowReaderMetrics`] into [`ParkayFileMetrics`] and finalize `scan_efficiency_ratio`
/// and [`ByteProgress`] on completion or drop.
pub(crate) struct MetricsReportingStream<S> {
    inner: S,
    arrow_metrics: Arc<ArrowReaderMetrics>,
    file_metrics: ParkayFileMetrics,
    flushed: FlushedCounters,
    file_size_bytes: u64,
    byte_progress: ByteProgress,
    finalized: bool,
}

impl<S> MetricsReportingStream<S> {
    pub(crate) fn new(
        inner: S,
        arrow_metrics: Arc<ArrowReaderMetrics>,
        file_metrics: ParkayFileMetrics,
        file_size_bytes: u64,
        byte_progress: ByteProgress,
    ) -> Self {
        Self {
            inner,
            arrow_metrics,
            file_metrics,
            flushed: FlushedCounters::default(),
            file_size_bytes,
            byte_progress,
            finalized: false,
        }
    }

    fn flush(&mut self) {
        let m = &self.arrow_metrics;

        let rg_stats_matched = m.row_groups_matched_statistics();
        if rg_stats_matched > self.flushed.rg_matched_stats {
            self.file_metrics
                .row_groups_pruned_statistics
                .add_matched(saturating_usize(
                    rg_stats_matched - self.flushed.rg_matched_stats,
                ));
            self.flushed.rg_matched_stats = rg_stats_matched;
        }
        let rg_stats_pruned = m.row_groups_pruned_statistics();
        if rg_stats_pruned > self.flushed.rg_pruned_stats {
            self.file_metrics
                .row_groups_pruned_statistics
                .add_pruned(saturating_usize(
                    rg_stats_pruned - self.flushed.rg_pruned_stats,
                ));
            self.flushed.rg_pruned_stats = rg_stats_pruned;
        }

        let bloom_matched = m.row_groups_matched_bloom_filter();
        if bloom_matched > self.flushed.rg_matched_bloom {
            self.file_metrics
                .row_groups_pruned_bloom_filter
                .add_matched(saturating_usize(
                    bloom_matched - self.flushed.rg_matched_bloom,
                ));
            self.flushed.rg_matched_bloom = bloom_matched;
        }
        let bloom_pruned = m.row_groups_pruned_bloom_filter();
        if bloom_pruned > self.flushed.rg_pruned_bloom {
            self.file_metrics
                .row_groups_pruned_bloom_filter
                .add_pruned(saturating_usize(
                    bloom_pruned - self.flushed.rg_pruned_bloom,
                ));
            self.flushed.rg_pruned_bloom = bloom_pruned;
        }

        let pages_matched = m.pages_matched_statistics();
        if pages_matched > self.flushed.pages_matched {
            self.file_metrics
                .page_index_pages_pruned
                .add_matched(saturating_usize(pages_matched - self.flushed.pages_matched));
            self.flushed.pages_matched = pages_matched;
        }
        let pages_pruned = m.pages_pruned_statistics();
        if pages_pruned > self.flushed.pages_pruned {
            self.file_metrics
                .page_index_pages_pruned
                .add_pruned(saturating_usize(pages_pruned - self.flushed.pages_pruned));
            self.flushed.pages_pruned = pages_pruned;
        }

        let page_rows_matched = m.rows_matched_statistics();
        if page_rows_matched > self.flushed.rows_matched_stats {
            self.file_metrics
                .page_index_rows_pruned
                .add_matched(saturating_usize(
                    page_rows_matched - self.flushed.rows_matched_stats,
                ));
            self.flushed.rows_matched_stats = page_rows_matched;
        }
        let page_rows_pruned = m.rows_pruned_statistics();
        if page_rows_pruned > self.flushed.rows_pruned_stats {
            self.file_metrics
                .page_index_rows_pruned
                .add_pruned(saturating_usize(
                    page_rows_pruned - self.flushed.rows_pruned_stats,
                ));
            self.flushed.rows_pruned_stats = page_rows_pruned;
        }

        let filter_rows_matched = m.rows_matched_pushdown();
        if filter_rows_matched > self.flushed.rows_matched_pushdown {
            self.file_metrics
                .pushdown_rows_matched
                .add(saturating_usize(
                    filter_rows_matched - self.flushed.rows_matched_pushdown,
                ));
            self.flushed.rows_matched_pushdown = filter_rows_matched;
        }
        let filter_rows_pruned = m.rows_pruned_pushdown();
        if filter_rows_pruned > self.flushed.rows_pruned_pushdown {
            self.file_metrics.pushdown_rows_pruned.add(saturating_usize(
                filter_rows_pruned - self.flushed.rows_pruned_pushdown,
            ));
            self.flushed.rows_pruned_pushdown = filter_rows_pruned;
        }

        let bytes = m.bytes_scanned();
        if bytes > self.flushed.bytes_scanned {
            let delta = bytes - self.flushed.bytes_scanned;
            self.file_metrics.bytes_scanned.add(saturating_usize(delta));
            self.byte_progress.credit(delta);
            self.flushed.bytes_scanned = bytes;
        }
    }

    fn finalize_metrics(&mut self) {
        if self.finalized {
            return;
        }
        self.finalized = true;
        self.flush();
        self.file_metrics
            .scan_efficiency_ratio
            .add_part(self.file_metrics.bytes_scanned.value());
        self.file_metrics
            .scan_efficiency_ratio
            .set_total(saturating_usize(self.file_size_bytes));
    }
}

impl<S> Drop for MetricsReportingStream<S> {
    fn drop(&mut self) {
        self.finalize_metrics();
    }
}

impl<S> Stream for MetricsReportingStream<S>
where
    S: Stream<Item = DFResult<RecordBatch>> + Unpin,
{
    type Item = DFResult<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let item = ready!(self.inner.poll_next_unpin(cx));
        match item {
            Some(Ok(batch)) => {
                self.flush();
                Poll::Ready(Some(Ok(batch)))
            }
            Some(Err(err)) => {
                self.finalize_metrics();
                Poll::Ready(Some(Err(err)))
            }
            None => {
                self.finalize_metrics();
                Poll::Ready(None)
            }
        }
    }
}
