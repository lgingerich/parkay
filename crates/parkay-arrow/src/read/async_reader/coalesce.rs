//! Byte-range coalescing for batched asynchronous Parquet reads.

use std::io;
use std::ops::Range;

use bytes::Bytes;

use crate::ArrowError;

/// Default maximum gap between two byte ranges to coalesce them into one read (64 KiB,
/// tuned for local disks and in-memory readers).
const DEFAULT_MAX_GAP_BYTES: u64 = 64 * 1024;

/// Default maximum size of a single coalesced byte range for local storage (8 MiB).
const DEFAULT_MAX_RANGE_BYTES: u64 = 8 * 1024 * 1024;

/// Maximum gap bridged for remote object stores such as S3/GCS/Azure (1 MiB, matching
/// `object_store::coalesce_ranges`).
const OBJECT_STORE_MAX_GAP_BYTES: u64 = 1024 * 1024;

/// Maximum coalesced range length for remote object stores (16 MiB).
const OBJECT_STORE_MAX_RANGE_BYTES: u64 = 16 * 1024 * 1024;

/// Configuration controlling how nearby byte ranges are merged into fewer I/O requests.
///
/// Adjacent or nearby ranges separated by at most [`Self::max_gap_bytes`] are merged into
/// a single read as long as the resulting range does not exceed [`Self::max_range_bytes`].
/// Individual input ranges larger than [`Self::max_range_bytes`] are always kept intact
/// so each logical range slices cleanly out of one fetched buffer.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CoalesceConfig {
    max_gap_bytes: u64,
    max_range_bytes: u64,
}

impl CoalesceConfig {
    /// Creates a [`CoalesceConfig`] with the default thresholds (`64 KiB` max gap,
    /// `8 MiB` max coalesced range).
    #[must_use]
    pub const fn new() -> Self {
        Self::local()
    }

    /// Preset tuned for local filesystems and low-latency NVMe/SSD storage (`64 KiB` max
    /// gap, `8 MiB` max coalesced range).
    #[must_use]
    pub const fn local() -> Self {
        Self {
            max_gap_bytes: DEFAULT_MAX_GAP_BYTES,
            max_range_bytes: DEFAULT_MAX_RANGE_BYTES,
        }
    }

    /// Preset tuned for high-latency remote object stores such as S3, GCS, or Azure Blob
    /// Storage (`1 MiB` max gap, `16 MiB` max coalesced range).
    #[must_use]
    pub const fn object_store() -> Self {
        Self {
            max_gap_bytes: OBJECT_STORE_MAX_GAP_BYTES,
            max_range_bytes: OBJECT_STORE_MAX_RANGE_BYTES,
        }
    }

    /// Sets the maximum gap in bytes bridged when coalescing two non-overlapping ranges.
    #[must_use]
    pub const fn with_max_gap_bytes(mut self, max_gap_bytes: u64) -> Self {
        self.max_gap_bytes = max_gap_bytes;
        self
    }

    /// Sets the maximum length in bytes of a coalesced range.
    ///
    /// Single input ranges that already exceed this limit are kept intact and never split.
    #[must_use]
    pub const fn with_max_range_bytes(mut self, max_range_bytes: u64) -> Self {
        self.max_range_bytes = max_range_bytes;
        self
    }

    /// Maximum gap in bytes bridged between adjacent ranges.
    #[must_use]
    pub const fn max_gap_bytes(&self) -> u64 {
        self.max_gap_bytes
    }

    /// Maximum length in bytes of a coalesced range.
    #[must_use]
    pub const fn max_range_bytes(&self) -> u64 {
        self.max_range_bytes
    }
}

impl Default for CoalesceConfig {
    fn default() -> Self {
        Self::new()
    }
}

/// Mapping from one original requested range into a coalesced fetch buffer.
#[derive(Copy, Clone, Debug)]
struct ScatterEntry {
    fetch_index: usize,
    rel_start: u64,
    rel_end: u64,
}

/// Plan of coalesced, sorted, non-overlapping fetch ranges and the zero-copy scatter
/// mapping back to the caller's original range order.
#[derive(Debug)]
pub(super) struct CoalescedRanges {
    merged: Vec<Range<u64>>,
    mapping: Vec<ScatterEntry>,
}

/// Coalesces `ranges` according to `config` into sorted, non-overlapping fetch ranges
/// while preserving the mapping needed to slice back into the original order.
pub(super) fn coalesce_ranges(ranges: &[Range<u64>], config: CoalesceConfig) -> CoalescedRanges {
    if ranges.is_empty() {
        return CoalescedRanges {
            merged: Vec::new(),
            mapping: Vec::new(),
        };
    }

    let mut indexed: Vec<(usize, Range<u64>)> = ranges.iter().cloned().enumerate().collect();
    indexed.sort_unstable_by_key(|(_, range)| (range.start, range.end));

    let mut merged: Vec<Range<u64>> = Vec::with_capacity(indexed.len());
    let mut mapping = vec![
        ScatterEntry {
            fetch_index: 0,
            rel_start: 0,
            rel_end: 0,
        };
        indexed.len()
    ];

    for (orig_idx, range) in indexed {
        let can_merge = if let Some(last) = merged.last() {
            let overlaps = range.start < last.end;
            if overlaps {
                // Always merge overlapping ranges so `fetch_ranges` stays non-overlapping.
                true
            } else {
                let gap = range.start - last.end;
                let candidate_end = last.end.max(range.end);
                let merged_len = candidate_end.saturating_sub(last.start);
                gap <= config.max_gap_bytes && merged_len <= config.max_range_bytes
            }
        } else {
            false
        };

        if can_merge {
            let fetch_index = merged.len() - 1;
            let last = &mut merged[fetch_index];
            if range.end > last.end {
                last.end = range.end;
            }
            let rel_start = range.start.saturating_sub(last.start);
            let rel_end = range.end.saturating_sub(last.start);
            mapping[orig_idx] = ScatterEntry {
                fetch_index,
                rel_start,
                rel_end,
            };
        } else {
            let fetch_index = merged.len();
            let rel_end = range.end.saturating_sub(range.start);
            merged.push(range);
            mapping[orig_idx] = ScatterEntry {
                fetch_index,
                rel_start: 0,
                rel_end,
            };
        }
    }

    CoalescedRanges { merged, mapping }
}

impl CoalescedRanges {
    /// Returns the sorted, non-overlapping coalesced ranges to fetch.
    pub(super) fn fetch_ranges(&self) -> Vec<Range<u64>> {
        self.merged.clone()
    }

    /// Slices the fetched coalesced buffers zero-copy back into the original input order.
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::Io`] if `fetched` has the wrong count or any buffer is
    /// shorter than its coalesced range requires.
    pub(super) fn scatter(&self, fetched: &[Bytes]) -> Result<Vec<Bytes>, ArrowError> {
        if fetched.len() != self.merged.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "coalesced fetch count mismatch: expected {}, got {}",
                    self.merged.len(),
                    fetched.len()
                ),
            )
            .into());
        }
        for (idx, (range, buf)) in self.merged.iter().zip(fetched).enumerate() {
            let expected = range.end.saturating_sub(range.start);
            let actual = buf.len() as u64;
            if actual < expected {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!(
                        "coalesced fetch buffer {idx} truncated: expected {expected} bytes, got {actual}"
                    ),
                )
                .into());
            }
        }

        let mut out = Vec::with_capacity(self.mapping.len());
        for entry in &self.mapping {
            let buf = &fetched[entry.fetch_index];
            let start = usize::try_from(entry.rel_start)
                .map_err(|err| io::Error::new(io::ErrorKind::UnexpectedEof, err))?;
            let end = usize::try_from(entry.rel_end)
                .map_err(|err| io::Error::new(io::ErrorKind::UnexpectedEof, err))?;
            if start > end || end > buf.len() {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!(
                        "scatter slice {start}..{end} out of bounds for buffer of length {}",
                        buf.len()
                    ),
                )
                .into());
            }
            out.push(buf.slice(start..end));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_file(len: usize) -> Bytes {
        let data: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
        Bytes::from(data)
    }

    fn fetch_from(file: &Bytes, ranges: &[Range<u64>]) -> Vec<Bytes> {
        ranges
            .iter()
            .map(|r| file.slice(r.start as usize..r.end as usize))
            .collect()
    }

    fn assert_scatter_matches(
        file: &Bytes,
        input: &[Range<u64>],
        coalesced: &CoalescedRanges,
    ) -> Result<(), ArrowError> {
        let fetch = coalesced.fetch_ranges();
        // Verify fetch_ranges is strictly sorted and non-overlapping.
        for pair in fetch.windows(2) {
            assert!(
                pair[0].end <= pair[1].start,
                "fetch ranges not sorted/non-overlapping: {:?} vs {:?}",
                pair[0],
                pair[1]
            );
        }
        let fetched = fetch_from(file, &fetch);
        let scattered = coalesced.scatter(&fetched)?;
        assert_eq!(scattered.len(), input.len());
        for (range, got) in input.iter().zip(&scattered) {
            let expected = &file[range.start as usize..range.end as usize];
            assert_eq!(got.as_ref(), expected);
        }
        Ok(())
    }

    #[test]
    fn empty_input() -> Result<(), ArrowError> {
        let coalesced = coalesce_ranges(&[], CoalesceConfig::default());
        assert_eq!(coalesced.fetch_ranges(), Vec::<Range<u64>>::new());
        let scattered = coalesced.scatter(&[])?;
        assert_eq!(scattered, Vec::<Bytes>::new());
        Ok(())
    }

    #[test]
    fn single_range() -> Result<(), ArrowError> {
        let file = synthetic_file(256);
        let range = 10..50;
        let input = std::slice::from_ref(&range);
        let coalesced = coalesce_ranges(input, CoalesceConfig::default());
        assert_eq!(coalesced.fetch_ranges(), input);
        assert_scatter_matches(&file, input, &coalesced)
    }

    #[test]
    fn unsorted_ranges_preserve_original_order() -> Result<(), ArrowError> {
        let file = synthetic_file(1024);
        let input = vec![500..600, 10..40, 200..250];
        let cfg = CoalesceConfig::new().with_max_gap_bytes(16);
        let coalesced = coalesce_ranges(&input, cfg);
        assert_eq!(coalesced.fetch_ranges(), vec![10..40, 200..250, 500..600]);
        assert_scatter_matches(&file, &input, &coalesced)
    }

    #[test]
    fn overlapping_and_duplicate_ranges() -> Result<(), ArrowError> {
        let file = synthetic_file(512);
        let input = vec![100..200, 150..250, 100..200, 120..140];
        let cfg = CoalesceConfig::new()
            .with_max_gap_bytes(0)
            .with_max_range_bytes(64);
        let coalesced = coalesce_ranges(&input, cfg);
        assert_eq!(coalesced.fetch_ranges(), vec![100..250]);
        assert_scatter_matches(&file, &input, &coalesced)
    }

    #[test]
    fn gap_within_max_gap_coalesces() -> Result<(), ArrowError> {
        let file = synthetic_file(1024);
        let input = vec![10..50, 100..150, 150..200];
        let cfg = CoalesceConfig::new().with_max_gap_bytes(50);
        let coalesced = coalesce_ranges(&input, cfg);
        assert_eq!(coalesced.fetch_ranges(), vec![10..200]);
        assert_scatter_matches(&file, &input, &coalesced)
    }

    #[test]
    fn gap_above_max_gap_splits() -> Result<(), ArrowError> {
        let file = synthetic_file(1024);
        let input = vec![10..50, 101..150];
        let cfg = CoalesceConfig::new().with_max_gap_bytes(50);
        let coalesced = coalesce_ranges(&input, cfg);
        assert_eq!(coalesced.fetch_ranges(), vec![10..50, 101..150]);
        assert_scatter_matches(&file, &input, &coalesced)
    }

    #[test]
    fn max_range_bytes_cap_and_oversized_single_range() -> Result<(), ArrowError> {
        let file = synthetic_file(2048);
        // 0..100 + 100..200 = 200 <= 200 (coalesced),
        // 200..250 would make 250 > 200 (split),
        // 300..900 is 600 > 200 (kept intact, never split),
        // 900..950 cannot merge into 300..900 (split).
        let input = vec![0..100, 100..200, 200..250, 300..900, 900..950];
        let cfg = CoalesceConfig::new()
            .with_max_gap_bytes(64)
            .with_max_range_bytes(200);
        let coalesced = coalesce_ranges(&input, cfg);
        assert_eq!(
            coalesced.fetch_ranges(),
            vec![0..200, 200..250, 300..900, 900..950]
        );
        assert_scatter_matches(&file, &input, &coalesced)
    }

    #[test]
    fn scatter_rejects_short_or_mismatched_buffers() {
        let range = 10..50;
        let coalesced = coalesce_ranges(std::slice::from_ref(&range), CoalesceConfig::default());
        assert!(matches!(coalesced.scatter(&[]), Err(ArrowError::Io(_))));
        assert!(matches!(
            coalesced.scatter(&[Bytes::from_static(b"short")]),
            Err(ArrowError::Io(_))
        ));
    }

    #[test]
    fn storage_presets_match_expected_thresholds() {
        let local = CoalesceConfig::local();
        assert_eq!(local, CoalesceConfig::default());
        assert_eq!(local.max_gap_bytes(), 64 * 1024);
        assert_eq!(local.max_range_bytes(), 8 * 1024 * 1024);

        let remote = CoalesceConfig::object_store();
        assert_eq!(remote.max_gap_bytes(), 1024 * 1024);
        assert_eq!(remote.max_range_bytes(), 16 * 1024 * 1024);
    }
}
