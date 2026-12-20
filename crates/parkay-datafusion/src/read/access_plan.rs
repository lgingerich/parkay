//! External row-group and row-range access plans ([`ParkayAccessPlan`], [`RowGroupAccess`])
//! attachable to [`PartitionedFile::extensions`](datafusion_datasource::PartitionedFile::extensions).

use std::ops::Range;

use datafusion_common::{DataFusionError, Result as DFResult};
use parkay::read::metadata::Metadata;
use parkay_arrow::RowGroupMorsel;

/// Per-row-group access directive within a [`ParkayAccessPlan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RowGroupAccess {
    /// Do not read this row group at all.
    Skip,
    /// Read every row in this row group.
    Scan,
    /// Read only the specified sorted, non-overlapping half-open row ranges (`start..end`)
    /// relative to this row group (`0..row_group_rows`).
    Selection(Vec<Range<u64>>),
}

impl RowGroupAccess {
    /// Returns `true` if this row group should be scanned (either fully or partially).
    #[must_use]
    pub fn should_scan(&self) -> bool {
        match self {
            Self::Skip => false,
            Self::Scan => true,
            Self::Selection(ranges) => ranges.iter().any(|r| r.start < r.end),
        }
    }
}

/// Caller-supplied selection of row groups and row ranges within a Parquet file.
///
/// Attach a [`ParkayAccessPlan`] via
/// [`PartitionedFile::with_extension`](datafusion_datasource::PartitionedFile::with_extension)
/// to drive external secondary indexes or deletion vectors directly through Parkay's
/// multi-range [`RowGroupMorsel`] decoder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParkayAccessPlan {
    row_groups: Vec<RowGroupAccess>,
}

impl ParkayAccessPlan {
    /// Creates a plan scanning every row group (`0..row_group_count`).
    #[must_use]
    pub fn new_all(row_group_count: usize) -> Self {
        Self {
            row_groups: vec![RowGroupAccess::Scan; row_group_count],
        }
    }

    /// Creates a plan skipping every row group (`0..row_group_count`).
    #[must_use]
    pub fn new_none(row_group_count: usize) -> Self {
        Self {
            row_groups: vec![RowGroupAccess::Skip; row_group_count],
        }
    }

    /// Creates a plan from explicit per-row-group [`RowGroupAccess`] directives.
    #[must_use]
    pub const fn new(row_groups: Vec<RowGroupAccess>) -> Self {
        Self { row_groups }
    }

    /// Sets the access directive for row group `index`.
    pub fn set(&mut self, index: usize, access: RowGroupAccess) {
        self.row_groups[index] = access;
    }

    /// Marks row group `index` as [`RowGroupAccess::Skip`].
    pub fn skip(&mut self, index: usize) {
        self.set(index, RowGroupAccess::Skip);
    }

    /// Marks row group `index` as [`RowGroupAccess::Scan`].
    pub fn scan(&mut self, index: usize) {
        self.set(index, RowGroupAccess::Scan);
    }

    /// Restricts row group `index` to the sorted, non-overlapping half-open row `ranges`.
    pub fn scan_ranges(&mut self, index: usize, ranges: Vec<Range<u64>>) {
        match &self.row_groups[index] {
            RowGroupAccess::Skip => {}
            RowGroupAccess::Scan => {
                if ranges.iter().all(|r| r.start >= r.end) {
                    self.row_groups[index] = RowGroupAccess::Skip;
                } else {
                    self.row_groups[index] = RowGroupAccess::Selection(ranges);
                }
            }
            RowGroupAccess::Selection(existing) => {
                let intersected = intersect_sorted_ranges(existing, &ranges);
                if intersected.is_empty() {
                    self.row_groups[index] = RowGroupAccess::Skip;
                } else {
                    self.row_groups[index] = RowGroupAccess::Selection(intersected);
                }
            }
        }
    }

    /// Returns `true` if row group `index` is scheduled to be scanned.
    #[must_use]
    pub fn should_scan(&self, index: usize) -> bool {
        self.row_groups[index].should_scan()
    }

    /// Returns all row group indices scheduled to be scanned.
    #[must_use]
    pub fn row_group_indexes(&self) -> Vec<usize> {
        self.row_groups
            .iter()
            .enumerate()
            .filter_map(|(idx, access)| access.should_scan().then_some(idx))
            .collect()
    }

    /// Total number of row group entries in this plan.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.row_groups.len()
    }

    /// Returns `true` if this plan contains zero row groups.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.row_groups.is_empty()
    }

    /// Borrows the per-row-group access slice.
    #[must_use]
    pub fn inner(&self) -> &[RowGroupAccess] {
        &self.row_groups
    }

    /// Consumes this plan, returning the underlying per-row-group access entries.
    #[must_use]
    pub fn into_inner(self) -> Vec<RowGroupAccess> {
        self.row_groups
    }

    /// Converts this access plan into Parkay [`RowGroupMorsel`]s validated against
    /// `metadata`, optionally intersected with `surviving_row_groups` from pruning.
    pub(crate) fn to_morsels(
        &self,
        metadata: &Metadata,
        surviving_row_groups: Option<&[u32]>,
    ) -> DFResult<Vec<RowGroupMorsel>> {
        let rg_count = metadata.row_group_count() as usize;
        if self.row_groups.len() != rg_count {
            return Err(DataFusionError::Execution(format!(
                "Invalid ParkayAccessPlan: file has {rg_count} row groups, plan specifies {}",
                self.row_groups.len()
            )));
        }

        let mut morsels = Vec::with_capacity(self.row_groups.len());
        for (idx, access) in self.row_groups.iter().enumerate() {
            let rg_u32 = u32::try_from(idx).map_err(|err| {
                DataFusionError::Execution(format!("row group index {idx} exceeds u32::MAX: {err}"))
            })?;
            if let Some(surviving) = surviving_row_groups
                && surviving.binary_search(&rg_u32).is_err()
            {
                continue;
            }
            let rg_rows = metadata.row_group_row_count(rg_u32).unwrap_or(0);
            match access {
                RowGroupAccess::Skip => {}
                RowGroupAccess::Scan => {
                    morsels.push(RowGroupMorsel::whole(rg_u32, rg_rows));
                }
                RowGroupAccess::Selection(ranges) => {
                    let non_empty: Vec<Range<u64>> =
                        ranges.iter().filter(|r| r.start < r.end).cloned().collect();
                    if !non_empty.is_empty() {
                        morsels.push(RowGroupMorsel::from_ranges(rg_u32, non_empty));
                    }
                }
            }
        }
        Ok(morsels)
    }
}

fn intersect_sorted_ranges(a: &[Range<u64>], b: &[Range<u64>]) -> Vec<Range<u64>> {
    let mut out = Vec::new();
    let mut i = 0;
    let mut j = 0;
    while i < a.len() && j < b.len() {
        let start = a[i].start.max(b[j].start);
        let end = a[i].end.min(b[j].end);
        if start < end {
            out.push(start..end);
        }
        if a[i].end < b[j].end {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn access_plan_scan_ranges_intersects_existing_selection() {
        let mut plan = ParkayAccessPlan::new_all(3);
        plan.skip(0);
        plan.scan_ranges(1, vec![10..50, 80..120]);
        plan.scan_ranges(1, vec![0..20, 40..90]);
        assert_eq!(plan.row_group_indexes(), vec![1, 2]);
        assert_eq!(
            plan.inner()[1],
            RowGroupAccess::Selection(vec![10..20, 40..50, 80..90])
        );

        // Disjoint intersection transitions to Skip.
        plan.scan_ranges(1, std::iter::once(200..250).collect());
        assert!(!plan.should_scan(1));
        assert_eq!(plan.row_group_indexes(), vec![2]);
    }
}
