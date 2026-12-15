//! Sub-row-group morsel descriptors and page-aligned morsel planning.
//!
//! [`RowGroupMorsel`] identifies a contiguous row range within a single Parquet row group,
//! allowing callers (such as query engines with morsel-driven parallelism) to split large
//! row groups across workers while aligning splits to Parquet page boundaries via
//! [`plan_row_group_morsels`].

use std::ops::Range;

use parkay::pruning::OffsetIndex;

/// Contiguous half-open row range (`start..end`) within a single Parquet row group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowGroupMorsel {
    row_group: u32,
    rows: Range<u64>,
}

impl RowGroupMorsel {
    /// Creates a morsel targeting `rows` (`start..end`) within `row_group`.
    #[must_use]
    pub const fn new(row_group: u32, rows: Range<u64>) -> Self {
        Self { row_group, rows }
    }

    /// Creates a morsel covering the entire `row_group` (`0..row_group_rows`).
    #[must_use]
    pub const fn whole(row_group: u32, row_group_rows: u64) -> Self {
        Self {
            row_group,
            rows: 0..row_group_rows,
        }
    }

    /// Zero-based index of the target row group.
    #[must_use]
    pub const fn row_group(&self) -> u32 {
        self.row_group
    }

    /// Half-open row range (`start..end`) within [`Self::row_group`].
    #[must_use]
    pub const fn rows(&self) -> Range<u64> {
        self.rows.start..self.rows.end
    }

    /// Number of rows covered by this morsel (`0` if empty or inverted).
    #[must_use]
    pub const fn row_count(&self) -> u64 {
        self.rows.end.saturating_sub(self.rows.start)
    }

    /// Returns `true` if this morsel covers zero rows (`start >= end`).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.rows.start >= self.rows.end
    }
}

/// Splits a row group of `row_group_rows` rows into contiguous [`RowGroupMorsel`]s targeting
/// approximately `target_rows` rows each.
///
/// When `offset_index` is provided and starts at row `0`, morsel boundaries are aligned to
/// Parquet data-page boundaries by grouping consecutive pages until the accumulated range
/// reaches at least `target_rows` rows. This ensures each morsel fetches only its own pages
/// without splitting a page across two workers.
///
/// When `offset_index` is absent, empty, or does not start at row `0`, falls back to uniform
/// `target_rows`-sized chunks covering `0..row_group_rows`.
///
/// Edge cases:
/// - Returns an empty `Vec` when `row_group_rows == 0`.
/// - Returns a single [`RowGroupMorsel::whole`] when `target_rows == 0` or
///   `target_rows >= row_group_rows`.
#[must_use]
pub fn plan_row_group_morsels(
    row_group: u32,
    row_group_rows: u64,
    offset_index: Option<&OffsetIndex>,
    target_rows: u64,
) -> Vec<RowGroupMorsel> {
    if row_group_rows == 0 {
        return Vec::new();
    }
    if target_rows == 0 || target_rows >= row_group_rows {
        return vec![RowGroupMorsel::whole(row_group, row_group_rows)];
    }

    if let Some(oi) = offset_index
        && oi
            .locations()
            .first()
            .is_some_and(|first| first.first_row_index() == 0)
    {
        return plan_page_aligned_morsels(row_group, row_group_rows, oi, target_rows);
    }

    plan_uniform_morsels(row_group, row_group_rows, target_rows)
}

fn plan_page_aligned_morsels(
    row_group: u32,
    row_group_rows: u64,
    oi: &OffsetIndex,
    target_rows: u64,
) -> Vec<RowGroupMorsel> {
    let locations = oi.locations();
    let mut morsels = Vec::new();
    let mut morsel_start = 0_u64;

    for (page_idx, loc) in locations.iter().enumerate() {
        if loc.first_row_index() >= row_group_rows {
            break;
        }
        let page_end = locations.get(page_idx + 1).map_or(row_group_rows, |next| {
            next.first_row_index().min(row_group_rows)
        });
        if page_end <= morsel_start {
            continue;
        }
        if page_end - morsel_start >= target_rows || page_end == row_group_rows {
            morsels.push(RowGroupMorsel::new(row_group, morsel_start..page_end));
            morsel_start = page_end;
            if morsel_start == row_group_rows {
                break;
            }
        }
    }

    if morsel_start < row_group_rows {
        morsels.push(RowGroupMorsel::new(row_group, morsel_start..row_group_rows));
    }

    morsels
}

fn plan_uniform_morsels(
    row_group: u32,
    row_group_rows: u64,
    target_rows: u64,
) -> Vec<RowGroupMorsel> {
    debug_assert!(target_rows > 0);
    let cap = usize::try_from(row_group_rows.div_ceil(target_rows)).unwrap_or(0);
    let mut morsels = Vec::with_capacity(cap);
    let mut start = 0_u64;
    while start < row_group_rows {
        let end = start.saturating_add(target_rows).min(row_group_rows);
        morsels.push(RowGroupMorsel::new(row_group, start..end));
        start = end;
    }
    morsels
}

#[cfg(test)]
mod tests {
    use parkay::Limits;
    use parkay::pruning::OffsetIndex;

    use super::{RowGroupMorsel, plan_row_group_morsels};

    fn write_varint(out: &mut Vec<u8>, mut value: u64) {
        loop {
            let mut byte = (value & 0x7F) as u8;
            value >>= 7;
            if value != 0 {
                byte |= 0x80;
            }
            out.push(byte);
            if value == 0 {
                break;
            }
        }
    }

    fn write_zigzag_i64(out: &mut Vec<u8>, value: i64) {
        let encoded = ((value << 1) ^ (value >> 63)).cast_unsigned();
        write_varint(out, encoded);
    }

    fn make_offset_index(first_rows: &[u64], row_group_rows: u64) -> OffsetIndex {
        let mut buf = Vec::new();
        // Field 1: List<Struct> (PageLocation)
        buf.push(0x19);
        if first_rows.len() < 15 {
            buf.push(((first_rows.len() as u8) << 4) | 0x0C);
        } else {
            buf.push(0xFC);
            write_varint(&mut buf, first_rows.len() as u64);
        }
        let mut file_offset = 100_i64;
        for &first_row in first_rows {
            // Field 1: offset (i64)
            buf.push(0x16);
            write_zigzag_i64(&mut buf, file_offset);
            // Field 2: compressed_size (i32)
            buf.push(0x15);
            write_zigzag_i64(&mut buf, 64);
            // Field 3: first_row_index (i64)
            buf.push(0x16);
            write_zigzag_i64(&mut buf, i64::try_from(first_row).unwrap());
            // Stop PageLocation struct
            buf.push(0x00);
            file_offset += 64;
        }
        // Stop OffsetIndex struct
        buf.push(0x00);

        let mut oi = OffsetIndex::new();
        oi.decode(&buf, row_group_rows, &Limits::new()).unwrap();
        oi
    }

    #[test]
    fn morsel_accessors() {
        let m = RowGroupMorsel::new(2, 10..35);
        assert_eq!(m.row_group(), 2);
        assert_eq!(m.rows(), 10..35);
        assert_eq!(m.row_count(), 25);
        assert!(!m.is_empty());

        let whole = RowGroupMorsel::whole(1, 50);
        assert_eq!(whole.row_group(), 1);
        assert_eq!(whole.rows(), 0..50);
        assert_eq!(whole.row_count(), 50);
        assert!(!whole.is_empty());

        let empty = RowGroupMorsel::new(0, 10..10);
        assert_eq!(empty.row_count(), 0);
        assert!(empty.is_empty());

        let inverted = RowGroupMorsel::new(0, std::ops::Range { start: 20, end: 10 });
        assert_eq!(inverted.row_count(), 0);
        assert!(inverted.is_empty());
    }

    #[test]
    fn page_aligned_splits() {
        let oi = make_offset_index(&[0, 100, 200, 300, 400], 500);
        let morsels = plan_row_group_morsels(3, 500, Some(&oi), 150);
        assert_eq!(
            morsels,
            vec![
                RowGroupMorsel::new(3, 0..200),
                RowGroupMorsel::new(3, 200..400),
                RowGroupMorsel::new(3, 400..500),
            ]
        );
    }

    #[test]
    fn single_page_row_group() {
        let oi = make_offset_index(&[0], 1000);
        let morsels = plan_row_group_morsels(0, 1000, Some(&oi), 250);
        assert_eq!(morsels, vec![RowGroupMorsel::whole(0, 1000)]);
    }

    #[test]
    fn oversized_page_exceeding_target_rows() {
        let oi = make_offset_index(&[0, 500, 600], 700);
        let morsels = plan_row_group_morsels(1, 700, Some(&oi), 150);
        assert_eq!(
            morsels,
            vec![
                RowGroupMorsel::new(1, 0..500),
                RowGroupMorsel::new(1, 500..700),
            ]
        );
    }

    #[test]
    fn edge_case_zero_and_large_targets() {
        let oi = make_offset_index(&[0, 100, 200], 300);

        assert_eq!(plan_row_group_morsels(0, 0, Some(&oi), 100), Vec::new());
        assert_eq!(plan_row_group_morsels(0, 0, None, 100), Vec::new());

        assert_eq!(
            plan_row_group_morsels(0, 300, Some(&oi), 0),
            vec![RowGroupMorsel::whole(0, 300)]
        );
        assert_eq!(
            plan_row_group_morsels(0, 300, Some(&oi), 300),
            vec![RowGroupMorsel::whole(0, 300)]
        );
        assert_eq!(
            plan_row_group_morsels(0, 300, Some(&oi), 500),
            vec![RowGroupMorsel::whole(0, 300)]
        );
    }

    #[test]
    fn nonzero_first_row_index_falls_back_to_uniform() {
        let oi = make_offset_index(&[50, 150, 250], 350);
        let morsels = plan_row_group_morsels(2, 350, Some(&oi), 100);
        assert_eq!(
            morsels,
            vec![
                RowGroupMorsel::new(2, 0..100),
                RowGroupMorsel::new(2, 100..200),
                RowGroupMorsel::new(2, 200..300),
                RowGroupMorsel::new(2, 300..350),
            ]
        );
    }

    #[test]
    fn none_offset_index_falls_back_to_uniform() {
        let morsels = plan_row_group_morsels(0, 250, None, 100);
        assert_eq!(
            morsels,
            vec![
                RowGroupMorsel::new(0, 0..100),
                RowGroupMorsel::new(0, 100..200),
                RowGroupMorsel::new(0, 200..250),
            ]
        );
    }
}
