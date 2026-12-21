//! UTF-8 / binary statistics bound truncation and post-truncation `BoundaryOrder`
//! computation.

use std::cmp::Ordering;

use crate::order::{ValueOrder, cmp_encoded_bounds};
use crate::types::BoundaryOrder;

/// Truncates a lower bound `bytes` to at most `max_len` bytes, returning `(bound, is_exact)`.
///
/// Guarantees `bound <= bytes` in unsigned byte order, `bound.len() <= max_len`, and valid
/// UTF-8 when `is_utf8` is `true` and `bytes` is valid UTF-8.
pub(super) fn truncate_min(bytes: &[u8], max_len: usize, is_utf8: bool) -> (Vec<u8>, bool) {
    if bytes.len() <= max_len {
        return (bytes.to_vec(), true);
    }
    if max_len == 0 {
        return (Vec::new(), false);
    }
    if !is_utf8 {
        return (bytes[..max_len].to_vec(), false);
    }
    let Ok(s) = std::str::from_utf8(bytes) else {
        return (bytes[..max_len].to_vec(), false);
    };
    let mut end = max_len;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    (s.as_bytes()[..end].to_vec(), false)
}

/// Truncates an upper bound `bytes` to at most `max_len` bytes, returning
/// `Some((bound, is_exact))` or `None` if no valid upper bound `> bytes` fits in `max_len`.
///
/// Guarantees `bound >= bytes` (strictly `>` when `!is_exact`), `bound.len() <= max_len`,
/// and valid UTF-8 when `is_utf8` is `true` and `bytes` is valid UTF-8 (skipping UTF-16
/// surrogates `U+D800..=U+DFFF` and backtracking when `U+10FFFF` or byte-length expansion
/// exceeds `max_len`).
pub(super) fn truncate_max(bytes: &[u8], max_len: usize, is_utf8: bool) -> Option<(Vec<u8>, bool)> {
    if bytes.len() <= max_len {
        return Some((bytes.to_vec(), true));
    }
    if max_len == 0 {
        return None;
    }
    if !is_utf8 {
        return truncate_max_binary(bytes, max_len);
    }
    let Ok(s) = std::str::from_utf8(bytes) else {
        return truncate_max_binary(bytes, max_len);
    };
    let mut end = max_len;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    let prefix = &s[..end];
    let mut enc = [0_u8; 4];
    for (char_start, ch) in prefix.char_indices().rev() {
        let next_cp = match ch as u32 {
            0xD7FF => Some(0xE000_u32),
            0x10_FFFF => None,
            cp => Some(cp + 1),
        };
        if let Some(cp) = next_cp
            && let Some(next_ch) = char::from_u32(cp)
        {
            let encoded = next_ch.encode_utf8(&mut enc).as_bytes();
            if char_start + encoded.len() <= max_len {
                let mut out = Vec::with_capacity(char_start + encoded.len());
                out.extend_from_slice(&prefix.as_bytes()[..char_start]);
                out.extend_from_slice(encoded);
                return Some((out, false));
            }
        }
    }
    None
}

fn truncate_max_binary(bytes: &[u8], max_len: usize) -> Option<(Vec<u8>, bool)> {
    let mut out = bytes[..max_len].to_vec();
    for i in (0..out.len()).rev() {
        if out[i] < 0xFF {
            out[i] += 1;
            out.truncate(i + 1);
            return Some((out, false));
        }
    }
    None
}

/// Computes `ColumnIndex.boundary_order` strictly **after** page bound truncation.
///
/// All-null chunks return [`BoundaryOrder::Unordered`].
pub(super) fn compute_boundary_order(
    order: ValueOrder,
    null_pages: &[bool],
    min_values: &[Vec<u8>],
    max_values: &[Vec<u8>],
) -> BoundaryOrder {
    let mut prev: Option<usize> = None;
    let mut is_ascending = true;
    let mut is_descending = true;

    for i in 0..null_pages.len() {
        if null_pages[i] {
            continue;
        }
        if let Some(p) = prev {
            let Some(min_cmp) = cmp_encoded_bounds(order, &min_values[p], &min_values[i]) else {
                return BoundaryOrder::Unordered;
            };
            let Some(max_cmp) = cmp_encoded_bounds(order, &max_values[p], &max_values[i]) else {
                return BoundaryOrder::Unordered;
            };
            if min_cmp == Ordering::Greater || max_cmp == Ordering::Greater {
                is_ascending = false;
            }
            if min_cmp == Ordering::Less || max_cmp == Ordering::Less {
                is_descending = false;
            }
            if !is_ascending && !is_descending {
                return BoundaryOrder::Unordered;
            }
        }
        prev = Some(i);
    }

    if prev.is_none() {
        return BoundaryOrder::Unordered;
    }
    if is_ascending {
        BoundaryOrder::Ascending
    } else if is_descending {
        BoundaryOrder::Descending
    } else {
        BoundaryOrder::Unordered
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::types::{ColumnOrder, LogicalType, PhysicalType};
    use crate::write::options::{CompatibilityProfile, StatisticsLevel};
    use crate::write::stats::StatsAccumulator;

    #[test]
    fn utf8_truncation_edge_cases() {
        // U+D7FF -> skips surrogates to U+E000 (both 3 bytes in UTF-8).
        let s = format!("a{}\u{D7FF}tail", "");
        let (hi, exact) = truncate_max(s.as_bytes(), 4, true).expect("incrementable");
        assert!(!exact);
        assert_eq!(std::str::from_utf8(&hi).unwrap(), "a\u{E000}");
        assert!(hi.as_slice() > s.as_bytes());

        // U+007F -> U+0080 expands 1 byte -> 2 bytes; if at end of budget, backtracks.
        let s_expand = "ab\x7fxyz";
        let (hi2, exact2) = truncate_max(s_expand.as_bytes(), 3, true).expect("backtracks to b->c");
        assert!(!exact2);
        assert_eq!(std::str::from_utf8(&hi2).unwrap(), "ac");
        assert!(hi2.as_slice() > s_expand.as_bytes());

        // Single U+007F at budget 1 -> cannot expand, unincrementable -> None.
        assert_eq!(truncate_max(b"\x7fxyz", 1, true), None);

        // U+10FFFF unincrementable -> None when no earlier char.
        let max_cp = "\u{10FFFF}tail";
        assert_eq!(truncate_max(max_cp.as_bytes(), 4, true), None);

        // Binary all-0xFF prefix -> unincrementable -> None.
        assert_eq!(truncate_max(&[0xFF, 0xFF, 0x01], 2, false), None);
        // Binary carry across trailing 0xFF.
        assert_eq!(
            truncate_max(&[0x01, 0xFF, 0x02], 2, false),
            Some((vec![0x02], false))
        );
    }

    #[test]
    fn post_truncation_boundary_order_catches_inversion() {
        // Untruncated mins are ascending ("a\x7f1" < "a\u{0080}" < "cc"), but truncating
        // to 2 bytes backs off the multi-byte UTF-8 sequence in page 1 ("a\x7f" > "a"),
        // inverting page order so `BoundaryOrder` must fall back to `Unordered`.
        let mut acc = StatsAccumulator::new(
            PhysicalType::ByteArray,
            Some(LogicalType::String),
            None,
            ColumnOrder::TypeDefined,
            CompatibilityProfile::Modern,
            StatisticsLevel::Page,
            Some(2),
            Some(2),
            1024 * 1024,
        );
        acc.update_bytes("a\x7f1".as_bytes());
        acc.finish_page(0, None);
        acc.update_bytes("a\u{0080}".as_bytes());
        acc.finish_page(0, None);
        acc.update_bytes(b"cc");
        acc.finish_page(0, None);
        let (_, col_idx, _) = acc.finish_chunk(false, 0);
        let ci = col_idx.expect("column index emitted");
        assert_eq!(ci.min_values[0], b"a\x7f");
        assert_eq!(ci.min_values[1], b"a");
        assert_eq!(ci.min_values[2], b"cc");
        assert_eq!(ci.boundary_order, BoundaryOrder::Unordered);
    }

    proptest! {
        #[test]
        fn proptest_utf8_truncation_soundness(
            s in "\\PC{0,80}",
            max_len in 0_usize..32,
        ) {
            let bytes = s.as_bytes();
            let (lo, lo_exact) = truncate_min(bytes, max_len, true);
            prop_assert!(lo.len() <= max_len);
            prop_assert!(std::str::from_utf8(&lo).is_ok());
            prop_assert!(lo.as_slice() <= bytes);
            if lo_exact {
                prop_assert_eq!(lo.as_slice(), bytes);
            }
            if let Some((hi, hi_exact)) = truncate_max(bytes, max_len, true) {
                prop_assert!(hi.len() <= max_len);
                prop_assert!(std::str::from_utf8(&hi).is_ok());
                prop_assert!(hi.as_slice() >= bytes);
                if hi_exact {
                    prop_assert_eq!(hi.as_slice(), bytes);
                } else {
                    prop_assert!(hi.as_slice() > bytes);
                }
            }
        }

        #[test]
        fn proptest_binary_truncation_soundness(
            bytes in prop::collection::vec(any::<u8>(), 0..80),
            max_len in 0_usize..32,
        ) {
            let (lo, lo_exact) = truncate_min(&bytes, max_len, false);
            prop_assert!(lo.len() <= max_len);
            prop_assert!(lo.as_slice() <= bytes.as_slice());
            if lo_exact {
                prop_assert_eq!(lo.as_slice(), bytes.as_slice());
            }
            if let Some((hi, hi_exact)) = truncate_max(&bytes, max_len, false) {
                prop_assert!(hi.len() <= max_len);
                prop_assert!(hi.as_slice() >= bytes.as_slice());
                if hi_exact {
                    prop_assert_eq!(hi.as_slice(), bytes.as_slice());
                } else {
                    prop_assert!(hi.as_slice() > bytes.as_slice());
                }
            }
        }
    }
}
