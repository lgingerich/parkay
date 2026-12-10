//! Wire-level fuzz target for Parquet pruning structures:
//! - [`OffsetIndex::decode`] and all accessors (`page_count`, `locations`,
//!   `page_row_range`, `unencoded_byte_array_data_bytes`)
//! - [`ColumnIndex::decode`] and all accessors (`page_count`, `boundary_order`,
//!   `is_null_page`, `min_value`, `max_value`, `null_count`, `nan_count`)
//! - [`BloomFilterHeader::decode`] and [`BloomFilter::decode`] plus all `might_contain_*`
//!   probes
//!
//! Verifies untrusted bytes + fuzzed [`Limits`] never panic, never OOM, clear reusable
//! buffers on error, and satisfy structural invariants whenever decoding succeeds.

#![no_main]

use std::hint::black_box;

use libfuzzer_sys::arbitrary::Unstructured;
use libfuzzer_sys::fuzz_target;
use parkay::Limits;
use parkay::errors::IndexError;
use parkay::pruning::{BloomFilter, BloomFilterHeader, ColumnIndex, OffsetIndex};

/// Maximum input size fuzzed.
const MAX_INPUT_BYTES: usize = 256 * 1024;

fn choose_limit(mode: u8, payload_len: usize, default_limit: u32) -> u32 {
    let payload_u32 = u32::try_from(payload_len).unwrap_or(u32::MAX);
    match mode % 10 {
        0 => 0,
        1 => 1,
        2 => 16,
        3 => 256,
        4 => 4096,
        5 => payload_u32.saturating_sub(1),
        6 => payload_u32,
        7 => payload_u32.saturating_add(1),
        8 => 64 * 1024,
        _ => default_limit,
    }
}

fn choose_row_group_rows(u: &mut Unstructured<'_>) -> u64 {
    match u.arbitrary::<u8>().unwrap_or(0) % 6 {
        0 => 0,
        1 => 1,
        2 => 64,
        3 => 10_000,
        4 => u64::MAX,
        _ => u.arbitrary::<u64>().unwrap_or(0),
    }
}

struct ProbeInputs<'a> {
    int32: i32,
    int64: i64,
    float32: f32,
    float64: f64,
    hash: u64,
    bytes: &'a [u8],
}

fn fuzz_offset_index(
    index: &mut OffsetIndex,
    payload: &[u8],
    row_group_row_count: u64,
    limits: &Limits,
) {
    if index.decode(payload, row_group_row_count, limits).is_ok() {
        assert!(
            payload.len() as u64 <= u64::from(limits.page_index_size_max()),
            "OffsetIndex::decode accepted payload exceeding page_index_size_max"
        );
        let page_count = index.page_count();
        let locations = index.locations();
        assert_eq!(page_count as usize, locations.len());

        let mut prev_end: Option<u64> = None;
        let mut prev_first_row: Option<u64> = None;
        for (i, loc) in locations.iter().enumerate() {
            assert!(loc.compressed_size() > 0);
            let end = loc
                .offset()
                .checked_add(u64::from(loc.compressed_size()))
                .expect("validated offset + compressed_size must not overflow");
            if let Some(pe) = prev_end {
                assert!(loc.offset() >= pe, "page locations must not overlap");
            }
            assert!(loc.first_row_index() < row_group_row_count);
            if let Some(pr) = prev_first_row {
                assert!(
                    loc.first_row_index() > pr,
                    "first_row_index must strictly increase"
                );
            }
            prev_end = Some(end);
            prev_first_row = Some(loc.first_row_index());

            let page_idx = u32::try_from(i).expect("page_count fits in u32");
            let range = index
                .page_row_range(page_idx, row_group_row_count)
                .expect("in-bounds page must have a row range");
            assert_eq!(range.start, loc.first_row_index());
            assert!(range.start < range.end);
            assert!(range.end <= row_group_row_count);
            // Also probe with a smaller row_group_row_count (must never panic).
            let _ = black_box(index.page_row_range(page_idx, 0));
        }

        // Out-of-bounds page indices must return None.
        assert!(
            index
                .page_row_range(page_count, row_group_row_count)
                .is_none()
        );
        assert!(
            index
                .page_row_range(u32::MAX, row_group_row_count)
                .is_none()
        );

        if let Some(unencoded) = index.unencoded_byte_array_data_bytes() {
            assert_eq!(unencoded.len(), page_count as usize);
        }
    } else {
        assert_eq!(index.page_count(), 0);
        assert_eq!(index.locations(), []);
        assert!(index.unencoded_byte_array_data_bytes().is_none());
    }
}

fn fuzz_column_index(index: &mut ColumnIndex, payload: &[u8], limits: &Limits) {
    if index.decode(payload, limits).is_ok() {
        assert!(
            payload.len() as u64 <= u64::from(limits.page_index_size_max()),
            "ColumnIndex::decode accepted payload exceeding page_index_size_max"
        );
        let page_count = index.page_count();
        let _ = black_box(index.boundary_order());

        for page in 0..page_count {
            let is_null = index.is_null_page(page);
            let min_v = index.min_value(page);
            let max_v = index.max_value(page);
            if is_null {
                assert!(min_v.is_none());
                assert!(max_v.is_none());
            } else {
                assert!(min_v.is_some());
                assert!(max_v.is_some());
            }
            let _ = black_box(index.null_count(page));
            let _ = black_box(index.nan_count(page));
        }

        // Out-of-bounds page indices must return false / None.
        for oob in [page_count, u32::MAX] {
            assert!(!index.is_null_page(oob));
            assert!(index.min_value(oob).is_none());
            assert!(index.max_value(oob).is_none());
            assert!(index.null_count(oob).is_none());
            assert!(index.nan_count(oob).is_none());
        }
    } else {
        assert_eq!(index.page_count(), 0);
    }
}

fn fuzz_bloom_filter(payload: &[u8], limits: &Limits, probes: &ProbeInputs<'_>) {
    let header_res = BloomFilterHeader::decode(payload, limits);
    let filter_res = BloomFilter::decode(payload, limits);

    match header_res {
        Ok(header) => {
            assert!(header.header_size() > 0);
            assert!(header.bitset_size() >= 32);
            assert_eq!(header.bitset_size() % 32, 0);
            assert_eq!(
                header.total_size(),
                u64::from(header.header_size()) + u64::from(header.bitset_size())
            );
            assert!(header.total_size() <= u64::from(limits.bloom_filter_size_max()));

            if (payload.len() as u64) >= header.total_size() {
                let filter = filter_res
                    .expect("BloomFilter::decode must succeed when payload holds header + bitset");
                assert!(
                    u64::from(header.header_size()) + u64::from(header.bitset_size())
                        <= payload.len() as u64
                );
                assert_eq!(filter.bitset_size(), header.bitset_size());
                assert_eq!(filter.bitset_size() % 32, 0);
                assert!(filter.block_count() > 0);
                assert_eq!(
                    u64::from(filter.block_count()) * 32,
                    u64::from(filter.bitset_size())
                );

                let _ = black_box(filter.might_contain_i32(probes.int32));
                let _ = black_box(filter.might_contain_i64(probes.int64));
                let _ = black_box(filter.might_contain_f32(probes.float32));
                let _ = black_box(filter.might_contain_f64(probes.float64));
                let _ = black_box(filter.might_contain_bytes(probes.bytes));
                let _ = black_box(filter.might_contain_hash(probes.hash));
            } else {
                assert!(
                    matches!(filter_res, Err(IndexError::Truncated { .. })),
                    "short bitset must fail with IndexError::Truncated, got {filter_res:?}"
                );
            }
        }
        Err(_) => {
            assert!(
                filter_res.is_err(),
                "BloomFilter::decode must fail when BloomFilterHeader::decode fails"
            );
        }
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_INPUT_BYTES {
        return;
    }

    let mut u = Unstructured::new(data);
    let page_index_mode = u.arbitrary::<u8>().unwrap_or(0);
    let bloom_mode = u.arbitrary::<u8>().unwrap_or(0);
    let row_group_row_count = choose_row_group_rows(&mut u);
    let v_i32 = u.arbitrary::<i32>().unwrap_or(0);
    let v_i64 = u.arbitrary::<i64>().unwrap_or(0);
    let v_f32 = f32::from_bits(u.arbitrary::<u32>().unwrap_or(0));
    let v_f64 = f64::from_bits(u.arbitrary::<u64>().unwrap_or(0));
    let v_hash = u.arbitrary::<u64>().unwrap_or(0);
    let probe_len = usize::from(u.arbitrary::<u8>().unwrap_or(0) & 0x1F);
    let v_bytes = u.bytes(probe_len).unwrap_or(&[]);
    let payload = u.take_rest();

    let probes = ProbeInputs {
        int32: v_i32,
        int64: v_i64,
        float32: v_f32,
        float64: v_f64,
        hash: v_hash,
        bytes: v_bytes,
    };

    let default_limits = Limits::new();
    let limits = Limits::new()
        .with_page_index_size_max(choose_limit(
            page_index_mode,
            payload.len(),
            default_limits.page_index_size_max(),
        ))
        .with_bloom_filter_size_max(choose_limit(
            bloom_mode,
            payload.len(),
            default_limits.bloom_filter_size_max(),
        ));

    let mut offset_index = OffsetIndex::new();
    let mut column_index = ColumnIndex::new();

    // 1. Fuzzed payload with fuzzed limits and row_group_row_count.
    fuzz_offset_index(&mut offset_index, payload, row_group_row_count, &limits);
    fuzz_column_index(&mut column_index, payload, &limits);
    fuzz_bloom_filter(payload, &limits, &probes);

    // 2. Reuse the same buffers on raw `data` with default limits so raw Thrift/Bloom
    //    corpus seeds exercise every decoder directly and test buffer reuse/clearing.
    fuzz_offset_index(&mut offset_index, data, 1_000_000, &default_limits);
    fuzz_column_index(&mut column_index, data, &default_limits);
    fuzz_bloom_filter(data, &default_limits, &probes);
});
