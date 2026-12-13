//! Integration tests for metadata extraction against `arrow-rs` (`parquet`),
//! covering page index locations (`ColumnIndex` / `OffsetIndex`) and Bloom filter
//! locations (`bloom_filter_offset` / `bloom_filter_length`).

use std::fs;
use std::path::Path;

use bytes::Bytes;
use parkay::Limits;
use parkay::metadata::{
    BloomFilterLocation, ByteRange, ChunkFacts, ChunkSlot, Columns, Metadata, Opened,
    PageIndexLocations, Request, open,
};
use parquet::file::metadata::{ColumnChunkMetaData, ParquetMetaData, ParquetMetaDataReader};

fn fixture_bytes(name: &str) -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/parquet-testing/data")
        .join(name);
    fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

fn open_both(name: &str) -> (Metadata, ParquetMetaData) {
    let bytes = fixture_bytes(name);
    let Opened::File { metadata, .. } = open(&bytes, bytes.len() as u64, &Limits::default(), None)
        .unwrap_or_else(|error| panic!("{name}: parkay open failed: {error}"))
    else {
        panic!("{name}: full file should not need more bytes");
    };
    let arrow = ParquetMetaDataReader::new()
        .parse_and_finish(&Bytes::from(bytes))
        .unwrap_or_else(|error| panic!("{name}: arrow-rs open failed: {error}"));
    (metadata, arrow)
}

fn assert_range_matches(
    context: &str,
    ours: Option<ByteRange>,
    arrow_offset: Option<i64>,
    arrow_length: Option<i32>,
) {
    match (ours, arrow_offset, arrow_length) {
        (None, None, None) => {}
        (Some(range), Some(offset), Some(length)) => {
            let expected_offset = u64::try_from(offset).unwrap();
            let expected_size = u32::try_from(length).unwrap();
            assert_eq!(range.offset(), expected_offset, "{context}: offset");
            assert_eq!(range.size(), expected_size, "{context}: size");
            assert_eq!(
                range.end(),
                expected_offset + u64::from(expected_size),
                "{context}: end"
            );
        }
        (ours, arrow_offset, arrow_length) => {
            panic!(
                "{context}: mismatch: ours={ours:?}, arrow=({arrow_offset:?}, {arrow_length:?})"
            );
        }
    }
}

fn assert_page_indexes_match(
    context: &str,
    ours: &PageIndexLocations,
    theirs: &ColumnChunkMetaData,
) {
    assert_range_matches(
        &format!("{context} column_index"),
        ours.column_index(),
        theirs.column_index_offset(),
        theirs.column_index_length(),
    );
    assert_range_matches(
        &format!("{context} offset_index"),
        ours.offset_index(),
        theirs.offset_index_offset(),
        theirs.offset_index_length(),
    );
}

fn assert_bloom_filter_matches(
    context: &str,
    ours: Option<BloomFilterLocation>,
    theirs: &ColumnChunkMetaData,
) {
    match (
        ours,
        theirs.bloom_filter_offset(),
        theirs.bloom_filter_length(),
    ) {
        (None, None, None) => {}
        (Some(location), Some(offset), length) => {
            let expected_offset = u64::try_from(offset).unwrap();
            let expected_size = length.map(|len| u32::try_from(len).unwrap());
            assert_eq!(location.offset(), expected_offset, "{context}: offset");
            assert_eq!(location.size(), expected_size, "{context}: size");
        }
        (ours, offset, length) => {
            panic!("{context}: mismatch: ours={ours:?}, arrow=({offset:?}, {length:?})");
        }
    }
}

fn verify_fixture_against_arrow(name: &str) -> (usize, usize, usize, usize) {
    let (metadata, arrow) = open_both(name);
    let mut facts = ChunkFacts::new();
    let request = Request::new(Columns::All, 0..metadata.row_group_count())
        .with_location()
        .with_statistics()
        .with_page_index_locations()
        .with_bloom_filter_locations();
    metadata
        .extract(&request, &mut facts)
        .unwrap_or_else(|error| panic!("{name}: extract failed: {error}"));

    let mut column_index_count = 0;
    let mut offset_index_count = 0;
    let mut bloom_without_length_count = 0;
    let mut bloom_with_length_count = 0;

    for (row_group, arrow_row_group) in (0_u32..).zip(arrow.row_groups()) {
        for (column, theirs) in (0_u32..).zip(arrow_row_group.columns()) {
            let slot = ChunkSlot { row_group, column };
            let context = format!("{name}: row group {row_group}, column {column}");
            let page_indexes = facts.page_index_locations(slot).unwrap();
            assert_page_indexes_match(&context, page_indexes, theirs);
            if page_indexes.column_index().is_some() {
                column_index_count += 1;
            }
            if page_indexes.offset_index().is_some() {
                offset_index_count += 1;
            }

            let bloom = facts.bloom_filter_location(slot);
            assert_bloom_filter_matches(&context, bloom, theirs);
            if let Some(bloom) = bloom {
                if bloom.size().is_some() {
                    bloom_with_length_count += 1;
                } else {
                    bloom_without_length_count += 1;
                }
            }
        }
    }
    (
        column_index_count,
        offset_index_count,
        bloom_without_length_count,
        bloom_with_length_count,
    )
}

#[test]
fn data_index_bloom_encoding_stats_matches_arrow_rs() {
    let (col_idx, off_idx, bloom_no_len, bloom_with_len) =
        verify_fixture_against_arrow("data_index_bloom_encoding_stats.parquet");
    assert!(col_idx > 0, "expected ColumnIndex entries");
    assert!(off_idx > 0, "expected OffsetIndex entries");
    assert!(
        bloom_no_len > 0,
        "expected bloom_filter_offset without bloom_filter_length"
    );
    assert_eq!(bloom_with_len, 0);
}

#[test]
fn data_index_bloom_encoding_with_length_matches_arrow_rs() {
    let (col_idx, off_idx, bloom_no_len, bloom_with_len) =
        verify_fixture_against_arrow("data_index_bloom_encoding_with_length.parquet");
    assert!(col_idx > 0, "expected ColumnIndex entries");
    assert!(off_idx > 0, "expected OffsetIndex entries");
    assert_eq!(bloom_no_len, 0);
    assert!(
        bloom_with_len > 0,
        "expected bloom_filter_offset with bloom_filter_length"
    );
}

#[test]
fn page_index_fixtures_match_arrow_rs() {
    for name in [
        "alltypes_tiny_pages.parquet",
        "alltypes_tiny_pages_plain.parquet",
        "int32_with_null_pages.parquet",
        "fixed_length_byte_array.parquet",
    ] {
        let (col_idx, off_idx, _, _) = verify_fixture_against_arrow(name);
        assert!(col_idx > 0, "{name}: expected ColumnIndex entries");
        assert!(off_idx > 0, "{name}: expected OffsetIndex entries");
    }
}

#[test]
fn files_without_page_indexes_or_bloom_filters_return_none() {
    let (col_idx, off_idx, bloom_no_len, bloom_with_len) =
        verify_fixture_against_arrow("alltypes_plain.parquet");
    assert_eq!(col_idx, 0);
    assert_eq!(off_idx, 0);
    assert_eq!(bloom_no_len, 0);
    assert_eq!(bloom_with_len, 0);
}

#[test]
fn request_combinations_and_early_break_interactions() {
    for name in [
        "data_index_bloom_encoding_stats.parquet",
        "data_index_bloom_encoding_with_length.parquet",
        "alltypes_tiny_pages.parquet",
    ] {
        let (metadata, arrow) = open_both(name);
        let row_groups = 0..metadata.row_group_count();
        let mut facts = ChunkFacts::new();

        // Test every combination of location / data_page_encodings / statistics /
        // page_index_locations / bloom_filter_locations while reusing one `ChunkFacts`.
        for want_location in [false, true] {
            for want_encodings in [false, true] {
                for want_statistics in [false, true] {
                    for want_page_indexes in [false, true] {
                        for want_bloom in [false, true] {
                            let mut request = Request::new(Columns::All, row_groups.clone());
                            if want_location {
                                request = request.with_location();
                            }
                            if want_encodings {
                                request = request.with_data_page_encodings();
                            }
                            if want_statistics {
                                request = request.with_statistics();
                            }
                            if want_page_indexes {
                                request = request.with_page_index_locations();
                            }
                            if want_bloom {
                                request = request.with_bloom_filter_locations();
                            }
                            let has_location = want_location || want_encodings;
                            metadata.extract(&request, &mut facts).unwrap();

                            for (row_group, arrow_row_group) in (0_u32..).zip(arrow.row_groups()) {
                                for (column, theirs) in (0_u32..).zip(arrow_row_group.columns()) {
                                    let slot = ChunkSlot { row_group, column };
                                    let context = format!(
                                        "{name} rg={row_group} col={column} \
                                         loc={want_location} enc={want_encodings} \
                                         stats={want_statistics} idx={want_page_indexes} \
                                         bloom={want_bloom}"
                                    );
                                    assert_eq!(
                                        facts.location(slot).is_some(),
                                        has_location,
                                        "{context}: location presence"
                                    );
                                    assert_eq!(
                                        facts.statistics(slot).is_some(),
                                        want_statistics,
                                        "{context}: statistics presence"
                                    );
                                    if want_page_indexes {
                                        let locs = facts.page_index_locations(slot).unwrap();
                                        assert_page_indexes_match(&context, locs, theirs);
                                    } else {
                                        assert!(
                                            facts.page_index_locations(slot).is_none(),
                                            "{context}: unrequested page indexes must be None"
                                        );
                                    }
                                    if want_bloom {
                                        assert_bloom_filter_matches(
                                            &context,
                                            facts.bloom_filter_location(slot),
                                            theirs,
                                        );
                                    } else {
                                        assert!(
                                            facts.bloom_filter_location(slot).is_none(),
                                            "{context}: unrequested bloom filter must be None"
                                        );
                                    }
                                }
                            }
                            // Out-of-bounds slots always return None.
                            let oob = ChunkSlot {
                                row_group: metadata.row_group_count(),
                                column: 0,
                            };
                            assert!(facts.page_index_locations(oob).is_none());
                            assert!(facts.bloom_filter_location(oob).is_none());
                        }
                    }
                }
            }
        }
    }
}
