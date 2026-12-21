//! Integration tests for metadata extraction against `arrow-rs` (`parquet`),
//! covering page index locations (`ColumnIndex` / `OffsetIndex`) and Bloom filter
//! locations (`bloom_filter_offset` / `bloom_filter_length`).

#[cfg(feature = "encryption")]
mod encryption;

use bytes::Bytes;
use parkay::Limits;
use parkay::read::metadata::{
    BloomFilterLocation, BoundingBox, ByteRange, ChunkFacts, ChunkSlot, ColumnOrder, Columns,
    EdgeInterpolationAlgorithm, LogicalType, Metadata, Opened, PageIndexLocations, Request, open,
};
use parkay::read::pruning::{ColumnPruner, Predicate, PruneResult, Value};
use parquet::basic::{
    EdgeInterpolationAlgorithm as ArrowEdgeAlgo, LogicalType as ArrowLogicalType,
};
use parquet::file::metadata::{ColumnChunkMetaData, ParquetMetaData, ParquetMetaDataReader};
use parquet::file::reader::{FileReader, SerializedFileReader};

fn open_both(name: &str) -> (Metadata, ParquetMetaData) {
    let bytes = crate::parquet_testing_file(name);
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

const GEOSPATIAL_FIXTURES: &[&str] = &[
    "geospatial/geospatial.parquet",
    "geospatial/geospatial-with-nan.parquet",
    "geospatial/crs-default.parquet",
    "geospatial/crs-srid.parquet",
    "geospatial/crs-projjson.parquet",
    "geospatial/crs-arbitrary-value.parquet",
    "geospatial/crs-geography.parquet",
    "geospatial/geography-points.parquet",
    "geospatial/geography-lines.parquet",
    "geospatial/geography-polygons.parquet",
];

fn assert_f64_bits_eq(context: &str, ours: f64, theirs: f64) {
    assert_eq!(
        ours.to_bits(),
        theirs.to_bits(),
        "{context}: ours={ours:?}, theirs={theirs:?}"
    );
}

fn assert_opt_f64_bits_eq(context: &str, ours: Option<f64>, theirs: Option<f64>) {
    match (ours, theirs) {
        (None, None) => {}
        (Some(a), Some(b)) => assert_f64_bits_eq(context, a, b),
        (a, b) => panic!("{context}: mismatch ours={a:?}, theirs={b:?}"),
    }
}

fn assert_bbox_matches(
    context: &str,
    ours: Option<BoundingBox>,
    theirs: Option<&parquet::geospatial::bounding_box::BoundingBox>,
) {
    match (ours, theirs) {
        (None, None) => {}
        (Some(a), Some(b)) => {
            assert_f64_bits_eq(&format!("{context} xmin"), a.xmin(), b.get_xmin());
            assert_f64_bits_eq(&format!("{context} xmax"), a.xmax(), b.get_xmax());
            assert_f64_bits_eq(&format!("{context} ymin"), a.ymin(), b.get_ymin());
            assert_f64_bits_eq(&format!("{context} ymax"), a.ymax(), b.get_ymax());
            assert_opt_f64_bits_eq(&format!("{context} zmin"), a.zmin(), b.get_zmin());
            assert_opt_f64_bits_eq(&format!("{context} zmax"), a.zmax(), b.get_zmax());
            assert_opt_f64_bits_eq(&format!("{context} mmin"), a.mmin(), b.get_mmin());
            assert_opt_f64_bits_eq(&format!("{context} mmax"), a.mmax(), b.get_mmax());
        }
        (a, b) => panic!("{context}: bbox mismatch ours={a:?}, theirs={b:?}"),
    }
}

fn assert_geospatial_schema_matches(
    name: &str,
    schema: &parkay::schema::Schema,
    arrow: &ParquetMetaData,
) {
    let arrow_cols = arrow.file_metadata().schema_descr().columns();
    assert_eq!(schema.column_count() as usize, arrow_cols.len(), "{name}");
    for (col_idx, arrow_col) in arrow_cols.iter().enumerate() {
        let node = schema.column(u32::try_from(col_idx).unwrap()).unwrap();
        match arrow_col.logical_type_ref() {
            Some(ArrowLogicalType::Geometry(geo)) => {
                assert_eq!(
                    node.logical_type(),
                    Some(LogicalType::Geometry),
                    "{name} col {col_idx}"
                );
                assert_eq!(node.crs(), geo.crs.as_deref(), "{name} col {col_idx} crs");
            }
            Some(ArrowLogicalType::Geography(geo)) => {
                let expected_algo = match geo.algorithm {
                    None | Some(ArrowEdgeAlgo::SPHERICAL) => EdgeInterpolationAlgorithm::Spherical,
                    Some(ArrowEdgeAlgo::VINCENTY) => EdgeInterpolationAlgorithm::Vincenty,
                    Some(ArrowEdgeAlgo::THOMAS) => EdgeInterpolationAlgorithm::Thomas,
                    Some(ArrowEdgeAlgo::ANDOYER) => EdgeInterpolationAlgorithm::Andoyer,
                    Some(ArrowEdgeAlgo::KARNEY) => EdgeInterpolationAlgorithm::Karney,
                    Some(other) => panic!("{name}: unexpected edge algorithm {other:?}"),
                };
                assert_eq!(
                    node.logical_type(),
                    Some(LogicalType::Geography {
                        algorithm: expected_algo,
                    }),
                    "{name} col {col_idx}"
                );
                assert_eq!(node.crs(), geo.crs.as_deref(), "{name} col {col_idx} crs");
            }
            _ => {
                assert_eq!(node.crs(), None, "{name} col {col_idx} non-geo crs");
            }
        }
    }
}

#[test]
fn geospatial_fixtures_match_arrow_rs_schema_and_statistics() {
    let mut facts = ChunkFacts::new();
    for &name in GEOSPATIAL_FIXTURES {
        let bytes = crate::parquet_testing_file(name);
        let Opened::File {
            metadata, schema, ..
        } = open(&bytes, bytes.len() as u64, &Limits::default(), None)
            .unwrap_or_else(|error| panic!("{name}: parkay open failed: {error}"))
        else {
            panic!("{name}: full file should not need more bytes");
        };
        let schema = schema.expect("fresh open returns schema");
        let arrow = ParquetMetaDataReader::new()
            .parse_and_finish(&Bytes::from(bytes))
            .unwrap_or_else(|error| panic!("{name}: arrow-rs open failed: {error}"));

        assert_geospatial_schema_matches(name, &schema, &arrow);

        // Compare GeospatialStatistics across every row group & column.
        let request = Request::new(Columns::All, 0..metadata.row_group_count())
            .with_location()
            .with_statistics()
            .with_geospatial_statistics();
        metadata.extract(&request, &mut facts).unwrap();

        for (rg_idx, arrow_rg) in (0_u32..).zip(arrow.row_groups()) {
            for (col_idx, arrow_chunk) in (0_u32..).zip(arrow_rg.columns()) {
                let slot = ChunkSlot {
                    row_group: rg_idx,
                    column: col_idx,
                };
                let context = format!("{name} rg={rg_idx} col={col_idx}");
                let ours = facts.geospatial_statistics(slot).unwrap();
                match arrow_chunk.geo_statistics() {
                    None => {
                        assert!(ours.is_empty(), "{context}: expected empty geo stats");
                        assert_eq!(ours.bbox(), None, "{context}");
                        assert_eq!(ours.geospatial_types(&facts), None, "{context}");
                    }
                    Some(theirs) => {
                        assert_bbox_matches(&context, ours.bbox(), theirs.bounding_box());
                        assert_eq!(
                            ours.geospatial_types(&facts),
                            theirs.geospatial_types().map(Vec::as_slice),
                            "{context}: geospatial_types"
                        );
                    }
                }

                // Standard byte min/max pruning must stay fail-closed on geospatial columns.
                let node = schema.column(col_idx).unwrap();
                if matches!(
                    node.logical_type(),
                    Some(LogicalType::Geometry | LogicalType::Geography { .. })
                ) {
                    let pruner = ColumnPruner::new(node, Some(ColumnOrder::TypeDefined), None);
                    let stats = facts.statistics(slot).unwrap();
                    let predicate =
                        Predicate::Eq(Value::ByteArray(&[0x01, 0x01, 0x00, 0x00, 0x00]));
                    let rg_rows = metadata.row_group_row_count(rg_idx).unwrap();
                    // Only null-only row groups can be excluded by `Eq`; non-null geospatial
                    // row groups must stay `MayMatch` because WKB has no standard sort order.
                    let result =
                        pruner.prune_row_group(stats, &metadata, &facts, rg_rows, &predicate);
                    if stats.null_count() != Some(rg_rows) {
                        assert_eq!(
                            result,
                            PruneResult::MayMatch,
                            "{context}: geospatial column must not prune on standard statistics"
                        );
                    }
                }
            }
        }
    }
}

/// Parses a 2D WKB Point (`byte_order`, `type_code == 1`, `x: f64`, `y: f64`).
fn parse_wkb_point_2d(wkb: &[u8]) -> (f64, f64) {
    assert!(wkb.len() >= 21, "WKB point too short: {}", wkb.len());
    let little = wkb[0] == 1;
    let read_f64 = |slice: &[u8]| {
        let bytes: [u8; 8] = slice.try_into().unwrap();
        if little {
            f64::from_le_bytes(bytes)
        } else {
            f64::from_be_bytes(bytes)
        }
    };
    (read_f64(&wkb[5..13]), read_f64(&wkb[13..21]))
}

fn x_in_query(x: f64, query: &BoundingBox) -> bool {
    if query.xmin() <= query.xmax() {
        x >= query.xmin() && x <= query.xmax()
    } else {
        x >= query.xmin() || x <= query.xmax()
    }
}

#[test]
fn geospatial_bbox_pruning_sound_on_geography_points_and_nan() {
    // 1. `geography-points.parquet` has 50 Hilbert-sorted row groups (10 points each),
    //    including antimeridian wraparound (`xmin > xmax`) and both poles.
    let bytes = crate::parquet_testing_file("geospatial/geography-points.parquet");
    let Opened::File {
        metadata, schema, ..
    } = open(&bytes, bytes.len() as u64, &Limits::default(), None).unwrap()
    else {
        panic!("expected Opened::File");
    };
    let schema = schema.unwrap();
    let geo_col = (0..schema.column_count())
        .find(|&c| {
            matches!(
                schema.column(c).unwrap().logical_type(),
                Some(LogicalType::Geography { .. })
            )
        })
        .expect("geography column");
    let pruner = ColumnPruner::new(
        schema.column(geo_col).unwrap(),
        Some(ColumnOrder::TypeDefined),
        None,
    );

    let mut facts = ChunkFacts::new();
    let request = Request::new(Columns::All, 0..metadata.row_group_count())
        .with_statistics()
        .with_geospatial_statistics();
    metadata.extract(&request, &mut facts).unwrap();

    // Confirm the fixture actually exercises antimeridian wraparound (`xmin > xmax`).
    let has_wraparound = (0..metadata.row_group_count()).any(|rg| {
        facts
            .geospatial_statistics(ChunkSlot {
                row_group: rg,
                column: geo_col,
            })
            .unwrap()
            .bbox()
            .is_some_and(|b| b.xmin() > b.xmax())
    });
    assert!(
        has_wraparound,
        "expected wraparound bbox in geography-points"
    );

    // Read actual WKB points via arrow-rs as a ground-truth oracle for every row group.
    let arrow_reader = SerializedFileReader::new(Bytes::from(bytes)).unwrap();
    let queries = [
        BoundingBox::new(-10.0, 10.0, -10.0, 10.0),
        BoundingBox::new(170.0, -170.0, -30.0, 30.0), // antimeridian query
        BoundingBox::new(-180.0, 180.0, 80.0, 90.0),  // north pole
        BoundingBox::new(-180.0, 180.0, -90.0, -80.0), // south pole
        BoundingBox::new(0.0, 1.0, 0.0, 1.0),         // very selective
    ];
    for query in queries {
        let mut excluded = 0_u32;
        for rg_idx in 0..metadata.row_group_count() {
            let slot = ChunkSlot {
                row_group: rg_idx,
                column: geo_col,
            };
            let geo_stats = facts.geospatial_statistics(slot).unwrap();
            let stats = facts.statistics(slot).unwrap();
            let rg_rows = metadata.row_group_row_count(rg_idx).unwrap();
            let result = pruner.prune_row_group_bbox(geo_stats, Some(stats), rg_rows, &query);
            assert_ne!(result, PruneResult::AllMatch);

            let rg_reader = arrow_reader.get_row_group(rg_idx as usize).unwrap();
            let mut any_point_inside = false;
            for row in rg_reader.get_row_iter(None).unwrap() {
                let row = row.unwrap();
                if let parquet::record::Field::Bytes(wkb) =
                    &row.get_column_iter().nth(geo_col as usize).unwrap().1
                {
                    let (x, y) = parse_wkb_point_2d(wkb.data());
                    if x_in_query(x, &query) && y >= query.ymin() && y <= query.ymax() {
                        any_point_inside = true;
                        break;
                    }
                }
            }
            if any_point_inside {
                assert_eq!(
                    result,
                    PruneResult::MayMatch,
                    "rg={rg_idx} contains a matching point for {query:?}"
                );
            }
            if result == PruneResult::Exclude {
                excluded += 1;
            }
        }
        assert!(
            excluded > 0,
            "expected bbox pruning to exclude row groups for {query:?}"
        );
    }
}

fn open_geospatial_fixture(name: &str) -> (Metadata, parkay::schema::Schema, u32, ChunkFacts) {
    let bytes = crate::parquet_testing_file(name);
    let Opened::File {
        metadata, schema, ..
    } = open(&bytes, bytes.len() as u64, &Limits::default(), None).unwrap()
    else {
        panic!("{name}: expected Opened::File");
    };
    let schema = schema.unwrap();
    let geo_col = (0..schema.column_count())
        .find(|&c| {
            matches!(
                schema.column(c).unwrap().logical_type(),
                Some(LogicalType::Geometry | LogicalType::Geography { .. })
            )
        })
        .unwrap_or_else(|| panic!("{name}: missing geospatial column"));
    let mut facts = ChunkFacts::new();
    let request = Request::new(Columns::All, 0..metadata.row_group_count())
        .with_statistics()
        .with_geospatial_statistics();
    metadata.extract(&request, &mut facts).unwrap();
    (metadata, schema, geo_col, facts)
}

#[test]
fn geospatial_bbox_pruning_handles_nan_and_z_m_bounds() {
    let (nan_meta, nan_schema, nan_col, nan_facts) =
        open_geospatial_fixture("geospatial/geospatial-with-nan.parquet");
    let nan_pruner = ColumnPruner::new(nan_schema.column(nan_col).unwrap(), None, None);
    let nan_slot = ChunkSlot {
        row_group: 0,
        column: nan_col,
    };
    assert_eq!(
        nan_pruner.prune_row_group_bbox(
            nan_facts.geospatial_statistics(nan_slot).unwrap(),
            nan_facts.statistics(nan_slot),
            nan_meta.row_group_row_count(0).unwrap(),
            &BoundingBox::new(f64::NAN, 10.0, 0.0, 10.0),
        ),
        PruneResult::MayMatch
    );

    // Check Z/M pruning and all-null exclusion on `geospatial.parquet`.
    let (geo_meta, geo_schema, geo_col, geo_facts) =
        open_geospatial_fixture("geospatial/geospatial.parquet");
    let geo_pruner = ColumnPruner::new(geo_schema.column(geo_col).unwrap(), None, None);
    // Row group 0 ("all") has X in [10, 40], Y in [10, 40], Z in [30, 80], M in [200, 1600].
    let rg0_slot = ChunkSlot {
        row_group: 0,
        column: geo_col,
    };
    let rg0_geo = geo_facts.geospatial_statistics(rg0_slot).unwrap();
    let rg0_stats = geo_facts.statistics(rg0_slot);
    let rg0_rows = geo_meta.row_group_row_count(0).unwrap();
    assert_eq!(
        geo_pruner.prune_row_group_bbox(
            rg0_geo,
            rg0_stats,
            rg0_rows,
            &BoundingBox::new(15.0, 25.0, 15.0, 25.0).with_z(100.0, 200.0),
        ),
        PruneResult::Exclude
    );
    assert_eq!(
        geo_pruner.prune_row_group_bbox(
            rg0_geo,
            rg0_stats,
            rg0_rows,
            &BoundingBox::new(15.0, 25.0, 15.0, 25.0).with_m(0.0, 100.0),
        ),
        PruneResult::Exclude
    );
    assert_eq!(
        geo_pruner.prune_row_group_bbox(
            rg0_geo,
            rg0_stats,
            rg0_rows,
            &BoundingBox::new(15.0, 25.0, 15.0, 25.0)
                .with_z(40.0, 50.0)
                .with_m(250.0, 350.0),
        ),
        PruneResult::MayMatch
    );
    // Row group 2 ("null-geometries") has no bbox; it excludes if `Statistics.null_count`
    // proves all rows are null, and fails closed to `MayMatch` otherwise.
    let rg2_slot = ChunkSlot {
        row_group: 2,
        column: geo_col,
    };
    let rg2_rows = geo_meta.row_group_row_count(2).unwrap();
    let rg2_stats = geo_facts.statistics(rg2_slot);
    let expected_rg2 =
        if rg2_stats.and_then(parkay::read::metadata::Statistics::null_count) == Some(rg2_rows) {
            PruneResult::Exclude
        } else {
            PruneResult::MayMatch
        };
    assert_eq!(
        geo_pruner.prune_row_group_bbox(
            geo_facts.geospatial_statistics(rg2_slot).unwrap(),
            rg2_stats,
            rg2_rows,
            &BoundingBox::new(-180.0, 180.0, -90.0, 90.0),
        ),
        expected_rg2
    );
    // An empty row group (0 rows) always excludes.
    assert_eq!(
        geo_pruner.prune_row_group_bbox(
            rg0_geo,
            rg0_stats,
            0,
            &BoundingBox::new(-180.0, 180.0, -90.0, 90.0),
        ),
        PruneResult::Exclude
    );
}
