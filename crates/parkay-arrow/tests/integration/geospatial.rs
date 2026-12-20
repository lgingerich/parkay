//! Integration tests reading official `parquet-testing` geospatial fixtures
//! (`GEOMETRY` and `GEOGRAPHY` logical types) through `parkay-arrow` and verifying
//! byte-for-byte WKB parity against `arrow-rs`.

use std::fs;
use std::path::PathBuf;

use arrow_array::cast::AsArray;
use arrow_array::{Array, RecordBatch};
use arrow_schema::DataType;
use bytes::Bytes;
use parkay::read::column::BinaryLayout;
use parkay_arrow::{ArrowSchemaOptions, ParquetRecordBatchReaderBuilder};

use crate::support::{concat_batches, read_arrow_rs};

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

fn fixture_bytes(name: &str) -> Bytes {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/parquet-testing/data")
        .join(name);
    Bytes::from(fs::read(&path).unwrap_or_else(|err| panic!("read {}: {err}", path.display())))
}

fn read_parkay_with_layout(bytes: Bytes, layout: BinaryLayout) -> RecordBatch {
    let opts = parkay_arrow::ArrowReaderOptions::new()
        .with_schema_options(ArrowSchemaOptions::new().with_binary_layout(layout));
    let batches: Vec<RecordBatch> =
        ParquetRecordBatchReaderBuilder::try_new_with_options(bytes, opts)
            .unwrap()
            .with_batch_size(16)
            .build()
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
    concat_batches(&batches)
}

#[test]
fn geospatial_fixtures_match_arrow_rs_across_binary_layouts() {
    for &name in GEOSPATIAL_FIXTURES {
        let bytes = fixture_bytes(name);
        let expected = read_arrow_rs(bytes.clone(), 16);

        // Default Offsets32 layout matches arrow-rs directly (Binary / Utf8).
        let actual_32 = read_parkay_with_layout(bytes.clone(), BinaryLayout::Offsets32);
        assert_eq!(actual_32.num_rows(), expected.num_rows(), "{name} rows");
        assert_eq!(
            actual_32.num_columns(),
            expected.num_columns(),
            "{name} cols"
        );
        for col in 0..expected.num_columns() {
            assert_eq!(
                actual_32.column(col).as_ref(),
                expected.column(col).as_ref(),
                "{name} Offsets32 col {col}"
            );
        }

        // Also verify Offsets64 and View layouts decode identical WKB payloads
        // (files with an embedded ARROW:schema retain their declared Binary type).
        for layout in [BinaryLayout::Offsets64, BinaryLayout::View] {
            let actual = read_parkay_with_layout(bytes.clone(), layout);
            assert_eq!(
                actual.num_rows(),
                expected.num_rows(),
                "{name} {layout:?} rows"
            );
            for col in 0..expected.num_columns() {
                if *expected.column(col).data_type() == DataType::Binary {
                    let exp = expected.column(col).as_binary::<i32>();
                    match actual.column(col).data_type() {
                        DataType::Binary => {
                            assert_eq!(
                                actual.column(col).as_ref(),
                                expected.column(col).as_ref(),
                                "{name} {layout:?} col {col}"
                            );
                        }
                        DataType::LargeBinary => {
                            let act = actual.column(col).as_binary::<i64>();
                            assert_eq!(act.len(), exp.len(), "{name} Offsets64 col {col}");
                            for row in 0..exp.len() {
                                assert_eq!(
                                    act.is_null(row),
                                    exp.is_null(row),
                                    "{name} Offsets64 col {col} row {row} null"
                                );
                                if !exp.is_null(row) {
                                    assert_eq!(
                                        act.value(row),
                                        exp.value(row),
                                        "{name} Offsets64 col {col} row {row} bytes"
                                    );
                                }
                            }
                        }
                        DataType::BinaryView => {
                            let act = actual.column(col).as_binary_view();
                            assert_eq!(act.len(), exp.len(), "{name} View col {col}");
                            for row in 0..exp.len() {
                                assert_eq!(
                                    act.is_null(row),
                                    exp.is_null(row),
                                    "{name} View col {col} row {row} null"
                                );
                                if !exp.is_null(row) {
                                    assert_eq!(
                                        act.value(row),
                                        exp.value(row),
                                        "{name} View col {col} row {row} bytes"
                                    );
                                }
                            }
                        }
                        other => panic!("{name} {layout:?} col {col}: unexpected {other:?}"),
                    }
                }
            }
        }
    }
}
