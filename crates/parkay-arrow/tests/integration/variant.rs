//! End-to-end conformance tests for Parquet Variant and Variant Shredding in
//! `parkay-arrow` against EVERY case in `testdata/parquet-testing/shredded_variant/cases.json`
//! plus `bad_data/variants/variant_version_2_header.parquet`.

use std::path::{Path, PathBuf};

use arrow_array::cast::AsArray;
use arrow_array::{Array, RecordBatch};
use parkay::variant::Variant;
use parkay_arrow::{ParquetRecordBatchReaderBuilder, unshred_variant_array};

fn parquet_testing_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/parquet-testing")
}

#[derive(Debug, Default)]
struct ShreddedCase {
    case_number: u32,
    test: String,
    parquet_file: Option<String>,
    variant_file: Option<String>,
    variant_files: Option<Vec<Option<String>>>,
    error_message: Option<String>,
    has_invalid_notes: bool,
}

/// Minimal parser for `testdata/parquet-testing/shredded_variant/cases.json` (a flat JSON
/// array of objects with string/number/array-of-nullable-string fields).
fn parse_cases_json(text: &str) -> Vec<ShreddedCase> {
    let mut cases = Vec::new();
    let mut current: Option<ShreddedCase> = None;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line == "{" || line == "[ {" {
            current = Some(ShreddedCase::default());
            continue;
        }
        if line.starts_with('}') {
            if let Some(case) = current.take() {
                cases.push(case);
            }
            if line.ends_with('{') {
                current = Some(ShreddedCase::default());
            }
            continue;
        }
        let Some(case) = current.as_mut() else {
            continue;
        };
        let Some((key_raw, val_raw)) = line.split_once(" : ") else {
            continue;
        };
        let key = key_raw.trim().trim_matches('"');
        let val = val_raw.trim().trim_end_matches(',');
        match key {
            "case_number" => case.case_number = val.parse().unwrap(),
            "test" => case.test = unquote(val),
            "parquet_file" => case.parquet_file = Some(unquote(val)),
            "variant_file" => case.variant_file = Some(unquote(val)),
            "error_message" => case.error_message = Some(unquote(val)),
            "notes" => case.has_invalid_notes = true,
            "variant_files" => {
                let inner = val.trim_start_matches('[').trim_end_matches(']').trim();
                let list = inner
                    .split(',')
                    .map(|item| {
                        let s = item.trim();
                        if s == "null" { None } else { Some(unquote(s)) }
                    })
                    .collect();
                case.variant_files = Some(list);
            }
            _ => {}
        }
    }
    cases
}

fn unquote(s: &str) -> String {
    s.trim().trim_matches('"').to_owned()
}

fn read_var_batches(path: &Path) -> Result<Vec<RecordBatch>, parkay_arrow::ArrowError> {
    let reader = ParquetRecordBatchReaderBuilder::from_path(path)?.build()?;
    Ok(reader.collect::<Result<Vec<_>, _>>()?)
}

#[test]
fn shredded_variant_official_conformance_suite() {
    let dir = parquet_testing_root().join("shredded_variant");
    let cases_text = std::fs::read_to_string(dir.join("cases.json")).expect("read cases.json");
    let cases = parse_cases_json(&cases_text);
    assert!(
        cases.len() >= 130,
        "expected >= 130 cases in cases.json, got {}",
        cases.len()
    );

    let mut valid_passed = 0_u32;
    let mut error_passed = 0_u32;
    let mut invalid_checked = 0_u32;

    for case in &cases {
        let Some(parquet_file) = case.parquet_file.as_deref() else {
            continue;
        };
        let parquet_path = dir.join(parquet_file);
        let batches_res = read_var_batches(&parquet_path);

        if let Some(expected_err) = &case.error_message {
            // Error case: either reading or unshredding MUST return an error.
            let unshred_res = batches_res.and_then(|batches| {
                for batch in &batches {
                    let var_col = batch.column_by_name("var").unwrap().as_struct();
                    drop(unshred_variant_array(var_col)?);
                }
                Ok(())
            });
            assert!(
                unshred_res.is_err(),
                "case {} ({}): expected error `{expected_err}`, but succeeded",
                case.case_number,
                case.test
            );
            error_passed += 1;
            continue;
        }

        if case.has_invalid_notes {
            // Spec-invalid files where implementations may either error or read the shredded value.
            if let Ok(batches) = batches_res {
                for batch in &batches {
                    let var_col = batch.column_by_name("var").unwrap().as_struct();
                    drop(unshred_variant_array(var_col));
                }
            }
            invalid_checked += 1;
            continue;
        }

        verify_valid_case(&dir, case, parquet_file, batches_res);
        valid_passed += 1;
    }

    assert!(
        valid_passed >= 120,
        "expected >= 120 valid cases, got {valid_passed}"
    );
    assert_eq!(
        error_passed, 6,
        "expected all 6 error cases to fail cleanly"
    );
    assert!(invalid_checked >= 3, "expected >= 3 INVALID-note cases");
}

fn verify_valid_case(
    dir: &Path,
    case: &ShreddedCase,
    parquet_file: &str,
    batches_res: Result<Vec<RecordBatch>, parkay_arrow::ArrowError>,
) {
    let batches = batches_res.unwrap_or_else(|err| {
        panic!(
            "case {} ({}, {parquet_file}): read failed: {err}",
            case.case_number, case.test
        )
    });

    let expected_files: Vec<Option<&str>> = if let Some(list) = &case.variant_files {
        list.iter().map(Option::as_deref).collect()
    } else if let Some(single) = case.variant_file.as_deref() {
        vec![Some(single)]
    } else {
        panic!("case {} has no expected variant files", case.case_number);
    };

    let mut actual_rows: Vec<Option<(Vec<u8>, Vec<u8>)>> = Vec::new();
    for batch in &batches {
        let var_col = batch.column_by_name("var").unwrap().as_struct();
        let unshredded = unshred_variant_array(var_col).unwrap_or_else(|err| {
            panic!(
                "case {} ({}, {parquet_file}): unshred_variant_array failed: {err}",
                case.case_number, case.test
            )
        });
        let meta_arr = unshredded.column(0).as_binary::<i32>();
        let val_arr = unshredded.column(1).as_binary::<i32>();
        for row in 0..unshredded.len() {
            if unshredded.is_null(row) {
                actual_rows.push(None);
            } else {
                actual_rows.push(Some((
                    meta_arr.value(row).to_vec(),
                    val_arr.value(row).to_vec(),
                )));
            }
        }
    }

    assert_eq!(
        actual_rows.len(),
        expected_files.len(),
        "case {} ({}): row count mismatch",
        case.case_number,
        case.test
    );

    for (row_idx, (actual, expected_file)) in
        actual_rows.iter().zip(expected_files.iter()).enumerate()
    {
        match (actual, expected_file) {
            (None, None) => {}
            (Some((meta, val)), Some(vf)) => {
                let expected_raw = std::fs::read(dir.join(vf)).unwrap();
                let expected_var = Variant::parse_concatenated(&expected_raw).unwrap();
                let actual_var = Variant::try_new(meta, val).unwrap();
                assert!(
                    actual_var.semantic_eq(&expected_var).unwrap(),
                    "case {} ({}, row {row_idx}): semantic mismatch against {vf}\n  actual={:?}\n  expected={:?}",
                    case.case_number,
                    case.test,
                    actual_var.decode(),
                    expected_var.decode()
                );
            }
            (a, e) => {
                panic!(
                    "case {} ({}, row {row_idx}): nullability mismatch: actual_is_some={}, expected={e:?}",
                    case.case_number,
                    case.test,
                    a.is_some()
                );
            }
        }
    }
}

#[test]
fn all_bad_data_variant_fixtures_are_rejected() {
    let dir = parquet_testing_root().join("bad_data/variants");
    let mut tested = 0_u32;
    for entry in std::fs::read_dir(&dir).expect("read bad_data/variants dir") {
        let path = entry.unwrap().path();
        if path.extension().and_then(|s| s.to_str()) != Some("parquet") {
            continue;
        }
        let name = path.file_name().unwrap().to_str().unwrap().to_owned();
        let batches = read_var_batches(&path).expect("Parquet columns are valid binary");
        let mut rejected = false;
        for batch in &batches {
            if let Some(s) = batch.columns().iter().find_map(|c| c.as_struct_opt()) {
                if unshred_variant_array(s).is_err() {
                    rejected = true;
                }
            } else if let (Some(meta_col), Some(val_col)) = (
                batch.column_by_name("metadata"),
                batch.column_by_name("value"),
            ) {
                let meta_arr = meta_col.as_binary::<i32>();
                let val_arr = val_col.as_binary::<i32>();
                for row in 0..batch.num_rows() {
                    let res = Variant::try_new(meta_arr.value(row), val_arr.value(row))
                        .and_then(|v| v.validate());
                    if res.is_err() {
                        rejected = true;
                    }
                }
            } else {
                panic!("{name}: unexpected schema: {:?}", batch.schema());
            }
        }
        assert!(
            rejected,
            "{name}: bad_data variant fixture was not rejected!"
        );
        tested += 1;
    }
    assert_eq!(tested, 14, "expected all 14 bad_data/variants fixtures");
}

/// Builds a 1-row shredded Variant `StructArray` nested `depth` shredded object levels
/// deep (`{ "a": { "a": ... { "a": 42_i32 } ... } }`).
fn build_nested_shredded_object_variant(depth: usize) -> arrow_array::StructArray {
    use std::sync::Arc;

    use arrow_array::{ArrayRef, BinaryArray, Int32Array, StructArray};
    use arrow_schema::{DataType, Field, Fields};
    use parkay::variant::EMPTY_VARIANT_METADATA;

    let mut typed_arr: ArrayRef = Arc::new(Int32Array::from(vec![42_i32]));
    let mut typed_dt = DataType::Int32;

    for _ in 0..depth {
        let field_struct_fields = Fields::from(vec![Field::new("typed_value", typed_dt, true)]);
        let field_struct =
            StructArray::try_new(field_struct_fields.clone(), vec![typed_arr], None).unwrap();
        let obj_fields = Fields::from(vec![Field::new(
            "a",
            DataType::Struct(field_struct_fields),
            true,
        )]);
        let obj_struct =
            StructArray::try_new(obj_fields.clone(), vec![Arc::new(field_struct)], None).unwrap();
        typed_dt = DataType::Struct(obj_fields);
        typed_arr = Arc::new(obj_struct);
    }

    let meta_arr: ArrayRef = Arc::new(BinaryArray::from_vec(vec![EMPTY_VARIANT_METADATA]));
    let top_fields = Fields::from(vec![
        Field::new("metadata", DataType::Binary, false),
        Field::new("typed_value", typed_dt, true),
    ]);
    StructArray::try_new(top_fields, vec![meta_arr, typed_arr], None).unwrap()
}

/// Builds a 1-row shredded Variant `StructArray` nested `depth` shredded list levels
/// deep (`[[...[7_i32]...]]`).
fn build_nested_shredded_list_variant(depth: usize) -> arrow_array::StructArray {
    use std::sync::Arc;

    use arrow_array::{ArrayRef, BinaryArray, Int32Array, ListArray, StructArray};
    use arrow_buffer::OffsetBuffer;
    use arrow_schema::{DataType, Field, Fields};
    use parkay::variant::EMPTY_VARIANT_METADATA;

    let mut typed_arr: ArrayRef = Arc::new(Int32Array::from(vec![7_i32]));
    let mut typed_dt = DataType::Int32;

    for _ in 0..depth {
        let elem_fields = Fields::from(vec![Field::new("typed_value", typed_dt, true)]);
        let elem_struct = StructArray::try_new(elem_fields.clone(), vec![typed_arr], None).unwrap();
        let item_field = Arc::new(Field::new("element", DataType::Struct(elem_fields), false));
        let offsets = OffsetBuffer::new(vec![0_i32, 1].into());
        let list = ListArray::try_new(
            Arc::clone(&item_field),
            offsets,
            Arc::new(elem_struct),
            None,
        )
        .unwrap();
        typed_dt = DataType::List(item_field);
        typed_arr = Arc::new(list);
    }

    let meta_arr: ArrayRef = Arc::new(BinaryArray::from_vec(vec![EMPTY_VARIANT_METADATA]));
    let top_fields = Fields::from(vec![
        Field::new("metadata", DataType::Binary, false),
        Field::new("typed_value", typed_dt, true),
    ]);
    StructArray::try_new(top_fields, vec![meta_arr, typed_arr], None).unwrap()
}

#[test]
fn shredded_variant_depth_matches_variant_depth_max() {
    use parkay::variant::{VARIANT_DEPTH_MAX, VariantError, VariantValue};
    use parkay_arrow::ArrowError;

    // Depth 80 (previously rejected at 65 due to double-counting) and exact max (128) succeed.
    for depth in [80_usize, usize::from(VARIANT_DEPTH_MAX)] {
        let shredded_obj = build_nested_shredded_object_variant(depth);
        let unshredded = unshred_variant_array(&shredded_obj).unwrap();
        let obj_meta = unshredded.column(0).as_binary::<i32>().value(0);
        let obj_val = unshredded.column(1).as_binary::<i32>().value(0);
        let mut obj_cursor = Variant::try_new(obj_meta, obj_val).unwrap();
        for _ in 0..depth {
            let VariantValue::Object(obj) = obj_cursor.decode().unwrap() else {
                panic!("expected nested object");
            };
            obj_cursor = obj.get("a").unwrap().expect("field `a`");
        }
        assert!(matches!(
            obj_cursor.decode().unwrap(),
            VariantValue::Int32(42)
        ));

        let shredded_list = build_nested_shredded_list_variant(depth);
        let unshredded_list = unshred_variant_array(&shredded_list).unwrap();
        let list_meta = unshredded_list.column(0).as_binary::<i32>().value(0);
        let list_val = unshredded_list.column(1).as_binary::<i32>().value(0);
        let mut list_cursor = Variant::try_new(list_meta, list_val).unwrap();
        for _ in 0..depth {
            let VariantValue::Array(arr) = list_cursor.decode().unwrap() else {
                panic!("expected nested array");
            };
            list_cursor = arr.get(0).unwrap();
        }
        assert!(matches!(
            list_cursor.decode().unwrap(),
            VariantValue::Int32(7)
        ));
    }

    // Depth 129 (VARIANT_DEPTH_MAX + 1) must still fail with DepthExceeded.
    let too_deep_obj = build_nested_shredded_object_variant(usize::from(VARIANT_DEPTH_MAX) + 1);
    assert!(matches!(
        unshred_variant_array(&too_deep_obj),
        Err(ArrowError::Variant(VariantError::DepthExceeded {
            limit: VARIANT_DEPTH_MAX
        }))
    ));

    let too_deep_list = build_nested_shredded_list_variant(usize::from(VARIANT_DEPTH_MAX) + 1);
    assert!(matches!(
        unshred_variant_array(&too_deep_list),
        Err(ArrowError::Variant(VariantError::DepthExceeded {
            limit: VARIANT_DEPTH_MAX
        }))
    ));
}
