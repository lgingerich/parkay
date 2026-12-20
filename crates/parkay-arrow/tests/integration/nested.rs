//! Nested & repeated Arrow assembly tests: verifying `Struct`, optional nested `Struct`,
//! `List`, `LargeList`, `ListView`, `LargeListView`, `FixedSizeList` (with null lists!),
//! `Map`, deeply nested `List<Struct<Map<Utf8, List<Utf8View>>>>`, sub-struct leaf
//! projection (shifting ancestor driver ownership), and multi-batch / multi-page decoding
//! against `arrow-rs`.

use std::sync::Arc;

use arrow_array::builder::{
    FixedSizeListBuilder, Int32Builder, LargeListBuilder, LargeListViewBuilder, ListBuilder,
    ListViewBuilder, MapBuilder, StringBuilder, StringDictionaryBuilder, StringViewBuilder,
    StructBuilder,
};
use arrow_array::types::Int16Type;
use arrow_array::{Array, ArrayRef, Int32Array, RecordBatch, StringArray, StructArray};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, Field, Fields, Schema};
use parkay_arrow::{ParquetRecordBatchReaderBuilder, Projection};
use parquet::file::properties::{WriterProperties, WriterVersion};

use crate::support::{concat_batches, read_arrow_rs, read_parkay, write_batch};

fn build_struct_column(rows: usize) -> ArrayRef {
    let struct_fields = Fields::from(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Utf8, true),
    ]);
    let mut sb = StructBuilder::new(
        struct_fields,
        vec![
            Box::new(Int32Builder::new()),
            Box::new(StringBuilder::new()),
        ],
    );
    for i in 0..rows {
        if i % 6 == 0 {
            sb.field_builder::<Int32Builder>(0).unwrap().append_value(0);
            sb.field_builder::<StringBuilder>(1).unwrap().append_null();
            sb.append_null();
        } else {
            sb.field_builder::<Int32Builder>(0)
                .unwrap()
                .append_value(i32::try_from(i).unwrap());
            if i % 3 == 0 {
                sb.field_builder::<StringBuilder>(1).unwrap().append_null();
            } else {
                sb.field_builder::<StringBuilder>(1)
                    .unwrap()
                    .append_value(format!("struct-val-{i}"));
            }
            sb.append(true);
        }
    }
    Arc::new(sb.finish())
}

fn build_list_columns(rows: usize) -> (ArrayRef, ArrayRef, ArrayRef, ArrayRef) {
    let mut lb = ListBuilder::new(Int32Builder::new());
    for i in 0..rows {
        if i % 7 == 0 {
            lb.append_null();
        } else if i % 5 == 0 {
            lb.append(true);
        } else {
            for k in 0..=(i % 4) {
                if (i + k) % 3 == 0 {
                    lb.values().append_null();
                } else {
                    lb.values().append_value(i32::try_from(i * 10 + k).unwrap());
                }
            }
            lb.append(true);
        }
    }
    let mut llb = LargeListBuilder::new(StringViewBuilder::new());
    for i in 0..rows {
        if i % 8 == 0 {
            llb.append_null();
        } else {
            for k in 0..(i % 4) {
                if k == 1 && i % 2 == 0 {
                    llb.values().append_null();
                } else if k == 0 {
                    llb.values().append_value(format!("v{i}"));
                } else {
                    llb.values()
                        .append_value(format!("long-large-list-view-item-{i}-{k}"));
                }
            }
            llb.append(true);
        }
    }
    let mut lvb = ListViewBuilder::new(Int32Builder::new());
    let mut large_lv = LargeListViewBuilder::new(StringBuilder::new());
    for i in 0..rows {
        if i % 5 == 0 {
            lvb.append_null();
            large_lv.append_null();
        } else {
            for k in 0..(i % 3) {
                lvb.values().append_value(i32::try_from(i + k).unwrap());
                large_lv.values().append_value(format!("lv-{i}-{k}"));
            }
            lvb.append(true);
            large_lv.append(true);
        }
    }
    (
        Arc::new(lb.finish()),
        Arc::new(llb.finish()),
        Arc::new(lvb.finish()),
        Arc::new(large_lv.finish()),
    )
}

fn build_fsl_and_map_columns(rows: usize) -> (ArrayRef, ArrayRef) {
    let mut fslb = FixedSizeListBuilder::new(Int32Builder::new(), 3);
    for i in 0..rows {
        if i % 4 == 0 {
            fslb.values().append_nulls(3);
            fslb.append(false);
        } else {
            for k in 0..3 {
                if k == 1 && i % 3 == 0 {
                    fslb.values().append_null();
                } else {
                    fslb.values()
                        .append_value(i32::try_from(i * 3 + k).unwrap());
                }
            }
            fslb.append(true);
        }
    }
    let mut mb = MapBuilder::new(None, StringBuilder::new(), Int32Builder::new());
    for i in 0..rows {
        if i % 6 == 0 {
            mb.append(false).unwrap();
        } else {
            for k in 0..(i % 3) {
                mb.keys().append_value(format!("k{k}"));
                if (i + k) % 2 == 0 {
                    mb.values().append_null();
                } else {
                    mb.values()
                        .append_value(i32::try_from(i * 100 + k).unwrap());
                }
            }
            mb.append(true).unwrap();
        }
    }
    (Arc::new(fslb.finish()), Arc::new(mb.finish()))
}

fn build_deep_nested_column(rows: usize) -> ArrayRef {
    let inner_tags_field = Field::new(
        "tags",
        DataType::List(Arc::new(Field::new("item", DataType::Utf8View, true))),
        true,
    );
    let deep_struct_fields = Fields::from(vec![
        Field::new("id", DataType::Int32, false),
        inner_tags_field,
    ]);
    let deep_struct_builder = StructBuilder::new(
        deep_struct_fields,
        vec![
            Box::new(Int32Builder::new()),
            Box::new(ListBuilder::new(StringViewBuilder::new())),
        ],
    );
    let mut deep_list = ListBuilder::new(deep_struct_builder);
    for i in 0..rows {
        if i % 9 == 0 {
            deep_list.append_null();
        } else {
            for s in 0..(i % 3) {
                let sb_inner = deep_list.values();
                if s == 1 && i % 4 == 0 {
                    sb_inner
                        .field_builder::<Int32Builder>(0)
                        .unwrap()
                        .append_value(0);
                    sb_inner
                        .field_builder::<ListBuilder<StringViewBuilder>>(1)
                        .unwrap()
                        .append_null();
                    sb_inner.append_null();
                } else {
                    sb_inner
                        .field_builder::<Int32Builder>(0)
                        .unwrap()
                        .append_value(i32::try_from(i * 10 + s).unwrap());
                    let tags = sb_inner
                        .field_builder::<ListBuilder<StringViewBuilder>>(1)
                        .unwrap();
                    if (i + s) % 4 == 0 {
                        tags.append_null();
                    } else {
                        for t in 0..=(s % 2) {
                            tags.values()
                                .append_value(format!("deep-tag-value-{i}-{s}-{t}"));
                        }
                        tags.append(true);
                    }
                    sb_inner.append(true);
                }
            }
            deep_list.append(true);
        }
    }
    Arc::new(deep_list.finish())
}

fn build_nested_batch(rows: usize) -> RecordBatch {
    let opt_struct = build_struct_column(rows);
    let (list_col, large_list_col, list_view_col, large_list_view_col) = build_list_columns(rows);
    let (fsl_col, map_col) = build_fsl_and_map_columns(rows);
    let deep_col = build_deep_nested_column(rows);

    let schema = Arc::new(Schema::new(vec![
        Field::new("opt_struct", opt_struct.data_type().clone(), true),
        Field::new("list_i32", list_col.data_type().clone(), true),
        Field::new("large_list_view", large_list_col.data_type().clone(), true),
        Field::new("list_view", list_view_col.data_type().clone(), true),
        Field::new(
            "large_list_view_str",
            large_list_view_col.data_type().clone(),
            true,
        ),
        Field::new("fsl_i32", fsl_col.data_type().clone(), true),
        Field::new("map_str_i32", map_col.data_type().clone(), true),
        Field::new("deep_nested", deep_col.data_type().clone(), true),
    ]));
    let columns: Vec<ArrayRef> = vec![
        opt_struct,
        list_col,
        large_list_col,
        list_view_col,
        large_list_view_col,
        fsl_col,
        map_col,
        deep_col,
    ];
    RecordBatch::try_new(schema, columns).unwrap()
}

#[test]
fn nested_all_container_types_match_arrow_rs_across_batches_and_row_groups() {
    let input = build_nested_batch(140);
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(55))
        .set_data_page_size_limit(256)
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .build();
    let bytes = write_batch(&input, Some(props));

    let expected = read_arrow_rs(bytes.clone(), 17);
    let actual = read_parkay(bytes, 17);

    assert_eq!(actual.schema(), expected.schema());
    assert_eq!(actual.num_rows(), expected.num_rows());
    for col in 0..actual.num_columns() {
        assert_eq!(
            actual.column(col).as_ref(),
            expected.column(col).as_ref(),
            "mismatch on nested column `{}`",
            actual.schema().field(col).name()
        );
    }
}

#[test]
fn nested_sub_struct_leaf_projection_shifts_ancestor_driver_cleanly() {
    // Optional Struct { first: i32, second: Utf8 }. Project ONLY leaf 1 (`second`) so
    // `second` becomes the sole driver leaf for the parent Struct's validity bitmap!
    let fields = Fields::from(vec![
        Field::new("first", DataType::Int32, false),
        Field::new("second", DataType::Utf8, true),
    ]);
    let first: ArrayRef = Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5]));
    let second: ArrayRef = Arc::new(StringArray::from(vec![
        Some("a"),
        None,
        Some("c"),
        None,
        Some("e"),
    ]));
    let struct_nulls = NullBuffer::from(vec![true, false, true, true, false]);
    let st = StructArray::try_new(fields, vec![first, second], Some(struct_nulls)).unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new(
        "user",
        st.data_type().clone(),
        true,
    )]));
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(st)]).unwrap();

    let bytes = write_batch(&batch, None);

    let batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(bytes)
        .unwrap()
        .with_projection(&Projection::Leaves(vec![1]))
        .unwrap()
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(batches.len(), 1);
    let out_st = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<StructArray>()
        .unwrap();
    assert_eq!(out_st.num_columns(), 1);
    assert_eq!(out_st.len(), 5);
    assert!(out_st.is_valid(0));
    assert!(out_st.is_null(1));
    assert!(out_st.is_valid(2));
    assert!(out_st.is_valid(3));
    assert!(out_st.is_null(4));
    let out_second = out_st
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(out_second.value(0), "a");
    assert_eq!(out_second.value(2), "c");
    assert!(out_second.is_null(3));
}

#[test]
fn nested_repeated_dictionary_list_matches_arrow_rs() {
    let mut lb = ListBuilder::new(StringDictionaryBuilder::<Int16Type>::new());
    let palette = ["alpha", "beta", "gamma", "delta"];
    for i in 0..80 {
        if i % 7 == 0 {
            lb.append_null();
        } else if i % 5 == 0 {
            lb.append(true);
        } else {
            for k in 0..=(i % 3) {
                if (i + k) % 4 == 0 {
                    lb.values().append_null();
                } else {
                    lb.values().append_value(palette[(i + k) % palette.len()]);
                }
            }
            lb.append(true);
        }
    }
    let col = lb.finish();
    let schema = Arc::new(Schema::new(vec![Field::new(
        "tags",
        col.data_type().clone(),
        true,
    )]));
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(col)]).unwrap();

    let props = WriterProperties::builder()
        .set_dictionary_enabled(true)
        .build();
    let bytes = write_batch(&batch, Some(props));

    let expected = read_arrow_rs(bytes.clone(), 23);
    let actual = read_parkay(bytes.clone(), 23);
    assert_eq!(actual.schema(), expected.schema());
    assert_eq!(actual.column(0).as_ref(), expected.column(0).as_ref());

    // Also verify DictionaryPolicy::Materialize cleanly strips nested List<Dictionary>
    // both in the resolved schema and in the decoded arrays!
    let mat_batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new_with_options(
        bytes.clone(),
        parkay_arrow::ArrowReaderOptions::new().with_schema_options(
            parkay_arrow::ArrowSchemaOptions::new()
                .with_dictionary_policy(parkay_arrow::DictionaryPolicy::Materialize),
        ),
    )
    .unwrap()
    .build()
    .unwrap()
    .collect::<Result<_, _>>()
    .unwrap();
    let mat = concat_batches(&mat_batches);
    assert_eq!(
        mat.schema().field(0).data_type(),
        &DataType::List(Arc::new(Field::new("item", DataType::Utf8, true)))
    );
    assert_eq!(mat.num_rows(), 80);

    // Also verify RowGroupDecoder handles increasing batch_size across calls on a repeated column!
    let builder = ParquetRecordBatchReaderBuilder::try_new(bytes.clone()).unwrap();
    let mut decoder = parkay_arrow::RowGroupDecoder::try_new(
        Arc::new(builder.plan().clone()),
        Arc::new(builder.parquet_schema().clone()),
        builder.metadata(),
        0,
        &parkay::Limits::new(),
    )
    .unwrap();
    let raw_slice: &[u8] = bytes.as_ref();
    let b1 = decoder.next_batch(&raw_slice, 4).unwrap().unwrap();
    let b2 = decoder.next_batch(&raw_slice, 64).unwrap().unwrap();
    let b3 = decoder.next_batch(&raw_slice, 64).unwrap().unwrap();
    assert_eq!(b1.num_rows() + b2.num_rows() + b3.num_rows(), 80);
    assert!(decoder.next_batch(&raw_slice, 64).unwrap().is_none());
}

#[test]
fn required_fixed_size_list_inside_optional_struct_pads_null_parent_rows() {
    // Both nullable and non-nullable items inside a REQUIRED FixedSizeList inside an
    // OPTIONAL Struct, with null enclosing struct rows.
    for item_nullable in [true, false] {
        let mut fsl_builder = FixedSizeListBuilder::new(Int32Builder::new(), 2);
        let values: [Option<[i32; 2]>; 5] = [Some([1, 2]), None, Some([3, 4]), None, Some([5, 6])];
        let mut struct_validity = Vec::with_capacity(values.len());
        for entry in values {
            if let Some([a, b]) = entry {
                fsl_builder.values().append_value(a);
                fsl_builder.values().append_value(b);
                fsl_builder.append(true);
                struct_validity.push(true);
            } else {
                fsl_builder.values().append_value(0);
                fsl_builder.values().append_value(0);
                fsl_builder.append(true);
                struct_validity.push(false);
            }
        }
        let raw_fsl = fsl_builder.finish();
        let item_field = Arc::new(Field::new("item", DataType::Int32, item_nullable));
        let fsl_array: ArrayRef = Arc::new(
            arrow_array::FixedSizeListArray::try_new(
                Arc::clone(&item_field),
                2,
                Arc::clone(raw_fsl.values()),
                None,
            )
            .unwrap(),
        );
        let struct_fields = Fields::from(vec![Field::new(
            "coords",
            DataType::FixedSizeList(item_field, 2),
            false,
        )]);
        let st = StructArray::try_new(
            struct_fields,
            vec![fsl_array],
            Some(NullBuffer::from(struct_validity)),
        )
        .unwrap();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "outer",
            st.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(st)]).unwrap();
        let bytes = write_batch(&batch, None);

        let actual = read_parkay(bytes.clone(), 2);
        assert_eq!(actual.schema(), batch.schema());
        assert_eq!(
            actual.column(0).as_ref(),
            batch.column(0).as_ref(),
            "item_nullable={item_nullable}"
        );
        if item_nullable {
            let expected = read_arrow_rs(bytes, 2);
            assert_eq!(actual.column(0).as_ref(), expected.column(0).as_ref());
        }
    }
}

#[test]
fn required_dictionary_inside_optional_then_required_struct_matches_arrow_rs() {
    // OPTIONAL Struct outer { REQUIRED Struct inner { REQUIRED Dictionary(Int16, Utf8) tag } }
    let mut dict_builder = StringDictionaryBuilder::<Int16Type>::new();
    for val in ["alpha", "beta", "alpha", "gamma", "beta"] {
        dict_builder.append_value(val);
    }
    let dict_arr: ArrayRef = Arc::new(dict_builder.finish());
    let inner_fields = Fields::from(vec![Field::new("tag", dict_arr.data_type().clone(), false)]);
    let inner = StructArray::try_new(inner_fields, vec![dict_arr], None).unwrap();
    let outer_fields = Fields::from(vec![Field::new("inner", inner.data_type().clone(), false)]);
    let outer_nulls = NullBuffer::from(vec![true, false, true, false, true]);
    let outer =
        StructArray::try_new(outer_fields, vec![Arc::new(inner)], Some(outer_nulls)).unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new(
        "outer",
        outer.data_type().clone(),
        true,
    )]));
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(outer)]).unwrap();

    let props = WriterProperties::builder()
        .set_dictionary_enabled(true)
        .build();
    let bytes = write_batch(&batch, Some(props));

    let expected = read_arrow_rs(bytes.clone(), 3);
    let actual = read_parkay(bytes, 3);
    assert_eq!(actual.schema(), expected.schema());
    assert_eq!(actual.column(0).as_ref(), expected.column(0).as_ref());
}

#[test]
fn nested_null_field_backed_by_boolean_or_binary_and_non_nullable_null_rejected() {
    // 1. Nested nullable DataType::Null backed by a Parquet BOOLEAN/BYTE_ARRAY column
    //    (written via parquet-rs without ARROW:schema, or with LogicalType::Unknown).
    let parquet_schema = Arc::new(
        parquet::schema::parser::parse_message_type(
            "message root { optional group s { optional boolean n (UNKNOWN); } }",
        )
        .unwrap(),
    );
    let mut buf = Vec::new();
    let props = Arc::new(WriterProperties::builder().build());
    let mut writer =
        parquet::file::writer::SerializedFileWriter::new(&mut buf, parquet_schema, props).unwrap();
    {
        let mut rg = writer.next_row_group().unwrap();
        let mut col = rg.next_column().unwrap().unwrap();
        col.typed::<parquet::data_type::BoolType>()
            .write_batch(&[], Some(&[1, 0, 1]), None)
            .unwrap();
        col.close().unwrap();
        rg.close().unwrap();
    }
    writer.close().unwrap();
    let out = read_parkay(bytes::Bytes::from(buf), 8);
    assert_eq!(out.num_rows(), 3);
    let st = out
        .column(0)
        .as_any()
        .downcast_ref::<StructArray>()
        .unwrap();
    assert_eq!(st.column(0).data_type(), &DataType::Null);
    assert_eq!(st.column(0).len(), 3);

    // 2. Non-nullable DataType::Null inside a Struct (with valid rows) must return
    //    IncompatibleSchema rather than panicking in debug or producing an invalid array.
    let bad_fields = Fields::from(vec![Field::new("n", DataType::Null, false)]);
    let bad_struct = StructArray::try_new_with_length(
        bad_fields,
        vec![Arc::new(arrow_array::NullArray::new(0))],
        None,
        0,
    )
    .unwrap();
    let bad_schema = Arc::new(Schema::new(vec![Field::new(
        "s",
        bad_struct.data_type().clone(),
        false,
    )]));
    // Write a 2-row file whose Parquet leaf is optional (all nulls), with ARROW:schema
    // claiming `s.n` is non-nullable Null.
    let ok_fields = Fields::from(vec![Field::new("n", DataType::Null, true)]);
    let ok_struct = StructArray::try_new(
        ok_fields,
        vec![Arc::new(arrow_array::NullArray::new(2))],
        None,
    )
    .unwrap();
    let ok_schema = Arc::new(Schema::new(vec![Field::new(
        "s",
        ok_struct.data_type().clone(),
        false,
    )]));
    let ok_batch = RecordBatch::try_new(ok_schema, vec![Arc::new(ok_struct)]).unwrap();
    // Serialize `bad_schema` into ARROW:schema IPC metadata on the 2-row file.
    let mut ipc_writer = arrow_ipc::writer::StreamWriter::try_new(Vec::new(), &bad_schema).unwrap();
    ipc_writer.finish().unwrap();
    let ipc_bytes = ipc_writer.into_inner().unwrap();
    let encoded_schema =
        base64::Engine::encode(&base64::engine::general_purpose::STANDARD, &ipc_bytes);
    let props_with_bad_schema = WriterProperties::builder()
        .set_key_value_metadata(Some(vec![parquet::file::metadata::KeyValue::new(
            "ARROW:schema".to_owned(),
            Some(encoded_schema),
        )]))
        .build();
    let mut bad_buf = Vec::new();
    let options = parquet::arrow::arrow_writer::ArrowWriterOptions::new()
        .with_properties(props_with_bad_schema)
        .with_skip_arrow_metadata(true);
    let mut arrow_writer =
        parquet::arrow::ArrowWriter::try_new_with_options(&mut bad_buf, ok_batch.schema(), options)
            .unwrap();
    arrow_writer.write(&ok_batch).unwrap();
    arrow_writer.close().unwrap();

    let builder = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(bad_buf)).unwrap();
    let DataType::Struct(ref resolved_sub) = *builder.arrow_schema().field(0).data_type() else {
        panic!("expected struct");
    };
    assert!(
        !resolved_sub[0].is_nullable(),
        "test setup bug: ARROW:schema did not preserve nullable=false on s.n: {:?}",
        builder.arrow_schema()
    );
    let err = builder
        .build()
        .unwrap()
        .collect::<Result<Vec<RecordBatch>, _>>()
        .unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("non-nullable nested field contains null values"),
        "expected IncompatibleSchema for non-nullable nested NullArray, got {msg}"
    );
}

#[test]
fn two_level_optional_struct_to_required_struct_and_fsl_non_nullable_child() {
    // 1. Optional Struct -> Required Struct -> non-nullable Dictionary with ALL outer rows null
    //    (so dictionary page has 0 entries, leaf keeps nulls, and assemble_struct must check
    //    against `child_enclosing` rather than inner struct's `None` nulls).
    let mut dict_builder = StringDictionaryBuilder::<Int16Type>::new();
    for _ in 0..4 {
        dict_builder.append_value("placeholder");
    }
    let dict_arr: ArrayRef = Arc::new(dict_builder.finish());
    let inner_fields = Fields::from(vec![Field::new("tag", dict_arr.data_type().clone(), false)]);
    let inner = StructArray::try_new(inner_fields, vec![dict_arr], None).unwrap();
    let outer_fields = Fields::from(vec![Field::new("inner", inner.data_type().clone(), false)]);
    let all_null_outer = NullBuffer::from(vec![false, false, false, false]);
    let outer =
        StructArray::try_new(outer_fields, vec![Arc::new(inner)], Some(all_null_outer)).unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new(
        "outer",
        outer.data_type().clone(),
        true,
    )]));
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(outer)]).unwrap();
    let props = WriterProperties::builder()
        .set_dictionary_enabled(true)
        .build();
    let bytes = write_batch(&batch, Some(props));
    let actual = read_parkay(bytes.clone(), 2);
    let expected = read_arrow_rs(bytes, 2);
    assert_eq!(actual.schema(), expected.schema());
    assert_eq!(actual.num_rows(), 4);
    assert_eq!(actual.column(0).null_count(), 4);

    // 2. Optional Struct -> Required FixedSizeList(non-nullable Struct { x: non-nullable Int32 }, 2)
    //    with null enclosing struct rows.
    let item_fields = Fields::from(vec![Field::new("x", DataType::Int32, false)]);
    let item_x: ArrayRef = Arc::new(Int32Array::from(vec![10, 20, 0, 0, 30, 40]));
    let item_struct: ArrayRef =
        Arc::new(StructArray::try_new(item_fields, vec![item_x], None).unwrap());
    let fsl_item_field = Arc::new(Field::new("item", item_struct.data_type().clone(), false));
    let fsl: ArrayRef = Arc::new(
        arrow_array::FixedSizeListArray::try_new(Arc::clone(&fsl_item_field), 2, item_struct, None)
            .unwrap(),
    );
    let fsl_outer_fields = Fields::from(vec![Field::new(
        "pts",
        DataType::FixedSizeList(fsl_item_field, 2),
        false,
    )]);
    let fsl_outer_nulls = NullBuffer::from(vec![true, false, true]);
    let fsl_outer =
        StructArray::try_new(fsl_outer_fields, vec![fsl], Some(fsl_outer_nulls)).unwrap();
    let fsl_schema = Arc::new(Schema::new(vec![Field::new(
        "fsl_outer",
        fsl_outer.data_type().clone(),
        true,
    )]));
    let fsl_batch =
        RecordBatch::try_new(Arc::clone(&fsl_schema), vec![Arc::new(fsl_outer)]).unwrap();
    let fsl_bytes = write_batch(&fsl_batch, None);
    let actual_fsl = read_parkay(fsl_bytes, 2);
    assert_eq!(actual_fsl.schema(), fsl_batch.schema());
    assert_eq!(actual_fsl.column(0).as_ref(), fsl_batch.column(0).as_ref());
}

#[test]
fn map_with_non_string_keys_all_null_struct_empty_struct_and_zero_fsl() {
    use arrow_array::builder::{FixedSizeBinaryBuilder, Int64Builder};

    let rows = 12_usize;

    // 1. Map<Int32, Utf8>
    let mut map_i32 = MapBuilder::new(None, Int32Builder::new(), StringBuilder::new());
    for i in 0..rows {
        if i % 4 == 0 {
            map_i32.append(false).unwrap();
        } else {
            for k in 0..(i % 3) {
                map_i32
                    .keys()
                    .append_value(i32::try_from(i * 10 + k).unwrap());
                if k == 1 {
                    map_i32.values().append_null();
                } else {
                    map_i32.values().append_value(format!("v-{i}-{k}"));
                }
            }
            map_i32.append(true).unwrap();
        }
    }
    let map_i32_arr: ArrayRef = Arc::new(map_i32.finish());

    // 2. Map<FixedSizeBinary(4), Int64>
    let mut map_fsb = MapBuilder::new(None, FixedSizeBinaryBuilder::new(4), Int64Builder::new());
    for i in 0..rows {
        if i % 5 == 0 {
            map_fsb.append(false).unwrap();
        } else {
            for k in 0..=(i % 2) {
                let key = [(i as u8), (k as u8), 0xAA, 0x55];
                map_fsb.keys().append_value(key).unwrap();
                map_fsb
                    .values()
                    .append_value(i64::try_from(i * 100 + k).unwrap());
            }
            map_fsb.append(true).unwrap();
        }
    }
    let map_fsb_arr: ArrayRef = Arc::new(map_fsb.finish());

    // 3. All-null Struct { a: Int32, b: Utf8 }
    let all_null_fields = Fields::from(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Utf8, true),
    ]);
    let all_null_struct: ArrayRef = Arc::new(
        StructArray::try_new(
            all_null_fields,
            vec![
                Arc::new(Int32Array::from(vec![0; rows])),
                Arc::new(StringArray::from(vec![None::<&str>; rows])),
            ],
            Some(NullBuffer::new_null(rows)),
        )
        .unwrap(),
    );

    // 4. FixedSizeList(Int32, 0) with valid and null rows
    let mut fsl0 = FixedSizeListBuilder::new(Int32Builder::new(), 0);
    for i in 0..rows {
        fsl0.append(i % 3 != 0);
    }
    let fsl0_arr: ArrayRef = Arc::new(fsl0.finish());

    let schema = Arc::new(Schema::new(vec![
        Field::new("map_i32", map_i32_arr.data_type().clone(), true),
        Field::new("map_fsb", map_fsb_arr.data_type().clone(), true),
        Field::new("all_null_st", all_null_struct.data_type().clone(), true),
        Field::new("fsl_zero", fsl0_arr.data_type().clone(), true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![map_i32_arr, map_fsb_arr, all_null_struct, fsl0_arr],
    )
    .unwrap();
    let bytes = write_batch(&batch, None);
    let expected = read_arrow_rs(bytes.clone(), 5);
    let actual = read_parkay(bytes, 5);
    assert_eq!(actual.schema(), expected.schema());
    for col in 0..actual.num_columns() {
        assert_eq!(
            actual.column(col).as_ref(),
            expected.column(col).as_ref(),
            "mismatch on column `{}`",
            actual.schema().field(col).name()
        );
    }
}

#[test]
fn empty_struct_preserves_row_count() {
    let rows = 12_usize;
    // Parquet itself has no empty groups, so writers store only `id` and declare
    // `empty_st: Struct({})` in embedded `"ARROW:schema"`.
    let empty_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("empty_st", DataType::Struct(Fields::empty()), true),
    ]));
    let empty_pq_schema = Arc::new(
        parquet::schema::parser::parse_message_type("message root { REQUIRED INT32 id; }").unwrap(),
    );
    let empty_props = Arc::new(
        WriterProperties::builder()
            .set_key_value_metadata(Some(vec![crate::support::encode_arrow_schema_kv(
                &empty_schema,
            )]))
            .build(),
    );
    let mut empty_buf = Vec::new();
    let mut empty_writer = parquet::file::writer::SerializedFileWriter::new(
        &mut empty_buf,
        empty_pq_schema,
        empty_props,
    )
    .unwrap();
    {
        let mut rg = empty_writer.next_row_group().unwrap();
        let mut col = rg.next_column().unwrap().unwrap();
        let ids: Vec<i32> = (0..i32::try_from(rows).unwrap()).collect();
        col.typed::<parquet::data_type::Int32Type>()
            .write_batch(&ids, None, None)
            .unwrap();
        col.close().unwrap();
        rg.close().unwrap();
    }
    empty_writer.close().unwrap();
    let actual_empty = read_parkay(bytes::Bytes::from(empty_buf), 5);
    assert_eq!(actual_empty.schema(), empty_schema);
    assert_eq!(actual_empty.num_rows(), rows);
    assert_eq!(actual_empty.column(1).len(), rows);
}

fn read_and_validate_batches(bytes: bytes::Bytes, batch_size: usize) -> Vec<RecordBatch> {
    let batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(bytes)
        .unwrap()
        .with_batch_size(batch_size)
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    for batch in &batches {
        for col in batch.columns() {
            col.to_data().validate_full().unwrap();
        }
    }
    batches
}

fn build_optional_struct_fsl_dict_batch(
    values: &[&str],
    struct_validity: Vec<bool>,
) -> (RecordBatch, Arc<Field>) {
    use arrow_array::FixedSizeListArray;
    use arrow_array::types::Int32Type;

    let mut dict_builder = StringDictionaryBuilder::<Int32Type>::new();
    for val in values {
        dict_builder.append_value(val);
    }
    let dict_arr: ArrayRef = Arc::new(dict_builder.finish());
    let item_field = Arc::new(Field::new("item", dict_arr.data_type().clone(), false));
    let fsl_arr: ArrayRef =
        Arc::new(FixedSizeListArray::try_new(Arc::clone(&item_field), 2, dict_arr, None).unwrap());
    let struct_fields = Fields::from(vec![Field::new(
        "fsl",
        DataType::FixedSizeList(Arc::clone(&item_field), 2),
        false,
    )]);
    let st = StructArray::try_new(
        struct_fields,
        vec![fsl_arr],
        Some(NullBuffer::from(struct_validity)),
    )
    .unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new(
        "s",
        st.data_type().clone(),
        true,
    )]));
    (
        RecordBatch::try_new(schema, vec![Arc::new(st)]).unwrap(),
        item_field,
    )
}

#[test]
fn required_fsl_empty_dictionary_inside_optional_struct_preserves_nulls() {
    use arrow_array::types::Int32Type;
    use arrow_array::{DictionaryArray, FixedSizeListArray};

    // 1a. Dictionary-encoded all-null row group (4 rows, all `s` null).
    let (batch, item_field) =
        build_optional_struct_fsl_dict_batch(&["placeholder"; 8], vec![false; 4]);
    let dict_props = WriterProperties::builder()
        .set_dictionary_enabled(true)
        .build();
    let batches = read_and_validate_batches(write_batch(&batch, Some(dict_props)), 2);
    for b in &batches {
        let out_st = b.column(0).as_any().downcast_ref::<StructArray>().unwrap();
        let out_fsl = out_st
            .column(0)
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .unwrap();
        assert_eq!(out_fsl.null_count(), out_st.len());
        FixedSizeListArray::try_new(
            Arc::clone(&item_field),
            2,
            Arc::clone(out_fsl.values()),
            out_fsl.nulls().cloned(),
        )
        .unwrap();
    }
    let actual = concat_batches(&batches);
    assert_eq!(actual.schema(), batch.schema());
    assert_eq!(actual.num_rows(), 4);
    assert_eq!(actual.column(0).null_count(), 4);

    // 1b. PLAIN fallback with mixed valid + null rows and `batch_size = 1` (0-entry per-batch dict).
    let (plain_batch, _) = build_optional_struct_fsl_dict_batch(
        &["alpha", "beta", "u0", "u1", "gamma", "alpha", "u2", "u3"],
        vec![true, false, true, false],
    );
    let plain_props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .build();
    let plain_batches = read_and_validate_batches(write_batch(&plain_batch, Some(plain_props)), 1);
    assert_eq!(plain_batches.len(), 4);
    let plain_actual = concat_batches(&plain_batches);
    let out_st = plain_actual
        .column(0)
        .as_any()
        .downcast_ref::<StructArray>()
        .unwrap();
    assert!(out_st.is_valid(0) && out_st.is_null(1) && out_st.is_valid(2) && out_st.is_null(3));
    let out_fsl = out_st
        .column(0)
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .unwrap();
    let dict = out_fsl
        .values()
        .as_any()
        .downcast_ref::<DictionaryArray<Int32Type>>()
        .unwrap();
    let dict_vals = dict
        .values()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(dict_vals.value(dict.key(0).unwrap()), "alpha");
    assert_eq!(dict_vals.value(dict.key(1).unwrap()), "beta");
    assert_eq!(dict_vals.value(dict.key(4).unwrap()), "gamma");
    assert_eq!(dict_vals.value(dict.key(5).unwrap()), "alpha");
}

#[test]
fn required_fsl_nested_struct_empty_dictionary_inside_optional_struct_preserves_nulls() {
    use arrow_array::FixedSizeListArray;
    use arrow_array::types::Int32Type;

    // s: Optional Struct { fsl: Required FixedSizeList(2)<item: Required Struct { d: Required Dictionary<Int32, Utf8> }> }
    // Both dictionary-encoded all-null row group and PLAIN fallback with batch_size = 1.
    for (dict_enabled, validity, batch_size) in [
        (true, vec![false, false, false, false], 2_usize),
        (false, vec![true, false, true, false], 1_usize),
    ] {
        let mut dict_builder = StringDictionaryBuilder::<Int32Type>::new();
        for val in ["k0", "k1", "p0", "p1", "k2", "k0", "p2", "p3"] {
            dict_builder.append_value(val);
        }
        let dict_arr: ArrayRef = Arc::new(dict_builder.finish());
        let item_struct_fields =
            Fields::from(vec![Field::new("d", dict_arr.data_type().clone(), false)]);
        let item_struct: ArrayRef = Arc::new(
            StructArray::try_new(item_struct_fields.clone(), vec![dict_arr], None).unwrap(),
        );
        let item_field = Arc::new(Field::new("item", item_struct.data_type().clone(), false));
        let fsl_arr: ArrayRef = Arc::new(
            FixedSizeListArray::try_new(Arc::clone(&item_field), 2, item_struct, None).unwrap(),
        );
        let outer_fields = Fields::from(vec![Field::new(
            "fsl",
            DataType::FixedSizeList(Arc::clone(&item_field), 2),
            false,
        )]);
        let outer = StructArray::try_new(
            outer_fields,
            vec![fsl_arr],
            Some(NullBuffer::from(validity.clone())),
        )
        .unwrap();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "s",
            outer.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(outer)]).unwrap();
        let props = WriterProperties::builder()
            .set_dictionary_enabled(dict_enabled)
            .build();
        let batches = read_and_validate_batches(write_batch(&batch, Some(props)), batch_size);
        for b in &batches {
            let out_st = b.column(0).as_any().downcast_ref::<StructArray>().unwrap();
            let out_fsl = out_st
                .column(0)
                .as_any()
                .downcast_ref::<FixedSizeListArray>()
                .unwrap();
            let out_item = out_fsl
                .values()
                .as_any()
                .downcast_ref::<StructArray>()
                .unwrap();
            StructArray::try_new(
                item_struct_fields.clone(),
                out_item.columns().to_vec(),
                out_item.nulls().cloned(),
            )
            .unwrap();
            FixedSizeListArray::try_new(
                Arc::clone(&item_field),
                2,
                Arc::clone(out_fsl.values()),
                out_fsl.nulls().cloned(),
            )
            .unwrap();
        }
        let actual = concat_batches(&batches);
        assert_eq!(actual.schema(), batch.schema());
        assert_eq!(actual.num_rows(), validity.len());
        let expected_nulls = validity.iter().filter(|&&v| !v).count();
        assert_eq!(actual.column(0).null_count(), expected_nulls);
    }
}

#[test]
fn required_fsl_of_non_nullable_null_inside_optional_struct_propagates_enclosing_nulls() {
    use arrow_array::{FixedSizeListArray, NullArray};

    // Write a 3-row file where `s` is all-null Optional Struct containing a Required
    // FixedSizeList(2) of `Null` items, with `ARROW:schema` declaring `item` non-nullable.
    let ok_item_field = Arc::new(Field::new("item", DataType::Null, true));
    let ok_fsl: ArrayRef = Arc::new(
        FixedSizeListArray::try_new(
            Arc::clone(&ok_item_field),
            2,
            Arc::new(NullArray::new(6)),
            None,
        )
        .unwrap(),
    );
    let ok_struct_fields = Fields::from(vec![Field::new(
        "fsl",
        DataType::FixedSizeList(ok_item_field, 2),
        false,
    )]);
    let ok_st = StructArray::try_new(
        ok_struct_fields,
        vec![ok_fsl],
        Some(NullBuffer::new_null(3)),
    )
    .unwrap();
    let ok_schema = Arc::new(Schema::new(vec![Field::new(
        "s",
        ok_st.data_type().clone(),
        true,
    )]));
    let ok_batch = RecordBatch::try_new(ok_schema, vec![Arc::new(ok_st)]).unwrap();

    let non_null_item_field = Arc::new(Field::new("item", DataType::Null, false));
    let target_schema = Arc::new(Schema::new(vec![Field::new(
        "s",
        DataType::Struct(Fields::from(vec![Field::new(
            "fsl",
            DataType::FixedSizeList(Arc::clone(&non_null_item_field), 2),
            false,
        )])),
        true,
    )]));
    let props = WriterProperties::builder()
        .set_key_value_metadata(Some(vec![crate::support::encode_arrow_schema_kv(
            &target_schema,
        )]))
        .build();
    let mut buf = Vec::new();
    let options = parquet::arrow::arrow_writer::ArrowWriterOptions::new()
        .with_properties(props)
        .with_skip_arrow_metadata(true);
    let mut writer =
        parquet::arrow::ArrowWriter::try_new_with_options(&mut buf, ok_batch.schema(), options)
            .unwrap();
    writer.write(&ok_batch).unwrap();
    writer.close().unwrap();

    let builder = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(buf)).unwrap();
    assert_eq!(builder.arrow_schema(), &target_schema);
    let batches: Vec<RecordBatch> = builder
        .with_batch_size(2)
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(batches.len(), 2);
    for batch in &batches {
        batch.column(0).to_data().validate_full().unwrap();
        let st = batch
            .column(0)
            .as_any()
            .downcast_ref::<StructArray>()
            .unwrap();
        let fsl = st
            .column(0)
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .unwrap();
        // `fsl` must propagate `s`'s enclosing nulls so the non-nullable `Null` item is masked.
        assert_eq!(fsl.null_count(), st.len());
        FixedSizeListArray::try_new(
            Arc::clone(&non_null_item_field),
            2,
            Arc::clone(fsl.values()),
            fsl.nulls().cloned(),
        )
        .unwrap();
    }
}

#[test]
fn fixed_size_list_pad_rejects_oversized_null_row_allocation() {
    // 1 NULL row of `OPTIONAL FixedSizeList(Int32, i32::MAX)` and
    // `OPTIONAL FixedSizeList(Decimal256(76, 0), i32::MAX)` must return
    // `Err(ArrowError::IncompatibleSchema { .. })` immediately without attempting a
    // multi-GiB allocation in `MutableArrayData::new`.
    let cases = [
        (
            "message root { optional group fsl (LIST) { repeated group list { optional int32 item; } } }",
            DataType::Int32,
            true,
        ),
        (
            "message root { optional group fsl (LIST) { repeated group list { optional fixed_len_byte_array(32) item (DECIMAL(76, 0)); } } }",
            DataType::Decimal256(76, 0),
            false,
        ),
    ];

    for (pq_schema_str, item_type, is_int32) in cases {
        let arrow_schema = Arc::new(Schema::new(vec![Field::new(
            "fsl",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", item_type.clone(), true)),
                i32::MAX,
            ),
            true,
        )]));
        let pq_schema =
            Arc::new(parquet::schema::parser::parse_message_type(pq_schema_str).unwrap());
        let props = Arc::new(
            WriterProperties::builder()
                .set_key_value_metadata(Some(vec![crate::support::encode_arrow_schema_kv(
                    &arrow_schema,
                )]))
                .build(),
        );
        let mut buf = Vec::new();
        let mut writer =
            parquet::file::writer::SerializedFileWriter::new(&mut buf, pq_schema, props).unwrap();
        {
            let mut rg = writer.next_row_group().unwrap();
            let mut col = rg.next_column().unwrap().unwrap();
            if is_int32 {
                col.typed::<parquet::data_type::Int32Type>()
                    .write_batch(&[], Some(&[0]), Some(&[0]))
                    .unwrap();
            } else {
                col.typed::<parquet::data_type::FixedLenByteArrayType>()
                    .write_batch(&[], Some(&[0]), Some(&[0]))
                    .unwrap();
            }
            col.close().unwrap();
            rg.close().unwrap();
        }
        writer.close().unwrap();

        let bytes = bytes::Bytes::from(buf);
        let builder = ParquetRecordBatchReaderBuilder::try_new(bytes.clone()).unwrap();
        let mut decoder = parkay_arrow::RowGroupDecoder::try_new(
            Arc::new(builder.plan().clone()),
            Arc::new(builder.parquet_schema().clone()),
            builder.metadata(),
            0,
            &parkay::Limits::new(),
        )
        .unwrap();
        let raw_slice: &[u8] = bytes.as_ref();
        let err = decoder.next_batch(&raw_slice, 16).unwrap_err();
        assert!(
            matches!(err, parkay_arrow::ArrowError::IncompatibleSchema { .. }),
            "expected IncompatibleSchema for oversized FixedSizeList({item_type:?}, i32::MAX) padding, got {err:?}"
        );

        let reader_err = builder
            .build()
            .unwrap()
            .collect::<Result<Vec<RecordBatch>, _>>()
            .unwrap_err();
        assert!(
            reader_err.to_string().contains("exceeds limit"),
            "expected padded allocation limit error from reader, got {reader_err}"
        );
    }
}

#[test]
fn map_value_struct_subfield_projection_prunes_unselected_leaves() {
    use arrow_array::cast::AsArray;
    use arrow_array::{MapArray, StructArray};
    use arrow_buffer::OffsetBuffer;
    use arrow_schema::Fields;
    use parkay_arrow::Projection;

    let val_fields = Fields::from(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Utf8, false),
    ]);
    let entry_fields = Fields::from(vec![
        Field::new("keys", DataType::Utf8, false),
        Field::new("values", DataType::Struct(val_fields.clone()), true),
    ]);
    let map_field = Field::new(
        "m",
        DataType::Map(
            Arc::new(Field::new(
                "entries",
                DataType::Struct(entry_fields.clone()),
                false,
            )),
            false,
        ),
        false,
    );
    let schema = Arc::new(Schema::new(vec![map_field]));

    let keys = Arc::new(StringArray::from(vec!["k0", "k1", "k2"]));
    let a = Arc::new(Int32Array::from(vec![10, 20, 30]));
    let b = Arc::new(StringArray::from(vec!["drop0", "drop1", "drop2"]));
    let val_struct = Arc::new(StructArray::new(val_fields, vec![a, b], None));
    let entries = StructArray::new(entry_fields, vec![keys, val_struct], None);
    let offsets = OffsetBuffer::new(vec![0_i32, 2, 3].into());
    let map_arr = MapArray::new(
        Arc::new(Field::new("entries", entries.data_type().clone(), false)),
        offsets,
        entries,
        None,
        false,
    );
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(map_arr)]).unwrap();
    let bytes = write_batch(&batch, None);

    // Leaf 0 = map keys, Leaf 1 = value.a, Leaf 2 = value.b (pruned out).
    let builder = ParquetRecordBatchReaderBuilder::try_new(bytes)
        .unwrap()
        .with_projection(&Projection::leaves([0, 1]))
        .unwrap();
    assert_eq!(builder.plan().leaf_columns(), &[0, 1]);

    let DataType::Map(entries_f, _) = builder.arrow_schema().field(0).data_type() else {
        panic!("expected Map type");
    };
    let DataType::Struct(kv_fields) = entries_f.data_type() else {
        panic!("expected Map entries Struct");
    };
    let DataType::Struct(pruned_val_fields) = kv_fields[1].data_type() else {
        panic!("expected Map value Struct");
    };
    assert_eq!(pruned_val_fields.len(), 1);
    assert_eq!(pruned_val_fields[0].name(), "a");

    let batches: Vec<RecordBatch> = builder.build().unwrap().collect::<Result<_, _>>().unwrap();
    let out = concat_batches(&batches);
    assert_eq!(out.num_rows(), 2);
    let out_map = out.column(0).as_map();
    let out_val_struct = out_map.values().as_struct();
    assert_eq!(out_val_struct.num_columns(), 1);
    let out_a = out_val_struct
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    assert_eq!(out_a.values(), &[10, 20, 30]);
}
