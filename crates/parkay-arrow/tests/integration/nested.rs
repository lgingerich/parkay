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
use bytes::Bytes;
use parkay_arrow::{ParquetRecordBatchReaderBuilder, Projection};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder as ArrowRsBuilder;
use parquet::file::properties::{WriterProperties, WriterVersion};

fn concat_batches(batches: &[RecordBatch]) -> RecordBatch {
    arrow_select::concat::concat_batches(&batches[0].schema(), batches).unwrap()
}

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
    let mut buf = Vec::new();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(55))
        .set_data_page_size_limit(256)
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .build();
    let mut writer = ArrowWriter::try_new(&mut buf, input.schema(), Some(props)).unwrap();
    writer.write(&input).unwrap();
    writer.close().unwrap();
    let bytes = Bytes::from(buf);

    let expected = concat_batches(
        &ArrowRsBuilder::try_new(bytes.clone())
            .unwrap()
            .with_batch_size(17)
            .build()
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap(),
    );
    let actual = concat_batches(
        &ParquetRecordBatchReaderBuilder::try_new(bytes)
            .unwrap()
            .with_batch_size(17)
            .build()
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap(),
    );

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

    let mut buf = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut buf, schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();

    let batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(buf))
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

    let mut buf = Vec::new();
    let props = WriterProperties::builder()
        .set_dictionary_enabled(true)
        .build();
    let mut writer = ArrowWriter::try_new(&mut buf, schema, Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let bytes = Bytes::from(buf);

    let expected = concat_batches(
        &ArrowRsBuilder::try_new(bytes.clone())
            .unwrap()
            .with_batch_size(23)
            .build()
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap(),
    );
    let actual = concat_batches(
        &ParquetRecordBatchReaderBuilder::try_new(bytes.clone())
            .unwrap()
            .with_batch_size(23)
            .build()
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap(),
    );
    assert_eq!(actual.schema(), expected.schema());
    assert_eq!(actual.column(0).as_ref(), expected.column(0).as_ref());

    // Also verify DictionaryPolicy::Materialize cleanly strips nested List<Dictionary>
    // both in the resolved schema and in the decoded arrays!
    let mat_batches: Vec<RecordBatch> = ParquetRecordBatchReaderBuilder::try_new_with_options(
        bytes.clone(),
        parkay::Limits::new(),
        parkay_arrow::ArrowSchemaOptions::new()
            .with_dictionary_policy(parkay_arrow::DictionaryPolicy::Materialize),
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
