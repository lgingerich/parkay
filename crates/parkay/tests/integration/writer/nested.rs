//! Step 11d integration tests: nested and repeated Dremel columns (`Struct`, `List`,
//! `List<List>`, `Map`), record-aligned V1/V2 pages (including giant single records),
//! masked null-slot isolation, `SizeStatistics`, and `ColumnIndex` level histograms.

use bytes::Bytes;
use parkay::Limits;
use parkay::errors::WriteError;
use parkay::index::{ColumnIndex, OffsetIndex};
use parkay::read::metadata::{ChunkFacts, ChunkSlot, Columns, Request};
use parkay::schema::{GroupSpec, LeafSpec, SchemaBuilder};
use parkay::types::{LogicalType, PhysicalType, Repetition};
use parkay::write::{
    ColumnInput, CompatibilityProfile, DictionaryKeyWidth, DictionaryValuesInput, PageVersion,
    ValidityInput, ValuesInput, WriterOptions,
};
use parquet::column::reader::ColumnReader as ArrowColReader;
use parquet::data_type::ByteArray;
use parquet::file::reader::{FileReader, SerializedFileReader};

use super::{open_parkay, write_file};

fn pack_byte_array32(items: &[&[u8]]) -> (Vec<u8>, Vec<u8>) {
    let mut values = Vec::new();
    let mut offsets = Vec::with_capacity((items.len() + 1) * 4);
    offsets.extend_from_slice(&0_i32.to_le_bytes());
    for item in items {
        values.extend_from_slice(item);
        offsets.extend_from_slice(&(values.len() as u32).cast_signed().to_le_bytes());
    }
    (values, offsets)
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end nested Struct, List, List<List>, and Map oracle with SizeStatistics"
)]
fn nested_struct_list_list_of_list_and_map_roundtrip_arrow_rs() {
    let schema = SchemaBuilder::new("nested")
        // Col 0: OPTIONAL struct { OPTIONAL x: INT32 } -> def_max=2, rep_max=0
        .add_group(GroupSpec::new("s", Repetition::Optional), |s| {
            s.add_leaf(LeafSpec::new(
                "x",
                PhysicalType::Int32,
                Repetition::Optional,
            ));
        })
        // Col 1: OPTIONAL list<OPTIONAL string> -> def_max=3, rep_max=1
        .add_list("tags", Repetition::Optional, |el| {
            el.add_leaf(
                LeafSpec::new("element", PhysicalType::ByteArray, Repetition::Optional)
                    .with_logical_type(LogicalType::String),
            );
        })
        // Col 2: OPTIONAL list<OPTIONAL list<OPTIONAL int32>> -> def_max=5, rep_max=2
        .add_group(
            GroupSpec::new("matrix", Repetition::Optional).with_logical_type(LogicalType::List),
            |outer| {
                outer.add_group(GroupSpec::new("list", Repetition::Repeated), |outer_el| {
                    outer_el.add_group(
                        GroupSpec::new("element", Repetition::Optional)
                            .with_logical_type(LogicalType::List),
                        |inner| {
                            inner.add_group(
                                GroupSpec::new("list", Repetition::Repeated),
                                |inner_el| {
                                    inner_el.add_leaf(LeafSpec::new(
                                        "element",
                                        PhysicalType::Int32,
                                        Repetition::Optional,
                                    ));
                                },
                            );
                        },
                    );
                });
            },
        )
        // Cols 3 & 4: OPTIONAL map<REQUIRED string, OPTIONAL int64>
        // key: def_max=2, rep_max=1; value: def_max=3, rep_max=1
        .add_map(
            "attrs",
            Repetition::Optional,
            LeafSpec::new("key", PhysicalType::ByteArray, Repetition::Required)
                .with_logical_type(LogicalType::String),
            Some(|kv: &mut parkay::schema::GroupBuilder<'_>| {
                kv.add_leaf(LeafSpec::new(
                    "value",
                    PhysicalType::Int64,
                    Repetition::Optional,
                ));
            }),
        )
        .build()
        .unwrap();

    // 6 top-level rows.
    // Col 0 (`s.x`): [null struct, {x: null}, {x: 10}, null struct, {x: 20}, {x: 30}]
    // Include garbage values at masked null slots (indices 0, 1, 3) to verify they are ignored!
    let c0_defs = [0_u8, 1, 2, 0, 2, 2];
    let c0_vals: Vec<u8> = [999_999_i32, -888_888, 10, 777_777, 20, 30]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();

    // Col 1 (`tags`): [null, [], [null], ["a", "b"], ["c", null, "d"], []]
    // Slot count (def >= 2) = 5: [GARBAGE_INVALID_UTF8, "a", "b", "c", GARBAGE_INVALID_UTF8, "d"]?
    // Count carefully:
    // row 0: (r=0, d=0) null list -> 0 slots
    // row 1: (r=0, d=1) [] -> 0 slots
    // row 2: (r=0, d=2) [null] -> 1 masked slot (slot 0: invalid UTF-8 garbage must NOT fail!)
    // row 3: (r=0, d=3) "a", (r=1, d=3) "b" -> slots 1, 2
    // row 4: (r=0, d=3) "c", (r=1, d=2) null, (r=1, d=3) "d" -> slots 3, 4(masked), 5
    // row 5: (r=0, d=1) [] -> 0 slots
    let c1_reps = [0_u8, 0, 0, 0, 1, 0, 1, 1, 0];
    let c1_defs = [0_u8, 1, 2, 3, 3, 3, 2, 3, 1];
    let invalid_utf8: &[u8] = &[0xFF, 0xFE, 0x80];
    let (c1_vals, c1_offs) =
        pack_byte_array32(&[invalid_utf8, b"a", b"b", b"c", invalid_utf8, b"d"]);

    // Col 2 (`matrix`): [null, [], [null], [[]], [[null]], [[1, 2], []]]
    let c2_reps = [0_u8, 0, 0, 0, 0, 0, 2, 1];
    let c2_defs = [0_u8, 1, 2, 3, 4, 5, 5, 3];
    // Slots (def >= 4): [masked_null, 1, 2]
    let c2_vals: Vec<u8> = [-999_i32, 1, 2]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();

    // Cols 3 & 4 (`attrs` map): [null, {}, {"k1": 100, "k2": null}, {"k3": 300}, {}, {"k4": 400}]
    let map_reps = [0_u8, 0, 0, 1, 0, 0, 0];
    let map_key_defs = [0_u8, 1, 2, 2, 2, 1, 2];
    let map_val_defs = [0_u8, 1, 3, 2, 3, 1, 3];
    let (map_key_vals, map_key_offs) = pack_byte_array32(&[b"k1", b"k2", b"k3", b"k4"]);
    let map_val_bytes: Vec<u8> = [100_i64, -777_777, 300, 400]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();

    let inputs = [
        ColumnInput::nested(
            ValuesInput::Fixed {
                values: &c0_vals,
                value_size: 4,
            },
            &c0_defs,
            None,
            6,
        ),
        ColumnInput::nested(
            ValuesInput::ByteArray32 {
                values: &c1_vals,
                offsets: &c1_offs,
            },
            &c1_defs,
            Some(&c1_reps),
            6,
        ),
        ColumnInput::nested(
            ValuesInput::Fixed {
                values: &c2_vals,
                value_size: 4,
            },
            &c2_defs,
            Some(&c2_reps),
            6,
        ),
        ColumnInput::nested(
            ValuesInput::ByteArray32 {
                values: &map_key_vals,
                offsets: &map_key_offs,
            },
            &map_key_defs,
            Some(&map_reps),
            6,
        ),
        ColumnInput::nested(
            ValuesInput::Fixed {
                values: &map_val_bytes,
                value_size: 8,
            },
            &map_val_defs,
            Some(&map_reps),
            6,
        ),
    ];

    for page_version in [PageVersion::V1, PageVersion::V2] {
        let options = WriterOptions::from_profile(CompatibilityProfile::Modern)
            .with_page_version(page_version)
            .with_data_page_row_count_limit(2);
        let bytes = write_file(&schema, &options, &[(&inputs, 6)]).unwrap();

        // 1. Verify exact (values, def_levels, rep_levels) with `arrow-rs`!
        let arrow_reader = SerializedFileReader::new(Bytes::copy_from_slice(&bytes)).unwrap();
        let rg = arrow_reader.get_row_group(0).unwrap();

        // Col 0 (`s.x`)
        let ArrowColReader::Int32ColumnReader(mut r0) = rg.get_column_reader(0).unwrap() else {
            panic!("expected i32");
        };
        let (mut v0, mut d0) = (Vec::new(), Vec::new());
        r0.read_records(6, Some(&mut d0), None, &mut v0).unwrap();
        assert_eq!(d0, vec![0, 1, 2, 0, 2, 2]);
        assert_eq!(v0, vec![10, 20, 30]);

        // Col 1 (`tags`)
        let ArrowColReader::ByteArrayColumnReader(mut r1) = rg.get_column_reader(1).unwrap() else {
            panic!("expected byte array");
        };
        let (mut v1, mut d1, mut rep1): (Vec<ByteArray>, Vec<i16>, Vec<i16>) =
            (Vec::new(), Vec::new(), Vec::new());
        r1.read_records(6, Some(&mut d1), Some(&mut rep1), &mut v1)
            .unwrap();
        assert_eq!(rep1, vec![0, 0, 0, 0, 1, 0, 1, 1, 0]);
        assert_eq!(d1, vec![0, 1, 2, 3, 3, 3, 2, 3, 1]);
        let strs1: Vec<&[u8]> = v1.iter().map(ByteArray::data).collect();
        assert_eq!(strs1, vec![b"a", b"b", b"c", b"d"]);

        // Col 2 (`matrix`)
        let ArrowColReader::Int32ColumnReader(mut r2) = rg.get_column_reader(2).unwrap() else {
            panic!("expected i32");
        };
        let (mut v2, mut d2, mut rep2) = (Vec::new(), Vec::new(), Vec::new());
        r2.read_records(6, Some(&mut d2), Some(&mut rep2), &mut v2)
            .unwrap();
        assert_eq!(rep2, vec![0, 0, 0, 0, 0, 0, 2, 1]);
        assert_eq!(d2, vec![0, 1, 2, 3, 4, 5, 5, 3]);
        assert_eq!(v2, vec![1, 2]);

        // Col 4 (`attrs.value`)
        let ArrowColReader::Int64ColumnReader(mut r4) = rg.get_column_reader(4).unwrap() else {
            panic!("expected i64");
        };
        let (mut v4, mut d4, mut rep4) = (Vec::new(), Vec::new(), Vec::new());
        r4.read_records(6, Some(&mut d4), Some(&mut rep4), &mut v4)
            .unwrap();
        assert_eq!(rep4, vec![0, 0, 0, 1, 0, 0, 0]);
        assert_eq!(d4, vec![0, 1, 3, 2, 3, 1, 3]);
        assert_eq!(v4, vec![100, 300, 400]);

        // 2. Verify `SizeStatistics`, `OffsetIndex`, and `ColumnIndex` level histograms via Parkay!
        let (meta, _) = open_parkay(&bytes);
        let mut facts = ChunkFacts::new();
        meta.extract(
            &Request::new(Columns::All, 0..1)
                .with_size_statistics()
                .with_page_index_locations(),
            &mut facts,
        )
        .unwrap();

        // Col 1 (`tags`, BYTE_ARRAY): unencoded_byte_array_data_bytes = 4 ("a"+"b"+"c"+"d"),
        // rep_hist = [6, 3], def_hist = [1, 2, 2, 4].
        let s1 = ChunkSlot {
            row_group: 0,
            column: 1,
        };
        let ss1 = facts.size_statistics(s1).unwrap();
        assert_eq!(ss1.unencoded_byte_array_data_bytes(), Some(4));
        assert_eq!(
            ss1.repetition_level_histogram(&facts),
            Some([6, 3].as_slice())
        );
        assert_eq!(
            ss1.definition_level_histogram(&facts),
            Some([1, 2, 2, 4].as_slice())
        );

        // Col 2 (`matrix`): 3 record-aligned pages (rows 0..2, 2..4, 4..6).
        let s2 = ChunkSlot {
            row_group: 0,
            column: 2,
        };
        let ss2 = facts.size_statistics(s2).unwrap();
        assert_eq!(
            ss2.repetition_level_histogram(&facts),
            Some([6, 1, 1].as_slice())
        );
        assert_eq!(
            ss2.definition_level_histogram(&facts),
            Some([1, 1, 1, 2, 1, 2].as_slice())
        );
        let pi2 = facts.page_index_locations(s2).unwrap();
        let oi_r = pi2.offset_index().unwrap();
        let ci_r = pi2.column_index().unwrap();
        let mut oi = OffsetIndex::new();
        let mut ci = ColumnIndex::new();
        oi.decode(
            &bytes[oi_r.offset() as usize..(oi_r.offset() + u64::from(oi_r.size())) as usize],
            6,
            &Limits::new(),
        )
        .unwrap();
        ci.decode(
            &bytes[ci_r.offset() as usize..(ci_r.offset() + u64::from(ci_r.size())) as usize],
            &Limits::new(),
        )
        .unwrap();
        assert_eq!(oi.page_count(), 3);
        assert_eq!(oi.locations()[0].first_row_index(), 0);
        assert_eq!(oi.locations()[1].first_row_index(), 2);
        assert_eq!(oi.locations()[2].first_row_index(), 4);
        assert_eq!(ci.repetition_level_histogram(2), Some([2, 1, 1].as_slice()));
        assert_eq!(
            ci.definition_level_histogram(2),
            Some([0, 0, 0, 1, 1, 2].as_slice())
        );
    }
}

#[test]
fn giant_single_record_succeeds_without_mid_record_page_split() {
    let schema = SchemaBuilder::new("giant")
        .add_list("items", Repetition::Optional, |el| {
            el.add_leaf(LeafSpec::new(
                "element",
                PhysicalType::Int64,
                Repetition::Required,
            ));
        })
        .build()
        .unwrap();

    // Row 0: 1 element; Row 1: GIANT 25,000-element list (exceeds data_page_row_count_limit=100
    // AND data_page_size_target=4096 AND dict soft cap!); Row 2: 2 elements.
    let giant_len = 25_000_usize;
    let total_entries = 1 + giant_len + 2;
    let mut reps = Vec::with_capacity(total_entries);
    let mut defs = vec![2_u8; total_entries];
    let mut vals = Vec::with_capacity(total_entries * 8);

    reps.push(0);
    vals.extend_from_slice(&100_i64.to_le_bytes());

    for i in 0..giant_len as u32 {
        reps.push(u8::from(i > 0));
        vals.extend_from_slice(&i64::from(i).to_le_bytes());
    }

    reps.push(0);
    vals.extend_from_slice(&999_001_i64.to_le_bytes());
    reps.push(1);
    vals.extend_from_slice(&999_002_i64.to_le_bytes());
    defs[total_entries - 1] = 2;

    let input = ColumnInput::nested(
        ValuesInput::Fixed {
            values: &vals,
            value_size: 8,
        },
        &defs,
        Some(&reps),
        3,
    );

    for page_version in [PageVersion::V1, PageVersion::V2] {
        let options = WriterOptions::from_profile(CompatibilityProfile::Modern)
            .with_page_version(page_version)
            .with_data_page_row_count_limit(1)
            .with_data_page_size_target(4096)
            .with_dictionary_page_size_limit(2048);
        let bytes = write_file(&schema, &options, &[(&[input], 3)]).unwrap();

        let arrow_reader = SerializedFileReader::new(Bytes::copy_from_slice(&bytes)).unwrap();
        let rg = arrow_reader.get_row_group(0).unwrap();
        let ArrowColReader::Int64ColumnReader(mut reader) = rg.get_column_reader(0).unwrap() else {
            panic!("expected i64");
        };
        let (mut out_vals, mut out_defs, mut out_reps) = (Vec::new(), Vec::new(), Vec::new());
        let (records, _, _) = reader
            .read_records(3, Some(&mut out_defs), Some(&mut out_reps), &mut out_vals)
            .unwrap();
        assert_eq!(records, 3);
        assert_eq!(out_vals.len(), total_entries);
        assert_eq!(out_vals[0], 100);
        assert_eq!(out_vals[1], 0);
        assert_eq!(out_vals[giant_len], i64::try_from(giant_len - 1).unwrap());
        assert_eq!(out_vals[giant_len + 1], 999_001);
        assert_eq!(out_vals[giant_len + 2], 999_002);

        // Verify OffsetIndex has 3 clean record-aligned pages starting at rows 0, 1, 2!
        let (meta, _) = open_parkay(&bytes);
        let mut facts = ChunkFacts::new();
        meta.extract(
            &Request::new(Columns::All, 0..1).with_page_index_locations(),
            &mut facts,
        )
        .unwrap();
        let oi_r = facts
            .page_index_locations(ChunkSlot {
                row_group: 0,
                column: 0,
            })
            .unwrap()
            .offset_index()
            .unwrap();
        let mut oi = OffsetIndex::new();
        oi.decode(
            &bytes[oi_r.offset() as usize..(oi_r.offset() + u64::from(oi_r.size())) as usize],
            3,
            &Limits::new(),
        )
        .unwrap();
        assert_eq!(oi.page_count(), 3);
        assert_eq!(oi.locations()[0].first_row_index(), 0);
        assert_eq!(oi.locations()[1].first_row_index(), 1);
        assert_eq!(oi.locations()[2].first_row_index(), 2);
    }
}

#[test]
fn nested_dictionary_with_null_dict_entry_folds_to_def_minus_one() {
    let schema = SchemaBuilder::new("nested_dict")
        .add_list("items", Repetition::Optional, |el| {
            el.add_leaf(LeafSpec::new(
                "element",
                PhysicalType::Int32,
                Repetition::Optional,
            ));
        })
        .build()
        .unwrap();

    // Dict values: [10, NULL, 30]
    let dict_raw: Vec<u8> = [10_i32, 0, 30]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let dict_val_buf = [0b0000_0101_u8]; // slots 0 and 2 valid, slot 1 null
    let dict_values_input = ValuesInput::Fixed {
        values: &dict_raw,
        value_size: 4,
    };
    let dict = DictionaryValuesInput::new(
        &dict_values_input,
        ValidityInput::Bitmap(parkay::write::BitSlice::new(&dict_val_buf, 0, 3).unwrap()),
        3,
    );

    // 2 rows: [key=0 (10), key=1 (NULL in dict -> def becomes 2!)], [key=2 (30)]
    let keys = [0_u8, 1, 2];
    let reps = [0_u8, 1, 0];
    let defs = [3_u8, 3, 3];
    let input = ColumnInput::nested(
        ValuesInput::Dictionary {
            keys: &keys,
            key_width: DictionaryKeyWidth::U8,
            dictionary: dict,
        },
        &defs,
        Some(&reps),
        2,
    );

    let bytes = write_file(
        &schema,
        &WriterOptions::from_profile(CompatibilityProfile::Modern),
        &[(&[input], 2)],
    )
    .unwrap();
    let arrow_reader = SerializedFileReader::new(Bytes::copy_from_slice(&bytes)).unwrap();
    let rg = arrow_reader.get_row_group(0).unwrap();
    let ArrowColReader::Int32ColumnReader(mut reader) = rg.get_column_reader(0).unwrap() else {
        panic!("expected i32");
    };
    let (mut vals, mut out_defs, mut out_reps) = (Vec::new(), Vec::new(), Vec::new());
    reader
        .read_records(2, Some(&mut out_defs), Some(&mut out_reps), &mut vals)
        .unwrap();
    assert_eq!(out_reps, vec![0, 1, 0]);
    assert_eq!(out_defs, vec![3, 2, 3]);
    assert_eq!(vals, vec![10, 30]);
}

#[test]
fn invalid_dremel_levels_return_typed_error() {
    let schema = SchemaBuilder::new("bad_levels")
        .add_list("items", Repetition::Optional, |el| {
            el.add_leaf(LeafSpec::new(
                "element",
                PhysicalType::Int32,
                Repetition::Optional,
            ));
        })
        .build()
        .unwrap();

    // Illegal: rep=1 after null list (def=0 < leaf_slot_def_min=2).
    let vals = 42_i32.to_le_bytes();
    let bad_input = ColumnInput::nested(
        ValuesInput::Fixed {
            values: &vals,
            value_size: 4,
        },
        &[0, 3],
        Some(&[0, 1]),
        1,
    );
    let err = write_file(&schema, &WriterOptions::new(), &[(&[bad_input], 1)]).unwrap_err();
    assert!(matches!(err, WriteError::InvalidLevels { .. }));
}
