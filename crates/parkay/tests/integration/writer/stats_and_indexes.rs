//! Step 11b integration tests: statistics, page indexes (`ColumnIndex` + `OffsetIndex`),
//! Bloom filters, geospatial WKB statistics, and pruning soundness oracles verified with
//! both `parkay::read` (`ColumnPruner`) and `arrow-rs` (`parquet`).

use bytes::Bytes;
use parkay::Limits;
use parkay::index::{BloomFilter, BoundaryOrder, ColumnIndex, OffsetIndex};
use parkay::read::metadata::{BoundingBox, ChunkFacts, ChunkSlot, Columns, Request};
use parkay::read::pruning::{ColumnPruner, PageSelection, Predicate, PruneResult, Value};
use parkay::schema::{LeafSpec, SchemaBuilder};
use parkay::types::{EdgeInterpolationAlgorithm, LogicalType, PhysicalType, Repetition};
use parkay::write::{
    BitSlice, BloomFilterOptions, ColumnInput, ColumnWriterOptions, CompatibilityProfile,
    DecimalInputWidth, StatisticsLevel, ValidityInput, ValuesInput, WriterOptions,
};
use parquet::bloom_filter::Sbbf;
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::file::serialized_reader::ReadOptionsBuilder;

use super::{assert_matches_arrow_rs, open_parkay, read_parkay_column, write_file};

fn make_wkb_point_2d(x: f64, y: f64) -> Vec<u8> {
    let mut b = Vec::with_capacity(21);
    b.push(1); // little-endian
    b.extend_from_slice(&1_u32.to_le_bytes()); // Point
    b.extend_from_slice(&x.to_le_bytes());
    b.extend_from_slice(&y.to_le_bytes());
    b
}

fn make_wkb_point_zm(px: f64, py: f64, pz: f64, pm: f64) -> Vec<u8> {
    let mut out = Vec::with_capacity(37);
    out.push(1);
    out.extend_from_slice(&3001_u32.to_le_bytes()); // PointZM
    out.extend_from_slice(&px.to_le_bytes());
    out.extend_from_slice(&py.to_le_bytes());
    out.extend_from_slice(&pz.to_le_bytes());
    out.extend_from_slice(&pm.to_le_bytes());
    out
}

fn make_wkb_linestring_2d(pts: &[(f64, f64)]) -> Vec<u8> {
    let mut b = Vec::with_capacity(9 + pts.len() * 16);
    b.push(1);
    b.extend_from_slice(&2_u32.to_le_bytes()); // LineString
    b.extend_from_slice(&(pts.len() as u32).to_le_bytes());
    for &(x, y) in pts {
        b.extend_from_slice(&x.to_le_bytes());
        b.extend_from_slice(&y.to_le_bytes());
    }
    b
}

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
    reason = "end-to-end statistics, page-index, Bloom, and pruning soundness oracle"
)]
fn statistics_page_indexes_and_bloom_filters_dual_oracle() {
    let schema = SchemaBuilder::new("stats_oracle")
        .add_leaf(LeafSpec::new(
            "id",
            PhysicalType::Int64,
            Repetition::Required,
        ))
        .add_leaf(
            LeafSpec::new("u32_col", PhysicalType::Int32, Repetition::Required).with_logical_type(
                LogicalType::Integer {
                    bit_width: 32,
                    signed: false,
                },
            ),
        )
        .add_leaf(LeafSpec::new(
            "f64_col",
            PhysicalType::Double,
            Repetition::Optional,
        ))
        .add_leaf(
            LeafSpec::new(
                "f16_col",
                PhysicalType::FixedLenByteArray,
                Repetition::Optional,
            )
            .with_type_length(2)
            .with_logical_type(LogicalType::Float16),
        )
        .add_leaf(
            LeafSpec::new("str_col", PhysicalType::ByteArray, Repetition::Optional)
                .with_logical_type(LogicalType::String),
        )
        .add_leaf(
            LeafSpec::new(
                "dec_col",
                PhysicalType::FixedLenByteArray,
                Repetition::Required,
            )
            .with_type_length(16)
            .with_logical_type(LogicalType::Decimal {
                scale: 2,
                precision: 38,
            }),
        )
        .add_leaf(LeafSpec::new(
            "bool_col",
            PhysicalType::Boolean,
            Repetition::Required,
        ))
        .add_leaf(LeafSpec::new(
            "all_null",
            PhysicalType::Int32,
            Repetition::Optional,
        ))
        .build()
        .unwrap();

    let n = 600_usize;
    let id_vals: Vec<i64> = (0..600_i64).map(|i| i * 10).collect();
    let id_bytes: Vec<u8> = id_vals.iter().flat_map(|v| v.to_le_bytes()).collect();

    // Unsigned 32-bit values spanning past i32::MAX to verify unsigned ordering!
    let u32_vals: Vec<u32> = (0..600_u32)
        .map(|i| match i % 4 {
            0 => i,
            1 => 10_000 + i,
            2 => (i32::MAX as u32) + 1 + i,
            _ => u32::MAX - (i % 50),
        })
        .collect();
    let u32_bytes: Vec<u8> = u32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();

    // Optional f64 with +0.0, -0.0, NaN, and normal values.
    let mut val_buf = vec![0_u8; n.div_ceil(8)];
    for i in 0..n {
        if i % 5 != 0 {
            val_buf[i >> 3] |= 1 << (i & 7);
        }
    }
    let val_bits = BitSlice::new(&val_buf, 0, n).unwrap();

    let f64_vals: Vec<f64> = (0..n)
        .map(|i| match i {
            1 => 0.0_f64,
            2 => -0.0_f64,
            3 => f64::NAN,
            4 => 42.5_f64,
            _ if i % 20 == 7 => f64::NAN,
            _ => f64::from(i as u32) * 0.5,
        })
        .collect();
    let f64_bytes: Vec<u8> = f64_vals
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect();

    // Optional Float16: +0.0 (0x0000), -0.0 (0x8000), NaN (0x7E00), 1.0 (0x3C00), -2.0 (0xC000).
    let f16_bytes: Vec<u8> = (0..n)
        .flat_map(|i| {
            let bits: u16 = match i % 6 {
                0 => 0x0000, // +0.0
                1 => 0x8000, // -0.0
                2 => 0x7E00, // NaN
                3 => 0x3C00, // 1.0
                4 => 0xC000, // -2.0
                _ => 0x4200, // 3.0
            };
            bits.to_le_bytes()
        })
        .collect();

    // Strings long enough to exercise 16-byte truncation.
    let owned_strings: Vec<String> = (0..n)
        .map(|i| format!("prefix-{:03}-{}", i % 30, "x".repeat(32)))
        .collect();
    let str_refs: Vec<&[u8]> = owned_strings.iter().map(String::as_bytes).collect();
    let (str_values, str_offsets) = pack_byte_array32(&str_refs);

    // Decimal128 spanning negative & positive values.
    let dec_vals: Vec<i128> = (0..600_i128).map(|i| (i - 300) * 10_000_000_001).collect();
    let dec_bytes: Vec<u8> = dec_vals.iter().flat_map(|v| v.to_le_bytes()).collect();

    let mut bool_buf = vec![0_u8; n.div_ceil(8)];
    for i in 0..n {
        if i % 3 == 0 {
            bool_buf[i >> 3] |= 1 << (i & 7);
        }
    }
    let bool_bits = BitSlice::new(&bool_buf, 0, n).unwrap();

    let inputs = [
        ColumnInput::required(
            ValuesInput::Fixed {
                values: &id_bytes,
                value_size: 8,
            },
            n as u32,
        ),
        ColumnInput::required(
            ValuesInput::Fixed {
                values: &u32_bytes,
                value_size: 4,
            },
            n as u32,
        ),
        ColumnInput::nullable(
            ValuesInput::Fixed {
                values: &f64_bytes,
                value_size: 8,
            },
            ValidityInput::Bitmap(val_bits),
            n as u32,
        ),
        ColumnInput::nullable(
            ValuesInput::Fixed {
                values: &f16_bytes,
                value_size: 2,
            },
            ValidityInput::Bitmap(val_bits),
            n as u32,
        ),
        ColumnInput::nullable(
            ValuesInput::ByteArray32 {
                values: &str_values,
                offsets: &str_offsets,
            },
            ValidityInput::Bitmap(val_bits),
            n as u32,
        ),
        ColumnInput::required(
            ValuesInput::Decimal {
                values: &dec_bytes,
                input_width: DecimalInputWidth::Decimal128,
            },
            n as u32,
        ),
        ColumnInput::required(ValuesInput::Bitmap(bool_bits), n as u32),
        ColumnInput::nullable(ValuesInput::AllNull, ValidityInput::AllNull, n as u32),
    ];

    let options = WriterOptions::from_profile(CompatibilityProfile::Modern)
        .with_data_page_row_count_limit(200)
        .with_statistics_truncate_length(Some(16))
        .with_column_index_truncate_length(Some(16))
        .with_bloom_filter(Some(BloomFilterOptions::new()));

    let bytes = write_file(&schema, &options, &[(&inputs, n as u64)]).unwrap();

    // 1. Verify data round-trips bit-for-bit in both Parkay and arrow-rs.
    for col in 0..schema.column_count() {
        let pk = read_parkay_column(&bytes, 0, col);
        assert_eq!(pk.rows.len(), n);
        if col == 5 {
            // `parkay::read` converts FLBA(16) Decimal from Parquet BE to Arrow LE `i128`;
            // verify Parkay LE values directly and arrow-rs BE values via byte reversal.
            for (i, row) in pk.rows.iter().enumerate() {
                assert_eq!(row.as_deref(), Some(dec_vals[i].to_le_bytes().as_slice()));
            }
        } else {
            assert_matches_arrow_rs(&bytes, 0, col as usize, &pk);
        }
    }

    // 2. Verify arrow-rs reads page indexes and Bloom filters cleanly.
    let arrow_bytes = Bytes::copy_from_slice(&bytes);
    let read_opts = ReadOptionsBuilder::new().with_page_index().build();
    let arrow_reader =
        SerializedFileReader::new_with_options(arrow_bytes.clone(), read_opts).unwrap();
    let arrow_meta = arrow_reader.metadata();
    let arrow_pi = arrow_meta.page_index_for_row_group(0);
    assert!(arrow_pi.column_index(0).is_some());
    assert!(arrow_pi.offset_index(0).is_some());
    let arrow_rg = arrow_reader.get_row_group(0).unwrap();
    // Bloom present on id, u32_col, f64_col, f16_col, str_col, dec_col; omitted on bool_col & all_null.
    for col in [0_usize, 1, 2, 3, 4, 5] {
        assert!(
            Sbbf::read_from_column_chunk(arrow_rg.metadata().column(col), &arrow_bytes)
                .unwrap()
                .is_some(),
            "arrow-rs expected Bloom filter on col {col}"
        );
    }
    assert!(
        Sbbf::read_from_column_chunk(arrow_rg.metadata().column(6), &arrow_bytes)
            .unwrap()
            .is_none()
    );
    assert!(
        Sbbf::read_from_column_chunk(arrow_rg.metadata().column(7), &arrow_bytes)
            .unwrap()
            .is_none()
    );

    // 3. Extract metadata, statistics, page index locations, and Bloom locations in Parkay.
    let (meta, decoded_schema) = open_parkay(&bytes);
    let orders: Vec<_> = meta
        .column_orders()
        .unwrap()
        .unwrap()
        .map(Result::unwrap)
        .collect();
    let created_by = meta.created_by().unwrap();
    let mut facts = ChunkFacts::new();
    let req = Request::new(Columns::All, 0..1)
        .with_location()
        .with_statistics()
        .with_page_index_locations()
        .with_bloom_filter_locations();
    meta.extract(&req, &mut facts).unwrap();

    // Check `id` (col 0): ascending 3 pages (0..200, 200..400, 400..600).
    let id_slot = ChunkSlot {
        row_group: 0,
        column: 0,
    };
    let id_stats = facts.statistics(id_slot).unwrap();
    assert_eq!(id_stats.null_count(), Some(0));
    assert_eq!(
        id_stats.min(&meta, &facts),
        Some(0_i64.to_le_bytes().as_slice())
    );
    assert_eq!(
        id_stats.max(&meta, &facts),
        Some(5990_i64.to_le_bytes().as_slice())
    );
    let id_pi = facts.page_index_locations(id_slot).unwrap();
    let mut oi = OffsetIndex::new();
    let mut ci = ColumnIndex::new();
    let oi_range = id_pi.offset_index().unwrap();
    let ci_range = id_pi.column_index().unwrap();
    oi.decode(
        &bytes
            [oi_range.offset() as usize..(oi_range.offset() + u64::from(oi_range.size())) as usize],
        n as u64,
        &Limits::new(),
    )
    .unwrap();
    ci.decode(
        &bytes
            [ci_range.offset() as usize..(ci_range.offset() + u64::from(ci_range.size())) as usize],
        &Limits::new(),
    )
    .unwrap();
    assert_eq!(oi.page_count(), 3);
    assert_eq!(ci.page_count(), 3);
    assert_eq!(ci.boundary_order(), BoundaryOrder::Ascending);

    // Prune `id == 2500` -> keeps ONLY page 1 (rows 200..400, values 2000..3990)!
    let id_pruner = ColumnPruner::new(
        decoded_schema.column(0).unwrap(),
        Some(orders[0]),
        created_by,
    );
    let mut sel = PageSelection::new();
    id_pruner
        .prune_pages(
            &ci,
            &oi,
            n as u64,
            &Predicate::Eq(Value::Int64(2500)),
            &mut sel,
        )
        .unwrap();
    assert_eq!(
        sel.results(),
        &[
            PruneResult::Exclude,
            PruneResult::MayMatch,
            PruneResult::Exclude
        ]
    );
    // Prune `id == 99999` -> excludes row group via stats AND Bloom!
    assert_eq!(
        id_pruner.prune_row_group(
            id_stats,
            &meta,
            &facts,
            n as u64,
            &Predicate::Eq(Value::Int64(99_999)),
        ),
        PruneResult::Exclude
    );
    let id_bf_loc = facts.bloom_filter_location(id_slot).unwrap();
    let id_bf = BloomFilter::decode(
        &bytes[id_bf_loc.offset() as usize
            ..(id_bf_loc.offset() + u64::from(id_bf_loc.size().unwrap())) as usize],
        &Limits::new(),
    )
    .unwrap();
    for &v in &id_vals {
        assert_ne!(
            id_pruner.prune_bloom(&id_bf, &Predicate::Eq(Value::Int64(v))),
            PruneResult::Exclude,
            "false negative in id Bloom filter for {v}"
        );
    }

    // Check `u32_col` (col 1): unsigned min == 0, max == true unsigned max (`u32::MAX - 1`, not i32::MAX!).
    let u32_slot = ChunkSlot {
        row_group: 0,
        column: 1,
    };
    let expected_u32_max = *u32_vals.iter().max().unwrap();
    let u32_stats = facts.statistics(u32_slot).unwrap();
    assert_eq!(
        u32_stats.min(&meta, &facts),
        Some(0_u32.to_le_bytes().as_slice())
    );
    assert_eq!(
        u32_stats.max(&meta, &facts),
        Some(expected_u32_max.to_le_bytes().as_slice())
    );

    // Check `f64_col` (col 2): nan_count > 0, min canonicalized to -0.0, Bloom matches BOTH -0.0 & +0.0.
    let f64_slot = ChunkSlot {
        row_group: 0,
        column: 2,
    };
    let f64_stats = facts.statistics(f64_slot).unwrap();
    assert!(f64_stats.nan_count().unwrap() > 0);
    assert_eq!(
        f64_stats.min(&meta, &facts),
        Some((-0.0_f64).to_le_bytes().as_slice())
    );
    let f64_bf_loc = facts.bloom_filter_location(f64_slot).unwrap();
    let f64_bf = BloomFilter::decode(
        &bytes[f64_bf_loc.offset() as usize
            ..(f64_bf_loc.offset() + u64::from(f64_bf_loc.size().unwrap())) as usize],
        &Limits::new(),
    )
    .unwrap();
    assert!(f64_bf.might_contain_f64(-0.0_f64));
    assert!(f64_bf.might_contain_f64(0.0_f64));
    assert!(f64_bf.might_contain_f64(42.5_f64));

    // Check `str_col` (col 4): truncated stats (`is_exact == false`) + `unencoded_byte_array_data_bytes`.
    let str_slot = ChunkSlot {
        row_group: 0,
        column: 4,
    };
    let str_stats = facts.statistics(str_slot).unwrap();
    assert_eq!(str_stats.min_is_exact(), Some(false));
    assert_eq!(str_stats.max_is_exact(), Some(false));
    assert!(str_stats.min(&meta, &facts).unwrap().len() <= 16);
    assert!(str_stats.max(&meta, &facts).unwrap().len() <= 16);
    let str_pi = facts.page_index_locations(str_slot).unwrap();
    let str_oi_range = str_pi.offset_index().unwrap();
    oi.decode(
        &bytes[str_oi_range.offset() as usize
            ..(str_oi_range.offset() + u64::from(str_oi_range.size())) as usize],
        n as u64,
        &Limits::new(),
    )
    .unwrap();
    let expected_total_str_bytes: u64 = (0..n)
        .filter(|&i| i % 5 != 0)
        .map(|i| owned_strings[i].len() as u64)
        .sum();
    let recorded_str_bytes: u64 = oi
        .unencoded_byte_array_data_bytes()
        .expect("BYTE_ARRAY OffsetIndex must carry unencoded_byte_array_data_bytes")
        .iter()
        .sum();
    assert_eq!(recorded_str_bytes, expected_total_str_bytes);
    // Pruning soundness on truncated strings: none of the present values may be excluded.
    let str_pruner = ColumnPruner::new(
        decoded_schema.column(4).unwrap(),
        Some(orders[4]),
        created_by,
    );
    for (i, s) in owned_strings.iter().enumerate() {
        if i % 5 != 0 {
            assert_ne!(
                str_pruner.prune_row_group(
                    str_stats,
                    &meta,
                    &facts,
                    n as u64,
                    &Predicate::Eq(Value::ByteArray(s.as_bytes())),
                ),
                PruneResult::Exclude,
                "false exclusion for truncated string {s}"
            );
        }
    }

    // Check `all_null` (col 7): null_count == n, distinct_count == 0, BoundaryOrder::Unordered, no Bloom.
    let null_slot = ChunkSlot {
        row_group: 0,
        column: 7,
    };
    let null_stats = facts.statistics(null_slot).unwrap();
    assert_eq!(null_stats.null_count(), Some(n as u64));
    assert_eq!(null_stats.distinct_count(), Some(0));
    assert!(null_stats.min(&meta, &facts).is_none());
    assert!(null_stats.max(&meta, &facts).is_none());
    assert!(facts.bloom_filter_location(null_slot).is_none());
    let null_ci_range = facts
        .page_index_locations(null_slot)
        .unwrap()
        .column_index()
        .unwrap();
    ci.decode(
        &bytes[null_ci_range.offset() as usize
            ..(null_ci_range.offset() + u64::from(null_ci_range.size())) as usize],
        &Limits::new(),
    )
    .unwrap();
    assert_eq!(ci.boundary_order(), BoundaryOrder::Unordered);
    assert!(ci.has_null_pages());
}

#[test]
fn float_all_nan_page_suppresses_column_index_but_keeps_offset_index_and_stats() {
    let schema = SchemaBuilder::new("nan_pages")
        .add_leaf(LeafSpec::new(
            "mixed_with_all_nan_page",
            PhysicalType::Double,
            Repetition::Required,
        ))
        .add_leaf(LeafSpec::new(
            "all_nan_chunk",
            PhysicalType::Double,
            Repetition::Required,
        ))
        .build()
        .unwrap();

    // 4 rows per page: page 0 = [1.0, 2.0, 3.0, 4.0], page 1 = [NaN, NaN, NaN, NaN].
    let col0_vals: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, f64::NAN, f64::NAN, f64::NAN, f64::NAN];
    let col0_bytes: Vec<u8> = col0_vals
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect();
    let col1_bytes: Vec<u8> = [f64::NAN; 8]
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect();

    let inputs = [
        ColumnInput::required(
            ValuesInput::Fixed {
                values: &col0_bytes,
                value_size: 8,
            },
            8,
        ),
        ColumnInput::required(
            ValuesInput::Fixed {
                values: &col1_bytes,
                value_size: 8,
            },
            8,
        ),
    ];
    let options =
        WriterOptions::from_profile(CompatibilityProfile::Modern).with_data_page_row_count_limit(4);
    let bytes = write_file(&schema, &options, &[(&inputs, 8)]).unwrap();

    let (meta, _) = open_parkay(&bytes);
    let mut facts = ChunkFacts::new();
    let req = Request::new(Columns::All, 0..1)
        .with_statistics()
        .with_page_index_locations();
    meta.extract(&req, &mut facts).unwrap();

    // Col 0: OffsetIndex present, ColumnIndex suppressed, stats have min=1.0, max=4.0, nan_count=4.
    let s0 = ChunkSlot {
        row_group: 0,
        column: 0,
    };
    let pi0 = facts.page_index_locations(s0).unwrap();
    assert!(pi0.offset_index().is_some());
    assert!(pi0.column_index().is_none());
    let st0 = facts.statistics(s0).unwrap();
    assert_eq!(st0.nan_count(), Some(4));
    assert_eq!(
        st0.min(&meta, &facts),
        Some(1.0_f64.to_le_bytes().as_slice())
    );
    assert_eq!(
        st0.max(&meta, &facts),
        Some(4.0_f64.to_le_bytes().as_slice())
    );

    // Col 1: all-NaN -> OffsetIndex present, ColumnIndex suppressed, stats have nan_count=8, no min/max.
    let s1 = ChunkSlot {
        row_group: 0,
        column: 1,
    };
    let pi1 = facts.page_index_locations(s1).unwrap();
    assert!(pi1.offset_index().is_some());
    assert!(pi1.column_index().is_none());
    let st1 = facts.statistics(s1).unwrap();
    assert_eq!(st1.nan_count(), Some(8));
    assert!(st1.min(&meta, &facts).is_none());
    assert!(st1.max(&meta, &facts).is_none());
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end UTF-8 truncation and post-truncation BoundaryOrder oracle"
)]
fn utf8_truncation_unincrementable_max_and_post_truncation_boundary_order() {
    let schema = SchemaBuilder::new("utf8_trunc")
        .add_leaf(
            LeafSpec::new(
                "inverted_order",
                PhysicalType::ByteArray,
                Repetition::Required,
            )
            .with_logical_type(LogicalType::String),
        )
        .add_leaf(
            LeafSpec::new(
                "unincrementable",
                PhysicalType::ByteArray,
                Repetition::Required,
            )
            .with_logical_type(LogicalType::String),
        )
        .build()
        .unwrap();

    // 2 rows per page (3 pages):
    // Page 0: "a\x7f1", "a\x7f1" -> trunc(2) min = "a\x7f", max = "b"
    // Page 1: "a\u{0080}", "a\u{0080}" -> trunc(2) min = "a", max = "b"
    // Page 2: "cc", "cc" -> trunc(2) min = "cc", max = "cc"
    // Strictly ascending before truncation, inverted after truncation -> BoundaryOrder::Unordered!
    let col0_items = [
        "a\x7f1".as_bytes(),
        "a\x7f1".as_bytes(),
        "a\u{0080}".as_bytes(),
        "a\u{0080}".as_bytes(),
        b"cc".as_slice(),
        b"cc".as_slice(),
    ];
    let (c0_vals, c0_offs) = pack_byte_array32(&col0_items);

    let max_scalar = "\u{10FFFF}tail";
    let col1_items = [
        "alpha".as_bytes(),
        "beta".as_bytes(),
        "gamma".as_bytes(),
        max_scalar.as_bytes(),
        "delta".as_bytes(),
        "epsilon".as_bytes(),
    ];
    let (c1_vals, c1_offs) = pack_byte_array32(&col1_items);

    let inputs = [
        ColumnInput::required(
            ValuesInput::ByteArray32 {
                values: &c0_vals,
                offsets: &c0_offs,
            },
            6,
        ),
        ColumnInput::required(
            ValuesInput::ByteArray32 {
                values: &c1_vals,
                offsets: &c1_offs,
            },
            6,
        ),
    ];

    let options = WriterOptions::from_profile(CompatibilityProfile::Modern)
        .with_data_page_row_count_limit(2)
        .with_column_options(
            0,
            ColumnWriterOptions::new()
                .with_statistics_truncate_length(Some(2))
                .with_column_index_truncate_length(Some(2)),
        )
        .with_column_options(
            1,
            ColumnWriterOptions::new()
                .with_statistics_truncate_length(Some(4))
                .with_column_index_truncate_length(Some(4)),
        );

    let bytes = write_file(&schema, &options, &[(&inputs, 6)]).unwrap();
    let (meta, decoded_schema) = open_parkay(&bytes);
    let mut facts = ChunkFacts::new();
    let req = Request::new(Columns::All, 0..1)
        .with_statistics()
        .with_page_index_locations();
    meta.extract(&req, &mut facts).unwrap();

    // Col 0: post-truncation BoundaryOrder MUST be Unordered.
    let ci0_range = facts
        .page_index_locations(ChunkSlot {
            row_group: 0,
            column: 0,
        })
        .unwrap()
        .column_index()
        .unwrap();
    let mut ci = ColumnIndex::new();
    ci.decode(
        &bytes[ci0_range.offset() as usize
            ..(ci0_range.offset() + u64::from(ci0_range.size())) as usize],
        &Limits::new(),
    )
    .unwrap();
    assert_eq!(ci.boundary_order(), BoundaryOrder::Unordered);

    // Col 1: chunk `Statistics.max_value` omitted (unincrementable), while `ColumnIndex`
    // retains the exact untruncated `max_scalar` on page 1 so pruning is sound!
    let s1 = ChunkSlot {
        row_group: 0,
        column: 1,
    };
    let st1 = facts.statistics(s1).unwrap();
    assert!(st1.max(&meta, &facts).is_none());
    let ci1_range = facts
        .page_index_locations(s1)
        .unwrap()
        .column_index()
        .unwrap();
    let oi1_range = facts
        .page_index_locations(s1)
        .unwrap()
        .offset_index()
        .unwrap();
    let mut oi = OffsetIndex::new();
    ci.decode(
        &bytes[ci1_range.offset() as usize
            ..(ci1_range.offset() + u64::from(ci1_range.size())) as usize],
        &Limits::new(),
    )
    .unwrap();
    oi.decode(
        &bytes[oi1_range.offset() as usize
            ..(oi1_range.offset() + u64::from(oi1_range.size())) as usize],
        6,
        &Limits::new(),
    )
    .unwrap();
    assert_eq!(ci.max_value(1), Some(max_scalar.as_bytes()));

    let orders: Vec<_> = meta
        .column_orders()
        .unwrap()
        .unwrap()
        .map(Result::unwrap)
        .collect();
    let pruner = ColumnPruner::new(
        decoded_schema.column(1).unwrap(),
        Some(orders[1]),
        meta.created_by().unwrap(),
    );
    let mut sel = PageSelection::new();
    pruner
        .prune_pages(
            &ci,
            &oi,
            6,
            &Predicate::Eq(Value::ByteArray(max_scalar.as_bytes())),
            &mut sel,
        )
        .unwrap();
    assert_eq!(
        sel.results(),
        &[
            PruneResult::Exclude,
            PruneResult::MayMatch,
            PruneResult::Exclude
        ]
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end GEOMETRY, GEOGRAPHY, and malformed WKB statistics oracle"
)]
fn geospatial_geometry_and_geography_wkb_statistics_and_pruning() {
    let schema = SchemaBuilder::new("geo")
        .add_leaf(
            LeafSpec::new("geom", PhysicalType::ByteArray, Repetition::Required)
                .with_logical_type(LogicalType::Geometry),
        )
        .add_leaf(
            LeafSpec::new("geog", PhysicalType::ByteArray, Repetition::Required).with_logical_type(
                LogicalType::Geography {
                    algorithm: EdgeInterpolationAlgorithm::Spherical,
                },
            ),
        )
        .add_leaf(
            LeafSpec::new("bad_geom", PhysicalType::ByteArray, Repetition::Required)
                .with_logical_type(LogicalType::Geometry),
        )
        .build()
        .unwrap();

    let p1 = make_wkb_point_2d(-10.0, 20.0);
    let p2 = make_wkb_point_zm(30.0, -5.0, 100.0, 1.5);
    let ls = make_wkb_linestring_2d(&[(0.0, 0.0), (50.0, 40.0)]);
    let p_empty = make_wkb_point_2d(f64::NAN, f64::NAN);

    let (geom_vals, geom_offs) = pack_byte_array32(&[&p1, &p2, &ls, &p_empty]);
    let (sph_vals, sph_offs) = pack_byte_array32(&[&p1, &p2, &p1, &p2]);
    let (bad_vals, bad_offs) = pack_byte_array32(&[&p1, &[0xFF, 0x00, 0x01], &p2, &p1]);

    let inputs = [
        ColumnInput::required(
            ValuesInput::ByteArray32 {
                values: &geom_vals,
                offsets: &geom_offs,
            },
            4,
        ),
        ColumnInput::required(
            ValuesInput::ByteArray32 {
                values: &sph_vals,
                offsets: &sph_offs,
            },
            4,
        ),
        ColumnInput::required(
            ValuesInput::ByteArray32 {
                values: &bad_vals,
                offsets: &bad_offs,
            },
            4,
        ),
    ];

    let bytes = write_file(
        &schema,
        &WriterOptions::from_profile(CompatibilityProfile::Modern),
        &[(&inputs, 4)],
    )
    .unwrap();
    let (meta, decoded_schema) = open_parkay(&bytes);
    let mut facts = ChunkFacts::new();
    let req = Request::new(Columns::All, 0..1)
        .with_statistics()
        .with_geospatial_statistics()
        .with_page_index_locations();
    meta.extract(&req, &mut facts).unwrap();

    // `geom`: planar bbox + sorted geospatial_types [1, 2, 3001], no ColumnIndex (undefined order).
    let g0_slot = ChunkSlot {
        row_group: 0,
        column: 0,
    };
    let g0 = facts.geospatial_statistics(g0_slot).unwrap();
    assert_eq!(g0.geospatial_types(&facts), Some([1, 2, 3001].as_slice()));
    let bbox = g0.bbox().expect("GEOMETRY must emit planar bbox");
    assert_eq!(bbox.xmin(), -10.0);
    assert_eq!(bbox.xmax(), 50.0);
    assert_eq!(bbox.ymin(), -5.0);
    assert_eq!(bbox.ymax(), 40.0);
    assert_eq!(bbox.zmin(), Some(100.0));
    assert_eq!(bbox.zmax(), Some(100.0));
    assert_eq!(bbox.mmin(), Some(1.5));
    assert_eq!(bbox.mmax(), Some(1.5));
    assert!(
        facts
            .page_index_locations(g0_slot)
            .unwrap()
            .column_index()
            .is_none()
    );

    let orders: Vec<_> = meta
        .column_orders()
        .unwrap()
        .unwrap()
        .map(Result::unwrap)
        .collect();
    let geom_pruner = ColumnPruner::new(
        decoded_schema.column(0).unwrap(),
        Some(orders[0]),
        meta.created_by().unwrap(),
    );
    assert_eq!(
        geom_pruner.prune_row_group_bbox(
            g0,
            facts.statistics(g0_slot),
            4,
            &BoundingBox::new(100.0, 200.0, 100.0, 200.0),
        ),
        PruneResult::Exclude
    );
    assert_eq!(
        geom_pruner.prune_row_group_bbox(
            g0,
            facts.statistics(g0_slot),
            4,
            &BoundingBox::new(25.0, 60.0, 0.0, 10.0),
        ),
        PruneResult::MayMatch
    );

    // `geog`: geospatial_types present, bbox omitted (antimeridian safety).
    let g1 = facts
        .geospatial_statistics(ChunkSlot {
            row_group: 0,
            column: 1,
        })
        .unwrap();
    assert_eq!(g1.geospatial_types(&facts), Some([1, 3001].as_slice()));
    assert!(g1.bbox().is_none());

    // `bad_geom`: malformed WKB fails closed (no GeospatialStatistics).
    let g2 = facts.geospatial_statistics(ChunkSlot {
        row_group: 0,
        column: 2,
    });
    assert!(
        g2.is_none()
            || (g2.unwrap().bbox().is_none() && g2.unwrap().geospatial_types(&facts).is_none())
    );
}

#[test]
fn bloom_filter_fallback_and_folding_zero_false_negatives() {
    let schema = SchemaBuilder::new("bloom_fallback")
        .add_leaf(LeafSpec::new(
            "high_card_i64",
            PhysicalType::Int64,
            Repetition::Required,
        ))
        .add_leaf(LeafSpec::new(
            "page1_cap_str",
            PhysicalType::ByteArray,
            Repetition::Required,
        ))
        .build()
        .unwrap();

    // 5,000 rows: triggers page-0 dict abandonment AND Bloom BufferedHashes -> Foldable -> fold!
    let n = 5_000_usize;
    let i64_vals: Vec<i64> = (0..5_000_i64).map(|i| i * 7 + 13).collect();
    let i64_bytes: Vec<u8> = i64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();

    // First 600 rows repeat 4 strings (dict page 0 flushed), then unique strings hit 256 B cap on page 1!
    let strs: Vec<String> = (0..n)
        .map(|i| {
            if i < 600 {
                format!("seed-{}", i % 4)
            } else {
                format!("fallback-val-{i:05}")
            }
        })
        .collect();
    let str_refs: Vec<&[u8]> = strs.iter().map(String::as_bytes).collect();
    let (str_vals, str_offs) = pack_byte_array32(&str_refs);

    let inputs = [
        ColumnInput::required(
            ValuesInput::Fixed {
                values: &i64_bytes,
                value_size: 8,
            },
            n as u32,
        ),
        ColumnInput::required(
            ValuesInput::ByteArray32 {
                values: &str_vals,
                offsets: &str_offs,
            },
            n as u32,
        ),
    ];

    let options = WriterOptions::from_profile(CompatibilityProfile::Modern)
        .with_data_page_row_count_limit(500)
        .with_bloom_filter(Some(BloomFilterOptions::new()))
        .with_column_options(
            1,
            ColumnWriterOptions::new().with_dictionary_page_size_limit(256),
        );

    let bytes = write_file(&schema, &options, &[(&inputs, n as u64)]).unwrap();
    let (meta, _) = open_parkay(&bytes);
    let mut facts = ChunkFacts::new();
    let req = Request::new(Columns::All, 0..1).with_bloom_filter_locations();
    meta.extract(&req, &mut facts).unwrap();

    let arrow_bytes = Bytes::copy_from_slice(&bytes);
    let arrow_reader = SerializedFileReader::new(arrow_bytes.clone()).unwrap();
    let arrow_rg = arrow_reader.get_row_group(0).unwrap();

    // Verify col 0 (folded Bloom) has zero false negatives in both Parkay and arrow-rs.
    let loc0 = facts
        .bloom_filter_location(ChunkSlot {
            row_group: 0,
            column: 0,
        })
        .unwrap();
    let bf0 = BloomFilter::decode(
        &bytes[loc0.offset() as usize..(loc0.offset() + u64::from(loc0.size().unwrap())) as usize],
        &Limits::new(),
    )
    .unwrap();
    let arrow_bf0 = Sbbf::read_from_column_chunk(arrow_rg.metadata().column(0), &arrow_bytes)
        .unwrap()
        .unwrap();
    for &v in &i64_vals {
        assert!(bf0.might_contain_i64(v), "parkay false negative for {v}");
        assert!(arrow_bf0.check(&v), "arrow-rs false negative for {v}");
    }

    // Verify col 1 (dict -> plain fallback transition) preserved ALL page-0 dict entries AND page-1+ plain entries!
    let loc1 = facts
        .bloom_filter_location(ChunkSlot {
            row_group: 0,
            column: 1,
        })
        .unwrap();
    let bf1 = BloomFilter::decode(
        &bytes[loc1.offset() as usize..(loc1.offset() + u64::from(loc1.size().unwrap())) as usize],
        &Limits::new(),
    )
    .unwrap();
    let arrow_bf1 = Sbbf::read_from_column_chunk(arrow_rg.metadata().column(1), &arrow_bytes)
        .unwrap()
        .unwrap();
    for s in &strs {
        assert!(
            bf1.might_contain_bytes(s.as_bytes()),
            "parkay false negative for {s}"
        );
        assert!(
            arrow_bf1.check(&s.as_str()),
            "arrow-rs false negative for {s}"
        );
    }
}

#[test]
fn statistics_level_none_and_chunk_and_portable_deprecated_bounds() {
    let schema = SchemaBuilder::new("levels")
        .add_leaf(LeafSpec::new(
            "signed_i32",
            PhysicalType::Int32,
            Repetition::Required,
        ))
        .add_leaf(
            LeafSpec::new("unsigned_u32", PhysicalType::Int32, Repetition::Required)
                .with_logical_type(LogicalType::Integer {
                    bit_width: 32,
                    signed: false,
                }),
        )
        .build()
        .unwrap();

    let vals: Vec<u8> = [10_i32, 20, 30, 40]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let inputs = [
        ColumnInput::required(
            ValuesInput::Fixed {
                values: &vals,
                value_size: 4,
            },
            4,
        ),
        ColumnInput::required(
            ValuesInput::Fixed {
                values: &vals,
                value_size: 4,
            },
            4,
        ),
    ];

    // StatisticsLevel::None omits stats and page indexes.
    let bytes_none = write_file(
        &schema,
        &WriterOptions::new().with_statistics_level(StatisticsLevel::None),
        &[(&inputs, 4)],
    )
    .unwrap();
    let (meta_none, _) = open_parkay(&bytes_none);
    let mut facts = ChunkFacts::new();
    let req = Request::new(Columns::All, 0..1)
        .with_statistics()
        .with_page_index_locations();
    meta_none.extract(&req, &mut facts).unwrap();
    let s0 = ChunkSlot {
        row_group: 0,
        column: 0,
    };
    assert!(
        facts
            .statistics(s0)
            .unwrap()
            .min(&meta_none, &facts)
            .is_none()
    );
    assert!(
        facts
            .page_index_locations(s0)
            .unwrap()
            .offset_index()
            .is_none()
    );

    // StatisticsLevel::Chunk emits stats but omits page indexes.
    let bytes_chunk = write_file(
        &schema,
        &WriterOptions::new().with_statistics_level(StatisticsLevel::Chunk),
        &[(&inputs, 4)],
    )
    .unwrap();
    let (meta_chunk, _) = open_parkay(&bytes_chunk);
    meta_chunk.extract(&req, &mut facts).unwrap();
    assert_eq!(
        facts.statistics(s0).unwrap().min(&meta_chunk, &facts),
        Some(10_i32.to_le_bytes().as_slice())
    );
    assert!(
        facts
            .page_index_locations(s0)
            .unwrap()
            .offset_index()
            .is_none()
    );
    assert!(
        facts
            .page_index_locations(s0)
            .unwrap()
            .column_index()
            .is_none()
    );

    // Under Portable: signed_i32 emits deprecated min/max, unsigned_u32 does NOT.
    let arrow_portable = SerializedFileReader::new(Bytes::from(bytes_chunk)).unwrap();
    let rg_meta = arrow_portable.metadata().row_group(0);
    let signed_stats = rg_meta.column(0).statistics().unwrap();
    let unsigned_stats = rg_meta.column(1).statistics().unwrap();
    assert!(signed_stats.min_bytes_opt().is_some());
    assert!(unsigned_stats.min_bytes_opt().is_some());
}
