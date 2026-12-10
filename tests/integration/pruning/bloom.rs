//! Integration tests for `BloomFilterHeader` and `BloomFilter` (SBBF) against
//! `parquet-testing` fixtures and `arrow-rs` (`parquet::bloom_filter::Sbbf`), plus
//! error-path and proptest coverage.

use std::sync::Arc;

use bytes::Bytes;
use parkay::Limits;
use parkay::errors::{IndexError, IndexStructure, ThriftError};
use parkay::metadata::{ChunkFacts, ChunkSlot, Columns, Opened, Request, open};
use parkay::pruning::{BloomFilter, BloomFilterHeader};
use parquet::bloom_filter::Sbbf;
use parquet::column::writer::ColumnWriter;
use parquet::data_type::{ByteArray, FixedLenByteArray};
use parquet::file::properties::WriterProperties;
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::file::writer::SerializedFileWriter;
use parquet::record::Field;
use parquet::schema::parser::parse_message_type;
use proptest::prelude::*;

use super::{compact, fixture_bytes};

fn unit_union_bytes() -> Vec<u8> {
    let mut w = compact::Writer::new();
    w.field_struct(1, &[0_u8]);
    w.finish()
}

fn bloom_header(num_bytes: i32) -> Vec<u8> {
    let unit = unit_union_bytes();
    let mut w = compact::Writer::new();
    w.field_i32(1, num_bytes);
    w.field_struct(2, &unit);
    w.field_struct(3, &unit);
    w.field_struct(4, &unit);
    w.finish()
}

#[test]
fn parquet_testing_xxhash_bloom_filter_matches_arrow_rs() {
    let bytes = fixture_bytes("bloom_filter.xxhash.bin");
    let limits = Limits::default();

    let header = BloomFilterHeader::decode(&bytes, &limits).unwrap();
    assert_eq!(header.total_size(), bytes.len() as u64);
    assert_eq!(header.bitset_size() % 32, 0);

    let filter = BloomFilter::decode(&bytes, &limits).unwrap();
    assert_eq!(filter.bitset_size(), header.bitset_size());
    assert_eq!(filter.block_count(), header.bitset_size() / 32);

    // Known members from parquet-testing README.
    for member in ["hello", "parquet", "bloom", "filter"] {
        assert!(
            filter.might_contain_bytes(member.as_bytes()),
            "expected {member:?} to match"
        );
    }

    // Compare against arrow-rs Sbbf over 1,000 test strings (non-members).
    let bitset = &bytes[header.header_size() as usize..];
    let arrow_sbbf = Sbbf::new(bitset);
    let mut false_count = 0_usize;
    for i in 0..1_000_u32 {
        let probe = format!("non-member-probe-{i}");
        let ours = filter.might_contain_bytes(probe.as_bytes());
        let theirs = arrow_sbbf.check(&probe.as_str());
        assert_eq!(ours, theirs, "mismatch on probe {probe:?}");
        if !ours {
            false_count += 1;
        }
    }
    assert!(
        false_count > 950,
        "expected most non-members to return false, got {false_count}/1000"
    );
}

#[test]
fn parquet_testing_deprecated_murmur3_bloom_filter_is_rejected() {
    let bytes = fixture_bytes("bloom_filter.bin");
    let limits = Limits::default();

    let _ = BloomFilterHeader::decode(&bytes, &limits).unwrap_err();
    let _ = BloomFilter::decode(&bytes, &limits).unwrap_err();
}

#[test]
fn parquet_testing_bloom_files_with_and_without_length_match_arrow_rs() {
    let limits = Limits::default();
    let mut facts = ChunkFacts::new();

    for (name, expect_length) in [
        ("data_index_bloom_encoding_stats.parquet", false),
        ("data_index_bloom_encoding_with_length.parquet", true),
    ] {
        let bytes = fixture_bytes(name);
        let Opened::File { metadata, .. } = open(&bytes, bytes.len() as u64, &limits, None)
            .unwrap_or_else(|e| panic!("{name}: open failed: {e}"))
        else {
            panic!("{name}: full file should not need more bytes");
        };

        let request =
            Request::new(Columns::All, 0..metadata.row_group_count()).with_bloom_filter_locations();
        metadata
            .extract(&request, &mut facts)
            .unwrap_or_else(|e| panic!("{name}: extract failed: {e}"));

        let arrow_bytes = Bytes::from(bytes.clone());
        let arrow_reader = SerializedFileReader::new(arrow_bytes.clone()).unwrap();
        let mut checked_filters = 0_usize;

        for row_group in 0..metadata.row_group_count() {
            let arrow_rg = arrow_reader.get_row_group(row_group as usize).unwrap();
            let num_cols = arrow_rg.metadata().num_columns() as u32;

            for column in 0..num_cols {
                let slot = ChunkSlot { row_group, column };
                let Some(loc) = facts.bloom_filter_location(slot) else {
                    continue;
                };
                checked_filters += 1;
                assert_eq!(
                    loc.size().is_some(),
                    expect_length,
                    "{name} rg={row_group} col={column}: bloom_filter_length presence"
                );

                let offset = usize::try_from(loc.offset()).unwrap();
                let filter = if let Some(size) = loc.size() {
                    let end = offset + usize::try_from(size).unwrap();
                    BloomFilter::decode(&bytes[offset..end], &limits).unwrap()
                } else {
                    // Two-step prefix decode when bloom_filter_length is omitted (< 2.10).
                    let prefix_end = (offset + 64).min(bytes.len());
                    let header =
                        BloomFilterHeader::decode(&bytes[offset..prefix_end], &limits).unwrap();
                    let end = offset + usize::try_from(header.total_size()).unwrap();
                    BloomFilter::decode(&bytes[offset..end], &limits).unwrap()
                };

                let arrow_sbbf = Sbbf::read_from_column_chunk(
                    arrow_rg.metadata().column(column as usize),
                    &arrow_bytes,
                )
                .unwrap()
                .unwrap();

                // Every decoded string value in the file must return `true`.
                let mut row_count = 0_usize;
                for row in arrow_rg.get_row_iter(None).unwrap() {
                    let row = row.unwrap();
                    if let (_, Field::Str(val)) =
                        &row.get_column_iter().nth(column as usize).unwrap()
                    {
                        row_count += 1;
                        assert!(
                            filter.might_contain_bytes(val.as_bytes()),
                            "{name}: missing present value {val:?}"
                        );
                        assert!(arrow_sbbf.check(&val.as_str()));
                    }
                }
                assert!(row_count > 0, "{name}: expected string values in column");

                // Absent probes must match arrow-rs Sbbf bit-for-bit.
                for i in 0..500_u32 {
                    let probe = format!("absent-value-{i}");
                    assert_eq!(
                        filter.might_contain_bytes(probe.as_bytes()),
                        arrow_sbbf.check(&probe.as_str()),
                        "{name}: mismatch on {probe:?}"
                    );
                }
            }
        }

        assert!(
            checked_filters > 0,
            "{name}: expected at least one Bloom filter"
        );
    }
}

struct AllTypesFixture {
    bytes: Vec<u8>,
    i32_vals: Vec<i32>,
    i64_vals: Vec<i64>,
    f32_vals: Vec<f32>,
    f64_vals: Vec<f64>,
    ba_vals: Vec<ByteArray>,
    flba_vals: Vec<FixedLenByteArray>,
}

fn build_all_types_bloom_parquet() -> AllTypesFixture {
    let schema = Arc::new(
        parse_message_type(
            "message bloom_types {
                REQUIRED INT32 c_i32;
                REQUIRED INT64 c_i64;
                REQUIRED FLOAT c_f32;
                REQUIRED DOUBLE c_f64;
                REQUIRED BINARY c_ba;
                REQUIRED FIXED_LEN_BYTE_ARRAY (8) c_flba;
            }",
        )
        .unwrap(),
    );

    let props = Arc::new(
        WriterProperties::builder()
            .set_bloom_filter_enabled(true)
            .set_bloom_filter_max_ndv(64)
            .set_bloom_filter_fpp(0.01)
            .build(),
    );

    let i32_vals: Vec<i32> = (-20..20).collect();
    let i64_vals: Vec<i64> = (0..40)
        .map(|i| i * 1_000_000_000 - 15_000_000_000)
        .collect();
    let f32_vals: Vec<f32> = (0..40_i16).map(|i| f32::from(i) * 1.25 - 10.0).collect();
    let f64_vals: Vec<f64> = (0..40_i16).map(|i| f64::from(i) * 0.125 - 2.5).collect();
    let ba_vals: Vec<ByteArray> = (0..40)
        .map(|i| ByteArray::from(format!("row-payload-{i}").as_str()))
        .collect();
    let flba_vals: Vec<FixedLenByteArray> = (0..40_u64)
        .map(|i| FixedLenByteArray::from(i.to_le_bytes().to_vec()))
        .collect();

    let mut bytes = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut bytes, schema, props).unwrap();
    let mut rg = writer.next_row_group().unwrap();

    macro_rules! write_col {
        ($variant:ident, $vals:expr) => {{
            let mut col = rg.next_column().unwrap().unwrap();
            let ColumnWriter::$variant(w) = col.untyped() else {
                panic!("unexpected column writer variant");
            };
            w.write_batch($vals, None, None).unwrap();
            col.close().unwrap();
        }};
    }

    write_col!(Int32ColumnWriter, &i32_vals);
    write_col!(Int64ColumnWriter, &i64_vals);
    write_col!(FloatColumnWriter, &f32_vals);
    write_col!(DoubleColumnWriter, &f64_vals);
    write_col!(ByteArrayColumnWriter, &ba_vals);
    write_col!(FixedLenByteArrayColumnWriter, &flba_vals);

    rg.close().unwrap();
    writer.close().unwrap();

    AllTypesFixture {
        bytes,
        i32_vals,
        i64_vals,
        f32_vals,
        f64_vals,
        ba_vals,
        flba_vals,
    }
}

#[test]
fn arrow_rs_generated_bloom_filters_all_supported_types_match() {
    let fixture = build_all_types_bloom_parquet();
    let limits = Limits::default();
    let Opened::File { metadata, .. } =
        open(&fixture.bytes, fixture.bytes.len() as u64, &limits, None).unwrap()
    else {
        panic!("full file should open");
    };
    let mut facts = ChunkFacts::new();
    let request = Request::new(Columns::All, 0..1).with_bloom_filter_locations();
    metadata.extract(&request, &mut facts).unwrap();

    let arrow_bytes = Bytes::from(fixture.bytes.clone());
    let arrow_reader = SerializedFileReader::new(arrow_bytes.clone()).unwrap();
    let arrow_rg = arrow_reader.get_row_group(0).unwrap();

    let load = |col: u32| -> (BloomFilter<'_>, Sbbf) {
        let loc = facts
            .bloom_filter_location(ChunkSlot {
                row_group: 0,
                column: col,
            })
            .unwrap();
        let start = usize::try_from(loc.offset()).unwrap();
        let end = start + usize::try_from(loc.size().unwrap()).unwrap();
        let ours = BloomFilter::decode(&fixture.bytes[start..end], &limits).unwrap();
        let theirs =
            Sbbf::read_from_column_chunk(arrow_rg.metadata().column(col as usize), &arrow_bytes)
                .unwrap()
                .unwrap();
        (ours, theirs)
    };

    {
        let (ours, theirs) = load(0);
        for &v in &fixture.i32_vals {
            assert!(ours.might_contain_i32(v));
            assert!(theirs.check(&v));
        }
        for v in 100..600_i32 {
            assert_eq!(ours.might_contain_i32(v), theirs.check(&v));
        }
    }
    {
        let (ours, theirs) = load(1);
        for &v in &fixture.i64_vals {
            assert!(ours.might_contain_i64(v));
            assert!(theirs.check(&v));
        }
        for v in 100..600_i64 {
            assert_eq!(ours.might_contain_i64(v), theirs.check(&v));
        }
    }
    {
        let (ours, theirs) = load(2);
        for &v in &fixture.f32_vals {
            assert!(ours.might_contain_f32(v));
            assert!(theirs.check(&v));
        }
        for i in 100..600_u16 {
            let v = f32::from(i) * 3.5;
            assert_eq!(ours.might_contain_f32(v), theirs.check(&v));
        }
    }
    {
        let (ours, theirs) = load(3);
        for &v in &fixture.f64_vals {
            assert!(ours.might_contain_f64(v));
            assert!(theirs.check(&v));
        }
        for i in 100..600_u16 {
            let v = f64::from(i) * 3.5;
            assert_eq!(ours.might_contain_f64(v), theirs.check(&v));
        }
    }
    {
        let (ours, theirs) = load(4);
        for v in &fixture.ba_vals {
            assert!(ours.might_contain_bytes(v.data()));
            assert!(theirs.check(v));
        }
        for i in 100..600_u32 {
            let s = format!("absent-ba-{i}");
            assert_eq!(
                ours.might_contain_bytes(s.as_bytes()),
                theirs.check(&s.as_str())
            );
        }
    }
    {
        let (ours, theirs) = load(5);
        for v in &fixture.flba_vals {
            assert!(ours.might_contain_bytes(v.data()));
            assert!(theirs.check(v));
        }
        for i in 100..600_u64 {
            let raw = i.to_le_bytes();
            assert_eq!(ours.might_contain_bytes(&raw), theirs.check(raw.as_slice()));
        }
    }
}

#[test]
fn bloom_filter_valid_padding_and_size_errors() {
    let limits = Limits::default();
    let unit = unit_union_bytes();

    // Valid header + trailing padding bytes after bitset accepted.
    let mut padded = bloom_header(32);
    let header_len = padded.len() as u32;
    padded.extend_from_slice(&[0xFF; 32]);
    padded.extend_from_slice(&[0x00; 8]);
    let filter = BloomFilter::decode(&padded, &limits).unwrap();
    assert_eq!(filter.bitset_size(), 32);
    assert_eq!(filter.block_count(), 1);
    assert!(filter.might_contain_bytes(b"anything-in-all-ones"));
    assert_eq!(
        BloomFilterHeader::decode(&padded, &limits)
            .unwrap()
            .header_size(),
        header_len
    );

    // Unknown extra field in BloomFilterHeader is skipped cleanly.
    let mut with_unknown = compact::Writer::new();
    with_unknown.field_i32(1, 64);
    with_unknown.field_struct(2, &unit);
    with_unknown.field_struct(3, &unit);
    with_unknown.field_struct(4, &unit);
    with_unknown.field_binary(9, b"future-field");
    let hdr = BloomFilterHeader::decode(&with_unknown.finish(), &limits).unwrap();
    assert_eq!(hdr.bitset_size(), 64);

    // TooLarge when numBytes > limits.bloom_filter_size_max().
    let tight = Limits::default().with_bloom_filter_size_max(64);
    assert_eq!(
        BloomFilterHeader::decode(&bloom_header(128), &tight),
        Err(IndexError::TooLarge {
            size: 128,
            limit: 64,
        })
    );

    // TooLarge when bitset_size == limit so header_size + bitset_size > limit.
    let header_64 = bloom_header(64);
    let expected_total = header_64.len() as u64 + 64;
    assert_eq!(
        BloomFilterHeader::decode(&header_64, &tight),
        Err(IndexError::TooLarge {
            size: expected_total,
            limit: 64,
        })
    );

    // Invalid numBytes: negative, 0, < 32, not a multiple of 32.
    for bad_size in [-32, -1, 0, 1, 16, 31, 33, 63] {
        assert!(
            matches!(
                BloomFilterHeader::decode(&bloom_header(bad_size), &limits),
                Err(IndexError::InvalidValue {
                    structure: IndexStructure::BloomFilterHeader,
                    field: 1,
                    ..
                })
            ),
            "expected InvalidValue for numBytes={bad_size}"
        );
    }

    // Truncated bitset (header only, and 31/32 bytes of bitset).
    let header_only = bloom_header(32);
    assert!(matches!(
        BloomFilter::decode(&header_only, &limits),
        Err(IndexError::Thrift(ThriftError::UnexpectedEof {
            needed: 32,
            ..
        }))
    ));
    let mut short_by_one = header_only;
    short_by_one.extend_from_slice(&[0_u8; 31]);
    assert!(matches!(
        BloomFilter::decode(&short_by_one, &limits),
        Err(IndexError::Thrift(ThriftError::UnexpectedEof {
            needed: 1,
            ..
        }))
    ));
}

#[test]
fn bloom_filter_header_union_errors() {
    let limits = Limits::default();
    let empty_struct = [0_u8];
    let unit = unit_union_bytes();

    // Unsupported variant (field 2 inside union) for algorithm (2), hash (3), compression (4).
    let mut union_field_2 = compact::Writer::new();
    union_field_2.field_struct(2, &empty_struct);
    let unknown_union = union_field_2.finish();

    for target_field in [2_u8, 3, 4] {
        let mut w = compact::Writer::new();
        w.field_i32(1, 32);
        w.field_struct(
            2,
            if target_field == 2 {
                &unknown_union
            } else {
                &unit
            },
        );
        w.field_struct(
            3,
            if target_field == 3 {
                &unknown_union
            } else {
                &unit
            },
        );
        w.field_struct(
            4,
            if target_field == 4 {
                &unknown_union
            } else {
                &unit
            },
        );
        assert!(
            matches!(
                BloomFilterHeader::decode(&w.finish(), &limits),
                Err(IndexError::Unsupported {
                    structure: IndexStructure::BloomFilterHeader,
                    field,
                    ..
                }) if field == target_field
            ),
            "expected Unsupported for field {target_field}"
        );
    }

    // Empty union, multi-field union, and wrong-type union field 1 rejected as InvalidValue.
    let mut two_field_union = compact::Writer::new();
    two_field_union.field_struct(1, &empty_struct);
    two_field_union.field_struct(2, &empty_struct);
    let two_field_bytes = two_field_union.finish();

    let mut wrong_type_union = compact::Writer::new();
    wrong_type_union.field_i32(1, 0);
    let wrong_type_bytes = wrong_type_union.finish();

    for bad_union in [
        &empty_struct[..],
        &two_field_bytes[..],
        &wrong_type_bytes[..],
    ] {
        let mut w = compact::Writer::new();
        w.field_i32(1, 32);
        w.field_struct(2, bad_union);
        w.field_struct(3, &unit);
        w.field_struct(4, &unit);
        assert!(matches!(
            BloomFilterHeader::decode(&w.finish(), &limits),
            Err(IndexError::InvalidValue {
                structure: IndexStructure::BloomFilterHeader,
                field: 2,
                ..
            })
        ));
    }
}

#[test]
fn bloom_filter_header_missing_and_duplicate_errors() {
    let limits = Limits::default();
    let unit = unit_union_bytes();

    // Missing required fields 1, 2, 3, 4.
    for missing in [1_u8, 2, 3, 4] {
        let mut w = compact::Writer::new();
        if missing != 1 {
            w.field_i32(1, 32);
        }
        if missing != 2 {
            w.field_struct(2, &unit);
        }
        if missing != 3 {
            w.field_struct(3, &unit);
        }
        if missing != 4 {
            w.field_struct(4, &unit);
        }
        assert_eq!(
            BloomFilterHeader::decode(&w.finish(), &limits),
            Err(IndexError::MissingField {
                structure: IndexStructure::BloomFilterHeader,
                field: missing,
            })
        );
    }

    // Duplicate fields 1, 2, 3, 4.
    for dup in [1_u8, 2, 3, 4] {
        let mut w = compact::Writer::new();
        w.field_i32(1, 32);
        if dup == 1 {
            w.field_i32(1, 32);
        }
        w.field_struct(2, &unit);
        if dup == 2 {
            w.field_struct(2, &unit);
        }
        w.field_struct(3, &unit);
        if dup == 3 {
            w.field_struct(3, &unit);
        }
        w.field_struct(4, &unit);
        if dup == 4 {
            w.field_struct(4, &unit);
        }
        assert!(matches!(
            BloomFilterHeader::decode(&w.finish(), &limits),
            Err(IndexError::DuplicateField {
                structure: IndexStructure::BloomFilterHeader,
                field,
                ..
            }) if field == dup
        ));
    }
}

proptest! {
    #[test]
    fn bloom_filter_arbitrary_bytes_never_panic(
        bytes in proptest::collection::vec(any::<u8>(), 0..256),
        probe_hash in any::<u64>(),
    ) {
        let limits = Limits::default();
        let _ = BloomFilterHeader::decode(&bytes, &limits);
        if let Ok(filter) = BloomFilter::decode(&bytes, &limits) {
            let _ = filter.bitset_size();
            let _ = filter.block_count();
            let _ = filter.might_contain_hash(probe_hash);
            let _ = filter.might_contain_bytes(&bytes);
            let _ = filter.might_contain_i32(0);
            let _ = filter.might_contain_i64(0);
            let _ = filter.might_contain_f32(0.0);
            let _ = filter.might_contain_f64(0.0);
        }
    }
}
