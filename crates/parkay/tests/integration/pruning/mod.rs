//! Integration tests for `OffsetIndex`, `ColumnIndex`, and Bloom filter wire decoders
//! against `arrow-rs`, plus error-path and proptest coverage.

mod bloom;
mod prune;

use bytes::Bytes;
use parkay::Limits;
use parkay::errors::{IndexError, IndexStructure, ThriftError};
use parkay::index::{BloomFilter, BloomFilterHeader, BoundaryOrder, ColumnIndex, OffsetIndex};
use parkay::read::metadata::{ChunkFacts, ChunkSlot, Columns, Metadata, Opened, Request, open};
use parkay::schema::Schema;
use parquet::basic::BoundaryOrder as ArrowBoundaryOrder;
use parquet::file::metadata::{PageIndexPolicy, ParquetMetaDataReader};
use parquet::file::page_index::column_index::ColumnIndexMetaData;
use proptest::prelude::*;

fn fixture_bytes(name: &str) -> Vec<u8> {
    crate::parquet_testing_file(name)
}

fn open_file(bytes: &[u8], limits: &Limits) -> (Schema, Metadata) {
    let Opened::File {
        schema: Some(schema),
        metadata,
    } = open(bytes, bytes.len() as u64, limits, None)
        .unwrap_or_else(|error| panic!("parkay open failed: {error}"))
    else {
        panic!("full file should not need more bytes");
    };
    (schema, metadata)
}

fn decode_bloom<'a>(
    bytes: &'a [u8],
    facts: &ChunkFacts,
    slot: ChunkSlot,
    limits: &Limits,
) -> Option<BloomFilter<'a>> {
    let loc = facts.bloom_filter_location(slot)?;
    let start = usize::try_from(loc.offset()).unwrap();
    let end = if let Some(size) = loc.size() {
        start + usize::try_from(size).unwrap()
    } else {
        // Two-step prefix decode when bloom_filter_length is omitted (< 2.10).
        let prefix_end = (start + 64).min(bytes.len());
        let header = BloomFilterHeader::decode(&bytes[start..prefix_end], limits).unwrap();
        start + usize::try_from(header.total_size()).unwrap()
    };
    Some(BloomFilter::decode(&bytes[start..end], limits).unwrap())
}

macro_rules! write_col {
    ($rg:expr, $variant:ident, $vals:expr) => {
        write_col!($rg, $variant, $vals, None)
    };
    ($rg:expr, $variant:ident, $vals:expr, $defs:expr) => {{
        let mut col = $rg.next_column().unwrap().unwrap();
        let parquet::column::writer::ColumnWriter::$variant(w) = col.untyped() else {
            panic!("unexpected column writer variant");
        };
        w.write_batch($vals, $defs, None).unwrap();
        col.close().unwrap();
    }};
}
use write_col;

fn assert_invalid_value<T: std::fmt::Debug>(
    result: Result<T, IndexError>,
    expected_structure: IndexStructure,
    expected_field: u8,
) {
    match result {
        Err(IndexError::InvalidValue {
            structure, field, ..
        }) if structure == expected_structure && field == expected_field => {}
        other => panic!(
            "expected InvalidValue({expected_structure}, field {expected_field}), got {other:?}"
        ),
    }
}

fn map_boundary_order(order: ArrowBoundaryOrder) -> BoundaryOrder {
    match order {
        ArrowBoundaryOrder::UNORDERED => BoundaryOrder::Unordered,
        ArrowBoundaryOrder::ASCENDING => BoundaryOrder::Ascending,
        ArrowBoundaryOrder::DESCENDING => BoundaryOrder::Descending,
    }
}

fn arrow_min_max_bytes(
    column_index: &ColumnIndexMetaData,
    page: usize,
) -> (Option<Vec<u8>>, Option<Vec<u8>>) {
    match column_index {
        ColumnIndexMetaData::BOOLEAN(idx) => (
            idx.min_value(page).map(|v| vec![u8::from(*v)]),
            idx.max_value(page).map(|v| vec![u8::from(*v)]),
        ),
        ColumnIndexMetaData::INT32(idx) => (
            idx.min_value(page).map(|v| v.to_le_bytes().to_vec()),
            idx.max_value(page).map(|v| v.to_le_bytes().to_vec()),
        ),
        ColumnIndexMetaData::INT64(idx) => (
            idx.min_value(page).map(|v| v.to_le_bytes().to_vec()),
            idx.max_value(page).map(|v| v.to_le_bytes().to_vec()),
        ),
        ColumnIndexMetaData::INT96(idx) => (
            idx.min_value(page).map(|v| {
                let mut out = Vec::with_capacity(12);
                for word in v.data() {
                    out.extend_from_slice(&word.to_le_bytes());
                }
                out
            }),
            idx.max_value(page).map(|v| {
                let mut out = Vec::with_capacity(12);
                for word in v.data() {
                    out.extend_from_slice(&word.to_le_bytes());
                }
                out
            }),
        ),
        ColumnIndexMetaData::FLOAT(idx) => (
            idx.min_value(page).map(|v| v.to_le_bytes().to_vec()),
            idx.max_value(page).map(|v| v.to_le_bytes().to_vec()),
        ),
        ColumnIndexMetaData::DOUBLE(idx) => (
            idx.min_value(page).map(|v| v.to_le_bytes().to_vec()),
            idx.max_value(page).map(|v| v.to_le_bytes().to_vec()),
        ),
        ColumnIndexMetaData::BYTE_ARRAY(idx) | ColumnIndexMetaData::FIXED_LEN_BYTE_ARRAY(idx) => (
            idx.min_value(page).map(<[u8]>::to_vec),
            idx.max_value(page).map(<[u8]>::to_vec),
        ),
    }
}

#[derive(Default)]
struct FixtureCoverage {
    total_offset_indexes: usize,
    total_column_indexes: usize,
    null_pages: usize,
    nan_count_pages: usize,
    ascending_indexes: usize,
    descending_indexes: usize,
    unordered_indexes: usize,
}

fn assert_offset_index_matches(
    ctx: &str,
    ours: &OffsetIndex,
    theirs: &parquet::file::page_index::offset_index::OffsetIndexMetaData,
    rg_rows: u64,
) {
    assert_eq!(
        ours.page_count(),
        u32::try_from(theirs.page_locations().len()).unwrap(),
        "{ctx}: offset_index page_count"
    );
    for (page, (our_loc, their_loc)) in ours
        .locations()
        .iter()
        .zip(theirs.page_locations())
        .enumerate()
    {
        let page_u32 = u32::try_from(page).unwrap();
        assert_eq!(
            our_loc.offset(),
            u64::try_from(their_loc.offset).unwrap(),
            "{ctx} page={page}: offset"
        );
        assert_eq!(
            our_loc.compressed_size(),
            u32::try_from(their_loc.compressed_page_size).unwrap(),
            "{ctx} page={page}: compressed_size"
        );
        assert_eq!(
            our_loc.first_row_index(),
            u64::try_from(their_loc.first_row_index).unwrap(),
            "{ctx} page={page}: first_row_index"
        );
        let expected_end = theirs
            .page_locations()
            .get(page + 1)
            .map_or(rg_rows, |next| u64::try_from(next.first_row_index).unwrap());
        assert_eq!(
            ours.page_row_range(page_u32, rg_rows),
            Some(our_loc.first_row_index()..expected_end),
            "{ctx} page={page}: page_row_range"
        );
    }
    assert_eq!(
        ours.page_row_range(ours.page_count(), rg_rows),
        None,
        "{ctx}: out-of-bounds page_row_range"
    );
    let expected_unencoded: Option<Vec<u64>> = theirs
        .unencoded_byte_array_data_bytes()
        .map(|slice| slice.iter().map(|&v| u64::try_from(v).unwrap()).collect());
    assert_eq!(
        ours.unencoded_byte_array_data_bytes(),
        expected_unencoded.as_deref(),
        "{ctx}: unencoded_byte_array_data_bytes"
    );
}

fn assert_column_index_matches(
    ctx: &str,
    ours: &ColumnIndex,
    theirs: &ColumnIndexMetaData,
    coverage: &mut FixtureCoverage,
) {
    let arrow_pages = usize::try_from(theirs.num_pages()).unwrap();
    let arrow_pages_u32 = u32::try_from(arrow_pages).unwrap();
    let arrow_order = map_boundary_order(theirs.get_boundary_order().unwrap());

    assert_eq!(ours.page_count(), arrow_pages_u32, "{ctx}: page_count");
    assert_eq!(ours.boundary_order(), arrow_order, "{ctx}: boundary_order");
    match ours.boundary_order() {
        BoundaryOrder::Ascending => coverage.ascending_indexes += 1,
        BoundaryOrder::Descending => coverage.descending_indexes += 1,
        BoundaryOrder::Unordered => coverage.unordered_indexes += 1,
        _ => {}
    }

    for page in 0..arrow_pages {
        let page_u32 = u32::try_from(page).unwrap();
        let arrow_is_null = theirs.is_null_page(page);
        assert_eq!(
            ours.is_null_page(page_u32),
            arrow_is_null,
            "{ctx} page={page}: is_null_page"
        );
        if arrow_is_null {
            coverage.null_pages += 1;
            assert_eq!(ours.min_value(page_u32), None);
            assert_eq!(ours.max_value(page_u32), None);
        } else {
            let (expected_min, expected_max) = arrow_min_max_bytes(theirs, page);
            assert_eq!(
                ours.min_value(page_u32),
                expected_min.as_deref(),
                "{ctx} page={page}: min_value"
            );
            assert_eq!(
                ours.max_value(page_u32),
                expected_max.as_deref(),
                "{ctx} page={page}: max_value"
            );
        }
        let expected_null_count = theirs.null_count(page).map(|c| u64::try_from(c).unwrap());
        assert_eq!(
            ours.null_count(page_u32),
            expected_null_count,
            "{ctx} page={page}: null_count"
        );
        let expected_nan_count = theirs.nan_count(page).map(|c| u64::try_from(c).unwrap());
        assert_eq!(
            ours.nan_count(page_u32),
            expected_nan_count,
            "{ctx} page={page}: nan_count"
        );
        if expected_nan_count.is_some() {
            coverage.nan_count_pages += 1;
        }
    }

    assert!(!ours.is_null_page(arrow_pages_u32));
    assert_eq!(ours.min_value(arrow_pages_u32), None);
    assert_eq!(ours.max_value(arrow_pages_u32), None);
    assert_eq!(ours.null_count(arrow_pages_u32), None);
    assert_eq!(ours.nan_count(arrow_pages_u32), None);
}

#[test]
fn page_index_fixtures_match_arrow_rs() {
    const FIXTURES: &[&str] = &[
        "alltypes_tiny_pages.parquet",
        "alltypes_tiny_pages_plain.parquet",
        "int32_with_null_pages.parquet",
        "fixed_length_byte_array.parquet",
        "data_index_bloom_encoding_stats.parquet",
        "floating_orders_nan_count.parquet",
        "int96_timestamp_order.parquet",
        "binary_truncated_min_max.parquet",
    ];

    let limits = Limits::default();
    // Reuse a single OffsetIndex and ColumnIndex across every fixture and chunk.
    let mut offset_index = OffsetIndex::new();
    let mut column_index = ColumnIndex::new();
    let mut facts = ChunkFacts::new();
    let mut coverage = FixtureCoverage::default();

    for &name in FIXTURES {
        let bytes = fixture_bytes(name);
        let (_, metadata) = open_file(&bytes, &limits);

        let arrow = ParquetMetaDataReader::new()
            .with_page_index_policy(PageIndexPolicy::Optional)
            .parse_and_finish(&Bytes::from(bytes.clone()))
            .unwrap_or_else(|error| panic!("{name}: arrow-rs open failed: {error}"));

        let request =
            Request::new(Columns::All, 0..metadata.row_group_count()).with_page_index_locations();
        metadata
            .extract(&request, &mut facts)
            .unwrap_or_else(|error| panic!("{name}: extract failed: {error}"));

        for row_group in 0..metadata.row_group_count() {
            let rg_rows = metadata.row_group_row_count(row_group).unwrap();
            let rg_usize = row_group as usize;
            let arrow_rg = arrow.row_group(rg_usize);
            let arrow_page_index = arrow.page_index_for_row_group(rg_usize);

            for column in 0..arrow_rg.num_columns() as u32 {
                let col_usize = column as usize;
                let slot = ChunkSlot { row_group, column };
                let locs = facts.page_index_locations(slot).unwrap();
                let ctx = format!("{name} rg={row_group} col={column}");

                if let Some(range) = locs.offset_index() {
                    coverage.total_offset_indexes += 1;
                    let start = usize::try_from(range.offset()).unwrap();
                    let end = usize::try_from(range.end()).unwrap();
                    offset_index
                        .decode(&bytes[start..end], rg_rows, &limits)
                        .unwrap_or_else(|error| panic!("{ctx}: OffsetIndex::decode: {error}"));
                    let arrow_oi = arrow_page_index.offset_index(col_usize).unwrap();
                    assert_offset_index_matches(&ctx, &offset_index, arrow_oi, rg_rows);
                }

                if let Some(range) = locs.column_index() {
                    coverage.total_column_indexes += 1;
                    let start = usize::try_from(range.offset()).unwrap();
                    let end = usize::try_from(range.end()).unwrap();
                    column_index
                        .decode(&bytes[start..end], &limits)
                        .unwrap_or_else(|error| panic!("{ctx}: ColumnIndex::decode: {error}"));
                    let arrow_ci = arrow_page_index.column_index(col_usize).unwrap();
                    assert_column_index_matches(&ctx, &column_index, arrow_ci, &mut coverage);
                }
            }
        }
    }

    assert!(coverage.total_offset_indexes > 0);
    assert!(coverage.total_column_indexes > 0);
    assert!(
        coverage.null_pages > 0,
        "expected at least one all-null page"
    );
    assert!(
        coverage.nan_count_pages > 0,
        "expected at least one nan_counts entry"
    );
    assert!(
        coverage.ascending_indexes > 0,
        "expected BoundaryOrder::Ascending"
    );
    assert!(
        coverage.descending_indexes > 0,
        "expected BoundaryOrder::Descending"
    );
    assert!(
        coverage.unordered_indexes > 0,
        "expected BoundaryOrder::Unordered"
    );
}

// ---------------------------------------------------------------------------------------
// Minimal Thrift compact-protocol encoder for synthetic error-path tests.

mod compact {
    const STOP: u8 = 0;
    const I32: u8 = 5;
    const I64: u8 = 6;
    const BINARY: u8 = 8;
    const LIST: u8 = 9;
    const STRUCT: u8 = 12;

    pub const ELEM_BOOL: u8 = 2;
    pub const ELEM_I32: u8 = 5;
    pub const ELEM_I64: u8 = 6;
    pub const ELEM_BINARY: u8 = 8;
    pub const ELEM_STRUCT: u8 = 12;

    pub struct Writer {
        buf: Vec<u8>,
        last_id: i16,
    }

    impl Writer {
        pub fn new() -> Self {
            Self {
                buf: Vec::new(),
                last_id: 0,
            }
        }

        pub fn finish(mut self) -> Vec<u8> {
            self.buf.push(STOP);
            self.buf
        }

        fn field_header(&mut self, id: i16, field_type: u8) {
            let delta = id - self.last_id;
            if let Ok(delta_u8) = u8::try_from(delta)
                && delta_u8 > 0
                && delta_u8 <= 15
            {
                self.buf.push((delta_u8 << 4) | field_type);
            } else {
                self.buf.push(field_type);
                write_zigzag_i64(&mut self.buf, i64::from(id));
            }
            self.last_id = id;
        }

        pub fn field_i32(&mut self, id: i16, value: i32) {
            self.field_header(id, I32);
            write_zigzag_i64(&mut self.buf, i64::from(value));
        }

        pub fn field_i64(&mut self, id: i16, value: i64) {
            self.field_header(id, I64);
            write_zigzag_i64(&mut self.buf, value);
        }

        pub fn field_list(
            &mut self,
            id: i16,
            elem_type: u8,
            count: usize,
            f: impl FnOnce(&mut Vec<u8>),
        ) {
            self.field_header(id, LIST);
            write_list_header(&mut self.buf, elem_type, count);
            f(&mut self.buf);
        }

        pub fn field_struct(&mut self, id: i16, body: &[u8]) {
            self.field_header(id, STRUCT);
            self.buf.extend_from_slice(body);
        }

        pub fn field_binary(&mut self, id: i16, bytes: &[u8]) {
            self.field_header(id, BINARY);
            write_binary(&mut self.buf, bytes);
        }
    }

    pub fn write_uvarint(buf: &mut Vec<u8>, mut value: u64) {
        loop {
            let byte = (value & 0x7F) as u8;
            value >>= 7;
            if value == 0 {
                buf.push(byte);
                break;
            }
            buf.push(byte | 0x80);
        }
    }

    pub fn write_zigzag_i64(buf: &mut Vec<u8>, value: i64) {
        let encoded = ((value << 1) ^ (value >> 63)).cast_unsigned();
        write_uvarint(buf, encoded);
    }

    pub fn write_binary(buf: &mut Vec<u8>, bytes: &[u8]) {
        write_uvarint(buf, bytes.len() as u64);
        buf.extend_from_slice(bytes);
    }

    pub fn write_list_header(buf: &mut Vec<u8>, elem_type: u8, count: usize) {
        if count < 15 {
            buf.push(((count as u8) << 4) | elem_type);
        } else {
            buf.push(0xF0 | elem_type);
            write_uvarint(buf, count as u64);
        }
    }

    pub fn page_location(offset: i64, compressed_size: i32, first_row: i64) -> Vec<u8> {
        let mut w = Writer::new();
        w.field_i64(1, offset);
        w.field_i32(2, compressed_size);
        w.field_i64(3, first_row);
        w.finish()
    }

    pub fn offset_index(pages: &[Vec<u8>], unencoded: Option<&[i64]>) -> Vec<u8> {
        let mut w = Writer::new();
        w.field_list(1, ELEM_STRUCT, pages.len(), |buf| {
            for page in pages {
                buf.extend_from_slice(page);
            }
        });
        if let Some(sizes) = unencoded {
            w.field_list(2, ELEM_I64, sizes.len(), |buf| {
                for &size in sizes {
                    write_zigzag_i64(buf, size);
                }
            });
        }
        w.finish()
    }

    pub fn column_index(
        null_pages: &[bool],
        mins: &[&[u8]],
        maxs: &[&[u8]],
        order: i32,
        null_counts: Option<&[i64]>,
        nan_counts: Option<&[i64]>,
    ) -> Vec<u8> {
        let mut w = Writer::new();
        w.field_list(1, ELEM_BOOL, null_pages.len(), |buf| {
            for &is_null in null_pages {
                buf.push(if is_null { 1 } else { 2 });
            }
        });
        w.field_list(2, ELEM_BINARY, mins.len(), |buf| {
            for m in mins {
                write_binary(buf, m);
            }
        });
        w.field_list(3, ELEM_BINARY, maxs.len(), |buf| {
            for m in maxs {
                write_binary(buf, m);
            }
        });
        w.field_i32(4, order);
        if let Some(counts) = null_counts {
            w.field_list(5, ELEM_I64, counts.len(), |buf| {
                for &c in counts {
                    write_zigzag_i64(buf, c);
                }
            });
        }
        if let Some(counts) = nan_counts {
            w.field_list(8, ELEM_I64, counts.len(), |buf| {
                for &c in counts {
                    write_zigzag_i64(buf, c);
                }
            });
        }
        w.finish()
    }
}

#[test]
fn offset_index_valid_limits_and_structural_errors() {
    let limits = Limits::default();
    let mut idx = OffsetIndex::new();

    // Valid empty OffsetIndex is allowed even when row_group_row_count == 0.
    let empty = compact::offset_index(&[], None);
    idx.decode(&empty, 0, &limits).unwrap();
    assert_eq!(idx.page_count(), 0);
    assert_eq!(idx.locations(), &[]);
    assert_eq!(idx.unencoded_byte_array_data_bytes(), None);

    // Valid 2-page OffsetIndex with unencoded_byte_array_data_bytes + unknown field skipped.
    let mut with_unknown = compact::Writer::new();
    with_unknown.field_list(1, compact::ELEM_STRUCT, 2, |buf| {
        buf.extend_from_slice(&compact::page_location(100, 50, 0));
        buf.extend_from_slice(&compact::page_location(150, 40, 10));
    });
    with_unknown.field_list(2, compact::ELEM_I64, 2, |buf| {
        compact::write_zigzag_i64(buf, 12);
        compact::write_zigzag_i64(buf, 34);
    });
    with_unknown.field_binary(9, b"unknown");
    let valid_bytes = with_unknown.finish();
    idx.decode(&valid_bytes, 25, &limits).unwrap();
    assert_eq!(idx.page_count(), 2);
    assert_eq!(idx.page_row_range(0, 25), Some(0..10));
    assert_eq!(idx.page_row_range(1, 25), Some(10..25));
    assert_eq!(idx.unencoded_byte_array_data_bytes(), Some(&[12, 34][..]));

    // TooLarge clears previous contents.
    let tight = Limits::default().with_page_index_size_max(2);
    assert_eq!(
        idx.decode(&valid_bytes, 25, &tight),
        Err(IndexError::TooLarge {
            size: valid_bytes.len() as u64,
            limit: 2,
        })
    );
    assert_eq!(idx.page_count(), 0);

    // Missing required field 1 on OffsetIndex.
    let missing_pages = compact::Writer::new().finish();
    assert_eq!(
        idx.decode(&missing_pages, 10, &limits),
        Err(IndexError::MissingField {
            structure: IndexStructure::OffsetIndex,
            field: 1,
        })
    );

    // Duplicate field 1 on OffsetIndex.
    let mut dup_field = compact::Writer::new();
    dup_field.field_list(1, compact::ELEM_STRUCT, 0, |_| {});
    dup_field.field_list(1, compact::ELEM_STRUCT, 0, |_| {});
    assert!(matches!(
        idx.decode(&dup_field.finish(), 10, &limits),
        Err(IndexError::DuplicateField {
            structure: IndexStructure::OffsetIndex,
            field: 1,
            ..
        })
    ));

    // Missing required fields 1, 2, 3 on PageLocation.
    for missing in [1_u8, 2, 3] {
        let mut pl = compact::Writer::new();
        if missing != 1 {
            pl.field_i64(1, 10);
        }
        if missing != 2 {
            pl.field_i32(2, 5);
        }
        if missing != 3 {
            pl.field_i64(3, 0);
        }
        let bytes = compact::offset_index(&[pl.finish()], None);
        assert_eq!(
            idx.decode(&bytes, 10, &limits),
            Err(IndexError::MissingField {
                structure: IndexStructure::PageLocation,
                field: missing,
            })
        );
    }

    // Duplicate field on PageLocation.
    let mut dup_pl = compact::Writer::new();
    dup_pl.field_i64(1, 10);
    dup_pl.field_i64(1, 20);
    dup_pl.field_i32(2, 5);
    dup_pl.field_i64(3, 0);
    let bytes = compact::offset_index(&[dup_pl.finish()], None);
    assert!(matches!(
        idx.decode(&bytes, 10, &limits),
        Err(IndexError::DuplicateField {
            structure: IndexStructure::PageLocation,
            field: 1,
            ..
        })
    ));
}

#[test]
fn offset_index_value_and_invariant_errors() {
    let limits = Limits::default();
    let mut idx = OffsetIndex::new();

    // Negative offset, zero/negative compressed_page_size, negative first_row_index.
    let neg_offset = compact::offset_index(&[compact::page_location(-1, 10, 0)], None);
    assert_invalid_value(
        idx.decode(&neg_offset, 10, &limits),
        IndexStructure::PageLocation,
        1,
    );
    for bad_size in [0, -5] {
        let bad = compact::offset_index(&[compact::page_location(0, bad_size, 0)], None);
        assert_invalid_value(
            idx.decode(&bad, 10, &limits),
            IndexStructure::PageLocation,
            2,
        );
    }
    let neg_row = compact::offset_index(&[compact::page_location(0, 10, -1)], None);
    assert_invalid_value(
        idx.decode(&neg_row, 10, &limits),
        IndexStructure::PageLocation,
        3,
    );

    // Overlapping offsets (100..150 then 149..160).
    let overlap = compact::offset_index(
        &[
            compact::page_location(100, 50, 0),
            compact::page_location(149, 11, 5),
        ],
        None,
    );
    assert_invalid_value(
        idx.decode(&overlap, 10, &limits),
        IndexStructure::PageLocation,
        1,
    );

    // Non-increasing first_row_index (equal and decreasing) after a valid row-0 start.
    for third_row in [5_i64, 3] {
        let non_inc = compact::offset_index(
            &[
                compact::page_location(100, 50, 0),
                compact::page_location(150, 50, 5),
                compact::page_location(200, 50, third_row),
            ],
            None,
        );
        assert_invalid_value(
            idx.decode(&non_inc, 20, &limits),
            IndexStructure::PageLocation,
            3,
        );
    }

    // Non-zero first_row_index on the first page (rows 0..first_row_index uncovered).
    let nonzero_start = compact::offset_index(
        &[
            compact::page_location(100, 50, 5),
            compact::page_location(150, 50, 10),
        ],
        None,
    );
    assert_invalid_value(
        idx.decode(&nonzero_start, 20, &limits),
        IndexStructure::PageLocation,
        3,
    );

    // Empty page_locations on a non-empty row group must be rejected.
    let empty_pages = compact::offset_index(&[], None);
    assert_invalid_value(
        idx.decode(&empty_pages, 10, &limits),
        IndexStructure::OffsetIndex,
        1,
    );

    // first_row_index >= row_group_row_count.
    let oob_row = compact::offset_index(&[compact::page_location(100, 50, 10)], None);
    assert_invalid_value(
        idx.decode(&oob_row, 10, &limits),
        IndexStructure::PageLocation,
        3,
    );
}

#[test]
fn offset_index_unencoded_and_wire_errors() {
    let limits = Limits::default();
    let mut idx = OffsetIndex::new();

    // unencoded_byte_array_data_bytes length mismatch & negative entry.
    let mismatch = compact::offset_index(&[compact::page_location(100, 50, 0)], Some(&[1, 2]));
    assert_eq!(
        idx.decode(&mismatch, 10, &limits),
        Err(IndexError::LengthMismatch {
            structure: IndexStructure::OffsetIndex,
            field: 2,
            expected: 1,
            found: 2,
        })
    );
    let neg_unencoded = compact::offset_index(&[compact::page_location(100, 50, 0)], Some(&[-1]));
    assert_invalid_value(
        idx.decode(&neg_unencoded, 10, &limits),
        IndexStructure::OffsetIndex,
        2,
    );

    // Wrong list element type on field 1.
    let mut wrong_elem = compact::Writer::new();
    wrong_elem.field_list(1, compact::ELEM_I32, 1, |buf| {
        compact::write_zigzag_i64(buf, 42);
    });
    assert_invalid_value(
        idx.decode(&wrong_elem.finish(), 10, &limits),
        IndexStructure::OffsetIndex,
        1,
    );

    // Truncated Thrift.
    assert!(matches!(
        idx.decode(&[], 10, &limits),
        Err(IndexError::Thrift(ThriftError::UnexpectedEof { .. }))
    ));
}

#[test]
fn column_index_valid_limits_and_structural_errors() {
    let limits = Limits::default();
    let mut idx = ColumnIndex::new();

    // Valid ColumnIndex with histograms (fields 6 & 7) and unknown field skipped.
    let mut w = compact::Writer::new();
    w.field_list(1, compact::ELEM_BOOL, 2, |buf| {
        buf.push(2); // false
        buf.push(1); // true
    });
    w.field_list(2, compact::ELEM_BINARY, 2, |buf| {
        compact::write_binary(buf, b"aaa");
        compact::write_binary(buf, b"");
    });
    w.field_list(3, compact::ELEM_BINARY, 2, |buf| {
        compact::write_binary(buf, b"zzz");
        compact::write_binary(buf, b"");
    });
    w.field_i32(4, 1); // Ascending
    w.field_list(5, compact::ELEM_I64, 2, |buf| {
        compact::write_zigzag_i64(buf, 0);
        compact::write_zigzag_i64(buf, 10);
    });
    // Histograms (fields 6 & 7) skipped cleanly.
    w.field_list(6, compact::ELEM_I64, 2, |buf| {
        compact::write_zigzag_i64(buf, 1);
        compact::write_zigzag_i64(buf, 2);
    });
    w.field_list(7, compact::ELEM_I64, 2, |buf| {
        compact::write_zigzag_i64(buf, 3);
        compact::write_zigzag_i64(buf, 4);
    });
    w.field_list(8, compact::ELEM_I64, 2, |buf| {
        compact::write_zigzag_i64(buf, 1);
        compact::write_zigzag_i64(buf, 0);
    });
    w.field_struct(12, &[0]); // unknown struct skipped
    let valid_bytes = w.finish();

    idx.decode(&valid_bytes, &limits).unwrap();
    assert_eq!(idx.page_count(), 2);
    assert_eq!(idx.boundary_order(), BoundaryOrder::Ascending);
    assert!(!idx.is_null_page(0));
    assert!(idx.is_null_page(1));
    assert_eq!(idx.min_value(0), Some(&b"aaa"[..]));
    assert_eq!(idx.max_value(0), Some(&b"zzz"[..]));
    assert_eq!(idx.min_value(1), None);
    assert_eq!(idx.max_value(1), None);
    assert_eq!(idx.null_count(0), Some(0));
    assert_eq!(idx.null_count(1), Some(10));
    assert_eq!(idx.nan_count(0), Some(1));
    assert_eq!(idx.nan_count(1), Some(0));

    // TooLarge clears previous contents.
    let tight = Limits::default().with_page_index_size_max(4);
    assert_eq!(
        idx.decode(&valid_bytes, &tight),
        Err(IndexError::TooLarge {
            size: valid_bytes.len() as u64,
            limit: 4,
        })
    );
    assert_eq!(idx.page_count(), 0);
    assert_eq!(idx.null_count(0), None);
    assert_eq!(idx.nan_count(0), None);

    // Missing required fields 1, 2, 3, 4.
    for missing in [1_u8, 2, 3, 4] {
        let mut m = compact::Writer::new();
        if missing != 1 {
            m.field_list(1, compact::ELEM_BOOL, 0, |_| {});
        }
        if missing != 2 {
            m.field_list(2, compact::ELEM_BINARY, 0, |_| {});
        }
        if missing != 3 {
            m.field_list(3, compact::ELEM_BINARY, 0, |_| {});
        }
        if missing != 4 {
            m.field_i32(4, 0);
        }
        assert_eq!(
            idx.decode(&m.finish(), &limits),
            Err(IndexError::MissingField {
                structure: IndexStructure::ColumnIndex,
                field: missing,
            })
        );
    }

    // Duplicate field 4.
    let mut dup = compact::Writer::new();
    dup.field_list(1, compact::ELEM_BOOL, 0, |_| {});
    dup.field_list(2, compact::ELEM_BINARY, 0, |_| {});
    dup.field_list(3, compact::ELEM_BINARY, 0, |_| {});
    dup.field_i32(4, 0);
    dup.field_i32(4, 1);
    assert!(matches!(
        idx.decode(&dup.finish(), &limits),
        Err(IndexError::DuplicateField {
            structure: IndexStructure::ColumnIndex,
            field: 4,
            ..
        })
    ));
}

#[test]
fn column_index_value_and_length_errors() {
    let limits = Limits::default();
    let mut idx = ColumnIndex::new();

    // Unknown BoundaryOrder.
    for bad_order in [-1, 3, 42] {
        let bytes = compact::column_index(&[], &[], &[], bad_order, None, None);
        assert_invalid_value(idx.decode(&bytes, &limits), IndexStructure::ColumnIndex, 4);
    }

    // Mismatched list lengths for fields 2, 3, 5, 8.
    let bad_min = compact::column_index(&[false], &[], &[b"a"], 0, None, None);
    assert_eq!(
        idx.decode(&bad_min, &limits),
        Err(IndexError::LengthMismatch {
            structure: IndexStructure::ColumnIndex,
            field: 2,
            expected: 1,
            found: 0,
        })
    );
    let bad_max = compact::column_index(&[false], &[b"a"], &[b"a", b"b"], 0, None, None);
    assert_eq!(
        idx.decode(&bad_max, &limits),
        Err(IndexError::LengthMismatch {
            structure: IndexStructure::ColumnIndex,
            field: 3,
            expected: 1,
            found: 2,
        })
    );
    let bad_nulls = compact::column_index(&[false], &[b"a"], &[b"b"], 0, Some(&[0, 1]), None);
    assert_eq!(
        idx.decode(&bad_nulls, &limits),
        Err(IndexError::LengthMismatch {
            structure: IndexStructure::ColumnIndex,
            field: 5,
            expected: 1,
            found: 2,
        })
    );
    let bad_nans = compact::column_index(&[false], &[b"a"], &[b"b"], 0, None, Some(&[0, 1]));
    assert_eq!(
        idx.decode(&bad_nans, &limits),
        Err(IndexError::LengthMismatch {
            structure: IndexStructure::ColumnIndex,
            field: 8,
            expected: 1,
            found: 2,
        })
    );

    // Negative null_counts and nan_counts.
    let neg_nulls = compact::column_index(&[false], &[b"a"], &[b"b"], 0, Some(&[-1]), None);
    assert_invalid_value(
        idx.decode(&neg_nulls, &limits),
        IndexStructure::ColumnIndex,
        5,
    );
    let neg_nans = compact::column_index(&[false], &[b"a"], &[b"b"], 0, None, Some(&[-5]));
    assert_invalid_value(
        idx.decode(&neg_nans, &limits),
        IndexStructure::ColumnIndex,
        8,
    );

    // Invalid bool element byte in null_pages.
    let mut bad_bool = compact::Writer::new();
    bad_bool.field_list(1, compact::ELEM_BOOL, 1, |buf| buf.push(3));
    assert!(matches!(
        idx.decode(&bad_bool.finish(), &limits),
        Err(IndexError::Thrift(ThriftError::InvalidBool { byte: 3, .. }))
    ));

    // Truncated Thrift.
    assert!(matches!(
        idx.decode(&[], &limits),
        Err(IndexError::Thrift(ThriftError::UnexpectedEof { .. }))
    ));
}

#[test]
fn crafted_huge_list_lengths_rejected_before_allocating() {
    let limits = Limits::default();
    let huge_len = 1_000_000_000_usize;

    // OffsetIndex field 1 (page_locations) claiming 1B structs in a tiny payload.
    let mut oi_pages = compact::Writer::new();
    oi_pages.field_list(1, compact::ELEM_STRUCT, huge_len, |_| {});
    let mut offset_index = OffsetIndex::new();
    assert!(matches!(
        offset_index.decode(&oi_pages.finish(), 10, &limits),
        Err(IndexError::Thrift(ThriftError::SizeExceedsInput {
            size: 1_000_000_000,
            ..
        }))
    ));

    // OffsetIndex field 2 (unencoded_byte_array_data_bytes) claiming 1B i64s.
    let mut oi_unencoded = compact::Writer::new();
    oi_unencoded.field_list(1, compact::ELEM_STRUCT, 0, |_| {});
    oi_unencoded.field_list(2, compact::ELEM_I64, huge_len, |_| {});
    assert!(matches!(
        offset_index.decode(&oi_unencoded.finish(), 10, &limits),
        Err(IndexError::Thrift(ThriftError::SizeExceedsInput {
            size: 1_000_000_000,
            ..
        }))
    ));

    // ColumnIndex field 1 (null_pages) claiming 1B bools.
    let mut ci_nulls = compact::Writer::new();
    ci_nulls.field_list(1, compact::ELEM_BOOL, huge_len, |_| {});
    let mut column_index = ColumnIndex::new();
    assert!(matches!(
        column_index.decode(&ci_nulls.finish(), &limits),
        Err(IndexError::Thrift(ThriftError::SizeExceedsInput {
            size: 1_000_000_000,
            ..
        }))
    ));

    // ColumnIndex field 2 (min_values) claiming 1B binaries.
    let mut ci_mins = compact::Writer::new();
    ci_mins.field_list(1, compact::ELEM_BOOL, 0, |_| {});
    ci_mins.field_list(2, compact::ELEM_BINARY, huge_len, |_| {});
    assert!(matches!(
        column_index.decode(&ci_mins.finish(), &limits),
        Err(IndexError::Thrift(ThriftError::SizeExceedsInput {
            size: 1_000_000_000,
            ..
        }))
    ));
}

proptest! {
    #[test]
    fn arbitrary_bytes_never_panic(
        bytes in proptest::collection::vec(any::<u8>(), 0..256),
        row_group_row_count in any::<u64>(),
    ) {
        let limits = Limits::default();
        let mut offset_index = OffsetIndex::new();
        let _ = offset_index.decode(&bytes, row_group_row_count, &limits);
        for page in 0..=offset_index.page_count() {
            let _ = offset_index.page_row_range(page, row_group_row_count);
        }
        let _ = offset_index.unencoded_byte_array_data_bytes();

        let mut column_index = ColumnIndex::new();
        let _ = column_index.decode(&bytes, &limits);
        let _ = column_index.boundary_order();
        for page in 0..=column_index.page_count() {
            let _ = column_index.is_null_page(page);
            let _ = column_index.min_value(page);
            let _ = column_index.max_value(page);
            let _ = column_index.null_count(page);
            let _ = column_index.nan_count(page);
        }
    }
}
