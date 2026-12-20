//! Differential oracle and edge-case tests for row-group, page-index, and Bloom-filter
//! pruning (`ColumnPruner`, `Predicate`, `Value`, `PruneResult`, `PageSelection`).

use std::cmp::Ordering;
use std::sync::Arc;

use parkay::Limits;
use parkay::errors::IndexError;
use parkay::index::{BloomFilter, ColumnIndex, OffsetIndex};
use parkay::read::column::{
    Chunk, ChunkBytes, Codecs, ColumnOutput, ColumnReader, ReadOptions, Stopped, ValuesLayout,
};
use parkay::read::metadata::{ChunkFacts, ChunkSlot, Columns, Metadata, Request};
use parkay::read::pruning::{ColumnPruner, PageSelection, Predicate, PruneResult, Value};
use parkay::schema::{Node, Schema};
use parkay::types::{ColumnOrder, LogicalType, PhysicalType};
use parquet::column::writer::ColumnWriter;
use parquet::data_type::{ByteArray, FixedLenByteArray};
use parquet::file::properties::{EnabledStatistics, WriterProperties};
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;

use super::{compact, decode_bloom, fixture_bytes, open_file, write_col};

// ---------------------------------------------------------------------------------------
// Differential oracle: unpruned ColumnReader + row-by-row predicate evaluation.

#[derive(Debug, Clone)]
enum DecodedValue {
    Bool(bool),
    Int32(i32),
    Int64(i64),
    Float(f32),
    Double(f64),
    Bytes(Vec<u8>),
    DecimalI128(i128),
    Int96Nanos(i64),
}

fn read_column_rows(
    bytes: &[u8],
    schema: &Schema,
    metadata: &Metadata,
    facts: &ChunkFacts,
    row_group: u32,
    column: u32,
) -> Vec<Option<DecodedValue>> {
    let node = schema.column(column).unwrap();
    assert_eq!(
        node.repetition_level_max(),
        0,
        "read_column_rows supports non-repeated columns"
    );
    let slot = ChunkSlot { row_group, column };
    let location = facts.location(slot).unwrap();
    let row_count = metadata.row_group_row_count(row_group).unwrap();
    let row_count_usize = usize::try_from(row_count).unwrap();

    let chunk = Chunk::new(node, location).unwrap();
    let range = chunk.byte_range();
    let start = usize::try_from(range.start).unwrap();
    let end = usize::try_from(range.end).unwrap();
    let chunk_bytes = ChunkBytes::new(&bytes[start..end], range.start);

    let limits = Limits::default();
    let mut reader = ColumnReader::new();
    let mut codecs = Codecs::new();
    let options = ReadOptions::default().with_validate_utf8(false);
    reader.begin(&chunk, &limits, options);

    let layout = chunk.values_layout(ReadOptions::new());
    let nullable = node.definition_level_max() > 0;
    let validity_len = if nullable {
        row_count_usize.div_ceil(8).max(1)
    } else {
        0
    };
    let mut validity = vec![0_u8; validity_len];

    let mut values_buf = match layout {
        ValuesLayout::Bitmap => vec![0_u8; row_count_usize.div_ceil(8).max(1)],
        ValuesLayout::Fixed { value_size } => {
            vec![0_u8; row_count_usize * (value_size as usize).max(1)]
        }
        ValuesLayout::Variable => vec![0_u8; 256 * 1024],
        other => panic!("unexpected layout: {other:?}"),
    };
    let mut offsets_buf = if matches!(layout, ValuesLayout::Variable) {
        vec![0_u8; (row_count_usize + 1) * 4]
    } else {
        Vec::new()
    };

    let mut out = Vec::with_capacity(row_count_usize);
    while out.len() < row_count_usize {
        let remaining = u32::try_from(row_count_usize - out.len()).unwrap();
        let mut output = ColumnOutput::new(&mut values_buf);
        if matches!(layout, ValuesLayout::Variable) {
            output = output.with_offsets(&mut offsets_buf);
        }
        if nullable {
            output = output.with_validity(&mut validity);
        }

        let progress = reader
            .read(chunk_bytes, &mut codecs, &mut output, remaining)
            .unwrap();
        let n = progress.row_count() as usize;
        assert!(n > 0 || progress.stopped() == Stopped::ChunkEnd);

        for i in 0..n {
            let is_valid = !nullable || ((validity[i / 8] >> (i % 8)) & 1) != 0;
            if !is_valid {
                out.push(None);
                continue;
            }
            let decoded = decode_output_row(node, layout, &values_buf, &offsets_buf, i);
            out.push(Some(decoded));
        }
        if progress.stopped() == Stopped::ChunkEnd {
            break;
        }
    }
    assert_eq!(out.len(), row_count_usize);
    out
}

fn decode_output_row(
    node: Node<'_>,
    layout: ValuesLayout,
    values: &[u8],
    offsets: &[u8],
    index: usize,
) -> DecodedValue {
    match (node.physical_type().unwrap(), node.logical_type(), layout) {
        (PhysicalType::Boolean, _, ValuesLayout::Bitmap) => {
            DecodedValue::Bool(((values[index / 8] >> (index % 8)) & 1) != 0)
        }
        (PhysicalType::Int32, _, ValuesLayout::Fixed { value_size: 4 }) => {
            let b: [u8; 4] = values[index * 4..index * 4 + 4].try_into().unwrap();
            DecodedValue::Int32(i32::from_le_bytes(b))
        }
        (PhysicalType::Int64, _, ValuesLayout::Fixed { value_size: 8 }) => {
            let b: [u8; 8] = values[index * 8..index * 8 + 8].try_into().unwrap();
            DecodedValue::Int64(i64::from_le_bytes(b))
        }
        (PhysicalType::Float, _, ValuesLayout::Fixed { value_size: 4 }) => {
            let b: [u8; 4] = values[index * 4..index * 4 + 4].try_into().unwrap();
            DecodedValue::Float(f32::from_le_bytes(b))
        }
        (PhysicalType::Double, _, ValuesLayout::Fixed { value_size: 8 }) => {
            let b: [u8; 8] = values[index * 8..index * 8 + 8].try_into().unwrap();
            DecodedValue::Double(f64::from_le_bytes(b))
        }
        (PhysicalType::Int96, _, ValuesLayout::Fixed { value_size: 8 }) => {
            let b: [u8; 8] = values[index * 8..index * 8 + 8].try_into().unwrap();
            DecodedValue::Int96Nanos(i64::from_le_bytes(b))
        }
        (_, Some(LogicalType::Decimal { .. }), ValuesLayout::Fixed { value_size: 16 }) => {
            let b: [u8; 16] = values[index * 16..index * 16 + 16].try_into().unwrap();
            DecodedValue::DecimalI128(i128::from_le_bytes(b))
        }
        (PhysicalType::FixedLenByteArray, _, ValuesLayout::Fixed { value_size }) => {
            let w = value_size as usize;
            DecodedValue::Bytes(values[index * w..index * w + w].to_vec())
        }
        (PhysicalType::ByteArray, _, ValuesLayout::Variable) => {
            let start = i32::from_le_bytes(offsets[index * 4..index * 4 + 4].try_into().unwrap());
            let end = i32::from_le_bytes(
                offsets[(index + 1) * 4..(index + 1) * 4 + 4]
                    .try_into()
                    .unwrap(),
            );
            DecodedValue::Bytes(
                values[usize::try_from(start).unwrap()..usize::try_from(end).unwrap()].to_vec(),
            )
        }
        other => panic!("unexpected column layout: {other:?}"),
    }
}

fn decimal_be_bytes_to_i128(bytes: &[u8]) -> i128 {
    assert!(!bytes.is_empty() && bytes.len() <= 16);
    let pad = if (bytes[0] & 0x80) != 0 { 0xFF } else { 0x00 };
    let mut buf = [pad; 16];
    buf[16 - bytes.len()..].copy_from_slice(bytes);
    i128::from_be_bytes(buf)
}

fn int96_to_unix_nanos(bytes: &[u8; 12]) -> i64 {
    const JULIAN_EPOCH_DAY: i64 = 2_440_588;
    const NANOS_PER_DAY: i64 = 86_400_000_000_000;
    let nanos = i64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    let julian_day = i32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    (i64::from(julian_day) - JULIAN_EPOCH_DAY) * NANOS_PER_DAY + nanos
}

fn f16_partial_cmp_oracle(a_bytes: &[u8], b_bytes: &[u8]) -> Option<Ordering> {
    let a = u16::from_le_bytes(a_bytes.try_into().unwrap());
    let b = u16::from_le_bytes(b_bytes.try_into().unwrap());
    let a_nan = (a & 0x7C00) == 0x7C00 && (a & 0x03FF) != 0;
    let b_nan = (b & 0x7C00) == 0x7C00 && (b & 0x03FF) != 0;
    if a_nan || b_nan {
        return None;
    }
    if a.trailing_zeros() >= 15 && b.trailing_zeros() >= 15 {
        return Some(Ordering::Equal);
    }
    let key = |bits: u16| -> i16 {
        let mut s = bits.cast_signed();
        s ^= ((s >> 15).cast_unsigned() >> 1).cast_signed();
        s
    };
    Some(key(a).cmp(&key(b)))
}

fn eval_row_cmp(node: Node<'_>, row: &DecodedValue, target: Value<'_>) -> Option<Ordering> {
    let is_unsigned = matches!(
        node.logical_type(),
        Some(LogicalType::Integer { signed: false, .. })
    );
    let is_float16 = node.logical_type() == Some(LogicalType::Float16);
    match (row, target) {
        (DecodedValue::Bool(a), Value::Boolean(b)) => Some(a.cmp(&b)),
        (DecodedValue::Int32(a), Value::Int32(b)) => {
            if is_unsigned {
                Some(a.cast_unsigned().cmp(&b.cast_unsigned()))
            } else {
                Some(a.cmp(&b))
            }
        }
        (DecodedValue::Int64(a), Value::Int64(b)) => {
            if is_unsigned {
                Some(a.cast_unsigned().cmp(&b.cast_unsigned()))
            } else {
                Some(a.cmp(&b))
            }
        }
        (DecodedValue::Float(a), Value::Float(b)) => a.partial_cmp(&b),
        (DecodedValue::Double(a), Value::Double(b)) => a.partial_cmp(&b),
        (DecodedValue::Bytes(a), Value::ByteArray(b)) => Some(a.as_slice().cmp(b)),
        (DecodedValue::Bytes(a), Value::FixedLenByteArray(b)) => {
            if is_float16 {
                f16_partial_cmp_oracle(a, b)
            } else {
                Some(a.as_slice().cmp(b))
            }
        }
        (DecodedValue::DecimalI128(a), Value::ByteArray(b) | Value::FixedLenByteArray(b)) => {
            Some(a.cmp(&decimal_be_bytes_to_i128(b)))
        }
        (DecodedValue::Int96Nanos(a), Value::Int96(b)) => Some(a.cmp(&int96_to_unix_nanos(&b))),
        other => panic!("oracle type mismatch: {other:?}"),
    }
}

fn row_matches_predicate(
    node: Node<'_>,
    row: Option<&DecodedValue>,
    predicate: &Predicate<'_>,
) -> bool {
    match predicate {
        Predicate::IsNull => row.is_none(),
        Predicate::IsNotNull => row.is_some(),
        _ => {
            let Some(val) = row else {
                return false;
            };
            match predicate {
                Predicate::Eq(t) => eval_row_cmp(node, val, *t) == Some(Ordering::Equal),
                Predicate::NotEq(t) => eval_row_cmp(node, val, *t) != Some(Ordering::Equal),
                Predicate::Lt(t) => eval_row_cmp(node, val, *t) == Some(Ordering::Less),
                Predicate::LtEq(t) => matches!(
                    eval_row_cmp(node, val, *t),
                    Some(Ordering::Less | Ordering::Equal)
                ),
                Predicate::Gt(t) => eval_row_cmp(node, val, *t) == Some(Ordering::Greater),
                Predicate::GtEq(t) => matches!(
                    eval_row_cmp(node, val, *t),
                    Some(Ordering::Greater | Ordering::Equal)
                ),
                Predicate::Between { low, high } => {
                    matches!(
                        eval_row_cmp(node, val, *low),
                        Some(Ordering::Greater | Ordering::Equal)
                    ) && matches!(
                        eval_row_cmp(node, val, *high),
                        Some(Ordering::Less | Ordering::Equal)
                    )
                }
                Predicate::In(vals) => vals
                    .iter()
                    .any(|t| eval_row_cmp(node, val, *t) == Some(Ordering::Equal)),
                _ => unreachable!(),
            }
        }
    }
}

#[derive(Default, Debug)]
struct PruneCounts {
    rg_exclude: usize,
    rg_all_match: usize,
    page_exclude: usize,
    page_all_match: usize,
    bloom_exclude: usize,
}

fn check_soundness(ctx: &str, result: PruneResult, matching: usize, total: usize) {
    match result {
        PruneResult::Exclude => {
            assert_eq!(
                matching, 0,
                "{ctx}: SOUNDNESS VIOLATION: returned Exclude, but {matching}/{total} rows matched"
            );
        }
        PruneResult::AllMatch => {
            assert_eq!(
                matching, total,
                "{ctx}: SOUNDNESS VIOLATION: returned AllMatch, but only {matching}/{total} rows matched"
            );
        }
        PruneResult::MayMatch => {}
    }
}

fn decode_page_indexes(
    bytes: &[u8],
    facts: &ChunkFacts,
    slot: ChunkSlot,
    rg_rows: u64,
    limits: &Limits,
    column_index: &mut ColumnIndex,
    offset_index: &mut OffsetIndex,
) -> bool {
    let Some(locs) = facts.page_index_locations(slot) else {
        return false;
    };
    let (Some(ci_range), Some(oi_range)) = (locs.column_index(), locs.offset_index()) else {
        return false;
    };
    column_index
        .decode(
            &bytes[usize::try_from(ci_range.offset()).unwrap()
                ..usize::try_from(ci_range.end()).unwrap()],
            limits,
        )
        .unwrap();
    offset_index
        .decode(
            &bytes[usize::try_from(oi_range.offset()).unwrap()
                ..usize::try_from(oi_range.end()).unwrap()],
            rg_rows,
            limits,
        )
        .unwrap();
    true
}

struct PageCheckCtx<'a> {
    ctx: &'a str,
    pruner: &'a ColumnPruner,
    node: Node<'a>,
    column_index: &'a ColumnIndex,
    offset_index: &'a OffsetIndex,
    rg_rows: u64,
    rows: &'a [Option<DecodedValue>],
}

fn check_page_pruning(
    p: &PageCheckCtx<'_>,
    pred: &Predicate<'_>,
    selection: &mut PageSelection,
    counts: &mut PruneCounts,
) {
    p.pruner
        .prune_pages(p.column_index, p.offset_index, p.rg_rows, pred, selection)
        .unwrap();
    assert_eq!(selection.page_count(), p.column_index.page_count());
    for (page, &res) in selection.results().iter().enumerate() {
        let page_u32 = u32::try_from(page).unwrap();
        let range = p.offset_index.page_row_range(page_u32, p.rg_rows).unwrap();
        let page_rows =
            &p.rows[usize::try_from(range.start).unwrap()..usize::try_from(range.end).unwrap()];
        let page_matching = page_rows
            .iter()
            .filter(|r| row_matches_predicate(p.node, r.as_ref(), pred))
            .count();
        check_soundness(
            &format!("{} [page={page}]", p.ctx),
            res,
            page_matching,
            page_rows.len(),
        );
        match res {
            PruneResult::Exclude => counts.page_exclude += 1,
            PruneResult::AllMatch => counts.page_all_match += 1,
            PruneResult::MayMatch => {}
        }
    }
}

fn verify_file_column(
    name: &str,
    bytes: &[u8],
    column: u32,
    predicates: &[Predicate<'_>],
) -> PruneCounts {
    let limits = Limits::default();
    let (schema, metadata) = open_file(bytes, &limits);
    let created_by = metadata.created_by().unwrap();
    let column_orders: Option<Vec<ColumnOrder>> = metadata
        .column_orders()
        .unwrap()
        .map(|iter| iter.collect::<Result<Vec<_>, _>>().unwrap());
    let col_order = column_orders.as_ref().map(|v| v[column as usize]);
    let node = schema.column(column).unwrap();
    let pruner = ColumnPruner::new(node, col_order, created_by);

    let mut facts = ChunkFacts::new();
    let request = Request::new(Columns::All, 0..metadata.row_group_count())
        .with_location()
        .with_statistics()
        .with_page_index_locations()
        .with_bloom_filter_locations();
    metadata.extract(&request, &mut facts).unwrap();

    let mut column_index = ColumnIndex::new();
    let mut offset_index = OffsetIndex::new();
    let mut selection = PageSelection::new();
    let mut counts = PruneCounts::default();

    for row_group in 0..metadata.row_group_count() {
        let rg_rows = metadata.row_group_row_count(row_group).unwrap();
        let rows = read_column_rows(bytes, &schema, &metadata, &facts, row_group, column);
        let slot = ChunkSlot { row_group, column };
        let stats = facts.statistics(slot);
        let has_page_index = decode_page_indexes(
            bytes,
            &facts,
            slot,
            rg_rows,
            &limits,
            &mut column_index,
            &mut offset_index,
        );
        let bloom = decode_bloom(bytes, &facts, slot, &limits);

        for pred in predicates {
            let matching = rows
                .iter()
                .filter(|r| row_matches_predicate(node, r.as_ref(), pred))
                .count();
            let ctx = format!(
                "{name} rg={row_group} col={column} ({}) pred={pred:?}",
                node.name()
            );

            if let Some(st) = stats {
                let res = pruner.prune_row_group(st, &metadata, &facts, rg_rows, pred);
                check_soundness(&format!("{ctx} [rg-stats]"), res, matching, rows.len());
                match res {
                    PruneResult::Exclude => counts.rg_exclude += 1,
                    PruneResult::AllMatch => counts.rg_all_match += 1,
                    PruneResult::MayMatch => {}
                }
            }

            if has_page_index {
                check_page_pruning(
                    &PageCheckCtx {
                        ctx: &ctx,
                        pruner: &pruner,
                        node,
                        column_index: &column_index,
                        offset_index: &offset_index,
                        rg_rows,
                        rows: &rows,
                    },
                    pred,
                    &mut selection,
                    &mut counts,
                );
            }

            if let Some(bf) = bloom {
                let res = pruner.prune_bloom(&bf, pred);
                assert_ne!(
                    res,
                    PruneResult::AllMatch,
                    "{ctx} [bloom]: Bloom filter must never return AllMatch"
                );
                check_soundness(&format!("{ctx} [bloom]"), res, matching, rows.len());
                if res == PruneResult::Exclude {
                    counts.bloom_exclude += 1;
                }
            }
        }
    }

    counts
}

// ---------------------------------------------------------------------------------------
// Real parquet-testing fixture differential tests.

fn build_float_predicates<'a>(
    values: &[Value<'a>],
    between_pairs: &[(Value<'a>, Value<'a>)],
    in_slices: &[&'a [Value<'a>]],
) -> Vec<Predicate<'a>> {
    let mut preds = Vec::new();
    for &val in values {
        preds.push(Predicate::Eq(val));
        preds.push(Predicate::NotEq(val));
        preds.push(Predicate::Lt(val));
        preds.push(Predicate::LtEq(val));
        preds.push(Predicate::Gt(val));
        preds.push(Predicate::GtEq(val));
    }
    for &(low, high) in between_pairs {
        preds.push(Predicate::Between { low, high });
    }
    for &slice in in_slices {
        preds.push(Predicate::In(slice));
    }
    preds.push(Predicate::IsNull);
    preds.push(Predicate::IsNotNull);
    preds
}

#[test]
fn floating_orders_nan_count_differential_oracle() {
    let bytes = fixture_bytes("floating_orders_nan_count.parquet");
    let limits = Limits::default();
    let (schema, metadata) = open_file(&bytes, &limits);
    assert_eq!(metadata.row_group_count(), 5);

    let f32_vals = [
        f32::NEG_INFINITY,
        -10.0,
        -1.0,
        -0.0,
        0.0,
        1.0,
        10.0,
        f32::INFINITY,
        f32::NAN,
    ]
    .map(Value::Float);
    let f32_in_zero = [Value::Float(-0.0), Value::Float(100.0)];
    let f32_in_nan = [Value::Float(f32::NAN)];
    let f32_preds = build_float_predicates(
        &f32_vals,
        &[
            (Value::Float(-0.0), Value::Float(0.0)),
            (Value::Float(-100.0), Value::Float(100.0)),
            (Value::Float(1.0), Value::Float(-1.0)),
            (Value::Float(f32::NAN), Value::Float(1.0)),
        ],
        &[&f32_in_zero, &f32_in_nan, &[]],
    );

    let f64_vals = [
        f64::NEG_INFINITY,
        -10.0,
        -1.0,
        -0.0,
        0.0,
        1.0,
        10.0,
        f64::INFINITY,
        f64::NAN,
    ]
    .map(Value::Double);
    let f64_in_zero = [Value::Double(-0.0), Value::Double(100.0)];
    let f64_preds = build_float_predicates(
        &f64_vals,
        &[
            (Value::Double(-0.0), Value::Double(0.0)),
            (Value::Double(-100.0), Value::Double(100.0)),
        ],
        &[&f64_in_zero],
    );

    let f16_raw: [[u8; 2]; 7] =
        [0xFC00_u16, 0xC000, 0x8000, 0x0000, 0x4000, 0x7C00, 0x7E00].map(u16::to_le_bytes);
    let f16_vals: Vec<Value<'_>> = f16_raw
        .iter()
        .map(|b| Value::FixedLenByteArray(b.as_slice()))
        .collect();
    let f16_in_zero = [f16_vals[2], f16_vals[4]];
    let f16_preds = build_float_predicates(
        &f16_vals,
        &[(f16_vals[2], f16_vals[3]), (f16_vals[0], f16_vals[5])],
        &[&f16_in_zero],
    );

    let mut total_rg_exclude = 0_usize;
    let mut total_rg_all_match = 0_usize;
    let mut total_page_exclude = 0_usize;
    let mut total_page_all_match = 0_usize;

    for col in 0..schema.column_count() {
        let node = schema.column(col).unwrap();
        let preds = match node.physical_type().unwrap() {
            PhysicalType::Float => &f32_preds,
            PhysicalType::Double => &f64_preds,
            PhysicalType::FixedLenByteArray => &f16_preds,
            other => panic!("unexpected physical type in floating_orders_nan_count: {other:?}"),
        };
        let counts = verify_file_column("floating_orders_nan_count.parquet", &bytes, col, preds);
        total_rg_exclude += counts.rg_exclude;
        total_rg_all_match += counts.rg_all_match;
        total_page_exclude += counts.page_exclude;
        total_page_all_match += counts.page_all_match;
    }

    assert!(total_rg_exclude > 0, "expected row-group Excludes");
    assert!(total_rg_all_match > 0, "expected row-group AllMatches");
    assert!(total_page_exclude > 0, "expected page Excludes");
    assert!(total_page_all_match > 0, "expected page AllMatches");
}

#[test]
fn legacy_nan_and_float16_fixtures_differential_oracle() {
    let f64_preds = [
        Predicate::Eq(Value::Double(0.0)),
        Predicate::Eq(Value::Double(-0.0)),
        Predicate::Eq(Value::Double(1.0)),
        Predicate::Eq(Value::Double(f64::NAN)),
        Predicate::NotEq(Value::Double(1.0)),
        Predicate::NotEq(Value::Double(f64::NAN)),
        Predicate::Lt(Value::Double(0.0)),
        Predicate::Lt(Value::Double(100.0)),
        Predicate::Gt(Value::Double(-100.0)),
        Predicate::IsNull,
        Predicate::IsNotNull,
    ];
    for name in ["nan_in_stats.parquet", "single_nan.parquet"] {
        let bytes = fixture_bytes(name);
        let _ = verify_file_column(name, &bytes, 0, &f64_preds);
    }

    let f16_neg_one = 0xBC00_u16.to_le_bytes();
    let f16_neg_zero = 0x8000_u16.to_le_bytes();
    let f16_pos_zero = 0x0000_u16.to_le_bytes();
    let f16_pos_one = 0x3C00_u16.to_le_bytes();
    let f16_ten = 0x4900_u16.to_le_bytes();
    let f16_nan = 0x7E00_u16.to_le_bytes();
    let f16_preds = [
        Predicate::Eq(Value::FixedLenByteArray(&f16_neg_zero)),
        Predicate::Eq(Value::FixedLenByteArray(&f16_pos_zero)),
        Predicate::Eq(Value::FixedLenByteArray(&f16_ten)),
        Predicate::Eq(Value::FixedLenByteArray(&f16_nan)),
        Predicate::NotEq(Value::FixedLenByteArray(&f16_ten)),
        Predicate::Lt(Value::FixedLenByteArray(&f16_neg_one)),
        Predicate::Gt(Value::FixedLenByteArray(&f16_pos_one)),
        Predicate::Gt(Value::FixedLenByteArray(&f16_ten)),
        Predicate::IsNull,
        Predicate::IsNotNull,
    ];
    for name in [
        "float16_nonzeros_and_nans.parquet",
        "float16_zeros_and_nans.parquet",
    ] {
        let bytes = fixture_bytes(name);
        let counts = verify_file_column(name, &bytes, 0, &f16_preds);
        assert!(
            counts.rg_exclude > 0,
            "{name}: expected Exclude on > 10.0 / NaN"
        );
    }
}

#[test]
fn int96_timestamp_order_differential_oracle_and_type_defined_untrusted() {
    let bytes = fixture_bytes("int96_timestamp_order.parquet");
    let make_int96 = |julian_day: i32, nanos: i64| -> [u8; 12] {
        let mut b = [0_u8; 12];
        b[0..8].copy_from_slice(&nanos.to_le_bytes());
        b[8..12].copy_from_slice(&julian_day.to_le_bytes());
        b
    };

    let before_all = make_int96(2_439_999, 0);
    let early = make_int96(2_440_000, 123);
    let mid = make_int96(2_440_588, 5000);
    let next_day = make_int96(2_440_589, 0);
    let after_all = make_int96(2_440_590, 0);

    let preds = [
        Predicate::Eq(Value::Int96(before_all)),
        Predicate::Eq(Value::Int96(early)),
        Predicate::Eq(Value::Int96(mid)),
        Predicate::Eq(Value::Int96(next_day)),
        Predicate::Eq(Value::Int96(after_all)),
        Predicate::NotEq(Value::Int96(before_all)),
        Predicate::Lt(Value::Int96(early)),
        Predicate::Lt(Value::Int96(after_all)),
        Predicate::Gt(Value::Int96(next_day)),
        Predicate::Gt(Value::Int96(before_all)),
        Predicate::Between {
            low: Value::Int96(before_all),
            high: Value::Int96(after_all),
        },
        Predicate::Between {
            low: Value::Int96(after_all),
            high: Value::Int96(after_all),
        },
        Predicate::IsNull,
        Predicate::IsNotNull,
    ];

    let counts = verify_file_column("int96_timestamp_order.parquet", &bytes, 0, &preds);
    assert!(counts.rg_exclude > 0, "expected INT96 row-group Excludes");
    assert!(
        counts.rg_all_match > 0,
        "expected INT96 row-group AllMatches"
    );
    assert!(counts.page_exclude > 0, "expected INT96 page Excludes");
    assert!(counts.page_all_match > 0, "expected INT96 page AllMatches");

    // Verify INT96 under TypeDefined order is untrusted (MayMatch for value bounds).
    let limits = Limits::default();
    let (schema, metadata) = open_file(&bytes, &limits);
    let mut facts = ChunkFacts::new();
    metadata
        .extract(
            &Request::new(Columns::All, 0..1).with_statistics(),
            &mut facts,
        )
        .unwrap();
    let stats = facts
        .statistics(ChunkSlot {
            row_group: 0,
            column: 0,
        })
        .unwrap();
    let rg_rows = metadata.row_group_row_count(0).unwrap();
    let pruner_untrusted = ColumnPruner::new(
        schema.column(0).unwrap(),
        Some(ColumnOrder::TypeDefined),
        None,
    );
    assert_eq!(
        pruner_untrusted.prune_row_group(
            stats,
            &metadata,
            &facts,
            rg_rows,
            &Predicate::Eq(Value::Int96(before_all))
        ),
        PruneResult::MayMatch
    );
}

#[test]
fn binary_truncated_min_max_never_drops_matching_rows() {
    let bytes = fixture_bytes("binary_truncated_min_max.parquet");
    let limits = Limits::default();
    let (schema, _) = open_file(&bytes, &limits);

    let in_vals = [Value::from("Al"), Value::from("Zzz")];
    let preds = [
        Predicate::Eq(Value::from("A")),
        Predicate::Eq(Value::from("Al")),
        Predicate::Eq(Value::from("Alice Johnson")),
        Predicate::Eq(Value::from("Blart Versenwald III")),
        Predicate::Eq(Value::from("C")),
        Predicate::Eq(Value::from("Zzz")),
        Predicate::NotEq(Value::from("Al")),
        Predicate::Lt(Value::from("A")),
        Predicate::Lt(Value::from("Al")),
        Predicate::Lt(Value::from("Z")),
        Predicate::Gt(Value::from("Z")),
        Predicate::GtEq(Value::from("A")),
        Predicate::Between {
            low: Value::from("A"),
            high: Value::from("Z"),
        },
        Predicate::In(&in_vals),
        Predicate::IsNull,
        Predicate::IsNotNull,
    ];

    let mut total_exclude = 0_usize;
    for col in 0..schema.column_count() {
        let counts = verify_file_column("binary_truncated_min_max.parquet", &bytes, col, &preds);
        total_exclude += counts.rg_exclude + counts.page_exclude;
    }
    assert!(
        total_exclude > 0,
        "expected out-of-range Excludes on truncated bounds"
    );
}

#[test]
fn null_pages_tiny_pages_and_bloom_fixtures_differential_oracle() {
    // int32_with_null_pages.parquet
    let bytes = fixture_bytes("int32_with_null_pages.parquet");
    let preds = [
        Predicate::Eq(Value::Int32(0)),
        Predicate::Eq(Value::Int32(i32::MIN)),
        Predicate::Eq(Value::Int32(i32::MAX)),
        Predicate::Lt(Value::Int32(0)),
        Predicate::Gt(Value::Int32(0)),
        Predicate::IsNull,
        Predicate::IsNotNull,
    ];
    let counts = verify_file_column("int32_with_null_pages.parquet", &bytes, 0, &preds);
    assert!(counts.page_exclude > 0, "expected null-page Excludes");
    assert!(
        counts.page_all_match > 0,
        "expected null-page AllMatches for IsNull"
    );

    // alltypes_tiny_pages.parquet (int32 id column 0 and bool column 1)
    let tiny_bytes = fixture_bytes("alltypes_tiny_pages.parquet");
    let id_preds = [
        Predicate::Eq(Value::Int32(-1)),
        Predicate::Eq(Value::Int32(0)),
        Predicate::Eq(Value::Int32(500)),
        Predicate::Eq(Value::Int32(99_999)),
        Predicate::Between {
            low: Value::Int32(100),
            high: Value::Int32(200),
        },
        Predicate::IsNull,
        Predicate::IsNotNull,
    ];
    let tiny_counts = verify_file_column("alltypes_tiny_pages.parquet", &tiny_bytes, 0, &id_preds);
    assert!(
        tiny_counts.page_exclude > 0,
        "expected many page Excludes in alltypes_tiny_pages"
    );
    assert!(
        tiny_counts.page_all_match > 0,
        "expected page AllMatches in alltypes_tiny_pages"
    );

    // data_index_bloom_encoding_with_length.parquet
    let bloom_bytes = fixture_bytes("data_index_bloom_encoding_with_length.parquet");
    let absent_in = [
        Value::from("definitely-not-here-1"),
        Value::from("definitely-not-here-2"),
    ];
    let str_preds = [
        Predicate::Eq(Value::from("Hello")),
        Predicate::Eq(Value::from("definitely-not-in-this-file")),
        Predicate::In(&absent_in),
        Predicate::IsNull,
        Predicate::IsNotNull,
    ];
    let bloom_counts = verify_file_column(
        "data_index_bloom_encoding_with_length.parquet",
        &bloom_bytes,
        0,
        &str_preds,
    );
    assert!(
        bloom_counts.bloom_exclude > 0,
        "expected Bloom Excludes on absent strings"
    );
}

// ---------------------------------------------------------------------------------------
// arrow-rs generated fixtures: unsigned ints, decimals, booleans, repeated lists, bloom.

fn minimal_be_decimal(v: i64) -> ByteArray {
    let full = v.to_be_bytes();
    let pad = if v < 0 { 0xFF } else { 0x00 };
    let mut start = 0;
    while start + 1 < full.len() && full[start] == pad && ((full[start + 1] & 0x80) != 0) == (v < 0)
    {
        start += 1;
    }
    ByteArray::from(full[start..].to_vec())
}

fn write_multi_type_row_group(
    rg: &mut parquet::file::writer::SerializedRowGroupWriter<'_, &mut Vec<u8>>,
    u32s: &[i32],
    u64s: &[i64],
    decs: &[i64],
    bools: &[Option<bool>],
    flbas: &[[u8; 4]],
) {
    write_col!(rg, Int32ColumnWriter, u32s);
    write_col!(rg, Int64ColumnWriter, u64s);
    let flba_decs: Vec<_> = decs
        .iter()
        .map(|v| FixedLenByteArray::from(v.to_be_bytes().to_vec()))
        .collect();
    write_col!(rg, FixedLenByteArrayColumnWriter, &flba_decs);
    let ba_decs: Vec<_> = decs.iter().map(|&v| minimal_be_decimal(v)).collect();
    write_col!(rg, ByteArrayColumnWriter, &ba_decs);
    let def_levels: Vec<i16> = bools.iter().map(|b| i16::from(b.is_some())).collect();
    let dense: Vec<bool> = bools.iter().filter_map(|&b| b).collect();
    write_col!(rg, BoolColumnWriter, &dense, Some(&def_levels));
    let fixed_bytes: Vec<_> = flbas
        .iter()
        .map(|b| FixedLenByteArray::from(b.to_vec()))
        .collect();
    write_col!(rg, FixedLenByteArrayColumnWriter, &fixed_bytes);
}

fn build_multi_type_pruning_fixture() -> Vec<u8> {
    let arrow_schema = Arc::new(
        parse_message_type(
            "message prune_types {
                REQUIRED INT32 u32_col (INTEGER(32, false));
                REQUIRED INT64 u64_col (INTEGER(64, false));
                REQUIRED FIXED_LEN_BYTE_ARRAY (8) dec_flba (DECIMAL(18, 2));
                REQUIRED BINARY dec_ba (DECIMAL(18, 2));
                OPTIONAL BOOLEAN bool_col;
                REQUIRED FIXED_LEN_BYTE_ARRAY (4) flba_col;
            }",
        )
        .unwrap(),
    );
    let props = Arc::new(
        WriterProperties::builder()
            .set_statistics_enabled(EnabledStatistics::Page)
            .build(),
    );
    let mut bytes = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut bytes, arrow_schema, props).unwrap();
    let rg_specs = [
        (
            [10_i32, 20, 30],
            [100_i64, 200, 300],
            [-500_i64, -10, -1],
            [Some(false), Some(false), Some(false)],
            [*b"aaaa", *b"bbbb", *b"cccc"],
        ),
        (
            [
                u32::MAX.cast_signed(),
                (u32::MAX - 5).cast_signed(),
                (i32::MAX as u32 + 1).cast_signed(),
            ],
            [
                u64::MAX.cast_signed(),
                (u64::MAX - 5).cast_signed(),
                (i64::MAX as u64 + 1).cast_signed(),
            ],
            [1, 128, 50_000],
            [Some(true), None, Some(true)],
            [*b"xxxx", *b"yyyy", *b"zzzz"],
        ),
    ];
    for (u32s, u64s, decs, bools, flbas) in &rg_specs {
        let mut rg = writer.next_row_group().unwrap();
        write_multi_type_row_group(&mut rg, u32s, u64s, decs, bools, flbas);
        rg.close().unwrap();
    }
    writer.close().unwrap();
    bytes
}

#[test]
fn arrow_rs_generated_unsigned_decimals_booleans_and_bytes_oracle() {
    let bytes = build_multi_type_pruning_fixture();

    // Column 0: UINT32 — values above i32::MAX must sort GREATER than 10..30!
    let u32_counts = verify_file_column(
        "generated_u32",
        &bytes,
        0,
        &[
            Predicate::Lt(Value::Int32(100)),
            Predicate::Gt(Value::Int32(100)),
            Predicate::Eq(Value::Int32(u32::MAX.cast_signed())),
            Predicate::Eq(Value::Int32(20)),
        ],
    );
    assert!(u32_counts.rg_exclude >= 4);
    assert!(u32_counts.rg_all_match >= 2);

    // Column 1: UINT64
    let u64_counts = verify_file_column(
        "generated_u64",
        &bytes,
        1,
        &[
            Predicate::Lt(Value::Int64(500)),
            Predicate::Gt(Value::Int64(500)),
            Predicate::Eq(Value::Int64(u64::MAX.cast_signed())),
        ],
    );
    assert!(u64_counts.rg_exclude >= 3);
    assert!(u64_counts.rg_all_match >= 2);

    // Column 2: FLBA Decimal
    let neg_one_8 = (-1_i64).to_be_bytes();
    let zero_8 = 0_i64.to_be_bytes();
    let pos_ten_8 = 10_i64.to_be_bytes();
    let dec_flba_counts = verify_file_column(
        "generated_dec_flba",
        &bytes,
        2,
        &[
            Predicate::Lt(Value::FixedLenByteArray(&zero_8)),
            Predicate::Gt(Value::FixedLenByteArray(&zero_8)),
            Predicate::Eq(Value::FixedLenByteArray(&neg_one_8)),
            Predicate::Eq(Value::FixedLenByteArray(&pos_ten_8)),
        ],
    );
    assert!(dec_flba_counts.rg_exclude >= 3);
    assert!(dec_flba_counts.rg_all_match >= 2);

    // Column 3: BYTE_ARRAY Decimal with varying lengths (compare 1-byte [0xFF] and 2-byte [0xFF, 0xFF]!)
    let neg_one_1 = [0xFF_u8];
    let neg_one_2 = [0xFF_u8, 0xFF];
    let zero_1 = [0x00_u8];
    let pos_128_2 = [0x00_u8, 0x80];
    let dec_ba_counts = verify_file_column(
        "generated_dec_ba",
        &bytes,
        3,
        &[
            Predicate::Lt(Value::ByteArray(&zero_1)),
            Predicate::Gt(Value::ByteArray(&zero_1)),
            Predicate::Eq(Value::ByteArray(&neg_one_1)),
            Predicate::Eq(Value::ByteArray(&neg_one_2)),
            Predicate::Eq(Value::ByteArray(&pos_128_2)),
        ],
    );
    assert!(dec_ba_counts.rg_exclude >= 4);
    assert!(dec_ba_counts.rg_all_match >= 2);

    // Column 4: BOOLEAN (RG 0 all-false non-null, RG 1 true + null)
    let bool_counts = verify_file_column(
        "generated_bool",
        &bytes,
        4,
        &[
            Predicate::Eq(Value::Boolean(false)),
            Predicate::Eq(Value::Boolean(true)),
            Predicate::IsNull,
            Predicate::IsNotNull,
        ],
    );
    assert!(bool_counts.rg_exclude >= 3);
    assert!(bool_counts.rg_all_match >= 2);

    // Column 5: FLBA unsigned bytes
    let flba_counts = verify_file_column(
        "generated_flba",
        &bytes,
        5,
        &[
            Predicate::Lt(Value::FixedLenByteArray(b"mmmm")),
            Predicate::Gt(Value::FixedLenByteArray(b"mmmm")),
            Predicate::Eq(Value::FixedLenByteArray(b"bbbb")),
        ],
    );
    assert!(flba_counts.rg_exclude >= 3);
    assert!(flba_counts.rg_all_match >= 2);
}

#[test]
fn repeated_column_never_compares_null_count_against_row_count() {
    // 2 top-level rows, each is a list of [None, Some(1)] -> 2 leaf nulls == 2 top-level rows!
    // Must NOT treat this row group as all-null!
    let arrow_schema = Arc::new(
        parse_message_type(
            "message repeated_nulls {
                OPTIONAL GROUP items (LIST) {
                    REPEATED GROUP list {
                        OPTIONAL INT32 element;
                    }
                }
            }",
        )
        .unwrap(),
    );
    let props = Arc::new(
        WriterProperties::builder()
            .set_statistics_enabled(EnabledStatistics::Chunk)
            .build(),
    );

    let mut bytes = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut bytes, arrow_schema, props).unwrap();
    let mut rg = writer.next_row_group().unwrap();
    {
        let mut col = rg.next_column().unwrap().unwrap();
        let ColumnWriter::Int32ColumnWriter(w) = col.untyped() else {
            panic!()
        };
        // Row 0: [null, 10], Row 1: [null, 20] -> 4 leaf values, 2 nulls, 2 rows.
        let vals = [10_i32, 20];
        let defs = [2_i16, 3, 2, 3];
        let reps = [0_i16, 1, 0, 1];
        w.write_batch(&vals, Some(&defs), Some(&reps)).unwrap();
        col.close().unwrap();
    }
    rg.close().unwrap();
    writer.close().unwrap();

    let limits = Limits::default();
    let (schema, metadata) = open_file(&bytes, &limits);
    let mut facts = ChunkFacts::new();
    metadata
        .extract(
            &Request::new(Columns::All, 0..1).with_statistics(),
            &mut facts,
        )
        .unwrap();
    let stats = facts
        .statistics(ChunkSlot {
            row_group: 0,
            column: 0,
        })
        .unwrap();
    let rg_rows = metadata.row_group_row_count(0).unwrap();
    assert_eq!(rg_rows, 2);
    assert_eq!(stats.null_count(), Some(2));

    let pruner = ColumnPruner::new(
        schema.column(0).unwrap(),
        Some(ColumnOrder::TypeDefined),
        metadata.created_by().unwrap(),
    );
    // Soundness: MUST NOT return AllMatch for IsNull or Exclude for IsNotNull / Eq(10)!
    assert_eq!(
        pruner.prune_row_group(stats, &metadata, &facts, rg_rows, &Predicate::IsNull),
        PruneResult::MayMatch
    );
    assert_eq!(
        pruner.prune_row_group(stats, &metadata, &facts, rg_rows, &Predicate::IsNotNull),
        PruneResult::MayMatch
    );
    assert_eq!(
        pruner.prune_row_group(
            stats,
            &metadata,
            &facts,
            rg_rows,
            &Predicate::Eq(Value::Int32(10))
        ),
        PruneResult::MayMatch
    );
    // Out-of-range value pruning still works soundly on repeated columns.
    assert_eq!(
        pruner.prune_row_group(
            stats,
            &metadata,
            &facts,
            rg_rows,
            &Predicate::Eq(Value::Int32(99))
        ),
        PruneResult::Exclude
    );
}

fn build_bloom_edge_fixture() -> Vec<u8> {
    let arrow_schema = Arc::new(
        parse_message_type(
            "message bloom_edge {
                REQUIRED FLOAT neg_zero_only;
                REQUIRED DOUBLE pos_zero_only;
                REQUIRED INT32 ints;
            }",
        )
        .unwrap(),
    );
    let props = Arc::new(
        WriterProperties::builder()
            .set_bloom_filter_enabled(true)
            .set_bloom_filter_max_ndv(32)
            .set_bloom_filter_fpp(0.001)
            .build(),
    );

    let mut bytes = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut bytes, arrow_schema, props).unwrap();
    let mut rg = writer.next_row_group().unwrap();
    write_col!(rg, FloatColumnWriter, &[-0.0_f32, -0.0_f32, -0.0_f32]);
    write_col!(rg, DoubleColumnWriter, &[0.0_f64, 0.0_f64, 0.0_f64]);
    write_col!(rg, Int32ColumnWriter, &[1_i32, 2, 3]);
    rg.close().unwrap();
    writer.close().unwrap();
    bytes
}

#[test]
fn bloom_pruning_handles_signed_zeros_nan_and_in_set_limit() {
    let bytes = build_bloom_edge_fixture();
    let limits = Limits::default();
    let (schema, metadata) = open_file(&bytes, &limits);
    let mut facts = ChunkFacts::new();
    metadata
        .extract(
            &Request::new(Columns::All, 0..1).with_bloom_filter_locations(),
            &mut facts,
        )
        .unwrap();

    let load_bloom = |column: u32| -> (ColumnPruner, BloomFilter<'_>) {
        let slot = ChunkSlot {
            row_group: 0,
            column,
        };
        let bf = decode_bloom(&bytes, &facts, slot, &limits).unwrap();
        let pruner = ColumnPruner::new(
            schema.column(column).unwrap(),
            Some(ColumnOrder::TypeDefined),
            None,
        );
        (pruner, bf)
    };

    // Column 0 has only -0.0_f32: probing +0.0_f32 must NOT exclude!
    let (float_pruner, float_bloom) = load_bloom(0);
    assert_eq!(
        float_pruner.prune_bloom(&float_bloom, &Predicate::Eq(Value::Float(0.0))),
        PruneResult::MayMatch
    );
    assert_eq!(
        float_pruner.prune_bloom(&float_bloom, &Predicate::Eq(Value::Float(-0.0))),
        PruneResult::MayMatch
    );
    assert_eq!(
        float_pruner.prune_bloom(&float_bloom, &Predicate::Eq(Value::Float(f32::NAN))),
        PruneResult::Exclude
    );
    assert_eq!(
        float_pruner.prune_bloom(&float_bloom, &Predicate::Eq(Value::Float(42.0))),
        PruneResult::Exclude
    );

    // Column 1 has only +0.0_f64: probing -0.0_f64 must NOT exclude!
    let (double_pruner, double_bloom) = load_bloom(1);
    assert_eq!(
        double_pruner.prune_bloom(&double_bloom, &Predicate::Eq(Value::Double(-0.0))),
        PruneResult::MayMatch
    );
    assert_eq!(
        double_pruner.prune_bloom(&double_bloom, &Predicate::Eq(Value::Double(f64::NAN))),
        PruneResult::Exclude
    );

    // Column 2: In set > 100 short-circuits to MayMatch even when all 101 values are absent;
    // In set <= 100 of absent values returns Exclude; type mismatch returns MayMatch.
    let (int_pruner, int_bloom) = load_bloom(2);
    let absent_101: Vec<Value<'_>> = (10_000..10_101).map(Value::Int32).collect();
    assert_eq!(
        int_pruner.prune_bloom(&int_bloom, &Predicate::In(&absent_101)),
        PruneResult::MayMatch
    );
    let absent_5: Vec<Value<'_>> = (10_000..10_005).map(Value::Int32).collect();
    assert_eq!(
        int_pruner.prune_bloom(&int_bloom, &Predicate::In(&absent_5)),
        PruneResult::Exclude
    );
    assert_eq!(
        int_pruner.prune_bloom(&int_bloom, &Predicate::Eq(Value::Int64(999))),
        PruneResult::MayMatch
    );
    assert_eq!(
        int_pruner.prune_bloom(&int_bloom, &Predicate::Lt(Value::Int32(0))),
        PruneResult::MayMatch
    );
}

#[test]
fn prune_pages_rejects_mismatched_index_page_counts() {
    let bytes = fixture_bytes("alltypes_tiny_pages.parquet");
    let limits = Limits::default();
    let (schema, _) = open_file(&bytes, &limits);
    let pruner = ColumnPruner::new(
        schema.column(0).unwrap(),
        Some(ColumnOrder::TypeDefined),
        None,
    );

    let mut ci = ColumnIndex::new();
    let ci_bytes = compact::column_index(
        &[false, false],
        &[&0_i32.to_le_bytes(), &10_i32.to_le_bytes()],
        &[&9_i32.to_le_bytes(), &19_i32.to_le_bytes()],
        1,
        None,
        None,
    );
    ci.decode(&ci_bytes, &limits).unwrap();

    let mut oi = OffsetIndex::new();
    let oi_bytes = compact::offset_index(&[compact::page_location(100, 50, 0)], None);
    oi.decode(&oi_bytes, 20, &limits).unwrap();

    let mut sel = PageSelection::new();
    assert_eq!(
        pruner.prune_pages(&ci, &oi, 20, &Predicate::Eq(Value::Int32(5)), &mut sel),
        Err(IndexError::PageCountMismatch {
            column_index: 2,
            offset_index: 1,
        })
    );
    assert_eq!(sel.page_count(), 0);
}

#[test]
fn prune_pages_out_of_range_row_group_row_count_fails_closed() {
    let bytes = fixture_bytes("alltypes_tiny_pages.parquet");
    let limits = Limits::default();
    let (schema, _) = open_file(&bytes, &limits);
    let pruner = ColumnPruner::new(
        schema.column(0).unwrap(),
        Some(ColumnOrder::TypeDefined),
        None,
    );

    let mut ci = ColumnIndex::new();
    let ci_bytes = compact::column_index(
        &[false, false],
        &[&0_i32.to_le_bytes(), &10_i32.to_le_bytes()],
        &[&9_i32.to_le_bytes(), &19_i32.to_le_bytes()],
        1,
        None,
        None,
    );
    ci.decode(&ci_bytes, &limits).unwrap();

    // Decode OffsetIndex with 20 rows (page 0: [0, 10), page 1: [10, 20)).
    let mut oi = OffsetIndex::new();
    let oi_bytes = compact::offset_index(
        &[
            compact::page_location(100, 50, 0),
            compact::page_location(150, 50, 10),
        ],
        None,
    );
    oi.decode(&oi_bytes, 20, &limits).unwrap();

    // Prune with a smaller row_group_row_count (5 < page 1's first_row_index 10):
    // page 1's page_row_range returns None and must fail closed to MayMatch, not Exclude.
    let mut sel = PageSelection::new();
    pruner
        .prune_pages(&ci, &oi, 5, &Predicate::Eq(Value::Int32(15)), &mut sel)
        .unwrap();
    assert_eq!(sel.page_count(), 2);
    assert_eq!(
        sel.results(),
        &[PruneResult::Exclude, PruneResult::MayMatch]
    );
}

#[test]
fn fixed_len_byte_array_wrong_width_literals_return_may_match() {
    let schema_text = "
        message root {
            REQUIRED FIXED_LEN_BYTE_ARRAY (4) raw_flba;
            REQUIRED FIXED_LEN_BYTE_ARRAY (4) dec_flba (DECIMAL(9, 2));
        }
    ";
    let schema_desc = Arc::new(parse_message_type(schema_text).unwrap());
    let props = Arc::new(WriterProperties::builder().build());
    let mut buf = Vec::new();
    {
        let mut writer = SerializedFileWriter::new(&mut buf, schema_desc, props).unwrap();
        let mut rg = writer.next_row_group().unwrap();
        {
            let mut col = rg.next_column().unwrap().unwrap();
            if let ColumnWriter::FixedLenByteArrayColumnWriter(typed) = col.untyped() {
                let vals = [
                    FixedLenByteArray::from(vec![0x10, 0x00, 0x00, 0x00]),
                    FixedLenByteArray::from(vec![0x20, 0x00, 0x00, 0x00]),
                ];
                typed.write_batch(&vals, None, None).unwrap();
            }
            col.close().unwrap();
        }
        {
            let mut col = rg.next_column().unwrap().unwrap();
            if let ColumnWriter::FixedLenByteArrayColumnWriter(typed) = col.untyped() {
                let vals = [
                    FixedLenByteArray::from(100_i32.to_be_bytes().to_vec()),
                    FixedLenByteArray::from(200_i32.to_be_bytes().to_vec()),
                ];
                typed.write_batch(&vals, None, None).unwrap();
            }
            col.close().unwrap();
        }
        rg.close().unwrap();
        writer.close().unwrap();
    }

    let limits = Limits::default();
    let (schema, metadata) = open_file(&buf, &limits);
    let mut facts = ChunkFacts::new();
    let req = Request::new(Columns::All, 0..1).with_statistics();
    metadata.extract(&req, &mut facts).unwrap();

    // Both UnsignedBytes (col 0) and SignedDecimalBytes (col 1) have width 4.
    // A 3-byte or 5-byte FixedLenByteArray literal must fail closed to MayMatch.
    let orders: Option<Vec<ColumnOrder>> = metadata
        .column_orders()
        .unwrap()
        .map(|iter| iter.collect::<Result<Vec<_>, _>>().unwrap());
    let created_by = metadata.created_by().unwrap();
    for col in [0_u32, 1] {
        let pruner = ColumnPruner::new(
            schema.column(col).unwrap(),
            orders.as_ref().map(|o| o[col as usize]),
            created_by,
        );
        let stats = facts
            .statistics(ChunkSlot {
                row_group: 0,
                column: col,
            })
            .unwrap();
        for bad_literal in [&[0x00_u8, 0x00, 0x01][..], &[0x00, 0x00, 0x00, 0x00, 0x01]] {
            assert_eq!(
                pruner.prune_row_group(
                    stats,
                    &metadata,
                    &facts,
                    2,
                    &Predicate::Eq(Value::FixedLenByteArray(bad_literal)),
                ),
                PruneResult::MayMatch,
                "col={col} bad_len={}",
                bad_literal.len()
            );
            assert_eq!(
                pruner.prune_row_group(
                    stats,
                    &metadata,
                    &facts,
                    2,
                    &Predicate::NotEq(Value::FixedLenByteArray(bad_literal)),
                ),
                PruneResult::MayMatch,
                "col={col} bad_len={}",
                bad_literal.len()
            );
        }
    }
}

/// Builds a minimal valid Parquet file whose single column chunk carries the caller's
/// encoded `Statistics` struct, optional `LogicalType` union body, optional `ColumnOrder`,
/// and optional `created_by`.
fn build_single_col_parquet(
    physical_type_code: i32,
    logical_type_body: Option<&[u8]>,
    column_order_type_defined: bool,
    created_by: Option<&str>,
    statistics_body: &[u8],
) -> Vec<u8> {
    let mut root = compact::Writer::new();
    root.field_binary(4, b"root");
    root.field_i32(5, 1); // num_children = 1
    let root_bytes = root.finish();

    let mut leaf = compact::Writer::new();
    leaf.field_i32(1, physical_type_code);
    leaf.field_i32(3, 0); // REQUIRED
    leaf.field_binary(4, b"col");
    if let Some(lt) = logical_type_body {
        leaf.field_struct(10, lt);
    }
    let leaf_bytes = leaf.finish();

    let mut col_meta = compact::Writer::new();
    col_meta.field_i32(1, physical_type_code);
    col_meta.field_list(2, compact::ELEM_I32, 1, |buf| {
        compact::write_zigzag_i64(buf, 0); // PLAIN
    });
    col_meta.field_list(3, compact::ELEM_BINARY, 1, |buf| {
        compact::write_binary(buf, b"col");
    });
    col_meta.field_i32(4, 0); // UNCOMPRESSED
    col_meta.field_i64(5, 4); // num_values
    col_meta.field_i64(6, 32); // total_uncompressed_size
    col_meta.field_i64(7, 32); // total_compressed_size
    col_meta.field_i64(9, 4); // data_page_offset
    col_meta.field_struct(12, statistics_body);
    let col_meta_bytes = col_meta.finish();

    let mut chunk = compact::Writer::new();
    chunk.field_i64(2, 4); // file_offset
    chunk.field_struct(3, &col_meta_bytes);
    let chunk_bytes = chunk.finish();

    let mut rg = compact::Writer::new();
    rg.field_list(1, compact::ELEM_STRUCT, 1, |buf| {
        buf.extend_from_slice(&chunk_bytes);
    });
    rg.field_i64(2, 32); // total_byte_size
    rg.field_i64(3, 4); // num_rows
    let rg_bytes = rg.finish();

    let mut footer = compact::Writer::new();
    footer.field_i32(1, 2); // version
    footer.field_list(2, compact::ELEM_STRUCT, 2, |buf| {
        buf.extend_from_slice(&root_bytes);
        buf.extend_from_slice(&leaf_bytes);
    });
    footer.field_i64(3, 4); // num_rows
    footer.field_list(4, compact::ELEM_STRUCT, 1, |buf| {
        buf.extend_from_slice(&rg_bytes);
    });
    if let Some(writer) = created_by {
        footer.field_binary(6, writer.as_bytes());
    }
    if column_order_type_defined {
        let mut type_order = compact::Writer::new();
        type_order.field_struct(1, &[0x00]); // TypeDefinedOrder {}
        let order_bytes = type_order.finish();
        footer.field_list(7, compact::ELEM_STRUCT, 1, |buf| {
            buf.extend_from_slice(&order_bytes);
        });
    }
    let footer_bytes = footer.finish();

    let mut file = Vec::with_capacity(4 + 32 + footer_bytes.len() + 8);
    file.extend_from_slice(b"PAR1");
    file.resize(4 + 32, 0);
    file.extend_from_slice(&footer_bytes);
    file.extend_from_slice(&(footer_bytes.len() as u32).to_le_bytes());
    file.extend_from_slice(b"PAR1");
    file
}

#[test]
fn deprecated_float_and_double_stats_never_exclude() {
    let limits = Limits::default();

    // Deprecated Statistics.max (field 1) and Statistics.min (field 2), with no modern
    // min_value/max_value. Pre-PARQUET-1246 writers (parquet-mr 1.8.x–1.9.x, unknown
    // writers with created_by = None) could write corrupted NaN / signed-zero bounds.
    let mut f32_stats = compact::Writer::new();
    f32_stats.field_binary(1, &10.0_f32.to_le_bytes()); // deprecated max
    f32_stats.field_binary(2, &1.0_f32.to_le_bytes()); // deprecated min
    f32_stats.field_i64(3, 0); // null_count
    let f32_stats_bytes = f32_stats.finish();

    let mut f64_stats = compact::Writer::new();
    f64_stats.field_binary(1, &10.0_f64.to_le_bytes()); // deprecated max
    f64_stats.field_binary(2, &1.0_f64.to_le_bytes()); // deprecated min
    f64_stats.field_i64(3, 0); // null_count
    let f64_stats_bytes = f64_stats.finish();

    for created_by in [
        Some("parquet-mr version 1.8.2 (build abc)"),
        Some("parquet-mr version 1.9.0 (build def)"),
        None,
    ] {
        for (phys_code, stats_bytes, pred, label) in [
            (
                4_i32,
                &f32_stats_bytes[..],
                Predicate::Eq(Value::Float(100.0)),
                "FLOAT",
            ),
            (
                5_i32,
                &f64_stats_bytes[..],
                Predicate::Gt(Value::Double(100.0)),
                "DOUBLE",
            ),
        ] {
            let file = build_single_col_parquet(phys_code, None, false, created_by, stats_bytes);
            let (schema, metadata) = open_file(&file, &limits);
            let mut facts = ChunkFacts::new();
            metadata
                .extract(
                    &Request::new(Columns::All, 0..1).with_statistics(),
                    &mut facts,
                )
                .unwrap();
            let stats = facts
                .statistics(ChunkSlot {
                    row_group: 0,
                    column: 0,
                })
                .unwrap();
            assert!(stats.bounds_are_deprecated());
            let pruner = ColumnPruner::new(
                schema.column(0).unwrap(),
                None,
                metadata.created_by().unwrap(),
            );
            assert_eq!(
                pruner.prune_row_group(stats, &metadata, &facts, 4, &pred),
                PruneResult::MayMatch,
                "{label} created_by={created_by:?}"
            );
        }
    }
}

#[test]
fn logical_type_variant_on_primitive_leaf_fails_closed() {
    let limits = Limits::default();

    // LogicalType union member 16 = VARIANT (empty VariantType struct).
    let mut variant_lt = compact::Writer::new();
    variant_lt.field_struct(16, &[0x00]);
    let variant_lt_bytes = variant_lt.finish();

    // Modern min_value (field 6) and max_value (field 5) for an INT32 leaf [1, 10].
    let mut i32_stats = compact::Writer::new();
    i32_stats.field_i64(3, 0); // null_count
    i32_stats.field_binary(5, &10_i32.to_le_bytes()); // max_value
    i32_stats.field_binary(6, &1_i32.to_le_bytes()); // min_value
    let i32_stats_bytes = i32_stats.finish();

    let file = build_single_col_parquet(
        1, // INT32
        Some(&variant_lt_bytes),
        true,
        Some("parquet-rs version 55.1.0"),
        &i32_stats_bytes,
    );
    let (schema, metadata) = open_file(&file, &limits);
    let node = schema.column(0).unwrap();
    assert!(matches!(
        node.logical_type(),
        Some(LogicalType::Variant { .. })
    ));

    let mut facts = ChunkFacts::new();
    metadata
        .extract(
            &Request::new(Columns::All, 0..1).with_statistics(),
            &mut facts,
        )
        .unwrap();
    let stats = facts
        .statistics(ChunkSlot {
            row_group: 0,
            column: 0,
        })
        .unwrap();
    let pruner = ColumnPruner::new(
        node,
        Some(ColumnOrder::TypeDefined),
        metadata.created_by().unwrap(),
    );
    assert_eq!(
        pruner.prune_row_group(
            stats,
            &metadata,
            &facts,
            4,
            &Predicate::Eq(Value::Int32(999)),
        ),
        PruneResult::MayMatch
    );
}
