//! Parquet file-level [`Statistics`] extraction for `DataFusion` planning and
//! `AggregateStatistics` optimization.
//!
//! Converts Parquet row-group statistics into `DataFusion` [`ColumnStatistics`]
//! (`null_count`, `min_value`, `max_value`) under fail-closed trust rules: any
//! column whose sort order, truncation state, NaN handling, or type mapping cannot
//! be proven sound falls back to [`Precision::Absent`] (or [`Precision::Inexact`]
//! for truncated string/binary bounds).

use std::cmp::Ordering;
use std::sync::Arc;

use arrow_array::types::{ArrowPrimitiveType, Float16Type};
use arrow_schema::{DataType, Schema, SortOptions, TimeUnit as ArrowTimeUnit};
use datafusion_common::arrow::datatypes::i256;
use datafusion_common::stats::Precision;
use datafusion_common::{ColumnStatistics, ScalarValue, Statistics};
use datafusion_physical_expr::expressions::Column;
use datafusion_physical_expr::{LexOrdering, PhysicalSortExpr};
use parkay::read::metadata::{ChunkFacts, ChunkSlot, Columns, Metadata, Request, SortingColumn};
use parkay::read::pruning::can_trust_statistics_bounds;
use parkay::types::{ColumnOrder, LogicalType, PhysicalType, TimeUnit as ParquetTimeUnit};
use parkay_arrow::ParquetFile;

#[derive(Clone, Copy)]
enum BoundKind {
    Min,
    Max,
}

enum BoundState {
    Empty,
    Exact(ScalarValue),
    Inexact(ScalarValue),
    Invalid,
}

/// Accumulates a column's file-wide `min` or `max` bound across row groups.
struct BoundAccumulator {
    state: BoundState,
    kind: BoundKind,
}

impl BoundAccumulator {
    const fn new(kind: BoundKind) -> Self {
        Self {
            state: BoundState::Empty,
            kind,
        }
    }

    const fn is_invalid(&self) -> bool {
        matches!(self.state, BoundState::Invalid)
    }

    fn invalidate(&mut self) {
        self.state = BoundState::Invalid;
    }

    fn update(
        &mut self,
        bytes: Option<&[u8]>,
        is_exact_flag: Option<bool>,
        is_byte_array: bool,
        decode: impl FnOnce(&[u8]) -> Option<ScalarValue>,
    ) {
        if self.is_invalid() {
            return;
        }
        let Some(scalar) = bytes.and_then(decode) else {
            self.invalidate();
            return;
        };
        let rg_exact = if is_byte_array {
            is_exact_flag == Some(true)
        } else {
            is_exact_flag != Some(false)
        };
        let wanted = match self.kind {
            BoundKind::Min => Ordering::Less,
            BoundKind::Max => Ordering::Greater,
        };
        let prev = std::mem::replace(&mut self.state, BoundState::Invalid);
        self.state = match prev {
            BoundState::Empty => {
                if rg_exact {
                    BoundState::Exact(scalar)
                } else {
                    BoundState::Inexact(scalar)
                }
            }
            BoundState::Exact(cur) => match scalar.partial_cmp(&cur) {
                Some(ord) if ord == wanted => {
                    if rg_exact {
                        BoundState::Exact(scalar)
                    } else {
                        BoundState::Inexact(scalar)
                    }
                }
                Some(_) => BoundState::Exact(cur),
                None => BoundState::Invalid,
            },
            BoundState::Inexact(cur) => match scalar.partial_cmp(&cur) {
                Some(ord) if ord == wanted => {
                    if rg_exact {
                        BoundState::Exact(scalar)
                    } else {
                        BoundState::Inexact(scalar)
                    }
                }
                Some(Ordering::Equal) if rg_exact => BoundState::Exact(scalar),
                Some(_) => BoundState::Inexact(cur),
                None => BoundState::Invalid,
            },
            BoundState::Invalid => BoundState::Invalid,
        };
    }

    fn finish(self) -> Precision<ScalarValue> {
        match self.state {
            BoundState::Exact(v) => Precision::Exact(v),
            BoundState::Inexact(v) => Precision::Inexact(v),
            BoundState::Empty | BoundState::Invalid => Precision::Absent,
        }
    }
}

fn total_uncompressed_byte_size(metadata: &Metadata) -> Precision<usize> {
    let mut total_bytes: u64 = 0;
    for rg in 0..metadata.row_group_count() {
        let Some(size) = metadata.row_group_byte_size(rg) else {
            return Precision::Absent;
        };
        total_bytes = total_bytes.saturating_add(size);
    }
    usize::try_from(total_bytes).map_or(Precision::Absent, Precision::Inexact)
}

fn empty_file_statistics(
    table_schema: &Schema,
    num_rows: Precision<usize>,
    total_byte_size: Precision<usize>,
) -> Statistics {
    let column_statistics = table_schema
        .fields()
        .iter()
        .map(|field| {
            let byte_size = if field.data_type().primitive_width().is_some() {
                Precision::Exact(0)
            } else {
                Precision::Absent
            };
            ColumnStatistics {
                null_count: Precision::Exact(0),
                byte_size,
                ..ColumnStatistics::new_unknown()
            }
        })
        .collect();
    Statistics {
        num_rows,
        total_byte_size,
        column_statistics,
    }
}

fn missing_column_statistics(
    data_type: &DataType,
    num_rows: Precision<usize>,
    num_rows_usize: Option<usize>,
) -> ColumnStatistics {
    let null_bound = ScalarValue::try_from(data_type)
        .ok()
        .map_or(Precision::Absent, Precision::Exact);
    let byte_size = fixed_column_byte_size(data_type, num_rows_usize);
    ColumnStatistics {
        null_count: num_rows,
        min_value: null_bound.clone(),
        max_value: null_bound,
        byte_size,
        ..ColumnStatistics::new_unknown()
    }
}

/// Builds `DataFusion` file-level [`Statistics`] (row count, total byte size, and
/// per-column `null_count`, `min_value`, `max_value`, `distinct_count`, `byte_size`)
/// from an opened [`ParquetFile`].
pub(crate) fn statistics_from_parquet_file(
    file: &ParquetFile,
    table_schema: &Schema,
) -> Statistics {
    let metadata = file.metadata();
    let parquet_schema = file.parquet_schema();

    let total_rows_u64 = metadata.row_count();
    let num_rows_usize = usize::try_from(total_rows_u64).ok();
    let num_rows = num_rows_usize.map_or(Precision::Absent, Precision::Exact);
    let total_byte_size = total_uncompressed_byte_size(metadata);
    let rg_count = metadata.row_group_count();
    let field_count = table_schema.fields().len();

    if rg_count == 0 || total_rows_u64 == 0 {
        return empty_file_statistics(table_schema, num_rows, total_byte_size);
    }

    let mut field_leaf_indices: Vec<Option<u32>> = Vec::with_capacity(field_count);
    let mut present_in_file: Vec<bool> = Vec::with_capacity(field_count);
    let mut extract_cols: Vec<u32> = Vec::with_capacity(field_count);

    for field in table_schema.fields() {
        present_in_file.push(file.field_index(field.name()).is_some());
        let leaf_idx = file.flat_leaf_column(field.name()).filter(|&idx| {
            parquet_schema
                .column(idx)
                .is_some_and(|node| node.repetition_level_max() == 0)
        });
        field_leaf_indices.push(leaf_idx);
        if let Some(idx) = leaf_idx {
            extract_cols.push(idx);
        }
    }

    extract_cols.sort_unstable();
    extract_cols.dedup();

    let mut facts = ChunkFacts::new();
    let extracted_ok = !extract_cols.is_empty()
        && metadata
            .extract(
                &Request::new(Columns::Indices(&extract_cols), 0..rg_count)
                    .with_location()
                    .with_statistics(),
                &mut facts,
            )
            .is_ok();

    let column_orders: Option<Vec<ColumnOrder>> = metadata
        .column_orders()
        .ok()
        .flatten()
        .and_then(|orders| orders.collect::<Result<Vec<_>, _>>().ok());

    let column_statistics = table_schema
        .fields()
        .iter()
        .enumerate()
        .map(|(field_idx, field)| {
            if !present_in_file[field_idx] {
                return missing_column_statistics(field.data_type(), num_rows, num_rows_usize);
            }
            field_leaf_indices[field_idx]
                .filter(|_| extracted_ok)
                .and_then(|leaf_idx| {
                    let col_pos = extract_cols.binary_search(&leaf_idx).ok()?;
                    let col_slot_idx = u32::try_from(col_pos).ok()?;
                    let col_order = column_orders
                        .as_ref()
                        .and_then(|orders| orders.get(leaf_idx as usize).copied());
                    Some(summarize_leaf_column(
                        metadata,
                        parquet_schema,
                        &facts,
                        rg_count,
                        num_rows_usize,
                        leaf_idx,
                        col_slot_idx,
                        col_order,
                        field.data_type(),
                    ))
                })
                .unwrap_or_else(|| {
                    ColumnStatistics::new_unknown()
                        .with_byte_size(fixed_column_byte_size(field.data_type(), num_rows_usize))
                })
        })
        .collect();

    Statistics {
        num_rows,
        total_byte_size,
        column_statistics,
    }
}

/// Computes the exact in-memory byte size for fixed-width primitive Arrow types.
fn fixed_column_byte_size(data_type: &DataType, num_rows: Option<usize>) -> Precision<usize> {
    let (Some(width), Some(rows)) = (data_type.primitive_width(), num_rows) else {
        return Precision::Absent;
    };
    width
        .checked_mul(rows)
        .map_or(Precision::Absent, Precision::Exact)
}

/// Accumulates null counts, distinct counts, uncompressed byte sizes, and min/max bounds
/// across all row groups of a single flat leaf column.
struct LeafStatsSummary {
    total_nulls: u64,
    null_count_known: bool,
    any_null_count: bool,
    total_uncompressed: u64,
    has_all_locations: bool,
    non_empty_rgs: u32,
    ndv_rgs: u32,
    max_distinct: Option<u64>,
    min_acc: BoundAccumulator,
    max_acc: BoundAccumulator,
}

impl LeafStatsSummary {
    const fn new() -> Self {
        Self {
            total_nulls: 0,
            null_count_known: true,
            any_null_count: false,
            total_uncompressed: 0,
            has_all_locations: true,
            non_empty_rgs: 0,
            ndv_rgs: 0,
            max_distinct: None,
            min_acc: BoundAccumulator::new(BoundKind::Min),
            max_acc: BoundAccumulator::new(BoundKind::Max),
        }
    }

    fn record_null_count(&mut self, rg_nulls: Option<u64>, rg_rows: u64) -> bool {
        match rg_nulls {
            Some(nc) if nc <= rg_rows => {
                self.any_null_count = true;
                match self.total_nulls.checked_add(nc) {
                    Some(sum) => self.total_nulls = sum,
                    None => self.null_count_known = false,
                }
                true
            }
            Some(_) => {
                self.null_count_known = false;
                self.min_acc.invalidate();
                self.max_acc.invalidate();
                false
            }
            None => {
                self.null_count_known = false;
                true
            }
        }
    }

    fn finish(self, arrow_type: &DataType, num_rows: Option<usize>) -> ColumnStatistics {
        let null_count = if self.null_count_known {
            usize::try_from(self.total_nulls).map_or(Precision::Absent, Precision::Exact)
        } else if self.any_null_count {
            usize::try_from(self.total_nulls).map_or(Precision::Absent, Precision::Inexact)
        } else {
            Precision::Absent
        };

        // Match DataFusion's 75% partial NDV threshold (`PARTIAL_NDV_THRESHOLD = 0.75`) using
        // exact integer arithmetic: report `Inexact(max_distinct)` when at least 3/4 of
        // non-empty row groups carry `distinct_count`.
        let required_ndv_rgs = self.non_empty_rgs.saturating_mul(3).div_ceil(4);
        let distinct_count = if self.non_empty_rgs > 0 && self.ndv_rgs >= required_ndv_rgs {
            self.max_distinct
                .and_then(|dc| usize::try_from(dc).ok())
                .map_or(Precision::Absent, Precision::Inexact)
        } else {
            Precision::Absent
        };

        let byte_size = match fixed_column_byte_size(arrow_type, num_rows) {
            exact @ Precision::Exact(_) => exact,
            _ if self.has_all_locations => usize::try_from(self.total_uncompressed)
                .map_or(Precision::Absent, Precision::Inexact),
            _ => Precision::Absent,
        };

        ColumnStatistics {
            null_count,
            max_value: self.max_acc.finish(),
            min_value: self.min_acc.finish(),
            sum_value: Precision::Absent,
            distinct_count,
            byte_size,
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper aggregating per-row-group Parquet statistics for one leaf column"
)]
fn summarize_leaf_column(
    metadata: &Metadata,
    parquet_schema: &parkay::schema::Schema,
    facts: &ChunkFacts,
    rg_count: u32,
    num_rows: Option<usize>,
    leaf_idx: u32,
    col_slot_idx: u32,
    column_order: Option<ColumnOrder>,
    arrow_type: &DataType,
) -> ColumnStatistics {
    let Some(node) = parquet_schema.column(leaf_idx) else {
        return ColumnStatistics::new_unknown()
            .with_byte_size(fixed_column_byte_size(arrow_type, num_rows));
    };
    let Some(phys) = node.physical_type() else {
        return ColumnStatistics::new_unknown()
            .with_byte_size(fixed_column_byte_size(arrow_type, num_rows));
    };
    let logical = node.logical_type();
    let type_length = node.type_length();
    let is_required = node.definition_level_max() == 0;
    let target_type = unwrap_dictionary_type(arrow_type);
    let is_byte_array = matches!(
        phys,
        PhysicalType::ByteArray | PhysicalType::FixedLenByteArray
    ) && !matches!(
        logical,
        Some(LogicalType::Decimal { .. } | LogicalType::Float16)
    );

    let mut summary = LeafStatsSummary::new();
    let created_by = metadata.created_by().unwrap_or(Some("parquet-mr"));

    for rg in 0..rg_count {
        let slot = ChunkSlot {
            row_group: rg,
            column: col_slot_idx,
        };
        if let Some(loc) = facts.location(slot) {
            summary.total_uncompressed = summary
                .total_uncompressed
                .saturating_add(loc.uncompressed_size());
        } else {
            summary.has_all_locations = false;
        }

        let rg_rows = metadata.row_group_row_count(rg).unwrap_or(0);
        if rg_rows == 0 {
            continue;
        }
        summary.non_empty_rgs += 1;

        let Some(stats) = facts.statistics(slot) else {
            summary.null_count_known &= is_required;
            summary.min_acc.invalidate();
            summary.max_acc.invalidate();
            continue;
        };

        if let Some(dc) = stats.distinct_count() {
            summary.ndv_rgs += 1;
            summary.max_distinct = Some(summary.max_distinct.map_or(dc, |cur| cur.max(dc)));
        }

        let rg_nulls = if is_required {
            Some(0)
        } else {
            stats.null_count()
        };
        if !summary.record_null_count(rg_nulls, rg_rows)
            || rg_nulls == Some(rg_rows)
            || (summary.min_acc.is_invalid() && summary.max_acc.is_invalid())
        {
            continue;
        }

        if !can_trust_statistics_bounds(
            phys,
            logical,
            type_length,
            column_order,
            created_by,
            stats.bounds_are_deprecated(),
            stats.nan_count(),
        ) {
            summary.min_acc.invalidate();
            summary.max_acc.invalidate();
            continue;
        }

        let decode = |bytes: &[u8]| {
            decode_bound_scalar(bytes, phys, logical, type_length, target_type)
                .map(|scalar| wrap_dictionary_scalar(scalar, arrow_type))
        };
        summary.min_acc.update(
            stats.min(metadata, facts),
            stats.min_is_exact(),
            is_byte_array,
            decode,
        );
        summary.max_acc.update(
            stats.max(metadata, facts),
            stats.max_is_exact(),
            is_byte_array,
            decode,
        );
    }

    summary.finish(arrow_type, num_rows)
}

pub(crate) fn unwrap_dictionary_type(mut dt: &DataType) -> &DataType {
    while let DataType::Dictionary(_, value) = dt {
        dt = value.as_ref();
    }
    dt
}

/// Re-wraps `scalar` in `ScalarValue::Dictionary` layers matching `arrow_type` so
/// `ColumnStatistics::{min_value, max_value}` always match the schema field's `DataType`.
fn wrap_dictionary_scalar(mut scalar: ScalarValue, arrow_type: &DataType) -> ScalarValue {
    let mut key_types: Vec<&DataType> = Vec::new();
    let mut dt = arrow_type;
    while let DataType::Dictionary(key, value) = dt {
        key_types.push(key.as_ref());
        dt = value.as_ref();
    }
    for key in key_types.into_iter().rev() {
        scalar = ScalarValue::Dictionary(Box::new(key.clone()), Box::new(scalar));
    }
    scalar
}

pub(crate) fn decode_bound_scalar(
    bytes: &[u8],
    phys: PhysicalType,
    logical: Option<LogicalType>,
    type_length: Option<u32>,
    target_type: &DataType,
) -> Option<ScalarValue> {
    match phys {
        PhysicalType::Boolean => {
            let [b] = *bytes else { return None };
            match target_type {
                DataType::Boolean => Some(ScalarValue::Boolean(Some(b != 0))),
                _ => None,
            }
        }
        PhysicalType::Int32 => decode_int32_scalar(bytes, logical, target_type),
        PhysicalType::Int64 => decode_int64_scalar(bytes, logical, target_type),
        PhysicalType::Float => {
            let arr: [u8; 4] = bytes.try_into().ok()?;
            let v = f32::from_le_bytes(arr);
            if v.is_nan() {
                return None;
            }
            match target_type {
                DataType::Float32 => Some(ScalarValue::Float32(Some(v))),
                _ => None,
            }
        }
        PhysicalType::Double => {
            let arr: [u8; 8] = bytes.try_into().ok()?;
            let v = f64::from_le_bytes(arr);
            if v.is_nan() {
                return None;
            }
            match target_type {
                DataType::Float64 => Some(ScalarValue::Float64(Some(v))),
                _ => None,
            }
        }
        PhysicalType::ByteArray => match target_type {
            DataType::Utf8 => {
                let s = std::str::from_utf8(bytes).ok()?;
                Some(ScalarValue::Utf8(Some(s.to_owned())))
            }
            DataType::LargeUtf8 => {
                let s = std::str::from_utf8(bytes).ok()?;
                Some(ScalarValue::LargeUtf8(Some(s.to_owned())))
            }
            DataType::Utf8View => {
                let s = std::str::from_utf8(bytes).ok()?;
                Some(ScalarValue::Utf8View(Some(s.to_owned())))
            }
            DataType::Binary => Some(ScalarValue::Binary(Some(bytes.to_vec()))),
            DataType::LargeBinary => Some(ScalarValue::LargeBinary(Some(bytes.to_vec()))),
            DataType::BinaryView => Some(ScalarValue::BinaryView(Some(bytes.to_vec()))),
            _ => None,
        },
        PhysicalType::FixedLenByteArray => {
            let expected_len = usize::try_from(type_length?).ok()?;
            if bytes.len() != expected_len {
                return None;
            }
            match target_type {
                DataType::FixedSizeBinary(size) => {
                    if usize::try_from(*size).ok() != Some(bytes.len()) {
                        return None;
                    }
                    Some(ScalarValue::FixedSizeBinary(*size, Some(bytes.to_vec())))
                }
                DataType::Float16 => {
                    if !matches!(logical, Some(LogicalType::Float16)) {
                        return None;
                    }
                    let arr: [u8; 2] = bytes.try_into().ok()?;
                    let v = <Float16Type as ArrowPrimitiveType>::Native::from_le_bytes(arr);
                    if v.is_nan() {
                        return None;
                    }
                    Some(ScalarValue::Float16(Some(v)))
                }
                DataType::Decimal128(precision, scale) => {
                    if !matches!(
                        logical,
                        Some(LogicalType::Decimal { scale: s, .. }) if s == i32::from(*scale)
                    ) {
                        return None;
                    }
                    let val = decode_be_signed_i128(bytes)?;
                    Some(ScalarValue::Decimal128(Some(val), *precision, *scale))
                }
                DataType::Decimal256(precision, scale) => {
                    if !matches!(
                        logical,
                        Some(LogicalType::Decimal { scale: s, .. }) if s == i32::from(*scale)
                    ) {
                        return None;
                    }
                    let val = decode_be_signed_i256(bytes)?;
                    Some(ScalarValue::Decimal256(Some(val), *precision, *scale))
                }
                _ => None,
            }
        }
        PhysicalType::Int96 => None,
    }
}

fn decode_int32_scalar(
    bytes: &[u8],
    logical: Option<LogicalType>,
    target_type: &DataType,
) -> Option<ScalarValue> {
    let arr: [u8; 4] = bytes.try_into().ok()?;
    let is_signed_int = matches!(
        logical,
        None | Some(LogicalType::Integer { signed: true, .. })
    );
    let is_unsigned_int = matches!(logical, Some(LogicalType::Integer { signed: false, .. }));
    let signed = i32::from_le_bytes(arr);
    let unsigned = u32::from_le_bytes(arr);

    match target_type {
        DataType::Int8 if is_signed_int => i8::try_from(signed)
            .ok()
            .map(|v| ScalarValue::Int8(Some(v))),
        DataType::Int16 if is_signed_int => i16::try_from(signed)
            .ok()
            .map(|v| ScalarValue::Int16(Some(v))),
        DataType::Int32 if is_signed_int => Some(ScalarValue::Int32(Some(signed))),
        DataType::UInt8 if is_unsigned_int => u8::try_from(unsigned)
            .ok()
            .map(|v| ScalarValue::UInt8(Some(v))),
        DataType::UInt16 if is_unsigned_int => u16::try_from(unsigned)
            .ok()
            .map(|v| ScalarValue::UInt16(Some(v))),
        DataType::UInt32 if is_unsigned_int => Some(ScalarValue::UInt32(Some(unsigned))),
        DataType::Date32 if matches!(logical, None | Some(LogicalType::Date)) => {
            Some(ScalarValue::Date32(Some(signed)))
        }
        DataType::Time32(ArrowTimeUnit::Millisecond)
            if matches!(
                logical,
                Some(LogicalType::Time {
                    unit: ParquetTimeUnit::Milliseconds,
                    ..
                }) | None
            ) =>
        {
            Some(ScalarValue::Time32Millisecond(Some(signed)))
        }
        DataType::Decimal32(precision, scale)
            if matches!(
                logical,
                Some(LogicalType::Decimal { scale: s, .. }) if s == i32::from(*scale)
            ) =>
        {
            Some(ScalarValue::Decimal32(Some(signed), *precision, *scale))
        }
        DataType::Decimal64(precision, scale)
            if matches!(
                logical,
                Some(LogicalType::Decimal { scale: s, .. }) if s == i32::from(*scale)
            ) =>
        {
            Some(ScalarValue::Decimal64(
                Some(i64::from(signed)),
                *precision,
                *scale,
            ))
        }
        DataType::Decimal128(precision, scale)
            if matches!(
                logical,
                Some(LogicalType::Decimal { scale: s, .. }) if s == i32::from(*scale)
            ) =>
        {
            Some(ScalarValue::Decimal128(
                Some(i128::from(signed)),
                *precision,
                *scale,
            ))
        }
        _ => None,
    }
}

fn decode_int64_scalar(
    bytes: &[u8],
    logical: Option<LogicalType>,
    target_type: &DataType,
) -> Option<ScalarValue> {
    let arr: [u8; 8] = bytes.try_into().ok()?;
    let is_signed_int = matches!(
        logical,
        None | Some(LogicalType::Integer { signed: true, .. })
    );
    let is_unsigned_int = matches!(logical, Some(LogicalType::Integer { signed: false, .. }));
    let signed = i64::from_le_bytes(arr);
    let unsigned = u64::from_le_bytes(arr);

    match target_type {
        DataType::Int64 if is_signed_int => Some(ScalarValue::Int64(Some(signed))),
        DataType::UInt64 if is_unsigned_int => Some(ScalarValue::UInt64(Some(unsigned))),
        DataType::Date64 if logical.is_none() => Some(ScalarValue::Date64(Some(signed))),
        DataType::Timestamp(ArrowTimeUnit::Millisecond, tz)
            if matches!(
                logical,
                Some(LogicalType::Timestamp {
                    unit: ParquetTimeUnit::Milliseconds,
                    ..
                }) | None
            ) =>
        {
            Some(ScalarValue::TimestampMillisecond(Some(signed), tz.clone()))
        }
        DataType::Timestamp(ArrowTimeUnit::Microsecond, tz)
            if matches!(
                logical,
                Some(LogicalType::Timestamp {
                    unit: ParquetTimeUnit::Microseconds,
                    ..
                }) | None
            ) =>
        {
            Some(ScalarValue::TimestampMicrosecond(Some(signed), tz.clone()))
        }
        DataType::Timestamp(ArrowTimeUnit::Nanosecond, tz)
            if matches!(
                logical,
                Some(LogicalType::Timestamp {
                    unit: ParquetTimeUnit::Nanoseconds,
                    ..
                }) | None
            ) =>
        {
            Some(ScalarValue::TimestampNanosecond(Some(signed), tz.clone()))
        }
        DataType::Time64(ArrowTimeUnit::Microsecond)
            if matches!(
                logical,
                Some(LogicalType::Time {
                    unit: ParquetTimeUnit::Microseconds,
                    ..
                }) | None
            ) =>
        {
            Some(ScalarValue::Time64Microsecond(Some(signed)))
        }
        DataType::Time64(ArrowTimeUnit::Nanosecond)
            if matches!(
                logical,
                Some(LogicalType::Time {
                    unit: ParquetTimeUnit::Nanoseconds,
                    ..
                }) | None
            ) =>
        {
            Some(ScalarValue::Time64Nanosecond(Some(signed)))
        }
        DataType::Decimal64(precision, scale)
            if matches!(
                logical,
                Some(LogicalType::Decimal { scale: s, .. }) if s == i32::from(*scale)
            ) =>
        {
            Some(ScalarValue::Decimal64(Some(signed), *precision, *scale))
        }
        DataType::Decimal128(precision, scale)
            if matches!(
                logical,
                Some(LogicalType::Decimal { scale: s, .. }) if s == i32::from(*scale)
            ) =>
        {
            Some(ScalarValue::Decimal128(
                Some(i128::from(signed)),
                *precision,
                *scale,
            ))
        }
        _ => None,
    }
}

/// Extracts per-row-group sort keys (`min` for ascending, `max` for descending) for a
/// single flat Parquet leaf column so `ParkayOpener` can reorder row groups for faster
/// `TopK` dynamic-filter convergence.
///
/// Returns `None` if statistics cannot be extracted or the column has fewer than 2 row
/// groups. Row groups with missing or untrusted bounds receive `None` and sort last.
pub(crate) fn row_group_sort_keys(
    metadata: &Metadata,
    parquet_schema: &parkay::schema::Schema,
    leaf_idx: u32,
    arrow_type: &DataType,
    descending: bool,
) -> Option<Vec<Option<ScalarValue>>> {
    let rg_count = metadata.row_group_count();
    if rg_count < 2 {
        return None;
    }
    let node = parquet_schema.column(leaf_idx)?;
    if node.repetition_level_max() != 0 {
        return None;
    }
    let phys = node.physical_type()?;
    let logical = node.logical_type();
    let type_length = node.type_length();
    let target_type = unwrap_dictionary_type(arrow_type);

    let column_order = metadata
        .column_orders()
        .ok()
        .flatten()
        .and_then(|orders| orders.collect::<Result<Vec<_>, _>>().ok())
        .and_then(|orders| orders.get(leaf_idx as usize).copied());

    let mut facts = ChunkFacts::new();
    let cols = [leaf_idx];
    let request = Request::new(Columns::Indices(&cols), 0..rg_count).with_statistics();
    metadata.extract(&request, &mut facts).ok()?;

    let created_by = metadata.created_by().unwrap_or(Some("parquet-mr"));
    let mut keys = Vec::with_capacity(rg_count as usize);
    let mut any_present = false;
    for rg in 0..rg_count {
        let slot = ChunkSlot {
            row_group: rg,
            column: 0,
        };
        let key = facts.statistics(slot).and_then(|stats| {
            if !can_trust_statistics_bounds(
                phys,
                logical,
                type_length,
                column_order,
                created_by,
                stats.bounds_are_deprecated(),
                stats.nan_count(),
            ) {
                return None;
            }
            let bytes = if descending {
                stats.max(metadata, &facts)?
            } else {
                stats.min(metadata, &facts)?
            };
            decode_bound_scalar(bytes, phys, logical, type_length, target_type)
        });
        if key.is_some() {
            any_present = true;
        }
        keys.push(key);
    }

    any_present.then_some(keys)
}

fn decode_be_signed_i128(bytes: &[u8]) -> Option<i128> {
    if bytes.is_empty() || bytes.len() > 16 {
        return None;
    }
    let fill = if bytes[0] & 0x80 != 0 { 0xFF } else { 0x00 };
    let mut buf = [fill; 16];
    let start = 16 - bytes.len();
    buf[start..].copy_from_slice(bytes);
    Some(i128::from_be_bytes(buf))
}

fn decode_be_signed_i256(bytes: &[u8]) -> Option<i256> {
    if bytes.is_empty() || bytes.len() > 32 {
        return None;
    }
    let fill = if bytes[0] & 0x80 != 0 { 0xFF } else { 0x00 };
    let mut buf = [fill; 32];
    let start = 32 - bytes.len();
    buf[start..].copy_from_slice(bytes);
    Some(i256::from_be_bytes(buf))
}

/// Extracts a file-level [`LexOrdering`] from an opened [`ParquetFile`]'s row-group
/// `sorting_columns` metadata, resolved against `table_schema`.
///
/// Fails closed (returns `None`) if the file has no row groups, if any row group omits or
/// disagrees on `sorting_columns`, if the leading sort column cannot be resolved to a flat
/// top-level field in `table_schema`, or if a multi-row-group file cannot be proven
/// non-overlapping and monotonic (including null placement) on the leading sort column.
pub(crate) fn ordering_from_parquet_file(
    file: &ParquetFile,
    table_schema: &Schema,
) -> Option<LexOrdering> {
    let metadata = file.metadata();
    let rg_count = metadata.row_group_count();
    if rg_count == 0 {
        return None;
    }

    let sorting_columns = common_row_group_sorting_columns(metadata, rg_count)?;
    let (leading_leaf_idx, leading_field_idx, mut sort_exprs) =
        resolve_sorting_columns(file, table_schema, &sorting_columns)?;

    if rg_count > 1 {
        let leading_arrow_type = table_schema.field(leading_field_idx).data_type();
        let leading_options = sort_exprs[0].options;
        let order = verify_row_groups_ordered(
            metadata,
            file.parquet_schema(),
            leading_leaf_idx,
            leading_arrow_type,
            leading_options,
        )?;
        if order == RowGroupOrder::WeaklyMonotonic {
            // Equal leading keys or nulls span a row-group boundary, so secondary
            // sort columns are not proven globally ordered across row groups.
            sort_exprs.truncate(1);
        }
    }

    LexOrdering::new(sort_exprs)
}

fn common_row_group_sorting_columns(
    metadata: &Metadata,
    rg_count: u32,
) -> Option<Vec<SortingColumn>> {
    let first: Vec<SortingColumn> = metadata
        .row_group_sorting_columns(0)
        .ok()??
        .collect::<Result<Vec<_>, _>>()
        .ok()?;
    if first.is_empty() {
        return None;
    }
    for rg in 1..rg_count {
        let cols: Vec<SortingColumn> = metadata
            .row_group_sorting_columns(rg)
            .ok()??
            .collect::<Result<Vec<_>, _>>()
            .ok()?;
        if cols != first {
            return None;
        }
    }
    Some(first)
}

fn resolve_sorting_columns(
    file: &ParquetFile,
    table_schema: &Schema,
    sorting_columns: &[SortingColumn],
) -> Option<(u32, usize, Vec<PhysicalSortExpr>)> {
    let mut sort_exprs = Vec::with_capacity(sorting_columns.len());
    let mut leading_field_idx = None;
    for sc in sorting_columns {
        let Some((field_idx, field_name)) =
            resolve_top_level_field(file, table_schema, sc.column_index())
        else {
            break;
        };
        if leading_field_idx.is_none() {
            leading_field_idx = Some(field_idx);
        }
        let expr = Arc::new(Column::new(field_name, field_idx));
        let options = SortOptions {
            descending: sc.descending(),
            nulls_first: sc.nulls_first(),
        };
        sort_exprs.push(PhysicalSortExpr::new(expr, options));
    }
    let leading_field_idx = leading_field_idx?;
    Some((
        sorting_columns[0].column_index(),
        leading_field_idx,
        sort_exprs,
    ))
}

fn resolve_top_level_field<'a>(
    file: &ParquetFile,
    table_schema: &'a Schema,
    leaf_idx: u32,
) -> Option<(usize, &'a str)> {
    let node = file.parquet_schema().column(leaf_idx)?;
    if node.repetition_level_max() != 0 {
        return None;
    }
    if let Some((field_idx, field)) = table_schema.column_with_name(node.name())
        && file.flat_leaf_column(field.name()) == Some(leaf_idx)
    {
        return Some((field_idx, field.name().as_str()));
    }
    for (field_idx, field) in table_schema.fields().iter().enumerate() {
        if file.flat_leaf_column(field.name()) == Some(leaf_idx) {
            return Some((field_idx, field.name().as_str()));
        }
    }
    None
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RowGroupOrder {
    StrictlyMonotonic,
    WeaklyMonotonic,
}

struct LeadingColumnMeta<'a> {
    phys: PhysicalType,
    logical: Option<LogicalType>,
    type_length: Option<u32>,
    column_order: Option<ColumnOrder>,
    created_by: Option<&'a str>,
    target_type: &'a DataType,
}

fn decode_trusted_rg_bounds(
    metadata: &Metadata,
    facts: &ChunkFacts,
    stats: &parkay::read::metadata::Statistics,
    col: &LeadingColumnMeta<'_>,
) -> Option<(ScalarValue, ScalarValue)> {
    if !can_trust_statistics_bounds(
        col.phys,
        col.logical,
        col.type_length,
        col.column_order,
        col.created_by,
        stats.bounds_are_deprecated(),
        stats.nan_count(),
    ) {
        return None;
    }
    let min = decode_bound_scalar(
        stats.min(metadata, facts)?,
        col.phys,
        col.logical,
        col.type_length,
        col.target_type,
    )?;
    let max = decode_bound_scalar(
        stats.max(metadata, facts)?,
        col.phys,
        col.logical,
        col.type_length,
        col.target_type,
    )?;
    if !matches!(
        min.partial_cmp(&max),
        Some(Ordering::Less | Ordering::Equal)
    ) {
        return None;
    }
    Some((min, max))
}

fn verify_row_groups_ordered(
    metadata: &Metadata,
    parquet_schema: &parkay::schema::Schema,
    leaf_idx: u32,
    arrow_type: &DataType,
    options: SortOptions,
) -> Option<RowGroupOrder> {
    let rg_count = metadata.row_group_count();
    let node = parquet_schema.column(leaf_idx)?;
    let is_required = node.definition_level_max() == 0;
    let column_order = metadata
        .column_orders()
        .ok()
        .flatten()
        .and_then(|orders| orders.collect::<Result<Vec<_>, _>>().ok())
        .and_then(|orders| orders.get(leaf_idx as usize).copied());
    let col = LeadingColumnMeta {
        phys: node.physical_type()?,
        logical: node.logical_type(),
        type_length: node.type_length(),
        column_order,
        created_by: metadata.created_by().unwrap_or(Some("parquet-mr")),
        target_type: unwrap_dictionary_type(arrow_type),
    };

    let mut facts = ChunkFacts::new();
    let cols = [leaf_idx];
    let request = Request::new(Columns::Indices(&cols), 0..rg_count).with_statistics();
    metadata.extract(&request, &mut facts).ok()?;

    let mut prev_boundary: Option<ScalarValue> = None;
    let mut nulls = NullPlacementTracker::new(options.nulls_first);
    let mut strictly_monotonic = true;

    for rg in 0..rg_count {
        let rg_rows = metadata.row_group_row_count(rg)?;
        if rg_rows == 0 {
            continue;
        }
        let stats = facts.statistics(ChunkSlot {
            row_group: rg,
            column: 0,
        })?;
        let rg_nulls = if is_required { 0 } else { stats.null_count()? };
        if rg_nulls > rg_rows {
            return None;
        }
        let has_nulls = rg_nulls > 0;
        let has_non_nulls = rg_nulls < rg_rows;

        let null_strict = nulls.observe(has_nulls, has_non_nulls)?;
        strictly_monotonic &= null_strict;

        if has_non_nulls {
            let (min, max) = decode_trusted_rg_bounds(metadata, &facts, stats, &col)?;
            if let Some(prev) = &prev_boundary {
                strictly_monotonic &= check_value_transition(options.descending, prev, &min, &max)?;
            }
            prev_boundary = Some(if options.descending { min } else { max });
        }
    }

    Some(if strictly_monotonic {
        RowGroupOrder::StrictlyMonotonic
    } else {
        RowGroupOrder::WeaklyMonotonic
    })
}

/// Tracks null vs non-null placement across consecutive row groups on the leading sort column.
struct NullPlacementTracker {
    nulls_first: bool,
    seen_null: bool,
    seen_non_null: bool,
}

impl NullPlacementTracker {
    const fn new(nulls_first: bool) -> Self {
        Self {
            nulls_first,
            seen_null: false,
            seen_non_null: false,
        }
    }

    /// Returns `None` on a `nulls_first` violation, `Some(false)` when nulls span a row-group
    /// boundary (so secondary sort columns cannot be assumed ordered across it), and
    /// `Some(true)` otherwise.
    const fn observe(&mut self, has_nulls: bool, has_non_nulls: bool) -> Option<bool> {
        if self.nulls_first {
            if self.seen_non_null && has_nulls {
                return None;
            }
        } else if self.seen_null && has_non_nulls {
            return None;
        }
        let strict = !(self.seen_null && has_nulls);
        if has_nulls {
            self.seen_null = true;
        }
        if has_non_nulls {
            self.seen_non_null = true;
        }
        Some(strict)
    }
}

/// Returns `Some(true)` for a strict transition (`<` ASC / `>` DESC), `Some(false)` for
/// an equal boundary (`==`), and `None` if the row groups overlap or cannot be compared.
fn check_value_transition(
    descending: bool,
    prev: &ScalarValue,
    min: &ScalarValue,
    max: &ScalarValue,
) -> Option<bool> {
    let cmp = if descending {
        prev.partial_cmp(max)?
    } else {
        prev.partial_cmp(min)?
    };
    match (descending, cmp) {
        (false, Ordering::Less) | (true, Ordering::Greater) => Some(true),
        (_, Ordering::Equal) => Some(false),
        (false, Ordering::Greater) | (true, Ordering::Less) => None,
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::{Int32Array, RecordBatch};
    use arrow_schema::Field;
    use parkay_arrow::ArrowReaderOptions;
    use parquet::arrow::ArrowWriter;
    use parquet::file::metadata::SortingColumn as ParquetSortingColumn;
    use parquet::file::properties::{EnabledStatistics, WriterProperties};

    use super::*;

    fn sorting_col(column_idx: i32, descending: bool, nulls_first: bool) -> ParquetSortingColumn {
        ParquetSortingColumn {
            column_idx,
            descending,
            nulls_first,
        }
    }

    fn write_parquet_batches(
        schema: &Arc<Schema>,
        batches: &[RecordBatch],
        props: WriterProperties,
    ) -> ParquetFile {
        let mut buf = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut buf, Arc::clone(schema), Some(props))
            .expect("create parquet writer");
        for batch in batches {
            writer.write(batch).expect("write batch");
            writer.flush().expect("flush row group");
        }
        writer.close().expect("close writer");
        ParquetFile::open(&buf, &ArrowReaderOptions::default()).expect("open parquet file")
    }

    #[test]
    fn ordering_sorted_two_row_groups_returns_lex_ordering() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("val", DataType::Int32, false),
        ]));
        let b1 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(Int32Array::from(vec![30, 20, 10])),
            ],
        )
        .expect("batch 1");
        let b2 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![4, 5, 6])),
                Arc::new(Int32Array::from(vec![60, 50, 40])),
            ],
        )
        .expect("batch 2");

        let props = WriterProperties::builder()
            .set_sorting_columns(Some(vec![
                sorting_col(0, false, false),
                sorting_col(1, true, false),
            ]))
            .build();
        let file = write_parquet_batches(&schema, &[b1, b2], props);
        assert_eq!(file.metadata().row_group_count(), 2);

        let ordering =
            ordering_from_parquet_file(&file, &schema).expect("expected ordering for sorted RGs");
        assert_eq!(ordering.len(), 2);
        assert_eq!(
            ordering[0],
            PhysicalSortExpr::new(
                Arc::new(Column::new("id", 0)),
                SortOptions {
                    descending: false,
                    nulls_first: false,
                },
            )
        );
        assert_eq!(
            ordering[1],
            PhysicalSortExpr::new(
                Arc::new(Column::new("val", 1)),
                SortOptions {
                    descending: true,
                    nulls_first: false,
                },
            )
        );
    }

    #[test]
    fn ordering_overlapping_two_row_groups_returns_none() {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let b1 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int32Array::from(vec![1, 5, 10]))],
        )
        .expect("batch 1");
        let b2 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int32Array::from(vec![8, 12, 15]))],
        )
        .expect("batch 2");

        let props = WriterProperties::builder()
            .set_sorting_columns(Some(vec![sorting_col(0, false, false)]))
            .build();
        let file = write_parquet_batches(&schema, &[b1, b2], props);
        assert_eq!(file.metadata().row_group_count(), 2);

        assert!(ordering_from_parquet_file(&file, &schema).is_none());
    }

    #[test]
    fn ordering_nulls_violating_nulls_first_returns_none() {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, true)]));
        // RG 0 has non-nulls, RG 1 has a null -> violates nulls_first = true.
        let b1 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int32Array::from(vec![Some(1), Some(2)]))],
        )
        .expect("batch 1");
        let b2 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int32Array::from(vec![None, Some(3)]))],
        )
        .expect("batch 2");

        let props = WriterProperties::builder()
            .set_sorting_columns(Some(vec![sorting_col(0, false, true)]))
            .build();
        let file = write_parquet_batches(&schema, &[b1, b2], props);
        assert_eq!(file.metadata().row_group_count(), 2);

        assert!(ordering_from_parquet_file(&file, &schema).is_none());
    }

    #[test]
    fn ordering_stops_at_first_unresolvable_column() {
        let file_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("extra", DataType::Int32, false),
            Field::new("val", DataType::Int32, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&file_schema),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(Int32Array::from(vec![10, 20])),
                Arc::new(Int32Array::from(vec![100, 200])),
            ],
        )
        .expect("batch");

        let props = WriterProperties::builder()
            .set_sorting_columns(Some(vec![
                sorting_col(0, false, false),
                sorting_col(1, false, false),
                sorting_col(2, false, false),
            ]))
            .build();
        let file = write_parquet_batches(&file_schema, &[batch], props);

        // `extra` is absent from table_schema; must keep only `id` and stop before `val`.
        let table_schema = Schema::new(vec![
            Field::new("val", DataType::Int32, false),
            Field::new("id", DataType::Int32, false),
        ]);
        let ordering =
            ordering_from_parquet_file(&file, &table_schema).expect("leading prefix ordering");
        assert_eq!(ordering.len(), 1);
        assert_eq!(
            ordering[0],
            PhysicalSortExpr::new(
                Arc::new(Column::new("id", 1)),
                SortOptions {
                    descending: false,
                    nulls_first: false,
                },
            )
        );
    }

    #[test]
    fn required_column_omitted_statistics_reports_exact_zero_nulls() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("req", DataType::Int32, false),
            Field::new("opt", DataType::Int32, true),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(Int32Array::from(vec![Some(10), None, Some(30)])),
            ],
        )
        .expect("batch");

        let props = WriterProperties::builder()
            .set_statistics_enabled(EnabledStatistics::None)
            .build();
        let file = write_parquet_batches(&schema, &[batch], props);

        let stats = statistics_from_parquet_file(&file, &schema);
        assert_eq!(stats.column_statistics[0].null_count, Precision::Exact(0));
        assert_eq!(stats.column_statistics[1].null_count, Precision::Absent);
        // Column byte sizes are still computed even when Parquet statistics are disabled.
        assert_eq!(stats.column_statistics[0].byte_size, Precision::Exact(12));
        assert_eq!(stats.column_statistics[1].byte_size, Precision::Exact(12));
    }

    #[test]
    fn statistics_report_column_byte_sizes_mixed_exactness_and_missing_null_bounds() {
        use arrow_array::{Int64Array, StringArray};

        let file_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("label", DataType::Utf8, true),
        ]));
        let short_min = "aaa";
        let long_mid = format!("mmm_{}", "x".repeat(120));
        let b1 = RecordBatch::try_new(
            Arc::clone(&file_schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(StringArray::from(vec![Some(short_min), Some("bbb")])),
            ],
        )
        .expect("b1");
        let b2 = RecordBatch::try_new(
            Arc::clone(&file_schema),
            vec![
                Arc::new(Int64Array::from(vec![3, 4])),
                Arc::new(StringArray::from(vec![
                    Some(long_mid.as_str()),
                    Some("zzz"),
                ])),
            ],
        )
        .expect("b2");

        let props = WriterProperties::builder()
            .set_statistics_truncate_length(Some(16))
            .build();
        let file = write_parquet_batches(&file_schema, &[b1, b2], props);

        let table_schema = Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("label", DataType::Utf8View, true),
            Field::new("absent_col", DataType::Int32, true),
        ]);
        let stats = statistics_from_parquet_file(&file, &table_schema);
        assert_eq!(stats.num_rows, Precision::Exact(4));
        // Fixed-width primitive: 4 * 8 = 32 bytes exact.
        assert_eq!(stats.column_statistics[0].byte_size, Precision::Exact(32));
        // Variable-width string: inexact uncompressed Parquet size (> 0).
        assert!(matches!(
            stats.column_statistics[1].byte_size,
            Precision::Inexact(n) if n > 0
        ));
        // Global min "aaa" came from RG 0 where min_is_exact = true, so RG 1's truncated
        // larger min ("mmm_...") must NOT downgrade global min to Inexact!
        assert_eq!(
            stats.column_statistics[1].min_value,
            Precision::Exact(ScalarValue::Utf8View(Some("aaa".to_owned())))
        );
        // Missing column reports exact NULL bounds, exact num_rows nulls, and exact byte_size.
        assert_eq!(stats.column_statistics[2].null_count, Precision::Exact(4));
        assert_eq!(
            stats.column_statistics[2].min_value,
            Precision::Exact(ScalarValue::Int32(None))
        );
        assert_eq!(
            stats.column_statistics[2].max_value,
            Precision::Exact(ScalarValue::Int32(None))
        );
        assert_eq!(stats.column_statistics[2].byte_size, Precision::Exact(16));
    }
}
