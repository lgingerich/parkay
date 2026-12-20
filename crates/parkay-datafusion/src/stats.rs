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

use arrow_schema::{DataType, Schema, SortOptions, TimeUnit as ArrowTimeUnit};
use datafusion_common::stats::Precision;
use datafusion_common::{ColumnStatistics, ScalarValue, Statistics};
use datafusion_physical_expr::expressions::Column;
use datafusion_physical_expr::{LexOrdering, PhysicalSortExpr};
use parkay::metadata::{ChunkFacts, ChunkSlot, Columns, Metadata, Request, SortingColumn};
use parkay::pruning::can_trust_statistics_bounds;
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
                Some(ord) => {
                    let chosen = if ord == wanted { scalar } else { cur };
                    if rg_exact {
                        BoundState::Exact(chosen)
                    } else {
                        BoundState::Inexact(chosen)
                    }
                }
                None => BoundState::Invalid,
            },
            BoundState::Inexact(cur) => match scalar.partial_cmp(&cur) {
                Some(ord) => BoundState::Inexact(if ord == wanted { scalar } else { cur }),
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

/// Builds `DataFusion` file-level [`Statistics`] (row count, total byte size, and
/// per-column `null_count`, `min_value`, `max_value`) from an opened [`ParquetFile`].
pub(crate) fn statistics_from_parquet_file(
    file: &ParquetFile,
    table_schema: &Schema,
) -> Statistics {
    let metadata = file.metadata();
    let parquet_schema = file.parquet_schema();
    let plan = file.plan();

    let total_rows_u64 = metadata.row_count();
    let num_rows = usize::try_from(total_rows_u64).map_or(Precision::Absent, Precision::Exact);
    let total_byte_size = total_uncompressed_byte_size(metadata);
    let rg_count = metadata.row_group_count();
    let field_count = table_schema.fields().len();

    if rg_count == 0 || total_rows_u64 == 0 {
        let column_statistics = (0..field_count)
            .map(|_| ColumnStatistics {
                null_count: Precision::Exact(0),
                ..ColumnStatistics::new_unknown()
            })
            .collect();
        return Statistics {
            num_rows,
            total_byte_size,
            column_statistics,
        };
    }

    let mut field_leaf_indices: Vec<Option<u32>> = Vec::with_capacity(field_count);
    let mut present_in_file: Vec<bool> = Vec::with_capacity(field_count);
    let mut extract_cols: Vec<u32> = Vec::with_capacity(field_count);

    for field in table_schema.fields() {
        present_in_file.push(plan.arrow_schema().index_of(field.name()).is_ok());
        let leaf_idx = plan.flat_leaf_column(field.name()).filter(|&idx| {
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
                &Request::new(Columns::Indices(&extract_cols), 0..rg_count).with_statistics(),
                &mut facts,
            )
            .is_ok();

    let column_orders: Option<Vec<ColumnOrder>> = metadata
        .column_orders()
        .ok()
        .flatten()
        .and_then(|orders| orders.collect::<Result<Vec<_>, _>>().ok());

    let mut column_statistics = Vec::with_capacity(field_count);
    for (field_idx, field) in table_schema.fields().iter().enumerate() {
        if !present_in_file[field_idx] {
            column_statistics.push(ColumnStatistics {
                null_count: num_rows,
                ..ColumnStatistics::new_unknown()
            });
            continue;
        }
        let col_stats = field_leaf_indices[field_idx]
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
                    leaf_idx,
                    col_slot_idx,
                    col_order,
                    field.data_type(),
                ))
            })
            .unwrap_or_else(ColumnStatistics::new_unknown);
        column_statistics.push(col_stats);
    }

    Statistics {
        num_rows,
        total_byte_size,
        column_statistics,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper aggregating per-row-group Parquet statistics for one leaf column"
)]
fn summarize_leaf_column(
    metadata: &Metadata,
    parquet_schema: &parkay::metadata::Schema,
    facts: &ChunkFacts,
    rg_count: u32,
    leaf_idx: u32,
    col_slot_idx: u32,
    column_order: Option<ColumnOrder>,
    arrow_type: &DataType,
) -> ColumnStatistics {
    let Some(node) = parquet_schema.column(leaf_idx) else {
        return ColumnStatistics::new_unknown();
    };
    let Some(phys) = node.physical_type() else {
        return ColumnStatistics::new_unknown();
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

    let mut total_nulls: u64 = 0;
    let mut null_count_known = true;
    let mut min_acc = BoundAccumulator::new(BoundKind::Min);
    let mut max_acc = BoundAccumulator::new(BoundKind::Max);
    let created_by = metadata.created_by().unwrap_or(Some("parquet-mr"));

    for rg in 0..rg_count {
        let rg_rows = metadata.row_group_row_count(rg).unwrap_or(0);
        if rg_rows == 0 {
            continue;
        }
        let Some(stats) = facts.statistics(ChunkSlot {
            row_group: rg,
            column: col_slot_idx,
        }) else {
            null_count_known &= is_required;
            min_acc.invalidate();
            max_acc.invalidate();
            break;
        };

        let rg_nulls = if is_required {
            Some(0)
        } else {
            stats.null_count()
        };
        match rg_nulls {
            Some(nc) if nc <= rg_rows => match total_nulls.checked_add(nc) {
                Some(sum) => total_nulls = sum,
                None => null_count_known = false,
            },
            Some(_) => {
                null_count_known = false;
                min_acc.invalidate();
                max_acc.invalidate();
                break;
            }
            None => null_count_known = false,
        }
        if rg_nulls == Some(rg_rows) || (min_acc.is_invalid() && max_acc.is_invalid()) {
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
            min_acc.invalidate();
            max_acc.invalidate();
            continue;
        }

        let decode = |bytes: &[u8]| {
            decode_bound_scalar(bytes, phys, logical, type_length, target_type)
                .map(|scalar| wrap_dictionary_scalar(scalar, arrow_type))
        };
        min_acc.update(
            stats.min(metadata, facts),
            stats.min_is_exact(),
            is_byte_array,
            decode,
        );
        max_acc.update(
            stats.max(metadata, facts),
            stats.max_is_exact(),
            is_byte_array,
            decode,
        );
    }

    let null_count = if null_count_known {
        usize::try_from(total_nulls).map_or(Precision::Absent, Precision::Exact)
    } else {
        Precision::Absent
    };

    ColumnStatistics {
        null_count,
        max_value: max_acc.finish(),
        min_value: min_acc.finish(),
        sum_value: Precision::Absent,
        distinct_count: Precision::Absent,
        byte_size: Precision::Absent,
    }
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

fn decode_bound_scalar(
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
    parquet_schema: &parkay::metadata::Schema,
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
    let plan = file.plan();
    if let Some((field_idx, field)) = table_schema.column_with_name(node.name())
        && plan.flat_leaf_column(field.name()) == Some(leaf_idx)
    {
        return Some((field_idx, field.name().as_str()));
    }
    for (field_idx, field) in table_schema.fields().iter().enumerate() {
        if plan.flat_leaf_column(field.name()) == Some(leaf_idx) {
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
    stats: &parkay::metadata::Statistics,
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
    parquet_schema: &parkay::metadata::Schema,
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
    }
}
