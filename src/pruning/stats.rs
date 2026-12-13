//! Row-group statistics, Bloom filter, and page-index pruning.

use std::cmp::Ordering;

use super::bloom::BloomFilter;
use super::column_index::ColumnIndex;
use super::offset_index::OffsetIndex;
use super::predicate::{Predicate, PruneResult, Value};
use super::trust::{
    ValueOrder, is_buggy_deprecated_writer, resolve_deprecated_order, resolve_modern_order,
};
use crate::errors::IndexError;
use crate::metadata::{Metadata, Node, Statistics};
use crate::types::{ColumnOrder, LogicalType, PhysicalType};

/// Maximum `Predicate::In` cardinality probed against a Bloom filter before short-
/// circuiting to [`PruneResult::MayMatch`].
const BLOOM_IN_SET_MAX: usize = 100;

/// Caller-owned reusable buffer of per-page [`PruneResult`] values populated by
/// [`ColumnPruner::prune_pages`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PageSelection {
    results: Vec<PruneResult>,
    excluded_count: u32,
    all_match_count: u32,
}

impl PageSelection {
    /// Creates an empty, reusable `PageSelection` buffer.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            results: Vec::new(),
            excluded_count: 0,
            all_match_count: 0,
        }
    }

    /// Number of pages in the current selection.
    #[must_use]
    pub fn page_count(&self) -> u32 {
        debug_assert!(u32::try_from(self.results.len()).is_ok());
        self.results.len() as u32
    }

    /// Per-page pruning outcomes in page order.
    #[must_use]
    pub fn results(&self) -> &[PruneResult] {
        &self.results
    }

    /// Number of pages whose outcome is [`PruneResult::Exclude`].
    #[must_use]
    pub const fn excluded_count(&self) -> u32 {
        self.excluded_count
    }

    /// Returns `true` when zero pages were excluded (`excluded_count() == 0`), allowing
    /// a scanner to skip per-page selection overhead and read the chunk sequentially.
    #[must_use]
    pub const fn all_kept(&self) -> bool {
        self.excluded_count == 0
    }

    /// Returns `true` when every page in the selection is [`PruneResult::Exclude`].
    #[must_use]
    pub fn all_excluded(&self) -> bool {
        self.excluded_count == self.page_count()
    }

    /// Returns `true` when every page in the selection is [`PruneResult::AllMatch`].
    #[must_use]
    pub fn all_match(&self) -> bool {
        self.all_match_count == self.page_count()
    }

    fn clear(&mut self) {
        self.results.clear();
        self.excluded_count = 0;
        self.all_match_count = 0;
    }

    fn push(&mut self, result: PruneResult) {
        match result {
            PruneResult::Exclude => self.excluded_count += 1,
            PruneResult::AllMatch => self.all_match_count += 1,
            PruneResult::MayMatch => {}
        }
        self.results.push(result);
    }
}

/// Statistics view of one prunable unit (a row group or a single data page).
struct UnitStats<'a> {
    row_count: u64,
    is_all_null: bool,
    null_count: Option<u64>,
    nan_count: Option<u64>,
    min_bytes: Option<&'a [u8]>,
    max_bytes: Option<&'a [u8]>,
    min_is_exact: Option<bool>,
    max_is_exact: Option<bool>,
    order: Option<ValueOrder>,
}

/// Precomputed statistics trust policy and ordering for one leaf column.
///
/// Construct once per column from its schema [`Node`], file [`ColumnOrder`], and
/// `created_by` string, then reuse across every row group, page index, and Bloom filter
/// for that column.
#[derive(Debug, Clone, Copy)]
pub struct ColumnPruner {
    physical_type: Option<PhysicalType>,
    type_length: Option<u32>,
    flags: u8,
    modern_order: Option<ValueOrder>,
    deprecated_order: Option<ValueOrder>,
}

impl ColumnPruner {
    const FLAG_REPEATED: u8 = 1 << 0;
    const FLAG_NON_NULLABLE: u8 = 1 << 1;
    const FLAG_FLOAT16: u8 = 1 << 2;
    const FLAG_BYTE_ARRAY_DECIMAL: u8 = 1 << 3;

    /// Builds a pruner for `node` using the file's `column_order` for that leaf column
    /// and the file's `created_by` writer string.
    #[must_use]
    pub fn new(
        node: Node<'_>,
        column_order: Option<ColumnOrder>,
        created_by: Option<&str>,
    ) -> Self {
        let physical_type = node.physical_type();
        let logical_type = node.logical_type();
        let type_length = node.type_length();
        let mut flags = 0_u8;
        if node.repetition_level_max() > 0 {
            flags |= Self::FLAG_REPEATED;
        }
        if node.definition_level_max() == 0 {
            flags |= Self::FLAG_NON_NULLABLE;
        }
        if physical_type == Some(PhysicalType::FixedLenByteArray)
            && logical_type == Some(LogicalType::Float16)
            && type_length == Some(2)
        {
            flags |= Self::FLAG_FLOAT16;
        }
        if physical_type == Some(PhysicalType::ByteArray)
            && matches!(logical_type, Some(LogicalType::Decimal { .. }))
        {
            flags |= Self::FLAG_BYTE_ARRAY_DECIMAL;
        }

        let modern_order = physical_type
            .and_then(|phys| resolve_modern_order(phys, logical_type, type_length, column_order));
        let deprecated_order = if is_buggy_deprecated_writer(created_by) {
            None
        } else {
            physical_type.and_then(|phys| resolve_deprecated_order(phys, logical_type))
        };

        Self {
            physical_type,
            type_length,
            flags,
            modern_order,
            deprecated_order,
        }
    }

    const fn is_repeated(&self) -> bool {
        self.flags & Self::FLAG_REPEATED != 0
    }

    const fn is_non_nullable(&self) -> bool {
        self.flags & Self::FLAG_NON_NULLABLE != 0
    }

    const fn is_float16(&self) -> bool {
        self.flags & Self::FLAG_FLOAT16 != 0
    }

    const fn is_byte_array_decimal(&self) -> bool {
        self.flags & Self::FLAG_BYTE_ARRAY_DECIMAL != 0
    }

    /// Evaluates `predicate` against a row group's column chunk [`Statistics`].
    ///
    /// Returns [`PruneResult::Exclude`] only when zero rows can match and
    /// [`PruneResult::AllMatch`] only when every row is guaranteed to match; otherwise
    /// returns [`PruneResult::MayMatch`].
    #[must_use]
    pub fn prune_row_group(
        &self,
        stats: &Statistics,
        metadata: &Metadata,
        row_group_row_count: u64,
        predicate: &Predicate<'_>,
    ) -> PruneResult {
        let order = if stats.bounds_are_deprecated() {
            self.deprecated_order
        } else {
            self.modern_order
        };
        let unit = UnitStats {
            row_count: row_group_row_count,
            is_all_null: false,
            null_count: stats.null_count(),
            nan_count: stats.nan_count(),
            min_bytes: stats.min(metadata),
            max_bytes: stats.max(metadata),
            min_is_exact: stats.min_is_exact(),
            max_is_exact: stats.max_is_exact(),
            order,
        };
        self.prune_unit(&unit, predicate, false)
    }

    /// Evaluates `predicate` against a column chunk's [`BloomFilter`].
    ///
    /// Supports [`Predicate::Eq`] and [`Predicate::In`] (short-circuiting `In` sets
    /// larger than 100 values to [`PruneResult::MayMatch`]). Never returns
    /// [`PruneResult::AllMatch`].
    #[must_use]
    pub fn prune_bloom(&self, bloom: &BloomFilter<'_>, predicate: &Predicate<'_>) -> PruneResult {
        match predicate {
            Predicate::Eq(value) => match self.bloom_might_contain(bloom, *value) {
                Some(false) => PruneResult::Exclude,
                Some(true) | None => PruneResult::MayMatch,
            },
            Predicate::In(values) => {
                if values.is_empty() {
                    return PruneResult::Exclude;
                }
                if values.len() > BLOOM_IN_SET_MAX {
                    return PruneResult::MayMatch;
                }
                for &value in *values {
                    match self.bloom_might_contain(bloom, value) {
                        Some(false) => {}
                        Some(true) | None => return PruneResult::MayMatch,
                    }
                }
                PruneResult::Exclude
            }
            _ => PruneResult::MayMatch,
        }
    }

    /// Evaluates `predicate` against every page described by `column_index` and
    /// `offset_index`, writing per-page outcomes into the caller-owned `out` buffer.
    ///
    /// # Errors
    ///
    /// Returns [`IndexError::PageCountMismatch`] if `column_index` and `offset_index`
    /// report different page counts.
    pub fn prune_pages(
        &self,
        column_index: &ColumnIndex,
        offset_index: &OffsetIndex,
        row_group_row_count: u64,
        predicate: &Predicate<'_>,
        out: &mut PageSelection,
    ) -> Result<(), IndexError> {
        out.clear();
        let ci_pages = column_index.page_count();
        let oi_pages = offset_index.page_count();
        if ci_pages != oi_pages {
            return Err(IndexError::PageCountMismatch {
                column_index: ci_pages,
                offset_index: oi_pages,
            });
        }

        out.results.reserve(ci_pages as usize);
        let order = self.modern_order;
        let literals_valid = match predicate {
            Predicate::IsNull | Predicate::IsNotNull => true,
            _ => self.physical_type.is_some_and(|physical_type| {
                predicate_all_values(predicate, |v| v.physical_type() == physical_type)
            }),
        };
        for page in 0..ci_pages {
            let Some(range) = offset_index.page_row_range(page, row_group_row_count) else {
                out.push(PruneResult::MayMatch);
                continue;
            };
            let unit = UnitStats {
                row_count: range.end - range.start,
                is_all_null: column_index.is_null_page(page),
                null_count: column_index.null_count(page),
                nan_count: column_index.nan_count(page),
                min_bytes: column_index.min_value(page),
                max_bytes: column_index.max_value(page),
                min_is_exact: None,
                max_is_exact: None,
                order: if literals_valid { order } else { None },
            };
            out.push(self.prune_unit(&unit, predicate, literals_valid));
        }

        Ok(())
    }

    fn bloom_might_contain(&self, bloom: &BloomFilter<'_>, value: Value<'_>) -> Option<bool> {
        let physical_type = self.physical_type?;
        if value.physical_type() != physical_type {
            return None;
        }
        match value {
            // Parquet does not define Bloom filters for BOOLEAN.
            Value::Boolean(_) => Some(true),
            Value::Int32(v) => Some(bloom.might_contain_i32(v)),
            Value::Int64(v) => Some(bloom.might_contain_i64(v)),
            Value::Float(v) => Some(bloom_probe_float(
                bloom,
                v.is_nan(),
                v == 0.0,
                &v.to_le_bytes(),
                &0.0_f32.to_le_bytes(),
                &(-0.0_f32).to_le_bytes(),
            )),
            Value::Double(v) => Some(bloom_probe_float(
                bloom,
                v.is_nan(),
                v == 0.0,
                &v.to_le_bytes(),
                &0.0_f64.to_le_bytes(),
                &(-0.0_f64).to_le_bytes(),
            )),
            Value::ByteArray(bytes) => {
                // Variable-width decimal bytes are not canonically unique across widths.
                if self.is_byte_array_decimal() {
                    return Some(true);
                }
                Some(bloom.might_contain_bytes(bytes))
            }
            Value::FixedLenByteArray(bytes) => {
                if let Some(expected_len) = self.type_length
                    && bytes.len() != expected_len as usize
                {
                    return None;
                }
                if self.is_float16() {
                    let bits = decode_le(bytes, u16::from_le_bytes)?;
                    return Some(bloom_probe_float(
                        bloom,
                        f16_is_nan(bits),
                        f16_is_zero(bits),
                        bytes,
                        &0x0000_u16.to_le_bytes(),
                        &0x8000_u16.to_le_bytes(),
                    ));
                }
                Some(bloom.might_contain_bytes(bytes))
            }
            Value::Int96(bytes) => Some(bloom.might_contain_bytes(&bytes)),
        }
    }

    fn prune_unit<'a>(
        &self,
        unit: &UnitStats<'a>,
        predicate: &Predicate<'a>,
        literals_prevalidated: bool,
    ) -> PruneResult {
        let Some(physical_type) = self.physical_type else {
            return PruneResult::MayMatch;
        };
        if unit.row_count == 0 {
            return PruneResult::Exclude;
        }

        // On repeated columns, `null_count` counts leaf slots rather than top-level rows,
        // so never compare `null_count == row_count` on repeated columns.
        let all_null =
            unit.is_all_null || (!self.is_repeated() && unit.null_count == Some(unit.row_count));
        let has_no_nulls = !all_null && (self.is_non_nullable() || unit.null_count == Some(0));

        match predicate {
            Predicate::IsNull => {
                if all_null {
                    PruneResult::AllMatch
                } else if has_no_nulls {
                    PruneResult::Exclude
                } else {
                    PruneResult::MayMatch
                }
            }
            Predicate::IsNotNull => {
                if all_null {
                    PruneResult::Exclude
                } else if has_no_nulls {
                    PruneResult::AllMatch
                } else {
                    PruneResult::MayMatch
                }
            }
            _ => {
                if all_null {
                    return PruneResult::Exclude;
                }
                if let Predicate::In(values) = predicate
                    && values.is_empty()
                {
                    return PruneResult::Exclude;
                }
                let non_null_count = if self.is_repeated() {
                    None
                } else if self.is_non_nullable() {
                    Some(unit.row_count)
                } else {
                    unit.null_count.and_then(|n| unit.row_count.checked_sub(n))
                };
                let non_null_result = self.prune_non_null(
                    physical_type,
                    unit,
                    non_null_count,
                    predicate,
                    literals_prevalidated,
                );
                match non_null_result {
                    PruneResult::Exclude => PruneResult::Exclude,
                    PruneResult::AllMatch if has_no_nulls => PruneResult::AllMatch,
                    PruneResult::AllMatch | PruneResult::MayMatch => PruneResult::MayMatch,
                }
            }
        }
    }

    fn prune_non_null<'a>(
        &self,
        physical_type: PhysicalType,
        unit: &UnitStats<'a>,
        non_null_count: Option<u64>,
        predicate: &Predicate<'a>,
        literals_prevalidated: bool,
    ) -> PruneResult {
        let Some(order) = unit.order else {
            return PruneResult::MayMatch;
        };
        if !literals_prevalidated
            && !predicate_all_values(predicate, |v| v.physical_type() == physical_type)
        {
            return PruneResult::MayMatch;
        }

        let exact = unit.min_is_exact != Some(false) && unit.max_is_exact != Some(false);
        let type_length = self.type_length;
        let check_len = |b: &'a [u8]| match type_length {
            Some(len) if b.len() != len as usize => None,
            _ => Some(b),
        };
        macro_rules! prune_le {
            ($from_le:path, $pat:pat => $val:expr) => {
                prune_ord(
                    unit,
                    exact,
                    predicate,
                    |b| decode_le(b, $from_le),
                    |v| match v {
                        $pat => Some($val),
                        _ => None,
                    },
                )
            };
        }
        match order {
            ValueOrder::Boolean => prune_ord(
                unit,
                exact,
                predicate,
                |b| match b {
                    [0] => Some(false),
                    [1] => Some(true),
                    _ => None,
                },
                |v| match v {
                    Value::Boolean(b) => Some(b),
                    _ => None,
                },
            ),
            ValueOrder::SignedInt32 => prune_le!(i32::from_le_bytes, Value::Int32(n) => n),
            ValueOrder::UnsignedInt32 => {
                prune_le!(u32::from_le_bytes, Value::Int32(n) => n.cast_unsigned())
            }
            ValueOrder::SignedInt64 => prune_le!(i64::from_le_bytes, Value::Int64(n) => n),
            ValueOrder::UnsignedInt64 => {
                prune_le!(u64::from_le_bytes, Value::Int64(n) => n.cast_unsigned())
            }
            ValueOrder::Float { ieee_total } => {
                prune_float::<f32>(unit, non_null_count, exact, ieee_total, predicate)
            }
            ValueOrder::Double { ieee_total } => {
                prune_float::<f64>(unit, non_null_count, exact, ieee_total, predicate)
            }
            ValueOrder::Float16 { ieee_total } => {
                prune_float::<Float16>(unit, non_null_count, exact, ieee_total, predicate)
            }
            ValueOrder::UnsignedBytes => prune_ord(unit, exact, predicate, check_len, |v| {
                extract_bytes(v, type_length)
            }),
            ValueOrder::SignedDecimalBytes => prune_ordered(
                unit.min_bytes,
                unit.max_bytes,
                exact,
                predicate,
                |b| (!b.is_empty()).then_some(b).and_then(check_len),
                |v| extract_bytes(v, type_length).filter(|b| !b.is_empty()),
                |a, b| cmp_signed_be_decimal(a, b).unwrap_or(Ordering::Equal),
            ),
            ValueOrder::Int96Timestamp => prune_ordered(
                unit.min_bytes,
                unit.max_bytes,
                exact,
                predicate,
                |b| b.try_into().ok(),
                |v| match v {
                    Value::Int96(b) => Some(b),
                    _ => None,
                },
                |a, b| cmp_int96_timestamp(&a, &b),
            ),
        }
    }
}

#[inline]
fn decode_le<const N: usize, T>(bytes: &[u8], from_le: fn([u8; N]) -> T) -> Option<T> {
    bytes.try_into().ok().map(from_le)
}

fn bloom_probe_float(
    bloom: &BloomFilter<'_>,
    is_nan: bool,
    is_zero: bool,
    bytes: &[u8],
    pos_zero: &[u8],
    neg_zero: &[u8],
) -> bool {
    if is_nan {
        false
    } else if is_zero {
        bloom.might_contain_bytes(pos_zero) || bloom.might_contain_bytes(neg_zero)
    } else {
        bloom.might_contain_bytes(bytes)
    }
}

fn extract_bytes(v: Value<'_>, type_length: Option<u32>) -> Option<&[u8]> {
    match v {
        Value::ByteArray(b) => Some(b),
        Value::FixedLenByteArray(b) => match type_length {
            Some(len) if b.len() != len as usize => None,
            _ => Some(b),
        },
        _ => None,
    }
}

fn predicate_all_values<'a>(
    predicate: &Predicate<'a>,
    mut check: impl FnMut(Value<'a>) -> bool,
) -> bool {
    match predicate {
        Predicate::Eq(v)
        | Predicate::NotEq(v)
        | Predicate::Lt(v)
        | Predicate::LtEq(v)
        | Predicate::Gt(v)
        | Predicate::GtEq(v) => check(*v),
        Predicate::Between { low, high } => check(*low) && check(*high),
        Predicate::In(values) => values.iter().all(|&v| check(v)),
        Predicate::IsNull | Predicate::IsNotNull => true,
    }
}

/// Decodes an optional bound slice, returning `Err(())` if a present bound is malformed.
#[inline]
fn decode_opt_bound<'a, T>(
    bytes: Option<&'a [u8]>,
    decode: impl FnOnce(&'a [u8]) -> Option<T>,
) -> Result<Option<T>, ()> {
    match bytes {
        Some(raw) => decode(raw).map(Some).ok_or(()),
        None => Ok(None),
    }
}

const fn invert(result: PruneResult) -> PruneResult {
    match result {
        PruneResult::Exclude => PruneResult::AllMatch,
        PruneResult::AllMatch => PruneResult::Exclude,
        PruneResult::MayMatch => PruneResult::MayMatch,
    }
}

// ---------------------------------------------------------------------------------------
// Non-float total-order interval pruning.

fn prune_ord<'a, T: Copy + Ord>(
    unit: &UnitStats<'a>,
    bounds_can_prove_singleton: bool,
    predicate: &Predicate<'a>,
    decode_bound: impl Fn(&'a [u8]) -> Option<T>,
    extract_value: impl Fn(Value<'a>) -> Option<T>,
) -> PruneResult {
    prune_ordered(
        unit.min_bytes,
        unit.max_bytes,
        bounds_can_prove_singleton,
        predicate,
        decode_bound,
        extract_value,
        |a, b| a.cmp(&b),
    )
}

fn prune_ordered<'a, T: Copy>(
    min_bytes: Option<&'a [u8]>,
    max_bytes: Option<&'a [u8]>,
    bounds_can_prove_singleton: bool,
    predicate: &Predicate<'a>,
    decode_bound: impl Fn(&'a [u8]) -> Option<T>,
    extract_value: impl Fn(Value<'a>) -> Option<T>,
    cmp: impl Fn(T, T) -> Ordering,
) -> PruneResult {
    let Ok(min) = decode_opt_bound(min_bytes, &decode_bound) else {
        return PruneResult::MayMatch;
    };
    let Ok(max) = decode_opt_bound(max_bytes, &decode_bound) else {
        return PruneResult::MayMatch;
    };

    if let (Some(lo), Some(hi)) = (min, max)
        && cmp(lo, hi) == Ordering::Greater
    {
        return PruneResult::MayMatch;
    }

    eval_interval_predicate(
        min,
        max,
        bounds_can_prove_singleton,
        predicate,
        &extract_value,
        &|_| false,
        &cmp,
    )
}

fn eval_interval_predicate<'a, T: Copy>(
    min: Option<T>,
    max: Option<T>,
    bounds_can_prove_singleton: bool,
    predicate: &Predicate<'a>,
    extract_value: &impl Fn(Value<'a>) -> Option<T>,
    is_nan: &impl Fn(T) -> bool,
    cmp: &impl Fn(T, T) -> Ordering,
) -> PruneResult {
    match predicate {
        Predicate::Eq(v) => eval_single(v, extract_value, is_nan, PruneResult::Exclude, |x| {
            eval_eq(min, max, bounds_can_prove_singleton, x, cmp)
        }),
        Predicate::NotEq(v) => eval_single(v, extract_value, is_nan, PruneResult::AllMatch, |x| {
            invert(eval_eq(min, max, bounds_can_prove_singleton, x, cmp))
        }),
        Predicate::Lt(v) => eval_single(v, extract_value, is_nan, PruneResult::Exclude, |x| {
            if min.is_some_and(|lo| cmp(x, lo) != Ordering::Greater) {
                PruneResult::Exclude
            } else if max.is_some_and(|hi| cmp(hi, x) == Ordering::Less) {
                PruneResult::AllMatch
            } else {
                PruneResult::MayMatch
            }
        }),
        Predicate::LtEq(v) => eval_single(v, extract_value, is_nan, PruneResult::Exclude, |x| {
            if min.is_some_and(|lo| cmp(x, lo) == Ordering::Less) {
                PruneResult::Exclude
            } else if max.is_some_and(|hi| cmp(hi, x) != Ordering::Greater) {
                PruneResult::AllMatch
            } else {
                PruneResult::MayMatch
            }
        }),
        Predicate::Gt(v) => eval_single(v, extract_value, is_nan, PruneResult::Exclude, |x| {
            if max.is_some_and(|hi| cmp(x, hi) != Ordering::Less) {
                PruneResult::Exclude
            } else if min.is_some_and(|lo| cmp(lo, x) == Ordering::Greater) {
                PruneResult::AllMatch
            } else {
                PruneResult::MayMatch
            }
        }),
        Predicate::GtEq(v) => eval_single(v, extract_value, is_nan, PruneResult::Exclude, |x| {
            if max.is_some_and(|hi| cmp(x, hi) == Ordering::Greater) {
                PruneResult::Exclude
            } else if min.is_some_and(|lo| cmp(lo, x) != Ordering::Less) {
                PruneResult::AllMatch
            } else {
                PruneResult::MayMatch
            }
        }),
        Predicate::Between { low, high } => {
            eval_between(min, max, *low, *high, extract_value, is_nan, cmp)
        }
        Predicate::In(values) => eval_in(
            min,
            max,
            bounds_can_prove_singleton,
            values,
            extract_value,
            is_nan,
            cmp,
        ),
        Predicate::IsNull | Predicate::IsNotNull => PruneResult::MayMatch,
    }
}

fn eval_single<'a, T: Copy>(
    value: &Value<'a>,
    extract_value: &impl Fn(Value<'a>) -> Option<T>,
    is_nan: &impl Fn(T) -> bool,
    on_nan: PruneResult,
    eval: impl FnOnce(T) -> PruneResult,
) -> PruneResult {
    let Some(x) = extract_value(*value) else {
        return PruneResult::MayMatch;
    };
    if is_nan(x) {
        return on_nan;
    }
    eval(x)
}

fn eval_between<'a, T: Copy>(
    min: Option<T>,
    max: Option<T>,
    low: Value<'a>,
    high: Value<'a>,
    extract_value: &impl Fn(Value<'a>) -> Option<T>,
    is_nan: &impl Fn(T) -> bool,
    cmp: &impl Fn(T, T) -> Ordering,
) -> PruneResult {
    let (Some(lo_target), Some(hi_target)) = (extract_value(low), extract_value(high)) else {
        return PruneResult::MayMatch;
    };
    if is_nan(lo_target) || is_nan(hi_target) || cmp(lo_target, hi_target) == Ordering::Greater {
        return PruneResult::Exclude;
    }
    if min.is_some_and(|lo| cmp(hi_target, lo) == Ordering::Less)
        || max.is_some_and(|hi| cmp(lo_target, hi) == Ordering::Greater)
    {
        PruneResult::Exclude
    } else if min.is_some_and(|lo| cmp(lo, lo_target) != Ordering::Less)
        && max.is_some_and(|hi| cmp(hi, hi_target) != Ordering::Greater)
    {
        PruneResult::AllMatch
    } else {
        PruneResult::MayMatch
    }
}

fn eval_in<'a, T: Copy>(
    min: Option<T>,
    max: Option<T>,
    bounds_can_prove_singleton: bool,
    values: &[Value<'a>],
    extract_value: &impl Fn(Value<'a>) -> Option<T>,
    is_nan: &impl Fn(T) -> bool,
    cmp: &impl Fn(T, T) -> Ordering,
) -> PruneResult {
    if values.is_empty() {
        return PruneResult::Exclude;
    }
    let mut all_excluded = true;
    for &v in values {
        let Some(x) = extract_value(v) else {
            return PruneResult::MayMatch;
        };
        if is_nan(x) {
            continue;
        }
        match eval_eq(min, max, bounds_can_prove_singleton, x, cmp) {
            PruneResult::AllMatch => return PruneResult::AllMatch,
            PruneResult::Exclude => {}
            PruneResult::MayMatch => all_excluded = false,
        }
    }
    if all_excluded {
        PruneResult::Exclude
    } else {
        PruneResult::MayMatch
    }
}

fn eval_eq<T: Copy>(
    min: Option<T>,
    max: Option<T>,
    bounds_can_prove_singleton: bool,
    x: T,
    cmp: &impl Fn(T, T) -> Ordering,
) -> PruneResult {
    if min.is_some_and(|lo| cmp(x, lo) == Ordering::Less)
        || max.is_some_and(|hi| cmp(x, hi) == Ordering::Greater)
    {
        return PruneResult::Exclude;
    }
    if bounds_can_prove_singleton
        && let (Some(lo), Some(hi)) = (min, max)
        && cmp(lo, x) == Ordering::Equal
        && cmp(hi, x) == Ordering::Equal
    {
        return PruneResult::AllMatch;
    }
    PruneResult::MayMatch
}

// ---------------------------------------------------------------------------------------
// Floating-point pruning (IEEE 754 / SQL semantics, TypeDefined & IEEE754Total orders).

trait FloatBound: Copy {
    fn decode_bound(bytes: &[u8]) -> Option<Self>;
    fn extract_value(value: Value<'_>) -> Option<Self>;
    fn is_nan(self) -> bool;
    fn is_sign_negative(self) -> bool;
    fn total_cmp(self, other: Self) -> Ordering;
    fn partial_cmp(self, other: Self) -> Option<Ordering>;
}

macro_rules! impl_std_float_bound {
    ($ty:ty, $variant:ident) => {
        impl FloatBound for $ty {
            #[inline]
            fn decode_bound(bytes: &[u8]) -> Option<Self> {
                decode_le(bytes, Self::from_le_bytes)
            }

            #[inline]
            fn extract_value(value: Value<'_>) -> Option<Self> {
                match value {
                    Value::$variant(f) => Some(f),
                    _ => None,
                }
            }

            #[inline]
            fn is_nan(self) -> bool {
                self.is_nan()
            }

            #[inline]
            fn is_sign_negative(self) -> bool {
                self.is_sign_negative()
            }

            #[inline]
            fn total_cmp(self, other: Self) -> Ordering {
                Self::total_cmp(&self, &other)
            }

            #[inline]
            fn partial_cmp(self, other: Self) -> Option<Ordering> {
                PartialOrd::partial_cmp(&self, &other)
            }
        }
    };
}

impl_std_float_bound!(f32, Float);
impl_std_float_bound!(f64, Double);

#[derive(Debug, Clone, Copy)]
struct Float16(u16);

impl FloatBound for Float16 {
    #[inline]
    fn decode_bound(bytes: &[u8]) -> Option<Self> {
        decode_le(bytes, u16::from_le_bytes).map(Self)
    }

    #[inline]
    fn extract_value(value: Value<'_>) -> Option<Self> {
        match value {
            Value::FixedLenByteArray(b) => decode_le(b, u16::from_le_bytes).map(Self),
            _ => None,
        }
    }

    #[inline]
    fn is_nan(self) -> bool {
        f16_is_nan(self.0)
    }

    #[inline]
    fn is_sign_negative(self) -> bool {
        (self.0 & 0x8000) != 0
    }

    #[inline]
    fn total_cmp(self, other: Self) -> Ordering {
        f16_total_cmp(self.0, other.0)
    }

    #[inline]
    fn partial_cmp(self, other: Self) -> Option<Ordering> {
        f16_partial_cmp(self.0, other.0)
    }
}

fn prune_float<F: FloatBound>(
    unit: &UnitStats<'_>,
    non_null_count: Option<u64>,
    bounds_can_prove_singleton: bool,
    is_ieee_total_order: bool,
    predicate: &Predicate<'_>,
) -> PruneResult {
    let Ok(min_raw) = decode_opt_bound(unit.min_bytes, F::decode_bound) else {
        return PruneResult::MayMatch;
    };
    let Ok(max_raw) = decode_opt_bound(unit.max_bytes, F::decode_bound) else {
        return PruneResult::MayMatch;
    };

    if is_ieee_total_order
        && let (Some(lo), Some(hi)) = (min_raw, max_raw)
        && lo.total_cmp(hi) == Ordering::Greater
    {
        return PruneResult::MayMatch;
    }

    let min_is_nan = min_raw.is_some_and(F::is_nan);
    let max_is_nan = max_raw.is_some_and(F::is_nan);

    // Contradictory metadata: nan_count == 0 yet a bound is NaN.
    if unit.nan_count == Some(0) && (min_is_nan || max_is_nan) {
        return PruneResult::MayMatch;
    }

    // Under IEEE 754 totalOrder, `-NaN` is below all finite values and `+NaN` is above
    // them. Fail closed on mixed NaN/non-NaN bounds or NaN bounds that contradict
    // `nan_count`.
    if is_ieee_total_order && (min_is_nan || max_is_nan) {
        if min_is_nan != max_is_nan {
            return PruneResult::MayMatch;
        }
        if unit
            .nan_count
            .zip(non_null_count)
            .is_some_and(|(nans, nn)| nans != nn)
        {
            return PruneResult::MayMatch;
        }
    }

    // If every non-null value is guaranteed NaN, SQL semantics fix the outcome immediately
    // (once predicate literals are validated). Under `Ieee754Total`, opposite-sign NaN
    // bounds `[-NaN, +NaN]` span all finite values too, so only same-sign NaN bounds
    // prove all-NaN without `nan_count`.
    let all_nans_by_count = unit
        .nan_count
        .is_some_and(|nans| non_null_count.is_some_and(|nn| nn > 0 && nans == nn));
    let same_sign_nan_bounds = match (min_raw, max_raw) {
        (Some(lo), Some(hi)) => {
            lo.is_nan() && hi.is_nan() && lo.is_sign_negative() == hi.is_sign_negative()
        }
        _ => false,
    };
    let all_nans_by_total_bounds = is_ieee_total_order && same_sign_nan_bounds;
    if all_nans_by_count || all_nans_by_total_bounds {
        if !predicate_all_values(predicate, |v| F::extract_value(v).is_some()) {
            return PruneResult::MayMatch;
        }
        return match predicate {
            Predicate::NotEq(_) => PruneResult::AllMatch,
            _ => PruneResult::Exclude,
        };
    }

    let has_no_nans = unit.nan_count == Some(0);

    // If either bound is NaN, drop both bounds: under `TypeDefined` order a NaN bound
    // proves the writer's min/max tracker did not follow spec NaN rules, so the finite
    // sibling bound cannot be trusted to exclude finite values either.
    let (lo, hi) = if min_is_nan || max_is_nan {
        (None, None)
    } else {
        (min_raw, max_raw)
    };

    if let (Some(a), Some(b)) = (lo, hi)
        && a.partial_cmp(b) == Some(Ordering::Greater)
    {
        return PruneResult::MayMatch;
    }

    // Evaluate predicate on non-NaN values, then account for possible NaNs.
    let cmp_non_nan = |a: F, b: F| {
        debug_assert!(!a.is_nan() && !b.is_nan());
        a.partial_cmp(b).unwrap_or(Ordering::Equal)
    };

    let non_nan_result = eval_interval_predicate(
        lo,
        hi,
        bounds_can_prove_singleton,
        predicate,
        &F::extract_value,
        &F::is_nan,
        &cmp_non_nan,
    );

    if has_no_nans {
        return non_nan_result;
    }

    // NaNs may exist: `NotEq` is true for NaN (so `AllMatch` holds, `Exclude` downgrades);
    // all other value predicates are false for NaN (so `Exclude` holds, `AllMatch` downgrades).
    match predicate {
        Predicate::NotEq(_) => match non_nan_result {
            PruneResult::AllMatch => PruneResult::AllMatch,
            PruneResult::Exclude | PruneResult::MayMatch => PruneResult::MayMatch,
        },
        _ => match non_nan_result {
            PruneResult::Exclude => PruneResult::Exclude,
            PruneResult::AllMatch | PruneResult::MayMatch => PruneResult::MayMatch,
        },
    }
}

// ---------------------------------------------------------------------------------------
// Physical value comparison helpers (Float16, INT96, signed big-endian DECIMAL).

/// Returns `true` if IEEE 754 binary16 `bits` is NaN.
#[inline]
const fn f16_is_nan(bits: u16) -> bool {
    (bits & 0x7C00) == 0x7C00 && (bits & 0x03FF) != 0
}

/// Returns `true` if IEEE 754 binary16 `bits` is `+0.0` or `-0.0`.
#[inline]
const fn f16_is_zero(bits: u16) -> bool {
    bits.trailing_zeros() >= 15
}

/// Maps IEEE 754 binary16 `bits` to a signed integer key whose order matches IEEE 754
/// `totalOrder` (matching `f32::total_cmp` / `f64::total_cmp`).
#[inline]
const fn f16_total_order_key(bits: u16) -> i16 {
    let mut signed = bits.cast_signed();
    signed ^= ((signed >> 15).cast_unsigned() >> 1).cast_signed();
    signed
}

/// Compares two IEEE 754 binary16 bit patterns under IEEE 754 `totalOrder`.
#[inline]
fn f16_total_cmp(a: u16, b: u16) -> Ordering {
    f16_total_order_key(a).cmp(&f16_total_order_key(b))
}

/// Compares two IEEE 754 binary16 bit patterns under IEEE 754 / SQL partial order
/// (`-0.0 == +0.0`, `NaN` is unordered).
#[inline]
fn f16_partial_cmp(a: u16, b: u16) -> Option<Ordering> {
    if f16_is_nan(a) || f16_is_nan(b) {
        return None;
    }
    if f16_is_zero(a) && f16_is_zero(b) {
        return Some(Ordering::Equal);
    }
    Some(f16_total_cmp(a, b))
}

/// Compares two `INT96` timestamps in chronological order: signed 32-bit LE Julian day
/// at bytes `8..12`, then signed 64-bit LE nanoseconds-in-day at bytes `0..8`.
#[inline]
fn cmp_int96_timestamp(a: &[u8; 12], b: &[u8; 12]) -> Ordering {
    let a_days = i32::from_le_bytes([a[8], a[9], a[10], a[11]]);
    let b_days = i32::from_le_bytes([b[8], b[9], b[10], b[11]]);
    a_days.cmp(&b_days).then_with(|| {
        let a_nanos = i64::from_le_bytes([a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]]);
        let b_nanos = i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        a_nanos.cmp(&b_nanos)
    })
}

/// Compares two non-empty big-endian two's-complement signed `DECIMAL` byte slices of
/// possibly different lengths, with zero allocations.
///
/// Returns `None` if either slice is empty.
#[inline]
fn cmp_signed_be_decimal(a: &[u8], b: &[u8]) -> Option<Ordering> {
    let &a_first = a.first()?;
    let &b_first = b.first()?;
    let a_neg = (a_first & 0x80) != 0;
    let b_neg = (b_first & 0x80) != 0;
    if a_neg != b_neg {
        return Some(if a_neg {
            Ordering::Less
        } else {
            Ordering::Greater
        });
    }

    let pad = if a_neg { 0xFF_u8 } else { 0x00_u8 };
    let max_len = a.len().max(b.len());
    let a_pad = max_len - a.len();
    let b_pad = max_len - b.len();

    for i in 0..max_len {
        let a_byte = if i < a_pad { pad } else { a[i - a_pad] };
        let b_byte = if i < b_pad { pad } else { b[i - b_pad] };
        if a_byte != b_byte {
            return Some(a_byte.cmp(&b_byte));
        }
    }
    Some(Ordering::Equal)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prune_i32_bounds(
        min: Option<&[u8]>,
        max: Option<&[u8]>,
        exact: bool,
        predicate: &Predicate<'_>,
    ) -> PruneResult {
        prune_ordered(
            min,
            max,
            exact,
            predicate,
            |b| decode_le(b, i32::from_le_bytes),
            |v| match v {
                Value::Int32(n) => Some(n),
                _ => None,
            },
            |a, b| a.cmp(&b),
        )
    }

    fn float_unit<'a>(
        row_count: u64,
        nan_count: Option<u64>,
        min_bytes: Option<&'a [u8]>,
        max_bytes: Option<&'a [u8]>,
        order: ValueOrder,
    ) -> UnitStats<'a> {
        UnitStats {
            row_count,
            is_all_null: false,
            null_count: Some(0),
            nan_count,
            min_bytes,
            max_bytes,
            min_is_exact: Some(true),
            max_is_exact: Some(true),
            order: Some(order),
        }
    }

    #[test]
    fn f16_ordering_matches_ieee754() {
        let neg_nan: u16 = 0xFE00;
        let neg_inf: u16 = 0xFC00;
        let neg_one: u16 = 0xBC00;
        let neg_zero: u16 = 0x8000;
        let pos_zero: u16 = 0x0000;
        let pos_one: u16 = 0x3C00;
        let pos_inf: u16 = 0x7C00;
        let pos_nan: u16 = 0x7E00;

        let total = [
            neg_nan, neg_inf, neg_one, neg_zero, pos_zero, pos_one, pos_inf, pos_nan,
        ];
        for i in 0..total.len() {
            for j in 0..total.len() {
                assert_eq!(f16_total_cmp(total[i], total[j]), i.cmp(&j));
            }
        }

        assert_eq!(f16_partial_cmp(neg_zero, pos_zero), Some(Ordering::Equal));
        assert_eq!(f16_partial_cmp(neg_one, pos_zero), Some(Ordering::Less));
        assert_eq!(f16_partial_cmp(pos_one, neg_zero), Some(Ordering::Greater));
        assert_eq!(f16_partial_cmp(neg_nan, pos_zero), None);
        assert_eq!(f16_partial_cmp(pos_zero, pos_nan), None);
        assert_eq!(f16_partial_cmp(neg_nan, pos_nan), None);
    }

    #[test]
    fn signed_be_decimal_comparison_handles_varying_widths() {
        assert_eq!(
            cmp_signed_be_decimal(&[0xFF], &[0xFF, 0xFF]),
            Some(Ordering::Equal)
        );
        assert_eq!(
            cmp_signed_be_decimal(&[0x00, 0x05], &[0x05]),
            Some(Ordering::Equal)
        );
        assert_eq!(
            cmp_signed_be_decimal(&[0xFF], &[0x00]),
            Some(Ordering::Less)
        );
        assert_eq!(
            cmp_signed_be_decimal(&[0x80], &[0xFF, 0x7F]),
            Some(Ordering::Greater) // -128 > -129
        );
        assert_eq!(
            cmp_signed_be_decimal(&[0x00, 0x80], &[0x7F]),
            Some(Ordering::Greater) // +128 > +127
        );
        assert_eq!(cmp_signed_be_decimal(&[], &[0x00]), None);
    }

    #[test]
    fn page_selection_accessors_and_reuse() {
        let mut sel = PageSelection::new();
        assert_eq!(sel.page_count(), 0);
        assert!(sel.all_kept());
        assert!(sel.all_excluded());
        assert!(sel.all_match());

        sel.push(PruneResult::AllMatch);
        sel.push(PruneResult::MayMatch);
        assert_eq!(sel.page_count(), 2);
        assert_eq!(sel.excluded_count(), 0);
        assert!(sel.all_kept());
        assert!(!sel.all_excluded());
        assert!(!sel.all_match());

        sel.clear();
        sel.push(PruneResult::Exclude);
        sel.push(PruneResult::Exclude);
        assert_eq!(sel.page_count(), 2);
        assert_eq!(sel.excluded_count(), 2);
        assert!(!sel.all_kept());
        assert!(sel.all_excluded());
        assert!(!sel.all_match());

        sel.clear();
        sel.push(PruneResult::AllMatch);
        assert_eq!(sel.page_count(), 1);
        assert!(sel.all_kept());
        assert!(!sel.all_excluded());
        assert!(sel.all_match());
    }

    #[test]
    fn inverted_and_wrong_width_bounds_return_may_match() {
        // Inverted i32 bounds: min = 10, max = 5.
        let min_10 = 10_i32.to_le_bytes();
        let max_5 = 5_i32.to_le_bytes();
        assert_eq!(
            prune_i32_bounds(
                Some(&min_10),
                Some(&max_5),
                true,
                &Predicate::Eq(Value::Int32(0)),
            ),
            PruneResult::MayMatch
        );

        // Wrong-width i32 bound (3 bytes instead of 4).
        let bad_width = [1_u8, 2, 3];
        assert_eq!(
            prune_i32_bounds(
                Some(&bad_width),
                Some(&min_10),
                true,
                &Predicate::Eq(Value::Int32(0)),
            ),
            PruneResult::MayMatch
        );

        // Non-0/1 boolean bound is malformed -> MayMatch.
        let bad_bool = [2_u8];
        let good_bool = [1_u8];
        assert_eq!(
            prune_ordered(
                Some(&bad_bool),
                Some(&good_bool),
                true,
                &Predicate::Eq(Value::Boolean(false)),
                |b| match b {
                    [0] => Some(false),
                    [1] => Some(true),
                    _ => None,
                },
                |v| match v {
                    Value::Boolean(b) => Some(b),
                    _ => None,
                },
                |a, b| a.cmp(&b),
            ),
            PruneResult::MayMatch
        );

        // Truncated (inexact) singleton bounds do not claim AllMatch for Eq or Exclude for NotEq.
        let ten = 10_i32.to_le_bytes();
        assert_eq!(
            prune_i32_bounds(
                Some(&ten),
                Some(&ten),
                false,
                &Predicate::Eq(Value::Int32(10)),
            ),
            PruneResult::MayMatch
        );
        assert_eq!(
            prune_i32_bounds(
                Some(&ten),
                Some(&ten),
                false,
                &Predicate::NotEq(Value::Int32(10)),
            ),
            PruneResult::MayMatch
        );
        // Out-of-range Eq is still safely Excluded even when bounds are inexact.
        assert_eq!(
            prune_i32_bounds(
                Some(&ten),
                Some(&ten),
                false,
                &Predicate::Eq(Value::Int32(9)),
            ),
            PruneResult::Exclude
        );
    }

    #[test]
    fn inverted_and_contradictory_float_bounds_return_may_match() {
        let pos_zero = 0.0_f32.to_le_bytes();
        let neg_zero = (-0.0_f32).to_le_bytes();
        let nan = f32::NAN.to_le_bytes();
        let one = 1.0_f32.to_le_bytes();

        // Inverted under IEEE 754 total order (+0.0 > -0.0 in total order).
        let inverted_total = float_unit(
            10,
            Some(0),
            Some(&pos_zero),
            Some(&neg_zero),
            ValueOrder::Float { ieee_total: true },
        );
        assert_eq!(
            prune_float::<f32>(
                &inverted_total,
                Some(10),
                true,
                true,
                &Predicate::Eq(Value::Float(5.0)),
            ),
            PruneResult::MayMatch
        );

        // Contradictory metadata: nan_count == 0 yet max is NaN.
        let contradictory = float_unit(
            10,
            Some(0),
            Some(&one),
            Some(&nan),
            ValueOrder::Float { ieee_total: false },
        );
        assert_eq!(
            prune_float::<f32>(
                &contradictory,
                Some(10),
                true,
                false,
                &Predicate::Eq(Value::Float(5.0)),
            ),
            PruneResult::MayMatch
        );
    }

    #[test]
    fn ieee_total_order_nan_bounds_fail_closed() {
        let neg_nan = (-f32::NAN).to_le_bytes();
        let pos_nan = f32::NAN.to_le_bytes();
        let one = 1.0_f32.to_le_bytes();
        let total = ValueOrder::Float { ieee_total: true };

        // Contradictory nan_count: min = -NaN, max = +NaN, nan_count = 2, non_null_count = 4.
        let partial_nans = float_unit(4, Some(2), Some(&neg_nan), Some(&pos_nan), total);
        assert_eq!(
            prune_float::<f32>(
                &partial_nans,
                Some(4),
                true,
                true,
                &Predicate::Eq(Value::Float(1.0)),
            ),
            PruneResult::MayMatch
        );
        assert_eq!(
            prune_float::<f32>(
                &partial_nans,
                Some(4),
                true,
                true,
                &Predicate::NotEq(Value::Float(1.0)),
            ),
            PruneResult::MayMatch
        );

        // Opposite-sign NaN bounds without nan_count span finite values -> MayMatch.
        let opposite_sign_no_count = float_unit(4, None, Some(&neg_nan), Some(&pos_nan), total);
        assert_eq!(
            prune_float::<f32>(
                &opposite_sign_no_count,
                Some(4),
                true,
                true,
                &Predicate::Eq(Value::Float(1.0)),
            ),
            PruneResult::MayMatch
        );

        // Mixed NaN / non-NaN bounds: min = -NaN, max = 1.0 -> MayMatch.
        let mixed = float_unit(4, None, Some(&neg_nan), Some(&one), total);
        assert_eq!(
            prune_float::<f32>(
                &mixed,
                Some(4),
                true,
                true,
                &Predicate::Eq(Value::Float(1.0)),
            ),
            PruneResult::MayMatch
        );
        assert_eq!(
            prune_float::<f32>(
                &mixed,
                Some(4),
                true,
                true,
                &Predicate::Gt(Value::Float(2.0)),
            ),
            PruneResult::MayMatch
        );
    }

    #[test]
    fn float16_all_nan_wrong_width_literal_returns_may_match() {
        let f16_nan = 0x7E00_u16.to_le_bytes();
        let all_nan_f16 = float_unit(
            4,
            Some(4),
            Some(&f16_nan),
            Some(&f16_nan),
            ValueOrder::Float16 { ieee_total: false },
        );
        assert_eq!(
            prune_float::<Float16>(
                &all_nan_f16,
                Some(4),
                true,
                false,
                &Predicate::Eq(Value::FixedLenByteArray(&[1, 2, 3])),
            ),
            PruneResult::MayMatch
        );
        assert_eq!(
            prune_float::<Float16>(
                &all_nan_f16,
                Some(4),
                true,
                false,
                &Predicate::NotEq(Value::FixedLenByteArray(&[1, 2, 3])),
            ),
            PruneResult::MayMatch
        );
    }

    #[test]
    fn type_defined_mixed_nan_and_finite_bound_fails_closed() {
        let one = 1.0_f32.to_le_bytes();
        let pos_nan = f32::NAN.to_le_bytes();
        let type_defined = ValueOrder::Float { ieee_total: false };

        // Buggy writer wrote min = 1.0, max = NaN on [1.0, NaN, -5.0]: must NOT trust
        // min = 1.0 to exclude -5.0.
        let min_finite_max_nan = float_unit(3, None, Some(&one), Some(&pos_nan), type_defined);
        assert_eq!(
            prune_float::<f32>(
                &min_finite_max_nan,
                Some(3),
                true,
                false,
                &Predicate::Eq(Value::Float(-5.0)),
            ),
            PruneResult::MayMatch
        );
        assert_eq!(
            prune_float::<f32>(
                &min_finite_max_nan,
                Some(3),
                true,
                false,
                &Predicate::Lt(Value::Float(1.0)),
            ),
            PruneResult::MayMatch
        );

        // Symmetric: min = NaN, max = 1.0 must NOT trust max = 1.0 to exclude 5.0.
        let min_nan_max_finite = float_unit(3, None, Some(&pos_nan), Some(&one), type_defined);
        assert_eq!(
            prune_float::<f32>(
                &min_nan_max_finite,
                Some(3),
                true,
                false,
                &Predicate::Gt(Value::Float(1.0)),
            ),
            PruneResult::MayMatch
        );
    }
}
