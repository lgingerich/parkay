//! Layer 2 pure Parquet wire-level value and level encodings.
//!
//! Nothing in this module knows about Arrow physical layouts (32-bit offsets, UTF-8
//! validation, decimal/INT96 conversions, dictionary buffers, nullable staging, or
//! per-page cursors), Parquet page headers, Thrift, metadata, or `ColumnReader`.
//! Submodules depend only on Layer 0 (`crate::errors::{RleError, DeltaError,
//! DeltaByteArrayError, AlpError}`) and Layer 1 (`crate::primitives`).

pub(crate) mod alp;
pub(crate) mod byte_stream_split;
pub(crate) mod delta_binary_packed;
pub(crate) mod delta_byte_array;
pub(crate) mod delta_length_byte_array;
#[cfg(feature = "frse")]
pub(crate) mod frse_codec;
pub(crate) mod plain;
pub(crate) mod rle;

use std::cmp::Ordering;
use std::num::NonZeroU32;

use thiserror::Error;

use crate::encoding::delta_binary_packed::DeltaDecoder;
use crate::errors::{DeltaByteArrayError, DeltaError};

/// Lengths decoded onto the stack at a time: 512 B for one stream, 1 KiB for a prefix +
/// suffix pair, matching `DELTA_BINARY_PACKED` miniblock size (128) while keeping stack
/// zero-init minimal and hot in L1D.
pub(crate) const LENGTH_BLOCK_COUNT: usize = 128;

/// The byte width of one fixed-width value, stored or written: 4 for `INT32` and `FLOAT`,
/// 8 for `INT64` and `DOUBLE`, 12 for a stored `INT96`, the column's `type_length` for
/// `FIXED_LEN_BYTE_ARRAY`, and 8, 16, or 32 for a converted value.
///
/// Never zero, so a run of values always advances through its bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ValueWidth(NonZeroU32);

impl ValueWidth {
    /// The width of `bytes` bytes, or `None` for zero.
    pub(crate) const fn new(bytes: u32) -> Option<Self> {
        match NonZeroU32::new(bytes) {
            Some(bytes) => Some(Self(bytes)),
            None => None,
        }
    }

    /// Width in bytes as a `u32`.
    pub(crate) const fn bytes(self) -> u32 {
        self.0.get()
    }

    /// Width in bytes as a `usize`, for slice indexing.
    pub(crate) const fn bytes_usize(self) -> usize {
        self.0.get() as usize
    }
}

/// The width of 8-bit integers (`INT8`, `UINT8`) once narrowed from `INT32`.
pub(crate) const WIDTH_ONE: ValueWidth = ValueWidth(NonZeroU32::MIN);
/// The width of `FLOAT16` and of 16-bit integers (`INT16`, `UINT16`) once narrowed from `INT32`.
pub(crate) const WIDTH_TWO: ValueWidth = ValueWidth(NonZeroU32::MIN.saturating_add(1));
/// The width of `INT32` and `FLOAT` values.
pub(crate) const WIDTH_FOUR: ValueWidth = ValueWidth(NonZeroU32::MIN.saturating_add(3));
/// The width of `INT64` and `DOUBLE` values, and of `INT96` timestamps once converted.
pub(crate) const WIDTH_EIGHT: ValueWidth = ValueWidth(NonZeroU32::MIN.saturating_add(7));
/// The width of a stored `INT96` value.
pub(crate) const WIDTH_TWELVE: ValueWidth = ValueWidth(NonZeroU32::MIN.saturating_add(11));
/// The width of a decimal converted to Arrow's `Decimal128`.
pub(crate) const WIDTH_SIXTEEN: ValueWidth = ValueWidth(NonZeroU32::MIN.saturating_add(15));
/// The width of a decimal converted to Arrow's `Decimal256`.
pub(crate) const WIDTH_THIRTY_TWO: ValueWidth = ValueWidth(NonZeroU32::MIN.saturating_add(31));

const _: () = assert!(WIDTH_ONE.bytes() == 1);
const _: () = assert!(WIDTH_TWO.bytes() == 2);
const _: () = assert!(WIDTH_FOUR.bytes() == 4);
const _: () = assert!(WIDTH_EIGHT.bytes() == 8);
const _: () = assert!(WIDTH_TWELVE.bytes() == 12);
const _: () = assert!(WIDTH_SIXTEEN.bytes() == 16);
const _: () = assert!(WIDTH_THIRTY_TWO.bytes() == 32);

/// Scalar comparison operator for compressed-domain encoding pushdown (`ALP`,
/// `DELTA_BINARY_PACKED`, `BYTE_STREAM_SPLIT`).
#[derive(Debug, Clone, Copy)]
pub(crate) enum ScalarCompareOp<T> {
    Eq(T),
    NotEq(T),
    Lt(T),
    LtEq(T),
    Gt(T),
    GtEq(T),
    Between { low: T, high: T },
}

impl<T: Copy + PartialOrd> ScalarCompareOp<T> {
    /// Evaluates this comparison operator against `value`.
    #[inline]
    pub(crate) fn eval(self, value: T) -> bool {
        match self {
            Self::Eq(lit) => value == lit,
            Self::NotEq(lit) => value != lit,
            Self::Lt(lit) => value < lit,
            Self::LtEq(lit) => value <= lit,
            Self::Gt(lit) => value > lit,
            Self::GtEq(lit) => value >= lit,
            Self::Between { low, high } => value >= low && value <= high,
        }
    }
}

impl<T: Copy> ScalarCompareOp<T> {
    /// Evaluates this comparison operator against `value` using total ordering `cmp`.
    #[inline]
    pub(crate) fn eval_by(self, value: T, cmp: impl Fn(T, T) -> Ordering) -> bool {
        match self {
            Self::Eq(lit) => cmp(value, lit) == Ordering::Equal,
            Self::NotEq(lit) => cmp(value, lit) != Ordering::Equal,
            Self::Lt(lit) => cmp(value, lit) == Ordering::Less,
            Self::LtEq(lit) => cmp(value, lit) != Ordering::Greater,
            Self::Gt(lit) => cmp(value, lit) == Ordering::Greater,
            Self::GtEq(lit) => cmp(value, lit) != Ordering::Less,
            Self::Between { low, high } => {
                cmp(value, low) != Ordering::Less && cmp(value, high) != Ordering::Greater
            }
        }
    }

    /// Maps this comparison operator's literal(s) through `map`.
    #[inline]
    pub(crate) fn map<U>(self, mut map: impl FnMut(T) -> U) -> ScalarCompareOp<U> {
        match self {
            Self::Eq(v) => ScalarCompareOp::Eq(map(v)),
            Self::NotEq(v) => ScalarCompareOp::NotEq(map(v)),
            Self::Lt(v) => ScalarCompareOp::Lt(map(v)),
            Self::LtEq(v) => ScalarCompareOp::LtEq(map(v)),
            Self::Gt(v) => ScalarCompareOp::Gt(map(v)),
            Self::GtEq(v) => ScalarCompareOp::GtEq(map(v)),
            Self::Between { low, high } => ScalarCompareOp::Between {
                low: map(low),
                high: map(high),
            },
        }
    }
}

/// Typed non-`In` numeric comparison operator shared across Layer 2 (`BYTE_STREAM_SPLIT`)
/// and Layer 3 (`PreparedPredicate::as_numeric_compare_op`, `resolve_non_dictionary_filter`).
#[derive(Debug, Clone, Copy)]
pub(crate) enum NumericCompareOp {
    Int32(ScalarCompareOp<i32>),
    UInt32(ScalarCompareOp<u32>),
    Int64(ScalarCompareOp<i64>),
    UInt64(ScalarCompareOp<u64>),
    Float(ScalarCompareOp<f32>),
    Double(ScalarCompareOp<f64>),
    FloatTotal(ScalarCompareOp<f32>),
    DoubleTotal(ScalarCompareOp<f64>),
}

/// The PLAIN `BYTE_ARRAY` input ended inside a 4-byte length prefix or before a value
/// held as many bytes as its length prefix declared.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("the PLAIN byte arrays end inside a value")]
pub(crate) struct ByteArrayTruncated;

/// Error from decoding or skipping a `DELTA_LENGTH_BYTE_ARRAY` or `DELTA_BYTE_ARRAY`
/// values section: either a malformed `DELTA_BINARY_PACKED` length stream or invalid
/// length/value bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DeltaValuesError {
    /// A `DELTA_BINARY_PACKED` length stream error.
    Delta(DeltaError),
    /// A delta byte-array length or truncation error.
    ByteArray(DeltaByteArrayError),
}

impl From<DeltaError> for DeltaValuesError {
    fn from(error: DeltaError) -> Self {
        Self::Delta(error)
    }
}

impl From<DeltaByteArrayError> for DeltaValuesError {
    fn from(error: DeltaByteArrayError) -> Self {
        Self::ByteArray(error)
    }
}

/// The lengths of `block`, OR-ed together, whose sign is set when any is negative, and
/// their sum, each taken as unsigned.
#[inline]
pub(crate) fn sum_lengths(block: &[[u8; 4]]) -> (i32, u64) {
    let mut sign_bits = 0_i32;
    let mut size = 0_u64;
    for slot in block {
        let length = i32::from_le_bytes(*slot);
        sign_bits |= length;
        size += u64::from(length.cast_unsigned());
    }
    (sign_bits, size)
}

/// The error for the first negative length of `block`, which [`sum_lengths`] found has
/// one.
#[cold]
fn first_negative_length(block: &[[u8; 4]]) -> DeltaByteArrayError {
    let length = block
        .iter()
        .map(|slot| i32::from_le_bytes(*slot))
        .find(|&length| length < 0)
        .unwrap_or(i32::MIN);
    DeltaByteArrayError::NegativeLength { length }
}

/// Decodes and sums the next `count` non-negative 32-bit lengths from `lengths` in
/// `stream`, returning [`DeltaByteArrayError::Truncated`] if the running sum exceeds
/// `max_sum` (when `Some`).
fn sum_delta_lengths(
    lengths: &mut DeltaDecoder,
    stream: &[u8],
    count: u32,
    max_sum: Option<u64>,
) -> Result<u64, DeltaValuesError> {
    let mut block_buf = [[0_u8; 4]; LENGTH_BLOCK_COUNT];
    let mut total = 0_u64;
    let mut count_left = count as usize;
    // Bounded: every pass takes `block_count >= 1` off `count_left`.
    while count_left > 0 {
        let block_count = count_left.min(LENGTH_BLOCK_COUNT);
        let block = &mut block_buf[..block_count];
        lengths.decode(stream, block.as_flattened_mut())?;
        let (sign_bits, block_size) = sum_lengths(block);
        if sign_bits < 0 {
            return Err(first_negative_length(block).into());
        }
        // At most `u32::MAX` lengths of at most `i32::MAX`: below `u64::MAX`.
        total += block_size;
        if let Some(limit) = max_sum
            && total > limit
        {
            return Err(DeltaByteArrayError::Truncated.into());
        }
        count_left -= block_count;
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoding::delta_binary_packed::DeltaValueType;
    use crate::encoding::delta_binary_packed::test_support::encode_i32_stream;

    #[test]
    fn sum_delta_lengths_spans_blocks_and_checks_bounds() {
        let lengths: Vec<i32> = (0..600_i32).map(|i| (i % 17) + 1).collect();
        let expected: u64 = lengths.iter().map(|&n| u64::try_from(n).unwrap()).sum();
        let stream = encode_i32_stream(&lengths);

        let mut unbounded = DeltaDecoder::new(&stream, DeltaValueType::Int32).unwrap();
        assert_eq!(
            sum_delta_lengths(&mut unbounded, &stream, 600, None),
            Ok(expected)
        );
        assert_eq!(unbounded.value_count_left(), 0);

        let mut exact_limit = DeltaDecoder::new(&stream, DeltaValueType::Int32).unwrap();
        assert_eq!(
            sum_delta_lengths(&mut exact_limit, &stream, 600, Some(expected)),
            Ok(expected)
        );

        let mut short_limit = DeltaDecoder::new(&stream, DeltaValueType::Int32).unwrap();
        assert_eq!(
            sum_delta_lengths(&mut short_limit, &stream, 600, Some(expected - 1)),
            Err(DeltaValuesError::ByteArray(DeltaByteArrayError::Truncated))
        );

        let neg_stream = encode_i32_stream(&[3, 4, -2, 1]);
        let mut neg_decoder = DeltaDecoder::new(&neg_stream, DeltaValueType::Int32).unwrap();
        assert_eq!(
            sum_delta_lengths(&mut neg_decoder, &neg_stream, 4, None),
            Err(DeltaValuesError::ByteArray(
                DeltaByteArrayError::NegativeLength { length: -2 }
            ))
        );
    }
}
