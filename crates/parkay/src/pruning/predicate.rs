//! Closed single-column predicate vocabulary and three-valued pruning outcome.

use crate::types::PhysicalType;

/// A typed literal value in a single-column pruning [`Predicate`].
///
/// Values borrow variable-length byte payloads from the caller so predicate construction
/// and evaluation allocate nothing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Value<'a> {
    /// A `BOOLEAN` literal.
    Boolean(bool),
    /// An `INT32` literal (signed or unsigned bit pattern; interpretation follows the
    /// column's logical type).
    Int32(i32),
    /// An `INT64` literal (signed or unsigned bit pattern; interpretation follows the
    /// column's logical type).
    Int64(i64),
    /// A 32-bit IEEE 754 `FLOAT` literal.
    Float(f32),
    /// A 64-bit IEEE 754 `DOUBLE` literal.
    Double(f64),
    /// A variable-length `BYTE_ARRAY` literal (UTF-8 strings, binary, or byte-array
    /// decimals in big-endian two's complement).
    ByteArray(&'a [u8]),
    /// A `FIXED_LEN_BYTE_ARRAY` literal (raw bytes, `FLOAT16` little-endian 2 bytes,
    /// UUID, or fixed-width decimals in big-endian two's complement).
    FixedLenByteArray(&'a [u8]),
    /// A legacy 12-byte `INT96` timestamp literal (8-byte LE nanoseconds followed by
    /// 4-byte LE Julian day).
    Int96([u8; 12]),
}

impl Value<'_> {
    /// The Parquet [`PhysicalType`] this literal corresponds to.
    #[must_use]
    pub const fn physical_type(&self) -> PhysicalType {
        match self {
            Self::Boolean(_) => PhysicalType::Boolean,
            Self::Int32(_) => PhysicalType::Int32,
            Self::Int64(_) => PhysicalType::Int64,
            Self::Float(_) => PhysicalType::Float,
            Self::Double(_) => PhysicalType::Double,
            Self::ByteArray(_) => PhysicalType::ByteArray,
            Self::FixedLenByteArray(_) => PhysicalType::FixedLenByteArray,
            Self::Int96(_) => PhysicalType::Int96,
        }
    }
}

impl From<bool> for Value<'_> {
    #[inline]
    fn from(value: bool) -> Self {
        Self::Boolean(value)
    }
}

impl From<i8> for Value<'_> {
    #[inline]
    fn from(value: i8) -> Self {
        Self::Int32(i32::from(value))
    }
}

impl From<i16> for Value<'_> {
    #[inline]
    fn from(value: i16) -> Self {
        Self::Int32(i32::from(value))
    }
}

impl From<u8> for Value<'_> {
    #[inline]
    fn from(value: u8) -> Self {
        Self::Int32(i32::from(value))
    }
}

impl From<u16> for Value<'_> {
    #[inline]
    fn from(value: u16) -> Self {
        Self::Int32(i32::from(value))
    }
}

impl From<i32> for Value<'_> {
    #[inline]
    fn from(value: i32) -> Self {
        Self::Int32(value)
    }
}

impl From<u32> for Value<'_> {
    #[inline]
    fn from(value: u32) -> Self {
        Self::Int32(value.cast_signed())
    }
}

impl From<i64> for Value<'_> {
    #[inline]
    fn from(value: i64) -> Self {
        Self::Int64(value)
    }
}

impl From<u64> for Value<'_> {
    #[inline]
    fn from(value: u64) -> Self {
        Self::Int64(value.cast_signed())
    }
}

impl From<f32> for Value<'_> {
    #[inline]
    fn from(value: f32) -> Self {
        Self::Float(value)
    }
}

impl From<f64> for Value<'_> {
    #[inline]
    fn from(value: f64) -> Self {
        Self::Double(value)
    }
}

impl<'a> From<&'a [u8]> for Value<'a> {
    #[inline]
    fn from(value: &'a [u8]) -> Self {
        Self::ByteArray(value)
    }
}

impl<'a> From<&'a str> for Value<'a> {
    #[inline]
    fn from(value: &'a str) -> Self {
        Self::ByteArray(value.as_bytes())
    }
}

impl From<[u8; 12]> for Value<'_> {
    #[inline]
    fn from(value: [u8; 12]) -> Self {
        Self::Int96(value)
    }
}

/// A single-column filter predicate evaluated against row-group statistics, page indexes,
/// or Bloom filters.
///
/// Floating-point comparisons follow IEEE 754 / SQL semantics: `-0.0 == +0.0`, and `NaN`
/// evaluates to false for [`Eq`](Self::Eq), [`Lt`](Self::Lt), [`LtEq`](Self::LtEq),
/// [`Gt`](Self::Gt), [`GtEq`](Self::GtEq), [`Between`](Self::Between), and
/// [`In`](Self::In), and to true for [`NotEq`](Self::NotEq). Null values never match any
/// value comparison and match only [`IsNull`](Self::IsNull).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Predicate<'a> {
    /// Column value equals the literal (`col = value`).
    Eq(Value<'a>),
    /// Column value does not equal the literal (`col != value`).
    NotEq(Value<'a>),
    /// Column value is strictly less than the literal (`col < value`).
    Lt(Value<'a>),
    /// Column value is less than or equal to the literal (`col <= value`).
    LtEq(Value<'a>),
    /// Column value is strictly greater than the literal (`col > value`).
    Gt(Value<'a>),
    /// Column value is greater than or equal to the literal (`col >= value`).
    GtEq(Value<'a>),
    /// Column value lies in the closed interval `[low, high]` (`low <= col <= high`).
    Between {
        /// Inclusive lower bound.
        low: Value<'a>,
        /// Inclusive upper bound.
        high: Value<'a>,
    },
    /// Column value equals at least one literal in the slice (`col IN (...)`).
    In(&'a [Value<'a>]),
    /// Column value is null (`col IS NULL`).
    IsNull,
    /// Column value is not null (`col IS NOT NULL`).
    IsNotNull,
    /// Byte/string column starts with `prefix` (`LIKE 'prefix%'` / `ILIKE 'prefix%'`).
    StartsWith {
        /// Prefix bytes to match.
        prefix: &'a [u8],
        /// When `true`, compares ASCII letters (`A-Z` / `a-z`) case-insensitively.
        ignore_ascii_case: bool,
    },
    /// Byte/string column ends with `suffix` (`LIKE '%suffix'` / `ILIKE '%suffix'`).
    EndsWith {
        /// Suffix bytes to match.
        suffix: &'a [u8],
        /// When `true`, compares ASCII letters (`A-Z` / `a-z`) case-insensitively.
        ignore_ascii_case: bool,
    },
    /// Byte/string column contains `needle` (`LIKE '%needle%'` / `ILIKE '%needle%'`).
    Contains {
        /// Substring bytes to match.
        needle: &'a [u8],
        /// When `true`, compares ASCII letters (`A-Z` / `a-z`) case-insensitively.
        ignore_ascii_case: bool,
    },
    /// Byte/string column matches a SQL `LIKE` / `ILIKE` pattern (`%` matches 0+ bytes,
    /// `_` matches 1 UTF-8 character or 1 invalid byte, `\` escapes the next byte).
    Like {
        /// SQL `LIKE` pattern bytes.
        pattern: &'a [u8],
        /// When `true`, compares ASCII letters (`A-Z` / `a-z`) case-insensitively.
        ignore_ascii_case: bool,
    },
    /// Byte/string column equals the literal under ASCII case-insensitive comparison.
    EqIgnoreAsciiCase(&'a [u8]),
    /// Byte/string column does not equal the literal under ASCII case-insensitive
    /// comparison.
    NotEqIgnoreAsciiCase(&'a [u8]),
    /// Byte/string column equals at least one literal in the slice under ASCII
    /// case-insensitive comparison.
    InIgnoreAsciiCase(&'a [&'a [u8]]),
}

/// Three-valued outcome of pruning a row group or data page against a [`Predicate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PruneResult {
    /// Guaranteed zero rows in this unit match the predicate; safe to skip.
    Exclude,
    /// Guaranteed every row in this unit matches the predicate; safe to bypass row-level
    /// filtering for this predicate.
    AllMatch,
    /// Some rows may match and some may not (or statistics are missing/untrusted); must
    /// read and evaluate rows.
    MayMatch,
}

/// Returns `true` if `haystack` contains `needle` (optionally ASCII case-insensitive).
#[inline]
#[must_use]
pub fn bytes_contains(haystack: &[u8], needle: &[u8], ignore_ascii_case: bool) -> bool {
    if needle.is_empty() {
        return true;
    }
    if needle.len() > haystack.len() {
        return false;
    }
    let first = needle[0];
    let limit = haystack.len() - needle.len();
    if ignore_ascii_case {
        let mut i = 0;
        while i <= limit {
            if haystack[i].eq_ignore_ascii_case(&first)
                && haystack[i..i + needle.len()].eq_ignore_ascii_case(needle)
            {
                return true;
            }
            i += 1;
        }
    } else {
        let mut i = 0;
        while i <= limit {
            if haystack[i] == first && &haystack[i..i + needle.len()] == needle {
                return true;
            }
            i += 1;
        }
    }
    false
}

/// Byte length of the leading UTF-8 scalar value at `bytes[0..]` (or `1` if invalid UTF-8).
#[inline]
fn utf8_char_len(bytes: &[u8]) -> usize {
    let b0 = bytes[0];
    if b0 < 0x80 {
        return 1;
    }
    let len = match b0 {
        0xC2..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => return 1,
    };
    if bytes.len() >= len && std::str::from_utf8(&bytes[..len]).is_ok() {
        len
    } else {
        1
    }
}

/// Zero-allocation SQL `LIKE` / `ILIKE` matcher (`%` matches 0+ UTF-8 characters / bytes,
/// `_` matches 1 UTF-8 character or 1 invalid byte, `\` escapes the next byte).
#[must_use]
pub fn bytes_like_match(haystack: &[u8], pattern: &[u8], ignore_ascii_case: bool) -> bool {
    let mut h = 0_usize;
    let mut p = 0_usize;
    let mut star_p: Option<usize> = None;
    let mut star_h = 0_usize;

    while h < haystack.len() {
        if p < pattern.len() {
            match pattern[p] {
                b'%' => {
                    while p < pattern.len() && pattern[p] == b'%' {
                        p += 1;
                    }
                    star_p = Some(p);
                    star_h = h;
                    continue;
                }
                b'_' => {
                    h += utf8_char_len(&haystack[h..]);
                    p += 1;
                    continue;
                }
                b'\\' => {
                    let (lit, step) = if p + 1 < pattern.len() {
                        (pattern[p + 1], 2)
                    } else {
                        (b'\\', 1)
                    };
                    let matched = if ignore_ascii_case {
                        haystack[h].eq_ignore_ascii_case(&lit)
                    } else {
                        haystack[h] == lit
                    };
                    if matched {
                        h += 1;
                        p += step;
                        continue;
                    }
                }
                lit => {
                    let matched = if ignore_ascii_case {
                        haystack[h].eq_ignore_ascii_case(&lit)
                    } else {
                        haystack[h] == lit
                    };
                    if matched {
                        h += 1;
                        p += 1;
                        continue;
                    }
                }
            }
        }
        if let Some(sp) = star_p {
            star_h += utf8_char_len(&haystack[star_h..]);
            h = star_h;
            p = sp;
        } else {
            return false;
        }
    }

    while p < pattern.len() && pattern[p] == b'%' {
        p += 1;
    }
    p == pattern.len()
}
