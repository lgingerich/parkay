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

/// Comparison semantics for floating-point predicates (`FLOAT`, `DOUBLE`, `FLOAT16`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum FloatOrder {
    /// IEEE 754 / SQL partial order: `-0.0 == +0.0`, and `NaN` evaluates to false for
    /// `=`, `<`, `<=`, `>`, `>=`, `BETWEEN`, and `IN`, and true for `!=`.
    #[default]
    Sql,
    /// IEEE 754 `totalOrder` (`-NaN < -∞ < ... < -0.0 < +0.0 < ... < +∞ < +NaN`),
    /// matching Arrow (`arrow-ord`) and `DataFusion` floating-point comparison semantics.
    Total,
}

/// A single-column filter predicate evaluated against row-group statistics, page indexes,
/// Bloom filters, or encoded column pages.
///
/// Floating-point comparisons default to [`FloatOrder::Sql`] (IEEE 754 / SQL partial
/// order: `-0.0 == +0.0`, `NaN` evaluates to false for [`Eq`](Self::Eq), [`Lt`](Self::Lt),
/// [`LtEq`](Self::LtEq), [`Gt`](Self::Gt), [`GtEq`](Self::GtEq),
/// [`Between`](Self::Between), and [`In`](Self::In), and to true for
/// [`NotEq`](Self::NotEq)), and may be switched to [`FloatOrder::Total`] on
/// [`ColumnPruner`](super::ColumnPruner), [`ReadOptions`](crate::column::ReadOptions), or
/// [`ColumnReader`](crate::column::ColumnReader). Null values never match any value
/// comparison and match only [`IsNull`](Self::IsNull).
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

/// Returns the index of the first occurrence of `byte` in `bytes`, scanning 16 bytes
/// (2×8-byte SWAR zero-byte test) per iteration for inputs of 8+ bytes.
#[inline]
fn find_byte(bytes: &[u8], byte: u8) -> Option<usize> {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;

    if bytes.len() < 8 {
        return bytes.iter().position(|&b| b == byte);
    }

    let splat = u64::from(byte) * LO;
    let (words, tail) = bytes.as_chunks::<8>();
    let (pairs, rem_words) = words.as_chunks::<2>();
    let mut base = 0_usize;

    for &[c0, c1] in pairs {
        let x0 = u64::from_le_bytes(c0) ^ splat;
        let x1 = u64::from_le_bytes(c1) ^ splat;
        let m0 = x0.wrapping_sub(LO) & !x0 & HI;
        let m1 = x1.wrapping_sub(LO) & !x1 & HI;
        if (m0 | m1) != 0 {
            if m0 != 0 {
                return Some(base + (m0.trailing_zeros() >> 3) as usize);
            }
            return Some(base + 8 + (m1.trailing_zeros() >> 3) as usize);
        }
        base += 16;
    }

    for &chunk in rem_words {
        let x = u64::from_le_bytes(chunk) ^ splat;
        let m = x.wrapping_sub(LO) & !x & HI;
        if m != 0 {
            return Some(base + (m.trailing_zeros() >> 3) as usize);
        }
        base += 8;
    }

    for (offset, &b) in tail.iter().enumerate() {
        if b == byte {
            return Some(base + offset);
        }
    }
    None
}

/// Packs 16 two-byte pair comparisons (`a[i] == b1 && b[i] == b2`) into an LSB-first
/// `u16` mask. Fixed 16-byte chunks lower directly to 128-bit vector compares (`cmeq` +
/// `and` on aarch64 NEON; `pcmpeqb` + `pand` + `pmovmskb` on `x86_64`).
#[inline(always)]
fn pair_match_mask_16(a: &[u8; 16], b: &[u8; 16], b1: u8, b2: u8) -> u16 {
    let mut mask = 0_u16;
    for bit in 0..16 {
        mask |= u16::from(a[bit] == b1 && b[bit] == b2) << bit;
    }
    mask
}

/// Chooses a second probe offset `pos2` (`1..needle.len()`) for two-byte SIMD filtering,
/// preferring a byte distinct from `needle[0]` (e.g. avoiding repeated `"` delimiters in
/// JSON needles like `"\"collection\":\"app.bsky.feed.post\""`).
#[inline]
fn choose_second_probe_pos(needle: &[u8]) -> usize {
    let first = needle[0];
    let last = needle.len() - 1;
    if needle[last] != first {
        return last;
    }
    let mid = needle.len() / 2;
    if needle[mid] != first {
        return mid;
    }
    for (idx, &b) in needle.iter().enumerate().skip(1) {
        if b != first {
            return idx;
        }
    }
    last
}

/// Returns the starting byte index of the first occurrence of `needle` in `haystack`
/// (case-sensitive), using 16-byte vectorized two-byte pair filtering when `haystack` is
/// large enough.
#[inline]
fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let Some((&first, rest)) = needle.split_first() else {
        return Some(0);
    };
    if needle.len() > haystack.len() {
        return None;
    }
    if rest.is_empty() {
        return find_byte(haystack, first);
    }

    let limit = haystack.len() - needle.len();
    let pos2 = choose_second_probe_pos(needle);
    let b2 = needle[pos2];
    let search_len = limit + 1;

    let mut base = 0_usize;
    if search_len >= 16 {
        let a_chunks = haystack[..search_len].as_chunks::<16>().0;
        let b_chunks = haystack[pos2..pos2 + search_len].as_chunks::<16>().0;
        for (a, b) in a_chunks.iter().zip(b_chunks.iter()) {
            let mut mask = pair_match_mask_16(a, b, first, b2);
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                let start = base + bit;
                if &haystack[start + 1..start + needle.len()] == rest {
                    return Some(start);
                }
                mask &= mask - 1;
            }
            base += 16;
        }
    }

    for start in base..=limit {
        if haystack[start] == first
            && haystack[start + pos2] == b2
            && &haystack[start + 1..start + needle.len()] == rest
        {
            return Some(start);
        }
    }
    None
}

/// Returns `true` if `haystack` contains `needle` (optionally ASCII case-insensitive).
#[inline]
#[must_use]
pub fn bytes_contains(haystack: &[u8], needle: &[u8], ignore_ascii_case: bool) -> bool {
    if !ignore_ascii_case {
        return find_subslice(haystack, needle).is_some();
    }
    let Some((&first, rest)) = needle.split_first() else {
        return true;
    };
    if needle.len() > haystack.len() {
        return false;
    }
    let limit = haystack.len() - needle.len();
    let mut i = 0;
    while i <= limit {
        if haystack[i].eq_ignore_ascii_case(&first)
            && haystack[i + 1..i + needle.len()].eq_ignore_ascii_case(rest)
        {
            return true;
        }
        i += 1;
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

/// Fast path for case-sensitive `LIKE` patterns containing only literals and `%`
/// wildcards (no `_` or `\` escapes): matches anchored prefix/suffix directly and
/// scans inner literal segments with [`find_subslice`].
fn bytes_like_percent_only(haystack: &[u8], pattern: &[u8]) -> bool {
    let Some(first_pct) = find_byte(pattern, b'%') else {
        return haystack == pattern;
    };
    let prefix = &pattern[..first_pct];
    if !haystack.starts_with(prefix) {
        return false;
    }
    let mut hay = &haystack[prefix.len()..];
    let mut pat = &pattern[first_pct + 1..];

    // Anchor trailing literal suffix before scanning middle segments.
    let mut last_pct = pat.len();
    while last_pct > 0 && pat[last_pct - 1] != b'%' {
        last_pct -= 1;
    }
    if last_pct < pat.len() {
        let suffix = &pat[last_pct..];
        if !hay.ends_with(suffix) {
            return false;
        }
        hay = &hay[..hay.len() - suffix.len()];
        pat = &pat[..last_pct];
    }

    for seg in pat.split(|&b| b == b'%') {
        if seg.is_empty() {
            continue;
        }
        let Some(pos) = find_subslice(hay, seg) else {
            return false;
        };
        hay = &hay[pos + seg.len()..];
    }
    true
}

/// Zero-allocation SQL `LIKE` / `ILIKE` matcher (`%` matches 0+ UTF-8 characters / bytes,
/// `_` matches 1 UTF-8 character or 1 invalid byte, `\` escapes the next byte).
#[must_use]
pub fn bytes_like_match(haystack: &[u8], pattern: &[u8], ignore_ascii_case: bool) -> bool {
    if !ignore_ascii_case
        && find_byte(pattern, b'_').is_none()
        && find_byte(pattern, b'\\').is_none()
    {
        return bytes_like_percent_only(haystack, pattern);
    }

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_contains_empty_and_length_edges() {
        assert!(bytes_contains(b"", b"", false));
        assert!(bytes_contains(b"abc", b"", false));
        assert!(bytes_contains(b"", b"", true));
        assert!(!bytes_contains(b"", b"a", false));
        assert!(!bytes_contains(b"ab", b"abc", false));
        assert!(bytes_contains(b"abc", b"abc", false));
        assert!(!bytes_contains(b"abc", b"abd", false));
    }

    #[test]
    fn bytes_contains_single_and_multi_byte_at_every_swar_boundary() {
        let len = 96;
        let offsets = [0, 1, 7, 8, 9, 15, 16, 17, 23, 24, 31, 32, 63, 64, 92, 95];

        for &pos in &offsets {
            let mut haystack = vec![b'.'; len];
            haystack[pos] = b'X';
            assert!(bytes_contains(&haystack, b"X", false), "single at {pos}");
            assert!(!bytes_contains(&haystack, b"Y", false), "absent at {pos}");
            assert!(bytes_contains(&haystack, b"x", true), "icase at {pos}");

            if pos + 4 <= len {
                haystack[pos..pos + 4].copy_from_slice(b"NEED");
                assert!(bytes_contains(&haystack, b"NEED", false), "multi at {pos}");
                assert!(
                    !bytes_contains(&haystack, b"NEEX", false),
                    "mismatch at {pos}"
                );
                assert!(bytes_contains(&haystack, b"need", true), "icase at {pos}");
            }
        }
    }

    #[test]
    fn bytes_contains_near_matches_and_swar_borrow_edges() {
        // Repeated first-byte near-matches across 16-byte boundaries before true match.
        let mut haystack = vec![b'a'; 80];
        haystack[77..80].copy_from_slice(b"abc");
        assert!(bytes_contains(&haystack, b"abc", false));
        assert!(!bytes_contains(&haystack, b"abd", false));

        // Mycroft SWAR zero-byte borrow edge: `0x00` followed by `0x01` when searching for
        // `0x00`, plus high-bit (`0x80`, `0xFF`) byte values.
        for target in [0x00_u8, 0x01, 0x7F, 0x80, 0xFE, 0xFF] {
            let fill = target.wrapping_add(1);
            let mut buf = vec![fill; 70];
            buf[0] = target;
            buf[1] = fill;
            buf[15] = target;
            buf[16] = fill;
            buf[66] = target;
            buf[67] = target.wrapping_add(2);
            let needle = [target, target.wrapping_add(2)];
            assert!(
                bytes_contains(&buf, &needle, false),
                "target byte {target:#04x}"
            );
            let absent = [target, target.wrapping_add(3)];
            assert!(
                !bytes_contains(&buf, &absent, false),
                "absent target byte {target:#04x}"
            );
        }
    }

    #[test]
    fn bytes_contains_long_haystack_all_positions() {
        let base = vec![b'z'; 128];
        let needle = b"findme!";
        for pos in 0..=(base.len() - needle.len()) {
            let mut hay = base.clone();
            hay[pos..pos + needle.len()].copy_from_slice(needle);
            assert!(bytes_contains(&hay, needle, false), "pos={pos}");
        }
        assert!(!bytes_contains(&base, needle, false));
    }
}
