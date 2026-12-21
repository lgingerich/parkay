//! Format-wide Parquet definitions shared across metadata, page framing, encodings, and
//! column reading.
//!
//! Each type is named as in `format/parquet.thrift` and carries the wire codes that file
//! defines. Nothing here reads bytes or depends on any higher layer of the crate.

/// How the values of a leaf column are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PhysicalType {
    /// One bit per value.
    Boolean,
    /// A 32-bit signed integer.
    Int32,
    /// A 64-bit signed integer.
    Int64,
    /// A 96-bit value, used only for legacy timestamps.
    Int96,
    /// A 32-bit IEEE float.
    Float,
    /// A 64-bit IEEE float.
    Double,
    /// A byte string of any length.
    ByteArray,
    /// A byte string whose length the schema fixes.
    FixedLenByteArray,
}

impl PhysicalType {
    /// The type for a `Type` value from `parquet.thrift`.
    pub(crate) const fn from_code(code: i32) -> Option<Self> {
        Some(match code {
            0 => Self::Boolean,
            1 => Self::Int32,
            2 => Self::Int64,
            3 => Self::Int96,
            4 => Self::Float,
            5 => Self::Double,
            6 => Self::ByteArray,
            7 => Self::FixedLenByteArray,
            _ => return None,
        })
    }

    /// The `Type` wire code for this physical type from `parquet.thrift`.
    pub(crate) const fn to_code(self) -> i32 {
        match self {
            Self::Boolean => 0,
            Self::Int32 => 1,
            Self::Int64 => 2,
            Self::Int96 => 3,
            Self::Float => 4,
            Self::Double => 5,
            Self::ByteArray => 6,
            Self::FixedLenByteArray => 7,
        }
    }
}

const _: () = {
    let mut code = 0_i32;
    while code <= 7 {
        let Some(ty) = PhysicalType::from_code(code) else {
            panic!("missing PhysicalType code");
        };
        assert!(ty.to_code() == code);
        code += 1;
    }
};

/// Whether a field must be present, may be absent, or may repeat.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Repetition {
    /// Exactly one value.
    Required,
    /// Zero or one value.
    Optional,
    /// Zero or more values.
    Repeated,
}

impl Repetition {
    /// The repetition for a `FieldRepetitionType` value from `parquet.thrift`.
    pub(crate) const fn from_code(code: i32) -> Option<Self> {
        Some(match code {
            0 => Self::Required,
            1 => Self::Optional,
            2 => Self::Repeated,
            _ => return None,
        })
    }

    /// The `FieldRepetitionType` wire code for this repetition from `parquet.thrift`.
    pub(crate) const fn to_code(self) -> i32 {
        match self {
            Self::Required => 0,
            Self::Optional => 1,
            Self::Repeated => 2,
        }
    }
}

const _: () = {
    let mut code = 0_i32;
    while code <= 2 {
        let Some(rep) = Repetition::from_code(code) else {
            panic!("missing Repetition code");
        };
        assert!(rep.to_code() == code);
        code += 1;
    }
};

/// The unit of a time or a timestamp.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TimeUnit {
    /// Thousandths of a second.
    Milliseconds,
    /// Millionths of a second.
    Microseconds,
    /// Billionths of a second.
    Nanoseconds,
}

/// Edge interpolation algorithm for [`LogicalType::Geography`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum EdgeInterpolationAlgorithm {
    /// Edges follow great-circle arcs on a sphere (`SPHERICAL = 0`).
    #[default]
    Spherical,
    /// Vincenty's formulae (`VINCENTY = 1`).
    Vincenty,
    /// Thomas's formulae (`THOMAS = 2`).
    Thomas,
    /// Andoyer's formulae (`ANDOYER = 3`).
    Andoyer,
    /// Karney's geodesic algorithm (`KARNEY = 4`).
    Karney,
}

impl EdgeInterpolationAlgorithm {
    /// The algorithm for an `EdgeInterpolationAlgorithm` value from `parquet.thrift`.
    pub(crate) const fn from_code(code: i32) -> Option<Self> {
        Some(match code {
            0 => Self::Spherical,
            1 => Self::Vincenty,
            2 => Self::Thomas,
            3 => Self::Andoyer,
            4 => Self::Karney,
            _ => return None,
        })
    }

    /// The `EdgeInterpolationAlgorithm` wire code from `parquet.thrift`.
    pub(crate) const fn to_code(self) -> i32 {
        match self {
            Self::Spherical => 0,
            Self::Vincenty => 1,
            Self::Thomas => 2,
            Self::Andoyer => 3,
            Self::Karney => 4,
        }
    }
}

const _: () = {
    let mut code = 0_i32;
    while code <= 4 {
        let Some(alg) = EdgeInterpolationAlgorithm::from_code(code) else {
            panic!("missing EdgeInterpolationAlgorithm code");
        };
        assert!(alg.to_code() == code);
        code += 1;
    }
};

/// What the values of a field mean, beyond how they are stored.
///
/// This is the field's `LogicalType` where the file has one, and otherwise the
/// equivalent of its older `ConvertedType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LogicalType {
    /// UTF-8 text.
    String,
    /// A map.
    Map,
    /// A list.
    List,
    /// An enumeration, stored as UTF-8 text.
    Enum,
    /// A decimal number.
    Decimal {
        /// Digits after the decimal point.
        scale: i32,
        /// Total digits.
        precision: i32,
    },
    /// A date, in days since the Unix epoch.
    Date,
    /// A time of day.
    Time {
        /// Whether values are normalized to UTC.
        adjusted_to_utc: bool,
        /// The unit values are in.
        unit: TimeUnit,
    },
    /// A point in time.
    Timestamp {
        /// Whether values are normalized to UTC.
        adjusted_to_utc: bool,
        /// The unit values are in.
        unit: TimeUnit,
    },
    /// An integer narrower than, or of other signedness than, its physical type.
    Integer {
        /// The integer's width in bits.
        bit_width: u8,
        /// Whether the integer is signed.
        signed: bool,
    },
    /// A column that holds only nulls (`UNKNOWN` in the format).
    Unknown,
    /// JSON text.
    Json,
    /// A BSON document.
    Bson,
    /// A UUID.
    Uuid,
    /// A 16-bit IEEE float.
    Float16,
    /// Planar geospatial features in Well-Known Binary (WKB) format.
    ///
    /// An optional custom CRS string is stored on the schema
    /// [`Node::crs`](crate::schema::Node::crs); when absent, the CRS defaults to
    /// `"OGC:CRS84"`.
    Geometry,
    /// Geographic geospatial features in Well-Known Binary (WKB) format with explicit
    /// edge interpolation.
    ///
    /// An optional custom CRS string is stored on the schema
    /// [`Node::crs`](crate::schema::Node::crs); when absent, the CRS defaults to
    /// `"OGC:CRS84"`.
    Geography {
        /// Edge interpolation algorithm (defaults to
        /// [`EdgeInterpolationAlgorithm::Spherical`] when omitted in the footer).
        algorithm: EdgeInterpolationAlgorithm,
    },
    /// Parquet `VARIANT` semi-structured binary type (Parquet 2.11+).
    Variant {
        /// Optional specification version from `VariantType.specification_version` (`Some(1)`
        /// for v1).
        specification_version: Option<i8>,
    },
    /// A reference to a file.
    File,
    /// An interval. Only the older `ConvertedType` has this.
    Interval,
    /// The key-value group of a map. Only the older `ConvertedType` has this.
    MapKeyValue,
    /// A logical type newer than the format version Parkay targets.
    Unrecognized,
}

impl LogicalType {
    /// The logical type for a `LogicalType` union member whose own fields, if it has
    /// any, Parkay does not need.
    pub(crate) const fn from_member_id(id: i16) -> Self {
        match id {
            1 => Self::String,
            2 => Self::Map,
            3 => Self::List,
            4 => Self::Enum,
            6 => Self::Date,
            11 => Self::Unknown,
            12 => Self::Json,
            13 => Self::Bson,
            14 => Self::Uuid,
            15 => Self::Float16,
            // 16 (Variant), 17 (Geometry), and 18 (Geography) are decoded explicitly in
            // `logical_type_decode`.
            19 => Self::File,
            _ => Self::Unrecognized,
        }
    }

    /// The logical type equivalent to a `ConvertedType` value from `parquet.thrift`.
    ///
    /// A decimal is returned with zero scale and precision; the caller fills them in
    /// from the schema element.
    pub(crate) const fn from_converted_code(code: i32) -> Option<Self> {
        const fn integer(bit_width: u8, signed: bool) -> LogicalType {
            LogicalType::Integer { bit_width, signed }
        }
        // The format says the older time types are normalized to UTC.
        const fn time(unit: TimeUnit) -> LogicalType {
            LogicalType::Time {
                adjusted_to_utc: true,
                unit,
            }
        }
        const fn timestamp(unit: TimeUnit) -> LogicalType {
            LogicalType::Timestamp {
                adjusted_to_utc: true,
                unit,
            }
        }
        Some(match code {
            0 => Self::String,
            1 => Self::Map,
            2 => Self::MapKeyValue,
            3 => Self::List,
            4 => Self::Enum,
            5 => Self::Decimal {
                scale: 0,
                precision: 0,
            },
            6 => Self::Date,
            7 => time(TimeUnit::Milliseconds),
            8 => time(TimeUnit::Microseconds),
            9 => timestamp(TimeUnit::Milliseconds),
            10 => timestamp(TimeUnit::Microseconds),
            11 => integer(8, false),
            12 => integer(16, false),
            13 => integer(32, false),
            14 => integer(64, false),
            15 => integer(8, true),
            16 => integer(16, true),
            17 => integer(32, true),
            18 => integer(64, true),
            19 => Self::Json,
            20 => Self::Bson,
            21 => Self::Interval,
            _ => return None,
        })
    }
}

/// How a column chunk's pages are compressed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CompressionCodec {
    /// Not compressed.
    Uncompressed,
    /// Snappy.
    Snappy,
    /// Gzip.
    Gzip,
    /// LZO.
    Lzo,
    /// Brotli.
    Brotli,
    /// LZ4 in the older Hadoop framing, deprecated in the format.
    Lz4,
    /// Zstandard.
    Zstd,
    /// LZ4 as a raw block.
    Lz4Raw,
}

impl CompressionCodec {
    /// The codec for a `CompressionCodec` value from `parquet.thrift`.
    pub(crate) const fn from_code(code: i32) -> Option<Self> {
        Some(match code {
            0 => Self::Uncompressed,
            1 => Self::Snappy,
            2 => Self::Gzip,
            3 => Self::Lzo,
            4 => Self::Brotli,
            5 => Self::Lz4,
            6 => Self::Zstd,
            7 => Self::Lz4Raw,
            _ => return None,
        })
    }

    /// The `CompressionCodec` wire code from `parquet.thrift`.
    pub(crate) const fn to_code(self) -> i32 {
        match self {
            Self::Uncompressed => 0,
            Self::Snappy => 1,
            Self::Gzip => 2,
            Self::Lzo => 3,
            Self::Brotli => 4,
            Self::Lz4 => 5,
            Self::Zstd => 6,
            Self::Lz4Raw => 7,
        }
    }
}

const _: () = {
    let mut code = 0_i32;
    while code <= 7 {
        let Some(codec) = CompressionCodec::from_code(code) else {
            panic!("missing CompressionCodec code");
        };
        assert!(codec.to_code() == code);
        code += 1;
    }
};

/// How values, levels, or dictionary indices are encoded in a page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Encoding {
    /// Values stored plainly.
    Plain,
    /// The older name for dictionary encoding.
    PlainDictionary,
    /// The run-length and bit-packed hybrid.
    Rle,
    /// Bit-packed levels, deprecated in the format.
    BitPacked,
    /// Delta encoding for integers.
    DeltaBinaryPacked,
    /// Byte arrays with their lengths delta-encoded.
    DeltaLengthByteArray,
    /// Byte arrays stored as shared prefixes and suffixes.
    DeltaByteArray,
    /// Dictionary indices in the run-length and bit-packed hybrid.
    RleDictionary,
    /// The bytes of fixed-width values split into streams.
    ByteStreamSplit,
    /// Adaptive lossless floating-point encoding.
    Alp,
    /// Framed Residual String Encoding (FRSE) for `BYTE_ARRAY` columns.
    Frse,
}

impl Encoding {
    /// The value this encoding has in `parquet.thrift`, which is also its bit in an
    /// [`Encodings`] set.
    const fn code(self) -> u8 {
        match self {
            Self::Plain => 0,
            Self::PlainDictionary => 2,
            Self::Rle => 3,
            Self::BitPacked => 4,
            Self::DeltaBinaryPacked => 5,
            Self::DeltaLengthByteArray => 6,
            Self::DeltaByteArray => 7,
            Self::RleDictionary => 8,
            Self::ByteStreamSplit => 9,
            Self::Alp => 10,
            Self::Frse => 11,
        }
    }

    /// The encoding for an `Encoding` value from `parquet.thrift`.
    pub(crate) const fn from_code(code: i32) -> Option<Self> {
        Some(match code {
            0 => Self::Plain,
            2 => Self::PlainDictionary,
            3 => Self::Rle,
            4 => Self::BitPacked,
            5 => Self::DeltaBinaryPacked,
            6 => Self::DeltaLengthByteArray,
            7 => Self::DeltaByteArray,
            8 => Self::RleDictionary,
            9 => Self::ByteStreamSplit,
            10 => Self::Alp,
            11 => Self::Frse,
            _ => return None,
        })
    }

    /// The `Encoding` wire code from `parquet.thrift`.
    pub(crate) const fn to_code(self) -> i32 {
        self.code() as i32
    }
}

/// The set of bits an [`Encodings`] may hold: one for each encoding the format defines.
const ENCODINGS_ALL: u16 = 0b1111_1111_1101;

// Every bit `0..16` of `ENCODINGS_ALL` must correspond to a recognized `Encoding` code
// and round-trip through `Encoding::code`.
const _: () = {
    let mut bit = 0_i32;
    while bit < 16 {
        let in_mask = (ENCODINGS_ALL & (1_u16 << bit)) != 0;
        let encoding = Encoding::from_code(bit);
        assert!(in_mask == encoding.is_some());
        if let Some(encoding) = encoding {
            assert!(encoding.code() as i32 == bit);
        }
        bit += 1;
    }
};

/// A set of encodings: those a column chunk uses, or those its data pages use.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Encodings(pub(crate) u16);

impl Encodings {
    /// The bit in an [`Encodings`] set for an `Encoding` wire code from `parquet.thrift`,
    /// or `None` if `code` is not a recognized encoding.
    #[inline]
    pub(crate) const fn bit_from_code(code: i32) -> Option<u16> {
        let Some(bit) = 1_u16.checked_shl(code.cast_unsigned()) else {
            return None;
        };
        if bit & ENCODINGS_ALL == 0 {
            return None;
        }
        Some(bit)
    }

    /// Whether `encoding` is in the set.
    #[must_use]
    pub const fn contains(self, encoding: Encoding) -> bool {
        self.0 & (1 << encoding.code()) != 0
    }

    /// Whether the set is non-empty and contains only dictionary data-page encodings
    /// ([`Encoding::RleDictionary`] and/or [`Encoding::PlainDictionary`]).
    #[must_use]
    pub const fn is_all_dictionary(self) -> bool {
        const DICT_MASK: u16 =
            (1 << Encoding::RleDictionary.code()) | (1 << Encoding::PlainDictionary.code());
        self.0 != 0 && (self.0 & !DICT_MASK) == 0
    }

    /// Inserts `encoding` into the set.
    #[inline]
    pub(crate) const fn insert(&mut self, encoding: Encoding) {
        self.0 |= 1_u16 << encoding.code();
    }

    /// Number of encodings in the set.
    #[must_use]
    #[inline]
    pub const fn len(self) -> usize {
        self.0.count_ones() as usize
    }

    /// Whether the set holds no encodings.
    #[must_use]
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Iterates over every [`Encoding`] present in the set, in wire-code order.
    pub fn iter(self) -> impl Iterator<Item = Encoding> {
        EncodingsIter(self.0)
    }
}

/// Iterator over the encodings present in an [`Encodings`] bitset.
struct EncodingsIter(u16);

impl Iterator for EncodingsIter {
    type Item = Encoding;

    #[inline]
    fn next(&mut self) -> Option<Encoding> {
        while self.0 != 0 {
            let bit = self.0.trailing_zeros();
            self.0 &= self.0 - 1;
            if let Some(encoding) = Encoding::from_code(bit.cast_signed()) {
                return Some(encoding);
            }
        }
        None
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.0.count_ones() as usize;
        (len, Some(len))
    }
}

impl ExactSizeIterator for EncodingsIter {}

/// The `PageType` values of `parquet.thrift`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum PageType {
    Data,
    Index,
    Dictionary,
    DataV2,
}

impl PageType {
    /// The page type for a `PageType` value from `parquet.thrift`.
    pub(crate) const fn from_code(code: i32) -> Option<Self> {
        Some(match code {
            0 => Self::Data,
            1 => Self::Index,
            2 => Self::Dictionary,
            3 => Self::DataV2,
            _ => return None,
        })
    }

    /// The `PageType` wire code from `parquet.thrift`.
    pub(crate) const fn to_code(self) -> i32 {
        match self {
            Self::Data => 0,
            Self::Index => 1,
            Self::Dictionary => 2,
            Self::DataV2 => 3,
        }
    }
}

const _: () = {
    let mut code = 0_i32;
    while code <= 3 {
        let Some(page_type) = PageType::from_code(code) else {
            panic!("missing PageType code");
        };
        assert!(page_type.to_code() == code);
        code += 1;
    }
};

/// How the minimum and maximum of a column's statistics are ordered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ColumnOrder {
    /// The order defined by the column's logical type, or by its physical type when it
    /// has no logical type.
    TypeDefined,
    /// IEEE 754 total order, for floating-point columns.
    Ieee754Total,
    /// Chronological order, for `INT96` timestamp columns.
    Int96Timestamp,
    /// An order newer than the format version Parkay targets. The format says a reader
    /// must then ignore the column's minimum and maximum.
    Unrecognized,
}

/// Whether the minimum and maximum lists in a `ColumnIndex` are ordered, and in which
/// direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BoundaryOrder {
    /// Page bounds are not ordered.
    Unordered,
    /// Page bounds are ordered ascending.
    Ascending,
    /// Page bounds are ordered descending.
    Descending,
}

impl BoundaryOrder {
    /// The boundary order for a `BoundaryOrder` value from `parquet.thrift`.
    pub(crate) const fn from_code(code: i32) -> Option<Self> {
        Some(match code {
            0 => Self::Unordered,
            1 => Self::Ascending,
            2 => Self::Descending,
            _ => return None,
        })
    }

    /// The `BoundaryOrder` wire code from `parquet.thrift`.
    pub(crate) const fn to_code(self) -> i32 {
        match self {
            Self::Unordered => 0,
            Self::Ascending => 1,
            Self::Descending => 2,
        }
    }
}

const _: () = {
    let mut code = 0_i32;
    while code <= 2 {
        let Some(order) = BoundaryOrder::from_code(code) else {
            panic!("missing BoundaryOrder code");
        };
        assert!(order.to_code() == code);
        code += 1;
    }
};

/// Sort order of one leaf column within a row group (`RowGroup.sorting_columns`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SortingColumn {
    column_index: u32,
    descending: bool,
    nulls_first: bool,
}

impl SortingColumn {
    /// Creates a [`SortingColumn`] describing the sort order of leaf `column_index`.
    #[must_use]
    pub const fn new(column_index: u32, descending: bool, nulls_first: bool) -> Self {
        Self {
            column_index,
            descending,
            nulls_first,
        }
    }

    /// Zero-based ordinal position of the leaf column in the row group.
    #[must_use]
    pub const fn column_index(&self) -> u32 {
        self.column_index
    }

    /// Whether the column is sorted in descending order.
    #[must_use]
    pub const fn descending(&self) -> bool {
        self.descending
    }

    /// Whether nulls come before non-null values (`false` means nulls come last).
    #[must_use]
    pub const fn nulls_first(&self) -> bool {
        self.nulls_first
    }
}

#[cfg(test)]
mod tests {
    use super::{Encoding, Encodings, LogicalType};

    #[test]
    fn encodings_bit_from_code_matches_encoding_enum() {
        for code in -2_i32..20 {
            let expected = Encoding::from_code(code).map(|e| 1_u16 << e.code());
            assert_eq!(Encodings::bit_from_code(code), expected, "code={code}");
        }
        assert_eq!(Encodings::bit_from_code(i32::MIN), None);
        assert_eq!(Encodings::bit_from_code(i32::MAX), None);
    }

    #[test]
    fn unimplemented_payload_logical_types_map_to_unrecognized() {
        for member_id in [16_i16, 17, 18] {
            assert_eq!(
                LogicalType::from_member_id(member_id),
                LogicalType::Unrecognized
            );
        }
    }

    #[test]
    fn edge_interpolation_algorithm_codes() {
        use super::EdgeInterpolationAlgorithm;
        assert_eq!(
            EdgeInterpolationAlgorithm::from_code(0),
            Some(EdgeInterpolationAlgorithm::Spherical)
        );
        assert_eq!(
            EdgeInterpolationAlgorithm::from_code(1),
            Some(EdgeInterpolationAlgorithm::Vincenty)
        );
        assert_eq!(
            EdgeInterpolationAlgorithm::from_code(2),
            Some(EdgeInterpolationAlgorithm::Thomas)
        );
        assert_eq!(
            EdgeInterpolationAlgorithm::from_code(3),
            Some(EdgeInterpolationAlgorithm::Andoyer)
        );
        assert_eq!(
            EdgeInterpolationAlgorithm::from_code(4),
            Some(EdgeInterpolationAlgorithm::Karney)
        );
        assert_eq!(EdgeInterpolationAlgorithm::from_code(-1), None);
        assert_eq!(EdgeInterpolationAlgorithm::from_code(5), None);
    }
}
