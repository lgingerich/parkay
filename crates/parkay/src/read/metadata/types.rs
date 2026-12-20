//! Metadata-specific values filled in by the footer decoders: a column chunk's location
//! and statistics, and a file key-value pair.
//!
//! Format-wide enums ([`PhysicalType`], [`Encoding`], [`CompressionCodec`], etc.) live in
//! [`crate::types`]. Nothing here reads bytes or depends on any higher module of
//! `metadata`, so the decoders in `wire/` depend only downward.

use crate::types::{CompressionCodec, Encodings};

/// Where a column chunk's bytes are in the file, and how they are encoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Location {
    pub(super) data_page_offset: u64,
    pub(super) dictionary_page_offset: u64,
    pub(super) compressed_size: u64,
    pub(super) uncompressed_size: u64,
    pub(super) value_count: u64,
    pub(super) encodings: Encodings,
    pub(super) data_page_encodings: Encodings,
    pub(super) codec: CompressionCodec,
    pub(super) has_dictionary_page_offset: bool,
    pub(super) has_data_page_encodings: bool,
}

impl Location {
    pub(super) const EMPTY: Self = Self {
        data_page_offset: 0,
        dictionary_page_offset: 0,
        compressed_size: 0,
        uncompressed_size: 0,
        value_count: 0,
        encodings: Encodings(0),
        data_page_encodings: Encodings(0),
        codec: CompressionCodec::Uncompressed,
        has_dictionary_page_offset: false,
        has_data_page_encodings: false,
    };

    /// Where the chunk's bytes start in the file.
    ///
    /// This is the dictionary page when the chunk has one and the first data page
    /// otherwise. Some older writers recorded a dictionary page offset of zero, or one
    /// after the data pages, for a chunk with no dictionary page; both are ignored, as
    /// other readers ignore them.
    #[must_use]
    pub const fn start(&self) -> u64 {
        let dictionary = self.dictionary_page_offset;
        if self.has_dictionary_page_offset && dictionary > 0 && dictionary < self.data_page_offset {
            dictionary
        } else {
            self.data_page_offset
        }
    }

    /// The bytes the chunk's pages take in the file, from [`start`](Self::start).
    #[must_use]
    pub const fn compressed_size(&self) -> u64 {
        self.compressed_size
    }

    /// The bytes the chunk's pages take once decompressed.
    #[must_use]
    pub const fn uncompressed_size(&self) -> u64 {
        self.uncompressed_size
    }

    /// Where the first data page starts in the file.
    #[must_use]
    pub const fn data_page_offset(&self) -> u64 {
        self.data_page_offset
    }

    /// Where the dictionary page starts in the file, as the footer records it.
    #[must_use]
    pub const fn dictionary_page_offset(&self) -> Option<u64> {
        if self.has_dictionary_page_offset {
            Some(self.dictionary_page_offset)
        } else {
            None
        }
    }

    /// The number of values in the chunk, nulls included.
    #[must_use]
    pub const fn value_count(&self) -> u64 {
        self.value_count
    }

    /// How the chunk's pages are compressed.
    #[must_use]
    pub const fn codec(&self) -> CompressionCodec {
        self.codec
    }

    /// The encodings the chunk uses.
    #[must_use]
    pub const fn encodings(&self) -> Encodings {
        self.encodings
    }

    /// The encodings of the chunk's data pages alone, from the footer's
    /// `encoding_stats`. A chunk whose data pages are all dictionary-encoded has only
    /// [`Encoding::RleDictionary`](crate::types::Encoding::RleDictionary) or
    /// [`Encoding::PlainDictionary`](crate::types::Encoding::PlainDictionary) here, which
    /// [`encodings`](Self::encodings) cannot show: it also covers the dictionary page
    /// and the levels.
    ///
    /// `None` if the request did not ask for them with
    /// [`Request::with_data_page_encodings`](super::Request::with_data_page_encodings),
    /// or if the footer does not record them, as footers of older writers do not.
    #[must_use]
    pub const fn data_page_encodings(&self) -> Option<Encodings> {
        if self.has_data_page_encodings {
            Some(self.data_page_encodings)
        } else {
            None
        }
    }
}

/// A run of bytes in the footer, by offset and size.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Bytes {
    pub(super) offset: u32,
    pub(super) size: u32,
}

/// A column chunk's statistics.
///
/// The minimum and maximum are kept as positions in the footer, never copied, and are
/// read back through the [`Metadata`](super::Metadata) they came from. Their bytes are
/// the plain encoding of the column's physical type, without a length prefix for byte
/// arrays.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Statistics {
    pub(super) min: Bytes,
    pub(super) max: Bytes,
    pub(super) null_count: u64,
    pub(super) distinct_count: u64,
    pub(super) nan_count: u64,
    pub(super) flags: u16,
}

// The minimum and maximum are read through the `Metadata` they came from, so their
// accessors are in `extract.rs`. Keeping them there leaves this file below every
// module that decodes or holds a footer.
impl Statistics {
    pub(super) const EMPTY: Self = Self {
        min: Bytes { offset: 0, size: 0 },
        max: Bytes { offset: 0, size: 0 },
        null_count: 0,
        distinct_count: 0,
        nan_count: 0,
        flags: 0,
    };

    pub(super) const HAS_MIN: u16 = 1 << 0;
    pub(super) const HAS_MAX: u16 = 1 << 1;
    pub(super) const BOUNDS_DEPRECATED: u16 = 1 << 2;
    pub(super) const HAS_MIN_EXACT: u16 = 1 << 3;
    pub(super) const MIN_EXACT: u16 = 1 << 4;
    pub(super) const HAS_MAX_EXACT: u16 = 1 << 5;
    pub(super) const MAX_EXACT: u16 = 1 << 6;
    pub(super) const HAS_NULL_COUNT: u16 = 1 << 7;
    pub(super) const HAS_DISTINCT_COUNT: u16 = 1 << 8;
    pub(super) const HAS_NAN_COUNT: u16 = 1 << 9;
    #[cfg(feature = "encryption")]
    pub(super) const BOUNDS_IN_FACTS: u16 = 1 << 10;

    pub(super) const fn has(&self, flag: u16) -> bool {
        self.flags & flag != 0
    }

    /// The number of null values, where the footer records it. A missing count does not
    /// mean there are none.
    #[must_use]
    pub const fn null_count(&self) -> Option<u64> {
        if self.has(Self::HAS_NULL_COUNT) {
            Some(self.null_count)
        } else {
            None
        }
    }

    /// The number of distinct values, where the footer records it.
    #[must_use]
    pub const fn distinct_count(&self) -> Option<u64> {
        if self.has(Self::HAS_DISTINCT_COUNT) {
            Some(self.distinct_count)
        } else {
            None
        }
    }

    /// The number of NaN values, where the footer records it. A missing count means
    /// there may be some.
    #[must_use]
    pub const fn nan_count(&self) -> Option<u64> {
        if self.has(Self::HAS_NAN_COUNT) {
            Some(self.nan_count)
        } else {
            None
        }
    }

    /// Whether the minimum and maximum come from the footer's older `min` and `max`
    /// fields. Those were compared as signed values whatever the column's type, so
    /// they can be trusted only for types where that is the right order.
    #[must_use]
    pub const fn bounds_are_deprecated(&self) -> bool {
        self.has(Self::BOUNDS_DEPRECATED)
    }

    /// Whether the minimum is a value in the chunk, and not a shorter lower bound.
    /// `None` when the footer does not say.
    #[must_use]
    pub const fn min_is_exact(&self) -> Option<bool> {
        if self.has(Self::HAS_MIN_EXACT) {
            Some(self.has(Self::MIN_EXACT))
        } else {
            None
        }
    }

    /// Whether the maximum is a value in the chunk, and not a shorter upper bound.
    /// `None` when the footer does not say.
    #[must_use]
    pub const fn max_is_exact(&self) -> Option<bool> {
        if self.has(Self::HAS_MAX_EXACT) {
            Some(self.has(Self::MAX_EXACT))
        } else {
            None
        }
    }
}

/// One key-value pair of a file's metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyValue<'a> {
    pub(super) key: &'a str,
    pub(super) value: Option<&'a str>,
}

impl<'a> KeyValue<'a> {
    /// The key.
    #[must_use]
    pub const fn key(&self) -> &'a str {
        self.key
    }

    /// The value, where the pair has one.
    #[must_use]
    pub const fn value(&self) -> Option<&'a str> {
        self.value
    }
}

/// A byte range in a Parquet file, by starting offset and byte size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ByteRange {
    pub(super) offset: u64,
    pub(super) size: u32,
}

impl ByteRange {
    /// Where the range starts in the file, in bytes.
    #[must_use]
    pub const fn offset(&self) -> u64 {
        self.offset
    }

    /// The length of the range, in bytes.
    #[must_use]
    pub const fn size(&self) -> u32 {
        self.size
    }

    /// One byte past the end of the range (`offset + size`).
    #[must_use]
    pub const fn end(&self) -> u64 {
        self.offset + self.size as u64
    }
}

impl From<ByteRange> for std::ops::Range<u64> {
    #[inline]
    fn from(range: ByteRange) -> Self {
        range.offset()..range.end()
    }
}

/// Where a column chunk's page indexes are in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageIndexLocations {
    pub(super) column_index: Option<ByteRange>,
    pub(super) offset_index: Option<ByteRange>,
}

impl PageIndexLocations {
    pub(super) const EMPTY: Self = Self {
        column_index: None,
        offset_index: None,
    };

    /// Where the chunk's `ColumnIndex` is in the file, if the footer records one.
    #[must_use]
    pub const fn column_index(&self) -> Option<ByteRange> {
        self.column_index
    }

    /// Where the chunk's `OffsetIndex` is in the file, if the footer records one.
    #[must_use]
    pub const fn offset_index(&self) -> Option<ByteRange> {
        self.offset_index
    }
}

/// Where a column chunk's Bloom filter is in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BloomFilterLocation {
    pub(super) offset: u64,
    pub(super) size: Option<u32>,
}

impl BloomFilterLocation {
    /// Where the Bloom filter starts in the file, in bytes.
    #[must_use]
    pub const fn offset(&self) -> u64 {
        self.offset
    }

    /// The size of the Bloom filter including its serialized header, in bytes.
    ///
    /// `None` in files written before Parquet 2.10, which omit `bloom_filter_length`.
    #[must_use]
    pub const fn size(&self) -> Option<u32> {
        self.size
    }
}

/// Sort order of one leaf column within a row group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SortingColumn {
    pub(super) column_index: u32,
    pub(super) descending: bool,
    pub(super) nulls_first: bool,
}

impl SortingColumn {
    /// The ordinal position of the leaf column in the row group.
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

/// A run of entries in a [`ChunkFacts`](super::ChunkFacts) slab, by starting index and
/// count.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct SlabSpan {
    pub(super) start: u32,
    pub(super) count: u32,
}

/// Size statistics for a column chunk, used to estimate unencoded in-memory size.
///
/// The level histograms are kept as spans inside the [`ChunkFacts`](super::ChunkFacts)
/// that produced these statistics and are read back through it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SizeStatistics {
    pub(super) unencoded_byte_array_data_bytes: u64,
    pub(super) repetition_level_histogram: SlabSpan,
    pub(super) definition_level_histogram: SlabSpan,
    pub(super) flags: u8,
}

// The level histograms are read through the `ChunkFacts` they came from, so their
// accessors are in `extract.rs`. Keeping them there leaves this file below every
// module that decodes or holds a footer.
impl SizeStatistics {
    pub(super) const EMPTY: Self = Self {
        unencoded_byte_array_data_bytes: 0,
        repetition_level_histogram: SlabSpan { start: 0, count: 0 },
        definition_level_histogram: SlabSpan { start: 0, count: 0 },
        flags: 0,
    };

    pub(super) const HAS_UNENCODED_BYTE_ARRAY_DATA_BYTES: u8 = 1 << 0;
    pub(super) const HAS_REPETITION_LEVEL_HISTOGRAM: u8 = 1 << 1;
    pub(super) const HAS_DEFINITION_LEVEL_HISTOGRAM: u8 = 1 << 2;

    pub(super) const fn has(&self, flag: u8) -> bool {
        self.flags & flag != 0
    }

    /// Total physical bytes of `BYTE_ARRAY` values assuming no encoding, excluding
    /// 4-byte length prefixes. `None` if the footer omits it (for example, for
    /// non-`BYTE_ARRAY` columns or older writers).
    #[must_use]
    pub const fn unencoded_byte_array_data_bytes(&self) -> Option<u64> {
        if self.has(Self::HAS_UNENCODED_BYTE_ARRAY_DATA_BYTES) {
            Some(self.unencoded_byte_array_data_bytes)
        } else {
            None
        }
    }
}

const _: () = assert!(size_of::<SizeStatistics>() == 32);

/// Bounding box for `GEOMETRY` or `GEOGRAPHY` values: min/max coordinates per axis.
///
/// `xmin`, `xmax`, `ymin`, and `ymax` are always present; `z` and `m` bounds are optional.
/// Note that for `GEOGRAPHY` crossing the antimeridian, `xmin` may be greater than `xmax`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundingBox {
    pub(super) xmin: f64,
    pub(super) xmax: f64,
    pub(super) ymin: f64,
    pub(super) ymax: f64,
    pub(super) z: Option<(f64, f64)>,
    pub(super) m: Option<(f64, f64)>,
}

impl BoundingBox {
    /// Creates a 2D bounding box with no Z or M bounds.
    ///
    /// For `GEOGRAPHY` columns crossing the antimeridian, `xmin` may be greater than
    /// `xmax`, representing `[-180, xmax] ∪ [xmin, 180]`.
    #[must_use]
    pub const fn new(xmin: f64, xmax: f64, ymin: f64, ymax: f64) -> Self {
        Self {
            xmin,
            xmax,
            ymin,
            ymax,
            z: None,
            m: None,
        }
    }

    /// Attaches Z-axis bounds to this bounding box.
    #[must_use]
    pub const fn with_z(mut self, zmin: f64, zmax: f64) -> Self {
        self.z = Some((zmin, zmax));
        self
    }

    /// Attaches M-axis (measure) bounds to this bounding box.
    #[must_use]
    pub const fn with_m(mut self, mmin: f64, mmax: f64) -> Self {
        self.m = Some((mmin, mmax));
        self
    }

    /// Minimum X (longitude) coordinate.
    #[must_use]
    pub const fn xmin(&self) -> f64 {
        self.xmin
    }

    /// Maximum X (longitude) coordinate.
    #[must_use]
    pub const fn xmax(&self) -> f64 {
        self.xmax
    }

    /// Minimum Y (latitude) coordinate.
    #[must_use]
    pub const fn ymin(&self) -> f64 {
        self.ymin
    }

    /// Maximum Y (latitude) coordinate.
    #[must_use]
    pub const fn ymax(&self) -> f64 {
        self.ymax
    }

    /// Minimum Z coordinate, if recorded.
    #[must_use]
    pub const fn zmin(&self) -> Option<f64> {
        match self.z {
            Some((zmin, _)) => Some(zmin),
            None => None,
        }
    }

    /// Maximum Z coordinate, if recorded.
    #[must_use]
    pub const fn zmax(&self) -> Option<f64> {
        match self.z {
            Some((_, zmax)) => Some(zmax),
            None => None,
        }
    }

    /// Minimum M (measure) coordinate, if recorded.
    #[must_use]
    pub const fn mmin(&self) -> Option<f64> {
        match self.m {
            Some((mmin, _)) => Some(mmin),
            None => None,
        }
    }

    /// Maximum M (measure) coordinate, if recorded.
    #[must_use]
    pub const fn mmax(&self) -> Option<f64> {
        match self.m {
            Some((_, mmax)) => Some(mmax),
            None => None,
        }
    }
}

/// Statistics specific to `GEOMETRY` and `GEOGRAPHY` column chunks.
///
/// The WKB geometry type codes are kept as a span inside the
/// [`ChunkFacts`](super::ChunkFacts) that produced these statistics and are read back
/// through it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GeospatialStatistics {
    pub(super) bbox: Option<BoundingBox>,
    pub(super) geospatial_types: SlabSpan,
}

impl GeospatialStatistics {
    pub(super) const EMPTY: Self = Self {
        bbox: None,
        geospatial_types: SlabSpan { start: 0, count: 0 },
    };

    /// Bounding box of the geospatial instances in this chunk, if recorded.
    #[must_use]
    pub const fn bbox(&self) -> Option<BoundingBox> {
        self.bbox
    }

    /// Whether neither a bounding box nor a non-empty geometry-type list was recorded
    /// for this chunk.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.bbox.is_none() && self.geospatial_types.count == 0
    }
}

#[cfg(test)]
mod tests {
    use super::ByteRange;

    #[test]
    fn byte_range_converts_to_std_range() {
        let range = ByteRange {
            offset: 128,
            size: 64,
        };
        assert_eq!(std::ops::Range::<u64>::from(range), 128..192);
    }
}
