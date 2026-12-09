//! Limits on what a file may ask Parkay to do.
//!
//! A size or a count read from a file is compared with its limit before it is used to
//! allocate, to ask for bytes, or to bound a loop. Exceeding a limit is an ordinary
//! error, not a panic. A caller reading untrusted files sets lower limits than the
//! defaults.

/// Default for [`Limits::footer_size_max`]: 1 GiB.
///
/// Large external stress footers reach ~240 MB (for example, a 100,000-column table in
/// `alamb/parquet_footer_parsing`). The default leaves about four times that.
pub const FOOTER_SIZE_MAX_DEFAULT: u32 = 1 << 30;

/// Default for [`Limits::schema_depth_max`]: 128 levels.
///
/// Real schemas nest a handful of levels. The default is the depth that common parsers
/// of nested data stop at, and it keeps definition and repetition levels within a byte.
pub const SCHEMA_DEPTH_MAX_DEFAULT: u8 = 128;

/// Default for [`Limits::page_header_size_max`]: 16 MiB.
///
/// Real page headers are tens of bytes, or a few kilobytes when they include min/max
/// statistics. Bounding the header prevents a large skipped field from forcing callers
/// to buffer an entire column chunk.
pub const PAGE_HEADER_SIZE_MAX_DEFAULT: u32 = 16 * 1024 * 1024;

/// Default for [`Limits::page_size_max`]: the largest size a page header can state.
///
/// The format sets no limit on a page. Its header gives the size as a signed 32-bit
/// integer, so this default rejects nothing a well-formed file can hold.
// Note: if no caller turns out to lower this, remove the limit: it then checks nothing.
pub const PAGE_SIZE_MAX_DEFAULT: u32 = i32::MAX.cast_unsigned();

/// Default for [`Limits::page_index_size_max`]: 128 MiB.
///
/// Bounds the serialized size of a single `OffsetIndex` or `ColumnIndex` payload before
/// decoding.
pub const PAGE_INDEX_SIZE_MAX_DEFAULT: u32 = 128 * 1024 * 1024;

/// Default for [`Limits::bloom_filter_size_max`]: 128 MiB.
///
/// Bounds the serialized size of a single Bloom filter payload before decoding.
pub const BLOOM_FILTER_SIZE_MAX_DEFAULT: u32 = 128 * 1024 * 1024;

/// The limits applied to one file, given when it is opened and when its columns are
/// read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::struct_field_names,
    reason = "every limit is a maximum, and the qualifier goes last in a name"
)]
pub struct Limits {
    footer_size_max: u32,
    page_header_size_max: u32,
    page_size_max: u32,
    page_index_size_max: u32,
    bloom_filter_size_max: u32,
    schema_depth_max: u8,
}

impl Limits {
    /// The default limits.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            footer_size_max: FOOTER_SIZE_MAX_DEFAULT,
            page_header_size_max: PAGE_HEADER_SIZE_MAX_DEFAULT,
            page_size_max: PAGE_SIZE_MAX_DEFAULT,
            page_index_size_max: PAGE_INDEX_SIZE_MAX_DEFAULT,
            bloom_filter_size_max: BLOOM_FILTER_SIZE_MAX_DEFAULT,
            schema_depth_max: SCHEMA_DEPTH_MAX_DEFAULT,
        }
    }

    /// Sets the largest footer, in bytes, that opening accepts.
    #[must_use]
    pub const fn with_footer_size_max(mut self, footer_size_max: u32) -> Self {
        self.footer_size_max = footer_size_max;
        self
    }

    /// Sets the largest page header, in bytes, that reading accepts.
    #[must_use]
    pub const fn with_page_header_size_max(mut self, page_header_size_max: u32) -> Self {
        self.page_header_size_max = page_header_size_max;
        self
    }

    /// Sets the largest page, in bytes once decompressed, that reading accepts.
    #[must_use]
    pub const fn with_page_size_max(mut self, page_size_max: u32) -> Self {
        self.page_size_max = page_size_max;
        self
    }

    /// Sets the deepest nesting a schema may have. A top-level column is at depth 1.
    #[must_use]
    pub const fn with_schema_depth_max(mut self, schema_depth_max: u8) -> Self {
        self.schema_depth_max = schema_depth_max;
        self
    }

    /// Sets the largest `OffsetIndex` or `ColumnIndex` payload, in bytes, that decoding
    /// accepts.
    #[must_use]
    pub const fn with_page_index_size_max(mut self, page_index_size_max: u32) -> Self {
        self.page_index_size_max = page_index_size_max;
        self
    }

    /// Sets the largest Bloom filter payload, in bytes, that decoding accepts.
    #[must_use]
    pub const fn with_bloom_filter_size_max(mut self, bloom_filter_size_max: u32) -> Self {
        self.bloom_filter_size_max = bloom_filter_size_max;
        self
    }

    /// The largest footer, in bytes, that opening accepts.
    #[must_use]
    pub const fn footer_size_max(&self) -> u32 {
        self.footer_size_max
    }

    /// The largest page header, in bytes, that reading accepts.
    #[must_use]
    pub const fn page_header_size_max(&self) -> u32 {
        self.page_header_size_max
    }

    /// The largest compressed page body, in bytes, accepted for this
    /// [`page_size_max`](Self::page_size_max).
    ///
    /// Allows 25% plus 64 bytes of headroom above `page_size_max` for worst-case
    /// incompressible codec expansion (Snappy is at most `size + size / 6 + 32`, and an
    /// empty gzip member is 20 bytes), saturating at `u32::MAX`.
    #[must_use]
    pub const fn compressed_page_size_max(&self) -> u32 {
        self.page_size_max
            .saturating_add(self.page_size_max / 4)
            .saturating_add(64)
    }

    /// The largest page, in bytes once decompressed, that reading accepts. A reader
    /// reserves memory for a page only after checking its size against this.
    #[must_use]
    pub const fn page_size_max(&self) -> u32 {
        self.page_size_max
    }

    /// The deepest nesting a schema may have. A top-level column is at depth 1.
    #[must_use]
    pub const fn schema_depth_max(&self) -> u8 {
        self.schema_depth_max
    }

    /// The largest `OffsetIndex` or `ColumnIndex` payload, in bytes, that decoding
    /// accepts.
    #[must_use]
    pub const fn page_index_size_max(&self) -> u32 {
        self.page_index_size_max
    }

    /// The largest Bloom filter payload, in bytes, that decoding accepts.
    #[must_use]
    pub const fn bloom_filter_size_max(&self) -> u32 {
        self.bloom_filter_size_max
    }
}

impl Default for Limits {
    fn default() -> Self {
        Self::new()
    }
}
