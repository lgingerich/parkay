//! Explicit options for reading one column chunk.

use super::layout::DictionaryCodeWidth;
use crate::read::pruning::FloatOrder;

/// Output buffer layout for variable-width `BYTE_ARRAY` columns (`Binary` / `Utf8`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum BinaryLayout {
    /// 32-bit little-endian `i32` offsets + contiguous bytes (Arrow `Binary` / `Utf8`).
    #[default]
    Offsets32,
    /// 64-bit little-endian `i64` offsets + contiguous bytes (Arrow `LargeBinary` / `LargeUtf8`).
    Offsets64,
    /// 16-byte German-style views (`len <= 12` inline, `len > 12` prefix + buffer index +
    /// offset) in [`ColumnOutput::with_views`](super::ColumnOutput::with_views) and
    /// out-of-line bytes in `values` (Arrow `BinaryView` / `Utf8View`).
    View,
}

impl BinaryLayout {
    /// Bytes per slot in the secondary metadata buffer (`4` for `Offsets32`, `8` for
    /// `Offsets64`, `16` for `View`).
    pub(super) const fn slot_size(self) -> usize {
        match self {
            Self::Offsets32 => 4,
            Self::Offsets64 => 8,
            Self::View => 16,
        }
    }

    /// Leading slot count in the secondary metadata buffer (`1` for offset arrays, `0` for
    /// 16-byte views).
    pub(super) const fn leading_slots(self) -> usize {
        match self {
            Self::Offsets32 | Self::Offsets64 => 1,
            Self::View => 0,
        }
    }

    /// Total metadata buffer bytes required to hold `slot_count` slots.
    pub(super) const fn buffer_size(self, slot_count: u64) -> u64 {
        (slot_count + self.leading_slots() as u64) * self.slot_size() as u64
    }

    /// Maximum additional slots that fit in a metadata buffer of `buffer_bytes` given
    /// `total_slots_used` slots already written.
    pub(super) const fn slot_capacity(self, buffer_bytes: usize, total_slots_used: usize) -> usize {
        (buffer_bytes / self.slot_size())
            .saturating_sub(total_slots_used.saturating_add(self.leading_slots()))
    }
}

/// Choices a caller makes when starting to read a column chunk with
/// [`ColumnReader::begin`](super::ColumnReader::begin).
#[expect(
    clippy::struct_excessive_bools,
    reason = "public column read options bag with independent boolean flags"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadOptions {
    verify_checksums: bool,
    validate_utf8: bool,
    dictionary_codes: bool,
    min_dictionary_code_width: DictionaryCodeWidth,
    encoded_pushdown: bool,
    binary_layout: BinaryLayout,
    float_order: FloatOrder,
}

impl ReadOptions {
    /// The default options: page CRC-32 checksums are verified whenever a page header
    /// carries one, `BYTE_ARRAY` values are read as raw bytes with 32-bit offsets without
    /// UTF-8 validation, dictionary-encoded pages are materialized into values, encoded
    /// predicate pushdown is enabled, and floating-point predicates use
    /// [`FloatOrder::Sql`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            verify_checksums: true,
            validate_utf8: false,
            dictionary_codes: false,
            min_dictionary_code_width: DictionaryCodeWidth::U8,
            encoded_pushdown: true,
            binary_layout: BinaryLayout::Offsets32,
            float_order: FloatOrder::Sql,
        }
    }

    /// Sets whether a page's CRC-32 checksum is verified when its header carries one.
    ///
    /// On by default. Turning this off skips hashing page bytes when the caller trusts
    /// storage or wants to read past a corrupt checksum.
    #[must_use]
    pub const fn with_verify_checksums(mut self, verify_checksums: bool) -> Self {
        self.verify_checksums = verify_checksums;
        self
    }

    /// Whether a page's CRC-32 checksum is verified when its header carries one.
    #[must_use]
    pub const fn verify_checksums(&self) -> bool {
        self.verify_checksums
    }

    /// Sets whether decoded `BYTE_ARRAY` values are validated as UTF-8.
    ///
    /// Off by default (raw binary). Turn this on when reading `UTF8` / `STRING` columns
    /// so every decoded non-null value is checked with `simdutf8` and invalid UTF-8 fails
    /// with [`PageReadError::InvalidUtf8`](super::PageReadError::InvalidUtf8). For dictionary
    /// chunks, validation runs once on the dictionary page rather than per output row.
    /// Ignored for fixed-width columns.
    #[must_use]
    pub const fn with_validate_utf8(mut self, validate_utf8: bool) -> Self {
        self.validate_utf8 = validate_utf8;
        self
    }

    /// Whether decoded `BYTE_ARRAY` values are validated as UTF-8.
    #[must_use]
    pub const fn validate_utf8(&self) -> bool {
        self.validate_utf8
    }

    /// Requests compact dictionary codes instead of materialized values when the chunk's
    /// footer `encoding_stats` prove every data page is dictionary-encoded
    /// ([`Chunk::is_dictionary_encoded`](super::Chunk::is_dictionary_encoded)).
    ///
    /// Off by default. When enabled and the chunk is all-dictionary-encoded,
    /// [`ColumnReader::is_dictionary_codes`](super::ColumnReader::is_dictionary_codes)
    /// returns `true`: the caller decodes the dictionary page once via
    /// [`ColumnReader::read_dictionary`](super::ColumnReader::read_dictionary), then
    /// reads narrow unsigned integer codes (`u8`, `u16`, or `u32`, reported by
    /// [`ColumnReader::dictionary_code_width`](super::ColumnReader::dictionary_code_width))
    /// from [`ColumnReader::read`](super::ColumnReader::read). If the chunk is not
    /// proven all-dictionary-encoded, the reader falls back to materialized values.
    #[must_use]
    pub const fn with_dictionary_codes(mut self, dictionary_codes: bool) -> Self {
        self.dictionary_codes = dictionary_codes;
        self
    }

    /// Whether dictionary codes were requested.
    #[must_use]
    pub const fn dictionary_codes(&self) -> bool {
        self.dictionary_codes
    }

    /// Sets the minimum unsigned integer width (`U8`, `U16`, or `U32`) emitted for
    /// dictionary codes when [`with_dictionary_codes`](Self::with_dictionary_codes) is
    /// active.
    ///
    /// Defaults to [`DictionaryCodeWidth::U8`], which selects the narrowest width that
    /// fits every dictionary index. Setting a wider minimum (such as
    /// [`DictionaryCodeWidth::U16`] or [`DictionaryCodeWidth::U32`]) lets callers
    /// targeting a wider integer key type unpack directly into that width in one SIMD
    /// pass without a separate widening copy. When the dictionary has more entries than
    /// `min_dictionary_code_width` can represent, the reader widens automatically to the
    /// narrowest width that fits the dictionary rather than truncating.
    #[must_use]
    pub const fn with_min_dictionary_code_width(
        mut self,
        min_dictionary_code_width: DictionaryCodeWidth,
    ) -> Self {
        self.min_dictionary_code_width = min_dictionary_code_width;
        self
    }

    /// Minimum unsigned integer code width selected for dictionary-codes reads.
    #[must_use]
    pub const fn min_dictionary_code_width(&self) -> DictionaryCodeWidth {
        self.min_dictionary_code_width
    }

    /// Sets the output buffer layout for `BYTE_ARRAY` columns (other than decimals).
    ///
    /// Defaults to [`BinaryLayout::Offsets32`] (32-bit `i32` offsets). Ignored for
    /// fixed-width and boolean columns.
    #[must_use]
    pub const fn with_binary_layout(mut self, binary_layout: BinaryLayout) -> Self {
        self.binary_layout = binary_layout;
        self
    }

    /// Output buffer layout selected for `BYTE_ARRAY` columns.
    #[must_use]
    pub const fn binary_layout(&self) -> BinaryLayout {
        self.binary_layout
    }

    /// Enables or disables encoded pushdown during filtering and selective reads.
    ///
    /// On by default. When `false`, value predicates bypass encoding-native pushdown
    /// kernels (including dictionary bitsets and run-level filters) and evaluate through
    /// the canonical materialized block path instead.
    #[must_use]
    pub const fn with_encoded_pushdown(mut self, encoded_pushdown: bool) -> Self {
        self.encoded_pushdown = encoded_pushdown;
        self
    }

    /// Whether encoded pushdown is enabled.
    #[must_use]
    pub const fn encoded_pushdown(&self) -> bool {
        self.encoded_pushdown
    }

    /// Sets the floating-point comparison semantics (`FLOAT`, `DOUBLE`, `FLOAT16`) used
    /// by [`ColumnReader::filter`](super::ColumnReader::filter) and
    /// [`ColumnReader::filter_indexed`](super::ColumnReader::filter_indexed).
    ///
    /// Defaults to [`FloatOrder::Sql`].
    #[must_use]
    pub const fn with_float_order(mut self, float_order: FloatOrder) -> Self {
        self.float_order = float_order;
        self
    }

    /// Floating-point comparison semantics selected for predicate filtering.
    #[must_use]
    pub const fn float_order(&self) -> FloatOrder {
        self.float_order
    }
}

impl Default for ReadOptions {
    fn default() -> Self {
        Self::new()
    }
}
