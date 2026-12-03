//! What a read takes and gives back: the chunk's bytes, the caller's buffers, and how
//! far a call got.

/// Some bytes of the file, and where in the file they start.
///
/// A caller usually fetches a column chunk's whole range and passes it to every call.
/// A reader keeps positions in the file, never a reference to these bytes, so the same
/// bytes must be passed again while a chunk is being read.
#[derive(Debug, Clone, Copy)]
pub struct ChunkBytes<'a> {
    data: &'a [u8],
    offset: u64,
}

impl<'a> ChunkBytes<'a> {
    /// `data` is the bytes of the file starting at `offset`.
    #[must_use]
    pub const fn new(data: &'a [u8], offset: u64) -> Self {
        Self { data, offset }
    }

    /// The bytes held from `position` in the file onward. Empty when `position` is
    /// outside them.
    pub(super) fn from(&self, position: u64) -> &'a [u8] {
        position
            .checked_sub(self.offset)
            .and_then(|start| usize::try_from(start).ok())
            .and_then(|start| self.data.get(start..))
            .unwrap_or(&[])
    }
}

/// One optional ancestor struct's validity bitmap filled in the same pass as a leaf
/// column's definition levels when attached to [`ColumnOutput`] via
/// [`ColumnOutput::with_ancestors`].
///
/// Bit `i` (LSB-first) is `1` when row `i`'s definition level is at least
/// [`threshold`](Self::threshold), and `0` otherwise. For an optional struct group in
/// the schema, its threshold is that group node's
/// [`Node::definition_level_max`](crate::metadata::Node::definition_level_max) (in
/// `1..=chunk.definition_level_max()`).
///
/// Each [`ColumnReader::read`](super::ColumnReader::read) call appends at the leaf
/// [`ColumnOutput::row_count`] and accumulates [`null_count`](Self::null_count) across
/// calls into the same batch.
#[derive(Debug)]
pub struct AncestorValidity<'a> {
    pub(super) threshold: u8,
    pub(super) bitmap: &'a mut [u8],
    pub(super) null_count: u32,
}

impl<'a> AncestorValidity<'a> {
    /// Creates an ancestor validity output for optional ancestor threshold `threshold`
    /// (`1..=chunk.definition_level_max()`), writing into `bitmap`.
    #[must_use]
    pub const fn new(threshold: u8, bitmap: &'a mut [u8]) -> Self {
        Self {
            threshold,
            bitmap,
            null_count: 0,
        }
    }

    /// The definition-level threshold at or above which a row is valid for this ancestor.
    #[must_use]
    pub const fn threshold(&self) -> u8 {
        self.threshold
    }

    /// The number of null rows (`definition_level < threshold`) written so far.
    #[must_use]
    pub const fn null_count(&self) -> u32 {
        self.null_count
    }
}

/// The caller's buffers for one batch of one column.
///
/// The buffers follow Arrow's physical layout and are plain bytes:
/// - Fixed-width values are packed back to back, little-endian (a null row's value bytes
///   are unspecified).
/// - `BOOLEAN` values ([`ValuesLayout::Bitmap`](super::ValuesLayout::Bitmap)) are one bit
///   per row, least significant bit first, as validity is: `row_count.div_ceil(8)` bytes.
///   Each read writes its rows' bits from bit [`row_count`](Self::row_count) on and keeps
///   the bits of the rows before it, whatever bit a read starts at. A null row's bit is
///   unspecified.
/// - Variable-width (`BYTE_ARRAY`) values pack every string's bytes back to back into
///   `values` alongside `rows + 1` 32-bit little-endian signed offsets attached via
///   [`with_offsets`](Self::with_offsets). A null row repeats the previous offset. One
///   batch holds at most `i32::MAX` bytes of string data.
/// - Validity, when provided via [`with_validity`](Self::with_validity), is one bit per
///   row, least significant bit first (`1` = present, `0` = null).
/// - Optional ancestor struct validity bitmaps, when attached via
///   [`with_ancestors`](Self::with_ancestors), are filled in the same pass over
///   definition levels.
///
/// Each read appends after the rows already written, so one batch can be filled from
/// several pages, calls, or column chunks.
#[derive(Debug)]
pub struct ColumnOutput<'a, 'b> {
    pub(super) values: &'a mut [u8],
    pub(super) offsets: Option<&'a mut [u8]>,
    pub(super) validity: Option<&'a mut [u8]>,
    pub(super) ancestors: &'a mut [AncestorValidity<'b>],
    pub(super) row_count: u32,
    pub(super) null_count: u32,
    pub(super) values_size: u64,
}

impl<'a> ColumnOutput<'a, 'static> {
    /// An empty batch that writes values into `values`, with no offsets, validity, or
    /// ancestor validity buffers.
    ///
    /// For a variable-width (`BYTE_ARRAY`) column, attach a 32-bit offsets buffer with
    /// [`with_offsets`](Self::with_offsets). For a nullable column, attach a validity
    /// buffer with [`with_validity`](Self::with_validity). For optional ancestor structs,
    /// attach ancestor validity bitmaps with [`with_ancestors`](Self::with_ancestors).
    #[must_use]
    pub const fn new(values: &'a mut [u8]) -> Self {
        Self {
            values,
            offsets: None,
            validity: None,
            ancestors: &mut [],
            row_count: 0,
            null_count: 0,
            values_size: 0,
        }
    }
}

impl<'a, 'b> ColumnOutput<'a, 'b> {
    /// Attaches a 32-bit little-endian offsets buffer (`(rows + 1) * 4` bytes) for a
    /// variable-width (`BYTE_ARRAY`) column.
    ///
    /// Ignored for fixed-width columns.
    #[must_use]
    pub const fn with_offsets(mut self, offsets: &'a mut [u8]) -> Self {
        self.offsets = Some(offsets);
        self
    }

    /// Attaches a validity bitmap buffer (one bit per row, LSB-first, `1` = present).
    ///
    /// Validity is always written whenever a validity buffer is passed, including when a
    /// page or required column has zero nulls. Check [`null_count`](Self::null_count) or
    /// [`Progress::null_count`] to drop an all-valid bitmap.
    #[must_use]
    pub const fn with_validity(mut self, validity: &'a mut [u8]) -> Self {
        self.validity = Some(validity);
        self
    }

    /// Attaches optional ancestor struct validity outputs filled in the same pass over
    /// definition levels as the leaf column.
    ///
    /// Every entry's threshold must be in `1..=chunk.definition_level_max()`, and every
    /// bitmap must hold `row_count() + requested_rows` bits.
    #[must_use]
    pub const fn with_ancestors<'c>(
        self,
        ancestors: &'a mut [AncestorValidity<'c>],
    ) -> ColumnOutput<'a, 'c> {
        ColumnOutput {
            values: self.values,
            offsets: self.offsets,
            validity: self.validity,
            ancestors,
            row_count: self.row_count,
            null_count: self.null_count,
            values_size: self.values_size,
        }
    }

    /// The attached optional ancestor validity outputs.
    #[must_use]
    pub const fn ancestors(&self) -> &[AncestorValidity<'b>] {
        self.ancestors
    }

    /// The number of rows written so far.
    #[must_use]
    pub const fn row_count(&self) -> u32 {
        self.row_count
    }

    /// The number of null rows written so far.
    #[must_use]
    pub const fn null_count(&self) -> u32 {
        self.null_count
    }

    /// The bytes at the front of the `values` buffer that hold the rows written so far.
    ///
    /// For a bitmap ([`ValuesLayout::Bitmap`](super::ValuesLayout::Bitmap)) that is
    /// `row_count().div_ceil(8)`, however many calls wrote the rows.
    #[must_use]
    pub const fn values_size(&self) -> u64 {
        self.values_size
    }
}

/// How far one call got.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Progress {
    pub(super) row_count: u32,
    pub(super) null_count: u32,
    pub(super) stopped: Stopped,
}

impl Progress {
    /// The progress of a call that stopped before reading or skipping any row.
    pub(super) const fn stopped_at(stopped: Stopped) -> Self {
        Self {
            row_count: 0,
            null_count: 0,
            stopped,
        }
    }

    /// The number of rows the call read or skipped.
    #[must_use]
    pub const fn row_count(&self) -> u32 {
        self.row_count
    }

    /// The number of null rows the call read. Always `0` for required columns and for
    /// [`ColumnReader::skip`](super::ColumnReader::skip).
    #[must_use]
    pub const fn null_count(&self) -> u32 {
        self.null_count
    }

    /// Why the call returned.
    #[must_use]
    pub const fn stopped(&self) -> Stopped {
        self.stopped
    }
}

/// Why a call returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stopped {
    /// Every row asked for was read or skipped.
    Done,
    /// The column chunk has no more rows.
    ChunkEnd,
    /// The bytes passed do not hold what comes next. Fetch the bytes of the file from
    /// `start` up to, but not including, `end`, and call again with bytes that hold
    /// them. The rows the call did get through are kept.
    MissingBytes {
        /// Offset in the file of the first byte needed.
        start: u64,
        /// Offset in the file of the byte after the last one needed.
        end: u64,
    },
    /// The variable-width `values` buffer has no room for the next string bytes (or
    /// appending them would exceed the 32-bit offset limit of `i32::MAX` bytes).
    ///
    /// Any rows already written in this call are kept. Flush the batch into a fresh
    /// buffer—or grow the `values` buffer if [`ColumnOutput::values_size`] plus `needed`
    /// stays within `i32::MAX`—and call again.
    OutputFull {
        /// Value bytes needed for the unread rows remaining in the current page, always
        /// at least the next value's byte length and at most `i32::MAX`. A
        /// dictionary-encoded page gives only the next value's length: its rows' lengths
        /// are found only by looking each one up.
        needed: u32,
    },
}
