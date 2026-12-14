//! What a read takes and gives back: the chunk's bytes, the caller's buffers, and how
//! far a call got.

use std::sync::Arc;

use super::chunk::repeated_definition_level;
use crate::metadata::Node;
use crate::types::Repetition;

/// A shared reference to a decompressed Parquet page's values section, backing
/// out-of-line 16-byte German-style views (`BinaryLayout::View`) without copying string
/// bytes out of the reader's scratch buffer.
///
/// Dropping every `OwnedViewBuffer` referencing a page lets
/// [`ColumnReader`](super::ColumnReader) reuse its scratch allocation in place on
/// subsequent pages.
#[derive(Debug, Clone)]
pub struct OwnedViewBuffer {
    bytes: Arc<Vec<u8>>,
    offset: u32,
    len: u32,
}

impl OwnedViewBuffer {
    /// Creates an owned view buffer over `bytes[offset..offset + len]`.
    pub(super) const fn new(bytes: Arc<Vec<u8>>, offset: u32, len: u32) -> Self {
        Self { bytes, offset, len }
    }

    /// Returns whether this buffer references the exact same `scratch` allocation and byte
    /// range `(offset, len)`.
    pub(super) fn matches_scratch(&self, scratch: &Arc<Vec<u8>>, offset: u32, len: u32) -> bool {
        Arc::ptr_eq(&self.bytes, scratch) && self.offset == offset && self.len == len
    }

    /// The values-section bytes referenced by out-of-line views pointing to this buffer.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        let start = self.offset as usize;
        let end = start + self.len as usize;
        &self.bytes[start..end]
    }

    /// Byte length of the referenced values section.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Whether the referenced values section is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl AsRef<[u8]> for OwnedViewBuffer {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

/// Backing buffer for zero-copy `PLAIN` `ByteView` (`BinaryLayout::View`) decoding,
/// pushed into the caller's `Vec<ViewBuffer>` via
/// [`ColumnOutput::with_view_page_buffers`].
#[derive(Debug, Clone)]
pub enum ViewBuffer {
    /// Shared reference to a decompressed page in `ColumnReader`'s scratch buffer.
    Owned(OwnedViewBuffer),
    /// Uncompressed page values stored directly in the caller's [`ChunkBytes`] at
    /// `offset..offset + len` (in Parquet file coordinates).
    Stored {
        /// Starting byte offset in the Parquet file.
        offset: u64,
        /// Byte length of the values section.
        len: u32,
    },
}

impl ViewBuffer {
    /// Creates an owned view buffer over `bytes[offset..offset + len]`.
    pub(super) const fn owned(bytes: Arc<Vec<u8>>, offset: u32, len: u32) -> Self {
        Self::Owned(OwnedViewBuffer::new(bytes, offset, len))
    }

    /// Creates a stored view buffer referencing `offset..offset + len` in the caller's
    /// chunk bytes.
    pub(super) const fn stored(offset: u64, len: u32) -> Self {
        Self::Stored { offset, len }
    }

    /// Returns whether this buffer references the exact same `scratch` allocation and byte
    /// range `(offset, len)`.
    pub(super) fn matches_scratch(&self, scratch: &Arc<Vec<u8>>, offset: u32, len: u32) -> bool {
        match self {
            Self::Owned(owned) => owned.matches_scratch(scratch, offset, len),
            Self::Stored { .. } => false,
        }
    }

    /// Returns whether this buffer references the exact same stored file range
    /// `(offset, len)`.
    pub(super) const fn matches_stored(&self, offset: u64, len: u32) -> bool {
        match self {
            Self::Stored {
                offset: cur_offset,
                len: cur_len,
            } => *cur_offset == offset && *cur_len == len,
            Self::Owned(_) => false,
        }
    }

    /// Resolves the referenced values-section bytes, slicing `chunk` for
    /// [`Self::Stored`] buffers. Returns `None` only if a [`Self::Stored`] range is not
    /// covered by `chunk`.
    #[must_use]
    pub fn as_slice_in<'a>(&'a self, chunk: ChunkBytes<'a>) -> Option<&'a [u8]> {
        match self {
            Self::Owned(owned) => Some(owned.as_slice()),
            Self::Stored { offset, len } => chunk.slice(*offset, *len as usize),
        }
    }

    /// Byte length of the referenced values section.
    #[must_use]
    pub const fn len(&self) -> usize {
        match self {
            Self::Owned(owned) => owned.len(),
            Self::Stored { len, .. } => *len as usize,
        }
    }

    /// Whether the referenced values section is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Optional sink for zero-copy `PLAIN` `ByteView` page buffers, lent to a page step.
pub(super) struct ViewPageSink<'a> {
    pub(super) buffers: &'a mut Vec<ViewBuffer>,
    pub(super) base_index: u32,
}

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

    /// Returns the exact `len`-byte slice starting at file `position`, or `None` if this
    /// buffer does not cover `position..position + len`.
    #[must_use]
    pub fn slice(&self, position: u64, len: usize) -> Option<&'a [u8]> {
        let start = usize::try_from(position.checked_sub(self.offset)?).ok()?;
        let end = start.checked_add(len)?;
        self.data.get(start..end)
    }
}

/// Which buffer an [`AncestorOutput`] fills and the schema levels that drive it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AncestorKind {
    /// The validity bitmap of an optional group at `depth`.
    Validity {
        /// Repeated fields on the group's path (`0` for top-level optional structs).
        depth: u8,
        /// `D_depth`: the definition level at which an entry opens a slot at `depth`
        /// (`0` at depth 0).
        slot_definition_level: u8,
        /// The definition level at or above which a slot is valid
        /// (`node.definition_level_max()`).
        threshold: u8,
    },
    /// The 32-bit (`large = false`) or 64-bit (`large = true`) offsets of a repeated field
    /// at `parent_depth + 1` (`depth >= 1`).
    Offsets {
        /// Depth of the parent slots this buffer is indexed by (`child_depth - 1`).
        parent_depth: u8,
        /// `D_{parent_depth}`: the definition level at which an entry opens a parent
        /// slot (`0` at depth 0).
        parent_definition_level: u8,
        /// `D_{parent_depth + 1}`: the definition level at which an entry opens a child
        /// slot (`node.definition_level_max()`).
        child_definition_level: u8,
        /// `false` for 32-bit `i32` offsets (Arrow `List`), `true` for 64-bit `i64`
        /// offsets (Arrow `LargeList`).
        large: bool,
    },
    /// Constructed by [`AncestorOutput::offsets`] for a node that is not repeated;
    /// rejected by `BatchTarget::reserve` with `ReadError::InvalidAncestor`.
    InvalidOffsets {
        /// The non-repeated node's `definition_level_max()`, reported in
        /// `ReadError::InvalidAncestor`.
        threshold: u8,
    },
}

/// Saved counts of an [`AncestorOutput`], used to resume a batch after dropping the
/// buffer borrow to grow a [`Vec<u8>`] on [`Stopped::OutputFull`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[expect(
    clippy::struct_field_names,
    reason = "every field counts something, and the qualifier goes last in a name"
)]
pub struct AncestorState {
    /// Slots written: bits of a validity bitmap, or offsets before the trailing one.
    pub(super) slot_count: u32,
    /// Null slots written to a validity bitmap. Always `0` for offsets.
    pub(super) null_count: u32,
    /// Child slots counted so far by an offsets buffer (its trailing offset). Always `0`
    /// for validity bitmaps.
    pub(super) child_count: u32,
}

impl AncestorState {
    /// The slots written to this ancestor buffer so far.
    #[must_use]
    pub const fn slot_count(self) -> u32 {
        self.slot_count
    }

    /// The null slots written to this ancestor buffer so far. Always `0` for offsets.
    #[must_use]
    pub const fn null_count(self) -> u32 {
        self.null_count
    }
}

/// The buffer one of a leaf's ancestors in the schema owns, filled in the same pass as
/// the leaf's levels when attached to [`ColumnOutput`] via
/// [`ColumnOutput::with_ancestors`].
///
/// All constructors take the ancestor's schema [`Node`] and read its levels from it, so
/// no level can be given for the wrong node. The reader cannot check that the node is an
/// ancestor of the leaf being read (or the leaf itself); a node that is not gives wrong
/// but in-bounds output. Its levels are checked against the chunk's
/// ([`ReadError::InvalidAncestor`](crate::errors::ReadError::InvalidAncestor)).
///
/// - [`validity`](Self::validity): an optional group's validity bitmap, one bit a slot
///   at the group's depth, least significant bit first. Bit `i` is `1` when slot `i`'s
///   definition level is at least the group's
///   [`Node::definition_level_max`](crate::metadata::Node::definition_level_max). For a
///   column without repetition a slot is a row.
/// - [`offsets`](Self::offsets): a repeated field's 32-bit little-endian signed offsets
///   (Arrow `List`), one per slot of the depth above it, plus one.
/// - [`large_offsets`](Self::large_offsets): a repeated field's 64-bit little-endian
///   signed offsets (Arrow `LargeList`), one per slot of the depth above it, plus one.
///
/// Each [`ColumnReader::read`](super::ColumnReader::read) call appends after the slots
/// already written and accumulates [`slot_count`](Self::slot_count) and
/// [`null_count`](Self::null_count) across calls into the same batch.
#[derive(Debug)]
pub struct AncestorOutput<'a> {
    pub(super) buffer: &'a mut [u8],
    pub(super) kind: AncestorKind,
    pub(super) state: AncestorState,
}

impl<'a> AncestorOutput<'a> {
    /// The validity bitmap of the optional group `node`, at any depth, written into
    /// `bitmap`.
    #[must_use]
    pub fn validity(node: Node<'_>, bitmap: &'a mut [u8]) -> Self {
        Self {
            buffer: bitmap,
            kind: AncestorKind::Validity {
                depth: node.repetition_level_max(),
                slot_definition_level: repeated_definition_level(node),
                threshold: node.definition_level_max(),
            },
            state: AncestorState::default(),
        }
    }

    /// The 32-bit offsets (Arrow `List`) of the repeated field `node`, which may be the
    /// leaf itself, written into `offsets`.
    #[must_use]
    pub fn offsets(node: Node<'_>, offsets: &'a mut [u8]) -> Self {
        Self::offsets_with_width(node, offsets, false)
    }

    /// The 64-bit offsets (Arrow `LargeList`) of the repeated field `node`, which may be
    /// the leaf itself, written into `offsets`.
    #[must_use]
    pub fn large_offsets(node: Node<'_>, offsets: &'a mut [u8]) -> Self {
        Self::offsets_with_width(node, offsets, true)
    }

    fn offsets_with_width(node: Node<'_>, offsets: &'a mut [u8], large: bool) -> Self {
        let kind = if node.repetition() == Some(Repetition::Repeated)
            && let Some(parent_depth) = node.repetition_level_max().checked_sub(1)
        {
            AncestorKind::Offsets {
                parent_depth,
                // The slots of the depth above: those of the repeated field above this one.
                parent_definition_level: node.parent().map_or(0, repeated_definition_level),
                child_definition_level: node.definition_level_max(),
                large,
            }
        } else {
            AncestorKind::InvalidOffsets {
                threshold: node.definition_level_max(),
            }
        };
        Self {
            buffer: offsets,
            kind,
            state: AncestorState::default(),
        }
    }

    /// A validity bitmap at depth 0 with `threshold`, for unit tests that have no schema.
    #[cfg(test)]
    pub(super) const fn validity_at(threshold: u8, bitmap: &'a mut [u8]) -> Self {
        Self {
            buffer: bitmap,
            kind: AncestorKind::Validity {
                depth: 0,
                slot_definition_level: 0,
                threshold,
            },
            state: AncestorState {
                slot_count: 0,
                null_count: 0,
                child_count: 0,
            },
        }
    }

    /// Whether this buffer is indexed by top-level rows (depth 0): a depth-0 validity
    /// bitmap, or the offsets of a depth-1 repeated node.
    pub(super) const fn is_row_indexed(&self) -> bool {
        match self.kind {
            AncestorKind::Validity { depth, .. } => depth == 0,
            AncestorKind::Offsets { parent_depth, .. } => parent_depth == 0,
            AncestorKind::InvalidOffsets { .. } => false,
        }
    }

    /// The validity threshold of a validity ancestor (`0` for non-validity kinds, which
    /// are rejected before non-repeated level decoding runs).
    #[inline]
    pub(super) const fn validity_threshold(&self) -> u8 {
        match self.kind {
            AncestorKind::Validity { threshold, .. } => threshold,
            AncestorKind::Offsets { .. } | AncestorKind::InvalidOffsets { .. } => {
                debug_assert!(false, "validity_threshold called on non-validity ancestor");
                0
            }
        }
    }

    /// The slots written to this buffer so far: bits of a validity bitmap, or offsets
    /// after the leading one.
    #[must_use]
    pub const fn slot_count(&self) -> u32 {
        self.state.slot_count
    }

    /// The null slots (definition level below the node's) written so far. Always `0` for
    /// offsets.
    #[must_use]
    pub const fn null_count(&self) -> u32 {
        self.state.null_count
    }

    /// Captures the counts written to this ancestor buffer so the caller can drop the
    /// borrow, grow its backing buffer, and resume with [`with_state`](Self::with_state).
    #[must_use]
    pub const fn state(&self) -> AncestorState {
        self.state
    }

    /// Restores counts captured by [`state`](Self::state) onto a grown buffer holding the
    /// previously written bytes.
    #[must_use]
    pub const fn with_state(mut self, state: AncestorState) -> Self {
        self.state = state;
        self
    }
}

/// Saved counts of a [`ColumnOutput`], used to resume a batch after dropping the buffer
/// borrows to grow a [`Vec<u8>`] on [`Stopped::OutputFull`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OutputState {
    row_count: u32,
    slot_count: u32,
    null_count: u32,
    values_size: u64,
}

impl OutputState {
    /// Whole rows written so far.
    #[must_use]
    pub const fn row_count(self) -> u32 {
        self.row_count
    }

    /// Leaf slots written so far.
    #[must_use]
    pub const fn slot_count(self) -> u32 {
        self.slot_count
    }

    /// Null leaf slots written so far.
    #[must_use]
    pub const fn null_count(self) -> u32 {
        self.null_count
    }

    /// Value bytes written so far.
    #[must_use]
    pub const fn values_size(self) -> u64 {
        self.values_size
    }

    /// Returns a copy of this state with `values_size` replaced.
    ///
    /// Useful with [`BinaryLayout::View`](super::BinaryLayout::View) multi-buffer streaming:
    /// freeze the full data buffer, reset `values_size` to `0`, increment
    /// [`ColumnOutput::with_view_buffer_index`], and resume without copying old data bytes.
    #[must_use]
    pub const fn with_values_size(mut self, values_size: u64) -> Self {
        self.values_size = values_size;
        self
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
/// - Variable-width (`BYTE_ARRAY`) values follow the chunk's
///   [`BinaryLayout`](super::BinaryLayout):
///   - `Offsets32` (default): `values` packs bytes back to back alongside `slots + 1`
///     32-bit little-endian signed offsets via [`with_offsets`](Self::with_offsets)
///     (at most `i32::MAX` bytes per batch). A null slot repeats the previous offset.
///   - `Offsets64`: `values` packs bytes back to back alongside `slots + 1` 64-bit
///     little-endian signed offsets via [`with_offsets`](Self::with_offsets).
///   - `View`: `slots` 16-byte German-style views via [`with_views`](Self::with_views);
///     values `<= 12` bytes are inlined and longer values are appended to `values` and
///     referenced by `(view_buffer_index, offset)`. Null views are zeroed.
/// - Validity, when provided via [`with_validity`](Self::with_validity), is one bit per
///   row, least significant bit first (`1` = present, `0` = null).
/// - Ancestors' buffers, when attached via [`with_ancestors`](Self::with_ancestors), are
///   filled in the same pass over the levels.
///
/// Each read appends after the rows already written, so one batch can be filled from
/// several pages, calls, or column chunks.
#[derive(Debug)]
pub struct ColumnOutput<'a, 'b> {
    pub(super) values: &'a mut [u8],
    pub(super) offsets: Option<&'a mut [u8]>,
    pub(super) validity: Option<&'a mut [u8]>,
    pub(super) ancestors: &'a mut [AncestorOutput<'b>],
    pub(super) row_count: u32,
    pub(super) slot_count: u32,
    pub(super) null_count: u32,
    pub(super) values_size: u64,
    pub(super) view_buffer_index: u32,
    pub(super) view_page_buffers: Option<&'a mut Vec<ViewBuffer>>,
    pub(super) view_page_buffer_base: u32,
}

impl<'a> ColumnOutput<'a, 'static> {
    /// An empty batch that writes values into `values`, with no offsets, validity, or
    /// ancestor buffers.
    ///
    /// For a variable-width (`BYTE_ARRAY`) column, attach an offsets buffer with
    /// [`with_offsets`](Self::with_offsets) or a 16-byte views buffer with
    /// [`with_views`](Self::with_views). For a nullable column, attach a validity
    /// buffer with [`with_validity`](Self::with_validity). For a leaf inside optional
    /// groups, attach their validity bitmaps with [`with_ancestors`](Self::with_ancestors).
    #[must_use]
    pub const fn new(values: &'a mut [u8]) -> Self {
        Self {
            values,
            offsets: None,
            validity: None,
            ancestors: &mut [],
            row_count: 0,
            slot_count: 0,
            null_count: 0,
            values_size: 0,
            view_buffer_index: 0,
            view_page_buffers: None,
            view_page_buffer_base: 0,
        }
    }
}

impl<'a, 'b> ColumnOutput<'a, 'b> {
    /// Attaches a 32-bit (`(rows + 1) * 4` bytes) or 64-bit (`(rows + 1) * 8` bytes)
    /// little-endian offsets buffer for a variable-width (`BYTE_ARRAY`) column.
    ///
    /// Ignored for fixed-width columns.
    #[must_use]
    pub const fn with_offsets(mut self, offsets: &'a mut [u8]) -> Self {
        self.offsets = Some(offsets);
        self
    }

    /// Attaches a 16-byte German-style views buffer (`rows * 16` bytes) for a
    /// `BYTE_ARRAY` column read with [`BinaryLayout::View`](super::BinaryLayout::View).
    ///
    /// Out-of-line bytes (`len > 12`) are appended into `values`; inline values
    /// (`len <= 12`) are stored directly in `views`.
    #[must_use]
    pub const fn with_views(mut self, views: &'a mut [u8]) -> Self {
        self.offsets = Some(views);
        self
    }

    /// Sets the `buffer_index` written into out-of-line 16-byte views (`len > 12`) when
    /// reading with [`BinaryLayout::View`](super::BinaryLayout::View). Defaults to `0`.
    #[must_use]
    pub const fn with_view_buffer_index(mut self, buffer_index: u32) -> Self {
        self.view_buffer_index = buffer_index;
        self
    }

    /// Attaches a sink for shared decompressed page buffers used by zero-copy `PLAIN`
    /// [`BinaryLayout::View`](super::BinaryLayout::View) decoding.
    ///
    /// Out-of-line views (`len > 12`) reference pushed [`ViewBuffer`]s at buffer indices
    /// `base_index + i` instead of copying string bytes into `values`.
    #[must_use]
    pub const fn with_view_page_buffers(
        mut self,
        buffers: &'a mut Vec<ViewBuffer>,
        base_index: u32,
    ) -> Self {
        self.view_page_buffers = Some(buffers);
        self.view_page_buffer_base = base_index;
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

    /// Attaches the buffers of the leaf's ancestors, filled in the same pass over the
    /// levels as the leaf.
    ///
    /// Every entry's levels must be within the chunk's. Row-indexed ancestors (depth-0
    /// validity bitmaps and depth-1 offsets) must hold `row_count() + requested_rows`
    /// slots up front; nested ancestors stop with [`Stopped::OutputFull`] when full.
    #[must_use]
    pub const fn with_ancestors<'c>(
        self,
        ancestors: &'a mut [AncestorOutput<'c>],
    ) -> ColumnOutput<'a, 'c> {
        ColumnOutput {
            values: self.values,
            offsets: self.offsets,
            validity: self.validity,
            ancestors,
            row_count: self.row_count,
            slot_count: self.slot_count,
            null_count: self.null_count,
            values_size: self.values_size,
            view_buffer_index: self.view_buffer_index,
            view_page_buffers: self.view_page_buffers,
            view_page_buffer_base: self.view_page_buffer_base,
        }
    }

    /// The attached ancestors' buffers.
    #[must_use]
    pub const fn ancestors(&self) -> &[AncestorOutput<'b>] {
        self.ancestors
    }

    /// The number of whole rows written so far.
    #[must_use]
    pub const fn row_count(&self) -> u32 {
        self.row_count
    }

    /// The number of leaf slots written so far: the length of the values, the leaf
    /// validity, and a string leaf's offsets. For a column without repetition every slot
    /// is a row, and this is [`row_count`](Self::row_count).
    #[must_use]
    pub const fn slot_count(&self) -> u32 {
        self.slot_count
    }

    /// The number of null leaf slots written so far (for a column without repetition, null
    /// rows).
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

    /// Captures the counts written to this batch so the caller can drop the buffer
    /// borrows, grow a backing buffer on [`Stopped::OutputFull`], and resume with
    /// [`with_state`](Self::with_state).
    #[must_use]
    pub const fn state(&self) -> OutputState {
        OutputState {
            row_count: self.row_count,
            slot_count: self.slot_count,
            null_count: self.null_count,
            values_size: self.values_size,
        }
    }

    /// Restores counts captured by [`state`](Self::state) onto grown buffers holding the
    /// previously written bytes.
    #[must_use]
    pub const fn with_state(mut self, state: OutputState) -> Self {
        self.row_count = state.row_count;
        self.slot_count = state.slot_count;
        self.null_count = state.null_count;
        self.values_size = state.values_size;
        self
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

    /// The number of null leaf slots the call read (for a column without repetition, null
    /// rows). Always `0` for required columns and for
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

/// How far one [`ColumnReader::read_selected`](super::ColumnReader::read_selected) call
/// got.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelectionProgress {
    pub(super) rows_consumed: u32,
    pub(super) rows_written: u32,
    pub(super) null_count: u32,
    pub(super) stopped: Option<Stopped>,
}

impl SelectionProgress {
    /// Progress of a selection read that stopped before consuming or writing any row.
    pub(super) const fn stopped_at(stopped: Option<Stopped>) -> Self {
        Self {
            rows_consumed: 0,
            rows_written: 0,
            null_count: 0,
            stopped,
        }
    }

    /// Rows of the [`RowSelection`](super::RowSelection) processed (both selected and
    /// skipped) before returning. Resume with
    /// `selection.slice(progress.rows_consumed(), remaining)`.
    #[must_use]
    pub const fn rows_consumed(&self) -> u32 {
        self.rows_consumed
    }

    /// Selected rows written into [`ColumnOutput`].
    #[must_use]
    pub const fn rows_written(&self) -> u32 {
        self.rows_written
    }

    /// Null leaf slots written into [`ColumnOutput`].
    #[must_use]
    pub const fn null_count(&self) -> u32 {
        self.null_count
    }

    /// Why the call stopped early, or `None` when all rows in the selection were
    /// processed.
    #[must_use]
    pub const fn stopped(&self) -> Option<Stopped> {
        self.stopped
    }
}

/// How far one [`ColumnReader::filter`](super::ColumnReader::filter) call got.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FilterProgress {
    pub(super) rows_consumed: u32,
    pub(super) rows_matched: u32,
    pub(super) stopped: Option<Stopped>,
}

impl FilterProgress {
    /// Progress of a filter call that stopped before consuming any row.
    pub(super) const fn stopped_at(stopped: Option<Stopped>) -> Self {
        Self {
            rows_consumed: 0,
            rows_matched: 0,
            stopped,
        }
    }

    /// Rows of the [`RowSelectionMut`](super::RowSelectionMut) evaluated before
    /// returning.
    #[must_use]
    pub const fn rows_consumed(&self) -> u32 {
        self.rows_consumed
    }

    /// Rows within `0..rows_consumed()` that remain selected (`1`) after combining the
    /// predicate result into the selection with bitwise AND.
    #[must_use]
    pub const fn rows_matched(&self) -> u32 {
        self.rows_matched
    }

    /// Why the call stopped early, or `None` when all `selection.row_count()` rows were
    /// filtered.
    #[must_use]
    pub const fn stopped(&self) -> Option<Stopped> {
        self.stopped
    }
}

/// Which caller buffer ran out of space on [`Stopped::OutputFull`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputBuffer {
    /// The leaf's values buffer (`ColumnOutput::new`).
    Values,
    /// The leaf's offsets or views buffer (`ColumnOutput::with_offsets` for `Offsets32` /
    /// `Offsets64`, or `ColumnOutput::with_views` for `View`, on variable-width
    /// `BYTE_ARRAY` leaves).
    Offsets,
    /// The leaf's validity bitmap (`ColumnOutput::with_validity`).
    Validity,
    /// An attached ancestor's buffer (`ColumnOutput::with_ancestors`), by its index in the
    /// slice.
    Ancestor {
        /// Index of the entry in the caller's ancestor slice.
        index: u32,
    },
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
    /// A caller buffer has no room for the next slot or string bytes.
    ///
    /// Everything already written in this call stays written. For
    /// [`ColumnReader::read`](super::ColumnReader::read) on a non-repeated column, all
    /// slot-indexed buffers are validated up front so only [`OutputBuffer::Values`] on
    /// variable-width `BYTE_ARRAY` columns can fill: flush the batch into a fresh buffer
    /// or grow `values` and call again. For
    /// [`ColumnReader::read_selected`](super::ColumnReader::read_selected) and
    /// [`ColumnReader::read_selected_indexed`](super::ColumnReader::read_selected_indexed),
    /// callers size buffers for the selected rows rather than the full scan, so any
    /// undersized buffer ([`OutputBuffer::Values`], [`OutputBuffer::Offsets`],
    /// [`OutputBuffer::Validity`], or [`OutputBuffer::Ancestor`]) may stop with
    /// `OutputFull`. For a repeated column, a read may stop with a row open; grow the
    /// named buffer by at least `needed` bytes and call again with the same
    /// [`ColumnOutput`].
    OutputFull {
        /// Which buffer ran out of room.
        buffer: OutputBuffer,
        /// Additional bytes needed for the unread entries remaining in the current page
        /// (an upper bound, always at least enough for the next slot or value). A
        /// dictionary-encoded byte-array page gives the remaining bytes in the current
        /// RLE run or bit-packed block.
        needed: u32,
    },
}
