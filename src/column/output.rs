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

/// The caller's buffers for one batch of one column.
///
/// The buffers follow Arrow's physical layout and are plain bytes. Fixed-width values
/// are packed back to back, little-endian. Each read appends after the rows already
/// written, so one batch can be filled from several pages, calls, or column chunks.
#[derive(Debug)]
pub struct ColumnOutput<'a> {
    pub(super) values: &'a mut [u8],
    pub(super) row_count: u32,
}

impl<'a> ColumnOutput<'a> {
    /// An empty batch that writes values into `values`.
    #[must_use]
    pub const fn new(values: &'a mut [u8]) -> Self {
        Self {
            values,
            row_count: 0,
        }
    }

    /// The number of rows written so far.
    #[must_use]
    pub const fn row_count(&self) -> u32 {
        self.row_count
    }
}

/// How far one call got.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Progress {
    pub(super) row_count: u32,
    pub(super) stopped: Stopped,
}

impl Progress {
    /// The number of rows the call read or skipped.
    #[must_use]
    pub const fn row_count(&self) -> u32 {
        self.row_count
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
}
