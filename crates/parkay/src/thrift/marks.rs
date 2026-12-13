//! Structural bit masks and binary offset tables recorded by
//! [`CompactReader::skip_marking`](super::CompactReader::skip_marking).

/// Which bits of skipped values decided where the values end, as
/// [`CompactReader::skip_marking`](super::CompactReader::skip_marking) records them.
///
/// Skipping reads some bits of its input and not others. It reads every bit of a field
/// header or of a size, only the continuation bit of each byte of an integer, and
/// nothing of a binary's contents. So bytes that agree with a skipped value on every
/// bit that was read are skipped by the same steps, and hold a value of the same
/// length. A caller can pass over them by comparing instead of parsing.
///
/// Two things can differ further without changing the steps: an integer can have any
/// length, and so can a binary. The mask shows where the integers are and the binaries
/// are listed, so a caller that finds a difference in one of them can step over it in
/// both values and go on comparing.
#[derive(Debug, Default)]
pub struct Marks {
    mask: Vec<u8>,
    binaries: Vec<u32>,
}

impl Marks {
    /// In the mask: every bit of the byte was read. Field headers, stop markers, list
    /// and map headers, and the sizes of lists and binaries are marked this way.
    pub const STRUCTURE: u8 = 0xFF;
    /// In the mask: only the continuation bit was read. This is a byte of an integer's
    /// varint, whose other seven bits are part of the integer.
    pub const VARINT: u8 = 0x80;
    /// In the mask: no bit was read. This is a byte of a binary's contents, or of a
    /// value of fixed width.
    pub const CONTENT: u8 = 0x00;

    /// Marks of nothing.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            mask: Vec::new(),
            binaries: Vec::new(),
        }
    }

    /// Forgets every mark, and keeps the memory for the next ones.
    #[cfg_attr(
        not(feature = "internals"),
        expect(
            dead_code,
            reason = "used by benchmarks and fuzzers, which mark one footer many times"
        )
    )]
    pub fn clear(&mut self) {
        self.mask.clear();
        self.binaries.clear();
    }

    /// Reserves capacity for at least `mask_bytes` additional mask bytes and `binaries`
    /// additional binary offsets.
    pub(crate) fn reserve(&mut self, mask_bytes: usize, binaries: usize) {
        self.mask.reserve(mask_bytes);
        self.binaries.reserve(binaries);
    }

    /// One byte for each byte skipped, in order, with the bits set that were read.
    #[must_use]
    pub const fn mask(&self) -> &[u8] {
        self.mask.as_slice()
    }

    /// For each binary skipped, in order, the index in [`mask`](Self::mask) of the
    /// first byte of its length.
    ///
    /// A binary past the first 4 GiB of mask is not listed. That only keeps a caller
    /// from stepping over it.
    #[must_use]
    pub const fn binaries(&self) -> &[u32] {
        self.binaries.as_slice()
    }

    /// Snapshots the current lengths before a `skip_marking` call so failures can roll back.
    pub(super) const fn snapshot(&self) -> (usize, usize) {
        (self.mask.len(), self.binaries.len())
    }

    /// Discards any marks appended since `snapshot` after a failed `skip_marking` call.
    pub(super) fn rollback(&mut self, mask_start: usize, binaries_start: usize) {
        debug_assert!(mask_start <= self.mask.len());
        debug_assert!(binaries_start <= self.binaries.len());
        self.mask.truncate(mask_start);
        self.binaries.truncate(binaries_start);
    }
}

/// Sink for structural marks written during skipping.
///
/// Implemented by [`Unmarked`] (a zero-sized no-op for plain `skip`) and [`Marks`] (for
/// `skip_marking`), so both paths share one canonical skipper.
pub(super) trait Marker {
    /// Marks one skipped byte.
    fn byte(&mut self, mark: u8);

    /// Marks `count` consecutive skipped bytes with the same `mark`.
    fn run(&mut self, count: usize, mark: u8);

    /// Records the current mask position as the start of a binary value and marks its
    /// `header_len`-byte length varint as [`Marks::STRUCTURE`].
    fn binary_header(&mut self, header_len: usize);
}

/// Zero-sized marker for plain [`CompactReader::skip`](super::CompactReader::skip).
pub(super) struct Unmarked;

impl Marker for Unmarked {
    #[inline(always)]
    fn byte(&mut self, _mark: u8) {}

    #[inline(always)]
    fn run(&mut self, _count: usize, _mark: u8) {}

    #[inline(always)]
    fn binary_header(&mut self, _header_len: usize) {}
}

impl Marker for Marks {
    #[inline(always)]
    fn byte(&mut self, mark: u8) {
        self.mask.push(mark);
    }

    #[inline(always)]
    fn run(&mut self, count: usize, mark: u8) {
        if count <= 8 {
            self.mask.reserve(count);
            for _ in 0..count {
                self.mask.push(mark);
            }
        } else {
            self.mask.resize(self.mask.len() + count, mark);
        }
    }

    #[inline(always)]
    fn binary_header(&mut self, header_len: usize) {
        if let Ok(index) = u32::try_from(self.mask.len()) {
            self.binaries.push(index);
        } else {
            // Past 4 GiB: not listed; see `Marks::binaries`.
        }
        if header_len == 1 {
            self.mask.push(Self::STRUCTURE);
        } else {
            self.run(header_len, Self::STRUCTURE);
        }
    }
}
