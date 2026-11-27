//! Explicit options for reading one column chunk.

/// Choices a caller makes when starting to read a column chunk with
/// [`ColumnReader::begin`](super::ColumnReader::begin).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadOptions {
    verify_checksums: bool,
}

impl ReadOptions {
    /// The default options: page CRC-32 checksums are verified whenever a page header
    /// carries one.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            verify_checksums: true,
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
}

impl Default for ReadOptions {
    fn default() -> Self {
        Self::new()
    }
}
