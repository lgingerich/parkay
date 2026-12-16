//! What a page header says, as plain values.

use crate::errors::PageError;
use crate::types::Encoding;

/// The header in front of one page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageHeader {
    /// Bytes the page takes in the file, after its header.
    pub compressed_size: u32,
    /// Bytes the page takes once decompressed.
    pub uncompressed_size: u32,
    /// The CRC-32 of the page's bytes as stored, where the writer recorded one.
    pub crc: Option<u32>,
    /// What kind of page follows.
    pub kind: PageKind,
}

impl PageHeader {
    /// Checks chunk-independent invariants of a decoded page header.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`PageError::SizesDiffer`] if a V2 page is marked uncompressed
    ///   (`is_compressed == false`) with `compressed_size != uncompressed_size`.
    /// - [`PageError::LevelsTruncated`] if a V2 page's repetition and definition level
    ///   byte lengths exceed either `compressed_size` or `uncompressed_size`.
    /// - [`PageError::InvalidCounts`] if a V2 page declares more nulls or rows than
    ///   values, or declares values with zero rows.
    pub(crate) fn validate_with_crypto_overhead(
        &self,
        crypto_overhead: u32,
    ) -> Result<(), PageError> {
        let PageKind::DataV2(page) = self.kind else {
            return Ok(());
        };
        let payload_compressed =
            self.compressed_size
                .checked_sub(crypto_overhead)
                .ok_or(PageError::SizesDiffer {
                    compressed: self.compressed_size,
                    uncompressed: self.uncompressed_size,
                })?;
        if !page.is_compressed && payload_compressed != self.uncompressed_size {
            return Err(PageError::SizesDiffer {
                compressed: self.compressed_size,
                uncompressed: self.uncompressed_size,
            });
        }
        let levels_size =
            u64::from(page.repetition_levels_size) + u64::from(page.definition_levels_size);
        let page_min = payload_compressed.min(self.uncompressed_size);
        if levels_size > u64::from(page_min) {
            return Err(PageError::LevelsTruncated {
                needed: levels_size,
                found: page_min,
            });
        }
        if page.null_count > page.value_count
            || page.row_count > page.value_count
            || (page.value_count > 0 && page.row_count == 0)
        {
            return Err(PageError::InvalidCounts {
                value_count: page.value_count,
                null_count: page.null_count,
                row_count: page.row_count,
            });
        }
        Ok(())
    }
}

/// The kinds of page, each with its own header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageKind {
    /// A version 1 data page.
    Data(DataPage),
    /// A version 2 data page.
    DataV2(DataPageV2),
    /// A dictionary page.
    Dictionary(DictionaryPage),
    /// An index page, which nothing reads.
    Index,
}

/// The header of a version 1 data page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DataPage {
    /// Values in the page, nulls included.
    pub value_count: u32,
    /// How the values are encoded.
    pub encoding: Encoding,
    /// How the definition levels are encoded.
    pub definition_level_encoding: Encoding,
    /// How the repetition levels are encoded.
    pub repetition_level_encoding: Encoding,
}

/// The header of a version 2 data page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DataPageV2 {
    /// Values in the page, nulls included.
    pub value_count: u32,
    /// Nulls in the page.
    pub null_count: u32,
    /// Rows in the page.
    pub row_count: u32,
    /// How the values are encoded.
    pub encoding: Encoding,
    /// Bytes of definition levels, stored uncompressed in front of the values.
    pub definition_levels_size: u32,
    /// Bytes of repetition levels, stored uncompressed in front of the definition
    /// levels.
    pub repetition_levels_size: u32,
    /// Whether the values are compressed. Absent in the header means they are.
    pub is_compressed: bool,
}

/// The header of a dictionary page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DictionaryPage {
    /// Entries in the dictionary.
    pub value_count: u32,
    /// How the entries are encoded.
    pub encoding: Encoding,
}
