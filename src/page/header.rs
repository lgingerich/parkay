//! What a page header says, as plain values.

use crate::metadata::Encoding;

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
