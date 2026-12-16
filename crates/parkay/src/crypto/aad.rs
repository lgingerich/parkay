//! Parquet Modular Encryption Additional Authenticated Data (AAD) construction.
//!
//! Per the Parquet Modular Encryption specification (`Encryption.md` §4.3):
//! - `file_aad = aad_prefix || aad_file_unique` (prefix omitted when absent)
//! - `module_aad = file_aad || module_type(u8) || [rg_ordinal(i16 LE) || col_ordinal(i16 LE) [|| page_ordinal(i16 LE)]]`

/// Parquet Modular Encryption module type byte appended to `file_aad`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ModuleType {
    /// `FileMetaData` (encrypted footer or plaintext footer signature).
    Footer = 0,
    /// `ColumnMetaData` inside `ColumnChunk.encrypted_column_metadata`.
    ColumnMetaData = 1,
    /// Data page payload (V1 or V2).
    DataPage = 2,
    /// Dictionary page payload.
    DictionaryPage = 3,
    /// Data page header (`PageHeader`).
    DataPageHeader = 4,
    /// Dictionary page header (`PageHeader`).
    DictionaryPageHeader = 5,
    /// `ColumnIndex` page index.
    ColumnIndex = 6,
    /// `OffsetIndex` page index.
    OffsetIndex = 7,
    /// `BloomFilterHeader`.
    BloomFilterHeader = 8,
    /// Bloom filter bitset payload.
    BloomFilterBitset = 9,
}

/// File-level AAD prefix (`aad_prefix || aad_file_unique`) reused across all modules in
/// one encrypted Parquet file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileAad {
    bytes: Box<[u8]>,
}

impl FileAad {
    /// Builds `aad_prefix || aad_file_unique`. Either component may be empty.
    #[must_use]
    pub fn new(aad_prefix: Option<&[u8]>, aad_file_unique: &[u8]) -> Self {
        let prefix = aad_prefix.unwrap_or(&[]);
        let mut bytes = Vec::with_capacity(prefix.len() + aad_file_unique.len());
        bytes.extend_from_slice(prefix);
        bytes.extend_from_slice(aad_file_unique);
        Self {
            bytes: bytes.into_boxed_slice(),
        }
    }

    /// The raw file-level AAD bytes (`aad_prefix || aad_file_unique`).
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Writes the AAD for `ModuleType::Footer` into `out` (`file_aad || [0]`).
    pub fn write_footer_aad(&self, out: &mut Vec<u8>) {
        out.clear();
        out.reserve(self.bytes.len() + 1);
        out.extend_from_slice(&self.bytes);
        out.push(ModuleType::Footer as u8);
    }

    /// Writes the AAD for a column-chunk-scoped module (`ColumnMetaData`,
    /// `DictionaryPageHeader`, `DictionaryPage`, `ColumnIndex`, `OffsetIndex`,
    /// `BloomFilterHeader`, `BloomFilterBitset`) into `out`.
    pub fn write_column_module_aad(
        &self,
        module_type: ModuleType,
        row_group_ordinal: i16,
        column_ordinal: i16,
        out: &mut Vec<u8>,
    ) {
        debug_assert!(!matches!(
            module_type,
            ModuleType::Footer | ModuleType::DataPage | ModuleType::DataPageHeader
        ));
        out.clear();
        out.reserve(self.bytes.len() + 5);
        out.extend_from_slice(&self.bytes);
        out.push(module_type as u8);
        out.extend_from_slice(&row_group_ordinal.to_le_bytes());
        out.extend_from_slice(&column_ordinal.to_le_bytes());
    }

    /// Writes the AAD for a data-page-scoped module (`DataPageHeader` or `DataPage`)
    /// into `out`.
    pub fn write_data_page_aad(
        &self,
        module_type: ModuleType,
        row_group_ordinal: i16,
        column_ordinal: i16,
        page_ordinal: i16,
        out: &mut Vec<u8>,
    ) {
        debug_assert!(matches!(
            module_type,
            ModuleType::DataPage | ModuleType::DataPageHeader
        ));
        out.clear();
        out.reserve(self.bytes.len() + 7);
        out.extend_from_slice(&self.bytes);
        out.push(module_type as u8);
        out.extend_from_slice(&row_group_ordinal.to_le_bytes());
        out.extend_from_slice(&column_ordinal.to_le_bytes());
        out.extend_from_slice(&page_ordinal.to_le_bytes());
    }
}
