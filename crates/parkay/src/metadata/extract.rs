//! Extraction of column-chunk facts: the one way to read what a footer records for each
//! column chunk.
//!
//! A [`Request`] names which facts are wanted, for which leaf columns and row groups.
//! The results go into a [`ChunkFacts`] the caller owns and reuses from file to file.
//! Chunks are reached through the footer directory, so the cost follows what is asked
//! for and not the width of the table, and only the fields a request needs are decoded.

use std::ops::Range;

use super::file::Metadata;
use super::types::{
    BloomFilterLocation, GeospatialStatistics, Location, PageIndexLocations, SizeStatistics,
    SlabSpan, Statistics,
};
#[cfg(feature = "encryption")]
use super::wire::column_chunk::column_chunk_decryptor;
use super::wire::column_chunk::{
    Chunk, ChunkTargets, GeospatialStatisticsTarget, SizeStatisticsTarget, column_chunk_decode,
};
#[cfg(feature = "encryption")]
use crate::crypto::ColumnDecryptor;
use crate::errors::ExtractError;

/// Which leaf columns a [`Request`] covers.
#[derive(Debug, Clone, Copy)]
pub enum Columns<'a> {
    /// Every leaf column, in the order of the schema.
    All,
    /// The leaf columns with these indices, in this order.
    Indices(&'a [u32]),
}

/// What to extract: which facts, for which columns and row groups.
#[derive(Debug, Clone, Copy)]
pub struct Request<'a> {
    columns: Columns<'a>,
    row_group_start: u32,
    row_group_end: u32,
    flags: u8,
}

impl<'a> Request<'a> {
    const LOCATION: u8 = 1 << 0;
    const STATISTICS: u8 = 1 << 1;
    const DATA_PAGE_ENCODINGS: u8 = 1 << 2;
    const PAGE_INDEX_LOCATIONS: u8 = 1 << 3;
    const BLOOM_FILTER_LOCATIONS: u8 = 1 << 4;
    const SIZE_STATISTICS: u8 = 1 << 5;
    const GEOSPATIAL_STATISTICS: u8 = 1 << 6;

    /// A request for `columns` in the row groups from `row_group_start` up to, but not
    /// including, `row_group_end`. It asks for no facts until one of the `with_`
    /// methods adds a group of them.
    #[must_use]
    pub const fn new(columns: Columns<'a>, row_groups: Range<u32>) -> Self {
        Self {
            columns,
            row_group_start: row_groups.start,
            row_group_end: row_groups.end,
            flags: 0,
        }
    }

    /// Also extracts each chunk's [`Location`]: where its bytes are and how they are
    /// encoded.
    #[must_use]
    pub const fn with_location(mut self) -> Self {
        self.flags |= Self::LOCATION;
        self
    }

    /// Also extracts each chunk's [`Location`] with the encodings of its data pages
    /// filled in ([`Location::data_page_encodings`]), which say whether a chunk is
    /// dictionary-encoded throughout.
    ///
    /// This is a request of its own because the footer records these after a chunk's
    /// statistics: reading them means passing over the statistics of every chunk, which
    /// a request for locations alone never touches.
    #[must_use]
    pub const fn with_data_page_encodings(mut self) -> Self {
        self.flags |= Self::LOCATION | Self::DATA_PAGE_ENCODINGS;
        self
    }

    /// Also extracts each chunk's [`Statistics`].
    #[must_use]
    pub const fn with_statistics(mut self) -> Self {
        self.flags |= Self::STATISTICS;
        self
    }

    /// Also extracts each chunk's [`PageIndexLocations`] (`ColumnIndex` and `OffsetIndex`
    /// byte ranges).
    #[must_use]
    pub const fn with_page_index_locations(mut self) -> Self {
        self.flags |= Self::PAGE_INDEX_LOCATIONS;
        self
    }

    /// Also extracts each chunk's [`BloomFilterLocation`].
    #[must_use]
    pub const fn with_bloom_filter_locations(mut self) -> Self {
        self.flags |= Self::BLOOM_FILTER_LOCATIONS;
        self
    }

    /// Also extracts each chunk's [`SizeStatistics`].
    #[must_use]
    pub const fn with_size_statistics(mut self) -> Self {
        self.flags |= Self::SIZE_STATISTICS;
        self
    }

    /// Also extracts each chunk's [`GeospatialStatistics`].
    #[must_use]
    pub const fn with_geospatial_statistics(mut self) -> Self {
        self.flags |= Self::GEOSPATIAL_STATISTICS;
        self
    }

    const fn has(&self, flag: u8) -> bool {
        self.flags & flag != 0
    }
}

/// A position in a [`ChunkFacts`]: a row group and a column, each counted within the
/// request that filled it, from zero.
///
/// For a request that covers every column and starts at the first row group these are
/// the row group's and the column's indices in the file. The fields are public so that
/// a call names which is which.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChunkSlot {
    /// The row group, counted from the first one requested.
    pub row_group: u32,
    /// The column, counted in the order the request lists columns.
    pub column: u32,
}

// The rest of `Statistics` is in `types.rs`, below the decoders. These two read the
// footer through `Metadata`, so they stay above it.
impl Statistics {
    /// The minimum, or a lower bound, where the chunk has one. `metadata` must be the
    /// metadata these statistics were extracted from; with any other, the result is
    /// `None` or unrelated bytes.
    #[must_use]
    pub fn min<'a>(&self, metadata: &'a Metadata) -> Option<&'a [u8]> {
        #[cfg(feature = "encryption")]
        if self.has(Self::BOUNDS_IN_FACTS) {
            return None;
        }
        if self.has(Self::HAS_MIN) {
            metadata.footer_bytes(self.min.offset, self.min.size)
        } else {
            None
        }
    }

    /// The maximum, or an upper bound, where the chunk has one. `metadata` must be the
    /// metadata these statistics were extracted from; with any other, the result is
    /// `None` or unrelated bytes.
    #[must_use]
    pub fn max<'a>(&self, metadata: &'a Metadata) -> Option<&'a [u8]> {
        #[cfg(feature = "encryption")]
        if self.has(Self::BOUNDS_IN_FACTS) {
            return None;
        }
        if self.has(Self::HAS_MAX) {
            metadata.footer_bytes(self.max.offset, self.max.size)
        } else {
            None
        }
    }

    /// Like [`Self::min`], also resolving bounds decrypted from an encrypted
    /// `ColumnMetaData` stored in `facts`.
    #[cfg(feature = "encryption")]
    #[must_use]
    pub fn min_in<'a>(&self, metadata: &'a Metadata, facts: &'a ChunkFacts) -> Option<&'a [u8]> {
        if !self.has(Self::HAS_MIN) {
            return None;
        }
        if self.has(Self::BOUNDS_IN_FACTS) {
            let start = self.min.offset as usize;
            let end = start.checked_add(self.min.size as usize)?;
            facts.decrypted_bounds.get(start..end)
        } else {
            metadata.footer_bytes(self.min.offset, self.min.size)
        }
    }

    /// Like [`Self::max`], also resolving bounds decrypted from an encrypted
    /// `ColumnMetaData` stored in `facts`.
    #[cfg(feature = "encryption")]
    #[must_use]
    pub fn max_in<'a>(&self, metadata: &'a Metadata, facts: &'a ChunkFacts) -> Option<&'a [u8]> {
        if !self.has(Self::HAS_MAX) {
            return None;
        }
        if self.has(Self::BOUNDS_IN_FACTS) {
            let start = self.max.offset as usize;
            let end = start.checked_add(self.max.size as usize)?;
            facts.decrypted_bounds.get(start..end)
        } else {
            metadata.footer_bytes(self.max.offset, self.max.size)
        }
    }
}

// The rest of `SizeStatistics` is in `types.rs`, below the decoders. These two read the
// level-histogram slabs through `ChunkFacts`, so they stay above it.
impl SizeStatistics {
    /// Repetition-level histogram for the column chunk, where the footer records it.
    /// `facts` must be the [`ChunkFacts`] these statistics were extracted into; with any
    /// other, the result is `None` or unrelated counts.
    #[must_use]
    pub fn repetition_level_histogram<'a>(&self, facts: &'a ChunkFacts) -> Option<&'a [u64]> {
        if self.has(Self::HAS_REPETITION_LEVEL_HISTOGRAM) {
            slab_slice(
                &facts.repetition_level_histograms,
                self.repetition_level_histogram,
            )
        } else {
            None
        }
    }

    /// Definition-level histogram for the column chunk, where the footer records it.
    /// `facts` must be the [`ChunkFacts`] these statistics were extracted into; with any
    /// other, the result is `None` or unrelated counts.
    #[must_use]
    pub fn definition_level_histogram<'a>(&self, facts: &'a ChunkFacts) -> Option<&'a [u64]> {
        if self.has(Self::HAS_DEFINITION_LEVEL_HISTOGRAM) {
            slab_slice(
                &facts.definition_level_histograms,
                self.definition_level_histogram,
            )
        } else {
            None
        }
    }
}

fn slab_slice<T>(slab: &[T], span: SlabSpan) -> Option<&[T]> {
    let start = span.start as usize;
    let end = start.checked_add(span.count as usize)?;
    slab.get(start..end)
}

// The geometry type codes are read through the `ChunkFacts` they came from, so this
// accessor stays in `extract.rs` alongside `SizeStatistics`.
impl GeospatialStatistics {
    /// WKB geometry type codes present in this chunk, where known.
    ///
    /// Per `parquet.thrift`, an empty `geospatial_types` list means "not known" and is
    /// returned as `None`. `facts` must be the [`ChunkFacts`] these statistics were
    /// extracted into; with any other, the result is `None` or unrelated codes.
    #[must_use]
    pub fn geospatial_types<'a>(&self, facts: &'a ChunkFacts) -> Option<&'a [i32]> {
        if self.geospatial_types.count > 0 {
            slab_slice(&facts.geospatial_types, self.geospatial_types)
        } else {
            None
        }
    }
}

/// The facts one extraction produced, in storage the caller owns.
///
/// Reuse one value from file to file. It grows only when a request covers more column
/// chunks than any before it, and an extraction into storage that is already large
/// enough allocates nothing.
#[derive(Debug, Default)]
pub struct ChunkFacts {
    row_group_count: u32,
    column_count: u32,
    /// One per chunk, row group by row group. Empty when not requested.
    locations: Vec<Location>,
    /// One per chunk, row group by row group. Empty when not requested.
    statistics: Vec<Statistics>,
    /// One per chunk, row group by row group. Empty when not requested.
    page_index_locations: Vec<PageIndexLocations>,
    /// One per chunk, row group by row group. Empty when not requested.
    bloom_filter_locations: Vec<Option<BloomFilterLocation>>,
    /// One per chunk, row group by row group. Empty when not requested.
    size_statistics: Vec<SizeStatistics>,
    /// Concatenated repetition-level histograms for decoded chunks; spans live in
    /// `size_statistics`.
    repetition_level_histograms: Vec<u64>,
    /// Concatenated definition-level histograms for decoded chunks; spans live in
    /// `size_statistics`.
    definition_level_histograms: Vec<u64>,
    /// One per chunk, row group by row group. Empty when not requested.
    geospatial_statistics: Vec<GeospatialStatistics>,
    /// Concatenated WKB geometry type codes for decoded chunks; spans live in
    /// `geospatial_statistics`.
    geospatial_types: Vec<i32>,
    /// Concatenated `min`/`max` bytes relocated from decrypted `ColumnMetaData` structs.
    #[cfg(feature = "encryption")]
    decrypted_bounds: Vec<u8>,
}

impl ChunkFacts {
    /// Storage with nothing in it.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            row_group_count: 0,
            column_count: 0,
            locations: Vec::new(),
            statistics: Vec::new(),
            page_index_locations: Vec::new(),
            bloom_filter_locations: Vec::new(),
            size_statistics: Vec::new(),
            repetition_level_histograms: Vec::new(),
            definition_level_histograms: Vec::new(),
            geospatial_statistics: Vec::new(),
            geospatial_types: Vec::new(),
            #[cfg(feature = "encryption")]
            decrypted_bounds: Vec::new(),
        }
    }

    /// The number of row groups the last extraction covered.
    #[must_use]
    pub const fn row_group_count(&self) -> u32 {
        self.row_group_count
    }

    /// The number of columns the last extraction covered.
    #[must_use]
    pub const fn column_count(&self) -> u32 {
        self.column_count
    }

    /// The location of the chunk at `slot`. `None` if the last extraction did not ask
    /// for locations or did not cover the slot.
    #[must_use]
    pub fn location(&self, slot: ChunkSlot) -> Option<&Location> {
        self.locations.get(self.index(slot)?)
    }

    /// The statistics of the chunk at `slot`. `None` if the last extraction did not ask
    /// for statistics or did not cover the slot. A chunk the footer records no
    /// statistics for has statistics with nothing in them.
    #[must_use]
    pub fn statistics(&self, slot: ChunkSlot) -> Option<&Statistics> {
        self.statistics.get(self.index(slot)?)
    }

    /// The page index locations of the chunk at `slot`. `None` if the last extraction did
    /// not ask for page index locations or did not cover the slot. A chunk the footer
    /// records no page indexes for has empty locations.
    #[must_use]
    pub fn page_index_locations(&self, slot: ChunkSlot) -> Option<&PageIndexLocations> {
        self.page_index_locations.get(self.index(slot)?)
    }

    /// The Bloom filter location of the chunk at `slot`. `None` if the last extraction
    /// did not ask for Bloom filter locations, did not cover the slot, or the footer
    /// records no Bloom filter for the chunk.
    #[must_use]
    pub fn bloom_filter_location(&self, slot: ChunkSlot) -> Option<BloomFilterLocation> {
        *self.bloom_filter_locations.get(self.index(slot)?)?
    }

    /// The size statistics of the chunk at `slot`. `None` if the last extraction did
    /// not ask for size statistics or did not cover the slot. A chunk the footer records
    /// no size statistics for has empty size statistics.
    #[must_use]
    pub fn size_statistics(&self, slot: ChunkSlot) -> Option<&SizeStatistics> {
        self.size_statistics.get(self.index(slot)?)
    }

    /// The geospatial statistics of the chunk at `slot`. `None` if the last extraction
    /// did not ask for geospatial statistics or did not cover the slot. A chunk the
    /// footer records no geospatial statistics for has empty geospatial statistics.
    #[must_use]
    pub fn geospatial_statistics(&self, slot: ChunkSlot) -> Option<&GeospatialStatistics> {
        self.geospatial_statistics.get(self.index(slot)?)
    }

    fn index(&self, slot: ChunkSlot) -> Option<usize> {
        if slot.row_group < self.row_group_count && slot.column < self.column_count {
            (slot.row_group as usize)
                .checked_mul(self.column_count as usize)?
                .checked_add(slot.column as usize)
        } else {
            None
        }
    }

    /// Hides any facts from a prior extraction so any error leaves nothing readable.
    const fn clear(&mut self) {
        self.row_group_count = 0;
        self.column_count = 0;
    }

    /// Empties the storage and sizes it for `chunk_count` chunks of the requested
    /// groups. Nothing can be read from it until [`Self::complete`] is called, so a
    /// failed extraction leaves no facts behind, old or new.
    ///
    /// `chunk_count` is a `usize`: it only sizes the storage's vectors, and the caller
    /// checked that it fits.
    fn prepare(&mut self, chunk_count: usize, request: &Request<'_>) {
        self.clear();
        // `resize` writes only the entries it adds. Every entry is overwritten when its
        // chunk is decoded.
        self.locations.resize(
            if request.has(Request::LOCATION) {
                chunk_count
            } else {
                0
            },
            Location::EMPTY,
        );
        self.statistics.resize(
            if request.has(Request::STATISTICS) {
                chunk_count
            } else {
                0
            },
            Statistics::EMPTY,
        );
        self.page_index_locations.resize(
            if request.has(Request::PAGE_INDEX_LOCATIONS) {
                chunk_count
            } else {
                0
            },
            PageIndexLocations::EMPTY,
        );
        self.bloom_filter_locations.resize(
            if request.has(Request::BLOOM_FILTER_LOCATIONS) {
                chunk_count
            } else {
                0
            },
            None,
        );
        self.size_statistics.resize(
            if request.has(Request::SIZE_STATISTICS) {
                chunk_count
            } else {
                0
            },
            SizeStatistics::EMPTY,
        );
        self.repetition_level_histograms.clear();
        self.definition_level_histograms.clear();
        self.geospatial_statistics.resize(
            if request.has(Request::GEOSPATIAL_STATISTICS) {
                chunk_count
            } else {
                0
            },
            GeospatialStatistics::EMPTY,
        );
        self.geospatial_types.clear();
        #[cfg(feature = "encryption")]
        self.decrypted_bounds.clear();
    }

    /// Makes the facts readable, once every chunk has been decoded.
    const fn complete(&mut self, row_group_count: u32, column_count: u32) {
        self.row_group_count = row_group_count;
        self.column_count = column_count;
    }
}

impl Metadata {
    /// Extracts the facts `request` names into `facts`.
    ///
    /// Only the column chunks the request covers are looked at, and in each only the
    /// fields the request needs. With enough capacity in `facts`, nothing is allocated.
    ///
    /// # Errors
    ///
    /// Returns an error if the request names a row group or a column the file does not
    /// have, names more columns than a `u32` counts or more chunks than memory indexes,
    /// or if the metadata of a requested column chunk is malformed, uses something
    /// unsupported, or places the chunk outside the file. `facts` then holds nothing.
    pub fn extract(
        &self,
        request: &Request<'_>,
        facts: &mut ChunkFacts,
    ) -> Result<(), ExtractError> {
        facts.clear();
        let row_groups = request.row_group_start..request.row_group_end;
        let file_row_groups = self.row_group_count();
        if row_groups.start > row_groups.end || row_groups.end > file_row_groups {
            return Err(ExtractError::RowGroups {
                start: row_groups.start,
                end: row_groups.end,
                count: file_row_groups,
            });
        }
        let column_count = match request.columns {
            Columns::All => self.column_count,
            Columns::Indices(columns) => {
                if let Some(&column) = columns.iter().find(|&&column| column >= self.column_count) {
                    return Err(ExtractError::Column {
                        column,
                        count: self.column_count,
                    });
                }
                // Repeats are allowed, so the file's column count does not bound this.
                let Ok(column_count) = u32::try_from(columns.len()) else {
                    return Err(ExtractError::ColumnCount {
                        count: columns.len() as u64,
                    });
                };
                column_count
            }
        };
        let row_group_count = row_groups.end - row_groups.start;
        // A product of two `u32`s fits a `u64`; the facts are stored one per chunk, so
        // the count must also fit memory's index type.
        let chunk_count = u64::from(row_group_count) * u64::from(column_count);
        let Ok(chunk_count) = usize::try_from(chunk_count) else {
            return Err(ExtractError::ChunkCount { count: chunk_count });
        };
        // `with_data_page_encodings` also asks for the location, so the encodings are
        // never wanted without it.
        debug_assert!(request.has(Request::LOCATION) || !request.has(Request::DATA_PAGE_ENCODINGS));
        facts.prepare(chunk_count, request);
        if request.flags == 0 {
            facts.complete(row_group_count, column_count);
            return Ok(());
        }
        let file_columns = self.column_count as usize;
        let mut index = 0;
        for row_group in row_groups {
            let first = row_group as usize * file_columns;
            let positions = &self.chunk_positions[first..first + file_columns];
            for request_column in 0..column_count {
                let column = match request.columns {
                    Columns::All => request_column,
                    Columns::Indices(indices) => indices[request_column as usize],
                };
                let targets = ChunkTargets {
                    location: facts.locations.get_mut(index),
                    statistics: facts.statistics.get_mut(index),
                    page_index_locations: facts.page_index_locations.get_mut(index),
                    bloom_filter_location: facts.bloom_filter_locations.get_mut(index),
                    size_statistics: facts.size_statistics.get_mut(index).map(|statistics| {
                        SizeStatisticsTarget {
                            statistics,
                            repetition_level_histograms: &mut facts.repetition_level_histograms,
                            definition_level_histograms: &mut facts.definition_level_histograms,
                        }
                    }),
                    geospatial_statistics: facts.geospatial_statistics.get_mut(index).map(
                        |statistics| GeospatialStatisticsTarget {
                            statistics,
                            geospatial_types: &mut facts.geospatial_types,
                        },
                    ),
                    #[cfg(feature = "encryption")]
                    decrypted_bounds: &mut facts.decrypted_bounds,
                    want_data_page_encodings: request.has(Request::DATA_PAGE_ENCODINGS),
                };
                self.extract_chunk(row_group, column, positions[column as usize], targets)?;
                index += 1;
            }
        }
        facts.complete(row_group_count, column_count);
        Ok(())
    }

    fn extract_chunk(
        &self,
        row_group: u32,
        column: u32,
        position: u32,
        targets: ChunkTargets<'_>,
    ) -> Result<(), ExtractError> {
        #[cfg(feature = "encryption")]
        let row_group_ordinal = self
            .row_group_ordinal(row_group)
            .unwrap_or_else(|| i16::try_from(row_group).unwrap_or(i16::MAX));
        #[cfg(feature = "encryption")]
        let column_ordinal = i16::try_from(column).unwrap_or(i16::MAX);
        let chunk = Chunk {
            footer: &self.footer,
            position,
            file_size: self.file_size,
            #[cfg(feature = "encryption")]
            encryption: self.encryption.as_deref(),
            #[cfg(feature = "encryption")]
            row_group_ordinal,
            #[cfg(feature = "encryption")]
            column_ordinal,
        };
        column_chunk_decode(chunk, targets).map_err(|source| ExtractError::ColumnChunk {
            row_group,
            column,
            source,
        })
    }

    /// Returns a [`ColumnDecryptor`] for `(row_group, column)` if the file and that column
    /// chunk are encrypted, or `Ok(None)` if the file or column is plaintext.
    ///
    /// # Errors
    ///
    /// Returns [`ExtractError::RowGroups`] or [`ExtractError::Column`] if out of bounds,
    /// or [`ExtractError::ColumnChunk`] if key resolution or `ColumnCryptoMetaData`
    /// decoding fails.
    #[cfg(feature = "encryption")]
    pub fn column_decryptor(
        &self,
        row_group: u32,
        column: u32,
    ) -> Result<Option<ColumnDecryptor>, ExtractError> {
        let file_row_groups = self.row_group_count();
        if row_group >= file_row_groups {
            return Err(ExtractError::RowGroups {
                start: row_group,
                end: row_group.saturating_add(1),
                count: file_row_groups,
            });
        }
        if column >= self.column_count {
            return Err(ExtractError::Column {
                column,
                count: self.column_count,
            });
        }
        if !self.is_encrypted() {
            return Ok(None);
        }
        let pos_index = row_group as usize * self.column_count as usize + column as usize;
        let position = self.chunk_positions[pos_index];
        let row_group_ordinal = self
            .row_group_ordinal(row_group)
            .unwrap_or_else(|| i16::try_from(row_group).unwrap_or(i16::MAX));
        let column_ordinal = i16::try_from(column).unwrap_or(i16::MAX);
        let chunk = Chunk {
            footer: &self.footer,
            position,
            file_size: self.file_size,
            encryption: self.encryption.as_deref(),
            row_group_ordinal,
            column_ordinal,
        };
        column_chunk_decryptor(chunk).map_err(|source| ExtractError::ColumnChunk {
            row_group,
            column,
            source,
        })
    }
}
