//! Sans-I/O single-column Parquet writer with owned [`ChunkBuffer`] handoff.

mod flat;
mod flush;
mod nested;

#[cfg(feature = "encryption")]
use crate::crypto::{AesKey, CipherMode, ColumnEncryptor, FileAad, PageAad};
use crate::encoding::alp::AlpSampleCache;
use crate::encoding::plain::PlainBoolEncoder;
use crate::encoding::rle::{RleEncoder, bit_width_for_max};
#[cfg(feature = "encryption")]
use crate::errors::CryptoError;
use crate::errors::WriteError;
use crate::index::{BloomFilterBuilder, PageLocation};
use crate::page::Compressors;
#[cfg(feature = "encryption")]
use crate::page::write::PageCrypto;
use crate::page::write::V2CompressionBackoff;
use crate::schema::Schema;
use crate::types::{
    ColumnOrder, CompressionCodec, Encoding, Encodings, LogicalType, PageType, PhysicalType,
};

use super::dictionary::DictionaryTable;
use super::input::{
    ColumnInput, DictionaryValuesInput, ValidityInput, ValuesInput, byte_array32_slot,
    byte_array64_slot, byte_view_slot, validate_values_layout,
};
use super::levels::{ChunkSizeStatistics, LevelGeometry, LevelHistograms};
use super::options::{ResolvedColumnOptions, WriterOptions};
use super::selector::EncodingScratch;
use super::stats::{ChunkStatistics, ColumnIndexData, GeospatialStatsData, StatsAccumulator};

/// Reusable owned output buffers for one column chunk.
///
/// Storing the dictionary page separately from the incrementally flushed data pages avoids
/// any full-chunk `memcpy` when emitting `[DictionaryPage][DataPage 0][DataPage 1]...` on
/// disk and keeps [`ColumnWriter`] lifetime-free and `Send + Sync`.
#[derive(Debug, Default)]
pub struct ChunkBuffer {
    pub(crate) dictionary_page: Vec<u8>,
    pub(crate) data_pages: Vec<u8>,
}

impl ChunkBuffer {
    /// Creates an empty [`ChunkBuffer`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            dictionary_page: Vec::new(),
            data_pages: Vec::new(),
        }
    }

    /// Clears both buffers while retaining their allocated capacities.
    pub fn clear(&mut self) {
        self.dictionary_page.clear();
        self.data_pages.clear();
    }

    /// Total heap byte capacity currently held by both buffers.
    #[must_use]
    pub fn capacity_bytes(&self) -> usize {
        self.dictionary_page.capacity() + self.data_pages.capacity()
    }
}

/// One `PageEncodingStats` entry for `ColumnMetaData.encoding_stats` (field 13).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EncodingStat {
    pub(crate) page_type: PageType,
    pub(crate) encoding: Encoding,
    pub(crate) count: i32,
}

/// Metadata summary of a completed column chunk, passed to
/// [`super::RowGroupWriter::add_column_chunk`].
#[derive(Debug, Clone, PartialEq)]
pub struct FinishedChunkMeta {
    pub(crate) column_index: u32,
    pub(crate) physical_type: PhysicalType,
    pub(crate) codec: CompressionCodec,
    pub(crate) encodings: Encodings,
    pub(crate) encoding_stats: Vec<EncodingStat>,
    pub(crate) num_values: u64,
    pub(crate) num_rows: u64,
    pub(crate) total_uncompressed_size: u64,
    pub(crate) total_compressed_size: u64,
    pub(crate) dictionary_page_size: u64,
    pub(crate) data_pages_size: u64,
    pub(crate) has_dictionary_page: bool,
    pub(crate) statistics: Option<ChunkStatistics>,
    pub(crate) size_statistics: Option<ChunkSizeStatistics>,
    pub(crate) geospatial_statistics: Option<GeospatialStatsData>,
    /// Data-page locations relative to the start of `data_pages` (shifted to absolute file
    /// offsets by [`super::RowGroupWriter::add_column_chunk`]).
    pub(crate) page_locations: Vec<PageLocation>,
    pub(crate) unencoded_byte_array_data_bytes: Option<Vec<u64>>,
    pub(crate) column_index_data: Option<ColumnIndexData>,
    pub(crate) bloom_filter: Option<Vec<u8>>,
    /// Row-group ordinal bound into encrypted page/Bloom AADs for this chunk (`0` when
    /// unencrypted).
    #[cfg(feature = "encryption")]
    pub(crate) row_group_ordinal: u32,
}

impl FinishedChunkMeta {
    /// Zero-based leaf column index in the schema.
    #[must_use]
    pub const fn column_index(&self) -> u32 {
        self.column_index
    }

    /// Number of value/level entries recorded in this column chunk.
    #[must_use]
    pub const fn num_values(&self) -> u64 {
        self.num_values
    }

    /// Number of top-level rows in this column chunk.
    #[must_use]
    pub const fn num_rows(&self) -> u64 {
        self.num_rows
    }

    /// Total uncompressed bytes (including page headers).
    #[must_use]
    pub const fn total_uncompressed_size(&self) -> u64 {
        self.total_uncompressed_size
    }

    /// Total compressed/stored bytes (including page headers).
    #[must_use]
    pub const fn total_compressed_size(&self) -> u64 {
        self.total_compressed_size
    }

    /// Whether a dictionary page was emitted for this chunk.
    #[must_use]
    pub const fn has_dictionary_page(&self) -> bool {
        self.has_dictionary_page
    }
}

/// Completed column chunk returned by [`ColumnWriter::finish_chunk`].
///
/// Write [`Self::dictionary_page_bytes`] (if `Some`) followed by [`Self::data_page_bytes`]
/// to your output sink, then call [`Self::into_parts`] to register [`FinishedChunkMeta`]
/// with [`super::RowGroupWriter`] and recycle [`ChunkBuffer`].
#[derive(Debug)]
pub struct FinishedChunk {
    meta: FinishedChunkMeta,
    buffer: ChunkBuffer,
}

impl FinishedChunk {
    /// Serialized `DictionaryPage` bytes (`[PageHeader][body]`), if this chunk has one.
    #[must_use]
    pub fn dictionary_page_bytes(&self) -> Option<&[u8]> {
        self.meta
            .has_dictionary_page
            .then_some(self.buffer.dictionary_page.as_slice())
    }

    /// Serialized data pages (`[DataPage 0][DataPage 1]...`) in on-disk order.
    #[must_use]
    pub fn data_page_bytes(&self) -> &[u8] {
        &self.buffer.data_pages
    }

    /// Metadata summary for this column chunk.
    #[must_use]
    pub const fn meta(&self) -> &FinishedChunkMeta {
        &self.meta
    }

    /// Splits this chunk into its metadata summary and reusable [`ChunkBuffer`].
    #[must_use]
    pub fn into_parts(self) -> (FinishedChunkMeta, ChunkBuffer) {
        (self.meta, self.buffer)
    }
}

/// Ownership state of the caller-supplied [`ChunkBuffer`] inside [`ColumnWriter`].
#[derive(Debug, Default)]
enum ChunkState {
    #[default]
    Idle,
    /// Chunk is actively accepting batches and flushing pages into this buffer.
    Active(ChunkBuffer),
    /// Previous chunk failed; buffer is preserved for [`ColumnWriter::abort_chunk`] until
    /// reclaimed or replaced by a subsequent [`ColumnWriter::begin_chunk`].
    Aborted(ChunkBuffer),
}

impl ChunkState {
    #[inline]
    const fn is_active(&self) -> bool {
        matches!(self, Self::Active(_))
    }

    #[inline]
    fn active_mut(&mut self) -> Option<&mut ChunkBuffer> {
        match self {
            Self::Active(buf) => Some(buf),
            Self::Idle | Self::Aborted(_) => None,
        }
    }

    #[inline]
    fn take_active(&mut self) -> Option<ChunkBuffer> {
        if self.is_active() {
            match std::mem::take(self) {
                Self::Active(buf) => Some(buf),
                Self::Idle | Self::Aborted(_) => None,
            }
        } else {
            None
        }
    }

    #[inline]
    fn transition_to_aborted(&mut self) {
        if let Some(buf) = self.take_active() {
            *self = Self::Aborted(buf);
        }
    }

    #[inline]
    fn take_any(&mut self) -> Option<ChunkBuffer> {
        match std::mem::take(self) {
            Self::Active(buf) | Self::Aborted(buf) => Some(buf),
            Self::Idle => None,
        }
    }
}

/// Dictionary encoding lifecycle state for the active column chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DictState {
    /// Dictionary encoding is disabled or was abandoned for this chunk.
    Inactive,
    /// Dictionary encoding is active and accepting entries within its cap.
    Active,
    /// Dictionary soft cap was exceeded mid-record on a nested column; finish the current
    /// record using dictionary IDs, then flush and switch to fallback at the next `rep == 0`.
    SoftCapped,
}

impl DictState {
    #[inline]
    const fn is_active(self) -> bool {
        !matches!(self, Self::Inactive)
    }
}

/// Per-column encryption configuration and reusable scratch buffers held by [`ColumnWriter`].
#[cfg(feature = "encryption")]
#[derive(Debug)]
struct ColumnCryptoState {
    key: AesKey,
    cipher_mode: CipherMode,
    file_aad: FileAad,
    column_ordinal: i16,
    next_row_group_ordinal: u32,
    active_row_group_ordinal: u32,
    data_page_ordinal: u32,
    encryptor: Option<ColumnEncryptor>,
    aad_buf: Vec<u8>,
    header_buf: Vec<u8>,
    body_buf: Vec<u8>,
}

#[cfg(feature = "encryption")]
impl ColumnCryptoState {
    fn from_options(
        node: crate::schema::Node<'_>,
        column_index: u32,
        options: &WriterOptions,
    ) -> Result<Option<Self>, WriteError> {
        let Some(enc) = options.encryption_properties() else {
            return Ok(None);
        };
        let dotted_path = node.path().join(".");
        let Some((key, _key_meta, _uses_footer_key)) = enc.column_key_for(&dotted_path) else {
            return Ok(None);
        };
        let Ok(column_ordinal) = i16::try_from(column_index) else {
            return Err(WriteError::Crypto(CryptoError::OrdinalOutOfRange));
        };
        Ok(Some(Self {
            key: key.clone(),
            cipher_mode: enc.cipher_mode(),
            file_aad: enc.file_aad(),
            column_ordinal,
            next_row_group_ordinal: 0,
            active_row_group_ordinal: 0,
            data_page_ordinal: 0,
            encryptor: None,
            aad_buf: Vec::new(),
            header_buf: Vec::new(),
            body_buf: Vec::new(),
        }))
    }

    fn next_data_page_crypto(&mut self) -> Result<Option<PageCrypto<'_>>, WriteError> {
        let Some(encryptor) = self.encryptor.as_ref() else {
            return Ok(None);
        };
        let Ok(ordinal) = i16::try_from(self.data_page_ordinal) else {
            return Err(WriteError::Crypto(CryptoError::OrdinalOutOfRange));
        };
        Ok(Some(PageCrypto {
            encryptor,
            page_aad: PageAad::Data { ordinal },
            aad_buf: &mut self.aad_buf,
            header_buf: &mut self.header_buf,
            body_buf: &mut self.body_buf,
        }))
    }
}

/// Reusable sans-I/O writer for one leaf column.
#[derive(Debug)]
pub struct ColumnWriter {
    column_index: u32,
    physical_type: PhysicalType,
    logical_type: Option<LogicalType>,
    type_length: Option<u32>,
    def_level_max: u8,
    rep_level_max: u8,
    level_geom: LevelGeometry,
    validate_utf8: bool,
    options: ResolvedColumnOptions,

    /// Caller-owned buffer lifecycle state (`Idle` / `Active` / `Aborted`).
    chunk_state: ChunkState,

    // Dictionary state for the active chunk.
    dict: Option<DictionaryTable>,
    dict_state: DictState,
    dict_pages_flushed: u32,
    /// Cross-batch remap cache for `ValuesInput::Dictionary` (`u32::MAX` = unmapped).
    dict_remap: Vec<u32>,
    dict_remap_identity: Option<u64>,

    // Statistics, page-index, level-histogram, and optional Bloom filter builders.
    stats: StatsAccumulator,
    histograms: LevelHistograms,
    bloom: Option<BloomFilterBuilder>,

    // Open-page staging buffers (reused across pages and row groups).
    page_value_count: u32,
    page_null_count: u32,
    page_row_count: u32,
    page_byte_array_bytes: u64,
    page_plain_bytes: Vec<u8>,
    page_encoded_bytes: Vec<u8>,
    page_bool_encoder: PlainBoolEncoder,
    page_dict_ids: Vec<u32>,
    def_level_encoder: RleEncoder,
    rep_level_encoder: RleEncoder,
    dict_rle_encoder: RleEncoder,
    dict_page_scratch: Vec<u8>,

    // Non-dictionary encoding selection, ALP cache, and V2 compression backoff.
    locked_encoding: Option<Encoding>,
    alp_cache: AlpSampleCache,
    alp_consecutive_fallbacks: u8,
    v2_backoff: V2CompressionBackoff,
    encoding_scratch: EncodingScratch,

    // Chunk-level accumulators.
    chunk_num_values: u64,
    chunk_num_rows: u64,
    chunk_byte_array_bytes: u64,
    chunk_uncompressed_bytes: u64,
    chunk_compressed_bytes: u64,
    chunk_encodings: Encodings,
    chunk_encoding_stats: Vec<EncodingStat>,
    chunk_page_locations: Vec<PageLocation>,
    chunk_byte_array_page_bytes: Vec<u64>,
    chunk_suppress_page_index: bool,
    #[cfg(feature = "encryption")]
    crypto: Option<ColumnCryptoState>,
}

impl ColumnWriter {
    /// Creates a reusable writer for leaf `column_index` of `schema`.
    ///
    /// # Errors
    ///
    /// Returns [`WriteError::ColumnOutOfRange`] if `column_index >= schema.column_count()`,
    /// or [`WriteError::UnsupportedCodec`] / [`WriteError::UnsupportedEncoding`] /
    /// [`WriteError::InvalidOption`] if the column's resolved options are invalid.
    pub fn new(
        schema: &Schema,
        column_index: u32,
        options: &WriterOptions,
    ) -> Result<Self, WriteError> {
        let Some(node) = schema.column(column_index) else {
            return Err(WriteError::ColumnOutOfRange {
                column_index,
                column_count: schema.column_count(),
            });
        };
        let Some(physical_type) = node.physical_type() else {
            return Err(WriteError::ColumnOutOfRange {
                column_index,
                column_count: schema.column_count(),
            });
        };
        let resolved = options.resolve_column(schema, column_index);
        resolved.validate_for_column(physical_type)?;

        let logical_type = node.logical_type();
        let validate_utf8 = resolved.validate_utf8
            && matches!(
                logical_type,
                Some(LogicalType::String | LogicalType::Enum | LogicalType::Json)
            );
        let (dict, stats, bloom) =
            build_column_aux(physical_type, logical_type, node.type_length(), &resolved);
        let level_geom = LevelGeometry::from_leaf(node);
        let histograms = LevelHistograms::new(level_geom.def_max, level_geom.rep_max);
        let def_bw = bit_width_for_max(level_geom.def_max);
        let rep_bw = bit_width_for_max(level_geom.rep_max);

        #[cfg(feature = "encryption")]
        let crypto = ColumnCryptoState::from_options(node, column_index, options)?;

        Ok(Self {
            column_index,
            physical_type,
            logical_type,
            type_length: node.type_length(),
            def_level_max: level_geom.def_max,
            rep_level_max: level_geom.rep_max,
            level_geom,
            validate_utf8,
            options: resolved,
            chunk_state: ChunkState::Idle,
            dict,
            dict_state: DictState::Inactive,
            dict_pages_flushed: 0,
            dict_remap: Vec::new(),
            dict_remap_identity: None,
            stats,
            histograms,
            bloom,
            page_value_count: 0,
            page_null_count: 0,
            page_row_count: 0,
            page_byte_array_bytes: 0,
            page_plain_bytes: Vec::new(),
            page_encoded_bytes: Vec::new(),
            page_bool_encoder: PlainBoolEncoder::new(),
            page_dict_ids: Vec::new(),
            def_level_encoder: RleEncoder::new(def_bw),
            rep_level_encoder: RleEncoder::new(rep_bw),
            dict_rle_encoder: RleEncoder::new(0),
            dict_page_scratch: Vec::new(),
            locked_encoding: None,
            alp_cache: AlpSampleCache::default(),
            alp_consecutive_fallbacks: 0,
            v2_backoff: V2CompressionBackoff::default(),
            encoding_scratch: EncodingScratch::default(),
            chunk_num_values: 0,
            chunk_num_rows: 0,
            chunk_byte_array_bytes: 0,
            chunk_uncompressed_bytes: 0,
            chunk_compressed_bytes: 0,
            chunk_encodings: Encodings::default(),
            chunk_encoding_stats: Vec::new(),
            chunk_page_locations: Vec::new(),
            chunk_byte_array_page_bytes: Vec::new(),
            chunk_suppress_page_index: false,
            #[cfg(feature = "encryption")]
            crypto,
        })
    }

    /// Leaf column index this writer produces chunks for.
    #[must_use]
    pub const fn column_index(&self) -> u32 {
        self.column_index
    }

    /// Estimated encoded uncompressed bytes accumulated in the active chunk (flushed pages
    /// + open page + dictionary), used by higher-level writers to decide row-group splits.
    #[must_use]
    pub fn estimated_uncompressed_bytes(&self) -> u64 {
        let open_values = if self.dict_state.is_active() {
            (self.page_dict_ids.len() as u64) * 2
        } else if self.physical_type == PhysicalType::Boolean {
            self.page_bool_encoder.byte_len() as u64
        } else {
            self.page_plain_bytes.len() as u64
        };
        let dict_bytes = self.dict.as_ref().map_or(0, DictionaryTable::plain_bytes);
        self.chunk_uncompressed_bytes
            .saturating_add(open_values)
            .saturating_add(dict_bytes)
    }

    /// Starts a new column chunk, taking ownership of `buf` (cleared while preserving
    /// capacities).
    ///
    /// When Parquet Modular Encryption is enabled for this column, binds the chunk's AADs
    /// to the next sequential row-group ordinal (`0, 1, 2, ...`). To encode row groups out
    /// of order or in parallel, use [`Self::begin_chunk_for_row_group`].
    ///
    /// # Errors
    ///
    /// Returns [`WriteError::ChunkAlreadyStarted`] if a chunk is already active, or
    /// [`WriteError::Crypto`] if an encrypted column's row-group ordinal exceeds `i16::MAX`.
    pub fn begin_chunk(&mut self, buf: ChunkBuffer) -> Result<(), WriteError> {
        #[cfg(feature = "encryption")]
        let rg_ordinal = self.crypto.as_ref().map_or(0, |c| c.next_row_group_ordinal);
        #[cfg(not(feature = "encryption"))]
        let rg_ordinal = 0;
        self.begin_chunk_with_ordinal(buf, rg_ordinal)
    }

    /// Starts a new column chunk for an explicit `row_group_ordinal`, taking ownership of
    /// `buf` (cleared while preserving capacities).
    ///
    /// Required only when writing encrypted row groups out of order or across worker
    /// threads, so page and Bloom-filter AADs bind to the exact row-group ordinal registered
    /// with [`super::FileWriter`].
    ///
    /// # Errors
    ///
    /// Returns [`WriteError::ChunkAlreadyStarted`] if a chunk is already active, or
    /// [`WriteError::Crypto`] if `row_group_ordinal > i16::MAX` for an encrypted column.
    #[cfg(feature = "encryption")]
    pub fn begin_chunk_for_row_group(
        &mut self,
        buf: ChunkBuffer,
        row_group_ordinal: u32,
    ) -> Result<(), WriteError> {
        self.begin_chunk_with_ordinal(buf, row_group_ordinal)
    }

    fn begin_chunk_with_ordinal(
        &mut self,
        mut buf: ChunkBuffer,
        row_group_ordinal: u32,
    ) -> Result<(), WriteError> {
        if self.chunk_state.is_active() {
            return Err(WriteError::ChunkAlreadyStarted);
        }
        #[cfg(feature = "encryption")]
        let new_encryptor = if let Some(crypto) = &self.crypto {
            let Ok(rg_ord_i16) = i16::try_from(row_group_ordinal) else {
                return Err(WriteError::Crypto(CryptoError::OrdinalOutOfRange));
            };
            Some(ColumnEncryptor::new(
                crypto.key.clone(),
                crypto.cipher_mode,
                crypto.file_aad.clone(),
                rg_ord_i16,
                crypto.column_ordinal,
            ))
        } else {
            None
        };
        #[cfg(not(feature = "encryption"))]
        let _ = row_group_ordinal;

        buf.clear();
        self.chunk_state = ChunkState::Active(buf);
        self.reset_chunk_state();
        #[cfg(feature = "encryption")]
        if let Some(crypto) = &mut self.crypto {
            crypto.active_row_group_ordinal = row_group_ordinal;
            crypto.data_page_ordinal = 0;
            crypto.encryptor = new_encryptor;
        }
        Ok(())
    }

    /// Aborts the active (or previously errored) chunk and returns its [`ChunkBuffer`] so
    /// capacities can be recycled.
    pub fn abort_chunk(&mut self) -> Option<ChunkBuffer> {
        self.reset_chunk_state();
        self.chunk_state.take_any()
    }

    /// Appends one batch of rows to the active column chunk, flushing completed data pages
    /// into the active [`ChunkBuffer`] as page size/row limits are reached.
    ///
    /// On error, the writer transitions to an aborted state so a stray [`Self::finish_chunk`]
    /// fails cleanly; call [`Self::abort_chunk`] to reclaim the [`ChunkBuffer`].
    ///
    /// # Errors
    ///
    /// Returns [`WriteError`] on contract, type, UTF-8, offset, decimal, limit, or
    /// compression errors.
    pub fn write_batch(
        &mut self,
        input: ColumnInput<'_>,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        if !self.chunk_state.is_active() {
            return Err(WriteError::ChunkNotStarted);
        }
        let result = self.write_batch_inner(input, compressors);
        if result.is_err() {
            self.chunk_state.transition_to_aborted();
            self.reset_chunk_state();
        }
        result
    }

    /// Finalizes the active column chunk, flushing the trailing data page and emitting the
    /// `DictionaryPage` (if any) into `ChunkBuffer::dictionary_page`.
    ///
    /// # Errors
    ///
    /// Returns [`WriteError::ChunkNotStarted`] if no chunk is active, or a page/codec
    /// error if flushing fails.
    pub fn finish_chunk(
        &mut self,
        compressors: &mut Compressors,
    ) -> Result<FinishedChunk, WriteError> {
        if !self.chunk_state.is_active() {
            return Err(WriteError::ChunkNotStarted);
        }
        let res = self.finish_chunk_inner(compressors);
        if res.is_err() {
            self.chunk_state.transition_to_aborted();
            self.reset_chunk_state();
        }
        res
    }

    fn reset_chunk_state(&mut self) {
        if let Some(dict) = &mut self.dict {
            dict.clear();
            self.dict_state = DictState::Active;
        } else {
            self.dict_state = DictState::Inactive;
        }
        self.dict_pages_flushed = 0;
        self.dict_remap.clear();
        self.dict_remap_identity = None;
        self.stats.reset_chunk();
        self.histograms.reset_chunk();
        if let Some(bloom) = &mut self.bloom {
            bloom.reset(self.dict_state.is_active());
        }
        self.locked_encoding = None;
        self.alp_cache = AlpSampleCache::default();
        self.alp_consecutive_fallbacks = 0;
        self.v2_backoff.reset();
        self.reset_open_page();
        self.chunk_num_values = 0;
        self.chunk_num_rows = 0;
        self.chunk_byte_array_bytes = 0;
        self.chunk_uncompressed_bytes = 0;
        self.chunk_compressed_bytes = 0;
        self.chunk_encodings = Encodings::default();
        self.chunk_encoding_stats.clear();
        self.chunk_page_locations.clear();
        self.chunk_byte_array_page_bytes.clear();
        self.chunk_suppress_page_index = false;
        #[cfg(feature = "encryption")]
        if let Some(crypto) = &mut self.crypto {
            crypto.data_page_ordinal = 0;
            crypto.encryptor = None;
        }
    }

    fn reset_open_page(&mut self) {
        self.page_value_count = 0;
        self.page_null_count = 0;
        self.page_row_count = 0;
        self.page_byte_array_bytes = 0;
        self.page_plain_bytes.clear();
        self.page_bool_encoder.clear();
        self.page_dict_ids.clear();
        if self.def_level_max > 0 {
            self.def_level_encoder
                .reset(bit_width_for_max(self.def_level_max));
        }
        if self.rep_level_max > 0 {
            self.rep_level_encoder
                .reset(bit_width_for_max(self.rep_level_max));
        }
    }

    fn record_encoding_stat(&mut self, page_type: PageType, encoding: Encoding) {
        self.chunk_encodings.insert(encoding);
        if let Some(stat) = self
            .chunk_encoding_stats
            .iter_mut()
            .find(|s| s.page_type == page_type && s.encoding == encoding)
        {
            stat.count = stat.count.saturating_add(1);
        } else {
            self.chunk_encoding_stats.push(EncodingStat {
                page_type,
                encoding,
                count: 1,
            });
        }
    }

    /// Transitions dictionary state to inactive and clears the cross-batch remap cache.
    #[inline]
    fn deactivate_dictionary(&mut self) {
        self.dict_state = DictState::Inactive;
        self.dict_remap.clear();
        self.dict_remap_identity = None;
    }

    /// Refreshes `dict_remap` when pre-dictionary input is supplied unless the caller's
    /// dictionary identity and length match the cached mapping.
    fn prepare_dict_remap(&mut self, dictionary: DictionaryValuesInput<'_>) {
        if !self.dict_state.is_active() {
            return;
        }
        let dict_len = dictionary.len() as usize;
        let reuse_remap = dictionary.identity().is_some()
            && dictionary.identity() == self.dict_remap_identity
            && self.dict_remap.len() == dict_len;
        if !reuse_remap {
            self.dict_remap.clear();
            self.dict_remap.resize(dict_len, u32::MAX);
            self.dict_remap_identity = dictionary.identity();
        }
    }

    /// Records one flat null row (used by scalar fallback loops).
    #[inline]
    fn push_flat_null(&mut self) {
        if self.def_level_max > 0 {
            self.def_level_encoder.push(0);
        }
        self.page_value_count += 1;
        self.page_null_count += 1;
        self.page_row_count += 1;
    }

    #[inline]
    fn rows_until_page_limit(&self) -> usize {
        self.options
            .data_page_row_count_limit
            .saturating_sub(self.page_row_count)
            .max(1) as usize
    }

    #[inline]
    fn dict_ids_until_page_limit(&self) -> usize {
        let target = self.options.data_page_size_target as usize;
        let bytes_left = target.saturating_sub(self.page_dict_ids.len().saturating_mul(2));
        (bytes_left / 2).max(1)
    }

    #[inline]
    fn should_flush_page(&self) -> bool {
        if self.page_row_count >= self.options.data_page_row_count_limit {
            return true;
        }
        let target = self.options.data_page_size_target as usize;
        if self.dict_state.is_active() {
            // Conservative uncompressed estimate for dictionary IDs (~2 bytes/ID).
            self.page_dict_ids.len().saturating_mul(2) >= target
        } else if self.physical_type == PhysicalType::Boolean {
            self.page_bool_encoder.byte_len() >= target
        } else {
            self.page_plain_bytes.len() >= target
        }
    }

    fn write_batch_inner(
        &mut self,
        input: ColumnInput<'_>,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        if self.def_level_max > 1
            || self.rep_level_max > 0
            || (self.def_level_max == 1
                && input.definition_levels().is_some()
                && input.validity().is_none())
        {
            return self.write_nested_batch(input, compressors);
        }
        if input.definition_levels().is_some() {
            return Err(WriteError::UnexpectedLevels {
                level_kind: "definition",
            });
        }
        if input.repetition_levels().is_some() {
            return Err(WriteError::UnexpectedLevels {
                level_kind: "repetition",
            });
        }

        let row_count = input.row_count() as usize;
        let validity = self.validate_flat_validity(input, row_count)?;
        validate_values_layout(
            input.values(),
            self.physical_type,
            self.type_length,
            row_count,
        )?;
        if row_count == 0 {
            return Ok(());
        }

        // Fast path: all-null batch on an optional column.
        let validity_is_all_null = match validity {
            ValidityInput::AllNull => true,
            ValidityInput::AllValid => false,
            ValidityInput::Bitmap(bits) => bits.count_ones() == 0,
        };
        if validity_is_all_null {
            if self.def_level_max == 0 {
                return Err(WriteError::UnexpectedValidity);
            }
            return self.write_all_null_rows(row_count, compressors);
        }
        if matches!(input.values(), ValuesInput::AllNull) {
            return Err(WriteError::InputLengthMismatch {
                expected: row_count,
                found: 0,
            });
        }

        match input.values() {
            ValuesInput::AllNull => unreachable!("handled above"),
            ValuesInput::Dictionary {
                keys,
                key_width,
                dictionary,
            } => self.write_dictionary_input(
                keys,
                key_width,
                dictionary,
                validity,
                row_count,
                compressors,
            ),
            ValuesInput::Bitmap(bits) => {
                self.write_boolean_batch(bits, validity, row_count, compressors)
            }
            ValuesInput::Fixed { values, value_size } => self.write_fixed_batch(
                values,
                value_size as usize,
                validity,
                row_count,
                compressors,
            ),
            ValuesInput::NarrowInt { values, width } => {
                self.write_narrow_int_batch(values, width, validity, row_count, compressors)
            }
            ValuesInput::Decimal {
                values,
                input_width,
            } => self.write_decimal_batch(values, input_width, validity, row_count, compressors),
            ValuesInput::ByteArray32 { values, offsets } => self.write_flat_bytes_batch(
                validity,
                row_count,
                |slot| byte_array32_slot(values, offsets, slot),
                compressors,
            ),
            ValuesInput::ByteArray64 { values, offsets } => self.write_flat_bytes_batch(
                validity,
                row_count,
                |slot| byte_array64_slot(values, offsets, slot),
                compressors,
            ),
            ValuesInput::ByteView { views, buffers } => self.write_flat_bytes_batch(
                validity,
                row_count,
                |slot| byte_view_slot(views, buffers, slot),
                compressors,
            ),
        }
    }

    fn validate_flat_validity<'a>(
        &self,
        input: ColumnInput<'a>,
        row_count: usize,
    ) -> Result<ValidityInput<'a>, WriteError> {
        if self.def_level_max == 0 {
            if input.validity().is_some() {
                return Err(WriteError::UnexpectedValidity);
            }
            if matches!(input.values(), ValuesInput::AllNull) && row_count > 0 {
                return Err(WriteError::UnexpectedValidity);
            }
            return Ok(ValidityInput::AllValid);
        }
        let Some(val) = input.validity() else {
            return Err(WriteError::MissingValidity);
        };
        if let ValidityInput::Bitmap(bits) = val
            && bits.len() != row_count
        {
            return Err(WriteError::InputLengthMismatch {
                expected: row_count,
                found: bits.len(),
            });
        }
        Ok(val)
    }
}

/// Constructs the auxiliary per-column builders (`DictionaryTable`, `StatsAccumulator`,
/// `BloomFilterBuilder`) from resolved options.
fn build_column_aux(
    physical_type: PhysicalType,
    logical_type: Option<LogicalType>,
    type_length: Option<u32>,
    resolved: &ResolvedColumnOptions,
) -> (
    Option<DictionaryTable>,
    StatsAccumulator,
    Option<BloomFilterBuilder>,
) {
    let dict = (resolved.dictionary_enabled && physical_type != PhysicalType::Boolean).then(|| {
        DictionaryTable::new(
            physical_type,
            type_length,
            resolved.dictionary_page_size_limit,
            resolved.dictionary_entry_count_limit,
        )
    });
    let stats = StatsAccumulator::new(
        physical_type,
        logical_type,
        type_length,
        ColumnOrder::TypeDefined,
        resolved.profile,
        resolved.statistics_level,
        resolved.statistics_truncate_length,
        resolved.column_index_truncate_length,
        resolved.limits.page_index_size_max(),
    );
    // Parquet does not support Bloom filters on `BOOLEAN`.
    let bloom = (physical_type != PhysicalType::Boolean)
        .then(|| {
            resolved
                .bloom_filter
                .map(|opts| BloomFilterBuilder::new(opts.fpp(), opts.max_bytes(), opts.ndv()))
        })
        .flatten();
    (dict, stats, bloom)
}

/// Inserts a raw physical value into `bloom`, preserving raw IEEE-754 bytes for floats
/// while also inserting `+0.0` whenever `-0.0` is observed.
#[inline]
pub(super) fn insert_bloom_raw(
    bloom: &mut BloomFilterBuilder,
    physical_type: PhysicalType,
    logical_type: Option<LogicalType>,
    raw: &[u8],
) {
    match physical_type {
        PhysicalType::Float => {
            if let Ok(arr) = <[u8; 4]>::try_from(raw) {
                bloom.insert_f32(f32::from_le_bytes(arr));
            }
        }
        PhysicalType::Double => {
            if let Ok(arr) = <[u8; 8]>::try_from(raw) {
                bloom.insert_f64(f64::from_le_bytes(arr));
            }
        }
        PhysicalType::FixedLenByteArray if logical_type == Some(LogicalType::Float16) => {
            if let Ok(arr) = <[u8; 2]>::try_from(raw) {
                bloom.insert_f16(u16::from_le_bytes(arr));
            }
        }
        _ => bloom.insert_bytes(raw),
    }
}
