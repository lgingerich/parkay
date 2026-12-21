//! Sans-I/O single-column Parquet writer with owned [`ChunkBuffer`] handoff.

#[cfg(feature = "encryption")]
use crate::crypto::{AesKey, CipherMode, ColumnEncryptor, FileAad, PageAad};
use crate::encoding::alp::{AlpSampleCache, encode_alp_f32_bytes, encode_alp_f64_bytes};
use crate::encoding::byte_stream_split::encode_byte_stream_split;
use crate::encoding::delta_binary_packed::{
    encode_delta_binary_packed_i32_bytes, encode_delta_binary_packed_i64_bytes,
};
use crate::encoding::delta_byte_array::{
    encode_delta_byte_array_fixed, encode_delta_byte_array_plain,
};
use crate::encoding::delta_length_byte_array::encode_delta_length_byte_array_plain;
use crate::encoding::plain::{PlainBoolEncoder, encode_plain_byte_array};
use crate::encoding::rle::{RleEncoder, bit_width_for_max};
#[cfg(feature = "encryption")]
use crate::errors::CryptoError;
use crate::errors::WriteError;
use crate::index::{BloomFilterBuilder, PageLocation};
#[cfg(feature = "encryption")]
use crate::page::write::PageCrypto;
use crate::page::write::{
    V2CompressionBackoff, WrittenPageMeta, write_dictionary_page, write_v1_data_page,
    write_v2_data_page,
};
use crate::page::{Compression, Compressors};
use crate::schema::Schema;
use crate::types::{
    ColumnOrder, CompressionCodec, Encoding, Encodings, LogicalType, PageType, PhysicalType,
};

use super::dictionary::{DictInsertOutcome, DictionaryTable};
use super::input::{
    ColumnInput, DecimalInputWidth, DictionaryKeyWidth, DictionaryValuesInput, NarrowIntInput,
    ValidityInput, ValuesInput, byte_array32_slot, byte_array64_slot, byte_view_slot, check_utf8,
    decimal_slot_to_be, validate_values_layout,
};
use super::levels::{ChunkSizeStatistics, LevelGeometry, LevelHistograms};
use super::options::{
    EncodingPolicy, PageVersion, ResolvedColumnOptions, StatisticsLevel, WriterOptions,
};
use super::selector::{EncodingScratch, select_boolean_encoding, select_encoding};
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
        let Ok(ordinal) = i16::try_from(self.data_page_ordinal) else {
            return Err(WriteError::Crypto(CryptoError::OrdinalOutOfRange));
        };
        Ok(self.encryptor.as_ref().map(|encryptor| PageCrypto {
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

    /// Caller-owned output buffer while a chunk is active (`None` when idle or errored).
    active_buf: Option<ChunkBuffer>,
    /// Reclaimed buffer held after an error until the caller invokes [`Self::abort_chunk`].
    aborted_buf: Option<ChunkBuffer>,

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
            active_buf: None,
            aborted_buf: None,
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
        if self.active_buf.is_some() {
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

        self.aborted_buf = None;
        buf.clear();
        self.active_buf = Some(buf);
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
        self.active_buf.take().or_else(|| self.aborted_buf.take())
    }

    /// Appends one batch of rows to the active column chunk, flushing completed data pages
    /// into the active [`ChunkBuffer`] as page size/row limits are reached.
    ///
    /// On error, the writer transitions to an idle state so a stray [`Self::finish_chunk`]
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
        if self.active_buf.is_none() {
            return Err(WriteError::ChunkNotStarted);
        }
        let result = self.write_batch_inner(input, compressors);
        if result.is_err() {
            // Transition to idle/error state and stash buffer for `abort_chunk()`.
            self.aborted_buf = self.active_buf.take();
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
        if self.active_buf.is_none() {
            return Err(WriteError::ChunkNotStarted);
        }
        let res = self.finish_chunk_inner(compressors);
        if res.is_err() {
            self.aborted_buf = self.active_buf.take();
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
            ValuesInput::ByteArray32 { values, offsets } => {
                self.write_byte_array32_batch(values, offsets, validity, row_count, compressors)
            }
            ValuesInput::ByteArray64 { values, offsets } => {
                self.write_byte_array64_batch(values, offsets, validity, row_count, compressors)
            }
            ValuesInput::ByteView { views, buffers } => {
                self.write_byte_view_batch(views, buffers, validity, row_count, compressors)
            }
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

    #[expect(
        clippy::too_many_lines,
        reason = "chunked nested batch dispatcher across all ValuesInput variants"
    )]
    fn write_nested_batch(
        &mut self,
        input: ColumnInput<'_>,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        if input.validity().is_some() {
            return Err(WriteError::UnexpectedValidity);
        }
        let Some(defs) = input.definition_levels() else {
            return Err(WriteError::MissingLevels {
                level_kind: "definition",
            });
        };
        let reps = input.repetition_levels();
        let row_count = input.row_count() as usize;
        let (slot_count, non_null_count) = self.level_geom.validate_batch(defs, reps, row_count)?;

        if matches!(input.values(), ValuesInput::AllNull) {
            if non_null_count > 0 {
                return Err(WriteError::InputLengthMismatch {
                    expected: slot_count,
                    found: 0,
                });
            }
        } else {
            validate_values_layout(
                input.values(),
                self.physical_type,
                self.type_length,
                slot_count,
            )?;
        }
        if defs.is_empty() {
            return Ok(());
        }

        if let ValuesInput::Dictionary { .. } = input.values() {
            return self.write_nested_dictionary_batch(input, defs, reps, slot_count, compressors);
        }

        let def_max = self.def_level_max;
        let leaf_slot_def_min = self.level_geom.leaf_slot_def_min;
        let mut entry_idx = 0_usize;
        let mut slot_idx = 0_usize;
        let mut dec_scratch = [0_u8; 32];

        while entry_idx < defs.len() {
            if self.page_value_count > 0 {
                if self.dict_state == DictState::SoftCapped {
                    self.flush_open_page(compressors)?;
                    self.activate_bloom_from_dict();
                    self.dict_state = DictState::Inactive;
                    self.dict_remap.clear();
                    self.dict_remap_identity = None;
                } else if self.should_flush_page() {
                    self.flush_open_page(compressors)?;
                }
            }

            let row_budget = self.rows_until_page_limit();
            let value_budget = (i32::MAX as u32 - self.page_value_count) as usize;
            if value_budget == 0 {
                return Err(WriteError::PageTooLarge {
                    size: u64::from(self.page_value_count) + 1,
                    limit: i32::MAX as u64,
                });
            }
            let fixed_non_null_budget = match input.values() {
                ValuesInput::Fixed { value_size, .. } if !self.dict_state.is_active() => {
                    let bytes_left = (self.options.data_page_size_target as usize)
                        .saturating_sub(self.page_plain_bytes.len());
                    Some((bytes_left / (value_size as usize).max(1)).max(1))
                }
                _ => None,
            };

            let chunk = find_nested_chunk(
                defs,
                reps,
                entry_idx,
                def_max,
                leaf_slot_def_min,
                row_budget,
                value_budget,
                fixed_non_null_budget,
            )?;
            let c_defs = &defs[entry_idx..chunk.end];
            let c_reps = reps.map(|rs| &rs[entry_idx..chunk.end]);

            let accepted = match input.values() {
                ValuesInput::AllNull => {
                    self.commit_nested_levels(c_reps, c_defs, chunk.rows, 0);
                    chunk
                }
                ValuesInput::Bitmap(bits) => {
                    let mut saw_false = false;
                    let mut saw_true = false;
                    let mut cur_slot = slot_idx;
                    for &d in c_defs {
                        if d == def_max {
                            let val = bits.is_set(cur_slot);
                            self.page_bool_encoder.push_bit(val);
                            saw_true |= val;
                            saw_false |= !val;
                            cur_slot += 1;
                        } else if d >= leaf_slot_def_min {
                            cur_slot += 1;
                        }
                    }
                    self.stats
                        .update_bool_summary(chunk.non_null as u64, saw_false, saw_true);
                    self.commit_nested_levels(c_reps, c_defs, chunk.rows, chunk.non_null);
                    chunk
                }
                ValuesInput::Fixed { values, value_size } => self.write_nested_fixed_chunk(
                    values,
                    value_size as usize,
                    c_defs,
                    c_reps,
                    slot_idx,
                    chunk,
                    compressors,
                )?,
                ValuesInput::ByteView { views, buffers } => self.write_nested_bytes_chunk(
                    c_defs,
                    c_reps,
                    slot_idx,
                    chunk,
                    |s| byte_view_slot(views, buffers, s),
                    compressors,
                )?,
                ValuesInput::ByteArray32 { values, offsets } => self.write_nested_bytes_chunk(
                    c_defs,
                    c_reps,
                    slot_idx,
                    chunk,
                    |s| byte_array32_slot(values, offsets, s),
                    compressors,
                )?,
                ValuesInput::ByteArray64 { values, offsets } => self.write_nested_bytes_chunk(
                    c_defs,
                    c_reps,
                    slot_idx,
                    chunk,
                    |s| byte_array64_slot(values, offsets, s),
                    compressors,
                )?,
                ValuesInput::NarrowInt { values, width } => self.write_nested_narrow_int_chunk(
                    values,
                    width,
                    c_defs,
                    c_reps,
                    slot_idx,
                    chunk,
                    compressors,
                )?,
                ValuesInput::Decimal {
                    values,
                    input_width,
                } => self.write_nested_decimal_chunk(
                    values,
                    input_width,
                    c_defs,
                    c_reps,
                    slot_idx,
                    chunk,
                    &mut dec_scratch,
                    compressors,
                )?,
                ValuesInput::Dictionary { .. } => unreachable!("handled above"),
            };

            entry_idx = accepted.end;
            slot_idx += accepted.slots;
        }
        debug_assert_eq!(slot_idx, slot_count);
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal chunked nested narrow-int writer"
    )]
    fn write_nested_narrow_int_chunk(
        &mut self,
        values: &[u8],
        width: NarrowIntInput,
        c_defs: &[u8],
        c_reps: Option<&[u8]>,
        slot_start: usize,
        chunk: NestedChunk,
        compressors: &mut Compressors,
    ) -> Result<NestedChunk, WriteError> {
        let def_max = self.def_level_max;
        let leaf_slot_def_min = self.level_geom.leaf_slot_def_min;
        let mut cur_slot = slot_start;
        let mut accepted_end = c_defs.len();
        let mut accepted_rows = 0_usize;
        let mut accepted_non_null = 0_usize;
        for (local_idx, &d) in c_defs.iter().enumerate() {
            let rep = c_reps.map_or(0, |rs| rs[local_idx]);
            if rep == 0 && local_idx > 0 && self.dict_state == DictState::SoftCapped {
                accepted_end = local_idx;
                break;
            }
            if rep == 0 {
                accepted_rows += 1;
            }
            if d == def_max {
                let raw = width.read_i32(values, cur_slot).to_le_bytes();
                if !self.push_nested_fixed_value(&raw, rep > 0, local_idx, compressors)? {
                    accepted_end = local_idx;
                    accepted_rows -= usize::from(rep == 0);
                    break;
                }
                accepted_non_null += 1;
                cur_slot += 1;
            } else if d >= leaf_slot_def_min {
                cur_slot += 1;
            }
        }
        self.commit_nested_levels(
            c_reps.map(|rs| &rs[..accepted_end]),
            &c_defs[..accepted_end],
            accepted_rows,
            accepted_non_null,
        );
        Ok(NestedChunk {
            end: (chunk.end - c_defs.len()) + accepted_end,
            rows: accepted_rows,
            slots: cur_slot - slot_start,
            non_null: accepted_non_null,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal chunked nested decimal writer"
    )]
    fn write_nested_decimal_chunk(
        &mut self,
        values: &[u8],
        input_width: DecimalInputWidth,
        c_defs: &[u8],
        c_reps: Option<&[u8]>,
        slot_start: usize,
        chunk: NestedChunk,
        dec_scratch: &mut [u8; 32],
        compressors: &mut Compressors,
    ) -> Result<NestedChunk, WriteError> {
        let def_max = self.def_level_max;
        let leaf_slot_def_min = self.level_geom.leaf_slot_def_min;
        let mut cur_slot = slot_start;
        let mut accepted_end = c_defs.len();
        let mut accepted_rows = 0_usize;
        let mut accepted_non_null = 0_usize;
        for (local_idx, &d) in c_defs.iter().enumerate() {
            let rep = c_reps.map_or(0, |rs| rs[local_idx]);
            if rep == 0 && local_idx > 0 && self.dict_state == DictState::SoftCapped {
                accepted_end = local_idx;
                break;
            }
            if rep == 0 {
                accepted_rows += 1;
            }
            if d == def_max {
                let ok = match (input_width, self.physical_type) {
                    (DecimalInputWidth::Decimal32, PhysicalType::Int32) => {
                        let raw = &values[cur_slot * 4..(cur_slot + 1) * 4];
                        self.push_nested_fixed_value(raw, rep > 0, local_idx, compressors)?
                    }
                    (DecimalInputWidth::Decimal64, PhysicalType::Int64) => {
                        let raw = &values[cur_slot * 8..(cur_slot + 1) * 8];
                        self.push_nested_fixed_value(raw, rep > 0, local_idx, compressors)?
                    }
                    _ => {
                        let bytes = decimal_slot_to_be(
                            values,
                            input_width,
                            self.physical_type,
                            self.type_length,
                            cur_slot,
                            dec_scratch,
                        )?;
                        if self.physical_type == PhysicalType::ByteArray {
                            self.push_nested_bytes_value(bytes, rep > 0, local_idx, compressors)?
                        } else {
                            self.push_nested_fixed_value(bytes, rep > 0, local_idx, compressors)?
                        }
                    }
                };
                if !ok {
                    accepted_end = local_idx;
                    accepted_rows -= usize::from(rep == 0);
                    break;
                }
                accepted_non_null += 1;
                cur_slot += 1;
            } else if d >= leaf_slot_def_min {
                cur_slot += 1;
            }
        }
        self.commit_nested_levels(
            c_reps.map(|rs| &rs[..accepted_end]),
            &c_defs[..accepted_end],
            accepted_rows,
            accepted_non_null,
        );
        Ok(NestedChunk {
            end: (chunk.end - c_defs.len()) + accepted_end,
            rows: accepted_rows,
            slots: cur_slot - slot_start,
            non_null: accepted_non_null,
        })
    }

    #[inline]
    fn commit_nested_levels(
        &mut self,
        reps: Option<&[u8]>,
        defs: &[u8],
        rows: usize,
        non_null: usize,
    ) {
        if self.rep_level_max > 0
            && let Some(rs) = reps
        {
            self.rep_level_encoder.push_slice_u8(rs);
        }
        if self.def_level_max > 0 {
            self.def_level_encoder.push_slice_u8(defs);
        }
        self.histograms.record_slice(reps, defs);
        self.page_value_count += defs.len() as u32;
        self.page_null_count += (defs.len() - non_null) as u32;
        self.page_row_count += rows as u32;
    }

    /// Pushes one fixed-width value inside a chunked nested batch without touching level
    /// encoders (committed in bulk at chunk end). Returns `false` if a dictionary cap hit at
    /// `rep == 0` requires splitting the chunk before `local_idx`.
    fn push_nested_fixed_value(
        &mut self,
        raw: &[u8],
        mid_record: bool,
        local_idx: usize,
        compressors: &mut Compressors,
    ) -> Result<bool, WriteError> {
        if self.dict_state.is_active()
            && let Some(dict) = self.dict.as_mut()
        {
            let allow_overflow = mid_record && self.dict_pages_flushed > 0;
            let outcome = match raw.len() {
                4 => dict.insert_u32_with_overflow(
                    u32::from_le_bytes(raw.try_into().unwrap_or([0; 4])),
                    allow_overflow,
                ),
                8 => dict.insert_u64_with_overflow(
                    u64::from_le_bytes(raw.try_into().unwrap_or([0; 8])),
                    allow_overflow,
                ),
                _ => dict.insert_bytes_with_overflow(raw, allow_overflow),
            };
            match outcome {
                DictInsertOutcome::Id(id) => {
                    if allow_overflow && dict.is_at_or_above_soft_cap() {
                        self.dict_state = DictState::SoftCapped;
                    }
                    self.page_dict_ids.push(id);
                    if let Some(d) = self.dict.as_ref() {
                        self.stats.update_dict_id(id, d);
                    }
                    if self.dict_pages_flushed == 0
                        && self
                            .dict
                            .as_ref()
                            .is_some_and(DictionaryTable::should_abandon_checkpoint1)
                    {
                        self.abandon_dictionary_on_page_zero();
                    }
                    return Ok(true);
                }
                DictInsertOutcome::LimitReached => {
                    if self.dict_pages_flushed == 0 {
                        self.abandon_dictionary_on_page_zero();
                    } else if local_idx > 0 {
                        self.dict_state = DictState::SoftCapped;
                        return Ok(false);
                    } else {
                        self.handle_dictionary_limit_reached(compressors)?;
                    }
                }
            }
        }
        self.page_plain_bytes.extend_from_slice(raw);
        self.record_plain_stats_and_bloom(raw);
        Ok(true)
    }

    /// Pushes one byte-array value inside a chunked nested batch without touching level
    /// encoders. Returns `false` if a dictionary cap hit at `rep == 0` requires splitting.
    fn push_nested_bytes_value(
        &mut self,
        bytes: &[u8],
        mid_record: bool,
        local_idx: usize,
        compressors: &mut Compressors,
    ) -> Result<bool, WriteError> {
        if self.dict_state.is_active()
            && let Some(dict) = self.dict.as_mut()
        {
            let allow_overflow = mid_record && self.dict_pages_flushed > 0;
            match dict.insert_bytes_with_overflow(bytes, allow_overflow) {
                DictInsertOutcome::Id(id) => {
                    if allow_overflow && dict.is_at_or_above_soft_cap() {
                        self.dict_state = DictState::SoftCapped;
                    }
                    self.page_dict_ids.push(id);
                    self.page_byte_array_bytes += bytes.len() as u64;
                    if let Some(d) = self.dict.as_ref() {
                        self.stats.update_dict_id(id, d);
                    }
                    if self.dict_pages_flushed == 0
                        && self
                            .dict
                            .as_ref()
                            .is_some_and(DictionaryTable::should_abandon_checkpoint1)
                    {
                        self.abandon_dictionary_on_page_zero();
                    }
                    return Ok(true);
                }
                DictInsertOutcome::LimitReached => {
                    if self.dict_pages_flushed == 0 {
                        self.abandon_dictionary_on_page_zero();
                    } else if local_idx > 0 {
                        self.dict_state = DictState::SoftCapped;
                        return Ok(false);
                    } else {
                        self.handle_dictionary_limit_reached(compressors)?;
                    }
                }
            }
        }
        encode_plain_byte_array(&mut self.page_plain_bytes, bytes);
        self.page_byte_array_bytes += bytes.len() as u64;
        self.record_plain_stats_and_bloom(bytes);
        Ok(true)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal chunked nested fixed-width writer"
    )]
    fn write_nested_fixed_chunk(
        &mut self,
        values: &[u8],
        sz: usize,
        c_defs: &[u8],
        c_reps: Option<&[u8]>,
        slot_start: usize,
        chunk: NestedChunk,
        compressors: &mut Compressors,
    ) -> Result<NestedChunk, WriteError> {
        let def_max = self.def_level_max;
        let leaf_slot_def_min = self.level_geom.leaf_slot_def_min;

        if !self.dict_state.is_active() {
            self.write_nested_fixed_plain_slice(
                values,
                sz,
                c_defs,
                slot_start,
                chunk.slots,
                chunk.non_null,
            );
            self.commit_nested_levels(c_reps, c_defs, chunk.rows, chunk.non_null);
            return Ok(chunk);
        }

        let mut cur_slot = slot_start;
        let mut accepted_end = c_defs.len();
        let mut accepted_rows = 0_usize;
        let mut accepted_non_null = 0_usize;
        for (local_idx, &d) in c_defs.iter().enumerate() {
            let rep = c_reps.map_or(0, |rs| rs[local_idx]);
            if rep == 0 && local_idx > 0 && self.dict_state == DictState::SoftCapped {
                accepted_end = local_idx;
                break;
            }
            if rep == 0 {
                accepted_rows += 1;
            }
            if d == def_max {
                let raw = &values[cur_slot * sz..(cur_slot + 1) * sz];
                if !self.push_nested_fixed_value(raw, rep > 0, local_idx, compressors)? {
                    accepted_end = local_idx;
                    accepted_rows -= usize::from(rep == 0);
                    break;
                }
                accepted_non_null += 1;
                cur_slot += 1;
                // If page-0 dictionary abandonment just triggered, finish the rest of the chunk
                // on the bulk PLAIN + SIMD stats path immediately!
                if !self.dict_state.is_active() && local_idx + 1 < c_defs.len() {
                    let rem_defs = &c_defs[local_idx + 1..];
                    let rem_slots = chunk.slots - (cur_slot - slot_start);
                    let rem_non_null = chunk.non_null - accepted_non_null;
                    self.write_nested_fixed_plain_slice(
                        values,
                        sz,
                        rem_defs,
                        cur_slot,
                        rem_slots,
                        rem_non_null,
                    );
                    self.commit_nested_levels(c_reps, c_defs, chunk.rows, chunk.non_null);
                    return Ok(chunk);
                }
            } else if d >= leaf_slot_def_min {
                cur_slot += 1;
            }
        }
        self.commit_nested_levels(
            c_reps.map(|rs| &rs[..accepted_end]),
            &c_defs[..accepted_end],
            accepted_rows,
            accepted_non_null,
        );
        Ok(NestedChunk {
            end: (chunk.end - c_defs.len()) + accepted_end,
            rows: accepted_rows,
            slots: cur_slot - slot_start,
            non_null: accepted_non_null,
        })
    }

    fn write_nested_fixed_plain_slice(
        &mut self,
        values: &[u8],
        sz: usize,
        defs: &[u8],
        slot_start: usize,
        slot_count: usize,
        non_null_count: usize,
    ) {
        if non_null_count == 0 {
            return;
        }
        let plain_start = self.page_plain_bytes.len();
        if non_null_count == slot_count {
            let slice = &values[slot_start * sz..(slot_start + slot_count) * sz];
            self.page_plain_bytes.extend_from_slice(slice);
        } else {
            let def_max = self.def_level_max;
            let leaf_slot_def_min = self.level_geom.leaf_slot_def_min;
            self.page_plain_bytes.reserve(non_null_count * sz);
            let mut cur_slot = slot_start;
            for &d in defs {
                if d == def_max {
                    self.page_plain_bytes
                        .extend_from_slice(&values[cur_slot * sz..(cur_slot + 1) * sz]);
                    cur_slot += 1;
                } else if d >= leaf_slot_def_min {
                    cur_slot += 1;
                }
            }
        }
        let written = &self.page_plain_bytes[plain_start..];
        self.stats.update_fixed_slice(written, sz);
        if let Some(bloom) = self.bloom.as_mut()
            && !bloom.is_deferred()
        {
            for raw in written.chunks_exact(sz) {
                insert_bloom_raw(bloom, self.physical_type, self.logical_type, raw);
            }
        }
    }

    fn write_nested_bytes_chunk<'a>(
        &mut self,
        c_defs: &[u8],
        c_reps: Option<&[u8]>,
        slot_start: usize,
        chunk: NestedChunk,
        mut read_slot: impl FnMut(usize) -> Result<&'a [u8], WriteError>,
        compressors: &mut Compressors,
    ) -> Result<NestedChunk, WriteError> {
        let def_max = self.def_level_max;
        let leaf_slot_def_min = self.level_geom.leaf_slot_def_min;
        let validate_utf8 = self.validate_utf8;
        let mut cur_slot = slot_start;
        let mut accepted_end = c_defs.len();
        let mut accepted_rows = 0_usize;
        let mut accepted_non_null = 0_usize;

        for (local_idx, &d) in c_defs.iter().enumerate() {
            let rep = c_reps.map_or(0, |rs| rs[local_idx]);
            if rep == 0 && local_idx > 0 && self.dict_state == DictState::SoftCapped {
                accepted_end = local_idx;
                break;
            }
            if rep == 0 {
                accepted_rows += 1;
            }
            if d == def_max {
                let bytes = read_slot(cur_slot)?;
                check_utf8(bytes, cur_slot, validate_utf8)?;
                if !self.push_nested_bytes_value(bytes, rep > 0, local_idx, compressors)? {
                    accepted_end = local_idx;
                    accepted_rows -= usize::from(rep == 0);
                    break;
                }
                accepted_non_null += 1;
                cur_slot += 1;
            } else if d >= leaf_slot_def_min {
                cur_slot += 1;
            }
        }

        self.commit_nested_levels(
            c_reps.map(|rs| &rs[..accepted_end]),
            &c_defs[..accepted_end],
            accepted_rows,
            accepted_non_null,
        );
        Ok(NestedChunk {
            end: (chunk.end - c_defs.len()) + accepted_end,
            rows: accepted_rows,
            slots: cur_slot - slot_start,
            non_null: accepted_non_null,
        })
    }

    fn write_nested_dictionary_batch(
        &mut self,
        input: ColumnInput<'_>,
        defs: &[u8],
        reps: Option<&[u8]>,
        slot_count: usize,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        // Refresh dictionary remap table when pre-dictionary input is supplied.
        if let ValuesInput::Dictionary { dictionary, .. } = input.values() {
            let dict_len = dictionary.len();
            let reuse_remap = self.dict_state.is_active()
                && dictionary.identity().is_some()
                && dictionary.identity() == self.dict_remap_identity
                && self.dict_remap.len() == dict_len as usize;
            if self.dict_state.is_active() && !reuse_remap {
                self.dict_remap.clear();
                self.dict_remap.resize(dict_len as usize, u32::MAX);
                self.dict_remap_identity = dictionary.identity();
            }
        }

        let mut slot_idx = 0_usize;
        let mut dec_scratch = [0_u8; 32];
        for (entry_idx, &def) in defs.iter().enumerate() {
            let rep = reps.map_or(0, |rs| rs[entry_idx]);

            if rep == 0 && self.page_value_count > 0 {
                if self.dict_state == DictState::SoftCapped {
                    self.flush_open_page(compressors)?;
                    self.activate_bloom_from_dict();
                    self.dict_state = DictState::Inactive;
                    self.dict_remap.clear();
                    self.dict_remap_identity = None;
                } else if self.should_flush_page() {
                    self.flush_open_page(compressors)?;
                }
            }

            if self.page_value_count >= i32::MAX as u32 {
                return Err(WriteError::PageTooLarge {
                    size: u64::from(self.page_value_count) + 1,
                    limit: i32::MAX as u64,
                });
            }
            if def == self.def_level_max {
                self.push_nested_value_slot(
                    input.values(),
                    slot_idx,
                    rep,
                    &mut dec_scratch,
                    compressors,
                )?;
                slot_idx += 1;
            } else {
                self.push_nested_null(rep, def);
                if def >= self.level_geom.leaf_slot_def_min {
                    slot_idx += 1;
                }
            }
        }
        debug_assert_eq!(slot_idx, slot_count);
        Ok(())
    }

    #[inline]
    fn push_nested_null(&mut self, rep: u8, def: u8) {
        if self.rep_level_max > 0 {
            self.rep_level_encoder.push(u32::from(rep));
        }
        if self.def_level_max > 0 {
            self.def_level_encoder.push(u32::from(def));
        }
        self.histograms.record(rep, def);
        self.page_value_count += 1;
        self.page_null_count += 1;
        if rep == 0 {
            self.page_row_count += 1;
        }
    }

    fn push_nested_value_slot(
        &mut self,
        values: ValuesInput<'_>,
        slot: usize,
        rep: u8,
        dec_scratch: &mut [u8; 32],
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        let mid_record = rep > 0;
        match values {
            ValuesInput::Dictionary {
                keys,
                key_width,
                dictionary,
            } => self.push_nested_dictionary_slot(
                keys,
                key_width,
                dictionary,
                slot,
                rep,
                dec_scratch,
                compressors,
            ),
            ValuesInput::Bitmap(bits) => {
                let val = bits.is_set(slot);
                self.record_nested_present_levels(rep);
                self.page_bool_encoder.push_bit(val);
                self.stats.update_bool(val);
                Ok(())
            }
            ValuesInput::Fixed { values, value_size } => {
                let sz = value_size as usize;
                let raw = &values[slot * sz..(slot + 1) * sz];
                self.push_nested_fixed(raw, rep, mid_record, true, compressors)
            }
            ValuesInput::NarrowInt { values, width } => {
                let raw = width.read_i32(values, slot).to_le_bytes();
                self.push_nested_fixed(&raw, rep, mid_record, true, compressors)
            }
            ValuesInput::Decimal {
                values,
                input_width,
            } => self.push_nested_decimal(
                values,
                input_width,
                slot,
                rep,
                mid_record,
                true,
                dec_scratch,
                compressors,
            ),
            ValuesInput::ByteArray32 { values, offsets } => {
                let bytes = byte_array32_slot(values, offsets, slot)?;
                check_utf8(bytes, slot, self.validate_utf8)?;
                self.push_nested_byte_array(bytes, rep, mid_record, true, compressors)
            }
            ValuesInput::ByteArray64 { values, offsets } => {
                let bytes = byte_array64_slot(values, offsets, slot)?;
                check_utf8(bytes, slot, self.validate_utf8)?;
                self.push_nested_byte_array(bytes, rep, mid_record, true, compressors)
            }
            ValuesInput::ByteView { views, buffers } => {
                let bytes = byte_view_slot(views, buffers, slot)?;
                check_utf8(bytes, slot, self.validate_utf8)?;
                self.push_nested_byte_array(bytes, rep, mid_record, true, compressors)
            }
            ValuesInput::AllNull => unreachable!("validated non_null_count == 0 above"),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal nested dictionary slot dispatcher"
    )]
    fn push_nested_dictionary_slot(
        &mut self,
        keys: &[u8],
        key_width: DictionaryKeyWidth,
        dictionary: DictionaryValuesInput<'_>,
        slot: usize,
        rep: u8,
        dec_scratch: &mut [u8; 32],
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        let key = key_width.read_validated_key(keys, slot, dictionary.len())?;
        if !dictionary.validity().is_valid(key as usize) {
            if !self.level_geom.leaf_is_optional {
                return Err(WriteError::UnexpectedValidity);
            }
            self.push_nested_null(rep, self.def_level_max - 1);
            return Ok(());
        }
        let mid_record = rep > 0;
        if self.dict_state.is_active() {
            let cached = self.dict_remap[key as usize];
            if cached != u32::MAX {
                self.record_nested_present_levels(rep);
                self.page_dict_ids.push(cached);
                if let Some(dict) = self.dict.as_ref() {
                    self.stats.update_dict_id(cached, dict);
                    if self.physical_type == PhysicalType::ByteArray {
                        self.page_byte_array_bytes += dict.entry_byte_len(cached) as u64;
                    }
                }
                return Ok(());
            }
        }
        let dict_slot = key as usize;
        match *dictionary.values() {
            ValuesInput::Bitmap(bits) => {
                let val = bits.is_set(dict_slot);
                self.record_nested_present_levels(rep);
                self.page_bool_encoder.push_bit(val);
                self.stats.update_bool(val);
            }
            ValuesInput::Fixed { values, value_size } => {
                let sz = value_size as usize;
                let raw = &values[dict_slot * sz..(dict_slot + 1) * sz];
                self.push_nested_fixed(raw, rep, mid_record, false, compressors)?;
            }
            ValuesInput::NarrowInt { values, width } => {
                let raw = width.read_i32(values, dict_slot).to_le_bytes();
                self.push_nested_fixed(&raw, rep, mid_record, false, compressors)?;
            }
            ValuesInput::Decimal {
                values,
                input_width,
            } => {
                self.push_nested_decimal(
                    values,
                    input_width,
                    dict_slot,
                    rep,
                    mid_record,
                    false,
                    dec_scratch,
                    compressors,
                )?;
            }
            ValuesInput::ByteArray32 { values, offsets } => {
                let bytes = byte_array32_slot(values, offsets, dict_slot)?;
                check_utf8(bytes, dict_slot, self.validate_utf8)?;
                self.push_nested_byte_array(bytes, rep, mid_record, false, compressors)?;
            }
            ValuesInput::ByteArray64 { values, offsets } => {
                let bytes = byte_array64_slot(values, offsets, dict_slot)?;
                check_utf8(bytes, dict_slot, self.validate_utf8)?;
                self.push_nested_byte_array(bytes, rep, mid_record, false, compressors)?;
            }
            ValuesInput::ByteView { views, buffers } => {
                let bytes = byte_view_slot(views, buffers, dict_slot)?;
                check_utf8(bytes, dict_slot, self.validate_utf8)?;
                self.push_nested_byte_array(bytes, rep, mid_record, false, compressors)?;
            }
            ValuesInput::AllNull | ValuesInput::Dictionary { .. } => {
                unreachable!("validated dictionary values")
            }
        }
        if self.dict_state.is_active()
            && let Some(&mapped_id) = self.page_dict_ids.last()
        {
            self.dict_remap[dict_slot] = mapped_id;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal nested decimal helper forwarding slot and record flags"
    )]
    fn push_nested_decimal(
        &mut self,
        values: &[u8],
        input_width: DecimalInputWidth,
        slot: usize,
        rep: u8,
        mid_record: bool,
        allow_checkpoint1: bool,
        dec_scratch: &mut [u8; 32],
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        match (input_width, self.physical_type) {
            (DecimalInputWidth::Decimal32, PhysicalType::Int32) => {
                let raw = &values[slot * 4..(slot + 1) * 4];
                self.push_nested_fixed(raw, rep, mid_record, allow_checkpoint1, compressors)
            }
            (DecimalInputWidth::Decimal64, PhysicalType::Int64) => {
                let raw = &values[slot * 8..(slot + 1) * 8];
                self.push_nested_fixed(raw, rep, mid_record, allow_checkpoint1, compressors)
            }
            _ => {
                let bytes = decimal_slot_to_be(
                    values,
                    input_width,
                    self.physical_type,
                    self.type_length,
                    slot,
                    dec_scratch,
                )?;
                if self.physical_type == PhysicalType::ByteArray {
                    self.push_nested_byte_array(
                        bytes,
                        rep,
                        mid_record,
                        allow_checkpoint1,
                        compressors,
                    )
                } else {
                    self.push_nested_fixed(bytes, rep, mid_record, allow_checkpoint1, compressors)
                }
            }
        }
    }

    #[inline]
    fn record_nested_present_levels(&mut self, rep: u8) {
        if self.rep_level_max > 0 {
            self.rep_level_encoder.push(u32::from(rep));
        }
        if self.def_level_max > 0 {
            self.def_level_encoder.push(u32::from(self.def_level_max));
        }
        self.histograms.record(rep, self.def_level_max);
        self.page_value_count += 1;
        if rep == 0 {
            self.page_row_count += 1;
        }
    }

    fn push_nested_fixed(
        &mut self,
        raw: &[u8],
        rep: u8,
        mid_record: bool,
        allow_checkpoint1: bool,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        if self.dict_state.is_active()
            && let Some(dict) = self.dict.as_mut()
        {
            let allow_overflow = mid_record && self.dict_pages_flushed > 0;
            let outcome = match raw.len() {
                4 => dict.insert_u32_with_overflow(
                    u32::from_le_bytes(raw.try_into().unwrap_or([0; 4])),
                    allow_overflow,
                ),
                8 => dict.insert_u64_with_overflow(
                    u64::from_le_bytes(raw.try_into().unwrap_or([0; 8])),
                    allow_overflow,
                ),
                _ => dict.insert_bytes_with_overflow(raw, allow_overflow),
            };
            match outcome {
                DictInsertOutcome::Id(id) => {
                    if allow_overflow && dict.is_at_or_above_soft_cap() {
                        self.dict_state = DictState::SoftCapped;
                    }
                    self.record_nested_present_levels(rep);
                    self.page_dict_ids.push(id);
                    if let Some(d) = self.dict.as_ref() {
                        self.stats.update_dict_id(id, d);
                    }
                    if allow_checkpoint1
                        && self.dict_pages_flushed == 0
                        && self
                            .dict
                            .as_ref()
                            .is_some_and(DictionaryTable::should_abandon_checkpoint1)
                    {
                        self.abandon_dictionary_on_page_zero();
                    }
                    return Ok(());
                }
                DictInsertOutcome::LimitReached => {
                    self.handle_dictionary_limit_reached(compressors)?;
                }
            }
        }
        self.record_nested_present_levels(rep);
        self.page_plain_bytes.extend_from_slice(raw);
        self.record_plain_stats_and_bloom(raw);
        Ok(())
    }

    fn push_nested_byte_array(
        &mut self,
        bytes: &[u8],
        rep: u8,
        mid_record: bool,
        allow_checkpoint1: bool,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        if self.dict_state.is_active()
            && let Some(dict) = self.dict.as_mut()
        {
            let allow_overflow = mid_record && self.dict_pages_flushed > 0;
            match dict.insert_bytes_with_overflow(bytes, allow_overflow) {
                DictInsertOutcome::Id(id) => {
                    if allow_overflow && dict.is_at_or_above_soft_cap() {
                        self.dict_state = DictState::SoftCapped;
                    }
                    self.record_nested_present_levels(rep);
                    self.page_dict_ids.push(id);
                    self.page_byte_array_bytes += bytes.len() as u64;
                    if let Some(d) = self.dict.as_ref() {
                        self.stats.update_dict_id(id, d);
                    }
                    if allow_checkpoint1
                        && self.dict_pages_flushed == 0
                        && self
                            .dict
                            .as_ref()
                            .is_some_and(DictionaryTable::should_abandon_checkpoint1)
                    {
                        self.abandon_dictionary_on_page_zero();
                    }
                    return Ok(());
                }
                DictInsertOutcome::LimitReached => {
                    self.handle_dictionary_limit_reached(compressors)?;
                }
            }
        }
        self.record_nested_present_levels(rep);
        encode_plain_byte_array(&mut self.page_plain_bytes, bytes);
        self.page_byte_array_bytes += bytes.len() as u64;
        self.record_plain_stats_and_bloom(bytes);
        Ok(())
    }

    fn write_all_null_rows(
        &mut self,
        row_count: usize,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        let mut remaining = row_count;
        while remaining > 0 {
            let room = self
                .options
                .data_page_row_count_limit
                .saturating_sub(self.page_row_count) as usize;
            let take = remaining.min(room.max(1));
            self.def_level_encoder.push_repeated(0, take);
            self.page_value_count += take as u32;
            self.page_null_count += take as u32;
            self.page_row_count += take as u32;
            remaining -= take;
            if self.should_flush_page() {
                self.flush_open_page(compressors)?;
            }
        }
        Ok(())
    }

    fn write_boolean_batch(
        &mut self,
        bits: super::input::BitSlice<'_>,
        validity: ValidityInput<'_>,
        row_count: usize,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        match validity {
            ValidityInput::AllValid => {
                let mut offset = 0_usize;
                while offset < row_count {
                    let room = self.rows_until_page_limit();
                    let take = (row_count - offset).min(room);
                    if self.def_level_max > 0 {
                        self.def_level_encoder.push_repeated(1, take);
                    }
                    self.page_bool_encoder.push_bits(
                        bits.bytes(),
                        bits.bit_offset() + offset,
                        take,
                    );
                    self.stats
                        .update_bool_bits(bits.bytes(), bits.bit_offset() + offset, take);
                    self.page_value_count += take as u32;
                    self.page_row_count += take as u32;
                    offset += take;
                    if self.should_flush_page() {
                        self.flush_open_page(compressors)?;
                    }
                }
            }
            ValidityInput::Bitmap(val_bits) => {
                let mut offset = 0_usize;
                while offset < row_count {
                    let room = self.rows_until_page_limit();
                    let take = (row_count - offset).min(room);
                    self.def_level_encoder.push_bitmap_1bit(
                        val_bits.bytes(),
                        val_bits.bit_offset() + offset,
                        take,
                    );
                    let mut saw_false = false;
                    let mut saw_true = false;
                    let mut non_null = 0_u64;
                    for i in offset..offset + take {
                        if val_bits.is_set(i) {
                            let val = bits.is_set(i);
                            self.page_bool_encoder.push_bit(val);
                            saw_true |= val;
                            saw_false |= !val;
                            non_null += 1;
                        } else {
                            self.page_null_count += 1;
                        }
                    }
                    self.stats
                        .update_bool_summary(non_null, saw_false, saw_true);
                    self.page_value_count += take as u32;
                    self.page_row_count += take as u32;
                    offset += take;
                    if self.should_flush_page() {
                        self.flush_open_page(compressors)?;
                    }
                }
            }
            ValidityInput::AllNull => unreachable!("handled above"),
        }
        Ok(())
    }

    fn write_fixed_batch(
        &mut self,
        values: &[u8],
        value_size: usize,
        validity: ValidityInput<'_>,
        row_count: usize,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        // Bulk PLAIN fast path when dictionary is disabled/abandoned.
        if !self.dict_state.is_active() {
            return self.write_fixed_plain_bulk(
                values,
                value_size,
                validity,
                row_count,
                compressors,
            );
        }

        for slot in 0..row_count {
            if validity.is_valid(slot) {
                let raw = &values[slot * value_size..(slot + 1) * value_size];
                self.push_valid_fixed(raw, compressors)?;
            } else {
                if self.def_level_max > 0 {
                    self.def_level_encoder.push(0);
                }
                self.page_value_count += 1;
                self.page_null_count += 1;
                self.page_row_count += 1;
            }
            if self.should_flush_page() {
                self.flush_open_page(compressors)?;
            }
            if !self.dict_state.is_active() && slot + 1 < row_count {
                return self.write_fixed_plain_bulk_from(
                    values,
                    value_size,
                    validity,
                    slot + 1,
                    row_count,
                    compressors,
                );
            }
        }
        Ok(())
    }

    fn write_fixed_plain_bulk(
        &mut self,
        values: &[u8],
        value_size: usize,
        validity: ValidityInput<'_>,
        row_count: usize,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        self.write_fixed_plain_bulk_from(values, value_size, validity, 0, row_count, compressors)
    }

    fn write_fixed_plain_bulk_from(
        &mut self,
        values: &[u8],
        value_size: usize,
        validity: ValidityInput<'_>,
        mut offset: usize,
        row_count: usize,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        let max_by_bytes = (self.options.data_page_size_target as usize / value_size.max(1)).max(1);
        match validity {
            ValidityInput::AllValid => {
                while offset < row_count {
                    let by_rows = self.rows_until_page_limit();
                    let bytes_left = (self.options.data_page_size_target as usize)
                        .saturating_sub(self.page_plain_bytes.len());
                    let by_bytes = (bytes_left / value_size.max(1)).max(1).min(max_by_bytes);
                    let take = (row_count - offset).min(by_rows).min(by_bytes);
                    if self.def_level_max > 0 {
                        self.def_level_encoder.push_repeated(1, take);
                    }
                    let slice = &values[offset * value_size..(offset + take) * value_size];
                    self.page_plain_bytes.extend_from_slice(slice);
                    self.stats.update_fixed_slice(slice, value_size);
                    if let Some(bloom) = self.bloom.as_mut()
                        && !bloom.is_deferred()
                    {
                        for raw in slice.chunks_exact(value_size) {
                            insert_bloom_raw(bloom, self.physical_type, self.logical_type, raw);
                        }
                    }
                    self.page_value_count += take as u32;
                    self.page_row_count += take as u32;
                    offset += take;
                    if self.should_flush_page() {
                        self.flush_open_page(compressors)?;
                    }
                }
            }
            ValidityInput::Bitmap(val_bits) => {
                while offset < row_count {
                    let by_rows = self.rows_until_page_limit();
                    let bytes_left = (self.options.data_page_size_target as usize)
                        .saturating_sub(self.page_plain_bytes.len());
                    let by_bytes = (bytes_left / value_size.max(1)).max(1).min(max_by_bytes);
                    let take = (row_count - offset).min(by_rows).min(by_bytes);
                    self.def_level_encoder.push_bitmap_1bit(
                        val_bits.bytes(),
                        val_bits.bit_offset() + offset,
                        take,
                    );
                    for i in offset..offset + take {
                        if val_bits.is_set(i) {
                            let raw = &values[i * value_size..(i + 1) * value_size];
                            self.page_plain_bytes.extend_from_slice(raw);
                            self.stats.update_bytes(raw);
                            if let Some(bloom) = self.bloom.as_mut()
                                && !bloom.is_deferred()
                            {
                                insert_bloom_raw(bloom, self.physical_type, self.logical_type, raw);
                            }
                        } else {
                            self.page_null_count += 1;
                        }
                    }
                    self.page_value_count += take as u32;
                    self.page_row_count += take as u32;
                    offset += take;
                    if self.should_flush_page() {
                        self.flush_open_page(compressors)?;
                    }
                }
            }
            ValidityInput::AllNull => unreachable!("handled above"),
        }
        Ok(())
    }

    fn write_narrow_int_batch(
        &mut self,
        values: &[u8],
        width: NarrowIntInput,
        validity: ValidityInput<'_>,
        row_count: usize,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        for slot in 0..row_count {
            if validity.is_valid(slot) {
                let raw = width.read_i32(values, slot).to_le_bytes();
                self.push_valid_fixed(&raw, compressors)?;
            } else {
                if self.def_level_max > 0 {
                    self.def_level_encoder.push(0);
                }
                self.page_value_count += 1;
                self.page_null_count += 1;
                self.page_row_count += 1;
            }
            if self.should_flush_page() {
                self.flush_open_page(compressors)?;
            }
        }
        Ok(())
    }

    fn write_decimal_batch(
        &mut self,
        values: &[u8],
        input_width: DecimalInputWidth,
        validity: ValidityInput<'_>,
        row_count: usize,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        match (input_width, self.physical_type) {
            (DecimalInputWidth::Decimal32, PhysicalType::Int32) => {
                return self.write_fixed_batch(values, 4, validity, row_count, compressors);
            }
            (DecimalInputWidth::Decimal64, PhysicalType::Int64) => {
                return self.write_fixed_batch(values, 8, validity, row_count, compressors);
            }
            _ => {}
        }
        let mut scratch = [0_u8; 32];
        for slot in 0..row_count {
            if validity.is_valid(slot) {
                let bytes = decimal_slot_to_be(
                    values,
                    input_width,
                    self.physical_type,
                    self.type_length,
                    slot,
                    &mut scratch,
                )?;
                if self.physical_type == PhysicalType::ByteArray {
                    self.push_valid_byte_array(bytes, compressors)?;
                } else {
                    self.push_valid_fixed(bytes, compressors)?;
                }
            } else {
                if self.def_level_max > 0 {
                    self.def_level_encoder.push(0);
                }
                self.page_value_count += 1;
                self.page_null_count += 1;
                self.page_row_count += 1;
            }
            if self.should_flush_page() {
                self.flush_open_page(compressors)?;
            }
        }
        Ok(())
    }

    fn write_byte_array32_batch(
        &mut self,
        values: &[u8],
        offsets: &[u8],
        validity: ValidityInput<'_>,
        row_count: usize,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        for slot in 0..row_count {
            if validity.is_valid(slot) {
                let bytes = byte_array32_slot(values, offsets, slot)?;
                check_utf8(bytes, slot, self.validate_utf8)?;
                self.push_valid_byte_array(bytes, compressors)?;
            } else {
                if self.def_level_max > 0 {
                    self.def_level_encoder.push(0);
                }
                self.page_value_count += 1;
                self.page_null_count += 1;
                self.page_row_count += 1;
            }
            if self.should_flush_page() {
                self.flush_open_page(compressors)?;
            }
        }
        Ok(())
    }

    fn write_byte_array64_batch(
        &mut self,
        values: &[u8],
        offsets: &[u8],
        validity: ValidityInput<'_>,
        row_count: usize,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        for slot in 0..row_count {
            if validity.is_valid(slot) {
                let bytes = byte_array64_slot(values, offsets, slot)?;
                check_utf8(bytes, slot, self.validate_utf8)?;
                self.push_valid_byte_array(bytes, compressors)?;
            } else {
                if self.def_level_max > 0 {
                    self.def_level_encoder.push(0);
                }
                self.page_value_count += 1;
                self.page_null_count += 1;
                self.page_row_count += 1;
            }
            if self.should_flush_page() {
                self.flush_open_page(compressors)?;
            }
        }
        Ok(())
    }

    fn write_byte_view_batch(
        &mut self,
        views: &[u8],
        buffers: &[&[u8]],
        validity: ValidityInput<'_>,
        row_count: usize,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        for slot in 0..row_count {
            if validity.is_valid(slot) {
                let bytes = byte_view_slot(views, buffers, slot)?;
                check_utf8(bytes, slot, self.validate_utf8)?;
                self.push_valid_byte_array(bytes, compressors)?;
            } else {
                if self.def_level_max > 0 {
                    self.def_level_encoder.push(0);
                }
                self.page_value_count += 1;
                self.page_null_count += 1;
                self.page_row_count += 1;
            }
            if self.should_flush_page() {
                self.flush_open_page(compressors)?;
            }
        }
        Ok(())
    }

    fn write_dictionary_input(
        &mut self,
        keys: &[u8],
        key_width: DictionaryKeyWidth,
        dictionary: DictionaryValuesInput<'_>,
        validity: ValidityInput<'_>,
        row_count: usize,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        let dict_len = dictionary.len();
        // Reset cross-batch remap table unless the caller provided a matching identity.
        let reuse_remap = self.dict_state.is_active()
            && dictionary.identity().is_some()
            && dictionary.identity() == self.dict_remap_identity
            && self.dict_remap.len() == dict_len as usize;
        if self.dict_state.is_active() && !reuse_remap {
            self.dict_remap.clear();
            self.dict_remap.resize(dict_len as usize, u32::MAX);
            self.dict_remap_identity = dictionary.identity();
        }

        let mut dec_scratch = [0_u8; 32];
        for slot in 0..row_count {
            if validity.is_valid(slot) {
                let key = key_width.read_validated_key(keys, slot, dict_len)?;
                // Arrow allows null entries inside `DictionaryArray::values()`. Fold them
                // into logical nulls when the leaf itself is optional; reject on required
                // leaves (including `struct [OPTIONAL] -> leaf [REQUIRED]`).
                if !dictionary.validity().is_valid(key as usize) {
                    if !self.level_geom.leaf_is_optional {
                        return Err(WriteError::UnexpectedValidity);
                    }
                    self.def_level_encoder.push(0);
                    self.page_value_count += 1;
                    self.page_null_count += 1;
                    self.page_row_count += 1;
                } else if self.dict_state.is_active() {
                    let cached = self.dict_remap[key as usize];
                    if cached == u32::MAX {
                        self.insert_dictionary_value_slot(
                            *dictionary.values(),
                            key as usize,
                            &mut dec_scratch,
                            compressors,
                        )?;
                        if self.dict_state.is_active()
                            && let Some(&mapped_id) = self.page_dict_ids.last()
                        {
                            self.dict_remap[key as usize] = mapped_id;
                        }
                    } else {
                        if self.def_level_max > 0 {
                            self.def_level_encoder.push(1);
                        }
                        self.page_dict_ids.push(cached);
                        if let Some(dict) = self.dict.as_ref() {
                            self.stats.update_dict_id(cached, dict);
                            if self.physical_type == PhysicalType::ByteArray {
                                self.page_byte_array_bytes += dict.entry_byte_len(cached) as u64;
                            }
                        }
                        self.page_value_count += 1;
                        self.page_row_count += 1;
                    }
                } else {
                    self.materialize_dictionary_value_slot(
                        *dictionary.values(),
                        key as usize,
                        &mut dec_scratch,
                    )?;
                }
            } else {
                if self.def_level_max > 0 {
                    self.def_level_encoder.push(0);
                }
                self.page_value_count += 1;
                self.page_null_count += 1;
                self.page_row_count += 1;
            }
            if self.should_flush_page() {
                self.flush_open_page(compressors)?;
            }
        }
        Ok(())
    }

    fn insert_dictionary_value_slot(
        &mut self,
        dict_values: ValuesInput<'_>,
        dict_slot: usize,
        dec_scratch: &mut [u8; 32],
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        match dict_values {
            ValuesInput::Fixed { values, value_size } => {
                let sz = value_size as usize;
                let raw = &values[dict_slot * sz..(dict_slot + 1) * sz];
                self.push_valid_fixed_inner(raw, false, compressors)
            }
            ValuesInput::NarrowInt { values, width } => {
                let raw = width.read_i32(values, dict_slot).to_le_bytes();
                self.push_valid_fixed_inner(&raw, false, compressors)
            }
            ValuesInput::Decimal {
                values,
                input_width,
            } => match (input_width, self.physical_type) {
                (DecimalInputWidth::Decimal32, PhysicalType::Int32) => {
                    let raw = &values[dict_slot * 4..(dict_slot + 1) * 4];
                    self.push_valid_fixed_inner(raw, false, compressors)
                }
                (DecimalInputWidth::Decimal64, PhysicalType::Int64) => {
                    let raw = &values[dict_slot * 8..(dict_slot + 1) * 8];
                    self.push_valid_fixed_inner(raw, false, compressors)
                }
                _ => {
                    let bytes = decimal_slot_to_be(
                        values,
                        input_width,
                        self.physical_type,
                        self.type_length,
                        dict_slot,
                        dec_scratch,
                    )?;
                    if self.physical_type == PhysicalType::ByteArray {
                        self.push_valid_byte_array_inner(bytes, false, compressors)
                    } else {
                        self.push_valid_fixed_inner(bytes, false, compressors)
                    }
                }
            },
            ValuesInput::ByteArray32 { values, offsets } => {
                let bytes = byte_array32_slot(values, offsets, dict_slot)?;
                check_utf8(bytes, dict_slot, self.validate_utf8)?;
                self.push_valid_byte_array_inner(bytes, false, compressors)
            }
            ValuesInput::ByteArray64 { values, offsets } => {
                let bytes = byte_array64_slot(values, offsets, dict_slot)?;
                check_utf8(bytes, dict_slot, self.validate_utf8)?;
                self.push_valid_byte_array_inner(bytes, false, compressors)
            }
            ValuesInput::ByteView { views, buffers } => {
                let bytes = byte_view_slot(views, buffers, dict_slot)?;
                check_utf8(bytes, dict_slot, self.validate_utf8)?;
                self.push_valid_byte_array_inner(bytes, false, compressors)
            }
            ValuesInput::Bitmap(_) | ValuesInput::AllNull | ValuesInput::Dictionary { .. } => {
                unreachable!("validated or non-dictionary physical type")
            }
        }
    }

    fn materialize_dictionary_value_slot(
        &mut self,
        dict_values: ValuesInput<'_>,
        dict_slot: usize,
        dec_scratch: &mut [u8; 32],
    ) -> Result<(), WriteError> {
        if self.def_level_max > 0 {
            self.def_level_encoder.push(1);
        }
        match dict_values {
            ValuesInput::Bitmap(bits) => {
                let val = bits.is_set(dict_slot);
                self.page_bool_encoder.push_bit(val);
                self.stats.update_bool(val);
            }
            ValuesInput::Fixed { values, value_size } => {
                let sz = value_size as usize;
                let raw = &values[dict_slot * sz..(dict_slot + 1) * sz];
                self.page_plain_bytes.extend_from_slice(raw);
                self.record_plain_stats_and_bloom(raw);
            }
            ValuesInput::NarrowInt { values, width } => {
                let raw = width.read_i32(values, dict_slot).to_le_bytes();
                self.page_plain_bytes.extend_from_slice(&raw);
                self.record_plain_stats_and_bloom(&raw);
            }
            ValuesInput::Decimal {
                values,
                input_width,
            } => match (input_width, self.physical_type) {
                (DecimalInputWidth::Decimal32, PhysicalType::Int32) => {
                    let raw = &values[dict_slot * 4..(dict_slot + 1) * 4];
                    self.page_plain_bytes.extend_from_slice(raw);
                    self.record_plain_stats_and_bloom(raw);
                }
                (DecimalInputWidth::Decimal64, PhysicalType::Int64) => {
                    let raw = &values[dict_slot * 8..(dict_slot + 1) * 8];
                    self.page_plain_bytes.extend_from_slice(raw);
                    self.record_plain_stats_and_bloom(raw);
                }
                _ => {
                    let bytes = decimal_slot_to_be(
                        values,
                        input_width,
                        self.physical_type,
                        self.type_length,
                        dict_slot,
                        dec_scratch,
                    )?;
                    if self.physical_type == PhysicalType::ByteArray {
                        encode_plain_byte_array(&mut self.page_plain_bytes, bytes);
                        self.page_byte_array_bytes += bytes.len() as u64;
                    } else {
                        self.page_plain_bytes.extend_from_slice(bytes);
                    }
                    self.record_plain_stats_and_bloom(bytes);
                }
            },
            ValuesInput::ByteArray32 { values, offsets } => {
                let bytes = byte_array32_slot(values, offsets, dict_slot)?;
                check_utf8(bytes, dict_slot, self.validate_utf8)?;
                encode_plain_byte_array(&mut self.page_plain_bytes, bytes);
                self.page_byte_array_bytes += bytes.len() as u64;
                self.record_plain_stats_and_bloom(bytes);
            }
            ValuesInput::ByteArray64 { values, offsets } => {
                let bytes = byte_array64_slot(values, offsets, dict_slot)?;
                check_utf8(bytes, dict_slot, self.validate_utf8)?;
                encode_plain_byte_array(&mut self.page_plain_bytes, bytes);
                self.page_byte_array_bytes += bytes.len() as u64;
                self.record_plain_stats_and_bloom(bytes);
            }
            ValuesInput::ByteView { views, buffers } => {
                let bytes = byte_view_slot(views, buffers, dict_slot)?;
                check_utf8(bytes, dict_slot, self.validate_utf8)?;
                encode_plain_byte_array(&mut self.page_plain_bytes, bytes);
                self.page_byte_array_bytes += bytes.len() as u64;
                self.record_plain_stats_and_bloom(bytes);
            }
            ValuesInput::AllNull | ValuesInput::Dictionary { .. } => {
                unreachable!("validated")
            }
        }
        self.page_value_count += 1;
        self.page_row_count += 1;
        Ok(())
    }

    #[inline]
    fn push_valid_fixed(
        &mut self,
        raw: &[u8],
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        self.push_valid_fixed_inner(raw, true, compressors)
    }

    #[inline]
    fn push_valid_fixed_inner(
        &mut self,
        raw: &[u8],
        allow_checkpoint1: bool,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        if self.dict_state.is_active()
            && let Some(dict) = self.dict.as_mut()
        {
            let outcome = match raw.len() {
                4 => dict.insert_u32(u32::from_le_bytes(raw.try_into().unwrap_or([0; 4]))),
                8 => dict.insert_u64(u64::from_le_bytes(raw.try_into().unwrap_or([0; 8]))),
                _ => dict.insert_bytes(raw),
            };
            match outcome {
                DictInsertOutcome::Id(id) => {
                    if self.def_level_max > 0 {
                        self.def_level_encoder.push(1);
                    }
                    self.page_dict_ids.push(id);
                    if let Some(d) = self.dict.as_ref() {
                        self.stats.update_dict_id(id, d);
                    }
                    self.page_value_count += 1;
                    self.page_row_count += 1;
                    if allow_checkpoint1
                        && self.dict_pages_flushed == 0
                        && self
                            .dict
                            .as_ref()
                            .is_some_and(DictionaryTable::should_abandon_checkpoint1)
                    {
                        self.abandon_dictionary_on_page_zero();
                    }
                    return Ok(());
                }
                DictInsertOutcome::LimitReached => {
                    self.handle_dictionary_limit_reached(compressors)?;
                }
            }
        }
        if self.def_level_max > 0 {
            self.def_level_encoder.push(1);
        }
        self.page_plain_bytes.extend_from_slice(raw);
        self.record_plain_stats_and_bloom(raw);
        self.page_value_count += 1;
        self.page_row_count += 1;
        Ok(())
    }

    #[inline]
    fn push_valid_byte_array(
        &mut self,
        bytes: &[u8],
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        self.push_valid_byte_array_inner(bytes, true, compressors)
    }

    #[inline]
    fn push_valid_byte_array_inner(
        &mut self,
        bytes: &[u8],
        allow_checkpoint1: bool,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        if self.dict_state.is_active()
            && let Some(dict) = self.dict.as_mut()
        {
            let outcome = dict.insert_bytes(bytes);
            match outcome {
                DictInsertOutcome::Id(id) => {
                    if self.def_level_max > 0 {
                        self.def_level_encoder.push(1);
                    }
                    self.page_dict_ids.push(id);
                    self.page_byte_array_bytes += bytes.len() as u64;
                    if let Some(d) = self.dict.as_ref() {
                        self.stats.update_dict_id(id, d);
                    }
                    self.page_value_count += 1;
                    self.page_row_count += 1;
                    if allow_checkpoint1
                        && self.dict_pages_flushed == 0
                        && self
                            .dict
                            .as_ref()
                            .is_some_and(DictionaryTable::should_abandon_checkpoint1)
                    {
                        self.abandon_dictionary_on_page_zero();
                    }
                    return Ok(());
                }
                DictInsertOutcome::LimitReached => {
                    self.handle_dictionary_limit_reached(compressors)?;
                }
            }
        }
        if self.def_level_max > 0 {
            self.def_level_encoder.push(1);
        }
        encode_plain_byte_array(&mut self.page_plain_bytes, bytes);
        self.page_byte_array_bytes += bytes.len() as u64;
        self.record_plain_stats_and_bloom(bytes);
        self.page_value_count += 1;
        self.page_row_count += 1;
        Ok(())
    }

    #[inline]
    fn record_plain_stats_and_bloom(&mut self, raw: &[u8]) {
        self.stats.update_bytes(raw);
        if let Some(bloom) = self.bloom.as_mut()
            && !bloom.is_deferred()
        {
            insert_bloom_raw(bloom, self.physical_type, self.logical_type, raw);
        }
    }

    /// Transitions a deferred Bloom filter out of dictionary mode and seeds it with every
    /// entry currently in `self.dict`.
    fn activate_bloom_from_dict(&mut self) {
        let (Some(bloom), Some(dict)) = (self.bloom.as_mut(), self.dict.as_ref()) else {
            return;
        };
        if !bloom.is_deferred() {
            return;
        }
        bloom.activate_from_deferred();
        let phys = self.physical_type;
        let logical = self.logical_type;
        dict.for_each_entry(|raw| insert_bloom_raw(bloom, phys, logical, raw));
    }

    /// Abandons dictionary encoding before any dictionary data page has been flushed,
    /// re-encoding buffered page-0 IDs into `PLAIN` and freeing dictionary memory so no
    /// orphan `DictionaryPage` is ever emitted.
    fn abandon_dictionary_on_page_zero(&mut self) {
        debug_assert_eq!(self.dict_pages_flushed, 0);
        self.activate_bloom_from_dict();
        if let Some(dict) = &mut self.dict {
            self.stats.materialize_page_dict_bounds(dict);
            dict.reencode_ids_as_plain(&self.page_dict_ids, &mut self.page_plain_bytes);
            dict.release_memory();
        }
        self.page_dict_ids.clear();
        self.dict_state = DictState::Inactive;
        self.dict_remap.clear();
        self.dict_remap_identity = None;
    }

    /// Handles dictionary page-size or entry-count cap hit:
    /// - On page 0 (`dict_pages_flushed == 0`): rewrites page 0 to `PLAIN` and frees dict.
    /// - On page `K > 0`: flushes the open partial page as dictionary-encoded first, then
    ///   switches to `PLAIN` for the current and subsequent values.
    fn handle_dictionary_limit_reached(
        &mut self,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
        if self.dict_pages_flushed == 0 {
            self.abandon_dictionary_on_page_zero();
            return Ok(());
        }
        if self.page_value_count > 0 {
            self.flush_open_page(compressors)?;
        }
        self.activate_bloom_from_dict();
        self.dict_state = DictState::Inactive;
        self.dict_remap.clear();
        self.dict_remap_identity = None;
        Ok(())
    }

    #[inline]
    fn rows_until_page_limit(&self) -> usize {
        self.options
            .data_page_row_count_limit
            .saturating_sub(self.page_row_count)
            .max(1) as usize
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

    fn prepare_open_page_values(
        &mut self,
        compressors: &mut Compressors,
    ) -> (Encoding, bool, bool) {
        let dict_bw = if self.dict_state.is_active() {
            self.dict
                .as_ref()
                .filter(|d| !d.is_empty())
                .map(DictionaryTable::bit_width)
        } else {
            None
        };
        if let Some(bw) = dict_bw {
            self.dict_rle_encoder.reset(bw);
            self.dict_rle_encoder.push_slice_u32(&self.page_dict_ids);
            self.page_encoded_bytes.clear();
            self.dict_rle_encoder
                .finish_with_bit_width(&mut self.page_encoded_bytes);
            return (self.options.dictionary_data_encoding(), true, true);
        }

        let non_null_count = (self.page_value_count - self.page_null_count) as usize;
        if non_null_count == 0 {
            return (Encoding::Plain, false, false);
        }

        let target_enc = self.resolve_non_dict_encoding(non_null_count, compressors);
        self.encode_non_dict_page_values(target_enc, non_null_count)
    }

    fn resolve_non_dict_encoding(
        &mut self,
        non_null_count: usize,
        compressors: &mut Compressors,
    ) -> Encoding {
        if let Some(enc) = self.locked_encoding {
            return enc;
        }
        match self.options.encoding {
            EncodingPolicy::Explicit(enc) => {
                self.locked_encoding = Some(enc);
                enc
            }
            EncodingPolicy::Auto => {
                if self.physical_type == PhysicalType::Boolean {
                    let enc = select_boolean_encoding(
                        self.options.profile,
                        self.page_bool_encoder.as_bytes(),
                        non_null_count,
                        self.options.compression,
                        compressors,
                        &mut self.encoding_scratch,
                    );
                    self.locked_encoding = Some(enc);
                    enc
                } else {
                    let outcome = select_encoding(
                        self.options.profile,
                        self.physical_type,
                        self.type_length,
                        &self.page_plain_bytes,
                        non_null_count,
                        self.options.compression,
                        compressors,
                        &mut self.encoding_scratch,
                    );
                    self.locked_encoding = Some(outcome.encoding);
                    self.alp_cache = outcome.alp_cache;
                    outcome.encoding
                }
            }
        }
    }

    fn encode_non_dict_page_values(
        &mut self,
        target_enc: Encoding,
        non_null_count: usize,
    ) -> (Encoding, bool, bool) {
        match target_enc {
            Encoding::Plain => (Encoding::Plain, false, false),
            Encoding::Rle => {
                let rle = self
                    .encoding_scratch
                    .bool_rle
                    .get_or_insert_with(|| RleEncoder::new(1));
                rle.reset(1);
                rle.push_bitmap_1bit(self.page_bool_encoder.as_bytes(), 0, non_null_count);
                let body = rle.finish();
                self.page_encoded_bytes.clear();
                self.page_encoded_bytes
                    .extend_from_slice(&(body.len() as u32).to_le_bytes());
                self.page_encoded_bytes.extend_from_slice(body);
                (Encoding::Rle, false, true)
            }
            Encoding::ByteStreamSplit => {
                let width = bss_byte_width(self.physical_type, self.type_length);
                self.page_encoded_bytes.clear();
                encode_byte_stream_split(
                    &self.page_plain_bytes,
                    width,
                    &mut self.page_encoded_bytes,
                );
                (Encoding::ByteStreamSplit, false, true)
            }
            Encoding::DeltaBinaryPacked => {
                self.page_encoded_bytes.clear();
                if self.physical_type == PhysicalType::Int32 {
                    encode_delta_binary_packed_i32_bytes(
                        &self.page_plain_bytes,
                        &mut self.page_encoded_bytes,
                    );
                } else {
                    encode_delta_binary_packed_i64_bytes(
                        &self.page_plain_bytes,
                        &mut self.page_encoded_bytes,
                    );
                }
                (Encoding::DeltaBinaryPacked, false, true)
            }
            Encoding::DeltaLengthByteArray => {
                self.page_encoded_bytes.clear();
                encode_delta_length_byte_array_plain(
                    &self.page_plain_bytes,
                    &mut self.page_encoded_bytes,
                    &mut self.encoding_scratch.len_a,
                );
                (Encoding::DeltaLengthByteArray, false, true)
            }
            Encoding::DeltaByteArray => {
                self.page_encoded_bytes.clear();
                if self.physical_type == PhysicalType::ByteArray {
                    encode_delta_byte_array_plain(
                        &self.page_plain_bytes,
                        &mut self.page_encoded_bytes,
                        &mut self.encoding_scratch.len_a,
                        &mut self.encoding_scratch.len_b,
                    );
                } else {
                    let width = self.type_length.unwrap_or(1) as usize;
                    encode_delta_byte_array_fixed(
                        &self.page_plain_bytes,
                        width,
                        &mut self.page_encoded_bytes,
                        &mut self.encoding_scratch.len_a,
                        &mut self.encoding_scratch.len_b,
                    );
                }
                (Encoding::DeltaByteArray, false, true)
            }
            Encoding::Alp => self.encode_alp_page_with_fallback(),
            Encoding::PlainDictionary | Encoding::RleDictionary | Encoding::BitPacked => {
                (Encoding::Plain, false, false)
            }
        }
    }

    fn encode_alp_page_with_fallback(&mut self) -> (Encoding, bool, bool) {
        let allow_fallback = matches!(self.options.encoding, EncodingPolicy::Auto);
        self.page_encoded_bytes.clear();
        let ok = if self.physical_type == PhysicalType::Float {
            encode_alp_f32_bytes(
                &self.page_plain_bytes,
                &mut self.alp_cache,
                allow_fallback,
                &mut self.page_encoded_bytes,
            )
        } else {
            encode_alp_f64_bytes(
                &self.page_plain_bytes,
                &mut self.alp_cache,
                allow_fallback,
                &mut self.page_encoded_bytes,
            )
        };
        if ok {
            self.alp_consecutive_fallbacks = 0;
            return (Encoding::Alp, false, true);
        }
        self.alp_consecutive_fallbacks = self.alp_consecutive_fallbacks.saturating_add(1);
        let fallback = if self.options.compression == Compression::Uncompressed {
            Encoding::Plain
        } else {
            Encoding::ByteStreamSplit
        };
        if self.alp_consecutive_fallbacks >= 2 {
            self.locked_encoding = Some(fallback);
        }
        if fallback == Encoding::ByteStreamSplit {
            let width = bss_byte_width(self.physical_type, self.type_length);
            self.page_encoded_bytes.clear();
            encode_byte_stream_split(&self.page_plain_bytes, width, &mut self.page_encoded_bytes);
            (Encoding::ByteStreamSplit, false, true)
        } else {
            (Encoding::Plain, false, false)
        }
    }

    fn flush_open_page(&mut self, compressors: &mut Compressors) -> Result<(), WriteError> {
        if self.page_value_count == 0 {
            return Ok(());
        }

        let (encoding, use_dict_page, use_encoded_scratch) =
            self.prepare_open_page_values(compressors);
        let has_rep = self.rep_level_max > 0;
        let has_def = self.def_level_max > 0;
        let rep_bytes_slice: &[u8] = if has_rep {
            self.rep_level_encoder.finish()
        } else {
            &[]
        };
        let def_bytes_slice: &[u8] = if has_def {
            self.def_level_encoder.finish()
        } else {
            &[]
        };
        let values_bytes: &[u8] = if use_encoded_scratch {
            self.page_encoded_bytes.as_slice()
        } else if self.physical_type == PhysicalType::Boolean {
            self.page_bool_encoder.as_bytes()
        } else {
            self.page_plain_bytes.as_slice()
        };

        let Some(active_buf) = self.active_buf.as_mut() else {
            return Err(WriteError::ChunkNotStarted);
        };
        let out_buf = &mut active_buf.data_pages;
        let page_rel_offset = out_buf.len() as u64;
        let page_first_row = self.chunk_num_rows;

        #[cfg(feature = "encryption")]
        let page_crypto = match self.crypto.as_mut() {
            Some(crypto) => crypto.next_data_page_crypto()?,
            None => None,
        };

        let page_meta: WrittenPageMeta = match self.options.page_version {
            PageVersion::V1 => write_v1_data_page(
                rep_bytes_slice,
                def_bytes_slice,
                values_bytes,
                self.page_value_count,
                encoding,
                has_rep,
                has_def,
                self.options.compression,
                self.options.write_checksums,
                &self.options.limits,
                compressors,
                #[cfg(feature = "encryption")]
                page_crypto,
                out_buf,
            )?,
            PageVersion::V2 => write_v2_data_page(
                rep_bytes_slice,
                def_bytes_slice,
                values_bytes,
                self.page_value_count,
                self.page_null_count,
                self.page_row_count,
                encoding,
                self.options.compression,
                self.options.write_checksums,
                &self.options.limits,
                compressors,
                Some(&mut self.v2_backoff),
                #[cfg(feature = "encryption")]
                page_crypto,
                out_buf,
            )?,
        };
        #[cfg(feature = "encryption")]
        if let Some(crypto) = &mut self.crypto {
            crypto.data_page_ordinal = crypto.data_page_ordinal.saturating_add(1);
        }

        let page_type = match self.options.page_version {
            PageVersion::V1 => PageType::Data,
            PageVersion::V2 => PageType::DataV2,
        };
        self.record_encoding_stat(page_type, encoding);
        // V1 data pages always use RLE for definition/repetition levels in `ColumnMetaData.encodings`.
        if self.options.page_version == PageVersion::V1 {
            self.chunk_encodings.insert(Encoding::Rle);
        }
        self.record_flushed_page_metadata(
            page_rel_offset,
            page_meta.total_compressed_bytes,
            page_first_row,
            use_dict_page,
        );
        self.add_flushed_page_totals(page_meta)?;
        self.reset_open_page();
        Ok(())
    }

    fn add_flushed_page_totals(&mut self, page_meta: WrittenPageMeta) -> Result<(), WriteError> {
        self.chunk_num_values = self
            .chunk_num_values
            .checked_add(u64::from(self.page_value_count))
            .ok_or(WriteError::RowGroupTooLarge)?;
        self.chunk_num_rows = self
            .chunk_num_rows
            .checked_add(u64::from(self.page_row_count))
            .ok_or(WriteError::RowGroupTooLarge)?;
        self.chunk_uncompressed_bytes = self
            .chunk_uncompressed_bytes
            .checked_add(page_meta.total_uncompressed_bytes)
            .ok_or(WriteError::RowGroupTooLarge)?;
        self.chunk_compressed_bytes = self
            .chunk_compressed_bytes
            .checked_add(u64::from(page_meta.total_compressed_bytes))
            .ok_or(WriteError::RowGroupTooLarge)?;
        Ok(())
    }

    fn record_flushed_page_metadata(
        &mut self,
        page_rel_offset: u64,
        total_compressed_bytes: u32,
        page_first_row: u64,
        use_dict_page: bool,
    ) {
        if self.options.statistics_level == StatisticsLevel::Page && !self.chunk_suppress_page_index
        {
            if total_compressed_bytes > 0 && i32::try_from(total_compressed_bytes).is_ok() {
                self.chunk_page_locations.push(PageLocation::new(
                    page_rel_offset,
                    total_compressed_bytes,
                    page_first_row,
                ));
                if self.physical_type == PhysicalType::ByteArray {
                    self.chunk_byte_array_page_bytes
                        .push(self.page_byte_array_bytes);
                }
            } else {
                self.chunk_suppress_page_index = true;
                self.chunk_page_locations.clear();
                self.chunk_byte_array_page_bytes.clear();
            }
        }
        self.chunk_byte_array_bytes = self
            .chunk_byte_array_bytes
            .saturating_add(self.page_byte_array_bytes);
        let record_page_hist = self.options.statistics_level == StatisticsLevel::Page
            && !self.chunk_suppress_page_index;
        self.histograms.finish_page(record_page_hist);
        self.stats.finish_page(
            u64::from(self.page_null_count),
            if self.dict_state.is_active() {
                self.dict.as_ref()
            } else {
                None
            },
        );
        if use_dict_page {
            self.dict_pages_flushed += 1;
            // Checkpoint 2: check marginal uniqueness at page boundary.
            if self
                .dict
                .as_mut()
                .is_some_and(DictionaryTable::check_page_boundary_abandon)
            {
                self.activate_bloom_from_dict();
                self.dict_state = DictState::Inactive;
                self.dict_remap.clear();
                self.dict_remap_identity = None;
            }
        }
    }

    fn write_chunk_dictionary_page(
        &mut self,
        compressors: &mut Compressors,
    ) -> Result<Option<u64>, WriteError> {
        if self.dict_pages_flushed == 0 {
            return Ok(None);
        }
        let Some(dict) = &self.dict else {
            return Ok(None);
        };
        if dict.is_empty() {
            return Ok(None);
        }
        dict.encode_plain_dictionary(&mut self.dict_page_scratch);
        let dict_encoding = self.options.dictionary_page_encoding();
        let Some(active_buf) = self.active_buf.as_mut() else {
            return Err(WriteError::ChunkNotStarted);
        };
        let dict_out = &mut active_buf.dictionary_page;
        #[cfg(feature = "encryption")]
        let page_crypto = self.crypto.as_mut().and_then(|crypto| {
            crypto.encryptor.as_ref().map(|encryptor| PageCrypto {
                encryptor,
                page_aad: PageAad::Dictionary,
                aad_buf: &mut crypto.aad_buf,
                header_buf: &mut crypto.header_buf,
                body_buf: &mut crypto.body_buf,
            })
        });
        let dict_meta = write_dictionary_page(
            &self.dict_page_scratch,
            dict.len(),
            dict_encoding,
            self.options.compression,
            self.options.write_checksums,
            &self.options.limits,
            compressors,
            #[cfg(feature = "encryption")]
            page_crypto,
            dict_out,
        )?;
        let dictionary_page_size = dict_out.len() as u64;
        self.record_encoding_stat(PageType::Dictionary, dict_encoding);
        self.chunk_uncompressed_bytes = self
            .chunk_uncompressed_bytes
            .checked_add(dict_meta.total_uncompressed_bytes)
            .ok_or(WriteError::RowGroupTooLarge)?;
        self.chunk_compressed_bytes = self
            .chunk_compressed_bytes
            .checked_add(u64::from(dict_meta.total_compressed_bytes))
            .ok_or(WriteError::RowGroupTooLarge)?;
        Ok(Some(dictionary_page_size))
    }

    fn finish_chunk_inner(
        &mut self,
        compressors: &mut Compressors,
    ) -> Result<FinishedChunk, WriteError> {
        if self.page_value_count > 0 {
            self.flush_open_page(compressors)?;
        }

        let dict_page_size = self.write_chunk_dictionary_page(compressors)?;
        let has_dictionary_page = dict_page_size.is_some();
        let dictionary_page_size = dict_page_size.unwrap_or(0);

        let all_dictionary = self.dict_state.is_active() && self.dict.is_some();
        let dict_len = self.dict.as_ref().map_or(0, |d| u64::from(d.len()));
        let (statistics, mut column_index_raw, geospatial_statistics) =
            self.stats.finish_chunk(all_dictionary, dict_len);
        let (page_rep_hist, page_def_hist) = self.histograms.take_page_histograms();
        if let Some(ci) = &mut column_index_raw {
            ci.repetition_level_histograms = page_rep_hist;
            ci.definition_level_histograms = page_def_hist;
        }
        let size_statistics = if self.options.statistics_level == StatisticsLevel::None {
            None
        } else {
            let unencoded_ba = (self.physical_type == PhysicalType::ByteArray)
                .then_some(self.chunk_byte_array_bytes);
            self.histograms.finish_size_statistics(unencoded_ba)
        };

        let bloom_filter = self.finish_chunk_bloom()?;
        #[cfg(feature = "encryption")]
        let row_group_ordinal = if let Some(crypto) = &mut self.crypto {
            let ord = crypto.active_row_group_ordinal;
            crypto.next_row_group_ordinal = ord.saturating_add(1);
            ord
        } else {
            0
        };

        let page_locations = if self.chunk_suppress_page_index {
            Vec::new()
        } else {
            std::mem::take(&mut self.chunk_page_locations)
        };
        let unencoded_byte_array_data_bytes =
            if !page_locations.is_empty() && self.physical_type == PhysicalType::ByteArray {
                Some(std::mem::take(&mut self.chunk_byte_array_page_bytes))
            } else {
                None
            };
        // Never emit `ColumnIndex` without a corresponding `OffsetIndex`.
        let column_index_data = if page_locations.is_empty() {
            None
        } else {
            column_index_raw
        };

        let Some(buffer) = self.active_buf.take() else {
            return Err(WriteError::ChunkNotStarted);
        };
        let data_pages_size = buffer.data_pages.len() as u64;
        debug_assert_eq!(
            dictionary_page_size + data_pages_size,
            self.chunk_compressed_bytes
        );

        let meta = FinishedChunkMeta {
            column_index: self.column_index,
            physical_type: self.physical_type,
            codec: self.options.compression.codec(),
            encodings: self.chunk_encodings,
            encoding_stats: self.chunk_encoding_stats.clone(),
            num_values: self.chunk_num_values,
            num_rows: self.chunk_num_rows,
            total_uncompressed_size: self.chunk_uncompressed_bytes,
            total_compressed_size: self.chunk_compressed_bytes,
            dictionary_page_size,
            data_pages_size,
            has_dictionary_page,
            statistics,
            size_statistics,
            geospatial_statistics,
            page_locations,
            unencoded_byte_array_data_bytes,
            column_index_data,
            bloom_filter,
            #[cfg(feature = "encryption")]
            row_group_ordinal,
        };
        self.reset_chunk_state();
        Ok(FinishedChunk { meta, buffer })
    }

    #[cfg_attr(
        not(feature = "encryption"),
        expect(
            clippy::unnecessary_wraps,
            reason = "propagates CryptoError when the encryption feature is enabled"
        )
    )]
    fn finish_chunk_bloom(&mut self) -> Result<Option<Vec<u8>>, WriteError> {
        let Some(bloom) = self.bloom.as_mut() else {
            return Ok(None);
        };
        #[cfg(feature = "encryption")]
        if let Some(crypto) = &mut self.crypto
            && let Some(encryptor) = crypto.encryptor.as_ref()
        {
            return if bloom.is_deferred() {
                let Some(dict) = self.dict.as_ref() else {
                    return Ok(None);
                };
                let phys = self.physical_type;
                let logical = self.logical_type;
                Ok(bloom.finish_from_dictionary_encrypted(
                    u64::from(dict.len()),
                    |b| dict.for_each_entry(|raw| insert_bloom_raw(b, phys, logical, raw)),
                    encryptor,
                    &mut crypto.aad_buf,
                )?)
            } else {
                Ok(bloom.finish_encrypted(encryptor, &mut crypto.aad_buf)?)
            };
        }
        if bloom.is_deferred() {
            let Some(dict) = self.dict.as_ref() else {
                return Ok(None);
            };
            let phys = self.physical_type;
            let logical = self.logical_type;
            Ok(bloom.finish_deferred(u64::from(dict.len()), |b| {
                dict.for_each_entry(|raw| insert_bloom_raw(b, phys, logical, raw));
            }))
        } else {
            Ok(bloom.finish())
        }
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

/// Byte width of one fixed-width value for `BYTE_STREAM_SPLIT`.
#[inline]
const fn bss_byte_width(physical_type: PhysicalType, type_length: Option<u32>) -> usize {
    match physical_type {
        PhysicalType::Int32 | PhysicalType::Float => 4,
        PhysicalType::Int64 | PhysicalType::Double => 8,
        PhysicalType::FixedLenByteArray => match type_length {
            Some(len) => len as usize,
            None => 1,
        },
        _ => 1,
    }
}

/// Inserts a raw physical value into `bloom`, preserving raw IEEE-754 bytes for floats
/// while also inserting `+0.0` whenever `-0.0` is observed.
#[inline]
fn insert_bloom_raw(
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

/// One record-aligned nested chunk slice returned by [`find_nested_chunk`].
#[derive(Clone, Copy)]
struct NestedChunk {
    end: usize,
    rows: usize,
    slots: usize,
    non_null: usize,
}

#[expect(
    clippy::too_many_arguments,
    reason = "record-aligned nested page boundary scanner"
)]
fn find_nested_chunk(
    defs: &[u8],
    reps: Option<&[u8]>,
    start: usize,
    def_max: u8,
    leaf_slot_def_min: u8,
    row_budget: usize,
    value_budget: usize,
    fixed_non_null_budget: Option<usize>,
) -> Result<NestedChunk, WriteError> {
    let mut rows = 0_usize;
    let mut slots = 0_usize;
    let mut non_null = 0_usize;
    let mut i = start;

    while i < defs.len() {
        let rep = reps.map_or(0, |rs| rs[i]);
        if rep == 0 && i > start {
            let hit_rows = rows >= row_budget;
            let hit_bytes = fixed_non_null_budget.is_some_and(|b| non_null >= b);
            if hit_rows || hit_bytes {
                break;
            }
        }
        if i - start >= value_budget {
            return Err(WriteError::PageTooLarge {
                size: (i - start) as u64 + 1,
                limit: i32::MAX as u64,
            });
        }
        if rep == 0 {
            rows += 1;
        }
        let d = defs[i];
        if d == def_max {
            non_null += 1;
            slots += 1;
        } else if d >= leaf_slot_def_min {
            slots += 1;
        }
        i += 1;
    }

    Ok(NestedChunk {
        end: i,
        rows,
        slots,
        non_null,
    })
}
