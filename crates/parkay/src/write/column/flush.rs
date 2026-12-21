//! Page encoding, page framing/flush, dictionary page emission, and chunk finalization for
//! [`ColumnWriter`].

#[cfg(feature = "encryption")]
use crate::crypto::PageAad;
use crate::encoding::alp::{encode_alp_f32_bytes, encode_alp_f64_bytes};
use crate::encoding::byte_stream_split::encode_byte_stream_split;
use crate::encoding::delta_binary_packed::{
    encode_delta_binary_packed_i32_bytes, encode_delta_binary_packed_i64_bytes,
};
use crate::encoding::delta_byte_array::{
    encode_delta_byte_array_fixed, encode_delta_byte_array_plain,
};
use crate::encoding::delta_length_byte_array::encode_delta_length_byte_array_plain;
use crate::encoding::rle::RleEncoder;
use crate::errors::WriteError;
use crate::index::PageLocation;
#[cfg(feature = "encryption")]
use crate::page::write::PageCrypto;
use crate::page::write::{
    WrittenPageMeta, write_dictionary_page, write_v1_data_page, write_v2_data_page,
};
use crate::page::{Compression, Compressors};
use crate::types::{Encoding, PageType, PhysicalType};

use super::super::dictionary::DictionaryTable;
use super::super::options::{EncodingPolicy, PageVersion, StatisticsLevel};
use super::super::selector::{select_boolean_encoding, select_encoding};
use super::{ColumnWriter, FinishedChunk, FinishedChunkMeta, insert_bloom_raw};

impl ColumnWriter {
    #[inline]
    pub(super) fn record_plain_stats_and_bloom(&mut self, raw: &[u8]) {
        self.stats.update_bytes(raw);
        if let Some(bloom) = self.bloom.as_mut()
            && !bloom.is_deferred()
        {
            insert_bloom_raw(bloom, self.physical_type, self.logical_type, raw);
        }
    }

    /// Transitions a deferred Bloom filter out of dictionary mode and seeds it with every
    /// entry currently in `self.dict`.
    pub(super) fn activate_bloom_from_dict(&mut self) {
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
    /// materializing page-0 dictionary stats, re-encoding buffered page-0 IDs into `PLAIN`,
    /// and freeing dictionary memory so no orphan `DictionaryPage` is ever emitted.
    pub(super) fn abandon_dictionary_on_page_zero(&mut self) {
        debug_assert_eq!(self.dict_pages_flushed, 0);
        self.activate_bloom_from_dict();
        if let Some(dict) = &mut self.dict {
            self.stats.record_page_dict_ids(&self.page_dict_ids, dict);
            dict.reencode_ids_as_plain(&self.page_dict_ids, &mut self.page_plain_bytes);
            dict.release_memory();
        }
        self.page_dict_ids.clear();
        self.deactivate_dictionary();
    }

    /// Handles dictionary page-size or entry-count cap hit:
    /// - On page 0 (`dict_pages_flushed == 0`): rewrites page 0 to `PLAIN` and frees dict.
    /// - On page `K > 0`: flushes the open partial page as dictionary-encoded first, then
    ///   switches to `PLAIN` for the current and subsequent values.
    pub(super) fn handle_dictionary_limit_reached(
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
        self.deactivate_dictionary();
        Ok(())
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

    pub(super) fn flush_open_page(
        &mut self,
        compressors: &mut Compressors,
    ) -> Result<(), WriteError> {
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

        let Some(active_buf) = self.chunk_state.active_mut() else {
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
        if use_dict_page && let Some(dict) = self.dict.as_ref() {
            self.stats.record_page_dict_ids(&self.page_dict_ids, dict);
        }
        self.stats.finish_page(u64::from(self.page_null_count));
        if use_dict_page {
            self.dict_pages_flushed += 1;
            // Checkpoint 2: check marginal uniqueness at page boundary.
            if self
                .dict
                .as_mut()
                .is_some_and(DictionaryTable::check_page_boundary_abandon)
            {
                self.activate_bloom_from_dict();
                self.deactivate_dictionary();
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
        let Some(active_buf) = self.chunk_state.active_mut() else {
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

    pub(super) fn finish_chunk_inner(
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

        let Some(buffer) = self.chunk_state.take_active() else {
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
