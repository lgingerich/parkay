//! Sans-I/O Parquet file and row-group metadata assembler (`FileWriter` / `RowGroupWriter`).

#[cfg(feature = "encryption")]
use crate::crypto::{
    CipherMode, ColumnEncryptor, FileEncryptionProperties, encrypt_gcm_framed,
    sign_plaintext_footer,
};
#[cfg(feature = "encryption")]
use crate::errors::CryptoError;
use crate::errors::WriteError;
use crate::index::{ColumnIndexInput, PageLocation, encode_column_index, encode_offset_index};
use crate::schema::{Schema, schema_encode_elements};
use crate::thrift::{CompactWriter, ElementType};

use super::column::FinishedChunkMeta;
use super::levels::ChunkSizeStatistics;
use super::options::{SortingColumn, WriterOptions};
use super::stats::{ChunkStatistics, GeospatialStatsData};

/// 4-byte Parquet magic header and footer trailer (`"PAR1"`).
pub const PARQUET_MAGIC: &[u8; 4] = b"PAR1";

/// 4-byte Parquet magic header and footer trailer for files with an encrypted footer
/// (`"PARE"`).
#[cfg(feature = "encryption")]
pub const PARQUET_ENCRYPTED_MAGIC: &[u8; 4] = b"PARE";

/// One finalized column chunk recorded in a row group.
#[derive(Debug)]
struct RecordedColumnChunk {
    meta: FinishedChunkMeta,
    dictionary_page_offset: Option<i64>,
    data_page_offset: i64,
    bloom_filter_offset: Option<i64>,
    bloom_filter_length: Option<i32>,
    offset_index_offset: Option<i64>,
    offset_index_length: Option<i32>,
    column_index_offset: Option<i64>,
    column_index_length: Option<i32>,
    #[cfg(feature = "encryption")]
    encrypted_column_metadata: Option<Vec<u8>>,
}

/// One finalized row group recorded in [`FileWriter`].
#[derive(Debug)]
struct RecordedRowGroup {
    columns: Vec<RecordedColumnChunk>,
    total_byte_size: i64,
    total_compressed_size: i64,
    num_rows: i64,
    file_offset: i64,
    ordinal: Option<i16>,
    sorting_columns: Vec<SortingColumn>,
}

/// Sans-I/O Parquet file metadata assembler.
///
/// Tracks the file byte cursor, validates column-chunk ordering and row counts per row
/// group, and emits the contiguous footer (`[FileMetaData][footer_len: u32 LE]["PAR1"]`)
/// on [`Self::finish`].
#[derive(Debug)]
pub struct FileWriter {
    schema: Schema,
    options: WriterOptions,
    /// Precomputed `path_in_schema` segments for each leaf column (cached once per file).
    column_paths: Vec<Vec<String>>,
    /// Precomputed dotted schema paths (e.g. `"user.ssn"`) for per-column encryption lookup.
    #[cfg(feature = "encryption")]
    column_dotted_paths: Vec<String>,
    /// Current byte offset in the output file (starts at `4` after leading `"PAR1"` / `"PARE"`).
    file_offset: i64,
    total_rows: i64,
    row_groups: Vec<RecordedRowGroup>,
    finished: bool,
}

impl FileWriter {
    /// Creates a new [`FileWriter`] for `schema` and `options`.
    ///
    /// # Errors
    ///
    /// Returns [`WriteError::ColumnOutOfRange`] if any [`SortingColumn`] references a
    /// column index `>= schema.column_count()`.
    pub fn new(schema: Schema, options: WriterOptions) -> Result<Self, WriteError> {
        let col_count = schema.column_count();
        for sc in options.sorting_columns() {
            if sc.column_idx >= col_count {
                return Err(WriteError::ColumnOutOfRange {
                    column_index: sc.column_idx,
                    column_count: col_count,
                });
            }
        }
        let mut column_paths = Vec::with_capacity(col_count as usize);
        for col_idx in 0..col_count {
            let mut path = Vec::new();
            if let Some(mut cur) = schema.column(col_idx) {
                while let Some(parent) = cur.parent() {
                    path.push(cur.name().to_owned());
                    cur = parent;
                }
            }
            path.reverse();
            column_paths.push(path);
        }
        #[cfg(feature = "encryption")]
        let column_dotted_paths: Vec<String> = column_paths.iter().map(|p| p.join(".")).collect();
        #[cfg(feature = "encryption")]
        if let Some(enc) = options.encryption_properties() {
            for (col_idx, dotted) in column_dotted_paths.iter().enumerate() {
                if enc.column_key_for(dotted).is_some() && i16::try_from(col_idx).is_err() {
                    return Err(WriteError::Crypto(CryptoError::OrdinalOutOfRange));
                }
            }
        }
        Ok(Self {
            schema,
            options,
            column_paths,
            #[cfg(feature = "encryption")]
            column_dotted_paths,
            file_offset: 4,
            total_rows: 0,
            row_groups: Vec::new(),
            finished: false,
        })
    }

    /// Leading 4-byte Parquet magic header (`b"PAR1"`, or `b"PARE"` when encrypted footer
    /// mode is enabled) to write at byte offset `0`.
    #[must_use]
    pub const fn magic_bytes(&self) -> &'static [u8; 4] {
        #[cfg(feature = "encryption")]
        if let Some(enc) = self.options.encryption_properties()
            && enc.encrypt_footer()
        {
            return PARQUET_ENCRYPTED_MAGIC;
        }
        PARQUET_MAGIC
    }

    /// The file's [`Schema`].
    #[must_use]
    pub const fn schema(&self) -> &Schema {
        &self.schema
    }

    /// Current file byte offset after all completed row groups (starts at `4`).
    #[must_use]
    pub const fn file_offset(&self) -> u64 {
        self.file_offset.cast_unsigned()
    }

    /// Number of completed row groups written so far.
    #[must_use]
    pub fn row_group_count(&self) -> usize {
        self.row_groups.len()
    }

    /// Total rows committed across all completed row groups so far.
    #[must_use]
    pub const fn total_rows(&self) -> u64 {
        self.total_rows.cast_unsigned()
    }

    /// Begins a new row group declaring `row_count` top-level rows.
    ///
    /// # Errors
    ///
    /// Returns [`WriteError::FileAlreadyFinished`] if [`Self::finish`] has already been
    /// called, [`WriteError::EmptyRowGroup`] if `row_count == 0`, or
    /// [`WriteError::RowGroupTooLarge`] if `row_count > i64::MAX`.
    pub fn begin_row_group(&mut self, row_count: u64) -> Result<RowGroupWriter<'_>, WriteError> {
        if self.finished {
            return Err(WriteError::FileAlreadyFinished);
        }
        if row_count == 0 {
            return Err(WriteError::EmptyRowGroup);
        }
        let Ok(row_count_i64) = i64::try_from(row_count) else {
            return Err(WriteError::RowGroupTooLarge);
        };
        #[cfg(feature = "encryption")]
        if self.options.encryption_properties().is_some()
            && i16::try_from(self.row_groups.len()).is_err()
        {
            return Err(WriteError::Crypto(CryptoError::OrdinalOutOfRange));
        }
        let col_count = self.schema.column_count() as usize;
        let start_offset = self.file_offset;
        Ok(RowGroupWriter {
            file: self,
            row_count,
            row_count_i64,
            start_offset,
            cursor: start_offset,
            total_uncompressed_size: 0,
            total_compressed_size: 0,
            columns: Vec::with_capacity(col_count),
        })
    }

    /// Finalizes the file and returns the complete contiguous trailing bytes:
    /// `[All ColumnIndexes][All OffsetIndexes][FileMetaData][footer_len: u32 LE]["PAR1"]`.
    ///
    /// # Errors
    ///
    /// Returns [`WriteError::FileAlreadyFinished`] if already finished,
    /// [`WriteError::OffsetOverflow`] if tail offsets overflow `i64::MAX`, or
    /// [`WriteError::FooterTooLarge`] if the serialized `FileMetaData` exceeds
    /// `Limits::footer_size_max` or `u32::MAX`.
    pub fn finish(mut self) -> Result<Vec<u8>, WriteError> {
        if self.finished {
            return Err(WriteError::FileAlreadyFinished);
        }
        self.finished = true;

        let mut tail = Vec::new();
        self.encode_tail_page_indexes(&mut tail)?;

        #[cfg(feature = "encryption")]
        if self.options.encryption_properties().is_some() {
            self.prepare_encrypted_column_metadata()?;
        }

        let footer_start = tail.len();
        #[cfg(feature = "encryption")]
        let trailing_magic = if let Some(enc) = self.options.encryption_properties() {
            if enc.encrypt_footer() {
                // `PARE`: [FileCryptoMetaData][GCM(FileMetaData)]
                CompactWriter::new(&mut tail).write_struct(|f| {
                    f.field_struct(1, |u| encode_encryption_algorithm(enc, u));
                    if let Some(meta) = enc.footer_key_metadata() {
                        f.field_binary(2, meta);
                    }
                });
                let mut plain_fmd = Vec::new();
                self.encode_file_metadata(&mut plain_fmd);
                let mut footer_aad = Vec::new();
                enc.file_aad().write_footer_aad(&mut footer_aad);
                let mut enc_fmd = Vec::new();
                encrypt_gcm_framed(enc.footer_key(), &footer_aad, &plain_fmd, &mut enc_fmd)?;
                tail.extend_from_slice(&enc_fmd);
                PARQUET_ENCRYPTED_MAGIC
            } else {
                // Plaintext-footer `PAR1`: [FileMetaData (fields 8, 9)][28-byte GCM signature]
                self.encode_file_metadata(&mut tail);
                let fmd_end = tail.len();
                let mut footer_aad = Vec::new();
                enc.file_aad().write_footer_aad(&mut footer_aad);
                let mut sig_scratch = Vec::new();
                let sig = sign_plaintext_footer(
                    enc.footer_key(),
                    &footer_aad,
                    &tail[footer_start..fmd_end],
                    &mut sig_scratch,
                )?;
                tail.extend_from_slice(&sig);
                PARQUET_MAGIC
            }
        } else {
            self.encode_file_metadata(&mut tail);
            PARQUET_MAGIC
        };
        #[cfg(not(feature = "encryption"))]
        let trailing_magic = {
            self.encode_file_metadata(&mut tail);
            PARQUET_MAGIC
        };

        let footer_len = tail.len() - footer_start;
        let footer_limit = u64::from(self.options.limits().footer_size_max());
        if (footer_len as u64) > footer_limit {
            return Err(WriteError::FooterTooLarge {
                size: footer_len as u64,
                limit: footer_limit,
            });
        }
        let Ok(footer_len_u32) = u32::try_from(footer_len) else {
            return Err(WriteError::FooterTooLarge {
                size: footer_len as u64,
                limit: u64::from(u32::MAX),
            });
        };
        tail.extend_from_slice(&footer_len_u32.to_le_bytes());
        tail.extend_from_slice(trailing_magic);
        Ok(tail)
    }

    /// Pre-encrypts `ColumnMetaData` structs for every column chunk that must omit field 3
    /// (`meta_data`) and emit field 9 (`encrypted_column_metadata`).
    #[cfg(feature = "encryption")]
    fn prepare_encrypted_column_metadata(&mut self) -> Result<(), WriteError> {
        let Some(enc) = self.options.encryption_properties().cloned() else {
            return Ok(());
        };
        let file_aad = enc.file_aad();
        let mut plain_meta = Vec::new();
        let mut aad_buf = Vec::new();
        for (rg_idx, rg) in self.row_groups.iter_mut().enumerate() {
            let Ok(rg_ord) = i16::try_from(rg_idx) else {
                return Err(WriteError::Crypto(CryptoError::OrdinalOutOfRange));
            };
            for col in &mut rg.columns {
                let col_idx = col.meta.column_index as usize;
                let Some((key, _key_meta, uses_footer_key)) =
                    enc.column_key_for(&self.column_dotted_paths[col_idx])
                else {
                    continue;
                };
                if uses_footer_key && enc.encrypt_footer() {
                    continue;
                }
                let Ok(col_ord) = i16::try_from(col_idx) else {
                    return Err(WriteError::Crypto(CryptoError::OrdinalOutOfRange));
                };
                plain_meta.clear();
                CompactWriter::new(&mut plain_meta).write_struct(|m| {
                    encode_column_metadata_fields(col, &self.column_paths[col_idx], m);
                });
                let encryptor = ColumnEncryptor::new(
                    key.clone(),
                    enc.cipher_mode(),
                    file_aad.clone(),
                    rg_ord,
                    col_ord,
                );
                let mut encrypted = Vec::new();
                encryptor.encrypt_column_metadata(&plain_meta, &mut aad_buf, &mut encrypted)?;
                col.encrypted_column_metadata = Some(encrypted);
            }
        }
        Ok(())
    }

    /// Emits `[All ColumnIndexes][All OffsetIndexes]` into `tail` and records their
    /// absolute file offsets and lengths on every [`RecordedColumnChunk`].
    fn encode_tail_page_indexes(&mut self, tail: &mut Vec<u8>) -> Result<(), WriteError> {
        self.encode_tail_column_indexes(tail)?;
        self.encode_tail_offset_indexes(tail)
    }

    fn encode_tail_column_indexes(&mut self, tail: &mut Vec<u8>) -> Result<(), WriteError> {
        let tail_base = self.file_offset;
        let max_index_bytes = self.options.limits().page_index_size_max() as usize;
        #[cfg(feature = "encryption")]
        let enc = self.options.encryption_properties().cloned();
        #[cfg(feature = "encryption")]
        let file_aad = enc.as_ref().map(FileEncryptionProperties::file_aad);
        #[cfg(feature = "encryption")]
        let mut plain_buf = Vec::new();
        #[cfg(feature = "encryption")]
        let mut aad_buf = Vec::new();

        let mut min_views: Vec<&[u8]> = Vec::new();
        let mut max_views: Vec<&[u8]> = Vec::new();
        for (rg_idx, rg) in self.row_groups.iter_mut().enumerate() {
            let _ = rg_idx;
            for col in &mut rg.columns {
                if col.meta.page_locations.is_empty() {
                    continue;
                }
                let Some(ci) = col.meta.column_index_data.as_ref() else {
                    continue;
                };
                let start = tail.len();
                min_views.clear();
                min_views.extend(ci.min_values.iter().map(Vec::as_slice));
                max_views.clear();
                max_views.extend(ci.max_values.iter().map(Vec::as_slice));
                let input = ColumnIndexInput {
                    null_pages: &ci.null_pages,
                    min_values: &min_views,
                    max_values: &max_views,
                    boundary_order: ci.boundary_order,
                    null_counts: Some(&ci.null_counts),
                    repetition_level_histograms: ci.repetition_level_histograms.as_deref(),
                    definition_level_histograms: ci.definition_level_histograms.as_deref(),
                    nan_counts: ci.nan_counts.as_deref(),
                };
                #[cfg(feature = "encryption")]
                let encrypted_column = if let (Some(enc), Some(aad)) = (&enc, &file_aad)
                    && let Some((key, _, _)) = enc
                        .column_key_for(&self.column_dotted_paths[col.meta.column_index as usize])
                {
                    let Ok(rg_ord) = i16::try_from(rg_idx) else {
                        return Err(WriteError::Crypto(CryptoError::OrdinalOutOfRange));
                    };
                    let Ok(col_ord) = i16::try_from(col.meta.column_index) else {
                        return Err(WriteError::Crypto(CryptoError::OrdinalOutOfRange));
                    };
                    plain_buf.clear();
                    encode_column_index(&input, &mut plain_buf);
                    let encryptor = ColumnEncryptor::new(
                        key.clone(),
                        enc.cipher_mode(),
                        aad.clone(),
                        rg_ord,
                        col_ord,
                    );
                    encryptor.encrypt_column_index_append(&plain_buf, &mut aad_buf, tail)?;
                    true
                } else {
                    false
                };
                #[cfg(not(feature = "encryption"))]
                let encrypted_column = false;
                if !encrypted_column {
                    encode_column_index(&input, tail);
                }
                let len = tail.len() - start;
                if len > 0
                    && len <= max_index_bytes
                    && let Ok(len_i32) = i32::try_from(len)
                {
                    let Ok(start_i64) = i64::try_from(start) else {
                        return Err(WriteError::OffsetOverflow);
                    };
                    let offset = tail_base
                        .checked_add(start_i64)
                        .ok_or(WriteError::OffsetOverflow)?;
                    col.column_index_offset = Some(offset);
                    col.column_index_length = Some(len_i32);
                } else {
                    tail.truncate(start);
                }
            }
        }
        Ok(())
    }

    fn encode_tail_offset_indexes(&mut self, tail: &mut Vec<u8>) -> Result<(), WriteError> {
        let tail_base = self.file_offset;
        let max_index_bytes = self.options.limits().page_index_size_max() as usize;
        #[cfg(feature = "encryption")]
        let enc = self.options.encryption_properties().cloned();
        #[cfg(feature = "encryption")]
        let file_aad = enc.as_ref().map(FileEncryptionProperties::file_aad);
        #[cfg(feature = "encryption")]
        let mut plain_buf = Vec::new();
        #[cfg(feature = "encryption")]
        let mut aad_buf = Vec::new();

        for (rg_idx, rg) in self.row_groups.iter_mut().enumerate() {
            let _ = rg_idx;
            for col in &mut rg.columns {
                if col.meta.page_locations.is_empty() {
                    continue;
                }
                let start = tail.len();
                #[cfg(feature = "encryption")]
                let encrypted_column = if let (Some(enc), Some(aad)) = (&enc, &file_aad)
                    && let Some((key, _, _)) = enc
                        .column_key_for(&self.column_dotted_paths[col.meta.column_index as usize])
                {
                    let Ok(rg_ord) = i16::try_from(rg_idx) else {
                        return Err(WriteError::Crypto(CryptoError::OrdinalOutOfRange));
                    };
                    let Ok(col_ord) = i16::try_from(col.meta.column_index) else {
                        return Err(WriteError::Crypto(CryptoError::OrdinalOutOfRange));
                    };
                    plain_buf.clear();
                    encode_offset_index(
                        &col.meta.page_locations,
                        col.meta.unencoded_byte_array_data_bytes.as_deref(),
                        &mut plain_buf,
                    );
                    let encryptor = ColumnEncryptor::new(
                        key.clone(),
                        enc.cipher_mode(),
                        aad.clone(),
                        rg_ord,
                        col_ord,
                    );
                    encryptor.encrypt_offset_index_append(&plain_buf, &mut aad_buf, tail)?;
                    true
                } else {
                    false
                };
                #[cfg(not(feature = "encryption"))]
                let encrypted_column = false;
                if !encrypted_column {
                    encode_offset_index(
                        &col.meta.page_locations,
                        col.meta.unencoded_byte_array_data_bytes.as_deref(),
                        tail,
                    );
                }
                let len = tail.len() - start;
                if len > 0
                    && len <= max_index_bytes
                    && let Ok(len_i32) = i32::try_from(len)
                {
                    let Ok(start_i64) = i64::try_from(start) else {
                        return Err(WriteError::OffsetOverflow);
                    };
                    let offset = tail_base
                        .checked_add(start_i64)
                        .ok_or(WriteError::OffsetOverflow)?;
                    col.offset_index_offset = Some(offset);
                    col.offset_index_length = Some(len_i32);
                } else {
                    // Never leave a `ColumnIndex` pointing without a paired `OffsetIndex`.
                    tail.truncate(start);
                    col.column_index_offset = None;
                    col.column_index_length = None;
                }
            }
        }
        Ok(())
    }

    fn encode_file_metadata(&self, out: &mut Vec<u8>) {
        let col_count = self.schema.column_count() as usize;
        CompactWriter::new(out).write_struct(|f| {
            // Field 1: version = 1 (parquet.thrift:1410-1413).
            f.field_i32(1, 1);
            // Field 2: schema (`list<SchemaElement>`).
            f.field_list(
                2,
                ElementType::Struct,
                self.schema.node_count() as usize,
                |w| {
                    schema_encode_elements(&self.schema, w);
                },
            );
            // Field 3: num_rows.
            f.field_i64(3, self.total_rows);
            // Field 4: row_groups.
            f.field_list(4, ElementType::Struct, self.row_groups.len(), |w| {
                for rg in &self.row_groups {
                    encode_row_group(
                        rg,
                        &self.column_paths,
                        #[cfg(feature = "encryption")]
                        &self.column_dotted_paths,
                        #[cfg(feature = "encryption")]
                        self.options.encryption_properties(),
                        w,
                    );
                }
            });
            // Field 5: key_value_metadata (optional).
            let kv = self.options.key_value_metadata();
            if !kv.is_empty() {
                f.field_list(5, ElementType::Struct, kv.len(), |w| {
                    for (k, v) in kv {
                        w.write_struct(|entry| {
                            entry.field_str(1, k);
                            if let Some(val) = v {
                                entry.field_str(2, val);
                            }
                        });
                    }
                });
            }
            // Field 6: created_by (optional).
            if let Some(created_by) = self.options.created_by() {
                f.field_str(6, created_by);
            }
            // Field 7: column_orders (always exact length `schema.column_count()`).
            f.field_list(7, ElementType::Struct, col_count, |w| {
                for _ in 0..col_count {
                    w.write_struct(|order| {
                        // Union member 1: TypeDefinedOrder (empty struct).
                        order.field_struct(1, |_| {});
                    });
                }
            });
            // Fields 8-9: plaintext-footer encryption algorithm and signing key metadata.
            #[cfg(feature = "encryption")]
            if let Some(enc) = self.options.encryption_properties()
                && !enc.encrypt_footer()
            {
                f.field_struct(8, |u| encode_encryption_algorithm(enc, u));
                if let Some(meta) = enc.footer_key_metadata() {
                    f.field_binary(9, meta);
                }
            }
        });
    }
}

#[cfg(feature = "encryption")]
fn encode_encryption_algorithm(
    enc: &FileEncryptionProperties,
    u: &mut crate::thrift::StructWriter<'_, '_>,
) {
    let union_field = match enc.cipher_mode() {
        CipherMode::AesGcmV1 => 1,
        CipherMode::AesGcmCtrV1 => 2,
    };
    u.field_struct(union_field, |a| {
        if enc.store_aad_prefix_in_file()
            && let Some(prefix) = enc.aad_prefix()
        {
            a.field_binary(1, prefix);
        }
        a.field_binary(2, enc.aad_file_unique());
        if enc.aad_prefix().is_some() && !enc.store_aad_prefix_in_file() {
            a.field_bool(3, true);
        }
    });
}

fn encode_row_group(
    rg: &RecordedRowGroup,
    column_paths: &[Vec<String>],
    #[cfg(feature = "encryption")] column_dotted_paths: &[String],
    #[cfg(feature = "encryption")] encryption: Option<&FileEncryptionProperties>,
    w: &mut CompactWriter<'_>,
) {
    w.write_struct(|s| {
        // Field 1: columns (`list<ColumnChunk>`).
        s.field_list(1, ElementType::Struct, rg.columns.len(), |cw| {
            for col in &rg.columns {
                let col_idx = col.meta.column_index as usize;
                let path = &column_paths[col_idx];
                encode_column_chunk(
                    col,
                    path,
                    #[cfg(feature = "encryption")]
                    &column_dotted_paths[col_idx],
                    #[cfg(feature = "encryption")]
                    encryption,
                    cw,
                );
            }
        });
        // Field 2: total_byte_size.
        s.field_i64(2, rg.total_byte_size);
        // Field 3: num_rows.
        s.field_i64(3, rg.num_rows);
        // Field 4: sorting_columns (optional).
        if !rg.sorting_columns.is_empty() {
            s.field_list(4, ElementType::Struct, rg.sorting_columns.len(), |sw| {
                for sc in &rg.sorting_columns {
                    sw.write_struct(|entry| {
                        entry.field_i32(1, sc.column_idx.cast_signed());
                        entry.field_bool(2, sc.descending);
                        entry.field_bool(3, sc.nulls_first);
                    });
                }
            });
        }
        // Field 5: file_offset.
        s.field_i64(5, rg.file_offset);
        // Field 6: total_compressed_size.
        s.field_i64(6, rg.total_compressed_size);
        // Field 7: ordinal (only when `rg_idx <= i16::MAX`).
        if let Some(ordinal) = rg.ordinal {
            s.field_i16(7, ordinal);
        }
    });
}

fn encode_column_chunk(
    col: &RecordedColumnChunk,
    path: &[String],
    #[cfg(feature = "encryption")] dotted_path: &str,
    #[cfg(feature = "encryption")] encryption: Option<&FileEncryptionProperties>,
    w: &mut CompactWriter<'_>,
) {
    #[cfg(feature = "encryption")]
    let col_enc = encryption.and_then(|enc| enc.column_key_for(dotted_path));
    #[cfg(feature = "encryption")]
    let emit_inline_metadata = col.encrypted_column_metadata.is_none();
    #[cfg(not(feature = "encryption"))]
    let emit_inline_metadata = true;

    w.write_struct(|cc| {
        // Field 2: required i64 file_offset = 0 (parquet.thrift).
        cc.field_i64(2, 0);
        // Field 3: optional ColumnMetaData meta_data (omitted when encrypted separately).
        if emit_inline_metadata {
            cc.field_struct(3, |m| {
                encode_column_metadata_fields(col, path, m);
            });
        }
        // Fields 4-5: paired offset_index_offset & offset_index_length.
        if let (Some(off), Some(len)) = (col.offset_index_offset, col.offset_index_length) {
            cc.field_i64(4, off);
            cc.field_i32(5, len);
        }
        // Fields 6-7: paired column_index_offset & column_index_length.
        if let (Some(off), Some(len)) = (col.column_index_offset, col.column_index_length) {
            cc.field_i64(6, off);
            cc.field_i32(7, len);
        }
        // Field 8: optional ColumnCryptoMetaData crypto_metadata.
        #[cfg(feature = "encryption")]
        if let Some((_key, key_meta, uses_footer_key)) = col_enc {
            cc.field_struct(8, |cm| {
                if uses_footer_key {
                    // Union member 1: ENCRYPTION_WITH_FOOTER_KEY (empty struct).
                    cm.field_struct(1, |_| {});
                } else {
                    // Union member 2: ENCRYPTION_WITH_COLUMN_KEY.
                    cm.field_struct(2, |ck| {
                        ck.field_list(1, ElementType::Binary, path.len(), |pw| {
                            for segment in path {
                                pw.write_str(segment);
                            }
                        });
                        if let Some(meta) = key_meta {
                            ck.field_binary(2, meta);
                        }
                    });
                }
            });
        }
        // Field 9: optional binary encrypted_column_metadata.
        #[cfg(feature = "encryption")]
        if let Some(enc_meta) = col.encrypted_column_metadata.as_deref() {
            cc.field_binary(9, enc_meta);
        }
    });
}

fn encode_column_metadata_fields(
    col: &RecordedColumnChunk,
    path: &[String],
    m: &mut crate::thrift::StructWriter<'_, '_>,
) {
    let meta = &col.meta;
    // Field 1: type.
    m.field_i32(1, meta.physical_type.to_code());
    // Field 2: encodings (`list<Encoding>`).
    m.field_list(2, ElementType::I32, meta.encodings.len(), |ew| {
        for enc in meta.encodings.iter() {
            ew.write_i32(enc.to_code());
        }
    });
    // Field 3: path_in_schema (`list<string>`).
    m.field_list(3, ElementType::Binary, path.len(), |pw| {
        for segment in path {
            pw.write_str(segment);
        }
    });
    // Field 4: codec.
    m.field_i32(4, meta.codec.to_code());
    // Field 5: num_values.
    m.field_i64(5, meta.num_values.cast_signed());
    // Field 6: total_uncompressed_size.
    m.field_i64(6, meta.total_uncompressed_size.cast_signed());
    // Field 7: total_compressed_size.
    m.field_i64(7, meta.total_compressed_size.cast_signed());
    // Field 9: data_page_offset.
    m.field_i64(9, col.data_page_offset);
    // Field 11: dictionary_page_offset (optional).
    if let Some(dict_offset) = col.dictionary_page_offset {
        m.field_i64(11, dict_offset);
    }
    // Field 12: statistics (optional).
    if let Some(stats) = &meta.statistics {
        encode_statistics(stats, m);
    }
    // Field 13: encoding_stats (omitting any `count == 0` entries).
    let non_zero_stats = meta.encoding_stats.iter().filter(|s| s.count > 0).count();
    if non_zero_stats > 0 {
        m.field_list(13, ElementType::Struct, non_zero_stats, |sw| {
            for stat in meta.encoding_stats.iter().filter(|s| s.count > 0) {
                sw.write_struct(|es| {
                    es.field_i32(1, stat.page_type.to_code());
                    es.field_i32(2, stat.encoding.to_code());
                    es.field_i32(3, stat.count);
                });
            }
        });
    }
    // Field 14: bloom_filter_offset (optional).
    if let Some(bloom_offset) = col.bloom_filter_offset {
        m.field_i64(14, bloom_offset);
    }
    // Field 15: bloom_filter_length (optional).
    if let Some(bloom_len) = col.bloom_filter_length {
        m.field_i32(15, bloom_len);
    }
    // Field 16: size_statistics (optional).
    if let Some(size_stats) = &meta.size_statistics {
        encode_size_statistics(size_stats, m);
    }
    // Field 17: geospatial_statistics (optional).
    if let Some(geo) = &meta.geospatial_statistics {
        encode_geospatial_statistics(geo, m);
    }
}

fn encode_statistics(stats: &ChunkStatistics, m: &mut crate::thrift::StructWriter<'_, '_>) {
    m.field_struct(12, |st| {
        if stats.emit_deprecated_min_max {
            if let Some(max_b) = &stats.max_value {
                st.field_binary(1, max_b);
            }
            if let Some(min_b) = &stats.min_value {
                st.field_binary(2, min_b);
            }
        }
        st.field_i64(3, stats.null_count.cast_signed());
        if let Some(distinct) = stats.distinct_count {
            st.field_i64(4, distinct.cast_signed());
        }
        if let Some(max_b) = &stats.max_value {
            st.field_binary(5, max_b);
        }
        if let Some(min_b) = &stats.min_value {
            st.field_binary(6, min_b);
        }
        if stats.max_value.is_some() {
            st.field_bool(7, stats.is_max_value_exact);
        }
        if stats.min_value.is_some() {
            st.field_bool(8, stats.is_min_value_exact);
        }
        if let Some(nan_count) = stats.nan_count {
            st.field_i64(9, nan_count.cast_signed());
        }
    });
}

fn encode_size_statistics(
    size_stats: &ChunkSizeStatistics,
    m: &mut crate::thrift::StructWriter<'_, '_>,
) {
    m.field_struct(16, |ss| {
        if let Some(bytes) = size_stats.unencoded_byte_array_data_bytes {
            ss.field_i64(1, bytes.cast_signed());
        }
        if let Some(rep_hist) = &size_stats.repetition_level_histogram {
            ss.field_list(2, ElementType::I64, rep_hist.len(), |w| {
                for &count in rep_hist {
                    w.write_i64(count.cast_signed());
                }
            });
        }
        if let Some(def_hist) = &size_stats.definition_level_histogram {
            ss.field_list(3, ElementType::I64, def_hist.len(), |w| {
                for &count in def_hist {
                    w.write_i64(count.cast_signed());
                }
            });
        }
    });
}

fn encode_geospatial_statistics(
    geo: &GeospatialStatsData,
    m: &mut crate::thrift::StructWriter<'_, '_>,
) {
    m.field_struct(17, |g| {
        if let Some(bbox) = geo.bbox {
            g.field_struct(1, |b| {
                b.field_double(1, bbox.xmin);
                b.field_double(2, bbox.xmax);
                b.field_double(3, bbox.ymin);
                b.field_double(4, bbox.ymax);
                if let Some((zmin, zmax)) = bbox.z_range {
                    b.field_double(5, zmin);
                    b.field_double(6, zmax);
                }
                if let Some((mmin, mmax)) = bbox.m_range {
                    b.field_double(7, mmin);
                    b.field_double(8, mmax);
                }
            });
        }
        if !geo.geospatial_types.is_empty() {
            g.field_list(2, ElementType::I32, geo.geospatial_types.len(), |tw| {
                for &code in &geo.geospatial_types {
                    tw.write_i32(code);
                }
            });
        }
    });
}

/// Active row-group metadata registrar returned by [`FileWriter::begin_row_group`].
#[derive(Debug)]
pub struct RowGroupWriter<'a> {
    file: &'a mut FileWriter,
    row_count: u64,
    row_count_i64: i64,
    start_offset: i64,
    cursor: i64,
    total_uncompressed_size: i64,
    total_compressed_size: i64,
    columns: Vec<RecordedColumnChunk>,
}

impl RowGroupWriter<'_> {
    /// Registers the next column chunk in schema order (`0..schema.column_count()`).
    ///
    /// # Errors
    ///
    /// Returns [`WriteError::ColumnOrderMismatch`] if `meta.column_index()` does not equal
    /// the next expected column, [`WriteError::RowCountMismatch`] if `meta.num_rows()`
    /// disagrees with the row group's declared row count, or [`WriteError::OffsetOverflow`]
    /// / [`WriteError::RowGroupTooLarge`] on `i64` overflow.
    pub fn add_column_chunk(&mut self, mut meta: FinishedChunkMeta) -> Result<(), WriteError> {
        let expected_col = self.columns.len() as u32;
        if meta.column_index != expected_col {
            return Err(WriteError::ColumnOrderMismatch {
                expected: expected_col,
                found: meta.column_index,
            });
        }
        if meta.num_rows != self.row_count {
            return Err(WriteError::RowCountMismatch {
                column_index: meta.column_index,
                expected: self.row_count,
                found: meta.num_rows,
            });
        }
        #[cfg(feature = "encryption")]
        if let Some(enc) = self.file.options.encryption_properties()
            && enc
                .column_key_for(&self.file.column_dotted_paths[expected_col as usize])
                .is_some()
        {
            let expected_rg = self.file.row_groups.len() as u32;
            if meta.row_group_ordinal != expected_rg {
                return Err(WriteError::InvalidOption {
                    detail: "encrypted column chunk was encoded for a different row group ordinal",
                });
            }
        }
        let Ok(uncompressed_i64) = i64::try_from(meta.total_uncompressed_size) else {
            return Err(WriteError::RowGroupTooLarge);
        };
        let Ok(compressed_i64) = i64::try_from(meta.total_compressed_size) else {
            return Err(WriteError::RowGroupTooLarge);
        };
        let Ok(dict_size_i64) = i64::try_from(meta.dictionary_page_size) else {
            return Err(WriteError::OffsetOverflow);
        };
        let dictionary_page_offset = meta.has_dictionary_page.then_some(self.cursor);
        let data_page_offset = self
            .cursor
            .checked_add(dict_size_i64)
            .ok_or(WriteError::OffsetOverflow)?;
        let next_cursor = self
            .cursor
            .checked_add(compressed_i64)
            .ok_or(WriteError::OffsetOverflow)?;

        // Shift relative `OffsetIndex` page offsets into absolute file byte offsets.
        let data_page_base = data_page_offset.cast_unsigned();
        for loc in &mut meta.page_locations {
            let abs_off = data_page_base
                .checked_add(loc.offset())
                .ok_or(WriteError::OffsetOverflow)?;
            if i64::try_from(abs_off).is_err() {
                return Err(WriteError::OffsetOverflow);
            }
            *loc = PageLocation::new(abs_off, loc.compressed_size(), loc.first_row_index());
        }

        self.total_uncompressed_size = self
            .total_uncompressed_size
            .checked_add(uncompressed_i64)
            .ok_or(WriteError::RowGroupTooLarge)?;
        self.total_compressed_size = self
            .total_compressed_size
            .checked_add(compressed_i64)
            .ok_or(WriteError::RowGroupTooLarge)?;
        self.cursor = next_cursor;
        self.columns.push(RecordedColumnChunk {
            meta,
            dictionary_page_offset,
            data_page_offset,
            bloom_filter_offset: None,
            bloom_filter_length: None,
            offset_index_offset: None,
            offset_index_length: None,
            column_index_offset: None,
            column_index_length: None,
            #[cfg(feature = "encryption")]
            encrypted_column_metadata: None,
        });
        Ok(())
    }

    /// Commits this row group into its parent [`FileWriter`], advancing the file cursor
    /// atomically and writing any per-row-group Bloom filters into `bloom_out`.
    ///
    /// # Errors
    ///
    /// Returns [`WriteError::ColumnCountMismatch`] if fewer than `schema.column_count()`
    /// column chunks were added, [`WriteError::OffsetOverflow`] if Bloom filter offsets
    /// overflow `i64::MAX`, or [`WriteError::RowGroupTooLarge`] if total file rows
    /// overflow `i64::MAX`.
    pub fn finish(mut self, bloom_out: &mut Vec<u8>) -> Result<(), WriteError> {
        let expected = self.file.schema.column_count();
        let found = self.columns.len() as u32;
        if found != expected {
            return Err(WriteError::ColumnCountMismatch { expected, found });
        }
        let new_total_rows = self
            .file
            .total_rows
            .checked_add(self.row_count_i64)
            .ok_or(WriteError::RowGroupTooLarge)?;

        // Pre-validate all Bloom filter lengths/offsets before mutating `bloom_out` so
        // `finish()` remains atomic on error.
        let mut bloom_cursor = self.cursor;
        for col in &self.columns {
            if let Some(bytes) = col.meta.bloom_filter.as_ref() {
                let Ok(len_i32) = i32::try_from(bytes.len()) else {
                    return Err(WriteError::RowGroupTooLarge);
                };
                bloom_cursor = bloom_cursor
                    .checked_add(i64::from(len_i32))
                    .ok_or(WriteError::OffsetOverflow)?;
            }
        }
        for col in &mut self.columns {
            if let Some(bytes) = col.meta.bloom_filter.take() {
                let Ok(len_i32) = i32::try_from(bytes.len()) else {
                    return Err(WriteError::RowGroupTooLarge);
                };
                col.bloom_filter_offset = Some(self.cursor);
                col.bloom_filter_length = Some(len_i32);
                self.cursor += i64::from(len_i32);
                bloom_out.extend_from_slice(&bytes);
            }
        }
        debug_assert_eq!(self.cursor, bloom_cursor);

        let ordinal = i16::try_from(self.file.row_groups.len()).ok();
        let sorting_columns = self.file.options.sorting_columns().to_vec();
        self.file.row_groups.push(RecordedRowGroup {
            columns: self.columns,
            total_byte_size: self.total_uncompressed_size,
            total_compressed_size: self.total_compressed_size,
            num_rows: self.row_count_i64,
            file_offset: self.start_offset,
            ordinal,
            sorting_columns,
        });
        self.file.total_rows = new_total_rows;
        self.file.file_offset = self.cursor;
        Ok(())
    }
}
