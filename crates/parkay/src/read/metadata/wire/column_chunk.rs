//! Decoding one `ColumnChunk` and its `ColumnMetaData`: the fields an extraction asks
//! for, and nothing else.

#[cfg(feature = "encryption")]
use crate::crypto::{ColumnDecryptor, ModuleType, decrypt_gcm_framed};
#[cfg(feature = "encryption")]
use crate::errors::CryptoError;
use crate::errors::{FooterError, FooterUnsupported as Unsupported, Structure};
#[cfg(feature = "encryption")]
use crate::read::metadata::crypto::{FileEncryption, column_crypto_metadata_decode};
use crate::read::metadata::types::{
    BloomFilterLocation, BoundingBox, ByteRange, Bytes, GeospatialStatistics, Location,
    PageIndexLocations, SizeStatistics, SlabSpan, Statistics,
};
use crate::read::metadata::utils::{
    FooterBuffer, duplicate_field, footer_u32, invalid_value, missing_field, read_enum,
    read_list_len, read_u32, read_u64,
};
use crate::thrift::{CompactReader, ElementType, FieldCursor, FieldType, Seen, decode_struct};
use crate::types::{CompressionCodec, Encoding, Encodings, PageType};

/// Encodings, codec, value count, both sizes, and the data page offset.
const LOCATION_REQUIRED: u32 = (1 << 2) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 9);
/// The optional dictionary page offset field, kept in `wanted_fields` only when the
/// chunk's encodings include a dictionary encoding.
const DICTIONARY_PAGE_OFFSET_FIELD: u32 = 1 << 11;
/// The required location fields plus the optional dictionary page offset.
const LOCATION_FIELDS: u32 = LOCATION_REQUIRED | DICTIONARY_PAGE_OFFSET_FIELD;
/// The optional statistics field.
const STATISTICS_FIELDS: u32 = 1 << 12;
/// The optional encoding statistics field.
const DATA_PAGE_ENCODINGS_FIELDS: u32 = 1 << 13;
/// The optional Bloom filter offset and length fields.
const BLOOM_FILTER_FIELDS: u32 = (1 << 14) | (1 << 15);
/// The optional size statistics field.
const SIZE_STATISTICS_FIELDS: u32 = 1 << 16;
/// The optional geospatial statistics field.
const GEOSPATIAL_STATISTICS_FIELDS: u32 = 1 << 17;

/// One column chunk to decode: the footer, where the chunk starts in it, and the size of
/// the file its offsets must fall within.
#[derive(Debug, Clone, Copy)]
pub(in crate::read::metadata) struct Chunk<'a> {
    pub(in crate::read::metadata) footer: &'a FooterBuffer,
    pub(in crate::read::metadata) position: u32,
    pub(in crate::read::metadata) file_size: u64,
    #[cfg(feature = "encryption")]
    pub(in crate::read::metadata) encryption: Option<&'a FileEncryption>,
    #[cfg(feature = "encryption")]
    pub(in crate::read::metadata) row_group_ordinal: Option<i16>,
    #[cfg(feature = "encryption")]
    pub(in crate::read::metadata) row_group_index: u32,
    #[cfg(feature = "encryption")]
    pub(in crate::read::metadata) column_index: u32,
}

#[cfg(feature = "encryption")]
impl Chunk<'_> {
    /// Resolves `(row_group_ordinal, column_ordinal)` for an encrypted column chunk's AAD,
    /// enforcing Parquet's `i16` ordinal limit only when a column chunk is encrypted.
    fn aad_ordinals(&self) -> Result<(i16, i16), FooterError> {
        let row_group_ordinal = match self.row_group_ordinal {
            Some(ordinal) => ordinal,
            None => i16::try_from(self.row_group_index)
                .map_err(|_err| FooterError::Crypto(CryptoError::OrdinalOutOfRange))?,
        };
        let column_ordinal = i16::try_from(self.column_index)
            .map_err(|_err| FooterError::Crypto(CryptoError::OrdinalOutOfRange))?;
        Ok((row_group_ordinal, column_ordinal))
    }
}

/// Caller-owned targets for decoding one `SizeStatistics` and its level histograms.
#[derive(Debug)]
pub(in crate::read::metadata) struct SizeStatisticsTarget<'a> {
    pub(in crate::read::metadata) statistics: &'a mut SizeStatistics,
    pub(in crate::read::metadata) repetition_level_histograms: &'a mut Vec<u64>,
    pub(in crate::read::metadata) definition_level_histograms: &'a mut Vec<u64>,
}

/// Caller-owned targets for decoding one `GeospatialStatistics` and its geometry-type list.
#[derive(Debug)]
pub(in crate::read::metadata) struct GeospatialStatisticsTarget<'a> {
    pub(in crate::read::metadata) statistics: &'a mut GeospatialStatistics,
    pub(in crate::read::metadata) geospatial_types: &'a mut Vec<i32>,
}

/// Caller-owned targets for one `ColumnChunk` decode.
#[derive(Debug)]
pub(in crate::read::metadata) struct ChunkTargets<'a> {
    pub(in crate::read::metadata) location: Option<&'a mut Location>,
    pub(in crate::read::metadata) statistics: Option<&'a mut Statistics>,
    pub(in crate::read::metadata) page_index_locations: Option<&'a mut PageIndexLocations>,
    pub(in crate::read::metadata) bloom_filter_location:
        Option<&'a mut Option<BloomFilterLocation>>,
    pub(in crate::read::metadata) size_statistics: Option<SizeStatisticsTarget<'a>>,
    pub(in crate::read::metadata) geospatial_statistics: Option<GeospatialStatisticsTarget<'a>>,
    #[cfg(feature = "encryption")]
    pub(in crate::read::metadata) decrypted_bounds: &'a mut Vec<u8>,
    pub(in crate::read::metadata) want_data_page_encodings: bool,
}

impl ChunkTargets<'_> {
    const fn needs_column_metadata(&self) -> bool {
        self.location.is_some()
            || self.statistics.is_some()
            || self.bloom_filter_location.is_some()
            || self.size_statistics.is_some()
            || self.geospatial_statistics.is_some()
    }

    fn reset(&mut self) {
        if let Some(location) = self.location.as_deref_mut() {
            *location = Location::EMPTY;
        }
        if let Some(statistics) = self.statistics.as_deref_mut() {
            *statistics = Statistics::EMPTY;
        }
        if let Some(page_index_locations) = self.page_index_locations.as_deref_mut() {
            *page_index_locations = PageIndexLocations::EMPTY;
        }
        if let Some(bloom_filter_location) = self.bloom_filter_location.as_deref_mut() {
            *bloom_filter_location = None;
        }
        if let Some(size_statistics) = self.size_statistics.as_mut() {
            *size_statistics.statistics = SizeStatistics::EMPTY;
        }
        if let Some(geospatial_statistics) = self.geospatial_statistics.as_mut() {
            *geospatial_statistics.statistics = GeospatialStatistics::EMPTY;
        }
    }
}

/// Decodes the requested fields of one `ColumnChunk`, writing directly into `targets`
/// when present.
///
/// Unneeded inner fields of `ColumnMetaData` are skipped without decoding or allocating:
/// once every wanted inner field has been decoded, [`column_metadata_decode`] skips the
/// rest of `ColumnMetaData` structurally up to its `STOP` marker so the outer
/// `ColumnChunk` loop still sees fields in any Thrift order (`file_path`, page indexes,
/// encryption markers, duplicate fields). `want_data_page_encodings` writes into
/// `location`, so it is set only when `location` is `Some`.
pub(in crate::read::metadata) fn column_chunk_decode(
    chunk: Chunk<'_>,
    targets: ChunkTargets<'_>,
) -> Result<(), FooterError> {
    column_chunk_decode_inner(chunk, targets).map_err(|error| chunk.footer.shift_error(error))
}

fn column_chunk_decode_inner(
    chunk: Chunk<'_>,
    mut targets: ChunkTargets<'_>,
) -> Result<(), FooterError> {
    const STRUCTURE: Structure = Structure::ColumnChunk;
    debug_assert!(targets.location.is_some() || !targets.want_data_page_encodings);
    targets.reset();
    let mut offset_index_offset = None;
    let mut offset_index_length = None;
    let mut column_index_offset = None;
    let mut column_index_length = None;
    let mut reader = chunk.footer.reader_at(chunk.position);
    let mut seen = Seen::new();
    let mut cursor = FieldCursor::default();
    #[cfg(feature = "encryption")]
    let mut crypto_info = None;
    #[cfg(feature = "encryption")]
    let mut encrypted_col_meta: Option<&[u8]> = None;
    while let Some(field) = cursor.next(&mut reader)? {
        match (field.id(), field.field_type()) {
            (1, FieldType::Binary) => {
                return Err(unsupported(Unsupported::ExternalFile, reader.offset()));
            }
            (3, FieldType::Struct) => {
                seen.mark(3, &reader, |off| duplicate_field(STRUCTURE, 3, off))?;
                if targets.needs_column_metadata() {
                    column_metadata_decode(&mut reader, &mut targets)?;
                } else {
                    reader.skip_field(FieldType::Struct)?;
                }
            }
            (4, FieldType::I64) if targets.page_index_locations.is_some() => {
                seen.mark(4, &reader, |off| duplicate_field(STRUCTURE, 4, off))?;
                offset_index_offset = Some(read_u64(&mut reader, STRUCTURE, 4)?);
            }
            (5, FieldType::I32) if targets.page_index_locations.is_some() => {
                seen.mark(5, &reader, |off| duplicate_field(STRUCTURE, 5, off))?;
                offset_index_length = Some(read_positive_u32(&mut reader, STRUCTURE, 5)?);
            }
            (6, FieldType::I64) if targets.page_index_locations.is_some() => {
                seen.mark(6, &reader, |off| duplicate_field(STRUCTURE, 6, off))?;
                column_index_offset = Some(read_u64(&mut reader, STRUCTURE, 6)?);
            }
            (7, FieldType::I32) if targets.page_index_locations.is_some() => {
                seen.mark(7, &reader, |off| duplicate_field(STRUCTURE, 7, off))?;
                column_index_length = Some(read_positive_u32(&mut reader, STRUCTURE, 7)?);
            }
            // The crypto metadata of an encrypted column, or its encrypted metadata.
            #[cfg(feature = "encryption")]
            (8, FieldType::Struct) if chunk.encryption.is_some() => {
                seen.mark(8, &reader, |off| duplicate_field(STRUCTURE, 8, off))?;
                crypto_info = Some(column_crypto_metadata_decode(&mut reader)?);
            }
            #[cfg(feature = "encryption")]
            (9, FieldType::Binary) if chunk.encryption.is_some() => {
                seen.mark(9, &reader, |off| duplicate_field(STRUCTURE, 9, off))?;
                encrypted_col_meta = Some(reader.read_binary()?);
            }
            (8 | 9, _) => {
                return Err(unsupported(Unsupported::Encryption, reader.offset()));
            }
            (_, field_type) => reader.skip_field(field_type)?,
        }
    }
    #[cfg(feature = "encryption")]
    finish_encrypted_column_metadata(
        chunk,
        seen.contains(3),
        crypto_info.as_ref(),
        encrypted_col_meta,
        &mut targets,
    )?;
    #[cfg(not(feature = "encryption"))]
    seen.require(&[3], |field| missing_field(STRUCTURE, field))?;
    if let Some(location) = targets.location {
        location_check(location, chunk)?;
    }
    if let Some(page_index_locations) = targets.page_index_locations {
        page_index_locations.offset_index =
            page_index_range_resolve(offset_index_offset, offset_index_length, 4, 5, chunk)?;
        page_index_locations.column_index =
            page_index_range_resolve(column_index_offset, column_index_length, 6, 7, chunk)?;
    }
    if let Some(bloom_filter_location) = targets.bloom_filter_location {
        bloom_filter_check(*bloom_filter_location, chunk)?;
    }
    Ok(())
}

/// Returns the field-id bitmask of `ColumnMetaData` fields that `targets` requests.
const fn wanted_metadata_fields(targets: &ChunkTargets<'_>) -> u32 {
    let mut mask = 0_u32;
    if targets.location.is_some() {
        mask |= LOCATION_FIELDS;
    }
    if targets.statistics.is_some() {
        mask |= STATISTICS_FIELDS;
    }
    if targets.want_data_page_encodings {
        mask |= DATA_PAGE_ENCODINGS_FIELDS;
    }
    if targets.bloom_filter_location.is_some() {
        mask |= BLOOM_FILTER_FIELDS;
    }
    if targets.size_statistics.is_some() {
        mask |= SIZE_STATISTICS_FIELDS;
    }
    if targets.geospatial_statistics.is_some() {
        mask |= GEOSPATIAL_STATISTICS_FIELDS;
    }
    mask
}

/// Decodes the requested fields of one `ColumnMetaData`, always leaving `reader`
/// positioned immediately after the struct's `STOP` marker.
///
/// Once every wanted field has been decoded, any trailing inner fields are skipped
/// structurally via `reader.skip(ElementType::Struct)` so unrequested `statistics`,
/// `encoding_stats`, or `size_statistics` are not value-decoded, while the outer
/// `ColumnChunk` decoder remains properly framed to read all remaining outer fields.
fn column_metadata_decode(
    reader: &mut CompactReader<'_>,
    targets: &mut ChunkTargets<'_>,
) -> Result<(), FooterError> {
    const STRUCTURE: Structure = Structure::ColumnMetaData;
    let mut wanted_fields = wanted_metadata_fields(targets);
    let mut bloom_filter_offset = None;
    let mut bloom_filter_length = None;
    let mut seen = Seen::new();
    let mut cursor = FieldCursor::default();
    let mut broke_early = false;
    while let Some(field) = cursor.next(reader)? {
        match (field.id(), field.field_type()) {
            (2, FieldType::List) if let Some(location) = targets.location.as_deref_mut() => {
                seen.mark(2, reader, |off| duplicate_field(STRUCTURE, 2, off))?;
                location.encodings = encodings_decode(reader)?;
                // A chunk without dictionary encodings has no dictionary page, so stop
                // waiting for the optional `dictionary_page_offset` (field 11). (Ceiling:
                // a writer that emits a `PLAIN` dictionary page yet falls back on every
                // data page without listing a dictionary encoding would not scan field 11.)
                let has_dictionary = location.encodings.contains(Encoding::RleDictionary)
                    || location.encodings.contains(Encoding::PlainDictionary);
                if !has_dictionary {
                    wanted_fields &= !DICTIONARY_PAGE_OFFSET_FIELD;
                }
            }
            (4, FieldType::I32) if let Some(location) = targets.location.as_deref_mut() => {
                seen.mark(4, reader, |off| duplicate_field(STRUCTURE, 4, off))?;
                location.codec = read_enum(reader, STRUCTURE, 4, CompressionCodec::from_code)?;
            }
            (5, FieldType::I64) if let Some(location) = targets.location.as_deref_mut() => {
                seen.mark(5, reader, |off| duplicate_field(STRUCTURE, 5, off))?;
                location.value_count = read_u64(reader, STRUCTURE, 5)?;
            }
            (6, FieldType::I64) if let Some(location) = targets.location.as_deref_mut() => {
                seen.mark(6, reader, |off| duplicate_field(STRUCTURE, 6, off))?;
                location.uncompressed_size = read_u64(reader, STRUCTURE, 6)?;
            }
            (7, FieldType::I64) if let Some(location) = targets.location.as_deref_mut() => {
                seen.mark(7, reader, |off| duplicate_field(STRUCTURE, 7, off))?;
                location.compressed_size = read_u64(reader, STRUCTURE, 7)?;
            }
            (9, FieldType::I64) if let Some(location) = targets.location.as_deref_mut() => {
                seen.mark(9, reader, |off| duplicate_field(STRUCTURE, 9, off))?;
                location.data_page_offset = read_u64(reader, STRUCTURE, 9)?;
            }
            (11, FieldType::I64)
                if (wanted_fields & DICTIONARY_PAGE_OFFSET_FIELD) != 0
                    && let Some(location) = targets.location.as_deref_mut() =>
            {
                seen.mark(11, reader, |off| duplicate_field(STRUCTURE, 11, off))?;
                location.dictionary_page_offset = read_u64(reader, STRUCTURE, 11)?;
                location.has_dictionary_page_offset = true;
            }
            (12, FieldType::Struct) if let Some(statistics) = targets.statistics.as_deref_mut() => {
                seen.mark(12, reader, |off| duplicate_field(STRUCTURE, 12, off))?;
                statistics_decode(reader, statistics)?;
            }
            (13, FieldType::List)
                if targets.want_data_page_encodings
                    && let Some(location) = targets.location.as_deref_mut() =>
            {
                seen.mark(13, reader, |off| duplicate_field(STRUCTURE, 13, off))?;
                location.data_page_encodings = data_page_encodings_decode(reader)?;
                location.has_data_page_encodings = true;
            }
            (14, FieldType::I64) if targets.bloom_filter_location.is_some() => {
                seen.mark(14, reader, |off| duplicate_field(STRUCTURE, 14, off))?;
                bloom_filter_offset = Some(read_u64(reader, STRUCTURE, 14)?);
            }
            (15, FieldType::I32) if targets.bloom_filter_location.is_some() => {
                seen.mark(15, reader, |off| duplicate_field(STRUCTURE, 15, off))?;
                bloom_filter_length = Some(read_positive_u32(reader, STRUCTURE, 15)?);
            }
            (16, FieldType::Struct)
                if let Some(size_statistics) = targets.size_statistics.as_mut() =>
            {
                seen.mark(16, reader, |off| duplicate_field(STRUCTURE, 16, off))?;
                size_statistics_decode(reader, size_statistics)?;
            }
            (17, FieldType::Struct)
                if let Some(geospatial_statistics) = targets.geospatial_statistics.as_mut() =>
            {
                seen.mark(17, reader, |off| duplicate_field(STRUCTURE, 17, off))?;
                geospatial_statistics_decode(reader, geospatial_statistics)?;
            }
            (_, field_type) => {
                reader.skip_field(field_type)?;
                continue;
            }
        }
        if wanted_fields != 0 && seen.contains_all(wanted_fields) {
            broke_early = true;
            // Consume remaining inner fields and the STOP marker so the outer `ColumnChunk`
            // loop stays framed regardless of Thrift field order.
            reader.skip(ElementType::Struct)?;
            break;
        }
    }
    if !broke_early && targets.location.is_some() && !seen.contains_all(LOCATION_REQUIRED) {
        seen.require(&[2, 4, 5, 6, 7, 9], |field| missing_field(STRUCTURE, field))?;
    }
    if let Some(bloom_filter_location) = targets.bloom_filter_location.as_deref_mut() {
        *bloom_filter_location = bloom_filter_resolve(bloom_filter_offset, bloom_filter_length)?;
    }
    Ok(())
}

#[cold]
const fn unsupported(feature: Unsupported, offset: u32) -> FooterError {
    FooterError::Unsupported { feature, offset }
}

/// Decodes a list of `Encoding` into a set.
fn encodings_decode(reader: &mut CompactReader<'_>) -> Result<Encodings, FooterError> {
    let list_offset = reader.offset();
    let count = read_list_len(reader, ElementType::I32, Structure::ColumnMetaData, 2)?;
    let mut encodings = 0_u16;
    // Bounded: the reader checked that `count` elements fit in the input that is left.
    for _ in 0..count {
        let Some(bit) = Encodings::bit_from_code(reader.read_i32()?) else {
            return Err(invalid_value(Structure::ColumnMetaData, 2, list_offset));
        };
        encodings |= bit;
    }
    Ok(Encodings(encodings))
}

/// Decodes a list of `PageEncodingStats` into the set of encodings its data pages use.
///
/// An entry counts whatever number of pages it gives, zero included, as in arrow-rs.
/// Entries for dictionary and index pages are checked and left out.
fn data_page_encodings_decode(reader: &mut CompactReader<'_>) -> Result<Encodings, FooterError> {
    let count = read_list_len(reader, ElementType::Struct, Structure::ColumnMetaData, 13)?;
    let mut encodings = 0_u16;
    // Bounded: the reader checked that `count` structures fit in the input that is left.
    for _ in 0..count {
        encodings |= page_encoding_stats_decode(reader)?;
    }
    Ok(Encodings(encodings))
}

/// Decodes one `PageEncodingStats`. Returns its encoding's bit if it describes data
/// pages, and no bits otherwise.
fn page_encoding_stats_decode(reader: &mut CompactReader<'_>) -> Result<u16, FooterError> {
    const STRUCTURE: Structure = Structure::PageEncodingStats;
    // Field 1 is required, so this placeholder is overwritten before returning.
    let mut page_type = PageType::Data;
    let mut encoding = 0_u16;
    let mut seen = Seen::new();
    decode_struct!(
        reader,
        seen,
        |field, off| duplicate_field(STRUCTURE, field, off),
        {
            1: FieldType::I32 => {
                page_type = read_enum(reader, STRUCTURE, 1, PageType::from_code)?;
            },
            2: FieldType::I32 => {
                let value_offset = reader.offset();
                let Some(bit) = Encodings::bit_from_code(reader.read_i32()?) else {
                    return Err(invalid_value(STRUCTURE, 2, value_offset));
                };
                encoding = bit;
            },
            3: FieldType::I32 => {
                read_u32(reader, STRUCTURE, 3)?;
            },
        }
    );
    seen.require(&[1, 2, 3], |field| missing_field(STRUCTURE, field))?;
    if matches!(page_type, PageType::Data | PageType::DataV2) {
        Ok(encoding)
    } else {
        Ok(0)
    }
}

/// Checks that a chunk's bytes, as the footer places them, fall within the file.
fn location_check(location: &Location, chunk: Chunk<'_>) -> Result<(), FooterError> {
    if location.data_page_offset > chunk.file_size {
        return Err(invalid_value(Structure::ColumnMetaData, 9, chunk.position));
    }
    if location.has_dictionary_page_offset && location.dictionary_page_offset > chunk.file_size {
        return Err(invalid_value(Structure::ColumnMetaData, 11, chunk.position));
    }
    let Some(end) = location.start().checked_add(location.compressed_size) else {
        return Err(invalid_value(Structure::ColumnMetaData, 7, chunk.position));
    };
    if end > chunk.file_size {
        return Err(invalid_value(Structure::ColumnMetaData, 7, chunk.position));
    }
    if location.data_page_offset > end {
        return Err(invalid_value(Structure::ColumnMetaData, 9, chunk.position));
    }
    Ok(())
}

/// Reads an `i32` byte-length field that must be strictly positive.
fn read_positive_u32(
    reader: &mut CompactReader<'_>,
    structure: Structure,
    field: u8,
) -> Result<u32, FooterError> {
    let value_offset = reader.offset();
    let value = read_u32(reader, structure, field)?;
    if value == 0 {
        return Err(invalid_value(structure, field, value_offset));
    }
    Ok(value)
}

/// Checks that `[range_offset, range_offset + range_size)` (or `range_offset` alone when
/// `range_size` is `None`) falls within `chunk.file_size`.
fn check_file_range(
    range_offset: u64,
    range_size: Option<u32>,
    structure: Structure,
    offset_field: u8,
    size_field: u8,
    chunk: Chunk<'_>,
) -> Result<(), FooterError> {
    if range_offset >= chunk.file_size {
        return Err(invalid_value(structure, offset_field, chunk.position));
    }
    if let Some(size) = range_size {
        let Some(end) = range_offset.checked_add(u64::from(size)) else {
            return Err(invalid_value(structure, size_field, chunk.position));
        };
        if end > chunk.file_size {
            return Err(invalid_value(structure, size_field, chunk.position));
        }
    }
    Ok(())
}

/// Pairs an optional page-index offset and length and checks that the range fits in the file.
fn page_index_range_resolve(
    range_offset: Option<u64>,
    range_size: Option<u32>,
    offset_field: u8,
    size_field: u8,
    chunk: Chunk<'_>,
) -> Result<Option<ByteRange>, FooterError> {
    match (range_offset, range_size) {
        (None, None) => Ok(None),
        (Some(_), None) => Err(missing_field(Structure::ColumnChunk, size_field)),
        (None, Some(_)) => Err(missing_field(Structure::ColumnChunk, offset_field)),
        (Some(range_offset), Some(range_size)) => {
            check_file_range(
                range_offset,
                Some(range_size),
                Structure::ColumnChunk,
                offset_field,
                size_field,
                chunk,
            )?;
            Ok(Some(ByteRange {
                offset: range_offset,
                size: range_size,
            }))
        }
    }
}

/// Pairs an optional Bloom filter offset with its optional length (Parquet >= 2.10).
fn bloom_filter_resolve(
    bloom_filter_offset: Option<u64>,
    bloom_filter_length: Option<u32>,
) -> Result<Option<BloomFilterLocation>, FooterError> {
    match (bloom_filter_offset, bloom_filter_length) {
        (None, None) => Ok(None),
        (None, Some(_)) => Err(missing_field(Structure::ColumnMetaData, 14)),
        (Some(offset), size) => Ok(Some(BloomFilterLocation { offset, size })),
    }
}

/// Checks that a Bloom filter location, when present, falls within the file.
fn bloom_filter_check(
    location: Option<BloomFilterLocation>,
    chunk: Chunk<'_>,
) -> Result<(), FooterError> {
    let Some(location) = location else {
        return Ok(());
    };
    check_file_range(
        location.offset,
        location.size,
        Structure::ColumnMetaData,
        14,
        15,
        chunk,
    )
}

/// Decodes a `SizeStatistics` structure, appending any level histograms into the target
/// slabs.
fn size_statistics_decode(
    reader: &mut CompactReader<'_>,
    target: &mut SizeStatisticsTarget<'_>,
) -> Result<(), FooterError> {
    const STRUCTURE: Structure = Structure::SizeStatistics;
    let mut seen = Seen::new();
    decode_struct!(
        reader,
        seen,
        |field, off| duplicate_field(STRUCTURE, field, off),
        {
            1: FieldType::I64 => {
                target.statistics.unencoded_byte_array_data_bytes =
                    read_u64(reader, STRUCTURE, 1)?;
                target.statistics.flags |= SizeStatistics::HAS_UNENCODED_BYTE_ARRAY_DATA_BYTES;
            },
            2: FieldType::List => {
                target.statistics.repetition_level_histogram = decode_slab_list(
                    reader,
                    ElementType::I64,
                    STRUCTURE,
                    2,
                    target.repetition_level_histograms,
                    |r| read_u64(r, STRUCTURE, 2),
                )?;
                target.statistics.flags |= SizeStatistics::HAS_REPETITION_LEVEL_HISTOGRAM;
            },
            3: FieldType::List => {
                target.statistics.definition_level_histogram = decode_slab_list(
                    reader,
                    ElementType::I64,
                    STRUCTURE,
                    3,
                    target.definition_level_histograms,
                    |r| read_u64(r, STRUCTURE, 3),
                )?;
                target.statistics.flags |= SizeStatistics::HAS_DEFINITION_LEVEL_HISTOGRAM;
            },
        }
    );
    Ok(())
}

/// Decodes a Thrift list of elements into `slab`, returning the recorded [`SlabSpan`].
fn decode_slab_list<T>(
    reader: &mut CompactReader<'_>,
    element_type: ElementType,
    structure: Structure,
    field: u8,
    slab: &mut Vec<T>,
    mut read_item: impl FnMut(&mut CompactReader<'_>) -> Result<T, FooterError>,
) -> Result<SlabSpan, FooterError> {
    let list_offset = reader.offset();
    let count = read_list_len(reader, element_type, structure, field)?;
    let Ok(start) = u32::try_from(slab.len()) else {
        return Err(invalid_value(structure, field, list_offset));
    };
    if start.checked_add(count).is_none() {
        return Err(invalid_value(structure, field, list_offset));
    }
    slab.reserve(count as usize);
    // Bounded: `read_list_len` checked that `count` elements fit in the input that is left.
    for _ in 0..count {
        slab.push(read_item(reader)?);
    }
    Ok(SlabSpan { start, count })
}

/// Decodes a `GeospatialStatistics` structure, appending any geometry type codes into
/// the target slab.
fn geospatial_statistics_decode(
    reader: &mut CompactReader<'_>,
    target: &mut GeospatialStatisticsTarget<'_>,
) -> Result<(), FooterError> {
    const STRUCTURE: Structure = Structure::GeospatialStatistics;
    let mut seen = Seen::new();
    decode_struct!(
        reader,
        seen,
        |field, off| duplicate_field(STRUCTURE, field, off),
        {
            1: FieldType::Struct => {
                target.statistics.bbox = Some(bounding_box_decode(reader)?);
            },
            2: FieldType::List => {
                target.statistics.geospatial_types = decode_slab_list(
                    reader,
                    ElementType::I32,
                    STRUCTURE,
                    2,
                    target.geospatial_types,
                    |r| Ok(r.read_i32()?),
                )?;
            },
        }
    );
    Ok(())
}

/// Decodes a `BoundingBox` structure.
fn bounding_box_decode(reader: &mut CompactReader<'_>) -> Result<BoundingBox, FooterError> {
    const STRUCTURE: Structure = Structure::BoundingBox;
    let mut xmin = 0.0_f64;
    let mut xmax = 0.0_f64;
    let mut ymin = 0.0_f64;
    let mut ymax = 0.0_f64;
    let mut zmin = None;
    let mut zmax = None;
    let mut mmin = None;
    let mut mmax = None;
    let mut seen = Seen::new();
    decode_struct!(
        reader,
        seen,
        |field, off| duplicate_field(STRUCTURE, field, off),
        {
            1: FieldType::Double => xmin = reader.read_double()?,
            2: FieldType::Double => xmax = reader.read_double()?,
            3: FieldType::Double => ymin = reader.read_double()?,
            4: FieldType::Double => ymax = reader.read_double()?,
            5: FieldType::Double => zmin = Some(reader.read_double()?),
            6: FieldType::Double => zmax = Some(reader.read_double()?),
            7: FieldType::Double => mmin = Some(reader.read_double()?),
            8: FieldType::Double => mmax = Some(reader.read_double()?),
        }
    );
    seen.require(&[1, 2, 3, 4], |field| missing_field(STRUCTURE, field))?;
    Ok(BoundingBox {
        xmin,
        xmax,
        ymin,
        ymax,
        z: zmin.zip(zmax),
        m: mmin.zip(mmax),
    })
}

/// Decodes a column chunk's `Statistics`.
fn statistics_decode(
    reader: &mut CompactReader<'_>,
    statistics: &mut Statistics,
) -> Result<(), FooterError> {
    const STRUCTURE: Structure = Structure::Statistics;
    // The older bounds are used only when the chunk has neither of the newer ones.
    let mut min_deprecated = Bytes::default();
    let mut max_deprecated = Bytes::default();
    let mut flags = 0_u16;
    let mut seen = Seen::new();
    decode_struct!(
        reader,
        seen,
        |field, off| duplicate_field(STRUCTURE, field, off),
        {
            1: FieldType::Binary => max_deprecated = bytes_locate(reader)?,
            2: FieldType::Binary => min_deprecated = bytes_locate(reader)?,
            3: FieldType::I64 => {
                statistics.null_count = read_u64(reader, STRUCTURE, 3)?;
                flags |= Statistics::HAS_NULL_COUNT;
            },
            4: FieldType::I64 => {
                statistics.distinct_count = read_u64(reader, STRUCTURE, 4)?;
                flags |= Statistics::HAS_DISTINCT_COUNT;
            },
            5: FieldType::Binary => {
                statistics.max = bytes_locate(reader)?;
                flags |= Statistics::HAS_MAX;
            },
            6: FieldType::Binary => {
                statistics.min = bytes_locate(reader)?;
                flags |= Statistics::HAS_MIN;
            },
            7: FieldType::Bool(is_exact) => {
                flags |= Statistics::HAS_MAX_EXACT;
                flags |= if is_exact { Statistics::MAX_EXACT } else { 0 };
            },
            8: FieldType::Bool(is_exact) => {
                flags |= Statistics::HAS_MIN_EXACT;
                flags |= if is_exact { Statistics::MIN_EXACT } else { 0 };
            },
            9: FieldType::I64 => {
                statistics.nan_count = read_u64(reader, STRUCTURE, 9)?;
                flags |= Statistics::HAS_NAN_COUNT;
            },
        }
    );
    if flags & (Statistics::HAS_MIN | Statistics::HAS_MAX) == 0 {
        if seen.contains(2) {
            statistics.min = min_deprecated;
            flags |= Statistics::HAS_MIN | Statistics::BOUNDS_DEPRECATED;
        }
        if seen.contains(1) {
            statistics.max = max_deprecated;
            flags |= Statistics::HAS_MAX | Statistics::BOUNDS_DEPRECATED;
        }
    }
    statistics.flags = flags;
    Ok(())
}

/// Validates AAD ordinals for encrypted column chunks and decrypts
/// `encrypted_column_metadata` (field 9) when inline `meta_data` (field 3) is absent.
#[cfg(feature = "encryption")]
fn finish_encrypted_column_metadata(
    chunk: Chunk<'_>,
    has_inline_metadata: bool,
    crypto_info: Option<&crate::read::metadata::crypto::ColumnCryptoKeyInfo>,
    encrypted_col_meta: Option<&[u8]>,
    targets: &mut ChunkTargets<'_>,
) -> Result<(), FooterError> {
    let aad_ordinals = if crypto_info.is_some() || encrypted_col_meta.is_some() {
        Some(chunk.aad_ordinals()?)
    } else {
        None
    };
    if has_inline_metadata {
        return Ok(());
    }
    if let (Some(file_enc), Some(key_info), Some(enc_bytes), Some((rg_ord, col_ord))) = (
        chunk.encryption,
        crypto_info,
        encrypted_col_meta,
        aad_ordinals,
    ) {
        if targets.needs_column_metadata() {
            decrypt_column_metadata(
                chunk.position,
                file_enc,
                key_info,
                enc_bytes,
                rg_ord,
                col_ord,
                targets,
            )?;
        }
        Ok(())
    } else {
        Err(missing_field(Structure::ColumnChunk, 3))
    }
}

/// Decrypts `ColumnChunk.encrypted_column_metadata` (field 9) and decodes the inner
/// `ColumnMetaData` into `targets`, relocating any `min`/`max` bounds into `decrypted_bounds`.
#[cfg(feature = "encryption")]
fn decrypt_column_metadata(
    chunk_position: u32,
    file_enc: &FileEncryption,
    key_info: &crate::read::metadata::crypto::ColumnCryptoKeyInfo,
    enc_bytes: &[u8],
    row_group_ordinal: i16,
    column_ordinal: i16,
    targets: &mut ChunkTargets<'_>,
) -> Result<(), FooterError> {
    let key = file_enc.resolve_column_key(key_info)?;
    let mut aad = Vec::new();
    file_enc.file_aad().write_column_module_aad(
        ModuleType::ColumnMetaData,
        row_group_ordinal,
        column_ordinal,
        &mut aad,
    );
    let mut decrypted = Vec::new();
    let consumed = decrypt_gcm_framed(&key, &aad, enc_bytes, &mut decrypted)?;
    if consumed != enc_bytes.len() {
        return Err(FooterError::Crypto(CryptoError::FrameLengthMismatch));
    }
    let mut dec_reader = CompactReader::new(&decrypted, 0);
    column_metadata_decode(&mut dec_reader, targets)?;
    if let Some(statistics) = targets.statistics.as_deref_mut() {
        relocate_decrypted_bounds(
            statistics,
            &decrypted,
            targets.decrypted_bounds,
            chunk_position,
        )?;
    }
    Ok(())
}

/// Resolves a [`ColumnDecryptor`] for one `ColumnChunk` if it carries `crypto_metadata`
/// (field 8), returning `Ok(None)` for plaintext columns.
#[cfg(feature = "encryption")]
pub(in crate::read::metadata) fn column_chunk_decryptor(
    chunk: Chunk<'_>,
) -> Result<Option<ColumnDecryptor>, FooterError> {
    let Some(file_enc) = chunk.encryption else {
        return Ok(None);
    };
    column_chunk_decryptor_inner(chunk, file_enc).map_err(|error| chunk.footer.shift_error(error))
}

#[cfg(feature = "encryption")]
fn column_chunk_decryptor_inner(
    chunk: Chunk<'_>,
    file_enc: &FileEncryption,
) -> Result<Option<ColumnDecryptor>, FooterError> {
    const STRUCTURE: Structure = Structure::ColumnChunk;
    let mut reader = chunk.footer.reader_at(chunk.position);
    let mut seen = Seen::new();
    let mut cursor = FieldCursor::default();
    while let Some(field) = cursor.next(&mut reader)? {
        match (field.id(), field.field_type()) {
            (8, FieldType::Struct) => {
                seen.mark(8, &reader, |off| duplicate_field(STRUCTURE, 8, off))?;
                let key_info = column_crypto_metadata_decode(&mut reader)?;
                let (row_group_ordinal, column_ordinal) = chunk.aad_ordinals()?;
                let key = file_enc.resolve_column_key(&key_info)?;
                return Ok(Some(ColumnDecryptor::new(
                    key,
                    file_enc.cipher_mode(),
                    file_enc.file_aad().clone(),
                    row_group_ordinal,
                    column_ordinal,
                )));
            }
            (_, field_type) => reader.skip_field(field_type)?,
        }
    }
    Ok(None)
}

/// Verifies that appending `append_size` bytes to a slab of length `slab_len` keeps both
/// the starting offset and ending offset within `u32` (matching `Bytes { offset, size }`).
#[cfg(feature = "encryption")]
fn check_slab_append(
    slab_len: usize,
    append_size: u32,
    field: u8,
    offset: u32,
) -> Result<(u32, u32), FooterError> {
    let Ok(start) = u32::try_from(slab_len) else {
        return Err(invalid_value(Structure::Statistics, field, offset));
    };
    let Some(end) = start.checked_add(append_size) else {
        return Err(invalid_value(Structure::Statistics, field, offset));
    };
    Ok((start, end))
}

/// Copies any `min` / `max` byte slices decoded from a temporary decrypted
/// `ColumnMetaData` buffer into `slab` and marks `statistics` with `BOUNDS_IN_FACTS`.
#[cfg(feature = "encryption")]
fn relocate_decrypted_bounds(
    statistics: &mut Statistics,
    decrypted: &[u8],
    slab: &mut Vec<u8>,
    chunk_position: u32,
) -> Result<(), FooterError> {
    let has_min = statistics.has(Statistics::HAS_MIN);
    let has_max = statistics.has(Statistics::HAS_MAX);
    if !has_min && !has_max {
        return Ok(());
    }
    let (min_field, max_field) = if statistics.has(Statistics::BOUNDS_DEPRECATED) {
        (2, 1)
    } else {
        (6, 5)
    };
    let mut next_len = slab.len();
    let min_slab_start = if has_min {
        let (start, end) =
            check_slab_append(next_len, statistics.min.size, min_field, chunk_position)?;
        next_len = end as usize;
        Some(start)
    } else {
        None
    };
    let max_slab_start = if has_max {
        let (start, _end) =
            check_slab_append(next_len, statistics.max.size, max_field, chunk_position)?;
        Some(start)
    } else {
        None
    };
    if let Some(slab_start) = min_slab_start {
        let start = statistics.min.offset as usize;
        let end = start + statistics.min.size as usize;
        slab.extend_from_slice(&decrypted[start..end]);
        statistics.min.offset = slab_start;
    }
    if let Some(slab_start) = max_slab_start {
        let start = statistics.max.offset as usize;
        let end = start + statistics.max.size as usize;
        slab.extend_from_slice(&decrypted[start..end]);
        statistics.max.offset = slab_start;
    }
    statistics.flags |= Statistics::BOUNDS_IN_FACTS;
    Ok(())
}

/// Reads a binary field and returns where its bytes are in the footer.
fn bytes_locate(reader: &mut CompactReader<'_>) -> Result<Bytes, FooterError> {
    let size = reader.read_binary()?.len();
    let end = reader.position();
    debug_assert!(end >= size);
    Ok(Bytes {
        offset: footer_u32(end - size),
        size: footer_u32(size),
    })
}

#[cfg(test)]
#[cfg(feature = "encryption")]
mod tests {
    use super::{check_slab_append, relocate_decrypted_bounds};
    use crate::errors::{FooterError, Structure};
    use crate::read::metadata::types::{Bytes, Statistics};

    #[test]
    fn check_slab_append_rejects_u32_overflow() {
        let max_u32 = u32::MAX as usize;
        assert_eq!(check_slab_append(0, 16, 6, 42), Ok((0, 16)));
        assert_eq!(
            check_slab_append(max_u32 - 3, 3, 6, 42),
            Ok((u32::MAX - 3, u32::MAX))
        );
        assert_eq!(
            check_slab_append(max_u32, 0, 6, 42),
            Ok((u32::MAX, u32::MAX))
        );
        assert_eq!(
            check_slab_append(max_u32 - 3, 4, 6, 42),
            Err(FooterError::InvalidValue {
                structure: Structure::Statistics,
                field: 6,
                offset: 42,
            })
        );
        assert_eq!(
            check_slab_append(max_u32, 1, 5, 99),
            Err(FooterError::InvalidValue {
                structure: Structure::Statistics,
                field: 5,
                offset: 99,
            })
        );
        if let Some(past_max) = max_u32.checked_add(1) {
            assert_eq!(
                check_slab_append(past_max, 0, 6, 7),
                Err(FooterError::InvalidValue {
                    structure: Structure::Statistics,
                    field: 6,
                    offset: 7,
                })
            );
        }
    }

    #[test]
    fn relocate_decrypted_bounds_copies_min_and_max_into_slab() {
        let decrypted = b"xxmin_valyyymax_valzz";
        let mut stats = Statistics {
            min: Bytes { offset: 2, size: 7 },
            max: Bytes {
                offset: 12,
                size: 7,
            },
            flags: Statistics::HAS_MIN | Statistics::HAS_MAX,
            ..Statistics::EMPTY
        };
        let mut slab = b"prefix".to_vec();
        relocate_decrypted_bounds(&mut stats, decrypted, &mut slab, 10).unwrap();
        assert!(stats.has(Statistics::BOUNDS_IN_FACTS));
        assert_eq!(stats.min, Bytes { offset: 6, size: 7 });
        assert_eq!(
            stats.max,
            Bytes {
                offset: 13,
                size: 7,
            }
        );
        assert_eq!(&slab, b"prefixmin_valmax_val");
    }
}
