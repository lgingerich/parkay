//! Decoding one `ColumnChunk` and its `ColumnMetaData`: the fields an extraction asks
//! for, and nothing else.

use super::statistics::statistics_decode;
use crate::errors::{FooterError, FooterUnsupported as Unsupported, Structure};
use crate::metadata::types::{Location, Statistics};
use crate::metadata::utils::{Seen, invalid_value, offset, read_enum, read_u32, read_u64};
use crate::thrift::{CompactReader, ElementType, FieldCursor, FieldType, decode_struct};
use crate::types::{CompressionCodec, ENCODINGS_ALL, Encoding, Encodings};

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

/// The `PageType` values of data pages in `parquet.thrift`: `DATA_PAGE` and
/// `DATA_PAGE_V2`. The other two, an index page and a dictionary page, are 1 and 2.
const PAGE_TYPE_DATA: i32 = 0;
const PAGE_TYPE_DATA_V2: i32 = 3;
const PAGE_TYPE_MAX: i32 = 3;

/// One column chunk to decode: the footer, where the chunk starts in it, and the size of
/// the file its offsets must fall within.
#[derive(Debug, Clone, Copy)]
pub(in crate::metadata) struct Chunk<'a> {
    pub(in crate::metadata) footer: &'a [u8],
    pub(in crate::metadata) position: u32,
    pub(in crate::metadata) file_size: u64,
}

/// Decodes the requested fields of one `ColumnChunk`, writing directly into `location`
/// and `statistics` when present.
///
/// Decoding stops as soon as every wanted field is in hand, so what follows in the chunk
/// is not read and not checked. `want_data_page_encodings` writes into `location`, so it
/// is set only when `location` is `Some`.
pub(in crate::metadata) fn column_chunk_decode(
    chunk: Chunk<'_>,
    mut location: Option<&mut Location>,
    mut statistics: Option<&mut Statistics>,
    want_data_page_encodings: bool,
) -> Result<(), FooterError> {
    const STRUCTURE: Structure = Structure::ColumnChunk;
    debug_assert!(location.is_some() || !want_data_page_encodings);
    if let Some(location) = location.as_deref_mut() {
        *location = Location::EMPTY;
    }
    if let Some(statistics) = statistics.as_deref_mut() {
        *statistics = Statistics::EMPTY;
    }
    let mut reader = CompactReader::new(chunk.footer, chunk.position as usize);
    let mut seen = Seen::new(STRUCTURE);
    let mut cursor = FieldCursor::default();
    while let Some(field) = cursor.next(&mut reader)? {
        match (field.id(), field.field_type()) {
            (1, FieldType::Binary) => {
                return Err(unsupported(Unsupported::ExternalFile, offset(&reader)));
            }
            (3, FieldType::Struct) => {
                seen.mark(3, &reader)?;
                if column_metadata_decode(
                    &mut reader,
                    location.as_deref_mut(),
                    statistics.as_deref_mut(),
                    want_data_page_encodings,
                )? {
                    break;
                }
            }
            // The crypto metadata of an encrypted column, or its encrypted metadata.
            (8 | 9, _) => {
                return Err(unsupported(Unsupported::Encryption, offset(&reader)));
            }
            (_, field_type) => reader.skip_field(field_type)?,
        }
    }
    seen.require(&[3])?;
    if let Some(location) = location {
        location_check(location, chunk)?;
    }
    Ok(())
}

/// Decodes the requested fields of one `ColumnMetaData`.
///
/// Returns whether every wanted field was found before the end of the structure, in
/// which case the reader is left part of the way through it.
fn column_metadata_decode(
    reader: &mut CompactReader<'_>,
    mut location: Option<&mut Location>,
    mut statistics: Option<&mut Statistics>,
    want_data_page_encodings: bool,
) -> Result<bool, FooterError> {
    const STRUCTURE: Structure = Structure::ColumnMetaData;
    let mut wanted_fields = (if location.is_some() {
        LOCATION_FIELDS
    } else {
        0
    }) | (if statistics.is_some() {
        STATISTICS_FIELDS
    } else {
        0
    }) | (if want_data_page_encodings {
        DATA_PAGE_ENCODINGS_FIELDS
    } else {
        0
    });
    let mut seen = Seen::new(STRUCTURE);
    let mut cursor = FieldCursor::default();
    while let Some(field) = cursor.next(reader)? {
        match (field.id(), field.field_type()) {
            (2, FieldType::List) if let Some(location) = location.as_deref_mut() => {
                seen.mark(2, reader)?;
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
            (4, FieldType::I32) if let Some(location) = location.as_deref_mut() => {
                seen.mark(4, reader)?;
                location.codec = read_enum(reader, STRUCTURE, 4, CompressionCodec::from_code)?;
            }
            (5, FieldType::I64) if let Some(location) = location.as_deref_mut() => {
                seen.mark(5, reader)?;
                location.value_count = read_u64(reader, STRUCTURE, 5)?;
            }
            (6, FieldType::I64) if let Some(location) = location.as_deref_mut() => {
                seen.mark(6, reader)?;
                location.uncompressed_size = read_u64(reader, STRUCTURE, 6)?;
            }
            (7, FieldType::I64) if let Some(location) = location.as_deref_mut() => {
                seen.mark(7, reader)?;
                location.compressed_size = read_u64(reader, STRUCTURE, 7)?;
            }
            (9, FieldType::I64) if let Some(location) = location.as_deref_mut() => {
                seen.mark(9, reader)?;
                location.data_page_offset = read_u64(reader, STRUCTURE, 9)?;
            }
            (11, FieldType::I64) if let Some(location) = location.as_deref_mut() => {
                seen.mark(11, reader)?;
                location.dictionary_page_offset = read_u64(reader, STRUCTURE, 11)?;
                location.has_dictionary_page_offset = true;
            }
            (12, FieldType::Struct) if let Some(statistics) = statistics.as_deref_mut() => {
                seen.mark(12, reader)?;
                statistics_decode(reader, statistics)?;
            }
            (13, FieldType::List)
                if want_data_page_encodings && let Some(location) = location.as_deref_mut() =>
            {
                seen.mark(13, reader)?;
                location.data_page_encodings = data_page_encodings_decode(reader)?;
                location.has_data_page_encodings = true;
            }
            (_, field_type) => {
                reader.skip_field(field_type)?;
                continue;
            }
        }
        if wanted_fields != 0 && seen.contains_all(wanted_fields) {
            return Ok(true);
        }
    }
    if location.is_some() && !seen.contains_all(LOCATION_REQUIRED) {
        seen.require(&[2, 4, 5, 6, 7, 9])?;
    }
    Ok(false)
}

#[cold]
const fn unsupported(feature: Unsupported, offset: u32) -> FooterError {
    FooterError::Unsupported { feature, offset }
}

/// Decodes a list of `Encoding` into a set.
fn encodings_decode(reader: &mut CompactReader<'_>) -> Result<Encodings, FooterError> {
    let list_offset = offset(reader);
    let header = reader.read_list_header()?;
    if header.size() > 0 && header.element_type() != ElementType::I32 {
        return Err(invalid_value(Structure::ColumnMetaData, 2, list_offset));
    }
    let mut encodings = 0_u16;
    // Bounded: the reader checked that `size` elements fit in the input that is left.
    for _ in 0..header.size() {
        let code = reader.read_i32()?.cast_unsigned();
        let bit = 1_u16.checked_shl(code).unwrap_or(0);
        if bit & ENCODINGS_ALL == 0 {
            return Err(invalid_value(Structure::ColumnMetaData, 2, list_offset));
        }
        encodings |= bit;
    }
    Ok(Encodings(encodings))
}

/// Decodes a list of `PageEncodingStats` into the set of encodings its data pages use.
///
/// An entry counts whatever number of pages it gives, zero included, as in arrow-rs.
/// Entries for dictionary and index pages are checked and left out.
fn data_page_encodings_decode(reader: &mut CompactReader<'_>) -> Result<Encodings, FooterError> {
    let list_offset = offset(reader);
    let header = reader.read_list_header()?;
    if header.size() > 0 && header.element_type() != ElementType::Struct {
        return Err(invalid_value(Structure::ColumnMetaData, 13, list_offset));
    }
    let mut encodings = 0_u16;
    // Bounded: the reader checked that `size` structures fit in the input that is left.
    for _ in 0..header.size() {
        encodings |= page_encoding_stats_decode(reader)?;
    }
    Ok(Encodings(encodings))
}

/// Decodes one `PageEncodingStats`. Returns its encoding's bit if it describes data
/// pages, and no bits otherwise.
fn page_encoding_stats_decode(reader: &mut CompactReader<'_>) -> Result<u16, FooterError> {
    const STRUCTURE: Structure = Structure::PageEncodingStats;
    let mut page_type = 0_i32;
    let mut encoding = 0_u16;
    let mut seen = Seen::new(STRUCTURE);
    decode_struct!(reader, seen, {
        1: FieldType::I32 => {
            let value_offset = offset(reader);
            page_type = reader.read_i32()?;
            if !(0..=PAGE_TYPE_MAX).contains(&page_type) {
                return Err(invalid_value(STRUCTURE, 1, value_offset));
            }
        },
        2: FieldType::I32 => {
            let value_offset = offset(reader);
            let code = reader.read_i32()?.cast_unsigned();
            encoding = 1_u16.checked_shl(code).unwrap_or(0) & ENCODINGS_ALL;
            if encoding == 0 {
                return Err(invalid_value(STRUCTURE, 2, value_offset));
            }
        },
        3: FieldType::I32 => {
            read_u32(reader, STRUCTURE, 3)?;
        },
    });
    seen.require(&[1, 2, 3])?;
    if page_type == PAGE_TYPE_DATA || page_type == PAGE_TYPE_DATA_V2 {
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
    let Some(end) = location.start().checked_add(location.compressed_size) else {
        return Err(invalid_value(Structure::ColumnMetaData, 7, chunk.position));
    };
    if end > chunk.file_size {
        return Err(invalid_value(Structure::ColumnMetaData, 7, chunk.position));
    }
    Ok(())
}
