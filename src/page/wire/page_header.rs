//! Decoding one `PageHeader` and the header of its page type.

use crate::metadata::Encoding;
use crate::page::errors::{PageError, PageStructure};
use crate::page::header::{DataPage, DataPageV2, DictionaryPage, PageHeader, PageKind};
use crate::thrift::{CompactReader, FieldCursor, FieldType};

/// The `PageType` values of `parquet.thrift`.
const PAGE_TYPE_DATA: i32 = 0;
const PAGE_TYPE_INDEX: i32 = 1;
const PAGE_TYPE_DICTIONARY: i32 = 2;
const PAGE_TYPE_DATA_V2: i32 = 3;

/// The highest field id [`Seen`] can record. Every page header structure has fewer
/// fields than this.
const FIELD_ID_MAX: u8 = 15;

/// Records which fields of one structure have been decoded, so that a repeated field
/// and a missing required field can both be reported.
// Note: the footer decoders have the same thing in `metadata/utils.rs`, tied to their
// error type. The two are kept apart so that the footer's hot loops are not made
// generic over an error; if a third decoder needs one, give all three a shared core.
#[derive(Debug, Clone, Copy)]
struct Seen {
    fields: u16,
    structure: PageStructure,
}

impl Seen {
    const fn new(structure: PageStructure) -> Self {
        Self {
            fields: 0,
            structure,
        }
    }

    /// Records that `field` is being decoded. A field id that appears twice in one
    /// structure is an error, as in the footer.
    fn mark(&mut self, field: u8, reader: &CompactReader<'_>) -> Result<(), PageError> {
        debug_assert!(field >= 1);
        debug_assert!(field <= FIELD_ID_MAX);
        let bit = 1_u16 << field;
        if self.fields & bit != 0 {
            return Err(PageError::DuplicateField {
                structure: self.structure,
                field,
                offset: offset(reader),
            });
        }
        self.fields |= bit;
        Ok(())
    }

    const fn contains(self, field: u8) -> bool {
        debug_assert!(field <= FIELD_ID_MAX);
        self.fields & (1 << field) != 0
    }

    /// Reports the first of `fields` that was not decoded.
    fn require(self, fields: &[u8]) -> Result<(), PageError> {
        for &field in fields {
            if !self.contains(field) {
                return Err(PageError::MissingField {
                    structure: self.structure,
                    field,
                });
            }
        }
        Ok(())
    }
}

/// The reader's position as an offset for an error. A page header is far shorter than
/// 4 GiB: its sizes are 32-bit, and the chunk it lies in was checked against the file.
fn offset(reader: &CompactReader<'_>) -> u32 {
    u32::try_from(reader.position()).unwrap_or(u32::MAX)
}

/// Reads an `i32` field that holds a size or a count, which cannot be negative.
fn read_u32(
    reader: &mut CompactReader<'_>,
    structure: PageStructure,
    field: u8,
) -> Result<u32, PageError> {
    let offset = offset(reader);
    let value = reader.read_i32()?;
    let Ok(value) = u32::try_from(value) else {
        return Err(PageError::InvalidValue {
            structure,
            field,
            offset,
        });
    };
    Ok(value)
}

/// Reads an `i32` field that holds an `Encoding`.
fn read_encoding(
    reader: &mut CompactReader<'_>,
    structure: PageStructure,
    field: u8,
) -> Result<Encoding, PageError> {
    let offset = offset(reader);
    let code = reader.read_i32()?;
    let Some(encoding) = Encoding::from_code(code) else {
        return Err(PageError::InvalidValue {
            structure,
            field,
            offset,
        });
    };
    Ok(encoding)
}

/// Decodes the page header at the start of `input`.
///
/// Returns the header and the number of bytes it takes, which is where the page's own
/// bytes begin. A header that `input` ends inside fails with the Thrift error for an
/// unexpected end of input; the caller decides whether more bytes exist.
///
/// # Errors
///
/// Returns a [`PageError`] if the input is not a valid Thrift `PageHeader`, repeats or
/// omits a required field, holds a negative size/count or unrecognized enum value, or
/// lacks the type-specific header for its page type.
pub fn page_header_decode(input: &[u8]) -> Result<(PageHeader, u32), PageError> {
    const STRUCTURE: PageStructure = PageStructure::PageHeader;
    let mut reader = CompactReader::new(input, 0);
    let mut seen = Seen::new(STRUCTURE);
    let mut cursor = FieldCursor::default();
    let mut page_type = 0_i32;
    let mut uncompressed_size = 0_u32;
    let mut compressed_size = 0_u32;
    let mut crc = None;
    let mut data = None;
    let mut data_v2 = None;
    let mut dictionary = None;
    while let Some(field) = cursor.next(&mut reader)? {
        match (field.id(), field.field_type()) {
            (1, FieldType::I32) => {
                seen.mark(1, &reader)?;
                let value_offset = offset(&reader);
                page_type = reader.read_i32()?;
                if !(PAGE_TYPE_DATA..=PAGE_TYPE_DATA_V2).contains(&page_type) {
                    return Err(PageError::InvalidValue {
                        structure: STRUCTURE,
                        field: 1,
                        offset: value_offset,
                    });
                }
            }
            (2, FieldType::I32) => {
                seen.mark(2, &reader)?;
                uncompressed_size = read_u32(&mut reader, STRUCTURE, 2)?;
            }
            (3, FieldType::I32) => {
                seen.mark(3, &reader)?;
                compressed_size = read_u32(&mut reader, STRUCTURE, 3)?;
            }
            (4, FieldType::I32) => {
                seen.mark(4, &reader)?;
                // The checksum is an unsigned value stored in a signed field.
                crc = Some(reader.read_i32()?.cast_unsigned());
            }
            (5, FieldType::Struct) => {
                seen.mark(5, &reader)?;
                data = Some(data_page_decode(&mut reader)?);
            }
            (7, FieldType::Struct) => {
                seen.mark(7, &reader)?;
                dictionary = Some(dictionary_page_decode(&mut reader)?);
            }
            (8, FieldType::Struct) => {
                seen.mark(8, &reader)?;
                data_v2 = Some(data_page_v2_decode(&mut reader)?);
            }
            (_, field_type) => reader.skip_field(field_type)?,
        }
    }
    seen.require(&[1, 2, 3])?;
    let kind = match page_type {
        PAGE_TYPE_DATA => data
            .map(PageKind::Data)
            .ok_or(PageStructure::DataPageHeader),
        PAGE_TYPE_DATA_V2 => data_v2
            .map(PageKind::DataV2)
            .ok_or(PageStructure::DataPageHeaderV2),
        PAGE_TYPE_DICTIONARY => dictionary
            .map(PageKind::Dictionary)
            .ok_or(PageStructure::DictionaryPageHeader),
        PAGE_TYPE_INDEX => Ok(PageKind::Index),
        _ => unreachable!("the page type was checked when it was read"),
    };
    let kind = kind.map_err(|structure| PageError::MissingTypeHeader { structure })?;
    let header = PageHeader {
        compressed_size,
        uncompressed_size,
        crc,
        kind,
    };
    Ok((header, offset(&reader)))
}

/// Decodes one `DataPageHeader`. Its statistics are passed over.
fn data_page_decode(reader: &mut CompactReader<'_>) -> Result<DataPage, PageError> {
    const STRUCTURE: PageStructure = PageStructure::DataPageHeader;
    let mut seen = Seen::new(STRUCTURE);
    let mut cursor = FieldCursor::default();
    let mut page = DataPage {
        value_count: 0,
        encoding: Encoding::Plain,
        definition_level_encoding: Encoding::Rle,
        repetition_level_encoding: Encoding::Rle,
    };
    while let Some(field) = cursor.next(reader)? {
        match (field.id(), field.field_type()) {
            (1, FieldType::I32) => {
                seen.mark(1, reader)?;
                page.value_count = read_u32(reader, STRUCTURE, 1)?;
            }
            (2, FieldType::I32) => {
                seen.mark(2, reader)?;
                page.encoding = read_encoding(reader, STRUCTURE, 2)?;
            }
            (3, FieldType::I32) => {
                seen.mark(3, reader)?;
                page.definition_level_encoding = read_encoding(reader, STRUCTURE, 3)?;
            }
            (4, FieldType::I32) => {
                seen.mark(4, reader)?;
                page.repetition_level_encoding = read_encoding(reader, STRUCTURE, 4)?;
            }
            (_, field_type) => reader.skip_field(field_type)?,
        }
    }
    seen.require(&[1, 2, 3, 4])?;
    Ok(page)
}

/// Decodes one `DataPageHeaderV2`. Its statistics are passed over.
fn data_page_v2_decode(reader: &mut CompactReader<'_>) -> Result<DataPageV2, PageError> {
    const STRUCTURE: PageStructure = PageStructure::DataPageHeaderV2;
    let mut seen = Seen::new(STRUCTURE);
    let mut cursor = FieldCursor::default();
    let mut page = DataPageV2 {
        value_count: 0,
        null_count: 0,
        row_count: 0,
        encoding: Encoding::Plain,
        definition_levels_size: 0,
        repetition_levels_size: 0,
        is_compressed: true,
    };
    while let Some(field) = cursor.next(reader)? {
        match (field.id(), field.field_type()) {
            (1, FieldType::I32) => {
                seen.mark(1, reader)?;
                page.value_count = read_u32(reader, STRUCTURE, 1)?;
            }
            (2, FieldType::I32) => {
                seen.mark(2, reader)?;
                page.null_count = read_u32(reader, STRUCTURE, 2)?;
            }
            (3, FieldType::I32) => {
                seen.mark(3, reader)?;
                page.row_count = read_u32(reader, STRUCTURE, 3)?;
            }
            (4, FieldType::I32) => {
                seen.mark(4, reader)?;
                page.encoding = read_encoding(reader, STRUCTURE, 4)?;
            }
            (5, FieldType::I32) => {
                seen.mark(5, reader)?;
                page.definition_levels_size = read_u32(reader, STRUCTURE, 5)?;
            }
            (6, FieldType::I32) => {
                seen.mark(6, reader)?;
                page.repetition_levels_size = read_u32(reader, STRUCTURE, 6)?;
            }
            (7, FieldType::Bool(value)) => {
                seen.mark(7, reader)?;
                page.is_compressed = value;
            }
            (_, field_type) => reader.skip_field(field_type)?,
        }
    }
    seen.require(&[1, 2, 3, 4, 5, 6])?;
    Ok(page)
}

/// Decodes one `DictionaryPageHeader`. Whether it is sorted is not read.
fn dictionary_page_decode(reader: &mut CompactReader<'_>) -> Result<DictionaryPage, PageError> {
    const STRUCTURE: PageStructure = PageStructure::DictionaryPageHeader;
    let mut seen = Seen::new(STRUCTURE);
    let mut cursor = FieldCursor::default();
    let mut page = DictionaryPage {
        value_count: 0,
        encoding: Encoding::Plain,
    };
    while let Some(field) = cursor.next(reader)? {
        match (field.id(), field.field_type()) {
            (1, FieldType::I32) => {
                seen.mark(1, reader)?;
                page.value_count = read_u32(reader, STRUCTURE, 1)?;
            }
            (2, FieldType::I32) => {
                seen.mark(2, reader)?;
                page.encoding = read_encoding(reader, STRUCTURE, 2)?;
            }
            (_, field_type) => reader.skip_field(field_type)?,
        }
    }
    seen.require(&[1, 2])?;
    Ok(page)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::thrift::ThriftError;
    use crate::thrift::test_support::{Value, encoded};

    fn data_page_fields() -> Vec<(i16, Value)> {
        vec![
            (1, Value::I32(100)),
            (2, Value::I32(0)),
            (3, Value::I32(3)),
            (4, Value::I32(3)),
        ]
    }

    fn data_page_v2_fields() -> Vec<(i16, Value)> {
        vec![
            (1, Value::I32(100)),
            (2, Value::I32(7)),
            (3, Value::I32(90)),
            (4, Value::I32(8)),
            (5, Value::I32(12)),
            (6, Value::I32(5)),
        ]
    }

    /// A page header of the given type with the given type header at `field`.
    fn page_fields(
        page_type: i32,
        field: i16,
        type_header: Vec<(i16, Value)>,
    ) -> Vec<(i16, Value)> {
        vec![
            (1, Value::I32(page_type)),
            (2, Value::I32(400)),
            (3, Value::I32(300)),
            (field, Value::Struct(type_header)),
        ]
    }

    fn decode(fields: Vec<(i16, Value)>) -> Result<(PageHeader, u32), PageError> {
        page_header_decode(&encoded(&Value::Struct(fields)))
    }

    fn with_field(mut fields: Vec<(i16, Value)>, id: i16, value: Value) -> Vec<(i16, Value)> {
        fields.retain(|(found, _)| *found != id);
        fields.push((id, value));
        fields.sort_by_key(|(found, _)| *found);
        fields
    }

    fn without_field(mut fields: Vec<(i16, Value)>, id: i16) -> Vec<(i16, Value)> {
        fields.retain(|(found, _)| *found != id);
        fields
    }

    #[test]
    fn a_data_page_header_is_decoded_and_its_statistics_passed_over() {
        let mut data = data_page_fields();
        data.push((5, Value::Struct(vec![(3, Value::I64(4))])));
        let fields = with_field(page_fields(0, 5, data), 4, Value::I32(-1));
        let bytes = encoded(&Value::Struct(fields));
        let (header, header_size) = page_header_decode(&bytes).unwrap();
        assert_eq!(header_size as usize, bytes.len());
        assert_eq!(
            header,
            PageHeader {
                compressed_size: 300,
                uncompressed_size: 400,
                crc: Some(u32::MAX),
                kind: PageKind::Data(DataPage {
                    value_count: 100,
                    encoding: Encoding::Plain,
                    definition_level_encoding: Encoding::Rle,
                    repetition_level_encoding: Encoding::Rle,
                }),
            }
        );
        // Bytes after the header are the page's and are not read.
        let mut longer = bytes;
        longer.extend([0xFF; 8]);
        assert_eq!(page_header_decode(&longer).unwrap(), (header, header_size));
    }

    #[test]
    fn a_version_2_data_page_header_is_decoded() {
        let (header, _) = decode(page_fields(3, 8, data_page_v2_fields())).unwrap();
        let expected = DataPageV2 {
            value_count: 100,
            null_count: 7,
            row_count: 90,
            encoding: Encoding::RleDictionary,
            definition_levels_size: 12,
            repetition_levels_size: 5,
            is_compressed: true,
        };
        assert_eq!(header.crc, None);
        assert_eq!(header.kind, PageKind::DataV2(expected));
        let uncompressed = with_field(data_page_v2_fields(), 7, Value::Bool(false));
        let (stored_plain, _) = decode(page_fields(3, 8, uncompressed)).unwrap();
        assert_eq!(
            stored_plain.kind,
            PageKind::DataV2(DataPageV2 {
                is_compressed: false,
                ..expected
            })
        );
    }

    #[test]
    fn dictionary_and_index_page_headers_are_decoded() {
        let dictionary = vec![
            (1, Value::I32(9)),
            (2, Value::I32(2)),
            (3, Value::Bool(true)),
        ];
        let (header, _) = decode(page_fields(2, 7, dictionary)).unwrap();
        assert_eq!(
            header.kind,
            PageKind::Dictionary(DictionaryPage {
                value_count: 9,
                encoding: Encoding::PlainDictionary,
            })
        );
        let index = without_field(page_fields(1, 6, vec![]), 6);
        assert_eq!(decode(index).unwrap().0.kind, PageKind::Index);
    }

    #[test]
    fn required_fields_are_required() {
        for field in [1_u8, 2, 3] {
            let fields = without_field(page_fields(0, 5, data_page_fields()), i16::from(field));
            assert_eq!(
                decode(fields),
                Err(PageError::MissingField {
                    structure: PageStructure::PageHeader,
                    field
                })
            );
        }
        for field in [1_u8, 2, 3, 4] {
            let data = without_field(data_page_fields(), i16::from(field));
            assert_eq!(
                decode(page_fields(0, 5, data)),
                Err(PageError::MissingField {
                    structure: PageStructure::DataPageHeader,
                    field
                })
            );
        }
        for field in [1_u8, 2, 3, 4, 5, 6] {
            let data = without_field(data_page_v2_fields(), i16::from(field));
            assert_eq!(
                decode(page_fields(3, 8, data)),
                Err(PageError::MissingField {
                    structure: PageStructure::DataPageHeaderV2,
                    field
                })
            );
        }
        for field in [1_u8, 2] {
            let dictionary = without_field(
                vec![(1, Value::I32(9)), (2, Value::I32(0))],
                i16::from(field),
            );
            assert_eq!(
                decode(page_fields(2, 7, dictionary)),
                Err(PageError::MissingField {
                    structure: PageStructure::DictionaryPageHeader,
                    field
                })
            );
        }
    }

    #[test]
    fn a_page_type_needs_its_own_header() {
        // A data page that holds a dictionary page's header, and the reverse.
        let dictionary = vec![(1, Value::I32(9)), (2, Value::I32(0))];
        assert_eq!(
            decode(page_fields(0, 7, dictionary)),
            Err(PageError::MissingTypeHeader {
                structure: PageStructure::DataPageHeader
            })
        );
        assert_eq!(
            decode(page_fields(2, 5, data_page_fields())),
            Err(PageError::MissingTypeHeader {
                structure: PageStructure::DictionaryPageHeader
            })
        );
        assert_eq!(
            decode(page_fields(3, 5, data_page_fields())),
            Err(PageError::MissingTypeHeader {
                structure: PageStructure::DataPageHeaderV2
            })
        );
    }

    #[test]
    fn invalid_values_are_rejected() {
        let invalid = |fields: Vec<(i16, Value)>, expected: PageStructure, expected_field: u8| {
            assert!(matches!(
                decode(fields),
                Err(PageError::InvalidValue { structure, field, .. })
                    if structure == expected && field == expected_field
            ));
        };
        let page = || page_fields(0, 5, data_page_fields());
        for page_type in [-1, 4] {
            invalid(
                with_field(page(), 1, Value::I32(page_type)),
                PageStructure::PageHeader,
                1,
            );
        }
        invalid(
            with_field(page(), 2, Value::I32(-1)),
            PageStructure::PageHeader,
            2,
        );
        invalid(
            with_field(page(), 3, Value::I32(-1)),
            PageStructure::PageHeader,
            3,
        );
        let data = |field: i16, value: i32| {
            page_fields(
                0,
                5,
                with_field(data_page_fields(), field, Value::I32(value)),
            )
        };
        invalid(data(1, -1), PageStructure::DataPageHeader, 1);
        // An encoding the format does not have.
        for field in [2_u8, 3, 4] {
            invalid(
                data(i16::from(field), 1),
                PageStructure::DataPageHeader,
                field,
            );
            invalid(
                data(i16::from(field), 11),
                PageStructure::DataPageHeader,
                field,
            );
        }
        for field in [1_u8, 2, 3, 5, 6] {
            let fields = with_field(data_page_v2_fields(), i16::from(field), Value::I32(-1));
            invalid(
                page_fields(3, 8, fields),
                PageStructure::DataPageHeaderV2,
                field,
            );
        }
    }

    #[test]
    fn a_repeated_field_is_an_error_and_a_mistyped_one_is_skipped() {
        let mut repeated = page_fields(0, 5, data_page_fields());
        repeated.push((2, Value::I32(1)));
        assert!(matches!(
            decode(repeated),
            Err(PageError::DuplicateField {
                structure: PageStructure::PageHeader,
                field: 2,
                ..
            })
        ));
        let mut repeated_inner = data_page_fields();
        repeated_inner.push((1, Value::I32(1)));
        assert!(matches!(
            decode(page_fields(0, 5, repeated_inner)),
            Err(PageError::DuplicateField {
                structure: PageStructure::DataPageHeader,
                field: 1,
                ..
            })
        ));
        // A size that is an `i64` is skipped as an unknown field, so it is missing.
        let mistyped = with_field(page_fields(0, 5, data_page_fields()), 3, Value::I64(300));
        assert_eq!(
            decode(mistyped),
            Err(PageError::MissingField {
                structure: PageStructure::PageHeader,
                field: 3
            })
        );
    }

    #[test]
    fn unknown_fields_are_skipped_and_field_order_does_not_matter() {
        let mut fields = page_fields(0, 5, data_page_fields());
        fields.push((20, Value::Binary(b"a field of a later format".to_vec())));
        fields.reverse();
        let (header, _) = decode(fields).unwrap();
        assert_eq!(
            (header.uncompressed_size, header.compressed_size),
            (400, 300)
        );
        assert!(matches!(header.kind, PageKind::Data(_)));
    }

    #[test]
    fn every_truncation_of_a_header_is_an_error() {
        let mut data = data_page_fields();
        data.push((5, Value::Struct(vec![(5, Value::Binary(vec![7; 40]))])));
        let bytes = encoded(&Value::Struct(page_fields(0, 5, data)));
        for size in 0..bytes.len() {
            assert!(
                matches!(
                    page_header_decode(&bytes[..size]),
                    Err(PageError::Thrift(
                        ThriftError::UnexpectedEof { .. } | ThriftError::SizeExceedsInput { .. }
                    ))
                ),
                "the first {size} bytes"
            );
        }
    }

    proptest! {
        #[test]
        fn arbitrary_bytes_never_panic(bytes in prop::collection::vec(any::<u8>(), 0..200)) {
            if let Ok((_, header_size)) = page_header_decode(&bytes) {
                prop_assert!(header_size as usize <= bytes.len());
            }
        }

        /// A valid header with some of its bytes changed still never panics.
        #[test]
        fn damaged_headers_never_panic(
            changes in prop::collection::vec((any::<prop::sample::Index>(), any::<u8>()), 1..4),
            version_2 in any::<bool>(),
        ) {
            let fields = if version_2 {
                page_fields(3, 8, data_page_v2_fields())
            } else {
                page_fields(0, 5, data_page_fields())
            };
            let mut bytes = encoded(&Value::Struct(fields));
            for (index, byte) in changes {
                let index = index.index(bytes.len());
                bytes[index] = byte;
            }
            if let Ok((_, header_size)) = page_header_decode(&bytes) {
                prop_assert!(header_size as usize <= bytes.len());
            }
        }
    }
}
