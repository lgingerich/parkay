//! Page header validation, V1 nullable body framing, and definition-level classification.

use super::chunk::ValueKind;
use super::errors::{PageDecodeError, ReadError, Unsupported};
use crate::kernel::{BitRleDecoder, PageLevels};
use crate::metadata::Encoding;
use crate::page::header::{PageHeader, PageKind};
use crate::page::{Codec, PageError};

/// How a data page's values section is encoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PageEncoding {
    /// PLAIN encoding (little-endian fixed-width or length-prefixed `BYTE_ARRAY`).
    Plain,
    /// Dictionary-encoded indices (`RLE_DICTIONARY` or legacy `PLAIN_DICTIONARY`):
    /// 1-byte `bit_width` followed by RLE/bit-packed hybrid indices.
    Dictionary,
}

/// How a data page's body is laid out on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PageFormat {
    /// Required column (`definition_level_max == 0`): body is values only.
    Required,
    /// Nullable V1 data page: decompressed body starts with a 4-byte little-endian
    /// definition-levels length prefix, followed by RLE levels and dense values.
    V1Nullable,
    /// Nullable V2 data page: body starts with `def_levels_size` uncompressed bytes of
    /// RLE definition levels (no length prefix), followed by dense values (which may be
    /// compressed independently).
    V2Nullable { def_levels_size: u32 },
}

/// Validated metadata unpacked from a data page header.
pub(super) struct ParsedPage {
    pub(super) value_count: u32,
    pub(super) encoding: PageEncoding,
    pub(super) compressed: bool,
    pub(super) format: PageFormat,
}

/// Validated metadata unpacked from a dictionary page header.
pub(super) struct ParsedDictionaryPage {
    pub(super) value_count: u32,
    pub(super) compressed: bool,
}

/// Classified page header returned by [`parse_page_header`].
pub(super) enum ParsedHeader {
    /// An index page (skipped).
    Index,
    /// A dictionary page.
    Dictionary(ParsedDictionaryPage),
    /// A version 1 or version 2 data page.
    Data(ParsedPage),
}

/// Byte offsets of the definition levels (`levels_start..values_start`) and values
/// (`values_start..values_end`) inside a prepared page buffer (either the file bytes at
/// `PageStorage::Bytes`, or `ColumnReader::scratch`).
///
/// For dictionary data pages with non-null values, `values_start` points to the byte
/// immediately after the 1-byte `bit_width` prefix, so `slices(buf).1` is the RLE
/// indices payload directly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PageLayout {
    pub(super) levels_start: u32,
    pub(super) values_start: u32,
    pub(super) values_end: u32,
}

impl PageLayout {
    /// Slices `(levels, values)` out of `buf`.
    pub(super) fn slices(self, buf: &[u8]) -> (&[u8], &[u8]) {
        (
            &buf[self.levels_start as usize..self.values_start as usize],
            &buf[self.values_start as usize..self.values_end as usize],
        )
    }

    /// Byte length of the values section.
    pub(super) const fn values_bytes(self) -> u32 {
        self.values_end - self.values_start
    }
}

/// Validates a page header's kind, encoding, and level fields.
pub(super) fn parse_page_header(
    header: &PageHeader,
    nullable: bool,
    codec: Codec,
    offset: u64,
) -> Result<ParsedHeader, ReadError> {
    let page_error = |source| ReadError::Page { offset, source };
    let unsupported = |feature| ReadError::Unsupported { offset, feature };
    let (value_count, raw_encoding, compressed, format) = match header.kind {
        PageKind::Index => return Ok(ParsedHeader::Index),
        PageKind::Dictionary(page) => {
            match page.encoding {
                Encoding::Plain | Encoding::PlainDictionary => {}
                other => return Err(unsupported(Unsupported::Encoding(other))),
            }
            return Ok(ParsedHeader::Dictionary(ParsedDictionaryPage {
                value_count: page.value_count,
                compressed: codec != Codec::Uncompressed,
            }));
        }
        PageKind::Data(page) => {
            if nullable && page.value_count > 0 && page.definition_level_encoding != Encoding::Rle {
                return Err(unsupported(Unsupported::Encoding(
                    page.definition_level_encoding,
                )));
            }
            let format = if nullable {
                PageFormat::V1Nullable
            } else {
                PageFormat::Required
            };
            (
                page.value_count,
                page.encoding,
                codec != Codec::Uncompressed,
                format,
            )
        }
        PageKind::DataV2(page) => {
            let format = if nullable {
                if page.repetition_levels_size != 0
                    || page.row_count != page.value_count
                    || page.null_count > page.value_count
                    || page.definition_levels_size > header.compressed_size
                    || page.definition_levels_size > header.uncompressed_size
                {
                    return Err(page_error(PageError::LevelsInvalid));
                }
                PageFormat::V2Nullable {
                    def_levels_size: page.definition_levels_size,
                }
            } else {
                let levels_size =
                    page.definition_levels_size != 0 || page.repetition_levels_size != 0;
                if levels_size || page.null_count != 0 || page.row_count != page.value_count {
                    return Err(page_error(PageError::LevelsInvalid));
                }
                PageFormat::Required
            };
            // A version 2 page says for itself whether its values are compressed.
            let compressed = codec != Codec::Uncompressed && page.is_compressed;
            (page.value_count, page.encoding, compressed, format)
        }
    };
    let encoding = match raw_encoding {
        Encoding::Plain => PageEncoding::Plain,
        Encoding::RleDictionary | Encoding::PlainDictionary => PageEncoding::Dictionary,
        Encoding::Rle
        | Encoding::BitPacked
        | Encoding::DeltaBinaryPacked
        | Encoding::DeltaLengthByteArray
        | Encoding::DeltaByteArray
        | Encoding::ByteStreamSplit
        | Encoding::Alp => return Err(unsupported(Unsupported::Encoding(raw_encoding))),
    };
    Ok(ParsedHeader::Data(ParsedPage {
        value_count,
        encoding,
        compressed,
        format,
    }))
}

/// Validates a dictionary page's compressed/uncompressed sizes against its entry count
/// and physical type.
pub(super) const fn validate_dictionary_header_sizes(
    header: &PageHeader,
    parsed: &ParsedDictionaryPage,
    value_kind: ValueKind,
) -> Result<(), PageError> {
    if !parsed.compressed && header.compressed_size != header.uncompressed_size {
        return Err(PageError::SizesDiffer {
            compressed: header.compressed_size,
            uncompressed: header.uncompressed_size,
        });
    }
    validate_all_valid_values_size(
        parsed.value_count,
        value_kind,
        PageEncoding::Plain,
        header.uncompressed_size,
    )
}

/// Validates a data page's compressed/uncompressed sizes and value counts against chunk
/// bounds.
pub(super) fn validate_page_header_sizes(
    header: &PageHeader,
    parsed: &ParsedPage,
    value_kind: ValueKind,
    value_count_left: u64,
) -> Result<(), PageError> {
    if !parsed.compressed && header.compressed_size != header.uncompressed_size {
        return Err(PageError::SizesDiffer {
            compressed: header.compressed_size,
            uncompressed: header.uncompressed_size,
        });
    }
    if u64::from(parsed.value_count) > value_count_left {
        return Err(PageError::ValueCount {
            found: parsed.value_count,
            left: value_count_left,
        });
    }
    match parsed.format {
        PageFormat::Required => validate_all_valid_values_size(
            parsed.value_count,
            value_kind,
            parsed.encoding,
            header.uncompressed_size,
        ),
        PageFormat::V1Nullable => {
            // V1 nullable page begins with a 4-byte definition-levels length prefix.
            if parsed.value_count > 0 && header.uncompressed_size < 4 {
                return Err(PageError::LevelsInvalid);
            }
            Ok(())
        }
        PageFormat::V2Nullable { def_levels_size } => {
            let values_bytes = header.uncompressed_size - def_levels_size;
            validate_nullable_values_bounds(
                parsed.value_count,
                value_kind,
                parsed.encoding,
                values_bytes,
            )
        }
    }
}

/// Checks `values_bytes` for a required or all-valid page of `value_count` rows.
const fn validate_all_valid_values_size(
    value_count: u32,
    value_kind: ValueKind,
    encoding: PageEncoding,
    values_bytes: u32,
) -> Result<(), PageError> {
    match encoding {
        PageEncoding::Plain => match value_kind {
            ValueKind::Fixed(value_width) => {
                let expected = value_count as u64 * value_width.bytes() as u64;
                if expected != values_bytes as u64 {
                    return Err(PageError::ValuesSize {
                        values: value_count,
                        expected,
                        found: values_bytes,
                    });
                }
            }
            ValueKind::ByteArray => {
                // Every PLAIN BYTE_ARRAY value has a 4-byte length prefix; an empty page
                // must have 0 bytes.
                let min_size = value_count as u64 * 4;
                if (value_count == 0 && values_bytes != 0) || (values_bytes as u64) < min_size {
                    return Err(PageError::ValuesSize {
                        values: value_count,
                        expected: min_size,
                        found: values_bytes,
                    });
                }
            }
        },
        PageEncoding::Dictionary => {
            // Non-empty dictionary data pages start with a 1-byte `bit_width` prefix.
            if value_count > 0 && values_bytes == 0 {
                return Err(PageError::ValuesSize {
                    values: value_count,
                    expected: 1,
                    found: 0,
                });
            }
        }
    }
    Ok(())
}

/// Parses the 4-byte little-endian definition-levels length prefix at the front of a
/// decompressed V1 nullable data page.
pub(super) fn frame_v1_nullable_body(body: &[u8]) -> Result<PageLayout, PageError> {
    let Some((len_bytes, rest)) = body.split_first_chunk::<4>() else {
        return Err(PageError::LevelsInvalid);
    };
    let levels_len = u32::from_le_bytes(*len_bytes);
    if levels_len as usize > rest.len() {
        return Err(PageError::LevelsInvalid);
    }
    let body_len = u32::try_from(body.len())
        .ok()
        .ok_or(PageError::LevelsInvalid)?;
    let values_start = 4_u32
        .checked_add(levels_len)
        .ok_or(PageError::LevelsInvalid)?;
    Ok(PageLayout {
        levels_start: 4,
        values_start,
        values_end: body_len,
    })
}

/// Checks that `values_bytes` is compatible with `value_count`, `value_kind`, and
/// `encoding`.
pub(super) fn validate_nullable_values_bounds(
    value_count: u32,
    value_kind: ValueKind,
    encoding: PageEncoding,
    values_bytes: u32,
) -> Result<(), PageError> {
    if encoding == PageEncoding::Dictionary {
        return Ok(());
    }
    match value_kind {
        ValueKind::Fixed(value_width) => {
            let width = value_width.bytes();
            let max_size = u64::from(value_count) * u64::from(width);
            if !values_bytes.is_multiple_of(width) || u64::from(values_bytes) > max_size {
                return Err(PageError::ValuesSize {
                    values: value_count,
                    expected: max_size,
                    found: values_bytes,
                });
            }
        }
        ValueKind::ByteArray => {
            if value_count == 0 && values_bytes != 0 {
                return Err(PageError::ValuesSize {
                    values: 0,
                    expected: 0,
                    found: values_bytes,
                });
            }
        }
    }
    Ok(())
}

/// Classifies `levels_slice` and checks `values_bytes` for uniform (`AllValid` /
/// `AllNull`) pages.
///
/// Callers must have already checked `values_bytes` via
/// [`validate_nullable_values_bounds`] (done during header validation for V2 pages and
/// after [`frame_v1_nullable_body`] for V1 pages).
pub(super) fn classify_and_validate_levels(
    levels_slice: &[u8],
    values_bytes: u32,
    value_count: u32,
    value_kind: ValueKind,
    encoding: PageEncoding,
) -> Result<PageLevels, PageDecodeError> {
    let levels = BitRleDecoder::classify(levels_slice, value_count)?;
    match levels {
        PageLevels::AllValid => {
            validate_all_valid_values_size(value_count, value_kind, encoding, values_bytes)?;
        }
        PageLevels::AllNull => {
            // PLAIN all-null pages carry 0 value bytes; dictionary all-null pages may
            // carry either 0 bytes or a 1-byte `bit_width` (e.g. `[0]`).
            if encoding == PageEncoding::Plain && values_bytes != 0 {
                return Err(PageDecodeError::Page(PageError::ValuesSize {
                    values: 0,
                    expected: 0,
                    found: values_bytes,
                }));
            }
        }
        PageLevels::Mixed(_) => {}
    }
    Ok(levels)
}
