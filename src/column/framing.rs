//! Data-page header validation, V1 nullable body framing, and definition-level
//! classification.

use super::chunk::ValueKind;
use super::errors::{PageDecodeError, ReadError, Unsupported};
use crate::kernel::{BitRleDecoder, PageLevels};
use crate::metadata::Encoding;
use crate::page::header::{PageHeader, PageKind};
use crate::page::{Codec, PageError};

/// How a data page's body is laid out on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PageFormat {
    /// Required column (`definition_level_max == 0`): body is dense PLAIN values only.
    Required,
    /// Nullable V1 data page: decompressed body starts with a 4-byte little-endian
    /// definition-levels length prefix, followed by RLE levels and dense PLAIN values.
    V1Nullable,
    /// Nullable V2 data page: body starts with `def_levels_size` uncompressed bytes of
    /// RLE definition levels (no length prefix), followed by dense PLAIN values (which
    /// may be compressed independently).
    V2Nullable { def_levels_size: u32 },
}

/// Validated metadata unpacked from a data page header.
pub(super) struct ParsedPage {
    pub(super) value_count: u32,
    pub(super) compressed: bool,
    pub(super) format: PageFormat,
}

/// Byte offsets of the definition levels (`levels_start..values_start`) and dense PLAIN
/// values (`values_start..values_end`) inside a prepared page buffer (either the file
/// bytes at `PageStorage::Bytes`, or `ColumnReader::scratch`).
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

    /// Byte length of the dense values section.
    pub(super) const fn values_bytes(self) -> u32 {
        self.values_end - self.values_start
    }
}

/// Validates a page header's kind, encoding, and level fields, returning `Ok(None)` for
/// index pages that should be skipped.
pub(super) fn parse_data_page(
    header: &PageHeader,
    nullable: bool,
    codec: Codec,
    offset: u64,
) -> Result<Option<ParsedPage>, ReadError> {
    let page_error = |source| ReadError::Page { offset, source };
    let unsupported = |feature| ReadError::Unsupported { offset, feature };
    let (value_count, encoding, compressed, format) = match header.kind {
        PageKind::Index => return Ok(None),
        PageKind::Dictionary(_) => return Err(unsupported(Unsupported::DictionaryPage)),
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
    match encoding {
        Encoding::Plain => {}
        Encoding::PlainDictionary
        | Encoding::Rle
        | Encoding::BitPacked
        | Encoding::DeltaBinaryPacked
        | Encoding::DeltaLengthByteArray
        | Encoding::DeltaByteArray
        | Encoding::RleDictionary
        | Encoding::ByteStreamSplit
        | Encoding::Alp => return Err(unsupported(Unsupported::Encoding(encoding))),
    }
    Ok(Some(ParsedPage {
        value_count,
        compressed,
        format,
    }))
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
        PageFormat::Required => {
            validate_all_valid_values_size(parsed.value_count, value_kind, header.uncompressed_size)
        }
        PageFormat::V1Nullable => {
            // V1 nullable page begins with a 4-byte definition-levels length prefix.
            if parsed.value_count > 0 && header.uncompressed_size < 4 {
                return Err(PageError::LevelsInvalid);
            }
            Ok(())
        }
        PageFormat::V2Nullable { def_levels_size } => {
            let values_bytes = header.uncompressed_size - def_levels_size;
            validate_nullable_values_bounds(parsed.value_count, value_kind, values_bytes)
        }
    }
}

/// Checks `values_bytes` for a required or all-valid page of `value_count` rows.
const fn validate_all_valid_values_size(
    value_count: u32,
    value_kind: ValueKind,
    values_bytes: u32,
) -> Result<(), PageError> {
    match value_kind {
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

/// Checks that `values_bytes` is compatible with `value_count` and `value_kind`.
pub(super) fn validate_nullable_values_bounds(
    value_count: u32,
    value_kind: ValueKind,
    values_bytes: u32,
) -> Result<(), PageError> {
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
) -> Result<PageLevels, PageDecodeError> {
    let levels = BitRleDecoder::classify(levels_slice, value_count)?;
    match levels {
        PageLevels::AllValid => {
            validate_all_valid_values_size(value_count, value_kind, values_bytes)?;
        }
        PageLevels::AllNull => {
            if values_bytes != 0 {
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
