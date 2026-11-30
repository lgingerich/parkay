//! Page header validation, V1 nullable body framing, and definition-level classification.

use super::chunk::StoredForm;
use super::errors::{PageDecodeError, ReadError, Unsupported};
use super::page::{PendingPage, StoredBody};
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
    /// Required column (`definition_level_max == 0`), or a dictionary page: the body is
    /// values only.
    Required,
    /// Nullable V1 data page: decompressed body starts with a 4-byte little-endian
    /// definition-levels length prefix, followed by RLE levels and dense values.
    V1Nullable,
    /// Nullable V2 data page: body starts with `def_levels_size` uncompressed bytes of
    /// RLE definition levels (no length prefix), followed by dense values (which may be
    /// compressed independently).
    V2Nullable { def_levels_size: u32 },
}

/// What every page of a chunk shares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ChunkShape {
    /// How the chunk's PLAIN and dictionary pages store a value. A page's sizes are its
    /// stored values', whatever a read converts them to.
    pub(super) stored_form: StoredForm,
    /// Whether the chunk is optional (`definition_level_max == 1`).
    pub(super) nullable: bool,
    /// How the chunk's pages are compressed, or `None` when they are stored as they are.
    pub(super) codec: Option<Codec>,
}

/// A page header, checked against the chunk it is in.
pub(super) enum ParsedHeader {
    /// An index page (skipped).
    Index,
    /// A dictionary page of `value_count` entries: a required PLAIN page.
    Dictionary { value_count: u32, page: PendingPage },
    /// A version 1 or version 2 data page of `value_count` rows.
    Data { value_count: u32, page: PendingPage },
}

/// Byte offsets of the definition levels (`levels_start..values_start`) and values
/// (`values_start..values_end`) inside a prepared page buffer (either the file bytes or
/// `ColumnReader::scratch`).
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

/// Checks a page header's kind, encoding, levels, and sizes against `shape`, and
/// describes the page whose stored body is `body`.
pub(super) fn parse_page_header(
    header: &PageHeader,
    body: StoredBody,
    shape: ChunkShape,
) -> Result<ParsedHeader, ReadError> {
    let offset = body.page_offset;
    let page_error = |source| ReadError::Page { offset, source };
    let unsupported = |feature| ReadError::Unsupported { offset, feature };
    let stored_form = shape.stored_form;
    let (value_count, raw_encoding, codec, format) = match header.kind {
        PageKind::Index => return Ok(ParsedHeader::Index),
        PageKind::Dictionary(_) if !stored_form.allows_dictionary() => {
            return Err(page_error(PageError::UnexpectedDictionary));
        }
        PageKind::Dictionary(page) => match page.encoding {
            Encoding::Plain | Encoding::PlainDictionary => (
                page.value_count,
                Encoding::Plain,
                shape.codec,
                PageFormat::Required,
            ),
            other => return Err(unsupported(Unsupported::Encoding(other))),
        },
        PageKind::Data(page) => {
            if !shape.nullable {
                (
                    page.value_count,
                    page.encoding,
                    shape.codec,
                    PageFormat::Required,
                )
            } else if page.value_count > 0 && page.definition_level_encoding != Encoding::Rle {
                return Err(unsupported(Unsupported::Encoding(
                    page.definition_level_encoding,
                )));
            } else {
                (
                    page.value_count,
                    page.encoding,
                    shape.codec,
                    PageFormat::V1Nullable,
                )
            }
        }
        PageKind::DataV2(page) => {
            // Note: a flat column's page with repetition levels is turned away here. One
            // writer stores 2 bytes of them (an empty run of bit width 0), in
            // parquet-testing's `rle_boolean_encoding.parquet`, which arrow-rs reads by
            // passing over them. Accepting it means a levels offset in both page formats;
            // it is worth doing with `RLE` booleans (Step 3b), which that file holds.
            let format = if shape.nullable {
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
            let codec = if page.is_compressed {
                shape.codec
            } else {
                None
            };
            (page.value_count, page.encoding, codec, format)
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
    let page = PendingPage {
        body,
        uncompressed_size: header.uncompressed_size,
        codec,
        encoding,
        format,
    };
    validate_header_sizes(header, value_count, &page, stored_form).map_err(page_error)?;
    Ok(if matches!(header.kind, PageKind::Dictionary(_)) {
        ParsedHeader::Dictionary { value_count, page }
    } else {
        ParsedHeader::Data { value_count, page }
    })
}

/// Checks what a header alone tells of a page's sizes: they agree when the page is
/// stored as it is, and a required page's values fill it exactly. A nullable page's
/// values are checked once its levels are known ([`classify_levels`]).
fn validate_header_sizes(
    header: &PageHeader,
    value_count: u32,
    page: &PendingPage,
    stored_form: StoredForm,
) -> Result<(), PageError> {
    if page.codec.is_none() && header.compressed_size != header.uncompressed_size {
        return Err(PageError::SizesDiffer {
            compressed: header.compressed_size,
            uncompressed: header.uncompressed_size,
        });
    }
    match page.format {
        PageFormat::Required => check_values_size(
            &PageLevels::AllValid,
            value_count,
            stored_form,
            page.encoding,
            header.uncompressed_size,
        ),
        PageFormat::V1Nullable | PageFormat::V2Nullable { .. } => Ok(()),
    }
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

/// Classifies a nullable page's definition levels and checks its `values_size` bytes of
/// values against them.
pub(super) fn classify_levels(
    levels: &[u8],
    values_size: u32,
    value_count: u32,
    stored_form: StoredForm,
    encoding: PageEncoding,
) -> Result<PageLevels, PageDecodeError> {
    let levels = BitRleDecoder::classify(levels, value_count)?;
    check_values_size(&levels, value_count, stored_form, encoding, values_size)?;
    Ok(levels)
}

/// Checks that `values_size` bytes can hold the values of a page of `value_count` rows
/// with `levels`.
///
/// Every row of an all-valid page has a value, so its PLAIN fixed-width values and bits
/// fill it exactly and its byte arrays take at least their length prefixes. An all-null
/// PLAIN page has no values. A page that mixes the two holds no more fixed-width values
/// or bits than rows, and its exact size is checked as its rows are decoded. A
/// dictionary-encoded page with a value to look up holds at least its indices' bit width.
fn check_values_size(
    levels: &PageLevels,
    value_count: u32,
    stored_form: StoredForm,
    encoding: PageEncoding,
    values_size: u32,
) -> Result<(), PageError> {
    let values_size_error = |values, expected| PageError::ValuesSize {
        values,
        expected,
        found: values_size,
    };
    let is_all_valid = matches!(levels, PageLevels::AllValid);
    if encoding == PageEncoding::Dictionary {
        if is_all_valid && value_count > 0 && values_size == 0 {
            return Err(values_size_error(value_count, 1));
        }
        return Ok(());
    }
    match (levels, stored_form) {
        (PageLevels::AllNull, _) => {
            if values_size != 0 {
                return Err(values_size_error(0, 0));
            }
        }
        // In `u64`, so a wide value (any `FIXED_LEN_BYTE_ARRAY` width) times a page's
        // value count cannot wrap.
        (PageLevels::AllValid, StoredForm::Fixed(value_width)) => {
            let expected = u64::from(value_count) * u64::from(value_width.bytes());
            if u64::from(values_size) != expected {
                return Err(values_size_error(value_count, expected));
            }
        }
        (PageLevels::Mixed(_), StoredForm::Fixed(value_width)) => {
            let width = value_width.bytes();
            let size_max = u64::from(value_count) * u64::from(width);
            if !values_size.is_multiple_of(width) || u64::from(values_size) > size_max {
                return Err(values_size_error(value_count, size_max));
            }
        }
        // Bits are packed into whole bytes, the last one padded.
        (PageLevels::AllValid, StoredForm::Bits) => {
            let expected = u64::from(value_count.div_ceil(8));
            if u64::from(values_size) != expected {
                return Err(values_size_error(value_count, expected));
            }
        }
        (PageLevels::Mixed(_), StoredForm::Bits) => {
            let size_max = u64::from(value_count.div_ceil(8));
            if u64::from(values_size) > size_max {
                return Err(values_size_error(value_count, size_max));
            }
        }
        (PageLevels::AllValid | PageLevels::Mixed(_), StoredForm::ByteArray) => {
            // Every value has a 4-byte length prefix, and a page of no values no bytes.
            let size_min = u64::from(value_count) * 4;
            let is_short = is_all_valid && u64::from(values_size) < size_min;
            if is_short || (value_count == 0 && values_size != 0) {
                return Err(values_size_error(value_count, size_min));
            }
        }
    }
    Ok(())
}
