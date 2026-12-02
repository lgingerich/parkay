//! Page header validation, V1 nullable body framing, and definition-level classification.

use super::byte_stream_split::SplitValues;
use super::chunk::{Conversion, StoredForm, TypeEncodings};
use super::delta_byte_array::DeltaByteArrayValues;
use super::delta_length_byte_array::DeltaLengthValues;
use super::dictionary::DictionaryValues;
use super::errors::{PageDecodeError, ReadError, Unsupported};
use super::page::ValuesDecode;
use super::prepare::{PendingPage, StoredBody};
use crate::kernel::{AlpValueType, BitRleDecoder, DeltaValueType, PageLevels};
use crate::metadata::Encoding;
use crate::page::header::{PageHeader, PageKind};
use crate::page::{Codec, PageError};

/// How a data page's values section is encoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PageEncoding {
    /// PLAIN encoding (little-endian fixed-width or length-prefixed `BYTE_ARRAY`).
    Plain,
    /// Dictionary-encoded indices (`RLE_DICTIONARY` or legacy `PLAIN_DICTIONARY`):
    /// 1-byte `bit_width` followed by RLE/bit-packed hybrid indices. Every chunk but one
    /// of bits may have a dictionary.
    Dictionary(DictionaryValues),
    /// `BYTE_STREAM_SPLIT` values: as many streams as a stored value has bytes, stream
    /// `j` holding byte `j` of every value. Only fixed-width values are stored so.
    ByteStreamSplit(SplitValues),
    /// `DELTA_BINARY_PACKED` `INT32` or `INT64` values: a header, then blocks of
    /// bit-packed deltas.
    DeltaBinaryPacked(DeltaValueType),
    /// `DELTA_LENGTH_BYTE_ARRAY` `BYTE_ARRAY` values: a `DELTA_BINARY_PACKED` `INT32`
    /// stream of lengths followed by concatenated value bytes.
    DeltaLengthByteArray(DeltaLengthValues),
    /// `DELTA_BYTE_ARRAY` prefix-encoded `BYTE_ARRAY` or `FIXED_LEN_BYTE_ARRAY` values:
    /// prefix lengths, suffix lengths, then concatenated suffix bytes.
    DeltaByteArray(DeltaByteArrayValues),
    /// `ALP` `FLOAT` or `DOUBLE` values: a 7-byte header, a vector offset table, and
    /// vectors of FOR bit-packed deltas with decimal scaling and raw IEEE-754 exceptions.
    Alp(AlpValueType),
    /// `RLE` `BOOLEAN` values: a 4-byte little-endian length, then an RLE/bit-packed
    /// hybrid stream of bit width 1.
    RleBoolean,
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
    /// Nullable V1 data page whose definition levels are in the deprecated `BIT_PACKED`
    /// encoding: the decompressed body starts with one bit a row, packed from the most
    /// significant bit of each byte down, in whole bytes and with no length prefix,
    /// followed by dense values.
    V1BitPackedNullable,
    /// Nullable V2 data page: body starts with `rep_levels_size` uncompressed bytes of
    /// repetition levels, passed over, then `def_levels_size` of RLE definition levels
    /// (no length prefix), followed by dense values (which may be compressed
    /// independently).
    V2Nullable {
        rep_levels_size: u32,
        def_levels_size: u32,
    },
}

/// What every page of a chunk shares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ChunkShape {
    /// How the chunk's PLAIN and dictionary pages store a value. A page's sizes are its
    /// stored values', whatever a read converts them to.
    pub(super) stored_form: StoredForm,
    /// What a materialized read writes for the chunk's values. Which encodings a page of
    /// the chunk may use, and what each decodes to, follow from it.
    pub(super) values_decode: ValuesDecode,
    /// Which type-specific encoding the chunk's physical type allows that the values
    /// alone do not settle: 4 stored bytes are an `INT32`, a `FLOAT`, or a
    /// `FIXED_LEN_BYTE_ARRAY(4)`.
    pub(super) type_encodings: TypeEncodings,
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
/// indices payload directly; likewise past the 4-byte length of `RLE` boolean values.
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
            // A required column's page has no level bytes, whatever encoding its header
            // gives them (old parquet-mr files say `BIT_PACKED`).
            let format = if shape.nullable {
                match page.definition_level_encoding {
                    Encoding::Rle => PageFormat::V1Nullable,
                    Encoding::BitPacked => PageFormat::V1BitPackedNullable,
                    // A page of no rows reads no levels.
                    other => {
                        if page.value_count > 0 {
                            return Err(unsupported(Unsupported::Encoding(other)));
                        }
                        PageFormat::V1Nullable
                    }
                }
            } else {
                PageFormat::Required
            };
            (page.value_count, page.encoding, shape.codec, format)
        }
        PageKind::DataV2(page) => {
            let rep_levels_size = page.repetition_levels_size;
            let def_levels_size = page.definition_levels_size;
            let format = if shape.nullable {
                // A flat column has no repetition levels, but one writer stores 2 bytes
                // of them anyway (an empty run of bit width 0, in parquet-testing's
                // `rle_boolean_encoding.parquet`), which arrow-rs passes over. So does
                // this, once they and the definition levels after them are found to fit
                // the page.
                let fits_page = |levels_size: u32| {
                    levels_size <= header.compressed_size && levels_size <= header.uncompressed_size
                };
                let levels_size = rep_levels_size.checked_add(def_levels_size);
                if !levels_size.is_some_and(fits_page)
                    || page.row_count != page.value_count
                    || page.null_count > page.value_count
                {
                    return Err(page_error(PageError::LevelsInvalid));
                }
                PageFormat::V2Nullable {
                    rep_levels_size,
                    def_levels_size,
                }
            } else {
                // Note: a required column's page must store no level bytes at all. The
                // writer above would store 2 bytes of each kind in one, and no file from
                // it with a required column is known. Passing over them would put a
                // levels size on the format every required page has, on the path each of
                // them takes; if such a file turns up, give it a format of its own.
                let levels_size = def_levels_size != 0 || rep_levels_size != 0;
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
    let encoding = page_encoding(raw_encoding, shape, offset)?;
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

/// How the page whose header, at file offset `offset`, gives `encoding` for its values is
/// decoded in a chunk of `shape`, and what it decodes to.
///
/// `DELTA_BYTE_ARRAY` is allowed for `BYTE_ARRAY` and `FIXED_LEN_BYTE_ARRAY` (as stored
/// or decimal). Fixed-width values as stored are the one form other types share.
const fn delta_byte_array_encoding(shape: ChunkShape) -> Option<PageEncoding> {
    match shape.values_decode {
        ValuesDecode::ByteArray { validate_utf8 } => Some(PageEncoding::DeltaByteArray(
            DeltaByteArrayValues::ByteArray { validate_utf8 },
        )),
        ValuesDecode::Fixed(value_width) => match shape.type_encodings {
            TypeEncodings::DeltaByteArray => Some(PageEncoding::DeltaByteArray(
                DeltaByteArrayValues::Fixed(value_width),
            )),
            TypeEncodings::DeltaBinaryPacked(_) | TypeEncodings::Alp(_) | TypeEncodings::None => {
                None
            }
        },
        ValuesDecode::Converted(Conversion::DecimalFromByteArray { output }) => Some(
            PageEncoding::DeltaByteArray(DeltaByteArrayValues::DecimalFromByteArray(output)),
        ),
        ValuesDecode::Converted(Conversion::DecimalFromFixed {
            stored_width,
            output,
        }) => Some(PageEncoding::DeltaByteArray(
            DeltaByteArrayValues::DecimalFromFixed {
                stored_width,
                output,
            },
        )),
        ValuesDecode::Converted(Conversion::Int96ToNanoseconds) | ValuesDecode::Bits => None,
    }
}

/// This is the one place an encoding is held to the chunk's values: a page in an encoding
/// they do not allow is malformed, and is turned away here, so every decode step past it
/// is handed values its encoding holds.
const fn page_encoding(
    encoding: Encoding,
    shape: ChunkShape,
    offset: u64,
) -> Result<PageEncoding, ReadError> {
    let allowed = match encoding {
        Encoding::Plain => Some(PageEncoding::Plain),
        // The dictionary holds its entries as a read writes them, converted ones at the
        // width the conversion made them. The format gives `BOOLEAN` no dictionary.
        Encoding::RleDictionary | Encoding::PlainDictionary => match shape.values_decode {
            ValuesDecode::Fixed(value_width) => Some(PageEncoding::Dictionary(
                DictionaryValues::Fixed(value_width),
            )),
            ValuesDecode::Converted(conversion) => {
                let value_width = conversion.output_width();
                Some(PageEncoding::Dictionary(DictionaryValues::Fixed(
                    value_width,
                )))
            }
            ValuesDecode::ByteArray { .. } => {
                Some(PageEncoding::Dictionary(DictionaryValues::ByteArray))
            }
            ValuesDecode::Bits => None,
        },
        // Every type whose values are fixed-width as a read writes them allows the
        // encoding, and of the converted types a decimal in a `FIXED_LEN_BYTE_ARRAY`
        // does; `INT96` does not.
        Encoding::ByteStreamSplit => match shape.values_decode {
            ValuesDecode::Fixed(value_width) => Some(PageEncoding::ByteStreamSplit(
                SplitValues::AsStored(value_width),
            )),
            ValuesDecode::Converted(Conversion::DecimalFromFixed {
                stored_width,
                output,
            }) => Some(PageEncoding::ByteStreamSplit(SplitValues::Decimal {
                stored_width,
                output,
            })),
            ValuesDecode::Converted(
                Conversion::Int96ToNanoseconds | Conversion::DecimalFromByteArray { .. },
            )
            | ValuesDecode::Bits
            | ValuesDecode::ByteArray { .. } => None,
        },
        Encoding::DeltaBinaryPacked => match shape.type_encodings {
            TypeEncodings::DeltaBinaryPacked(value_type) => {
                Some(PageEncoding::DeltaBinaryPacked(value_type))
            }
            TypeEncodings::Alp(_) | TypeEncodings::DeltaByteArray | TypeEncodings::None => None,
        },
        // `DELTA_LENGTH_BYTE_ARRAY` is allowed for `BYTE_ARRAY` only (as stored or
        // decimal).
        Encoding::DeltaLengthByteArray => match shape.values_decode {
            ValuesDecode::ByteArray { validate_utf8 } => Some(PageEncoding::DeltaLengthByteArray(
                DeltaLengthValues::ByteArray { validate_utf8 },
            )),
            ValuesDecode::Converted(Conversion::DecimalFromByteArray { output }) => Some(
                PageEncoding::DeltaLengthByteArray(DeltaLengthValues::Decimal(output)),
            ),
            ValuesDecode::Fixed(_)
            | ValuesDecode::Converted(
                Conversion::Int96ToNanoseconds | Conversion::DecimalFromFixed { .. },
            )
            | ValuesDecode::Bits => None,
        },
        // The one type that allows `RLE` values is `BOOLEAN`, the one type read as bits.
        Encoding::Rle => match shape.values_decode {
            ValuesDecode::Bits => Some(PageEncoding::RleBoolean),
            ValuesDecode::Fixed(_)
            | ValuesDecode::Converted(_)
            | ValuesDecode::ByteArray { .. } => None,
        },
        Encoding::DeltaByteArray => delta_byte_array_encoding(shape),
        // `ALP` is allowed for `FLOAT` and `DOUBLE` only.
        Encoding::Alp => match shape.type_encodings {
            TypeEncodings::Alp(value_type) => Some(PageEncoding::Alp(value_type)),
            TypeEncodings::DeltaBinaryPacked(_)
            | TypeEncodings::DeltaByteArray
            | TypeEncodings::None => None,
        },
        Encoding::BitPacked => {
            return Err(ReadError::Unsupported {
                offset,
                feature: Unsupported::Encoding(encoding),
            });
        }
    };
    match allowed {
        Some(page_encoding) => Ok(page_encoding),
        None => Err(ReadError::Page {
            offset,
            source: PageError::EncodingNotAllowed { encoding },
        }),
    }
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
        PageFormat::V1Nullable
        | PageFormat::V1BitPackedNullable
        | PageFormat::V2Nullable { .. } => Ok(()),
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

/// Frames the decompressed body of a V1 nullable page of `value_count` rows whose
/// definition levels are `BIT_PACKED`: one bit a row in whole bytes, with no length
/// prefix, then the values.
pub(super) fn frame_v1_bit_packed_body(
    body: &[u8],
    value_count: u32,
) -> Result<PageLayout, PageError> {
    let levels_size = value_count.div_ceil(8);
    let body_len = u32::try_from(body.len())
        .ok()
        .ok_or(PageError::LevelsInvalid)?;
    if levels_size > body_len {
        return Err(PageError::LevelsInvalid);
    }
    Ok(PageLayout {
        levels_start: 0,
        values_start: levels_size,
        values_end: body_len,
    })
}

/// How a nullable page's definition levels are encoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LevelsEncoding {
    /// An RLE/bit-packed hybrid stream of bit width 1.
    Rle,
    /// `BIT_PACKED` levels already put in the bit order of a hybrid stream's bit-packed
    /// run: one bit a row, least significant bit first.
    BitPackedReversed,
}

/// Classifies a nullable page's definition levels and checks its `values_size` bytes of
/// values against them.
pub(super) fn classify_levels(
    levels: &[u8],
    levels_encoding: LevelsEncoding,
    values_size: u32,
    value_count: u32,
    stored_form: StoredForm,
    encoding: PageEncoding,
) -> Result<PageLevels, PageDecodeError> {
    let levels = match levels_encoding {
        LevelsEncoding::Rle => BitRleDecoder::classify(levels, value_count)?,
        LevelsEncoding::BitPackedReversed => {
            BitRleDecoder::classify_bit_packed(levels, value_count)?
        }
    };
    check_values_size(&levels, value_count, stored_form, encoding, values_size)?;
    Ok(levels)
}

/// Checks that `values_size` bytes can hold the values of a page of `value_count` rows
/// with `levels`, for the encodings whose size the count of values gives.
///
/// Every row of an all-valid page has a value, so its PLAIN fixed-width values and bits
/// fill it exactly and its byte arrays take at least their length prefixes. An all-null
/// PLAIN page has no values. A page that mixes the two holds no more fixed-width values
/// or bits than rows, and its exact size is checked as its rows are decoded. A
/// dictionary-encoded page with a value to look up holds at least its indices' bit width.
/// `BYTE_STREAM_SPLIT` values take the bytes PLAIN ones of their width do, only
/// reordered, so they are checked alike: a mixed page's whole values are its streams'
/// length, and its levels are held to that count as its rows are decoded.
///
/// `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`, `ALP`, and
/// `RLE` values are streams of no size their count gives. Each is checked by its own
/// cursor: what its header or length prefix says when the page is prepared, and its end
/// at the page's last row.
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
    match encoding {
        PageEncoding::Dictionary(_) => {
            if is_all_valid && value_count > 0 && values_size == 0 {
                return Err(values_size_error(value_count, 1));
            }
            return Ok(());
        }
        PageEncoding::DeltaBinaryPacked(_)
        | PageEncoding::DeltaLengthByteArray(_)
        | PageEncoding::DeltaByteArray(_)
        | PageEncoding::Alp(_)
        | PageEncoding::RleBoolean => return Ok(()),
        PageEncoding::Plain | PageEncoding::ByteStreamSplit(_) => {}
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
