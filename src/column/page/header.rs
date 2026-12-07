//! A page header held to the chunk it is in: the encoding a page's values take
//! ([`PageEncoding`]) and how its body is laid out ([`PageFormat`]), and the size checks
//! a header and a page's levels allow before any value is read.

use super::prepare::{PendingPage, StoredBody};
use super::values::{DeltaByteArrayValues, DeltaLengthValues, SplitValues};
use crate::column::chunk::{ChunkPlan, TypeEncodings};
use crate::column::errors::DecodeError;
use crate::column::layout::dictionary::DictionaryValues;
use crate::column::layout::{Conversion, PageValues, StoredForm, ValuesDecode};
use crate::encoding::alp::AlpValueType;
use crate::encoding::delta_binary_packed::DeltaValueType;
use crate::errors::{ReadError, Unsupported};
use crate::page::header::{PageHeader, PageKind};
use crate::page::{LevelsEncoding, V2LevelsSizes};
use crate::types::Encoding;

/// How a data page's values section is encoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::column) enum PageEncoding {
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

/// How a page's body is laid out on disk: its version. Whether it has levels, and how
/// they are stored, is [`PendingPage::definition_levels`] and
/// [`PendingPage::repetition_levels`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::column) enum PageFormat {
    /// A V1 data page or a dictionary page: the body is compressed as one block, any
    /// levels inside it ahead of the values.
    V1,
    /// A V2 data page: level sections of the sizes its header gives, stored as they are
    /// ahead of the values, which are compressed apart.
    V2(V2LevelsSizes),
}

/// How a page's level sections are stored, as [`PendingPage`] records them.
#[derive(Debug, Clone, Copy)]
struct PageLevelsEncodings {
    definition_levels: Option<LevelsEncoding>,
    repetition_levels: Option<LevelsEncoding>,
}

impl PageLevelsEncodings {
    /// A page with no levels: a dictionary page, or a required column's.
    const NONE: Self = Self {
        definition_levels: None,
        repetition_levels: None,
    };
}

/// A page header, checked against the chunk it is in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::column) enum ParsedHeader {
    /// An index page (skipped).
    Index,
    /// A dictionary page of `entry_count` entries: a required PLAIN page.
    Dictionary { entry_count: u32, page: PendingPage },
    /// A version 1 or version 2 data page of `entry_count` entries (and `v2_row_count`
    /// for V2 pages).
    Data {
        entry_count: u32,
        v2_row_count: u32,
        page: PendingPage,
    },
}

/// Checks a page header's kind, encoding, levels, and sizes against `plan`, and
/// describes the page whose stored body is `body`.
///
/// Inlined into the reader's `page_begin`, as it was when both were in one module: out of
/// line, its result goes through memory once a page, which measured on pages of a few
/// kilobytes (`bool/read`).
#[inline]
pub(in crate::column) fn parse_page_header(
    header: &PageHeader,
    body: StoredBody,
    plan: ChunkPlan,
) -> Result<ParsedHeader, ReadError> {
    let offset = body.page_offset;
    let unsupported = |feature| ReadError::Unsupported { offset, feature };
    let stored_form = plan.stored_form;
    let (entry_count, raw_encoding, codec, format, levels) = match header.kind {
        PageKind::Index => return Ok(ParsedHeader::Index),
        PageKind::Dictionary(_) if !stored_form.allows_dictionary() => {
            return Err(ReadError::UnexpectedDictionary { offset });
        }
        PageKind::Dictionary(page) => match page.encoding {
            Encoding::Plain | Encoding::PlainDictionary => (
                page.value_count,
                Encoding::Plain,
                plan.codec,
                PageFormat::V1,
                PageLevelsEncodings::NONE,
            ),
            other => return Err(unsupported(Unsupported::Encoding(other))),
        },
        PageKind::Data(page) => {
            // A page of no entries is never read, so its levels' encodings are not either.
            let levels_encoding = |encoding| match encoding {
                Encoding::Rle => Ok(LevelsEncoding::Rle),
                Encoding::BitPacked => Ok(LevelsEncoding::BitPacked),
                other => {
                    if page.value_count > 0 {
                        return Err(unsupported(Unsupported::Encoding(other)));
                    }
                    Ok(LevelsEncoding::Rle)
                }
            };
            // A required column's page has no level bytes, whatever encoding its header
            // gives them (old parquet-mr files say `BIT_PACKED`), and a column without
            // repetition's page no repetition-level bytes.
            let definition_levels = if plan.nullable() {
                Some(levels_encoding(page.definition_level_encoding)?)
            } else {
                None
            };
            let repetition_levels = if plan.repeated() {
                Some(levels_encoding(page.repetition_level_encoding)?)
            } else {
                None
            };
            (
                page.value_count,
                page.encoding,
                plan.codec,
                PageFormat::V1,
                PageLevelsEncodings {
                    definition_levels,
                    repetition_levels,
                },
            )
        }
        PageKind::DataV2(page) => {
            let levels_sizes = V2LevelsSizes {
                repetition_levels_size: page.repetition_levels_size,
                definition_levels_size: page.definition_levels_size,
            };
            let levels = parse_v2_levels(header, page, levels_sizes, plan, offset)?;
            // A version 2 page says for itself whether its values are compressed.
            let codec = if page.is_compressed { plan.codec } else { None };
            (
                page.value_count,
                page.encoding,
                codec,
                PageFormat::V2(levels_sizes),
                levels,
            )
        }
    };
    // A repeated field adds a definition level, so a page with repetition levels has
    // definition levels too.
    debug_assert!(levels.repetition_levels.is_none() || levels.definition_levels.is_some());
    let encoding = page_encoding(raw_encoding, plan, offset)?;
    let page = PendingPage {
        body,
        uncompressed_size: header.uncompressed_size,
        codec,
        encoding,
        format,
        definition_levels: levels.definition_levels,
        repetition_levels: levels.repetition_levels,
    };
    validate_header_sizes(header, entry_count, &page, stored_form, offset)?;
    let v2_row_count = match header.kind {
        PageKind::DataV2(v2) => v2.row_count,
        _ => 0,
    };
    Ok(if matches!(header.kind, PageKind::Dictionary(_)) {
        ParsedHeader::Dictionary { entry_count, page }
    } else {
        ParsedHeader::Data {
            entry_count,
            v2_row_count,
            page,
        }
    })
}

#[inline]
fn parse_v2_levels(
    header: &PageHeader,
    page: crate::page::header::DataPageV2,
    levels_sizes: V2LevelsSizes,
    plan: ChunkPlan,
    offset: u64,
) -> Result<PageLevelsEncodings, ReadError> {
    if plan.nullable() {
        // A non-repeated column has no repetition levels, but one writer stores 2
        // bytes of them anyway (an empty run of bit width 0, in parquet-testing's
        // `rle_boolean_encoding.parquet`), which arrow-rs passes over. So does
        // this, once they and the definition levels after them are found to fit
        // the page.
        let fits_page = |levels_size: u32| {
            levels_size <= header.compressed_size && levels_size <= header.uncompressed_size
        };
        let levels_size = levels_sizes
            .repetition_levels_size
            .checked_add(levels_sizes.definition_levels_size);
        // A row of a repeated column takes one entry or more, and of any other
        // column exactly one.
        let are_rows_in_entries = if plan.repeated() {
            page.row_count <= page.value_count
        } else {
            page.row_count == page.value_count
        };
        if !levels_size.is_some_and(fits_page)
            || !are_rows_in_entries
            || page.null_count > page.value_count
        {
            return Err(ReadError::LevelsInvalid { offset });
        }
        Ok(PageLevelsEncodings {
            definition_levels: Some(LevelsEncoding::Rle),
            repetition_levels: plan.repeated().then_some(LevelsEncoding::Rle),
        })
    } else {
        // Note: a required column's page must store no level bytes at all. The
        // writer above would store 2 bytes of each kind in one, and no file from
        // it with a required column is known. If such a file turns up, drop this
        // zero-length check and let `frame_v2_body` skip them.
        let has_levels = levels_sizes != V2LevelsSizes::default();
        if has_levels || page.null_count != 0 || page.row_count != page.value_count {
            return Err(ReadError::LevelsInvalid { offset });
        }
        Ok(PageLevelsEncodings::NONE)
    }
}

/// How the page whose header, at file offset `offset`, gives `encoding` for its values is
/// decoded in a chunk of `plan`, and what it decodes to.
///
/// `DELTA_BYTE_ARRAY` is allowed for `BYTE_ARRAY` and `FIXED_LEN_BYTE_ARRAY` (as stored
/// or decimal). Fixed-width values as stored are the one form other types share.
const fn delta_byte_array_encoding(plan: ChunkPlan) -> Option<PageEncoding> {
    match plan.values_decode {
        ValuesDecode::ByteArray { validate_utf8 } => Some(PageEncoding::DeltaByteArray(
            DeltaByteArrayValues::ByteArray { validate_utf8 },
        )),
        ValuesDecode::Fixed(value_width) => match plan.type_encodings {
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
    plan: ChunkPlan,
    offset: u64,
) -> Result<PageEncoding, ReadError> {
    let allowed = match encoding {
        Encoding::Plain => Some(PageEncoding::Plain),
        // The dictionary holds its entries as a read writes them, converted ones at the
        // width the conversion made them. The format gives `BOOLEAN` no dictionary.
        Encoding::RleDictionary | Encoding::PlainDictionary => match plan.values_decode {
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
        Encoding::ByteStreamSplit => match plan.values_decode {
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
        Encoding::DeltaBinaryPacked => match plan.type_encodings {
            TypeEncodings::DeltaBinaryPacked(value_type) => {
                Some(PageEncoding::DeltaBinaryPacked(value_type))
            }
            TypeEncodings::Alp(_) | TypeEncodings::DeltaByteArray | TypeEncodings::None => None,
        },
        // `DELTA_LENGTH_BYTE_ARRAY` is allowed for `BYTE_ARRAY` only (as stored or
        // decimal).
        Encoding::DeltaLengthByteArray => match plan.values_decode {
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
        Encoding::Rle => match plan.values_decode {
            ValuesDecode::Bits => Some(PageEncoding::RleBoolean),
            ValuesDecode::Fixed(_)
            | ValuesDecode::Converted(_)
            | ValuesDecode::ByteArray { .. } => None,
        },
        Encoding::DeltaByteArray => delta_byte_array_encoding(plan),
        // `ALP` is allowed for `FLOAT` and `DOUBLE` only.
        Encoding::Alp => match plan.type_encodings {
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
        None => Err(ReadError::EncodingNotAllowed { offset, encoding }),
    }
}

/// Checks what a header alone tells of a page's sizes: they agree when the page is
/// stored as it is, and the values of a page with no levels fill it exactly. A page with
/// levels has its values checked once they are classified (`PendingPage::frame`).
#[inline]
fn validate_header_sizes(
    header: &PageHeader,
    entry_count: u32,
    page: &PendingPage,
    stored_form: StoredForm,
    offset: u64,
) -> Result<(), ReadError> {
    if page.codec.is_none() && header.compressed_size != header.uncompressed_size {
        return Err(ReadError::SizesDiffer {
            offset,
            compressed: header.compressed_size,
            uncompressed: header.uncompressed_size,
        });
    }
    if page.definition_levels.is_none() {
        check_values_size(
            PageValues::All,
            entry_count,
            stored_form,
            page.encoding,
            header.uncompressed_size,
        )
        .map_err(|err| err.into_read_error(offset))?;
    }
    Ok(())
}

/// Checks that `values_size` bytes can hold the values of a page of `entry_count` entries
/// holding `page_values`, for the encodings whose size the count of values gives.
///
/// Every entry of an all-valid page has a value, so its PLAIN fixed-width values and bits
/// fill it exactly and its byte arrays take at least their length prefixes. An all-null
/// PLAIN page has no values. A page that mixes the two holds no more fixed-width values
/// or bits than entries, and its exact size is checked as its entries are decoded. A
/// dictionary-encoded page with a value to look up holds at least its indices' bit width.
/// `BYTE_STREAM_SPLIT` values take the bytes PLAIN ones of their width do, only
/// reordered, so they are checked alike: a mixed page's whole values are its streams'
/// length, and its levels are held to that count as its entries are decoded.
///
/// `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`, `ALP`, and
/// `RLE` values are streams of no size their count gives. Each is checked by its own
/// cursor: what its header or length prefix says when the page is prepared, and its end
/// at the page's last entry.
pub(super) fn check_values_size(
    page_values: PageValues,
    entry_count: u32,
    stored_form: StoredForm,
    encoding: PageEncoding,
    values_size: u32,
) -> Result<(), DecodeError> {
    let values_size_error = |values, expected| DecodeError::ValuesSize {
        values,
        expected,
        found: values_size,
    };
    let is_all_valid = page_values == PageValues::All;
    match encoding {
        PageEncoding::Dictionary(_) => {
            if is_all_valid && entry_count > 0 && values_size == 0 {
                return Err(values_size_error(entry_count, 1));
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
    match (page_values, stored_form) {
        (PageValues::None, _) => {
            if values_size != 0 {
                return Err(values_size_error(0, 0));
            }
        }
        // In `u64`, so a wide value (any `FIXED_LEN_BYTE_ARRAY` width) times a page's
        // entry count cannot wrap.
        (PageValues::All, StoredForm::Fixed(value_width)) => {
            let expected = u64::from(entry_count) * u64::from(value_width.bytes());
            if u64::from(values_size) != expected {
                return Err(values_size_error(entry_count, expected));
            }
        }
        (PageValues::Some | PageValues::SomeOrNone, StoredForm::Fixed(value_width)) => {
            let width = value_width.bytes();
            let size_max = u64::from(entry_count) * u64::from(width);
            if !values_size.is_multiple_of(width) || u64::from(values_size) > size_max {
                return Err(values_size_error(entry_count, size_max));
            }
        }
        // Bits are packed into whole bytes, the last one padded.
        (PageValues::All, StoredForm::Bits) => {
            let expected = u64::from(entry_count.div_ceil(8));
            if u64::from(values_size) != expected {
                return Err(values_size_error(entry_count, expected));
            }
        }
        (PageValues::Some | PageValues::SomeOrNone, StoredForm::Bits) => {
            let size_max = u64::from(entry_count.div_ceil(8));
            if u64::from(values_size) > size_max {
                return Err(values_size_error(entry_count, size_max));
            }
        }
        (PageValues::All | PageValues::Some | PageValues::SomeOrNone, StoredForm::ByteArray) => {
            // Every value has a 4-byte length prefix, and a page of no entries no bytes.
            let size_min = u64::from(entry_count) * 4;
            let is_short = is_all_valid && u64::from(values_size) < size_min;
            if is_short || (entry_count == 0 && values_size != 0) {
                return Err(values_size_error(entry_count, size_min));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::column::layout::DecimalWidth;
    use crate::encoding::{ValueWidth, WIDTH_EIGHT, WIDTH_FOUR, WIDTH_SIXTEEN, WIDTH_TWELVE};
    use crate::page::Codec;
    use crate::page::header::{DataPage, DataPageV2, DictionaryPage};

    const PAGE_OFFSET: u64 = 100;

    const INT32: ChunkPlan = ChunkPlan {
        stored_form: StoredForm::Fixed(WIDTH_FOUR),
        values_decode: ValuesDecode::Fixed(WIDTH_FOUR),
        codes: None,
        type_encodings: TypeEncodings::DeltaBinaryPacked(DeltaValueType::Int32),
        definition_level_max: 0,
        repetition_level_max: 0,
        leaf_slot_definition_level: 0,
        codec: None,
    };

    const BOOLEAN: ChunkPlan = ChunkPlan {
        stored_form: StoredForm::Bits,
        values_decode: ValuesDecode::Bits,
        type_encodings: TypeEncodings::None,
        ..INT32
    };

    const fn with_levels(plan: ChunkPlan, definition_level_max: u8) -> ChunkPlan {
        ChunkPlan {
            definition_level_max,
            ..plan
        }
    }

    /// An optional list of required `INT32`s: the leaf is the list's repeated field.
    const REPEATED_INT32: ChunkPlan = ChunkPlan {
        definition_level_max: 2,
        repetition_level_max: 1,
        leaf_slot_definition_level: 2,
        ..INT32
    };

    const fn body(size: u32) -> StoredBody {
        StoredBody {
            page_offset: PAGE_OFFSET,
            offset: PAGE_OFFSET + 20,
            size,
            crc: None,
        }
    }

    const fn v1(value_count: u32, definition_level_encoding: Encoding) -> PageKind {
        PageKind::Data(DataPage {
            value_count,
            encoding: Encoding::Plain,
            definition_level_encoding,
            repetition_level_encoding: Encoding::Rle,
        })
    }

    const fn v2(value_count: u32, levels: (u32, u32), is_compressed: bool) -> DataPageV2 {
        DataPageV2 {
            value_count,
            null_count: 0,
            row_count: value_count,
            encoding: Encoding::Plain,
            repetition_levels_size: levels.0,
            definition_levels_size: levels.1,
            is_compressed,
        }
    }

    /// Parses a header of `kind` whose body is `compressed_size` bytes stored and
    /// `uncompressed_size` decompressed.
    fn parse_sized(
        kind: PageKind,
        compressed_size: u32,
        uncompressed_size: u32,
        plan: ChunkPlan,
    ) -> Result<ParsedHeader, ReadError> {
        let header = PageHeader {
            compressed_size,
            uncompressed_size,
            crc: None,
            kind,
        };
        parse_page_header(&header, body(compressed_size), plan)
    }

    /// Parses a header of `kind` whose body is `size` bytes, stored as it is.
    fn parse(kind: PageKind, size: u32, plan: ChunkPlan) -> Result<ParsedHeader, ReadError> {
        parse_sized(kind, size, size, plan)
    }

    /// The page a header that parsed as a data page describes.
    fn data_page(parsed: Result<ParsedHeader, ReadError>) -> PendingPage {
        match parsed {
            Ok(ParsedHeader::Data { page, .. }) => page,
            other => panic!("not a data page: {other:?}"),
        }
    }

    #[test]
    fn index_and_dictionary_pages_are_told_apart_from_data_pages() {
        assert_eq!(parse(PageKind::Index, 0, INT32), Ok(ParsedHeader::Index));
        let dictionary = |encoding| {
            PageKind::Dictionary(DictionaryPage {
                value_count: 2,
                encoding,
            })
        };
        let expected = ParsedHeader::Dictionary {
            entry_count: 2,
            page: PendingPage {
                body: body(8),
                uncompressed_size: 8,
                codec: None,
                encoding: PageEncoding::Plain,
                format: PageFormat::V1,
                definition_levels: None,
                repetition_levels: None,
            },
        };
        // Nor has a repeated column's dictionary page levels.
        assert_eq!(
            parse(dictionary(Encoding::Plain), 8, REPEATED_INT32),
            Ok(expected)
        );
        // A dictionary page is a required PLAIN page, whatever the chunk's levels.
        for shape in [INT32, with_levels(INT32, 3)] {
            assert_eq!(parse(dictionary(Encoding::Plain), 8, shape), Ok(expected));
            assert_eq!(
                parse(dictionary(Encoding::PlainDictionary), 8, shape),
                Ok(expected)
            );
        }
        assert_eq!(
            parse(dictionary(Encoding::Rle), 8, INT32),
            Err(ReadError::Unsupported {
                offset: PAGE_OFFSET,
                feature: Unsupported::Encoding(Encoding::Rle),
            })
        );
        // Its entries must fill it exactly.
        assert_eq!(
            parse(dictionary(Encoding::Plain), 7, INT32),
            Err(ReadError::ValuesSize {
                offset: PAGE_OFFSET,
                values: 2,
                expected: 8,
                found: 7,
            })
        );
        assert_eq!(
            parse(dictionary(Encoding::Plain), 1, BOOLEAN),
            Err(ReadError::UnexpectedDictionary {
                offset: PAGE_OFFSET
            })
        );
    }

    #[test]
    fn a_required_page_is_values_alone_and_fills_its_body() {
        // Old parquet-mr files give a required column's levels `BIT_PACKED`.
        for definition_level_encoding in [Encoding::Rle, Encoding::BitPacked] {
            let page = data_page(parse(v1(4, definition_level_encoding), 16, INT32));
            assert_eq!(page.format, PageFormat::V1);
            assert_eq!(page.definition_levels, None);
            assert_eq!(page.encoding, PageEncoding::Plain);
        }
        assert_eq!(
            parse(v1(4, Encoding::Rle), 15, INT32),
            Err(ReadError::ValuesSize {
                offset: PAGE_OFFSET,
                values: 4,
                expected: 16,
                found: 15,
            })
        );
        let v2_page = data_page(parse(PageKind::DataV2(v2(4, (0, 0), true)), 16, INT32));
        assert_eq!(v2_page.format, PageFormat::V2(V2LevelsSizes::default()));
        assert_eq!(v2_page.definition_levels, None);
        // A required version 2 page stores no levels, has no nulls, and a row a value.
        for page in [
            v2(4, (0, 2), true),
            v2(4, (2, 0), true),
            DataPageV2 {
                null_count: 1,
                ..v2(4, (0, 0), true)
            },
            DataPageV2 {
                row_count: 3,
                ..v2(4, (0, 0), true)
            },
        ] {
            assert_eq!(
                parse(PageKind::DataV2(page), 16, INT32),
                Err(ReadError::LevelsInvalid {
                    offset: PAGE_OFFSET
                }),
                "{page:?}"
            );
        }
    }

    #[test]
    fn only_a_compressed_page_may_change_size() {
        assert_eq!(
            parse_sized(v1(4, Encoding::Rle), 10, 16, INT32),
            Err(ReadError::SizesDiffer {
                offset: PAGE_OFFSET,
                compressed: 10,
                uncompressed: 16,
            })
        );
        let snappy = ChunkPlan {
            codec: Some(Codec::Snappy),
            ..INT32
        };
        let page = data_page(parse_sized(v1(4, Encoding::Rle), 10, 16, snappy));
        assert_eq!(page.codec, Some(Codec::Snappy));
        assert_eq!(page.uncompressed_size, 16);
        // A version 2 page says for itself whether its values are compressed.
        let stored = PageKind::DataV2(v2(4, (0, 0), false));
        assert_eq!(data_page(parse(stored, 16, snappy)).codec, None);
        assert_eq!(
            parse_sized(stored, 10, 16, snappy),
            Err(ReadError::SizesDiffer {
                offset: PAGE_OFFSET,
                compressed: 10,
                uncompressed: 16,
            })
        );
    }

    #[test]
    fn a_nullable_page_takes_its_format_from_its_levels() {
        let shape = with_levels(INT32, 1);
        let format = |kind, size| {
            parse(kind, size, shape).map(|parsed| {
                let page = data_page(Ok(parsed));
                (page.format, page.definition_levels)
            })
        };
        assert_eq!(
            format(v1(4, Encoding::Rle), 10),
            Ok((PageFormat::V1, Some(LevelsEncoding::Rle)))
        );
        assert_eq!(
            format(v1(4, Encoding::BitPacked), 10),
            Ok((PageFormat::V1, Some(LevelsEncoding::BitPacked)))
        );
        assert_eq!(
            format(v1(4, Encoding::DeltaBinaryPacked), 10),
            Err(ReadError::Unsupported {
                offset: PAGE_OFFSET,
                feature: Unsupported::Encoding(Encoding::DeltaBinaryPacked),
            })
        );
        // A page of no entries reads no levels, whatever their encoding.
        assert_eq!(
            format(v1(0, Encoding::DeltaBinaryPacked), 0),
            Ok((PageFormat::V1, Some(LevelsEncoding::Rle)))
        );
        // Repetition levels are passed over, once they and the definition levels fit.
        let levels_sizes = V2LevelsSizes {
            repetition_levels_size: 2,
            definition_levels_size: 3,
        };
        assert_eq!(
            format(PageKind::DataV2(v2(4, (2, 3), true)), 10),
            Ok((PageFormat::V2(levels_sizes), Some(LevelsEncoding::Rle)))
        );
        let levels_invalid = ReadError::LevelsInvalid {
            offset: PAGE_OFFSET,
        };
        for page in [
            v2(4, (6, 5), true),
            v2(4, (u32::MAX, 1), true),
            DataPageV2 {
                null_count: 5,
                ..v2(4, (0, 2), true)
            },
            DataPageV2 {
                row_count: 5,
                ..v2(4, (0, 2), true)
            },
        ] {
            assert_eq!(
                format(PageKind::DataV2(page), 10),
                Err(levels_invalid),
                "{page:?}"
            );
        }
        // Levels that fit the stored body but not the decompressed one do not fit.
        let snappy = ChunkPlan {
            codec: Some(Codec::Snappy),
            ..shape
        };
        assert_eq!(
            parse_sized(PageKind::DataV2(v2(4, (0, 9), true)), 10, 8, snappy),
            Err(levels_invalid)
        );
    }

    #[test]
    fn a_repeated_page_records_how_its_repetition_levels_are_stored() {
        let levels = |kind, size, plan| {
            parse(kind, size, plan).map(|parsed| {
                let page = data_page(Ok(parsed));
                (page.format, page.definition_levels, page.repetition_levels)
            })
        };
        let v1_page = |repetition_level_encoding, value_count| {
            PageKind::Data(DataPage {
                value_count,
                encoding: Encoding::Plain,
                definition_level_encoding: Encoding::Rle,
                repetition_level_encoding,
            })
        };
        let rle = Some(LevelsEncoding::Rle);
        let plan = REPEATED_INT32;
        assert_eq!(
            levels(v1_page(Encoding::Rle, 4), 10, plan),
            Ok((PageFormat::V1, rle, rle))
        );
        assert_eq!(
            levels(v1_page(Encoding::BitPacked, 4), 10, plan),
            Ok((PageFormat::V1, rle, Some(LevelsEncoding::BitPacked)))
        );
        assert_eq!(
            levels(v1_page(Encoding::DeltaBinaryPacked, 4), 10, plan),
            Err(ReadError::Unsupported {
                offset: PAGE_OFFSET,
                feature: Unsupported::Encoding(Encoding::DeltaBinaryPacked),
            })
        );
        // A page of no entries reads no levels, whatever their encoding.
        assert_eq!(
            levels(v1_page(Encoding::DeltaBinaryPacked, 0), 0, plan),
            Ok((PageFormat::V1, rle, rle))
        );
        // A column without repetition has none, whatever encoding its header gives them.
        assert_eq!(
            levels(
                v1_page(Encoding::DeltaBinaryPacked, 4),
                10,
                with_levels(INT32, 1)
            ),
            Ok((PageFormat::V1, rle, None))
        );

        // A version 2 page's repetition levels are always hybrid, and a row takes one of
        // its entries or more.
        let levels_sizes = V2LevelsSizes {
            repetition_levels_size: 2,
            definition_levels_size: 3,
        };
        let v2_page = |row_count| {
            PageKind::DataV2(DataPageV2 {
                row_count,
                ..v2(4, (2, 3), true)
            })
        };
        for row_count in [1, 4] {
            assert_eq!(
                levels(v2_page(row_count), 10, plan),
                Ok((PageFormat::V2(levels_sizes), rle, rle))
            );
        }
        let levels_invalid = Err(ReadError::LevelsInvalid {
            offset: PAGE_OFFSET,
        });
        assert_eq!(levels(v2_page(5), 10, plan), levels_invalid);
        // A column without repetition still takes a row an entry.
        assert_eq!(
            levels(v2_page(1), 10, with_levels(INT32, 1)),
            levels_invalid
        );
    }

    const BYTE_ARRAY: ChunkPlan = ChunkPlan {
        stored_form: StoredForm::ByteArray,
        values_decode: ValuesDecode::ByteArray {
            validate_utf8: true,
        },
        type_encodings: TypeEncodings::DeltaByteArray,
        ..INT32
    };

    const INT96: ChunkPlan = ChunkPlan {
        stored_form: StoredForm::Fixed(WIDTH_TWELVE),
        values_decode: ValuesDecode::Converted(Conversion::Int96ToNanoseconds),
        type_encodings: TypeEncodings::None,
        ..INT32
    };

    const FLBA16_DECIMAL: ChunkPlan = ChunkPlan {
        stored_form: StoredForm::Fixed(WIDTH_SIXTEEN),
        values_decode: ValuesDecode::Converted(Conversion::DecimalFromFixed {
            stored_width: WIDTH_SIXTEEN,
            output: DecimalWidth::Sixteen,
        }),
        type_encodings: TypeEncodings::DeltaByteArray,
        ..INT32
    };

    const BYTE_ARRAY_DECIMAL: ChunkPlan = ChunkPlan {
        stored_form: StoredForm::ByteArray,
        values_decode: ValuesDecode::Converted(Conversion::DecimalFromByteArray {
            output: DecimalWidth::ThirtyTwo,
        }),
        type_encodings: TypeEncodings::DeltaByteArray,
        ..INT32
    };

    const FLBA4: ChunkPlan = ChunkPlan {
        type_encodings: TypeEncodings::DeltaByteArray,
        ..INT32
    };

    const FLOAT: ChunkPlan = ChunkPlan {
        type_encodings: TypeEncodings::Alp(AlpValueType::Float),
        ..INT32
    };

    /// Checks what each case's encoding decodes to in a chunk of its plan, `None` for an
    /// encoding the chunk's values do not allow.
    fn assert_encodings(cases: &[(ChunkPlan, Encoding, Option<PageEncoding>)]) {
        for &(plan, encoding, expected) in cases {
            let found = page_encoding(encoding, plan, PAGE_OFFSET);
            match expected {
                Some(page_encoding) => assert_eq!(found, Ok(page_encoding), "{encoding:?}"),
                None => assert_eq!(
                    found,
                    Err(ReadError::EncodingNotAllowed {
                        offset: PAGE_OFFSET,
                        encoding,
                    }),
                    "{plan:?} {encoding:?}"
                ),
            }
        }
    }

    #[test]
    fn fixed_width_values_and_bits_allow_their_own_encodings() {
        assert_encodings(&[
            (INT32, Encoding::Plain, Some(PageEncoding::Plain)),
            (
                INT32,
                Encoding::RleDictionary,
                Some(PageEncoding::Dictionary(DictionaryValues::Fixed(
                    WIDTH_FOUR,
                ))),
            ),
            (
                INT32,
                Encoding::PlainDictionary,
                Some(PageEncoding::Dictionary(DictionaryValues::Fixed(
                    WIDTH_FOUR,
                ))),
            ),
            (
                INT32,
                Encoding::ByteStreamSplit,
                Some(PageEncoding::ByteStreamSplit(SplitValues::AsStored(
                    WIDTH_FOUR,
                ))),
            ),
            (
                INT32,
                Encoding::DeltaBinaryPacked,
                Some(PageEncoding::DeltaBinaryPacked(DeltaValueType::Int32)),
            ),
            (INT32, Encoding::DeltaLengthByteArray, None),
            (INT32, Encoding::DeltaByteArray, None),
            (INT32, Encoding::Rle, None),
            (INT32, Encoding::Alp, None),
            (BOOLEAN, Encoding::Rle, Some(PageEncoding::RleBoolean)),
            (BOOLEAN, Encoding::RleDictionary, None),
            (BOOLEAN, Encoding::ByteStreamSplit, None),
            (BOOLEAN, Encoding::DeltaByteArray, None),
            (
                FLBA4,
                Encoding::DeltaByteArray,
                Some(PageEncoding::DeltaByteArray(DeltaByteArrayValues::Fixed(
                    WIDTH_FOUR,
                ))),
            ),
            (FLBA4, Encoding::DeltaBinaryPacked, None),
            (FLBA4, Encoding::Alp, None),
            (
                FLOAT,
                Encoding::Alp,
                Some(PageEncoding::Alp(AlpValueType::Float)),
            ),
            (FLOAT, Encoding::DeltaBinaryPacked, None),
            (FLOAT, Encoding::DeltaByteArray, None),
        ]);
    }

    #[test]
    fn byte_arrays_allow_the_byte_array_encodings() {
        assert_encodings(&[
            (
                BYTE_ARRAY,
                Encoding::RleDictionary,
                Some(PageEncoding::Dictionary(DictionaryValues::ByteArray)),
            ),
            (
                BYTE_ARRAY,
                Encoding::DeltaLengthByteArray,
                Some(PageEncoding::DeltaLengthByteArray(
                    DeltaLengthValues::ByteArray {
                        validate_utf8: true,
                    },
                )),
            ),
            (
                BYTE_ARRAY,
                Encoding::DeltaByteArray,
                Some(PageEncoding::DeltaByteArray(
                    DeltaByteArrayValues::ByteArray {
                        validate_utf8: true,
                    },
                )),
            ),
            (BYTE_ARRAY, Encoding::ByteStreamSplit, None),
            (BYTE_ARRAY, Encoding::Rle, None),
        ]);
    }

    #[test]
    fn converted_values_allow_the_encodings_of_their_stored_form() {
        let thirty_two = DecimalWidth::ThirtyTwo.value_width();
        assert_encodings(&[
            // A dictionary holds converted entries at the width they were converted to.
            (
                INT96,
                Encoding::PlainDictionary,
                Some(PageEncoding::Dictionary(DictionaryValues::Fixed(
                    WIDTH_EIGHT,
                ))),
            ),
            (INT96, Encoding::ByteStreamSplit, None),
            (INT96, Encoding::DeltaByteArray, None),
            (INT96, Encoding::DeltaLengthByteArray, None),
            (
                FLBA16_DECIMAL,
                Encoding::ByteStreamSplit,
                Some(PageEncoding::ByteStreamSplit(SplitValues::Decimal {
                    stored_width: WIDTH_SIXTEEN,
                    output: DecimalWidth::Sixteen,
                })),
            ),
            (
                FLBA16_DECIMAL,
                Encoding::DeltaByteArray,
                Some(PageEncoding::DeltaByteArray(
                    DeltaByteArrayValues::DecimalFromFixed {
                        stored_width: WIDTH_SIXTEEN,
                        output: DecimalWidth::Sixteen,
                    },
                )),
            ),
            (FLBA16_DECIMAL, Encoding::DeltaLengthByteArray, None),
            (
                BYTE_ARRAY_DECIMAL,
                Encoding::RleDictionary,
                Some(PageEncoding::Dictionary(DictionaryValues::Fixed(
                    thirty_two,
                ))),
            ),
            (
                BYTE_ARRAY_DECIMAL,
                Encoding::DeltaLengthByteArray,
                Some(PageEncoding::DeltaLengthByteArray(
                    DeltaLengthValues::Decimal(DecimalWidth::ThirtyTwo),
                )),
            ),
            (
                BYTE_ARRAY_DECIMAL,
                Encoding::DeltaByteArray,
                Some(PageEncoding::DeltaByteArray(
                    DeltaByteArrayValues::DecimalFromByteArray(DecimalWidth::ThirtyTwo),
                )),
            ),
            (BYTE_ARRAY_DECIMAL, Encoding::ByteStreamSplit, None),
        ]);
    }

    const fn error(values: u32, expected: u64, found: u32) -> Result<(), DecodeError> {
        Err(DecodeError::ValuesSize {
            values,
            expected,
            found,
        })
    }

    #[test]
    fn values_sizes_are_left_to_the_cursors_of_stream_encodings() {
        let check = check_values_size;
        let fixed = StoredForm::Fixed(WIDTH_FOUR);
        let dictionary = PageEncoding::Dictionary(DictionaryValues::Fixed(WIDTH_FOUR));
        // A dictionary-encoded page with values holds at least its indices' bit width.
        assert_eq!(
            check(PageValues::All, 4, fixed, dictionary, 0),
            error(4, 1, 0)
        );
        assert_eq!(check(PageValues::All, 4, fixed, dictionary, 1), Ok(()));
        assert_eq!(check(PageValues::Some, 4, fixed, dictionary, 0), Ok(()));
        assert_eq!(check(PageValues::None, 4, fixed, dictionary, 3), Ok(()));
        // Stream encodings are checked by their own cursors.
        for encoding in [
            PageEncoding::DeltaBinaryPacked(DeltaValueType::Int32),
            PageEncoding::Alp(AlpValueType::Float),
            PageEncoding::RleBoolean,
        ] {
            assert_eq!(check(PageValues::All, 4, fixed, encoding, 0), Ok(()));
            assert_eq!(check(PageValues::None, 4, fixed, encoding, 9), Ok(()));
        }
    }

    #[test]
    fn plain_and_split_fixed_width_values_fill_what_their_count_gives() {
        let check = check_values_size;
        let fixed = StoredForm::Fixed(WIDTH_FOUR);
        let plain = PageEncoding::Plain;
        let split = PageEncoding::ByteStreamSplit(SplitValues::AsStored(WIDTH_FOUR));
        for encoding in [plain, split] {
            assert_eq!(check(PageValues::None, 4, fixed, encoding, 0), Ok(()));
            assert_eq!(
                check(PageValues::None, 4, fixed, encoding, 4),
                error(0, 0, 4)
            );
            assert_eq!(check(PageValues::All, 4, fixed, encoding, 16), Ok(()));
            assert_eq!(
                check(PageValues::All, 4, fixed, encoding, 12),
                error(4, 16, 12)
            );
            assert_eq!(check(PageValues::Some, 8, fixed, encoding, 12), Ok(()));
            assert_eq!(check(PageValues::SomeOrNone, 8, fixed, encoding, 0), Ok(()));
            assert_eq!(
                check(PageValues::Some, 8, fixed, encoding, 13),
                error(8, 32, 13)
            );
            assert_eq!(
                check(PageValues::Some, 8, fixed, encoding, 36),
                error(8, 32, 36)
            );
        }
        // A wide value times a page's count is found in `u64`.
        let wide = StoredForm::Fixed(ValueWidth::new(1 << 20).unwrap());
        assert_eq!(
            check(PageValues::All, 1 << 20, wide, plain, 16),
            error(1 << 20, 1 << 40, 16)
        );
    }

    #[test]
    fn plain_bits_and_byte_arrays_take_what_their_count_gives() {
        let check = check_values_size;
        let plain = PageEncoding::Plain;
        // Bits are packed into whole bytes.
        assert_eq!(
            check(PageValues::All, 9, StoredForm::Bits, plain, 2),
            Ok(())
        );
        assert_eq!(
            check(PageValues::All, 9, StoredForm::Bits, plain, 1),
            error(9, 2, 1)
        );
        assert_eq!(
            check(PageValues::Some, 9, StoredForm::Bits, plain, 1),
            Ok(())
        );
        assert_eq!(
            check(PageValues::Some, 9, StoredForm::Bits, plain, 3),
            error(9, 2, 3)
        );
        // Byte arrays take at least their length prefixes when every row has one.
        let byte_array = StoredForm::ByteArray;
        assert_eq!(check(PageValues::All, 2, byte_array, plain, 8), Ok(()));
        assert_eq!(
            check(PageValues::All, 2, byte_array, plain, 7),
            error(2, 8, 7)
        );
        assert_eq!(check(PageValues::Some, 2, byte_array, plain, 4), Ok(()));
        assert_eq!(
            check(PageValues::All, 0, byte_array, plain, 1),
            error(0, 0, 1)
        );
    }
}
